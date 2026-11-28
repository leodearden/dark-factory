"""The task-meta GC sweep: terminal tasks' `.task-meta/task-<id>/` roots, reclaimed after a grace."""

from __future__ import annotations

import errno
import os
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from orchestrator.artifacts import TaskArtifacts
from orchestrator.task_meta_gc import GcFailureKind, TaskMetaGcPass, sweep_task_roots

DAY = 86400.0
GRACE_SECS = 14 * DAY


def _set_mtime(path: Path, mtime: float) -> None:
    os.utime(path, (mtime, mtime), follow_symlinks=False)


def _root(
    base: Path, task_id: str, *, age_days: float, files: Iterable[str] = ('plan.json',),
) -> Path:
    """A task root holding *files*, with it and every entry below it last written *age_days* ago."""
    root = TaskArtifacts.task_root_for(base, task_id)
    root.mkdir(parents=True)
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    mtime = time.time() - age_days * DAY
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            _set_mtime(Path(dirpath) / name, mtime)
    _set_mtime(root, mtime)
    return root


class _Statuses:
    """A status reader answering the bulk snapshot first, then every single-id re-read."""

    def __init__(
        self,
        snapshot: Mapping[str, str],
        live: Mapping[str, str] | None = None,
        *,
        snapshot_err: Exception | None = None,
        live_err: Exception | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._live = snapshot if live is None else live
        self._snapshot_err = snapshot_err
        self._live_err = live_err
        self.calls: list[list[str]] = []

    async def __call__(self, ids: list[str]) -> tuple[Mapping[str, str], Exception | None]:
        self.calls.append(list(ids))
        statuses, err = (
            (self._snapshot, self._snapshot_err) if len(self.calls) == 1
            else (self._live, self._live_err)
        )
        if err is not None:
            return {}, err
        return {i: s for i, s in statuses.items() if i in ids}, None


async def _sweep(base: Path, reader: _Statuses) -> TaskMetaGcPass:
    return await sweep_task_roots(
        base, read_statuses=reader, grace_secs=GRACE_SECS, now=time.time(),
    )


@pytest.mark.asyncio
class TestSweepTaskRoots:
    async def test_aged_terminal_root_is_reclaimed_after_a_single_id_re_read(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({'5': 'done'})

        result = await _sweep(tmp_path, reader)

        assert not root.exists()
        assert result.reclaimed == ('5',)
        assert result.failures == ()
        assert reader.calls == [['5'], ['5']]

    async def test_a_task_no_longer_terminal_at_the_re_read_is_kept(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({'5': 'done'}, live={'5': 'pending'})

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result.reclaimed == ()
        assert result.failures == ()

    async def test_last_write_is_the_newest_entry_below_the_root(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        recent = root / 'iterations.jsonl'
        recent.write_text('{}\n')
        _set_mtime(recent, time.time() - 1 * DAY)
        _set_mtime(root, time.time() - 20 * DAY)
        _root(tmp_path, '6', age_days=20)
        reader = _Statuses({'5': 'done', '6': 'pending'})

        await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert reader.calls[0] == ['6']

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'blocked'])
    async def test_a_non_terminal_snapshot_status_is_kept_without_a_re_read(
        self, tmp_path, status: str,
    ):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({'5': status})

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result == TaskMetaGcPass()
        assert reader.calls == [['5']]

    async def test_an_id_the_snapshot_omits_is_kept(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({})

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result == TaskMetaGcPass()

    async def test_no_aged_roots_reads_no_status(self, tmp_path):
        root = _root(tmp_path, '5', age_days=1)
        reader = _Statuses({'5': 'done'})

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result == TaskMetaGcPass()
        assert reader.calls == []

    async def test_a_failed_snapshot_removes_nothing_and_reports_one_failure(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({}, snapshot_err=RuntimeError('fm down'))

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result.reclaimed == ()
        [failure] = result.failures
        assert failure.kind is GcFailureKind.STATUS_READ
        assert failure.path == tmp_path / '.task-meta'
        assert failure.errno is None
        assert 'fm down' in failure.reason

    async def test_a_failed_re_read_keeps_the_root_and_reports_it(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({'5': 'done'}, live_err=RuntimeError('fm down'))

        result = await _sweep(tmp_path, reader)

        assert root.is_dir()
        assert result.reclaimed == ()
        [failure] = result.failures
        assert failure.kind is GcFailureKind.STATUS_READ
        assert failure.path == root

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores directory modes')
    async def test_a_failed_removal_is_reported_and_does_not_stop_the_others(self, tmp_path):
        stuck = _root(tmp_path, '5', age_days=20, files=('plan.json', 'reviews/r.json'))
        freed = _root(tmp_path, '6', age_days=20)
        reviews = stuck / 'reviews'
        reviews.chmod(0o500)
        try:
            result = await _sweep(tmp_path, _Statuses({'5': 'done', '6': 'cancelled'}))
        finally:
            reviews.chmod(0o755)

        assert not freed.exists()
        assert stuck.is_dir()
        assert result.reclaimed == ('6',)
        [failure] = result.failures
        assert failure.kind is GcFailureKind.REMOVE
        assert failure.errno == errno.EACCES
        assert failure.path == stuck or stuck in failure.path.parents

    async def test_lane_roots_are_never_candidates(self, tmp_path):
        meta = tmp_path / '.task-meta'
        old = time.time() - 20 * DAY
        lanes = [meta / '_lane-0', meta / '3159']
        for lane in lanes:
            lane.mkdir(parents=True)
            (lane / 'plan.json').write_text('{}')
            _set_mtime(lane / 'plan.json', old)
            _set_mtime(lane, old)
        reader = _Statuses({'3159': 'done'})

        result = await _sweep(tmp_path, reader)

        assert all((lane / 'plan.json').is_file() for lane in lanes)
        assert result == TaskMetaGcPass()
        assert reader.calls == []

    async def test_a_base_without_task_meta_is_an_empty_pass(self, tmp_path):
        reader = _Statuses({'5': 'done'})

        result = await _sweep(tmp_path, reader)

        assert result == TaskMetaGcPass()
        assert reader.calls == []
