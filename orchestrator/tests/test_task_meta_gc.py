"""The task-meta GC sweep: terminal tasks' `.task-meta/task-<id>/` roots, reclaimed after a grace."""

from __future__ import annotations

import errno
import logging
import os
import shutil
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from escalation.queue import EscalationQueue

from orchestrator.artifacts import TaskArtifacts
from orchestrator.sentinel_l1 import SentinelL1, file_sentinel_l1, resolve_sentinel_l1
from orchestrator.task_meta_gc import (
    MAX_FAILED_PATHS_IN_FACTS,
    TASK_META_GC_SENTINEL,
    GcFailureKind,
    TaskMetaGc,
    TaskMetaGcPass,
    sweep_task_roots,
)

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

    async def test_directory_mtimes_do_not_date_a_root(self, tmp_path):
        root = _root(tmp_path, '5', age_days=20, files=('plan.json', 'reviews/r.json'))
        now = time.time()
        _set_mtime(root / 'reviews', now)
        _set_mtime(root, now)

        result = await _sweep(tmp_path, _Statuses({'5': 'done'}))

        assert not root.exists()
        assert result.reclaimed == ('5',)

    async def test_a_root_holding_no_files_is_dated_by_its_own_mtime(self, tmp_path):
        recent = _root(tmp_path, '5', age_days=1, files=())
        (recent / 'reviews').mkdir()
        _set_mtime(recent / 'reviews', time.time() - 20 * DAY)
        _set_mtime(recent, time.time() - 1 * DAY)
        aged = _root(tmp_path, '6', age_days=20, files=())

        result = await _sweep(tmp_path, _Statuses({'5': 'done', '6': 'done'}))

        assert recent.is_dir()
        assert not aged.exists()
        assert result.reclaimed == ('6',)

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

    async def test_a_root_gone_before_its_removal_is_neither_reclaimed_nor_failed(
        self, tmp_path,
    ):
        root = _root(tmp_path, '5', age_days=20)
        reader = _Statuses({'5': 'done'})

        async def read_then_vanish(ids: list[str]) -> tuple[Mapping[str, str], Exception | None]:
            statuses = await reader(ids)
            if len(reader.calls) == 2:
                shutil.rmtree(root)
            return statuses

        result = await sweep_task_roots(
            tmp_path, read_statuses=read_then_vanish, grace_secs=GRACE_SECS, now=time.time(),
        )

        assert not root.exists()
        assert result == TaskMetaGcPass()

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


class _PassReader:
    """Every id reads done; within a failing pass, every re-read after the bulk snapshot errors."""

    def __init__(self) -> None:
        self._failing = False
        self._calls_this_pass = 0

    def start_pass(self, *, failing: bool) -> None:
        self._failing = failing
        self._calls_this_pass = 0

    async def __call__(self, ids: list[str]) -> tuple[Mapping[str, str], Exception | None]:
        self._calls_this_pass += 1
        if self._failing and self._calls_this_pass > 1:
            return {}, RuntimeError('fm down')
        return {task_id: 'done' for task_id in ids}, None


@pytest.fixture
def queue(tmp_path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'esc')


@pytest.fixture
def base(tmp_path) -> Path:
    return tmp_path / 'worktrees'


def _gc(base: Path, queue: EscalationQueue, reader: _PassReader, *, threshold: int = 2) -> TaskMetaGc:
    return TaskMetaGc(
        base,
        read_statuses=reader,
        grace_secs=GRACE_SECS,
        failure_threshold=threshold,
        escalate=lambda l1: file_sentinel_l1(queue, l1),
        resolve=lambda sentinel, resolution: resolve_sentinel_l1(queue, sentinel, resolution),
    )


async def _run(gc: TaskMetaGc, reader: _PassReader, *, failing: bool) -> None:
    reader.start_pass(failing=failing)
    await gc.run_pass()


def _pending(queue: EscalationQueue):
    return queue.get_by_task(TASK_META_GC_SENTINEL, status='pending')


@pytest.mark.asyncio
class TestTaskMetaGcRunPass:
    async def test_every_pass_logs_its_reclaimed_count(self, base, queue, caplog):
        caplog.set_level(logging.INFO, logger='orchestrator.task_meta_gc')
        reader = _PassReader()
        gc = _gc(base, queue, reader)
        _root(base, '5', age_days=20)

        await _run(gc, reader, failing=False)
        _root(base, '6', age_days=20)
        await _run(gc, reader, failing=True)

        messages = [r.getMessage() for r in caplog.records if r.name == 'orchestrator.task_meta_gc']
        assert any('task-meta gc: reclaimed 1 task roots' in m for m in messages)
        assert any('task-meta gc: reclaimed 0 task roots' in m for m in messages)

    async def test_the_threshold_th_consecutive_failed_pass_files_one_l1_with_facts(
        self, base, queue,
    ):
        reader = _PassReader()
        gc = _gc(base, queue, reader)
        root = _root(base, '5', age_days=20)

        await _run(gc, reader, failing=True)
        assert _pending(queue) == []

        await _run(gc, reader, failing=True)
        [record] = _pending(queue)
        assert record.level == 1
        assert record.category == 'infra_issue'
        facts = record.task_meta_gc_failure
        assert facts is not None
        [failed] = facts['failed']
        assert 'fm down' in failed['reason']
        assert facts == {
            'reclaimed': 0,
            'consecutive_failed_passes': 2,
            'threshold': 2,
            'failed_total': 1,
            'failed': [{
                'kind': 'status_read', 'path': str(root), 'errno': None, 'reason': failed['reason'],
            }],
        }

        await _run(gc, reader, failing=True)
        assert len(_pending(queue)) == 1

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores directory modes')
    async def test_a_root_whose_removal_keeps_failing_part_way_escalates(self, base, queue):
        reader = _PassReader()
        gc = _gc(base, queue, reader)
        root = _root(base, '5', age_days=20, files=('plan.json', 'a.json', 'reviews/r.json'))
        reviews = root / 'reviews'
        reviews.chmod(0o500)
        try:
            await _run(gc, reader, failing=False)
            assert _pending(queue) == []
            await _run(gc, reader, failing=False)
        finally:
            reviews.chmod(0o755)

        [record] = _pending(queue)
        facts = record.task_meta_gc_failure
        assert facts is not None
        assert facts['consecutive_failed_passes'] == 2
        assert [failed['kind'] for failed in facts['failed']] == ['remove']
        assert facts['failed'][0]['errno'] == errno.EACCES

    async def test_a_clean_pass_resolves_it_and_resets_the_streak(self, base, queue):
        reader = _PassReader()
        gc = _gc(base, queue, reader)
        _root(base, '5', age_days=20)
        await _run(gc, reader, failing=True)
        await _run(gc, reader, failing=True)
        [record] = _pending(queue)

        await _run(gc, reader, failing=False)

        resolved = queue.get(record.id)
        assert resolved is not None
        assert resolved.status == 'resolved'
        _root(base, '6', age_days=20)
        await _run(gc, reader, failing=True)
        assert _pending(queue) == []

    async def test_a_previous_process_l1_is_resolved_by_the_first_clean_pass(self, base, queue):
        file_sentinel_l1(queue, SentinelL1(
            sentinel=TASK_META_GC_SENTINEL,
            category='infra_issue',
            summary='task-meta gc: 3 consecutive passes failed',
            detail='Filed by a previous orchestrator process.',
            suggested_action='none',
        ))
        [record] = _pending(queue)
        reader = _PassReader()
        gc = _gc(base, queue, reader)

        await _run(gc, reader, failing=False)

        resolved = queue.get(record.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

    async def test_failed_paths_are_capped_while_the_total_is_kept(self, base, queue):
        reader = _PassReader()
        gc = _gc(base, queue, reader, threshold=1)
        for task_id in range(25):
            _root(base, str(task_id), age_days=20)

        await _run(gc, reader, failing=True)

        [record] = _pending(queue)
        facts = record.task_meta_gc_failure
        assert facts is not None
        assert facts['failed_total'] == 25
        assert len(facts['failed']) == MAX_FAILED_PATHS_IN_FACTS
