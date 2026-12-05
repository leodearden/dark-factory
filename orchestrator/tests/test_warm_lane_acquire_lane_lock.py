"""``acquire_warm_lane`` contends on ``<lane_dir>.lock`` before any route touches the lane.

One consumer per lane (cow-seeding §9.5 inv.2): warm-lane-gc.sh resets a lane
under that lock, so an acquire that mutates or assigns the lane while gc holds
it hands a task a lane being reset under it (reify esc-2952-7, ``_lane-51``,
2026-12-02).  Every route therefore refuses with ``LANE_LOCK_CONTENDED`` while
another process holds the lock, leaving the lane's tree, HEAD and branch as
they were and its pool slot as it was, and succeeds once the holder is gone.

The lane's durable record does churn under the holder.  The pool writes it
through as ASSIGNED to the refused task when it hands the lane out, which is
before the lock is contended, and as RELEASED when the refusal returns the
slot, so it ends RELEASED naming the refused task's branch.  That is accepted:
gc only reads records, and an ASSIGNED one only makes it preserve the lane.

Driven through the public ``GitOps.acquire_warm_lane`` / ``create_worktree``
against a real repo.  The holder is a separate ``flock(1)`` process, as gc is.
The repo's seed script is ``CURRENT_LOCKING_SEED_SCRIPT``, which exits 3 when
an asserted lane lock is not actually held, so every seeding acquire that
succeeds here also proves its seed ran under a genuinely held lock.
"""
from __future__ import annotations

import contextlib
import json
import logging
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from _seed_script_stubs import (
    CURRENT_LOCKING_SEED_SCRIPT,
    commit_seed_script,
    make_seed_test_repo,
    warm_pool_git_config,
)
from shared.testing_own_time import exited_unreaped, wait_on_own_time

from orchestrator.artifacts import TaskArtifacts
from orchestrator.git_ops import (
    GitOps,
    WarmLaneLockContention,
    WarmLaneUnavailable,
    WorktreeInfo,
    _run,
)
from orchestrator.lane_lifecycle import LaneLifecycle
from orchestrator.lane_lifecycle import LaneState as RecordState
from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
    lane_lock_path,
    release_merge_verify_flock,
)
from orchestrator.warm_lane_pool import LaneState as PoolState
from orchestrator.warm_lane_pool import WarmLanePool

pytestmark = pytest.mark.medium

DEFECT = 'followup:10978:3c6dbba0936a5d19'

#: Own-time budget for the SIGKILLed holder to exit; see shared/testing_own_time.py.
_HOLDER_REAP_OWN_TIME_SECS = 5.0


@pytest.fixture(autouse=True)
def _short_acquire_lock_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('orchestrator.git_ops._ACQUIRE_WARM_LANE_LOCK_WAIT_SECS', 0.2)


@contextlib.contextmanager
def foreign_lane_lock(lock_path: Path) -> Iterator[None]:
    """Hold *lock_path* from another process, the way warm-lane-gc.sh does.

    ``flock(1)`` runs the shell only once it holds the lock, so the shell's
    first line is the readiness signal.  ``--no-fork`` and ``exec`` keep that
    one process the only holder, so reaping it frees the lane.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    child = subprocess.Popen(
        [
            'flock', '--no-fork', '-n', '-x', str(lock_path),
            'sh', '-c', 'echo held; exec sleep 60',
        ],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == 'held\n', f'flock(1) could not take {lock_path}'
        probe = acquire_merge_verify_flock(lock_path, 0.0)
        if probe is not None:
            release_merge_verify_flock(probe)
            pytest.fail(f'{lock_path} is free although flock(1) reported holding it')
        yield
    finally:
        child.kill()
        if child.returncode is None:
            wait_on_own_time(
                child.pid, lambda: exited_unreaped(child.pid),
                budget=_HOLDER_REAP_OWN_TIME_SECS,
            )
        child.wait()
        if child.stdout is not None:
            child.stdout.close()


async def _git(args: list[str], cwd: Path) -> str:
    rc, out, err = await _run(['git', *args], cwd=cwd)
    assert rc == 0, f'git {args} failed (rc={rc}): {err}'
    return out.strip()


async def _build_repo(tmp_path: Path) -> Path:
    """A repo whose ``.task/`` and seeded ``target/`` are ignored, as in reify."""
    repo = make_seed_test_repo(tmp_path)
    (repo / '.gitignore').write_text('.task/\ntarget/\n')
    await _git(['add', '.gitignore'], repo)
    await _git(['commit', '-m', 'ignore .task'], repo)
    await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
    return repo


async def _scene(tmp_path: Path, *, pool_size: int = 1) -> tuple[GitOps, Path, str]:
    repo = await _build_repo(tmp_path)
    git_ops = GitOps(warm_pool_git_config(), repo, warm_lane_pool_size=pool_size)
    return git_ops, repo, await _git(['rev-parse', 'HEAD'], repo)


def _pool(git_ops: GitOps) -> WarmLanePool:
    assert git_ops.warm_lane_pool is not None
    return git_ops.warm_lane_pool


async def _acquired(git_ops: GitOps, branch: str, start_ref: str) -> Path:
    info = await git_ops.acquire_warm_lane(branch, start_ref)
    assert isinstance(info, WorktreeInfo), f'acquire of {branch!r} failed: {info!r}'
    return info.path


async def _lane_snapshot(lane: Path) -> tuple[str, str | None]:
    """The lane's HEAD sha and the branch it is on (None when detached)."""
    head = await _git(['rev-parse', 'HEAD'], lane)
    rc, ref, _ = await _run(['git', 'symbolic-ref', '-q', 'HEAD'], cwd=lane)
    return head, (ref.strip() if rc == 0 else None)


async def _branch_tip(repo: Path, branch: str) -> str | None:
    rc, out, _ = await _run(
        ['git', 'rev-parse', '--verify', '-q', f'refs/heads/{branch}'], cwd=repo,
    )
    return out.strip() if rc == 0 else None


async def _commit_file(lane: Path, name: str, text: str) -> None:
    (lane / name).write_text(text)
    await _git(['add', name], lane)
    await _git(['commit', '-m', f'{name} work'], lane)


async def _orphan_branch_with_a_commit(
    repo: Path, tmp_path: Path, start_ref: str, branch: str,
) -> None:
    scratch_worktree = tmp_path / f'scratch-{branch.replace("/", "-")}'
    await _git(['worktree', 'add', '-b', branch, str(scratch_worktree), start_ref], repo)
    await _commit_file(scratch_worktree, 'wip.txt', f'{branch} work\n')
    await _git(['worktree', 'remove', '--force', str(scratch_worktree)], repo)


def _record(git_ops: GitOps, lane: Path) -> tuple[RecordState, str | None, str | None]:
    """The lane's durable record as (state, task_id, branch)."""
    record = LaneLifecycle(git_ops.worktree_base).read(lane)
    assert record is not None, f'no durable record for {lane}'
    return record.state, record.task_id, record.branch


async def _acquires_after_holder_leaves(
    git_ops: GitOps, branch: str, start_ref: str, lane: Path, route: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='orchestrator.git_ops'):
        info = await git_ops.acquire_warm_lane(branch, start_ref)
    assert isinstance(info, WorktreeInfo), f'uncontended acquire failed: {info!r}'
    assert info.path == lane
    assert f'route={route} edge=' in caplog.text, caplog.text


async def _stage_reattach_scene(
    git_ops: GitOps, repo: Path, tmp_path: Path, start_ref: str,
) -> Path:
    """A released lane whose previous occupant left ``.task/`` behind, and an
    orphan ``task/B`` with a commit: acquiring ``B`` takes RESET_IN_PLACE_REATTACH."""
    lane = await _acquired(git_ops, 'V', start_ref)
    (lane / '.task').mkdir(exist_ok=True)
    (lane / '.task' / 'occupant.txt').write_text('V\n')
    await git_ops.release_warm_lane(lane, 'V')
    await _orphan_branch_with_a_commit(repo, tmp_path, start_ref, 'task/B')
    return lane


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_reset_in_place_reattach_refuses_a_held_lane_untouched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _stage_reattach_scene(git_ops, repo, tmp_path, start_ref)
    before = await _lane_snapshot(lane)
    b_tip = await _branch_tip(repo, 'task/B')
    lock_path = lane_lock_path(lane)

    with (
        caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        foreign_lane_lock(lock_path),
    ):
        result = await git_ops.acquire_warm_lane('B', start_ref)

    assert result is WarmLaneUnavailable.LANE_LOCK_CONTENDED
    assert str(lock_path) in caplog.text, caplog.text
    assert before[1] is None
    assert await _lane_snapshot(lane) == before
    assert await _branch_tip(repo, 'task/B') == b_tip
    assert (lane / '.task' / 'occupant.txt').exists()
    assert _pool(git_ops).state(lane) is PoolState.FREE
    assert _pool(git_ops).assignment_for('B') is None
    assert _record(git_ops, lane) == (RecordState.RELEASED, None, 'task/B')

    await _acquires_after_holder_leaves(
        git_ops, 'B', start_ref, lane, 'reset_in_place_reattach', caplog,
    )


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_disk_backstop_reuse_refuses_a_held_lane_untouched(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _acquired(git_ops, 'D', start_ref)
    metadata = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name) / 'metadata.json'
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps({'task_id': 'D'}))
    await _commit_file(lane, 'd.txt', 'D work\n')
    await git_ops.release_warm_lane(lane, 'D')
    before = await _lane_snapshot(lane)
    d_tip = await _branch_tip(repo, 'task/D')

    with foreign_lane_lock(lane_lock_path(lane)):
        result = await git_ops.acquire_warm_lane('D', start_ref)

    assert result is WarmLaneUnavailable.LANE_LOCK_CONTENDED
    assert await _lane_snapshot(lane) == before
    assert await _branch_tip(repo, 'task/D') == d_tip
    assert metadata.exists()
    assert _pool(git_ops).state(lane) is PoolState.FREE
    assert _record(git_ops, lane) == (RecordState.RELEASED, None, 'task/D')

    await _acquires_after_holder_leaves(
        git_ops, 'D', start_ref, lane, 'disk_backstop_reuse', caplog,
    )


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_reuse_refuses_a_held_lane_and_keeps_the_assignment(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _acquired(git_ops, 'R', start_ref)
    await _commit_file(lane, 'r.txt', 'one\n')
    (lane / 'r.txt').write_text('two\n')
    before = await _lane_snapshot(lane)

    with foreign_lane_lock(lane_lock_path(lane)):
        result = await git_ops.acquire_warm_lane('R', start_ref)

    assert result is WarmLaneUnavailable.LANE_LOCK_CONTENDED
    assert before[1] == 'refs/heads/task/R'
    assert await _lane_snapshot(lane) == before
    assert await _git(['diff', '--name-only'], lane) == 'r.txt'
    assert _pool(git_ops).assignment_for('R') == lane
    assert _record(git_ops, lane) == (RecordState.ASSIGNED, 'R', 'task/R')

    await _acquires_after_holder_leaves(git_ops, 'R', start_ref, lane, 'reuse', caplog)


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_recycle_refuses_a_held_lane_before_resetting_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _acquired(git_ops, 'A', start_ref)
    await git_ops.release_warm_lane(lane, 'A')
    before = await _lane_snapshot(lane)

    with foreign_lane_lock(lane_lock_path(lane)):
        result = await git_ops.acquire_warm_lane('C', start_ref)

    assert result is WarmLaneUnavailable.LANE_LOCK_CONTENDED
    assert await _lane_snapshot(lane) == before
    assert await _branch_tip(repo, 'task/C') is None
    assert _pool(git_ops).state(lane) is PoolState.FREE
    assert _record(git_ops, lane) == (RecordState.RELEASED, None, 'task/C')

    await _acquires_after_holder_leaves(git_ops, 'C', start_ref, lane, 'recycle', caplog)


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_create_once_refuses_a_held_lane_before_creating_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = _pool(git_ops).lane_paths()[0]

    with foreign_lane_lock(lane_lock_path(lane)):
        result = await git_ops.acquire_warm_lane('N', start_ref)

    assert result is WarmLaneUnavailable.LANE_LOCK_CONTENDED
    assert not lane.exists()
    assert await _branch_tip(repo, 'task/N') is None
    assert _pool(git_ops).state(lane) is PoolState.FREE
    assert _record(git_ops, lane) == (RecordState.RELEASED, None, 'task/N')

    await _acquires_after_holder_leaves(
        git_ops, 'N', start_ref, lane, 'create_once_fresh', caplog,
    )


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_create_worktree_requeues_a_held_lane_as_lock_contention(
    tmp_path: Path,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _stage_reattach_scene(git_ops, repo, tmp_path, start_ref)

    with foreign_lane_lock(lane_lock_path(lane)), pytest.raises(WarmLaneLockContention):
        await git_ops.create_worktree('B')


async def _stealable_lanes(git_ops: GitOps, start_ref: str) -> list[Path]:
    """Fill a two-lane pool with undispatched tasks, so both lanes are stealable.

    The pool steals oldest first, so ``lanes[0]`` is the first lane stolen.
    """
    lanes = [await _acquired(git_ops, victim, start_ref) for victim in ('V0', 'V1')]

    async def _every_candidate(candidates: list[str]) -> set[str]:
        return set(candidates)

    git_ops.warm_lane_reclaim_candidate_provider = _every_candidate
    git_ops.warm_lane_dispatched_predicate = lambda _branch: False
    return lanes


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_a_stolen_lane_whose_lock_is_held_is_passed_over_for_a_free_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path, pool_size=2)
    held, healthy = await _stealable_lanes(git_ops, start_ref)
    held_before = await _lane_snapshot(held)

    with (
        caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        foreign_lane_lock(lane_lock_path(held)),
    ):
        info = await git_ops.acquire_warm_lane('Z', start_ref)

    assert isinstance(info, WorktreeInfo), f'acquire of Z failed: {info!r}'
    assert info.path == healthy
    assert _pool(git_ops).assignment_for('Z') == healthy
    assert f'stolen lane {held} failed to provision' in caplog.text, caplog.text
    assert await _lane_snapshot(held) == held_before


@pytest.mark.defect(DEFECT)
@pytest.mark.asyncio
async def test_a_stolen_lane_whose_lock_is_held_is_retried_on_another_lane(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path, pool_size=2)
    lanes = await _stealable_lanes(git_ops, start_ref)
    heads = [(await _lane_snapshot(lane))[0] for lane in lanes]

    with (
        caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        foreign_lane_lock(lane_lock_path(lanes[0])),
        foreign_lane_lock(lane_lock_path(lanes[1])),
    ):
        result = await git_ops.acquire_warm_lane('Z', start_ref)

    assert result is WarmLaneUnavailable.STEAL_FAILED
    assert 'acquire_warm_lane: steal-retry' in caplog.text, caplog.text
    assert 'lane_lock_contended' in caplog.text, caplog.text
    assert [(await _lane_snapshot(lane))[0] for lane in lanes] == heads
    assert await _branch_tip(repo, 'task/Z') is None


def _make_lane_lock_unopenable(lane: Path) -> None:
    lock_path = lane_lock_path(lane)
    lock_path.unlink(missing_ok=True)
    lock_path.mkdir(parents=True)


@pytest.mark.asyncio
async def test_an_unopenable_lane_lock_faults_a_fresh_allocation_untouched(
    tmp_path: Path,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = _pool(git_ops).lane_paths()[0]
    _make_lane_lock_unopenable(lane)

    result = await git_ops.acquire_warm_lane('N', start_ref)

    assert result is WarmLaneUnavailable.FAULT
    assert not lane.exists()
    assert await _branch_tip(repo, 'task/N') is None
    assert _pool(git_ops).state(lane) is PoolState.FREE


@pytest.mark.asyncio
async def test_an_unopenable_lane_lock_faults_a_reuse_hit_and_keeps_the_assignment(
    tmp_path: Path,
) -> None:
    git_ops, repo, start_ref = await _scene(tmp_path)
    lane = await _acquired(git_ops, 'R', start_ref)
    await _commit_file(lane, 'r.txt', 'one\n')
    (lane / 'r.txt').write_text('two\n')
    before = await _lane_snapshot(lane)
    _make_lane_lock_unopenable(lane)

    result = await git_ops.acquire_warm_lane('R', start_ref)

    assert result is WarmLaneUnavailable.FAULT
    assert await _lane_snapshot(lane) == before
    assert await _git(['diff', '--name-only'], lane) == 'r.txt'
    assert _pool(git_ops).assignment_for('R') == lane
