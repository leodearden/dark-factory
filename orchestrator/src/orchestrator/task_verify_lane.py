"""Persistent task-verify lanes on the executing host.

``orchestrator verify-task`` claims the first free lane ``<task_verify_lane_root>/_task-verify-<k>``,
brings it to the commit under test while keeping the project's build directories, and runs
there. When no lane can be used it runs in a throwaway worktree, as before, and says why.
The same module answers ``orchestrator verify-lanes status | reset``.
PRD: plans/task-verify-lanes-prd.md §5 C2–C7, C10.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import logging
import os
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from shared.git_async import run_git
from shared.proc_group import scan_process_groups_under_path

from orchestrator.tree_removal import remove_tree
from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
    lane_lock_holder_pids_strict,
    lane_lock_path,
    release_merge_verify_flock,
)

if TYPE_CHECKING:
    from orchestrator.config import OrchestratorConfig
    from orchestrator.git_ops import GitOps
    from orchestrator.verify import VerifyResult

logger = logging.getLogger(__name__)

LANE_ROOT_MARKER = '.task-verify-lane-root'
LANE_NAME_PREFIX = '_task-verify-'
LANE_DRAIN_WAIT_SECS = 60.0
LANE_DRAIN_POLL_SECS = 1.0


@dataclass(frozen=True)
class DrainClock:
    """The time the drain wait reads and spends (C4 step 1)."""

    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


LANE_DRAIN_CLOCK = DrainClock()


class LaneNote(enum.StrEnum):
    """What ``VerifyResult.host_lane_note`` may say (C7)."""

    NONE = ''
    NO_FREE_LANE = 'no_free_lane'
    LANE_ROOT_UNAVAILABLE = 'lane_root_unavailable'
    LANE_PREPARE_FAILED = 'lane_prepare_failed'
    KEPT_DROPPED_LOW_DISK = 'kept_dropped_low_disk'
    LANE_RECREATED = 'lane_recreated'


FALLBACK_REASONS: frozenset[LaneNote] = frozenset({
    LaneNote.NO_FREE_LANE, LaneNote.LANE_ROOT_UNAVAILABLE, LaneNote.LANE_PREPARE_FAILED,
})


@dataclass(frozen=True)
class LaneFacts:
    """The three lane fields a task verify's result carries (C7)."""

    host_lane: str = ''
    host_lane_kept: bool = False
    host_lane_note: LaneNote = LaneNote.NONE

    def applied_to(self, result: VerifyResult) -> VerifyResult:
        return dataclasses.replace(
            result,
            host_lane=self.host_lane,
            host_lane_kept=self.host_lane_kept,
            host_lane_note=self.host_lane_note,
        )


@dataclass(frozen=True)
class LaneClaim:
    """Where verify-task runs: a held lane (*path* set) or a throwaway worktree (*path* None)."""

    path: Path | None
    facts: LaneFacts

    def __post_init__(self) -> None:
        facts = self.facts
        if self.path is not None:
            if facts.host_lane != self.path.name or facts.host_lane_note in FALLBACK_REASONS:
                raise ValueError(
                    'a claimed lane names itself and carries no fallback reason: '
                    f'path={self.path}, facts={facts}'
                )
        elif facts.host_lane or facts.host_lane_kept or facts.host_lane_note not in (
            FALLBACK_REASONS | {LaneNote.NONE}
        ):
            raise ValueError(
                'a throwaway run names no lane, keeps nothing and carries only a '
                f'fallback reason: facts={facts}'
            )

    @classmethod
    def throwaway(cls, note: LaneNote = LaneNote.NONE) -> LaneClaim:
        return cls(None, LaneFacts(host_lane_note=note))


def lane_path(lane_root: Path, k: int) -> Path:
    """Lane *k*'s directory: the single home of lane naming (C3)."""
    return lane_root / f'{LANE_NAME_PREFIX}{k}'


def is_lane_name(name: str) -> bool:
    index = name.removeprefix(LANE_NAME_PREFIX)
    return index != name and index.isdecimal()


@dataclass(frozen=True)
class LaneRootCheck:
    """C1 and C2 for the configured lane root: may it hold lanes, and if not, why."""

    lane_root: Path
    marker_valid: bool
    problem: str = ''

    @property
    def usable(self) -> bool:
        return not self.problem


def check_lane_root(config: OrchestratorConfig, worktree_base: Path) -> LaneRootCheck:
    """Read-only: the root must be absolute, outside *worktree_base*, and marked for this checkout."""
    configured = config.git.task_verify_lane_root
    lane_root = Path(configured)
    if not lane_root.is_absolute():
        return LaneRootCheck(lane_root, False, f'task_verify_lane_root {configured!r} is not absolute')
    marker_valid, marker_problem = _read_marker(lane_root, Path(config.project_root))
    if lane_root.resolve().is_relative_to(worktree_base.resolve()):
        return LaneRootCheck(
            lane_root, marker_valid, f'{lane_root} is inside the worktree base {worktree_base}',
        )
    return LaneRootCheck(lane_root, marker_valid, marker_problem)


def _read_marker(lane_root: Path, project_root: Path) -> tuple[bool, str]:
    marker = lane_root / LANE_ROOT_MARKER
    expected = str(project_root.resolve())
    try:
        named = marker.read_text().strip()
    except (OSError, UnicodeDecodeError) as exc:
        return False, f'cannot read {marker}: {exc}'
    if named != expected:
        return False, f'{marker} names {named!r}, not this checkout {expected!r}'
    return True, ''


@dataclass(frozen=True)
class _Claimed:
    """A claim, and the lane lock it holds (None for a throwaway claim)."""

    claim: LaneClaim
    lock_fd: int | None = None


class _Skipped(enum.Enum):
    """Why one lane's turn in the claim scan did not claim it."""

    BUSY = enum.auto()
    FAILED = enum.auto()


@contextlib.asynccontextmanager
async def claim_task_verify_lane(
    config: OrchestratorConfig, git_ops: GitOps, sha: str,
) -> AsyncIterator[LaneClaim]:
    """Yield the lane this verify runs in, held until exit, or a throwaway claim saying why.

    Never raises before it yields, so no failure ahead of the verify itself
    becomes a non-zero exit (C6); every throwaway claim holds no lock. With
    lanes off it touches nothing.
    """
    if config.git.task_verify_lanes == 0:
        yield LaneClaim.throwaway()
        return
    try:
        claimed = await _claim_first_free_lane(config, git_ops, sha)
    except Exception:
        logger.warning('task-verify lane claim failed; running in a throwaway worktree', exc_info=True)
        claimed = _throwaway(LaneNote.LANE_PREPARE_FAILED)
    try:
        yield claimed.claim
    finally:
        if claimed.lock_fd is not None:
            release_merge_verify_flock(claimed.lock_fd)


def _throwaway(note: LaneNote) -> _Claimed:
    return _Claimed(LaneClaim.throwaway(note))


async def _claim_first_free_lane(
    config: OrchestratorConfig, git_ops: GitOps, sha: str,
) -> _Claimed:
    root = check_lane_root(config, git_ops.worktree_base)
    if not root.usable:
        logger.warning('task-verify lanes unavailable: %s', root.problem)
        return _throwaway(LaneNote.LANE_ROOT_UNAVAILABLE)
    if not await _is_commit(Path(config.project_root), sha):
        logger.warning('task-verify lanes: %s is not a commit here; leaving every lane untouched', sha)
        return _throwaway(LaneNote.LANE_PREPARE_FAILED)
    any_failed = False
    for k in range(config.git.task_verify_lanes):
        turn = await _try_lane(config, git_ops, lane_path(root.lane_root, k), sha)
        if isinstance(turn, _Claimed):
            return turn
        any_failed = any_failed or turn is _Skipped.FAILED
    return _throwaway(LaneNote.LANE_PREPARE_FAILED if any_failed else LaneNote.NO_FREE_LANE)


async def _try_lane(
    config: OrchestratorConfig, git_ops: GitOps, lane: Path, sha: str,
) -> _Claimed | _Skipped:
    """Lock and prepare *lane*; the lock is released again unless the lane is claimed."""
    try:
        fd = acquire_merge_verify_flock(lane_lock_path(lane), 0.0)
    except OSError:
        logger.warning('task-verify lane %s: cannot open its lock', lane, exc_info=True)
        return _Skipped.FAILED
    if fd is None:
        return _Skipped.BUSY
    try:
        facts = await _prepare_lane(config, git_ops, lane, sha)
    except Exception:
        release_merge_verify_flock(fd)
        logger.warning('task-verify lane %s: prepare failed', lane, exc_info=True)
        return _Skipped.FAILED
    except BaseException:
        release_merge_verify_flock(fd)
        raise
    return _Claimed(LaneClaim(lane, facts), fd)


async def _is_commit(project_root: Path, sha: str) -> bool:
    result = await run_git(['git', 'rev-parse', '--verify', '--quiet', f'{sha}^{{commit}}'], project_root)
    return result.ok


async def _prepare_lane(
    config: OrchestratorConfig, git_ops: GitOps, lane: Path, sha: str,
) -> LaneFacts:
    """C4 under the held lock: drain, the floor, the tree at *sha*, then recover once."""
    project_root = Path(config.project_root)
    await _wait_for_drain(lane)
    note = await _apply_free_space_floor(config, lane)
    try:
        await _bring_to_commit(project_root, git_ops, lane, sha)
    except Exception:
        logger.warning('task-verify lane %s: cannot bring it to %s; recreating it', lane, sha, exc_info=True)
        await _drop_registration(project_root, lane)
        await _add_lane(project_root, lane, sha)
        note = LaneNote.LANE_RECREATED
    return LaneFacts(host_lane=lane.name, host_lane_kept=_has_kept_dirs(config, lane), host_lane_note=note)


class LaneStillReferencedError(RuntimeError):
    """A lane some process still used when the drain wait ran out (C4 step 1)."""


async def _wait_for_drain(lane: Path) -> None:
    """Wait, bounded, until no other process group references *lane*; those processes are never touched.

    Compiles a cancelled verify started through a shared sccache server share
    that server's process group, so killing them would kill every project's
    builds (PRD §4 decision 8).
    """
    if not lane.is_dir():
        return
    clock = LANE_DRAIN_CLOCK
    deadline = clock.monotonic() + LANE_DRAIN_WAIT_SECS
    while True:
        pgids = await asyncio.to_thread(_other_process_groups_in, lane)
        if not pgids:
            return
        if clock.monotonic() >= deadline:
            raise LaneStillReferencedError(
                f'task-verify lane {lane} is still used by process groups {sorted(pgids)}'
            )
        await clock.sleep(LANE_DRAIN_POLL_SECS)


def _other_process_groups_in(lane: Path) -> set[int]:
    """Process groups other than the caller's that reference *lane*: read-only, never raises."""
    return scan_process_groups_under_path(lane, exclude_pgids={os.getpgrp()})


async def _apply_free_space_floor(config: OrchestratorConfig, lane: Path) -> LaneNote:
    floor_gib = config.git.task_verify_lane_min_free_gib
    if floor_gib == 0 or shutil.disk_usage(lane.parent).free >= floor_gib * 2 ** 30:
        return LaneNote.NONE
    await _drop_kept_dirs(config, lane)
    return LaneNote.KEPT_DROPPED_LOW_DISK


def _has_kept_dirs(config: OrchestratorConfig, lane: Path) -> bool:
    return any((lane / kept_dir).exists() for kept_dir in config.git.reap_build_artifact_dirs)


async def _drop_kept_dirs(config: OrchestratorConfig, lane: Path) -> None:
    for kept_dir in config.git.reap_build_artifact_dirs:
        await remove_tree(lane / kept_dir)


@dataclass(frozen=True)
class _LaneState:
    registered: bool
    locked: bool
    present: bool


async def _bring_to_commit(project_root: Path, git_ops: GitOps, lane: Path, sha: str) -> None:
    """C4 step 3: a locked registration is stale, whatever its directory holds."""
    state = await _lane_state(project_root, lane)
    if state.registered and state.present and not state.locked:
        await _reset_in_place(git_ops, lane, sha)
        return
    if state.registered:
        await _drop_registration(project_root, lane)
    elif state.present:
        await remove_tree(lane)
    await _add_lane(project_root, lane, sha)


async def _lane_state(project_root: Path, lane: Path) -> _LaneState:
    attributes = await _registration(project_root, lane)
    return _LaneState(
        registered=attributes is not None,
        locked=attributes is not None and any(a.split(' ', 1)[0] == 'locked' for a in attributes),
        present=lane.is_dir(),
    )


async def _registration(project_root: Path, lane: Path) -> list[str] | None:
    """*lane*'s attribute lines in ``git worktree list --porcelain``, or None when unregistered."""
    porcelain = await _git(['worktree', 'list', '--porcelain'], project_root)
    for block in porcelain.split('\n\n'):
        header, *attributes = block.strip().splitlines() or ['']
        path = header.removeprefix('worktree ')
        if path != header and Path(path).resolve() == lane.resolve():
            return attributes
    return None


async def _reset_in_place(git_ops: GitOps, lane: Path, sha: str) -> None:
    toplevel = (await _git(['-C', str(lane), 'rev-parse', '--show-toplevel'], None)).strip()
    if Path(toplevel).resolve() != lane.resolve():
        raise RuntimeError(f'task-verify lane {lane} is not its own worktree: git resolves it to {toplevel}')
    index_lock = Path((await _git(['-C', str(lane), 'rev-parse', '--git-path', 'index.lock'], None)).strip())
    (index_lock if index_lock.is_absolute() else lane / index_lock).unlink(missing_ok=True)
    await _git(['-C', str(lane), 'checkout', '-f', '--detach', sha], None)
    ok, err = await git_ops.clean_retaining_build_artifacts(lane, caller='task_verify_lane')
    if not ok:
        raise RuntimeError(f'task-verify lane {lane}: git clean failed: {err}')


async def _drop_registration(project_root: Path, lane: Path) -> None:
    """Directory first: git refuses to remove a locked registration whose directory lacks .git."""
    await remove_tree(lane)
    await run_git(['git', 'worktree', 'remove', '--force', '--force', str(lane)], project_root)
    await _git(['worktree', 'prune'], project_root)


async def _add_lane(project_root: Path, lane: Path, sha: str) -> None:
    lane.parent.mkdir(parents=True, exist_ok=True)
    await _git(['worktree', 'add', '--detach', str(lane), sha], project_root)


async def _git(args: list[str], cwd: Path | None) -> str:
    """Run one git command; return its stdout, raising on failure."""
    result = await run_git(['git', *args], cwd)
    if not result.ok:
        raise RuntimeError(f'git {" ".join(args)} failed (rc={result.returncode}): {result.stderr.strip()}')
    return result.stdout


# ---------------------------------------------------------------------------
# `orchestrator verify-lanes status | reset` (C10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LaneStatus:
    name: str
    exists: bool
    locked: bool | None
    referenced: bool
    has_kept_dirs: bool

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class LaneRootStatus:
    root: LaneRootCheck
    lanes: tuple[LaneStatus, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'lane_root': str(self.root.lane_root),
            'marker_valid': self.root.marker_valid,
            'root_usable': self.root.usable,
            'lanes': [lane.to_dict() for lane in self.lanes],
        }


class LaneResetOutcome(enum.StrEnum):
    RESET = 'reset'
    SKIPPED_LOCKED = 'skipped_locked'
    SKIPPED_REFERENCED = 'skipped_referenced'
    SKIPPED_LOCK_ERROR = 'skipped_lock_error'


@dataclass(frozen=True)
class LaneResetReport:
    root: LaneRootCheck
    lanes: tuple[tuple[str, LaneResetOutcome], ...]

    @property
    def all_reset(self) -> bool:
        return all(outcome is LaneResetOutcome.RESET for _, outcome in self.lanes)

    def to_dict(self) -> dict[str, object]:
        return {
            'lane_root': str(self.root.lane_root),
            'root_usable': self.root.usable,
            'lanes': [{'name': name, 'outcome': outcome} for name, outcome in self.lanes],
        }


def _configured_lanes(config: OrchestratorConfig, root: LaneRootCheck) -> list[Path]:
    return [lane_path(root.lane_root, k) for k in range(config.git.task_verify_lanes)]


def lane_status(config: OrchestratorConfig, git_ops: GitOps) -> LaneRootStatus:
    """Read-only: no lane lock is taken and no file is created; an unusable root lists no lanes."""
    root = check_lane_root(config, git_ops.worktree_base)
    if not root.usable:
        return LaneRootStatus(root, ())
    return LaneRootStatus(root, tuple(
        LaneStatus(
            name=lane.name,
            exists=lane.is_dir(),
            locked=_lock_is_held(lane),
            referenced=lane.is_dir() and bool(_other_process_groups_in(lane)),
            has_kept_dirs=_has_kept_dirs(config, lane),
        )
        for lane in _configured_lanes(config, root)
    ))


def _lock_is_held(lane: Path) -> bool | None:
    """From the kernel lock table; None when it cannot be read (the fail-safe read would say free)."""
    lock = lane_lock_path(lane)
    if not lock.exists():
        return False
    try:
        return bool(lane_lock_holder_pids_strict(lock))
    except OSError:
        logger.warning('task-verify lane %s: cannot read its lock holders', lane, exc_info=True)
        return None


async def reset_lanes(config: OrchestratorConfig, git_ops: GitOps) -> LaneResetReport:
    """Drop each free, unreferenced lane's kept directories; an unusable root is left untouched."""
    root = check_lane_root(config, git_ops.worktree_base)
    if not root.usable:
        return LaneResetReport(root, ())
    outcomes = [
        (lane.name, await _reset_lane(config, lane)) for lane in _configured_lanes(config, root)
    ]
    return LaneResetReport(root, tuple(outcomes))


async def _reset_lane(config: OrchestratorConfig, lane: Path) -> LaneResetOutcome:
    try:
        fd = acquire_merge_verify_flock(lane_lock_path(lane), 0.0)
    except OSError:
        logger.warning('task-verify lane %s: cannot open its lock', lane, exc_info=True)
        return LaneResetOutcome.SKIPPED_LOCK_ERROR
    if fd is None:
        return LaneResetOutcome.SKIPPED_LOCKED
    try:
        if lane.is_dir() and await asyncio.to_thread(_other_process_groups_in, lane):
            return LaneResetOutcome.SKIPPED_REFERENCED
        await _drop_kept_dirs(config, lane)
        return LaneResetOutcome.RESET
    finally:
        release_merge_verify_flock(fd)
