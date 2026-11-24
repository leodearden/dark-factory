"""Persistent task-verify lanes on the executing host.

``orchestrator verify-task`` claims the first free lane ``<task_verify_lane_root>/_task-verify-<k>``,
brings it to the commit under test while keeping the project's build directories, and runs
there. When no lane can be used it runs in a throwaway worktree, as before, and says why.
PRD: plans/task-verify-lanes-prd.md §5 C2–C7.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from shared.git_async import run_git

from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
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
class _Claimed:
    """A claim, and the lane lock it holds (None for a throwaway claim)."""

    claim: LaneClaim
    lock_fd: int | None = None


@contextlib.asynccontextmanager
async def claim_task_verify_lane(
    config: OrchestratorConfig, git_ops: GitOps, sha: str,
) -> AsyncIterator[LaneClaim]:
    """Yield the lane this verify runs in, held until exit, or a throwaway claim saying why.

    Never raises before it yields, so no failure ahead of the verify itself
    becomes a non-zero exit (C6). With lanes off it touches nothing.
    """
    if config.git.task_verify_lanes == 0:
        yield LaneClaim.throwaway()
        return
    claimed = await _claim_first_free_lane(config, git_ops, sha)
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
    lane_root = Path(config.git.task_verify_lane_root)
    if not _marker_names_this_checkout(lane_root, Path(config.project_root)):
        return _throwaway(LaneNote.LANE_ROOT_UNAVAILABLE)
    for k in range(config.git.task_verify_lanes):
        lane = lane_path(lane_root, k)
        fd = acquire_merge_verify_flock(lane_lock_path(lane), 0.0)
        if fd is None:
            continue
        try:
            facts = await _prepare_lane(config, git_ops, lane, sha)
        except BaseException:
            release_merge_verify_flock(fd)
            raise
        return _Claimed(LaneClaim(lane, facts), fd)
    return _throwaway(LaneNote.NO_FREE_LANE)


def _marker_names_this_checkout(lane_root: Path, project_root: Path) -> bool:
    try:
        named = (lane_root / LANE_ROOT_MARKER).read_text().strip()
    except OSError:
        return False
    return named == str(project_root.resolve())


async def _prepare_lane(
    config: OrchestratorConfig, git_ops: GitOps, lane: Path, sha: str,
) -> LaneFacts:
    project_root = Path(config.project_root)
    registered = lane.resolve() in await _registered_worktrees(project_root)
    if registered and lane.is_dir():
        await _reset_in_place(git_ops, lane, sha)
    elif not registered and not lane.exists():
        await _add_lane(project_root, lane, sha)
    else:
        raise RuntimeError(f'task-verify lane {lane}: registered={registered}, present={lane.exists()}')
    kept = any((lane / d).exists() for d in config.git.reap_build_artifact_dirs)
    return LaneFacts(host_lane=lane.name, host_lane_kept=kept)


async def _registered_worktrees(project_root: Path) -> set[Path]:
    result = await _git(['worktree', 'list', '--porcelain'], project_root)
    return {
        Path(line.removeprefix('worktree ')).resolve()
        for line in result.splitlines() if line.startswith('worktree ')
    }


async def _reset_in_place(git_ops: GitOps, lane: Path, sha: str) -> None:
    await _git(['-C', str(lane), 'checkout', '-f', '--detach', sha], None)
    ok, err = await git_ops.clean_retaining_build_artifacts(lane, caller='task_verify_lane')
    if not ok:
        raise RuntimeError(f'task-verify lane {lane}: git clean failed: {err}')


async def _add_lane(project_root: Path, lane: Path, sha: str) -> None:
    lane.parent.mkdir(parents=True, exist_ok=True)
    await _git(['worktree', 'add', '--detach', str(lane), sha], project_root)


async def _git(args: list[str], cwd: Path | None) -> str:
    """Run one git command; return its stdout, raising on failure."""
    result = await run_git(['git', *args], cwd)
    if not result.ok:
        raise RuntimeError(f'git {" ".join(args)} failed (rc={result.returncode}): {result.stderr.strip()}')
    return result.stdout
