"""Reclaims terminal tasks' ``.task-meta/task-<id>/`` roots once their last write ages
past a grace (plans/task-meta-task-keying-prd.md M5).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import stat
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from escalation.models import TaskMetaGcFailureFacts

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import TASK_META_DIRNAME
from orchestrator.critical_gate import critical_filing_gate
from orchestrator.sentinel_l1 import SentinelL1
from orchestrator.task_status import TERMINAL_STATUSES

logger = logging.getLogger(__name__)

TASK_META_GC_SENTINEL = '__task_meta_gc__'
MAX_FAILED_PATHS_IN_FACTS = 20
_RECOVERED_RESOLUTION = 'a task-meta gc pass completed with no failures'

StatusReader = Callable[[list[str]], Awaitable[tuple[Mapping[str, str], Exception | None]]]


class GcFailureKind(StrEnum):
    LIST = 'list'
    STATUS_READ = 'status_read'
    REMOVE = 'remove'


@dataclass(frozen=True)
class GcFailure:
    kind: GcFailureKind
    path: Path
    errno: int | None
    reason: str


@dataclass(frozen=True)
class TaskMetaGcPass:
    reclaimed: tuple[str, ...] = ()
    failures: tuple[GcFailure, ...] = ()


def _last_write(root: Path) -> float | None:
    """The newest mtime among the root's non-directory entries, else the root's own.

    Directories are skipped because removing an entry re-dates its parent, so a
    removal that failed part-way would otherwise reset the root's grace.
    """
    try:
        root_mtime = root.lstat().st_mtime
    except OSError:
        return None
    file_mtimes: list[float] = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in (*dirnames, *filenames):
            try:
                entry = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if not stat.S_ISDIR(entry.st_mode):
                file_mtimes.append(entry.st_mtime)
    return max(file_mtimes, default=root_mtime)


def _aged_roots(worktree_base: Path, grace_secs: float, now: float) -> dict[str, Path]:
    aged: dict[str, Path] = {}
    for task_id, root in TaskArtifacts.task_roots(worktree_base).items():
        last_write = _last_write(root)
        if last_write is not None and now - last_write >= grace_secs:
            aged[task_id] = root
    return aged


def _failed(kind: GcFailureKind, path: Path, errno: int | None, reason: str) -> TaskMetaGcPass:
    return TaskMetaGcPass(failures=(GcFailure(kind, path, errno, reason),))


def _status_read_failed(path: Path, err: Exception) -> TaskMetaGcPass:
    return _failed(GcFailureKind.STATUS_READ, path, None, str(err))


def _os_failed(kind: GcFailureKind, path: Path, exc: OSError) -> TaskMetaGcPass:
    return _failed(kind, path, exc.errno, exc.strerror or str(exc))


def _merged(passes: Iterable[TaskMetaGcPass]) -> TaskMetaGcPass:
    passes = tuple(passes)
    return TaskMetaGcPass(
        reclaimed=tuple(task_id for p in passes for task_id in p.reclaimed),
        failures=tuple(failure for p in passes for failure in p.failures),
    )


async def _remove_root(task_id: str, root: Path) -> TaskMetaGcPass:
    try:
        await asyncio.to_thread(shutil.rmtree, root)
    except FileNotFoundError as exc:
        if exc.filename is not None and Path(exc.filename) == root:
            return TaskMetaGcPass()
        return _os_failed(GcFailureKind.REMOVE, Path(exc.filename or root), exc)
    except OSError as exc:
        return _os_failed(GcFailureKind.REMOVE, Path(exc.filename or root), exc)
    return TaskMetaGcPass(reclaimed=(task_id,))


async def _reclaim_if_still_terminal(
    task_id: str, root: Path, read_statuses: StatusReader,
) -> TaskMetaGcPass:
    live, err = await read_statuses([task_id])
    if err is not None:
        return _status_read_failed(root, err)
    status = live.get(task_id, '')
    if status not in TERMINAL_STATUSES:
        logger.info('task-meta gc: kept %s, status now %s', root, status or 'unknown')
        return TaskMetaGcPass()
    return await _remove_root(task_id, root)


async def sweep_task_roots(
    worktree_base: Path, *, read_statuses: StatusReader, grace_secs: float, now: float,
) -> TaskMetaGcPass:
    """Remove each aged task root whose task is terminal in a bulk snapshot AND a fresh re-read.

    Never raises on a listing, status-read or removal failure: each is a
    ``GcFailure`` in the result, and one root's failure leaves the others' work intact.
    """
    meta_dir = worktree_base / TASK_META_DIRNAME
    try:
        aged = await asyncio.to_thread(_aged_roots, worktree_base, grace_secs, now)
    except OSError as exc:
        return _os_failed(GcFailureKind.LIST, meta_dir, exc)
    if not aged:
        return TaskMetaGcPass()
    snapshot, err = await read_statuses(sorted(aged))
    if err is not None:
        return _status_read_failed(meta_dir, err)
    return _merged([
        await _reclaim_if_still_terminal(task_id, aged[task_id], read_statuses)
        for task_id in sorted(aged)
        if snapshot.get(task_id, '') in TERMINAL_STATUSES
    ])


def _failure_facts(result: TaskMetaGcPass, streak: int, threshold: int) -> TaskMetaGcFailureFacts:
    return {
        'reclaimed': len(result.reclaimed),
        'consecutive_failed_passes': streak,
        'threshold': threshold,
        'failed_total': len(result.failures),
        'failed': [
            {'kind': f.kind.value, 'path': str(f.path), 'errno': f.errno, 'reason': f.reason}
            for f in result.failures[:MAX_FAILED_PATHS_IN_FACTS]
        ],
    }


class TaskMetaGc:
    """Sweeps one worktree base each pass, and escalates a streak of failed passes (INV-4)."""

    def __init__(
        self,
        worktree_base: Path,
        *,
        read_statuses: StatusReader,
        grace_secs: float,
        failure_threshold: int,
        escalate: Callable[[SentinelL1], None],
        resolve: Callable[[str, str], None],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._worktree_base = worktree_base
        self._read_statuses = read_statuses
        self._grace_secs = grace_secs
        self._failure_threshold = failure_threshold
        self._escalate = escalate
        self._resolve = resolve
        self._clock = clock
        self._failed_passes = 0
        # True at start: a previous process may have stopped with its escalation open.
        self._escalation_may_be_open = True

    async def run_pass(self) -> None:
        result = await sweep_task_roots(
            self._worktree_base,
            read_statuses=self._read_statuses,
            grace_secs=self._grace_secs,
            now=self._clock(),
        )
        for failure in result.failures:
            logger.warning(
                'task-meta gc: %s failed for %s (errno %s): %s',
                failure.kind, failure.path, failure.errno, failure.reason,
            )
        logger.info(
            'task-meta gc: reclaimed %d task roots (%d failed)',
            len(result.reclaimed), len(result.failures),
        )
        if result.failures:
            self._on_failed_pass(result)
        else:
            self._on_clean_pass()

    def _on_failed_pass(self, result: TaskMetaGcPass) -> None:
        self._failed_passes += 1
        if critical_filing_gate(streak=self._failed_passes, threshold=self._failure_threshold):
            self._escalate(self._failure_escalation(result))
            self._escalation_may_be_open = True

    def _on_clean_pass(self) -> None:
        self._failed_passes = 0
        if self._escalation_may_be_open:
            self._escalation_may_be_open = False
            self._resolve(TASK_META_GC_SENTINEL, _RECOVERED_RESOLUTION)

    def _failure_escalation(self, result: TaskMetaGcPass) -> SentinelL1:
        streak = self._failed_passes
        return SentinelL1(
            sentinel=TASK_META_GC_SENTINEL,
            category='infra_issue',
            summary=(
                f'task-meta gc: {streak} consecutive passes failed; '
                f'{len(result.failures)} failures in the last pass'
            ),
            detail=(
                'The last pass\'s reclaimed count and failed paths, each with its errno, '
                'are in task_meta_gc_failure. The next pass with no failures resolves this.'
            ),
            suggested_action='inspect the failed paths and errno in task_meta_gc_failure',
            task_meta_gc_failure=_failure_facts(result, streak, self._failure_threshold),
        )
