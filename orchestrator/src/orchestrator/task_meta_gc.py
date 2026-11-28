"""Reclaims terminal tasks' ``.task-meta/task-<id>/`` roots once their last write ages
past a grace (plans/task-meta-task-keying-prd.md M5).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import TASK_META_DIRNAME
from orchestrator.task_status import TERMINAL_STATUSES

logger = logging.getLogger(__name__)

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
    try:
        newest = root.lstat().st_mtime
    except OSError:
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        for name in (*dirnames, *filenames):
            try:
                newest = max(newest, os.lstat(os.path.join(dirpath, name)).st_mtime)
            except OSError:
                continue
    return newest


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
