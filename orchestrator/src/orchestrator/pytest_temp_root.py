"""A private PYTEST_DEBUG_TEMPROOT per verify leg, removed when the leg ends.

Without one, every pytest session a leg spawns shares the host's default temp
root and its exit hook deletes other sessions' leftovers outside any test
timeout. Why: task 10939 (esc-6986-4,
plans/whole-tree-timeout-study-2026-11-19/REPORT.md §3B).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from orchestrator.tree_removal import remove_tree

logger = logging.getLogger(__name__)

PYTEST_TEMP_ROOT_ENV = 'PYTEST_DEBUG_TEMPROOT'


def private_roots_dir() -> Path:
    return Path(tempfile.gettempdir()) / f'df-pytest-temproots-{os.getuid()}'


@dataclass(frozen=True)
class PytestTempRoot:
    """One leg's private root; ``path`` None means allocation failed (pytest's default applies)."""

    path: Path | None

    def export_into(self, env: Mapping[str, str]) -> dict[str, str]:
        if self.path is None:
            return dict(env)
        return {**env, PYTEST_TEMP_ROOT_ENV: str(self.path)}


def _allocate() -> Path:
    parent = private_roots_dir()
    parent.mkdir(mode=0o700, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=parent))


def _make_dirs_user_writable(root: Path) -> None:
    """Make every real directory under *root* user-rwx; symlinks are never followed."""
    with contextlib.suppress(OSError):
        os.chmod(root, 0o700)
    for parent, dirnames, _ in os.walk(root):
        for name in dirnames:
            directory = os.path.join(parent, name)
            if not os.path.islink(directory):
                with contextlib.suppress(OSError):
                    os.chmod(directory, 0o700)


async def _remove_root(path: Path) -> None:
    """Remove *path*, retrying once with its directories made writable; never raises."""
    try:
        await remove_tree(path)
    except OSError:
        await asyncio.to_thread(_make_dirs_user_writable, path)
        await remove_tree(path, ignore_errors=True)


@contextlib.asynccontextmanager
async def private_pytest_temp_root() -> AsyncIterator[PytestTempRoot]:
    """A fresh root under :func:`private_roots_dir`, removed by ``remove_tree`` on exit."""
    path: Path | None
    try:
        path = _allocate()
    except OSError as exc:
        logger.warning(
            "could not allocate a private pytest temp root; running this leg under "
            "pytest's default temp root: %s", exc,
        )
        path = None
    try:
        yield PytestTempRoot(path)
    finally:
        if path is not None:
            await _remove_root(path)
