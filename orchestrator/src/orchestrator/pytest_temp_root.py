"""A private PYTEST_DEBUG_TEMPROOT per verify leg, removed when the leg ends.

Without one, every pytest session a leg spawns shares the host's default temp
root and its exit hook deletes other sessions' leftovers outside any test
timeout. Why: task 10939 (esc-6986-4,
plans/whole-tree-timeout-study-2026-11-19/REPORT.md §3B). A leg also removes
the roots that legs killed without unwinding left behind, once they are older
than STALE_ROOT_AGE_SECS (task 12088). Roots sit at <tmp>/dfpt-<uid>/<4 hex>,
short enough for a socket in a test's tmp_path to fit the AF_UNIX path limit
(task 12494); the pre-12494 <tmp>/df-pytest-temproots-<uid> dir is reaped the
same way and removed once empty. Every pytest session under a root keeps its
numbered dir until the leg removes the root, so a later session in the leg
never deletes an earlier one's tree (task 11079).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import shlex
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from shared.asyncio_tasks import await_all_through_cancels

logger = logging.getLogger(__name__)

PYTEST_TEMP_ROOT_ENV = 'PYTEST_DEBUG_TEMPROOT'
PYTEST_ADDOPTS_ENV = 'PYTEST_ADDOPTS'

#: Far more sessions than any leg runs, so no session's exit deletes another's numbered dir.
KEEP_EVERY_SESSION_ADDOPTS = ('-o', 'tmp_path_retention_count=1000000')

_NO_ENV: Mapping[str, str] = MappingProxyType({})

STALE_ROOT_AGE_SECS = 24 * 3600.0

_LEG_DIR_NAME_BYTES = 2
_LEG_DIR_NAME_ATTEMPTS = 100


def _roots_dir_name(prefix: str) -> str:
    return f'{prefix}-{os.getuid()}'


def private_roots_dir() -> Path:
    return Path(tempfile.gettempdir()) / _roots_dir_name('dfpt')


def _legacy_roots_dir_beside(roots_dir: Path) -> Path:
    """Where roots were allocated before task 12494, in *roots_dir*'s temp dir; reaped like it and removed once empty."""
    return roots_dir.with_name(_roots_dir_name('df-pytest-temproots'))


@dataclass(frozen=True)
class PytestTempRoot:
    """One leg's private root; ``path`` None means allocation failed (pytest's default applies)."""

    path: Path | None

    def export_into(
        self, env: Mapping[str, str], *, overlaid_on: Mapping[str, str] = _NO_ENV,
    ) -> dict[str, str]:
        """*env* plus the root and the retention option; *overlaid_on* is what the child lays *env* over."""
        if self.path is None:
            return dict(env)
        addopts = env.get(PYTEST_ADDOPTS_ENV, overlaid_on.get(PYTEST_ADDOPTS_ENV, ''))
        return {
            **env,
            PYTEST_TEMP_ROOT_ENV: str(self.path),
            PYTEST_ADDOPTS_ENV: _with_retention_option(addopts),
        }


def _with_retention_option(addopts: str) -> str:
    if _carries_retention_option(addopts):
        return addopts
    option = shlex.join(KEEP_EVERY_SESSION_ADDOPTS)
    return f'{addopts} {option}' if addopts.strip() else option


def _carries_retention_option(addopts: str) -> bool:
    try:
        tokens = shlex.split(addopts)
    except ValueError:
        return False
    option = list(KEEP_EVERY_SESSION_ADDOPTS)
    return any(tokens[i:i + len(option)] == option for i in range(len(tokens)))


def _allocate() -> Path:
    parent = private_roots_dir()
    parent.mkdir(mode=0o700, exist_ok=True)
    _require_private_dir(parent)
    return _make_leg_dir(parent)


def _make_leg_dir(parent: Path) -> Path:
    """A new empty directory in *parent* under a short random name; a name already taken is never adopted."""
    for _ in range(_LEG_DIR_NAME_ATTEMPTS):
        leg = parent / secrets.token_hex(_LEG_DIR_NAME_BYTES)
        try:
            os.mkdir(leg, 0o700)
        except FileExistsError:
            continue
        return leg
    raise FileExistsError(f'all {_LEG_DIR_NAME_ATTEMPTS} leg directory names tried in {parent} were taken')


def _allocate_or_warn() -> Path | None:
    try:
        return _allocate()
    except OSError as exc:
        logger.warning(
            "could not allocate a private pytest temp root; running this leg under "
            "pytest's default temp root: %s", exc,
        )
        return None


def _require_private_dir(directory: Path) -> None:
    """Refuse *directory* unless it is a real directory that only this uid can enter."""
    status = directory.lstat()
    if not stat.S_ISDIR(status.st_mode):
        raise NotADirectoryError(f'{directory} is not a real directory')
    if status.st_uid != os.getuid():
        raise PermissionError(f'{directory} is owned by uid {status.st_uid}, not {os.getuid()}')
    if status.st_mode & 0o077:
        raise PermissionError(f'{directory} is open to other users (mode {stat.S_IMODE(status.st_mode):o})')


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


def _remove_tree(path: Path) -> None:
    """Remove *path*, retrying once with its directories made writable; never raises."""
    shutil.rmtree(path, ignore_errors=True)
    if not os.path.lexists(path):
        return
    _make_dirs_user_writable(path)
    shutil.rmtree(path, ignore_errors=True)
    if os.path.lexists(path):
        logger.warning('could not fully remove private pytest temp root %s', path)


def _reap_stale_roots(parent: Path) -> None:
    """Remove each real directory in *parent* older than STALE_ROOT_AGE_SECS; symlinks and files are left alone."""
    try:
        _require_private_dir(parent)
        with os.scandir(parent) as scan:
            entries = list(scan)
    except OSError as exc:
        logger.warning('not reaping stale private pytest temp roots in %s: %s', parent, exc)
        return
    cutoff = time.time() - STALE_ROOT_AGE_SECS
    for entry in entries:
        claimed = _claim_if_stale(entry, cutoff)
        if claimed is not None:
            _remove_tree(claimed)


def _claim_if_stale(entry: os.DirEntry[str], cutoff: float) -> Path | None:
    """Rename a stale root to a name only this call knows, fresh for another day, so exactly one leg removes it."""
    try:
        status = entry.stat(follow_symlinks=False)
        if not (stat.S_ISDIR(status.st_mode) and status.st_mtime < cutoff):
            return None
        claimed = Path(entry.path).with_name(f'.reaping-{uuid.uuid4().hex}')
        os.rename(entry.path, claimed)
        os.utime(claimed, follow_symlinks=False)
        return claimed
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning('could not claim stale private pytest temp root %s for removal: %s', entry.path, exc)
        return None


def _retire_legacy_roots_dir(legacy: Path) -> None:
    if not os.path.lexists(legacy):
        return
    _reap_stale_roots(legacy)
    with contextlib.suppress(OSError):
        os.rmdir(legacy)


def _reap_on_leg_exit(roots_dir: Path) -> None:
    _reap_stale_roots(roots_dir)
    _retire_legacy_roots_dir(_legacy_roots_dir_beside(roots_dir))


async def _remove_through_cancels(loop: asyncio.AbstractEventLoop, path: Path) -> None:
    removal = loop.run_in_executor(None, _remove_tree, path)
    try:
        await await_all_through_cancels([removal])
    finally:
        removal.result()


@contextlib.asynccontextmanager
async def private_pytest_temp_root() -> AsyncIterator[PytestTempRoot]:
    """A fresh root under :func:`private_roots_dir`, removed off the event loop on exit.

    Cancelling the leg, even repeatedly, cuts short neither the allocation nor
    the removal, so a cancelled leg ends with its root gone. Both run as plain
    executor futures, which nothing cancels, not even ``asyncio.run``'s teardown.
    A leg that leaves without an exception then reaps its stale siblings; a
    cancel meanwhile ends the leg's wait, not the reap.
    """
    loop = asyncio.get_running_loop()
    allocation = loop.run_in_executor(None, _allocate_or_warn)
    try:
        await await_all_through_cancels([allocation])
        root = PytestTempRoot(allocation.result())
        yield root
    finally:
        if allocation.done() and (path := allocation.result()) is not None:
            await _remove_through_cancels(loop, path)
    if root.path is not None:
        await loop.run_in_executor(None, _reap_on_leg_exit, root.path.parent)
