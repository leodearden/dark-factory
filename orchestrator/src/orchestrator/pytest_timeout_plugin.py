"""Whether pytest-timeout is provably NOT in play for a pytest command in a worktree.

Where the plugin is absent or blocked, pytest rejects an explicit ``--timeout``
as a usage error (rc=4), and there is no ini ``timeout`` default for such a
flag to override, so a caller that injects one must ask here first. Unknown is
never "ruled out".
"""

from __future__ import annotations

import functools
import posixpath
import tomllib
from collections.abc import Callable

from orchestrator.verify_cmd import VerifyCmd
from orchestrator.verify_plan import escapes_reader_root, governing_addopts

_PLUGIN_BLOCKS = frozenset({'no:timeout', '-pno:timeout'})
_PACKAGE = 'pytest-timeout'
_LOCK_ENTRY = f'name = "{_PACKAGE}"'


def pytest_timeout_ruled_out(cmd: VerifyCmd, worktree_reader: Callable[[str], str | None]) -> bool:
    """True when *cmd*'s argv or governing addopts block the plugin, or a ``uv run`` *cmd*'s nearest uv.lock omits it.

    A uv.lock describes only the environment ``uv run`` syncs; a bare ``pytest``
    resolves on PATH, so its lock proves nothing.
    """
    if _PLUGIN_BLOCKS.intersection(cmd.base_flags):
        return True
    if _PLUGIN_BLOCKS.intersection(governing_addopts(cmd, worktree_reader)):
        return True
    if cmd.uv_project is None:
        return False
    return _lock_omits_plugin(_nearest_uv_lock(cmd, worktree_reader))


def _nearest_uv_lock(cmd: VerifyCmd, read: Callable[[str], str | None]) -> str | None:
    """The text of the first ``uv.lock`` walking up from uv's project dir to the reader root.

    uv resolves ``--project`` relative to ``--directory``. A start that is
    absolute or escapes the root is refused rather than walked.
    """
    directory = posixpath.normpath(posixpath.join(cmd.cwd_rel or '.', cmd.uv_project or '.'))
    if escapes_reader_root(directory):
        return None
    while True:
        text = read('uv.lock' if directory == '.' else posixpath.join(directory, 'uv.lock'))
        if text is not None:
            return text
        if directory == '.':
            return None
        directory = posixpath.dirname(directory) or '.'


def _lock_omits_plugin(text: str | None) -> bool:
    """True when *text* is a parseable uv.lock whose package list names no pytest-timeout.

    uv writes every package as ``name = "<name>"``, so a lock carrying that
    line for the plugin answers without the parse, which costs ~100 ms on a
    large lock.
    """
    if text is None or _LOCK_ENTRY in text:
        return False
    return _parsed_lock_omits_plugin(text)


@functools.lru_cache(maxsize=4)
def _parsed_lock_omits_plugin(text: str) -> bool:
    try:
        packages = tomllib.loads(text).get('package')
    except tomllib.TOMLDecodeError:
        return False
    if not isinstance(packages, list):
        return False
    return not any(isinstance(package, dict) and package.get('name') == _PACKAGE for package in packages)
