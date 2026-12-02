"""The environment a test's child interpreter needs to import THIS checkout's workspace packages.

A fresh ``sys.executable`` gets none of the conftest ``sys.path`` inserts. It
resolves first-party code through the venv's editable installs and its own
cwd, so it can bind a namespace package (from a repo-root cwd) or another
checkout's code (on that checkout's venv). :func:`workspace_child_env` puts
every member's ``src`` dir at the front of the child's PYTHONPATH instead.
"""
from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
_MEMBERS_PATH = ('tool', 'uv', 'workspace', 'members')
MEMBERS_KEY = f'[{".".join(_MEMBERS_PATH[:-1])}].{_MEMBERS_PATH[-1]}'


class WorkspaceMembersError(ValueError):
    """A pyproject's workspace members are not a non-empty list of non-empty names."""


def _workspace_members(repo_root: Path) -> tuple[str, ...]:
    pyproject = repo_root / 'pyproject.toml'
    found: object = tomllib.loads(pyproject.read_text(encoding='utf-8'))
    for key in _MEMBERS_PATH:
        found = found.get(key) if isinstance(found, dict) else None
    entries: list[object] = found if isinstance(found, list) else []
    members = tuple(entry for entry in entries if isinstance(entry, str) and entry)
    if not members or len(members) != len(entries):
        raise WorkspaceMembersError(
            f'{pyproject}: {MEMBERS_KEY} must be a non-empty list of non-empty member '
            f'directory names; found {found!r}'
        )
    return members


def workspace_src_dirs(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """Each declared member's ``src`` dir that exists, in declared order."""
    declared = (repo_root / member / 'src' for member in _workspace_members(repo_root))
    return tuple(src for src in declared if src.is_dir())


def workspace_package_names(repo_root: Path = REPO_ROOT) -> frozenset[str]:
    """The regular packages directly under the workspace members' ``src`` dirs."""
    return frozenset(
        init.parent.name
        for src in workspace_src_dirs(repo_root)
        for init in src.glob('*/__init__.py')
    )


def workspace_child_env(
    environ: Mapping[str, str] | None = None, *, repo_root: Path = REPO_ROOT,
) -> dict[str, str]:
    """A copy of *environ* (default ``os.environ``) whose PYTHONPATH leads with the src dirs."""
    env = dict(os.environ if environ is None else environ)
    inherited = env.get('PYTHONPATH')
    entries = [str(src) for src in workspace_src_dirs(repo_root)]
    env['PYTHONPATH'] = os.pathsep.join([*entries, inherited] if inherited else entries)
    return env
