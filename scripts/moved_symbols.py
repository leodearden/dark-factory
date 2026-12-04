"""Which top-level definitions one landing moved from one Python file to another.

Read from git alone: the landing's diff against its first parent, and the
blobs on both sides of it. Nothing is read from commit-message text.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from git_env import scrubbed_git_env

_GIT_TIMEOUT_S = 60

GitRoot = str | os.PathLike[str]


@dataclass(frozen=True, order=True)
class MovedSymbol:
    """*symbol* left *old_path*'s top-level definitions and appeared in *new_path*'s."""

    old_path: str
    symbol: str
    new_path: str


@dataclass(frozen=True)
class LandingMoves:
    """What *landing* moved, against its first parent *parent*.

    *vacated* holds the .py paths the parent had and the landing does not, and
    *renames* the .py paths git paired with a new path.
    """

    landing: str
    parent: str
    symbols: tuple[MovedSymbol, ...]
    vacated: frozenset[str]
    renames: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'renames', MappingProxyType(dict(self.renames)))

    @property
    def sources(self) -> frozenset[str]:
        """Old paths code moved out of: any with a moved symbol, and any vacated with a destination."""
        vacated_with_destination = {path for path in self.vacated if self.destinations(path)}
        return frozenset({moved.old_path for moved in self.symbols} | vacated_with_destination)

    def destinations(self, old_path: str) -> frozenset[str]:
        """Every path that received a symbol from *old_path*, plus its rename target."""
        received = {moved.new_path for moved in self.symbols if moved.old_path == old_path}
        renamed_to = self.renames.get(old_path)
        return frozenset(received | ({renamed_to} if renamed_to else set()))


def top_level_symbols(source: str) -> frozenset[str]:
    """The module-level functions, classes, ``Class.method``s and constants *source* defines.

    Dunders are left out. Source that does not parse defines nothing.
    """
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError):
        return frozenset()
    names = (name for node in module.body for name in _names_defined_by(node))
    return frozenset(name for name in names if not _is_dunder(name.rpartition('.')[2]))


def _names_defined_by(node: ast.stmt) -> Iterator[str]:
    match node:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
            yield name
        case ast.ClassDef(name=name, body=body):
            yield name
            for member in body:
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                    yield f'{name}.{member.name}'
        case ast.Assign(targets=targets):
            yield from (target.id for target in targets if isinstance(target, ast.Name))
        case ast.AnnAssign(target=ast.Name(id=name)):
            yield name
        case _ if sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias):
            yield node.name.id


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith('__') and name.endswith('__')


def symbols_at(root: GitRoot, commit: str, path: str) -> frozenset[str]:
    """``top_level_symbols`` of *path* as it is at *commit*; empty when *commit* has no such path."""
    shown = _run_git(root, 'cat-file', 'blob', f'{commit}:{path}')
    return top_level_symbols(shown.stdout) if shown.returncode == 0 else frozenset()


def landing_moves(root: GitRoot, landing: str) -> LandingMoves:
    """The symbols *landing* moved between .py files, against its first parent.

    A root commit moves nothing.
    """
    sha, parent = _commit_and_first_parent(root, landing)
    if parent is None:
        return LandingMoves(sha, '', (), frozenset(), {})
    changes = _tree_changes(root, parent, sha)
    side = _SideSymbols(root)
    left = {path: side(parent, path) - side(sha, path) for path in changes.before}
    appeared = {path: side(sha, path) - side(parent, path) for path in changes.after}
    symbols = sorted(
        MovedSymbol(old, name, new)
        for old, gone in left.items()
        for new, arrived in appeared.items()
        if new != old
        for name in gone & arrived
    )
    return LandingMoves(sha, parent, tuple(symbols), changes.vacated, changes.renames)


class _SideSymbols:
    """``symbols_at`` for one repo, each (commit, path) read from git once."""

    def __init__(self, root: GitRoot) -> None:
        self._root = root
        self._read: dict[tuple[str, str], frozenset[str]] = {}

    def __call__(self, commit: str, path: str) -> frozenset[str]:
        key = (commit, path)
        if key not in self._read:
            self._read[key] = symbols_at(self._root, commit, path)
        return self._read[key]


@dataclass(frozen=True)
class _TreeChanges:
    """The changed .py paths that exist *before* (at the parent) and *after* (at the landing)."""

    before: frozenset[str]
    after: frozenset[str]
    renames: Mapping[str, str]

    @property
    def vacated(self) -> frozenset[str]:
        return self.before - self.after


def _tree_changes(root: GitRoot, parent: str, landing: str) -> _TreeChanges:
    fields = iter(_git(
        root, 'diff-tree', '-r', '-M', '-z', '--name-status', '--no-commit-id', parent, landing,
    ).split('\0'))
    before: set[str] = set()
    after: set[str] = set()
    renames: dict[str, str] = {}
    for status in fields:
        if not status:
            continue
        if status[0] in 'RC':
            old, new = next(fields), next(fields)
            after.add(new)
            if status[0] == 'R':
                before.add(old)
                renames[old] = new
            continue
        path = next(fields)
        if status[0] != 'A':
            before.add(path)
        if status[0] != 'D':
            after.add(path)
    return _TreeChanges(
        before=_python_paths(before),
        after=_python_paths(after),
        renames={old: new for old, new in renames.items() if old.endswith('.py')},
    )


def _python_paths(paths: set[str]) -> frozenset[str]:
    return frozenset(path for path in paths if path.endswith('.py'))


def _commit_and_first_parent(root: GitRoot, landing: str) -> tuple[str, str | None]:
    sha, *parents = _git(root, 'rev-list', '--parents', '-n', '1', landing).split()
    return sha, (parents[0] if parents else None)


def _run_git(root: GitRoot, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['git', '-C', os.fspath(root), *args],
        capture_output=True, text=True, errors='surrogateescape',
        timeout=_GIT_TIMEOUT_S, env=scrubbed_git_env(os.environ),
    )


def _git(root: GitRoot, *args: str) -> str:
    completed = _run_git(root, *args)
    completed.check_returncode()
    return completed.stdout
