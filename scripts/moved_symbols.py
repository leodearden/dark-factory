"""Which top-level definitions one landing moved from one Python file to another.

Read from git alone: the landing's diff against its first parent, and the
blobs on both sides of it. Nothing is read from commit-message text.
"""

from __future__ import annotations

import ast
import functools
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from scrubbed_git import GitRoot, git_output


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

    @functools.cached_property
    def sources(self) -> frozenset[str]:
        """Old paths code moved out of: any with a moved symbol, and any vacated with a destination."""
        vacated_with_destination = {path for path in self.vacated if self.destinations(path)}
        return frozenset({moved.old_path for moved in self.symbols} | vacated_with_destination)

    def destinations(self, old_path: str) -> frozenset[str]:
        """Every path that received a symbol from *old_path*, plus its rename target."""
        received = {moved.new_path for moved in self.symbols if moved.old_path == old_path}
        renamed_to = self.renames.get(old_path)
        return frozenset(received | ({renamed_to} if renamed_to else set()))


class _Kind(StrEnum):
    FUNCTION = 'function'
    CLASS = 'class'
    METHOD = 'method'
    CONSTANT = 'constant'
    TYPE_ALIAS = 'type_alias'


@dataclass(frozen=True)
class _Definition:
    """What a top-level name is bound to: its kind, and for a constant or alias its value's AST."""

    kind: _Kind
    value: str = ''


def top_level_symbols(source: str) -> frozenset[str]:
    """The module-level functions, classes, ``Class.method``s and constants *source* defines.

    Dunders are left out. Source that does not parse defines nothing.
    """
    return frozenset(_top_level_definitions(source))


def _top_level_definitions(source: str) -> dict[str, _Definition]:
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    return {
        name: definition
        for node in module.body
        for name, definition in _definitions_in(node)
        if not _is_dunder(name.rpartition('.')[2])
    }


def _definitions_in(node: ast.stmt) -> Iterator[tuple[str, _Definition]]:
    match node:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
            yield name, _Definition(_Kind.FUNCTION)
        case ast.ClassDef(name=name, body=body):
            yield name, _Definition(_Kind.CLASS)
            for member in body:
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                    yield f'{name}.{member.name}', _Definition(_Kind.METHOD)
        case ast.Assign(targets=targets, value=value):
            constant = _Definition(_Kind.CONSTANT, ast.dump(value))
            yield from ((target.id, constant) for target in targets if isinstance(target, ast.Name))
        case ast.AnnAssign(target=ast.Name(id=name), value=value):
            yield name, _Definition(_Kind.CONSTANT, ast.dump(value) if value is not None else '')
        case _ if sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias):
            yield node.name.id, _Definition(_Kind.TYPE_ALIAS, ast.dump(node.value))


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith('__') and name.endswith('__')


def symbols_at(root: GitRoot, commit: str, path: str) -> frozenset[str]:
    """``top_level_symbols`` of *path* as it is at *commit*; empty when *commit* has no such path.

    A git read that fails raises: only a path *commit*'s tree does not list
    reads as absent.
    """
    listed = git_output(root, 'ls-tree', '-z', '--full-tree', '--name-only', commit, '--', path)
    if path not in listed.split('\0'):
        return frozenset()
    return top_level_symbols(_blob(root, commit, path))


def landing_moves(root: GitRoot, landing: str) -> LandingMoves:
    """The symbols *landing* moved between .py files, against its first parent.

    A symbol moved from A to B when it left A's top-level definitions and
    appeared in B's bound the same way: the same kind of definition, and for a
    constant or alias an equal value. A root commit moves nothing.
    """
    sha, parent = _commit_and_first_parent(root, landing)
    if parent is None:
        return LandingMoves(sha, '', (), frozenset(), {})
    changes = _tree_changes(root, parent, sha)
    before = {path: _top_level_definitions(_blob(root, parent, path)) for path in changes.before}
    after = {path: _top_level_definitions(_blob(root, sha, path)) for path in changes.after}
    left = {path: _absent_from(defined, after.get(path, {})) for path, defined in before.items()}
    appeared = {path: _absent_from(defined, before.get(path, {})) for path, defined in after.items()}
    symbols = sorted(
        MovedSymbol(old, name, new)
        for old, gone in left.items()
        for new, arrived in appeared.items()
        if new != old
        for name, definition in gone.items()
        if arrived.get(name) == definition
    )
    return LandingMoves(sha, parent, tuple(symbols), changes.vacated, changes.renames)


def _absent_from(defined: Mapping[str, _Definition], other: Mapping[str, _Definition]) -> dict[str, _Definition]:
    return {name: definition for name, definition in defined.items() if name not in other}


def _blob(root: GitRoot, commit: str, path: str) -> str:
    return git_output(root, 'cat-file', 'blob', f'{commit}:{path}')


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
    fields = iter(git_output(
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
    sha, *parents = git_output(root, 'rev-list', '--parents', '-n', '1', landing).split()
    return sha, (parents[0] if parents else None)
