"""What one task's declared files become after a landing moved code out of them.

Pure: a task's declared files and text, the landing's moves and a lookup of
each file's top-level symbols at the landing's parent go in; a RemapDecision
comes out. A task cites a moved-from file's symbol by ``path::Name`` (or
``path::Class.method``, which cites the class), or by a bare name that only
that file defines among the task's declared .py files.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from moved_symbols import LandingMoves, MovedSymbol

SymbolsOf = Callable[[str], frozenset[str]]

_NAME = r'[A-Za-z_]\w*'
_PATH_CHAR = r'[\w./-]'
_ANY_QUALIFIED_CITATION = re.compile(rf'{_PATH_CHAR}+\.py::{_NAME}(?:\.{_NAME})*')
_BARE_IDENTIFIER = re.compile(rf'(?<!\w){_NAME}')
_PLAIN_WORD = re.compile(r'[a-z]+')


def declared_files(metadata: object) -> tuple[str, ...]:
    """The str entries of ``metadata['files']`` when it is a list, else ().

    Mirrors orchestrator/src/orchestrator/scheduler.py::Scheduler._modules_from_files
    until task 9204's shared.declared_files replaces it (tkt_0RXR60P333TV2SHQRCDHT4FG5D).
    """
    files = metadata.get('files') if isinstance(metadata, dict) else None
    if not isinstance(files, list):
        return ()
    return tuple(path for path in files if isinstance(path, str))


class RemapOutcome(StrEnum):
    REPLACE = 'replace'
    ADD = 'add'
    UNCHANGED = 'unchanged'


@dataclass(frozen=True)
class RemapDecision:
    """*new_files* for a task that declared *old_files*, and the moves that justify the change."""

    outcome: RemapOutcome
    old_files: tuple[str, ...]
    new_files: tuple[str, ...]
    justification: tuple[MovedSymbol, ...]


def cited_symbols(
    text: str, path: str, path_symbols: frozenset[str], other_declared_symbols: frozenset[str],
) -> frozenset[str]:
    """The symbol names of *path* that *text* cites: qualified heads plus unique bare names.

    A bare name counts when *path* defines it, no other declared file does, and
    it is not a plain lowercase word.
    """
    qualified = re.compile(rf'(?<!{_PATH_CHAR}){re.escape(path)}::({_NAME})')
    heads = set(qualified.findall(text))
    unqualified_text = _ANY_QUALIFIED_CITATION.sub(' ', text)
    bare = {
        token for token in _BARE_IDENTIFIER.findall(unqualified_text)
        if token in path_symbols
        and token not in other_declared_symbols
        and not _PLAIN_WORD.fullmatch(token)
    }
    return frozenset(heads | bare)


@dataclass(frozen=True)
class _PathRemap:
    outcome: RemapOutcome
    files: tuple[str, ...]
    justification: tuple[MovedSymbol, ...]


def decide_remap(
    declared: Sequence[str], text: str, moves: LandingMoves, symbols_of: SymbolsOf,
) -> RemapDecision:
    """What *declared* becomes after *moves*, given the task's *text*.

    Each declared path code moved out of is remapped on its own, in place; the
    result keeps order and drops repeats. A result equal to *declared* is
    UNCHANGED; otherwise it is REPLACE if any path was replaced, else ADD.
    """
    old_files = tuple(declared)
    remaps = [
        _remap_path(path, text, moves, symbols_of, old_files) if path in moves.sources
        else _PathRemap(RemapOutcome.UNCHANGED, (path,), ())
        for path in old_files
    ]
    new_files = tuple(dict.fromkeys(path for remap in remaps for path in remap.files))
    if new_files == old_files:
        return RemapDecision(RemapOutcome.UNCHANGED, old_files, old_files, ())
    outcomes = {remap.outcome for remap in remaps}
    return RemapDecision(
        RemapOutcome.REPLACE if RemapOutcome.REPLACE in outcomes else RemapOutcome.ADD,
        old_files,
        new_files,
        tuple(moved for remap in remaps for moved in remap.justification),
    )


def _remap_path(
    path: str, text: str, moves: LandingMoves, symbols_of: SymbolsOf, declared: tuple[str, ...],
) -> _PathRemap:
    others = _union(symbols_of(other) for other in declared if other != path and other.endswith('.py'))
    cited = cited_symbols(text, path, symbols_of(path), others)
    moved_out = tuple(moved for moved in moves.symbols if moved.old_path == path)
    cited_moves = tuple(moved for moved in moved_out if moved.symbol in cited)
    cited_destinations = tuple(sorted({moved.new_path for moved in cited_moves}))
    if path in moves.vacated:
        if cited_moves:
            return _PathRemap(RemapOutcome.REPLACE, cited_destinations, cited_moves)
        return _PathRemap(RemapOutcome.REPLACE, tuple(sorted(moves.destinations(path))), moved_out)
    if not cited_moves:
        return _PathRemap(RemapOutcome.UNCHANGED, (path,), ())
    if cited - {moved.symbol for moved in moved_out}:
        return _PathRemap(RemapOutcome.ADD, (path, *cited_destinations), cited_moves)
    return _PathRemap(RemapOutcome.REPLACE, cited_destinations, cited_moves)


def _union(sets: Iterable[frozenset[str]]) -> frozenset[str]:
    return frozenset().union(*sets)
