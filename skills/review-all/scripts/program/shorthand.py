"""What a sitting document may not carry unexplained, derived from the program's own ids.

One family per source of shorthand: the program's stream ids, the home's ruling
ids, the store's task labels, the streams' finding keys, and the plan-internal
seam, question and invariant ids. Nothing in a backticked code span counts, and
a family that may be named in parentheses, as ``(S2)``, passes there.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import program_facts
import questions
import state

_CODE_SPAN = re.compile(r'(`+).+?\1', re.DOTALL)
_NUMBERED = re.compile(r'(\D+)\d+[a-z]?')
_BEFORE, _AFTER = r'(?<!\w)', r'(?!\w)'


@dataclass(frozen=True)
class Hit:
    family: str
    token: str
    allowed_in_parentheses: bool


@dataclass(frozen=True)
class Family:
    """One source of shorthand: its patterns, and whether a parenthesised mention passes."""

    name: str
    patterns: tuple[re.Pattern[str], ...]
    allowed_in_parentheses: bool = False


def _literal(token: str) -> str:
    return _BEFORE + re.escape(token) + _AFTER


def _prefixed(identifier: str) -> str:
    """Every id sharing *identifier*'s letter prefix (``C1`` covers ``C7``); the literal id when it has none."""
    numbered = _NUMBERED.fullmatch(identifier)
    if numbered is None:
        return _literal(identifier)
    return _BEFORE + re.escape(numbered.group(1)) + r'\d+[a-z]?' + _AFTER


def _family(
    name: str, ids: Iterable[str], pattern_of: Callable[[str], str], *, allowed_in_parentheses: bool = False,
) -> Family:
    patterns = sorted({pattern_of(identifier) for identifier in ids if identifier})
    return Family(name, tuple(map(re.compile, patterns)), allowed_in_parentheses)


_ABSENT: Any = object()


def _entry_ids(
    home: program_facts.HomeRead, section: state.ProgramSection, field: str, *, nullable: bool = False,
) -> list[str]:
    """Each *section* entry's *field*, program.json's entries then each amendment's; a StateError naming the
    entry when it is no object whose *field* is text, or null when *nullable*."""
    ids: list[str] = []
    for index, entry in enumerate(program_facts.program_section(home, section)):
        value = entry.get(field, _ABSENT) if isinstance(entry, Mapping) else _ABSENT
        if isinstance(value, str):
            ids.append(value)
        elif value is not None or not nullable:
            shape = 'text or null' if nullable else 'text'
            raise state.StateError(f'{section}[{index}], counting program.json then amend_program lines, is no '
                                   f'object whose {field!r} is {shape}: {entry!r}')
    return ids


def _seam_ids(home: program_facts.HomeRead) -> list[str]:
    return [
        *(seam for stream in home.run.program.streams for seam in stream.seams),
        *_entry_ids(home, state.ProgramSection.SEAMS_EXTRA, 'seam'),
    ]


def _invariant_ids(home: program_facts.HomeRead) -> list[str]:
    return _entry_ids(home, state.ProgramSection.INVARIANTS, 'inv_id', nullable=True)


def _masked(text: str) -> str:
    """*text* with every code span blanked, so positions still line up."""
    return _CODE_SPAN.sub(lambda span: ' ' * len(span.group(0)), text)


def _parenthesised(text: str, match: re.Match[str]) -> bool:
    start, end = match.span()
    return text[start - 1:start] == '(' and text[end:end + 1] == ')'


@dataclass(frozen=True)
class Shorthand:
    families: tuple[Family, ...]

    @classmethod
    def of(cls, home: program_facts.HomeRead, store: program_facts.StoreFacts) -> Shorthand:
        """The families of *home*'s program, rulings and ledger, and of the labels of *store*'s program tasks."""
        run = home.run
        recorded = questions.recorded_questions(run.ledger)
        labels = (program_facts.task_label(row) for row in store.rows)
        return cls((
            _family('stream id', run.program.stream_ids, _literal, allowed_in_parentheses=True),
            _family('ruling id', (ruling['id'] for ruling in home.rulings), _prefixed),
            _family('task label', (label for label in labels if label is not None), _literal),
            _family('finding key', (key for view in run.views.values() for key in view.keys), _literal),
            _family('seam id', _seam_ids(home), _prefixed),
            _family('question id', (ref.question for ref in recorded), _prefixed),
            _family('invariant id', _invariant_ids(home), _prefixed, allowed_in_parentheses=True),
        ))

    def hits(self, text: str) -> list[Hit]:
        """Each distinct shorthand token in *text* outside code spans, in order of first appearance."""
        masked = _masked(text)
        found: dict[tuple[str, str], tuple[int, Hit]] = {}
        for family in self.families:
            for pattern in family.patterns:
                for match in pattern.finditer(masked):
                    if family.allowed_in_parentheses and _parenthesised(masked, match):
                        continue
                    hit = Hit(family.name, match.group(0), family.allowed_in_parentheses)
                    found.setdefault((hit.family, hit.token), (match.start(), hit))
        return [hit for _, hit in sorted(found.values(), key=lambda entry: entry[0])]
