"""The kind of review finding an amendment pass hands the implementer, and its briefing wording."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

__all__ = ['AmendmentFindings']


class AmendmentFindings(Enum):
    SUGGESTIONS = 'suggestions'
    BLOCKING_ISSUES = 'blocking_issues'

    @property
    def intro(self) -> str:
        return _WORDING[self].intro

    @property
    def heading(self) -> str:
        return _WORDING[self].heading

    @property
    def action(self) -> str:
        return _WORDING[self].action

    @property
    def noun(self) -> str:
        return _WORDING[self].noun


@dataclass(frozen=True, slots=True)
class _Wording:
    intro: str
    heading: str
    action: str
    noun: str


_WORDING = MappingProxyType({
    AmendmentFindings.SUGGESTIONS: _Wording(
        intro=(
            'A code reviewer surfaced the suggestions below, all scoped to modules this\n'
            'task already holds locks for. Your job is to apply them as focused\n'
            'amendments — small edits that address each point without re-planning or\n'
            "expanding the task's concurrency footprint."
        ),
        heading='## Suggestions to Address',
        action=(
            'Apply each in-scope suggestion above. Commit amendments with `amend:`\n'
            '   prefixes, grouping related fixes when sensible.'
        ),
        noun='suggestion',
    ),
    AmendmentFindings.BLOCKING_ISSUES: _Wording(
        intro=(
            'A code reviewer found the blocking issues below, and this task cannot\n'
            'land until each one is fixed. Your job is to fix them as focused\n'
            'amendments — small edits that address each point without re-planning or\n'
            "expanding the task's concurrency footprint."
        ),
        heading='## Blocking Issues to Fix',
        action=(
            'Fix each blocking issue above. Commit amendments with `amend:`\n'
            '   prefixes, grouping related fixes when sensible.'
        ),
        noun='blocking issue',
    ),
})

if _unworded := set(AmendmentFindings) - _WORDING.keys():
    raise RuntimeError(
        'every AmendmentFindings member needs a _Wording entry; missing: '
        + ', '.join(sorted(m.name for m in _unworded))
    )
