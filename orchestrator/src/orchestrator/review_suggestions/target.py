"""Decide which review suggestions no standalone task can deliver (task 8031).

A suggestion targeting the reviewed task's own commit message, or a task record
that task itself edited, cannot be delivered by a follow-up: the commit is the
reviewed branch's, and the record edit leaves nothing on any branch. The
reviewer declares the target in ``location_kind``. An undeclared suggestion is
read as a commit-message one only when its location LEADS with a sha that git
places on this branch; a suggestion naming a commit main already contains is
moot and dropped. Pure: the git standings are passed in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from orchestrator.review_issue_contract import LocationKind, location_kind_of
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion

_LEADING_SHA = re.compile(
    r'^\s*(?:(?:commit|git\s+log)\s+)?([0-9a-f]{7,40})(?=$|[\s(])', re.IGNORECASE,
)
_ANY_SHA = re.compile(r'\b[0-9a-f]{7,40}\b', re.IGNORECASE)


def named_commit_tokens(suggestion: Mapping[str, Any]) -> tuple[str, ...]:
    """The lowercased sha-shaped tokens *suggestion*'s location names, in order, once each."""
    location = suggestion.get('location')
    if not isinstance(location, str):
        return ()
    kind = location_kind_of(suggestion)
    if kind is LocationKind.EDITED_TASK_RECORD:
        return ()
    if kind is LocationKind.COMMIT_MESSAGE:
        found = _ANY_SHA.findall(location)
    else:
        leading = _LEADING_SHA.match(location)
        found = [leading.group(1)] if leading else []
    return tuple(dict.fromkeys(token.lower() for token in found))


class CommitStanding(StrEnum):
    BRANCH_ONLY = 'branch_only'
    ON_MAIN = 'on_main'
    ELSEWHERE = 'elsewhere'


@dataclass(frozen=True)
class TargetPartition:
    fileable: tuple[dict, ...]
    unfiled: tuple[UnfiledSuggestion, ...]
    dropped: tuple[Mapping[str, Any], ...]


def _standings_named(
    suggestion: Mapping[str, Any], standings: Mapping[str, CommitStanding],
) -> set[CommitStanding]:
    return {
        standings[token] for token in named_commit_tokens(suggestion) if token in standings
    }


def partition_by_target(
    suggestions: Iterable[dict], standings: Mapping[str, CommitStanding],
) -> TargetPartition:
    """Split *suggestions* into fileable, unfiled-with-a-reason and dropped, keeping order.

    *standings* maps a token from named_commit_tokens to where git places it.
    """
    fileable: list[dict] = []
    unfiled: list[UnfiledSuggestion] = []
    dropped: list[Mapping[str, Any]] = []
    for suggestion in suggestions:
        kind = location_kind_of(suggestion)
        named = _standings_named(suggestion, standings)
        if kind is LocationKind.EDITED_TASK_RECORD:
            unfiled.append(UnfiledSuggestion(suggestion, NotFiledReason.EDITED_TASK_RECORD))
        elif CommitStanding.ON_MAIN in named:
            dropped.append(suggestion)
        elif CommitStanding.BRANCH_ONLY in named or kind is LocationKind.COMMIT_MESSAGE:
            unfiled.append(UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE))
        else:
            fileable.append(suggestion)
    return TargetPartition(tuple(fileable), tuple(unfiled), tuple(dropped))
