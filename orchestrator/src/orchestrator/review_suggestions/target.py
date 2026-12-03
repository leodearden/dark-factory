"""Decide which review suggestions no standalone task can deliver (task 8031).

A suggestion targeting the reviewed task's own commit message, or a task record
that task itself edited, cannot be delivered by a follow-up: the commit is the
reviewed branch's, and the record edit leaves nothing on any branch. The
reviewer declares the target in ``location_kind``. An undeclared suggestion is
read as a commit-message one only when its location LEADS with a sha that git
places on this branch. A suggestion is moot, and dropped, only when it names a
commit main already contains and no commit on this branch alone; one naming
any branch-only commit is noted. The partition is pure;
resolve_commit_standings asks git.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from orchestrator.git_ops import GitQueryFailed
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


class CommitQueries(Protocol):
    async def commits_named(self, tokens: Sequence[str]) -> dict[str, str]: ...

    async def is_ancestor_checked(self, ancestor: str, descendant: str) -> bool | None: ...


async def _contains(git: CommitQueries, token: str, commit: str, ref: str) -> bool:
    answer = await git.is_ancestor_checked(commit, ref)
    if answer is None:
        raise GitQueryFailed(f'git could not say whether {ref!r} contains commit {token!r}')
    return answer


async def resolve_commit_standings(
    git: CommitQueries, tokens: Sequence[str], *, branch_tip: str, main_branch: str,
) -> dict[str, CommitStanding]:
    """Where git places each of *tokens* that names a commit; raises GitQueryFailed when it cannot say."""
    if not tokens:
        return {}
    standings: dict[str, CommitStanding] = {}
    for token, commit in (await git.commits_named(tokens)).items():
        if await _contains(git, token, commit, main_branch):
            standings[token] = CommitStanding.ON_MAIN
        elif await _contains(git, token, commit, branch_tip):
            standings[token] = CommitStanding.BRANCH_ONLY
        else:
            standings[token] = CommitStanding.ELSEWHERE
    return standings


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
    A suggestion naming any branch-only commit is unfiled, even beside one main
    contains; it is dropped only when the commits it names are on main alone.
    """
    fileable: list[dict] = []
    unfiled: list[UnfiledSuggestion] = []
    dropped: list[Mapping[str, Any]] = []
    for suggestion in suggestions:
        kind = location_kind_of(suggestion)
        named = _standings_named(suggestion, standings)
        if kind is LocationKind.EDITED_TASK_RECORD:
            unfiled.append(UnfiledSuggestion(suggestion, NotFiledReason.EDITED_TASK_RECORD))
        elif CommitStanding.ON_MAIN in named and CommitStanding.BRANCH_ONLY not in named:
            dropped.append(suggestion)
        elif CommitStanding.BRANCH_ONLY in named or kind is LocationKind.COMMIT_MESSAGE:
            unfiled.append(UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE))
        else:
            fileable.append(suggestion)
    return TargetPartition(tuple(fileable), tuple(unfiled), tuple(dropped))
