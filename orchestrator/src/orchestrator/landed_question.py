"""Has the work a task was built on landed?  Asked for ONE built-on branch tip.

The answers and their order are plans/start-on-queued-work-prd.md §5.6 step 1;
their definitions are plans/early-start-on-predecessor-branch-prd.md §5.6.
First production caller: task 12590 (the settle).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

from orchestrator.merge_lane.landing_evidence import (
    Containment,
    classify_containment,
    is_valid_sha_40,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from orchestrator.git_ops import GitOps


class LandedAnswer(enum.StrEnum):
    LANDED_AS_BUILT_ON = 'landed_as_built_on'
    LANDED_CHANGED = 'landed_changed'
    NOT_LANDED = 'not_landed'
    UNKNOWN = 'unknown'


@dataclass(frozen=True)
class BuiltOnStart:
    """The start that built on the tip: main's tip at that start, and its time."""

    main_tip: str
    at: float

    def __post_init__(self) -> None:
        if not is_valid_sha_40(self.main_tip):
            raise ValueError(f'BuiltOnStart.main_tip is not a 40-hex sha: {self.main_tip!r}')


@dataclass(frozen=True)
class RecordedLanding:
    """One recorded landing of the task that owns the tip.

    It came after the start when git says its commit is on main now and was
    not on the start's main tip; one naming no commit, when ``at`` is later
    than the start's.
    """

    at: float
    commit: str | None = None

    def __post_init__(self) -> None:
        if self.commit is not None and not is_valid_sha_40(self.commit):
            raise ValueError(f'RecordedLanding.commit is not a 40-hex sha: {self.commit!r}')


_ANSWERS_NEEDING_DETAIL = frozenset({LandedAnswer.UNKNOWN, LandedAnswer.LANDED_CHANGED})


@dataclass(frozen=True)
class LandedVerdict:
    answer: LandedAnswer
    detail: str = ''

    def __post_init__(self) -> None:
        if self.answer in _ANSWERS_NEEDING_DETAIL and not self.detail:
            raise ValueError(f'a {self.answer.value!r} verdict needs a detail')


async def answer_landed_question(
    git_ops: GitOps,
    *,
    tip: str,
    start: BuiltOnStart,
    landings: Sequence[RecordedLanding],
) -> LandedVerdict:
    """Every read asks of one resolution of main, so a main that moves while
    the question is asked cannot answer it from two different commits."""
    if not is_valid_sha_40(tip):
        raise ValueError(f'answer_landed_question: tip is not a 40-hex sha: {tip!r}')
    main_branch = git_ops.config.main_branch
    main_sha = await git_ops.resolve_branch_sha(main_branch)
    if main_sha is None:
        return LandedVerdict(LandedAnswer.UNKNOWN, f'git could not resolve {main_branch}')
    containment = await classify_containment(git_ops, tip=tip, target=main_sha)
    if containment is Containment.CONTAINED:
        return LandedVerdict(LandedAnswer.LANDED_AS_BUILT_ON)
    if containment is Containment.UNKNOWN:
        return LandedVerdict(
            LandedAnswer.UNKNOWN,
            f'git could not tell whether {tip} is contained in {main_branch} at {main_sha}',
        )
    return await _count_landings(git_ops, landings, start, main_sha)


async def _count_landings(
    git_ops: GitOps, landings: Sequence[RecordedLanding], start: BuiltOnStart, main_sha: str,
) -> LandedVerdict:
    unplaced: list[RecordedLanding] = []
    for landing in landings:
        after = await _came_after_start(git_ops, landing, start, main_sha)
        if after:
            return LandedVerdict(
                LandedAnswer.LANDED_CHANGED, f'{_label(landing)} came after the start',
            )
        if after is None:
            unplaced.append(landing)
    if unplaced:
        return LandedVerdict(
            LandedAnswer.UNKNOWN,
            f'git could not place {_label(unplaced[0])} against main {main_sha} '
            f'and the start\'s main tip {start.main_tip}',
        )
    return LandedVerdict(LandedAnswer.NOT_LANDED)


async def _came_after_start(
    git_ops: GitOps, landing: RecordedLanding, start: BuiltOnStart, main_sha: str,
) -> bool | None:
    """None when git could not place the landing's commit."""
    if landing.commit is None:
        return landing.at > start.at
    on_main = await git_ops.is_ancestor_checked(landing.commit, main_sha)
    if not on_main:
        return on_main
    on_start = await git_ops.is_ancestor_checked(landing.commit, start.main_tip)
    return None if on_start is None else not on_start


def _label(landing: RecordedLanding) -> str:
    if landing.commit is None:
        return f'the landing recorded at {landing.at} with no commit'
    return f'the landing commit {landing.commit}'
