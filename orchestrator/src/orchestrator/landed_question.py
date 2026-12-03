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
    """One recorded landing of the task that owns the tip, with its commit when known."""

    at: float
    commit: str | None = None

    def __post_init__(self) -> None:
        if self.commit is not None and not is_valid_sha_40(self.commit):
            raise ValueError(f'RecordedLanding.commit is not a 40-hex sha: {self.commit!r}')


_ANSWERS_NEEDING_DETAIL = frozenset({LandedAnswer.UNKNOWN})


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
    main = git_ops.config.main_branch
    containment = await classify_containment(git_ops, tip=tip, target=main)
    if containment is Containment.CONTAINED:
        return LandedVerdict(LandedAnswer.LANDED_AS_BUILT_ON)
    if containment is Containment.UNKNOWN:
        return LandedVerdict(
            LandedAnswer.UNKNOWN, f'git could not tell whether {tip} is contained in {main}',
        )
    return LandedVerdict(LandedAnswer.NOT_LANDED)
