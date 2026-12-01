"""Sightings inside a link-heal sweep's window, and the two escapes a sweep over them forecasts.

:func:`seed_in_window` seeds ``_link_heal_harness``'s store with sightings created
half a day before a sweep, inside its 24-hour window. A :class:`Forecast` is a set
of sighting texts with the adjudicator answer and run limits under which one
report-mode sweep over them forecasts exactly one escape: :data:`BACKLOG_FORECAST`
the backlog, :data:`MISFILE_SHARE_FORECAST` a misfile share.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from _link_heal_harness import DEFAULT_LIMITS, FakeAdjudicator, LinkHealHarness

from fused_memory.maintenance.link_heal import Verdict
from fused_memory.maintenance.link_heal_executor import RunLimits
from fused_memory.server.grouped_read import SIGHTING_KIND

IN_WINDOW_AGE = timedelta(hours=12)


def link_id(prefix: str, n: int) -> str:
    """A uuid4-shaped memory id, distinct for each (*prefix*, *n*)."""
    return f'{prefix}-0000-4000-8000-{n:012d}'


def seed_in_window(
    harness: LinkHealHarness, texts: Sequence[str], *, swept_at: datetime, first: int = 0,
) -> None:
    """One sighting per text, each under its own parent, inside the window of a sweep at *swept_at*.

    The links are numbered from *first*, so a later call from past the last number seeds new ones.
    """
    created_at = (swept_at - IN_WINDOW_AGE).isoformat()
    for n, text in enumerate(texts, start=first):
        harness.seed_link(
            kind=SIGHTING_KIND, child=link_id('cccccccc', n), parent=link_id('dddddddd', n),
            child_text=text, parent_text=f'the parent of {text}', meta={'created_at': created_at},
        )


@dataclass(frozen=True)
class Forecast:
    texts: tuple[str, ...]
    answer_for: Callable[[str], Verdict]
    limits: RunLimits

    def adjudicator(self) -> FakeAdjudicator:
        return FakeAdjudicator(self.answer_for)


#: Three extending sightings, a heal each, under a cap that may hold one pending heal.
BACKLOG_FORECAST = Forecast(
    texts=tuple(f'an extending sighting {n}' for n in range(3)),
    answer_for=lambda _text: Verdict.EXTENDS,
    limits=replace(DEFAULT_LIMITS, max_actions_per_run=1, backlog_multiplier=1),
)

#: Eight of twenty sightings judged related, a share over the default 0.25 misfile ceiling.
MISFILE_SHARE_FORECAST = Forecast(
    texts=tuple(
        f'misfiled sighting {n}' if n < 8 else f'belonging sighting {n}' for n in range(20)
    ),
    answer_for=lambda text: Verdict.RELATED if text.startswith('misfiled') else Verdict.SAME,
    limits=DEFAULT_LIMITS,
)
