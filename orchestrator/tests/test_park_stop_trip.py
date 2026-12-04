"""A park-stop trip escalates and never halts (task 4688, PRD scheduler-pause-halt-retirement).

Part A pins what one trip files: the pure record builder, plus a round trip
through a real EscalationQueue so the structured facts survive persistence.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from escalation.queue import EscalationQueue

from orchestrator.park_stop_trip import (
    PARK_STOP_CATEGORY,
    PARK_STOP_SENTINEL,
    PARK_STOP_STREAK_SENTINEL,
    PARK_STOP_TRIP_ROLE,
    PARK_STOP_TRIP_SPEC,
    park_stop_escalation,
    park_stop_trip_summary,
)
from orchestrator.trip_escalation import TripFiling, TripVerdict

FACTS = {'blocked_in_window': 15, 'window_secs': 3600.0, 'threshold': 15}
HALT_RETIREMENT_PRD = 'plans/scheduler-pause-halt-retirement-prd.md'


def _verdict(filing: TripFiling, suppressed: int = 0) -> TripVerdict:
    return TripVerdict(filing, suppressed_in_window=suppressed, spec=PARK_STOP_TRIP_SPEC)


def _record(filing: TripFiling, suppressed: int = 0, *, escalation_id: str = 'e1'):
    return park_stop_escalation(
        escalation_id=escalation_id,
        verdict=_verdict(filing, suppressed),
        facts=FACTS,
        filing_claimant_run_id='run-1',
    )


class TestWhatATripFiles:
    def test_constants_and_spec(self) -> None:
        assert PARK_STOP_SENTINEL == '__park_stop__'
        assert PARK_STOP_STREAK_SENTINEL == '__park_stop_streak__'
        assert PARK_STOP_CATEGORY == 'park_stop_exceeded'
        assert PARK_STOP_TRIP_SPEC.sentinel == PARK_STOP_SENTINEL
        assert PARK_STOP_TRIP_SPEC.streak_sentinel == PARK_STOP_STREAK_SENTINEL
        assert PARK_STOP_TRIP_SPEC.category == PARK_STOP_CATEGORY

    def test_trip_record_carries_structured_facts(self) -> None:
        esc = _record(TripFiling.TRIP)
        assert esc.id == 'e1'
        assert esc.task_id == PARK_STOP_SENTINEL
        assert esc.category == 'park_stop_exceeded'
        assert esc.level == 1
        assert esc.severity == 'blocking'
        assert esc.agent_role == PARK_STOP_TRIP_ROLE
        assert esc.park_stop_trip == FACTS
        assert esc.filing_claimant_run_id == 'run-1'
        assert esc.summary == park_stop_trip_summary(FACTS)
        assert len(esc.summary) <= 200

    def test_summary_names_count_window_threshold_and_no_pause(self) -> None:
        summary = park_stop_trip_summary(FACTS)
        assert '15 tasks' in summary
        assert '1h' in summary
        assert 'threshold 15' in summary
        assert 'dispatch not paused' in summary

    def test_trip_detail_cites_prd_and_says_resolving_changes_nothing(self) -> None:
        detail = _record(TripFiling.TRIP).detail
        assert HALT_RETIREMENT_PRD in detail
        assert 'Resolving this record changes nothing about dispatch' in detail
        assert 'suppressed' not in detail

    def test_streak_record_files_on_streak_sentinel(self) -> None:
        esc = _record(TripFiling.STREAK, suppressed=4)
        assert esc.task_id == PARK_STOP_STREAK_SENTINEL
        assert esc.category == PARK_STOP_CATEGORY
        assert esc.summary == 'streak: ' + park_stop_trip_summary(FACTS)
        assert '4 further trips' in esc.detail
        assert 'suppressed' in esc.detail

    def test_suppressed_verdict_is_refused(self) -> None:
        with pytest.raises(ValueError, match='suppressed'):
            _record(TripFiling.SUPPRESSED)

    def test_round_trip_through_a_real_queue_keeps_fact_types(self, tmp_path: Path) -> None:
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_record(TripFiling.TRIP, escalation_id=queue.make_id(PARK_STOP_SENTINEL)))
        [stored] = queue.get_by_task(PARK_STOP_SENTINEL, status='pending')
        assert stored.park_stop_trip == FACTS
        assert type(stored.park_stop_trip['blocked_in_window']) is int
        assert type(stored.park_stop_trip['window_secs']) is float
