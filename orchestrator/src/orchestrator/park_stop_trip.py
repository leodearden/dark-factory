"""What a park-stop trip files instead of halting dispatch.

plans/scheduler-pause-halt-retirement-prd.md decision 3 retires the park-stop
halt, and §6 invariant 5 requires the trip's facts to travel as structured
fields on the record it files.
"""

from __future__ import annotations

from escalation.models import Escalation, ParkStopTripFacts

from orchestrator.trip_escalation import TripEscalationSpec, TripFiling, TripVerdict

PARK_STOP_SENTINEL: str = '__park_stop__'
PARK_STOP_STREAK_SENTINEL: str = '__park_stop_streak__'
PARK_STOP_CATEGORY: str = 'park_stop_exceeded'
PARK_STOP_TRIP_ROLE: str = 'orchestrator-park-stop'

PARK_STOP_TRIP_SPEC = TripEscalationSpec(
    sentinel=PARK_STOP_SENTINEL,
    streak_sentinel=PARK_STOP_STREAK_SENTINEL,
    category=PARK_STOP_CATEGORY,
)


def park_stop_trip_summary(facts: ParkStopTripFacts) -> str:
    window_hours = facts['window_secs'] / 3600
    return (
        f"Park-stop trip: {facts['blocked_in_window']} tasks blocked within "
        f"{window_hours:g}h (threshold {facts['threshold']}), dispatch not paused"
    )


def park_stop_escalation(
    *,
    escalation_id: str,
    verdict: TripVerdict,
    facts: ParkStopTripFacts,
    filing_claimant_run_id: str | None,
) -> Escalation:
    task_id = verdict.task_id
    if task_id is None:
        raise ValueError(
            f'A {verdict.filing} park-stop trip files nothing: only a trip or '
            'a streak verdict builds a record.'
        )
    streak = verdict.filing is TripFiling.STREAK
    summary = park_stop_trip_summary(facts)
    detail = [
        'Distinct tasks transitioning to blocked reached the park-stop '
        'threshold. Dispatch was NOT paused: the park-stop no longer halts '
        '(plans/scheduler-pause-halt-retirement-prd.md decision 3).',
        '',
        f"Blocked in window: {facts['blocked_in_window']} distinct tasks "
        f"(threshold {facts['threshold']})",
        f"Window: {facts['window_secs']:.0f}s",
    ]
    if streak:
        detail += [
            '',
            f'{verdict.suppressed_in_window} further trips inside the streak '
            f'window were suppressed while the first {PARK_STOP_SENTINEL} '
            'record stayed open: the trips kept coming.',
        ]
    detail += [
        '',
        'Resolving this record changes nothing about dispatch. Triage the '
        'blocked tasks.',
    ]
    return Escalation(
        id=escalation_id,
        task_id=task_id,
        agent_role=PARK_STOP_TRIP_ROLE,
        severity='blocking',
        category=PARK_STOP_CATEGORY,
        summary=(f'streak: {summary}' if streak else summary)[:200],
        detail='\n'.join(detail),
        suggested_action='triage_blocked_burst',
        level=1,
        park_stop_trip=facts,
        filing_claimant_run_id=filing_claimant_run_id,
    )
