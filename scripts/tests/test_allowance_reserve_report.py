"""scripts/allowance_reserve_report.py: the --state predicate and the weekly reserve report,
read from stores the real producers wrote."""

from __future__ import annotations

from pathlib import Path

import allowance_reserve_report as report
from orchestrator.event_store import EventType
from shared.account_reserve import ReserveEvent
from shared.project_layout import runs_db
from shared.testing_reserve import DEFAULT_RESERVE_BLOCK


class TestLocalCopies:
    def test_account_event_names_are_the_producers(self):
        assert {e.value for e in report.AccountEvent} == {e.value for e in ReserveEvent}

    def test_orchestrator_event_names_are_the_producers(self):
        assert {e.value for e in report.OrchestratorEvent} == {
            EventType.dispatch_reserve_hold.value,
            EventType.reserve_slot_wait.value,
        }

    def test_store_path_is_the_project_layouts(self, tmp_path: Path):
        assert report.project_store(tmp_path) == runs_db(tmp_path)

    def test_default_calendar_is_the_shipped_default_block(self):
        calendar = report.DEFAULT_CALENDAR
        assert calendar.account == DEFAULT_RESERVE_BLOCK['account']
        assert calendar.weekly_reset_text() == DEFAULT_RESERVE_BLOCK['weekly_reset_utc']
        assert calendar.release_hours == DEFAULT_RESERVE_BLOCK['release_hours']
