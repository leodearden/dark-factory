"""The cold-fallback reporter, driven through its public seam with real stores.

Leo's 2026-11-23 ruling: a verify that wanted a warm lane and fell back to a
cold build still builds cold, and also escalates so the cause is investigated.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
from pathlib import Path

import pytest
from escalation.categories import EscalationCategory
from escalation.queue import EscalationQueue

from orchestrator.cold_fallback import (
    HANDLER_GUIDANCE_PATH,
    ColdFallbackReporter,
    ColdFallbackSite,
    ShortfallReason,
    WarmShortfall,
    cold_fallback_sentinel,
)
from orchestrator.event_store import EventStore
from orchestrator.warm_lane_pool import WarmLanePoolCensus

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMMIT_A = 'a' * 40
_COMMIT_B = 'b' * 40
_CENSUS = WarmLanePoolCensus(
    size=2, n_free=0, n_assigned_dispatched=2, n_pinned_non_dispatched=0,
    n_unknown_dispatch=0, n_quarantined=0,
)
_EXHAUSTED = WarmShortfall(ShortfallReason.POOL_EXHAUSTED, 'no FREE _spec- lane')


@dataclasses.dataclass
class _Stores:
    queue: EscalationQueue
    events_db: Path
    reporter: ColdFallbackReporter

    def pending(self, site: ColdFallbackSite, reason: ShortfallReason):
        return self.queue.get_by_task(
            cold_fallback_sentinel(site, reason), status='pending', level=1,
        )

    def events(self) -> list[dict]:
        conn = sqlite3.connect(self.events_db)
        try:
            rows = conn.execute(
                "SELECT data FROM events WHERE event_type = 'cold_build_fallback' ORDER BY id",
            ).fetchall()
        finally:
            conn.close()
        return [json.loads(row[0]) for row in rows]


@pytest.fixture
def stores(tmp_path: Path) -> _Stores:
    queue = EscalationQueue(tmp_path / 'queue')
    events_db = tmp_path / 'runs.db'
    reporter = ColdFallbackReporter(project_id='proj-x', host='host-a')
    reporter.bind(
        escalation_queue=queue,
        event_store=EventStore(events_db, 'run-x'),
        filing_claimant_run_id='run-x',
    )
    return _Stores(queue=queue, events_db=events_db, reporter=reporter)


def _report_exhausted(reporter: ColdFallbackReporter, commit: str = _COMMIT_A):
    return reporter.report(
        ColdFallbackSite.SPEC_LANE, _EXHAUSTED,
        commit=commit, wanted_lane='_spec-', pool_census=_CENSUS,
    )


class TestFirstOccurrenceFilesOneL1:
    def test_the_record_is_an_l1_cold_build_fallback(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter)

        [record] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert record.level == 1
        assert record.severity == 'blocking'
        assert record.category == EscalationCategory.COLD_BUILD_FALLBACK
        assert record.agent_role == 'orchestrator-cold-fallback'

    def test_the_detail_names_every_fact_of_the_occurrence(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter)

        [record] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        for fact in ('spec_lane', 'pool_exhausted', 'proj-x', 'host-a', _COMMIT_A,
                     '_spec-', _CENSUS.render()):
            assert fact in record.detail

    def test_the_suggested_action_points_at_a_live_guidance_file(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter)

        [record] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert HANDLER_GUIDANCE_PATH in record.suggested_action
        assert (_REPO_ROOT / HANDLER_GUIDANCE_PATH).is_file()


class TestRepeatsAppendToThePendingRecord:
    def test_a_same_key_repeat_refreshes_and_names_both_commits(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter, _COMMIT_A)
        [first] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)

        _report_exhausted(stores.reporter, _COMMIT_B)

        [refreshed] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert refreshed.id == first.id
        assert refreshed.dedupe_count == 1
        assert _COMMIT_A in refreshed.detail
        assert _COMMIT_B in refreshed.detail

    def test_a_different_reason_files_a_separate_record(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter)
        stores.reporter.report(
            ColdFallbackSite.SPEC_LANE,
            WarmShortfall(ShortfallReason.SEED_FAILED, 'warm seed failed (rc=75)'),
            commit=_COMMIT_A, wanted_lane='_spec-0',
        )

        [exhausted] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        [seed] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.SEED_FAILED)
        assert exhausted.id != seed.id

    def test_after_a_close_the_next_occurrence_files_afresh(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter, _COMMIT_A)
        [first] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        stores.queue.resolve(
            first.id, 'root-caused: task 11485 owns the leak',
            resolved_by='l1-watcher', resolution_class='actionable',
        )

        _report_exhausted(stores.reporter, _COMMIT_B)

        [second] = stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED)
        assert second.id != first.id
        assert second.dedupe_count == 0


class TestEveryOccurrenceIsAnEvent:
    def test_each_report_writes_one_event_row(self, stores: _Stores) -> None:
        _report_exhausted(stores.reporter, _COMMIT_A)
        _report_exhausted(stores.reporter, _COMMIT_B)

        events = stores.events()
        assert [e['commit'] for e in events] == [_COMMIT_A, _COMMIT_B]
        first = events[0]
        assert first['site'] == 'spec_lane'
        assert first['reason'] == 'pool_exhausted'
        assert first['project_id'] == 'proj-x'
        assert first['host'] == 'host-a'
        assert first['wanted_lane'] == '_spec-'

    def test_a_remote_host_overrides_the_reporters_own(self, stores: _Stores) -> None:
        stores.reporter.report(
            ColdFallbackSite.TASK_VERIFY_LANE,
            WarmShortfall(ShortfallReason.NO_FREE_LANE, 'x'),
            commit=_COMMIT_A, wanted_lane='_task-verify-', host='laptop',
        )

        [record] = stores.pending(ColdFallbackSite.TASK_VERIFY_LANE, ShortfallReason.NO_FREE_LANE)
        assert 'laptop' in record.detail
        assert 'host-a' not in record.detail
        [event] = stores.events()
        assert event['host'] == 'laptop'


class TestReportNeverRaises:
    def test_an_unbound_reporter_only_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        reporter = ColdFallbackReporter(project_id='proj-x', host='host-a')

        with caplog.at_level(logging.WARNING, logger='orchestrator.cold_fallback'):
            _report_exhausted(reporter)

        warnings = [
            r for r in caplog.records
            if r.name == 'orchestrator.cold_fallback' and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        for fact in ('spec_lane', 'pool_exhausted', _COMMIT_A):
            assert fact in message

    def test_a_failing_queue_is_logged_and_the_event_still_lands(
        self, stores: _Stores, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def refuse(_escalation):
            raise OSError('queue dir is read-only')

        monkeypatch.setattr(stores.queue, 'submit', refuse)

        with caplog.at_level(logging.WARNING, logger='orchestrator.cold_fallback'):
            _report_exhausted(stores.reporter)

        assert 'queue dir is read-only' in caplog.text
        assert stores.pending(ColdFallbackSite.SPEC_LANE, ShortfallReason.POOL_EXHAUSTED) == []
        assert len(stores.events()) == 1


def test_the_record_is_frozen(stores: _Stores) -> None:
    record = _report_exhausted(stores.reporter)

    with pytest.raises(dataclasses.FrozenInstanceError):
        record.commit = _COMMIT_B  # type: ignore[misc]
