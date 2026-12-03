"""Tests for the per-task retry cap on WorkflowOutcome.REQUEUED loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _orch_helpers import _init_harness_state_for_test
from _packaged_defaults import load_packaged_defaults
from pydantic import ValidationError

from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.requeue_cause import RequeueCause
from orchestrator.scheduler import (
    RequeueLane,
    RequeueRecord,
    Scheduler,
    is_transient_api_requeue,
)

# --- Fixtures -----------------------------------------------------------------


@pytest.fixture
def config(tmp_path: Path) -> OrchestratorConfig:
    return OrchestratorConfig(
        max_per_module=1,
        requeue_cap=3,
        project_root=tmp_path,
    )


@pytest.fixture
def scheduler(config: OrchestratorConfig) -> Scheduler:
    return Scheduler(config)


@dataclass
class _StubEscalationQueue:
    """Records submit() calls without touching the filesystem."""

    submitted: list = field(default_factory=list)
    _next_id: int = 0

    def make_id(self, task_id: str) -> str:
        self._next_id += 1
        return f'esc-{task_id}-{self._next_id}'

    def submit(self, escalation) -> str:
        self.submitted.append(escalation)
        return escalation.id


def _record_one(
    scheduler: Scheduler,
    task_id: str = 't1',
    *,
    reason: str = 'architect returned empty output',
    phase: str = 'plan',
    run_id: str = 'run-abc',
    cost_usd: float = 7.5,
) -> int:
    return scheduler.record_requeue(
        task_id,
        phase=phase,
        reason=reason,
        detail=reason + ' (see iteration log)',
        run_id=run_id,
        cost_usd=cost_usd,
    )


# --- Config: transient_requeue_cap field -------------------------------------


class TestTransientRequeueCapConfig:
    def test_default_is_10(self, tmp_path: Path):
        cfg = OrchestratorConfig(project_root=tmp_path)
        assert cfg.transient_requeue_cap == 10

    def test_zero_raises_validation_error(self, tmp_path: Path):
        with pytest.raises(ValidationError):
            OrchestratorConfig(project_root=tmp_path, transient_requeue_cap=0)


# --- Config: requeue_cap field ---------------------------------------------


@pytest.mark.usefixtures('code_default_config')
class TestRequeueCapConfig:
    def test_default_is_10(self):
        assert OrchestratorConfig().requeue_cap == 10

    def test_field_default_agrees_with_packaged_defaults(self):
        assert (
            OrchestratorConfig.model_fields['requeue_cap'].default
            == load_packaged_defaults()['requeue_cap']
        )


# --- is_transient_api_requeue predicate --------------------------------------


class TestIsTransientApiRequeue:
    @pytest.mark.parametrize('reason', [
        'Planning failed: agent API error: HTTP 529',
        'agent API error: HTTP 500',
        'agent API error: HTTP 503',
        'agent API error: HTTP 599',
    ])
    def test_true_for_5xx(self, reason: str):
        assert is_transient_api_requeue(reason) is True

    @pytest.mark.parametrize('reason', [
        'agent API error: HTTP 400',
        'agent API error: HTTP 401',
        'agent API error: HTTP 429',
        'architect returned empty output',
        None,
        '',
    ])
    def test_false_for_non_transient(self, reason):
        assert is_transient_api_requeue(reason) is False

    def test_producer_classifier_contract(self):
        """Pin the cross-module marker: classify_agent_failure(HTTP 529) -> is_transient."""
        from shared.cli_invoke import AgentResult, classify_agent_failure
        result = AgentResult(success=False, output='', api_error_status=529)
        cls = classify_agent_failure(result)
        assert is_transient_api_requeue(f'Planning failed: {cls.summary}') is True

    # --- Task 3315 (PRD contract C2 / INV-1): FIELD-FIRST routing ----------
    # The parametrizations above are unchanged and become the legacy-reason
    # fallback coverage; these pin the structured field as the primary route.

    @pytest.mark.parametrize('status', [500, 503, 529, 599])
    def test_field_alone_routes_transient(self, status: int):
        """The reason carries NO ``agent API error: HTTP <n>`` marker, so the
        regex CANNOT be what routes this — only the structured field can."""
        assert is_transient_api_requeue(
            'implementer produced zero output', api_error_status=status,
        ) is True

    @pytest.mark.parametrize('status', [400, 401, 404, 429, None])
    def test_non_5xx_field_with_marker_free_reason_is_false(self, status):
        """4xx keeps its carve-outs (429's deliberate non-transient policy
        survives the rewrite), and a ``None`` field is never evidence — the
        absence of a structured status is not a server error."""
        assert is_transient_api_requeue(
            'implementer produced zero output', api_error_status=status,
        ) is False

    def test_legacy_marker_only_still_routes(self):
        """A reason produced BEFORE the sibling PRD tasks γ/η/θ move each
        phase onto the field still routes transient with no kwarg at all —
        the fallback, and the old positional call shape, both stay live."""
        assert is_transient_api_requeue(
            'Planning failed: agent API error: HTTP 503',
        ) is True

    def test_inv5_single_source_5xx_predicate(self, monkeypatch):
        """INV-5 BEHAVIOURALLY: the predicate must DELEGATE the band decision
        to ``shared.cli_invoke.is_server_error_status`` rather than re-encode
        ``500 <= n <= 599`` inline.

        Redefining the canonical band to "only 418 is a server error" must
        flip BOTH routes.  A hand-rolled inline comparison would ignore the
        substitution and keep answering on the real band, so this fails for
        exactly the regression it names — unlike a module-attribute identity
        assertion, which an inline re-encode would happily pass.
        """
        import orchestrator.scheduler as sched

        monkeypatch.setattr(sched, 'is_server_error_status', lambda s: s == 418)

        # Field route follows the substituted band...
        assert sched.is_transient_api_requeue('x', api_error_status=418) is True
        assert sched.is_transient_api_requeue('x', api_error_status=500) is False
        # ...and so does the legacy marker route.
        assert sched.is_transient_api_requeue('agent API error: HTTP 418') is True
        assert sched.is_transient_api_requeue('agent API error: HTTP 500') is False

    # --- Conflicting evidence: POSITIVE-ONLY field, OR semantics ----------
    # The field is checked FIRST but can only ever say "transient" — a
    # non-5xx/None status is "no evidence", not an authoritative False.  Pin
    # the disagreement both ways so the chosen rule cannot drift silently
    # once tasks γ/η/θ start composing reasons from an earlier phase.

    def test_non_5xx_field_does_not_veto_legacy_marker(self):
        """field=400 + a ``HTTP 503`` marker resolves TRANSIENT: route 1
        falls THROUGH on non-5xx rather than vetoing route 2."""
        assert is_transient_api_requeue(
            'Planning failed: agent API error: HTTP 503', api_error_status=400,
        ) is True

    def test_5xx_field_wins_without_any_marker(self):
        """field=503 + a marker-free reason resolves TRANSIENT: route 1 needs
        no cooperation from the prose."""
        assert is_transient_api_requeue(
            'implementer produced zero output', api_error_status=503,
        ) is True


# --- Counter mechanics --------------------------------------------------------


class TestDualCounter:
    """record_requeue routes transient (5xx API) and genuine requeues to separate counters."""

    _529_REASON = 'Planning failed: agent API error: HTTP 529'

    def _record_transient(self, scheduler: Scheduler, task_id: str = 't1') -> int:
        return scheduler.record_requeue(
            task_id,
            phase='plan',
            reason=self._529_REASON,
            detail=self._529_REASON,
            run_id='run-abc',
            cost_usd=1.0,
        )

    def test_transient_does_not_touch_genuine_counter(self, scheduler: Scheduler):
        count = self._record_transient(scheduler)
        assert count == 0  # genuine count is 0
        assert 't1' not in scheduler._requeue_counts
        assert scheduler._transient_requeue_counts['t1'] == 1
        assert len(scheduler._requeue_history['t1']) == 1
        assert scheduler.transient_requeue_count('t1') == 1

    def test_mixed_sequence_genuine_transient_genuine(self, scheduler: Scheduler):
        # genuine → transient → genuine  →  returns 1, 1, 2
        c1 = _record_one(scheduler)
        c2 = self._record_transient(scheduler)
        c3 = _record_one(scheduler)
        assert (c1, c2, c3) == (1, 1, 2)
        assert scheduler._requeue_counts['t1'] == 2
        assert scheduler._transient_requeue_counts['t1'] == 1
        history = scheduler._requeue_history['t1']
        assert len(history) == 3
        assert [r.attempt for r in history] == [1, 2, 3]

    def test_transient_requeue_count_unknown_task_returns_zero(self, scheduler: Scheduler):
        assert scheduler.transient_requeue_count('no-such-task') == 0


class TestRecordRequeueNonCounting:
    """Task 2988 (PRD ε / W3): ``record_requeue(counts_against_cap=False)`` is
    a THIRD route — the requeue is recorded in ``_requeue_history`` (preserving
    the attempt timeline for a later genuine failure's cap-exhaust report) but
    increments NEITHER the genuine ``_requeue_counts`` nor the transient
    ``_transient_requeue_counts``, so a WarmLanePoolExhausted requeue never
    trips either retry-cap escalation.  A pool-level structural-exhaustion L2
    is the sole loud signal for sustained exhaustion.  Backward-compatible:
    the kwarg defaults True, so every existing caller is unchanged.
    """

    _EXHAUSTED_REASON = 'warm_lane_pool_exhausted'

    def _record_non_counting(self, scheduler: Scheduler, task_id: str = 't1') -> int:
        return scheduler.record_requeue(
            task_id,
            phase='plan',
            reason=self._EXHAUSTED_REASON,
            detail=self._EXHAUSTED_REASON + ' (pool census attached)',
            run_id='run-abc',
            cost_usd=2.0,
            counts_against_cap=False,
        )

    def test_non_counting_returns_zero_and_touches_no_counter(self, scheduler: Scheduler):
        count = self._record_non_counting(scheduler)
        assert count == 0
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._transient_requeue_counts
        assert scheduler.transient_requeue_count('t1') == 0

    def test_non_counting_still_records_history(self, scheduler: Scheduler):
        self._record_non_counting(scheduler)
        history = scheduler.requeue_history('t1')
        assert len(history) == 1
        assert history[0].reason == self._EXHAUSTED_REASON
        assert history[0].attempt == 1

    def test_non_counting_does_not_shift_a_later_genuine_count(self, scheduler: Scheduler):
        # A non-counting requeue leaves the genuine counter at 0, so the very
        # next genuine (default) requeue returns 1 — not 2.
        assert self._record_non_counting(scheduler) == 0
        assert _record_one(scheduler, 't1') == 1
        # ...but the timeline still shows BOTH attempts, chronologically.
        assert [r.attempt for r in scheduler.requeue_history('t1')] == [1, 2]

    def test_non_counting_overrides_transient_classification(self, scheduler: Scheduler):
        # Even a 5xx reason (normally routed to the transient bucket) is
        # history-only when counts_against_cap=False — the flag is the third
        # route, decided BEFORE is_transient_api_requeue.
        _529 = 'Planning failed: agent API error: HTTP 529'
        count = scheduler.record_requeue(
            't1', phase='plan', reason=_529, detail=_529, run_id='r',
            cost_usd=1.0, counts_against_cap=False,
        )
        assert count == 0
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._transient_requeue_counts
        assert len(scheduler.requeue_history('t1')) == 1


class TestRecordRequeueFieldFirstRouting:
    """Task 3315 (PRD contract C2): ``record_requeue`` routes to the transient
    bucket on the STRUCTURED ``api_error_status`` field.

    Every reason string in this class is deliberately MARKER-FREE, so the
    ``agent API error: HTTP <n>`` regex is deleted from the assertion path
    entirely — the field alone drives the bucket decision.  That is the PRD's
    stated signal for this task.
    """

    _MARKER_FREE = 'implementer produced zero output'

    def _record(self, scheduler: Scheduler, **kwargs) -> int:
        return scheduler.record_requeue(
            't1',
            phase='execute',
            reason=self._MARKER_FREE,
            detail='d',
            run_id='r',
            cost_usd=1.0,
            **kwargs,
        )

    def test_field_alone_lands_in_transient_bucket(self, scheduler: Scheduler):
        count = self._record(scheduler, api_error_status=529)

        assert count == 0  # genuine count untouched
        assert 't1' not in scheduler._requeue_counts
        assert scheduler._transient_requeue_counts['t1'] == 1
        assert scheduler.transient_requeue_count('t1') == 1
        assert len(scheduler._requeue_history['t1']) == 1

    @pytest.mark.parametrize('status', [429, 404, 401])
    def test_non_5xx_field_routes_genuine(self, scheduler: Scheduler, status: int):
        """A 4xx is not a provider-side failure — it keeps counting against
        the genuine cap (the 429 carve-out included)."""
        count = self._record(scheduler, api_error_status=status)

        assert count == 1
        assert scheduler._requeue_counts['t1'] == 1
        assert 't1' not in scheduler._transient_requeue_counts

    def test_absent_field_falls_back_to_legacy_marker_regex(self, scheduler: Scheduler):
        """No kwarg at all: the legacy marker in the reason still routes
        transient end-to-end at the record_requeue seam."""
        count = scheduler.record_requeue(
            't1',
            phase='plan',
            reason='Planning failed: agent API error: HTTP 529',
            detail='d',
            run_id='r',
            cost_usd=1.0,
        )

        assert count == 0
        assert 't1' not in scheduler._requeue_counts
        assert scheduler._transient_requeue_counts['t1'] == 1

    def test_non_counting_route_still_wins_over_5xx_field(self, scheduler: Scheduler):
        """Route 1 (task 2988) is decided FIRST and keeps winning: a
        non-counting requeue that ALSO carries a 529 is history-only.  Extends
        ``test_non_counting_overrides_transient_classification`` from the
        marker regex to the new structured field."""
        count = self._record(scheduler, counts_against_cap=False, api_error_status=529)

        assert count == 0
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._transient_requeue_counts
        assert len(scheduler._requeue_history['t1']) == 1


class TestCounter:
    def test_record_requeue_increments_per_task(self, scheduler: Scheduler):
        assert _record_one(scheduler, 't1') == 1
        assert _record_one(scheduler, 't1') == 2
        assert _record_one(scheduler, 't2') == 1
        assert _record_one(scheduler, 't1') == 3
        assert scheduler._requeue_counts == {'t1': 3, 't2': 1}
        assert len(scheduler._requeue_history['t1']) == 3
        assert len(scheduler._requeue_history['t2']) == 1

    def test_history_captures_record_fields(self, scheduler: Scheduler):
        _record_one(
            scheduler,
            't1',
            reason='empty_output',
            phase='plan',
            run_id='run-xyz',
            cost_usd=4.25,
        )
        record = scheduler._requeue_history['t1'][0]
        assert isinstance(record, RequeueRecord)
        assert record.attempt == 1
        assert record.phase == 'plan'
        assert record.reason == 'empty_output'
        assert record.run_id == 'run-xyz'
        assert record.cost_usd == pytest.approx(4.25)
        assert record.timestamp > 0

    def test_clear_requeue_count(self, scheduler: Scheduler):
        _record_one(scheduler, 't1')
        _record_one(scheduler, 't1')
        scheduler.clear_requeue_count('t1')
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._requeue_history
        # Next requeue starts from 1 again.
        assert _record_one(scheduler, 't1') == 1

    def test_clear_also_clears_transient_counter(self, scheduler: Scheduler):
        _529 = 'Planning failed: agent API error: HTTP 529'
        scheduler.record_requeue(
            't1', phase='plan', reason=_529, detail=_529, run_id='r', cost_usd=1.0,
        )
        _record_one(scheduler, 't1')
        assert scheduler.transient_requeue_count('t1') == 1
        scheduler.clear_requeue_count('t1')
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._requeue_history
        assert 't1' not in scheduler._transient_requeue_counts
        assert scheduler.transient_requeue_count('t1') == 0


# --- trigger_retry_cap_exhausted ---------------------------------------------


class TestTriggerRetryCapExhausted:
    @pytest.mark.asyncio
    async def test_submits_l1_escalation(
        self, scheduler: Scheduler, tmp_path: Path, monkeypatch
    ):
        scheduler.set_task_status = AsyncMock()
        queue = _StubEscalationQueue()
        for i in range(3):
            _record_one(scheduler, 't1', reason=f'attempt-{i}', cost_usd=2.0)

        report_path = await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=6.0,
            escalation_queue=queue,
            reports_dir=tmp_path / 'reports',
        )

        assert len(queue.submitted) == 1
        esc = queue.submitted[0]
        assert esc.level == 1
        assert esc.task_id == 't1'
        assert esc.severity == 'blocking'
        assert esc.category == 'retry_cap_exhausted'
        assert 'cap=3' in esc.summary or '(cap=3)' in esc.summary
        # Compact summary includes the count, reason, and report path pointer.
        assert '3 REQUEUED' in esc.summary or '3 REQUEUED iterations' in esc.summary
        assert 'attempt-2' in esc.summary  # last reason
        assert '$6.00' in esc.detail
        assert report_path is not None
        assert str(report_path) in esc.detail

    @pytest.mark.asyncio
    async def test_writes_report_artifact(
        self, scheduler: Scheduler, tmp_path: Path
    ):
        scheduler.set_task_status = AsyncMock()
        reports_dir = tmp_path / 'reports'
        for i in range(3):
            _record_one(
                scheduler,
                't1',
                reason=f'attempt-{i}-reason',
                phase='plan' if i % 2 == 0 else 'execute',
                cost_usd=1.5,
            )

        report_path = await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=4.5,
            escalation_queue=None,
            reports_dir=reports_dir,
        )

        assert report_path is not None and report_path.exists()
        body = report_path.read_text()
        assert '# Retry Cap Exhausted: task t1' in body
        assert 'Run ID:** run-abc' in body
        assert 'Cap:** 3' in body
        assert 'Attempts recorded:** 3' in body
        assert '$4.50' in body
        # Every attempt appears in the timeline.
        for i in range(3):
            assert f'attempt-{i}-reason' in body
        # Dig-deeper SQL snippet is present with the right identifiers.
        assert 'sqlite3 data/orchestrator/runs.db' in body
        assert "task_id='t1' AND run_id='run-abc'" in body

    @pytest.mark.asyncio
    async def test_sets_blocked_and_clears_counter(
        self, scheduler: Scheduler, tmp_path: Path
    ):
        scheduler.set_task_status = AsyncMock()
        for _ in range(3):
            _record_one(scheduler, 't1')

        await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=0.0,
            escalation_queue=None,
            reports_dir=tmp_path / 'reports',
        )

        scheduler.set_task_status.assert_any_await('t1', 'blocked')
        assert 't1' not in scheduler._requeue_counts
        assert 't1' not in scheduler._requeue_history

    @pytest.mark.asyncio
    async def test_emits_event_store_row(
        self, scheduler: Scheduler, tmp_path: Path
    ):
        scheduler.set_task_status = AsyncMock()
        emitted: list[tuple] = []

        class _FakeEventStore:
            def emit(self, event_type, **kwargs) -> None:
                emitted.append((event_type, kwargs))

        scheduler.event_store = _FakeEventStore()  # type: ignore[assignment]
        for i, cause in enumerate((
            RequeueCause.WARM_LANE_STEAL_FAILED,
            RequeueCause.WARM_LANE_STEAL_FAILED,
            RequeueCause.MODULE_LOCK_CONFLICT,
        )):
            scheduler.record_requeue(
                't1', phase='plan', reason=f'r{i}', detail='d',
                run_id='run-abc', cost_usd=1.0, requeue_cause=cause,
            )

        await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=3.0,
            escalation_queue=None,
            reports_dir=tmp_path / 'reports',
        )

        cap_events = [
            kw for (et, kw) in emitted if et == EventType.retry_cap_exhausted
        ]
        assert len(cap_events) == 1
        data = cap_events[0]['data']
        assert data['cap'] == 3
        assert data['requeue_count'] == 3
        assert data['last_reason'] == 'r2'
        assert data['requeue_cause'] == 'module_lock_conflict'
        assert data['report_path']  # non-empty

    @pytest.mark.asyncio
    async def test_still_escalates_when_set_status_fails(
        self, scheduler: Scheduler, tmp_path: Path
    ):
        """If set_task_status raises, the L1 escalation must still be submitted.

        A human must be alerted even when fused-memory is unreachable.
        """
        scheduler.set_task_status = AsyncMock(
            side_effect=RuntimeError('memory unreachable')
        )
        queue = _StubEscalationQueue()
        _record_one(scheduler, 't1')

        await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=1.0,
            escalation_queue=queue,
            reports_dir=tmp_path / 'reports',
        )

        assert len(queue.submitted) == 1

    @pytest.mark.asyncio
    async def test_explicit_cap_param_overrides_config(
        self, scheduler: Scheduler, tmp_path: Path
    ):
        """Passing cap=10 overrides config.requeue_cap (3) in report, event, escalation."""
        scheduler.set_task_status = AsyncMock()
        emitted: list[tuple] = []

        class _FakeEventStore:
            def emit(self, event_type, **kwargs) -> None:
                emitted.append((event_type, kwargs))

        scheduler.event_store = _FakeEventStore()  # type: ignore[assignment]
        queue = _StubEscalationQueue()
        for i in range(3):
            _record_one(scheduler, 't1', reason=f'r{i}', cost_usd=1.0)

        report_path = await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=3.0,
            escalation_queue=queue,
            reports_dir=tmp_path / 'reports',
            cap=10,
        )

        # Report file must show cap=10
        assert report_path is not None and report_path.exists()
        body = report_path.read_text()
        assert 'Cap:** 10' in body

        # Event data must carry cap=10
        cap_events = [kw for (et, kw) in emitted if et == EventType.retry_cap_exhausted]
        assert len(cap_events) == 1
        assert cap_events[0]['data']['cap'] == 10

        # Escalation summary must reference cap=10
        assert len(queue.submitted) == 1
        assert 'cap=10' in queue.submitted[0].summary


class TestRequeueRecordLane:
    """record_requeue stamps the lane it routed each requeue to, and the 5xx
    status it resolved, so no later reader re-derives either from prose."""

    def _last(self, scheduler: Scheduler, **kwargs) -> RequeueRecord:
        scheduler.record_requeue(
            't1', phase='plan', detail='d', run_id='r', cost_usd=0.0, **kwargs,
        )
        return scheduler.requeue_history('t1')[-1]

    def test_genuine_reason(self, scheduler: Scheduler):
        record = self._last(scheduler, reason='architect returned empty output')
        assert record.lane is RequeueLane.GENUINE
        assert record.server_error_status is None

    def test_field_only_server_error(self, scheduler: Scheduler):
        record = self._last(
            scheduler, reason='Execute requeued: session ended', api_error_status=529,
        )
        assert record.lane is RequeueLane.TRANSIENT
        assert record.server_error_status == 529

    def test_legacy_marker_only_reason(self, scheduler: Scheduler):
        record = self._last(scheduler, reason='Planning failed: agent API error: HTTP 503')
        assert record.lane is RequeueLane.TRANSIENT
        assert record.server_error_status == 503

    def test_non_counting_outranks_a_server_error(self, scheduler: Scheduler):
        record = self._last(
            scheduler, reason='warm lane pool exhausted',
            counts_against_cap=False, api_error_status=529,
        )
        assert record.lane is RequeueLane.NON_COUNTING

    def test_client_error_reason(self, scheduler: Scheduler):
        record = self._last(scheduler, reason='Planning failed: agent API error: HTTP 429')
        assert record.lane is RequeueLane.GENUINE
        assert record.server_error_status is None

    @pytest.mark.parametrize(
        ('lane', 'server_error_status', 'named'),
        [
            pytest.param(RequeueLane.TRANSIENT, None, 'TRANSIENT', id='transient_without_status'),
            pytest.param(RequeueLane.GENUINE, 529, '529', id='genuine_with_status'),
        ],
    )
    def test_lane_contradicting_its_status_is_refused(
        self, lane: RequeueLane, server_error_status: int | None, named: str,
    ):
        with pytest.raises(ValueError, match=named):
            RequeueRecord(
                attempt=1, phase='plan', reason='r', detail='d', run_id='r',
                cost_usd=0.0, timestamp=0.0,
                requeue_cause=RequeueCause.UNCLASSIFIED,
                lane=lane, server_error_status=server_error_status,
            )


def _record_provider_outage(scheduler: Scheduler) -> None:
    statuses = [529] * 7 + [503] * 3
    for i, status in enumerate(statuses):
        last = i == len(statuses) - 1
        scheduler.record_requeue(
            't1',
            phase='execute',
            reason=f'Execute requeued: session {i} ended',
            detail='stderr tail: upstream overloaded' if last else f'detail {i}',
            run_id='run-abc',
            cost_usd=0.0,
            api_error_status=status,
            requeue_cause=RequeueCause.PROVIDER_SERVER_ERROR,
        )


class TestCapExhaustNamesProviderOutage:
    """The cap-exhaust escalation, report and event name the provider outage,
    counted from each record's lane rather than re-parsed from its reason."""

    async def _trigger(
        self, scheduler: Scheduler, tmp_path: Path, *, cap: int,
    ) -> tuple[_StubEscalationQueue, MagicMock, Path | None]:
        scheduler.set_task_status = AsyncMock()
        event_store = MagicMock(spec=EventStore)
        scheduler.event_store = event_store
        queue = _StubEscalationQueue()
        report_path = await scheduler.trigger_retry_cap_exhausted(
            't1',
            run_id='run-abc',
            cost_usd=0.0,
            escalation_queue=queue,
            reports_dir=tmp_path / 'reports',
            cap=cap,
        )
        return queue, event_store, report_path

    @pytest.mark.asyncio
    async def test_summary_counts_field_only_requeues_as_transient(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        _record_provider_outage(scheduler)

        queue, _, _ = await self._trigger(scheduler, tmp_path, cap=10)

        summary = queue.submitted[0].summary
        assert '0 genuine/10 transient' in summary
        assert 'HTTP 529 x7' in summary
        assert 'HTTP 503 x3' in summary

    @pytest.mark.asyncio
    async def test_detail_names_the_distribution_and_last_provider_error(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        _record_provider_outage(scheduler)

        queue, _, _ = await self._trigger(scheduler, tmp_path, cap=10)

        detail = queue.submitted[0].detail
        assert 'HTTP 529 x7, HTTP 503 x3' in detail
        assert 'upstream overloaded' in detail

    @pytest.mark.asyncio
    async def test_report_has_a_provider_outage_section(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        _record_provider_outage(scheduler)

        _, _, report_path = await self._trigger(scheduler, tmp_path, cap=10)

        assert report_path is not None
        body = report_path.read_text()
        assert 'Provider outage' in body
        assert 'HTTP 529 x7, HTTP 503 x3' in body
        assert 'transient' in body and 'HTTP 503' in body

    @pytest.mark.asyncio
    async def test_event_carries_the_structured_distribution(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        _record_provider_outage(scheduler)

        _, event_store, _ = await self._trigger(scheduler, tmp_path, cap=10)

        cap_events = [
            call.kwargs for call in event_store.emit.call_args_list
            if call.args and call.args[0] == EventType.retry_cap_exhausted
        ]
        assert len(cap_events) == 1
        data = cap_events[0]['data']
        assert data['server_error_statuses'] == {'529': 7, '503': 3}
        assert data['n_genuine'] == 0
        assert data['n_transient'] == 10

    @pytest.mark.asyncio
    async def test_genuine_only_history_names_no_outage(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        for i in range(3):
            _record_one(scheduler, 't1', reason=f'attempt-{i}')

        queue, _, _ = await self._trigger(scheduler, tmp_path, cap=3)

        assert 'provider outage' not in queue.submitted[0].summary

    @pytest.mark.asyncio
    async def test_non_counting_requeue_is_not_recounted_as_genuine(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        scheduler.record_requeue(
            't1', phase='plan', reason='warm lane pool exhausted', detail='d',
            run_id='run-abc', cost_usd=0.0, counts_against_cap=False,
        )
        for i in range(3):
            _record_one(scheduler, 't1', reason=f'attempt-{i}')

        queue, _, _ = await self._trigger(scheduler, tmp_path, cap=3)

        assert '3 genuine/0 transient' in queue.submitted[0].summary


class TestRequeueCauseRecorded:
    """Task 6771: record_requeue keeps the structured requeue cause on the
    RequeueRecord, and the cap trip carries the LAST record's cause onto the
    retry_cap_exhausted escalation as RetryCapTripFacts."""

    def _record(
        self, scheduler: Scheduler, cause: RequeueCause, **kwargs,
    ) -> int:
        return scheduler.record_requeue(
            't1', phase='plan', reason=f'{cause} reason', detail='d',
            run_id='run-abc', cost_usd=1.0, requeue_cause=cause, **kwargs,
        )

    def test_records_the_cause(self, scheduler: Scheduler):
        self._record(scheduler, RequeueCause.WARM_LANE_STEAL_FAILED)
        assert scheduler.requeue_history('t1')[-1].requeue_cause is (
            RequeueCause.WARM_LANE_STEAL_FAILED
        )

    def test_omitted_cause_is_unclassified(self, scheduler: Scheduler):
        _record_one(scheduler, 't1')
        assert scheduler.requeue_history('t1')[-1].requeue_cause is (
            RequeueCause.UNCLASSIFIED
        )

    def test_recorded_on_all_three_routes(self, scheduler: Scheduler):
        self._record(
            scheduler, RequeueCause.WARM_LANE_POOL_EXHAUSTED,
            counts_against_cap=False,
        )
        self._record(
            scheduler, RequeueCause.PROVIDER_SERVER_ERROR, api_error_status=529,
        )
        self._record(scheduler, RequeueCause.MODULE_LOCK_CONFLICT)

        assert scheduler.transient_requeue_count('t1') == 1
        assert [r.requeue_cause for r in scheduler.requeue_history('t1')] == [
            RequeueCause.WARM_LANE_POOL_EXHAUSTED,
            RequeueCause.PROVIDER_SERVER_ERROR,
            RequeueCause.MODULE_LOCK_CONFLICT,
        ]

    def _record_storm(self, scheduler: Scheduler) -> None:
        for cause in (
            RequeueCause.WARM_LANE_STEAL_FAILED,
            RequeueCause.WARM_LANE_STEAL_FAILED,
            RequeueCause.MODULE_LOCK_CONFLICT,
        ):
            self._record(scheduler, cause)

    @pytest.mark.asyncio
    async def test_escalation_carries_the_last_cause(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        from escalation.models import Escalation

        scheduler.set_task_status = AsyncMock()
        queue = _StubEscalationQueue()
        self._record_storm(scheduler)

        await scheduler.trigger_retry_cap_exhausted(
            't1', run_id='run-abc', cost_usd=3.0,
            escalation_queue=queue, reports_dir=tmp_path / 'reports',
        )

        [esc] = queue.submitted
        assert esc.retry_cap_trip == {
            'requeue_cause': 'module_lock_conflict', 'cap': 3, 'requeue_count': 3,
        }
        assert type(esc.retry_cap_trip['requeue_cause']) is str
        assert Escalation.from_json(esc.to_json()).retry_cap_trip == esc.retry_cap_trip

    @pytest.mark.asyncio
    async def test_escalation_records_an_explicit_cap(
        self, scheduler: Scheduler, tmp_path: Path,
    ):
        scheduler.set_task_status = AsyncMock()
        queue = _StubEscalationQueue()
        self._record_storm(scheduler)

        await scheduler.trigger_retry_cap_exhausted(
            't1', run_id='run-abc', cost_usd=3.0,
            escalation_queue=queue, reports_dir=tmp_path / 'reports', cap=10,
        )

        [esc] = queue.submitted
        assert esc.retry_cap_trip is not None
        assert esc.retry_cap_trip['cap'] == 10


# --- Harness-level integration -----------------------------------------------


def _build_report(outcome, *, cost_usd: float = 5.0, steward_cost_usd: float = 2.5):
    from orchestrator.harness import TaskReport

    return TaskReport(
        task_id='t1',
        title='T1',
        outcome=outcome,
        cost_usd=cost_usd,
        steward_cost_usd=steward_cost_usd,
        block_reason='architect returned empty output',
        block_detail='see iteration log',
        block_phase='plan',
    )


def _build_529_report(
    outcome,
    *,
    cost_usd: float = 5.0,
    steward_cost_usd: float = 2.5,
    block_reason: str = 'Planning failed: agent API error: HTTP 529',
    block_phase: str = 'plan',
    api_error_status: int | None = None,
):
    """A 529-flavoured report.  Defaults carry the 5xx evidence in the LEGACY
    marker prose; ``_build_field_only_529_report`` flips it to the structured
    field instead.  Both shapes share this one construction site so the pair
    of tests that contrast them cannot drift apart."""
    from orchestrator.harness import TaskReport

    return TaskReport(
        task_id='t1',
        title='T1',
        outcome=outcome,
        cost_usd=cost_usd,
        steward_cost_usd=steward_cost_usd,
        block_reason=block_reason,
        block_detail='transient provider overload',
        block_phase=block_phase,
        api_error_status=api_error_status,
    )


def _build_field_only_529_report(outcome, **kwargs):
    """Task 3315: a REQUEUED report whose ONLY 5xx evidence is the structured
    ``api_error_status`` field — ``block_reason`` is deliberately MARKER-FREE,
    so the legacy ``agent API error: HTTP <n>`` regex cannot classify it.

    A thin delegator, NOT a second builder: it overrides exactly the three
    fields that differ, so there is nothing here to fall out of sync with
    ``_build_529_report``."""
    return _build_529_report(
        outcome,
        block_reason='implementer produced zero output',
        block_phase='execute',
        api_error_status=529,
        **kwargs,
    )


def _make_harness(config: OrchestratorConfig):
    """Minimal Harness instance for calling _apply_retry_cap directly."""
    from orchestrator.harness import Harness

    harness = Harness.__new__(Harness)
    _init_harness_state_for_test(harness)  # task 1449: initialise digest counters
    harness.config = config
    harness.scheduler = Scheduler(config)
    harness._escalation_queue = None
    harness._run_id = 'run-test'
    return harness


class TestHarnessIntegration:
    """Drive the real _apply_retry_cap helper with a stubbed Scheduler."""

    @pytest.mark.asyncio
    async def test_cap_fires_on_nth_requeue_not_before(
        self, config: OrchestratorConfig,
    ):
        """With requeue_cap=3, cap fires on the 3rd REQUEUED, not the 2nd."""
        from orchestrator.workflow import WorkflowOutcome

        harness = _make_harness(config)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        # After 2 REQUEUEDs: no trigger call.
        requeued_after_1 = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        requeued_after_2 = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert requeued_after_1 is True
        assert requeued_after_2 is True
        assert trigger.await_count == 0
        assert harness.scheduler._requeue_counts['t1'] == 2

        # 3rd REQUEUED fires the trigger exactly once and returns requeued=False.
        requeued_after_3 = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert requeued_after_3 is False  # cap path suppresses cooldown
        assert trigger.await_count == 1
        call = trigger.await_args
        assert call is not None
        assert call.args == ('t1',)
        assert call.kwargs['run_id'] == 'run-test'
        assert call.kwargs['cap'] == config.requeue_cap
        # cumulative cost summed across all 3 attempts
        assert call.kwargs['cost_usd'] == pytest.approx(3 * (5.0 + 2.5))

    @pytest.mark.usefixtures('code_default_config')
    @pytest.mark.asyncio
    async def test_shipped_default_cap_fires_at_its_value(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        from orchestrator.workflow import WorkflowOutcome

        cfg = OrchestratorConfig(max_per_module=1, project_root=tmp_path)
        cap = cfg.requeue_cap
        harness = _make_harness(cfg)
        trigger = AsyncMock()
        monkeypatch.setattr(harness.scheduler, 'trigger_retry_cap_exhausted', trigger)

        for _ in range(cap - 1):
            requeued = await harness._apply_retry_cap(
                't1', _build_report(WorkflowOutcome.REQUEUED), True,
            )
            assert requeued is True
        assert trigger.await_count == 0

        requeued_at_cap = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert requeued_at_cap is False
        assert trigger.await_count == 1
        assert trigger.await_args is not None
        assert trigger.await_args.kwargs['cap'] == cap

    @pytest.mark.asyncio
    async def test_done_clears_counter(self, config: OrchestratorConfig):
        from orchestrator.workflow import WorkflowOutcome

        harness = _make_harness(config)
        harness.scheduler.trigger_retry_cap_exhausted = AsyncMock()  # type: ignore[method-assign]

        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert harness.scheduler._requeue_counts['t1'] == 2

        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.DONE), False,
        )
        assert 't1' not in harness.scheduler._requeue_counts

        # Subsequent REQUEUED starts fresh at 1.
        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert harness.scheduler._requeue_counts['t1'] == 1

    @pytest.mark.asyncio
    async def test_cap_action_returns_false_even_when_caller_requeued_true(
        self, config: OrchestratorConfig,
    ):
        """When cap fires, _apply_retry_cap returns False so release() skips cooldown."""
        from orchestrator.workflow import WorkflowOutcome

        harness = _make_harness(config)
        harness.scheduler.trigger_retry_cap_exhausted = AsyncMock()  # type: ignore[method-assign]

        # Pre-seed 2 attempts (not yet at cap).
        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )

        # Cap-firing attempt must return False regardless of caller's input.
        result = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert result is False

    @pytest.mark.asyncio
    async def test_trigger_exception_does_not_leak(
        self, config: OrchestratorConfig,
    ):
        """A raising trigger must not propagate past _apply_retry_cap.

        The finally block in _run_slot must still reach scheduler.release().
        """
        from orchestrator.workflow import WorkflowOutcome

        harness = _make_harness(config)
        harness.scheduler.trigger_retry_cap_exhausted = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError('boom')
        )

        result: bool | None = None
        for _ in range(3):
            result = await harness._apply_retry_cap(
                't1', _build_report(WorkflowOutcome.REQUEUED), True,
            )
        # Cap fired on the 3rd call — returned False despite the exception.
        assert result is False


# --- Harness dual-ceiling integration ----------------------------------------


class TestHarnessDualCeiling:
    """_apply_retry_cap enforces both genuine and transient ceilings."""

    def _make(self, tmp_path):
        from orchestrator.config import OrchestratorConfig
        cfg = OrchestratorConfig(
            project_root=tmp_path,
            max_per_module=1,
            requeue_cap=3,
            transient_requeue_cap=2,
        )
        return _make_harness(cfg)

    @pytest.mark.asyncio
    async def test_transient_does_not_fire_genuine_cap(self, tmp_path):
        from orchestrator.workflow import WorkflowOutcome
        harness = self._make(tmp_path)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        # 1st transient REQUEUED — no trigger, genuine counter stays empty
        r1 = await harness._apply_retry_cap(
            't1', _build_529_report(WorkflowOutcome.REQUEUED), True,
        )
        assert r1 is True
        assert trigger.await_count == 0
        assert 't1' not in harness.scheduler._requeue_counts
        assert harness.scheduler._transient_requeue_counts['t1'] == 1

    @pytest.mark.asyncio
    async def test_transient_cap_fires_at_transient_ceiling(self, tmp_path):
        from orchestrator.workflow import WorkflowOutcome
        harness = self._make(tmp_path)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        # 1st transient — no trigger
        await harness._apply_retry_cap(
            't1', _build_529_report(WorkflowOutcome.REQUEUED), True,
        )
        assert trigger.await_count == 0

        # 2nd transient — hits transient_requeue_cap=2, trigger fires with cap=2
        r2 = await harness._apply_retry_cap(
            't1', _build_529_report(WorkflowOutcome.REQUEUED), True,
        )
        assert r2 is False
        assert trigger.await_count == 1
        call = trigger.await_args
        assert call is not None
        assert call.kwargs.get('cap') == 2

    @pytest.mark.asyncio
    async def test_genuine_cap_unaffected_by_transient_counts(self, tmp_path):
        from orchestrator.workflow import WorkflowOutcome
        harness = self._make(tmp_path)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        # 3 genuine requeues must fire at cap=3 regardless of transient state
        for _ in range(2):
            await harness._apply_retry_cap(
                't2', _build_report(WorkflowOutcome.REQUEUED), True,
            )
        assert trigger.await_count == 0

        r3 = await harness._apply_retry_cap(
            't2', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert r3 is False
        assert trigger.await_count == 1
        call = trigger.await_args
        assert call is not None
        assert call.kwargs.get('cap') == 3

    @pytest.mark.asyncio
    async def test_both_caps_simultaneous_genuine_takes_precedence(self, tmp_path):
        """When both ceilings fire on the same call, genuine cap takes precedence.

        Scenario: transient count is already at transient_requeue_cap (2) AND
        genuine count is at requeue_cap-1 (2).  The next genuine requeue pushes
        genuine_exhausted=True and transient_exhausted=True simultaneously.
        The harness must choose hit_cap = requeue_cap (3), not transient_requeue_cap (2),
        so the escalation correctly identifies the genuine ceiling as the one that fired.
        """
        from orchestrator.workflow import WorkflowOutcome
        harness = self._make(tmp_path)  # requeue_cap=3, transient_requeue_cap=2
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        # Pre-seed: transient counter already at transient ceiling, genuine at cap-1.
        # We bypass _apply_retry_cap to avoid earlier cap firings.
        harness.scheduler._transient_requeue_counts['t1'] = 2  # at transient_requeue_cap
        harness.scheduler._requeue_counts['t1'] = 2            # one below requeue_cap

        # Final genuine requeue: genuine→3 (= requeue_cap), transient stays at 2 (= transient_cap).
        r = await harness._apply_retry_cap(
            't1', _build_report(WorkflowOutcome.REQUEUED), True,
        )
        assert r is False
        assert trigger.await_count == 1
        call = trigger.await_args
        assert call is not None
        # genuine_exhausted=True takes priority; cap must be requeue_cap (3), not transient (2)
        assert call.kwargs.get('cap') == 3


class TestHarnessThreadsApiErrorStatus:
    """Task 3315 (PRD contract C2): the whole chain — ``TerminalReport ->
    TaskReport -> record_requeue -> is_transient_api_requeue ->
    _transient_requeue_counts`` — driven through the real ``_apply_retry_cap``
    with a real Scheduler, on a report whose reason carries NO marker.
    """

    def _make(self, tmp_path):
        cfg = OrchestratorConfig(
            project_root=tmp_path,
            max_per_module=1,
            requeue_cap=3,
            transient_requeue_cap=2,
        )
        return _make_harness(cfg)

    @pytest.mark.asyncio
    async def test_field_only_report_lands_in_transient_bucket(self, tmp_path):
        from orchestrator.workflow import WorkflowOutcome

        harness = self._make(tmp_path)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        requeued = await harness._apply_retry_cap(
            't1', _build_field_only_529_report(WorkflowOutcome.REQUEUED), True,
        )

        assert requeued is True
        assert trigger.await_count == 0
        assert 't1' not in harness.scheduler._requeue_counts
        assert harness.scheduler._transient_requeue_counts['t1'] == 1

    @pytest.mark.asyncio
    async def test_field_only_report_fires_transient_ceiling_not_genuine(self, tmp_path):
        """The second such requeue trips the TRANSIENT ceiling (cap=2), not
        the genuine one (cap=3) — proving the field alone drove the bucket."""
        from orchestrator.workflow import WorkflowOutcome

        harness = self._make(tmp_path)
        trigger = AsyncMock()
        harness.scheduler.trigger_retry_cap_exhausted = trigger  # type: ignore[method-assign]

        await harness._apply_retry_cap(
            't1', _build_field_only_529_report(WorkflowOutcome.REQUEUED), True,
        )
        assert trigger.await_count == 0

        r2 = await harness._apply_retry_cap(
            't1', _build_field_only_529_report(WorkflowOutcome.REQUEUED), True,
        )

        assert r2 is False
        assert trigger.await_count == 1
        call = trigger.await_args
        assert call is not None
        assert call.kwargs.get('cap') == 2

    @pytest.mark.asyncio
    async def test_marker_free_report_without_field_stays_genuine(self, tmp_path):
        """Control case isolating the field as the causal signal: the SAME
        marker-free reason with ``api_error_status=None`` counts genuine."""
        from orchestrator.workflow import WorkflowOutcome

        harness = self._make(tmp_path)
        harness.scheduler.trigger_retry_cap_exhausted = AsyncMock()  # type: ignore[method-assign]

        report = _build_field_only_529_report(WorkflowOutcome.REQUEUED)
        report.api_error_status = None

        await harness._apply_retry_cap('t1', report, True)

        assert harness.scheduler._requeue_counts['t1'] == 1
        assert 't1' not in harness.scheduler._transient_requeue_counts


class TestHarnessThreadsRequeueCause:
    """Task 6771: TaskReport.requeue_cause rides _apply_retry_cap into the
    requeue history, and a retry-cap storm filed through the real
    EscalationQueue reads back from the digest as an annotated share."""

    def _report(self, cause: RequeueCause):
        from orchestrator.harness import TaskReport
        from orchestrator.workflow import WorkflowOutcome

        return TaskReport(
            task_id='t1',
            title='T1',
            outcome=WorkflowOutcome.REQUEUED,
            cost_usd=1.0,
            steward_cost_usd=0.0,
            block_reason=f'{cause} reason',
            block_detail='d',
            block_phase='plan',
            requeue_cause=cause,
        )

    @pytest.mark.asyncio
    async def test_apply_retry_cap_records_the_cause(
        self, config: OrchestratorConfig,
    ):
        harness = _make_harness(config)

        await harness._apply_retry_cap(
            't1', self._report(RequeueCause.MODULE_LOCK_CONFLICT), True,
        )

        assert harness.scheduler.requeue_history('t1')[-1].requeue_cause is (
            RequeueCause.MODULE_LOCK_CONFLICT
        )

    @pytest.mark.asyncio
    async def test_cap_storm_reads_back_as_an_annotated_share(
        self, config: OrchestratorConfig, tmp_path: Path,
    ):
        from datetime import UTC, datetime, timedelta

        from escalation.queue import EscalationQueue

        from orchestrator import digest

        escalations_dir = tmp_path / 'escalations'
        harness = _make_harness(config)
        harness._escalation_queue = EscalationQueue(escalations_dir)
        harness.scheduler.set_task_status = AsyncMock()

        for _ in range(config.requeue_cap):
            await harness._apply_retry_cap(
                't1', self._report(RequeueCause.WARM_LANE_STEAL_FAILED), True,
            )

        now = datetime.now(UTC)
        stats = digest.aggregate_escalations(
            escalations_dir,
            (now - timedelta(hours=1)).isoformat(),
            (now + timedelta(hours=1)).isoformat(),
        )
        assert str(stats.dominant_category()) == (
            '1/1 retry_cap_exhausted(warm_lane_steal_failed)'
        )
