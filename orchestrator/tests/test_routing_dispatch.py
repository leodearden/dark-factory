"""Unit tests for the shared out-of-band routing helper (task η,
plans/adaptive-model-routing-prd.md).

``orchestrator.routing_dispatch.resolve_and_record_route`` centralizes, for
the five out-of-band LLM dispatch sites (steward main + inner triage,
deep_reviewer, module_tagger, unblock_auto), the same resolve → emit → mirror
telemetry that ``TaskWorkflow._invoke``/``_record_routing_decision`` do inline
(workflow.py, task ε/γ — out of this task's locked scope). It:

1. builds a ``RouteInputs`` (with best-effort ceiling spend) and calls
   ``orchestrator.routing.resolve_route``, returning the ``RoutingDecision``;
2. emits exactly one ``EventType.routing_decision`` event (guarded on
   ``event_store``);
3. best-effort mirrors ``metadata.routing`` — persisted via
   ``scheduler.update_task(metadata_mode='merge')`` when a scheduler+task_id
   are given, and/or in-memory onto a supplied mutable task dict.

RED phase (step-1): ``orchestrator.routing_dispatch`` does not exist yet, so
every test below fails at import.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import pydantic_spec, stamp_stock_routing_config
from _recording_event_store import _RecordingEventStore

from orchestrator.agents.prompt_digest import digest_for_role
from orchestrator.agents.roles import STEWARD
from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.routing import PlanShape, RoleDefaults, RoutingDecision
from orchestrator.routing_dispatch import resolve_and_record_route
from orchestrator.workflow_types import WorkflowState

_HELPER = 'orchestrator.routing_dispatch'

_STEWARD_DEFAULTS = RoleDefaults(model='opus', effort='high', budget_usd=5.0, max_turns=100)
_SYSTEM_PROMPT = 'You are a test role.'
# A lone surrogate cannot be UTF-8 encoded, so digesting this prompt raises.
_UNENCODABLE_PROMPT = 'You are a test role.\ud800'


def _mk_cfg(*, ceilings: dict | None = None):
    """Stock mock config with a deterministic per-role config layer for 'steward'."""
    cfg = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    cfg.fused_memory.project_id = 'dark_factory'
    stamp_stock_routing_config(cfg)
    if ceilings is not None:
        cfg.routing.per_model_daily_ceiling_usd = ceilings
    # Deterministic config-layer values for role_name='steward' (real
    # resolve_route path tests read these).
    cfg.models.steward = 'sonnet'
    cfg.budgets.steward = 5.0
    cfg.max_turns.steward = 100
    cfg.effort.steward = 'high'
    cfg.backends.steward = 'claude'
    return cfg


def _fake_decision(*, model: str = 'haiku') -> RoutingDecision:
    return RoutingDecision(
        model=model,
        effort='low',
        budget_usd=1.23,
        max_turns=17,
        source_layer='config',
        rule_id=None,
        rejected=(),
    )


def _routing_entries(rec: _RecordingEventStore) -> list[dict]:
    return [entry for (etype, entry) in rec.events if etype == EventType.routing_decision]


@pytest.mark.asyncio
class TestReturnsDecisionAndBuildsInputs:
    """(a) resolve_and_record_route returns resolve_route's decision and builds
    the RouteInputs correctly."""

    async def test_returns_decision_and_builds_route_inputs(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        with patch(f'{_HELPER}.resolve_route', return_value=fake) as mock_resolve:
            decision = await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={'routing': {'routing_tier': 3}, 'dispatch_count': 5},
            )

        assert decision is fake
        mock_resolve.assert_called_once()
        route_inputs = mock_resolve.call_args.args[0]
        assert route_inputs.role_name == 'steward'
        assert route_inputs.routing_tier == 3
        assert route_inputs.dispatch_count == 5
        assert route_inputs.role_defaults == _STEWARD_DEFAULTS
        assert route_inputs.spend_by_model == {}
        assert mock_resolve.call_args.args[1] is cfg


@pytest.mark.asyncio
class TestEmitsRoutingDecisionEvent:
    """(b)/(c) exactly one routing_decision event when an event_store is given;
    none (and no raise) when it is None."""

    async def test_emits_one_event_with_mirror_payload(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        rec = _RecordingEventStore()
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=rec,
            )

        entries = _routing_entries(rec)
        assert len(entries) == 1, f'expected one routing_decision event; got {rec.events!r}'
        data = entries[0]['data']
        assert data['role'] == 'steward'
        assert data['model'] == 'haiku'
        assert data['effort'] == 'low'
        assert data['budget_usd'] == 1.23
        assert data['max_turns'] == 17
        assert data['source_layer'] == 'config'
        assert isinstance(data['inputs_digest'], str) and data['inputs_digest']

    async def test_no_event_store_does_not_raise(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            decision = await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=None,
            )
        assert decision is fake


@pytest.mark.asyncio
class TestRecordsPlanShape:
    """The event and the in-memory mirror carry the plan shape the caller
    passed: step and module counts, null when there is none."""

    async def _record(self, plan_shape: PlanShape | None) -> tuple[dict, dict]:
        rec = _RecordingEventStore()
        task: dict = {}
        with patch(f'{_HELPER}.resolve_route', return_value=_fake_decision()):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=_mk_cfg(),
                task_id='2537',
                task_metadata={},
                plan_shape=plan_shape,
                event_store=rec,
                in_memory_task=task,
            )
        (entry,) = _routing_entries(rec)
        return entry['data'], task['metadata']['routing']['latest']

    async def test_plan_shape_is_recorded(self) -> None:
        data, latest = await self._record(PlanShape(step_count=5, module_paths=('a', 'b', 'c')))

        assert (data['plan_steps'], data['plan_modules']) == (5, 3)
        assert (latest['plan_steps'], latest['plan_modules']) == (5, 3)

    async def test_no_plan_shape_records_nulls(self) -> None:
        data, latest = await self._record(None)

        for record in (data, latest):
            assert 'plan_steps' in record and 'plan_modules' in record
            assert record['plan_steps'] is None
            assert record['plan_modules'] is None


@pytest.mark.asyncio
class TestAppliedBudgetAnnotation:
    """`applied_budget_usd` surfaces a caller-enforced per-invocation cap that
    differs in kind from the resolver's advisory ``budget_usd`` (today: the
    steward's lifetime-capped ``per_invocation_budget``) in the
    routing_decision event, so cost triage is not misled into reading the
    advisory ``budget_usd`` as the enforced ceiling (reviewer suggestion, task
    η amendment). Absent → byte-equivalent event for every other site."""

    async def test_applied_budget_annotates_event(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()  # budget_usd=1.23 (resolver-advisory)
        rec = _RecordingEventStore()
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            decision = await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=rec,
                applied_budget_usd=3.0,
            )
        # The returned decision is untouched — the resolver still owns budget_usd.
        assert decision.budget_usd == 1.23
        data = _routing_entries(rec)[0]['data']
        # Advisory resolved budget is still recorded verbatim...
        assert data['budget_usd'] == 1.23
        # ...alongside the actually-applied cap + an explicit advisory flag.
        assert data['applied_budget_usd'] == 3.0
        assert data['budget_usd_advisory'] is True

    async def test_no_applied_budget_leaves_event_unannotated(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        rec = _RecordingEventStore()
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=rec,
            )
        data = _routing_entries(rec)[0]['data']
        # Byte-equivalent event at every non-steward site: no annotation keys.
        assert 'applied_budget_usd' not in data
        assert 'budget_usd_advisory' not in data


@pytest.mark.asyncio
class TestEmitsPhase:
    """A per-task caller's workflow phase lands on the persisted
    routing_decision row's phase column, matching the site's own
    invocation_end row; project-level/batch callers pass none and the column
    stays NULL (task 5350)."""

    async def _emit(
        self, store: EventStore, phase: WorkflowState | None = None,
    ) -> None:
        with patch(f'{_HELPER}.resolve_route', return_value=_fake_decision()):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=_mk_cfg(),
                task_id='5350',
                task_metadata={},
                event_store=store,
                phase=phase,
            )

    async def test_phase_is_stamped_on_the_event_row(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / 'runs.db', 'run-test')
        await self._emit(store, phase=WorkflowState.BLOCKED)

        rows = store.fetch_events_by_type(EventType.routing_decision)
        assert len(rows) == 1, rows
        assert rows[0]['phase'] == 'blocked'

    async def test_no_phase_leaves_column_null(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / 'runs.db', 'run-test')
        await self._emit(store)

        rows = store.fetch_events_by_type(EventType.routing_decision)
        assert len(rows) == 1, rows
        assert rows[0]['phase'] is None


@pytest.mark.asyncio
class TestHonorsModelOverride:
    """(d) a model_overrides entry in the supplied task_metadata wins via the
    real resolve_route path."""

    async def test_override_resolves_to_that_model(self) -> None:
        cfg = _mk_cfg()
        rec = _RecordingEventStore()
        decision = await resolve_and_record_route(
            role_name='steward',
            system_prompt=_SYSTEM_PROMPT,
            role_defaults=_STEWARD_DEFAULTS,
            config=cfg,
            task_id='2537',
            task_metadata={'model_overrides': {'steward': 'haiku'}},
            event_store=rec,
        )
        assert decision.model == 'haiku'
        assert decision.source_layer == 'metadata_override'
        data = _routing_entries(rec)[0]['data']
        assert data['model'] == 'haiku'
        assert data['source_layer'] == 'metadata_override'


@pytest.mark.asyncio
class TestMirrorsMetadata:
    """(e)/(f) persisted scheduler mirror + in-memory task-dict mirror."""

    async def test_scheduler_mirror_written_merge_mode(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                scheduler=scheduler,
            )

        scheduler.update_task.assert_awaited_once()
        call = scheduler.update_task.call_args
        assert call.args[0] == '2537'
        assert call.args[1]['routing']['latest']['model'] == 'haiku'
        assert call.kwargs.get('metadata_mode') == 'merge'

    async def test_in_memory_task_dict_mutated(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        task: dict = {}
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                in_memory_task=task,
            )
        assert task['metadata']['routing']['latest']['model'] == 'haiku'

    async def test_no_scheduler_mirror_without_task_id(self) -> None:
        """module_tagger's batch shape: scheduler present but task_id None → no mirror."""
        cfg = _mk_cfg()
        fake = _fake_decision()
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='module_tagger',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id=None,
                task_metadata={},
                scheduler=scheduler,
            )
        scheduler.update_task.assert_not_awaited()


@pytest.mark.asyncio
class TestGracefulDegradation:
    """(g) telemetry never crashes a caller: a scheduler write failure still
    emits the event; a decision-record build failure swallows event + mirror."""

    async def test_scheduler_failure_still_emits_event(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        rec = _RecordingEventStore()
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(side_effect=RuntimeError('boom'))
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            decision = await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=rec,
                scheduler=scheduler,
            )
        assert decision is fake
        assert len(_routing_entries(rec)) == 1

    async def test_mirror_build_failure_swallowed(self) -> None:
        cfg = _mk_cfg()
        fake = _fake_decision()
        rec = _RecordingEventStore()
        task: dict = {}
        with (
            patch(f'{_HELPER}.resolve_route', return_value=fake),
            patch(f'{_HELPER}.RoutingDecisionMirror', side_effect=RuntimeError('boom')),
        ):
            decision = await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                event_store=rec,
                in_memory_task=task,
            )
        # The build failure is caught before any emit/mirror is attempted.
        assert decision is fake
        assert _routing_entries(rec) == []
        assert 'metadata' not in task


@pytest.mark.asyncio
class TestCeilingSpendQuery:
    """(h) cost_store.model_cost_in_window is awaited only when
    per_model_daily_ceiling_usd is non-empty AND a cost_store is present."""

    async def test_stock_ceilings_fire_zero_queries(self) -> None:
        cfg = _mk_cfg()  # per_model_daily_ceiling_usd == {} (stock)
        fake = _fake_decision()
        cost_store = MagicMock()
        cost_store.model_cost_in_window = AsyncMock(return_value=0.0)
        with patch(f'{_HELPER}.resolve_route', return_value=fake):
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                cost_store=cost_store,
            )
        cost_store.model_cost_in_window.assert_not_awaited()

    async def test_configured_ceiling_awaits_query_for_that_model(self) -> None:
        cfg = _mk_cfg(ceilings={'opus': 50.0})
        fake = _fake_decision()
        cost_store = MagicMock()
        cost_store.model_cost_in_window = AsyncMock(return_value=0.0)
        with patch(f'{_HELPER}.resolve_route', return_value=fake) as mock_resolve:
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                cost_store=cost_store,
            )
        cost_store.model_cost_in_window.assert_awaited_once()
        assert cost_store.model_cost_in_window.call_args.args[0] == 'opus'
        # The gathered spend flows into RouteInputs.spend_by_model.
        assert mock_resolve.call_args.args[0].spend_by_model == {'opus': 0.0}

    async def test_no_cost_store_fires_zero_queries(self) -> None:
        cfg = _mk_cfg(ceilings={'opus': 50.0})
        fake = _fake_decision()
        with patch(f'{_HELPER}.resolve_route', return_value=fake) as mock_resolve:
            await resolve_and_record_route(
                role_name='steward',
                system_prompt=_SYSTEM_PROMPT,
                role_defaults=_STEWARD_DEFAULTS,
                config=cfg,
                task_id='2537',
                task_metadata={},
                cost_store=None,
            )
        assert mock_resolve.call_args.args[0].spend_by_model == {}


@pytest.mark.asyncio
class TestEventCarriesPromptDigest:
    """The routing_decision event carries the digest of the role's constant
    prompt text (plans/quality-dashboard-prd.md decision 10)."""

    async def _digest(
        self, system_prompt: str, *, in_memory_task: dict | None = None,
    ) -> str | None:
        rec = _RecordingEventStore()
        await resolve_and_record_route(
            role_name='steward',
            system_prompt=system_prompt,
            role_defaults=_STEWARD_DEFAULTS,
            config=_mk_cfg(),
            task_id='2537',
            task_metadata={},
            in_memory_task=in_memory_task,
            event_store=rec,
        )
        (entry,) = _routing_entries(rec)
        return entry['data']['prompt_digest']

    async def test_same_prompt_gives_the_role_digest(self) -> None:
        first = await self._digest(STEWARD.system_prompt)
        second = await self._digest(STEWARD.system_prompt)

        assert first == second
        assert first is not None
        assert re.fullmatch(r'[0-9a-f]{64}', first)
        assert first == digest_for_role('steward', STEWARD.system_prompt)

    async def test_a_different_prompt_moves_the_digest(self) -> None:
        stock = await self._digest(STEWARD.system_prompt)
        edited = await self._digest(STEWARD.system_prompt + '\nchanged rule')

        assert stock != edited

    async def test_a_digest_failure_still_records_the_decision(self) -> None:
        task: dict = {'metadata': {}}

        digest = await self._digest(_UNENCODABLE_PROMPT, in_memory_task=task)

        assert digest is None
        assert task['metadata']['routing']['history']
