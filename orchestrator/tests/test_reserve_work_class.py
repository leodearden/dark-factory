"""The work class every orchestrator call site declares to the usage gate's allowance reserve (task 10430).

plans/allowance-reserve-by-account-prd.md §6.1, D7 and the 2026-11-17
amendment: a task's agent calls are class ``task`` at the task's effective
tier, re-read at each selection; an operator pin is its own tier, an
automatic pin is not.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _gated_call_sites import make_review_checkpoint, watcher_rotation_harness
from _run_loop_board import build_board_harness, fleet_dir_env
from _steward_helpers import _make_escalation
from _workflow_helpers import FakeBriefing, FakeMcp, FakeScheduler, fixed_prompt
from shared.account_reserve import ReserveConfig, WorkClass, WorkKind, resolve_work_class
from shared.cost_store import CostStore
from shared.project_layout import runs_db
from shared.testing import make_gate_mock
from shared.testing_reserve import (
    PROTECTED,
    RESERVE_ACCOUNT,
    ReserveClock,
    cap_all_but_reserve,
    reserve_gate,
)
from shared.usage_gate import UsageGate

from orchestrator.agents.invoke import AgentResult
from orchestrator.agents.roles import IMPLEMENTER
from orchestrator.config import FusedMemoryConfig, OrchestratorConfig, SandboxConfig
from orchestrator.overrides import OverrideStore
from orchestrator.reserve_work_class import admit_tiers_problem, task_work_class
from orchestrator.review_checkpoint import ReviewOutcome
from orchestrator.scheduler import Scheduler, TaskAssignment
from orchestrator.steward import TaskSteward
from orchestrator.task_priority import PINNED, TaskPriority, TaskPriorityLookup
from orchestrator.verify import VerifyResult
from orchestrator.workflow import TaskWorkflow

pytestmark = pytest.mark.medium

PROJECT = 'p'


def _pending(task_id: str, priority: str, *, deps: tuple[str, ...] = ()) -> dict:
    return {
        'id': task_id, 'title': f'Task {task_id}', 'status': 'pending',
        'dependencies': [{'id': d} for d in deps],
        'metadata': {'files': [f'{task_id}/src']}, 'priority': priority,
    }


def _scheduler(tmp_path: Path) -> tuple[Scheduler, OverrideStore]:
    store = OverrideStore(tmp_path / 'overrides.db')
    scheduler = Scheduler(
        OrchestratorConfig(project_root=tmp_path, max_per_module=1), None,
        override_store=store, state_snapshot_path=tmp_path / 'scheduler_state.json',
    )
    scheduler.finish_startup()
    return scheduler, store


async def _tick(scheduler: Scheduler, tasks: list[dict]) -> None:
    scheduler.get_tasks = AsyncMock(return_value=tasks)
    await scheduler.acquire_next()


def _class_now(
    lookup: TaskPriorityLookup | None, task_id: str, own_priority: object,
) -> WorkClass:
    return task_work_class(
        project_id=PROJECT, task_id=task_id, role='implementer',
        lookup=lookup, own_priority=own_priority,
    )()


class TestTaskTier:

    @pytest.mark.asyncio
    async def test_a_low_task_a_critical_task_waits_on_is_critical(self, tmp_path: Path) -> None:
        scheduler, _ = _scheduler(tmp_path)
        await _tick(scheduler, [_pending('L', 'low'), _pending('C', 'critical', deps=('L',))])

        assert _class_now(scheduler.task_priority, 'L', 'low') == WorkClass(
            kind=WorkKind.TASK, project_id=PROJECT, tier='critical', task_id='L', role='implementer',
        )

    @pytest.mark.parametrize('own_priority, tier', [
        ('low', 'low'), (None, 'medium'), ('not-a-tier', 'medium'),
    ])
    def test_without_a_tick_the_tier_is_the_tasks_own(
        self, tmp_path: Path, own_priority: object, tier: str,
    ) -> None:
        scheduler, _ = _scheduler(tmp_path)

        assert _class_now(scheduler.task_priority, 'L', own_priority).tier == tier

    def test_without_a_lookup_the_tier_is_the_tasks_own(self) -> None:
        assert _class_now(None, 'L', 'high').tier == 'high'

    def test_the_tier_is_read_again_at_every_call(self) -> None:
        answers: Iterator[TaskPriority] = iter([TaskPriority(tier='low'), TaskPriority(tier='high')])

        def changing(task_id: str) -> TaskPriority:
            return next(answers)

        work_class = task_work_class(
            project_id=PROJECT, task_id='L', role='implementer', lookup=changing, own_priority='low',
        )

        assert (work_class().tier, work_class().tier) == ('low', 'high')


class TestPins:
    """The 2026-11-17 amendment: only an operator's pin is admitted as a pin."""

    @pytest.mark.asyncio
    async def test_an_operator_pin_is_pinned(self, tmp_path: Path) -> None:
        scheduler, store = _scheduler(tmp_path)
        store.set_override(str(tmp_path), 'P', pinned=True)
        await _tick(scheduler, [_pending('P', 'low')])

        assert _class_now(scheduler.task_priority, 'P', 'low') == WorkClass(
            kind=WorkKind.TASK, project_id=PROJECT, tier=PINNED, task_id='P', role='implementer',
        )

    @pytest.mark.asyncio
    async def test_a_watchdog_pin_keeps_the_base_tier(self, tmp_path: Path) -> None:
        scheduler, store = _scheduler(tmp_path)
        store.create_watchdog_pin(
            str(tmp_path), 'W', ttl_until=datetime.now(UTC) + timedelta(days=1),
        )
        await _tick(scheduler, [_pending('W', 'low'), _pending('A', 'medium')])

        assert scheduler.task_priority('W').tier == PINNED
        assert _class_now(scheduler.task_priority, 'W', 'low').tier == 'low'

    @pytest.mark.asyncio
    async def test_a_main_health_fix_pin_keeps_the_base_tier(self, tmp_path: Path) -> None:
        scheduler, store = _scheduler(tmp_path)
        store.pin_main_health_fix(str(tmp_path), 'M')
        await _tick(scheduler, [_pending('M', 'low'), _pending('A', 'medium')])

        assert scheduler.task_priority('M').tier == PINNED
        assert _class_now(scheduler.task_priority, 'M', 'low').tier == 'low'

    @pytest.mark.asyncio
    async def test_an_unpinned_task_a_critical_task_waits_on_beside_a_pin_is_critical(
        self, tmp_path: Path,
    ) -> None:
        scheduler, store = _scheduler(tmp_path)
        store.set_override(str(tmp_path), 'P', pinned=True)
        await _tick(scheduler, [
            _pending('P', 'low'), _pending('L', 'low'), _pending('C', 'critical', deps=('L',)),
        ])

        assert _class_now(scheduler.task_priority, 'L', 'low').tier == 'critical'

    def test_an_inherited_pin_is_pinned(self) -> None:
        def inherited(task_id: str) -> TaskPriority:
            return TaskPriority(tier=PINNED, pinned=False, base_tier='low')

        assert _class_now(inherited, 'I', 'low').tier == PINNED


def _reserve_config(admit_tiers: dict[str, list[str]]) -> ReserveConfig:
    return ReserveConfig.model_validate({
        'account': RESERVE_ACCOUNT, 'weekly_reset_utc': 'mon 21:00', 'release_hours': 36,
        'admit_tiers': admit_tiers,
    })


class TestAdmitTierNames:
    """Item 7: the reserve may admit only the tiers the scheduler knows, plus pinned."""

    @pytest.mark.parametrize('admit_tiers', [
        pytest.param({'default': ['pinned', 'critical', 'high']}, id='default'),
        pytest.param(
            {'default': ['high'], 'p': ['critical', 'high', 'medium', 'low', 'polish']},
            id='per-project',
        ),
    ])
    def test_known_names_are_no_problem(self, admit_tiers: dict[str, list[str]]) -> None:
        assert admit_tiers_problem(_reserve_config(admit_tiers)) is None

    def test_an_unknown_default_name_is_named_with_the_known_ones(self) -> None:
        reason = admit_tiers_problem(_reserve_config({'default': ['critical', 'urgent']}))

        assert reason is not None
        assert 'urgent' in reason
        for known in ('pinned', 'critical', 'high', 'medium', 'low', 'polish'):
            assert known in reason

    def test_an_unknown_project_name_names_the_project(self) -> None:
        reason = admit_tiers_problem(
            _reserve_config({'default': ['high'], 'reify': ['high', 'hgih']}),
        )

        assert reason is not None
        assert 'reify' in reason
        assert 'hgih' in reason

    def test_equal_blocks_give_the_same_reason(self) -> None:
        tiers = {'default': ['urgent', 'high'], 'p': ['zz', 'aa']}

        assert admit_tiers_problem(_reserve_config(tiers)) == admit_tiers_problem(
            _reserve_config(dict(tiers)),
        )


def _answering(tier: str) -> TaskPriorityLookup:
    def lookup(task_id: str) -> TaskPriority:
        return TaskPriority(tier=tier, pinned=False, base_tier=tier)

    return lookup


class TestTaskRoles:

    @pytest.mark.asyncio
    async def test_a_role_invocation_declares_the_tasks_live_class(self, tmp_path: Path) -> None:
        gate = make_gate_mock()
        workflow = TaskWorkflow(
            assignment=TaskAssignment(
                task_id='4242', task={'id': '4242', 'title': 'T', 'priority': 'low'}, modules=[],
            ),
            config=OrchestratorConfig(
                project_root=tmp_path, fused_memory=FusedMemoryConfig(project_id=PROJECT),
                sandbox=SandboxConfig(enabled=False),
            ),
            git_ops=MagicMock(),
            scheduler=FakeScheduler(),
            briefing=FakeBriefing(),
            mcp=FakeMcp(),
            usage_gate=gate,
            task_priority=_answering('critical'),
        )

        with patch(
            'orchestrator.workflow.invoke_agent',
            new=AsyncMock(return_value=AgentResult(success=True, output='done')),
        ):
            await workflow._invoke(IMPLEMENTER, fixed_prompt('p'), tmp_path)

        declared = gate.invoke_slot.call_args.kwargs['work_class']
        assert not isinstance(declared, WorkClass)
        assert resolve_work_class(declared) == WorkClass(
            kind=WorkKind.TASK, project_id=PROJECT, tier='critical', task_id='4242',
            role=IMPLEMENTER.name,
        )


_ANY_TIME = ('2000-01-01T00:00:00+00:00', '2100-01-01T00:00:00+00:00')


@contextlib.asynccontextmanager
async def _b2_gate(tmp_path: Path) -> AsyncIterator[tuple[UsageGate, CostStore]]:
    """A real gate in the B2 state: every account but the reserve capped, inside its protected window."""
    gate = reserve_gate(tmp_path, clock=ReserveClock(PROTECTED))
    cap_all_but_reserve(gate)
    store = CostStore(tmp_path / 'runs.db')
    await store.open()
    gate.attach_cost_store(store)
    try:
        yield gate, store
    finally:
        await gate.shutdown()
        await store.close()


async def _served(store: CostStore) -> list[dict]:
    """The details of every ``reserve_served`` row, once the gate's fire-and-forget write landed.

    ``UsageGate.shutdown`` cancels a write still pending, so the rows are awaited, not drained.
    The per-test timeout is the only hang backstop.
    """
    while True:
        rows = await store.account_events_in_window(*_ANY_TIME, event_type='reserve_served')
        if rows:
            return [json.loads(row['details']) for row in rows]
        await asyncio.sleep(0)


def _succeeded(structured_output: dict | None = None) -> AgentResult:
    return AgentResult(
        success=True, output='done', cost_usd=0.25, turns=2, duration_ms=1000,
        structured_output=structured_output,
    )


class TestEssentialWorkIsServedByTheReserve:
    """C8: in the B2 state the review checkpoint, the watcher and a low task's steward still run."""

    @pytest.mark.asyncio
    async def test_the_review_checkpoint_completes_on_the_reserve(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=VerifyResult(
                passed=True, summary='OK', test_output='', lint_output='', type_output='',
            )),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.ReviewCheckpoint._save_report', lambda *a, **kw: None,
        )
        async with _b2_gate(tmp_path) as (gate, store):
            checkpoint = make_review_checkpoint(usage_gate=gate, project_id=PROJECT)
            with patch(
                'orchestrator.review_checkpoint.invoke_agent',
                new=AsyncMock(return_value=_succeeded(
                    structured_output={'findings': [], 'summary': 'all good'},
                )),
            ):
                report = await checkpoint.run_focused()
            served = await _served(store)

        assert report.outcome is not ReviewOutcome.SKIPPED_CAPPED
        assert [(row['kind'], row['role']) for row in served] == [('essential', 'deep_reviewer')]

    @pytest.mark.asyncio
    async def test_the_watcher_rotation_runs_on_the_reserve(self, tmp_path: Path) -> None:
        async with _b2_gate(tmp_path) as (gate, store):
            h = watcher_rotation_harness(tmp_path, gate)
            with patch('orchestrator.harness.invoke_agent', new=AsyncMock(return_value=_succeeded())):
                result = await h._run_watcher_rotation()
            served = await _served(store)

        assert (result.success, result.account_name) == (True, RESERVE_ACCOUNT)
        assert [(row['kind'], row['role']) for row in served] == [
            ('essential', 'escalation-watcher-auto'),
        ]

    @pytest.mark.asyncio
    async def test_a_low_tasks_steward_session_runs_on_the_reserve(
        self, tmp_path: Path, make_steward,
    ) -> None:
        async with _b2_gate(tmp_path) as (gate, store):
            steward: TaskSteward = make_steward(task={'id': '42', 'title': 'T', 'priority': 'low'})
            steward.usage_gate = gate
            with patch('orchestrator.steward.invoke_agent', new=AsyncMock(return_value=_succeeded())):
                result = await steward._invoke_with_session(
                    prompt='handle it', cwd=steward.worktree, mcp_config={},
                    per_invocation_budget=3.0, escalation=_make_escalation(),
                )
            served = await _served(store)

        assert result.account_name == RESERVE_ACCOUNT
        assert steward.metrics.subprocess_attempts == 1
        assert [(row['kind'], row['role'], row['task_id']) for row in served] == [
            ('essential', 'steward', '42'),
        ]

    @pytest.mark.asyncio
    async def test_a_low_tasks_pre_triage_runs_on_the_reserve(
        self, tmp_path: Path, make_steward,
    ) -> None:
        suggestions = [
            {'description': f'suggestion {i}', 'location': f'f{i}.py', 'reviewer': 'r', 'category': 'style'}
            for i in range(12)
        ]
        escalation = _make_escalation(detail=json.dumps(suggestions), category='review_suggestions')
        async with _b2_gate(tmp_path) as (gate, store):
            steward: TaskSteward = make_steward(task={'id': '42', 'title': 'T', 'priority': 'low'})
            steward.usage_gate = gate
            with patch('orchestrator.steward.invoke_agent', new=AsyncMock(return_value=_succeeded())):
                await steward._pre_triage_suggestions(escalation)
            served = await _served(store)

        assert (steward.metrics.invocations, steward.metrics.subprocess_attempts) == (1, 1)
        assert [(row['kind'], row['role'], row['task_id']) for row in served] == [
            ('essential', 'triage', '42'),
        ]


class TestHarnessStartUp:

    @pytest.mark.host
    @pytest.mark.asyncio
    async def test_starting_the_harness_records_the_reserve_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fleet_dir_env(monkeypatch, tmp_path, 'orchestrator-reserve-config-test.service')
        h, _board = build_board_harness(tmp_path, monkeypatch, general_slots=1, reserve=1, tasks=[])
        accounts_dir = tmp_path / 'accounts'
        accounts_dir.mkdir()
        h.usage_gate = reserve_gate(accounts_dir, clock=ReserveClock(PROTECTED))

        await h.run(until_idle=True)

        store = CostStore(runs_db(h.config.project_root))
        await store.open()
        try:
            rows = await store.account_events_in_window(*_ANY_TIME, event_type='reserve_config')
        finally:
            await store.close()
        assert [(row['account_name'], row['project_id']) for row in rows] == [
            (RESERVE_ACCOUNT, h.config.fused_memory.project_id),
        ]
        assert rows[0]['run_id']
        assert json.loads(rows[0]['details'])['state'] == 'active'
