"""The work class every orchestrator call site declares to the usage gate's allowance reserve (task 10430).

plans/allowance-reserve-by-account-prd.md §6.1, D7 and the 2026-11-17
amendment: a task's agent calls are class ``task`` at the task's effective
tier, re-read at each selection; an operator pin is its own tier, an
automatic pin is not.
"""
from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _workflow_helpers import FakeBriefing, FakeMcp, FakeScheduler, fixed_prompt
from shared.account_reserve import WorkClass, WorkKind, resolve_work_class
from shared.testing import make_gate_mock

from orchestrator.agents.invoke import AgentResult
from orchestrator.agents.roles import IMPLEMENTER
from orchestrator.config import FusedMemoryConfig, OrchestratorConfig, SandboxConfig
from orchestrator.overrides import OverrideStore
from orchestrator.reserve_work_class import task_work_class
from orchestrator.scheduler import Scheduler, TaskAssignment
from orchestrator.task_priority import PINNED, TaskPriority, TaskPriorityLookup
from orchestrator.workflow import TaskWorkflow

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
            scheduler=FakeScheduler(),  # type: ignore[arg-type]
            briefing=FakeBriefing(),  # type: ignore[arg-type]
            mcp=FakeMcp(),  # type: ignore[arg-type]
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
