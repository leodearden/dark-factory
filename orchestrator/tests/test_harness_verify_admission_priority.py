"""Task 8261: the harness's task-verify dispatcher begins every plan wired to the live scheduler.

Under ``verify_admission_order: priority`` a task leg ranks by what its plan's wiring
answers, so a harness that built its dispatcher without that wiring would fall back to
plan-age order with nothing to show for it: a plan with no wiring reports no picks, and
the unknown-tier streak stays silent. These cases pin the wiring at the harness, the one
place it is built. The local verify is a recording stand-in, put in where the harness
builds its dispatcher with every argument the harness passes kept; nothing is verified.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _git_fixtures import seed_repo

from orchestrator import task_verify_dispatch
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.harness import Harness
from orchestrator.task_priority import TaskPriority
from orchestrator.verify import VerifyResult
from orchestrator.verify_admission_gate import AdmissionPlan

pytestmark = [pytest.mark.usefixtures('code_default_config'), pytest.mark.medium]

_TIERS = {
    '7': TaskPriority(tier='high', pinned=False, base_tier='high'),
    '8': TaskPriority(tier='low', pinned=False, base_tier='low'),
}


class _RecordingLocalRun:
    """Stands in for run_scoped_verification and keeps each call's admission plan."""

    def __init__(self) -> None:
        self.plans: list[AdmissionPlan | None] = []

    async def __call__(
        self, *_args: Any, admission_plan: AdmissionPlan | None = None, **_kwargs: Any,
    ) -> VerifyResult:
        self.plans.append(admission_plan)
        return VerifyResult(
            passed=True, test_output='', lint_output='', type_output='', summary='local verdict',
        )


def _harness_verifying_locally(repo: Path, local: _RecordingLocalRun) -> Harness:
    config = OrchestratorConfig(
        project_root=repo, git=GitConfig(main_branch='main'), verify_task_host_policy='local',
    )

    def dispatcher_running(*args: Any, **kwargs: Any) -> task_verify_dispatch.TaskVerifyDispatcher:
        return task_verify_dispatch.TaskVerifyDispatcher(*args, run_local=local, **kwargs)

    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler') as scheduler_class, \
         patch('orchestrator.harness.BriefingAssembler'), \
         patch('orchestrator.harness.TaskVerifyDispatcher', side_effect=dispatcher_running):
        scheduler_class.return_value.task_priority.side_effect = _TIERS.__getitem__
        return Harness(config, deployed_sha=None)


@pytest.mark.asyncio
class TestHarnessDispatcherPlans:
    async def test_a_task_verify_plan_carries_the_scheduler_lookup(self, tmp_path: Path) -> None:
        repo = seed_repo(tmp_path / 'repo')
        local = _RecordingLocalRun()
        harness = _harness_verifying_locally(repo, local)

        result = await harness._task_verify_dispatcher(
            repo, harness.config, [], attempt_id=1, task_id='7', archive_root=None,
        )

        assert result.passed
        [plan] = local.plans
        assert plan is not None
        assert (plan.role, plan.task_id) == ('task', '7')
        assert plan.arrival_priority == _TIERS['7']
        assert plan.priority_wiring is not None
        assert plan.priority_wiring.lookup('8') == _TIERS['8']

    async def test_every_plan_shares_the_one_wiring(self, tmp_path: Path) -> None:
        repo = seed_repo(tmp_path / 'repo')
        local = _RecordingLocalRun()
        harness = _harness_verifying_locally(repo, local)

        for task_id in ('7', '8'):
            await harness._task_verify_dispatcher(
                repo, harness.config, [], attempt_id=1, task_id=task_id, archive_root=None,
            )

        first, second = local.plans
        assert first is not None and second is not None
        assert first.priority_wiring is not None
        assert second.priority_wiring is first.priority_wiring
        assert (first.arrival_priority, second.arrival_priority) == (_TIERS['7'], _TIERS['8'])
