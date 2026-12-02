"""The main-health probe runs every verify at its CALLER's role.

``verify.verify_failure_is_preexisting_on_main`` is reached from the task path
(role ``task``) and from the merge lane (role ``merge``). Whichever caller asks,
the signature probe and both isolated confirm re-runs are admitted under that
caller's role, and only a merge-role caller pays for the junit baseline diff
(design: plans/verify-oversubscription-control-prd.md §10).

The verifies themselves are recorders standing in for ``run_scoped_verification``
and ``run_verification``; ``MainProbeHarness`` supplies the main-probe worktree
and the main SHA. The task path is driven through the workflow's verify loop
with the real probe underneath; the merge lane's side is pinned in
test_merge_lane_main_health_probe.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _main_probe_doubles import MainProbeHarness

from orchestrator import verify
from orchestrator.agents.invoke import AgentResult
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig, ModuleConfig, OrchestratorConfig
from orchestrator.scheduler import TaskAssignment
from orchestrator.verify import VerifyResult
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

MAIN_SHA = 'feedface' * 5
MODULE = ModuleConfig(prefix='orchestrator', test_command='pytest tests')
TEST_FILE = 'orchestrator/tests/test_x.py'
NODE_A = f'{TEST_FILE}::test_a'
JUNIT_A = 'tests.test_x::test_a'

PASSED = VerifyResult(
    passed=True, test_output='', lint_output='', type_output='', summary='all checks passed',
)

COMPILE_ERROR = VerifyResult(
    passed=False,
    test_output='',
    lint_output='',
    type_output='error TS2322: StatusBar.tsx:12',
    summary='tsc failed',
    cause_hint='error TS2322: StatusBar.tsx',
    category='compile_error',
)

TEST_FAILURE = VerifyResult(
    passed=False,
    test_output=f'FAILED {NODE_A} - AssertionError\n1 failed, 900 passed in 60.00s\n',
    lint_output='',
    type_output='',
    summary='Failures: tests failed',
    cause_hint=f'FAILED {NODE_A}',
    category='test_failure',
)

JUNIT_TEST_FAILURE = VerifyResult(
    passed=False,
    test_output=TEST_FAILURE.test_output,
    lint_output='',
    type_output='',
    summary='Failures: tests failed',
    cause_hint=f'FAILED {NODE_A}',
    category='test_failure',
    failing_test_ids=[JUNIT_A],
    failing_leg_categories=['test_failure'],
)

Role = Literal['merge', 'task']
ROLES: tuple[Role, ...] = ('merge', 'task')


@pytest.fixture(autouse=True)
def _fresh_probe_caches() -> Iterator[None]:
    verify.clear_main_probe_caches()
    yield
    verify.clear_main_probe_caches()


class _MainSide:
    """Bare main as the probe sees it: what each verify answers, and the role it was asked at."""

    def __init__(self, tmp_path: Path, *, scoped: VerifyResult, rerun: VerifyResult = PASSED) -> None:
        self.config = OrchestratorConfig(
            project_root=tmp_path,
            max_concurrent_tasks=1,
            git=GitConfig(
                main_branch='main', branch_prefix='task/', remote='origin',
                worktree_dir='.worktrees',
            ),
        )
        self.probe = MainProbeHarness(self.config, MAIN_SHA, tmp_path / 'probe')
        probe_test_file = tmp_path / 'probe' / TEST_FILE
        probe_test_file.parent.mkdir(parents=True)
        probe_test_file.write_text('def test_a():\n    pass\n')
        self.task_worktree = tmp_path / 'task-wt'
        self.task_worktree.mkdir()
        self.scoped = scoped
        self.rerun = rerun
        self.scoped_roles: list[str | None] = []
        self.rerun_roles: list[str | None] = []

    async def run_scoped_verification(self, worktree, config, module_configs, task_files=None, **kwargs):
        self.scoped_roles.append(kwargs.get('role'))
        return self.scoped

    async def run_verification(self, worktree, config, module_config=None, **kwargs):
        self.rerun_roles.append(kwargs.get('role'))
        return self.rerun

    def all_roles(self) -> list[str | None]:
        return [*self.scoped_roles, *self.rerun_roles]

    async def classify(self, failing: VerifyResult, *, role: Role) -> tuple[bool, str]:
        with (
            patch.object(verify, 'run_scoped_verification', side_effect=self.run_scoped_verification),
            patch.object(verify, 'run_verification', side_effect=self.run_verification),
        ):
            return await verify.verify_failure_is_preexisting_on_main(
                self.task_worktree, self.config, [MODULE], None, failing, self.probe.git_ops,
                role=role,
            )


class TestSignatureProbeRunsAtTheCallersRole:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('role', ROLES)
    async def test_the_signature_probe_carries_the_callers_role(self, tmp_path: Path, role: Role) -> None:
        main = _MainSide(tmp_path, scoped=COMPILE_ERROR)

        verdict = await main.classify(COMPILE_ERROR, role=role)

        assert verdict == (True, MAIN_SHA)
        assert main.scoped_roles == [role]


def _task_workflow_at_verify(main: _MainSide) -> TaskWorkflow:
    """A task workflow ready for its verify loop over *main*: agents and rebases stubbed out."""
    workflow = TaskWorkflow(
        assignment=TaskAssignment(
            task_id='42',
            task={
                'id': '42', 'title': 'X', 'description': '', 'status': 'pending',
                'metadata': {'files': [TEST_FILE]}, 'dependencies': [],
            },
            modules=['orchestrator'],
        ),
        config=main.config,
        git_ops=main.probe.git_ops,
        scheduler=MagicMock(set_task_status=AsyncMock()),
        briefing=MagicMock(build_debugger_prompt=AsyncMock(return_value='debug')),
        mcp=MagicMock(),
    )
    workflow.worktree = main.task_worktree
    workflow.artifacts = TaskArtifacts(main.task_worktree)
    workflow.artifacts.init('42', 'X', 'desc', base_commit='base-sha')
    workflow.plan = {'task_id': '42', 'steps': []}
    workflow._check_escalations = MagicMock(return_value=[])
    workflow._invoke = AsyncMock(return_value=AgentResult(success=False, output=''))
    workflow._get_head_commit = AsyncMock(return_value='head-sha')
    workflow._inter_iteration_rebase = AsyncMock(return_value=None)
    return workflow


class TestTheTaskPathProbesAtTask:
    @pytest.mark.asyncio
    async def test_a_red_task_verify_probes_main_at_task(self, tmp_path: Path) -> None:
        main = _MainSide(tmp_path, scoped=COMPILE_ERROR)
        workflow = _task_workflow_at_verify(main)

        with (
            patch(
                'orchestrator.workflow.run_scoped_verification',
                new=AsyncMock(return_value=COMPILE_ERROR),
            ),
            patch.object(verify, 'run_scoped_verification', side_effect=main.run_scoped_verification),
            patch.object(verify, 'run_verification', side_effect=main.run_verification),
        ):
            outcome = await workflow._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.BLOCKED, 'main fails alike: an inherited break'
        assert main.all_roles() == ['task']


class TestSignatureVerdictsAnswerOnlyTheirOwnRole:
    """A role sets the signature probe's breadth, so its cached verdict serves no other role."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('first', 'then'), [('task', 'merge'), ('merge', 'task')])
    async def test_a_verdict_cached_at_one_role_does_not_answer_the_other(
        self, tmp_path: Path, first: Role, then: Role,
    ) -> None:
        main = _MainSide(tmp_path, scoped=PASSED)
        assert await main.classify(COMPILE_ERROR, role=first) == (False, '')

        main.scoped = COMPILE_ERROR
        verdict = await main.classify(COMPILE_ERROR, role=then)

        assert verdict == (True, MAIN_SHA)
        assert main.scoped_roles == [first, then]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('role', ROLES)
    async def test_a_verdict_still_answers_its_own_role(self, tmp_path: Path, role: Role) -> None:
        main = _MainSide(tmp_path, scoped=PASSED)
        assert await main.classify(COMPILE_ERROR, role=role) == (False, '')

        main.scoped = COMPILE_ERROR
        verdict = await main.classify(COMPILE_ERROR, role=role)

        assert verdict == (False, ''), 'the cached verdict answers a repeat at the same role'
        assert main.scoped_roles == [role]


class TestBaselineDiffIsMergeOnly:
    @pytest.mark.asyncio
    async def test_a_task_caller_never_launches_a_merge_role_baseline_probe(
        self, tmp_path: Path,
    ) -> None:
        main = _MainSide(tmp_path, scoped=PASSED)

        verdict = await main.classify(JUNIT_TEST_FAILURE, role='task')

        assert verdict == (False, '')
        assert 'merge' not in main.all_roles()
        assert main.scoped_roles == ['task']

    @pytest.mark.asyncio
    async def test_a_merge_caller_still_probes_main_baseline_at_merge(self, tmp_path: Path) -> None:
        baseline_probe = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='main side', failing_test_ids=[JUNIT_A],
        )
        failing = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', category='test_failure',
            failing_test_ids=[JUNIT_A],
        )
        main = _MainSide(tmp_path, scoped=baseline_probe)

        verdict = await main.classify(failing, role='merge')

        assert verdict == (True, MAIN_SHA)
        assert main.scoped_roles == ['merge']


class TestConfirmRerunsRunAtTheCallersRole:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('role', ROLES)
    async def test_the_signature_match_confirm_rerun_carries_the_callers_role(
        self, tmp_path: Path, role: Role,
    ) -> None:
        main = _MainSide(tmp_path, scoped=TEST_FAILURE, rerun=PASSED)

        verdict = await main.classify(TEST_FAILURE, role=role)

        assert verdict == (False, ''), 'the isolated re-run passed: a load flake, not a red main'
        assert main.scoped_roles == [role]
        assert main.rerun_roles == [role]

    @pytest.mark.asyncio
    async def test_the_mu_fork_confirm_rerun_carries_merge(self, tmp_path: Path) -> None:
        verify.seed_main_baseline(MAIN_SHA, frozenset({JUNIT_A}))
        main = _MainSide(tmp_path, scoped=PASSED, rerun=PASSED)

        verdict = await main.classify(JUNIT_TEST_FAILURE, role='merge')

        assert verdict == (False, ''), 'the isolated re-run passed: a load flake, not a red main'
        assert main.scoped_roles == []
        assert main.rerun_roles == ['merge']
