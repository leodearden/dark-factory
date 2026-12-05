"""Sidecar v2 wiring + preserve-on-cancellation coverage for TaskWorkflow._invoke
(task 2771, plans/warm-lane-session-resume-prd.md α).

Reuses the _invoke-probe pattern (build TaskWorkflow + patch
invoke_with_cap_retry) from test_transcript_archive_producer_hook.py, but
attaches a REAL TaskArtifacts (rooted at the worktree's .task dir) instead of
None so the sidecar read/write/clear actually hit disk. These probes drive
_invoke directly (skipping run()'s setup), so workflow._config_dir is set
MANUALLY.

Fixtures are kept module-local (no conftest.py) per the established convention
(see test_config_verify_admission_reload.py's rationale).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from _git_fixtures import LIB_FUNCTION_SEED, seed_repo
from _orch_helpers import wait_responsive
from _workflow_helpers import (
    FakeBriefing,
    FakeMcp,
    FakeScheduler,
    fixed_prompt,
    open_usage_gate,
    parking_usage_gate,
    start_session,
)
from shared.config_dir import TaskConfigDir
from shared.testing_resume_rejection import measured_resume_rejection
from shared.transcript_archive import durable_archive_path

from orchestrator.agents.invoke import AgentResult
from orchestrator.agents.roles import SIMPLE_TASK
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.scheduler import TaskAssignment
from orchestrator.workflow import TaskWorkflow

pytestmark = pytest.mark.medium


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    return seed_repo(tmp_path / 'repo', LIB_FUNCTION_SEED)


@pytest.fixture
def git_ops(git_repo: Path) -> GitOps:
    return GitOps(
        GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
        git_repo,
    )


@pytest.fixture
def task_assignment() -> TaskAssignment:
    return TaskAssignment(
        task_id='42',
        task={
            'id': '42',
            'title': 'X',
            'description': 'Y',
            'status': 'pending',
            'metadata': {'files': ['lib']},
            'dependencies': [],
        },
        modules=['lib'],
    )


def _config(git_repo: Path, **overrides) -> OrchestratorConfig:
    kwargs: dict[str, Any] = dict(
        project_root=git_repo,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
        # Keep these probes hermetic: the sidecar is the unit under test, not
        # the transcript producer hook (its own finally arm is covered by
        # test_transcript_archive_producer_hook.py). The one row about WHICH
        # session gets archived turns it back on.
        transcript_archive={'enabled': False},
    )
    kwargs.update(overrides)
    return OrchestratorConfig(**kwargs)


async def _make_workflow(config, git_ops, task_assignment, resume_session_id=None):
    """Build a probe TaskWorkflow with a REAL on-disk TaskArtifacts attached.

    Unlike test_transcript_archive_producer_hook.py (which sets artifacts=None),
    the sidecar read/write/clear here must hit disk, so we init a real
    TaskArtifacts rooted at the worktree's .task dir.
    """
    wt_info = await git_ops.create_worktree(task_assignment.task_id)
    cwd = wt_info.path
    workflow = TaskWorkflow(
        assignment=task_assignment,
        config=config,
        git_ops=git_ops,
        scheduler=FakeScheduler(),  # type: ignore[arg-type]
        briefing=FakeBriefing(),  # type: ignore[arg-type]
        mcp=FakeMcp(),  # type: ignore[arg-type]
        resume_session_id=resume_session_id,
    )
    artifacts = TaskArtifacts(cwd)
    artifacts.init(task_assignment.task_id, 'X', 'Y')
    workflow.artifacts = artifacts
    # Direct _invoke skips run() setup where _config_dir is created.
    workflow._config_dir = TaskConfigDir(task_assignment.task_id, base_dir=cwd / '.task')
    return workflow, cwd


async def _invoke(workflow: TaskWorkflow, cwd: Path) -> AgentResult:
    """The one place this file drives the private ``TaskWorkflow._invoke``."""
    return await workflow._invoke(SIMPLE_TASK, fixed_prompt('p'), cwd)


def _last_invoked_session(workflow: TaskWorkflow) -> str | None:
    """The session _capture_zero_output_evidence and the progress-resume re-arm name after _invoke returns."""
    return workflow._last_invoke_session_id


def _write_transcript(config_dir: Path, session_id: str) -> None:
    """Lay *session_id*'s transcript where the CLI writes it under *config_dir*."""
    transcript = config_dir / 'projects' / '-enc-cwd' / f'{session_id}.jsonl'
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text('{"type": "user"}\n')


def _seed_transcript(workflow: TaskWorkflow, session_id: str) -> None:
    """Lay *session_id*'s transcript where _invoke's resume corroboration looks."""
    config_dir = workflow._config_dir
    assert config_dir is not None
    _write_transcript(config_dir.path, session_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("code_default_config")
class TestSidecarV2Wiring:
    """MECHANISM 1 wiring: _invoke writes the v2 sidecar binding (task_id +
    resume_count) through write_agent_session."""

    async def test_invoke_writes_v2_sidecar_binding(self, git_repo, git_ops, task_assignment):
        config = _config(git_repo)
        workflow, cwd = await _make_workflow(config, git_ops, task_assignment)

        seen: dict[str, Any] = {}

        def _side_effect(**kwargs):
            # Mid-invocation: the attempt has started, so the sidecar is on
            # disk now. Capture what _invoke bound.
            start_session(kwargs)
            assert workflow.artifacts is not None
            session = workflow.artifacts.read_agent_session()
            assert session is not None
            seen['task_id'] = session.task_id
            seen['schema_version'] = session.schema_version
            seen['resume_count'] = session.resume_count
            return AgentResult(success=True, output='')

        with patch(
            'orchestrator.workflow.invoke_with_cap_retry',
            new_callable=AsyncMock,
            side_effect=_side_effect,
        ):
            await _invoke(workflow, cwd)

        assert seen['task_id'] == str(workflow.task_id)
        assert seen['schema_version'] == 2
        assert seen['resume_count'] == 0

    async def test_invoke_increments_resume_count_on_adopted_resume(
        self, git_repo, git_ops, task_assignment
    ):
        config = _config(git_repo)
        resume = {
            'session_id': 'prior-sess-xyz',
            'role': SIMPLE_TASK.name,
            'resume_count': 2,
        }
        workflow, cwd = await _make_workflow(
            config, git_ops, task_assignment, resume_session_id=resume
        )
        # Make this row's previously-IMPLICIT premise explicit (task 3578): the
        # arm site now corroborates the recovered session against the config dir
        # it is about to export as CLAUDE_CONFIG_DIR, so an adopted resume only
        # happens when the transcript is genuinely reachable there.  Without the
        # seed, _invoke correctly vetoes and this row would be asserting the
        # resume-count bump on a path that no longer resumes.
        _seed_transcript(workflow, 'prior-sess-xyz')

        seen: dict[str, Any] = {}

        def _side_effect(**kwargs):
            assert workflow.artifacts is not None
            session = workflow.artifacts.read_agent_session()
            assert session is not None
            seen['resume_count'] = session.resume_count
            seen['session_id'] = session.session_id
            return AgentResult(success=True, output='')

        with patch(
            'orchestrator.workflow.invoke_with_cap_retry',
            new_callable=AsyncMock,
            side_effect=_side_effect,
        ):
            await _invoke(workflow, cwd)

        # base count 2 + 1 for this adopted resume = 3
        assert seen['resume_count'] == 3
        # resumed against the prior session id, not a fresh uuid4
        assert seen['session_id'] == 'prior-sess-xyz'


def _preserve_records(caplog) -> list[logging.LogRecord]:
    """LogRecords carrying the structured agent_session_preserved fact.

    The fact lives entirely in ``extra`` (INV-2 — no log-scrape), so it is
    identified by the ``event`` attribute, not by matching prose.
    """
    return [
        r for r in caplog.records
        if getattr(r, 'event', None) == 'agent_session_preserved'
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("code_default_config")
class TestPreserveOnCancellation:
    """MECHANISM 2 (I1): _invoke clears the sidecar on completion but PRESERVES
    it on CancelledError (cancellation is not completion), emitting a structured
    agent_session_preserved fact at the preserve point."""

    async def test_completion_clears_sidecar(self, caplog, git_repo, git_ops, task_assignment):
        caplog.set_level(logging.INFO)
        config = _config(git_repo)
        workflow, cwd = await _make_workflow(config, git_ops, task_assignment)

        with patch(
            'orchestrator.workflow.invoke_with_cap_retry',
            new_callable=AsyncMock,
            return_value=AgentResult(success=True, output=''),
        ):
            await _invoke(workflow, cwd)

        # Completion → sidecar cleared, and NO preserve fact was emitted.
        assert workflow.artifacts is not None
        assert workflow.artifacts.read_agent_session() is None
        assert _preserve_records(caplog) == []

    async def test_cancellation_preserves_sidecar_and_emits_fact(
        self, caplog, git_repo, git_ops, task_assignment
    ):
        caplog.set_level(logging.INFO)
        config = _config(git_repo)
        workflow, cwd = await _make_workflow(config, git_ops, task_assignment)
        started: list[str] = []

        def _start_then_cancel(**kwargs):
            started.append(start_session(kwargs))
            raise asyncio.CancelledError

        with patch(
            'orchestrator.workflow.invoke_with_cap_retry',
            new_callable=AsyncMock,
            side_effect=_start_then_cancel,
        ), pytest.raises(asyncio.CancelledError):
            await _invoke(workflow, cwd)

        # CancelledError from the invoke → the sidecar SURVIVES (still in-flight),
        # carrying the durable v2 binding.
        assert workflow.artifacts is not None
        session = workflow.artifacts.read_agent_session()
        assert session is not None
        assert session.session_id == started[0]
        assert session.task_id == str(workflow.task_id)
        assert session.schema_version == 2

        # Exactly one structured preserve fact, with its fields at the decision
        # point (task_id / session_id / role in extra).
        records = _preserve_records(caplog)
        assert len(records) == 1
        rec = records[0]
        # Fields live in ``extra`` (INV-2), so LogRecord doesn't statically
        # declare them — read via getattr with a default, matching
        # ``_preserve_records`` above (the default also keeps ruff B009 happy).
        assert getattr(rec, 'task_id', None) == str(workflow.task_id)
        assert getattr(rec, 'session_id', None) == started[0]
        assert getattr(rec, 'role', None) == SIMPLE_TASK.name

    async def test_non_cancelled_exception_clears_sidecar(
        self, caplog, git_repo, git_ops, task_assignment
    ):
        """The THIRD documented branch (design decision 3): a hard, non-
        CancelledError failure is an abnormal terminal end — NOT a resumable
        in-flight suspension — so it must fall through the finally and CLEAR the
        sidecar, emitting no preserve fact. Only CancelledError preserves; this
        guards against a regression that broadened the except to preserve (and
        emit the fact) on any exception."""
        caplog.set_level(logging.INFO)
        config = _config(git_repo)
        workflow, cwd = await _make_workflow(config, git_ops, task_assignment)

        with patch(
            'orchestrator.workflow.invoke_with_cap_retry',
            new_callable=AsyncMock,
            side_effect=RuntimeError('boom'),
        ), pytest.raises(RuntimeError, match='boom'):
            await _invoke(workflow, cwd)

        # Non-CancelledError → sidecar cleared (session_preserved stayed False),
        # and NO preserve fact was emitted.
        assert workflow.artifacts is not None
        assert workflow.artifacts.read_agent_session() is None
        assert _preserve_records(caplog) == []


def _cancelled_before_start_records(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if getattr(r, 'event', None) == 'agent_cancelled_before_start'
    ]


async def _cancel_while_parked(workflow: TaskWorkflow, cwd: Path, parked: asyncio.Event) -> None:
    invocation = asyncio.create_task(_invoke(workflow, cwd))
    await wait_responsive(parked.wait(), label='fresh invoke parks in the usage gate')
    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation


_PRIOR = {'session_id': 'prior-sid', 'role': SIMPLE_TASK.name, 'resume_count': 1}


@pytest.mark.asyncio
@pytest.mark.usefixtures("code_default_config")
class TestSidecarFollowsTheStartedSession:
    """Task 4802: the sidecar of a FRESH invocation appears only once
    invoke_with_cap_retry dispatches an attempt, and always names the session
    that attempt runs. These drive the REAL invoke_with_cap_retry; only the
    agent spawn (invoke_agent) and the usage gate are doubles."""

    async def test_a_fresh_invocation_parked_in_the_gate_leaves_no_sidecar(
        self, caplog, git_repo, git_ops, task_assignment,
    ):
        caplog.set_level(logging.INFO)
        workflow, cwd = await _make_workflow(_config(git_repo), git_ops, task_assignment)
        workflow.usage_gate, parked = parking_usage_gate()

        with patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock) as spawn:
            await _cancel_while_parked(workflow, cwd, parked)

        assert workflow.artifacts is not None
        assert workflow.artifacts.read_agent_session() is None
        spawn.assert_not_awaited()
        assert _preserve_records(caplog) == []
        records = _cancelled_before_start_records(caplog)
        assert len(records) == 1
        assert getattr(records[0], 'task_id', None) == str(workflow.task_id)
        assert getattr(records[0], 'role', None) == SIMPLE_TASK.name

    async def test_a_fresh_invocation_clears_a_stale_sidecar(
        self, git_repo, git_ops, task_assignment,
    ):
        workflow, cwd = await _make_workflow(_config(git_repo), git_ops, task_assignment)
        assert workflow.artifacts is not None
        workflow.artifacts.write_agent_session(
            'stale-sid', SIMPLE_TASK.name, '2026-01-01T00:00:00+00:00',
            task_id=str(workflow.task_id),
        )
        workflow.usage_gate, parked = parking_usage_gate()

        with patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock):
            await _cancel_while_parked(workflow, cwd, parked)

        assert workflow.artifacts.read_agent_session() is None

    async def test_a_resume_parked_in_the_gate_stays_resumable(
        self, caplog, git_repo, git_ops, task_assignment,
    ):
        caplog.set_level(logging.INFO)
        workflow, cwd = await _make_workflow(
            _config(git_repo), git_ops, task_assignment, resume_session_id=dict(_PRIOR),
        )
        _seed_transcript(workflow, 'prior-sid')
        workflow.usage_gate, parked = parking_usage_gate()

        with patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock):
            await _cancel_while_parked(workflow, cwd, parked)

        assert workflow.artifacts is not None
        session = workflow.artifacts.read_agent_session()
        assert session is not None
        assert (session.session_id, session.resume_count) == ('prior-sid', 2)
        assert [getattr(r, 'session_id', None) for r in _preserve_records(caplog)] == [
            'prior-sid',
        ]

    async def test_a_started_session_cancelled_mid_flight_is_preserved(
        self, caplog, git_repo, git_ops, task_assignment,
    ):
        caplog.set_level(logging.INFO)
        workflow, cwd = await _make_workflow(_config(git_repo), git_ops, task_assignment)
        workflow.usage_gate = open_usage_gate()
        artifacts = workflow.artifacts
        assert artifacts is not None
        seen: dict[str, Any] = {}

        async def _spawn_then_sigterm(**kwargs):
            seen['session_id'] = kwargs['session_id']
            seen['midflight'] = artifacts.read_agent_session()
            raise asyncio.CancelledError

        with (
            patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock,
                  side_effect=_spawn_then_sigterm),
            pytest.raises(asyncio.CancelledError),
        ):
            await _invoke(workflow, cwd)

        assert seen['midflight'] is not None
        assert seen['midflight'].session_id == seen['session_id']
        preserved = artifacts.read_agent_session()
        assert preserved is not None
        assert preserved.session_id == seen['session_id']
        assert [getattr(r, 'session_id', None) for r in _preserve_records(caplog)] == [
            seen['session_id'],
        ]

    async def test_a_fresh_retry_after_a_rejected_resume_is_recorded_and_archived(
        self, git_repo, git_ops, task_assignment,
    ):
        config = _config(git_repo, transcript_archive={'enabled': True})
        workflow, cwd = await _make_workflow(
            config, git_ops, task_assignment, resume_session_id=dict(_PRIOR),
        )
        _seed_transcript(workflow, 'prior-sid')
        workflow.usage_gate = open_usage_gate()
        artifacts = workflow.artifacts
        assert artifacts is not None
        calls: list[dict[str, Any]] = []

        async def _reject_then_succeed(**kwargs):
            calls.append({
                'session_id': kwargs.get('session_id'),
                'resume_session_id': kwargs.get('resume_session_id'),
                'midflight': artifacts.read_agent_session(),
            })
            if len(calls) == 1:
                return measured_resume_rejection('prior-sid')
            _write_transcript(Path(kwargs['config_dir']), kwargs['session_id'])
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock,
                  side_effect=_reject_then_succeed),
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock),
        ):
            await _invoke(workflow, cwd)

        first, retry = calls
        assert first['resume_session_id'] == 'prior-sid'
        assert retry['resume_session_id'] is None
        assert retry['session_id'] != 'prior-sid'
        assert retry['midflight'] is not None
        assert (retry['midflight'].session_id, retry['midflight'].resume_count) == (
            retry['session_id'], 0,
        )
        archive_root = config.project_root / config.transcript_archive.root
        task_id = task_assignment.task_id
        assert durable_archive_path(archive_root, task_id, retry['session_id']) is not None
        assert durable_archive_path(archive_root, task_id, 'prior-sid') is None
        assert _last_invoked_session(workflow) == retry['session_id']
