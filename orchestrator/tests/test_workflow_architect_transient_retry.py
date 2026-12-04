"""The architect failure ladder in ``_plan()``: salvage, provider-5xx requeue,
in-dispatch retry, terminal block.

Each rung is pinned by the dispatch count and the exit it produces:

- a finalized plan on disk is salvaged, whatever the run's failure;
- a provider 5xx re-pends the row onto the scheduler's transient lane with no
  L0 and no steward (plans/server-side-api-error-handling-prd.md task θ,
  contract C2);
- a zero-work failure buys one in-dispatch retry (DEFECT B, below), and so
  does a zero-turn timeout (reify 6644), the same one retry the execute loop's
  zero-output breaker gives that shape;
- everything else, and any second occurrence, blocks.

DEFECT B (task 3143): the architect's transient-glitch retry must not be
gated on ``result.success``.

``_plan``'s anomalous-premature-exit heuristic (turns <= 2, cost < $0.20, no
plan.json) sits BELOW the ``not result.success`` terminal ``_mark_blocked``
return, so a failure carrying that exact signature can never reach it.  The
2026-07-28 ~16:31Z incident payload -- turns=0, cost_usd=0.0, no plan.json --
satisfies every clause of the heuristic and would have been retried had it been
reachable; instead the planning task was terminally blocked on a sub-second
transport glitch that did no work and billed nothing.

Kept in its own module (no ``orchestrator/tests/conftest.py`` edit): editing
that conftest makes verify.py's ``has_conftest`` fall back to the full
owning-package suite at merge-verify time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _orch_helpers import pydantic_spec
from shared.cli_invoke import AgentResult

from orchestrator.artifacts import TaskArtifacts, ZeroOutputEvidencePhase
from orchestrator.config import OrchestratorConfig
from orchestrator.requeue_cause import RequeueCause
from orchestrator.scheduler import BlastRadiusResult, Scheduler, TerminalExitRejection
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome


@dataclass
class _Fixture:
    wf: TaskWorkflow
    artifacts: TaskArtifacts
    mark_blocked: AsyncMock
    handle_no_plan: AsyncMock
    invoke: AsyncMock
    scheduler: MagicMock


def _empty_output_failure() -> AgentResult:
    """The observed payload: zero turns, zero cost, no plan, NOT timed out."""
    return AgentResult(
        success=False,
        output='Agent produced no output',
        subtype='error_empty_output',
        turns=0,
        cost_usd=0.0,
        duration_ms=17_331,
    )


def _cli_input_rejected_failure() -> AgentResult:
    """Same shape, now carrying the distinct pre-turn-rejection subtype."""
    return AgentResult(
        success=False,
        output='Agent produced no output',
        subtype='error_cli_input_rejected',
        turns=0,
        cost_usd=0.0,
        duration_ms=2_100,
        stderr=(
            'Error: Input must be provided either through stdin or as a '
            'prompt argument when using --print\n'
        ),
    )


def _fast_server_error() -> AgentResult:
    """A 529 surfaced after the CLI exhausted its own internal retries."""
    return AgentResult(
        success=False,
        output='API Error: 529 Overloaded',
        subtype='',
        turns=0,
        cost_usd=0.0,
        duration_ms=240_000,
        api_error_status=529,
        timed_out=False,
    )


def _flushed_server_error_kill(*, proc_tree: str = '') -> AgentResult:
    """The 2026-07-29 incident shape: a watchdog kill that flushed a 529."""
    return AgentResult(
        success=False,
        output='',
        subtype='error_empty_output',
        turns=0,
        cost_usd=0.0,
        duration_ms=120_000,
        timed_out=True,
        transcript_turns=0,
        api_error_status=529,
        proc_tree=proc_tree,
    )


def _zero_turn_timeout(
    *, transcript_turns: int | None = 0, proc_tree: str = '',
) -> AgentResult:
    """The reify-6644 shape: the first API call never returned, so the
    pre-turn-1 startup grace killed the run with no status to flush.

    ``transcript_turns=None`` is the same kill with the transcript unread.
    """
    return AgentResult(
        success=False,
        output='',
        subtype='error_empty_output',
        timed_out=True,
        transcript_turns=transcript_turns,
        turns=0,
        cost_usd=0.0,
        duration_ms=120_000,
        api_error_status=None,
        proc_tree=proc_tree,
    )


def _succeeded() -> AgentResult:
    return AgentResult(
        success=True,
        output='wrote plan',
        cost_usd=1.20,
        duration_ms=90_000,
        turns=14,
    )


def _make(
    *,
    worktree: Path,
    project_root: Path,
    invoke_side_effect,
    task_id: str = '3112',
) -> _Fixture:
    """Build a TaskWorkflow ready for ``_plan()``.

    Mirrors test_workflow_architect_l0_promotion.py's fixture; the only
    difference is that ``_invoke`` is scripted per-call so dispatch COUNT is
    the observable.
    """
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {
        'id': task_id, 'title': 'T', 'description': 'd', 'metadata': {},
    }
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.project_root = project_root
    config.max_review_cycles = 2
    config.max_amendment_rounds = 1

    scheduler = MagicMock()
    scheduler.set_task_status = AsyncMock()
    scheduler.update_task = AsyncMock(return_value=True)
    scheduler.get_status = AsyncMock(return_value='in-progress')
    scheduler.handle_blast_radius_expansion = AsyncMock(
        return_value=BlastRadiusResult(applied=True),
    )

    git_ops = MagicMock()
    git_ops.get_main_sha = AsyncMock(return_value='currentmain')

    escalation_queue = MagicMock()
    escalation_queue.get_by_task = MagicMock(return_value=[])

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        escalation_queue=escalation_queue,
    )

    worktree.mkdir(parents=True, exist_ok=True)
    artifacts = TaskArtifacts(worktree)
    artifacts.init(task_id, 'T', 'd', base_commit='oldbase')
    wf.artifacts = artifacts
    wf.worktree = worktree

    invoke = AsyncMock(side_effect=invoke_side_effect)
    wf._invoke = invoke  # type: ignore[method-assign]

    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
    handle_no_plan = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    wf._handle_no_plan_failure = handle_no_plan  # type: ignore[method-assign]

    wf.briefing.build_architect_prompt = AsyncMock(return_value='prompt')
    wf.briefing.build_revalidation_prompt = AsyncMock(return_value='prompt')

    return _Fixture(
        wf=wf,
        artifacts=artifacts,
        mark_blocked=mark_blocked,
        handle_no_plan=handle_no_plan,
        invoke=invoke,
        scheduler=scheduler,
    )


def _write_finalized_plan(
    artifacts: TaskArtifacts, *, steps: int = 2, files: tuple[str, ...] = (),
) -> None:
    artifacts.write_plan({
        '_finalized_at': '2026-08-03T12:00:00Z',
        'analysis': 'a',
        'steps': [
            {'id': f'step-{i}', 'description': 'do it', 'type': 'impl',
             'status': 'pending', 'commit': None}
            for i in range(1, steps + 1)
        ],
        'files': list(files),
        'prerequisites': [],
        'design_decisions': [],
        'reuse': [],
    })


@pytest.mark.asyncio
class TestTransientFailureIsRetriedOnce:
    """THE RED CORE: a zero-work FAILURE with the transient-glitch signature
    must buy the same one retry the success path already gets.

    Nothing was billed and no turns ran, so the retry is free of
    double-billing -- and it is the only thing standing between a sub-second
    timing glitch and a terminally-blocked planning task.
    """

    async def _drive(self, tmp_path: Path, first: AgentResult) -> _Fixture:
        calls = {'n': 0}

        async def _scripted(*_args, **_kwargs) -> AgentResult:
            calls['n'] += 1
            if calls['n'] == 1:
                return first
            # The retry succeeds and leaves a finalized plan on disk, exactly
            # as a healthy architect run does.
            _write_finalized_plan(f.artifacts)
            return _succeeded()

        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=_scripted,
        )
        await f.wf._plan()
        return f

    async def test_empty_output_failure_is_retried_once(self, tmp_path: Path):
        f = await self._drive(tmp_path, _empty_output_failure())

        assert f.invoke.await_count == 2, (
            f'expected the transient failure to buy exactly one retry, got '
            f'{f.invoke.await_count} dispatch(es) -- today the heuristic sits '
            f'BELOW the terminal _mark_blocked return and is unreachable'
        )
        f.mark_blocked.assert_not_called()

    async def test_cli_input_rejected_failure_is_retried_once(self, tmp_path: Path):
        f = await self._drive(tmp_path, _cli_input_rejected_failure())

        assert f.invoke.await_count == 2
        f.mark_blocked.assert_not_called()


def _write_partial_plan(artifacts: TaskArtifacts) -> None:
    """Steps from an earlier session that was cut off before finalizing."""
    artifacts.write_plan({
        'analysis': 'a',
        'steps': [
            {'id': 'step-1', 'description': 'do it', 'type': 'impl',
             'status': 'pending', 'commit': None},
        ],
        'files': [],
        'prerequisites': [],
        'design_decisions': [],
        'reuse': [],
    })


@pytest.mark.asyncio
class TestZeroTurnTimeoutIsRetriedOnce:
    """A timeout that never reached a model turn buys the one retry the
    execute loop's zero-output breaker gives the same shape (reify 6644)."""

    async def _drive(
        self,
        tmp_path: Path,
        *,
        partial_plan_on_disk: bool,
        first: AgentResult | None = None,
    ) -> _Fixture:
        calls = {'n': 0}

        async def _scripted(*_args, **_kwargs) -> AgentResult:
            calls['n'] += 1
            if calls['n'] == 1:
                return first or _zero_turn_timeout()
            _write_finalized_plan(f.artifacts)
            return _succeeded()

        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=_scripted,
        )
        if partial_plan_on_disk:
            _write_partial_plan(f.artifacts)
        await f.wf._plan()
        return f

    async def test_zero_turn_timeout_is_retried(self, tmp_path: Path):
        f = await self._drive(tmp_path, partial_plan_on_disk=False)

        assert f.invoke.await_count == 2
        f.mark_blocked.assert_not_called()

    async def test_earlier_sessions_partial_plan_does_not_veto_the_retry(self, tmp_path: Path):
        f = await self._drive(tmp_path, partial_plan_on_disk=True)

        assert f.invoke.await_count == 2
        f.mark_blocked.assert_not_called()

    @pytest.mark.parametrize(
        ('partial_plan_on_disk', 'dispatches'),
        [
            pytest.param(False, 2, id='nothing_on_disk_retries'),
            pytest.param(True, 1, id='plan_on_disk_may_be_this_runs'),
        ],
    )
    async def test_unread_transcript_keeps_the_plan_on_disk_veto(
        self, tmp_path: Path, partial_plan_on_disk: bool, dispatches: int,
    ):
        """With no transcript count, nothing proves this run wrote nothing:
        ``is_zero_output_timeout`` falls back to JSON counters a timed-out run
        never fills, so a plan on disk may be this run's partial work."""
        f = await self._drive(
            tmp_path,
            partial_plan_on_disk=partial_plan_on_disk,
            first=_zero_turn_timeout(transcript_turns=None),
        )

        assert f.invoke.await_count == dispatches
        assert f.mark_blocked.await_count == 2 - dispatches

    async def test_second_zero_turn_timeout_blocks(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_zero_turn_timeout(), _zero_turn_timeout()],
        )

        await f.wf._plan()

        assert f.invoke.await_count == 2
        f.mark_blocked.assert_awaited_once()
        assert f.mark_blocked.await_args.args[0].startswith('Planning failed: ')


@pytest.mark.asyncio
class TestTransientRetryIsBounded:
    """BOUNDEDNESS: exactly one extra dispatch, never a loop.  A second
    consecutive zero-work failure is not a glitch and must go terminal."""

    async def test_two_consecutive_failures_block_after_two_dispatches(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_empty_output_failure(), _empty_output_failure()],
        )

        await f.wf._plan()

        assert f.invoke.await_count == 2, (
            f'no third Opus dispatch may be bought, got {f.invoke.await_count}'
        )
        f.mark_blocked.assert_awaited_once()
        assert f.mark_blocked.await_args.args[0].startswith('Planning failed: ')


@pytest.mark.asyncio
class TestNonTransientKindsStayTerminal:
    """NARROWNESS: a failure that either burned the full wall clock, did real
    observable work, or is deterministic buys NO second Opus dispatch."""

    @pytest.mark.parametrize(
        'result',
        [
            pytest.param(
                AgentResult(
                    success=False, output='', subtype='error_max_turns',
                    turns=50, cost_usd=4.80, output_tokens=900,
                ),
                id='max_turns',
            ),
            pytest.param(
                AgentResult(
                    success=False, output='model not found', subtype='',
                    turns=0, cost_usd=0.0, api_error_status=404,
                ),
                id='model_not_found',
            ),
            pytest.param(
                AgentResult(
                    success=False, output='', subtype='error_empty_output',
                    turns=0, cost_usd=0.0, duration_ms=600_000, timed_out=True,
                    transcript_turns=12,
                ),
                id='productive_timeout',
            ),
            pytest.param(
                # An architect SIGKILLed from OUTSIDE (OOM killer, not our
                # watchdog -- so timed_out stays False) after 43 productive
                # turns.  The CLI's JSON is never parsed on this arm, so turns
                # and cost_usd are 0 BY CONSTRUCTION and the numeric clauses of
                # _is_transient_architect_glitch are vacuous: without the
                # transcript-authoritative clause this classifies EMPTY_OUTPUT,
                # passes the predicate, and buys a full second Opus architect
                # dispatch that DOES double-bill.
                AgentResult(
                    success=False, output='', subtype='error_empty_output',
                    turns=0, cost_usd=0.0, duration_ms=900_000,
                    timed_out=False, transcript_turns=43,
                ),
                id='externally_killed_after_productive_turns',
            ),
            pytest.param(
                # Same shape on the rejection arm: a stamped subtype cannot
                # override observed transcript progress.
                AgentResult(
                    success=False, output='',
                    subtype='error_cli_input_rejected',
                    turns=0, cost_usd=0.0, duration_ms=900_000,
                    timed_out=False, transcript_turns=7,
                ),
                id='rejection_subtype_with_transcript_progress',
            ),
        ],
    )
    async def test_kind_goes_straight_to_mark_blocked(self, tmp_path: Path, result):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[result, _succeeded()],
        )

        await f.wf._plan()

        assert f.invoke.await_count == 1, (
            f'a non-transient failure must not buy a second expensive '
            f'dispatch, got {f.invoke.await_count}'
        )
        f.mark_blocked.assert_awaited_once()


@pytest.mark.asyncio
class TestSalvagePrecedenceUnchanged:
    """The salvage path still outranks the retry: a failed run that
    nevertheless left a finalized plan on disk is salvaged, not re-dispatched
    and not blocked."""

    async def test_finalized_plan_on_disk_is_salvaged_without_retry(self, tmp_path: Path):
        worktree = tmp_path / 'wt'
        f = _make(
            worktree=worktree,
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_empty_output_failure(), _succeeded()],
        )
        _write_finalized_plan(f.artifacts, steps=3)

        await f.wf._plan()

        assert f.invoke.await_count == 1, 'a salvageable run must not be retried'
        f.mark_blocked.assert_not_called()
        assert len(f.wf.plan.get('steps', [])) == 3


@pytest.mark.asyncio
class TestSuccessPathHeuristicUnchanged:
    """REGRESSION PIN for the pre-existing success=True heuristic, which no
    existing test covers -- extracting it into a shared predicate must not
    change it."""

    async def test_anomalous_success_still_retries_exactly_once(self, tmp_path: Path):
        anomalous = AgentResult(
            success=True, output='', turns=1, cost_usd=0.05, duration_ms=800,
        )
        calls = {'n': 0}

        async def _scripted(*_args, **_kwargs) -> AgentResult:
            calls['n'] += 1
            if calls['n'] == 1:
                return anomalous
            _write_finalized_plan(f.artifacts)
            return _succeeded()

        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=_scripted,
        )

        await f.wf._plan()

        assert f.invoke.await_count == 2
        f.mark_blocked.assert_not_called()


_SERVER_ERROR_SHAPES = [
    pytest.param(_fast_server_error(), id='fast_529'),
    pytest.param(_flushed_server_error_kill(), id='flushed_529_kill'),
]


@pytest.mark.asyncio
class TestServerErrorRequeuesWithoutSteward:
    """A provider 5xx re-pends the row onto the transient lane on the first
    occurrence: no in-dispatch retry, no ``_mark_blocked``, no L0 and so no
    steward dispatched into the same degraded API."""

    @pytest.mark.parametrize('result', _SERVER_ERROR_SHAPES)
    async def test_exits_requeued_without_blocking(self, tmp_path: Path, result: AgentResult):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[result, _succeeded()],
        )

        outcome = await f.wf._plan()

        assert outcome is WorkflowOutcome.REQUEUED
        assert f.invoke.await_count == 1
        f.mark_blocked.assert_not_called()
        f.scheduler.set_task_status.assert_awaited_once_with(f.wf.task_id, 'pending')

    @pytest.mark.parametrize('result', _SERVER_ERROR_SHAPES)
    async def test_report_feeds_the_transient_lane(self, tmp_path: Path, result: AgentResult):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[result, _succeeded()],
        )

        await f.wf._plan()

        report = f.wf._terminal_report
        assert report is not None
        assert report.outcome is WorkflowOutcome.REQUEUED
        assert report.api_error_status == 529
        assert report.requeue_cause is RequeueCause.PROVIDER_SERVER_ERROR
        assert report.reason.startswith('Planning failed: agent API error: HTTP 529')
        assert report.phase == f.wf.machine.state

        scheduler = Scheduler(OrchestratorConfig(project_root=tmp_path, max_per_module=1))
        genuine = scheduler.record_requeue(
            f.wf.task_id,
            phase='plan',
            reason=report.reason,
            detail=report.detail,
            run_id='r',
            cost_usd=0.0,
            api_error_status=report.api_error_status,
            requeue_cause=report.requeue_cause,
        )
        assert genuine == 0
        assert scheduler.transient_requeue_count(f.wf.task_id) == 1

    async def test_client_error_still_blocks(self, tmp_path: Path):
        rate_limited = AgentResult(
            success=False, output='API Error: 429', subtype='',
            turns=0, cost_usd=0.0, api_error_status=429, timed_out=False,
        )
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[rate_limited, _succeeded()],
        )

        await f.wf._plan()

        assert f.invoke.await_count == 1
        f.mark_blocked.assert_awaited_once()
        assert f.mark_blocked.await_args.args[0].startswith('Planning failed: ')

    async def test_finalized_plan_on_disk_outranks_the_requeue(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_fast_server_error(), _succeeded()],
        )
        _write_finalized_plan(f.artifacts, steps=3, files=('mod_a/x.py',))

        outcome = await f.wf._plan()

        assert outcome is WorkflowOutcome.PLANNED
        assert f.invoke.await_count == 1
        f.mark_blocked.assert_not_called()
        f.handle_no_plan.assert_not_awaited()
        assert (f.wf.task_id, 'pending') not in [
            call.args for call in f.scheduler.set_task_status.await_args_list
        ]
        assert len(f.wf.plan.get('steps', [])) == 3

    async def test_done_row_drops_the_requeue(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_fast_server_error(), _succeeded()],
        )
        f.scheduler.set_task_status.side_effect = TerminalExitRejection(
            task_id=f.wf.task_id,
            old_status='done',
            target_status='pending',
            raw='terminal-exit gate',
        )

        outcome = await f.wf._plan()

        assert outcome is WorkflowOutcome.DONE
        f.mark_blocked.assert_not_called()


_WEDGED_PROC_TREE = 'PID PPID S WCHAN COMM CMDLINE\n9 1 S ep_poll claude claude --print'


@pytest.mark.asyncio
class TestPlanningWedgeLeavesEvidence:
    """A zero-output timeout in planning leaves the same forensic evidence the
    execute loop does, under its own ``plan<n>`` name, before any retry,
    requeue or block decision."""

    @staticmethod
    def _evidence(f: _Fixture, attempt: int) -> dict:
        path = f.artifacts.zero_output_evidence_path(attempt, phase=ZeroOutputEvidencePhase.PLAN)
        return json.loads(path.read_text())

    async def test_each_wedged_attempt_leaves_evidence_and_the_block_names_the_wchan(
        self, tmp_path: Path,
    ):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[
                _zero_turn_timeout(proc_tree=_WEDGED_PROC_TREE),
                _zero_turn_timeout(proc_tree=_WEDGED_PROC_TREE),
            ],
        )

        await f.wf._plan()

        for attempt in (1, 2):
            evidence = self._evidence(f, attempt)
            assert evidence['proc_tree'] == _WEDGED_PROC_TREE
            assert evidence['transcript_turns'] == 0
            assert evidence['phase'] == 'plan'
            assert evidence['iteration'] == attempt
        f.mark_blocked.assert_awaited_once()
        assert 'ep_poll' in f.mark_blocked.await_args.kwargs['detail']

    async def test_planning_writes_plan_named_evidence_never_execute_named(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[_zero_turn_timeout(), _zero_turn_timeout()],
        )

        await f.wf._plan()

        assert f.artifacts.zero_output_evidence_path(1, phase=ZeroOutputEvidencePhase.PLAN).exists()
        assert not glob(str(f.artifacts.task_root / 'zero_output_evidence-iter*.json'))

    async def test_flushed_server_error_kill_requeues_and_leaves_evidence(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=[
                _flushed_server_error_kill(proc_tree=_WEDGED_PROC_TREE),
                _succeeded(),
            ],
        )

        outcome = await f.wf._plan()

        assert outcome is WorkflowOutcome.REQUEUED
        assert self._evidence(f, 1)['proc_tree'] == _WEDGED_PROC_TREE

    async def test_non_timeout_failure_writes_no_evidence(self, tmp_path: Path):
        calls = {'n': 0}

        async def _scripted(*_args, **_kwargs) -> AgentResult:
            calls['n'] += 1
            if calls['n'] == 1:
                return _empty_output_failure()
            _write_finalized_plan(f.artifacts)
            return _succeeded()

        f = _make(
            worktree=tmp_path / 'wt',
            project_root=tmp_path / 'proj',
            invoke_side_effect=_scripted,
        )

        await f.wf._plan()

        assert not glob(f.artifacts.zero_output_evidence_glob())
