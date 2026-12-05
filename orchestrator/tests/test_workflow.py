"""Workflow tests for the architect plan-tightening retry.

The plan-files-not-touched gate (``merge_queue._check_plan_files_touched_in_branch``)
refuses to merge when the architect's plan declares files the branch never
touched.  Before this fix, the caller short-circuited straight to L1 with
``escalate_to_human=True`` — busywork when the architect honestly
over-declared files that turned out not to be needed.

These tests pin the bounded one-shot retry: the architect gets a single
chance to ``update_plan_metadata(files=[narrowed list])``.  Lenient
semantics — only forbid NEW files and candidates with no lock-bearing file;
the gate's re-check is the source of truth for pass/fail.  An accepted
narrowing reconciles locks and metadata.files; a declined one leaves plan,
plan.json and scope exactly as it found them (task 3580).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _open_l1_fixtures import submit_l1
from _orch_helpers import (
    MERGE_GATE_BARRIER_TIMEOUT,
    MOCK_WORKFLOW_PROJECT_ROOT,
    pydantic_spec,
    wait_responsive,
)
from _recording_event_store import _RecordingEventStore
from _workflow_helpers import FakeMetadataBackend, wire_metadata_backend
from escalation.queue import EscalationQueue
from shared.task_statuses import TaskStatus

from orchestrator.agents.invoke import AgentResult
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import WorktreeConflictError
from orchestrator.merge_lane.gates import PlanFilesTouchedResult
from orchestrator.merge_lane.worker import MergeOutcome, MergeRequest
from orchestrator.module_charter import derive_modules, sanitize_files_for_persist
from orchestrator.rebase_drops import DroppedCommit
from orchestrator.verify import VerifyResult
from orchestrator.workflow import (
    StewardInterrupted,
    StewardOutcome,
    StewardReescalatedL1,
    StewardResolved,
    StewardTerminalDecision,
    TaskWorkflow,
    WorkflowCancelled,
    WorkflowOutcome,
    WorkflowState,
    _meta_root_for_worktree,
)
from orchestrator.workflow_types import PublishedStewardOutcome

pytestmark = pytest.mark.medium


def _make_workflow(*, tmp_path: Path, task_id: str = '2656') -> TaskWorkflow:
    """Minimal TaskWorkflow harness — mirrors test_workflow_worktree_missing."""
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {'id': task_id, 'title': 'T', 'description': 'd'}
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.max_review_cycles = 2
    config.max_amendment_rounds = 1
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.project_root = tmp_path / 'proj'
    # Immunise run()-path tests against _maybe_form_train MagicMock guard landmine
    # (introduced by task 1705): mirror real OrchestratorConfig defaults so Guard 1
    # (`not merge_train_former_enabled`) short-circuits before Guard 3
    # (`merge_train_max_members < 2`) can raise `TypeError: MagicMock < int`.
    config.merge_train_former_enabled = False
    config.merge_train_max_members = 3
    # task ν: _submit_to_merge_queue now parses the branch into a typed
    # QueuedBranch (QueuedBranch.parse → canonical_queued_branch_name), which
    # requires a REAL str prefix — a MagicMock branch_prefix raises in
    # str.startswith. The old MergeRequest(branch=<str>) never read the prefix.
    config.git.branch_prefix = 'task/'

    scheduler = MagicMock()
    git_ops = MagicMock()
    git_ops.own_delta_cut = AsyncMock(return_value=None)

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
    )
    worktree = tmp_path / 'wt'
    worktree.mkdir(parents=True, exist_ok=True)
    (worktree / '.task').mkdir(exist_ok=True)
    wf.artifacts = TaskArtifacts(worktree)
    wf.worktree = worktree
    wf.merge_queue = MagicMock()
    wf.plan = {'files': ['a.py', 'b.py', 'c.py']}
    wf._base_commit = 'base_sha'
    wf._module_configs = []
    # task-1923: _submit_to_merge_queue awaits git_ops.rebind_branch_to_head
    # (returns bool, result discarded) — stub it so the plain MagicMock git_ops
    # is awaitable.
    wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)
    # task 2505: _run_merge_phase now awaits scheduler.get_task for the
    # plan.files/metadata.files invariant tripwire before the merge queue
    # submission — stub it so the plain MagicMock scheduler is awaitable.
    # None is the tripwire's own fail-safe "can't check, skip" input.
    wf.scheduler.get_task = AsyncMock(return_value=None)
    return wf


def _wire_scope_backend(
    wf: TaskWorkflow, files: list[str],
    *, for_module: Callable[[str], object] | None = None,
) -> FakeMetadataBackend:
    """Make *wf*'s plan, plan.json, held modules, module configs and backend
    ``metadata.files`` mutually consistent over *files*, as at production
    dispatch.

    *for_module*, when given, becomes ``config.for_module`` so the module
    configs are observable. Rebinds the MagicMock scheduler's ``update_task`` /
    ``handle_blast_radius_expansion`` / ``get_task`` onto a merge-faithful
    backend so scope writes land in ``backend.blob``.
    """
    wf.plan = {'files': list(files)}
    assert wf.artifacts is not None
    wf.artifacts.write_plan({'files': list(files)})
    wf.modules = derive_modules(files, wf.config.lock_depth)
    if for_module is not None:
        cast(MagicMock, wf.config).for_module.side_effect = for_module
    wf._module_configs = wf._resolve_module_configs()
    wf.task['metadata'] = {'files': sanitize_files_for_persist(files)}
    backend = FakeMetadataBackend(lock_depth=wf.config.lock_depth)
    wire_metadata_backend(
        cast(MagicMock, wf.scheduler), backend,
        seed=wf.task['metadata'], grants=True,
    )
    return backend


def _stub_architect(
    wf: TaskWorkflow, files: list[str], *, success: bool = True,
    raises: BaseException | None = None,
) -> list[object]:
    """Stand in for the narrowing-pass architect: every invocation writes
    ``{'files': files}`` to plan.json, then raises *raises* when given, else
    reports *success*.

    Returns the list each invocation's role is appended to.
    """
    invocations: list[object] = []

    async def fake_invoke(role, prompt, cwd, **_kw):
        invocations.append(role)
        assert wf.artifacts is not None
        wf.artifacts.write_plan({'files': list(files)})
        if raises is not None:
            raise raises
        return AgentResult(success=success, output='', cost_usd=0.0, turns=1)

    wf._invoke = fake_invoke  # type: ignore[method-assign]
    wf.briefing.build_plan_tightening_prompt = AsyncMock(return_value='PROMPT')
    return invocations


async def _assert_declined_pass_left_scope_untouched(
    wf: TaskWorkflow, backend: FakeMetadataBackend, pre: list[str],
) -> None:
    """A declined narrowing pass left plan, plan.json, locks and
    metadata.files as it found them, and the merge-entry tripwire files no
    divergence escalation."""
    assert wf.plan['files'] == pre
    assert wf.artifacts is not None
    assert wf.artifacts.read_plan()['files'] == pre
    assert backend.blast_radius_calls == []
    assert backend.update_task_calls == []
    assert backend.blob['files'] == sanitize_files_for_persist(pre)
    assert wf.escalation_queue is not None
    await wf._check_scope_invariant()
    assert wf.escalation_queue.get_by_task(wf.task_id, status='pending') == []


class _CheckSequence:
    """Helper: produce a sequence of PlanFilesTouchedResult on successive calls."""

    def __init__(self, results: list[PlanFilesTouchedResult]) -> None:
        self.results = list(results)
        self.calls = 0
        self.call_kwargs: list[dict] = []

    async def __call__(self, *args, **kwargs) -> PlanFilesTouchedResult:
        idx = min(self.calls, len(self.results) - 1)
        self.calls += 1
        self.call_kwargs.append(kwargs)
        return self.results[idx]


async def _await_waiter_count(registry, branch: str, count: int):
    """Wait until *branch*'s in-flight entry has *count* waiters; return the entry.

    A fixed number of ``sleep(0)`` yields is only enough while everything the
    submit path awaits is in-process.  Once the tip classification runs a real
    ``git cherry`` subprocess, the number of loop iterations it needs is
    unbounded, so wait for the state itself and fail loudly on give-up.

    The budget is the shared ``MERGE_GATE_BARRIER_TIMEOUT`` (15s nominal, 30s
    wall cap) charged in event-loop-responsive time, so a descheduled worker
    is handed back the time it was denied instead of being billed for it.
    """
    async def _poll():
        while True:
            entry = registry.entry(branch)
            if entry is not None and len(entry.waiters) == count:
                return entry
            await asyncio.sleep(0.01)

    return await wait_responsive(
        _poll(),
        timeout=MERGE_GATE_BARRIER_TIMEOUT,
        label=f'{branch} reaching {count} in-flight waiters',
    )


def _merge_attempt_outcomes(store: _RecordingEventStore) -> list[str]:
    """Every ``merge_attempt`` outcome an injected event store recorded.

    Reading the store is what replaces patching ``_emit_merge_attempt``: the
    production emitter is None-safe and writes the outcome under
    ``data['outcome']`` as a StrEnum, so these stay plain string comparisons.
    """
    return [d['data']['outcome'] for t, d in store.events if 'merge_attempt' in t]


def _merge_coalesced_count(store: _RecordingEventStore) -> int:
    """How many ``merge_coalesced`` events an injected event store recorded."""
    return sum(1 for t, _ in store.events if 'merge_coalesced' in t)


@dataclass(frozen=True)
class _MergeSubmission:
    """What one ``_drive_merge_submission`` call observed."""

    outcome: WorkflowOutcome
    gate_calls: int
    merge_attempt_outcomes: list[str]
    requests: list[MergeRequest]
    mark_blocked: AsyncMock


async def _drive_merge_submission(
    wf: TaskWorkflow, monkeypatch: pytest.MonkeyPatch,
    checks: list[PlanFilesTouchedResult],
) -> _MergeSubmission:
    """Submit *wf*'s branch while the plan-files gate answers *checks* in turn.

    A REAL queue plus a stand-in merger, in place of a patched enqueue: the
    request genuinely lands on the queue and is resolved 'done', so this
    exercises the real register-and-enqueue path. The post-merge SHA pipeline
    is stubbed to return DONE.
    """
    check_seq = _CheckSequence(checks)
    monkeypatch.setattr(
        'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
        check_seq,
    )

    async def fake_run(cmd, **kwargs):
        return 0, 'fake_head_sha\n', ''
    monkeypatch.setattr('orchestrator.workflow._run', fake_run)

    events = _RecordingEventStore()
    wf.event_store = events  # type: ignore[assignment]

    real_queue: asyncio.Queue = asyncio.Queue()
    wf.merge_queue = real_queue
    requests: list[MergeRequest] = []

    async def _merger():
        req = await real_queue.get()
        requests.append(req)
        req.result.set_result(MergeOutcome('done', merge_sha='deadbeef'))

    merger_task = asyncio.create_task(_merger())

    mark_blocked = AsyncMock()
    wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
    wf._finalise_merged_done = AsyncMock(  # type: ignore[method-assign]
        return_value=WorkflowOutcome.DONE,
    )

    outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)
    merger_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await merger_task
    return _MergeSubmission(
        outcome=outcome,
        gate_calls=check_seq.calls,
        merge_attempt_outcomes=_merge_attempt_outcomes(events),
        requests=requests,
        mark_blocked=mark_blocked,
    )


@pytest.mark.asyncio
class TestSubmitToMergeQueuePlanTightening:
    """Architect plan-tightening retry inside ``_submit_to_merge_queue``."""

    async def test_narrow_succeeds_gate_passes_on_recheck(
        self, tmp_path: Path, monkeypatch,
    ):
        """Architect drops the genuinely-unneeded file; re-check passes;
        merge proceeds.  Verifies the ``plan_files_narrowed`` event fires
        and no L1 is submitted.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, ['a.py', 'b.py', 'c.py'])
        _stub_architect(wf, ['b.py', 'c.py'])

        submission = await _drive_merge_submission(wf, monkeypatch, [
            PlanFilesTouchedResult(not_touched=['a.py']),  # first call
            PlanFilesTouchedResult(not_touched=[]),         # after narrowing
        ])

        assert submission.outcome == WorkflowOutcome.DONE
        assert submission.gate_calls == 2, (
            f'gate must re-check after narrowing; got {submission.gate_calls} calls'
        )
        assert 'plan_files_narrowed' in submission.merge_attempt_outcomes
        assert 'plan_files_not_touched' not in submission.merge_attempt_outcomes
        submission.mark_blocked.assert_not_awaited()

    async def test_accepted_narrowing_reconciles_metadata_files_and_locks(
        self, tmp_path: Path, monkeypatch,
    ):
        """An accepted cross-module narrowing leaves metadata.files equal to
        plan.files, derives locks from the narrowed list, and submits a
        MergeRequest whose file and module views agree.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        pre = ['pkg_a/mod/x.py', 'pkg_b/mod/y.py']
        narrowed = ['pkg_a/mod/x.py']
        assert set(derive_modules(narrowed, 2)) < set(derive_modules(pre, 2))
        backend = _wire_scope_backend(
            wf, pre, for_module=lambda m: SimpleNamespace(prefix=m.split('/')[0]),
        )
        wf.escalation_queue = EscalationQueue(tmp_path / 'queue')
        _stub_architect(wf, narrowed)

        submission = await _drive_merge_submission(wf, monkeypatch, [
            PlanFilesTouchedResult(not_touched=['pkg_b/mod/y.py']),
            PlanFilesTouchedResult(not_touched=[]),
        ])

        assert submission.outcome == WorkflowOutcome.DONE
        assert 'plan_files_narrowed' in submission.merge_attempt_outcomes
        assert 'plan_files_not_touched' not in submission.merge_attempt_outcomes

        assert backend.blob['files'] == wf.plan['files'] == narrowed
        assert wf.modules == derive_modules(narrowed, 2)
        assert backend.blast_radius_calls[-1][1] == derive_modules(narrowed, 2)

        (req,) = submission.requests
        assert req.task_files == narrowed
        assert {mc.prefix for mc in req.module_configs} == {'pkg_a'}

        await wf._check_scope_invariant()
        assert wf.escalation_queue.get_by_task(wf.task_id, status='pending') == []

    async def test_same_module_narrow_persists_metadata_files(
        self, tmp_path: Path,
    ):
        """A narrowing that leaves the derived lock modules unchanged never
        reaches the scheduler's blast-radius path, yet metadata.files still
        follows plan.files.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        pre = ['a/b/c/d/e.py', 'a/b/c/d/f.py']
        narrowed = ['a/b/c/d/e.py']
        assert derive_modules(pre, 2) == derive_modules(narrowed, 2)
        assert set(pre) != set(narrowed)
        backend = _wire_scope_backend(wf, pre)

        _stub_architect(wf, narrowed)

        result = await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['a/b/c/d/f.py']))

        assert result is True
        assert backend.blast_radius_calls == []
        assert backend.blob['files'] == wf.plan['files'] == narrowed

    @pytest.mark.parametrize(
        ('rewrite', 'success', 'held'),
        [
            pytest.param(
                ['pkg_a/mod/x.py', 'pkg_c/mod/z.py'], True, None,
                id='superset_rewrite',
            ),
            pytest.param(['pkg_a/mod/x.py'], False, None, id='failed_invocation'),
            pytest.param(
                ['pkg_b/mod/y.py'], True, ['pkg_a/mod/x.py'],
                id='needs_an_unheld_module',
            ),
        ],
    )
    async def test_declined_narrowing_leaves_plan_and_scope_untouched(
        self, tmp_path: Path, rewrite: list[str], success: bool,
        held: list[str] | None,
    ):
        """A declined narrowing pass leaves plan, plan.json, locks and
        metadata.files exactly as it found them, and files no divergence
        escalation.  *held* narrows the held lock modules below the plan's,
        the shape of an unreadable-``get_task`` tripwire skip.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        pre = ['pkg_a/mod/x.py', 'pkg_b/mod/y.py']
        backend = _wire_scope_backend(wf, pre)
        if held is not None:
            wf.modules = derive_modules(held, wf.config.lock_depth)
        wf.escalation_queue = EscalationQueue(tmp_path / 'queue')

        _stub_architect(wf, rewrite, success=success)

        result = await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['pkg_b/mod/y.py']))

        assert result is False
        await _assert_declined_pass_left_scope_untouched(wf, backend, pre)

    async def test_narrowing_pass_that_raises_restores_plan_json(
        self, tmp_path: Path,
    ):
        """An architect invocation that raises after rewriting plan.json (a
        shutdown cancellation) propagates, yet leaves plan, plan.json and
        scope exactly as the pass found them.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        pre = ['pkg_a/mod/x.py', 'pkg_b/mod/y.py']
        backend = _wire_scope_backend(wf, pre)
        wf.escalation_queue = EscalationQueue(tmp_path / 'queue')

        _stub_architect(
            wf, ['pkg_a/mod/x.py', 'pkg_c/mod/z.py'],
            raises=asyncio.CancelledError(),
        )

        with pytest.raises(asyncio.CancelledError):
            await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['pkg_b/mod/y.py']))

        await _assert_declined_pass_left_scope_untouched(wf, backend, pre)

    @pytest.mark.parametrize(
        ('pre', 'candidate'),
        [
            pytest.param(['pkg_a/mod/x.py', 'pkg_b/mod/y.py'], [], id='empty'),
            pytest.param(
                ['pkg_a/mod', 'pkg_b/mod/y.py'], ['pkg_a/mod'], id='directory_only',
            ),
        ],
    )
    async def test_zero_lock_module_narrowing_is_rejected(
        self, tmp_path: Path, pre: list[str], candidate: list[str],
    ):
        """A candidate deriving ZERO lock modules is rejected, never
        reconciled: no lock release, no scope write, no divergence escalation.
        """
        assert set(candidate) <= set(pre)
        assert derive_modules(candidate, 2) == []
        assert derive_modules(pre, 2) != []
        wf = _make_workflow(tmp_path=tmp_path)
        backend = _wire_scope_backend(wf, pre)
        wf.escalation_queue = EscalationQueue(tmp_path / 'queue')

        _stub_architect(wf, candidate)

        result = await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['pkg_b/mod/y.py']))

        assert result is False
        await _assert_declined_pass_left_scope_untouched(wf, backend, pre)

    async def test_architect_refuses_to_narrow_falls_through_to_l1(
        self, tmp_path: Path, monkeypatch,
    ):
        """Architect returns plan unchanged; re-check still flags the
        same not_touched file; workflow escalates to L1.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, ['a.py', 'b.py', 'c.py'])

        check_seq = _CheckSequence([
            PlanFilesTouchedResult(not_touched=['a.py']),
            PlanFilesTouchedResult(not_touched=['a.py']),  # unchanged after narrow
        ])
        monkeypatch.setattr(
            'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
            check_seq,
        )

        async def fake_run(cmd, **kwargs):
            return 0, 'fake_head_sha\n', ''
        monkeypatch.setattr('orchestrator.workflow._run', fake_run)

        events = _RecordingEventStore()
        wf.event_store = events  # type: ignore[assignment]

        # Architect leaves plan.json untouched.
        _stub_architect(wf, ['a.py', 'b.py', 'c.py'])

        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        wf._mark_blocked = mark_blocked  # type: ignore[method-assign]

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        assert outcome == WorkflowOutcome.BLOCKED
        assert check_seq.calls == 2
        mark_blocked.assert_awaited_once()
        # Caller must pass escalate_to_human=True.
        _, kwargs = mark_blocked.call_args
        assert kwargs.get('escalate_to_human') is True
        assert 'plan_files_not_touched' in _merge_attempt_outcomes(events)

    async def test_architect_adds_new_file_rejected_no_recheck(
        self, tmp_path: Path, monkeypatch,
    ):
        """Architect drops A but introduces a new file Z; the subset check
        rejects the narrowing pass.  Workflow does NOT re-check the gate
        (narrowed==False) and falls through to L1 on the original
        not_touched=[a.py].
        """
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, ['a.py', 'b.py', 'c.py'])

        check_seq = _CheckSequence([
            PlanFilesTouchedResult(not_touched=['a.py']),
        ])
        monkeypatch.setattr(
            'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
            check_seq,
        )

        async def fake_run(cmd, **kwargs):
            return 0, 'fake_head_sha\n', ''
        monkeypatch.setattr('orchestrator.workflow._run', fake_run)

        events = _RecordingEventStore()
        wf.event_store = events  # type: ignore[assignment]

        _stub_architect(wf, ['b.py', 'c.py', 'z.py'])

        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        wf._mark_blocked = mark_blocked  # type: ignore[method-assign]

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        assert outcome == WorkflowOutcome.BLOCKED
        # Single call: narrow rejected → no re-check.
        assert check_seq.calls == 1
        mark_blocked.assert_awaited_once()
        _, kwargs = mark_blocked.call_args
        assert kwargs.get('escalate_to_human') is True
        assert 'plan_files_not_touched' in _merge_attempt_outcomes(events)

    async def test_one_shot_guard_skips_architect_on_second_call(
        self, tmp_path: Path,
    ):
        """``_try_narrow_plan`` is one-shot: the second invocation must
        return False without re-invoking the architect.  Protects against
        loops if the workflow ever re-enters _submit_to_merge_queue on
        the same TaskWorkflow instance.
        """
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, ['a.py', 'b.py', 'c.py'])

        invocations = _stub_architect(wf, ['b.py', 'c.py'])

        first = await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['a.py']))
        second = await wf._try_narrow_plan(PlanFilesTouchedResult(not_touched=['a.py']))

        assert first is True
        assert second is False
        # Architect invoked exactly once across both calls.
        assert len(invocations) == 1


@pytest.mark.asyncio
class TestSubmitToMergeQueueCrossRepo:
    """Cross-repo deliverable short-circuit inside ``_submit_to_merge_queue``.

    A task whose declared plan files ALL belong to a *different* project (the
    reify-task 5308 shape) has a legitimately EMPTY branch.  The gate must NOT
    false-flag it as ``plan_files_not_touched`` or drag the architect through
    ``_try_narrow_plan``; it short-circuits to the honest
    ``plan_files_cross_repo`` terminal outcome on the NORMAL ladder
    (``category='cross_repo_deliverable'``, no forced ``escalate_to_human``).
    """

    def _wire(self, wf, monkeypatch):
        """Shared stubs: record events, forbid narrowing, stub _mark_blocked.

        Also stubs the not-touched gate so that WITHOUT the cross-repo
        short-circuit the flow deterministically reaches the
        ``plan_files_not_touched`` escalation (the RED behaviour), giving a
        clean assertion failure rather than an ``await MagicMock`` crash.
        """
        async def fake_run(cmd, **kwargs):
            return 0, 'fake_head_sha\n', ''
        monkeypatch.setattr('orchestrator.workflow._run', fake_run)

        async def fake_check(*a, **k):
            return PlanFilesTouchedResult(not_touched=['__unreached__'])
        monkeypatch.setattr(
            'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
            fake_check,
        )

        events = _RecordingEventStore()
        wf.event_store = events

        narrow = AsyncMock(return_value=False)
        wf._try_narrow_plan = narrow  # type: ignore[method-assign]
        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
        return events, narrow, mark_blocked

    def _assert_cross_repo(self, outcome, events, narrow, mark_blocked):
        from orchestrator.merge_lane.gates import CROSS_REPO_DELIVERABLE_REASON_PREFIX

        assert outcome == WorkflowOutcome.BLOCKED
        outcomes = _merge_attempt_outcomes(events)
        assert 'plan_files_cross_repo' in outcomes
        assert 'plan_files_not_touched' not in outcomes
        narrow.assert_not_awaited()
        mark_blocked.assert_awaited_once()
        args, kwargs = mark_blocked.call_args
        reason = args[0] if args else kwargs['reason']
        assert reason.startswith(CROSS_REPO_DELIVERABLE_REASON_PREFIX)
        assert kwargs.get('category') == 'cross_repo_deliverable'
        assert kwargs.get('suggested_action') == 'verify_external_landing'
        assert kwargs.get('escalate_to_human') is not True

    async def test_marker_relative_foreign_short_circuits(
        self, tmp_path: Path, monkeypatch,
    ):
        """(a) MARKER: metadata.cross_repo + relative DF paths (5308 shape)."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.task['metadata'] = {
            'cross_repo': True,
            'external_deps': ['dark_factory:5308'],
        }
        wf.plan = {'files': [
            'orchestrator/src/orchestrator/offline_lane.py',
            'orchestrator/tests/test_offline_lane.py',
        ]}
        events, narrow, mark_blocked = self._wire(wf, monkeypatch)

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        self._assert_cross_repo(outcome, events, narrow, mark_blocked)

    async def test_absolute_foreign_no_marker_short_circuits(
        self, tmp_path: Path, monkeypatch,
    ):
        """(b) ABSOLUTE-FOREIGN: no marker; every file absolute + OUTSIDE
        project_root (config.project_root is tmp_path/'proj')."""
        wf = _make_workflow(tmp_path=tmp_path)
        foreign = tmp_path / 'other_repo'
        wf.plan = {'files': [
            str(foreign / 'src' / 'x.py'),
            str(foreign / 'tests' / 'test_x.py'),
        ]}
        events, narrow, mark_blocked = self._wire(wf, monkeypatch)

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        self._assert_cross_repo(outcome, events, narrow, mark_blocked)


def _wire_plan_files_gate(wf, monkeypatch, results, *, narrowed=False):
    """Stub the plan-files gate with *results* and the architect narrowing pass with *narrowed*; return the gate's call recorder, the event store and the _mark_blocked mock."""
    check_seq = _CheckSequence(results)
    monkeypatch.setattr(
        'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
        check_seq,
    )

    async def fake_run(cmd, **kwargs):
        return 0, 'fake_head_sha\n', ''
    monkeypatch.setattr('orchestrator.workflow._run', fake_run)

    events = _RecordingEventStore()
    wf.event_store = events

    monkeypatch.setattr(wf, '_try_narrow_plan', AsyncMock(return_value=narrowed))
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
    return check_seq, events, mark_blocked


@pytest.mark.asyncio
class TestSubmitToMergeQueueStalePathMessage:
    """The failure message must not claim about the branch what it never
    measured (task 3110, third false-positive class of this gate).

    When a declared path does not exist in the branch tree at all — renamed
    away on main, or never created — the touched set was never consulted for
    it, so "no commit on the branch touched them" is a confident claim about
    a branch that was never tested.  That misdiagnosis is what sent
    reify-5196 to a human 22 times (esc-5196-22).

    Routing is deliberately unchanged: still blocks, still emits
    ``plan_files_not_touched``, still ``escalate_to_human=True``.  Only the
    wording becomes class-scoped.
    """

    _NEVER_TOUCHED_SENTENCE = 'no commit on the branch touched them'

    @staticmethod
    def _reason_of(mark_blocked) -> str:
        mark_blocked.assert_awaited_once()
        args, kwargs = mark_blocked.call_args
        return args[0] if args else kwargs['reason']

    async def test_pure_stale_path_message_does_not_blame_the_branch(
        self, tmp_path: Path, monkeypatch,
    ):
        """(a) Every flagged entry is a stale PATH → no branch-blame wording."""
        from orchestrator.merge_lane.gates import PLAN_FILES_NOT_TOUCHED_REASON_PREFIX

        stale = 'crates/tests/topo_e2e.rs'
        resolved = 'crates/tests/harness_topo/topo_e2e.rs'
        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': [stale]}
        # Supplied for BOTH gate calls — narrowing cannot clear a stale path.
        result = PlanFilesTouchedResult(
            not_touched=[stale],
            missing_from_tree=[stale],
            resolved_renames={stale: resolved},
        )
        _, events, mark_blocked = _wire_plan_files_gate(wf, monkeypatch, [result, result])

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        reason = self._reason_of(mark_blocked)
        # Reason-prefix contract (unblock_types.classify_block_reason →
        # BlockClass.MERGE_VERIFY_RED) is untouched.
        assert reason.startswith(PLAN_FILES_NOT_TOUCHED_REASON_PREFIX)
        assert stale in reason
        assert self._NEVER_TOUCHED_SENTENCE not in reason, (
            'a path absent from the tree was never checked against the '
            'touched set — the message must not claim the branch skipped it'
        )
        assert 'does not exist in the tree' in reason.lower()
        assert 'branch-touched set was not consulted' in reason.lower()
        assert resolved in reason, (
            'when the rename resolved, the message must name the real path'
        )
        # Routing unchanged.
        assert outcome == WorkflowOutcome.BLOCKED
        assert 'plan_files_not_touched' in _merge_attempt_outcomes(events)
        _, kwargs = mark_blocked.call_args
        assert kwargs.get('escalate_to_human') is True

    async def test_mixed_classes_are_scoped_to_their_own_paths(
        self, tmp_path: Path, monkeypatch,
    ):
        """(b) Each sentence names only the paths of its own class."""
        stale = 'crates/tests/topo_e2e.rs'
        real = 'a.py'
        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': [real, stale]}
        result = PlanFilesTouchedResult(
            not_touched=[real, stale],
            missing_from_tree=[stale],
        )
        _, _, mark_blocked = _wire_plan_files_gate(wf, monkeypatch, [result, result])

        await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        reason = self._reason_of(mark_blocked)
        lowered = reason.lower()
        never_idx = lowered.index(self._NEVER_TOUCHED_SENTENCE)
        exists_idx = lowered.index('does not exist in the tree')

        # Slice each sentence's own clause (ordering-agnostic) and check
        # path membership.  Everything BEFORE the first sentence is the
        # prefix head, which names every flagged path by contract.
        first, second = sorted((never_idx, exists_idx))
        clauses = {first: reason[first:second], second: reason[second:]}
        branch_clause = clauses[never_idx]
        stale_clause = clauses[exists_idx]

        assert real in branch_clause and stale not in branch_clause, (
            'the branch-never-touched sentence must name only paths that '
            f'exist in the tree; got: {branch_clause!r}'
        )
        assert stale in stale_clause and real not in stale_clause, (
            'the does-not-exist sentence must name only stale paths; '
            f'got: {stale_clause!r}'
        )

    async def test_an_untouched_live_entry_states_the_measurement_not_a_verdict(
        self, tmp_path: Path, monkeypatch,
    ):
        """(c) A live entry no commit touched is reported as the measurement
        it is (task 4806): no claim that the work was not delivered, the two
        common causes named without asserting either, and the checks that tell
        them apart.  The prefix head and the routing stay as they were.
        """
        from orchestrator.merge_lane.gates import PLAN_FILES_NOT_TOUCHED_REASON_PREFIX
        from orchestrator.unblock_types import BlockClass, classify_block_reason

        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': ['a.py']}
        result = PlanFilesTouchedResult(not_touched=['a.py'], missing_from_tree=[])
        _, events, mark_blocked = _wire_plan_files_gate(wf, monkeypatch, [result, result])

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        reason = self._reason_of(mark_blocked)
        assert reason.startswith(f'{PLAN_FILES_NOT_TOUCHED_REASON_PREFIX}: a.py. ')
        assert self._NEVER_TOUCHED_SENTENCE in reason
        assert 'not delivered' not in reason.lower()
        for cause in ('missing', 'no change'):
            assert cause in reason, f'cause {cause!r} not named: {reason!r}'
        for check in ('subject', 'sibling', 'branch HEAD', 'ancestor'):
            assert check in reason, f'check {check!r} not named: {reason!r}'
        assert 'does not exist in the tree' not in reason.lower()
        assert classify_block_reason(reason) is BlockClass.MERGE_VERIFY_RED
        assert outcome == WorkflowOutcome.BLOCKED
        assert 'plan_files_not_touched' in _merge_attempt_outcomes(events)
        _, kwargs = mark_blocked.call_args
        assert kwargs.get('escalate_to_human') is True


@pytest.mark.asyncio
class TestSubmitToMergeQueueRebaseDroppedMessage:
    """A plan file a rebase dropped is not an implementation gap (task 4669).

    ``git rebase`` drops a branch commit whose change main already carries
    (the 3490 cache-buster bump), so the gate's ``base..HEAD`` read sees the
    file untouched.  The gate is handed the branch, attributes the entry to
    the dropped commit, and the block reason says so instead of listing it
    among the files no commit touched.  Routing is unchanged.  Since task
    10102 a rebase-dropped entry skips the architect narrowing pass, so it
    can never be narrowed away.  When a check with no dropped entry runs the
    pass and it reports a narrowed plan, the gate runs a second time, and
    that re-check is handed the branch too, so a drop it finds is attributed.
    """

    _SHA = 'c2e8f8c14d' + '0' * 30
    _SUBJECT = 'chore(3490): bump the redux cache-buster uniformly, 43 -> 44'

    def _dropped_check(self, not_touched: list[str]) -> PlanFilesTouchedResult:
        """The gate's answer when a rebase dropped the commit touching index.html."""
        return PlanFilesTouchedResult(
            not_touched=not_touched,
            dropped_by_rebase={'index.html': (
                DroppedCommit(sha=self._SHA, subject=self._SUBJECT, paths=('index.html',)),
            )},
        )

    @pytest.mark.parametrize(
        ('plan', 'not_touched'),
        [
            pytest.param(['index.html', 'b.py'], ['index.html'], id='3490-shape'),
            pytest.param(
                ['a.py', 'index.html', 'b.py'], ['a.py', 'index.html'],
                id='mixed-with-unwritten',
            ),
        ],
    )
    async def test_a_rebase_dropped_entry_skips_the_narrowing_pass(
        self, tmp_path: Path, monkeypatch, plan: list[str], not_touched: list[str],
    ):
        """An architect that would narrow every flagged entry away is never
        run, so the re-check that would then pass is never reached and the
        merge blocks with the rebase-dropped attribution."""
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, plan)
        invocations = _stub_architect(wf, ['b.py'])

        submission = await _drive_merge_submission(wf, monkeypatch, [
            self._dropped_check(not_touched),
            PlanFilesTouchedResult(not_touched=[]),
        ])

        assert invocations == []
        assert submission.requests == []
        assert submission.gate_calls == 1
        submission.mark_blocked.assert_awaited_once()
        args, kwargs = submission.mark_blocked.call_args
        assert kwargs.get('escalate_to_human') is True
        reason = args[0] if args else kwargs['reason']
        assert 'c2e8f8c14d00' in reason
        assert self._SUBJECT in reason
        assert 'dropped by a rebase' in reason
        assert 'plan_files_narrowed' not in submission.merge_attempt_outcomes
        assert 'plan_files_not_touched' in submission.merge_attempt_outcomes
        assert wf.artifacts is not None
        assert wf.plan['files'] == plan == wf.artifacts.read_plan()['files']

    async def test_a_skipped_pass_leaves_the_one_shot_unspent(
        self, tmp_path: Path, monkeypatch,
    ):
        """Once the dropped change is back on the branch, a re-entered
        submission still gets its one narrowing pass."""
        wf = _make_workflow(tmp_path=tmp_path)
        _wire_scope_backend(wf, ['a.py', 'index.html', 'b.py'])
        invocations = _stub_architect(wf, ['index.html', 'b.py'])

        skipped = await _drive_merge_submission(wf, monkeypatch, [
            self._dropped_check(['a.py', 'index.html']),
        ])

        assert invocations == []
        assert skipped.requests == []

        narrowed = await _drive_merge_submission(wf, monkeypatch, [
            PlanFilesTouchedResult(not_touched=['a.py']),
            PlanFilesTouchedResult(not_touched=[]),
        ])

        assert narrowed.outcome == WorkflowOutcome.DONE
        assert len(invocations) == 1
        assert 'plan_files_narrowed' in narrowed.merge_attempt_outcomes
        assert wf.plan['files'] == ['index.html', 'b.py']

    @pytest.mark.parametrize(
        ('narrowed', 'gate_calls'), [(False, 1), (True, 2)],
        ids=['no-narrowing', 'post-narrowing-recheck'],
    )
    async def test_dropped_entry_is_attributed_with_routing_unchanged(
        self, tmp_path: Path, monkeypatch, narrowed: bool, gate_calls: int,
    ):
        from orchestrator.merge_lane.gates import PLAN_FILES_NOT_TOUCHED_REASON_PREFIX

        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': ['index.html']}
        dropped = self._dropped_check(['index.html'])
        first = PlanFilesTouchedResult(not_touched=['index.html']) if narrowed else dropped
        check_seq, events, mark_blocked = _wire_plan_files_gate(
            wf, monkeypatch, [first, dropped], narrowed=narrowed,
        )

        outcome = await wf._submit_to_merge_queue('task/2656', pre_rebased=False)

        mark_blocked.assert_awaited_once()
        args, kwargs = mark_blocked.call_args
        reason = args[0] if args else kwargs['reason']
        assert reason.startswith(PLAN_FILES_NOT_TOUCHED_REASON_PREFIX)
        assert 'c2e8f8c14d00' in reason
        assert self._SUBJECT in reason
        assert 'dropped by a rebase' in reason
        assert 'no commit on the branch touched them' not in reason
        assert outcome == WorkflowOutcome.BLOCKED
        assert 'plan_files_not_touched' in _merge_attempt_outcomes(events)
        assert kwargs.get('escalate_to_human') is True
        assert [kw.get('branch') for kw in check_seq.call_kwargs] == [
            f'{wf.config.git.branch_prefix}2656',
        ] * gate_calls


_PASSING_VERIFY_RESULT = VerifyResult(
    passed=True,
    test_output='',
    lint_output='',
    type_output='',
    summary='all green',
)


@pytest.mark.asyncio
class TestVerifyDebugfixLoopForceWorkspace:
    """_verify_debugfix_loop forwards force_workspace based on train membership (γ₁).

    When self._train is not None the call to run_scoped_verification must receive
    force_workspace=True so the workspace-wide command runs.  Non-train tasks must
    receive force_workspace=False — byte-identical existing behaviour.
    """

    def _setup_wf(self, tmp_path: Path) -> TaskWorkflow:
        wf = _make_workflow(tmp_path=tmp_path)
        # Point _task_files (property reads from self.plan['files']) at a known file.
        wf.plan['files'] = ['orchestrator/x.py']
        # Skip the pre-verify rebase step to keep the loop tight.
        wf.config.rebase_before_verify = False
        return wf

    async def test_train_member_passes_force_workspace_true(
        self, tmp_path: Path, monkeypatch,
    ):
        """A task with metadata.train set must call run_scoped_verification with
        force_workspace=True so the workspace-wide command runs instead of the
        per-module scoped command.
        """
        wf = self._setup_wf(tmp_path)
        wf.task['metadata'] = {'train': {'id': 'T1', 'order': 0, 'members': ['1523']}}

        spy = AsyncMock(return_value=_PASSING_VERIFY_RESULT)
        monkeypatch.setattr('orchestrator.workflow.run_scoped_verification', spy)

        outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        spy.assert_awaited_once()
        _, kwargs = spy.call_args
        assert kwargs.get('force_workspace') is True, (
            f'Expected force_workspace=True for train member; got call_args={spy.call_args}'
        )

    async def test_non_train_task_passes_force_workspace_false(
        self, tmp_path: Path, monkeypatch,
    ):
        """A task without metadata.train must call run_scoped_verification with
        force_workspace=False — byte-identical behaviour to the pre-γ₁ baseline.
        """
        wf = self._setup_wf(tmp_path)
        # No train metadata — plain task.

        spy = AsyncMock(return_value=_PASSING_VERIFY_RESULT)
        monkeypatch.setattr('orchestrator.workflow.run_scoped_verification', spy)

        outcome = await wf._verify_debugfix_loop()

        assert outcome == WorkflowOutcome.DONE
        spy.assert_awaited_once()
        _, kwargs = spy.call_args
        assert kwargs.get('force_workspace') is False, (
            f'Expected force_workspace=False for non-train task; got call_args={spy.call_args}'
        )


@pytest.mark.asyncio
class TestEnterMergeDeferred:
    """_enter_merge_deferred parks the task in the merge-deferred holding state (γ₁).

    The helper must:
    1. Return WorkflowOutcome.MERGE_DEFERRED.
    2. Await scheduler.set_task_status(task_id, 'merge-deferred') exactly once.
    """

    async def test_returns_merge_deferred_outcome_and_calls_scheduler(
        self, tmp_path: Path,
    ):
        """_enter_merge_deferred parks the train member and returns MERGE_DEFERRED."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.task['metadata'] = {'train': {'id': 'T1', 'order': 1, 'members': ['a', '1523']}}
        wf.scheduler.set_task_status = AsyncMock()
        wf.scheduler.clear_requeue_count = MagicMock()
        # δ₂: _maybe_enqueue_group_merge calls tasks_by_train; return [] so
        # the trigger parks (all members not deferred) → MERGE_DEFERRED path.
        wf.scheduler.tasks_by_train = AsyncMock(return_value=[])

        result = await wf._enter_merge_deferred()

        assert result == WorkflowOutcome.MERGE_DEFERRED, (
            f'Expected WorkflowOutcome.MERGE_DEFERRED; got {result!r}'
        )
        wf.scheduler.set_task_status.assert_awaited_once_with(wf.task_id, 'merge-deferred')
        assert wf.state == WorkflowState.MERGE_DEFERRED, (
            f'Expected wf.state==MERGE_DEFERRED (worktree preserved); got {wf.state!r}'
        )
        # Requeue counter must be cleared: the task is workspace-green; any
        # counter accumulated from prior failed attempts is no longer relevant
        # (harness MERGE_DEFERRED falls through with requeued=False and won't
        # call clear_requeue_count itself).
        wf.scheduler.clear_requeue_count.assert_called_once_with(wf.task_id)


def _make_run_wf(
    tmp_path: Path,
    *,
    with_train: bool = False,
) -> TaskWorkflow:
    """Build a TaskWorkflow stubbed to reach the post-loop merge block in run().

    Stubs the preamble (setup/plan) and the merge helpers so the tests can
    assert on the train guard without running git or the real merge pipeline.
    """
    wf = _make_workflow(tmp_path=tmp_path)
    if with_train:
        wf.task['metadata'] = {'train': {'id': 'T1', 'order': 0, 'members': ['1523']}}

    # Preamble stubs
    wf._setup_worktree_and_artifacts = AsyncMock()  # type: ignore[method-assign]
    wf._recover_if_already_merged = AsyncMock(return_value=None)  # type: ignore[method-assign]
    wf.config.simple_task_enabled = False
    # wf.plan is already set by _make_workflow → skips the planner entirely.
    assert wf.artifacts is not None
    wf.artifacts.write_plan(dict(wf.plan))
    wf._check_branch_on_main = AsyncMock(return_value=None)  # type: ignore[method-assign]
    wf._execute_verify_review_loop = AsyncMock(  # type: ignore[method-assign]
        return_value=WorkflowOutcome.DONE,
    )
    wf._worktree_external = False

    # Merge-path stubs (train members never reach these; non-train do)
    wf._check_escalations = MagicMock(return_value=[])  # type: ignore[method-assign]
    # task 2505: _run_merge_phase now awaits scheduler.get_task for the
    # plan.files/metadata.files invariant tripwire before the merge queue
    # submission — stub it so the plain MagicMock scheduler is awaitable.
    # None is the tripwire's own fail-safe "can't check, skip" input.
    wf.scheduler.get_task = AsyncMock(return_value=None)
    wf.git_ops.get_main_sha = AsyncMock(return_value='deadbeef00')
    wf.git_ops.is_ancestor = AsyncMock(return_value=False)  # not already merged
    wf.git_ops.is_ancestor_checked = AsyncMock(return_value=False)
    wf.git_ops.resolve_branch_sha = AsyncMock(return_value=None)
    wf.git_ops.has_uncommitted_work = AsyncMock(return_value=False)
    wf.git_ops.rebase_onto_main = AsyncMock(return_value=True)
    # run()'s terminal finally awaits git_ops.release_lane_for_terminal_task on
    # the DONE/CANCELLED path (workflow.py:2030) — stub so the plain MagicMock
    # git_ops is awaitable (result discarded).
    wf.git_ops.release_lane_for_terminal_task = AsyncMock(return_value=None)
    wf.config.max_merge_retries = 1
    wf.config.max_pre_merge_retries = 1

    # SUCCESS-block stubs (after _submit_to_merge_queue returns DONE)
    wf._write_completion_to_memory = AsyncMock()  # type: ignore[method-assign]
    wf._ensure_steward_started = AsyncMock()  # type: ignore[method-assign]
    wf._await_steward_completion = AsyncMock()  # type: ignore[method-assign]
    wf._finalise_merged_done = AsyncMock(  # type: ignore[method-assign]
        return_value=WorkflowOutcome.DONE,
    )

    # Train-guard target + merge-queue (only one of these is called per case)
    wf._enter_merge_deferred = AsyncMock(  # type: ignore[method-assign]
        return_value=WorkflowOutcome.MERGE_DEFERRED,
    )
    wf._submit_to_merge_queue = AsyncMock(  # type: ignore[method-assign]
        return_value=WorkflowOutcome.DONE,
    )

    return wf


@pytest.mark.asyncio
class TestRunMergeDeferredGuard:
    """run() routes train members to merge-deferred instead of the merge phase (γ₁).

    The train guard fires immediately after `if not self._worktree_external:` in
    the post-loop merge block, before any git calls or merge-queue submission.
    Non-train tasks must see byte-identical behaviour.
    """

    async def test_train_member_parks_in_merge_deferred(
        self, tmp_path: Path, monkeypatch,
    ):
        """A task with metadata.train set must return MERGE_DEFERRED without
        submitting to the merge queue.  The execute/verify/review pipeline
        still runs (stubbed via _execute_verify_review_loop).
        """
        async def fake_run(cmd, **kwargs):
            return 0, 'fake_sha\n', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        monkeypatch.setattr(
            'orchestrator.workflow.run_scoped_verification',
            AsyncMock(return_value=_PASSING_VERIFY_RESULT),
        )

        wf = _make_run_wf(tmp_path, with_train=True)
        outcome = (await wf.run()).outcome

        assert outcome == WorkflowOutcome.MERGE_DEFERRED, (
            f'Expected MERGE_DEFERRED for train member; got {outcome!r}'
        )
        cast(AsyncMock, wf._enter_merge_deferred).assert_awaited_once()
        cast(AsyncMock, wf._submit_to_merge_queue).assert_not_called()

    async def test_non_train_task_proceeds_to_merge(
        self, tmp_path: Path, monkeypatch,
    ):
        """A task without metadata.train must NOT call _enter_merge_deferred and
        must proceed to _submit_to_merge_queue — the pre-γ₁ merge path unchanged.
        """
        async def fake_run(cmd, **kwargs):
            return 0, 'fake_sha\n', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        monkeypatch.setattr(
            'orchestrator.workflow.run_scoped_verification',
            AsyncMock(return_value=_PASSING_VERIFY_RESULT),
        )

        wf = _make_run_wf(tmp_path, with_train=False)
        outcome = (await wf.run()).outcome

        assert outcome == WorkflowOutcome.DONE, (
            f'Expected DONE for non-train task merge path; got {outcome!r}'
        )
        cast(AsyncMock, wf._enter_merge_deferred).assert_not_called()
        cast(AsyncMock, wf._submit_to_merge_queue).assert_awaited_once()


# ---------------------------------------------------------------------------
# TestWorkflowMergeInflightRegistry — merge_inflight_registry wiring in __init__
# ---------------------------------------------------------------------------


class TestWorkflowMergeInflightRegistry:
    """Tests for the merge_inflight_registry parameter in TaskWorkflow.__init__."""

    def test_registry_stored_when_provided(self, tmp_path: Path):
        """Constructor stores the injected registry on self.merge_inflight_registry."""
        from orchestrator.merge_lane.worker import InFlightMergeRegistry
        sentinel = InFlightMergeRegistry()
        _make_workflow(tmp_path=tmp_path)
        # Directly re-construct with the kwarg to check storage
        assignment = MagicMock()
        assignment.task_id = '999'
        assignment.task = {'id': '999', 'title': 'T', 'description': 'd'}
        assignment.modules = []
        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wf2 = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=MagicMock(),
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_inflight_registry=sentinel,
        )
        assert wf2.merge_inflight_registry is sentinel

    def test_registry_defaults_to_none(self, tmp_path: Path):
        """Without the kwarg, merge_inflight_registry is None."""
        wf = _make_workflow(tmp_path=tmp_path)
        assert wf.merge_inflight_registry is None


@pytest.mark.asyncio
class TestSubmitToMergeQueueRegistersInRegistry:
    """_submit_to_merge_queue registers its branch in the injected registry."""

    async def test_branch_is_inflight_at_dequeue_time(self, tmp_path: Path, monkeypatch):
        """Branch is registered in the registry before the merge worker dequeues.

        The workflow-path enqueue must call register_and_enqueue_merge_request
        (not plain enqueue_merge_request) so the registry slot is held while
        the request sits in the queue.  A background worker captures
        is_inflight at dequeue time; the test asserts it was True.

        RED until step-8 impl switches the enqueue call.
        """
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=MagicMock(),
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}          # empty → _task_files=None → gate skipped
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923

        inflight_seen: list[bool] = []

        async def _worker():
            req = await real_queue.get()
            inflight_seen.append(registry.is_inflight(req.branch.bare_id))
            req.result.set_result(MergeOutcome(status='done', merge_sha='sha'))

        worker_task = asyncio.create_task(_worker())
        outcome = await wf._submit_to_merge_queue('B')
        await worker_task

        assert inflight_seen == [True], (
            f'Branch must be registered in registry at dequeue time; '
            f'inflight_seen={inflight_seen}'
        )
        assert outcome == WorkflowOutcome.DONE


@pytest.mark.asyncio
class TestMergePhaseGraceStampLifecycle:
    """task 2753: TaskWorkflow drives the Scheduler merge-phase grace stamp —
    note_merge_phase_entered at _run_merge_phase entry (the pre-enqueue window)
    and clear_merge_phase at the durable-enqueue boundary in
    _submit_to_merge_queue (right after register_and_enqueue_merge_request)."""

    async def test_submit_clears_merge_phase_after_enqueue(
        self, tmp_path: Path, monkeypatch,
    ):
        """_submit_to_merge_queue calls scheduler.clear_merge_phase(task_id)
        once the durable enqueue/attach resolves (the merge_queued durability
        line)."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        scheduler = MagicMock()
        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}          # empty → _task_files=None → gate skipped
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923

        async def _worker():
            req = await real_queue.get()
            req.result.set_result(MergeOutcome(status='done', merge_sha='sha'))

        worker_task = asyncio.create_task(_worker())
        outcome = await wf._submit_to_merge_queue('B')
        await worker_task

        assert outcome == WorkflowOutcome.DONE
        scheduler.clear_merge_phase.assert_called_once_with('B')

    async def test_run_merge_phase_stamps_note_on_entry(
        self, tmp_path: Path, monkeypatch,
    ):
        """_run_merge_phase calls scheduler.note_merge_phase_entered(task_id) at
        merge-phase entry, before submitting to the queue (the pre-enqueue
        window the self-redeploy must not cancel)."""
        wf = _make_workflow(tmp_path=tmp_path, task_id='2656')

        async def fake_run(cmd, **kwargs):
            return 0, 'branch_head_sha\n', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        monkeypatch.setattr(
            'orchestrator.workflow.run_scoped_verification',
            AsyncMock(return_value=_PASSING_VERIFY_RESULT),
        )

        wf.event_store = None
        wf.config.max_merge_retries = 1
        wf.config.max_pre_merge_retries = 1
        # Stub the merge internals so _run_merge_phase reaches Phase 2 and the
        # stubbed _submit_to_merge_queue returns DONE (loop breaks, falls
        # through to SUCCESS → returns None).
        wf._maybe_defer_as_train_member = AsyncMock(return_value=None)  # type: ignore[method-assign]
        wf._enter_phase = MagicMock()  # type: ignore[method-assign]
        wf._check_escalations = MagicMock(return_value=[])  # type: ignore[method-assign]
        wf._recover_before_merge = AsyncMock(return_value=None)  # type: ignore[method-assign]
        wf.git_ops.get_main_sha = AsyncMock(return_value='main_sha')
        wf.git_ops.is_ancestor = AsyncMock(return_value=False)
        wf.git_ops.is_ancestor_checked = AsyncMock(return_value=False)
        wf.git_ops.resolve_branch_sha = AsyncMock(return_value=None)
        wf.git_ops.has_uncommitted_work = AsyncMock(return_value=False)
        wf.git_ops.rebase_onto_main = AsyncMock(return_value=True)
        wf._submit_to_merge_queue = AsyncMock(  # type: ignore[method-assign]
            return_value=WorkflowOutcome.DONE,
        )

        result = await wf._run_merge_phase('task/2656')

        assert result is None  # fell through to SUCCESS
        cast(MagicMock, wf.scheduler.note_merge_phase_entered).assert_called_once_with('2656')
        cast(AsyncMock, wf._submit_to_merge_queue).assert_awaited_once()


@pytest.mark.asyncio
class TestSubmitToMergeQueueAttachesAsPeer:
    """_submit_to_merge_queue attaches as a peer waiter when an entry is in-flight."""

    def _make_attach_workflow(self, tmp_path, real_queue, registry):
        """Build a workflow wired to real_queue + registry (no plan gate)."""
        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path
        config.narrow_merge_gate.enabled = False  # intake classifies no lane: these tests count enqueues

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=MagicMock(),
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923
        return wf

    async def test_peer_completion_no_duplicate_enqueue(
        self, tmp_path, monkeypatch,
    ):
        """Workflow attaches as peer, primary resolve flows through, no enqueue."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        TIP = 'abc123def456abc1'
        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=TIP, snapshot_tip=TIP,
        )

        wf = self._make_attach_workflow(tmp_path, real_queue, registry)

        # Stub _run so rev-parse returns TIP (same as snapshot → SAME relation)
        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, TIP + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)

        events = _RecordingEventStore()
        wf.event_store = events  # type: ignore[assignment]

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        # Let the task run to its blocking await
        for _ in range(10):
            await asyncio.sleep(0)

        # (1) No duplicate enqueue
        assert real_queue.qsize() == 0, (
            f'workflow must not enqueue a duplicate; qsize={real_queue.qsize()}'
        )

        # (2) Two waiters; 2nd belongs to the workflow
        entry = registry.entry('B')
        assert entry is not None
        assert len(entry.waiters) == 2
        assert entry.waiters[1].source == 'workflow'

        # (3) Resolving the primary fans the outcome to the workflow's waiter
        P.set_result(MergeOutcome(status='done', merge_sha='sha'))
        outcome = await submit_task

        assert outcome == WorkflowOutcome.DONE

        # (4) merge_coalesced event emitted
        assert _merge_coalesced_count(events) == 1

    async def test_superset_tip_resnapshots_before_attach(
        self, tmp_path, monkeypatch,
    ):
        """SUPERSET new tip → re_snapshot before attach; no classify → RED."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        OLD = 'oldtip000000000001'
        NEW = 'newtip000000000001'

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=OLD, snapshot_tip=OLD,
        )

        wf = self._make_attach_workflow(tmp_path, real_queue, registry)
        # Stub is_ancestor: OLD is ancestor of NEW → NEW is SUPERSET
        wf.git_ops.is_ancestor = AsyncMock(side_effect=lambda a, b: a == OLD and b == NEW)

        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, NEW + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        re_snapshot_calls: list[tuple] = []
        real_re_snapshot = registry.re_snapshot
        registry.re_snapshot = lambda branch, tip: (  # type: ignore[method-assign]
            re_snapshot_calls.append((branch, tip)) or real_re_snapshot(branch, tip)
        )

        # Pin this test to the verifying=False (RESNAPSHOT) path.
        _pre_entry = registry.entry('B')
        assert _pre_entry is not None and _pre_entry.verifying is False, (
            'test_superset_tip_resnapshots_before_attach exercises the verifying=False '
            'RESNAPSHOT path; set_verifying must NOT be called here'
        )

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        for _ in range(10):
            await asyncio.sleep(0)

        # re_snapshot must be called before attach
        assert ('B', NEW) in re_snapshot_calls, (
            f're_snapshot not called with (B, {NEW!r}); calls={re_snapshot_calls}'
        )
        # Waiter is still attached
        _entry = registry.entry('B')
        assert _entry is not None
        assert len(_entry.waiters) == 2

        P.set_result(MergeOutcome(status='done', merge_sha='sha'))
        await submit_task

    async def test_attach_and_chain_reenqueues_superset_delta(
        self, tmp_path, monkeypatch,
    ):
        """ATTACH_AND_CHAIN (verifying=True + SUPERSET) → independent re-enqueue, no peer-attach.

        RED today: the code logs a warning then peer-attaches (qsize stays 0, waiters==2,
        merge_coalesced IS emitted).  GREEN after the fix leaves attached=False so control
        falls through to register_and_enqueue_merge_request (qsize==1, waiters==1, no event).
        """
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        OLD = 'oldtip000000000002'
        NEW = 'newtip000000000002'

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=OLD, snapshot_tip=OLD,
        )
        # Flip verifying=True so decide_attach_action maps SUPERSET → ATTACH_AND_CHAIN
        registry.set_verifying('B', True)

        wf = self._make_attach_workflow(tmp_path, real_queue, registry)
        # Stub is_ancestor: OLD is ancestor of NEW → classify_tip_relation returns SUPERSET
        wf.git_ops.is_ancestor = AsyncMock(side_effect=lambda a, b: a == OLD and b == NEW)

        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, NEW + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)

        events = _RecordingEventStore()
        wf.event_store = events  # type: ignore[assignment]

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        for _ in range(10):
            await asyncio.sleep(0)

        # (1) Must re-enqueue independently — NOT attach as a peer
        assert real_queue.qsize() == 1, (
            f'ATTACH_AND_CHAIN must enqueue independently; qsize={real_queue.qsize()}'
        )

        # (2) Primary entry must NOT have gained a second (peer) waiter
        _entry = registry.entry('B')
        assert _entry is not None
        assert len(_entry.waiters) == 1, (
            f'no peer waiter must be added for ATTACH_AND_CHAIN; '
            f'waiters={_entry.waiters!r}'
        )

        # (3) No merge_coalesced event for an independent re-enqueue
        assert _merge_coalesced_count(events) == 0, (
            f'no merge_coalesced event may be emitted for ATTACH_AND_CHAIN; '
            f'events={events.events}'
        )

        # (4) The independently enqueued request is for branch 'B'
        enqueued_req = real_queue.get_nowait()
        assert enqueued_req.branch.bare_id == 'B'

        # Complete the workflow: resolve the independently enqueued request's own future.
        # (The primary P is unresolved — the workflow must be awaiting its OWN future.)
        enqueued_req.result.set_result(MergeOutcome(status='done', merge_sha='sha'))
        outcome = await submit_task
        assert outcome == WorkflowOutcome.DONE

    async def test_divergent_tip_resolves_and_attaches(
        self, tmp_path, monkeypatch,
    ):
        """DIVERGENT tip → resolve_divergent yields SUBSET → attach without re_snapshot."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        # A REAL repo: `old` and `new` diverge topologically but carry the
        # same patch-id, so the `git cherry` behind resolve_divergent really
        # runs and really reports SUBSET.
        OLD, NEW = _make_rebased_divergent_pair(tmp_path / 'divergent_repo')

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=OLD, snapshot_tip=OLD,
        )

        wf = self._make_attach_workflow(tmp_path, real_queue, registry)
        # Neither tip is an ancestor of the other → DIVERGENT.  True of the
        # real repo too; the stub only spares the workflow a real GitOps.
        wf.git_ops.is_ancestor = AsyncMock(return_value=False)
        wf.git_ops.project_root = tmp_path / 'divergent_repo'

        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, NEW + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        # SUBSET and SUPERSET differ by exactly one observable call: the
        # RESNAPSHOT arm re_snapshots and then falls through into the SAME
        # attach the containment arm takes.  Without this spy the test passes
        # even when `resolve_divergent` is forced to return SUPERSET.
        re_snapshot_calls: list[tuple] = []
        real_re_snapshot = registry.re_snapshot
        registry.re_snapshot = lambda branch, tip: (  # type: ignore[method-assign]
            re_snapshot_calls.append((branch, tip)) or real_re_snapshot(branch, tip)
        )

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        entry = await _await_waiter_count(registry, 'B', 2)

        # Attached (ATTACH_CONTAINMENT action for SUBSET); no ValueError escaped
        assert real_queue.qsize() == 0
        assert len(entry.waiters) == 2

        # SUBSET attaches WITHOUT re-snapshotting; a SUPERSET classification
        # would have called re_snapshot before this same attach.
        assert re_snapshot_calls == [], (
            'SUBSET must attach without re_snapshot; a non-empty call list '
            f'means the tip classified as SUPERSET instead: {re_snapshot_calls}'
        )
        # The same invariant read a second, independent way: re_snapshot is the
        # sole writer of snapshot_tip, so an unchanged OLD is public proof it
        # never ran.
        post_entry = registry.entry('B')
        assert post_entry is not None
        assert post_entry.snapshot_tip == OLD

        P.set_result(MergeOutcome(status='done', merge_sha='sha'))
        await submit_task

    async def test_attach_race_fallback_enqueues(
        self, tmp_path, monkeypatch,
    ):
        """attach() returning False (entry released mid-await) → enqueue fallback."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        TIP = 'racetip00000000001'
        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=TIP, snapshot_tip=TIP,
        )

        wf = self._make_attach_workflow(tmp_path, real_queue, registry)

        # rev-parse returns the SNAPSHOT tip, so the relation is SAME and the
        # DIVERGENT patch-id resolution (the only `git cherry` caller) is never
        # reached — this test is about the attach() race, not tip topology.
        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, TIP + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        # Force attach() to return False (entry released during classify await)
        registry.attach = lambda branch, waiter: False  # type: ignore[method-assign]

        async def _worker():
            req = await real_queue.get()
            req.result.set_result(MergeOutcome(status='done', merge_sha='sha'))

        worker_task = asyncio.create_task(_worker())
        outcome = await wf._submit_to_merge_queue('B', merge_phase=True)
        await worker_task

        assert outcome == WorkflowOutcome.DONE
        assert real_queue.qsize() == 0  # worker consumed it


@pytest.mark.asyncio
class TestAttachedWaiterOutcomeMapping:
    """I8 guard: conflict/blocked from primary flows through existing outcome mapping."""

    async def _setup_attached_workflow(self, tmp_path, monkeypatch):
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        TIP = 'guardtip0000000001'
        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=TIP, snapshot_tip=TIP,
        )

        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=MagicMock(),
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923

        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, TIP + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        return wf, P, registry

    async def test_conflict_outcome_routes_to_resolve_and_resubmit(
        self, tmp_path, monkeypatch,
    ):
        """Conflict from primary → _resolve_and_resubmit (as if own merge failed)."""
        import asyncio

        from orchestrator.merge_lane.worker import MergeOutcome

        wf, P, registry = await self._setup_attached_workflow(tmp_path, monkeypatch)

        resolve_calls: list[tuple] = []
        wf._resolve_and_resubmit = AsyncMock(  # type: ignore[method-assign]
            side_effect=lambda branch, details, **kw: (
                resolve_calls.append((branch, details)) or WorkflowOutcome.BLOCKED
            ),
        )

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        for _ in range(10):
            await asyncio.sleep(0)

        P.set_result(MergeOutcome(status='conflict', conflict_details='conflict_X'))
        await submit_task

        assert resolve_calls == [('B', 'conflict_X')]

    async def test_blocked_outcome_routes_to_mark_blocked(
        self, tmp_path, monkeypatch,
    ):
        """Blocked from primary → _mark_blocked (as if own merge failed)."""
        import asyncio

        from orchestrator.merge_lane.worker import MergeOutcome

        wf, P, registry = await self._setup_attached_workflow(tmp_path, monkeypatch)

        wf._write_merge_failure_review = MagicMock()
        mark_calls: list[str] = []
        wf._mark_blocked = AsyncMock(  # type: ignore[method-assign]
            side_effect=lambda reason, **kw: (
                mark_calls.append(reason) or WorkflowOutcome.BLOCKED
            ),
        )

        submit_task = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        for _ in range(10):
            await asyncio.sleep(0)

        P.set_result(MergeOutcome(status='blocked', reason='verification failed'))
        await submit_task

        assert len(mark_calls) == 1
        assert 'verification failed' in mark_calls[0]


@pytest.mark.asyncio
class TestAwaitCancellableSoftCancelHook:
    """_await_cancellable on_soft_cancel hook: detach instead of cancel."""

    async def test_hook_called_future_not_cancelled_on_cancel_win(
        self, tmp_path: Path,
    ):
        """When the cancel event wins the race, hook is called and future is NOT cancelled."""
        import asyncio

        wf = _make_workflow(tmp_path=tmp_path)
        wf._cancel_event.set()  # cancel wins immediately

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        hook_calls: list[int] = []

        with pytest.raises(WorkflowCancelled) as excinfo:
            await wf._await_cancellable(fut, on_soft_cancel=lambda: hook_calls.append(1))

        assert excinfo.value.kind == 'soft'
        assert hook_calls == [1], 'hook must be called exactly once'
        assert not fut.cancelled(), 'future must NOT be cancelled when hook is provided'

    async def test_no_hook_future_is_cancelled_on_cancel_win(
        self, tmp_path: Path,
    ):
        """Without a hook (default None), cancel-win still cancels the future."""
        import asyncio

        wf = _make_workflow(tmp_path=tmp_path)
        wf._cancel_event.set()

        fut: asyncio.Future = asyncio.get_running_loop().create_future()

        with pytest.raises(WorkflowCancelled) as excinfo:
            await wf._await_cancellable(fut)

        assert excinfo.value.kind == 'soft'
        assert fut.cancelled(), 'future must be cancelled when no hook is provided'

    async def test_hook_not_called_when_future_resolves_first(
        self, tmp_path: Path,
    ):
        """When the awaitable resolves first, hook is NOT called and its result is returned."""
        import asyncio

        wf = _make_workflow(tmp_path=tmp_path)
        # cancel_event is NOT set

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        fut.set_result('the_result')
        hook_calls: list[int] = []

        result = await wf._await_cancellable(fut, on_soft_cancel=lambda: hook_calls.append(1))

        assert result == 'the_result'
        assert hook_calls == [], 'hook must NOT be called when future resolves first'


@pytest.mark.asyncio
class TestGroupMergePathUnchangedByGamma3:
    """D9 guard: train group-merge soft-cancel cancels future; no registry.attach/detach."""

    async def test_group_merge_soft_cancel_cancels_future_not_detaches(
        self, tmp_path, monkeypatch,
    ):
        """GroupMergeRequest future is cancelled on soft-cancel; attach/detach never called."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        attach_calls: list = []
        detach_calls: list = []
        _real_attach = registry.attach
        _real_detach = registry.detach
        registry.attach = lambda *a, **kw: (  # type: ignore[method-assign]
            attach_calls.append(a) or _real_attach(*a, **kw)
        )
        registry.detach = lambda *a, **kw: (  # type: ignore[method-assign]
            detach_calls.append(a) or _real_detach(*a, **kw)
        )

        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {
            'id': 'B', 'title': 'T', 'description': 'd',
            'metadata': {'train': {'id': 'T1', 'order': 1, 'members': ['A', 'B']}},
        }
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        scheduler = MagicMock()
        # Both members merge-deferred; 'B' is tip (order=1, highest)
        scheduler.tasks_by_train = AsyncMock(return_value=[
            {'id': 'A', 'status': 'merge-deferred'},
            {'id': 'B', 'status': 'merge-deferred'},
        ])
        scheduler.get_status = AsyncMock(return_value='merge-deferred')
        scheduler.get_statuses = AsyncMock(return_value=({'A': 'merge-deferred', 'B': 'merge-deferred'}, None))

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}
        wf._base_commit = None
        wf._module_configs = []

        # Soft-cancel fires immediately
        wf._cancel_event.set()

        # W9-θ: cancel-win now raises WorkflowCancelled('soft') instead of
        # returning SOFT_CANCELLED — propagates to run()'s single catch site.
        with pytest.raises(WorkflowCancelled) as excinfo:
            await wf._maybe_enqueue_group_merge()
        assert excinfo.value.kind == 'soft'

        # D9: the GroupMergeRequest future was cancelled (blanket fut.cancel(), no on_soft_cancel).
        # fut.cancel() schedules the done_callback (which releases the registry slot) for the
        # next event-loop iteration — yield a few ticks so the callback fires before asserting.
        for _ in range(5):
            await asyncio.sleep(0)

        # Registry slot (for 'B') is released by the done_callback on cancellation
        assert registry.entry('B') is None, 'entry must be released after cancel'

        # No attach or detach calls — train path uses acquire/release, not attach/detach
        assert attach_calls == [], f'registry.attach must not be called for train; got {attach_calls}'
        assert detach_calls == [], f'registry.detach must not be called for train; got {detach_calls}'


@pytest.mark.asyncio
class TestSubmitToMergeQueueEnqueuePathEdgeCases:
    """Coverage for soft-cancel on the enqueue (non-attach) path and rev-parse failures."""

    def _make_wf(self, tmp_path, *, registry):
        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path
        config.narrow_merge_gate.enabled = False  # intake classifies no lane: these tests count enqueues

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        scheduler = MagicMock()
        scheduler.get_status = AsyncMock(return_value='in-progress')

        import asyncio
        real_queue: asyncio.Queue = asyncio.Queue()

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923
        return wf, real_queue

    async def test_enqueue_path_soft_cancel_cancels_future(
        self, tmp_path, monkeypatch,
    ):
        """When registry is present but branch slot is free, acquire succeeds and
        soft-cancel routes through detach() → count-0 → primary_future.cancel()."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry

        registry = InFlightMergeRegistry()
        wf, real_queue = self._make_wf(tmp_path, registry=registry)

        # Pre-set cancel_event; soft-cancel fires as soon as _await_cancellable runs.
        wf._cancel_event.set()

        # W9-θ: cancel-win now raises WorkflowCancelled('soft') instead of
        # returning SOFT_CANCELLED — propagates to run()'s single catch site.
        with pytest.raises(WorkflowCancelled) as excinfo:
            await wf._submit_to_merge_queue('B', merge_phase=True)
        assert excinfo.value.kind == 'soft'

        # Enqueued (branch slot was free).
        assert real_queue.qsize() == 1

        # The sole registry waiter was detached (count→0) → primary_future cancelled.
        # The done_callback fires async — yield a few ticks.
        for _ in range(5):
            await asyncio.sleep(0)
        assert registry.entry('B') is None, 'slot must be released after cancel'

    async def test_rev_parse_failure_falls_through_to_enqueue(
        self, tmp_path, monkeypatch,
    ):
        """When rev-parse fails (new_tip=None), coalesce is skipped and the
        workflow enqueues independently rather than attaching blind."""
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        registry = InFlightMergeRegistry()

        TIP = 'tip000000000000003'
        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=TIP, snapshot_tip=TIP,
        )

        wf, real_queue = self._make_wf(tmp_path, registry=registry)

        # Stub rev-parse to fail so new_tip=None.
        async def fake_run_fail(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 1, '', 'fatal: not a git repository'
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run_fail)
        # Run without cancel so the test can drive completion normally.
        submit_task = asyncio.create_task(wf._submit_to_merge_queue('B', merge_phase=True))
        for _ in range(10):
            await asyncio.sleep(0)

        # Fell through to enqueue (did NOT attach as peer).
        assert real_queue.qsize() == 1, 'must have enqueued independently'
        entry = registry.entry('B')
        assert entry is not None
        assert len(entry.waiters) == 1, 'only the original MCP waiter; workflow not attached'

        # Resolve both futures so the task can finish cleanly.
        P.set_result(MergeOutcome(status='done', merge_sha='sha'))
        # The enqueued workflow request needs its result future resolved too.
        queued_req = real_queue.get_nowait()
        if not queued_req.result.done():
            queued_req.result.set_result(MergeOutcome(status='done', merge_sha='sha2'))
        await submit_task


# ---------------------------------------------------------------------------
# TestBoundaryTableWorkflow — PRD §8 row 10 (soft-cancel detach)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestBoundaryTableWorkflow:
    """PRD §8 row 10: soft-cancel detach at the workflow seam.

    Covers, at the ``_submit_to_merge_queue`` seam: the workflow waiter
    detaching on soft-cancel, the mcp-source primary surviving that detach,
    re-attach coalescing on retry, and the remaining MCP waiter still
    completing once the entry resolves.
    """

    def _make_wf_with_peer(self, tmp_path, real_queue, registry, *, tip: str):
        """Build a workflow and pre-seed branch B with mcp-source primary P."""
        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {'id': 'B', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        scheduler = MagicMock()
        scheduler.get_status = AsyncMock(return_value='in-progress')

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {}
        wf._base_commit = None
        wf._module_configs = []
        wf.git_ops.rebind_branch_to_head = AsyncMock(return_value=True)  # task-1923
        return wf

    async def test_scenario_10_soft_cancel_detach_remaining_waiter_completes(
        self, tmp_path, monkeypatch,
    ) -> None:
        """Row 10: soft-cancel detaches workflow waiter; primary MCP waiter still completes.

        Acquire an mcp-source primary P on branch B; have the workflow attach
        as a second waiter, then soft-cancel.  Assert:
        (1) Workflow waiter detached — only mr-mcp remains (P NOT cancelled).
        (2) Workflow outcome is REQUEUED.
        (3) On retry, re-attach coalesces (entry waiter count = 2, no enqueue).
        (4) Resolve P to 'done' — the remaining MCP waiter P is still done.
        (1) and (2) pin the detach itself; (3) and (4) pin what must survive it.
        """
        import asyncio

        from orchestrator.merge_lane.worker import InFlightMergeRegistry, MergeOutcome

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        TIP = 'tip-bt10-000000001'
        P: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        registry.acquire(
            'B', 'mcp-task', P,
            request_id='mr-mcp', source='mcp',
            submitted_tip=TIP, snapshot_tip=TIP,
        )

        wf = self._make_wf_with_peer(tmp_path, real_queue, registry, tip=TIP)

        async def fake_run(cmd, cwd=None, timeout=None):
            if 'rev-parse' in cmd:
                return 0, TIP + '\n', ''
            return 0, '', ''

        monkeypatch.setattr('orchestrator.workflow._run', fake_run)
        # ── (1)+(2) First call: soft-cancel → detach ───────────────────────
        # W9-θ: cancel-win now raises WorkflowCancelled('soft') instead of
        # returning SOFT_CANCELLED — propagates to run()'s single catch site.
        wf._cancel_event.set()
        with pytest.raises(WorkflowCancelled) as excinfo:
            await wf._submit_to_merge_queue('B', merge_phase=True)
        assert excinfo.value.kind == 'soft'

        entry = registry.entry('B')
        assert entry is not None, 'entry must remain in-flight after detach'
        assert len(entry.waiters) == 1, (
            f'Only mcp waiter must remain after detach, got {len(entry.waiters)} waiters'
        )
        assert entry.waiters[0].request_id == 'mr-mcp', (
            f'Remaining waiter must be mr-mcp, got: {entry.waiters[0].request_id!r}'
        )
        assert not P.cancelled(), 'Primary P must NOT be cancelled after workflow soft-cancel'

        # ── (3) Re-attach: coalesces back to 2 waiters ──────────────────────
        wf._cancel_event.clear()
        submit_task2 = asyncio.create_task(
            wf._submit_to_merge_queue('B', merge_phase=True)
        )
        for _ in range(10):
            await asyncio.sleep(0)

        entry2 = registry.entry('B')
        assert entry2 is not None
        assert len(entry2.waiters) == 2, (
            f'Re-attach must coalesce to 2 waiters, got {len(entry2.waiters)}'
        )
        assert real_queue.qsize() == 0, (
            f'Re-attach must NOT enqueue a duplicate, qsize={real_queue.qsize()}'
        )

        # ── (4) Resolve P → both waiters complete ────────────────────────────
        P.set_result(MergeOutcome(status='done', merge_sha='sha-bt10'))
        outcome2 = await asyncio.wait_for(submit_task2, timeout=5.0)

        assert P.done() and not P.cancelled(), 'MCP waiter P must be done (not cancelled)'
        assert P.result().status == 'done', (
            f'MCP waiter P must resolve to done, got: {P.result().status!r}'
        )
        assert outcome2 == WorkflowOutcome.DONE, (
            f'Workflow re-attach outcome must be DONE, got: {outcome2}'
        )


# ---------------------------------------------------------------------------
# TestHandleSoftCancelOutcome — unit tests for the 3-way decision in
# _handle_soft_cancel: terminal → that terminal (DONE / CANCELLED),
# cancel_event set → SOFT_CANCELLED,
# cancel cleared (spurious) → REQUEUED.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHandleSoftCancelOutcome:
    """Three-way decision contract for _handle_soft_cancel."""

    def _make_wf(self, tmp_path: Path, *, status: str) -> TaskWorkflow:
        assignment = MagicMock()
        assignment.task_id = '99'
        assignment.task = {'id': '99', 'title': 'T', 'description': 'd'}
        assignment.modules = []

        from _orch_helpers import pydantic_spec

        _spec = pydantic_spec(OrchestratorConfig)
        config = MagicMock(spec_set=_spec)
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path / 'proj'

        scheduler = MagicMock()
        scheduler.get_status = AsyncMock(return_value=status)
        # Case 3 (spurious wakeup) re-pends the row before its REQUEUED exit
        # as of task 3538 — a bare MagicMock attribute is not awaitable.
        scheduler.set_task_status = AsyncMock()

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
        )
        return wf

    async def test_terminal_status_returns_done(self, tmp_path: Path):
        """Scheduler status 'done' → DONE regardless of cancel_event."""
        wf = self._make_wf(tmp_path, status='done')
        wf._cancel_event.set()  # even with event set, terminal wins
        outcome = await wf._handle_soft_cancel('merge')
        assert outcome == WorkflowOutcome.DONE

    async def test_cancelled_status_returns_cancelled(self, tmp_path: Path):
        """Scheduler status 'cancelled' → CANCELLED, not DONE (task 3538).

        Case 1 reports the OBSERVED terminal rather than collapsing both
        terminal statuses onto DONE: _OUTCOME_ALLOWED['done'] == {DONE}, so a
        DONE exit here is an SM-2 exit violation, and the completed tally
        (outcome == DONE) counted a cancellation as a completion.
        """
        wf = self._make_wf(tmp_path, status='cancelled')
        wf._cancel_event.set()  # terminal still wins
        outcome = await wf._handle_soft_cancel('merge')
        assert outcome == WorkflowOutcome.CANCELLED

    async def test_non_terminal_cancel_set_returns_soft_cancelled(self, tmp_path: Path):
        """Scheduler status non-terminal + cancel_event.is_set() → SOFT_CANCELLED."""
        wf = self._make_wf(tmp_path, status='in-progress')
        wf._cancel_event.set()
        outcome = await wf._handle_soft_cancel('merge')
        assert outcome == WorkflowOutcome.SOFT_CANCELLED

    async def test_non_terminal_cancel_not_set_returns_requeued(self, tmp_path: Path):
        """Scheduler status non-terminal + cancel_event NOT set → REQUEUED (spurious)."""
        wf = self._make_wf(tmp_path, status='in-progress')
        # cancel_event is NOT set — simulates a spurious/cleared cancel
        assert not wf._cancel_event.is_set()
        outcome = await wf._handle_soft_cancel('merge')
        assert outcome == WorkflowOutcome.REQUEUED


@pytest.mark.asyncio
class TestGroupMergeUnionScope:
    """Task 1704: _maybe_enqueue_group_merge union-scopes GroupMergeRequest across all members."""

    async def test_enqueued_request_includes_lower_member_crate(self, tmp_path, monkeypatch):
        """Union verify: lower-member files+config are included in the enqueued GroupMergeRequest.

        3-member train (A=crate_a, M=no-files, B=tip=crate_b).  On main (before fix),
        req.task_files == tip-only and crate_a is absent → lower member breakage undetected.
        After fix: both files and both ModuleConfigs are present in req.
        """
        import asyncio

        from orchestrator.config import ModuleConfig
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            InFlightMergeRegistry,
            MergeOutcome,
        )

        mc_a = ModuleConfig(prefix='crate_a')
        mc_b = ModuleConfig(prefix='crate_b')

        real_queue: asyncio.Queue = asyncio.Queue()
        registry = InFlightMergeRegistry()

        assignment = MagicMock()
        assignment.task_id = 'B'
        assignment.task = {
            'id': 'B', 'title': 'T', 'description': 'd',
            'metadata': {'train': {'id': 'T1', 'order': 1, 'members': ['A', 'M', 'B']}},
        }
        # Tip's module is in crate_b; _resolve_module_configs will map it to mc_b.
        assignment.modules = ['crate_b/src']

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
        config.fused_memory.project_id = 'dark_factory'
        config.fused_memory.url = 'http://localhost:8002'
        config.max_review_cycles = 2
        config.max_amendment_rounds = 1
        config.lock_depth = 2
        config.steward_completion_timeout = 300.0
        config.project_root = tmp_path
        config.merge_verify_workspace = False  # exercise the union path (not workspace short-circuit)

        def _for_module(m: str):
            if m.startswith('crate_a'):
                return mc_a
            if m.startswith('crate_b'):
                return mc_b
            return None
        config.for_module.side_effect = _for_module

        wt = tmp_path / 'wt'
        wt.mkdir(parents=True, exist_ok=True)

        scheduler = MagicMock()
        # 3 members: A (crate_a files), M (no files), B (tip — no metadata.files; base from plan)
        scheduler.tasks_by_train = AsyncMock(return_value=[
            {'id': 'A', 'status': 'merge-deferred', 'metadata': {'files': ['crate_a/src/lib.rs']}},
            {'id': 'M', 'status': 'merge-deferred', 'metadata': {}},
            {'id': 'B', 'status': 'merge-deferred'},
        ])
        scheduler.get_statuses = AsyncMock(return_value=(
            {'A': 'merge-deferred', 'M': 'merge-deferred', 'B': 'merge-deferred'}, None,
        ))

        wf = TaskWorkflow(
            assignment=assignment,
            config=config,
            git_ops=MagicMock(),
            scheduler=scheduler,
            briefing=MagicMock(),
            mcp=MagicMock(),
            merge_queue=real_queue,
            merge_inflight_registry=registry,
        )
        wf.worktree = wt
        wf.plan = {'files': ['crate_b/src/main.rs']}
        wf._base_commit = None
        # tip's own ModuleConfig (crate_b), set directly to avoid depending on
        # config.for_module being called at __init__ time for this test's purposes
        wf._module_configs = [mc_b]

        captured: list[GroupMergeRequest] = []

        async def _merger():
            req = await real_queue.get()
            captured.append(req)
            req.result.set_result(MergeOutcome(status='done', merge_sha='abc123'))

        merger_task = asyncio.create_task(_merger())
        outcome = await wf._maybe_enqueue_group_merge()
        await merger_task

        assert outcome == WorkflowOutcome.DONE, f'expected DONE, got {outcome!r}'
        assert captured, 'a GroupMergeRequest must have reached the real merge queue'
        req = captured[0]

        # Union task_files: lower-member's file must be present alongside the tip's
        assert req.task_files is not None, 'union task_files must not be None'
        assert 'crate_a/src/lib.rs' in req.task_files, (
            f'lower-member crate_a file must be in union task_files; got {req.task_files}'
        )
        assert 'crate_b/src/main.rs' in req.task_files, (
            f'tip crate_b file must remain in union task_files; got {req.task_files}'
        )

        # Union module_configs: both crate_a and crate_b configs must be present
        mc_prefixes = {mc.prefix for mc in req.module_configs}
        assert 'crate_a' in mc_prefixes, (
            f'lower-member crate_a config must be in union module_configs; got {mc_prefixes}'
        )
        assert 'crate_b' in mc_prefixes, (
            f'tip crate_b config must remain in union module_configs; got {mc_prefixes}'
        )

        # Member with no metadata.files (M) must not cause an error (skipped silently)
        assert len(captured) == 1, 'exactly one GroupMergeRequest must be enqueued'


@pytest.mark.asyncio
class TestSpawnDryRunUnblockBlockClass:
    """_spawn_dry_run_unblock classifies `reason` and passes block_class to
    run_dry_run_unblock (task 2138 step-7; PRD: plans/verify-plan-prd.md
    task ζ)."""

    async def test_classifies_reason_and_passes_block_class(
        self, tmp_path: Path, monkeypatch,
    ):
        import asyncio

        from orchestrator.merge_lane.gates import POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX
        from orchestrator.unblock_types import BlockClass

        wf = _make_workflow(tmp_path=tmp_path)
        wf.config.unblock_auto.enabled = True

        calls: list[dict] = []

        async def _spy(**kwargs):
            calls.append(kwargs)

        monkeypatch.setattr('orchestrator.workflow.run_dry_run_unblock', _spy)

        wf._spawn_dry_run_unblock(
            POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX + ': type-check failed', 'detail 1',
        )
        await asyncio.sleep(0)
        wf._spawn_dry_run_unblock('Workflow error: boom', 'detail 2')
        await asyncio.sleep(0)

        assert len(calls) == 2, f'expected 2 spy invocations, got {len(calls)}: {calls}'
        assert calls[0]['block_class'] == BlockClass.POST_MERGE_RED_MAIN, (
            f'post-merge reason: expected POST_MERGE_RED_MAIN, got {calls[0].get("block_class")!r}'
        )
        assert calls[1]['block_class'] == BlockClass.AGENT_FAILURE, (
            f'workflow-error reason: expected AGENT_FAILURE, got {calls[1].get("block_class")!r}'
        )


# ---------------------------------------------------------------------------
# task 2282: a WorktreeConflictError surfacing from the execute/verify path
# (e.g. a WIP-save commit() hitting an unresolved stash-pop conflict during
# _inter_iteration_rebase) must halt the task with a targeted human
# escalation (category='wip_conflict'), not the generic 'Workflow error:'
# steward-routed path. Mirrors test_workflow_verify_infra_resume.py's
# TestBareInfraOSErrorDefensiveNet fixture/patch convention for exercising
# run()'s top-level exception routing without a full plan/execute setup.
# ---------------------------------------------------------------------------


def _make_wip_conflict_workflow(*, task_id: str = '2282') -> TaskWorkflow:
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {
        'id': task_id, 'title': 'Test task', 'description': 'Test desc',
        'metadata': {},
    }
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.git.branch_prefix = 'task/'  # task ν: real str prefix for QueuedBranch.parse
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.project_root = MOCK_WORKFLOW_PROJECT_ROOT

    scheduler = MagicMock()
    scheduler.update_task = AsyncMock(return_value=True)
    scheduler.set_task_status = AsyncMock()
    # run()'s SM-2 exit check reads this back — _mark_blocked is stubbed
    # below (its real body, which would persist 'blocked', never runs), so
    # this must reflect the forced BLOCKED outcome directly.
    scheduler.get_status = AsyncMock(return_value='blocked')
    scheduler.get_task = AsyncMock(return_value={'id': task_id, 'metadata': {}})

    git_ops = MagicMock()
    git_ops.get_main_sha = AsyncMock(return_value='SHA-A')

    queue = MagicMock()
    queue.get_by_task = MagicMock(return_value=[])

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        escalation_queue=queue,
    )

    wf.worktree = Path('/tmp/fake-worktree-2282')
    wf.artifacts = MagicMock()
    wf.artifacts.read_iteration_log = MagicMock(return_value=([], []))
    wf.artifacts.lane_plan_fault = MagicMock(return_value=None)
    wf.plan = {'task_id': task_id, 'steps': []}
    wf.initial_plan = {'task_id': task_id, 'steps': []}

    # Stub _mark_blocked — we assert on how run() CALLS it, mirroring the
    # existing infra-OSError defensive-net tests rather than re-testing
    # _mark_blocked's own escalation-filing behavior (covered elsewhere).
    wf._mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)

    return wf


@pytest.mark.asyncio
class TestWorktreeConflictErrorRouting:
    """run(): a WorktreeConflictError escaping the execute/verify path routes
    to _mark_blocked(category='wip_conflict', escalate_to_human=True) —
    not the generic 'Workflow error:' handler (task 2282)."""

    async def test_worktree_conflict_error_routes_to_wip_conflict_block(self):
        wf = _make_wip_conflict_workflow()
        worktree = wf.worktree
        assert worktree is not None

        async def fake_setup(*args, **kwargs):
            pass

        with (
            patch.object(wf, '_setup_worktree_and_artifacts', side_effect=fake_setup),
            patch.object(wf, '_recover_if_already_merged',
                         new=AsyncMock(return_value=None)),
            patch.object(wf, '_check_branch_on_main',
                         new=AsyncMock(return_value=None)),
            patch.object(
                wf, '_execute_verify_review_loop',
                side_effect=WorktreeConflictError(worktree, ['foo.py']),
            ),
        ):
            outcome = (await wf.run()).outcome

        assert outcome == WorkflowOutcome.BLOCKED

        wf._mark_blocked.assert_awaited_once()  # type: ignore[attr-defined]
        call_kwargs = wf._mark_blocked.await_args.kwargs  # type: ignore[attr-defined]
        assert call_kwargs.get('category') == 'wip_conflict', (
            f"Expected _mark_blocked(category='wip_conflict') but got "
            f"category={call_kwargs.get('category')!r}. A WorktreeConflictError "
            f"must not fall through to the generic 'Workflow error:' handler."
        )
        assert call_kwargs.get('escalate_to_human') is True, (
            'wip_conflict block must set escalate_to_human=True (L1, skips steward)'
        )

        # No commit was attempted while handling the conflict — run() must not
        # retry the WIP-save that just raised.
        assert not wf.git_ops.commit.called  # type: ignore[attr-defined]

    async def test_worktree_conflict_error_reason_is_not_generic_workflow_error(self):
        wf = _make_wip_conflict_workflow()
        worktree = wf.worktree
        assert worktree is not None

        async def fake_setup(*args, **kwargs):
            pass

        with (
            patch.object(wf, '_setup_worktree_and_artifacts', side_effect=fake_setup),
            patch.object(wf, '_recover_if_already_merged',
                         new=AsyncMock(return_value=None)),
            patch.object(wf, '_check_branch_on_main',
                         new=AsyncMock(return_value=None)),
            patch.object(
                wf, '_execute_verify_review_loop',
                side_effect=WorktreeConflictError(worktree, ['foo.py']),
            ),
        ):
            await wf.run()

        call_args = wf._mark_blocked.await_args  # type: ignore[attr-defined]
        reason = call_args.args[0] if call_args.args else call_args.kwargs.get('reason')
        assert reason is not None and not reason.startswith('Workflow error:'), (
            f'WorktreeConflictError must not use the generic task_failure reason, '
            f'got reason={reason!r}'
        )
        assert 'foo.py' in reason, (
            f'reason should name the conflicted path for operator triage, got {reason!r}'
        )


# ---------------------------------------------------------------------------
# StewardOutcome channel wiring (task 2248 / W9-delta, step-7/8)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestWorktreeHasWipCommits:
    """_worktree_has_wip_commits wraps git_ops.worktree_has_unsaved_work — the
    single wip-derivation primitive shared with the steward's own
    ``_wip_probe`` (injected by ``_ensure_steward_started``), so wip is
    derived once rather than guessed independently on each side."""

    @pytest.mark.parametrize('unsaved', [True, False])
    async def test_delegates_to_git_ops_and_returns_passthrough(
        self, tmp_path: Path, unsaved: bool,
    ):
        wf = _make_workflow(tmp_path=tmp_path)
        wf.git_ops.worktree_has_unsaved_work = AsyncMock(return_value=unsaved)

        result = await wf._worktree_has_wip_commits()

        wf.git_ops.worktree_has_unsaved_work.assert_awaited_once_with(
            wf.worktree, wf.task_id,
        )
        assert result is unsaved

    async def test_returns_false_when_worktree_is_none(self, tmp_path: Path):
        wf = _make_workflow(tmp_path=tmp_path)
        wf.worktree = None
        wf.git_ops.worktree_has_unsaved_work = AsyncMock(return_value=True)

        result = await wf._worktree_has_wip_commits()

        assert result is False
        wf.git_ops.worktree_has_unsaved_work.assert_not_called()

    async def test_returns_false_when_git_ops_is_none(self, tmp_path: Path):
        wf = _make_workflow(tmp_path=tmp_path)
        wf.git_ops = None  # type: ignore[assignment]

        result = await wf._worktree_has_wip_commits()

        assert result is False


class _RecordingFakeSteward:
    """Local fake steward (kept in this module, not ``_workflow_helpers.py``
    — that shared file's ``_make_resolving_steward`` / ``_make_status_setting_steward``
    extension is step-8's own concern): records ``set_outcome_channel`` /
    ``set_wip_probe`` calls so the wiring can be asserted directly.
    """

    instances: list[_RecordingFakeSteward] = []

    def __init__(self, wt_path, cfg_dir):
        self.outcome_channel = None
        self.wip_probe = None
        type(self).instances.append(self)

    def set_outcome_channel(self, channel) -> None:
        self.outcome_channel = channel

    def set_wip_probe(self, probe) -> None:
        self.wip_probe = probe

    async def start(self) -> None:
        pass


@pytest.mark.asyncio
class TestEnsureStewardStartedWiresOutcomeChannel:
    """_ensure_steward_started must create a per-task asyncio.Queue and
    register it — plus the workflow's own wip probe — on the newly-built
    steward (SO-1's in-process channel, replacing the escalation-queue
    forensic re-read)."""

    async def test_wires_channel_and_wip_probe_on_new_steward(self, tmp_path: Path):
        _RecordingFakeSteward.instances = []
        wf = _make_workflow(tmp_path=tmp_path)
        wf._steward_factory = _RecordingFakeSteward

        await wf._ensure_steward_started()

        assert len(_RecordingFakeSteward.instances) == 1
        fake = _RecordingFakeSteward.instances[0]
        assert isinstance(wf._steward_outcome_channel, asyncio.Queue)
        assert fake.outcome_channel is wf._steward_outcome_channel
        assert fake.wip_probe == wf._worktree_has_wip_commits


# ---------------------------------------------------------------------------
# _await_steward_completion returns a StewardOutcome (task 2248 / W9-delta,
# step-9/10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAwaitStewardCompletionReturnsOutcome:
    """``_await_steward_completion`` now returns a ``StewardOutcome`` (SO-1):
    it awaits the in-process channel instead of polling escalation-queue
    file state, and a single fresh scheduler status read overrides with
    ``StewardTerminalDecision`` when terminal/deferred — preserving the
    pre-W9-delta precedence where the terminal check preceded the
    L0-resolved check — regardless of what (if anything) the channel
    produced.
    """

    async def test_channel_outcome_passes_through_when_status_non_terminal(
        self, tmp_path: Path,
    ):
        """A published outcome is returned as-is when status is live."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.config.steward_completion_timeout = 5.0
        wf._steward_outcome_channel = asyncio.Queue()
        wf._steward_outcome_channel.put_nowait(PublishedStewardOutcome(
            'esc-1', StewardResolved(resolution_text='fixed it'),
        ))
        wf.scheduler.get_status = AsyncMock(return_value='blocked')

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardResolved(resolution_text='fixed it')

    @pytest.mark.parametrize('status', ['done', 'cancelled', 'deferred'])
    async def test_terminal_or_deferred_status_overrides_channel_content(
        self, tmp_path: Path, status: str,
    ):
        """Terminal/deferred status wins over a published outcome — the
        channel already has ``StewardResolved`` queued, but the fresh status
        read must override it (SO-1 override precedence)."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.config.steward_completion_timeout = 5.0
        wf._steward_outcome_channel = asyncio.Queue()
        wf._steward_outcome_channel.put_nowait(PublishedStewardOutcome(
            'esc-1', StewardResolved(resolution_text='fixed it'),
        ))
        wf.scheduler.get_status = AsyncMock(return_value=status)

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardTerminalDecision(new_status=TaskStatus(status))

    @pytest.mark.parametrize('wip', [True, False])
    async def test_grace_timeout_with_empty_channel_returns_interrupted(
        self, tmp_path: Path, wip: bool,
    ):
        """Nothing published before the grace deadline → synthesized
        StewardInterrupted('timeout', ...), wip derived via the workflow's
        own probe."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.config.steward_completion_timeout = 0.1
        wf._steward_outcome_channel = asyncio.Queue()
        wf.scheduler.get_status = AsyncMock(return_value='blocked')
        wf._worktree_has_wip_commits = AsyncMock(return_value=wip)

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardInterrupted('timeout', wip_commits_present=wip)


# ---------------------------------------------------------------------------
# _await_steward_completion drains multi-outcome bursts and re-asserts the
# open-L1 hand-off override before returning a requeue-producing outcome
# (review fix, task 2248 / W9-delta, step-13/14)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAwaitStewardCompletionDrainsAndGatesOnOpenL1:
    """Closes the multi-outcome silent-requeue gap: the steward processes
    escalations serially and can publish more than one outcome in a single
    grace window (e.g. resolve the workflow's own L0, then chain a
    follow-on L0 and give up on it — ``[StewardResolved, StewardReescalatedL1]``
    on the channel). A single ``channel.get()`` only ever saw the leading
    outcome. ``_await_steward_completion`` now (1) drains every outcome
    already queued and reduces to the most-severe disposition, and (2)
    re-checks the escalation queue through the open-L1 hand-off override
    before returning any requeue-producing outcome — catching the
    publish-timing race where a follow-on L1 is filed but its outcome has
    not yet landed on the channel. ``_mark_blocked`` itself is untouched —
    it still branches once on whatever this method returns.
    """

    @staticmethod
    def _workflow(
        tmp_path: Path, *outcomes: StewardOutcome, status: str = 'blocked',
    ) -> tuple[TaskWorkflow, EscalationQueue]:
        wf = _make_workflow(tmp_path=tmp_path)
        wf.config.steward_completion_timeout = 5.0
        wf._steward_outcome_channel = asyncio.Queue()
        for n, outcome in enumerate(outcomes, start=1):
            wf._steward_outcome_channel.put_nowait(
                PublishedStewardOutcome(f'esc-{n}', outcome),
            )
        wf.scheduler.get_status = AsyncMock(return_value=status)
        queue = EscalationQueue(tmp_path / 'queue')
        wf.escalation_queue = queue
        return wf, queue

    async def test_drains_multiple_outcomes_and_returns_most_severe(
        self, tmp_path: Path,
    ):
        """[StewardResolved, StewardReescalatedL1] queued together reduces
        to the more-severe StewardReescalatedL1 — draining both, not just
        the first ``get()``."""
        wf, _queue = self._workflow(
            tmp_path,
            StewardResolved(resolution_text='fixed it'),
            StewardReescalatedL1(esc_id='L1'),
        )

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardReescalatedL1(esc_id='L1')
        channel = wf._steward_outcome_channel
        assert channel is not None
        assert channel.empty(), (
            'both queued outcomes must be drained, not just the first'
        )

    async def test_open_l1_overrides_resolved_with_reescalated(
        self, tmp_path: Path,
    ):
        """A lone StewardResolved is overridden by an open L1 — the
        source-of-truth backstop for the publish-timing race."""
        wf, queue = self._workflow(tmp_path, StewardResolved(resolution_text='fixed it'))
        l1 = submit_l1(queue, wf.task_id, 'blocking', agent_role='steward')

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardReescalatedL1(esc_id=l1.id)

    async def test_no_open_l1_returns_resolved_unchanged(
        self, tmp_path: Path,
    ):
        """Without an open L1, a clean StewardResolved requeue is preserved
        unchanged — the override is conditional, not unconditional."""
        wf, _queue = self._workflow(tmp_path, StewardResolved(resolution_text='fixed it'))

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardResolved(resolution_text='fixed it')

    async def test_open_l1_gates_interrupted_with_wip_too(
        self, tmp_path: Path,
    ):
        """StewardInterrupted(wip=True) is also requeue-producing (task-2060
        resume-plan branch) and is likewise gated by an open L1 — not just
        StewardResolved."""
        wf, queue = self._workflow(
            tmp_path, StewardInterrupted('attempt_cap', wip_commits_present=True),
        )
        l1 = submit_l1(queue, wf.task_id, 'blocking', agent_role='steward')

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardReescalatedL1(esc_id=l1.id)

    async def test_terminal_status_still_wins_over_open_l1(
        self, tmp_path: Path,
    ):
        """Terminal precedence is unconditional: a steward-driven 'done'
        status overrides even when an L1 happens to be open."""
        wf, queue = self._workflow(
            tmp_path, StewardResolved(resolution_text='fixed it'), status='done',
        )
        submit_l1(queue, wf.task_id, 'blocking', agent_role='steward')

        outcome = await wf._await_steward_completion(escalation_id=None)

        assert outcome == StewardTerminalDecision(new_status=TaskStatus.DONE)


_ONE_COMMIT_SEED = RepoSeed(files=(('seed.txt', 'x'),), message='seed')


def _make_rebased_divergent_pair(path: Path) -> tuple[str, str]:
    """Build a repo whose two tips diverge topologically but share patch-ids.

    Returns ``(old_tip, new_tip)``: neither is an ancestor of the other, yet
    every commit in *new_tip* is already present in *old_tip* by patch-id --
    the rebase/cherry-pick rewrite ``resolve_divergent`` must classify as
    SUBSET.  Building it for real is what lets the DIVERGENT test drop its
    ``merge_queue._run`` patch: ``git cherry`` genuinely reports no '+' lines.
    """
    seed_repo(path, _ONE_COMMIT_SEED)
    env = {
        **os.environ,
        'GIT_AUTHOR_NAME': 'T', 'GIT_AUTHOR_EMAIL': 't@e',
        'GIT_COMMITTER_NAME': 'T', 'GIT_COMMITTER_EMAIL': 't@e',
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ['git', *args], cwd=path, env=env, check=True,
            capture_output=True, text=True,
        ).stdout.strip()

    base = git('rev-parse', 'HEAD')
    # Same change committed twice off the same base, under two different
    # messages: two distinct SHAs, one shared patch-id.
    for branch, message in (('old', 'add f'), ('new', 'add f (rebased)')):
        git('checkout', '-q', '-b', branch, base)
        (path / 'f.txt').write_text('X\n')
        git('add', 'f.txt')
        git('commit', '-q', '-m', message)
    return git('rev-parse', 'old'), git('rev-parse', 'new')


@pytest.mark.asyncio
class TestSetupWiresLanePlanSymlink:
    """`_setup_worktree_and_artifacts` single-sources plan.json: after setup,
    the lane copy `<worktree>/.task/plan.json` is a symlink into the durable
    meta-root plan.json (`_meta_root_for_worktree(worktree)/plan.json`). This
    drives the REAL method via the external-worktree branch (every other test
    fully mocks `_setup_worktree_and_artifacts`).
    """

    async def test_setup_creates_lane_plan_symlink_into_meta_root(
        self, tmp_path: Path,
    ):
        worktree = tmp_path / 'wt'
        seed_repo(worktree, _ONE_COMMIT_SEED)

        wf = _make_workflow(tmp_path=tmp_path)
        # External-worktree branch: pre-set worktree so create_worktree is
        # skipped and `git rev-parse HEAD` (+ _worktree_external=True) runs.
        wf.worktree = worktree
        wf.artifacts = None  # setup builds the real meta_root-backed instance

        # Non-terminal live status so the pre-empt guard passes; async stubs
        # for the claimant/heartbeat writes setup performs.
        wf.scheduler.get_status = AsyncMock(return_value='pending')
        wf.scheduler.set_task_status = AsyncMock()
        wf.scheduler.update_task = AsyncMock(return_value=True)
        wf.scheduler.set_task_claimant = AsyncMock()
        # Large heartbeat interval → the background loop sleeps (never fires
        # its MagicMock-scheduler write) until we cancel it in teardown.
        wf.config.claimant_heartbeat_interval_secs = 3600.0

        try:
            await wf._setup_worktree_and_artifacts('branch')

            lane_plan = worktree / '.task' / 'plan.json'
            assert lane_plan.is_symlink()
            expected_meta = _meta_root_for_worktree(worktree)
            assert lane_plan.resolve() == (expected_meta / 'plan.json').resolve()
            # It resolves under the durable meta-root sibling, not the worktree.
            assert str(expected_meta) in str(os.readlink(lane_plan))
        finally:
            hb = getattr(wf, '_claimant_heartbeat_task', None)
            if hb is not None:
                hb.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await hb


class TestUnionTrainScopeAlphaStrip:
    """_union_train_scope (task 2373) must route train-member module-lock
    derivation through ``module_charter.derive_modules`` so a directory-
    shaped entry in a member's ``metadata.files`` is stripped before
    coarsening — otherwise it would produce a subtree-wide prefix lock
    (the reify-3468 class ``derive_modules`` exists to prevent).
    """

    def test_dir_bearing_member_files_do_not_widen_to_subtree_lock(
        self, tmp_path: Path,
    ):
        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': []}  # empty tip scope: isolate the member fold
        # Passthrough stub: assert on the derived module KEYS fed into
        # _resolve_module_configs, not on ModuleConfig/for_module plumbing.
        wf._resolve_module_configs = lambda modules=None: modules  # type: ignore[method-assign,return-value]

        members = [
            {'metadata': {'files': [
                'crates',                         # depth-1 directory (no ext)
                'crates/reify-eval/src/lib.rs',   # file sibling under it
            ]}},
        ]

        union_files, union_modules = wf._union_train_scope(members)

        # The tip's own lock ('mod_a', from assignment.modules) is preserved,
        # plus the file sibling's depth-2 module key 'crates/reify-eval'. The
        # depth-1 directory entry 'crates' PREFIXES that module, so on the
        # un-migrated base files_to_modules would ALSO fold in a bare 'crates'
        # subtree-wide prefix lock (blocking every task under crates/).
        # derive_modules alpha-strips the directory entry before coarsening,
        # so 'crates' must be absent from the derived key set.
        assert union_modules == ['mod_a', 'crates/reify-eval']
        assert 'crates' not in union_modules
        # union_files (unaffected by the alpha strip — it only gates lock
        # derivation) still records the raw member files verbatim.
        assert union_files is not None
        assert 'crates' in union_files
        assert 'crates/reify-eval/src/lib.rs' in union_files

    def test_file_level_member_files_behaviour_preserved(self, tmp_path: Path):
        """Non-regression: an all-file-level metadata.files list derives the
        same module set as before the migration (no dirs to strip)."""
        wf = _make_workflow(tmp_path=tmp_path)
        wf.plan = {'files': []}
        wf._resolve_module_configs = lambda modules=None: modules  # type: ignore[method-assign,return-value]

        members = [
            {'metadata': {'files': ['crates/reify-compiler/src/foo.rs']}},
        ]

        _union_files, union_modules = wf._union_train_scope(members)

        assert union_modules == ['mod_a', 'crates/reify-compiler']
