"""Tests for ``TaskWorkflow._handle_already_done_report``.

The helper processes the architect's ``.task/already_done.json`` artifact:
validates the cited commit is reachable from main, then sets task status
to ``done`` with provenance.  Validation failures route to ``_mark_blocked``
without escalating to a human — they signal an architect mistake, not an
unworkable task.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from _orch_helpers import pydantic_spec
from _rewritten_landing_scene import CAPABILITY_FILE, RewrittenLandingScene
from _rewritten_landing_scene import scene as scene
from _workflow_helpers import _make_git_ops
from escalation.queue import EscalationQueue
from shared.task_transitions import outcome_allows_status

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import DeliveredChecksConfig, OrchestratorConfig
from orchestrator.delivered_checks import DeliveredCheckResult, DeliveredChecksBlock
from orchestrator.scheduler import SetTaskStatusRejected
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome, WorkflowState

pytestmark = pytest.mark.medium

_AD_COMMIT = 'abcdef1234' + '0' * 30
_UNLANDED_COMMIT = 'feedfacecafebeef' + '0' * 24


@dataclass
class _Fixture:
    wf: TaskWorkflow
    artifacts: TaskArtifacts
    set_task_status: AsyncMock
    is_ancestor_checked: AsyncMock
    get_main_sha: AsyncMock


def _make(
    *,
    worktree: Path,
    project_root: Path,
    task_id: str = '50',
    commit_on_main: bool | None = True,
    main_sha: str = 'mainsha123',
    declared_files: tuple[str, ...] = ('helpers/foo.py',),
    commit_files: tuple[str, ...] = ('helpers/foo.py',),
    net_diff_empty: bool | None = False,
) -> _Fixture:
    """A workflow whose architect report will be judged against git stubs.

    ``declared_files`` is the task's ``metadata.files``; ``commit_files`` is
    what the reported commit's own diff touches; ``net_diff_empty`` is the
    patch-id no-op guard's answer for the reported commit's own change.  The
    defaults describe a corroborated claim — the commit touches the one file
    the task declares and changes something.  Line survival is stubbed to
    reject, so a test that still reached it would hold rather than pass.
    """
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {
        'id': task_id, 'title': 'T', 'description': 'd',
        'metadata': {'files': list(declared_files)},
    }
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.max_review_cycles = 2
    config.max_amendment_rounds = 1
    config.lock_depth = 2
    config.steward_completion_timeout = 300.0
    config.claimant_heartbeat_interval_secs = 60.0
    config.project_root = project_root
    config.git.branch_prefix = 'task/'

    set_task_status = AsyncMock()
    scheduler = MagicMock()
    scheduler.set_task_status = set_task_status
    # Fix 1: workflow refreshes metadata.files via update_task before
    # set_task_status('done').  Stub as AsyncMock so the await succeeds.
    scheduler.update_task = AsyncMock(return_value=True)
    # _setup_worktree_and_artifacts now reads live status at dispatch before
    # claiming 'in-progress' (commit 57e25f1260); None → non-terminal → proceed.
    scheduler.get_status = AsyncMock(return_value=None)

    # Stage 1: workflow now calls scheduler.mark_done — wire the helper
    # to forward into set_task_status so existing assertions still observe
    # the (task_id, 'done', done_provenance=...) call shape.
    async def _fake_mark_done(tid, *, kind, sha, note=None):
        provenance: dict = {'kind': kind, 'commit': sha}
        if note is not None:
            provenance['note'] = note
        await set_task_status(tid, 'done', done_provenance=provenance)
    scheduler.mark_done = AsyncMock(side_effect=_fake_mark_done)

    is_ancestor_checked = AsyncMock(return_value=commit_on_main)
    get_main_sha = AsyncMock(return_value=main_sha)
    git_ops = MagicMock()
    git_ops.is_ancestor_checked = is_ancestor_checked
    git_ops.get_main_sha = get_main_sha
    git_ops.get_merge_commit_diff_files = AsyncMock(
        return_value=(list(commit_files), None),
    )
    git_ops.net_diff_is_empty = AsyncMock(return_value=net_diff_empty)
    git_ops.commit_effect_present_in_main = AsyncMock(return_value=False)

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
    )

    worktree.mkdir(parents=True, exist_ok=True)
    artifacts = TaskArtifacts(worktree)
    artifacts.init(task_id, 'T', 'd', base_commit='oldbase')
    wf.artifacts = artifacts
    wf.worktree = worktree

    return _Fixture(
        wf=wf, artifacts=artifacts,
        set_task_status=set_task_status,
        is_ancestor_checked=is_ancestor_checked,
        get_main_sha=get_main_sha,
    )


@pytest.mark.asyncio
async def test_valid_commit_sets_done_with_provenance(tmp_path: Path):
    f = _make(
        worktree=tmp_path / 'wt',
        project_root=tmp_path / 'proj',
        commit_on_main=True,
    )
    f.artifacts.write_already_done(
        commit=_AD_COMMIT,
        evidence='helpers.foo on main at task 42',
    )

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.DONE
    assert f.wf.state == WorkflowState.DONE
    f.set_task_status.assert_awaited_once()
    args, kwargs = f.set_task_status.await_args
    assert args[0] == '50'
    assert args[1] == 'done'
    provenance = kwargs['done_provenance']
    # 2026-04-27 hardening: kind discriminator added; verified_by/evidence
    # folded into the structured note field so the schema accepts the call.
    assert provenance['kind'] == 'found_on_main'
    assert provenance['commit'] == _AD_COMMIT
    assert 'architect' in provenance['note']
    assert 'helpers.foo on main at task 42' in provenance['note']
    # Artifact cleared so a re-run doesn't see a stale report.
    assert f.artifacts.read_already_done() is None
    # The first is_ancestor_checked await is the workflow's (commit, main_sha)
    # main-membership check; the producer then re-checks against the main ref.
    assert f.is_ancestor_checked.await_args_list[0] == call(_AD_COMMIT, 'mainsha123')


@pytest.mark.asyncio
async def test_commit_not_on_main_blocks_without_l1(tmp_path: Path):
    f = _make(
        worktree=tmp_path / 'wt',
        project_root=tmp_path / 'proj',
        commit_on_main=False,
    )
    f.artifacts.write_already_done(_UNLANDED_COMMIT, 'evidence text')

    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    f.wf._mark_blocked = mark_blocked  # type: ignore[method-assign]

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    assert mark_blocked.await_args is not None
    args, kwargs = mark_blocked.await_args
    assert args[0] == (
        f'Architect reported task already done at {_UNLANDED_COMMIT[:12]} '
        f'but commit is not reachable from main'
    )
    # Validation failure must NOT escalate to human — this is an architect bug.
    assert kwargs.get('escalate_to_human') is not True
    # Status NOT set to done.
    f.set_task_status.assert_not_called()
    # Artifact cleared even on validation failure (don't loop on stale report).
    assert f.artifacts.read_already_done() is None


@pytest.mark.asyncio
async def test_missing_commit_blocks(tmp_path: Path):
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    # Write artifact directly without commit field.
    f.artifacts.artifact_path('already_done.json').write_text(
        '{"evidence": "I forgot the commit"}\n'
    )
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    f.wf._mark_blocked = mark_blocked  # type: ignore[method-assign]

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    assert mark_blocked.await_args is not None
    args, kwargs = mark_blocked.await_args
    assert 'malformed' in args[0].lower()
    assert kwargs.get('escalate_to_human') is not True
    f.set_task_status.assert_not_called()
    f.is_ancestor_checked.assert_not_called()
    assert f.artifacts.read_already_done() is None


@pytest.mark.asyncio
async def test_empty_commit_string_blocks(tmp_path: Path):
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_already_done(commit='   ', evidence='blank')
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    f.wf._mark_blocked = mark_blocked  # type: ignore[method-assign]

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    f.set_task_status.assert_not_called()
    f.is_ancestor_checked.assert_not_called()


@pytest.mark.asyncio
async def test_an_unanswerable_reachability_probe_is_not_reported_as_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """A git error on ``merge-base --is-ancestor`` answers nothing about the
    commit, so the block says reachability was never established instead of
    claiming the commit is not on main, and names both usual causes without
    asserting either."""
    f = _make(
        worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
        commit_on_main=None,
    )
    f.artifacts.write_already_done(commit=_AD_COMMIT, evidence='evidence text')
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    monkeypatch.setattr(f.wf, '_mark_blocked', mark_blocked)

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    assert mark_blocked.await_args is not None
    args, kwargs = mark_blocked.await_args
    assert 'not reachable' not in args[0]
    assert 'could not answer' in args[0]
    assert 'not a commit in this repository' in args[0]
    assert 'git failure' in args[0]
    assert _AD_COMMIT[:12] in args[0]
    assert _AD_COMMIT in kwargs['detail']
    assert 'mainsha123' in kwargs['detail']
    assert kwargs.get('escalate_to_human') is not True
    f.set_task_status.assert_not_called()
    assert f.artifacts.read_already_done() is None


_ESC_4331_SPECIMEN = 'fafc76cd5d9b4a3e50186d011c77351827693209d'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'commit', [_ESC_4331_SPECIMEN, 'fafc76cd5d9a', 'HEAD~1'],
    ids=['41_chars', 'short_hash', 'not_hex'],
)
async def test_a_commit_that_is_not_a_full_sha_is_reported_as_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str,
):
    """A value that is not a full commit sha is the report's own fault, so it
    is named as malformed; git never sees it, and nothing is said about main
    (esc-4331's 41-character sha was misreported as "not reachable")."""
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_already_done(commit=commit, evidence='evidence text')
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    monkeypatch.setattr(f.wf, '_mark_blocked', mark_blocked)

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    assert mark_blocked.await_args is not None
    args, kwargs = mark_blocked.await_args
    assert 'malformed' in args[0]
    assert commit in args[0]
    assert 'reachable' not in args[0]
    f.is_ancestor_checked.assert_not_called()
    assert kwargs.get('escalate_to_human') is not True
    f.set_task_status.assert_not_called()
    assert f.artifacts.read_already_done() is None


@pytest.mark.asyncio
async def test_run_short_circuits_on_architect_already_done(tmp_path: Path):
    """``run()`` returns DONE without enqueuing a merge when ``_plan`` returns DONE.

    Regression for the 2026-05-04 know-live incident: a deleted DONE
    early-return at workflow.run() let the workflow proceed to
    EXECUTE/VERIFY/MERGE after _handle_already_done_report set the task
    done.  The orphaned merge then halted the queue with no escalation
    owner.
    """
    import asyncio

    f = _make(
        worktree=tmp_path / 'wt',
        project_root=tmp_path / 'proj',
        commit_on_main=True,
    )

    # Stub _plan to return DONE — simulates _handle_already_done_report's
    # success path running inside _plan().
    f.wf._plan = AsyncMock(return_value=WorkflowOutcome.DONE)
    # If EXECUTE were entered, this would raise loudly.
    f.wf._execute_iterations = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError(
            'EXECUTE must not run when _plan returns DONE',
        ),
    )
    # Wire a merge queue and assert nothing gets enqueued.
    merge_queue: asyncio.Queue = asyncio.Queue()
    f.wf.merge_queue = merge_queue
    # _recover_if_already_merged returns None — let the run() proceed to PLAN.
    f.wf._recover_if_already_merged = AsyncMock(  # type: ignore[method-assign]
        return_value=None,
    )
    # _check_branch_on_main: bypass the post-PLAN ghost-loop guard.
    f.wf._check_branch_on_main = AsyncMock(  # type: ignore[method-assign]
        return_value=None,
    )

    outcome = (await f.wf.run()).outcome

    assert outcome == WorkflowOutcome.DONE
    f.wf._execute_iterations.assert_not_called()
    assert merge_queue.empty(), (
        'No merge request must be enqueued when _plan returns DONE'
    )


@pytest.mark.asyncio
async def test_run_short_circuits_on_plan_escalated(tmp_path: Path):
    """``run()`` returns ESCALATED without entering the post-PLAN ghost-loop guard.

    Regression for the 2026-05-06 task 2911 incident: when ``_plan`` →
    ``_mark_blocked`` returns ESCALATED (architect blew its budget, steward
    timed out, L1 escalation filed), the post-_plan switch in run() didn't
    match ESCALATED and let control fall through to the ghost-loop guard,
    which mistook architect scratch in the worktree for "prior merge
    survived" and tried to flip the task to done.

    This test sets up the conditions that *would* cause the fall-through to
    misfire — branch already on main + uncommitted scratch in worktree —
    and proves the early-return in run() ignores both.

    Mirrors fix 9760ba74bf for the DONE case (same shape, different outcome).
    """
    import asyncio

    f = _make(
        worktree=tmp_path / 'wt',
        project_root=tmp_path / 'proj',
        commit_on_main=True,
    )

    # Stub _plan to return ESCALATED — simulates _mark_blocked's L1-handoff path.
    f.wf._plan = AsyncMock(return_value=WorkflowOutcome.ESCALATED)
    # If EXECUTE were entered, this would raise loudly.
    f.wf._execute_iterations = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError(
            'EXECUTE must not run when _plan returns ESCALATED',
        ),
    )
    # Wire a merge queue and assert nothing gets enqueued.
    merge_queue: asyncio.Queue = asyncio.Queue()
    f.wf.merge_queue = merge_queue
    # _recover_if_already_merged returns None — let run() proceed to PLAN.
    f.wf._recover_if_already_merged = AsyncMock(  # type: ignore[method-assign]
        return_value=None,
    )
    # Set up the ghost-loop guard's preconditions DELIBERATELY so it would
    # misfire if we reached it: branch HEAD genuinely on main + scratch in
    # the worktree.  Fix 1's job is to return ESCALATED before this code
    # runs at all — so we assert these stubs were NOT consulted.
    check_branch = AsyncMock(return_value=('wthead12', 'mainsha123'))
    f.wf._check_branch_on_main = check_branch  # type: ignore[method-assign]
    f.wf.git_ops.has_uncommitted_work = AsyncMock(return_value=True)

    outcome = (await f.wf.run()).outcome

    assert outcome == WorkflowOutcome.ESCALATED
    f.wf._execute_iterations.assert_not_called()
    assert merge_queue.empty(), (
        'No merge request must be enqueued when _plan returns ESCALATED'
    )
    # Critical: the post-PLAN ghost-loop guard MUST NOT have been reached.
    # If it had, _check_branch_on_main would have been awaited (and the
    # truthy return would have set already_on_main=True; combined with
    # has_uncommitted_work=True, the buggy code would have logged "prior
    # merge survived" and tried to flip status to done).
    check_branch.assert_not_called()
    f.wf.git_ops.has_uncommitted_work.assert_not_called()
    # And status must NOT have been flipped to done.
    set_done_calls = [
        c for c in f.set_task_status.await_args_list
        if len(c.args) >= 2 and c.args[1] == 'done'
    ]
    assert not set_done_calls, (
        'Task status must not be flipped to done when _plan returns ESCALATED'
    )


# ---------------------------------------------------------------------------
# TestHandleAlreadyDoneReportDeliveredChecksGuard (task 3057 — step-7 RED /
# step-8 GREEN)
#
# Seam 5 of the eleven attribution-shaped mark-done seams, and the likeliest
# producer of the live misattributions this task closes.
#
# Today this path validates ONLY `git merge-base --is-ancestor commit main`.
# It never checks that THIS task's declared capability is present — so an
# architect calling report_task_already_done(commit=...) produces a
# found_on_main stamp for any commit that merely EXISTS on main. That is the
# audited misattribution shape verbatim, and because it is LLM-driven rather
# than git-driven it is the least self-correcting of all eleven seams.
# ---------------------------------------------------------------------------

_AD_GATE_TARGET = 'orchestrator.workflow.gate_mark_done_on_delivered_checks'
_RUN_CHECK_TARGET = 'orchestrator.delivered_checks.run_delivered_check'
_AD_MAIN_SHA = 'mainsha123'
_AD_DC_CHECK = {
    'name': 'cap-x', 'kind': 'grep', 'pattern': 'SomePattern', 'expect': 'present',
}


def _arm_already_done_fixture(
    tmp_path: Path, *, metadata: dict | None = None, enabled: bool = True,
    commit_on_main: bool | None = True,
) -> _Fixture:
    """`_make` plus a live ``delivered_checks`` config and a staged report.

    The default task declares the file its reported commit touches, so the
    claim is attributed and these tests reach the capability half.
    """
    f = _make(
        worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
        commit_on_main=commit_on_main, main_sha=_AD_MAIN_SHA,
    )
    f.wf.task['metadata'] = (
        {'files': ['helpers/foo.py'], 'delivered_checks': [_AD_DC_CHECK]}
        if metadata is None else metadata
    )
    f.wf.config.delivered_checks = DeliveredChecksConfig(
        enabled=enabled, check_timeout_secs=7.5,
    )
    f.wf._reconcile_metadata_files_for_done = AsyncMock()  # type: ignore[method-assign]
    f.artifacts.write_already_done(
        commit=_AD_COMMIT, evidence='helpers.foo on main at task 42',
    )
    return f


@pytest.mark.asyncio
class TestHandleAlreadyDoneReportDeliveredChecksGuard:
    """The delivered-capability guard on the architect's already-done claim.

    ``is_ancestor_checked`` proves only that the cited commit EXISTS on main — never
    that THIS task's declared capability is present in it.
    ``metadata.delivered_checks``, when declared, is the second,
    capability-level half of that validation.
    """

    # --- row 1: hollow-done regression / FAILED ---------------------------

    async def test_failed_block_blocks_instead_of_stamping(self, tmp_path: Path):
        """No stamp; routes to the EXISTING non-escalating ``_mark_blocked``
        arm (the same one the unreachable-commit case uses), naming the failed
        check and the main SHA so an operator can see WHY the architect's
        claim was refused."""
        f = _arm_already_done_fixture(tmp_path)
        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        f.wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
        guard = AsyncMock(return_value=DeliveredChecksBlock(
            reason='failed', main_sha=_AD_MAIN_SHA, failed_check=_AD_DC_CHECK,
        ))

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
        assert f.wf.state != WorkflowState.DONE
        # The artifact is cleared BEFORE validation, so a refused claim can
        # never be re-read into a loop.
        assert f.artifacts.read_already_done() is None

        mark_blocked.assert_awaited_once()
        assert mark_blocked.await_args is not None
        args, kwargs = mark_blocked.await_args
        # Deliberately NOT escalate_to_human: like the unreachable-commit
        # case, this is an architect mistake a steward retry can resolve.
        assert kwargs.get('escalate_to_human') is not True
        blob = f'{args[0]}\n{kwargs.get("detail", "")}'
        assert 'cap-x' in blob
        assert _AD_MAIN_SHA in blob
        assert 'failed' in blob

    # --- row 2: all_delivered -> byte-identical stamp ----------------------

    async def test_all_delivered_stamps_exactly_as_today(self, tmp_path: Path):
        f = _arm_already_done_fixture(tmp_path)
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        assert f.wf.state == WorkflowState.DONE
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.args[0] == '50'
        kwargs = mark_done.await_args.kwargs
        assert kwargs['kind'] == 'found_on_main'
        assert kwargs['sha'] == _AD_COMMIT
        assert kwargs['note'].startswith('architect-reported task already on main')

    # --- row 3: no delivered_checks -> unchanged, but still DELEGATED -----

    async def test_check_less_task_that_declares_files_delegates_and_stamps(
        self, tmp_path: Path,
    ):
        """The common case — a task declaring files its reported commit
        touches — MUST NOT regress: it still reaches the guard and stamps."""
        f = _arm_already_done_fixture(
            tmp_path, metadata={'files': ['helpers/foo.py']},
        )
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_awaited_once()
        guard.assert_awaited_once()
        assert guard.await_args is not None
        assert guard.await_args.args[1] == f.wf.task['metadata']

    async def test_check_less_file_less_task_never_reaches_the_guard(
        self, tmp_path: Path,
    ):
        """Nothing declared means nothing to corroborate the claim with — it
        is refused before the capability half runs (task 4704)."""
        f = _arm_already_done_fixture(tmp_path, metadata={})
        f.wf.config.unblock_auto.enabled = False
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        guard.assert_not_awaited()
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()

    # --- rows 4 & 5: fail-safe blocks also produce a VISIBLE blocked task --

    @pytest.mark.parametrize('reason', ['errored', 'main_sha_unresolved'])
    async def test_fail_safe_blocks_also_block_the_claim(
        self, tmp_path: Path, reason: str,
    ):
        """Unlike the sweep seams there is NO periodic retry here — the
        artifact was already consumed. So withholding must produce a VISIBLE
        blocked task rather than a silent no-op that strands the claim."""
        f = _arm_already_done_fixture(tmp_path)
        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        f.wf._mark_blocked = mark_blocked  # type: ignore[method-assign]
        guard = AsyncMock(return_value=DeliveredChecksBlock(
            reason=reason,  # type: ignore[arg-type]
        ))

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
        assert f.wf.state != WorkflowState.DONE
        mark_blocked.assert_awaited_once()
        assert mark_blocked.await_args is not None
        assert mark_blocked.await_args.kwargs.get('escalate_to_human') is not True

    # --- row 6: kill switch is FORWARDED, never re-implemented -------------

    async def test_kill_switch_is_forwarded_not_short_circuited(
        self, tmp_path: Path,
    ):
        f = _arm_already_done_fixture(tmp_path, enabled=False)
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        guard.assert_awaited_once()
        assert guard.await_args is not None
        assert guard.await_args.kwargs['enabled'] is False

    async def test_kill_switch_with_real_helper_stamps_as_today(
        self, tmp_path: Path,
    ):
        f = _arm_already_done_fixture(tmp_path, enabled=False)

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_awaited_once()

    # --- ordering: already-blocked paths pay for no check work -------------

    async def test_malformed_commit_never_reaches_the_guard(self, tmp_path: Path):
        """The empty-commit check keeps its own block message and costs
        nothing extra."""
        f = _arm_already_done_fixture(tmp_path)
        f.artifacts.write_already_done(commit='   ', evidence='blank')
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        guard.assert_not_awaited()
        f.get_main_sha.assert_not_awaited()

    async def test_unreachable_commit_never_reaches_the_guard(self, tmp_path: Path):
        """A commit not on main is already refused — the guard must not pay
        for a git-grep on a claim being rejected anyway, and that arm must
        keep its existing block message."""
        f = _arm_already_done_fixture(tmp_path, commit_on_main=False)
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        guard.assert_not_awaited()
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()

    # --- plumbing: ONE main-SHA resolution, shared by both halves ----------

    async def test_reuses_the_already_resolved_main_sha(self, tmp_path: Path):
        """The reachability check and the capability check must audit the
        SAME main — a gate that resolved main twice could accept a claim
        against one main and reject it against another, which is
        self-inconsistent rather than merely wasteful."""
        f = _arm_already_done_fixture(tmp_path)
        guard = AsyncMock(return_value=None)

        with patch(_AD_GATE_TARGET, guard):
            await f.wf._handle_already_done_report()

        f.get_main_sha.assert_awaited_once()
        assert guard.await_args is not None
        kwargs = guard.await_args.kwargs
        assert kwargs['main_sha'] == _AD_MAIN_SHA
        assert kwargs['project_root'] == str(f.wf.config.project_root)
        assert kwargs['project_root'] != str(f.wf.worktree)
        assert kwargs['check_timeout_secs'] == 7.5
        assert guard.await_args.args[0] == f.wf.task_id


# ---------------------------------------------------------------------------
# TestHandleAlreadyDoneReportAttribution (task 4704)
#
# Reachability proves the cited commit EXISTS on main; it never proved the
# commit is THIS task's work.  The report is now corroborated against the
# task's own declared metadata.files / delivered_checks
# (validate_reported_landing).  An uncorroborated report is held BLOCKED
# behind exactly one provenance_unattributed L1 instead of being stamped.
# Every test runs the REAL _mark_blocked against a real EscalationQueue, so a
# hold is observed as the escalation and status it actually produces.
# ---------------------------------------------------------------------------


def _arm_queue(f: _Fixture, tmp_path: Path) -> EscalationQueue:
    """A real escalation queue, and no fire-and-forget dry-run investigation."""
    f.wf.escalation_queue = EscalationQueue(tmp_path / 'escalations')
    f.wf.config.unblock_auto.enabled = False
    return f.wf.escalation_queue


def _status_writes(f: _Fixture) -> list[tuple[str, str]]:
    return [
        (c.args[0], c.args[1]) for c in f.set_task_status.await_args_list
        if len(c.args) >= 2
    ]


async def _made_true_by_the_report(check, *, project_root, ref='main', runner=None):
    """A declared check false before the reported commit and true at it and at main."""
    return (
        DeliveredCheckResult.FAILED if ref == f'{_AD_COMMIT}^1'
        else DeliveredCheckResult.DELIVERED
    )


def _assert_held_behind_one_provenance_l1(
    f: _Fixture, queue: EscalationQueue, outcome: WorkflowOutcome,
):
    assert outcome == WorkflowOutcome.BLOCKED
    cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
    assert ('50', 'done') not in _status_writes(f)
    assert ('50', 'blocked') in _status_writes(f)
    everything = queue.get_by_task('50')
    assert len(everything) == 1, [(e.level, e.category) for e in everything]
    (esc,) = queue.get_by_task('50', status='pending')
    assert esc.level == 1
    assert esc.category == 'provenance_unattributed'
    assert esc.citation_sha == _AD_COMMIT
    assert esc.agent_role == 'orchestrator-workflow'
    assert esc.filing_claimant_run_id == f.wf._filing_claimant_run_id
    return esc


@pytest.mark.asyncio
class TestHandleAlreadyDoneReportAttribution:

    def _report(self, f: _Fixture) -> None:
        f.artifacts.write_already_done(
            commit=_AD_COMMIT, evidence='helpers.foo on main at task 42',
        )

    async def test_nothing_declared_holds_instead_of_stamping(self, tmp_path: Path):
        """THE RED: a task declaring neither files nor checks used to be
        stamped done on the architect's word alone."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        f.wf.task['metadata'] = {'files': [], 'delivered_checks': []}
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_attribution' in esc.summary
        assert f.artifacts.read_already_done() is None

    async def test_declared_files_the_commit_never_touched_hold(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
            commit_files=('other/bar.py',),
        )
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_attribution' in esc.summary

    async def test_declared_files_in_the_commits_diff_stamp_done(self, tmp_path: Path):
        """POSITIVE CONTROL: the commit's own diff carries the declared file."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        kwargs = mark_done.await_args.kwargs
        assert kwargs['kind'] == 'found_on_main'
        assert kwargs['sha'] == _AD_COMMIT
        assert kwargs['note'].startswith('architect-reported task already on main')
        assert queue.get_by_task('50') == []

    async def test_stamp_keeps_the_declared_files(self, tmp_path: Path):
        """The architect stamp runs with no ``_merge_sha``, so the merge diff is
        uncomputable: the declared scope must survive the stamp rather than be
        blanked to ``[]`` (task 3113)."""
        declared = ['helpers/foo.py', 'helpers/bar.py']
        f = _make(
            worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
            declared_files=tuple(declared), commit_files=tuple(declared),
        )
        update_task = AsyncMock(return_value=True)
        f.wf.scheduler.update_task = update_task
        f.wf.scheduler.get_task = AsyncMock(
            return_value={'id': '50', 'metadata': {'files': list(declared)}},
        )
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_awaited_once()
        assert update_task.await_args is not None
        assert update_task.await_args.args[1]['files'] == declared
        assert f.wf.task['metadata']['files'] == declared
        assert queue.get_by_task('50') == []

    async def test_no_queue_still_holds_and_never_stamps(self, tmp_path: Path):
        """Nothing to file into: the existing non-escalating block still runs,
        so the task is held visibly rather than stamped or dropped."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        f.wf.task['metadata'] = {}
        f.wf.escalation_queue = None
        f.wf.config.unblock_auto.enabled = False
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
        assert ('50', 'done') not in _status_writes(f)
        assert ('50', 'blocked') in _status_writes(f)

    async def test_attributed_claim_that_is_a_no_op_holds(self, tmp_path: Path):
        f = _make(
            worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
            net_diff_empty=True,
        )
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_op_landing' in esc.summary

    async def test_an_attributed_claim_the_landing_check_refused_is_not_called_unattributed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Declared files attributed the commit; the patch-id check refused it."""
        f = _make(
            worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
            net_diff_empty=True,
        )
        mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
        monkeypatch.setattr(f.wf, '_mark_blocked', mark_blocked)
        self._report(f)

        await f.wf._handle_already_done_report()

        assert mark_blocked.await_args is not None
        block_reason = mark_blocked.await_args.args[0]
        assert 'no_op_landing' in block_reason
        assert 'attributed' not in block_reason

    async def test_a_reported_landing_whose_lines_were_rewritten_stamps_done_with_no_l1(
        self, tmp_path: Path, scene: RewrittenLandingScene,
    ):
        """Real git: main later rewrote 6 of the reported commit's 30 lines."""
        f = _make(worktree=tmp_path / 'wt', project_root=scene.root)
        git_ops = _make_git_ops(scene.root)
        f.wf.git_ops = git_ops
        f.wf.config.project_root = scene.root
        f.wf.task['metadata'] = {'files': [CAPABILITY_FILE]}
        queue = _arm_queue(f, tmp_path)
        f.artifacts.write_already_done(
            commit=scene.work, evidence='pkg/cap.py on main since the task/42 merge',
        )
        survival = await git_ops.describe_commit_effect_in_main(scene.work)
        assert survival.aggregate_survival is not None
        assert survival.aggregate_survival < 0.98

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.kwargs['kind'] == 'found_on_main'
        assert mark_done.await_args.kwargs['sha'] == scene.work
        assert queue.get_by_task('50') == []

    def _checks_only(self, f: _Fixture, *, enabled: bool) -> None:
        f.wf.task['metadata'] = {'delivered_checks': [_AD_DC_CHECK]}
        f.wf.config.delivered_checks = DeliveredChecksConfig(enabled=enabled)

    async def test_checks_only_claim_the_commit_made_true_stamps(self, tmp_path: Path):
        """A check false before the reported commit and true at it and at main
        attributes the claim; the mark-done gate is stubbed to isolate that."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        self._checks_only(f, enabled=True)
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        with (
            patch(_RUN_CHECK_TARGET, _made_true_by_the_report),
            patch(_AD_GATE_TARGET, AsyncMock(return_value=None)),
        ):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.kwargs['sha'] == _AD_COMMIT
        note = mark_done.await_args.kwargs['note']
        assert note.startswith('architect-reported task already on main')
        assert 'attributed by the delivered-checks differential' in note
        assert 'cap-x' in note
        assert 'accepted by the delivered-checks differential' not in note
        assert 'survive' not in note
        assert queue.get_by_task('50') == []

    async def test_a_files_attributed_claim_runs_no_differential_and_stamps_without_a_rescue_note(
        self, tmp_path: Path,
    ):
        """Declared files attribute the commit, so its declared checks are never
        run: the differential only attributes a checks-only claim, and the
        patch-id check accepts this one on its own.  The mark-done gate is
        stubbed, so any awaited check run would be the differential's."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        f.wf.task['metadata'] = {
            'files': ['helpers/foo.py'], 'delivered_checks': [_AD_DC_CHECK],
        }
        f.wf.config.delivered_checks = DeliveredChecksConfig(enabled=True)
        queue = _arm_queue(f, tmp_path)
        self._report(f)
        run_check = AsyncMock(side_effect=_made_true_by_the_report)

        with (
            patch(_RUN_CHECK_TARGET, run_check),
            patch(_AD_GATE_TARGET, AsyncMock(return_value=None)),
        ):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        run_check.assert_not_awaited()
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        note = mark_done.await_args.kwargs['note']
        assert note.startswith('architect-reported task already on main')
        assert 'delivered-checks differential' not in note
        assert queue.get_by_task('50') == []

    async def test_checks_only_claim_with_the_kill_switch_off_holds(
        self, tmp_path: Path,
    ):
        """``delivered_checks.enabled=False`` leaves a checks-only task nothing
        to corroborate the report with, so it is held rather than stamped on
        the patch-id check alone — and no declared check runs."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        self._checks_only(f, enabled=False)
        queue = _arm_queue(f, tmp_path)
        self._report(f)
        run_check = AsyncMock(return_value=DeliveredCheckResult.DELIVERED)

        with patch(_RUN_CHECK_TARGET, run_check):
            outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_attribution' in esc.summary
        run_check.assert_not_awaited()

    async def test_unreadable_commit_diff_blocks_without_a_provenance_l1(
        self, tmp_path: Path,
    ):
        """git failing to read the reported commit says nothing about the
        claim: a steward-retryable block, not a human attribution question."""
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        f.wf.git_ops.get_merge_commit_diff_files = AsyncMock(
            return_value=([], RuntimeError('bad object')),
        )
        queue = _arm_queue(f, tmp_path)
        self._report(f)

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
        assert ('50', 'blocked') in _status_writes(f)
        filed = queue.get_by_task('50')
        assert {e.category for e in filed} == {'task_failure'}
        assert any(e.level == 0 for e in filed), 'the steward-facing L0 is the retry route'


# ---------------------------------------------------------------------------
# TestHandleAlreadyDoneReportReviewParent (task 10446)
#
# A review-suggestion follow-up whose reported commit its spawning task's
# landing merge brought into main is stamped done, naming that landing in the
# note.  Any other commit, and any task no review spawned, is held exactly as
# before.  The merge marker and ancestry answers are armed on the fixture's
# MagicMock git_ops; the real-git rule is pinned in
# test_landing_evidence_review_parent.py.
# ---------------------------------------------------------------------------

_PARENT_MERGE = 'b53c046af4' + '1' * 30
_REVIEW_FOLLOWUP_METADATA = {'spawn_context': 'review_suggestions', 'spawned_from': '5494'}


def _arm_parent_landing(f: _Fixture, *, introduced: bool) -> AsyncMock:
    """Main carries task/5494's landing merge; it brought the reported commit in iff *introduced*."""
    answers = {
        (_AD_COMMIT, _AD_MAIN_SHA): True,
        (_AD_COMMIT, 'main'): True,
        (_AD_COMMIT, _PARENT_MERGE): True,
        (_AD_COMMIT, f'{_PARENT_MERGE}^1'): not introduced,
    }

    async def _is_ancestor(ancestor: str, descendant: str) -> bool:
        return answers[(ancestor, descendant)]

    f.wf.git_ops.is_ancestor_checked = AsyncMock(side_effect=_is_ancestor)
    find_marker = AsyncMock(return_value=_PARENT_MERGE)
    f.wf.git_ops.find_merge_marker_checked = find_marker
    return find_marker


@pytest.mark.asyncio
class TestHandleAlreadyDoneReportReviewParent:

    def _arrange(
        self, tmp_path: Path, *, metadata: dict, introduced: bool,
    ) -> tuple[_Fixture, EscalationQueue, AsyncMock]:
        f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
        f.wf.task['metadata'] = dict(metadata)
        find_marker = _arm_parent_landing(f, introduced=introduced)
        queue = _arm_queue(f, tmp_path)
        f.artifacts.write_already_done(
            commit=_AD_COMMIT, evidence='review amend on main at task 5494',
        )
        return f, queue, find_marker

    async def test_the_parent_landings_commit_stamps_done_naming_the_landing(
        self, tmp_path: Path,
    ):
        f, queue, find_marker = self._arrange(
            tmp_path, metadata=_REVIEW_FOLLOWUP_METADATA, introduced=True,
        )

        outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.DONE
        assert f.wf.state == WorkflowState.DONE
        assert queue.get_by_task('50') == []
        assert ('50', 'blocked') not in _status_writes(f)
        mark_done = cast(AsyncMock, f.wf.scheduler.mark_done)
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        kwargs = mark_done.await_args.kwargs
        assert kwargs['kind'] == 'found_on_main'
        assert kwargs['sha'] == _AD_COMMIT
        assert kwargs['note'].startswith('architect-reported task already on main')
        assert 'task/5494' in kwargs['note']
        assert _PARENT_MERGE[:12] in kwargs['note']
        find_marker.assert_awaited_once_with('task/5494')

    async def test_unconfirmed_checks_reach_the_parent_and_still_gate_the_stamp(
        self, tmp_path: Path,
    ):
        """Declared checks the differential cannot confirm do not stop the
        parent's landing attributing the commit, and still block the stamp when
        they are absent at main."""
        f, queue, find_marker = self._arrange(
            tmp_path,
            metadata={**_REVIEW_FOLLOWUP_METADATA, 'delivered_checks': [_AD_DC_CHECK]},
            introduced=True,
        )
        f.wf.config.delivered_checks = DeliveredChecksConfig(enabled=True)
        guard = AsyncMock(return_value=DeliveredChecksBlock(
            reason='failed', main_sha=_AD_MAIN_SHA, failed_check=_AD_DC_CHECK,
        ))

        with (
            patch(_RUN_CHECK_TARGET, AsyncMock(return_value=DeliveredCheckResult.DELIVERED)),
            patch(_AD_GATE_TARGET, guard),
        ):
            outcome = await f.wf._handle_already_done_report()

        assert outcome == WorkflowOutcome.BLOCKED
        cast(AsyncMock, f.wf.scheduler.mark_done).assert_not_awaited()
        find_marker.assert_awaited_once_with('task/5494')
        guard.assert_awaited_once()
        assert ('50', 'blocked') in _status_writes(f)
        filed = queue.get_by_task('50')
        assert filed
        assert {e.category for e in filed} == {'task_failure'}
        assert all('delivered_checks are not present on main' in e.summary for e in filed)
        assert any(e.level == 0 for e in filed), 'the steward-facing L0 is the retry route'

    async def test_a_commit_the_parent_landing_did_not_bring_in_holds(
        self, tmp_path: Path,
    ):
        f, queue, _ = self._arrange(
            tmp_path, metadata=_REVIEW_FOLLOWUP_METADATA, introduced=False,
        )

        outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_attribution' in esc.summary

    async def test_a_task_no_review_spawned_holds_without_asking_for_a_parent(
        self, tmp_path: Path,
    ):
        f, queue, find_marker = self._arrange(
            tmp_path,
            metadata={'spawn_context': 'agent_followup', 'spawned_from': '5494'},
            introduced=True,
        )

        outcome = await f.wf._handle_already_done_report()

        esc = _assert_held_behind_one_provenance_l1(f, queue, outcome)
        assert 'no_attribution' in esc.summary
        find_marker.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejected_mark_done_blocks_the_row_and_files_an_l1(tmp_path: Path):
    """A corroborated report whose done write the store refuses must block the
    row behind one L1, never report DONE over the row it could not write."""
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_already_done(
        commit=_AD_COMMIT, evidence='helpers.foo on main at task 42',
    )
    f.wf.scheduler.mark_done = AsyncMock(side_effect=SetTaskStatusRejected(
        task_id='50', error_code='pre_done_hook_rejected',
        raw='pre-done hook exited rc 125',
    ))
    queue = _arm_queue(f, tmp_path)

    outcome = await f.wf._handle_already_done_report()

    assert outcome == WorkflowOutcome.BLOCKED
    assert f.wf.state == WorkflowState.BLOCKED
    assert _status_writes(f)[-1] == ('50', 'blocked')
    assert len(queue.get_by_task('50', status='pending', level=1)) == 1
    assert outcome_allows_status(outcome, 'blocked')


# ---------------------------------------------------------------------------
# merge_phase forwarding (task 4614): the merge-gate narrowing pass routes the
# architect's already_done report here with merge_phase=True, and a refusal that
# dropped the flag would park the row while the caller believes it is retrying.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Refusal:
    arm: Callable[[Path, pytest.MonkeyPatch], _Fixture]
    reason_fragment: str
    handle: Callable[[TaskWorkflow], Awaitable[WorkflowOutcome]] = (
        lambda wf: wf._handle_already_done_report(merge_phase=True)
    )


def _refusal_malformed_report(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.artifact_path('already_done.json').write_text('{"evidence": "no commit"}\n')
    return f


def _refusal_malformed_unactionable_task(
    tmp_path: Path, _mp: pytest.MonkeyPatch,
) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.artifact_path('unactionable_task.json').write_text('{"evidence": "no reason"}\n')
    return f


def _refusal_malformed_false_premise(
    tmp_path: Path, _mp: pytest.MonkeyPatch,
) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.artifact_path('false_premise.json').write_text('{"evidence": "no premise"}\n')
    return f


def _refusal_malformed_sha(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_already_done(commit=_ESC_4331_SPECIMEN, evidence='e')
    return f


def _refusal_unreachable_commit(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(
        worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
        commit_on_main=False,
    )
    f.artifacts.write_already_done(commit=_AD_COMMIT, evidence='e')
    return f


def _refusal_reachability_unanswered(
    tmp_path: Path, _mp: pytest.MonkeyPatch,
) -> _Fixture:
    f = _make(
        worktree=tmp_path / 'wt', project_root=tmp_path / 'proj',
        commit_on_main=None,
    )
    f.artifacts.write_already_done(commit=_AD_COMMIT, evidence='e')
    return f


def _refusal_unattributed_hold(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.wf.task['metadata'] = {'files': [], 'delivered_checks': []}
    f.artifacts.write_already_done(commit=_AD_COMMIT, evidence='e')
    return f


def _refusal_delivered_checks_block(
    tmp_path: Path, mp: pytest.MonkeyPatch,
) -> _Fixture:
    f = _arm_already_done_fixture(tmp_path)
    block = DeliveredChecksBlock(
        reason='failed', main_sha=_AD_MAIN_SHA, failed_check=_AD_DC_CHECK,
    )
    mp.setattr(
        'orchestrator.workflow.gate_mark_done_on_delivered_checks',
        AsyncMock(return_value=block),
    )
    return f


def _refusal_rejected_mark_done(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_already_done(commit=_AD_COMMIT, evidence='e')
    f.wf.scheduler.mark_done = AsyncMock(side_effect=SetTaskStatusRejected(
        task_id='50', error_code='pre_done_hook_rejected', raw='rc 125',
    ))
    return f


_REFUSAL_ARMS = {
    'malformed_report': _Refusal(_refusal_malformed_report, 'malformed'),
    'malformed_sha': _Refusal(_refusal_malformed_sha, 'malformed'),
    'unreachable_commit': _Refusal(_refusal_unreachable_commit, 'not reachable'),
    'reachability_unanswered': _Refusal(
        _refusal_reachability_unanswered, 'could not answer',
    ),
    'unattributed_hold': _Refusal(_refusal_unattributed_hold, 'was not accepted'),
    'delivered_checks_block': _Refusal(
        _refusal_delivered_checks_block, 'delivered_checks are not present',
    ),
    'rejected_mark_done': _Refusal(_refusal_rejected_mark_done, 'already_done rejected'),
    'malformed_unactionable_task': _Refusal(
        _refusal_malformed_unactionable_task, 'malformed',
        lambda wf: wf._handle_unactionable_task_report(merge_phase=True),
    ),
    'malformed_false_premise': _Refusal(
        _refusal_malformed_false_premise, 'malformed',
        lambda wf: wf._handle_false_premise_report(merge_phase=True),
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'refusal', _REFUSAL_ARMS.values(), ids=_REFUSAL_ARMS.keys(),
)
async def test_merge_phase_is_forwarded_by_every_refusal_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: _Refusal,
):
    f = refusal.arm(tmp_path, monkeypatch)
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    monkeypatch.setattr(f.wf, '_mark_blocked', mark_blocked)

    outcome = await refusal.handle(f.wf)

    assert outcome == WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    assert mark_blocked.await_args is not None
    args, kwargs = mark_blocked.await_args
    assert refusal.reason_fragment in args[0]
    assert kwargs['merge_phase'] is True
