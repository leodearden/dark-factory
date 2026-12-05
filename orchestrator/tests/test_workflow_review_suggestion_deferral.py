"""Review suggestions are held until the reviewed task merges (task 8031).

Every review-loop exit defers its suggestions through
``TaskWorkflow._defer_review_suggestions``; suggestions no standalone task can
deliver are noted on the task instead of queued. These run against a real git
repository, because what is held depends on where git places a named commit.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _git_fixtures import seed_repo
from _info_l0_router_fixtures import assignment
from _orch_helpers import pydantic_spec
from _review_fixtures import review_aggregation, review_issue
from _review_loop_harness import review_loop_workflow
from _workflow_helpers import PLAN, AgentStub, FakeBriefing, FakeMcp
from _workflow_run import WorkflowRun
from escalation.queue import EscalationQueue
from shared.cli_invoke import AgentResult
from shared.testing_mcp_stub import StubMcpServer

from orchestrator.agents.review_briefing import ReviewBriefing
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps, GitQueryFailed
from orchestrator.review_suggestions.deferral import DeferredSuggestion, ReviewedTip
from orchestrator.review_suggestions.disposition import SuggestionDisposition
from orchestrator.review_suggestions.not_filed import (
    NOT_FILED_METADATA_KEY,
    NotFiledReason,
    UnfiledSuggestion,
)
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

pytestmark = pytest.mark.medium

BRANCH = 'task/42'


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        _git(repo, 'add', name)
    _git(repo, 'commit', '-q', '-m', message)
    return _git(repo, 'rev-parse', 'HEAD')


def _git_config() -> GitConfig:
    return GitConfig(
        main_branch='main', branch_prefix='task/', remote='origin',
        worktree_dir='.worktrees', push_after_advance=False,
    )


class _Scene:
    """A TaskWorkflow for task 42 whose worktree is a real repo on ``task/42``."""

    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo')
        _git(self.repo, 'config', 'user.email', 'test@test.com')
        _git(self.repo, 'config', 'user.name', 'Test')
        self.seed = _git(self.repo, 'rev-parse', 'main')
        _git(self.repo, 'checkout', '-q', '-b', BRANCH)
        self.c1 = _commit(self.repo, {'src/a.py': _numbered(20)}, 'add src/a.py')
        self.wf = _workflow(self.repo, tmp_path)

    async def defer(self, *suggestions: dict) -> SuggestionDisposition:
        return await self.wf._defer_review_suggestions(review_aggregation([], list(suggestions)))

    def merge_to_main(self) -> None:
        _git(self.repo, 'checkout', '-q', 'main')
        _git(self.repo, 'merge', '-q', '--no-ff', '--no-edit', BRANCH)
        _git(self.repo, 'checkout', '-q', BRANCH)

    def commit_on_main(self, files: dict[str, str], message: str) -> str:
        _git(self.repo, 'checkout', '-q', 'main')
        sha = _commit(self.repo, files, message)
        _git(self.repo, 'checkout', '-q', BRANCH)
        return sha

    def merge_main_into_branch(self) -> str:
        _git(self.repo, 'merge', '-q', '--no-edit', 'main')
        return _git(self.repo, 'rev-parse', 'HEAD')

    def rebase_onto_main(self) -> str:
        _git(self.repo, 'rebase', '-q', 'main')
        return _git(self.repo, 'rev-parse', 'HEAD')


def _numbered(count: int, *, changed: int | None = None) -> str:
    return ''.join(
        f'line {n} changed\n' if n == changed else f'line {n}\n' for n in range(1, count + 1)
    )


def _workflow(repo: Path, tmp_path: Path) -> TaskWorkflow:
    assignment = MagicMock()
    assignment.task_id = '42'
    assignment.task = {'id': '42', 'title': 'Test Task', 'description': 'desc'}
    config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.max_review_cycles = 2
    config.steward_completion_timeout = 300.0
    config.git.main_branch = 'main'
    mcp = MagicMock()
    mcp.url = 'http://mcp.invalid:8002'
    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=GitOps(_git_config(), repo),
        scheduler=MagicMock(),
        briefing=MagicMock(),
        mcp=mcp,
    )
    wf.worktree = repo
    (tmp_path / 'lane').mkdir()
    (tmp_path / 'task').mkdir()
    wf.artifacts = TaskArtifacts(repo, tmp_path / 'lane', tmp_path / 'task')
    wf.scheduler.update_task = AsyncMock(return_value=True)
    wf._post_submit_tasks = AsyncMock()
    return wf


@pytest.fixture
def scene(tmp_path: Path) -> _Scene:
    return _Scene(tmp_path)


def _located(location: str, *, tag: str = 'alpha', **extra: str) -> dict:
    return {**review_issue(tag), 'location': location, **extra}


def _queue(wf: TaskWorkflow) -> list[dict]:
    assert wf.artifacts is not None
    return wf.artifacts.read_deferred_suggestions()


def _noted(wf: TaskWorkflow) -> list:
    return wf.task.get('metadata', {}).get(NOT_FILED_METADATA_KEY, [])


@pytest.mark.asyncio
class TestDeferReviewSuggestions:
    async def test_a_code_suggestion_is_queued_with_the_head_it_was_raised_at(self, scene):
        suggestion = review_issue('alpha')

        disposition = await scene.defer(suggestion)

        assert disposition is SuggestionDisposition.DEFERRED
        scene.wf._post_submit_tasks.assert_not_awaited()
        assert _queue(scene.wf) == [DeferredSuggestion(suggestion, scene.c1).to_record()]

    async def test_a_suggestion_on_a_branch_commit_message_is_noted_not_queued(self, scene):
        suggestion = _located(f'commit {scene.c1[:7]}')

        disposition = await scene.defer(suggestion)

        note = UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE).note()
        assert disposition is SuggestionDisposition.NOT_FILED
        assert _queue(scene.wf) == []
        scene.wf.scheduler.update_task.assert_awaited_once_with(
            scene.wf.task_id, {NOT_FILED_METADATA_KEY: [note]}, append=True,
        )
        assert _noted(scene.wf) == [note]

    async def test_a_suggestion_on_a_commit_main_contains_is_dropped_outright(self, scene):
        suggestion = _located(f'commit {scene.seed[:7]} (message body)')

        disposition = await scene.defer(suggestion)

        assert disposition is SuggestionDisposition.NOT_FILED
        scene.wf.scheduler.update_task.assert_not_awaited()
        assert _queue(scene.wf) == []
        assert _noted(scene.wf) == []

    async def test_a_suggestion_on_an_edited_task_record_is_noted(self, scene):
        suggestion = _located(
            'task 117 record (details, Tests bullet)', location_kind='edited_task_record',
        )

        disposition = await scene.defer(suggestion)

        assert disposition is SuggestionDisposition.NOT_FILED
        assert [note['reason'] for note in _noted(scene.wf)] == ['edited_task_record']
        assert _queue(scene.wf) == []

    async def test_a_mixed_batch_queues_the_code_suggestion_and_notes_the_commit_one(self, scene):
        code = review_issue('code')
        commit = _located(f'commit {scene.c1[:7]}', tag='commit')

        disposition = await scene.defer(code, commit)

        assert disposition is SuggestionDisposition.DEFERRED
        assert _queue(scene.wf) == [DeferredSuggestion(code, scene.c1).to_record()]
        assert _noted(scene.wf) == [
            UnfiledSuggestion(commit, NotFiledReason.COMMIT_MESSAGE).note(),
        ]

    async def test_when_git_cannot_place_the_commit_the_suggestion_is_queued(self, scene):
        class _Unanswering:
            async def commits_named(self, tokens: Sequence[str]) -> dict[str, str]:
                raise GitQueryFailed('git could not answer')

        scene.wf.git_ops = _Unanswering()
        suggestion = _located(f'commit {scene.c1[:7]}')

        disposition = await scene.defer(suggestion)

        assert disposition is SuggestionDisposition.DEFERRED
        assert _queue(scene.wf) == [DeferredSuggestion(suggestion, scene.c1).to_record()]
        scene.wf.scheduler.update_task.assert_not_awaited()
        assert _noted(scene.wf) == []

    async def test_no_suggestions_is_none(self, scene):
        disposition = await scene.defer()

        assert disposition is SuggestionDisposition.NONE
        assert _queue(scene.wf) == []


class _FlushScene:
    """``task/42`` with C1 adding 20-line ``src/a.py`` and C2 changing line 5 only."""

    def __init__(self, scene: _Scene) -> None:
        self.scene = scene
        self.wf = scene.wf
        self.c1 = scene.c1
        self.c2 = _commit(scene.repo, {'src/a.py': _numbered(20, changed=5)}, 'change line 5')
        self.route = AsyncMock(return_value=SuggestionDisposition.CURATOR)
        self.wf._route_review_suggestions_to_curator = self.route

    def queue(self, *entries: DeferredSuggestion) -> None:
        assert self.wf.artifacts is not None
        self.wf.artifacts.append_deferred_suggestions([e.to_record() for e in entries])

    async def flush(self, reviewed: ReviewedTip | None = None) -> SuggestionDisposition:
        return await self.wf._route_deferred_review_suggestions(
            reviewed or ReviewedTip(self.c2, self.scene.seed),
        )

    def routed(self) -> list[dict]:
        self.route.assert_awaited_once()
        assert self.route.await_args is not None
        [aggregation] = self.route.await_args.args
        assert aggregation.has_blocking_issues is False
        return aggregation.suggestions


@pytest.fixture
def flush_scene(scene: _Scene) -> _FlushScene:
    return _FlushScene(scene)


@pytest.mark.asyncio
class TestRouteDeferredReviewSuggestions:
    async def test_a_line_the_later_commits_rewrote_is_noted_not_routed(self, flush_scene):
        suggestion = _located('src/a.py:5')
        flush_scene.queue(DeferredSuggestion(suggestion, flush_scene.c1))

        disposition = await flush_scene.flush()

        note = UnfiledSuggestion(suggestion, NotFiledReason.REWRITTEN_SINCE_RAISED).note()
        assert disposition is SuggestionDisposition.NOT_FILED
        flush_scene.route.assert_not_awaited()
        flush_scene.wf.scheduler.update_task.assert_awaited_once_with(
            flush_scene.wf.task_id, {NOT_FILED_METADATA_KEY: [note]}, append=True,
        )
        assert _noted(flush_scene.wf) == [note]

    async def test_a_line_the_later_commits_left_alone_is_routed(self, flush_scene):
        suggestion = _located('src/a.py:18')
        flush_scene.queue(DeferredSuggestion(suggestion, flush_scene.c1))

        disposition = await flush_scene.flush()

        assert disposition is SuggestionDisposition.CURATOR
        assert flush_scene.routed() == [suggestion]

    async def test_a_suggestion_raised_at_the_reviewed_head_is_routed(self, flush_scene):
        suggestion = _located('src/a.py:5')
        flush_scene.queue(DeferredSuggestion(suggestion, flush_scene.c2))

        await flush_scene.flush()

        assert flush_scene.routed() == [suggestion]

    async def test_a_suggestion_raised_twice_is_routed_once_by_its_latest_raise(self, flush_scene):
        suggestion = _located('src/a.py:5')
        flush_scene.queue(
            DeferredSuggestion(suggestion, flush_scene.c1),
            DeferredSuggestion(dict(suggestion), flush_scene.c2),
        )

        await flush_scene.flush()

        assert flush_scene.routed() == [suggestion]

    async def test_a_raise_git_cannot_diff_is_routed(self, flush_scene):
        suggestion = _located('src/a.py:5')
        flush_scene.queue(DeferredSuggestion(suggestion, '0' * 40))

        await flush_scene.flush()

        assert flush_scene.routed() == [suggestion]

    async def test_after_the_merge_a_suggestion_on_a_branch_commit_is_dropped_outright(
        self, flush_scene,
    ):
        flush_scene.queue(
            DeferredSuggestion(_located(f'commit {flush_scene.c1[:7]}'), flush_scene.c1),
        )
        flush_scene.scene.merge_to_main()

        disposition = await flush_scene.flush()

        assert disposition is SuggestionDisposition.NOT_FILED
        flush_scene.route.assert_not_awaited()
        flush_scene.wf.scheduler.update_task.assert_not_awaited()
        assert _noted(flush_scene.wf) == []

    async def test_a_raise_from_before_main_was_merged_in_is_routed(self, flush_scene):
        suggestion = _located('README.md:1')
        flush_scene.queue(DeferredSuggestion(suggestion, flush_scene.c1))
        m1 = flush_scene.scene.commit_on_main({'README.md': '# Test changed\n'}, 'change README')
        mg = flush_scene.scene.merge_main_into_branch()

        await flush_scene.flush(ReviewedTip(mg, m1))

        assert flush_scene.routed() == [suggestion]
        flush_scene.wf.scheduler.update_task.assert_not_awaited()

    async def test_a_raise_from_before_a_rebase_onto_main_is_routed(self, flush_scene):
        suggestion = _located('src/a.py:5')
        flush_scene.queue(DeferredSuggestion(suggestion, flush_scene.c1))
        m1 = flush_scene.scene.commit_on_main({'README.md': '# Test changed\n'}, 'change README')
        head = flush_scene.scene.rebase_onto_main()

        await flush_scene.flush(ReviewedTip(head, m1))

        assert flush_scene.routed() == [suggestion]

    async def test_a_flush_empties_the_queue_so_a_second_flush_routes_nothing(self, flush_scene):
        flush_scene.queue(DeferredSuggestion(_located('src/a.py:18'), flush_scene.c1))
        await flush_scene.flush()
        flush_scene.route.reset_mock()

        disposition = await flush_scene.flush()

        assert _queue(flush_scene.wf) == []
        assert disposition is SuggestionDisposition.NONE
        flush_scene.route.assert_not_awaited()

    async def test_an_empty_queue_routes_nothing(self, flush_scene):
        disposition = await flush_scene.flush()

        assert disposition is SuggestionDisposition.NONE
        flush_scene.route.assert_not_awaited()


class _MergeScene:
    """``_merge_and_finalise`` with every collaborator stubbed, recording the call order.

    HEAD reads 'H' and the fork point 'BASE' until the merge phase runs; after
    it HEAD reads 'REBASED' and main contains it. A flush called with
    ReviewedTip('H', 'BASE') proves both were captured before the merge.
    """

    def __init__(self, tmp_path: Path, merge_result: WorkflowOutcome | None) -> None:
        self.wf = _workflow(tmp_path, tmp_path)
        self.calls: list[str] = []
        self._merged = False

        async def head() -> str:
            return 'REBASED' if self._merged else 'H'

        async def merge(branch_name: str) -> WorkflowOutcome | None:
            self._merged = True
            self.calls.append('merge')
            return merge_result

        async def fork_point(ref: str) -> str:
            return ref if self._merged else 'BASE'

        async def flush(reviewed: ReviewedTip):
            self.calls.append(f'flush:{reviewed.head}')
            return SuggestionDisposition.CURATOR

        async def finalise() -> WorkflowOutcome:
            self.calls.append('finalise')
            return WorkflowOutcome.DONE

        self.flush = AsyncMock(side_effect=flush)
        self.finalise = AsyncMock(side_effect=finalise)
        wf = self.wf
        wf.git_ops = MagicMock()
        wf.git_ops.merge_base_with_main = AsyncMock(side_effect=fork_point)
        wf._get_head_commit = AsyncMock(side_effect=head)
        wf._run_merge_phase = AsyncMock(side_effect=merge)
        wf._clear_merge_retry_pending = AsyncMock()
        wf._clear_merge_phase_entered = AsyncMock()
        wf._write_completion_to_memory = AsyncMock()
        wf._await_steward_completion = AsyncMock()
        wf._pending_steward_l0s = MagicMock(return_value=[])
        wf._finalise_merged_done = self.finalise
        wf._route_deferred_review_suggestions = self.flush

    async def run(self) -> WorkflowOutcome:
        return await self.wf._merge_and_finalise('task/42')


@pytest.mark.asyncio
class TestMergeAndFinaliseFlushesTheQueue:
    async def test_a_merge_success_flushes_at_the_reviewed_head_before_finalising(self, tmp_path):
        merge = _MergeScene(tmp_path, None)

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        merge.flush.assert_awaited_once_with(ReviewedTip('H', 'BASE'))
        assert merge.calls == ['merge', 'flush:H', 'finalise']

    async def test_an_eval_mode_finish_flushes_without_a_merge(self, tmp_path):
        merge = _MergeScene(tmp_path, None)
        merge.wf._worktree_external = True

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        assert merge.calls == ['flush:H', 'finalise']

    async def test_a_train_hand_off_flushes_and_returns_merge_deferred(self, tmp_path):
        merge = _MergeScene(tmp_path, WorkflowOutcome.MERGE_DEFERRED)

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.MERGE_DEFERRED
        merge.flush.assert_awaited_once_with(ReviewedTip('H', 'BASE'))
        merge.finalise.assert_not_awaited()

    async def test_a_train_tip_whose_group_merge_landed_flushes_without_finalising(
        self, tmp_path,
    ):
        merge = _MergeScene(tmp_path, WorkflowOutcome.DONE)

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        merge.flush.assert_awaited_once_with(ReviewedTip('H', 'BASE'))
        merge.finalise.assert_not_awaited()

    @pytest.mark.parametrize(
        'outcome',
        [WorkflowOutcome.BLOCKED, WorkflowOutcome.REQUEUED, WorkflowOutcome.ESCALATED],
    )
    async def test_a_merge_that_did_not_finish_the_branch_does_not_flush(
        self, tmp_path, outcome,
    ):
        merge = _MergeScene(tmp_path, outcome)

        assert await merge.run() is outcome
        merge.flush.assert_not_awaited()

    @pytest.mark.parametrize(
        'fork_point',
        [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError('git down'))],
        ids=['no-merge-base', 'merge-base-raises'],
    )
    async def test_an_unknown_fork_point_flushes_with_it_unknown(self, tmp_path, fork_point):
        merge = _MergeScene(tmp_path, None)
        merge.wf.git_ops.merge_base_with_main = fork_point

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        merge.flush.assert_awaited_once_with(ReviewedTip('H', ''))
        merge.finalise.assert_awaited_once()

    async def test_a_failing_flush_never_blocks_the_done_tail(self, tmp_path):
        merge = _MergeScene(tmp_path, None)
        merge.flush.side_effect = RuntimeError('curator down')

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        merge.finalise.assert_awaited_once()

    async def test_a_failing_flush_files_the_queue_for_steward_triage_and_keeps_it(
        self, tmp_path,
    ):
        merge = _MergeScene(tmp_path, None)
        merge.flush.side_effect = RuntimeError('curator down')
        queue = EscalationQueue(tmp_path / 'esc')
        merge.wf.escalation_queue = queue
        queued = DeferredSuggestion(review_issue('alpha'), 'H').to_record()
        assert merge.wf.artifacts is not None
        merge.wf.artifacts.append_deferred_suggestions([queued])

        outcome = await merge.run()

        assert outcome is WorkflowOutcome.DONE
        [filed] = [e for e in queue.get_by_task('42') if e.category == 'review_suggestions']
        assert (filed.severity, filed.status) == ('info', 'pending')
        assert review_issue('alpha')['description'] in filed.detail
        assert _queue(merge.wf) == [queued]


class _OneSuggestionReviewer(AgentStub):
    """Every review finds nothing blocking and one *suggestion*."""

    def __init__(self, suggestion: dict) -> None:
        super().__init__()
        self.suggestion = suggestion

    def _reviewer(self, role: str, output_schema: dict | None) -> AgentResult:
        review = {
            'reviewer': role, 'verdict': 'ISSUES_FOUND',
            'issues': [dict(self.suggestion)], 'summary': 'one suggestion',
        }
        return AgentResult(success=True, output=json.dumps(review), structured_output=review)


class _McpAt(FakeMcp):
    def __init__(self, url: str) -> None:
        self._url = url

    @property
    def url(self) -> str:
        return self._url


def _main_holds_commit(repo: Path, subject: str) -> bool:
    return subject in _git(repo, 'log', '--format=%s', 'main').splitlines()


@pytest.mark.asyncio
class TestAFullRunFilesSuggestionsOnceTheBranchLands:
    async def test_a_review_suggestion_reaches_the_curator_once_after_the_merge(
        self, tmp_path, monkeypatch,
    ):
        suggestion = {**review_issue('elsewhere'), 'kind': 'test_quality'}
        repo = tmp_path / 'repo'
        main_held_the_task_when_filed: list[bool] = []
        task_commit = f'Complete {PLAN["steps"][-1]["id"]}'

        def curator(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
            if name != 'submit_task':
                return {'success': True}
            main_held_the_task_when_filed.append(_main_holds_commit(repo, task_commit))
            return {'ticket': 'tkt-1'}

        with StubMcpServer(stateful=False, tools=curator) as server:
            run = WorkflowRun(
                tmp_path, monkeypatch, _OneSuggestionReviewer(suggestion), FakeBriefing(),
                assignment(), briefing=ReviewBriefing.DIFF_ONLY, router_enabled=True,
            )
            run.workflow.mcp = _McpAt(server.url)

            outcome = await run.run()

        assert outcome is WorkflowOutcome.DONE
        assert main_held_the_task_when_filed == [True]
        [filed] = server.tool_call_arguments('submit_task')
        assert suggestion['description'] in json.dumps(filed)


def _locked_module_suggestion(**overrides: str) -> dict:
    """A suggestion located in ``src/foo``, the module the review-loop task holds a lock for."""
    return {**review_issue('bar'), 'location': 'src/foo/bar.py:3', **overrides}


async def _review_loop_over(tmp_path: Path, suggestion: dict) -> TaskWorkflow:
    wf = review_loop_workflow(tmp_path, modules=['src/foo'])
    wf._review = AsyncMock(return_value=review_aggregation([], [suggestion]))
    await wf._execute_verify_review_loop()
    return wf


def _deferred(wf: TaskWorkflow) -> list[dict]:
    defer = wf._defer_review_suggestions
    assert isinstance(defer, AsyncMock)
    return [s for call in defer.await_args_list for s in call.args[0].suggestions]


@pytest.mark.asyncio
class TestTheAmenderIsOnlyHandedCode:
    async def test_a_code_suggestion_in_a_locked_module_is_amended(self, tmp_path):
        suggestion = _locked_module_suggestion()

        wf = await _review_loop_over(tmp_path, suggestion)

        amend = wf._amend
        assert isinstance(amend, AsyncMock)
        amend.assert_awaited()
        assert amend.await_args is not None
        in_scope, _round = amend.await_args.args
        assert suggestion in in_scope

    async def test_a_commit_message_suggestion_is_deferred_not_amended(self, tmp_path):
        suggestion = _locked_module_suggestion(location_kind='commit_message')

        wf = await _review_loop_over(tmp_path, suggestion)

        amend = wf._amend
        assert isinstance(amend, AsyncMock)
        amend.assert_not_awaited()
        assert _deferred(wf) == [suggestion]
