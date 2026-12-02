"""Review suggestions are held until the reviewed task merges (task 8031).

Every review-loop exit defers its suggestions through
``TaskWorkflow._defer_review_suggestions``; suggestions no standalone task can
deliver are noted on the task instead of queued. These run against a real git
repository, because what is held depends on where git places a named commit.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _git_fixtures import seed_repo
from _orch_helpers import pydantic_spec
from _review_fixtures import review_aggregation, review_issue

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps, GitQueryFailed
from orchestrator.review_suggestions.deferral import DeferredSuggestion
from orchestrator.review_suggestions.disposition import SuggestionDisposition
from orchestrator.review_suggestions.not_filed import (
    NOT_FILED_METADATA_KEY,
    NotFiledReason,
    UnfiledSuggestion,
)
from orchestrator.workflow import TaskWorkflow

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

    def merge_to_main(self) -> None:
        _git(self.repo, 'checkout', '-q', 'main')
        _git(self.repo, 'merge', '-q', '--no-ff', '--no-edit', BRANCH)
        _git(self.repo, 'checkout', '-q', BRANCH)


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

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [suggestion]),
        )

        assert disposition is SuggestionDisposition.DEFERRED
        scene.wf._post_submit_tasks.assert_not_awaited()
        assert _queue(scene.wf) == [DeferredSuggestion(suggestion, scene.c1).to_record()]

    async def test_a_suggestion_on_a_branch_commit_message_is_noted_not_queued(self, scene):
        suggestion = _located(f'git log {scene.c1[:7]}')

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [suggestion]),
        )

        note = UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE).note()
        assert disposition is SuggestionDisposition.NOT_FILED
        assert _queue(scene.wf) == []
        scene.wf.scheduler.update_task.assert_awaited_once_with(
            scene.wf.task_id, {NOT_FILED_METADATA_KEY: [note]}, append=True,
        )
        assert _noted(scene.wf) == [note]

    async def test_a_suggestion_on_a_commit_main_contains_is_dropped_outright(self, scene):
        suggestion = _located(f'commit {scene.seed[:7]} (message body)')

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [suggestion]),
        )

        assert disposition is SuggestionDisposition.NOT_FILED
        scene.wf.scheduler.update_task.assert_not_awaited()
        assert _queue(scene.wf) == []
        assert _noted(scene.wf) == []

    async def test_a_suggestion_on_an_edited_task_record_is_noted(self, scene):
        suggestion = _located(
            'task 117 record (details, Tests bullet)', location_kind='edited_task_record',
        )

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [suggestion]),
        )

        assert disposition is SuggestionDisposition.NOT_FILED
        assert [note['reason'] for note in _noted(scene.wf)] == ['edited_task_record']
        assert _queue(scene.wf) == []

    async def test_a_mixed_batch_queues_the_code_suggestion_and_notes_the_commit_one(self, scene):
        code = review_issue('code')
        commit = _located(f'git log {scene.c1[:7]}', tag='commit')

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [code, commit]),
        )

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
        suggestion = _located(f'git log {scene.c1[:7]}')

        disposition = await scene.wf._defer_review_suggestions(
            review_aggregation([], [suggestion]),
        )

        assert disposition is SuggestionDisposition.DEFERRED
        assert _queue(scene.wf) == [DeferredSuggestion(suggestion, scene.c1).to_record()]
        scene.wf.scheduler.update_task.assert_not_awaited()
        assert _noted(scene.wf) == []

    async def test_no_suggestions_is_none(self, scene):
        disposition = await scene.wf._defer_review_suggestions(review_aggregation([], []))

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

    async def flush(self) -> SuggestionDisposition:
        return await self.wf._route_deferred_review_suggestions(self.c2)

    def routed(self) -> list[dict]:
        self.route.assert_awaited_once()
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
            DeferredSuggestion(_located(f'git log {flush_scene.c1[:7]}'), flush_scene.c1),
        )
        flush_scene.scene.merge_to_main()

        disposition = await flush_scene.flush()

        assert disposition is SuggestionDisposition.NOT_FILED
        flush_scene.route.assert_not_awaited()
        flush_scene.wf.scheduler.update_task.assert_not_awaited()
        assert _noted(flush_scene.wf) == []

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
