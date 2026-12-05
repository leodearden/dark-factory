"""A review checkpoint's merge scope is fixed when the review starts.

Merges that land while a review runs belong to the next review, and a focused
review is scoped to main's net change across the task merges it covers.  Drives
a real ``ReviewCheckpoint`` only through its public seams (``record_merge``,
``should_trigger``, ``should_run_full``, ``run_focused``, ``run_full``) with a
real config over a real repo where task merges land on main, and Phase 1 and
the deep reviewer replaced by fakes.  The reviewer fake lands the merges a test
queued as landing mid-review, or tries a second review, before it answers.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _review_merge_repo import git_out, land_task_merge, scratch_review_repo
from shared.cli_invoke import AgentResult, AllAccountsCappedException

from orchestrator.config import OrchestratorConfig, ReviewConfig
from orchestrator.review_checkpoint import ReviewCheckpoint, ReviewOutcome
from orchestrator.verify import VerifyResult

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('code_default_config'), pytest.mark.medium]

_FULL_SCOPE = '## Scope: Full Review'


class _Reviewer:
    """The deep reviewer: lands the merges queued for this review, tries any second review queued, then answers or caps."""

    def __init__(self, checkpoint: ReviewCheckpoint, repo: Path) -> None:
        self._checkpoint = checkpoint
        self._repo = repo
        self._landing: list[tuple[str, Mapping[str, str]]] = []
        self._caps_next = False
        self._overlaps_next = False
        self.landed: dict[str, str] = {}
        self.prompts: list[str] = []

    def lands_during_next_review(self, *landings: tuple[str, Mapping[str, str]]) -> None:
        self._landing.extend(landings)

    def tries_a_full_review_during_next_review(self) -> None:
        self._overlaps_next = True

    def caps_next_review(self) -> None:
        self._caps_next = True

    async def __call__(self, **kwargs: object) -> AgentResult:
        self.prompts.append(str(kwargs['prompt']))
        landing, self._landing = self._landing, []
        for task_id, files in landing:
            sha = land_task_merge(self._repo, task_id, files)
            self.landed[task_id] = sha
            self._checkpoint.record_merge(sha)
        if self._overlaps_next:
            self._overlaps_next = False
            with pytest.raises(RuntimeError, match='already running'):
                await self._checkpoint.run_full()
        if self._caps_next:
            self._caps_next = False
            raise AllAccountsCappedException(
                retries=1, elapsed_secs=1.0, label='Review checkpoint [x]',
            )
        return AgentResult(
            success=True, output='', subtype='success',
            structured_output={'findings': [], 'summary': 'ok'},
        )


@pytest.fixture
def repo() -> Iterator[Path]:
    with scratch_review_repo('df-review-merge-scope-') as root:
        yield root


@pytest.fixture
def reports_dir(tmp_path: Path) -> Path:
    return tmp_path / 'reports'


@pytest.fixture
def checkpoint(repo: Path, reports_dir: Path) -> ReviewCheckpoint:
    config = OrchestratorConfig(
        project_root=repo,
        review=ReviewConfig(
            interval=2,
            full_review_min_interval_secs=0.0,
            full_review_min_tasks=2,
            reports_dir=str(reports_dir),
        ),
    )
    mcp = MagicMock()
    mcp.mcp_config_json.return_value = {'mcpServers': {}}
    return ReviewCheckpoint(config, mcp=mcp, usage_gate=None)


@pytest.fixture
def reviewer(
    checkpoint: ReviewCheckpoint, repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> _Reviewer:
    reviewer = _Reviewer(checkpoint, repo)
    monkeypatch.setattr('orchestrator.review_checkpoint.invoke_with_cap_retry', reviewer)
    monkeypatch.setattr(
        'orchestrator.review_checkpoint.run_full_verification',
        AsyncMock(return_value=VerifyResult(
            passed=True, summary='OK', test_output='', lint_output='', type_output='',
        )),
    )
    return reviewer


def _merge(repo: Path, checkpoint: ReviewCheckpoint, task_id: str, path: str) -> str:
    """Land task *task_id* writing *path*, record its DONE, and return the merge SHA."""
    sha = land_task_merge(repo, task_id, {path: f'{task_id}\n'})
    checkpoint.record_merge(sha)
    return sha


def _landing(task_id: str, path: str) -> tuple[str, Mapping[str, str]]:
    return task_id, {path: f'{task_id}\n'}


def _scope_section(prompt: str) -> str:
    start = prompt.index('## Scope')
    return prompt[start:prompt.index('## Phase 1 Results', start)]


async def test_a_merge_that_lands_during_a_review_counts_toward_the_next(
    repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    a1 = _merge(repo, checkpoint, 'a1', 'pkg/a.py')
    a2 = _merge(repo, checkpoint, 'a2', 'pkg/a.py')
    assert checkpoint.should_trigger()
    reviewer.lands_during_next_review(_landing('late', 'pkg/late.py'))

    report = await checkpoint.run_focused()

    assert report.ran
    assert report.scope is not None
    assert report.scope.merges == (a1, a2)
    assert report.scope.paths == ('pkg/a.py',)
    assert not checkpoint.should_trigger()
    _merge(repo, checkpoint, 'b', 'pkg/b.py')
    assert checkpoint.should_trigger()


async def test_the_next_focused_review_covers_modules_merged_during_the_last(
    repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    _merge(repo, checkpoint, 'a1', 'pkg/a.py')
    _merge(repo, checkpoint, 'a2', 'pkg/a.py')
    reviewer.lands_during_next_review(_landing('late', 'pkg/late.py'))
    assert (await checkpoint.run_focused()).ran
    b = _merge(repo, checkpoint, 'b', 'pkg/b.py')

    report = await checkpoint.run_focused()

    assert report.ran
    assert report.scope is not None
    assert report.scope.merges == (reviewer.landed['late'], b)
    assert report.scope.paths == ('pkg/b.py', 'pkg/late.py')


async def test_a_module_merged_again_during_a_review_stays_in_scope(
    repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    _merge(repo, checkpoint, 'a1', 'pkg/a.py')
    _merge(repo, checkpoint, 'a2', 'pkg/a.py')
    reviewer.lands_during_next_review(_landing('a3', 'pkg/a.py'))
    assert (await checkpoint.run_focused()).ran
    _merge(repo, checkpoint, 'b', 'pkg/b.py')

    report = await checkpoint.run_focused()

    assert report.scope is not None
    assert 'pkg/a.py' in report.scope.paths


async def test_a_merge_during_a_full_review_counts_toward_the_next_full_review(
    checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    checkpoint.record_merge(None)
    checkpoint.record_merge(None)
    assert checkpoint.should_run_full(time.monotonic())
    reviewer.lands_during_next_review(_landing('late', 'pkg/late.py'))

    report = await checkpoint.run_full()

    assert report.ran
    assert not checkpoint.should_run_full(time.monotonic())
    checkpoint.record_merge(None)
    assert checkpoint.should_run_full(time.monotonic())
    assert checkpoint.should_trigger()


async def test_a_capped_review_leaves_every_merge_unreviewed(
    repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    before = git_out(repo, 'rev-parse', 'HEAD')
    a1 = _merge(repo, checkpoint, 'a1', 'pkg/a.py')
    a2 = _merge(repo, checkpoint, 'a2', 'pkg/a.py')
    reviewer.lands_during_next_review(_landing('late', 'pkg/late.py'))
    reviewer.caps_next_review()

    capped = await checkpoint.run_focused()

    assert capped.outcome is ReviewOutcome.SKIPPED_CAPPED
    report = await checkpoint.run_focused()
    assert report.ran
    assert report.scope is not None
    assert report.scope.merges == (a1, a2, reviewer.landed['late'])
    assert report.scope.base == before


async def test_a_review_cannot_start_while_another_runs(
    repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
) -> None:
    _merge(repo, checkpoint, 'a1', 'pkg/a.py')
    _merge(repo, checkpoint, 'a2', 'pkg/a.py')
    reviewer.tries_a_full_review_during_next_review()

    report = await checkpoint.run_focused()

    assert report.ran
    b1 = _merge(repo, checkpoint, 'b1', 'pkg/b.py')
    b2 = _merge(repo, checkpoint, 'b2', 'pkg/b.py')
    final = await checkpoint.run_focused()
    assert final.scope is not None
    assert final.scope.merges == (b1, b2)


class TestFocusedScopeSection:
    _BASELINE = 'scripts/inline_suppression_baseline.json'
    _DIGEST = 'scripts/legibility/digest.py'

    def _land_two_tasks(self, repo: Path) -> tuple[str, str, str]:
        """Land tasks 7390 and 7441 without recording them; return (main before them, m1, m2)."""
        before = git_out(repo, 'rev-parse', 'HEAD')
        first = land_task_merge(repo, '7390', {self._BASELINE: '{}\n'})
        second = land_task_merge(repo, '7441', {self._DIGEST: 'x = 1\n'})
        return before, first, second

    async def test_the_scope_names_the_paths_main_changed_and_its_range(
        self, repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
    ) -> None:
        before, first, second = self._land_two_tasks(repo)
        checkpoint.record_merge(first)
        checkpoint.record_merge(second)

        await checkpoint.run_focused()

        section = _scope_section(reviewer.prompts[-1])
        assert f'- `{self._BASELINE}`' in section
        assert f'- `{self._DIGEST}`' in section
        assert f'git diff {before} {git_out(repo, "rev-parse", "HEAD")}' in section
        assert re.search(r'task-\d+', section) is None

    async def test_merges_recorded_out_of_landing_order_start_the_range_before_the_first(
        self, repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
    ) -> None:
        before, first, second = self._land_two_tasks(repo)
        checkpoint.record_merge(second)
        checkpoint.record_merge(first)

        await checkpoint.run_focused()

        assert f'git diff {before} ' in _scope_section(reviewer.prompts[-1])

    async def test_the_saved_report_records_the_scope(
        self, repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
        reports_dir: Path,
    ) -> None:
        _, first, second = self._land_two_tasks(repo)
        checkpoint.record_merge(first)
        checkpoint.record_merge(second)

        report = await checkpoint.run_focused()

        assert report.scope is not None
        saved = json.loads((reports_dir / f'review-{report.review_id}.json').read_text())
        assert saved['scope'] == report.scope.to_dict()
        assert 'changed_modules' not in saved

    async def test_done_reports_that_landed_no_merge_trigger_a_full_scope_review(
        self, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
    ) -> None:
        checkpoint.record_merge(None)
        checkpoint.record_merge(None)
        assert checkpoint.should_trigger()

        report = await checkpoint.run_focused()

        assert report.scope is None
        assert _FULL_SCOPE in _scope_section(reviewer.prompts[-1])

    async def test_an_unreadable_merge_falls_back_to_a_full_scope_review(
        self, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
    ) -> None:
        checkpoint.record_merge('0' * 40)
        checkpoint.record_merge('0' * 40)

        report = await checkpoint.run_focused()

        assert report.ran
        assert report.scope is None
        assert _FULL_SCOPE in _scope_section(reviewer.prompts[-1])

    async def test_a_review_with_nothing_recorded_since_the_last_is_full_scope(
        self, repo: Path, checkpoint: ReviewCheckpoint, reviewer: _Reviewer,
    ) -> None:
        _merge(repo, checkpoint, 'a1', 'pkg/a.py')
        _merge(repo, checkpoint, 'a2', 'pkg/a.py')
        assert (await checkpoint.run_focused()).ran

        report = await checkpoint.run_focused()

        assert report.scope is None
        assert _FULL_SCOPE in _scope_section(reviewer.prompts[-1])
