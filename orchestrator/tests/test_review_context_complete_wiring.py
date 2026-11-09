"""TaskWorkflow._review dispatches the configured reviewer generation.

The worktree is a real git checkout in the 5695 shape: a task branch with
main merged into it after its creation-time base was stored. The
context-complete generation must brief from the branch's own change (a
fresh fork point), the plan on disk and the checkout's conventions; the
incumbent keeps today's stored-base diff.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _workflow_helpers import FakeBriefing, _Fixture, _make
from test_reviewer_verdict_routing import (
    _blocking_issues_at,
    _invoke_writes_review_verdict,
    _mirror,
)

from orchestrator.agents.review_briefing import ReviewBriefing, ReviewConvention, ReviewSubject
from orchestrator.agents.roles import reviewers_for

CONVENTIONS_RELPATH = 'review/briefing.yaml'


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ['git', *args], cwd=repo, check=True, capture_output=True, text=True,
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', message)
    return _git(repo, 'rev-parse', 'HEAD')


def _branch_with_main_merged_in(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '-q', '-b', 'main')
    _git(repo, 'config', 'user.email', 'reviewer@example.com')
    _git(repo, 'config', 'user.name', 'Reviewer')
    _git(repo, 'config', 'commit.gpgsign', 'false')
    _commit(repo, {
        'a.py': 'a = 1\n',
        'm1.py': 'm1 = 1\n',
        CONVENTIONS_RELPATH: (
            'conventions:\n'
            '  - rule: "Keep reviews cheap"\n'
            '    why: "Every finding costs a cycle."\n'
        ),
    }, 'base')
    worktree = tmp_path / 'wt'
    _git(repo, 'worktree', 'add', '-q', '-b', 'task/50', str(worktree))
    _commit(worktree, {'a.py': 'a = 2\n'}, 'task work')
    _commit(repo, {'m1.py': 'm1 = 2\n'}, 'main advances')
    _git(worktree, 'merge', '-q', '--no-edit', 'main')
    return worktree


class _Spied:
    def __init__(self, f: _Fixture, monkeypatch: pytest.MonkeyPatch):
        fake = FakeBriefing()
        self.context_complete = AsyncMock(side_effect=fake.build_context_complete_reviewer_prompt)
        self.diff_only = AsyncMock(side_effect=fake.build_reviewer_prompt)
        monkeypatch.setattr(fake, 'build_context_complete_reviewer_prompt', self.context_complete)
        monkeypatch.setattr(fake, 'build_reviewer_prompt', self.diff_only)
        f.wf.briefing = fake

    def subject(self) -> ReviewSubject:
        assert self.context_complete.await_args is not None
        return self.context_complete.await_args.args[1]


def _setup(
    tmp_path: Path, briefing: ReviewBriefing, monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Fixture, _Spied]:
    worktree = _branch_with_main_merged_in(tmp_path)
    f = _make(worktree=worktree, project_root=tmp_path / 'proj')
    config = f.wf.config
    config.git.main_branch = 'main'
    config.review.briefing_path = CONVENTIONS_RELPATH
    config.review.reviewer_briefing = briefing
    config.reviewer_stagger_secs = 0
    config.max_reviewer_retries = 0
    f.wf.git_ops.get_diff_from_base = AsyncMock(return_value='STORED-BASE DIFF')
    f.wf.git_ops.get_diff_from_main = AsyncMock(return_value='MAIN DIFF')
    monkeypatch.setattr(
        f.wf, '_invoke',
        AsyncMock(side_effect=_invoke_writes_review_verdict(f, verdict='PASS', summary='ok')),
    )
    return f, _Spied(f, monkeypatch)


@pytest.mark.asyncio
class TestContextCompleteDispatch:
    async def test_the_subject_is_the_branch_s_own_change(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        f, spied = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)
        f.artifacts.write_plan({'task_id': '50', 'title': 'T', 'analysis': 'Bump a.', 'steps': []})

        await f.wf._review()

        assert spied.context_complete.await_count == len(reviewers_for(ReviewBriefing.CONTEXT_COMPLETE))
        assert spied.diff_only.await_count == 0
        subject = spied.subject()
        assert [changed.path for changed in subject.change.files] == ['a.py']
        assert subject.task == f.wf.task
        assert subject.plan == f.artifacts.read_plan()
        assert subject.conventions == (
            ReviewConvention('Keep reviews cheap', 'Every finding costs a cycle.'),
        )
        assert _mirror(f)['reviewer'] == 'reviewer_comprehensive'
        assert _mirror(f)['verdict'] == 'PASS'

    async def test_a_malformed_conventions_file_degrades_loudly(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ):
        f, spied = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)
        assert f.wf.worktree is not None
        conventions_file = f.wf.worktree / CONVENTIONS_RELPATH
        conventions_file.write_text('conventions: [unclosed\n')

        with caplog.at_level(logging.WARNING):
            await f.wf._review()

        assert spied.subject().conventions == ()
        assert any(
            record.levelno == logging.WARNING and str(conventions_file) in record.getMessage()
            for record in caplog.records
        )

    async def test_a_failed_gather_is_an_error_verdict_naming_the_cause(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        f, spied = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)
        f.wf.config.git.main_branch = 'no-such-branch'
        stored_base = f.artifacts.read_base_commit()
        assert stored_base

        reviews = await f.wf._review()

        roster = [role.name for role in reviewers_for(ReviewBriefing.CONTEXT_COMPLETE)]
        assert sorted(reviews.reviewer_errors) == sorted(roster)
        assert spied.context_complete.await_count == 0
        assert spied.diff_only.await_count == 0
        mirror = _mirror(f)
        assert mirror['verdict'] == 'ERROR'
        assert stored_base in mirror['summary']

    async def test_an_absent_plan_is_stated(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        f, spied = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)

        await f.wf._review()

        subject = spied.subject()
        assert subject.plan is None
        assert subject.plan_absent_reason


def _review_citing(f: _Fixture, monkeypatch: pytest.MonkeyPatch, issues: list[dict]) -> None:
    monkeypatch.setattr(
        f.wf, '_invoke',
        AsyncMock(side_effect=_invoke_writes_review_verdict(
            f, verdict='ISSUES_FOUND', issues=issues,
        )),
    )


@pytest.mark.asyncio
class TestContextCompleteAttributionGuard:
    """Under CONTEXT_COMPLETE the misattribution guard's basis is the branch's own change (task 4980).

    ``m1.py`` changed on main and was merged in, so it is outside the
    fork-point diff the reviewer is shown; only ``a.py`` is this task's
    change.  ``TestDiffOnlyAttributionGuard`` is the contrast.
    """

    async def test_findings_on_main_s_merged_in_change_are_misattributed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        f, _ = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)
        _review_citing(f, monkeypatch, _blocking_issues_at(['m1.py:1', 'crates/x/src/lib.rs:3']))

        await f.wf._review()

        assert _mirror(f)['failure']['kind'] == 'misattributed'

    async def test_findings_touching_the_branch_s_change_are_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        f, _ = _setup(tmp_path, ReviewBriefing.CONTEXT_COMPLETE, monkeypatch)
        issues = _blocking_issues_at(['a.py:1', 'm1.py:1'])
        _review_citing(f, monkeypatch, issues)

        await f.wf._review()

        mirror = _mirror(f)
        assert mirror['verdict'] == 'ISSUES_FOUND'
        assert mirror['issues'] == issues


def _stored_base_diff(f: _Fixture) -> str:
    """``git diff <creation-time base>...HEAD``: what DIFF_ONLY reviews in the 5695 shape."""
    assert f.wf.worktree is not None
    base = _git(f.wf.worktree, 'rev-list', '--max-parents=0', 'HEAD')
    return _git(f.wf.worktree, 'diff', f'{base}...HEAD')


@pytest.mark.asyncio
class TestDiffOnlyAttributionGuard:
    """Under DIFF_ONLY the guard's basis is the stored-base diff the reviewer is shown.

    In the 5695 shape that diff also carries main's merged-in ``m1.py``, so a
    finding there is attributed here, though not under CONTEXT_COMPLETE.  A
    reviewer is held only to the change it was given; narrowing the basis
    would block a genuine review of what it was shown.
    """

    def _setup_on_the_stored_base_diff(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fixture:
        f, _ = _setup(tmp_path, ReviewBriefing.DIFF_ONLY, monkeypatch)
        f.wf.git_ops.get_diff_from_base = AsyncMock(return_value=_stored_base_diff(f))
        return f

    async def test_findings_on_main_s_merged_in_change_are_attributed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        f = self._setup_on_the_stored_base_diff(tmp_path, monkeypatch)
        issues = _blocking_issues_at(['m1.py:1', 'crates/x/src/lib.rs:3'])
        _review_citing(f, monkeypatch, issues)

        await f.wf._review()

        mirror = _mirror(f)
        assert mirror['verdict'] == 'ISSUES_FOUND'
        assert mirror['issues'] == issues

    async def test_findings_on_neither_change_are_misattributed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        f = self._setup_on_the_stored_base_diff(tmp_path, monkeypatch)
        _review_citing(f, monkeypatch, _blocking_issues_at(['crates/x/src/lib.rs:3', 'crates/y/src/lib.rs:4']))

        await f.wf._review()

        assert _mirror(f)['failure']['kind'] == 'misattributed'


@pytest.mark.asyncio
class TestDiffOnlyDispatch:
    async def test_the_incumbent_reviews_the_stored_base_diff(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        f, spied = _setup(tmp_path, ReviewBriefing.DIFF_ONLY, monkeypatch)

        await f.wf._review()

        assert spied.context_complete.await_count == 0
        assert spied.diff_only.await_count == len(reviewers_for(ReviewBriefing.DIFF_ONLY))
        assert spied.diff_only.await_args is not None
        args, _ = spied.diff_only.await_args
        assert args == ('reviewer_comprehensive', 'STORED-BASE DIFF')


def test_the_verdict_cache_fingerprint_follows_the_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    f, _ = _setup(tmp_path, ReviewBriefing.DIFF_ONLY, monkeypatch)
    diff_only = f.wf._reviewer_config_fingerprint()

    f.wf.config.review.reviewer_briefing = ReviewBriefing.CONTEXT_COMPLETE
    context_complete = f.wf._reviewer_config_fingerprint()

    assert diff_only is not None
    assert context_complete is not None
    assert diff_only != context_complete
