"""A review suggestion held until its task merges, and the merge-time rewritten check (task 8031)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from _git_fixtures import seed_repo
from _review_fixtures import review_issue

from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps
from orchestrator.review_suggestions.deferral import (
    DeferredSuggestion,
    ReviewedTip,
    latest_raises,
    lines_rewritten_since_raised,
    partition_rewritten,
)
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion

pytestmark = pytest.mark.medium


def _at(location: str, *, tag: str = 'alpha') -> dict:
    return {**review_issue(tag), 'location': location}


class TestRecord:
    def test_the_record_carries_the_suggestion_and_the_head_it_was_raised_at(self):
        suggestion = review_issue('alpha')

        assert DeferredSuggestion(suggestion, 'h1').to_record() == {
            'suggestion': suggestion, 'raised_at': 'h1',
        }

    def test_a_record_round_trips(self):
        deferred = DeferredSuggestion(review_issue('alpha'), 'h1')

        assert DeferredSuggestion.from_record(deferred.to_record()) == deferred

    @pytest.mark.parametrize(
        'record',
        [
            ['not', 'a', 'dict'],
            {'raised_at': 'h1'},
            {'suggestion': 'text', 'raised_at': 'h1'},
            {'suggestion': {'location': 'src/a.py:1'}},
            {'suggestion': {'location': 'src/a.py:1'}, 'raised_at': 7},
        ],
    )
    def test_a_malformed_record_reads_as_none(self, record):
        assert DeferredSuggestion.from_record(record) is None


def test_latest_raises_keeps_one_entry_per_suggestion_in_first_seen_order_with_its_last_raise():
    a, b = review_issue('alpha'), review_issue('beta')
    a_again = dict(a)

    latest = latest_raises([
        DeferredSuggestion(a, 'h1'), DeferredSuggestion(b, 'h1'), DeferredSuggestion(a_again, 'h3'),
    ])

    assert latest == [DeferredSuggestion(a_again, 'h3'), DeferredSuggestion(b, 'h1')]
    assert latest[0].suggestion is a_again


class TestPartitionRewritten:
    _REWRITTEN = {'h1': {'src/a.py': [(10, 12)]}, 'h3': {'src/a.py': [(10, 12)]}}

    def _partition(self, entries):
        return partition_rewritten(
            entries, reviewed_head='h3', rewritten_lines=self._REWRITTEN, context_lines=3,
        )

    @pytest.mark.parametrize('location', ['src/a.py:11', 'src/a.py:15'])
    def test_a_line_the_later_commits_rewrote_is_not_filed(self, location):
        entry = DeferredSuggestion(_at(location), 'h1')

        fileable, rewritten = self._partition([entry])

        assert fileable == []
        assert rewritten == [
            UnfiledSuggestion(entry.suggestion, NotFiledReason.REWRITTEN_SINCE_RAISED),
        ]

    @pytest.mark.parametrize(
        ('location', 'raised_at'),
        [
            ('src/a.py:30', 'h1'),
            ('src/b.py:11', 'h1'),
            ('src/a.py', 'h1'),
            ('git log abc1234', 'h1'),
            ('src/a.py:x', 'h1'),
            ('', 'h1'),
            ('src/a.py:11', 'h3'),
            ('src/a.py:11', 'h2'),
        ],
    )
    def test_anything_not_proven_rewritten_is_fileable(self, location, raised_at):
        entry = DeferredSuggestion(_at(location), raised_at)

        fileable, rewritten = self._partition([entry])

        assert fileable == [entry]
        assert rewritten == []

    def test_fileable_entries_keep_input_order(self):
        entries = [
            DeferredSuggestion(_at('src/b.py:1', tag='b'), 'h1'),
            DeferredSuggestion(_at('src/a.py:11', tag='a'), 'h1'),
            DeferredSuggestion(_at('src/c.py:1', tag='c'), 'h1'),
        ]

        fileable, _rewritten = self._partition(entries)

        assert fileable == [entries[0], entries[2]]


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


def _numbered(count: int, *, changed: tuple[int, ...] = ()) -> str:
    return ''.join(
        f'line {n} changed\n' if n in changed else f'line {n}\n' for n in range(1, count + 1)
    )


class _Branch:
    """main at S; task/1 adds src/a.py (C1), then changes its line 5 (C2)."""

    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo')
        _git(self.repo, 'config', 'user.email', 'test@test.com')
        _git(self.repo, 'config', 'user.name', 'Test')
        self.seed = _git(self.repo, 'rev-parse', 'main')
        _git(self.repo, 'checkout', '-q', '-b', 'task/1')
        self.c1 = _commit(self.repo, {'src/a.py': _numbered(20)}, 'add src/a.py')
        self.c2 = _commit(self.repo, {'src/a.py': _numbered(20, changed=(5,))}, 'change line 5')
        self.git = GitOps(
            GitConfig(
                main_branch='main', branch_prefix='task/', remote='origin',
                worktree_dir='.worktrees', push_after_advance=False,
            ),
            self.repo,
        )

    def commit_on_main(self) -> str:
        _git(self.repo, 'checkout', '-q', 'main')
        m1 = _commit(self.repo, {'README.md': '# Test changed\n'}, 'change README line 1')
        _git(self.repo, 'checkout', '-q', 'task/1')
        return m1

    async def rewritten(self, reviewed: ReviewedTip, raised_ats: list[str]) -> dict:
        return await lines_rewritten_since_raised(self.git, self.repo, reviewed, raised_ats)


@pytest.fixture
def branch(tmp_path: Path) -> _Branch:
    return _Branch(tmp_path)


class _AlwaysAncestorDiffFails:
    async def is_ancestor_checked(self, ancestor: str, descendant: str) -> bool | None:
        return True

    async def get_new_side_changed_line_ranges(
        self, worktree: Path, from_sha: str, to_sha: str = 'HEAD',
    ) -> dict[str, list[tuple[int, int]]]:
        raise RuntimeError('git diff failed')


class _AncestryUnknown:
    def __init__(self) -> None:
        self.diffs = 0

    async def is_ancestor_checked(self, ancestor: str, descendant: str) -> bool | None:
        return None

    async def get_new_side_changed_line_ranges(
        self, worktree: Path, from_sha: str, to_sha: str = 'HEAD',
    ) -> dict[str, list[tuple[int, int]]]:
        self.diffs += 1
        return {'src/a.py': [(1, 1)]}


@pytest.mark.asyncio
class TestLinesRewrittenSinceRaised:
    async def test_the_lines_the_tasks_later_commits_changed_are_reported(self, branch):
        rewritten = await branch.rewritten(ReviewedTip(branch.c2, branch.seed), [branch.c1])

        assert rewritten == {branch.c1: {'src/a.py': [(5, 5)]}}

    async def test_a_raise_at_the_reviewed_head_is_not_diffed(self, branch):
        assert await branch.rewritten(ReviewedTip(branch.c2, branch.seed), [branch.c2]) == {}

    async def test_a_raise_from_before_main_was_merged_in_is_not_judged(self, branch):
        branch.commit_on_main()
        _git(branch.repo, 'merge', '-q', '--no-edit', 'main')
        mg = _git(branch.repo, 'rev-parse', 'HEAD')
        fork = await branch.git.merge_base_with_main(mg)
        assert fork is not None

        assert await branch.rewritten(ReviewedTip(mg, fork), [branch.c1]) == {}

    async def test_a_raise_after_main_was_merged_in_is_still_judged(self, branch):
        branch.commit_on_main()
        _git(branch.repo, 'merge', '-q', '--no-edit', 'main')
        mg = _git(branch.repo, 'rev-parse', 'HEAD')
        fork = await branch.git.merge_base_with_main(mg)
        assert fork is not None
        c3 = _commit(
            branch.repo, {'src/a.py': _numbered(20, changed=(5, 18))}, 'change line 18',
        )

        rewritten = await branch.rewritten(ReviewedTip(c3, fork), [mg])

        assert rewritten == {mg: {'src/a.py': [(18, 18)]}}

    async def test_a_raise_from_before_a_rebase_onto_main_is_not_judged(self, branch):
        m1 = branch.commit_on_main()
        _git(branch.repo, 'rebase', '-q', 'main')
        rebased_head = _git(branch.repo, 'rev-parse', 'HEAD')

        assert await branch.rewritten(ReviewedTip(rebased_head, m1), [branch.c1]) == {}

    @pytest.mark.parametrize(('head', 'fork_point'), [('c2', ''), ('', 'seed')])
    async def test_an_unknown_head_or_fork_point_judges_nothing(self, branch, head, fork_point):
        reviewed = ReviewedTip(getattr(branch, head, ''), getattr(branch, fork_point, ''))

        assert await branch.rewritten(reviewed, [branch.c1]) == {}

    async def test_an_unresolvable_raise_is_left_out(self, branch):
        assert await branch.rewritten(ReviewedTip(branch.c2, branch.seed), ['0' * 40]) == {}

    async def test_a_diff_git_cannot_answer_leaves_the_raise_out(self, branch):
        rewritten = await lines_rewritten_since_raised(
            _AlwaysAncestorDiffFails(), branch.repo, ReviewedTip('h3', 'base'), ['h1'],
        )

        assert rewritten == {}

    async def test_an_ancestry_git_cannot_answer_leaves_the_raise_out_undiffed(self, branch):
        git = _AncestryUnknown()

        rewritten = await lines_rewritten_since_raised(
            git, branch.repo, ReviewedTip('h3', 'base'), ['h1'],
        )

        assert rewritten == {}
        assert git.diffs == 0

    async def test_a_repeated_raise_is_diffed_once(self, branch):
        rewritten = await branch.rewritten(
            ReviewedTip(branch.c2, branch.seed), [branch.c1, branch.c1],
        )

        assert rewritten == {branch.c1: {'src/a.py': [(5, 5)]}}
