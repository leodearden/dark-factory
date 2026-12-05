"""Which review suggestions no standalone task can deliver (task 8031)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from _git_fixtures import seed_repo
from _review_fixtures import review_issue

from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps, GitQueryFailed
from orchestrator.review_suggestions.not_filed import NotFiledReason, UnfiledSuggestion
from orchestrator.review_suggestions.target import (
    CommitStanding,
    TargetPartition,
    named_commit_tokens,
    partition_by_target,
    resolve_commit_standings,
)

pytestmark = pytest.mark.medium


def _at(location: str | None, *, location_kind: str | None = None, tag: str = 'alpha') -> dict:
    suggestion = review_issue(tag)
    if location is None:
        del suggestion['location']
    else:
        suggestion['location'] = location
    if location_kind is not None:
        suggestion['location_kind'] = location_kind
    return suggestion


class TestNamedCommitTokens:
    @pytest.mark.parametrize(
        ('location', 'tokens'),
        [
            ('commit f36eb05 (message body, item 4)', ('f36eb05',)),
            ('a2ddba4 (commit message body, first bullet)', ('a2ddba4',)),
            ('git log f667cf1', ('f667cf1',)),
            ('Commit F36EB05', ('f36eb05',)),
            ('GIT LOG f667cf1', ('f667cf1',)),
            ('F667CF1', ('f667cf1',)),
            ('src/foo.py:42', ()),
            ('orchestrator/workflow.py:10 (since a2ddba4)', ()),
            ('abc1234def.py:3', ()),
            ('', ()),
            (None, ()),
        ],
    )
    def test_an_undeclared_suggestion_names_only_a_leading_sha(self, location, tokens):
        assert named_commit_tokens(_at(location)) == tokens

    def test_a_non_string_location_names_nothing(self):
        assert named_commit_tokens({'location': 42}) == ()

    def test_a_declared_commit_message_names_every_sha_in_order_once(self):
        suggestion = _at('f36eb05 and d68fd06, again F36EB05', location_kind='commit_message')

        assert named_commit_tokens(suggestion) == ('f36eb05', 'd68fd06')

    def test_a_declared_edited_task_record_names_no_commit(self):
        suggestion = _at('commit f36eb05', location_kind='edited_task_record')

        assert named_commit_tokens(suggestion) == ()


class TestPartitionByTarget:
    def test_a_declared_edited_task_record_is_unfiled_without_any_standing(self):
        suggestion = _at('task 117 record (details)', location_kind='edited_task_record')

        partition = partition_by_target([suggestion], {})

        assert partition == TargetPartition(
            fileable=(),
            unfiled=(UnfiledSuggestion(suggestion, NotFiledReason.EDITED_TASK_RECORD),),
            dropped=(),
        )

    def test_a_leading_sha_on_this_branch_only_is_an_unfiled_commit_message(self):
        suggestion = _at('commit f667cf1')

        partition = partition_by_target([suggestion], {'f667cf1': CommitStanding.BRANCH_ONLY})

        assert partition.unfiled == (UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE),)
        assert partition.fileable == ()
        assert partition.dropped == ()

    def test_a_leading_sha_main_contains_is_dropped_without_a_note(self):
        suggestion = _at('commit f667cf1')

        partition = partition_by_target([suggestion], {'f667cf1': CommitStanding.ON_MAIN})

        assert partition.dropped == (suggestion,)
        assert partition.unfiled == ()
        assert partition.fileable == ()

    @pytest.mark.parametrize('standings', [{'f667cf1': CommitStanding.ELSEWHERE}, {}])
    def test_a_leading_sha_elsewhere_or_unresolved_is_fileable(self, standings):
        suggestion = _at('commit f667cf1')

        partition = partition_by_target([suggestion], standings)

        assert partition.fileable == (suggestion,)
        assert partition.unfiled == ()
        assert partition.dropped == ()

    def test_a_declared_commit_message_with_no_resolvable_sha_is_unfiled(self):
        suggestion = _at('the subject line of the step-3 commit', location_kind='commit_message')

        partition = partition_by_target([suggestion], {})

        assert partition.unfiled == (UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE),)
        assert partition.fileable == ()

    def test_a_declared_commit_message_naming_a_commit_on_main_is_dropped(self):
        suggestion = _at('f36eb05 (body)', location_kind='commit_message')

        partition = partition_by_target([suggestion], {'f36eb05': CommitStanding.ON_MAIN})

        assert partition.dropped == (suggestion,)
        assert partition.unfiled == ()

    def test_a_declared_commit_message_naming_a_branch_and_a_main_commit_is_unfiled(self):
        suggestion = _at('f36eb05 (body; it reverts 1a2b3c4)', location_kind='commit_message')

        partition = partition_by_target([suggestion], {
            'f36eb05': CommitStanding.BRANCH_ONLY, '1a2b3c4': CommitStanding.ON_MAIN,
        })

        assert partition.unfiled == (UnfiledSuggestion(suggestion, NotFiledReason.COMMIT_MESSAGE),)
        assert partition.dropped == ()
        assert partition.fileable == ()

    def test_code_suggestions_stay_fileable_in_order_as_the_same_objects(self):
        first, second = _at('src/a.py:3', tag='a'), _at('src/b.py', tag='b')
        held = _at('commit f667cf1', tag='c')

        partition = partition_by_target(
            [first, held, second], {'f667cf1': CommitStanding.BRANCH_ONLY},
        )

        assert len(partition.fileable) == 2
        assert partition.fileable[0] is first
        assert partition.fileable[1] is second


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _commit_on(repo: Path, branch: str, name: str) -> str:
    _git(repo, 'checkout', '-q', '-b', branch, 'main')
    (repo / name).write_text(f'{name}\n')
    _git(repo, 'add', name)
    _git(repo, 'commit', '-q', '-m', f'add {name}')
    return _git(repo, 'rev-parse', 'HEAD')


class _Branches:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo')
        _git(self.repo, 'config', 'user.email', 'test@test.com')
        _git(self.repo, 'config', 'user.name', 'Test')
        self.seed = _git(self.repo, 'rev-parse', 'main')
        self.c1 = _commit_on(self.repo, 'task/1', 'c1.txt')
        self.c2 = _commit_on(self.repo, 'other', 'c2.txt')
        _git(self.repo, 'checkout', '-q', 'task/1')
        self.git = GitOps(
            GitConfig(
                main_branch='main', branch_prefix='task/', remote='origin',
                worktree_dir='.worktrees', push_after_advance=False,
            ),
            self.repo,
        )


@pytest.fixture
def branches(tmp_path: Path) -> _Branches:
    return _Branches(tmp_path)


@pytest.mark.asyncio
class TestResolveCommitStandings:
    async def test_each_named_commit_is_placed_against_main_and_the_branch(self, branches):
        tokens = [branches.c1[:7], branches.seed[:7], branches.c2[:7], 'deadbee']

        standings = await resolve_commit_standings(
            branches.git, tokens, branch_tip=branches.c1, main_branch='main',
        )

        assert standings == {
            branches.c1[:7]: CommitStanding.BRANCH_ONLY,
            branches.seed[:7]: CommitStanding.ON_MAIN,
            branches.c2[:7]: CommitStanding.ELSEWHERE,
        }

    async def test_no_tokens_need_no_git(self, branches):
        assert await resolve_commit_standings(
            branches.git, [], branch_tip=branches.c1, main_branch='main',
        ) == {}

    async def test_a_branch_commit_merged_to_main_is_on_main(self, branches):
        _git(branches.repo, 'checkout', '-q', 'main')
        _git(branches.repo, 'merge', '-q', '--no-ff', '--no-edit', 'task/1')

        standings = await resolve_commit_standings(
            branches.git, [branches.c1[:7]], branch_tip=branches.c1, main_branch='main',
        )

        assert standings == {branches.c1[:7]: CommitStanding.ON_MAIN}

    async def test_an_unanswered_ancestry_query_raises(self):
        class _NoAncestry:
            async def commits_named(self, tokens: Sequence[str]) -> dict[str, str]:
                return {token: token * 5 for token in tokens}

            async def is_ancestor_checked(self, ancestor: str, descendant: str) -> bool | None:
                return None

        with pytest.raises(GitQueryFailed, match='abc1234'):
            await resolve_commit_standings(
                _NoAncestry(), ['abc1234'], branch_tip='tip', main_branch='main',
            )
