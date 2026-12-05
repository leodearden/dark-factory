"""Tests for orchestrator.branch_stack: stack-base provenance (task 5618).

A branch the train stacker rebased onto an unlanded predecessor carries the
predecessor's commits below its own.  branch_stack records the base each
branch was stacked onto (StackBaseLedger) and computes which commits of the
branch are therefore not its own (foreign_commit_cut).

Every test runs against a REAL temp git repository; the git runner is
orchestrator.git_ops._run, injected exactly as production injects it.

Fixture shape (``stacked`` fixture):
  main: base.txt
  task/P: from main, two commits (p1.txt, then p2.txt)
  task/M: worktree created at P's tip, two own commits (m1.txt, m2.txt)
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from _git_fault_shim import fail_git
from _stacked_repo import D_FILE, P_FILE, RestackScene, build_restack_scene, make_repo

from orchestrator.branch_stack import (
    ORPHANED_EDGES_GRACE_SECS,
    BaseEdge,
    BaseEdgesRead,
    EdgeKind,
    RestackBlocked,
    RestackConflict,
    RestackOutcome,
    RestackResult,
    RestackTrial,
    RestackTrialOutcome,
    StackBaseLedger,
    StackBaseRead,
    StackInspectionError,
    StackRecordState,
    StackTarget,
    base_owners,
    foreign_commit_cut,
    rebase_own_delta,
    restack_failure,
    restack_own_delta,
    restack_trial,
)
from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps, _run
from orchestrator.ref_ledger import GitRunner

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Helpers (copied locally from test_git_ops_train_solo.py, per-file convention)
# ---------------------------------------------------------------------------


async def _init_repo(path: Path) -> None:
    await _run(['git', 'init', '-b', 'main'], cwd=path)
    await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=path)
    await _run(['git', 'config', 'user.name', 'Test'], cwd=path)


async def _commit_file(path: Path, name: str, content: str) -> str:
    """Write and commit *name* only; a bare ``git add -A`` in the main
    checkout would stage the nested ``.worktrees/*`` checkouts as gitlinks."""
    (path / name).write_text(content)
    await _run(['git', 'add', '--', name], cwd=path)
    await _run(['git', 'commit', '-m', f'write {name}'], cwd=path)
    return await _rev_parse(path, 'HEAD')


async def _rev_parse(cwd: Path, ref: str) -> str:
    rc, out, err = await _run(['git', 'rev-parse', '--verify', ref], cwd=cwd)
    assert rc == 0, err
    return out.strip()


def _make_git_ops(repo: Path) -> GitOps:
    cfg = GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
    )
    return GitOps(cfg, repo)


async def _add_branch(git_ops: GitOps, name: str, start_ref: str) -> Path:
    """Create worktree + branch task/<name> at *start_ref*; return the worktree."""
    wt = git_ops.worktree_base / name
    wt.parent.mkdir(parents=True, exist_ok=True)
    rc, _, err = await _run(
        ['git', 'worktree', 'add', '-b', f'task/{name}', str(wt), start_ref],
        cwd=git_ops.project_root,
    )
    assert rc == 0, err
    await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=wt)
    await _run(['git', 'config', 'user.name', 'Test'], cwd=wt)
    return wt


async def _git(cwd: Path, *args: str) -> str:
    rc, out, err = await _run(['git', *args], cwd=cwd)
    assert rc == 0, f'git {args} failed: {err}'
    return out


@dataclass(frozen=True)
class Stacked:
    repo: Path
    git_ops: GitOps
    p_first: str
    p_tip: str
    m_tip: str

    @property
    def m_wt(self) -> Path:
        return self.git_ops.worktree_base / 'M'

    @property
    def p_wt(self) -> Path:
        return self.git_ops.worktree_base / 'P'


@pytest_asyncio.fixture
async def stacked(tmp_path: Path) -> Stacked:
    repo = tmp_path / 'repo'
    repo.mkdir()
    await _init_repo(repo)
    await _commit_file(repo, 'base.txt', 'base\n')
    git_ops = _make_git_ops(repo)

    p_wt = await _add_branch(git_ops, 'P', 'main')
    p_first = await _commit_file(p_wt, 'p1.txt', 'p1\n')
    p_tip = await _commit_file(p_wt, 'p2.txt', 'p2\n')

    m_wt = await _add_branch(git_ops, 'M', p_tip)
    await _commit_file(m_wt, 'm1.txt', 'm1\n')
    m_tip = await _commit_file(m_wt, 'm2.txt', 'm2\n')

    return Stacked(
        repo=repo, git_ops=git_ops, p_first=p_first, p_tip=p_tip, m_tip=m_tip,
    )


async def _cut(s: Stacked, *, tip: str, base: str) -> str | None:
    main_sha = await _rev_parse(s.repo, 'main')
    return await foreign_commit_cut(
        _run, s.repo, tip=tip, main_ref=main_sha, base=base,
    )


# ---------------------------------------------------------------------------
# StackBaseLedger
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestStackBaseLedger:
    async def test_record_then_base_of_round_trips(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        await ledger.record('task/M', stacked.p_tip)

        assert await ledger.base_of('task/M') == stacked.p_tip
        show_ref = await _git(stacked.repo, 'show-ref')
        private_refs = [
            line.split()[1]
            for line in show_ref.splitlines()
            if 'refs/dark-factory/' in line
        ]
        assert private_refs == ['refs/dark-factory/stack-base/task/M']
        assert ledger.ref_for('task/M') == 'refs/dark-factory/stack-base/task/M'

    async def test_base_of_unrecorded_branch_is_none(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        assert await ledger.base_of('task/M') is None

    async def test_forget_clears_and_is_idempotent(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_tip)

        await ledger.forget('task/M')
        assert await ledger.base_of('task/M') is None

        await ledger.forget('task/M')
        assert await ledger.base_of('task/M') is None

    async def test_prune_orphans_drops_only_records_of_deleted_branches(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_tip)
        await ledger.record('task/P', stacked.p_first)
        await _git(stacked.repo, 'worktree', 'remove', '--force', str(stacked.m_wt))
        await _git(stacked.repo, 'branch', '-D', 'task/M')

        assert await ledger.prune_orphans() == ('task/M',)

        assert await ledger.base_of('task/M') is None
        assert await ledger.base_of('task/P') == stacked.p_first

    async def test_move_branch_rekeys_only_that_branchs_record(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_tip)
        await ledger.record('task/M0', stacked.p_first)

        await ledger.move_branch('task/M', 'task/M-20261117T000000Z')

        assert await ledger.base_of('task/M') is None
        assert await ledger.base_of('task/M-20261117T000000Z') == stacked.p_tip
        assert await ledger.base_of('task/M0') == stacked.p_first

    async def test_prune_orphans_with_no_records_drops_nothing(
        self, stacked: Stacked,
    ) -> None:
        assert await StackBaseLedger(stacked.repo, _run).prune_orphans() == ()

    async def test_record_survives_base_branch_deletion(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_tip)

        await _git(stacked.repo, 'worktree', 'remove', '--force', str(stacked.p_wt))
        await _git(stacked.repo, 'branch', '-D', 'task/P')

        assert await ledger.base_of('task/M') == stacked.p_tip
        object_type = await _git(stacked.repo, 'cat-file', '-t', stacked.p_tip)
        assert object_type.strip() == 'commit'


# ---------------------------------------------------------------------------
# StackBaseLedger.read / ensure_record, StackBaseRead, StackTarget (task 10473)
# ---------------------------------------------------------------------------


def _runner_failing(*prefix: str, seen: list[list[str]] | None = None) -> GitRunner:
    """The real runner, except that a git call whose arguments start with
    *prefix* answers rc 128; every call is appended to *seen* when given."""

    async def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
        if seen is not None:
            seen.append(list(cmd))
        if prefix and tuple(cmd[1:1 + len(prefix)]) == prefix:
            return 128, '', 'fatal: injected failure'
        return await _run(cmd, cwd=cwd)

    return run


def _runner_pausing_after(*prefix: str, then: Callable[[], Awaitable[None]]) -> GitRunner:
    """The real runner, except that once a git call whose arguments start with
    *prefix* has run, it awaits *then* before answering."""

    async def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
        answer = await _run(cmd, cwd=cwd)
        if tuple(cmd[1:1 + len(prefix)]) == prefix:
            await then()
        return answer

    return run


@pytest.mark.asyncio
class TestStackBaseRead:
    async def test_a_branch_with_no_record_reads_absent(self, stacked: Stacked) -> None:
        read = await StackBaseLedger(stacked.repo, _run).read('task/M')

        assert read.state is StackRecordState.ABSENT
        assert read.base is None

    async def test_a_recorded_branch_reads_its_base(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_tip)

        read = await ledger.read('task/M')

        assert read.state is StackRecordState.RECORDED
        assert read.base == stacked.p_tip
        assert read.names(stacked.p_tip)
        assert not read.names(stacked.p_first)

    async def test_a_ledger_outside_any_repository_is_unreadable(
        self, tmp_path: Path,
    ) -> None:
        outside = tmp_path / 'not-a-repo'
        outside.mkdir()
        ledger = StackBaseLedger(outside, _run)

        read = await ledger.read('task/M')

        assert read.state is StackRecordState.UNREADABLE
        assert read.base is None
        assert read.detail
        assert await ledger.base_of('task/M') is None

    async def test_a_failing_ref_listing_is_unreadable_not_absent(
        self, stacked: Stacked,
    ) -> None:
        await StackBaseLedger(stacked.repo, _run).record('task/M', stacked.p_tip)
        ledger = StackBaseLedger(stacked.repo, _runner_failing('for-each-ref'))

        read = await ledger.read('task/M')

        assert read.state is StackRecordState.UNREADABLE
        assert read.base is None

    async def test_base_of_answers_none_for_absent_and_the_base_once_recorded(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        assert await ledger.base_of('task/M') is None

        await ledger.record('task/M', stacked.p_tip)

        assert await ledger.base_of('task/M') == stacked.p_tip

    async def test_ensure_record_writes_an_absent_record(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        read = await ledger.ensure_record('task/M', stacked.p_tip)

        assert read == StackBaseRead(StackRecordState.RECORDED, stacked.p_tip)
        assert await ledger.base_of('task/M') == stacked.p_tip

    async def test_ensure_record_replaces_a_record_naming_another_base(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.p_first)

        read = await ledger.ensure_record('task/M', stacked.p_tip)

        assert read.names(stacked.p_tip)

    async def test_ensure_record_writes_nothing_when_the_record_names_the_base(
        self, stacked: Stacked,
    ) -> None:
        await StackBaseLedger(stacked.repo, _run).record('task/M', stacked.p_tip)
        seen: list[list[str]] = []
        ledger = StackBaseLedger(stacked.repo, _runner_failing(seen=seen))

        read = await ledger.ensure_record('task/M', stacked.p_tip)

        assert read.state is StackRecordState.RECORDED
        assert read.base == stacked.p_tip
        assert not [cmd for cmd in seen if 'update-ref' in cmd]

    async def test_ensure_record_whose_write_fails_reads_back_without_the_base(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _runner_failing('update-ref'))

        read = await ledger.ensure_record('task/M', stacked.p_tip)

        assert not read.names(stacked.p_tip)
        assert read.state is StackRecordState.ABSENT


class TestStackBaseReadInvariants:
    def test_recorded_without_a_base_is_rejected(self) -> None:
        with pytest.raises(ValueError) as raised:
            StackBaseRead(StackRecordState.RECORDED)

        assert 'recorded' in str(raised.value)
        assert 'None' in str(raised.value)

    @pytest.mark.parametrize('state', [StackRecordState.ABSENT, StackRecordState.UNREADABLE])
    def test_a_base_without_a_record_is_rejected(self, state: StackRecordState) -> None:
        with pytest.raises(ValueError) as raised:
            StackBaseRead(state, 'a' * 40)

        assert str(state) in str(raised.value)
        assert 'a' * 40 in str(raised.value)


class TestStackTarget:
    def test_holds_a_branch_and_a_full_sha(self) -> None:
        target = StackTarget('task/P', 'a' * 40)

        assert (target.branch, target.commit) == ('task/P', 'a' * 40)

    def test_an_empty_branch_is_rejected(self) -> None:
        with pytest.raises(ValueError) as raised:
            StackTarget('', 'a' * 40)

        assert "''" in str(raised.value)

    @pytest.mark.parametrize('commit', ['abc123', 'main', 'g' * 40, 'A' * 40, ''])
    def test_a_commit_that_is_not_a_full_hex_sha_is_rejected(self, commit: str) -> None:
        with pytest.raises(ValueError) as raised:
            StackTarget('task/P', commit)

        assert repr(commit) in str(raised.value)

    @pytest.mark.parametrize('field_name', ['branch', 'commit'])
    def test_is_frozen(self, field_name: str) -> None:
        target = StackTarget('task/P', 'a' * 40)

        with pytest.raises(FrozenInstanceError):
            setattr(target, field_name, 'b' * 40)


# ---------------------------------------------------------------------------
# A base's edges: StackBaseLedger.record_edges / edges_of (task 12587)
# ---------------------------------------------------------------------------

EDGES_NAMESPACE = 'refs/dark-factory/stack-base-edges/'


def _edges(s: Stacked) -> frozenset[BaseEdge]:
    return frozenset({
        BaseEdge('P', s.p_tip, EdgeKind.LOCK),
        BaseEdge('7', s.p_first, EdgeKind.DEPENDENCY),
    })


async def _private_refs(repo: Path) -> list[str]:
    listing = await _git(repo, 'for-each-ref', '--format=%(refname)', 'refs/dark-factory/')
    return listing.split()


@pytest.mark.asyncio
class TestBaseEdges:
    async def test_recorded_edges_read_back_exactly(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        read = await ledger.record_edges(stacked.m_tip, _edges(stacked))

        assert read.state is StackRecordState.RECORDED
        assert read.edges == _edges(stacked)
        assert read.names(_edges(stacked))
        assert await ledger.edges_of(stacked.m_tip) == read

    async def test_a_read_names_only_its_exact_edge_set(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        read = await ledger.record_edges(stacked.m_tip, _edges(stacked))

        assert not read.names({BaseEdge('P', stacked.p_tip, EdgeKind.LOCK)})
        assert not read.names(_edges(stacked) | {BaseEdge('8', stacked.m_tip, EdgeKind.LOCK)})
        assert not read.names({
            BaseEdge('P', stacked.p_tip, EdgeKind.DEPENDENCY),
            BaseEdge('7', stacked.p_first, EdgeKind.DEPENDENCY),
        })

    async def test_the_edges_live_under_their_base_in_the_sibling_namespace(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        await ledger.record_edges(stacked.m_tip, _edges(stacked))

        prefix = f'{EDGES_NAMESPACE}{stacked.m_tip}/'
        assert ledger.edges_ref_prefix(stacked.m_tip) == prefix
        assert sorted(await _private_refs(stacked.repo)) == sorted([
            f'{prefix}base', f'{prefix}edges/dependency/7', f'{prefix}edges/lock/P',
        ])
        assert (await _rev_parse(stacked.repo, f'{prefix}base')) == stacked.m_tip
        assert (await _rev_parse(stacked.repo, f'{prefix}edges/lock/P')) == stacked.p_tip
        assert (await ledger.read('task/M')).state is StackRecordState.ABSENT

    async def test_a_commit_with_no_edge_record_reads_absent(self, stacked: Stacked) -> None:
        read = await StackBaseLedger(stacked.repo, _run).edges_of(stacked.m_tip)

        assert read.state is StackRecordState.ABSENT
        assert read.edges == frozenset()

    async def test_a_failing_ref_listing_is_unreadable_not_absent(
        self, stacked: Stacked,
    ) -> None:
        await StackBaseLedger(stacked.repo, _run).record_edges(stacked.m_tip, _edges(stacked))
        ledger = StackBaseLedger(stacked.repo, _runner_failing('for-each-ref'))

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert read.edges == frozenset()
        assert read.detail

    async def test_a_ledger_outside_any_repository_is_unreadable(
        self, tmp_path: Path,
    ) -> None:
        outside = tmp_path / 'not-a-repo'
        outside.mkdir()

        read = await StackBaseLedger(outside, _run).edges_of('a' * 40)

        assert read.state is StackRecordState.UNREADABLE
        assert read.detail

    async def test_an_edge_of_an_unknown_kind_is_unreadable(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        bogus = f'{ledger.edges_ref_prefix(stacked.m_tip)}edges/bogus/12'
        await _git(stacked.repo, 'update-ref', bogus, stacked.p_tip)

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert bogus in read.detail

    async def test_one_task_under_both_kinds_is_unreadable(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        twice = f'{ledger.edges_ref_prefix(stacked.m_tip)}edges/dependency/P'
        await _git(stacked.repo, 'update-ref', twice, stacked.p_first)

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert twice in read.detail

    async def test_an_edge_naming_no_commit_is_unreadable(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        tree = await _rev_parse(stacked.repo, f'{stacked.p_tip}^{{tree}}')
        to_tree = f'{ledger.edges_ref_prefix(stacked.m_tip)}edges/lock/9'
        await _git(stacked.repo, 'update-ref', to_tree, tree)

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert to_tree in read.detail

    async def test_edges_without_their_base_ref_are_unreadable(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        await _git(
            stacked.repo, 'update-ref', '-d', f'{ledger.edges_ref_prefix(stacked.m_tip)}base',
        )

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert read.detail

    async def test_a_base_is_recorded_once_and_never_edited(self, stacked: Stacked) -> None:
        first = _edges(stacked)
        second = frozenset({BaseEdge('9', stacked.m_tip, EdgeKind.LOCK)})
        await StackBaseLedger(stacked.repo, _run).record_edges(stacked.m_tip, first)
        seen: list[list[str]] = []
        ledger = StackBaseLedger(stacked.repo, _runner_failing(seen=seen))

        read = await ledger.record_edges(stacked.m_tip, second)

        edges_prefix = f'{ledger.edges_ref_prefix(stacked.m_tip)}edges/'
        assert not [
            cmd for cmd in seen
            if cmd[1:2] == ['update-ref'] and any(arg.startswith(edges_prefix) for arg in cmd)
        ]
        assert read.names(first)
        assert not read.names(second)

    async def test_a_failing_write_reads_back_without_the_edges(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _runner_failing('update-ref'))

        read = await ledger.record_edges(stacked.m_tip, _edges(stacked))

        assert not read.names(_edges(stacked))
        assert read.state is StackRecordState.ABSENT

    async def test_a_partial_write_reads_back_short_of_the_edges(self, stacked: Stacked) -> None:
        prefix = StackBaseLedger(stacked.repo, _run).edges_ref_prefix(stacked.m_tip)
        ledger = StackBaseLedger(
            stacked.repo, _runner_failing('update-ref', f'{prefix}edges/lock/P'),
        )

        read = await ledger.record_edges(stacked.m_tip, _edges(stacked))

        assert read.state is StackRecordState.RECORDED
        assert read.edges == {BaseEdge('7', stacked.p_first, EdgeKind.DEPENDENCY)}
        assert not read.names(_edges(stacked))

    async def test_a_base_ref_without_edge_refs_is_unreadable(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        base_ref = f'{ledger.edges_ref_prefix(stacked.m_tip)}base'
        await _git(stacked.repo, 'update-ref', base_ref, stacked.m_tip)

        read = await ledger.edges_of(stacked.m_tip)

        assert read.state is StackRecordState.UNREADABLE
        assert 'in progress' in read.detail

    async def test_a_write_that_loses_the_race_for_its_base_does_not_read_an_empty_set(
        self, stacked: Stacked,
    ) -> None:
        later: list[BaseEdgesRead] = []

        async def write_the_same_base() -> None:
            ledger = StackBaseLedger(stacked.repo, _run)
            later.append(await ledger.record_edges(stacked.m_tip, _edges(stacked)))

        base_ref = f'{EDGES_NAMESPACE}{stacked.m_tip}/base'
        first = StackBaseLedger(
            stacked.repo, _runner_pausing_after('update-ref', base_ref, then=write_the_same_base),
        )

        read = await first.record_edges(stacked.m_tip, _edges(stacked))

        assert read.names(_edges(stacked))
        assert [lost.state for lost in later] == [StackRecordState.UNREADABLE]
        assert 'in progress' in later[0].detail

    async def test_record_edges_refuses_an_empty_edge_set(self, stacked: Stacked) -> None:
        with pytest.raises(ValueError):
            await StackBaseLedger(stacked.repo, _run).record_edges(stacked.m_tip, frozenset())

    async def test_record_edges_refuses_two_edges_for_one_task(self, stacked: Stacked) -> None:
        edges = frozenset({
            BaseEdge('P', stacked.p_tip, EdgeKind.LOCK),
            BaseEdge('P', stacked.p_first, EdgeKind.DEPENDENCY),
        })

        with pytest.raises(ValueError) as raised:
            await StackBaseLedger(stacked.repo, _run).record_edges(stacked.m_tip, edges)

        assert "'P'" in str(raised.value)
        assert await _private_refs(stacked.repo) == []

    @pytest.mark.parametrize('base', ['abc123', 'main', 'A' * 40, ''])
    async def test_a_base_that_is_not_a_full_sha_is_refused(
        self, stacked: Stacked, base: str,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)

        with pytest.raises(ValueError) as by_record:
            await ledger.record_edges(base, _edges(stacked))
        with pytest.raises(ValueError) as by_read:
            await ledger.edges_of(base)

        assert repr(base) in str(by_record.value)
        assert repr(base) in str(by_read.value)


async def _committed_at(s: Stacked, sha: str) -> int:
    """*sha*'s committer date: the clock the prune's grace is measured on."""
    return int((await _git(s.repo, 'show', '-s', '--format=%ct', sha)).strip())


async def _grace_ends(s: Stacked, base: str) -> int:
    """The first instant at which *base*'s edges no longer outlive a missing record."""
    return await _committed_at(s, base) + ORPHANED_EDGES_GRACE_SECS


def _levels_naming(caplog: pytest.LogCaptureFixture, base: str) -> list[int]:
    return [
        record.levelno for record in caplog.records
        if record.name == 'orchestrator.branch_stack' and base in record.getMessage()
    ]


async def _edge_refs(s: Stacked, base: str) -> list[str]:
    prefix = StackBaseLedger(s.repo, _run).edges_ref_prefix(base)
    return (await _git(s.repo, 'for-each-ref', '--format=%(refname)', prefix)).split()


@pytest.mark.asyncio
class TestBaseEdgesPrune:
    async def test_edges_of_a_recorded_base_are_kept(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        await ledger.record('task/M', stacked.m_tip)

        assert await ledger.prune_orphans(now=await _grace_ends(stacked, stacked.m_tip)) == ()

        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))

    async def test_edges_of_a_base_no_branch_records_are_pruned(
        self, stacked: Stacked, caplog: pytest.LogCaptureFixture,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        await ledger.record('task/M', stacked.m_tip)
        await _git(stacked.repo, 'worktree', 'remove', '--force', str(stacked.m_wt))
        await _git(stacked.repo, 'branch', '-D', 'task/M')
        grace_ends = await _grace_ends(stacked, stacked.m_tip)

        with caplog.at_level(logging.INFO, logger='orchestrator.branch_stack'):
            assert await ledger.prune_orphans(now=grace_ends) == ('task/M',)

        assert (await ledger.edges_of(stacked.m_tip)).state is StackRecordState.ABSENT
        assert await _edge_refs(stacked, stacked.m_tip) == []
        assert _levels_naming(caplog, stacked.m_tip) == [logging.INFO]

    async def test_a_prune_whose_deletes_fail_warns_and_claims_nothing(
        self, stacked: Stacked, caplog: pytest.LogCaptureFixture,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        failing = StackBaseLedger(stacked.repo, _runner_failing('update-ref', '-d'))

        with caplog.at_level(logging.INFO, logger='orchestrator.branch_stack'):
            await failing.prune_orphans(now=await _grace_ends(stacked, stacked.m_tip))

        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))
        assert _levels_naming(caplog, stacked.m_tip) == [logging.WARNING]

    async def test_a_fresh_unrecorded_base_survives_until_the_grace_ends(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        grace_ends = await _grace_ends(stacked, stacked.m_tip)

        assert await ledger.prune_orphans(now=grace_ends - 1) == ()
        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))

        assert await ledger.prune_orphans(now=grace_ends) == ()
        assert (await ledger.edges_of(stacked.m_tip)).state is StackRecordState.ABSENT

    async def test_edges_that_lost_their_base_ref_are_pruned_at_any_age(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        await _git(
            stacked.repo, 'update-ref', '-d', f'{ledger.edges_ref_prefix(stacked.m_tip)}base',
        )

        await ledger.prune_orphans(now=await _committed_at(stacked, stacked.m_tip))

        assert await _edge_refs(stacked, stacked.m_tip) == []
        assert (await ledger.edges_of(stacked.m_tip)).state is StackRecordState.ABSENT

    async def test_a_renamed_branch_keeps_its_base_edges(self, stacked: Stacked) -> None:
        renamed = 'task/M-20261204T000000Z'
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/M', stacked.m_tip)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))

        await ledger.move_branch('task/M', renamed)
        await _git(stacked.m_wt, 'branch', '-m', renamed)

        assert await ledger.prune_orphans(now=await _grace_ends(stacked, stacked.m_tip)) == ()
        assert await ledger.base_of(renamed) == stacked.m_tip
        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))

    async def test_the_edge_namespace_is_not_read_as_branch_records(
        self, stacked: Stacked,
    ) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record('task/P', stacked.p_first)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))

        assert await ledger.prune_orphans(now=await _committed_at(stacked, stacked.m_tip)) == ()

        assert await ledger.base_of('task/P') == stacked.p_first
        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))

    async def test_a_failing_listing_prunes_nothing(self, stacked: Stacked) -> None:
        ledger = StackBaseLedger(stacked.repo, _run)
        await ledger.record_edges(stacked.m_tip, _edges(stacked))
        failing = StackBaseLedger(stacked.repo, _runner_failing('for-each-ref'))

        assert await failing.prune_orphans(now=await _grace_ends(stacked, stacked.m_tip)) == ()

        assert (await ledger.edges_of(stacked.m_tip)).names(_edges(stacked))


class TestBaseEdgeInvariants:
    @pytest.mark.parametrize('task', ['12', 'P', 'a-b_c.d', '9x'])
    def test_holds_a_task_a_full_sha_and_a_kind(self, task: str) -> None:
        edge = BaseEdge(task, 'a' * 40, EdgeKind.DEPENDENCY)

        assert (edge.task, edge.tip, edge.kind) == (task, 'a' * 40, EdgeKind.DEPENDENCY)

    @pytest.mark.parametrize('tip', ['abc123', 'main', 'g' * 40, 'A' * 40, ''])
    def test_a_tip_that_is_not_a_full_hex_sha_is_rejected(self, tip: str) -> None:
        with pytest.raises(ValueError) as raised:
            BaseEdge('12', tip, EdgeKind.LOCK)

        assert repr(tip) in str(raised.value)

    @pytest.mark.parametrize(
        'task', ['', 'task/12', '1..2', '12.lock', '12.', '.12', '-12', '1 2', '1~2', '1:2'],
    )
    def test_a_task_that_is_not_one_ref_name_component_is_rejected(self, task: str) -> None:
        with pytest.raises(ValueError) as raised:
            BaseEdge(task, 'a' * 40, EdgeKind.LOCK)

        assert repr(task) in str(raised.value)

    @pytest.mark.parametrize('field_name', ['task', 'tip', 'kind'])
    def test_is_frozen(self, field_name: str) -> None:
        edge = BaseEdge('12', 'a' * 40, EdgeKind.LOCK)

        with pytest.raises(FrozenInstanceError):
            setattr(edge, field_name, 'b' * 40)

    @pytest.mark.parametrize('state', [StackRecordState.ABSENT, StackRecordState.UNREADABLE])
    def test_a_read_that_is_not_recorded_cannot_carry_edges(
        self, state: StackRecordState,
    ) -> None:
        with pytest.raises(ValueError) as raised:
            BaseEdgesRead(state, frozenset({BaseEdge('12', 'a' * 40, EdgeKind.LOCK)}))

        assert str(state) in str(raised.value)

    def test_a_recorded_read_carries_at_least_one_edge(self) -> None:
        with pytest.raises(ValueError) as raised:
            BaseEdgesRead(StackRecordState.RECORDED)

        assert str(StackRecordState.RECORDED) in str(raised.value)

    @pytest.mark.parametrize('state', [StackRecordState.ABSENT, StackRecordState.UNREADABLE])
    def test_a_read_that_is_not_recorded_names_no_edge_set(
        self, state: StackRecordState,
    ) -> None:
        assert not BaseEdgesRead(state).names(frozenset())


# ---------------------------------------------------------------------------
# foreign_commit_cut
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestForeignCommitCut:
    async def test_intact_stack_cuts_at_base_tip(self, stacked: Stacked) -> None:
        cut = await _cut(stacked, tip=stacked.m_tip, base=stacked.p_tip)

        assert cut == stacked.p_tip

    async def test_replayed_stack_cuts_at_replayed_copy_of_base_tip(
        self, stacked: Stacked,
    ) -> None:
        await _commit_file(stacked.repo, 'unrelated.txt', 'main moved\n')
        await _git(stacked.m_wt, 'rebase', 'main')
        replayed_tip = await _rev_parse(stacked.repo, 'task/M')

        cut = await _cut(stacked, tip=replayed_tip, base=stacked.p_tip)

        ordered = (
            await _git(
                stacked.repo, 'rev-list', '--reverse', '--topo-order', 'main..task/M',
            )
        ).split()
        assert cut == ordered[1]
        assert cut != stacked.p_tip

    async def test_branch_with_no_foreign_commits_has_no_cut(
        self, stacked: Stacked,
    ) -> None:
        x_wt = await _add_branch(stacked.git_ops, 'X', 'main')
        await _commit_file(x_wt, 'x1.txt', 'x1\n')
        x_tip = await _commit_file(x_wt, 'x2.txt', 'x2\n')

        assert await _cut(stacked, tip=x_tip, base=stacked.p_tip) is None

    async def test_landed_base_has_no_cut(self, stacked: Stacked) -> None:
        await _git(stacked.repo, 'merge', '--no-ff', '-m', 'land P', 'task/P')

        assert await _cut(stacked, tip=stacked.m_tip, base=stacked.p_tip) is None

    async def test_foreign_looking_commit_after_own_commit_never_extends_cut(
        self, stacked: Stacked,
    ) -> None:
        x_wt = await _add_branch(stacked.git_ops, 'X', 'main')
        await _commit_file(x_wt, 'x1.txt', 'x1\n')
        await _git(x_wt, 'cherry-pick', stacked.p_first)
        x_tip = await _rev_parse(x_wt, 'HEAD')

        assert await _cut(stacked, tip=x_tip, base=stacked.p_tip) is None

    async def test_unresolvable_tip_raises_inspection_error(
        self, stacked: Stacked,
    ) -> None:
        with pytest.raises(StackInspectionError):
            await _cut(stacked, tip='deadbeef' * 5, base=stacked.p_tip)


# ---------------------------------------------------------------------------
# base_owners
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestBaseOwners:
    async def test_names_the_branch_pointing_at_the_base(
        self, stacked: Stacked,
    ) -> None:
        assert await base_owners(_run, stacked.repo, stacked.p_tip) == ('task/P',)

    async def test_empty_once_the_base_branch_moved(self, stacked: Stacked) -> None:
        await _commit_file(stacked.p_wt, 'p3.txt', 'p3\n')

        assert await base_owners(_run, stacked.repo, stacked.p_tip) == ()


# ---------------------------------------------------------------------------
# rebase_own_delta reports whether its abort failed (task 7540, via 10473)
# ---------------------------------------------------------------------------

#: The argv prefix of guarded_abort's ``rebase --abort`` (RECOVERY_GIT's flags).
_GUARDED_REBASE_ABORT = '-c rerere.enabled=false rebase --abort'


async def _conflicting_own_commit(s: Stacked) -> tuple[Path, str, str]:
    """task/X from main rewrites base.txt; main then rewrites it differently.

    Returns X's worktree, X's fork point and main's new tip."""
    x_wt = await _add_branch(s.git_ops, 'X', 'main')
    fork = await _rev_parse(s.repo, 'main')
    await _commit_file(x_wt, 'base.txt', 'x\n')
    onto = await _commit_file(s.repo, 'base.txt', 'main moved\n')
    return x_wt, fork, onto


async def _rebase_merge_dir(wt: Path) -> Path:
    path = Path((await _git(wt, 'rev-parse', '--git-path', 'rebase-merge')).strip())
    return path if path.is_absolute() else wt / path


@pytest.mark.asyncio
class TestRebaseOwnDeltaReportsItsAbort:
    async def test_a_conflict_whose_abort_held_is_not_an_abort_failure(
        self, stacked: Stacked,
    ) -> None:
        x_wt, fork, onto = await _conflicting_own_commit(stacked)

        result = await rebase_own_delta(_run, x_wt, onto=onto, cut=fork)

        assert not result.ok
        assert result.conflicted_paths == ('base.txt',)
        assert result.abort_failed is False
        assert (await _git(x_wt, 'status', '--porcelain')).strip() == ''
        assert not (await _rebase_merge_dir(x_wt)).exists()

    async def test_a_failed_abort_is_reported(
        self, stacked: Stacked, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        x_wt, fork, onto = await _conflicting_own_commit(stacked)
        fail_git(monkeypatch, tmp_path / 'shim' / 'bin', f'{_GUARDED_REBASE_ABORT}*')

        result = await rebase_own_delta(_run, x_wt, onto=onto, cut=fork)

        assert not result.ok
        assert result.abort_failed is True
        assert (await _rebase_merge_dir(x_wt)).exists()
        await _git(x_wt, 'rebase', '--abort')

    async def test_a_rebase_git_refused_to_start_is_not_an_abort_failure(
        self, stacked: Stacked,
    ) -> None:
        x_wt, fork, onto = await _conflicting_own_commit(stacked)
        (x_wt / 'base.txt').write_text('dirty\n')

        result = await rebase_own_delta(_run, x_wt, onto=onto, cut=fork)

        assert not result.ok
        assert result.conflicted_paths == ()
        assert result.abort_failed is False
        assert (x_wt / 'base.txt').read_text() == 'dirty\n'


# ---------------------------------------------------------------------------
# restack_own_delta and restack_trial (task 10473), on the PRD row 42 scene:
# task/D is P's old tip plus d1, and P was rebuilt on a moved main.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def restack_scene(tmp_path: Path) -> RestackScene:
    return await build_restack_scene(await make_repo(tmp_path / 'repo'))


@pytest_asyncio.fixture
async def conflicting_restack_scene(tmp_path: Path) -> RestackScene:
    return await build_restack_scene(await make_repo(tmp_path / 'repo'), conflicting=True)


async def _restack(
    scene: RestackScene, ledger: StackBaseLedger | None = None,
    record: StackBaseRead | None = None,
) -> RestackResult:
    ledger = ledger or scene.ledger
    return await restack_own_delta(
        _run, scene.d_worktree,
        ledger=ledger, branch='task/D', onto=scene.p_new,
        record=record or await ledger.read('task/D'), upstream=scene.p_old,
    )


async def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    rc, _, _ = await _run(['git', 'merge-base', '--is-ancestor', ancestor, descendant], cwd=repo)
    return rc == 0


async def _assert_left_as_it_was(scene: RestackScene) -> None:
    assert await _rev_parse(scene.root, 'task/D') == scene.d_tip
    assert await scene.ledger.base_of('task/D') == scene.p_old


def _runner_failing_stack_record() -> GitRunner:
    async def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
        if cmd[1:2] == ['update-ref'] and any(
            arg.startswith('refs/dark-factory/stack-base/') for arg in cmd[2:]
        ):
            return 128, '', 'fatal: injected failure'
        return await _run(cmd, cwd=cwd)

    return run


@pytest.mark.asyncio
class TestRestackOwnDelta:
    async def test_the_own_delta_lands_on_the_new_tip_and_the_record_follows(
        self, restack_scene: RestackScene,
    ) -> None:
        scene = restack_scene

        result = await _restack(scene)

        new_tip = await _rev_parse(scene.root, 'task/D')
        assert result.outcome is RestackOutcome.RESTACKED
        assert (result.old_tip, result.old_base, result.new_tip) == (
            scene.d_tip, scene.p_old, new_tip,
        )
        assert (result.worktree, result.onto, result.upstream) == (
            scene.d_worktree, scene.p_new, scene.p_old,
        )
        assert not result.requeues and not result.blocks
        assert await _rev_parse(scene.root, 'task/D^') == scene.p_new
        diff = await _git(scene.root, 'diff', '--name-only', scene.p_new, 'task/D')
        assert set(diff.split()) == {D_FILE}
        assert not await _is_ancestor(scene.root, scene.p_old, 'task/D')
        assert await scene.ledger.read('task/D') == StackBaseRead(
            StackRecordState.RECORDED, scene.p_new,
        )

    async def test_a_conflict_leaves_the_branch_and_record_and_requeues(
        self, conflicting_restack_scene: RestackScene,
    ) -> None:
        scene = conflicting_restack_scene

        result = await _restack(scene)

        assert result.outcome is RestackOutcome.CONFLICT
        assert result.conflicted_paths == (P_FILE,)
        assert result.requeues and not result.blocks
        await _assert_left_as_it_was(scene)
        assert (await _git(scene.d_worktree, 'status', '--porcelain')).strip() == ''
        assert not (await _rebase_merge_dir(scene.d_worktree)).exists()

    async def test_a_dirty_tree_git_refuses_blocks_and_keeps_the_edit(
        self, restack_scene: RestackScene,
    ) -> None:
        scene = restack_scene
        (scene.d_worktree / D_FILE).write_text('uncommitted\n')

        result = await _restack(scene)

        assert result.outcome is RestackOutcome.REFUSED
        assert result.blocks and not result.requeues
        await _assert_left_as_it_was(scene)
        assert (scene.d_worktree / D_FILE).read_text() == 'uncommitted\n'

    async def test_an_unreadable_record_refuses_and_moves_nothing(
        self, restack_scene: RestackScene,
    ) -> None:
        scene = restack_scene
        unreadable = StackBaseRead(StackRecordState.UNREADABLE, detail='injected')

        result = await _restack(scene, record=unreadable)

        assert result.outcome is RestackOutcome.REFUSED
        assert result.blocks and not result.requeues
        assert 'injected' in result.detail
        await _assert_left_as_it_was(scene)

    async def test_a_failed_abort_blocks(
        self, conflicting_restack_scene: RestackScene, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        scene = conflicting_restack_scene
        fail_git(monkeypatch, tmp_path / 'shim' / 'bin', f'{_GUARDED_REBASE_ABORT}*')

        result = await _restack(scene)

        assert result.outcome is RestackOutcome.ABORT_FAILED
        assert result.blocks and not result.requeues
        await _git(scene.d_worktree, 'rebase', '--abort')

    async def test_a_record_that_does_not_read_back_rolls_the_branch_back(
        self, restack_scene: RestackScene,
    ) -> None:
        scene = restack_scene
        ledger = StackBaseLedger(scene.root, _runner_failing_stack_record())

        result = await _restack(scene, ledger)

        assert result.outcome is RestackOutcome.RECORD_FAILED
        assert result.blocks and not result.requeues
        await _assert_left_as_it_was(scene)
        assert (await _git(scene.d_worktree, 'status', '--porcelain')).strip() == ''


async def _trial(scene: RestackScene, *, tip: str | None = None) -> RestackTrial:
    return await restack_trial(
        _run, scene.root, base=scene.p_old, onto=scene.p_new, tip=tip or scene.d_tip,
    )


async def _observable_state(scene: RestackScene) -> tuple[str, str]:
    refs = await _git(scene.root, 'for-each-ref')
    status = await _git(scene.d_worktree, 'status', '--porcelain')
    return refs, status


@pytest.mark.asyncio
class TestRestackTrial:
    async def test_a_clean_replay_is_clean(self, restack_scene: RestackScene) -> None:
        trial = await _trial(restack_scene)

        assert trial.outcome is RestackTrialOutcome.CLEAN
        assert trial.conflicted_paths == ()

    async def test_a_conflicting_replay_names_the_path(
        self, conflicting_restack_scene: RestackScene,
    ) -> None:
        trial = await _trial(conflicting_restack_scene)

        assert trial.outcome is RestackTrialOutcome.CONFLICT
        assert trial.conflicted_paths == (P_FILE,)

    @pytest.mark.parametrize('conflicting', [False, True])
    async def test_the_trial_changes_nothing(self, tmp_path: Path, conflicting: bool) -> None:
        scene = await build_restack_scene(
            await make_repo(tmp_path / 'repo'), conflicting=conflicting,
        )
        before = await _observable_state(scene)

        await _trial(scene)

        assert await _observable_state(scene) == before

    async def test_an_unknown_object_is_unknown(self, restack_scene: RestackScene) -> None:
        trial = await _trial(restack_scene, tip='deadbeef' * 5)

        assert trial.outcome is RestackTrialOutcome.UNKNOWN
        assert trial.detail


def _result(
    outcome: RestackOutcome, *,
    new_tip: str | None = None, conflicted_paths: tuple[str, ...] = (),
) -> RestackResult:
    return RestackResult(
        outcome=outcome, branch='task/D', worktree=Path('/wt/D'),
        onto='b' * 40, upstream='a' * 40, old_tip='c' * 40, old_base='a' * 40,
        new_tip=new_tip, conflicted_paths=conflicted_paths, detail='why it stopped',
    )


class TestRestackResult:
    def test_restacked_without_a_new_tip_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            _result(RestackOutcome.RESTACKED)

    def test_conflict_without_a_conflicted_path_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            _result(RestackOutcome.CONFLICT)

    def test_a_conflict_maps_to_restack_conflict(self) -> None:
        result = _result(RestackOutcome.CONFLICT, conflicted_paths=(P_FILE,))

        failure = restack_failure(result)

        assert type(failure) is RestackConflict
        assert failure.result is result

    @pytest.mark.parametrize('outcome', [
        RestackOutcome.REFUSED, RestackOutcome.ABORT_FAILED, RestackOutcome.RECORD_FAILED,
    ])
    def test_every_other_stop_maps_to_restack_blocked(self, outcome: RestackOutcome) -> None:
        result = _result(outcome)

        failure = restack_failure(result)

        assert type(failure) is RestackBlocked
        assert failure.result is result
        message = str(failure)
        for named in ('task/D', 'b' * 40, 'c' * 40, str(outcome), 'why it stopped'):
            assert named in message

    def test_a_failed_abort_names_the_recovery(self) -> None:
        message = str(restack_failure(_result(RestackOutcome.ABORT_FAILED)))

        assert 'python -m orchestrator.rebase_recovery preflight --worktree /wt/D' in message
        assert 'git -C /wt/D -c rerere.enabled=false rebase --abort' in message

    def test_a_restacked_result_has_no_failure(self) -> None:
        with pytest.raises(ValueError):
            restack_failure(_result(RestackOutcome.RESTACKED, new_tip='d' * 40))
