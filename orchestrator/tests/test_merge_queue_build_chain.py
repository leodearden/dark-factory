"""Real-git tests for the deep merge-ahead chain builder (PRD β, task 3184).

Covers:
  step-01 RED  — ChainResult dataclass contract (fields, defaults, .depth)
  step-03 RED  — GitOps.merge_branch_into_worktree: caller-supplied worktree
  step-05 RED  — merge_branch_into_worktree conflict arm: abort + clean tip
  step-07 RED  — acquire_chain_build_lane / release_chain_build_lane seam
  step-09 RED  — SpeculativeMergeWorker.chain_snapshot() pure reader
  step-11 RED  — build_chain degenerate inputs touch zero worktrees
  step-13 RED  — build_chain builds a clean chain in ONE worktree
  step-15 RED  — build_chain truncation semantics + purity (decision #4)
                 (conflict / train / merge_error reasons, empty-prefix edge)
  step-17 RED  — "Already up to date." is a FAILURE, not a phantom link
                 (primitive: already_up_to_date; chain: 'already_merged')
  amend cy3    — an unreadable `git rev-parse HEAD` is a loud merge_error,
                 not a phantom EMPTY-STRING link (the same hazard as step-17
                 reached via an unchecked rc)
  task 4206    — the acquired lane must be at head_merge_commit before
                 anything is stacked on it ('lane_base_mismatch')

Reference: ``plans/deep-merge-ahead-prd.md``.

Harness notes (see plan pre-1):
  * ``orchestrator/pyproject.toml`` does NOT set ``asyncio_mode`` → pytest-asyncio
    runs STRICT, so ``@pytest.mark.asyncio`` is required on async test classes.
  * That same config turns "marked with @pytest.mark.asyncio but not an async
    function" into an ERROR — never put a sync ``test_*`` inside a marked class.
  * Real-git classes carry
    ``@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)`` because a chain of 3
    merges plus worktree creation is slow.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Literal

import pytest
from _interrupt_points import expire_deadline_once
from _merge_deep_scene import (
    _commit_seed_script,
    _count_spec_lane_acquires,
    _create_branch_editing,
    _make_config,
    _make_git_ops,
    _make_req,
    _rev_parse,
    _shared_txt_with,
    _worktree_names,
)
from _merge_deep_scene import git_repo as git_repo
from _orch_helpers import VERIFY_CLI_PER_TEST_TIMEOUT
from _seed_script_stubs import BLOCKING_TARGET_MODE_SEED_SCRIPT, arm_seed_block

from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import GitOps, _run
from orchestrator.merge_lane.intake import MERGE_LANES
from orchestrator.merge_lane.liveness import release_chain_build_lane
from orchestrator.merge_lane.types import GroupMergeRequest, QueuedBranch
from orchestrator.merge_lane.worker import (
    ItemLifecycleState,
    SpeculativeMergeWorker,
    build_chain,
)
from orchestrator.warm_lane_pool import LaneState

pytestmark = pytest.mark.medium

# ── worker / train-request helpers ───────────────────────────────────────────


def _registry_states(worker: SpeculativeMergeWorker) -> dict[str, ItemLifecycleState]:
    """The item-lifecycle registry's non-terminal map, read from the registry itself.

    ``snapshot()['entries']`` is NOT a usable stand-in here: its lane-buffer
    section hard-codes ``'queued'`` and excludes buffered ids from the
    registry-sourced section, so it stays identical whether or not
    ``chain_snapshot()`` registers or transitions a buffered item. The one
    private hop (``_lifecycle``) is a measured residual — the public surface
    that would remove it is task 5446's.

    EXCLUDES TERMINAL entries, so a regression that registered an item
    directly AT ``ItemLifecycleState.TERMINAL`` is outside what callers of
    this helper can see; a later TRANSITION to TERMINAL still shows up, as a
    key that disappears from the mapping.
    """
    return worker._lifecycle.non_terminal_items()


def _make_group_req(
    task_id: str,
    branch: str,
    config: OrchestratorConfig,
    git_repo: Path,
    *,
    member_task_ids: list[str] | None = None,
    lane: Literal['normal', 'high'] = 'normal',
) -> GroupMergeRequest:
    """Build a minimal GroupMergeRequest (train) for the truncation test."""
    qb = QueuedBranch.parse(branch, config.git.branch_prefix)

    async def _status_check(_ids: list[str]) -> dict[str, str]:
        return {}

    async def _mark_member_done(_tid: str, _sha: str) -> None:
        return None

    return GroupMergeRequest(
        task_id=task_id,
        branch=qb,
        worktree=git_repo,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
        lane=lane,
        train_id=f'train-{task_id}',
        member_task_ids=member_task_ids or [task_id],
        tip_branch=qb,
        tip_task_id=task_id,
        status_check=_status_check,
        mark_member_done=_mark_member_done,
    )


def _make_worker(git_ops: GitOps) -> SpeculativeMergeWorker:
    """Build a bare SpeculativeMergeWorker for unit tests (no harness wiring)."""
    return SpeculativeMergeWorker(git_ops, asyncio.Queue())


# ═══════════════════════════════════════════════════════════════════════════
# step-01: RED — ChainResult contract
# ═══════════════════════════════════════════════════════════════════════════


class TestChainResultContract:
    """ChainResult carries the PRD β contract shape.

    Plain sync class (no @pytest.mark.asyncio) — none of these need a loop,
    and a sync test inside a marked class is an ERROR under this file's
    filterwarnings config.
    """

    def test_chain_result_reexported_from_merge_queue(self):
        """ChainResult is reachable as orchestrator.merge_lane.worker.ChainResult.

        merge_queue is the module the PRD names and it already re-exports the
        merge_types names through its shim; a missing entry would break the
        `from orchestrator.merge_lane.worker import X` convention every consumer uses.

        This also covers ChainResult's residence in merge_types: it imports the
        name from BOTH modules and asserts identity, so a move out of
        merge_types fails here.
        """
        from orchestrator.merge_lane.types import ChainResult as MTChainResult
        from orchestrator.merge_lane.worker import ChainResult as MQChainResult

        assert MQChainResult is MTChainResult

    def test_links_and_tip_are_the_only_required_fields(self):
        """ChainResult(links=[], tip='abc123') constructs with no other args."""
        from orchestrator.merge_lane.types import ChainResult

        res = ChainResult(links=[], tip='abc123')
        assert res.links == []
        assert res.tip == 'abc123'

    def test_links_round_trip_task_id_sha_pairs(self):
        """links is a list[tuple[task_id, merge_commit]] in land order."""
        from orchestrator.merge_lane.types import ChainResult

        pairs = [('101', 'sha1'), ('102', 'sha2')]
        res = ChainResult(links=list(pairs), tip='sha2')
        assert res.links == pairs

    def test_optional_field_defaults(self):
        """truncated_at/truncated_reason/lane default None; lane_warm defaults False."""
        from orchestrator.merge_lane.types import ChainResult

        res = ChainResult(links=[], tip='abc123')
        assert res.truncated_at is None
        assert res.truncated_reason is None
        assert res.lane is None
        assert res.lane_warm is False
        assert res.link_tips == ()

    def test_depth_is_link_count(self):
        """.depth == len(links) — the value γ will emit as chain_items."""
        from orchestrator.merge_lane.types import ChainResult

        assert ChainResult(links=[], tip='x').depth == 0
        assert ChainResult(
            links=[('101', 'a'), ('102', 'b')], tip='b',
        ).depth == 2


# ═══════════════════════════════════════════════════════════════════════════
# step-03/05: RED — GitOps.merge_branch_into_worktree
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestMergeBranchIntoWorktree:
    """merge_branch_into_worktree merges into a CALLER-SUPPLIED worktree.

    The load-bearing divergence from ``merge_to_main``: that method calls
    ``_create_merge_worktree`` (git_ops.py:9319) on EVERY call, provisioning a
    fresh ``_merge-<hex8>`` worktree.  A ``for req in chain: merge_to_main(...)``
    loop would create k worktrees — directly violating this task's
    user-observable signal ("exactly one worktree used").
    """

    async def test_clean_merge_uses_the_supplied_worktree(self, git_repo: Path):
        """A clean merge lands in the passed worktree and creates none of its own."""
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'disjoint.txt', 'edit-101\n')
        main_sha = await _rev_parse(git_repo)

        before = await _worktree_names(git_ops)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        pre_head = await _rev_parse(wt)

        res = await git_ops.merge_branch_into_worktree(wt, '101')

        assert res.success is True
        assert res.conflicts is False
        assert res.merge_commit is not None
        # Stripped at the source — merge_to_main returns raw _run stdout with a
        # trailing newline, so this pins the divergence.
        assert res.merge_commit == res.merge_commit.strip()
        assert len(res.merge_commit) == 40
        # The SAME path passed in — not a fresh one.
        assert res.merge_worktree == wt
        assert res.pre_merge_sha == pre_head

        # ZERO worktrees created beyond the one the test itself made.
        assert await _worktree_names(git_ops) == before | {wt.name}

    async def test_clean_merge_is_a_two_parent_no_ff_merge(self, git_repo: Path):
        """HEAD == merge_commit, HEAD^1 == pre-merge tip, HEAD^2 == branch tip."""
        git_ops = _make_git_ops(git_repo)
        branch_tip = await _create_branch_editing(
            git_repo, 'task/101', 'disjoint.txt', 'edit-101\n',
        )
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        pre_head = await _rev_parse(wt)

        res = await git_ops.merge_branch_into_worktree(wt, '101')

        assert await _rev_parse(wt) == res.merge_commit
        assert await _rev_parse(wt, 'HEAD^1') == pre_head
        assert await _rev_parse(wt, 'HEAD^2') == branch_tip
        assert (wt / 'disjoint.txt').read_text() == 'edit-101\n'

    async def test_merge_subject_is_canonical(self, git_repo: Path):
        """Subject comes from shared.merge_subject.format_merge_subject — find_merge_marker depends on it."""
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'disjoint.txt', 'edit-101\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)

        await git_ops.merge_branch_into_worktree(wt, '101')

        _, subject, _ = await _run(['git', 'log', '-1', '--format=%s'], cwd=wt)
        assert subject.strip() == 'Merge task/101 into main'

    async def test_sequential_merges_reuse_the_same_worktree(self, git_repo: Path):
        """Two merges into one worktree give a linear first-parent chain."""
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        main_sha = await _rev_parse(git_repo)

        before = await _worktree_names(git_ops)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)

        res1 = await git_ops.merge_branch_into_worktree(wt, '101')
        assert res1.success is True
        res2 = await git_ops.merge_branch_into_worktree(wt, '102')
        assert res2.success is True
        assert res2.merge_worktree == wt

        # Linear first-parent chain in land order.
        assert await _rev_parse(wt, 'HEAD^1') == res1.merge_commit
        assert (wt / 'a.txt').read_text() == 'edit-101\n'
        assert (wt / 'b.txt').read_text() == 'edit-102\n'

        # Still exactly the one worktree the test created.
        assert await _worktree_names(git_ops) == before | {wt.name}
    # ── step-05: conflict arm ────────────────────────────────────────────────

    async def test_conflict_reports_and_leaves_worktree_clean_at_tip(
        self, git_repo: Path,
    ):
        """A textual conflict is reported AND the merge is aborted.

        Unlike ``merge_to_main`` (which RETAINS a conflicted worktree), the
        chain builder must leave the lane at the last clean tip so that tip is
        still verifiable — a residual conflicted index would poison it.
        """
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(
            git_repo, 'task/101', 'shared.txt', _shared_txt_with(1, 'from-101'),
        )
        await _create_branch_editing(
            git_repo, 'task/102', 'shared.txt', _shared_txt_with(1, 'from-102'),
        )
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)

        ok = await git_ops.merge_branch_into_worktree(wt, '101')
        assert ok.success is True
        tip = await _rev_parse(wt)
        assert tip == ok.merge_commit

        res = await git_ops.merge_branch_into_worktree(wt, '102')

        assert res.success is False
        assert res.conflicts is True
        assert res.merge_commit is None
        assert res.details
        assert 'shared.txt' in res.details
        assert res.merge_worktree == wt
        assert res.pre_merge_sha == tip

        # Worktree left clean AND at the tip.
        assert await _rev_parse(wt) == tip
        _, unmerged, _ = await _run(
            ['git', 'diff', '--name-only', '--diff-filter=U'], cwd=wt,
        )
        assert unmerged.strip() == ''
        rc, _, _ = await _run(['git', 'rev-parse', '--verify', '-q', 'MERGE_HEAD'], cwd=wt)
        assert rc != 0

    async def test_worktree_reusable_after_an_aborted_conflict(self, git_repo: Path):
        """A clean disjoint branch still merges after a conflict was aborted."""
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(
            git_repo, 'task/101', 'shared.txt', _shared_txt_with(1, 'from-101'),
        )
        await _create_branch_editing(
            git_repo, 'task/102', 'shared.txt', _shared_txt_with(1, 'from-102'),
        )
        await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)

        first = await git_ops.merge_branch_into_worktree(wt, '101')
        conflicted = await git_ops.merge_branch_into_worktree(wt, '102')
        assert conflicted.success is False

        third = await git_ops.merge_branch_into_worktree(wt, '103')
        assert third.success is True
        assert third.merge_commit is not None
        assert await _rev_parse(wt, 'HEAD^1') == first.merge_commit
        assert (wt / 'c.txt').read_text() == 'edit-103\n'

    async def test_missing_ref_fails_loudly_without_conflict(self, git_repo: Path):
        """A non-conflict merge failure is loud, conflicts=False, HEAD unchanged."""
        git_ops = _make_git_ops(git_repo)
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        tip = await _rev_parse(wt)

        res = await git_ops.merge_branch_into_worktree(wt, 'does-not-exist-999')

        assert res.success is False
        assert res.conflicts is False
        assert res.merge_commit is None
        assert res.details
        assert res.merge_worktree == wt
        assert await _rev_parse(wt) == tip

    # ── step-17: already-merged is a FAILURE, not a success ──────────────

    async def test_already_merged_branch_is_not_a_success(self, git_repo: Path):
        """A source already contained in the lane is NOT a successful merge.

        ``git merge --no-ff <ref-already-an-ancestor-of-HEAD>`` prints
        "Already up to date.", exits **rc=0**, and creates **NO commit**
        (verified empirically: HEAD byte-identical before/after, no
        MERGE_HEAD).  Reporting that as a success would hand back
        ``pre_merge_sha`` as if it were this item's merge commit, breaking the
        documented contract that ``merge_commit`` is "the stripped 40-char
        merge sha" of a NEW merge — and ``build_chain`` would then record a
        duplicate-sha link claiming the item landed when no merge commit for
        it exists.

        Unlike ``merge_to_main``, whose destination is a FRESH
        ``_merge-<hex8>`` at main HEAD where the case cannot arise, this
        method's destination is a REUSED lane whose HEAD advances with every
        chain item — so any queued branch already contained in the lane base,
        or merged earlier in the same chain, hits it.
        """
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)

        first = await git_ops.merge_branch_into_worktree(wt, '101')
        assert first.success is True
        tip = await _rev_parse(wt)
        assert tip == first.merge_commit

        res = await git_ops.merge_branch_into_worktree(wt, '101')

        # The load-bearing assertion: this is what makes build_chain TRUNCATE
        # instead of recording a phantom link.
        assert res.success is False
        # An already-merged branch is NOT a textual conflict.
        assert res.conflicts is False
        # Never hand back a sha that is not a new merge commit.
        assert res.merge_commit is None
        # Assert the structured discriminator, NOT a substring of git's
        # message: string-sniffing stdout would be locale- and
        # version-fragile, and violates structured-facts-at-failure.
        assert res.already_up_to_date is True
        assert res.pre_merge_sha == tip
        assert res.merge_worktree == wt
        # The diagnostic names WHICH source was already up to date.
        assert '101' in res.details

        # Worktree untouched and still usable — nothing was started, so there
        # is nothing to abort and the lane is not wedged.
        assert await _rev_parse(wt) == tip
        rc, _, _ = await _run(['git', 'rev-parse', '--verify', '-q', 'MERGE_HEAD'], cwd=wt)
        assert rc != 0
        nxt = await git_ops.merge_branch_into_worktree(wt, '102')
        assert nxt.success is True
        assert nxt.already_up_to_date is False
        assert await _rev_parse(wt, 'HEAD^1') == tip

    async def test_genuine_merge_is_not_flagged_already_up_to_date(
        self, git_repo: Path,
    ):
        """Negative control: the sha-equality check must not over-trigger.

        ``--no-ff`` of a NON-ancestor always creates a commit, so
        ``post != pre`` is guaranteed on the clean path.  This pins that, so
        the already-up-to-date check cannot silently break genuine merges.
        """
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        pre = await _rev_parse(wt)

        res = await git_ops.merge_branch_into_worktree(wt, '101')

        assert res.success is True
        assert res.already_up_to_date is False
        assert res.merge_commit is not None
        assert res.pre_merge_sha == pre
        assert res.merge_commit != res.pre_merge_sha


# ═══════════════════════════════════════════════════════════════════════════
# step-07: RED — acquire_chain_build_lane / release_chain_build_lane
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestChainBuildLane:
    """The chain-build worktree-routing seam in merge_liveness.py."""

    async def test_seam_is_reexported_through_merge_queue(self):
        """Both names are reachable via merge_queue's merge_liveness shim.

        merge_queue.py re-exports every merge_liveness name; a missing entry
        is a real regression for `from orchestrator.merge_lane.worker import X`
        importers, which is the house convention.
        """
        from orchestrator.merge_lane.liveness import (
            acquire_chain_build_lane,
            release_chain_build_lane,
        )
        from orchestrator.merge_lane.worker import (
            acquire_chain_build_lane as mq_acquire,
        )
        from orchestrator.merge_lane.worker import (
            release_chain_build_lane as mq_release,
        )

        assert mq_acquire is acquire_chain_build_lane
        assert mq_release is release_chain_build_lane

    async def test_warm_path_assigns_a_spec_lane(self, git_repo: Path):
        """Pool ON → a warm _spec-0 lane checked out at the base commit."""
        from orchestrator.merge_lane.liveness import (
            acquire_chain_build_lane,
            release_chain_build_lane,
        )
        from orchestrator.warm_lane_pool import LaneState

        git_ops = _make_git_ops(git_repo, pool=True, size=1)
        config = _make_config(git_repo)
        head_sha = await _rev_parse(git_repo)

        lane, warm = await acquire_chain_build_lane(git_ops, config, head_sha)

        assert warm is True
        assert lane is not None
        assert lane == git_ops.worktree_base / '_spec-0'
        assert await git_ops._is_registered_worktree(lane)
        assert await _rev_parse(lane) == head_sha
        assert git_ops.spec_warm_lane_pool is not None
        assert git_ops.spec_warm_lane_pool.state(lane) is LaneState.ASSIGNED

        await release_chain_build_lane(git_ops, lane, warm=warm)

        # Warm release: pool FREE, worktree retained (target/ stays warm).
        assert git_ops.spec_warm_lane_pool.state(lane) is LaneState.FREE
        assert await git_ops._is_registered_worktree(lane)

    async def test_cold_path_when_pool_knob_off(self, git_repo: Path):
        """Pool OFF → an ephemeral _merge- worktree, warm=False, removed on release."""
        from orchestrator.merge_lane.liveness import (
            acquire_chain_build_lane,
            release_chain_build_lane,
        )

        git_ops = _make_git_ops(git_repo, pool=False)
        config = _make_config(git_repo)
        assert git_ops.spec_warm_lane_pool is None
        head_sha = await _rev_parse(git_repo)

        lane, warm = await acquire_chain_build_lane(git_ops, config, head_sha)

        assert warm is False
        assert lane is not None
        assert lane.name.startswith('_merge-')
        assert await _rev_parse(lane) == head_sha

        await release_chain_build_lane(git_ops, lane, warm=False)
        assert lane.name not in await _worktree_names(git_ops)

    async def test_refuses_the_serial_merge_verify_lane(
        self, git_repo: Path, monkeypatch, caplog,
    ):
        """Fail-closed: never borrow the serial _merge-verify lane.

        Chain dispatch is spec-lane-side and structurally exempt from DF-3071's
        serial-head admission gate.  Silently borrowing _merge-verify would make
        the chain build contend with the serial head verify, and 3071's guard
        would then read the lane BUSY and defer the fleet.
        """
        import logging

        from orchestrator.git_ops import PERSISTENT_MERGE_WORKTREE_NAME
        from orchestrator.merge_lane.liveness import acquire_chain_build_lane

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head_sha = await _rev_parse(git_repo)
        serial = git_ops.worktree_base / PERSISTENT_MERGE_WORKTREE_NAME

        async def _fake_acquire(_merge_commit: str) -> tuple[Path, bool]:
            return serial, True

        monkeypatch.setattr(git_ops, 'acquire_spec_lane', _fake_acquire)

        # NOTE — the emitting code lives in orchestrator/merge_lane/liveness.py,
        # which logs under the lane's one logger name, 'orchestrator.merge_lane'
        # (every merge-lane module does), so the whole merge subsystem stays
        # one configurable channel.  Do NOT "correct" this to a per-module
        # name such as 'orchestrator.merge_lane.liveness' — no logger by that
        # name is ever used, so the level would be raised on the wrong object
        # and the emitter assertion below would fail.
        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            lane, warm = await acquire_chain_build_lane(git_ops, config, head_sha)

        assert lane is None
        assert warm is False
        # Loud refusal, not a silent None — and pin the EMITTER, so this cannot
        # start passing on some unrelated WARNING that happens to name the lane.
        assert any(
            PERSISTENT_MERGE_WORKTREE_NAME in r.getMessage()
            and r.name == 'orchestrator.merge_lane'
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )

    async def test_normal_spec_lane_does_not_trip_the_guard(self, git_repo: Path):
        """Negative control: a normal _spec-0 resolution is accepted."""
        from orchestrator.merge_lane.liveness import (
            acquire_chain_build_lane,
            release_chain_build_lane,
        )

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head_sha = await _rev_parse(git_repo)

        lane, warm = await acquire_chain_build_lane(git_ops, config, head_sha)

        assert lane is not None
        assert lane.name == '_spec-0'
        assert warm is True
        await release_chain_build_lane(git_ops, lane, warm=warm)

    async def test_acquire_never_raises(self, git_repo: Path, monkeypatch):
        """A lane hiccup degrades to (None, False), never into the dispatch loop."""
        from orchestrator.merge_lane.liveness import acquire_chain_build_lane

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head_sha = await _rev_parse(git_repo)

        async def _boom(_merge_commit: str) -> tuple[Path, bool]:
            raise RuntimeError('lane provisioning exploded')

        monkeypatch.setattr(git_ops, 'acquire_spec_lane', _boom)

        lane, warm = await acquire_chain_build_lane(git_ops, config, head_sha)

        assert lane is None
        assert warm is False

    async def test_release_of_none_is_a_noop(self, git_repo: Path):
        """release_chain_build_lane(None) lets callers release unconditionally."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane

        git_ops = _make_git_ops(git_repo)
        await release_chain_build_lane(git_ops, None, warm=False)
        await release_chain_build_lane(git_ops, None, warm=True)


# ═══════════════════════════════════════════════════════════════════════════
# step-09: RED — SpeculativeMergeWorker.chain_snapshot()
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestChainSnapshot:
    """chain_snapshot() returns queued items in pick order without mutating."""

    async def test_returns_merge_request_objects_not_ids(self, git_repo: Path):
        """Contrast with unfrozen_suffix(), which returns request_id strings."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        reqs = [_make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)]
        worker._intake.replace_lane('normal', reqs)

        snap = worker.chain_snapshot()

        assert isinstance(snap, tuple)
        assert len(snap) == 3
        for got, want in zip(snap, reqs, strict=True):
            assert got is want

    async def test_is_the_merge_request_typed_twin_of_unfrozen_suffix(
        self, git_repo: Path,
    ):
        """The headline ordering invariant: same order as unfrozen_suffix()."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        worker._intake.replace_lane('high', [
            _make_req('201', '201', config, git_repo, lane='high'),
            _make_req('202', '202', config, git_repo, lane='high'),
        ])
        worker._intake.replace_lane('normal', [
            _make_req('101', '101', config, git_repo),
            _make_req('102', '102', config, git_repo),
        ])

        assert tuple(
            r.request_id for r in worker.chain_snapshot()
        ) == worker.unfrozen_suffix()

    async def test_high_lane_precedes_normal_lane(self, git_repo: Path):
        """Lane priority matches MERGE_LANES = ('high', 'normal')."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        hi = _make_req('201', '201', config, git_repo, lane='high')
        lo = _make_req('101', '101', config, git_repo)
        # Append the normal-lane item FIRST to prove lane order, not insert order.
        worker._intake.buffer_owned_request(lo)
        worker._intake.buffer_owned_request(hi)

        assert [r.task_id for r in worker.chain_snapshot()] == ['201', '101']

    async def test_fifo_within_lane_not_aging_key_order(self, git_repo: Path):
        """Append order wins over merge_first_enqueued_at (the requeue case).

        `_note_requeue` re-appends at the deque TAIL while retaining an old
        `merge_first_enqueued_at`, so aging order genuinely diverges from FIFO.
        Sorting by `_aging_key` here would disagree with BOTH order authorities
        (unfrozen_suffix iterates the deque directly; pop_next_pickable scans
        FIFO and degrades to buf[0] on an empty conflict graph) and would break
        the contiguous-prefix property δ's in-order CAS walk depends on.
        """
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        first = _make_req('101', '101', config, git_repo)
        second = _make_req('102', '102', config, git_repo)
        # Opposite order to the append order: `second` looks OLDER by aging key.
        first.merge_first_enqueued_at = 2000.0
        second.merge_first_enqueued_at = 1000.0
        worker._intake.replace_lane('normal', [first, second])

        assert [r.task_id for r in worker.chain_snapshot()] == ['101', '102']

    async def test_does_not_mutate_the_lane_buffers(self, git_repo: Path):
        """Nothing is popped — build_chain must be pure w.r.t. queue state."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        worker._intake.replace_lane('normal', [
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        ])
        before = [worker._intake.buffered(lane) for lane in MERGE_LANES]

        worker.chain_snapshot()

        assert [worker._intake.buffered(lane) for lane in MERGE_LANES] == before

    async def test_fires_no_lifecycle_transition(self, git_repo: Path):
        """Contrast with pop_next_pickable, which fires LANE_BUFFERED→MERGING."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        worker._intake.replace_lane('normal', [
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102)
        ])
        before = _registry_states(worker)

        worker.chain_snapshot()

        assert _registry_states(worker) == before

    async def test_is_idempotent(self, git_repo: Path):
        """Two consecutive calls return equal tuples."""
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        worker._intake.replace_lane('normal', [
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102)
        ])

        assert worker.chain_snapshot() == worker.chain_snapshot()

    async def test_empty_queue_returns_empty_tuple(self, git_repo: Path):
        git_ops = _make_git_ops(git_repo)
        worker = _make_worker(git_ops)

        assert worker.chain_snapshot() == ()

    async def test_halted_lanes_are_excluded(self, git_repo: Path):
        """A halted lane's items are not dispatchable, so they cannot chain.

        Matches pop_next_pickable's is_lane_halted skip.  This is the one
        deliberate divergence from unfrozen_suffix(), which reports the whole
        buffer region regardless of halt state — chaining an item the pipeline
        cannot land would build an unlandable tip.
        """
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        worker._intake.buffer_owned_request(
            _make_req('201', '201', config, git_repo, lane='high'),
        )
        worker._intake.buffer_owned_request(_make_req('101', '101', config, git_repo))
        worker.halt_lane('high', 'test halt')
        assert worker.is_lane_halted('high')

        assert [r.task_id for r in worker.chain_snapshot()] == ['101']


class TestChainSnapshotIsSync:
    """chain_snapshot is pure/synchronous — callable with no running loop.

    Unmarked (sync) class: a sync test_* inside an @pytest.mark.asyncio class
    is an ERROR under this file's filterwarnings config.  Uses function
    introspection plus an empty-buffer call rather than staging requests,
    because _make_req needs a running loop — which would defeat the point.
    """

    def test_chain_snapshot_is_not_a_coroutine_function(self):
        import asyncio as _asyncio

        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        assert not _asyncio.iscoroutinefunction(
            SpeculativeMergeWorker.chain_snapshot,
        )

    def test_callable_with_no_running_event_loop(self, git_repo: Path):
        """An empty-buffer call returns () outside any event loop.

        Same contract as frozen_prefix / unfrozen_suffix / frozen_prefix_tip /
        pop_next_pickable, so chain_snapshot stays callable from snapshot().
        """
        import asyncio as _asyncio

        with pytest.raises(RuntimeError):
            _asyncio.get_running_loop()

        worker = _make_worker(_make_git_ops(git_repo))

        assert worker.chain_snapshot() == ()


# ═══════════════════════════════════════════════════════════════════════════
# step-11: RED — build_chain degenerate inputs
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainDegenerate:
    """Degenerate inputs return an empty ChainResult and touch ZERO worktrees.

    The cap=0 case is the structural expression of α's kill switch at the
    builder level: no worktree is provisioned and no git command runs.
    """

    async def _assert_empty_and_untouched(
        self, git_ops: GitOps, res, head: str, before: set[str], calls: list[str],
    ) -> None:
        from orchestrator.warm_lane_pool import LaneState

        assert res.links == []
        assert res.tip == head
        assert res.truncated_at is None
        assert res.truncated_reason is None
        assert res.depth == 0
        # An empty result NEVER holds a lane, so a caller that skips the
        # release on the empty path cannot leak one.
        assert res.lane is None
        assert res.lane_warm is False
        assert await _worktree_names(git_ops) == before
        assert calls == []
        assert git_ops.spec_warm_lane_pool is not None
        assert all(
            git_ops.spec_warm_lane_pool.state(lane) is LaneState.FREE
            for lane in git_ops.spec_warm_lane_pool.lane_paths()
        )

    async def test_cap_zero_is_the_kill_switch(self, git_repo: Path, monkeypatch):
        """cap=0 (α's shipped default) provisions nothing and runs no git."""
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        calls = _count_spec_lane_acquires(git_ops, monkeypatch)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=0, target_depth=3)

        await self._assert_empty_and_untouched(git_ops, res, head, before, calls)

    async def test_target_depth_zero(self, git_repo: Path, monkeypatch):
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        calls = _count_spec_lane_acquires(git_ops, monkeypatch)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=0)

        await self._assert_empty_and_untouched(git_ops, res, head, before, calls)

    async def test_empty_queue_snapshot(self, git_repo: Path, monkeypatch):
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        calls = _count_spec_lane_acquires(git_ops, monkeypatch)

        res = await build_chain(git_ops, (), head, cap=6, target_depth=3)

        await self._assert_empty_and_untouched(git_ops, res, head, before, calls)

    async def test_negative_cap_is_treated_as_zero(self, git_repo: Path, monkeypatch):
        """Defensive: α's validator is ge=0, but a direct call must not misbehave."""
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        calls = _count_spec_lane_acquires(git_ops, monkeypatch)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=-1, target_depth=3)

        await self._assert_empty_and_untouched(git_ops, res, head, before, calls)

    async def test_lane_acquisition_failure_returns_empty(
        self, git_repo: Path, monkeypatch,
    ):
        """acquire_chain_build_lane -> (None, False) yields the empty result."""
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        head = await _rev_parse(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        before = await _worktree_names(git_ops)

        async def _boom(_merge_commit: str):
            raise RuntimeError('lane provisioning exploded')

        monkeypatch.setattr(git_ops, 'acquire_spec_lane', _boom)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=1)

        assert res.links == []
        assert res.tip == head
        assert res.lane is None
        assert res.lane_warm is False
        assert await _worktree_names(git_ops) == before

    async def test_depth_is_clamped_to_snapshot_length(self, git_repo: Path):
        """depth == min(len(snapshot), cap, target_depth) — a 1-item chain builds."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        head = await _rev_parse(git_repo)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=99)

        assert [tid for tid, _ in res.links] == ['101']
        assert res.depth == 1
        assert res.tip == res.links[0][1]
        # A depth stop is not a truncation.
        assert res.truncated_at is None
        assert res.truncated_reason is None
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)


# ═══════════════════════════════════════════════════════════════════════════
# step-13: RED — build_chain clean chain in ONE worktree
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainClean:
    """A clean 3-item chain builds in exactly one worktree."""

    async def _three_disjoint_branches(self, git_repo: Path) -> list[str]:
        return [
            await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n'),
            await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n'),
            await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n'),
        ]

    async def test_clean_chain_from_main_sha_head(self, git_repo: Path, monkeypatch):
        """head == main_sha (the frozen-prefix-empty variant of frozen_prefix_tip)."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain
        from orchestrator.warm_lane_pool import LaneState

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        tips = await self._three_disjoint_branches(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        calls = _count_spec_lane_acquires(git_ops, monkeypatch)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        # Order and identity.
        assert [tid for tid, _ in res.links] == ['101', '102', '103']
        shas = [sha for _, sha in res.links]
        assert len(set(shas)) == 3
        for sha in shas:
            assert len(sha) == 40
            assert sha == sha.strip()

        assert res.tip == shas[-1]
        assert res.depth == 3
        assert res.truncated_at is None
        assert res.truncated_reason is None

        # Exactly ONE worktree used — this task's headline signal.
        added = await _worktree_names(git_ops) - before
        assert added == {'_spec-0'}
        assert len(calls) == 1

        # Lane ownership on the success path: γ verifies the tip in place.
        assert res.lane is not None
        assert res.lane == git_ops.worktree_base / '_spec-0'
        assert res.lane_warm is True
        assert git_ops.spec_warm_lane_pool is not None
        assert git_ops.spec_warm_lane_pool.state(res.lane) is LaneState.ASSIGNED

        # Cumulative tree correctness — the chain is a real superset, which is
        # why ONE verify can authorise the whole prefix.
        assert await _rev_parse(res.lane) == res.tip
        assert (res.lane / 'a.txt').read_text() == 'edit-101\n'
        assert (res.lane / 'b.txt').read_text() == 'edit-102\n'
        assert (res.lane / 'c.txt').read_text() == 'edit-103\n'

        # Linear first-parent history in land order; second parent = branch tip.
        assert await _rev_parse(res.lane, f'{shas[2]}^1') == shas[1]
        assert await _rev_parse(res.lane, f'{shas[1]}^1') == shas[0]
        assert await _rev_parse(res.lane, f'{shas[0]}^1') == head
        for sha, tip in zip(shas, tips, strict=True):
            assert await _rev_parse(res.lane, f'{sha}^2') == tip

        # The documented release path works end to end.
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)
        assert git_ops.spec_warm_lane_pool.state(res.lane) is LaneState.FREE

    async def test_clean_chain_from_a_frozen_merge_commit_head(self, git_repo: Path):
        """head == a prior merge commit (the frozen-prefix-non-empty variant)."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/100', 'z.txt', 'edit-100\n')
        await self._three_disjoint_branches(git_repo)
        main_sha = await _rev_parse(git_repo)

        # Mimic frozen_prefix_tip: the newest frozen item's merge commit.
        seed_wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        seeded = await git_ops.merge_branch_into_worktree(seed_wt, '100')
        assert seeded.success is True
        head = seeded.merge_commit
        assert head is not None
        await git_ops.cleanup_merge_worktree(seed_wt)

        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert [tid for tid, _ in res.links] == ['101', '102', '103']
        assert res.truncated_at is None
        assert res.lane is not None
        assert await _rev_parse(res.lane, f'{res.links[0][1]}^1') == head
        # The frozen head's own content is still present under the chain tip.
        assert (res.lane / 'z.txt').read_text() == 'edit-100\n'
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_target_depth_stop_is_not_a_truncation(self, git_repo: Path):
        """cap=6, target_depth=2 over a 3-item snapshot → first two, no truncation."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await self._three_disjoint_branches(git_repo)
        head = await _rev_parse(git_repo)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=2)

        assert [tid for tid, _ in res.links] == ['101', '102']
        assert res.tip == res.links[1][1]
        assert res.truncated_at is None
        assert res.truncated_reason is None
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_cap_stop_is_not_a_truncation(self, git_repo: Path):
        """cap=2, target_depth=6 over a 3-item snapshot → first two, no truncation."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await self._three_disjoint_branches(git_repo)
        head = await _rev_parse(git_repo)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=2, target_depth=6)

        assert [tid for tid, _ in res.links] == ['101', '102']
        assert res.truncated_at is None
        assert res.truncated_reason is None
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_each_link_records_the_branch_tip_it_merged(self, git_repo: Path):
        """link_tips is parallel to links: each link's branch tip, its merge's ^2."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await self._three_disjoint_branches(git_repo)
        head = await _rev_parse(git_repo)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert isinstance(res.link_tips, tuple)
        assert len(res.link_tips) == len(res.links)
        for (task_id, merge_commit), tip in zip(res.links, res.link_tips, strict=True):
            assert tip == await _rev_parse(git_repo, f'task/{task_id}')
            assert tip == await _rev_parse(git_repo, f'{merge_commit}^2')
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_a_link_tip_read_of_a_commit_with_no_second_parent_keeps_gits_reason(
        self, git_repo: Path,
    ):
        """The tip read raises GitReadFailed, which build_chain's lane-releasing except takes."""
        from orchestrator.merge_lane.git_read import GitReadFailed, second_parents

        git_ops = _make_git_ops(git_repo)
        not_a_merge = await _rev_parse(git_repo)

        with pytest.raises(GitReadFailed) as caught:
            await second_parents(git_ops, (not_a_merge,))

        assert f'{not_a_merge}^2' in caught.value.command
        assert caught.value.stderr.strip()


# ═══════════════════════════════════════════════════════════════════════════
# step-15: RED — build_chain truncation semantics + purity (decision #4)
# ═══════════════════════════════════════════════════════════════════════════


def _spy_merges(git_ops: GitOps, monkeypatch) -> list[str]:
    """Record the bare branch id of every merge ATTEMPT, in order.

    Proves the chain is a contiguous PREFIX: an item past the truncation
    point must never even be attempted, since a hole in ``links`` would
    break δ's in-order CAS walk.
    """
    calls: list[str] = []
    original = git_ops.merge_branch_into_worktree

    def _recording(worktree: Path, branch: str):
        calls.append(branch)
        return original(worktree, branch)

    monkeypatch.setattr(git_ops, 'merge_branch_into_worktree', _recording)
    return calls


def _spy_merge_attempt_events(monkeypatch) -> list[tuple[str, object]]:
    """Replace ``merge_queue._emit_merge_attempt`` with a recorder.

    Ruled residual (esc-5029-12): ``build_chain`` takes no event store and
    ``_emit_merge_attempt`` sits behind none of the injected ports, so a
    dotted-path spy on the module global is the only seam that can observe
    an emit from inside the chain builder. ``store.events`` on a worker
    constructed only for ``chain_snapshot()`` cannot.
    """
    from orchestrator.merge_lane import worker as _mq

    calls: list[tuple[str, object]] = []

    def _recording(_event_store, task_id, outcome, **_kw) -> None:
        calls.append((task_id, outcome))

    monkeypatch.setattr(_mq, '_emit_merge_attempt', _recording)
    return calls


def _spy_note_conflict_detected(monkeypatch) -> list[str]:
    """Replace ``SpeculativeMergeWorker._note_conflict_detected`` with a recorder.

    ``classify_and_merge`` calls it on its conflict arm; calling it from the
    chain builder would feed the conflict-graph / thrash machinery from a
    non-genuine conflict (one against an UNLANDED predecessor).
    """
    calls: list[str] = []

    def _recording(_self, request_id: str) -> None:
        calls.append(request_id)

    monkeypatch.setattr(
        SpeculativeMergeWorker, '_note_conflict_detected', _recording,
    )
    return calls


async def _is_ancestor(cwd: Path, maybe_ancestor: str, descendant: str) -> bool:
    rc, _, _ = await _run(
        ['git', 'merge-base', '--is-ancestor', maybe_ancestor, descendant],
        cwd=cwd,
    )
    return rc == 0


async def _assert_lane_clean_at(lane: Path, tip: str) -> None:
    """The lane is at *tip* with no unmerged paths and no in-progress merge."""
    assert await _rev_parse(lane) == tip
    _, unmerged, _ = await _run(
        ['git', 'diff', '--name-only', '--diff-filter=U'], cwd=lane,
    )
    assert unmerged.strip() == ''
    rc, _, _ = await _run(['git', 'rev-parse', '--verify', '-q', 'MERGE_HEAD'], cwd=lane)
    assert rc != 0


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainTruncation:
    """The task's headline signal: clean prefix, conflicted item UNTOUCHED, ONE worktree.

    "Untouched" is the load-bearing half (PRD decision #4).  A chain conflict
    at position j may be a conflict with an *unlanded* predecessor, so item j
    must take its normal sequential path later — which it cannot if the
    builder has already resolved its future, emitted a ``merge_attempt``, or
    fed the conflict-graph machinery on its behalf.
    """

    async def _conflicting_trio(self, git_repo: Path) -> list[str]:
        """101 and 102 both rewrite shared.txt line 1; 103 is disjoint/clean."""
        return [
            await _create_branch_editing(
                git_repo, 'task/101', 'shared.txt', _shared_txt_with(1, 'from-101'),
            ),
            await _create_branch_editing(
                git_repo, 'task/102', 'shared.txt', _shared_txt_with(1, 'from-102'),
            ),
            await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n'),
        ]

    # ── A. textual-conflict truncation ───────────────────────────────────

    async def test_conflict_truncates_at_the_clean_prefix(
        self, git_repo: Path, monkeypatch,
    ):
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        tips = await self._conflicting_trio(git_repo)
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)
        acquires = _count_spec_lane_acquires(git_ops, monkeypatch)
        merges = _spy_merges(git_ops, monkeypatch)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        # The clean prefix only.
        assert [tid for tid, _ in res.links] == ['101']
        assert res.tip == res.links[0][1]
        assert res.depth == 1
        assert res.truncated_at == '102'
        assert res.truncated_reason == 'conflict'

        # 103 was never ATTEMPTED — a contiguous prefix, not a gap-filling scan.
        assert merges == ['101', '102']
        assert res.lane is not None
        assert not await _is_ancestor(res.lane, tips[2], res.tip)
        assert await _is_ancestor(res.lane, tips[0], res.tip)

        # The lane is clean and verifiable AT the tip: the aborted 102 merge
        # left no unmerged index behind to poison γ's verify.
        await _assert_lane_clean_at(res.lane, res.tip)

        # Exactly ONE worktree for the whole chain.
        assert await _worktree_names(git_ops) - before == {'_spec-0'}
        assert len(acquires) == 1

        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    # ── B. purity: the conflicted item is UNTOUCHED ──────────────────────

    async def test_resolves_no_future(self, git_repo: Path, monkeypatch):
        """102's future stays pending — it may only conflict with UNLANDED 101."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await self._conflicting_trio(git_repo)
        head = await _rev_parse(git_repo)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert res.truncated_at == '102'
        assert all(not r.result.done() for r in snap)
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_emits_no_merge_attempt_event(self, git_repo: Path, monkeypatch):
        """No merge_attempt emit from inside build_chain — it would be a false report.

        Observed through the ``_emit_merge_attempt`` spy: build_chain holds no
        event store, so the worker's store is not a seam here (the worker
        exists only to produce ``chain_snapshot()``).
        """
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        emitted = _spy_merge_attempt_events(monkeypatch)
        await self._conflicting_trio(git_repo)
        head = await _rev_parse(git_repo)
        worker._intake.replace_lane('normal', [
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        ])

        res = await build_chain(
            git_ops, worker.chain_snapshot(), head, cap=6, target_depth=3,
        )

        assert res.truncated_at == '102'
        assert emitted == []
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_does_not_mutate_queue_state(self, git_repo: Path, monkeypatch):
        """Buffers, lifecycle states and the drift/conflict machinery untouched."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        worker = _make_worker(git_ops)
        noted = _spy_note_conflict_detected(monkeypatch)
        await self._conflicting_trio(git_repo)
        head = await _rev_parse(git_repo)
        worker._intake.replace_lane('normal', [
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        ])
        buffers_before = {lane: worker._intake.buffered(lane) for lane in MERGE_LANES}
        lifecycle_before = _registry_states(worker)

        res = await build_chain(
            git_ops, worker.chain_snapshot(), head, cap=6, target_depth=3,
        )

        assert res.truncated_at == '102'
        # Object identity AND order, not just equality.
        after = {lane: worker._intake.buffered(lane) for lane in MERGE_LANES}
        assert after.keys() == buffers_before.keys()
        for lane_name, items in buffers_before.items():
            assert len(after[lane_name]) == len(items)
            for got, want in zip(after[lane_name], items, strict=True):
                assert got is want
        assert _registry_states(worker) == lifecycle_before
        assert noted == []
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_rebuild_is_stable(self, git_repo: Path):
        """Invalidation is rebuild-per-round, so a repeat build must be stable.

        Compares task_ids and the tip TREE rather than raw shas: committer
        timestamps advance between rounds, so the merge shas legitimately
        differ while the content does not.
        """
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await self._conflicting_trio(git_repo)
        head = await _rev_parse(git_repo)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        first = await build_chain(git_ops, snap, head, cap=6, target_depth=3)
        assert first.lane is not None
        tree_first = await _rev_parse(first.lane, f'{first.tip}^{{tree}}')
        await release_chain_build_lane(git_ops, first.lane, warm=first.lane_warm)

        second = await build_chain(git_ops, snap, head, cap=6, target_depth=3)
        assert second.lane is not None
        tree_second = await _rev_parse(second.lane, f'{second.tip}^{{tree}}')

        assert [tid for tid, _ in second.links] == [tid for tid, _ in first.links]
        assert second.truncated_at == first.truncated_at
        assert second.truncated_reason == first.truncated_reason
        assert tree_second == tree_first
        assert all(not r.result.done() for r in snap)
        await release_chain_build_lane(git_ops, second.lane, warm=second.lane_warm)

    # ── C. truncation at a train (GroupMergeRequest) ─────────────────────

    async def test_truncates_at_a_group_merge_request(
        self, git_repo: Path, monkeypatch,
    ):
        """A train is landed by _do_train_merge, never chained as a plain item.

        All three items here are textually CLEAN, so a missing guard shows up
        as a 3-link chain rather than as an incidental conflict.
        """
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/199', 'd.txt', 'edit-199\n')
        await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
        head = await _rev_parse(git_repo)
        merges = _spy_merges(git_ops, monkeypatch)
        train = _make_group_req(
            '199', '199', config, git_repo, member_task_ids=['198', '199'],
        )
        snap = (
            _make_req('101', '101', config, git_repo),
            train,
            _make_req('103', '103', config, git_repo),
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert [tid for tid, _ in res.links] == ['101']
        assert res.truncated_at == '199'
        assert res.truncated_reason == 'train_request'
        # The train is not merged, and 103 behind it is not skipped past.
        assert merges == ['101']
        assert not train.result.done()
        assert all(not r.result.done() for r in snap)
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    # ── D. non-conflict merge error is a DISTINCT reason ─────────────────

    async def test_missing_ref_truncates_as_merge_error(
        self, git_repo: Path, monkeypatch,
    ):
        """A broken ref must not be reported as a textual conflict.

        Conflating the two would hide a genuine fault behind the chain's most
        common benign outcome (loud-over-silent-degradation).
        """
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
        head = await _rev_parse(git_repo)
        merges = _spy_merges(git_ops, monkeypatch)
        # No task/102 branch is ever created.
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert [tid for tid, _ in res.links] == ['101']
        assert res.truncated_at == '102'
        assert res.truncated_reason == 'merge_error'
        assert merges == ['101', '102']
        assert res.lane is not None
        await _assert_lane_clean_at(res.lane, res.tip)
        assert all(not r.result.done() for r in snap)
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    # ── E. the first item conflicts: empty prefix holds NO lane ──────────

    async def test_first_item_conflicts_yields_empty_and_releases_the_lane(
        self, git_repo: Path,
    ):
        """head already carries the edit 101 conflicts with → zero links."""
        from orchestrator.merge_lane.worker import build_chain
        from orchestrator.warm_lane_pool import LaneState

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(
            git_repo, 'task/100', 'shared.txt', _shared_txt_with(1, 'from-100'),
        )
        await _create_branch_editing(
            git_repo, 'task/101', 'shared.txt', _shared_txt_with(1, 'from-101'),
        )
        main_sha = await _rev_parse(git_repo)

        # Mimic frozen_prefix_tip: head is 100's merge commit, already holding
        # the line-1 edit that 101 rewrites differently.
        seed_wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        seeded = await git_ops.merge_branch_into_worktree(seed_wt, '100')
        assert seeded.success is True
        head = seeded.merge_commit
        assert head is not None
        await git_ops.cleanup_merge_worktree(seed_wt)

        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=1)

        assert res.links == []
        assert res.depth == 0
        assert res.tip == head
        assert res.truncated_at == '101'
        assert res.truncated_reason == 'conflict'
        # An empty result never HOLDS a lane, so a caller that skips the
        # release on the empty path cannot leak one.
        assert res.lane is None
        assert res.lane_warm is False
        assert git_ops.spec_warm_lane_pool is not None
        assert all(
            git_ops.spec_warm_lane_pool.state(lane) is LaneState.FREE
            for lane in git_ops.spec_warm_lane_pool.lane_paths()
        )
        assert not snap[0].result.done()

    # ── F (step-17). an ALREADY-MERGED item truncates, never phantom-links ──

    async def _seed_head_containing(
        self, git_ops: GitOps, git_repo: Path, branch: str,
    ) -> str:
        """Build a head merge commit that already contains *branch*'s work.

        Mimics ``frozen_prefix_tip``: the base a chain stacks on is the newest
        frozen merge commit, which can already contain a still-queued item's
        work (a re-request, or an item the head itself landed).

        Seeding materializes ``worktree_base``, which then trips
        ``acquire_spec_lane``'s pool-storage-presence guard (``worktree_base``
        exists but the ``.pool-root`` sentinel does not => suspected unmounted
        mountpoint => cold fallback), silently making every warm ``_spec-``
        lane assertion vacuous.  ``mark_pool_storage_present()`` is the
        documented remedy (idiom at test_crash_recovery.py:69).
        """
        main_sha = await _rev_parse(git_repo)
        seed_wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        seeded = await git_ops.merge_branch_into_worktree(seed_wt, branch)
        assert seeded.success is True
        head = seeded.merge_commit
        assert head is not None
        await git_ops.cleanup_merge_worktree(seed_wt)
        git_ops.mark_pool_storage_present()
        return head

    async def test_already_merged_item_truncates_without_a_phantom_link(
        self, git_repo: Path, monkeypatch,
    ):
        """An item already in the base caps the chain — it never becomes a link.

        All three items are textually CLEAN, so the failure shows up as the
        phantom link itself rather than as an incidental conflict.  Before the
        fix, ``merge_branch_into_worktree`` returned
        ``success=True, merge_commit=<lane HEAD>`` for 102 and the loop
        appended ``('102', sha1)`` — a duplicate-sha link claiming 102 landed
        under 101's merge commit, which δ would then CAS-advance onto.
        """
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
        # The head this chain stacks on ALREADY contains 102's work.
        head = await self._seed_head_containing(git_ops, git_repo, '102')

        before = await _worktree_names(git_ops)
        acquires = _count_spec_lane_acquires(git_ops, monkeypatch)
        merges = _spy_merges(git_ops, monkeypatch)
        snap = tuple(
            _make_req(str(i), str(i), config, git_repo) for i in (101, 102, 103)
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=3)

        assert [tid for tid, _ in res.links] == ['101']
        # The finding's core: 102 is NOT recorded as a link.
        assert '102' not in [tid for tid, _ in res.links]
        # No duplicate-sha link — the exact shape the phantom produced.
        assert len({sha for _, sha in res.links}) == len(res.links)
        assert res.tip not in [sha for tid, sha in res.links if tid != '101']
        # Benign, and DISTINCT from the 'merge_error' fault bucket.
        assert res.truncated_at == '102'
        assert res.truncated_reason == 'already_merged'
        # 103 was never attempted — contiguous prefix preserved.
        assert merges == ['101', '102']
        assert res.lane is not None
        await _assert_lane_clean_at(res.lane, res.tip)
        assert await _worktree_names(git_ops) - before == {'_spec-0'}
        assert len(acquires) == 1
        # Purity (decision #4) holds on this route unchanged: an already-landed
        # item still takes its normal sequential path, where
        # `_is_genuinely_merged` renders the real verdict.
        assert all(not r.result.done() for r in snap)

        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_first_item_already_merged_yields_empty_and_releases_the_lane(
        self, git_repo: Path,
    ):
        """The empty-result-never-holds-a-lane invariant on the new route."""
        from orchestrator.merge_lane.worker import build_chain
        from orchestrator.warm_lane_pool import LaneState

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        head = await self._seed_head_containing(git_ops, git_repo, '101')

        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=1)

        assert res.links == []
        assert res.depth == 0
        assert res.tip == head
        assert res.truncated_at == '101'
        assert res.truncated_reason == 'already_merged'
        assert res.lane is None
        assert res.lane_warm is False
        assert git_ops.spec_warm_lane_pool is not None
        assert all(
            git_ops.spec_warm_lane_pool.state(lane) is LaneState.FREE
            for lane in git_ops.spec_warm_lane_pool.lane_paths()
        )
        assert not snap[0].result.done()

    # ── G. cancellation mid-build must not strand a pooled lane ──────────

    async def test_cancellation_mid_build_releases_the_lane_and_reraises(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """`except BaseException` must release the lane, not strand it ASSIGNED.

        That handler exists specifically so a cancellation mid-build cannot
        leak a pooled lane in ASSIGNED — a leak that permanently shrinks the
        spec warm-lane pool (at the default size, an outright disable of warm
        chain builds).  Every other test in this file drives ``build_chain``
        to a NORMAL return, so without this one the handler could be deleted,
        moved below the ``if not links`` block, or narrowed to
        ``except Exception`` — which would miss ``CancelledError``, the exact
        case its own comment names — with the suite still fully green.
        """
        from orchestrator.merge_lane.worker import build_chain
        from orchestrator.warm_lane_pool import LaneState

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        head = await _rev_parse(git_repo)
        before = await _worktree_names(git_ops)

        real = git_ops.merge_branch_into_worktree
        seen: list[str] = []

        async def _cancel_on_second(worktree: Path, branch: str):
            # Cancel on the SECOND item so the cancellation lands mid-build,
            # with one link already accumulated and the lane held.
            seen.append(branch)
            if len(seen) == 2:
                raise asyncio.CancelledError
            return await real(worktree, branch)

        monkeypatch.setattr(
            git_ops, 'merge_branch_into_worktree', _cancel_on_second,
        )

        snap = (
            _make_req('101', '101', config, git_repo),
            _make_req('102', '102', config, git_repo),
        )

        with pytest.raises(asyncio.CancelledError):
            await build_chain(git_ops, snap, head, cap=6, target_depth=2)

        assert seen == ['101', '102']
        # THE assertion: the lane went back to the pool rather than being
        # stranded ASSIGNED by the unwinding cancellation.
        assert git_ops.spec_warm_lane_pool is not None
        assert all(
            git_ops.spec_warm_lane_pool.state(lane) is LaneState.FREE
            for lane in git_ops.spec_warm_lane_pool.lane_paths()
        )
        # A WARM release deliberately retains the worktree for pool reuse, so
        # the worktree set legitimately grows — what must not happen is a
        # `_spec-` worktree existing that the pool no longer tracks.
        leaked = {
            n for n in (await _worktree_names(git_ops)) - before
            if n.startswith('_spec-')
        }
        assert leaked <= {p.name for p in git_ops.spec_warm_lane_pool.lane_paths()}
        # Purity (decision #4) holds on the cancellation path too: no outcome
        # was emitted for either item, including the one that DID chain.
        assert not snap[0].result.done()
        assert not snap[1].result.done()


# ═══════════════════════════════════════════════════════════════════════════
# amendment (review cycle 3): both `git rev-parse HEAD` reads are rc-checked
# ═══════════════════════════════════════════════════════════════════════════


def _fail_rev_parse_head(monkeypatch, *, after_merge: bool) -> dict[str, int]:
    """Make the next in-worktree ``git rev-parse HEAD`` report rc 1 with no stdout.

    Targets ``merge_branch_into_worktree``'s pre-merge read (*after_merge*
    False) or its post-merge read (*after_merge* True), leaving every other
    subprocess — including the ``git merge`` itself and the best-effort reset
    — running for real.  The post-merge read is identified as "the first
    ``rev-parse HEAD`` that follows a ``git merge``" rather than by call
    index, so an extra read inside ``acquire_spec_lane`` cannot shift it.

    ``_run`` reports a non-zero exit as a VALUE rather than raising, which is
    exactly why an unchecked read yields ``''`` — so the fake must return
    ``(1, '', ...)``, not raise.
    """
    from orchestrator import git_ops as _go

    unpatched = _run
    state = {'merged': 0, 'failed': 0}

    async def _fake(cmd, cwd=None, *, input_text=None):
        if cmd[:3] == ['git', 'merge', '--no-ff']:
            state['merged'] += 1
            return await unpatched(cmd, cwd, input_text=input_text)
        is_head_read = cmd == ['git', 'rev-parse', 'HEAD']
        armed = (state['merged'] > 0) if after_merge else (state['merged'] == 0)
        if is_head_read and armed and not state['failed']:
            state['failed'] += 1
            return 1, '', 'fatal: not a git repository (simulated)\n'
        return await unpatched(cmd, cwd, input_text=input_text)

    monkeypatch.setattr(_go, '_run', _fake)
    return state


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestMergeBranchIntoWorktreeRevParseGuard:
    """An unreadable HEAD must be a loud failure, never a phantom empty sha.

    ``_run`` reports a non-zero exit as a value rather than raising, so an
    unchecked ``git rev-parse HEAD`` yields ``''``.  ``'' != pre_merge_sha``,
    so an unguarded post-merge read would fall through to the SUCCESS arm and
    return ``merge_commit=''`` — and ``build_chain``'s ``merge_commit is
    None`` guard does not catch an empty STRING, so the empty sha would be
    appended to ``ChainResult.links`` and become the chain ``tip``.  That is
    the same phantom-sha class divergence 5 (already-up-to-date) exists to
    prevent, reached by a different route.
    """

    async def test_post_merge_rev_parse_failure_is_not_success(
        self, git_repo: Path, monkeypatch,
    ):
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'disjoint.txt', 'edit-101\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        pre_head = await _rev_parse(wt)

        state = _fail_rev_parse_head(monkeypatch, after_merge=True)
        res = await git_ops.merge_branch_into_worktree(wt, '101')

        assert state['failed'] == 1          # the guard was actually exercised
        assert res.success is False
        assert res.merge_commit is None      # NOT '' — no phantom sha
        # The merge_error fault bucket, not a conflict and not the benign
        # already-up-to-date cap.
        assert res.conflicts is False
        assert res.already_up_to_date is False
        assert 'post-merge rev-parse failed' in res.details
        assert res.pre_merge_sha == pre_head
        assert res.merge_worktree == wt
        # Best-effort reset: the lane is left at the last known-good tip, which
        # is the tip build_chain reports when it truncates here.
        assert await _rev_parse(wt) == pre_head

    async def test_pre_merge_rev_parse_failure_never_merges(
        self, git_repo: Path, monkeypatch,
    ):
        """A base sha we cannot trust must stop the merge BEFORE it runs."""
        git_ops = _make_git_ops(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'disjoint.txt', 'edit-101\n')
        main_sha = await _rev_parse(git_repo)
        wt = await git_ops.create_ephemeral_verify_worktree(main_sha)
        pre_head = await _rev_parse(wt)

        state = _fail_rev_parse_head(monkeypatch, after_merge=False)
        res = await git_ops.merge_branch_into_worktree(wt, '101')

        assert state['failed'] == 1
        assert state['merged'] == 0          # no merge was even attempted
        assert res.success is False
        assert res.merge_commit is None
        assert res.conflicts is False
        assert res.already_up_to_date is False
        assert 'pre-merge rev-parse failed' in res.details
        assert res.merge_worktree == wt
        assert await _rev_parse(wt) == pre_head

    async def test_build_chain_records_no_link_for_an_unreadable_head(
        self, git_repo: Path, monkeypatch,
    ):
        """The chain truncates into merge_error rather than linking an empty sha."""
        from orchestrator.merge_lane.liveness import release_chain_build_lane
        from orchestrator.merge_lane.worker import build_chain

        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        head = await _rev_parse(git_repo)
        snap = (
            _make_req('101', '101', config, git_repo),
            _make_req('102', '102', config, git_repo),
        )

        state = _fail_rev_parse_head(monkeypatch, after_merge=True)
        res = await build_chain(git_ops, snap, head, cap=6, target_depth=2)

        assert state['failed'] == 1
        # No link at all — and emphatically no ('101', '') phantom.
        assert res.links == []
        assert res.depth == 0
        assert res.tip == head
        assert res.truncated_at == '101'
        assert res.truncated_reason == 'merge_error'
        # An empty result never holds a lane.
        assert res.lane is None
        assert res.lane_warm is False
        # Purity holds on this arm too (PRD decision #4).
        assert not snap[0].result.done()
        assert not snap[1].result.done()
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)


# ═══════════════════════════════════════════════════════════════════════════
# task 4206: RED — the acquired lane must be at head_merge_commit
# ═══════════════════════════════════════════════════════════════════════════


def _all_pool_lanes_free(git_ops: GitOps) -> bool:
    pool = git_ops.spec_warm_lane_pool
    assert pool is not None
    return all(pool.state(lane) is LaneState.FREE for lane in pool.lane_paths())


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainLaneBase:
    """Nothing is stacked on a lane that is not checked out at the base.

    ``ChainResult.tip`` is what δ's ``_land_chain_prefix`` CAS-advances main
    onto, so a chain rooted anywhere but ``head_merge_commit`` would land a
    history main never had.  The repo's own ``scripts/seed-warm-lane.sh`` runs
    LAST during ``acquire_spec_lane``, with the lane checked out — so a
    committed hostile seed drives the real warm acquisition route off-base
    with no patch target.  The refusal is a lane fault, not an item's, so it
    carries its own reason rather than ``'merge_error'`` against item 0.
    """

    async def _build_on_a_seeded_lane(
        self, git_repo: Path, monkeypatch, seed_body: str, message: str,
    ):
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        await _commit_seed_script(git_repo, seed_body, message)
        head = await _rev_parse(git_repo)
        acquires = _count_spec_lane_acquires(git_ops, monkeypatch)
        merges = _spy_merges(git_ops, monkeypatch)
        snap = (
            _make_req('101', '101', config, git_repo),
            _make_req('102', '102', config, git_repo),
        )

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=2)

        return git_ops, snap, head, res, acquires, merges

    async def test_lane_moved_off_base_by_the_seed_script_stacks_nothing(
        self, git_repo: Path, monkeypatch, caplog,
    ):
        off = await _rev_parse(git_repo)
        caplog.set_level(logging.WARNING, logger='orchestrator.merge_lane')

        git_ops, snap, head, res, acquires, merges = await self._build_on_a_seeded_lane(
            git_repo, monkeypatch,
            'git -C "$2" checkout -q --detach HEAD~1\n',
            'hostile seed: moves the lane off its base',
        )

        assert await _rev_parse(git_repo, 'HEAD~1') == off
        assert res.links == []
        assert res.depth == 0
        assert res.tip == head
        assert res.truncated_at == '101'
        assert res.truncated_reason == 'lane_base_mismatch'
        assert merges == []
        assert len(acquires) == 1
        assert res.lane is None
        assert res.lane_warm is False
        assert _all_pool_lanes_free(git_ops)
        assert all(not r.result.done() for r in snap)
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'lane_base_mismatch' in m and f'HEAD={off[:8]}, expected {head[:8]};' in m
            for m in warnings
        )
        assert any('reason=lane_base_mismatch' in m and 'elapsed_ms=' in m for m in warnings)

    async def test_unreadable_lane_head_is_a_base_mismatch_not_an_item_merge_error(
        self, git_repo: Path, monkeypatch, caplog,
    ):
        caplog.set_level(logging.WARNING, logger='orchestrator.merge_lane')

        git_ops, snap, head, res, _, merges = await self._build_on_a_seeded_lane(
            git_repo, monkeypatch,
            'echo "gitdir: /nonexistent-4206" > "$2/.git"\n',
            'hostile seed: makes the lane HEAD unreadable',
        )

        assert res.truncated_reason == 'lane_base_mismatch'
        assert res.truncated_at == '101'
        assert res.links == []
        assert res.tip == head
        assert merges == []
        assert res.lane is None
        assert res.lane_warm is False
        assert _all_pool_lanes_free(git_ops)
        assert all(not r.result.done() for r in snap)
        assert any(
            f'HEAD=None, expected {head[:8]};' in r.getMessage()
            for r in caplog.records if r.levelno >= logging.WARNING
        )

    async def test_cold_fallback_lane_passes_the_base_check(self, git_repo: Path):
        """The production default (no warm pool) still chains: no false positive."""
        git_ops = _make_git_ops(git_repo, pool=False)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        head = await _rev_parse(git_repo)
        snap = (_make_req('101', '101', config, git_repo),)

        res = await build_chain(git_ops, snap, head, cap=6, target_depth=1)

        assert [t for t, _ in res.links] == ['101']
        assert res.lane_warm is False
        assert res.truncated_at is None
        assert res.truncated_reason is None
        assert res.lane is not None
        assert await _rev_parse(res.lane, f'{res.links[0][1]}^1') == head
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)


# ═══════════════════════════════════════════════════════════════════════════
# task 7721: an interrupted build names its phase; a finished one times both
# ═══════════════════════════════════════════════════════════════════════════


def _merge_lane_messages(caplog: pytest.LogCaptureFixture, prefix: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainPhaseVisibility:
    """Which phase a deadline cut short, and what each phase of a build cost.

    ``_build_deep_chain``'s timeout surfaces as a bare ``TimeoutError``
    one frame up, which cannot see whether the lane acquisition (seed) or
    the merge loop was running, so ``build_chain`` says so itself.
    """

    async def _two_link_scene(self, git_repo: Path) -> tuple[GitOps, tuple, str]:
        git_ops = _make_git_ops(git_repo)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        await _create_branch_editing(git_repo, 'task/102', 'b.txt', 'edit-102\n')
        snap = (
            _make_req('101', '101', config, git_repo),
            _make_req('102', '102', config, git_repo),
        )
        return git_ops, snap, await _rev_parse(git_repo)

    async def test_summary_line_times_the_acquire_and_merge_phases(
        self, git_repo: Path, caplog: pytest.LogCaptureFixture,
    ):
        caplog.set_level(logging.INFO, logger='orchestrator.merge_lane')
        git_ops, snap, head = await self._two_link_scene(git_repo)

        res = await build_chain(git_ops, snap, head, cap=2, target_depth=2)

        assert res.depth == 2
        [summary] = _merge_lane_messages(caplog, 'build_chain: depth=')
        timings = re.search(r'elapsed_ms=(\d+) acquire_ms=(\d+) merge_ms=(\d+)', summary)
        assert timings, summary
        elapsed, acquire, merge = map(int, timings.groups())
        assert acquire + merge <= elapsed
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_deadline_during_acquisition_frees_the_lane_and_names_the_phase(
        self, git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        await _commit_seed_script(
            git_repo, BLOCKING_TARGET_MODE_SEED_SCRIPT, 'blocking seed-warm-lane.sh',
        )
        git_ops, snap, head = await self._two_link_scene(git_repo)
        git_ops.warm_lane_base_target_path.mkdir(parents=True)
        (git_ops.warm_lane_base_target_path / 'generation').write_text('1')
        block = arm_seed_block(monkeypatch, tmp_path / 'seed-block')
        caplog.set_level(logging.WARNING, logger='orchestrator.merge_lane')

        with pytest.raises(TimeoutError):
            await expire_deadline_once(
                build_chain(git_ops, snap, head, cap=2, target_depth=2),
                block.wait_started(),
            )

        assert _all_pool_lanes_free(git_ops), 'a deadline in the seed stranded the lane'
        [interrupted] = _merge_lane_messages(caplog, 'build_chain: interrupted')
        assert 'during acquire phase' in interrupted
        assert 'CancelledError' in interrupted, (
            'asyncio.timeout converts the cancel at its own boundary, one frame up'
        )

        block.disarm()
        res = await build_chain(git_ops, snap, head, cap=2, target_depth=2)
        assert res.depth == 2
        assert res.lane == git_ops.worktree_base / '_spec-0'
        assert res.lane_warm is True
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)

    async def test_deadline_during_the_merge_loop_frees_the_lane_and_names_the_phase(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        git_ops, snap, head = await self._two_link_scene(git_repo)
        real = git_ops.merge_branch_into_worktree
        second_merge = asyncio.Event()

        async def _stall_the_second(worktree: Path, branch: str):
            if branch == '102':
                second_merge.set()
                await asyncio.sleep(60)
            return await real(worktree, branch)

        monkeypatch.setattr(git_ops, 'merge_branch_into_worktree', _stall_the_second)
        caplog.set_level(logging.WARNING, logger='orchestrator.merge_lane')

        with pytest.raises(TimeoutError):
            await expire_deadline_once(
                build_chain(git_ops, snap, head, cap=2, target_depth=2),
                second_merge.wait(),
            )

        assert _all_pool_lanes_free(git_ops)
        [interrupted] = _merge_lane_messages(caplog, 'build_chain: interrupted')
        assert 'during merge phase' in interrupted
        assert 'built=1' in interrupted


@pytest.mark.asyncio
@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
class TestBuildChainLaneLocality:
    """Where the chain is built follows where its tip will be verified (task 7721).

    A remote host never reads the local lane's ``target/``, so a remote verify
    builds in a plain ephemeral ``_merge-*`` and pays for no pooled lane or
    seed, as the ordinary remote path takes no local lane at all.
    """

    async def _one_link_scene(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> tuple[GitOps, tuple, str, list[str]]:
        git_ops = _make_git_ops(git_repo, size=1)
        config = _make_config(git_repo)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        snap = (_make_req('101', '101', config, git_repo),)
        head = await _rev_parse(git_repo)
        return git_ops, snap, head, _count_spec_lane_acquires(git_ops, monkeypatch)

    async def test_a_remote_verify_builds_in_an_ephemeral_worktree(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        git_ops, snap, head, acquires = await self._one_link_scene(git_repo, monkeypatch)

        res = await build_chain(
            git_ops, snap, head, cap=1, target_depth=1, verify_is_local=False,
        )

        assert [t for t, _ in res.links] == ['101']
        assert res.lane is not None and res.lane.name.startswith('_merge-')
        assert res.lane_warm is False
        assert acquires == [], 'a remote verify claims no _spec- lane'
        assert not (res.lane / 'scripts' / 'seed-warm-lane.sh.argv').exists(), (
            'the seed ran for a lane no remote verify reads'
        )
        assert _all_pool_lanes_free(git_ops)
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)
        assert not res.lane.exists()

    async def test_a_local_verify_builds_in_the_warm_spec_lane(
        self, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        git_ops, snap, head, acquires = await self._one_link_scene(git_repo, monkeypatch)

        res = await build_chain(
            git_ops, snap, head, cap=1, target_depth=1, verify_is_local=True,
        )

        assert [t for t, _ in res.links] == ['101']
        assert res.lane == git_ops.worktree_base / '_spec-0'
        assert res.lane_warm is True
        assert acquires == [head]
        await release_chain_build_lane(git_ops, res.lane, warm=res.lane_warm)
