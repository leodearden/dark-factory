"""Tests for WarmLanePool — pure state-machine tests (no git I/O)
+ GitOps-wiring tests (step-3)
+ _seed_warm_lane tests (step-5).

Step-1: RED — WarmLanePool and LaneState are absent; import fails.
Step-3: RED — GitOps pool-wiring / warm_lane_base_target_path absent.
Step-5: RED — GitOps._seed_warm_lane absent.
"""

import asyncio
import dataclasses
import logging
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from _git_fixtures import seed_repo
from _seed_script_stubs import seed_default_warm_base

from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig
from orchestrator.git_ops import (
    GitOps,
    WarmLaneUnavailable,
    WorktreeInfo,
    _run,
    is_wip_safety_commit,
    task_citation_pattern,
)
from orchestrator.lane_lifecycle import LaneLifecycle
from orchestrator.lane_lifecycle import LaneState as DurableLaneState
from orchestrator.warm_lane_pool import LaneState, WarmLanePool, WarmLanePoolCensus

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_pool(tmp_path: Path, size: int = 3) -> WarmLanePool:
    base = tmp_path / 'worktrees'
    base.mkdir(parents=True, exist_ok=True)
    return WarmLanePool(worktree_base=base, size=size)


# ---------------------------------------------------------------------------
# Construction invariants
# ---------------------------------------------------------------------------


class TestWarmLanePoolConstruction:
    def test_size_is_exposed(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        assert pool.size == 3

    def test_lane_paths_are_correct(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        expected = [base / '_lane-0', base / '_lane-1', base / '_lane-2']
        for k, _expected_path in enumerate(expected):
            lane = base / f'_lane-{k}'
            assert pool.state(lane) == LaneState.FREE

    def test_all_lanes_start_free(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=4)
        base = tmp_path / 'worktrees'
        for k in range(4):
            assert pool.state(base / f'_lane-{k}') == LaneState.FREE

    def test_zero_size_pool(self, tmp_path: Path):
        """A pool of size 0 is valid — try_acquire always returns None."""
        pool = _make_pool(tmp_path, size=0)
        assert pool.size == 0


# ---------------------------------------------------------------------------
# lane_paths — public git-free accessor over every pool lane (task 2879 step-01)
# ---------------------------------------------------------------------------


class TestLanePaths:
    """``lane_paths()`` exposes the full lane list in insertion order.

    Gives ``GitOps.prewarm_pool`` a public, git-free way to iterate EVERY lane
    (including the never-demanded high-numbered ones) rather than reaching into
    the private ``_lanes`` dict.
    """

    def test_lane_paths_returns_all_lanes_in_order(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=4)
        base = tmp_path / 'worktrees'
        expected = [base / f'_lane-{k}' for k in range(4)]
        assert pool.lane_paths() == expected

    def test_lane_paths_size_one(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=1)
        base = tmp_path / 'worktrees'
        assert pool.lane_paths() == [base / '_lane-0']

    def test_lane_paths_empty_for_zero_size(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=0)
        assert pool.lane_paths() == []


# ---------------------------------------------------------------------------
# try_acquire
# ---------------------------------------------------------------------------


class TestTryAcquire:
    def test_acquire_returns_free_lane(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        lane = asyncio.run(pool.try_acquire())
        assert lane is not None
        base = tmp_path / 'worktrees'
        assert lane.parent == base
        assert lane.name.startswith('_lane-')

    def test_acquire_flips_to_assigned(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        lane = asyncio.run(pool.try_acquire())
        assert lane is not None
        assert pool.state(lane) == LaneState.ASSIGNED

    def test_acquire_all_then_exhaustion(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        acquired = [asyncio.run(pool.try_acquire()) for _ in range(3)]
        assert all(p is not None for p in acquired)
        # All 3 assigned — next must return None
        fourth = asyncio.run(pool.try_acquire())
        assert fourth is None

    def test_acquire_returns_distinct_lanes(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        lanes = [asyncio.run(pool.try_acquire()) for _ in range(3)]
        assert len(set(lanes)) == 3

    def test_acquire_ordered_first_free(self, tmp_path: Path):
        """try_acquire should hand out _lane-0 before _lane-1, etc."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane = asyncio.run(pool.try_acquire())
        assert lane == base / '_lane-0'

    def test_exhausted_pool_returns_none(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=0)
        lane = asyncio.run(pool.try_acquire())
        assert lane is None


# ---------------------------------------------------------------------------
# release
# ---------------------------------------------------------------------------


class TestRelease:
    def test_release_flips_assigned_to_free(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        lane = asyncio.run(pool.try_acquire())
        assert lane is not None
        asyncio.run(pool.release(lane))
        assert pool.state(lane) == LaneState.FREE

    def test_release_makes_lane_reacquirable(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=1)
        lane = asyncio.run(pool.try_acquire())
        assert lane is not None
        asyncio.run(pool.release(lane))
        lane2 = asyncio.run(pool.try_acquire())
        assert lane2 == lane

    def test_release_free_lane_is_idempotent(self, tmp_path: Path):
        """Releasing a lane that is already FREE must not raise."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        free_lane = base / '_lane-0'
        # Already FREE — should not raise
        asyncio.run(pool.release(free_lane))
        assert pool.state(free_lane) == LaneState.FREE

    def test_release_unknown_lane_is_noop(self, tmp_path: Path):
        """Releasing an unknown path must not raise (no-op)."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        unknown = base / 'task-99'
        asyncio.run(pool.release(unknown))  # must not raise


# ---------------------------------------------------------------------------
# is_lane
# ---------------------------------------------------------------------------


class TestIsLane:
    def test_known_lane_is_true(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        for k in range(3):
            assert pool.is_lane(base / f'_lane-{k}') is True

    def test_non_lane_path_is_false(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        assert pool.is_lane(base / 'task-7') is False

    def test_non_lane_path_resolved_is_false(self, tmp_path: Path):
        """Resolved symlink paths not in the pool are still False."""
        pool = _make_pool(tmp_path, size=3)
        other = tmp_path / 'other_dir'
        assert pool.is_lane(other) is False

    def test_is_lane_uses_resolved_path(self, tmp_path: Path):
        """is_lane should match by resolved path so symlinks work."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'
        # Direct path should match
        assert pool.is_lane(lane_0) is True


# ---------------------------------------------------------------------------
# Concurrency — no duplicate allocations under asyncio.gather
# ---------------------------------------------------------------------------


class TestConcurrentAcquire:
    def test_no_duplicate_lanes_under_gather(self, tmp_path: Path):
        """Concurrent try_acquire calls must never hand the same lane to two callers."""
        pool = _make_pool(tmp_path, size=5)

        async def run():
            tasks = [pool.try_acquire() for _ in range(5)]
            results = await asyncio.gather(*tasks)
            return results

        results = asyncio.run(run())
        non_none = [r for r in results if r is not None]
        # All 5 should have been handed out without duplicates
        assert len(non_none) == 5
        assert len(set(non_none)) == 5

    def test_no_duplicate_when_over_subscribed(self, tmp_path: Path):
        """If more callers than lanes, extras get None; no duplicates in non-None results."""
        pool = _make_pool(tmp_path, size=3)

        async def run():
            tasks = [pool.try_acquire() for _ in range(6)]
            results = await asyncio.gather(*tasks)
            return results

        results = asyncio.run(run())
        non_none = [r for r in results if r is not None]
        # At most 3 handed out
        assert len(non_none) <= 3
        # No duplicates
        assert len(set(non_none)) == len(non_none)


# ---------------------------------------------------------------------------
# state() accessor for unknown path
# ---------------------------------------------------------------------------


class TestStateAccessor:
    def test_state_unknown_path_returns_none(self, tmp_path: Path):
        """state() returns None for paths not in the pool."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        assert pool.state(base / 'task-99') is None

    def test_state_returns_correct_value_after_transitions(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-1'
        # Start FREE
        assert pool.state(lane) == LaneState.FREE
        # Acquire _lane-0 then _lane-1
        asyncio.run(pool.try_acquire())  # lane-0
        asyncio.run(pool.try_acquire())  # lane-1
        assert pool.state(lane) == LaneState.ASSIGNED
        # Release
        asyncio.run(pool.release(lane))
        assert pool.state(lane) == LaneState.FREE


# ===========================================================================
# Step-1: RED — WarmLanePool.assignments_snapshot (Diff 1)
# ===========================================================================


class TestAssignmentsSnapshot:
    def test_assignments_snapshot_is_a_copy(self, tmp_path: Path):
        """assignments_snapshot() returns a shallow copy decoupled from the live dict.

        Pins Diff 1: after release drops 'A' from _assignments, the snapshot
        taken before release still contains 'A', and it is a distinct object.
        """
        pool = _make_pool(tmp_path, size=3)
        result = asyncio.run(pool.acquire_for('A'))
        assert result is not None
        lane, _reused = result
        snap = pool.assignments_snapshot()
        # Release the lane — drops 'A' from _assignments
        asyncio.run(pool.release(lane))
        # Snapshot captured the state BEFORE release
        assert 'A' in snap, 'snapshot must contain A even after live release'
        # Snapshot is a distinct object from the live _assignments dict
        assert snap is not pool._assignments, (
            'assignments_snapshot() must return a copy, not the live dict'
        )


# ===========================================================================
# Task 2984 step-01/02: WarmLanePoolCensus dataclass (pure, git-free)
# ===========================================================================


class TestWarmLanePoolCensus:
    """The typed census carried on the warm-lane exhaustion path.

    A frozen dataclass with six int fields whose render() emits a single-line
    key=value string reused verbatim by both the WarmLanePoolExhausted message
    and the EXHAUSTED-return WARNING log (single format source).
    """

    def _census(self, **overrides: int) -> WarmLanePoolCensus:
        fields = dict(
            size=0,
            n_free=0,
            n_assigned_dispatched=0,
            n_pinned_non_dispatched=0,
            n_unknown_dispatch=0,
            n_quarantined=0,
        )
        fields.update(overrides)
        return WarmLanePoolCensus(**fields)

    def test_constructs_with_six_int_fields(self):
        """Constructs positionally/by-keyword with the six contract-fixed int fields."""
        census = WarmLanePoolCensus(
            size=6,
            n_free=1,
            n_assigned_dispatched=2,
            n_pinned_non_dispatched=1,
            n_unknown_dispatch=2,
            n_quarantined=3,
        )
        assert census.size == 6
        assert census.n_free == 1
        assert census.n_assigned_dispatched == 2
        # n_pinned_non_dispatched is the contract-fixed literal (delivered_check anchor)
        assert census.n_pinned_non_dispatched == 1
        assert census.n_unknown_dispatch == 2
        assert census.n_quarantined == 3

    def test_render_is_single_line(self):
        """render() returns a single-line string (no embedded newline)."""
        rendered = self._census(size=4, n_free=4).render()
        assert isinstance(rendered, str)
        assert '\n' not in rendered

    def test_render_contains_every_field_as_key_value_token(self):
        """render() surfaces every field as a `name=<value>` token."""
        census = WarmLanePoolCensus(
            size=6,
            n_free=1,
            n_assigned_dispatched=2,
            n_pinned_non_dispatched=1,
            n_unknown_dispatch=2,
            n_quarantined=3,
        )
        rendered = census.render()
        assert 'size=6' in rendered
        assert 'n_free=1' in rendered
        assert 'n_assigned_dispatched=2' in rendered
        # Explicit: the delivered_check / user-observable signal key must be present.
        assert 'n_pinned_non_dispatched=' in rendered
        assert 'n_pinned_non_dispatched=1' in rendered
        assert 'n_unknown_dispatch=2' in rendered
        assert 'n_quarantined=3' in rendered

    def test_is_frozen(self):
        """The dataclass is frozen (immutable value object)."""
        census = self._census(size=1, n_free=1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            census.size = 99  # type: ignore[misc]


class TestWarmLanePoolCensusClassification:
    """WarmLanePool.census(is_dispatched, n_quarantined) — pure classification.

    Runs against a bare WarmLanePool (no git).  Per-lane rule:
      FREE                                   -> n_free
      ASSIGNED, is_dispatched is None        -> n_unknown_dispatch
      ASSIGNED, no branch mapping             -> n_unknown_dispatch
      ASSIGNED, is_dispatched(branch) True   -> n_assigned_dispatched
      ASSIGNED, is_dispatched(branch) False  -> n_pinned_non_dispatched
    """

    @staticmethod
    def _invariant_holds(c: WarmLanePoolCensus) -> bool:
        return c.size == (
            c.n_free
            + c.n_assigned_dispatched
            + c.n_pinned_non_dispatched
            + c.n_unknown_dispatch
        )

    def test_all_free_pool_counts_as_n_free(self, tmp_path: Path):
        """(a) A pristine pool: n_free == size, every other pool bucket 0."""
        pool = _make_pool(tmp_path, size=3)
        census = pool.census(is_dispatched=lambda b: True)
        assert census.size == 3
        assert census.n_free == 3
        assert census.n_assigned_dispatched == 0
        assert census.n_pinned_non_dispatched == 0
        assert census.n_unknown_dispatch == 0
        assert census.n_quarantined == 0
        assert self._invariant_holds(census)

    def test_predicate_wired_splits_dispatched_and_pinned(self, tmp_path: Path):
        """(b) With a wired predicate, dispatched -> n_assigned_dispatched,
        non-dispatched -> n_pinned_non_dispatched."""
        pool = _make_pool(tmp_path, size=4)
        asyncio.run(pool.acquire_for('dispatched-1'))
        asyncio.run(pool.acquire_for('dispatched-2'))
        asyncio.run(pool.acquire_for('pinned-1'))
        # one lane stays FREE
        dispatched = {'dispatched-1', 'dispatched-2'}
        census = pool.census(is_dispatched=lambda b: b in dispatched)
        assert census.size == 4
        assert census.n_free == 1
        assert census.n_assigned_dispatched == 2
        assert census.n_pinned_non_dispatched == 1
        assert census.n_unknown_dispatch == 0
        assert self._invariant_holds(census)

    def test_predicate_none_degrades_all_assigned_to_unknown(self, tmp_path: Path):
        """(c) predicate None (unwired): every ASSIGNED lane -> n_unknown_dispatch,
        n_assigned_dispatched == n_pinned_non_dispatched == 0."""
        pool = _make_pool(tmp_path, size=3)
        asyncio.run(pool.acquire_for('a'))
        asyncio.run(pool.acquire_for('b'))
        census = pool.census(is_dispatched=None)
        assert census.size == 3
        assert census.n_free == 1
        assert census.n_unknown_dispatch == 2
        assert census.n_assigned_dispatched == 0
        assert census.n_pinned_non_dispatched == 0
        assert self._invariant_holds(census)

    def test_assigned_lane_without_branch_mapping_is_unknown(self, tmp_path: Path):
        """(d) An ASSIGNED lane with no _assignments entry (try_acquire) has no
        branch to test -> n_unknown_dispatch, even with a wired predicate."""
        pool = _make_pool(tmp_path, size=2)
        lane = asyncio.run(pool.try_acquire())
        assert lane is not None
        census = pool.census(is_dispatched=lambda b: True)
        assert census.size == 2
        assert census.n_free == 1
        assert census.n_unknown_dispatch == 1
        assert census.n_assigned_dispatched == 0
        assert census.n_pinned_non_dispatched == 0
        assert self._invariant_holds(census)

    def test_n_quarantined_passed_through_unchanged(self, tmp_path: Path):
        """(e) n_quarantined is a pass-through, standing OUTSIDE the size sum."""
        pool = _make_pool(tmp_path, size=1)
        census = pool.census(is_dispatched=lambda b: True, n_quarantined=7)
        assert census.n_quarantined == 7
        assert self._invariant_holds(census)

    def test_n_quarantined_defaults_to_zero(self, tmp_path: Path):
        """(e') n_quarantined defaults to 0 when the caller omits it."""
        pool = _make_pool(tmp_path, size=1)
        census = pool.census(is_dispatched=lambda b: True)
        assert census.n_quarantined == 0

    def test_invariant_holds_with_all_four_buckets_populated(self, tmp_path: Path):
        """(f) The size decomposition holds with free/dispatched/pinned/unknown
        all populated in one pool."""
        pool = _make_pool(tmp_path, size=5)
        asyncio.run(pool.acquire_for('disp'))   # dispatched
        asyncio.run(pool.acquire_for('pin'))    # pinned (non-dispatched)
        asyncio.run(pool.try_acquire())         # unknown (no branch mapping)
        # two lanes remain FREE
        census = pool.census(is_dispatched=lambda b: b == 'disp', n_quarantined=3)
        assert census.size == 5
        assert census.n_free == 2
        assert census.n_assigned_dispatched == 1
        assert census.n_pinned_non_dispatched == 1
        assert census.n_unknown_dispatch == 1
        assert census.n_quarantined == 3
        assert self._invariant_holds(census)


# ===========================================================================
# Step-3: RED — GitOps pool-wiring + warm_lane_base_target_path property
# ===========================================================================


@pytest.fixture
def wl_git_repo(tmp_path: Path) -> Path:
    repo = seed_repo(tmp_path / 'repo')
    # Base-absence tests override warm_lane_base_target_dir instead
    # (TestWarmLaneBaseResolvable, TestAcquireWarmLaneBaseAbsent).
    seed_default_warm_base(repo)
    return repo


@pytest.fixture
def wl_git_config_on() -> GitConfig:
    """GitConfig with warm_lane_pool=True."""
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        warm_lane_pool=True,
    )


@pytest.fixture
def wl_git_config_off() -> GitConfig:
    """GitConfig with warm_lane_pool=False (default)."""
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        warm_lane_pool=False,
    )


@pytest.fixture
def wl_git_config_thin_on() -> GitConfig:
    """GitConfig with warm_lane_pool=True AND warm_lane_release_thin=True.

    Task 2442 (§9.5 η): enables the eager free-first release-thin wiring
    under test in TestReleaseWarmLane's thin-specific test methods.
    """
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        warm_lane_pool=True,
        warm_lane_release_thin=True,
    )


@pytest.fixture
def wl_git_config_rolling_base(tmp_path: Path) -> GitConfig:
    """GitConfig with warm_lane_base_target_dir pointing to a SEPARATE rolling-base.

    The rolling base dir is ``tmp_path/rolling_base``.  Since
    ``advancing`` (= ``<worktree_base>/_merge-verify/target``) differs from
    ``base`` (= ``tmp_path/rolling_base``), ``refresh_warm_base()`` will not
    short-circuit the advancing == base guard and the refresh actually fires.

    Tests that need the rolling-base path can compute it as
    ``tmp_path / 'rolling_base'``.
    """
    rolling = tmp_path / 'rolling_base'
    rolling.mkdir(parents=True, exist_ok=True)
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        warm_lane_pool=True,
        warm_lane_base_target_dir=str(rolling),
    )


# ---------------------------------------------------------------------------
# P1 helpers: fake refresh-warm-base.sh recorder scripts
# ---------------------------------------------------------------------------


def _install_refresh_recorder(scripts_dir: Path, recorder_file: Path) -> None:
    """Install a refresh-warm-base.sh that records all args ($@) to *recorder_file*
    and exits 0.

    Records all argv so tests can assert the full argument list including any
    optional flags (e.g. --landed-commit <sha> added in task-1846).
    Mirrors the fake seed-warm-lane.sh pattern used by TestSeedWarmLane.
    """
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script = scripts_dir / 'refresh-warm-base.sh'
    script.write_text(
        f'#!/usr/bin/env bash\necho "$@" >> {recorder_file}\n'
    )
    script.chmod(0o755)


def _install_refresh_failing(scripts_dir: Path) -> None:
    """Install a refresh-warm-base.sh that exits non-zero (fail-soft test variant)."""
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script = scripts_dir / 'refresh-warm-base.sh'
    script.write_text('#!/usr/bin/env bash\necho "refresh failed" >&2\nexit 1\n')
    script.chmod(0o755)


class TestGitOpsPoolWiring:
    def test_pool_constructed_when_enabled_with_size(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """GitOps(config(warm_lane_pool=True), repo, warm_lane_pool_size=4).warm_lane_pool
        is a WarmLanePool of size 4 with lanes under <worktree_base>."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=4)
        assert git_ops.warm_lane_pool is not None
        assert isinstance(git_ops.warm_lane_pool, WarmLanePool)
        assert git_ops.warm_lane_pool.size == 4
        # Lanes live under worktree_base
        worktree_base = (wl_git_repo / '.worktrees').resolve()
        for k in range(4):
            assert git_ops.warm_lane_pool.is_lane(worktree_base / f'_lane-{k}')

    def test_pool_none_when_size_zero(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """warm_lane_pool is None when warm_lane_pool_size=0 (even with knob on)."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=0)
        assert git_ops.warm_lane_pool is None

    def test_pool_none_when_knob_off_with_size(
        self, wl_git_repo: Path, wl_git_config_off: GitConfig,
    ):
        """warm_lane_pool is None when warm_lane_pool=False even with size>0."""
        git_ops = GitOps(wl_git_config_off, wl_git_repo, warm_lane_pool_size=4)
        assert git_ops.warm_lane_pool is None

    def test_pool_none_by_default(self, wl_git_repo: Path, wl_git_config_on: GitConfig):
        """GitOps(config, repo) without warm_lane_pool_size → pool is None."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo)
        assert git_ops.warm_lane_pool is None


class TestGitOpsSpecPoolWiring:
    """Step-3 RED / Step-4 GREEN — GitOps.spec_warm_lane_pool wiring.

    Mirrors TestGitOpsPoolWiring but for the _spec- pool.
    """

    def test_spec_pool_constructed_when_enabled_with_size(
        self, wl_git_repo: Path,
    ):
        """GitOps(config(merge_spec_warm_lane_pool=True), repo, merge_spec_warm_lane_pool_size=K)
        exposes spec_warm_lane_pool: a WarmLanePool with name_prefix='_spec-' and size K."""
        config = GitConfig(merge_spec_warm_lane_pool=True)
        git_ops = GitOps(config, wl_git_repo, merge_spec_warm_lane_pool_size=3)
        assert git_ops.spec_warm_lane_pool is not None
        assert isinstance(git_ops.spec_warm_lane_pool, WarmLanePool)
        assert git_ops.spec_warm_lane_pool.size == 3
        # Lanes live under worktree_base with _spec- prefix
        worktree_base = (wl_git_repo / '.worktrees').resolve()
        for k in range(3):
            assert git_ops.spec_warm_lane_pool.is_lane(worktree_base / f'_spec-{k}')

    def test_spec_pool_none_when_size_zero(self, wl_git_repo: Path):
        """spec_warm_lane_pool is None when merge_spec_warm_lane_pool_size=0."""
        config = GitConfig(merge_spec_warm_lane_pool=True)
        git_ops = GitOps(config, wl_git_repo, merge_spec_warm_lane_pool_size=0)
        assert git_ops.spec_warm_lane_pool is None

    def test_spec_pool_none_when_knob_off(self, wl_git_repo: Path):
        """spec_warm_lane_pool is None when merge_spec_warm_lane_pool=False even with size>0."""
        config = GitConfig(merge_spec_warm_lane_pool=False)
        git_ops = GitOps(config, wl_git_repo, merge_spec_warm_lane_pool_size=3)
        assert git_ops.spec_warm_lane_pool is None

    def test_spec_pool_none_by_default(self, wl_git_repo: Path):
        """GitOps without merge_spec_warm_lane_pool_size → spec_warm_lane_pool is None."""
        config = GitConfig(merge_spec_warm_lane_pool=True)
        git_ops = GitOps(config, wl_git_repo)
        assert git_ops.spec_warm_lane_pool is None


class TestGitConfigDefaults:
    def test_warm_lane_pool_default_false(self):
        config = GitConfig()
        assert config.warm_lane_pool is False

    def test_warm_lane_base_target_dir_default_none(self):
        config = GitConfig()
        assert config.warm_lane_base_target_dir is None

    def test_merge_spec_warm_lane_pool_default_false(self):
        """merge_spec_warm_lane_pool defaults to False (feature gated off).

        Step-1 RED: field absent → AttributeError.
        Step-2 GREEN: field present and default False.
        """
        config = GitConfig()
        assert config.merge_spec_warm_lane_pool is False


class TestWarmLaneBaseTargetPath:
    def test_derived_default_from_persistent_merge_worktree(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Without override, warm_lane_base_target_path derives from
        persistent_merge_worktree_path / reap_build_artifact_dirs[0]."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        expected = git_ops.persistent_merge_worktree_path / 'target'
        assert git_ops.warm_lane_base_target_path == expected

    def test_override_from_config(self, wl_git_repo: Path, tmp_path: Path):
        """When warm_lane_base_target_dir is set, it takes precedence."""
        custom_dir = str(tmp_path / 'custom_target')
        config = GitConfig(
            warm_lane_pool=True,
            warm_lane_base_target_dir=custom_dir,
        )
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=2)
        assert git_ops.warm_lane_base_target_path == Path(custom_dir)

    def test_derived_uses_first_reap_dir(self, wl_git_repo: Path):
        """When reap_build_artifact_dirs is overridden, derived path uses [0]."""
        config = GitConfig(
            warm_lane_pool=True,
            reap_build_artifact_dirs=['build', 'dist'],
        )
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=2)
        expected = git_ops.persistent_merge_worktree_path / 'build'
        assert git_ops.warm_lane_base_target_path == expected

    def test_derived_falls_back_to_target_when_no_reap_dirs(
        self, wl_git_repo: Path,
    ):
        """Empty reap_build_artifact_dirs → derived path uses 'target' as fallback."""
        config = GitConfig(
            warm_lane_pool=True,
            reap_build_artifact_dirs=[],
        )
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=2)
        expected = git_ops.persistent_merge_worktree_path / 'target'
        assert git_ops.warm_lane_base_target_path == expected


# ===========================================================================
# Task 2061 step-1: RED — _seed_rc_to_unavailable + _warm_lane_base_resolvable
# ===========================================================================


class TestSeedRcToUnavailable:
    """_seed_rc_to_unavailable(rc) — shared seed-exit-code discriminant.

    DRYs the 4 inline ``DISK_PRESSURE if rc == 75 else FAULT`` sites in
    acquire_warm_lane; task 2061 adds the rc==76 BASE_ABSENT branch (reify
    seed exit-76 is DORMANT — no shipped seed-warm-lane.sh emits it yet).
    """

    def test_75_is_disk_pressure(self):
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(75) is WarmLaneUnavailable.DISK_PRESSURE

    def test_76_is_base_absent(self):
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(76) is WarmLaneUnavailable.BASE_ABSENT

    def test_1_is_fault(self):
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(1) is WarmLaneUnavailable.FAULT

    def test_127_is_fault(self):
        """127 is the command-not-found / unexpected-exception sentinel — generic FAULT."""
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(127) is WarmLaneUnavailable.FAULT

    def test_124_is_lane_lock_timeout(self):
        """Task 4930: rc=124 is flock's --conflict-exit-code for the bounded
        ``<lane_dir>.lock`` wait — a TRANSIENT contention signal (a concurrent
        GC reseed / thin / another seed still holds the lock), not a per-task
        fault.  Before 4930 it fell through to FAULT, which is the one
        warm-lane discriminant that is not a WarmLaneRequeue, so a lost lock
        race hard-BLOCKed the task with agent_invocations=0.

        Pinned via the module constant, not a bare 124 literal, so a retune of
        the sentinel moves the test with it.
        """
        from orchestrator.git_ops import (
            _SEED_WARM_LANE_LOCK_TIMEOUT_RC,
            _seed_rc_to_unavailable,
        )
        assert _SEED_WARM_LANE_LOCK_TIMEOUT_RC == 124, (
            'the flock --conflict-exit-code sentinel is expected to stay at '
            "timeout(1)'s well-known 124 convention"
        )
        assert (
            _seed_rc_to_unavailable(_SEED_WARM_LANE_LOCK_TIMEOUT_RC)
            is WarmLaneUnavailable.LANE_LOCK_TIMEOUT
        )

    def test_existing_rc_mappings_unchanged(self):
        """The new 124 branch must not swallow a neighbouring rc.

        Re-asserts every other documented row in one place so a future edit to
        the discriminant cannot quietly widen the lock-timeout branch (e.g. a
        ``rc >= 124`` comparison) past its single cell.
        """
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(75) is WarmLaneUnavailable.DISK_PRESSURE
        assert _seed_rc_to_unavailable(76) is WarmLaneUnavailable.BASE_ABSENT
        assert (
            _seed_rc_to_unavailable(77)
            is WarmLaneUnavailable.LANE_LOCK_CONTENDED
        )
        assert _seed_rc_to_unavailable(1) is WarmLaneUnavailable.FAULT
        assert _seed_rc_to_unavailable(127) is WarmLaneUnavailable.FAULT
    # ── task 4211: rc 77 → LANE_LOCK_CONTENDED ────────────────────────────
    #
    # reify's seed-warm-lane.sh emits 75 at exactly two sites, BOTH lane-lock
    # refusal arms (flock -n immediate refusal; flock -w queue timeout) — seed
    # has no disk-pressure exit-75 path at all.  So every lane-lock refusal was
    # unconditionally rendered as "disk pressure", which is the operator-facing
    # string that ran throughout reify esc-5556-1.  reify task 5568 added the
    # OPT-IN ``--distinct-lock-refusal-rc`` flag under which those two arms exit
    # 77 instead; these tests pin DF's half of that seam.

    def test_77_is_lane_lock_contended(self):
        """77 is reify's opt-in distinct lane-lock refusal code (reify 5568)."""
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert (
            _seed_rc_to_unavailable(77)
            is WarmLaneUnavailable.LANE_LOCK_CONTENDED
        )

    def test_lane_lock_contended_enum_member_value(self):
        """The enum member exists and carries the documented wire value."""
        assert WarmLaneUnavailable.LANE_LOCK_CONTENDED.value == 'lane_lock_contended'

    def test_77_arm_is_additive_and_does_not_narrow_75(self):
        """Regression fence — the rc 77 arm is purely ADDITIVE.

        75 must KEEP meaning DISK_PRESSURE *alongside* 77 meaning
        LANE_LOCK_CONTENDED: a lane whose checked-out seed script predates
        reify 5568 still emits 75 for a lock refusal (the capability probe
        fails CLOSED for such lanes, so the flag is omitted and the old code
        is what arrives), and DF has its own genuine exit-75 producer that is
        NOT seed — the ε pre-acquire disk-guard path, where 75 really does
        mean disk pressure.  Narrowing 75 would break both.  Disambiguation
        comes ONLY from the opt-in 77.

        Deliberately asserts ONLY the 75/77 coexistence, not the whole
        taxonomy: 76 -> BASE_ABSENT and 1/127 -> FAULT are already pinned by
        test_76_is_base_absent / test_1_is_fault / test_127_is_fault directly
        above, and re-asserting them here would make one future taxonomy
        change fail in two places for a single reason (amendment,
        reviewer_comprehensive test-coverage).
        """
        from orchestrator.git_ops import _seed_rc_to_unavailable
        assert _seed_rc_to_unavailable(75) is WarmLaneUnavailable.DISK_PRESSURE
        assert (
            _seed_rc_to_unavailable(77)
            is WarmLaneUnavailable.LANE_LOCK_CONTENDED
        )


class TestWarmLaneBaseResolvable:
    """GitOps._warm_lane_base_resolvable() — tri-state warm-base health probe.

    Resolves the base with the SAME D8 rule as _seed_warm_lane (git_ops.py
    ~1619-1623: ``base.parent / base.readlink()``, NOT ``Path.resolve()``) so
    the gate's verdict matches what a real seed invocation would experience.
    """

    def _config_with_base(self, base_target_dir: str) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
            warm_lane_base_target_dir=base_target_dir,
        )

    def test_present_nonempty_dir_is_ok(self, wl_git_repo: Path, tmp_path: Path):
        from orchestrator.git_ops import WarmBaseHealth
        base = tmp_path / 'base'
        base.mkdir()
        (base / 'sentinel').write_text('x\n')
        git_ops = GitOps(self._config_with_base(str(base)), wl_git_repo, warm_lane_pool_size=1)

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.OK

    def test_missing_dir_is_absent(self, wl_git_repo: Path, tmp_path: Path):
        from orchestrator.git_ops import WarmBaseHealth
        base = tmp_path / 'does_not_exist'
        git_ops = GitOps(self._config_with_base(str(base)), wl_git_repo, warm_lane_pool_size=1)

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.ABSENT

    def test_present_empty_dir_is_absent(self, wl_git_repo: Path, tmp_path: Path):
        from orchestrator.git_ops import WarmBaseHealth
        base = tmp_path / 'empty_base'
        base.mkdir()
        git_ops = GitOps(self._config_with_base(str(base)), wl_git_repo, warm_lane_pool_size=1)

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.ABSENT

    def test_symlink_to_present_gen_dir_is_ok(self, wl_git_repo: Path, tmp_path: Path):
        from orchestrator.git_ops import WarmBaseHealth
        base_dir = tmp_path / 'bases'
        base_dir.mkdir()
        gen_dir = base_dir / '.gen.0'
        gen_dir.mkdir()
        (gen_dir / 'sentinel').write_text('x\n')
        target_symlink = base_dir / 'target'
        target_symlink.symlink_to('.gen.0')  # relative sibling, matches reify
        git_ops = GitOps(
            self._config_with_base(str(target_symlink)), wl_git_repo, warm_lane_pool_size=1,
        )

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.OK

    def test_symlink_to_missing_gen_dir_is_absent(self, wl_git_repo: Path, tmp_path: Path):
        """Proves the D8 base.parent / base.readlink() join (NOT Path.resolve())."""
        from orchestrator.git_ops import WarmBaseHealth
        base_dir = tmp_path / 'bases'
        base_dir.mkdir()
        target_symlink = base_dir / 'target'
        target_symlink.symlink_to('.gen.0')  # .gen.0 does NOT exist
        git_ops = GitOps(
            self._config_with_base(str(target_symlink)), wl_git_repo, warm_lane_pool_size=1,
        )

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.ABSENT

    def test_non_dir_base_is_indeterminate(self, wl_git_repo: Path, tmp_path: Path):
        """A base path that is a regular FILE raises on iterdir() → INDETERMINATE
        (fail-safe: a transient stat/readlink hiccup must never masquerade as a
        genuine outage and trip the host-wide hard-down latch)."""
        from orchestrator.git_ops import WarmBaseHealth
        base = tmp_path / 'not_a_dir'
        base.write_text('this is a file, not a directory\n')
        git_ops = GitOps(self._config_with_base(str(base)), wl_git_repo, warm_lane_pool_size=1)

        assert git_ops._warm_lane_base_resolvable() is WarmBaseHealth.INDETERMINATE


# ===========================================================================
# Task 2061 step-3: RED — GitOps.acquire_warm_lane pre-acquire base-health gate
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneBaseAbsent:
    """Integration: acquire_warm_lane() is gated by _warm_lane_base_resolvable().

    Mirrors TestAcquireWarmLaneDiskGuard (test_warm_lane_disk_guard.py) — an
    absent CoW seed base is a HOST-SCOPED pool condition, so it must
    short-circuit acquire_warm_lane BEFORE any lane is touched (no
    worktree-add, no seed invocation), returning BASE_ABSENT — NOT FAULT —
    so the caller requeues (fail-open, inv.6) instead of escalating a
    per-task blocked+L1.
    """

    def _config_with_base(self, base_target_dir: str) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
            warm_lane_base_target_dir=base_target_dir,
        )

    async def test_absent_base_returns_base_absent(
        self, wl_git_repo: Path,
    ):
        """Absent warm_lane_base_target_dir ⇒ BASE_ABSENT (NOT FAULT)."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        config = self._config_with_base(str(wl_git_repo / 'does_not_exist_base'))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        result = await git_ops.acquire_warm_lane('A', start_ref)

        assert result is WarmLaneUnavailable.BASE_ABSENT, (
            f'Expected BASE_ABSENT; got {result!r}'
        )

    async def test_absent_base_lane_dir_not_created(
        self, wl_git_repo: Path,
    ):
        """BASE_ABSENT path: no worktree-add or seed ran (lane dir absent)."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        config = self._config_with_base(str(wl_git_repo / 'does_not_exist_base'))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        await git_ops.acquire_warm_lane('A', start_ref)

        assert not (git_ops.worktree_base / '_lane-0').exists(), (
            'Lane dir must not be created when base is absent'
        )

    async def test_absent_base_lane_stays_free(
        self, wl_git_repo: Path,
    ):
        """BASE_ABSENT path: pool lane stays FREE — no ASSIGNED leak."""
        from orchestrator.warm_lane_pool import LaneState

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        config = self._config_with_base(str(wl_git_repo / 'does_not_exist_base'))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        await git_ops.acquire_warm_lane('A', start_ref)

        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(
            git_ops.worktree_base / '_lane-0'
        ) == LaneState.FREE, 'Lane-0 must stay FREE when base is absent'

    async def test_healthy_base_control_returns_worktree_info_unchanged(
        self, wl_git_repo: Path, tmp_path: Path,
    ):
        """GREEN control: base present+non-empty ⇒ acquire proceeds exactly as today."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        healthy_base = tmp_path / 'healthy_base'
        healthy_base.mkdir()
        (healthy_base / 'sentinel').write_text('x\n')
        config = self._config_with_base(str(healthy_base))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        result = await git_ops.acquire_warm_lane('A', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'Healthy base must return WorktreeInfo unchanged; got {result!r}'
        )
        assert result.path == git_ops.worktree_base / '_lane-0'


# ===========================================================================
# Task 2061 step-5: RED — create_worktree raises WarmLanePoolHardDown
# ===========================================================================


@pytest.mark.asyncio
class TestCreateWorktreeWarmLanePoolHardDown:
    """create_worktree() raises WarmLanePoolHardDown when the warm base is
    absent — mirrors test_create_worktree_raises_warm_lane_disk_pressure
    (test_warm_lane_disk_guard.py). A HOST-SCOPED pool condition must
    requeue (fail-open, inv.6), never escalate a per-task blocked+L1.
    """

    def _config_with_base(self, base_target_dir: str) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
            warm_lane_base_target_dir=base_target_dir,
        )

    async def test_create_worktree_raises_warm_lane_pool_hard_down(
        self, wl_git_repo: Path,
    ):
        from orchestrator.git_ops import WarmLanePoolHardDown

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        config = self._config_with_base(str(wl_git_repo / 'does_not_exist_base'))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)

        with pytest.raises(WarmLanePoolHardDown):
            await git_ops.create_worktree('A')

    async def test_hard_down_lane_not_seeded_and_stays_free(
        self, wl_git_repo: Path,
    ):
        """No lane target was seeded (no worktree-add/seed ran); pool lane FREE."""
        from orchestrator.git_ops import WarmLanePoolHardDown
        from orchestrator.warm_lane_pool import LaneState

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        config = self._config_with_base(str(wl_git_repo / 'does_not_exist_base'))
        git_ops = GitOps(config, wl_git_repo, warm_lane_pool_size=1)

        with pytest.raises(WarmLanePoolHardDown):
            await git_ops.create_worktree('A')

        lane = git_ops.worktree_base / '_lane-0'
        assert not (lane / 'target' / 'seeded.bin').exists(), (
            'seeded.bin must not exist — seed must not run before hard-down blocks'
        )
        assert not lane.exists(), 'Lane dir must not be created'
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(lane) == LaneState.FREE, (
            'Lane must stay FREE — no ASSIGNED leak'
        )

    async def test_warm_lane_pool_hard_down_is_a_warm_lane_requeue(self):
        from orchestrator.git_ops import WarmLanePoolHardDown, WarmLaneRequeue

        assert issubclass(WarmLanePoolHardDown, WarmLaneRequeue)


# ===========================================================================
# Step-5: RED — GitOps._seed_warm_lane
# ===========================================================================


async def _make_lane_dir(repo: Path, lane_name: str = '_lane-0') -> Path:
    """Create a real worktree at <repo>/.worktrees/<lane_name> for seeding tests."""
    worktree_base = repo / '.worktrees'
    worktree_base.mkdir(parents=True, exist_ok=True)
    lane = worktree_base / lane_name
    # Use git worktree add to create the lane as a real registered worktree
    await _run(
        ['git', 'worktree', 'add', '-b', f'task/{lane_name}', str(lane), 'HEAD'],
        cwd=repo,
    )
    return lane


@pytest.mark.asyncio
class TestSeedWarmLane:
    async def test_seed_calls_script_with_correct_args(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """_seed_warm_lane invokes seed-warm-lane.sh with <base_target> <lane> <mode>.

        Returns 0 (int) on success.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # Create a real lane worktree so the script can live inside it
        lane = await _make_lane_dir(wl_git_repo, '_lane-0')

        # Write a stub seed-warm-lane.sh into the lane's scripts dir.
        # The stub appends its argv (space-joined) to a marker file.
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        marker = lane / 'seed_args.txt'
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text(
            f'#!/usr/bin/env bash\necho "$@" >> {marker}\n'
        )
        script.chmod(0o755)

        result = await git_ops._seed_warm_lane(lane, '--fresh-checkout')

        assert result == 0, f'Expected rc=0 (success), got {result!r}'
        assert marker.exists(), 'seed-warm-lane.sh was not called (marker missing)'
        recorded = marker.read_text().strip()
        base_target = str(git_ops.warm_lane_base_target_path)
        expected = f'{base_target} {lane} --fresh-checkout'
        assert recorded == expected, (
            f'Wrong args: got {recorded!r}, expected {expected!r}'
        )

    async def test_seed_absent_script_returns_nonzero(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Absent seed-warm-lane.sh → returns non-zero sentinel (127), never raises."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        lane = await _make_lane_dir(wl_git_repo, '_lane-abs')
        # No script installed in lane/scripts/
        result = await git_ops._seed_warm_lane(lane, '--fresh-checkout')
        assert result != 0, f'Expected non-zero rc for absent script, got {result!r}'
        # Sentinel for absent script is 127 (command-not-found convention)
        assert result == 127, f'Expected sentinel 127 for absent script, got {result!r}'

    async def test_seed_nonzero_exit_returns_exit_code(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Script that exits 1 → returns exactly 1 (preserves the exit code), never raises."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        lane = await _make_lane_dir(wl_git_repo, '_lane-fail')

        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text('#!/usr/bin/env bash\necho "failure" >&2\nexit 1\n')
        script.chmod(0o755)

        result = await git_ops._seed_warm_lane(lane, '--fresh-checkout')
        assert result == 1, f'Expected rc=1 (script exit code), got {result!r}'

    async def test_seed_reset_in_place_mode_passes_correct_flag(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """_seed_warm_lane with '--reset-in-place' passes the correct mode flag.

        Returns 0 (int) on success.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        lane = await _make_lane_dir(wl_git_repo, '_lane-rip')

        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        marker = lane / 'seed_args_rip.txt'
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text(
            f'#!/usr/bin/env bash\necho "$@" >> {marker}\n'
        )
        script.chmod(0o755)

        result = await git_ops._seed_warm_lane(lane, '--reset-in-place')
        assert result == 0, f'Expected rc=0 (success), got {result!r}'
        recorded = marker.read_text().strip()
        assert recorded.endswith('--reset-in-place')

    async def test_seed_disk_pressure_exit_75_returns_75(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Script that exits 75 (EX_TEMPFAIL / disk-pressure) → returns exactly 75.

        This is the DISK_PRESSURE discriminant: exit 75 must be preserved as-is
        so the caller can distinguish transient disk pressure from a generic fault.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        lane = await _make_lane_dir(wl_git_repo, '_lane-dp')

        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text('#!/usr/bin/env bash\necho "disk pressure" >&2\nexit 75\n')
        script.chmod(0o755)

        result = await git_ops._seed_warm_lane(lane, '--fresh-checkout')
        assert result == 75, (
            f'Expected rc=75 (EX_TEMPFAIL disk-pressure discriminant), got {result!r}'
        )


# ===========================================================================
# Step-7: RED — GitOps.acquire_warm_lane (create-once / first-time)
# ===========================================================================


async def _add_seed_and_debug_port_scripts(repo: Path, port: int = 39411) -> Path:
    """Commit stub seed-warm-lane.sh + setup-worktree-debug-port.sh into repo main.

    The seed script creates <lane>/target/seeded.bin (simulating a CoW copy)
    and the debug-port script just echoes <port>.
    """
    scripts_dir = repo / 'scripts'
    scripts_dir.mkdir(parents=True, exist_ok=True)

    seed_script = scripts_dir / 'seed-warm-lane.sh'
    seed_script.write_text(
        '#!/usr/bin/env bash\n'
        '# argv: <base_target> <lane_dir> <mode>\n'
        'LANE_DIR="$2"\n'
        'mkdir -p "$LANE_DIR/target"\n'
        'echo "seeded" > "$LANE_DIR/target/seeded.bin"\n'
    )
    seed_script.chmod(0o755)

    debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
    debug_script.write_text(f'#!/usr/bin/env bash\necho {port}\n')
    debug_script.chmod(0o755)

    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'add stub seed + debug-port scripts'], cwd=repo)
    return scripts_dir


async def _head_is_detached(lane: Path) -> bool:
    """True iff *lane*'s HEAD is detached (``git symbolic-ref -q HEAD`` fails)."""
    rc, _, _ = await _run(['git', 'symbolic-ref', '-q', 'HEAD'], cwd=lane)
    return rc != 0


@pytest.mark.asyncio
class TestPrewarmPool:
    """GitOps.prewarm_pool eagerly materializes every pool lane to the same
    at-rest state a released idle lane has: a registered worktree on a DETACHED
    HEAD with a seeded target/, left FREE (task 2879)."""

    async def test_fresh_pool_materializes_all_lanes(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """On a fresh pool (no on-disk lanes) prewarm materializes all N lanes."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        result = await git_ops.prewarm_pool(start_ref)

        base = git_ops.worktree_base
        pool = git_ops.warm_lane_pool
        assert pool is not None
        for k in range(3):
            lane = base / f'_lane-{k}'
            # (a) registered worktree on disk
            assert await git_ops._is_registered_worktree(lane), (
                f'{lane} must be a registered worktree after prewarm'
            )
            # (b) DETACHED HEAD, no task/... branch, at start_ref
            assert await _head_is_detached(lane), (
                f'{lane} HEAD must be detached (no task branch) after prewarm'
            )
            _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
            assert head_sha.strip() == start_ref
            # (c) seeded target/seeded.bin (proof _seed_warm_lane ran)
            assert (lane / 'target' / 'seeded.bin').exists(), (
                f'{lane}/target/seeded.bin must exist (seed ran)'
            )
            # (d) pool slot still FREE — prewarm must NOT acquire
            assert pool.state(lane) == LaneState.FREE, (
                f'{lane} pool slot must stay FREE after prewarm'
            )

        # (e) structured accounting
        assert result.target == 3
        assert result.materialized == 3
        assert result.already_resident == 0
        assert result.failed == 0

    async def test_prewarm_creates_no_task_branch(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """No ``task/...`` branch is fabricated for any prewarmed lane."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        await git_ops.prewarm_pool(start_ref)

        # No branch named after any lane exists; the branch namespace carries no
        # task/_lane-* refs (prewarm uses --detach, never -b).
        _, branches, _ = await _run(
            ['git', 'for-each-ref', '--format=%(refname:short)', 'refs/heads/task/'],
            cwd=wl_git_repo,
        )
        assert branches.strip() == '', (
            f'prewarm must not fabricate any task/ branch; got: {branches!r}'
        )

    async def test_second_prewarm_is_idempotent(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """A second prewarm on a fully-resident pool re-adds/reseeds nothing."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        # First pass materializes all 3.
        first = await git_ops.prewarm_pool(start_ref)
        assert first.materialized == 3

        base = git_ops.worktree_base
        # Snapshot each seeded.bin's mtime so we can prove no reseed happened.
        pre_mtimes = {
            k: (base / f'_lane-{k}' / 'target' / 'seeded.bin').stat().st_mtime_ns
            for k in range(3)
        }

        # Second pass: install a spy that would fire if any resident lane were
        # reseeded — it must NOT be called at all.
        with patch.object(
            git_ops, '_seed_warm_lane', new=AsyncMock(return_value=0),
        ) as seed_spy:
            second = await git_ops.prewarm_pool(start_ref)

        seed_spy.assert_not_called()
        assert second.already_resident == 3
        assert second.materialized == 0
        assert second.failed == 0
        assert second.target == 3
        # seeded.bin untouched (no reseed) for every resident lane.
        for k in range(3):
            post = (base / f'_lane-{k}' / 'target' / 'seeded.bin').stat().st_mtime_ns
            assert post == pre_mtimes[k], (
                f'_lane-{k} seeded.bin must be untouched on idempotent re-prewarm'
            )

    async def test_mixed_rematerializes_only_missing_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After removing one lane, a re-prewarm materializes exactly that one."""
        import shutil

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        await git_ops.prewarm_pool(start_ref)

        # Tear one lane's dir out from under git + prune its registration.
        base = git_ops.worktree_base
        gone = base / '_lane-1'
        shutil.rmtree(gone)
        await _run(['git', 'worktree', 'prune'], cwd=wl_git_repo)
        assert not await git_ops._is_registered_worktree(gone)

        result = await git_ops.prewarm_pool(start_ref)

        assert result.materialized == 1
        assert result.already_resident == 2
        assert result.failed == 0
        # The removed lane is back: registered + seeded.
        assert await git_ops._is_registered_worktree(gone)
        assert (gone / 'target' / 'seeded.bin').exists()

    async def test_all_seeds_fail_torn_down_and_shortfall_warned(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, caplog,
    ):
        """Every seed failing: loop continues, half-created worktrees torn
        down, all failures recorded, and a shortfall WARNING is emitted."""
        import logging

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        base = git_ops.worktree_base

        # Force every seed to fail (rc=1), mirroring test_git_ops.py's
        # _failing_seed pattern. prewarm must NOT raise and must iterate ALL
        # lanes despite each failure.
        with patch.object(
            git_ops, '_seed_warm_lane', new=AsyncMock(return_value=1),
        ), caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.prewarm_pool(start_ref)

        # (a) iterated all 3 lanes despite the failures (never raised).
        assert result.target == 3
        # (c) all failed, none materialized, each recorded with its rc.
        assert result.failed == 3
        assert result.materialized == 0
        assert result.already_resident == 0
        assert len(result.failures) == 3
        failed_lanes = {lane for lane, _rc in result.failures}
        assert failed_lanes == {base / f'_lane-{k}' for k in range(3)}
        assert all(rc == 1 for _lane, rc in result.failures)

        # (b) each half-created worktree torn down — a failed lane must never
        # masquerade as materialized (not left registered).
        for k in range(3):
            lane = base / f'_lane-{k}'
            assert not await git_ops._is_registered_worktree(lane), (
                f'{lane} must be torn down after a failed seed, not left registered'
            )

        # (d) shortfall WARNING emitted (resident+materialized < target).
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            'prewarm_pool' in m and 'shortfall' in m.lower() for m in warnings
        ), f'expected a prewarm_pool shortfall WARNING; got: {warnings!r}'

    async def test_one_seed_fails_partial_materialize_still_warns(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, caplog,
    ):
        """Only one lane's seed fails: that lane is torn down + counted failed,
        the other two materialize, and a shortfall WARNING still fires."""
        import logging

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        base = git_ops.worktree_base
        real_seed = git_ops._seed_warm_lane

        # Fail exactly the middle lane's seed; the other two seed for real.
        async def _seed_middle_fails(lane, mode, **kwargs):
            if lane == base / '_lane-1':
                return 1
            return await real_seed(lane, mode, **kwargs)

        with patch.object(
            git_ops, '_seed_warm_lane', new=AsyncMock(side_effect=_seed_middle_fails),
        ), caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.prewarm_pool(start_ref)

        assert result.target == 3
        assert result.materialized == 2
        assert result.failed == 1
        assert result.already_resident == 0
        assert [lane for lane, _rc in result.failures] == [base / '_lane-1']

        # The failed lane is torn down; the two good lanes are resident + seeded.
        assert not await git_ops._is_registered_worktree(base / '_lane-1')
        for k in (0, 2):
            lane = base / f'_lane-{k}'
            assert await git_ops._is_registered_worktree(lane)
            assert (lane / 'target' / 'seeded.bin').exists()

        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            'prewarm_pool' in m and 'shortfall' in m.lower() for m in warnings
        ), f'expected a prewarm_pool shortfall WARNING; got: {warnings!r}'

    async def test_absent_base_short_circuits_touching_no_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, caplog,
    ):
        """The feature's primary fail-open safety property: when the CoW seed
        base is ABSENT, prewarm short-circuits BEFORE creating any worktree
        (materialized==0, nothing registered) and logs the base-absent
        WARNING — it must NEVER mass-create lanes against a missing base."""
        import logging

        from orchestrator.git_ops import WarmBaseHealth

        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        base = git_ops.worktree_base
        # Force the base-health gate to read ABSENT (mirrors acquire's
        # pre-acquire gate); prewarm must touch no lane.
        with patch.object(
            git_ops, '_warm_lane_base_resolvable',
            return_value=WarmBaseHealth.ABSENT,
        ), caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.prewarm_pool(start_ref)

        # No lane touched: none created, none materialized. target reflects the
        # configured pool size (len(lanes)), with all counters zeroed — the
        # documented ABSENT-path exception to the accounting invariant.
        assert result.target == 3
        assert result.materialized == 0
        assert result.already_resident == 0
        assert result.failed == 0
        assert result.failures == []
        for k in range(3):
            lane = base / f'_lane-{k}'
            assert not await git_ops._is_registered_worktree(lane), (
                f'{lane} must NOT be created when the CoW base is ABSENT'
            )

        # The dedicated base-absent WARNING is the visible signal here.
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            'prewarm_pool' in m and 'absent' in m.lower() for m in warnings
        ), f'expected a prewarm_pool base-absent WARNING; got: {warnings!r}'

    async def test_disabled_pool_is_a_noop(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """With no warm-lane pool (warm_lane_pool is None) prewarm is a pure
        no-op returning PoolPrewarmResult(target=0)."""
        from orchestrator.git_ops import PoolPrewarmResult

        # No warm_lane_pool_size → GitOps.warm_lane_pool is None.
        git_ops = GitOps(wl_git_config_on, wl_git_repo)
        assert git_ops.warm_lane_pool is None
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        result = await git_ops.prewarm_pool(start_ref)

        assert result == PoolPrewarmResult(target=0)
        assert result.target == 0
        assert result.materialized == 0
        assert result.already_resident == 0
        assert result.failed == 0
        assert result.failures == []


@pytest.mark.asyncio
class TestAcquireWarmLaneCreateOnce:
    """acquire_warm_lane creates a new worktree+branch and seeds it on first call."""

    async def test_acquire_returns_worktree_info(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """acquire_warm_lane returns WorktreeInfo with lane path, base_commit, debug port."""
        from orchestrator.git_ops import WorktreeInfo
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)

        # Get start_ref (main HEAD)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)

        assert isinstance(info, WorktreeInfo)
        assert isinstance(info, WorktreeInfo)

    async def test_acquire_lane_path_is_pool_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Returned WorktreeInfo.path is _lane-0 (first free lane), not a branch-named dir."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)

        assert isinstance(info, WorktreeInfo)
        expected_lane = git_ops.worktree_base / '_lane-0'
        assert info.path == expected_lane

    async def test_acquire_lane_is_registered_worktree(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """The lane is a registered git worktree after acquire."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert await git_ops._is_registered_worktree(info.path)

    async def test_acquire_lane_on_correct_branch(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """The lane's HEAD is on task/task-A at the start_ref SHA."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)

        # Check HEAD SHA matches start_ref
        _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info.path)
        assert head_sha.strip() == start_ref

        # Check branch name
        _, branch, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=info.path,
        )
        assert branch.strip() == 'task/task-A'

    async def test_acquire_lane_has_base_commit(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """WorktreeInfo.base_commit is set (40-char SHA)."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert len(info.base_commit) == 40

    async def test_acquire_provides_debug_port(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Debug-port re-provision ran: WorktreeInfo.reify_debug_port == 39411."""
        await _add_seed_and_debug_port_scripts(wl_git_repo, port=39411)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert info.reify_debug_port == 39411

    async def test_acquire_seed_invoked_with_fresh_checkout(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """seed-warm-lane.sh is called with --fresh-checkout on first acquire."""
        # Replace seed script with one that logs its mode arg
        scripts_dir = wl_git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        mode_log = wl_git_repo / 'seed_mode.txt'
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            f'#!/usr/bin/env bash\n'
            f'echo "$3" >> {mode_log}\n'
            f'mkdir -p "$2/target"\n'
            f'echo seeded > "$2/target/seeded.bin"\n'
        )
        seed_script.chmod(0o755)
        # Add debug-port script
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=wl_git_repo)
        await _run(['git', 'commit', '-m', 'add mode-logging scripts'], cwd=wl_git_repo)

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert mode_log.exists(), 'seed script was not called'
        assert mode_log.read_text().strip() == '--fresh-checkout'

    async def test_acquire_target_dir_is_warm(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """The lane's target/seeded.bin exists (CoW seed ran)."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert (info.path / 'target' / 'seeded.bin').exists()

    async def test_acquire_marks_pool_lane_assigned(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After acquire, the pool marks _lane-0 ASSIGNED."""
        from orchestrator.warm_lane_pool import LaneState
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.ASSIGNED

    async def test_acquire_exhausted_returns_exhausted(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Pool exhaustion: acquire returns WarmLaneUnavailable.EXHAUSTED (backpressure)."""
        await _add_seed_and_debug_port_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        # Exhaust the pool with the first acquire
        info1 = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info1, WorktreeInfo), f'Expected WorktreeInfo, got {info1!r}'

        # Next acquire must return EXHAUSTED — never bare None
        info2 = await git_ops.acquire_warm_lane('task-B', start_ref)
        assert info2 is WarmLaneUnavailable.EXHAUSTED, (
            f'Expected WarmLaneUnavailable.EXHAUSTED on pool exhaustion, got {info2!r}'
        )

    async def test_acquire_absent_seed_returns_fault(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """No seed-warm-lane.sh → acquire returns WarmLaneUnavailable.FAULT (infra fault)."""
        # No scripts committed — seed will fail with rc=127 (absent script sentinel)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert info is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT for absent seed script, got {info!r}'
        )

    async def test_acquire_seed_fault_deletes_degenerate_branch_via_primitive(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Task 2112 angle A/2: create-once seed-fault teardown deletes the
        just-created degenerate branch ref when the primitive is certain.

        ``git worktree add -b task/<id>`` succeeds (creating the branch at
        start_ref), then the seed faults (no seed-warm-lane.sh committed —
        rc=127). The pre-existing teardown removes the WORKTREE but leaves
        the zero-commit branch ref parked. With warm_lane_ref_is_degenerate
        mocked True (primitive says degenerate), the branch ref must now be
        deleted too.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        git_ops.warm_lane_ref_is_degenerate = AsyncMock(return_value=True)

        info = await git_ops.acquire_warm_lane('321', start_ref)
        assert info is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT for absent seed script, got {info!r}'
        )

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/321'], cwd=wl_git_repo,
        )
        assert rc != 0, (
            'degenerate task-branch ref must be deleted after seed-fault '
            'teardown when the primitive says degenerate'
        )

    async def test_acquire_seed_fault_retains_branch_when_primitive_says_not_degenerate(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Precision companion: primitive False (or absent-script fail-soft
        default) → seed-fault teardown behaves exactly as before — the
        branch ref is retained, not deleted.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        git_ops.warm_lane_ref_is_degenerate = AsyncMock(return_value=False)

        info = await git_ops.acquire_warm_lane('322', start_ref)
        assert info is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT for absent seed script, got {info!r}'
        )

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/322'], cwd=wl_git_repo,
        )
        assert rc == 0, (
            'branch ref must be retained when the primitive says not-degenerate '
            '(fail-soft default preserves current behaviour)'
        )

    async def test_acquire_seed_fault_retains_branch_with_commits_despite_primitive_true(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Second-guard precision: a branch with real commits beyond main
        must survive even when the primitive reports degenerate=True.

        ``_delete_branch_if_on_main`` (git_ops.py:2924's "second guard"
        comment) independently checks ``_branch_has_commits_beyond_main``
        and refuses to delete a branch that carries WIP, regardless of what
        ``warm_lane_ref_is_degenerate`` reports. The seed script here commits
        to the lane's branch before faulting, simulating partial work landed
        prior to the failure, so this exercises that structural guard rather
        than relying solely on the (mocked) primitive being correct.
        """
        scripts_dir = wl_git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            '#!/usr/bin/env bash\n'
            '# argv: <base_target> <lane_dir> <mode>\n'
            'set -e\n'
            'LANE_DIR="$2"\n'
            'echo "wip" > "$LANE_DIR/wip_file.txt"\n'
            'git -C "$LANE_DIR" add wip_file.txt\n'
            'git -C "$LANE_DIR" commit -m "wip before fault" --quiet\n'
            'exit 1\n'
        )
        seed_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=wl_git_repo)
        await _run(
            ['git', 'commit', '-m', 'add committing-then-faulting seed script'],
            cwd=wl_git_repo,
        )

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        # Primitive says degenerate — but the branch actually carries a real
        # commit beyond main, so the second guard must retain it anyway.
        git_ops.warm_lane_ref_is_degenerate = AsyncMock(return_value=True)

        info = await git_ops.acquire_warm_lane('323', start_ref)
        assert info is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT for faulting seed script, got {info!r}'
        )

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/323'], cwd=wl_git_repo,
        )
        assert rc == 0, (
            'branch ref carrying a real commit beyond main must be retained '
            'even when warm_lane_ref_is_degenerate reports True — '
            '_delete_branch_if_on_main is a second, independent guard'
        )

    async def test_acquire_create_once_seed_disk_pressure_returns_disk_pressure(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Create-once acquire whose seed exits 75 → WarmLaneUnavailable.DISK_PRESSURE.

        The lane is released back to FREE (no leaked ASSIGNED lanes).
        """
        from orchestrator.warm_lane_pool import LaneState

        # Commit a seed script that exits 75 + a debug-port script
        scripts_dir = wl_git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            '#!/usr/bin/env bash\necho "disk pressure" >&2\nexit 75\n'
        )
        seed_script.chmod(0o755)
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=wl_git_repo)
        await _run(['git', 'commit', '-m', 'add disk-pressure seed script'], cwd=wl_git_repo)

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        start_ref = start_ref.strip()

        result = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert result is WarmLaneUnavailable.DISK_PRESSURE, (
            f'Expected WarmLaneUnavailable.DISK_PRESSURE for seed exit 75, got {result!r}'
        )

        # Lane must be released back to FREE — no leaked ASSIGNED lanes
        assert git_ops.warm_lane_pool is not None
        lane = git_ops.warm_lane_pool._base / '_lane-0'
        assert git_ops.warm_lane_pool.state(lane) == LaneState.FREE, (
            f'Lane must be FREE after DISK_PRESSURE failure, got {git_ops.warm_lane_pool.state(lane)!r}'
        )


# ===========================================================================
# Step-9: RED — reset-in-place reuse (reset-determinism + warmth retention)
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneResetInPlace:
    """Second acquire on an already-registered lane: reset-in-place, no re-seed."""

    async def _make_two_commits(self, repo: Path) -> tuple[str, str]:
        """Make two distinct commits in repo; return (sha_A, sha_B)."""
        # Commit A: add file_a.txt
        (repo / 'file_a.txt').write_text('version A\n')
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', 'commit A'], cwd=repo)
        _, sha_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)

        # Commit B: replace file_a.txt with different content
        (repo / 'file_a.txt').write_text('version B\n')
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', 'commit B'], cwd=repo)
        _, sha_b, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
        return sha_a.strip(), sha_b.strip()

    async def _make_repo_with_scripts_and_two_commits(
        self, repo: Path,
    ) -> tuple[str, str]:
        """Add seed+debug scripts, then make two commits. Returns (sha_A, sha_B)."""
        # Add a seed script that logs calls (not creates target/ — warmth test uses
        # manually written target/ file to simulate a prior warm build)
        scripts_dir = repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        seed_marker = repo / 'seed_calls.txt'
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            f'#!/usr/bin/env bash\n'
            f'echo "called:$3" >> {seed_marker}\n'
            f'mkdir -p "$2/target"\n'
            f'echo "seeded" > "$2/target/seeded.bin"\n'
        )
        seed_script.chmod(0o755)
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', 'add scripts'], cwd=repo)

        return await self._make_two_commits(repo)

    async def test_reacquire_returns_same_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Second acquire of a released lane returns the same _lane-0 path."""
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        assert git_ops.warm_lane_pool is not None
        # Release the lane (mark FREE directly — release_warm_lane comes in step-12)
        await git_ops.warm_lane_pool.release(info_a.path)

        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)
        assert info_b.path == info_a.path  # same _lane-0

    async def test_reacquire_head_is_at_new_commit(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After reset-in-place, HEAD is at commit B (different from A)."""
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)

        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)

        _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_b.path)
        assert head_sha.strip() == sha_b

    async def test_reacquire_source_tree_is_clean(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Source tree is bit-identical to a fresh checkout: stray.txt gone, git status clean."""
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)

        # Simulate stray work: untracked file and modification of tracked file
        (info_a.path / 'stray.txt').write_text('should be gone\n')
        (info_a.path / 'file_a.txt').write_text('dirty modification\n')
        # Warm artifact must survive
        (info_a.path / 'target').mkdir(exist_ok=True)
        (info_a.path / 'target' / 'cache.bin').write_bytes(b'\x00' * 128)

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)
        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)

        # stray.txt must be gone
        assert not (info_b.path / 'stray.txt').exists()

        # git status must be clean (only target/ excluded)
        _, status_out, _ = await _run(
            ['git', 'status', '--porcelain'], cwd=info_b.path,
        )
        # strip target/-related lines from status (target/ is excluded from clean)
        non_target_lines = [
            line for line in status_out.splitlines()
            if not line.strip().startswith('?? target/')
            and not line.strip().startswith('?? .task/')
        ]
        assert non_target_lines == [], f'Unexpected dirty files: {non_target_lines}'

    async def test_reacquire_retains_target_warmth(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Recycled lane's target/ is RE-SEEDED on the recycle path (D10).

        Before D10 this test asserted silent retention of target/cache.bin.
        D10 changes the contract: target/ is always re-seeded from the current
        base on a fresh-recycle acquire, so the assertion is that seed WAS
        invoked (seed_calls.txt gained a new entry), not just that a prior
        artifact survived silently.
        """
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        seed_marker = wl_git_repo / 'seed_calls.txt'
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        calls_after_first = (
            seed_marker.read_text() if seed_marker.exists() else ''
        ).splitlines()

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)
        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)

        calls_after_second = (
            seed_marker.read_text() if seed_marker.exists() else ''
        ).splitlines()
        # D10: seed MUST have been called on the recycle path
        assert len(calls_after_second) > len(calls_after_first), (
            'seed-warm-lane.sh was NOT called on recycle (D10 violation: no re-seed)'
        )
        # The recycle call must be with --fresh-checkout mode
        assert any('--fresh-checkout' in ln for ln in calls_after_second), (
            f'No --fresh-checkout call found in seed log: {calls_after_second}'
        )

    async def test_reacquire_calls_seed_fresh_checkout(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Second acquire for a DIFFERENT task on a recycled FREE lane MUST invoke
        _seed_warm_lane with mode '--fresh-checkout' (D10 always-re-seed-at-acquire).

        Before D10 this test was named test_reacquire_does_not_call_seed and
        asserted the opposite (no call on warm reacquire).  D10 inverts the
        contract: the fresh-recycle path always re-seeds, so seed_calls.txt
        must gain a new '--fresh-checkout' entry after the second acquire.
        """
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        seed_marker = wl_git_repo / 'seed_calls.txt'

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        # Record marker state after first (create-once) acquire
        calls_after_first = seed_marker.read_text() if seed_marker.exists() else ''

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)
        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)

        calls_after_second = seed_marker.read_text() if seed_marker.exists() else ''
        # D10: seed MUST be called on the recycle path (new line in marker)
        assert calls_after_second != calls_after_first, (
            'seed-warm-lane.sh was NOT called on recycle (D10 violation: no re-seed)'
        )
        # The recycle call must use --fresh-checkout mode
        new_calls = calls_after_second[len(calls_after_first):]
        assert '--fresh-checkout' in new_calls, (
            f'Recycle seed call did not use --fresh-checkout: {new_calls!r}'
        )

    async def test_reacquire_single_worktree_registration(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Exactly one _lane-0 registration in git worktree list after reacquire."""
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)

        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo)

        _, wt_list, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'], cwd=wl_git_repo,
        )
        lane_registrations = [
            line for line in wt_list.splitlines()
            if line.startswith('worktree ') and '_lane-0' in line
        ]
        assert len(lane_registrations) == 1

    async def test_recycle_reseed_fault_returns_fault(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Recycle path: failed re-seed (exit 1) → WarmLaneUnavailable.FAULT + lane released.

        When seed-warm-lane.sh exits non-zero (generic fault) on the RECYCLE path,
        acquire_warm_lane must return FAULT (NOT a WorktreeInfo — no degraded warmth).
        The lane is released back to FREE.
        """
        from orchestrator.warm_lane_pool import LaneState

        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # First acquire (create-once): passing seed → lane registered
        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo), f'prerequisite: create-once acquire must succeed, got {info_a!r}'
        lane_path = info_a.path

        # Overwrite the seed script in the MAIN REPO to exit 1 and commit it.
        fail_script = wl_git_repo / 'scripts' / 'seed-warm-lane.sh'
        fail_script.write_text(
            '#!/usr/bin/env bash\necho "forced failure" >&2\nexit 1\n'
        )
        fail_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=wl_git_repo)
        await _run(['git', 'commit', '-m', 'fail: seed script exits 1'], cwd=wl_git_repo)
        _, sha_fail, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        sha_fail = sha_fail.strip()

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(lane_path)

        # Second acquire for a DIFFERENT task: seed exits 1 → must return FAULT
        result = await git_ops.acquire_warm_lane('task-B', sha_fail)
        assert result is WarmLaneUnavailable.FAULT, (
            f'Recycle seed failure (exit 1) must return FAULT, got {result!r}'
        )
        # Lane must be released back to FREE — no leaked ASSIGNED lanes
        assert git_ops.warm_lane_pool.state(lane_path) == LaneState.FREE, (
            f'Lane must be FREE after FAULT, got {git_ops.warm_lane_pool.state(lane_path)!r}'
        )

    async def test_recycle_reseed_disk_pressure_returns_disk_pressure(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Recycle path: seed exits 75 → WarmLaneUnavailable.DISK_PRESSURE + lane released."""
        from orchestrator.warm_lane_pool import LaneState

        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # First acquire (create-once): passing seed → lane registered
        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo), f'prerequisite: create-once acquire must succeed, got {info_a!r}'
        lane_path = info_a.path

        # Overwrite the seed script to exit 75 (disk pressure) and commit it
        dp_script = wl_git_repo / 'scripts' / 'seed-warm-lane.sh'
        dp_script.write_text(
            '#!/usr/bin/env bash\necho "disk pressure" >&2\nexit 75\n'
        )
        dp_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=wl_git_repo)
        await _run(['git', 'commit', '-m', 'dp: seed script exits 75'], cwd=wl_git_repo)
        _, sha_dp, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        sha_dp = sha_dp.strip()

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(lane_path)

        # Second acquire: seed exits 75 → must return DISK_PRESSURE
        result = await git_ops.acquire_warm_lane('task-B', sha_dp)
        assert result is WarmLaneUnavailable.DISK_PRESSURE, (
            f'Recycle seed failure (exit 75) must return DISK_PRESSURE, got {result!r}'
        )
        # Lane must be released back to FREE
        assert git_ops.warm_lane_pool.state(lane_path) == LaneState.FREE, (
            f'Lane must be FREE after DISK_PRESSURE, got {git_ops.warm_lane_pool.state(lane_path)!r}'
        )

    async def test_recycle_reseed_is_thin_no_retained_bloat(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Recycle path (signal a): stray target/ artifact is removed before re-seed.

        A stray file placed under lane/target/ BEFORE the recycle acquire must be
        GONE after a successful recycle (the rm-before-seed defensive cleanup ran).
        The lane itself must be the same _lane-0 (same recycled lane, not cold-created).
        """
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # First acquire (create-once): lane registered, target/ seeded
        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo), f'prerequisite: create-once acquire must succeed, got {info_a!r}'
        lane_path = info_a.path

        # Plant a stray bloat artifact under target/ to simulate retained bloat
        (lane_path / 'target').mkdir(exist_ok=True)
        stray = lane_path / 'target' / 'bloat.bin'
        stray.write_bytes(b'\xde\xad\xbe\xef' * 64)
        assert stray.exists(), 'test setup: stray artifact must exist before recycle'

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(lane_path)

        # Second acquire (recycle, same seed script → exits 0): must succeed
        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)
        assert isinstance(info_b, WorktreeInfo), (
            f'Recycle acquire must succeed (WorktreeInfo), got {info_b!r}'
        )
        # Signal a: stray artifact must be gone (target/ was rm-before-seed)
        assert not stray.exists(), (
            'Stray target/ artifact must be removed by rm-before-seed on recycle'
        )
        # Same recycled lane (not a cold-created worktree_base/branch_name dir)
        assert info_b.path == lane_path, (
            f'Recycled lane path must be the same _lane-0, got {info_b.path}'
        )

    # -----------------------------------------------------------------------
    # Seed rc-failure routing through _reset_and_seed_recycled_lane (task 1932)
    #
    # test_recycle_reseed_fault_returns_fault (:1120) covers rc=1→FAULT via a
    # real bash script; test_recycle_reseed_disk_pressure_returns_disk_pressure
    # (:1163) covers rc=75→DISK_PRESSURE.  The rc=127 branch has its own log
    # message ("seed script absent") and was not covered explicitly; it is tested
    # here via monkeypatch to confirm the moved code still maps correctly.
    # -----------------------------------------------------------------------

    async def test_recycle_reseed_absent_seed_rc127_returns_fault(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Recycle path: _seed_warm_lane returns 127 → FAULT + lane FREE.

        Regression guard for the rc=127 branch moved into
        ``_reset_and_seed_recycled_lane`` (task 1932 step-2).  A missing seed
        script (rc=127 sentinel) must map to FAULT, not DISK_PRESSURE, and the
        lane must be released back to FREE with no ASSIGNED leak.

        Uses a monkeypatched ``_seed_warm_lane`` so the test does not require
        an actual absent script on disk; the real reset runs normally.
        """
        from orchestrator.warm_lane_pool import LaneState

        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # First acquire (create-once): passing seed → lane registered
        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo), (
            f'prerequisite: create-once acquire must succeed, got {info_a!r}'
        )
        lane_path = info_a.path

        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(lane_path)

        # Inject _seed_warm_lane returning 127 (absent seed script sentinel).
        # Called as self._seed_warm_lane(lane, '--fresh-checkout', lane_lock=...),
        # so the instance-attribute override receives (lane, mode) positionally.
        async def fake_seed_absent(lane_dir: Path, mode: str, **_kwargs: object) -> int:
            return 127

        monkeypatch.setattr(git_ops, '_seed_warm_lane', fake_seed_absent)

        # Second acquire: reset succeeds (real _reset_warm_lane), seed → 127
        result = await git_ops.acquire_warm_lane('task-B', sha_b)

        assert result is WarmLaneUnavailable.FAULT, (
            f'Recycle seed rc=127 (absent script) must return FAULT, got {result!r}'
        )
        # Lane must be released back to FREE — no leaked ASSIGNED lanes
        assert git_ops.warm_lane_pool.state(lane_path) == LaneState.FREE, (
            f'Lane must be FREE after rc=127 FAULT, '
            f'got {git_ops.warm_lane_pool.state(lane_path)!r}'
        )

    # -----------------------------------------------------------------------
    # R4: in-process reset+seed retry (task 1932)
    # -----------------------------------------------------------------------

    async def test_transient_reset_fault_retries_and_dispatches(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """R4: a transient reset fault retries once and dispatches successfully.

        Acceptance (1): first _reset_warm_lane call raises a transient error,
        the acquire path retries, and the task DISPATCHES (returns WorktreeInfo
        on the same lane at the new HEAD).

        RED driver: currently the first exception escapes the inline reset call
        (git_ops.py:2019), hits acquire_warm_lane's top-level except Exception
        and returns WarmLaneUnavailable.FAULT instead of a WorktreeInfo.
        """
        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo)
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)

        # Inject a transient (one-shot) reset fault via instance-level spy.
        # orig_reset is a bound method — calling orig_reset(*a, **k) is correct
        # because Python does NOT auto-prepend self for instance attributes.
        orig_reset = git_ops._reset_warm_lane
        calls: list[int] = []

        async def flaky_reset(*a: object, **k: object) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError(
                    'simulated transient git-clean race on lane disk state'
                )
            return await orig_reset(*a, **k)  # type: ignore[arg-type]

        monkeypatch.setattr(git_ops, '_reset_warm_lane', flaky_reset)

        info_b = await git_ops.acquire_warm_lane('task-B', sha_b)

        # Acceptance (1): task DISPATCHES on the same lane
        assert isinstance(info_b, WorktreeInfo), (
            f'Transient reset fault must self-heal via retry (R4); got {info_b!r}'
        )
        assert info_b.path == info_a.path, (
            f'Retry must reuse the same lane (_lane-0); got {info_b.path}'
        )
        assert len(calls) == 2, (
            f'_reset_warm_lane must have been called exactly twice (retried once); '
            f'got {len(calls)} call(s)'
        )
        # HEAD must be at sha_b (reset succeeded on retry)
        _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_b.path)
        assert head_sha.strip() == sha_b, (
            f'HEAD must be at sha_b after successful retry; '
            f'got {head_sha.strip()!r} expected {sha_b!r}'
        )

    async def test_persistent_reset_fault_returns_fault(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """R4 GUARD: a persistent reset fault still returns FAULT + lane is FREE.

        Acceptance (2): pinning the 1859 no-silent-degrade contract — the
        one-shot retry must NOT swallow a genuine fault.

        ``always_fail`` raises on every call.  After step-2's implementation
        the helper calls _reset_warm_lane twice (attempt 1 raises, attempt 2
        raises again), releases the lane, and returns FAULT.  The test asserts:
        - result is WarmLaneUnavailable.FAULT   (genuine fault escalates)
        - lane state is LaneState.FREE          (no ASSIGNED leak)

        Note: this test passes immediately after step-2 (not a RED driver).
        It is a REGRESSION GUARD that the one-shot retry preserves the
        FAULT-on-persistent-fault path (downstream RuntimeError →
        _mark_blocked → BLOCKED + L1 unchanged).
        """
        from orchestrator.warm_lane_pool import LaneState

        sha_a, sha_b = await self._make_repo_with_scripts_and_two_commits(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info_a, WorktreeInfo), (
            f'prerequisite: create-once acquire must succeed, got {info_a!r}'
        )
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.release(info_a.path)

        # Inject a PERSISTENT fault: every call raises (no recovery possible)
        async def always_fail(*a: object, **k: object) -> None:
            raise RuntimeError('persistent corruption')

        monkeypatch.setattr(git_ops, '_reset_warm_lane', always_fail)

        result = await git_ops.acquire_warm_lane('task-B', sha_b)

        # Genuine fault must still escalate (1859 no-silent-degrade preserved)
        assert result is WarmLaneUnavailable.FAULT, (
            f'Persistent reset fault must return FAULT (not swallowed by R4 retry); '
            f'got {result!r}'
        )
        # Lane must be released back to FREE — no ASSIGNED leak
        lane = git_ops.warm_lane_pool._base / '_lane-0'
        assert git_ops.warm_lane_pool.state(lane) == LaneState.FREE, (
            f'Lane must be FREE after FAULT (no ASSIGNED leak); '
            f'got {git_ops.warm_lane_pool.state(lane)!r}'
        )


# ===========================================================================
# Step-11: RED — GitOps.release_warm_lane
# ===========================================================================


def _write_thin_warm_lane_stub(scripts_dir: Path) -> None:
    """Write a thin-warm-lane.sh stub into scripts_dir (task 2442 step-5).

    Appends the lane_dir positional arg (one line) to
    ``<repo>/.test_thin_warm_lane_call_log`` and, on exit 0 (the default,
    overridable via ``<repo>/.test_thin_warm_lane_exit``), ``rm -rf``s the
    lane's ``target/`` — mirroring the real reify δ script only freeing
    target/ on success (a guard refusal/EX_TEMPFAIL exit leaves target/
    untouched).
    """
    script = scripts_dir / 'thin-warm-lane.sh'
    script.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'ROOT="$(dirname "$DIR")"\n'
        'echo "$1" >> "$ROOT/.test_thin_warm_lane_call_log"\n'
        'if [ -f "$ROOT/.test_thin_warm_lane_exit" ]; then\n'
        '    rc=$(cat "$ROOT/.test_thin_warm_lane_exit")\n'
        'else\n'
        '    rc=0\n'
        'fi\n'
        'if [ "$rc" = "0" ]; then\n'
        '    rm -rf "$1/target"\n'
        'fi\n'
        'exit "$rc"\n'
    )
    script.chmod(0o755)


def _set_thin_warm_lane_exit(repo: Path, code: int) -> None:
    """Set the exit code the thin-warm-lane.sh stub will return next call."""
    (repo / '.test_thin_warm_lane_exit').write_text(str(code))


def _read_thin_warm_lane_call_log(repo: Path) -> list[str]:
    log = repo / '.test_thin_warm_lane_call_log'
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if line.strip()]


@pytest.mark.asyncio
class TestReleaseWarmLane:
    """release_warm_lane: FREE pool, delete branch, retain worktree + target/."""

    async def _acquire_lane_a(
        self, repo: Path, config: GitConfig,
    ) -> tuple[GitOps, WorktreeInfo]:
        """Acquire _lane-0 for task-A; return (git_ops, info)."""
        scripts_dir = repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            '#!/usr/bin/env bash\nmkdir -p "$2/target"\necho seeded > "$2/target/seeded.bin"\n'
        )
        seed_script.chmod(0o755)
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', 'add scripts'], cwd=repo)

        git_ops = GitOps(config, repo, warm_lane_pool_size=1)
        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
        start_ref = start_ref.strip()

        info = await git_ops.acquire_warm_lane('task-A', start_ref)
        assert isinstance(info, WorktreeInfo)
        return git_ops, info

    async def test_release_marks_pool_free(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After release_warm_lane, pool state for _lane-0 is FREE."""
        from orchestrator.warm_lane_pool import LaneState
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.ASSIGNED

        await git_ops.release_warm_lane(info.path, 'task-A')

        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE

    async def test_release_deletes_task_branch(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Branch task/task-A is deleted after release."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)

        await git_ops.release_warm_lane(info.path, 'task-A')

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/task-A'], cwd=wl_git_repo,
        )
        assert rc != 0, 'Branch task/task-A should be deleted after release'

    async def test_release_lane_remains_registered(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """_lane-0 is still a registered git worktree after release."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        lane = info.path

        await git_ops.release_warm_lane(lane, 'task-A')

        assert await git_ops._is_registered_worktree(lane), (
            '_lane-0 must remain registered after release (not removed)'
        )

    async def test_release_retains_target_dir(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """target/ is NOT deleted by release (incidental; next acquire re-seeds).

        D10: release leaves target/ in place incidentally (CoW-cheap, harmless).
        target/ retention is no longer a warmth-contract promise — the next
        acquire_warm_lane always re-seeds from the current base, so the
        released lane's target/ drift is irrelevant.  This test is a regression
        guard: release must not actively delete target/.
        """
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        target_file = info.path / 'target' / 'seeded.bin'
        assert target_file.exists(), 'prerequisite: seed.bin should exist after acquire'

        await git_ops.release_warm_lane(info.path, 'task-A')

        assert (info.path / 'target').exists(), 'target/ must not be deleted by release'
        assert target_file.exists(), 'target/seeded.bin must not be deleted by release'

    async def test_release_makes_lane_reacquirable(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After release, _lane-0 can be acquired again."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        lane = info.path

        await git_ops.release_warm_lane(lane, 'task-A')

        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        info2 = await git_ops.acquire_warm_lane('task-C', start_ref.strip())
        assert isinstance(info2, WorktreeInfo)
        assert info2.path == lane

    async def test_release_idempotent_when_already_free(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Calling release_warm_lane on a FREE lane does not raise."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        lane = info.path

        await git_ops.release_warm_lane(lane, 'task-A')
        # Second call — pool thinks it's FREE, method must not raise
        await git_ops.release_warm_lane(lane, 'task-A')  # must not raise

    async def test_release_thin_invokes_stub_and_removes_target(
        self, wl_git_repo: Path, wl_git_config_thin_on: GitConfig,
    ):
        """warm_lane_release_thin=True: after release, the thin stub was
        invoked with the released lane path and target/ is removed; pool
        state is FREE and the lane remains a registered worktree (thin ran
        AFTER the ASSIGNED→FREE flip — §9.5 η)."""
        from orchestrator.warm_lane_pool import LaneState

        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_thin_on)
        _write_thin_warm_lane_stub(wl_git_repo / 'scripts')
        target_file = info.path / 'target' / 'seeded.bin'
        assert target_file.exists(), 'prerequisite: seed.bin should exist after acquire'

        await git_ops.release_warm_lane(info.path, 'task-A')

        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE
        assert await git_ops._is_registered_worktree(info.path), (
            'lane must remain a registered worktree after release-thin'
        )
        call_log = _read_thin_warm_lane_call_log(wl_git_repo)
        assert call_log == [str(info.path)], (
            f'thin stub must be invoked once with the released lane path; got {call_log!r}'
        )
        assert not (info.path / 'target').exists(), 'target/ must be thinned after release'

    async def test_release_thin_b9_next_acquire_reseeds_warm(
        self, wl_git_repo: Path, wl_git_config_thin_on: GitConfig,
    ):
        """B9: after a knob-True release thins target/, the next acquire
        re-seeds target/ (present again) — net warmth unchanged (D10)."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_thin_on)
        _write_thin_warm_lane_stub(wl_git_repo / 'scripts')

        await git_ops.release_warm_lane(info.path, 'task-A')
        assert not (info.path / 'target').exists(), (
            'prerequisite: target/ must be thinned by release before re-acquire'
        )

        _, start_ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        info2 = await git_ops.acquire_warm_lane('task-C', start_ref.strip())

        assert isinstance(info2, WorktreeInfo)
        assert info2.path == info.path
        assert (info2.path / 'target' / 'seeded.bin').exists(), (
            're-acquire must re-seed target/ warm even though release thinned '
            'it (D10 — net warmth unchanged)'
        )

    async def test_release_thin_knob_off_stub_not_invoked(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Default warm_lane_release_thin=False: byte-identical baseline —
        the thin stub (even if present) is never invoked and target/ is
        retained (matches test_release_retains_target_dir)."""
        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_on)
        _write_thin_warm_lane_stub(wl_git_repo / 'scripts')
        target_file = info.path / 'target' / 'seeded.bin'

        await git_ops.release_warm_lane(info.path, 'task-A')

        assert _read_thin_warm_lane_call_log(wl_git_repo) == [], (
            'thin stub must NOT be invoked when warm_lane_release_thin is False (default)'
        )
        assert target_file.exists(), 'target/ must be retained when the knob is off'

    @pytest.mark.parametrize('stub_rc', [1, 75])
    async def test_release_thin_never_raises_on_guard_refusal(
        self, wl_git_repo: Path, wl_git_config_thin_on: GitConfig, stub_rc: int,
    ):
        """inv.11: a guard refusal (1) or EX_TEMPFAIL (75) from the thin
        script must never raise out of release_warm_lane; pool state is
        still FREE."""
        from orchestrator.warm_lane_pool import LaneState

        git_ops, info = await self._acquire_lane_a(wl_git_repo, wl_git_config_thin_on)
        _write_thin_warm_lane_stub(wl_git_repo / 'scripts')
        _set_thin_warm_lane_exit(wl_git_repo, stub_rc)

        await git_ops.release_warm_lane(info.path, 'task-A')  # must not raise

        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE


# ===========================================================================
# Step-21: RED — acquire_warm_lane REUSE path (live-requeue, same process)
#
# Today acquire_warm_lane calls try_acquire() (size-1 → second acquire returns
# None) → info2 is None → RED.
# After step-22, acquire_for('A') recognises the mapped lane and routes to
# _reuse_warm_lane which preserves .task/plan.json + rebases + retains target/.
# ===========================================================================


async def _make_repo_for_reuse_test(repo: Path) -> tuple[str, str, Path]:
    """Setup a repo for the live-requeue reuse test.

    Creates:
    - .gitignore ignoring target/
    - stub seed + debug-port scripts
    - commit sha_a: adds task_work.txt (WIP target for the task branch)
    - commit sha_main: adds main_advance.txt (different file, no conflict)

    Returns (sha_a, sha_main, seed_marker_path).
    """
    # .gitignore so target/ artifacts stay untracked during WIP commit
    (repo / '.gitignore').write_text('target/\n')
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'add .gitignore'], cwd=repo)

    # Add stub seed + debug-port scripts
    scripts_dir = repo / 'scripts'
    scripts_dir.mkdir(parents=True, exist_ok=True)
    seed_marker = repo / 'seed_calls.txt'
    seed_script = scripts_dir / 'seed-warm-lane.sh'
    seed_script.write_text(
        f'#!/usr/bin/env bash\n'
        f'echo "called:$3" >> {seed_marker}\n'
        f'mkdir -p "$2/target"\n'
        f'echo "seeded" > "$2/target/seeded.bin"\n'
    )
    seed_script.chmod(0o755)
    debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
    debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
    debug_script.chmod(0o755)
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'add scripts'], cwd=repo)

    # sha_a: add task_work.txt — the tracked file WIP will modify
    (repo / 'task_work.txt').write_text('original content\n')
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'commit A'], cwd=repo)
    _, sha_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)

    # sha_main: advance main with a separate file (no conflict with task_work.txt)
    (repo / 'main_advance.txt').write_text('main advanced\n')
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'advance main'], cwd=repo)
    _, sha_main, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)

    return sha_a.strip(), sha_main.strip(), seed_marker


@pytest.mark.asyncio
class TestAcquireWarmLaneReuse:
    """acquire_warm_lane REUSE path: live-requeue of same branch without releasing."""

    async def test_reuse_returns_not_none(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Second acquire_warm_lane('A') without release returns info2 (not None)."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)

        # Simulate agent work: WIP on a tracked file + .task/plan.json + target/
        (info1.path / 'task_work.txt').write_text('WIP changes\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')
        (info1.path / 'target').mkdir(exist_ok=True)
        (info1.path / 'target' / 'cache.bin').write_bytes(b'\xca\xfe' * 64)

        # WITHOUT releasing, requeue the same task onto new main
        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)

        # TODAY: try_acquire() returns None (exhausted) → info2 is None → RED
        assert isinstance(info2, WorktreeInfo)

    async def test_reuse_same_lane_path(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Re-acquired lane is the SAME _lane-0 — no new lane consumed."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        (info1.path / 'task_work.txt').write_text('WIP\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)
        assert info2.path == info1.path

    async def test_reuse_preserves_task_plan_json(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Re-acquired lane still has .task/plan.json with task_id 'task-A'."""
        import json
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        # Write .task/plan.json (gitignored by .task/.gitignore set up by acquire)
        (info1.path / '.task').mkdir(exist_ok=True)
        plan_file = info1.path / '.task' / 'plan.json'
        plan_file.write_text('{"task_id": "task-A", "title": "my task"}')
        (info1.path / 'task_work.txt').write_text('WIP\n')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        assert plan_file.exists(), '.task/plan.json must be preserved on reuse'
        data = json.loads(plan_file.read_text())
        assert data['task_id'] == 'task-A', (
            f'plan.json task_id was overwritten: {data}'
        )

    async def test_reuse_wip_committed_and_rebased(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """WIP commit exists on task/task-A and sha_main is now an ancestor of HEAD."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        # Staged WIP on tracked file
        (info1.path / 'task_work.txt').write_text('WIP changes\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        # A commit with 'save WIP' in message must be reachable from HEAD
        _, log_out, _ = await _run(
            ['git', 'log', '--oneline', '--all', f'{sha_main}..HEAD'],
            cwd=info2.path,
        )
        wip_commits = [
            line for line in log_out.splitlines()
            if 'save WIP before requeue rebase' in line or 'save WIP' in line.lower()
        ]
        assert wip_commits, (
            f'No WIP-save commit found in log:\n{log_out}'
        )

        # sha_main must be an ancestor of HEAD
        rc_ancestor, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor', sha_main, 'HEAD'],
            cwd=info2.path,
        )
        assert rc_ancestor == 0, (
            f'{sha_main} is not an ancestor of HEAD — rebase did not run'
        )

    async def test_reuse_retains_target_cache(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """target/cache.bin is retained (warmth) after reuse."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        cache_file = info1.path / 'target' / 'cache.bin'
        cache_file.parent.mkdir(exist_ok=True)
        cache_file.write_bytes(b'\xca\xfe' * 64)
        (info1.path / 'task_work.txt').write_text('WIP\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        assert cache_file.exists(), 'target/cache.bin must be retained on reuse'

    async def test_reuse_no_reseed(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """seed-warm-lane.sh is NOT re-invoked on the reuse path."""
        sha_a, sha_main, seed_marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        calls_after_first = seed_marker.read_text() if seed_marker.exists() else ''

        (info1.path / 'task_work.txt').write_text('WIP\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        calls_after_second = seed_marker.read_text() if seed_marker.exists() else ''
        assert calls_after_second == calls_after_first, (
            'seed-warm-lane.sh was re-invoked on reuse (should be skipped)'
        )

    async def test_reuse_assignment_still_set(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After reuse, assignment_for('task-A') still points to _lane-0."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        (info1.path / 'task_work.txt').write_text('WIP\n')
        (info1.path / '.task').mkdir(exist_ok=True)
        (info1.path / '.task' / 'plan.json').write_text('{"task_id": "task-A"}')

        info2 = await git_ops.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.assignment_for('task-A') == info1.path


@pytest.mark.asyncio
class TestReclaimWipCommitSubject:
    """The reclaim-on-exhaustion WIP safety commit is attributed to its victim.

    Regression for the hardcoded "(task 1933)" subject (task 3105) — and the
    subject must not match the victim's landing-citation pattern, or the WIP
    commit would read as a landing of the victim task.
    """

    async def test_subject_names_victim_and_is_not_a_landing_citation(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        sha_a, _sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        victim = await git_ops.acquire_warm_lane('3105', sha_a)
        assert isinstance(victim, WorktreeInfo)
        (victim.path / 'task_work.txt').write_text('victim WIP\n')

        async def _all_candidates(candidates):
            return set(candidates)

        git_ops.warm_lane_reclaim_candidate_provider = _all_candidates
        git_ops.warm_lane_dispatched_predicate = lambda b: False

        thief = await git_ops.acquire_warm_lane('4242', sha_a)
        assert isinstance(thief, WorktreeInfo)

        _, subjects_out, _ = await _run(
            ['git', 'log', '--format=%s', 'task/3105', f'^{sha_a}'],
            cwd=wl_git_repo,
        )
        subjects = [s for s in subjects_out.splitlines() if 'warm-lane reclaim' in s]
        assert len(subjects) == 1, f'expected one reclaim WIP commit: {subjects_out}'
        subject = subjects[0]

        assert is_wip_safety_commit(subject)
        assert '3105' in subject
        assert '1933' not in subject
        pattern = task_citation_pattern(
            '3105', branch_prefix='task/', main_branch='main',
        )
        assert pattern is not None
        assert not re.search(pattern, subject), (
            f'reclaim WIP subject must not cite the victim task: {subject!r}'
        )


# ===========================================================================
# Step-23: on-disk backstop — same-task artifacts survive a restart
#
# Acquire 'A' fresh, seed the lane's meta root + tracked WIP.  Construct a
# BRAND-NEW GitOps (simulating a process restart — empty _assignments).
# acquire_warm_lane('A', sha_main) should detect that _lane-0's meta-root
# metadata.json has task_id == 'A' and route to _reuse_warm_lane (preserving
# the meta root's plan.json payload + rebasing).
#
# Contrast (fresh, different task): a new GitOps with the SAME registered
# _lane-0 whose metadata.json has task_id 'A' but we acquire for 'Z' →
# treated FRESH → plan.json is gone and target/ retained.
#
# The routing key is metadata.json (task 3154), NOT plan.json: plan.json is
# kept here only as the PAYLOAD whose survival across the reuse route is
# asserted.
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneOnDiskBackstop:
    """On-disk backstop: metadata.json task_id match restores REUSE across restart."""

    async def test_same_task_plan_preserved_after_restart(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After a restart (new GitOps), same-task acquire preserves .task/plan.json."""
        import json
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)

        # First GitOps: fresh acquire for 'task-A'
        git_ops1 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info1 = await git_ops1.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)

        # Simulate dispatch (metadata.json — the routing key) + an agent
        # writing plan.json (the payload) + tracked WIP.
        meta_root = TaskArtifacts.meta_root_for(info1.path.parent, info1.path.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text(
            '{"task_id": "task-A", "title": "task A work"}'
        )
        plan_file = meta_root / 'plan.json'
        plan_file.write_text('{"task_id": "task-A", "title": "task A work"}')
        (info1.path / 'task_work.txt').write_text('WIP after restart\n')

        # Simulate process restart: fresh GitOps with empty _assignments
        git_ops2 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        assert git_ops2.warm_lane_pool is not None
        # Confirm: in-memory map is empty (simulating restart)
        assert git_ops2.warm_lane_pool.assignment_for('task-A') is None

        # Reacquire same task on fresh GitOps — disk backstop should detect REUSE
        info2 = await git_ops2.acquire_warm_lane('task-A', sha_main)

        # Disk backstop reads metadata.json, detects the task_id match →
        # _reuse_warm_lane, which preserves the meta root's plan.json payload.
        assert isinstance(info2, WorktreeInfo)
        assert info2.path == info1.path  # same _lane-0

        assert plan_file.exists(), 'plan.json must be preserved by disk backstop'
        data = json.loads(plan_file.read_text())
        assert data['task_id'] == 'task-A', (
            f'plan.json was overwritten; got {data}'
        )

    async def test_same_task_wip_committed_after_restart(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """After restart, same-task reacquire commits tracked WIP + rebases."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)

        git_ops1 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info1 = await git_ops1.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        meta_root = TaskArtifacts.meta_root_for(info1.path.parent, info1.path.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text('{"task_id": "task-A"}')
        (meta_root / 'plan.json').write_text('{"task_id": "task-A"}')
        (info1.path / 'task_work.txt').write_text('WIP work\n')

        # Restart
        git_ops2 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info2 = await git_ops2.acquire_warm_lane('task-A', sha_main)
        assert isinstance(info2, WorktreeInfo)

        # sha_main must be ancestor of HEAD (rebased)
        rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor', sha_main, 'HEAD'],
            cwd=info2.path,
        )
        assert rc == 0, f'{sha_main} not ancestor of HEAD — rebase did not run'

    async def test_different_task_gets_fresh_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """A different task on the same registered lane gets a FRESH reset (plan.json cleared)."""
        sha_a, sha_main, _marker = await _make_repo_for_reuse_test(wl_git_repo)

        # Acquire for 'task-A', write plan.json
        git_ops1 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info1 = await git_ops1.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        plan_file = (
            TaskArtifacts.meta_root_for(info1.path.parent, info1.path.name)
            / 'plan.json'
        )
        plan_file.parent.mkdir(parents=True, exist_ok=True)
        plan_file.write_text('{"task_id": "task-A"}')

        # Release so pool marks the lane FREE (different task can acquire it)
        await git_ops1.release_warm_lane(info1.path, 'task-A')

        # Fresh restart: acquire for 'task-Z' (different branch)
        git_ops2 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info2 = await git_ops2.acquire_warm_lane('task-Z', sha_main)
        assert isinstance(info2, WorktreeInfo)
        assert info2.path == info1.path  # same _lane-0 (pool gave it)

        # .task/plan.json should be GONE (fresh reset cleaned it)
        # (task-Z's plan.json != task-A's, so the disk backstop routes FRESH)
        assert not plan_file.exists(), (
            'Fresh acquire for task-Z should have cleared the prior task-A plan.json'
        )

    async def test_different_task_retains_target_warmth(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Fresh acquire for a different task RE-SEEDS target/ (D10 always-re-seed).

        Before D10 this asserted silent retention of target/cache.bin.  D10
        changes the contract: the fresh-reset path for a new task always
        re-seeds, so we verify that seed-warm-lane.sh was invoked on the
        fresh-recycle acquire (seed_calls.txt must gain a new entry after the
        task-Z acquire).
        """
        sha_a, sha_main, seed_marker = await _make_repo_for_reuse_test(wl_git_repo)

        git_ops1 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info1 = await git_ops1.acquire_warm_lane('task-A', sha_a)
        assert isinstance(info1, WorktreeInfo)
        plan_file = (
            TaskArtifacts.meta_root_for(info1.path.parent, info1.path.name)
            / 'plan.json'
        )
        plan_file.parent.mkdir(parents=True, exist_ok=True)
        plan_file.write_text('{"task_id": "task-A"}')
        calls_after_first = (
            seed_marker.read_text() if seed_marker.exists() else ''
        ).splitlines()

        await git_ops1.release_warm_lane(info1.path, 'task-A')

        git_ops2 = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        info2 = await git_ops2.acquire_warm_lane('task-Z', sha_main)
        assert isinstance(info2, WorktreeInfo)

        calls_after_second = (
            seed_marker.read_text() if seed_marker.exists() else ''
        ).splitlines()
        # D10: seed MUST be called on the fresh-recycle path for a new task
        assert len(calls_after_second) > len(calls_after_first), (
            'seed-warm-lane.sh was NOT called on fresh-recycle for new task (D10 violation)'
        )


# ===========================================================================
# Step-19: RED — WarmLanePool.acquire_for + assignment_for
#   Branch->lane assignment map for in-memory live-requeue detection.
#   acquire_for / assignment_for are absent today → AttributeError → RED.
# ===========================================================================


class TestAcquireFor:
    """Pure state-machine tests — no git I/O."""

    def test_acquire_for_fresh_returns_lane_and_false(self, tmp_path: Path):
        """First acquire_for('A') returns (lane, False) — a fresh allocation."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        result = asyncio.run(pool.acquire_for('A'))

        assert result is not None
        lane, reused = result
        assert lane == base / '_lane-0'
        assert reused is False

    def test_acquire_for_fresh_marks_lane_assigned(self, tmp_path: Path):
        """After acquire_for('A'), _lane-0 is ASSIGNED."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        asyncio.run(pool.acquire_for('A'))

        assert pool.state(base / '_lane-0') == LaneState.ASSIGNED

    def test_acquire_for_records_assignment(self, tmp_path: Path):
        """After acquire_for('A'), assignment_for('A') == _lane-0."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        asyncio.run(pool.acquire_for('A'))

        assert pool.assignment_for('A') == base / '_lane-0'

    def test_acquire_for_reuse_returns_same_lane_and_true(self, tmp_path: Path):
        """Second acquire_for('A') (without release) returns (same_lane, True)."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        result1 = asyncio.run(pool.acquire_for('A'))
        assert result1 is not None

        result2 = asyncio.run(pool.acquire_for('A'))
        assert result2 is not None
        lane2, reused2 = result2
        assert lane2 == base / '_lane-0'
        assert reused2 is True

    def test_acquire_for_reuse_consumes_no_new_lane(self, tmp_path: Path):
        """Second acquire_for('A') does NOT consume _lane-1 or _lane-2."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        asyncio.run(pool.acquire_for('A'))
        asyncio.run(pool.acquire_for('A'))  # reuse — must not consume _lane-1

        assert pool.state(base / '_lane-1') == LaneState.FREE
        assert pool.state(base / '_lane-2') == LaneState.FREE

    def test_acquire_for_different_branch_gets_new_lane(self, tmp_path: Path):
        """acquire_for('B') after acquire_for('A') returns _lane-1, not _lane-0."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        asyncio.run(pool.acquire_for('A'))
        result_b = asyncio.run(pool.acquire_for('B'))

        assert result_b is not None
        lane_b, reused_b = result_b
        assert lane_b == base / '_lane-1'
        assert reused_b is False

    def test_assignment_for_unknown_branch_returns_none(self, tmp_path: Path):
        """assignment_for('Z') returns None when 'Z' was never acquired."""
        pool = _make_pool(tmp_path, size=3)
        assert pool.assignment_for('Z') is None

    def test_release_drops_assignment(self, tmp_path: Path):
        """After release(_lane-0), assignment_for('A') is None and lane is FREE."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'

        asyncio.run(pool.acquire_for('A'))
        asyncio.run(pool.release(lane_0))

        assert pool.assignment_for('A') is None
        assert pool.state(lane_0) == LaneState.FREE

    def test_release_allows_fresh_reacquire(self, tmp_path: Path):
        """After release, acquire_for('A') returns fresh (reused=False)."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'

        asyncio.run(pool.acquire_for('A'))
        asyncio.run(pool.release(lane_0))

        result = asyncio.run(pool.acquire_for('A'))
        assert result is not None
        lane, reused = result
        assert reused is False

    def test_exhaustion_returns_none_for_new_branch(self, tmp_path: Path):
        """On a size-1 pool, acquire_for('X') exhausts it; acquire_for('Y') returns None."""
        pool = _make_pool(tmp_path, size=1)

        result_x = asyncio.run(pool.acquire_for('X'))
        assert result_x is not None
        _, reused_x = result_x
        assert reused_x is False

        result_y = asyncio.run(pool.acquire_for('Y'))
        assert result_y is None

    def test_back_compat_try_acquire_unchanged(self, tmp_path: Path):
        """try_acquire() still works as before (does not touch _assignments)."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'

        lane = asyncio.run(pool.try_acquire())
        assert lane == base / '_lane-0'
        assert lane is not None
        assert pool.state(lane) == LaneState.ASSIGNED
        # assignment_for is not touched by try_acquire
        assert pool.assignment_for('anything') is None

    def test_back_compat_release_still_works(self, tmp_path: Path):
        """release() still works for lanes acquired via try_acquire (back-compat)."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'

        asyncio.run(pool.try_acquire())
        asyncio.run(pool.release(lane_0))

        assert pool.state(lane_0) == LaneState.FREE

    def test_note_assignment_records_mapping(self, tmp_path: Path):
        """note_assignment records branch->lane for on-disk backstop use."""
        pool = _make_pool(tmp_path, size=3)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'

        pool.note_assignment('A', lane_0)

        assert pool.assignment_for('A') == lane_0

    def test_concurrent_acquire_for_no_duplicates(self, tmp_path: Path):
        """Concurrent acquire_for calls with distinct branches get distinct lanes."""
        pool = _make_pool(tmp_path, size=5)

        async def run():
            branches = ['br-A', 'br-B', 'br-C', 'br-D', 'br-E']
            tasks = [pool.acquire_for(b) for b in branches]
            results = await asyncio.gather(*tasks)
            return results

        results = asyncio.run(run())
        lanes = [r[0] for r in results if r is not None]
        assert len(lanes) == 5
        assert len(set(lanes)) == 5  # all distinct


# ===========================================================================
# Step-1 RED: WarmLanePool.restore_assignment
# Sets BOTH the assignment map AND lane state to ASSIGNED — the startup
# recovery rebuild that prevents a freed lane from being grabbed by a
# concurrent fresh dispatch before the original task is re-dispatched.
# ===========================================================================


class TestRestoreAssignment:
    def test_restore_sets_lane_assigned(self, tmp_path: Path):
        """After restore_assignment, state(_lane-0) == ASSIGNED."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.restore_assignment('42', lane)

        assert pool.state(lane) == LaneState.ASSIGNED

    def test_restore_records_assignment_map(self, tmp_path: Path):
        """After restore_assignment, assignment_for('42') == _lane-0."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.restore_assignment('42', lane)

        assert pool.assignment_for('42') == lane

    def test_restore_reserved_lane_skipped_by_try_acquire(self, tmp_path: Path):
        """try_acquire() skips the restored (ASSIGNED) lane and returns _lane-1."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'
        lane_1 = base / '_lane-1'

        pool.restore_assignment('42', lane_0)

        # try_acquire should give lane-1 (lane-0 is reserved ASSIGNED)
        acquired = asyncio.run(pool.try_acquire())
        assert acquired == lane_1

    def test_restore_acquire_for_returns_reused(self, tmp_path: Path):
        """acquire_for('42') after restore returns (lane, reused=True)."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.restore_assignment('42', lane)

        result = asyncio.run(pool.acquire_for('42'))
        assert result is not None
        returned_lane, reused = result
        assert returned_lane == lane
        assert reused is True

    def test_restore_idempotent(self, tmp_path: Path):
        """Calling restore_assignment twice is idempotent (no state corruption)."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.restore_assignment('42', lane)
        pool.restore_assignment('42', lane)  # second call must not raise or corrupt

        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('42') == lane

    def test_restore_unknown_lane_is_noop(self, tmp_path: Path):
        """A path outside the pool namespace is silently ignored (never raises)."""
        pool = _make_pool(tmp_path, size=2)
        unknown = tmp_path / 'elsewhere' / '_lane-99'

        # Must not raise
        pool.restore_assignment('42', unknown)

        # No side effects
        assert pool.assignment_for('42') is None

    def test_restore_does_not_affect_other_lanes(self, tmp_path: Path):
        """restore_assignment for _lane-0 leaves _lane-1 FREE."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane_0 = base / '_lane-0'
        lane_1 = base / '_lane-1'

        pool.restore_assignment('42', lane_0)

        assert pool.state(lane_1) == LaneState.FREE


# ===========================================================================
# Task 2257 (W11 delta) step-3 RED: WarmLanePool routes
# restore_assignment/note_assignment through an OPTIONAL injected
# LaneLifecycle so the durable record never drifts from the in-memory cache
# (PRD dec.3, I1). Default None (no set_lane_lifecycle call) keeps every
# pre-existing pure unit test above byte-identical (locked by the first two
# tests here).
# ===========================================================================


class TestLaneLifecycleRouting:
    def test_restore_assignment_without_lifecycle_is_cache_only(self, tmp_path: Path):
        """No lifecycle wired (default None): behavior is unchanged (cache-only)."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.restore_assignment('42', lane)

        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('42') == lane
        # No lifecycle wired => no durable record written anywhere.
        assert not (base / '.lane-state').exists()

    def test_note_assignment_without_lifecycle_is_cache_only(self, tmp_path: Path):
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'
        lane = base / '_lane-0'

        pool.note_assignment('42', lane)

        assert pool.assignment_for('42') == lane
        assert not (base / '.lane-state').exists()

    def test_restore_assignment_with_lifecycle_updates_durable_record(
        self, tmp_path: Path,
    ):
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/42')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='42')
        lifecycle.transition(lane, DurableLaneState.RELEASED)

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        pool.restore_assignment('42', lane)

        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('42') == lane
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '42'

    def test_note_assignment_with_lifecycle_updates_durable_record(
        self, tmp_path: Path,
    ):
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/42')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='42')
        lifecycle.transition(lane, DurableLaneState.RELEASED)

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        pool.note_assignment('42', lane)

        assert pool.assignment_for('42') == lane
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '42'

    def test_restore_assignment_idempotent_when_record_already_assigned(
        self, tmp_path: Path,
    ):
        """restore_assignment on an already-ASSIGNED:'42' record does not raise."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/42')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='42')

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        pool.restore_assignment('42', lane)  # must not raise

        assert pool.state(lane) == LaneState.ASSIGNED
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '42'

    def test_restore_assignment_swallows_conflicting_record_but_still_updates_cache(
        self, tmp_path: Path,
    ):
        """A DIFFERENT task's ASSIGNED record must not crash restore_assignment
        — the cache mutation (the caller's decision to pin) still applies;
        only the conflicting durable record is left as-is (never silently
        stolen, mirrors LaneLifecycle.note_assigned's own conflict contract).
        """
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/99')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='99')

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        pool.restore_assignment('42', lane)  # must not raise despite conflict

        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('42') == lane
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '99'  # untouched — never silently stolen


# ===========================================================================
# Task 2986 (W2b) step-1 RED: single-writer — acquire_for (fresh) writes the
# durable ASSIGNED record through the SAME moment it flips the in-memory state
# (PRD warm-lane-exhaustion-hardening boundary row 1). Today acquire_for only
# mutates the in-memory _lanes/_assignments, so the durable record is left on
# its stale (RELEASED) value — these fail until step-2.
# ===========================================================================


class TestAcquireForWritesThroughDurable:
    def test_fresh_acquire_writes_assigned_record(self, tmp_path: Path):
        """boundary row 1: acquire_for(fresh) brings the durable record to
        ASSIGNED:branch_name at the moment it flips the in-memory state."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        # Seed the record to RELEASED (prior task 7 released the lane).
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/7')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='7')
        lifecycle.transition(lane, DurableLaneState.RELEASED)

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        # Fresh acquire for a NEW task (not in the in-memory map).
        result = asyncio.run(pool.acquire_for('42'))

        assert result is not None
        acquired, reused = result
        assert acquired == lane
        assert reused is False
        # (a) in-memory map + state flipped
        assert pool.assignment_for('42') == lane
        assert pool.state(lane) == LaneState.ASSIGNED
        # (b) durable record mirrored through to ASSIGNED:42
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '42'

    def test_fresh_acquire_without_lifecycle_is_cache_only(self, tmp_path: Path):
        """No lifecycle wired (default None): acquire_for writes NO durable
        record — byte-identical to the pre-record-routing behavior."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'

        result = asyncio.run(pool.acquire_for('42'))

        assert result is not None
        assert pool.assignment_for('42') == base / '_lane-0'
        assert pool.state(base / '_lane-0') == LaneState.ASSIGNED
        assert not (base / '.lane-state').exists()

    def test_reuse_acquire_does_not_rewrite_record(self, tmp_path: Path):
        """The reuse branch (branch already mapped) leaves the ASSIGNED record
        untouched — note_assigned would no-op, and no fresh write is issued."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        first = asyncio.run(pool.acquire_for('42'))
        assert first is not None
        record1 = lifecycle.read(lane)
        assert record1 is not None
        assert record1.state == DurableLaneState.ASSIGNED
        assert record1.task_id == '42'

        # Reuse: same branch, already mapped → (same_lane, True), no re-write.
        second = asyncio.run(pool.acquire_for('42'))
        assert second is not None
        lane2, reused2 = second
        assert lane2 == lane
        assert reused2 is True
        record2 = lifecycle.read(lane)
        assert record2 is not None
        assert record2.state == DurableLaneState.ASSIGNED
        assert record2.task_id == '42'
        assert record2.updated_at == record1.updated_at  # no re-write

    def test_fresh_acquire_recycles_durably_quarantined_lane_no_drift(
        self, tmp_path: Path, caplog,
    ):
        """Regression (live incident esc-__lane_record_drift__-1): a fresh
        acquire onto a slot whose durable record is stuck QUARANTINED must
        recycle it to ASSIGNED via the lifecycle layer — NOT drift.

        Before the fix, note_assigned fell through to the illegal
        QUARANTINED -> ASSIGNED terminal edge, the pool swallowed the
        IllegalLaneTransition, logged 'durable record mirror ... failed', and
        left the record QUARANTINED while the in-memory map said ASSIGNED
        (record <-> cache drift, _drift_count climbing). This is the
        cross-module end-to-end guard: the fix lives in
        LaneLifecycle.note_assigned (recycle branch), so this test verifies the
        pool <-> lifecycle wiring end to end.
        """
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        # A durably-QUARANTINED record still carrying a STALE pin: the lane's
        # bad worktree was relocated to quarantine_base, but its per-slot
        # durable record never moved and is stuck QUARANTINED (the live drift
        # scenario). _lane-0 is the first FREE lane acquire_for hands out.
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/old')
        lifecycle.transition(
            lane, DurableLaneState.ASSIGNED, task_id='old', title='old-demo',
        )
        lifecycle.transition(lane, DurableLaneState.QUARANTINED)

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        with caplog.at_level(logging.WARNING, logger='orchestrator.warm_lane_pool'):
            # Must neither raise nor drift.
            result = asyncio.run(pool.acquire_for('42'))

        assert result is not None
        acquired, reused = result
        assert acquired == lane
        assert reused is False
        # (a) in-memory map + state flipped ASSIGNED
        assert pool.assignment_for('42') == lane
        assert pool.state(lane) == LaneState.ASSIGNED
        # (b) durable record RECYCLED to ASSIGNED:42 — record <-> cache
        # consistent, no drift; the stale 'old' pin is gone.
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == '42'
        # (c) the mirror write SUCCEEDED: NO 'durable record mirror ... failed'
        # WARNING on the pool logger, and the guarded-write drift counter is
        # re-armed at 0.
        pool_drift_warnings = [
            r for r in caplog.records
            if r.name == 'orchestrator.warm_lane_pool'
            and 'durable record mirror' in r.getMessage()
            and 'failed' in r.getMessage()
        ]
        assert pool_drift_warnings == []
        assert pool._drift_count == 0


# ===========================================================================
# Task 2986 (W2b) step-3 RED: single-writer — release writes the durable
# RELEASED record through the moment it flips the in-memory state to FREE
# (PRD warm-lane-exhaustion-hardening boundary row 2). Today release only
# mutates the in-memory _lanes/_assignments — these fail until step-4.
# ===========================================================================


class TestReleaseWritesThroughDurable:
    def test_release_writes_released_record(self, tmp_path: Path):
        """boundary row 2: release brings the durable record ASSIGNED->RELEASED
        with task_id cleared, at the moment it flips in-memory state to FREE."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        # Bring the lane to durable ASSIGNED:42 + in-memory ASSIGNED+mapped.
        asyncio.run(pool.acquire_for('42'))
        assigned_rec = lifecycle.read(lane)
        assert assigned_rec is not None
        assert assigned_rec.state == DurableLaneState.ASSIGNED

        asyncio.run(pool.release(lane))

        # (a) in-memory: FREE + assignment dropped
        assert pool.state(lane) == LaneState.FREE
        assert pool.assignment_for('42') is None
        # (b) durable record mirrored through to RELEASED, task_id cleared
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.RELEASED
        assert record.task_id is None

    def test_release_without_lifecycle_is_cache_only(self, tmp_path: Path):
        """No lifecycle wired (default None): release writes NO durable record."""
        pool = _make_pool(tmp_path, size=2)
        base = tmp_path / 'worktrees'

        asyncio.run(pool.acquire_for('42'))
        asyncio.run(pool.release(base / '_lane-0'))

        assert pool.state(base / '_lane-0') == LaneState.FREE
        assert not (base / '.lane-state').exists()

    def test_release_already_released_record_is_noop(self, tmp_path: Path):
        """Releasing a lane whose record is already RELEASED (or absent) is a
        no-op — never raises, never writes an illegal RELEASED->RELEASED edge."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        # Seed the record to RELEASED directly.
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/7')
        lifecycle.transition(lane, DurableLaneState.ASSIGNED, task_id='7')
        lifecycle.transition(lane, DurableLaneState.RELEASED)
        released_rec = lifecycle.read(lane)
        assert released_rec is not None
        released_at = released_rec.updated_at

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        # Lane is FREE in-memory + RELEASED on disk → release must be a no-op.
        asyncio.run(pool.release(lane))  # must not raise

        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.RELEASED
        assert record.updated_at == released_at  # untouched, no RELEASED->RELEASED

    def test_release_absent_record_is_noop(self, tmp_path: Path):
        """Releasing a known lane with NO durable record is a no-op (no write)."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'

        pool = _make_pool(tmp_path, size=2)
        pool.set_lane_lifecycle(lifecycle)

        asyncio.run(pool.release(lane))  # must not raise

        assert lifecycle.read(lane) is None


# ===========================================================================
# Step-6: RED — GitOps.refresh_warm_base unit + inv.9 promote-provenance
# ===========================================================================


@pytest.mark.asyncio
class TestRefreshWarmBase:
    """GitOps.refresh_warm_base: invoke <_merge-verify>/scripts/refresh-warm-base.sh."""

    async def _setup_merge_verify(
        self,
        repo: Path,
        recorder_file: Path,
    ) -> Path:
        """Create _merge-verify/target/ and install the recorder script."""
        worktree_base = repo / '.worktrees'
        merge_verify = worktree_base / '_merge-verify'
        merge_verify.mkdir(parents=True, exist_ok=True)
        (merge_verify / 'target').mkdir(exist_ok=True)
        _install_refresh_recorder(merge_verify / 'scripts', recorder_file)
        return merge_verify

    async def test_refresh_invokes_script_with_correct_args(
        self,
        wl_git_repo: Path,
        wl_git_config_rolling_base: GitConfig,
        tmp_path: Path,
    ):
        """refresh_warm_base() invokes the script with <advancing> <base> --landed-commit <sha>.

        The --landed-commit <sha> is derived from ``git rev-parse HEAD`` of the
        _merge-verify worktree (task-1846 D10 contract).
        """
        recorder = tmp_path / 'refresh_args.txt'
        merge_verify = await self._setup_merge_verify(wl_git_repo, recorder)
        git_ops = GitOps(wl_git_config_rolling_base, wl_git_repo, warm_lane_pool_size=1)

        result = await git_ops.refresh_warm_base()

        assert result is True, 'refresh_warm_base must return True on success'
        assert recorder.exists(), 'refresh-warm-base.sh was not called (recorder missing)'
        recorded = recorder.read_text().strip()

        # Derive expected landed_commit the same way the impl does
        rc, head_out, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=merge_verify)
        assert rc == 0, f'Could not derive HEAD from _merge-verify: {head_out!r}'
        head = head_out.strip()

        advancing = str(git_ops.persistent_merge_worktree_path / 'target')
        base = str(git_ops.warm_lane_base_target_path)
        expected = f'{advancing} {base} --landed-commit {head}'
        assert recorded == expected, (
            f'Wrong args: got {recorded!r}, expected {expected!r}'
        )

    async def test_refresh_advancing_is_merge_verify_not_lane(
        self,
        wl_git_repo: Path,
        wl_git_config_rolling_base: GitConfig,
        tmp_path: Path,
    ):
        """inv.9 promote-provenance: advancing arg is always _merge-verify/target,
        never a task-lane path (_lane-K).

        refresh_warm_base() hardcodes the advancing dir to
        persistent_merge_worktree_path/<artifact_dir> and exposes no caller-
        supplied advancing parameter, so DF can never source un-landed WIP.
        """
        recorder = tmp_path / 'refresh_args.txt'
        await self._setup_merge_verify(wl_git_repo, recorder)
        git_ops = GitOps(wl_git_config_rolling_base, wl_git_repo, warm_lane_pool_size=1)

        await git_ops.refresh_warm_base()

        assert recorder.exists(), 'refresh-warm-base.sh was not called'
        recorded = recorder.read_text().strip()
        advancing_arg = recorded.split(' ')[0]  # first positional arg

        # inv.9: advancing must include '_merge-verify' in the path
        assert '_merge-verify' in advancing_arg, (
            f'Advancing arg must reference _merge-verify, got: {advancing_arg!r}'
        )
        # inv.9: advancing must NEVER be a pool lane path
        assert '_lane-' not in advancing_arg, (
            f'Advancing arg must NOT be a task-lane path, got: {advancing_arg!r}'
        )


# ===========================================================================
# Step-8: RED — refresh_warm_base guards + fail-soft
# ===========================================================================


@pytest.mark.asyncio
class TestRefreshWarmBaseGuards:
    """refresh_warm_base guards and fail-soft behavior.

    Tests (a) and (b) fail against the step-7 happy-only impl (no guards).
    Tests (c) and (d) verify fail-soft behavior already present in step-7
    (regression guards).
    """

    async def test_no_op_when_pool_is_none(
        self, wl_git_repo: Path, wl_git_config_rolling_base: GitConfig, tmp_path: Path,
    ):
        """(a) refresh_warm_base returns False and does NOT invoke the script when
        warm_lane_pool is None (knob off / size-0).

        Fails against step-7 (no pool-None guard — would invoke the script).
        """
        recorder = tmp_path / 'refresh_args.txt'
        # Set up the _merge-verify dir and recorder script
        merge_verify = wl_git_repo / '.worktrees' / '_merge-verify'
        merge_verify.mkdir(parents=True, exist_ok=True)
        (merge_verify / 'target').mkdir(exist_ok=True)
        _install_refresh_recorder(merge_verify / 'scripts', recorder)

        # warm_lane_pool_size=0 → warm_lane_pool is None
        git_ops = GitOps(wl_git_config_rolling_base, wl_git_repo, warm_lane_pool_size=0)
        assert git_ops.warm_lane_pool is None, 'prerequisite: pool must be None'

        result = await git_ops.refresh_warm_base()

        assert result is False, 'refresh_warm_base must return False when pool is None'
        assert not recorder.exists(), (
            'refresh-warm-base.sh must NOT be invoked when pool is None'
        )

    async def test_no_op_when_advancing_equals_base(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, tmp_path: Path,
    ):
        """(b) refresh_warm_base returns False / script NOT invoked when advancing == base.

        When warm_lane_base_target_dir is unset, warm_lane_base_target_path defaults
        to persistent_merge_worktree_path/target — same as the advancing dir.  Refreshing
        would be a degenerate self-copy, so it is skipped.

        Fails against step-7 (no advancing==base guard — would invoke the script).
        """
        recorder = tmp_path / 'refresh_args.txt'
        merge_verify = wl_git_repo / '.worktrees' / '_merge-verify'
        merge_verify.mkdir(parents=True, exist_ok=True)
        (merge_verify / 'target').mkdir(exist_ok=True)
        _install_refresh_recorder(merge_verify / 'scripts', recorder)

        # wl_git_config_on has NO warm_lane_base_target_dir → advancing == base
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        advancing = git_ops.persistent_merge_worktree_path / 'target'
        base = git_ops.warm_lane_base_target_path
        assert advancing == base, 'prerequisite: advancing and base must be the same path'

        result = await git_ops.refresh_warm_base()

        assert result is False, (
            'refresh_warm_base must return False (no-op) when advancing == base'
        )
        assert not recorder.exists(), (
            'refresh-warm-base.sh must NOT be invoked when advancing == base'
        )

    async def test_absent_script_returns_false(
        self, wl_git_repo: Path, wl_git_config_rolling_base: GitConfig,
    ):
        """(c) Absent script returns False without raising (fail-soft).

        Regression guard: already passes in step-7 (existence guard present).
        """
        merge_verify = wl_git_repo / '.worktrees' / '_merge-verify'
        merge_verify.mkdir(parents=True, exist_ok=True)
        (merge_verify / 'target').mkdir(exist_ok=True)
        # Do NOT install any script

        git_ops = GitOps(wl_git_config_rolling_base, wl_git_repo, warm_lane_pool_size=1)
        result = await git_ops.refresh_warm_base()
        assert result is False, 'Absent script must return False (fail-soft)'

    async def test_failing_script_returns_false(
        self, wl_git_repo: Path, wl_git_config_rolling_base: GitConfig,
    ):
        """(d) Non-zero-exit script returns False without raising (fail-soft).

        Regression guard: already passes in step-7 (rc!=0 → return False).
        """
        merge_verify = wl_git_repo / '.worktrees' / '_merge-verify'
        merge_verify.mkdir(parents=True, exist_ok=True)
        (merge_verify / 'target').mkdir(exist_ok=True)
        _install_refresh_failing(merge_verify / 'scripts')

        git_ops = GitOps(wl_git_config_rolling_base, wl_git_repo, warm_lane_pool_size=1)
        result = await git_ops.refresh_warm_base()
        assert result is False, 'Non-zero script exit must return False (fail-soft)'


# ===========================================================================
# Step-β7: RED — create_worktree routes discriminated WarmLaneUnavailable
# ===========================================================================


@pytest.mark.asyncio
class TestCreateWorktreeWarmLaneRouting:
    """create_worktree with warm_lane_pool enabled routes acquire_warm_lane result.

    (b) Pool exhausted → raises WarmLanePoolExhausted + no cold worktree dir.
    (c) FAULT → raises RuntimeError + no cold dir.
    (d) DISK_PRESSURE → raises WarmLaneDiskPressure.
    (e) Success → returns WorktreeInfo on the pool lane (not a cold-created dir).
    """

    async def _setup_repo_with_seed(
        self,
        repo: Path,
        seed_exit: int = 0,
        port: int = 39411,
    ) -> None:
        """Commit a seed script that exits <seed_exit> + a debug-port script."""
        scripts_dir = repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        if seed_exit == 0:
            seed_body = (
                '#!/usr/bin/env bash\n'
                'mkdir -p "$2/target"\n'
                'echo seeded > "$2/target/seeded.bin"\n'
            )
        else:
            seed_body = (
                f'#!/usr/bin/env bash\n'
                f'echo "seed exit {seed_exit}" >&2\n'
                f'exit {seed_exit}\n'
            )
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(seed_body)
        seed_script.chmod(0o755)
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text(f'#!/usr/bin/env bash\necho {port}\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', f'add seed (exit={seed_exit}) + debug-port scripts'], cwd=repo)

    async def test_create_worktree_exhausted_raises_pool_exhausted(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(b) Pool exhausted → create_worktree raises WarmLanePoolExhausted.

        The cold worktree dir (worktree_base/branch_name) must NOT be created —
        no cold-path fall-through when the pool is enabled.
        """
        from orchestrator.git_ops import WarmLanePoolExhausted

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=0)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # Exhaust the pool with a first create_worktree call
        info_a = await git_ops.create_worktree('task-first')
        assert isinstance(info_a, WorktreeInfo), f'Prerequisite: first create must succeed, got {info_a!r}'

        # Now pool is exhausted; second call must raise WarmLanePoolExhausted
        cold_dir = git_ops.worktree_base / 'task-second'
        with pytest.raises(WarmLanePoolExhausted):
            await git_ops.create_worktree('task-second')

        # Signal (b): no cold worktree dir created
        assert not cold_dir.exists(), (
            f'Cold dir {cold_dir} must NOT be created on pool exhaustion'
        )

    async def test_create_worktree_exhausted_logs_census_warning(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, caplog,
    ):
        """Task 2984 step-07/08: the EXHAUSTED return emits exactly one WARNING
        carrying the pool census (size=1, n_free=0, n_pinned_non_dispatched=...).

        Mirrors test_create_worktree_exhausted_raises_pool_exhausted's forced
        exhaustion recipe, adding a caplog assertion on the new WARNING.
        """
        from orchestrator.git_ops import WarmLanePoolExhausted

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=0)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        # Exhaust the single-lane pool with a first successful create.
        info_a = await git_ops.create_worktree('task-first')
        assert isinstance(info_a, WorktreeInfo), (
            f'Prerequisite: first create must succeed, got {info_a!r}'
        )

        # Capture WARNING logs emitted DURING the exhausted second call only.
        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
            pytest.raises(WarmLanePoolExhausted),
        ):
            await git_ops.create_worktree('task-second')

        # Exactly one WARNING record carries the census (keyed on the
        # contract-fixed n_pinned_non_dispatched token).
        census_warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING
            and 'n_pinned_non_dispatched=' in r.getMessage()
        ]
        assert len(census_warnings) == 1, (
            f'expected exactly one census WARNING at the EXHAUSTED return, got '
            f'{[r.getMessage() for r in census_warnings]}'
        )
        msg = census_warnings[0].getMessage()
        assert 'EXHAUSTED' in msg, msg
        assert 'size=1' in msg, msg
        assert 'n_free=0' in msg, msg
        assert 'n_pinned_non_dispatched=' in msg, msg

    async def test_create_worktree_exhausted_message_carries_census(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Task 2984 step-09/10: the WarmLanePoolExhausted message APPENDS the
        census while preserving the existing prefix (so bare pytest.raises
        sites with no match= stay green)."""
        from orchestrator.git_ops import WarmLanePoolExhausted

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=0)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info_a = await git_ops.create_worktree('task-first')
        assert isinstance(info_a, WorktreeInfo), (
            f'Prerequisite: first create must succeed, got {info_a!r}'
        )

        with pytest.raises(WarmLanePoolExhausted) as excinfo:
            await git_ops.create_worktree('task-second')

        message = str(excinfo.value)
        # Existing prefix preserved.
        assert 'warm-lane pool exhausted for branch' in message, message
        # Census appended, keyed on the contract-fixed token.
        assert 'n_pinned_non_dispatched=' in message, message
        assert 'size=1' in message, message
        assert 'n_free=0' in message, message

    async def test_create_worktree_fault_raises_runtime_error(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(c) FAULT (seed exit 1) → create_worktree raises RuntimeError.

        No degraded WorktreeInfo is returned; no cold worktree dir is created.
        """
        await self._setup_repo_with_seed(wl_git_repo, seed_exit=1)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        cold_dir = git_ops.worktree_base / 'task-fault'
        with pytest.raises(RuntimeError):
            await git_ops.create_worktree('task-fault')

        # Signal (c): no cold worktree dir created
        assert not cold_dir.exists(), (
            f'Cold dir {cold_dir} must NOT be created on FAULT'
        )

    async def test_create_worktree_disk_pressure_raises_warm_lane_disk_pressure(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(d) DISK_PRESSURE (seed exit 75) → create_worktree raises WarmLaneDiskPressure."""
        from orchestrator.git_ops import WarmLaneDiskPressure

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=75)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        with pytest.raises(WarmLaneDiskPressure):
            await git_ops.create_worktree('task-dp')

    # ── task 4211: LANE_LOCK_CONTENDED → WarmLaneLockContention ───────────

    async def test_warm_lane_lock_contention_is_a_warm_lane_requeue(self):
        """It inherits the requeue routing, not the blocked+L1 RuntimeError one.

        A lane-lock refusal means another live consumer holds
        ``<lane_dir>.lock`` — a transient shared-resource condition and no
        fault of this task, so it must requeue via the shared
        :class:`WarmLaneRequeue` handler in workflow.run().
        """
        from orchestrator.git_ops import WarmLaneLockContention, WarmLaneRequeue

        assert issubclass(WarmLaneLockContention, WarmLaneRequeue)

    async def test_create_worktree_lane_lock_contended_raises_lock_contention(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, monkeypatch,
    ):
        """The discriminant LANE_LOCK_CONTENDED routes to its own raise arm.

        Isolates the create_worktree routing from the seed subprocess by
        pinning acquire_warm_lane's return value directly: before task 4211
        this discriminant had no arm and fell through to the generic
        FAULT/DISABLED ``RuntimeError`` (blocked + L1), which is the wrong
        routing for transient contention.
        """
        from orchestrator.git_ops import WarmLaneLockContention

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=0)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        async def _contended(*_args, **_kwargs):
            return WarmLaneUnavailable.LANE_LOCK_CONTENDED

        monkeypatch.setattr(git_ops, 'acquire_warm_lane', _contended)

        with pytest.raises(WarmLaneLockContention) as excinfo:
            await git_ops.create_worktree('task-contended')

        message = str(excinfo.value)
        assert 'lock contention' in message.lower(), message
        assert 'task-contended' in message, message
        # The whole point of task 4211: the operator-facing string must no
        # longer say "disk pressure" for what is a lane-lock refusal.
        assert 'disk pressure' not in message.lower(), message

    async def test_create_worktree_seed_exit_77_raises_lock_contention(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """End-to-end sibling of the seed-exit-75 DISK_PRESSURE test above.

        Drives the REAL seam — seed subprocess rc 77 → _seed_rc_to_unavailable
        → discriminant → create_worktree raise arm — rather than pinning the
        discriminant, so the two halves cannot drift apart.
        """
        from orchestrator.git_ops import WarmLaneDiskPressure, WarmLaneLockContention

        await self._setup_repo_with_seed(wl_git_repo, seed_exit=77)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        with pytest.raises(WarmLaneLockContention) as excinfo:
            await git_ops.create_worktree('task-lock')

        assert not isinstance(excinfo.value, WarmLaneDiskPressure), (
            'rc 77 must NOT be rendered as disk pressure (task 4211)'
        )

    async def test_create_worktree_success_returns_worktree_info_on_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(e) Success → WorktreeInfo whose path is the pool lane (_lane-0)."""
        await self._setup_repo_with_seed(wl_git_repo, seed_exit=0)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        info = await git_ops.create_worktree('task-success')
        assert isinstance(info, WorktreeInfo), f'Expected WorktreeInfo, got {info!r}'
        # Path must be the pool lane, not a cold worktree_base/branch_name dir
        assert '_lane-' in info.path.name, (
            f'Expected pool lane path (_lane-*), got {info.path}'
        )
        cold_dir = git_ops.worktree_base / 'task-success'
        assert not cold_dir.exists(), (
            f'Cold dir {cold_dir} must NOT be created when pool lane was used'
        )


# ===========================================================================
# Task 2984 step-05/06: GitOps._assemble_warm_lane_census() — single assembler
# ===========================================================================


@pytest.mark.asyncio
class TestAssembleWarmLaneCensus:
    """GitOps._assemble_warm_lane_census() — the one INV-5 assembler.

    Reads self.warm_lane_pool + self.warm_lane_dispatched_predicate, counts
    QUARANTINED durable records via self._lane_lifecycle.all_records(), and
    returns pool.census(...).  Both α consumers (the EXHAUSTED-return WARNING
    and the WarmLanePoolExhausted message) call it.
    """

    async def test_predicate_wired_splits_dispatched_and_pinned(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(a) A wired predicate splits assigned lanes into dispatched vs pinned."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.acquire_for('task-disp')
        await git_ops.warm_lane_pool.acquire_for('task-pin')
        git_ops.warm_lane_dispatched_predicate = lambda b: b == 'task-disp'

        census = git_ops._assemble_warm_lane_census()
        assert census.size == 3
        assert census.n_free == 1
        assert census.n_assigned_dispatched == 1
        assert census.n_pinned_non_dispatched == 1
        assert census.n_unknown_dispatch == 0
        assert census.n_quarantined == 0

    async def test_predicate_none_degrades_assigned_to_unknown(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(b) With the predicate left None (default, unwired), every assigned
        lane degrades to n_unknown_dispatch."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        assert git_ops.warm_lane_pool is not None
        # Default construction leaves the predicate unwired.
        assert git_ops.warm_lane_dispatched_predicate is None
        await git_ops.warm_lane_pool.acquire_for('task-a')
        await git_ops.warm_lane_pool.acquire_for('task-b')

        census = git_ops._assemble_warm_lane_census()
        assert census.size == 3
        assert census.n_free == 1
        assert census.n_unknown_dispatch == 2
        assert census.n_assigned_dispatched == 0
        assert census.n_pinned_non_dispatched == 0
        assert census.n_quarantined == 0

    async def test_n_quarantined_counts_only_quarantined_records(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(c) n_quarantined counts exactly the QUARANTINED durable records;
        non-quarantined records are excluded."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        assert git_ops.warm_lane_pool is not None
        lanes = git_ops.warm_lane_pool.lane_paths()
        # One QUARANTINED durable record ((None, QUARANTINED) is a legal edge)...
        git_ops._lane_lifecycle.transition(lanes[0], DurableLaneState.QUARANTINED)
        # ...and one NON-quarantined record that must be excluded from the count.
        git_ops._lane_lifecycle.transition(lanes[1], DurableLaneState.SEED)

        census = git_ops._assemble_warm_lane_census()
        assert census.n_quarantined == 1

    async def test_no_quarantined_records_counts_zero(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(c') With no durable records at all, n_quarantined is 0."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=2)
        census = git_ops._assemble_warm_lane_census()
        assert census.n_quarantined == 0

    async def test_pool_disabled_returns_all_zero_census(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """(d) Defensive branch: with the pool disabled (warm_lane_pool is None),
        the assembler returns an all-zero census rather than raising.  The α call
        sites only reach here with the pool enabled, but the assembler stays
        total so β/ε can reuse it unconditionally."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=0)
        assert git_ops.warm_lane_pool is None

        census = git_ops._assemble_warm_lane_census()
        assert census.size == 0
        assert census.n_free == 0
        assert census.n_assigned_dispatched == 0
        assert census.n_pinned_non_dispatched == 0
        assert census.n_unknown_dispatch == 0
        assert census.n_quarantined == 0

    async def test_durable_scan_oserror_reports_zero_and_warns(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, caplog,
    ):
        """(e) Defensive branch: an OSError from the durable-record scan is
        caught — the census reports n_quarantined=0, logs a WARNING, and is
        still returned.  A disk hiccup must never crash the census and mask the
        EXHAUSTED signal it decorates (loud-over-silent, but never mis-loud)."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=3)
        assert git_ops.warm_lane_pool is not None
        await git_ops.warm_lane_pool.acquire_for('task-a')

        with (
            patch.object(
                git_ops._lane_lifecycle,
                'all_records',
                side_effect=OSError('durable store unreadable'),
            ),
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        ):
            census = git_ops._assemble_warm_lane_census()

        # The census is still returned (never raises) with n_quarantined degraded
        # to 0, while the rest of the pool classification is intact.
        assert census is not None
        assert census.n_quarantined == 0
        assert census.size == 3
        # Exactly one WARNING names the degraded durable-record scan.
        warnings = [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING
            and 'could not scan durable lane' in r.getMessage()
        ]
        assert len(warnings) == 1, (
            f'expected exactly one census OSError WARNING, got {warnings}'
        )


# ===========================================================================
# Step-3: RED — GitOps.release_lane_for_terminal_task (shared primitive)
# ===========================================================================


@pytest.mark.asyncio
class TestReleaseLaneForTerminalTask:
    """GitOps.release_lane_for_terminal_task — idempotent, never-raise shared primitive.

    Tests use in-memory assignment and disk backstop scenarios.
    Git operations inside release_warm_lane are best-effort (fail silently when
    no real worktree exists) so pool state assertions hold regardless.
    """

    async def test_release_resolves_via_in_memory_assignment(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Acquire '3459' → release_lane_for_terminal_task('3459') → True, lane FREE."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        result = await pool.acquire_for('3459')
        assert result is not None
        lane, _ = result

        freed = await git_ops.release_lane_for_terminal_task('3459')

        assert freed is True
        assert pool.state(lane) == LaneState.FREE
        assert pool.assignment_for('3459') is None

    async def test_release_strips_branch_prefix(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """release_lane_for_terminal_task('task/3459') strips branch_prefix, frees lane."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        result = await pool.acquire_for('3459')
        assert result is not None
        lane, _ = result

        freed = await git_ops.release_lane_for_terminal_task('task/3459')

        assert freed is True
        assert pool.state(lane) == LaneState.FREE

    async def test_release_resolves_via_metadata_backstop(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """ASSIGNED lane with empty _assignments → disk backstop finds and frees it.

        Updated in step-18: the disk backstop is now opt-in (allow_disk_backstop=True).
        This test represents the legitimate lost-map restart path — callers that
        genuinely need the disk scan must explicitly opt in.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        # try_acquire marks _lane-0 ASSIGNED but adds NO _assignments entry for '3459'
        lane = await pool.try_acquire()
        assert lane is not None

        # Create the lane dir (the scan only considers dirs that exist under
        # worktree_base) and seed its meta root with the backstop key.
        lane.mkdir(parents=True, exist_ok=True)
        meta_root = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text('{"task_id": "3459"}')

        freed = await git_ops.release_lane_for_terminal_task('3459', allow_disk_backstop=True)

        assert freed is True, 'disk backstop must find _lane-0 and free it'
        assert pool.state(lane) == LaneState.FREE

    async def test_release_returns_false_when_no_lane(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Unknown task id with no assignment and no lane metadata.json → False, no raise."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)

        freed = await git_ops.release_lane_for_terminal_task('99999')

        assert freed is False

    async def test_release_is_idempotent(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """First release → True; second release → False; lane stays FREE (B+A double-fire)."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        result = await pool.acquire_for('3459')
        assert result is not None
        lane, _ = result

        first = await git_ops.release_lane_for_terminal_task('3459')
        assert first is True
        assert pool.state(lane) == LaneState.FREE

        # Second call: no in-memory assignment, no lane metadata.json on disk
        second = await git_ops.release_lane_for_terminal_task('3459')
        assert second is False, '2nd call (neither in-memory nor disk) must return False'
        assert pool.state(lane) == LaneState.FREE, 'lane must remain FREE after double-fire'

    async def test_release_never_raises_on_cleanup_error(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """cleanup_worktree raising → primitive catches exception, returns False."""
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        result = await pool.acquire_for('3459')
        assert result is not None

        async def _raise(*args: object, **kwargs: object) -> None:
            raise RuntimeError('simulated cleanup failure')

        monkeypatch.setattr(git_ops, 'cleanup_worktree', _raise)

        freed = await git_ops.release_lane_for_terminal_task('3459')
        assert freed is False, 'cleanup error must be swallowed and return False'

    # ------------------------------------------------------------------
    # Step-17 (1881): disk-backstop opt-in + theft guard
    # ------------------------------------------------------------------

    async def test_release_default_skips_disk_backstop(
        self,
        wl_git_repo: Path,
        wl_git_config_on: GitConfig,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Default call (no kwarg): disk backstop must NOT be consulted.

        Simulates the common done-exit path where _maybe_cleanup_done_worktree
        already released the lane and dropped the in-memory assignment. A stale
        metadata.json remains on disk, but the default (allow_disk_backstop=False)
        call must be a true no-op — no disk scan, no redundant cleanup_worktree /
        git branch -D retry.

        Pins consequences 1+2 from design_decision #8:
        (1) no spurious 'branch -D ... failed' WARNING on every DONE exit;
        (2) primitive returns False (true no-op, matching B1/B2/A comments).

        RED: current impl unconditionally calls _find_lane_by_plan_task_id
        (TypeError on the kwarg in (b); disk scan in (a)). Fails because:
        (a) returns True instead of False, (b) lane is freed not ASSIGNED,
        (c) disk_scanned and cleanup_called are non-empty.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None

        # try_acquire: marks _lane-0 ASSIGNED but does NOT add a _assignments entry
        lane = await pool.try_acquire()
        assert lane is not None
        assert pool.state(lane) == LaneState.ASSIGNED

        # Stale metadata.json, as if task '3459' had previously used this lane
        # (the meta root survives release_warm_lane). The leftover
        # <lane>/.task/plan.json is inert state: it is no routing key.
        lane.mkdir(parents=True, exist_ok=True)
        meta_root = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text('{"task_id": "3459"}')
        task_dir = lane / '.task'
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "3459"}')

        # Spy on both disk-touching methods — neither must be called
        disk_scanned: list[object] = []
        cleanup_called: list[object] = []

        orig_find = git_ops._find_lane_by_plan_task_id

        def spy_find(task_id: str) -> object:
            disk_scanned.append(task_id)
            return orig_find(task_id)

        monkeypatch.setattr(git_ops, '_find_lane_by_plan_task_id', spy_find)

        orig_cleanup = git_ops.cleanup_worktree

        async def spy_cleanup(*args: Any, **kwargs: Any) -> Any:
            cleanup_called.append(args)
            return await orig_cleanup(*args, **kwargs)

        monkeypatch.setattr(git_ops, 'cleanup_worktree', spy_cleanup)

        freed = await git_ops.release_lane_for_terminal_task('3459')

        assert freed is False, (
            'default call must return False when no in-memory assignment '
            '(disk backstop must NOT be consulted)'
        )
        assert pool.state(lane) == LaneState.ASSIGNED, (
            'lane must remain ASSIGNED — default must not consult disk backstop'
        )
        assert not disk_scanned, (
            '_find_lane_by_plan_task_id must NOT be called (no disk scan on default path)'
        )
        assert not cleanup_called, (
            'cleanup_worktree must NOT be called (no redundant cleanup on default path)'
        )

    async def test_release_allow_disk_backstop_opt_in_uses_disk(
        self,
        wl_git_repo: Path,
        wl_git_config_on: GitConfig,
    ):
        """allow_disk_backstop=True: disk backstop resolves lane and frees it.

        Lost-map / post-restart path: the in-memory assignment was dropped but
        the lane's metadata.json still carries the task id.  Explicit opt-in is
        required.

        RED: release_lane_for_terminal_task has no allow_disk_backstop param
        (TypeError on the call).
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None

        # try_acquire: ASSIGNED, no _assignments entry (in-memory map lost)
        lane = await pool.try_acquire()
        assert lane is not None

        lane.mkdir(parents=True, exist_ok=True)
        meta_root = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text('{"task_id": "3459"}')

        freed = await git_ops.release_lane_for_terminal_task('3459', allow_disk_backstop=True)

        assert freed is True, (
            'allow_disk_backstop=True must resolve via disk backstop and free the lane'
        )
        assert pool.state(lane) == LaneState.FREE

    async def test_release_disk_backstop_refuses_lane_held_by_other_task(
        self,
        wl_git_repo: Path,
        wl_git_config_on: GitConfig,
    ):
        """Theft guard: disk backstop resolves lane but it's held by a DIFFERENT live task.

        Race window: task '3459' completes → its lane freed → a concurrent
        dispatch assigns _lane-0 to '9000' → before the stale metadata.json is
        rewritten, a reconciler fires release_lane_for_terminal_task('3459',
        allow_disk_backstop=True).  The theft guard must detect that _lane-0 is
        now assigned to '9000' (holder != '3459') and refuse the release.

        Pins consequence 3 from design_decision #8: no cross-task lane-theft.

        RED: no theft guard — the current impl frees _lane-0, stealing task
        9000's lane (returns True); test fails at assert freed is False.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None

        # Stale metadata.json for '3459' on _lane-0 (task 3459's old lane) —
        # the scan's lane→task key, so the theft guard is genuinely reached.
        lane_0 = git_ops.worktree_base / '_lane-0'
        lane_0.mkdir(parents=True, exist_ok=True)
        meta_root = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane_0.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text('{"task_id": "3459"}')

        # A DIFFERENT live task acquires _lane-0 (the first FREE lane)
        result = await pool.acquire_for('9000')
        assert result is not None
        lane, _ = result
        assert lane == lane_0, 'acquire_for must have assigned _lane-0 to 9000'
        assert pool.assignment_for('9000') == lane_0

        # Try to release '3459' via disk backstop — theft guard must refuse
        freed = await git_ops.release_lane_for_terminal_task('3459', allow_disk_backstop=True)

        assert freed is False, (
            'theft guard must refuse: disk found _lane-0 for 3459 but it is '
            'now held by the live task 9000'
        )
        assert pool.assignment_for('9000') == lane_0, (
            "task 9000's lane assignment must be preserved"
        )
        assert pool.state(lane_0) == LaneState.ASSIGNED, (
            "task 9000's lane must remain ASSIGNED (not stolen)"
        )


# ===========================================================================
# Task-1914 step-1: RED — reset-in-place reattach (acquire integration)
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneReattach:
    """acquire_warm_lane detects an orphan task/<id> with commits beyond main
    and reattaches to it (reset-in-place + create-once paths) rather than
    resetting/colliding.  Fresh ids still reset/create as before (byte-identical)."""

    async def _make_repo_with_scripts(self, repo: Path) -> str:
        """Commit seed+debug-port scripts to *repo*; return start_ref (HEAD SHA)."""
        scripts_dir = repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        seed_marker = repo / 'seed_calls.txt'
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            f'#!/usr/bin/env bash\n'
            f'echo "called:$3" >> {seed_marker}\n'
            f'mkdir -p "$2/target"\n'
            f'echo "seeded" > "$2/target/seeded.bin"\n'
        )
        seed_script.chmod(0o755)
        debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
        debug_script.write_text('#!/usr/bin/env bash\necho 39411\n')
        debug_script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=repo)
        await _run(['git', 'commit', '-m', 'add warm-lane scripts'], cwd=repo)
        _, ref, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
        return ref.strip()

    async def _create_orphan_branch_with_commits(
        self,
        repo: Path,
        branch: str,
        start_ref: str,
        tmp_wt: Path,
        n: int = 2,
    ) -> tuple[str, int]:
        """Create *branch* at *start_ref* with *n* commits via a temp worktree.

        Removes the worktree after committing, leaving *branch* as an orphan
        (exists in the repo but not checked out anywhere).

        Returns:
            (tip_sha, commit_count_beyond_main)
        """
        await _run(
            ['git', 'worktree', 'add', '-b', branch, str(tmp_wt), start_ref],
            cwd=repo,
        )
        for i in range(n):
            (tmp_wt / f'wip_{i}.txt').write_text(f'work item {i}\n')
            await _run(['git', 'add', '-A'], cwd=tmp_wt)
            await _run(['git', 'commit', '-m', f'wip {i}'], cwd=tmp_wt)
        _, tip_sha, _ = await _run(['git', 'rev-parse', branch], cwd=repo)
        _, count_out, _ = await _run(
            ['git', 'rev-list', '--count', f'main..{branch}'],
            cwd=repo,
        )
        # --force: safe here since we've committed all changes
        await _run(['git', 'worktree', 'remove', '--force', str(tmp_wt)], cwd=repo)
        return tip_sha.strip(), int(count_out.strip())

    async def test_reset_in_place_reattaches_orphan_with_commits(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, tmp_path: Path,
    ):
        """Reset-in-place path REATTACHES to task/A that carries commits beyond main.

        Setup: register+free _lane-0 via acquire('seed')+pool.release; create orphan
        task/A with 2 commits via a temp worktree then remove it.

        RED today: `_reset_warm_lane` runs `checkout -f -B task/A start_ref`,
        resetting commit count→0 and destroying the orphan's work.
        GREEN after step-2 adds the reattach guard before _reset_warm_lane.
        """
        start_ref = await self._make_repo_with_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None

        # Register+free _lane-0 to make it a registered worktree on task/seed.
        # After pool.release, _lane-0 is FREE but still a registered worktree.
        info_seed = await git_ops.acquire_warm_lane('seed', start_ref)
        assert isinstance(info_seed, WorktreeInfo), (
            f'Initial acquire for seed failed: {info_seed!r}'
        )
        await git_ops.warm_lane_pool.release(info_seed.path)

        # Create orphan task/A with 2 commits via a temp worktree, then remove it.
        # task/A exists in the repo but is not checked out anywhere.
        tip_a, count_a = await self._create_orphan_branch_with_commits(
            wl_git_repo, 'task/A', start_ref, tmp_path / 'tmp_wt_A', n=2,
        )
        assert count_a == 2, f'Expected 2 commits for task/A pre-test, got {count_a}'

        # Acquire _lane-0 for 'A' — reattach guard must fire, NOT reset-in-place.
        info_a = await git_ops.acquire_warm_lane('A', start_ref)

        assert isinstance(info_a, WorktreeInfo), (
            f'Expected WorktreeInfo after reattach, got {info_a!r}'
        )

        # task/A commit count MUST be preserved (reattach, not reset to 0).
        # Note: _reuse_warm_lane may add a WIP commit (saving untracked files),
        # so count_after may be > count_a.  The invariant is ">= n, not 0".
        _, count_out, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'],
            cwd=wl_git_repo,
        )
        count_after = int(count_out.strip())
        assert count_after >= count_a, (
            f'task/A commit count must be preserved after reattach: '
            f'expected >={count_a}, got {count_after}'
        )

        # Lane HEAD must equal the current task/A branch tip.
        # (_reuse_warm_lane may add a WIP commit, so the branch tip may differ
        # from the pre-reattach tip_a — use rev-parse task/A for the live tip.)
        _, current_tip, _ = await _run(['git', 'rev-parse', 'task/A'], cwd=wl_git_repo)
        _, lane_head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_a.path)
        assert lane_head.strip() == current_tip.strip(), (
            f'Lane HEAD must equal current task/A tip after reattach: '
            f'expected {current_tip.strip()}, got {lane_head.strip()}'
        )

        # Lane HEAD must NOT be start_ref (that would mean a reset happened).
        assert lane_head.strip() != start_ref, (
            'Lane HEAD must NOT be start_ref — that would mean a reset happened '
            'and task/A commits were destroyed'
        )

        # The original task/A tip must be an ancestor of the current HEAD —
        # the pre-reattach work is preserved in the commit chain.
        anc_rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor', tip_a, lane_head.strip()],
            cwd=wl_git_repo,
        )
        assert anc_rc == 0, (
            f'Original task/A tip ({tip_a[:12]}) must be an ancestor of '
            f'current HEAD: the original commits must be reachable'
        )

    async def test_reset_in_place_fresh_id_resets_to_start_ref(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Reset-in-place path RESETS to start_ref for a fresh id with no orphan branch.

        Regression guard: the reattach guard must NOT fire when task/FRESH has
        no pre-existing branch.  Existing reset-in-place behavior is byte-identical
        (guard scoped to branches that exist AND carry commits beyond main).

        Must stay GREEN both before and after the step-2 impl.
        """
        start_ref = await self._make_repo_with_scripts(wl_git_repo)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None

        # Register+free _lane-0
        info_seed = await git_ops.acquire_warm_lane('seed', start_ref)
        assert isinstance(info_seed, WorktreeInfo), (
            f'Initial acquire for seed failed: {info_seed!r}'
        )
        await git_ops.warm_lane_pool.release(info_seed.path)

        # Assert task/FRESH does not exist yet
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', 'task/FRESH'],
            cwd=wl_git_repo,
        )
        assert rc != 0, 'task/FRESH must not exist before the test'

        # Acquire for fresh id 'FRESH' — guard must NOT fire; reset-in-place as before
        info_fresh = await git_ops.acquire_warm_lane('FRESH', start_ref)

        assert isinstance(info_fresh, WorktreeInfo), (
            f'Expected WorktreeInfo for fresh id, got {info_fresh!r}'
        )

        # HEAD must be at start_ref (reset-in-place creates task/FRESH at start_ref)
        _, lane_head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_fresh.path)
        assert lane_head.strip() == start_ref, (
            f'Lane HEAD must be start_ref after reset-in-place: '
            f'expected {start_ref}, got {lane_head.strip()}'
        )

        # Commit count must be 0 (branch at main tip)
        _, count_out, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/FRESH'],
            cwd=wl_git_repo,
        )
        assert int(count_out.strip()) == 0, (
            'task/FRESH must have 0 commits beyond main after reset-in-place'
        )

        # Branch must exist
        rc_b, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/FRESH'], cwd=wl_git_repo,
        )
        assert rc_b == 0, 'task/FRESH must exist after acquire'

    # ── step-3: create-once reattach ────────────────────────────────────────

    async def test_create_once_reattaches_existing_leftover_with_commits(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, tmp_path: Path,
    ):
        """Create-once path REATTACHES to task/A that carries commits beyond main.

        Setup: FRESH pool (_lane-0 never acquired → unregistered); create orphan
        task/A with 2 commits via a temp worktree then remove it.

        RED today: create-once runs `git worktree add -b task/A lane start_ref`
        which collides ('A branch named task/A already exists') → FAULT.
        GREEN after step-4 adds the reattach guard before the -b worktree add.
        """
        start_ref = await self._make_repo_with_scripts(wl_git_repo)
        # FRESH pool — _lane-0 is unregistered (never acquired)
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None

        # Create orphan task/A with 2 commits, then remove the temp worktree.
        # task/A exists in the repo but is not checked out anywhere.
        tip_a, count_a = await self._create_orphan_branch_with_commits(
            wl_git_repo, 'task/A', start_ref, tmp_path / 'tmp_wt_co_A', n=2,
        )
        assert count_a == 2, f'Expected 2 commits for task/A pre-test, got {count_a}'

        # Acquire for 'A' — reattach guard must fire, NOT collide with -b
        info_a = await git_ops.acquire_warm_lane('A', start_ref)

        assert isinstance(info_a, WorktreeInfo), (
            f'Expected WorktreeInfo after create-once reattach, got {info_a!r}'
        )

        # Lane must be a registered worktree on task/A branch
        _, abbrev_head, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=info_a.path,
        )
        assert abbrev_head.strip() == 'task/A', (
            f'Lane must be on task/A after reattach, got {abbrev_head.strip()!r}'
        )

        # task/A commit count MUST be preserved (>=2, not 0)
        _, count_out, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'],
            cwd=wl_git_repo,
        )
        count_after = int(count_out.strip())
        assert count_after >= count_a, (
            f'task/A commit count must be preserved after create-once reattach: '
            f'expected >={count_a}, got {count_after}'
        )

        # Lane HEAD must NOT be start_ref (that would mean a reset happened)
        _, lane_head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_a.path)
        assert lane_head.strip() != start_ref, (
            'Lane HEAD must NOT be start_ref — that would mean a fresh create '
            'happened and task/A commits were not carried over'
        )

        # Original tip_a must be an ancestor of current HEAD (commits preserved)
        anc_rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor', tip_a, lane_head.strip()],
            cwd=wl_git_repo,
        )
        assert anc_rc == 0, (
            f'Original task/A tip ({tip_a[:12]}) must be an ancestor of '
            f'current HEAD: the original commits must be reachable'
        )

    async def test_create_once_fresh_id_creates_branch(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """Create-once path CREATES task/FRESH at start_ref for a fresh id with no orphan.

        Regression guard: the reattach guard must NOT fire when task/FRESH has
        no pre-existing branch.  Existing create-once behavior (git worktree add
        -b task/FRESH lane start_ref) is byte-identical.

        Must stay GREEN both before and after the step-4 impl.
        """
        start_ref = await self._make_repo_with_scripts(wl_git_repo)
        # FRESH pool — _lane-0 is unregistered
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None

        # Assert task/FRESH does not exist yet
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', 'task/FRESH'],
            cwd=wl_git_repo,
        )
        assert rc != 0, 'task/FRESH must not exist before the test'

        # Acquire for fresh id 'FRESH' — guard must NOT fire; create-once as before
        info_fresh = await git_ops.acquire_warm_lane('FRESH', start_ref)

        assert isinstance(info_fresh, WorktreeInfo), (
            f'Expected WorktreeInfo for fresh id, got {info_fresh!r}'
        )

        # HEAD must be at start_ref (fresh create places task/FRESH at start_ref)
        _, lane_head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=info_fresh.path)
        assert lane_head.strip() == start_ref, (
            f'Lane HEAD must be start_ref after fresh create: '
            f'expected {start_ref}, got {lane_head.strip()}'
        )

        # Commit count must be 0 (branch at main tip)
        _, count_out, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/FRESH'],
            cwd=wl_git_repo,
        )
        assert int(count_out.strip()) == 0, (
            'task/FRESH must have 0 commits beyond main after fresh create'
        )

        # Branch must exist
        rc_b, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/FRESH'], cwd=wl_git_repo,
        )
        assert rc_b == 0, 'task/FRESH must exist after acquire'


# ---------------------------------------------------------------------------
# _reset_warm_lane reseed-trash hardening (R2 + R3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestResetWarmLaneReseedTrashHardening:
    """Tests for _reset_warm_lane R2/R3 hardening (task-1931).

    R2: git clean must exclude ``target.reseed-trash.<pid>`` dirs alongside
        ``target/`` so it never descends into reify's detached-rm staging area.
    R3: git clean rc=1 with only ``failed to remove ... No such file or directory``
        ENOENT warnings is treated as success (benign concurrent-deleter race);
        any other non-zero exit still raises RuntimeError.
    """

    async def test_reset_warm_lane_excludes_reseed_trash(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig,
    ):
        """git clean must NOT remove target.reseed-trash.<pid> directories.

        RED today: ``-e target`` does not match ``target.reseed-trash.99999``, so
        git clean -d descends into the trash dir and removes it, racing the
        detached background ``rm -rf`` (R2 of the 4892-class warm-lane FAULT).

        GREEN after step-2 adds ``-e target.reseed-trash.*`` alongside the
        existing ``-e target`` in the clean command.
        """
        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        _, head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        head = head.strip()

        # reseed-trash staging dir (created by seed-warm-lane.sh / warm-lane-gc.sh
        # as a detached rm -rf target) — must SURVIVE git clean
        trash_dir = wl_git_repo / 'target.reseed-trash.99999'
        trash_dir.mkdir()
        (trash_dir / 'junk.bin').write_bytes(b'\xff' * 64)

        # warm build-cache artifact — must SURVIVE git clean
        (wl_git_repo / 'target').mkdir(exist_ok=True)
        (wl_git_repo / 'target' / 'cache.bin').write_bytes(b'\x00' * 128)

        # genuine untracked stray — must be REMOVED by git clean
        (wl_git_repo / 'stray.txt').write_text('stray\n')

        await git_ops._reset_warm_lane(wl_git_repo, 'task/reseed-test', head)

        assert (wl_git_repo / 'target.reseed-trash.99999' / 'junk.bin').exists(), (
            'target.reseed-trash.99999/junk.bin was removed by git clean '
            '(R2 regression: -e target does not match target.reseed-trash.*)'
        )
        assert (wl_git_repo / 'target' / 'cache.bin').exists(), (
            'target/cache.bin was removed by git clean (warm artifact must survive)'
        )
        assert not (wl_git_repo / 'stray.txt').exists(), (
            'stray.txt survived git clean (genuine stray must be removed)'
        )
    async def test_reset_warm_lane_tolerates_benign_enoent(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with only ENOENT warnings is treated as success (R3 tolerance).

        Scenario: git tried to remove a path that a concurrent detached rm -rf
        already deleted; git 2.43+ emits
          ``warning: failed to remove '<path>': No such file or directory``
        and exits non-zero.  _reset_warm_lane must treat this as success.

        RED today: any non-zero git clean rc raises RuntimeError.
        GREEN after step-4 adds _git_clean_failure_is_benign + benign-return branch.
        """
        benign_stderr = (
            "warning: failed to remove 'target.reseed-trash.12345/build/foo.o': "
            "No such file or directory\n"
            "warning: failed to remove 'target.reseed-trash.12345': "
            "No such file or directory"
        )

        async def fake_run(cmd, cwd=None):
            if 'clean' in cmd:
                return (1, '', benign_stderr)
            return (0, '', '')

        monkeypatch.setattr('orchestrator.git_ops._run', fake_run)

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        # Must NOT raise
        await git_ops._reset_warm_lane(wl_git_repo, 'task/x', 'deadbeef')

    async def test_reset_warm_lane_raises_on_genuine_clean_failure(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with Permission-denied error still raises RuntimeError (guard).

        Ensures benign-ENOENT tolerance does not swallow genuine clean failures.
        """
        async def fake_run(cmd, cwd=None):
            if 'clean' in cmd:
                return (1, '', "warning: failed to remove 'x': Permission denied")
            return (0, '', '')

        monkeypatch.setattr('orchestrator.git_ops._run', fake_run)

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        with pytest.raises(RuntimeError):
            await git_ops._reset_warm_lane(wl_git_repo, 'task/x', 'deadbeef')

    async def test_reset_warm_lane_raises_on_empty_clean_stderr(
        self, wl_git_repo: Path, wl_git_config_on: GitConfig, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with empty stderr still raises RuntimeError (unknown failure).

        Empty stderr means we have no diagnostic context; never silently ignore it.
        """
        async def fake_run(cmd, cwd=None):
            if 'clean' in cmd:
                return (1, '', '')
            return (0, '', '')

        monkeypatch.setattr('orchestrator.git_ops._run', fake_run)

        git_ops = GitOps(wl_git_config_on, wl_git_repo, warm_lane_pool_size=1)
        with pytest.raises(RuntimeError):
            await git_ops._reset_warm_lane(wl_git_repo, 'task/x', 'deadbeef')


# ---------------------------------------------------------------------------
# Shared helpers for 1934 hardening tests
# ---------------------------------------------------------------------------


async def _make_commit(repo: Path, filename: str, content: str = 'x\n') -> str:
    """Add a file, commit it to repo, and return the new HEAD SHA."""
    (repo / filename).write_text(content)
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', f'Add {filename}'], cwd=repo)
    _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    return sha.strip()


async def _add_noop_seed_to_repo(repo: Path) -> None:
    """Commit a no-op scripts/seed-warm-lane.sh into the repo at HEAD.

    The script simply exits 0, so _seed_warm_lane succeeds without touching
    the filesystem.  Must be committed before the spec-lane worktree is created
    so the script is present in the lane's checkout.
    """
    scripts_dir = repo / 'scripts'
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script = scripts_dir / 'seed-warm-lane.sh'
    script.write_text('#!/usr/bin/env bash\nexit 0\n')
    script.chmod(0o755)
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'add no-op seed-warm-lane.sh (task-1934 test helper)'], cwd=repo)


def _make_passthrough_run(clean_result: tuple) -> object:
    """Return a passthrough ``_run`` wrapper that fakes only git-clean calls.

    Non-clean commands are delegated to the original ``orchestrator.git_ops._run``
    captured at factory-call time (before any monkeypatch is applied).  The fake
    clean returns ``clean_result`` — a 3-tuple ``(rc, stdout, stderr)``.

    Call this **before** applying the monkeypatch so the original is captured::

        passthrough = _make_passthrough_run((1, '', some_stderr))
        monkeypatch.setattr('orchestrator.git_ops._run', passthrough)
    """
    import orchestrator.git_ops as _go_module
    orig = _go_module._run

    async def passthrough(cmd, cwd=None):
        if 'clean' in cmd:
            return clean_result
        return await orig(cmd, cwd=cwd)

    return passthrough


# ---------------------------------------------------------------------------
# reset_persistent_merge_worktree reseed-trash hardening (R2 + R3) – task 1934
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestResetPersistentMergeWorktreeReseedTrashHardening:
    """Tests for reset_persistent_merge_worktree R2/R3 hardening (task-1934).

    R2: git clean must exclude ``target.reseed-trash.<pid>`` dirs alongside
        ``target/`` so it never descends into reify's detached-rm staging area.
    R3: git clean rc=1 with only ``failed to remove ... No such file or directory``
        ENOENT warnings is treated as success (benign concurrent-deleter race);
        any other non-zero exit still raises RuntimeError.

    Mirror of 1931's TestResetWarmLaneReseedTrashHardening; uses the create-once
    → reset-in-place two-call flow to reach the clean loop (it only runs on the
    second call when the worktree is already registered).  The passthrough
    monkeypatch delegates all _run calls to the original except git-clean, so
    real reset/registration still works while the clean result is injected.
    """

    async def test_reset_persistent_excludes_reseed_trash(self, wl_git_repo: Path):
        """git clean must NOT remove target.reseed-trash.<pid> directories.

        RED today: ``-e target`` does not match ``target.reseed-trash.99999``, so
        git clean -xfd descends into the trash dir and removes it (R2 regression).

        GREEN after step-2 adds ``-e target.reseed-trash.*`` alongside each
        existing ``-e target`` in the clean command.
        """
        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            persistent_merge_worktree=True,
        )
        git_ops = GitOps(cfg, wl_git_repo)

        # Two commits: A (initial HEAD) and B (one extra file added)
        _, commit_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        commit_a = commit_a.strip()
        commit_b = await _make_commit(wl_git_repo, '_1934_sentinel_b.py')

        # Create-once at A
        warm_path = await git_ops.reset_persistent_merge_worktree(commit_a)
        assert warm_path.exists()

        # Simulate warm build + reseed-trash staging dir (reify's detached bg rm target)
        (warm_path / 'target').mkdir(exist_ok=True)
        (warm_path / 'target' / 'cache.bin').write_bytes(b'\x00' * 128)
        (warm_path / 'stray.txt').write_text('stray\n')
        trash_dir = warm_path / 'target.reseed-trash.99999'
        trash_dir.mkdir()
        (trash_dir / 'junk.bin').write_bytes(b'\xff' * 64)

        # Reset-in-place at B — REAL git clean runs
        warm_path_b = await git_ops.reset_persistent_merge_worktree(commit_b)
        assert warm_path_b == warm_path

        assert (warm_path / 'target.reseed-trash.99999' / 'junk.bin').exists(), (
            'target.reseed-trash.99999/junk.bin was removed by git clean '
            '(R2 regression: -e target does not match target.reseed-trash.*)'
        )
        assert (warm_path / 'target' / 'cache.bin').exists(), (
            'target/cache.bin was removed (warm artifact must survive)'
        )
        assert not (warm_path / 'stray.txt').exists(), (
            'stray.txt survived git clean (genuine stray must be removed)'
        )

    async def test_reset_persistent_tolerates_benign_enoent(
        self, wl_git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with only ENOENT warnings is treated as success (R3 tolerance).

        RED today: any non-zero git clean rc raises RuntimeError.
        GREEN after step-2 adds _git_clean_failure_is_benign + benign-return branch.
        """
        benign_stderr = (
            "warning: failed to remove 'target.reseed-trash.12345/build/foo.o': "
            "No such file or directory\n"
            "warning: failed to remove 'target.reseed-trash.12345': "
            "No such file or directory"
        )

        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            persistent_merge_worktree=True,
        )
        git_ops = GitOps(cfg, wl_git_repo)

        _, commit_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        commit_a = commit_a.strip()
        commit_b = await _make_commit(wl_git_repo, '_1934_sentinel_b2.py')

        # Create-once at A (real git — no monkeypatch yet)
        warm_path = await git_ops.reset_persistent_merge_worktree(commit_a)

        # Now apply PASSTHROUGH: only fake git clean, delegate everything else
        passthrough_run = _make_passthrough_run((1, '', benign_stderr))
        monkeypatch.setattr('orchestrator.git_ops._run', passthrough_run)

        # Must NOT raise; must return warm_path
        result = await git_ops.reset_persistent_merge_worktree(commit_b)
        assert result == warm_path

    async def test_reset_persistent_raises_on_genuine_clean_failure(
        self, wl_git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with Permission-denied still raises RuntimeError (guard).

        Ensures benign-ENOENT tolerance does not swallow genuine clean failures.
        Green on base (unchanged behaviour); green after step-2 impl.
        """
        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            persistent_merge_worktree=True,
        )
        git_ops = GitOps(cfg, wl_git_repo)

        _, commit_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        commit_a = commit_a.strip()
        commit_b = await _make_commit(wl_git_repo, '_1934_sentinel_b3.py')

        # Create-once at A (real git)
        await git_ops.reset_persistent_merge_worktree(commit_a)

        # Apply passthrough monkeypatch for reset-in-place call
        passthrough_run = _make_passthrough_run((1, '', "warning: failed to remove 'x': Permission denied"))
        monkeypatch.setattr('orchestrator.git_ops._run', passthrough_run)

        with pytest.raises(RuntimeError):
            await git_ops.reset_persistent_merge_worktree(commit_b)

    async def test_reset_persistent_raises_on_empty_clean_stderr(
        self, wl_git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with empty stderr still raises RuntimeError (guard).

        Empty stderr means unknown failure — never silently ignore it.
        Green on base (unchanged behaviour); green after step-2 impl.
        """
        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            persistent_merge_worktree=True,
        )
        git_ops = GitOps(cfg, wl_git_repo)

        _, commit_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        commit_a = commit_a.strip()
        commit_b = await _make_commit(wl_git_repo, '_1934_sentinel_b4.py')

        # Create-once at A (real git)
        await git_ops.reset_persistent_merge_worktree(commit_a)

        # Apply passthrough monkeypatch for reset-in-place call
        passthrough_run = _make_passthrough_run((1, '', ''))
        monkeypatch.setattr('orchestrator.git_ops._run', passthrough_run)

        with pytest.raises(RuntimeError):
            await git_ops.reset_persistent_merge_worktree(commit_b)


# ---------------------------------------------------------------------------
# acquire_spec_lane reseed-trash hardening (R2 + R3) – task 1934
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAcquireSpecLaneReseedTrashHardening:
    """Tests for acquire_spec_lane R2/R3 hardening (task-1934).

    Mirrors TestResetPersistentMergeWorktreeReseedTrashHardening above.
    acquire_spec_lane soft-degrades to a cold throwaway worktree on clean failure
    instead of raising RuntimeError; the benign branch short-circuits to success
    (warm lane retained) rather than the cold-fallback (warm=False).

    Flow to reach the reset-in-place clean loop:
      1. acquire_spec_lane(merge_commit) — create-once path (lane not registered)
      2. release_spec_lane(lane, warm=True) — put lane back to FREE
      3. [optionally place reseed-trash dir in lane]
      4. acquire_spec_lane(merge_commit) — reset-in-place path (lane IS registered)
         → git reset --hard + git clean -xfd [-e ...] runs here

    A no-op scripts/seed-warm-lane.sh must be committed to wl_git_repo before
    the first acquire so _seed_warm_lane(lane, '--fresh-checkout') returns 0.
    """

    async def test_acquire_spec_lane_excludes_reseed_trash(self, wl_git_repo: Path):
        """git clean must NOT remove target.reseed-trash.<pid> dirs.

        RED today: ``-e target`` does not match ``target.reseed-trash.99999``, so
        git clean -xfd descends into the trash dir and removes it (R2 regression).

        GREEN after step-4 adds ``-e target.reseed-trash.*`` alongside each
        existing ``-e target`` in the clean command.
        """
        await _add_noop_seed_to_repo(wl_git_repo)

        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            merge_spec_warm_lane_pool=True,
        )
        git_ops = GitOps(cfg, wl_git_repo, merge_spec_warm_lane_pool_size=1)

        _, merge_commit, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        merge_commit = merge_commit.strip()

        # Create-once: acquire, then release back to FREE
        lane, warm = await git_ops.acquire_spec_lane(merge_commit)
        assert warm is True
        await git_ops.release_spec_lane(lane, warm=True)

        # Place reseed-trash staging dir + genuine stray in the lane
        trash_dir = lane / 'target.reseed-trash.99999'
        trash_dir.mkdir()
        (trash_dir / 'junk.bin').write_bytes(b'\xff' * 64)
        (lane / 'stray.txt').write_text('stray\n')

        # Re-acquire — reset-in-place path runs REAL git clean
        lane2, warm2 = await git_ops.acquire_spec_lane(merge_commit)

        assert warm2 is True
        assert lane2 == lane  # same pool-lane (pool size 1)
        assert (lane / 'target.reseed-trash.99999' / 'junk.bin').exists(), (
            'target.reseed-trash.99999/junk.bin was removed by git clean '
            '(R2 regression: -e target does not match target.reseed-trash.*)'
        )
        assert not (lane / 'stray.txt').exists(), (
            'stray.txt survived git clean (genuine stray must be removed)'
        )

    async def test_acquire_spec_lane_tolerates_benign_enoent(
        self, wl_git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with ENOENT warnings returns warm lane, not cold fallback.

        RED today: clean rc!=0 → release lane + cold fallback → (throwaway, False).
        GREEN after step-4 adds _git_clean_failure_is_benign + benign-short-circuit
        so the lane is retained and returned as (lane, True).
        """
        benign_stderr = (
            "warning: failed to remove 'target.reseed-trash.12345/build/foo.o': "
            "No such file or directory\n"
            "warning: failed to remove 'target.reseed-trash.12345': "
            "No such file or directory"
        )

        await _add_noop_seed_to_repo(wl_git_repo)

        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            merge_spec_warm_lane_pool=True,
        )
        git_ops = GitOps(cfg, wl_git_repo, merge_spec_warm_lane_pool_size=1)

        _, merge_commit, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        merge_commit = merge_commit.strip()

        # Create-once (real git — no monkeypatch yet)
        lane, warm = await git_ops.acquire_spec_lane(merge_commit)
        assert warm is True
        await git_ops.release_spec_lane(lane, warm=True)

        # Apply PASSTHROUGH monkeypatch: only fake git clean, delegate everything else
        passthrough_run = _make_passthrough_run((1, '', benign_stderr))

        # Spy on _seed_warm_lane to confirm the benign path reaches it —
        # a regression that short-circuits before re-seeding would fail here.
        seed_calls: list = []
        orig_seed = git_ops._seed_warm_lane

        async def spy_seed(lane_path, *args, **kwargs):
            seed_calls.append(lane_path)
            return await orig_seed(lane_path, *args, **kwargs)

        monkeypatch.setattr('orchestrator.git_ops._run', passthrough_run)
        monkeypatch.setattr(git_ops, '_seed_warm_lane', spy_seed)

        # Re-acquire → must return (lane, True) NOT cold fallback (throwaway, False)
        result_lane, result_warm = await git_ops.acquire_spec_lane(merge_commit)
        assert result_warm is True, (
            f'Expected warm=True (benign ENOENT treated as success), got {result_warm}'
        )
        assert result_lane == lane, (
            f'Expected warm lane {lane}, got cold-fallback {result_lane}'
        )
        assert seed_calls == [lane], (
            'benign ENOENT path must still call _seed_warm_lane '
            '(must not short-circuit before re-seeding)'
        )

    async def test_acquire_spec_lane_cold_fallback_on_genuine_clean_failure(
        self, wl_git_repo: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """git clean rc=1 with Permission-denied → cold fallback still taken (guard).

        Ensures the benign branch does not swallow genuine clean failures.
        Green on base (unchanged behaviour); green after step-4 impl.
        """
        await _add_noop_seed_to_repo(wl_git_repo)

        cfg = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            merge_spec_warm_lane_pool=True,
        )
        git_ops = GitOps(cfg, wl_git_repo, merge_spec_warm_lane_pool_size=1)

        _, merge_commit, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wl_git_repo)
        merge_commit = merge_commit.strip()

        # Create-once (real git)
        lane, warm = await git_ops.acquire_spec_lane(merge_commit)
        assert warm is True
        await git_ops.release_spec_lane(lane, warm=True)

        # Apply PASSTHROUGH monkeypatch with genuine Permission-denied failure
        passthrough_run = _make_passthrough_run((1, '', "warning: failed to remove 'x': Permission denied"))
        monkeypatch.setattr('orchestrator.git_ops._run', passthrough_run)

        # Must take cold fallback: warm=False
        _, result_warm = await git_ops.acquire_spec_lane(merge_commit)
        assert result_warm is False, (
            f'Expected cold fallback (warm=False) on genuine clean failure, got {result_warm}'
        )
# ===========================================================================
# Step-1 (1933): RED — WarmLanePool.reclaim_victim
# ===========================================================================


@pytest.mark.asyncio
class TestReclaimVictim:
    """Pure state-machine tests for WarmLanePool.reclaim_victim (task 1933, step-1).

    reclaim_victim(branch_name, candidates, is_dispatched) picks the OLDEST
    eligible victim (victim != branch_name, victim in candidates,
    not is_dispatched(victim), state==ASSIGNED), atomically re-keys
    _assignments from victim → branch_name, and returns (victim, lane).

    All tests RED today: reclaim_victim does not exist (AttributeError).
    """

    async def test_reclaim_returns_victim_lane(self, tmp_path: Path):
        """(a) Basic reclaim: returns (victim, lane) and re-keys _assignments."""
        pool = _make_pool(tmp_path, size=2)

        # Assign both lanes so pool is exhausted
        acq_v = await pool.acquire_for('V')
        assert acq_v is not None
        lane_v, _ = acq_v

        # Acquire second lane for an unrelated branch
        acq_other = await pool.acquire_for('X')
        assert acq_other is not None

        # reclaim_victim: steal V's lane for Z
        result = await pool.reclaim_victim('Z', {'V'}, lambda b: False)

        assert result is not None, 'reclaim_victim must return (victim, lane) when eligible'
        victim, lane = result
        assert victim == 'V', f'victim must be V, got {victim!r}'
        assert lane == lane_v, f'reclaimed lane must be V\'s lane ({lane_v}), got {lane}'

        # Lane must still be ASSIGNED (just re-keyed, not freed)
        assert pool.state(lane) == LaneState.ASSIGNED, (
            'reclaimed lane must stay ASSIGNED (re-keyed, not freed)'
        )

        # Assignment map: V dropped, Z → lane
        assert pool.assignment_for('V') is None, (
            '_assignments must drop V after reclaim'
        )
        assert pool.assignment_for('Z') == lane, (
            '_assignments must map Z to the reclaimed lane'
        )

    async def test_reclaim_never_steals_dispatched(self, tmp_path: Path):
        """(b) Dispatched victim is never stolen."""
        pool = _make_pool(tmp_path, size=1)

        acq = await pool.acquire_for('V')
        assert acq is not None
        lane_v, _ = acq

        # is_dispatched returns True for V → must not steal
        result = await pool.reclaim_victim('Z', {'V'}, lambda b: b == 'V')

        assert result is None, 'reclaim_victim must return None for a dispatched victim'
        # V's assignment must be untouched
        assert pool.assignment_for('V') == lane_v, (
            'dispatched victim\'s assignment must be untouched'
        )

    async def test_reclaim_none_when_not_in_candidates(self, tmp_path: Path):
        """(c) Victim not in candidates is skipped; returns None."""
        pool = _make_pool(tmp_path, size=1)

        acq = await pool.acquire_for('V')
        assert acq is not None

        # Empty candidates → nothing to steal
        result = await pool.reclaim_victim('Z', set(), lambda b: False)
        assert result is None, 'reclaim_victim must return None when candidates is empty'

        # V excluded from candidates
        result2 = await pool.reclaim_victim('Z', {'other'}, lambda b: False)
        assert result2 is None, 'reclaim_victim must return None when victim not in candidates'

    async def test_reclaim_oldest_first(self, tmp_path: Path):
        """(d) Oldest (insertion-order-first) eligible victim is preferred."""
        pool = _make_pool(tmp_path, size=3)

        # Acquire in order: A first, then B (both eligible)
        acq_a = await pool.acquire_for('A')
        assert acq_a is not None
        lane_a, _ = acq_a

        acq_b = await pool.acquire_for('B')
        assert acq_b is not None

        # Exhaust the pool
        acq_c = await pool.acquire_for('C')
        assert acq_c is not None

        # Both A and B in candidates, neither dispatched → pick oldest (A)
        result = await pool.reclaim_victim('Z', {'A', 'B'}, lambda b: False)

        assert result is not None
        victim, lane = result
        assert victim == 'A', f'oldest victim (A) must be preferred, got {victim!r}'
        assert lane == lane_a

    async def test_reclaim_none_no_assigned_lanes(self, tmp_path: Path):
        """(e) Returns None when pool has no ASSIGNED lanes / empty assignments."""
        pool = _make_pool(tmp_path, size=3)

        # No lanes acquired → _assignments is empty
        result = await pool.reclaim_victim('Z', {'V'}, lambda b: False)
        assert result is None, 'reclaim_victim must return None with empty assignments'

    async def test_reclaim_skips_self(self, tmp_path: Path):
        """(f) Never steals from branch_name itself (victim == branch_name skipped)."""
        pool = _make_pool(tmp_path, size=2)

        # Assign Z (the target branch itself) and another lane for X
        acq_z = await pool.acquire_for('Z')
        assert acq_z is not None
        lane_z, _ = acq_z

        acq_x = await pool.acquire_for('X')
        assert acq_x is not None

        # candidates includes Z itself (branch_name) — must be skipped
        # X is NOT in candidates, so nothing to steal
        result = await pool.reclaim_victim('Z', {'Z'}, lambda b: False)
        assert result is None, 'reclaim_victim must not steal from branch_name itself'
        # Z's assignment untouched
        assert pool.assignment_for('Z') == lane_z

    async def test_reclaim_skips_self_but_finds_other(self, tmp_path: Path):
        """(f) Skips self but returns another eligible victim."""
        pool = _make_pool(tmp_path, size=2)

        acq_a = await pool.acquire_for('A')
        assert acq_a is not None
        lane_a, _ = acq_a

        acq_b = await pool.acquire_for('B')
        assert acq_b is not None

        # branch_name='B', candidates={'A', 'B'}; 'B' itself skipped → picks 'A'
        result = await pool.reclaim_victim('B', {'A', 'B'}, lambda b: False)
        assert result is not None
        victim, lane = result
        assert victim == 'A', f'self skipped, must pick A, got {victim!r}'
        assert lane == lane_a


# ===========================================================================
# Task 2986 (W2b) step-5 RED: single-writer — reclaim_victim (steal) re-keys
# the durable record victim -> thief at the moment it re-keys the in-memory
# map (PRD warm-lane-exhaustion-hardening boundary row 3). Because
# LaneLifecycle.note_assigned never STEALS (a different-task ASSIGNED->ASSIGNED
# raises), the durable re-key is release-then-assign: victim ASSIGNED->RELEASED,
# then thief RELEASED->ASSIGNED. Fails today (reclaim_victim is cache-only).
# ===========================================================================


@pytest.mark.asyncio
class TestReclaimVictimWritesThroughDurable:
    async def test_steal_rekeys_durable_record_to_thief(self, tmp_path: Path):
        """boundary row 3: after the steal the durable record is ASSIGNED:thief
        (victim released, thief assigned) on the SAME lane."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)

        pool = _make_pool(tmp_path, size=1)
        pool.set_lane_lifecycle(lifecycle)

        # Assign the victim (durable ASSIGNED:victim via write-through acquire).
        acq_v = await pool.acquire_for('victim')
        assert acq_v is not None
        lane_v, _ = acq_v
        rec_v = lifecycle.read(lane_v)
        assert rec_v is not None
        assert rec_v.state == DurableLaneState.ASSIGNED
        assert rec_v.task_id == 'victim'

        # Steal victim's lane for thief (victim non-dispatched).
        result = await pool.reclaim_victim('thief', {'victim'}, lambda b: False)

        assert result is not None
        victim, lane = result
        assert victim == 'victim'
        assert lane == lane_v
        # (a) in-memory map re-keyed victim -> thief; lane stays ASSIGNED
        assert pool.assignment_for('victim') is None
        assert pool.assignment_for('thief') == lane_v
        assert pool.state(lane_v) == LaneState.ASSIGNED
        # (b) durable record: ASSIGNED with task_id == thief
        record = lifecycle.read(lane_v)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == 'thief'

    async def test_steal_of_recycled_lane_does_not_retrigger_quarantine_recycle(
        self, tmp_path: Path, caplog,
    ):
        """Amendment (reviewer robustness, task 3029): the QUARANTINED ->
        RELEASED -> ASSIGNED recycle in note_assigned is reachable from any
        caller, but only the genuine fresh-acquire path ever PRESENTS a
        QUARANTINED record. reclaim_victim can steal only an in-memory-ASSIGNED
        lane, whose durable record was ALREADY recycled off QUARANTINED by the
        acquire that assigned it (and reclaim_victim additionally releases it to
        RELEASED first), so the thief re-key is a clean ASSIGNED -> RELEASED ->
        ASSIGNED that never re-enters the recycle branch — no second loud
        warning, no drift. Confirms reclaim_victim cannot flip a genuinely-bad
        (never-re-prepared) QUARANTINED worktree's record to ASSIGNED.
        """
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        lifecycle = LaneLifecycle(worktree_base=base)
        lane = base / '_lane-0'
        # Drive _lane-0's durable record to a stale QUARANTINED (the live
        # esc-__lane_record_drift__-1 scenario) BEFORE any acquire.
        lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
        lifecycle.transition(lane, DurableLaneState.REGISTERED, branch='task/old')
        lifecycle.transition(
            lane, DurableLaneState.ASSIGNED, task_id='old', title='old-demo',
        )
        lifecycle.transition(lane, DurableLaneState.QUARANTINED)

        pool = _make_pool(tmp_path, size=1)
        pool.set_lane_lifecycle(lifecycle)

        def _recycle_warnings():
            return [
                r for r in caplog.records
                if r.name == 'orchestrator.lane_lifecycle'
                and 'recycling QUARANTINED lane' in r.getMessage()
            ]

        with caplog.at_level(logging.WARNING):
            # Fresh acquire recycles _lane-0 off QUARANTINED for 'victim'
            # (exactly ONE loud recycle warning).
            acq_v = await pool.acquire_for('victim')
            assert acq_v is not None
            assert acq_v[0] == lane
            assert len(_recycle_warnings()) == 1
            assert pool._drift_count == 0

            # The record is now durably ASSIGNED:victim, so stealing the lane is
            # a clean re-key, NOT a QUARANTINED recycle. Isolate the reclaim's
            # log output.
            caplog.clear()
            result = await pool.reclaim_victim('thief', {'victim'}, lambda b: False)

        assert result == ('victim', lane)
        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('thief') == lane
        # Durable record followed the thief...
        record = lifecycle.read(lane)
        assert record is not None
        assert record.state == DurableLaneState.ASSIGNED
        assert record.task_id == 'thief'
        # ...and the reclaim re-key never re-entered the QUARANTINED recycle
        # branch (no second loud warning) and never drifted.
        assert _recycle_warnings() == []
        pool_drift_warnings = [
            r for r in caplog.records
            if r.name == 'orchestrator.warm_lane_pool'
            and 'durable record mirror' in r.getMessage()
            and 'failed' in r.getMessage()
        ]
        assert pool_drift_warnings == []
        assert pool._drift_count == 0

    async def test_steal_without_lifecycle_is_cache_only(self, tmp_path: Path):
        """No lifecycle wired (default None): reclaim_victim writes no record."""
        pool = _make_pool(tmp_path, size=1)
        base = tmp_path / 'worktrees'

        acq_v = await pool.acquire_for('victim')
        assert acq_v is not None
        lane_v, _ = acq_v

        result = await pool.reclaim_victim('thief', {'victim'}, lambda b: False)

        assert result is not None
        assert pool.assignment_for('thief') == lane_v
        assert pool.state(lane_v) == LaneState.ASSIGNED
        assert not (base / '.lane-state').exists()


# ===========================================================================
# Task 2986 (W2b) step-7 RED: loud, fail-open drift (boundary row 4 + I3/I4/I5).
# A durable-write failure (OSError — .lane-state unwritable — or
# IllegalLaneTransition) must NEVER fail acquire/release (I3), logs a WARNING,
# increments a bounded drift counter, and fires an opaque _on_lane_record_drift
# callback ONCE the counter reaches drift_l2_threshold (I4). A subsequent
# SUCCESSFUL durable write resets the counter to 0 (re-arm, I4). restore_
# assignment shares the same guarded seam (I5). Fails today: no counter,
# no threshold constructor param, no callback.
# ===========================================================================


class _DriftStubLifecycle(LaneLifecycle):
    """LaneLifecycle stand-in for the pool drift-counter tests.

    ``fail=True`` → every durable write raises ``OSError`` (simulating an
    unwritable ``.lane-state``; deterministic under any test UID, no chmod —
    chmod is ignored under root and would make the boundary-row-4 test flaky).
    ``fail=False`` → the write 'succeeds' (a no-op), so the pool resets its
    drift counter. Records every ``note_assigned`` call for assertion.
    """

    def __init__(self, *, fail: bool = True) -> None:
        # Throwaway base: every LaneLifecycle method the pool touches
        # (note_assigned / read / transition) is overridden below, so the
        # real record-directory machinery is never exercised.
        super().__init__(worktree_base=Path('/nonexistent-drift-stub-base'))
        self.fail = fail
        self.note_assigned_calls: list[tuple[str, str]] = []

    def note_assigned(self, lane, *, task_id, title=None, branch=None):
        self.note_assigned_calls.append((Path(lane).name, str(task_id)))
        if self.fail:
            raise OSError('simulated unwritable .lane-state')
        return None

    def read(self, lane):
        return None

    def transition(self, lane, to, **fields):
        if self.fail:
            raise OSError('simulated unwritable .lane-state')
        return None


class TestDriftCounterFailOpen:
    def test_acquire_survives_failing_durable_write(self, tmp_path: Path):
        """I3: acquire_for still returns a lane and flips in-memory ASSIGNED
        even when the durable write raises — never propagates the OSError."""
        pool = _make_pool(tmp_path, size=2)
        stub = _DriftStubLifecycle(fail=True)
        pool.set_lane_lifecycle(stub)

        result = asyncio.run(pool.acquire_for('42'))  # must not raise

        assert result is not None
        lane, reused = result
        assert reused is False
        assert pool.state(lane) == LaneState.ASSIGNED
        assert pool.assignment_for('42') == lane
        assert stub.note_assigned_calls  # a durable write was attempted

    def test_failing_durable_write_logs_warning(self, tmp_path: Path, caplog):
        """A durable-write failure logs a WARNING on the pool logger."""
        pool = _make_pool(tmp_path, size=1)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))

        with caplog.at_level(logging.WARNING, logger='orchestrator.warm_lane_pool'):
            asyncio.run(pool.acquire_for('42'))

        assert 'durable record mirror' in caplog.text

    def test_drift_counter_increments_per_failed_write(self, tmp_path: Path):
        """The drift counter increments once per failed durable write."""
        pool = _make_pool(tmp_path, size=3)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))

        assert pool._drift_count == 0
        asyncio.run(pool.acquire_for('a'))
        assert pool._drift_count == 1
        asyncio.run(pool.acquire_for('b'))
        assert pool._drift_count == 2

    def test_callback_fires_at_threshold_exactly_once(self, tmp_path: Path):
        """I4: with threshold=2 the callback fires EXACTLY once — at the 2nd
        failed write, not on the first."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=3, drift_l2_threshold=2)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))
        fired: list[int] = []
        pool._on_lane_record_drift = lambda count: fired.append(count)

        asyncio.run(pool.acquire_for('a'))  # count=1 < 2 → no fire
        assert fired == []
        asyncio.run(pool.acquire_for('b'))  # count=2 >= 2 → fire once
        assert fired == [2]

    def test_successful_write_resets_drift_counter(self, tmp_path: Path):
        """I4 re-arm: a subsequent SUCCESSFUL durable write resets the counter."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=3, drift_l2_threshold=2)
        stub = _DriftStubLifecycle(fail=True)
        pool.set_lane_lifecycle(stub)

        asyncio.run(pool.acquire_for('a'))
        asyncio.run(pool.acquire_for('b'))
        assert pool._drift_count == 2

        stub.fail = False  # .lane-state becomes writable again
        asyncio.run(pool.acquire_for('c'))  # healthy write resets
        assert pool._drift_count == 0

    def test_callback_default_none_is_noop(self, tmp_path: Path):
        """Default _on_lane_record_drift is None → failing writes never raise
        even past the threshold (byte-identical to an unwired pool)."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=3, drift_l2_threshold=1)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))

        assert pool._on_lane_record_drift is None
        asyncio.run(pool.acquire_for('a'))  # count=1 >= 1 but callback None
        asyncio.run(pool.acquire_for('b'))
        assert pool._drift_count == 2  # still counts, just no callback

    def test_restore_assignment_shares_guarded_seam(self, tmp_path: Path):
        """I5: restore_assignment routes through the SAME guarded seam — a
        failing lifecycle increments the counter and stays fail-open; a healthy
        one writes ASSIGNED and resets the counter."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=2, drift_l2_threshold=5)
        stub = _DriftStubLifecycle(fail=True)
        pool.set_lane_lifecycle(stub)
        lane0 = base / '_lane-0'

        pool.restore_assignment('42', lane0)  # fail-open, must not raise

        assert pool.state(lane0) == LaneState.ASSIGNED  # cache still updated
        assert pool.assignment_for('42') == lane0
        assert pool._drift_count == 1

        stub.fail = False
        pool.restore_assignment('99', base / '_lane-1')  # healthy → reset
        assert pool._drift_count == 0

    def test_callback_failure_never_breaks_acquire(self, tmp_path: Path):
        """I3: a callback that itself raises is swallowed — acquire still
        succeeds and never propagates the callback's exception."""
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=2, drift_l2_threshold=1)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))

        def _boom(count: int) -> None:
            raise RuntimeError('callback blew up')

        pool._on_lane_record_drift = _boom

        result = asyncio.run(pool.acquire_for('a'))  # must not raise
        assert result is not None
        assert pool._drift_count == 1

    def test_release_skip_does_not_reset_drift_counter(self, tmp_path: Path):
        """I4 re-arm is write-scoped: a ``release`` whose durable record is NOT
        ASSIGNED/IN_USE makes ``_note_released_durable`` SKIP the transition —
        only a ``read`` happens, no durable write is attempted. A successful
        read is NOT evidence the ``.lane-state`` is writable (the failure mode
        this feature targets is writable-fails-but-readable), so a benign skip
        must NOT reset the drift counter, else it would mask accumulated drift.

        Regression for the reviewer amendment: previously ANY non-raising
        durable call (including a read-only skip) reset the counter to 0.
        """
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=3, drift_l2_threshold=5)
        # fail=True → note_assigned/transition raise OSError; read → None, so
        # _note_released_durable sees a non-ASSIGNED record and skips the write.
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))

        # Accumulate drift via two failing acquires (each attempts a write).
        result = asyncio.run(pool.acquire_for('a'))
        assert result is not None
        lane_a, _ = result
        asyncio.run(pool.acquire_for('b'))
        assert pool._drift_count == 2

        # Release lane_a: the closure reads None → skips the RELEASED
        # transition (no write). The counter MUST stay at 2, not reset to 0.
        asyncio.run(pool.release(lane_a))
        assert pool._drift_count == 2

    def test_acquire_fail_release_skip_cycle_still_reaches_threshold(
        self, tmp_path: Path,
    ):
        """Under SUSTAINED durable-write failure, an acquire-fail / release-skip
        cycle must still climb to ``drift_l2_threshold`` and fire the callback.
        Each failing acquire increments; the interleaved release-skip must NOT
        reset (else the counter oscillates below threshold forever and the
        born-at-L2 escalation never fires — precisely when it matters most).

        Regression for the reviewer amendment.
        """
        base = tmp_path / 'worktrees'
        base.mkdir(parents=True, exist_ok=True)
        pool = WarmLanePool(worktree_base=base, size=3, drift_l2_threshold=2)
        pool.set_lane_lifecycle(_DriftStubLifecycle(fail=True))
        fired: list[int] = []
        pool._on_lane_record_drift = lambda count: fired.append(count)

        result = asyncio.run(pool.acquire_for('a'))  # write fails → count=1
        assert result is not None
        lane_a, _ = result
        assert pool._drift_count == 1
        assert fired == []

        asyncio.run(pool.release(lane_a))  # read→None skip → must NOT reset
        assert pool._drift_count == 1

        asyncio.run(pool.acquire_for('b'))  # write fails → count=2 → fire once
        assert pool._drift_count == 2
        assert fired == [2]
