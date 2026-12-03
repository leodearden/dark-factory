"""Tests for SpeculativeMergeWorker retroactive coalescing pass (task γ/1719)
and merge-ready confidence gate (task δ/1720).

Each TestClass maps to one plan step:
  step-1:  TestConfigAndEventType        — new config knob + new EventType
  step-3:  TestNoOpGuards                — early-return guards of _maybe_coalesce_waiting_singles
  step-5:  TestCoreFormation             — happy-path coalesce: 3 disjoint singles → 1 train
  step-7:  TestExclusionIdempotency      — in-flight, detached, and GroupMergeRequest exclusions
  step-9:  TestPartialStackability       — overlap, stack-conflict eject, survivors<2
  step-11: TestDebounce                  — signature-based deduplication
  step-13: TestEndToEndWiring            — merger-loop wiring: coalesced train dispatched end-to-end

Task δ/1720 additions (merge-ready confidence gate):
  step-1:  TestMergeReadyPredicateSeam   — injectable predicate seam honored
  step-3:  TestBlockedHistoryGate        — event-store blocked-history excludes candidate
  step-5:  TestOneStrikeExclusion        — one-strike registry excludes candidate
  step-7:  TestOneStrikeRecording        — derailed coalesce train marks its members
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _git_fixtures import seed_repo
from _live_merge_worker import (
    REAL_GIT_MERGE_RESULT_TIMEOUT,
    REAL_GIT_TRAIN_MAX_WALL_S,
    REAL_GIT_TRAIN_TIMEOUT,
    running_merge_worker,
)
from _merge_lane_fakes import FakeClock, FakeVerifier, hangs_until, lane_scene_config
from _orch_helpers import make_placeholder_future, wait_responsive

from orchestrator.merge_lane.landing_evidence import LandingEvidenceVerdict
from orchestrator.merge_lane.types import QueuedBranch

pytestmark = pytest.mark.medium

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from orchestrator.config import OrchestratorConfig
    from orchestrator.git_ops import GitOps
    from orchestrator.merge_lane.worker import (
        MergeRequest,
        SpeculativeMergeWorker,
        TrainCallbackFactory,
    )

_WORKER_SRC_PATH = (
    Path(__file__).parent.parent / 'src' / 'orchestrator' / 'merge_lane' / 'worker.py'
)

# ─── Step 1 ─────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("code_default_config")
class TestConfigAndEventType:
    """step-1 (RED): new config knob and EventType member exist with correct defaults."""

    def test_merge_train_coalesce_enabled_default_false(self):
        """OrchestratorConfig.merge_train_coalesce_enabled defaults to False (OFF by default,
        human-flips after soak — fold-the-decision norm).
        """
        import tempfile

        from orchestrator.config import OrchestratorConfig
        with tempfile.TemporaryDirectory() as tmp:
            cfg = OrchestratorConfig(project_root=Path(tmp))
            assert cfg.merge_train_coalesce_enabled is False

    def test_event_type_train_coalesced(self):
        """EventType.train_coalesced has value 'train_coalesced'."""
        from orchestrator.event_store import EventType
        assert EventType.train_coalesced == 'train_coalesced'


# ─── helpers shared across steps ────────────────────────────────────────────

def _make_config(tmp_path: Path, *, coalesce_enabled: bool = False) -> OrchestratorConfig:
    from orchestrator.config import GitConfig
    return lane_scene_config(
        tmp_path,
        GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
        ),
        merge_train_coalesce_enabled=coalesce_enabled,
    )


def _make_single_req(
    task_id: str,
    *,
    config: OrchestratorConfig,
    worktree: Path | None = None,
    lane: Literal['normal', 'high'] = 'normal',
) -> MergeRequest:
    from orchestrator.merge_lane.worker import MergeRequest
    try:
        future = asyncio.get_running_loop().create_future()
    except RuntimeError:
        future = make_placeholder_future()
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(f'task/{task_id}', config.git.branch_prefix),
        worktree=worktree or Path(f'/tmp/wt-{task_id}'),
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=future,
        lane=lane,
        awaited_by_workflow=True,
    )


def _stub_factory() -> TrainCallbackFactory:
    """Return a simple TrainCallbackFactory stub."""
    from orchestrator.merge_lane.types import TrainCallbacks
    def _factory(train_id: str) -> TrainCallbacks:
        return TrainCallbacks(
            status_check=AsyncMock(return_value={}),
            mark_member_done=AsyncMock(),
        )
    return _factory


def _make_escalation_queue() -> MagicMock:
    """MagicMock escalation queue wired like the harness's dedup pattern.

    ``has_open_l1`` defaults False (no open dedup) and
    ``find_terminal_by_citation`` defaults None (nothing previously
    adjudicated) so a rejected verdict's escalation always gets through;
    ``submit``/``make_id`` are plain MagicMocks callers can assert against.
    """
    eq = MagicMock()
    eq.has_open_l1 = MagicMock(return_value=False)
    # Explicit (task 4499): the filer's auto-dismiss guard reads a TERMINAL
    # record on this citation, so "nothing was previously adjudicated" must be
    # STATED, not inherited from MagicMock's truthy auto-child — which would
    # silently suppress every filing callers assert on.
    eq.find_terminal_by_citation = MagicMock(return_value=None)
    eq.make_id = MagicMock(return_value='esc-coalesce-1')
    return eq


def _make_worker(
    queue: asyncio.Queue,
    config: OrchestratorConfig,
    git_ops: GitOps | None = None,
    factory=None,
    clock=None,
) -> SpeculativeMergeWorker:
    """Build a bare MergeLane for these tests.

    *clock* is for the one test whose SUBJECT is a wait: a
    ``FakeClock(sleep_cap=0.0)`` makes the worker's deadline arithmetic run to
    completion without a wall-clock wait.
    Everywhere else the wait is incidental and the production clock is what
    keeps the test honest about real concurrency, so it is left alone.
    """
    from orchestrator.merge_lane import MergeLane
    if git_ops is None:
        # stub git_ops — not used in no-op guard tests
        git_ops = MagicMock()
        git_ops.config = config
    kwargs = {} if clock is None else {'clock': clock}
    return MergeLane(
        git_ops,
        queue,
        train_callback_factory=factory,
        **kwargs,
    )


# ─── Step 3 ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestNoOpGuards:
    """step-3 (RED): early-return guards of _maybe_coalesce_waiting_singles."""

    async def test_knob_disabled_returns_false_no_mutation(self, tmp_path: Path):
        """(a) merge_train_coalesce_enabled=False → returns False, buffer unchanged."""
        cfg = _make_config(tmp_path, coalesce_enabled=False)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, cfg, factory=_stub_factory())

        req1 = _make_single_req('t1', config=cfg)
        req2 = _make_single_req('t2', config=cfg)
        worker._intake.buffer_owned_request(req1)
        worker._intake.buffer_owned_request(req2)

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is False, 'should return False when knob is disabled'
        buf = list(worker._intake.buffered('normal'))
        assert buf == [req1, req2], 'buffer must be unchanged'
        # No futures resolved
        assert not req1.result.done()
        assert not req2.result.done()

    async def test_single_candidate_returns_false(self, tmp_path: Path):
        """(b) knob enabled, only 1 candidate → returns False (need ≥2)."""
        cfg = _make_config(tmp_path, coalesce_enabled=True)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, cfg, factory=_stub_factory())

        req1 = _make_single_req('t1', config=cfg)
        worker._intake.buffer_owned_request(req1)

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is False
        assert list(worker._intake.buffered('normal')) == [req1]
        assert not req1.result.done()

    async def test_no_factory_returns_false(self, tmp_path: Path):
        """(c) knob enabled but _train_callback_factory is None → returns False."""
        cfg = _make_config(tmp_path, coalesce_enabled=True)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, cfg, factory=None)  # no factory

        req1 = _make_single_req('t1', config=cfg)
        req2 = _make_single_req('t2', config=cfg)
        worker._intake.buffer_owned_request(req1)
        worker._intake.buffer_owned_request(req2)

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is False
        assert not req1.result.done()
        assert not req2.result.done()


# ─── git repo fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    return seed_repo(tmp_path / 'repo')


@pytest.fixture
def git_config():
    from orchestrator.config import GitConfig
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
    )


@pytest.fixture
def git_ops(git_config, git_repo: Path):
    from orchestrator.git_ops import GitOps
    return GitOps(git_config, git_repo)


@pytest.fixture
def config(git_repo: Path, git_config) -> OrchestratorConfig:
    return lane_scene_config(git_repo, git_config)


@pytest.fixture
def coalesce_config(git_repo: Path, git_config) -> OrchestratorConfig:
    """Config with merge_train_coalesce_enabled=True, in the train-only regime.

    ``merge_deep`` is pinned to ``chain_cap=0`` because a deep chain built at
    verify dispatch takes the same buffered singles the coalescer scans, so
    these scenes would otherwise assert trains under whatever cap the
    operational yaml (loaded via conftest's ``ORCH_CONFIG_PATH``) ships.
    """
    from orchestrator.config import MergeDeepConfig
    return lane_scene_config(
        git_repo,
        git_config,
        merge_train_coalesce_enabled=True,
        merge_deep=MergeDeepConfig(chain_cap=0),
    )


async def _make_branch_with_file(
    git_ops: GitOps,
    branch_name: str,
    filename: str,
    content: str,
) -> Path:
    """Create a worktree branch with one committed file and return its path."""
    worktree = (await git_ops.create_worktree(branch_name)).path
    (worktree / filename).write_text(content)
    from orchestrator.git_ops import _run
    await _run(['git', 'add', '-A'], cwd=worktree)
    # Use the git_ops.commit method if available, else manual
    await git_ops.commit(worktree, f'Add {filename}')
    return worktree


def _make_req(
    task_id: str,
    branch: str,
    worktree: Path,
    config: OrchestratorConfig,
) -> MergeRequest:
    from orchestrator.merge_lane.worker import MergeRequest
    future = asyncio.get_running_loop().create_future()
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(branch, config.git.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=future,
        lane='normal',
        awaited_by_workflow=True,
    )


def _events_of_type(db_path: Path, event_type: str) -> list[dict]:
    """Return all events of the given type from the event store."""
    import json
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT event_type, task_id, data FROM events WHERE event_type = ?",
        (event_type,),
    ).fetchall()
    conn.close()
    return [
        {'event_type': r[0], 'task_id': r[1], 'data': json.loads(r[2])}
        for r in rows
    ]


# ─── Step 5 ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestCoreFormation:
    """step-5 (RED): 3 disjoint-file singles → one GroupMergeRequest."""

    async def test_three_disjoint_singles_coalesce(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """3 waiting singles with disjoint files coalesce into one GroupMergeRequest.

        Assertions:
          (a) returns True
          (b) normal buffer has exactly 1 item: a GroupMergeRequest; 3 singles gone
          (c) GroupMergeRequest fields correct: tip_task_id, member_task_ids (anchor first),
              status_check / mark_member_done from factory
          (d) all 3 futures resolve MergeOutcome(status='superseded', superseded_by=train_id)
          (e) EventType.train_coalesced event emitted with train_id, absorbed_request_ids,
              member_task_ids
        """
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        # Set up 3 branches each touching a unique file (disjoint → line-stackable).
        # Branch names are BARE (no prefix): create_worktree('t1') creates branch
        # 'task/t1' at worktree .worktrees/t1.  req.branch = 't1' (bare).
        wt1 = await _make_branch_with_file(git_ops, 't1', 'file_a.py', 'a = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 't2', 'file_b.py', 'b = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 't3', 'file_c.py', 'c = 3\n')

        # Event store to capture train_coalesced event.
        db_path = tmp_path / 'es_coalesce.db'
        es = EventStore(db_path=db_path, run_id='run-coalesce-test')

        # Stub factory: records calls with per-train marks.
        mark_done = AsyncMock()
        status_check = AsyncMock(return_value={'t1': 'merge-deferred', 't2': 'merge-deferred', 't3': 'merge-deferred'})
        from orchestrator.merge_lane.types import TrainCallbacks
        def factory(train_id: str) -> TrainCallbacks:
            return TrainCallbacks(
                status_check=status_check,
                mark_member_done=mark_done,
            )

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=factory,
        )

        # Build 3 requests and populate the lane buffer.
        req1 = _make_req('t1', 'task/t1', wt1, coalesce_config)
        req2 = _make_req('t2', 'task/t2', wt2, coalesce_config)
        req3 = _make_req('t3', 'task/t3', wt3, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2, req3])

        # ── invoke ──────────────────────────────────────────────────────────
        result = await worker._maybe_coalesce_waiting_singles()

        # (a) returns True
        assert result is True, 'should return True when a train is formed'

        # (b) buffer has exactly 1 GroupMergeRequest; all 3 singles removed.
        buf = list(worker._intake.buffered('normal'))
        assert len(buf) == 1, f'Expected 1 item in buffer, got {len(buf)}: {buf}'
        group_req = buf[0]
        assert isinstance(group_req, GroupMergeRequest), (
            f'Expected GroupMergeRequest, got {type(group_req)}'
        )

        # (c) GroupMergeRequest fields.
        assert len(group_req.member_task_ids) == 3, (
            f'Expected 3 members, got: {group_req.member_task_ids}'
        )
        assert group_req.member_task_ids[0] == 't1', (
            f'Anchor (FIFO head) must be first; got {group_req.member_task_ids}'
        )
        assert group_req.tip_task_id == group_req.task_id, (
            'tip_task_id must equal task_id (tip req)'
        )
        assert group_req.train_id.startswith('coalesce-'), (
            f'train_id must start with "coalesce-"; got {group_req.train_id!r}'
        )

        # (d) all 3 original futures resolved 'superseded'.
        for req in (req1, req2, req3):
            assert req.result.done(), f'Future for {req.task_id} must be resolved'
            outcome: MergeOutcome = req.result.result()
            assert outcome.status == 'superseded', (
                f'Expected superseded for {req.task_id}, got {outcome.status!r}'
            )
            assert outcome.superseded_by == group_req.train_id, (
                f'superseded_by mismatch for {req.task_id}: '
                f'{outcome.superseded_by!r} != {group_req.train_id!r}'
            )

        # (e) train_coalesced event emitted.
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1, f'Expected 1 train_coalesced event, got {len(events)}'
        data = events[0]['data']
        assert data['train_id'] == group_req.train_id, 'event train_id mismatch'
        assert set(data['member_task_ids']) == {'t1', 't2', 't3'}, (
            f'event member_task_ids mismatch: {data["member_task_ids"]}'
        )
        assert set(data.get('absorbed_request_ids', [])) == {
            req1.request_id, req2.request_id, req3.request_id,
        }, f'absorbed_request_ids mismatch: {data.get("absorbed_request_ids")}'


# ─── Task 5411: narrow-gate items never ride a train ────────────────────────

@pytest.mark.asyncio
class TestNarrowGateExclusion:
    """A waiting single the narrow merge gate would verify narrowly stays solo, audited like any exclusion.

    The docs-only single is dropped before the anchor is chosen, so it heading the buffer
    still lets the code singles behind it form a train.
    """

    _FILES = {'t1': ('file_a.py', 'a = 1\n'), 't2': ('NOTES.md', 'notes\n'), 't3': ('file_c.py', 'c = 3\n')}

    @pytest.mark.parametrize(('gate_enabled', 'order', 'members'), [
        (True, ('t1', 't2', 't3'), ['t1', 't3']),
        (True, ('t2', 't1', 't3'), ['t1', 't3']),
        (False, ('t1', 't2', 't3'), ['t1', 't2', 't3']),
    ], ids=['docs-behind-the-anchor', 'docs-as-the-anchor', 'gate-off'])
    async def test_a_docs_only_single_stays_solo_while_the_gate_is_on(
        self,
        git_ops: GitOps,
        git_repo: Path,
        git_config,
        tmp_path: Path,
        gate_enabled: bool,
        order: tuple[str, ...],
        members: list[str],
    ):
        from orchestrator.config import MergeDeepConfig
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.types import TrainCallbacks
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker
        from orchestrator.narrow_gate_config import NarrowMergeGateConfig

        config = lane_scene_config(
            git_repo, git_config,
            merge_train_coalesce_enabled=True,
            merge_deep=MergeDeepConfig(chain_cap=0),
            narrow_merge_gate=NarrowMergeGateConfig(enabled=gate_enabled, docs_paths=['*.md']),
        )
        reqs = {
            task_id: _make_req(
                task_id, f'task/{task_id}', await _make_branch_with_file(git_ops, task_id, *self._FILES[task_id]), config,
            )
            for task_id in order
        }
        db_path = tmp_path / 'es_narrow.db'
        worker = SpeculativeMergeWorker(
            git_ops, asyncio.Queue(),
            event_store=EventStore(db_path=db_path, run_id='run-narrow-gate'),
            train_callback_factory=lambda _train_id: TrainCallbacks(
                status_check=AsyncMock(return_value={}), mark_member_done=AsyncMock(),
            ),
        )
        worker._intake.replace_lane('normal', list(reqs.values()))

        assert await worker._maybe_coalesce_waiting_singles() is True

        buffered = list(worker._intake.buffered('normal'))
        trains = [r for r in buffered if isinstance(r, GroupMergeRequest)]
        assert [t.member_task_ids for t in trains] == [members]
        solo = [r.task_id for r in buffered if not isinstance(r, GroupMergeRequest)]
        assert solo == ([] if 't2' in members else ['t2'])
        [event] = _events_of_type(db_path, 'train_coalesced')
        assert event['data']['exclusions'] == (
            [] if 't2' in members else [{'request_id': reqs['t2'].request_id, 'reason': 'narrow_merge_gate'}]
        )


# ─── Step 7 ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestExclusionIdempotency:
    """step-7 (RED): in-flight, detached, and GroupMergeRequest exclusion rules."""

    async def test_inflight_request_never_absorbed(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(a) IN-FLIGHT NEVER ABSORBED.

        A request registered at ItemLifecycleState.MERGING (not in
        the lane buffers) must never be touched by the pass — its future remains
        unresolved and its task_id does not appear in the train's
        member_task_ids.
        """
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            ItemLifecycleState,
            SpeculativeMergeWorker,
        )

        # Three disjoint-file branches so all are line-stackable.
        wt0 = await _make_branch_with_file(git_ops, 'in0', 'inflight.py', 'x = 0\n')
        wt1 = await _make_branch_with_file(git_ops, 'in1', 'file_x.py', 'x = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'in2', 'file_y.py', 'y = 2\n')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            train_callback_factory=_stub_factory(),
        )

        req0 = _make_req('in0', 'task/in0', wt0, coalesce_config)
        req1 = _make_req('in1', 'task/in1', wt1, coalesce_config)
        req2 = _make_req('in2', 'task/in2', wt2, coalesce_config)

        # Simulate req0 being in-flight (currently merging/verifying).
        # It is NOT in the lane buffer — that is the structural invariant.
        worker._register_item(req0, initial=ItemLifecycleState.MERGING)

        # Only req1 and req2 are in the buffer.
        worker._intake.replace_lane('normal', [req1, req2])

        result = await worker._maybe_coalesce_waiting_singles()

        # Pass should succeed (req1+req2 form a train).
        assert result is True, 'pass must coalesce req1+req2 into a train'

        # req0's future must still be unresolved — the pass must not touch it.
        assert not req0.result.done(), (
            'in-flight request future must remain unresolved after the pass'
        )

        # req0's task_id must not appear in the formed train's member_task_ids.
        buf = list(worker._intake.buffered('normal'))
        assert len(buf) == 1 and isinstance(buf[0], GroupMergeRequest)
        group_req = buf[0]
        assert 'in0' not in group_req.member_task_ids, (
            f'in-flight task must not be absorbed: member_task_ids={group_req.member_task_ids}'
        )

    async def test_cancelled_waiter_skipped_no_set_result(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(b) DETACHED WAITER SKIPPED WITHOUT set_result.

        A request whose future is already cancelled must not be absorbed and
        set_result must never be called on it — it stays cancelled (CancelledError),
        not overwritten with 'superseded'.  It also remains in the buffer.
        """
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'c1', 'alpha.py', 'a = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'c2', 'beta.py', 'b = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'c3', 'gamma.py', 'g = 3\n')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('c1', 'task/c1', wt1, coalesce_config)
        req2 = _make_req('c2', 'task/c2', wt2, coalesce_config)
        req3 = _make_req('c3', 'task/c3', wt3, coalesce_config)

        # Cancel req3 to simulate a detached waiter.
        req3.result.cancel()
        assert req3.result.cancelled(), 'precondition: req3 future is cancelled'

        worker._intake.replace_lane('normal', [req1, req2, req3])

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must coalesce the 2 live singles'

        # req3's future must NOT have been overwritten — it stays cancelled.
        assert req3.result.cancelled(), (
            'cancelled future must remain cancelled — set_result must not be called'
        )

        # req3 must still be in the buffer (it was not absorbed).
        buf = list(worker._intake.buffered('normal'))
        task_ids_in_buf = [
            r.task_id for r in buf if not isinstance(r, GroupMergeRequest)
        ]
        assert 'c3' in task_ids_in_buf, (
            f'cancelled request must remain in the buffer; buf task_ids={task_ids_in_buf}'
        )

        # Sanity: req3 is not in the formed train's member_task_ids.
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        assert len(trains) == 1
        assert 'c3' not in trains[0].member_task_ids

    async def test_group_merge_request_in_buffer_not_reabsorbed(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(c) IDEMPOTENCY.

        A GroupMergeRequest already sitting in the normal buffer must never be
        selected as a candidate — it is not re-absorbed.  Its future must remain
        unresolved after the pass.
        """
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            SpeculativeMergeWorker,
        )

        wt1 = await _make_branch_with_file(git_ops, 'g1', 'one.py', 'n = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'g2', 'two.py', 'n = 2\n')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('g1', 'task/g1', wt1, coalesce_config)
        req2 = _make_req('g2', 'task/g2', wt2, coalesce_config)

        # A pre-existing GroupMergeRequest sitting in the buffer (e.g. formed by
        # the β-former or a prior coalescing pass iteration).
        existing_group_future = asyncio.get_running_loop().create_future()
        existing_group = GroupMergeRequest(
            task_id='gx',
            branch=QueuedBranch.parse('task/gx', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-gx',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=existing_group_future,
            train_id='train-existing',
            member_task_ids=['ga', 'gx'],
            tip_branch=QueuedBranch.parse('task/gx', coalesce_config.git.branch_prefix),
            tip_task_id='gx',
            status_check=AsyncMock(return_value={}),
            mark_member_done=AsyncMock(),
        )

        # Put the existing group first, then the 2 singles.
        worker._intake.replace_lane('normal', [existing_group, req1, req2])

        await worker._maybe_coalesce_waiting_singles()

        # (c1) The existing GroupMergeRequest's future must be unresolved.
        assert not existing_group_future.done(), (
            'pre-existing GroupMergeRequest future must not be resolved by the pass'
        )

        # (c2) The existing GroupMergeRequest must still be in the buffer.
        buf = list(worker._intake.buffered('normal'))
        group_reqs = [r for r in buf if isinstance(r, GroupMergeRequest)]
        group_train_ids = {gr.train_id for gr in group_reqs}
        assert 'train-existing' in group_train_ids, (
            f'pre-existing GroupMergeRequest must remain in buffer; '
            f'found train_ids: {group_train_ids}'
        )

        # (c3) The existing group was not in any newly formed train's member_task_ids.
        new_groups = [gr for gr in group_reqs if gr.train_id != 'train-existing']
        for ng in new_groups:
            assert 'gx' not in ng.member_task_ids, (
                f'pre-existing GroupMergeRequest task_id must not appear in new train: '
                f'{ng.member_task_ids}'
            )


# ─── Step 9 ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestPartialStackability:
    """step-9 (RED): overlap eject, stack-conflict eject, survivors<2."""

    async def test_overlap_pair_stays_solo(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(a) OVERLAP: 2 tasks editing overlapping lines + 1 disjoint task.

        The overlapping pair is not mutually stackable; only the anchor + the
        disjoint task form a viable train.  The non-stackable task stays solo
        in the buffer with its future unresolved.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.git_ops import TrainStackResult
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        db_path = tmp_path / 'es_overlap.db'
        es = EventStore(db_path=db_path, run_id='run-overlap')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('ov1', 'task/ov1', tmp_path / 'wt-ov1', coalesce_config)
        req2 = _make_req('ov2', 'task/ov2', tmp_path / 'wt-ov2', coalesce_config)
        req3 = _make_req('ov3', 'task/ov3', tmp_path / 'wt-ov3', coalesce_config)

        worker._intake.replace_lane('normal', [req1, req2, req3])

        # ov1 and ov2 both touch file_a.py lines 1–5 / 3–7 → overlapping → NOT stackable.
        # ov3 touches file_b.py only → disjoint from both → stackable with ov1.
        async def _mock_gcr(task_id: str):
            return {
                'ov1': {'file_a.py': [(1, 5)]},
                'ov2': {'file_a.py': [(3, 7)]},
                'ov3': {'file_b.py': [(1, 3)]},
            }.get(task_id, {})

        # stack_train_branches([ov1, ov3]) succeeds (ov1=anchor, ov3 rebased onto ov1).
        async def _mock_stb(member_ids: list) -> TrainStackResult:
            return TrainStackResult(survivors=list(member_ids), ejected=[])

        with patch.object(git_ops, 'get_changed_line_ranges', side_effect=_mock_gcr), \
             patch.object(git_ops, 'stack_train_branches', side_effect=_mock_stb):
            result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must form a train from the 2 stackable tasks'

        buf = list(worker._intake.buffered('normal'))
        # ov2 must remain as a solo in the buffer (not absorbed).
        solos = [r for r in buf if not isinstance(r, GroupMergeRequest)]
        assert len(solos) == 1, f'Expected 1 solo; got {[r.task_id for r in solos]}'
        assert solos[0].task_id == 'ov2', (
            f'ov2 must stay solo; solo task_id={solos[0].task_id}'
        )
        assert not req2.result.done(), 'ov2 future must remain unresolved (not absorbed)'

        # The train must contain only ov1 + ov3.
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        assert len(trains) == 1
        assert set(trains[0].member_task_ids) == {'ov1', 'ov3'}, (
            f'train members must be ov1+ov3; got {trains[0].member_task_ids}'
        )

    async def test_stack_conflict_eject(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(b) STACK CONFLICT EJECT.

        stack_train_branches returns survivors=[m1, m2], ejected=[m3].  The train
        absorbs only the 2 survivors; m3 stays solo (future unresolved, in buffer);
        the train_coalesced event data includes the ejected list.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.git_ops import TrainStackResult
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        db_path = tmp_path / 'es_eject.db'
        es = EventStore(db_path=db_path, run_id='run-eject')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('ej1', 'task/ej1', tmp_path / 'wt-ej1', coalesce_config)
        req2 = _make_req('ej2', 'task/ej2', tmp_path / 'wt-ej2', coalesce_config)
        req3 = _make_req('ej3', 'task/ej3', tmp_path / 'wt-ej3', coalesce_config)

        worker._intake.replace_lane('normal', [req1, req2, req3])

        # All disjoint → select_train_members selects all 3.
        async def _mock_gcr(task_id: str):
            return {
                'ej1': {'fa.py': [(1, 2)]},
                'ej2': {'fb.py': [(1, 2)]},
                'ej3': {'fc.py': [(1, 2)]},
            }.get(task_id, {})

        # Stack ejects ej3 due to a simulated rebase conflict.
        async def _mock_stb(member_ids: list) -> TrainStackResult:
            survivors = [m for m in member_ids if m != 'ej3']
            ejected = ['ej3'] if 'ej3' in member_ids else []
            return TrainStackResult(survivors=survivors, ejected=ejected)

        with patch.object(git_ops, 'get_changed_line_ranges', side_effect=_mock_gcr), \
             patch.object(git_ops, 'stack_train_branches', side_effect=_mock_stb):
            result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must form a train from ej1+ej2 survivors'

        buf = list(worker._intake.buffered('normal'))
        # ej3 must remain in the buffer as a solo.
        solos = [r for r in buf if not isinstance(r, GroupMergeRequest)]
        assert len(solos) == 1 and solos[0].task_id == 'ej3', (
            f'ej3 must stay solo; got {[r.task_id for r in solos]}'
        )
        assert not req3.result.done(), 'ejected ej3 future must remain unresolved'

        # Train must cover only ej1 + ej2.
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        assert len(trains) == 1
        assert set(trains[0].member_task_ids) == {'ej1', 'ej2'}, (
            f'train must absorb ej1+ej2; got {trains[0].member_task_ids}'
        )

        # train_coalesced event must list ej3 in ejected.
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1, f'expected 1 event; got {len(events)}'
        assert events[0]['data'].get('ejected') == ['ej3'], (
            f'event ejected mismatch: {events[0]["data"].get("ejected")}'
        )

    async def test_survivors_lt2_no_train(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(c) SURVIVORS<2: stack ejects all but the anchor → no train formed.

        The pass returns False, no future is resolved, no event is emitted, and
        all candidates remain in the buffer.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.git_ops import TrainStackResult
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        db_path = tmp_path / 'es_nosurv.db'
        es = EventStore(db_path=db_path, run_id='run-nosurv')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('ns1', 'task/ns1', tmp_path / 'wt-ns1', coalesce_config)
        req2 = _make_req('ns2', 'task/ns2', tmp_path / 'wt-ns2', coalesce_config)
        req3 = _make_req('ns3', 'task/ns3', tmp_path / 'wt-ns3', coalesce_config)

        worker._intake.replace_lane('normal', [req1, req2, req3])

        async def _mock_gcr(task_id: str):
            return {}  # all disjoint → all selected

        # Only the anchor survives — not enough for a train.
        async def _mock_stb(member_ids: list) -> TrainStackResult:
            return TrainStackResult(survivors=[member_ids[0]], ejected=list(member_ids[1:]))

        with patch.object(git_ops, 'get_changed_line_ranges', side_effect=_mock_gcr), \
             patch.object(git_ops, 'stack_train_branches', side_effect=_mock_stb):
            result = await worker._maybe_coalesce_waiting_singles()

        assert result is False, 'must return False when survivors < 2'

        # All 3 candidates must remain in the buffer unchanged.
        buf = list(worker._intake.buffered('normal'))
        buf_ids = [r.task_id for r in buf]
        assert set(buf_ids) == {'ns1', 'ns2', 'ns3'}, (
            f'all candidates must remain in buffer; got {buf_ids}'
        )

        # No futures resolved.
        for req in (req1, req2, req3):
            assert not req.result.done(), f'{req.task_id} future must remain unresolved'

        # No train_coalesced event emitted.
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 0, f'no event must be emitted; got {len(events)}'


# ─── Step 11 ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestDebounce:
    """step-11 (RED): signature-based deduplication prevents redundant stacking."""

    async def test_unchanged_set_skipped_on_second_call(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Unchanged waiting set: 2nd call skips get_changed_line_ranges entirely.

        Two non-stackable singles are placed in the buffer (no train forms on the
        first call).  The signature is recorded.  The second call with the same
        buffer composition must short-circuit BEFORE calling get_changed_line_ranges.
        """
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('db1', 'task/db1', tmp_path / 'wt-db1', coalesce_config)
        req2 = _make_req('db2', 'task/db2', tmp_path / 'wt-db2', coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2])

        # Spy on get_changed_line_ranges (non-stackable: both touch the same file).
        call_count = 0

        async def _mock_gcr(task_id: str):
            nonlocal call_count
            call_count += 1
            return {'shared_file.py': [(1, 5)]}  # both overlap → no train

        async def _mock_stb(member_ids: list):
            from orchestrator.git_ops import TrainStackResult
            return TrainStackResult(survivors=list(member_ids), ejected=[])

        with patch.object(git_ops, 'get_changed_line_ranges', side_effect=_mock_gcr), \
             patch.object(git_ops, 'stack_train_branches', side_effect=_mock_stb):

            # First call: runs the selection (2 get_changed_line_ranges invocations).
            result1 = await worker._maybe_coalesce_waiting_singles()
            calls_after_first = call_count

            # Second call: same buffer composition → must short-circuit, 0 new calls.
            result2 = await worker._maybe_coalesce_waiting_singles()
            calls_after_second = call_count

        assert result1 is False, 'first call: no train (non-stackable pair)'
        assert result2 is False, 'second call: still no train'
        assert calls_after_first == 2, (
            f'first call must fetch ranges for both tasks; got {calls_after_first} calls'
        )
        assert calls_after_second == calls_after_first, (
            f'second call must short-circuit — 0 new get_changed_line_ranges calls; '
            f'got {calls_after_second - calls_after_first} extra'
        )

    async def test_new_request_rearms_debounce(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Adding a new request re-arms the debounce (different signature → re-runs)."""
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('ra1', 'task/ra1', tmp_path / 'wt-ra1', coalesce_config)
        req2 = _make_req('ra2', 'task/ra2', tmp_path / 'wt-ra2', coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2])

        call_count = 0

        async def _mock_gcr(task_id: str):
            nonlocal call_count
            call_count += 1
            return {'same_file.py': [(1, 5)]}  # non-stackable pair

        async def _mock_stb(member_ids: list):
            from orchestrator.git_ops import TrainStackResult
            return TrainStackResult(survivors=list(member_ids), ejected=[])

        with patch.object(git_ops, 'get_changed_line_ranges', side_effect=_mock_gcr), \
             patch.object(git_ops, 'stack_train_branches', side_effect=_mock_stb):

            # First call with [req1, req2]: records signature.
            await worker._maybe_coalesce_waiting_singles()
            calls_after_first = call_count

            # Second call SAME set: short-circuits.
            await worker._maybe_coalesce_waiting_singles()
            assert call_count == calls_after_first, 'same set must short-circuit'

            # Add a new request — different signature → must re-run.
            req3 = _make_req('ra3', 'task/ra3', tmp_path / 'wt-ra3', coalesce_config)
            worker._intake.buffer_owned_request(req3)

            await worker._maybe_coalesce_waiting_singles()
            assert call_count > calls_after_first, (
                'new request must re-arm the debounce; get_changed_line_ranges must '
                'be called again'
            )

    async def test_successful_coalesce_updates_signature(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """After a successful coalesce the signature reflects the NEW composition.

        A subsequent call with an unchanged remaining set (just the GroupMergeRequest)
        is a no-op (only 0 regular-candidate singles → guard < 2 fires before
        the debounce check even matters).  The important property is that
        _last_coalesce_signature was set to the pre-coalesce candidate set, so a
        caller that somehow re-invokes without any new singles sees no extra stacking.
        """
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'sc1', 'aa.py', 'x = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'sc2', 'bb.py', 'y = 2\n')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('sc1', 'task/sc1', wt1, coalesce_config)
        req2 = _make_req('sc2', 'task/sc2', wt2, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2])

        # First call: successful coalesce (real git: disjoint files → stackable).
        result = await worker._maybe_coalesce_waiting_singles()
        assert result is True, 'precondition: first call must succeed'

        # After the coalesce the buffer holds a GroupMergeRequest; the absorbed
        # singles' futures are resolved (done=True) → 0 regular candidates.
        # A second call must return False immediately (guard < 2) and must NOT
        # have stale state that causes incorrect behaviour.
        sig_after_coalesce = worker._last_coalesce_signature

        result2 = await worker._maybe_coalesce_waiting_singles()
        assert result2 is False, 'second call with no candidates must return False'

        # Signature must have been set during the first call (non-None after a
        # successful coalesce).
        assert sig_after_coalesce is not None, '_last_coalesce_signature must be set'
        assert sig_after_coalesce == {req1.request_id, req2.request_id}, (
            'signature must capture the pre-coalesce request_ids of both singles'
        )


# ─── Step 13 ────────────────────────────────────────────────────────────────

def _first_verify_gated(
    gate_release: asyncio.Event,
    gate_entered: asyncio.Event | None = None,
) -> FakeVerifier:
    """The verify port, holding its FIRST scoped verify until *gate_release*.

    *gate_entered*, when given, is set on that verify's arrival -- while it is
    held, the merge commit is on the verifier queue and main has NOT advanced
    to it, the state these scenes exist to observe. Every later verify passes.
    """
    return FakeVerifier(sequence=[hangs_until(gate_release, entered=gate_entered)])


def _gated_verify(
    gate_release: asyncio.Event,
    gate_entered: asyncio.Event | None = None,
):
    """A ``run_scoped_verification``-shaped gate wrapping :func:`_first_verify_gated`.

    For the callers that patch the module global rather than inject the port:
    the TRAIN scene below and out-of-group test_coalesce_integration_gate.py,
    which imports this name. Their workers are built WITHOUT ``verifier=``,
    so they run the production verifier, which resolves the patched name.
    One gate implementation, two ways of installing it.
    """
    return AsyncMock(side_effect=_first_verify_gated(gate_release, gate_entered).run_scoped)


@pytest.mark.asyncio
class TestEndToEndWiring:
    """step-13 (RED): merger-loop wiring — coalesced train dispatched end-to-end.

    Three disjoint singles are pre-enqueued before the worker starts so the
    coalescing pass fires on the FIRST merger iteration (spec_base=None,
    prefetched=None).  A gated-verify blocks the TRAIN's first
    run_scoped_verification call, providing a deterministic sync point:

      • When gate_entered fires, coalescing has already happened (coalescing
        pass ran before _acquire_next_request; the 3 singles' futures are
        already resolved 'superseded') and the train's merge commit is on disk.
      • Releasing the gate completes verify → advance_main → mark_member_done.

    Asserts:
      (a) all 3 singles' futures are resolved 'superseded' before verify starts
      (b) 1 GroupMergeRequest was dispatched through _do_train_merge (train path)
      (c) all 3 member files appear on main after the train lands
      (d) mark_member_done called once per member, all with the same merge SHA
      (e) EventType.train_coalesced event emitted with correct member_task_ids
    """

    async def test_coalesced_train_dispatched_and_lands(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        from orchestrator.event_store import EventStore
        from orchestrator.git_ops import _run
        from orchestrator.merge_lane.types import TrainCallbacks
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        # Build 3 disjoint-file branches off main.
        # Each touches a unique file → mutually line-stackable.
        wt1 = await _make_branch_with_file(git_ops, 'e2e1', 'file_e2e1.py', 'e1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'e2e2', 'file_e2e2.py', 'e2 = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'e2e3', 'file_e2e3.py', 'e3 = 3\n')

        db_path = tmp_path / 'e2e_coalesce.db'
        es = EventStore(db_path=db_path, run_id='e2e-coalesce')

        # Stub factory: status_check always returns all merge-deferred; mark_member_done
        # records (task_id, sha) and sets all_done when all 3 members are notified.
        mark_done_calls: list[tuple[str, str]] = []
        all_done = asyncio.Event()

        async def _mark_done(task_id: str, sha: str) -> None:
            mark_done_calls.append((task_id, sha))
            if len(mark_done_calls) >= 3:
                all_done.set()

        status_check = AsyncMock(return_value={
            'e2e1': 'merge-deferred',
            'e2e2': 'merge-deferred',
            'e2e3': 'merge-deferred',
        })

        def factory(train_id: str) -> TrainCallbacks:
            return TrainCallbacks(
                status_check=status_check,
                mark_member_done=AsyncMock(side_effect=_mark_done),
            )

        queue: asyncio.Queue = asyncio.Queue()
        gate_release = asyncio.Event()
        gate_entered = asyncio.Event()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es, train_callback_factory=factory,
        )

        # Build requests and pre-enqueue all 3 BEFORE starting the worker.
        # The coalescing pass fires on the first merger iteration (spec_base=None,
        # prefetched=None) and drains all 3 from the asyncio.Queue in one shot.
        # IMPORTANT: branch must be the BARE name (no 'task/' prefix) — merge_to_main
        # prepends branch_prefix itself; passing 'task/e2e1' would produce 'task/task/e2e1'.
        req1 = _make_req('e2e1', 'e2e1', wt1, coalesce_config)
        req2 = _make_req('e2e2', 'e2e2', wt2, coalesce_config)
        req3 = _make_req('e2e3', 'e2e3', wt3, coalesce_config)
        await queue.put(req1)
        await queue.put(req2)
        await queue.put(req3)

        # This worker is built WITHOUT verifier=, so the train verify runs the
        # production verifier, which resolves the patched module global: the
        # train's gate is installed there. It is the SAME gate object the
        # port-injected scenes use, not a second implementation.
        async with running_merge_worker(worker):
            with patch(
                'orchestrator.merge_lane.worker.run_scoped_verification',
                _gated_verify(gate_release, gate_entered),
            ):
                try:
                    # (a) Wait for the train's verify to start.
                    # When gate_entered fires: _maybe_coalesce_waiting_singles has already
                    # run (resolving the 3 singles as 'superseded') AND _do_train_merge has
                    # run the rebase + merge steps before calling run_scoped_verification.
                    await wait_responsive(
                        gate_entered.wait(),
                        timeout=REAL_GIT_MERGE_RESULT_TIMEOUT,
                        label='coalesced train verify entry (3 singles rebased + merged)',
                    )

                    for req, label in ((req1, 'e2e1'), (req2, 'e2e2'), (req3, 'e2e3')):
                        assert req.result.done(), (
                            f'{label}: future must be resolved as superseded before verify starts'
                        )
                        outcome = req.result.result()
                        assert outcome.status == 'superseded', (
                            f'{label}: expected superseded, got {outcome.status!r}'
                        )
                finally:
                    # Release the gate — train verify completes, advance_main runs.
                    # On a give-up or failed assert above too, so the worker's stop
                    # never meets a train verify still parked on the gate.
                    gate_release.set()

                # (d) Wait for all 3 mark_member_done calls (train has fully landed).
                await wait_responsive(
                    all_done.wait(),
                    timeout=REAL_GIT_MERGE_RESULT_TIMEOUT,
                    label='coalesced train landed (all 3 members marked done)',
                )

            # (c) All 3 member files appear on main.
            _, main_files, _ = await _run(
                ['git', 'ls-tree', '-r', '--name-only', 'main'],
                cwd=git_ops.project_root,
            )
            assert 'file_e2e1.py' in main_files, 'file_e2e1.py must be on main after train lands'
            assert 'file_e2e2.py' in main_files, 'file_e2e2.py must be on main after train lands'
            assert 'file_e2e3.py' in main_files, 'file_e2e3.py must be on main after train lands'

            # (d) mark_member_done called once per member with the same merge SHA.
            assert len(mark_done_calls) == 3, (
                f'expected 3 mark_member_done calls, got {len(mark_done_calls)}'
            )
            task_ids_notified = {tid for tid, _ in mark_done_calls}
            assert task_ids_notified == {'e2e1', 'e2e2', 'e2e3'}, (
                f'unexpected member task IDs: {task_ids_notified}'
            )
            merge_shas = {sha for _, sha in mark_done_calls}
            assert len(merge_shas) == 1, (
                f'all mark_member_done calls must share one SHA; got: {merge_shas}'
            )

            # (e) train_coalesced event emitted with correct member_task_ids.
            events = _events_of_type(db_path, 'train_coalesced')
            assert len(events) == 1, (
                f'expected 1 train_coalesced event, got {len(events)}'
            )
            event_data = events[0]['data']
            assert set(event_data.get('member_task_ids', [])) == {'e2e1', 'e2e2', 'e2e3'}, (
                f'train_coalesced event member_task_ids mismatch: {event_data}'
            )


# ─── Task δ/1720 — merge-ready confidence gate ──────────────────────────────

# ─── δ Step 1 ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestMergeReadyPredicateSeam:
    """δ step-1 (RED): injectable merge_ready_predicate seam is honored.

    Build 3 disjoint-file stackable singles, inject a predicate that vetoes t2
    with reason 'custom_reason'.  Asserts:
      (a) returns True (train forms with the 2 eligible members)
      (b) t2 NOT in train.member_task_ids; train == {p1, p3}
      (c) req2.result NOT done() — excluded request stays unresolved
      (d) t2 remains as a solo in the buffer
      (e) train_coalesced event data['exclusions'] == [{request_id: req2.request_id,
          reason: 'custom_reason'}]
    """

    async def test_predicate_excludes_one_member(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'p1', 'file_p1.py', 'p1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'p2', 'file_p2.py', 'p2 = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'p3', 'file_p3.py', 'p3 = 3\n')

        db_path = tmp_path / 'es_pred.db'
        es = EventStore(db_path=db_path, run_id='run-pred-seam')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
            merge_ready_predicate=lambda req: 'custom_reason' if req.task_id == 'p2' else None,
        )

        req1 = _make_req('p1', 'task/p1', wt1, coalesce_config)
        req2 = _make_req('p2', 'task/p2', wt2, coalesce_config)
        req3 = _make_req('p3', 'task/p3', wt3, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2, req3])

        result = await worker._maybe_coalesce_waiting_singles()

        # (a) returns True — a train was formed
        assert result is True, 'pass must form a train with the 2 eligible candidates'

        buf = list(worker._intake.buffered('normal'))
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        solos = [r for r in buf if not isinstance(r, GroupMergeRequest)]

        # (b) train contains exactly p1 + p3
        assert len(trains) == 1, f'Expected 1 train; got {len(trains)}'
        train = trains[0]
        assert 'p2' not in train.member_task_ids, (
            f'p2 must be excluded from train; members={train.member_task_ids}'
        )
        assert set(train.member_task_ids) == {'p1', 'p3'}, (
            f'train must contain p1+p3; got {train.member_task_ids}'
        )

        # (c) excluded req2 future remains unresolved
        assert not req2.result.done(), 'excluded req2 future must remain unresolved'

        # (d) p2 stays as a solo in the buffer
        solo_ids = [r.task_id for r in solos]
        assert 'p2' in solo_ids, f'excluded p2 must remain as solo; buf ids={solo_ids}'

        # (e) train_coalesced event carries the exclusion
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1
        exc = events[0]['data'].get('exclusions', [])
        assert len(exc) == 1, f'Expected 1 exclusion entry; got {exc}'
        assert exc[0] == {'request_id': req2.request_id, 'reason': 'custom_reason'}, (
            f'exclusion entry mismatch: {exc[0]}'
        )


# ─── δ Step 3 ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestBlockedHistoryGate:
    """δ step-3 (RED): event-store blocked-history excludes a candidate.

    Uses the DEFAULT predicate (no merge_ready_predicate injected).
    A synthetic prior terminal merge_finalized event with state='blocked'
    for t1's branch causes the default predicate to exclude t1.

    Sub-tests:
      (a) With prior blocked finalized event for t1's branch → t1 excluded,
          train forms with t2+t3, exclusions entry carried in event.
      (b) No merge_finalized emitted → all 3 coalesce, exclusions == [].
    """

    async def test_prior_blocked_excludes_candidate(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        from orchestrator.event_store import EventStore, EventType
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'bh1', 'file_bh1.py', 'bh1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'bh2', 'file_bh2.py', 'bh2 = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'bh3', 'file_bh3.py', 'bh3 = 3\n')

        db_path = tmp_path / 'es_bh.db'
        es = EventStore(db_path=db_path, run_id='run-bh-test')

        # Emit a prior blocked outcome for bh1's branch.
        es.emit(
            EventType.merge_finalized,
            task_id='bh1',
            phase='merge',
            role='merger',
            data={
                'request_id': 'mr-old-bh1',
                'branch': 'bh1',
                'state': 'blocked',
                'merge_sha': None,
            },
        )

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('bh1', 'task/bh1', wt1, coalesce_config)
        req2 = _make_req('bh2', 'task/bh2', wt2, coalesce_config)
        req3 = _make_req('bh3', 'task/bh3', wt3, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2, req3])

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must form a train from the 2 clean candidates'

        buf = list(worker._intake.buffered('normal'))
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        solos = [r for r in buf if not isinstance(r, GroupMergeRequest)]

        # bh1 excluded — NOT in train
        assert len(trains) == 1
        train = trains[0]
        assert 'bh1' not in train.member_task_ids, (
            f'bh1 must be excluded (prior blocked); members={train.member_task_ids}'
        )
        assert set(train.member_task_ids) == {'bh2', 'bh3'}, (
            f'train must contain bh2+bh3; got {train.member_task_ids}'
        )

        # req1 future unresolved (bh1 excluded, not absorbed)
        assert not req1.result.done(), 'excluded bh1 future must remain unresolved'

        # bh1 stays as a solo in the buffer
        solo_ids = [r.task_id for r in solos]
        assert 'bh1' in solo_ids, f'bh1 must remain as solo; got {solo_ids}'

        # train_coalesced event carries the exclusion with state-based reason
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1
        exc = events[0]['data'].get('exclusions', [])
        assert len(exc) == 1, f'Expected 1 exclusion; got {exc}'
        assert exc[0]['request_id'] == req1.request_id
        # Reason must reference the blocked state
        assert 'blocked' in exc[0]['reason'], (
            f"reason must contain 'blocked'; got {exc[0]['reason']!r}"
        )

    async def test_no_history_all_coalesce(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """No merge_finalized emitted → default predicate returns None for all →
        all 3 coalesce normally; exclusions == [].
        """
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'nh1', 'file_nh1.py', 'nh1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'nh2', 'file_nh2.py', 'nh2 = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'nh3', 'file_nh3.py', 'nh3 = 3\n')

        db_path = tmp_path / 'es_nh.db'
        es = EventStore(db_path=db_path, run_id='run-nh-test')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        req1 = _make_req('nh1', 'task/nh1', wt1, coalesce_config)
        req2 = _make_req('nh2', 'task/nh2', wt2, coalesce_config)
        req3 = _make_req('nh3', 'task/nh3', wt3, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2, req3])

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must form a train when no risk signals'

        buf = list(worker._intake.buffered('normal'))
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        assert len(trains) == 1
        assert set(trains[0].member_task_ids) == {'nh1', 'nh2', 'nh3'}

        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1
        assert events[0]['data'].get('exclusions') == [], (
            f'exclusions must be empty when no risk signals; got {events[0]["data"].get("exclusions")}'
        )


# ─── δ Step 5 ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestOneStrikeExclusion:
    """δ step-5 (RED): one-strike registry excludes a candidate.

    Pre-populate worker._coalesce_derailed_task_ids = {'os2'} (simulating
    os2 having derailed a prior coalesce train). Run the pass with 3 disjoint
    stackable singles and DEFAULT predicate.

    Asserts:
      (a) returns True — train forms with the 2 clean members
      (b) os2 NOT in train.member_task_ids; train == {os1, os3}
      (c) req2.result NOT done() — excluded request stays unresolved
      (d) os2 remains as solo in the buffer
      (e) exclusions contains {'request_id': req2.request_id,
          'reason': 'coalesce_derailed_one_strike'}
    """

    async def test_one_strike_excludes_candidate(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'os1', 'file_os1.py', 'os1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'os2', 'file_os2.py', 'os2 = 2\n')
        wt3 = await _make_branch_with_file(git_ops, 'os3', 'file_os3.py', 'os3 = 3\n')

        db_path = tmp_path / 'es_os.db'
        es = EventStore(db_path=db_path, run_id='run-os-test')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        # Pre-populate the one-strike set (simulating a prior coalesce derail).
        worker._coalesce_derailed_task_ids = {'os2'}

        req1 = _make_req('os1', 'task/os1', wt1, coalesce_config)
        req2 = _make_req('os2', 'task/os2', wt2, coalesce_config)
        req3 = _make_req('os3', 'task/os3', wt3, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2, req3])

        result = await worker._maybe_coalesce_waiting_singles()

        assert result is True, 'pass must form a train from the 2 clean candidates'

        buf = list(worker._intake.buffered('normal'))
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        solos = [r for r in buf if not isinstance(r, GroupMergeRequest)]

        # (b) os2 excluded — NOT in train
        assert len(trains) == 1
        train = trains[0]
        assert 'os2' not in train.member_task_ids, (
            f'os2 must be excluded (one-strike); members={train.member_task_ids}'
        )
        assert set(train.member_task_ids) == {'os1', 'os3'}, (
            f'train must contain os1+os3; got {train.member_task_ids}'
        )

        # (c) req2 future unresolved
        assert not req2.result.done(), 'excluded os2 future must remain unresolved'

        # (d) os2 stays as a solo
        solo_ids = [r.task_id for r in solos]
        assert 'os2' in solo_ids, f'os2 must remain as solo; got {solo_ids}'

        # (e) exclusions with one-strike reason
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 1
        exc = events[0]['data'].get('exclusions', [])
        assert len(exc) == 1, f'Expected 1 exclusion; got {exc}'
        assert exc[0] == {
            'request_id': req2.request_id,
            'reason': 'coalesce_derailed_one_strike',
        }, f'exclusion entry mismatch: {exc[0]}'


# ─── δ Step 7 ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestOneStrikeRecording:
    """δ step-7 (RED): a derailed coalesce train marks its members one-strike.

    Drives the merger loop pattern from TestEndToEndWiring.  Patches
    _do_train_merge to return MergeOutcome('blocked').  A coalesce-prefixed
    train (train_id startswith 'coalesce-') must populate
    worker._coalesce_derailed_task_ids with all its member_task_ids.

    Negative control: a non-coalesce train (train_id does NOT start with
    'coalesce-') that derails must NOT populate the set.
    """

    async def test_coalesce_train_derail_marks_members(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Coalesce-prefixed train derail → members marked one-strike."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_osr.db'
        es = EventStore(db_path=db_path, run_id='run-osr-test')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        # Build a GroupMergeRequest with a coalesce-prefixed train_id.
        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='m2',
            branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-m2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='coalesce-tipm-deadbeef',
            member_task_ids=['m1', 'm2'],
            tip_branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            tip_task_id='m2',
            status_check=AsyncMock(return_value={}),
            mark_member_done=AsyncMock(),
        )

        # Patch _do_train_merge to return blocked (simulating verify failure).
        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('blocked', reason='verify red')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())

            # Wait for the group future to be resolved by the verifier path.
            await asyncio.wait_for(group_future, timeout=30)

        assert worker._coalesce_derailed_task_ids == {'m1', 'm2'}, (
            f'coalesce train members must be marked one-strike after derail; '
            f'got {worker._coalesce_derailed_task_ids}'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task

    async def test_non_coalesce_train_derail_does_not_mark(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Non-coalesce-prefixed train derail → set remains empty."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_ncosr.db'
        es = EventStore(db_path=db_path, run_id='run-ncosr-test')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='nc2',
            branch=QueuedBranch.parse('task/nc2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-nc2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='train-beta-xyz',   # NOT coalesce-prefixed
            member_task_ids=['nc1', 'nc2'],
            tip_branch=QueuedBranch.parse('task/nc2', coalesce_config.git.branch_prefix),
            tip_task_id='nc2',
            status_check=AsyncMock(return_value={}),
            mark_member_done=AsyncMock(),
        )

        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('blocked', reason='verify red')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        assert worker._coalesce_derailed_task_ids == set(), (
            f'non-coalesce train derail must NOT populate one-strike set; '
            f'got {worker._coalesce_derailed_task_ids}'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task


# ─── δ Amendment: observability + robustness ─────────────────────────────────

@pytest.mark.asyncio
class TestSuppressionObservability:
    """amend(1720): exclusion gate suppresses near-train (2 candidates, 1 excluded).

    When there are exactly 2 structural candidates and the predicate excludes
    one of them, eligible drops below 2 and the pass returns False without
    forming a train.  Both candidate futures must remain unresolved; no
    train_coalesced event is emitted.

    This tests the <2-eligible return path that was previously untested.
    """

    async def test_two_candidates_one_excluded_no_train(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """2 stackable singles, 1 excluded by predicate → no train, both futures unresolved."""
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import GroupMergeRequest, SpeculativeMergeWorker

        wt1 = await _make_branch_with_file(git_ops, 'sup1', 'file_sup1.py', 'sup1 = 1\n')
        wt2 = await _make_branch_with_file(git_ops, 'sup2', 'file_sup2.py', 'sup2 = 2\n')

        db_path = tmp_path / 'es_supp.db'
        es = EventStore(db_path=db_path, run_id='run-supp-test')

        queue: asyncio.Queue = asyncio.Queue()
        # Predicate excludes sup1 — only sup2 eligible, which is < 2 → no train.
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
            merge_ready_predicate=lambda req: 'test_risky' if req.task_id == 'sup1' else None,
        )

        req1 = _make_req('sup1', 'task/sup1', wt1, coalesce_config)
        req2 = _make_req('sup2', 'task/sup2', wt2, coalesce_config)
        worker._intake.replace_lane('normal', [req1, req2])

        result = await worker._maybe_coalesce_waiting_singles()

        # pass returns False — insufficient eligible candidates
        assert result is False, (
            'pass must return False when exclusion gate drops eligible below 2'
        )

        # No train formed in the buffer
        buf = list(worker._intake.buffered('normal'))
        trains = [r for r in buf if isinstance(r, GroupMergeRequest)]
        assert len(trains) == 0, f'no train must form; found {len(trains)}'

        # Both futures remain unresolved
        assert not req1.result.done(), 'excluded req1 future must remain unresolved'
        assert not req2.result.done(), 'eligible-but-insufficient req2 future must remain unresolved'

        # No train_coalesced event emitted
        events = _events_of_type(db_path, 'train_coalesced')
        assert len(events) == 0, f'no train_coalesced event must be emitted; got {events}'


# ─── δ Amendment: design coherence — error outcome also marks one-strike ──────

@pytest.mark.asyncio
class TestOneStrikeOnErrorOutcome:
    """amend(1720): 'error' outcome on coalesce train also marks members one-strike.

    The recording trigger was changed from ``outcome.status == 'blocked'`` to
    ``outcome.status in _COALESCE_RISKY_TERMINAL_STATES`` so both 'blocked'
    (verify failure) and 'error' (infra/git error) drive the one-strike marker,
    aligning with the exclusion predicate's _COALESCE_RISKY_TERMINAL_STATES check.
    """

    async def test_error_outcome_marks_members_one_strike(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Coalesce-prefixed train derail with 'error' → members marked one-strike."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_osr_err.db'
        es = EventStore(db_path=db_path, run_id='run-osr-err-test')

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops,
            queue,
            event_store=es,
            train_callback_factory=_stub_factory(),
        )

        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='e2',
            branch=QueuedBranch.parse('task/e2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-e2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='coalesce-tipm-errtest',
            member_task_ids=['e1', 'e2'],
            tip_branch=QueuedBranch.parse('task/e2', coalesce_config.git.branch_prefix),
            tip_task_id='e2',
            status_check=AsyncMock(return_value={}),
            mark_member_done=AsyncMock(),
        )

        # Patch _do_train_merge to return 'error' (infra/git failure).
        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('error', reason='git push failed')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        assert worker._coalesce_derailed_task_ids == {'e1', 'e2'}, (
            f'coalesce train members must be marked one-strike on error derail; '
            f'got {worker._coalesce_derailed_task_ids}'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task


# ─── 1867 Step 3 ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestRedriveCoalesceMembers:
    """1867 step-3 (RED): _redrive_coalesce_members routes per-member based on is_ancestor.

    Drives the worker method directly without going through the merger loop.
    Exercises:
      (a) is_ancestor=False: merge-deferred members get (mid, False, None); in-progress skipped.
      (b) is_ancestor=True + resolve_branch_sha='tipsha': members get (mid, True, 'tipsha').
      (c) redrive_member=None → returns without raising (None-guard).
      (d) per-member exception isolation: one raise does not abort the others.
    """

    def _make_group(
        self,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
        *,
        status_check,
        redrive_member,
    ):
        """Build a minimal GroupMergeRequest with a coalesce train_id."""
        from orchestrator.merge_lane.worker import GroupMergeRequest, MergeOutcome

        future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        return GroupMergeRequest(
            task_id='m2',
            branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-m2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=future,
            train_id='coalesce-tipm-deadbeef',
            member_task_ids=['m1', 'm2', 'm3'],
            tip_branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            tip_task_id='m2',
            status_check=status_check,
            mark_member_done=AsyncMock(),
            redrive_member=redrive_member,
        )

    async def test_not_on_main_calls_redrive_for_merge_deferred_only(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """is_ancestor=False: redrive_member called for merge-deferred (m1, m2), skips in-progress (m3)."""
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        status_check = AsyncMock(return_value={
            'm1': 'merge-deferred',
            'm2': 'merge-deferred',
            'm3': 'in-progress',
        })
        redrive_member = AsyncMock()

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(git_ops, queue, train_callback_factory=_stub_factory())

        req = self._make_group(
            coalesce_config, tmp_path,
            status_check=status_check,
            redrive_member=redrive_member,
        )

        with patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=False)):
            await worker._redrive_coalesce_members(req, 'mainsha000')

        # redrive_member must be called for m1 and m2, not for m3.
        calls = redrive_member.await_args_list
        called_mids = {c.args[0] for c in calls}
        assert called_mids == {'m1', 'm2'}, (
            f'Expected redrive_member for m1+m2; got {called_mids}'
        )
        # Each should be called with (mid, False, None) since is_ancestor=False.
        for c in calls:
            assert c.args[1] is False, f'found_on_main should be False: {c}'
            assert c.args[2] is None, f'sha should be None when not on main: {c}'

        # m3 (in-progress) must NOT be called.
        assert 'm3' not in called_mids, 'm3 (in-progress) must be skipped'

    async def test_on_main_accepted_verdict_redrives_true_with_evidence_sha(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """is_ancestor=True + validate_landing_evidence ACCEPTED (task 2678):
        redrive_member is called with (mid, True, verdict.evidence_sha) — the
        helper's evidence sha, NOT the raw resolve_branch_sha return value —
        and no escalation is filed.
        """
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        status_check = AsyncMock(return_value={
            'm1': 'merge-deferred',
            'm2': 'merge-deferred',
            'm3': 'in-progress',
        })
        redrive_member = AsyncMock()
        escalation_queue = _make_escalation_queue()

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
            escalation_queue=escalation_queue,
        )

        req = self._make_group(
            coalesce_config, tmp_path,
            status_check=status_check,
            redrive_member=redrive_member,
        )

        verdict = LandingEvidenceVerdict(
            accepted=True, evidence_sha='tipsha1234', reason='ok', probe={},
        )
        with (
            patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=True)),
            patch.object(git_ops, 'resolve_branch_sha', AsyncMock(return_value='realtipsha')),
            patch(
                'orchestrator.merge_lane.member_redrive.validate_landing_evidence',
                AsyncMock(return_value=verdict),
            ) as mock_validate,
        ):
            await worker._redrive_coalesce_members(req, 'mainsha000')

        calls = redrive_member.await_args_list
        called_mids = {c.args[0] for c in calls}
        assert called_mids == {'m1', 'm2'}, (
            f'Expected redrive_member for m1+m2; got {called_mids}'
        )
        for c in calls:
            assert c.args[1] is True, f'found_on_main should be True: {c}'
            assert c.args[2] == 'tipsha1234', (
                f'sha should be verdict.evidence_sha, not raw resolve_branch_sha: {c}'
            )

        assert mock_validate.await_count == 2, (
            f'validate_landing_evidence should be awaited once per on-main member; '
            f'got {mock_validate.await_count}'
        )
        for call in mock_validate.await_args_list:
            assert call.args[0] is git_ops
            assert call.kwargs['branch_tip_sha'] == 'realtipsha'

        escalation_queue.submit.assert_not_called()

    async def test_on_main_rejected_no_citation_escalates_and_redrives_pending(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """validate_landing_evidence rejects with reason 'no_citation' (task
        2678) — this models the retired ``resolve_branch_sha(branch) or
        main_sha`` fallback path, where resolve_branch_sha returned None and
        the old code silently anchored on main_sha instead.  The member must
        NOT be redriven True; instead exactly one 'provenance_unattributed'
        escalation is filed and the member is flipped to pending via
        redrive_member(mid, False, None) so a fresh solo-merge re-attributes it.
        """
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        status_check = AsyncMock(return_value={'m1': 'merge-deferred'})
        redrive_member = AsyncMock()
        escalation_queue = _make_escalation_queue()

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
            escalation_queue=escalation_queue,
        )

        req = self._make_group(
            coalesce_config, tmp_path,
            status_check=status_check,
            redrive_member=redrive_member,
        )

        verdict = LandingEvidenceVerdict(
            accepted=False, evidence_sha=None, reason='no_citation', probe={},
        )
        with (
            patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=True)),
            patch.object(git_ops, 'resolve_branch_sha', AsyncMock(return_value=None)),
            patch(
                'orchestrator.merge_lane.member_redrive.validate_landing_evidence',
                AsyncMock(return_value=verdict),
            ),
        ):
            await worker._redrive_coalesce_members(req, 'fallback-main-sha')

        calls = redrive_member.await_args_list
        assert len(calls) == 1, f'Expected exactly 1 redrive_member call; got {len(calls)}'
        call = calls[0]
        assert call.args[0] == 'm1', f'mid mismatch: {call}'
        assert call.args[1] is False, (
            'found_on_main must NOT be True on a rejected verdict — no silent '
            'fallback anchor on main_sha'
        )
        assert call.args[2] is None, f'sha must be None when rejected: {call}'

        # Task 3116: the dedup probe is deliberately category-scoped — a bare
        # task_id matched ANY open L1, so an unrelated escalation silently
        # suppressed a provenance_unattributed filing (task-4105 blindfold).
        cast(MagicMock, escalation_queue.has_open_l1).assert_called_with(
            'm1', category='provenance_unattributed',
        )
        cast(MagicMock, escalation_queue.submit).assert_called_once()
        esc = cast(MagicMock, escalation_queue.submit).call_args[0][0]
        assert esc.category == 'provenance_unattributed'
        assert esc.task_id == 'm1'
        assert 'no_citation' in esc.detail

    async def test_on_main_rejected_effect_absent_escalates_and_redrives_pending(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """validate_landing_evidence rejects with reason 'effect_absent' (the
        task-1175 reverted-merge shape) -> escalate, redrive(mid, False, None).
        """
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        status_check = AsyncMock(return_value={'m1': 'merge-deferred'})
        redrive_member = AsyncMock()
        escalation_queue = _make_escalation_queue()

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
            escalation_queue=escalation_queue,
        )

        req = self._make_group(
            coalesce_config, tmp_path,
            status_check=status_check,
            redrive_member=redrive_member,
        )

        verdict = LandingEvidenceVerdict(
            accepted=False, evidence_sha=None, reason='effect_absent', probe={},
        )
        with (
            patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=True)),
            patch.object(git_ops, 'resolve_branch_sha', AsyncMock(return_value='realtipsha')),
            patch(
                'orchestrator.merge_lane.member_redrive.validate_landing_evidence',
                AsyncMock(return_value=verdict),
            ),
        ):
            await worker._redrive_coalesce_members(req, 'mainsha000')

        calls = redrive_member.await_args_list
        assert len(calls) == 1, f'Expected exactly 1 redrive_member call; got {len(calls)}'
        call = calls[0]
        assert call.args[0] == 'm1'
        assert call.args[1] is False
        assert call.args[2] is None

        cast(MagicMock, escalation_queue.submit).assert_called_once()
        esc = cast(MagicMock, escalation_queue.submit).call_args[0][0]
        assert esc.category == 'provenance_unattributed'
        assert esc.task_id == 'm1'
        assert 'effect_absent' in esc.detail

    async def test_none_redrive_member_returns_without_raising(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """redrive_member=None → _redrive_coalesce_members returns without raising."""
        from orchestrator.merge_lane.worker import SpeculativeMergeWorker

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(git_ops, queue, train_callback_factory=_stub_factory())

        req = self._make_group(
            coalesce_config, tmp_path,
            status_check=AsyncMock(return_value={'m1': 'merge-deferred'}),
            redrive_member=None,
        )

        # Must not raise — None-guard in the method.
        await worker._redrive_coalesce_members(req, 'mainsha000')

    async def test_per_member_exception_does_not_abort_others(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Exception in first member's re-drive does not prevent second member from being called."""
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        status_check = AsyncMock(return_value={
            'm1': 'merge-deferred',
            'm2': 'merge-deferred',
        })
        # First call raises; second should still succeed.
        redrive_member = AsyncMock(side_effect=[Exception('m1 redrive explodes'), None])

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(git_ops, queue, train_callback_factory=_stub_factory())

        future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        req = GroupMergeRequest(
            task_id='m2',
            branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-except',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=future,
            train_id='coalesce-tipm-except',
            member_task_ids=['m1', 'm2'],
            tip_branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            tip_task_id='m2',
            status_check=status_check,
            mark_member_done=AsyncMock(),
            redrive_member=redrive_member,
        )

        with patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=False)):
            # Must not raise — exception is caught per-member.
            await worker._redrive_coalesce_members(req, 'mainsha000')

        # Both members should have been attempted.
        assert redrive_member.await_count == 2, (
            f'Expected 2 calls (both members attempted); got {redrive_member.await_count}'
        )


class TestRedriveCoalesceMembersMainShaFallbackGrepGuard:
    """Source-level guard (task 2678): the silent
    ``resolve_branch_sha(branch) or main_sha`` fallback must be fully
    deleted from ``_redrive_coalesce_members``, not merely made
    unreachable — a future edit must not resurrect it as dead code.
    """

    def test_main_sha_fallback_expression_absent(self) -> None:
        content = _WORKER_SRC_PATH.read_text()
        assert 'resolve_branch_sha(branch) or main_sha' not in content, (
            'merge_lane/worker.py still contains the silent '
            '`resolve_branch_sha(branch) or main_sha` fallback expression; '
            'task 2678 replaces it with validate_landing_evidence + '
            'escalate-instead-of-stamp.'
        )


# ─── task 2677 step-11 ──────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestRedriveCoalesceMembersStaleEvidence:
    """task 2677 step-11 (RED): a done_evidence_stale rejection surfacing from
    a member's re-drive must be routed to the provenance_conflict_sink, NOT
    silently swallowed by the generic ``except Exception`` log-and-continue
    path below it — the exact gap plan.json's premises call out: 'Wrapped in
    a per-member except Exception that only logs — a stale rejection would
    be silently swallowed and re-attempted on the next derail.'

    Drives the REAL redrive_member callback (built by
    harness.build_train_callback_factory over a FakeScheduler) so the
    found_on_main branch's scheduler.mark_done call is what actually raises
    StaleEvidenceRejection, rather than a bare mocked redrive_member.
    """

    async def test_stale_rejection_files_escalation_and_leaves_member_unflipped(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ):
        """m1's found_on_main re-drive hits done_evidence_stale; m2's succeeds.

        Asserts: m1 is left un-flipped (still 'merge-deferred'), m2 still
        reaches 'done' (per-member isolation intact), exactly one pending L2
        provenance_conflict escalation is filed via the worker's sink, and
        the generic except-Exception log path is not taken for m1.
        """
        from _workflow_helpers import FakeScheduler
        from escalation.queue import EscalationQueue

        from orchestrator.harness import build_train_callback_factory
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )
        from orchestrator.provenance_conflict import ProvenanceConflictSink
        from orchestrator.scheduler import StaleEvidenceRejection

        reopen_at = '2026-07-15T00:00:00+00:00'

        sched = FakeScheduler()
        await sched.set_task_status('m1', 'merge-deferred')
        await sched.set_task_status('m2', 'merge-deferred')

        _orig_mark_done = sched.mark_done

        async def _mark_done_stale_for_m1(task_id, *, kind, sha, note=None):
            if task_id == 'm1':
                raise StaleEvidenceRejection(
                    task_id='m1',
                    evidence_commit='a' * 40,
                    evidence_committed_at='2026-07-10T00:00:00+00:00',
                    reopen_at=reopen_at,
                    agent_id='claude-recon-x',
                    raw="success=False payload={'error': 'done_evidence_stale'}",
                )
            await _orig_mark_done(task_id, kind=kind, sha=sha, note=note)

        sched.mark_done = _mark_done_stale_for_m1

        # REAL redrive_member closure — the worker itself is never patched;
        # only scheduler.mark_done is doubled (above).
        factory = build_train_callback_factory(sched)
        cbs = factory('coalesce-stale-deadbeef')

        esc_queue = EscalationQueue(tmp_path / 'esc')
        sink = ProvenanceConflictSink(escalation_queue=esc_queue)

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, train_callback_factory=_stub_factory(),
            provenance_conflict_sink=sink,
        )

        future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        req = GroupMergeRequest(
            task_id='m2',
            branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-stale',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=future,
            train_id='coalesce-stale-deadbeef',
            member_task_ids=['m1', 'm2'],
            tip_branch=QueuedBranch.parse('task/m2', coalesce_config.git.branch_prefix),
            tip_task_id='m2',
            status_check=cbs.status_check,
            mark_member_done=cbs.mark_member_done,
            redrive_member=cbs.redrive_member,
        )

        # task 2678 (frozen tip) routes the found_on_main path through
        # validate_landing_evidence; patch it to an ACCEPTED verdict so m2's
        # legitimate landing reaches done. m1's rejection is raised later,
        # from scheduler.mark_done inside redrive_member (above), independent
        # of this verdict.
        accepted_verdict = LandingEvidenceVerdict(
            accepted=True, evidence_sha='shatip', reason='ok', probe={},
        )
        with (
            patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=True)),
            patch.object(git_ops, 'resolve_branch_sha', AsyncMock(return_value='shatip')),
            patch(
                'orchestrator.merge_lane.member_redrive.validate_landing_evidence',
                AsyncMock(return_value=accepted_verdict),
            ),
            caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'),
        ):
            await worker._redrive_coalesce_members(req, 'mainsha000')

        # Per-member isolation: m2 must still be attempted and reach 'done'
        # despite m1's rejection.
        assert sched.statuses['m2'][-1] == 'done', (
            f"m2 must be marked done; got {sched.statuses.get('m2')!r}"
        )
        # m1's stale-rejected done-write must NOT flip its status.
        assert sched.statuses['m1'][-1] == 'merge-deferred', (
            f"m1 must be left un-flipped (still merge-deferred); "
            f"got {sched.statuses.get('m1')!r}"
        )

        # The generic except-Exception log path must NOT fire for the
        # StaleEvidenceRejection — only the new dedicated branch handles it.
        assert [
            record.getMessage() for record in caplog.records
            if record.levelno >= logging.ERROR and record.exc_info is not None
        ] == []

        # Exactly one pending L2 provenance_conflict escalation filed via the
        # worker's shared sink.
        pending = [
            e for e in esc_queue.get_by_task('m1', status='pending')
            if e.category == 'provenance_conflict'
        ]
        assert len(pending) == 1, f'expected exactly one pending L2, got {len(pending)}'
        assert pending[0].level == 2
        assert pending[0].severity == 'urgent'


# ─── 1867 Step 5 ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestMergerLoopRedrive:
    """1867 step-5 (RED): merger-loop wiring — _redrive_coalesce_members called on derail.

    Uses the TestOneStrikeRecording pattern: queue.put(group), worker.run(),
    await group_future.  Tests three cases:
      (a) coalesce-prefixed train + blocked → redrive_member called for each member
      (b) non-coalesce train + blocked → redrive_member NOT called
      (c) coalesce train + done → redrive_member NOT called (success path owns flips)
    """

    async def test_coalesce_derail_triggers_redrive(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(a) Coalesce-prefixed train derail (blocked) → redrive_member called per merge-deferred member."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_rd_a.db'
        es = EventStore(db_path=db_path, run_id='run-rd-a')

        redrive_member = AsyncMock()
        status_check = AsyncMock(return_value={
            'rd1': 'merge-deferred',
            'rd2': 'merge-deferred',
        })

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='rd2',
            branch=QueuedBranch.parse('task/rd2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-rd2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='coalesce-rd-deadbeef',
            member_task_ids=['rd1', 'rd2'],
            tip_branch=QueuedBranch.parse('task/rd2', coalesce_config.git.branch_prefix),
            tip_task_id='rd2',
            status_check=status_check,
            mark_member_done=AsyncMock(),
            redrive_member=redrive_member,
        )

        with (
            patch(
                'orchestrator.merge_lane.worker._do_train_merge',
                AsyncMock(return_value=MergeOutcome('blocked', reason='verify red')),
            ),
            patch.object(git_ops, 'is_ancestor', AsyncMock(return_value=False)),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        # redrive_member must be called once per merge-deferred member.
        called_mids = {c.args[0] for c in redrive_member.await_args_list}
        assert called_mids == {'rd1', 'rd2'}, (
            f'Expected redrive_member for rd1+rd2; got {called_mids}'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task

    async def test_non_coalesce_train_derail_no_redrive(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(b) Non-coalesce train derail → redrive_member NOT called."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_rd_b.db'
        es = EventStore(db_path=db_path, run_id='run-rd-b')

        redrive_member = AsyncMock()
        status_check = AsyncMock(return_value={'nc1': 'merge-deferred', 'nc2': 'merge-deferred'})

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='nc2',
            branch=QueuedBranch.parse('task/nc2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-nc2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='train-beta-xyz',   # NOT coalesce-prefixed
            member_task_ids=['nc1', 'nc2'],
            tip_branch=QueuedBranch.parse('task/nc2', coalesce_config.git.branch_prefix),
            tip_task_id='nc2',
            status_check=status_check,
            mark_member_done=AsyncMock(),
            redrive_member=redrive_member,
        )

        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('blocked', reason='verify red')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        assert redrive_member.await_count == 0, (
            f'Non-coalesce train: redrive_member must NOT be called; '
            f'got {redrive_member.await_count} calls'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task

    async def test_coalesce_train_done_no_redrive(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """(c) Coalesce train success (done) → redrive_member NOT called."""
        import contextlib

        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        db_path = tmp_path / 'es_rd_c.db'
        es = EventStore(db_path=db_path, run_id='run-rd-c')

        redrive_member = AsyncMock()
        status_check = AsyncMock(return_value={'done1': 'merge-deferred', 'done2': 'merge-deferred'})

        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=_stub_factory(),
        )

        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='done2',
            branch=QueuedBranch.parse('task/done2', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-done2',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='coalesce-rd-success',
            member_task_ids=['done1', 'done2'],
            tip_branch=QueuedBranch.parse('task/done2', coalesce_config.git.branch_prefix),
            tip_task_id='done2',
            status_check=status_check,
            mark_member_done=AsyncMock(),
            redrive_member=redrive_member,
        )

        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('done', merge_sha='abc123')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        assert redrive_member.await_count == 0, (
            f'Success path: redrive_member must NOT be called; '
            f'got {redrive_member.await_count} calls'
        )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task


# ─── 1867 Step 7 — end-to-end acceptance test ────────────────────────────────

@pytest.mark.asyncio
class TestCoalesceRedriveEndToEnd:
    """1867 step-7 (acceptance): coalesce-derail re-drive with REAL factory + FakeScheduler.

    Drives the FULL pipeline (real build_train_callback_factory, real git_ops,
    FakeScheduler) and patches only _do_train_merge to inject a 'blocked' derail.

    Asserts the task-level invariant:
      - No absorbed member remains 'merge-deferred' after a coalesce-train derail.
      - Member whose branch IS already on main → status 'done', provenance
        kind=='found_on_main'.
      - Member whose branch is NOT on main → status 'pending' (re-dispatched for
        solo merge).

    This confirms the double-landing guard and the persistent re-drive together.
    Already GREEN given steps 2/4/6.
    """

    async def test_derail_redrives_deferred_members(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """After coalesce-train derail: on-main member → done, off-main member → pending."""
        import contextlib

        from _workflow_helpers import FakeScheduler

        from orchestrator.event_store import EventStore
        from orchestrator.git_ops import _run
        from orchestrator.harness import build_train_callback_factory
        from orchestrator.merge_lane.worker import (
            GroupMergeRequest,
            MergeOutcome,
            SpeculativeMergeWorker,
        )

        # ── git setup ───────────────────────────────────────────────────────
        # 'e2e-on': landed via a real no-ff merge onto main (simulates a
        # partner coalesce member's merge already having brought this task's
        # work in — the double-landing guard's precondition). task 2678's
        # validate_landing_evidence requires an actual attributable citation
        # commit, so a bare `git branch task/e2e-on main` pointer (no
        # distinguishing commit) no longer qualifies as a genuine landing.
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/e2e-on'], cwd=git_ops.project_root)
        assert rc == 0, f'checkout task/e2e-on failed: {err}'
        (git_ops.project_root / 'e2e_on.py').write_text('on = 1\n')
        await _run(['git', 'add', 'e2e_on.py'], cwd=git_ops.project_root)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'impl(e2e-on): add on file'], cwd=git_ops.project_root,
        )
        assert rc == 0, f'e2e-on commit failed: {err}'
        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_ops.project_root)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/e2e-on', '-m', 'Merge task/e2e-on into main'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'merge task/e2e-on failed: {err}'

        # 'e2e-off': branch with a new commit, never merged → is_ancestor = False
        await _make_branch_with_file(git_ops, 'e2e-off', 'e2e_off.py', 'off = 1\n')

        # ── scheduler setup ─────────────────────────────────────────────────
        sched = FakeScheduler()
        await sched.set_task_status('e2e-on', 'merge-deferred')
        await sched.set_task_status('e2e-off', 'merge-deferred')

        # REAL factory — no mocks for scheduler writes.
        factory = build_train_callback_factory(sched)
        cbs = factory('coalesce-e2e-deadcafe')

        # ── worker setup ────────────────────────────────────────────────────
        db_path = tmp_path / 'es_e2e.db'
        es = EventStore(db_path=db_path, run_id='run-e2e')
        queue: asyncio.Queue = asyncio.Queue()
        worker = SpeculativeMergeWorker(
            git_ops, queue, event_store=es,
            train_callback_factory=lambda train_id: cbs,
        )

        # ── GroupMergeRequest wired with REAL callbacks ──────────────────────
        group_future: asyncio.Future[MergeOutcome] = asyncio.get_running_loop().create_future()
        group = GroupMergeRequest(
            task_id='e2e-off',
            branch=QueuedBranch.parse('task/e2e-off', coalesce_config.git.branch_prefix),
            worktree=tmp_path / 'wt-e2e-off',
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=coalesce_config,
            result=group_future,
            train_id='coalesce-e2e-deadcafe',
            member_task_ids=['e2e-on', 'e2e-off'],
            tip_branch=QueuedBranch.parse('task/e2e-off', coalesce_config.git.branch_prefix),
            tip_task_id='e2e-off',
            status_check=cbs.status_check,
            mark_member_done=cbs.mark_member_done,
            redrive_member=cbs.redrive_member,
        )

        # ── run through merger loop with injected derail ─────────────────────
        with patch(
            'orchestrator.merge_lane.worker._do_train_merge',
            AsyncMock(return_value=MergeOutcome('blocked', reason='verify red')),
        ):
            await queue.put(group)
            worker_task = asyncio.create_task(worker.run())
            await asyncio.wait_for(group_future, timeout=30)

        # ── assertions ───────────────────────────────────────────────────────

        # 'e2e-on': branch is on main → must be 'done' with found_on_main provenance.
        assert sched.statuses.get('e2e-on', [])[-1] == 'done', (
            f"e2e-on must be 'done' (found on main); "
            f"got statuses={sched.statuses.get('e2e-on')!r}"
        )
        on_prov = sched.provenance.get('e2e-on', {})
        assert on_prov.get('kind') == 'found_on_main', (
            f"e2e-on provenance kind must be 'found_on_main'; got {on_prov!r}"
        )

        # 'e2e-off': branch is NOT on main → must be 'pending' (re-dispatched).
        assert sched.statuses.get('e2e-off', [])[-1] == 'pending', (
            f"e2e-off must be 'pending' (re-dispatched for solo merge); "
            f"got statuses={sched.statuses.get('e2e-off')!r}"
        )

        # Neither member should remain 'merge-deferred'.
        for mid in ('e2e-on', 'e2e-off'):
            final = sched.statuses.get(mid, [])[-1] if sched.statuses.get(mid) else None
            assert final != 'merge-deferred', (
                f"member {mid!r} must not remain 'merge-deferred'; "
                f"got statuses={sched.statuses.get(mid)!r}"
            )

        await worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task


# ─── merge-train-coalesce-gate ───────────────────────────────────────────────


class _HealthyBurst(NamedTuple):
    db_path: Path
    warm_req: MergeRequest
    follower_reqs: dict[str, MergeRequest]
    mark_done_calls: list[tuple[str, str]]


async def _poll_events(db_path: Path, event_type: str, timeout: float) -> list[dict]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        events = _events_of_type(db_path, event_type)
        if events:
            return events
        await asyncio.sleep(0.05)
    return []


@contextlib.asynccontextmanager
async def _healthy_burst(
    git_ops: GitOps,
    config: OrchestratorConfig,
    tmp_path: Path,
) -> AsyncIterator[_HealthyBurst]:
    """Run a live worker through a warm-up merge followed by a four-item burst.

    Five disjoint-file branches: one warm-up single (hm0) whose verify is gated
    open, then four followers (hm1..hm4).  The followers arrive as ONE
    synchronous burst (put_nowait never yields) only once hm0 has been merged
    and handed to the verifier, so the merger takes exactly one of them and
    finds the other three still buffered while hm0's merge commit is
    unadvanced.  The body runs with the worker live and the gate released.
    """
    from orchestrator.event_store import EventStore
    from orchestrator.merge_lane.types import TrainCallbacks
    from orchestrator.merge_lane.worker import SpeculativeMergeWorker

    wt_warm = await _make_branch_with_file(
        git_ops, 'hm0', 'file_hm0.py', 'h0 = 0\n')
    follower_wts = {
        tid: await _make_branch_with_file(
            git_ops, tid, f'file_{tid}.py', f'{tid} = 1\n')
        for tid in ('hm1', 'hm2', 'hm3', 'hm4')
    }

    db_path = tmp_path / 'healthy_coalesce.db'
    es = EventStore(db_path=db_path, run_id='healthy-coalesce')

    mark_done_calls: list[tuple[str, str]] = []

    async def _mark_done(task_id: str, sha: str) -> None:
        mark_done_calls.append((task_id, sha))

    status_check = AsyncMock(return_value={
        tid: 'merge-deferred' for tid in follower_wts
    })

    def factory(train_id: str) -> TrainCallbacks:
        return TrainCallbacks(
            status_check=status_check,
            mark_member_done=AsyncMock(side_effect=_mark_done),
        )

    queue: asyncio.Queue = asyncio.Queue()
    gate_release = asyncio.Event()
    gate_entered = asyncio.Event()
    worker = SpeculativeMergeWorker(
        git_ops, queue, event_store=es, train_callback_factory=factory,
        verifier=_first_verify_gated(gate_release, gate_entered),
    )

    warm_req = _make_req('hm0', 'hm0', wt_warm, config)
    follower_reqs = {
        tid: _make_req(tid, tid, wt, config)
        for tid, wt in follower_wts.items()
    }

    # While the warm-up's verify is held, hm0's merge commit is on the
    # verifier queue and main has NOT advanced to it — the exact "merge
    # succeeded, look-ahead left speculation state behind" condition the
    # old gate read as busy.
    await queue.put(warm_req)
    async with running_merge_worker(worker):
        try:
            await wait_responsive(
                gate_entered.wait(),
                timeout=REAL_GIT_MERGE_RESULT_TIMEOUT,
                label='warm-up hm0 verify entry',
            )

            for req in follower_reqs.values():
                queue.put_nowait(req)

            # Hold the gate until a follower has actually been dequeued, so the
            # first coalesce evaluation provably happened with hm0's merge
            # commit still unadvanced.  Releasing before that could hand the
            # coalescer a settled pipeline — the sterile state every other test
            # already covers.
            deadline = asyncio.get_running_loop().time() + 60
            while asyncio.get_running_loop().time() < deadline:
                dequeued = {
                    e['task_id'] for e in _events_of_type(db_path, 'merge_dequeued')
                }
                if dequeued & set(follower_reqs):
                    break
                await asyncio.sleep(0.05)
            else:
                pytest.fail('no follower was dequeued within 60s')
        finally:
            # Release now: with speculation depth K=1 the merger blocks on the
            # speculation permit at its next look-ahead until the verifier
            # drains, so holding the gate any longer would stall the run rather
            # than test it.  Every later coalesce evaluation still carries a
            # non-None spec_base from the preceding look-ahead — which is
            # exactly the state the old is_idle() gate read as busy.  On a
            # give-up or failed poll above too, so the worker's stop never
            # meets hm0's verify still parked on the gate.
            gate_release.set()

        yield _HealthyBurst(db_path, warm_req, follower_reqs, mark_done_calls)


@pytest.mark.asyncio
@pytest.mark.timeout(360)  # a headroom widening of the earlier 300, not a summed wait bill
class TestCoalesceAfterHealthyMerge:
    """A train forms while the pipeline is HEALTHY — the regression that made
    merge trains stop forming in dark-factory between 2026-08-19 and
    2026-08-28.

    Every other end-to-end coalesce test in this file (TestEndToEndWiring) and
    in test_coalesce_integration_gate.py pre-enqueues its singles BEFORE the
    worker starts, so the pass fires on the sterile first merger iteration —
    the one state in which the old ``is_idle()`` gate was open.  That is why
    they all stayed green while production formed zero trains for eight days.

    Here the coalesce candidates arrive only once a first request has been
    merged and handed to the verifier, so the merger reaches the coalesce point
    carrying the speculation state a successful merge leaves behind
    (``spec_base`` set from the look-ahead, via either the ATTACH or the
    prefetched branch — both are pinned RED against the old gate).  The
    sequence contains no conflict, no already_merged, no abandon and no drop:
    the ``on_abort``/``on_transfer_terminal`` window-openers the coalescer had
    become accidentally keyed on are never reached, and the closing assertion
    proves it from the event store rather than by construction.
    """

    async def test_train_forms_while_a_merge_is_still_in_flight(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        from orchestrator.git_ops import _run

        async with _healthy_burst(git_ops, coalesce_config, tmp_path) as burst:
            db_path, warm_req, follower_reqs, mark_done_calls = burst
            events = await _poll_events(db_path, 'train_coalesced', timeout=120)
            assert events, (
                'no train_coalesced event: the coalescer never ran while a '
                'merge was in flight — every merge in this sequence succeeded, '
                'so there was no conflict/abandon/drop to open the gate'
            )
            coalesced_members = list(events[0]['data'].get('member_task_ids', []))
            assert len(coalesced_members) >= 2, coalesced_members
            assert set(coalesced_members) <= set(follower_reqs), coalesced_members
            assert 'hm0' not in coalesced_members, (
                'the in-flight warm-up request must not be a coalesce candidate'
            )

            for tid in coalesced_members:
                outcome = await wait_responsive(
                    follower_reqs[tid].result,
                    timeout=REAL_GIT_MERGE_RESULT_TIMEOUT,
                    label=f'{tid} absorbed-member outcome',
                )
                assert outcome.status == 'superseded', (
                    f'{tid}: absorbed member must resolve superseded, '
                    f'got {outcome.status!r}'
                )

            warm_outcome = await wait_responsive(
                warm_req.result,
                timeout=REAL_GIT_TRAIN_TIMEOUT,
                max_wall_s=REAL_GIT_TRAIN_MAX_WALL_S,
                label='warm-up hm0 landed beside the coalesced train',
            )
            assert warm_outcome.status == 'done', (
                f'warm-up merge must land cleanly; got {warm_outcome.status!r}'
            )

            # The train lands only after its members are marked done, which is
            # the last step of _do_train_merge's success path.
            merged = await _poll_events(db_path, 'train_merged', timeout=180)
            assert merged, (
                'train_coalesced but never train_merged: the train derailed. '
                'Read its train_derailed derail_reason — a predecessor that '
                'moved main under the train costs a re-verify of the rebased '
                'tip (_advance_train), not a derail'
            )

            # The train landed: every member's file is on main under one shared SHA.
            _, main_files, _ = await _run(
                ['git', 'ls-tree', '-r', '--name-only', 'main'],
                cwd=git_ops.project_root,
            )
            for tid in coalesced_members:
                assert f'file_{tid}.py' in main_files, (
                    f'file_{tid}.py must be on main after the train lands'
                )
            assert {tid for tid, _ in mark_done_calls} == set(coalesced_members)
            assert len({sha for _, sha in mark_done_calls}) == 1, mark_done_calls

            # No window-opener anywhere in the run: the coalescer did NOT ride on a
            # merge that produced no merge commit.  This is the assertion the whole
            # task exists to pin — without it a conflict slipping into the fixture
            # would silently restore the old gate's only opening.
            opener_states = {'conflict', 'already_merged', 'abandoned', 'dropped'}
            observed = {
                e['data'].get('state')
                for e in _events_of_type(db_path, 'merge_finalized')
            }
            assert not (observed & opener_states), (
                f'a merge in this sequence produced no merge commit '
                f'({observed & opener_states}) — that is the accidental gate-opener '
                f'the fix removes, so a train forming here would prove nothing'
            )
            assert not _events_of_type(db_path, 'train_derailed'), (
                'the train derailed — read its train_derailed derail_reason; a '
                'predecessor advancing main under it is re-verified, not derailed'
            )
            # And the pipeline really was speculating while all this happened —
            # i.e. the coalescer ran against a live, healthy merge chain rather
            # than a drained one.
            assert _events_of_type(db_path, 'speculative_merge'), (
                'no speculative_merge event: the pipeline never got ahead of '
                'itself, so this run does not exercise the state that kept the '
                'old gate shut'
            )


    async def test_a_deep_chain_lands_the_burst_before_any_train_forms(
        self,
        git_ops: GitOps,
        coalesce_config: OrchestratorConfig,
        tmp_path: Path,
    ):
        """Chains and trains compete for the same buffered singles.

        Under ``chain_cap>0`` the follower dispatched after hm0's verify drains
        builds a deep chain over the followers still buffered behind it, and a
        passing tip lands them all before the merger's next coalesce pass finds
        two candidates.  That is a healthy outcome, not a lost train: every
        item lands, through the chain, and no train forms.
        """
        from orchestrator.config import DepthRow, MergeDeepConfig
        from orchestrator.git_ops import _run

        deep_config = coalesce_config.model_copy(
            update={'merge_deep': MergeDeepConfig(chain_cap=6, depth_table=[DepthRow(0.0, 6)])},
        )
        async with _healthy_burst(git_ops, deep_config, tmp_path) as burst:
            all_reqs = {'hm0': burst.warm_req, **burst.follower_reqs}
            outcomes = {
                tid: await wait_responsive(
                    req.result,
                    timeout=REAL_GIT_MERGE_RESULT_TIMEOUT,
                    label=f'{tid} outcome',
                )
                for tid, req in all_reqs.items()
            }

        assert {tid: o.status for tid, o in outcomes.items()} == dict.fromkeys(
            all_reqs, 'done'), 'every burst item must land'
        for tid in ('hm2', 'hm3', 'hm4'):
            assert outcomes[tid].landed_via_chain == 1, (
                f'{tid} was buffered behind the dispatched follower, so it must '
                f'land via the chain; got {outcomes[tid].landed_via_chain!r}'
            )
        assert not _events_of_type(burst.db_path, 'train_coalesced'), (
            'a train formed over items the chain had already taken'
        )
        assert burst.mark_done_calls == []

        _, main_files, _ = await _run(
            ['git', 'ls-tree', '-r', '--name-only', 'main'],
            cwd=git_ops.project_root,
        )
        for tid in all_reqs:
            assert f'file_{tid}.py' in main_files, tid

@pytest.mark.asyncio
class TestAwaitUnadvancedPredecessor:
    """``SpeculativeMergeWorker._await_unadvanced_predecessor`` — the
    dequeue-time interlock that keeps a train off a main that is about to move.

    Directly measured before it existed: with a coalesced train dequeued while
    a single's merge commit was still unadvanced, ``advance_main`` returned
    ``cas_failed`` (``expected a8cae774 … is at e5119fa0``) and the train
    derailed, throwing away a full train verify and re-driving every member to
    a solo merge.  ``advance_main``'s ``max_attempts`` loop does NOT cover this
    — it only rebases to a descendant; the compare-and-swap itself is one-shot.
    """

    async def test_no_wait_when_nothing_is_outstanding(
        self, tmp_path: Path,
    ) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, _make_config(tmp_path))

        assert worker._last_merged_request is None
        assert await worker._await_unadvanced_predecessor('train-x') is False

    async def test_no_wait_when_predecessor_already_finalized(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.merge_lane.worker import MergeOutcome

        config = _make_config(tmp_path)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, config)
        pred = _make_single_req('pred', config=config)
        pred.result.set_result(MergeOutcome('done'))
        worker._last_merged_request = pred

        assert await worker._await_unadvanced_predecessor('train-x') is False

    async def test_waits_until_the_predecessor_finalizes(
        self, tmp_path: Path,
    ) -> None:
        """The interlock blocks while the predecessor's merge commit is
        unadvanced, and releases as soon as its Future resolves — no polling
        of git, no timeout in the happy path.
        """
        from orchestrator.merge_lane.worker import MergeOutcome

        config = _make_config(tmp_path)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, config)
        pred = _make_single_req('pred', config=config)
        worker._last_merged_request = pred

        waiter = asyncio.ensure_future(
            worker._await_unadvanced_predecessor('train-x'))
        # Still parked: the predecessor has not finalized.
        await asyncio.sleep(0.15)
        assert not waiter.done(), (
            'the train must not start while the predecessor is unadvanced'
        )

        pred.result.set_result(MergeOutcome('done'))

        assert await asyncio.wait_for(waiter, timeout=5) is True

    async def test_timeout_degrades_to_proceeding_rather_than_hanging(
        self, tmp_path: Path,
    ) -> None:
        """Fail-safe: an interlock that could hang the merger forever would be
        worse than the derail it prevents, so an expired wait proceeds (and is
        logged) instead of blocking.

        Driven through the REAL timeout arithmetic — the config's real verify
        budget and the real settle slack — because the deadline is measured
        against the worker's clock, and that clock is the test's.  The proof
        that the wait really ran to its deadline rather than falling out early
        is the clock's own record of what it was asked to sleep.

        The interlock polls toward that real deadline ~38,400 times, so each
        poll must be a bare yield (``sleep_cap=0.0``).
        """
        config = _make_config(tmp_path)
        queue: asyncio.Queue = asyncio.Queue()
        clock = FakeClock(sleep_cap=0.0)
        worker = _make_worker(queue, config, clock=clock)
        pred = _make_single_req('pred', config=config)
        worker._last_merged_request = pred

        assert await worker._await_unadvanced_predecessor('train-x') is True

        assert sum(clock.sleeps) >= config.verify_command_timeout_secs, (
            'the interlock must poll all the way to its deadline before '
            f'proceeding; the clock was asked to sleep {clock.sleeps!r}'
        )
        assert not pred.result.done(), (
            'the interlock must never resolve or cancel the predecessor Future'
        )

    async def test_stop_releases_a_parked_train(self, tmp_path: Path) -> None:
        """``stop()`` clears ``_running``; the wait must notice rather than
        holding the merger past shutdown.
        """
        config = _make_config(tmp_path)
        queue: asyncio.Queue = asyncio.Queue()
        worker = _make_worker(queue, config)
        pred = _make_single_req('pred', config=config)
        worker._last_merged_request = pred
        worker._running = True

        waiter = asyncio.ensure_future(
            worker._await_unadvanced_predecessor('train-x'))
        await asyncio.sleep(0.15)
        assert not waiter.done()

        worker._running = False

        assert await asyncio.wait_for(waiter, timeout=5) is True
