"""Deep merge-ahead δ — prefix landing on tip pass, the in-order CAS walk (task 3186).

PRD: ``plans/deep-merge-ahead-prd.md`` task δ (Phase 2 vertical slice).
Capability sidecar: ``plans/deep-merge-ahead-prd.capability-manifest.yaml``.

δ is the ONLY place adoption may ever be introduced.  γ (task 3185) built the
chain, redirected the verify onto its TIP, and recorded the verdict into the
halving state machine — but deliberately landed nothing, exiting BOTH arms
through ``_requeue_request`` (merge_queue.py:18603-18663, "THE NON-ADOPTING
EXIT").  δ replaces ONLY the tip-PASS arm with the in-order CAS walk over
``chain.links``, reusing ``_finalize_inflight``'s existing terminal trio
(``_journal_landed_then_advance`` + ``_finalize_advanced_merge`` +
``_resolve_or_drop_abandoned``) once per link.

The two soundness fences γ installed that δ must NOT relax:
  * The chain-arm ``except Exception`` branch stays non-adopting
    (merge_queue.py:18623) — a tip verdict proves the cumulative TREE, so a
    green tip licenses landing every prefix member (each is a verified subset),
    while an infra ERROR proves nothing about anyone.
  * A chain-landed link never acquired a ``SpecPermit`` or a ``CapPermit``, so
    the walk must retire it WITHOUT calling ``PermitLedger.release`` — which
    raises ``AssertionError`` on a non-live token
    (merge_speculation_controller.py:213-239) and would break the structural
    identity ``slot_available + len(live) == depth``.

Step → coverage map:
  step-01 RED — ``landed_via_chain`` reaches the ``merge_finalized`` payload
  step-03 RED — the tip-pass ADOPTION signal out of ``_run_inflight_verify``
  step-05 RED — the in-order CAS walk over ``entry.chain.links``
  step-07 RED — stale-CAS abort (PRD decision #9) + 3003 DEFER inheritance
  step-09 RED — head-verify cancellation with a clean verify-lease release
  step-11 RED — conservation: the walk consumes no per-item speculation permits
  step-13 RED — δ end to end (landing walk, tip fail, kill switch, hot reload)
  step-15 RED — a head whose outcome was already DELIVERED is not δ's to retract
  step-17 RED — the adopted head lands from its POST-verify worktree
  step-19 RED — `on_merge_landed` reports the PREDECESSOR as base_sha
  step-21 RED — `cancel-verify` clears the SHARED holder key only on identity

Harness notes (see plan pre-1; conventions cloned from
test_merge_queue_deep_dispatch.py:1-36):
  * ``orchestrator/pyproject.toml`` does NOT set ``asyncio_mode`` → pytest-asyncio
    runs STRICT, so ``@pytest.mark.asyncio`` is required on async test classes.
  * That same config turns "marked with @pytest.mark.asyncio but not an async
    function" into an ERROR — never put a sync ``test_*`` inside a marked class.
    Sync tests live in their OWN unmarked class.
  * The ambient per-test timeout is ``[tool.pytest.ini_options].timeout`` in
    ``orchestrator/pyproject.toml``, mirrored as
    ``_orch_helpers.PYPROJECT_DEFAULT_TIMEOUT`` -- **540s** as this is written,
    having moved 60 -> 300 -> 540 in five days.  READ THE CONSTANT, not this
    number: the bare literal that used to stand here said 60 and was two raises
    stale by the time anyone noticed.
  * Every class here doing real-git worktree/merge work overrides it with
    ``@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)``, sized from this
    module's MEASURED git-spawn cost (task 5582).
  * The shared scene layer (repo fixtures, builders, git helpers, spies,
    permit census, durable-tier readers) is imported by bare module name from
    ``_merge_deep_scene.py``, the flat-helper convention
    ``_merge_queue_harness.py`` documents.  test_merge_deep_scene_dedup.py
    guards the single-sourcing.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path

import pytest
from _merge_deep_scene import (
    StackedFrontier,
    _abort_hook_at,
    _canary_predicate_items_per,
    _CapturingEventStore,
    _create_branch_editing,
    _drain_residue,
    _ephemeral_merge_wt,
    _events_for_task,
    _local_lease,
    _make_config,
    _make_git_ops,
    _make_item,
    _make_req,
    _make_spec_git_config,
    _merge_commit_off_main,
    _merge_commit_onto,
    _permit_census,
    _placed_facts,
    _record_inflight_verifies,
    _rev_parse,
    _shared_txt_with,
    _spy_advance_main,
    _spy_chain_lane_release,
    _verify_row,
    place_and_build,
)
from _merge_deep_scene import git_repo as git_repo
from _merge_lane_census import (
    ALL_LANES,
    lanes_by_task,
    queued_in_lane,
    queued_request_ids,
)
from _merge_lane_fakes import (
    FakeVerifier,
    VerifyScript,
    fails,
    hangs_until,
    passes,
    raises,
)
from _merge_queue_harness import finalize_through_gate

# task 5582: the nine real-git classes below are ALL sized by measurement. The
# spawn census, the bounded-wait term, the rounding and the three ceilings it
# sits under are in DEEP_LANDING_SCENE_TEST_TIMEOUT's comment in
# _orch_helpers.py -- stated once there rather than nine times at the markers.
# The two wait ceilings come from there too, and not from a literal at the
# call site, because the term is their SUM: raising one here must move the
# timeout derived from it, which it can only do if there is one home for the
# figure.
from _orch_helpers import (
    DEEP_LANDING_ADOPT_WAIT_SECS,
    DEEP_LANDING_PARK_WAIT_SECS,
    DEEP_LANDING_SCENE_BUDGET,
    DEEP_LANDING_SCENE_TEST_TIMEOUT,
    count_git_spawns,
    spawn_budget_violation,
)

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import PERSISTENT_MERGE_WORKTREE_NAME, GitOps, _run
from orchestrator.merge_lane import MergeLane
from orchestrator.merge_lane import worker as merge_queue
from orchestrator.merge_lane.intake import enqueue_merge_request
from orchestrator.merge_lane.landed_outbox import LandedOutbox
from orchestrator.merge_lane.queue_store import MergeQueueStore, recover_pending_merges
from orchestrator.merge_lane.tip_relation import select_recovery_winner
from orchestrator.merge_lane.types import (
    NO_DEEP_PLACEMENT,
    MergeOutcome,
    MergeResult,
    RealMergeItem,
    TerminalOutcomeRetention,
)
from orchestrator.merge_lane.vouching_verdict import Vouch, VouchingVerdict
from orchestrator.merge_lane.worker import MergeRequest, SpeculativeMergeWorker

pytestmark = pytest.mark.medium

# ── spawn budget (task 5582) ─────────────────────────────────────────────────


@pytest.fixture
def _within_spawn_budget(request, monkeypatch):
    """Fail if this test costs more real git than its class's marker is sized for.

    WHY THE MARKER NEEDS A GUARD AT ALL -- and why the budget rather than a
    comment is what keeps it honest -- is argued once, at
    ``_orch_helpers.py::DEEP_LANDING_SCENE_TEST_TIMEOUT``.  Not restated here:
    prose copies of a derivation are what drift.  This docstring covers only
    what is local to the fixture and stated nowhere else.

    ONE definition and NOT autouse, opted into per class by
    ``@pytest.mark.usefixtures``.  An autouse fixture at module scope would
    reach every class in the file, including ``TestLandedViaChainCarrier`` and
    ``TestRemoteCancelClearsTheHolderRendezvous`` -- both measured at ZERO git
    spawns, so both would hit the verdict's blind-seam branch and fail by
    construction.  Nine copies in nine class bodies is the other way to dodge
    that, and a flat SPOT violation in a file already this long.  The opt-in
    is visible on each class, and
    test_spawn_budget_guard.py::TestDeepLandingModuleMarkers pins
    the marker/fixture pairing in BOTH directions.

    A WIRE between two shared parts and nothing else: ``count_git_spawns``
    is the instrument and ``spawn_budget_violation`` the verdict, both in
    _orch_helpers.py, both also used by this file's counterpart in
    test_merge_queue_deep_integration_gate.py.  Which seams are counted, and
    why both of them, is stated once at ``count_git_spawns``; a copy of that
    instrument here is what would let the two budgets drift apart.
    """
    spawns = count_git_spawns(monkeypatch)
    yield
    violation = spawn_budget_violation(
        spawns(), request.node.nodeid, budget=DEEP_LANDING_SCENE_BUDGET,
    )
    assert violation is None, violation

# ── worker / verifier helpers ────────────────────────────────────────────────


class _ParkOnceVerifier(FakeVerifier):
    """The verify port, parking the first verify of each task id in *park*.

    A parked verify is a live head whose verify never returns while the slot
    verifies the chain tip -- the only way to exercise a head that has already
    been WARM-SWAPPED but has no verdict.  *parked*, when given, is set on the
    parked call's arrival, so a test waits for the swap rather than sleeping
    for it.  The park is ONE-SHOT per task id: a later verify for the same task
    (the post-rebase gate, say) must return, or the CAS retry loop this module
    exercises hangs.
    """

    def __init__(
        self, park: Collection[str] = (), parked: asyncio.Event | None = None,
    ) -> None:
        super().__init__()
        self._park_pending = set(park)
        self._parked = parked

    def next_script(self, task_id: str | None) -> VerifyScript:
        if task_id in self._park_pending:
            self._park_pending.discard(task_id)
            # A release nobody sets: δ's teardown cancels the parked verify.
            return hangs_until(asyncio.Event(), entered=self._parked)
        return super().next_script(task_id)


def _red_tip() -> VerifyScript:
    return fails(category='', summary='tip is red')


def _tip_verdict(green: bool) -> VerifyScript:
    return passes() if green else _red_tip()


def _make_worker(
    git_ops: GitOps,
    *,
    verifier: FakeVerifier | None = None,
    event_store: EventStore | None = None,
    queue: asyncio.Queue | None = None,
) -> SpeculativeMergeWorker:
    """Build a bare MergeLane for unit tests (no harness wiring).

    The verify port is a fake by DEFAULT, so no scene in this module can reach
    a real verify even if it forgets to script one.  *queue* and *event_store*
    are the test's own: holding them is what lets a scene enqueue through the
    real ``enqueue_merge_request`` chokepoint and read the events the lane
    published, without reaching into the worker for either.
    """
    return MergeLane(
        git_ops,
        asyncio.Queue() if queue is None else queue,
        event_store=event_store,
        verifier=FakeVerifier() if verifier is None else verifier,
    )


# ── public observation helpers (the lane's own snapshot()) ───────────────────


def _entries(worker: SpeculativeMergeWorker) -> list[dict]:
    """The lane's public per-item census — ``snapshot()['entries']``."""
    return worker.snapshot()['entries']


def _state_of(worker: SpeculativeMergeWorker, request_id: str) -> str | None:
    """*request_id*'s public pipeline state, or None once it has retired.

    The wire strings are ``snapshot()``'s, not the registry's: LANE_BUFFERED
    and QUEUED both report ``'queued'`` (merge_queue.py::_REGISTRY_STATE_TO_WIRE),
    and a TERMINAL — or never-registered — request is simply absent.
    """
    for e in _entries(worker):
        if e['request_id'] == request_id:
            return e['state']
    return None


# ── quiescence oracle ────────────────────────────────────────────────────────


def _assert_quiescent(
    worker: SpeculativeMergeWorker,
    main_sha: str,
    requests: list[MergeRequest],
) -> None:
    """Assert the 6-surface QUIESCENCE contract holds for *worker*.

    Called after each δ scenario — full landing, partial stale-CAS landing, and
    tip fail alike — to confirm the pipeline returned to a clean resting state
    with no leaked permits, worktrees, ledger entries, unresolved Futures, or
    registry residue:

      (a) every request in *requests* has resolved (done or cancelled) — no
          dangling in-flight work left over from the scenario.
      (b) worker.speculation_accounting_violations() == [] — I4 permit/cap
          conservation holds.  Requires *worker* to still be ``_running``
          (both accounting methods short-circuit to [] when not running —
          see their docstrings — so a stopped worker would make this
          assertion vacuous, not meaningful).
      (c) worker.worktree_ledger_violations() == [] — I6 on-disk
          ``_merge-*`` worktree ledger is fully accounted for.  Also
          requires a running worker (same short-circuit).
      (d) the request-liveness ledger is empty AFTER sweeping resolved
          entries.  Resolution is detected PASSIVELY — RequestLedger has no
          on-resolve hook, so a resolved request stays armed until
          ``sweep_resolved()`` runs; calling it here before ``is_empty()``
          is required, not optional.
      (e) worker.two_layer_invariants(main_sha) == [] — *main_sha* MUST be a
          REAL sha, never 'unknown': the base-chain (INV-3) sub-check is
          silently skipped for the 'unknown' sentinel, which would make this
          assertion pass vacuously rather than meaningfully.
      (f) worker.snapshot()['entries'] == [] — the lane's public census is
          empty: every request_id has left both the containers and the
          ItemLifecycle registry (snapshot's own non-terminal section is
          registry-sourced), so no leak survives quiescence.  Placed after
          the request-ledger sweep (d) so it samples a truly-drained
          pipeline.

    Kept local rather than shared: surface (f) reads the lane's public
    snapshot census, and the invariant gate's oracle is a different
    five-surface MergeLane body (task 5030), so there is no single body to
    share.
    """
    for req in requests:
        assert req.result.done() or req.result.cancelled(), (
            f'Expected request {req.request_id!r} (task {req.task_id!r}) to '
            f'have resolved (done or cancelled) at quiescence, but it is '
            f'still pending'
        )

    spec_violations = worker.speculation_accounting_violations()
    assert spec_violations == [], (
        f'speculation_accounting_violations() non-empty at quiescence: {spec_violations!r}'
    )

    wt_violations = worker.worktree_ledger_violations()
    assert wt_violations == [], (
        f'worktree_ledger_violations() non-empty at quiescence: {wt_violations!r}'
    )

    # Resolution is passive — sweep before asserting emptiness (see
    # RequestLedger.sweep_resolved's docstring).
    worker._request_ledger.sweep_resolved()
    assert worker._request_ledger.is_empty(), (
        f'request-liveness ledger non-empty at quiescence: '
        f'{worker._request_ledger.open_request_ids()!r}'
    )

    assert main_sha and main_sha != 'unknown', (
        f'_assert_quiescent requires a REAL main_sha, got {main_sha!r}'
    )
    tli_violations = worker.two_layer_invariants(main_sha)
    assert tli_violations == [], (
        f'two_layer_invariants({main_sha!r}) non-empty at quiescence: {tli_violations!r}'
    )

    pipeline = _entries(worker)
    assert pipeline == [], (
        'lane pipeline non-empty at quiescence: '
        f'{[(e["task_id"], e["state"]) for e in pipeline]!r}'
    )


# ═══════════════════════════════════════════════════════════════════════════
# step-01: RED — `landed_via_chain` reaches the merge_finalized payload
#
# The carrier, before anything populates it.  `merge_finalized` has exactly ONE
# emit site (merge_queue.py:4763-4777, the `_on_finalized` done-callback that
# `enqueue_merge_request` registers at :4785) and `EventStore.emit` applies no
# schema validation — it just json.dumps()es the dict — so the ONLY thing that
# can carry a new field to η1's predicate is a new field on `MergeOutcome`
# threaded into that payload, following the `superseded_by`/`dedupe_fingerprint`
# /`disposition` optional-metadata precedent (merge_types.py:920).
# ═══════════════════════════════════════════════════════════════════════════


def _event_rows(db_path: Path, event_type: str) -> list[dict]:
    """Return every *event_type* row's parsed ``data`` dict, in order.

    Reads the durable tier through real sqlite (the idiom at
    test_merge_queue.py:7588-7605) rather than a capturing fake, because a
    field only reaches η1 if it survives ``json.dumps`` into the ``data``
    column — a fake that records the dict by reference would pass even for a
    value the real emit path drops or cannot serialise.
    """
    import json
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            'SELECT data FROM events WHERE event_type = ? ORDER BY rowid',
            (event_type,),
        ).fetchall()
    finally:
        conn.close()
    return [json.loads(r[0]) for r in rows]


def _finalized_rows(db_path: Path) -> list[dict]:
    """Every ``merge_finalized`` row's ``data``, in order."""
    return _event_rows(db_path, 'merge_finalized')


@pytest.mark.asyncio
class TestLandedViaChainCarrier:
    """``MergeOutcome.landed_via_chain`` → the ``merge_finalized`` payload."""

    def _config(self, tmp_path: Path) -> OrchestratorConfig:
        return _make_config(tmp_path, chain_cap=6)

    async def test_merge_outcome_defaults_landed_via_chain_to_none(
        self, tmp_path: Path,
    ) -> None:
        """(a) The field exists, defaults to None, and accepts an int.

        Defaulted-to-None is what keeps every EXISTING ``MergeOutcome(...)``
        construction in the tree untouched — the same shape ``superseded_by``
        (merge_types.py:949) and ``disposition`` (:955) use.
        """
        from orchestrator.merge_lane.types import MergeOutcome

        assert MergeOutcome(status='done').landed_via_chain is None
        assert MergeOutcome(status='done', landed_via_chain=1).landed_via_chain == 1

    async def test_chain_landing_puts_the_key_in_the_finalized_payload(
        self, tmp_path: Path,
    ) -> None:
        """(b) A landed_via_chain outcome reaches the durable payload."""
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.intake import enqueue_merge_request
        from orchestrator.merge_lane.types import MergeOutcome

        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-delta-step1')
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('101', '101', config, tmp_path)

        await enqueue_merge_request(queue, req, event_store)
        req.result.set_result(
            MergeOutcome(status='done', merge_sha='abc123', landed_via_chain=1),
        )
        await asyncio.sleep(0)  # yield so the done-callback runs

        rows = _finalized_rows(db_path)
        assert len(rows) == 1
        assert rows[0]['landed_via_chain'] == 1
        assert rows[0]['state'] == 'done'
        assert rows[0]['merge_sha'] == 'abc123'

    async def test_ordinary_landing_is_dropped_by_the_canary_filter(
        self, tmp_path: Path,
    ) -> None:
        """(c) A non-chain landing leaves the key absent-or-None.

        This is the "iff landed by a chain walk" half of the PRD contract, and
        it is asserted THROUGH the shipped predicate's own filter rather than
        against the raw payload: η1 keeps a row only when
        ``isinstance(d.get('landed_via_chain'), int) and >= 1``, so an ordinary
        sequential landing must fall out of that filter — otherwise every
        non-deep merge would inflate ``items_per`` and the deploy signal would
        read a chain that never happened.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.intake import enqueue_merge_request
        from orchestrator.merge_lane.types import MergeOutcome

        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-delta-step1-plain')
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('102', '102', config, tmp_path)

        await enqueue_merge_request(queue, req, event_store)
        req.result.set_result(MergeOutcome(status='done', merge_sha='def456'))
        await asyncio.sleep(0)

        rows = _finalized_rows(db_path)
        assert len(rows) == 1
        assert rows[0].get('landed_via_chain') is None

        # Through the shipped filter: one deep verify, zero chain-landed items.
        items_per = _canary_predicate_items_per(
            [{'chain_items': 3, 'passed': True}], rows,
        )
        assert items_per == 0.0

    async def test_preexisting_payload_keys_are_unchanged(
        self, tmp_path: Path,
    ) -> None:
        """(d) The eight pre-existing keys keep their names and values.

        Adding a key to the single emit site must not rename, drop or reorder
        what is already there: every existing `merge_finalized` reader (the
        dashboard, the reconciler, η1's own `state`/`merge_sha` reads) keys off
        these names.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.intake import enqueue_merge_request
        from orchestrator.merge_lane.types import MergeOutcome

        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-delta-step1-keys')
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('103', '103', config, tmp_path)

        await enqueue_merge_request(queue, req, event_store)
        req.result.set_result(MergeOutcome(
            status='blocked', reason='nope', merge_sha=None,
            superseded_by='req-xyz',
        ))
        await asyncio.sleep(0)

        rows = _finalized_rows(db_path)
        assert len(rows) == 1
        assert set(rows[0]) == {
            'request_id', 'branch', 'state', 'snapshot_tip', 'merge_sha',
            'superseded_by', 'generation', 'reason', 'landed_via_chain', 'lane',
            'absorbed_request_ids', 'queue_to_land_secs',
            'vouching_request_id', 'vouching_merge_sha', 'vouching_host',
        }
        assert rows[0]['absorbed_request_ids'] == []
        assert rows[0]['request_id'] == req.request_id
        assert rows[0]['branch'] == '103'
        assert rows[0]['state'] == 'blocked'
        assert rows[0]['snapshot_tip'] == req.snapshot_tip
        assert rows[0]['merge_sha'] is None
        assert rows[0]['superseded_by'] == 'req-xyz'
        assert rows[0]['generation'] == req.generation
        assert rows[0]['reason'] == 'nope'

    async def test_terminal_outcome_record_mirrors_the_payload(
        self, tmp_path: Path,
    ) -> None:
        """The hot tier stays in lockstep with the durable tier.

        ``TerminalOutcomeRecord`` (merge_types.py:146) is the in-memory mirror
        of exactly the payload the emit site writes, and the ring is documented
        as LOSSLESS on eviction precisely because an evicted id falls through to
        the `merge_finalized` row.  A hot-tier record missing a field the
        durable row carries would silently break that equivalence, so the new
        field rides both or neither.
        """
        from orchestrator.event_store import EventStore
        from orchestrator.merge_lane.intake import enqueue_merge_request
        from orchestrator.merge_lane.types import MergeOutcome, TerminalOutcomeRetention

        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-delta-step1-ring')
        retention = TerminalOutcomeRetention()
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('104', '104', config, tmp_path)

        await enqueue_merge_request(
            queue, req, event_store, retention=retention,
        )
        req.result.set_result(
            MergeOutcome(status='done', merge_sha='cafe01', landed_via_chain=1),
        )
        await asyncio.sleep(0)

        record = retention.get(req.request_id)
        assert record is not None
        assert record.landed_via_chain == 1

    async def test_a_landing_on_another_verdict_names_it_in_both_tiers(
        self, tmp_path: Path,
    ) -> None:
        """Task 7810: whose verify a request landed on reaches the durable row
        and the retention ring alike."""
        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-7810-vouched')
        retention = TerminalOutcomeRetention()
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('105', '105', config, tmp_path)
        verdict = VouchingVerdict(request_id='mr-tip', merge_sha='tipsha', host='laptop')

        await enqueue_merge_request(queue, req, event_store, retention=retention)
        req.result.set_result(
            MergeOutcome(status='done', merge_sha='abc123', landed_via_chain=1).landed_on(verdict),
        )
        await asyncio.sleep(0)

        rows = _finalized_rows(db_path)
        assert len(rows) == 1
        assert (
            rows[0]['vouching_request_id'],
            rows[0]['vouching_merge_sha'],
            rows[0]['vouching_host'],
        ) == ('mr-tip', 'tipsha', 'laptop')
        record = retention.get(req.request_id)
        assert record is not None
        assert record.vouched_by == verdict

    async def test_a_landing_on_its_own_verify_carries_null_vouching_keys(
        self, tmp_path: Path,
    ) -> None:
        config = self._config(tmp_path)
        db_path = tmp_path / 'runs.db'
        event_store = EventStore(db_path, 'run-7810-own')
        queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
        req = _make_req('106', '106', config, tmp_path)

        await enqueue_merge_request(queue, req, event_store)
        req.result.set_result(MergeOutcome(status='done', merge_sha='def456'))
        await asyncio.sleep(0)

        rows = _finalized_rows(db_path)
        assert len(rows) == 1
        vouching = {k: v for k, v in rows[0].items() if k.startswith('vouching_')}
        assert vouching == {
            'vouching_request_id': None, 'vouching_merge_sha': None, 'vouching_host': None,
        }

    async def test_landing_on_no_verdict_leaves_the_outcome_unchanged(self) -> None:
        outcome = MergeOutcome(status='done', merge_sha='abc123', landed_via_chain=1)

        assert outcome.landed_on(None) == outcome
        assert outcome.landed_on(None).vouched_by is None


# ═══════════════════════════════════════════════════════════════════════════
# step-03: RED — the tip-pass ADOPTION signal out of `_run_inflight_verify`
#
# γ's "THE NON-ADOPTING EXIT" (merge_queue.py:18603-18663) sends BOTH arms
# through `_requeue_request` + the REQUEUED sentinel.  δ replaces ONLY the PASS
# arm: the tip's verdict is about the CUMULATIVE tree, which is a verified
# SUPERSET of every prefix member, so a green tip licenses landing the whole
# prefix — while a tip FAIL (which proves nothing about any individual member)
# and a chain-arm EXCEPTION (which proves nothing about anyone at all) both
# stay exactly as γ shipped them.  That asymmetry is the whole of δ's licence,
# and merge_queue.py:18623 states it in as many words.
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestTipPassAdoptionSignal:
    """The adopting exit: a PASS-shaped result the finalize half can walk."""

    async def _scene(
        self, git_repo: Path, monkeypatch, *, verdict: VerifyScript | None = None,
    ):
        """Drive one deep tip verify and return the scene.

        Mirrors γ's `TestDeepTipVerifyNeverAdopts._fixture` so the two modules'
        claims are about the SAME scene and the narrowing in that class can be
        read against this one.  ``advance_main`` is left un-spied here: this
        class is about the SIGNAL `_run_inflight_verify` returns, not about
        what the finalize half then does with it (step-05 owns that).
        """
        git_ops = _make_git_ops(git_repo, size=2)
        config = _make_config(git_repo, chain_cap=6)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        for tid, fn in (('102', 'b.txt'), ('103', 'c.txt')):
            await _create_branch_editing(git_repo, f'task/{tid}', fn, f'edit-{tid}\n')
        head = await _merge_commit_off_main(git_repo, 'task/101', '101')
        store = _CapturingEventStore()
        worker = _make_worker(
            git_ops, event_store=store,
            verifier=FakeVerifier(default=verdict),
        )
        queued = [_make_req(tid, tid, config, git_repo) for tid in ('102', '103')]
        worker._intake.replace_lane('normal', queued)
        item = _make_item(
            _make_req('101', '101', config, git_repo), head,
            _ephemeral_merge_wt(git_ops, 'adopt'),
        )
        chain = (await place_and_build(worker, item)).chain
        assert chain is not None and len(chain.links) == 2

        releases = _spy_chain_lane_release(monkeypatch)

        res = await worker.verify_dispatch.run_inflight_verify(item, _local_lease(), chain=chain)
        return git_ops, worker, item, chain, res, store, queued, releases

    async def test_tip_pass_returns_an_adopting_result(
        self, git_repo: Path, monkeypatch,
    ):
        """(a) PASS-shaped, not REQUEUED — and the request is NOT re-queued.

        `_finalize_inflight` routes on exactly two things: the sentinel (checked
        ABOVE the VERIFYING -> FINALIZING hop) and `vr.outcome`.  An adopting
        exit must therefore present as an ordinary pass — `outcome is None` AND
        `status is None` — or the walk's own arm is unreachable.

        The negative half matters just as much: a request that is BOTH queued
        and landed is the double-land hazard `_requeue_request`'s three effects
        exist to make impossible.  So the queue must stay empty and the
        request-liveness ledger must show no requeue.
        """
        _g, worker, item, _chain, res, _store, _q, _rel = await self._scene(
            git_repo, monkeypatch,
        )

        assert res.outcome is None, 'a green tip renders no failure outcome'
        assert res.status is None, (
            'the REQUEUED sentinel is checked above the FINALIZING hop, so an '
            'adopting exit must not carry it'
        )
        assert res.merge_wt is not None, (
            "_finalize_inflight's PASS arm asserts merge_wt is not None and "
            'threads it into advance_main'
        )
        assert queued_request_ids(worker, ALL_LANES) == [r.request_id for r in _q], (
            'an adopted item is not re-queued: the two buffered followers are '
            'still the whole queue'
        )
        assert not item.request.result.done(), (
            'the verify half never resolves the future — the finalize half does'
        )

    async def test_the_adopting_result_never_carries_the_chain_lane(
        self, git_repo: Path, monkeypatch,
    ):
        """The lane is already RELEASED by the time the finalize half runs.

        merge_types.py:1458-1464 states it for `InflightEntry.chain`, and it is
        equally true of the result: `_release_chain_lane()` fires in
        `_run_inflight_verify`'s own `finally`, so handing the lane onward would
        give `_finalize_inflight` a POOL-OWNED path it would then dispose a
        second time — permanently losing a `_spec-` slot, the exact hazard
        `_release_or_cleanup`'s "WHICH ONE DO I CALL?" rule warns about.
        """
        _g, _w, _item, chain, res, _store, _q, _rel = await self._scene(
            git_repo, monkeypatch,
        )

        assert res.merge_wt != chain.lane
        assert res.spec_warm is False, (
            'a non-lane worktree must not be routed as a warm _spec- lane'
        )

    async def test_the_chain_lane_is_released_exactly_once_on_the_adopting_exit(
        self, git_repo: Path, monkeypatch,
    ):
        """(e) δ adds a FOURTH exit to the three γ shipped; the latch still holds.

        ChainResult's "Lane ownership" contract is exactly-once, and putting
        the release in the `finally` is what makes "every exit" structural.  An
        adopting exit that skipped it would strand the lane checked out
        forever; one that doubled it would hand the same slot to two builders.
        """
        git_ops, _w, _item, chain, _res, _store, _q, releases = await self._scene(
            git_repo, monkeypatch,
        )

        assert len(releases) == 1
        assert releases[0][0] == chain.lane
        from orchestrator.warm_lane_pool import LaneState

        pool = git_ops.spec_warm_lane_pool
        assert pool is not None
        assert all(st is LaneState.FREE for st in pool._lanes.values()), (
            'the lane must genuinely be back in the pool, not merely counted'
        )

    async def test_tip_pass_still_feeds_the_chain_policy(
        self, tmp_path: Path, git_repo: Path, monkeypatch,
    ):
        """(b) A green tip folds one pass over the BUILT chain, adoption or not.

        Adoption must not disturb that feed, or a green deep round would stop
        raising the pass estimate.  Read off the next dispatch's reason: over
        a window of one failed lone verdict, a green 3-item tip leaves a pass
        rate of 1/2 over a mean depth of 2.  One item folded for the chain
        would give 0.5, and the chain folded twice 0.8405.
        """
        git_ops = _make_git_ops(git_repo, size=2)
        config = _make_config(git_repo, chain_cap=6)
        await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
        for tid, fn in (('102', 'b.txt'), ('103', 'c.txt')):
            await _create_branch_editing(git_repo, f'task/{tid}', fn, f'edit-{tid}\n')
        head = await _merge_commit_off_main(git_repo, 'task/101', '101')
        store = EventStore(tmp_path / 'events.db', run_id='seed-run')
        store.emit(
            EventType.merge_verify, task_id='seed', data=_verify_row(False, merge_sha='seed'),
        )
        worker = _make_worker(git_ops, event_store=store)
        worker.seed_chain_policy()
        worker._intake.replace_lane('normal', [
            _make_req(tid, tid, config, git_repo) for tid in ('102', '103')
        ])
        item = _make_item(
            _make_req('101', '101', config, git_repo), head,
            _ephemeral_merge_wt(git_ops, 'feed'),
        )
        placement = await place_and_build(worker, item)
        chain = placement.chain
        assert chain is not None and len(chain.links) == 2

        await worker.verify_dispatch.run_inflight_verify(
            item, _local_lease(), chain=chain, dispatch_facts=_placed_facts(placement),
        )

        reason = (await place_and_build(worker, item)).depth_reason
        assert reason is not None
        assert reason.pass_estimate == pytest.approx(0.5 ** (1 / 2))

    async def test_tip_fail_arm_is_byte_identical_to_gamma(
        self, git_repo: Path, monkeypatch,
    ):
        """(c) A red tip still defers: REQUEUED, queued, no outcome, no event.

        δ's licence is one-directional.  A tip FAIL says the cumulative tree is
        red; it does NOT identify WHICH member broke it, so terminally failing
        any of them would be the same unsound attribution pointing the other
        way — and would feed `consecutive_merge_thrash` a deterministic
        signature on every retry.  What changed since γ (task 10617): every
        member's next dispatch verifies its own tree, so none is chained again.
        """
        from orchestrator.merge_lane.types import InflightStatus

        _g, worker, item, _chain, res, store, queued, releases = await self._scene(
            git_repo, monkeypatch, verdict=_red_tip(),
        )
        assert worker.chain_snapshot() == ()
        assert worker._deep_chain_placement(item) == NO_DEEP_PLACEMENT

        assert res.status == InflightStatus.REQUEUED
        assert res.outcome is None, 'a defer renders no MergeOutcome at all'
        assert res.merge_wt is None, 'the fail arm disposes its own worktrees'
        assert not item.request.result.done()
        assert queued_request_ids(worker, ALL_LANES) == [
            *(r.request_id for r in queued), item.request.request_id,
        ], 'the followers keep their order; the deferred head goes behind them'
        assert all(not r.result.done() for r in queued)
        assert store.events_of(EventType.merge_attempt) == []
        assert len(releases) == 1

    async def test_chain_arm_exception_stays_non_adopting(
        self, git_repo: Path, monkeypatch,
    ):
        """(d) An infra ERROR is not a tip verdict — merge_queue.py:18623.

        A green tip is a verified SUPERSET of every prefix member, which is
        what licenses δ's adoption.  An exception proves nothing about anyone,
        so the exception arm keeps γ's recipe verbatim: mark the task to verify
        un-chained, requeue, land nothing.
        """
        from orchestrator.merge_lane.types import InflightStatus

        _g, worker, item, _chain, res, store, queued, releases = await self._scene(
            git_repo, monkeypatch,
            verdict=raises(RuntimeError('verify infra exploded')),
        )

        assert res.status == InflightStatus.REQUEUED
        assert res.outcome is None
        assert not item.request.result.done()
        assert '101' in worker._next_dispatch_unchained, (
            'the mark is what makes an infra blip cost an un-chained round, not '
            'another chain'
        )
        assert queued_request_ids(worker, ALL_LANES) == [
            *(r.request_id for r in queued), item.request.request_id,
        ], 'the followers keep their order; the deferred head goes behind them'
        assert store.events_of(EventType.merge_attempt) == []
        assert len(releases) == 1


# ═══════════════════════════════════════════════════════════════════════════
# step-05: RED — the in-order CAS walk over `entry.chain.links`
#
# γ's `_DeepScene` deliberately stops short of finalize (it lands nothing, so
# there is nothing to finalize); this is the scene extended PAST
# `_finalize_inflight`, which is where δ's walk lives.  The head (chain item #1)
# is landed by the PASS arm that already exists; I2..Ik are landed by the walk
# δ appends to it, each through the SAME terminal trio
# (`_journal_landed_then_advance` → `_finalize_advanced_merge` →
# `_resolve_or_drop_abandoned`).
#
# Five properties, one per plan row:
#   (a) `advance_main` runs once per chain item, in LAND order
#   (b) each call's `expected_main` is its PREDECESSOR's merge commit, so main's
#       history is linear and no rebase fires
#   (c) every landed item resolves 'done' carrying `landed_via_chain`, and the
#       SHIPPED canary arithmetic over the resulting events computes exactly
#       items-landed-per-deep-verify
#   (d) each landed link leaves the queue AND reaches TERMINAL
#   (e) `chain.truncated_at` gets no outcome, no event, and stays queued
# ═══════════════════════════════════════════════════════════════════════════


_DELTA_LINKS = ('102', '103', '104')
"""The three followers that chain CLEANLY onto the head — links I2..I4."""

_DELTA_TRUNCATOR = '105'
"""The follower that CONFLICTS with 102, so ``build_chain`` truncates on it.

Decision #4 (merge_types.py:1218-1223): a chain conflict at position j may be a
conflict with an *unlanded* predecessor, so item j is NOT genuinely conflicted
and must take its ordinary sequential path — which is why the walk owes it no
outcome and no event.  Making the truncator conflict with a LINK (102's
shared.txt line 5), not with the head, is what makes that hazard real here.
"""


async def _prefix_scene_upto_finalize(
    git_repo: Path, tmp_path: Path, monkeypatch, *,
    db_name: str = 'delta-walk.db', advance_hook=None, tip_green: bool = True,
) -> dict:
    """Build a 4-item clean chain with a green tip, stopping just BEFORE
    ``_finalize_inflight``, and return everything the assertions read.

    Shared by every δ landing scenario — full landing, stale-CAS abort and
    typed-lease defer alike — so each differs ONLY in what it interposes and
    in what it does with the returned ``entry``.  *advance_hook* is forwarded
    to :func:`_spy_advance_main`, which is how a scenario makes main move (or
    a synthetic :class:`AdvanceOutcome` appear) partway down the walk.

    *tip_green* is the verdict the injected verify port renders for the tip:
    True is the adopting arm, False the deferring one.

    ``advance_main`` is NOT stubbed — it is spied PASSTHROUGH, so main really
    moves and the recorded ``expected_main`` chain can be checked against real
    history.
    """
    from orchestrator.event_store import EventStore
    from orchestrator.merge_lane.intake import enqueue_merge_request
    from orchestrator.merge_lane.types import InflightEntry

    git_ops = _make_git_ops(git_repo, size=2)
    config = _make_config(git_repo, chain_cap=6)
    await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
    await _create_branch_editing(
        git_repo, 'task/102', 'shared.txt', _shared_txt_with(5, 'from-102'),
    )
    await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
    await _create_branch_editing(git_repo, 'task/104', 'd.txt', 'edit-104\n')
    await _create_branch_editing(
        git_repo, 'task/105', 'shared.txt', _shared_txt_with(5, 'from-105'),
    )
    head_mc = await _merge_commit_off_main(git_repo, 'task/101', '101')
    main_sha = await _rev_parse(git_repo, 'main')

    db_path = tmp_path / db_name
    store = EventStore(db_path, 'run-delta-walk')
    queue: asyncio.Queue = asyncio.Queue()
    worker = _make_worker(
        git_ops, event_store=store, queue=queue,
        verifier=FakeVerifier(default=_tip_verdict(tip_green)),
    )

    # Every request goes on through the REAL enqueue chokepoint: that is
    # what registers `_on_finalized`, and `merge_finalized` has no other
    # emit site (merge_queue.py:4763-4777).  Draining them into the lane
    # buffers is likewise the real path — it is what registers each id at
    # LANE_BUFFERED, so the "reaches TERMINAL" assertion below is a claim
    # about a genuinely-tracked request rather than an unregistered one.
    reqs: dict[str, MergeRequest] = {}
    for tid in ('101', *_DELTA_LINKS, _DELTA_TRUNCATOR):
        reqs[tid] = _make_req(tid, tid, config, git_repo)
        await enqueue_merge_request(queue, reqs[tid], store)
    worker._drain_queue_into_lanes()
    popped = worker._intake.pop_next_pickable()
    assert popped is reqs['101'], 'the head must be the first pickable'

    item = RealMergeItem(
        request=reqs['101'],
        merge_result=MergeResult(
            success=True, merge_commit=head_mc,
            merge_worktree=_ephemeral_merge_wt(git_ops, 'walk'),
        ),
        merge_wt=_ephemeral_merge_wt(git_ops, 'walk'),
        base_sha=main_sha,          # the head CASes against REAL main
        speculative=True,
    )
    permits_before_build = _permit_census(worker)
    placement = await place_and_build(worker, item)
    chain = placement.chain
    permits_after_build = _permit_census(worker)
    assert chain is not None
    assert [tid for tid, _ in chain.links] == list(_DELTA_LINKS)
    assert chain.truncated_at == _DELTA_TRUNCATOR
    assert chain.truncated_reason == 'conflict'

    # Installed AFTER `place_and_build`, deliberately: the lane the chain
    # build acquired is held across the verify and returned on the way OUT of
    # `_run_inflight_verify` (its `finally`), so a spy armed here sees exactly
    # the releases attributable to the EXIT — which is the thing δ adds a
    # fourth branch to.
    lane_releases = _spy_chain_lane_release(monkeypatch)
    # BOTH post-advance gates run FOR REAL here, deliberately: they are
    # part of what the walk must reuse per link, and stubbing them would
    # have to reach back through `orchestrator.merge_lane.worker.<private>` —
    # the exact patch surface test_merge_queue_reachback_patch_guard.py
    # freezes.  The pyright gate quick-exits clean because no module here
    # defines a `type_check_command` (merge_gates.py:2105-2107), and the
    # equivalence gate passes because every commit in this scene is a
    # genuine `--no-ff` merge of the branch it names.
    adv = _spy_advance_main(git_ops, monkeypatch, hook=advance_hook)

    res = await worker.verify_dispatch.run_inflight_verify(
        item, _local_lease(), chain=chain, dispatch_facts=_placed_facts(placement),
    )
    done: asyncio.Future = asyncio.get_running_loop().create_future()
    done.set_result(res)
    entry = InflightEntry(
        item=item, lease=_local_lease(), verify_task=done,  # type: ignore[arg-type]
        merge_wt=res.merge_wt, was_speculative=True, chain=chain,
    )
    return {
        'git_ops': git_ops, 'worker': worker, 'chain': chain, 'reqs': reqs,
        'head_mc': head_mc, 'main_sha': main_sha, 'adv': adv,
        'db_path': db_path, 'repo': git_repo, 'entry': entry, 'item': item,
        'lane_releases': lane_releases,
        'permits_before_build': permits_before_build,
        'permits_after_build': permits_after_build,
        'permits_after_verify': _permit_census(worker),
    }



@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestInOrderCasWalk:
    """δ's walk: the whole verified PREFIX lands, in order, by CAS."""

    async def _scene(
        self, git_repo: Path, tmp_path: Path, monkeypatch, *, on_landed=None,
    ):
        """The clean 4-item chain, driven all the way THROUGH the finalize half.

        :func:`_prefix_scene_upto_finalize` owns the build; this adds only the
        ``_finalize_inflight`` call the walk hangs off, plus the event-loop
        turn that lets every ``_on_finalized`` done-callback run.

        *on_landed*, when given, is installed as the worker's
        ``_on_merge_landed`` hook — the PRIMARY in-process trigger the harness
        wires to ``_note_merge_all``, and the one downstream consumer of the
        walk that reads a RANGE rather than a single sha.
        """
        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-walk.db',
        )
        if on_landed is not None:
            s['worker']._on_merge_landed = on_landed
        s['advanced'] = await s['worker']._finalize_inflight(s['entry'])
        await asyncio.sleep(0)  # let every `_on_finalized` done-callback run
        return s

    async def test_advance_main_runs_once_per_chain_item_in_land_order(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) One CAS per chain item, in LAND order — head first, then links.

        `chain.links` is a CONTIGUOUS PREFIX in land order precisely so this
        walk has no hole (build_chain's decision-4 purity; `chain_snapshot`
        refuses clique-minimality for the same reason).  Landing them out of
        order — or skipping one — would break the in-order/frozen-prefix
        invariant every downstream base_sha is computed against.
        """
        s = await self._scene(git_repo, tmp_path, monkeypatch)

        assert s['advanced'] is True
        assert [c[0] for c in s['adv']] == [
            s['head_mc'], *(mc for _tid, mc in s['chain'].links)
        ]

    async def test_each_expected_main_is_its_predecessors_merge_commit(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) The CAS chain is linear: main ← I1 ← I2 ← … ← Ik.

        `_frozen_base_chain` (merge_queue.py:11675) already encodes the
        chained-base property; this asserts the WALK honours it, so no rebase
        can fire (a rebase would rewrite a link the tip verdict was rendered
        against, voiding the very evidence the walk is landing on).
        """
        s = await self._scene(git_repo, tmp_path, monkeypatch)
        link_shas = [mc for _tid, mc in s['chain'].links]

        assert [c[1] for c in s['adv']] == [
            s['main_sha'], s['head_mc'], *link_shas[:-1]
        ]
        assert await _rev_parse(s['repo'], 'main') == s['chain'].tip
        # Linear by construction, not merely by the recorded arguments: every
        # landed sha is an ancestor of main, in order.
        for sha in [s['head_mc'], *link_shas]:
            rc, _, _ = await _run(
                ['git', 'merge-base', '--is-ancestor', sha, 'main'],
                cwd=s['repo'],
            )
            assert rc == 0, f'{sha[:8]} is not an ancestor of the landed main'

    async def test_every_landed_item_resolves_done_with_landed_via_chain(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(c) The whole prefix resolves 'done', and the SHIPPED canary agrees.

        The canary arithmetic is what PINS the encoding: `items_per` must come
        out as items-landed-divided-by-deep-verifies.  One deep verify of four
        chain items that lands all four must read 4.0 — a per-item constant k
        would read 16.0 and 1-indexed positions 10.0.
        """
        s = await self._scene(git_repo, tmp_path, monkeypatch)
        landed_ids = ['101', *_DELTA_LINKS]

        for tid in landed_ids:
            req = s['reqs'][tid]
            assert req.result.done(), f'task {tid} never resolved'
            outcome = req.result.result()
            assert outcome.status == 'done', f'task {tid}: {outcome.status}'
            assert outcome.landed_via_chain == 1, (
                f'task {tid} must carry its own 1 — the walk contributes k'
            )

        rows = _finalized_rows(s['db_path'])
        items_per = _canary_predicate_items_per(
            # ONE deep verify, of exactly this chain.  Synthesised rather than
            # read off a real `merge_verify` row because the emission of
            # `chain_items` is γ's claim, already pinned at
            # test_merge_queue_deep_dispatch.py; δ's claim is the NUMERATOR.
            [{'chain_items': 1 + len(s['chain'].links), 'passed': True}], rows,
        )
        assert items_per == float(len(landed_ids)), (
            'the shipped predicate must read "items landed per deep verify run"'
        )

    async def test_each_landed_link_leaves_the_queue_and_reaches_terminal(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) No request is BOTH landed and still queued.

        A link that lands but stays in its lane buffer would be re-picked by
        the merger and merged onto main a second time — the double-land hazard
        `_requeue_request`'s three effects exist to make impossible on the
        non-adopting arms.  Retirement is the registry half of the same claim,
        and ``snapshot()`` carries both: a landed link is absent from the
        census entirely, a still-queued one is present as ``'queued'``.
        """
        s = await self._scene(git_repo, tmp_path, monkeypatch)
        worker = s['worker']

        assert queued_in_lane(worker, ALL_LANES) == [_DELTA_TRUNCATOR], (
            'the truncator is the only thing still waiting for the merger'
        )
        for tid in ('101', *_DELTA_LINKS):
            state = _state_of(worker, s['reqs'][tid].request_id)
            assert state is None, f'task {tid} left at {state!r} after landing'

    async def test_the_truncated_item_gets_no_outcome_and_no_event(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(e) ChainResult decision #4: the truncator is UNTOUCHED.

        Its conflict was with an UNLANDED predecessor (102's shared.txt edit),
        so it is not genuinely conflicted — resolving it here would render a
        verdict no verify ever produced, and would feed `merge_attempt`
        (and thence `consecutive_merge_thrash`) a deterministic false signature
        on every deep round.
        """
        s = await self._scene(git_repo, tmp_path, monkeypatch)
        trunc = s['reqs'][_DELTA_TRUNCATOR]

        assert not trunc.result.done(), 'the truncator renders no outcome'
        assert _events_for_task(s['db_path'], _DELTA_TRUNCATOR) == ['merge_queued'], (
            'only its own enqueue event — the walk emits nothing for it'
        )
        assert queued_request_ids(s['worker'], 'normal') == [trunc.request_id], (
            'it stays queued for its ordinary sequential path'
        )


    async def test_on_merge_landed_reports_the_predecessor_as_base_sha(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(review fix #2) The hook's range must be PREDECESSOR..own-merge-sha.

        In the walk, ``expected_main = landed_sha`` executes BEFORE the hook
        call, and ``adv_outcome.advanced_sha`` is always populated on an
        ``'advanced'`` outcome — so both branches of
        ``adv_outcome.advanced_sha or expected_main`` evaluate to the sha that
        just landed, which is also ``outcome.merge_sha``.  Every deep-landed
        link therefore reports a DEGENERATE ``X..X`` range.  The head path
        (merge_queue.py's ``item.base_sha``) has always been correct; the walk
        must match it.
        """
        seen: list[tuple[str, str, str]] = []

        async def _hook(task_id, base_sha, head_sha):
            seen.append((task_id, base_sha, head_sha))

        s = await self._scene(git_repo, tmp_path, monkeypatch, on_landed=_hook)
        link_shas = [mc for _tid, mc in s['chain'].links]

        assert [t for t, _, _ in seen] == [
            '101', *(tid for tid, _ in s['chain'].links)
        ]
        assert [h for _, _, h in seen] == [s['head_mc'], *link_shas]
        # (c) head-path parity: chain item #1 reports the item's OWN base_sha,
        # and every link reports its predecessor's merge commit.
        assert [b for _, b, _ in seen] == [
            s['main_sha'], s['head_mc'], *link_shas[:-1]
        ]
        for tid, base, head in seen:
            assert base != head, (
                f'task {tid} was reported over the degenerate range '
                f'{base[:8]}..{head[:8]} — every consumer of it sees an EMPTY '
                f'changed-file list'
            )

    async def test_the_reported_range_is_non_degenerate_by_its_consumer(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The stake, measured through the actual consumer.

        ``harness._note_merge_all`` runs
        ``git_ops.get_merge_diff_files(base_sha, head_sha)`` over exactly the
        pair reported here and fans the result out to the service-restart
        coordinator and the pipeline-landing tripwire.  Over ``X..X`` that list
        is EMPTY — so today every deep-landed link silently arms both with
        nothing, a fail-quiet degradation against this repo's
        loud-over-silent norm.  Each item in this scene edits a distinct file,
        so a correct range can never come back empty.
        """
        seen: list[tuple[str, str, str]] = []

        async def _hook(task_id, base_sha, head_sha):
            seen.append((task_id, base_sha, head_sha))

        s = await self._scene(git_repo, tmp_path, monkeypatch, on_landed=_hook)

        for tid, base, head in seen:
            files, err = await s['git_ops'].get_merge_diff_files(base, head)
            assert err is None, f'task {tid}: {err!r}'
            assert files, (
                f'task {tid}: {base[:8]}..{head[:8]} reports NO changed files '
                f'— the coordinator and the tripwire are armed with nothing'
            )

    async def test_a_raising_hook_never_shortens_the_walk(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) The hook is FAIL-OPEN, and the corrected argument keeps it so.

        A hook bug must never turn into a short landing — the existing
        ``except Exception`` warning arm is what guarantees that, and it has to
        keep covering every link once the argument changes.
        """
        called: list[str] = []

        async def _boom(task_id, base_sha, head_sha):
            called.append(task_id)
            raise RuntimeError('hook exploded')

        s = await self._scene(git_repo, tmp_path, monkeypatch, on_landed=_boom)

        assert s['advanced'] is True
        assert called == ['101', *(tid for tid, _ in s['chain'].links)]
        assert await _rev_parse(s['repo'], 'main') == s['chain'].tip


# ═══════════════════════════════════════════════════════════════════════════
# step-07 RED — stale-CAS abort (PRD decision #9) + 3003 DEFER inheritance
#
#   (a) an advance that does not return 'advanced' ABORTS the walk; the
#       already-landed prefix stays landed and every unlanded link is left
#       exactly as it was — still buffered, future unresolved, non-terminal
#   (b) no unlanded link renders a `MergeOutcome('blocked')` and none emits a
#       `merge_attempt`, so `consecutive_merge_thrash` cannot be fed
#   (c) a typed `MergeVerifyLeaseContended` / `MergeVerifyLeaseHeld` reaching
#       the walk inherits 3003's DEFER classification — streak bookkeeping
#       moves, and it NEVER becomes the bare-RuntimeError -> 'blocked' path
#   (d) the walk aborts on the FIRST failure — it never skips a link and
#       carries on with later ones (that would hole the contiguous prefix)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestStaleCasAbortLeavesTheRestAlone:
    """PRD decision #9: the walk ABORTS, it never FAILS anyone.

    ``advance_main`` returns an :class:`AdvanceOutcome` rather than raising
    (git_ops.py:13151), so a lost race is a VALUE the walk must read — and the
    only correct response is to stop.  Every link past the abort point was
    verified only as part of the cumulative tip; re-anchoring one onto the
    moved main would land a tree nothing verified, the same false-green the
    SOUNDNESS RULE at merge_queue.py:18606-18614 fences off.
    """

    async def _aborting_scene(
        self, git_repo: Path, tmp_path: Path, monkeypatch, hook, *, db_name: str,
    ):
        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name=db_name, advance_hook=hook,
        )
        s['advanced'] = await s['worker']._finalize_inflight(s['entry'])
        await asyncio.sleep(0)
        return s

    async def test_external_main_move_aborts_and_keeps_the_landed_prefix(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) Main moves under the walk → it stops, and what landed stays landed.

        The REAL-git shape of the race.  Note WHICH code the abort arrives as:
        the walk passes ``merge_wt=None`` deliberately (a link's tree is the one
        the tip verdict covered, so opting out of ``advance_main``'s rebase
        retry is the point), and with no worktree to rebase in, ``advance_main``
        refuses at its descendant check with ``'not_descendant'`` rather than
        reaching the CAS at all.  Decision #9 is about the FAMILY — "the first
        result that is not ``'advanced'``" — not about one code.
        """
        s = await self._aborting_scene(
            git_repo, tmp_path, monkeypatch,
            _abort_hook_at(3, bump_repo=git_repo), db_name='delta-stale.db',
        )
        worker, reqs = s['worker'], s['reqs']

        # head + link '102' landed; the walk stopped trying at '103'.
        assert [c[0] for c in s['adv']] == [
            s['head_mc'], s['chain'].links[0][1], s['chain'].links[1][1],
        ]
        for tid in ('101', '102'):
            assert reqs[tid].result.done(), f'task {tid} should have landed'
            assert reqs[tid].result.result().status == 'done'
        for sha in (s['head_mc'], s['chain'].links[0][1]):
            rc, _, _ = await _run(
                ['git', 'merge-base', '--is-ancestor', sha, 'main'], cwd=git_repo,
            )
            assert rc == 0, f'{sha[:8]} un-landed by the abort'
        assert all(
            _state_of(worker, reqs[t].request_id) is None for t in ('101', '102')
        ), 'a landed member is gone from the lane census, not merely resolved'

    async def test_unlanded_links_are_left_exactly_as_they_were(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) "Untouched" means buffered, unresolved, and non-terminal.

        Not merely "not failed": the link must go back to the SAME lane
        position it was taken from, because that position is its place in
        submission order for the next round's ``chain_snapshot``.
        """
        from orchestrator.git_ops import AdvanceOutcome

        s = await self._aborting_scene(
            git_repo, tmp_path, monkeypatch,
            _abort_hook_at(3, outcome=AdvanceOutcome('cas_failed')),
            db_name='delta-cas.db',
        )
        worker, reqs = s['worker'], s['reqs']

        for tid in ('103', '104', _DELTA_TRUNCATOR):
            req = reqs[tid]
            assert not req.result.done(), f'task {tid} must render NO outcome'
            assert tid in lanes_by_task(worker), f'task {tid} left its buffer'
            assert _state_of(worker, req.request_id) == 'queued', (
                f'task {tid} stopped waiting for the merger'
            )
        # Submission order preserved inside the lane, so the next round's
        # chain_snapshot sees the same prefix it would have seen without δ.
        assert queued_in_lane(worker, 'normal') == ['103', '104', _DELTA_TRUNCATOR]

    async def test_the_walk_stops_at_the_first_failure(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) No skip-and-continue — that would hole the contiguous prefix.

        ``links`` is contiguous in LAND order precisely so each member CASes
        against its predecessor (merge_queue.py:6376-6379).  Skipping a failed
        link and landing the next one would CAS it against a commit that never
        reached main.
        """
        from orchestrator.git_ops import AdvanceOutcome

        s = await self._aborting_scene(
            git_repo, tmp_path, monkeypatch,
            _abort_hook_at(3, outcome=AdvanceOutcome('cas_failed')),
            db_name='delta-firstfail.db',
        )

        assert len(s['adv']) == 3, (
            f'the walk kept going past the failure: {[c[0][:8] for c in s["adv"]]}'
        )
        assert s['chain'].links[2][1] not in [c[0] for c in s['adv']]

    async def test_the_abort_feeds_the_thrash_ladder_nothing(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) Zero 'blocked' outcomes and zero ``merge_attempt`` rows.

        A rendered failure would give ``workflow.py``'s
        ``consecutive_merge_thrash`` ladder a DETERMINISTIC
        ``merge_outcome_signature`` on every deep round — a false-positive
        human escalation for a race that resolves itself on the next round.
        """
        from orchestrator.git_ops import AdvanceOutcome

        s = await self._aborting_scene(
            git_repo, tmp_path, monkeypatch,
            _abort_hook_at(3, outcome=AdvanceOutcome('cas_failed')),
            db_name='delta-thrash.db',
        )

        for tid in ('103', '104', _DELTA_TRUNCATOR):
            assert _events_for_task(s['db_path'], tid) == ['merge_queued'], (
                f'task {tid} emitted more than its own enqueue event'
            )

    async def test_a_red_tip_is_never_followed_by_a_second_over_the_same_links(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) No pair of red tips over the same links, and silence for every link.

        Two rounds was the interesting number: ``max_consecutive_merge_thrash``
        defaults to 2, so a pair of identical rendered failures is exactly what
        would trip the ladder.  Since task 10617 the pair cannot form: a red tip
        sends its owner and every link to an un-chained verify first, so the
        head's re-dispatch builds no chain and no link is offered to any other.
        """
        import dataclasses

        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-tipfail.db',
            tip_green=False,
        )
        worker, git_ops, reqs = s['worker'], s['git_ops'], s['reqs']
        await worker._finalize_inflight(s['entry'])
        await asyncio.sleep(0)

        # The head was REQUEUED by the fail arm, so it now sits on `_queue`,
        # behind the links still buffered where the red round left them.
        assert queued_request_ids(worker, ALL_LANES)[-1] == s['reqs']['101'].request_id, (
            'the fail arm must have requeued the head, behind the links'
        )
        item2 = dataclasses.replace(
            s['item'], merge_wt=_ephemeral_merge_wt(git_ops, 'tipfail2'),
        )
        assert worker._deep_chain_placement(item2) == NO_DEEP_PLACEMENT, (
            "the head's re-dispatch verifies its own tree, un-chained"
        )
        assert [r.task_id for r in worker.chain_snapshot()] == [_DELTA_TRUNCATOR], (
            'only the truncator, which the red tip never covered, may still chain'
        )

        assert not s['adv'], 'a red tip lands NOTHING via the chain'
        for tid in (*_DELTA_LINKS, _DELTA_TRUNCATOR):
            assert not reqs[tid].result.done(), f'task {tid} rendered an outcome'
            assert _events_for_task(s['db_path'], tid) == ['merge_queued'], (
                f'task {tid} emitted a merge_attempt across two red tips'
            )

    async def test_a_halt_worthy_advance_result_still_halts_the_queue(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """A shared main-checkout fault is not a per-link race — halt anyway.

        ``_HALT_ADVANCE_RESULTS`` (merge_queue.py:676) names the codes that
        report a fault affecting EVERY subsequent task, not just this link
        (``unmerged_state``: project_root already has unresolved conflicts).
        Decision #9's silence is about not blaming the LINK; it was never a
        licence to swallow a queue-wide fault the head path halts on.
        """
        from orchestrator.git_ops import AdvanceOutcome

        s = await self._aborting_scene(
            git_repo, tmp_path, monkeypatch,
            _abort_hook_at(3, outcome=AdvanceOutcome('unmerged_state')),
            db_name='delta-halt.db',
        )

        assert s['worker'].is_wip_halted, (
            'a halt-worthy advance result inside the walk left the queue running'
        )
        assert not s['reqs']['103'].result.done(), (
            'the halt must not also render a per-link blocked outcome'
        )

    async def test_an_operator_cancelled_link_stops_the_walk_unlanded(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Task 5248: a link an operator cancelled while the head verified.

        It is still lane-buffered, so ``cancel_request`` accepts it; the walk
        must stop AT it, because its own tree and every later link's contain it.
        """
        from orchestrator.merge_lane import OperatorMergeCancel

        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-cancel.db',
        )
        worker, reqs = s['worker'], s['reqs']
        cancelled = reqs['103']
        assert worker.cancel_request(cancelled.request_id).cancelled

        assert await worker._finalize_inflight(s['entry']) is True
        await asyncio.sleep(0)

        assert [c[0] for c in s['adv']] == [s['head_mc'], s['chain'].links[0][1]]
        for tid in ('101', '102'):
            assert reqs[tid].result.result().status == 'done', f'task {tid} must land'
        for _tid, link_sha in s['chain'].links[1:]:
            rc, _, _ = await _run(
                ['git', 'merge-base', '--is-ancestor', link_sha, 'main'], cwd=git_repo,
            )
            assert rc != 0, f'{link_sha[:8]} landed past the cancelled link'
        with pytest.raises(asyncio.CancelledError) as error:
            cancelled.result.result()
        assert OperatorMergeCancel.carried_by(error.value) == (
            OperatorMergeCancel(cancelled.request_id)
        )
        assert not reqs['104'].result.done(), 'a link past the cancel stays queued'
        assert _state_of(worker, reqs['104'].request_id) == 'queued'

    async def test_a_link_already_landing_refuses_an_operator_cancel(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Task 5248: link 102 is mid-CAS while the registry still reads it
        LANE_BUFFERED; the walk's own window is what refuses the cancel."""
        from orchestrator.merge_lane import MergeCancelRefusal

        scene: dict = {}
        verdicts: list = []

        async def _cancel_link_102_mid_landing(n: int):
            if n == 2:
                verdicts.append(scene['worker'].cancel_request(scene['reqs']['102'].request_id))
            return None

        scene.update(await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-landing-cancel.db',
            advance_hook=_cancel_link_102_mid_landing,
        ))

        assert await scene['worker']._finalize_inflight(scene['entry']) is True
        await asyncio.sleep(0)

        assert [v.refusal for v in verdicts] == [MergeCancelRefusal.FINALIZE_WINDOW]
        assert scene['reqs']['102'].result.result().status == 'done'


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestContendedLeaseDeferInheritance:
    """3003's DEFER classification reaches the walk too.

    ``MergeVerifyLeaseContended`` / ``MergeVerifyLeaseHeld`` mean "the shared
    merge-verify lane was unavailable, so the raiser refused to act
    UNPROTECTED" — a transient come-back-later, never a verdict.  Mapping one
    to ``MergeOutcome('blocked')`` renders a DETERMINISTIC reason string, hence
    an identical ``merge_outcome_signature`` every time, which is exactly what
    tripped ``consecutive_merge_thrash`` into false-positive human escalations
    before task 3003 (git_ops.py:1673-1683).  The walk must inherit that fix,
    which means catching the typed pair BEFORE any generic ``except Exception``
    — the ordering that IS the opt-in at merge_queue.py:18039-18054.
    """

    async def _deferring_scene(
        self, git_repo: Path, tmp_path: Path, monkeypatch, exc, *, db_name: str,
    ):
        """Raise *exc* out of the THIRD ``push_main`` — link '103''s finalize.

        ``push_main`` is the last seam inside ``_finalize_advanced_merge``
        (merge_gates.py, after the POST_ADVANCE_GATES chain), so raising there
        models the realistic shape: the link's advance already succeeded and
        the lane went unavailable during the post-advance half.  Patched on the
        GitOps INSTANCE, not through ``orchestrator.merge_lane.worker.<private>`` —
        the reach-back surface test_merge_queue_reachback_patch_guard.py
        freezes.  Call 1 is the head's, call 2 is link '102''s.
        """
        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name=db_name,
        )
        git_ops = s['git_ops']
        real_push = git_ops.push_main
        pushes: list[int] = []

        async def _pushing(*a, **kw):
            pushes.append(len(pushes) + 1)
            if len(pushes) == 3:
                raise exc
            return await real_push(*a, **kw)

        monkeypatch.setattr(git_ops, 'push_main', _pushing)
        s['advanced'] = await s['worker']._finalize_inflight(s['entry'])
        await asyncio.sleep(0)
        s['pushes'] = pushes
        return s

    def _contended(self, tmp_path: Path):
        from orchestrator.git_ops import MergeVerifyLeaseContended

        return MergeVerifyLeaseContended(tmp_path / '_merge-verify.lock', 30.0)

    def _held(self, tmp_path: Path):
        from orchestrator.git_ops import MergeVerifyLeaseHeld

        return MergeVerifyLeaseHeld(tmp_path / '_merge-verify', 4242)

    @pytest.mark.parametrize('which', ['contended', 'held'])
    async def test_typed_lease_error_defers_and_moves_the_streak(
        self, which: str, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Both typed raisers DEFER, and the 3003 streak bookkeeping moves.

        The streak is what BOUNDS the defer: without it a permanently wedged
        lane holder would defer forever with no terminal resolution at all.
        Feeding it from the walk keeps the walk's defers on the same budget the
        head path's are on, rather than inventing a second, unbounded one.
        """
        exc = (
            self._contended(tmp_path) if which == 'contended'
            else self._held(tmp_path)
        )
        s = await self._deferring_scene(
            git_repo, tmp_path, monkeypatch, exc, db_name=f'delta-lease-{which}.db',
        )
        worker = s['worker']

        assert s['pushes'] == [1, 2, 3], 'the walk must stop after the raiser'
        assert worker._contended_lease_requeues.get('103') == 1, (
            'the walk did not feed the contended-lane streak'
        )
        assert '103' in worker._contended_lease_first_defer_at
        assert '103' in worker._contended_lease_last_defer_at
        worker._clear_contended_lease_streak('103')
        assert '103' not in worker._contended_lease_requeues
        assert '103' not in worker._contended_lease_first_defer_at

    @pytest.mark.parametrize('which', ['contended', 'held'])
    async def test_typed_lease_error_never_renders_blocked(
        self, which: str, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Never the bare-RuntimeError -> ``MergeOutcome('blocked')`` path."""
        exc = (
            self._contended(tmp_path) if which == 'contended'
            else self._held(tmp_path)
        )
        s = await self._deferring_scene(
            git_repo, tmp_path, monkeypatch, exc,
            db_name=f'delta-lease-nb-{which}.db',
        )
        worker, reqs = s['worker'], s['reqs']

        for tid in ('103', '104'):
            assert not reqs[tid].result.done(), (
                f'task {tid} rendered an outcome on a transient lane refusal'
            )
            assert tid in lanes_by_task(worker)
            assert _state_of(worker, reqs[tid].request_id) == 'queued'
        # …and the prefix that DID land is untouched by the defer.
        for tid in ('101', '102'):
            assert reqs[tid].result.result().status == 'done'

    async def test_a_bare_error_is_contained_without_moving_the_streak(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The generic arm is NOT the typed arm — that distinction is the fix.

        A bare fault is still contained (one bad link may not strand the rest
        of the accounting) and still aborts the walk, but it must not be
        counted as lane contention: doing so would let a genuine git fault
        consume the contended-lane budget and mask the real pathology.
        """
        s = await self._deferring_scene(
            git_repo, tmp_path, monkeypatch, RuntimeError('git exploded'),
            db_name='delta-bare.db',
        )
        worker = s['worker']

        assert '103' not in worker._contended_lease_requeues
        assert '103' not in worker._contended_lease_first_defer_at
        assert not s['reqs']['103'].result.done()
        for tid in ('101', '102'):
            assert s['reqs'][tid].result.result().status == 'done'


# ═══════════════════════════════════════════════════════════════════════════
# step-9 RED — head-verify cancellation with a clean verify-lease release
#
# PRD decision #3 ("tip pass is authoritative for the whole prefix") in its
# sharpest form: slot 1's head I0 is the trust anchor verified against REAL
# main, and its merge commit is the base the speculative slot-2 item was
# stacked on — so the green tip's cumulative tree CONTAINS I0's tree.  δ
# therefore lands I0 on the TIP's authority and cancels its in-flight verify
# rather than waiting for (or obeying) a verdict about a subset it already
# has better evidence for.  Two boundary rows fall out:
#
#   * "Head-fail + tip-pass" — head verify red (flake), tip green ⇒ the FULL
#     prefix lands, head verify cancelled.  A red head resolves no
#     MergeOutcome('blocked'): it is not a verdict δ is entitled to act on.
#   * "Lease released on head-cancel" — 3071's oracle
#     (`warm-lane-lock-guard.sh check`) must read the `_merge-verify` lane
#     IDLE within one round.  BOTH BUSY axes are asserted here, because they
#     are independent and only one of them is what 3071 measures:
#       (a) the kernel flock on `<worktree_base>/_merge-verify.lock`, read via
#           the STRICT reader so an unreadable /proc/locks fails loudly rather
#           than letting a negative assertion pass vacuously (task 3604, the
#           `lane_is_free` precedent at test_lane_lock_leak_guard.py:496);
#       (b) the FIXED-key holder-pgid rendezvous, which
#           `reset_persistent_merge_worktree` reads FAIL-CLOSED — a leaked
#           entry there raises MergeVerifyLeaseHeld and wedges the warm lane.
#
# A LOCAL head is clean by construction: cancelling its task unwinds
# `GitOps.merge_verify_lease`'s finally (git_ops.py:3549-3554), which removes
# the holder pgid AND releases the flock.  A REMOTE head is NOT: the abort
# goes ssh -> `orchestrator cancel-verify` -> `cancel_request` -> SIGKILL,
# which skips cli.py's own finally (:620-623) and leaks the rendezvous file —
# the hazard verify_cancel.py:303-336 documents.  δ closes that by having
# `cli.py cancel_verify` clear the fixed key on its rc==0 path.
# ═══════════════════════════════════════════════════════════════════════════


def _remote_lease(order: list[str] | None = None):
    """A REMOTE :class:`HostLease` whose ``cancel_verify`` records its ordinal.

    The remote axis is the one with an ORDER contract: `_abort_remote_verify`
    must fire while `_inflight_request_id` is still live, i.e. BEFORE
    `verify_task.cancel()` — otherwise the verify coroutine's own finally has
    already cleared the id and the cancel RPC is a silent no-op that orphans a
    remote verify-merge process (merge_queue.py:17178-17186).
    """
    from unittest.mock import AsyncMock, MagicMock

    from orchestrator.verify_runner import HostLease

    runner = MagicMock()
    runner.name = 'remote-head'
    runner.is_local = False

    async def _cancel_verify():
        if order is not None:
            order.append('abort')
        return 0

    runner.cancel_verify = AsyncMock(side_effect=_cancel_verify)
    runner.probe_clean = AsyncMock(return_value=True)
    return HostLease(name='remote-head', runner=runner, is_local=False)


def _head_verify_task(
    order: list[str] | None = None,
    *,
    lease_ctx=None,
    started: asyncio.Event | None = None,
):
    """A live head verify task that never finishes on its own.

    *lease_ctx*, when given, is an async context manager entered for the whole
    (never-ending) span — used to hold the REAL ``merge_verify_lease`` so the
    lane-idle assertions measure a genuinely-held lane rather than an empty one.
    """
    async def _body():
        try:
            if lease_ctx is None:
                if started is not None:
                    started.set()
                await asyncio.Event().wait()
            else:
                async with lease_ctx:
                    if started is not None:
                        started.set()
                    await asyncio.Event().wait()
        except asyncio.CancelledError:
            if order is not None:
                order.append('cancelled')
            raise
        return None

    return asyncio.get_running_loop().create_task(_body())


async def _head_and_prefix_scene(
    git_repo: Path, tmp_path: Path, monkeypatch, *,
    db_name: str = 'delta-head.db',
    head_lease=None,
    head_task_factory=None,
    head_popped_for_finalize: bool = False,
    git_config: GitConfig | None = None,
    head_speculative: bool = False,
    park_verify_for: set[str] | None = None,
    parked: asyncio.Event | None = None,
    late_head_task_factory=None,
) -> dict:
    """A REAL two-slot scene: head I0 at slot 1, deep chain at slot 2.

    Distinct from :func:`_prefix_scene_upto_finalize`, which has no head at
    all — there the chain's dispatching item CASes against real main.  Here the
    topology is production's:

        main ← I0 (head, non-speculative, base = real main)
                 ← I1 (speculative, base = I0's merge commit, carries the chain)
                    ← I2 … Ik (links, built on I1's merge commit)

    which is what makes the head's tree a SUBSET of the tip's and its landing
    on the tip's authority sound.  The head is appended through the real
    ``_inflight_append`` chokepoint so it is genuinely registered at VERIFYING
    and genuinely visible to ``_finalizing_head_entry`` / ``_inflight[0]``.

    *git_config* overrides the GitConfig for BOTH the GitOps and the
    per-request OrchestratorConfig — the two must agree, because the warm swap
    reads ``req.config.git`` while the lane paths come from ``git_ops``.

    The tip I1 is on the deque behind the head with its tested tree
    published, through :class:`StackedFrontier`, and ``spec_slot`` is the
    slot its verify is handed, so adoption reads containment off that tree as
    production does (task 10995).

    *head_speculative* makes the head a SLOT-2 item.  That is not exotic: in a
    three-slot round the head ``_adopt_contained_entries`` finds at
    ``_inflight[0]`` is itself speculative, and it is the only shape that
    routes the head's warm swap to the ``_spec-`` lane POOL rather than the
    serial ``_merge-verify`` lane.

    *late_head_task_factory*, when given, is awaited with the scene dict AFTER
    the spies are installed and the chain is built, and its result replaces
    ``head_entry.verify_task``.  That ordering is what lets a scene run the
    head's REAL ``_run_inflight_verify`` — which must see the parked verify spy,
    and must not race the chain build for a git worktree.
    """
    from orchestrator.event_store import EventStore
    from orchestrator.merge_lane.intake import enqueue_merge_request

    git_ops = (
        GitOps(git_config, git_repo, merge_spec_warm_lane_pool_size=2)
        if git_config is not None else _make_git_ops(git_repo, size=2)
    )
    config = _make_config(git_repo, git_config, chain_cap=6)
    await _create_branch_editing(git_repo, 'task/100', 'h.txt', 'edit-100\n')
    await _create_branch_editing(git_repo, 'task/101', 'a.txt', 'edit-101\n')
    await _create_branch_editing(
        git_repo, 'task/102', 'shared.txt', _shared_txt_with(5, 'from-102'),
    )
    await _create_branch_editing(git_repo, 'task/103', 'c.txt', 'edit-103\n')
    await _create_branch_editing(git_repo, 'task/104', 'd.txt', 'edit-104\n')
    await _create_branch_editing(
        git_repo, 'task/105', 'shared.txt', _shared_txt_with(5, 'from-105'),
    )
    main_sha = await _rev_parse(git_repo, 'main')
    head_mc = await _merge_commit_off_main(git_repo, 'task/100', '100')
    spec_mc = await _merge_commit_onto(git_repo, 'task/101', head_mc, '101')

    db_path = tmp_path / db_name
    store = EventStore(db_path, 'run-delta-head')
    queue: asyncio.Queue = asyncio.Queue()
    # GREEN tip; the park (if any) belongs to the port, not to a module patch.
    verifier = _ParkOnceVerifier(park_verify_for or (), parked)
    worker = _make_worker(
        git_ops, event_store=store, queue=queue, verifier=verifier,
    )

    reqs: dict[str, MergeRequest] = {}
    for tid in ('100', '101', *_DELTA_LINKS, _DELTA_TRUNCATOR):
        reqs[tid] = _make_req(tid, tid, config, git_repo)
        await enqueue_merge_request(queue, reqs[tid], store)
    worker._drain_queue_into_lanes()
    assert worker._intake.pop_next_pickable() is reqs['100']
    assert worker._intake.pop_next_pickable() is reqs['101']

    head_item = RealMergeItem(
        request=reqs['100'],
        merge_result=MergeResult(
            success=True, merge_commit=head_mc,
            merge_worktree=_ephemeral_merge_wt(git_ops, 'head'),
        ),
        merge_wt=_ephemeral_merge_wt(git_ops, 'head'),
        base_sha=main_sha,          # slot 1 CASes against REAL main
        speculative=head_speculative,   # the trust anchor (chains only when alone, PRD D5)
    )
    spec_item = RealMergeItem(
        request=reqs['101'],
        merge_result=MergeResult(
            success=True, merge_commit=spec_mc,
            merge_worktree=_ephemeral_merge_wt(git_ops, 'spec'),
        ),
        merge_wt=_ephemeral_merge_wt(git_ops, 'spec'),
        base_sha=head_mc,           # stacked on the head's merge commit
        speculative=True,
    )

    head_lease = head_lease if head_lease is not None else _local_lease()
    head_task = (
        head_task_factory(git_ops) if head_task_factory is not None
        else _head_verify_task()
    )
    # The frontier seeds the head's VerifyWorktreeHandle with its own ephemeral,
    # as `VerifyDispatcher.dispatch` does, so a scene whose head runs the REAL
    # `_run_inflight_verify` has somewhere for the warm swap to publish.
    frontier = StackedFrontier(worker, main_sha)
    head_entry = frontier.append(head_item, verify_task=head_task, lease=head_lease).entry
    assert head_entry is not None
    if head_popped_for_finalize:
        # The FINALIZE-HEAD window: `_finalize_inflight` popped the entry off
        # the deque before its long `await entry.verify_task`, so the head is
        # visible only through `_finalizing_head_entry()` and `_inflight[0]`
        # would be the SECOND entry (merge_queue.py:13504-13508).
        worker._inflight_popleft()

    chain = (await place_and_build(worker, spec_item)).chain
    assert chain is not None
    assert [tid for tid, _ in chain.links] == list(_DELTA_LINKS)
    assert chain.truncated_at == _DELTA_TRUNCATOR
    spec_slot = frontier.append(spec_item, chain=chain)

    _spy_chain_lane_release(monkeypatch)
    adv = _spy_advance_main(git_ops, monkeypatch)

    scene = {
        'git_ops': git_ops, 'worker': worker, 'chain': chain, 'reqs': reqs,
        'head_mc': head_mc, 'spec_mc': spec_mc, 'main_sha': main_sha,
        'adv': adv, 'db_path': db_path, 'repo': git_repo,
        'head_entry': head_entry, 'head_item': head_item,
        'head_task': head_task, 'spec_item': spec_item, 'spec_slot': spec_slot,
        'head_lease': head_lease, 'config': config, 'store': store,
        'verifier': verifier,
    }
    if late_head_task_factory is not None:
        # The placeholder never ran (nothing has yielded to it that could let
        # it start a verify), so cancelling it costs nothing and keeps the
        # loop free of a task nobody will ever await.
        head_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await head_task
        real_task = await late_head_task_factory(scene)
        head_entry.verify_task = real_task
        scene['head_task'] = real_task
    return scene


async def _adopt_and_land(s: dict) -> dict:
    """Run the adopting exit, then finalize head-then-spec in deque order.

    That order is the deque's, not a choice this helper makes: the head was
    appended first, so FINALIZE-HEAD reaches it first — which is exactly what
    makes the spec item's ``expected_main`` (= the head's merge commit) correct
    without any coordination.
    """
    worker = s['worker']
    res = await worker.verify_dispatch.run_inflight_verify(
        s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
    )
    s['verify_result'] = res
    # BOUNDED, and the bound is part of the contract: the head's verify never
    # completes on its own in these scenes, so a δ that failed to tear it down
    # would leave `_finalize_inflight` parked on `await entry.verify_task`
    # FOREVER — the whole queue behind it stalled on a verdict it no longer
    # needs.  Expressing that as a timeout makes the failure a fast, legible
    # RED instead of a hung suite.
    s['head_advanced'] = await asyncio.wait_for(
        worker._finalize_inflight(s['head_entry']), timeout=60,
    )
    spec_done: asyncio.Future = asyncio.get_running_loop().create_future()
    spec_done.set_result(res)
    spec_entry = s['spec_slot'].entry
    spec_entry.verify_task = spec_done
    spec_entry.lease = _local_lease()
    s['spec_entry'] = spec_entry
    s['spec_advanced'] = await worker._finalize_inflight(spec_entry)
    await asyncio.sleep(0)  # let every `_on_finalized` done-callback run
    return s


def _tips_vouch(s: dict) -> VouchingVerdict:
    """The verdict the scene's green chain tip renders: its dispatching request,
    the tip commit it verified, and the local lease :func:`_adopt_and_land` uses."""
    return VouchingVerdict(
        request_id=s['reqs']['101'].request_id, merge_sha=s['chain'].tip, host='local',
    )


def _tips_deep_vouch(s: dict) -> Vouch:
    """What the green chain tip hands each entry its tree contains."""
    return Vouch(_tips_vouch(s), None, deep=True)


def _vouching(row: dict) -> tuple[object, object, object]:
    return row['vouching_request_id'], row['vouching_merge_sha'], row['vouching_host']


def _delivered_terminal_task(reason: str):
    """A head verify that ALREADY DELIVERED a terminal ``'blocked'`` outcome.

    Reproduces the shape of `_run_inflight_verify`'s three terminal
    resolve-then-return paths — the dead-verify busy-loop cap-out
    (merge_queue.py:18106-18108), the contended-lease terminal cap-out
    (18330-18332) and the generic ``Verification error:`` handler
    (18528-18530).  Each does ``req.result.set_result(MergeOutcome('blocked'))``
    and THEN returns ``InflightVerifyResult(outcome=err_outcome, merge_wt=None)``
    — a NON-sentinel result (``status`` is None, so neither DROPPED nor
    REQUEUED) whose worktree was already handed to ``_dispose_verify_worktree``.

    The factory only builds the task; the caller resolves the future (the
    scene builder does not hand the factory its request), which is what
    :func:`_deliver_terminal_blocked` does.
    """
    from orchestrator.merge_lane.types import InflightVerifyResult, MergeOutcome

    def _factory(_git_ops):
        async def _body():
            return InflightVerifyResult(
                outcome=MergeOutcome('blocked', reason=reason), merge_wt=None,
            )
        return asyncio.get_running_loop().create_task(_body())

    return _factory


async def _deliver_terminal_blocked(s: dict, reason: str) -> object:
    """Complete the head's verify AND hand its ``'blocked'`` to the workflow.

    The second half is the whole point: those three paths resolve the REQUEST
    FUTURE before returning, so by the time a green tip arrives the workflow
    has already been told BLOCKED and may have been escalated, re-dispatched or
    marked failed.  Also removes the head's ephemeral merge worktree, because
    each of the three paths reached ``_dispose_verify_worktree`` first — so a δ
    that adopts the head would thread a path that no longer exists into
    ``advance_main``.
    """
    import shutil

    await asyncio.sleep(0)  # let the head verify task actually finish
    assert s['head_task'].done(), 'the terminal head verify must have returned'
    delivered = s['head_task'].result().outcome
    assert delivered is not None and delivered.status == 'blocked'
    s['reqs']['100'].result.set_result(delivered)
    shutil.rmtree(s['head_item'].merge_wt, ignore_errors=True)
    s['delivered'] = delivered
    return delivered


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestHeadCancelOnAdoption:
    """(a)-(c) The head is torn down through the chokepoint and lands FIRST."""

    async def test_the_head_verify_is_torn_down_through_the_chokepoint(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) `_teardown_verify_task` then `_cancel_and_release_tracked`.

        Hand-rolling `verify_task.cancel()` / `_abort_remote_verify` here would
        be caught by the AST ratchet
        (test_merge_queue_concurrent_verify.py::TestVerifyTeardownChokepoint),
        so the assertion is that δ went through the SANCTIONED pair, in the
        order the head-failure-cascade template uses, and cleared `entry.lease`
        afterwards so nothing double-releases.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-teardown.db',
        )
        worker = s['worker']
        calls: list[str] = []
        _real_td = worker._teardown_verify_task
        _real_cr = worker._cancel_and_release_tracked

        async def _td(lease, verify_task, task_id, **kw):
            calls.append(f'teardown:{task_id}')
            return await _real_td(lease, verify_task, task_id, **kw)

        async def _cr(lease):
            calls.append(f'cancel_release:{getattr(lease, "name", None)}')
            return await _real_cr(lease)

        monkeypatch.setattr(worker, '_teardown_verify_task', _td)
        monkeypatch.setattr(worker, '_cancel_and_release_tracked', _cr)

        await worker.verify_dispatch.run_inflight_verify(
            s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
        )

        assert calls == ['teardown:100', 'cancel_release:local'], calls
        assert s['head_task'].done(), 'the head verify task must be reaped'
        assert s['head_entry'].lease is None, (
            'entry.lease must be cleared after the release so no later path '
            'double-releases it'
        )

    async def test_the_remote_abort_precedes_the_cancel(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) ORDER IS LOAD-BEARING: abort, THEN cancel.

        The verify coroutine's finally clears `_inflight_request_id` on
        cancellation, which turns a later `cancel_verify()` into a silent no-op
        and orphans the remote verify-merge process.  Observed directly by
        recording both sides into one list.
        """
        order: list[str] = []
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-order.db',
            head_lease=_remote_lease(order),
            head_task_factory=lambda _go: _head_verify_task(order),
        )

        await s['worker'].verify_dispatch.run_inflight_verify(
            s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
        )

        assert order == ['abort', 'cancelled'], order

    async def test_the_finalizing_head_is_found_when_it_is_off_the_deque(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) The COMMON topology: the head is already mid-finalize.

        `_finalize_inflight` pops its entry BEFORE the long
        `await entry.verify_task`, so during that window the head is invisible
        to `_inflight[0]` and reachable only via `_finalizing_head_entry()`
        (merge_queue.py:10265).  A δ that only looked at the deque would silently
        skip the cancel in exactly the case that matters most.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-offdeque.db',
            head_popped_for_finalize=True,
        )
        worker = s['worker']
        assert worker._finalizing_head_entry() is s['head_entry']

        await worker.verify_dispatch.run_inflight_verify(
            s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
        )

        assert s['head_task'].cancelled(), (
            'the finalizing head\'s verify must be cancelled too'
        )
        assert s['head_entry'].lease is None

    async def test_the_head_lands_first_and_main_history_stays_linear(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) I0 → I1 → I2… in ONE linear first-parent chain on main.

        The head lands on the TIP's authority (its own verdict never arrived),
        and it lands FIRST — which is the only reason the spec item's
        `expected_main` (= the head's merge commit) matches.
        """
        s = await _adopt_and_land(await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-lands.db',
        ))
        link_shas = [mc for _tid, mc in s['chain'].links]

        assert s['head_advanced'] is True
        assert s['spec_advanced'] is True
        assert [c[0] for c in s['adv']] == [
            s['head_mc'], s['spec_mc'], *link_shas,
        ]
        assert [c[1] for c in s['adv']] == [
            s['main_sha'], s['head_mc'], s['spec_mc'], *link_shas[:-1],
        ]
        assert await _rev_parse(s['repo'], 'main') == s['chain'].tip
        assert s['reqs']['100'].result.result().status == 'done'
        # `merge_finalized`'s payload keys the item by BRANCH (`bare_id`);
        # `task_id` is a top-level event column, not a `data` field.
        by_branch = {r['branch']: r for r in _finalized_rows(s['db_path'])}
        assert by_branch['100']['state'] == 'done'

    async def test_the_adopted_head_lands_on_the_tips_verdict(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) The adopted head is part of the tip verify's yield (task 7810).

        Its own verify was torn down, so the tip's deep verify is the only one
        it landed on: it is stamped ``landed_via_chain`` and names that
        verdict.  The owner landed on the verify it dispatched itself, so it
        names none; every link names the same verdict as the head.
        """
        s = await _adopt_and_land(await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-canary.db',
        ))
        by_branch = {r['branch']: r for r in _finalized_rows(s['db_path'])}
        tip = _tips_vouch(s)
        tips_vouch = (tip.request_id, tip.merge_sha, tip.host)

        assert by_branch['100']['landed_via_chain'] == 1
        assert _vouching(by_branch['100']) == tips_vouch
        assert by_branch['101']['landed_via_chain'] == 1
        assert _vouching(by_branch['101']) == (None, None, None)
        for tid in _DELTA_LINKS:
            assert by_branch[tid]['landed_via_chain'] == 1
            assert _vouching(by_branch[tid]) == tips_vouch

    @pytest.mark.parametrize(
        ('cut_at', 'landing_of', 'names_the_tips_vouch'),
        [
            pytest.param(1, lambda s: ('100', s['head_mc']), True, id='adopted-head'),
            pytest.param(2, lambda s: ('101', s['spec_mc']), False, id='owner'),
            pytest.param(3, lambda s: s['chain'].links[0], True, id='first-link'),
        ],
    )
    async def test_a_landing_cut_off_by_sigterm_is_finalized_at_the_next_start(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
        cut_at: int, landing_of, names_the_tips_vouch: bool,
    ) -> None:
        """Task 7720's SIGTERM acceptance item, carried by task 7810.

        A SIGTERM between a landing's advance and its finalize leaves main
        moved but the request unresolved and still journaled.  The next start
        drops it as already on main; its write-ahead landed row proves this
        request's own merge commit reached main, so the drop finalizes it
        'done' with the chain facts its live landing would have stamped.  The
        three advances are the adopted head, the chain's owner, then the first
        link, and each journals its own facts: the head and the link name the
        tip's verdict, while the owner landed on the verify it dispatched.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-sigterm.db',
        )
        tid, merge_commit = landing_of(s)
        journal = tmp_path / 'merge_queue.json'
        MergeQueueStore(journal).record(s['reqs'][tid])

        async def _sigterm_after_the_cut(ordinal: int, _outcome) -> None:
            if ordinal == cut_at:
                raise asyncio.CancelledError

        _spy_advance_main(s['git_ops'], monkeypatch, after=_sigterm_after_the_cut)
        with pytest.raises(asyncio.CancelledError):
            await _adopt_and_land(s)

        assert await _rev_parse(s['repo'], 'main') == merge_commit
        assert tid not in {r['branch'] for r in _finalized_rows(s['db_path'])}

        outbox = LandedOutbox(s['repo'] / 'data' / 'orchestrator' / 'landed_outbox.json')
        await recover_pending_merges(
            MergeQueueStore(journal), asyncio.Queue(), s['git_ops'], s['config'],
            EventStore(s['db_path'], 'run-after-sigterm'),
            main_branch='main', branch_prefix='task/',
            enqueue_merge_request=enqueue_merge_request,
            select_recovery_winner=select_recovery_winner,
            landed_lookup=outbox.lookup,
        )

        rows = [r for r in _finalized_rows(s['db_path']) if r['branch'] == tid]
        assert [(r['state'], r['merge_sha'], r['landed_via_chain']) for r in rows] == [
            ('done', merge_commit, 1),
        ]
        tip = _tips_vouch(s)
        assert _vouching(rows[0]) == (
            (tip.request_id, tip.merge_sha, tip.host) if names_the_tips_vouch
            else (None, None, None)
        )

    async def test_a_red_head_verdict_does_not_block_the_prefix(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(c) HEAD-FAIL + TIP-PASS — the PRD boundary row, verbatim.

        A head verify that already came back RED is a verdict about a SUBSET
        tree that the green tip has strictly better evidence for; acting on it
        would fail an item the tip just proved good and would strand the whole
        prefix behind it.  So the red verdict resolves NO
        MergeOutcome('blocked') and the full prefix still lands.
        """
        from orchestrator.merge_lane.types import InflightVerifyResult, MergeOutcome

        def _red_task(_git_ops):
            async def _body():
                return InflightVerifyResult(
                    outcome=MergeOutcome('blocked', reason='head verify red (flake)'),
                    merge_wt=None,
                    spec_warm=False,
                )
            return asyncio.get_running_loop().create_task(_body())

        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-red.db',
            head_task_factory=_red_task,
        )
        await asyncio.sleep(0)  # let the red verdict actually land
        assert s['head_task'].done()
        s = await _adopt_and_land(s)

        head_outcome = s['reqs']['100'].result.result()
        assert head_outcome.status == 'done', (
            f'a red head verdict must not survive a green tip; got {head_outcome!r}'
        )
        tip = _tips_vouch(s)
        by_branch = {r['branch']: r for r in _finalized_rows(s['db_path'])}
        assert _vouching(by_branch['100']) == (tip.request_id, tip.merge_sha, tip.host), (
            'the declined-red head landed on the tip\'s verdict, not its own'
        )
        assert await _rev_parse(s['repo'], 'main') == s['chain'].tip
        for tid in ('101', *_DELTA_LINKS):
            assert s['reqs'][tid].result.result().status == 'done'

    # ── step-15 (review fix #4): a DELIVERED head is not δ's to retract ──────

    async def test_a_head_whose_outcome_was_already_delivered_is_not_adopted(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) Future already resolved ⇒ `_adopt_contained_entries` declines.

        Decision #3 makes the tip authoritative for an UNDECIDED head; it is
        not a licence to RETRACT an outcome the workflow has already been
        handed.  Today the only guard is `head.verify_task is None`
        (merge_queue.py:19099) — nothing looks at the request future — so the
        three terminal resolve-then-return paths produce a head that is adopted
        after its `MergeOutcome('blocked')` was already delivered.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-delivered.db',
            head_task_factory=_delivered_terminal_task('dead/hung verify cap-out x3'),
        )
        await _deliver_terminal_blocked(s, 'dead/hung verify cap-out x3')
        worker, head = s['worker'], s['head_entry']

        adopted = await worker._adopt_contained_entries(s['spec_slot'], _tips_deep_vouch(s))

        assert adopted == (), (
            'a head whose outcome is already delivered must not be adopted; '
            f'got {adopted!r}'
        )
        assert head.lands_on_vouch is False, (
            '`lands_on_vouch` is what makes _finalize_inflight skip the fail '
            'arm — it must stay unset for a delivered head'
        )
        assert head.verify_task is not None, (
            'the decline must leave the entry untouched: nulling verify_task '
            'would push it onto the PASS arm by the other route'
        )
        assert head.lease is not None, 'nothing was torn down, so nothing was released'

    async def test_a_delivered_head_never_advances_main_and_keeps_its_verdict(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b)+(c) The ordinary fail arm runs; main never sees its merge commit.

        Today `lands_on_vouch` skips the fail arm, the PASS arm CASes the head's
        merge commit onto main from `entry.merge_wt` — the ephemeral path those
        three terminal routes already `_dispose_verify_worktree()`d — and
        `_resolve_or_drop_abandoned` then SILENTLY DROPS the resulting `'done'`
        onto the already-resolved future.  Net effect: the branch lands on main
        while the workflow is told BLOCKED and can be escalated, re-dispatched
        or marked failed for work that is already on main.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-delivered-fin.db',
            head_task_factory=_delivered_terminal_task('Verification error: boom'),
        )
        delivered = await _deliver_terminal_blocked(s, 'Verification error: boom')
        s = await _adopt_and_land(s)

        assert s['head_advanced'] is False, (
            'the head must take the ordinary FAIL/skip arm, not the PASS arm'
        )
        assert all(call[0] != s['head_mc'] for call in s['adv']), (
            'main must never be advanced to a declined head\'s merge commit; '
            f'advance_main calls: {[(c[0][:8], (c[1] or "")[:8]) for c in s["adv"]]}'
        )
        # (c) the disposed worktree is never threaded into a CAS advance.
        assert all(call[2] != s['head_item'].merge_wt for call in s['adv']), (
            'the fail arm exists so the already-disposed ephemeral worktree '
            'never reaches advance_main'
        )
        assert s['reqs']['100'].result.result() is delivered, (
            'the delivered outcome is the workflow\'s; nothing may overwrite it'
        )
        by_branch = {r['branch']: r for r in _finalized_rows(s['db_path'])}
        assert by_branch['100']['state'] == 'blocked'
        assert by_branch['100']['landed_via_chain'] is None
        assert _vouching(by_branch['100']) == (None, None, None), (
            'a delivered head is never adopted, so it names no verdict'
        )

    async def test_no_link_is_cased_against_the_declined_heads_merge_commit(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) Decision #9: nothing lands on a base that never reached main.

        The tip's `expected_main` IS the declined head's merge commit, so the
        tip's FIRST CAS is refused and the walk over `chain.links` is not
        reached from it.

        PLAN PREMISE CORRECTED (step-15 (d) predicted every link would stay
        queued): it does not, and δ neither introduces nor may bypass the
        reason.  `cas_failed` is TRANSIENT — merge_queue.py:20296-20305
        re-anchors `item.base_sha` to `get_main_sha()` and retries, so the tip
        lands one attempt later against REAL main and the prefix follows it.
        What decision #9 actually forbids, and what is pinned here, is a link
        CASed against a base no `advance_main` ever put on main: every link's
        `expected_main` is its PREDECESSOR'S landed sha, and `head_mc` is not
        among them.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-delivered-cas.db',
            head_task_factory=_delivered_terminal_task('lane cap-out #1'),
        )
        await _deliver_terminal_blocked(s, 'lane cap-out #1')
        s = await _adopt_and_land(s)
        link_shas = [mc for _tid, mc in s['chain'].links]

        assert s['adv'][0] == (s['spec_mc'], s['head_mc'], s['adv'][0][2]), (
            'the tip must first try its real base — the head\'s merge commit'
        )
        assert s['adv'][1][:2] == (s['spec_mc'], s['main_sha']), (
            'that CAS must be REFUSED, so the retry re-anchors onto real main'
        )
        assert [c[0] for c in s['adv'][1:]] == [s['spec_mc'], *link_shas]
        assert [c[1] for c in s['adv'][2:]] == [s['spec_mc'], *link_shas[:-1]], (
            'each link CASes against its predecessor\'s landed sha, never '
            'against the head\'s un-landed merge commit'
        )
        assert s['head_mc'] not in [c[1] for c in s['adv'][1:]]

    async def test_a_red_head_with_an_unresolved_future_is_still_adopted(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """CONTRAST — the guard keys on DELIVERY, not on the verdict being red.

        Same head shape as the delivered case in every respect but one: the
        request future is still pending.  That is the genuine "Head-fail +
        tip-pass" boundary row, and it must still be adopted-and-declined — a
        guard that keyed on `vr.outcome is not None` instead would silently
        re-strand the whole prefix behind a verdict the green tip outranks.
        """
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-red-unresolved.db',
            head_task_factory=_delivered_terminal_task('head verify red (flake)'),
        )
        await asyncio.sleep(0)
        assert s['head_task'].done()
        assert not s['reqs']['100'].result.done(), 'future deliberately UNresolved'

        adopted = await s['worker']._adopt_contained_entries(s['spec_slot'], _tips_deep_vouch(s))

        assert adopted == (s['head_entry'],)
        assert s['head_entry'].lands_on_vouch is True

    async def test_a_head_still_verifying_is_still_adopted(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """CONTRAST — an UNDECIDED head is exactly what decision #3 is about."""
        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-still-verifying.db',
        )
        assert not s['head_task'].done()
        assert not s['reqs']['100'].result.done()

        adopted = await s['worker']._adopt_contained_entries(s['spec_slot'], _tips_deep_vouch(s))

        assert adopted == (s['head_entry'],)
        assert s['head_entry'].lands_on_vouch is True
        assert s['head_entry'].vouch == _tips_deep_vouch(s)
        assert s['head_entry'].verify_task is None, 'torn down, per topology 1'

    async def test_a_non_speculative_tip_adopts_nothing_ahead_of_it(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """A non-speculative tip is built on main, so its tree contains no entry ahead of it.

        When the chained item IS the head (PRD D5), the only entry that can sit
        ahead of it in ``_inflight`` is a vacated one: here I0, whose own verify
        requeued its request, still head-of-line and awaiting finalize.  It must
        not be marked adopted.
        """
        import dataclasses

        from orchestrator.merge_lane.tested_tree import TreeMember, resolve_tested_tree
        from orchestrator.merge_lane.types import (
            InflightEntry,
            InflightEntrySlot,
            InflightStatus,
            InflightVerifyResult,
        )

        def _requeued_verify(_git_ops) -> asyncio.Future:
            done = asyncio.get_running_loop().create_future()
            done.set_result(InflightVerifyResult(
                outcome=None, merge_wt=None, status=InflightStatus.REQUEUED,
            ))
            return done

        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-non-spec-tip.db',
            head_task_factory=_requeued_verify,
        )
        requeued = s['head_entry']
        requeued.lease = None
        requeued.status = InflightStatus.REQUEUED
        assert requeued.vacated
        chained_head = dataclasses.replace(
            s['spec_item'], speculative=False, permit=None, base_sha=s['main_sha'],
        )
        own = TreeMember(
            request_id=chained_head.request.request_id, task_id='101',
            merge_commit=s['spec_mc'], tip=chained_head.merged_branch_tip, own=True,
        )
        chained_slot = InflightEntrySlot(InflightEntry(
            item=chained_head, lease=None, verify_task=None,  # type: ignore[arg-type]
            merge_wt=chained_head.merge_wt, was_speculative=False,
        ))
        chained_slot.publish_tree(resolve_tested_tree(
            base_commit=s['main_sha'], base_on_main=True, live_trees=(), own_members=(own,),
        ))

        adopted = await s['worker']._adopt_contained_entries(chained_slot, _tips_deep_vouch(s))

        assert adopted == ()
        assert requeued.lands_on_vouch is False
        assert requeued.status is InflightStatus.REQUEUED


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestHeadCancelLeavesTheLaneIdle:
    """(d) BOTH BUSY axes read IDLE after the cancel — 3071's precondition."""

    async def test_both_lease_axes_are_free_after_a_local_head_cancel(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The flock axis AND the fixed-key rendezvous axis, independently.

        A LOCAL head is clean BY CONSTRUCTION — cancelling its task unwinds
        `GitOps.merge_verify_lease`'s finally, which does BOTH releases — but
        "by construction" is exactly the kind of claim that rots silently, and
        3071's admission guard reads the lane BUSY and defers the FLEET if it
        is wrong.  Held for real, then measured for real.
        """
        from orchestrator.verify_cancel import (
            lane_lock_holder_pids_strict,
            lane_lock_path,
            read_lock_holder_pgid,
        )

        started = asyncio.Event()

        def _leased_task(git_ops):
            # The scene hands its own GitOps to the factory, so the head's
            # verify holds the SAME `_merge-verify` lane lock a real local
            # verify would — no module-attribute patching needed.
            return _head_verify_task(
                lease_ctx=git_ops.merge_verify_lease(), started=started,
            )

        s = await _head_and_prefix_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-head-lease.db',
            head_task_factory=_leased_task,
        )
        git_ops = s['git_ops']
        await asyncio.wait_for(started.wait(), timeout=30)
        lock_path = lane_lock_path(git_ops.persistent_merge_worktree_path)
        # Staging check: the lane really IS busy on both axes before δ acts,
        # so the post-cancel assertions cannot pass vacuously.
        assert git_ops._merge_verify_lease_active() is True
        assert os.getpid() in lane_lock_holder_pids_strict(lock_path)

        await s['worker'].verify_dispatch.run_inflight_verify(
            s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
        )

        assert read_lock_holder_pgid(git_ops.worktree_base) is None, (
            'the fixed-key holder rendezvous must be cleared — '
            'reset_persistent_merge_worktree reads it FAIL-CLOSED'
        )
        assert git_ops._merge_verify_lease_active() is False
        assert lane_lock_holder_pids_strict(lock_path) == [], (
            'the kernel flock axis must be free — this is the ONLY axis '
            'warm-lane-lock-guard.sh measures'
        )
        # And the predicate `reset_persistent_merge_worktree` consumes
        # FAIL-CLOSED agrees, which is the whole point of asserting the
        # rendezvous axis separately from the flock one.
        assert git_ops._merge_verify_lease_active() is False


def _spy_release_or_cleanup(
    worker: SpeculativeMergeWorker, monkeypatch,
) -> list[tuple[Path | None, bool]]:
    """Record every ``(merge_wt, spec_warm)`` pair the release router is given.

    Passthrough, on the INSTANCE: the routing decision is the thing under test
    (a warm lane must be RELEASED to the pool, a cold one REMOVED), so the real
    routing has to still happen for the on-disk assertions to mean anything.
    """
    calls: list[tuple[Path | None, bool]] = []
    real = worker._release_or_cleanup

    async def _recording(merge_wt, *, spec_warm):
        calls.append((merge_wt, spec_warm))
        return await real(merge_wt, spec_warm=spec_warm)

    monkeypatch.setattr(worker, '_release_or_cleanup', _recording)
    return calls


def _spy_promote_warm_base_if_due(git_ops: GitOps, monkeypatch) -> list[tuple[Path, str | None]]:
    """Record ``promote_warm_base_if_due`` offers; STUBBED, not passthrough.

    What is under test is which lane and which build a landing offers, not
    what the promote does with them.
    """
    calls: list[tuple[Path, str | None]] = []

    async def _recording(lane, built_commit):
        calls.append((lane, built_commit))

    monkeypatch.setattr(git_ops, 'promote_warm_base_if_due', _recording)
    return calls


def _warm_head_git_config(**extra) -> GitConfig:
    """A GitConfig whose LOCAL head verify performs the warm swap.

    ``persistent_merge_worktree_safety_valve_every_n`` is left at its default
    0 (disabled) deliberately: at any positive value the FIRST attempt — the
    only one these scenes run — would be the valve's own cold round and the
    swap would never happen, making every assertion here vacuous.
    """
    return _make_spec_git_config(
        on=True, persistent_merge_worktree=True, **extra,
    )


async def _adopted_warm_head_scene(
    git_repo: Path, tmp_path: Path, monkeypatch, *,
    db_name: str,
    git_config: GitConfig | None = None,
    head_speculative: bool = False,
    head_popped_for_finalize: bool = False,
) -> dict:
    """A head whose REAL ``_run_inflight_verify`` warm-swapped, then parked.

    This is the shape review fix #3 is about, and NO other scene in this module
    produces it: every other head here is a stand-in coroutine that never runs
    ``_run_inflight_verify`` at all, so its ``InflightEntry.merge_wt`` and the
    worktree its verify actually holds are trivially the same path.  Here they
    DIVERGE — the warm swap replaced the ephemeral ``_merge-<uuid>`` with the
    persistent ``_merge-verify`` lane (or a pooled ``_spec-`` lane), deregistered
    the ephemeral from the liveness ledger, and ``git worktree remove``d it —
    which is exactly the production LOCAL path (merge_queue.py's warm-swap
    block) and exactly what δ's ``vr is None`` adoption then has to land from.

    Adds ``post_verify_wt``: the worktree the head's verify is REALLY sitting
    in, read off the verify PORT the lane called rather than asserted from the
    config, so the scene cannot silently stop swapping.
    """
    parked = asyncio.Event()

    async def _real_head_verify(scene: dict):
        task = asyncio.ensure_future(
            scene['worker'].verify_dispatch.run_inflight_verify(
                scene['head_item'], scene['head_lease'],
                verify_wt=scene['head_entry'].verify_wt,
            )
        )
        # Waiting for the PARK (not sleeping) is what makes the swap an
        # established fact before anything else in the scene runs.
        await asyncio.wait_for(parked.wait(), timeout=DEEP_LANDING_PARK_WAIT_SECS)
        return task

    s = await _head_and_prefix_scene(
        git_repo, tmp_path, monkeypatch, db_name=db_name,
        git_config=git_config if git_config is not None else _warm_head_git_config(),
        head_speculative=head_speculative,
        head_popped_for_finalize=head_popped_for_finalize,
        park_verify_for={'100'},
        parked=parked,
        late_head_task_factory=_real_head_verify,
    )
    head_calls = [c for c in s['verifier'].verify_calls if c.task_id == '100']
    assert len(head_calls) == 1, 'the head verify must have reached the park'
    post_verify_wt = head_calls[0].worktree
    assert post_verify_wt is not None
    assert post_verify_wt != s['head_item'].merge_wt, (
        'staging check: the warm swap must actually have swapped, or every '
        'assertion in this class passes vacuously'
    )
    assert post_verify_wt.is_dir(), 'the post-verify lane is live on disk'
    assert not s['head_item'].merge_wt.exists(), (
        'staging check: the pre-verify ephemeral is GONE — _acquire_warm_'
        'verify_worktree cleaned it up the moment the lane took the commit'
    )
    s['post_verify_wt'] = post_verify_wt
    return s


async def _adopt_head_only(
    s: dict,
    *,
    timeout: float = DEEP_LANDING_ADOPT_WAIT_SECS,
    on_park: Callable[[], object] = lambda: None,
    after_adoption: Callable[[], Awaitable[object]] | None = None,
) -> dict:
    """Run the adopting exit, then finalize ONLY the head.

    :func:`_adopt_and_land` also finalizes the speculative entry, whose
    ``expected_main`` is the head's ORIGINAL merge commit — correct in the
    clean scene, but not after the head has had to rebase.  A test about the
    head's retry loop therefore stops here.  *on_park* runs each time the
    rebased head parks on its gate re-verify.  *after_adoption* runs between
    the tip's verdict and the head's finalize: a main moved before the verdict
    adopts nothing (task 10995), so a scene about an adopted head losing its
    CAS moves main there.
    """
    worker = s['worker']
    s['verify_result'] = await worker.verify_dispatch.run_inflight_verify(
        s['spec_item'], _local_lease(), chain=s['chain'], entry_slot=s['spec_slot'],
    )
    assert s['head_entry'].lands_on_vouch, 'staging: the tip must have adopted the head'
    if after_adoption is not None:
        await after_adoption()
    s['head_advanced'] = await asyncio.wait_for(
        finalize_through_gate(worker, s['head_entry'], on_park=on_park),
        timeout=timeout,
    )
    await asyncio.sleep(0)
    return s


async def _land_outside_the_stack(repo: Path) -> None:
    """Fast-forward main onto a commit no in-flight tree holds."""
    await _create_branch_editing(repo, 'task/199', 'z.txt', 'edit-199\n')
    await _merge_commit_off_main(repo, 'task/199', '199')
    await _run(['git', 'merge', '--ff-only', 'task/199'], cwd=repo)


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestAdoptedHeadLandsWithThePostVerifyWorktree:
    """(review fix #3) An adopted head lands from its POST-verify worktree.

    ``InflightEntry.merge_wt`` is written ONCE, at construction, from
    ``item.merge_wt`` — the PRE-verify fact, as its own field doc says.  δ made
    ``vr is None`` a PRODUCTION path for an adopted head in BOTH topologies
    (topology 1 nulls ``verify_task``; topology 2 sets ``vr = None`` in the
    ``except asyncio.CancelledError`` handler), so the
    ``merge_wt is None and entry.lands_on_vouch`` fallback hands the PASS arm a
    path the warm swap already DEREGISTERED and REMOVED.

    Four consequences, each pinned below: the D10 warm-base refresh silently
    stops firing, the real warm lane never reaches the release path (leaked)
    while a dead path is "removed", the CAS retry loop runs ``git rebase``
    against a nonexistent cwd, and the shadow-compare cadence is fed from a
    corpse.
    """

    async def test_advance_main_gets_the_live_post_verify_worktree(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The cwd threaded into ``advance_main`` must EXIST.

        ``advance_main``'s retry loop is the consumer: ``git rebase`` /
        ``git reset --hard`` / ``git merge`` all run with ``cwd=merge_worktree``,
        and ``_run`` raises :class:`WorktreeMissing` on a cwd that is not a
        directory.  A dead handle is therefore not a cosmetic wrong-path — it
        is a landing that cannot retry.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-head.db',
        )
        await _adopt_and_land(s)

        head_call = s['adv'][0]
        assert head_call[0] == s['head_mc'], 'staging: first advance is the head'
        threaded = head_call[2]
        assert threaded == s['post_verify_wt'], (
            f'the adopted head must land from the post-verify lane '
            f'{s["post_verify_wt"]}, not the pre-verify handle {threaded}'
        )
        assert threaded is not None and threaded.is_dir(), (
            'advance_main was handed a cwd that does not exist — its retry '
            'loop would raise WorktreeMissing instead of rebasing'
        )

    async def test_an_adopted_head_offers_no_build_for_promotion(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """An adopted head's own verify never passed, so its lane may hold a
        partial build: it offers the post-verify lane with no build (task 6696
        ruling 1 condition (1)), never the pre-verify ``_merge-<uuid>``.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-refresh.db',
        )
        offers = _spy_promote_warm_base_if_due(s['git_ops'], monkeypatch)
        await _adopt_and_land(s)

        assert s['post_verify_wt'].name == PERSISTENT_MERGE_WORKTREE_NAME, (
            'staging check: this scene really is on the serial warm lane'
        )
        assert [offer for offer in offers if offer[0] == s['post_verify_wt']] == [(s['post_verify_wt'], None)]

    async def test_the_release_router_gets_the_warm_lane_not_the_corpse(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Both halves of the routing bug, in one place.

        Today the pre-verify path is handed to ``_release_or_cleanup`` with
        ``spec_warm=False`` — a ``git worktree remove`` against a path that was
        already removed — while the lane the verify ACTUALLY held never reaches
        the release path at all.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-release.db',
        )
        released = _spy_release_or_cleanup(s['worker'], monkeypatch)
        await _adopt_and_land(s)

        assert (s['post_verify_wt'], True) in released, (
            f'the warm lane {s["post_verify_wt"]} must be released as WARM; '
            f'the release router only ever saw {released}'
        )
        assert not any(
            wt == s['head_item'].merge_wt for wt, _ in released
        ), (
            'the deregistered pre-verify ephemeral must not be handed to the '
            f'release router at all; saw {released}'
        )

    async def test_a_cas_losing_adopted_head_can_still_rebase(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """Main moved under the head — the retry loop needs a live cwd.

        With the pre-verify corpse threaded through, ``advance_main``'s first
        ``git rebase`` raises :class:`WorktreeMissing` out of the whole
        finalize; before the ``_run`` pre-flight typed that error it degraded to
        ``'not_descendant'``, i.e. a permanently blocked branch.  Either way the
        landing is lost for a reason that has nothing to do with the merge.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-cas.db',
        )

        # Main advances past the head's merge commit after the adoption, exactly
        # as a concurrent direct-to-main landing would.
        await _adopt_head_only(s, after_adoption=lambda: _land_outside_the_stack(git_repo))

        outcome = s['reqs']['100'].result.result()
        assert outcome.status == 'done', (
            f'the adopted head must survive a lost CAS race by rebasing in '
            f'its live lane; got {outcome.status} / {outcome.reason!r}'
        )

    async def test_a_gated_adopted_head_still_heads_the_frozen_prefix(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """An adopted head has no verify task, and while it waits on its gate,
        and then while its rebased commit re-verifies as a dispatch, it must
        still head the frozen prefix (tasks 6155, 8525).

        Read off the verify task alone, the prefix drops it there: a follower
        then reads as the head, and dispatch reads no verify in flight.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-gated-prefix.db',
        )
        prefixes: list[tuple[str, ...]] = []

        await _adopt_head_only(
            s, on_park=lambda: prefixes.append(s['worker'].frozen_prefix()),
            after_adoption=lambda: _land_outside_the_stack(git_repo),
        )

        head_id = s['reqs']['100'].request_id
        assert prefixes, 'staging: main moved, so the adopted head must park on its gate'
        assert [p[:1] for p in prefixes] == [(head_id,)] * len(prefixes), prefixes
        assert s['reqs']['100'].result.result().status == 'done'

    async def test_a_warm_spec_lane_head_goes_back_to_the_pool(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The ``_spec-`` variant: a POOL lane must be released, never removed.

        A head at ``_inflight[0]`` in a three-slot round is itself speculative,
        so its warm swap routes to ``merge_spec_warm_lane_pool`` and comes back
        ``warm=True``.  Routing that lane through the cold arm would
        ``git worktree remove`` a pool member — a permanently lost slot, the
        precise hazard ``_release_or_cleanup``'s "WHICH ONE DO I CALL?" rule
        exists to prevent.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-spec.db',
            git_config=_make_spec_git_config(on=True),   # pool ON, persistent OFF
            head_speculative=True,
        )
        assert s['post_verify_wt'].name.startswith('_spec-'), (
            'staging check: the head really did route to the spec pool'
        )
        released = _spy_release_or_cleanup(s['worker'], monkeypatch)
        await _adopt_and_land(s)

        assert (s['post_verify_wt'], True) in released, (
            f'the pooled lane must be released WARM; saw {released}'
        )
        assert s['post_verify_wt'].is_dir(), (
            'a released pool lane stays on disk (FREE, target/ retained) — '
            'it must not have been git worktree remove-d'
        )

    async def test_topology_two_lands_from_the_same_live_lane(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The COMMON topology: head already popped, parked on its await.

        Here ``vr = None`` comes from the ``except asyncio.CancelledError``
        handler rather than from ``verify_task = None``, so it is a genuinely
        separate route into the same fallback and needs its own pin.
        """
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-topo2.db',
            head_popped_for_finalize=True,
        )
        await _adopt_and_land(s)

        threaded = s['adv'][0][2]
        assert threaded == s['post_verify_wt'], (
            f'topology 2 must land from the post-verify lane too; got {threaded}'
        )
        assert threaded is not None and threaded.is_dir()

    async def test_the_shadow_compare_still_fires_for_the_adopted_head(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """The warm-vs-cold cadence must not skip an adopted-head landing.

        NOTE on the map: an adopted head's per-test ``warm_results`` map is
        legitimately EMPTY — its verify was torn down mid-flight, so
        ``build_warm_shadow_results`` never ran and there is nothing truthful to
        thread.  That is the MAP-LESS population task 2886 deliberately kept
        samplable (it routes to the COARSE compare instead of being dropped),
        so what has to hold is that the scheduler is still CALLED, for the
        commit that actually landed.
        """
        calls: list[tuple] = []

        async def _recording(worker, git_ops, req, merge_commit, **kwargs):
            calls.append((req.task_id, merge_commit, kwargs.get('warm_results')))

        monkeypatch.setattr(
            'orchestrator.merge_lane.worker._maybe_schedule_shadow_compare', _recording,
        )
        s = await _adopted_warm_head_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-warm-shadow.db',
        )
        await _adopt_and_land(s)

        head_calls = [c for c in calls if c[0] == '100']
        assert len(head_calls) == 1, (
            f'the adopted head must still reach the shadow-compare cadence; '
            f'saw {calls}'
        )
        assert head_calls[0][1] == s['head_mc']


class TestRemoteCancelClearsTheHolderRendezvous:
    """(e) `cancel-verify` closes the merge-worker-initiated leak — SAFELY.

    Sync class, deliberately: pytest-asyncio is STRICT here and a sync
    ``test_*`` inside an ``@pytest.mark.asyncio`` class is an ERROR.

    THE STAKE, stated once for the whole class.  ``cli.py:607-622`` shows the
    fixed key's owner writes it ONLY when it won the build-lane flock, and
    clears it only in its OWN ``finally`` — so at any moment the key routinely
    names a DIFFERENT, live verify than the one a given cancel is aimed at.
    Clearing it then makes ``GitOps._merge_verify_lease_active`` fail-OPEN
    (``read_lock_holder_pgid`` -> ``None`` -> "not held"): the typed
    ``MergeVerifyLeaseHeld`` diagnosis ``reset_persistent_merge_worktree``
    raises is lost, and — per the adoption teardown's LEASE
    CLEANLINESS paragraph — DF-3071's admission guard reads ``_merge-verify``
    as IDLE while a verify is live, so the fleet REDEPLOYS over it instead of
    deferring.  That is strictly worse than the wedged-lane risk the clear was
    added to remove.

    ``cancel_request`` returns 0 for FOUR distinct cases, only ONE of which
    killed anything: a successful kill, ``FileNotFoundError``
    (verify_cancel.py:287-288), corrupt/unparseable content (290-295), and
    ``pgid <= 0`` (297-301).  The absent-file case is the COMMON one — a
    verify-merge that completes normally removes its own per-request pgid file
    in its ``finally``, so a cancel racing normal completion (exactly the race
    δ's head teardown creates) kills nothing at all and then, on rc alone,
    would unlink whichever pgid the shared key currently names.  rc == 0 is
    therefore NOT evidence that anything was killed: the clear must be gated on
    IDENTITY — the key names the process this cancel actually SIGKILLed.
    """

    @staticmethod
    def _invoke(
        tmp_path: Path, monkeypatch, *,
        holder_pgid: int | None,
        request_content: str | None,
        rc_override: int | None = None,
        request_id: str = 'delta-head-req',
    ):
        """Run ``cancel-verify`` for real with the SIGKILL sweep declawed.

        The REAL ``cancel_request`` runs — that is the point, all four of its
        return-0 paths are under test — but ``kill``/``killpg`` are spies, so
        no signal ever leaves the test process.  Returns
        ``(result, worktree_base, signalled_pids)``.
        """
        from unittest.mock import MagicMock

        from click.testing import CliRunner

        from orchestrator import cli as cli_module
        from orchestrator import cli_config
        from orchestrator.cli import main
        from orchestrator.config import OrchestratorConfig
        from orchestrator.verify_cancel import cancel_request as real_cancel_request
        from orchestrator.verify_cancel import pgid_file, write_lock_holder_pgid

        worktree_base = tmp_path / '.worktrees'
        worktree_base.mkdir(exist_ok=True)
        if holder_pgid is not None:
            write_lock_holder_pgid(worktree_base, holder_pgid)

        pgf = pgid_file(worktree_base, request_id)
        if request_content is not None:
            pgf.parent.mkdir(parents=True, exist_ok=True)
            pgf.write_text(request_content)

        signalled: list[int] = []

        def _declawed(path, **kwargs):
            if rc_override is not None:
                return rc_override
            return real_cancel_request(
                path,
                ppid_map_provider=dict,
                kill=lambda pid, _sig: signalled.append(pid),
                killpg=lambda pgid, _sig: signalled.append(pgid),
                **kwargs,
            )

        monkeypatch.setattr(cli_module, 'cancel_request', _declawed)
        monkeypatch.setattr(
            cli_config, 'load_config',
            lambda _: OrchestratorConfig(project_root=tmp_path),
        )
        mock_git_ops = MagicMock()
        mock_git_ops.worktree_base = worktree_base
        monkeypatch.setattr(
            'orchestrator.git_ops.GitOps', MagicMock(return_value=mock_git_ops),
        )
        cfg_file = tmp_path / 'config.yaml'
        cfg_file.write_text('')

        r = CliRunner().invoke(main, [
            'cancel-verify', '--request-id', request_id,
            '--config', str(cfg_file),
        ])
        return r, worktree_base, signalled

    def test_clears_the_key_when_it_names_the_process_it_just_killed(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) The real δ case: the SIGKILLed verify WAS the lane holder.

        `cancel_request`'s SIGKILL skips that process's own `finally` — the one
        that would have called `remove_lock_holder_pgid` — so the caller must
        perform the clear on its behalf.  Only here: the key demonstrably names
        the victim, so clearing it states a truth (that pgid is dead) rather
        than a guess.
        """
        from orchestrator.verify_cancel import (
            LOCK_HOLDER_PGID_KEY,
            pgid_file,
            read_lock_holder_pgid,
        )

        victim = 424242
        r, wb, signalled = self._invoke(
            tmp_path, monkeypatch,
            holder_pgid=victim, request_content=str(victim),
        )

        assert r.exit_code == 0, r.output
        assert victim in signalled, (
            'the identity gate is only meaningful if this cancel really did '
            f'sweep the victim; signalled={signalled}'
        )
        assert read_lock_holder_pgid(wb) is None, (
            'cancel-verify must clear the fixed-key holder rendezvous the '
            'SIGKILLed verify-merge could not clear itself'
        )
        assert not pgid_file(wb, LOCK_HOLDER_PGID_KEY).exists()

    def test_leaves_the_key_alone_when_there_was_nothing_to_cancel(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) No per-request pgid file -> rc 0, but NOTHING was killed.

        This is the COMMON rc == 0 case, not an exotic one: a verify-merge that
        finishes normally removes its own per-request file, so a cancel racing
        normal completion lands here.  The shared key at that moment names
        whichever verify currently holds the build-lane flock — very plausibly
        a live one on another request — and unlinking it would fail-OPEN the
        lease read for that live verify.
        """
        from orchestrator.verify_cancel import read_lock_holder_pgid

        holder = os.getpgrp()
        r, wb, signalled = self._invoke(
            tmp_path, monkeypatch, holder_pgid=holder, request_content=None,
        )

        assert r.exit_code == 0, r.output
        assert signalled == [], 'nothing to cancel means nothing signalled'
        assert read_lock_holder_pgid(wb) == holder, (
            'rc == 0 with no per-request pgid file killed NOTHING — clearing '
            'the shared key here fail-OPENs the lease read for a live verify'
        )

    def test_leaves_the_key_alone_when_it_names_a_different_live_verify(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """(c) Killed P, but the key names a different, LIVE pgid Q.

        The key is SHARED and fixed — one filename for the whole host — so the
        run that owns it is whichever one last won the build-lane flock, not
        necessarily the request being cancelled.  Q here is this test's own
        process group: unambiguously alive, and unambiguously not the victim.
        """
        from orchestrator.verify_cancel import read_lock_holder_pgid

        live_other = os.getpgrp()
        victim = 424242
        assert victim != live_other
        r, wb, signalled = self._invoke(
            tmp_path, monkeypatch,
            holder_pgid=live_other, request_content=str(victim),
        )

        assert r.exit_code == 0, r.output
        assert victim in signalled
        assert read_lock_holder_pgid(wb) == live_other, (
            'the cancel killed a different process than the one the shared key '
            'names — clearing it tells every reader the lane is free while a '
            'live verify still holds it'
        )

    def test_leaves_the_key_alone_when_the_per_request_file_was_corrupt(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d1) Unparseable content -> verify_cancel.py:290-295 returns 0.

        The corrupt file is removed and rc is 0, but no signal was ever sent:
        there was no pgid to send one to.
        """
        from orchestrator.verify_cancel import read_lock_holder_pgid

        holder = os.getpgrp()
        r, wb, signalled = self._invoke(
            tmp_path, monkeypatch,
            holder_pgid=holder, request_content='not-an-int',
            request_id='delta-head-corrupt',
        )

        assert r.exit_code == 0, r.output
        assert signalled == []
        assert read_lock_holder_pgid(wb) == holder

    def test_leaves_the_key_alone_when_the_recorded_pgid_is_nonsensical(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d2) ``pgid <= 0`` -> verify_cancel.py:297-301 returns 0.

        0 would kill the caller's own group and negatives are invalid, so the
        file is treated as corrupt and removed without any kill.  Same rc, same
        absence of a victim, same conclusion for the shared key.
        """
        from orchestrator.verify_cancel import read_lock_holder_pgid

        holder = os.getpgrp()
        for content in ('0', '-1'):
            r, wb, signalled = self._invoke(
                tmp_path, monkeypatch,
                holder_pgid=holder, request_content=content,
                request_id=f'delta-head-pgid{content}',
            )
            assert r.exit_code == 0, r.output
            assert signalled == [], f'content={content!r} must kill nothing'
            assert read_lock_holder_pgid(wb) == holder, (
                f'content={content!r} is a nothing-to-cancel return-0 path'
            )

    def test_cancel_verify_leaves_the_rendezvous_alone_when_the_kill_failed(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        """A non-zero rc means a LIVE process refused SIGKILL — it still holds.

        Clearing the rendezvous then would tell `_merge_verify_lease_active`
        the lane is free while a live verify still owns it, converting a
        visible retry-or-escalate into a silent unprotected overlap.  Same
        fail-closed reasoning as the retained per-request pgid file.
        """
        from unittest.mock import MagicMock

        from click.testing import CliRunner

        from orchestrator import cli as cli_module
        from orchestrator import cli_config
        from orchestrator.cli import main
        from orchestrator.config import OrchestratorConfig
        from orchestrator.verify_cancel import (
            read_lock_holder_pgid,
            write_lock_holder_pgid,
        )

        worktree_base = tmp_path / '.worktrees'
        worktree_base.mkdir()
        write_lock_holder_pgid(worktree_base, os.getpgrp())

        monkeypatch.setattr(
            cli_config, 'load_config',
            lambda _: OrchestratorConfig(project_root=tmp_path),
        )
        mock_git_ops = MagicMock()
        mock_git_ops.worktree_base = worktree_base
        monkeypatch.setattr(
            'orchestrator.git_ops.GitOps', MagicMock(return_value=mock_git_ops),
        )
        monkeypatch.setattr(cli_module, 'cancel_request', lambda *a, **k: 3)
        cfg_file = tmp_path / 'config.yaml'
        cfg_file.write_text('')

        r = CliRunner().invoke(main, [
            'cancel-verify', '--request-id', 'delta-head-req',
            '--config', str(cfg_file),
        ])

        assert r.exit_code == 3
        assert read_lock_holder_pgid(worktree_base) == os.getpgrp()


# ═══════════════════════════════════════════════════════════════════════════
# step-11 RED — conservation: the walk consumes no per-item speculation permits
#
# THE δ-SPECIFIC HAZARD, stated once.  Every other landing path in this file
# lands an item that DISPATCHED: it acquired a `SpecPermit` from the
# speculation ledger (and possibly a `CapPermit` from the merge-ahead ledger),
# carried the token on its `InflightEntry`/`RealMergeItem`, and gives it back
# in `_finalize_inflight`'s single `finally`.  A chain LINK did none of that —
# it sat in a lane buffer for the whole round and never dispatched at all — so
# the walk lands k items while only ONE of them ever held a permit.
#
# That asymmetry is exactly what a "for symmetry" edit would break, in either
# direction: releasing a link's non-existent token raises AssertionError
# (merge_speculation_controller.py:213-239), and releasing the head's token
# once per landed item would over-release the semaphore, silently raising
# `slot_available` above `depth` and licensing more concurrent speculation than
# the operator configured.  Both are invisible to the landing assertions in
# TestInOrderCasWalk — they land the same four commits either way — which is
# why conservation gets its own oracle here.
#
# Note the SWALLOWING: `_land_chain_prefix`'s per-link `except Exception`
# contains a stray AssertionError rather than propagating it, so "no bad
# release happened" is NOT observable as a raised exception.  It is observable
# as (i) the landing running to completion instead of stopping short and
# (ii) the containment arm's WARNING never being logged — both asserted below.
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestChainWalkConsumesNoPermits:
    """A chain consumes no per-item speculation permits — only the head's."""

    async def _landing_scene(
        self, git_repo: Path, tmp_path: Path, monkeypatch, *,
        db_name: str, hook=None,
    ) -> dict:
        """Build the 4-item chain and drive it THROUGH ``_finalize_inflight``."""
        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name=db_name, advance_hook=hook,
        )
        s['advanced'] = await s['worker']._finalize_inflight(s['entry'])
        await asyncio.sleep(0)  # let every `_on_finalized` done-callback run
        return s

    async def test_a_full_landing_leaves_the_pipeline_quiescent(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) k+1 landings, then all six quiescence surfaces are green.

        The audits are gated on ``_running`` and on a REAL ``main_sha`` (both
        traps are documented on :func:`_assert_quiescent`), so both are
        supplied here rather than left to whatever the scene happened to leave
        behind — a stopped worker or an 'unknown' sha would make this pass
        vacuously instead of meaningfully.
        """
        s = await self._landing_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-conserve-full.db',
        )
        worker = s['worker']
        landed = ['101', *_DELTA_LINKS]

        assert [c[0] for c in s['adv']] == [
            s['head_mc'], *[mc for _tid, mc in s['chain'].links],
        ], 'the whole prefix must have landed before conservation means anything'

        # Asserted BEFORE the drain: a landed link that wrongly stayed buffered
        # would show up here, not be quietly drained away.
        assert _drain_residue(worker) == {_DELTA_TRUNCATOR}

        worker._running = True
        main_now = await _rev_parse(git_repo, 'main')
        _assert_quiescent(
            worker, main_now,
            [s['reqs'][t] for t in (*landed, _DELTA_TRUNCATOR)],
        )

    async def test_a_stale_cas_partial_landing_leaves_the_pipeline_quiescent(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) The identities survive a MID-WALK abort too.

        The abort path is where a half-updated accounting would hide: the
        prefix that landed is terminal, the links past the abort are still
        buffered and unresolved, and the two populations must not have been
        conflated.  Decision #9's "left exactly as they were" is asserted as
        the residue SET; conservation is asserted over the rest.
        """
        from orchestrator.git_ops import AdvanceOutcome

        s = await self._landing_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-conserve-abort.db',
            hook=_abort_hook_at(3, outcome=AdvanceOutcome('cas_failed')),
        )
        worker = s['worker']

        assert len(s['adv']) == 3, 'the walk must have stopped at the 3rd CAS'
        assert _drain_residue(worker) == {'103', '104', _DELTA_TRUNCATOR}

        worker._running = True
        main_now = await _rev_parse(git_repo, 'main')
        _assert_quiescent(
            worker, main_now,
            [s['reqs'][t] for t in ('101', *_DELTA_LINKS, _DELTA_TRUNCATOR)],
        )

    async def test_only_the_dispatching_items_permit_is_ever_released(
        self, git_repo: Path, tmp_path: Path, monkeypatch, caplog,
    ) -> None:
        """(c) THE hazard: one release, and it is the head's own token.

        The head is given a REAL ``SpecPermit`` first, so "released exactly
        once" is a claim about a token that genuinely exists rather than the
        vacuous zero an entry with ``permit=None`` would produce.  Four items
        land; exactly one permit comes back.

        A stray ``release`` for a link cannot surface as a propagated
        exception — the walk's per-link ``except Exception`` contains it — so
        it is caught here by its two visible shadows: the landing would stop
        short of four, and the containment arm would log.
        """
        import logging

        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-conserve-permit.db',
        )
        worker, entry = s['worker'], s['entry']

        before = _permit_census(worker)
        assert before['spec_available'] >= 1, (
            'the scene needs a free speculation slot to hand the head'
        )
        head_permit = await worker._speculation_ledger.acquire()
        entry.permit = head_permit

        spec_released: list = []
        cap_released: list = []
        _real_spec_release = worker._speculation_ledger.release
        _real_cap_release = worker._merge_ahead_ledger.release
        monkeypatch.setattr(
            worker._speculation_ledger, 'release',
            lambda p: (spec_released.append(p), _real_spec_release(p))[1],
        )
        monkeypatch.setattr(
            worker._merge_ahead_ledger, 'release',
            lambda p: (cap_released.append(p), _real_cap_release(p))[1],
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            await worker._finalize_inflight(entry)
            await asyncio.sleep(0)

        assert spec_released == [head_permit], (
            'the walk must release the DISPATCHING item\'s permit exactly once '
            'and no link\'s — a link never acquired one'
        )
        assert cap_released == [], 'no link ever held a merge-ahead cap permit'
        assert len(s['adv']) == 1 + len(s['chain'].links), (
            'the landing stopped short — a swallowed AssertionError from a '
            'release() on a non-live token looks exactly like this'
        )
        assert not [
            r for r in caplog.records if 'raised during its landing' in r.getMessage()
        ], 'the per-link containment arm fired — something raised inside the walk'

        after = _permit_census(worker)
        assert after['spec_live'] == before['spec_live'], (
            'the ledger must end the walk holding exactly the tokens it held '
            'before the head acquired one'
        )
        assert after['spec_available'] == before['spec_available']
        assert after['spec_available'] + len(after['spec_live']) == after['spec_depth']
        assert after['cap_available'] + len(after['cap_live']) == after['cap_depth']

    async def test_the_chain_build_and_verify_take_no_permits(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) The permit census is unmoved by the BUILD half as well.

        β acquires a worktree lane for the build (``acquire_chain_build_lane``)
        and nothing else — no speculation slot, no merge-ahead cap — and δ must
        not have quietly changed that while teaching the tip to adopt.  Read
        across both halves: the build itself, and the whole verify that follows.
        """
        s = await _prefix_scene_upto_finalize(
            git_repo, tmp_path, monkeypatch, db_name='delta-conserve-build.db',
        )

        assert s['permits_after_build'] == s['permits_before_build'], (
            'building a chain must not consume a permit — it takes a worktree '
            'lane and nothing else'
        )
        assert s['permits_after_verify'] == s['permits_before_build'], (
            'the tip verify must not consume a permit either'
        )

    async def test_the_chain_lane_is_released_exactly_once_on_the_adopting_exit(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(e) ChainResult's EXACTLY-once lane contract, on δ's new exit.

        γ shipped three exits through the release in ``_run_inflight_verify``'s
        ``finally``; δ adds the adopting fourth.  A double release would hand
        the same lane to two concurrent chain builds; a skipped one would
        starve the pool a lane per deep round.
        """
        s = await self._landing_scene(
            git_repo, tmp_path, monkeypatch, db_name='delta-conserve-lane.db',
        )

        assert [lane for lane, _warm in s['lane_releases']] == [s['chain'].lane], (
            'the adopting exit must return the chain lane exactly once'
        )


# ═══════════════════════════════════════════════════════════════════════════
# step-13 RED — δ END TO END: the task's USER-OBSERVABLE signal
#
# Everything above pins a seam.  This class is the only place the seams are
# driven the way production drives them — `VerifyDispatcher.dispatch` →
# `_deep_chain_placement` → `_run_inflight_verify` → `_finalize_inflight` →
# the walk — against a real repo whose main really moves.
#
# γ's `_DeepScene` (test_merge_queue_deep_dispatch.py:2208) stopped one call
# short of exactly this, and said so (:2266-2268: "this scene stops short of
# finalize (γ lands nothing)").  `_DeltaScene` below is that scene with the
# missing call restored, which is the whole of δ's addition to the round.
#
# Four properties, one per PRD row:
#   (a) ONE PASSING TIP LANDS k ITEMS IN ORDER, linear on main
#   (b) TIP FAIL LANDS NOTHING VIA THE CHAIN — and the item still lands later
#   (c) KILL SWITCH — at the shipped cap=0 the round is byte-identical
#   (d) HOT RELOAD — cap 0 -> 4 through the REAL `apply_reload`, no restart
# ═══════════════════════════════════════════════════════════════════════════


_DELTA_E2E_FOLLOWERS = ('102', '103', '104', '105', '106')
"""Five chainable followers, all editing DISJOINT files.

``queue_len`` is therefore 6 (five followers plus the head), so a ``cap`` of 4
is what binds and the built depth is a statement about the POLICY rather than
about the fixture's length.  Cleanliness is the point too: nothing truncates,
so a short landing can only ever be δ's doing.
"""


class _DeltaScene:
    """One repo + worker + queue, driven round after round THROUGH finalize.

    Cloned from γ's ``_DeepScene`` rather than imported — ``orchestrator/tests``
    has no ``__init__.py``, so a cross-module import would couple the two
    suites' collection order (the reason recorded in this module's docstring).

    The differences from γ's are the ones δ is:
      * every head item CASes against the REAL main sha of the moment
        (``base_sha=main_before``), because these rounds actually land;
      * ``round_`` continues into ``_finalize_inflight``;
      * each round takes its own head BRANCH, since a branch that has landed
        cannot produce a second merge commit.
    """

    def __init__(self, git_ops, config, worker, repo, store, db_path, queue) -> None:
        self.git_ops = git_ops
        self.config = config
        self.worker = worker
        self.repo = repo
        self.store = store
        self.db_path = db_path
        self.queue = queue
        self.calls: list[dict] = []
        self.built: list[dict] = []
        self.lane_releases: list[tuple] = []
        self.reqs: dict[str, MergeRequest] = {}
        self._round_no = 0

    async def enqueue(self, task_ids) -> None:
        """Put *task_ids* on the queue through the REAL enqueue chokepoint.

        ``enqueue_merge_request`` is what registers ``_on_finalized``, and
        ``merge_finalized`` has no other emit site (merge_queue.py:4763-4777) —
        so a scene that stuffed the lane buffers directly (γ's shortcut, valid
        for a scene that lands nothing) would make every landing assertion here
        blind to the payload δ exists to produce.
        """
        from orchestrator.merge_lane.intake import enqueue_merge_request

        for tid in task_ids:
            self.reqs[tid] = _make_req(tid, tid, self.config, self.repo)
            await enqueue_merge_request(self.queue, self.reqs[tid], self.store)
        self.worker._drain_queue_into_lanes()

    async def round_(
        self, *, tag: str, head_tid: str, req: MergeRequest | None = None,
    ) -> dict:
        """Drive ONE round: dispatch → verify → finalize.

        *req* re-dispatches an EXISTING request (the one a previous round put
        back) instead of picking the next one off the lane buffers — which is
        how a scenario asserts that the very same request lands on a later
        round's own verdict.

        Returns the recorded ``_run_inflight_verify`` kwargs plus the round's
        own facts (``'advanced'``, ``'main_before'``, ``'head_mc'``).
        """
        from orchestrator.merge_lane.types import MergeResult, RealMergeItem

        self._round_no += 1
        worker = self.worker
        main_before = await _rev_parse(self.repo, 'main')
        head_mc = await _merge_commit_off_main(
            self.repo, f'task/{head_tid}', f'{tag}-r{self._round_no}',
        )
        # The head leaves the buffers the way the merger takes it — it must not
        # still be queued when `chain_snapshot` runs, or it would chain itself.
        popped = req if req is not None else worker._intake.pop_next_pickable()
        assert popped is not None and popped.task_id == head_tid, (
            f'expected {head_tid} to be the pickable head, got '
            f'{None if popped is None else popped.task_id}'
        )
        wt = _ephemeral_merge_wt(self.git_ops, f'{tag}-r{self._round_no}')
        item = RealMergeItem(
            request=popped,
            merge_result=MergeResult(
                success=True, merge_commit=head_mc, merge_worktree=wt,
            ),
            merge_wt=wt,
            base_sha=main_before,   # this round really CASes against main
            speculative=True,       # slot 2 — chains whatever the frontier holds (PRD D5)
        )
        entry = await worker.verify_dispatch.dispatch(item)
        assert entry is not None, 'dispatch must not decline: a host is free'
        assert entry.verify_task is not None
        await entry.verify_task
        advanced = await worker._finalize_inflight(entry)
        await asyncio.sleep(0)  # let every `_on_finalized` done-callback run

        rec = self.calls[-1]
        rec.update({
            'round': self._round_no, 'item': item, 'advanced': advanced,
            'main_before': main_before, 'head_mc': head_mc, 'req': popped,
        })
        if entry.lease is not None:
            await worker._host_allocator.release(entry.lease)
        return rec


async def _make_delta_scene(
    repo: Path, tmp_path: Path, monkeypatch, *,
    chain_cap: int, script: list[bool], db_name: str,
    heads: tuple[str, ...] = ('101',),
) -> _DeltaScene:
    """Build a finalize-capable scene whose verify returns *script* in order."""
    from orchestrator.event_store import EventStore

    git_ops = _make_git_ops(repo, size=2)
    config = _make_config(repo, chain_cap=chain_cap)
    for tid in (*heads, *_DELTA_E2E_FOLLOWERS):
        await _create_branch_editing(repo, f'task/{tid}', f'f{tid}.txt', f'edit-{tid}\n')
    db_path = tmp_path / db_name
    store = EventStore(db_path, f'run-{db_name}')
    queue: asyncio.Queue = asyncio.Queue()
    worker = _make_worker(
        git_ops, event_store=store, queue=queue,
        verifier=FakeVerifier(sequence=[_tip_verdict(green) for green in script]),
    )
    scene = _DeltaScene(git_ops, config, worker, repo, store, db_path, queue)
    await scene.enqueue((*heads, *_DELTA_E2E_FOLLOWERS))

    _record_inflight_verifies(worker, monkeypatch, scene.calls)
    scene.lane_releases = _spy_chain_lane_release(monkeypatch)

    real_build = merge_queue.build_chain

    async def _recording_build(git_ops_, queue_snapshot, head_merge_commit, **kw):
        scene.built.append({
            'queue_snapshot': tuple(queue_snapshot),
            'head_merge_commit': head_merge_commit, **kw,
        })
        return await real_build(git_ops_, queue_snapshot, head_merge_commit, **kw)

    monkeypatch.setattr(merge_queue, 'build_chain', _recording_build)

    return scene


def _verify_event_for(scene: _DeltaScene, merge_sha: str) -> dict:
    """The ``merge_verify`` row the lane published for *merge_sha*.

    Selected by IDENTITY, not by round index.  `scene.calls` holds one entry
    per ``_run_inflight_verify`` call and the event table one row per verify
    DISPATCH, so the two are index-aligned only while every round dispatches
    exactly one verify: a round that re-verifies (a CAS retry, the
    ``_reverify_rebased_tree`` gate) shifts the rows, and a positional read
    would then quietly attribute another round's merge_sha / depth /
    chain_items to this one.  Matching on the sha makes "this round verified
    the item's OWN merge commit" a property of the LOOKUP rather than an
    assertion a caller has to remember to read.
    """
    rows = [r for r in _event_rows(scene.db_path, 'merge_verify') if r['merge_sha'] == merge_sha]
    assert rows, (
        f'no merge_verify event carries {merge_sha}: the round did not verify '
        f"the item's own merge commit"
    )
    return rows[0]


def _delta_round_transcript(scene: _DeltaScene, idx: int) -> dict:
    """Normalise ONE round into a repo-independent, comparable transcript.

    γ's normaliser (test_merge_queue_deep_dispatch.py:2348) with the FINALIZE
    facts appended — absolute paths and SHAs differ between fixture repos, so
    the comparison is on the facts: was a chain handed down, what was labelled,
    did the round advance main, and did anything carry δ's landing stamp.
    """
    rec = scene.calls[idx]
    item = rec['item']
    # The round's verify is read off the event the dispatcher emits, not off a
    # stub's recorded kwargs: `merge_verify` carries merge_sha / depth /
    # chain_items (verify_runner.py:2328-2349), so the transcript is a fact
    # about what the lane published rather than about what a double captured.
    verify = _verify_event_for(scene, item.merge_result.merge_commit)
    outcome = rec['req'].result.result() if rec['req'].result.done() else None
    return {
        'chain': rec['chain'],
        'chain_items': verify['chain_items'],
        'depth': verify['depth'],
        'probe_base': rec['probe_base'],
        'result_status': rec['result'].status,
        'result_has_worktree': rec['result'].merge_wt is not None,
        'advanced': rec['advanced'],
        'outcome_status': None if outcome is None else outcome.status,
        'landed_via_chain': None if outcome is None else outcome.landed_via_chain,
        'build_chain_calls': len(scene.built),
        'chain_depth_reason': rec['dispatch_facts'].chain_depth_reason,
    }


@pytest.mark.asyncio
@pytest.mark.timeout(DEEP_LANDING_SCENE_TEST_TIMEOUT)
@pytest.mark.usefixtures('_within_spawn_budget')
class TestDeepLandingEndToEnd:
    """δ driven the way production drives it, one round at a time."""

    async def test_one_passing_tip_lands_the_whole_prefix_in_order(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(a) ONE verify → k in-order landings, and main stays LINEAR.

        The user-observable claim of the whole PRD: a single verify run pays
        for the whole clean prefix.  Linearity is asserted through
        ``rev-list --first-parent``, which is the shape the startup reconciler
        and every ``merge-base --is-ancestor`` consumer downstream assume.
        """
        scene = await _make_delta_scene(
            git_repo, tmp_path, monkeypatch,
            chain_cap=4, script=[True], db_name='delta-e2e-land.db',
        )
        rec = await scene.round_(tag='land', head_tid='101')

        chain = rec['chain']
        assert chain is not None and len(chain.links) == 3, (
            f'cap=4 must bind: expected a 4-item chain, got {chain!r}'
        )
        # The dispatch-time kwarg is the FLOOR (merge_queue.py:20878 passes a
        # literal 1); `_run_inflight_verify` recomputes it from the chain it was
        # handed (:17588), which is what reaches η1's `merge_verify` row.
        assert rec['chain_items'] == 1
        assert len(_event_rows(scene.db_path, 'merge_verify')) == 1, (
            'ONE verify paid for the whole prefix'
        )

        landed = ['101', *[tid for tid, _ in chain.links]]
        for tid in landed:
            req = scene.reqs[tid]
            assert req.result.done(), f'task {tid} never resolved'
            assert req.result.result().status == 'done', f'task {tid} did not land'
        # Every LINK carries the stamp; the head landed by the ordinary
        # advance, and its own stamp is asserted in TestLandedViaChainCarrier.
        for tid in landed[1:]:
            assert scene.reqs[tid].result.result().landed_via_chain == 1

        # ── main is LINEAR, in land order ────────────────────────────────────
        _rc, out, _err = await _run(
            ['git', 'rev-list', '--first-parent', 'main'], cwd=git_repo,
        )
        first_parents = out.split()
        expected = [rec['head_mc'], *[mc for _tid, mc in chain.links]]
        assert first_parents[:len(expected)] == list(reversed(expected)), (
            'main\'s first-parent history must be exactly the land order'
        )
        for earlier, later in zip(expected, expected[1:], strict=False):
            rc, _o, _e = await _run(
                ['git', 'merge-base', '--is-ancestor', earlier, later], cwd=git_repo,
            )
            assert rc == 0, f'{earlier[:8]} is not an ancestor of {later[:8]}'

        # ── the `_merge-verify` lane reads IDLE on BOTH axes ─────────────────
        from orchestrator.verify_cancel import (
            lane_lock_holder_pids_strict,
            lane_lock_path,
            read_lock_holder_pgid,
        )

        lock_path = lane_lock_path(scene.git_ops.persistent_merge_worktree_path)
        # An ABSENT lock file is the strongest form of idle — nothing in this
        # round ever opened the lane, let alone held it — but the strict reader
        # raises FileNotFoundError on it rather than returning [], so the two
        # shapes are spelled out separately instead of collapsed.
        assert (not lock_path.exists()) or lane_lock_holder_pids_strict(
            lock_path
        ) == [], 'the kernel flock axis must read idle after the round'
        assert read_lock_holder_pgid(scene.git_ops.worktree_base) is None, (
            'the rendezvous axis must read idle, or the next '
            'reset_persistent_merge_worktree raises MergeVerifyLeaseHeld'
        )

        assert _drain_residue(scene.worker) == {'105', '106'}
        scene.worker._running = True
        _assert_quiescent(
            scene.worker, await _rev_parse(git_repo, 'main'),
            list(scene.reqs.values()),
        )

    async def test_a_failing_tip_lands_nothing_and_the_item_still_lands_later(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(b) A red tip is a NON-EVENT for the queue — and costs nobody a verdict.

        γ pinned "nothing lands on the fail arm" at the seam; this pins the
        ROUND consequence: the queue is exactly as it was, its items are
        marked, and the very same request lands on the next round's own
        un-chained verdict.  A red tip that terminally failed anyone would be the
        false-green's mirror image — a false RED — and would feed the thrash
        ladder a signature every deep round.
        """
        scene = await _make_delta_scene(
            git_repo, tmp_path, monkeypatch,
            chain_cap=4, script=[False, True], db_name='delta-e2e-fail.db',
        )
        from orchestrator.merge_lane.types import InflightStatus

        main_before = await _rev_parse(git_repo, 'main')

        red = await scene.round_(tag='fail', head_tid='101')

        assert red['chain'] is not None and len(red['chain'].links) == 3
        assert red['result'].status is InflightStatus.REQUEUED, (
            f'the fail arm must stay non-adopting, got {red["result"].status!r}'
        )
        assert await _rev_parse(git_repo, 'main') == main_before, (
            'a red tip must not move main'
        )
        for tid in _DELTA_E2E_FOLLOWERS:
            assert not scene.reqs[tid].result.done(), (
                f'task {tid} was handed a verdict no verify produced'
            )
        assert not scene.reqs['101'].result.done()
        # Every FOLLOWER kept its exact lane slot — the chain took nothing —
        # and the head itself went back on the queue through the requeue
        # chokepoint, behind them, unresolved: "deferred", not "failed".
        assert queued_in_lane(scene.worker, ALL_LANES) == [
            *_DELTA_E2E_FOLLOWERS, '101',
        ], 'the chain mutated the queue on a red tip'
        assert queued_in_lane(scene.worker, 'high') == []
        # Taking it back off is a DRIVE, not an observation: round 2 re-dispatches
        # this very request, and a copy left on the queue would land twice.
        requeued = scene.worker._queue.get_nowait()
        assert not requeued.result.done()
        # ── and now the ordinary path, on its own verdict ────────────────────
        green = await scene.round_(tag='fail', head_tid='101', req=requeued)
        assert green['chain'] is None, 'a member of the red chain verifies alone'
        assert green['dispatch_facts'].chain_depth_reason is None
        assert scene.reqs['101'].result.done()
        assert scene.reqs['101'].result.result().status == 'done'
        assert await _rev_parse(git_repo, 'main') != main_before

        landed_by_chain = {
            tid for tid, _mc in (green['chain'].links if green['chain'] else [])
        }
        assert _drain_residue(scene.worker) == (
            set(_DELTA_E2E_FOLLOWERS) - landed_by_chain
        )
        scene.worker._running = True
        _assert_quiescent(
            scene.worker, await _rev_parse(git_repo, 'main'),
            list(scene.reqs.values()),
        )

    async def test_the_shipped_kill_switch_reaches_no_delta_code(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(c) At ``chain_cap=0`` the round is byte-identical to pre-δ merging.

        The transcript is compared against a GOLDEN literal rather than
        against a second run, because "no δ code ran" is a claim about
        absences — no chain built, no chain handed down, no landing stamp, no
        depth reason — and a literal states each absence by name.
        """
        scene = await _make_delta_scene(
            git_repo, tmp_path, monkeypatch,
            chain_cap=0, script=[True], db_name='delta-e2e-killed.db',
        )
        rec = await scene.round_(tag='killed', head_tid='101')

        assert _delta_round_transcript(scene, 0) == {
            'chain': None,
            'chain_items': 1,
            'depth': 0,
            'probe_base': None,
            'result_status': rec['result'].status,
            'result_has_worktree': True,
            'advanced': True,
            'outcome_status': 'done',
            'landed_via_chain': None,
            'build_chain_calls': 0,
            'chain_depth_reason': None,
        }
        assert scene.lane_releases == [], 'no chain lane is taken at cap=0'
        # The ordinary path landed exactly ONE item; every follower is untouched.
        for tid in _DELTA_E2E_FOLLOWERS:
            assert not scene.reqs[tid].result.done()

        assert _drain_residue(scene.worker) == set(_DELTA_E2E_FOLLOWERS)
        scene.worker._running = True
        _assert_quiescent(
            scene.worker, await _rev_parse(git_repo, 'main'),
            list(scene.reqs.values()),
        )

    async def test_flipping_the_cap_in_place_starts_landing_chains(
        self, git_repo: Path, tmp_path: Path, monkeypatch,
    ) -> None:
        """(d) HOT RELOAD: 0 -> 4 through the REAL `apply_reload`, no restart.

        ``merge_deep.chain_cap`` is a green-tier ``RELOADABLE_FIELDS`` leaf, and
        the worker reads it LIVE off the dispatching request's config
        (merge_queue.py:12348) — so the round after the flip must build and
        land a chain against the very same worker, queue and repo.  Driven
        through ``config.apply_reload`` rather than by assigning the attribute,
        because the operator-facing claim is about the reload path, not about
        Python attribute assignment.
        """
        from orchestrator.config import apply_reload

        scene = await _make_delta_scene(
            git_repo, tmp_path, monkeypatch,
            chain_cap=0, script=[True, True], db_name='delta-e2e-reload.db',
            heads=('101', '107'),
        )
        cold = await scene.round_(tag='reload', head_tid='101')
        assert cold['chain'] is None and scene.built == []

        result = apply_reload(scene.config, _make_config(git_repo, chain_cap=4))
        assert result['reloaded'] is True
        assert 'merge_deep.chain_cap' in result['applied'], (
            f'chain_cap must be a green-tier leaf; got {result!r}'
        )
        assert result['restart_required'] == {}
        assert scene.config.merge_deep.chain_cap == 4

        hot = await scene.round_(tag='reload', head_tid='107')
        assert hot['chain'] is not None and len(hot['chain'].links) == 3, (
            'the very next round must build a chain — no restart'
        )
        landed = ['107', *[tid for tid, _mc in hot['chain'].links]]
        for tid in landed:
            assert scene.reqs[tid].result.result().status == 'done'
        for tid in landed[1:]:
            assert scene.reqs[tid].result.result().landed_via_chain == 1

        assert _drain_residue(scene.worker) == (
            set(_DELTA_E2E_FOLLOWERS) - set(landed[1:])
        )
        scene.worker._running = True
        _assert_quiescent(
            scene.worker, await _rev_parse(git_repo, 'main'),
            list(scene.reqs.values()),
        )
