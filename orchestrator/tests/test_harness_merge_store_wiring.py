"""Tests for durable merge queue journal (MergeQueueStore) wiring in Harness (task 1772).

Verifies that:
(step-19) Test 1: Harness.__init__ constructs self._merge_store as a MergeQueueStore
           with path = project_root / 'data' / 'orchestrator' / 'merge_queue.json'.

(step-19) Test 2: _start_merge_worker passes merge_store=harness._merge_store
           to SpeculativeMergeWorker.

(step-19) Test 3: _recover_pending_merges (new method) delegates to
           recover_pending_merges with harness._merge_store, harness._merge_queue,
           harness.git_ops, harness.config, harness.event_store, and
           main_branch/branch_prefix from harness.config.git.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orchestrator.harness import Harness
from orchestrator.merge_lane.landed_outbox import LandedOutbox, LandedRow, MergeProvenance
from orchestrator.merge_lane.queue_store import MergeQueueStore, PersistedMergeRequest

# ---------------------------------------------------------------------------
# Shared harness builder — mirrors test_harness_merge_registry_wiring
# ---------------------------------------------------------------------------


def _build_harness(mock_orch_config) -> Harness:
    """Construct a Harness with heavy constructors patched out."""
    mock_orch_config.max_concurrent_tasks = 2
    mock_orch_config.fused_memory.project_id = 'test'

    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        return Harness(mock_orch_config)


# ---------------------------------------------------------------------------
# Test 1 — __init__ creates _merge_store at the expected path
# ---------------------------------------------------------------------------


class TestHarnessInitCreatesMergeStore:
    """Harness.__init__ creates a MergeQueueStore at the canonical path."""

    def test_merge_store_attribute_created(self, mock_orch_config, tmp_path: Path):
        """_merge_store is a MergeQueueStore after __init__.

        RED until step-20 adds:
            self._merge_store = MergeQueueStore(
                self.config.project_root / 'data' / 'orchestrator' / 'merge_queue.json'
            )
        to Harness.__init__.
        """
        h = _build_harness(mock_orch_config)

        assert isinstance(h._merge_store, MergeQueueStore), (
            f'Expected MergeQueueStore, got {type(h._merge_store)!r}'
        )

    def test_merge_store_reads_the_canonical_journal(
        self, mock_orch_config, tmp_path: Path,
    ):
        """The harness's store is the one at project_root/data/orchestrator/.

        Seeded through the journal FILE and read back through the store's
        public ``load()``, so the derived path is pinned by what the store
        actually reads rather than by its private ``_path``.  A harness that
        derived any other path would load nothing here.
        """
        seeded = PersistedMergeRequest(
            request_id='seed-1', task_id='T', branch='task/T',
            worktree=str(tmp_path / 'wt'), pre_rebased=False, task_files=None,
            snapshot_tip=None, generation=0, lane='merge', enqueued_at=0.0,
        )
        journal = tmp_path / 'data' / 'orchestrator' / 'merge_queue.json'
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(
            json.dumps({seeded.request_id: dataclasses.asdict(seeded)}),
        )

        h = _build_harness(mock_orch_config)

        assert [r.request_id for r in h._merge_store.load()] == ['seed-1'], (
            f'the harness store must read {journal}; '
            f'loaded {h._merge_store.load()!r}'
        )


# ---------------------------------------------------------------------------
# Test 2 — _start_merge_worker passes merge_store to SpeculativeMergeWorker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestStartMergeWorkerInjectsMergeStore:
    """_start_merge_worker passes merge_store=self._merge_store to SpeculativeMergeWorker."""

    async def test_merge_store_injected(self, mock_orch_config, tmp_path: Path):
        """SpeculativeMergeWorker is constructed with merge_store=harness._merge_store.

        RED until step-20 adds ``merge_store=self._merge_store`` to the
        SpeculativeMergeWorker(...) call in _start_merge_worker.
        """
        h = _build_harness(mock_orch_config)

        # Set up attributes _start_merge_worker reads from self / config.
        mock_orch_config.enabled_verify_runners = []
        h.event_store = None
        h.scheduler = MagicMock()

        # Patch the worker so it doesn't actually run + liveness checks pass.
        mock_worker = MagicMock()
        mock_worker.run = AsyncMock(return_value=None)

        with patch('orchestrator.merge_lane.worker.SpeculativeMergeWorker',
                   return_value=mock_worker) as mock_cls, \
             patch('orchestrator.merge_lane.liveness.enforce_merge_liveness_margin'), \
             patch('orchestrator.merge_lane.liveness.enforce_persistent_worktree_serial_lane'), \
             patch('orchestrator.harness.StaleServiceRestartCoordinator'), \
             patch('orchestrator.harness.build_train_callback_factory',
                   return_value=MagicMock()):
            await h._start_merge_worker()

        # Locate the SpeculativeMergeWorker constructor call.
        assert mock_cls.called, 'SpeculativeMergeWorker was never constructed'
        call_kwargs = mock_cls.call_args.kwargs

        assert 'merge_store' in call_kwargs, (
            f'merge_store kwarg missing from SpeculativeMergeWorker call; '
            f'got kwargs={list(call_kwargs)!r}'
        )
        assert call_kwargs['merge_store'] is h._merge_store, (
            'Expected merge_store to be the SAME MergeQueueStore as h._merge_store'
        )

        # Clean up the merge-worker background task.
        task = getattr(h, '_merge_worker_task', None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


# ---------------------------------------------------------------------------
# Test 3 — _recover_pending_merges delegates to recover_pending_merges
# ---------------------------------------------------------------------------


async def _recover_through_spy(h: Harness) -> AsyncMock:
    """Run *h*'s startup recovery against a spied ``recover_pending_merges``."""
    with patch('orchestrator.harness.recover_pending_merges',
               new=AsyncMock(return_value={
                   'recovered': 0, 'dropped': 0, 'coalesced': 0, 'requests': [],
               }),
               ) as mock_recover:
        await h._recover_pending_merges()
    return mock_recover


@pytest.mark.asyncio
class TestRecoverPendingMergesDelegates:
    """harness._recover_pending_merges() delegates to recover_pending_merges."""

    async def test_delegation_with_correct_args(self, mock_orch_config, tmp_path: Path):
        """_recover_pending_merges calls recover_pending_merges with the right args.

        RED until step-20 adds:
            async def _recover_pending_merges(self):
                await recover_pending_merges(
                    self._merge_store, self._merge_queue, self.git_ops, self.config,
                    event_store=self.event_store,
                    main_branch=self.config.git.main_branch,
                    branch_prefix=self.config.git.branch_prefix,
                )
        and imports recover_pending_merges in harness.py.
        """
        h = _build_harness(mock_orch_config)
        h.event_store = None

        mock_recover = await _recover_through_spy(h)

        assert mock_recover.called, '_recover_pending_merges did not call recover_pending_merges'
        call_args = mock_recover.call_args

        # Positional args: store, queue, git_ops, config
        pos = call_args.args
        assert len(pos) >= 4, (
            f'Expected at least 4 positional args; got {len(pos)}: {pos!r}'
        )
        assert pos[0] is h._merge_store, (
            f'First arg (store) should be h._merge_store; got {pos[0]!r}'
        )
        assert pos[1] is h._merge_queue, (
            f'Second arg (queue) should be h._merge_queue; got {pos[1]!r}'
        )
        assert pos[2] is h.git_ops, (
            f'Third arg (git_ops) should be h.git_ops; got {pos[2]!r}'
        )
        assert pos[3] is h.config, (
            f'Fourth arg (config) should be h.config; got {pos[3]!r}'
        )

        # Keyword args
        kw = call_args.kwargs
        assert kw.get('event_store') is h.event_store, (
            f'event_store kwarg should be h.event_store; got {kw.get("event_store")!r}'
        )
        assert kw.get('main_branch') == h.config.git.main_branch, (
            f'main_branch should be {h.config.git.main_branch!r}; '
            f'got {kw.get("main_branch")!r}'
        )
        assert kw.get('branch_prefix') == h.config.git.branch_prefix, (
            f'branch_prefix should be {h.config.git.branch_prefix!r}; '
            f'got {kw.get("branch_prefix")!r}'
        )

    async def test_delegation_forwards_inflight_registry(
        self, mock_orch_config, tmp_path: Path
    ):
        """_recover_pending_merges forwards the harness's SHARED in-flight
        registry so the recovery path collapses per-branch duplicates through
        the SAME InFlightMergeRegistry the live submit path uses (task 2926 γ).

        RED until step-6 makes the wrapper pass
        ``registry=self._merge_inflight_registry``.
        """
        h = _build_harness(mock_orch_config)
        h.event_store = None

        mock_recover = await _recover_through_spy(h)

        assert mock_recover.called, (
            '_recover_pending_merges did not call recover_pending_merges'
        )
        kw = mock_recover.call_args.kwargs
        assert kw.get('registry') is h._merge_inflight_registry, (
            'wrapper must forward registry=self._merge_inflight_registry (the '
            'shared in-flight registry the live submit path uses); '
            f'got {kw.get("registry")!r}'
        )

    async def test_recovery_reads_the_workers_landed_outbox(
        self, mock_orch_config, tmp_path: Path
    ):
        """Startup recovery reads landed rows through MergeProvenance (task 7810),
        so a journaled request already on main whose row proves it advanced main
        is finalized.  conftest's autouse ``_isolated_merge_provenance`` rebinds
        a fresh outbox for every test, so this binding does not leak."""
        h = _build_harness(mock_orch_config)
        h.event_store = None
        row = LandedRow(
            task_id='7810', branch_tip_sha='sha-tip', advanced_sha='sha-adv',
            landed_at=0.0, request_id='mr-7810',
        )
        outbox = LandedOutbox(tmp_path / 'landed_outbox.json')
        outbox.record(row)
        MergeProvenance.bind(outbox)

        lookup = (await _recover_through_spy(h)).call_args.kwargs.get('landed_lookup')

        assert callable(lookup), (
            f'wrapper must forward landed_lookup=MergeProvenance.lookup; got {lookup!r}'
        )
        assert lookup('7810') == row
        assert lookup('unknown') is None
