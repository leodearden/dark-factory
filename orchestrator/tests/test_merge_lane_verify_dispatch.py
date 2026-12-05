"""The contract of ``merge_lane/verify_dispatch.py::VerifyDispatcher`` (PRD κ, task 5040).

The dispatcher dispatches one item onto a free verify host, runs its verify
on the lease it holds, and hands the item back through its ports when the
verify ends without a verdict. It is built here through its public constructor, over recording
port doubles, a ``FakeVerifier``, a ``FakeClock`` and a real merge on a real
repo, and observed only through what it returns and what the ports
recorded. Every expected value is today's ``SpeculativeMergeWorker``
behaviour; none is new.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import logging
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest
import pytest_asyncio
from _git_fixtures import seed_repo
from _merge_lane_fakes import (
    FakeClock,
    FakeRemoteRunner,
    FakeVerifier,
    RecordingEscalations,
    TreeReportingVerifier,
    fails,
    hangs_until,
    passes,
    raises,
)
from _orch_helpers import wait_responsive

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps, MergeVerifyLeaseContended
from orchestrator.merge_lane import remerge_base, tested_tree
from orchestrator.merge_lane.dead_base_ledger import DeadBaseSite, VoidPoint
from orchestrator.merge_lane.dispatch_ports import (
    ChainPlanning,
    DeadBases,
    DispatchCustody,
    DispatchRemerge,
    DispatchWorktrees,
    LaneVerifyContext,
    LeaseContention,
    MainTip,
    MergerAnchor,
    SpeculationPermits,
    VerifyFrontier,
    VerifyRetryBudgets,
)
from orchestrator.merge_lane.git_read import GitReadFailed
from orchestrator.merge_lane.halt import HaltState
from orchestrator.merge_lane.inflight_verify import InflightVerifyCall, PlannedChainBuild
from orchestrator.merge_lane.intake import MERGE_LANES
from orchestrator.merge_lane.main_health_probe import MainHealthProbeHandles
from orchestrator.merge_lane.remerge_base import DispatchAnchor, RemergeClaim
from orchestrator.merge_lane.speculation_controller import PermitLedger
from orchestrator.merge_lane.typecheck_coverage import TypecheckCoverage
from orchestrator.merge_lane.types import (
    NO_DEEP_PLACEMENT,
    CapPermit,
    ChainPlan,
    ChainResult,
    DecidedItem,
    DeepPlacement,
    GroupMergeRequest,
    InflightEntry,
    InflightEntrySlot,
    InflightStatus,
    InflightVerifyResult,
    ItemLifecycleState,
    MergeOutcome,
    MergeRequest,
    NoHost,
    QueuedBranch,
    RealMergeItem,
    RemergeBase,
    RemergeReason,
    SpecPermit,
    SpeculativeItem,
)
from orchestrator.merge_lane.verify_dispatch import VerifyDispatcher
from orchestrator.merge_lane.verify_failure_outcome import DryRunInvestigationHandles
from orchestrator.merge_lane.vouching_verdict import VouchingVerdict
from orchestrator.merge_verify_facts import MergeVerifyDispatchFacts
from orchestrator.verify_cache import tree_objects
from orchestrator.verify_runner import HostLease, RunnerUnavailable

pytestmark = pytest.mark.medium

_LANE_SECS_PER_READING = 3600.0


def _git_config() -> GitConfig:
    return GitConfig(
        main_branch='main', branch_prefix='task/', remote='origin',
        worktree_dir='.worktrees', push_after_advance=False,
    )


def _slot_task_id(slot: InflightEntrySlot | None) -> str | None:
    """The task whose verify handed *slot* to the adoption port."""
    return slot.entry.item.request.task_id if slot is not None and slot.entry is not None else None


class _LivePolicy:
    """The real base policy over a frontier the test holds, for a test that
    lets the dispatcher's own base decisions run (task 12567)."""

    def __init__(self) -> None:
        self.frontier: list[InflightEntry] = []
        self.ledger: PermitLedger[SpecPermit] = PermitLedger(asyncio.Semaphore(2), 2)
        self.dead: set[str] = set()

    def inputs(self, item: RealMergeItem) -> tuple[list[InflightEntry], set[str]]:
        """The frontier without *item*'s own request, and the dead bases with
        *item*'s own commit added, as the worker hands them to the policy."""
        own = (item.merge_result.merge_commit or '').strip()
        frontier = [
            e for e in self.frontier if e.item.request.request_id != item.request.request_id
        ]
        return frontier, {*self.dead, own} - {''}


class _Ports:
    """Recording doubles of every port the dispatcher is built over."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.abandoned = False
        self.contended_elapsed = 0.0
        self.admission_halted = False
        self.in_verify = False
        self.previous_failed = False
        self.dead_link: str | None = None
        self.replacement_dead_link: str | None = None
        self.main = 'f' * 40
        self.remerged: Any = None
        self.remerge_with: Callable[[RemergeClaim], Awaitable[SpeculativeItem]] | None = None
        self.replacements: list[SpeculativeItem] = []
        self.reanchored: list[tuple[RealMergeItem, SpeculativeItem]] = []
        self.policy: _LivePolicy | None = None
        self.anchors: list[DispatchAnchor] = []
        self.placement_error: BaseException | None = None
        self.placement: DeepPlacement = NO_DEEP_PLACEMENT
        self.built: ChainResult | None = None
        self.build_gate: asyncio.Event | None = None
        self.successor_base_decided = asyncio.Event()
        self.live_trees: tuple[tested_tree.TestedTree, ...] = ()
        self.live_trees_error: BaseException | None = None
        self._streak = 0
        self._cap_outs = 0

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]

    def record(self, *call: Any) -> None:
        self.calls.append(call)

    async def _teardown(self, lease: Any, verify_task: Any, task_id: str, **kwargs: Any) -> None:
        self.record('teardown_verify_task', task_id, kwargs.get('cancel'))
        if verify_task is not None and not verify_task.done():
            verify_task.cancel()
            with contextlib.suppress(BaseException):
                await verify_task

    async def _async_record(self, *call: Any) -> None:
        self.record(*call)

    def _advance(self, task_id: str, exc: BaseException) -> tuple[int, float]:
        self._streak += 1
        self.record('advance_streak', task_id)
        return self._streak, self.contended_elapsed

    def _next_cap_out(self) -> int:
        self._cap_outs += 1
        return self._cap_outs

    async def _release_at_verdict(self, verify: Any, slot: Any) -> InflightVerifyResult:
        return await verify()

    async def _main_sha(self, reader: str) -> str:
        self.record('main_sha_or_empty', reader)
        return self.main

    async def _remerge(self, req: MergeRequest, started: float | None, claim: RemergeClaim) -> Any:
        self.record('remerge', req.task_id)
        replacement = self.remerged if self.remerge_with is None else await self.remerge_with(claim)
        self.replacements.append(replacement)
        return replacement

    def _dispatch_anchor(self, item: RealMergeItem, main: str) -> DispatchAnchor:
        """The live policy's answer when there is one, else the next queued
        answer, else the empty frontier's: no tip, no restack."""
        self.record('dispatch_anchor', item.request.task_id)
        if self.policy is not None:
            frontier, dead = self.policy.inputs(item)
            return remerge_base.dispatch_anchor(
                item, main_sha=main, dead_bases=dead, frontier=frontier, ledger=self.policy.ledger,
            )
        if self.anchors:
            return self.anchors.pop(0)
        return DispatchAnchor(RemergeBase(None, RemergeReason.NO_TIP), restack=False)

    def _claim_remerge_base(
        self, item: RealMergeItem, main: str, permit: SpecPermit | None,
    ) -> RemergeClaim:
        if self.policy is None:
            return RemergeClaim(anchor=RemergeBase(tip=None, reason=RemergeReason.NO_TIP), permit=None)
        frontier, dead = self.policy.inputs(item)
        return remerge_base.claim_remerge_base(
            main_sha=main, dead_bases=dead, frontier=frontier, held_permit=permit,
            ledger=self.policy.ledger,
        )

    def _chain_dead_link(self, item: object) -> str | None:
        """*replacement_dead_link* for a replacement this double re-merged, else *dead_link*."""
        if any(item is replacement for replacement in self.replacements):
            return self.replacement_dead_link
        return self.dead_link

    def _deep_chain_placement(self, item: Any, depth: int, is_local: bool) -> DeepPlacement:
        self.record('deep_chain_placement', depth)
        if self.placement_error is not None:
            raise self.placement_error
        return self.placement

    async def _build_planned_chain(self, item: Any, plan: ChainPlan) -> ChainResult | None:
        self.record('build_planned_chain')
        if self.build_gate is not None:
            await self.build_gate.wait()
        return self.built

    def _decide_successor_base(self, slot: InflightEntrySlot) -> None:
        assert slot.entry is not None
        self.record('decide_successor_base', slot.entry.chain, slot.entry.tree)
        self.successor_base_decided.set()

    def _live_trees(self) -> tuple[tested_tree.TestedTree, ...]:
        if self.live_trees_error is not None:
            raise self.live_trees_error
        return self.live_trees

    def custody(self) -> DispatchCustody:
        return DispatchCustody(
            request_abandoned=lambda req: self.abandoned,
            note_verify_completed=lambda out, slot, lease: self.record('note_verify_completed', out),
            teardown_verify_task=self._teardown,
            drop_from_verify=lambda item, slot: self._async_record('drop_from_verify', item.request.task_id),
            requeue_from_verify=lambda item, slot: self._async_record(
                'requeue_from_verify', item.request.task_id,
            ),
            bench_from_verify=lambda slot, exc: self._async_record('bench_from_verify', str(exc)),
            bench_unavailable_runner=lambda name, exc: self.record('bench_unavailable_runner', name),
            adopt_contained_entries=lambda slot, vouch: self._async_record(
                'adopt', _slot_task_id(slot), vouch.verdict, vouch.coverage,
            ),
            admission_halted=lambda: self.admission_halted,
            requeue_built_item=lambda item: self.record('requeue_built_item', item.request.task_id),
            retire_item=lambda rid: self.record('retire_item', rid),
            record_abandoned_item=lambda item: self.record('record_abandoned_item'),
            note_transition=lambda rid, before, after, live: self.record(
                'note_transition', before, after,
            ),
            release_at_verdict=self._release_at_verdict,
        )

    def frontier(self) -> VerifyFrontier:
        return VerifyFrontier(
            has_inflight_verify=lambda: self.in_verify,
            frontier_depth=lambda: 0,
            frontier_base_commits=lambda: (set(), set()),
            verify_base_divergence=lambda item, main: None,
            live_trees=self._live_trees,
        )

    def chain_planning(self) -> ChainPlanning:
        return ChainPlanning(
            probe_placement=lambda item: None,
            deep_chain_placement=self._deep_chain_placement,
            build_planned_chain=self._build_planned_chain,
            decide_successor_base=self._decide_successor_base,
            note_tip_result=lambda reason, depth, out: self.record('note_tip_result', depth),
            mark_next_dispatch_unchained=lambda ids: self.record('unchained', tuple(ids)),
            end_chain_reservation=lambda rid: self.record('end_chain_reservation', rid),
        )

    def permits(self) -> SpeculationPermits:
        return SpeculationPermits(
            release_cap_permit=lambda permit: self.record('release_cap_permit'),
            release_permit=lambda permit: self.record('release_permit'),
        )

    def remerge(self) -> DispatchRemerge:
        return DispatchRemerge(
            previous_failed=lambda: self.previous_failed,
            claim_remerge_base=self._claim_remerge_base,
            emit_stale_discard=lambda task_id, reason, anchor: self.record(
                'emit_stale_discard', reason,
            ),
            remerge=self._remerge,
            dispatch_anchor=self._dispatch_anchor,
        )

    def main_tip(self) -> MainTip:
        return MainTip(
            main_sha_or_empty=self._main_sha,
            note_main_sha=lambda sha: self.record('note_main_sha'),
        )

    def dead_bases(self) -> DeadBases:
        return DeadBases(
            has_dead_bases=lambda: self.dead_link is not None,
            chain_dead_link=lambda item, main: self._chain_dead_link(item),
            emit_dead_base_discard=lambda req, item, dead, point, anchor: self.record(
                'emit_dead_base_discard', dead, point,
            ),
            record_item_commit_dead=self._record_item_commit_dead,
        )

    def _record_item_commit_dead(self, item: SpeculativeItem, site: DeadBaseSite, notify: bool) -> None:
        """Record the call; a live policy also counts the item's commit dead, as the ledger would."""
        self.record('record_item_commit_dead', site, notify)
        if self.policy is not None and isinstance(item, RealMergeItem):
            self.policy.dead.add(item.merge_result.merge_commit or '')

    def merger(self) -> MergerAnchor:
        return MergerAnchor(
            notify_merger_of_dead=lambda shas: self.record('notify_merger_of_dead', *shas),
            reanchor_merger_on=self._reanchor_merger_on,
        )

    def _reanchor_merger_on(self, dead: RealMergeItem, replacement: SpeculativeItem) -> None:
        self.record('reanchor_merger_on')
        self.reanchored.append((dead, replacement))

    def worktrees(self) -> DispatchWorktrees:
        return DispatchWorktrees(
            cleanup_owned=lambda wt: self._async_record('cleanup_owned', wt),
            release_or_cleanup=lambda wt, spec_warm: self._async_record('release_or_cleanup', wt),
            deregister_owned=lambda wt: self.record('deregister_owned', wt),
            owned=set,
        )

    def contention(self) -> LeaseContention:
        return LeaseContention(
            advance_streak=self._advance,
            clear_streak=lambda task_id: self.record('clear_streak', task_id),
            next_cap_out=self._next_cap_out,
        )


class _Hosts:
    """A one-slot host allocator double."""

    def __init__(self) -> None:
        self.free = 1
        self.misses = 0
        self.acquire_error: BaseException | None = None
        self.acquired: list[HostLease] = []
        self.released: list[HostLease] = []

    def free_host_count(self) -> int:
        return self.free

    async def acquire(self, local_factory: Any, *, policy: Any = None) -> HostLease | None:
        if self.acquire_error is not None:
            raise self.acquire_error
        if self.misses:
            self.misses -= 1
            return None
        if not self.free:
            return None
        lease = _local_lease()
        self.acquired.append(lease)
        return lease

    async def release(self, lease: HostLease) -> None:
        self.released.append(lease)


class _Scene:
    def __init__(self, git_ops: GitOps, config: OrchestratorConfig) -> None:
        self.git_ops = git_ops
        self.config = config
        self.ports = _Ports()
        self.hosts = _Hosts()
        self.halts: list[str] = []
        self.escalations = RecordingEscalations()
        self.halt = HaltState(MERGE_LANES, on_resume=lambda: None)
        self._n = 0

    def dispatcher(self, verifier: FakeVerifier, clock: FakeClock | None = None) -> VerifyDispatcher:
        background: set[asyncio.Task[Any]] = set()
        ports = self.ports
        dispatcher = VerifyDispatcher(
            git_ops=lambda: self.git_ops,
            host_allocator=lambda config: cast(Any, self.hosts),
            clock=FakeClock() if clock is None else clock,
            verifier=verifier,
            halt=self.halt,
            lane_context=LaneVerifyContext(
                retry_budgets=lambda: VerifyRetryBudgets(
                    timeouts={}, enospc_retries={}, narrowed_retries={},
                    max_timeouts=3, max_enospc=1, max_narrowed=2,
                ),
                event_store=lambda: None,
                escalation_queue=lambda: self.escalations,
                quarantine_divergent=lambda name: ports.record('quarantine_divergent', name),
                halt_hook=self.halts.append,
                dry_run_handles=lambda: DryRunInvestigationHandles(
                    scheduler=None, background_tasks=background,
                ),
                main_health_probe=lambda: MainHealthProbeHandles(
                    background_tasks=background, auto_heal=None,
                ),
            ),
            custody=ports.custody(),
            frontier=ports.frontier(),
            chain_planning=ports.chain_planning(),
            permits=ports.permits(),
            remerge=ports.remerge(),
            main_tip=ports.main_tip(),
            dead_bases=ports.dead_bases(),
            merger=ports.merger(),
            worktrees=ports.worktrees(),
            contention=ports.contention(),
        )
        dispatcher.VERIFY_ABANDON_POLL_SECS = 0.02
        return dispatcher

    def decided_item(self, item: RealMergeItem) -> DecidedItem:
        return DecidedItem(
            request=item.request,
            immediate_outcome=MergeOutcome(status='conflict', reason='decided'),
            base_sha=item.base_sha,
            speculative=False,
        )

    async def merged_item(self, task_id: str = 'vd-1') -> RealMergeItem:
        self._n += 1
        branch_id = f'{task_id}-{self._n}'
        worktree = (await self.git_ops.create_worktree(branch_id)).path
        (worktree / f'feature{self._n}.txt').write_text(f'feature {self._n}\n')
        await self.git_ops.commit(worktree, 'Add feature')
        merged = await self.git_ops.merge_to_main(worktree, f'task/{branch_id}')
        assert merged.success and merged.merge_worktree is not None, merged
        req = MergeRequest(
            task_id=task_id,
            branch=QueuedBranch.parse(f'task/{branch_id}', self.config.git.branch_prefix),
            worktree=worktree,
            pre_rebased=False,
            task_files=None,
            module_configs=[],
            config=self.config,
            result=asyncio.get_running_loop().create_future(),
        )
        return RealMergeItem(
            request=req,
            merge_result=merged,
            merge_wt=merged.merge_worktree,
            base_sha=await self.git_ops.get_main_sha(),
            speculative=False,
        )


@pytest_asyncio.fixture
async def scene(tmp_path: Path) -> _Scene:
    repo = seed_repo(tmp_path / 'repo')
    config = OrchestratorConfig(
        project_root=repo, git=_git_config(), escalate_preexisting_main_break=False,
    )
    return _Scene(GitOps(_git_config(), repo), config)


def _local_lease() -> HostLease:
    return HostLease(name='local', runner=cast(Any, None), is_local=True)


async def _verify(
    dispatcher: VerifyDispatcher, item: RealMergeItem, lease: HostLease,
    probe_base: str | None = None,
) -> InflightVerifyResult:
    return await asyncio.wait_for(
        dispatcher.run_inflight_verify(item, lease, probe_base=probe_base), timeout=30.0,
    )


@pytest.mark.asyncio
class TestRunInflightVerify:
    async def test_a_local_pass_returns_no_outcome_and_counts_the_attempt(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()

        result = await _verify(dispatcher, item, _local_lease())

        assert result.outcome is None and result.status is None
        assert result.merge_wt is not None and result.merge_wt.exists()
        assert dispatcher.verify_attempts() == 1
        assert ('note_tip_result', 1) in scene.ports.calls

    async def test_a_categorised_failure_keeps_its_frozen_reason_prefix(self, scene: _Scene) -> None:
        verifier = FakeVerifier(fails(category='test_failure', summary='2 failed'))
        dispatcher = scene.dispatcher(verifier)
        item = await scene.merged_item()

        result = await _verify(dispatcher, item, _local_lease())

        assert result.outcome is not None and result.outcome.status == 'blocked'
        assert result.outcome.reason.startswith(
            'Post-merge verification failed: 2 failed [category: test_failure]',
        ), result.outcome.reason
        assert verifier.verified == ['vd-1']

    async def test_an_unavailable_remote_is_benched_for_the_caller_to_redispatch(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        remote = FakeRemoteRunner('laptop', unreachable=True)
        lease = HostLease(name='laptop', runner=cast(Any, remote), is_local=False)

        result = await _verify(dispatcher, item, lease)

        assert result.status == InflightStatus.RUNNER_UNAVAILABLE
        assert result.merge_wt == item.merge_wt
        assert 'bench_from_verify' in scene.ports.names()
        assert 'bench_unavailable_runner' not in scene.ports.names()
        assert dispatcher.verify_attempts() == 0
        assert not item.request.result.done()

    async def test_an_operator_halt_mid_verify_requeues_and_closes_the_streak(
        self, scene: _Scene,
    ) -> None:
        entered = asyncio.Event()
        dispatcher = scene.dispatcher(FakeVerifier(hangs_until(asyncio.Event(), entered=entered)))
        item = await scene.merged_item()

        running = asyncio.ensure_future(dispatcher.run_inflight_verify(item, _local_lease()))
        await wait_responsive(entered.wait(), label='the verify entered its run')
        scene.halt.operator_halt('test halt')
        result = await asyncio.wait_for(running, timeout=30.0)

        assert result.status == InflightStatus.REQUEUED
        assert scene.ports.names()[-2:] == ['requeue_from_verify', 'clear_streak']
        assert not item.request.result.done()

    async def test_a_sole_waiter_giving_up_drops_the_request(self, scene: _Scene) -> None:
        entered = asyncio.Event()
        dispatcher = scene.dispatcher(FakeVerifier(hangs_until(asyncio.Event(), entered=entered)))
        item = await scene.merged_item()

        running = asyncio.ensure_future(dispatcher.run_inflight_verify(item, _local_lease()))
        await wait_responsive(entered.wait(), label='the verify entered its run')
        scene.ports.abandoned = True
        result = await asyncio.wait_for(running, timeout=30.0)

        assert result.status == InflightStatus.DROPPED
        assert scene.ports.names()[-1] == 'drop_from_verify'

    async def test_dead_verifies_requeue_then_cap_out_blocked(self, scene: _Scene) -> None:
        verifier = FakeVerifier(hangs_until(asyncio.Event()))
        dispatcher = scene.dispatcher(verifier, FakeClock(tick=_LANE_SECS_PER_READING))
        dispatcher.MAX_INFLIGHT_DEAD_VERIFY_ABORTS = 2

        first = await _verify(dispatcher, await scene.merged_item(), _local_lease())
        assert first.status == InflightStatus.REQUEUED
        assert dispatcher.dead_verify_aborts('vd-1') == 1

        capped_item = await scene.merged_item()
        capped = await _verify(dispatcher, capped_item, _local_lease())

        assert capped.status is None
        assert capped.outcome is not None and capped.outcome.status == 'blocked'
        assert capped_item.request.result.result() is capped.outcome
        assert dispatcher.dead_verify_aborts('vd-1') == 0

    async def test_a_contended_lane_defers_then_caps_out(self, scene: _Scene) -> None:
        contended = MergeVerifyLeaseContended(Path('/x/_merge-verify.lock'), 300.0)
        dispatcher = scene.dispatcher(FakeVerifier(raises(contended)))

        deferred = await _verify(dispatcher, await scene.merged_item(), _local_lease())
        assert deferred.status == InflightStatus.REQUEUED
        assert scene.ports.names()[-1] == 'requeue_from_verify'

        scene.ports.contended_elapsed = dispatcher.MAX_CONTENDED_LEASE_DEFER_SECS
        capped = await _verify(dispatcher, await scene.merged_item(), _local_lease())

        assert capped.outcome is not None and capped.outcome.status == 'blocked'
        assert capped.outcome.reason.startswith(
            'merge-verify lane unavailable for 14400s across 2 consecutive deferred '
            'attempts (lane cap-out #1): ',
        ), capped.outcome.reason

    async def test_a_runner_unavailable_escaping_an_external_cancel_is_benched(
        self, scene: _Scene,
    ) -> None:
        release, entered = asyncio.Event(), asyncio.Event()
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        remote = _UnwindsUnavailable('laptop', release=release, entered=entered)
        lease = HostLease(name='laptop', runner=cast(Any, remote), is_local=False)

        running = asyncio.ensure_future(dispatcher.run_inflight_verify(item, lease))
        await wait_responsive(entered.wait(), label='the verify entered its run')
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, timeout=30.0)

        assert ('bench_unavailable_runner', 'laptop') in scene.ports.calls


class _UnwindsUnavailable(FakeRemoteRunner):
    """A remote whose verify raises RunnerUnavailable when it is cancelled."""

    async def run_merge_verify(self, merge_sha: str, spec: Any) -> Any:
        try:
            return await super().run_merge_verify(merge_sha, spec)
        except asyncio.CancelledError:
            raise RunnerUnavailable(f'{self.name} went away') from None


@pytest.mark.asyncio
class TestPostMergeVerify:
    async def test_it_runs_on_the_dispatchers_own_verifier(self, scene: _Scene) -> None:
        verifier = FakeVerifier(passes())
        dispatcher = scene.dispatcher(verifier)
        item = await scene.merged_item()

        outcome = await dispatcher.post_merge_verify(
            scene.git_ops, item.request, item.merge_wt,
            timeouts={}, enospc_retries={}, max_timeouts=3, max_enospc=1,
            merge_sha=item.merge_result.merge_commit,
        )

        assert outcome is None
        assert verifier.verified == ['vd-1']

    async def test_a_gate_inline_verify_runs_locally_without_a_slot(self, scene: _Scene) -> None:
        verifier = FakeVerifier(passes())
        dispatcher = scene.dispatcher(verifier)
        item = await scene.merged_item()

        outcome = await dispatcher.gate_inline_verify(
            scene.git_ops, item.request, item.merge_wt,
            timeouts={}, enospc_retries={}, max_timeouts=3, max_enospc=1,
            merge_sha=item.merge_result.merge_commit,
        )

        assert outcome is None
        assert verifier.verified == ['vd-1']


def _recorded_per_call(dispatcher: VerifyDispatcher, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each post_merge_verify call's per-call keywords, recorded on the way into the real one."""
    calls: list[dict[str, Any]] = []
    real = dispatcher.post_merge_verify

    def recording(git_ops: GitOps, req: MergeRequest, merge_wt: Path, **per_call: Any) -> Any:
        calls.append(per_call)
        return real(git_ops, req, merge_wt, **per_call)

    monkeypatch.setattr(dispatcher, 'post_merge_verify', recording)
    return calls


@pytest.mark.asyncio
class TestNarrowGateBase:
    """Task 5411: an in-flight verify offers the narrow gate its item's frozen merge-time base."""

    async def test_a_local_verify_offers_the_items_base(self, scene: _Scene, monkeypatch: pytest.MonkeyPatch) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        item = await scene.merged_item()

        await _verify(dispatcher, item, _local_lease())

        assert [call['narrow_gate_base'] for call in calls] == [item.base_sha]

    async def test_a_remote_verify_offers_the_items_base(self, scene: _Scene, monkeypatch: pytest.MonkeyPatch) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        item = await scene.merged_item()
        lease = HostLease(name='laptop', runner=cast(Any, FakeRemoteRunner('laptop')), is_local=False)

        await _verify(dispatcher, item, lease)

        assert [call['narrow_gate_base'] for call in calls] == [item.base_sha]

    async def test_a_probe_base_relabels_attribution_but_not_the_gate_base(self, scene: _Scene, monkeypatch: pytest.MonkeyPatch) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        item = await scene.merged_item()
        probe_base = 'e' * 40

        await _verify(dispatcher, item, _local_lease(), probe_base=probe_base)

        [call] = calls
        assert (call['narrow_gate_base'], call['main_sha']) == (item.base_sha, probe_base)

    async def test_a_gate_inline_verify_offers_no_base(self, scene: _Scene, monkeypatch: pytest.MonkeyPatch) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        item = await scene.merged_item()

        await dispatcher.gate_inline_verify(
            scene.git_ops, item.request, item.merge_wt,
            timeouts={}, enospc_retries={}, max_timeouts=3, max_enospc=1,
            merge_sha=item.merge_result.merge_commit,
        )

        [call] = calls
        assert 'narrow_gate_base' not in call


async def _launched(entry: InflightEntry | NoHost) -> InflightEntry:
    assert isinstance(entry, InflightEntry) and entry.verify_task is not None, entry
    await asyncio.wait_for(entry.verify_task, timeout=30.0)
    return entry


_DEAD_LINK = 'd' * 40
_INTO_REMERGE = ('note_transition', ItemLifecycleState.DISPATCHING, ItemLifecycleState.MERGING)
_OUT_OF_REMERGE = ('note_transition', ItemLifecycleState.MERGING, ItemLifecycleState.DISPATCHING)


def _stale_discards(ports: _Ports) -> list[str]:
    return [call[1] for call in ports.calls if call[0] == 'emit_stale_discard']


@pytest.mark.asyncio
class TestDispatch:
    async def test_the_cap_permit_is_released_before_any_branching(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), cap_permit=CapPermit())
        scene.ports.abandoned = True

        entry = await dispatcher.dispatch(item)

        assert scene.ports.names()[0] == 'release_cap_permit'
        assert isinstance(entry, InflightEntry)
        assert isinstance(entry.item, RealMergeItem) and entry.item.cap_permit is None

    async def test_a_predispatch_abandon_cleans_up_and_retires_the_request(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.abandoned = True

        entry = await dispatcher.dispatch(item)

        assert isinstance(entry, InflightEntry)
        assert entry.status == InflightStatus.ABANDONED_PREDISPATCH
        assert entry.lease is None and entry.verify_task is None
        assert scene.ports.names() == ['cleanup_owned', 'record_abandoned_item', 'retire_item']
        assert scene.hosts.acquired == []

    @pytest.mark.parametrize('halt', ['operator', 'admission'])
    async def test_a_halt_requeues_a_built_item(self, scene: _Scene, halt: str) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        if halt == 'operator':
            scene.halt.operator_halt('test halt')
        else:
            scene.ports.admission_halted = True

        entry = await dispatcher.dispatch(item)

        assert isinstance(entry, InflightEntry)
        assert entry.status == InflightStatus.REQUEUED_PREDISPATCH
        assert scene.ports.names() == ['cleanup_owned', 'requeue_built_item']
        assert not item.request.result.done()

    async def test_a_decided_item_passes_through_a_halt(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        decided = scene.decided_item(await scene.merged_item())
        scene.halt.operator_halt('test halt')

        entry = await dispatcher.dispatch(decided)

        assert isinstance(entry, InflightEntry)
        assert entry.passthrough_outcome is decided.immediate_outcome and entry.status is None
        assert scene.ports.calls == []

    async def test_no_free_host_parks_the_item_before_any_remerge_work(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.hosts.free = 0
        scene.ports.dead_link = _DEAD_LINK

        parked = await dispatcher.dispatch(item)

        assert parked == NoHost(item)
        assert scene.ports.calls == []

    async def test_a_free_host_launches_the_verify_on_its_lease(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.main = item.base_sha

        entry = await _launched(await dispatcher.dispatch(item))

        assert entry.lease is scene.hosts.acquired[0] and entry.item is item
        assert entry.verify_wt is not None and entry.started_at is not None
        assert entry.verify_task is not None and entry.verify_task.result().outcome is None
        assert 'remerge' not in scene.ports.names()
        assert ('deep_chain_placement', 0) in scene.ports.calls

    async def test_a_dead_base_straggler_is_voided_and_remerged_instead_of_verified(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.dead_link = _DEAD_LINK
        scene.ports.remerged = scene.decided_item(item)

        entry = await dispatcher.dispatch(item)

        assert scene.ports.calls == [
            ('main_sha_or_empty', 'dispatch chain check'),
            ('dispatch_anchor', 'vd-1'),
            _INTO_REMERGE,
            ('cleanup_owned', item.merge_wt),
            ('emit_dead_base_discard', _DEAD_LINK, VoidPoint.DISPATCH),
            ('record_item_commit_dead', DeadBaseSite.DISPATCH_VOID, False),
            ('remerge', 'vd-1'),
            ('reanchor_merger_on',),
            _OUT_OF_REMERGE,
        ]
        assert isinstance(entry, InflightEntry) and entry.passthrough_outcome is not None
        assert entry.was_speculative and entry.started_at is not None
        assert scene.hosts.acquired == []

    @pytest.mark.parametrize(
        ('speculative', 'previous_failed', 'chain_invalidated', 'reason'),
        [
            (True, True, False, 'previous_failed'),
            (True, True, True, 'previous_failed'),
            (True, False, True, 'chain_invalidated'),
            (False, False, False, 'main_advanced'),
        ],
    )
    async def test_a_stale_merge_is_remerged_with_its_reason(
        self, scene: _Scene, speculative: bool, previous_failed: bool,
        chain_invalidated: bool, reason: str,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=speculative)
        scene.ports.previous_failed = previous_failed
        scene.ports.remerged = scene.decided_item(item)
        if chain_invalidated:
            dispatcher.note_chain_invalidated()

        entry = await dispatcher.dispatch(item)

        assert _stale_discards(scene.ports) == [reason]
        assert ('record_item_commit_dead', DeadBaseSite.STALE_DISCARD, False) in scene.ports.calls
        assert scene.ports.names().count('note_transition') == 2
        assert isinstance(entry, InflightEntry) and entry.passthrough_outcome is not None

    async def test_a_speculative_item_off_main_is_not_stale(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)

        await _launched(await dispatcher.dispatch(item))

        assert 'remerge' not in scene.ports.names()
        assert 'main_sha_or_empty' not in scene.ports.names()

    async def test_no_staleness_remerge_while_a_verify_is_in_flight(self, scene: _Scene) -> None:
        """Mechanism 2 never fires beside an in-flight verify: an item whose
        tree already holds the live tip launches as built, reading no main."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.previous_failed = True
        scene.ports.anchors = [_contained(_T1)]
        dispatcher.note_chain_invalidated()

        await _launched(await dispatcher.dispatch(item))

        assert scene.ports.names().count('dispatch_anchor') == 1
        assert 'remerge' not in scene.ports.names()
        assert 'main_sha_or_empty' not in scene.ports.names()

    async def test_chain_invalidation_lasts_until_a_dispatch_that_does_not_remerge(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        first = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.remerged = scene.decided_item(first)
        dispatcher.note_chain_invalidated()

        await dispatcher.dispatch(first)
        await dispatcher.dispatch(dataclasses.replace(first))
        assert _stale_discards(scene.ports) == ['chain_invalidated', 'chain_invalidated']

        assert dispatcher.chain_invalidated()

        await dispatcher.dispatch(scene.decided_item(first))
        assert not dispatcher.chain_invalidated()
        await _launched(await dispatcher.dispatch(
            dataclasses.replace(await scene.merged_item(), speculative=True),
        ))
        assert _stale_discards(scene.ports) == ['chain_invalidated', 'chain_invalidated']

    async def test_a_raise_in_deep_placement_releases_the_lease_permit_and_reservation(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), permit=SpecPermit())
        scene.ports.main = item.base_sha
        scene.ports.placement_error = RuntimeError('placement exploded')

        with pytest.raises(RuntimeError, match='placement exploded'):
            await dispatcher.dispatch(item)

        assert scene.hosts.released == scene.hosts.acquired != []
        assert scene.ports.calls[-2:] == [
            ('end_chain_reservation', item.request.request_id), ('release_permit',),
        ]

    async def test_a_launch_raising_after_a_remerge_discards_the_unlaunched_replacement(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        replacement = dataclasses.replace(await scene.merged_item(), permit=SpecPermit())
        scene.ports.remerged = replacement
        scene.hosts.acquire_error = RuntimeError('acquire failed')

        with pytest.raises(RuntimeError, match='acquire failed'):
            await dispatcher.dispatch(item)

        assert _stale_discards(scene.ports) == ['main_advanced']
        assert scene.ports.calls[-4:] == [
            _OUT_OF_REMERGE,
            ('release_permit',),
            ('cleanup_owned', replacement.merge_wt),
            ('record_item_commit_dead', DeadBaseSite.DISPATCH_VOID, True),
        ]
        assert scene.hosts.acquired == []


_T1, _T2, _T3 = ('1' * 40, '2' * 40, '3' * 40)


def _restack(tip: str) -> DispatchAnchor:
    return DispatchAnchor(RemergeBase(tip, RemergeReason.LIVE_TIP), restack=True)


def _contained(tip: str) -> DispatchAnchor:
    return DispatchAnchor(RemergeBase(tip, RemergeReason.LIVE_TIP), restack=False)


def _in_order(calls: list[tuple[Any, ...]], expected: list[tuple[Any, ...]]) -> bool:
    """Whether *expected* occurs in *calls* as a contiguous run."""
    width = len(expected)
    return any(calls[at:at + width] == expected for at in range(len(calls) - width + 1))


async def _no_train_callback(*args: Any) -> Any:
    raise AssertionError('the dispatcher never calls back into a train')


def _decided_train(item: RealMergeItem) -> DecidedItem:
    """*item*'s request as a one-member train, carrying the outcome
    ``worker.py::_do_train_merge`` reached in the merger."""
    req = item.request
    train = GroupMergeRequest(
        task_id=req.task_id, branch=req.branch, worktree=req.worktree, pre_rebased=False,
        task_files=None, module_configs=[], config=req.config, result=req.result,
        train_id='train-vd', member_task_ids=[req.task_id], tip_branch=req.branch,
        tip_task_id=req.task_id, status_check=_no_train_callback,
        mark_member_done=_no_train_callback,
    )
    return DecidedItem(
        request=train, immediate_outcome=MergeOutcome(status='done'),
        base_sha=item.base_sha, speculative=False,
    )


@pytest.mark.asyncio
class TestDispatchTimeStacking:
    """Rule (a) of task 11002: an item dispatched beside an in-flight verify
    whose tree lacks the live tip is re-merged onto it before it verifies.

    The bound: at most two re-merges per dispatch attempt, made only after a
    free host was seen, so a tip that keeps moving cannot spin the dispatcher.
    The second is only for a replacement whose tree lost the live tip, or
    whose base died, while it was re-merged (task 12567).
    """

    async def test_a_restack_answer_remerges_before_the_verify(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        replacement = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1)]
        scene.ports.remerged = replacement

        entry = await _launched(await dispatcher.dispatch(item))

        assert _in_order(scene.ports.calls, [
            _INTO_REMERGE,
            ('cleanup_owned', item.merge_wt),
            ('emit_stale_discard', 'not_on_live_tip'),
            ('record_item_commit_dead', DeadBaseSite.STALE_DISCARD, False),
            ('remerge', 'vd-1'),
            ('dispatch_anchor', 'vd-1'),
            ('reanchor_merger_on',),
        ]), scene.ports.calls
        assert entry.item is replacement

    async def test_no_permit_launches_as_built_without_waiting(self, scene: _Scene) -> None:
        """Task test 5: with no permit to stack with, the item verifies where
        it was built, and the dispatcher never waits for one."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [DispatchAnchor(RemergeBase(None, RemergeReason.NO_PERMIT), restack=False)]

        entry = await _launched(await wait_responsive(
            dispatcher.dispatch(item), label='a no-permit dispatch launches without awaiting a permit',
        ))

        assert entry.item is item
        assert 'remerge' not in scene.ports.names()
        assert 'release_permit' not in scene.ports.names()

    async def test_at_most_two_remerges_per_attempt_and_only_on_a_free_host(
        self, scene: _Scene,
    ) -> None:
        """Task test 6, with task 12567's bound: the third answer is never read."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        replacement = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1), _restack(_T2), _restack(_T3)]
        scene.ports.remerged = replacement
        scene.hosts.free = 0

        assert await dispatcher.dispatch(item) == NoHost(item)
        assert await dispatcher.dispatch(item) == NoHost(item)
        assert 'dispatch_anchor' not in scene.ports.names()
        assert 'remerge' not in scene.ports.names()

        scene.hosts.free = 1
        scene.hosts.misses = 1
        parked = await dispatcher.dispatch(item)

        assert parked == NoHost(replacement)
        assert scene.ports.names().count('dispatch_anchor') == 2
        assert scene.ports.names().count('remerge') == 2

        scene.ports.anchors = [_contained(_T1)]
        entry = await _launched(await dispatcher.dispatch(replacement))

        assert entry.item is replacement
        assert scene.ports.names().count('remerge') == 2

    async def test_a_replacement_is_rechecked_for_inv3_and_stacking_only(
        self, scene: _Scene,
    ) -> None:
        """Mechanism 2's inputs do not change during a re-merge, so a
        replacement is never re-merged again for them."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)
        replacement = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.previous_failed = True
        scene.ports.remerged = replacement

        entry = await _launched(await dispatcher.dispatch(item))

        assert _stale_discards(scene.ports) == ['previous_failed']
        assert scene.ports.names().count('remerge') == 1
        assert entry.item is replacement

    async def test_a_replacement_whose_base_died_during_the_remerge_is_remerged_as_a_straggler(
        self, scene: _Scene,
    ) -> None:
        """The merger is re-pointed once, from the original build to the
        second replacement, never at the first one the re-check discards."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        first, second = await scene.merged_item(), await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1)]
        scene.ports.replacement_dead_link = _DEAD_LINK
        replacements = iter([first, second])

        async def remerge_in_turn(claim: RemergeClaim) -> SpeculativeItem:
            return next(replacements)

        scene.ports.remerge_with = remerge_in_turn

        entry = await _launched(await dispatcher.dispatch(item))

        assert _in_order(scene.ports.calls, [
            ('remerge', 'vd-1'),
            ('dispatch_anchor', 'vd-1'),
            ('cleanup_owned', first.merge_wt),
            ('emit_dead_base_discard', _DEAD_LINK, VoidPoint.DISPATCH),
            ('record_item_commit_dead', DeadBaseSite.DISPATCH_VOID, False),
            ('remerge', 'vd-1'),
            ('reanchor_merger_on',),
            _OUT_OF_REMERGE,
        ]), scene.ports.calls
        assert scene.ports.names().count('remerge') == 2
        assert [(dead is item, new is second) for dead, new in scene.ports.reanchored] == [
            (True, True),
        ]
        assert entry.item is second

    async def test_a_second_remerge_raising_moves_the_merger_off_the_original_build(
        self, scene: _Scene,
    ) -> None:
        """The merger was never re-pointed at the first replacement, so the
        raise names the original build's commit to it."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        first = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1)]
        scene.ports.replacement_dead_link = _DEAD_LINK

        async def remerge_then_raise(claim: RemergeClaim) -> SpeculativeItem:
            if scene.ports.replacements:
                raise RuntimeError('second re-merge failed')
            return first

        scene.ports.remerge_with = remerge_then_raise

        with pytest.raises(RuntimeError, match='second re-merge failed'):
            await dispatcher.dispatch(item)

        assert item.merge_result.merge_commit
        assert scene.ports.calls[-2:] == [
            ('remerge', 'vd-1'), ('notify_merger_of_dead', item.merge_result.merge_commit),
        ]
        assert 'reanchor_merger_on' not in scene.ports.names()

    async def test_a_train_reaches_dispatch_decided_and_is_never_restacked(
        self, scene: _Scene,
    ) -> None:
        """A train is merged, verified and landed inside the merger, so the
        dispatcher only passes its outcome through: beside a live verify with
        a restack answer waiting, it reads no anchor and re-merges nothing."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        train = _decided_train(await scene.merged_item())
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1)]

        entry = await dispatcher.dispatch(train)

        assert isinstance(entry, InflightEntry)
        assert entry.passthrough_outcome is train.immediate_outcome
        assert scene.ports.calls == []

    async def test_a_dead_base_is_voided_even_when_main_could_not_be_read(
        self, scene: _Scene,
    ) -> None:
        """A cascade-parked follower's worktree may be gone, so a failed main
        read must not let a dead-based item launch."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.dead_link = _DEAD_LINK
        scene.ports.main = ''
        scene.ports.remerged = scene.decided_item(item)

        entry = await dispatcher.dispatch(item)

        assert ('emit_dead_base_discard', _DEAD_LINK, VoidPoint.DISPATCH) in scene.ports.calls
        assert scene.ports.names().count('remerge') == 1
        assert isinstance(entry, InflightEntry) and entry.passthrough_outcome is not None
        assert scene.hosts.acquired == []

    async def test_a_dead_base_takes_precedence_over_restacking(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.in_verify = True
        scene.ports.dead_link = _DEAD_LINK
        scene.ports.anchors = [_restack(_T1)]
        scene.ports.remerged = scene.decided_item(item)

        await dispatcher.dispatch(item)

        assert scene.ports.names().count('remerge') == 1
        assert ('record_item_commit_dead', DeadBaseSite.DISPATCH_VOID, False) in scene.ports.calls
        assert 'emit_stale_discard' not in scene.ports.names()


@pytest.mark.asyncio
class TestAReplacementIsRecheckedBeforeItLaunches:
    """Task 12567: a head's planned chain can publish while a successor is
    re-merged onto the head's own commit, so the replacement is re-checked
    against the live tip before it launches.

    The head is dispatched through the same dispatcher, its chain arriving
    through the real planned build, and the base decisions are the real
    policy's over a frontier holding the head.
    """

    @pytest.mark.parametrize('first_cause', ['dead_base', 'not_on_live_tip'])
    async def test_a_successor_reanchored_before_the_head_chains_dispatches_on_the_chain_tip(
        self, scene: _Scene, first_cause: str,
    ) -> None:
        release_head = asyncio.Event()
        dispatcher = scene.dispatcher(
            FakeVerifier(passes(), scripts={'head': hangs_until(release_head)}),
        )
        policy = scene.ports.policy = _LivePolicy()
        head_item = await scene.merged_item('head')
        head_commit = head_item.merge_result.merge_commit
        scene.ports.main = head_item.base_sha
        _, chain = await _one_link_chain(scene)
        scene.ports.placement = DeepPlacement(plan=_plan_for(head_item), depth_reason=None)
        build_gate = scene.ports.build_gate = asyncio.Event()
        dispatched_head = await dispatcher.dispatch(head_item)
        assert isinstance(dispatched_head, InflightEntry) and dispatched_head.chain is None
        head: InflightEntry = dispatched_head
        policy.frontier.append(head)
        scene.ports.placement = NO_DEEP_PLACEMENT
        scene.ports.in_verify = True
        successor = dataclasses.replace(
            await scene.merged_item('succ'), speculative=True, permit=policy.ledger.try_acquire(),
        )
        if first_cause == 'dead_base':
            scene.ports.dead_link = _DEAD_LINK
        claimed_tips: list[str | None] = []
        remerged: list[RealMergeItem] = []

        async def remerge_while_the_head_chains(claim: RemergeClaim) -> SpeculativeItem:
            claimed_tips.append(claim.anchor.tip)
            if len(claimed_tips) == 1:
                build_gate.set()
                await wait_responsive(
                    scene.ports.successor_base_decided.wait(),
                    label='the head published its chain',
                )
            assert claim.anchor.tip is not None
            built = await scene.merged_item('succ-remerged')
            remerged.append(dataclasses.replace(
                built, request=successor.request, base_sha=claim.anchor.tip, speculative=True,
                permit=claim.permit, remerge_base=claim.anchor,
            ))
            return remerged[-1]

        scene.ports.remerge_with = remerge_while_the_head_chains

        entry = await _launched(await dispatcher.dispatch(successor))

        assert claimed_tips == [head_commit, chain.tip]
        assert entry.item is remerged[1] and entry.item.base_sha == chain.tip
        first_discards = {'dead_base': [], 'not_on_live_tip': ['not_on_live_tip']}[first_cause]
        assert _stale_discards(scene.ports) == [*first_discards, 'not_on_live_tip']
        assert entry.item.permit is successor.permit
        assert policy.ledger.live == {successor.permit}
        assert ('cleanup_owned', remerged[0].merge_wt) in scene.ports.calls
        assert {successor.merge_result.merge_commit, remerged[0].merge_result.merge_commit} <= policy.dead
        release_head.set()
        assert head.verify_task is not None
        await wait_responsive(head.verify_task, label="the head's verify finished")


@contextlib.contextmanager
def _anchor_reasons(dispatcher: VerifyDispatcher) -> Iterator[list[object]]:
    """The anchor reason each launched verify's dispatch facts carry, read at
    the in-flight verify call."""
    reasons: list[object] = []
    real = dispatcher.run_inflight_verify

    async def recording(
        *args: Any, dispatch_facts: MergeVerifyDispatchFacts | None = None, **kwargs: Any,
    ) -> InflightVerifyResult:
        reasons.append(getattr(dispatch_facts, 'anchor_reason', None))
        return await real(*args, dispatch_facts=dispatch_facts, **kwargs)

    with mock.patch.object(dispatcher, 'run_inflight_verify', recording):
        yield reasons


@pytest.mark.asyncio
class TestAnchorReasonOnTheVerify:
    """Every merge_verify row names the base decision its dispatch ran under:
    a re-merged item's replacement carries its claim's reason, and an item
    launched as built carries the policy's answer."""

    async def test_a_restacked_item_carries_its_replacements_reason(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.in_verify = True
        scene.ports.anchors = [_restack(_T1)]
        scene.ports.remerged = dataclasses.replace(
            await scene.merged_item(), remerge_base=RemergeBase(_T1, RemergeReason.LIVE_TIP),
        )

        with _anchor_reasons(dispatcher) as reasons:
            await _launched(await dispatcher.dispatch(item))

        assert reasons == [RemergeReason.LIVE_TIP]

    async def test_a_contained_item_carries_live_tip(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        scene.ports.in_verify = True
        scene.ports.anchors = [_contained(_T1)]

        with _anchor_reasons(dispatcher) as reasons:
            await _launched(await dispatcher.dispatch(await scene.merged_item()))

        assert reasons == [RemergeReason.LIVE_TIP]

    async def test_an_item_with_no_permit_carries_no_permit(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        scene.ports.in_verify = True
        scene.ports.anchors = [DispatchAnchor(RemergeBase(None, RemergeReason.NO_PERMIT), restack=False)]

        with _anchor_reasons(dispatcher) as reasons:
            await _launched(await dispatcher.dispatch(await scene.merged_item()))

        assert reasons == [RemergeReason.NO_PERMIT]

    async def test_a_dead_base_remerge_carries_its_claims_reason(self, scene: _Scene) -> None:
        """The replacement is stamped with the anchor its claim decided
        (worker.py::SpeculativeMergeWorker._remerge), which here differs from
        the policy's no_tip answer."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(await scene.merged_item(), speculative=True)
        scene.ports.dead_link = _DEAD_LINK
        scene.ports.remerged = dataclasses.replace(
            await scene.merged_item(), remerge_base=RemergeBase(None, RemergeReason.TIP_VACATED),
        )

        with _anchor_reasons(dispatcher) as reasons:
            await _launched(await dispatcher.dispatch(item))

        assert reasons == [RemergeReason.TIP_VACATED]

    async def test_no_verify_in_flight_carries_no_tip(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.main = item.base_sha

        with _anchor_reasons(dispatcher) as reasons:
            await _launched(await dispatcher.dispatch(item))

        assert reasons == [RemergeReason.NO_TIP]


async def _git(repo: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        'git', *args, cwd=repo,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    assert proc.returncode == 0, err.decode()
    return out.decode().strip()


def _owner_of(item: RealMergeItem, tip: str | None) -> tested_tree.TreeMember:
    merge_commit = item.merge_result.merge_commit
    assert merge_commit is not None
    return tested_tree.TreeMember(
        request_id=item.request.request_id,
        task_id=item.request.task_id,
        merge_commit=merge_commit,
        tip=tip,
        own=True,
    )


async def _tree_of(dispatcher: VerifyDispatcher, item: RealMergeItem) -> tested_tree.TestedTree:
    entry = await _launched(await dispatcher.dispatch(item))
    assert entry.tree is not None
    return entry.tree


@pytest.mark.asyncio
class TestTheTestedTree:
    """PRD plans/merge-pool-batches-prd.md §6.1 and §7 row 2, at dispatch."""

    async def _with_branch_tip(self, item: RealMergeItem) -> RealMergeItem:
        tip = await _git(item.request.worktree, 'rev-parse', 'HEAD')
        return dataclasses.replace(item, merged_branch_tip=tip)

    async def test_a_base_on_mains_tip_is_its_own_root(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await self._with_branch_tip(await scene.merged_item())
        scene.ports.main = item.base_sha

        tree = await _tree_of(dispatcher, item)

        assert tree.base_commit == tree.root_commit == item.base_sha
        assert tree.members == (_owner_of(item, item.merged_branch_tip),)

    async def test_a_landed_commit_behind_mains_tip_is_its_own_root(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await self._with_branch_tip(await scene.merged_item())
        repo = scene.config.project_root
        old_main = item.base_sha
        advanced = await _git(repo, 'commit-tree', f'{old_main}^{{tree}}', '-p', old_main, '-m', 'advance')
        await _git(repo, 'update-ref', 'refs/heads/main', advanced, old_main)
        assert await scene.git_ops.get_main_sha() == advanced
        scene.ports.in_verify = True

        tree = await _tree_of(dispatcher, item)

        assert tree.base_commit == tree.root_commit == old_main
        assert tree.members == (_owner_of(item, item.merged_branch_tip),)

    async def test_a_base_on_an_in_flight_owner_is_built_on_that_owner_alone(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        main = await scene.git_ops.get_main_sha()
        ahead = await scene.merged_item('ahead')
        ahead_owner = _owner_of(ahead, 't' * 40)
        link = tested_tree.TreeMember(
            request_id='r-link', task_id='link', merge_commit='l' * 40, tip='k' * 40, own=True,
        )
        scene.ports.live_trees = (
            tested_tree.TestedTree(base_commit=main, root_commit=main, members=(ahead_owner, link)),
        )
        item = dataclasses.replace(
            await scene.merged_item(), base_sha=ahead_owner.merge_commit, speculative=True,
        )

        tree = await _tree_of(dispatcher, item)

        assert tree.base_commit == ahead_owner.merge_commit
        assert tree.root_commit == main
        assert tree.members == (ahead_owner.as_built_on(), _owner_of(item, None))

    async def test_a_base_no_live_entry_owns_has_no_root(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        ahead = await scene.merged_item('ahead')
        ahead_commit = ahead.merge_result.merge_commit
        assert ahead_commit is not None
        item = dataclasses.replace(
            await scene.merged_item(), base_sha=ahead_commit, speculative=True,
        )

        tree = await _tree_of(dispatcher, item)

        assert tree.base_commit == ahead_commit
        assert tree.root_commit is None
        assert tree.members == (_owner_of(item, None),)

    async def test_a_rebased_head_owner_has_no_tip(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = dataclasses.replace(
            await self._with_branch_tip(await scene.merged_item()), gate_rebase_of='x' * 40,
        )
        scene.ports.main = item.base_sha

        tree = await _tree_of(dispatcher, item)

        assert tree.members == (_owner_of(item, None),)

    async def test_the_tree_is_published_once(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        scene.ports.main = item.base_sha
        entry = await _launched(await dispatcher.dispatch(item))
        assert entry.tree is not None

        with pytest.raises(tested_tree.TestedTreeViolation):
            InflightEntrySlot(entry=entry).publish_tree(entry.tree)

    async def test_a_tree_that_cannot_be_recorded_leaves_none_and_the_verify_still_runs(
        self, scene: _Scene, caplog: pytest.LogCaptureFixture,
    ) -> None:
        verifier = FakeVerifier(passes())
        dispatcher = scene.dispatcher(verifier)
        item = await scene.merged_item()
        scene.ports.main = item.base_sha
        scene.ports.live_trees_error = RuntimeError('frontier unreadable')

        with caplog.at_level(logging.ERROR, logger='orchestrator.merge_lane'):
            entry = await _launched(await dispatcher.dispatch(item))

        assert entry.tree is None
        assert entry.verify_task is not None
        assert entry.verify_task.result().outcome is None
        assert verifier.verified == ['vd-1']
        [record] = [r for r in caplog.records if 'tested tree not recorded' in r.getMessage()]
        assert record.exc_info is not None
        assert str(record.exc_info[1]) == 'frontier unreadable'

    async def test_a_failed_main_containment_read_is_logged_and_leaves_no_root(
        self, scene: _Scene, caplog: pytest.LogCaptureFixture,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        unknown = 'e' * 40
        item = dataclasses.replace(await scene.merged_item(), base_sha=unknown, speculative=True)

        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            tree = await _tree_of(dispatcher, item)

        assert tree.base_commit == unknown
        assert tree.root_commit is None
        assert tree.members == (_owner_of(item, None),)
        [record] = [r for r in caplog.records if 'main containment' in r.getMessage()]
        assert record.levelno == logging.WARNING
        assert unknown in record.getMessage()
        assert record.exc_info is not None
        assert isinstance(record.exc_info[1], GitReadFailed)
        assert record.exc_info[1].stderr



def _plan_for(item: RealMergeItem) -> ChainPlan:
    """A one-link plan from *item*, its link a request queued behind it."""
    merge_commit = item.merge_result.merge_commit
    assert merge_commit is not None
    link = dataclasses.replace(
        item.request, task_id='link', request_id='mr-link',
        result=asyncio.get_running_loop().create_future(),
    )
    return ChainPlan(links=(link,), base=merge_commit, verify_is_local=True)


def _decisions(ports: _Ports) -> list[tuple[Any, ...]]:
    return [call[1:] for call in ports.calls if call[0] == 'decide_successor_base']


async def _one_link_chain(scene: _Scene) -> tuple[RealMergeItem, ChainResult]:
    """A merged link and the one-link chain onto it, which the fake build returns."""
    link = await scene.merged_item('link')
    link_commit = link.merge_result.merge_commit
    assert link_commit is not None
    chain = ChainResult(
        links=[('link', link_commit)], tip=link_commit, lane=link.merge_wt,
        link_request_ids=(link.request.request_id,), link_tips=('k' * 40,),
    )
    scene.ports.built = chain
    return link, chain


def _port_calls_at_verify(
    dispatcher: VerifyDispatcher, ports: _Ports, monkeypatch: pytest.MonkeyPatch,
) -> list[list[str]]:
    """The port calls already made as each post_merge_verify call is entered."""
    seen: list[list[str]] = []
    real = dispatcher.post_merge_verify

    def noting(*args: Any, **per_call: Any) -> Any:
        seen.append(ports.names())
        return real(*args, **per_call)

    monkeypatch.setattr(dispatcher, 'post_merge_verify', noting)
    return seen


@pytest.mark.asyncio
class TestAPlannedChainBuildsInTheVerifyTask:
    """Task 7824: a dispatch that plans a chain returns at once, and its verify task builds it."""

    async def test_dispatch_returns_before_a_planned_chain_is_built(
        self, scene: _Scene, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        item = await scene.merged_item()
        scene.ports.main = item.base_sha
        plan = _plan_for(item)
        scene.ports.placement = DeepPlacement(plan=plan, depth_reason=None)
        gate = scene.ports.build_gate = asyncio.Event()

        entry = await wait_responsive(dispatcher.dispatch(item), label='the dispatch returned')

        assert isinstance(entry, InflightEntry)
        assert entry.chain_plan is plan
        assert entry.chain is None and entry.tree is None
        assert entry.verify_task is not None and not entry.verify_task.done()
        gate.set()
        await _launched(entry)
        assert entry.verify_task.result().outcome is None
        assert [call['merge_sha'] for call in calls] == [item.merge_result.merge_commit]
        names = scene.ports.names()
        assert names.index('build_planned_chain') < names.index('decide_successor_base')
        assert ('note_tip_result', 1) in scene.ports.calls
        assert entry.tree is not None
        assert entry.tree.members == (_owner_of(item, item.merged_branch_tip),)

    async def test_a_built_chain_and_its_tree_are_published_before_the_tip_verify(
        self, scene: _Scene, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        calls = _recorded_per_call(dispatcher, monkeypatch)
        at_verify = _port_calls_at_verify(dispatcher, scene.ports, monkeypatch)
        item = await scene.merged_item()
        link, chain = await _one_link_chain(scene)
        link_commit = chain.tip
        scene.ports.main = item.base_sha
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)
        assert link.merge_wt is not None and link.merge_wt.exists()

        entry = await _launched(
            await wait_responsive(dispatcher.dispatch(item), label='the dispatch returned'),
        )

        link_member = tested_tree.TreeMember(
            request_id=link.request.request_id, task_id='link',
            merge_commit=link_commit, tip='k' * 40, own=True,
        )
        [names_at_verify] = at_verify
        assert 'decide_successor_base' in names_at_verify, 'decided before the tip verify'
        [(decided_chain, decided_tree)] = _decisions(scene.ports)
        assert decided_chain is chain
        assert decided_tree is not None
        assert decided_tree.members == (_owner_of(item, item.merged_branch_tip), link_member)
        assert decided_tree.verified_commit == link_commit
        assert entry.chain is chain and entry.tree is decided_tree
        assert [(call['merge_sha'], call['chain_items']) for call in calls] == [(link_commit, 2)]
        assert not link.merge_wt.exists(), 'the verify gave the cold chain lane back'

    async def test_a_green_tip_hands_its_verdict_to_the_head_and_the_links(
        self, scene: _Scene,
    ) -> None:
        """Task 7810: the adopting exit derives the vouch once, from the run's own
        request, verified commit and host, and hands the same object to both."""
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        _, chain = await _one_link_chain(scene)
        scene.ports.main = item.base_sha
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)

        entry = await _launched(await dispatcher.dispatch(item))

        expected = VouchingVerdict(
            request_id=item.request.request_id, merge_sha=chain.tip, host='local',
        )
        [adopt] = [call for call in scene.ports.calls if call[0] == 'adopt']
        assert adopt == ('adopt', item.request.task_id, expected, None)
        assert entry.verify_task is not None
        assert entry.verify_task.result().tip_vouch is adopt[2]

    async def test_a_green_tip_hands_its_type_gate_coverage_beside_its_verdict(
        self, scene: _Scene,
    ) -> None:
        """Task 10998: a tip whose type gate reported its tree hands that coverage,
        on the tip commit, to the adoption and returns the same object."""
        dispatcher = scene.dispatcher(TreeReportingVerifier(passes()))
        item = await scene.merged_item()
        _, chain = await _one_link_chain(scene)
        scene.ports.main = item.base_sha
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)

        entry = await _launched(await dispatcher.dispatch(item))

        tip_tree = await tree_objects.tree_of(scene.git_ops.project_root, chain.tip)
        [adopt] = [call for call in scene.ports.calls if call[0] == 'adopt']
        assert adopt[3] == TypecheckCoverage(gate_commit=chain.tip, gate_tree=tip_tree)
        assert entry.verify_task is not None
        assert entry.verify_task.result().typecheck_coverage is adopt[3]

    async def test_a_red_tip_hands_no_verdict(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(fails(category='test_failure', summary='red tip')))
        item = await scene.merged_item()
        await _one_link_chain(scene)
        scene.ports.main = item.base_sha
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)

        entry = await _launched(await dispatcher.dispatch(item))

        assert 'adopt' not in scene.ports.names()
        assert entry.verify_task is not None
        assert entry.verify_task.result().status == InflightStatus.REQUEUED
        assert entry.verify_task.result().tip_vouch is None
        assert entry.verify_task.result().typecheck_coverage is None

    async def test_the_chain_is_published_once(self, scene: _Scene) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        item = await scene.merged_item()
        _, chain = await _one_link_chain(scene)
        scene.ports.main = item.base_sha
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)
        entry = await _launched(await dispatcher.dispatch(item))
        assert entry.chain is chain
        refused = ChainResult(links=[], tip='r' * 40)

        with pytest.raises(ValueError, match='published once') as raised:
            InflightEntrySlot(entry=entry).publish_chain(refused)

        for named in (item.request.task_id, chain.tip, refused.tip):
            assert repr(named) in str(raised.value)
        assert entry.chain is chain

    async def test_a_chain_plan_needs_a_link_and_a_base(self, scene: _Scene) -> None:
        link = (await scene.merged_item('link')).request

        with pytest.raises(ValueError, match='at least one link and a base'):
            ChainPlan(links=(), base='b' * 40, verify_is_local=True)
        with pytest.raises(ValueError, match='at least one link and a base'):
            ChainPlan(links=(link,), base='', verify_is_local=True)
        assert ChainPlan(links=(link,), base='b' * 40, verify_is_local=True).depth == 2

    async def test_a_planned_entrys_tree_base_is_resolved_at_dispatch(
        self, scene: _Scene,
    ) -> None:
        dispatcher = scene.dispatcher(FakeVerifier(passes()))
        main = await scene.git_ops.get_main_sha()
        ahead = await scene.merged_item('ahead')
        ahead_owner = _owner_of(ahead, 't' * 40)
        scene.ports.live_trees = (
            tested_tree.TestedTree(base_commit=main, root_commit=main, members=(ahead_owner,)),
        )
        item = dataclasses.replace(
            await scene.merged_item(), base_sha=ahead_owner.merge_commit, speculative=True,
        )
        scene.ports.placement = DeepPlacement(plan=_plan_for(item), depth_reason=None)
        gate = scene.ports.build_gate = asyncio.Event()

        entry = await wait_responsive(dispatcher.dispatch(item), label='the dispatch returned')
        assert isinstance(entry, InflightEntry)
        scene.ports.live_trees = ()
        gate.set()
        await _launched(entry)

        assert entry.tree is not None
        assert (entry.tree.base_commit, entry.tree.root_commit) == (ahead_owner.merge_commit, main)
        assert entry.tree.members == (ahead_owner.as_built_on(), _owner_of(item, None))

    async def test_an_inflight_verify_call_takes_a_chain_or_a_planned_build_not_both(
        self, scene: _Scene,
    ) -> None:
        item = await scene.merged_item()
        merge_commit = item.merge_result.merge_commit
        assert merge_commit is not None

        with pytest.raises(ValueError) as refused:
            InflightVerifyCall(
                item=item, lease=_local_lease(),
                chain=ChainResult(links=[], tip=merge_commit),
                planned_build=PlannedChainBuild(_plan_for(item), lambda chain: None),
            )

        assert 'chain' in str(refused.value) and 'planned_build' in str(refused.value)


_HOMES = {
    'orchestrator.merge_lane.verify_dispatch': ('VerifyDispatcher', 'GATE_INLINE_VERIFY_FACTS'),
    'orchestrator.merge_lane.inflight_verify': (
        'InflightVerifyRun', 'InflightVerifyCall', 'InflightVerifyCounters',
        'resolve_dispatch_time_merge_base',
    ),
    'orchestrator.merge_lane.dispatch_ports': (
        'DispatchCustody', 'VerifyFrontier', 'ChainPlanning', 'SpeculationPermits',
        'DispatchRemerge', 'MainTip', 'DeadBases', 'MergerAnchor', 'DispatchWorktrees',
        'LeaseContention', 'LaneVerifyContext', 'VerifyRetryBudgets',
    ),
}
_GONE_FROM_WORKER_MODULE = (
    'resolve_dispatch_time_merge_base', '_slot_cancel', '_GATE_HISTORY_LEG_FACTS',
)
_GONE_FROM_WORKER_CLASS = (
    '_run_inflight_verify', '_lane_post_merge_verify', '_run_gate_history_leg',
    '_dispatch_item', '_launch_verify', '_remerge_at_dispatch', '_discard_unlaunched_replacement',
    'VERIFY_ABANDON_POLL_SECS', 'INFLIGHT_VERIFY_PROGRESS_BUDGET_SECS',
    'INFLIGHT_VERIFY_PROGRESS_PROBE_SECS', 'ORPHAN_REAP_TIMEOUT_SECS',
    'MAX_INFLIGHT_DEAD_VERIFY_ABORTS', 'MAX_CONTENDED_LEASE_DEFER_SECS',
    'CONTENDED_LEASE_REQUEUE_WARN_STREAK', 'CONTENDED_LEASE_DEFER_MIN_PERIOD_SECS',
)


@pytest.mark.parametrize(
    ('module', 'name'), [(m, n) for m, names in _HOMES.items() for n in names],
)
def test_each_verify_dispatch_name_lives_in_its_concern_module(module: str, name: str) -> None:
    assert hasattr(importlib.import_module(module), name)


@pytest.mark.parametrize('name', _GONE_FROM_WORKER_MODULE)
def test_the_worker_module_no_longer_defines_the_moved_name(name: str) -> None:
    assert not hasattr(importlib.import_module('orchestrator.merge_lane.worker'), name)


@pytest.mark.parametrize('name', _GONE_FROM_WORKER_CLASS)
def test_the_worker_no_longer_defines_the_moved_member(name: str) -> None:
    worker = importlib.import_module('orchestrator.merge_lane.worker')
    assert not hasattr(worker.SpeculativeMergeWorker, name)
