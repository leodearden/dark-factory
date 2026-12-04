"""A verify host is released at the verdict, not at landing (task 8526, policy δ).

``plans/merge-lane-policy-prd.md`` §7 boundary row 5, at K = hosts + 1: a
follower whose laptop verify has passed frees the laptop at its verdict, and
because its tree contains the head it lands the head on that verdict and
cancels the head's verify, freeing the head's host too (task 10995); the next
follower verifies stacked on the host the policy prefers, and all three land in
submission order with no gate re-verify.  Row 6 at K = hosts + 1 is a case
of test_merge_queue_rebased_landing_dead_base.py::TestRebasedHeadWaitsFirstForAHost.

Each scene runs a real lane over a real tmp repo and observes only the lane's
snapshot, request outcomes, the injected verifier and the injected event store.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _git_fixtures import seed_repo
from _merge_lane_fakes import FakeVerifier, VerifyScript, lane_scene_config, passes
from _merge_worker_drive import HEAVY_BARRIER_TEST_TIMEOUT
from _orch_helpers import wait_responsive
from _verify_result_doubles import real_verify_result
from test_merge_queue_rebased_landing_dead_base import _running_lane, _submitted, _until
from test_merge_speculation import _LateArrivalFakeEventStore

from orchestrator.config import GitConfig, MergeDeepConfig, OrchestratorConfig
from orchestrator.event_store import EventType
from orchestrator.git_ops import GitOps, _run
from orchestrator.merge_lane import MergeLane
from orchestrator.merge_lane.vouching_verdict import VouchingVerdict
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.medium

_SETTLE_TIMEOUT = 30.0
_RELEASED = 'verified_pending_landing'


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    return seed_repo(tmp_path / 'repo')


@pytest.fixture
def git_config() -> GitConfig:
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
    )


@pytest.fixture
def git_ops(git_config: GitConfig, git_repo: Path) -> GitOps:
    return GitOps(git_config, git_repo)


@pytest.fixture
def config(git_repo: Path, git_config: GitConfig) -> OrchestratorConfig:
    """Policy pinned, deep chains off (task 7720), so each follower is its own dispatch."""
    config = lane_scene_config(
        git_repo, git_config, verify_host_policy='prefer_local',
    ).model_copy(update={'merge_deep': MergeDeepConfig(chain_cap=0)})
    assert config.merge_deep.chain_cap == 0
    return config


class _PerCallGatedRemote:
    """A fake remote whose k-th ``run_merge_verify`` call waits on its own release.

    ``entered[k]`` is set when call k starts; the call returns a pass once
    ``release[k]`` is set.
    """

    def __init__(self, name: str, calls: int) -> None:
        self.entered = [asyncio.Event() for _ in range(calls)]
        self.release = [asyncio.Event() for _ in range(calls)]
        self.runner = MagicMock()
        self.runner.name = name
        self.runner.is_local = False
        self.runner.run_merge_verify = AsyncMock(side_effect=self._verify)
        self.runner.cancel_verify = AsyncMock(return_value=0)
        self.runner.probe_clean = AsyncMock(return_value=True)
        self._calls = 0

    async def _verify(self, *_args: Any, **_kwargs: Any) -> VerifyResult:
        call = self._calls
        self._calls += 1
        self.entered[call].set()
        await self.release[call].wait()
        return real_verify_result(True)

    def release_all(self) -> None:
        for event in self.release:
            event.set()


def _occupancy(lane: MergeLane) -> dict:
    """The lane's occupancy, checked: no more leased frontier entries than hosts."""
    occ = lane.snapshot()['occupancy']
    leased = sum(len(task_ids) for task_ids in occ['inflight_by_host'].values())
    assert leased <= occ['hosts_total'], occ
    return occ


def _row(lane: MergeLane, task_id: str) -> tuple[str, str] | None:
    """*task_id*'s (host, activity) occupancy row, or None."""
    rows = [r for r in _occupancy(lane)['leases'] if r['task_id'] == task_id]
    return (rows[0]['host'], rows[0]['activity']) if rows else None


def _rows(store: _LateArrivalFakeEventStore, kind: EventType, task_id: str) -> list[dict]:
    return [e['data'] for e in store.speculative_events(kind) if e['task_id'] == task_id]


def _landings(store: _LateArrivalFakeEventStore) -> list[str]:
    """Task ids in the order the lane landed them (its ``merge_attempt`` done rows)."""
    return [
        e['task_id'] for e in store.events
        if e['type'] is EventType.merge_attempt and e['data'].get('outcome') == 'done'
    ]


async def _first_parent_chain(repo: Path, count: int) -> list[str]:
    rc, out, err = await _run(['git', 'rev-list', '--first-parent', f'-n{count}', 'main'], cwd=repo)
    assert rc == 0, err
    return out.split()


@pytest.mark.asyncio
@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestLaptopReleasedAtVerdict:

    async def test_a_verified_follower_adopts_the_head_it_contains_and_frees_the_laptop(
        self, git_ops: GitOps, config: OrchestratorConfig, git_repo: Path,
    ) -> None:
        """B's laptop green contains A, so it cancels A's local verify and A lands
        on B's verdict (task 10995); C then verifies on the freed local host,
        which this scene's prefer_local policy picks, and lands third on its
        own. C's commit is built on B's whether or not B has landed by C's
        dispatch, so its verify row's base relation is not pinned."""
        a_release = asyncio.Event()
        verifier = FakeVerifier(scripts={
            'lv-a': VerifyScript(result=passes().result, release=a_release),
        })
        laptop = _PerCallGatedRemote('laptop', calls=1)
        store = _LateArrivalFakeEventStore()

        async with _running_lane(
            git_ops, verifier=verifier, event_store=store,
            speculation_depth=3, remote_runners=[laptop.runner],
        ) as (lane, queue):
            lane.verify_dispatch.VERIFY_ABANDON_POLL_SECS = 0.02
            try:
                reqs = [await _submitted(git_ops, config, tid) for tid in ('lv-a', 'lv-b', 'lv-c')]
                for req in reqs:
                    await queue.put(req)
                await asyncio.wait_for(verifier.await_entry(1), timeout=_SETTLE_TIMEOUT)
                await wait_responsive(laptop.entered[0].wait(), label='B to enter the laptop')

                laptop.release[0].set()
                outcomes = [
                    await wait_responsive(req.result, label=f'{req.task_id} outcome')
                    for req in reqs
                ]
                assert lane.speculation_accounting_violations() == []
                _occupancy(lane)
            finally:
                a_release.set()
                laptop.release_all()

        assert [o.status for o in outcomes] == ['done', 'done', 'done'], outcomes
        assert _landings(store) == ['lv-a', 'lv-b', 'lv-c']
        assert [row['cause'] for row in _rows(store, EventType.merge_verify_cancelled, 'lv-a')] == [
            'tip_adopted',
        ]
        b_merge = outcomes[1].merge_sha
        assert b_merge is not None
        assert outcomes[0].vouched_by == VouchingVerdict(
            request_id=reqs[1].request_id, merge_sha=b_merge, host='laptop',
        )
        assert [o.vouched_by for o in outcomes[1:]] == [None, None]
        assert await _first_parent_chain(git_repo, 3) == [o.merge_sha for o in reversed(outcomes)]
        assert [row['runner'] for row in _rows(store, EventType.merge_verify, 'lv-c')] == ['local']
        assert [c.task_id for c in verifier.verify_calls] == ['lv-a', 'lv-c']
        assert laptop.runner.run_merge_verify.await_count == 1
        for tid, outcome in zip(('lv-b', 'lv-c'), outcomes[1:], strict=True):
            assert [row['merge_sha'] for row in _rows(store, EventType.merge_verify, tid)] == [
                outcome.merge_sha,
            ], f'{tid} landed the commit it verified, stacked on its predecessor'
        for tid in ('lv-a', 'lv-b', 'lv-c'):
            assert [
                row for row in _rows(store, EventType.merge_attempt, tid)
                if row.get('outcome') == 'gate_retry'
            ] == []
            assert _rows(store, EventType.merge_reverify_gate, tid) == []


@pytest.mark.asyncio
@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestPersistentMergeLaneKeepsItsLease:
    """A verdict in the persistent ``_merge-verify`` lane keeps its host to landing.

    That lane is a singleton the entry's landing still runs in, and its held
    local lease is what stops a second local dispatch from resetting it
    (merge_lane/liveness.py::_acquire_warm_verify_worktree).
    """

    async def test_a_local_verdict_in_the_persistent_lane_holds_local_until_it_lands(
        self, git_ops: GitOps, git_repo: Path, git_config: GitConfig,
    ) -> None:
        config = lane_scene_config(
            git_repo,
            git_config.model_copy(update={
                'persistent_merge_worktree': True, 'merge_spec_warm_lane_pool': False,
            }),
            verify_host_policy='prefer_remote',
        ).model_copy(update={'merge_deep': MergeDeepConfig(chain_cap=0)})
        assert config.git.persistent_merge_worktree is True
        assert config.git.merge_spec_warm_lane_pool is False
        assert config.merge_deep.chain_cap == 0
        verifier = FakeVerifier()
        laptop = _PerCallGatedRemote('laptop', calls=1)
        store = _LateArrivalFakeEventStore()
        persistent = git_ops.persistent_merge_worktree_path

        async with _running_lane(
            git_ops, verifier=verifier, event_store=store,
            speculation_depth=3, remote_runners=[laptop.runner],
        ) as (lane, queue):
            lane.verify_dispatch.VERIFY_ABANDON_POLL_SECS = 0.02
            try:
                req_h = await _submitted(git_ops, config, 'pl-h')
                req_a = await _submitted(git_ops, config, 'pl-a')
                await queue.put(req_h)
                await queue.put(req_a)
                await wait_responsive(laptop.entered[0].wait(), label='H to enter the laptop')
                await _until(
                    lambda: _row(lane, 'pl-a') == ('local', 'finished'),
                    what="A's local verdict, its lease held",
                )
                assert [c.task_id for c in verifier.verify_calls] == ['pl-a']
                assert verifier.verify_calls[0].worktree.resolve() == persistent.resolve()
                local = next(h for h in lane.snapshot()['hosts'] if h['name'] == 'local')
                assert local['slot_state'] == 'busy', lane.snapshot()['hosts']
                assert not req_h.result.done(), 'precondition: H still verifies'

                laptop.release[0].set()
                outcome_h = await wait_responsive(req_h.result, label='pl-h outcome')
                outcome_a = await wait_responsive(req_a.result, label='pl-a outcome')
            finally:
                laptop.release_all()

        assert (outcome_h.status, outcome_a.status) == ('done', 'done'), (outcome_h, outcome_a)
        assert _landings(store) == ['pl-h', 'pl-a']
        assert persistent.exists(), 'the persistent merge lane survives its landing'
