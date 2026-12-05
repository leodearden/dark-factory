"""The in-process task-verify admission gate (plans/verify-admission-fifo-prd.md, task α).

Driven only through the gate's public API — ``gate_for(tmp_path)``, its value
types, ``admit`` and ``snapshot`` — with the REAL flock from
``shared.verify_admission`` taken inside every granted body. The gate is not
behind the autouse ``_neutralize_verify_admission`` seam, so no marker is needed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import logging
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from shared.verify_admission import acquire_task_slot, is_gated_role

from orchestrator.task_priority import UNKNOWN_PRIORITY, TaskPriority
from orchestrator.verify_admission_gate import (
    ROLE_CLASSES,
    AdmissionGrant,
    AdmissionOrder,
    AdmissionPlan,
    AdmissionPolicy,
    AdmissionPriorityWiring,
    AdmissionRequest,
    PlanLatch,
    PriorityReading,
    gate_for,
    report_pick,
)

pytestmark = pytest.mark.medium


async def _until(
    predicate: Callable[[], bool], *, watching: asyncio.Task | None = None, timeout: float = 5.0,
) -> None:
    """Poll *predicate* under a deadline, surfacing *watching*'s own failure if it ends first."""
    async with asyncio.timeout(timeout):
        while not predicate():
            if watching is not None and watching.done():
                watching.result()
                raise AssertionError('the leg finished before reaching the awaited state')
            await asyncio.sleep(0.005)


async def _expect_cancelled(task: asyncio.Task) -> None:
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(5):
            await task


def _request(label: str, role: str = 'task') -> AdmissionRequest:
    return AdmissionPlan.begin(role=role, task_id=label).request(module=label, scope_kind=None)


class _Legs:
    """Admitted legs on one gate. Each granted body takes the REAL flock without
    waiting, asserts it got a slot, records its turn, then parks until released."""

    def __init__(self, slots_dir: Path, policy: AdmissionPolicy) -> None:
        self.gate = gate_for(slots_dir)
        self.slots_dir = slots_dir
        self.policy = policy
        self.granted: list[str] = []
        self.grants: dict[str, AdmissionGrant] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._release: dict[str, asyncio.Event] = {}

    def read_policy(self) -> AdmissionPolicy:
        return self.policy

    def start(self, label: str, request: AdmissionRequest, *, hold: bool = False) -> asyncio.Task:
        release = asyncio.Event()
        if not hold:
            release.set()
        self._release[label] = release
        task = asyncio.create_task(self._leg(label, request, release))
        self.tasks[label] = task
        return task

    async def _leg(self, label: str, request: AdmissionRequest, release: asyncio.Event) -> None:
        async with self.gate.admit(request, self.read_policy) as grant:
            with acquire_task_slot(
                request.role, slots_dir=self.slots_dir, n=self.policy.slots, wait=False,
            ) as held:
                assert held is True, f'{label}: granted a turn the flock had no slot for'
                self.granted.append(label)
                self.grants[label] = grant
                await release.wait()

    async def hold(self, label: str, request: AdmissionRequest | None = None) -> asyncio.Task:
        task = self.start(label, request or _request(label), hold=True)
        await _until(lambda: label in self.granted, watching=task)
        return task

    async def queue(
        self, label: str, request: AdmissionRequest | None = None, *, hold: bool = False,
    ) -> asyncio.Task:
        depth = self.gate.snapshot().depth
        task = self.start(label, request or _request(label), hold=hold)
        await _until(lambda: self.gate.snapshot().depth == depth + 1, watching=task)
        return task

    def release(self, label: str) -> None:
        self._release[label].set()

    def forget(self, label: str) -> asyncio.Task:
        return self.tasks.pop(label)

    async def finish(self) -> None:
        for release in self._release.values():
            release.set()
        async with asyncio.timeout(5):
            await asyncio.gather(*self.tasks.values())


def _policy(
    *, slots: int = 1, order: AdmissionOrder = 'arrival', promote_after_secs: float = 7200.0,
    priority_age_secs: float | None = None,
) -> AdmissionPolicy:
    return AdmissionPolicy(
        slots=slots, order=order, promote_after_secs=promote_after_secs,
        priority_age_secs=priority_age_secs,
    )


class TestRoleClasses:
    @pytest.mark.parametrize('role', ['merge', 'task', 'background', 'offline', 'no-such-role'])
    def test_role_classes_agree_with_the_gated_role_authority(self, role):
        assert (role in ROLE_CLASSES) == is_gated_role(role)

    def test_task_ranks_ahead_of_background(self):
        assert ROLE_CLASSES['task'] < ROLE_CLASSES['background']


class TestAdmissionPlan:
    def test_begin_stamps_a_unique_plan(self):
        first = AdmissionPlan.begin(role='task', task_id='42')
        second = AdmissionPlan.begin(role='task', task_id='42')

        assert first.plan_id != second.plan_id
        assert first.arrival <= second.arrival
        assert first.arrived_at.utcoffset() == timedelta(0)
        assert first.role == 'task'
        assert first.task_id == '42'

    def test_requests_of_one_plan_share_its_identity_and_arrival(self):
        plan = AdmissionPlan.begin(role='background', task_id=None)

        a = plan.request(module='a', scope_kind=None)
        b = plan.request(module='b', scope_kind='file_scoped')

        assert a.plan_id == b.plan_id == plan.plan_id
        assert a.plan_arrival == b.plan_arrival == plan.arrival
        assert (a.role, a.module, a.task_id) == ('background', 'a', None)
        assert (b.module, b.scope_kind) == ('b', 'file_scoped')

    def test_an_ungated_role_cannot_begin_a_plan(self):
        with pytest.raises(ValueError, match=r'only gated verify roles.*merge'):
            AdmissionPlan.begin(role='merge', task_id='1')

    def test_an_ungated_role_cannot_build_a_request(self):
        with pytest.raises(ValueError, match=r'only gated verify roles.*merge'):
            AdmissionRequest(
                role='merge', plan_id='p', plan_arrival=0.0,
                task_id=None, module=None, scope_kind=None,
            )

    def test_every_request_carries_its_plan_wall_clock_stamp(self):
        plan = AdmissionPlan.begin(role='task', task_id='7')

        request = plan.request(module='m', scope_kind=None)

        assert request.plan_arrived_at == plan.arrived_at
        assert request.plan_arrival == plan.arrival

    def test_a_plan_begun_without_wiring_carries_no_priority(self):
        plan = AdmissionPlan.begin(role='task', task_id='7')

        assert plan.priority_wiring is None
        assert plan.arrival_priority is None
        assert plan.request(module='m', scope_kind=None).priority_wiring is None


class _Lookup:
    """A dict-backed task priority lookup that records every task id it is asked about."""

    def __init__(self, answers: dict[str, TaskPriority] | None = None) -> None:
        self.answers = dict(answers or {})
        self.asked: list[str] = []

    def __call__(self, task_id: str, /) -> TaskPriority:
        self.asked.append(task_id)
        return self.answers.get(task_id, UNKNOWN_PRIORITY)


def _raising_lookup(task_id: str, /) -> TaskPriority:
    raise RuntimeError(f'the lookup is broken for {task_id}')


class TestAdmissionPriorityWiring:
    def test_the_wiring_is_a_frozen_value(self):
        wiring = AdmissionPriorityWiring(lookup=_Lookup(), note_pick=[].append)

        pytest.raises(dataclasses.FrozenInstanceError, setattr, wiring, 'lookup', None)

    def test_a_plan_keeps_its_wiring_on_itself_and_every_request(self):
        wiring = AdmissionPriorityWiring(lookup=_Lookup(), note_pick=[].append)
        plan = AdmissionPlan.begin(role='task', task_id='7', priority_wiring=wiring)

        first = plan.request(module='a', scope_kind=None)
        second = plan.request(module='b', scope_kind='file_scoped')

        assert plan.priority_wiring is wiring
        assert first.priority_wiring is wiring
        assert second.priority_wiring is wiring

    def test_the_wiring_is_not_part_of_a_request_value(self):
        wiring = AdmissionPriorityWiring(lookup=_Lookup(), note_pick=[].append)
        plan = AdmissionPlan.begin(role='task', task_id='7', priority_wiring=wiring)
        request = plan.request(module='m', scope_kind=None)

        assert request == dataclasses.replace(request, priority_wiring=None)
        assert 'priority' not in repr(request)

    def test_the_wiring_is_not_part_of_a_plan_value(self):
        wiring = AdmissionPriorityWiring(lookup=_Lookup(), note_pick=[].append)
        plan = AdmissionPlan.begin(role='task', task_id='7', priority_wiring=wiring)

        assert plan == dataclasses.replace(plan, priority_wiring=None, arrival_priority=None)

    def test_a_task_plan_reads_its_priority_once_at_begin(self):
        high = TaskPriority(tier='high', pinned=False, base_tier='high')
        lookup = _Lookup({'7': high})
        wiring = AdmissionPriorityWiring(lookup=lookup, note_pick=[].append)

        plan = AdmissionPlan.begin(role='task', task_id='7', priority_wiring=wiring)
        plan.request(module='a', scope_kind=None)
        plan.request(module='b', scope_kind=None)

        assert plan.arrival_priority == high
        assert lookup.asked == ['7']

    def test_a_raising_lookup_reads_as_unknown_at_begin(self):
        wiring = AdmissionPriorityWiring(lookup=_raising_lookup, note_pick=[].append)

        plan = AdmissionPlan.begin(role='task', task_id='7', priority_wiring=wiring)

        assert plan.arrival_priority == UNKNOWN_PRIORITY

    def test_a_background_plan_reads_no_priority(self):
        lookup = _Lookup()
        wiring = AdmissionPriorityWiring(lookup=lookup, note_pick=[].append)

        plan = AdmissionPlan.begin(role='background', task_id=None, priority_wiring=wiring)

        assert plan.arrival_priority is None
        assert lookup.asked == []


class TestPlanLatch:
    def test_a_fresh_latch_is_not_granted(self):
        assert PlanLatch().granted is False

    def test_marking_is_one_way(self):
        latch = PlanLatch()

        latch.mark_granted()
        latch.mark_granted()

        assert latch.granted is True

    def test_latches_compare_by_identity(self):
        a, b = PlanLatch(), PlanLatch()

        assert a != b
        assert a == a


class TestPlanGrantedRead:
    def test_a_begun_plan_has_not_been_granted(self):
        assert AdmissionPlan.begin(role='task', task_id='7').has_been_granted() is False

    def test_marking_the_plan_latch_reads_granted(self):
        plan = AdmissionPlan.begin(role='task', task_id='7')

        plan.latch.mark_granted()

        assert plan.has_been_granted() is True

    def test_two_plans_have_distinct_latches(self):
        first = AdmissionPlan.begin(role='task', task_id='7')
        second = AdmissionPlan.begin(role='task', task_id='7')

        first.latch.mark_granted()

        assert first.latch is not second.latch
        assert second.has_been_granted() is False

    def test_a_request_carries_its_plan_latch(self):
        plan = AdmissionPlan.begin(role='task', task_id='7')

        assert plan.request(module='m', scope_kind=None).plan_latch is plan.latch

    def test_the_latch_is_not_part_of_a_request_value(self):
        plan = AdmissionPlan.begin(role='task', task_id='7')
        first = plan.request(module='m', scope_kind=None)
        second = plan.request(module='m', scope_kind=None)
        detached = dataclasses.replace(first, plan_latch=None)

        assert first == second == detached
        assert 'latch' not in repr(first)


class TestAdmissionPolicy:
    def test_a_valid_policy_constructs(self):
        policy = AdmissionPolicy(slots=1, order='arrival', promote_after_secs=0.0)
        assert (policy.slots, policy.order, policy.promote_after_secs) == (1, 'arrival', 0.0)

    def test_zero_slots_is_a_paused_host_and_constructs(self):
        assert AdmissionPolicy(slots=0, order='arrival', promote_after_secs=1.0).slots == 0

    def test_negative_slots_is_rejected(self):
        with pytest.raises(ValueError, match=r'slots.*-1'):
            AdmissionPolicy(slots=-1, order='unordered', promote_after_secs=1.0)

    def test_an_unknown_order_is_rejected(self):
        with pytest.raises(ValueError, match=r'order.*fifo'):
            AdmissionPolicy(slots=1, order=cast(Any, 'fifo'), promote_after_secs=1.0)

    def test_a_negative_promote_age_is_rejected(self):
        with pytest.raises(ValueError, match=r'promote_after_secs.*-1'):
            AdmissionPolicy(slots=1, order='arrival', promote_after_secs=-1.0)

    def test_the_priority_order_is_accepted(self):
        policy = AdmissionPolicy(slots=1, order='priority', promote_after_secs=1.0)

        assert policy.order == 'priority'

    def test_no_tier_promotion_is_the_default(self):
        policy = AdmissionPolicy(slots=1, order='priority', promote_after_secs=1.0)

        assert policy.priority_age_secs is None

    def test_a_positive_priority_age_constructs(self):
        policy = AdmissionPolicy(
            slots=1, order='priority', promote_after_secs=1.0, priority_age_secs=14400.0,
        )

        assert policy.priority_age_secs == 14400.0

    @pytest.mark.parametrize('priority_age_secs', [0.0, -1.0])
    def test_a_non_positive_priority_age_is_rejected(self, priority_age_secs):
        with pytest.raises(ValueError, match=rf'priority_age_secs.*{priority_age_secs!r}'):
            AdmissionPolicy(
                slots=1, order='priority', promote_after_secs=1.0,
                priority_age_secs=priority_age_secs,
            )


class TestRegistry:
    def test_one_gate_per_slots_dir(self, tmp_path):
        assert gate_for(tmp_path) is gate_for(tmp_path)

    def test_the_key_is_the_resolved_path(self, tmp_path):
        assert gate_for(tmp_path) is gate_for(tmp_path / 'x' / '..')

    def test_distinct_dirs_get_distinct_gates(self, tmp_path):
        assert gate_for(tmp_path / 'a') is not gate_for(tmp_path / 'b')


class TestFreshSnapshot:
    def test_a_fresh_gate_is_empty(self, tmp_path):
        snap = gate_for(tmp_path).snapshot()

        assert snap.depth == 0
        assert snap.waiters == ()
        assert snap.holders == ()
        assert snap.oldest is None
        assert snap.oldest_wait_secs is None

    def test_the_snapshot_is_frozen(self, tmp_path):
        snap = gate_for(tmp_path).snapshot()

        with pytest.raises(dataclasses.FrozenInstanceError):
            cast(Any, snap).waiters = ()


@pytest.mark.asyncio
class TestArrivalOrder:
    async def test_same_class_plans_are_granted_in_arrival_order(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        await legs.hold('H')
        for label in ('A', 'B', 'C'):
            await legs.queue(label)

        legs.release('H')
        await legs.finish()

        assert legs.granted == ['H', 'A', 'B', 'C']

    async def test_the_plan_stamp_not_the_gate_arrival_orders_same_class_legs(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        requests = {label: _request(label) for label in ('A', 'B', 'C')}
        await legs.hold('H')
        for label in ('C', 'A', 'B'):
            await legs.queue(label, requests[label])

        legs.release('H')
        await legs.finish()

        assert legs.granted == ['H', 'A', 'B', 'C']

    async def test_a_plans_later_leg_queued_before_a_turn_frees_is_granted_ahead_of_a_later_plan(
        self, tmp_path,
    ):
        legs = _Legs(tmp_path, _policy())
        plan_p = AdmissionPlan.begin(role='task', task_id='P')
        p1 = plan_p.request(module='p1', scope_kind=None)
        p2 = plan_p.request(module='p2', scope_kind=None)
        q = _request('q')
        await legs.hold('p1', p1)
        await legs.queue('q', q)
        await legs.queue('p2', p2)

        legs.release('p1')
        await legs.finish()

        assert legs.granted == ['p1', 'p2', 'q']

    async def test_a_turn_that_frees_before_a_plans_next_leg_arrives_goes_to_a_later_plan(
        self, tmp_path,
    ):
        legs = _Legs(tmp_path, _policy())
        plan_p = AdmissionPlan.begin(role='task', task_id='P')
        p1 = plan_p.request(module='p1', scope_kind=None)
        p2 = plan_p.request(module='p2', scope_kind=None)
        q = _request('q')
        await legs.hold('p1', p1)
        await legs.queue('q', q, hold=True)

        legs.release('p1')
        await _until(lambda: 'q' in legs.granted, watching=legs.tasks['q'])
        await legs.queue('p2', p2)

        assert _queued_modules(legs) == ['p2']
        legs.release('q')
        await legs.finish()

        assert legs.granted == ['p1', 'q', 'p2']

    async def test_unordered_grants_every_permutation(self, tmp_path):
        seen: set[tuple[str, ...]] = set()
        all_orders = set(itertools.permutations('ABC'))
        for trial in range(400):
            slots_dir = tmp_path / str(trial)
            slots_dir.mkdir()
            legs = _Legs(slots_dir, _policy(order='unordered'))
            await legs.hold('H')
            for label in ('A', 'B', 'C'):
                await legs.queue(label)
            legs.release('H')
            await legs.finish()
            seen.add(tuple(legs.granted[1:]))
            if seen == all_orders and trial >= 59:
                break

        assert seen == all_orders

    async def test_a_task_plan_is_granted_before_an_earlier_background_plan(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        background = _request('G', role='background')
        task = _request('T')
        await legs.hold('H')
        await legs.queue('G', background)
        await legs.queue('T', task)

        legs.release('H')
        await legs.finish()

        assert legs.granted == ['H', 'T', 'G']

    @pytest.mark.parametrize(
        ('promote_after_secs', 'expected'),
        [(0.2, ['H', 'T1', 'G', 'T2']), (3600.0, ['H', 'T1', 'T2', 'G'])],
    )
    async def test_an_aged_background_waiter_ranks_with_tasks_on_its_own_stamp(
        self, tmp_path, promote_after_secs, expected,
    ):
        legs = _Legs(tmp_path, _policy(promote_after_secs=promote_after_secs))
        await legs.hold('H')
        await legs.queue('T1')
        await legs.queue('G', _request('G', role='background'))
        await asyncio.sleep(0.3)
        await legs.queue('T2')

        legs.release('H')
        await legs.finish()

        assert legs.granted == expected


@pytest.mark.asyncio
class TestGrantFacts:
    async def test_a_free_slot_grants_at_once(self, tmp_path):
        legs = _Legs(tmp_path, _policy())

        await legs.hold('H')

        grant = legs.grants['H']
        assert legs.gate.snapshot().depth == 0
        assert grant.depth_at_arrival == 0
        assert 0 <= grant.waited_secs < 1.0
        await legs.finish()

    @pytest.mark.parametrize('order', ['arrival', 'unordered'])
    async def test_a_waiter_grant_records_its_queue_and_wait(self, tmp_path, order):
        legs = _Legs(tmp_path, _policy(order=order))
        await legs.hold('H')
        for label in ('A', 'B', 'C'):
            await legs.queue(label)

        legs.release('H')
        await legs.finish()

        for depth, label in enumerate(('A', 'B', 'C')):
            grant = legs.grants[label]
            assert grant.depth_at_arrival == depth
            assert grant.waited_secs > 0
            assert grant.granted_at >= grant.arrived_at
            assert grant.order == order
            assert grant.slot_held is False
            assert grant.request.module == label


@pytest.mark.asyncio
class TestPolicyIsReadAtEachGrant:
    async def test_raising_slots_admits_a_second_holder_at_the_next_grant(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=1))
        await legs.hold('H')
        await legs.queue('A', hold=True)
        await legs.queue('B', hold=True)

        legs.policy = _policy(slots=2)
        legs.release('H')
        await _until(lambda: len(legs.gate.snapshot().holders) == 2)

        assert {h.request.module for h in legs.gate.snapshot().holders} == {'A', 'B'}
        await legs.finish()

    async def test_switching_to_arrival_order_applies_to_the_next_grant(self, tmp_path):
        legs = _Legs(tmp_path, _policy(order='unordered'))
        await legs.hold('H')
        for label in ('A', 'B', 'C'):
            await legs.queue(label, hold=True)

        legs.release('H')
        await _until(lambda: len(legs.granted) == 2)
        first = legs.granted[1]
        legs.policy = _policy(order='arrival')
        legs.release(first)
        await legs.finish()

        assert legs.granted[2:] == sorted({'A', 'B', 'C'} - {first})
        assert legs.grants[first].order == 'unordered'
        assert {legs.grants[label].order for label in legs.granted[2:]} == {'arrival'}


def _queued_modules(legs: _Legs) -> list[str | None]:
    return [w.request.module for w in legs.gate.snapshot().waiters]


def _holder_modules(legs: _Legs) -> list[str | None]:
    return [h.request.module for h in legs.gate.snapshot().holders]


@pytest.mark.asyncio
class TestPausedGate:
    async def test_a_zero_slot_gate_queues_its_waiter_without_running_it(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=0))

        await legs.queue('A')
        await asyncio.sleep(0.05)

        assert _queued_modules(legs) == ['A']
        assert legs.gate.snapshot().holders == ()
        assert legs.granted == []
        legs.policy = _policy(slots=1)
        legs.gate.redispatch(legs.policy)
        await legs.finish()

    async def test_redispatch_grants_a_queued_waiter_with_no_arrival_or_departure(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=0))
        await legs.queue('A', hold=True)

        legs.policy = _policy(slots=1)
        legs.gate.redispatch(legs.policy)

        assert _holder_modules(legs) == ['A']
        assert legs.gate.snapshot().depth == 0
        await _until(lambda: legs.granted == ['A'])
        await legs.finish()

    async def test_redispatch_picks_the_older_plan_first(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=0))
        older, younger = _request('A'), _request('B')
        await legs.queue('B', younger, hold=True)
        await legs.queue('A', older, hold=True)

        legs.policy = _policy(slots=1)
        legs.gate.redispatch(legs.policy)

        assert _holder_modules(legs) == ['A']
        assert _queued_modules(legs) == ['B']
        await legs.finish()
        assert legs.granted == ['A', 'B']

    async def test_a_holder_leaving_a_paused_gate_hands_no_turn_on(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=1))
        await legs.hold('H')
        await legs.queue('A', hold=True)

        legs.policy = _policy(slots=0)
        legs.release('H')
        await _until(lambda: legs.tasks['H'].done())
        await asyncio.sleep(0.05)

        assert legs.gate.snapshot().holders == ()
        assert _queued_modules(legs) == ['A']
        legs.policy = _policy(slots=1)
        legs.gate.redispatch(legs.policy)
        assert _holder_modules(legs) == ['A']
        await legs.finish()
        assert legs.granted == ['H', 'A']

    async def test_redispatch_on_an_empty_gate_grants_nothing(self, tmp_path):
        gate = gate_for(tmp_path)

        gate.redispatch(_policy(slots=1))

        assert gate.snapshot().depth == 0
        assert gate.snapshot().holders == ()

    async def test_redispatch_on_a_full_gate_grants_nothing(self, tmp_path):
        legs = _Legs(tmp_path, _policy(slots=1))
        await legs.hold('H')
        await legs.queue('A', hold=True)

        legs.gate.redispatch(legs.policy)

        assert _holder_modules(legs) == ['H']
        assert _queued_modules(legs) == ['A']
        await legs.finish()


def _loop_callback_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if 'Exception in callback' in r.getMessage()
        or 'InvalidStateError' in r.getMessage()
        or (r.exc_info is not None and isinstance(r.exc_info[1], asyncio.InvalidStateError))
    ]


@pytest.mark.asyncio
class TestCancellation:
    async def test_a_waiter_cancelled_in_the_queue_leaves_it(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        await legs.hold('H')
        await legs.queue('A')
        await legs.queue('B')

        await _expect_cancelled(_cancel(legs.forget('A')))

        assert [w.request.module for w in legs.gate.snapshot().waiters] == ['B']
        legs.release('H')
        await legs.finish()
        assert legs.granted == ['H', 'B']
        assert legs.gate.snapshot().depth == 0
        assert legs.gate.snapshot().holders == ()

    @pytest.mark.parametrize('release_first', [True, False])
    async def test_a_cancel_racing_its_grant_leaks_no_holder(self, tmp_path, caplog, release_first):
        caplog.set_level(logging.WARNING)
        legs = _Legs(tmp_path, _policy())
        holder = legs.gate.admit(_request('H'), legs.read_policy)
        await holder.__aenter__()
        await legs.queue('A')
        waiter = legs.forget('A')

        if release_first:
            await holder.__aexit__(None, None, None)
            waiter.cancel()
        else:
            waiter.cancel()
            await holder.__aexit__(None, None, None)
        await _expect_cancelled(waiter)

        assert legs.gate.snapshot().holders == ()
        assert legs.gate.snapshot().depth == 0
        async with asyncio.timeout(1):
            async with legs.gate.admit(_request('N'), legs.read_policy) as grant:
                assert grant.depth_at_arrival == 0
        assert _loop_callback_errors(caplog) == []

    async def test_a_body_that_raises_hands_its_turn_on(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        fail = asyncio.Event()

        async def failing_holder() -> None:
            async with legs.gate.admit(_request('H'), legs.read_policy):
                await fail.wait()
                raise RuntimeError('the admitted body failed')

        holder = asyncio.create_task(failing_holder())
        await _until(lambda: len(legs.gate.snapshot().holders) == 1, watching=holder)
        await legs.queue('A')

        fail.set()
        with pytest.raises(RuntimeError, match='the admitted body failed'):
            async with asyncio.timeout(5):
                await holder
        await legs.finish()

        assert legs.granted == ['A']
        assert legs.gate.snapshot().holders == ()

    async def test_dispatch_skips_a_cancelled_waiter_it_reaches_first(self, tmp_path):
        legs = _Legs(tmp_path, _policy())
        holder = legs.gate.admit(_request('H'), legs.read_policy)
        await holder.__aenter__()
        await legs.queue('A')
        await legs.queue('B')

        cancelled = legs.forget('A')
        cancelled.cancel()
        await holder.__aexit__(None, None, None)
        await _expect_cancelled(cancelled)
        await legs.finish()

        assert legs.granted == ['B']
        assert legs.gate.snapshot().depth == 0
        assert legs.gate.snapshot().holders == ()


def _cancel(task: asyncio.Task) -> asyncio.Task:
    task.cancel()
    return task


def _wired(lookup: Callable[[str], TaskPriority], picks: list[TaskPriority] | None = None) -> AdmissionPriorityWiring:
    return AdmissionPriorityWiring(lookup=lookup, note_pick=(picks if picks is not None else []).append)


def _backdated(plan: AdmissionPlan, secs: float) -> AdmissionPlan:
    """*plan* as if it had begun *secs* ago: both of its public stamps move back together."""
    return dataclasses.replace(
        plan,
        arrival=time.monotonic() - secs,
        arrived_at=datetime.now(UTC) - timedelta(seconds=secs),
    )


def _plan(
    task_id: str | None, wiring: AdmissionPriorityWiring | None, *,
    role: str = 'task', waited_secs: float = 0.0,
) -> AdmissionPlan:
    return _backdated(AdmissionPlan.begin(role=role, task_id=task_id, priority_wiring=wiring), waited_secs)


def _task_leg(
    label: str, wiring: AdmissionPriorityWiring | None, *, waited_secs: float = 0.0,
) -> AdmissionRequest:
    return _plan(label, wiring, waited_secs=waited_secs).request(module=label, scope_kind=None)


def _background_leg(label: str, *, waited_secs: float = 0.0) -> AdmissionRequest:
    plan = _plan(None, None, role='background', waited_secs=waited_secs)
    return plan.request(module=label, scope_kind=None)


async def _granted_order(
    tmp_path: Path, policy: AdmissionPolicy, queued: list[tuple[str, AdmissionRequest]],
) -> list[str]:
    """Queue *queued* in its order behind a holder, release it, and answer the grant order after it."""
    legs = _Legs(tmp_path, policy)
    await legs.hold('H')
    for label, request in queued:
        await legs.queue(label, request)
    legs.release('H')
    await legs.finish()
    assert legs.granted[0] == 'H'
    return legs.granted[1:]


_PRIORITY = _policy(order='priority', promote_after_secs=3600.0)


@pytest.mark.asyncio
class TestPriorityOrder:
    async def test_a_later_high_tier_leg_is_granted_before_an_earlier_low_tier_one(self, tmp_path):
        wiring = _wired(_Lookup({'LO': TaskPriority(tier='low'), 'HI': TaskPriority(tier='high')}))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('LO', _task_leg('LO', wiring)),
            ('HI', _task_leg('HI', wiring)),
        ])

        assert granted == ['HI', 'LO']

    async def test_a_promoted_background_leg_is_the_oldest_high_waiter(self, tmp_path):
        wiring = _wired(_Lookup({
            'C': TaskPriority(tier='critical'),
            'HI': TaskPriority(tier='high'),
            'M': TaskPriority(tier='medium'),
        }))
        queued = [
            ('C', _task_leg('C', wiring)),
            ('HI', _task_leg('HI', wiring)),
            ('M', _task_leg('M', wiring)),
            ('G', _background_leg('G', waited_secs=3700.0)),
        ]
        random.Random(8261).shuffle(queued)

        granted = await _granted_order(tmp_path, _PRIORITY, queued)

        assert granted == ['C', 'G', 'HI', 'M']

    async def test_an_unpromoted_background_leg_goes_after_every_task_leg(self, tmp_path):
        wiring = _wired(_Lookup({'LO': TaskPriority(tier='low'), 'POL': TaskPriority(tier='polish')}))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('G', _background_leg('G', waited_secs=60.0)),
            ('LO', _task_leg('LO', wiring)),
            ('POL', _task_leg('POL', wiring)),
        ])

        assert granted == ['LO', 'POL', 'G']

    @pytest.mark.parametrize('waited_secs', [(60.0, 120.0), (3700.0, 3800.0)])
    async def test_background_legs_among_themselves_go_by_plan_arrival(self, tmp_path, waited_secs):
        younger, older = waited_secs

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('G1', _background_leg('G1', waited_secs=younger)),
            ('G2', _background_leg('G2', waited_secs=older)),
        ])

        assert granted == ['G2', 'G1']

    async def test_a_low_leg_aged_one_period_ranks_as_an_older_medium(self, tmp_path):
        wiring = _wired(_Lookup({
            'M': TaskPriority(tier='medium'),
            'HI': TaskPriority(tier='high'),
            'LO': TaskPriority(tier='low'),
        }))
        policy = _policy(order='priority', promote_after_secs=36000.0, priority_age_secs=3600.0)

        granted = await _granted_order(tmp_path, policy, [
            ('M', _task_leg('M', wiring)),
            ('LO', _task_leg('LO', wiring, waited_secs=3700.0)),
            ('HI', _task_leg('HI', wiring)),
        ])

        assert granted == ['HI', 'LO', 'M']

    async def test_promotion_never_lifts_a_leg_past_high(self, tmp_path):
        wiring = _wired(_Lookup({
            'P': TaskPriority(tier='pinned', pin_order=1),
            'C': TaskPriority(tier='critical'),
            'HI': TaskPriority(tier='high'),
            'POL': TaskPriority(tier='polish'),
        }))
        policy = _policy(order='priority', promote_after_secs=360000.0, priority_age_secs=3600.0)

        granted = await _granted_order(tmp_path, policy, [
            ('POL', _task_leg('POL', wiring, waited_secs=36000.0)),
            ('HI', _task_leg('HI', wiring)),
            ('C', _task_leg('C', wiring)),
            ('P', _task_leg('P', wiring)),
        ])

        assert granted == ['P', 'C', 'POL', 'HI']

    async def test_with_no_priority_age_nothing_is_promoted(self, tmp_path):
        wiring = _wired(_Lookup({'M': TaskPriority(tier='medium'), 'LO': TaskPriority(tier='low')}))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('LO', _task_leg('LO', wiring, waited_secs=37000.0)),
            ('M', _task_leg('M', wiring)),
        ])

        assert granted == ['M', 'LO']

    async def test_an_older_age_anchor_goes_first_within_a_tier(self, tmp_path):
        now = datetime.now(UTC)
        wiring = _wired(_Lookup({
            'A': TaskPriority(tier='high', age_anchor=now - timedelta(hours=1)),
            'B': TaskPriority(tier='high', age_anchor=now - timedelta(hours=5)),
        }))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('A', _task_leg('A', wiring, waited_secs=600.0)),
            ('B', _task_leg('B', wiring)),
        ])

        assert granted == ['B', 'A']

    async def test_with_no_anchor_the_older_plan_goes_first_within_a_tier(self, tmp_path):
        wiring = _wired(_Lookup({'A': TaskPriority(tier='high'), 'B': TaskPriority(tier='high')}))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('A', _task_leg('A', wiring)),
            ('B', _task_leg('B', wiring, waited_secs=600.0)),
        ])

        assert granted == ['B', 'A']

    async def test_a_plans_later_module_keeps_the_plans_place(self, tmp_path):
        wiring = _wired(_Lookup({'A': TaskPriority(tier='medium'), 'B': TaskPriority(tier='medium')}))
        plan_a = _plan('A', wiring, waited_secs=10.0)

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('B', _task_leg('B', wiring)),
            ('A2', plan_a.request(module='A2', scope_kind=None)),
        ])

        assert granted == ['A2', 'B']

    async def test_pinned_legs_go_by_pin_order_ahead_of_critical(self, tmp_path):
        wiring = _wired(_Lookup({
            'C': TaskPriority(tier='critical'),
            'P2': TaskPriority(tier='pinned', pin_order=2),
            'P1': TaskPriority(tier='pinned', pin_order=1),
        }))

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('C', _task_leg('C', wiring, waited_secs=600.0)),
            ('P2', _task_leg('P2', wiring, waited_secs=300.0)),
            ('P1', _task_leg('P1', wiring)),
        ])

        assert granted == ['P1', 'P2', 'C']

    async def test_the_lookup_is_read_at_each_pick(self, tmp_path):
        lookup = _Lookup({
            'A': TaskPriority(tier='high'),
            'B': TaskPriority(tier='medium'),
            'C': TaskPriority(tier='low'),
        })
        wiring = _wired(lookup)
        legs = _Legs(tmp_path, _PRIORITY)
        await legs.hold('H')
        await legs.queue('A', _task_leg('A', wiring), hold=True)
        await legs.queue('B', _task_leg('B', wiring))
        await legs.queue('C', _task_leg('C', wiring))

        legs.release('H')
        await _until(lambda: 'A' in legs.granted)
        lookup.answers['C'] = TaskPriority(tier='critical')
        legs.release('A')
        await legs.finish()

        assert legs.granted == ['H', 'A', 'C', 'B']

    @pytest.mark.parametrize('broken', ['unknown', 'raising'])
    async def test_an_unknown_tier_ranks_as_medium(self, tmp_path, broken):
        known = _wired(_Lookup({'HI': TaskPriority(tier='high'), 'LO': TaskPriority(tier='low')}))
        unknown = _wired(_Lookup() if broken == 'unknown' else _raising_lookup)

        granted = await _granted_order(tmp_path, _PRIORITY, [
            ('LO', _task_leg('LO', known)),
            ('U', _task_leg('U', unknown)),
            ('HI', _task_leg('HI', known)),
        ])

        assert granted == ['HI', 'U', 'LO']

    @pytest.mark.parametrize('order', ['arrival', 'unordered'])
    async def test_other_orders_never_read_the_lookup(self, tmp_path, order):
        lookup = _Lookup({'LO': TaskPriority(tier='low'), 'HI': TaskPriority(tier='high')})
        wiring = _wired(lookup)
        low, high = _task_leg('LO', wiring), _task_leg('HI', wiring)
        asked_at_begin = list(lookup.asked)
        legs = _Legs(tmp_path, _policy(order=order))
        await legs.hold('H')
        await legs.queue('LO', low)
        await legs.queue('HI', high)

        legs.release('H')
        await legs.finish()

        assert lookup.asked == asked_at_begin
        assert {legs.grants[label].reading for label in legs.granted} == {None}
        if order == 'arrival':
            assert legs.granted == ['H', 'LO', 'HI']


def _secs(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds()


@pytest.mark.asyncio
class TestPriorityGrantFacts:
    async def test_a_task_grant_carries_what_the_pick_read_from_the_anchor(self, tmp_path):
        anchor = datetime.now(UTC) - timedelta(seconds=600)
        answer = TaskPriority(tier='pinned', base_tier='low', pinned=True, pin_order=3, age_anchor=anchor)
        legs = _Legs(tmp_path, _PRIORITY)
        request = _task_leg('A', _wired(_Lookup({'A': answer})), waited_secs=60.0)

        before = datetime.now(UTC)
        await legs.hold('A', request)
        after = datetime.now(UTC)
        await legs.finish()

        reading = legs.grants['A'].reading
        assert isinstance(reading, PriorityReading)
        assert reading.priority == answer
        assert (reading.priority.tier, reading.priority.base_tier) == ('pinned', 'low')
        assert reading.age.from_anchor is True
        assert _secs(anchor, before) <= reading.age.secs <= _secs(anchor, after)

    async def test_with_no_anchor_the_reading_ages_from_the_plan_stamp(self, tmp_path):
        answer = TaskPriority(tier='high', base_tier='high', pinned=False)
        legs = _Legs(tmp_path, _PRIORITY)
        request = _task_leg('A', _wired(_Lookup({'A': answer})), waited_secs=300.0)
        arrived_at = request.plan_arrived_at
        assert arrived_at is not None

        before = datetime.now(UTC)
        await legs.hold('A', request)
        after = datetime.now(UTC)
        await legs.finish()

        reading = legs.grants['A'].reading
        assert reading is not None
        assert reading.priority == answer
        assert reading.age.from_anchor is False
        assert _secs(arrived_at, before) <= reading.age.secs <= _secs(arrived_at, after)

    async def test_a_background_grant_carries_no_reading(self, tmp_path):
        legs = _Legs(tmp_path, _PRIORITY)

        await legs.hold('G', _background_leg('G', waited_secs=3700.0))
        await legs.finish()

        assert legs.grants['G'].reading is None


@pytest.mark.asyncio
class TestReportPick:
    async def test_a_task_grant_under_priority_is_reported_once(self, tmp_path):
        picks: list[TaskPriority] = []
        answer = TaskPriority(tier='low')
        legs = _Legs(tmp_path, _PRIORITY)
        await legs.hold('A', _task_leg('A', _wired(_Lookup({'A': answer}), picks)))
        await legs.finish()

        report_pick(legs.grants['A'])

        assert picks == [answer]

    async def test_a_background_grant_is_not_reported(self, tmp_path):
        picks: list[TaskPriority] = []
        wiring = _wired(_Lookup(), picks)
        legs = _Legs(tmp_path, _PRIORITY)
        await legs.hold('G', _plan(None, wiring, role='background').request(module='G', scope_kind=None))
        await legs.finish()

        report_pick(legs.grants['G'])

        assert picks == []

    async def test_a_grant_under_arrival_is_not_reported(self, tmp_path):
        picks: list[TaskPriority] = []
        legs = _Legs(tmp_path, _policy(order='arrival'))
        await legs.hold('A', _task_leg('A', _wired(_Lookup({'A': TaskPriority(tier='low')}), picks)))
        await legs.finish()

        report_pick(legs.grants['A'])

        assert picks == []

    async def test_a_request_with_no_wiring_is_not_reported(self, tmp_path):
        legs = _Legs(tmp_path, _PRIORITY)
        await legs.hold('A', _task_leg('A', None))
        await legs.finish()

        report_pick(legs.grants['A'])

        assert legs.grants['A'].reading is not None
