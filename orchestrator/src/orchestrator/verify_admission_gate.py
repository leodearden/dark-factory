"""In-process ordered admission gate in front of the task-verify flock slot.

Gated verify legs (roles ``task`` and ``background``) queue here as awaitables,
and the gate decides whose turn it is to go on and take the cross-process flock
slot in ``shared.verify_admission``. The gate does no I/O and never touches the
flock. Under ``order='arrival'`` the turn goes to the lowest ``(role class, plan
arrival, leg sequence)``; under ``'priority'`` it goes to the lowest ``(role
class, task_priority.order_key, plan arrival, leg sequence)``; under
``'unordered'`` it goes to a uniformly random waiter, as the flock's poll race
did before the gate existed. Facts about a wait
leave by return value (the grant) and through a pure ``snapshot()``. Design,
contract and invariants: plans/verify-admission-fifo-prd.md.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import random
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args

from shared.verify_admission import is_gated_role

from orchestrator.task_priority import (
    UNKNOWN_PRIORITY,
    TaskAge,
    TaskPriority,
    TaskPriorityLookup,
    order_key,
    read_task_priority,
    task_age,
)

AdmissionOrder = Literal['unordered', 'arrival', 'priority']

ROLE_CLASSES: Mapping[str, int] = MappingProxyType({'task': 0, 'background': 1})
_TASK_CLASS = ROLE_CLASSES['task']

_PROMOTED_BACKGROUND = TaskPriority(tier='high', age_anchor=datetime.min.replace(tzinfo=UTC))
"""How a promoted background leg ranks under ``'priority'``: the oldest possible high waiter."""


def role_class(role: str) -> int:
    """The ordering class of a gated *role*; raises ValueError for any other role."""
    if not is_gated_role(role):
        raise ValueError(
            f'only gated verify roles reach the admission gate: role={role!r} is not gated',
        )
    if role not in ROLE_CLASSES:
        raise ValueError(
            f'only gated verify roles reach the admission gate: role={role!r} has no role class',
        )
    return ROLE_CLASSES[role]


@dataclass(frozen=True)
class AdmissionPolicy:
    slots: int
    order: AdmissionOrder
    promote_after_secs: float
    priority_age_secs: float | None = None

    def __post_init__(self) -> None:
        if self.slots < 0:
            raise ValueError(f'AdmissionPolicy.slots must be >= 0: slots={self.slots!r}')
        if self.order not in get_args(AdmissionOrder):
            raise ValueError(
                f'AdmissionPolicy.order must be one of {get_args(AdmissionOrder)}: '
                f'order={self.order!r}',
            )
        if self.promote_after_secs < 0:
            raise ValueError(
                'AdmissionPolicy.promote_after_secs must be >= 0: '
                f'promote_after_secs={self.promote_after_secs!r}',
            )
        if self.priority_age_secs is not None and not self.priority_age_secs > 0:
            raise ValueError(
                'AdmissionPolicy.priority_age_secs must be > 0 when set: '
                f'priority_age_secs={self.priority_age_secs!r}',
            )


@dataclass(frozen=True)
class AdmissionPriorityWiring:
    """How a task plan's legs learn their priority, and where a grant's reading is reported."""

    lookup: TaskPriorityLookup
    note_pick: Callable[[TaskPriority], None]


@dataclass(eq=False)
class PlanLatch:
    """Whether any leg of one verify plan has been granted its turn. One-way."""

    granted: bool = False

    def mark_granted(self) -> None:
        self.granted = True


@dataclass(frozen=True)
class AdmissionRequest:
    role: str
    plan_id: str
    plan_arrival: float
    task_id: str | None
    module: str | None
    scope_kind: str | None
    plan_latch: PlanLatch | None = field(default=None, compare=False, repr=False)
    plan_arrived_at: datetime | None = None
    priority_wiring: AdmissionPriorityWiring | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        role_class(self.role)


@dataclass(frozen=True)
class AdmissionPlan:
    """One verify call's identity and arrival stamp, shared by every leg it admits."""

    plan_id: str
    role: str
    task_id: str | None
    arrival: float
    arrived_at: datetime
    latch: PlanLatch = field(default_factory=PlanLatch, compare=False, repr=False)
    priority_wiring: AdmissionPriorityWiring | None = field(default=None, compare=False, repr=False)
    arrival_priority: TaskPriority | None = field(default=None, compare=False)
    """The task's priority as read when the plan began; ``None`` with no wiring or no task."""

    def __post_init__(self) -> None:
        role_class(self.role)

    def has_been_granted(self) -> bool:
        return self.latch.granted

    @classmethod
    def begin(
        cls, *, role: str, task_id: str | None, priority_wiring: AdmissionPriorityWiring | None = None,
    ) -> AdmissionPlan:
        return cls(
            plan_id=uuid.uuid4().hex,
            role=role,
            task_id=task_id,
            arrival=time.monotonic(),
            arrived_at=datetime.now(UTC),
            priority_wiring=priority_wiring,
            arrival_priority=_read_plan_priority(priority_wiring, task_id),
        )

    def request(self, *, module: str | None, scope_kind: str | None) -> AdmissionRequest:
        return AdmissionRequest(
            role=self.role,
            plan_id=self.plan_id,
            plan_arrival=self.arrival,
            task_id=self.task_id,
            module=module,
            scope_kind=scope_kind,
            plan_latch=self.latch,
            plan_arrived_at=self.arrived_at,
            priority_wiring=self.priority_wiring,
        )


def _read_plan_priority(
    wiring: AdmissionPriorityWiring | None, task_id: str | None,
) -> TaskPriority | None:
    if wiring is None or task_id is None:
        return None
    return read_task_priority(wiring.lookup, task_id)


@dataclass(frozen=True)
class PriorityReading:
    """What a ``'priority'`` pick read for a task leg: its priority and how long it has waited."""

    priority: TaskPriority
    age: TaskAge


@dataclass(frozen=True)
class AdmissionGrant:
    request: AdmissionRequest
    order: AdmissionOrder
    arrived_at: datetime
    granted_at: datetime
    granted: float
    """Monotonic twin of ``granted_at``. A turn is held from here, which is
    what ``HolderView.held_secs`` measures."""
    waited_secs: float
    depth_at_arrival: int
    slot_held: bool = False
    """Whether the cross-process flock slot is held. The gate never acquires the
    flock, so a grant straight from ``admit`` carries False and
    ``verify.py::_admission_slot`` replaces it with the flock's answer."""
    reading: PriorityReading | None = None
    """What the pick read for this leg; set only for a task leg granted under ``'priority'``."""


def report_pick(grant: AdmissionGrant) -> None:
    """Tell the grant's plan wiring what its pick read. The gate's grant consumers call this; the gate never does."""
    wiring = grant.request.priority_wiring
    if grant.reading is None or wiring is None:
        return
    wiring.note_pick(grant.reading.priority)


@dataclass(frozen=True)
class WaiterView:
    request: AdmissionRequest
    seq: int
    age_secs: float


@dataclass(frozen=True)
class HolderView:
    request: AdmissionRequest
    seq: int
    held_secs: float


@dataclass(frozen=True)
class AdmissionSnapshot:
    waiters: tuple[WaiterView, ...]
    holders: tuple[HolderView, ...]

    @property
    def depth(self) -> int:
        return len(self.waiters)

    @property
    def oldest(self) -> WaiterView | None:
        return max(self.waiters, key=lambda w: w.age_secs, default=None)

    @property
    def oldest_wait_secs(self) -> float | None:
        oldest = self.oldest
        return None if oldest is None else oldest.age_secs


@dataclass(frozen=True)
class _Turn:
    order: AdmissionOrder
    granted: float
    granted_at: datetime
    reading: PriorityReading | None


@dataclass(frozen=True, eq=False)
class _Waiter:
    request: AdmissionRequest
    seq: int
    arrival: float
    arrived_at: datetime
    depth_at_arrival: int
    turn: asyncio.Future[_Turn]


class AdmissionGate:
    """Ordered turns for one flock slots directory. Loop-confined: every call
    must come from the one event loop that admitted its waiters."""

    def __init__(self) -> None:
        self._queued: dict[int, _Waiter] = {}
        self._holding: dict[int, _Waiter] = {}
        self._seq = itertools.count()

    @contextlib.asynccontextmanager
    async def admit(
        self, request: AdmissionRequest, policy: Callable[[], AdmissionPolicy],
    ) -> AsyncIterator[AdmissionGrant]:
        """Wait for this request's turn, then hold it for the body of the ``async with``.

        *policy* is read at every dispatch, so a reloaded slot count or order
        applies to the very next grant.
        """
        role_class(request.role)
        waiter = _Waiter(
            request=request,
            seq=next(self._seq),
            arrival=time.monotonic(),
            arrived_at=datetime.now(UTC),
            depth_at_arrival=len(self._queued),
            turn=asyncio.get_running_loop().create_future(),
        )
        self._queued[waiter.seq] = waiter
        try:
            self._dispatch(policy())
            turn = await waiter.turn
            yield AdmissionGrant(
                request=request,
                order=turn.order,
                arrived_at=waiter.arrived_at,
                granted_at=turn.granted_at,
                granted=turn.granted,
                waited_secs=turn.granted - waiter.arrival,
                depth_at_arrival=waiter.depth_at_arrival,
                reading=turn.reading,
            )
        finally:
            self._leave(waiter, policy)

    def snapshot(self) -> AdmissionSnapshot:
        now = time.monotonic()
        waiters = tuple(
            WaiterView(request=w.request, seq=w.seq, age_secs=now - w.arrival)
            for w in sorted(self._queued.values(), key=lambda w: w.seq)
        )
        holders = tuple(
            HolderView(request=w.request, seq=w.seq, held_secs=now - w.turn.result().granted)
            for w in sorted(self._holding.values(), key=lambda w: w.seq)
        )
        return AdmissionSnapshot(waiters=waiters, holders=holders)

    def redispatch(self, policy: AdmissionPolicy) -> None:
        """Readmission re-runs the dispatch because it is neither an arrival nor a departure."""
        self._dispatch(policy)

    def _leave(self, waiter: _Waiter, policy: Callable[[], AdmissionPolicy]) -> None:
        # The single queue exit (PRD invariant 1): a waiter still queued just
        # leaves; one already granted, even if cancelled before it resumed,
        # hands its turn on.
        if self._queued.pop(waiter.seq, None) is not None:
            return
        if self._holding.pop(waiter.seq, None) is not None:
            self._dispatch(policy())

    def _dispatch(self, policy: AdmissionPolicy) -> None:
        while self._queued and len(self._holding) < policy.slots:
            waiter, reading = self._pick(policy)
            del self._queued[waiter.seq]
            if waiter.turn.done():
                continue
            self._holding[waiter.seq] = waiter
            waiter.turn.set_result(_Turn(
                order=policy.order, granted=time.monotonic(), granted_at=datetime.now(UTC),
                reading=reading,
            ))

    def _pick(self, policy: AdmissionPolicy) -> tuple[_Waiter, PriorityReading | None]:
        if policy.order == 'priority':
            return _pick_by_priority(self._queued.values(), policy)
        return self._pick_ignoring_priority(policy), None

    def _pick_ignoring_priority(self, policy: AdmissionPolicy) -> _Waiter:
        if policy.order == 'unordered':
            return random.choice(list(self._queued.values()))
        now = time.monotonic()

        def arrival_key(waiter: _Waiter) -> tuple[int, float, int]:
            promoted = now - waiter.arrival >= policy.promote_after_secs
            effective_class = 0 if promoted else role_class(waiter.request.role)
            return (effective_class, waiter.request.plan_arrival, waiter.seq)

        return min(self._queued.values(), key=arrival_key)


@dataclass(frozen=True)
class _Ranked:
    key: tuple[int, tuple[int, int, float], float, int]
    reading: PriorityReading | None
    waiter: _Waiter


def _pick_by_priority(
    waiters: Iterable[_Waiter], policy: AdmissionPolicy,
) -> tuple[_Waiter, PriorityReading | None]:
    """The waiter with the lowest ``(role class, order_key, plan arrival, leg sequence)``,
    with what was read for it. Both promotion clocks count from the plan's arrival."""
    now = datetime.now(UTC)
    now_monotonic = time.monotonic()
    best = min(
        (_priority_rank(w, policy, now=now, now_monotonic=now_monotonic) for w in waiters),
        key=lambda ranked: ranked.key,
    )
    return best.waiter, best.reading


def _priority_rank(
    waiter: _Waiter, policy: AdmissionPolicy, *, now: datetime, now_monotonic: float,
) -> _Ranked:
    request = waiter.request
    waited_secs = now_monotonic - request.plan_arrival
    if role_class(request.role) == _TASK_CLASS:
        effective_class, key, reading = _task_leg_rank(request, policy, now=now, waited_secs=waited_secs)
    else:
        effective_class, key = _background_leg_rank(request, policy, now=now, waited_secs=waited_secs)
        reading = None
    return _Ranked(
        key=(effective_class, key, request.plan_arrival, waiter.seq), reading=reading, waiter=waiter,
    )


def _task_leg_rank(
    request: AdmissionRequest, policy: AdmissionPolicy, *, now: datetime, waited_secs: float,
) -> tuple[int, tuple[int, int, float], PriorityReading]:
    wiring = request.priority_wiring
    lookup = wiring.lookup if wiring is not None and request.task_id is not None else None
    priority = read_task_priority(lookup, request.task_id)
    key = order_key(
        priority, now=now, waited_secs=waited_secs,
        promote_after_secs=policy.priority_age_secs, fallback_anchor=request.plan_arrived_at,
    )
    age = task_age(priority, now=now, fallback_anchor=request.plan_arrived_at)
    return _TASK_CLASS, key, PriorityReading(priority=priority, age=age)


def _background_leg_rank(
    request: AdmissionRequest, policy: AdmissionPolicy, *, now: datetime, waited_secs: float,
) -> tuple[int, tuple[int, int, float]]:
    if waited_secs >= policy.promote_after_secs:
        return _TASK_CLASS, order_key(
            _PROMOTED_BACKGROUND, now=now, waited_secs=waited_secs,
            promote_after_secs=None, fallback_anchor=None,
        )
    return role_class(request.role), order_key(
        UNKNOWN_PRIORITY, now=now, waited_secs=waited_secs,
        promote_after_secs=None, fallback_anchor=request.plan_arrived_at,
    )


_GATES: dict[Path, AdmissionGate] = {}


def gate_for(slots_dir: Path | str) -> AdmissionGate:
    """The process-wide gate for *slots_dir*, keyed by its resolved path."""
    key = Path(slots_dir).resolve(strict=False)
    gate = _GATES.get(key)
    if gate is None:
        gate = _GATES[key] = AdmissionGate()
    return gate
