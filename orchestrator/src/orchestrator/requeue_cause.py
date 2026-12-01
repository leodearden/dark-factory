"""Which producer requeued a task: the structured cause of a REQUEUED exit.

The value travels TerminalReport -> TaskReport -> Scheduler.record_requeue ->
RequeueRecord, and the requeue that trips the cap lands on the
retry_cap_exhausted escalation's ``retry_cap_trip`` facts. Consumers read the
cause from there instead of parsing the free-text requeue reason (INV-2).

``RequeueCause`` is a ``StrEnum``, so every member IS its string value and
serialises as plain JSON.
"""

from __future__ import annotations

from enum import StrEnum


class RequeueCause(StrEnum):
    """The producer that requeued the task."""

    WARM_LANE_POOL_EXHAUSTED = 'warm_lane_pool_exhausted'
    """Every warm lane was assigned when the task asked for one."""

    WARM_LANE_DISK_PRESSURE = 'warm_lane_disk_pressure'
    """The lane seed refused for disk pressure (also a bare WarmLaneRequeue)."""

    WARM_LANE_POOL_HARD_DOWN = 'warm_lane_pool_hard_down'
    """The warm-lane pool was unusable as a whole."""

    WARM_LANE_LOCK_CONTENTION = 'warm_lane_lock_contention'
    """Another live consumer held the lane lock, so the seed refused."""

    WARM_LANE_SOFT_PRESSURE = 'warm_lane_soft_pressure'
    """The soft disk floor deferred a fresh allocation."""

    WARM_LANE_LOCK_TIMEOUT = 'warm_lane_lock_timeout'
    """The seed lost the bounded lane-lock wait."""

    WARM_LANE_STEAL_FAILED = 'warm_lane_steal_failed'
    """The reclaim-on-exhaustion steal path found no usable lane."""

    WARM_LANE_RESEED_CONTAMINATED = 'warm_lane_reseed_contaminated'
    """A reseeded lane still carried a prior occupant's commits."""

    RESTACK_CONFLICT = 'restack_conflict'
    """Re-stacking onto the predecessor's new tip hit a conflict."""

    MODULE_LOCK_CONFLICT = 'module_lock_conflict'
    """Another task held a module lock the plan needs."""

    PROVIDER_SERVER_ERROR = 'provider_server_error'
    """An agent invocation failed with a provider server-side error."""

    REVIEWER_TRANSIENT = 'reviewer_transient'
    """A reviewer failed transiently, so the review round was requeued."""

    UNCLASSIFIED = 'unclassified'
    """A REQUEUED exit whose producer stamps no cause."""
