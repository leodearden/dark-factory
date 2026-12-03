"""The work class a task's agent calls declare to the usage gate's allowance reserve,
and the tier names a reserve may admit.

plans/allowance-reserve-by-account-prd.md §6.1 and D7, with the 2026-11-17
amendment for the pin rule; §6.2 invariant 3 for the tier names.
"""
from __future__ import annotations

from collections.abc import Callable

from shared.account_reserve import ReserveConfig, WorkClass, WorkKind

from orchestrator.config import coerce_tier
from orchestrator.task_priority import (
    GATE_RANK,
    PINNED,
    TaskPriority,
    TaskPriorityLookup,
    read_task_priority,
)

__all__ = ['admit_tiers_problem', 'task_work_class']


def task_work_class(
    *, project_id: str | None, task_id: str, role: str,
    lookup: TaskPriorityLookup | None, own_priority: object,
) -> Callable[[], WorkClass]:
    """*task_id*'s class, read again at every call: its effective tier from *lookup*.

    An operator or inherited pin is :data:`PINNED`, an automatic pin keeps
    the base tier, and with no tier known the task's own priority counts.
    """
    def current() -> WorkClass:
        tier = _reserve_tier(read_task_priority(lookup, task_id))
        return WorkClass(
            kind=WorkKind.TASK, project_id=project_id,
            tier=coerce_tier(own_priority) if tier is None else tier,
            task_id=task_id, role=role,
        )

    return current


def _reserve_tier(priority: TaskPriority) -> str | None:
    if priority.tier == PINNED and priority.automatic_pin:
        return priority.base_tier
    return priority.tier


def admit_tiers_problem(config: ReserveConfig) -> str | None:
    """Why *config* admits a tier no task can have, or None when every name is known.

    The known names are :data:`GATE_RANK`: every priority tier, plus pinned.
    Equal blocks give equal reasons.
    """
    unknown = {
        list_name: sorted(set(tiers) - set(GATE_RANK))
        for list_name, tiers in config.admit_tiers.model_dump().items()
    }
    named = [f'{name}: {", ".join(tiers)}' for name, tiers in sorted(unknown.items()) if tiers]
    if not named:
        return None
    return (
        f'reserve.admit_tiers names unknown tiers ({"; ".join(named)}); '
        f'known tiers: {", ".join(GATE_RANK)}'
    )
