"""The work class a task's agent calls declare to the usage gate's allowance reserve.

plans/allowance-reserve-by-account-prd.md §6.1 and D7, with the 2026-11-17
amendment for the pin rule.
"""
from __future__ import annotations

from collections.abc import Callable

from shared.account_reserve import WorkClass, WorkKind

from orchestrator.config import coerce_tier
from orchestrator.task_priority import PINNED, TaskPriority, TaskPriorityLookup, read_task_priority

__all__ = ['task_work_class']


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
