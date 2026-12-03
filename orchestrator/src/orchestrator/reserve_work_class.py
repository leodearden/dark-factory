"""The work class a task's agent calls declare to the usage gate's allowance reserve,
and the tier names a reserve may admit, with the escalation for a reserve naming others.

plans/allowance-reserve-by-account-prd.md §6.1 and D7, with the 2026-11-17
amendment for the pin rule; §6.2 invariant 3 for the tier names.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable

from escalation.categories import EscalationCategory
from escalation.models import Escalation
from shared.account_reserve import ReserveConfig, WorkClass, WorkKind

from orchestrator.config import coerce_tier
from orchestrator.task_priority import (
    GATE_RANK,
    PINNED,
    TaskPriority,
    TaskPriorityLookup,
    read_task_priority,
)

__all__ = [
    'RESERVE_TIER_GUARD_ROLE',
    'RESERVE_TIER_NAMES_SENTINEL',
    'admit_tiers_problem',
    'reserve_tier_names_escalation',
    'reserve_tier_names_root_cause',
    'task_work_class',
]

# The tier-name escalation's sentinel task id (its id namespace and self-heal
# handle) and filing role.
RESERVE_TIER_NAMES_SENTINEL = 'reserve-admit-tiers-startup'
RESERVE_TIER_GUARD_ROLE = 'orchestrator-reserve-tier-guard'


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


def reserve_tier_names_root_cause(project_id: str, problem: str) -> str:
    """The escalation's key: *problem* is decided by the block's content alone, so restarts share it."""
    digest = hashlib.sha256(problem.encode()).hexdigest()[:16]
    return f'reserve_admit_tiers:{project_id}:{digest}'


def reserve_tier_names_escalation(
    *, escalation_id: str, project_id: str, problem: str, filing_claimant_run_id: str | None,
) -> Escalation:
    """The born-at-L2 escalation for a reserve made inert by *problem* (:func:`admit_tiers_problem`)."""
    return Escalation(
        id=escalation_id,
        task_id=RESERVE_TIER_NAMES_SENTINEL,
        agent_role=RESERVE_TIER_GUARD_ROLE,
        severity='blocking',
        level=2,
        category=EscalationCategory.INFRA_ISSUE,
        root_cause=reserve_tier_names_root_cause(project_id, problem),
        summary=(
            f'{project_id}: the allowance reserve is inert — reserve.admit_tiers '
            'names a tier the orchestrator does not know'
        )[:200],
        detail=(
            f"The accounts file's reserve: block is inert for this "
            f'orchestrator process ({project_id}): {problem}.\n\n'
            'While it is inert the reserve account serves every caller, '
            'so its protected window protects nothing. Fix '
            "reserve.admit_tiers in the accounts file and restart; a "
            'clean block auto-resolves this escalation.'
        ),
        suggested_action='fix_reserve_admit_tiers',
        filing_claimant_run_id=filing_claimant_run_id,
    )
