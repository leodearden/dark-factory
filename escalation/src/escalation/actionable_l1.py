"""The one rule for which pending L1 escalations still need a watcher rotation.

A pending L1 is actionable unless a pending L2 lists it among its ``members``
or its triage ack is current (``escalation/src/escalation/triage_ack.py``).

Two readers apply this rule, so a rotation is launched for exactly the records
that wake one: orchestrator/src/orchestrator/harness.py::Harness._watcher_has_actionable_l1
(the launch check) and escalation/src/escalation/watcher.py (the ``--level 1``
wait).  A member of a resolved or dismissed L2 stays actionable: that L2's
cascade missed it, and the rotation's drain closes it.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from escalation.models import Escalation
from escalation.triage_ack import triage_ack_is_current

__all__ = ['actionable_l1s']


def actionable_l1s(records: Iterable[Escalation], *, now: datetime) -> tuple[Escalation, ...]:
    if now.tzinfo is None:
        raise ValueError(f'actionable_l1s needs a tz-aware now; got naive {now!r}')
    snapshot = tuple(records)
    covered = _members_of_pending_l2s(snapshot)
    return tuple(
        esc for esc in snapshot
        if esc.status == 'pending'
        and esc.level == 1
        and esc.id not in covered
        and not triage_ack_is_current(esc, now=now)
    )


def _members_of_pending_l2s(records: Iterable[Escalation]) -> frozenset[str]:
    return frozenset(
        member
        for esc in records
        if esc.status == 'pending' and esc.level == 2
        for member in esc.members or []
    )
