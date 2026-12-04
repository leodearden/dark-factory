"""Why a start is built on another task's attempt (plans/start-on-queued-work-prd.md section 5.3).

The one home of the edge kinds' wire values: the orchestrator's lock table
records edges of these kinds, and its ``lock_acquired`` event and scheduler
state snapshot carry them to every reader.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ['EdgeKind']


class EdgeKind(StrEnum):
    """A start shares a lock key with the attempt it is built on, or depends on its task."""

    LOCK = 'lock'
    DEPENDENCY = 'dependency'
