"""Fleet Cockpit focus/arrange backends (PRD §6.2 / C4).

Single import surface for C5b (focus wiring) and C-smoke (live proof).
"""

from __future__ import annotations

from cockpit.backends.base import (
    CommandResult,
    CommandRunner,
    DisplayTarget,
    FocusArrangeBackend,
    FocusResult,
    Zone,
    run_command,
)
from cockpit.backends.fakes import FakeBackend
from cockpit.backends.routing import (
    ROUTED_KINDS,
    BackendRouter,
    UnsupportedKindBackend,
    is_routed_kind,
)
from cockpit.backends.t3 import T3Backend
from cockpit.backends.tmux import TmuxBackend
from cockpit.backends.wm import WmBackend

__all__ = [
    'ROUTED_KINDS',
    'BackendRouter',
    'CommandResult',
    'CommandRunner',
    'DisplayTarget',
    'FakeBackend',
    'FocusArrangeBackend',
    'FocusResult',
    'T3Backend',
    'TmuxBackend',
    'UnsupportedKindBackend',
    'WmBackend',
    'Zone',
    'is_routed_kind',
    'run_command',
]
