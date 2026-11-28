"""cockpit.backends.routing — which focus/arrange backend serves a display kind.

_BACKEND_FACTORIES is the one routing table, and ROUTED_KINDS its keys. The
app's BackendRouter and the session table's focus cue (is_routed_kind) both
read it, so the cue and what Enter does cannot disagree. A kind with no backend is routed to
UnsupportedKindBackend, whose focus reports an explicit failure rather than
falling through to some other backend.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from types import MappingProxyType

from cockpit.backends.base import DisplayTarget, FocusArrangeBackend, FocusResult, Zone
from cockpit.backends.t3 import T3Backend
from cockpit.backends.tmux import TmuxBackend
from cockpit.backends.wm import WmBackend

logger = logging.getLogger(__name__)

_BACKEND_FACTORIES: MappingProxyType[str, Callable[[], FocusArrangeBackend]] = MappingProxyType(
    {'wm': WmBackend, 'tmux': TmuxBackend, 't3': T3Backend}
)

ROUTED_KINDS: frozenset[str] = frozenset(_BACKEND_FACTORIES)


def is_routed_kind(kind: str) -> bool:
    return kind in ROUTED_KINDS


class UnsupportedKindBackend:
    """The backend for a display kind no backend serves: focus fails, naming the kind."""

    def focus(self, target: DisplayTarget) -> FocusResult:
        logger.warning('No focus backend for display kind %r: %r', target.kind, target)
        return FocusResult(ok=False, note=f'no focus backend for display kind {target.kind!r}')

    def set_urgency(self, target: DisplayTarget, on: bool) -> None:
        logger.debug('UnsupportedKindBackend.set_urgency: no backend for kind %r', target.kind)

    def reorder(self, targets: Sequence[DisplayTarget]) -> None:
        logger.debug('UnsupportedKindBackend.reorder: %d unrouted targets', len(targets))

    def tile(self, targets: Sequence[DisplayTarget], zone: Zone) -> None:
        logger.debug('UnsupportedKindBackend.tile: %d unrouted targets', len(targets))

    def is_alive(self, target: DisplayTarget) -> bool:
        return False


class BackendRouter:
    """One backend instance per routed kind, plus the shared unsupported-kind backend."""

    def __init__(self) -> None:
        self._backends = {kind: factory() for kind, factory in _BACKEND_FACTORIES.items()}
        self._unsupported = UnsupportedKindBackend()

    def backend_for(self, kind: str) -> FocusArrangeBackend:
        return self._backends.get(kind, self._unsupported)
