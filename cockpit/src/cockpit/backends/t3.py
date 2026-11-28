"""cockpit.backends.t3 — T3Backend, focus of a session hosted in a T3 Code thread.

Focus opens the thread's OS deep link, ``t3code://threads/<env>/<thread>``,
which the T3 desktop app routes to that thread. A T3 thread has no window
or pane of its own, so the arrange ops are no-ops. Every op is fail-soft:
a view is never a dependency.
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from cockpit.backends.base import CommandResult, CommandRunner, DisplayTarget, FocusResult, Zone

logger = logging.getLogger(__name__)

_HANDOFF_SECONDS = 2.0


def thread_link(environment_id: str, thread_id: str) -> str:
    """The OS deep link to one thread; '/' is escaped so the path keeps two segments."""
    return f't3code://threads/{quote(environment_id, safe="")}/{quote(thread_id, safe=":")}'


def read_local_environment_id(env: Mapping[str, str] | None = None) -> str | None:
    """This host's T3 environment id, from ``<T3CODE_HOME or ~/.t3>/userdata/environment-id``.

    Mirrors ``orchestrator/src/orchestrator/spawn_t3_lane.py::t3_userdata_dir``
    across the package boundary (cockpit never imports orchestrator).
    """
    home = (os.environ if env is None else env).get('T3CODE_HOME') or str(Path.home() / '.t3')
    try:
        environment_id = (Path(home) / 'userdata' / 'environment-id').read_text().strip()
    except OSError:
        return None
    return environment_id or None


def run_detached(argv: Sequence[str], *, handoff_secs: float = _HANDOFF_SECONDS) -> CommandResult:
    """Start *argv* in its own session and wait briefly for an early failure.

    An opener can become the long-lived app it opens, so a process still
    running after *handoff_secs* counts as handed off and is never killed.
    """
    try:
        process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        return CommandResult(returncode=127, stderr=str(exc))
    try:
        return CommandResult(returncode=process.wait(timeout=handoff_secs))
    except subprocess.TimeoutExpired:
        return CommandResult(returncode=0)


class T3Backend:
    """Focus sessions hosted in T3 Code threads through the desktop app's deep link."""

    def __init__(
        self,
        run: CommandRunner = run_detached,
        local_environment_id: Callable[[], str | None] = read_local_environment_id,
    ) -> None:
        self._run = run
        self._local_environment_id = local_environment_id

    def focus(self, target: DisplayTarget) -> FocusResult:
        """Open target's thread; an unset environment means this host's own."""
        if not target.t3_thread_id:
            logger.warning('T3Backend.focus: target names no T3 thread: %r', target)
            return FocusResult(ok=False, note='no T3 thread id')
        environment_id = target.t3_environment_id or self._local_environment_id()
        if not environment_id:
            logger.warning(
                'T3Backend.focus: no T3 environment id for thread %r (none recorded, none on this host)',
                target.t3_thread_id,
            )
            return FocusResult(ok=False, note='no T3 environment id')
        link = thread_link(environment_id, target.t3_thread_id)
        result = self._run(['xdg-open', link])
        if result.returncode != 0:
            logger.warning(
                'T3Backend.focus: xdg-open %s failed (rc=%s): %s', link, result.returncode, result.stderr
            )
            return FocusResult(ok=False, note=f'xdg-open failed (rc={result.returncode})')
        return FocusResult(ok=True)

    def set_urgency(self, target: DisplayTarget, on: bool) -> None:
        logger.debug('T3Backend.set_urgency: a T3 thread has no window to flag: %r', target)

    def reorder(self, targets: Sequence[DisplayTarget]) -> None:
        logger.debug('T3Backend.reorder: T3 threads have no windows to reorder (%d targets)', len(targets))

    def tile(self, targets: Sequence[DisplayTarget], zone: Zone) -> None:
        logger.debug('T3Backend.tile: T3 threads have no windows to tile (%d targets)', len(targets))

    def is_alive(self, target: DisplayTarget) -> bool:
        """Whether target names a thread; the registry's thread sweep owns real liveness."""
        return bool(target.t3_thread_id)
