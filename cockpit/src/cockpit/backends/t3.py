"""cockpit.backends.t3 — T3Backend, focus of a session hosted in a T3 Code thread.

Focus opens the thread's OS deep link, ``t3code://threads/<env>/<thread>``,
which the T3 desktop app routes to that thread. A T3 thread has no window
or pane of its own, so the arrange ops are no-ops. Every op is fail-soft:
a view is never a dependency.
"""

from __future__ import annotations

import functools
import logging
import os
import shlex
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from cockpit.backends.base import CommandResult, CommandRunner, DisplayTarget, FocusResult, Zone

logger = logging.getLogger(__name__)

ExitListener = Callable[[int], None]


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


def run_detached(argv: Sequence[str], *, on_exit: ExitListener | None = None) -> CommandResult:
    """Start *argv* in its own session without waiting for it; only a failure to start is reported, as 127.

    An opener can become the long-lived app it opens, and the caller is the
    cockpit's UI thread, so nothing here waits and nothing kills it. A reaper
    thread waits instead and hands the exit code to *on_exit*, by default a
    WARNING for a non-zero code.
    """
    command = list(argv)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        return CommandResult(returncode=127, stderr=str(exc))
    listener = on_exit if on_exit is not None else functools.partial(_warn_on_failed_exit, command)
    threading.Thread(
        target=_reap, args=(process, listener), name=f'cockpit-reap-{process.pid}', daemon=True
    ).start()
    return CommandResult(returncode=0)


def _reap(process: subprocess.Popen[bytes], on_exit: ExitListener) -> None:
    on_exit(process.wait())


def _warn_on_failed_exit(argv: Sequence[str], returncode: int) -> None:
    if returncode != 0:
        logger.warning('%s exited %d after the hand-off', shlex.join(argv), returncode)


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
