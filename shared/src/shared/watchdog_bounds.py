"""Kill-bound vocabulary for ``shared/src/shared/cli_invoke.py::run_cli_subprocess``'s liveness watchdog.

It is also the single home of the stderr wording a watchdog kill surfaces.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

__all__ = ['KillRegime', 'WatchdogKill', 'render_kill_stderr']


class KillRegime(enum.StrEnum):
    STARTUP_GRACE = 'startup_grace'
    WORKING_IDLE = 'working_idle'
    ABSOLUTE_CAP = 'absolute_cap'
    ROLE_CEILING = 'role_ceiling'


@dataclass(frozen=True)
class WatchdogKill:
    """Which bound a watchdog kill fired on, its value, and when it fired.

    ``bound_secs`` is None only for an unattributed ``ROLE_CEILING`` kill: a
    ceiling-shaped timeout raised when no role ceiling was configured.

    ``elapsed_secs`` is measured from the watchdog's start to the KILL
    DECISION, so it reads slightly below the result's ``duration_ms``, which
    also includes the SIGTERM/SIGKILL teardown grace.
    """

    regime: KillRegime
    bound_secs: float | None
    elapsed_secs: float

    def __post_init__(self) -> None:
        if self.bound_secs is None and self.regime is not KillRegime.ROLE_CEILING:
            raise ValueError(
                f'WatchdogKill regime {self.regime.value!r} requires a bound_secs; '
                f'only {KillRegime.ROLE_CEILING.value!r} may be unattributed (None)'
            )
        if self.bound_secs is not None and self.bound_secs < 0:
            raise ValueError(
                f'WatchdogKill regime {self.regime.value!r} has negative bound_secs '
                f'({self.bound_secs}); a kill bound is a non-negative number of seconds'
            )
        if self.elapsed_secs < 0:
            raise ValueError(
                f'WatchdogKill regime {self.regime.value!r} has negative elapsed_secs '
                f'({self.elapsed_secs}); elapsed time is a non-negative number of seconds'
            )


def render_kill_stderr(kill: WatchdogKill, *, sigkilled: bool, cli_stderr: str = '') -> str:
    """The operator-facing stderr line for a watchdog kill, naming the bound that fired.

    The prefixes ``'Process terminated after'`` (SIGTERM was enough) and
    ``'Process killed after'`` (SIGKILL was needed) and the ``'timeout'`` token
    are a cross-module contract: ``orchestrator/src/orchestrator/steward.py::_is_timeout_kill``
    matches them as its duck-typed fallback.
    """
    figure = 'unset' if kill.bound_secs is None else f'{kill.bound_secs}s'
    attribution = f'{kill.elapsed_secs:.1f}s: {kill.regime.value} timeout (bound={figure})'
    if sigkilled:
        return f'Process killed after {attribution} (SIGTERM+SIGKILL)'
    return f'Process terminated after {attribution} (SIGTERM); {cli_stderr}'
