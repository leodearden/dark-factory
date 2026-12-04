"""Kill-bound vocabulary for ``shared/src/shared/cli_invoke.py::run_cli_subprocess``'s liveness watchdog.

It is also the single home of the stderr wording a watchdog kill surfaces.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

__all__ = ['KillRegime', 'WatchdogKill', 'render_kill_stderr', 'require_non_negative_bound']


def require_non_negative_bound(label: str, value: float | None) -> None:
    """Raise ValueError unless *value* is unset (None) or a non-negative number of seconds."""
    if value is not None and value < 0:
        raise ValueError(
            f'{label} is {value}; a watchdog bound is a non-negative number of seconds'
        )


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

    ``idle_secs`` is the figure a ``WORKING_IDLE`` bound governs: the time
    since the transcript last gained a turn. Every ``WORKING_IDLE`` kill
    carries it and no other kill does, since the other bounds govern
    ``elapsed_secs`` itself.
    """

    regime: KillRegime
    bound_secs: float | None
    elapsed_secs: float
    idle_secs: float | None = None

    def __post_init__(self) -> None:
        regime = repr(self.regime.value)
        if self.bound_secs is None and self.regime is not KillRegime.ROLE_CEILING:
            raise ValueError(
                f'WatchdogKill regime {regime} requires a bound_secs; '
                f'only {KillRegime.ROLE_CEILING.value!r} may be unattributed (None)'
            )
        require_non_negative_bound(f'WatchdogKill regime {regime} bound_secs', self.bound_secs)
        if self.elapsed_secs < 0:
            raise ValueError(
                f'WatchdogKill regime {regime} has negative elapsed_secs '
                f'({self.elapsed_secs}); elapsed time is a non-negative number of seconds'
            )
        if (self.idle_secs is None) is (self.regime is KillRegime.WORKING_IDLE):
            raise ValueError(
                f'WatchdogKill regime {regime} has idle_secs={self.idle_secs}; '
                f'exactly the {KillRegime.WORKING_IDLE.value!r} regime carries idle_secs'
            )
        if self.idle_secs is not None and self.idle_secs < 0:
            raise ValueError(
                f'WatchdogKill regime {regime} has negative idle_secs '
                f'({self.idle_secs}); idle time is a non-negative number of seconds'
            )


def render_kill_stderr(kill: WatchdogKill, *, sigkilled: bool, cli_stderr: str = '') -> str:
    """The operator-facing stderr line for a watchdog kill, naming the bound that fired.

    *cli_stderr*, the CLI's own stderr tail, follows the line after ``'; '``
    whenever it is non-empty, whichever signal ended the run.

    The prefixes ``'Process terminated after'`` (SIGTERM was enough) and
    ``'Process killed after'`` (SIGKILL was needed) and the ``'timeout'`` token
    are a cross-module contract: ``orchestrator/src/orchestrator/steward.py::_is_timeout_kill``
    matches them as its duck-typed fallback.
    """
    figures = ['bound=unset' if kill.bound_secs is None else f'bound={kill.bound_secs}s']
    if kill.idle_secs is not None:
        figures.append(f'idle={kill.idle_secs:.1f}s')
    attribution = f'{kill.elapsed_secs:.1f}s: {kill.regime.value} timeout ({", ".join(figures)})'
    if sigkilled:
        line = f'Process killed after {attribution} (SIGTERM+SIGKILL)'
    else:
        line = f'Process terminated after {attribution} (SIGTERM)'
    return f'{line}; {cli_stderr}' if cli_stderr else line
