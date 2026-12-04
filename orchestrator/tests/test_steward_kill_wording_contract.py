"""``orchestrator/src/orchestrator/steward.py::_is_timeout_kill`` recognises every watchdog kill line.

``shared/src/shared/watchdog_bounds.py::render_kill_stderr`` produces the line
and ``_is_timeout_kill``'s duck-typed stderr fallback consumes it. This test
feeds one into the other, so a marker change on either side fails here.
"""

from __future__ import annotations

import pytest
from _steward_helpers import _make_result
from shared.watchdog_bounds import KillRegime, WatchdogKill, render_kill_stderr

from orchestrator.steward import _is_timeout_kill

_KILLS = [
    WatchdogKill(KillRegime.STARTUP_GRACE, bound_secs=450.0, elapsed_secs=450.3),
    WatchdogKill(KillRegime.WORKING_IDLE, bound_secs=1800.0, elapsed_secs=3605.2, idle_secs=1800.4),
    WatchdogKill(KillRegime.ABSOLUTE_CAP, bound_secs=7200.0, elapsed_secs=7200.1),
    WatchdogKill(KillRegime.ROLE_CEILING, bound_secs=1200.0, elapsed_secs=1200.2),
    WatchdogKill(KillRegime.ROLE_CEILING, bound_secs=None, elapsed_secs=0.1),
]


def test_every_regime_has_a_kill_under_test():
    assert {kill.regime for kill in _KILLS} == set(KillRegime)


@pytest.mark.parametrize('cli_stderr', ['', 'stream closed'])
@pytest.mark.parametrize('sigkilled', [False, True])
@pytest.mark.parametrize(
    'kill', _KILLS, ids=lambda kill: f'{kill.regime.value}-bound={kill.bound_secs}'
)
def test_a_rendered_kill_is_a_timeout_kill_by_stderr_alone(kill, sigkilled, cli_stderr):
    stderr = render_kill_stderr(kill, sigkilled=sigkilled, cli_stderr=cli_stderr)

    assert _is_timeout_kill(_make_result(success=False, timed_out=False, stderr=stderr)) is True
