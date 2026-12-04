"""Unit tests for ``shared.watchdog_bounds``: the kill vocabulary and its stderr wording."""

from __future__ import annotations

import dataclasses
import re

import pytest

from shared.watchdog_bounds import (
    KillRegime,
    WatchdogKill,
    render_kill_stderr,
    require_non_negative_bound,
)


def test_kill_regime_members_match_task_3326_vocabulary():
    assert {member.name: member.value for member in KillRegime} == {
        'STARTUP_GRACE': 'startup_grace',
        'WORKING_IDLE': 'working_idle',
        'ABSOLUTE_CAP': 'absolute_cap',
        'ROLE_CEILING': 'role_ceiling',
    }


_STARTUP_KILL = WatchdogKill(KillRegime.STARTUP_GRACE, bound_secs=120.0, elapsed_secs=120.627)


def test_sigterm_line_names_elapsed_regime_bound_and_keeps_cli_stderr():
    assert render_kill_stderr(_STARTUP_KILL, sigkilled=False, cli_stderr='tail') == (
        'Process terminated after 120.6s: startup_grace timeout (bound=120.0s) (SIGTERM); tail'
    )


def test_sigkill_line_names_elapsed_regime_bound_and_keeps_cli_stderr():
    assert render_kill_stderr(_STARTUP_KILL, sigkilled=True, cli_stderr='tail') == (
        'Process killed after 120.6s: startup_grace timeout (bound=120.0s) (SIGTERM+SIGKILL); tail'
    )


@pytest.mark.parametrize('sigkilled', [False, True])
def test_an_empty_cli_stderr_appends_nothing_whichever_signal_ended_the_run(sigkilled):
    line = render_kill_stderr(_STARTUP_KILL, sigkilled=sigkilled)

    assert line.endswith('(SIGTERM+SIGKILL)' if sigkilled else '(SIGTERM)')


def test_working_idle_line_names_the_idle_time_its_bound_governs_beside_total_elapsed():
    kill = WatchdogKill(
        KillRegime.WORKING_IDLE, bound_secs=1800.0, elapsed_secs=3605.21, idle_secs=1800.43
    )

    assert render_kill_stderr(kill, sigkilled=True) == (
        'Process killed after 3605.2s: working_idle timeout (bound=1800.0s, idle=1800.4s) '
        '(SIGTERM+SIGKILL)'
    )


def test_a_working_idle_kill_requires_its_idle_time():
    with pytest.raises(ValueError, match=r"'working_idle'.*idle_secs"):
        WatchdogKill(KillRegime.WORKING_IDLE, bound_secs=1800.0, elapsed_secs=3605.0)


@pytest.mark.parametrize('regime', [r for r in KillRegime if r is not KillRegime.WORKING_IDLE])
def test_only_a_working_idle_kill_carries_an_idle_time(regime):
    with pytest.raises(ValueError, match=re.escape(repr(regime.value))):
        WatchdogKill(regime, bound_secs=60.0, elapsed_secs=60.0, idle_secs=60.0)


def test_negative_idle_is_rejected_naming_the_value():
    with pytest.raises(ValueError, match=r"'working_idle'.*-1\.5"):
        WatchdogKill(KillRegime.WORKING_IDLE, bound_secs=60.0, elapsed_secs=60.0, idle_secs=-1.5)


def _kill_at_1800s_bound(regime: KillRegime) -> WatchdogKill:
    idle_secs = 1800.4 if regime is KillRegime.WORKING_IDLE else None
    return WatchdogKill(regime, bound_secs=1800.0, elapsed_secs=1803.271, idle_secs=idle_secs)


@pytest.mark.parametrize('sigkilled', [False, True])
@pytest.mark.parametrize('regime', list(KillRegime))
def test_every_rendered_kill_keeps_the_steward_timeout_markers(regime, sigkilled):
    """The cross-module contract matched by ``orchestrator/src/orchestrator/steward.py::_is_timeout_kill``.

    Its duck-typed fallback recognises a timeout kill by the prefix
    ``'Process terminated after'`` or ``'Process killed after'`` plus the
    token ``'timeout'``; every regime and both signal outcomes must keep them.
    """
    kill = _kill_at_1800s_bound(regime)

    line = render_kill_stderr(kill, sigkilled=sigkilled)

    assert line.startswith(('Process terminated after', 'Process killed after'))
    assert 'timeout' in line
    assert kill.regime.value in line
    assert f'bound={kill.bound_secs}s' in line
    assert f'{kill.elapsed_secs:.1f}' in line


def test_unattributed_role_ceiling_renders_bound_unset():
    kill = WatchdogKill(KillRegime.ROLE_CEILING, bound_secs=None, elapsed_secs=1.0)

    assert 'bound=unset' in render_kill_stderr(kill, sigkilled=True)


@pytest.mark.parametrize('regime', [r for r in KillRegime if r is not KillRegime.ROLE_CEILING])
def test_only_role_ceiling_may_be_unattributed(regime):
    with pytest.raises(ValueError, match=re.escape(repr(regime.value))):
        WatchdogKill(regime, bound_secs=None, elapsed_secs=5.0)


def test_negative_bound_is_rejected_naming_the_value():
    with pytest.raises(ValueError, match=r"'working_idle'.*-3\.0"):
        WatchdogKill(KillRegime.WORKING_IDLE, bound_secs=-3.0, elapsed_secs=5.0)


def test_negative_elapsed_is_rejected_naming_the_value():
    with pytest.raises(ValueError, match=r"'absolute_cap'.*-0\.5"):
        WatchdogKill(KillRegime.ABSOLUTE_CAP, bound_secs=60.0, elapsed_secs=-0.5)


@pytest.mark.parametrize('field', dataclasses.fields(WatchdogKill), ids=lambda f: f.name)
def test_watchdog_kill_is_frozen(field):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(_STARTUP_KILL, field.name, None)


@pytest.mark.parametrize('value', [None, 0.0, 450.0])
def test_an_unset_zero_or_positive_bound_is_accepted(value):
    require_non_negative_bound('timeouts.startup_grace_secs', value)


def test_a_negative_bound_is_rejected_naming_its_label_and_value():
    with pytest.raises(ValueError, match=r'timeouts\.startup_grace_secs.*-450\.0'):
        require_non_negative_bound('timeouts.startup_grace_secs', -450.0)
