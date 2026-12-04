"""``TimeoutsConfig``'s liveness-watchdog bounds are rejected at load when negative.

``shared/src/shared/cli_invoke.py::TranscriptWatch`` refuses a negative bound
at spawn time; the config refuses it at load and hot reload, so a bad edit
never reaches a spawn.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.config import TimeoutsConfig

_WATCHDOG_BOUNDS = ['startup_grace_secs', 'working_idle_secs']


@pytest.mark.parametrize('field', _WATCHDOG_BOUNDS)
def test_a_negative_watchdog_bound_is_rejected(field):
    with pytest.raises(ValidationError, match=field):
        TimeoutsConfig(**{field: -450.0})


@pytest.mark.parametrize('field', _WATCHDOG_BOUNDS)
def test_a_zero_watchdog_bound_is_accepted(field):
    assert getattr(TimeoutsConfig(**{field: 0.0}), field) == 0.0
