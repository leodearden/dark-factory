"""orchestrator/tests binds ``shared.pytest_secret_env``: a test here sees no secret-named variable.

The behaviour itself is pinned in shared/tests/test_pytest_secret_env.py; this
file proves only that this root's conftest binding is live, and that the
df_pytest_isolation guard markers this conftest arms survive the scrub here.
"""

from __future__ import annotations

import os

import pytest
from df_pytest_isolation import LEAK_TOKEN_ENV, PYTEST_SESSION_TOKEN_ENV

PLANTED_SECRET = 'ORCH_SUITE_SCRUB_PROBE_API_KEY'
ISOLATION_GUARD_MARKERS = (PYTEST_SESSION_TOKEN_ENV, LEAK_TOKEN_ENV)


@pytest.fixture(scope='module')
def planted_secret():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(PLANTED_SECRET, 'planted')
        yield


def test_a_secret_named_variable_set_before_an_orchestrator_test_is_absent_inside_it(planted_secret):
    assert PLANTED_SECRET not in os.environ


@pytest.mark.parametrize('marker', ISOLATION_GUARD_MARKERS)
def test_an_isolation_guard_marker_is_present_inside_an_orchestrator_test(marker):
    assert os.environ.get(marker), (
        f'{marker} is missing inside an orchestrator test although its '
        'df_pytest_isolation guard stamps it before any test runs; '
        'scrub_secret_env is the likely remover'
    )
