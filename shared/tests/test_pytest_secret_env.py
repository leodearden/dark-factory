"""Every test under a root that binds ``shared.pytest_secret_env`` runs with no secret-named variable.

The variables are planted by a module-scoped fixture, so they are in the
environment before any function-scoped fixture, the scrub included, runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from df_pytest_isolation import LEAK_TOKEN_ENV, PYTEST_SESSION_TOKEN_ENV

from shared.secret_env import is_secret_env_name

PLANTED_SECRET = 'SECRET_SCRUB_PROBE_API_KEY'
PLANTED_POOL_TOKEN = 'CLAUDE_OAUTH_TOKEN_SCRUBPROBE'
PLANTED_NON_SECRET = 'SECRET_SCRUB_PROBE_URL'
ISOLATION_GUARD_MARKERS = (PYTEST_SESSION_TOKEN_ENV, LEAK_TOKEN_ENV)


@pytest.fixture(scope='module')
def planted_env():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(PLANTED_SECRET, 'planted')
        mp.setenv(PLANTED_POOL_TOKEN, 'planted')
        mp.setenv(PLANTED_NON_SECRET, 'kept')
        yield
        assert os.environ.get(PLANTED_SECRET) == 'planted'
        assert os.environ.get(PLANTED_POOL_TOKEN) == 'planted'


def test_a_secret_named_variable_set_before_the_test_is_absent_inside_it(planted_env):
    assert PLANTED_SECRET not in os.environ
    assert PLANTED_POOL_TOKEN not in os.environ


def test_a_child_spawned_from_the_test_environment_inherits_no_planted_secret(
    planted_env, tmp_path
):
    env_dump = tmp_path / 'env.json'
    subprocess.run(
        [
            sys.executable,
            '-c',
            'import json, os, sys; open(sys.argv[1], "w").write(json.dumps(dict(os.environ)))',
            str(env_dump),
        ],
        env=dict(os.environ),
        check=True,
    )
    recorded = json.loads(env_dump.read_text())
    assert PLANTED_SECRET not in recorded
    assert PLANTED_POOL_TOKEN not in recorded
    assert PLANTED_NON_SECRET in recorded


def test_a_non_secret_variable_survives(planted_env):
    assert os.environ[PLANTED_NON_SECRET] == 'kept'


def test_a_secret_the_test_sets_itself_is_visible(planted_env, monkeypatch):
    monkeypatch.setenv(PLANTED_SECRET, 'synthetic')
    assert os.environ[PLANTED_SECRET] == 'synthetic'


@pytest.mark.parametrize('marker', ISOLATION_GUARD_MARKERS)
def test_an_isolation_guard_marker_is_not_secret_shaped(marker):
    assert not is_secret_env_name(marker), (
        f'{marker} is secret-shaped, so scrub_secret_env deletes it inside every '
        'test and blinds the df_pytest_isolation guard that stamps it'
    )


@pytest.mark.parametrize('marker', ISOLATION_GUARD_MARKERS)
def test_an_isolation_guard_marker_is_present_inside_a_test(marker):
    assert os.environ.get(marker), (
        f'{marker} is missing inside a test although its df_pytest_isolation '
        'guard stamps it before any test runs; scrub_secret_env is the likely remover'
    )
