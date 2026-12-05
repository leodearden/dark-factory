"""The env a leg's pytest sessions see: PytestTempRoot.export_into, a pure function (tasks 10939, 11079)."""

from __future__ import annotations

import shlex
from pathlib import Path

from orchestrator.pytest_temp_root import (
    KEEP_EVERY_SESSION_ADDOPTS,
    PYTEST_ADDOPTS_ENV,
    PYTEST_TEMP_ROOT_ENV,
    PytestTempRoot,
)

LEG_ROOT = PytestTempRoot(Path('/leg-root'))


def addopts_tokens(env: dict[str, str]) -> list[str]:
    return shlex.split(env[PYTEST_ADDOPTS_ENV])


def test_export_names_the_root_over_any_ambient_one_and_keeps_every_session_under_it() -> None:
    env = {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    exported = LEG_ROOT.export_into(env)
    assert exported.keys() == {'A', PYTEST_TEMP_ROOT_ENV, PYTEST_ADDOPTS_ENV}
    assert exported['A'] == '1'
    assert exported[PYTEST_TEMP_ROOT_ENV] == '/leg-root'
    assert addopts_tokens(exported) == list(KEEP_EVERY_SESSION_ADDOPTS)
    assert env == {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    assert PYTEST_TEMP_ROOT_ENV == 'PYTEST_DEBUG_TEMPROOT'
    assert PYTEST_ADDOPTS_ENV == 'PYTEST_ADDOPTS'


def test_the_retention_option_is_the_whole_addopts_when_nothing_else_sets_it() -> None:
    exported = LEG_ROOT.export_into({}, overlaid_on={'A': '1'})
    assert addopts_tokens(exported) == list(KEEP_EVERY_SESSION_ADDOPTS)


def test_the_retention_option_follows_the_envs_own_addopts() -> None:
    exported = LEG_ROOT.export_into({PYTEST_ADDOPTS_ENV: '-x --tb=short'})
    assert addopts_tokens(exported) == ['-x', '--tb=short', *KEEP_EVERY_SESSION_ADDOPTS]


def test_the_retention_option_follows_the_addopts_the_env_is_overlaid_on() -> None:
    exported = LEG_ROOT.export_into({}, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'})
    assert addopts_tokens(exported) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]


def test_the_envs_own_addopts_wins_over_the_one_it_is_overlaid_on() -> None:
    exported = LEG_ROOT.export_into(
        {PYTEST_ADDOPTS_ENV: '--tb=short'}, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'},
    )
    assert addopts_tokens(exported) == ['--tb=short', *KEEP_EVERY_SESSION_ADDOPTS]


def test_an_addopts_already_carrying_the_retention_option_keeps_one_copy() -> None:
    outer_leg = LEG_ROOT.export_into({PYTEST_ADDOPTS_ENV: '-x'})
    assert addopts_tokens(LEG_ROOT.export_into(outer_leg)) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]
    nested = LEG_ROOT.export_into({}, overlaid_on=outer_leg)
    assert addopts_tokens(nested) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]


def test_without_a_private_root_no_retention_option_is_exported() -> None:
    env = {'A': '1'}
    assert PytestTempRoot(None).export_into(env, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'}) == env
