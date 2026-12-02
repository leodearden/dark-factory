"""Contract tests for orchestrator.pytest_timeout_plugin.

``pytest_timeout_ruled_out`` answers True only when pytest-timeout is provably
not in play for a pytest command in a worktree; anything unknown answers False.
The worktree is reached only through the injected reader, so each case is a
dict of worktree-relative paths to file text.
"""

from __future__ import annotations

import pytest
from _uv_lock_fixture import minimal_uv_lock

from orchestrator.pytest_timeout_plugin import pytest_timeout_ruled_out
from orchestrator.verify_cmd import parse_config_command

SCOPED_RERUN = 'uv run pytest tests/test_a.py::test_b'
SUB_PROJECT_RERUN = 'uv run --project sub pytest sub/tests'
ADDOPTS_BLOCK_PYPROJECT = '[tool.pytest.ini_options]\naddopts = "-p no:timeout"\n'


@pytest.mark.parametrize(
    ('command', 'files', 'ruled_out'),
    [
        pytest.param('pytest tests/', {}, False, id='nothing-known-keeps-injection'),
        pytest.param(
            SCOPED_RERUN,
            {'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout')},
            False,
            id='lock-lists-plugin',
        ),
        pytest.param(SCOPED_RERUN, {'uv.lock': minimal_uv_lock('pytest')}, True, id='lock-omits-plugin'),
        pytest.param(
            SCOPED_RERUN,
            {'uv.lock': 'version = 1\n[[package]]\nname="pytest-timeout"\nversion = "1.0.0"\n'},
            False,
            id='lock-lists-plugin-in-another-spelling',
        ),
        pytest.param(SCOPED_RERUN, {'uv.lock': '[[package]\n'}, False, id='malformed-lock'),
        pytest.param(SCOPED_RERUN, {'uv.lock': 'version = 1\n'}, False, id='lock-without-package-array'),
        pytest.param(
            SCOPED_RERUN,
            {'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout'), 'pyproject.toml': ADDOPTS_BLOCK_PYPROJECT},
            True,
            id='governing-addopts-block-plugin',
        ),
        pytest.param(
            'pytest -p no:timeout tests/',
            {'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout')},
            True,
            id='argv-blocks-plugin',
        ),
        pytest.param(
            SUB_PROJECT_RERUN,
            {'sub/uv.lock': minimal_uv_lock('pytest'), 'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout')},
            True,
            id='nearest-lock-from-project-dir-wins',
        ),
        pytest.param(
            SUB_PROJECT_RERUN,
            {'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout')},
            False,
            id='walk-reaches-root-lock',
        ),
        pytest.param(
            'uv run --directory ../x pytest',
            {'uv.lock': minimal_uv_lock('pytest')},
            False,
            id='start-outside-root-is-unknown',
        ),
        pytest.param(
            'uv run --directory a --project b pytest',
            {'a/b/uv.lock': minimal_uv_lock('pytest'), 'uv.lock': minimal_uv_lock('pytest', 'pytest-timeout')},
            True,
            id='project-resolves-under-directory',
        ),
        pytest.param(
            'pytest tests/',
            {'uv.lock': minimal_uv_lock('pytest')},
            False,
            id='bare-pytest-ignores-the-lock',
        ),
    ],
)
def test_pytest_timeout_ruled_out(command: str, files: dict[str, str], ruled_out: bool) -> None:
    assert pytest_timeout_ruled_out(parse_config_command(command), lambda path: files.get(path)) is ruled_out
