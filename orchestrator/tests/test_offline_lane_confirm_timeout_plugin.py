"""The offline lane's narrowed confirm asks its own tree whether pytest-timeout is in play.

``serial_confirm_command`` must hand its ``invocation_dir`` to the per-test
timeout decision: where the lane's ``uv run`` environment has no
pytest-timeout, a ``--timeout`` makes pytest exit rc=4 without running a test.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from _uv_lock_fixture import minimal_uv_lock

from orchestrator.config import LaneCommand
from orchestrator.offline_lane_confirm import CONFIRM_TEST_TIMEOUT_SECS, serial_confirm_command

FAILED_ID = 'tests/t.py::test_a'


def _confirm_tokens(tree: Path, *locked_packages: str) -> list[str]:
    (tree / 'uv.lock').write_text(minimal_uv_lock(*locked_packages), encoding='utf-8')
    return shlex.split(serial_confirm_command(
        LaneCommand(name='integration', command='uv run pytest -m integration', cwd='.'),
        [FAILED_ID],
        invocation_dir=tree,
        junit_path=tree / 'confirm.junit.xml',
    ))


def test_a_lock_without_the_plugin_gets_no_timeout(tmp_path: Path) -> None:
    tokens = _confirm_tokens(tmp_path, 'pytest')

    assert FAILED_ID in tokens, tokens
    assert '--timeout' not in tokens, tokens


def test_a_lock_listing_the_plugin_keeps_the_timeout(tmp_path: Path) -> None:
    tokens = _confirm_tokens(tmp_path, 'pytest', 'pytest-timeout')

    assert tokens[tokens.index('--timeout') + 1] == str(CONFIRM_TEST_TIMEOUT_SECS), tokens
