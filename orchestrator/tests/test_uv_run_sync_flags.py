"""Contract tests for orchestrator.uv_run_sync_flags.

The module sets uv run's sync-selection flags (``--extra``, ``--locked``, ...)
aside so a structured command rewrite can act on the rest, then puts them back.
"""

from __future__ import annotations

import dataclasses
import shlex

import pytest

from orchestrator.uv_run_sync_flags import PeeledUvRun, peel_uv_run_sync_flags
from orchestrator.verify_cmd import ToolKind, parse_config_command

SCP_ROOT = "uv run --extra dev pytest -m 'not slow' -n auto --dist loadgroup"
SC_ROOT = "uv run --locked --extra dev --extra web pytest -m 'not slow' --ignore=tests/e2e"


class TestPeel:
    def test_scp_root_command_peels_its_extra(self) -> None:
        peeled = peel_uv_run_sync_flags(SCP_ROOT)

        assert peeled.sync_flags == ('--extra', 'dev')
        parsed = parse_config_command(peeled.core)
        assert parsed.tool is ToolKind.PYTEST
        assert parsed.raw is None
        assert parsed.cwd_rel is None
        assert shlex.split(peeled.core)[2:] == ['pytest', '-m', 'not slow', '-n', 'auto', '--dist', 'loadgroup']

    def test_sc_root_command_peels_locked_and_both_extras(self) -> None:
        peeled = peel_uv_run_sync_flags(SC_ROOT)

        assert peeled.sync_flags == ('--locked', '--extra', 'dev', '--extra', 'web')
        parsed = parse_config_command(peeled.core)
        assert parsed.tool is ToolKind.PYTEST
        assert parsed.raw is None
        assert shlex.split(peeled.core) == ['uv', 'run', 'pytest', '-m', 'not slow', '--ignore=tests/e2e']

    def test_equals_spelling_is_peeled_as_written(self) -> None:
        peeled = peel_uv_run_sync_flags('uv run --extra=dev pytest')

        assert peeled.sync_flags == ('--extra=dev',)
        assert shlex.split(peeled.core) == ['uv', 'run', 'pytest']

    def test_directory_stays_in_the_core(self) -> None:
        peeled = peel_uv_run_sync_flags('uv run --extra dev --directory pkg pytest tests/')

        assert peeled.sync_flags == ('--extra', 'dev')
        assert shlex.split(peeled.core) == ['uv', 'run', '--directory', 'pkg', 'pytest', 'tests/']
        parsed = parse_config_command(peeled.core)
        assert parsed.tool is ToolKind.PYTEST
        assert parsed.raw is None
        assert parsed.cwd_rel == 'pkg'

    @pytest.mark.parametrize(
        'raw',
        [
            pytest.param('uv run pytest', id='no-sync-flag-bare-uv-run'),
            pytest.param('pytest', id='no-sync-flag-bare-pytest'),
            pytest.param('uv run --project shared pytest tests', id='no-sync-flag-project'),
            pytest.param('cargo test', id='not-uv-run'),
            pytest.param('uv run --extra dev pytest a && echo done', id='chain'),
            pytest.param('uv run --extra dev python -m pytest', id='core-not-structured'),
            pytest.param('uv run --python 3.12 --extra dev pytest', id='unknown-uv-flag-first'),
        ],
    )
    def test_identity_cases(self, raw: str) -> None:
        peeled = peel_uv_run_sync_flags(raw)

        assert peeled.core == raw
        assert peeled.sync_flags == ()

    def test_unbalanced_quotes_are_the_identity(self) -> None:
        raw = "uv run --extra dev pytest -m 'not slow"

        assert peel_uv_run_sync_flags(raw) == PeeledUvRun(core=raw, sync_flags=())


class TestRestore:
    def test_flags_go_back_right_after_uv_run(self) -> None:
        peeled = peel_uv_run_sync_flags(SCP_ROOT)

        restored = peeled.restore('uv run pytest -p no:xdist --timeout 300 tests/test_a.py::test_b')

        assert shlex.split(restored) == [
            'uv', 'run', '--extra', 'dev',
            'pytest', '-p', 'no:xdist', '--timeout', '300', 'tests/test_a.py::test_b',
        ]

    def test_a_quoted_argument_survives_as_one_token(self) -> None:
        peeled = peel_uv_run_sync_flags(SC_ROOT)

        restored = peeled.restore('uv run pytest -o \'addopts=-m "not slow"\' tests/test_a.py')

        assert shlex.split(restored) == [
            'uv', 'run', '--locked', '--extra', 'dev', '--extra', 'web',
            'pytest', '-o', 'addopts=-m "not slow"', 'tests/test_a.py',
        ]

    def test_without_flags_restore_is_the_identity(self) -> None:
        peeled = peel_uv_run_sync_flags('uv run pytest')
        rewritten = 'uv run pytest -p no:xdist tests/test_a.py'

        restored = peeled.restore(rewritten)

        assert restored is rewritten

    def test_restore_refuses_a_command_that_does_not_start_with_uv_run(self) -> None:
        peeled = peel_uv_run_sync_flags(SCP_ROOT)

        with pytest.raises(ValueError) as excinfo:
            peeled.restore('pytest -p no:xdist tests/test_a.py')

        message = str(excinfo.value)
        assert 'pytest -p no:xdist tests/test_a.py' in message
        assert '--extra' in message
        assert 'dev' in message

    @pytest.mark.parametrize('field_name', [f.name for f in dataclasses.fields(PeeledUvRun)])
    def test_peeled_uv_run_is_frozen(self, field_name: str) -> None:
        peeled = PeeledUvRun(core='uv run pytest', sync_flags=('--locked',))

        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(peeled, field_name, 'other')
