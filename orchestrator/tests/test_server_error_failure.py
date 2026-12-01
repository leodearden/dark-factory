"""The role-neutral 5xx-attribution predicate: a failed run the provider ended.

Pinned on real ``AgentResult`` values (no mocks) so the predicate is tested
against the same classifier every caller reaches through it.
"""

from __future__ import annotations

import pytest
from shared.cli_invoke import AgentResult

from orchestrator.server_error_failure import is_server_error_failure


def _failed(*, api_error_status: int | None, **overrides) -> AgentResult:
    return AgentResult(
        success=False,
        output=f'API Error: {api_error_status}',
        api_error_status=api_error_status,
        **overrides,
    )


class TestServerErrorAttributed:
    def test_fast_failed_run_after_cli_retries(self):
        assert is_server_error_failure(_failed(api_error_status=529, timed_out=False))

    def test_sigterm_flushed_zero_turn_kill(self):
        result = _failed(
            api_error_status=529,
            timed_out=True,
            transcript_turns=0,
            subtype='error_empty_output',
        )
        assert is_server_error_failure(result)

    @pytest.mark.parametrize('status', [500, 599], ids=['band-floor', 'band-ceiling'])
    def test_band_edges(self, status: int):
        assert is_server_error_failure(_failed(api_error_status=status))


class TestNotServerErrorAttributed:
    @pytest.mark.parametrize('status', [429, 404, 400, None])
    def test_non_5xx_status_on_a_failed_run(self, status: int | None):
        assert not is_server_error_failure(_failed(api_error_status=status))

    def test_successful_run(self):
        result = AgentResult(success=True, output='done', subtype='success', turns=3)
        assert not is_server_error_failure(result)

    def test_productive_kill_keeps_its_timeout(self):
        result = _failed(api_error_status=529, timed_out=True, transcript_turns=12)
        assert not is_server_error_failure(result)

    def test_turn_ceiling_outranks_an_incidental_5xx(self):
        result = _failed(
            api_error_status=503,
            subtype='error_max_turns',
            turns=50,
            output_tokens=900,
        )
        assert not is_server_error_failure(result)
