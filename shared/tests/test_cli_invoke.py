"""Tests for cli_invoke cap-hit retry backoff and CostStore instrumentation."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import itertools
import json
import logging
import os
import re
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import startup_completion_fixtures as scf
from _transcript_fixtures import assistant_record, bash_launch, bg_launch_result

from shared.cap_markers import REAL_CLI_CAP_HIT_MESSAGES
from shared.cli_invoke import (
    _CAP_HIT_COOLDOWN_SECS,
    _MAX_CAP_COOLDOWN_SECS,
    BUDGET_EXHAUSTED_SUBTYPE,
    CAP_HIT_RESUME_PROMPT,
    AgentFailureKind,
    AgentResult,
    SubprocessResult,
    TranscriptWatch,
    _cpu_priority_prefix,
    _materialize_stdin,
    _to_token_count,
    build_failure_message,
    classify_agent_failure,
    classify_cap_kill,
    count_transcript_turns,
    detect_transcript_model_id,
    invoke_claude_agent,
    invoke_with_cap_retry,
    is_timed_out_with_progress,
    is_zero_output_timeout,
    parse_claude_output,
    read_transcript_records,
    run_cli_subprocess,
    transcript_model_id_for_session,
)
from shared.cost_store import CapReason
from shared.invocation_outcome import classify_invocation
from shared.testing import make_gate_mock
from shared.testing_cli_runner import RecordingRunner, canned_claude_result, pin_claude_binary
from shared.testing_resume_rejection import measured_resume_rejection
from shared.testing_stdin import (
    STDIN_DIGEST_STUB,
    STDIN_STARVATION_STUB,
    make_starving_exec,
)
from shared.vllm_bridge_route import VLLM_BRIDGE_ENV, BridgeSettings, bridge_off_env
from shared.watchdog_bounds import KillRegime


class TestToTokenCount:

    def test_zero_returns_none(self):
        """_to_token_count(0) returns None — zero means provider did not report."""
        assert _to_token_count(0) is None

    def test_none_returns_none(self):
        """_to_token_count(None) returns None — provider did not report."""
        assert _to_token_count(None) is None

    def test_positive_int_returned_unchanged(self):
        """_to_token_count(42) returns 42 — real token count passes through."""
        assert _to_token_count(42) == 42


def _make_result(**overrides: Any) -> AgentResult:
    # dict[str, Any] is intentional: AgentResult fields have heterogeneous
    # types and spreading a concrete dict[str, <union>] defeats pyright's
    # per-parameter type checking at the ** call site.
    defaults: dict[str, Any] = {
        'success': True, 'output': 'ok', 'cost_usd': 0.5, 'stderr': '',
    }
    defaults.update(overrides)
    return AgentResult(**defaults)


def _make_cap_result(**overrides: Any) -> AgentResult:
    """A genuine cap: the CLI reports it as a failed turn carrying the banner."""
    defaults: dict[str, Any] = {
        'success': False, 'output': REAL_CLI_CAP_HIT_MESSAGES[0],
    }
    defaults.update(overrides)
    return _make_result(**defaults)


class TestAgentResultAccountNameField:

    def test_account_name_field_defaults_empty(self):
        """AgentResult has account_name field that defaults to empty string."""
        result = AgentResult(success=True, output='ok')
        assert result.account_name == ''


class TestAgentResultTimedOutField:

    def test_agent_result_has_timed_out_field_defaults_false(self):
        """AgentResult has timed_out field that defaults to False."""
        result = AgentResult(success=True, output='ok')
        assert result.timed_out is False


class TestSubprocessResultTimedOutField:

    def test_subprocess_result_has_timed_out_field_defaults_false(self):
        """SubprocessResult has timed_out field that defaults to False."""
        result = SubprocessResult(stdout='', stderr='', returncode=0, duration_ms=0)
        assert result.timed_out is False


@pytest.mark.asyncio
class TestAccountNameThreading:

    async def test_account_name_set_from_usage_gate(self):
        """account_name is stamped from usage_gate.active_account_name on success."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
            active_account_name='acct-a',
        )

        result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ):
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.account_name == 'acct-a'

    async def test_account_name_none_coerced_to_empty(self):
        """When active_account_name is None, result.account_name is ''."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
            active_account_name=None,
        )

        result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ):
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.account_name == ''

    async def test_account_name_reflects_failover_account(self):
        """After cap hit + failover, account_name reflects the retry account."""
        from unittest.mock import PropertyMock

        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
        )
        # active_account_name is read on each loop iteration (slot
        # __aenter__ captures it, and the cap-hit path logs it).
        type(gate).active_account_name = PropertyMock(
            side_effect=['acct-a', 'acct-b', 'acct-b', 'acct-b'],
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[_make_cap_result(), result],
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.account_name == 'acct-b'


@pytest.mark.asyncio
class TestAccountNameNoGate:

    async def test_account_name_empty_without_gate(self):
        """When usage_gate=None, result.account_name is ''."""
        result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ):
            got = await invoke_with_cap_retry(None, 'test-label', prompt='hi')

        assert got.account_name == ''


@pytest.mark.asyncio
class TestCapHitBackoff:

    async def test_sleeps_before_retry_on_cap_hit(self):
        """invoke_with_cap_retry sleeps _CAP_HIT_COOLDOWN_SECS on cap hit."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[_make_cap_result(), result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

            mock_asyncio.sleep.assert_called_once_with(_CAP_HIT_COOLDOWN_SECS)
            assert mock_invoke.call_count == 2
            assert got.success is True

    async def test_no_sleep_when_no_cap_hit(self):
        """No sleep when invocation succeeds on first try."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                return_value=result,
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

            mock_asyncio.sleep.assert_not_called()
            assert got.success is True

    async def test_multiple_cap_hits_within_first_cycle_use_base_cooldown(self):
        """Cap hits within the first cycle through accounts use base cooldown."""
        gate = make_gate_mock(
            account_count=3,  # 3 accounts → first 3 hits are cycle 0
            before_invoke=AsyncMock(
                side_effect=['token-a', 'token-b', 'token-c'],
            ),
            detect_cap_hit=MagicMock(side_effect=[True, True, False]),
            active_account_name='next-acct',
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[_make_cap_result()] * 2 + [result],
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

            assert mock_asyncio.sleep.call_count == 2
            for call in mock_asyncio.sleep.call_args_list:
                assert call.args == (_CAP_HIT_COOLDOWN_SECS,)

    async def test_backoff_escalates_after_full_account_cycle(self):
        """Cooldown doubles after cycling through all accounts once."""
        gate = make_gate_mock(
            account_count=2,  # 2 accounts → cycle boundary at hit 2
            before_invoke=AsyncMock(
                side_effect=['token-a', 'token-b', 'token-a', 'token-b'],
            ),
            # 3 cap hits then success: hits 1-2 are cycle 0 (5s), hit 3 is cycle 1 (10s)
            detect_cap_hit=MagicMock(side_effect=[True, True, True, False]),
            active_account_name='next-acct',
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[_make_cap_result()] * 3 + [result],
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

            assert mock_asyncio.sleep.call_count == 3
            sleeps = [call.args[0] for call in mock_asyncio.sleep.call_args_list]
            # Hits 1,2 → cycle 0 → 5s; hit 3 → cycle 1 → 10s
            assert sleeps == [5.0, 5.0, 10.0]

    async def test_backoff_caps_at_max(self):
        """Cooldown never exceeds _MAX_CAP_COOLDOWN_SECS."""
        # Need enough hits to exceed max: 5 * 2^6 = 320 > 300
        num_hits = 8
        gate = make_gate_mock(
            account_count=1,  # 1 account → every hit starts a new cycle
            before_invoke=AsyncMock(
                side_effect=['token-a'] * (num_hits + 1),
            ),
            detect_cap_hit=MagicMock(
                side_effect=[True] * num_hits + [False],
            ),
            active_account_name='acct-a',
        )

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[_make_cap_result()] * num_hits + [result],
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

            sleeps = [call.args[0] for call in mock_asyncio.sleep.call_args_list]
            assert all(s <= _MAX_CAP_COOLDOWN_SECS for s in sleeps)
            # Last few should be capped at 300
            assert sleeps[-1] == _MAX_CAP_COOLDOWN_SECS


@pytest.mark.asyncio
class TestInvokeWithCapRetryCostStore:

    async def test_save_invocation_called_on_success(self):
        """save_invocation is awaited with correct args after successful invoke."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
            active_account_name='acct-a',
        )

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()

        result = _make_result(
            cost_usd=1.23, duration_ms=5000,
            input_tokens=100, output_tokens=200,
            cache_read_tokens=50, cache_create_tokens=10,
        )

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ):
            await invoke_with_cap_retry(
                gate, 'test-label',
                cost_store=cost_store, run_id='run-1', task_id='t-1',
                project_id='proj-1', role='implementer',
                prompt='hi', model='sonnet',
            )

        cost_store.save_invocation.assert_awaited_once()
        call_kwargs = cost_store.save_invocation.call_args.kwargs
        assert call_kwargs['run_id'] == 'run-1'
        assert call_kwargs['task_id'] == 't-1'
        assert call_kwargs['project_id'] == 'proj-1'
        assert call_kwargs['role'] == 'implementer'
        assert call_kwargs['model'] == 'sonnet'
        assert call_kwargs['account_name'] == 'acct-a'
        assert call_kwargs['cost_usd'] == 1.23
        assert call_kwargs['input_tokens'] == 100
        assert call_kwargs['output_tokens'] == 200
        assert call_kwargs['cache_read_tokens'] == 50
        assert call_kwargs['cache_create_tokens'] == 10
        assert call_kwargs['duration_ms'] == 5000
        assert call_kwargs['capped'] is False
        assert 'started_at' in call_kwargs
        assert 'completed_at' in call_kwargs

    async def test_no_error_when_cost_store_none(self):
        """No CostStore-related errors when cost_store=None (default)."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
            active_account_name='acct-a',
        )

        result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ):
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.success is True

    async def test_save_invocation_error_swallowed(self, caplog):
        """save_invocation failure is logged but does not break the return."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(return_value='token-a'),
            active_account_name='acct-a',
        )

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock(side_effect=RuntimeError('db error'))

        result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=result,
        ), caplog.at_level(logging.WARNING):
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                cost_store=cost_store, prompt='hi',
            )

        assert got.success is True
        assert 'Failed to save invocation cost' in caplog.text

    async def test_capped_false_on_successful_invocation(self):
        """capped=False on save_invocation even after prior cap hits."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()
        cost_store.save_account_event = AsyncMock()

        result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                return_value=result,
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(
                gate, 'test-label',
                cost_store=cost_store, prompt='hi',
            )

        assert cost_store.save_invocation.call_args.kwargs['capped'] is False


@pytest.mark.asyncio
class TestCapHitResume:

    async def test_resume_session_id_passed_on_cap_hit(self):
        """Cap hit with session_id in result → second invoke uses --resume."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )

        capped_result = _make_cap_result(session_id='sess-123')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[capped_result, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='do stuff')

            assert mock_invoke.call_count == 2
            second_call = mock_invoke.call_args_list[1]
            assert second_call.kwargs.get('resume_session_id') == 'sess-123'
            assert second_call.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT

    async def test_fresh_start_when_no_session_id(self):
        """Cap hit with empty session_id → second invoke uses original prompt."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )

        capped_result = _make_cap_result(session_id='')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[capped_result, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='do stuff')

            second_call = mock_invoke.call_args_list[1]
            assert 'resume_session_id' not in second_call.kwargs
            assert second_call.kwargs.get('prompt') == 'do stuff'

    async def test_resume_failure_falls_back_to_fresh(self):
        """The CLI rejects the re-armed resume → retry with original prompt."""
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-b', 'token-a']),
            detect_cap_hit=MagicMock(side_effect=[True, False, False]),
            active_account_name='acct-b',
        )

        capped_result = _make_cap_result(session_id='sess-123')
        failed_resume = measured_resume_rejection('sess-123')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[capped_result, failed_resume, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='do stuff')

            assert mock_invoke.call_count == 3
            # Second call: resume attempt
            assert mock_invoke.call_args_list[1].kwargs.get('resume_session_id') == 'sess-123'
            # Third call: fresh fallback
            third_call = mock_invoke.call_args_list[2]
            assert 'resume_session_id' not in third_call.kwargs
            assert third_call.kwargs.get('prompt') == 'do stuff'
            assert got.success is True

    async def test_original_prompt_preserved_across_multiple_retries(self):
        """Multiple cap hits → fallback always uses original prompt, never mutated."""
        gate = make_gate_mock(
            account_count=3,
            before_invoke=AsyncMock(side_effect=['t-a', 't-b', 't-c']),
            # Two cap hits (with session), then success
            detect_cap_hit=MagicMock(side_effect=[True, True, False]),
            active_account_name='next',
        )

        r1 = _make_cap_result(session_id='sess-1')
        r2 = _make_cap_result(session_id='sess-2')
        r3 = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[r1, r2, r3],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(
                gate, 'test-label', prompt='original prompt here',
            )

            # First call: original prompt
            assert mock_invoke.call_args_list[0].kwargs.get('prompt') == 'original prompt here'
            # Second call: resume sess-1
            assert mock_invoke.call_args_list[1].kwargs.get('resume_session_id') == 'sess-1'
            assert mock_invoke.call_args_list[1].kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
            # Third call: resume sess-2
            assert mock_invoke.call_args_list[2].kwargs.get('resume_session_id') == 'sess-2'
            assert mock_invoke.call_args_list[2].kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT

    async def test_fresh_fallback_regenerates_session_id(self):
        """Rejected resume → fresh fallback hands the CLI a NEW pre-allocated UUID.

        Regression for reify-3604: the resume attempt may already have committed
        the caller's pre-allocated UUID to disk, so reusing it on the fresh
        ``--session-id`` retry makes the CLI exit instantly with 'Session ID …
        is already in use'.  The fallback must drop resume_session_id and
        regenerate session_id.
        """
        gate = make_gate_mock(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-a']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )

        failed_resume = measured_resume_rejection('sess-orig')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[failed_resume, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='do stuff',
                session_id='sess-orig',
                resume_session_id='sess-orig',
            )

        assert mock_invoke.call_count == 2
        # First call: resume attempt with the caller's session id.
        assert mock_invoke.call_args_list[0].kwargs.get('resume_session_id') == 'sess-orig'
        # Second call: fresh fallback — resume dropped, session_id regenerated.
        second_call = mock_invoke.call_args_list[1]
        assert 'resume_session_id' not in second_call.kwargs
        new_sid = second_call.kwargs.get('session_id')
        assert new_sid and new_sid != 'sess-orig'
        assert str(uuid.UUID(new_sid)) == new_sid


@pytest.mark.asyncio
class TestResumeFallbackCounter:
    """``AgentResult.resume_fallbacks`` counts armed-then-rejected resumes.

    The population this makes visible: ``invoke_with_cap_retry`` armed
    ``--resume``, the CLI rejected the session before any model turn, and the
    loop retried fresh.  Without the count nothing records that a resume — and
    with it the whole prior transcript — was lost.  ``shared`` has no event store, so the count
    rides out on the result as the carrier the orchestrator reads (step-22)
    without ``shared`` acquiring an event-store dependency.

    THE PREDICATE, EXACTLY: every resumed attempt this loop made that the CLI
    then rejected (``is_resume_rejected``) — the caller's ``resume_session_id``
    AND any resume the loop re-armed itself off a capped attempt.  It is therefore not the answer to
    "did the resume the ORCHESTRATOR adopted survive?"; the orchestrator gates
    its ``session_resume_failed(stage='cli')`` emit on its own armed session id
    for that.  ``resume_fallback_session_ids`` names which sessions were lost,
    because after ``_reset_for_fresh_retry`` the ids are otherwise unrecoverable.

    THE LOAD-BEARING SUBTLETY: the retry loop rebinds ``result`` on every pass,
    so a counter stamped onto the DISCARDED first result is lost by
    construction.  Only a loop-local counter stamped at the single return point
    survives — which is exactly what the ``got is ok_result`` assertions below
    pin: the object handed back is the LAST result, not the failed one.
    """

    async def test_single_resume_fallback_counted(self):
        """One armed-then-rejected resume → the RETURNED result carries 1.

        Caller-initiated resume (the pooled-warm-lane shape): the first
        invocation carries the caller's ``resume_session_id``, the CLI rejects
        it, and the loop retries fresh and succeeds.
        """
        gate = make_gate_mock(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-a']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        failed_resume = measured_resume_rejection('sess-lost')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[failed_resume, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='do stuff',
                resume_session_id='sess-lost',
            )

        assert mock_invoke.call_count == 2
        assert got is ok_result, (
            'the loop rebinds result on each pass — the counter must be stamped '
            'on the final returned object, not on the discarded failed resume'
        )
        assert got.resume_fallbacks == 1
        assert got.resume_fallback_session_ids == ('sess-lost',)

    async def test_two_resume_fallbacks_counted(self):
        """Two armed-then-rejected resumes across a cap re-arm → the count reaches 2.

        Realistic FOUR-call shape: caller resume rejected (fallback 1) → fresh
        retry hits a cap that carries a session id → the loop re-arms
        ``--resume`` itself → that resume is rejected too (fallback 2) → fresh
        retry succeeds.  Proves the counter accumulates rather than latching at one.

        Also the row that pins the counter's REAL predicate: increment 2 comes
        from a resume the LOOP re-armed, not one the caller asked for — which
        is why the orchestrator's ``stage='cli'`` emit gates on its own armed
        session id instead of on a non-zero count.
        """
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['t-a', 't-b', 't-a', 't-b']),
            detect_cap_hit=MagicMock(side_effect=[False, True, False, False]),
            active_account_name='acct-b',
        )
        failed_resume_1 = measured_resume_rejection('sess-lost')
        capped = _make_cap_result(session_id='sess-capped')
        failed_resume_2 = measured_resume_rejection('sess-capped')
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[failed_resume_1, capped, failed_resume_2, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='do stuff',
                resume_session_id='sess-lost',
            )

        assert mock_invoke.call_count == 4
        # Call 1 armed the caller's resume; call 3 armed the cap-hit re-resume.
        assert mock_invoke.call_args_list[0].kwargs.get('resume_session_id') == 'sess-lost'
        assert mock_invoke.call_args_list[2].kwargs.get('resume_session_id') == 'sess-capped'
        assert got is ok_result
        assert got.resume_fallbacks == 2
        # …and the carrier NAMES both lost sessions, oldest first.  The count
        # alone cannot: _reset_for_fresh_retry regenerates the pre-allocated
        # session_id and the cap re-arm replaced the armed id, so neither the
        # caller's id nor got.session_id identifies what was dropped.
        assert got.resume_fallback_session_ids == ('sess-lost', 'sess-capped')

    async def test_no_resume_leaves_counter_zero(self):
        """A plain invocation with no ``--resume`` leaves the default 0.

        Every existing caller must see an unchanged result shape: the field is
        additive, and a non-resumed invocation can never have lost a resume.

        Asserting ``== 0`` alone would pin the dataclass DEFAULT and stay green
        with the whole feature deleted, so the row asserts the behaviour that
        can actually break: exactly ONE call, carrying no ``resume_session_id``
        — i.e. the loop never armed (and so never lost) a resume of its own.
        """
        gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=False))
        ok_result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=ok_result,
        ) as mock_invoke:
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='do stuff')

        assert got is ok_result
        assert mock_invoke.call_count == 1, 'no fresh retry should have happened'
        assert not mock_invoke.call_args_list[0].kwargs.get('resume_session_id')
        assert got.resume_fallbacks == 0
        assert got.resume_fallback_session_ids == ()

    async def test_successful_resume_reports_zero(self):
        """Scope check: the counter counts FALLBACKS taken, not resumes armed.

        A resumed invocation that SUCCEEDS took no fallback, so nothing was
        lost and the count stays 0 — the orchestrator must not emit a
        ``session_resume_failed`` event for a resume that worked.

        Same teeth as the row above: the resume is provably ARMED (call 1
        carries ``resume_session_id``) and provably NOT retried
        (``call_count == 1``), so a spurious increment or a lost stamp is
        detectable rather than masked by the field's default.
        """
        gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=False))
        ok_result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=ok_result,
        ) as mock_invoke:
            got = await invoke_with_cap_retry(
                gate, 'test-label', prompt='do stuff', resume_session_id='sess-ok',
            )

        assert got is ok_result
        assert mock_invoke.call_count == 1, (
            'the resume succeeded — no fresh fallback invocation should exist'
        )
        assert mock_invoke.call_args_list[0].kwargs.get('resume_session_id') == 'sess-ok'
        assert got.resume_fallbacks == 0
        assert got.resume_fallback_session_ids == ()

@pytest.mark.asyncio
class TestResumeDiscardProgressTimeout:
    """Regression for reify-4827 (task 2360 fix #2): a RESUMED invocation that
    hit the working-regime ceiling but made real agentic progress
    (transcript_turns > 0) must be RETURNED to the caller, not silently
    discarded into a fresh re-dispatch that restarts from the original
    prompt and throws away the transcript. The workflow gamma branch
    (``is_timed_out_with_progress``) owns re-resuming this session with its
    own continuation prompt.
    """

    async def test_resumed_progress_timeout_is_returned_not_reset(self):
        """Resumed invocation timed out WITH progress → returned verbatim.

        Only ONE invocation should occur: if the result were discarded into
        the generic non-cap-hit resume-failure branch, a second (fresh)
        invocation would fire and the caller would get back the fresh
        result instead — losing timed_out/transcript_turns entirely.
        """
        gate = make_gate_mock(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-a']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )

        progress_timeout = _make_result(
            success=False, output='', timed_out=True, transcript_turns=7,
            session_id='sess-123',
        )
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[progress_timeout, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='do stuff',
                resume_session_id='sess-orig',
            )

        assert mock_invoke.call_count == 1
        assert got.success is False
        assert got.timed_out is True
        assert got.transcript_turns == 7

    async def test_resumed_zero_output_timeout_still_resets_fresh(self):
        """Regression guard: a resumed ZERO-output timeout (transcript_turns
        == 0) is NOT a progress timeout — it is mutually exclusive with
        ``is_timed_out_with_progress`` and must still take the existing
        fresh-fallback/wedge-clear path (unaffected by the new guard).
        """
        gate = make_gate_mock(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['token-a', 'token-a']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )

        zero_output_timeout = _make_result(
            success=False, output='', timed_out=True, transcript_turns=0,
            session_id='sess-123',
        )
        ok_result = _make_result()

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[zero_output_timeout, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='real prompt',
                resume_session_id='sess-orig',
            )

        assert mock_invoke.call_count == 2
        second_call = mock_invoke.call_args_list[1]
        assert 'resume_session_id' not in second_call.kwargs
        assert second_call.kwargs.get('prompt') == 'real prompt'
        assert got.success is True


# ── Caller-initiated resume (crash recovery) ───────────────────────────


@pytest.mark.asyncio
class TestCallerInitiatedResume:
    """Regression for crash-recovery prompt-loss at workflow ↔ cli_invoke boundary.

    When the orchestrator resumes a crashed agent, it now passes the real task
    prompt + resume_session_id to invoke_with_cap_retry.  cli_invoke must
    substitute CRASH_RECOVERY_RESUME_PROMPT for the first subprocess call and
    restore the real task prompt on the fresh fallback after a rejected resume.
    """

    async def test_caller_resume_substitutes_continuation_prompt_and_restores_real_prompt_on_fresh_fallback(self):
        """cli_invoke swaps in CRASH_RECOVERY_RESUME_PROMPT then restores real prompt on fallback."""
        from shared.cli_invoke import CRASH_RECOVERY_RESUME_PROMPT

        gate = make_gate_mock(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok-1', 'tok-2']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )

        failed_resume = measured_resume_rejection('sess-xyz')
        ok_result = _make_result()

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            side_effect=[failed_resume, ok_result],
        ) as mock_invoke:
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='real task prompt',
                resume_session_id='sess-xyz',
            )

        assert got.success is True
        assert mock_invoke.call_count == 2

        # First call: resume attempt — cli_invoke must substitute the continuation prompt
        first_call = mock_invoke.call_args_list[0]
        assert first_call.kwargs.get('prompt') == CRASH_RECOVERY_RESUME_PROMPT
        assert first_call.kwargs.get('resume_session_id') == 'sess-xyz'

        # Second call: fresh fallback — real task prompt restored, no resume_session_id
        second_call = mock_invoke.call_args_list[1]
        assert 'resume_session_id' not in second_call.kwargs
        assert second_call.kwargs.get('prompt') == 'real task prompt'


# ── ARG_MAX protection ─────────────────────────────────────────────────


def _make_subprocess_result(stdout='', stderr='', returncode=0, duration_ms=100):
    return SubprocessResult(
        stdout=stdout, stderr=stderr,
        returncode=returncode, duration_ms=duration_ms,
    )


def _successful_json_output(**overrides):
    data = {
        'result': 'ok',
        'subtype': 'success',
        'cost_usd': 0.01,
        'duration_ms': 100,
        'num_turns': 1,
        'session_id': 'sess-test',
    }
    data.update(overrides)
    return json.dumps(data)


@pytest.mark.asyncio
class TestLargePayloadHandling:
    """Verify system prompt and user prompt bypass CLI args to avoid ARG_MAX."""

    async def test_system_prompt_uses_temp_file(self, tmp_path):
        """System prompt is written to a temp file via --system-prompt-file, not inline."""
        captured_cmd = []

        async def fake_exec(*args, **kwargs):
            captured_cmd.extend(args)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='You are a test assistant.',
                cwd=tmp_path,
            )

        # --system-prompt-file should appear, --system-prompt (with inline value) should not
        assert '--system-prompt-file' in captured_cmd
        assert '--system-prompt' not in captured_cmd

        # The file path argument should follow --system-prompt-file
        idx = captured_cmd.index('--system-prompt-file')
        file_path = captured_cmd[idx + 1]
        # File should be cleaned up after invocation
        assert not Path(file_path).exists(), 'Temp system prompt file was not cleaned up'

    async def test_prompt_sent_via_stdin_not_args(self, tmp_path):
        """User prompt is delivered on stdin, not passed as a CLI argument."""
        captured_cmd = []
        captured_kwargs = {}
        # Read the payload INSIDE the fake: run_cli_subprocess closes the parent's
        # handle the moment create_subprocess_exec returns (that close is what
        # gives the child its EOF), so it is unreadable by the time the
        # assertions below run.
        stdin_seen: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_cmd.extend(args)
            captured_kwargs.update(kwargs)
            stdin_arg = kwargs.get('stdin')
            stdin_seen['is_pipe'] = stdin_arg == asyncio.subprocess.PIPE
            # `is not None` is what narrows for the type checker; hasattr alone
            # leaves the None arm live on kwargs.get()'s `Any | None`.
            if stdin_arg is not None and hasattr(stdin_arg, 'read'):
                stdin_seen['is_file'] = True
                stdin_seen['pos'] = stdin_arg.tell()
                stdin_arg.seek(0)
                stdin_seen['payload'] = stdin_arg.read()
            else:
                stdin_seen['is_file'] = False
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        prompt_text = 'This is the user prompt for testing'
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt=prompt_text,
                system_prompt='sys',
                cwd=tmp_path,
            )

        # Prompt text must NOT appear in any command argument
        for arg in captured_cmd:
            assert prompt_text not in str(arg), (
                f'Prompt text found in cmd arg: {arg!r}'
            )

        # stdin is a pre-materialized file object, NOT a PIPE (task 3147): the
        # payload must already be readable by the kernel at execve, so a
        # stalled event loop cannot cost the child its prompt.
        assert not stdin_seen['is_pipe'], (
            'stdin is a bare PIPE — the prompt would be written by the event '
            'loop after execve, reopening the task-3147 starvation race'
        )
        assert stdin_seen['is_file'], (
            f'stdin is not a readable file object: {captured_kwargs.get("stdin")!r}'
        )
        assert stdin_seen['pos'] == 0, 'pre-materialized stdin is not rewound to 0'
        assert stdin_seen['payload'] == prompt_text.encode()

    async def test_temp_files_cleaned_up_on_error(self, tmp_path):
        """Temp files are cleaned up even when subprocess raises."""
        created_files = []
        original_mkstemp = __import__('tempfile').mkstemp

        def tracking_mkstemp(**kwargs):
            fd, path = original_mkstemp(**kwargs)
            created_files.append(path)
            return fd, path

        async def failing_exec(*args, **kwargs):
            raise RuntimeError('Simulated subprocess failure')

        with (
            patch('shared.cli_invoke.tempfile.mkstemp', side_effect=tracking_mkstemp),
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=failing_exec),
            pytest.raises(RuntimeError, match='Simulated subprocess failure'),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
            )

        # All temp files should be cleaned up
        assert len(created_files) >= 1, 'Expected at least 1 temp file (system prompt)'
        for f in created_files:
            assert not Path(f).exists(), f'Temp file not cleaned up: {f}'

    async def test_large_payload_no_arg_exceeds_max_strlen(self, tmp_path):
        """260KB system prompt + 260KB user prompt: no CLI arg exceeds MAX_ARG_STRLEN."""
        MAX_ARG_STRLEN = 131072  # 128KB, Linux per-argument limit

        captured_cmd = []
        # Read the pre-materialized stdin INSIDE the fake — run_cli_subprocess
        # closes the parent's handle as soon as create_subprocess_exec returns.
        captured_stdin_payload = []

        async def fake_exec(*args, **kwargs):
            captured_cmd.extend(args)
            stdin_arg = kwargs.get('stdin')
            assert stdin_arg is not None and hasattr(stdin_arg, 'read'), (
                f'expected a pre-materialized stdin file object, got {stdin_arg!r}'
            )
            stdin_arg.seek(0)
            captured_stdin_payload.append(stdin_arg.read())
            proc = MagicMock()

            async def fake_communicate(input=None):
                return (_successful_json_output().encode(), b'')

            proc.communicate = fake_communicate
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        large_system = 'S' * 260_000
        large_prompt = 'P' * 260_000

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt=large_prompt,
                system_prompt=large_system,
                cwd=tmp_path,
            )

        # No individual CLI argument should exceed MAX_ARG_STRLEN
        for arg in captured_cmd:
            assert len(str(arg).encode()) <= MAX_ARG_STRLEN, (
                f'CLI arg exceeds MAX_ARG_STRLEN ({len(str(arg).encode())} bytes): {str(arg)[:100]}...'
            )

        # The large prompt should arrive via stdin, not args.  260 KB is
        # load-bearing: it is >4x the 65536-byte default pipe capacity, so this
        # also proves the task-3147 pre-materialization is not silently
        # capacity-bounded the way a pre-filled os.pipe() fix would be.
        assert len(captured_stdin_payload) == 1
        assert captured_stdin_payload[0] == large_prompt.encode()

    async def test_resume_still_passes_system_prompt_file(self, tmp_path):
        """When resuming a session, --system-prompt-file is STILL used (task 3983).

        The system prompt is a process-invocation parameter the session does not
        carry, so a resumed invocation that omitted it ran under the stock Claude
        Code prompt with no role charter.  The resume path therefore writes the
        prompt to a temp file just like the fresh path — and that new temp file
        must be swept by the same cleanup the fresh path relies on.
        """
        captured_cmd = []
        captured_sysprompt = []

        async def fake_exec(*args, **kwargs):
            captured_cmd.extend(args)
            # Read the sysprompt file HERE — spawn time is the only moment it is
            # guaranteed to exist; _invoke_claude's `finally` unlinks it as soon
            # as the call returns.
            if '--system-prompt-file' in args:
                idx = args.index('--system-prompt-file')
                captured_sysprompt.append(Path(args[idx + 1]).read_text())
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='continue',
                system_prompt='You are a resumed role agent.',
                cwd=tmp_path,
                resume_session_id='sess-abc',
            )

        assert '--resume' in captured_cmd
        assert '--system-prompt-file' in captured_cmd
        # The inline form must still never appear (ARG_MAX).
        assert '--system-prompt' not in captured_cmd
        assert captured_sysprompt == ['You are a resumed role agent.']

        # The newly-created resume temp file is swept by the existing cleanup.
        idx = captured_cmd.index('--system-prompt-file')
        file_path = captured_cmd[idx + 1]
        assert not Path(file_path).exists(), 'Temp system prompt file was not cleaned up'

    async def test_resume_carries_the_current_system_prompt(self, tmp_path):
        """A resume runs under the CURRENT system prompt, not the original one.

        This is the one caller-visible SEMANTIC consequence of task 3983, and it
        only shows up when the two invocations differ: charter A opens the
        session, charter B resumes it, and B is what reaches the process.  The
        prompt is a process-invocation parameter the session does not carry, so
        there is nothing to replay — whatever the resuming caller passes NOW is
        the charter in force.

        That matters because real call sites re-resolve the prompt at resume
        time rather than passing a constant: `workflow._resolve_role_system_prompt(
        role, model)` is a model-keyed PromptArtifactStore lookup, and recon
        Stage 2 builds its prompt from `project_id`.  A crash-recovery resume
        that re-resolves to a different model therefore legitimately swaps the
        charter mid-transcript.  `build_claude_argv` documents this as the
        intended semantics; this test holds it.
        """
        captured_sysprompts: list[str] = []

        async def fake_exec(*args, **kwargs):
            # Read at spawn time — the only moment the temp file exists, since
            # _invoke_claude's `finally` unlinks it as soon as the call returns.
            idx = args.index('--system-prompt-file')
            captured_sysprompts.append(Path(args[idx + 1]).read_text())
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='start',
                system_prompt='charter A',
                cwd=tmp_path,
                session_id='sess-abc',
            )
            await invoke_claude_agent(
                prompt='continue',
                system_prompt='charter B',
                cwd=tmp_path,
                resume_session_id='sess-abc',
            )

        assert captured_sysprompts == ['charter A', 'charter B'], (
            'the resumed process must receive the prompt supplied at RESUME time'
        )


# ── session_id preallocation (crash-recovery resume) ──────────────────


@pytest.mark.asyncio
class TestSessionIdPreallocation:
    """Pre-allocated session UUIDs let crash recovery resume the same session."""

    async def _run_with_capture(self, tmp_path, **kwargs):
        captured_cmd: list = []

        async def fake_exec(*args, **kw):
            captured_cmd.extend(args)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path, **kwargs,
            )
        return captured_cmd

    async def test_session_id_emits_flag(self, tmp_path):
        """When session_id is set and resume_session_id is not, --session-id <uuid> appears."""
        cmd = await self._run_with_capture(tmp_path, session_id='uuid-fresh')
        assert '--session-id' in cmd
        idx = cmd.index('--session-id')
        assert cmd[idx + 1] == 'uuid-fresh'
        assert '--resume' not in cmd

    async def test_resume_wins_over_session_id(self, tmp_path):
        """When both resume_session_id and session_id are set, --resume wins."""
        cmd = await self._run_with_capture(
            tmp_path, session_id='uuid-fresh', resume_session_id='uuid-resume',
        )
        assert '--resume' in cmd
        idx = cmd.index('--resume')
        assert cmd[idx + 1] == 'uuid-resume'
        # --session-id and --resume are mutually exclusive at the CLI level
        assert '--session-id' not in cmd

    async def test_no_flag_when_unset(self, tmp_path):
        """Without session_id, neither --session-id nor --resume appears."""
        cmd = await self._run_with_capture(tmp_path)
        assert '--session-id' not in cmd
        assert '--resume' not in cmd


# ── env_overrides plumbing ────────────────────────────────────────────


@pytest.mark.asyncio
class TestEnvOverrides:
    """Verify env_overrides are merged into the subprocess env without mutating os.environ."""

    async def test_env_overrides_merged_into_subprocess_env(self, tmp_path):
        """env_overrides keys appear in the env dict passed to create_subprocess_exec.

        When ANTHROPIC_BASE_URL is present, the bridge is started and the URL in
        the subprocess env is the bridge's local URL (not the raw upstream value).
        Other overrides are merged verbatim.
        """
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        overrides = {
            'ANTHROPIC_BASE_URL': 'http://vllm:8000/v1',
            'ANTHROPIC_API_KEY': 'dummy',
            'ANTHROPIC_DEFAULT_SONNET_MODEL': 'Qwen/Qwen3-Coder-Next',
        }

        MockVllmBridge, mock_bridge = _make_mock_bridge('http://127.0.0.1:54321')

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides=overrides,
            )

        env = captured_kwargs['env']
        # ANTHROPIC_BASE_URL is rewritten to the bridge's local URL
        assert env['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:54321'
        assert env['ANTHROPIC_API_KEY'] == 'dummy'
        assert env['ANTHROPIC_DEFAULT_SONNET_MODEL'] == 'Qwen/Qwen3-Coder-Next'

    async def test_env_overrides_do_not_mutate_os_environ(self, tmp_path):
        """Passing env_overrides must not modify the calling process's os.environ."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        sentinel_key = '_TEST_ENV_OVERRIDE_SENTINEL'
        assert sentinel_key not in os.environ, 'Sentinel already in os.environ — test precondition violated'

        overrides = {sentinel_key: 'should-not-leak'}

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides=overrides,
            )

        # The override must reach the subprocess env
        assert captured_kwargs['env'][sentinel_key] == 'should-not-leak'
        # But must NOT leak into os.environ
        assert sentinel_key not in os.environ

    async def test_env_overrides_none_is_harmless(self, tmp_path):
        """env_overrides=None (default) produces a valid subprocess env."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides=None,
            )

        # Should still have an env dict (base os.environ minus ANTHROPIC_API_KEY)
        assert isinstance(captured_kwargs['env'], dict)
        assert len(captured_kwargs['env']) > 0


# ── spawn_env plumbing ────────────────────────────────────────────


@pytest.mark.asyncio
class TestSpawnEnv:
    """Verify spawn_env (CLAUDE_SPAWN_*) is merged into the subprocess env."""

    @pytest.fixture(autouse=True)
    def _hermetic_spawn_env(self, monkeypatch):
        """Strip any ambient CLAUDE_SPAWN_* vars before each test.

        invoke_claude_agent seeds the child env from os.environ, so this
        class's "no CLAUDE_SPAWN_* leaks" assertions only hold in a clean
        ambient environment. That never holds when the suite is run from
        inside an orchestrator-spawned agent's own shell (which exports
        CLAUDE_SPAWN_ROLE/PROJECT/PARENT_ID/TASK_ID for the agent it drives),
        as opposed to a clean CI/dev shell. Delete them here so the class is
        hermetic regardless of who runs it; monkeypatch restores them after.
        Tests that need specific CLAUDE_SPAWN_* values set their own via
        spawn_env or patch.dict, which run after this fixture.
        """
        for key in [k for k in os.environ if k.startswith('CLAUDE_SPAWN_')]:
            monkeypatch.delenv(key, raising=False)

    async def test_spawn_env_merged_into_subprocess_env(self, tmp_path):
        """spawn_env keys appear verbatim in the env dict passed to create_subprocess_exec."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        spawn_env = {
            'CLAUDE_SPAWN_PARENT_ID': '2512-abcd1234',
            'CLAUDE_SPAWN_ROLE': 'implementer',
            'CLAUDE_SPAWN_PROJECT': 'dark_factory',
            'CLAUDE_SPAWN_TASK_ID': '2512',
        }

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                spawn_env=spawn_env,
            )

        env = captured_kwargs['env']
        assert env['CLAUDE_SPAWN_PARENT_ID'] == '2512-abcd1234'
        assert env['CLAUDE_SPAWN_ROLE'] == 'implementer'
        assert env['CLAUDE_SPAWN_PROJECT'] == 'dark_factory'
        assert env['CLAUDE_SPAWN_TASK_ID'] == '2512'

    async def test_spawn_env_empty_value_not_written(self, tmp_path):
        """A spawn_env key with an empty-string value is not injected into the subprocess env."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        spawn_env = {
            'CLAUDE_SPAWN_PARENT_ID': '',
            'CLAUDE_SPAWN_ROLE': 'implementer',
        }

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                spawn_env=spawn_env,
            )

        env = captured_kwargs['env']
        assert 'CLAUDE_SPAWN_PARENT_ID' not in env
        assert env['CLAUDE_SPAWN_ROLE'] == 'implementer'

    async def test_spawn_env_none_is_harmless(self, tmp_path):
        """spawn_env=None (default) produces a valid subprocess env with no CLAUDE_SPAWN_* keys."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                spawn_env=None,
            )

        env = captured_kwargs['env']
        assert isinstance(env, dict)
        assert not any(k.startswith('CLAUDE_SPAWN_') for k in env)

    async def test_spawn_env_does_not_mutate_os_environ(self, tmp_path):
        """Passing spawn_env must not modify the calling process's os.environ."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        sentinel_key = 'CLAUDE_SPAWN_TASK_ID'
        assert sentinel_key not in os.environ, 'Sentinel already in os.environ — test precondition violated'

        spawn_env = {sentinel_key: '2512'}

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                spawn_env=spawn_env,
            )

        assert captured_kwargs['env'][sentinel_key] == '2512'
        assert sentinel_key not in os.environ

    async def test_spawn_env_scrubs_inherited_session_id_and_launcher_pid(self, tmp_path):
        """An inherited CLAUDE_SPAWN_SESSION_ID/CLAUDE_SPAWN_LAUNCHER_PID (e.g.
        this process itself was fleet-spawned) must not leak into a child's
        subprocess env when spawn_env is provided.

        session_hooks.hook_session_slug prefers CLAUDE_SPAWN_SESSION_ID
        outright over reconstructing from ROLE/PROJECT/TASK_ID -- the branch
        Workflow._build_spawn_env's CLAUDE_SPAWN_PARENT_ID reconstruction
        depends on -- so an inherited value must be actively scrubbed, not
        merely left to the truthy-value filter (which only guards *empty*
        values, not populated ones inherited from os.environ).
        """
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        spawn_env = {
            'CLAUDE_SPAWN_ROLE': 'implementer',
            'CLAUDE_SPAWN_PARENT_ID': '2512-abcd1234',
        }
        inherited = {
            'CLAUDE_SPAWN_SESSION_ID': 'inherited-launching-slug',
            'CLAUDE_SPAWN_LAUNCHER_PID': '99999',
        }

        with (
            patch.dict(os.environ, inherited),
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                spawn_env=spawn_env,
            )

        env = captured_kwargs['env']
        assert 'CLAUDE_SPAWN_SESSION_ID' not in env
        assert 'CLAUDE_SPAWN_LAUNCHER_PID' not in env
        assert env['CLAUDE_SPAWN_ROLE'] == 'implementer'

    async def test_spawn_env_overrides_env_overrides_for_same_key(self, tmp_path):
        """spawn_env is merged AFTER env_overrides, so a spawn-identity value
        wins over any same-named key an env_overrides caller supplied --
        exercises the precedence the invoke_claude_agent/_invoke_claude
        docstrings document but which no test previously covered."""
        captured_kwargs = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'CLAUDE_SPAWN_ROLE': 'x'},
                spawn_env={'CLAUDE_SPAWN_ROLE': 'implementer'},
            )

        env = captured_kwargs['env']
        assert env['CLAUDE_SPAWN_ROLE'] == 'implementer'


# ── VllmBridge activation tests ──────────────────────────────────────────────


def _make_mock_bridge(url: str = 'http://127.0.0.1:54321'):
    """Return a (MockClass, mock_instance) pair for patching VllmBridge."""
    mock_instance = MagicMock()
    mock_instance.start = AsyncMock()
    mock_instance.stop = AsyncMock()
    mock_instance.url = url
    MockClass = MagicMock(return_value=mock_instance)
    return MockClass, mock_instance


def _make_fake_exec(captured_kwargs: dict):
    """Return a fake create_subprocess_exec that records env kwargs."""
    async def fake_exec(*args, **kwargs):
        captured_kwargs.update(kwargs)
        proc = MagicMock()
        proc.communicate = AsyncMock(return_value=(
            _successful_json_output().encode(),
            b'',
        ))
        proc.returncode = 0
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        return proc
    return fake_exec


@pytest.mark.asyncio
class TestVllmBridgeActivation:
    """VllmBridge is started transparently when env_overrides contains ANTHROPIC_BASE_URL."""

    async def test_starts_bridge_when_base_url_present(self, tmp_path):
        """Bridge is constructed with upstream_url, started, and env is rewritten to bridge URL."""
        captured_kwargs: dict = {}
        MockVllmBridge, mock_bridge = _make_mock_bridge('http://127.0.0.1:54321')

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                  side_effect=_make_fake_exec(captured_kwargs)),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge, create=True),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'ANTHROPIC_BASE_URL': 'http://upstream:8000'},
            )

        # Bridge constructed with upstream URL
        MockVllmBridge.assert_called_once_with(upstream_url='http://upstream:8000')
        # start() awaited exactly once
        mock_bridge.start.assert_awaited_once()
        # subprocess env has bridge URL, not original upstream URL
        assert captured_kwargs['env']['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:54321'

    async def test_does_not_start_bridge_when_base_url_absent(self, tmp_path):
        """Bridge is NOT instantiated when env_overrides lacks ANTHROPIC_BASE_URL."""
        MockVllmBridge, _ = _make_mock_bridge()
        captured_kwargs: dict = {}

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                  side_effect=_make_fake_exec(captured_kwargs)),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge, create=True),
        ):
            # No ANTHROPIC_BASE_URL in overrides
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'FOO': 'bar'},
            )
            # No env_overrides at all
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides=None,
            )

        # Bridge was never instantiated
        MockVllmBridge.assert_not_called()

    async def test_stops_bridge_on_success(self, tmp_path):
        """bridge.stop() is awaited after a successful subprocess invocation."""
        call_order: list[str] = []
        captured_kwargs: dict = {}

        mock_instance = MagicMock()

        async def mock_start():
            call_order.append('start')

        async def mock_stop():
            call_order.append('stop')

        mock_instance.start = mock_start
        mock_instance.stop = mock_stop
        mock_instance.url = 'http://127.0.0.1:54321'
        MockVllmBridge = MagicMock(return_value=mock_instance)

        async def fake_exec_recording(*args, **kwargs):
            captured_kwargs.update(kwargs)
            call_order.append('exec')
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(
                _successful_json_output().encode(),
                b'',
            ))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                  side_effect=fake_exec_recording),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge, create=True),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'ANTHROPIC_BASE_URL': 'http://upstream:8000'},
            )

        assert 'start' in call_order
        assert 'stop' in call_order
        # start before exec, stop after exec
        assert call_order.index('start') < call_order.index('exec')
        assert call_order.index('exec') < call_order.index('stop')

    async def test_stops_bridge_on_subprocess_exception(self, tmp_path):
        """bridge.stop() is awaited even when the subprocess raises."""
        MockVllmBridge, mock_bridge = _make_mock_bridge()

        async def fake_exec_raises(*args, **kwargs):
            raise RuntimeError('subprocess failed')

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                  side_effect=fake_exec_raises),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge, create=True),
            pytest.raises(RuntimeError, match='subprocess failed'),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'ANTHROPIC_BASE_URL': 'http://upstream:8000'},
            )

        # stop() awaited exactly once despite the exception
        mock_bridge.stop.assert_awaited_once()

    async def test_stops_bridge_when_start_raises(self, tmp_path):
        """bridge.stop() is awaited in the finally clause even when bridge.start() raises."""
        # Construct a bridge mock whose start() raises mid-way through initialisation
        mock_instance = MagicMock()
        mock_instance.start = AsyncMock(side_effect=RuntimeError('partial init failure'))
        mock_instance.stop = AsyncMock()
        mock_instance.url = 'http://127.0.0.1:54321'
        MockVllmBridge = MagicMock(return_value=mock_instance)

        # fake_exec must NEVER be reached because start() raises before the subprocess call
        captured_kwargs: dict = {}

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                  side_effect=_make_fake_exec(captured_kwargs)),
            patch('shared.cli_invoke.VllmBridge', MockVllmBridge, create=True),
            pytest.raises(RuntimeError, match='partial init failure'),
        ):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'ANTHROPIC_BASE_URL': 'http://upstream:8000'},
            )

        # Bridge WAS constructed with the upstream URL
        MockVllmBridge.assert_called_once_with(upstream_url='http://upstream:8000')
        # start() was attempted exactly once
        mock_instance.start.assert_awaited_once()
        # stop() was called by the finally clause despite the start failure
        mock_instance.stop.assert_awaited_once()
        # subprocess was never reached (start raised before run_cli_subprocess)
        assert not captured_kwargs


@pytest.mark.asyncio
class TestVllmBridgeRouting:
    """Whether the child reaches its ANTHROPIC_BASE_URL through the bridge, and what AgentResult records."""

    async def test_an_endpoint_marked_bridge_off_is_reached_directly(self, tmp_path, monkeypatch):
        pin_claude_binary(monkeypatch, tmp_path)
        runner = RecordingRunner(canned_claude_result())

        result = await invoke_claude_agent(
            prompt='hello',
            system_prompt='sys',
            cwd=tmp_path,
            env_overrides={
                'ANTHROPIC_BASE_URL': 'https://vendor.invalid/anthropic',
                'ANTHROPIC_AUTH_TOKEN': 'k',
                **bridge_off_env(),
            },
            runner=runner,
        )

        [spawn] = runner.calls
        assert spawn.env['ANTHROPIC_BASE_URL'] == 'https://vendor.invalid/anthropic'
        assert result.bridge_settings is None

    async def test_a_bridged_endpoint_records_the_bridge_settings(self, tmp_path, monkeypatch):
        pytest.importorskip('aiohttp')
        pin_claude_binary(monkeypatch, tmp_path)
        runner = RecordingRunner(canned_claude_result())

        result = await invoke_claude_agent(
            prompt='hello',
            system_prompt='sys',
            cwd=tmp_path,
            env_overrides={'ANTHROPIC_BASE_URL': 'http://127.0.0.1:1'},
            runner=runner,
        )

        [spawn] = runner.calls
        assert spawn.env['ANTHROPIC_BASE_URL'].startswith('http://127.0.0.1:')
        assert spawn.env['ANTHROPIC_BASE_URL'] != 'http://127.0.0.1:1'
        assert result.bridge_settings == BridgeSettings(stream_forced_off=True, output_cap=8192)

    async def test_no_endpoint_records_no_bridge(self, tmp_path, monkeypatch):
        pin_claude_binary(monkeypatch, tmp_path)
        runner = RecordingRunner(canned_claude_result())

        result = await invoke_claude_agent(
            prompt='hello', system_prompt='sys', cwd=tmp_path, env_overrides=None, runner=runner,
        )

        assert result.bridge_settings is None

    async def test_a_malformed_marker_is_refused_before_spawning(self, tmp_path, monkeypatch):
        pin_claude_binary(monkeypatch, tmp_path)
        runner = RecordingRunner(canned_claude_result())

        with pytest.raises(ValueError, match='DF_VLLM_BRIDGE'):
            await invoke_claude_agent(
                prompt='hello',
                system_prompt='sys',
                cwd=tmp_path,
                env_overrides={'ANTHROPIC_BASE_URL': 'https://x', VLLM_BRIDGE_ENV: 'yes'},
                runner=runner,
            )

        assert runner.calls == []


# ── run_cli_subprocess timed_out flag ─────────────────────────────────────────


@pytest.mark.asyncio
class TestRunSubprocessTimedOut:

    async def test_run_subprocess_sets_timed_out_on_sigkill_branch(self, tmp_path):
        """run_cli_subprocess sets timed_out=True on the SIGTERM+SIGKILL branch."""
        proc = MagicMock()
        # Both communicate() calls raise TimeoutError → SIGTERM+SIGKILL path
        proc.communicate = AsyncMock(side_effect=TimeoutError)
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(),
            )

        assert result.timed_out is True
        assert result.returncode != 0
        assert 'SIGTERM+SIGKILL' in result.stderr

    async def test_run_subprocess_sets_timed_out_on_sigterm_grace_branch(self, tmp_path):
        """run_cli_subprocess sets timed_out=True on the SIGTERM-grace branch."""
        valid_json = json.dumps({
            'result': 'ok',
            'subtype': 'success',
            'cost_usd': 0.01,
            'duration_ms': 100,
            'num_turns': 1,
            'session_id': 'sess-grace',
        }).encode()

        call_count = 0

        async def communicate_side_effect(input=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise TimeoutError
            # Second call (post-SIGTERM grace) returns normally
            return (valid_json, b'')

        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=communicate_side_effect)
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = 0

        async def fake_exec(*args, **kwargs):
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(),
            )

        assert result.timed_out is True
        assert 'Process terminated after' in result.stderr
        assert result.returncode == 0  # grace path preserves returncode

    async def test_run_subprocess_stamps_transcript_turns_on_sigkill(self, tmp_path):
        """SIGKILL path stamps transcript_turns from the on-disk transcript."""
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        transcript_dir = cfg_dir / 'projects' / 'slug-abc'
        transcript_dir.mkdir(parents=True)
        # Write a transcript with 3 assistant records (interleaved with non-assistant)
        records = [
            {'type': 'system', 'content': 'init'},
            {'type': 'assistant', 'content': 'turn 1'},
            {'type': 'user', 'content': 'reply'},
            {'type': 'assistant', 'content': 'turn 2'},
            {'type': 'user', 'content': 'reply 2'},
            {'type': 'assistant', 'content': 'turn 3'},
        ]
        (transcript_dir / f'{sid}.jsonl').write_text(
            '\n'.join(json.dumps(r) for r in records) + '\n'
        )

        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=TimeoutError)
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir),
            )

        assert result.timed_out is True
        assert result.transcript_turns == 3

    async def test_run_subprocess_transcript_turns_none_when_no_session_id(self, tmp_path):
        """When session_id is None, transcript_turns remains None on timeout path."""
        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=TimeoutError)
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(session_id=None, config_dir=tmp_path),
            )

        assert result.timed_out is True
        assert result.transcript_turns is None


# ── parse_claude_output timed_out propagation ───────────────────────────────

_CLAUDE_VALID_JSON_STDOUT = json.dumps({
    'result': 'ok',
    'subtype': 'success',
    'cost_usd': 0.01,
    'duration_ms': 100,
    'num_turns': 1,
    'session_id': 'sess-test',
})


class TestParseClaudeOutputPropagatesTimedOut:
    """Parser always sets timed_out — callers no longer need to patch it post-hoc."""

    @pytest.mark.parametrize('input_timed_out', [True, False])
    @pytest.mark.parametrize(
        'stdout,stderr,returncode',
        [
            ('', 'timeout stderr', 1),
            ('not valid json', '', 1),
            (_CLAUDE_VALID_JSON_STDOUT, '', 0),
        ],
        ids=['empty_stdout', 'json_decode_error', 'normal_parse'],
    )
    def test_propagates_timed_out(self, stdout, stderr, returncode, input_timed_out):
        """parse_claude_output propagates timed_out from the subprocess result."""
        sub = SubprocessResult(stdout=stdout, stderr=stderr, returncode=returncode,
                                duration_ms=100, timed_out=input_timed_out)
        agent = parse_claude_output(sub)
        assert agent.timed_out is input_timed_out

    def test_empty_output_preserves_duration_ms(self):
        """A subprocess that produced no stdout (e.g. SIGTERM'd on timeout)
        must forward its real duration to AgentResult so downstream heuristics
        can distinguish a true zero-cost instant exit from a long timeout.
        """
        sub = SubprocessResult(
            stdout='', stderr='terminated', returncode=-15,
            duration_ms=240_003, timed_out=True,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_empty_output'
        assert agent.timed_out is True
        assert agent.duration_ms == 240_003


class TestParseClaudeOutputDistinctTimeoutSubtype:
    """Task 2360 fix #3: the empty-stdout branch must distinguish a
    PRODUCTIVE timeout (transcript_turns>0 — the wall killed real work) from
    a genuine pre-turn wedge (transcript_turns==0/None) via ``subtype``, so
    downstream telemetry/steward/dry_run consumers can tell them apart
    instead of a fabricated 'error_empty_output' hiding real progress
    (reify-4827).
    """

    def test_timed_out_with_progress_gets_distinct_subtype(self):
        """timed_out=True + transcript_turns>0 → error_timeout_killed_with_progress."""
        sub = SubprocessResult(
            stdout='', stderr='terminated', returncode=-15,
            duration_ms=1_200_000, timed_out=True, transcript_turns=13,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_timeout_killed_with_progress'
        assert agent.success is False
        assert agent.timed_out is True
        assert agent.transcript_turns == 13

    def test_timed_out_zero_turns_keeps_empty_output_subtype(self):
        """timed_out=True + transcript_turns==0 → stays error_empty_output (wedge)."""
        sub = SubprocessResult(
            stdout='', stderr='terminated', returncode=-15,
            duration_ms=300_000, timed_out=True, transcript_turns=0,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_empty_output'
        assert agent.success is False
        assert agent.timed_out is True
        assert agent.transcript_turns == 0

    def test_timed_out_none_turns_keeps_empty_output_subtype(self):
        """timed_out=True + transcript_turns=None (unreadable) → stays error_empty_output."""
        sub = SubprocessResult(
            stdout='', stderr='terminated', returncode=-15,
            duration_ms=300_000, timed_out=True, transcript_turns=None,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_empty_output'
        assert agent.success is False
        assert agent.timed_out is True
        assert agent.transcript_turns is None

    def test_not_timed_out_stays_empty_output_regardless_of_turns(self):
        """timed_out=False (no kill) → always error_empty_output, even with a
        stray positive transcript_turns reading — the distinct subtype is
        reserved for an actual wall-clock TIMEOUT kill, not any progress
        reading in isolation.
        """
        sub = SubprocessResult(
            stdout='', stderr='', returncode=1,
            duration_ms=100, timed_out=False, transcript_turns=5,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_empty_output'
        assert agent.success is False


# ── transcript_turns field + propagation ─────────────────────────────────────


class TestTranscriptTurnsFieldAndPropagation:
    """Tests for transcript_turns field on SubprocessResult + AgentResult,
    and propagation through parse_claude_output on all three return paths.

    transcript_turns defaults to None and is propagated from the subprocess
    result to the AgentResult on every code path in parse_claude_output.
    """

    def test_subprocess_result_defaults_transcript_turns_none(self):
        """SubprocessResult.transcript_turns defaults to None."""
        r = SubprocessResult(stdout='', stderr='', returncode=0, duration_ms=10)
        assert r.transcript_turns is None

    def test_agent_result_defaults_transcript_turns_none(self):
        """AgentResult.transcript_turns defaults to None."""
        r = AgentResult(success=True, output='ok')
        assert r.transcript_turns is None

    def test_propagation_empty_stdout_path(self):
        """Empty stdout path: SubprocessResult(transcript_turns=7) → AgentResult.transcript_turns==7.

        subtype is 'error_timeout_killed_with_progress' (not
        'error_empty_output') because timed_out=True with transcript_turns=7
        is a productive run killed at the wall, not a wedge (task 2360 fix
        #3) — see TestParseClaudeOutputDistinctTimeoutSubtype for the
        dedicated coverage of this branch.
        """
        sub = SubprocessResult(
            stdout='', stderr='', returncode=1,
            duration_ms=100, timed_out=True, transcript_turns=7,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_timeout_killed_with_progress'
        assert agent.transcript_turns == 7

    def test_propagation_json_decode_error_path(self):
        """JSON decode error path: transcript_turns=4 → AgentResult.transcript_turns==4."""
        sub = SubprocessResult(
            stdout='not json at all', stderr='', returncode=1,
            duration_ms=100, timed_out=True, transcript_turns=4,
        )
        agent = parse_claude_output(sub)
        assert agent.subtype == 'text_output'
        assert agent.transcript_turns == 4

    def test_propagation_valid_json_path(self):
        """Valid JSON parsed path: transcript_turns=2 → AgentResult.transcript_turns==2."""
        sub = SubprocessResult(
            stdout=_CLAUDE_VALID_JSON_STDOUT, stderr='', returncode=0,
            duration_ms=100, transcript_turns=2,
        )
        agent = parse_claude_output(sub)
        assert agent.transcript_turns == 2

    def test_propagation_default_none(self):
        """Default (transcript_turns not set) → AgentResult.transcript_turns is None."""
        sub = SubprocessResult(
            stdout='', stderr='', returncode=1, duration_ms=100,
        )
        agent = parse_claude_output(sub)
        assert agent.transcript_turns is None


# ── schema salvage (R1) ────────────────────────────────────────────────────────


class TestParseClaudeOutputSchemaSalvage:
    """When the CLI reports is_error=True but a structured_output dict is
    attached, the parser salvages it: success=True and schema_salvaged=True.

    This covers the error_max_turns + valid --json-schema payload case that
    previously blocked the curator's drop/combine decisions (see task #1922
    investigation notes in plans/floating-snuggling-pebble.md).
    """

    def test_is_error_with_structured_output_is_salvaged(self):
        stdout = json.dumps({
            'subtype': 'error_max_turns',
            'is_error': True,
            'cost_usd': 0.01,
            'duration_ms': 500,
            'num_turns': 2,
            'session_id': 'sess-x',
            'structured_output': {'action': 'drop', 'justification': 'dup'},
            'result': 'boom',
        })
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=1,
                                duration_ms=500, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.success is True
        assert agent.schema_salvaged is True
        assert agent.structured_output == {
            'action': 'drop', 'justification': 'dup',
        }
        # Raw error text preserved for diagnostics
        assert agent.output == 'boom'

    def test_is_error_without_structured_output_not_salvaged(self):
        stdout = json.dumps({
            'subtype': 'error_max_turns',
            'is_error': True,
            'cost_usd': 0.0,
            'duration_ms': 100,
            'num_turns': 1,
            'result': 'just an error',
        })
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=1,
                                duration_ms=100, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.success is False
        assert agent.schema_salvaged is False

    def test_clean_success_sets_schema_salvaged_false(self):
        stdout = _CLAUDE_VALID_JSON_STDOUT
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=0,
                                duration_ms=100, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.success is True
        assert agent.schema_salvaged is False

    def test_is_error_with_non_dict_structured_output_not_salvaged(self):
        # structured_output is a string, not a dict — no salvage.
        stdout = json.dumps({
            'subtype': 'error_max_turns',
            'is_error': True,
            'cost_usd': 0.0,
            'duration_ms': 100,
            'num_turns': 1,
            'structured_output': 'not-a-dict',
            'result': 'err',
        })
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=1,
                                duration_ms=100, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.success is False
        assert agent.schema_salvaged is False


# ── api_error_status surfacing ────────────────────────────────────────────────


class TestAgentResultApiErrorStatusField:
    """AgentResult surfaces HTTP error status for auth/permission failures."""

    def test_api_error_status_defaults_none(self):
        """AgentResult.api_error_status defaults to None when not set."""
        result = AgentResult(success=True, output='ok')
        assert result.api_error_status is None

    def test_api_error_status_accepts_int(self):
        """api_error_status can be set to an HTTP status code."""
        result = AgentResult(success=False, output='forbidden', api_error_status=403)
        assert result.api_error_status == 403


class TestParseClaudeOutputApiErrorStatus:
    """parse_claude_output populates api_error_status when present in CLI JSON."""

    def test_populated_when_present(self):
        """api_error_status passes through from CLI JSON."""
        stdout = json.dumps({
            'subtype': 'error',
            'is_error': True,
            'cost_usd': 0.0,
            'duration_ms': 100,
            'num_turns': 0,
            'api_error_status': 403,
            'result': 'Your organization does not have access to Claude',
        })
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=1,
                                duration_ms=100, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.api_error_status == 403
        assert agent.success is False

    def test_none_when_absent(self):
        """api_error_status is None when CLI JSON omits the field."""
        sub = SubprocessResult(stdout=_CLAUDE_VALID_JSON_STDOUT, stderr='',
                                returncode=0, duration_ms=100, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.api_error_status is None

    def test_none_on_empty_output(self):
        """api_error_status is None for the empty-output early return."""
        sub = SubprocessResult(stdout='', stderr='', returncode=1,
                                duration_ms=10, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.api_error_status is None

    def test_none_on_json_decode_error(self):
        """api_error_status is None for the text-output fallback path."""
        sub = SubprocessResult(stdout='not json', stderr='', returncode=0,
                                duration_ms=10, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.api_error_status is None


# ── caller-level timed_out propagation (characterization tests) ───────────────


@pytest.mark.asyncio
class TestClaudeCallerPropagatesTimedOut:
    """invoke_claude_agent must propagate timed_out=True from subprocess result."""

    async def test_claude_caller_propagates_timed_out(self, tmp_path):
        """invoke_claude_agent returns AgentResult with timed_out=True when subprocess timed out."""
        timed_result = SubprocessResult(stdout='', stderr='timeout', returncode=1,
                                         duration_ms=100, timed_out=True)
        agent = await invoke_claude_agent(
            prompt='hello', system_prompt='sys', cwd=tmp_path,
            model='claude-sonnet-4-5', timeout_seconds=30.0,
            runner=AsyncMock(return_value=timed_result),
        )
        assert agent.timed_out is True


class TestInvokeClaudeAgentForwardsStartupGraceSecs:
    """invoke_claude_agent must forward startup_grace_secs down to run_cli_subprocess."""

    async def test_invoke_claude_agent_forwards_startup_grace_secs(self, tmp_path):
        """startup_grace_secs passed to invoke_claude_agent reaches run_cli_subprocess.

        Fails today: invoke_claude_agent has no startup_grace_secs param → TypeError.
        After step-10 it is forwarded via _invoke_claude to run_cli_subprocess.
        """
        captured: dict = {}
        minimal_result = SubprocessResult(
            stdout='', stderr='', returncode=0, duration_ms=0,
        )

        async def capturing_run_subprocess(cmd, cwd, env, **kwargs):
            captured.update(kwargs)
            return minimal_result

        await invoke_claude_agent(
            prompt='x', system_prompt='s', cwd=tmp_path,
            startup_grace_secs=33.0,
            runner=capturing_run_subprocess,
        )

        assert captured['transcript'].startup_grace_secs == 33.0, (
            f'startup_grace_secs not forwarded to run_cli_subprocess; captured={captured!r}'
        )


class TestInvokeClaudeAgentForwardsProgressExtensionParams:
    """invoke_claude_agent must forward working_idle_secs/absolute_cap_secs to run_cli_subprocess.

    Task 2360 step-3 RED: fails until invoke_claude_agent (and _invoke_claude)
    grow these params and thread them through to run_cli_subprocess (step-4 GREEN).
    """

    async def test_invoke_claude_agent_forwards_working_idle_secs_and_absolute_cap_secs(self, tmp_path):
        """working_idle_secs/absolute_cap_secs passed to invoke_claude_agent reach run_cli_subprocess.

        Fails today: invoke_claude_agent has no such params → TypeError.
        """
        captured: dict = {}
        minimal_result = SubprocessResult(
            stdout='', stderr='', returncode=0, duration_ms=0,
        )

        async def capturing_run_subprocess(cmd, cwd, env, **kwargs):
            captured.update(kwargs)
            return minimal_result

        await invoke_claude_agent(
            prompt='x', system_prompt='s', cwd=tmp_path,
            working_idle_secs=1800.0,
            absolute_cap_secs=7200.0,
            runner=capturing_run_subprocess,
        )

        assert captured['transcript'].working_idle_secs == 1800.0, (
            f'working_idle_secs not forwarded to run_cli_subprocess; captured={captured!r}'
        )
        assert captured['transcript'].absolute_cap_secs == 7200.0, (
            f'absolute_cap_secs not forwarded to run_cli_subprocess; captured={captured!r}'
        )


def _make_gate(
    *,
    account_count: int = 2,
    before_invoke_tokens: str | list[str] = 'token-a',
    handle_cap_detected: bool = False,
    active_account_name: str = 'acct-a',
) -> MagicMock:
    """Factory for a gate mock used in TestHeuristicCapGating.

    Layers the heuristic-specific ``_handle_cap_detected`` attribute onto the
    canonical ``make_gate_mock()`` so the heuristic cap path can be exercised.
    """
    if isinstance(before_invoke_tokens, list):
        before_invoke = AsyncMock(side_effect=before_invoke_tokens)
    else:
        before_invoke = AsyncMock(return_value=before_invoke_tokens)
    gate = make_gate_mock(
        account_count=account_count,
        before_invoke=before_invoke,
        active_account_name=active_account_name,
    )
    gate._handle_cap_detected = MagicMock(return_value=handle_cap_detected)
    # Post-W4-ε, cli_invoke derives heuristic-cap attribution from
    # usage_gate.lease_is_current(slot.lease) (captured before slot.report()
    # runs), not from _handle_cap_detected's return value. Mirror the two so
    # the ``handle_cap_detected`` knob drives retry-gating either way — and so
    # _handle_cap_detected stays meaningful against the pre-rewrite path.
    gate.lease_is_current = MagicMock(return_value=handle_cap_detected)
    return gate


@pytest.mark.asyncio
class TestHeuristicCapGating:
    """Tests that the heuristic cap-detection path gates retry on
    _handle_cap_detected's return value."""

    async def test_heuristic_cap_no_retry_when_handle_returns_false(self):
        """Heuristic fires but _handle_cap_detected returns False → no retry."""
        gate = _make_gate()

        # Craft a result that triggers the heuristic: error, zero cost, instant
        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                return_value=heuristic_result,
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            # Previously tested with max_cap_retries=1; param removed in task-1401.
            # The fix should return without raising.
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='hi',
            )

        assert got.success is False
        mock_invoke.assert_called_once()
        mock_asyncio.sleep.assert_not_called()
        # confirm_account_ok is skipped when cap_marked=False (token unresolvable)
        gate.confirm_account_ok.assert_not_called()
        # on_agent_complete is also skipped — unattributed cap hits must not be
        # miscounted as legitimate zero-cost completions by downstream consumers.
        gate.on_agent_complete.assert_not_called()

    async def test_heuristic_cap_retries_when_handle_returns_true(self):
        """Heuristic fires and _handle_cap_detected returns True → retry happens."""
        gate = _make_gate(
            before_invoke_tokens=['token-a', 'token-b'],
            handle_cap_detected=True,
            active_account_name='acct-b',
        )

        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)
        ok_result = _make_result(success=True, cost_usd=0.5)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[heuristic_result, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.success is True
        assert mock_invoke.call_count == 2
        mock_asyncio.sleep.assert_called_once_with(_CAP_HIT_COOLDOWN_SECS)

    async def test_heuristic_cap_unresolved_token_logs_warning(self, caplog):
        """When _handle_cap_detected returns False, warning is logged."""
        gate = _make_gate()
        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                return_value=heuristic_result,
            ),
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            mock_asyncio.sleep = AsyncMock()
            await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert 'suspicious zero-cost instant exit' in caplog.text
        assert 'heuristic cap suspected but no account could be marked' in caplog.text
        assert 'token unresolved' in caplog.text

    async def test_heuristic_cap_false_does_not_increment_consecutive_hits(self):
        """_handle_cap_detected returning False never increments consecutive_cap_hits."""
        gate = _make_gate()
        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[heuristic_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            # Unlimited retries: if consecutive_cap_hits were incremented the loop
            # would never terminate (or exhaust side_effect).  The fix must exit
            # immediately without incrementing the counter.  Using side_effect
            # (finite list) means a spurious retry raises StopIteration instantly
            # rather than hanging — faster and more descriptive failure.
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='hi',
            )

        # invoke_claude_agent called exactly once — no retry loop entered
        mock_invoke.assert_called_once()
        mock_asyncio.sleep.assert_not_called()
        assert got.success is False

    async def test_unattributed_heuristic_cap_on_a_resume_is_returned(self):
        """cap_marked=False + resume_session_id → the attempt is returned, no retry, no sleep.

        The heuristic fires but _handle_cap_detected returns False (token
        unresolvable), so the attempt is treated as a normal failure.  It took
        a turn and carries no rejection marker, so it is not a resume rejection
        (task 5579): it is the terminal attempt, exactly as for a fresh call.
        """
        gate = _make_gate(before_invoke_tokens=['token-a', 'token-b'])

        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                return_value=heuristic_result,
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(
                gate, 'test-label',
                prompt='hi', resume_session_id='sess-123',
            )

        mock_invoke.assert_called_once()
        mock_asyncio.sleep.assert_not_called()
        assert got.success is False
        assert got.resume_fallbacks == 0

    async def test_heuristic_cap_exponential_backoff_on_consecutive_hits(self):
        """Two consecutive heuristic-True hits produce exponentially increasing cooldowns.

        With account_count=1, each hit increments full_cycles:
          hit 1 → full_cycles=0 → cooldown = _CAP_HIT_COOLDOWN_SECS * 2^0
          hit 2 → full_cycles=1 → cooldown = _CAP_HIT_COOLDOWN_SECS * 2^1
        This pins the counter-increment and backoff formula for the heuristic path.
        """
        gate = _make_gate(account_count=1, handle_cap_detected=True)

        heuristic_result = _make_result(success=False, cost_usd=0, turns=1, duration_ms=100)
        ok_result = _make_result(success=True, cost_usd=0.5)

        with (
            patch(
                'shared.cli_invoke.invoke_claude_agent',
                new_callable=AsyncMock,
                side_effect=[heuristic_result, heuristic_result, ok_result],
            ) as mock_invoke,
            patch('shared.cli_invoke.asyncio') as mock_asyncio,
        ):
            mock_asyncio.sleep = AsyncMock()
            got = await invoke_with_cap_retry(gate, 'test-label', prompt='hi')

        assert got.success is True
        assert mock_invoke.call_count == 3
        assert mock_asyncio.sleep.call_count == 2

        # Cooldown should double on the second hit
        first_cooldown = mock_asyncio.sleep.call_args_list[0][0][0]
        second_cooldown = mock_asyncio.sleep.call_args_list[1][0][0]
        assert first_cooldown == _CAP_HIT_COOLDOWN_SECS
        assert second_cooldown == _CAP_HIT_COOLDOWN_SECS * 2


@pytest.mark.asyncio
class TestInvokeWithCapRetryOutcomeRouting:
    """Pin invoke_with_cap_retry's auth/wedge/heuristic routing to a single
    classify_invocation call (task beta consumer-rewire, reify-3604 at the
    cli layer).

    Each test asserts both (1) the caller-visible routing behaviour is
    unchanged, and (2) the routing decision is actually driven by
    ``classify_invocation`` via a ``wraps=`` spy on
    ``shared.invocation_outcome.classify_invocation``. Assertion (2) is RED
    today — invoke_with_cap_retry does not call classify_invocation at all
    yet (auth/wedge/heuristic routing reads AgentResult fields directly, and
    the cap path delegates to ``slot.detect_cap_hit`` on a *mocked* gate here,
    which never touches the real classifier) — and turns GREEN once the
    consumer-rewire lands.
    """

    async def test_reify_3604_cli_local_error_not_treated_as_cap(self):
        """A zero-cost, <=1-turn, sub-5s failure whose stderr carries a
        NON_CAP_CLI_ERROR_MARKER classifies as CliLocalError and must NOT be
        treated as a cap hit: single invocation, no _handle_cap_detected
        call, no sleep, failed result returned verbatim.
        """
        gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=False))
        gate._handle_cap_detected = MagicMock(return_value=True)
        result = _make_result(
            success=False, cost_usd=0, turns=0, duration_ms=300,
            stderr='Error: is already in use foo bar',
        )
        with (
            patch('shared.cli_invoke.invoke_claude_agent', new_callable=AsyncMock,
                  return_value=result) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
            patch('shared.invocation_outcome.classify_invocation',
                  wraps=classify_invocation) as spy_classify,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        mock_invoke.assert_awaited_once()
        gate._handle_cap_detected.assert_not_called()
        mock_sleep.assert_not_awaited()
        assert got is result
        assert got.success is False
        assert spy_classify.called, (
            'invoke_with_cap_retry must classify the result via '
            'classify_invocation so CliLocalError precedence applies'
        )

    async def test_unresolvable_resume_session_not_treated_as_cap(self):
        """An unresolvable ``--resume`` must not mark a HEALTHY account CAPPED.

        Exactly the reify-3604 shape, third instance (after the ``ServerError``
        escape of 2026-07-29): a zero-cost, <=1-turn, sub-5s failure the CLI
        produced entirely LOCALLY — it resolves the session id against the
        on-disk transcript store and exits before contacting the API, so a usage
        cap can never be the cause.  Without a positive non-cap attribution the
        heuristic net takes its ``else`` branch and reports a SYNTHETIC cap hit,
        churning the account pool through compounding cooldowns for an error the
        API never saw.

        A genuine rejection exits in about 1s, inside the net's 5000 ms window
        (re-measured on CLI 2.1.314, task 5579).  The stderr string and its
        placement were first measured against Claude Code CLI 2.1.236 on
        2026-08-19.
        """
        gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=False))
        gate._handle_cap_detected = MagicMock(return_value=True)
        result = _make_result(
            success=False, cost_usd=0, turns=1, duration_ms=400,
            stderr=(
                'No conversation found with session ID: '
                '4aed993b-20c0-4b91-a8dd-60180e7db2e0'
            ),
        )
        with (
            patch('shared.cli_invoke.invoke_claude_agent', new_callable=AsyncMock,
                  return_value=result) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        mock_invoke.assert_awaited_once()
        gate._handle_cap_detected.assert_not_called()
        mock_sleep.assert_not_awaited()
        assert got is result

    async def test_auth_failure_401_403_routes_via_outcome(self):
        """A 401/403 result routes to _handle_auth_failure + failover,
        without sleeping (i.e. not counted as a cap hit).
        """
        gate = make_gate_mock(
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            active_account_name='acct-a',
        )
        gate._handle_auth_failure = MagicMock(return_value=True)
        auth_failed = _make_result(
            success=False, output='Unauthorized', api_error_status=403,
            cost_usd=0.0,
        )
        ok = _make_result(success=True, cost_usd=0.5)
        with (
            patch('shared.cli_invoke.invoke_claude_agent', new_callable=AsyncMock,
                  side_effect=[auth_failed, ok]) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
            patch('shared.invocation_outcome.classify_invocation',
                  wraps=classify_invocation) as spy_classify,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        assert got.success is True
        assert mock_invoke.await_count == 2
        gate._handle_auth_failure.assert_called_once()
        mock_sleep.assert_not_awaited()
        assert spy_classify.called, (
            'invoke_with_cap_retry must classify the result via '
            'classify_invocation so AuthFailed is derived from it'
        )

    async def test_zero_output_wedge_on_resume_clears_session(self):
        """A zero-output timed-out result on a caller-initiated resume clears
        the wedged resume_session_id and retries fresh with the original
        prompt.
        """
        gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=False))
        wedge = AgentResult(
            success=False, output='', cost_usd=0.0,
            duration_ms=300_000, turns=0, session_id='wedged-Y',
            timed_out=True, transcript_turns=0,
        )
        ok = _make_result(success=True, cost_usd=0.5)
        with (
            patch('shared.cli_invoke.invoke_claude_agent', new_callable=AsyncMock,
                  side_effect=[wedge, ok]) as mock_invoke,
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock),
            patch('shared.invocation_outcome.classify_invocation',
                  wraps=classify_invocation) as spy_classify,
        ):
            got = await invoke_with_cap_retry(
                gate, 'lbl', prompt='real-prompt', resume_session_id='wedged-Y',
            )

        assert got.success is True
        assert mock_invoke.await_count == 2
        second = mock_invoke.call_args_list[1]
        assert second.kwargs.get('resume_session_id') is None
        assert second.kwargs.get('prompt') == 'real-prompt'
        assert spy_classify.called, (
            'invoke_with_cap_retry must classify the result via '
            'classify_invocation so ZeroOutputWedge is derived from it'
        )


# ── run_cli_subprocess process-group fix ────────────────────────────────────────


@pytest.mark.asyncio
class TestRunSubprocessProcessGroup:
    """run_cli_subprocess must spawn subprocesses in their own process group."""

    async def test_run_subprocess_passes_start_new_session_true(self, tmp_path):
        """create_subprocess_exec is called with start_new_session=True.

        Failing test — run_cli_subprocess does not pass that kwarg yet.
        """
        captured_kwargs: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['echo', 'hi'], tmp_path, env={},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        assert captured_kwargs.get('start_new_session') is True


class TestClassifyAgentFailure:
    """Regression coverage for the classifier added to stop empty-output
    escalations from being indistinguishable from real tool crashes to the
    steward.  Ordering of rules matters: TIMED_OUT is checked before MAX_TURNS,
    and API_ERROR before EMPTY_OUTPUT."""

    def test_classify_agent_failure_success(self):
        """A successful result is classified as SUCCESS regardless of other signals."""
        result = AgentResult(success=True, output='done', subtype='success', turns=3)
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.SUCCESS
        # diagnostic still populated so upstream logging never loses signal
        assert 'turns=3' in cls.diagnostic_detail

    def test_classify_agent_failure_max_turns(self):
        """subtype=error_max_turns with empty output → MAX_TURNS."""
        result = AgentResult(
            success=False, output='', subtype='error_max_turns',
            turns=75, output_tokens=12345,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.MAX_TURNS
        assert '75 turns' in cls.summary
        assert 'output_tokens=12345' in cls.summary

    def test_classify_agent_failure_empty_output(self):
        """subtype=error_empty_output → EMPTY_OUTPUT (distinct from MAX_TURNS)."""
        result = AgentResult(
            success=False, output='', subtype='error_empty_output', turns=1,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.EMPTY_OUTPUT

    def test_classify_agent_failure_api_error(self):
        """api_error_status populated → API_ERROR with status in summary."""
        result = AgentResult(
            success=False, output='Overloaded', subtype='',
            api_error_status=529,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.API_ERROR
        assert '529' in cls.summary

    def test_classify_agent_failure_timed_out(self):
        """timed_out=True beats error subtypes — wall-clock kill dominates."""
        result = AgentResult(
            success=False, output='', subtype='error_max_turns',
            turns=50, duration_ms=1_800_000, timed_out=True,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.TIMED_OUT
        assert '1800000ms' in cls.summary

    def test_classify_agent_failure_timed_out_diagnostic_has_transcript_turns(self):
        """diagnostic_detail always includes a transcript_turns= line (task
        2360 fix #3) so the raw signal is never lost even when the summary
        wording changes."""
        result = AgentResult(
            success=False, output='', subtype='error_timeout_killed_with_progress',
            duration_ms=1_200_000, timed_out=True, transcript_turns=13,
        )
        cls = classify_agent_failure(result)
        assert 'transcript_turns=13' in cls.diagnostic_detail

    def test_classify_agent_failure_timed_out_with_progress_summary_is_truthful(self):
        """TIMED_OUT summary for a PRODUCTIVE timeout (transcript_turns>0)
        states the turn count and calls out that real work was done —
        truthful reporting instead of a fabricated 'no work done' (reify-4827).
        """
        result = AgentResult(
            success=False, output='', subtype='error_timeout_killed_with_progress',
            duration_ms=1_200_000, timed_out=True, transcript_turns=13,
        )
        cls = classify_agent_failure(result)
        assert '1200000ms' in cls.summary
        assert '13' in cls.summary
        assert 'transcript turns' in cls.summary
        assert 'productive' in cls.summary.lower()
        assert 'not a wedge' in cls.summary.lower()

    def test_classify_agent_failure_timed_out_zero_turns_summary_is_wedge(self):
        """TIMED_OUT summary with transcript_turns==0 uses wedge phrasing —
        distinct from the productive case, never claims productivity."""
        result = AgentResult(
            success=False, output='', subtype='error_empty_output',
            duration_ms=300_000, timed_out=True, transcript_turns=0,
        )
        cls = classify_agent_failure(result)
        assert '300000ms' in cls.summary
        assert 'wedge' in cls.summary.lower()
        assert 'productive' not in cls.summary.lower()

    def test_classify_agent_failure_timed_out_none_turns_summary_is_wedge(self):
        """TIMED_OUT summary with transcript_turns=None (transcript unreadable)
        also uses wedge phrasing — conservative degrade, never fabricates
        'productive' without evidence."""
        result = AgentResult(
            success=False, output='', subtype='error_empty_output',
            duration_ms=300_000, timed_out=True, transcript_turns=None,
        )
        cls = classify_agent_failure(result)
        assert '300000ms' in cls.summary
        assert 'wedge' in cls.summary.lower()
        assert 'productive' not in cls.summary.lower()

    def test_timed_out_zero_turns_summary_does_not_claim_the_count_is_unknown(self):
        result = AgentResult(
            success=False, output='', duration_ms=300_000, timed_out=True, transcript_turns=0,
        )
        summary = classify_agent_failure(result).summary
        assert 'no transcript turns' in summary
        assert 'unknown' not in summary

    def test_timed_out_unreadable_transcript_summary_says_the_count_is_unknown(self):
        result = AgentResult(
            success=False, output='', duration_ms=300_000, timed_out=True, transcript_turns=None,
        )
        summary = classify_agent_failure(result).summary
        assert 'unreadable' in summary
        assert 'unknown' in summary
        assert 'wedge' in summary
        assert 'productive' not in summary

    def test_killed_run_proc_tree_reaches_the_diagnostic_detail_verbatim(self):
        proc_tree = 'PID PPID S WCHAN COMM CMDLINE\n123 1 S ep_poll claude claude --print'
        result = AgentResult(
            success=False, output='', duration_ms=120_000, timed_out=True,
            transcript_turns=0, proc_tree=proc_tree,
        )
        detail = classify_agent_failure(result).diagnostic_detail
        assert f'proc_tree:\n{proc_tree}' in detail

    def test_no_proc_tree_line_without_a_snapshot(self):
        result = AgentResult(success=False, output='', subtype='error_empty_output', proc_tree='')
        assert 'proc_tree' not in classify_agent_failure(result).diagnostic_detail

    def test_oversized_proc_tree_is_head_capped_with_a_truncation_marker(self):
        cap = 4000
        dropped = 1234
        proc_tree = 'PID PPID S WCHAN COMM CMDLINE\n' + 'x' * (cap + dropped - 30)
        assert len(proc_tree) == cap + dropped
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=0, proc_tree=proc_tree,
        )
        detail = classify_agent_failure(result).diagnostic_detail
        assert f'proc_tree:\n{proc_tree[:cap]}\n' in detail
        assert proc_tree[: cap + 1] not in detail
        assert f'[proc_tree truncated: {dropped} more chars]' in detail


class TestClassifyAgentFailureOutcomeProjection:
    """Pin the DD-3 projection: classify_agent_failure derives its verdict
    from a single classify_invocation call (task beta consumer-rewire), while
    preserving every branch InvocationOutcome does not model.

    The ``spy_classify.called`` assertions are RED today — classify_agent_failure
    does not call classify_invocation at all yet — and turn GREEN once step-8's
    re-derivation lands. The plain ``kind is`` assertions are contract locks:
    they already hold today and must keep holding after the derivation change
    — in particular, guarding against the API_ERROR branch being wrongly
    narrowed to AuthFailed-only, since classify_invocation's AuthFailed only
    covers {401, 403}, never 429/5xx.
    """

    def test_success_consistent_with_ok_outcome(self):
        """result.success=True (classify_invocation -> OK) => kind SUCCESS,
        and the verdict is actually derived via classify_invocation."""
        result = AgentResult(success=True, output='done', subtype='success', turns=3)
        with patch('shared.invocation_outcome.classify_invocation',
                   wraps=classify_invocation) as spy_classify:
            cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.SUCCESS
        assert spy_classify.called, (
            'classify_agent_failure must derive SUCCESS via classify_invocation (OK)'
        )

    @pytest.mark.parametrize('status', [401, 403])
    def test_401_403_consistent_with_auth_failed_outcome(self, status):
        """api_error_status in {401, 403} (classify_invocation -> AuthFailed)
        => kind API_ERROR, and the verdict is actually derived via
        classify_invocation."""
        result = AgentResult(
            success=False, output='Unauthorized', subtype='', api_error_status=status,
        )
        with patch('shared.invocation_outcome.classify_invocation',
                   wraps=classify_invocation) as spy_classify:
            cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.API_ERROR
        assert spy_classify.called, (
            'classify_agent_failure must derive API_ERROR via classify_invocation (AuthFailed)'
        )

    def test_non_4xx_api_error_status_still_api_error(self):
        """A non-401/403 api_error_status (e.g. 500 — classify_invocation does
        NOT tag this AuthFailed) must still classify as API_ERROR: this rule
        is an AgentResult-field read InvocationOutcome does not model, and
        must survive the derivation change as a superset of AuthFailed."""
        result = AgentResult(
            success=False, output='Internal error', subtype='', api_error_status=500,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.API_ERROR

    def test_max_turns_preserved(self):
        """subtype=='error_max_turns' => MAX_TURNS — not modelled by
        InvocationOutcome, must be preserved as a direct AgentResult-field read."""
        result = AgentResult(
            success=False, output='', subtype='error_max_turns',
            turns=75, output_tokens=12345,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.MAX_TURNS

    def test_empty_output_preserved(self):
        """subtype=='error_empty_output' => EMPTY_OUTPUT — not modelled by
        InvocationOutcome, must be preserved as a direct AgentResult-field read."""
        result = AgentResult(
            success=False, output='', subtype='error_empty_output', turns=1,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.EMPTY_OUTPUT

    def test_schema_salvaged_preserved(self):
        """schema_salvaged=True => STRUCTURAL — not modelled by
        InvocationOutcome, must be preserved as a direct AgentResult-field read."""
        result = AgentResult(
            success=False, output='', subtype='', schema_salvaged=True,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.STRUCTURAL

    def test_timed_out_preserved(self):
        """timed_out=True => TIMED_OUT — not modelled by InvocationOutcome,
        must be preserved as a direct AgentResult-field read (and still beats
        subtype-based rules, per the existing rule order)."""
        result = AgentResult(
            success=False, output='', subtype='error_max_turns',
            turns=50, duration_ms=1_800_000, timed_out=True,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.TIMED_OUT


class TestBudgetExhaustedSubtype:
    """The CLI wire value every package compares a budget abort against."""

    def test_is_the_claude_cli_wire_value(self):
        assert BUDGET_EXHAUSTED_SUBTYPE == 'error_max_budget_usd'


class TestClassifyAgentFailureBudget:
    """A run ended by the CLI's own ``--max-budget-usd`` ceiling classifies
    BUDGET, ranked like MAX_TURNS: below the wall-clock rule, above every
    status heuristic, because a budget abort proves the API accepted the
    request and billed real tokens."""

    def test_kind_value_is_the_census_token(self):
        assert AgentFailureKind.BUDGET == 'budget'

    def test_budget_abort_classifies_budget(self):
        result = AgentResult(
            success=False, output='', subtype=BUDGET_EXHAUSTED_SUBTYPE,
            turns=40, cost_usd=5.01,
        )
        cls = classify_agent_failure(result)
        assert cls.kind is AgentFailureKind.BUDGET
        assert '5.01' in cls.summary
        assert '40' in cls.summary
        assert not cls.summary.startswith('agent API error: HTTP')
        assert 'no specific failure signal' not in cls.summary

    def test_success_still_short_circuits(self):
        result = AgentResult(
            success=True, output='done', subtype=BUDGET_EXHAUSTED_SUBTYPE,
            turns=40, cost_usd=5.01,
        )
        assert classify_agent_failure(result).kind is AgentFailureKind.SUCCESS

    def test_timed_out_outranks_budget(self):
        result = AgentResult(
            success=False, output='', subtype=BUDGET_EXHAUSTED_SUBTYPE,
            timed_out=True, duration_ms=600_000, transcript_turns=0,
        )
        assert classify_agent_failure(result).kind is AgentFailureKind.TIMED_OUT

    def test_budget_outranks_404_model_not_found(self):
        result = AgentResult(
            success=False, output='', subtype=BUDGET_EXHAUSTED_SUBTYPE,
            cost_usd=1.0, api_error_status=404,
        )
        assert classify_agent_failure(result).kind is AgentFailureKind.BUDGET

    @pytest.mark.parametrize('status', [401, 429])
    def test_budget_outranks_non_5xx_api_error_status(self, status):
        result = AgentResult(
            success=False, output='', subtype=BUDGET_EXHAUSTED_SUBTYPE,
            cost_usd=1.0, api_error_status=status,
        )
        assert classify_agent_failure(result).kind is AgentFailureKind.BUDGET

    def test_agrees_with_classify_cap_kill(self):
        result = AgentResult(
            success=False, output='', subtype=BUDGET_EXHAUSTED_SUBTYPE, cost_usd=1.0,
        )
        assert classify_cap_kill(result, budget_usd=None, max_turns=None) is CapReason.BUDGET
        assert classify_agent_failure(result).kind is AgentFailureKind.BUDGET


class TestBuildFailureMessage:
    """Tests for the build_failure_message formatting helper."""

    def test_build_failure_message_delegates_to_classifier(self):
        """Wrapper prepends '{label} failed: ' and joins classifier summary + diagnostic_detail
        with '\\n' — the classifier's literal output is tested in TestClassifyAgentFailure."""
        result = AgentResult(
            success=False, output='', subtype='error_max_turns', turns=75,
        )
        cls = classify_agent_failure(result)
        msg = build_failure_message('Claude CLI agent', result)
        assert msg == f'Claude CLI agent failed: {cls.summary}\n{cls.diagnostic_detail}'

    def test_build_failure_message_label_is_prefix(self):
        """The label argument is preserved verbatim before ' failed: '."""
        result = AgentResult(success=False, output='', subtype='error_unexpected')
        for label in ('Reconciliation agent (claude-opus-4)', 'arbitrary-label-123'):
            msg = build_failure_message(label, result)
            assert msg.startswith(f'{label} failed: '), (
                f'Expected message to start with {label!r} + " failed: ", got {msg[:100]!r}'
            )


# ---------------------------------------------------------------------------
# Periodic cap_wait log
# ---------------------------------------------------------------------------

_PERIODIC_SLEEP_PATCH = 'shared.cli_invoke.asyncio.sleep'
_PERIODIC_INVOKE_PATCH = 'shared.cli_invoke.invoke_claude_agent'


@pytest.mark.asyncio
class TestCapWaitPeriodicLog:
    """Periodic structured cap_wait JSON line emitted during exact-detect cap-hit waits.

    Verifies: JSON structure and keys, task_id field, soonest_open_at (from
    UsageGate.soonest_resets_at), and ~10-min throttling (600 s window).
    RED until step-8 adds the logging logic.
    """

    def _exact_hit_gate(self, hits: int, *, soonest_resets_at=None) -> MagicMock:
        """Gate mock: detect_cap_hit=True for *hits* calls, then False (success)."""
        gate = make_gate_mock(
            detect_cap_hit=MagicMock(side_effect=[True] * hits + [False]),
        )
        gate.soonest_resets_at = soonest_resets_at
        return gate

    async def test_cap_wait_json_line_emitted_on_first_hit(self, caplog):
        """First exact-detect cap hit emits a cap_wait JSON line at WARNING level."""
        gate = self._exact_hit_gate(hits=1)

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'my-task', prompt='hi', cap_wait_sanity_secs=None)

        cap_wait_lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert cap_wait_lines, f'Expected cap_wait log line; got messages: {caplog.messages}'
        data = json.loads(cap_wait_lines[0])
        assert data['event'] == 'cap_wait'
        assert 'label' in data
        assert 'elapsed_s' in data
        assert 'soonest_open_at' in data
        assert 'next_probe_in_s' in data

    async def test_cap_wait_label_matches_label_arg(self, caplog):
        """'label' in the cap_wait line equals the label argument to invoke_with_cap_retry."""
        gate = self._exact_hit_gate(hits=1)
        label = 'task-99-architect'

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, label, prompt='hi', cap_wait_sanity_secs=None)

        lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert lines
        assert json.loads(lines[0])['label'] == label

    async def test_cap_wait_soonest_open_at_is_iso_of_gate_resets_at(self, caplog):
        """soonest_open_at is the ISO-8601 string of gate.soonest_resets_at when known."""
        reset_dt = datetime(2025, 6, 1, 8, 0, 0, tzinfo=UTC)
        gate = self._exact_hit_gate(hits=1, soonest_resets_at=reset_dt)

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'task-x', prompt='hi', cap_wait_sanity_secs=None)

        lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert lines
        assert json.loads(lines[0])['soonest_open_at'] == reset_dt.isoformat()

    async def test_cap_wait_soonest_open_at_null_when_unknown(self, caplog):
        """soonest_open_at is null in the JSON when gate.soonest_resets_at is None."""
        gate = self._exact_hit_gate(hits=1, soonest_resets_at=None)

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'task-x', prompt='hi', cap_wait_sanity_secs=None)

        lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert lines
        assert json.loads(lines[0])['soonest_open_at'] is None

    async def test_cap_wait_throttled_single_log_within_600s(self, caplog):
        """Three consecutive cap hits within a <600 s window emit exactly ONE log line."""
        gate = self._exact_hit_gate(hits=3)

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] * 3 + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            # All monotonic calls return 0.0 — time never advances, throttle stays active
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'task', prompt='hi', cap_wait_sanity_secs=None)

        lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert len(lines) == 1, (
            f'Expected exactly 1 cap_wait log within 600 s window, got {len(lines)}: {lines}'
        )

    async def test_cap_wait_second_log_after_600s(self, caplog):
        """A second cap_wait log is emitted after >=600 s have elapsed since the first."""
        gate = self._exact_hit_gate(hits=3)

        # Monotonic sequence: one time.monotonic() call per cap-hit iteration
        #   call 1: retry_start = 0.0
        #   call 2: hit-1 now = 0.0   → log emitted (last=0.0)
        #   call 3: hit-2 now = 300.0 → 300−0=300 < 600 → throttled
        #   call 4: hit-3 now = 700.0 → 700−0=700 >= 600 → log emitted
        monotonic_vals = itertools.chain(
            [0.0, 0.0, 300.0, 700.0],
            itertools.repeat(700.0),
        )

        with (
            patch(_PERIODIC_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[_make_cap_result()] * 3 + [_make_result()]),
            patch(_PERIODIC_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_vals),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'task', prompt='hi', cap_wait_sanity_secs=None)

        lines = [msg for msg in caplog.messages if '"event"' in msg and 'cap_wait' in msg]
        assert len(lines) == 2, (
            f'Expected 2 cap_wait logs (first at t=0, second after t=700), '
            f'got {len(lines)}: {lines}'
        )


# ── StructuredOutput schema tool must never be blocked (CLI 2.1.168) ───────
#
# CLI 2.1.168 delivers --json-schema structured output through a synthetic tool
# named ``StructuredOutput``.  A ``disallowed_tools=['*']`` wildcard (used by the
# pure-classifier curator/recon callers) would also deny that tool, so every
# structured answer would be permission-denied → error_max_structured_output_retries.
# When an ``output_schema`` is set, the ``'*'`` is replaced by ``--tools ''``,
# the registry filter that leaves only StructuredOutput.


def _capture_cmd_exec(captured_cmd):
    """Fake ``create_subprocess_exec`` that records argv and returns a success."""

    async def fake_exec(*args, **kwargs):
        captured_cmd.extend(args)
        proc = MagicMock()
        proc.communicate = AsyncMock(return_value=(
            _successful_json_output().encode(),
            b'',
        ))
        proc.returncode = 0
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        return proc

    return fake_exec


def _disallowed_segment(cmd):
    """Return the value list rendered after ``--disallowed-tools`` (up to the
    next ``--flag``)."""
    assert '--disallowed-tools' in cmd, f'no --disallowed-tools in {cmd}'
    idx = cmd.index('--disallowed-tools')
    seg = []
    for arg in cmd[idx + 1:]:
        if isinstance(arg, str) and arg.startswith('--'):
            break
        seg.append(arg)
    return seg


@pytest.mark.asyncio
class TestSchemaToolNotDisallowed:
    """With an output schema, the ``'*'`` deny wildcard becomes ``--tools ''``;
    without one, it is preserved verbatim.
    """

    _SCHEMA = {
        'type': 'object',
        'properties': {'answer': {'type': 'string'}},
        'required': ['answer'],
        'additionalProperties': False,
    }

    async def test_wildcard_with_schema_emits_empty_tools_registry(self, tmp_path):
        captured_cmd = []
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                   side_effect=_capture_cmd_exec(captured_cmd)):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path,
                disallowed_tools=['*'], output_schema=self._SCHEMA,
            )
        assert captured_cmd[captured_cmd.index('--tools') + 1] == ''
        assert '--disallowed-tools' not in captured_cmd
        assert '*' not in captured_cmd
        assert 'StructuredOutput' not in captured_cmd
        assert '--json-schema' in captured_cmd

    async def test_available_tools_is_forwarded_as_the_registry_filter(self, tmp_path):
        captured_cmd = []
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                   side_effect=_capture_cmd_exec(captured_cmd)):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path,
                available_tools=['Read', 'Grep', 'Glob'], output_schema=self._SCHEMA,
            )
        assert captured_cmd[captured_cmd.index('--tools') + 1] == 'Read,Grep,Glob'
        assert '--json-schema' in captured_cmd

    async def test_setting_sources_is_forwarded(self, tmp_path):
        captured_cmd = []
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                   side_effect=_capture_cmd_exec(captured_cmd)):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path,
                available_tools=['Read'], output_schema=self._SCHEMA, setting_sources=[],
            )
        assert captured_cmd[captured_cmd.index('--setting-sources') + 1] == ''

    async def test_wildcard_without_schema_is_preserved(self, tmp_path):
        """judge.py case: ['*'] with no output_schema must keep blocking all tools."""
        captured_cmd = []
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                   side_effect=_capture_cmd_exec(captured_cmd)):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path,
                disallowed_tools=['*'], output_schema=None,
            )
        seg = _disallowed_segment(captured_cmd)
        assert seg == ['*']
        assert '--json-schema' not in captured_cmd

    async def test_specific_list_with_schema_passes_through(self, tmp_path):
        """A specific deny-list (no '*') is rendered unchanged even with a schema."""
        captured_cmd = []
        with patch('shared.cli_invoke.asyncio.create_subprocess_exec',
                   side_effect=_capture_cmd_exec(captured_cmd)):
            await invoke_claude_agent(
                prompt='hi', system_prompt='sys', cwd=tmp_path,
                disallowed_tools=['Bash', 'Read'], output_schema=self._SCHEMA,
            )
        seg = _disallowed_segment(captured_cmd)
        assert seg == ['Bash', 'Read']


class TestSchemaToolDenied:
    """Detect the schema-tool-denied signature (CLI tool-exclusion semantics
    changed again): ``is_error`` with no structured payload and a
    ``StructuredOutput`` permission denial.  This is NOT salvaged to success —
    it sets ``schema_tool_denied`` so the curator can raise a loud escalation.
    """

    def _denied_result(self, denials):
        data = {
            'subtype': 'error_max_structured_output_retries',
            'is_error': True,
            'structured_output': None,
            'permission_denials': denials,
            'result': 'tool denied',
            'cost_usd': 0.0,
            'num_turns': 4,
        }
        return _make_subprocess_result(stdout=json.dumps(data), returncode=1)

    def test_structuredoutput_denial_sets_flag_not_salvaged(self):
        result = self._denied_result([
            {'tool_name': 'StructuredOutput',
             'tool_input': {'action': 'drop', 'justification': 'x'}},
        ])
        parsed = parse_claude_output(result)
        assert parsed.success is False  # explicitly NOT salvaged to success
        assert parsed.schema_tool_denied is True

    def test_non_schema_denial_does_not_set_flag(self):
        result = self._denied_result([
            {'tool_name': 'Bash', 'tool_input': {'command': 'ls'}},
        ])
        parsed = parse_claude_output(result)
        assert parsed.success is False
        assert parsed.schema_tool_denied is False


# ── run_cli_subprocess proc_tree capture on timeout ──────────────────────────────


@pytest.mark.asyncio
class TestRunSubprocessProcTree:
    """run_cli_subprocess captures a process-group snapshot in proc_tree on timeout.

    Fails RED because SubprocessResult has no proc_tree field and
    snapshot_process_group is not yet called in the timeout handler.
    """

    @pytest.mark.timeout(15)
    async def test_proc_tree_populated_on_real_timeout(self, tmp_path):
        """A real hanging child's process group is snapshotted in proc_tree on timeout.

        Drives run_cli_subprocess with 'sleep 30' and a short timeout_seconds.
        Asserts result.timed_out=True AND result.proc_tree is non-empty and
        references the sleep child (by comm name 'sleep' appearing in the snapshot).
        """
        result = await run_cli_subprocess(
            ['sleep', '30'], cwd=tmp_path, env=dict(os.environ),
            backend='claude', model='opus', timeout_seconds=0.3,
            transcript=TranscriptWatch(),
        )
        assert result.timed_out is True
        # proc_tree must exist as a field and be non-empty
        assert result.proc_tree, (
            f'Expected non-empty proc_tree in SubprocessResult, got: {result.proc_tree!r}'
        )
        # The snapshot should reference the sleep child
        assert 'sleep' in result.proc_tree, (
            f'Expected "sleep" in proc_tree, got: {result.proc_tree!r}'
        )


# ── parse_claude_output proc_tree propagation ────────────────────────────────


class TestParseClaudeOutputProcTree:
    """parse_claude_output propagates proc_tree from SubprocessResult onto AgentResult.

    Fails RED because neither SubprocessResult nor AgentResult has a proc_tree
    field yet.
    """

    @pytest.mark.parametrize('stdout,returncode', [
        ('', 1),
        ('not-json', 1),
        (_CLAUDE_VALID_JSON_STDOUT, 0),
    ], ids=['empty_stdout', 'json_decode_error', 'normal_parse'])
    def test_proc_tree_propagated_on_all_parse_paths(self, stdout, returncode):
        """proc_tree is copied to AgentResult on every parse_claude_output return path."""
        tree = 'snapshot_process_group(55555): 1 process(es) in group:\n  pid=55555 ppid=1 state=S wchan=hrtimer_nanosleep comm=sleep\n'
        sub = SubprocessResult(
            stdout=stdout, stderr='', returncode=returncode,
            duration_ms=100, timed_out=True, proc_tree=tree,
        )
        agent = parse_claude_output(sub)
        assert agent.proc_tree == tree, (
            f'Expected proc_tree to be propagated, got: {agent.proc_tree!r}'
        )

    def test_proc_tree_defaults_empty_when_not_set(self):
        """proc_tree is empty string by default (no proc_tree on SubprocessResult)."""
        sub = SubprocessResult(stdout='', stderr='', returncode=1,
                                duration_ms=10, timed_out=False)
        agent = parse_claude_output(sub)
        assert agent.proc_tree == ''


class TestIsZeroOutputTimeout:
    """Unit tests for the is_zero_output_timeout() predicate.

    This predicate captures the fresh-invocation wedge condition first observed
    in reify-4429 (2026-06-11): the CLI subprocess hangs for the full
    invocation_timeout producing zero output.  The same three-field condition
    is used by the task-1532 resume-variant wedge guard
    (invoke_with_cap_retry:644-648).
    """

    def _zero_output_result(self) -> AgentResult:
        """Build a canonical zero-output timed-out AgentResult."""
        return AgentResult(
            success=False,
            output='Agent produced no output',
            timed_out=True,
            turns=0,
            cost_usd=0.0,
            duration_ms=1_200_000,
        )

    def test_true_for_canonical_zero_output_timeout(self):
        """timed_out=True, turns=0, cost_usd=0.0 → True."""
        result = self._zero_output_result()
        assert is_zero_output_timeout(result) is True

    def test_false_when_not_timed_out(self):
        """timed_out=False makes it a normal (non-wedged) result."""
        result = self._zero_output_result()
        result.timed_out = False
        assert is_zero_output_timeout(result) is False

    def test_false_when_turns_nonzero(self):
        """turns>0 means the CLI did real agentic work — not a zero-output wedge."""
        result = self._zero_output_result()
        result.turns = 1
        assert is_zero_output_timeout(result) is False

    def test_false_when_cost_nonzero(self):
        """cost_usd>0.0 means tokens were consumed — not a zero-output wedge."""
        result = self._zero_output_result()
        result.cost_usd = 0.01
        assert is_zero_output_timeout(result) is False

    def test_false_for_successful_result(self):
        """A successful result is definitionally not a zero-output wedge."""
        result = AgentResult(
            success=True,
            output='Done!',
            timed_out=False,
            turns=5,
            cost_usd=0.25,
        )
        assert is_zero_output_timeout(result) is False

    # ── transcript_turns-driven cases (task 1778) ─────────────────────────────

    def test_transcript_turns_zero_is_true(self):
        """timed_out=True, transcript_turns=0 → True (transcript says no work)."""
        result = AgentResult(
            success=False, output='', timed_out=True,
            turns=0, cost_usd=0.0, transcript_turns=0,
        )
        assert is_zero_output_timeout(result) is True

    def test_transcript_turns_nonzero_beats_legacy_zero_defaults(self):
        """timed_out=True, transcript_turns=5, turns=0, cost_usd=0.0 → False.

        transcript_turns authoritative: work was done even though legacy
        fields show zero (reify-4415 case: 43 assistant turns, 0 JSON output).
        """
        result = AgentResult(
            success=False, output='', timed_out=True,
            turns=0, cost_usd=0.0, transcript_turns=5,
        )
        assert is_zero_output_timeout(result) is False

    def test_transcript_turns_none_legacy_fallback_zero(self):
        """timed_out=True, transcript_turns=None, turns=0, cost_usd=0.0 → True (legacy fallback)."""
        result = AgentResult(
            success=False, output='', timed_out=True,
            turns=0, cost_usd=0.0, transcript_turns=None,
        )
        assert is_zero_output_timeout(result) is True

    def test_transcript_turns_none_legacy_fallback_nonzero_turns(self):
        """timed_out=True, transcript_turns=None, turns=3 → False (legacy: turns>0)."""
        result = AgentResult(
            success=False, output='', timed_out=True,
            turns=3, cost_usd=0.0, transcript_turns=None,
        )
        assert is_zero_output_timeout(result) is False

    def test_transcript_turns_none_legacy_fallback_nonzero_cost(self):
        """timed_out=True, transcript_turns=None, cost_usd=0.01 → False (legacy: cost>0)."""
        result = AgentResult(
            success=False, output='', timed_out=True,
            turns=0, cost_usd=0.01, transcript_turns=None,
        )
        assert is_zero_output_timeout(result) is False

    def test_not_timed_out_transcript_zero(self):
        """timed_out=False, transcript_turns=0 → False (not a timeout at all)."""
        result = AgentResult(
            success=True, output='done', timed_out=False,
            turns=0, cost_usd=0.0, transcript_turns=0,
        )
        assert is_zero_output_timeout(result) is False


class TestIsTimedOutWithProgress:
    """Tests for is_timed_out_with_progress() and mutual-exclusivity invariant.

    Mutual-exclusivity invariant: when timed_out=True and transcript_turns is
    not None, exactly one of {is_zero_output_timeout, is_timed_out_with_progress}
    is True.
    """

    def test_timed_out_with_nonzero_turns_is_true(self):
        """timed_out=True, transcript_turns=5 → True."""
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=5,
        )
        assert is_timed_out_with_progress(result) is True

    def test_timed_out_with_zero_turns_is_false(self):
        """timed_out=True, transcript_turns=0 → False (no progress)."""
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=0,
        )
        assert is_timed_out_with_progress(result) is False

    def test_timed_out_with_none_turns_is_false(self):
        """timed_out=True, transcript_turns=None → False (transcript unknown)."""
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=None,
        )
        assert is_timed_out_with_progress(result) is False

    def test_not_timed_out_with_nonzero_turns_is_false(self):
        """timed_out=False, transcript_turns=5 → False (not a timeout)."""
        result = AgentResult(
            success=True, output='done', timed_out=False, transcript_turns=5,
        )
        assert is_timed_out_with_progress(result) is False

    def test_mutual_exclusivity_zero_turns(self):
        """timed_out=True, transcript_turns=0: exactly zero_output=True, progress=False."""
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=0,
        )
        zero = is_zero_output_timeout(result)
        progress = is_timed_out_with_progress(result)
        assert zero is True and progress is False
        assert zero != progress  # mutually exclusive

    def test_mutual_exclusivity_nonzero_turns(self):
        """timed_out=True, transcript_turns=5: exactly zero_output=False, progress=True."""
        result = AgentResult(
            success=False, output='', timed_out=True, transcript_turns=5,
        )
        zero = is_zero_output_timeout(result)
        progress = is_timed_out_with_progress(result)
        assert zero is False and progress is True
        assert zero != progress  # mutually exclusive


# ── _cpu_priority_prefix helper ───────────────────────────────────────────────


class TestCpuPriorityPrefix:
    """Unit tests for _cpu_priority_prefix(env) helper in cli_invoke."""

    def test_returns_nice_prefix_for_valid_nice_10(self):
        """env with DF_AGENT_CPU_NICE='10' returns ['nice', '-n', '10']."""
        env = {'DF_AGENT_CPU_NICE': '10'}
        assert _cpu_priority_prefix(env) == ['nice', '-n', '10']

    def test_returns_nice_prefix_for_nice_1(self):
        """DF_AGENT_CPU_NICE='1' (minimum valid) returns ['nice', '-n', '1']."""
        env = {'DF_AGENT_CPU_NICE': '1'}
        assert _cpu_priority_prefix(env) == ['nice', '-n', '1']

    def test_returns_nice_prefix_for_nice_19(self):
        """DF_AGENT_CPU_NICE='19' (maximum valid) returns ['nice', '-n', '19']."""
        env = {'DF_AGENT_CPU_NICE': '19'}
        assert _cpu_priority_prefix(env) == ['nice', '-n', '19']

    def test_returns_empty_for_absent_key(self):
        """Empty dict (key absent) → []."""
        assert _cpu_priority_prefix({}) == []

    def test_returns_empty_for_empty_string(self):
        """DF_AGENT_CPU_NICE='' (empty string) → []."""
        env = {'DF_AGENT_CPU_NICE': ''}
        assert _cpu_priority_prefix(env) == []

    def test_returns_empty_for_zero(self):
        """DF_AGENT_CPU_NICE='0' (not de-prioritizing) → []."""
        env = {'DF_AGENT_CPU_NICE': '0'}
        assert _cpu_priority_prefix(env) == []

    def test_returns_empty_for_negative(self):
        """DF_AGENT_CPU_NICE='-3' (needs privilege) → []."""
        env = {'DF_AGENT_CPU_NICE': '-3'}
        assert _cpu_priority_prefix(env) == []

    def test_returns_empty_for_garbage(self):
        """DF_AGENT_CPU_NICE='garbage' (malformed) → []."""
        env = {'DF_AGENT_CPU_NICE': 'garbage'}
        assert _cpu_priority_prefix(env) == []

    def test_pops_df_agent_cpu_nice_from_env(self):
        """_cpu_priority_prefix pops DF_AGENT_CPU_NICE from the env dict."""
        env = {'DF_AGENT_CPU_NICE': '10', 'OTHER': 'val'}
        _cpu_priority_prefix(env)
        assert 'DF_AGENT_CPU_NICE' not in env
        assert env.get('OTHER') == 'val'  # other keys untouched

    def test_pops_key_even_when_returning_empty(self):
        """DF_AGENT_CPU_NICE='0' is popped (returns []) — key is still removed."""
        env = {'DF_AGENT_CPU_NICE': '0'}
        _cpu_priority_prefix(env)
        assert 'DF_AGENT_CPU_NICE' not in env

    def test_nice_binary_absent_returns_empty(self):
        """Returns [] when nice is not on PATH — degrades to no-renice, never fails spawn."""
        env = {'DF_AGENT_CPU_NICE': '10'}
        with patch('shared.cli_invoke.shutil.which', return_value=None):
            result = _cpu_priority_prefix(env)
        assert result == []
        # Key is still popped so a nested invocation won't try again.
        assert 'DF_AGENT_CPU_NICE' not in env


@pytest.mark.asyncio
class TestRunSubprocessCpuPriorityPrefix:
    """Integration: run_cli_subprocess prepends nice prefix when DF_AGENT_CPU_NICE is set."""

    async def test_nice_prefix_prepended_to_argv(self, tmp_path):
        """run_cli_subprocess spawns ['nice', '-n', '10', 'claude', '--x'] when DF_AGENT_CPU_NICE='10'."""
        captured_args = []
        captured_kwargs: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_args.extend(args)
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['claude', '--x'], tmp_path, env={'DF_AGENT_CPU_NICE': '10'},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        assert captured_args[:3] == ['nice', '-n', '10'], f'Expected nice prefix; got {captured_args[:3]}'
        assert captured_args[3:5] == ['claude', '--x']
        # DF_AGENT_CPU_NICE must be stripped from the env so it does not leak
        # to the child and cannot double-renice nested invocations.
        assert 'DF_AGENT_CPU_NICE' not in captured_kwargs.get('env', {}), (
            'DF_AGENT_CPU_NICE leaked into the subprocess env'
        )

    async def test_no_prefix_without_df_agent_cpu_nice(self, tmp_path):
        """run_cli_subprocess spawns ['claude', '--x'] exactly when env has no DF_AGENT_CPU_NICE."""
        captured_args = []

        async def fake_exec(*args, **kwargs):
            captured_args.extend(args)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['claude', '--x'], tmp_path, env={},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        assert captured_args == ['claude', '--x'], f'Expected bare argv; got {captured_args}'


@pytest.mark.asyncio
class TestRunSubprocessCpuGovernPrefix:
    """Integration: run_cli_subprocess prepends govern prefix when DF_AGENT_CPU_GOVERN is set."""

    async def test_govern_prefix_prepended_to_argv(self, tmp_path):
        """run_cli_subprocess spawns [<exec>, '--role', 'task', '--', 'claude', '--x'] with govern env."""
        exec_file = tmp_path / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\nexec "$@"\n')
        exec_file.chmod(0o755)

        captured_args = []
        captured_kwargs: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_args.extend(args)
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['claude', '--x'], tmp_path, env={'DF_AGENT_CPU_GOVERN': str(exec_file)},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        assert captured_args[:4] == [str(exec_file), '--role', 'task', '--'], (
            f'Expected govern prefix; got {captured_args[:4]}'
        )
        assert captured_args[4:6] == ['claude', '--x']
        assert 'DF_AGENT_CPU_GOVERN' not in captured_kwargs.get('env', {}), (
            'DF_AGENT_CPU_GOVERN leaked into the subprocess env'
        )

    async def test_govern_outermost_nice_inner(self, tmp_path):
        """With both govern + nice, argv is [<exec>, '--role', 'task', '--', 'nice', '-n', '10', 'claude', '--x']."""
        exec_file = tmp_path / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\nexec "$@"\n')
        exec_file.chmod(0o755)

        captured_args = []
        captured_kwargs: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_args.extend(args)
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['claude', '--x'], tmp_path, env={'DF_AGENT_CPU_GOVERN': str(exec_file), 'DF_AGENT_CPU_NICE': '10'},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        expected_prefix = [str(exec_file), '--role', 'task', '--', 'nice', '-n', '10']
        assert captured_args[:7] == expected_prefix, (
            f'Expected govern-outermost nice-inner prefix; got {captured_args[:7]}'
        )
        assert captured_args[7:9] == ['claude', '--x']
        # Both DF_* keys stripped from child env
        child_env = captured_kwargs.get('env', {})
        assert 'DF_AGENT_CPU_GOVERN' not in child_env
        assert 'DF_AGENT_CPU_NICE' not in child_env

    async def test_no_prefix_without_govern_or_nice(self, tmp_path):
        """run_cli_subprocess spawns ['claude', '--x'] exactly when no DF_* keys set (regression guard)."""
        captured_args = []

        async def fake_exec(*args, **kwargs):
            captured_args.extend(args)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['claude', '--x'], tmp_path, env={},
                backend='claude', model='test',
                transcript=TranscriptWatch(),
            )

        assert captured_args == ['claude', '--x'], f'Expected bare argv; got {captured_args}'


class TestCpuGovernPrefix:
    """Unit tests for _cpu_govern_prefix(env) helper in cli_invoke."""

    def test_returns_empty_for_absent_key(self):
        """Empty dict (key absent) → []."""
        from shared.cli_invoke import _cpu_govern_prefix
        assert _cpu_govern_prefix({}) == []

    def test_returns_empty_for_empty_string(self, tmp_path):
        """DF_AGENT_CPU_GOVERN='' (empty string) → []."""
        from shared.cli_invoke import _cpu_govern_prefix
        env = {'DF_AGENT_CPU_GOVERN': ''}
        assert _cpu_govern_prefix(env) == []

    def test_returns_govern_prefix_for_executable(self, tmp_path):
        """DF_AGENT_CPU_GOVERN set to an executable → [<path>, '--role', 'task', '--']."""
        from shared.cli_invoke import _cpu_govern_prefix
        exec_file = tmp_path / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\nexec "$@"\n')
        exec_file.chmod(0o755)
        env = {'DF_AGENT_CPU_GOVERN': str(exec_file)}
        result = _cpu_govern_prefix(env)
        assert result == [str(exec_file), '--role', 'task', '--']

    def test_returns_empty_for_non_executable_path(self, tmp_path):
        """DF_AGENT_CPU_GOVERN set to a non-executable path → [] (fail-open)."""
        from shared.cli_invoke import _cpu_govern_prefix
        f = tmp_path / 'not-exec.sh'
        f.write_text('#!/bin/sh\n')
        f.chmod(0o644)
        env = {'DF_AGENT_CPU_GOVERN': str(f)}
        assert _cpu_govern_prefix(env) == []

    def test_returns_empty_for_missing_path(self, tmp_path):
        """DF_AGENT_CPU_GOVERN set to a nonexistent path → [] (fail-open)."""
        from shared.cli_invoke import _cpu_govern_prefix
        env = {'DF_AGENT_CPU_GOVERN': str(tmp_path / 'nonexistent.sh')}
        assert _cpu_govern_prefix(env) == []

    def test_pops_df_agent_cpu_govern_from_env(self, tmp_path):
        """_cpu_govern_prefix pops DF_AGENT_CPU_GOVERN from the env dict."""
        from shared.cli_invoke import _cpu_govern_prefix
        exec_file = tmp_path / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\n')
        exec_file.chmod(0o755)
        env = {'DF_AGENT_CPU_GOVERN': str(exec_file), 'OTHER': 'val'}
        _cpu_govern_prefix(env)
        assert 'DF_AGENT_CPU_GOVERN' not in env
        assert env.get('OTHER') == 'val'

    def test_pops_key_even_when_returning_empty(self, tmp_path):
        """DF_AGENT_CPU_GOVERN pointing at non-executable is popped (returns []) — key removed."""
        from shared.cli_invoke import _cpu_govern_prefix
        env = {'DF_AGENT_CPU_GOVERN': '/tmp/nonexistent-govern.sh'}
        _cpu_govern_prefix(env)
        assert 'DF_AGENT_CPU_GOVERN' not in env


class TestClaudeBinaryResolution:
    """Unit tests for claude_binary_spec() / resolve_claude_binary() in cli_invoke.

    These exist because of the 2026-08-13→08-18 outage: ``build_claude_argv``
    emitted the bare PATH name ``claude`` as argv[0], the fused-memory systemd
    unit pinned no ``Environment=PATH=``, and the inherited user-manager PATH
    lacked ``~/.local/bin`` — so every curator LLM call raised
    ``FileNotFoundError`` for 80+ hours with no diagnostic naming the binary.
    """

    def test_spec_defaults_to_bare_claude_when_env_unset(self, monkeypatch):
        """CLAUDE_BINARY unset → the historical bare name 'claude'."""
        from shared.cli_invoke import claude_binary_spec
        monkeypatch.delenv('CLAUDE_BINARY', raising=False)
        assert claude_binary_spec() == 'claude'

    def test_spec_returns_env_override(self, monkeypatch):
        """CLAUDE_BINARY set → that value verbatim (the operator escape hatch)."""
        from shared.cli_invoke import claude_binary_spec
        monkeypatch.setenv('CLAUDE_BINARY', '/opt/claude/bin/claude')
        assert claude_binary_spec() == '/opt/claude/bin/claude'

    def test_spec_ignores_empty_env_value(self, monkeypatch):
        """CLAUDE_BINARY='' is treated as unset, not as an empty argv[0]."""
        from shared.cli_invoke import claude_binary_spec
        monkeypatch.setenv('CLAUDE_BINARY', '')
        assert claude_binary_spec() == 'claude'

    def test_resolve_returns_absolute_path_for_real_executable(self, monkeypatch, tmp_path):
        """CLAUDE_BINARY pointing at an executable file → its absolute path."""
        from shared.cli_invoke import resolve_claude_binary
        exec_file = tmp_path / 'claude'
        exec_file.write_text('#!/bin/sh\nexit 0\n')
        exec_file.chmod(0o755)
        monkeypatch.setenv('CLAUDE_BINARY', str(exec_file))
        assert resolve_claude_binary() == str(exec_file)

    def test_resolve_returns_none_for_missing_path_without_raising(self, monkeypatch, tmp_path):
        """An unresolvable spec yields None — never an exception.

        Every spawn path (and several test suites that never run the CLI)
        reaches this helper, so raising here would break callers that only
        wanted to assemble an argv.
        """
        from shared.cli_invoke import resolve_claude_binary
        monkeypatch.setenv('CLAUDE_BINARY', str(tmp_path / 'no-such-claude'))
        assert resolve_claude_binary() is None


# ── Transcript readers ────────────────────────────────────────────────────────


class TestCountTranscriptTurns:
    """Unit tests for count_transcript_turns(config_dir, session_id).

    The function reads a JSONL transcript file named <session_id>.jsonl under
    <config_dir>/projects/*/ and counts records with type=='assistant'.
    It is tolerant: truncated/unparseable lines are skipped (not None).
    None is returned only when the file cannot be located or the whole read
    raises catastrophically.
    """

    def _write_transcript(self, base: Path, session_id: str, lines: list[str]) -> Path:
        """Write a JSONL transcript under base/projects/<slug>/<session_id>.jsonl."""
        slug_dir = base / 'projects' / 'myproject'
        slug_dir.mkdir(parents=True, exist_ok=True)
        transcript = slug_dir / f'{session_id}.jsonl'
        transcript.write_text('\n'.join(lines) + '\n')
        return transcript

    def test_counts_assistant_records(self, tmp_path):
        """3 assistant records interleaved with user/system → returns 3."""
        sid = 'session-abc-001'
        lines = [
            json.dumps({'type': 'system', 'content': 'hello'}),
            json.dumps({'type': 'assistant', 'content': 'turn 1'}),
            json.dumps({'type': 'user', 'content': 'prompt 2'}),
            json.dumps({'type': 'assistant', 'content': 'turn 2'}),
            json.dumps({'type': 'user', 'content': 'prompt 3'}),
            json.dumps({'type': 'assistant', 'content': 'turn 3'}),
        ]
        self._write_transcript(tmp_path, sid, lines)
        result = count_transcript_turns(
            config_dir=tmp_path, session_id=sid
        )
        assert result == 3

    def test_truncated_final_line_skipped_tolerantly(self, tmp_path):
        """2 complete assistant records + truncated final line → returns 2 (not None)."""
        sid = 'session-abc-002'
        lines = [
            json.dumps({'type': 'assistant', 'content': 'turn 1'}),
            json.dumps({'type': 'user', 'content': 'prompt'}),
            json.dumps({'type': 'assistant', 'content': 'turn 2'}),
            '{"type": "assistant", "content": "trunc',  # truncated / unparseable
        ]
        self._write_transcript(tmp_path, sid, lines)
        result = count_transcript_turns(
            config_dir=tmp_path, session_id=sid
        )
        assert result == 2

    def test_absent_session_returns_none(self, tmp_path):
        """No matching transcript file for the session id → None."""
        sid = 'session-does-not-exist'
        # Create projects dir but no matching file
        (tmp_path / 'projects' / 'myproject').mkdir(parents=True, exist_ok=True)
        result = count_transcript_turns(
            config_dir=tmp_path, session_id=sid
        )
        assert result is None


class TestReadTranscriptRecords:
    """Unit tests for read_transcript_records(config_dir, session_id).

    The function reads a JSONL transcript file and returns ALL parsed records as
    a list of dicts, preserving order.  Tolerant: unparseable lines are skipped,
    not None.  None is returned only when the file cannot be located or the
    whole read raises.
    """

    def _write_transcript(self, base: Path, session_id: str, lines: list[str]) -> Path:
        slug_dir = base / 'projects' / 'myproject'
        slug_dir.mkdir(parents=True, exist_ok=True)
        transcript = slug_dir / f'{session_id}.jsonl'
        transcript.write_text('\n'.join(lines) + '\n')
        return transcript

    def test_returns_all_records_in_order(self, tmp_path):
        """4 well-formed records (mixed types) → list of 4 dicts in order."""
        sid = 'sess-read-001'
        records_in = [
            {'type': 'system', 'content': 'init'},
            {'type': 'user', 'content': 'prompt'},
            {'type': 'assistant', 'content': [{'type': 'tool_use', 'name': 'Bash', 'input': {}}]},
            {'type': 'tool', 'content': 'result'},
        ]
        lines = [json.dumps(r) for r in records_in]
        self._write_transcript(tmp_path, sid, lines)
        result = read_transcript_records(
            config_dir=tmp_path, session_id=sid
        )
        assert isinstance(result, list)
        assert len(result) == 4
        # Verify order and content
        for i, rec in enumerate(records_in):
            assert result[i] == rec

    def test_truncated_final_line_skipped(self, tmp_path):
        """Truncated final line skipped; complete records returned."""
        sid = 'sess-read-002'
        complete = [
            {'type': 'user', 'content': 'hi'},
            {'type': 'assistant', 'content': 'hello'},
        ]
        lines = [json.dumps(r) for r in complete]
        lines.append('{"type": "assistant", "content": "trunc')  # truncated
        self._write_transcript(tmp_path, sid, lines)
        result = read_transcript_records(
            config_dir=tmp_path, session_id=sid
        )
        assert result == complete

    def test_absent_file_returns_none(self, tmp_path):
        """No matching transcript file → None."""
        sid = 'sess-absent-xyz'
        (tmp_path / 'projects' / 'proj').mkdir(parents=True, exist_ok=True)
        result = read_transcript_records(
            config_dir=tmp_path, session_id=sid
        )
        assert result is None


# ── Two-regime liveness watchdog tests ──────────────────────────────────────

def _kill_decision_clock():
    """snapshot_process_group side_effect recording time.monotonic() per call.

    run_cli_subprocess calls snapshot_process_group as the first statement of
    its TimeoutError handler, right after the watchdog decides to kill, so
    each recorded time is a kill decision and excludes post-kill teardown.
    """
    import time as _time

    decided_at: list[float] = []

    def _side_effect(pgid):
        decided_at.append(_time.monotonic())
        return f'snapshot_process_group({pgid}): stubbed'

    return _side_effect, decided_at


@pytest.mark.asyncio
class TestRunSubprocessWatchdog:
    """Two-regime liveness watchdog tests for run_cli_subprocess.

    These tests verify that the new watchdog param ``startup_grace_secs``
    enables a fast pre-turn-1 kill when a zero-turn startup wedge is detected,
    distinct from the per-role post-turn-1 ceiling.

    The key fake communicate pattern used throughout:
      - First call: hangs via ``asyncio.Event().wait()`` until cancelled by the
        watchdog kill path (raises CancelledError on cancellation).
      - Second call (post-SIGTERM): raises TimeoutError immediately to trigger
        the SIGKILL branch so ``terminate_process_group`` is called.
    """

    @staticmethod
    def _make_hanging_proc():
        """Return (proc, call_count_ref) where communicate hangs on call 1, raises TimeoutError on call 2."""
        call_count = [0]

        async def communicate_side_effect(input=None):
            call_count[0] += 1
            if call_count[0] == 1:
                # Hang until the watchdog cancels comm_task — CancelledError is raised here.
                await asyncio.Event().wait()
            # Second call (inside SIGTERM grace window): raise immediately → SIGKILL path.
            raise TimeoutError

        proc = MagicMock()
        proc.communicate = communicate_side_effect
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345
        return proc, call_count

    async def test_startup_wedge_killed_at_grace_not_ceiling(self, tmp_path):
        """Startup wedge (0 turns) is killed at startup_grace_secs, not the 12s ceiling.

        With startup_grace_secs=0.05 and timeout_seconds=12.0, the watchdog
        should detect 0 turns after ~0.05s and kill fast.  The kill decision
        time must be well under the 12s ceiling, proving the kill happened at
        the grace bound.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()
        snapshot_side_effect, decided_at = _kill_decision_clock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.snapshot_process_group', side_effect=snapshot_side_effect),
            patch('shared.cli_invoke.count_transcript_turns', return_value=0),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=12.0,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.05),
            )

        assert result.timed_out is True, 'Expected timed_out=True for startup wedge kill'
        terminate_pg_mock.assert_called_once()
        assert len(decided_at) == 1, f'Expected exactly one kill decision, got {len(decided_at)}'
        # The bounds time the kill decision, not the teardown after it, so 6.0s
        # separates the ~0.05s grace kill from the wrong 12.0s ceiling under any load.
        decision = decided_at[0] - t0
        assert decision >= 0.05, f'Expected wedge kill at the 0.05s grace bound, killed too early at {decision:.3f}s'
        assert decision < 6.0, f'Expected wedge kill at the ~0.05s grace bound, not the 12.0s ceiling ({decision:.3f}s)'

    async def test_none_transcript_degrades_to_ceiling_not_grace(self, tmp_path):
        """B7 conservative degrade: unreadable/absent transcript (None) must NOT trigger
        the startup-grace fast kill.

        When count_transcript_turns returns None, the watchdog cannot prove a wedge.
        The run must survive past startup_grace_secs and be killed only at the ceiling
        (timeout_seconds).  Wall-clock must be >= ~0.25s (past the 0.05s grace).

        This is the step-5 RED case: the step-4 first-cut guard `not seen_turn` is
        too broad — it also early-kills on None (unreadable transcript), which is
        wrong.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.count_transcript_turns', return_value=None),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.3,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.05),
            )
            wall = _time.monotonic() - t0

        assert result.timed_out is True
        assert result.transcript_turns is None
        # Must NOT have been killed at the 0.05s grace bound — must reach the 0.3s ceiling.
        assert wall >= 0.2, (
            f'Expected kill at ceiling (~0.3s), but killed early at {wall:.3f}s '
            f'— None transcript should degrade to ceiling, not trigger fast kill'
        )

    async def test_working_regime_survives_grace_killed_at_ceiling(self, tmp_path):
        """B6 long-synchronous-tool survival: ≥1 turn seen → no fast kill at grace, only ceiling.

        A proc that has made progress (5 assistant turns on disk) must NOT be killed
        at the startup_grace_secs bound.  Liveness is proven (seen_turn=True); the
        working regime applies and only the absolute ceiling triggers the kill.
        Wall-clock must be >= ~0.25s (past the 0.05s grace) and result.transcript_turns==5.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        _write_model_transcript(cfg_dir, sid, [{'type': 'assistant'}] * 5)

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.3,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.05),
            )
            wall = _time.monotonic() - t0

        assert result.timed_out is True
        assert result.transcript_turns == 5
        # Must NOT have been killed at the 0.05s grace bound — must reach the 0.3s ceiling.
        assert wall >= 0.2, (
            f'Expected kill at ceiling (~0.3s), but killed early at {wall:.3f}s '
            f'— seen_turn=True (5 turns) should prevent startup-grace fast kill'
        )

    async def test_none_transcript_post_grace_does_not_busy_loop(self, tmp_path):
        """Regression: post-grace tight-spin when transcript is unreadable (None).

        After startup_grace_secs expires with live_turns=None (unreadable transcript),
        the poll must NOT degenerate to 0.0 (causing a tight-spin that hammers
        count_transcript_turns hundreds/thousands of times).

        Asserts that count_transcript_turns is called at most 20 times across the
        full 0.4s window (~8 calls expected at the 0.05s poll cadence).

        Fails before step-8: once elapsed >= startup_grace_secs with live_turns=None,
        time_to_grace = max(0.0, grace - elapsed) = 0.0, so
        poll = min(_WATCHDOG_POLL_SECS=0.05, 0.0, time_to_ceiling) = 0.0;
        asyncio.wait(timeout=0.0) returns immediately and the loop tight-spins,
        calling count_transcript_turns hundreds/thousands of times in the 0.4s window.
        """
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()

        async def fake_exec(*args, **kwargs):
            return proc

        call_counter = [0]

        def counting_count_turns(config_dir, session_id):
            call_counter[0] += 1
            return None

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.count_transcript_turns', side_effect=counting_count_turns),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.05),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.4,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.05),
            )

        assert result.timed_out is True, 'Expected timed_out=True (killed at ceiling)'
        assert call_counter[0] <= 20, (
            f'count_transcript_turns called {call_counter[0]} times — '
            f'busy-loop detected; expected ≤20 (bounded by ~0.05s poll cadence)'
        )

    async def test_cancelled_error_cancels_comm_task_and_kills_group(self, tmp_path):
        """When the outer task is cancelled (orchestrator shutdown), comm_task is
        cancelled and terminate_process_group is called.

        Exercises the ``except asyncio.CancelledError`` path added in step-4:
          • comm_task.cancel() is called so the communicate coroutine doesn't dangle
          • terminate_process_group is awaited to reap the process group
          • CancelledError is re-raised (tested by catching it on task await)
        """
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.count_transcript_turns', return_value=None),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.05),
        ):
            task = asyncio.ensure_future(run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                # Large ceiling so the watchdog doesn't fire before the cancel
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=2.0),
            ))
            # Yield to let run_cli_subprocess start and enter asyncio.wait in the
            # watchdog poll loop.  A single sleep(0) is sufficient because
            # fake_exec is an awaitable that returns without yielding, so the
            # task runs straight through to the first asyncio.wait suspension.
            await asyncio.sleep(0)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # The CancelledError path must have called terminate_process_group.
        terminate_pg_mock.assert_called_once()


_KILL_STDERR_RE = re.compile(
    r'after (\d+\.\d)s: (\w+) timeout \(bound=([^),]+)(?:, idle=(\d+\.\d)s)?\)'
)
_ELAPSED_ROUNDING_SECS = 0.05
_SLOW_SPAWN_SECS = 0.5


def _parse_kill_stderr(stderr: str) -> tuple[float, str, str, float | None]:
    match = _KILL_STDERR_RE.search(stderr)
    assert match is not None, f'stderr names no attributed watchdog kill: {stderr!r}'
    idle = None if match.group(4) is None else float(match.group(4))
    return float(match.group(1)), match.group(2), match.group(3), idle


@pytest.mark.asyncio
class TestWatchdogKillAttribution:
    """Each watchdog kill tier names its own regime, bound and real elapsed time in stderr.

    Drives ``run_cli_subprocess`` with ``TestRunSubprocessWatchdog``'s fake
    proc: communicate hangs on call 1 until the watchdog cancels it, and its
    call 2 (inside the SIGTERM grace) either raises TimeoutError (the SIGKILL
    branch) or returns output (the SIGTERM-flush branch).
    """

    @staticmethod
    def _make_flushing_proc():
        call_count = [0]

        async def communicate_side_effect(input=None):
            call_count[0] += 1
            if call_count[0] == 1:
                await asyncio.Event().wait()
            return b'', b'cli tail'

        proc = MagicMock()
        proc.communicate = communicate_side_effect
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345
        return proc

    @staticmethod
    async def _run(tmp_path, proc, *, timeout_seconds, transcript, turns_patch, spawn_secs=0.0):
        async def fake_exec(*args, **kwargs):
            await asyncio.sleep(spawn_secs)
            return proc

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec)
            )
            stack.enter_context(patch('shared.cli_invoke.terminate_process_group', AsyncMock()))
            stack.enter_context(
                patch('shared.cli_invoke.snapshot_process_group', return_value='stubbed tree')
            )
            stack.enter_context(patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02))
            stack.enter_context(patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.02))
            if turns_patch is not None:
                stack.enter_context(turns_patch)
            return await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=timeout_seconds,
                transcript=transcript,
            )

    @staticmethod
    def _assert_attributed(result, *, regime, bound, timeout_seconds):
        assert result.timed_out is True
        elapsed, named_regime, named_bound, idle = _parse_kill_stderr(result.stderr)
        assert named_regime == regime.value
        assert named_bound == bound
        if regime is not KillRegime.ROLE_CEILING:
            assert f'bound={timeout_seconds}s' not in result.stderr
        bound_secs = float(bound.removesuffix('s'))
        governed = idle if regime is KillRegime.WORKING_IDLE else elapsed
        assert governed is not None, f'a {regime.value} kill names no idle time: {result.stderr!r}'
        assert governed + _ELAPSED_ROUNDING_SECS >= bound_secs, (
            f'kill reported at {governed}s, before its own {bound} bound'
        )
        if idle is not None:
            assert regime is KillRegime.WORKING_IDLE, result.stderr
            assert idle - _ELAPSED_ROUNDING_SECS <= elapsed, (
                f'idle {idle}s exceeds the total elapsed {elapsed}s'
            )
        assert elapsed - _ELAPSED_ROUNDING_SECS <= result.duration_ms / 1000, (
            f'kill reported at {elapsed}s, after the run ended ({result.duration_ms}ms)'
        )

    @staticmethod
    def _watch(tmp_path, **bounds):
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()
        return TranscriptWatch(session_id=str(uuid.uuid4()), config_dir=cfg_dir, **bounds)

    async def test_startup_grace_sigkill_names_the_grace_not_the_ceiling(self, tmp_path):
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()

        result = await self._run(
            tmp_path, proc, timeout_seconds=12.0,
            transcript=self._watch(tmp_path, startup_grace_secs=0.05),
            turns_patch=patch('shared.cli_invoke.count_transcript_turns', return_value=0),
        )

        self._assert_attributed(
            result, regime=KillRegime.STARTUP_GRACE, bound='0.05s', timeout_seconds=12.0
        )
        assert 'SIGTERM+SIGKILL' in result.stderr

    async def test_startup_grace_sigterm_flush_keeps_the_cli_tail(self, tmp_path):
        result = await self._run(
            tmp_path, self._make_flushing_proc(), timeout_seconds=12.0,
            transcript=self._watch(tmp_path, startup_grace_secs=0.05),
            turns_patch=patch('shared.cli_invoke.count_transcript_turns', return_value=0),
        )

        self._assert_attributed(
            result, regime=KillRegime.STARTUP_GRACE, bound='0.05s', timeout_seconds=12.0
        )
        assert result.stderr.startswith('Process terminated after')
        assert result.stderr.endswith('cli tail')

    async def test_working_idle_names_the_idle_bound(self, tmp_path):
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()

        result = await self._run(
            tmp_path, proc, timeout_seconds=0.05,
            transcript=self._watch(
                tmp_path, startup_grace_secs=0.02, working_idle_secs=0.1, absolute_cap_secs=30.0
            ),
            turns_patch=patch('shared.cli_invoke.count_transcript_turns', return_value=1),
        )

        # idle_bound = max(working_idle_secs, timeout_seconds)
        self._assert_attributed(
            result, regime=KillRegime.WORKING_IDLE, bound='0.1s', timeout_seconds=0.05
        )

    async def test_absolute_cap_names_the_cap(self, tmp_path):
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()

        result = await self._run(
            tmp_path, proc, timeout_seconds=0.05,
            transcript=self._watch(
                tmp_path, startup_grace_secs=0.02, working_idle_secs=30.0, absolute_cap_secs=0.2
            ),
            turns_patch=patch('shared.cli_invoke.count_transcript_turns', return_value=1),
        )

        self._assert_attributed(
            result, regime=KillRegime.ABSOLUTE_CAP, bound='0.2s', timeout_seconds=0.05
        )

    async def test_unreadable_transcript_kill_names_the_role_ceiling(self, tmp_path):
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()

        result = await self._run(
            tmp_path, proc, timeout_seconds=0.3,
            transcript=self._watch(tmp_path, startup_grace_secs=0.05),
            turns_patch=patch('shared.cli_invoke.count_transcript_turns', return_value=None),
        )

        self._assert_attributed(
            result, regime=KillRegime.ROLE_CEILING, bound='0.3s', timeout_seconds=0.3
        )

    async def test_flat_path_without_transcript_names_the_role_ceiling(self, tmp_path):
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()

        result = await self._run(
            tmp_path, proc, timeout_seconds=0.2, transcript=None, turns_patch=None,
        )

        self._assert_attributed(
            result, regime=KillRegime.ROLE_CEILING, bound='0.2s', timeout_seconds=0.2
        )
        assert 'SIGTERM+SIGKILL' in result.stderr

    async def test_a_bare_timeout_is_timed_from_the_watchdog_start_not_the_spawn(self, tmp_path):
        """Only a mocked communicate() raises a bare TimeoutError, and its kill keeps the
        ``WatchdogKill.elapsed_secs`` contract: a slow spawn is not part of the elapsed time.
        """
        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=TimeoutError)
        proc.returncode = None
        proc.pid = 12345

        result = await self._run(
            tmp_path, proc, timeout_seconds=30.0, transcript=None, turns_patch=None,
            spawn_secs=_SLOW_SPAWN_SECS,
        )

        elapsed, regime, _, _ = _parse_kill_stderr(result.stderr)
        assert regime == KillRegime.ROLE_CEILING.value
        assert elapsed + _SLOW_SPAWN_SECS <= result.duration_ms / 1000 + _ELAPSED_ROUNDING_SECS, (
            f'kill elapsed {elapsed}s counts the {_SLOW_SPAWN_SECS}s spawn '
            f'(duration {result.duration_ms}ms)'
        )

    @pytest.mark.parametrize(
        'row', scf.load_startup_completion_corpus(), ids=lambda row: row['id']
    )
    async def test_real_watchdog_over_the_corpus_pins_ruling_a(self, tmp_path, row):
        """Ruling (a) on #3808, as behaviour of the REAL watchdog over every corpus row.

        Only a row whose transcript reads 0 turns is killed at the startup
        grace. The ``wedge_from_source_build_t5/t60`` and
        ``wedge_uv_resolving_t5/t60`` rows write no transcript, so their kill is
        attributed to ``role_ceiling``, never ``startup_grace``
        (``docs/startup-completion-artifact-matrix.md`` F2).
        """
        config_dir, sid = scf.materialize_config_dir(row, tmp_path / row['id'])
        proc, _ = TestRunSubprocessWatchdog._make_hanging_proc()
        startup_killable = row['substrate_returns']['count_transcript_turns'] == 0

        result = await self._run(
            tmp_path, proc, timeout_seconds=0.3,
            transcript=TranscriptWatch(
                session_id=sid, config_dir=config_dir, startup_grace_secs=0.05
            ),
            turns_patch=None,
        )

        if startup_killable:
            self._assert_attributed(
                result, regime=KillRegime.STARTUP_GRACE, bound='0.05s', timeout_seconds=0.3
            )
        else:
            self._assert_attributed(
                result, regime=KillRegime.ROLE_CEILING, bound='0.3s', timeout_seconds=0.3
            )


_EXTENSION_READS_VALVE_SECS = 2.0


class TestRunSubprocessWorkingRegimeProgressExtension:
    """Working-regime progress-extension tests for run_cli_subprocess (task 2360).

    When BOTH ``working_idle_secs`` and ``absolute_cap_secs`` are set, the
    WORKING regime (post-turn-1) extends past the flat ``timeout_seconds``
    ceiling: once ``seen_turn`` latches, the watchdog keeps polling
    ``count_transcript_turns`` at a coarse cadence
    (``_WATCHDOG_WORKING_POLL_SECS``) and kills only when either:

      - no NEW assistant turn has appeared for
        ``idle_bound = max(working_idle_secs, timeout_seconds)``  (idle-kill), or
      - ``elapsed >= absolute_cap_secs``                          (cap-kill)

    whichever comes first.  When the transcript never becomes readable (so
    ``seen_turn`` never latches), the extension never engages and the old flat
    ``timeout_seconds`` ceiling applies unchanged (B7 conservative degrade).

    Fails today: the WORKING regime currently runs to a flat ``timeout_seconds``
    wall regardless of ``working_idle_secs``/``absolute_cap_secs`` (accepted
    since step-4 but not yet consulted by ``run_cli_subprocess``), and
    ``_WATCHDOG_WORKING_POLL_SECS`` does not exist yet.
    """

    _HELD_READ = 1
    _WITNESS_READS = _HELD_READ + 2

    @staticmethod
    def _make_delayed_success_proc(
        delay_secs, stdout_bytes, *, reads_observed, min_reads,
        working_idle_secs, absolute_cap_secs,
    ):
        """proc whose communicate() returns *stdout_bytes* once, after at least
        *delay_secs* AND once *min_reads* transcript reads have started (bounded
        by _EXTENSION_READS_VALVE_SECS).  The fixed lifetime alone let a starved
        loop break at ``comm_task in done`` before any read — see the READS GATE
        note at
        shared/tests/test_cli_invoke_transcript_offloop.py::_make_delayed_success_proc.

        Refuses extension bounds the valve could reach, so a valve trip ends as a
        normal exit reported by the reads witness, never as an idle- or cap-kill.
        """
        import time as _time

        assert delay_secs + _EXTENSION_READS_VALVE_SECS < min(working_idle_secs, absolute_cap_secs), (
            f'delay_secs={delay_secs} + valve={_EXTENSION_READS_VALVE_SECS} must stay under '
            f'working_idle_secs={working_idle_secs} and absolute_cap_secs={absolute_cap_secs}, '
            f'or a valve trip is reported as a kill instead of by the reads witness'
        )

        async def communicate_side_effect(input=None):
            await asyncio.sleep(delay_secs)
            deadline = _time.monotonic() + _EXTENSION_READS_VALVE_SECS
            while len(reads_observed) < min_reads and _time.monotonic() < deadline:
                await asyncio.sleep(0.005)
            return (stdout_bytes, b'')

        proc = MagicMock()
        proc.communicate = communicate_side_effect
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = 0
        proc.pid = 12345
        return proc

    @staticmethod
    def _make_hanging_proc():
        """proc whose communicate() hangs until cancelled, then raises TimeoutError
        on the post-SIGTERM retry.  Mirrors TestRunSubprocessWatchdog._make_hanging_proc.
        """
        call_count = [0]

        async def communicate_side_effect(input=None):
            call_count[0] += 1
            if call_count[0] == 1:
                await asyncio.Event().wait()
            raise TimeoutError

        proc = MagicMock()
        proc.communicate = communicate_side_effect
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = None
        proc.pid = 12345
        return proc, call_count

    @staticmethod
    def _always_growing_turns():
        """count_transcript_turns side_effect: 1, 2, 3, ... on every call (never plateaus)."""
        counter = [0]

        def _side_effect(config_dir, session_id):
            counter[0] += 1
            return counter[0]

        return _side_effect

    @staticmethod
    def _grow_then_plateau_turns(plateau_at):
        """count_transcript_turns side_effect: grows 1..plateau_at then holds."""
        counter = [0]

        def _side_effect(config_dir, session_id):
            counter[0] += 1
            return min(counter[0], plateau_at)

        return _side_effect

    @staticmethod
    def _flat_turns(value):
        """count_transcript_turns side_effect: always returns *value*."""

        def _side_effect(config_dir, session_id):
            return value

        return _side_effect

    @classmethod
    def _recorded_with_held_read(cls, turns_side_effect, reads, *, held_secs):
        """count_transcript_turns side_effect appending each read's index to *reads*
        as it STARTS, holding read ``_HELD_READ`` for *held_secs*, then delegating.

        The read runs on the asyncio.to_thread worker, so the hold blocks no loop
        yet guarantees the kill checks after the held read run at least
        *held_secs* after it started.  *reads* is appended on the worker thread
        and read on the loop thread; at most one read is in flight, so this is safe.
        """
        import time as _time

        def _side_effect(config_dir, session_id):
            index = len(reads)
            reads.append(index)
            if index == cls._HELD_READ:
                _time.sleep(held_secs)
            return turns_side_effect(config_dir, session_id)

        return _side_effect

    @classmethod
    def _assert_extension_exercised_past_ceiling(cls, reads):
        """Witness for a run recorded with ``_recorded_with_held_read``."""
        assert len(reads) >= cls._WITNESS_READS, (
            f'Expected >= {cls._WITNESS_READS} transcript reads, got {len(reads)}: '
            f'read 0 latches seen_turn, read {cls._HELD_READ} is the extension poll held '
            f'past the old ceiling, and read {cls._HELD_READ + 1} starts only after the '
            f'kill checks that followed it let the run live. Fewer reads means the run '
            f'exited without the working-regime extension being exercised past the ceiling.'
        )

    async def test_productive_run_survives_ceiling_and_completes_normally(self, tmp_path):
        """(a) PRODUCTIVE-SURVIVES-CEILING: transcript turns keep growing across the
        old timeout_seconds ceiling; the process eventually completes normally with
        valid stdout.  Must NOT be killed at the old ceiling — timed_out stays False
        and duration_ms exceeds the old ceiling.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        valid_json = json.dumps({
            'result': 'ok', 'subtype': 'success', 'cost_usd': 0.02,
            'duration_ms': 300, 'num_turns': 8, 'session_id': sid,
        }).encode()
        old_ceiling = 0.1
        working_idle_secs, absolute_cap_secs = 3.0, 5.0
        reads: list[int] = []
        proc = self._make_delayed_success_proc(
            0.3, valid_json, reads_observed=reads, min_reads=self._WITNESS_READS,
            working_idle_secs=working_idle_secs, absolute_cap_secs=absolute_cap_secs,
        )
        turns = self._recorded_with_held_read(
            self._always_growing_turns(), reads, held_secs=old_ceiling,
        )

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.count_transcript_turns', side_effect=turns),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02),
            patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.02),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=old_ceiling,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.02, working_idle_secs=working_idle_secs, absolute_cap_secs=absolute_cap_secs),
            )
            wall = _time.monotonic() - t0

        assert result.timed_out is False, (
            'Expected the productive run to survive the old 0.1s ceiling and complete '
            'normally — continuous transcript growth must extend the working regime.'
        )
        self._assert_extension_exercised_past_ceiling(reads)
        assert result.duration_ms >= 100, (
            f'Expected duration_ms >= old ceiling (100ms), got {result.duration_ms}'
        )
        assert wall < 2.0, (
            f'Expected normal completion well under the {absolute_cap_secs}s cap, got {wall:.3f}s'
        )

    async def test_idle_kill_fires_after_progress_stops_not_at_old_ceiling(self, tmp_path):
        """(b) IDLE-KILL: transcript turns grow then go static.  Kill fires after
        idle_bound = max(working_idle_secs, timeout_seconds) of no NEW turns —
        not at the old (smaller) timeout_seconds ceiling, and well before the
        (larger) absolute_cap_secs.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()
        snapshot_side_effect, decided_at = _kill_decision_clock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.snapshot_process_group', side_effect=snapshot_side_effect),
            patch('shared.cli_invoke.count_transcript_turns', side_effect=self._grow_then_plateau_turns(3)),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02),
            patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.02),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.05,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.02, working_idle_secs=0.3, absolute_cap_secs=20.0),
            )

        assert result.timed_out is True
        terminate_pg_mock.assert_called_once()
        assert len(decided_at) == 1, f'Expected exactly one kill decision, got {len(decided_at)}'
        # idle_bound = max(0.3, 0.05) = 0.3s of no progress after the ~0.06s growth
        # phase → kill at ~0.36s.  The bounds time the kill decision, not the
        # teardown after it, so they separate it from the old 0.05s ceiling and
        # from the wrong 20.0s absolute cap under any load.
        decision = decided_at[0] - t0
        assert decision >= 0.2, (
            f'Expected idle-kill at ~0.36s (after progress stalls), '
            f'killed too early at {decision:.3f}s — looks like the old ceiling fired'
        )
        assert decision < 10.0, (
            f'Expected idle-kill at ~0.36s, not at the 20.0s absolute cap ({decision:.3f}s)'
        )

    async def test_b6_long_synchronous_tool_call_survives_between_ceiling_and_idle_bound(self, tmp_path):
        """(c) B6 long-tool-call safety: after turn-1 the transcript stays silent
        (no new turn) for a span between the old timeout_seconds ceiling and the
        idle_bound, then the process completes normally.  Must NOT be false-killed
        at the old ceiling — a single long synchronous tool call must survive up to
        idle_bound.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        valid_json = json.dumps({
            'result': 'ok', 'subtype': 'success', 'cost_usd': 0.01,
            'duration_ms': 200, 'num_turns': 1, 'session_id': sid,
        }).encode()
        old_ceiling = 0.05
        working_idle_secs, absolute_cap_secs = 3.0, 5.0
        reads: list[int] = []
        proc = self._make_delayed_success_proc(
            0.2, valid_json, reads_observed=reads, min_reads=self._WITNESS_READS,
            working_idle_secs=working_idle_secs, absolute_cap_secs=absolute_cap_secs,
        )
        turns = self._recorded_with_held_read(
            self._flat_turns(1), reads, held_secs=old_ceiling,
        )

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.count_transcript_turns', side_effect=turns),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02),
            patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.02),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=old_ceiling,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.02, working_idle_secs=working_idle_secs, absolute_cap_secs=absolute_cap_secs),
            )
            wall = _time.monotonic() - t0

        assert result.timed_out is False, (
            f'A single long synchronous tool call (flat turn count) between the old '
            f'{old_ceiling}s ceiling and the {working_idle_secs}s idle bound must survive, '
            f'not be false-killed at the old ceiling (B6 safety).'
        )
        self._assert_extension_exercised_past_ceiling(reads)
        assert result.duration_ms >= 50, (
            f'Expected duration_ms >= old ceiling (50ms), got {result.duration_ms}'
        )
        assert wall < 2.0

    async def test_absolute_cap_kills_continuously_productive_run(self, tmp_path):
        """(d) ABSOLUTE-CAP: transcript turns always grow (never idle) but the run
        never completes.  The absolute_cap_secs backstop fires even though the
        idle-kill never would (progress never stalls).  absolute_cap_secs is set
        below the idle_bound so the cap — not idle — is what fires.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()
        snapshot_side_effect, decided_at = _kill_decision_clock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.snapshot_process_group', side_effect=snapshot_side_effect),
            patch('shared.cli_invoke.count_transcript_turns', side_effect=self._always_growing_turns()),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02),
            patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.02),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.05,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.02, working_idle_secs=10.0, absolute_cap_secs=0.3),
            )

        assert result.timed_out is True
        terminate_pg_mock.assert_called_once()
        assert len(decided_at) == 1, f'Expected exactly one kill decision, got {len(decided_at)}'
        # absolute_cap_secs=0.3 « idle_bound=max(10.0, 0.05)=10.0 — only the cap can fire.
        # The bounds time the kill decision, not the teardown after it, so 4.0s
        # separates the ~0.3s cap from the wrong 10.0s idle bound under any load.
        decision = decided_at[0] - t0
        assert decision >= 0.2, f'Expected cap-kill at ~0.3s, killed too early at {decision:.3f}s'
        assert decision < 4.0, (
            f'Expected cap-kill at ~0.3s, not at the 10.0s idle bound ({decision:.3f}s)'
        )

    async def test_unreadable_transcript_degrades_to_old_ceiling_even_with_extension_params_set(self, tmp_path):
        """(e) UNREADABLE-DEGRADE: count_transcript_turns always returns None (B7
        conservative degrade), so seen_turn never latches and the extension never
        engages — even though working_idle_secs/absolute_cap_secs are both set (and
        far larger than timeout_seconds).  The old flat timeout_seconds ceiling must
        still fire.  Does not depend on _WATCHDOG_WORKING_POLL_SECS — the extension
        never reaches the post-latch branch that would consult it.
        """
        import time as _time

        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()

        proc, _ = self._make_hanging_proc()
        terminate_pg_mock = AsyncMock()
        snapshot_side_effect, decided_at = _kill_decision_clock()

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke.terminate_process_group', terminate_pg_mock),
            patch('shared.cli_invoke.snapshot_process_group', side_effect=snapshot_side_effect),
            patch('shared.cli_invoke.count_transcript_turns', return_value=None),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.02),
        ):
            t0 = _time.monotonic()
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.2,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir, startup_grace_secs=0.02, working_idle_secs=5.0, absolute_cap_secs=10.0),
            )

        assert result.timed_out is True
        assert result.transcript_turns is None
        terminate_pg_mock.assert_called_once()
        assert len(decided_at) == 1, f'Expected exactly one kill decision, got {len(decided_at)}'
        # The bounds time the kill decision, not the teardown after it, so 3.0s
        # separates the 0.2s ceiling from the wrong extended ceilings (5.0s idle /
        # 10.0s cap) under any load.
        decision = decided_at[0] - t0
        assert decision >= 0.2, (
            f'Expected kill at the old 0.2s ceiling, killed too early at {decision:.3f}s'
        )
        assert decision < 3.0, (
            f'Expected kill at the old ~0.2s ceiling (extension never engages on an '
            f'unreadable transcript), got {decision:.3f}s — looks like the huge idle/cap '
            f'params (5.0s idle / 10.0s cap) leaked into the degrade path'
        )


# ── invoke_with_cap_retry kwarg-forwarding tests ─────────────────────────────

@pytest.mark.asyncio
class TestInvokeWithCapRetryForwardsStartupGraceSecs:
    """invoke_with_cap_retry must forward startup_grace_secs via **invoke_kwargs."""

    async def test_startup_grace_secs_forwarded_to_invoke_fn(self):
        """invoke_with_cap_retry passes startup_grace_secs to the invoke_fn.

        startup_grace_secs travels through invoke_with_cap_retry's **invoke_kwargs
        to the invoke_fn.  This is structurally guaranteed by the passthrough, but
        an explicit test guards against an accidental pop() or filter in the future.
        """
        captured: dict = {}

        async def fake_invoke_fn(**kwargs):
            captured.update(kwargs)
            return AgentResult(success=True, output='ok')

        await invoke_with_cap_retry(
            None,  # no gate → fast path
            'test-label',
            invoke_fn=fake_invoke_fn,
            prompt='hi',
            startup_grace_secs=77.0,
        )

        assert captured.get('startup_grace_secs') == 77.0, (
            f'startup_grace_secs not forwarded to invoke_fn; captured kwargs: {captured}'
        )


# ── invoke_with_cap_retry backend forwarding (PRD harness-backend-reconnect T1) ──

@pytest.mark.asyncio
class TestBackendForwarding:
    """Two-way boundary test for `backend` forwarding (PRD Appendix A).

    Invariant 2: a custom ``invoke_fn`` (the multi-backend dispatcher) must
    receive ``backend`` — on both the no-gate fast path and the gated
    cap-retry path.  Invariants 1 & 3: the default ``invoke_claude_agent``
    path (used by callers with no ``invoke_fn``, e.g. the fused-memory
    reconciliation/curator caller) must keep today's exact call shape and
    must NEVER receive a ``backend`` kwarg — ``invoke_claude_agent`` has no
    such parameter, so an unconditional forward would raise ``TypeError``
    there.  All three are authored together: with no fix, Invariant 2 fails;
    with a naive unconditional forward, Invariants 1 & 3 fail.
    """

    async def test_custom_invoke_fn_receives_backend_no_gate(self):
        """A custom invoke_fn receives backend='codex' on the no-gate fast path."""
        captured: dict = {}

        async def spy(**kwargs):
            captured.update(kwargs)
            return _make_result()

        await invoke_with_cap_retry(
            None,  # no gate → fast path
            'lbl',
            invoke_fn=spy,
            backend='codex',
            prompt='hi',
            system_prompt='sp',
            cwd=Path('.'),
            model='gpt-5.4',
        )

        assert captured.get('backend') == 'codex', (
            f'backend not forwarded to invoke_fn on no-gate path; captured kwargs: {captured}'
        )

    async def test_custom_invoke_fn_receives_backend_with_gate(self):
        """A custom invoke_fn receives backend='codex' on the gated cap-retry path.

        Representative of the orchestrator, which always supplies a gate.
        make_gate_mock's detect_cap_hit defaults to False, so the spy runs
        exactly once with no retry/backoff.
        """
        captured: dict = {}

        async def spy(**kwargs):
            captured.update(kwargs)
            return _make_result()

        gate = make_gate_mock(account_count=1)

        await invoke_with_cap_retry(
            gate,
            'lbl',
            invoke_fn=spy,
            backend='codex',
            prompt='hi',
            system_prompt='sp',
            cwd=Path('.'),
            model='gpt-5.4',
        )

        assert captured.get('backend') == 'codex', (
            f'backend not forwarded to invoke_fn on gated path; captured kwargs: {captured}'
        )

    async def test_custom_invoke_fn_receives_default_backend_when_unset(self):
        """A custom invoke_fn receives the default backend='claude' when the
        caller omits `backend=` entirely.

        This is the most common orchestrator shape (e.g. harness.py's
        dispatch omits `backend=` and relies on the signature default) — a
        regression that dropped the default while guarding the codex-forward
        path would go uncaught without this.
        """
        captured: dict = {}

        async def spy(**kwargs):
            captured.update(kwargs)
            return _make_result()

        await invoke_with_cap_retry(
            None,  # no gate → fast path
            'lbl',
            invoke_fn=spy,
            # backend intentionally omitted — exercises the
            # `backend: str = 'claude'` default on invoke_with_cap_retry.
            prompt='hi',
            system_prompt='sp',
            cwd=Path('.'),
            model='gpt-5.4',
        )

        assert captured.get('backend') == 'claude', (
            f'default backend not forwarded to invoke_fn; captured kwargs: {captured}'
        )

    async def test_claude_default_shape_unchanged_and_no_backend_kwarg(self):
        """Default invoke_claude_agent path: call shape unchanged, no `backend` kwarg.

        Locks out the naive unconditional-forward fix: invoke_claude_agent
        has no `backend` parameter, so passing it would raise TypeError in
        production — breaking the fused-memory reconciliation/curator caller,
        which always dispatches through this default (no invoke_fn) path.
        """
        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=_make_result(),
        ) as mock_invoke:
            await invoke_with_cap_retry(
                None,  # no gate → fast path
                'lbl',
                prompt='hi',
                system_prompt='sp',
                cwd=Path('.'),
                model='opus',
            )

        mock_invoke.assert_awaited_once()
        call_kwargs = mock_invoke.call_args.kwargs
        assert 'backend' not in call_kwargs, (
            f'invoke_claude_agent must never receive a backend kwarg; got: {call_kwargs}'
        )
        assert call_kwargs == {
            'prompt': 'hi',
            'system_prompt': 'sp',
            'cwd': Path('.'),
            'model': 'opus',
            'config_dir': None,
        }, f'invoke_claude_agent call shape changed unexpectedly: {call_kwargs}'

    async def test_claude_default_shape_unchanged_and_no_backend_kwarg_with_gate(self):
        """Gated-path variant: invoke_claude_agent still gets no `backend` kwarg.

        The forwarding guard (``if invoke_fn is not None:`` followed by
        ``invoke_kwargs.setdefault('backend', backend)``) sits once, before
        the no-gate/gate branch, so it should cover both dispatch sites. This
        confirms the gated cap-retry call site — not just the no-gate fast
        path — actually honors it, and pins the gated call shape (adds
        `oauth_token` from the leased slot) so a future change can't silently
        smuggle `backend` in alongside it.
        """
        gate = make_gate_mock(account_count=1)

        with patch(
            'shared.cli_invoke.invoke_claude_agent',
            new_callable=AsyncMock,
            return_value=_make_result(),
        ) as mock_invoke:
            await invoke_with_cap_retry(
                gate,
                'lbl',
                prompt='hi',
                system_prompt='sp',
                cwd=Path('.'),
                model='opus',
            )

        mock_invoke.assert_awaited_once()
        call_kwargs = mock_invoke.call_args.kwargs
        assert 'backend' not in call_kwargs, (
            f'invoke_claude_agent must never receive a backend kwarg (gated path); got: {call_kwargs}'
        )
        assert call_kwargs == {
            'prompt': 'hi',
            'system_prompt': 'sp',
            'cwd': Path('.'),
            'model': 'opus',
            'oauth_token': 'tok',
            'config_dir': None,
        }, f'invoke_claude_agent call shape changed unexpectedly (gated path): {call_kwargs}'


# ── INV-4: the unreadable-transcript storm escape, wiring half (task 4003) ────

_ESCAPE_NEEDLE = 'Transcript UNREADABLE'

# One transcript read made to outlive the fake child, so the starvation the
# class's poll-count preconditions depend on is reproduced on any host.
_STARVATION_STALL_SECS = 0.5

# How long the fake child waits for its poll-count barrier before giving up and
# exiting anyway. ORDERING INVARIANT, stated here and nowhere else: well under
# the 30s startup_grace_secs/absolute_cap_secs these tests pass, so a valve trip
# can never manufacture a spurious escape record or kill, and far under the 300s
# pytest timeout. 10s is ~7x this harness's measured worst case (~0.25s per poll
# under 40-way contention x the 6 polls the largest required_reads needs).
_CHILD_RELEASE_TIMEOUT_SECS = 10.0


def _escape_records(caplog):
    """The storm-escape WARNINGs emitted during a driven watchdog run.

    The WARNING is the product here: `note_unreadable_transcript` deliberately
    keeps no process-wide counter (nothing in production read one), so the log
    record IS the observable and the assertion is made on it directly.
    """
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and _ESCAPE_NEEDLE in r.getMessage()
    ]


@pytest.mark.asyncio
class TestUnreadableTranscriptEscapeWiring:
    """The watchdog loop must surface an unreadable transcript, once, past grace.

    The unit half (test_transcript_unreadable_escape.py) pins the helper. This
    pins that the loop actually calls it, gated on the SAME wall-clock grace the
    startup kill uses, latched to one record per crossing, and only for roles
    configured to have a transcript.

    The escape must not change any kill decision — "NEVER kill on None" stays
    exactly as it is. It only makes the degrade observable.

    DETERMINISM.  The fake child exits on a poll-count handshake, not a timer:
    it blocks until the watchdog has read the transcript `required_reads` times,
    which each test states at its own call site as the precondition its
    `call_count` assertion consumes. The wait is valve-bounded, so a watchdog
    that stops polling fails that assertion instead of hanging the suite. The
    scope-bound test is the exception: nothing can ever hand its barrier a read,
    so it asserts ZERO reads over a valve-bounded lifetime, which is what keeps
    that assertion falsifiable rather than a no-op.

    The child used to live a fixed 0.25s while the watchdog polled at 5ms, which
    made every poll count a race: measured 33-46 polls standalone, but 4/480
    failures under 40-way process contention with counts down to 1 and 5. That
    is the defect, and it is not re-derivable from the code that replaced it.
    Widening the lifetime was the rejected alternative — it buys a bigger
    constant on the same race, and this file's sibling wall-clock bound has been
    widened four times already. The post-fix soak that settled it is recorded on
    task 5112 rather than restated here, where it would read as a live guarantee
    long after the harness moved on.
    """

    @staticmethod
    def _proc(release: asyncio.Event, release_timeout_secs: float):
        """A process that stays pending until the watchdog has polled enough times.

        The child exits on `release`, which `_drive`'s read wrapper sets once
        `required_reads` polls have happened — not on a timer, so no amount of
        host contention can decide how many polls a test observes.

        The wait is bounded, and the TimeoutError SUPPRESSED rather than raised:
        a barrier that never opens must leave the child exiting NORMALLY, so
        `run_cli_subprocess` takes its normal-exit path and the surviving failure is
        the caller's poll-count assertion rather than a spurious `timed_out=True`
        routed through the kill block.
        """
        payload = json.dumps({
            'result': 'ok',
            'subtype': 'success',
            'cost_usd': 0.01,
            'duration_ms': 100,
            'num_turns': 1,
            'session_id': 'sess-escape',
        }).encode()

        async def _communicate(input=None):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(release.wait(), timeout=release_timeout_secs)
            return (payload, b'')

        proc = MagicMock()
        proc.communicate = AsyncMock(side_effect=_communicate)
        proc.terminate = MagicMock()
        proc.kill = MagicMock()
        proc.wait = AsyncMock()
        proc.returncode = 0
        proc.pid = 4003
        return proc

    async def _drive(
        self,
        tmp_path,
        *,
        turns_side_effect,
        required_reads: int,
        config_dir,
        session_id,
        startup_grace_secs=0.0,
        working_idle_secs=None,
        absolute_cap_secs=None,
        release_timeout_secs: float = _CHILD_RELEASE_TIMEOUT_SECS,
    ):
        """Run the watchdog loop at millisecond cadence with a patched transcript read.

        `required_reads` is the caller's stated precondition: the fake child stays
        pending until the watchdog has polled the transcript that many times, or
        until the valve fires. A run that can never produce a read is bounded by
        `release_timeout_secs` alone — pre-setting the barrier instead would end
        the run before the first poll body ever executes, which silently makes
        any `call_count` assertion over it unfalsifiable.
        """
        assert required_reads >= 1, 'a pre-opened barrier makes call_count unfalsifiable'
        loop = asyncio.get_running_loop()
        release = asyncio.Event()
        proc = self._proc(release, release_timeout_secs)

        reads = itertools.count(1)

        def counted_read(*args, **kwargs):
            value = turns_side_effect(*args, **kwargs)
            # The read is dispatched through `asyncio.to_thread`, so this runs on
            # a worker thread and must not touch the Event directly. Re-releasing
            # on later reads is idempotent.
            if next(reads) >= required_reads:
                loop.call_soon_threadsafe(release.set)
            return value

        async def fake_exec(*args, **kwargs):
            return proc

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch('shared.cli_invoke._WATCHDOG_POLL_SECS', 0.005),
            patch('shared.cli_invoke._WATCHDOG_WORKING_POLL_SECS', 0.005),
            patch('shared.cli_invoke._WATCHDOG_MIN_POLL_SECS', 0.001),
            patch(
                'shared.cli_invoke.count_transcript_turns',
                side_effect=counted_read,
            ) as mock_turns,
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=30.0,
                transcript=TranscriptWatch(session_id=session_id, config_dir=config_dir, startup_grace_secs=startup_grace_secs, working_idle_secs=working_idle_secs, absolute_cap_secs=absolute_cap_secs),
            )

        # The process exited normally — no kill decision was taken, which is the
        # invariant the escape must not disturb.
        assert result.timed_out is False, 'the escape must not change the kill decision'
        return mock_turns

    async def test_a_slow_read_cannot_starve_the_poll_count(self, tmp_path, caplog):
        """One slow transcript read must not decide how many polls a test gets.

        Every behavioural test below states a `call_count >= N` precondition, and
        those preconditions used to be a RACE: the fake child lived a fixed
        wall-clock span while `_drive` polls at millisecond cadence, so the count
        was settled by how many times a contended loop got round the watchdog.
        Measured in the low tail of 480 runs under 40-way process contention:
        poll counts of 1, 1, 1 and 5 — `call_count == 1` being exactly the value
        esc-5216-5 reported from the field.

        The mechanism at that tail is ONE read outliving the whole child, so a
        sleep inside the side_effect reproduces it deterministically instead of
        probabilistically: the read is dispatched through `asyncio.to_thread`, so
        the sleep stalls the loop's await exactly the way executor-queue
        saturation does, with no host load required. Same principle the
        stdin-starvation block below already states for its own gap injection —
        the failure is not "load" per se, it is the gap, so the test injects
        exactly the gap.
        """
        import time as _time

        reads = itertools.count(1)

        def _stalling_read(*a, **k):
            if next(reads) == 1:
                _time.sleep(_STARVATION_STALL_SECS)
            return None

        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=_stalling_read,
                required_reads=3,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                startup_grace_secs=30.0,
            )

        assert mock_turns.call_count >= 3, (
            f'a read slower than the child must not decide how many polls this '
            f'class gets: the child has to stay pending until the watchdog has '
            f'actually polled, not until a timer expires; got '
            f'{mock_turns.call_count}'
        )

    async def test_an_unreachable_read_count_releases_the_child_instead_of_hanging(
        self, tmp_path, caplog
    ):
        """An unreachable `required_reads` must fail the assertion, not hang the suite.

        The handshake is only safe if a watchdog that stops polling still ends
        the run. shared/pyproject.toml's timeout block records what the
        alternative costs: a pytest-timeout breach under
        `timeout_method = "signal"` with `--max-worker-restart=0` degrades into
        the "shifting victim" false red, failing whatever unrelated test was on
        the killed xdist worker. A barrier that can hang converts a clean
        per-test red into that, so the valve is what keeps the failure
        attributable to the test that actually broke.

        The barrier here provably cannot open: a readable transcript latches
        `seen_turn` on the first read and the progress extension is off, so the
        loop never reads again — one read, forever short of the count demanded.

        Both assertions are deliberately loose. The property under test is that
        the run ENDED with the barrier still shut; the exact poll count and the
        exact wall clock are scheduling artefacts, and pinning either would put
        this test back on the race the rest of the class exists to remove.
        """
        import time as _time

        unreachable_reads = 5

        started = _time.monotonic()
        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=lambda *a, **k: 1,
                required_reads=unreachable_reads,
                release_timeout_secs=0.05,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                startup_grace_secs=30.0,
            )
        elapsed = _time.monotonic() - started

        assert elapsed < 30.0, (
            f'an unsatisfiable barrier must be released by the valve, not waited '
            f'out at the 300s pytest timeout; the run took {elapsed:.2f}s'
        )
        assert mock_turns.call_count < unreachable_reads, (
            f'the valve must release the child WITHOUT the barrier being '
            f'satisfied, so the surviving failure is the caller\'s own poll-count '
            f'assertion; got {mock_turns.call_count} of the {unreachable_reads} '
            f'polls demanded'
        )

    async def test_escape_fires_once_when_transcript_never_readable(self, tmp_path, caplog):
        """A transcript still unreadable past grace fires the escape exactly once.

        This is the test that would have fired on 2026-07-18. Every poll of every
        recon stage read None for three weeks and nothing said so.

        ONCE, not once per poll: a wedged invocation polls its transcript for the
        whole of a long run, and one WARNING per poll would bury the very signal
        this exists to raise. The caller owns that latch.
        """
        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=lambda *a, **k: None,
                required_reads=3,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                startup_grace_secs=0.0,
            )

        assert mock_turns.call_count >= 3, (
            f'harness must produce several polls for "once" to mean anything; '
            f'got {mock_turns.call_count}'
        )
        records = _escape_records(caplog)
        assert len(records) == 1, (
            f'an always-unreadable transcript must fire exactly one escape over '
            f'{mock_turns.call_count} polls; got {[r.getMessage() for r in records]}'
        )

    async def test_no_escape_inside_grace(self, tmp_path, caplog):
        """An unreadable transcript INSIDE the grace window is silent.

        The gate is wall-clock, and this is the regime it exists to protect: the
        session JSONL does not exist until the CLI writes its first record, and a
        recon stage spawns with fused-memory + escalation MCP servers to
        initialise first. A poll-count gate of 3 would fire ~15s after spawn and
        so emit this WARNING once on every healthy invocation.
        """
        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=lambda *a, **k: None,
                required_reads=3,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                # The driven run is over in milliseconds; nothing may fire inside 30s.
                startup_grace_secs=30.0,
            )

        assert mock_turns.call_count >= 3, (
            f'harness must actually poll for this to mean anything; '
            f'got {mock_turns.call_count}'
        )
        records = _escape_records(caplog)
        assert not records, (
            f'no escape may fire inside grace over {mock_turns.call_count} polls; '
            f'got {[r.getMessage() for r in records]}'
        )

    async def test_no_escape_when_transcript_readable(self, tmp_path, caplog):
        """A readable transcript never fires the escape, even with grace at zero."""
        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=lambda *a, **k: 1,
                required_reads=1,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                startup_grace_secs=0.0,
            )

        assert mock_turns.call_count >= 1, (
            f'a run that never read the transcript proves nothing about the escape; '
            f'got {mock_turns.call_count} polls'
        )
        records = _escape_records(caplog)
        assert not records, (
            f'a readable transcript must not fire; got {[r.getMessage() for r in records]}'
        )

    async def test_latch_clears_on_a_readable_read(self, tmp_path, caplog):
        """A relapse after a readable read is a NEW crossing and fires again.

        Alternates None/1 with the progress extension engaged, so ``seen_turn``
        latches on the first readable poll and the loop keeps reading every poll
        via the extension branch (without the extension it would short-circuit
        all further reads and the alternation would be untestable). The idle and
        absolute bounds are far beyond this run's length, so no kill is in play.
        """
        alternating = itertools.cycle([None, 1])
        with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
            mock_turns = await self._drive(
                tmp_path,
                turns_side_effect=lambda *a, **k: next(alternating),
                required_reads=6,
                config_dir=tmp_path / 'cfg',
                session_id='sid',
                startup_grace_secs=0.0,
                working_idle_secs=30.0,
                absolute_cap_secs=30.0,
            )

        assert mock_turns.call_count >= 6, (
            f'need several alternations for this to mean anything; '
            f'got {mock_turns.call_count} polls'
        )
        records = _escape_records(caplog)
        assert len(records) >= 2, (
            f'each relapse after a readable read is a new crossing; got '
            f'{[r.getMessage() for r in records]} over {mock_turns.call_count} polls'
        )

    async def test_no_escape_without_config_dir_or_session_id(self, tmp_path, caplog):
        """A role with no transcript configured is out of scope and never fires.

        The watchdog never reads a transcript for such a role, so its Nones mean
        nothing — counting them would be noise, not signal. This is the scope
        bound from the amendment.

        The child's lifetime here is bounded by the valve rather than by the
        handshake: a run that can never read has nothing to hand the barrier, so
        pre-setting it would end the run before the first poll body and take this
        assertion's power with it.
        """
        for config_dir, session_id in (
            (None, 'sid'),
            (tmp_path / 'cfg', None),
            (None, None),
        ):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger='shared.cli_invoke'):
                mock_turns = await self._drive(
                    tmp_path,
                    turns_side_effect=lambda *a, **k: None,
                    required_reads=1,
                    release_timeout_secs=0.25,
                    config_dir=config_dir,
                    session_id=session_id,
                    startup_grace_secs=0.0,
                )

            assert mock_turns.call_count == 0, (
                f'no transcript read is expected for config_dir={config_dir!r} '
                f'session_id={session_id!r}; got {mock_turns.call_count} calls'
            )
            records = _escape_records(caplog)
            assert not records, (
                f'must not fire for config_dir={config_dir!r} session_id={session_id!r}; '
                f'got {[r.getMessage() for r in records]}'
            )


# ── stdin-starvation race (task 3147 / esc-3118-1) ───────────────────────────
#
# The confirmed root cause of the pre-turn `CLI_INPUT_REJECTED` burst: the
# spawn path handed the child a bare PIPE and left the prompt bytes to be
# written by the EVENT LOOP after `execve`.  The claude CLI gives up on an
# empty stdin after ~3s and exits on argument validation, so any event-loop
# stall >= that deadline in the window between exec and the parent's write
# silently loses the run (turns=0, cost=0, timed_out=False).
#
# These tests reproduce that gap deterministically rather than probabilistically
# (see the module's design note in cli_invoke._materialize_stdin): the failure
# is not "load" per se, it is ">=3s of wall clock between child exec and the
# parent's stdin write", so the tests inject exactly that gap.

# The stubs and the loop-starving exec fake live in shared.testing_stdin —
# ONE definition, importable from either package's suite.  Their stderr is
# coupled to CLI_INPUT_REQUIRED_MARKERS by an import-time check in that module.


@pytest.mark.asyncio
class TestStdinStarvationRace:
    """The prompt reaches the child even when the parent's loop stalls after spawn."""

    @pytest.mark.timeout(30)
    async def test_prompt_delivered_when_event_loop_starved_after_spawn(self, tmp_path):
        """A 1.0s post-spawn loop stall must not cost the child its prompt.

        RED before task 3147: the payload was written by the loop via
        ``communicate(input=...)``, so the stalled parent missed the stub's
        deadline and the child exited on argument validation with empty stdout.
        """
        stub = tmp_path / 'stub_cli.py'
        stub.write_text(STDIN_STARVATION_STUB)

        payload = b'X' * 4242

        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            side_effect=make_starving_exec(1.0),
        ):
            result = await run_cli_subprocess(
                [sys.executable, str(stub)], tmp_path, env={},
                backend='claude', model='stub', timeout_seconds=20.0, stdin_data=payload,
                transcript=TranscriptWatch(),
            )

        assert result.returncode == 0, (
            f'stub CLI rejected the invocation; stderr={result.stderr!r}'
        )
        # The child received the WHOLE payload, not a truncated prefix.
        assert result.stdout.strip() == f'GOT:{len(payload)}'
        # Neither production marker line may appear.
        assert 'no stdin data received' not in result.stderr
        assert 'Input must be provided' not in result.stderr

    @pytest.mark.timeout(60)
    async def test_concurrent_starved_spawns_each_receive_their_own_payload(self, tmp_path):
        """8 concurrent spawns under ONE starved loop each get their own payload.

        This is the "under load" coverage: genuine concurrency, used to prove
        payload ISOLATION rather than to trigger the timing race (which the
        injected loop block already makes deterministic).

        RED against two plausible-but-wrong implementations:
          * a pre-filled ``os.pipe()`` fix — every payload here exceeds the
            65536-byte default pipe capacity, so ``os.write`` would block the
            parent before spawn with no reader attached and deadlock until this
            test's timeout;
          * any shared or module-level scratch buffer — the payloads have
            distinct lengths AND distinct content, and each result is matched
            back to its own invocation by digest.
        """
        stub = tmp_path / 'digest_cli.py'
        stub.write_text(STDIN_DIGEST_STUB)

        # Distinct length AND distinct fill byte; every one >65536.
        payloads = [bytes([65 + i]) * (70_000 + i * 1_000) for i in range(8)]

        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            side_effect=make_starving_exec(0.5),
        ):
            results = await asyncio.gather(*[
                run_cli_subprocess(
                    [sys.executable, str(stub)], tmp_path, env={},
                    backend='claude', model=f'stub-{i}', timeout_seconds=40.0, stdin_data=payload,
                    transcript=TranscriptWatch(),
                )
                for i, payload in enumerate(payloads)
            ])

        for i, (payload, result) in enumerate(zip(payloads, results, strict=True)):
            expected = f'GOT:{len(payload)}:{hashlib.sha256(payload).hexdigest()[:16]}'
            assert result.returncode == 0, (
                f'spawn {i} rejected the invocation; stderr={result.stderr!r}'
            )
            assert result.stdout.strip() == expected, (
                f'spawn {i} received the wrong payload — expected {expected}, '
                f'got {result.stdout.strip()!r} (cross-wired or truncated)'
            )

    @pytest.mark.timeout(30)
    async def test_stdin_survives_govern_and_nice_wrapper_chain(self, tmp_path):
        """The pre-materialized payload survives the govern → nice → CLI exec chain.

        The cpu-govern wrapper was named as a suspect for the original race and
        was REFUTED as its cause (it is inert in the live deployment:
        ``cpu_governance.exec_path`` is unset, so ``_cpu_govern_prefix`` emits
        nothing).  But it remains a live risk to the FIX: ``cpu-governed-exec.sh``
        execs ``systemd-run --user --scope``, and an exec chain that re-opened or
        redirected fd 0 would silently destroy the pre-materialized payload.

        The DF_AGENT_* pop assertions are kept alongside so the govern/nice env
        contract stays pinned next to the stdin one.
        """
        stub = tmp_path / 'stub_cli.py'
        stub.write_text(STDIN_STARVATION_STUB)

        govern = tmp_path / 'cpu-governed-exec.sh'
        govern.write_text('#!/bin/sh\n# consume the `--role <role> --` contract, then exec in place\nshift 3\nexec "$@"\n')
        govern.chmod(0o755)

        payload = b'Z' * 4242
        captured_args: list = []
        captured_kwargs: dict = {}
        starving = make_starving_exec(1.0)

        async def capturing_starving_exec(*args, **kwargs):
            captured_args.extend(args)
            captured_kwargs.update(kwargs)
            return await starving(*args, **kwargs)

        env = {
            'DF_AGENT_CPU_GOVERN': str(govern),
            'DF_AGENT_CPU_NICE': '10',
            # `nice` is resolved by /bin/sh from the child's PATH.
            'PATH': os.environ.get('PATH', ''),
        }

        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            side_effect=capturing_starving_exec,
        ):
            result = await run_cli_subprocess(
                [sys.executable, str(stub)], tmp_path, env=env,
                backend='claude', model='stub', timeout_seconds=20.0, stdin_data=payload,
                transcript=TranscriptWatch(),
            )

        # The wrapper chain really was in play (govern outermost, nice inner).
        assert captured_args[:7] == [
            str(govern), '--role', 'task', '--', 'nice', '-n', '10',
        ], f'expected govern-outermost nice-inner prefix; got {captured_args[:7]}'

        assert result.returncode == 0, (
            f'stub CLI rejected the invocation through the wrapper chain; '
            f'stderr={result.stderr!r}'
        )
        assert result.stdout.strip() == f'GOT:{len(payload)}'
        assert 'no stdin data received' not in result.stderr

        # Both DF_* keys stripped from the child env.
        child_env = captured_kwargs.get('env', {})
        assert 'DF_AGENT_CPU_GOVERN' not in child_env
        assert 'DF_AGENT_CPU_NICE' not in child_env

    async def test_none_stdin_data_still_inherits_stdin(self, tmp_path):
        """stdin_data=None must still spawn with stdin=None (inherited).

        Pins the contract run_cli_subprocess's own docstring states — "``None``
        leaves stdin inherited from the parent".  Without it, a
        refactor that unconditionally materialized (handing the child an EMPTY
        temp file) would hand every stdin_data=None caller instant EOF on fd 0
        instead of the parent's own stdin, and nothing here would notice:
        test_proc_tree_populated_on_real_timeout spawns a real `sleep 30`,
        which neither reads stdin nor cares what it is.
        """
        captured_kwargs: dict = {}

        async def fake_exec(*args, **kwargs):
            captured_kwargs.update(kwargs)
            proc = MagicMock()
            proc.communicate = AsyncMock(return_value=(b'', b''))
            proc.returncode = 0
            proc.terminate = MagicMock()
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            return proc

        with patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec):
            await run_cli_subprocess(
                ['true'], tmp_path, env={},
                backend='claude', model='stub', timeout_seconds=20.0, stdin_data=None,
                transcript=TranscriptWatch(),
            )

        assert 'stdin' in captured_kwargs
        assert captured_kwargs['stdin'] is None, (
            f'stdin_data=None must inherit stdin; got {captured_kwargs["stdin"]!r}'
        )


class TestMaterializeStdin:
    """The helper's two deliberate, load-bearing promises (task 3147).

    Both are asserted in ``_materialize_stdin``'s docstring and neither was
    otherwise executed by any test, so a refactor could have quietly dropped
    either one with the whole suite still green.
    """

    def test_write_failure_propagates_and_closes_the_file(self):
        """An OSError mid-write escapes, with the fd already closed.

        "Raises rather than falling back to ``stdin=PIPE``" is grounded in the
        ``no-silent-fail-soft`` design invariant: an ``except OSError: return
        None`` fallback would reinstate the bare PIPE — and therefore the exact
        task-3147 race — in precisely the degraded conditions (disk pressure,
        exhausted fds) where the event loop is most likely to be stalled.

        The fd-leak half is asserted on the REAL file object's ``.closed``
        rather than by counting ``/proc/self/fd`` entries: it is the same fact,
        stated directly, and immune to an unrelated fd opened by pytest between
        the two counts.
        """
  # SIM115: the whole point is a handle that outlives the `with` —
        # it must still be inspectable (`.closed`) after the call under test.
        real = tempfile.TemporaryFile()  # noqa: SIM115
        try:
            proxy = MagicMock(wraps=real)
            proxy.write.side_effect = OSError(28, 'No space left on device')

            with (
                patch('shared.cli_invoke.tempfile.TemporaryFile', return_value=proxy),
                pytest.raises(OSError),
            ):
                _materialize_stdin(b'payload')

            proxy.close.assert_called_once()
            assert real.closed, (
                '_materialize_stdin leaked the fd on the write-failure path'
            )
        finally:
            if not real.closed:
                real.close()

    def test_tempfile_creation_failure_propagates(self):
        """Fd exhaustion at creation raises too — no fallback arm anywhere."""
        with (
            patch(
                'shared.cli_invoke.tempfile.TemporaryFile',
                side_effect=OSError(24, 'Too many open files'),
            ),
            pytest.raises(OSError),
        ):
            _materialize_stdin(b'payload')

    def test_child_receives_a_read_only_unlinked_fd(self):
        """The fd handed to the child is O_RDONLY, unlinked, and at offset 0.

        ``tempfile.TemporaryFile()`` opens ``O_RDWR``, and fd 0 is inherited by
        the child's whole subtree (bwrap, the systemd-run scope, nice, the CLI,
        and every tool the agent spawns).  The pipe this replaced gave the child
        a read-only end, so the narrowing keeps that capability unchanged.
        """
        f = _materialize_stdin(b'payload')
        try:
            accmode = fcntl.fcntl(f.fileno(), fcntl.F_GETFL) & os.O_ACCMODE
            assert accmode == os.O_RDONLY, (
                f'child stdin is writable (accmode={accmode}); the agent subtree '
                f'can write to its own prompt'
            )
            # Still O_TMPFILE-unlinked: no name in the filesystem namespace.
            assert os.readlink(f'/proc/self/fd/{f.fileno()}').endswith('(deleted)')
            assert f.tell() == 0
            assert f.read() == b'payload'
        finally:
            f.close()

    def test_read_only_narrowing_is_best_effort(self, caplog):
        """A failed narrowing degrades to the read-write fd, loudly.

        The narrowing is defense-in-depth; the race-closing invariant (payload
        resident in the kernel before execve) holds either way.  So a host
        where ``/proc`` is unavailable must still spawn — it must NOT lose every
        agent — and it must say so rather than degrade silently.
        """
        with (
            caplog.at_level(logging.WARNING),
            patch('shared.cli_invoke.open', side_effect=OSError(2, 'No such file')),
        ):
            f = _materialize_stdin(b'payload')
        try:
            assert f.tell() == 0, 'fallback handle is not rewound'
            assert f.read() == b'payload', 'fallback handle lost the payload'
        finally:
            f.close()

        assert any(
            'read-only fd' in r.message for r in caplog.records
        ), f'narrowing was skipped silently; records={[r.message for r in caplog.records]}'


# ── Exact model id from the transcript (task 4826) ──────────────────────────

class TestDetectTranscriptModelId:
    """``detect_transcript_model_id(records)`` — the pure model-id detector.

    Answers "which model actually served this run?" from already-parsed
    transcript records, so it is unit-testable with no filesystem and can be
    called from the normal-exit seam that has already read them.
    """

    def test_reads_the_nested_message_model(self):
        """The real CLI shape nests it under ``record['message']['model']``."""
        records = [
            {'type': 'user', 'message': {'role': 'user'}},
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'

    def test_reads_the_flat_model(self):
        """A flat ``record['model']`` is accepted too, mirroring _content_blocks."""
        records = [{'type': 'assistant', 'model': 'claude-sonnet-5'}]
        assert detect_transcript_model_id(records) == 'claude-sonnet-5'

    def test_nested_wins_over_flat(self):
        records = [
            {
                'type': 'assistant',
                'model': 'claude-sonnet-5',
                'message': {'model': 'claude-opus-5'},
            },
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'

    def test_returns_the_last_of_several_differing_ids(self):
        """A run that fails over or is downgraded mid-flight ends on the model
        that actually produced the final output — that is the one to attribute."""
        records = [
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
            {'type': 'user', 'message': {'role': 'user'}},
            {'type': 'assistant', 'message': {'model': 'claude-sonnet-5'}},
        ]
        assert detect_transcript_model_id(records) == 'claude-sonnet-5'

    def test_skips_the_synthetic_sentinel(self):
        """``<synthetic>`` is not a model — the nearest real id is returned."""
        records = [
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
            {'type': 'assistant', 'message': {'model': '<synthetic>'}},
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'

    def test_synthetic_only_returns_none(self):
        """The observed stub-transcript shape: no real id was ever served."""
        records = [
            {'type': 'assistant', 'message': {'model': '<synthetic>'}},
            {'type': 'assistant', 'message': {'model': '<synthetic>'}},
        ]
        assert detect_transcript_model_id(records) is None

    def test_empty_records_return_none(self):
        assert detect_transcript_model_id([]) is None

    def test_no_assistant_records_return_none(self):
        records = [
            {'type': 'user', 'message': {'model': 'claude-opus-5'}},
            {'type': 'system', 'model': 'claude-opus-5'},
        ]
        assert detect_transcript_model_id(records) is None

    def test_non_dict_record_is_skipped_not_raised(self):
        records = [
            'not a dict',
            None,
            42,
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'

    def test_non_string_and_empty_values_are_skipped(self):
        records = [
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
            {'type': 'assistant', 'message': {'model': ''}},
            {'type': 'assistant', 'message': {'model': 123}},
            {'type': 'assistant', 'message': {'model': None}},
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'

    def test_assistant_record_without_a_model_is_skipped(self):
        records = [
            {'type': 'assistant', 'message': {'model': 'claude-opus-5'}},
            {'type': 'assistant', 'message': {'role': 'assistant'}},
            {'type': 'assistant'},
        ]
        assert detect_transcript_model_id(records) == 'claude-opus-5'


class TestTranscriptModelIdForSession:
    """``transcript_model_id_for_session(config_dir, session_id)`` — the wrapper.

    Mirrors ``ended_awaiting_background_for_session``: delegate to
    ``read_transcript_records``, fail safe to None, never raise.
    """

    def _write_transcript(self, base: Path, session_id: str, lines: list[str]) -> Path:
        slug_dir = base / 'projects' / 'myproject'
        slug_dir.mkdir(parents=True, exist_ok=True)
        transcript = slug_dir / f'{session_id}.jsonl'
        transcript.write_text('\n'.join(lines) + '\n')
        return transcript

    def test_finds_the_id_on_disk(self, tmp_path):
        sid = 'sess-model-001'
        self._write_transcript(
            tmp_path,
            sid,
            [
                json.dumps({'type': 'system', 'content': 'init'}),
                json.dumps({'type': 'assistant', 'message': {'model': 'claude-opus-5'}}),
            ],
        )
        assert transcript_model_id_for_session(tmp_path, sid) == 'claude-opus-5'

    def test_absent_transcript_returns_none(self, tmp_path):
        (tmp_path / 'projects' / 'myproject').mkdir(parents=True, exist_ok=True)
        assert transcript_model_id_for_session(tmp_path, 'sess-absent') is None

    def test_truncated_trailing_line_is_tolerated(self, tmp_path):
        """A SIGKILL-truncated final line must not lose the id already recorded."""
        sid = 'sess-model-002'
        self._write_transcript(
            tmp_path,
            sid,
            [
                json.dumps({'type': 'assistant', 'message': {'model': 'claude-sonnet-5'}}),
                '{"type": "assistant", "message": {"model": "claude-op',  # truncated
            ],
        )
        assert transcript_model_id_for_session(tmp_path, sid) == 'claude-sonnet-5'

    def test_transcript_with_no_model_returns_none(self, tmp_path):
        sid = 'sess-model-003'
        self._write_transcript(
            tmp_path,
            sid,
            [json.dumps({'type': 'user', 'content': 'hi'})],
        )
        assert transcript_model_id_for_session(tmp_path, sid) is None


# ── model_id threaded from transcript onto AgentResult (task 4826) ──────────


def _write_model_transcript(config_dir: Path, session_id: str, records: list[dict]) -> None:
    slug_dir = config_dir / 'projects' / 'slug-model'
    slug_dir.mkdir(parents=True, exist_ok=True)
    (slug_dir / f'{session_id}.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in records) + '\n'
    )


def _normal_exit_proc(stdout: bytes = _CLAUDE_VALID_JSON_STDOUT.encode()) -> MagicMock:
    proc = MagicMock()
    proc.communicate = AsyncMock(return_value=(stdout, b''))
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    proc.returncode = 0
    proc.pid = 12345
    return proc


def _sigkill_proc() -> MagicMock:
    proc = MagicMock()
    proc.communicate = AsyncMock(side_effect=TimeoutError)
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    proc.returncode = None
    proc.pid = 12345
    return proc


# Two assistant turns served by a real model, the second of which launches a
# background Bash command the CLI confirms and nothing reaps — so ONE transcript
# yields all three normal-exit signals at once: transcript_turns == 2,
# ended_awaiting_background is True, model_id == 'claude-opus-5'.
_MODEL_AND_ABANDONED_LAUNCH_RECORDS = [
    {'type': 'user', 'message': {'role': 'user', 'content': 'go'}},
    assistant_record(
        [{'type': 'text', 'text': 'kick off the long build'}], model='claude-opus-5'
    ),
    assistant_record([bash_launch(command='./long-build.sh')], model='claude-opus-5'),
    bg_launch_result(),
]


class TestModelIdFieldDefaults:
    def test_subprocess_result_defaults_model_id_none(self):
        r = SubprocessResult(stdout='', stderr='', returncode=0, duration_ms=10)
        assert r.model_id is None

    def test_agent_result_defaults_model_id_none(self):
        r = AgentResult(success=True, output='ok')
        assert r.model_id is None


class TestParseClaudeOutputPropagatesModelId:
    """``model_id`` reaches AgentResult on EVERY ``parse_claude_output`` branch.

    The empty-output branch matters most: a cap-killed or timed-out run
    frequently lands there, and that is exactly the run whose served model a
    saturation analysis needs to attribute.
    """

    @pytest.mark.parametrize(
        'stdout,returncode,timed_out',
        [
            ('', -15, True),
            ('not valid json', 1, False),
            (_CLAUDE_VALID_JSON_STDOUT, 0, False),
        ],
        ids=['empty_stdout', 'json_decode_error', 'normal_parse'],
    )
    def test_model_id_propagates(self, stdout, returncode, timed_out):
        sub = SubprocessResult(
            stdout=stdout, stderr='', returncode=returncode, duration_ms=100,
            timed_out=timed_out, model_id='claude-sonnet-5',
        )
        assert parse_claude_output(sub).model_id == 'claude-sonnet-5'

    @pytest.mark.parametrize(
        'stdout,returncode',
        [('', 1), ('not valid json', 1), (_CLAUDE_VALID_JSON_STDOUT, 0)],
        ids=['empty_stdout', 'json_decode_error', 'normal_parse'],
    )
    def test_model_id_defaults_to_none(self, stdout, returncode):
        sub = SubprocessResult(stdout=stdout, stderr='', returncode=returncode, duration_ms=100)
        assert parse_claude_output(sub).model_id is None

    def test_model_id_is_not_the_caller_alias(self):
        """The exact served id is carried verbatim; it is never back-filled
        from the caller-supplied lineage alias the envelope knows nothing of."""
        sub = SubprocessResult(
            stdout=_CLAUDE_VALID_JSON_STDOUT, stderr='', returncode=0, duration_ms=100,
            model_id='claude-opus-5',
        )
        agent = parse_claude_output(sub)
        assert agent.model_id == 'claude-opus-5'
        assert agent.model_id != 'opus'


@pytest.mark.asyncio
class TestRunSubprocessStampsModelId:
    """``run_cli_subprocess`` derives ``model_id`` from the on-disk transcript.

    The normal-exit read count is NOT asserted here: the single-read property
    for this seam is owned by
    ``test_cli_invoke_transcript_offloop.py::TestNormalExitReadOffLoop``.
    """

    async def test_normal_exit_stamps_model_id_alongside_existing_signals(self, tmp_path):
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        _write_model_transcript(cfg_dir, sid, _MODEL_AND_ABANDONED_LAUNCH_RECORDS)

        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            AsyncMock(return_value=_normal_exit_proc()),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir),
            )

        assert result.timed_out is False
        assert result.model_id == 'claude-opus-5'
        assert result.transcript_turns == 2
        assert result.ended_awaiting_background is True

    async def test_normal_exit_model_id_none_without_config_dir(self, tmp_path):
        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            AsyncMock(return_value=_normal_exit_proc()),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=str(uuid.uuid4()), config_dir=None),
            )

        assert result.model_id is None
        assert result.transcript_turns is None
        assert result.ended_awaiting_background is False

    async def test_normal_exit_model_id_none_without_session_id(self, tmp_path):
        cfg_dir = tmp_path / 'cfg'
        cfg_dir.mkdir()
        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            AsyncMock(return_value=_normal_exit_proc()),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=None, config_dir=cfg_dir),
            )

        assert result.model_id is None
        assert result.transcript_turns is None
        assert result.ended_awaiting_background is False

    async def test_normal_exit_model_id_none_when_transcript_missing(self, tmp_path):
        cfg_dir = tmp_path / 'cfg'
        (cfg_dir / 'projects' / 'slug-model').mkdir(parents=True)
        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            AsyncMock(return_value=_normal_exit_proc()),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=str(uuid.uuid4()), config_dir=cfg_dir),
            )

        assert result.model_id is None
        assert result.transcript_turns is None
        assert result.ended_awaiting_background is False

    async def test_normal_exit_model_id_none_when_transcript_has_no_model(self, tmp_path):
        """A transcript with turns but no model field leaves model_id None
        while transcript_turns is still counted."""
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        _write_model_transcript(
            cfg_dir, sid,
            [{'type': 'assistant', 'content': 'turn 1'}, {'type': 'assistant', 'content': 'turn 2'}],
        )
        with patch(
            'shared.cli_invoke.asyncio.create_subprocess_exec',
            AsyncMock(return_value=_normal_exit_proc()),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=5.0,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir),
            )

        assert result.model_id is None
        assert result.transcript_turns == 2
        assert result.ended_awaiting_background is False

    async def test_timeout_path_stamps_model_id_without_disturbing_turns(self, tmp_path):
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        _write_model_transcript(
            cfg_dir, sid,
            [
                {'type': 'system', 'content': 'init'},
                {'type': 'assistant', 'message': {'model': 'claude-sonnet-5'}},
                {'type': 'user', 'content': 'reply'},
                {'type': 'assistant', 'message': {'model': 'claude-sonnet-5'}},
                {'type': 'assistant', 'message': {'model': '<synthetic>'}},
            ],
        )

        with (
            patch(
                'shared.cli_invoke.asyncio.create_subprocess_exec',
                AsyncMock(return_value=_sigkill_proc()),
            ),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir),
            )

        assert result.timed_out is True
        assert result.model_id == 'claude-sonnet-5'
        assert result.transcript_turns == 3

    async def test_timeout_path_model_id_none_without_session_id(self, tmp_path):
        with (
            patch(
                'shared.cli_invoke.asyncio.create_subprocess_exec',
                AsyncMock(return_value=_sigkill_proc()),
            ),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            result = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(session_id=None, config_dir=tmp_path),
            )

        assert result.timed_out is True
        assert result.model_id is None
        assert result.transcript_turns is None

    async def test_model_id_survives_parse_on_timeout_path(self, tmp_path):
        """End-to-end: a SIGKILLed run lands on the empty-output parse branch
        and still carries the served model id to AgentResult."""
        sid = str(uuid.uuid4())
        cfg_dir = tmp_path / 'cfg'
        _write_model_transcript(
            cfg_dir, sid, [{'type': 'assistant', 'message': {'model': 'claude-opus-5'}}],
        )

        with (
            patch(
                'shared.cli_invoke.asyncio.create_subprocess_exec',
                AsyncMock(return_value=_sigkill_proc()),
            ),
            patch('shared.cli_invoke.terminate_process_group', new_callable=AsyncMock),
        ):
            sub = await run_cli_subprocess(
                ['fake'], cwd=tmp_path, env={},
                backend='claude', model='opus', timeout_seconds=0.1,
                transcript=TranscriptWatch(session_id=sid, config_dir=cfg_dir),
            )

        agent = parse_claude_output(sub)
        assert agent.subtype == 'error_timeout_killed_with_progress'
        assert agent.model_id == 'claude-opus-5'


# ── classify_cap_kill: was this run ended by a configured ceiling? (task 4826) ─


def _cap_result(**overrides: Any) -> AgentResult:
    fields: dict[str, Any] = {'success': False, 'output': ''}
    fields.update(overrides)
    return AgentResult(**fields)


class TestClassifyCapKill:
    """``classify_cap_kill(result, *, budget_usd, max_turns, backend)`` names
    which configured ceiling ended a run — ``'budget'`` | ``'turns'`` — or None.

    The CLI subtype is authoritative; the numeric comparison is only a
    fallback for a FAILED claude run whose subtype is inconclusive.
    """

    @pytest.mark.parametrize(
        'subtype,expected',
        [('error_max_budget_usd', CapReason.BUDGET), ('error_max_turns', CapReason.TURNS)],
    )
    def test_returns_the_cap_reason_vocabulary(self, subtype, expected):
        reason = classify_cap_kill(_cap_result(subtype=subtype), budget_usd=5.0, max_turns=50)
        assert reason is expected

    @pytest.mark.parametrize('backend', ['codex', 'gemini', 'pi'])
    def test_non_claude_failed_run_past_both_ceilings_is_not_a_cap_kill(self, backend):
        """codex/gemini/pi enforce neither ceiling, so no ceiling ended a run of
        theirs however far its (estimated) cost or turn count went past one."""
        result = _cap_result(subtype='', cost_usd=9.0, turns=80)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50, backend=backend) is None

    def test_claude_is_the_default_backend(self):
        result = _cap_result(subtype='', cost_usd=9.0, turns=3)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == CapReason.BUDGET

    def test_budget_subtype_is_budget(self):
        result = _cap_result(subtype='error_max_budget_usd', cost_usd=5.01)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=100) == 'budget'

    def test_turns_subtype_is_turns(self):
        result = _cap_result(subtype='error_max_turns', turns=100)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=100) == 'turns'

    def test_budget_subtype_holds_with_no_ceilings_known(self):
        result = _cap_result(subtype='error_max_budget_usd')
        assert classify_cap_kill(result, budget_usd=None, max_turns=None) == 'budget'

    def test_turns_subtype_holds_with_no_ceilings_known(self):
        result = _cap_result(subtype='error_max_turns')
        assert classify_cap_kill(result, budget_usd=None, max_turns=None) == 'turns'

    def test_budget_subtype_outranks_contradicting_arithmetic(self):
        """Cost far under the budget and turns AT the turn ceiling: the
        subtype still says budget, and the subtype wins."""
        result = _cap_result(subtype='error_max_budget_usd', cost_usd=0.10, turns=50)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'budget'

    def test_turns_subtype_outranks_contradicting_arithmetic(self):
        """Cost OVER the budget, which the fallback would call 'budget': the
        subtype says turns, and the subtype wins."""
        result = _cap_result(subtype='error_max_turns', cost_usd=9.0, turns=3)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'turns'

    def test_turns_subtype_counts_even_when_schema_salvaged(self):
        """A schema-salvaged run is reported success=True, but the CLI still
        ended it at the turn ceiling — the subtype is not gated on success."""
        result = _cap_result(
            success=True, subtype='error_max_turns', schema_salvaged=True, turns=50,
        )
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'turns'

    def test_successful_run_at_both_ceilings_is_not_a_cap_kill(self):
        """The false-positive guard: a healthy run that spends its full budget
        and uses every turn finished on its own terms."""
        result = _cap_result(success=True, subtype='success', cost_usd=5.0, turns=50)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) is None

    def test_successful_run_over_both_ceilings_is_not_a_cap_kill(self):
        result = _cap_result(success=True, subtype='success', cost_usd=7.5, turns=80)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) is None

    def test_plain_failure_under_ceilings_is_not_a_cap_kill(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=0.4, turns=3)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) is None

    def test_failed_run_over_budget_with_inconclusive_subtype_is_budget(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=5.2, turns=3)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'budget'

    def test_failed_run_over_turns_with_inconclusive_subtype_is_turns(self):
        result = _cap_result(subtype='', cost_usd=0.4, turns=51)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'turns'

    def test_budget_wins_when_both_fallbacks_fire(self):
        """Documented precedence: when a failed run is over BOTH ceilings with
        an inconclusive subtype, the budget ceiling is reported."""
        result = _cap_result(subtype='error_during_execution', cost_usd=6.0, turns=60)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'budget'

    def test_exact_budget_equality_is_a_hit(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=5.0, turns=3)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'budget'

    def test_exact_turns_equality_is_a_hit(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=0.4, turns=50)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=50) == 'turns'

    def test_none_budget_disables_the_budget_fallback(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=1_000.0, turns=3)
        assert classify_cap_kill(result, budget_usd=None, max_turns=50) is None

    def test_none_budget_falls_through_to_the_turns_fallback(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=1_000.0, turns=50)
        assert classify_cap_kill(result, budget_usd=None, max_turns=50) == 'turns'

    def test_none_max_turns_disables_the_turns_fallback(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=0.4, turns=10_000)
        assert classify_cap_kill(result, budget_usd=5.0, max_turns=None) is None

    def test_both_ceilings_none_never_raises(self):
        result = _cap_result(subtype='error_during_execution', cost_usd=1_000.0, turns=10_000)
        assert classify_cap_kill(result, budget_usd=None, max_turns=None) is None
