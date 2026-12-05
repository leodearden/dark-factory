"""Exhaustive tests for invoke_with_cap_retry — cap detection, failover, resume,
cooldown backoff, budget enforcement, cost-store integration, and edge cases.

Covers every branch in shared.cli_invoke.invoke_with_cap_retry (lines 136-274).
"""

from __future__ import annotations

import inspect
import itertools
import json
import logging
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, call, patch

import pytest
from _usage_gate_test_helpers import make_gate as _shared_make_gate
from _usage_gate_test_helpers import scripted_invoke

import shared.cli_invoke as cli_invoke_module
from shared.cap_markers import REAL_CLI_CAP_HIT_MESSAGES
from shared.claude_endpoint import ClaudeEndpoint
from shared.cli_invoke import (
    _CAP_HIT_COOLDOWN_SECS,
    _MAX_CAP_COOLDOWN_SECS,
    CAP_HIT_RESUME_PROMPT,
    CRASH_RECOVERY_RESUME_PROMPT,
    PROGRESS_TIMEOUT_RESUME_PROMPT,
    AgentResult,
    AllAccountsCappedException,
    invoke_with_cap_retry,
)
from shared.config_dir import TaskConfigDir
from shared.invocation_outcome import (
    OK,
    AuthFailed,
    CapHit,
    CliLocalError,
    Failure,
    NearCap,
    ZeroOutputWedge,
)
from shared.testing import make_gate_mock
from shared.testing_resume_rejection import measured_resume_rejection
from shared.usage_gate import (
    AccountLease,
    AccountPhase,
    AccountState,
    InvokeSlot,
    SessionBudgetExhausted,
    UsageGate,
)

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_gate(account_names: list[str], **kwargs) -> UsageGate:
    """Create a UsageGate with fake accounts, probe disabled.

    Thin wrapper over the shared ``_usage_gate_test_helpers.make_gate`` that
    pins cap_retry's historical default: ``UsageCapConfig.wait_for_reset``
    stays ``True`` here (every cap_retry call site omits the kwarg), whereas
    the scope suites force it ``False``. Construction is otherwise identical
    -- the shared helper's ``UsageGate(config, cost_store=None)`` matches the
    old local ``UsageGate(config)`` -- so every existing call site is
    byte-preserved.
    """
    kwargs.setdefault('wait_for_reset', True)
    return _shared_make_gate(account_names, **kwargs)


def make_result(
    success: bool = True,
    output: str = 'done',
    session_id: str = '',
    stderr: str = '',
    cost_usd: float = 0.5,
    **kw,
) -> AgentResult:
    return AgentResult(
        success=success,
        output=output,
        session_id=session_id,
        stderr=stderr,
        cost_usd=cost_usd,
        **kw,
    )


def make_cap_result(
    output: str = REAL_CLI_CAP_HIT_MESSAGES[0],
    session_id: str = '',
    **kw,
) -> AgentResult:
    """A genuine cap: the CLI reports it as a failed turn carrying the banner."""
    return make_result(success=False, output=output, session_id=session_id, **kw)


def make_auth_rejected_result(status: int) -> AgentResult:
    """A provider's rejection of the presented credential: an HTTP status, no turn, no cost."""
    return make_result(
        success=False, output='Error: Turn execution failed',
        api_error_status=status, cost_usd=0.0, turns=0, duration_ms=3000,
    )


def _mock_gate(**overrides) -> MagicMock:
    """Build a mock ``UsageGate`` wired for ``invoke_slot()`` — see
    :func:`shared.testing.make_gate_mock`, which this now simply delegates to.

    Was a ~110-line near-verbatim copy of that shipped helper: same defaults,
    same ``invoke_slot()`` async-CM wiring, same ``detect_cap_hit`` / ``confirm``
    / ``settle`` / ``report`` proxies. Keeping two copies in step by hand failed
    three times in the task-4096 series alone (both copies modelled the pre-fix
    CapHit and detect_cap_hit arms), so the copy is retired and only the name
    survives — the ~90 call sites below read better as ``_mock_gate(...)`` and
    an alias keeps this file's diff honest about what changed.

    ``make_gate_mock`` differs from the retired copy in two deliberate ways,
    both strictly better: the outer mock carries ``spec=UsageGate`` (so
    attribute-name drift such as ``gate.active_account`` for
    ``active_account_name`` raises instead of silently auto-creating), and the
    yielded slot coerces ``account_name`` ``None`` -> ``''`` exactly as
    production ``InvokeSlot`` does.

    Sister helper: ``orchestrator/tests/_orch_helpers.py::make_mock_gate`` —
    same shape but without the ``invoke_slot()`` async-CM wiring (orchestrator
    tests use ``_attach_invoke_slot`` separately for that layer). Cannot be
    unified with this one: ``shared`` cannot import from ``orchestrator/tests``
    (that would invert the package layering direction).
    """
    return make_gate_mock(**overrides)


def test_mock_gate_defaults_include_release_probe_slot():
    """_mock_gate() (now make_gate_mock) must explicitly set
    release_probe_slot in its defaults.

    Checks vars(gate) rather than hasattr(gate, ...) so that MagicMock's
    silent auto-attribute creation doesn't produce a false positive.
    """
    gate = _mock_gate()
    assert 'release_probe_slot' in vars(gate), (
        "_mock_gate() must explicitly set release_probe_slot so the "
        "probe-release contract is self-documented in the helper."
    )


async def test_mock_gate_auth_failed_reason_mirrors_production():
    """The SHIPPED mock-gate double must not drift from production on the
    AuthFailed arm (task 4042).

    ``make_gate_mock``'s ``_slot_report`` is a mirror of production
    ``InvokeSlot.report``, and its own docstring requires it byte-for-byte in
    step. Once production renders the reason via ``auth_failure_reason``, a
    hand-built ``f'HTTP {status}'`` here would make every downstream consumer
    of the double assert against a reason shape production no longer emits.
    """
    gate = _mock_gate()
    async with gate.invoke_slot() as slot:
        slot.report(AuthFailed(status=401, body='OAuth token has been revoked'))
    assert gate._handle_auth_failure.call_args.args[0] == (
        'HTTP 401: OAuth token has been revoked'
    )

    bodiless = _mock_gate()
    async with bodiless.invoke_slot() as slot:
        slot.report(AuthFailed(status=401))
    assert bodiless._handle_auth_failure.call_args.args[0] == 'HTTP 401'


# ---------------------------------------------------------------------------
# Probe-release fidelity: production InvokeSlot vs. the MagicMock double
# ---------------------------------------------------------------------------
#
# ``shared.testing.make_gate_mock`` hand-reimplements ``InvokeSlot``'s
# dispatch, so it can silently drift from production — exactly what task 4096
# found (it modelled the pre-fix CapHit and detect_cap_hit arms, which stranded
# the PROBE_IN_FLIGHT claim on a scoped cap). A test that restates the double's
# body can only fail when someone edits the double, i.e. at the moment they'd
# edit the test too. So instead: drive a REAL ``UsageGate``-backed
# ``InvokeSlot`` and the double through the SAME outcome script and assert
# their ``release_probe_slot`` call counts agree. A production-side change that
# no one mirrors into the double fails this.

_FIDELITY_CAP_STDERR = "You've hit your usage limit resets in 3h"

# (id, drive(slot), expected release_probe_slot calls) — one entry per arm
# that InvokeSlot dispatches, covering BOTH entry points (report /
# detect_cap_hit). Counts are whole-``async with`` totals, so they also pin
# that the ``__aexit__`` safety net does not double-release a settled slot.
_PROBE_RELEASE_SCRIPT = [
    ('report_ok', lambda slot: slot.report(OK()), 0),
    ('report_cap_hit', lambda slot: slot.report(CapHit(resets_at=None, reason='cap')), 1),
    ('report_near_cap', lambda slot: slot.report(NearCap(reason='close to limit')), 1),
    ('report_auth_failed', lambda slot: slot.report(AuthFailed(status=401)), 0),
    ('report_failure', lambda slot: slot.report(Failure(kind='boom')), 1),
    ('detect_cap_hit', lambda slot: slot.detect_cap_hit(_FIDELITY_CAP_STDERR, ''), 1),
]


def _release_calls(mock, token) -> tuple[int, bool]:
    """(call count, every call passed *token*) for a release_probe_slot mock."""
    calls = mock.call_args_list
    return len(calls), all(c == call(token) for c in calls)


async def _production_releases(drive) -> tuple[int, bool]:
    """Run *drive* against a production InvokeSlot over a real UsageGate."""
    # wait_for_reset=False so the CAPPED arm does not spawn a resume-probe
    # background task; shutdown() below drains the auth-reprobe one anyway.
    gate = make_gate(['a'], wait_for_reset=False)
    try:
        with patch.object(
            gate, 'release_probe_slot', wraps=gate.release_probe_slot,
        ) as spy:
            async with gate.invoke_slot() as slot:
                token = slot.token
                drive(slot)
        return _release_calls(spy, token)
    finally:
        await gate.shutdown()


async def _double_releases(drive) -> tuple[int, bool]:
    """Run *drive* against the MagicMock gate double.

    ``detect_cap_hit=True`` makes the double return the same verdict the real
    classifier returns for ``_FIDELITY_CAP_STDERR``, so both parties run the
    same script; it is inert for the ``report`` steps.
    """
    gate = make_gate_mock(detect_cap_hit=MagicMock(return_value=True))
    async with gate.invoke_slot() as slot:
        drive(slot)
    return _release_calls(gate.release_probe_slot, 'tok')


@pytest.mark.parametrize(
    ('drive', 'expected'),
    [(drive, expected) for _id, drive, expected in _PROBE_RELEASE_SCRIPT],
    ids=[_id for _id, _drive, _expected in _PROBE_RELEASE_SCRIPT],
)
async def test_gate_double_matches_production_probe_release(drive, expected):
    """The double must release the probe claim exactly when production does.

    Comparing against a real gate (not against the double's own source) is what
    makes this detect drift rather than restate it. The bool in each tuple
    asserts every release carried that party's own slot token.
    """
    parties = {
        'production': await _production_releases(drive),
        'make_gate_mock': await _double_releases(drive),
    }
    assert parties == dict.fromkeys(parties, (expected, True))


# Shared patch targets
_INVOKE_PATCH = 'shared.cli_invoke.invoke_claude_agent'
_SLEEP_PATCH = 'shared.cli_invoke.asyncio.sleep'
_LOGGER_WARN_PATCH = 'shared.cli_invoke.logger.warning'


# ===================================================================
# TestCapRetryNormal
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryNormal:
    """Happy-path: no cap hits, single invocation."""

    async def test_no_cap_hit_returns_immediately(self):
        """No cap hit -> returns result immediately, invoke called once."""
        gate = _mock_gate()
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got is result
        mock_inv.assert_awaited_once()

    async def test_no_gate_passthrough(self):
        """usage_gate=None -> passthrough, invoke called once, no gate methods."""
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv:
            got = await invoke_with_cap_retry(None, 'lbl', prompt='hi')
        assert got is result
        mock_inv.assert_awaited_once()

    async def test_confirm_account_ok_called_on_success(self):
        """confirm_account_ok is called with the oauth_token on success."""
        gate = _mock_gate(before_invoke=AsyncMock(return_value='tok-x'))
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        gate.confirm_account_ok.assert_called_once_with('tok-x')

    async def test_on_agent_complete_called_with_cost(self):
        """on_agent_complete is called with result.cost_usd."""
        gate = _mock_gate()
        result = make_result(cost_usd=1.23)
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        gate.on_agent_complete.assert_called_once_with(1.23)

    async def test_account_name_set_on_result(self):
        """result.account_name is set from active_account_name."""
        gate = _mock_gate(active_account_name='my-acct')
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.account_name == 'my-acct'

    async def test_cost_invocation_saved(self):
        """save_invocation is awaited with correct params on success."""
        gate = _mock_gate(active_account_name='acct-a')
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()
        result = make_result(
            cost_usd=2.50, duration_ms=7000,
            input_tokens=500, output_tokens=300,
            cache_read_tokens=100, cache_create_tokens=20,
        )
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(
                gate, 'lbl',
                cost_store=cost_store, run_id='r1', task_id='t1',
                project_id='p1', role='impl',
                prompt='hi', model='sonnet',
            )
        cost_store.save_invocation.assert_awaited_once()
        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['run_id'] == 'r1'
        assert kw['task_id'] == 't1'
        assert kw['project_id'] == 'p1'
        assert kw['account_name'] == 'acct-a'
        assert kw['model'] == 'sonnet'
        assert kw['role'] == 'impl'
        assert kw['cost_usd'] == 2.50
        assert kw['input_tokens'] == 500
        assert kw['output_tokens'] == 300
        assert kw['cache_read_tokens'] == 100
        assert kw['cache_create_tokens'] == 20
        assert kw['duration_ms'] == 7000
        assert kw['capped'] is False
        assert 'started_at' in kw
        assert 'completed_at' in kw


# ===================================================================
# TestCapRetryFailover
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryFailover:
    """Cap hit -> retry on next account."""

    async def test_cap_hit_then_success(self):
        """First call caps, second succeeds. Two invoke calls total."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), result]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert mock_inv.await_count == 2
        assert got.success is True

    async def test_each_retry_dispatches_its_token_with_the_same_config_dir(self):
        """Each retry hands invoke its own account token and the same config dir."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = MagicMock(spec=TaskConfigDir)
        config_dir.path = '/tmp/test-config'
        result = make_result()
        with (
            patch(
                _INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), result],
            ) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', config_dir=config_dir, prompt='hi')
        dispatched = [
            (call.kwargs['oauth_token'], call.kwargs['config_dir'])
            for call in mock_inv.await_args_list
        ]
        assert dispatched == [('tok-a', '/tmp/test-config'), ('tok-b', '/tmp/test-config')]

    async def test_account_name_changes_between_retries(self):
        """After failover, account_name reflects the new account."""
        gate = _mock_gate(account_count=2)
        gate.before_invoke = AsyncMock(side_effect=['tok-a', 'tok-b'])
        gate.detect_cap_hit = MagicMock(side_effect=[True, False])
        # active_account_name is read:
        #   1st iteration capture, 1st iteration cap-hit logging
        #   2nd iteration capture
        type(gate).active_account_name = PropertyMock(
            side_effect=['acct-a', 'acct-b', 'acct-b'],
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.account_name == 'acct-b'

    async def test_three_cap_hits_across_three_accounts(self):
        """3 consecutive cap hits then 4th call succeeds -> 4 invocations."""
        gate = _mock_gate(
            account_count=3,
            before_invoke=AsyncMock(side_effect=['t-a', 't-b', 't-c', 't-a']),
            detect_cap_hit=MagicMock(side_effect=[True, True, True, False]),
            active_account_name='acct-a',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), make_cap_result(), make_cap_result(), result]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert mock_inv.await_count == 4
        assert got.success is True

    async def test_detect_cap_hit_called_with_correct_args(self):
        """detect_cap_hit receives stderr, output, 'claude', oauth_token and scope
        from each invocation."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        r1 = make_cap_result(stderr='err1', output='out1')
        r2 = make_result(success=False, stderr='err2', output='out2')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[r1, r2]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        calls = gate.detect_cap_hit.call_args_list
        assert calls[0] == call('err1', 'out1', 'claude', oauth_token='tok-a', scope=None)
        assert calls[1] == call('err2', 'out2', 'claude', oauth_token='tok-b', scope=None)


# ===================================================================
# TestCapRetryResume
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryResume:
    """Resume logic: session preservation across failover."""

    async def test_cap_hit_with_session_id_resumes(self):
        """Cap hit with session_id -> next invoke gets resume_session_id + CAP_HIT_RESUME_PROMPT."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='do stuff')
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-42'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT

    async def test_cap_hit_without_session_id_fresh(self):
        """Cap hit without session_id -> next invoke gets original prompt, no resume."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        capped = make_cap_result(session_id='')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='original')
        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs
        assert second.kwargs.get('prompt') == 'original'

    async def test_resume_failure_falls_back_to_fresh(self):
        """The CLI rejects the resume -> falls back to fresh with original prompt."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b', 'tok-a']),
            detect_cap_hit=MagicMock(side_effect=[True, False, False]),
            active_account_name='acct-a',
        )
        capped = make_cap_result(session_id='sess-1')
        resume_fail = measured_resume_rejection('sess-1')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, resume_fail, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='original')
        assert mock_inv.await_count == 3
        # Second call: resume attempt
        assert mock_inv.call_args_list[1].kwargs.get('resume_session_id') == 'sess-1'
        # Third call: fresh fallback
        third = mock_inv.call_args_list[2]
        assert 'resume_session_id' not in third.kwargs
        assert third.kwargs.get('prompt') == 'original'
        assert got.success is True

    async def test_resume_succeeds_on_second_account(self):
        """Cap hit with session_id, resume succeeds on next account."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        capped = make_cap_result(session_id='sess-x')
        ok = make_result(output='resumed ok')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='original')
        assert got.output == 'resumed ok'

    async def test_session_id_preserved_across_multiple_failovers(self):
        """A caps with session, B caps (updates session), C gets resume with B's session."""
        gate = _mock_gate(
            account_count=3,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b', 'tok-c']),
            detect_cap_hit=MagicMock(side_effect=[True, True, False]),
            active_account_name='acct-c',
        )
        r1 = make_cap_result(session_id='sess-A')
        r2 = make_cap_result(session_id='sess-B')  # resume on B produces updated session
        r3 = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[r1, r2, r3]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='original')
        # 2nd call: resume with A's session
        assert mock_inv.call_args_list[1].kwargs.get('resume_session_id') == 'sess-A'
        # 3rd call: resume with B's session (updated)
        assert mock_inv.call_args_list[2].kwargs.get('resume_session_id') == 'sess-B'

    async def test_original_prompt_restored_after_resume_fallback(self):
        """After resume + fallback cycle, original prompt is correctly restored."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b', 'tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False, True, False]),
            active_account_name='acct-b',
        )
        capped1 = make_cap_result(session_id='sess-1')
        resume_fail = measured_resume_rejection('sess-1')
        # Second cycle: cap hit again, this time without session_id
        capped2 = make_cap_result(session_id='')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped1, resume_fail, capped2, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='my original prompt')
        # Call 1: original
        assert mock_inv.call_args_list[0].kwargs.get('prompt') == 'my original prompt'
        # Call 2: resume
        assert mock_inv.call_args_list[1].kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
        # Call 3: fallback to fresh -> original prompt
        assert mock_inv.call_args_list[2].kwargs.get('prompt') == 'my original prompt'
        # Call 4: fresh again (no session_id on capped2) -> original
        assert mock_inv.call_args_list[3].kwargs.get('prompt') == 'my original prompt'

    async def test_cap_wait_log_survives_non_serializable_soonest_resets_at(self):
        """invoke_with_cap_retry completes when soonest_resets_at is non-JSON-serializable.

        Regression guard for the json.dumps call inside _check_cap_wait
        (called from invoke_with_cap_retry on the cap-hit retry path).
        With soonest_resets_at=MagicMock() the conditional
        ``usage_gate.soonest_resets_at.isoformat()`` branch is taken;
        before the default=str hardening this raised:
          TypeError: Object of type MagicMock is not JSON serializable
        and aborted invoke_with_cap_retry.  After the fix the log call
        must be a no-op for control flow.

        Additionally asserts that the structured cap_wait JSON log is actually
        emitted (verified via json.loads) so a future change that skips the
        _check_cap_wait JSON branch fails loudly instead of silently dropping
        coverage.  Note: logger.warning is called TWICE in this path — once at
        the plain f-string cap-hit message and once at the JSON cap_wait emit —
        so mock_warn.assert_called_once() is intentionally NOT used; instead we
        filter by JSON-decodability and event=='cap_wait'.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
            soonest_resets_at=MagicMock(),  # truthy + non-serializable
        )
        capped = make_cap_result(session_id='')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch(_LOGGER_WARN_PATCH) as mock_warn,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='x')
        assert mock_inv.await_count == 2
        assert got.success

        # Collect all warning calls that decode to a JSON dict with event=='cap_wait'.
        # The co-occurring plain-string cap-hit warning (non-JSON) is expected and
        # will not decode as JSON, so it is filtered out naturally.
        cap_wait_logs = []
        for c in mock_warn.call_args_list:
            arg = c.args[0] if c.args else None
            if not isinstance(arg, str):
                continue
            try:
                payload = json.loads(arg)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get('event') == 'cap_wait':
                cap_wait_logs.append(payload)

        assert len(cap_wait_logs) == 1, (
            "Expected exactly ONE JSON cap_wait log from _check_cap_wait; "
            f"got {len(cap_wait_logs)}.  A co-occurring plain-string warning is "
            "expected and filtered out.  If count is 0, the _check_cap_wait JSON "
            "branch was skipped."
        )
        payload = cap_wait_logs[0]
        assert payload['event'] == 'cap_wait'
        assert payload['label'] == 'lbl'
        # soonest_open_at must be a non-None string: proves the
        # usage_gate.soonest_resets_at.isoformat() conditional branch executed AND
        # that json.dumps(..., default=str) stringified the non-serializable MagicMock.
        assert isinstance(payload['soonest_open_at'], str), (
            "soonest_open_at must be a non-None str (MagicMock stringified via "
            "default=str); the .isoformat() branch was not taken or default=str missing"
        )
        assert payload['soonest_open_at'], (
            "soonest_open_at must be non-empty; MagicMock stringified via default=str "
            "cannot produce an empty string"
        )
        # Verify the remaining structured fields are present and numeric.
        assert isinstance(payload.get('elapsed_s'), (int, float)), (
            "elapsed_s must be a numeric value (round(elapsed, 1)) in the cap_wait payload"
        )
        assert isinstance(payload.get('next_probe_in_s'), (int, float)), (
            "next_probe_in_s must be a numeric value (round(cooldown, 1)) in the cap_wait payload"
        )

    async def test_fresh_fallback_regenerates_session_id(self):
        """Fresh fallback after a rejected resume regenerates a fresh session_id.

        Regression for the reify-3604 wedge: the resume attempt may have already
        committed the pre-allocated UUID to disk, so reusing it on the fresh
        ``--session-id`` retry would make the CLI exit instantly with
        'Session ID … is already in use'.  The fallback must hand a NEW UUID to
        the fresh invocation (and drop resume_session_id).
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[False, False]),
            active_account_name='acct',
        )
        resume_fail = measured_resume_rejection('sess-orig')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[resume_fail, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='p', session_id='sess-orig', resume_session_id='sess-orig',
            )
        assert mock_inv.await_count == 2
        # First call: the resume attempt uses the caller-supplied session id.
        assert mock_inv.call_args_list[0].kwargs.get('resume_session_id') == 'sess-orig'
        # Second call: fresh fallback — resume dropped, session_id regenerated.
        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs
        new_sid = second.kwargs.get('session_id')
        assert new_sid, 'fresh fallback must keep a session_id (caller passed one)'
        assert new_sid != 'sess-orig', 'session_id must be regenerated, not reused'
        # Must be a valid UUID (str(uuid.uuid4()) round-trips through UUID()).
        assert str(uuid.UUID(new_sid)) == new_sid


# ===================================================================
# TestCapRetryTranscriptReachability
# ===================================================================


def _progressed_session_records() -> list[dict]:
    """Records for a NORMAL session that actually did something.

    A user turn plus an assistant turn carrying a ``tool_use`` block — the shape
    of any session worth resuming.  This is the DEFAULT fixture content because
    a transcript's mere existence is no longer the whole resume-eligibility
    question: the branch also asks whether the transcript records work to
    continue.  A user-only (or text-only) transcript means "a session that did
    nothing", which is a DIFFERENT test subject; tests about reachability must
    not accidentally assert it.
    """
    return [
        {'type': 'user', 'content': 'hi'},
        {
            'type': 'assistant',
            'message': {
                'role': 'assistant',
                'content': [
                    {'type': 'text', 'text': 'reading the file'},
                    {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': '/tmp/x.py'}},
                ],
            },
        },
    ]


def _write_transcript(
    base: Path,
    session_id: str,
    slug: str = 'myproject',
    records: list[dict] | None = None,
) -> Path:
    """Materialise ``<base>/projects/<slug>/<session_id>.jsonl``.

    Mirrors the fixture idiom in ``test_cli_invoke.py::TestReadTranscriptRecords``
    — the layout ``_resolve_transcript_path`` globs for.

    *records* defaults to a PROGRESSED session (see
    ``_progressed_session_records``) so callers that only care about the file
    being REACHABLE get a transcript representing a healthy, resumable session.
    Pass *records* explicitly to materialise a specific transcript shape.
    """
    slug_dir = base / 'projects' / slug
    slug_dir.mkdir(parents=True, exist_ok=True)
    transcript = slug_dir / f'{session_id}.jsonl'
    if records is None:
        records = _progressed_session_records()
    transcript.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    return transcript


@pytest.mark.asyncio
class TestCapRetryTranscriptReachability:
    """The cap-hit resume branch must only resume a session it can REACH.

    Claude CLI sessions are local JSONL transcripts at
    ``<config_dir>/projects/*/<session_id>.jsonl`` — not server-side objects —
    so ``--resume`` replays that file.  Resuming a session whose transcript is
    not on disk yields an effectively EMPTY session: the agent restarts with
    CAP_HIT_RESUME_PROMPT ("continue where you left off") and no context to
    continue from, losing work silently.  These tests pin that the branch
    checks reachability instead of assuming it.
    """

    async def test_unreachable_transcript_falls_back_to_fresh(self, tmp_path):
        """config_dir given but NO transcript on disk -> fresh, not a blind resume."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('3454-reach-missing', base_dir=tmp_path)
        # Deliberately write NO transcript: projects/ stays absent.
        assert not (config_dir.path / 'projects').exists()

        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        rebuild = AsyncMock(return_value='FRESH REBUILT PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir,
                prompt='do stuff', rebuild_prompt=rebuild,
            )

        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs, (
            'must NOT resume a session whose transcript is not on disk'
        )
        # The fresh path must rebuild the prompt — CAP_HIT_RESUME_PROMPT is
        # meaningless to a brand-new session with no history to continue.
        rebuild.assert_awaited_once_with()
        assert second.kwargs.get('prompt') == 'FRESH REBUILT PROMPT'

    async def test_unreachable_transcript_without_rebuild_uses_original_prompt(self, tmp_path):
        """No rebuild_prompt hook -> fresh retry replays the ORIGINAL prompt."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('3454-reach-missing-norebuild', base_dir=tmp_path)
        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir, prompt='do stuff',
            )

        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs
        assert second.kwargs.get('prompt') == 'do stuff'

    async def test_reachable_transcript_still_resumes(self, tmp_path):
        """Regression pin: transcript ON disk -> resume exactly as before.

        Proves the guard does not over-fire and silently disable cross-account
        session resume on the happy path.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('3454-reach-present', base_dir=tmp_path)
        _write_transcript(config_dir.path, 'sess-42')

        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        rebuild = AsyncMock(return_value='DISCARDED BY THE RESUME')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir,
                prompt='do stuff', rebuild_prompt=rebuild,
            )

        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-42'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
        rebuild.assert_awaited_once_with()

    async def test_log_states_reason_resumed_transcript_present(self, tmp_path, caplog):
        """The cap-hit line must say WHY it resumed, not just 'resuming'."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('3454-reason-present', base_dir=tmp_path)
        _write_transcript(config_dir.path, 'sess-42')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id='sess-42'), make_result()]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir, prompt='do stuff',
            )
        assert any('transcript present' in r.message for r in caplog.records), (
            'cap-hit log must name the reason it resumed, so a lost-context '
            f'incident is diagnosable from logs alone. Got: {caplog.text!r}'
        )

    async def test_log_states_reason_fresh_no_session_id(self, caplog):
        """Fresh because there was no session_id at all -> say so."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id=''), make_result()]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='do stuff')
        assert any('no session_id' in r.message for r in caplog.records), (
            f'Got: {caplog.text!r}'
        )

    async def test_log_states_reason_fresh_transcript_unreachable(self, tmp_path, caplog):
        """Fresh because the guard vetoed an unreachable session -> say so.

        This is the case an operator most needs to distinguish: context WAS
        dropped, unlike the no-session_id case where there was none to keep.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('3454-reason-unreachable', base_dir=tmp_path)
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id='sess-42'), make_result()]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir, prompt='do stuff',
            )
        assert any('transcript unreachable' in r.message for r in caplog.records), (
            f'Got: {caplog.text!r}'
        )

    async def test_no_config_dir_resumes_unconditionally(self):
        """Regression pin: config_dir=None -> resume as today.

        Without a concrete config dir there is no correct directory to glob:
        the process default ``~/.claude`` would be wrong for any caller running
        under an isolated CLAUDE_CONFIG_DIR.  Scoping the veto to "we have a
        directory and the transcript is provably not in it" keeps the new
        failure mode strictly narrower than the bug it fixes.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='do stuff')

        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-42'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT


# ===================================================================
# TestCapRetryResumableProgress
# ===================================================================


def _text_only_session_records() -> list[dict]:
    """The covered shape: one sentence of stated intent, no tool call.

    A TOP-LEVEL session killed by the usage cap before its first tool call.  Its
    transcript is perfectly REACHABLE — which is why the reachability guard
    passes it through — but there is nothing in it to continue.  (Census 1.2's
    own specimen, session 4396db7a, is NOT this shape: it carried an Agent-tool
    tool_use — see TestCapRetryResumableProgress's docstring.)
    """
    return [
        {'type': 'user', 'content': 'do the task'},
        {
            'type': 'assistant',
            'message': {
                'role': 'assistant',
                'content': [
                    {'type': 'text', 'text': 'I will start by reading the task plan.'},
                ],
            },
        },
    ]


@pytest.mark.asyncio
class TestCapRetryResumableProgress:
    """Reachability is necessary but not sufficient: the cap-hit branch must
    also verify the capped session recorded WORK TO CONTINUE.

    The covered class: a TOP-LEVEL session killed by the usage cap before its
    first tool call, then resumed with CAP_HIT_RESUME_PROMPT ("continue where
    you left off") when its only captured output was one sentence of stated
    intent — a continuity claim the transcript did not support, and a retry
    spent re-deriving context that never existed.

    PROVENANCE — and its limit.  Legibility census 2026-08-16 §1.2 (session
    4396db7a) NAMED this failure mode, but its own specimen is NOT covered here
    and task 4274 does not close finding 1.2.  4396db7a was an Agent-tool
    SUB-AGENT kill: a sub-agent's turns are written to a sidecar
    ``<session_id>/subagents/agent-*.jsonl`` under the PARENT's sessionId, so
    the parent transcript this guard reads necessarily carries the Task/Agent
    tool_use that spawned it and detect_resumable_progress returns True on it.
    Census §4 declined to file a task for 1.2 and left the remedy with task
    **2561**'s runner-side persistence protocol.

    Modelled on TestCapRetryTranscriptReachability, including its strongest
    habit: every fires-correctly test is paired with an explicit does-NOT-
    over-fire pin, so this guard cannot silently disable cross-account session
    resume on the healthy path.
    """

    async def test_text_only_transcript_falls_back_to_fresh(self, tmp_path):
        """Reachable transcript, but no work in it -> fresh, not a false resume."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('4274-noprogress', base_dir=tmp_path)
        _write_transcript(config_dir.path, 'sess-42', records=_text_only_session_records())

        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        rebuild = AsyncMock(return_value='FRESH REBUILT PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir,
                prompt='do stuff', rebuild_prompt=rebuild,
            )

        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs, (
            'must NOT resume a session whose transcript records no work to continue'
        )
        assert second.kwargs.get('prompt') != CAP_HIT_RESUME_PROMPT, (
            '"continue where you left off" is a false claim when there is no '
            'left-off point in the transcript'
        )
        # A fresh retry replays the REAL task prompt, which is strictly better
        # than an instruction to continue nothing.
        rebuild.assert_awaited_once_with()
        assert second.kwargs.get('prompt') == 'FRESH REBUILT PROMPT'

    async def test_text_only_transcript_without_rebuild_uses_original_prompt(self, tmp_path):
        """No rebuild_prompt hook -> fresh retry replays the ORIGINAL prompt."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('4274-noprogress-norebuild', base_dir=tmp_path)
        _write_transcript(config_dir.path, 'sess-42', records=_text_only_session_records())

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id='sess-42'), make_result()]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir, prompt='do stuff',
            )

        second = mock_inv.call_args_list[1]
        assert 'resume_session_id' not in second.kwargs
        assert second.kwargs.get('prompt') == 'do stuff'

    async def test_transcript_with_tool_use_still_resumes(self, tmp_path):
        """Regression pin against OVER-firing: real work on disk -> resume.

        The guard only ever downgrades resume->fresh, and a wrong downgrade
        DISCARDS REAL AGENT WORK — strictly worse than the confusing prompt it
        exists to prevent.  A transcript with a tool call must resume exactly
        as today.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('4274-progress', base_dir=tmp_path)
        # Default fixture content = a progressed session (user + assistant tool_use).
        _write_transcript(config_dir.path, 'sess-42')

        capped = make_cap_result(session_id='sess-42')
        ok = make_result()
        rebuild = AsyncMock(return_value='DISCARDED BY THE RESUME')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir,
                prompt='do stuff', rebuild_prompt=rebuild,
            )

        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-42'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
        rebuild.assert_awaited_once_with()

    async def test_no_config_dir_resumes_without_checking_progress(self):
        """Regression pin: config_dir=None -> resume as today, unchecked.

        Without a concrete config dir there is no correct place to glob (the
        process default ``~/.claude`` would be wrong for any caller under an
        isolated CLAUDE_CONFIG_DIR), so emptiness cannot be PROVEN, only
        assumed.  The guard stays scoped to "we have a directory and can prove
        emptiness" — the same scope the reachability arm already uses.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        rebuild = AsyncMock(return_value='DISCARDED BY THE RESUME')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id='sess-42'), make_result()]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', prompt='do stuff', rebuild_prompt=rebuild,
            )

        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-42'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
        rebuild.assert_awaited_once_with()

    async def test_log_states_reason_fresh_no_resumable_progress(self, tmp_path, caplog):
        """The cap-hit line must name this reason distinctly.

        An operator needs to tell 'we dropped a session that had done work'
        (transcript unreachable) apart from 'the session had done nothing worth
        keeping' — the two have opposite severities.
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        config_dir = TaskConfigDir('4274-reason-noprogress', base_dir=tmp_path)
        _write_transcript(config_dir.path, 'sess-42', records=_text_only_session_records())
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[make_cap_result(session_id='sess-42'), make_result()]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', config_dir=config_dir, prompt='do stuff',
            )
        assert any('no resumable progress' in r.message for r in caplog.records), (
            'cap-hit log must name the reason it retried fresh, matching the '
            f'existing resume_or_fresh log contract. Got: {caplog.text!r}'
        )
        # And it must NOT be mislabelled as the unreachable case — the
        # transcript was right there, it just had nothing in it.
        assert not any('transcript unreachable' in r.message for r in caplog.records), (
            f'a reachable-but-empty transcript is not "unreachable". Got: {caplog.text!r}'
        )


# ===================================================================
# TestCapRetryWedgeGuard
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryWedgeGuard:
    """Wedge guard: a zero-output timed-out call clears resume_session_id
    before the cap-hit branch can re-arm it.

    Covers the esc-task-curator-3/-5/-6 wedge (session c5d446f5-..., 2026-05-27)
    where cap-hit detection + wedge result perpetuated the same broken session.
    """

    async def test_wedge_breaks_cap_hit_perpetuation_of_resume_session_id(self):
        """Cap-hit + wedge result must NOT perpetuate resume_session_id.

        Without the wedge guard, iter 2's cap-hit branch re-sets
        ``invoke_kwargs['resume_session_id'] = result.session_id = 'wedged-X'``
        (the wedge result still carries a session_id from SIGTERM-grace partial
        JSON).  Each subsequent --resume against that orphaned session repeats
        the same hang.

        With the guard, the guard fires *before* the cap-hit branch on iter 2,
        calls ``_reset_for_fresh_retry`` to clear resume, and ``continue``s
        so iter 3 starts completely fresh.

        Iteration trace (with the guard in place):
        - Iter 1: no resume. wedge result. guard skips (no resume yet).
          cap-hit fires → sets resume='wedged-X'. sleep. continue.
        - Iter 2: resume='wedged-X'. wedge result. guard fires →
          _reset_for_fresh_retry clears resume. continue (cap-hit never runs).
        - Iter 3: no resume. ok result. confirm. break.

        Note: with the guard in place, detect_cap_hit is called only on iters 1
        and 3 (not 2), so iter 3 consumes the 2nd side_effect value (True) and
        triggers an additional cap-hit+fresh-retry cycle; iter 4 is the final
        success.  The 4-element side_effects accommodate this correctly.
        The key invariant is resume_ids[2] is None — the wedge-guard-cleared
        iteration must not pass the wedged session forward.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(side_effect=[True, True, False, False]),
            active_account_name='acct',
        )
        wedge = AgentResult(
            success=False, output='', cost_usd=0.0,
            duration_ms=300_000, turns=0, session_id='wedged-X',
            timed_out=True,
        )
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[wedge, wedge, ok, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='real-prompt')

        resume_ids = [c.kwargs.get('resume_session_id') for c in mock_inv.call_args_list]
        assert resume_ids[0] is None          # iter 1: no resume before
        assert resume_ids[1] == 'wedged-X'    # iter 2: cap-hit branch set resume from iter 1
        # THE KEY ASSERTION: iter 3 must not resume the wedged session.
        # Without the guard, iter 2's cap-hit branch re-sets resume='wedged-X'
        # (from wedge.session_id), so iter 3 has resume='wedged-X'.
        # With the guard, iter 2 clears resume, so iter 3 starts fresh.
        assert resume_ids[2] is None, (
            f'iter 3 must not resume the wedged session; got {resume_ids[2]!r} '
            f'(full sequence: {resume_ids})'
        )
        # Original prompt must be restored when the guard fires.
        assert mock_inv.call_args_list[2].kwargs['prompt'] == 'real-prompt'

    async def test_wedge_with_caller_set_resume_clears_session_on_next_iteration(
        self, caplog,
    ):
        """Caller-set resume_session_id + zero-output wedge → wedge guard fires.

        The guard's diagnostic log ('zero-output timed-out invocation ...') is
        distinctive from the generic resume-fallback log ('resume failed ...').
        Without the guard, the existing resume-fallback branch (line 681) fires
        and clears resume, but emits the wrong log.  After step-2's wedge-guard
        impl, the guard fires *before* the resume-fallback branch and emits the
        correct log — verified via caplog.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[False, False]),
            active_account_name='acct',
        )
        wedge = AgentResult(
            success=False, output='', cost_usd=0.0,
            duration_ms=300_000, turns=0, session_id='wedged-Y',
            timed_out=True,
        )
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[wedge, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='real-task-prompt',
                resume_session_id='wedged-Y',
            )

        assert mock_inv.await_count == 2
        # Iter 1: caller-set resume; prompt overwritten to CRASH_RECOVERY_RESUME_PROMPT.
        first = mock_inv.call_args_list[0]
        assert first.kwargs.get('resume_session_id') == 'wedged-Y'
        assert first.kwargs.get('prompt') == CRASH_RECOVERY_RESUME_PROMPT
        # Iter 2: guard (or fallback) cleared resume + restored original prompt.
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') is None
        assert second.kwargs.get('prompt') == 'real-task-prompt'
        # The wedge guard's distinctive log must be present.
        # Without the guard the generic resume-fallback fires instead, emitting
        # "resume failed (session_id=...)" — which does NOT contain the substring
        # 'zero-output timed-out', so this assertion fails.
        assert any(
            'zero-output timed-out' in record.message
            for record in caplog.records
        ), (
            "Expected the wedge guard's diagnostic log ('zero-output timed-out'); "
            "the generic resume-fallback log does not mention this."
        )

    async def test_happy_path_and_partial_timeout_do_not_trigger_wedge_guard(
        self, caplog,
    ):
        """Negative regression: the wedge guard must not fire on non-wedge results.

        Sub-scenario (a): a successful call with a caller-set resume must not
        be disrupted by the guard.  Sub-scenario (b): a timed-out result that
        did real work (turns>0, cost>0) must not emit the guard's 'zero-output
        timed-out' log.  Both would fail if the guard's condition were
        broadened to fire on any timed_out result.
        """
        # ---- sub-scenario (a): happy-path success ----
        gate_a = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(return_value='tok'),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        ok = make_result(success=True, cost_usd=0.5)
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=ok) as mock_inv_a,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got_a = await invoke_with_cap_retry(
                gate_a, 'lbl', prompt='p', resume_session_id='sess-ok',
            )
        assert mock_inv_a.await_count == 1       # no retry — succeeded first try
        assert got_a.success is True
        assert mock_inv_a.call_args_list[0].kwargs.get('resume_session_id') == 'sess-ok'

        # ---- sub-scenario (b): timed-out with real work (NOT a wedge) ----
        gate_b = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(return_value='tok'),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        partial = AgentResult(
            success=False, output='partial work', cost_usd=0.8,
            duration_ms=300_000, turns=4, session_id='sess-partial',
            timed_out=True,
        )
        partial_ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[partial, partial_ok]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            caplog.at_level(logging.WARNING, logger='shared.cli_invoke'),
        ):
            await invoke_with_cap_retry(
                gate_b, 'lbl', prompt='p', resume_session_id='sess-partial',
            )
        # The wedge guard must NOT have fired: turns=4 fails the turns==0 check.
        assert not any(
            'zero-output timed-out' in r.message for r in caplog.records
        ), (
            "wedge guard fired on a partial-timeout result (turns=4, cost=0.8); "
            "the guard condition must require turns==0 AND cost_usd==0.0"
        )


@pytest.mark.asyncio
class TestCapRetryCooldown:
    """Exponential backoff cooldown with full-cycle accounting."""

    async def test_first_cap_hit_cooldown_5s(self):
        """First cap hit: cooldown = _CAP_HIT_COOLDOWN_SECS (5.0)."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        mock_sleep.assert_awaited_once_with(_CAP_HIT_COOLDOWN_SECS)

    async def test_two_accounts_two_hits_one_full_cycle_10s(self):
        """With 2 accounts, after 2 cap hits (1 full cycle): third hit cooldown = 10s.

        Formula: full_cycles = (consecutive-1) // num_accounts
        Hit 1: (1-1)//2 = 0 -> 5 * 2^0 = 5
        Hit 2: (2-1)//2 = 0 -> 5 * 2^0 = 5
        Hit 3: (3-1)//2 = 1 -> 5 * 2^1 = 10
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['t'] * 4),
            detect_cap_hit=MagicMock(side_effect=[True, True, True, False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result()] * 3 + [result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        sleeps = [c.args[0] for c in mock_sleep.call_args_list]
        assert sleeps == [5.0, 5.0, 10.0]

    async def test_two_accounts_four_hits_two_full_cycles_20s(self):
        """With 2 accounts, after 4 cap hits (2 full cycles): 5th hit cooldown = 20s.

        Hit 1: 5, Hit 2: 5, Hit 3: 10, Hit 4: 10, Hit 5: 20
        """
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['t'] * 6),
            detect_cap_hit=MagicMock(side_effect=[True, True, True, True, True, False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result()] * 5 + [result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        sleeps = [c.args[0] for c in mock_sleep.call_args_list]
        assert sleeps == [5.0, 5.0, 10.0, 10.0, 20.0]

    async def test_cooldown_capped_at_300s(self):
        """Cooldown never exceeds _MAX_CAP_COOLDOWN_SECS (300)."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['t'] * 20),
            detect_cap_hit=MagicMock(side_effect=[True] * 19 + [False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result()] * 19 + [result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        sleeps = [c.args[0] for c in mock_sleep.call_args_list]
        assert all(s <= _MAX_CAP_COOLDOWN_SECS for s in sleeps)
        # With 1 account, hit 7: 5*2^6=320 -> capped at 300
        assert 300.0 in sleeps

    async def test_single_account_doubles_each_hit(self):
        """With 1 account, each cap hit is a full cycle -> cooldown doubles each time."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['t'] * 6),
            detect_cap_hit=MagicMock(side_effect=[True] * 5 + [False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result()] * 5 + [result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        sleeps = [c.args[0] for c in mock_sleep.call_args_list]
        # Hit 1: (0)//1=0 -> 5, Hit 2: (1)//1=1 -> 10, Hit 3: 20, Hit 4: 40, Hit 5: 80
        assert sleeps == [5.0, 10.0, 20.0, 40.0, 80.0]

    async def test_formula_matches(self):
        """Verify the exact formula: min(5 * 2^((consecutive-1)//num_accounts), 300)."""
        num_accounts = 3
        gate = _mock_gate(
            account_count=num_accounts,
            before_invoke=AsyncMock(side_effect=['t'] * 10),
            detect_cap_hit=MagicMock(side_effect=[True] * 9 + [False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        sleeps = [c.args[0] for c in mock_sleep.call_args_list]
        for i, s in enumerate(sleeps):
            consecutive = i + 1
            expected = min(
                _CAP_HIT_COOLDOWN_SECS * (2 ** ((consecutive - 1) // num_accounts)),
                _MAX_CAP_COOLDOWN_SECS,
            )
            assert s == expected, f'Hit {consecutive}: expected {expected}, got {s}'


# ===================================================================
# TestCapRetryBudget
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryBudget:
    """Session budget enforcement via UsageGate."""

    async def test_budget_exceeded_before_first_invoke(self):
        """SessionBudgetExhausted raised when cumulative cost >= budget at invoke time."""
        gate = make_gate(['a'], session_budget_usd=1.0)
        # Simulate prior cost accumulation
        gate._cumulative_cost = 1.5
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock) as mock_inv,
            pytest.raises(SessionBudgetExhausted),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        mock_inv.assert_not_awaited()

    async def test_budget_not_exceeded_completes(self):
        """Under budget -> completes normally."""
        gate = make_gate(['a'], session_budget_usd=10.0)
        result = make_result(cost_usd=1.0)
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.success is True

    async def test_budget_exceeded_during_retry_loop(self):
        """Budget exceeded when gate.before_invoke raises during retry -> propagates."""
        gate = _mock_gate(account_count=2)
        gate.before_invoke = AsyncMock(
            side_effect=['tok-a', SessionBudgetExhausted(5.0)],
        )
        gate.detect_cap_hit = MagicMock(side_effect=[True])
        capped = make_cap_result(cost_usd=0.1)
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=capped),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(SessionBudgetExhausted),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')


# ===================================================================
# TestCapRetryCostStore
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryCostStore:
    """CostStore integration: invocations."""

    async def test_save_invocation_correct_params(self):
        """save_invocation called with all correct parameters on success."""
        gate = _mock_gate(active_account_name='acct-a')
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()
        result = make_result(
            cost_usd=3.0, duration_ms=4000,
            input_tokens=1000, output_tokens=500,
            cache_read_tokens=200, cache_create_tokens=50,
        )
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(
                gate, 'lbl',
                cost_store=cost_store, run_id='r', task_id='t',
                project_id='p', role='reviewer',
                prompt='hi', model='haiku',
            )
        cost_store.save_invocation.assert_awaited_once()
        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['model'] == 'haiku'
        assert kw['role'] == 'reviewer'
        assert kw['cost_usd'] == 3.0
        assert kw['capped'] is False
        assert kw['account_name'] == 'acct-a'

    async def test_save_invocation_exception_swallowed(self, caplog):
        """save_invocation exception is swallowed (logged as warning)."""
        gate = _mock_gate()
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock(side_effect=RuntimeError('db boom'))
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            caplog.at_level(logging.WARNING),
        ):
            got = await invoke_with_cap_retry(
                gate, 'lbl', cost_store=cost_store, prompt='hi',
            )
        assert got.success is True
        assert 'Failed to save invocation cost' in caplog.text

    async def test_no_error_when_cost_store_none(self):
        """No crash when cost_store is None (default)."""
        gate = _mock_gate()
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.success is True

    async def test_model_defaults_to_opus(self):
        """model defaults to 'opus' when not in invoke_kwargs."""
        gate = _mock_gate()
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(
                gate, 'lbl', cost_store=cost_store, prompt='hi',
            )
        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['model'] == 'opus'


# ===================================================================
# TestCapRetryEdgeCases
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryEdgeCases:
    """Edge cases and boundary conditions."""

    async def test_empty_stderr_and_output_no_cap_hit(self):
        """A successful result is never offered to the cap detector."""
        gate = _mock_gate()
        result = make_result(stderr='', output='')
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        gate.detect_cap_hit.assert_not_called()
        assert got.success is True

    async def test_cap_hit_on_very_first_invocation(self):
        """Cap hit on the very first invocation (no prior success)."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_cap_result(), result]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert mock_inv.await_count == 2
        assert got.success is True

    async def test_multiple_cap_patterns_still_one_cap_hit(self):
        """Multiple cap patterns in same output -> detect_cap_hit returns True once per call."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        # Result has multiple cap patterns, but detect_cap_hit is only called once per loop
        capped = make_cap_result(
            stderr="You've hit your limit. You've used all.",
            output='usage limit reset',
        )
        other_failure = make_result(success=False, output='unrelated failure')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, other_failure]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        # detect_cap_hit called exactly twice (once per loop iteration)
        assert gate.detect_cap_hit.call_count == 2

    async def test_config_dir_none_dispatches_with_config_dir_none(self):
        """config_dir=None -> the gated dispatch carries config_dir=None."""
        gate = _mock_gate(before_invoke=AsyncMock(return_value='tok'))
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv:
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        [dispatch] = mock_inv.await_args_list
        assert dispatch.kwargs['config_dir'] is None

    async def test_no_gate_dispatches_config_dir_without_a_token(self):
        """No gate -> the dispatch carries the config dir path and no token."""
        config_dir = MagicMock(spec=TaskConfigDir)
        config_dir.path = '/tmp/test'
        result = make_result()
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv:
            await invoke_with_cap_retry(
                None, 'lbl', config_dir=config_dir, prompt='hi',
            )
        [dispatch] = mock_inv.await_args_list
        assert dispatch.kwargs['config_dir'] == '/tmp/test'
        assert not dispatch.kwargs.get('oauth_token')

    async def test_invoke_kwargs_mutated_correctly(self):
        """invoke_kwargs: resume_session_id added/removed, prompt swapped."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['t-a', 't-b', 't-a']),
            detect_cap_hit=MagicMock(side_effect=[True, False, False]),
            active_account_name='acct',
        )
        capped = make_cap_result(session_id='sess-1')
        resume_fail = measured_resume_rejection('sess-1')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, resume_fail, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='original')
        calls = mock_inv.call_args_list
        # Call 1: original prompt, no resume
        assert calls[0].kwargs.get('prompt') == 'original'
        assert 'resume_session_id' not in calls[0].kwargs
        # Call 2: resume with session
        assert calls[1].kwargs.get('resume_session_id') == 'sess-1'
        assert calls[1].kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT
        # Call 3: fresh fallback, resume cleared
        assert 'resume_session_id' not in calls[2].kwargs
        assert calls[2].kwargs.get('prompt') == 'original'

    async def test_original_prompt_preserved_after_multiple_cycles(self):
        """Original prompt preserved even after multiple resume/fresh cycles."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['t'] * 5),
            detect_cap_hit=MagicMock(side_effect=[True, False, True, False, False]),
            active_account_name='acct',
        )
        # Cycle 1: cap with session -> resume rejected -> fresh
        # Cycle 2: cap without session -> fresh succeeds
        r1 = make_cap_result(session_id='s1')
        r2 = measured_resume_rejection('s1')
        r3 = make_cap_result(session_id='')  # cap hit, no session
        r4 = make_result()  # success
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[r1, r2, r3, r4]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='precious prompt')
        # Fresh invocations always get the original prompt
        assert mock_inv.call_args_list[0].kwargs['prompt'] == 'precious prompt'
        assert mock_inv.call_args_list[1].kwargs['prompt'] == CAP_HIT_RESUME_PROMPT
        assert mock_inv.call_args_list[2].kwargs['prompt'] == 'precious prompt'
        assert mock_inv.call_args_list[3].kwargs['prompt'] == 'precious prompt'

    @pytest.mark.parametrize('marker', [
        'is already in use',
        'unrecognized arguments',
        'unknown option',
        'invalid value',
        'no such file or directory',
        'permission denied',
    ])
    @pytest.mark.parametrize('placement', ['stderr', 'output'])
    async def test_zero_cost_cli_error_not_treated_as_cap(self, marker, placement):
        """Any recognised NON_CAP_CLI_ERROR_MARKERS substring in stderr or output bypasses the cap path.

        When a zero-cost instant-exit result contains a known CLI error phrase in
        either ``stderr`` or ``output``, the heuristic must NOT mark the account
        capped — it must fall through (no cap mark, no sleep, no unbounded retry)
        so the caller gets the failed result for normal verify/steward handling.

        Each NON_CAP_CLI_ERROR_MARKERS entry is hardcoded here (rather than
        imported) so that removing a marker from the production list causes the
        affected parametrize case to fail — catching silent regression.  Both
        placement fields are tested because ``_is_non_cap_cli_error`` checks both.

        Historically: reify-3604 — ``claude --session-id <X>`` on a reused UUID
        exits in ~300ms with empty cost and 'Session ID … is already in use',
        triggering this path.
        """
        stderr = f'Error: {marker} foo bar' if placement == 'stderr' else ''
        output = f'CLI exited: {marker}' if placement == 'output' else ''
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        gate._handle_cap_detected = MagicMock(return_value=True)
        result = make_result(
            success=False, cost_usd=0, turns=0, duration_ms=300,
            stderr=stderr, output=output,
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        # Single invocation: no cap-driven retry.
        mock_inv.assert_awaited_once()
        # The cap path was not taken.
        gate._handle_cap_detected.assert_not_called()
        mock_sleep.assert_not_awaited()
        # The failed result is returned to the caller verbatim.
        assert got is result
        assert got.success is False

    async def test_zero_cost_unknown_message_still_cap(self):
        """A zero-cost instant exit with a cap-hit-style stderr is still a cap.

        Guards against over-narrowing the new CLI-error carve-out: a realistic
        cap-hit message that contains NO substring from NON_CAP_CLI_ERROR_MARKERS
        must still route through the heuristic cap path (sleep + retry).  Using a
        realistic phrase (rather than empty stderr) also guards against future
        over-broadening: if a new marker like 'limit reached' were added to
        NON_CAP_CLI_ERROR_MARKERS, this test would catch the accidental
        reclassification of a genuine cap message as a CLI error.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[False, False]),
            active_account_name='acct',
        )
        gate._handle_cap_detected = MagicMock(return_value=True)
        capped = make_result(
            success=False, cost_usd=0, turns=0, duration_ms=300,
            stderr='Claude usage limit reached - resets at 2026-01-01T00:00:00Z',
        )
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert mock_inv.await_count == 2
        gate._handle_cap_detected.assert_called_once()
        mock_sleep.assert_awaited_once()
        assert got.success is True


# ===================================================================
# TestCapRetryTimingAndSequence
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryTimingAndSequence:
    """Verify exact ordering: invoke -> detect -> sleep -> invoke."""

    async def test_invoke_detect_sleep_invoke_sequence(self):
        """Verify invoke -> detect_cap_hit -> sleep -> invoke on cap-hit retry."""
        call_order = []

        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            active_account_name='acct',
        )
        gate.detect_cap_hit = MagicMock(
            side_effect=lambda *a, **kw: (call_order.append('detect'), [True, False][len([x for x in call_order if x == 'detect']) - 1])[1],
        )

        r1 = make_cap_result()
        r2 = make_result()

        async def invoke_side_effect(**kwargs):
            call_order.append('invoke')
            return [r1, r2][len([x for x in call_order if x == 'invoke']) - 1]

        async def sleep_side_effect(duration):
            call_order.append('sleep')

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=invoke_side_effect),
            patch(_SLEEP_PATCH, new_callable=AsyncMock, side_effect=sleep_side_effect),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        assert call_order == ['invoke', 'detect', 'sleep', 'invoke']

    async def test_no_sleep_on_success(self):
        """No sleep when invocation succeeds on first try."""
        gate = _mock_gate()
        result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        mock_sleep.assert_not_awaited()


# ===================================================================
# TestCapRetryWithRealGate
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryWithRealGate:
    """Tests using a real UsageGate (from make_gate) instead of MagicMock."""

    async def test_real_gate_success_path(self):
        """Real gate: single account, no cap -> success."""
        gate = make_gate(['alpha'])
        result = make_result(cost_usd=0.75)
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.success is True
        assert got.account_name == 'alpha'
        assert gate.cumulative_cost == 0.75

    async def test_real_gate_failover(self):
        """Real gate: first account caps, second account succeeds."""
        gate = make_gate(['alpha', 'beta'])
        capped = make_result(
            success=False,
            stderr="You've hit your usage limit. resets in 1h",
            output='partial',
        )
        ok = make_result(output='complete')

        call_count = 0

        async def invoke_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return capped
            return ok

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=invoke_side_effect),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.output == 'complete'
        assert got.account_name == 'beta'

    async def test_real_gate_budget_enforcement(self):
        """Real gate with budget: raises when exceeded."""
        gate = make_gate(['alpha'], session_budget_usd=0.50)
        # First call consumes 0.40
        r1 = make_result(cost_usd=0.40)
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=r1):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        # Cumulative = 0.40; next call costs 0.20 -> cumulative = 0.60 > 0.50
        # But budget check happens BEFORE invoke based on cumulative_cost
        # 0.40 < 0.50 so the second invoke_with_cap_retry will still proceed
        r2 = make_result(cost_usd=0.20)
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=r2):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        # Now cumulative = 0.60 >= 0.50, so the third should raise
        with pytest.raises(SessionBudgetExhausted), patch(_INVOKE_PATCH, new_callable=AsyncMock):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')


# ===================================================================
# TestAllAccountsCappedException
# ===================================================================


class TestAllAccountsCappedException:
    """AllAccountsCappedException: attributes and message format."""

    def test_attributes_accessible(self):
        """Exception stores retries, elapsed_secs, label as attributes."""
        exc = AllAccountsCappedException(retries=5, elapsed_secs=120.5, label='my-task')
        assert exc.retries == 5
        assert exc.elapsed_secs == 120.5
        assert exc.label == 'my-task'

    def test_message_includes_all_three(self):
        """Exception message includes retries, elapsed_secs, and label."""
        exc = AllAccountsCappedException(retries=20, elapsed_secs=3601.0, label='Task 7')
        msg = str(exc)
        assert '20' in msg
        assert '3601' in msg
        assert 'Task 7' in msg

    def test_is_exception(self):
        """AllAccountsCappedException is an Exception subclass."""
        exc = AllAccountsCappedException(retries=1, elapsed_secs=0.0, label='x')
        assert isinstance(exc, Exception)

    def test_default_constants_accessible(self):
        """Module-level defaults are accessible from cli_invoke."""
        from shared.cli_invoke import _DEFAULT_CAP_WAIT_SANITY_SECS
        assert _DEFAULT_CAP_WAIT_SANITY_SECS == 14 * 86400  # 1_209_600


# ===================================================================
# TestCapRetrySanityBound
# ===================================================================


@pytest.mark.asyncio
class TestCapRetrySanityBound:
    """cap_wait_sanity_secs guard: raise AllAccountsCappedException when elapsed exceeds limit."""

    async def test_raises_when_sanity_exceeded(self):
        """When elapsed > cap_wait_sanity_secs, raises AllAccountsCappedException."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(return_value=True),
            active_account_name='acct',
        )
        result = make_cap_result()
        # First call → 0.0 (retry_start), all subsequent → 4000.0
        # elapsed = 4000.0 > cap_wait_sanity_secs=3600.0 → raise
        monotonic_values = itertools.chain([0.0], itertools.repeat(4000.0))

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'deadline-task',
                cap_wait_sanity_secs=3600.0,
                prompt='hi',
            )
        exc = exc_info.value
        assert exc.elapsed_secs > 3600.0
        assert exc.label == 'deadline-task'
        assert exc.retries == 1

    async def test_sanity_bound_fires_after_many_hits(self):
        """Sanity bound fires regardless of number of cap hits."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 10),
            detect_cap_hit=MagicMock(return_value=True),
            active_account_name='acct',
        )
        result = make_cap_result()
        # First call → 0.0 (retry_start), all subsequent → 15.0
        # elapsed = 15.0 > cap_wait_sanity_secs=10.0 after first hit
        monotonic_values = itertools.chain([0.0], itertools.repeat(15.0))

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'deadline-first-task',
                cap_wait_sanity_secs=10.0,
                prompt='hi',
            )
        exc = exc_info.value
        assert exc.retries == 1, f'Expected 1 retry (sanity bound), got {exc.retries}'
        assert exc.elapsed_secs > 10.0, f'elapsed_secs should exceed sanity_secs, got {exc.elapsed_secs}'
        assert exc.label == 'deadline-first-task'

    async def test_no_exception_when_within_sanity_bound(self):
        """When elapsed is well under cap_wait_sanity_secs, no exception is raised."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 3),
            detect_cap_hit=MagicMock(side_effect=[True, True, False]),
            active_account_name='acct',
        )
        result = make_result()
        # All monotonic calls return 0.0 so elapsed is always 0.0 < sanity_secs=3600.0
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
        ):
            got = await invoke_with_cap_retry(
                gate, 'lbl',
                cap_wait_sanity_secs=3600.0,
                prompt='hi',
            )
        assert got.success is True


# ===================================================================
# TestCapWaitSanitySecs
# ===================================================================


@pytest.mark.asyncio
class TestCapWaitSanitySecs:
    """cap_wait_sanity_secs: the 14-day patient-wait sanity bound for cap-hit retries."""

    async def test_exact_detect_raises_when_sanity_exceeded(self):
        """Exact-detect branch raises AllAccountsCappedException when elapsed > cap_wait_sanity_secs."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(return_value=True),
            active_account_name='acct',
        )
        result = make_cap_result()
        # First call → 0.0 (retry_start), all subsequent → 15.0
        # → elapsed = 15.0 > cap_wait_sanity_secs=10.0 after first cap hit
        monotonic_values = itertools.chain([0.0], itertools.repeat(15.0))
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'sanity-task',
                cap_wait_sanity_secs=10.0,
                prompt='hi',
            )
        exc = exc_info.value
        assert exc.elapsed_secs > 10.0
        assert exc.label == 'sanity-task'
        assert exc.retries == 1

    async def test_heuristic_raises_when_sanity_exceeded(self):
        """Heuristic branch raises AllAccountsCappedException when elapsed > cap_wait_sanity_secs."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        gate._handle_cap_detected = MagicMock(return_value=True)
        heuristic_result = AgentResult(
            success=False, output='Usage limit reached',
            cost_usd=0.0, turns=1, duration_ms=100,
        )
        monotonic_values = itertools.chain([0.0], itertools.repeat(15.0))
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=heuristic_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'heuristic-sanity-task',
                cap_wait_sanity_secs=10.0,
                prompt='hi',
            )
        exc = exc_info.value
        assert exc.elapsed_secs > 10.0
        assert exc.label == 'heuristic-sanity-task'
        assert exc.retries == 1


# ===================================================================
# TestCapRetryHeuristicBranch
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryHeuristicBranch:
    """Heuristic cap-hit branch (zero-cost instant exit).

    The only raising bound is cap_wait_sanity_secs.
    """

    def _make_heuristic_result(self) -> AgentResult:
        """Zero-cost instant exit result that triggers the heuristic branch."""
        return AgentResult(
            success=False,
            output='Usage limit reached',
            cost_usd=0.0,
            turns=1,
            duration_ms=100,
        )

    async def test_heuristic_succeeds_count_independent(self):
        """1 heuristic hit then success does not raise."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 2),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        # Post-W4-ε, cli_invoke derives cap-hit attribution from
        # usage_gate.lease_is_current(slot.lease) (captured before
        # slot.report() runs), not from _handle_cap_detected's return value.
        # _handle_cap_detected is still mirrored here (via the report()
        # proxy) so this test stays meaningful against the pre-rewrite code
        # path too, which still reads _handle_cap_detected's return directly.
        gate._handle_cap_detected = MagicMock(return_value=True)
        gate.lease_is_current = MagicMock(return_value=True)
        heuristic_result = self._make_heuristic_result()
        ok_result = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[heuristic_result, ok_result]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(
                gate, 'lbl', prompt='hi',
            )
        assert got.success is True
        assert mock_inv.await_count == 2

    async def test_heuristic_sanity_exceeded(self):
        """Heuristic branch raises when elapsed > cap_wait_sanity_secs."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 10),
            detect_cap_hit=MagicMock(return_value=False),  # pattern branch skipped
            active_account_name='acct',
        )
        gate._handle_cap_detected = MagicMock(return_value=True)
        gate.lease_is_current = MagicMock(return_value=True)
        heuristic_result = self._make_heuristic_result()
        # First call → 0.0 (retry_start), subsequent calls → 4000.0
        # elapsed = 4000.0 > cap_wait_sanity_secs=3600.0 → raise
        monotonic_values = itertools.chain([0.0], itertools.repeat(4000.0))

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=heuristic_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'heuristic-deadline-task',
                cap_wait_sanity_secs=3600.0,
                prompt='hi',
            )
        exc = exc_info.value
        assert exc.retries == 1, f'Expected 1 retry (sanity bound), got {exc.retries}'
        assert exc.elapsed_secs > 3600.0, (
            f'elapsed_secs should exceed 3600.0 sanity_secs, got {exc.elapsed_secs}'
        )
        assert exc.label == 'heuristic-deadline-task'


# ===================================================================
# TestCapRetrySanityGuardLogging
# ===================================================================


@pytest.mark.asyncio
class TestCapRetrySanityGuardLogging:
    """Verify logger.error is emitted with diagnostic info before raising."""

    async def test_error_logged_before_sanity_raise(self, caplog):
        """logger.error includes label and elapsed time before AllAccountsCappedException."""
        gate = _mock_gate(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(return_value=True),
            active_account_name='acct',
        )
        result = make_cap_result()
        # First call → 0.0 (retry_start), all subsequent → 4000.0
        # → elapsed = 4000.0 > cap_wait_sanity_secs=3600.0 after just 1 cap hit
        monotonic_values = itertools.chain([0.0], itertools.repeat(4000.0))
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            caplog.at_level(logging.ERROR, logger='shared.cli_invoke'),
            pytest.raises(AllAccountsCappedException),
        ):
            await invoke_with_cap_retry(
                gate, 'my-label',
                cap_wait_sanity_secs=3600.0,
                prompt='hi',
            )
        assert any(
            'my-label' in record.message and record.levelno == logging.ERROR
            for record in caplog.records
        ), f'Expected error log with label. Got: {[r.message for r in caplog.records]}'
        error_msgs = [r.message for r in caplog.records if r.levelno == logging.ERROR]
        assert len(error_msgs) >= 1

    async def test_error_log_includes_elapsed_time_on_sanity_raise(self, caplog):
        """logger.error includes elapsed-time diagnostic info on sanity-bound raise.

        Distinct from test_error_logged_before_sanity_raise (which checks label +
        level): this test verifies that the error message body contains the
        elapsed-time diagnostic (e.g. '4000.0s') produced by
        ``_check_cap_wait``'s format string
        ``'{label}: cap-wait sanity bound exceeded after {elapsed:.1f}s ...'``.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(return_value=True),
            active_account_name='acct',
        )
        result = make_cap_result()
        # First call → 0.0, all subsequent → 4000.0 → elapsed = 4000.0s
        monotonic_values = itertools.chain([0.0], itertools.repeat(4000.0))
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            caplog.at_level(logging.ERROR, logger='shared.cli_invoke'),
            pytest.raises(AllAccountsCappedException),
        ):
            await invoke_with_cap_retry(
                gate, 'deadline-label',
                cap_wait_sanity_secs=3600.0,
                prompt='hi',
            )
        error_msgs = [r.message for r in caplog.records if r.levelno == logging.ERROR]
        assert len(error_msgs) >= 1
        # Verify the diagnostic elapsed-time content (not just the label).
        # Use a regex to pin the stable phrase from _check_cap_wait without
        # coupling to the exact float-format precision (e.g. .1f vs .2f).
        assert any(re.search(r'cap-wait sanity bound exceeded after \d+\.\d+s', m) for m in error_msgs), (
            f'Error log should include sanity-bound diagnostic phrase with float-formatted elapsed time. Got: {error_msgs}'
        )


# ===================================================================
# TestReleaseProbeSlotOnException
# ===================================================================


@pytest.mark.asyncio
class TestReleaseProbeSlotOnException:
    """invoke_with_cap_retry calls release_probe_slot() when invoke raises."""

    async def test_release_probe_slot_called_on_runtime_error(self):
        """release_probe_slot is called with oauth_token when invoke_claude_agent raises."""
        gate = _mock_gate(
            before_invoke=AsyncMock(return_value='tok-a'),
            release_probe_slot=MagicMock(),
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=RuntimeError('boom')),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(RuntimeError, match='boom'),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        gate.release_probe_slot.assert_called_once_with('tok-a')

    async def test_runtime_error_propagates(self):
        """RuntimeError raised by invoke_claude_agent propagates to the caller."""
        gate = _mock_gate(
            before_invoke=AsyncMock(return_value='tok-a'),
            release_probe_slot=MagicMock(),
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=RuntimeError('subprocess failed')),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(RuntimeError, match='subprocess failed'),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

    async def test_confirm_account_ok_not_called_when_invoke_raises(self):
        """confirm_account_ok is NOT called when invoke_claude_agent raises."""
        gate = _mock_gate(
            before_invoke=AsyncMock(return_value='tok-a'),
            release_probe_slot=MagicMock(),
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=RuntimeError('boom')),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(RuntimeError),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        gate.confirm_account_ok.assert_not_called()


# ===================================================================
# TestProbeSlotLifecycleIntegration
# ===================================================================


@pytest.mark.asyncio
class TestProbeSlotLifecycleIntegration:
    """End-to-end probe slot lifecycle using a real UsageGate (not mock)."""

    async def test_probe_slot_released_after_invoke_raises(self):
        """Full lifecycle: probe slot claimed then released on exception.

        Scenario: gate with one account, probing=True → before_invoke claims
        the probe slot (probe_in_flight=True, _open cleared) → invoke raises →
        release_probe_slot clears state → gate is not deadlocked.
        """
        gate = make_gate(['a'])
        acct = gate._accounts[0]
        # Simulate account just recovered from a cap hit (probe loop succeeded)
        acct.probing = True

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=RuntimeError('subprocess failed')),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(RuntimeError, match='subprocess failed'),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        # Probe slot must be fully released
        assert acct.probe_in_flight is False, 'probe_in_flight must be cleared'
        assert acct.probe_count == 0, 'probe_count must be reset to 0'
        assert gate._open.is_set(), '_open event must be re-opened (gate not deadlocked)'


# ===================================================================
# TestCancelledErrorReleaseProbeSlot
# ===================================================================


@pytest.mark.asyncio
class TestCancelledErrorReleaseProbeSlot:
    """CancelledError (BaseException, not Exception) tests the catch-all path."""

    async def test_cancelled_error_triggers_release_probe_slot(self):
        """asyncio.CancelledError is a BaseException — must be caught and release_probe_slot called."""
        import asyncio as _asyncio

        gate = _mock_gate(
            before_invoke=AsyncMock(return_value='tok-a'),
            release_probe_slot=MagicMock(),
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=_asyncio.CancelledError()),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(_asyncio.CancelledError),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        gate.release_probe_slot.assert_called_once_with('tok-a')

    async def test_cancelled_error_propagates(self):
        """CancelledError must propagate (not be swallowed by the except handler)."""
        import asyncio as _asyncio

        gate = _mock_gate(
            before_invoke=AsyncMock(return_value='tok-a'),
            release_probe_slot=MagicMock(),
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=_asyncio.CancelledError()),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(_asyncio.CancelledError),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')


# ===================================================================
# TestCapRetryUnattributedCapHit
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryUnattributedCapHit:
    """Heuristic cap fires but _handle_cap_detected returns False (token unresolvable).

    In this scenario, report() settles the slot with the synthetic CapHit, so the
    slot's one-verdict rule turns the completion confirm into a no-op.
    on_agent_complete must NOT be called and cost_store.save_invocation must
    record capped=True for this returned attempt.
    """

    def _make_heuristic_result(self) -> AgentResult:
        """Zero-cost instant-exit result that triggers the heuristic branch."""
        return AgentResult(
            success=False,
            output='Usage limit reached',
            cost_usd=0.0,
            turns=1,
            duration_ms=100,
        )

    async def test_on_agent_complete_not_called_when_unattributed(self):
        """on_agent_complete is NOT called when heuristic cap fires but
        _handle_cap_detected returns False (unattributed cap hit).

        Rationale: cost_usd=0 means the call is a no-op for budget math, but
        any invocation-counting logic built on on_agent_complete would miscount
        this as a legitimate zero-cost completion.
        """
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        # Post-W4-ε, attribution comes from lease_is_current(slot.lease),
        # captured before slot.report() runs — not from _handle_cap_detected's
        # return.  _handle_cap_detected is kept mirrored to False too so this
        # test is equally meaningful against the pre-rewrite code path, which
        # still reads _handle_cap_detected's return directly.
        gate._handle_cap_detected = MagicMock(return_value=False)
        gate.lease_is_current = MagicMock(return_value=False)
        heuristic_result = self._make_heuristic_result()

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=heuristic_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'unattributed-task', prompt='hi')

        gate.on_agent_complete.assert_not_called()
        gate.confirm_account_ok.assert_not_called()

    async def test_on_agent_complete_called_after_retry_succeeds(self):
        """on_agent_complete IS called once after a heuristic cap-hit retry succeeds.

        Guards against over-gating: we must not suppress on_agent_complete for
        legitimate completions that follow a retry.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 2),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        gate._handle_cap_detected = MagicMock(return_value=True)  # cap marked → retry
        gate.lease_is_current = MagicMock(return_value=True)  # post-W4-ε attribution driver

        heuristic_result = self._make_heuristic_result()
        ok_result = make_result(cost_usd=1.23)

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[heuristic_result, ok_result]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(gate, 'retry-task', prompt='hi')

        gate.on_agent_complete.assert_called_once_with(1.23)

    async def test_save_invocation_capped_true_when_unattributed(self):
        """cost_store.save_invocation is called with capped=True when heuristic
        fires and _handle_cap_detected returns False.

        The capped column was previously hardcoded to False. Unattributed cap
        hits are the one case where a cap-hit result reaches save_invocation —
        they should be recorded accurately for dashboard queries.
        """
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        gate._handle_cap_detected = MagicMock(return_value=False)
        gate.lease_is_current = MagicMock(return_value=False)  # post-W4-ε attribution driver
        heuristic_result = self._make_heuristic_result()

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=heuristic_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'unattributed-capped',
                cost_store=cost_store, prompt='hi',
            )

        cost_store.save_invocation.assert_awaited_once()
        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['capped'] is True, (
            f'Expected capped=True for unattributed cap hit, got capped={kw["capped"]!r}'
        )
        assert kw['capped_reason'] == 'account', (
            'Widening capped to ceiling kills must preserve its original meaning: an '
            f'unattributed account cap records capped_reason=account, got {kw["capped_reason"]!r}'
        )

    async def test_account_reason_outranks_a_ceiling_reason(self):
        """An unattributed usage cap ends the run before any ceiling could be
        reached, so 'account' wins even when the numeric turn fallback would
        also fire (turns=1 >= max_turns=1 on a failed result)."""
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        gate._handle_cap_detected = MagicMock(return_value=False)
        gate.lease_is_current = MagicMock(return_value=False)
        heuristic_result = self._make_heuristic_result()

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=heuristic_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'unattributed-capped-at-turns',
                cost_store=cost_store, prompt='hi', max_turns=1, max_budget_usd=5.0,
            )

        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['capped'] is True
        assert kw['capped_reason'] == 'account'

    async def test_save_invocation_capped_false_for_normal_success(self):
        """cost_store.save_invocation uses capped=False for a normal successful result.

        Regression guard: the capped flag must default to False when no
        unattributed cap hit occurred.
        """
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        ok_result = make_result(cost_usd=0.5)

        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=ok_result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'normal-task',
                cost_store=cost_store, prompt='hi',
            )

        cost_store.save_invocation.assert_awaited_once()
        kw = cost_store.save_invocation.call_args.kwargs
        assert kw['capped'] is False, (
            f'Expected capped=False for normal success, got capped={kw["capped"]!r}'
        )
        assert kw['capped_reason'] is None, (
            f'Expected capped_reason=None for normal success, got {kw["capped_reason"]!r}'
        )


@pytest.mark.asyncio
class TestSaveInvocationCeilingAndModelId:
    """``invoke_with_cap_retry``'s ``save_invocation`` records which configured
    ceiling ended the run and the exact CLI-served model id (task 4826).

    Results here are long, costly runs — never the zero-cost instant exit the
    heuristic cap net converts into a synthetic cap hit — so each reaches
    ``save_invocation`` exactly once with the ceiling attribution under test.
    """

    async def _save_kwargs(self, result: AgentResult, **invoke_kwargs) -> dict:
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
        )
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'ceiling-task', cost_store=cost_store, prompt='hi', **invoke_kwargs,
            )

        cost_store.save_invocation.assert_awaited_once()
        return cost_store.save_invocation.call_args.kwargs

    async def test_budget_subtype_records_budget_cap(self):
        result = make_result(
            success=False, subtype='error_max_budget_usd',
            cost_usd=5.02, turns=31, duration_ms=900_000,
        )
        kw = await self._save_kwargs(result, model='opus', max_budget_usd=5.0, max_turns=100)
        assert kw['capped'] is True
        assert kw['capped_reason'] == 'budget'

    async def test_turns_subtype_records_turns_cap(self):
        result = make_result(
            success=False, subtype='error_max_turns',
            cost_usd=1.4, turns=100, duration_ms=900_000,
        )
        kw = await self._save_kwargs(result, model='opus', max_budget_usd=5.0, max_turns=100)
        assert kw['capped'] is True
        assert kw['capped_reason'] == 'turns'

    async def test_ceilings_are_read_from_the_invoke_kwargs(self):
        """The numeric fallback compares against the max_budget_usd that
        reached invoke_with_cap_retry via **invoke_kwargs."""
        result = make_result(
            success=False, subtype='error_during_execution',
            cost_usd=5.0, turns=12, duration_ms=900_000,
        )
        kw = await self._save_kwargs(result, model='opus', max_budget_usd=5.0, max_turns=100)
        assert kw['capped'] is True
        assert kw['capped_reason'] == 'budget'

    async def test_successful_run_at_its_budget_is_not_capped(self):
        result = make_result(
            success=True, subtype='success',
            cost_usd=5.0, turns=100, duration_ms=900_000,
        )
        kw = await self._save_kwargs(result, model='opus', max_budget_usd=5.0, max_turns=100)
        assert kw['capped'] is False
        assert kw['capped_reason'] is None

    async def test_non_claude_backend_past_its_budget_is_not_capped(self):
        """The dispatched backend reaches the classifier: codex enforces no
        budget ceiling, so a failed run past its estimated budget was not ended
        by one."""
        result = make_result(
            success=False, subtype='',
            cost_usd=7.5, turns=12, duration_ms=900_000,
        )
        kw = await self._save_kwargs(
            result, invoke_fn=AsyncMock(return_value=result), backend='codex',
            model='gpt-5', max_budget_usd=5.0, max_turns=100,
        )
        assert kw['capped'] is False
        assert kw['capped_reason'] is None

    async def test_exact_model_id_is_recorded_beside_the_alias(self):
        """The crux of task 4826: ``model`` keeps the lineage alias the caller
        routed on, while ``model_id`` carries the exact version that served the
        run — asserted to differ in the SAME call."""
        result = make_result(cost_usd=0.5, duration_ms=60_000, model_id='claude-opus-5')
        kw = await self._save_kwargs(result, model='opus')
        assert kw['model'] == 'opus'
        assert kw['model_id'] == 'claude-opus-5'
        assert kw['model'] != kw['model_id']

    async def test_model_id_none_passes_through_as_none(self):
        """No transcript → NULL, the honest unknown; never the alias."""
        result = make_result(cost_usd=0.5, duration_ms=60_000)
        kw = await self._save_kwargs(result, model='sonnet')
        assert 'model_id' in kw
        assert kw['model_id'] is None
        assert kw['model'] == 'sonnet'


# ===================================================================
# TestAuthFailure403Detection
# ===================================================================


@pytest.mark.asyncio
class TestAuthFailure403Detection:
    """invoke_with_cap_retry routes 4xx api_error_status to _handle_auth_failure."""

    async def test_403_marks_account_auth_failed_and_fails_over(self):
        """A 403 result triggers _handle_auth_failure, then retries on next account."""
        gate = make_gate(['a', 'b'])

        results = iter([
            make_result(
                success=False,
                output='Your organization does not have access to Claude',
                api_error_status=403,
                cost_usd=0.0,
            ),
            make_result(success=True, cost_usd=0.5),
        ])

        async def fake_invoke(**kwargs):
            return next(results)

        with (
            patch(_INVOKE_PATCH, side_effect=fake_invoke) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        assert got.success is True
        assert mock_inv.await_count == 2
        # First account must now be auth_failed.
        assert gate._accounts[0].auth_failed is True
        # Second account remains healthy.
        assert gate._accounts[1].auth_failed is False

    async def test_401_also_treated_as_auth_failure(self):
        """401 api_error_status is treated as auth failure (alongside 403)."""
        gate = make_gate(['a', 'b'])
        results = iter([
            make_result(success=False, output='Unauthorized',
                         api_error_status=401, cost_usd=0.0),
            make_result(success=True, cost_usd=0.5),
        ])

        async def fake_invoke(**kwargs):
            return next(results)

        with (
            patch(_INVOKE_PATCH, side_effect=fake_invoke),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.success is True
        assert gate._accounts[0].auth_failed is True

    async def test_429_routes_to_cap_hit_not_auth_failed(self):
        """HTTP 429 with a cap-message body must mark the account capped, not
        auth_failed.  The 4xx-broadcast routing introduced before the fix sent
        429 to ``_handle_auth_failure`` so ``AllAccountsCappedException`` never
        fired and the curator worker's cap-defer / wait-for-open machinery
        never engaged — yielding a real 2026-05-08 incident where 10 reify
        tickets dropped during a cap storm.
        """
        gate = make_gate(['a', 'b'])

        cap_body = (
            "You're out of extra usage · resets May 13, 2pm "
            "(Europe/London)"
        )
        results = iter([
            make_result(
                success=False, output=cap_body,
                api_error_status=429, cost_usd=0.0,
            ),
            make_result(success=True, cost_usd=0.5),
        ])

        async def fake_invoke(**kwargs):
            return next(results)

        with (
            patch(_INVOKE_PATCH, side_effect=fake_invoke),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch.object(
                UsageGate, '_handle_auth_failure',
                autospec=True, side_effect=AssertionError(
                    '_handle_auth_failure must not be called for 429',
                ),
            ),
            patch.object(
                UsageGate, '_handle_cap_detected', autospec=True,
                wraps=UsageGate._handle_cap_detected,
            ) as mock_cap_detected,
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        assert got.success is True
        # The first invocation must have flagged account 'a' capped.
        assert gate._accounts[0].capped is True, (
            f'expected capped, got {gate._accounts[0]!r}'
        )
        assert gate._accounts[0].auth_failed is False
        # _handle_cap_detected must have been called with a parsed resets_at.
        assert mock_cap_detected.called
        call_kwargs = mock_cap_detected.call_args.kwargs
        call_args = mock_cap_detected.call_args.args
        # autospec passes self as the first positional; resets_at is the
        # third arg in the signature (reason, resets_at, oauth_token).
        resets_at = call_kwargs.get('resets_at')
        if resets_at is None and len(call_args) >= 3:
            resets_at = call_args[2]
        assert resets_at is not None, (
            f'expected resets_at to be parsed; call_args={call_args!r} '
            f'kwargs={call_kwargs!r}'
        )

    async def test_429_all_accounts_raises_all_accounts_capped(self):
        """When every account answers HTTP 429 with a cap-message body,
        ``invoke_with_cap_retry`` must raise ``AllAccountsCappedException``.

        Uses a deadline-based raise (not count-based) so the test remains correct
        after the count guard is removed in step-2.  Monotonic is patched to simulate
        a large elapsed time so the deadline fires after the first cap hit.
        """
        gate = make_gate(['a', 'b'])
        cap_body = "You're out of extra usage · resets in 30m"

        async def fake_invoke(**_kw):
            return make_result(
                success=False, output=cap_body,
                api_error_status=429, cost_usd=0.0,
            )

        # First call → 0.0 (retry_start), all subsequent → 4000.0
        # → elapsed > cap_wait_sanity_secs=3600.0 after just one cap hit
        monotonic_values = itertools.chain([0.0], itertools.repeat(4000.0))
        with (
            patch(_INVOKE_PATCH, side_effect=fake_invoke),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', side_effect=monotonic_values),
            pytest.raises(AllAccountsCappedException),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', prompt='hi',
                cap_wait_sanity_secs=3600.0,
            )

    async def test_500_not_treated_as_auth_failure(self):
        """5xx api_error_status is NOT treated as auth failure.

        Use non-zero cost / turns so the zero-cost-instant-exit heuristic
        doesn't mask the assertion by treating the 500 as a cap hit.
        """
        gate = make_gate(['a'])
        result = make_result(
            success=True, output='server error',
            api_error_status=500, cost_usd=0.1, duration_ms=6000, turns=2,
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.api_error_status == 500
        assert gate._accounts[0].auth_failed is False

    async def test_no_api_error_status_is_noop(self):
        """api_error_status=None: the result is returned as-is, no auth handling."""
        gate = make_gate(['a'])
        result = make_result(success=True, cost_usd=0.5)  # api_error_status defaults to None
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        assert got.success is True
        assert gate._accounts[0].auth_failed is False


# ===================================================================
# TestInvokeFnParameter
# ===================================================================


@pytest.mark.asyncio
class TestInvokeFnParameter:
    """invoke_with_cap_retry accepts an invoke_fn callable for backend dispatch."""

    async def test_custom_invoke_fn_called(self):
        """When invoke_fn is passed, it is used instead of invoke_claude_agent."""
        gate = make_gate(['a'])
        custom = AsyncMock(return_value=make_result(
            success=True, cost_usd=0.1, duration_ms=6000, turns=2,
        ))
        await invoke_with_cap_retry(
            gate, 'lbl', invoke_fn=custom, backend='claude', prompt='hi',
        )
        custom.assert_awaited_once()

    async def test_invoke_fn_receives_kwargs(self):
        """Custom invoke_fn receives prompt + oauth_token + config_dir kwargs."""
        gate = make_gate(['a'])
        custom = AsyncMock(return_value=make_result(
            success=True, cost_usd=0.1, duration_ms=6000, turns=2,
        ))
        await invoke_with_cap_retry(
            gate, 'lbl', invoke_fn=custom, prompt='hello', model='sonnet',
        )
        kw = custom.call_args.kwargs
        assert kw['prompt'] == 'hello'
        assert kw['oauth_token'] == 'fake-token-a'
        assert kw['model'] == 'sonnet'

    @pytest.mark.parametrize(
        ('backend', 'expected_detect_calls'),
        [
            ('claude', ['claude']),
            ('pi', ['pi']),
            ('codex', []),
            ('gemini', []),
        ],
    )
    async def test_only_pool_backends_reach_detect_cap_hit(
        self, backend, expected_detect_calls,
    ):
        """A backend that spends the leased Claude token forwards itself to
        slot.detect_cap_hit; codex and gemini never ask the Claude pool's
        detector, because their caps are not that account's."""
        gate = make_gate(['a'])
        detect_calls: list[str] = []
        orig_detect = gate.detect_cap_hit

        def spy(stderr, result_text, backend='claude', oauth_token=None, scope=None):
            detect_calls.append(backend)
            return orig_detect(
                stderr, result_text, backend, oauth_token=oauth_token, scope=scope,
            )

        gate.detect_cap_hit = spy  # type: ignore[assignment]

        result = make_result(
            success=False, cost_usd=0.1, duration_ms=6000, turns=2,
        )
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result):
            await invoke_with_cap_retry(
                gate, 'lbl', backend=backend, prompt='hi',
            )
        assert detect_calls == expected_detect_calls

    async def test_default_invoke_fn_is_claude(self):
        """When invoke_fn is omitted, invoke_claude_agent is used."""
        gate = make_gate(['a'])
        result = make_result(
            success=True, cost_usd=0.1, duration_ms=6000, turns=2,
        )
        with patch(_INVOKE_PATCH, new_callable=AsyncMock, return_value=result) as mock_inv:
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')
        mock_inv.assert_awaited_once()


# ===================================================================
# TestNonPoolBackendCapWait
# ===================================================================


def _codex_usage_window_text(reset_at: datetime) -> str:
    """codex-cli 0.154.0's ChatGPT usage-window message, naming *reset_at*'s
    local wall-clock minute in the same zone-less 12-hour form codex prints."""
    meridiem = 'AM' if reset_at.hour < 12 else 'PM'
    return (
        "You've hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), "
        'visit https://chatgpt.com/codex/settings/usage to purchase more credits or try '
        f'again at {reset_at.hour % 12 or 12}:{reset_at.minute:02d} {meridiem}.'
    )


def _backend_cap(output: str) -> AgentResult:
    """A failed, zero-cost, instant backend cap: the shape codex exec reports."""
    return make_result(success=False, output=output, cost_usd=0.0, duration_ms=900)


@pytest.mark.asyncio
class TestNonPoolBackendCapWait:
    """A codex or gemini cap is the backend's own window, never a Claude
    account's: the loop waits it out on the SAME account instead of capping
    one and failing over. pi spends the leased Claude token, so its caps
    still cap that account.

    ``wait_for_reset=False`` keeps a wrongly capped account from being
    reopened by a background probe mid-test, and ``park_on_frozen_pool=False``
    turns a wrongly frozen pool into a loud PoolFrozen instead of a park.
    """

    @staticmethod
    def _gate() -> UsageGate:
        return make_gate(['a', 'b'], wait_for_reset=False)

    @staticmethod
    def _assert_pool_untouched(gate: UsageGate) -> None:
        assert gate.active_account_name == 'a'
        assert gate.is_paused is False
        assert gate.soonest_resets_at is None

    async def test_known_reset_sleeps_until_it_on_the_same_account(self):
        gate = self._gate()
        now_local = datetime.now().astimezone()
        reset_at = (now_local + timedelta(hours=2)).replace(second=0, microsecond=0)
        cli = scripted_invoke(
            _backend_cap(_codex_usage_window_text(reset_at)),
            make_result(output='complete', cost_usd=0.3),
        )
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='codex',
                park_on_frozen_pool=False, prompt='review this',
            )

        assert got.success is True
        assert mock_sleep.await_count == 1
        real_delta = (reset_at - now_local).total_seconds()
        assert abs(mock_sleep.await_args_list[0].args[0] - real_delta) <= 120
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-a']
        assert cli.calls[1]['prompt'] == 'review this'
        assert not cli.calls[1].get('resume_session_id')
        self._assert_pool_untouched(gate)

    async def test_passed_reset_still_backs_off_before_redispatching(self):
        """codex rounds its reset to the minute, so the minute it names can
        already have passed and be named again until the window reopens. Each
        such hit waits the doubling cooldown rather than redispatching at once."""
        gate = self._gate()
        passed_minute = datetime.now().astimezone().replace(second=0, microsecond=0)
        cap = _backend_cap(_codex_usage_window_text(passed_minute))
        cli = scripted_invoke(cap, cap, make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='codex',
                park_on_frozen_pool=False, prompt='hi',
            )

        assert got.success is True
        assert [c.args[0] for c in mock_sleep.await_args_list] == [
            _CAP_HIT_COOLDOWN_SECS, 2 * _CAP_HIT_COOLDOWN_SECS,
        ]
        self._assert_pool_untouched(gate)

    @pytest.mark.parametrize(
        ('backend', 'cap_text'),
        [
            ('codex', 'Quota exceeded. Check your plan and billing details.'),
            ('gemini', 'Error: RESOURCE_EXHAUSTED'),
        ],
    )
    async def test_unknown_reset_backs_off_without_capping(self, backend, cap_text):
        gate = self._gate()
        cli = scripted_invoke(
            _backend_cap(cap_text), _backend_cap(cap_text), make_result(output='complete'),
        )
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend=backend,
                park_on_frozen_pool=False, prompt='hi',
            )

        assert got.success is True
        assert [c.args[0] for c in mock_sleep.await_args_list] == [
            _CAP_HIT_COOLDOWN_SECS, 2 * _CAP_HIT_COOLDOWN_SECS,
        ]
        assert {c['oauth_token'] for c in cli.calls} == {'fake-token-a'}
        self._assert_pool_untouched(gate)

    async def test_max_cap_retries_bounds_the_wait_without_capping(self):
        gate = self._gate()
        cli = scripted_invoke(_backend_cap('Error: usage limit reached'))
        with (
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(AllAccountsCappedException),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='codex', max_cap_retries=1,
                park_on_frozen_pool=False, prompt='hi',
            )

        assert len(cli.calls) == 1
        self._assert_pool_untouched(gate)

    async def test_failed_reply_discussing_rate_limits_is_returned_without_waiting(self):
        """A reply that talks about rate limits and then fails for another
        reason is that failure: one dispatch, no wait, no retry."""
        gate = self._gate()
        failed = _backend_cap(
            'The cap-retry loop backs off on a rate limit before it fails over.\n'
            "Codex ran out of room in the model's context window. "
            'Start a new thread or clear earlier history before retrying.'
        )
        cli = scripted_invoke(failed, make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='codex',
                park_on_frozen_pool=False, prompt='hi',
            )

        assert got.success is False
        assert got.output == failed.output
        assert len(cli.calls) == 1
        mock_sleep.assert_not_awaited()
        self._assert_pool_untouched(gate)

    async def test_pi_cap_still_caps_the_leased_account(self):
        gate = self._gate()
        cli = scripted_invoke(
            make_result(
                success=False,
                output="You've hit your usage limit for Claude Pro. Your plan resets in 3 hours.",
            ),
            make_result(output='complete'),
        )
        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='pi', prompt='hi',
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-b']
        assert gate.active_account_name == 'b'
        assert gate.soonest_resets_at is not None


@pytest.mark.asyncio
class TestNonPoolBackendFailureSkipsHeuristicNet:
    """The zero-cost instant-exit heuristic net guesses at an unrecognised
    Claude cap. A non-pool backend's failure is never a Claude account's cap,
    so the net is backend-scoped, not disabled."""

    @staticmethod
    def _instant_generic_failure() -> AgentResult:
        return make_result(
            success=False, output='codex: unexpected failure',
            cost_usd=0.0, turns=0, duration_ms=800,
        )

    async def test_codex_failure_is_returned_without_touching_the_pool(self):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(self._instant_generic_failure(), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='codex', prompt='hi',
            )

        assert got.success is False
        assert got.output == 'codex: unexpected failure'
        assert len(cli.calls) == 1
        assert gate.active_account_name == 'a'
        assert gate.is_paused is False
        mock_sleep.assert_not_awaited()

    async def test_claude_failure_still_trips_the_net_and_fails_over(self):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(self._instant_generic_failure(), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='claude', prompt='hi',
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-b']
        assert gate.active_account_name == 'b'


@pytest.mark.asyncio
class TestNonPoolBackendAuthRejectionIsTerminal:
    """A 401/403 from a backend that does not spend the leased Claude token
    rejects that backend's own credential, so it is returned terminally and the
    pool is untouched. pi spends the token, so its rejection still marks the
    account and fails over."""

    @pytest.mark.parametrize('status', [401, 403])
    @pytest.mark.parametrize('backend', ['zcode', 'mimo', 'codex', 'gemini'])
    async def test_rejection_is_returned_without_touching_the_pool(self, backend, status):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_auth_rejected_result(status), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend=backend,
                park_on_frozen_pool=False, prompt='hi',
            )

        assert len(cli.calls) == 1
        assert got.success is False
        assert got.api_error_status == status
        assert gate.auth_failed_account_names == ()
        assert gate.active_account_name == 'a'
        assert gate.is_paused is False
        mock_sleep.assert_not_awaited()

    async def test_pi_rejection_still_marks_the_leased_account_and_fails_over(self):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_auth_rejected_result(401), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='pi',
                park_on_frozen_pool=False, prompt='hi',
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-b']
        assert gate.auth_failed_account_names == ('a',)


_ENDPOINT_ROUTES = [
    pytest.param(
        {'env_overrides': {'ANTHROPIC_BASE_URL': 'http://127.0.0.1:8317', 'ANTHROPIC_AUTH_TOKEN': 'proxy-key'}},
        id='env-base-url-and-token',
    ),
    pytest.param({'env_overrides': {'ANTHROPIC_BASE_URL': 'http://127.0.0.1:8317'}}, id='env-base-url-only'),
    pytest.param({'env_overrides': {'ANTHROPIC_AUTH_TOKEN': 'proxy-key'}}, id='env-token-only'),
    pytest.param(
        {'endpoint': ClaudeEndpoint(base_url='http://127.0.0.1:8317', auth_token='proxy-key')},
        id='endpoint-kwarg',
    ),
]


@pytest.mark.asyncio
class TestEndpointRoutedClaudeLeavesThePoolAlone:
    """A claude invocation sent to an explicit endpoint (``endpoint=``, or an
    endpoint variable in ``env_overrides``) presents that endpoint's
    credential, not the leased account's, so the endpoint's verdicts are never
    the account's: a 401/403 is terminal, a cap is waited out on the same
    account, and an instant failure never trips the heuristic net."""

    @pytest.mark.defect('explore:20261202T072310:3')
    @pytest.mark.parametrize('status', [401, 403])
    @pytest.mark.parametrize('route', _ENDPOINT_ROUTES)
    async def test_endpoint_rejection_is_terminal_and_leaves_the_pool_alone(self, route, status):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_auth_rejected_result(status), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='claude',
                park_on_frozen_pool=False, prompt='hi', **route,
            )

        assert len(cli.calls) == 1
        for key, value in route.items():
            assert cli.calls[0][key] == value
        assert got.success is False
        assert got.api_error_status == status
        assert gate.auth_failed_account_names == ()
        assert gate.active_account_name == 'a'
        assert gate.is_paused is False
        mock_sleep.assert_not_awaited()

    async def test_plain_claude_rejection_still_fails_over(self):
        """Env overrides that select no endpoint leave the verdict the account's."""
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_auth_rejected_result(401), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='claude',
                park_on_frozen_pool=False, prompt='hi',
                env_overrides={'CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR': '1'},
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-b']
        assert gate.auth_failed_account_names == ('a',)

    @pytest.mark.parametrize('route', _ENDPOINT_ROUTES)
    async def test_endpoint_routed_pi_rejection_still_fails_over(self, route):
        """pi is not route-checked: it is not known to honour the endpoint variables."""
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_auth_rejected_result(401), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='pi',
                park_on_frozen_pool=False, prompt='hi', **route,
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-b']
        assert gate.auth_failed_account_names == ('a',)

    @pytest.mark.parametrize('route', _ENDPOINT_ROUTES)
    async def test_endpoint_cap_is_waited_out_on_the_same_account(self, route):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(make_cap_result(), make_result(output='complete'))
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='claude',
                park_on_frozen_pool=False, prompt='hi', **route,
            )

        assert got.success is True
        assert [c['oauth_token'] for c in cli.calls] == ['fake-token-a', 'fake-token-a']
        assert mock_sleep.await_count == 1
        assert gate.active_account_name == 'a'
        assert gate.soonest_resets_at is None
        assert gate.is_paused is False

    @pytest.mark.parametrize('route', _ENDPOINT_ROUTES)
    async def test_endpoint_instant_failure_skips_the_heuristic_net(self, route):
        gate = make_gate(['a', 'b'], wait_for_reset=False)
        cli = scripted_invoke(
            make_result(
                success=False, output='claude: unexpected failure',
                cost_usd=0.0, turns=0, duration_ms=800,
            ),
            make_result(output='complete'),
        )
        with patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep:
            got = await invoke_with_cap_retry(
                gate, 'lbl', invoke_fn=cli, backend='claude',
                park_on_frozen_pool=False, prompt='hi', **route,
            )

        assert len(cli.calls) == 1
        assert got.success is False
        assert got.output == 'claude: unexpected failure'
        assert gate.active_account_name == 'a'
        assert gate.is_paused is False
        assert gate.soonest_resets_at is None
        mock_sleep.assert_not_awaited()


# ===================================================================
# TestVestigialParamsRemoved  (step-1 regression guard)
# ===================================================================


class TestVestigialParamsRemoved:
    """Regression guard: vestigial params and constants must not exist after task-1401/step-2.

    RED until step-2 removes max_cap_retries / cap_retry_deadline_secs from the
    invoke_with_cap_retry signature and deletes the corresponding module constants.

    task-1401's ``max_cap_retries`` was vestigial because it was never wired
    into the heuristic cap-hit branch (only the exact-detect branch honoured
    it) — a count bound that silently didn't apply uniformly. Task 2136
    (W4-zeta) reintroduces a parameter with the same name but wires it into
    the shared ``_check_cap_wait`` choke point that BOTH cap branches call,
    fixing the original defect rather than resurrecting it — see
    TestCapRetryMaxCapRetries. Only the signature guard below is retired;
    the deadline_secs / constant-importability guards still hold.
    """

    def test_signature_has_no_cap_retry_deadline_secs(self):
        """invoke_with_cap_retry must NOT have a cap_retry_deadline_secs parameter."""
        params = inspect.signature(invoke_with_cap_retry).parameters
        assert 'cap_retry_deadline_secs' not in params, (
            'cap_retry_deadline_secs is vestigial (task-1401): remove it from the signature'
        )

    def test_default_max_cap_retries_not_importable(self):
        """_DEFAULT_MAX_CAP_RETRIES must NOT be importable from shared.cli_invoke."""
        with pytest.raises(ImportError):
            from shared.cli_invoke import _DEFAULT_MAX_CAP_RETRIES  # type: ignore[attr-defined]  # noqa: PLC0415, F401, I001

    def test_default_cap_retry_deadline_secs_not_importable(self):
        """_DEFAULT_CAP_RETRY_DEADLINE_SECS must NOT be importable from shared.cli_invoke."""
        with pytest.raises(ImportError):
            from shared.cli_invoke import _DEFAULT_CAP_RETRY_DEADLINE_SECS  # type: ignore[attr-defined]  # noqa: PLC0415, F401, I001


# ===================================================================
# TestNoGatePrivateReachIns  (task W4-ε, PRD §7.4, step 3 — B6 guard)
# ===================================================================


def _cli_invoke_source() -> str:
    """Raw source text of shared.cli_invoke — used by structural reach-in guards."""
    return inspect.getsource(cli_invoke_module)


class TestNoGatePrivateReachIns:
    """B6 structural guard: cli_invoke.py must not cross-module reach into
    UsageGate privates, nor manually settle an InvokeSlot.

    Before task W4-ε, invoke_with_cap_retry called ``UsageGate._handle_auth_failure``
    / ``UsageGate._handle_cap_detected`` directly (crossing the module boundary
    into gate-private methods) and paired that with a manual ``slot.settle()``.
    ``InvokeSlot.report(outcome)`` now applies the transition AND settles the
    slot atomically — the two-step reach-in-then-settle pattern must not exist
    in cli_invoke.py at all. RED until step 4 deletes the last two reach-in
    sites (the AuthFailed branch and the heuristic zero-cost-instant-exit
    branch).
    """

    def test_no_handle_auth_failure_reach_in(self):
        source = _cli_invoke_source()
        assert '_handle_auth_failure' not in source, (
            'cli_invoke.py must not reach into UsageGate._handle_auth_failure — '
            'use slot.report(outcome) instead (task W4-ε)'
        )

    def test_no_handle_cap_detected_reach_in(self):
        source = _cli_invoke_source()
        assert '_handle_cap_detected' not in source, (
            'cli_invoke.py must not reach into UsageGate._handle_cap_detected — '
            'use slot.report(outcome) instead (task W4-ε)'
        )

    def test_no_manual_slot_settle_reach_in(self):
        source = _cli_invoke_source()
        assert 'slot.settle(' not in source, (
            'cli_invoke.py must not manually call slot.settle() — '
            'slot.report(outcome) settles atomically (task W4-ε)'
        )


# ===================================================================
# TestProbeSlotLeakOnExceptionRegression  (task W4-ε, step 3 — B6 guard)
# ===================================================================


@pytest.mark.asyncio
class TestProbeSlotLeakOnExceptionRegression:
    """Regression lock (real UsageGate + real InvokeSlot): PROBE_IN_FLIGHT is
    released via ``invoke_slot()``'s ``__aexit__`` safety net when the invoked
    fn raises — BEFORE any ``slot.report(outcome)`` call can run (the
    exception fires while awaiting ``invoke()``, upstream of
    classify_invocation/report). Locks this exact behavior across the W4-ε
    reach-in-deletion rewiring: an account must never be left wedged in
    PROBE_IN_FLIGHT just because ``report()`` never got a chance to run.
    """

    async def test_probe_in_flight_released_when_invoke_raises(self):
        gate = make_gate(['a'])
        acct = gate._accounts[0]
        acct.probing = True  # before_invoke() claims PROBING -> PROBE_IN_FLIGHT

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=RuntimeError('boom')),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(RuntimeError, match='boom'),
        ):
            await invoke_with_cap_retry(gate, 'lbl', prompt='hi')

        assert acct.phase == AccountPhase.AVAILABLE, (
            'PROBE_IN_FLIGHT must be released via __aexit__ even though '
            'report() never ran — the invoke() call raised before '
            'classify_invocation/report could execute'
        )
        assert acct.probe_in_flight is False
        assert gate._open.is_set(), '_open event must be re-opened (gate not deadlocked)'


# ===================================================================
# TestInvokeSlotReport  (task W4-ε, PRD §7.4, step 1)
# ===================================================================


def _make_probe_in_flight_slot(gate: UsageGate) -> tuple[AccountState, InvokeSlot]:
    """Put gate's sole account into PROBE_IN_FLIGHT and wrap it in a real InvokeSlot.

    Mirrors the state before_invoke() leaves an account in after claiming a
    probe slot (PROBING -> PROBE_IN_FLIGHT) — the precondition InvokeSlot.report()
    runs under in production. Every report() outcome maps to a legal edge from
    PROBE_IN_FLIGHT (_LEGAL_TRANSITIONS[PROBE_IN_FLIGHT] == {AVAILABLE, CAPPED,
    AUTH_FAILED}), so a single starting phase exercises every variant.
    """
    acct = gate._accounts[0]
    acct.probe_in_flight = True
    lease = AccountLease(name=acct.name, token=acct.token, generation=acct.generation)
    return acct, InvokeSlot(gate, lease)


class TestInvokeSlotReport:
    """InvokeSlot.report(outcome) applies the matching gate transition AND
    settles the slot, atomically, for every InvocationOutcome variant — the
    B6 'settled iff gate informed' invariant (PRD §7.4, task W4-ε).
    """

    def test_ok_confirms_account_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        acct.near_cap = True

        slot.report(OK())

        assert acct.phase == AccountPhase.AVAILABLE
        assert acct.near_cap is False
        assert slot._settled is True

    def test_cap_hit_transitions_to_capped_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        resets_at = datetime(2026, 7, 8, 12, 0, tzinfo=UTC)

        slot.report(CapHit(resets_at=resets_at, reason='cap hit reason'))

        assert acct.phase == AccountPhase.CAPPED
        assert acct.resets_at == resets_at
        assert slot._settled is True

    def test_auth_failed_transitions_to_auth_failed_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)

        slot.report(AuthFailed(status=403))

        assert acct.phase == AccountPhase.AUTH_FAILED
        assert slot._settled is True

    def test_auth_failed_reason_carries_body_snippet(self):
        """The response-body snippet must reach the gate, not just the status.

        The bare 'HTTP 403' cannot distinguish OAuth revocation from expiry from
        an org-policy block — the distinction b68eea415b dropped (task 4042).
        """
        gate = make_gate(['a'])
        _acct, slot = _make_probe_in_flight_slot(gate)
        gate._handle_auth_failure = MagicMock(return_value=True)

        slot.report(AuthFailed(status=403, body='OAuth token has been revoked'))

        assert gate._handle_auth_failure.call_args.args[0] == (
            'HTTP 403: OAuth token has been revoked'
        )
        # The settle-in-finally invariant must not be disturbed.
        assert slot._settled is True

    def test_auth_failed_reason_is_bare_status_when_body_empty(self):
        gate = make_gate(['a'])
        _acct, slot = _make_probe_in_flight_slot(gate)
        gate._handle_auth_failure = MagicMock(return_value=True)

        slot.report(AuthFailed(status=401))

        assert gate._handle_auth_failure.call_args.args[0] == 'HTTP 401'
        assert slot._settled is True

    def test_near_cap_annotates_releases_probe_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)

        slot.report(NearCap(reason="You're close to your usage limit"))

        assert acct.near_cap is True
        # NearCap is an annotation, not a block — the probe claim must still
        # be released rather than left wedged at PROBE_IN_FLIGHT.
        assert acct.phase == AccountPhase.AVAILABLE
        assert slot._settled is True

    def test_failure_releases_probe_without_phase_change_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)

        slot.report(Failure(kind='unclassified'))

        assert acct.phase == AccountPhase.AVAILABLE
        assert acct.capped is False
        assert acct.auth_failed is False
        assert slot._settled is True

    def test_zero_output_wedge_releases_probe_without_phase_change_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)

        slot.report(ZeroOutputWedge())

        assert acct.phase == AccountPhase.AVAILABLE
        assert acct.capped is False
        assert acct.auth_failed is False
        assert slot._settled is True

    def test_cli_local_error_releases_probe_without_phase_change_and_settles(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)

        slot.report(CliLocalError(marker='unrecognized arguments'))

        assert acct.phase == AccountPhase.AVAILABLE
        assert acct.capped is False
        assert acct.auth_failed is False
        assert slot._settled is True


# ===================================================================
# TestReportStaleLease  (task W4-ε, PRD §7.4, step 5 — Q4 fail-safe)
# ===================================================================


class TestReportStaleLease:
    """InvokeSlot.report() on a stale lease: log-and-proceed, never hard-fail
    (Q4 fail-safe, PRD §7.4, task W4-ε).

    A lease goes stale when the leased account's ``generation`` has drifted
    past the snapshot captured in the lease (a concurrent sibling
    re-transitioned the same account) — ``UsageGate.lease_is_current``
    returns False. ``report()`` must still apply the outcome's transition
    and settle; it only logs + fires a telemetry event, never raises.
    """

    def test_stale_lease_logs_warning(self, caplog):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        acct.generation += 1  # drift generation past the lease snapshot

        with caplog.at_level(logging.WARNING):
            slot.report(CapHit(resets_at=None, reason='cap'))

        assert 'stale' in caplog.text.lower()
        assert acct.name in caplog.text

    def test_stale_lease_fires_lease_stale_cost_event(self):
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        acct.generation += 1
        gate._fire_cost_event = MagicMock()

        slot.report(CapHit(resets_at=None, reason='cap'))

        gate._fire_cost_event.assert_called_once()
        call_args = gate._fire_cost_event.call_args.args
        assert call_args[0] == acct.name
        assert call_args[1] == 'lease_stale'
        details = json.loads(call_args[2])
        assert details['outcome'] == 'CapHit'

    def test_stale_lease_still_applies_transition_and_settles(self):
        """Log-and-proceed: a stale lease never blocks the transition."""
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        acct.generation += 1

        slot.report(CapHit(resets_at=None, reason='cap'))

        assert acct.phase == AccountPhase.CAPPED
        assert slot._settled is True

    def test_fresh_lease_does_not_fire_stale_event(self):
        """Sanity check: a current (non-drifted) lease takes the quiet path."""
        gate = make_gate(['a'])
        acct, slot = _make_probe_in_flight_slot(gate)
        gate._fire_cost_event = MagicMock()

        slot.report(OK())

        gate._fire_cost_event.assert_not_called()


# ===================================================================
# TestCapRetryMaxCapRetries  (task W4-zeta step-1)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryMaxCapRetries:
    """max_cap_retries: optional count-based bound on consecutive cap hits.

    A count-based sibling of the time-based cap_wait_sanity_secs bound —
    both are enforced by the same _check_cap_wait choke point and both raise
    the same AllAccountsCappedException. None (default) preserves today's
    patient, count-unbounded behaviour for every existing caller.
    """

    async def test_max_cap_retries_raises_after_n(self):
        """Raises AllAccountsCappedException on the Nth cap hit, before its sleep."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(side_effect=[True, True, True, False]),
            active_account_name='acct',
        )
        capped = make_cap_result(session_id='')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, capped, capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'bounded', prompt='hi', max_cap_retries=3,
            )
        assert mock_inv.await_count == 3
        assert mock_sleep.await_count == 2
        assert exc_info.value.retries == 3
        assert exc_info.value.label == 'bounded'

    async def test_max_cap_retries_none_does_not_bound_by_count(self):
        """Default (None) preserves the existing patient, count-unbounded wait."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(side_effect=[True, True, True, True, False]),
            active_account_name='acct',
        )
        capped = make_result(session_id='')
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, capped, capped, capped, ok]),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            patch('shared.cli_invoke.time.monotonic', return_value=0.0),
        ):
            got = await invoke_with_cap_retry(
                gate, 'unbounded', prompt='hi',
            )
        assert got.success is True

    async def test_max_cap_retries_raises_after_n_on_heuristic_branch(self):
        """The count bound is also enforced on the heuristic (zero-cost
        instant-exit) cap path, not just the exact-detect path.

        Mirrors test_max_cap_retries_raises_after_n but drives detect_cap_hit
        to False so every cap hit routes through the second _check_cap_wait
        call site (the heuristic branch) instead of the exact-detect one —
        guarding against a regression that drops or alters that call site.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok'] * 5),
            detect_cap_hit=MagicMock(side_effect=[False, False, False, False]),
            active_account_name='acct',
        )
        gate.lease_is_current = MagicMock(return_value=True)  # attributed
        heuristic = AgentResult(
            success=False,
            output='weird-unrecognised',
            cost_usd=0.0,
            turns=0,
            duration_ms=100,
            session_id='',
        )
        ok = make_result()
        with (
            patch(
                _INVOKE_PATCH, new_callable=AsyncMock,
                side_effect=[heuristic, heuristic, heuristic, ok],
            ) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock) as mock_sleep,
            pytest.raises(AllAccountsCappedException) as exc_info,
        ):
            await invoke_with_cap_retry(
                gate, 'bounded-heuristic', prompt='hi', max_cap_retries=3,
            )
        assert mock_inv.await_count == 3
        assert mock_sleep.await_count == 2
        assert exc_info.value.retries == 3
        assert exc_info.value.label == 'bounded-heuristic'


# ===================================================================
# TestCapRetryRebuildPrompt  (task W4-zeta step-3)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryRebuildPrompt:
    """rebuild_prompt: optional no-arg builder consulted before every retry.

    A FRESH cap retry sends what it builds, so the caller can rebuild its
    prompt (e.g. with fresh pending escalations) instead of reusing the stale
    original_prompt. The resumable path (session_id present) still consults
    it but keeps CAP_HIT_RESUME_PROMPT. The full contract is pinned in
    test_cap_retry_prompt_builder.py.
    """

    async def test_rebuild_prompt_invoked_on_unresumable_cap(self):
        """On a cap hit with no session_id, rebuild_prompt() replaces the prompt."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        capped = make_cap_result(session_id='')  # unresumable
        ok = make_result()
        rebuild = AsyncMock(return_value='FRESH ESCALATIONS PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', prompt='original', rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'FRESH ESCALATIONS PROMPT'
        assert 'resume_session_id' not in second.kwargs

    async def test_rebuild_prompt_consulted_but_discarded_on_resumable_cap(self):
        """On a cap hit WITH a session_id, the builder is consulted but the resume keeps its prompt."""
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        capped = make_cap_result(session_id='sess-1')  # resumable
        ok = make_result()
        rebuild = AsyncMock(return_value='FRESH ESCALATIONS PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', prompt='original', rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('resume_session_id') == 'sess-1'
        assert second.kwargs.get('prompt') == CAP_HIT_RESUME_PROMPT

    async def test_rebuild_prompt_invoked_on_heuristic_cap(self):
        """On the heuristic (zero-cost instant-exit) unresumable cap path,
        rebuild_prompt() also replaces the prompt.

        Covers the second FRESH cap-retry site — the exact-detect branch
        (test_rebuild_prompt_invoked_on_unresumable_cap) and this heuristic
        branch are the two places _reset_for_fresh_retry runs on a cap hit.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[False, False]),
            active_account_name='acct',
        )
        gate.lease_is_current = MagicMock(return_value=True)  # attributed
        heuristic = AgentResult(
            success=False,
            output='weird-unrecognised',
            cost_usd=0.0,
            turns=0,
            duration_ms=100,
            session_id='',
        )
        ok = make_result()
        rebuild = AsyncMock(return_value='HEUR REBUILD')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[heuristic, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl', prompt='original', rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'HEUR REBUILD'

    async def test_rebuild_prompt_failure_falls_back_to_original_prompt(self):
        """A rebuild_prompt hook that raises degrades gracefully.

        The retry loop must not die from a transient hook failure (e.g. an
        I/O/MCP error while re-gathering pending escalations) — it should log
        and fall back to the original prompt already restored by
        _reset_for_fresh_retry, instead of propagating the exception out of
        the cap-retry loop.
        """
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct',
        )
        capped = make_cap_result(session_id='')  # unresumable
        ok = make_result()
        rebuild = AsyncMock(side_effect=RuntimeError('transient MCP failure'))
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[capped, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            got = await invoke_with_cap_retry(
                gate, 'lbl', prompt='original', rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        assert got.success is True
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'original'
        assert 'resume_session_id' not in second.kwargs


# ===================================================================
# TestCapRetryResumeDeliversPrompt  (task W4-eta step-4)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryResumeDeliversPrompt:
    """resume_delivers_prompt: opt-out flag for a caller-initiated resume to
    deliver its real prompt instead of the crash-recovery placeholder.

    Default (False) preserves the existing workflow._invoke crash-recovery
    contract: the prompt is overwritten to CRASH_RECOVERY_RESUME_PROMPT
    whenever the caller pre-sets resume_session_id. When True (the steward's
    live continuation — the resumed session must receive NEW content not yet
    present in the session), the caller's real prompt is delivered unchanged.

    FAILS RED: resume_delivers_prompt is not yet wired to the prompt-swap
    guard, so the flagged call's prompt is still unconditionally overwritten.
    """

    async def test_resume_delivers_real_prompt_when_flag_set(self):
        """resume_delivers_prompt=True: the real prompt reaches invoke_fn unmodified."""
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='real-continuation',
                resume_session_id='sess-x',
                resume_delivers_prompt=True,
            )
        first = mock_inv.call_args_list[0]
        assert first.kwargs.get('prompt') == 'real-continuation'
        assert first.kwargs.get('resume_session_id') == 'sess-x'

    async def test_resume_still_overwrites_prompt_by_default(self):
        """Default (resume_delivers_prompt omitted) keeps the crash-recovery swap.

        Guards the workflow._invoke contract: a crash-recovered session
        already holds full task context, so it must keep receiving 'continue'
        rather than the caller's stale original prompt.
        """
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        ok = make_result()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='real-continuation',
                resume_session_id='sess-x',
            )
        first = mock_inv.call_args_list[0]
        assert first.kwargs.get('prompt') == CRASH_RECOVERY_RESUME_PROMPT
        assert first.kwargs.get('resume_session_id') == 'sess-x'


# ===================================================================
# TestCapRetryResumePrompt  (task 3985)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryResumePrompt:
    """resume_prompt names the continuation a caller-initiated resume's first
    dispatch sends in place of ``prompt``; ``prompt`` stays the real briefing
    for any fresh fallback.
    """

    async def test_resume_prompt_replaces_prompt_on_caller_resume(self):
        gate = _mock_gate(
            account_count=1,
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[make_result()]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='REAL TASK PROMPT',
                resume_session_id='sess-x',
                resume_prompt=PROGRESS_TIMEOUT_RESUME_PROMPT,
            )
        first = mock_inv.call_args_list[0]
        assert first.kwargs.get('prompt') == PROGRESS_TIMEOUT_RESUME_PROMPT
        assert first.kwargs.get('resume_session_id') == 'sess-x'

    async def test_resume_prompt_fresh_fallback_restores_real_prompt(self):
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        with (
            patch(
                _INVOKE_PATCH, new_callable=AsyncMock,
                side_effect=[measured_resume_rejection('sess-1'), make_result()],
            ) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='REAL TASK PROMPT',
                resume_session_id='sess-1',
                resume_prompt='CONTINUE-X',
            )
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'REAL TASK PROMPT'
        assert 'resume_session_id' not in second.kwargs

    async def test_resume_prompt_with_resume_delivers_prompt_raises(self):
        gate = _mock_gate(account_count=1, active_account_name='acct')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(ValueError, match='resume_prompt'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='REAL TASK PROMPT',
                resume_session_id='sess-x',
                resume_delivers_prompt=True,
                resume_prompt='X',
            )
        mock_inv.assert_not_awaited()

    async def test_blank_resume_prompt_raises(self):
        gate = _mock_gate(account_count=1, active_account_name='acct')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(ValueError, match='lbl resume_prompt'),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='REAL TASK PROMPT',
                resume_session_id='sess-x',
                resume_prompt='   ',
            )
        mock_inv.assert_not_awaited()


# ===================================================================
# TestCapRetryResumeFailureRebuildsPrompt  (task W4-eta step-6)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryResumeFailureRebuildsPrompt:
    """When the CLI rejects a live-continuation resume
    (resume_delivers_prompt=True), the fresh-fallback retry must rebuild
    context via the caller's rebuild_prompt hook rather than reusing the
    stale continuation original_prompt.

    With resume_delivers_prompt=True, original_prompt IS the continuation
    prompt (valid only inside the resumed session) — handing it back
    unchanged to a brand-new session is context-less. This mirrors the two
    existing fresh-fallback rebuild call sites (TestCapRetryRebuildPrompt)
    for the third, resume-rejection site.
    """

    async def test_non_cap_resume_failure_rebuilds_prompt(self):
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(side_effect=[False, False]),
            active_account_name='acct',
        )
        resume_fail = measured_resume_rejection('sess-1')
        ok = make_result()
        rebuild = AsyncMock(return_value='REBUILT-FULL-PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[resume_fail, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='continuation',
                resume_session_id='sess-1',
                resume_delivers_prompt=True,
                rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'REBUILT-FULL-PROMPT'
        assert 'resume_session_id' not in second.kwargs


# ===================================================================
# TestCapRetryWedgeAndAuthRebuildPrompt  (task W4-eta step-8)
# ===================================================================


@pytest.mark.asyncio
class TestCapRetryWedgeAndAuthRebuildPrompt:
    """The two remaining reset-to-fresh branches — zero-output-wedge
    (cli_invoke.py ~961) and auth-failure (~923) — must ALSO rebuild context
    via the caller's ``rebuild_prompt`` hook, mirroring the fix step-7 applied
    to the resume-rejection branch (``TestCapRetryResumeFailureRebuildsPrompt``).

    With ``resume_delivers_prompt=True`` (the steward), ``original_prompt`` IS
    the per-escalation continuation prompt — valid only inside the resumed
    session. A live-continuation resume that wedges or auth-fails must not
    hand that context-less prompt to the fresh retry.
    """

    async def test_wedge_branch_rebuilds_prompt(self):
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        wedge = AgentResult(
            success=False, output='', cost_usd=0.0,
            duration_ms=300_000, turns=0, session_id='sess-1',
            timed_out=True,
        )
        ok = make_result()
        rebuild = AsyncMock(return_value='REBUILT-FULL-PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[wedge, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='continuation',
                resume_session_id='sess-1',
                resume_delivers_prompt=True,
                rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'REBUILT-FULL-PROMPT'
        assert 'resume_session_id' not in second.kwargs

    async def test_auth_failure_branch_rebuilds_prompt(self):
        gate = _mock_gate(
            account_count=1,
            before_invoke=AsyncMock(side_effect=['tok', 'tok']),
            detect_cap_hit=MagicMock(return_value=False),
            active_account_name='acct',
        )
        auth_fail = make_result(
            success=False, output='', api_error_status=401, cost_usd=0.0,
        )
        ok = make_result()
        rebuild = AsyncMock(return_value='REBUILT-FULL-PROMPT')
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=[auth_fail, ok]) as mock_inv,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await invoke_with_cap_retry(
                gate, 'lbl',
                prompt='continuation',
                resume_session_id='sess-1',
                resume_delivers_prompt=True,
                rebuild_prompt=rebuild,
            )
        rebuild.assert_awaited_once_with()
        second = mock_inv.call_args_list[1]
        assert second.kwargs.get('prompt') == 'REBUILT-FULL-PROMPT'
        assert 'resume_session_id' not in second.kwargs
