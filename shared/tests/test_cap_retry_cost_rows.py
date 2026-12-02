"""shared.cli_invoke.invoke_with_cap_retry writes one invocations row per dispatched attempt, so the spend of superseded and raising attempts reaches the cost store (task 4001)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _usage_gate_test_helpers import make_mock_cost_store

from shared.cli_invoke import AgentResult, AllAccountsCappedException, invoke_with_cap_retry
from shared.testing import make_gate_mock

_SLEEP_PATCH = 'shared.cli_invoke.asyncio.sleep'


def _capped(cost_usd: float = 0.5) -> AgentResult:
    return AgentResult(success=False, output='usage limit', cost_usd=cost_usd, session_id='s1')


def _succeeded(cost_usd: float) -> AgentResult:
    return AgentResult(
        success=True, output='done', cost_usd=cost_usd, turns=3, duration_ms=9000,
    )


def _rows(cost_store: AsyncMock) -> list[dict]:
    return [c.kwargs for c in cost_store.save_invocation.await_args_list]


async def test_superseded_cap_hit_and_returned_attempt_each_write_a_row():
    gate = make_gate_mock(account_count=2, detect_cap_hit=MagicMock(side_effect=[True, False]))
    cost_store = make_mock_cost_store()
    invoke_fn = AsyncMock(side_effect=[_capped(0.5), _succeeded(1.25)])

    with patch(_SLEEP_PATCH, new_callable=AsyncMock):
        await invoke_with_cap_retry(
            gate, 'rows[cap-then-success]', invoke_fn=invoke_fn, cost_store=cost_store,
            resume_on_cap_hit=False, prompt='p',
        )

    first, second = _rows(cost_store)
    assert [first['cost_usd'], second['cost_usd']] == [0.5, 1.25]
    assert second['started_at'] >= first['completed_at']
    assert first['cost_usd'] + second['cost_usd'] == pytest.approx(1.75)


async def test_cap_storm_that_raises_still_writes_every_attempt():
    gate = make_gate_mock(account_count=2, detect_cap_hit=MagicMock(return_value=True))
    cost_store = make_mock_cost_store()
    invoke_fn = AsyncMock(side_effect=[_capped(0.5) for _ in range(10)])

    with patch(_SLEEP_PATCH, new_callable=AsyncMock), pytest.raises(AllAccountsCappedException):
        await invoke_with_cap_retry(
            gate, 'rows[cap-storm]', invoke_fn=invoke_fn, cost_store=cost_store,
            resume_on_cap_hit=False, max_cap_retries=3, prompt='p',
        )

    rows = _rows(cost_store)
    assert len(rows) == invoke_fn.await_count
    assert [r['cost_usd'] for r in rows] == [0.5] * invoke_fn.await_count


async def test_declined_retry_writes_the_last_attempt_once():
    gate = make_gate_mock(account_count=2, detect_cap_hit=MagicMock(return_value=True))
    cost_store = make_mock_cost_store()
    invoke_fn = AsyncMock(side_effect=[_capped(0.5), _succeeded(1.0)])

    with patch(_SLEEP_PATCH, new_callable=AsyncMock):
        result = await invoke_with_cap_retry(
            gate, 'rows[declined]', invoke_fn=invoke_fn, cost_store=cost_store,
            resume_on_cap_hit=False, rebuild_prompt=AsyncMock(return_value=None), prompt='p',
        )

    assert result.retry_aborted
    assert invoke_fn.await_count == 1
    assert [r['cost_usd'] for r in _rows(cost_store)] == [0.5]


async def test_gateless_rejected_attempt_writes_its_own_row():
    rejected = AgentResult(
        success=False,
        output='',
        subtype='error_cli_input_rejected',
        stderr=(
            'Error: Input must be provided either through stdin or as a prompt '
            'argument when using --print\n'
        ),
        turns=0,
        cost_usd=0.0,
        duration_ms=2100,
    )
    dispatched_at: list[str] = []
    scripted = [rejected, _succeeded(0.42)]

    async def invoke_fn(**_kwargs) -> AgentResult:
        dispatched_at.append(datetime.now(UTC).isoformat())
        return scripted[len(dispatched_at) - 1]

    cost_store = make_mock_cost_store()
    returned = await invoke_with_cap_retry(
        None, 'rows[gateless]', invoke_fn=invoke_fn, cost_store=cost_store, prompt='p',
    )

    rows = _rows(cost_store)
    assert len(rows) == 2
    assert [r['cost_usd'] for r in rows] == [0.0, 0.42]
    for row, at in zip(rows, dispatched_at, strict=True):
        assert row['started_at'] <= at <= row['completed_at']
    assert rows[-1]['cost_usd'] == returned.cost_usd
