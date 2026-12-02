"""The escalation-watcher-auto rotation's dispatch through invoke_with_cap_retry:
its cap-hit policy (task 4837) and its cost capture (task 4001).

A rotation is a stateless triage loop over a queue it re-reads every cycle,
so a capped rotation must retry FRESH: its own prompt and charter, never a
``--resume`` carrying only a continuation prompt.  The retry loop is also
count-bounded, so a pathological cap storm surfaces as
``AllAccountsCappedException`` to the supervisor rather than spinning
invisibly inside one call.  Every dispatched attempt, superseded or raising,
reaches the cost total the watcher daily ceiling reads.  Driven through
``Harness._run_watcher_rotation`` with the real ``invoke_with_cap_retry``.
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import _init_harness_state_for_test
from shared.cli_invoke import AgentResult, AllAccountsCappedException
from shared.cost_store import CostStore
from shared.testing import make_gate_mock

from orchestrator.config import OrchestratorConfig
from orchestrator.harness import _WATCHER_MAX_CAP_RETRIES, Harness

_INVOKE_PATCH = 'orchestrator.harness.invoke_agent'
_SLEEP_PATCH = 'shared.cli_invoke.asyncio.sleep'


def _rotation_harness(tmp_path: Path, gate: MagicMock) -> Harness:
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    h.config = OrchestratorConfig(project_root=tmp_path)
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    h.usage_gate = gate
    h.cost_store = MagicMock(save_invocation=AsyncMock())
    h._run_id = 'run-cap-policy'
    h.mcp = MagicMock()
    h.mcp.mcp_config_json.return_value = {'mcp': 'sentinel'}
    return h


def _capped(session_id: str) -> AgentResult:
    return AgentResult(success=False, output='usage limit', cost_usd=0.5, session_id=session_id)


class TestWatcherRotationCapPolicy:
    @pytest.mark.asyncio
    async def test_capped_rotation_retries_fresh_not_resumed(self, tmp_path: Path) -> None:
        gate = make_gate_mock(
            account_count=2,
            detect_cap_hit=MagicMock(side_effect=[True, False]),
        )
        h = _rotation_harness(tmp_path, gate)
        digest = AgentResult(
            success=True, output='digest', cost_usd=0.5, turns=3, duration_ms=9000,
        )

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[_capped('sess-w'), digest]) as invoke_agent,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
        ):
            await h._run_watcher_rotation()

        first, retry = (c.kwargs for c in invoke_agent.call_args_list)
        assert 'ROTATION_ESCALATIONS=' in first['prompt']
        assert 'resume_session_id' not in retry
        assert retry['prompt'] == first['prompt']
        assert retry['system_prompt'] == first['system_prompt']

    @pytest.mark.asyncio
    async def test_cap_retry_loop_is_bounded(self, tmp_path: Path) -> None:
        gate = make_gate_mock(
            account_count=2,
            detect_cap_hit=MagicMock(return_value=True),
        )
        h = _rotation_harness(tmp_path, gate)

        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock,
                  side_effect=[_capped(f'sess-{i}') for i in range(100)]) as invoke_agent,
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(AllAccountsCappedException) as ei,
        ):
            await h._run_watcher_rotation()

        assert ei.value.retries == invoke_agent.await_count
        assert ei.value.retries == _WATCHER_MAX_CAP_RETRIES



async def _watcher_spend(
    tmp_path: Path,
    gate: MagicMock,
    results: list[AgentResult],
    *,
    raises: type[BaseException] | None = None,
) -> float:
    """Run one rotation against a real runs.db and return the watcher total
    ``CostStore.cost_totals_in_window`` reports, the figure
    ``Harness._enforce_cost_ceilings`` compares with the watcher ceiling."""
    h = _rotation_harness(tmp_path, gate)
    store = CostStore(tmp_path / 'runs.db')
    await store.open()
    h.cost_store = store
    try:
        start_iso = datetime.now(UTC).isoformat()
        with (
            patch(_INVOKE_PATCH, new_callable=AsyncMock, side_effect=results),
            patch(_SLEEP_PATCH, new_callable=AsyncMock),
            pytest.raises(raises) if raises else nullcontext(),
        ):
            await h._run_watcher_rotation()
        end_iso = datetime.now(UTC).isoformat()
        _, watcher = await store.cost_totals_in_window(start_iso, end_iso)
    finally:
        await store.close()
    return watcher


class TestWatcherRotationCostCapture:
    @pytest.mark.asyncio
    async def test_superseded_capped_attempt_counts_toward_the_ceiling(
        self, tmp_path: Path,
    ) -> None:
        gate = make_gate_mock(
            account_count=2,
            detect_cap_hit=MagicMock(side_effect=[True, False]),
        )
        digest = AgentResult(
            success=True, output='digest', cost_usd=0.5, turns=3, duration_ms=9000,
        )

        watcher = await _watcher_spend(tmp_path, gate, [_capped('sess-w'), digest])

        assert watcher == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_cap_storm_that_raises_counts_every_attempt(self, tmp_path: Path) -> None:
        gate = make_gate_mock(
            account_count=2,
            detect_cap_hit=MagicMock(return_value=True),
        )
        storm = [_capped(f'sess-{i}') for i in range(100)]

        watcher = await _watcher_spend(
            tmp_path, gate, storm, raises=AllAccountsCappedException,
        )

        assert watcher == pytest.approx(0.5 * _WATCHER_MAX_CAP_RETRIES)
