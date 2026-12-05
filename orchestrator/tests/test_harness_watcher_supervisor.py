"""Tests for the escalation-watcher-auto subprocess supervisor.

Task 1326 — AFK hardening: escalation-watcher-auto skill + orch subprocess supervisor.

Steps covered by this file:
  step-3:  TestWatcherConfig — OrchestratorConfig field presence + defaults
  step-5:  TestWatcherSupervisorLifecycle — start/stop/idempotent lifecycle
  step-7:  TestRunWatcherRotation — _run_watcher_rotation invoke contract
  step-9:  TestWatcherSupervisorLoopClassification — clean/unclean backoff
  step-11: TestWatcherCrashloopTrip — crashloop detection + pause_scheduler
  step-13: TestWatcherSupervisorWiring — __init__ attrs + bound-method checks
  step-15: TestWatcherSupervisorRunWiring — behavioral run()-lifecycle ordering
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import _init_harness_state_for_test
from _roles_helpers import tool_is_granted
from escalation import watcher
from escalation.actionable_l1 import actionable_l1s
from escalation.models import RESOLUTION_CLASSES
from escalation.queue import EscalationQueue
from escalation.triage_ack import TRIAGE_ACK_STALENESS
from shared.project_layout import escalation_queue_dir
from shared.repo_paths import DARK_FACTORY_ROOT_ENV

from orchestrator.agents.skill_prompt import load_skill_system_prompt
from orchestrator.agents.watcher_rearm_outcome_guidance import WATCHER_REARM_OUTCOME_GUIDANCE
from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.harness import (
    _WATCHER_ALLOWED_TOOLS,
    _WATCHER_DISALLOWED_TOOLS,
    _WATCHER_ESCALATION_HEADERS,
    _WATCHER_MAX_BACKOFF_SECS,
    _WATCHER_TIMEOUT_GRACE_SECS,
    Harness,
    WatcherRecoveryEvidence,
)
from orchestrator.pause_policy import PAUSE_POLICY, PauseClass
from orchestrator.scheduler import Scheduler

# ---------------------------------------------------------------------------
# step-3: Config field presence and defaults
# ---------------------------------------------------------------------------

class TestWatcherConfig:
    """OrchestratorConfig exposes all spec'd watcher_* fields with correct defaults."""

    def test_watcher_supervisor_enabled_default_true(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_supervisor_enabled is True

    def test_watcher_subprocess_restart_backoff_secs_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_subprocess_restart_backoff_secs == 30.0

    def test_watcher_rotation_escalations_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_rotation_escalations == 50

    def test_watcher_rotation_hours_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_rotation_hours == 4.0

    def test_watcher_max_crashloop_restarts_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_max_crashloop_restarts == 5

    def test_watcher_crashloop_window_secs_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_crashloop_window_secs == 600

    def test_watcher_empty_queue_poll_secs_default(self, tmp_path: Path) -> None:
        """Idle re-check cadence when the L1 queue has no actionable work."""
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_empty_queue_poll_secs == 60.0

    # Invocation knobs
    def test_watcher_model_default(self, tmp_path: Path) -> None:
        """Sonnet top-level rotation model (task 2629): hard/investigation-class
        items are delegated to an opus subagent instead (see SKILL.md)."""
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_model == 'sonnet'

    def test_watcher_rotation_budget_usd_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_rotation_budget_usd == 40.0

    def test_watcher_max_turns_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_max_turns == 400

    def test_watcher_effort_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_effort == 'high'

    def test_watcher_backend_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_backend == 'claude'

    # Misconfigured-clean-exit cost-runaway guard (task 1388)
    def test_watcher_misconfigured_min_rotation_secs_default(self, tmp_path: Path) -> None:
        """Clean rotations shorter than this are classified as degenerate (misconfigured)."""
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_misconfigured_min_rotation_secs == 120.0

    def test_watcher_max_misconfigured_clean_exits_default(self, tmp_path: Path) -> None:
        """After this many degenerate clean exits in the window, trip watcher_misconfigured."""
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.watcher_max_misconfigured_clean_exits == 5


# ---------------------------------------------------------------------------
# step-5: Supervisor lifecycle — start / stop / idempotent
# ---------------------------------------------------------------------------

def _make_lifecycle_harness(tmp_path: Path, *, enabled: bool = True) -> Harness:
    """Build a minimal Harness via __new__ with lifecycle attributes injected."""
    from collections import deque

    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)  # task 1449: initialise digest counters
    config = OrchestratorConfig(project_root=tmp_path)
    config = config.model_copy(update={'watcher_supervisor_enabled': enabled})
    h.config = config
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    return h


class TestWatcherSupervisorLifecycle:
    """_start/_stop_watcher_supervisor lifecycle.

    Uses MagicMock tasks rather than real asyncio coroutines to avoid the
    unawaited-coroutine warnings that pytest turns into errors
    ('error:coroutine .* was never awaited:RuntimeWarning' filterwarning).
    asyncio.create_task is patched at the module level so no real scheduler
    overhead is incurred either.
    """

    def test_start_noop_when_disabled(self, tmp_path: Path) -> None:
        """When disabled, _start_watcher_supervisor is a no-op."""
        h = _make_lifecycle_harness(tmp_path, enabled=False)
        with patch('orchestrator.harness.asyncio.create_task') as mock_ct:
            h._start_watcher_supervisor()
            mock_ct.assert_not_called()
        assert h._watcher_supervisor_task is None

    def test_start_creates_named_task(self, tmp_path: Path) -> None:
        """When enabled, creates an asyncio.Task named 'watcher-supervisor'."""
        h = _make_lifecycle_harness(tmp_path, enabled=True)
        mock_task = MagicMock(spec=asyncio.Task)
        mock_task.done.return_value = False
        mock_task.get_name.return_value = 'watcher-supervisor'

        # side_effect closes the coroutine immediately to prevent
        # "coroutine was never awaited" RuntimeWarning (which pytest 3.13 turns
        # into a test failure via PytestUnraisableExceptionWarning).
        def _create_task(coro, *, name=None):
            coro.close()
            return mock_task

        with patch('orchestrator.harness.asyncio.create_task', side_effect=_create_task) as mock_ct:
            h._start_watcher_supervisor()

        assert h._watcher_supervisor_task is mock_task
        # Verify create_task was called with name='watcher-supervisor'
        _, kwargs = mock_ct.call_args
        assert kwargs.get('name') == 'watcher-supervisor'

    def test_start_idempotent(self, tmp_path: Path) -> None:
        """A second call while the task is still alive does not create a second task."""
        h = _make_lifecycle_harness(tmp_path, enabled=True)
        mock_task = MagicMock(spec=asyncio.Task)
        mock_task.done.return_value = False  # task is alive

        def _create_task(coro, *, name=None):
            coro.close()
            return mock_task

        with patch('orchestrator.harness.asyncio.create_task', side_effect=_create_task) as mock_ct:
            h._start_watcher_supervisor()
            h._start_watcher_supervisor()  # second call: no-op

        # create_task called exactly once (idempotent)
        mock_ct.assert_called_once()
        assert h._watcher_supervisor_task is mock_task

    @pytest.mark.asyncio
    async def test_stop_cancels_and_resets(self, tmp_path: Path) -> None:
        """_stop_watcher_supervisor cancels the task and resets to None."""
        h = _make_lifecycle_harness(tmp_path, enabled=True)

        # Use a real asyncio Task so await-on-cancel works without
        # triggering unawaited-coroutine warnings (instance-level __await__
        # is ignored by Python's dunder lookup which always goes through type).
        async def _eternal() -> None:
            await asyncio.sleep(10_000)

        task = asyncio.create_task(_eternal())
        h._watcher_supervisor_task = task
        await h._stop_watcher_supervisor()

        assert task.cancelled()
        assert h._watcher_supervisor_task is None

    @pytest.mark.asyncio
    async def test_stop_noop_when_none(self, tmp_path: Path) -> None:
        """_stop_watcher_supervisor with no task is a no-op."""
        h = _make_lifecycle_harness(tmp_path)
        # Should not raise
        await h._stop_watcher_supervisor()


# ---------------------------------------------------------------------------
# step-7: _run_watcher_rotation invoke contract
# ---------------------------------------------------------------------------

def _make_rotation_harness(tmp_path: Path) -> Harness:
    """Minimal Harness for _run_watcher_rotation tests."""
    from collections import deque

    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)  # task 1449: initialise digest counters
    config = OrchestratorConfig(project_root=tmp_path)
    h.config = config
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    h.usage_gate = None
    h.cost_store = MagicMock()
    h._run_id = 'run-test-rotation-001'
    # Stub mcp: mcp_config_json returns a sentinel dict
    h.mcp = MagicMock()
    h.mcp.mcp_config_json.return_value = {'mcp': 'config-sentinel'}
    return h


class TestRunWatcherRotation:
    """_run_watcher_rotation invoke contract tests."""

    @pytest.mark.asyncio
    async def test_calls_load_skill_system_prompt(self, tmp_path: Path) -> None:
        """system_prompt comes from load_skill_system_prompt('escalation-watcher-auto')."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke_with_cap_retry(usage_gate, label, *, invoke_fn, **kwargs):
            captured['system_prompt'] = kwargs.get('system_prompt', '')
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke_with_cap_retry):
            from orchestrator.agents.skill_prompt import load_skill_system_prompt
            expected = load_skill_system_prompt('escalation-watcher-auto')
            await h._run_watcher_rotation()

        assert captured['system_prompt'] == expected

    @pytest.mark.asyncio
    async def test_role_and_cost_store(self, tmp_path: Path) -> None:
        """Invoked with role='escalation-watcher-auto' and the harness's cost_store."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, cost_store, role, run_id, project_id, **kwargs):
            captured['role'] = role
            captured['cost_store'] = cost_store
            captured['run_id'] = run_id
            captured['project_id'] = project_id
            captured['invoke_fn'] = invoke_fn
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        assert captured['role'] == 'escalation-watcher-auto'
        assert captured['cost_store'] is h.cost_store
        assert captured['run_id'] == 'run-test-rotation-001'
        assert captured['project_id'] == h.config.fused_memory.project_id

    @pytest.mark.asyncio
    async def test_invoke_fn_is_invoke_agent(self, tmp_path: Path) -> None:
        """invoke_fn must be the orchestrator's invoke_agent."""
        from shared.cli_invoke import AgentResult

        from orchestrator.agents.invoke import invoke_agent

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['invoke_fn'] = invoke_fn
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        assert captured['invoke_fn'] is invoke_agent

    @pytest.mark.asyncio
    async def test_timeout_seconds_includes_grace(self, tmp_path: Path) -> None:
        """timeout_seconds == rotation_hours * 3600 + _WATCHER_TIMEOUT_GRACE_SECS exactly.

        Pinned to exact equality so a refactor that drops the grace addition causes this test to fail.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['timeout_seconds'] = kwargs.get('timeout_seconds')
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        expected = h.config.watcher_rotation_hours * 3600 + _WATCHER_TIMEOUT_GRACE_SECS
        assert captured['timeout_seconds'] is not None
        assert captured['timeout_seconds'] == expected, (
            f'timeout_seconds must equal rotation_hours*3600 + _WATCHER_TIMEOUT_GRACE_SECS '
            f'({expected}); got {captured["timeout_seconds"]}'
        )

    @pytest.mark.asyncio
    async def test_budget_and_model(self, tmp_path: Path) -> None:
        """max_budget_usd and model come from config knobs."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured.update(kwargs)
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        assert captured['max_budget_usd'] == h.config.watcher_rotation_budget_usd
        assert captured['model'] == h.config.watcher_model

    @pytest.mark.asyncio
    async def test_user_prompt_contains_rotation_limits(self, tmp_path: Path) -> None:
        """User prompt embeds ROTATION_ESCALATIONS and ROTATION_HOURS values."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert str(h.config.watcher_rotation_escalations) in prompt, (
            'ROTATION_ESCALATIONS value not found in user prompt'
        )
        assert str(h.config.watcher_rotation_hours) in prompt, (
            'ROTATION_HOURS value not found in user prompt'
        )

    @pytest.mark.asyncio
    async def test_mcp_config_from_escalation_url(self, tmp_path: Path) -> None:
        """mcp_config comes from self.mcp.mcp_config_json with escalation_url and the
        watcher's capability headers (_WATCHER_ESCALATION_HEADERS)."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured.update(kwargs)
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        expected_url = f'http://{h.config.escalation.host}:{h.config.escalation.port}/mcp'
        h.mcp.mcp_config_json.assert_called_once_with(  # type: ignore[union-attr]
            escalation_url=expected_url,
            escalation_headers=_WATCHER_ESCALATION_HEADERS,
        )
        assert captured.get('mcp_config') == {'mcp': 'config-sentinel'}

    @pytest.mark.asyncio
    async def test_watcher_mcp_config_carries_capability_headers(self, tmp_path: Path) -> None:
        """_WATCHER_ESCALATION_HEADERS pins the exact Levels+Identity contract,
        independent of the constant's name: the supervised watcher may only
        resolve/park levels 0 and 1 (never L2), and the server stamps
        resolved_by via the identity header rather than trusting a tool arg."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        _, kwargs = h.mcp.mcp_config_json.call_args  # type: ignore[union-attr]
        assert kwargs.get('escalation_headers') == {
            'X-Escalation-Levels': '0,1',
            'X-Escalation-Identity': 'orchestrator-escalation-watcher-auto',
        }

    @pytest.mark.asyncio
    async def test_watcher_rotation_isolates_capped_connection_with_strict_mcp_config(
        self, tmp_path: Path
    ) -> None:
        """The supervised rotation isolates its capped escalation connection with
        strict_mcp_config=True, so its identical-name/URL `escalation` block
        (carrying _WATCHER_ESCALATION_HEADERS) cannot bleed into a concurrent
        header-less interactive session via the non-strict ambient .mcp.json
        merge (task 2796, THREAD 2). The capped headers still ride on the
        mcp_config — asserted via the mcp_config_json call carrying
        _WATCHER_ESCALATION_HEADERS — while strict_mcp_config scopes the
        invocation to ONLY that config's servers."""
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured.update(kwargs)
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        # The capped connection is strict-isolated ...
        assert captured.get('strict_mcp_config') is True
        # ... alongside the capped mcp_config that carries the watcher headers.
        assert captured.get('mcp_config') == {'mcp': 'config-sentinel'}
        _, mcp_kwargs = h.mcp.mcp_config_json.call_args  # type: ignore[union-attr]
        assert mcp_kwargs.get('escalation_headers') == _WATCHER_ESCALATION_HEADERS

    @pytest.mark.asyncio
    async def test_tool_restrictions_passed(self, tmp_path: Path) -> None:
        """invoke_with_cap_retry receives non-empty allowed_tools and disallowed_tools.

        Defence-in-depth: the autonomous agent runs unattended for up to 4h, so
        its tool surface must be explicitly bounded (per UnblockAutoConfig precedent).
        Edit and Write must appear in disallowed_tools; mcp__escalation__resolve_issue
        must appear in allowed_tools (autonomous dispatch path).
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['allowed_tools'] = kwargs.get('allowed_tools')
            captured['disallowed_tools'] = kwargs.get('disallowed_tools')
            return AgentResult(success=True, output='')

        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        allowed = captured.get('allowed_tools')
        disallowed = captured.get('disallowed_tools')

        assert allowed is not None and len(allowed) > 0, (
            'allowed_tools must be a non-empty list'
        )
        assert disallowed is not None and len(disallowed) > 0, (
            'disallowed_tools must be a non-empty list'
        )
        # Autonomous dispatch requires escalation resolution
        assert any('resolve_issue' in t for t in allowed), (
            'mcp__escalation__resolve_issue must be in allowed_tools for autonomous dispatch'
        )
        # Code-edit tools must be blocked
        assert 'Edit' in disallowed, 'Edit must be in disallowed_tools (no code edits)'
        assert 'Write' in disallowed, 'Write must be in disallowed_tools (no code edits)'

    @pytest.mark.asyncio
    async def test_env_overrides_injects_bash_max_timeout_ms(self, tmp_path: Path) -> None:
        """invoke_with_cap_retry receives BASH_MAX_TIMEOUT_MS='<ms>' in a CLOSED dict.

        Both original intents are preserved:
          - pins the injected value against the known literal for the default config
          - asserts BASH_DEFAULT_TIMEOUT_MS is NOT injected (belt-only per D1)
        Default: rotation_hours=4.0, grace=300.0 → 14700 s → '14700000' ms.

        Task 3605 changed the form from exact-dict equality to a pinned key SET:
        the rotation now also injects DARK_FACTORY_ROOT.  The resolver is patched
        to a known path so the key set stays closed and deterministic — a loose
        `'BASH_MAX_TIMEOUT_MS' in env_overrides` check would silently discard the
        second intent and let any future key slip in untested.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        df_root = tmp_path / 'df-checkout'
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['env_overrides'] = kwargs.get('env_overrides')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=df_root),
        ):
            await h._run_watcher_rotation()

        env_overrides = captured['env_overrides']
        # Assert against the known literal for the default config to catch formula drift.
        # Derivation: rotation_hours=4.0, grace=300.0 → 14700 s → 14700000 ms.
        assert env_overrides['BASH_MAX_TIMEOUT_MS'] == '14700000', (
            f'BASH_MAX_TIMEOUT_MS must be "14700000"; got {env_overrides!r}'
        )
        assert 'BASH_DEFAULT_TIMEOUT_MS' not in env_overrides, (
            f'BASH_DEFAULT_TIMEOUT_MS must NOT be injected (belt-only per D1); '
            f'got {env_overrides!r}'
        )
        assert set(env_overrides) == {'BASH_MAX_TIMEOUT_MS', 'DARK_FACTORY_ROOT'}, (
            f'env_overrides must stay CLOSED to exactly these keys; got {env_overrides!r}'
        )

    @pytest.mark.asyncio
    async def test_env_overrides_injects_dark_factory_root(self, tmp_path: Path) -> None:
        """DARK_FACTORY_ROOT is injected into the spawned rotation's environment.

        Task 3605 (census 2026-08-02 §1.3).  The rotation's own re-arm instruction
        (skills/escalation-watcher-auto/SKILL.md) interpolates $DARK_FACTORY_ROOT;
        with the var unset in the spawned process that expanded to `/scripts/...`
        and sighted sessions guessed a path instead.  The value must be a str,
        since cli_invoke does `env.update(env_overrides)` into a dict[str, str].
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        df_root = tmp_path / 'df-checkout'
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['env_overrides'] = kwargs.get('env_overrides')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=df_root),
        ):
            await h._run_watcher_rotation()

        env_overrides = captured['env_overrides']
        assert env_overrides['DARK_FACTORY_ROOT'] == str(df_root), (
            f'DARK_FACTORY_ROOT must be the resolved root as a str; got '
            f'{env_overrides.get("DARK_FACTORY_ROOT")!r}'
        )
        assert env_overrides['BASH_MAX_TIMEOUT_MS'] == '14700000', (
            'the pre-existing BASH_MAX_TIMEOUT_MS injection must survive'
        )

    @pytest.mark.asyncio
    async def test_env_overrides_omits_dark_factory_root_when_unresolvable(
        self, tmp_path: Path
    ) -> None:
        """An unresolvable root OMITS the key — never present-and-empty (task 3605).

        DARK_FACTORY_ROOT='' is strictly worse than unset: it re-creates the
        sighted `cd  && scripts/...` / `/scripts/...` expansion AND defeats the
        receiving watcher-rearm.sh `[ -z ... ]` guard's own exit-2 diagnostic.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['env_overrides'] = kwargs.get('env_overrides')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=None),
        ):
            await h._run_watcher_rotation()

        env_overrides = captured['env_overrides']
        assert 'DARK_FACTORY_ROOT' not in env_overrides, (
            f'the key must be ABSENT, never present-and-empty; got {env_overrides!r}'
        )
        assert env_overrides['BASH_MAX_TIMEOUT_MS'] == '14700000', (
            'an unresolvable DF root must not disturb the BASH_MAX_TIMEOUT_MS injection'
        )

    @pytest.mark.asyncio
    async def test_banner_names_dark_factory_root_and_canonical_rearm_invocation(
        self, tmp_path: Path
    ) -> None:
        """The injected banner carries the tooling root AND the canonical re-arm form.

        Task 3605.  Setting the env var is only half the fix: the sighted sessions
        also had no way to SEE where the rearm script lived, so they guessed
        (reify/scripts/) or swept the filesystem (find dark-factory*).  The banner
        must state the absolute path outright.

        The canonical invocation is asserted as a literal substring copied from
        skills/escalation-watcher-auto/SKILL.md and skills/escalation-watcher/SKILL.md,
        so the injected instruction and the skill text cannot drift into two
        different "canonical" forms.

        _make_rotation_harness sets project_root=tmp_path, so the default fixture
        state IS the cross-project case (project_root != resolved DF root).
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        df_root = tmp_path / 'df-tooling-checkout'
        assert df_root != h.config.project_root, 'fixture must exercise cross-project'
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=df_root),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert 'DARK_FACTORY_ROOT' in prompt, 'banner must name the variable'
        assert str(df_root) in prompt, (
            'banner must state the resolved absolute path, so no filesystem sweep '
            f'is ever needed; {df_root} not found in prompt'
        )
        assert 'cd $DARK_FACTORY_ROOT && scripts/watcher-rearm.sh' in prompt, (
            'banner must restate the canonical invocation verbatim as it appears in '
            'skills/escalation-watcher-auto/SKILL.md'
        )
        # No-regression: the pre-existing banner lines survive.
        assert f'Project root: {h.config.project_root}' in prompt
        assert 'Escalation queue:' in prompt

    @pytest.mark.asyncio
    async def test_rearm_queue_dir_matches_the_queue_the_harness_watches(
        self, tmp_path: Path
    ) -> None:
        """The banner's --queue-dir is the SAME path the orchestrator itself uses.

        Task 3605 (review amendment).  The banner hands the agent an executable
        `--queue-dir` it is told to run verbatim, so a divergence arms an inotify
        watcher on a directory that never receives escalations.  Both the banner
        line and the argument must be shared.project_layout.escalation_queue_dir.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        df_root = tmp_path / 'df-tooling-checkout'
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=df_root),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        expected = str(escalation_queue_dir(h.config.project_root))
        assert f'--queue-dir {expected}' in prompt, (
            'the re-arm command must name the queue the harness itself watches; '
            f'expected --queue-dir {expected} in:\n{prompt}'
        )
        assert f'Escalation queue: {expected}' in prompt, (
            'the banner line and the re-arm argument must be the same string'
        )

    @pytest.mark.asyncio
    async def test_banner_flags_cross_project_tooling_root(self, tmp_path: Path) -> None:
        """Cross-project: the banner says outright that the tooling root is another repo.

        Task 3605.  This is the datum whose absence made sighted sessions guess
        reify/scripts/ or run a filesystem-wide `find dark-factory*`: they could
        not tell that the rearm script simply is not in the project they were
        working on.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        df_root = tmp_path / 'df-tooling-checkout'
        assert df_root != h.config.project_root
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=df_root),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert str(df_root) in prompt, 'the tooling root must be named'
        assert str(h.config.project_root) in prompt, 'the target project root must be named'
        # Case-insensitive: the banner capitalises for emphasis (DIFFERENT), and the
        # matching absence assertion in the same-project test must not be able to
        # pass vacuously just because the impl shouted the word.
        assert 'different repo' in prompt.lower(), (
            'the banner must say IN WORDS that the tooling root is a different '
            f'repository from the target project root; got:\n{prompt}'
        )

    @pytest.mark.asyncio
    async def test_banner_still_names_root_for_same_project_target(
        self, tmp_path: Path
    ) -> None:
        """Same-project target: the root and canonical form are STILL emitted (task 3605).

        The auto-watcher skill interpolates $DARK_FACTORY_ROOT unconditionally, so
        gating the block on cross-project would leave a same-project rotation
        running `cd  && scripts/watcher-rearm.sh`.  Only the cross-project NOTE is
        conditional, and it must be absent here rather than making a false claim.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch(
                'orchestrator.harness.resolve_dark_factory_root',
                return_value=h.config.project_root,
            ),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert 'DARK_FACTORY_ROOT' in prompt
        assert str(h.config.project_root) in prompt
        assert 'cd $DARK_FACTORY_ROOT && scripts/watcher-rearm.sh' in prompt, (
            'the canonical form is an UNCONDITIONAL guarantee, not a cross-project extra'
        )
        assert 'different repo' not in prompt.lower(), (
            'the cross-project note must be absent when the tooling root IS the '
            'target project root — the banner must not make a false claim'
        )

    @pytest.mark.asyncio
    async def test_banner_degrades_loudly_when_root_unresolvable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unresolvable: say so, and render NO empty interpolation (task 3605).

        A bare `cd  && scripts/watcher-rearm.sh` (or a `root: ` line with nothing
        after it) is the sighted failure rendered into the prompt itself.  The
        degraded banner must be loud instead.

        The env var is cleared so this test pins the GENUINELY-UNSET variant; the
        inherited-but-known-bad variant is a separate test below, and the two make
        contradictory claims that must not be able to swap under an ambient export.
        """
        from shared.cli_invoke import AgentResult

        monkeypatch.delenv(DARK_FACTORY_ROOT_ENV, raising=False)
        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=None),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert 'could not be auto-resolved' in prompt, (
            f'the banner must state the degradation outright; got:\n{prompt}'
        )
        assert 'DARK_FACTORY_ROOT is NOT set' in prompt, (
            f'with the var genuinely unset the banner must say so; got:\n{prompt}'
        )
        assert 'ask the operator' in prompt, (
            'the degraded banner must give the agent its ONE sanctioned next move: '
            'ask, rather than guess a path or sweep the filesystem (census #1/#4); '
            f'got:\n{prompt}'
        )
        assert 'cd  &&' not in prompt, 'never render an empty $DARK_FACTORY_ROOT expansion'
        assert ': None' not in prompt, 'never render the Python None literal as a path'

    @pytest.mark.asyncio
    async def test_banner_does_not_claim_unset_when_a_bad_value_is_inherited(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rejected ambient export is reported as INHERITED-and-bad, not as unset.

        Task 3605 (review amendment).  Omitting the key from env_overrides does not
        unset it in the child: shared/cli_invoke.py seeds the subprocess env from
        os.environ and then applies the overrides, so a stale export on the
        orchestrator process (a systemd unit, say) reaches the rotation regardless.
        Claiming "DARK_FACTORY_ROOT is NOT set" there is simply false, and an agent
        that believes it will `cd` into a directory that exists but carries no
        watcher-rearm.sh — passing that script's own `[ -d ]` guard and getting a
        bare "No such file or directory" instead of the designed exit-2 diagnostic.
        """
        from shared.cli_invoke import AgentResult

        stale = tmp_path / 'stale-not-a-df-checkout'
        stale.mkdir()
        monkeypatch.setenv(DARK_FACTORY_ROOT_ENV, str(stale))
        h = _make_rotation_harness(tmp_path)
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        # Only the RESOLVER is patched (ascent also fails); the rejected-override
        # helper runs for real against the env var set above.
        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=None),
        ):
            await h._run_watcher_rotation()

        prompt = captured['prompt']
        assert 'DARK_FACTORY_ROOT is NOT set' not in prompt, (
            'the banner must not assert the var is unset when the child inherits it; '
            f'got:\n{prompt}'
        )
        assert str(stale) in prompt, (
            f'the inherited value must be named so the agent can recognise it; '
            f'got:\n{prompt}'
        )
        assert 'INHERITED' in prompt, 'the banner must say the value reaches the child'
        assert 'known-bad' in prompt, 'the banner must say the inherited value is wrong'
        assert 'ask the operator' in prompt

    @pytest.mark.asyncio
    @pytest.mark.parametrize('root_resolves', [True, False], ids=['resolved', 'unresolved'])
    async def test_user_prompt_carries_rearm_outcome_guidance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_resolves: bool
    ) -> None:
        """The outcome-branching block reaches prompt= whether or not the tooling root resolved.

        Task 3606: the re-arm command the banner hands over is useless without
        what to do with its result, in both banner branches.
        """
        from shared.cli_invoke import AgentResult

        if not root_resolves:
            monkeypatch.delenv(DARK_FACTORY_ROOT_ENV, raising=False)
        h = _make_rotation_harness(tmp_path)
        resolved_root = tmp_path / 'df-tooling-checkout' if root_resolves else None
        captured: dict = {}

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            captured['prompt'] = kwargs.get('prompt', '')
            return AgentResult(success=True, output='')

        with (
            patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke),
            patch('orchestrator.harness.resolve_dark_factory_root', return_value=resolved_root),
        ):
            await h._run_watcher_rotation()

        assert WATCHER_REARM_OUTCOME_GUIDANCE in captured['prompt'], (
            'the rotation prompt must carry WATCHER_REARM_OUTCOME_GUIDANCE verbatim; '
            f'got:\n{captured["prompt"]}'
        )

    @pytest.mark.asyncio
    async def test_rotation_start_logs_bash_max_timeout_ms(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An INFO record is emitted on orchestrator.harness during rotation start.

        Proves the operator-visible dispatch log fires; the exact wording is not
        pinned so benign log-message rewording does not break this test.
        """
        from shared.cli_invoke import AgentResult

        h = _make_rotation_harness(tmp_path)

        async def fake_invoke(usage_gate, label, *, invoke_fn, **kwargs):
            return AgentResult(success=True, output='')

        caplog.set_level(logging.INFO, logger='orchestrator.harness')
        with patch('orchestrator.harness.invoke_with_cap_retry', fake_invoke):
            await h._run_watcher_rotation()

        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert info_records, (
            f'Expected at least one INFO record on logger orchestrator.harness during rotation; '
            f'got records: {[r.getMessage() for r in caplog.records]}'
        )


# ---------------------------------------------------------------------------
# step-9: Supervisor loop classification — clean/unclean backoff
# ---------------------------------------------------------------------------

def _make_loop_harness(tmp_path: Path) -> Harness:
    """Minimal Harness for _watcher_supervisor_loop tests."""
    from collections import deque

    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)  # task 1449: initialise digest counters
    config = OrchestratorConfig(project_root=tmp_path)
    h.config = config
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    h._watcher_degenerate_clean_exits = deque()  # cost-runaway guard (task 1388)
    h.usage_gate = None
    h.cost_store = MagicMock()
    h._run_id = 'run-loop-test-001'
    h.mcp = MagicMock()
    h.mcp.mcp_config_json.return_value = {'mcp': 'stub'}
    return h


def _build_monotonic_timestamps(
    durations: list[float],
    *,
    expect_cancelled: bool = True,
) -> list[float]:
    """Build paired (start, end) monotonic timestamps for a sequence of rotations.

    Each entry *d* in *durations* contributes ``[t0, t0 + d]`` to the list,
    representing the two clock reads made inside the supervisor
    for each rotation (one before, one after).

    When *expect_cancelled* is ``True`` (the default), one trailing ``t0``
    is appended to cover the start-of-rotation clock read
    that happens before the cancelling (n+1)th ``fake_rotation`` raises
    ``CancelledError``.

    This helper centralises the pairing logic shared by
    ``_run_supervisor_with_rotation_durations`` and any inline test that
    needs deterministic monotonic control (e.g. tests with mixed
    clean/unclean sequences).  Eliminates the risk of off-by-one errors
    when the sequence is hand-built in multiple places.
    """

    t0 = time.monotonic()
    timestamps: list[float] = []
    for dur in durations:
        timestamps.extend([t0, t0 + dur])
    if expect_cancelled:
        timestamps.append(t0)
    return timestamps


async def _run_supervisor_with_rotation_durations(
    h: Harness,
    rotation_durations_secs: list[float],
    *,
    expect_cancelled: bool = True,
) -> list[float]:
    """Drive _watcher_supervisor_loop with controlled per-rotation durations.

    Each entry in *rotation_durations_secs* becomes one paired (start, end)
    timestamp served through the loop's injected ``clock``.

    When *expect_cancelled* is ``True`` (the default), a final start timestamp
    is appended and ``fake_rotation`` raises ``CancelledError`` on the (n+1)th
    call so the loop terminates cleanly via ``pytest.raises``.

    When *expect_cancelled* is ``False`` the loop is expected to return normally
    (e.g. because a guard trip fires on the last provided rotation), so no
    trailing cancellation is injected and ``pytest.raises`` is omitted.  The
    caller is responsible for configuring any trip-triggering state (e.g. setting
    ``h.pause_scheduler``) before calling this helper.

    Returns the list of floor/backoff sleep durations recorded via the patched
    ``asyncio.sleep``.  The caller is responsible for configuring *h* (config
    overrides, etc.) before calling this helper.
    """
    from shared.cli_invoke import AgentResult

    sleep_durations: list[float] = []
    rotation_calls = 0
    n = len(rotation_durations_secs)

    timestamps = _build_monotonic_timestamps(rotation_durations_secs, expect_cancelled=expect_cancelled)
    monotonic_sequence = iter(timestamps)

    def fake_monotonic() -> float:
        return next(monotonic_sequence)

    async def fake_rotation() -> AgentResult:
        nonlocal rotation_calls
        rotation_calls += 1
        if expect_cancelled and rotation_calls > n:
            raise asyncio.CancelledError()
        return AgentResult(success=True, output='', timed_out=False)

    async def recording_sleep(duration: float) -> None:
        sleep_durations.append(duration)

    h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

    if expect_cancelled:
        with (
            patch('orchestrator.harness.asyncio.sleep', recording_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)
    else:
        with (
            patch('orchestrator.harness.asyncio.sleep', recording_sleep),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)

    return sleep_durations


# ---------------------------------------------------------------------------
# task 5720: the supervisor reads only its injected clock
# ---------------------------------------------------------------------------

class TestWatcherSupervisorInjectedClock:

    @pytest.mark.asyncio
    async def test_loop_reads_injected_clock_while_another_thread_reads_time_monotonic(
        self, tmp_path: Path,
    ) -> None:
        """The loop reads only the clock it is given, so a background thread
        reading the process clock throughout cannot perturb it.

        The reader thread is kept on purpose as a guard on this file's helpers:
        it fails only if a scripted clock goes back to being installed by
        patching the process-wide ``time.monotonic``, where a foreign read
        would drain the script or raise.
        """
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,
            'watcher_crashloop_window_secs': 600,
            'watcher_max_crashloop_restarts': 99,
        })

        stop = threading.Event()
        window_open = threading.Event()
        read_in_window = threading.Event()
        reader_errors: list[BaseException] = []

        def read_clock_until_stopped() -> None:
            while not stop.is_set():
                if not window_open.wait(timeout=0.05):
                    continue
                try:
                    time.monotonic()
                except BaseException as exc:
                    reader_errors.append(exc)
                    return
                read_in_window.set()

        async def digest_hook_forcing_a_foreign_read() -> None:
            read_in_window.clear()
            window_open.set()
            if not read_in_window.wait(timeout=5.0):
                pytest.fail(
                    'monotonic-reader thread never read the clock inside the '
                    'loop iteration; the test cannot prove anything'
                )
            window_open.clear()

        h._maybe_write_digest = digest_hook_forcing_a_foreign_read  # type: ignore[method-assign]

        reader = threading.Thread(
            target=read_clock_until_stopped, name='monotonic-reader', daemon=True,
        )
        reader.start()
        try:
            sleep_durations = await _run_supervisor_with_rotation_durations(
                h, [1.0, 1.0, 121.0, 1.0],
            )
        finally:
            stop.set()
            reader.join(timeout=5.0)

        assert not reader.is_alive(), 'monotonic-reader thread did not stop within 5s'
        assert reader_errors == [], (
            f'monotonic-reader thread raised while reading the clock: {reader_errors!r}'
        )
        assert sleep_durations == pytest.approx([1.0, 2.0, 1.0, 1.0]), (
            f'Expected the healthy third rotation to reset the degenerate floor '
            f'([1.0, 2.0, 1.0, 1.0]); the real clock would give [1.0, 2.0, 4.0, 8.0]. '
            f'Got {sleep_durations}'
        )


class TestWatcherSupervisorLoopClassification:
    """_watcher_supervisor_loop clean-vs-unclean classification and backoff.

    Strategy: patch _run_watcher_rotation to return controlled results and
    asyncio.sleep in the harness module to record calls + raise StopAsyncIteration
    after a fixed number of iterations to break the loop under test.
    """

    @pytest.mark.asyncio
    async def test_clean_exit_floor_sleep_no_unclean(self, tmp_path: Path) -> None:
        """Clean exit (success=True, timed_out=False) → floor sleep of restart_backoff_secs,
        no exponential backoff, and the unclean-exit deque stays empty.

        The floor sleep on the clean path prevents back-to-back opus invocations when
        the agent self-exits near-instantly (misconfiguration guard).
        """
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        rotation_calls = 0
        sleep_durations: list[float] = []

        # rotation always succeeds cleanly; after 2 calls break the loop
        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 2:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        # At least one rotation ran
        assert rotation_calls >= 1
        # A floor sleep should occur after the clean rotation (cost-runaway guard).
        assert len(sleep_durations) == 1, (
            f'Expected exactly 1 floor sleep after clean exit; got {sleep_durations}'
        )
        assert sleep_durations[0] == pytest.approx(
            h.config.watcher_subprocess_restart_backoff_secs
        ), (
            f'Floor sleep should equal restart_backoff_secs '
            f'({h.config.watcher_subprocess_restart_backoff_secs}); got {sleep_durations[0]}'
        )
        # Unclean-exit deque must stay empty (clean path, not reclassified)
        assert len(h._watcher_unclean_exits) == 0

    @pytest.mark.asyncio
    async def test_unclean_exit_triggers_backoff(self, tmp_path: Path) -> None:
        """Unclean exit (success=False) → backoff sleep of base secs, deque grows."""
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        rotation_calls = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 2:
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='', timed_out=False)

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        base = h.config.watcher_subprocess_restart_backoff_secs
        assert len(sleep_durations) >= 1, 'Expected backoff sleep after unclean exit'
        assert sleep_durations[0] == pytest.approx(base), (
            f'First backoff should equal base {base}s; got {sleep_durations[0]}'
        )
        assert len(h._watcher_unclean_exits) >= 1

    @pytest.mark.asyncio
    async def test_timed_out_counts_as_unclean(self, tmp_path: Path) -> None:
        """timed_out=True (even if success=True) counts as an unclean exit."""
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        rotation_calls = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 2:
                raise asyncio.CancelledError()
            # timed_out=True → unclean regardless of success flag
            return AgentResult(success=True, output='', timed_out=True)

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        assert len(sleep_durations) >= 1, 'timed_out exit must trigger backoff'
        assert len(h._watcher_unclean_exits) >= 1

    @pytest.mark.asyncio
    async def test_consecutive_unclean_doubles_backoff(self, tmp_path: Path) -> None:
        """Second consecutive unclean exit doubles the backoff (exponential)."""
        from shared.cli_invoke import AgentResult

        # Use a short enough window to not evict entries
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': 99,  # disable crashloop trip
            'watcher_crashloop_window_secs': 9999,
        })
        rotation_calls = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 3:
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='')

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        assert len(sleep_durations) >= 2, (
            f'Expected 2 backoff sleeps for 2 unclean exits; got {sleep_durations}'
        )
        base = h.config.watcher_subprocess_restart_backoff_secs
        assert sleep_durations[0] == pytest.approx(base)
        # Second sleep should be larger (exponential — at least 1.5x base)
        assert sleep_durations[1] >= base * 1.5, (
            f'Second backoff {sleep_durations[1]} should be > 1.5*base {base*1.5}'
        )

    @pytest.mark.asyncio
    async def test_clean_exit_resets_backoff(self, tmp_path: Path) -> None:
        """A clean exit after unclean exits resets the backoff to base.

        Sequence [unclean, unclean, clean, unclean] produces 4 sleeps:
          sleep[0] = base          (consecutive=1)
          sleep[1] = 2*base        (consecutive=2, escalated)
          sleep[2] = base          (clean floor)
          sleep[3] = base          (consecutive reset → 1 again)

        The reset is OBSERVABLE because sleep[1] is escalated (2*base) and
        sleep[3] drops back to base.  Asserting sleep[3] < sleep[1] proves the
        consecutive counter was zeroed — a broken reset would yield sleep[3]=4*base.
        """
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': 99,
            'watcher_crashloop_window_secs': 9999,
            'watcher_max_misconfigured_clean_exits': 99,  # disable misconfig trip
        })
        # Sequence: unclean, unclean, clean, unclean, then cancel
        results = [
            AgentResult(success=False, output=''),   # unclean → backoff(base, consecutive=1)
            AgentResult(success=False, output=''),   # unclean → backoff(2*base, consecutive=2)
            AgentResult(success=True, output=''),    # clean   → reset consecutive + floor(base)
            AgentResult(success=False, output=''),   # unclean → base backoff (consecutive reset to 1)
        ]
        idx = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal idx
            if idx >= len(results):
                raise asyncio.CancelledError()
            r = results[idx]
            idx += 1
            return r

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        base = h.config.watcher_subprocess_restart_backoff_secs
        # 4 sleeps: unclean | escalated-unclean | clean-floor | reset-unclean
        assert len(sleep_durations) == 4, (
            f'Expected 4 sleeps (u/u/clean-floor/u); got {sleep_durations}'
        )
        assert sleep_durations[1] == pytest.approx(2 * base), (
            f'Pre-clean backoff should be 2*base ({2*base}s); got {sleep_durations[1]}'
        )
        assert sleep_durations[3] == pytest.approx(base), (
            f'Post-reset backoff should be base ({base}s); got {sleep_durations[3]}'
        )
        # This is the key observable assertion: reset worked iff post-clean < pre-clean.
        assert sleep_durations[3] < sleep_durations[1], (
            f'Post-reset backoff {sleep_durations[3]} must be < pre-clean escalated '
            f'backoff {sleep_durations[1]} (proves consecutive counter was zeroed)'
        )

    @pytest.mark.asyncio
    async def test_rotation_exception_classified_unclean(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """When _run_watcher_rotation raises an exception (not CancelledError),
        the supervisor treats it as an unclean exit: the unclean deque grows and
        backoff sleep is applied.

        Coverage backfill (S4a): verifies the existing
        `except Exception: result = None` sentinel path at harness.py:2753-2758.
        Also asserts logger.exception fires so a silent swallow (bare except: pass)
        would be caught.
        """
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': 99,    # disable crashloop trip
            'watcher_max_misconfigured_clean_exits': 99,  # disable misconfig trip
            'watcher_crashloop_window_secs': 9999,
            'watcher_subprocess_restart_backoff_secs': 1.0,
        })

        rotation_calls = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls == 1:
                raise RuntimeError('boom')   # exception path under test
            raise asyncio.CancelledError()   # exit on second call

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        caplog.set_level(logging.ERROR, logger='orchestrator.harness')
        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        # Raised exception must be classified as unclean: deque grows
        assert len(h._watcher_unclean_exits) == 1, (
            f'RuntimeError from rotation should be classified unclean; '
            f'_watcher_unclean_exits has {len(h._watcher_unclean_exits)} entries'
        )
        # Backoff sleep must be applied (not skipped on the exception path)
        assert len(sleep_durations) >= 1, (
            'Backoff sleep must occur after exception-classified unclean exit'
        )
        # logger.exception must have fired — a silent swallow would not emit this record
        assert any(
            'rotation raised unexpected exception' in r.getMessage()
            for r in caplog.records
        ), (
            'Expected logger.exception with "rotation raised unexpected exception" '
            f'in orchestrator.harness; records: {[r.getMessage() for r in caplog.records]}'
        )


# ---------------------------------------------------------------------------
# step-11: Crashloop trip — pause_scheduler + window eviction
# ---------------------------------------------------------------------------

class TestWatcherCrashloopTrip:
    """Crashloop detection: N unclean exits in a window trips pause_scheduler."""

    @pytest.mark.asyncio
    async def test_crashloop_trips_pause_scheduler(self, tmp_path: Path) -> None:
        """After max_crashloop_restarts unclean exits within the window, pause_scheduler
        is called exactly once with reason='watcher_crashloop' and the loop exits."""
        from shared.cli_invoke import AgentResult

        max_restarts = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': max_restarts,
            'watcher_crashloop_window_secs': 600,
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        rotation_calls = 0
        pause_calls: list[tuple[str, PauseClass]] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            return AgentResult(success=False, output='')

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        async def fake_sleep(duration: float) -> None:
            pass  # instant, no blocking

        h._run_watcher_rotation = fake_rotation          # type: ignore[method-assign]
        h.pause_scheduler = fake_pause_scheduler         # type: ignore[method-assign]

        # a stable clock (all exits within the window)
        stable_time = time.monotonic()
        with patch('orchestrator.harness.asyncio.sleep', fake_sleep):
            # Loop should exit after max_restarts unclean exits
            await h._watcher_supervisor_loop(clock=lambda: stable_time)

        # pause_scheduler called exactly once with the crashloop reason
        assert pause_calls == [('watcher_crashloop', PauseClass.WATCHER_GUARD)], (
            f'Expected pause_scheduler("watcher_crashloop") once; got {pause_calls}'
        )
        # Loop exited (returned) — no further rotations after the trip
        assert rotation_calls == max_restarts, (
            f'Expected exactly {max_restarts} rotations before trip; got {rotation_calls}'
        )

    @pytest.mark.asyncio
    async def test_crashloop_does_not_trip_below_threshold(self, tmp_path: Path) -> None:
        """Fewer than max_crashloop_restarts unclean exits do NOT trip pause_scheduler."""
        from shared.cli_invoke import AgentResult

        max_restarts = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': max_restarts,
            'watcher_crashloop_window_secs': 600,
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        rotation_calls = 0
        pause_calls: list[tuple[str, PauseClass]] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= max_restarts:  # cancel before trip
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='')

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        h._run_watcher_rotation = fake_rotation          # type: ignore[method-assign]
        h.pause_scheduler = fake_pause_scheduler         # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', AsyncMock()), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        assert pause_calls == [], (
            f'pause_scheduler should NOT be called below threshold; got {pause_calls}'
        )

    @pytest.mark.asyncio
    async def test_old_exits_outside_window_are_evicted(self, tmp_path: Path) -> None:
        """Unclean exits older than watcher_crashloop_window_secs are evicted
        so they do not contribute to the crashloop count."""

        from shared.cli_invoke import AgentResult

        max_restarts = 3
        window = 600
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': max_restarts,
            'watcher_crashloop_window_secs': window,
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        pause_calls: list[tuple[str, PauseClass]] = []
        rotation_calls = 0

        # Monotonic clock advances to put first exits outside the window.
        # Sequence: 2 old exits (at t=0), then clock jumps past window, then
        # (max_restarts - 1) exits (insufficient alone to trip), then cancel.
        # Each loop iteration makes 2 monotonic calls (start + end); sequences
        # are [start1, end1, start2, end2, ...] pairs.
        old_time = time.monotonic()
        new_time = old_time + window + 1  # beyond the window
        time_sequence = iter(
            [old_time] * 4              # 2 old iterations × (start, end) each
            + [new_time] * (max_restarts * 2)   # subsequent iterations × 2 calls
        )

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > max_restarts + 1:
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='')

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        h._run_watcher_rotation = fake_rotation          # type: ignore[method-assign]
        h.pause_scheduler = fake_pause_scheduler         # type: ignore[method-assign]

        def fake_monotonic() -> float:
            try:
                return next(time_sequence)
            except StopIteration:
                return new_time

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            # Loop should cancel (not trip) because old exits are evicted
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert pause_calls == [], (
            'Old exits outside window should be evicted; pause_scheduler must NOT trip'
        )

    @pytest.mark.asyncio
    async def test_pause_scheduler_failure_still_stops_supervisor(
        self, tmp_path: Path
    ) -> None:
        """When pause_scheduler raises on a crashloop trip, the supervisor must
        still stop (not silently continue).

        Regression test (S2/S4b): the broad try/except around the unclean path
        previously swallowed pause_scheduler failures, causing the loop to restart
        the agent indefinitely instead of stopping.
        """

        from shared.cli_invoke import AgentResult

        max_restarts = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': max_restarts,
            'watcher_crashloop_window_secs': 600,
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        rotation_calls = 0
        pause_calls: list[tuple[str, PauseClass]] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            # Guard: cancel after max_restarts * 2 iterations to prevent an infinite
            # loop when the S2 defect is present (makes RED state fail fast).
            if rotation_calls > max_restarts * 2:
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='')

        async def raising_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))
            raise RuntimeError('pause failed')

        h._run_watcher_rotation = fake_rotation              # type: ignore[method-assign]
        h.pause_scheduler = raising_pause_scheduler          # type: ignore[method-assign]

        stable_time = time.monotonic()
        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
        ):
            # Supervisor must return even though pause_scheduler raises.
            # In RED state: CancelledError fires at max_restarts*2+1 rotations, and
            # rotation_calls != max_restarts assertion reveals the defect.
            await h._watcher_supervisor_loop(clock=lambda: stable_time)

        # pause_scheduler was called exactly once with the crashloop reason
        assert pause_calls == [('watcher_crashloop', PauseClass.WATCHER_GUARD)], (
            f'Expected pause_scheduler("watcher_crashloop") once; got {pause_calls}'
        )
        # No 4th rotation after the failing trip (supervisor stopped)
        assert rotation_calls == max_restarts, (
            f'Expected exactly {max_restarts} rotations; got {rotation_calls} '
            f'(supervisor did not stop after failing pause)'
        )


# ---------------------------------------------------------------------------
# task-1388: Misconfigured-clean-exit cost-runaway guard
# ---------------------------------------------------------------------------

class TestWatcherMisconfiguredGuard:
    """Fast degenerate-clean exit guard: trips watcher_misconfigured after N fast-clean exits.

    A 'degenerate clean' exit is one where success=True but the rotation
    completed in less than watcher_misconfigured_min_rotation_secs seconds
    (indicating an empty queue, SKILL.md drift, or misconfigured env).
    """

    @pytest.mark.asyncio
    async def test_fast_clean_exit_appends_degenerate_deque(self, tmp_path: Path) -> None:
        """A fast clean exit (duration < min_rotation_secs) appends to _watcher_degenerate_clean_exits."""

        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,  # disable trip during this test
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        # Rotation duration 1.0s — well under default 120s threshold
        t0 = time.monotonic()
        time_seq = iter([t0, t0 + 1.0])  # start, end for one rotation

        def fake_monotonic() -> float:
            try:
                return next(time_seq)
            except StopIteration:
                return t0 + 1.0

        rotation_calls = 0

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 2:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert len(h._watcher_degenerate_clean_exits) == 1, (
            f'Expected 1 degenerate-clean entry after fast rotation; '
            f'got {len(h._watcher_degenerate_clean_exits)}'
        )

    @pytest.mark.asyncio
    async def test_slow_clean_exit_does_not_append(self, tmp_path: Path) -> None:
        """A slow clean exit (duration >= min_rotation_secs) does NOT append to the degenerate deque."""

        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_max_misconfigured_clean_exits': 99,
            'watcher_subprocess_restart_backoff_secs': 0.0,
        })

        # Rotation duration 200s — above the 120s threshold
        t0 = time.monotonic()
        time_seq = iter([t0, t0 + 200.0])  # start, end for one rotation

        def fake_monotonic() -> float:
            try:
                return next(time_seq)
            except StopIteration:
                return t0 + 200.0

        rotation_calls = 0

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls >= 2:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert len(h._watcher_degenerate_clean_exits) == 0, (
            f'Expected 0 degenerate-clean entries for slow rotation; '
            f'got {len(h._watcher_degenerate_clean_exits)}'
        )

    @pytest.mark.asyncio
    async def test_misconfigured_trips_pause_scheduler(self, tmp_path: Path) -> None:
        """After watcher_max_misconfigured_clean_exits fast-clean exits in the window,
        pause_scheduler is called once with 'watcher_misconfigured' and the loop exits."""

        from shared.cli_invoke import AgentResult

        max_misconfig = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': max_misconfig,
            'watcher_crashloop_window_secs': 600,
            'watcher_subprocess_restart_backoff_secs': 0.0,
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_max_crashloop_restarts': 99,  # disable crashloop trip
        })

        rotation_calls = 0
        pause_calls: list[tuple[str, PauseClass]] = []

        # All rotations are fast-clean (duration 1s < 120s).
        # Guard: cancel after max_misconfig * 2 rotations to prevent an infinite loop
        # when the threshold trip is not yet implemented (makes RED state fail fast).
        t0 = time.monotonic()

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > max_misconfig * 2:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        h._run_watcher_rotation = fake_rotation          # type: ignore[method-assign]
        h.pause_scheduler = fake_pause_scheduler         # type: ignore[method-assign]

        # Each iteration: start=t0, end=t0+1.0 (duration 1s < 120s threshold)
        call_count = 0

        def fake_monotonic() -> float:
            nonlocal call_count
            call_count += 1
            # start call (odd): t0; end call (even): t0 + 1.0
            if call_count % 2 == 1:
                return t0
            return t0 + 1.0

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
        ):
            # Loop should exit after max_misconfig fast-clean exits (no CancelledError)
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert pause_calls == [('watcher_misconfigured', PauseClass.WATCHER_GUARD)], (
            f'Expected pause_scheduler("watcher_misconfigured") once; got {pause_calls}'
        )
        assert rotation_calls == max_misconfig, (
            f'Expected exactly {max_misconfig} rotations before trip; got {rotation_calls}'
        )

    @pytest.mark.asyncio
    async def test_old_degenerate_exits_outside_window_are_evicted(self, tmp_path: Path) -> None:
        """Degenerate-clean exits older than watcher_crashloop_window_secs are evicted
        so they do not contribute to the misconfigured count.

        Sequence: 2 old fast-clean exits, time-jump past window, 2 more new fast-clean
        exits (total in-window = 2 < max_misconfig=3) → no trip, loop cancels normally.

        Uses a paired-values iterator (start, end per iteration) so BOTH monotonic
        calls within a single rotation use matched timestamps — ensures iteration 2
        also has a short duration and is classified as degenerate (the previous
        impl used iter_count tracking which made iteration 2's duration ≈ window+2s,
        so only 1 old entry was actually added instead of the intended 2).
        """

        from shared.cli_invoke import AgentResult

        max_misconfig = 3
        window = 600
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': max_misconfig,
            'watcher_crashloop_window_secs': window,
            'watcher_subprocess_restart_backoff_secs': 0.0,
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_max_crashloop_restarts': 99,  # disable crashloop trip
        })

        pause_calls: list[tuple[str, PauseClass]] = []
        rotation_calls = 0

        # Drive 2 fast-clean exits at old_time, then jump past window,
        # then drive 2 more fast-clean exits (< max_misconfig=3), then cancel.
        old_time = time.monotonic()
        new_time = old_time + window + 1  # beyond the window

        # Paired iterator: (start, end) per iteration — both calls within one
        # rotation use matched timestamps so duration is always 1s (< 120s threshold).
        # iter 1: old start, old end
        # iter 2: old start, old end
        # iter 3: new start, new end  (old entries evicted here)
        # iter 4: new start, new end
        # iter 5: new start only (CancelledError raised before end)
        monotonic_sequence = iter(
            [old_time, old_time + 1.0,   # iter 1 — old fast-clean
             old_time, old_time + 1.0,   # iter 2 — old fast-clean
             new_time, new_time + 1.0,   # iter 3 — new fast-clean (old entries evicted)
             new_time, new_time + 1.0,   # iter 4 — new fast-clean
             new_time]                   # iter 5 start (before CancelledError)
        )

        def fake_monotonic() -> float:
            return next(monotonic_sequence)

        # Track deque size at the start of each rotation to verify that 2 old
        # entries were actually in the deque before the time jump.
        deque_snapshots: dict[int, int] = {}

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            # Snapshot is taken BEFORE this iteration's deque update, so
            # snapshot[3] == 2 proves two old entries existed before eviction.
            deque_snapshots[rotation_calls] = len(h._watcher_degenerate_clean_exits)
            if rotation_calls > max_misconfig + 1:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        h._run_watcher_rotation = fake_rotation          # type: ignore[method-assign]
        h.pause_scheduler = fake_pause_scheduler         # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            # Loop should cancel (not trip) because old entries are evicted
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert pause_calls == [], (
            'Old degenerate exits outside window should be evicted; '
            'pause_scheduler must NOT trip'
        )
        # Verify that 2 old entries were genuinely added before the time jump
        # (snapshot taken at start of iter 3, before iter 3's deque update).
        assert deque_snapshots.get(3) == 2, (
            f'Expected 2 old entries in deque at start of iteration 3 '
            f'(before time-jump eviction); got {deque_snapshots.get(3)}'
        )
        # After eviction at iter 3 and iter 4: only 2 new entries remain.
        assert len(h._watcher_degenerate_clean_exits) == 2, (
            f'Expected 2 in-window entries after old entries evicted; '
            f'got {len(h._watcher_degenerate_clean_exits)}'
        )
        # All remaining entries must be from new_time (old_time entries evicted).
        assert all(t >= new_time for t in h._watcher_degenerate_clean_exits), (
            'All remaining deque entries must use new_time (old entries evicted)'
        )

    @pytest.mark.asyncio
    async def test_misconfigured_pause_scheduler_failure_still_stops_supervisor(
        self, tmp_path: Path
    ) -> None:
        """When pause_scheduler raises on a misconfigured trip, the supervisor must
        still stop (not silently continue).

        Regression test (symmetry with S2/crashloop): the defensive try/except
        added in step-6 around pause_scheduler('watcher_misconfigured') must
        return regardless of whether pause_scheduler itself raises.
        """

        from shared.cli_invoke import AgentResult

        max_misconfig = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': max_misconfig,
            'watcher_crashloop_window_secs': 600,
            'watcher_subprocess_restart_backoff_secs': 0.0,
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_max_crashloop_restarts': 99,  # disable crashloop trip
        })

        rotation_calls = 0
        pause_calls: list[tuple[str, PauseClass]] = []

        # Guard: cancel after max_misconfig * 2 iterations to prevent an infinite
        # loop when the defensive wrapper is absent (makes failure fast).
        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > max_misconfig * 2:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        async def raising_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))
            raise RuntimeError('pause failed')

        h._run_watcher_rotation = fake_rotation              # type: ignore[method-assign]
        h.pause_scheduler = raising_pause_scheduler          # type: ignore[method-assign]

        t0 = time.monotonic()
        call_count = 0

        def fake_monotonic() -> float:
            nonlocal call_count
            call_count += 1
            # odd call = start (t0), even call = end (t0 + 1.0s < 120s threshold)
            return t0 if call_count % 2 == 1 else t0 + 1.0

        with (
            patch('orchestrator.harness.asyncio.sleep', AsyncMock()),
        ):
            # Supervisor must return even though pause_scheduler raises.
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert pause_calls == [('watcher_misconfigured', PauseClass.WATCHER_GUARD)], (
            f'Expected pause_scheduler("watcher_misconfigured") once; got {pause_calls}'
        )
        assert rotation_calls == max_misconfig, (
            f'Expected exactly {max_misconfig} rotations; got {rotation_calls} '
            f'(supervisor did not stop after failing pause)'
        )

    @pytest.mark.asyncio
    async def test_degenerate_clean_floor_grows_exponentially(self, tmp_path: Path) -> None:
        """Consecutive degenerate-clean exits grow the restart floor exponentially.

        Each fast-clean rotation (duration < watcher_misconfigured_min_rotation_secs)
        that does NOT trip the guard should sleep base * 2^(consecutive-1) — mirroring
        the unclean-exit exponential pattern.  With watcher_subprocess_restart_backoff_secs=1.0
        and 4 consecutive degenerate exits, expected floor durations are [1.0, 2.0, 4.0, 8.0].

        RED: currently the production code sleeps a flat watcher_subprocess_restart_backoff_secs
        on every clean rotation, so all 4 sleeps would be 1.0 instead of growing.
        """
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,   # disable trip
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,
            'watcher_crashloop_window_secs': 600,
            'watcher_max_crashloop_restarts': 99,          # disable crashloop trip
        })
        # 4 consecutive degenerate-clean rotations (1s each, well under 120s threshold)
        sleep_durations = await _run_supervisor_with_rotation_durations(h, [1.0, 1.0, 1.0, 1.0])
        assert sleep_durations == pytest.approx([1.0, 2.0, 4.0, 8.0]), (
            f'Expected exponential floor [1.0, 2.0, 4.0, 8.0] for 4 consecutive '
            f'degenerate-clean exits; got {sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_healthy_clean_resets_degenerate_floor(self, tmp_path: Path) -> None:
        """A healthy-duration clean rotation resets the degenerate-clean floor counter.

        Sequence: degenerate (1s), degenerate (1s), HEALTHY (200s), degenerate (1s).
        With watcher_subprocess_restart_backoff_secs=1.0 and min_rotation_secs=120.0:
          sleep[0] = 1.0  (consecutive_degenerate=1)
          sleep[1] = 2.0  (consecutive_degenerate=2, escalated)
          sleep[2] = 1.0  (healthy flat base — queue had real work)
          sleep[3] = 1.0  (key assertion: reset to consecutive_degenerate=1, NOT 3)

        Without the reset, sleep[3] would be 4.0 (counter continuing from 3).

        RED: after step-2 the counter is never zeroed on a healthy rotation, so
        sleep[3] == 4.0 instead of 1.0.
        """
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,   # disable trip
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,
            'watcher_crashloop_window_secs': 600,
            'watcher_max_crashloop_restarts': 99,          # disable crashloop trip
        })
        # degen (1s), degen (1s), HEALTHY (200s), degen (1s)
        # key: the post-healthy degenerate must sleep 1.0 (counter reset), not 4.0
        sleep_durations = await _run_supervisor_with_rotation_durations(
            h, [1.0, 1.0, 200.0, 1.0]
        )
        assert sleep_durations == pytest.approx([1.0, 2.0, 1.0, 1.0]), (
            f'Expected [1.0, 2.0, 1.0, 1.0] — healthy rotation at index 2 must reset '
            f'the degenerate counter so index 3 is base (not 4.0); got {sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_degenerate_clean_floor_saturates_at_cap(self, tmp_path: Path) -> None:
        """The exponential degenerate-clean floor is capped at _WATCHER_MAX_BACKOFF_SECS.

        Guards the ``min(..., _WATCHER_MAX_BACKOFF_SECS)`` saturation cap in
        ``_watcher_supervisor_loop`` (task 1430, degenerate-clean branch) against
        a regression that drops it.  With base=10.0 and 10
        consecutive degenerate-clean exits the uncapped sequence would be:
          [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]
        The 10th value (5120.0) exceeds _WATCHER_MAX_BACKOFF_SECS=3600.0 by ~42 %,
        so a missing cap is unambiguous — the test would observe 5120 instead of 3600.
        Earlier values (all ≤ 2560) fall below the cap, confirming the cap only
        triggers when it should.
        """
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,   # disable trip
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 10.0,
            'watcher_crashloop_window_secs': 600,
            'watcher_max_crashloop_restarts': 99,          # disable crashloop trip
        })
        # 10 consecutive degenerate-clean rotations (1s each, well under 120s threshold)
        sleep_durations = await _run_supervisor_with_rotation_durations(h, [1.0] * 10)
        assert len(sleep_durations) == 10, (
            f'Expected 10 sleep durations (one per rotation); got {len(sleep_durations)}'
        )
        assert sleep_durations == pytest.approx([
            10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0,
            _WATCHER_MAX_BACKOFF_SECS,
        ]), (
            f'Expected exponential sequence capped at {_WATCHER_MAX_BACKOFF_SECS} on '
            f'the 10th rotation (uncapped value would be 5120.0); got {sleep_durations}'
        )
        # Extra cross-check: every sleep must respect the cap
        assert all(s <= _WATCHER_MAX_BACKOFF_SECS for s in sleep_durations), (
            f'One or more sleeps exceeded _WATCHER_MAX_BACKOFF_SECS={_WATCHER_MAX_BACKOFF_SECS}: '
            f'{sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_degenerate_clean_trip_fires_during_exponential_growth(
        self, tmp_path: Path
    ) -> None:
        """Trip fires correctly while the exponential floor is actively growing.

        Task 1430 moved ``consecutive_degenerate_clean += 1`` *before* the
        ``_check_watcher_guard`` call in ``_watcher_supervisor_loop`` so the
        floor calculation always uses the post-increment counter.  This test
        verifies that ordering:

        - Iters 1 and 2: no trip (deque length < max_misconfig=3); floor is
          base * 2^(n-1) using the post-increment counter → sleeps [1.0, 2.0].
        - Iter 3: trip arms (deque length == max_misconfig=3) → pause_scheduler
          called, loop returns; no sleep issued for iter 3.

        Complements the existing ``test_misconfigured_trips_pause_scheduler`` which
        uses base=0.0 (floor always 0, increment ordering invisible).  With base=1.0
        a regression moving the increment to *after* the guard call would yield
        floors [base, base] = [1.0, 1.0] instead of [1.0, 2.0], catching the ordering
        bug while still firing the trip on iter 3.
        """
        max_misconfig = 3
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': max_misconfig,
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,  # NON-zero: floor is observable
            'watcher_crashloop_window_secs': 600,
            'watcher_max_crashloop_restarts': 99,  # disable crashloop trip
        })

        pause_calls: list[tuple[str, PauseClass]] = []

        async def fake_pause_scheduler(reason: str, pause_class: PauseClass) -> None:
            pause_calls.append((reason, pause_class))

        h.pause_scheduler = fake_pause_scheduler  # type: ignore[method-assign]

        # 3 rotations of 1s each (all < 120s threshold → degenerate-clean).
        # On iter 3 the trip arms and the supervisor returns normally — not via CancelledError.
        sleep_durations = await _run_supervisor_with_rotation_durations(
            h, [1.0, 1.0, 1.0], expect_cancelled=False
        )

        assert pause_calls == [('watcher_misconfigured', PauseClass.WATCHER_GUARD)], (
            f'Expected pause_scheduler("watcher_misconfigured") once; got {pause_calls}'
        )
        # Key assertion: floor sequence proves pre-guard increment ordering.
        # Iter 1: consecutive=1 → floor = 1.0 * 2^0 = 1.0
        # Iter 2: consecutive=2 → floor = 1.0 * 2^1 = 2.0
        # Iter 3: trip fires → no sleep (returns before reaching floor calculation)
        # len(sleep_durations)==2 also confirms exactly 3 rotations ran (2 slept + 1 tripped).
        assert sleep_durations == pytest.approx([1.0, 2.0]), (
            f'Expected sleep_durations [1.0, 2.0] (pre-guard increment gives base*2^0 '
            f'then base*2^1 before trip arms on iter 3); got {sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_degenerate_clean_floor_does_not_overflow_at_high_consecutive(
        self, tmp_path: Path
    ) -> None:
        """Degenerate-clean floor computation does not raise OverflowError at high consecutive.

        With an unbounded exponent, ``2 ** (consecutive - 1)`` overflows to
        OverflowError at consecutive > ~1024 (Python cannot represent 2^1024 as float).
        The fix clamps the exponent to 60 before multiplying, so the outer
        ``min(..., _WATCHER_MAX_BACKOFF_SECS)`` still applies and the sleep saturates
        at the ceiling without ever raising.

        RED: without the exponent clamp the loop crashes with OverflowError on the
        ~1025th rotation, so the assert on len(sleep_durations) would never be
        reached — the test fails with OverflowError propagating from
        _watcher_supervisor_loop.
        """
        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99999,   # disable trip
            'watcher_max_crashloop_restarts': 99999,           # disable crashloop trip
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,
            'watcher_crashloop_window_secs': 999999,           # deque never evicts, trip never fires
        })
        # 1100 consecutive degenerate-clean rotations (1s each, well under 120s threshold).
        # Beyond consecutive ~1024 the unguarded 2^(consecutive-1) overflows float range.
        sleep_durations = await _run_supervisor_with_rotation_durations(h, [1.0] * 1100)
        assert len(sleep_durations) == 1100, (
            f'Expected 1100 sleep durations (one per rotation); got {len(sleep_durations)}'
        )
        assert all(s <= _WATCHER_MAX_BACKOFF_SECS for s in sleep_durations), (
            f'One or more sleeps exceeded _WATCHER_MAX_BACKOFF_SECS={_WATCHER_MAX_BACKOFF_SECS}: '
            f'{[s for s in sleep_durations if s > _WATCHER_MAX_BACKOFF_SECS]}'
        )
        # Tail values must saturate at the ceiling (not silently drop to 0 or raise)
        assert sleep_durations[-1] == pytest.approx(_WATCHER_MAX_BACKOFF_SECS), (
            f'Final sleep should saturate at {_WATCHER_MAX_BACKOFF_SECS}s; got {sleep_durations[-1]}'
        )

    @pytest.mark.asyncio
    async def test_unclean_backoff_does_not_overflow_at_high_consecutive(
        self, tmp_path: Path
    ) -> None:
        """Unclean-exit backoff does not raise OverflowError at high consecutive.

        Mirrors test_degenerate_clean_floor_does_not_overflow_at_high_consecutive
        for the unclean-exit exponential backoff site (same overflow bug, different
        code path — uses consecutive_unclean instead of consecutive_degenerate_clean).
        No scripted clock needed: the unclean path is duration-independent.

        RED: without the exponent clamp the unclean-path OverflowError is caught by
        the broad ``except Exception`` handler (harness.py) and the loop degrades
        gracefully to the base-backoff fallback (~1.0 s per iteration) rather than
        crashing.  The discriminating assertion is ``sleep_durations[-1]``: with the
        clamp it saturates at ``_WATCHER_MAX_BACKOFF_SECS`` (3600.0 s); without it
        the final sleep is the degraded ~1.0 s fallback.  (Contrast the
        degenerate-clean path, whose overflow computation is outside its try block,
        so that test's crash-based RED claim is accurate.)
        """
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_crashloop_restarts': 99999,   # disable crashloop trip
            'watcher_crashloop_window_secs': 999999,   # deque never evicts, trip never fires
            'watcher_subprocess_restart_backoff_secs': 1.0,
        })
        rotation_calls = 0
        sleep_durations: list[float] = []

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > 1100:
                raise asyncio.CancelledError()
            return AgentResult(success=False, output='')

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with patch('orchestrator.harness.asyncio.sleep', fake_sleep), pytest.raises(asyncio.CancelledError):
            await h._watcher_supervisor_loop()

        assert len(sleep_durations) >= 1100, (
            f'Expected >= 1100 sleep durations; got {len(sleep_durations)}'
        )
        assert all(s <= _WATCHER_MAX_BACKOFF_SECS for s in sleep_durations), (
            f'One or more sleeps exceeded _WATCHER_MAX_BACKOFF_SECS={_WATCHER_MAX_BACKOFF_SECS}: '
            f'{[s for s in sleep_durations if s > _WATCHER_MAX_BACKOFF_SECS]}'
        )
        # Tail values must saturate at the ceiling (not silently drop to 0 or raise).
        # Check the last element as the primary discriminating signal: without the
        # clamp the OverflowError is swallowed by except Exception and the fallback
        # sleep(base≈1.0) runs instead of sleep(3600.0).
        assert sleep_durations[-1] == pytest.approx(_WATCHER_MAX_BACKOFF_SECS), (
            f'Final sleep should saturate at {_WATCHER_MAX_BACKOFF_SECS}s; got {sleep_durations[-1]}'
        )
        # Bulk check: the post-1024 tail (where overflow would occur without fix) must
        # all saturate, not all degrade to the fallback base rate.
        post_overflow_tail = sleep_durations[1024:]
        assert post_overflow_tail, 'Expected at least one sleep beyond iteration 1024'
        assert all(s == pytest.approx(_WATCHER_MAX_BACKOFF_SECS) for s in post_overflow_tail), (
            f'Post-overflow tail sleeps should all be {_WATCHER_MAX_BACKOFF_SECS}s; '
            f'first 5 tail values: {post_overflow_tail[:5]}'
        )

    @pytest.mark.asyncio
    async def test_unclean_exit_resets_degenerate_clean_floor(self, tmp_path: Path) -> None:
        """An unclean exit resets the degenerate-clean floor counter (symmetric reset).

        The clean path already resets ``consecutive_unclean = 0`` on both healthy AND
        degenerate-clean exits.  By symmetry, the unclean path should reset
        ``consecutive_degenerate_clean = 0`` so that degenerate-clean bursts are
        isolated — an interleaved unclean exit breaks any in-progress degen burst.

        Sequence (4 rotations then cancel):
          [degen-clean(1s), degen-clean(1s), unclean, degen-clean(1s)]

        With watcher_subprocess_restart_backoff_secs=1.0:
          sleep[0] = 1.0  (consecutive_degenerate=1 → base*2^0)
          sleep[1] = 2.0  (consecutive_degenerate=2 → base*2^1)
          sleep[2] = 1.0  (unclean, consecutive_unclean=1 → base*2^0)
          sleep[3] = 1.0  (KEY: post-unclean degen resets to consecutive_degenerate=1)

        RED: without the reset, sleep[3] == 4.0 (consecutive_degenerate=3 → base*2^2),
        because the unclean exit does not zero consecutive_degenerate_clean.
        """
        from shared.cli_invoke import AgentResult

        h = _make_loop_harness(tmp_path)
        h.config = h.config.model_copy(update={
            'watcher_max_misconfigured_clean_exits': 99,   # disable misconfig trip
            'watcher_max_crashloop_restarts': 99,           # disable crashloop trip
            'watcher_misconfigured_min_rotation_secs': 120.0,
            'watcher_subprocess_restart_backoff_secs': 1.0,
            'watcher_crashloop_window_secs': 600,
        })

        # 4 rotations: degen-clean, degen-clean, unclean, degen-clean, then cancel
        results = [
            AgentResult(success=True, output=''),    # degen-clean → floor(1.0)
            AgentResult(success=True, output=''),    # degen-clean → floor(2.0)
            AgentResult(success=False, output=''),   # unclean     → backoff(1.0) + reset degen counter
            AgentResult(success=True, output=''),    # degen-clean → floor(1.0) — KEY: reset worked
        ]
        idx = 0
        sleep_durations: list[float] = []

        # Build paired (start, end) timestamps for all 4 rotations + 1 cancel start
        # via the shared helper so the pairing logic isn't duplicated.
        # Each rotation uses duration 1.0 s (well under 120 s threshold → degenerate).
        # The unclean rotation still consumes a start/end pair (classification is by
        # result, not duration), so duration 1.0 is harmless for that slot.
        timestamps = _build_monotonic_timestamps([1.0] * 4, expect_cancelled=True)

        monotonic_iter = iter(timestamps)

        async def fake_rotation() -> AgentResult:
            nonlocal idx
            if idx >= len(results):
                raise asyncio.CancelledError()
            r = results[idx]
            idx += 1
            return r

        async def fake_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', fake_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=lambda: next(monotonic_iter))

        base = h.config.watcher_subprocess_restart_backoff_secs
        assert len(sleep_durations) == 4, (
            f'Expected 4 sleeps (degen/degen/unclean/degen); got {sleep_durations}'
        )
        # Verify the first two degenerate-clean floors to confirm exponential growth is working
        assert sleep_durations[0] == pytest.approx(base), (
            f'sleep[0] should be base={base}s (consecutive_degenerate=1); got {sleep_durations[0]}'
        )
        assert sleep_durations[1] == pytest.approx(2 * base), (
            f'sleep[1] should be 2*base={2*base}s (consecutive_degenerate=2); got {sleep_durations[1]}'
        )
        # Verify the unclean backoff
        assert sleep_durations[2] == pytest.approx(base), (
            f'sleep[2] should be base={base}s (unclean, consecutive_unclean=1); got {sleep_durations[2]}'
        )
        # KEY: the post-unclean degen floor must reset to base (not continue to 4.0)
        assert sleep_durations[3] == pytest.approx(base), (
            f'sleep[3] should be base={base}s — unclean exit must reset consecutive_degenerate_clean '
            f'so the next degenerate burst starts fresh; got {sleep_durations[3]} '
            f'(without fix: 4.0 = base*2^2, counter not reset)'
        )
        # The observable symmetric-reset assertion: post-unclean degen < pre-unclean escalated
        assert sleep_durations[3] < sleep_durations[1], (
            f'Post-unclean degenerate floor {sleep_durations[3]} must be < pre-unclean escalated '
            f'{sleep_durations[1]} — proves consecutive_degenerate_clean was zeroed by unclean exit'
        )


# ---------------------------------------------------------------------------
# step-13: Wiring — __init__ attrs + run() source guard
# ---------------------------------------------------------------------------

def _make_real_harness(tmp_path: Path) -> Harness:
    """Construct a real Harness via __init__ with infrastructure classes mocked.

    Patches McpLifecycle/Scheduler/BriefingAssembler so no real servers start,
    but __init__ runs fully — including the attribute assignments under test.
    """
    config = OrchestratorConfig(project_root=tmp_path)
    with (
        patch('orchestrator.harness.McpLifecycle'),
        patch('orchestrator.harness.Scheduler'),
        patch('orchestrator.harness.BriefingAssembler'),
    ):
        return Harness(config)


class TestWatcherSupervisorWiring:
    """Verify real Harness.__init__ sets the expected attributes and bound methods exist.

    Uses _make_real_harness (real __init__ with infrastructure mocked) instead of
    _make_lifecycle_harness (__new__ + manual injection) so the assertions actually
    guard against __init__ failing to initialize these attributes.
    """

    def test_init_sets_watcher_supervisor_task_none(self, tmp_path: Path) -> None:
        """Real Harness.__init__ sets _watcher_supervisor_task=None."""
        h = _make_real_harness(tmp_path)
        assert h._watcher_supervisor_task is None

    def test_init_sets_watcher_unclean_exits_empty_deque(self, tmp_path: Path) -> None:
        """Real Harness.__init__ sets _watcher_unclean_exits to an empty deque."""
        h = _make_real_harness(tmp_path)
        assert isinstance(h._watcher_unclean_exits, deque)
        assert len(h._watcher_unclean_exits) == 0

    def test_init_sets_watcher_degenerate_clean_exits_empty_deque(self, tmp_path: Path) -> None:
        """Real Harness.__init__ sets _watcher_degenerate_clean_exits to an empty deque.

        This deque is the cost-runaway guard for fast-clean exits (task 1388).
        """
        h = _make_real_harness(tmp_path)
        assert isinstance(h._watcher_degenerate_clean_exits, deque)
        assert len(h._watcher_degenerate_clean_exits) == 0

    def test_start_and_stop_are_bound_methods(self, tmp_path: Path) -> None:
        """_start_watcher_supervisor and _stop_watcher_supervisor are callable."""
        h = _make_lifecycle_harness(tmp_path)
        assert callable(h._start_watcher_supervisor)
        assert callable(h._stop_watcher_supervisor)


# ---------------------------------------------------------------------------
# step-15: Behavioral run()-lifecycle ordering test
# ---------------------------------------------------------------------------


def _make_run_wired_harness(tmp_path: Path) -> tuple:
    """Real Harness with all run() side-effects stubbed + shared-parent call-order mock.

    Uses a real OrchestratorConfig (like test_harness_park_stop._make_harness_with_mocks)
    to avoid spec_set restrictions on properties not in model_fields.  Patches
    McpLifecycle/Scheduler/BriefingAssembler during construction so no real servers start.

    Returns ``(harness, parent_mock)`` where ``parent_mock.mock_calls`` records
    every attached child-mock call in chronological order.
    """
    config = OrchestratorConfig(project_root=tmp_path)

    with patch('orchestrator.harness.McpLifecycle') as mock_mcp_cls, \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        h = Harness(config)

    mock_mcp = mock_mcp_cls.return_value
    mock_mcp.start = AsyncMock()
    mock_mcp.stop = AsyncMock()

    h.git_ops = MagicMock()
    h.git_ops.has_dirty_working_tree = AsyncMock(return_value=None)
    h.git_ops.worktree_base = tmp_path / '.worktrees'

    # Mock all startup side-effect methods not under call-order observation.
    h._start_escalation_server = AsyncMock()
    h._start_merge_worker = AsyncMock()
    h._tag_task_modules = AsyncMock()
    h._recover_crashed_tasks = AsyncMock()
    h._reconcile_lane_checkouts = AsyncMock()
    h._reconcile_stranded_in_progress = AsyncMock()
    h._tag_prd_metadata = AsyncMock()

    # Scheduler: one pending task so run() proceeds to the acquire_next loop,
    # which then raises RuntimeError('stop') to halt immediately after startup.
    h.scheduler = MagicMock()
    h.scheduler.get_tasks = AsyncMock(return_value=[{'id': '1', 'status': 'pending'}])
    h.scheduler.get_statuses = AsyncMock(return_value=({'1': 'pending'}, None))
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.acquire_next = AsyncMock(side_effect=RuntimeError('stop'))

    # Shared parent mock — all attached children's calls are recorded here in
    # chronological order, enabling relative-ordering assertions without reading
    # source text.
    parent = MagicMock(name='lifecycle_order')

    # Children: AsyncMock for async methods, MagicMock for sync.
    dismiss_mock = AsyncMock()
    start_watcher_mock = MagicMock()
    stop_watcher_mock = AsyncMock()
    mcp_stop_mock = AsyncMock()

    parent.attach_mock(dismiss_mock, '_dismiss_stale_escalations')
    parent.attach_mock(start_watcher_mock, '_start_watcher_supervisor')
    parent.attach_mock(stop_watcher_mock, '_stop_watcher_supervisor')
    parent.attach_mock(mcp_stop_mock, 'mcp_stop')

    h._dismiss_stale_escalations = dismiss_mock
    h._start_watcher_supervisor = start_watcher_mock
    h._stop_watcher_supervisor = stop_watcher_mock
    mock_mcp.stop = mcp_stop_mock

    return h, parent


class TestWatcherSupervisorRunWiring:
    """Behavioral run()-lifecycle test replacing the brittle source-guard meta-tests.

    Drives a real ``Harness.run()`` with all side-effects stubbed and verifies
    that ``_start_watcher_supervisor`` / ``_stop_watcher_supervisor`` are
    actually invoked — and in the correct startup/shutdown phase — via a shared
    parent mock's ``mock_calls`` list (chronological call order).

    Replaces the two source-introspection guards removed from
    ``TestWatcherSupervisorWiring`` (step-13): those used ``source.find()`` on
    harness.py text and matched the method name in docstrings/comments, making
    them pass even when ``run()`` never called the methods, and breaking on
    behaviour-preserving refactors. Step-16 proves these replacements detect
    un-wiring.
    """

    @pytest.mark.host
    @pytest.mark.asyncio
    async def test_start_watcher_supervisor_called_once(self, tmp_path: Path) -> None:
        """_start_watcher_supervisor is called exactly once during run()."""
        h, _parent = _make_run_wired_harness(tmp_path)
        with pytest.raises(RuntimeError):
            await h.run(prd_path=None)
        h._start_watcher_supervisor.assert_called_once()

    @pytest.mark.host
    @pytest.mark.asyncio
    async def test_start_watcher_supervisor_before_dismiss_stale(self, tmp_path: Path) -> None:
        """Startup block: _start_watcher_supervisor appears BEFORE _dismiss_stale_escalations
        in the shared parent's mock_calls (chronological call order).

        Task 2241 (W10-η) collapsed the eleven scattered ``_start_*`` calls into
        one ``await self._lifecycle.start_all()`` at the escalation-server
        position; the recovery block (``_dismiss_stale_escalations`` first)
        runs immediately after ``start_all()`` returns. Since
        watcher-supervisor is registered (and thus started) as part of that
        single ladder, its start now precedes the recovery block — the
        deliberate, documented ordering delta from the pre-migration code
        (plan.json design decision: 'Collapse the startup ritual...').
        """
        h, parent = _make_run_wired_harness(tmp_path)
        with pytest.raises(RuntimeError):
            await h.run(prd_path=None)

        call_strs = [str(c) for c in parent.mock_calls]

        dismiss_idx = next(
            (i for i, s in enumerate(call_strs) if '_dismiss_stale_escalations' in s), -1
        )
        start_idx = next(
            (i for i, s in enumerate(call_strs) if '_start_watcher_supervisor' in s), -1
        )

        assert dismiss_idx >= 0, (
            f'_dismiss_stale_escalations not found in mock_calls: {call_strs}'
        )
        assert start_idx >= 0, (
            f'_start_watcher_supervisor not found in mock_calls: {call_strs}'
        )
        assert start_idx < dismiss_idx, (
            f'_start_watcher_supervisor (idx={start_idx}) must appear BEFORE '
            f'_dismiss_stale_escalations (idx={dismiss_idx}); calls: {call_strs}'
        )

    @pytest.mark.host
    @pytest.mark.asyncio
    async def test_stop_watcher_supervisor_awaited_before_mcp_stop(
        self, tmp_path: Path
    ) -> None:
        """Shutdown finally block: _stop_watcher_supervisor is awaited as part of
        the LifecycleRegistry.stop_all() ladder, which completes BEFORE mcp.stop().

        Task 2241 (W10-η) collapsed the finally-ladder's eleven individual
        ``_stop_*`` calls (including ``_stop_terminal_status_watcher``, now
        deleted — terminal-status-watcher is a BackgroundService with no
        harness-level stop method to observe) into one
        ``await self._lifecycle.stop_all()``. watcher-supervisor's relative
        stop position among the other ten services is covered structurally by
        the registration-order test (test_harness_lifecycle_registry.py, LR-3);
        this test instead guards that watcher-supervisor's stop is genuinely
        wired into the pre-mcp-stop shutdown path, not skipped.
        """
        h, parent = _make_run_wired_harness(tmp_path)
        with pytest.raises(RuntimeError):
            await h.run(prd_path=None)

        # Must have been awaited (not just called)
        h._stop_watcher_supervisor.assert_awaited()

        call_strs = [str(c) for c in parent.mock_calls]

        stop_watcher_idx = next(
            (i for i, s in enumerate(call_strs) if '_stop_watcher_supervisor' in s), -1
        )
        mcp_stop_idx = next(
            (i for i, s in enumerate(call_strs) if 'mcp_stop' in s), -1
        )

        assert stop_watcher_idx >= 0, (
            f'_stop_watcher_supervisor not found in mock_calls: {call_strs}'
        )
        assert mcp_stop_idx >= 0, (
            f'mcp_stop not found in mock_calls: {call_strs}'
        )
        assert stop_watcher_idx < mcp_stop_idx, (
            f'_stop_watcher_supervisor (idx={stop_watcher_idx}) must appear before '
            f'mcp_stop (idx={mcp_stop_idx}); calls: {call_strs}'
        )


# ---------------------------------------------------------------------------
# task 1449: regression guard — _maybe_write_digest must surface AttributeError
# ---------------------------------------------------------------------------

class TestMaybeWriteDigestSurfacesMissingState:
    """Regression guard: both _maybe_write_digest and the supervisor wrapper
    must re-raise AttributeError instead of swallowing it.

    Task 1449 narrowed the catch-all ``except Exception`` at two layers:

    * ``_maybe_write_digest``'s own catch-all (harness.py:3390-3393): now
      re-raises ``AttributeError`` so programming-error drift surfaces to tests.
    * The supervisor wrapper (harness.py:2762-2769): applies the same pattern
      so the re-raised error is not re-swallowed at the outer layer.

    Without the narrowing, both layers silently convert the ``AttributeError``
    raised by the missing ``_escalation_event_count`` access to a
    ``logger.warning(...)`` call — tests pass, the bug goes undetected.

    After the narrowing (step-4), both tests below pass: the ``AttributeError``
    propagates to the test runner unchanged.
    """

    @pytest.mark.asyncio
    async def test_maybe_write_digest_surfaces_attribute_error(
        self, tmp_path: Path,
    ) -> None:
        """_maybe_write_digest raises AttributeError when digest counters are absent.

        This test FAILS before step-4 because _maybe_write_digest's catch-all
        (harness.py:3390-3393) swallows the AttributeError and converts it to
        logger.warning(..., exc_info=True).  After step-4 inserts
        ``except AttributeError: raise``, the error propagates.
        """
        h = Harness.__new__(Harness)
        # Provide only config — deliberately omit _init_harness_state_for_test
        # so the four digest counters are absent.
        h.config = OrchestratorConfig(project_root=tmp_path)

        with pytest.raises(AttributeError, match='_escalation_event_count'):
            await h._maybe_write_digest()

    @pytest.mark.asyncio
    async def test_supervisor_loop_wrapper_surfaces_attribute_error(
        self, tmp_path: Path,
    ) -> None:
        """_watcher_supervisor_loop's wrapper re-raises AttributeError from _maybe_write_digest.

        This test FAILS before step-4 because the supervisor wrapper at
        harness.py:2762-2769 swallows the AttributeError (even after step-4
        narrows _maybe_write_digest's own catch-all — two layers must both be
        narrowed).

        Strategy: patch _run_watcher_rotation to return a clean AgentResult
        on the first call, then raise CancelledError on the second call.
        Before step-4: AttributeError is swallowed; the loop continues through
        the degenerate-clean path, sleeps (patched to be instant), and
        terminates with CancelledError — pytest.raises(AttributeError) FAILS.
        After step-4: AttributeError propagates immediately from the first
        iteration's _maybe_write_digest call — pytest.raises(AttributeError)
        PASSES.
        """
        from collections import deque

        from shared.cli_invoke import AgentResult

        # Build same shape as _make_loop_harness but WITHOUT the digest counters.
        h = Harness.__new__(Harness)
        # NOTE: intentionally no _init_harness_state_for_test(h) call here.
        h.config = OrchestratorConfig(project_root=tmp_path)
        h._watcher_supervisor_task = None
        h._watcher_unclean_exits = deque()
        h._watcher_degenerate_clean_exits = deque()

        rotation_calls = 0

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > 1:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        # clock: return 0.0 for all calls (start=end=0.0, duration=0).
        # asyncio.sleep: instant no-op so the degenerate-clean backoff floor
        # doesn't actually sleep.
        with (
            patch('orchestrator.harness.asyncio.sleep', new=AsyncMock()),
            pytest.raises(AttributeError, match='_escalation_event_count'),
        ):
            await h._watcher_supervisor_loop(clock=lambda: 0.0)

    @pytest.mark.asyncio
    async def test_supervisor_loop_wrapper_surfaces_non_counter_attribute_error(
        self, tmp_path: Path,
    ) -> None:
        """Supervisor wrapper re-raises ANY AttributeError, not just _escalation_event_count.

        Documents the full blast radius of the narrowed catch-all (task 1449):
        ``except AttributeError: raise`` in the supervisor wrapper fires for
        any ``AttributeError`` raised inside ``_maybe_write_digest``, not only
        the missing digest-counter case.  This is intentional — all
        programming-error ``AttributeError``\\s (missing state due to any
        ``__init__``-gap, renamed attribute, deleted dependency) surface to
        the test suite rather than being silently converted to a warning log.

        A future refactor that removes or renames an attribute accessed later
        in ``_maybe_write_digest`` (e.g. ``self.scheduler``) will be caught
        here: the test asserts the error propagates with the correct message,
        not a misleading green result.
        """
        from shared.cli_invoke import AgentResult

        h = Harness.__new__(Harness)
        h.config = OrchestratorConfig(project_root=tmp_path)
        h._watcher_supervisor_task = None
        h._watcher_unclean_exits = deque()
        h._watcher_degenerate_clean_exits = deque()

        async def fake_rotation() -> AgentResult:
            return AgentResult(success=True, output='', timed_out=False)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        # Simulate a non-counter AttributeError inside _maybe_write_digest —
        # e.g. a future refactor removes self.scheduler or renames it.
        # Patching _maybe_write_digest directly isolates the supervisor-wrapper
        # layer: we confirm the wrapper's ``except AttributeError: raise``
        # propagates the error regardless of its origin.
        digest_mock = AsyncMock(side_effect=AttributeError('scheduler'))
        with (
            patch('orchestrator.harness.asyncio.sleep', new=AsyncMock()),
            patch.object(h, '_maybe_write_digest', digest_mock),
            pytest.raises(AttributeError, match='scheduler'),
        ):
            await h._watcher_supervisor_loop(clock=lambda: 0.0)


# ---------------------------------------------------------------------------
# task 1501: supervisor-failsafe — file/dedup/resolve L2 outage escalation
# ---------------------------------------------------------------------------

def _make_harness_with_queue(tmp_path: Path) -> tuple[Harness, EscalationQueue]:
    """Build a Harness with a real EscalationQueue for outage-L2 tests.

    Uses the same __new__ + _init_harness_state_for_test pattern as
    _make_loop_harness / _make_lifecycle_harness, but also attaches a real
    EscalationQueue rooted at tmp_path / 'esc' so submit / find_pending_l2_by_root_cause
    / resolve execute the real disk path without mocking queue internals.
    """
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    config = OrchestratorConfig(project_root=tmp_path)
    h.config = config
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    h._watcher_degenerate_clean_exits = deque()
    h.scheduler = Scheduler(config)

    queue = EscalationQueue(tmp_path / 'esc')
    h._escalation_queue = queue
    return h, queue


def _submit_sample_l1(queue: EscalationQueue, task_id: str = 'task-sample-1') -> str:
    """Submit a minimal L1 escalation and return its id."""
    from escalation.models import Escalation
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='test-agent',
        severity='blocking',
        category='infra_issue',
        summary='sample L1 for outage test',
        level=1,
    )
    queue.submit(esc)
    return esc.id


class TestFileWatcherOutageL2:
    """_file_watcher_outage_l2: creates an L2 outage escalation."""

    def test_creates_new_l2_when_none_exists(self, tmp_path: Path) -> None:
        """First call files exactly one L2 with the expected attributes.

        Pre-submit 2 sample L1 escalations so the pending-L1 count is non-zero,
        then verify the filed L2 includes the reason string and the L1 count.
        """
        h, queue = _make_harness_with_queue(tmp_path)

        # Pre-populate queue with 2 L1 escalations so count is non-zero
        _submit_sample_l1(queue, 'task-a')
        _submit_sample_l1(queue, 'task-b')

        h._file_watcher_outage_l2('watcher_crashloop')

        pending = queue.get_pending()
        l2s = [e for e in pending if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected exactly 1 L2 escalation after first call; got {len(l2s)}: {l2s}'
        )
        l2 = l2s[0]
        assert l2.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE, (
            f'root_cause must be {h._WATCHER_OUTAGE_ROOT_CAUSE!r}; got {l2.root_cause!r}'
        )
        assert l2.task_id == h._WATCHER_OUTAGE_SENTINEL, (
            f'task_id must be {h._WATCHER_OUTAGE_SENTINEL!r}; got {l2.task_id!r}'
        )
        assert l2.severity == 'urgent', (
            f'severity must be "urgent"; got {l2.severity!r}'
        )
        assert l2.agent_role == 'orchestrator-watcher-supervisor', (
            f'agent_role must be "orchestrator-watcher-supervisor"; got {l2.agent_role!r}'
        )
        assert 'watcher_crashloop' in l2.summary, (
            f'summary must contain the reason "watcher_crashloop"; got {l2.summary!r}'
        )
        # L1 count: 2 pre-submitted L1s
        assert '2' in l2.summary, (
            f'summary must mention pending-L1 count (2); got {l2.summary!r}'
        )

    def test_idempotent_no_duplicate_on_second_call(self, tmp_path: Path) -> None:
        """Multiple calls while an open L2 exists must NOT create duplicate L2s.

        Calls _file_watcher_outage_l2 three times (same reason twice, then a
        different reason) and asserts exactly ONE L2 is still pending, proving
        the dedup guard fires on the 2nd and 3rd calls.
        """
        h, queue = _make_harness_with_queue(tmp_path)

        h._file_watcher_outage_l2('watcher_crashloop')
        h._file_watcher_outage_l2('watcher_crashloop')          # same reason — dedup
        h._file_watcher_outage_l2('watcher_misconfigured')      # different reason — still dedup

        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected exactly 1 L2 after 3 calls; got {len(l2s)}: {l2s}'
        )

    def test_noop_when_queue_is_none(self, tmp_path: Path) -> None:
        """When _escalation_queue is None, _file_watcher_outage_l2 must be a no-op.

        Bare-Harness unit tests (no queue attached) must stay green.
        """
        h = Harness.__new__(Harness)
        _init_harness_state_for_test(h)
        h.config = OrchestratorConfig(project_root=tmp_path)
        h._watcher_supervisor_task = None
        h._watcher_unclean_exits = deque()
        h._escalation_queue = None  # bare-Harness

        # Must not raise
        h._file_watcher_outage_l2('watcher_crashloop')

    def test_filing_emits_escalation_created_for_the_l2(self, tmp_path: Path) -> None:
        h, queue = _make_harness_with_queue(tmp_path)
        h.event_store = MagicMock(spec=EventStore)

        h._file_watcher_outage_l2('watcher_crashloop')

        (l2,) = [e for e in queue.get_pending() if e.level == 2]
        h.event_store.emit.assert_called_once()
        (event_type,) = h.event_store.emit.call_args.args
        assert event_type is EventType.escalation_created
        assert h.event_store.emit.call_args.kwargs['task_id'] == '__watcher_supervisor__'
        data = h.event_store.emit.call_args.kwargs['data']
        assert data['escalation_id'] == l2.id
        assert (data['level'], data['severity']) == (2, 'urgent')
        assert data['category'] == 'infra_issue'
        assert data['reason'] == 'watcher-supervisor-outage'

    def test_pending_count_failure_files_nothing_and_does_not_raise(
        self, tmp_path: Path,
    ) -> None:
        h, queue = _make_harness_with_queue(tmp_path)

        with patch.object(queue, 'get_pending', side_effect=RuntimeError('boom')):
            h._file_watcher_outage_l2('watcher_crashloop')

        assert queue.get_pending() == []


# ---------------------------------------------------------------------------
# task 1501: _resolve_watcher_outage_l2 resolves the open outage L2
# ---------------------------------------------------------------------------

class TestResolveWatcherOutageL2:
    """_resolve_watcher_outage_l2: resolves an open outage L2 or is a no-op."""

    def test_resolves_open_l2_when_present(self, tmp_path: Path) -> None:
        """File an outage L2, then resolve it — must no longer be pending."""
        h, queue = _make_harness_with_queue(tmp_path)

        # File the outage L2
        h._file_watcher_outage_l2('watcher_crashloop')
        l2s_before = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s_before) == 1, 'precondition: one pending L2'
        l2_id = l2s_before[0].id

        # Resolve
        h._resolve_watcher_outage_l2(WatcherRecoveryEvidence.HEALTHY_ROTATION)

        # Must no longer be in pending
        l2s_after = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s_after) == 0, (
            f'Expected 0 pending L2s after resolve; got {l2s_after}'
        )
        # Must be resolved in the full queue, recording the caller's evidence
        resolved = queue.get(l2_id)
        assert resolved is not None, f'escalation {l2_id} not found in queue'
        assert resolved.status == 'resolved', (
            f'Expected status="resolved"; got {resolved.status!r}'
        )
        assert resolved.resolution == WatcherRecoveryEvidence.HEALTHY_ROTATION
        assert resolved.resolution_class is not None, 'a level-2 close must be classified'

    def test_noop_when_no_open_l2(self, tmp_path: Path) -> None:
        """When no pending L2 with root_cause='watcher_supervisor_down', must be a no-op."""
        h, queue = _make_harness_with_queue(tmp_path)

        # No L2 in queue
        pending_before = list(queue.get_pending())

        # Must not raise
        h._resolve_watcher_outage_l2(WatcherRecoveryEvidence.DRAINED_QUEUE)

        # Queue unchanged
        pending_after = list(queue.get_pending())
        assert pending_after == pending_before, (
            f'Queue should be unchanged; before={pending_before} after={pending_after}'
        )

    def test_noop_when_queue_is_none(self, tmp_path: Path) -> None:
        """When _escalation_queue is None, _resolve_watcher_outage_l2 must be a no-op."""
        h = Harness.__new__(Harness)
        _init_harness_state_for_test(h)
        h.config = OrchestratorConfig(project_root=tmp_path)
        h._escalation_queue = None

        # Must not raise
        h._resolve_watcher_outage_l2(WatcherRecoveryEvidence.HEALTHY_ROTATION)


# ---------------------------------------------------------------------------
# task 1501: _check_watcher_guard trip must also file the outage L2
# ---------------------------------------------------------------------------

class TestCheckWatcherGuardFilesL2Outage:
    """When _check_watcher_guard trips, _file_watcher_outage_l2 is also called."""

    @pytest.mark.asyncio
    async def test_trip_files_outage_l2_crashloop(self, tmp_path: Path) -> None:
        """Crashloop trip: L2 outage escalation is filed with reason='watcher_crashloop'."""
        max_count = 3
        window = 600.0
        now = time.monotonic()

        h, queue = _make_harness_with_queue(tmp_path)
        h.pause_scheduler = AsyncMock()  # type: ignore[method-assign]

        # Pre-populate exits_deque with max_count - 1 entries so the trip fires
        # exactly on the max_count-th call (the one made by _check_watcher_guard).
        exits_deque = deque([now] * (max_count - 1))

        tripped = await h._check_watcher_guard(
            exits_deque, 'watcher_crashloop', max_count, window, now
        )

        assert tripped is True, 'Guard should have tripped'
        h.pause_scheduler.assert_awaited_once_with('watcher_crashloop', PauseClass.WATCHER_GUARD)

        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected 1 L2 after crashloop trip; got {len(l2s)}'
        )
        assert 'watcher_crashloop' in l2s[0].summary, (
            f'L2 summary must contain "watcher_crashloop"; got {l2s[0].summary!r}'
        )
        assert l2s[0].root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE

    @pytest.mark.asyncio
    async def test_trip_files_outage_l2_misconfigured(self, tmp_path: Path) -> None:
        """Misconfigured trip: L2 outage escalation is filed with reason='watcher_misconfigured'."""
        max_count = 3
        window = 600.0
        now = time.monotonic()

        h, queue = _make_harness_with_queue(tmp_path)
        h.pause_scheduler = AsyncMock()  # type: ignore[method-assign]

        exits_deque = deque([now] * (max_count - 1))

        tripped = await h._check_watcher_guard(
            exits_deque, 'watcher_misconfigured', max_count, window, now
        )

        assert tripped is True, 'Guard should have tripped'

        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected 1 L2 after misconfigured trip; got {len(l2s)}'
        )
        assert 'watcher_misconfigured' in l2s[0].summary, (
            f'L2 summary must contain "watcher_misconfigured"; got {l2s[0].summary!r}'
        )

    @pytest.mark.asyncio
    async def test_no_l2_when_guard_does_not_trip(self, tmp_path: Path) -> None:
        """When guard does NOT trip (below threshold), no L2 is filed."""
        max_count = 5
        window = 600.0
        now = time.monotonic()

        h, queue = _make_harness_with_queue(tmp_path)
        h.pause_scheduler = AsyncMock()  # type: ignore[method-assign]

        exits_deque: deque[float] = deque()  # empty — first entry added by guard itself

        tripped = await h._check_watcher_guard(
            exits_deque, 'watcher_crashloop', max_count, window, now
        )

        assert tripped is False, 'Guard should not have tripped'
        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 0, (
            f'Expected 0 L2s when guard does not trip; got {l2s}'
        )


# ---------------------------------------------------------------------------
# task 1501: _start_watcher_supervisor disabled branch must file outage L2
# ---------------------------------------------------------------------------

class TestStartWatcherSupervisorDisabledFilesL2:
    """When watcher_supervisor_enabled=False, _start_watcher_supervisor must file an L2."""

    def test_disabled_branch_files_outage_l2(self, tmp_path: Path) -> None:
        """With watcher_supervisor_enabled=False, calling _start_watcher_supervisor
        must: (a) not create an asyncio.Task, (b) file an L2 outage escalation
        with summary containing 'watcher_supervisor_enabled=false'.
        """
        h, queue = _make_harness_with_queue(tmp_path)
        h.config = h.config.model_copy(update={'watcher_supervisor_enabled': False})

        with patch('orchestrator.harness.asyncio.create_task') as mock_ct:
            h._start_watcher_supervisor()
            mock_ct.assert_not_called()

        assert h._watcher_supervisor_task is None

        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected 1 L2 outage escalation when supervisor disabled; got {len(l2s)}'
        )
        assert 'watcher_supervisor_enabled=false' in l2s[0].summary.lower(), (
            f'L2 summary must mention watcher_supervisor_enabled=false; got {l2s[0].summary!r}'
        )
        assert l2s[0].root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE


# ---------------------------------------------------------------------------
# task 1501: _enforce_cost_ceilings watcher ceiling trip must file outage L2
# ---------------------------------------------------------------------------

class TestEnforceCostCeilingsFilesL2:
    """_enforce_cost_ceilings watcher ceiling trip must file an L2 outage escalation."""

    @pytest.mark.asyncio
    async def test_watcher_ceiling_trip_files_outage_l2(self, tmp_path: Path) -> None:
        """When the watcher 24h cost ceiling trips, an L2 outage escalation is filed.

        Build a Harness with a real EscalationQueue, stub cost_store whose
        cost_totals_in_window returns (0.0, watcher_ceiling + 1.0) so the
        watcher branch trips.  Stub pause_scheduler as AsyncMock and scheduler
        with is_paused=False.  Assert:
        - pause_scheduler was awaited once with 'cost_ceiling_watcher_exceeded'
        - queue.get_pending() contains an L2 with root_cause='watcher_supervisor_down'
          and summary containing 'cost_ceiling_watcher_exceeded'
        """
        h, queue = _make_harness_with_queue(tmp_path)

        watcher_ceiling = h.config.watcher_daily_cost_ceiling_usd
        # Stub scheduler with is_paused=False so the early return is not triggered
        h.scheduler = MagicMock()
        h.scheduler.is_paused = False
        # Stub cost_store so the watcher branch trips
        h.cost_store = MagicMock()
        h.cost_store.cost_totals_in_window = AsyncMock(
            return_value=(0.0, watcher_ceiling + 1.0)
        )
        h.pause_scheduler = AsyncMock()

        await h._enforce_cost_ceilings()

        h.pause_scheduler.assert_awaited_once_with(
            'cost_ceiling_watcher_exceeded', PauseClass.COST_CEILING,
        )

        l2s = [e for e in queue.get_pending() if e.level == 2]
        assert len(l2s) == 1, (
            f'Expected 1 L2 outage escalation after watcher ceiling trip; got {len(l2s)}'
        )
        assert l2s[0].root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE, (
            f'Expected root_cause={h._WATCHER_OUTAGE_ROOT_CAUSE!r}; got {l2s[0].root_cause!r}'
        )
        assert 'cost_ceiling_watcher_exceeded' in l2s[0].summary, (
            f'L2 summary must contain "cost_ceiling_watcher_exceeded"; got {l2s[0].summary!r}'
        )


# ---------------------------------------------------------------------------
# task 1501: _watcher_supervisor_loop healthy-clean branch resolves outage L2
# ---------------------------------------------------------------------------

def _make_loop_harness_with_queue(tmp_path: Path) -> tuple[Harness, EscalationQueue]:
    """Extend _make_loop_harness with a real EscalationQueue for recovery tests."""
    h = _make_loop_harness(tmp_path)
    h.scheduler = Scheduler(h.config)
    queue = EscalationQueue(tmp_path / 'esc')
    h._escalation_queue = queue
    return h, queue


class TestWatcherSupervisorLoopRecoveryResolvesL2:
    """_watcher_supervisor_loop healthy-clean branch resolves the open outage L2."""

    @pytest.mark.asyncio
    async def test_healthy_clean_rotation_resolves_outage_l2(self, tmp_path: Path) -> None:
        """A healthy-clean rotation (duration >= min) resolves the open outage L2.

        Pre-file an outage L2, drive _watcher_supervisor_loop with one rotation
        lasting >= watcher_misconfigured_min_rotation_secs (healthy-clean path),
        then assert the L2 is no longer pending and records HEALTHY_ROTATION
        as the evidence that cleared it.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)
        min_secs = 30.0
        h.config = h.config.model_copy(update={'watcher_misconfigured_min_rotation_secs': min_secs})
        h.pause_scheduler = AsyncMock()  # type: ignore[method-assign]

        # task 2629: the empty-queue precheck only launches a rotation when an
        # actionable L1 is pending — realistic here too, since a watcher
        # outage is exactly when L1s pile up unhandled (_file_watcher_outage_l2's
        # own summary reports the pending-L1 count).
        _submit_sample_l1(queue)

        # Pre-file the outage L2
        h._file_watcher_outage_l2('watcher_crashloop')
        pending_before = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_before) == 1, 'Pre-condition: outage L2 must be filed before loop runs'
        l2_id = pending_before[0].id

        # Drive with one healthy-clean rotation (duration > min_secs)
        await _run_supervisor_with_rotation_durations(h, [min_secs + 1.0])

        pending_after = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_after) == 0, (
            f'Expected outage L2 to be resolved after healthy-clean rotation; '
            f'still pending: {pending_after}'
        )
        resolved = queue.get(l2_id)
        assert resolved is not None
        assert resolved.resolution == WatcherRecoveryEvidence.HEALTHY_ROTATION

    @pytest.mark.asyncio
    async def test_degenerate_clean_does_NOT_resolve_outage_l2(self, tmp_path: Path) -> None:
        """A degenerate-clean rotation (duration < min) does NOT resolve the open outage L2.

        Pre-file an outage L2, drive _watcher_supervisor_loop with one rotation
        lasting < watcher_misconfigured_min_rotation_secs (degenerate-clean path),
        and assert the outage L2 remains pending.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)
        min_secs = 30.0
        h.config = h.config.model_copy(update={'watcher_misconfigured_min_rotation_secs': min_secs})
        h.pause_scheduler = AsyncMock()  # type: ignore[method-assign]

        # task 2629: the empty-queue precheck only launches a rotation when an
        # actionable L1 is pending — realistic here too, since a watcher
        # outage is exactly when L1s pile up unhandled (_file_watcher_outage_l2's
        # own summary reports the pending-L1 count).
        _submit_sample_l1(queue)

        # Pre-file the outage L2
        h._file_watcher_outage_l2('watcher_crashloop')
        pending_before = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_before) == 1, 'Pre-condition: outage L2 must be filed before loop runs'

        # Drive with one degenerate-clean rotation (duration < min_secs)
        await _run_supervisor_with_rotation_durations(h, [min_secs - 1.0])

        pending_after = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_after) == 1, (
            f'Expected outage L2 to remain pending after degenerate-clean rotation; '
            f'got {len(pending_after)} pending'
        )


# ---------------------------------------------------------------------------
# Tools SKILL.md depends on are granted and not disallowed (tasks 1501, 2629,
# 3176, 3726, 3999, 4081, 10426)
# ---------------------------------------------------------------------------

_FILING_PAIR = ('mcp__fused-memory__submit_task', 'mcp__fused-memory__resolve_ticket')
_RECORD_AND_MERGE_STATE_READS = (
    'mcp__escalation__get_escalation',
    'mcp__escalation__get_task_escalation_history',
    'mcp__escalation__merge_status',
    'mcp__escalation__get_merge_queue',
)
_REQUIRED_GRANTS: tuple[tuple[str, str], ...] = (
    ('mcp__escalation__promote_to_l2',
     'the rotation promotes out-of-scope L1s to a human L2 stream (task 1501)'),
    ('Task',
     'the sonnet rotation delegates deep RCA to an opus subagent (task 2629)'),
    ('Bash(git cat-file:*)',
     'the orphan-reaper auto-close probes objects and <ref>:<path>s in its '
     'investigation step and close conditions 2 and 3 (task 4081)'),
    ('mcp__escalation__get_task_escalations',
     "the drain reads archived L2s' member_ids to keep already-promoted L1s "
     'out of work_batch (task 3999)'),
    *((tool, "SKILL.md's Read-only investigation toolset lists it; the "
             'single-record read calls get_escalation and the task_failure '
             'handler reads merge_status.failure_diagnostic (task 3176)')
      for tool in _RECORD_AND_MERGE_STATE_READS),
    *((tool, 'filing a finding needs submit_task, which yields only a ticket, '
             'and resolve_ticket, which yields the task id the resolution '
             'must cite (task 3726)')
      for tool in _FILING_PAIR),
    ('mcp__fused-memory__search_tasks',
     "SKILL.md's existence checks call it, so a refused lookup would read as "
     "'no matching task' (task 10426)"),
)


def _disallow_entry_blocks(entry: str, tool: str) -> bool:
    """Whether disallow-list *entry* blocks *tool*, beyond an exact match.

    A bare tool name blocks every scoped form of it (`Bash` blocks
    `Bash(git log:*)`), an `mcp__<family>__*` wildcard blocks its family, and
    a `Bash(<prefix>:*)` rule blocks any Bash rule whose command starts with
    that prefix (`Bash(git:*)` blocks `Bash(git cat-file:*)`).
    """
    if entry == tool or entry == tool.partition('(')[0] or tool_is_granted(tool, {entry}):
        return True
    if not (entry.startswith('Bash(') and entry.endswith(':*)') and tool.startswith('Bash(')):
        return False
    prefix = entry.removeprefix('Bash(').removesuffix(':*)')
    return tool.removeprefix('Bash(').startswith(prefix)


class TestWatcherAllowedTools:
    """The rotation's allowed/disallowed tool lists match what SKILL.md uses."""

    @pytest.mark.parametrize(
        ('tool', 'why'), _REQUIRED_GRANTS, ids=[tool for tool, _ in _REQUIRED_GRANTS],
    )
    def test_required_tool_is_granted_and_not_disallowed(self, tool: str, why: str) -> None:
        """allowed_tools reaches the CLI as --allowed-tools, an ALLOWLIST
        (shared/src/shared/cli_invoke.py), and MCP tools are not covered by
        permission-bypass mode (SKILL.md "Headless-mode permission gotchas"),
        so an unnamed MCP tool is permission-denied: a silent no-op. The
        Bash and Task entries work under bypassPermissions today, but a
        tightened policy, or a broad disallow rule, would strand them with
        no other test failing."""
        assert tool in _WATCHER_ALLOWED_TOOLS, (
            f'{tool} must be in _WATCHER_ALLOWED_TOOLS: {why}; '
            f'current list: {_WATCHER_ALLOWED_TOOLS}'
        )
        blockers = [e for e in _WATCHER_DISALLOWED_TOOLS if _disallow_entry_blocks(e, tool)]
        assert not blockers, (
            f'{tool} is blocked by _WATCHER_DISALLOWED_TOOLS entries {blockers}: {why}'
        )

    def test_declare_pin_is_not_granted(self) -> None:
        """Wildcard-aware: an `mcp__escalation__*` grant would cover it too."""
        assert not tool_is_granted(
            'mcp__escalation__declare_pin', set(_WATCHER_ALLOWED_TOOLS),
        ), (
            'mcp__escalation__declare_pin must not be granted to the rotation, '
            'directly or by an mcp__escalation__* wildcard: see '
            'skills/escalation-watcher-auto/SKILL.md "Declared pins" (task 3176); '
            f'current list: {_WATCHER_ALLOWED_TOOLS}'
        )

    def test_skill_tool_is_denied(self) -> None:
        """The bare 'Skill' tool is denied, and never pre-granted.

        On 2026-08-08 a resumed rotation invoked Skill{escalation-watcher}
        and force-released the L2 watcher lease. The rotation runs under
        bypassPermissions, where only the deny list blocks a tool, and an
        allowlist entry is a permission pre-grant.
        """
        assert 'Skill' in _WATCHER_DISALLOWED_TOOLS, (
            "'Skill' must be in _WATCHER_DISALLOWED_TOOLS: on 2026-08-08 a "
            'resumed rotation invoked Skill{escalation-watcher} and '
            'force-released the watcher lease, and under bypassPermissions '
            f'only the deny list blocks; current list: {_WATCHER_DISALLOWED_TOOLS}'
        )
        granted = [
            t for t in _WATCHER_ALLOWED_TOOLS
            if t == 'Skill' or t.startswith('Skill(')
        ]
        assert granted == [], (
            f'_WATCHER_ALLOWED_TOOLS pre-grants the Skill tool via {granted}; '
            'the 2026-08-08 incident (Skill{escalation-watcher} took the '
            'watcher lease) needs it denied, not granted'
        )


# ---------------------------------------------------------------------------
# task 3999: the drain protocol in the rotation's system prompt
# ---------------------------------------------------------------------------

_DRAIN_HEADING = '### Draining pending escalations'


def _watcher_skill_text() -> str:
    return load_skill_system_prompt('escalation-watcher-auto')


def _fenced_code_blocks(text: str) -> list[str]:
    return re.findall(r'```.*?\n(.*?)```', text, re.S)


def _skill_section(text: str, heading: str) -> str:
    """`heading` up to the next heading of the same or a shallower level,
    ignoring lines inside ``` fences. `heading` must occur exactly once."""
    lines = text.splitlines()
    occurrences = lines.count(heading)
    if occurrences != 1:
        raise AssertionError(
            f'SKILL.md has {occurrences} heading lines {heading!r}; '
            'a section must be found by exactly one'
        )
    start = lines.index(heading)
    level = len(heading) - len(heading.lstrip('#'))
    boundary = re.compile(rf'#{{1,{level}}} ')
    in_fence = False
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith('```'):
            in_fence = not in_fence
        elif not in_fence and boundary.match(lines[i]):
            end = i
            break
    return '\n'.join(lines[start:end])


class TestWatcherSkillDrainProtocol:
    """The rotation's drain protocol, read as the harness injects it.

    SKILL.md's body IS the rotation's system prompt, and its fenced code
    blocks are the calls the rotation makes. These tests pin only that API
    surface: tool names, call shapes and projection keys.
    """

    def test_every_mcp_tool_the_skill_calls_is_granted(self) -> None:
        called = {
            token
            for block in _fenced_code_blocks(_watcher_skill_text())
            for token in re.findall(r'mcp__[a-z-]+__[a-z0-9_]+', block)
        }
        assert called, 'found no MCP tool calls in SKILL.md code blocks'
        granted = set(_WATCHER_ALLOWED_TOOLS)
        ungranted = sorted(t for t in called if not tool_is_granted(t, granted))
        assert not ungranted, (
            'SKILL.md code blocks call MCP tools missing from '
            '_WATCHER_ALLOWED_TOOLS; grant them in '
            'harness.py::_WATCHER_ALLOWED_TOOLS or reword the skill: '
            f'{ungranted}'
        )

    def test_drain_rebuilds_already_promoted_archive_inclusively(self) -> None:
        drain = _skill_section(_watcher_skill_text(), _DRAIN_HEADING)
        assert 'get_task_escalations' in drain, (
            'the drain must read L2s archive-inclusively via '
            'get_task_escalations: get_pending_escalations is pending-only, so '
            "a resolved L2's members re-enter work_batch "
            '(delivered_check drain-loop-reads-the-escalation-archive)'
        )
        assert 'member_ids' in drain, (
            'the drain must union member_ids, the compact projection key '
            '(escalation/src/escalation/server.py::_compact_escalation)'
        )

    def test_drain_reads_l2s_compact_and_l1_candidates_full(self) -> None:
        drain = _skill_section(_watcher_skill_text(), _DRAIN_HEADING)
        lines = [
            line
            for block in _fenced_code_blocks(drain)
            for line in block.splitlines()
        ]
        pending_l2_reads = [
            line for line in lines if 'get_pending_escalations(level=2' in line
        ]
        archive_l2_reads = [line for line in lines if 'get_task_escalations(' in line]
        l1_reads = [line for line in lines if 'get_pending_escalations(level=1' in line]
        assert pending_l2_reads and archive_l2_reads and l1_reads, (
            'the drain section must show the pending-L2, archive-L2 and L1 '
            'candidate reads as one-line calls in a code block; found '
            f'{pending_l2_reads=} {archive_l2_reads=} {l1_reads=}'
        )
        full_l2_reads = [
            line
            for line in pending_l2_reads + archive_l2_reads
            if 'compact=True' not in line
        ]
        assert not full_l2_reads, (
            'every L2 read must pass compact=True: member_ids exists only on '
            f'compact rows (server.py::_compact_escalation): {full_l2_reads}'
        )
        compact_l1_reads = [line for line in l1_reads if 'compact=True' in line]
        assert not compact_l1_reads, (
            'the L1 candidate read must stay FULL-shape: the compact projection '
            'drops agent_role and detail, which the path-guard carve-out and '
            f'the handlers read: {compact_l1_reads}'
        )

    def test_skill_never_reads_members_off_an_escalation_row(self) -> None:
        """No code block reads the model field `members` off an escalation row.

        Every L2 read in this skill is compact (pinned by
        test_drain_reads_l2s_compact_and_l1_candidates_full), and
        server.py::_compact_escalation emits the projection key `member_ids`;
        the model field `members` exists only in the FULL shape. Reading
        `members` off an L2 row therefore silently yields nothing — in the
        stranded_blocked guard that fails OPEN and re-resumes a task a
        sibling escalation is already handling.

        A read is `.members`, `.get("members"` or `["members"]` in either
        quote style, off any receiver. The one legitimate read is
        promote_to_l2's RESPONSE key `members`, so a read is exempt exactly
        when its receiver is a variable bound to a promote_to_l2 call.
        """
        code = '\n'.join(_fenced_code_blocks(_watcher_skill_text()))
        promote_results = set(
            re.findall(r'(\w+)\s*=\s*mcp__escalation__promote_to_l2\(', code)
        )
        reads = re.finditer(
            r'''(\w*)\s*(?:\.\s*get\(\s*["']|\[\s*["']|\.)\s*members\b''', code
        )
        found = [m.group(0) for m in reads if m.group(1) not in promote_results]
        assert not found, (
            'SKILL.md reads `members` off an escalation row; compact rows carry '
            f'only `member_ids`, so the read silently yields nothing: {found}'
        )


# ---------------------------------------------------------------------------
# task 3726: the Tier-1 mutating-tool bullet and the grant move in lockstep
# ---------------------------------------------------------------------------

_READ_ONLY_GRANTED_MCP_TOOLS = frozenset({
    *_RECORD_AND_MERGE_STATE_READS,
    'mcp__escalation__get_pending_escalations',
    'mcp__escalation__get_task_escalations',
    'mcp__fused-memory__get_task',
    'mcp__fused-memory__get_tasks',
    'mcp__fused-memory__search',
    'mcp__fused-memory__search_tasks',
})
_TIER1_BULLET = '- **Tier-1 admin actions ONLY.**'


def _tier1_mcp_tools(text: str) -> set[str]:
    bullets = [line for line in text.splitlines() if line.startswith(_TIER1_BULLET)]
    assert len(bullets) == 1, (
        f'SKILL.md must carry exactly one {_TIER1_BULLET!r} Hard Constraints '
        f'line; found {len(bullets)}'
    )
    return set(re.findall(r'`(mcp__[a-z-]+__[a-z0-9_]+)`', bullets[0]))


class TestWatcherTier1BulletMatchesGrant:
    """The Tier-1 bullet names exactly the granted mutating MCP tools.

    The bullet ends "Nothing else mutates state", so a granted mutating tool
    it omits is one the rotation is told never to use, and a tool it names
    but the grant lacks is permission-denied.
    """

    def test_tier1_bullet_is_parseable(self) -> None:
        assert _tier1_mcp_tools(_watcher_skill_text()), (
            f'the {_TIER1_BULLET!r} line names no backticked mcp__ tools'
        )

    def test_tier1_bullet_matches_granted_mutating_tools(self) -> None:
        declared = _tier1_mcp_tools(_watcher_skill_text())
        granted = {
            tool for tool in _WATCHER_ALLOWED_TOOLS if tool.startswith('mcp__')
        } - _READ_ONLY_GRANTED_MCP_TOOLS
        assert granted == declared, (
            'harness.py::_WATCHER_ALLOWED_TOOLS and the SKILL.md Hard '
            'Constraints Tier-1 bullet must change in lockstep. '
            'Granted but forbidden to the agent by the Tier-1 bullet: '
            f'{sorted(granted - declared)}. '
            'Declared in the Tier-1 bullet but not granted: '
            f'{sorted(declared - granted)}. '
            'A newly granted READ tool belongs in _READ_ONLY_GRANTED_MCP_TOOLS.'
        )


# ---------------------------------------------------------------------------
# task 3726: the convert-to-tracked-work (file-and-resolve) disposition
# ---------------------------------------------------------------------------

_CONVERT_HEADING = '### Convert to tracked work (file-and-resolve)'
_CURATOR_ORIGIN_ROLES = ('fused-memory/task-curator', 'fused-memory/ticket-janitor')
_RESOLUTION_CLASS_LITERAL = r'resolution_class\s*=\s*["\']([a-z-]+)["\']'


def _convert_section() -> str:
    return _skill_section(_watcher_skill_text(), _CONVERT_HEADING)


class TestWatcherConvertToTrackedWork:
    """A work-shaped L1 is filed as a task and closed citing that task id.

    Pins only call shapes and structured tokens of the section: tool names,
    metadata keys, resolve_ticket status values and resolution classes.
    """

    def test_files_through_the_two_phase_api(self) -> None:
        code = '\n'.join(_fenced_code_blocks(_convert_section()))
        missing = [tool for tool in _FILING_PAIR if f'{tool}(' not in code]
        assert not missing, (
            'the Convert section must show submit_task (yields a ticket) then '
            'resolve_ticket (yields the task id the close cites) as calls in a '
            f'code block; missing: {missing}'
        )

    def test_submit_call_carries_the_r4_idempotency_keys(self) -> None:
        submit_blocks = [
            block
            for block in _fenced_code_blocks(_convert_section())
            if 'submit_task(' in block
        ]
        assert submit_blocks, 'the Convert section has no submit_task( code block'
        submit_code = '\n'.join(submit_blocks)
        missing = [
            key
            for key in ('escalation_id', 'suggestion_hash')
            if not re.search(rf'["\']{key}["\']\s*:', submit_code)
        ]
        assert not missing, (
            'the submit_task metadata must carry the R4 idempotency keys as '
            'dict keys — they are the interceptor\'s only dedupe handle on a '
            're-file (orchestrator/src/orchestrator/agents/roles.py::'
            f'submit_only_instructions); missing: {missing}'
        )

    def test_branches_on_every_resolve_ticket_status(self) -> None:
        resolve_code = '\n'.join(
            block
            for block in _fenced_code_blocks(_convert_section())
            if 'resolve_ticket(' in block
        )
        assert resolve_code, 'the Convert section has no resolve_ticket( code block'
        missing = [
            status
            for status in ('created', 'combined', 'failed', 'refused', 'awaiting_curation')
            if not re.search(rf'["\']{status}["\']', resolve_code)
        ]
        assert not missing, (
            'the resolve_ticket code block must branch on every status it can '
            'return, each as a quoted literal '
            '(fused-memory/src/fused_memory/server/tools.py::resolve_ticket); '
            '`refused` is terminal, carries no task_id and is never retried, '
            '`awaiting_curation` is parked and never re-submitted; '
            f'missing: {missing}'
        )

    def test_close_is_stamped_converted(self) -> None:
        classes = [
            cls
            for block in _fenced_code_blocks(_convert_section())
            if 'mcp__escalation__resolve_issue(' in block
            for cls in re.findall(_RESOLUTION_CLASS_LITERAL, block)
        ]
        assert classes and set(classes) == {'converted'}, (
            'a close citing a curator-created task is resolution_class '
            "'converted' (escalation/src/escalation/models.py::"
            f'RESOLUTION_CLASSES); found {classes}'
        )
        assert 'converted' in RESOLUTION_CLASSES

    def test_unconvertible_outcomes_promote(self) -> None:
        code = '\n'.join(_fenced_code_blocks(_convert_section()))
        assert 'mcp__escalation__promote_to_l2(' in code, (
            'a refused/failed filing, a submit error or a pin-refused close '
            'must end in a promote_to_l2 call, never a park'
        )

    def test_curator_origin_records_are_never_refiled(self) -> None:
        section = _convert_section()
        missing = [role for role in _CURATOR_ORIGIN_ROLES if role not in section]
        assert not missing, (
            'the Convert section must exclude curator-origin records by '
            'agent_role: re-filing through the curator that produced them '
            f'loops watcher -> curator -> watcher; missing: {missing}'
        )

    def test_every_resolution_class_in_the_skill_is_server_vocabulary(self) -> None:
        classes = {
            cls
            for block in _fenced_code_blocks(_watcher_skill_text())
            for cls in re.findall(_RESOLUTION_CLASS_LITERAL, block)
        }
        assert classes, 'found no resolution_class literals in SKILL.md code blocks'
        unknown = sorted(classes - RESOLUTION_CLASSES)
        assert not unknown, (
            'escalation/src/escalation/server.py::resolve_issue rejects a '
            'resolution_class outside escalation.models.RESOLUTION_CLASSES, '
            f'so these templates fail at runtime: {unknown}'
        )


# ---------------------------------------------------------------------------
# task 3726: cleanup_needed files the cleanup instead of claiming tracking
# ---------------------------------------------------------------------------

_CLEANUP_HEADING = '#### `cleanup_needed`'


class TestWatcherCleanupNeededFilesWork:
    """The cleanup_needed handler files through the Convert disposition.

    Its old close claimed the cleanup was "tracked in digest", but no
    component reads the rotation's digest, so nothing tracked it.
    """

    def test_cleanup_routes_through_the_convert_disposition(self) -> None:
        section = _skill_section(_watcher_skill_text(), _CLEANUP_HEADING)
        assert '](#convert-to-tracked-work-file-and-resolve)' in section, (
            'the cleanup_needed handler must link the Convert to tracked work '
            'section, the one home of the submit/resolve filing procedure'
        )

    def test_cleanup_close_is_stamped_converted(self) -> None:
        section = _skill_section(_watcher_skill_text(), _CLEANUP_HEADING)
        classes = [
            cls
            for block in _fenced_code_blocks(section)
            if 'resolve_issue(' in block
            for cls in re.findall(_RESOLUTION_CLASS_LITERAL, block)
        ]
        assert classes and set(classes) == {'converted'}, (
            'a cleanup_needed close cites the task filed for the cleanup, so '
            f"it is resolution_class 'converted'; found {classes}"
        )


# ---------------------------------------------------------------------------
# task 3726: every L1 in work_batch ends resolved, filed-and-resolved or promoted
# ---------------------------------------------------------------------------

_TERMINAL_HEADING = '### Terminal dispositions — never park'
_GRACEFUL_DEGRADATION_HEADING = '## Graceful Degradation'


class TestWatcherTerminalDispositions:
    """The L1 decision tree is total: three named exits, no park.

    A park (e.g. esc-5665-2's invented "hold for a 3rd occurrence") is the
    hole a missing exit leaves; the section names the three tools that
    close it.
    """

    def test_names_the_three_terminal_dispositions(self) -> None:
        section = _skill_section(_watcher_skill_text(), _TERMINAL_HEADING)
        missing = [
            tool
            for tool in ('resolve_issue', 'submit_task', 'promote_to_l2')
            if tool not in section
        ]
        assert not missing, (
            'the terminal-dispositions section must name resolve it '
            '(resolve_issue), file-and-resolve it (submit_task) and promote it '
            f'(promote_to_l2); missing: {missing}'
        )

    def test_graceful_degradation_covers_the_filing_pair(self) -> None:
        section = _skill_section(_watcher_skill_text(), _GRACEFUL_DEGRADATION_HEADING)
        missing = [tool for tool in _FILING_PAIR if tool not in section]
        assert not missing, (
            'Graceful Degradation must feature-detect the filing pair like '
            'promote_to_l2, so the skill is safe to load before orchestrators '
            f'restart onto the new allowlist; missing: {missing}'
        )


# ---------------------------------------------------------------------------
# task 3726: the remaining explicit park sites end in a terminal disposition
# ---------------------------------------------------------------------------

_DECLARED_PINS_HEADING = '### Declared pins: a close can be REFUSED (`declared_pin_refused`)'
_CURATOR_RUNG_HEADING = '#### Curator-origin records — promote, never re-file'


class TestWatcherNoParkingSites:
    """Sites that used to park a record, or report it to the unread digest."""

    def test_candidate_pin_is_promoted(self) -> None:
        section = _skill_section(_watcher_skill_text(), _DECLARED_PINS_HEADING)
        assert 'promote_to_l2' in section, (
            'a candidate pin (load-bearing, no pin_declared_by) must be '
            'promoted: promotion is the only channel by which a human learns '
            'to run declare_pin, and no component reads the digest'
        )

    def test_curator_origin_rung_promotes_and_never_refiles(self) -> None:
        section = _skill_section(_watcher_skill_text(), _CURATOR_RUNG_HEADING)
        code = '\n'.join(_fenced_code_blocks(section))
        assert 'mcp__escalation__promote_to_l2(' in code, (
            'the curator-origin rung must end in a promote_to_l2 call'
        )
        assert 'submit_task(' not in code, (
            'the curator-origin rung must never file through the curator that '
            'produced the record: that loops watcher -> curator -> watcher'
        )
        missing = [role for role in _CURATOR_ORIGIN_ROLES if role not in section]
        assert not missing, (
            'the rung discriminates on producer agent_role '
            '(curator_escalator.py::_curator_escalation, ticket_janitor.py); '
            f'missing: {missing}'
        )


# ---------------------------------------------------------------------------
# task 3726: every per-category routing handler ends in a terminal disposition
# ---------------------------------------------------------------------------

_ROUTING_TABLE_HEADING = '## Per-Category Routing Table'
_REVIEW_SUGGESTIONS_HEADING = '#### `review_suggestions`'
_TERMINAL_CALLS = ('mcp__escalation__resolve_issue(', 'mcp__escalation__promote_to_l2(')
_TERMINAL_LINKS = ('](#convert-to-tracked-work-file-and-resolve)', '](#promote-to-l2)')


def _handler_headings(section: str) -> list[str]:
    headings = []
    in_fence = False
    for line in section.splitlines():
        if line.lstrip().startswith('```'):
            in_fence = not in_fence
        elif not in_fence and line.startswith('#### '):
            headings.append(line)
    return headings


def _ends_in_terminal_disposition(handler: str) -> bool:
    code = '\n'.join(_fenced_code_blocks(handler))
    return any(call in code for call in _TERMINAL_CALLS) or any(
        link in handler for link in _TERMINAL_LINKS
    )


class TestWatcherRoutingHandlersAreTerminal:
    """Every `####` routing handler shows a terminal call or links one.

    A terminal call is a fenced resolve_issue/promote_to_l2 call; a terminal
    link points at the Convert or Promote section. A tool named only in prose
    does not count: a handler can name resolve_issue to forbid it.

    A link counts wherever it sits, prose included, so a handler that links
    Promote to L2 only to forbid promoting would pass. Telling an instruction
    from a mention would mean parsing prose, which these tests do not do.
    """

    def test_every_routing_handler_ends_in_a_terminal_disposition(self) -> None:
        text = _watcher_skill_text()
        headings = _handler_headings(_skill_section(text, _ROUTING_TABLE_HEADING))
        assert headings, f'found no #### handlers under {_ROUTING_TABLE_HEADING!r}'
        parks = [
            heading
            for heading in headings
            if not _ends_in_terminal_disposition(_skill_section(text, heading))
        ]
        assert not parks, (
            'these routing handlers have no fenced resolve_issue/promote_to_l2 '
            'call and no link to Convert to tracked work or Promote to L2, so '
            'each is a park that Harness._watcher_has_actionable_l1 re-arms on '
            f'every poll: {parks}'
        )

    def test_review_suggestions_are_filed_not_skipped(self) -> None:
        section = _skill_section(_watcher_skill_text(), _REVIEW_SUGGESTIONS_HEADING)
        assert '](#convert-to-tracked-work-file-and-resolve)' in section, (
            'a review_suggestions record exists only because '
            'TaskWorkflow._route_review_suggestions_to_curator had no curator '
            'transport, so the curator never received the suggestions; filing '
            'them through Convert to tracked work completes that route'
        )


# ---------------------------------------------------------------------------
# task 2629 step-3: _watcher_has_actionable_l1 — empty-queue rotation precheck
# ---------------------------------------------------------------------------

def _submit_sample_l2(
    queue: EscalationQueue,
    task_id: str = 'task-cluster',
    *,
    members: list[str] | None = None,
) -> str:
    """Submit a minimal pending L2 escalation (cluster) and return its id."""
    from escalation.models import Escalation
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='escalation-watcher-auto',
        severity='urgent',
        category='infra_issue',
        summary='sample L2 cluster for actionable-L1 precheck test',
        level=2,
        members=members or [],
    )
    queue.submit(esc)
    return esc.id


def _submit_triaged_l1(
    queue: EscalationQueue,
    task_id: str,
    *,
    triaged_at: str,
    updated_at: str | None = None,
    category: str = 'infra_issue',
) -> str:
    """Submit a pending L1 carrying an explicit triage stamp and return its id."""
    from escalation.models import Escalation
    esc = Escalation(
        id=queue.make_id(task_id),
        task_id=task_id,
        agent_role='test-agent',
        severity='blocking',
        category=category,
        summary='sample triaged L1 for actionable-L1 precheck test',
        level=1,
        triaged_at=triaged_at,
        triage_note='left pending on purpose',
        updated_at=updated_at,
    )
    queue.submit(esc)
    return esc.id


def _stamped_triaged_at(queue: EscalationQueue, escalation_id: str) -> datetime:
    stamped = queue.get(escalation_id)
    assert stamped is not None and stamped.triaged_at
    return datetime.fromisoformat(stamped.triaged_at)


_TRIAGED_AT = datetime(2026, 12, 2, 10, 4, 40, tzinfo=UTC)


class TestWatcherHasActionableL1:
    """Harness._watcher_has_actionable_l1() — pre-boot empty-queue precheck.

    The rule it applies is escalation/src/escalation/actionable_l1.py::actionable_l1s;
    TestLaunchCheckAndWaitAgree pins it scenario by scenario.  These tests pin
    what the precheck adds around the rule: it fails OPEN (returns True)
    whenever the escalation queue is unset or unreadable, or the precheck
    itself fails — a precheck bug must never silently drop L1 handling — and
    it logs the L1s it launched for.
    """

    def test_queue_none_fails_open_true(self, tmp_path: Path) -> None:
        """_escalation_queue is None (unset) — fail open, launch anyway."""
        h, _queue = _make_harness_with_queue(tmp_path)
        h._escalation_queue = None
        assert h._watcher_has_actionable_l1() is True

    def test_get_pending_raises_fails_open_true(self, tmp_path: Path) -> None:
        """get_pending() raising — fail open, launch anyway."""
        h, queue = _make_harness_with_queue(tmp_path)
        with patch.object(queue, 'get_pending', side_effect=RuntimeError('boom')):
            assert h._watcher_has_actionable_l1() is True

    def test_wall_clock_raising_fails_open_true(self, tmp_path: Path) -> None:
        """A failing clock must not hide the only L1 — fail open, launch anyway."""
        h, queue = _make_harness_with_queue(tmp_path)
        _submit_triaged_l1(queue, 'task-acked', triaged_at=_TRIAGED_AT.isoformat())

        def broken_clock() -> datetime:
            raise RuntimeError('clock unavailable')

        assert h._watcher_has_actionable_l1(wall_clock=broken_clock) is True

    def test_actionable_launch_logs_the_l1_ids(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Each launch names the L1s it was launched for, and only those."""
        h, queue = _make_harness_with_queue(tmp_path)
        acked_id = _submit_triaged_l1(
            queue, 'task-acked', triaged_at=_TRIAGED_AT.isoformat(),
        )
        fresh_id = _submit_sample_l1(queue, 'task-fresh-l1')
        with caplog.at_level(logging.INFO, logger='orchestrator.harness'):
            assert h._watcher_has_actionable_l1(
                wall_clock=lambda: _TRIAGED_AT + timedelta(hours=1),
            ) is True
        messages = [r.getMessage() for r in caplog.records]
        assert any(fresh_id in m for m in messages), messages
        assert not any(acked_id in m for m in messages), messages


class _NeverRead:
    """An event source a timeout=0 watch() must never read: it returns after its scan."""

    def read(self, timeout: int | None = None) -> list:
        raise AssertionError(f'watch() read its event source (timeout={timeout!r})')


def _scene_empty(queue: EscalationQueue) -> datetime:
    return _TRIAGED_AT


def _scene_one_untriaged_l1(queue: EscalationQueue) -> datetime:
    _submit_sample_l1(queue)
    return _TRIAGED_AT


def _scene_only_promoted_l1(queue: EscalationQueue) -> datetime:
    """Promoted member L1s stay pending at level 1 (SKILL.md), so a naive
    level-and-status check would relaunch while any L2 has unresolved members."""
    l1_id = _submit_sample_l1(queue, 'task-promoted')
    _submit_sample_l2(queue, 'task-promoted-cluster', members=[l1_id])
    return _TRIAGED_AT


def _scene_promoted_and_unpromoted(queue: EscalationQueue) -> datetime:
    promoted_id = _submit_sample_l1(queue, 'task-promoted')
    _submit_sample_l1(queue, 'task-unpromoted')
    _submit_sample_l2(queue, 'task-promoted-cluster', members=[promoted_id])
    return _TRIAGED_AT


def _scene_member_missed_by_resolved_l2_cascade(queue: EscalationQueue) -> datetime:
    """The rotation's drain closes such a stranded member (SKILL.md "Draining
    pending escalations"), so launching for it is how it leaves the queue."""
    l1_id = _submit_sample_l1(queue, 'task-stranded')
    l2_id = _submit_sample_l2(queue, 'task-stranded', members=[l1_id])
    resolve = EscalationQueue.resolve

    def resolve_missing_the_member(
        self: EscalationQueue, escalation_id: str, *args, **kwargs,
    ):
        if escalation_id == l1_id:
            raise OSError('simulated cascade failure')
        return resolve(self, escalation_id, *args, **kwargs)

    with patch.object(EscalationQueue, 'resolve', resolve_missing_the_member):
        queue.resolve(l2_id, 'human answered the cluster', resolution_class='actionable')

    l2, l1 = queue.get(l2_id), queue.get(l1_id)
    assert l2 is not None and l2.status == 'resolved'
    assert l1 is not None and l1.status == 'pending'
    return _TRIAGED_AT


def _scene_only_l0(queue: EscalationQueue) -> datetime:
    """L0->L1 promotion is owned by _reap_orphan_l0_escalations, not a rotation."""
    from escalation.models import Escalation
    queue.submit(Escalation(
        id=queue.make_id('task-l0'),
        task_id='task-l0',
        agent_role='test-agent',
        severity='blocking',
        category='infra_issue',
        summary='sample L0 for actionable-L1 precheck test',
        level=0,
    ))
    return _TRIAGED_AT


def _scene_only_pending_l2(queue: EscalationQueue) -> datetime:
    """The steady state the precheck exists for: an L2 whose members were
    resolved individually, and no pending L1 of its own."""
    _submit_sample_l2(queue, 'task-l2-only-cluster', members=['task-already-resolved-1'])
    return _TRIAGED_AT


def _scene_triaged_unchanged(queue: EscalationQueue) -> datetime:
    """A rotation stamped the L1 and left it pending; nothing changed since."""
    l1_id = _submit_sample_l1(queue, 'task-acked')
    queue.stamp_triage(l1_id, triage_note='held by another record')
    return _stamped_triaged_at(queue, l1_id)


def _scene_veto_streak_sentinel_beside_unrelated_l2(queue: EscalationQueue) -> datetime:
    """The 2026-12-02 scoping-intake shape: the stamped veto-streak alarm is
    held by an L2 whose members name a different L1."""
    covered_id = _submit_sample_l1(queue, '1130')
    _submit_sample_l2(queue, '1130', members=[covered_id])
    _submit_triaged_l1(
        queue,
        '__recovery_veto_streak__1130',
        triaged_at=_TRIAGED_AT.isoformat(),
        category='risk_identified',
    )
    return _TRIAGED_AT


def _scene_triaged_then_amended(queue: EscalationQueue) -> datetime:
    l1_id = _submit_sample_l1(queue, 'task-reframed')
    queue.stamp_triage(l1_id, triage_note='left pending on purpose')
    triaged = _stamped_triaged_at(queue, l1_id)
    queue.amend(l1_id, summary='reframed')
    amended = queue.get(l1_id)
    assert amended is not None and amended.updated_at
    assert datetime.fromisoformat(amended.updated_at) > triaged
    return triaged


def _scene_triaged_stamp_stale(queue: EscalationQueue) -> datetime:
    _submit_triaged_l1(queue, 'task-stale-ack', triaged_at=_TRIAGED_AT.isoformat())
    return _TRIAGED_AT


def _scene_untriaged_beside_triaged(queue: EscalationQueue) -> datetime:
    _submit_triaged_l1(queue, 'task-acked', triaged_at=_TRIAGED_AT.isoformat())
    _submit_sample_l1(queue, 'task-fresh-l1')
    return _TRIAGED_AT


class TestLaunchCheckAndWaitAgree:
    """The launch check and the rotation's --level 1 wait apply one rule.

    Each scene is built on a real EscalationQueue, then both readers judge it
    at the same virtual wall-clock instant: Harness._watcher_has_actionable_l1
    (via queue.get_pending) and escalation.watcher.watch(level=1) (off the
    queue dir on disk).  When the wait fires, it must fire on a record the
    launch check counts, not a covered or stamped one beside it.  With
    timeout=0 the wait returns right after its initial scan, so no event
    source is read.
    """

    @pytest.mark.parametrize(
        ('scene', 'offset', 'expected'),
        [
            pytest.param(_scene_empty, timedelta(hours=1), False, id='empty-queue'),
            pytest.param(_scene_one_untriaged_l1, timedelta(hours=1), True, id='one-untriaged-l1'),
            pytest.param(_scene_only_promoted_l1, timedelta(hours=1), False, id='only-promoted-l1'),
            pytest.param(
                _scene_promoted_and_unpromoted, timedelta(hours=1), True,
                id='promoted-plus-unpromoted',
            ),
            pytest.param(
                _scene_member_missed_by_resolved_l2_cascade, timedelta(hours=1), True,
                id='member-missed-by-resolved-l2-cascade',
            ),
            pytest.param(_scene_only_l0, timedelta(hours=1), False, id='only-l0'),
            pytest.param(_scene_only_pending_l2, timedelta(hours=1), False, id='only-pending-l2'),
            pytest.param(
                _scene_triaged_unchanged, timedelta(hours=1), False,
                id='triaged-unchanged-fresh',
            ),
            pytest.param(
                _scene_veto_streak_sentinel_beside_unrelated_l2, timedelta(hours=1), False,
                id='veto-streak-sentinel-beside-unrelated-l2',
            ),
            pytest.param(
                _scene_triaged_then_amended, timedelta(minutes=1), True,
                id='triaged-then-amended',
            ),
            pytest.param(
                _scene_triaged_stamp_stale, TRIAGE_ACK_STALENESS + timedelta(seconds=1), True,
                id='triaged-stamp-stale',
            ),
            pytest.param(
                _scene_untriaged_beside_triaged, timedelta(hours=1), True,
                id='untriaged-beside-triaged',
            ),
        ],
    )
    def test_both_readers_reach_the_expected_verdict(
        self,
        tmp_path: Path,
        scene: Callable[[EscalationQueue], datetime],
        offset: timedelta,
        expected: bool,
    ) -> None:
        h, queue = _make_harness_with_queue(tmp_path)
        anchor = scene(queue)

        def clock() -> datetime:
            return anchor + offset

        launch = h._watcher_has_actionable_l1(wall_clock=clock)
        fired = watcher.watch(
            queue.queue_dir,
            _NeverRead(),
            task_id=None,
            level=1,
            timeout=0,
            current_excludes=lambda: frozenset(),
            clock=time.monotonic,
            wall_clock=clock,
        )

        actionable_ids = {esc.id for esc in actionable_l1s(queue.get_pending(), now=clock())}

        assert launch is expected
        assert (fired is not None) is expected
        assert fired is None or fired.id in actionable_ids


# ---------------------------------------------------------------------------
# task 2629 step-5: _watcher_supervisor_loop consults the empty-queue precheck
# ---------------------------------------------------------------------------

async def _run_one_drained_supervisor_iteration(h: Harness) -> tuple[AsyncMock, list[float]]:
    """Drive one supervisor iteration that ends at the empty-queue poll sleep.

    Returns the rotation spy and the recorded sleep durations; the fake sleep
    raises CancelledError so the loop stops after its first poll.
    """
    sleep_durations: list[float] = []
    rotation_spy = AsyncMock()

    async def fake_sleep(duration: float) -> None:
        sleep_durations.append(duration)
        raise asyncio.CancelledError()

    with (
        patch.object(h, '_run_watcher_rotation', rotation_spy),
        patch('orchestrator.harness.asyncio.sleep', fake_sleep),
        pytest.raises(asyncio.CancelledError),
    ):
        await h._watcher_supervisor_loop()
    return rotation_spy, sleep_durations


class TestWatcherSupervisorLoopEmptyQueueSkip:
    """_watcher_supervisor_loop skips the rotation launch when the L1 queue
    has no actionable work, and launches normally otherwise.
    """

    @pytest.mark.asyncio
    async def test_skip_when_empty_queue(self, tmp_path: Path) -> None:
        """Empty queue (no L1s at all) -> rotation is never launched;
        the loop sleeps watcher_empty_queue_poll_secs and re-checks.
        """
        h, _queue = _make_loop_harness_with_queue(tmp_path)

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs], (
            f'Expected exactly one recorded sleep of watcher_empty_queue_poll_secs '
            f'({h.config.watcher_empty_queue_poll_secs}); got {sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_skip_when_empty_queue_resolves_stale_outage_l2(self, tmp_path: Path) -> None:
        """Empty L1 queue with a stale outage L2 open -> the skip path both
        skips the rotation launch AND resolves the outage L2.

        With no scheduler pause holding, reaching the empty-queue skip branch
        evidences that the supervisor loop is alive and the queue is readable
        (the precheck fails open on a None/erroring queue), so a stale L2
        must not linger as a false alarm just because the L1 queue happens to
        be drained. The resolution records DRAINED_QUEUE as that evidence.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)

        # Pre-file the outage L2; leave the L1 queue EMPTY (no _submit_sample_l1
        # call) so _watcher_has_actionable_l1() returns False and the loop
        # takes the empty-queue skip path.
        h._file_watcher_outage_l2('watcher_crashloop')
        pending_before = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_before) == 1, 'Pre-condition: outage L2 must be filed before loop runs'
        l2_id = pending_before[0].id

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs], (
            f'Expected exactly one recorded sleep of watcher_empty_queue_poll_secs '
            f'({h.config.watcher_empty_queue_poll_secs}); got {sleep_durations}'
        )

        pending_after = [
            e for e in queue.get_pending()
            if e.level == 2 and e.root_cause == h._WATCHER_OUTAGE_ROOT_CAUSE
        ]
        assert len(pending_after) == 0, (
            f'Expected the stale outage L2 to be resolved on the empty-queue skip path; '
            f'still pending: {pending_after}'
        )
        resolved = queue.get(l2_id)
        assert resolved is not None
        assert resolved.resolution == WatcherRecoveryEvidence.DRAINED_QUEUE

    @pytest.mark.asyncio
    async def test_skip_when_only_l1_is_triaged_and_unchanged(self, tmp_path: Path) -> None:
        """The only pending L1 carries a fresh, unchanged triage stamp ->
        no rotation launch; the loop takes the empty-queue poll sleep.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)
        l1_id = _submit_sample_l1(queue, 'task-acked')
        queue.stamp_triage(l1_id, triage_note='left pending on purpose')

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs], (
            f'Expected exactly one recorded sleep of watcher_empty_queue_poll_secs '
            f'({h.config.watcher_empty_queue_poll_secs}); got {sleep_durations}'
        )

    @pytest.mark.asyncio
    async def test_launch_when_actionable_l1_present(self, tmp_path: Path) -> None:
        """An actionable pending L1 -> the rotation IS launched normally
        (precheck must not block real work from being picked up).
        """
        from shared.cli_invoke import AgentResult

        h, queue = _make_loop_harness_with_queue(tmp_path)
        _submit_sample_l1(queue)
        min_secs = h.config.watcher_misconfigured_min_rotation_secs

        rotation_calls = 0
        sleep_durations: list[float] = []
        timestamps = _build_monotonic_timestamps([min_secs + 1.0])
        monotonic_sequence = iter(timestamps)

        def fake_monotonic() -> float:
            return next(monotonic_sequence)

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            if rotation_calls > 1:
                raise asyncio.CancelledError()
            return AgentResult(success=True, output='', timed_out=False)

        async def recording_sleep(duration: float) -> None:
            sleep_durations.append(duration)

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', recording_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert rotation_calls >= 1, (
            'Expected _run_watcher_rotation to be invoked when an actionable L1 is pending'
        )
        assert sleep_durations == [h.config.watcher_subprocess_restart_backoff_secs], (
            f'Expected the healthy-clean restart-backoff sleep (proving the rotation '
            f'actually ran, not the empty-queue skip path); got {sleep_durations}'
        )


# ---------------------------------------------------------------------------
# task 5315: no recovery evidence clears the outage L2 while a pause holds
# ---------------------------------------------------------------------------

def _pending_outage_l2_id(h: Harness, queue: EscalationQueue) -> str:
    l2_id = queue.find_pending_l2_by_root_cause(h._WATCHER_OUTAGE_ROOT_CAUSE)
    assert l2_id is not None, 'Pre-condition: an outage L2 must be pending'
    return l2_id


class TestWatcherOutageL2HeldOpenWhileSchedulerPaused:
    """While the scheduler holds a pause, neither a drained precheck nor a
    healthy rotation resolves the shared watcher-outage L2; after a resume
    the next drained poll does.
    """

    @pytest.mark.asyncio
    async def test_cost_ceiling_pause_with_drained_queue_keeps_outage_l2_open(
        self, tmp_path: Path,
    ) -> None:
        """The real watcher cost trip, then a drained precheck, leaves the L2 open.

        _enforce_cost_ceilings pauses with COST_CEILING and files both the
        scheduler-pause L1 and the outage L2. Promoting that L1 into a cluster
        drains the actionable queue, which is the state in which the precheck
        used to mark the L2 'watcher recovered' while the hold still stood,
        and _enforce_cost_ceilings' paused early return never re-files it.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)
        h._run_store = None
        h.event_store = None
        cost_store = MagicMock()
        cost_store.cost_totals_in_window = AsyncMock(
            return_value=(0.0, h.config.watcher_daily_cost_ceiling_usd + 1.0),
        )
        h.cost_store = cost_store

        await h._enforce_cost_ceilings()

        pause_l1_ids = [e.id for e in queue.get_pending() if e.level == 1]
        assert len(pause_l1_ids) == 1, f'Expected the one scheduler-pause L1; got {pause_l1_ids}'
        _submit_sample_l2(queue, 'task-pause-cluster', members=pause_l1_ids)

        assert h._watcher_has_actionable_l1() is False
        assert h.scheduler.is_paused
        assert h.scheduler.pause_class is PauseClass.COST_CEILING
        l2_id = _pending_outage_l2_id(h, queue)

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs]
        held = queue.get(l2_id)
        assert held is not None
        assert held.status == 'pending'
        assert held.resolution is None
        assert h.scheduler.is_paused

    @pytest.mark.asyncio
    async def test_healthy_rotation_during_cost_ceiling_pause_keeps_outage_l2_open(
        self, tmp_path: Path,
    ) -> None:
        """Rotations keep running during a cost-ceiling hold; a healthy one
        must not mark the outage L2 recovered while the hold stands.
        """
        h, queue = _make_loop_harness_with_queue(tmp_path)
        min_secs = 30.0
        h.config = h.config.model_copy(update={'watcher_misconfigured_min_rotation_secs': min_secs})
        h.scheduler.pause('cost_ceiling_watcher_exceeded', PauseClass.COST_CEILING)
        h._file_watcher_outage_l2('cost_ceiling_watcher_exceeded')
        _submit_sample_l1(queue)
        l2_id = _pending_outage_l2_id(h, queue)

        sleep_durations = await _run_supervisor_with_rotation_durations(h, [min_secs + 1.0])

        assert sleep_durations == [h.config.watcher_subprocess_restart_backoff_secs], (
            f'Expected the healthy-clean restart-backoff sleep (proving the rotation '
            f'ran its full course); got {sleep_durations}'
        )
        held = queue.get(l2_id)
        assert held is not None
        assert held.status == 'pending'
        assert held.resolution is None

    @pytest.mark.parametrize('evidence', list(WatcherRecoveryEvidence))
    @pytest.mark.parametrize(
        'pause_class', [c for c in PauseClass if PAUSE_POLICY[c].may_halt],
    )
    def test_no_evidence_clears_outage_l2_under_any_pause(
        self,
        tmp_path: Path,
        pause_class: PauseClass,
        evidence: WatcherRecoveryEvidence,
    ) -> None:
        """The gate is uniform: any pause class blocks every evidence kind."""
        h, queue = _make_harness_with_queue(tmp_path)
        h.scheduler.pause('held', pause_class)
        h._file_watcher_outage_l2('watcher_crashloop')
        l2_id = _pending_outage_l2_id(h, queue)

        h._resolve_watcher_outage_l2(evidence)

        held = queue.get(l2_id)
        assert held is not None
        assert held.status == 'pending'
        assert held.resolution is None

    @pytest.mark.asyncio
    async def test_drained_poll_after_resume_resolves_with_drained_evidence(
        self, tmp_path: Path,
    ) -> None:
        """Once a human resumes, the next drained poll clears the held L2."""
        h, queue = _make_loop_harness_with_queue(tmp_path)
        h.scheduler.pause('cost_ceiling_watcher_exceeded', PauseClass.COST_CEILING)
        h._file_watcher_outage_l2('cost_ceiling_watcher_exceeded')
        l2_id = _pending_outage_l2_id(h, queue)
        h.scheduler.resume()

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs]
        resolved = queue.get(l2_id)
        assert resolved is not None
        assert resolved.status == 'resolved'
        assert resolved.resolution == WatcherRecoveryEvidence.DRAINED_QUEUE


# ---------------------------------------------------------------------------
# task 4559 step-17: the empty-queue precheck must not skip digest re-evaluation
# ---------------------------------------------------------------------------

class TestDigestRunsRegardlessOfEmptyQueuePrecheck:
    """The digest check must run on EVERY supervisor iteration, not only after
    a rotation.

    Evidence (task 4559): zero digests fired in BOTH 2026 paused windows.  The
    EWA breaker halts fleet-wide dispatch, the L1 queue then drains, the
    empty-queue precheck starts returning False, and its ``continue``
    (harness.py:12354) returns to the loop top — skipping the SOLE
    ``_maybe_write_digest`` call site (harness.py:12382).  The EWA therefore
    can never be re-evaluated while the fleet is paused, so the breaker can
    never observe its own recovery: a dead end.  The task-2629 comment at
    harness.py:12334 claims the bypass "does not touch ``_maybe_write_digest``"
    — that claim is false today, and this suite is what makes it true.

    RED today for the empty-queue case; the rotation case is a regression
    guard so the hoist cannot silently drop the original call.
    """

    @pytest.mark.asyncio
    async def test_digest_runs_even_when_l1_queue_is_empty(self, tmp_path: Path) -> None:
        """Precheck returns False (drained queue) -> the digest STILL runs.

        This is the paused-and-drained steady state of both outages: no
        rotation launches, so under today's code the digest never runs and
        the tripped EWA is frozen forever.
        """
        h, _queue = _make_loop_harness_with_queue(tmp_path)
        h._watcher_has_actionable_l1 = lambda: False  # type: ignore[method-assign]

        digest_spy = AsyncMock()
        h._maybe_write_digest = digest_spy  # type: ignore[method-assign]

        rotation_spy, sleep_durations = await _run_one_drained_supervisor_iteration(h)

        rotation_spy.assert_not_called()
        assert sleep_durations == [h.config.watcher_empty_queue_poll_secs], (
            f'Expected the empty-queue bypass path (one sleep of '
            f'watcher_empty_queue_poll_secs={h.config.watcher_empty_queue_poll_secs}); '
            f'got {sleep_durations}'
        )
        assert digest_spy.await_count == 1, (
            f'Expected _maybe_write_digest to be awaited exactly once on the '
            f'empty-queue bypass iteration (otherwise a paused, drained fleet can '
            f'never re-evaluate the EWA that paused it); await_count='
            f'{digest_spy.await_count}'
        )

    @pytest.mark.asyncio
    async def test_digest_still_runs_on_the_rotation_path(self, tmp_path: Path) -> None:
        """Precheck returns True -> the digest still runs exactly once per
        iteration (regression guard: the hoist must MOVE the call site, not
        drop it).
        """
        from shared.cli_invoke import AgentResult

        h, queue = _make_loop_harness_with_queue(tmp_path)
        _submit_sample_l1(queue)
        min_secs = h.config.watcher_misconfigured_min_rotation_secs

        digest_spy = AsyncMock()
        h._maybe_write_digest = digest_spy  # type: ignore[method-assign]

        # One full healthy-clean iteration; the loop is broken at the
        # restart-backoff sleep so exactly one iteration body executes
        # regardless of where in that body the digest call sits.
        monotonic_sequence = iter(
            _build_monotonic_timestamps([min_secs + 1.0], expect_cancelled=False)
        )

        def fake_monotonic() -> float:
            return next(monotonic_sequence)

        rotation_calls = 0

        async def fake_rotation() -> AgentResult:
            nonlocal rotation_calls
            rotation_calls += 1
            return AgentResult(success=True, output='', timed_out=False)

        sleep_durations: list[float] = []

        async def recording_sleep(duration: float) -> None:
            sleep_durations.append(duration)
            raise asyncio.CancelledError()

        h._run_watcher_rotation = fake_rotation  # type: ignore[method-assign]

        with (
            patch('orchestrator.harness.asyncio.sleep', recording_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await h._watcher_supervisor_loop(clock=fake_monotonic)

        assert rotation_calls == 1, (
            f'Expected exactly one rotation on the actionable-L1 path; got {rotation_calls}'
        )
        assert sleep_durations == [h.config.watcher_subprocess_restart_backoff_secs], (
            f'Expected the healthy-clean restart-backoff sleep (proving the rotation '
            f'actually ran, not the empty-queue skip path); got {sleep_durations}'
        )
        assert digest_spy.await_count == 1, (
            f'Expected _maybe_write_digest to be awaited exactly once per supervisor '
            f'iteration on the rotation path; await_count={digest_spy.await_count}'
        )
