"""Minimal instances of orchestrator call sites that run through the usage gate, each built around the gate a test drives it with.

Lives in a ``_``-prefixed module (the ``_orch_helpers.py`` pattern) so any test
file can import it without a ``conftest`` collision.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from _orch_helpers import _init_harness_state_for_test, pydantic_spec, stamp_stock_routing_config
from shared.usage_gate import UsageGate

from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness
from orchestrator.review_checkpoint import ReviewCheckpoint


def make_review_checkpoint(
    *,
    usage_gate: UsageGate | None = None,
    project_id: str = 'test-project',
    clock: Callable[[], float] = time.monotonic,
) -> ReviewCheckpoint:
    """A ReviewCheckpoint on a mocked config whose deep_reviewer route resolves."""
    config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    # Outside pytest's tmp_path: ReviewCheckpoint._run_review refuses any
    # /tmp/pytest root, and the tests that use this mock run_full_verification,
    # so the directory is never read.
    config.project_root = Path('/tmp')
    config.models.deep_reviewer = 'opus'
    config.max_turns.deep_reviewer = 50
    config.budgets.deep_reviewer = 10.0
    config.effort.deep_reviewer = 'max'
    config.backends.deep_reviewer = 'claude'
    config.fused_memory.project_id = project_id
    config.escalation.host = 'localhost'
    config.escalation.port = 9999
    stamp_stock_routing_config(config)
    mcp = MagicMock()
    mcp.mcp_config_json.return_value = {'mcpServers': {}}
    return ReviewCheckpoint(config, mcp=mcp, usage_gate=usage_gate, clock=clock)


def watcher_rotation_harness(tmp_path: Path, gate: UsageGate) -> Harness:
    """A Harness with just the state one ``_run_watcher_rotation`` reads, rooted at *tmp_path*."""
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    h.config = OrchestratorConfig(project_root=tmp_path)
    h._watcher_supervisor_task = None
    h._watcher_unclean_exits = deque()
    h.usage_gate = gate
    h.cost_store = MagicMock(save_invocation=AsyncMock())
    h._run_id = 'run-watcher-rotation'
    h.mcp = MagicMock()
    h.mcp.mcp_config_json.return_value = {'mcp': 'sentinel'}
    return h
