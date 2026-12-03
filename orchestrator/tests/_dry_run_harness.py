"""A Harness whose ``run(dry_run=True)`` drives real startup and shutdown.

Imported by bare module name (``from _dry_run_harness import ...``), matching
the flat-test-helper convention of ``_startup_harness.py`` (orchestrator/tests/
has no ``__init__.py``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orchestrator.config import OrchestratorConfig
from orchestrator.harness import Harness

#: Startup steps that reach services the dry-run rig does not stand up.
_STUBBED_STARTUP_METHODS: tuple[str, ...] = (
    '_start_escalation_server',
    '_start_merge_worker',
    '_dismiss_stale_escalations',
    '_tag_task_modules',
    '_recover_crashed_tasks',
    '_reconcile_lane_checkouts',
    '_reconcile_stranded_in_progress',
    '_tag_prd_metadata',
)


def dry_run_harness(
    config: OrchestratorConfig | MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Harness:
    """Build a Harness whose ``await h.run(dry_run=True)`` runs startup and the
    shutdown finally for real over ``runs_db(config.project_root)``.

    The caller sets ``config.fused_memory.project_id``. The scheduler is a
    MagicMock with no tasks; override its methods to record call order.
    """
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

    for name in _STUBBED_STARTUP_METHODS:
        monkeypatch.setattr(h, name, AsyncMock())

    h.scheduler = MagicMock()
    h.scheduler.get_tasks = AsyncMock(return_value=[])
    h.scheduler.get_statuses = AsyncMock(return_value=({}, None))
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.flush_state_snapshot = AsyncMock()
    return h
