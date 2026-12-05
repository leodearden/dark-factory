"""The harness hands one bound cold-fallback reporter to its GitOps (task 11488).

A fallback in production must reach the project's escalation queue and event
store, never only a log line: Leo's 2026-11-23 ruling has every cold build a
verify fell back to escalate for investigation.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from _cold_fallback_fixtures import cold_fallback_events
from _escalation_server_capture import create_server_kwargs
from _git_fixtures import seed_repo
from escalation.queue import EscalationQueue
from shared.project_layout import escalation_queue_dir

from orchestrator.cold_fallback import ColdFallbackSite, ShortfallReason, cold_fallback_sentinel
from orchestrator.config import GitConfig
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness

pytestmark = pytest.mark.medium


def _build_harness(mock_orch_config) -> Harness:
    mock_orch_config.max_concurrent_tasks = 2
    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        return Harness(mock_orch_config)


@pytest.mark.asyncio
async def test_a_spec_lane_fallback_reaches_the_projects_queue_and_events(
    mock_orch_config, tmp_path: Path,
) -> None:
    repo = seed_repo(tmp_path / 'repo')
    mock_orch_config.project_root = repo
    mock_orch_config.git = GitConfig(
        main_branch='main', branch_prefix='task/', remote='origin',
        worktree_dir='.worktrees', push_after_advance=False,
        merge_spec_warm_lane_pool=True,
    )
    mock_orch_config.fused_memory.project_id = 'cold-proj'
    mock_orch_config.escalation.host = '127.0.0.1'
    mock_orch_config.escalation.port = 0
    harness = _build_harness(mock_orch_config)
    harness.review_checkpoint = None
    events_db = tmp_path / 'runs.db'
    harness.event_store = EventStore(events_db, 'run-t')
    await create_server_kwargs(harness)

    _, warm = await harness.git_ops.acquire_spec_lane(await harness.git_ops.get_main_sha())

    assert warm is False
    queue = EscalationQueue(escalation_queue_dir(repo))
    [record] = queue.get_by_task(
        cold_fallback_sentinel(ColdFallbackSite.SPEC_LANE, ShortfallReason.SEED_FAILED),
        status='pending', level=1,
    )
    assert 'cold-proj' in record.detail
    assert len(cold_fallback_events(events_db)) == 1
