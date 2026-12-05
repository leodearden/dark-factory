"""Tests for orchestrator.dry_run_unblock module.

Covers: config defaults, proposal schema shape, happy path, conservative
risk_label default, agent-failure fallback, budget-exhausted fallback,
invocation_end event tagging, sha-stamping, and keep-last-N trim.
"""

from __future__ import annotations

import asyncio
import functools
import json as _json
import logging
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _agent_result_fakes import make_agent_result as _make_agent_result
from _orch_helpers import (
    pydantic_spec,
    skip_role_config_layer,
    stamp_stock_routing_config,
)
from _packaged_defaults import load_packaged_defaults
from shared.account_reserve import WorkClass, WorkKind, resolve_work_class
from shared.cli_invoke import (
    AgentFailureKind,
    AgentResult,
    AllAccountsCappedException,
    SubprocessResult,
    classify_agent_failure,
)
from shared.config_dir import TaskConfigDir
from shared.process_cost import ProcessCostBasis
from shared.testing import make_gate_mock

from orchestrator.agents import sandbox_dispatch
from orchestrator.agents.invoke import invoke_agent
from orchestrator.agents.lane_task_guidance import UNLINKED_TASK_STATE_GUIDANCE
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import OrchestratorConfig, TranscriptArchiveConfig
from orchestrator.dry_run_unblock import _TASK_EMPTY_STATE, _TASK_UNAVAILABLE_STATE
from orchestrator.scheduler import Scheduler
from orchestrator.task_priority import TaskPriority

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# step-3: config defaults
# ---------------------------------------------------------------------------

class TestUnblockAutoConfigDefaults:
    """Pins UnblockAutoConfig field names and default values."""

    @pytest.mark.usefixtures("code_default_config")
    def test_unblock_auto_config_defaults(self):
        cfg = OrchestratorConfig()

        ua = cfg.unblock_auto
        assert ua.enabled is True
        assert ua.budget_usd == pytest.approx(5.0)
        assert ua.timeout_seconds == pytest.approx(1200.0)
        assert ua.model == 'sonnet'
        assert ua.max_turns == 50
        assert ua.effort == 'high'
        assert ua.backend == 'claude'
        # Three new fields (step-1)
        assert ua.attended_b3_enabled is False
        assert ua.b3_merge_cap_per_24h == 6
        assert ua.b3_proposal_keep_last == 5

    def test_defaults_yaml_has_unblock_auto_section(self):
        data = load_packaged_defaults()
        assert 'unblock_auto' in data, (
            "defaults.yaml must have an 'unblock_auto' section"
        )
        ua = data['unblock_auto']
        assert ua['enabled'] is True
        assert ua['budget_usd'] == pytest.approx(5.0)
        assert ua['timeout_seconds'] == pytest.approx(1200.0)
        assert ua['model'] == 'sonnet'
        assert ua['max_turns'] == 50
        assert ua['effort'] == 'high'
        assert ua['backend'] == 'claude'
        # Three new fields (step-1)
        assert ua['attended_b3_enabled'] is False
        assert ua['b3_merge_cap_per_24h'] == 6
        assert ua['b3_proposal_keep_last'] == 5


# ---------------------------------------------------------------------------
# step-5: proposal schema shape
# ---------------------------------------------------------------------------

class TestProposalSchemaShape:
    """DRY_RUN_PROPOSAL_SCHEMA has the required fields and risk_label enum."""

    def test_proposal_schema_shape(self):
        from orchestrator.dry_run_unblock import DRY_RUN_PROPOSAL_SCHEMA

        assert isinstance(DRY_RUN_PROPOSAL_SCHEMA, dict)
        required = DRY_RUN_PROPOSAL_SCHEMA.get('required', [])
        for field in ('proposal_text', 'risk_label', 'files_referenced'):
            assert field in required, f"'{field}' must be in schema required list"

        props = DRY_RUN_PROPOSAL_SCHEMA.get('properties', {})
        risk = props.get('risk_label', {})
        enum_vals = risk.get('enum', [])
        assert set(enum_vals) == {'low', 'medium', 'human-review-required'}, (
            f"risk_label enum must be exactly "
            f"{{'low', 'medium', 'human-review-required'}}, got {enum_vals}"
        )


# ---------------------------------------------------------------------------
# Helpers shared by steps 7-16
# ---------------------------------------------------------------------------

def _make_config(*, enabled=True, budget_usd=5.0, timeout_seconds=600.0,
                 model='sonnet', max_turns=50, effort='high', backend='claude',
                 attended_b3_enabled=False, b3_merge_cap_per_24h=6,
                 b3_proposal_keep_last=5, working_idle_secs=1800.0,
                 invocation_timeout=7200.0, project_root=None,
                 transcript_archive=None, main_branch='main', sandbox_enabled=False):
    cfg = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    cfg.git.main_branch = main_branch
    cfg.sandbox.enabled = sandbox_enabled
    cfg.unblock_auto.enabled = enabled
    cfg.unblock_auto.budget_usd = budget_usd
    cfg.unblock_auto.timeout_seconds = timeout_seconds
    cfg.unblock_auto.model = model
    cfg.unblock_auto.max_turns = max_turns
    cfg.unblock_auto.effort = effort
    cfg.unblock_auto.backend = backend
    cfg.unblock_auto.attended_b3_enabled = attended_b3_enabled
    cfg.unblock_auto.b3_merge_cap_per_24h = b3_merge_cap_per_24h
    cfg.unblock_auto.b3_proposal_keep_last = b3_proposal_keep_last
    # task 2360: working-regime progress-extension params threaded into
    # dry_run_unblock's _one_attempt invoke_with_cap_retry call.
    cfg.timeouts.working_idle_secs = working_idle_secs
    cfg.invocation_timeout = invocation_timeout
    # task η (step-9/10): run_dry_run_unblock now resolves its route through
    # orchestrator.routing.resolve_route (via resolve_and_record_route), which
    # does real membership/dict ops on config.routing.* — stamp the stock
    # routing block so those ops run against real values, not a bare MagicMock.
    # skip_role_config_layer makes the resolver's layer-3 config read skip the
    # 'unblock_auto' role (its model/effort/budget/turns live on the top-level
    # config.unblock_auto block, not on the role-keyed sub-models), so the
    # RoleDefaults(ua_cfg.*) base stands — byte-equivalent to pre-η.
    skip_role_config_layer(cfg)
    stamp_stock_routing_config(cfg)
    # task 3271: run_dry_run_unblock's finally now archives the
    # per-investigation config dir via archive_task_transcripts, reading
    # config.project_root / config.transcript_archive.root. Under spec_set
    # BOTH auto-vivify as MagicMocks and `Path(MagicMock() / MagicMock())`
    # raises TypeError INSIDE the hook, which its except-Exception would
    # swallow into a WARNING on every one of the ~30 call sites below — a
    # suite that logs a real-looking archival failure 30x per run is exactly
    # the noise that trains reviewers to ignore the signal. So stamp REAL
    # values: archival OFF by default (these tests genuinely do not exercise
    # it, and an enabled default would leak archive trees under the repo or
    # /tmp), and ON only where a caller passes a real project_root. The
    # production-on path is covered explicitly by TestDryRunTranscriptArchival.
    cfg.project_root = Path(project_root) if project_root is not None else Path('.')
    cfg.transcript_archive = (
        transcript_archive if transcript_archive is not None
        else TranscriptArchiveConfig(enabled=False)
    )
    return cfg


def _init_git_repo(path) -> str:
    """Init a minimal git repo at *path* (must be a pathlib.Path), return HEAD sha."""
    p = str(path)
    subprocess.run(['git', 'init', '-b', 'main', p], check=True, capture_output=True)
    subprocess.run(['git', '-C', p, 'config', 'user.name', 'Test User'], check=True, capture_output=True)
    subprocess.run(['git', '-C', p, 'config', 'user.email', 'test@example.com'], check=True, capture_output=True)
    (path / 'README.md').write_text('init')
    subprocess.run(['git', '-C', p, 'add', '.'], check=True, capture_output=True)
    subprocess.run(['git', '-C', p, 'commit', '-m', 'initial commit'], check=True, capture_output=True)
    result = subprocess.run(['git', '-C', p, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _assert_one_proposal_persist(scheduler) -> None:
    """Assert exactly one dry_run_proposals persist (``append=True``) update_task.

    task η: run_dry_run_unblock now resolves its route through
    resolve_and_record_route, which mirrors ``metadata.routing`` via a SECOND
    ``scheduler.update_task(metadata_mode='merge')`` call at resolution time —
    so ``update_task`` is no longer awaited exactly once.  These tests pin that
    the proposal was persisted exactly once; filter to the ``append=True``
    persist call rather than asserting a single total await (the routing-mirror
    call is exercised in test_out_of_band_routing.py).
    """
    persist_calls = [
        c for c in scheduler.update_task.call_args_list
        if c.kwargs.get('append') is True
    ]
    assert len(persist_calls) == 1, (
        f'expected exactly one dry_run_proposals persist (append=True) '
        f'update_task call; got {len(persist_calls)} '
        f'(all: {scheduler.update_task.call_args_list})'
    )


# ---------------------------------------------------------------------------
# step-7: happy path
# ---------------------------------------------------------------------------

class TestHappyPath:
    @pytest.mark.asyncio
    async def test_happy_path_writes_proposal_to_metadata(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': ['orchestrator/src/orchestrator/workflow.py'],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=agent_result),
        ) as mock_invoke:
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='All 5 attempts timed out',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        # scheduler.update_task called once with append=True
        _assert_one_proposal_persist(scheduler)
        call_args = scheduler.update_task.call_args
        assert call_args.args[0] == '42'
        metadata_arg = call_args.args[1]
        assert call_args.kwargs.get('append') is True

        # entry shape
        proposals = metadata_arg['dry_run_proposals']
        assert len(proposals) == 1
        entry = proposals[0]
        assert entry['proposal_text'] == 'Rebase on main and rerun verify'
        assert entry['risk_label'] == 'low'
        assert entry['files_referenced'] == ['orchestrator/src/orchestrator/workflow.py']
        assert entry['block_reason'] == 'verify exhausted'
        assert 'timestamp' in entry
        assert 'investigated_at' in entry

        # invoke_agent tool restrictions
        invoke_kwargs = mock_invoke.call_args.kwargs
        allowed = invoke_kwargs.get('allowed_tools', [])
        disallowed = invoke_kwargs.get('disallowed_tools', [])
        assert any('Read' in t for t in allowed)
        assert any('Glob' in t for t in allowed)
        assert any('Grep' in t for t in allowed)
        assert 'Edit' in disallowed
        assert 'Write' in disallowed
        assert 'mcp__fused-memory__set_task_status' in disallowed
        assert 'mcp__fused-memory__update_task' in disallowed


class TestDryRunSkillDenied:
    @pytest.mark.asyncio
    async def test_dry_run_invocation_denies_skill_tool(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(structured_output={
            'proposal_text': 'x', 'risk_label': 'low', 'files_referenced': [],
        })
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=agent_result),
        ) as mock_invoke:
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        invoke_kwargs = mock_invoke.call_args.kwargs
        assert 'Skill' in invoke_kwargs['disallowed_tools']
        granted = [
            t for t in invoke_kwargs['allowed_tools']
            if t == 'Skill' or t.startswith('Skill(')
        ]
        assert granted == []


# ---------------------------------------------------------------------------
# step-9: missing risk_label defaults to human-review-required
# ---------------------------------------------------------------------------

class TestConservativeDefault:
    @pytest.mark.asyncio
    async def test_missing_risk_label_defaults_to_human_review_required(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        # structured_output without risk_label
        structured = {
            'proposal_text': 'Try rebasing',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='99',
                worktree=str(tmp_path),
                reason='review failed',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'human-review-required'

    @pytest.mark.asyncio
    async def test_invalid_risk_label_defaults_to_human_review_required(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Some proposal',
            'risk_label': 'definitely-fine',  # invalid
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='99',
                worktree=str(tmp_path),
                reason='merge conflict',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'human-review-required'


# ---------------------------------------------------------------------------
# step-11: agent failure fallback
# ---------------------------------------------------------------------------

class TestAgentFailureFallback:
    @pytest.mark.asyncio
    async def test_agent_failure_writes_fallback_entry(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            output='Exceeded max turns',
            subtype='error_max_turns',
            cost_usd=0.1,
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='77',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'human-review-required'
        assert 'error_max_turns' in entry['proposal_text']
        assert entry['files_referenced'] == []
        assert 'investigated_at' in entry
        assert entry['block_reason'] == 'verify exhausted'
        # cost_usd must be present on all fallback entries for dashboard queries
        assert 'cost_usd' in entry
        assert entry['cost_usd'] == pytest.approx(0.1)
        # task 2020 step-5: diagnostic keys also present on investigation_failed.
        assert entry['timed_out'] is False
        assert entry['subtype'] == 'error_max_turns'
        assert 'transcript_turns' in entry
        assert 'session_id' in entry
        assert 'stderr_tail' in entry
        assert 'duration_ms' in entry


# ---------------------------------------------------------------------------
# step-13: budget exhausted fallback
# ---------------------------------------------------------------------------

class TestBudgetExhaustedFallback:
    @pytest.mark.asyncio
    async def test_budget_exhausted_writes_specific_entry(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            cost_usd=5.0,
            subtype='error_max_budget_usd',
            output='',
            structured_output=None,
        )
        assert classify_agent_failure(agent_result).kind is AgentFailureKind.BUDGET

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='88',
                worktree=str(tmp_path),
                reason='review failed',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(budget_usd=5.0),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry.get('status') == 'budget_exhausted'
        assert 'budget exhausted' in entry['proposal_text'].lower()
        assert 'proposal incomplete' in entry['proposal_text'].lower()
        assert entry['risk_label'] == 'human-review-required'
        assert entry['cost_usd'] == pytest.approx(5.0)
        # task 2020 step-5: diagnostic keys also present on budget_exhausted.
        assert entry['subtype'] == 'error_max_budget_usd'
        assert 'timed_out' in entry
        assert 'transcript_turns' in entry
        assert 'session_id' in entry
        assert 'stderr_tail' in entry
        assert 'duration_ms' in entry


# ---------------------------------------------------------------------------
# step-15: event tagging
# ---------------------------------------------------------------------------

class TestEventTagging:
    @pytest.mark.asyncio
    async def test_emits_event_with_dry_run_tag(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'medium',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        event_store = MagicMock()

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='55',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                event_store=event_store,
            )

        # task η (step-9/10): run_dry_run_unblock now ALSO emits a
        # routing_decision event (via resolve_and_record_route) at route
        # resolution time, so emit() is called more than once. The
        # invocation_end tagging this test pins is unchanged — filter by
        # EventType rather than asserting a single emit.
        from orchestrator.event_store import EventType
        invocation_end_calls = [
            c for c in event_store.emit.call_args_list
            if c.args and c.args[0] == EventType.invocation_end
        ]
        assert len(invocation_end_calls) == 1, (
            'expected exactly one invocation_end emit; got '
            f'{[c.args[0] for c in event_store.emit.call_args_list if c.args]}'
        )
        emit_call = invocation_end_calls[0]

        # Keyword args that operators filter on to find dry-run emissions
        assert emit_call.kwargs.get('phase') == 'blocked'
        assert emit_call.kwargs.get('role') == 'unblock_auto'

        # data payload
        data = emit_call.kwargs.get('data', {})
        assert data.get('dry_run') is True
        assert 'risk_label' in data

    @pytest.mark.asyncio
    async def test_event_records_how_the_cost_was_derived(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.event_store import EventType

        agent_result = AgentResult(
            success=True,
            output='',
            cost_usd=0.5,
            structured_output={
                'proposal_text': 'Rebase on main',
                'risk_label': 'medium',
                'files_referenced': [],
            },
            cost_basis=ProcessCostBasis.SESSION_DELTA,
        )
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        event_store = MagicMock()

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='55',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                event_store=event_store,
            )

        [data] = [
            c.kwargs['data'] for c in event_store.emit.call_args_list
            if c.args and c.args[0] == EventType.invocation_end
        ]
        assert data['cost_basis'] == 'session_delta'
        assert data['cost_delta_clamped'] is False


# ---------------------------------------------------------------------------
# step-3: sha-stamping tests
# ---------------------------------------------------------------------------

class TestShaStamping:
    """head_sha/main_sha are stamped onto every entry shape; schema stays closed."""

    def test_schema_guard_no_sha_in_agent_schema(self):
        """DRY_RUN_PROPOSAL_SCHEMA must stay closed — agent cannot forge sha anchors."""
        from orchestrator.dry_run_unblock import DRY_RUN_PROPOSAL_SCHEMA

        assert DRY_RUN_PROPOSAL_SCHEMA['additionalProperties'] is False
        props = DRY_RUN_PROPOSAL_SCHEMA.get('properties', {})
        assert 'head_sha' not in props, 'head_sha must NOT be in agent output schema'
        assert 'main_sha' not in props, 'main_sha must NOT be in agent output schema'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('shape', [
        'ok',
        'investigation_failed',
        'budget_exhausted',
        'exception_fallback',
    ])
    async def test_sha_stamped_on_entry(self, shape, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        repo_dir = tmp_path / 'repo'
        repo_dir.mkdir()
        main_sha = _init_git_repo(repo_dir)
        # Diverge HEAD from main: create a feature branch, add a commit there.
        # After this, git rev-parse main == main_sha (initial commit) while
        # git rev-parse HEAD == head_sha (feature branch commit).
        # Without this divergence head_sha == main_sha and the test cannot
        # distinguish an impl bug that stamps HEAD into both anchor keys.
        p = str(repo_dir)
        subprocess.run(['git', '-C', p, 'checkout', '-b', 'feature'], check=True, capture_output=True)
        (repo_dir / 'extra.txt').write_text('feature work')
        subprocess.run(['git', '-C', p, 'add', '.'], check=True, capture_output=True)
        subprocess.run(['git', '-C', p, 'commit', '-m', 'feature commit'], check=True, capture_output=True)
        head_result = subprocess.run(
            ['git', '-C', p, 'rev-parse', 'HEAD'],
            check=True, capture_output=True, text=True,
        )
        head_sha = head_result.stdout.strip()
        assert head_sha != main_sha, 'test precondition: HEAD must differ from main'

        structured = {
            'proposal_text': 'Fix the blockage',
            'risk_label': 'low',
            'files_referenced': [],
        }

        if shape == 'exception_fallback':
            agent_mock = AsyncMock(side_effect=RuntimeError('unexpected error'))
        elif shape == 'ok':
            agent_result = _make_agent_result(success=True, structured_output=structured)
            agent_mock = AsyncMock(return_value=agent_result)
        elif shape == 'investigation_failed':
            agent_result = _make_agent_result(
                success=False, subtype='error_max_turns',
                output='Exceeded max turns', structured_output=None,
            )
            agent_mock = AsyncMock(return_value=agent_result)
        else:  # budget_exhausted
            agent_result = _make_agent_result(
                success=False, subtype='error_max_budget_usd',
                cost_usd=5.0, structured_output=None,
            )
            agent_mock = AsyncMock(return_value=agent_result)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent', new=agent_mock):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(repo_dir),
                reason='test blocked',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        # Find the append=True call (forward-compatible: step-6 adds append=False trim call)
        append_call = next(
            c for c in scheduler.update_task.call_args_list
            if c.kwargs.get('append') is True
        )
        entry = append_call.args[1]['dry_run_proposals'][0]

        assert entry['head_sha'] == head_sha, (
            f'shape={shape}: head_sha mismatch: {entry["head_sha"]!r} != {head_sha!r}'
        )
        assert entry['main_sha'] == main_sha, (
            f'shape={shape}: main_sha mismatch: {entry["main_sha"]!r} != {main_sha!r}'
        )

    @pytest.mark.asyncio
    async def test_sha_stamps_nonrepo_yields_none(self, tmp_path):
        """Non-git worktree: keys present in entry, values are None (graceful degradation)."""
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        # tmp_path is not a git repo — _capture_worktree_shas must return (None, None)
        structured = {
            'proposal_text': 'Fix the blockage',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='99',
                worktree=str(tmp_path),
                reason='test blocked',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        append_call = next(
            c for c in scheduler.update_task.call_args_list
            if c.kwargs.get('append') is True
        )
        entry = append_call.args[1]['dry_run_proposals'][0]

        assert 'head_sha' in entry, 'head_sha key must always be present'
        assert 'main_sha' in entry, 'main_sha key must always be present'
        assert entry['head_sha'] is None, f'Expected None, got {entry["head_sha"]!r}'
        assert entry['main_sha'] is None, f'Expected None, got {entry["main_sha"]!r}'


# ---------------------------------------------------------------------------
# task 2138 step-5: block_class stamping
# ---------------------------------------------------------------------------

class TestBlockClassStamping:
    """block_class is stamped onto every entry shape, derived from `reason`
    unless explicitly overridden; schema stays closed (task 2138, PRD:
    plans/verify-plan-prd.md task ζ). Mirrors TestShaStamping — block_class
    joins head_sha/main_sha as an orchestrator-stamped, non-forgeable field.
    """

    def test_schema_guard_no_block_class_in_agent_schema(self):
        """DRY_RUN_PROPOSAL_SCHEMA must stay closed — agent cannot forge block_class."""
        from orchestrator.dry_run_unblock import DRY_RUN_PROPOSAL_SCHEMA

        assert DRY_RUN_PROPOSAL_SCHEMA['additionalProperties'] is False
        props = DRY_RUN_PROPOSAL_SCHEMA.get('properties', {})
        assert 'block_class' not in props, 'block_class must NOT be in agent output schema'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('shape', [
        'success',
        'investigation_failed',
        'budget_exhausted',
        'infra_failure',
    ])
    async def test_block_class_derived_from_reason_on_every_shape(self, shape, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.unblock_types import classify_block_reason

        reason = 'verify exhausted'

        if shape == 'success':
            structured = {
                'proposal_text': 'Rebase on main and rerun verify',
                'risk_label': 'low',
                'files_referenced': [],
            }
            agent_result = _make_agent_result(structured_output=structured)
            config = _make_config()
        elif shape == 'investigation_failed':
            agent_result = _make_agent_result(
                success=False, subtype='error_max_turns',
                output='Exceeded max turns', structured_output=None,
            )
            config = _make_config()
        elif shape == 'budget_exhausted':
            agent_result = _make_agent_result(
                success=False, cost_usd=5.0, subtype='error_max_budget_usd',
                output='', structured_output=None,
            )
            config = _make_config(budget_usd=5.0)
        else:  # infra_failure
            agent_result = _make_agent_result(
                success=False, subtype='error_empty_output',
                output='Agent produced no output', timed_out=True,
                structured_output=None,
            )
            config = _make_config()

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason=reason,
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=config,
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert 'block_class' in entry, f'shape={shape}: block_class key missing'
        assert entry['block_class'] == classify_block_reason(reason), (
            f'shape={shape}: block_class {entry["block_class"]!r} != '
            f'classify_block_reason({reason!r})={classify_block_reason(reason)!r}'
        )
        assert entry['block_class'] == 'agent_failure'

    @pytest.mark.asyncio
    async def test_block_class_reflects_post_merge_reason_on_success_shape(self, tmp_path):
        """Proves the stamp reflects the *reason*, not just a hardcoded
        default — a post-merge-red-main reason classifies accordingly even
        on an ordinary success entry.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.merge_lane.gates import POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX

        reason = POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX + ': type-check failed for orchestrator'
        structured = {
            'proposal_text': 'Fix the type error',
            'risk_label': 'low',
            'files_referenced': ['foo.py'],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='43',
                worktree=str(tmp_path),
                reason=reason,
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['block_class'] == 'post_merge_red_main'

    @pytest.mark.asyncio
    async def test_explicit_block_class_param_wins_over_derived(self, tmp_path):
        """An explicit block_class kwarg overrides the reason-derived default
        (forward-compat with task η, which constructs BlockRecord(MERGE_VERIFY_RED)
        for a generic un-constanted reason that classify_block_reason would
        otherwise default to AGENT_FAILURE).
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.unblock_types import BlockClass

        # A plain reason that classify_block_reason would map to AGENT_FAILURE.
        reason = 'verify exhausted'
        structured = {
            'proposal_text': 'Fix it',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='44',
                worktree=str(tmp_path),
                reason=reason,
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                block_class=BlockClass.MERGE_VERIFY_RED,
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['block_class'] == 'merge_verify_red'


# ---------------------------------------------------------------------------
# step-5: keep-last-N trim tests
# ---------------------------------------------------------------------------

class _RecordingScheduler:
    """Faithful fake scheduler for trim tests.

    Mirrors the #1827 metadata_mode contract:
    - metadata_mode='additive': recursive list-union, dict-recursive, scalar OLD-wins.
      Extends dry_run_proposals list and updates other keys.
    - metadata_mode='merge' (default/no-append): shallow last-write-wins.
      Supplied keys overwrite wholesale; omitted keys are preserved.
    - metadata_mode='replace': whole-blob overwrite.

    Legacy append kwarg accepted for back-compat: append=True → additive behaviour.

    get_task: returns {'metadata': <current blob>}.
    Tracks all update_task calls for assertion.
    """

    def __init__(self, initial_metadata: dict):
        self._meta: dict = dict(initial_metadata)
        self.update_task_calls: list[dict] = []

    async def update_task(self, task_id, metadata, *, append=False, metadata_mode=None):
        self.update_task_calls.append({
            'task_id': task_id,
            'metadata': metadata,
            'append': append,
            'metadata_mode': metadata_mode,
        })
        # Resolve effective mode: metadata_mode > append True→additive > default merge
        if metadata_mode is not None:
            effective = metadata_mode
        elif append:
            effective = 'additive'
        else:
            effective = 'merge'

        if effective == 'additive':
            # List-union, scalar overwrite (simplified — fake only needs list-union)
            for key, value in metadata.items():
                if key in self._meta and isinstance(self._meta[key], list) and isinstance(value, list):
                    self._meta[key] = self._meta[key] + value
                else:
                    self._meta[key] = value
        elif effective == 'replace':
            self._meta = dict(metadata)
        else:
            # merge: shallow last-write-wins (supplied keys overwrite, omitted preserved)
            self._meta = {**self._meta, **metadata}

    async def get_task(self, task_id):
        return {'metadata': dict(self._meta)}


class TestKeepLastNTrim:
    """keep-last-N trim bounds dry_run_proposals growth and preserves sibling keys."""

    @pytest.mark.asyncio
    async def test_trim_keeps_last_n_and_preserves_siblings(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        repo_dir = tmp_path / 'repo'
        repo_dir.mkdir()
        _init_git_repo(repo_dir)

        # Seed scheduler with sibling metadata keys that must survive trim
        initial_metadata = {
            'dry_run_proposals': [],
            'memory_hints': ['hint-A', 'hint-B'],
            'files': ['src/foo.py'],
        }
        scheduler = _RecordingScheduler(initial_metadata)

        keep_last = 5
        num_runs = 6  # one more than keep_last

        # Six DISTINCT blocks: HEAD == main gives every run the same
        # branch_patch_id, and an identical re-block is deduplicated (task 3125).
        for i in range(num_runs):
            proposal_text = f'Proposal number {i}'
            structured = {
                'proposal_text': proposal_text,
                'risk_label': 'low',
                'files_referenced': [],
            }
            agent_result = _make_agent_result(structured_output=structured)

            with patch('orchestrator.dry_run_unblock.invoke_agent',
                       new=AsyncMock(return_value=agent_result)):
                await run_dry_run_unblock(
                    task_id='trim-test',
                    worktree=str(repo_dir),
                    reason=f'verify exhausted (block {i})',
                    detail='',
                    scheduler=scheduler,
                    mcp=MagicMock(),
                    config=_make_config(b3_proposal_keep_last=keep_last),
                )

        proposals = scheduler._meta['dry_run_proposals']

        # After 6 runs with keep_last=5, exactly 5 remain
        assert len(proposals) == keep_last, (
            f'Expected {keep_last} proposals after trim, got {len(proposals)}'
        )

        # The retained entries are the LAST 5 (proposals 1-5, not proposal 0)
        retained_texts = [p['proposal_text'] for p in proposals]
        assert retained_texts == [f'Proposal number {i}' for i in range(1, num_runs)], (
            f'Expected proposals 1-5 to be retained, got: {retained_texts}'
        )

        # Sibling keys are intact after the full-blob trim write
        assert scheduler._meta.get('memory_hints') == ['hint-A', 'hint-B'], (
            'memory_hints sibling key must survive trim'
        )
        assert scheduler._meta.get('files') == ['src/foo.py'], (
            'files sibling key must survive trim'
        )

        # At least one update_task call was made with append=False (the RMW trim write)
        rmw_calls = [c for c in scheduler.update_task_calls if not c['append']]
        assert len(rmw_calls) >= 1, (
            'Expected at least one update_task(append=False) trim write, got none'
        )
        # The trim write must carry the full blob (including sibling keys)
        trim_call = rmw_calls[-1]
        assert 'memory_hints' in trim_call['metadata'], (
            'Trim write must carry the full blob (memory_hints missing)'
        )
        assert 'files' in trim_call['metadata'], (
            'Trim write must carry the full blob (files missing)'
        )


# ---------------------------------------------------------------------------
# step-4 (1828): wire-mode assertions — proposal=additive, trim=merge
# ---------------------------------------------------------------------------

class TestDryRunWireMode:
    """Verify that the two update_task callers in dry_run_unblock forward the
    correct metadata_mode on the wire.

    Uses a REAL Scheduler with monkeypatched mcp_call so we capture the raw
    MCP arguments exactly as they'll be received by fused-memory.

    RED today: proposal call forwards 'append' key instead of metadata_mode;
    trim call forwards nothing (no metadata_mode).
    GREEN after step-5 impl (scheduler.py update_task gains metadata_mode).
    """

    @pytest.mark.asyncio
    async def test_proposal_persist_and_trim_wire_modes(
        self, tmp_path, monkeypatch
    ):
        """Wire-mode assertions only: proposal persist → 'additive'; trim → 'merge'.

        Verifies the flags forwarded on the wire; behavioral verification
        (additive actually appends, merge actually trims) lives in the
        separate _RecordingScheduler / TestKeepLastNTrim suite.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        repo_dir = tmp_path / 'repo'
        repo_dir.mkdir()
        _init_git_repo(repo_dir)

        # Seed the task with 6 proposals + siblings so the trim is triggered
        # (keep_last=5 → len>5 triggers trim after get_task returns the blob).
        # We'll run once: proposal persist fires, then get_task returns 6 proposals
        # so that 6 > 5 triggers the trim write.
        six_proposals = [
            {'proposal_text': f'Proposal {i}', 'risk_label': 'low', 'files_referenced': []}
            for i in range(6)
        ]
        seeded_task_doc = {
            'id': '4242',
            'metadata': {
                'dry_run_proposals': six_proposals,
                'memory_hints': ['hint-A'],
                'files': ['src/foo.py'],
            },
        }

        # All wire calls captured here (both update_task and get_task payloads).
        captured_payloads: list[dict] = []

        async def mock_mcp_call(url, method, payload, **kwargs):
            captured_payloads.append(payload)
            name = payload.get('name', '')
            if name == 'get_task':
                # Return full task doc so get_task's parser can find task['metadata'].
                return {
                    'result': {
                        'content': [{
                            'type': 'text',
                            'text': _json.dumps(seeded_task_doc),
                        }]
                    }
                }
            # update_task and any other tool → success
            return {}

        real_scheduler = Scheduler(OrchestratorConfig(max_per_module=1))
        monkeypatch.setattr('orchestrator.scheduler.mcp_call', mock_mcp_call)

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='4242',
                worktree=str(repo_dir),
                reason='verify exhausted',
                detail='',
                scheduler=real_scheduler,
                mcp=MagicMock(),
                config=_make_config(b3_proposal_keep_last=5),
            )

        # task η: run_dry_run_unblock now also mirrors metadata.routing via a
        # THIRD update_task wire call (metadata_mode='merge', payload
        # {'routing': …}, no dry_run_proposals) at route-resolution time.
        # Filter to the two proposal/trim writes this wire-mode test pins (the
        # routing mirror is exercised in test_out_of_band_routing.py).
        update_calls = [
            p for p in captured_payloads
            if p.get('name') == 'update_task'
            and 'dry_run_proposals' in (p.get('arguments', {}).get('metadata') or '')
        ]
        assert len(update_calls) == 2, (
            f'Expected 2 update_task wire calls (proposal + trim); '
            f'got {len(update_calls)} '
            f'(all calls: {[p.get("name") for p in captured_payloads]})'
        )

        # First update_task call is the proposal persist (append=True → additive).
        proposal_args = update_calls[0]['arguments']
        assert proposal_args.get('metadata_mode') == 'additive', (
            f"Proposal persist must forward metadata_mode='additive'; got: {proposal_args}"
        )
        assert 'append' not in proposal_args, (
            f"'append' must not appear on the wire for proposal persist; got: {proposal_args}"
        )

        # Second update_task call is the trim write (append=False/omitted → merge).
        trim_args = update_calls[1]['arguments']
        assert trim_args.get('metadata_mode') == 'merge', (
            f"Trim write must forward metadata_mode='merge'; got: {trim_args}"
        )
        assert 'append' not in trim_args, (
            f"'append' must not appear on the wire for trim write; got: {trim_args}"
        )


# ---------------------------------------------------------------------------
# task 2020 step-1: infra vs. substantive failure classification
# ---------------------------------------------------------------------------

class TestInfraFailureClassification:
    """Transient HOST infra wedges (600s ceiling kill -> empty stdout +
    timed_out) are classified as a distinct 'infra_failure' status, separate
    from a substantive 'investigation_failed' agent conclusion.
    """

    @pytest.mark.asyncio
    async def test_host_wedge_classified_as_infra_failure(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        # Simulated HOST wedge: pre-turn-1 kill at the 600s UnblockAutoConfig
        # timeout ceiling -> empty stdout + timed_out=True.
        agent_result = _make_agent_result(
            success=False,
            subtype='error_empty_output',
            output='Agent produced no output',
            timed_out=True,
            duration_ms=600000,
            transcript_turns=0,
            session_id='sess-x',
            stderr='...Absolute ceiling reached after 600.0s...',
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='701',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure'
        assert entry['risk_label'] == 'human-review-required'
        assert entry['files_referenced'] == []

        # task 2020 step-3: discrete diagnostic keys carried on the entry.
        assert entry['timed_out'] is True
        assert entry['duration_ms'] == 600000
        assert entry['subtype'] == 'error_empty_output'
        assert entry['transcript_turns'] == 0
        assert entry['session_id'] == 'sess-x'
        assert 'Absolute ceiling reached after 600.0s' in entry['stderr_tail']
        assert len(entry['stderr_tail']) <= 500

    @pytest.mark.asyncio
    async def test_substantive_failure_stays_investigation_failed(self, tmp_path):
        """Guard against over-broad infra classification: a non-timed-out,
        non-empty-output substantive failure must keep 'investigation_failed'.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            subtype='error_max_turns',
            output='Exceeded max turns',
            timed_out=False,
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='702',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'investigation_failed'

    @pytest.mark.asyncio
    async def test_cli_input_rejected_classified_as_infra_failure(self, tmp_path):
        """Task 3143: a pre-turn CLI rejection means the investigation never
        ran at all, so it must stay a RETRYABLE infra_failure proposal and
        never be presented as a human-review conclusion.

        It reached that status by accident before (via EMPTY_OUTPUT), carrying
        the fixed 'agent returned empty output' text that actively misdescribed
        the cause; the proposal must now carry the CLI's real stderr line.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            subtype='error_cli_input_rejected',
            output='Agent produced no output',
            cost_usd=0.0,
            timed_out=False,
            duration_ms=2100,
            transcript_turns=None,
            session_id='sess-y',
            stderr=(
                'Warning: no stdin data received in 3s, proceeding without it.\n'
                'Error: Input must be provided either through stdin or as a '
                'prompt argument when using --print\n'
            ),
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='703',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure', (
            f"a rejection means the investigation never ran -- it must stay a "
            f"retryable infra_failure, got {entry['status']!r}"
        )
        assert entry['risk_label'] == 'human-review-required'
        assert entry['subtype'] == 'error_cli_input_rejected'
        assert 'Input must be provided' in entry['proposal_text'], (
            f"the proposal must carry the CLI's real cause, got "
            f"{entry['proposal_text']!r}"
        )
        assert 'agent returned empty output' not in entry['proposal_text']

    @pytest.mark.asyncio
    async def test_high_turn_timeout_still_classified_infra_failure(self, tmp_path):
        """Pin current behavior (review note, task 2020): classification is
        by AgentFailureKind alone (timed_out=True -> TIMED_OUT), NOT gated on
        transcript_turns. A genuine investigation that ran many turns before
        hitting the timeout ceiling is classified identically to a
        pre-turn-1 wedge — both land as 'infra_failure'. This is intentional:
        risk_label stays 'human-review-required' either way, so no
        auto-retry/auto-unblock path opens because of it (both statuses
        still ABORT at the B3 gate; see
        TestTwoWayBoundary.test_infra_failure_and_investigation_failed_both_aborted
        in test_b3_gate.py). A future consumer that auto-retries specifically
        on infra_failure should itself gate on transcript_turns rather than
        assume this status implies near-zero turns.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            subtype='error_empty_output',
            output='',
            timed_out=True,
            duration_ms=600000,
            transcript_turns=47,
            session_id='sess-y',
            stderr='...Absolute ceiling reached after 600.0s...',
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='704',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure'
        assert entry['transcript_turns'] == 47


# ---------------------------------------------------------------------------
# task 2360 step-15: truthful proposal_text for a productive wall-clock kill
# ---------------------------------------------------------------------------

class TestTruthfulInfraFailureProposalText:
    """A timed-out-with-progress investigation (reify-4827: the watchdog
    killed a productive, many-turn run at the wall-clock ceiling) still
    lands on 'infra_failure' — TestInfraFailureClassification's behavior is
    unchanged by this step — but proposal_text must say so truthfully:
    surfacing the transcript_turns count and routing the reader toward
    "raise the wall / task is slow" rather than the bare "retryable infra"
    framing, which reads as a contradiction next to a productive, many-turn
    run (reify-4827 was killed and resumed into exhaustion precisely because
    nothing distinguished it from a genuine no-progress wedge).
    """

    @pytest.mark.asyncio
    async def test_timed_out_with_progress_proposal_text_mentions_turns_and_wall_clock(
        self, tmp_path,
    ):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            subtype='error_timeout_killed_with_progress',
            output='',
            timed_out=True,
            duration_ms=1200000,
            transcript_turns=42,
            session_id='sess-productive',
            stderr='...Absolute ceiling reached after 1200.0s...',
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='705',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]

        # Still classified infra_failure — TestInfraFailureClassification's
        # behavior is unchanged by this step.
        assert entry['status'] == 'infra_failure'
        assert entry['transcript_turns'] == 42

        proposal_text = entry['proposal_text']
        # Truthful: surfaces the transcript_turns count...
        assert 'transcript_turns=42' in proposal_text
        # ...distinguishes a productive wall-clock kill from a wedge...
        assert 'not a wedge' in proposal_text
        # ...and routes the reader toward "raise the wall / task is slow"
        # rather than the generic "retryable infra" framing alone.
        assert 'raise the wall' in proposal_text or 'task is slow' in proposal_text

    @pytest.mark.asyncio
    async def test_zero_turn_wedge_proposal_text_unchanged(self, tmp_path):
        """Regression guard: a genuine zero-turn wedge (no progress made)
        must NOT gain the productive-wall-clock-kill wording — only a
        timed-out-with-progress result does.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        agent_result = _make_agent_result(
            success=False,
            subtype='error_empty_output',
            output='Agent produced no output',
            timed_out=True,
            duration_ms=1200000,
            transcript_turns=0,
            session_id='sess-wedge',
            stderr='...Absolute ceiling reached after 1200.0s...',
            structured_output=None,
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='706',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure'
        proposal_text = entry['proposal_text']
        assert 'raise the wall' not in proposal_text
        assert 'task is slow' not in proposal_text


# ---------------------------------------------------------------------------
# task 2020 step-7: exception fallback carries None-safe diagnostic keys
# ---------------------------------------------------------------------------

class TestExceptionFallbackDiagnostics:
    """The exception-fallback entry (an orchestrator-side error, not a
    detected host wedge) stays 'investigation_failed' and carries all six
    diagnostic keys with None values — shape parity, since no AgentResult
    ever existed on this path.
    """

    @pytest.mark.asyncio
    async def test_exception_fallback_carries_none_diagnostics(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(side_effect=RuntimeError('boom')),
        ):
            await run_dry_run_unblock(
                task_id='703',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'investigation_failed'
        assert entry['risk_label'] == 'human-review-required'
        for key in (
            'timed_out', 'duration_ms', 'subtype',
            'transcript_turns', 'session_id', 'stderr_tail',
        ):
            assert key in entry, f'{key} must be present on the exception fallback entry'
            assert entry[key] is None, f'{key} must be None on the exception fallback entry'


# ---------------------------------------------------------------------------
# task 2021 step-1: resilience scaffolding — config_dir + session_id revive
# the startup watchdog; cap-retry/failover wiring through invoke_with_cap_retry
# ---------------------------------------------------------------------------

class TestDryRunResilienceScaffolding:
    """run_dry_run_unblock must route through invoke_with_cap_retry with a
    per-investigation TaskConfigDir + pre-allocated session_id, so that the
    startup watchdog in shared/cli_invoke.py._run_subprocess is no longer
    structurally dead for this call site (config_dir and session_id were
    previously never passed, forcing `_grace_spent=True`).
    """

    @pytest.mark.asyncio
    async def test_watchdog_revival_and_cleanup_on_success(self, tmp_path):
        """invoke_agent (the real fast path, usage_gate omitted) receives a
        Path config_dir and a non-empty session_id; the per-investigation
        config dir is cleaned up after a successful run.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=agent_result),
        ) as mock_invoke:
            await run_dry_run_unblock(
                task_id='2100',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        invoke_kwargs = mock_invoke.call_args.kwargs
        config_dir_arg = invoke_kwargs.get('config_dir')
        assert isinstance(config_dir_arg, Path), (
            f'Expected invoke_agent to receive a Path config_dir, got {config_dir_arg!r}'
        )
        session_id_arg = invoke_kwargs.get('session_id')
        assert isinstance(session_id_arg, str) and session_id_arg, (
            f'Expected a non-empty session_id string, got {session_id_arg!r}'
        )

        # Cleanup: no claude-config-*-unblock dir remains under tmp_path/.task
        task_dir = tmp_path / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], f'Expected config dir to be cleaned up, found: {leftover}'

    @pytest.mark.asyncio
    async def test_cap_policy_wiring_forwards_usage_gate_and_cost_store(self, tmp_path):
        """invoke_with_cap_retry receives usage_gate/cost_store, a
        TaskConfigDir, the 1800s cap-wait sanity override, role='unblock_auto',
        invoke_fn=invoke_agent, and a session_id kwarg.
        """
        from orchestrator.dry_run_unblock import invoke_agent as real_invoke_agent
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        usage_gate_sentinel = object()
        cost_store_sentinel = object()

        with patch(
            'orchestrator.dry_run_unblock.invoke_with_cap_retry',
            new=AsyncMock(return_value=agent_result),
        ) as mock_cap_retry:
            await run_dry_run_unblock(
                task_id='2101',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                usage_gate=usage_gate_sentinel,
                cost_store=cost_store_sentinel,
            )

        mock_cap_retry.assert_awaited_once()
        call_kwargs = mock_cap_retry.call_args.kwargs
        assert call_kwargs.get('usage_gate') is usage_gate_sentinel
        assert call_kwargs.get('cost_store') is cost_store_sentinel
        assert isinstance(call_kwargs.get('config_dir'), TaskConfigDir)
        assert call_kwargs.get('cap_wait_sanity_secs') == 1800
        assert call_kwargs.get('role') == 'unblock_auto'
        assert call_kwargs.get('invoke_fn') is real_invoke_agent
        session_id_arg = call_kwargs.get('session_id')
        assert isinstance(session_id_arg, str) and session_id_arg


# ---------------------------------------------------------------------------
# task 2360 step-19: unblock_auto progress-extension wiring
# ---------------------------------------------------------------------------

class TestUnblockAutoProgressExtensionWiring:
    """_one_attempt threads the working-regime progress-extension params into
    invoke_with_cap_retry, giving the block-time investigator the same
    progress extension as the implementer (task 2360, reify-4827) — so a
    long-running investigation is no longer ceiling-killed and reproduces the
    very failure it is meant to diagnose.
    """

    @pytest.mark.asyncio
    async def test_one_attempt_forwards_progress_extension_params(self, tmp_path):
        """invoke_with_cap_retry receives timeout_seconds == ua_cfg.timeout_seconds
        (now 1200), working_idle_secs == config.timeouts.working_idle_secs, and
        absolute_cap_secs == config.invocation_timeout.

        Fails RED: _one_attempt passes neither working_idle_secs nor
        absolute_cap_secs today.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        config = _make_config(
            timeout_seconds=1200.0,
            working_idle_secs=1800.0,
            invocation_timeout=7200.0,
        )

        with patch(
            'orchestrator.dry_run_unblock.invoke_with_cap_retry',
            new=AsyncMock(return_value=agent_result),
        ) as mock_cap_retry:
            await run_dry_run_unblock(
                task_id='2360',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=config,
            )

        mock_cap_retry.assert_awaited_once()
        call_kwargs = mock_cap_retry.call_args.kwargs
        assert call_kwargs.get('timeout_seconds') == pytest.approx(1200.0), (
            f"Expected timeout_seconds=1200.0 (ua_cfg.timeout_seconds), "
            f"got {call_kwargs.get('timeout_seconds')!r}"
        )
        assert call_kwargs.get('working_idle_secs') == pytest.approx(1800.0), (
            f"Expected working_idle_secs=1800.0 (config.timeouts.working_idle_secs), "
            f"got {call_kwargs.get('working_idle_secs')!r}"
        )
        assert call_kwargs.get('absolute_cap_secs') == pytest.approx(7200.0), (
            f"Expected absolute_cap_secs=7200.0 (config.invocation_timeout), "
            f"got {call_kwargs.get('absolute_cap_secs')!r}"
        )


# ---------------------------------------------------------------------------
# task 2021 step-3: exactly one fresh retry on a zero-output timeout wedge
# ---------------------------------------------------------------------------

class TestDryRunFreshRetry:
    """A pre-turn-1 host wedge (timed_out=True, transcript_turns==0) is
    retried exactly ONCE with a freshly-allocated session_id — never reusing
    a possibly-committed UUID (reify-3604 / _reset_for_fresh_retry semantics).
    usage_gate is omitted throughout so invoke_with_cap_retry takes its fast,
    no-gate path and forwards straight to the patched invoke_agent.
    """

    @pytest.mark.asyncio
    async def test_wedge_then_success_retries_once_with_fresh_session(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        wedge = _make_agent_result(
            success=False, timed_out=True, transcript_turns=0,
            subtype='error_empty_output', session_id='w1',
        )
        success = _make_agent_result(
            success=True,
            structured_output={
                'proposal_text': 'x', 'risk_label': 'low', 'files_referenced': [],
            },
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        mock_invoke = AsyncMock(side_effect=[wedge, success])
        with patch('orchestrator.dry_run_unblock.invoke_agent', new=mock_invoke):
            await run_dry_run_unblock(
                task_id='2200',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        assert mock_invoke.await_count == 2, (
            f'Expected the wedge to trigger exactly one retry, got '
            f'{mock_invoke.await_count} invoke_agent calls'
        )
        first_session = mock_invoke.call_args_list[0].kwargs.get('session_id')
        second_session = mock_invoke.call_args_list[1].kwargs.get('session_id')
        assert first_session != second_session, (
            'retry must allocate a FRESH session_id, never reuse the wedged one'
        )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry.get('risk_label') == 'low'
        assert entry.get('status') is None, (
            f"successful retry must persist the plain success shape (no 'status' "
            f"key), got status={entry.get('status')!r}"
        )

    @pytest.mark.asyncio
    async def test_wedge_then_wedge_bounded_to_one_retry(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        wedge = _make_agent_result(
            success=False, timed_out=True, transcript_turns=0,
            subtype='error_empty_output', session_id='w1',
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        mock_invoke = AsyncMock(side_effect=[wedge, wedge])
        with patch('orchestrator.dry_run_unblock.invoke_agent', new=mock_invoke):
            await run_dry_run_unblock(
                task_id='2201',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        assert mock_invoke.await_count == 2, (
            f'Expected exactly one retry (2 total attempts, bounded — not a '
            f'loop), got {mock_invoke.await_count}'
        )
        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure'


# ---------------------------------------------------------------------------
# task 2021 step-5: cap exhaustion converts to a retryable infra_failure entry
# ---------------------------------------------------------------------------

class TestDryRunCapExhaustion:
    """AllAccountsCappedException (raised by invoke_with_cap_retry when the
    1800s cap-wait sanity bound is exceeded) is caught and converted into a
    retryable 'infra_failure' proposal entry — it must NOT propagate out of
    run_dry_run_unblock, and must NOT be written as the terminal
    'investigation_failed' shape (which would disable B3 auto-retry).
    """

    @pytest.mark.asyncio
    async def test_cap_exhaustion_writes_infra_failure_entry(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        cap_exc = AllAccountsCappedException(
            retries=3, elapsed_secs=1800.0, label='Task 42 [unblock_auto]',
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_with_cap_retry',
            new=AsyncMock(side_effect=cap_exc),
        ):
            # Must not raise.
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure', (
            f"cap exhaustion must land on 'infra_failure', not "
            f"{entry.get('status')!r} — a terminal 'investigation_failed' "
            f"would disable the B3 low-risk auto-unblock retry path"
        )
        assert entry['risk_label'] == 'human-review-required'
        assert entry['files_referenced'] == []
        assert 'capped' in entry['proposal_text'].lower()
        assert '3' in entry['proposal_text']
        for key in (
            'timed_out', 'duration_ms', 'subtype',
            'transcript_turns', 'session_id', 'stderr_tail',
        ):
            assert key in entry, f'{key} must be present on the cap-exhaustion entry'
            assert entry[key] is None, f'{key} must be None on the cap-exhaustion entry'


# ---------------------------------------------------------------------------
# task 2021 step-7: preserve the config dir on a doubly-wedged (forensic) run
# ---------------------------------------------------------------------------

class TestDryRunConfigDirPreserve:
    """The per-investigation TaskConfigDir is preserved (cleanup skipped)
    when the FINAL result — after the single retry — is still a zero-output
    timeout wedge, mirroring task-1739's _preserve_config_dir forensics
    pattern. A healthy run still cleans up normally (pinned both ways here
    so the preserve branch cannot regress into always-preserve).
    """

    @pytest.mark.asyncio
    async def test_doubly_wedged_run_preserves_config_dir(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        wedge = _make_agent_result(
            success=False, timed_out=True, transcript_turns=0,
            subtype='error_empty_output', session_id='w1',
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(side_effect=[wedge, wedge]),
        ):
            await run_dry_run_unblock(
                task_id='2300',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        task_dir = tmp_path / '.task'
        preserved = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert len(preserved) == 1, (
            f'Expected the config dir to be PRESERVED after a doubly-wedged '
            f'run (forensics), found: {preserved}'
        )

    @pytest.mark.asyncio
    async def test_successful_run_still_cleans_up_config_dir(self, tmp_path):
        """Counterpart pin: a clean success still cleans up — guards against
        a naive fix that preserves the config dir unconditionally.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=agent_result),
        ):
            await run_dry_run_unblock(
                task_id='2301',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
            )

        task_dir = tmp_path / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], f'Expected config dir cleanup on success, found: {leftover}'


# ---------------------------------------------------------------------------
# task 2021 amendment: pin the 1800s cap-wait bound to REAL loop behavior
# ---------------------------------------------------------------------------

class _ForcedCapSlot:
    """Fake ``invoke_slot()`` context manager that reports a cap hit every time."""

    account_name = 'forced-cap-account'
    token = 'tok'

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def detect_cap_hit(self, stderr, output, backend=None):
        return True

    def settle(self):
        pass

    def confirm(self, cost_usd):
        pass


class _ForcedCapUsageGate:
    """Minimal fake usage_gate whose every ``invoke_slot()`` reports a cap hit.

    Drives the REAL ``invoke_with_cap_retry`` loop (unlike
    TestDryRunCapExhaustion, which patches ``invoke_with_cap_retry`` itself
    and only pins the entry-conversion shape). Real accounting means the
    sanity-bound guard in ``invoke_with_cap_retry`` is what raises
    ``AllAccountsCappedException`` here, not a mocked side_effect.
    """

    account_count = 1
    active_account_name = 'forced-cap-account'
    soonest_resets_at = None

    def __init__(self) -> None:
        self.work_classes: list = []

    def invoke_slot(self, scope=None, *, park=True, max_wait_secs=None, work_class=None):
        self.work_classes.append(work_class)
        return _ForcedCapSlot()


class TestDryRunCapExhaustionRealLoop:
    """End-to-end: a fake usage_gate that always reports a cap hit drives the
    real invoke_with_cap_retry cap-wait loop, which raises
    AllAccountsCappedException once elapsed time exceeds the sanity bound.
    Pins _DRY_RUN_CAP_WAIT_SANITY_SECS to actual loop behavior rather than a
    patched sentinel (TestDryRunCapExhaustion covers the entry-shape
    conversion in isolation).
    """

    @pytest.mark.asyncio
    async def test_forced_cap_hit_raises_and_converts_to_infra_failure(
        self, tmp_path, monkeypatch,
    ):
        from orchestrator import dry_run_unblock
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        # A negative sanity bound guarantees `elapsed > cap_wait_sanity_secs`
        # trips on the very first cap hit regardless of actual wall-clock
        # jitter, so the test doesn't need to wait out the real 1800s (or
        # even the 5s base cooldown — the sanity check raises before the
        # loop ever reaches `await asyncio.sleep(cooldown)`).
        monkeypatch.setattr(dry_run_unblock, '_DRY_RUN_CAP_WAIT_SANITY_SECS', -1.0)

        agent_result = _make_agent_result(success=False, subtype='error_rate_limit')

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        gate = _ForcedCapUsageGate()
        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=agent_result),
        ):
            await run_dry_run_unblock(
                task_id='2400',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                usage_gate=gate,
            )

        assert gate.work_classes
        assert all(
            resolve_work_class(declared).kind is WorkKind.TASK for declared in gate.work_classes
        )

        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure', (
            f"expected the real cap-wait loop to raise AllAccountsCappedException "
            f"and convert to 'infra_failure', got status={entry.get('status')!r}"
        )
        assert entry['risk_label'] == 'human-review-required'
        assert entry['files_referenced'] == []
        assert 'capped' in entry['proposal_text'].lower()


def _answering_critical(task_id: str) -> TaskPriority:
    return TaskPriority(tier='critical', pinned=False, base_tier='critical')


def _fetching(task_doc: dict | None) -> AsyncMock:
    return AsyncMock(return_value=task_doc)


def _failing_fetch() -> AsyncMock:
    return AsyncMock(side_effect=OSError('fused-memory unreachable'))


class TestReserveWorkClass:
    """The investigation declares its task's class to the allowance reserve (task 10430)."""

    async def _declared(self, tmp_path, *, get_task: AsyncMock, **kwargs) -> WorkClass:
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        gate = make_gate_mock()
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        scheduler.get_task = get_task
        config = _make_config()
        config.fused_memory.project_id = 'p'
        structured = {'proposal_text': 'p', 'risk_label': 'low', 'files_referenced': []}

        with patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=AsyncMock(return_value=_make_agent_result(structured_output=structured)),
        ):
            await run_dry_run_unblock(
                task_id='42', worktree=str(tmp_path), reason='verify exhausted', detail='',
                scheduler=scheduler, mcp=MagicMock(), config=config, usage_gate=gate, **kwargs,
            )

        return resolve_work_class(gate.invoke_slot.call_args.kwargs['work_class'])

    @pytest.mark.asyncio
    async def test_the_lookups_tier_is_declared(self, tmp_path):
        declared = await self._declared(
            tmp_path, get_task=_fetching({'id': '42', 'title': 'T', 'priority': 'low'}),
            task_priority=_answering_critical,
        )

        assert declared == WorkClass(
            kind=WorkKind.TASK, project_id='p', tier='critical', task_id='42', role='unblock_auto',
        )

    @pytest.mark.asyncio
    async def test_without_a_lookup_the_records_own_tier_is_declared(self, tmp_path):
        declared = await self._declared(
            tmp_path, get_task=_fetching({'id': '42', 'title': 'T', 'priority': 'high'}),
        )

        assert (declared.kind, declared.tier) == (WorkKind.TASK, 'high')

    @pytest.mark.asyncio
    @pytest.mark.parametrize('get_task', [
        pytest.param(_fetching({'id': '42', 'title': 'T'}), id='no_priority'),
        pytest.param(_fetching(None), id='no_record'),
        pytest.param(_failing_fetch(), id='fetch_raises'),
    ])
    async def test_without_a_lookup_or_an_own_tier_medium_is_declared(self, tmp_path, get_task):
        declared = await self._declared(tmp_path, get_task=get_task)

        assert (declared.kind, declared.tier) == (WorkKind.TASK, 'medium')


class TestFrozenPoolInvestigationIsBounded:
    """A pool frozen BEFORE the investigation starts used to park it in the
    gate until a reset, out of reach of ``_DRY_RUN_CAP_WAIT_SANITY_SECS``."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('freezing_outcome', 'named', 'unnamed'), [
        pytest.param('cap', 'capped: only', 'auth-failed: only', id='capped'),
        pytest.param('auth', 'auth-failed: only', 'all accounts capped', id='auth_failed'),
    ])
    async def test_a_pool_frozen_at_spawn_writes_infra_failure_within_the_bound(
        self, tmp_path, monkeypatch, freezing_outcome, named, unnamed,
    ):
        from datetime import UTC, datetime, timedelta

        from _orch_helpers import build_usage_gate
        from shared.config_models import AccountConfig
        from shared.invocation_outcome import AuthFailed, CapHit

        from orchestrator import dry_run_unblock
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        outcome = {
            'cap': CapHit(resets_at=datetime.now(UTC) + timedelta(hours=5), reason='test cap'),
            'auth': AuthFailed(status=401),
        }[freezing_outcome]
        gate = build_usage_gate(
            [AccountConfig(name='only', oauth_token_env='TEST_TOKEN_ONLY')], ['tok-only'],
        )
        async with gate.invoke_slot() as slot:
            slot.report(outcome)
        assert gate.is_paused, 'fixture must freeze the pool before the investigation starts'
        monkeypatch.setattr(dry_run_unblock, '_DRY_RUN_CAP_WAIT_SANITY_SECS', 0.2)
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)
        mock_invoke = AsyncMock(return_value=_make_agent_result())

        try:
            with patch('orchestrator.dry_run_unblock.invoke_agent', new=mock_invoke):
                await asyncio.wait_for(
                    run_dry_run_unblock(
                        task_id='4002',
                        worktree=str(tmp_path),
                        reason='verify exhausted',
                        detail='',
                        scheduler=scheduler,
                        mcp=MagicMock(),
                        config=_make_config(),
                        usage_gate=gate,
                    ),
                    5.0,
                )
        finally:
            await gate.shutdown()

        mock_invoke.assert_not_awaited()
        _assert_one_proposal_persist(scheduler)
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['status'] == 'infra_failure', entry
        assert entry['risk_label'] == 'human-review-required', entry
        assert named in entry['proposal_text'], entry
        assert unnamed not in entry['proposal_text'].lower(), entry


class TestCapHitRetriesFresh:
    """A capped investigation retries FRESH through the real cap-retry loop,
    even when its transcript records progress the default would resume."""

    @pytest.mark.asyncio
    async def test_capped_investigation_retries_fresh_not_resumed(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-a', 'tok-b']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
            active_account_name='acct-b',
        )
        scheduler = MagicMock(
            update_task=AsyncMock(return_value=True),
            get_task=AsyncMock(return_value=None),
        )
        calls: list[dict] = []

        async def _invoke(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                slug_dir = Path(kwargs['config_dir']) / 'projects' / 'p'
                slug_dir.mkdir(parents=True, exist_ok=True)
                records = [
                    {'type': 'user', 'content': 'hi'},
                    {'type': 'assistant', 'message': {'role': 'assistant', 'content': [
                        {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': '/tmp/x.py'}},
                    ]}},
                ]
                (slug_dir / f"{kwargs['session_id']}.jsonl").write_text(
                    '\n'.join(_json.dumps(r) for r in records) + '\n',
                )
                return AgentResult(
                    success=False, output='usage limit', cost_usd=0.5,
                    session_id=kwargs['session_id'],
                )
            return AgentResult(
                success=True, output='{}', cost_usd=0.5, turns=3, duration_ms=9000,
                structured_output={
                    'proposal_text': 'p', 'risk_label': 'low', 'files_referenced': [],
                },
            )

        with (
            patch('orchestrator.dry_run_unblock.invoke_agent', new=AsyncMock(side_effect=_invoke)),
            patch('shared.cli_invoke.asyncio.sleep', new_callable=AsyncMock),
        ):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                usage_gate=gate,
            )

        assert len(calls) == 2
        first, retry = calls
        assert 'resume_session_id' not in retry
        assert retry['prompt'] == first['prompt']
        assert retry['session_id'] != first['session_id']


# ---------------------------------------------------------------------------
# task 2633 step-3: merge-completion risk clamp (RED — clamp not yet implemented)
# ---------------------------------------------------------------------------

class _FakeCompletionEventStore:
    """Fake event_store for the merge-completion risk-clamp tests (task 2633).

    Exposes ``fetch_events_by_type(event_type) -> list[dict]``, matching
    ``orchestrator.event_store.EventStore``'s shape, driven by which task_ids
    are "wired" to a passing ``workflow_verify`` row (condition b) and a
    ``phase_enter(phase='merge')`` row (condition c). ``emit`` is a no-op so
    run_dry_run_unblock's end-of-run ``invocation_end`` emission (guarded by
    ``if event_store and result is not None``) does not raise.
    """

    def __init__(self, *, verify_passed_for=(), review_merge_for=()):
        self.run_id = 'run-test'
        self._verify_passed_for = set(verify_passed_for)
        self._review_merge_for = set(review_merge_for)

    def fetch_events_by_type(self, event_type):
        from orchestrator.event_store import EventType
        if event_type == EventType.workflow_verify:
            return [
                {'task_id': tid, 'phase': None, 'data': {'passed': True}}
                for tid in self._verify_passed_for
            ]
        if event_type == EventType.phase_enter:
            return [
                {'task_id': tid, 'phase': 'merge', 'data': {}}
                for tid in self._review_merge_for
            ]
        return []

    def emit(self, *args, **kwargs):
        pass


class TestMergeCompletionRiskClamp:
    """run_dry_run_unblock clamps risk_label 'low' -> 'human-review-required'
    for a MERGE_VERIFY_RED proposal when
    ``merge_completion_eligible(event_store, task_id)`` is False (task 2633,
    the (b)+(c) generation-time enforcement point — see
    ``orchestrator.merge_lane.completion``).

    RED today (step-3): the clamp does not exist yet in ``run_dry_run_unblock``,
    so ``test_low_risk_clamped_when_eligibility_evidence_missing`` fails — the
    written entry keeps the agent's 'low' label instead of being clamped.
    step-4 adds the clamp and makes all cases in this class pass.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('event_store', [
        None,
        _FakeCompletionEventStore(),  # neither (b) nor (c)
        _FakeCompletionEventStore(verify_passed_for={'42'}),  # (b) only
        _FakeCompletionEventStore(review_merge_for={'42'}),  # (c) only
    ], ids=['no-event-store', 'neither', 'b-only', 'c-only'])
    async def test_low_risk_clamped_when_eligibility_evidence_missing(self, event_store, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.unblock_types import BlockClass

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': ['foo.py'],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='post-merge verify failed',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                event_store=event_store,
                block_class=BlockClass.MERGE_VERIFY_RED,
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'human-review-required', (
            f'expected clamp to human-review-required, got {entry["risk_label"]!r}'
        )
        assert entry['block_class'] == 'merge_verify_red'

    @pytest.mark.asyncio
    async def test_low_risk_not_clamped_when_eligibility_evidence_present(self, tmp_path):
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.unblock_types import BlockClass

        structured = {
            'proposal_text': 'Rebase on main and rerun verify',
            'risk_label': 'low',
            'files_referenced': ['foo.py'],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        event_store = _FakeCompletionEventStore(
            verify_passed_for={'42'}, review_merge_for={'42'},
        )

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='post-merge verify failed',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                event_store=event_store,
                block_class=BlockClass.MERGE_VERIFY_RED,
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'low'
        assert entry['block_class'] == 'merge_verify_red'

    @pytest.mark.asyncio
    async def test_clamp_scoped_to_merge_verify_red_agent_failure_untouched(self, tmp_path):
        """The clamp must NOT fire for block_class=AGENT_FAILURE even with no
        (b)/(c) events — it is scoped to MERGE_VERIFY_RED only, so the
        ordinary agent-block low-risk path stays byte-identical.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock
        from orchestrator.unblock_types import BlockClass

        structured = {
            'proposal_text': 'Fix the bug',
            'risk_label': 'low',
            'files_referenced': ['foo.py'],
        }
        agent_result = _make_agent_result(structured_output=structured)

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        event_store = _FakeCompletionEventStore()  # neither (b) nor (c)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(return_value=agent_result)):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(),
                event_store=event_store,
                block_class=BlockClass.AGENT_FAILURE,
            )

        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        assert entry['risk_label'] == 'low'
        assert entry['block_class'] == 'agent_failure'


# ---------------------------------------------------------------------------
# task 3271 step-1: the per-investigation transcript must survive the run
# ---------------------------------------------------------------------------

# The encoded-project dir the fake transcripts are laid down under (idiom from
# test_transcript_archive_producer_hook.py:33).
ENC = '-home-leo-projX'


def _transcript_writing_invoke(results):
    """Build a fake ``invoke_agent`` that lays down a real transcript file.

    ``invoke_with_cap_retry`` hands ``invoke_fn`` the per-investigation
    ``config_dir`` as a ``Path`` and the ``session_id`` the caller allocated
    (both already pinned by ``TestDryRunResilienceScaffolding``), so the
    side-effect can write ``<config_dir>/projects/<ENC>/<session_id>.jsonl`` —
    exactly the layout ``archive_task_transcripts`` globs — and record which
    session ids and payloads it produced.

    Returns ``(async_side_effect, state)`` where ``state.payloads`` maps each
    allocated session id to the bytes written for it, in call order.
    """
    state = MagicMock()
    state.sessions = []
    state.payloads = {}
    results = list(results)

    async def _side_effect(*_args, **kwargs):
        config_dir = Path(kwargs['config_dir'])
        session_id = kwargs['session_id']
        enc_dir = config_dir / 'projects' / ENC
        enc_dir.mkdir(parents=True, exist_ok=True)
        payload = (
            _json.dumps({'type': 'user', 'session_id': session_id}) + '\n'
        ).encode()
        (enc_dir / f'{session_id}.jsonl').write_bytes(payload)
        state.sessions.append(session_id)
        state.payloads[session_id] = payload
        # Clamp: the wedge path calls twice with the same canned result list.
        return results[min(len(state.sessions) - 1, len(results) - 1)]

    return _side_effect, state


def _archive_enc_of(path: Path, archive_root: Path):
    """Call the REAL legibility pre-filter deriver on *path*.

    Asserting through the miner's own deriver (rather than restating the
    ``<key>/<enc>/<sid>.jsonl`` layout as a string comparison) is what keeps
    this test and ``_enumerate``'s pre-filter from drifting — the drift that
    let this layout constraint go unchecked in the first place. ``scripts/`` is
    installed nowhere and is not on orchestrator's pytest pythonpath, so reuse
    the guarded sys.path insertion idiom of the other cross-package consumers
    (shared/tests/toolcall_markup_corpus_extract.py:86-94). No layering cycle:
    inventory.py is stdlib-only and imports nothing first-party.
    """
    import sys

    scripts_root = Path(__file__).resolve().parents[2] / 'scripts'
    if scripts_root.exists() and str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))
    from legibility.inventory import _archive_enc  # type: ignore[reportMissingImports]

    return _archive_enc(path, archive_root)


class TestDryRunTranscriptArchival:
    """A dry-run-unblock investigation's transcript must outlive its config dir.

    The per-investigation ``TaskConfigDir`` is named ``{task_id}-unblock``, and
    BOTH exit branches lose it today: the normal path ``rmtree``s it, and the
    forensic ``preserve_config_dir`` path merely defers the loss to ``git
    worktree remove --force``. The ``GitOps.cleanup_worktree`` teardown
    backstop cannot cover either, because it composes its target by literal
    f-string ``f'claude-config-{branch}'`` — which never matches the
    ``-unblock`` suffix. So the producer-side archival call is mandatory, not
    redundant, and it must sit ABOVE the preserve/cleanup branch.
    """

    @pytest.mark.asyncio
    async def test_successful_run_archives_transcript_durably(self, tmp_path):
        from shared.transcript_archive import durable_archive_path

        from orchestrator.dry_run_unblock import run_dry_run_unblock

        worktree = tmp_path / 'wt'
        worktree.mkdir()
        project_root = tmp_path / 'proj'

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        side_effect, state = _transcript_writing_invoke(
            [_make_agent_result(structured_output=structured)]
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(side_effect=side_effect)):
            await run_dry_run_unblock(
                task_id='3271',
                worktree=str(worktree),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(
                    project_root=project_root,
                    transcript_archive=TranscriptArchiveConfig(),
                ),
            )

        assert len(state.sessions) == 1, (
            f'Expected exactly one investigation session, got {state.sessions}'
        )
        sid = state.sessions[0]

        # Existing teardown behaviour is untouched: the config dir is gone.
        task_dir = worktree / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], f'Expected config dir cleanup on success, found: {leftover}'

        # …but the transcript survived it, under the durable archive root.
        archive_root = project_root / 'data/orchestrator/agent-transcripts'
        archived = archive_root / '3271' / ENC / f'{sid}.jsonl'
        assert archived.exists(), (
            f'Expected the investigation transcript to be archived durably at '
            f'{archived}; the config dir it lived in has already been removed, '
            f'so this content is otherwise unrecoverable. Archive root tree: '
            f'{sorted(p for p in archive_root.rglob("*")) if archive_root.exists() else "(absent)"}'
        )
        assert archived.read_bytes() == state.payloads[sid]

        # Enumerability: the archive-root-relative parts[1] really is the
        # encoded cwd, so _enumerate's pre-filter ADMITS this file. A subkeyed
        # layout (<task_id>/unblock/<enc>/...) would put the literal 'unblock'
        # here, matching no project prefix, and every archived investigation
        # would be silently skipped by the miner — the same invisibility this
        # fix exists to end, but with the files present on disk.
        assert _archive_enc_of(archived, archive_root) == ENC

        # Locatability via the module's declared SOLE session-id-keyed locator
        # (invariant I-E): the plain-task_id key keeps the investigation
        # reachable by the canonical reader.
        assert durable_archive_path(archive_root, '3271', sid) == archived

    @pytest.mark.asyncio
    async def test_doubly_wedged_run_archives_even_though_config_dir_is_preserved(
        self, tmp_path,
    ):
        """The forensic preserve path does NOT save the transcript.

        It only defers the loss from ``cleanup()`` to ``git worktree remove
        --force``, which no backstop covers for this dir name — so archival
        must happen ABOVE the ``if preserve_config_dir:`` branch. This is also
        the HIGHEST-value case: it fires only on a doubly-wedged investigation,
        exactly the pathology a legibility miner wants the reasoning trace for.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        worktree = tmp_path / 'wt'
        worktree.mkdir()
        project_root = tmp_path / 'proj'

        wedge = _make_agent_result(
            success=False, timed_out=True, transcript_turns=0,
            subtype='error_empty_output', session_id='w1',
        )
        side_effect, state = _transcript_writing_invoke([wedge, wedge])

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with patch('orchestrator.dry_run_unblock.invoke_agent',
                   new=AsyncMock(side_effect=side_effect)):
            await run_dry_run_unblock(
                task_id='3272',
                worktree=str(worktree),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(
                    project_root=project_root,
                    transcript_archive=TranscriptArchiveConfig(),
                ),
            )

        # Two attempts, two freshly-allocated session ids — and the FIRST is
        # the wedge, the diagnostically interesting one. Keying archival on a
        # single session id would discard it; the whole-dir sweep keeps both.
        assert len(state.sessions) == 2, (
            f'Expected the zero-output wedge retry, got sessions {state.sessions}'
        )

        # Existing forensic behaviour intact: the dir is still preserved.
        task_dir = worktree / '.task'
        preserved = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert len(preserved) == 1, (
            f'Expected the config dir to be PRESERVED after a doubly-wedged '
            f'run (forensics), found: {preserved}'
        )

        archive_root = project_root / 'data/orchestrator/agent-transcripts'
        for sid in state.sessions:
            archived = archive_root / '3272' / ENC / f'{sid}.jsonl'
            assert archived.exists(), (
                f'Expected session {sid} archived at {archived} even though the '
                f'config dir was preserved — preservation only defers the loss '
                f'to worktree teardown, which no backstop covers for a '
                f'claude-config-*-unblock dir. Archive root tree: '
                f'{sorted(p for p in archive_root.rglob("*")) if archive_root.exists() else "(absent)"}'
            )
            assert archived.read_bytes() == state.payloads[sid]

    @pytest.mark.asyncio
    async def test_archival_disabled_writes_nothing(self, tmp_path):
        """The fleet-wide off switch must be honoured by EVERY producer.

        ``TranscriptArchiveConfig.enabled`` is documented as "disable
        transcript archival entirely — the _invoke producer hook short-circuits
        and never calls archive_task_transcripts" (config.py:1075-1082). That
        contract is only true fleet-wide if this producer consults the same
        knob, rather than being true-for-two-of-three.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        worktree = tmp_path / 'wt'
        worktree.mkdir()
        project_root = tmp_path / 'proj'

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        side_effect, state = _transcript_writing_invoke(
            [_make_agent_result(structured_output=structured)]
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with (
            patch('orchestrator.dry_run_unblock.invoke_agent',
                  new=AsyncMock(side_effect=side_effect)),
            patch('orchestrator.dry_run_unblock.archive_task_transcripts',
                  new=MagicMock(return_value=0)) as mock_archive,
        ):
            await run_dry_run_unblock(
                task_id='3273',
                worktree=str(worktree),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(
                    project_root=project_root,
                    transcript_archive=TranscriptArchiveConfig(enabled=False),
                ),
            )

        # The transcript really was produced — so a passing assertion below is
        # a genuine short-circuit, not an empty run with nothing to archive.
        assert len(state.sessions) == 1

        # Pin the SHORT-CIRCUIT itself, not merely an empty result: the
        # disabled path must not even spin up the archiver's worker thread.
        assert not mock_archive.called, (
            f'archive_task_transcripts must not be called when '
            f'transcript_archive.enabled is False; got calls: '
            f'{mock_archive.call_args_list}'
        )

        # …and it leaves zero on-disk trace. _archive_one only ever mkdirs
        # per-file, so a genuine short-circuit means the archive root is never
        # even created.
        archive_root = project_root / 'data/orchestrator/agent-transcripts'
        assert not archive_root.exists(), (
            f'Expected no archive root at all with archival disabled, found: '
            f'{sorted(p for p in archive_root.rglob("*"))}'
        )

        # Disabling archival must not change teardown.
        task_dir = worktree / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], f'Expected config dir cleanup on success, found: {leftover}'

    @pytest.mark.asyncio
    async def test_archival_failure_neither_breaks_the_run_nor_skips_teardown(
        self, tmp_path, caplog,
    ):
        """A raising archiver must not replace the run's result or its cleanup.

        The hook's ``except Exception`` exists for exactly this: it sits in a
        ``finally`` that may be unwinding an in-flight exception, so an archival
        error must be logged as a structured fact and swallowed, never
        propagated. And because the hook was inserted AHEAD of teardown, the
        second property matters just as much — ``config_dir.cleanup()`` must
        still run afterwards. (``archive_task_transcripts`` is total by
        contract, so this drives the defense-in-depth branch directly rather
        than hoping the real helper misbehaves.)
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        worktree = tmp_path / 'wt'
        worktree.mkdir()
        project_root = tmp_path / 'proj'

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        side_effect, state = _transcript_writing_invoke(
            [_make_agent_result(structured_output=structured)]
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'),
            patch('orchestrator.dry_run_unblock.invoke_agent',
                  new=AsyncMock(side_effect=side_effect)),
            patch('orchestrator.dry_run_unblock.archive_task_transcripts',
                  new=MagicMock(side_effect=OSError('boom'))) as mock_archive,
        ):
            await run_dry_run_unblock(
                task_id='3274',
                worktree=str(worktree),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(
                    project_root=project_root,
                    transcript_archive=TranscriptArchiveConfig(),
                ),
            )

        assert mock_archive.called, 'archival must have been attempted'
        assert len(state.sessions) == 1

        # (a) The run's own result is intact — the archival error did not
        # replace it, and the proposal still reached the scheduler.
        entry = scheduler.update_task.call_args.args[1]['dry_run_proposals'][0]
        # The success shape carries no explicit 'status' (it defaults to 'ok'
        # downstream) — so pin the substantive fields instead of a sentinel.
        assert entry.get('status', 'ok') == 'ok'
        assert entry['proposal_text'] == 'Rebase on main'
        assert entry['risk_label'] == 'low'

        # Loud, not silent: a structured WARNING names the failure.
        assert any(
            'transcript archival failed' in rec.message
            and rec.levelno == logging.WARNING
            for rec in caplog.records
        ), f'Expected an archival-failure WARNING, got: {[r.message for r in caplog.records]}'

        # (b) Teardown still ran. This is the property most likely to regress
        # silently, since the archival hook was inserted ahead of it.
        task_dir = worktree / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], (
            f'A failed archival must not skip config-dir teardown (the dir holds '
            f'.credentials.json); found: {leftover}'
        )

    @pytest.mark.asyncio
    async def test_cancelled_archival_still_reaps_the_config_dir(self, tmp_path):
        """CancelledError propagates — but must not take teardown down with it.

        The archival ``await`` is the FIRST await point in this ``finally``, and
        its ``except asyncio.CancelledError: raise`` is deliberate (cooperative
        cancellation is a ``BaseException`` and must propagate). Under loop
        teardown / SIGTERM that re-raise would, unnested, skip the
        preserve-or-cleanup branch below it and strand a config dir containing
        ``.credentials.json`` — a regression created purely by inserting a new
        await ahead of teardown. The hook is nested in its own ``try/finally``
        so cleanup runs either way.
        """
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        worktree = tmp_path / 'wt'
        worktree.mkdir()
        project_root = tmp_path / 'proj'

        structured = {
            'proposal_text': 'Rebase on main',
            'risk_label': 'low',
            'files_referenced': [],
        }
        side_effect, _state = _transcript_writing_invoke(
            [_make_agent_result(structured_output=structured)]
        )

        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with (
            patch('orchestrator.dry_run_unblock.invoke_agent',
                  new=AsyncMock(side_effect=side_effect)),
            patch('orchestrator.dry_run_unblock.archive_task_transcripts',
                  new=MagicMock(side_effect=asyncio.CancelledError())),
            pytest.raises(asyncio.CancelledError),
        ):
            await run_dry_run_unblock(
                task_id='3275',
                worktree=str(worktree),
                reason='verify exhausted',
                detail='',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(
                    project_root=project_root,
                    transcript_archive=TranscriptArchiveConfig(),
                ),
            )

        task_dir = worktree / '.task'
        leftover = list(task_dir.glob('claude-config-*-unblock')) if task_dir.exists() else []
        assert leftover == [], (
            f'Cancellation must still reap the per-investigation config dir — it '
            f'holds .credentials.json and was unconditionally cleaned up before '
            f'the archival hook was inserted ahead of teardown; found: {leftover}'
        )


# ---------------------------------------------------------------------------
# task 5361 step-5: the investigation prompt carries the task's own text
# ---------------------------------------------------------------------------

_TASK_DOC = {
    'id': '42',
    'title': 'Rebase the verify lane',
    'description': 'The lane drifted from main and verify now fails on import.',
    'details': 'Repro: run verify against main tip.',
    'metadata': {
        'files': ['orchestrator/src/orchestrator/workflow.py'],
        'model_overrides': {'unblock_auto': {'model': 'opus'}},
    },
}

_CONTENTLESS_TASK_DOC = {'id': '42', 'status': 'blocked'}


class _TaskDocScheduler:
    """Scheduler fake whose ``get_task`` returns a FULL task document.

    ``_RecordingScheduler`` returns only ``{'metadata': ...}`` — enough for
    route resolution, which is all the fetch was ever used for.  Set
    *get_task_error* to model a fused-memory hiccup that RAISES, or
    *returns_none* to model the real ``scheduler.get_task``, which catches its
    own exceptions and returns ``None`` on failure or absence.

    *returns_none* is a separate flag rather than ``task_doc=None`` because the
    ``task_doc if task_doc is not None else _TASK_DOC`` default makes ``None``
    mean "use the default doc".
    """

    def __init__(self, task_doc=None, *, get_task_error=None, returns_none=False):
        self._task_doc = task_doc if task_doc is not None else _TASK_DOC
        self._get_task_error = get_task_error
        self._returns_none = returns_none
        self.update_task = AsyncMock(return_value=True)

    async def get_task(self, task_id):
        if self._get_task_error is not None:
            raise self._get_task_error
        if self._returns_none:
            return None
        return dict(self._task_doc)


_LOW_RISK_PROPOSAL = {
    'proposal_text': 'Rebase on main and rerun verify',
    'risk_label': 'low',
    'files_referenced': [],
}


def _investigation_kwargs(tmp_path, scheduler, config=None, **overrides) -> dict:
    """The ``run_dry_run_unblock`` arguments of one investigation of task 42.

    *overrides* replace or add keyword arguments.
    """
    return {
        'task_id': '42',
        'worktree': str(tmp_path),
        'reason': 'verify exhausted',
        'detail': 'All 5 attempts timed out',
        'scheduler': scheduler,
        'mcp': MagicMock(),
        'config': config if config is not None else _make_config(),
        **overrides,
    }


async def _capture_investigation_call(tmp_path, scheduler, config=None, **overrides) -> dict:
    """Run one investigation and return the kwargs handed to the agent.

    *overrides* replace or add ``run_dry_run_unblock`` keyword arguments.
    """
    from orchestrator.dry_run_unblock import run_dry_run_unblock

    agent_result = _make_agent_result(structured_output=dict(_LOW_RISK_PROPOSAL))
    mock_invoke = AsyncMock(return_value=agent_result)
    investigation = _investigation_kwargs(tmp_path, scheduler, config, **overrides)
    with patch('orchestrator.dry_run_unblock.invoke_agent', new=mock_invoke):
        await run_dry_run_unblock(**investigation)
    assert mock_invoke.call_args is not None, 'the investigation never reached the agent'
    return dict(mock_invoke.call_args.kwargs)


async def _capture_investigation_prompt(tmp_path, scheduler, **overrides) -> str:
    """Run one investigation and return the prompt handed to the agent."""
    return (await _capture_investigation_call(tmp_path, scheduler, **overrides))['prompt']


def _reviews_directory_line(prompt: str) -> str:
    return next(line for line in prompt.splitlines() if line.startswith('**Reviews directory:**'))


class TestPromptCarriesTaskContext:
    """The investigator was asked to judge a block it could not read.

    The prompt carried only the block reason and a clipped detail — never the
    task's own title, description or details, and never the declared file
    footprint that SKILL.md's `human-review-required` trigger ("outside the
    architect's declared file scope") must be judged against.
    """

    @pytest.mark.asyncio
    async def test_prompt_carries_task_title_description_and_details(self, tmp_path):
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler())

        assert 'Rebase the verify lane' in prompt, prompt
        assert 'The lane drifted from main and verify now fails on import.' in prompt, prompt
        assert 'Repro: run verify against main tip.' in prompt, prompt

    @pytest.mark.asyncio
    async def test_prompt_carries_declared_file_footprint(self, tmp_path):
        """The list the `human-review-required` scope-creep trigger is judged against."""
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler())

        assert 'orchestrator/src/orchestrator/workflow.py' in prompt, prompt

    @pytest.mark.asyncio
    async def test_prompt_still_carries_the_four_original_fields(self, tmp_path):
        """The fix is additive — it must not regress what the prompt already had."""
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler())

        assert '42' in prompt, prompt
        assert str(tmp_path) in prompt, prompt
        assert 'verify exhausted' in prompt, prompt
        assert 'All 5 attempts timed out' in prompt, prompt
        assert 'Investigate and emit your structured proposal.' in prompt, prompt

    @pytest.mark.asyncio
    async def test_prompt_names_the_task_scoped_reviews_directory(self, tmp_path):
        """Reviewer verdicts live in the task root, which no lane `.task/` link reaches."""
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler())

        reviews_dir = TaskArtifacts.for_task(tmp_path, '42').artifact_path('reviews')
        assert f'**Reviews directory:** {reviews_dir}' in prompt.splitlines(), prompt
        assert str(tmp_path / '.task' / 'reviews') not in prompt, prompt

    @pytest.mark.asyncio
    async def test_prompt_says_which_task_state_is_not_under_the_task_dir(self, tmp_path):
        """All nine census sightings of fk-a6083fb7ed86 were unblock-auto
        investigators reading `<worktree>/.task/metadata.json`, which no lane
        link exposes. The note must point at where this investigator reads
        that state, since its prompt does not carry it."""
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler())

        assert UNLINKED_TASK_STATE_GUIDANCE in prompt, prompt
        start = prompt.index(UNLINKED_TASK_STATE_GUIDANCE)
        paragraph = prompt[start:].split('\n\n', 1)[0]
        assert 'mcp__fused-memory__get_task' in paragraph, paragraph

    @pytest.mark.asyncio
    async def test_prompt_names_the_reviews_directory_its_caller_chose(self, tmp_path):
        """The dispatching workflow decides which root holds its reviews (an
        eval-mode worktree keeps them in its lane root), so its choice wins."""
        chosen = tmp_path / 'lane-root' / 'reviews'
        prompt = await _capture_investigation_prompt(
            tmp_path, _TaskDocScheduler(), reviews_dir=chosen,
        )

        assert _reviews_directory_line(prompt) == f'**Reviews directory:** {chosen}', prompt

    @pytest.mark.asyncio
    async def test_unroutable_task_id_degrades_only_the_reviews_line(self, tmp_path):
        """A task id no task root can be named for costs the investigator its
        reviews path, never the investigation."""
        prompt = await _capture_investigation_prompt(tmp_path, _TaskDocScheduler(), task_id='4 2')

        assert _reviews_directory_line(prompt).startswith(
            "**Reviews directory:** (unavailable: invalid task id '4 2'"
        ), prompt

    @pytest.mark.asyncio
    async def test_oversized_task_text_is_bounded_and_marked(self, tmp_path):
        """An oversized task record must not blow the investigation's budget.

        Asserted by length against the module's declared cap, not by exact
        prose, and the repo's truncation marker must be present so the clip is
        visible to the reading agent rather than silent — the failure mode the
        160/120-char block-`detail` clips already exhibit.
        """
        import re

        from orchestrator.dry_run_unblock import _TASK_TEXT_FIELD_CHARS

        oversized = 'x' * 20000
        scheduler = _TaskDocScheduler({**_TASK_DOC, 'description': oversized})
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)

        assert _TASK_TEXT_FIELD_CHARS < 20000, 'the cap must bound a 20000-char field'
        assert oversized not in prompt, 'the 20000-char description was not capped'
        assert '... [' in prompt and 'truncated] ...' in prompt, prompt

        longest_run = max((len(m) for m in re.findall('x+', prompt)), default=0)
        assert longest_run <= _TASK_TEXT_FIELD_CHARS, (
            f'rendered description must be capped at {_TASK_TEXT_FIELD_CHARS} '
            f'chars; found a run of {longest_run}'
        )

    @pytest.mark.asyncio
    async def test_failed_task_fetch_is_marked_not_silently_omitted(self, tmp_path):
        """Loud over silent: the investigator must be able to tell "this task
        has no description" from "we could not fetch it".

        Matched against the module's own marker constant rather than a guessed
        substring: `tmp_path` embeds the test's own name and is interpolated
        into the prompt as `Worktree:`, so a single bare word ('unavailable')
        passes spuriously against the temp directory.
        """
        from orchestrator.dry_run_unblock import _TASK_UNAVAILABLE_MARKER

        scheduler = _TaskDocScheduler(get_task_error=RuntimeError('fused-memory down'))
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)

        assert _TASK_UNAVAILABLE_MARKER in prompt, prompt
        # Still a well-formed prompt — degradation is additive, not destructive.
        assert 'Investigate and emit your structured proposal.' in prompt, prompt
        assert 'verify exhausted' in prompt, prompt


# ---------------------------------------------------------------------------
# task 5361 step-9: the task-fetch fallback is loud, and visible on the entry
# ---------------------------------------------------------------------------

def _persisted_entry(scheduler):
    """The proposal entry from the ``append=True`` persist call.

    Filtered rather than read off the last call: route resolution mirrors
    ``metadata.routing`` through a SECOND ``update_task``, and the trim write
    is a third — see ``_assert_one_proposal_persist``.
    """
    persists = [
        c for c in scheduler.update_task.call_args_list
        if c.kwargs.get('append') is True
    ]
    assert len(persists) == 1, (
        f'expected exactly one persist call; got {scheduler.update_task.call_args_list}'
    )
    return persists[0].args[1]['dry_run_proposals'][0]


async def _run_with_scheduler(tmp_path, scheduler) -> None:
    from orchestrator.dry_run_unblock import run_dry_run_unblock

    agent_result = _make_agent_result(structured_output={
        'proposal_text': 'Rebase on main and rerun verify',
        'risk_label': 'low',
        'files_referenced': [],
    })
    with patch('orchestrator.dry_run_unblock.invoke_agent',
               new=AsyncMock(return_value=agent_result)):
        await run_dry_run_unblock(
            task_id='42',
            worktree=str(tmp_path),
            reason='verify exhausted',
            detail='All 5 attempts timed out',
            scheduler=scheduler,
            mcp=MagicMock(),
            config=_make_config(),
        )


class TestTaskFetchFallbackIsLoud:
    """A failed task fetch used to be swallowed by a bare `except Exception`.

    It silently dropped BOTH the task text and the task's
    `model_overrides['unblock_auto']` routing pin, with no log at any level
    and nothing on the persisted entry — so an operator reviewing
    `metadata.dry_run_proposals[-1]` could not tell a degraded investigation
    from a healthy one.
    """

    @pytest.mark.asyncio
    async def test_raising_fetch_warns(self, tmp_path, caplog):
        scheduler = _TaskDocScheduler(get_task_error=RuntimeError('fused-memory down'))

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _run_with_scheduler(tmp_path, scheduler)

        matching = [
            r for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == 'orchestrator.dry_run_unblock'
            and 'task fetch failed' in r.getMessage()
        ]
        assert len(matching) == 1, (
            f'Expected one WARNING naming the failed task fetch; got records: '
            f'{[(r.name, r.getMessage()) for r in caplog.records]}'
        )
        message = matching[0].getMessage()
        assert '42' in message, message
        assert 'fused-memory down' in message, message

    @pytest.mark.asyncio
    async def test_raising_fetch_stamps_the_flag_on_the_entry(self, tmp_path):
        scheduler = _TaskDocScheduler(get_task_error=RuntimeError('fused-memory down'))
        await _run_with_scheduler(tmp_path, scheduler)

        entry = _persisted_entry(scheduler)
        assert entry['task_context_unavailable'] is True, entry

    @pytest.mark.asyncio
    async def test_non_awaitable_get_task_also_warns_and_stamps(self, tmp_path, caplog):
        """The MagicMock-scheduler shape used across this suite.

        Its `get_task` is not awaitable, so awaiting it raises TypeError — this
        shape has been taking the silent fallback path all along.
        """
        scheduler = MagicMock()
        scheduler.update_task = AsyncMock(return_value=True)

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _run_with_scheduler(tmp_path, scheduler)

        assert any(
            r.levelno == logging.WARNING
            and r.name == 'orchestrator.dry_run_unblock'
            and 'task fetch failed' in r.getMessage()
            for r in caplog.records
        ), f'{[(r.name, r.getMessage()) for r in caplog.records]}'
        assert _persisted_entry(scheduler)['task_context_unavailable'] is True

    @pytest.mark.asyncio
    async def test_healthy_path_carries_the_flag_as_false(self, tmp_path):
        """SHAPE PARITY — always present, never absent, matching the convention
        `_failure_diagnostics` already sets. A consumer must never have to
        distinguish 'absent key' from 'old entry' from 'healthy'."""
        scheduler = _TaskDocScheduler()
        await _run_with_scheduler(tmp_path, scheduler)

        entry = _persisted_entry(scheduler)
        assert 'task_context_unavailable' in entry, entry
        assert entry['task_context_unavailable'] is False, entry


# ---------------------------------------------------------------------------
# task 5361 step-12: the DOMINANT degraded path is a falsy result, not a raise
# ---------------------------------------------------------------------------

class TestFalsyFetchIsAlsoLoud:
    """`scheduler.get_task` is documented to return ``None`` on failure OR
    absence, and it catches its own exceptions — so an MCP timeout, a
    malformed reply and a deleted task all arrive as ``None``, never as a
    raise.  Keying the loudness on the exception therefore left the dominant
    degraded path exactly as silent as before: the prompt said
    `_TASK_UNAVAILABLE_MARKER` while the entry said ``task_context_unavailable:
    False``.
    """

    @pytest.mark.asyncio
    async def test_falsy_fetch_warns(self, tmp_path, caplog):
        scheduler = _TaskDocScheduler(returns_none=True)

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _run_with_scheduler(tmp_path, scheduler)

        matching = [
            r for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == 'orchestrator.dry_run_unblock'
            and 'task fetch failed' in r.getMessage()
        ]
        assert len(matching) == 1, (
            f'Expected one WARNING naming the failed task fetch; got records: '
            f'{[(r.name, r.getMessage()) for r in caplog.records]}'
        )
        assert '42' in matching[0].getMessage(), matching[0].getMessage()

    @pytest.mark.asyncio
    async def test_falsy_fetch_stamps_the_flag_on_the_entry(self, tmp_path):
        scheduler = _TaskDocScheduler(returns_none=True)
        await _run_with_scheduler(tmp_path, scheduler)

        assert _persisted_entry(scheduler)['task_context_unavailable'] is True

    @pytest.mark.asyncio
    async def test_prompt_and_entry_agree_when_degraded(self, tmp_path):
        """THE COHERENCE INVARIANT — the durable form of this bug.

        One investigation produces both surfaces, so they cannot disagree: if
        the prompt tells the investigator the task record is unavailable, the
        entry an operator reads must say the same thing.
        """
        from orchestrator.dry_run_unblock import _TASK_UNAVAILABLE_MARKER

        scheduler = _TaskDocScheduler(returns_none=True)
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)
        entry = _persisted_entry(scheduler)

        assert _TASK_UNAVAILABLE_MARKER in prompt, prompt
        assert entry['task_context_unavailable'] is True, entry

    @pytest.mark.asyncio
    async def test_prompt_and_entry_agree_when_healthy(self, tmp_path):
        """The other side of the invariant, so it cannot be satisfied by
        stamping ``True`` unconditionally."""
        from orchestrator.dry_run_unblock import _TASK_UNAVAILABLE_MARKER

        scheduler = _TaskDocScheduler()
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)
        entry = _persisted_entry(scheduler)

        assert _TASK_UNAVAILABLE_MARKER not in prompt, prompt
        assert entry['task_context_unavailable'] is False, entry


# ---------------------------------------------------------------------------
# task 5361 amendment: the THIRD state — a record that told us nothing
# ---------------------------------------------------------------------------

class TestContentlessTaskRecordIsAlsoDegraded:
    """Between "full record" and "fetch failed" sits a record with nothing in it.

    It used to render as the empty string: the prompt carried neither task text
    nor a marker — just a blank gap the investigator would read as "this task
    has no description" — while the entry stamped
    ``task_context_unavailable: False``.  That is the same ambiguity
    `TestFalsyFetchIsAlsoLoud` exists to eliminate, one level in.
    """

    @pytest.mark.asyncio
    async def test_prompt_and_entry_agree_when_the_record_is_empty(self, tmp_path):
        """The coherence invariant, extended to the third state."""
        from orchestrator.dry_run_unblock import (
            _TASK_EMPTY_MARKER,
            _TASK_UNAVAILABLE_MARKER,
        )

        scheduler = _TaskDocScheduler(task_doc=_CONTENTLESS_TASK_DOC)
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)
        entry = _persisted_entry(scheduler)

        assert _TASK_EMPTY_MARKER in prompt, prompt
        assert entry['task_context_unavailable'] is True, entry
        # A DISTINCT marker: the fetch succeeded, so telling the investigator
        # it failed would be a different lie from the one being fixed.
        assert _TASK_UNAVAILABLE_MARKER not in prompt, prompt

    @pytest.mark.asyncio
    async def test_empty_record_warns_once_without_claiming_a_failed_fetch(
        self, tmp_path, caplog,
    ):
        scheduler = _TaskDocScheduler(task_doc=_CONTENTLESS_TASK_DOC)
        _init_git_repo(tmp_path)

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _run_with_scheduler(tmp_path, scheduler)

        messages = [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and r.name == 'orchestrator.dry_run_unblock'
        ]
        assert len(messages) == 1, messages
        assert '42' in messages[0], messages[0]
        assert 'task fetch failed' not in messages[0], messages[0]

    @pytest.mark.asyncio
    async def test_non_dict_metadata_degrades_rather_than_losing_the_run(self, tmp_path):
        """`(task.get('metadata') or {}).get('files')` raised AttributeError on a
        non-dict, escaping to the outer handler and downgrading a WORKING
        investigation to `investigation_failed`.  Degrading loudly is the whole
        point of the surrounding change; crashing is the opposite of it."""
        scheduler = _TaskDocScheduler(task_doc={**_TASK_DOC, 'metadata': 'not-a-dict'})
        prompt = await _capture_investigation_prompt(tmp_path, scheduler)
        entry = _persisted_entry(scheduler)

        assert 'Rebase the verify lane' in prompt, prompt
        assert entry.get('status') != 'investigation_failed', entry
        assert entry['task_context_unavailable'] is False, entry


class TestSkillPromptExplainsEveryTaskBlockState:
    """The investigator reads ``skills/unblock-auto/SKILL.md`` — its system
    prompt — to interpret the task block ``dry_run_unblock.py::_task_context``
    renders into its user prompt, so the two must stay aligned.  This guard is
    that alignment mechanism.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('make_scheduler', 'state_phrases'), [
        pytest.param(
            _TaskDocScheduler,
            {'**Title:**', '**Description:**', '**Details:**', '**Declared files:**'},
            id='healthy',
        ),
        pytest.param(
            lambda: _TaskDocScheduler(returns_none=True),
            {_TASK_UNAVAILABLE_STATE},
            id='fetch_failed',
        ),
        pytest.param(
            lambda: _TaskDocScheduler(task_doc=_CONTENTLESS_TASK_DOC),
            {_TASK_EMPTY_STATE},
            id='record_empty',
        ),
    ])
    async def test_system_prompt_explains_the_task_block(
        self, tmp_path, make_scheduler, state_phrases,
    ):
        kwargs = await _capture_investigation_call(tmp_path, make_scheduler())
        user, system = kwargs['prompt'], kwargs['system_prompt']

        unrendered = sorted(p for p in state_phrases if p not in user)
        assert not unrendered, f'the renderer no longer emits {unrendered}\n{user}'

        labels = set(re.findall(r'\*\*[^*\n]+?:\*\*', user))
        unexplained = sorted(p for p in labels | state_phrases if p not in system)
        assert not unexplained, (
            f'the user prompt carries {unexplained} but the unblock-auto '
            f'system prompt never explains them'
        )


_MUTATING_GIT_SUBCOMMANDS = frozenset({
    'branch', 'tag', 'checkout', 'switch', 'reset', 'commit', 'merge',
    'rebase', 'stash', 'worktree', 'push', 'pull', 'fetch', 'clean',
    'restore', 'add', 'rm', 'mv', 'apply', 'am', 'cherry-pick', 'revert',
    'update-ref', 'config',
})


_FILE_WRITING_GIT_FLAGS: dict[str, tuple[str, ...]] = {
    'diff': ('--output',),
    'log': ('--output',),
    'show': ('--output',),
}


# The behaviours the host's user settings file supplied before the
# investigation stopped reading it, and that it still relies on.
_PINNED_INVESTIGATION_ENV = {
    'CLAUDE_CODE_FORCE_SESSION_PERSISTENCE': '1',
    'DISABLE_AUTO_COMPACT': '1',
}


async def _capture_investigation_spawn(tmp_path, config=None) -> tuple[list[str], dict[str, str]]:
    """Run one investigation through the real ``invoke_agent`` and return the
    argv and env its CLI would be spawned with.

    The pinned env vars are removed from this process's environment first, so
    the captured env shows what the investigation supplies, not what the
    test's own shell happened to inherit.
    """
    from orchestrator.dry_run_unblock import run_dry_run_unblock

    spawns: list[tuple[list[str], dict[str, str]]] = []

    async def recording_runner(cmd, cwd, env, **kwargs) -> SubprocessResult:
        spawns.append((list(cmd), dict(env)))
        return SubprocessResult(
            stdout=_json.dumps({
                'result': 'ok',
                'is_error': False,
                'subtype': 'success',
                'total_cost_usd': 0.01,
                'num_turns': 1,
                'session_id': 'spawn-capture',
                'structured_output': _LOW_RISK_PROPOSAL,
            }),
            stderr='',
            returncode=0,
            duration_ms=1,
        )

    mcp = MagicMock()
    mcp.mcp_config_json.return_value = {'mcpServers': {}}
    with (
        patch.dict(os.environ),
        patch(
            'orchestrator.dry_run_unblock.invoke_agent',
            new=functools.partial(invoke_agent, runner=recording_runner),
        ),
    ):
        for name in _PINNED_INVESTIGATION_ENV:
            os.environ.pop(name, None)
        await run_dry_run_unblock(
            **_investigation_kwargs(tmp_path, _TaskDocScheduler(), config, mcp=mcp),
        )
    assert len(spawns) == 1, f'expected exactly one CLI spawn; got {len(spawns)}'
    return spawns[0]


def _bash_rule_matches(rule: str, command: str) -> bool:
    """Whether the ``Bash(...)`` permission *rule* matches *command*: a trailing
    ``:*`` makes a prefix rule, and any other ``*`` is a wildcard."""
    match = re.fullmatch(r'Bash\((.+)\)', rule)
    if match is None:
        return False
    content = match.group(1)
    if content.endswith(':*') and '*' not in content[:-2]:
        prefix = content[:-2]
        return command == prefix or command.startswith(f'{prefix} ')
    pattern = '.*'.join(re.escape(part) for part in content.split('*'))
    return re.fullmatch(pattern, command) is not None


def _allowed_git_subcommands(allowed_tools: list[str]) -> set[str]:
    return {
        match.group(1)
        for entry in allowed_tools
        if (match := re.fullmatch(r'Bash\(git (\S+):\*\)', entry))
    }


def _flag_values(argv: list[str], flag: str) -> list[str]:
    """Every token after *flag* up to the next ``--`` flag."""
    start = argv.index(flag) + 1
    values = []
    for token in argv[start:]:
        if token.startswith('--'):
            break
        values.append(token)
    return values


class TestInvestigationPermissionEnvelope:
    """The dry run's read-only promise must be enforced by the CLI, not advised.

    Under the inherited ``bypassPermissions`` the allowlist binds nothing and
    only deny rules hold, so ``git -C <wt> commit`` slipped past
    ``Bash(git commit:*)`` and ``NotebookEdit`` was never denied at all.
    """

    @pytest.mark.asyncio
    async def test_investigation_runs_under_dont_ask_not_bypass(self, tmp_path):
        argv, _ = await _capture_investigation_spawn(tmp_path)

        assert argv[argv.index('--permission-mode') + 1] == 'dontAsk', argv

    @pytest.mark.asyncio
    async def test_every_builtin_file_writing_tool_is_denied(self, tmp_path):
        argv, _ = await _capture_investigation_spawn(tmp_path)

        denied = set(_flag_values(argv, '--disallowed-tools'))
        missing = sorted({'Edit', 'Write', 'NotebookEdit'} - denied)
        assert not missing, f'file-writing tools not denied: {missing}'

    @pytest.mark.asyncio
    async def test_no_git_subcommand_the_envelope_allows_can_mutate(self, tmp_path):
        kwargs = await _capture_investigation_call(tmp_path, _TaskDocScheduler())

        allowed_subs = _allowed_git_subcommands(kwargs['allowed_tools'])
        assert allowed_subs, kwargs['allowed_tools']
        mutating = sorted(allowed_subs & _MUTATING_GIT_SUBCOMMANDS)
        assert not mutating, f'the envelope grants mutation-capable git subcommands: {mutating}'

    @pytest.mark.asyncio
    async def test_a_file_writing_flag_of_an_allowed_git_subcommand_is_denied_anywhere(
        self, tmp_path,
    ):
        """A read-only subcommand still writes any reachable path through
        ``--output``, and a prefix allow rule admits the flag in any position."""
        kwargs = await _capture_investigation_call(tmp_path, _TaskDocScheduler())

        writes = [
            f'git {sub} --stat {flag}=out.txt'
            for sub in sorted(_allowed_git_subcommands(kwargs['allowed_tools']))
            for flag in _FILE_WRITING_GIT_FLAGS.get(sub, ())
        ]
        assert writes, 'the envelope grants no subcommand with a known file-writing flag'
        undenied = [
            command for command in writes
            if not any(_bash_rule_matches(rule, command) for rule in kwargs['disallowed_tools'])
        ]
        assert not undenied, f'file-writing git forms the envelope does not deny: {undenied}'


class TestEnvelopeAdmitsTheBlockDiagnosisReads:
    """After task 8704 the investigator still had these reads denied under
    dontAsk (task 12149). It needs them to answer "is this commit on main?"
    for an unattributable already-done block, and "does main's tree hold this
    path?" for a post-merge verify failure."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize('command', [
        'git merge-base --is-ancestor 2d4d70982ac3 main',
        'git ls-tree -r --name-only main -- fused-memory/tests/test_plan_cap_alarm.py',
    ])
    async def test_the_envelope_admits_the_read(self, tmp_path, command):
        kwargs = await _capture_investigation_call(tmp_path, _TaskDocScheduler())

        assert _admitted(command, kwargs), (
            f'the envelope denies {command!r}; allowed_tools={kwargs["allowed_tools"]}'
        )


@pytest.fixture
def landlock_backend():
    """Prefer landlock for one test, restoring the process-global backend and refusal dedup after."""
    saved = sandbox_dispatch.get_backend()
    sandbox_dispatch.reset_escalation_dedupe()
    sandbox_dispatch.set_backend('landlock')
    yield
    sandbox_dispatch.set_backend(saved)
    sandbox_dispatch.reset_escalation_dedupe()


def _landlock_writable_grants(argv: list[str]) -> list[Path]:
    inner_start = argv.index('--')
    return [Path(argv[i + 1]) for i in range(inner_start) if argv[i] == '--writable']


class TestInvestigationIsConfined:
    """The CLI matches deny rules against raw command text, so a quoted
    ``--outp''ut=F`` passes them; the OS sandbox is the write boundary."""

    @pytest.mark.asyncio
    async def test_enabled_sandbox_confines_the_investigation_to_its_task_dir(
        self, tmp_path, landlock_backend,
    ):
        with patch('orchestrator.agents.landlock.is_landlock_available', return_value=True):
            kwargs = await _capture_investigation_call(
                tmp_path, _TaskDocScheduler(), config=_make_config(sandbox_enabled=True),
            )
            argv = sandbox_dispatch.wrap_command(
                ['claude'], kwargs['cwd'], kwargs['sandbox_modules'], kwargs.get('sandbox_extras'),
            )

        assert kwargs['sandbox_modules'] == []
        assert not kwargs.get('sandbox_extras')
        grants = _landlock_writable_grants(argv)
        assert grants == [tmp_path.resolve() / '.task']
        assert Path(kwargs['config_dir']).resolve().is_relative_to(grants[0])

    @pytest.mark.asyncio
    async def test_disabled_sandbox_leaves_the_investigation_unconfined(self, tmp_path):
        kwargs = await _capture_investigation_call(
            tmp_path, _TaskDocScheduler(), config=_make_config(sandbox_enabled=False),
        )

        assert kwargs['sandbox_modules'] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize('backend', ['codex', 'gemini', 'pi'])
    async def test_only_the_claude_backend_is_confined_by_the_os_sandbox(self, tmp_path, backend):
        kwargs = await _capture_investigation_call(
            tmp_path, _TaskDocScheduler(), config=_make_config(sandbox_enabled=True, backend=backend),
        )

        assert kwargs['sandbox_modules'] is None

    @pytest.mark.asyncio
    async def test_an_unavailable_sandbox_refuses_the_launch(self, tmp_path, landlock_backend):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        scheduler = _TaskDocScheduler()
        mock_invoke = AsyncMock(return_value=_make_agent_result())
        with (
            patch('orchestrator.agents.landlock.is_landlock_available', return_value=False),
            patch('orchestrator.dry_run_unblock.invoke_agent', new=mock_invoke),
        ):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='All 5 attempts timed out',
                scheduler=scheduler,
                mcp=MagicMock(),
                config=_make_config(sandbox_enabled=True),
            )

        mock_invoke.assert_not_called()
        entry = _persisted_entry(scheduler)
        assert entry['status'] == 'investigation_failed'
        assert entry['risk_label'] == 'human-review-required'
        assert 'unconfined' in entry['proposal_text']

    @pytest.mark.asyncio
    async def test_a_refused_dry_run_leaves_the_outage_escalation_to_the_role_dispatches(
        self, tmp_path, landlock_backend,
    ):
        from orchestrator.dry_run_unblock import run_dry_run_unblock

        with (
            patch('orchestrator.agents.landlock.is_landlock_available', return_value=False),
            patch('orchestrator.dry_run_unblock.invoke_agent', new=AsyncMock()),
        ):
            await run_dry_run_unblock(
                task_id='42',
                worktree=str(tmp_path),
                reason='verify exhausted',
                detail='All 5 attempts timed out',
                scheduler=_TaskDocScheduler(),
                mcp=MagicMock(),
                config=_make_config(sandbox_enabled=True),
            )
            with pytest.raises(sandbox_dispatch.SandboxUnavailable) as refusal:
                sandbox_dispatch.resolve_backend_or_refuse()

        assert refusal.value.should_escalate is True

    @pytest.mark.asyncio
    async def test_backend_none_is_the_escape_hatch_and_runs_unconfined(self, tmp_path, landlock_backend, caplog):
        sandbox_dispatch.set_backend('none')
        with caplog.at_level(logging.WARNING, logger='orchestrator.agents.sandbox_dispatch'):
            kwargs = await _capture_investigation_call(
                tmp_path, _TaskDocScheduler(), config=_make_config(sandbox_enabled=True),
            )

        assert kwargs['sandbox_modules'] is None
        assert any('UNSANDBOXED' in record.getMessage() for record in caplog.records)


class TestInvestigationReadsNoAmbientSettings:
    """The per-investigation config dir symlinks the host's settings files, and
    the cwd is the blocked task's own worktree, whose ``.claude/`` settings the
    task under investigation may have written: any settings source would merge
    its allow rules into the dontAsk envelope."""

    @pytest.mark.asyncio
    async def test_the_unsandboxed_spawn_reads_no_settings_file(self, tmp_path):
        argv, _ = await _capture_investigation_spawn(
            tmp_path, config=_make_config(sandbox_enabled=False),
        )

        assert '--setting-sources' in argv, argv
        assert argv[argv.index('--setting-sources') + 1] == '', argv

    @pytest.mark.asyncio
    async def test_the_sandboxed_spawn_reads_no_settings_file(self, tmp_path, landlock_backend):
        """The sandboxed path builds its own argv, so it is pinned separately."""
        with patch('orchestrator.agents.landlock.is_landlock_available', return_value=True):
            argv, _ = await _capture_investigation_spawn(
                tmp_path, config=_make_config(sandbox_enabled=True),
            )

        assert '--setting-sources' in argv, argv
        assert argv[argv.index('--setting-sources') + 1] == '', argv

    @pytest.mark.asyncio
    async def test_the_spawn_keeps_what_the_settings_file_used_to_supply(self, tmp_path):
        """The watchdog and the zero-output retry read the transcript, and
        compaction stays off as before."""
        _, env = await _capture_investigation_spawn(tmp_path)

        pinned = {name: env.get(name) for name in _PINNED_INVESTIGATION_ENV}
        assert pinned == _PINNED_INVESTIGATION_ENV


_FENCE = re.compile(r'^```(\w*)\n(.*?)^```', re.MULTILINE | re.DOTALL)
_DATA_FENCE_LANGUAGES = frozenset({'json', 'yaml', 'yml', 'toml'})
_SHELL_COMMENT = re.compile(r'(^|\s)#.*$')
_INLINE_SPAN = re.compile(r'`([^`\n]+)`')
_LEADING_NAME = re.compile(r'[A-Za-z][\w-]*')
_PLACEHOLDER = re.compile(r'<[^<>\s]+>')
_SHELL_COMPOSITION = re.compile(r'\$\(|`|&&|\|\||[;|<>]')


def _instructed_calls(skill: str) -> list[str]:
    """Every tool call and shell command *skill* tells the investigator to run.

    Every fence is read whatever its language tag, except one tagged with a
    data format, which shows output rather than instructing a call.
    """
    calls = [
        _SHELL_COMMENT.sub('', line).strip()
        for lang, body in _FENCE.findall(skill) if lang not in _DATA_FENCE_LANGUAGES
        for line in body.splitlines()
    ]
    prose = _FENCE.sub('', skill)
    calls += [span for span in _INLINE_SPAN.findall(prose) if span.startswith('git ')]
    return [call for call in calls if call]


def _admitted(call: str, kwargs: dict) -> bool:
    """Whether the envelope admits *call*: a tool call by its tool's name, a
    shell command by an allow rule that no deny rule overrides.

    A ``Bash`` rule never admits a composed command as a whole, so
    substitution, operators and redirection leave it unadmitted.  A
    ``<placeholder>`` is the skill's notation for a value, not a redirection.
    """
    name = _LEADING_NAME.match(call)
    if name is not None and name.group() in kwargs['allowed_tools']:
        return True
    command = _PLACEHOLDER.sub('VALUE', call)
    if _SHELL_COMPOSITION.search(command):
        return False
    return any(
        _bash_rule_matches(rule, command) for rule in kwargs['allowed_tools']
    ) and not any(_bash_rule_matches(rule, command) for rule in kwargs['disallowed_tools'])


class TestSkillCommandsFitTheEnvelope:
    """Under dontAsk a skill command outside the allowlist is denied without a
    prompt, which silently degrades the investigation rather than failing it."""

    @pytest.mark.asyncio
    async def test_every_call_the_skill_instructs_is_admitted_by_the_envelope(
        self, tmp_path,
    ):
        kwargs = await _capture_investigation_call(tmp_path, _TaskDocScheduler())

        calls = _instructed_calls(kwargs['system_prompt'])
        assert any(call.startswith('git ') for call in calls), (
            f'no git command extracted from the unblock-auto skill: {calls}'
        )
        unadmitted = [call for call in calls if not _admitted(call, kwargs)]
        assert not unadmitted, (
            f'the unblock-auto skill instructs calls its envelope denies: {unadmitted}'
        )


_GRANTED_TOOLS_ENTRIES = re.compile(r'^\*\*Granted tools:\*\* (?P<entries>.+?)\. ', re.MULTILINE)


def _granted_tools_listed(prompt: str) -> list[str] | None:
    match = _GRANTED_TOOLS_ENTRIES.search(prompt)
    return match['entries'].split(', ') if match else None


class TestPromptNamesTheGrantedTools:
    """Under dontAsk the investigator could not see its own allowlist, so it kept
    retrying `cat`/`head`/`grep` Bash calls the CLI denies every time (task 8704)."""

    @pytest.mark.asyncio
    async def test_prompt_lists_exactly_the_tools_the_envelope_grants(self, tmp_path):
        kwargs = await _capture_investigation_call(tmp_path, _TaskDocScheduler())
        listed = _granted_tools_listed(kwargs['prompt'])
        assert listed is not None, kwargs['prompt']

        granted = set(kwargs['allowed_tools'])
        assert set(listed) == granted, (
            f'granted but not listed: {sorted(granted - set(listed))}; '
            f'listed but not granted: {sorted(set(listed) - granted)}'
        )


# ---------------------------------------------------------------------------
# task 3125 guard (2): a re-block the latest proposal already covers is not
# re-investigated, and the coverage key survives a rebase onto a moved main.
# State is read through the public scheduler.get_task only.
# ---------------------------------------------------------------------------

_COVER_TASK_ID = '3125'


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit_file(repo: Path, name: str, text: str, message: str) -> str:
    """Commit one named file; never `git add .`, which would sweep in the
    investigation's `.task/` config dir."""
    (repo / name).write_text(text)
    _git(repo, 'add', name)
    _git(repo, 'commit', '-m', message)
    return _git(repo, 'rev-parse', 'HEAD')


def _feature_repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    repo.mkdir()
    _init_git_repo(repo)
    _git(repo, 'checkout', '-b', 'feature')
    _commit_file(repo, 'extra.txt', 'feature work\n', 'feature commit')
    return repo


def _advance_main_and_rebase(repo: Path) -> str:
    before = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', 'main')
    _commit_file(repo, 'unrelated.txt', 'main moved on\n', 'advance main')
    _git(repo, 'checkout', 'feature')
    _git(repo, 'rebase', 'main')
    after = _git(repo, 'rev-parse', 'HEAD')
    assert after != before, 'test precondition: the rebase must move HEAD'
    return after


def _proposal_result(risk_label: str = 'human-review-required'):
    return _make_agent_result(structured_output={
        'proposal_text': 'Re-spec the task',
        'risk_label': risk_label,
        'files_referenced': [],
    })


async def _investigate(
    worktree: Path, scheduler, *, reason: str,
    risk_label: str = 'human-review-required', invoke: AsyncMock | None = None,
    config=None, event_store=None,
) -> AsyncMock:
    from orchestrator.dry_run_unblock import run_dry_run_unblock

    if invoke is None:
        invoke = AsyncMock(return_value=_proposal_result(risk_label))
    with patch('orchestrator.dry_run_unblock.invoke_agent', new=invoke):
        await run_dry_run_unblock(
            task_id=_COVER_TASK_ID,
            worktree=str(worktree),
            reason=reason,
            detail='',
            scheduler=scheduler,
            mcp=MagicMock(),
            config=config if config is not None else _make_config(),
            event_store=event_store,
        )
    return invoke


async def _proposals(scheduler) -> list[dict]:
    task = await scheduler.get_task(_COVER_TASK_ID)
    return task['metadata']['dry_run_proposals']


def _fresh_scheduler() -> _RecordingScheduler:
    return _RecordingScheduler({'dry_run_proposals': [], 'files': ['src/foo.py']})


class _ReaffirmRejectingScheduler(_RecordingScheduler):
    """Once armed, rejects the default-merge rewrite of dry_run_proposals.

    That rewrite is the covered skip's re-stamp; the additive entry append
    still lands, so an investigation_failed fallback would show up.
    """

    reject_reaffirm = False

    async def update_task(self, task_id, metadata, *, append=False, metadata_mode=None):
        is_rewrite = metadata_mode is None and not append and 'dry_run_proposals' in metadata
        if self.reject_reaffirm and is_rewrite:
            raise RuntimeError('scheduler rejected the re-stamp')
        return await super().update_task(
            task_id, metadata, append=append, metadata_mode=metadata_mode,
        )


def _phase_skipped_emits(event_store: MagicMock) -> list:
    from orchestrator.event_store import EventType

    return [
        c for c in event_store.emit.call_args_list
        if c.args and c.args[0] == EventType.phase_skipped
    ]


class TestPriorInvestigationCoversReblock:
    @pytest.mark.asyncio
    async def test_entry_stamps_branch_patch_id(self, tmp_path):
        from orchestrator.dry_run_unblock import DRY_RUN_PROPOSAL_SCHEMA

        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()

        await _investigate(repo, scheduler, reason='verify exhausted')

        latest = (await _proposals(scheduler))[-1]
        assert isinstance(latest.get('branch_patch_id'), str)
        assert latest['branch_patch_id']
        assert 'branch_patch_id' not in DRY_RUN_PROPOSAL_SCHEMA['properties']

    @pytest.mark.asyncio
    async def test_same_content_same_reason_is_not_reinvestigated(self, tmp_path):
        """The skip re-affirms the entry's currency for the briefing's
        last_blocked_at check without touching the age b3_gate reads."""
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        first = dict((await _proposals(scheduler))[-1])
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 1
        proposals = await _proposals(scheduler)
        assert len(proposals) == 1
        assert (
            datetime.fromisoformat(proposals[-1]['timestamp'])
            > datetime.fromisoformat(first['timestamp'])
        )
        assert proposals[-1]['investigated_at'] == first['investigated_at']

    @pytest.mark.asyncio
    async def test_covered_skip_is_recorded_as_an_event(self, tmp_path):
        """A skipped re-block costs nothing, so its event is what keeps a
        re-block loop countable."""
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        event_store = MagicMock()
        event_store.run_id = 'run-3125'

        await _investigate(
            repo, scheduler, reason='verify exhausted', event_store=event_store,
        )
        assert _phase_skipped_emits(event_store) == []
        covering = (await _proposals(scheduler))[-1]
        await _investigate(
            repo, scheduler, reason='verify exhausted', event_store=event_store,
        )

        skips = _phase_skipped_emits(event_store)
        assert len(skips) == 1, skips
        assert skips[0].kwargs['task_id'] == _COVER_TASK_ID
        assert skips[0].kwargs['phase'] == 'blocked'
        assert skips[0].kwargs['role'] == 'unblock_auto'
        assert skips[0].kwargs['data'] == {
            'reason': 'dry_run_covered',
            'block_reason': 'verify exhausted',
            'branch_patch_id': covering['branch_patch_id'],
            'covering_investigated_at': covering['investigated_at'],
        }

    @pytest.mark.asyncio
    async def test_failed_restamp_still_skips(self, tmp_path, caplog):
        repo = _feature_repo(tmp_path)
        scheduler = _ReaffirmRejectingScheduler(
            {'dry_run_proposals': [], 'files': ['src/foo.py']},
        )
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        before = await _proposals(scheduler)
        scheduler.reject_reaffirm = True
        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        warnings = _dry_run_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert 'scheduler rejected the re-stamp' in warnings[0], warnings[0]
        assert invoke.await_count == 1
        assert await _proposals(scheduler) == before

    @pytest.mark.asyncio
    async def test_rebase_onto_advanced_main_is_not_reinvestigated(self, tmp_path):
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        _advance_main_and_rebase(repo)
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 1

    @pytest.mark.asyncio
    async def test_rebase_during_investigation_is_not_reinvestigated(self, tmp_path):
        """The entry is stamped from the dispatch-time capture; a rebase while
        the agent runs leaves the patch-id, and so the coverage, intact."""
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()

        def _rebase_then_answer(*_args, **_kwargs):
            _advance_main_and_rebase(repo)
            return _proposal_result()

        rebasing = AsyncMock(side_effect=_rebase_then_answer)
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=rebasing)
        second = await _investigate(repo, scheduler, reason='verify exhausted')

        assert rebasing.await_count == 1
        assert second.await_count == 0

    @pytest.mark.asyncio
    async def test_new_branch_content_is_reinvestigated(self, tmp_path):
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        _commit_file(repo, 'more.txt', 'more feature work\n', 'second feature commit')
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 2

    @pytest.mark.asyncio
    async def test_different_block_reason_is_reinvestigated(self, tmp_path):
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        await _investigate(
            repo, scheduler, reason='Steward re-escalated to human', invoke=invoke,
        )

        assert invoke.await_count == 2

    @pytest.mark.asyncio
    async def test_empty_branch_is_an_identity(self, tmp_path):
        repo = tmp_path / 'repo'
        repo.mkdir()
        _init_git_repo(repo)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 1

    @pytest.mark.asyncio
    async def test_legacy_entry_without_patch_id_does_not_cover(self, tmp_path):
        repo = _feature_repo(tmp_path)
        scheduler = _RecordingScheduler({
            'dry_run_proposals': [{
                'proposal_text': 'written before branch_patch_id existed',
                'risk_label': 'human-review-required',
                'files_referenced': [],
                'block_reason': 'verify exhausted',
                'investigated_at': '2026-01-01T00:00:00+00:00',
                'timestamp': '2026-01-01T00:00:00+00:00',
            }],
            'files': ['src/foo.py'],
        })

        invoke = await _investigate(repo, scheduler, reason='verify exhausted')

        assert invoke.await_count == 1

    @pytest.mark.asyncio
    async def test_unknown_identity_fails_open(self, tmp_path):
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        await _investigate(tmp_path, scheduler, reason='verify exhausted', invoke=invoke)
        await _investigate(tmp_path, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 2

    @pytest.mark.asyncio
    async def test_infra_failure_entry_does_not_cover(self, tmp_path):
        """infra_failure is the producer's 'retryable, not a conclusion' shape."""
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        rejected = AsyncMock(return_value=_make_agent_result(
            success=False,
            subtype='error_cli_input_rejected',
            output='Agent produced no output',
            cost_usd=0.0,
            stderr='Error: Input must be provided either through stdin or as a prompt argument\n',
            structured_output=None,
        ))

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=rejected)
        assert (await _proposals(scheduler))[-1]['status'] == 'infra_failure'
        invoked_by_first_run = rejected.await_count
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=rejected)

        assert rejected.await_count > invoked_by_first_run

    @pytest.mark.asyncio
    async def test_low_risk_entry_covers_only_the_same_head(self, tmp_path):
        """b3_gate.check_proposal step 6 aborts when HEAD has moved, so a low
        proposal has to be re-anchored after a rebase to stay consumable."""
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result('low'))

        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        assert (await _proposals(scheduler))[-1]['risk_label'] == 'low'
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
        assert invoke.await_count == 1

        _advance_main_and_rebase(repo)
        await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 2


# ---------------------------------------------------------------------------
# task 3125 review fix: when the branch identity cannot be captured, coverage
# dedup is off for that run, and the run says so at WARNING.
# ---------------------------------------------------------------------------

def _trunk_only_repo(tmp_path: Path) -> Path:
    """A real repo with no `main` ref, so `git diff main...HEAD` exits non-zero."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    _init_git_repo(repo)
    _git(repo, 'branch', '-m', 'main', 'trunk')
    return repo


def _dry_run_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and r.name == 'orchestrator.dry_run_unblock'
    ]


class TestBranchPatchIdFailureIsLoud:
    @pytest.mark.asyncio
    async def test_missing_main_ref_warns_and_still_investigates(self, tmp_path, caplog):
        repo = _trunk_only_repo(tmp_path)
        scheduler = _fresh_scheduler()

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            invoke = await _investigate(repo, scheduler, reason='verify exhausted')

        warnings = _dry_run_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert _COVER_TASK_ID in warnings[0], warnings[0]
        assert str(repo) in warnings[0], warnings[0]
        assert 'main' in warnings[0], warnings[0]
        assert invoke.await_count == 1
        assert (await _proposals(scheduler))[-1]['branch_patch_id'] is None

    @pytest.mark.asyncio
    async def test_git_spawn_exception_warns_and_still_investigates(self, tmp_path, caplog):
        repo = _feature_repo(tmp_path)
        scheduler = _fresh_scheduler()
        no_git = AsyncMock(side_effect=FileNotFoundError('git not found'))

        with (
            patch('orchestrator.dry_run_unblock.run_git', new=no_git),
            caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'),
        ):
            invoke = await _investigate(repo, scheduler, reason='verify exhausted')

        warnings = _dry_run_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert _COVER_TASK_ID in warnings[0], warnings[0]
        assert str(repo) in warnings[0], warnings[0]
        assert 'git not found' in warnings[0], warnings[0]
        assert invoke.await_count == 1
        assert (await _proposals(scheduler))[-1]['branch_patch_id'] is None

    @pytest.mark.asyncio
    async def test_unknown_identity_never_skips(self, tmp_path, caplog):
        repo = _trunk_only_repo(tmp_path)
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)
            await _investigate(repo, scheduler, reason='verify exhausted', invoke=invoke)

        assert invoke.await_count == 2
        assert len(_dry_run_warnings(caplog)) == 2, _dry_run_warnings(caplog)

    @pytest.mark.asyncio
    async def test_configured_main_branch_is_the_base(self, tmp_path, caplog):
        """A project whose trunk is not named `main` keeps coverage dedup on."""
        repo = _trunk_only_repo(tmp_path)
        trunk_sha = _git(repo, 'rev-parse', 'trunk')
        scheduler = _fresh_scheduler()
        invoke = AsyncMock(return_value=_proposal_result())
        config = _make_config(main_branch='trunk')

        with caplog.at_level(logging.WARNING, logger='orchestrator.dry_run_unblock'):
            await _investigate(
                repo, scheduler, reason='verify exhausted', invoke=invoke, config=config,
            )
            await _investigate(
                repo, scheduler, reason='verify exhausted', invoke=invoke, config=config,
            )

        assert _dry_run_warnings(caplog) == []
        latest = (await _proposals(scheduler))[-1]
        assert latest['branch_patch_id'] is not None
        assert latest['main_sha'] == trunk_sha
        assert invoke.await_count == 1
