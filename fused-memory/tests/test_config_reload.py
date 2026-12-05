"""Tests for fused-memory's green-tier config hot-reload engine + MCP tool.

Ports the orchestrator's proven config-hot-reload engine + tool contract
(orchestrator/config.py apply_reload/diff_config/_iter_leaves/_set_leaf and
escalation/server.py reload_config) into fused-memory, per task 2718 /
plans/fused-memory-restart-survey-2026-07-17.md task τ (finding A3).

The contract under test is the machine-checked disposition report
``{reloaded, config_path, applied, restart_required, unchanged, error}`` —
not prose.
"""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml
from _config_overlay_files import calibration, write_overlay
from pydantic import ValidationError

from fused_memory.config.overlay import OVERLAY_ENV_VAR
from fused_memory.config.reload import (
    RELOADABLE_FIELDS,
    _iter_leaves,
    apply_reload,
    diff_config,
)
from fused_memory.config.schema import (
    ConsolidationAutoConfig,
    EntityMintConfig,
    FusedMemoryConfig,
    PackSweepConfig,
    ReconciliationConfig,
)
from fused_memory.live_workflow_thresholds import DEFAULT_MAX_WORKTREE_AGE_HOURS
from fused_memory.pack_bounds import PACK_MAX_ITEMS
from fused_memory.server.entity_mint_authz import resolve_entity_mint_authorization
from fused_memory.server.mem0_update_authz import resolve_mem0_update_authorization
from fused_memory.server.near_duplicate_guard import (
    resolve_near_dup_guard_enabled,
    resolve_near_dup_threshold,
)
from fused_memory.server.tools import create_mcp_server

pytestmark = pytest.mark.medium


def _edit_yaml(path: Path, dotted_leaf: str, value: Any) -> None:
    """Rewrite one dotted leaf on the YAML file at *path*, preserving the rest.

    Ported from escalation/tests/test_reload_config_integration.py._edit_yaml.
    """
    data = yaml.safe_load(path.read_text()) or {}
    node = data
    parts = dotted_leaf.split('.')
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    path.write_text(yaml.safe_dump(data))


@pytest.fixture(autouse=True)
def _pin_config_path(tmp_path, monkeypatch):
    """Pin CONFIG_PATH at a missing file so a bare ``FusedMemoryConfig()`` loads
    pure defaults deterministically (mirrors test_config_schema.py), independent
    of any ``config/config.yaml`` in the test cwd.

    Tool tests that need a real on-disk config re-point CONFIG_PATH themselves;
    a later ``monkeypatch.setenv`` in the test body wins over this default.
    """
    monkeypatch.setenv('CONFIG_PATH', str(tmp_path / 'missing.yaml'))


class TestDiffConfig:
    """The pure diff engine buckets every differing leaf by allowlist membership."""

    def test_reloadable_fields_are_all_real_leaves(self):
        """Every dotted path in RELOADABLE_FIELDS resolves to a real config leaf.

        Computes the leaf-path set from a freshly-built FusedMemoryConfig and
        asserts RELOADABLE_FIELDS is a subset — catches typos / stale paths.
        """
        leaf_paths = {path for path, _ in _iter_leaves(FusedMemoryConfig())}
        missing = RELOADABLE_FIELDS - leaf_paths
        assert not missing, f'RELOADABLE_FIELDS names non-existent leaves: {missing}'

    def test_allowlisted_leaf_lands_in_applied_candidates(self):
        """A differing ALLOWLISTED leaf lands in applied_candidates with {old,new}."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.reconciliation.stale_run_recovery_seconds
        # Bypass validation on the submodel to stage a differing value.
        object.__setattr__(fresh.reconciliation, 'stale_run_recovery_seconds', old + 1)

        d = diff_config(live, fresh)

        assert d.applied_candidates['reconciliation.stale_run_recovery_seconds'] == {
            'old': old,
            'new': old + 1,
        }
        assert 'reconciliation.stale_run_recovery_seconds' not in d.restart_required

    def test_non_allowlisted_leaf_lands_in_restart_required(self):
        """A differing NON-allowlisted leaf lands in restart_required."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.task_metadata.enforce
        object.__setattr__(fresh.task_metadata, 'enforce', not old)

        d = diff_config(live, fresh)

        assert d.restart_required['task_metadata.enforce'] == {'old': old, 'new': not old}
        assert 'task_metadata.enforce' not in d.applied_candidates

    def test_equal_leaves_tallied_unchanged(self):
        """Leaves equal between the two configs are counted in ``unchanged``."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()

        d = diff_config(live, fresh)

        # Two identical default configs: nothing bucketed, everything unchanged.
        assert d.applied_candidates == {}
        assert d.restart_required == {}
        assert d.unchanged > 0

    def test_topic_guard_clusters_leaf_is_green_tier_applied_candidate(self):
        """The topic-guard clusters leaf is green-tier (task 2845): a changed value
        buckets as an applied_candidate, NOT restart_required — the whole
        list[ProceduralTopicCluster] is compared as ONE atomic leaf, mirroring the
        sibling near-dup knobs' hot-reload coverage."""
        path = 'reconciliation.procedural_knowledge_topic_guard_clusters'
        assert path in RELOADABLE_FIELDS, f'{path} must be allowlisted for hot-reload'

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.reconciliation.procedural_knowledge_topic_guard_clusters
        assert old, 'default must seed a non-empty clusters list'
        # Operator clears the clusters -> a differing value on the same leaf.
        object.__setattr__(fresh.reconciliation, 'procedural_knowledge_topic_guard_clusters', [])

        d = diff_config(live, fresh)

        assert path in d.applied_candidates
        assert d.applied_candidates[path] == {'old': old, 'new': []}
        assert path not in d.restart_required

    def test_topic_cluster_autoseed_leaf_is_green_tier_applied_candidate(self):
        """The derived-cluster kill switch is green-tier (task 3135): both the
        seed and the guard merge read it live, so a flip buckets as an
        applied_candidate, NOT restart_required."""
        path = 'reconciliation.procedural_knowledge_topic_cluster_autoseed_enabled'
        assert path in RELOADABLE_FIELDS, f'{path} must be allowlisted for hot-reload'

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        assert live.reconciliation.procedural_knowledge_topic_cluster_autoseed_enabled is True
        object.__setattr__(
            fresh.reconciliation, 'procedural_knowledge_topic_cluster_autoseed_enabled', False
        )

        d = diff_config(live, fresh)

        assert path in d.applied_candidates
        assert d.applied_candidates[path] == {'old': True, 'new': False}
        assert path not in d.restart_required

    def test_topic_cluster_retired_leaf_is_green_tier_applied_candidate(self):
        """The per-topic derived-cluster kill switch is green-tier: the seed and
        the guard merge read it live, so retiring a misfiring cluster is a
        reload_config, NOT a restart."""
        path = 'reconciliation.procedural_knowledge_topic_cluster_autoseed_retired'
        assert path in RELOADABLE_FIELDS, f'{path} must be allowlisted for hot-reload'

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        retired = {'dark_factory': ['worktree-stale-base-premise-verification']}
        object.__setattr__(
            fresh.reconciliation, 'procedural_knowledge_topic_cluster_autoseed_retired', retired
        )

        d = diff_config(live, fresh)

        assert path in d.applied_candidates
        assert d.applied_candidates[path] == {'old': {}, 'new': retired}
        assert path not in d.restart_required


class TestDiffConfigOptionalSubmodels:
    """diff_config / apply_reload tolerate an OPTIONAL submodel field toggling
    between None and populated across a reload — the structural-asymmetry the
    reviewer flagged (task 2718 review esc-2718-1).

    ``taskmaster: TaskmasterConfig | None`` (default None) and
    ``usage_cap: UsageCapConfig | None`` (default a populated submodel) are the
    two nullable submodels on FusedMemoryConfig. Because ``_iter_leaves`` decides
    descent from the DECLARED annotation (descend only into a bare, non-Optional
    BaseModel), a nullable submodel is always compared WHOLE — so ``_iter_leaves``
    yields identical leaf-path sets for live and fresh regardless of nullability
    state, and a None<->populated toggle produces exactly ONE whole-object
    restart_required entry rather than a KeyError or a scatter of half-missing
    ``name.<sub>`` sub-paths.
    """

    def test_opposite_toggles_bucket_whole_without_crash(self):
        from fused_memory.config.schema import TaskmasterConfig

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        assert live.taskmaster is None  # default
        old_usage_cap = live.usage_cap
        assert old_usage_cap is not None  # default-populated submodel

        # Toggle BOTH optional submodels in OPPOSITE directions in one diff, so a
        # leaf-path-set divergence is forced from both sides at once.
        new_tm = TaskmasterConfig()
        object.__setattr__(fresh, 'taskmaster', new_tm)  # None -> populated
        object.__setattr__(fresh, 'usage_cap', None)  # populated -> None

        # (a) NO-CRASH: the structural asymmetry no longer raises KeyError.
        d = diff_config(live, fresh)

        # (b) BOTH bucketed under restart_required as WHOLE atomic leaves.
        assert d.restart_required['taskmaster'] == {'old': None, 'new': new_tm}
        assert d.restart_required['usage_cap'] == {'old': old_usage_cap, 'new': None}
        # (c) Neither optional-submodel path is an applied candidate (restart-only).
        assert 'taskmaster' not in d.applied_candidates
        assert 'usage_cap' not in d.applied_candidates
        # (d) NO descended optional sub-paths leak as keys — compared whole.
        all_keys = set(d.restart_required) | set(d.applied_candidates)
        assert not any(
            k.startswith('taskmaster.') or k.startswith('usage_cap.') for k in all_keys
        ), f'optional submodel sub-paths leaked: {sorted(all_keys)}'

        # (e) END-TO-END: apply_reload reports both under restart_required, applies
        # nothing (neither is allowlisted), and leaves ``live`` untouched.
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert report['applied'] == {}
        assert report['error'] is None
        assert 'taskmaster' in report['restart_required']
        assert 'usage_cap' in report['restart_required']
        assert live.taskmaster is None
        assert live.usage_cap is old_usage_cap


class TestApplyReload:
    """apply_reload applies allowlisted leaves in place with hybrid re-validation."""

    def test_happy_applies_green_leaf_and_flags_red_leaf(self):
        """A green leaf is applied to ``live`` in place; a red leaf is reported
        restart_required and left untouched — both dispositions in one call."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old_green = live.reconciliation.stale_run_recovery_seconds
        old_red = live.task_metadata.enforce
        object.__setattr__(fresh.reconciliation, 'stale_run_recovery_seconds', old_green + 5)
        object.__setattr__(fresh.task_metadata, 'enforce', not old_red)

        report = apply_reload(live, fresh)

        assert report['reloaded'] is True
        assert report['applied'] == {
            'reconciliation.stale_run_recovery_seconds': {
                'old': old_green,
                'new': old_green + 5,
            }
        }
        assert report['restart_required'] == {
            'task_metadata.enforce': {'old': old_red, 'new': not old_red}
        }
        assert report['error'] is None
        assert isinstance(report['unchanged'], int) and report['unchanged'] > 0
        # Live green leaf mutated; live red leaf NOT mutated.
        assert live.reconciliation.stale_run_recovery_seconds == old_green + 5
        assert live.task_metadata.enforce == old_red

    def test_reconciliation_submodel_identity_preserved(self):
        """The live.reconciliation object is the SAME instance before and after
        apply, so held references (e.g. ReconciliationHarness.config) observe the
        in-place mutation with no reconstruction."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old_green = live.reconciliation.stale_run_recovery_seconds
        object.__setattr__(fresh.reconciliation, 'stale_run_recovery_seconds', old_green + 1)
        recon_before = live.reconciliation

        apply_reload(live, fresh)

        assert live.reconciliation is recon_before
        assert recon_before.stale_run_recovery_seconds == old_green + 1

    def test_rollback_on_hybrid_invariant(self):
        """A fresh whose applied leaf violates a field invariant only after the
        whole-config re-validation triggers a synchronous full rollback: the
        report is a fail-closed error and ``live`` is left byte-identical."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old_green = live.reconciliation.stale_run_recovery_seconds
        # 0 violates the field's gt=0, but only surfaces at whole-config
        # re-validation (object.__setattr__ bypasses per-write validation).
        object.__setattr__(fresh.reconciliation, 'stale_run_recovery_seconds', 0)

        report = apply_reload(live, fresh)

        assert report['reloaded'] is False
        assert report['applied'] == {}
        assert isinstance(report['error'], str)
        assert report['error'].startswith('hybrid-invariant')
        # Flagship leaf restored — live untouched after rollback.
        assert live.reconciliation.stale_run_recovery_seconds == old_green


class TestNestedAllowlistedSubmodel:
    """The engine descends into a nested submodel only where the allowlist names a leaf under it."""

    def test_only_the_allowlisted_nested_submodel_yields_per_leaf_paths(self):
        leaves = {path for path, _ in _iter_leaves(FusedMemoryConfig())}

        assert {path for path in leaves if path.count('.') >= 2} == {
            f'curator.pack_sweep.{name}' for name in PackSweepConfig.model_fields
        }
        assert 'curator.pack_sweep' not in leaves
        assert {'curator.janitor', 'embedder.providers'} <= leaves

    def test_a_nested_leaf_is_applied_to_the_existing_submodel_in_place(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.curator.pack_sweep, 'max_judge_calls_per_run', 7)
        held = live.curator.pack_sweep

        report = apply_reload(live, fresh)

        assert report['reloaded'] is True
        assert report['applied'] == {
            'curator.pack_sweep.max_judge_calls_per_run': {'old': 25, 'new': 7},
        }
        assert live.curator.pack_sweep is held
        assert held.max_judge_calls_per_run == 7

    def test_a_nested_leaf_breaking_its_bound_rolls_back(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.curator.pack_sweep, 'max_pack_items', PACK_MAX_ITEMS + 1)

        report = apply_reload(live, fresh)

        assert report['reloaded'] is False
        assert report['applied'] == {}
        assert report['error'].startswith('hybrid-invariant')
        assert live.curator.pack_sweep.max_pack_items == PACK_MAX_ITEMS


class TestBehaviorChangesWithoutRestart:
    """The user-observable signal: a live consumer's behavior changes after an
    in-place apply_reload, with no reconstruction — proven on the real near-dup
    guard resolvers that read ``memory_service.config.reconciliation.*`` live."""

    def test_guard_enabled_flip_observed_by_live_resolver(self):
        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        # Baseline: default True, and the live resolver agrees.
        assert (
            memory_service.config.reconciliation.procedural_knowledge_near_dup_guard_enabled
            is True
        )
        assert resolve_near_dup_guard_enabled(memory_service) is True

        fresh = FusedMemoryConfig()
        object.__setattr__(
            fresh.reconciliation, 'procedural_knowledge_near_dup_guard_enabled', False
        )

        report = apply_reload(memory_service.config, fresh)

        assert 'reconciliation.procedural_knowledge_near_dup_guard_enabled' in report['applied']
        # The live resolver observes the in-place mutation without a restart.
        assert resolve_near_dup_guard_enabled(memory_service) is False

    def test_threshold_flip_observed_by_live_resolver(self):
        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        old = memory_service.config.reconciliation.procedural_knowledge_near_dup_threshold
        assert resolve_near_dup_threshold(memory_service) == old

        new_val = 0.5 if old != 0.5 else 0.7
        fresh = FusedMemoryConfig()
        object.__setattr__(
            fresh.reconciliation, 'procedural_knowledge_near_dup_threshold', new_val
        )

        report = apply_reload(memory_service.config, fresh)

        assert 'reconciliation.procedural_knowledge_near_dup_threshold' in report['applied']
        assert resolve_near_dup_threshold(memory_service) == new_val


class TestReloadConfigTool:
    """The reload_config MCP tool re-reads the process's own CONFIG_PATH and
    returns the machine-checked disposition report, mutating only green leaves."""

    @pytest.mark.asyncio
    async def test_tool_applies_green_leaf_and_flags_red_leaf(self, tmp_path, monkeypatch):
        config_yaml = tmp_path / 'config.yaml'
        # Baseline on-disk config: an explicit green leaf; red leaf left default.
        config_yaml.write_text(
            yaml.safe_dump({'reconciliation': {'stale_run_recovery_seconds': 1800}})
        )
        monkeypatch.setenv('CONFIG_PATH', str(config_yaml))

        svc = AsyncMock()
        svc.config = FusedMemoryConfig()
        old_green = svc.config.reconciliation.stale_run_recovery_seconds
        assert svc.config.task_metadata.enforce is False  # baseline red leaf

        # Edit one green (allowlisted) + one red (restart-only) leaf on disk.
        _edit_yaml(config_yaml, 'reconciliation.stale_run_recovery_seconds', old_green + 1)
        _edit_yaml(config_yaml, 'task_metadata.enforce', True)

        server = create_mcp_server(svc)
        result = await server._tool_manager.call_tool('reload_config', {})

        assert result['reloaded'] is True
        assert result['config_path'] == str(config_yaml)
        assert result['applied'] == {
            'reconciliation.stale_run_recovery_seconds': {'old': old_green, 'new': old_green + 1}
        }
        assert result['restart_required'] == {
            'task_metadata.enforce': {'old': False, 'new': True}
        }
        assert result['error'] is None
        # Live config: green leaf mutated in place; red leaf NOT mutated.
        assert svc.config.reconciliation.stale_run_recovery_seconds == old_green + 1
        assert svc.config.task_metadata.enforce is False

    @pytest.mark.asyncio
    async def test_tool_fails_closed_on_invalid_config_reread(self, tmp_path, monkeypatch):
        """A CONFIG_PATH that re-reads as invalid yields a fail-closed report with
        the live config left completely untouched — never a half-applied reload."""
        # Build a VALID live config first (the autouse fixture points CONFIG_PATH
        # at a missing file → pure valid defaults), then capture the flagship leaf.
        svc = AsyncMock()
        svc.config = FusedMemoryConfig()
        flagship_before = svc.config.reconciliation.stale_run_recovery_seconds

        # Now point CONFIG_PATH at a yaml that RE-READS as invalid (gt=0 violated).
        bad_yaml = tmp_path / 'bad.yaml'
        bad_yaml.write_text(
            yaml.safe_dump({'reconciliation': {'stale_run_recovery_seconds': 0}})
        )
        monkeypatch.setenv('CONFIG_PATH', str(bad_yaml))

        server = create_mcp_server(svc)
        result = await server._tool_manager.call_tool('reload_config', {})

        assert result['reloaded'] is False
        assert isinstance(result['error'], str) and result['error']
        assert result['applied'] == {}
        assert result['config_path'] == str(bad_yaml)
        # Live config completely untouched — no apply on the load-failure path.
        assert svc.config.reconciliation.stale_run_recovery_seconds == flagship_before

    @pytest.mark.asyncio
    async def test_tool_fails_closed_on_load_timeout(self, monkeypatch):
        """A slow / hanging config re-read is bounded by ``asyncio.wait_for``: the
        tool returns a fail-closed 'timed out' report with the live config left
        untouched — never blocking the event loop or half-applying a reload.

        Exercises the REAL ``asyncio.wait_for`` timeout branch (distinct from the
        invalid-config ``except Exception`` branch above) by making the thread-off
        re-read hang and shrinking the tool's timeout so the bound trips fast and
        deterministically.
        """
        svc = AsyncMock()
        svc.config = FusedMemoryConfig()
        flagship_before = svc.config.reconciliation.stale_run_recovery_seconds

        # Replace the thread-off load with a hang (no real thread is spawned — the
        # coroutine is cancelled cleanly by wait_for), and shrink the tool's
        # timeout so the real asyncio.wait_for in reload_config trips quickly.
        async def _hang(*args, **kwargs):
            await asyncio.sleep(3600)

        monkeypatch.setattr(asyncio, 'to_thread', _hang)
        monkeypatch.setattr('fused_memory.server.tools._RELOAD_LOAD_TIMEOUT_SECS', 0.05)

        server = create_mcp_server(svc)
        # Outer guard: if the internal wait_for were ever removed (regression),
        # fail loudly here rather than hanging the whole test suite.
        result = await asyncio.wait_for(
            server._tool_manager.call_tool('reload_config', {}), timeout=5.0
        )

        assert result['reloaded'] is False
        assert result['applied'] == {}
        assert result['restart_required'] == {}
        assert isinstance(result['error'], str) and 'timed out' in result['error']
        # Live config completely untouched — no apply on the timeout path.
        assert svc.config.reconciliation.stale_run_recovery_seconds == flagship_before



def _refusal(svc: Any) -> str:
    error = resolve_mem0_update_authorization(
        svc, agent_id='rando', content_amend=True, metadata_patch=False,
    ).error
    assert isinstance(error, str)
    return error


class TestMem0UpdateLeavesAreGreenTier:
    """Every mem0_update.* leaf must hot-apply (task 3088).

    Modelled on TestWriteTriageLeavesAreGreenTier below — the direct precedent
    for registering TOP-LEVEL (non-reconciliation.*) leaves. The existing
    test_reloadable_fields_are_all_real_leaves guards these paths against typos
    automatically.

    The kill switch is the load-bearing one: mem0_update.enabled is what an
    operator flips to stop an in-flight rewrite incident, and a restart-only
    kill switch is no kill switch. The two storm leaves are only genuinely
    reload-safe because StormCounter takes threshold/window per record() call.
    """

    PATHS = (
        'mem0_update.enabled',
        'mem0_update.content_amend_allowed_agent_prefixes',
        'mem0_update.metadata_patch_allowed_agent_prefixes',
        'mem0_update.agent_prefix_sanctioned_use',
        'mem0_update.storm_threshold',
        'mem0_update.storm_window_seconds',
    )

    @pytest.mark.parametrize('path', PATHS)
    def test_leaf_is_allowlisted(self, path):
        assert path in RELOADABLE_FIELDS, f'{path} must be allowlisted for hot-reload'

    @pytest.mark.parametrize(
        ('path', 'new_value'),
        [
            ('mem0_update.enabled', False),
            ('mem0_update.content_amend_allowed_agent_prefixes', []),
            # NB: must differ from the shipped default (which already carries
            # recon-stage- and curator-), or the diff is vacuously empty.
            (
                'mem0_update.metadata_patch_allowed_agent_prefixes',
                ['recon-stage-', 'curator-', 'auditor-'],
            ),
            (
                'mem0_update.agent_prefix_sanctioned_use',
                {'auditor-': 'an audit sitting'},
            ),
            ('mem0_update.storm_threshold', 5),
            ('mem0_update.storm_window_seconds', 600.0),
        ],
    )
    def test_changed_leaf_lands_in_applied_candidates(self, path, new_value):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        field = path.split('.', 1)[1]
        old = getattr(live.mem0_update, field)
        object.__setattr__(fresh.mem0_update, field, new_value)

        d = diff_config(live, fresh)

        assert path in d.applied_candidates, (
            f'{path} must hot-apply so an operator can retune without a restart'
        )
        assert d.applied_candidates[path] == {'old': old, 'new': new_value}
        assert path not in d.restart_required

    @pytest.mark.asyncio
    async def test_sanctioned_use_yaml_edit_is_rendered_live_via_reload_config(
        self, tmp_path, monkeypatch,
    ):
        config_yaml = tmp_path / 'config.yaml'
        config_yaml.write_text(yaml.safe_dump({'mem0_update': {
            'agent_prefix_sanctioned_use': {
                'recon-stage-': 'RECON-ROLE', 'curator-': 'OLD-CURATOR-ROLE',
            },
        }}))
        monkeypatch.setenv('CONFIG_PATH', str(config_yaml))

        svc = AsyncMock()
        svc.config = FusedMemoryConfig()
        assert "'curator-': OLD-CURATOR-ROLE" in _refusal(svc), (
            'the seeded YAML must be rendered before the reload, or the test '
            'cannot tell a reload from a schema default'
        )
        _edit_yaml(config_yaml, 'mem0_update.agent_prefix_sanctioned_use', {
            'recon-stage-': 'RECON-ROLE', 'curator-': 'RELOADED-CURATOR-ROLE',
        })

        server = create_mcp_server(svc)
        result = await server._tool_manager.call_tool('reload_config', {})

        assert result['reloaded'] is True, result
        assert 'mem0_update.agent_prefix_sanctioned_use' in result['applied'], result
        assert 'mem0_update.agent_prefix_sanctioned_use' not in result['restart_required']
        error = _refusal(svc)
        assert "'curator-': RELOADED-CURATOR-ROLE" in error, error

    def test_kill_switch_flip_is_observed_live_without_a_restart(self):
        """A reload must be visible to the resolver through the SHARED config
        object — the precondition config/reload.py's reload-safety rule states
        before a leaf may be registered at all."""
        from types import SimpleNamespace

        live = FusedMemoryConfig()
        svc = SimpleNamespace(config=live)
        assert resolve_mem0_update_authorization(
            svc, agent_id='recon-stage-1', content_amend=True, metadata_patch=False,
        ).allowed is True

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.mem0_update, 'enabled', False)
        result = apply_reload(live, fresh)

        assert result['reloaded'] is True, f'reload failed: {result.get("error")!r}'
        assert 'mem0_update.enabled' in result['applied']
        assert resolve_mem0_update_authorization(
            svc, agent_id='recon-stage-1', content_amend=True, metadata_patch=False,
        ).allowed is False, (
            'the resolver reads the same shared config object apply_reload '
            'mutated in place, so the flip takes effect with no restart'
        )

    def test_widened_metadata_bar_is_observed_live(self):
        """The operator story: admit an interactive tagging flow on a running
        server WITHOUT granting content-amend authority.

        auditor- as the example prefix, NOT curator-: curator- moved onto the
        shipped default of BOTH arms (esc-3524-1 + the 2026-08-12 ruling), so
        widening to it would be a vacuous no-op diff and the content-amend
        denial below would fail."""
        from types import SimpleNamespace

        live = FusedMemoryConfig()
        svc = SimpleNamespace(config=live)

        fresh = FusedMemoryConfig()
        object.__setattr__(
            fresh.mem0_update,
            'metadata_patch_allowed_agent_prefixes',
            ['recon-stage-', 'curator-', 'auditor-'],
        )
        apply_reload(live, fresh)

        assert resolve_mem0_update_authorization(
            svc, agent_id='auditor-session', content_amend=False, metadata_patch=True,
        ).allowed is True
        assert resolve_mem0_update_authorization(
            svc, agent_id='auditor-session', content_amend=True, metadata_patch=False,
        ).allowed is False, 'widening one bar must not widen the other'


class TestWriteTriageLeavesAreGreenTier:
    """The calibration script's config write must be hot-reloadable.

    Modelled on test_topic_guard_clusters_leaf_is_green_tier_applied_candidate.
    The existing test_reloadable_fields_are_all_real_leaves guards these
    paths against typos automatically.
    """

    PATHS = (
        'write_triage.t_high',
        'write_triage.t_low',
        'write_triage.calibration_report_path',
        # Operator knobs (task 3127, PRD leaf beta), green-tier for a
        # DIFFERENT reason than their calibrated siblings above. `enabled` is
        # the staged-rollout kill switch: it is what an operator flips to stop
        # an in-flight triage incident, and a restart-only kill switch is no
        # kill switch (the mem0_update.enabled lesson, reload.py). `candidate_k`
        # is the retrieval width, tuned against measured recall on a running
        # server rather than by redeploying.
        'write_triage.enabled',
        'write_triage.candidate_k',
    )

    @pytest.mark.parametrize('path', PATHS)
    def test_leaf_is_allowlisted(self, path):
        assert path in RELOADABLE_FIELDS, f'{path} must be allowlisted for hot-reload'

    @pytest.mark.parametrize(
        ('path', 'new_value'),
        [
            ('write_triage.t_high', 0.87),
            ('write_triage.t_low', 0.61),
            ('write_triage.calibration_report_path', 'calibration/report.json'),
            ('write_triage.enabled', True),
            ('write_triage.candidate_k', 37),
        ],
    )
    def test_changed_leaf_lands_in_applied_candidates(self, path, new_value):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        field = path.split('.', 1)[1]
        old = getattr(live.write_triage, field)
        # The precondition this needs is only that the leaf actually CHANGES —
        # diff_config reports nothing otherwise and the lookup below raises
        # KeyError on a test that is not about that. It used to be spelled
        # `old is None`, which stopped being true of the whole section when the
        # operator knobs landed with real defaults (there is no such thing as
        # an uncalibrated kill switch). The `defaults to None` invariant for
        # the three CALIBRATED fields is pinned where it belongs, in
        # test_config_schema.py::TestWriteTriageConfig.
        assert old != new_value, f'{path} must actually change for this to assert anything'
        object.__setattr__(fresh.write_triage, field, new_value)

        d = diff_config(live, fresh)

        assert path in d.applied_candidates, (
            f'{path} must hot-apply so a calibration run is picked up without a restart'
        )
        assert d.applied_candidates[path] == {'old': old, 'new': new_value}
        assert path not in d.restart_required


class TestWriteTriageJudgeLeavesAreGreenTier:
    """The judge knobs (task 3128, PRD leaf gamma) are ALL green tier.

    The expected leaf set is DERIVED from ``WriteTriageConfig.model_fields``
    rather than listed by hand, and that inversion is the whole point: a
    further ``judge_*`` leaf added later without a reload registration fails
    here instead of silently degrading to restart-only. ``config/reload.py``
    states the rule its own way — "anything absent from this frozenset
    silently degrades to restart-only" — and a kill switch that quietly needs
    a restart is no kill switch, because the operator believes they turned it
    off.

    Follows ``TestTopicAnchoredRecallReloadTier``'s shape: the classification
    test is paired with the live-read test that EARNS the classification.
    Green tier is not assertable on its own — a value captured at
    construction cannot observe an in-place mutation, and would have to stay
    restart-only however it were registered here.
    """

    #: Every judge leaf the schema declares, discovered rather than restated.
    JUDGE_FIELDS = tuple(sorted(
        name for name in FusedMemoryConfig().write_triage.__class__.model_fields
        if name.startswith('judge_')
    ))

    def test_the_schema_actually_declares_judge_leaves(self):
        """Guards the derivation itself: an empty set would pass vacuously."""
        assert len(self.JUDGE_FIELDS) >= 8, self.JUDGE_FIELDS

    @pytest.mark.parametrize('field', JUDGE_FIELDS)
    def test_every_judge_leaf_is_allowlisted(self, field):
        path = f'write_triage.{field}'
        assert path in RELOADABLE_FIELDS, (
            f'{path} must be allowlisted for hot-reload — an unregistered leaf '
            'silently degrades to restart-only, and a restart-only judge kill '
            'switch is no kill switch'
        )

    @pytest.mark.parametrize(
        ('field', 'new_value'),
        [
            ('judge_enabled', False),
            ('judge_provider', 'anthropic'),
            ('judge_model', 'gpt-4.1-nano'),
            ('judge_timeout_seconds', 3.5),
            ('judge_candidate_count', 3),
            ('judge_accuracy_report_path', 'calibration/judge_report.json'),
            ('judge_reasoning_effort', 'low'),
            ('judge_field_chars', 1_200),
            ('judge_api_url', 'http://localhost:8080/v1'),
            ('judge_api_key', 'sk-judge-test'),
        ],
    )
    def test_a_changed_judge_leaf_lands_in_applied_candidates(self, field, new_value):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        path = f'write_triage.{field}'
        old = getattr(live.write_triage, field)
        assert old != new_value, f'{path} must actually change for this to assert anything'
        object.__setattr__(fresh.write_triage, field, new_value)

        d = diff_config(live, fresh)

        assert path in d.applied_candidates
        assert d.applied_candidates[path] == {'old': old, 'new': new_value}
        assert path not in d.restart_required

    @pytest.mark.parametrize(
        ('field', 'resolver_name', 'new_value'),
        [
            ('judge_enabled', 'resolve_judge_enabled', False),
            ('judge_provider', 'resolve_judge_provider', 'anthropic'),
            ('judge_model', 'resolve_judge_model', 'gpt-4.1-nano'),
            ('judge_timeout_seconds', 'resolve_judge_timeout', 3.5),
            ('judge_candidate_count', 'resolve_judge_candidate_count', 3),
            ('judge_reasoning_effort', 'resolve_judge_reasoning_effort', 'low'),
            ('judge_field_chars', 'resolve_judge_field_chars', 1_200),
            ('judge_api_url', 'resolve_judge_api_url', 'http://localhost:8080/v1'),
            ('judge_api_key', 'resolve_judge_api_key', 'sk-judge-test'),
        ],
    )
    def test_an_applied_reload_is_observed_by_the_live_resolver(
        self, field, resolver_name, new_value,
    ):
        """The live-read property that MAKES the green-tier classification honest.

        `judge_accuracy_report_path` has no resolver by design — it is a
        traceability pointer read by the operator and the eval's own test, not
        by the write path — so it is covered by the allowlist and
        applied-candidate legs above and not by this one.
        """
        from fused_memory.server import write_triage_judge

        resolver = getattr(write_triage_judge, resolver_name)
        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        assert resolver(memory_service) != new_value

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.write_triage, field, new_value)

        report = apply_reload(memory_service.config, fresh)

        assert f'write_triage.{field}' in report['applied']
        # No service reconstruction: the SAME object now resolves differently.
        assert resolver(memory_service) == new_value


class TestEntityMintLeavesAreGreenTier:
    """The four ``entity_mint`` knobs (task 4932) are ALL green tier.

    The expected leaf set is DERIVED from ``EntityMintConfig.model_fields``
    rather than listed by hand — the ``TestWriteTriageJudgeLeavesAreGreenTier``
    variant, deliberately NOT the hand-listed ``TestMem0UpdateLeavesAreGreenTier``
    one — so a FIFTH ``entity_mint`` leaf added later without a reload
    registration fails HERE instead of silently degrading to restart-only.
    ``config/reload.py`` states the rule its own way: "anything absent from this
    frozenset silently degrades to restart-only", and a restart-only kill switch
    is no kill switch, because the operator believes they turned it off.

    Third leg is the live-read test that EARNS the classification. Green tier is
    not assertable on its own — a value captured at construction cannot observe
    an in-place mutation, and would have to stay restart-only however it were
    registered in the allowlist.
    """

    #: Every entity_mint leaf the schema declares, discovered rather than restated.
    LEAVES = tuple(sorted(EntityMintConfig.model_fields))

    def test_the_schema_actually_declares_entity_mint_leaves(self):
        """Guards the derivation itself: an empty set would pass vacuously."""
        assert len(self.LEAVES) >= 4, self.LEAVES

    @pytest.mark.parametrize('field', LEAVES)
    def test_every_leaf_is_allowlisted(self, field):
        path = f'entity_mint.{field}'
        assert path in RELOADABLE_FIELDS, (
            f'{path} must be allowlisted for hot-reload — an unregistered leaf '
            'silently degrades to restart-only, and a restart-only entity-mint '
            'kill switch is no kill switch'
        )

    @pytest.mark.parametrize(
        ('field', 'new_value'),
        [
            ('enabled', False),
            ('allowed_agent_prefixes', ['recon-stage-', 'curator-', 'auditor-']),
            ('storm_threshold', 3),
            ('storm_window_seconds', 600.0),
        ],
    )
    def test_a_changed_leaf_lands_in_applied_candidates(self, field, new_value):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        path = f'entity_mint.{field}'
        old = getattr(live.entity_mint, field)
        assert old != new_value, (
            f'{path} must actually change for this to assert anything — a value '
            'equal to the shipped default makes the diff vacuously empty'
        )
        object.__setattr__(fresh.entity_mint, field, new_value)

        d = diff_config(live, fresh)

        assert path in d.applied_candidates
        assert d.applied_candidates[path] == {'old': old, 'new': new_value}
        assert path not in d.restart_required

    def test_an_applied_kill_switch_reload_denies_the_very_next_call(self):
        """The live-read property that MAKES the green-tier classification honest.

        No service reconstruction anywhere: the SAME SimpleNamespace holding the
        SAME config object flips from allowed to denied.
        """
        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        assert resolve_entity_mint_authorization(
            memory_service, agent_id='recon-stage-1',
        ).allowed is True

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.entity_mint, 'enabled', False)

        report = apply_reload(memory_service.config, fresh)

        assert 'entity_mint.enabled' in report['applied']
        decision = resolve_entity_mint_authorization(
            memory_service, agent_id='recon-stage-1',
        )
        assert decision.allowed is False
        assert decision.error_type == 'EntityMintToolDisabled', decision

    def test_an_applied_allowlist_reload_admits_a_previously_denied_agent(self):
        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        assert resolve_entity_mint_authorization(
            memory_service, agent_id='auditor-x',
        ).allowed is False, 'auditor- is not on the shipped default bar'

        fresh = FusedMemoryConfig()
        object.__setattr__(
            fresh.entity_mint, 'allowed_agent_prefixes',
            ['recon-stage-', 'curator-', 'auditor-'],
        )

        report = apply_reload(memory_service.config, fresh)

        assert 'entity_mint.allowed_agent_prefixes' in report['applied']
        assert resolve_entity_mint_authorization(
            memory_service, agent_id='auditor-x',
        ).allowed is True


class TestIdentityLockLeafIsGreenTier:
    """identity_lock.acquire_timeout_seconds (task 9194) is green tier: MemoryService
    and cross_graph_move read it per call, so a reload binds the next acquire."""

    def test_the_leaf_is_allowlisted(self):
        assert 'identity_lock.acquire_timeout_seconds' in RELOADABLE_FIELDS

    def test_the_folded_entity_mint_leaf_is_gone(self):
        assert 'entity_mint.lock_timeout_seconds' not in RELOADABLE_FIELDS

    def test_a_changed_value_lands_in_applied_candidates(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        path = 'identity_lock.acquire_timeout_seconds'
        old = live.identity_lock.acquire_timeout_seconds
        assert old != 1.5
        object.__setattr__(fresh.identity_lock, 'acquire_timeout_seconds', 1.5)

        d = diff_config(live, fresh)

        assert d.applied_candidates[path] == {'old': old, 'new': 1.5}
        assert path not in d.restart_required


class TestWriteTriagePerCategoryLeafIsGreenTierAndAtomic:
    """The per-category cutoff map (task 3357), reloaded as ONE leaf.

    Same green tier as its pooled sibling, and for the same reason: a
    re-calibration must take effect on a running server. Atomicity is the
    part that matters here — _iter_leaves yields a container WHOLE (as it
    already does for reconciliation.procedural_knowledge_topic_guard_clusters),
    so a half-applied set of per-category cutoffs can never gate a sweep.
    """

    PATH = 'write_triage.t_high_by_category'
    # SYNTHETIC, deliberately: a real cutoff copied in here would be one
    # re-calibration away from equalling the live config's map, at which
    # point diff_config would report no change and the applied_candidates
    # lookup below would raise KeyError on a test that is not about that.
    SYNTHETIC = {'procedural_knowledge': 0.5}

    def test_the_leaf_is_allowlisted(self):
        assert self.PATH in RELOADABLE_FIELDS, (
            f'{self.PATH} must be allowlisted so a re-calibration needs no restart'
        )

    def test_iter_leaves_yields_the_map_as_exactly_one_whole_leaf(self):
        """Not one leaf per category — the map reloads all-or-nothing."""
        from fused_memory.config.reload import _iter_leaves

        config = FusedMemoryConfig()
        object.__setattr__(config.write_triage, 't_high_by_category', dict(self.SYNTHETIC))
        paths = [path for path, _ in _iter_leaves(config)]

        assert paths.count(self.PATH) == 1, (
            f'expected exactly one leaf at {self.PATH}, got {paths.count(self.PATH)}'
        )
        assert not [p for p in paths if p.startswith(f'{self.PATH}.')], (
            'the map must not be descended into: a per-category leaf would let '
            'one cutoff land while another did not'
        )
        assert dict(_iter_leaves(config))[self.PATH] == self.SYNTHETIC, (
            'the leaf value must be the whole mapping'
        )

    def test_a_changed_map_lands_in_applied_candidates(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.write_triage.t_high_by_category
        assert old != self.SYNTHETIC, (
            'the fixture must DIFFER from the live map, or diff_config reports '
            'no change and this test asserts nothing'
        )
        object.__setattr__(fresh.write_triage, 't_high_by_category', dict(self.SYNTHETIC))

        d = diff_config(live, fresh)

        assert d.applied_candidates[self.PATH] == {'old': old, 'new': self.SYNTHETIC}
        assert self.PATH not in d.restart_required

    def test_apply_reload_replaces_the_map_wholesale(self):
        """Never merged into the old map.

        A merge would leave a category calibrated after the run that
        calibrated it stopped deriving a cutoff for it — a stale number
        outliving its own evidence.
        """
        from fused_memory.config.reload import apply_reload

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(live.write_triage, 't_high_by_category', {
            'procedural_knowledge': 0.5, 'observations_and_summaries': 0.6,
        })
        object.__setattr__(fresh.write_triage, 't_high_by_category', dict(self.SYNTHETIC))

        apply_reload(live, fresh)

        assert live.write_triage.t_high_by_category == self.SYNTHETIC


class TestTopicAnchoredRecallReloadTier:
    """The topic pin's kill switch is GREEN TIER (task 3111).

    Green-tier classification is EARNED, not asserted: a knob captured by value
    at construction would not observe an in-place reload and would have to stay
    restart-only (config/reload.py's module docstring states the rule). So the
    classification test is paired with the live-consumer test that justifies it.
    """

    def test_classified_hot_reloadable_not_restart_required(self):
        """RED while the field is absent from RELOADABLE_FIELDS — it buckets as restart."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.reconciliation.topic_anchored_recall_enabled
        object.__setattr__(fresh.reconciliation, 'topic_anchored_recall_enabled', not old)

        d = diff_config(live, fresh)

        assert d.applied_candidates['reconciliation.topic_anchored_recall_enabled'] == {
            'old': old,
            'new': not old,
        }
        assert 'reconciliation.topic_anchored_recall_enabled' not in d.restart_required

    def test_flip_observed_by_live_resolver_without_reconstruction(self):
        """The live-read property that MAKES the green-tier classification honest."""
        from fused_memory.services.topic_anchor import resolve_topic_anchor_enabled

        memory_service = types.SimpleNamespace(config=FusedMemoryConfig())
        assert memory_service.config.reconciliation.topic_anchored_recall_enabled is True
        assert resolve_topic_anchor_enabled(memory_service) is True

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.reconciliation, 'topic_anchored_recall_enabled', False)

        report = apply_reload(memory_service.config, fresh)

        assert 'reconciliation.topic_anchored_recall_enabled' in report['applied']
        # No service reconstruction: the SAME object now resolves differently.
        assert resolve_topic_anchor_enabled(memory_service) is False

    @pytest.mark.asyncio
    async def test_flip_changes_the_next_searchs_behaviour(self, mock_config, build_memory_service):
        """End of the chain: the in-place flip changes real search behaviour.

        Asserts on the observable consequence — whether the metadata lookup is
        made at all — rather than on the resolver's return value, so this
        cannot pass while the search path ignores the knob.
        """
        from unittest.mock import AsyncMock, MagicMock

        from _fm_helpers import install_identity_mocks

        service = build_memory_service(mock_config, graphiti=MagicMock(), mem0=MagicMock())
        service.graphiti.search = AsyncMock(return_value=[])
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        install_identity_mocks(service.graphiti)
        service.mem0.search = AsyncMock(return_value={'results': [{
            'id': 'sibling-1',
            'memory': 'a narrow sibling',
            'score': 0.85,
            'metadata': {'category': 'procedural_knowledge', 'topic': 'topic-a'},
        }]})
        service.mem0.scroll_by_metadata = AsyncMock(return_value=[])

        async def _search() -> None:
            # Spelled out rather than splatted from a dict: a heterogeneous
            # dict literal infers `str | list[str] | int` for every value and
            # pyright rejects the splat against search's real signature.
            await service.search(
                query='q',
                project_id='dark_factory',
                categories=['procedural_knowledge'],
                stores=['mem0'],
                limit=5,
            )

        await _search()
        assert service.mem0.scroll_by_metadata.await_count == 1

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.reconciliation, 'topic_anchored_recall_enabled', False)
        apply_reload(service.config, fresh)

        # Same service object, no reconstruction — the next search skips the I/O.
        await _search()
        assert service.mem0.scroll_by_metadata.await_count == 1


class TestLiveWorkflowWorktreeAgeLeafIsGreenTier:
    """The stale-worktree threshold (task 3947) is an operator knob read live (task 4341).

    `null` is the incident kill switch that disables the staleness gate, so it
    must hot-apply like any other value: a restart-only kill switch is no kill
    switch.
    """

    PATH = 'reconciliation.live_workflow_max_worktree_age_hours'

    def test_leaf_is_allowlisted(self):
        assert self.PATH in RELOADABLE_FIELDS, f'{self.PATH} must be allowlisted for hot-reload'

    def test_unconfigured_server_keeps_the_threshold_default(self):
        assert (
            FusedMemoryConfig().reconciliation.live_workflow_max_worktree_age_hours
            == DEFAULT_MAX_WORKTREE_AGE_HOURS
        )

    @pytest.mark.parametrize('new_value', [24.0, None], ids=['changed', 'disabled'])
    def test_changed_leaf_lands_in_applied_candidates(self, new_value):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.reconciliation.live_workflow_max_worktree_age_hours
        object.__setattr__(fresh.reconciliation, 'live_workflow_max_worktree_age_hours', new_value)

        d = diff_config(live, fresh)

        assert d.applied_candidates[self.PATH] == {'old': old, 'new': new_value}
        assert self.PATH not in d.restart_required

    def test_apply_reload_mutates_the_live_leaf_in_place(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        recon_before = live.reconciliation
        object.__setattr__(fresh.reconciliation, 'live_workflow_max_worktree_age_hours', 24.0)

        report = apply_reload(live, fresh)

        assert report['reloaded'] is True
        assert self.PATH in report['applied']
        assert live.reconciliation is recon_before
        assert recon_before.live_workflow_max_worktree_age_hours == 24.0

    @pytest.mark.parametrize('invalid', [0, -1])
    def test_non_positive_threshold_is_rejected(self, invalid):
        with pytest.raises(ValidationError):
            ReconciliationConfig(live_workflow_max_worktree_age_hours=invalid)

    @pytest.mark.parametrize('valid', [None, 12.5])
    def test_null_and_positive_thresholds_are_accepted(self, valid):
        config = ReconciliationConfig(live_workflow_max_worktree_age_hours=valid)
        assert config.live_workflow_max_worktree_age_hours == valid


class TestWriteJournalIsRestartOnly:
    """Task 3212: `write_journal.*` is correctly restart-only.

    The prune runs once at startup, so registering a leaf as reloadable would
    hot-apply a value nothing re-reads — a leaf advertised green while silently
    ignoring reloads, which is exactly the "restart-only in disguise" failure
    reload.py's module docstring forbids. `RELOADABLE_FIELDS` is an opt-in
    allowlist, so this holds by construction; it is asserted so an unexamined
    future addition has to argue with a test.

    The inverse direction — every allowlisted path resolving to a real leaf —
    is already covered by test_every_reloadable_field_resolves_to_a_real_leaf.
    """

    def test_no_write_journal_leaf_is_allowlisted(self):
        allowlisted = {p for p in RELOADABLE_FIELDS if p.startswith('write_journal.')}
        assert not allowlisted, (
            f'RED: write_journal leaves must not be hot-reloadable, found {allowlisted}'
        )

    def test_changed_write_journal_leaf_lands_in_restart_required(self):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        old = live.write_journal.read_retention_days
        object.__setattr__(fresh.write_journal, 'read_retention_days', old + 1)

        d = diff_config(live, fresh)

        assert d.restart_required['write_journal.read_retention_days'] == {
            'old': old, 'new': old + 1,
        }, 'RED: a startup-only knob must be reported restart_required, not applied'
        assert 'write_journal.read_retention_days' not in d.applied_candidates


class TestConsolidationAutoLeavesAreGreenTier:
    """Every consolidation_auto.* leaf must hot-apply (task 5237, PRD §7/§11).

    Modelled on ``TestMem0UpdateLeavesAreGreenTier`` above, in the stronger
    ``TestWriteTriageJudgeLeavesAreGreenTier`` form: the expected leaf set is
    DERIVED from ``ConsolidationAutoConfig.model_fields`` rather than restated,
    so a FIFTEENTH leaf added later without a ``reload.py`` registration fails
    HERE instead of silently degrading to restart-only.

    Two leaves make the section's green tier load-bearing rather than
    convenient. ``enabled`` is the kill switch — what an operator flips to stop
    a mis-consolidating cycle, and a restart-only kill switch is no kill switch
    (the ``mem0_update.enabled`` lesson). ``enabled_projects`` is PRD §11's
    per-project staging lever, which is a rollout tool only if it moves on a
    running server.

    UNLIKE its sibling classes here, this one does NOT pair the classification
    with a live-read resolver test: the live-read consumer is
    ``reconciliation/consolidation_auto_executor.py::run_auto_consolidation``
    (with ``server/tools.py::propose_consolidation``), and the live-read half
    of reload.py's reload-safety rule is discharged by their own tests. What
    is asserted here is the diff/apply behaviour and that a held reference to
    the shared submodel observes the flip.
    """

    #: Discovered rather than restated — see the class docstring.
    LEAVES = tuple(sorted(ConsolidationAutoConfig.model_fields))

    #: One differing value per leaf. Every entry must differ from the shipped
    #: default or the diff is vacuously empty and the assertion is void; the
    #: parametrized test checks that explicitly rather than trusting the table.
    CHANGED = {
        'enabled': True,
        'enabled_projects': ['dark_factory'],
        'predicate_version': '2',
        'member_min': 3,
        'member_max': 12,
        'claim_max_chars': 120,
        'max_auto_per_cycle': 1,
        'backlog_multiplier': 2,
        'canonical_absent_bonus': 3.0,
        'refusal_streak_threshold': 3,
        'slug_collision_jaccard': 0.8,
        'proposal_ttl_hours': 24,
        'category_weights': {
            'procedural_knowledge': 1.0,
            'preferences_and_norms': 1.0,
            'observations_and_summaries': 0.4,
        },
        'max_adjudications_per_cycle': 2,
        'adjudicator_model': 'gpt-6-luna',
        'adjudicator_reasoning_effort': 'medium',
        'adjudicator_timeout_seconds': 30.0,
        'adjudicator_field_chars': 2000,
        'adjudicator_member_max': 6,
        'outcome_retention_days': 30,
        'memo_days': 7,
    }

    def test_the_schema_actually_declares_the_leaves(self):
        """Guards the derivation itself: an empty set would pass vacuously."""
        assert len(self.LEAVES) == 21, self.LEAVES

    def test_the_retired_gate_filing_cap_is_not_reloadable(self):
        assert 'consolidation_auto.max_gate_filings_per_cycle' not in RELOADABLE_FIELDS

    def test_every_leaf_is_allowlisted(self):
        expected = {f'consolidation_auto.{name}' for name in self.LEAVES}
        missing = expected - RELOADABLE_FIELDS
        assert not missing, (
            f'unregistered consolidation_auto leaves: {sorted(missing)} — an '
            'absent leaf silently degrades to restart-only, and a restart-only '
            'kill switch is no kill switch'
        )

    def test_the_changed_value_table_covers_every_leaf(self):
        """The parametrisation below is only as complete as this table."""
        assert set(self.CHANGED) == set(self.LEAVES), (
            f'table/schema drift: {set(self.CHANGED) ^ set(self.LEAVES)}'
        )

    @pytest.mark.parametrize('field', LEAVES)
    def test_changed_leaf_lands_in_applied_candidates(self, field):
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        path = f'consolidation_auto.{field}'
        new_value = self.CHANGED[field]
        old = getattr(live.consolidation_auto, field)
        assert old != new_value, (
            f'{path} must actually change for this to assert anything'
        )
        object.__setattr__(fresh.consolidation_auto, field, new_value)

        d = diff_config(live, fresh)

        assert path in d.applied_candidates, (
            f'{path} must hot-apply so an operator can retune without a restart'
        )
        assert d.applied_candidates[path] == {'old': old, 'new': new_value}
        assert path not in d.restart_required

    @pytest.mark.parametrize('field', ['enabled_projects', 'category_weights'])
    def test_list_and_dict_leaves_are_atomic(self, field):
        """Each container reloads WHOLE — the
        reconciliation.procedural_knowledge_topic_guard_clusters /
        write_triage.t_high_by_category precedent. A per-key leaf would let one
        weight land while another did not, and a half-applied ranking map would
        gate a cycle on a state no operator ever wrote."""
        path = f'consolidation_auto.{field}'
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.consolidation_auto, field, self.CHANGED[field])

        paths = [p for p, _ in _iter_leaves(fresh)]
        assert paths.count(path) == 1, (
            f'expected exactly one leaf at {path}, got {paths.count(path)}'
        )
        assert not [p for p in paths if p.startswith(f'{path}.')], (
            f'{path} must not be descended into'
        )

        d = diff_config(live, fresh)
        assert d.applied_candidates[path]['new'] == self.CHANGED[field]
        assert not [p for p in d.applied_candidates if p.startswith(f'{path}.')]
        assert not [p for p in d.restart_required if p.startswith(f'{path}.')]

    def test_enabled_flip_is_applied_and_observed_on_the_shared_object(self):
        """The task's user-observable signal: reload_config reports
        consolidation_auto.enabled under `applied`, and a reference held to the
        submodel BEFORE the call reads the new value — _set_leaf mutates in
        place rather than rebinding, which is what lets a future consumer
        holding config.consolidation_auto observe the flip with no restart."""
        live = FusedMemoryConfig()
        held = live.consolidation_auto
        assert held.enabled is False

        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.consolidation_auto, 'enabled', True)

        result = apply_reload(live, fresh)

        assert result['reloaded'] is True, f'reload failed: {result.get("error")!r}'
        assert 'consolidation_auto.enabled' in result['applied']
        assert live.consolidation_auto is held, 'submodel identity must survive apply'
        assert held.enabled is True

    def test_project_staging_list_is_replaced_wholesale(self):
        """Never merged: a merge would leave a project staged in after the
        operator removed it, which is the opposite of a rollout lever."""
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(live.consolidation_auto, 'enabled_projects', ['a', 'b'])
        object.__setattr__(fresh.consolidation_auto, 'enabled_projects', ['b'])

        apply_reload(live, fresh)

        assert live.consolidation_auto.enabled_projects == ['b']

    def test_incoherent_member_range_is_rejected_and_rolled_back(self):
        """The cross-field validator, exercised through the reload path.

        Staging member_min above member_max is individually valid on each leaf
        and invalid as a whole, so it only surfaces at apply_reload's hybrid
        re-validation — which must fail closed and leave `live` untouched
        rather than half-applying a range no proposal could satisfy.
        """
        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(fresh.consolidation_auto, 'member_min', 30)

        report = apply_reload(live, fresh)

        assert report['reloaded'] is False
        assert report['applied'] == {}
        assert report['error'].startswith('hybrid-invariant')
        assert live.consolidation_auto.member_min == 2
        assert live.consolidation_auto.member_max == 20

    def test_reconciliation_provenance_prefix_leaf_is_green_tier(self):
        """PRD C5's caller bar (task epsilon's B11 consumer). The empty-list
        deny-all value is the one an operator reaches for during an incident,
        so it must be reachable without a restart."""
        path = 'reconciliation.deterministic_provenance_allowed_agent_prefixes'
        assert path in RELOADABLE_FIELDS

        live = FusedMemoryConfig()
        fresh = FusedMemoryConfig()
        object.__setattr__(
            fresh.reconciliation,
            'deterministic_provenance_allowed_agent_prefixes',
            [],
        )

        d = diff_config(live, fresh)

        assert d.applied_candidates[path] == {'old': ['orchestrator'], 'new': []}
        assert path not in d.restart_required


@pytest.mark.parametrize(
    ('leaf', 'new', 'expected_root'),
    [
        ('transcript_archive_enabled', False, None),
        ('transcript_archive_root', 'elsewhere/archive', Path('elsewhere/archive')),
    ],
)
def test_transcript_archive_reload_reaches_the_live_resolver(leaf, new, expected_root):
    """The recon archive kill switch must reach a running server; a
    restart-only kill switch is no kill switch (task 3972). The harness and
    every stage resolve through the live reconciliation submodel, so the
    reload must land on that same object."""
    from fused_memory.reconciliation.cli_stage_runner import recon_archive_root

    live = FusedMemoryConfig()
    reconciliation = live.reconciliation
    fresh = FusedMemoryConfig()
    object.__setattr__(fresh.reconciliation, leaf, new)
    assert recon_archive_root(reconciliation) is not None

    report = apply_reload(live, fresh)

    path = f'reconciliation.{leaf}'
    assert report['reloaded'] is True, report['error']
    assert path in report['applied']
    assert path not in report['restart_required']
    assert live.reconciliation is reconciliation
    assert recon_archive_root(reconciliation) == expected_root


_EMBEDDER_SPACE_LEAVES = (
    'write_triage.t_high',
    'write_triage_project_calibrations',
    'config_overlay',
)


class TestOverlayReloadNeverHalfApplies:
    """Embedder-space values reload only together with the embedder section.

    A band or calibration is a cosine measured in ONE embedder's space, so
    hot-applying a rewritten band while the embedder change waits for a
    restart would gate writes with cutoffs from a space the live process is
    not in. The overlay provenance waits too, so it never names a merged key
    the live process has not applied. Configs are built from temp base and
    overlay YAML files.
    """

    @pytest.fixture
    def files(self, tmp_path, monkeypatch):
        base = tmp_path / 'config.yaml'
        overlay = tmp_path / 'overlay.yaml'
        base.write_text(yaml.safe_dump({
            'embedder': {'model': 'text-embedding-3-small', 'dimensions': 1536},
            'write_triage': {'t_high': 0.9, 'candidate_k': 20},
        }))
        monkeypatch.setenv('CONFIG_PATH', str(base))
        return types.SimpleNamespace(base=base, overlay=overlay)

    @pytest.fixture
    def live_with_overlay_v1(self, files, monkeypatch):
        write_overlay(files.overlay, {
            'write_triage': {'t_high': 0.85},
            'write_triage_project_calibrations': {'A': calibration('reports/a1.json', observations=0.8)},
        }, mtime=1_700_000_000)
        monkeypatch.setenv(OVERLAY_ENV_VAR, str(files.overlay))
        return FusedMemoryConfig()

    def test_a_bands_only_overlay_rewrite_applies_with_its_provenance(
        self, files, live_with_overlay_v1,
    ):
        live = live_with_overlay_v1
        write_overlay(files.overlay, {
            'write_triage': {'t_high': 0.8},
            'write_triage_project_calibrations': {'A': calibration('reports/a2.json', observations=0.7)},
        }, mtime=1_700_000_100)
        fresh = FusedMemoryConfig()

        report = apply_reload(live, fresh)

        assert report['reloaded'] is True, report['error']
        for path in _EMBEDDER_SPACE_LEAVES:
            assert path in report['applied']
        assert live.write_triage.t_high == 0.8
        assert live.write_triage_project_calibrations == fresh.write_triage_project_calibrations
        assert live.config_overlay == fresh.config_overlay

    def test_an_embedder_identity_change_holds_every_embedder_space_leaf(
        self, files, live_with_overlay_v1,
    ):
        live = live_with_overlay_v1
        before = live.model_copy(deep=True)
        write_overlay(files.overlay, {
            'embedder': {'model': 'granite-embedding', 'dimensions': 768},
            'write_triage': {'t_high': 0.8},
            'write_triage_project_calibrations': {'A': calibration('reports/a2.json', observations=0.7)},
        }, mtime=1_700_000_100)
        _edit_yaml(files.base, 'write_triage.candidate_k', 30)
        fresh = FusedMemoryConfig()

        report = apply_reload(live, fresh)

        for path in ('embedder.model', 'embedder.dimensions', *_EMBEDDER_SPACE_LEAVES):
            assert path in report['restart_required']
            assert path not in report['applied']
        assert live.write_triage.t_high == before.write_triage.t_high
        assert live.write_triage_project_calibrations == before.write_triage_project_calibrations
        assert live.config_overlay == before.config_overlay
        assert 'write_triage.candidate_k' in report['applied']
        assert live.write_triage.candidate_k == 30

    def test_an_endpoint_only_change_holds_the_provenance_that_names_it(
        self, files, live_with_overlay_v1,
    ):
        live = live_with_overlay_v1
        before = live.model_copy(deep=True)
        write_overlay(files.overlay, {
            'embedder': {'providers': {'openai': {'api_url': 'http://embedder.local/v1'}}},
            'write_triage': {'t_high': 0.8},
            'write_triage_project_calibrations': {'A': calibration('reports/a2.json', observations=0.7)},
        }, mtime=1_700_000_100)
        fresh = FusedMemoryConfig()
        assert fresh.config_overlay is not None
        assert 'embedder.providers.openai.api_url' in fresh.config_overlay.merged_keys

        report = apply_reload(live, fresh)

        assert 'embedder.providers' in report['restart_required']
        for path in _EMBEDDER_SPACE_LEAVES:
            assert path in report['restart_required']
        assert live.config_overlay == before.config_overlay
        assert live.write_triage.t_high == before.write_triage.t_high

    def test_the_rule_holds_for_the_tracked_base_alone(self, files):
        live = FusedMemoryConfig()
        _edit_yaml(files.base, 'embedder.dimensions', 768)
        _edit_yaml(files.base, 'write_triage.t_high', 0.8)
        fresh = FusedMemoryConfig()

        report = apply_reload(live, fresh)

        assert 'embedder.dimensions' in report['restart_required']
        assert 'write_triage.t_high' in report['restart_required']
        assert 'write_triage.t_high' not in report['applied']
        assert live.write_triage.t_high == 0.9

    @pytest.mark.asyncio
    async def test_a_refused_overlay_fails_the_reload_closed(
        self, files, live_with_overlay_v1, monkeypatch,
    ):
        svc = AsyncMock()
        svc.config = live_with_overlay_v1
        before = svc.config.model_copy(deep=True)
        monkeypatch.setenv(OVERLAY_ENV_VAR, str(files.overlay.with_name('gone.yaml')))

        server = create_mcp_server(svc)
        result = await server._tool_manager.call_tool('reload_config', {})

        assert result['reloaded'] is False
        assert 'file_missing' in result['error']
        assert result['applied'] == {}
        assert svc.config == before
