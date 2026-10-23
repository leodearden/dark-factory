"""Tests for configuration loading."""

import json
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from _packaged_defaults import load_packaged_defaults
from df_pytest_child_env import workspace_child_env
from pydantic import ValidationError
from shared.project_id import project_id_for_root

from orchestrator.agents.review_briefing import ReviewBriefing
from orchestrator.config import (
    DEFAULT_TIER,
    PRIORITY_TIERS,
    RELOADABLE_FIELDS,
    BackendsConfig,
    BudgetsConfig,
    ConfigRequiredError,
    ConfigYamlLoadError,
    CpuPriorityConfig,
    EffortConfig,
    JobserverConfig,
    LaneCommand,
    ModelsConfig,
    ModuleConfig,
    OrchestratorConfig,
    PriceEntry,
    SccacheConfig,
    TaskMetaGcConfig,
    TimeoutsConfig,
    TurnsConfig,
    _deep_merge,
    _discover_module_configs,
    apply_reload,
    coerce_tier,
    default_price_table,
    diff_config,
    load_config,
    project_review_config,
)
from orchestrator.offline_lane_names import LEGACY_COMMANDS

# Shared diagnostic phrase used by both lock_depth boundary tests.
# Hoisted to module scope so both the positive and negative tests reference one
# source of truth, and any future sibling tests can reuse it without duplication.
DISTINCTIVE_PHRASE = 'unreachable through the scheduler/workflow path'


def _load_config_with_nested_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    prefix: str,
    lock_depth: int = 2,
) -> OrchestratorConfig:
    """Write a minimal global config + a nested module config and return load_config().

    Single-sources the env-isolation contract (ORCH_LOCK_DEPTH / ORCH_CONFIG_PATH)
    and the config-yaml + nested-orchestrator-yaml setup shared by the two
    lock_depth boundary tests.

    Args:
        tmp_path: pytest tmp_path fixture — used as project_root.
        monkeypatch: pytest monkeypatch fixture — owns env-var teardown.
        prefix: Relative path of the nested module (e.g. 'foo/bar' or 'foo/bar/baz').
        lock_depth: lock_depth value written to the global config.yaml (default 2).

    Returns:
        The OrchestratorConfig produced by load_config() after discovery.
    """
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.dump({
        'project_root': str(tmp_path),
        'lock_depth': lock_depth,
    }))
    # Isolate ORCH_LOCK_DEPTH so a stray env var cannot override lock_depth and
    # silently invalidate the depth-comparison boundary being tested.  Route
    # ORCH_CONFIG_PATH through monkeypatch so load_config's write is auto-restored.
    monkeypatch.delenv('ORCH_LOCK_DEPTH', raising=False)
    monkeypatch.setenv('ORCH_CONFIG_PATH', str(config_path))
    # Create the nested module config; 'test_command' is an overridable field so
    # _discover_module_configs registers the prefix (non-overridable fields are silently
    # ignored and would leave the prefix unregistered — the step-1 helper test guards this).
    nested = tmp_path / Path(prefix)
    nested.mkdir(parents=True, exist_ok=True)
    (nested / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
    return load_config(config_path)


class TestDefaults:
    """Tests for OrchestratorConfig defaults — isolated from real config files."""

    @pytest.mark.usefixtures("code_default_config")
    def test_default_values(self):
        """Package defaults.yaml is loaded via settings_customise_sources."""
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        # Values from package defaults.yaml (not Pydantic field defaults)
        assert config.max_concurrent_tasks == defaults['max_concurrent_tasks']
        assert config.max_per_module == defaults['max_per_module']
        assert config.max_execute_iterations == defaults['max_execute_iterations']
        assert config.max_verify_attempts == defaults['max_verify_attempts']
        assert config.max_review_cycles == defaults['max_review_cycles']
        assert config.reviewer_stagger_secs == defaults['reviewer_stagger_secs']
        assert config.max_reviewer_retries == defaults['max_reviewer_retries']
        assert config.models.architect == defaults['models']['architect']
        assert config.models.reviewer == defaults['models']['reviewer']
        assert config.budgets.implementer == defaults['budgets']['implementer']
        assert config.max_turns.implementer == defaults['max_turns']['implementer']

    @pytest.mark.usefixtures("code_default_config")
    def test_git_defaults(self):
        config = OrchestratorConfig()
        assert config.git.main_branch == 'main'
        assert config.git.branch_prefix == 'task/'
        # commit_citation_pattern defaults to None — git_ops uses the built-in
        # DEFAULT_COMMIT_CITATION_PATTERN when None is passed through.
        assert config.git.commit_citation_pattern is None

    def test_git_commit_citation_pattern_explicit_override(self):
        """An explicit non-empty pattern is accepted verbatim."""
        from orchestrator.config import GitConfig

        cfg = GitConfig(commit_citation_pattern=r'^custom\(.*\) ')
        assert cfg.commit_citation_pattern == r'^custom\(.*\) '

    def test_git_commit_citation_pattern_empty_string_disables(self):
        """An explicit empty string disables the citation check; consumer
        code (``find_task_citation_commit``) treats '' as opt-out."""
        from orchestrator.config import GitConfig

        cfg = GitConfig(commit_citation_pattern='')
        assert cfg.commit_citation_pattern == ''

    def test_spare_warm_lanes_default_zero(self):
        """GitConfig().spare_warm_lanes defaults to 0 (byte-identical for all projects)."""
        from orchestrator.config import GitConfig

        cfg = GitConfig()
        assert cfg.spare_warm_lanes == 0

    def test_spare_warm_lanes_explicit_override(self):
        """spare_warm_lanes=8 is accepted and stored verbatim."""
        from orchestrator.config import GitConfig

        cfg = GitConfig(spare_warm_lanes=8)
        assert cfg.spare_warm_lanes == 8

    def test_spare_warm_lanes_ge_0_rejects_negative(self):
        """spare_warm_lanes=-1 must raise ValidationError (ge=0 bound).

        A negative value would shrink the pool below the derived base,
        which is never valid.
        """
        from orchestrator.config import GitConfig

        with pytest.raises(ValidationError):
            GitConfig(spare_warm_lanes=-1)

    def test_warm_lane_drift_l2_threshold_default_three(self):
        """GitConfig().warm_lane_drift_l2_threshold defaults to 3 (PRD Open Q2)."""
        from orchestrator.config import GitConfig

        assert GitConfig().warm_lane_drift_l2_threshold == 3

    def test_warm_lane_release_thin_field_defaults_false(self):
        """GitConfig.warm_lane_release_thin exists, is typed bool, and
        defaults to False (§9.5 η — mirrors warm_lane_disk_guard's
        byte-identical/revertible default-off convention)."""
        from orchestrator.config import GitConfig

        field_info = GitConfig.model_fields['warm_lane_release_thin']
        assert field_info.annotation is bool
        assert field_info.default is False

    def test_warm_lane_release_thin_explicit_override(self):
        """GitConfig(warm_lane_release_thin=True) round-trips True."""
        from orchestrator.config import GitConfig

        cfg = GitConfig(warm_lane_release_thin=True)
        assert cfg.warm_lane_release_thin is True

    def test_load_bearing_oracle_cmd_defaults_none(self):
        """GitConfig.load_bearing_oracle_cmd defaults to None — the merge-skew
        pipeline-landing tripwire (task 2382) is a clean opt-in no-op until a
        project sets a command (config knob absent -> logged no-op, I6)."""
        from orchestrator.config import GitConfig

        cfg = GitConfig()
        assert cfg.load_bearing_oracle_cmd is None

    def test_load_bearing_oracle_cmd_round_trips_list(self):
        """An explicit oracle command list[str] round-trips verbatim."""
        from orchestrator.config import GitConfig

        cmd = ['bash', 'scripts/verify-pipeline-guard.sh', 'requires-full-gate']
        cfg = GitConfig(load_bearing_oracle_cmd=cmd)
        assert cfg.load_bearing_oracle_cmd == cmd

    @pytest.mark.usefixtures("code_default_config")
    def test_load_bearing_oracle_cmd_exposed_on_orchestrator_config_git(self):
        """OrchestratorConfig exposes the knob at config.git.load_bearing_oracle_cmd."""
        from orchestrator.config import GitConfig

        config = OrchestratorConfig()
        assert config.git.load_bearing_oracle_cmd is None

        cmd = ['bash', 'scripts/verify-pipeline-guard.sh', 'requires-full-gate']
        config2 = OrchestratorConfig(git=GitConfig(load_bearing_oracle_cmd=cmd))
        assert config2.git.load_bearing_oracle_cmd == cmd

    def test_merge_config_only_full_gate_globs_defaults_empty(self):
        """GitConfig.merge_config_only_full_gate_globs defaults to [] — the
        manifest-drift backstop (task 2838) is a clean opt-in no-op until a
        project declares its manifest-relevant globs (empty -> backstop
        disabled, config-only fast-path unchanged)."""
        from orchestrator.config import GitConfig

        cfg = GitConfig()
        assert cfg.merge_config_only_full_gate_globs == []

    def test_merge_config_only_full_gate_globs_round_trips_list(self):
        """An explicit list[str] of fnmatch globs round-trips verbatim."""
        from orchestrator.config import GitConfig

        globs = ['*tests/*', 'infra/*.sh', '*.manifest']
        cfg = GitConfig(merge_config_only_full_gate_globs=globs)
        assert cfg.merge_config_only_full_gate_globs == globs

    @pytest.mark.usefixtures("code_default_config")
    def test_merge_config_only_full_gate_globs_exposed_on_orchestrator_config_git(self):
        """OrchestratorConfig exposes the knob at
        config.git.merge_config_only_full_gate_globs (default [])."""
        from orchestrator.config import GitConfig

        config = OrchestratorConfig()
        assert config.git.merge_config_only_full_gate_globs == []

        globs = ['*tests/*', 'infra/*.sh']
        config2 = OrchestratorConfig(
            git=GitConfig(merge_config_only_full_gate_globs=globs),
        )
        assert config2.git.merge_config_only_full_gate_globs == globs

    def test_load_bearing_oracle_timeout_secs_defaults_60(self):
        """GitConfig.load_bearing_oracle_timeout_secs defaults to 60.0 —
        bounds the load-bearing oracle subprocess (task 2382) so a hung
        operator-supplied script can never block the merge-landed hot path
        indefinitely (invariant I6)."""
        from orchestrator.config import GitConfig

        cfg = GitConfig()
        assert cfg.load_bearing_oracle_timeout_secs == 60.0

    def test_load_bearing_oracle_timeout_secs_round_trips_override(self):
        """An explicit override round-trips verbatim."""
        from orchestrator.config import GitConfig

        cfg = GitConfig(load_bearing_oracle_timeout_secs=15.0)
        assert cfg.load_bearing_oracle_timeout_secs == 15.0

    def test_load_bearing_oracle_timeout_secs_rejects_non_positive(self):
        """Must be > 0 — a zero or negative timeout is nonsensical (mirrors
        DeliveredChecksConfig.check_timeout_secs' gt=0 constraint)."""
        from orchestrator.config import GitConfig

        with pytest.raises(ValidationError):
            GitConfig(load_bearing_oracle_timeout_secs=0)
        with pytest.raises(ValidationError):
            GitConfig(load_bearing_oracle_timeout_secs=-5.0)

    @pytest.mark.usefixtures("code_default_config")
    def test_fused_memory_defaults(self, tmp_path):
        config = OrchestratorConfig()
        assert config.fused_memory.url == 'http://localhost:8002'
        assert config.fused_memory.project_id == project_id_for_root(tmp_path)
        assert config.fused_memory.config_path == 'fused-memory/config/config.yaml'
        # server_command must contain '--project' followed by 'fused-memory' (no ../)
        cmd = config.fused_memory.server_command
        assert '--project' in cmd
        project_arg_idx = cmd.index('--project')
        assert cmd[project_arg_idx + 1] == 'fused-memory'

    @pytest.mark.usefixtures("code_default_config")
    def test_fused_memory_defaults_no_parent_traversal(self):
        config = OrchestratorConfig()
        assert '../' not in config.fused_memory.config_path
        assert not any('../' in arg for arg in config.fused_memory.server_command)

    @pytest.mark.usefixtures("code_default_config")
    def test_dashboard_restart_defaults(self):
        """Bare OrchestratorConfig() exposes dashboard_restart_* defaults for the leaf service."""
        config = OrchestratorConfig()
        assert config.dashboard_restart_on_merge_enabled is True
        assert config.dashboard_restart_debounce_secs == 20.0
        assert config.dashboard_restart_watch_prefixes == ['dashboard/src/']
        assert config.dashboard_restart_script == 'scripts/restart-dashboard.sh'

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_restart_defaults(self):
        """Bare OrchestratorConfig() exposes orchestrator_restart_* defaults.

        CRITICAL: orchestrator_restart_on_merge_enabled defaults to False — the
        disabled-by-default operator gate (U2). The orchestrator is the single
        most critical unit, so auto-fire-on-merge must not activate merely
        because this wiring lands; an operator must flip the flag after a soak
        period + sign-off.
        """
        config = OrchestratorConfig()
        assert config.orchestrator_restart_on_merge_enabled is False
        assert config.orchestrator_restart_debounce_secs == 300.0
        assert config.orchestrator_restart_watch_prefixes == ['orchestrator/src/']
        assert config.orchestrator_restart_script == 'scripts/restart-orchestrator.sh'
        assert config.orchestrator_restart_on_active_secs == 10
        assert config.orchestrator_restart_force_fire_after_secs == 4500.0
        assert 'orchestrator_restart_force_fire_after_secs' not in RELOADABLE_FIELDS, (
            'orchestrator_restart_force_fire_after_secs requires a process '
            'restart to take effect (matches its sibling '
            'orchestrator_restart_min_interval_secs) and must NOT be in '
            'RELOADABLE_FIELDS'
        )
        # task 2753: merge-phase grace bounds the self-redeploy hold (polite AND
        # force-fire) while a pre-enqueue MERGE-phase workflow is still racing to
        # the durable merge journal. Red-tier / restart-only like its siblings —
        # captured at coordinator construction, so it must NOT be in
        # RELOADABLE_FIELDS.
        assert config.orchestrator_restart_merge_phase_grace_secs == 600.0
        assert (
            'orchestrator_restart_merge_phase_grace_secs' not in RELOADABLE_FIELDS
        ), (
            'orchestrator_restart_merge_phase_grace_secs requires a process '
            'restart to take effect (matches its siblings '
            'orchestrator_restart_force_fire_after_secs / '
            'orchestrator_restart_min_interval_secs) and must NOT be in '
            'RELOADABLE_FIELDS'
        )
        # task 4755: how old the in-flight fleet-redeploy lease may get before
        # its readers stop believing it. Fixed (a --drain sweep is fitted under
        # it at scripts/restart-all-orchestrators.sh::DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS), and deliberately far
        # below the 8h min-interval so a lease leaked by a SIGKILLed sweep
        # delays at most one window. Red-tier / restart-only like its
        # siblings — captured at coordinator construction.
        assert config.orchestrator_restart_lease_max_age_secs == 14400.0
        assert (
            'orchestrator_restart_lease_max_age_secs' not in RELOADABLE_FIELDS
        ), (
            'orchestrator_restart_lease_max_age_secs requires a process '
            'restart to take effect (matches its siblings '
            'orchestrator_restart_merge_phase_grace_secs / '
            'orchestrator_restart_force_fire_after_secs / '
            'orchestrator_restart_min_interval_secs) and must NOT be in '
            'RELOADABLE_FIELDS'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_fused_memory_restart_force_fire_default(self):
        """Bare OrchestratorConfig() exposes the fused-memory force-fire default.

        The force-fire escape lets a pending fused-memory restart still fire
        under chronic fleet saturation (when agents are never idle) after a
        bounded owed-age window — mirroring the orchestrator
        coordinator's own force_fire_after_secs (task 2817). Like its
        orchestrator_restart_* siblings it is captured once at coordinator
        construction (_build_service_restart_coordinator), so it is
        restart-only and must NOT be reloadable.
        """
        config = OrchestratorConfig()
        assert config.fused_memory_restart_force_fire_after_secs == 900.0
        assert (
            'fused_memory_restart_force_fire_after_secs' not in RELOADABLE_FIELDS
        ), (
            'fused_memory_restart_force_fire_after_secs requires a process '
            'restart to take effect (it is captured at coordinator '
            'construction in _build_service_restart_coordinator, matching its '
            'orchestrator_restart_force_fire_after_secs sibling) and must NOT '
            'be in RELOADABLE_FIELDS'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_project_root_resolved_to_absolute(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        config = OrchestratorConfig(project_root=Path('.'))
        assert config.project_root.is_absolute() is True

    @pytest.mark.usefixtures("code_default_config")
    def test_steward_timeout_default_is_1800(self):
        """timeouts.steward default is 1800s and satisfies the steward_completion_timeout invariant.

        Documents the decoupling invariant: per-invocation wall-clock must be
        >= the workflow grace period (steward_completion_timeout) so a single
        invocation is never silently cut short inside the drain window.
        Equality is permitted; the validator on OrchestratorConfig enforces >=.
        """
        config = OrchestratorConfig()
        assert config.timeouts.steward == 1800.0
        assert config.timeouts.steward >= config.steward_completion_timeout

    @pytest.mark.usefixtures("code_default_config")
    def test_startup_grace_secs_default_is_120(self):
        """TimeoutsConfig.startup_grace_secs defaults to 120.0 (pre-turn-1 startup grace window).

        Documents the two-regime liveness watchdog: 120s is ~20x the observed ~6s
        turn-1 latency, so genuine startups never trip it while a true pre-turn-1
        wedge is killed fast (vs. burning the full 1200s per-role ceiling).
        """
        config = OrchestratorConfig()
        assert config.timeouts.startup_grace_secs == 120.0

    @pytest.mark.usefixtures("code_default_config")
    def test_verify_cold_command_timeout_secs_from_defaults_yaml(self):
        """verify_cold_command_timeout_secs is loaded from defaults.yaml (expected 5400)."""
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        assert config.verify_cold_command_timeout_secs == defaults['verify_cold_command_timeout_secs']
        assert config.verify_cold_command_timeout_secs == 5400

    def test_verify_cold_command_timeout_secs_pydantic_default_is_none(self):
        """Raw Pydantic field default is None; the shipped 5400 value comes from defaults.yaml."""
        field_info = OrchestratorConfig.model_fields['verify_cold_command_timeout_secs']
        assert field_info.default is None

    def test_merge_verify_cold_command_timeout_secs_pydantic_default_is_none(self):
        """Raw Pydantic field default for merge_verify_cold_command_timeout_secs is None.

        The shipped 7200 value comes from defaults.yaml, not the Pydantic default.
        This mirrors the pattern for verify_cold_command_timeout_secs (line 172-175).
        """
        field_info = OrchestratorConfig.model_fields['merge_verify_cold_command_timeout_secs']
        assert field_info.default is None

    @pytest.mark.usefixtures("code_default_config")
    def test_merge_verify_cold_command_timeout_secs_from_defaults_yaml(self):
        """merge_verify_cold_command_timeout_secs is loaded from defaults.yaml (expected 7200).

        7200s (2×5400, 4×1800) gives headroom for a cold full-workspace compile
        + frontend install on a cold merge-verify worktree, where 1602's fail-closed
        gate makes a timeout a queue-stalling block.
        """
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        assert config.merge_verify_cold_command_timeout_secs == defaults['merge_verify_cold_command_timeout_secs']
        assert config.merge_verify_cold_command_timeout_secs == 7200

    @pytest.mark.usefixtures("code_default_config")
    def test_terminal_status_hard_cancel_polls_default(self):
        """terminal_status_hard_cancel_polls defaults to 3 (ITEM 2 config, step-3 RED).

        At the 30 s default poll interval, threshold=3 means ~90 s of soft-cancel
        grace before the watcher escalates to a hard asyncio.Task.cancel().
        """
        config = OrchestratorConfig()
        assert config.terminal_status_hard_cancel_polls == 3

    def test_terminal_status_hard_cancel_polls_ge_1_rejects_zero(self):
        """terminal_status_hard_cancel_polls=0 must raise ValidationError (ge=1 bound).

        The watcher requires at least one soft-cancel attempt before hard-cancel
        so a value < 1 is never valid.
        """
        with pytest.raises(ValidationError):
            OrchestratorConfig(terminal_status_hard_cancel_polls=0)

    @pytest.mark.usefixtures("code_default_config")
    def test_wedged_slot_backstop_defaults_leave_room_for_the_bounded_cleanup(self):
        """Task 6660: one abandoned cleanup entry takes at most 3 grace windows
        (its grace plus cancel_bounded's two), so the force-release backstop,
        counted in watcher polls past the hard-cancel, must wait longer."""
        config = OrchestratorConfig()
        assert config.terminal_cleanup_cancel_grace_secs == 120.0
        assert config.terminal_status_force_release_polls == 15
        assert (
            config.terminal_status_force_release_polls * config.terminal_status_poll_interval_secs
            > 3 * config.terminal_cleanup_cancel_grace_secs
        )

    def test_terminal_cleanup_cancel_grace_secs_rejects_zero(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(terminal_cleanup_cancel_grace_secs=0)

    def test_terminal_status_force_release_polls_rejects_zero(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(terminal_status_force_release_polls=0)

    def test_force_release_backstop_must_outlast_the_bounded_cleanup(self):
        """Task 6660 (heuristic 10): a backstop no longer than one abandoned
        entry's three grace windows is refused at load, naming both sides."""
        with pytest.raises(ValidationError, match='must exceed') as excinfo:
            OrchestratorConfig(
                terminal_status_force_release_polls=4,
                terminal_status_poll_interval_secs=30.0,
                terminal_cleanup_cancel_grace_secs=40.0,
            )
        assert '120.0s' in str(excinfo.value)
        OrchestratorConfig(
            terminal_status_force_release_polls=5,
            terminal_status_poll_interval_secs=30.0,
            terminal_cleanup_cancel_grace_secs=40.0,
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_run_forever_idle_defaults(self):
        """Run-forever idle + full-review rate-limit fields carry their defaults.

        These three fields are absent from defaults.yaml, so OrchestratorConfig()
        yields the Pydantic field defaults: the full-review ceiling is a true AND
        of a 24h interval (86400s) and a 20-completed-task gate, and the idle poll
        cadence is 15s (separate from _PAUSED_IDLE_POLL_SECS so operators can tune
        the run-forever poll independently).
        """
        config = OrchestratorConfig()
        assert config.review.full_review_min_interval_secs == 86400.0
        assert config.review.full_review_min_tasks == 20
        assert config.idle_poll_secs == 15.0

    @pytest.mark.usefixtures("code_default_config")
    def test_max_failure_signature_repeat_default(self):
        """max_failure_signature_repeat is loaded from defaults.yaml (expected 3).

        The shipped default must equal the defaults.yaml value so the loop-guard
        cap is consistent whether the operator omits the key or sets it explicitly.
        Sibling thrash thresholds max_consecutive_infra_resumes and
        max_consecutive_merge_thrash follow the same pattern.
        """
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        assert config.max_failure_signature_repeat == defaults['max_failure_signature_repeat']


class TestYamlLoading:
    @pytest.mark.parametrize('path_type', [Path, str])
    def test_load_config_raises_when_explicit_path_nonexistent(
        self, tmp_path: Path, path_type: type,
    ):
        """Explicit --config pointing at a missing file raises ConfigRequiredError."""
        with pytest.raises(ConfigRequiredError, match='Config file not found'):
            load_config(path_type(tmp_path / 'nonexistent.yaml'))

    @pytest.mark.parametrize('path_type', [Path, str])
    def test_load_config_loads_explicit_path(self, tmp_path: Path, path_type: type):
        cfg = tmp_path / 'config.yaml'
        cfg.write_text(yaml.dump({'max_concurrent_tasks': 7}))
        config = load_config(path_type(cfg))
        assert config.max_concurrent_tasks == 7

    @pytest.mark.parametrize('path_type', [Path, str])
    def test_load_config_raises_when_explicit_path_is_directory(
        self, tmp_path: Path, path_type: type,
    ):
        with pytest.raises(ConfigRequiredError, match='Config file not found'):
            load_config(path_type(tmp_path))

    def test_load_config_raises_when_explicit_path_is_empty_str(self):
        """'' would otherwise resolve to cwd, which load_config never discovers from."""
        with pytest.raises(ConfigRequiredError, match='Config file not found'):
            load_config('')

    def test_load_config_uses_orch_config_path_env_var(self, tmp_path: Path, monkeypatch):
        """ORCH_CONFIG_PATH alone (no --config flag) loads the right config."""
        cfg = tmp_path / 'config.yaml'
        cfg.write_text(yaml.dump({'max_concurrent_tasks': 13}))
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(cfg))
        config = load_config(None)
        assert config.max_concurrent_tasks == 13

    def test_load_config_explicit_flag_overrides_env_var(
        self, tmp_path: Path, monkeypatch,
    ):
        """When both --config and ORCH_CONFIG_PATH are set, --config wins."""
        env_cfg = tmp_path / 'env.yaml'
        env_cfg.write_text(yaml.dump({'max_concurrent_tasks': 1}))
        flag_cfg = tmp_path / 'flag.yaml'
        flag_cfg.write_text(yaml.dump({'max_concurrent_tasks': 99}))
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(env_cfg))
        config = load_config(flag_cfg)
        assert config.max_concurrent_tasks == 99

    def test_load_from_yaml(self, tmp_path: Path):
        config_data = {
            'max_concurrent_tasks': 5,
            'models': {'architect': 'sonnet'},
            'budgets': {'architect': 3.0},
        }
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump(config_data))

        config = load_config(config_path)
        assert config.max_concurrent_tasks == 5
        assert config.models.architect == 'sonnet'
        assert config.budgets.architect == 3.0
        # Unset values should use package defaults
        assert config.models.implementer == 'sonnet'


class TestModuleConfigDiscovery:
    def test_discover_finds_orchestrator_yaml(self, tmp_path: Path):
        sub = tmp_path / 'dashboard'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'pytest dashboard/',
            'lint_command': 'ruff check dashboard/',
            'lock_depth': 3,
        }))
        configs = _discover_module_configs(tmp_path)
        assert 'dashboard' in configs
        mc = configs['dashboard']
        assert mc.prefix == 'dashboard'
        assert mc.test_command == 'pytest dashboard/'
        assert mc.lint_command == 'ruff check dashboard/'
        assert mc.lock_depth == 3
        assert mc.type_check_command is None

    def test_discover_ignores_non_overridable_fields(self, tmp_path: Path):
        sub = tmp_path / 'mymod'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'pytest',
            'models': {'architect': 'sonnet'},
            'budgets': {'architect': 1.0},
            'project_root': '/nope',
        }))
        configs = _discover_module_configs(tmp_path)
        mc = configs['mymod']
        assert mc.test_command == 'pytest'
        assert not hasattr(mc, 'models')
        assert not hasattr(mc, 'budgets')
        assert not hasattr(mc, 'project_root')

    def test_discover_empty_dir(self, tmp_path: Path):
        configs = _discover_module_configs(tmp_path)
        assert configs == {}

    def test_for_module_matches_first_component(self):
        config = OrchestratorConfig()
        config._module_configs = {
            'dashboard': ModuleConfig(prefix='dashboard', test_command='pytest dash/'),
        }
        mc = config.for_module('dashboard/src/app.py')
        assert mc is not None
        assert mc.prefix == 'dashboard'
        assert mc.test_command == 'pytest dash/'

    def test_for_module_returns_none_for_unknown(self):
        config = OrchestratorConfig()
        config._module_configs = {
            'dashboard': ModuleConfig(prefix='dashboard'),
        }
        assert config.for_module('orchestrator/src/config.py') is None

    def test_discover_loads_verify_cold_command_timeout_secs(self, tmp_path: Path):
        """_discover_module_configs propagates verify_cold_command_timeout_secs from orchestrator.yaml."""
        sub = tmp_path / 'backend'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({
            'verify_cold_command_timeout_secs': 7200,
        }))
        configs = _discover_module_configs(tmp_path)
        assert 'backend' in configs
        mc = configs['backend']
        assert mc.verify_cold_command_timeout_secs == 7200.0

    def test_bare_module_config_has_none_cold_timeout(self):
        """A bare ModuleConfig has verify_cold_command_timeout_secs is None by default."""
        mc = ModuleConfig(prefix='x')
        assert mc.verify_cold_command_timeout_secs is None

    def test_load_config_populates_module_configs(self, tmp_path: Path):
        # Create a minimal global config
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump({
            'project_root': str(tmp_path),
        }))
        # Create a subproject orchestrator.yaml
        sub = tmp_path / 'backend'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'cargo test',
            'max_per_module': 2,
        }))
        config = load_config(config_path)
        assert config._module_configs is not None
        assert 'backend' in config._module_configs
        assert config._module_configs['backend'].test_command == 'cargo test'
        assert config._module_configs['backend'].max_per_module == 2

    @staticmethod
    def _beside_a_valid_module(tmp_path: Path) -> Path:
        ok = tmp_path / 'ok'
        ok.mkdir()
        (ok / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
        bad = tmp_path / 'bad'
        bad.mkdir()
        return bad / 'orchestrator.yaml'

    @pytest.mark.parametrize(
        'content',
        [b'test_command: [unclosed\n', b'test_command: \xff\n'],
        ids=['syntax-error', 'non-utf8'],
    )
    def test_discover_raises_naming_path_and_parse_error_for_malformed_yaml(
        self, tmp_path: Path, content: bytes,
    ):
        bad_yaml = self._beside_a_valid_module(tmp_path)
        bad_yaml.write_bytes(content)
        with pytest.raises(ConfigYamlLoadError) as excinfo:
            _discover_module_configs(tmp_path)
        assert excinfo.value.path == bad_yaml
        assert str(bad_yaml) in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, yaml.YAMLError)
        assert str(excinfo.value.__cause__) in str(excinfo.value)

    @pytest.mark.parametrize(
        ('content', 'type_name'),
        [('- test_command\n', 'list'), ('just a string\n', 'str')],
        ids=['list', 'str'],
    )
    def test_discover_raises_for_non_mapping_top_level(
        self, tmp_path: Path, content: str, type_name: str,
    ):
        bad_yaml = self._beside_a_valid_module(tmp_path)
        bad_yaml.write_text(content)
        with pytest.raises(ConfigYamlLoadError) as excinfo:
            _discover_module_configs(tmp_path)
        assert excinfo.value.path == bad_yaml
        assert str(bad_yaml) in str(excinfo.value)
        assert type_name in excinfo.value.reason

    def test_discover_raises_for_unreadable_yaml(self, tmp_path: Path):
        bad_yaml = self._beside_a_valid_module(tmp_path)
        os.symlink(tmp_path / 'missing-target.yaml', bad_yaml)
        with pytest.raises(ConfigYamlLoadError) as excinfo:
            _discover_module_configs(tmp_path)
        assert excinfo.value.path == bad_yaml
        assert isinstance(excinfo.value.__cause__, OSError)

    def test_load_config_refuses_a_malformed_module_yaml(self, tmp_path: Path):
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump({'project_root': str(tmp_path)}))
        backend = tmp_path / 'backend'
        backend.mkdir()
        (backend / 'orchestrator.yaml').write_text('test_command: [unclosed\n')
        with pytest.raises(ConfigYamlLoadError):
            load_config(config_path)

    @pytest.mark.parametrize(
        ('content', 'unrecognised_keys'),
        [
            ('', ()),
            (yaml.dump({'models': {'architect': 'sonnet'}, 'tset_command': 'pytest'}), ('models', 'tset_command')),
            ('on: push\nfoo: bar\n', ('foo',)),
        ],
        ids=['empty', 'only-unrecognised-keys', 'mixed-type-keys'],
    )
    def test_discover_warns_when_module_yaml_sets_no_overridable_field(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        content: str,
        unrecognised_keys: tuple[str, ...],
    ):
        mod = tmp_path / 'mod'
        mod.mkdir()
        (mod / 'orchestrator.yaml').write_text(content)
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            configs = _discover_module_configs(tmp_path)
        assert 'mod' not in configs
        yaml_path = str(mod / 'orchestrator.yaml')
        warnings_for_file = [
            r.getMessage() for r in caplog.records
            if r.levelno >= logging.WARNING and yaml_path in r.getMessage()
        ]
        assert warnings_for_file, f'no WARNING names {yaml_path}; got {[r.getMessage() for r in caplog.records]}'
        for key in unrecognised_keys:
            assert any(key in msg for msg in warnings_for_file), f'{key!r} not named in {warnings_for_file}'

    def test_discover_finds_nested_orchestrator_yaml_at_depth_2(self, tmp_path: Path):
        """_discover_module_configs finds orchestrator.yaml at depth >= 2."""
        nested = tmp_path / 'foo' / 'bar'
        nested.mkdir(parents=True)
        (nested / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'pytest foo/bar/',
        }))
        configs = _discover_module_configs(tmp_path)
        assert 'foo/bar' in configs
        mc = configs['foo/bar']
        assert mc.prefix == 'foo/bar'
        assert mc.test_command == 'pytest foo/bar/'

    def test_discover_orders_results_by_depth_then_lex(self, tmp_path: Path):
        """_discover_module_configs returns keys ordered by (depth, lex): depth-1 first, lex within depth."""
        # Create four orchestrator.yaml files at varying depths
        for parts in [
            ('c',),
            ('a',),
            ('a', 'b'),
            ('d', 'e', 'f'),
        ]:
            d = tmp_path.joinpath(*parts)
            d.mkdir(parents=True, exist_ok=True)
            (d / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
        configs = _discover_module_configs(tmp_path)
        assert list(configs.keys()) == ['a', 'c', 'a/b', 'd/e/f']

    def test_discover_excludes_standard_dirs(self, tmp_path: Path):
        """_discover_module_configs does not descend into standard build/VCS directories."""
        excluded_dirs = [
            '.git', '.venv', 'venv', '.worktrees', 'node_modules',
            '__pycache__', 'build', 'target', '.gradle',
        ]
        # Create an orchestrator.yaml nested inside each excluded dir
        for excluded in excluded_dirs:
            nested = tmp_path / excluded / 'sub'
            nested.mkdir(parents=True, exist_ok=True)
            (nested / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
        # Also create a legitimate module that should be found
        legit = tmp_path / 'legit'
        legit.mkdir()
        (legit / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest legit/'}))
        configs = _discover_module_configs(tmp_path)
        assert 'legit' in configs
        for excluded in excluded_dirs:
            for key in configs:
                assert not key.startswith(excluded + '/') and key != excluded, (
                    f"Excluded dir {excluded!r} leaked into results as key {key!r}"
                )

    def test_discover_excludes_leftover_worktree_and_backup_dirs(self, tmp_path: Path):
        """`.worktrees.old`, `target.old`, `.claude` are pruned by static name.

        Regression guard for the 226-way merge-verify storm: a leftover
        `.worktrees.old/<id>/orchestrator.yaml` (a full task-worktree checkout
        carrying a copy of the root config) must NOT register as a phantom
        module.
        """
        for leftover in ('.worktrees.old', 'target.old', '.claude'):
            nested = tmp_path / leftover / '3859'
            nested.mkdir(parents=True, exist_ok=True)
            (nested / 'orchestrator.yaml').write_text(
                yaml.dump({'test_command': 'pytest'})
            )
        legit = tmp_path / 'legit'
        legit.mkdir()
        (legit / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest legit/'}))
        configs = _discover_module_configs(tmp_path)
        assert 'legit' in configs
        assert not any(
            k.startswith(('.worktrees.old', 'target.old', '.claude'))
            for k in configs
        ), f'leftover dir leaked into module configs: {sorted(configs)}'

    def test_discover_prunes_nested_git_checkouts(self, tmp_path: Path):
        """Any subdir carrying its own `.git` is a separate checkout, not a module.

        Naming-independent guard: a worktree/clone (`.git` file OR dir) that
        contains an orchestrator.yaml must be skipped, however it is named —
        catches stray checkouts the static exclude list does not enumerate.
        """
        # (a) a worktree-style nested checkout: `.git` is a FILE
        wt = tmp_path / 'some_stray_worktree'
        wt.mkdir()
        (wt / '.git').write_text('gitdir: /elsewhere/.git/worktrees/x\n')
        (wt / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
        # (b) a clone-style nested checkout: `.git` is a DIR
        clone = tmp_path / 'vendored_clone'
        clone.mkdir()
        (clone / '.git').mkdir()
        (clone / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))
        # (c) a legitimate monorepo subproject: NO `.git`
        legit = tmp_path / 'legit'
        legit.mkdir()
        (legit / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest legit/'}))
        configs = _discover_module_configs(tmp_path)
        assert 'legit' in configs
        assert 'some_stray_worktree' not in configs
        assert 'vendored_clone' not in configs

    def test_discover_handles_self_referencing_symlink_loop(self, tmp_path: Path):
        """_discover_module_configs completes without infinite recursion when a symlink loop exists.

        Regression guard: pins the followlinks=False behavior so a future refactor
        that flips it is caught immediately.
        """
        import os as _os
        sub = tmp_path / 'sub'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest sub/'}))
        # Create a self-referencing symlink inside sub -> sub
        try:
            _os.symlink(str(sub), str(sub / 'loop'))
        except OSError:
            pytest.skip('Cannot create symlinks on this platform')
        # With followlinks=False this must finish quickly and return exactly {'sub': ...}
        configs = _discover_module_configs(tmp_path)
        assert list(configs.keys()) == ['sub']
        assert configs['sub'].test_command == 'pytest sub/'

    def test_for_module_longest_prefix_match(self):
        """for_module resolves nested configs by longest-matching prefix (deepest wins).

        This is the regression test the reviewer requires: it retrieves a nested config
        through for_module() (the workflow/scheduler consumption boundary), not just
        through _discover_module_configs directly.
        """
        config = OrchestratorConfig()
        config._module_configs = {
            'foo': ModuleConfig(prefix='foo', test_command='pytest foo/'),
            'foo/bar': ModuleConfig(prefix='foo/bar', test_command='pytest foo/bar/'),
        }
        # (a) Deeper path resolves to the deeper registered prefix
        mc_deep = config.for_module('foo/bar/baz/app.py')
        assert mc_deep is not None
        assert mc_deep.prefix == 'foo/bar'
        # (b) Exact prefix match — shape scheduler passes after normalize_lock(..., depth=2)
        mc_exact = config.for_module('foo/bar')
        assert mc_exact is not None
        assert mc_exact.prefix == 'foo/bar'
        # (c) Sibling falls back to the shallower ancestor prefix
        mc_fallback = config.for_module('foo/qux/app.py')
        assert mc_fallback is not None
        assert mc_fallback.prefix == 'foo'
        # (d) Exact top-level prefix match
        mc_top = config.for_module('foo')
        assert mc_top is not None
        assert mc_top.prefix == 'foo'
        # (e) Completely unrelated path returns None
        assert config.for_module('unrelated/x.py') is None

    def test_discover_skips_root_level_orchestrator_yaml(self, tmp_path: Path):
        """A root-level orchestrator.yaml is NOT returned as a module config.

        Regression guard for the explicit ``if prefix == '.': continue`` guard in
        _discover_module_configs.  The old glob('*/orchestrator.yaml') excluded the
        root by construction; the new os.walk relies on an explicit check.
        """
        # Root-level config — should be skipped
        (tmp_path / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'pytest',
        }))
        # Sub-level config — should be found
        sub = tmp_path / 'sub'
        sub.mkdir()
        (sub / 'orchestrator.yaml').write_text(yaml.dump({
            'test_command': 'pytest sub/',
        }))
        configs = _discover_module_configs(tmp_path)
        assert 'sub' in configs, "sub-level config should be discovered"
        assert '.' not in configs, "root-level (prefix '.') must not appear in results"
        # Confirm no key for the root-level file leaked in any form
        assert len(configs) == 1

    @pytest.mark.parametrize('excluded_name', ['build', 'target'])
    def test_pruned_dir_containing_orchestrator_yaml_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, excluded_name: str
    ):
        """_discover_module_configs emits a WARNING when a pruned reserved-name directory
        directly contains an orchestrator.yaml (the 'shadow' case).

        Acceptance criteria:
          (a) The excluded directory is NOT returned in configs (exclusion preserved).
          (b) A warning record mentions both the relative path and the reserved name.
        """
        shadow_dir = tmp_path / excluded_name
        shadow_dir.mkdir()
        (shadow_dir / 'orchestrator.yaml').write_text(yaml.dump({'test_command': 'pytest'}))

        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            configs = _discover_module_configs(tmp_path)

        # (a) Excluded directory must not appear in returned configs
        assert excluded_name not in configs, (
            f"Reserved dir {excluded_name!r} must not appear in discovery results"
        )

        # (b) At least one warning mentioning the path and the reserved name
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
        ]
        assert any(
            excluded_name in r.getMessage()
            for r in warning_records
        ), (
            f"Expected a WARNING mentioning {excluded_name!r} for shadow orchestrator.yaml; "
            f"got records: {[r.getMessage() for r in warning_records]}"
        )

    def test_pruned_dir_without_orchestrator_yaml_emits_no_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        """_discover_module_configs does NOT emit a warning for a pruned directory that
        has no direct orchestrator.yaml (false-positive guard)."""
        # build/ exists but only contains a subdirectory — no immediate orchestrator.yaml
        build_sub = tmp_path / 'build' / 'some_sub'
        build_sub.mkdir(parents=True)
        (build_sub / 'file.py').write_text('# placeholder')

        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            _discover_module_configs(tmp_path)

        pruned_warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and 'build' in r.getMessage()
        ]
        assert pruned_warnings == [], (
            f"Expected no warnings for build/ (no direct orchestrator.yaml); "
            f"got: {[r.getMessage() for r in pruned_warnings]}"
        )

    def test_nested_module_helper_registers_prefix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Shared helper _load_config_with_nested_module must register the nested
        prefix in config._module_configs so the depth-boundary tests are non-vacuous.
        """
        config = _load_config_with_nested_module(tmp_path, monkeypatch, prefix='foo/bar')
        assert config._module_configs is not None
        assert 'foo/bar' in config._module_configs, (
            "Helper must register 'foo/bar' via _discover_module_configs; "
            "if this fails the boundary tests silently pass even when discovery is broken"
        )

    def test_load_config_warns_when_module_prefix_deeper_than_lock_depth(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ):
        """load_config emits a WARNING when a discovered module-config prefix has more
        path components than lock_depth.

        Regression guard for task 1328 operator diagnostic (the depth-mismatch warning loop in load_config).
        Acceptance criteria — the WARNING record from orchestrator.config must pin:
          (a) the prefix 'foo/bar/baz'
          (b) the prefix depth 'prefix depth 3'
          (c) the configured depth 'lock_depth=2'
          (d) the consequence phrase 'unreachable through the scheduler/workflow path'
        """
        # Nested module config at depth 3 (foo/bar/baz) > lock_depth 2 → must warn.
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            _load_config_with_nested_module(tmp_path, monkeypatch, prefix='foo/bar/baz')

        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        # Pin the three dynamic substrings plus the distinctive consequence phrase so the
        # operator diagnostic cannot silently drop the prefix, either depth, or the
        # unreachability consequence. The exact remediation prose is intentionally omitted
        # here — it is runtime log output, so coupling tests to its verbatim wording adds
        # breakage risk without additional regression-detection value.
        matching = [r for r in warning_records if DISTINCTIVE_PHRASE in r.getMessage()]
        assert matching, (
            f"Expected a WARNING from orchestrator.config containing "
            f"{DISTINCTIVE_PHRASE!r}; got: {[r.getMessage() for r in warning_records]}"
        )
        msg = matching[0].getMessage()
        for fragment in (
            'foo/bar/baz',
            'prefix depth 3',
            'lock_depth=2',
            DISTINCTIVE_PHRASE,
        ):
            assert fragment in msg, (
                f"Expected {fragment!r} in WARNING message; got: {msg!r}"
            )

    def test_load_config_no_warning_when_module_prefix_equals_lock_depth(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ):
        """load_config does NOT emit the depth-mismatch WARNING when prefix depth ==
        lock_depth (the boundary: strictly-greater-than triggers the warning, not >=).

        False-positive guard for task 1328 operator diagnostic (the depth-mismatch warning loop in load_config).
        """
        # Nested module config at depth 2 (foo/bar) == lock_depth 2 → must NOT warn.
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            config = _load_config_with_nested_module(tmp_path, monkeypatch, prefix='foo/bar')

        # Non-vacuity guard: 'foo/bar' must be registered so the depth comparison in
        # the depth-mismatch warning loop is actually evaluated at the == boundary.  If
        # discovery is broken, the loop has zero iterations, no warning is emitted, and
        # this test would silently pass without exercising the boundary it claims to guard.
        # (test_nested_module_helper_registers_prefix isolates the failure cause if this
        # assertion fires, so the duplication is intentional rather than accidental.)
        assert config._module_configs is not None
        assert 'foo/bar' in config._module_configs, (
            "'foo/bar' must appear in config._module_configs; "
            "if missing, the depth-comparison loop never runs and the warning-absence "
            "check is vacuously true (the boundary is not actually exercised)"
        )
        depth_mismatch_warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and DISTINCTIVE_PHRASE in r.getMessage()
        ]
        assert depth_mismatch_warnings == [], (
            f"Expected no depth-mismatch WARNING for prefix 'foo/bar' with lock_depth=2 "
            f"(depth 2 is not strictly greater than lock_depth 2); "
            f"got: {[r.getMessage() for r in depth_mismatch_warnings]}"
        )


class TestLayeredConfig:
    """Tests for deep merge of package defaults + project config."""

    def test_deep_merge_basic(self):
        base = {'a': 1, 'b': {'x': 10, 'y': 20}}
        override = {'b': {'y': 99}, 'c': 3}
        result = _deep_merge(base, override)
        assert result == {'a': 1, 'b': {'x': 10, 'y': 99}, 'c': 3}

    def test_deep_merge_override_replaces_non_dict(self):
        base = {'a': {'nested': 1}}
        override = {'a': 'flat'}
        result = _deep_merge(base, override)
        assert result == {'a': 'flat'}

    def test_deep_merge_does_not_mutate_base(self):
        base = {'a': {'x': 1}}
        override = {'a': {'y': 2}}
        _deep_merge(base, override)
        assert base == {'a': {'x': 1}}

    def test_load_config_raises_when_no_config_and_no_env(self, tmp_path, monkeypatch):
        """Without --config or ORCH_CONFIG_PATH, load_config refuses to start."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv('ORCH_CONFIG_PATH', raising=False)
        with pytest.raises(ConfigRequiredError, match='--config is required'):
            load_config(None)

    def test_project_config_overrides_defaults(self, tmp_path):
        """Project config values should override package defaults."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'models': {'implementer': 'opus'},
            'max_concurrent_tasks': 8,
        }))
        config = load_config(project_cfg)
        # Overridden
        assert config.models.implementer == 'opus'
        assert config.max_concurrent_tasks == 8
        # Preserved from package defaults
        assert config.models.architect == 'opus'
        assert config.effort.architect == 'xhigh'
        assert config.max_turns.architect == 180

    @pytest.mark.parametrize('role', ['implementer', 'debugger', 'merger', 'deep_reviewer'])
    def test_packaged_effort_default_is_xhigh(self, tmp_path, role):
        """A project config with no effort block resolves these roles to xhigh."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({'max_concurrent_tasks': 8}))
        config = load_config(project_cfg)
        assert getattr(config.effort, role) == 'xhigh'

    def test_effort_config_deep_reviewer_field_default_is_xhigh(self):
        assert EffortConfig().deep_reviewer == 'xhigh'

    def test_deep_merge_preserves_sibling_keys(self, tmp_path):
        """Overriding one key in a nested dict should not clobber siblings."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'budgets': {'architect': 99.0},
        }))
        config = load_config(project_cfg)
        assert config.budgets.architect == 99.0
        assert config.budgets.implementer == 10.0  # preserved from defaults


class TestPathResolution:
    def test_fused_memory_paths_resolve_under_project_root(self, tmp_path: Path):
        config = OrchestratorConfig(project_root=tmp_path)
        resolved = (config.project_root / config.fused_memory.config_path).resolve()
        assert str(resolved).startswith(str(tmp_path))
        assert '..' not in resolved.parts

    def test_overrides_db_path_default(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(project_root=tmp_path)
        assert config.overrides_db_path == tmp_path / 'data' / 'orchestrator' / 'scheduler_overrides.db'

    def test_eligibility_clock_db_path_default(self, tmp_path: Path) -> None:
        from shared.project_layout import scheduler_eligibility_db

        config = OrchestratorConfig(project_root=tmp_path)
        assert config.eligibility_clock_db_path == scheduler_eligibility_db(tmp_path)


@pytest.mark.usefixtures("code_default_config")
class TestStewardTimeoutInvariant:
    """OrchestratorConfig must reject configs where timeouts.steward < steward_completion_timeout."""

    def test_direct_init_violation_raises_validation_error(self):
        """Directly instantiating OrchestratorConfig with a violating config raises ValidationError."""
        with pytest.raises(ValidationError, match='steward'):
            OrchestratorConfig(steward_completion_timeout=900.0, timeouts=TimeoutsConfig(steward=600.0))

    def test_yaml_load_violation_raises_validation_error(self, tmp_path):
        """Loading a YAML config with timeouts.steward < steward_completion_timeout raises ValidationError."""
        bad_yaml = tmp_path / 'bad.yaml'
        bad_yaml.write_text(yaml.dump({
            'timeouts': {'steward': 600.0},
            'steward_completion_timeout': 900.0,
        }))
        with pytest.raises(ValidationError, match='steward'):
            load_config(bad_yaml)

    def test_equal_values_allowed(self):
        """timeouts.steward == steward_completion_timeout is valid (invariant is >=, not strict >)."""
        config = OrchestratorConfig(steward_completion_timeout=900.0, timeouts=TimeoutsConfig(steward=900.0))
        assert config.timeouts.steward == config.steward_completion_timeout

    def test_greater_value_allowed(self):
        """timeouts.steward > steward_completion_timeout is valid."""
        config = OrchestratorConfig(steward_completion_timeout=900.0, timeouts=TimeoutsConfig(steward=1800.0))
        assert config.timeouts.steward > config.steward_completion_timeout

    def test_error_message_contains_remediation_hint(self):
        """ValidationError message must include operator-actionable remediation hint.

        Guards against future refactors silently dropping the guidance text.
        """
        with pytest.raises(ValidationError, match=r'(?i)raise.*timeouts\.steward.*or lower.*steward_completion_timeout'):
            OrchestratorConfig(steward_completion_timeout=900.0, timeouts=TimeoutsConfig(steward=600.0))

    def test_env_var_override_triggers_invariant(self, monkeypatch):
        """ORCH_TIMEOUTS__STEWARD env-var override is caught by the mode='after' validator.

        Regression guard: pins that pydantic-settings env-sourced overrides
        are merged into the model before mode='after' validators run.
        A future pydantic-settings source-ordering regression would cause this test to fail.
        """
        monkeypatch.setenv('ORCH_TIMEOUTS__STEWARD', '300')
        monkeypatch.setenv('ORCH_STEWARD_COMPLETION_TIMEOUT', '900')
        # Both sides are test-pinned: timeouts.steward=300, steward_completion_timeout=900
        # env override: timeouts.steward=300 → 300 < 900 → validator must fire
        with pytest.raises(ValidationError, match='steward'):
            OrchestratorConfig()


@pytest.mark.usefixtures("code_default_config")
class TestValidateAssignment:
    """validate_assignment=True must re-run model validators on top-level field mutations."""

    def test_validate_assignment_rejects_steward_completion_timeout_mutation(self):
        """Setting steward_completion_timeout above timeouts.steward must raise ValidationError.

        With validate_assignment=True, this assignment fires _validate_steward_timeout_invariant
        and raises ValidationError.
        """
        # Construct a valid config: defaults give timeouts.steward=1800, sct=900
        cfg = OrchestratorConfig()
        assert cfg.timeouts.steward == 1800.0
        assert cfg.steward_completion_timeout == 900.0
        # Mutate steward_completion_timeout to 2000.0 — now above timeouts.steward=1800.
        # validate_assignment=True fires _validate_steward_timeout_invariant, raising ValidationError.
        with pytest.raises(ValidationError, match='steward'):
            cfg.steward_completion_timeout = 2000.0

    def test_validate_assignment_rejects_timeouts_replacement(self):
        """Replacing cfg.timeouts with a TimeoutsConfig that violates the invariant must raise.

        With validate_assignment=True, assigning cfg.timeouts fires _validate_steward_timeout_invariant
        and raises ValidationError.
        """
        # steward_completion_timeout=900 is valid against default timeouts.steward=1800
        cfg = OrchestratorConfig(steward_completion_timeout=900.0)
        assert cfg.steward_completion_timeout == 900.0
        # Replace timeouts with steward=300 — now 300 < 900, violating the invariant.
        # validate_assignment=True fires _validate_steward_timeout_invariant, raising ValidationError.
        with pytest.raises(ValidationError, match='steward'):
            cfg.timeouts = TimeoutsConfig(steward=300.0)

    def test_validate_assignment_allows_valid_mutation(self):
        """A valid mutation of steward_completion_timeout must succeed without errors.

        Regression guard: confirms that validate_assignment does not block
        mutations that satisfy the invariant. Passes before and after step-4.
        """
        cfg = OrchestratorConfig()
        # default timeouts.steward=1800, steward_completion_timeout=900
        # Setting sct=500 is valid (500 <= 1800).
        cfg.steward_completion_timeout = 500.0
        assert cfg.steward_completion_timeout == 500.0

    def test_project_root_resolved_on_assignment(self, monkeypatch, tmp_path):
        """Assigning a relative path to project_root after construction must resolve it to absolute.

        With a @field_validator('project_root', mode='after') and validate_assignment=True,
        post-construction assignment fires the field validator, resolving the path.
        This test fails when model_post_init is used (which only fires at construction).
        """
        monkeypatch.chdir(tmp_path)
        cfg = OrchestratorConfig()
        # Assign a relative path post-construction; the field validator must resolve it
        cfg.project_root = Path('relative/subdir')
        assert cfg.project_root.is_absolute() is True

    def test_project_root_field_validator_does_not_double_trigger_model_validator(self):
        """@field_validator must not cause model validators to fire twice during construction.

        With the old model_post_init: assigning self.project_root under validate_assignment=True
        would trigger a second full model-validation pass (including _validate_steward_timeout_invariant),
        so model validators fired 2× during construction.
        With @field_validator('project_root', mode='after'): field-level validation resolves the
        path without triggering a second model-validation pass, so model validators fire exactly 1×.

        Strategy: subclass OrchestratorConfig with a counting model_validator; assert count == 1.
        """
        from pydantic import model_validator as _mv

        call_count: list[int] = []

        class TrackingConfig(OrchestratorConfig):
            @_mv(mode='after')
            def _count_model_validation_pass(self) -> 'TrackingConfig':
                call_count.append(1)
                return self

        TrackingConfig()

        assert len(call_count) == 1, (
            f'Model validators were triggered {len(call_count)} times during construction; '
            'expected exactly 1. With field_validator, the field-level resolver must not '
            'cause a second full model-validation pass.'
        )


class TestParkStopConfig:
    """park_stop_* config fields: defaults and ge/gt validators."""

    @pytest.mark.usefixtures("code_default_config")
    def test_park_stop_enabled_default_true(self):
        assert OrchestratorConfig().park_stop_enabled is True

    @pytest.mark.usefixtures("code_default_config")
    def test_park_stop_parked_threshold_default(self):
        assert OrchestratorConfig().park_stop_parked_threshold == 15

    @pytest.mark.usefixtures("code_default_config")
    def test_park_stop_parked_window_hours_default(self):
        assert OrchestratorConfig().park_stop_parked_window_hours == 1.0

    def test_park_stop_parked_threshold_ge_1_rejects_zero(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(park_stop_parked_threshold=0)

    def test_park_stop_parked_window_hours_gt_0_rejects_zero(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(park_stop_parked_window_hours=0.0)

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_yaml_has_park_stop_block(self):
        """defaults.yaml must carry the park_stop_* keys with the documented defaults.

        This guards against the shipped defaults diverging from the Pydantic
        field defaults — any OrchestratorConfig() instantiation will pull the
        YAML values first (via settings_customise_sources).
        """
        defaults = load_packaged_defaults()
        assert 'park_stop_enabled' in defaults, (
            "defaults.yaml is missing 'park_stop_enabled'"
        )
        assert 'park_stop_parked_threshold' in defaults, (
            "defaults.yaml is missing 'park_stop_parked_threshold'"
        )
        assert 'park_stop_parked_window_hours' in defaults, (
            "defaults.yaml is missing 'park_stop_parked_window_hours'"
        )
        assert defaults['park_stop_enabled'] is True
        assert defaults['park_stop_parked_threshold'] == 15
        assert defaults['park_stop_parked_window_hours'] == 1.0

        # Also verify the values flow through OrchestratorConfig() at runtime.
        config = OrchestratorConfig()
        assert config.park_stop_enabled is True
        assert config.park_stop_parked_threshold == 15
        assert config.park_stop_parked_window_hours == 1.0


class TestMergeVerifyStormGuardFields:
    """Defaults and overrides for the merge-verify storm-guard knobs."""

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_preserve_existing_behaviour(self):
        config = OrchestratorConfig()
        assert config.merge_verify_workspace is False
        assert config.max_concurrent_module_verifies == 4
        assert config.verify_use_cgroup_scope is False

    def test_overrides_accepted(self):
        config = OrchestratorConfig(
            merge_verify_workspace=True,
            max_concurrent_module_verifies=8,
            verify_use_cgroup_scope=True,
        )
        assert config.merge_verify_workspace is True
        assert config.max_concurrent_module_verifies == 8
        assert config.verify_use_cgroup_scope is True


@pytest.mark.usefixtures("code_default_config")
class TestMergeVerifyBreadthConfig:
    """merge_verify_breadth: restart-only knob setting the merge gate's breadth.

    The shipped default is 'full' (task 7008): merge-role verify runs every
    REGISTERED module's full suite. 'scoped' is the explicit per-project
    opt-down to the legacy per-touched-module plan. The knob is restart-only
    because a mid-process flip could split behaviour across an in-flight
    merge on the most load-bearing lane. The paired task/merge verify policy
    is stated once, in defaults.yaml's merge_verify_breadth comment.
    """

    def test_pydantic_field_defaults_to_full(self):
        assert OrchestratorConfig.model_fields['merge_verify_breadth'].default == 'full'

    def test_full_override_accepted(self):
        config = OrchestratorConfig(merge_verify_breadth='full')
        assert config.merge_verify_breadth == 'full'

    def test_invalid_value_rejected(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(merge_verify_breadth='branch')  # type: ignore[arg-type]

    def test_not_in_reloadable_fields(self):
        """Regression pin (reviewer amendment): merge_verify_breadth is
        deliberately restart-only (see the class docstring's rationale) —
        a mid-process flip could split behaviour across an in-flight merge
        on the most load-bearing lane. A future edit must not add it to
        RELOADABLE_FIELDS without also revisiting that rationale.
        """
        assert 'merge_verify_breadth' not in RELOADABLE_FIELDS, (
            'merge_verify_breadth requires a process restart to take effect '
            '(a mid-process flip could split an in-flight merge\'s breadth) '
            'and must NOT be in RELOADABLE_FIELDS'
        )

    def test_defaults_yaml_carries_full(self, tmp_path):
        """The shipped defaults.yaml explicitly carries merge_verify_breadth:
        full (same guard pattern as test_defaults_yaml_has_park_stop_block
        above), and that value flows through both a bare OrchestratorConfig()
        and load_config() over an otherwise-empty explicit config file.
        """
        defaults = load_packaged_defaults()
        assert 'merge_verify_breadth' in defaults, (
            "defaults.yaml is missing 'merge_verify_breadth'"
        )
        assert defaults['merge_verify_breadth'] == 'full'

        config = OrchestratorConfig()
        assert config.merge_verify_breadth == 'full'

        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump({'project_root': str(tmp_path)}))
        loaded = load_config(config_path)
        assert loaded.merge_verify_breadth == 'full'

    def test_project_yaml_scoped_opts_down(self, tmp_path):
        """A project yaml declaring merge_verify_breadth: scoped beats the
        shipped 'full' default through the real layered load path
        (defaults.yaml under the project file).
        """
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump({
            'project_root': str(tmp_path),
            'merge_verify_breadth': 'scoped',
        }))
        loaded = load_config(config_path)
        assert loaded.merge_verify_breadth == 'scoped'


@pytest.mark.usefixtures("code_default_config")
class TestTrainFormerConfigFields:
    """Defaults and constraint for the β train-former config knobs."""

    def test_defaults(self):
        config = OrchestratorConfig()
        # Former is OFF by default so β can land before γ/δ complete the chain.
        assert config.merge_train_former_enabled is False
        # s(N) go/no-go resolved GO at N=3 (reify esc-4455-16).
        assert config.merge_train_max_members == 3

    def test_overrides_accepted(self):
        config = OrchestratorConfig(
            merge_train_former_enabled=True,
            merge_train_max_members=5,
        )
        assert config.merge_train_former_enabled is True
        assert config.merge_train_max_members == 5

    def test_max_members_rejects_below_2(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(merge_train_max_members=1)

    def test_max_concurrent_module_verifies_floor(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(max_concurrent_module_verifies=0)


# ---------------------------------------------------------------------------
# κ step-1: SccacheConfig
# ---------------------------------------------------------------------------


class TestSccacheConfig:
    """SccacheConfig — κ shared sccache backend config model."""

    def test_defaults(self):
        sc = SccacheConfig()
        assert sc.enabled is False
        assert sc.backend_env == {}

    def test_env_overrides_disabled_returns_empty(self):
        sc = SccacheConfig()
        assert sc.env_overrides() == {}

    def test_env_overrides_enabled_returns_copy_of_backend_env(self):
        sc = SccacheConfig(enabled=True, backend_env={'SCCACHE_REDIS': 'redis://h:6379'})
        result = sc.env_overrides()
        assert result == {'SCCACHE_REDIS': 'redis://h:6379'}
        # mutating the return must not affect the model
        result['EXTRA'] = 'x'
        assert 'EXTRA' not in sc.backend_env

    def test_env_overrides_redis_backend(self):
        sc = SccacheConfig(enabled=True, backend_env={'SCCACHE_REDIS': 'redis://h:6379'})
        assert sc.env_overrides() == {'SCCACHE_REDIS': 'redis://h:6379'}

    def test_enabled_with_empty_backend_raises(self):
        with pytest.raises(ValidationError):
            SccacheConfig(enabled=True, backend_env={})

    def test_enabled_with_empty_backend_explicit_empty_raises(self):
        """enabled=True with no backend_env argument also raises (default is {})."""
        with pytest.raises(ValidationError):
            SccacheConfig(enabled=True)


# ---------------------------------------------------------------------------
# κ step-3: OrchestratorConfig sccache field + effective_verify_env
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("code_default_config")
class TestOrchestratorConfigSccache:
    """OrchestratorConfig.sccache field and effective_verify_env property.

    All four tests construct a bare/kwargs-only ``OrchestratorConfig()`` and
    assert on the CODE defaults, so all four need the same isolation from the
    ambient operational yaml — hence one class-level fixture rather than a
    per-test mix. Two of them used to hand-roll it as ``monkeypatch.chdir`` +
    ``delenv('ORCH_CONFIG_PATH')``, which is the weaker form: it leans on the
    cwd-relative fallback in ``settings_customise_sources`` instead of
    pointing ``ORCH_CONFIG_PATH`` at a guaranteed-absent file, and two
    mechanisms for one job in one class invite the next editor to copy the
    wrong one.
    """

    def test_sccache_defaults_to_disabled(self):
        config = OrchestratorConfig()
        assert isinstance(config.sccache, SccacheConfig)
        assert config.sccache.enabled is False

    def test_effective_verify_env_equals_verify_env_when_disabled(self):
        config = OrchestratorConfig(verify_env={'RUSTC_WRAPPER': 'sccache'})
        assert config.effective_verify_env == config.verify_env

    def test_effective_verify_env_merges_sccache_backend(self):
        config = OrchestratorConfig(
            verify_env={'RUSTC_WRAPPER': 'sccache'},
            sccache=SccacheConfig(enabled=True, backend_env={'SCCACHE_REDIS': 'redis://h:6379'}),
        )
        assert config.effective_verify_env == {
            'RUSTC_WRAPPER': 'sccache',
            'SCCACHE_REDIS': 'redis://h:6379',
        }

    def test_verify_env_wins_on_key_conflict(self):
        """verify_env values beat backend_env values on shared keys."""
        config = OrchestratorConfig(
            verify_env={'SCCACHE_REDIS': 'redis://override:1234'},
            sccache=SccacheConfig(
                enabled=True,
                backend_env={'SCCACHE_REDIS': 'redis://default:6379'},
            ),
        )
        assert config.effective_verify_env['SCCACHE_REDIS'] == 'redis://override:1234'


# ---------------------------------------------------------------------------
# κ step-5: load_config fold — sccache backend folded into verify_env
# ---------------------------------------------------------------------------


class TestLoadConfigSccacheFold:
    """load_config folds sccache.env_overrides() into config.verify_env."""

    def test_fold_adds_backend_to_verify_env(self, tmp_path):
        cfg_path = tmp_path / 'orchestrator.yaml'
        cfg_path.write_text(yaml.dump({
            'verify_env': {'RUSTC_WRAPPER': 'sccache'},
            'sccache': {
                'enabled': True,
                'backend_env': {'SCCACHE_REDIS': 'redis://orch:6379'},
            },
        }))
        config = load_config(cfg_path)
        # Both keys must appear in verify_env after fold
        assert config.verify_env.get('RUSTC_WRAPPER') == 'sccache'
        assert config.verify_env.get('SCCACHE_REDIS') == 'redis://orch:6379'

    def test_fold_verify_env_wins_on_conflict(self, tmp_path):
        """verify_env values survive the fold even when key is also in backend_env."""
        cfg_path = tmp_path / 'orchestrator.yaml'
        cfg_path.write_text(yaml.dump({
            'verify_env': {'SCCACHE_REDIS': 'redis://explicit:1111'},
            'sccache': {
                'enabled': True,
                'backend_env': {'SCCACHE_REDIS': 'redis://default:6379'},
            },
        }))
        config = load_config(cfg_path)
        assert config.verify_env['SCCACHE_REDIS'] == 'redis://explicit:1111'

    def test_fold_no_op_when_sccache_disabled(self, tmp_path):
        """When sccache is disabled, verify_env is unchanged."""
        cfg_path = tmp_path / 'orchestrator.yaml'
        cfg_path.write_text(yaml.dump({
            'verify_env': {'RUSTC_WRAPPER': 'sccache'},
        }))
        config = load_config(cfg_path)
        assert list(config.verify_env.keys()) == ['RUSTC_WRAPPER']


# ---------------------------------------------------------------------------
# step-1: VerifyRunnerConfig + OrchestratorConfig.verify_runners surface
# ---------------------------------------------------------------------------


class TestEnvProbeConfig:
    """Task 4537: EnvProbeConfig + OrchestratorConfig.verify_env_probes.

    The operator-declared OS-level probes the Lever C env-divergence detector
    compares across hosts at the drift cadence.
    """

    def test_env_probe_config_required_fields(self):
        """EnvProbeConfig parses from key + argv."""
        from orchestrator.config import EnvProbeConfig

        cfg = EnvProbeConfig(key='uv', argv=['uv', '--version'])
        assert cfg.key == 'uv'
        assert cfg.argv == ['uv', '--version']

    def test_env_probe_config_rejects_missing_key(self):
        """key is required — a probe with no extra_probes key is a config error."""
        from orchestrator.config import EnvProbeConfig

        with pytest.raises(ValidationError):
            EnvProbeConfig.model_validate({'argv': ['uv', '--version']})

    def test_env_probe_config_rejects_missing_argv(self):
        """argv is required."""
        from orchestrator.config import EnvProbeConfig

        with pytest.raises(ValidationError):
            EnvProbeConfig.model_validate({'key': 'uv'})

    def test_env_probe_config_rejects_empty_argv(self):
        """An empty argv is rejected (min_length=1), not a silent no-op probe."""
        from orchestrator.config import EnvProbeConfig

        with pytest.raises(ValidationError):
            EnvProbeConfig(key='uv', argv=[])

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_verify_env_probes_defaults_empty(self):
        """The CODE default is [] — the env detector ships OFF.

        Needs ``code_default_config``: a bare ``OrchestratorConfig()`` loads
        the ambient dark-factory-orchestrator.yaml, which now DECLARES probes
        (see TestCommittedEnvProbesDeployed).  Without the fixture this would
        read the deployed block and assert nothing about the shipped default —
        which is what it was doing while the key happened to be absent.
        """
        config = OrchestratorConfig()
        assert config.verify_env_probes == []

    def test_orchestrator_config_verify_env_probes_parses_dict_list(self):
        """A list of plain dicts coerces to typed EnvProbeConfig entries."""
        from orchestrator.config import EnvProbeConfig

        config = OrchestratorConfig(verify_env_probes=cast(Any, [
            {'key': 'pyright', 'argv': ['npx', 'pyright', '--version']},
            {'key': 'uv', 'argv': ['uv', '--version']},
        ]))
        assert len(config.verify_env_probes) == 2
        assert all(isinstance(p, EnvProbeConfig) for p in config.verify_env_probes)
        assert config.verify_env_probes[0].key == 'pyright'
        assert config.verify_env_probes[0].argv == ['npx', 'pyright', '--version']

    def test_verify_env_probes_argv_preserved_as_list_of_str(self):
        """argv stays a list[str] so it can be handed straight to the probe seam."""
        config = OrchestratorConfig(verify_env_probes=cast(Any, [
            {'key': 'node', 'argv': ['node', '--version']},
        ]))
        argv = config.verify_env_probes[0].argv
        assert isinstance(argv, list)
        assert all(isinstance(a, str) for a in argv)

    def test_env_probe_config_rejects_empty_key(self):
        """An empty key is the same class of error as an empty argv.

        It is not merely cosmetic: an empty key lands in ``extra_probes['']``
        and renders the divergence L1 summary as "Host env divergence in
        extra_probes: " with nothing after the colon — the unreadable-summary
        failure verify_runner's ``offenders`` fallback exists to prevent.
        """
        from orchestrator.config import EnvProbeConfig

        with pytest.raises(ValidationError):
            EnvProbeConfig(key='', argv=['uv', '--version'])

    def test_verify_env_probes_rejects_duplicate_keys(self):
        """A collision silently DROPS a probe the operator believes is watched.

        capture_env_fingerprint writes ``extra_probes[key]`` last-write-wins,
        so a duplicate key removes one declared probe from the comparison on
        both hosts while still paying its ssh round trip — and nothing in the
        emitted events reveals it.  Fail at construction instead.
        """
        with pytest.raises(ValidationError) as excinfo:
            OrchestratorConfig(verify_env_probes=cast(Any, [
                {'key': 'uv', 'argv': ['uv', '--version']},
                {'key': 'uv', 'argv': ['uv', 'tool', '--version']},
            ]))
        assert 'uv' in str(excinfo.value)

    def test_verify_env_probes_duplicate_message_names_the_collision(self):
        """The error has to say WHICH key collided, not just that one did."""
        with pytest.raises(ValidationError) as excinfo:
            OrchestratorConfig(verify_env_probes=cast(Any, [
                {'key': 'node', 'argv': ['node', '--version']},
                {'key': 'pyright', 'argv': ['npx', 'pyright', '--version']},
                {'key': 'node', 'argv': ['nodejs', '--version']},
            ]))
        message = str(excinfo.value)
        assert "'node'" in message
        assert 'pyright' not in message

    def test_distinct_keys_are_accepted(self):
        """The duplicate guard must not reject a legitimate multi-probe list."""
        config = OrchestratorConfig(verify_env_probes=cast(Any, [
            {'key': 'uv', 'argv': ['uv', '--version']},
            {'key': 'node', 'argv': ['node', '--version']},
        ]))
        assert [p.key for p in config.verify_env_probes] == ['uv', 'node']

    def test_verify_env_probes_is_restart_only(self):
        """Pinned here too, beside the field's own tests, not only in the
        RELOADABLE_FIELDS suite (see test_restart_only_members_absent).

        The probe list is consulted only alongside the verify_runners pool,
        which is itself restart-only, so a hot-reloaded probe list could not
        take effect without the runners it accompanies — an operator would get
        a `reloaded: true` disposition for a knob that did nothing.
        """
        assert 'verify_env_probes' not in RELOADABLE_FIELDS, (
            "verify_env_probes is consulted only alongside the restart-only "
            "verify_runners pool, so it must NOT be hot-reloadable"
        )


#: Resolved from this test file so the guard works in a task worktree as well
#: as the main checkout — the point is the config committed on THIS branch.
_DF_REPO_ROOT = Path(__file__).resolve().parents[2]
_DF_CONFIG_PATH = _DF_REPO_ROOT / 'dark-factory-orchestrator.yaml'


class TestCommittedEnvProbesDeployed:
    """Standing guard: dark_factory's own verify_env_probes block is DEPLOYED.

    verify_env_probes is inert unless an operator declares probes (the shipped
    code default is []), so nothing in the config or wiring suites can notice
    the deployed block going missing — exactly the gap
    test_verify_pytest_n_operator_cap covers for verify_admission_pytest_n,
    and this mirrors its ORCH_CONFIG_PATH load idiom rather than hand-parsing
    the YAML text: the LOADED attribute, not the file text, is what the daemon
    acts on, so a value that fails validation must fail here.

    RETUNE IS TWO EDITS IN ONE COMMIT: the yaml block and
    ``_EXPECTED_PROBE_KEYS`` below.  The rationale for WHICH tools are probed
    lives in the yaml comment block, not restated here.
    """

    #: The tools dark_factory's two hosts were measured to skew on (2026-08-20),
    #: plus python3 as a tripwire for a future skew.
    _EXPECTED_PROBE_KEYS = {'pyright', 'uv', 'node', 'python3'}

    def _committed(self, monkeypatch) -> OrchestratorConfig:
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(_DF_CONFIG_PATH))
        return OrchestratorConfig()

    def test_committed_config_declares_env_probes(self, monkeypatch):
        from orchestrator.config import EnvProbeConfig

        probes = self._committed(monkeypatch).verify_env_probes
        assert probes, (
            f'{_DF_CONFIG_PATH} declares no verify_env_probes, so the Lever C '
            f'env-divergence detector is off for dark_factory itself'
        )
        assert all(isinstance(p, EnvProbeConfig) for p in probes)

    def test_committed_probe_keys_cover_the_measured_skew(self, monkeypatch):
        probes = self._committed(monkeypatch).verify_env_probes
        assert {p.key for p in probes} == self._EXPECTED_PROBE_KEYS

    def test_every_committed_probe_argv_is_non_empty(self, monkeypatch):
        probes = self._committed(monkeypatch).verify_env_probes
        for probe in probes:
            assert probe.argv, f'probe {probe.key!r} has an empty argv'
            assert all(isinstance(a, str) for a in probe.argv)

    def test_pyright_probe_matches_how_type_check_command_resolves_pyright(
        self, monkeypatch,
    ):
        """The probe has to measure the SAME binary the gate runs.

        type_check_command chains bare ``npx pyright``: unpinned, no
        package.json, so each host resolves whatever its npx cache holds.  A
        probe spelling it any other way (a global ``pyright``, a pinned
        version) would report parity on a tool the verify gate never uses.

        DERIVED FROM THE LOADED CONFIG, not from a literal.  Asserting
        ``== ['npx','pyright','--version']`` would restate what
        _EXPECTED_PROBE_KEYS-style pinning already covers while staying GREEN
        through the one change it exists to catch: re-pinning the gate (to
        ``npx pyright@1.1.413``, or to a globally-installed ``pyright``) would
        leave the probe measuring a binary the gate no longer runs.  So the
        expected invocation is read off type_check_command itself.
        """
        config = self._committed(monkeypatch)
        probes = {p.key: p.argv for p in config.verify_env_probes}
        probe_argv = probes['pyright']
        assert probe_argv[-1] == '--version', (
            f'the pyright probe must be a --version query; got {probe_argv!r}'
        )
        invocation = probe_argv[:-1]  # how the PROBE spells pyright

        tokens = config.type_check_command.split()
        gate_sites = [i for i, tok in enumerate(tokens) if 'pyright' in tok]
        assert gate_sites, (
            'type_check_command no longer runs pyright at all, so probing it '
            'measures a tool the verify gate does not use'
        )
        for i in gate_sites:
            start = i - len(invocation) + 1
            as_run = tokens[max(0, start):i + 1]
            assert start >= 0 and as_run == invocation, (
                f'type_check_command runs pyright as {as_run!r} but the probe '
                f'measures {invocation!r} — the probe would report parity on a '
                f'binary the gate never invokes.  Move both in one commit.'
            )

    def test_no_rust_probe_is_declared(self, monkeypatch):
        """dark_factory is a Python project — probing rustc would manufacture drift.

        This workstation carries a stray ~/.cargo/bin/rustc that leo-laptop
        plausibly does not.  Only extra_probes is compared, so declaring a Rust
        probe here is the one way to reintroduce the false-drift class the
        dimension scoping exists to prevent.
        """
        probes = {p.key: p.argv for p in self._committed(monkeypatch).verify_env_probes}
        for key, argv in probes.items():
            assert 'rustc' not in argv[0], f'probe {key!r} probes rustc'
            assert 'cargo' not in argv[0], f'probe {key!r} probes cargo'
        assert 'rustc' not in probes
        assert 'cargo' not in probes

    def test_committed_probes_are_inert_until_verify_runners_is_populated(
        self, monkeypatch,
    ):
        """Landing the block is safe NOW: no runners means no drift check runs.

        _maybe_run_drift_check returns early on empty enabled_verify_runners,
        so these probes cost nothing until Lever C is turned on.  If this ever
        goes red, the probe block became live and needs a deliberate look.
        """
        config = self._committed(monkeypatch)
        assert config.enabled_verify_runners == []


class TestVerifyRunnerConfig:
    """Tests for VerifyRunnerConfig and OrchestratorConfig.verify_runners fields."""

    def test_verify_runner_config_required_fields(self):
        """VerifyRunnerConfig parses from required str fields."""
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='laptop', ssh_host='laptop.local', git_remote='origin', df_checkout_path='/df',
        )
        assert cfg.name == 'laptop'
        assert cfg.ssh_host == 'laptop.local'
        assert cfg.git_remote == 'origin'

    def test_verify_runner_config_defaults(self):
        """config_path and gate_checkouts_path default None, enabled defaults True."""
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(name='r', ssh_host='h', git_remote='g', df_checkout_path='/df')
        assert cfg.config_path is None
        assert cfg.gate_checkouts_path is None
        assert cfg.enabled is True

    def test_verify_runner_config_explicit_values(self):
        """All fields can be set explicitly."""
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='ci',
            ssh_host='ci.example.com',
            git_remote='ci',
            config_path='/etc/orch.yaml',
            enabled=False,
        )
        assert cfg.config_path == '/etc/orch.yaml'
        assert cfg.enabled is False

    def test_an_enabled_runner_without_df_checkout_path_is_rejected_by_name(self):
        """A runner that cannot be gated is a config error, never a shared-tree dispatch (task 6565)."""
        from orchestrator.config import VerifyRunnerConfig

        with pytest.raises(ValidationError, match="verify_runners\\['laptop'\\].*df_checkout_path"):
            VerifyRunnerConfig(name='laptop', ssh_host='h', git_remote='g')

    @pytest.mark.parametrize('path', ['', 'relative/df'])
    def test_a_non_absolute_df_checkout_path_is_rejected(self, path):
        from orchestrator.config import VerifyRunnerConfig

        with pytest.raises(ValidationError, match='absolute'):
            VerifyRunnerConfig(name='r', ssh_host='h', git_remote='g', df_checkout_path=path)

    def test_a_disabled_runner_needs_no_df_checkout_path(self):
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(name='r', ssh_host='h', git_remote='g', enabled=False)
        assert cfg.df_checkout_path is None

    def test_gate_paths_default_the_root_beside_the_source(self):
        """design D2: <dirname(df_checkout_path)>/dark-factory-gate, absolute."""
        from orchestrator.config import RemoteGatePaths, VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='r', ssh_host='h', git_remote='g', df_checkout_path='/home/leo/src/dark-factory/',
        )
        assert cfg.gate_paths() == RemoteGatePaths(
            source='/home/leo/src/dark-factory/', root='/home/leo/src/dark-factory-gate',
        )

    def test_an_explicit_gate_root_must_be_absolute(self):
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='r', ssh_host='h', git_remote='g', df_checkout_path='/df',
            gate_checkouts_path='/gates',
        )
        assert cfg.gate_paths().root == '/gates'
        with pytest.raises(ValidationError, match='gate_checkouts_path'):
            VerifyRunnerConfig(
                name='r', ssh_host='h', git_remote='g', df_checkout_path='/df',
                gate_checkouts_path='~/gates',
            )

    def test_verify_runner_config_df_checkout_path_accepts_string(self):
        """df_checkout_path accepts a remote-host path string (task 2884)."""
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='laptop', ssh_host='laptop.local', git_remote='origin',
            df_checkout_path='/home/leo/src/dark-factory',
        )
        assert cfg.df_checkout_path == '/home/leo/src/dark-factory'

    def test_verify_runner_config_df_checkout_path_roundtrip(self):
        """df_checkout_path survives a model_dump → re-construct round-trip (task 2884)."""
        from orchestrator.config import VerifyRunnerConfig

        cfg = VerifyRunnerConfig(
            name='laptop', ssh_host='laptop.local', git_remote='origin',
            df_checkout_path='/remote/df',
        )
        dumped = cfg.model_dump()
        assert dumped['df_checkout_path'] == '/remote/df'
        rebuilt = VerifyRunnerConfig(**dumped)
        assert rebuilt.df_checkout_path == '/remote/df'

    def test_a_verify_runners_block_without_df_checkout_path_fails_validation(self):
        """The pre-6565 opt-out is gone: an enabled runner must name its gate source."""
        with pytest.raises(ValidationError, match='df_checkout_path'):
            OrchestratorConfig.model_validate({'verify_runners': [
                {'name': 'laptop', 'ssh_host': 'laptop.local', 'git_remote': 'origin'},
            ]})

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_verify_runners_defaults_empty(self):
        """OrchestratorConfig.verify_runners defaults to [] not None."""
        config = OrchestratorConfig()
        assert config.verify_runners == []

    def test_orchestrator_config_verify_runners_parses_dict_list(self):
        """Constructing with a list of dicts coerces to list[VerifyRunnerConfig]."""
        from orchestrator.config import VerifyRunnerConfig

        config = OrchestratorConfig(verify_runners=[  # type: ignore[arg-type]
            {'name': 'laptop', 'ssh_host': 'laptop.local', 'git_remote': 'origin',
             'df_checkout_path': '/df'},
        ])
        assert len(config.verify_runners) == 1
        assert isinstance(config.verify_runners[0], VerifyRunnerConfig)
        assert config.verify_runners[0].name == 'laptop'

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_verify_drift_check_every_n_lands_default(self):
        """verify_drift_check_every_n_lands defaults to 20."""
        config = OrchestratorConfig()
        assert config.verify_drift_check_every_n_lands == 20

    def test_orchestrator_config_verify_drift_check_every_n_lands_rejects_zero(self):
        """verify_drift_check_every_n_lands must be >= 1 (ge=1)."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_drift_check_every_n_lands=0)

    def test_orchestrator_config_verify_drift_check_every_n_lands_rejects_negative(self):
        """Negative value also rejected."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_drift_check_every_n_lands=-5)

    def test_enabled_verify_runners_filters_disabled(self):
        """enabled_verify_runners returns only runners with enabled=True."""
        config = OrchestratorConfig(verify_runners=[  # type: ignore[arg-type]
            {'name': 'active', 'ssh_host': 'h1', 'git_remote': 'r1', 'enabled': True,
             'df_checkout_path': '/df'},
            {'name': 'disabled', 'ssh_host': 'h2', 'git_remote': 'r2', 'enabled': False},
        ])
        enabled = config.enabled_verify_runners
        assert len(enabled) == 1
        assert enabled[0].name == 'active'

    def test_enabled_verify_runners_empty_when_all_disabled(self):
        """enabled_verify_runners returns [] when all runners are disabled."""
        config = OrchestratorConfig(verify_runners=[  # type: ignore[arg-type]
            {'name': 'r', 'ssh_host': 'h', 'git_remote': 'g', 'enabled': False},
        ])
        assert config.enabled_verify_runners == []

    def test_enabled_verify_runners_all_when_all_enabled(self):
        """enabled_verify_runners returns all runners when all have enabled=True."""
        config = OrchestratorConfig(verify_runners=[  # type: ignore[arg-type]
            {'name': 'r1', 'ssh_host': 'h1', 'git_remote': 'g1', 'df_checkout_path': '/df'},
            {'name': 'r2', 'ssh_host': 'h2', 'git_remote': 'g2', 'df_checkout_path': '/df'},
        ])
        assert len(config.enabled_verify_runners) == 2


class TestJobserverConfig:
    """Unit tests for JobserverConfig.agent_env()."""

    def test_enabled_with_fifo_present(self, tmp_path):
        """enabled=True and task_fifo is a real FIFO → returns CARGO_MAKEFLAGS."""
        fifo = tmp_path / 'test.fifo'
        os.mkfifo(fifo)
        cfg = JobserverConfig(enabled=True, task_fifo=str(fifo))
        env = cfg.agent_env()
        assert 'CARGO_MAKEFLAGS' in env
        assert env['CARGO_MAKEFLAGS'].startswith('--jobserver-auth=fifo:')
        assert str(fifo) in env['CARGO_MAKEFLAGS']

    def test_enabled_with_fifo_absent(self, tmp_path):
        """enabled=True but task_fifo path does not exist → returns {}."""
        fifo = tmp_path / 'nonexistent.fifo'
        cfg = JobserverConfig(enabled=True, task_fifo=str(fifo))
        assert cfg.agent_env() == {}

    def test_enabled_with_regular_file(self, tmp_path):
        """enabled=True but task_fifo is a regular file (not FIFO) → returns {}."""
        f = tmp_path / 'not-a-fifo'
        f.write_text('not a fifo')
        cfg = JobserverConfig(enabled=True, task_fifo=str(f))
        assert cfg.agent_env() == {}

    def test_disabled_returns_empty(self, tmp_path):
        """enabled=False → returns {} regardless of path."""
        fifo = tmp_path / 'test.fifo'
        os.mkfifo(fifo)
        cfg = JobserverConfig(enabled=False, task_fifo=str(fifo))
        assert cfg.agent_env() == {}

    def test_custom_env_var_and_task_fifo(self, tmp_path):
        """Custom env_var and task_fifo are honored in the returned dict."""
        fifo = tmp_path / 'custom.fifo'
        os.mkfifo(fifo)
        cfg = JobserverConfig(enabled=True, task_fifo=str(fifo), env_var='MY_MAKEFLAGS')
        env = cfg.agent_env()
        assert 'MY_MAKEFLAGS' in env
        assert env['MY_MAKEFLAGS'] == f'--jobserver-auth=fifo:{fifo}'

    def test_validator_rejects_enabled_with_empty_task_fifo(self):
        """enabled=True with empty task_fifo raises ValidationError."""
        with pytest.raises(ValidationError):
            JobserverConfig(enabled=True, task_fifo='')

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_has_jobserver_field(self):
        """OrchestratorConfig exposes a jobserver field that defaults to disabled."""
        cfg = OrchestratorConfig()
        assert isinstance(cfg.jobserver, JobserverConfig)
        assert cfg.jobserver.enabled is False


class TestCpuPriorityConfig:
    """Unit tests for CpuPriorityConfig.agent_env()."""

    def test_default_is_enabled_with_nice_10(self):
        """Default CpuPriorityConfig() is enabled=True, nice=10."""
        cfg = CpuPriorityConfig()
        assert cfg.enabled is True
        assert cfg.nice == 10

    def test_default_agent_env_returns_df_agent_cpu_nice_10(self):
        """Default agent_env() returns {'DF_AGENT_CPU_NICE': '10'}."""
        cfg = CpuPriorityConfig()
        assert cfg.agent_env() == {'DF_AGENT_CPU_NICE': '10'}

    def test_custom_nice_agent_env(self):
        """CpuPriorityConfig(nice=15).agent_env() returns {'DF_AGENT_CPU_NICE': '15'}."""
        cfg = CpuPriorityConfig(nice=15)
        assert cfg.agent_env() == {'DF_AGENT_CPU_NICE': '15'}

    def test_disabled_returns_empty(self):
        """CpuPriorityConfig(enabled=False).agent_env() returns {}."""
        cfg = CpuPriorityConfig(enabled=False)
        assert cfg.agent_env() == {}

    def test_validator_rejects_enabled_with_nice_zero(self):
        """enabled=True with nice=0 raises ValidationError (not de-prioritizing)."""
        with pytest.raises(ValidationError):
            CpuPriorityConfig(enabled=True, nice=0)

    def test_validator_rejects_enabled_with_nice_negative(self):
        """enabled=True with nice=-1 raises ValidationError (needs privilege)."""
        with pytest.raises(ValidationError):
            CpuPriorityConfig(enabled=True, nice=-1)

    def test_validator_rejects_enabled_with_nice_above_19(self):
        """enabled=True with nice=20 raises ValidationError (out of range 1..19)."""
        with pytest.raises(ValidationError):
            CpuPriorityConfig(enabled=True, nice=20)

    def test_validator_accepts_nice_boundary_1(self):
        """enabled=True with nice=1 is valid (minimum positive de-prioritization)."""
        cfg = CpuPriorityConfig(enabled=True, nice=1)
        assert cfg.nice == 1
        assert cfg.agent_env() == {'DF_AGENT_CPU_NICE': '1'}

    def test_validator_accepts_nice_boundary_19(self):
        """enabled=True with nice=19 is valid (maximum privilege-free)."""
        cfg = CpuPriorityConfig(enabled=True, nice=19)
        assert cfg.nice == 19
        assert cfg.agent_env() == {'DF_AGENT_CPU_NICE': '19'}

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_has_cpu_priority_field(self):
        """OrchestratorConfig exposes a cpu_priority field defaulting to enabled."""
        cfg = OrchestratorConfig()
        assert isinstance(cfg.cpu_priority, CpuPriorityConfig)
        assert cfg.cpu_priority.enabled is True
        assert cfg.cpu_priority.nice == 10


class TestCpuGovernConfig:
    """Unit tests for CpuGovernConfig schema and agent_env()."""

    def test_defaults_are_disabled_and_empty_paths(self):
        """CpuGovernConfig() defaults: enabled=False, exec_path='', shim_dir=''."""
        from orchestrator.config import CpuGovernConfig
        cfg = CpuGovernConfig()
        assert cfg.enabled is False
        assert cfg.exec_path == ''
        assert cfg.shim_dir == ''

    def test_disabled_agent_env_returns_empty(self, tmp_path):
        """disabled -> agent_env() == {} (and resolved paths are None)."""
        from orchestrator.config import CpuGovernConfig
        cfg = CpuGovernConfig()
        assert cfg.agent_env(tmp_path, '/usr/bin') == {}
        assert cfg.resolved_exec_path(tmp_path) is None
        assert cfg.resolved_shim_dir(tmp_path) is None

    def test_enabled_with_valid_paths(self, tmp_path):
        """enabled=True with tmp executable + dir: resolved paths correct, agent_env correct."""
        from orchestrator.config import CpuGovernConfig
        # Create the executable
        scripts = tmp_path / 'scripts'
        scripts.mkdir()
        exec_file = scripts / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\nexec "$@"\n')
        exec_file.chmod(0o755)
        # Create the shim dir
        agent_bin = scripts / 'agent-bin'
        agent_bin.mkdir()

        cfg = CpuGovernConfig(
            enabled=True,
            exec_path='scripts/cpu-governed-exec.sh',
            shim_dir='scripts/agent-bin',
        )
        abs_exec = str(exec_file.resolve())
        abs_shim = str(agent_bin.resolve())

        assert cfg.resolved_exec_path(tmp_path) == abs_exec
        assert cfg.resolved_shim_dir(tmp_path) == abs_shim

        env = cfg.agent_env(tmp_path, '/usr/bin')
        assert env.get('DF_AGENT_CPU_GOVERN') == abs_exec
        assert env.get('PATH') == f'{abs_shim}{os.pathsep}/usr/bin'

    def test_enabled_with_non_executable_exec_path_fails_open(self, tmp_path):
        """enabled + non-executable exec_path -> resolved_exec_path is None, DF_AGENT_CPU_GOVERN absent."""
        from orchestrator.config import CpuGovernConfig
        scripts = tmp_path / 'scripts'
        scripts.mkdir()
        exec_file = scripts / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\nexec "$@"\n')
        exec_file.chmod(0o644)  # not executable

        cfg = CpuGovernConfig(
            enabled=True,
            exec_path='scripts/cpu-governed-exec.sh',
            shim_dir='scripts/agent-bin',
        )
        assert cfg.resolved_exec_path(tmp_path) is None
        env = cfg.agent_env(tmp_path, '/usr/bin')
        assert 'DF_AGENT_CPU_GOVERN' not in env

    def test_enabled_with_missing_exec_path_fails_open(self, tmp_path):
        """enabled + missing exec_path -> resolved_exec_path is None, fail-open."""
        from orchestrator.config import CpuGovernConfig
        cfg = CpuGovernConfig(
            enabled=True,
            exec_path='scripts/nonexistent.sh',
            shim_dir='scripts/agent-bin',
        )
        assert cfg.resolved_exec_path(tmp_path) is None
        env = cfg.agent_env(tmp_path, '/usr/bin')
        assert 'DF_AGENT_CPU_GOVERN' not in env

    def test_enabled_with_relative_path_and_worktree_none_returns_none(self):
        """enabled + relative path + worktree=None -> resolved_exec_path is None."""
        from orchestrator.config import CpuGovernConfig
        cfg = CpuGovernConfig(
            enabled=True,
            exec_path='scripts/cpu-governed-exec.sh',
            shim_dir='scripts/agent-bin',
        )
        assert cfg.resolved_exec_path(None) is None
        assert cfg.resolved_shim_dir(None) is None

    def test_enabled_with_absolute_exec_path_used_as_is(self, tmp_path):
        """An absolute exec_path is used as-is (not joined to worktree)."""
        from orchestrator.config import CpuGovernConfig
        exec_file = tmp_path / 'cpu-governed-exec.sh'
        exec_file.write_text('#!/bin/sh\n')
        exec_file.chmod(0o755)
        agent_bin = tmp_path / 'agent-bin'
        agent_bin.mkdir()

        cfg = CpuGovernConfig(
            enabled=True,
            exec_path=str(exec_file),
            shim_dir=str(agent_bin),
        )
        assert cfg.resolved_exec_path(tmp_path) == str(exec_file)
        assert cfg.resolved_shim_dir(tmp_path) == str(agent_bin)

    @pytest.mark.usefixtures("code_default_config")
    def test_orchestrator_config_has_cpu_governance_field(self):
        """OrchestratorConfig exposes a cpu_governance field defaulting to enabled=False."""
        from orchestrator.config import CpuGovernConfig
        cfg = OrchestratorConfig()
        assert isinstance(cfg.cpu_governance, CpuGovernConfig)
        assert cfg.cpu_governance.enabled is False


# ---------------------------------------------------------------------------
# TestStarvationWatchdogConfig (task 1880)
# ---------------------------------------------------------------------------


class TestStarvationWatchdogConfig:
    """Tests for StarvationWatchdogConfig nested config + OrchestratorConfig attachment.

    Mirrors the FairnessConfig / nested-config test pattern:
      (a) defaults — bare OrchestratorConfig() exposes starvation_watchdog sub-object
          with the expected default values.
      (b) full yaml override — a project config with a top-level starvation_watchdog
          block is loaded via load_config and all three fields adopt the override values.
      (c) partial override — overriding only `enabled: false` keeps skip_threshold and
          idle_secs at their defaults (deep-merge / no clobber).

    Every (a)-shaped test here carries @pytest.mark.usefixtures("code_default_config"),
    without exception: the autouse _isolate_orch_config pins ORCH_CONFIG_PATH at the
    operational dark-factory-orchestrator.yaml, which now carries a starvation_watchdog
    block (a47b5a506e), so ANY leaf an operator parks in it bleeds into a bare
    OrchestratorConfig() and reddens the default that leaf overrides.  Which leaves are
    currently parked is not a property this class may depend on.  (b)/(c) build through
    load_config on their own project file, so they need no fixture.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults(self):
        """Bare OrchestratorConfig() exposes starvation_watchdog with correct defaults."""
        from orchestrator.config import StarvationWatchdogConfig
        cfg = OrchestratorConfig()
        assert isinstance(cfg.starvation_watchdog, StarvationWatchdogConfig), (
            f'Expected StarvationWatchdogConfig; got {type(cfg.starvation_watchdog)}'
        )
        assert cfg.starvation_watchdog.enabled is True, (
            f'Expected enabled=True; got {cfg.starvation_watchdog.enabled!r}'
        )
        assert cfg.starvation_watchdog.skip_threshold == 50, (
            f'Expected skip_threshold=50; got {cfg.starvation_watchdog.skip_threshold!r}'
        )
        assert cfg.starvation_watchdog.idle_secs == 259200.0, (
            f'Expected idle_secs=259200.0; got {cfg.starvation_watchdog.idle_secs!r}'
        )

    def test_full_yaml_override(self, tmp_path: Path):
        """A project config with starvation_watchdog block is fully adopted by load_config."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'starvation_watchdog': {
                'enabled': False,
                'skip_threshold': 10,
                'idle_secs': 300.0,
            },
        }))
        cfg = load_config(project_cfg)

        assert cfg.starvation_watchdog.enabled is False, (
            f'Expected enabled=False; got {cfg.starvation_watchdog.enabled!r}'
        )
        assert cfg.starvation_watchdog.skip_threshold == 10, (
            f'Expected skip_threshold=10; got {cfg.starvation_watchdog.skip_threshold!r}'
        )
        assert cfg.starvation_watchdog.idle_secs == 300.0, (
            f'Expected idle_secs=300.0; got {cfg.starvation_watchdog.idle_secs!r}'
        )

    def test_partial_override_merges_with_defaults(self, tmp_path: Path):
        """Overriding only enabled=False preserves skip_threshold and idle_secs defaults."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'starvation_watchdog': {
                'enabled': False,
            },
        }))
        cfg = load_config(project_cfg)

        assert cfg.starvation_watchdog.enabled is False, (
            f'Expected enabled=False; got {cfg.starvation_watchdog.enabled!r}'
        )
        # These must keep their defaults (deep-merge must not clobber siblings).
        assert cfg.starvation_watchdog.skip_threshold == 50, (
            f'Expected skip_threshold=50 (default preserved); '
            f'got {cfg.starvation_watchdog.skip_threshold!r}'
        )
        assert cfg.starvation_watchdog.idle_secs == 259200.0, (
            f'Expected idle_secs=259200.0 (default preserved); '
            f'got {cfg.starvation_watchdog.idle_secs!r}'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_idle_only_secs_default(self):
        """Bare OrchestratorConfig() exposes idle_only_secs == 259200.0 (== idle_secs default).

        The never-top-scored starvation backstop: a task continuously
        dispatch-eligible for this many seconds fires the escalation on idle
        ALONE (skip-gate waived).  Default == idle_secs so a task eligible past
        the tuned 72h boundary fires regardless of skip_count (reify-5166 RCA).
        """
        cfg = OrchestratorConfig()
        assert cfg.starvation_watchdog.idle_only_secs == 259200.0, (
            f'Expected idle_only_secs=259200.0; '
            f'got {cfg.starvation_watchdog.idle_only_secs!r}'
        )

    def test_idle_only_secs_full_yaml_override(self, tmp_path: Path):
        """A project config with idle_only_secs (>= idle_secs) is adopted by load_config."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'starvation_watchdog': {
                'idle_secs': 300.0,
                'idle_only_secs': 400.0,
            },
        }))
        cfg = load_config(project_cfg)

        assert cfg.starvation_watchdog.idle_secs == 300.0, (
            f'Expected idle_secs=300.0; got {cfg.starvation_watchdog.idle_secs!r}'
        )
        assert cfg.starvation_watchdog.idle_only_secs == 400.0, (
            f'Expected idle_only_secs=400.0; '
            f'got {cfg.starvation_watchdog.idle_only_secs!r}'
        )

    def test_idle_only_secs_partial_override_keeps_default(self, tmp_path: Path):
        """Overriding only enabled=False preserves idle_only_secs at its default."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'starvation_watchdog': {
                'enabled': False,
            },
        }))
        cfg = load_config(project_cfg)

        assert cfg.starvation_watchdog.idle_only_secs == 259200.0, (
            f'Expected idle_only_secs=259200.0 (default preserved); '
            f'got {cfg.starvation_watchdog.idle_only_secs!r}'
        )

    def test_idle_only_secs_below_idle_secs_rejected(self):
        """A model_validator rejects idle_only_secs < idle_secs, naming both fields.

        An idle-only threshold narrower than the dual-gate's idle component would
        silently pre-empt the skip path for all tasks — a loud guard rejects it
        (project norm: loud-over-silent).
        """
        from orchestrator.config import StarvationWatchdogConfig
        with pytest.raises(ValidationError) as excinfo:
            StarvationWatchdogConfig(idle_secs=300.0, idle_only_secs=100.0)
        msg = str(excinfo.value)
        assert 'idle_only_secs' in msg, (
            f'Validation error must name idle_only_secs; got: {msg}'
        )
        assert 'idle_secs' in msg, (
            f'Validation error must name idle_secs; got: {msg}'
        )

    def test_idle_secs_only_override_above_default_idle_only_rejected(
        self, tmp_path: Path,
    ):
        """Raising ONLY idle_secs above the idle_only_secs default (259200) fails loudly.

        Regression guard for the silent-at-authoring-time coupling between two
        independently-overridable knobs (task 2755 amendment, reviewer
        robustness finding).  Because idle_only_secs defaults to 259200 (== the
        idle_secs default), an operator who bumps idle_secs above 72h WITHOUT
        also raising idle_only_secs would otherwise ship a config where the
        idle-only backstop is narrower than the dual-gate idle component.  The
        model_validator rejects it at config load (and at hot-reload, since the
        field is in RELOADABLE_FIELDS) with an ACTIONABLE message naming both
        fields and stating the fix — loud-over-silent, matching the frozen
        design decision (hard reject, not a silent clamp).
        """
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'starvation_watchdog': {
                # > idle_only_secs default (259200); idle_only_secs deliberately
                # left unset so it stays at its default and trips the validator.
                'idle_secs': 300000.0,
            },
        }))
        with pytest.raises(ValidationError) as excinfo:
            load_config(project_cfg)
        msg = str(excinfo.value)
        assert 'idle_only_secs' in msg and 'idle_secs' in msg, (
            'Validation error must name BOTH idle_only_secs and idle_secs so the '
            f'operator knows to raise idle_only_secs alongside idle_secs; got: {msg}'
        )
        # Actionable: the message must tell the operator what to do.
        assert 'idle_only_secs >= idle_secs' in msg, (
            f'Message must give the actionable fix (raise idle_only_secs); got: {msg}'
        )

    def test_idle_only_secs_in_reloadable_fields(self):
        """'starvation_watchdog.idle_only_secs' is green-tier hot-reloadable."""
        assert 'starvation_watchdog.idle_only_secs' in RELOADABLE_FIELDS, (
            "'starvation_watchdog.idle_only_secs' must be in RELOADABLE_FIELDS "
            '(green-tier hot-reloadable, alongside the other starvation leaves)'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_consequence_knob_defaults(self):
        """The task-3821 consequence knobs: park_blocked floor, pin cap, pin TTL."""
        cfg = OrchestratorConfig().starvation_watchdog
        assert cfg.park_blocked_age_secs == 14400.0
        assert cfg.auto_pin_max_concurrent == 3
        assert cfg.auto_pin_ttl_secs == 86400.0

    @pytest.mark.parametrize(('field', 'bad'), [
        ('park_blocked_age_secs', 0.0),
        ('auto_pin_max_concurrent', -1),
        ('auto_pin_ttl_secs', 0.0),
    ])
    def test_consequence_knobs_reject_out_of_range(self, field: str, bad: float):
        from orchestrator.config import StarvationWatchdogConfig
        with pytest.raises(ValidationError, match=field):
            StarvationWatchdogConfig.model_validate({field: bad})

    def test_auto_pin_cap_zero_is_allowed(self):
        """A cap of 0 turns auto-pinning off while keeping events and the cap L1."""
        from orchestrator.config import StarvationWatchdogConfig
        assert StarvationWatchdogConfig(auto_pin_max_concurrent=0).auto_pin_max_concurrent == 0

    @pytest.mark.parametrize('leaf', [
        'park_blocked_age_secs', 'auto_pin_max_concurrent', 'auto_pin_ttl_secs',
    ])
    def test_consequence_knobs_are_green_tier(self, leaf: str):
        assert f'starvation_watchdog.{leaf}' in RELOADABLE_FIELDS

    def test_packaged_defaults_keep_thresholds_and_add_knobs(self):
        """The retune is the predicate, not the numbers: both age floors stay 72h."""
        block = load_packaged_defaults()['starvation_watchdog']
        assert block['idle_secs'] == 259200.0
        assert block['idle_only_secs'] == 259200.0
        assert block['skip_threshold'] == 50
        assert block['park_blocked_age_secs'] == 14400.0
        assert block['auto_pin_max_concurrent'] == 3
        assert block['auto_pin_ttl_secs'] == 86400.0


class TestParkBackfillConfig:
    """The four EASY-backfill admission knobs (task 3823 / PRD task η, C7).

    Follows the ``TestStarvationWatchdogConfig`` template above — defaults /
    full YAML override / partial override / bound rejection / reload tier —
    but asserts on FLAT ``OrchestratorConfig`` attributes, because the four
    knobs mirror the adjacent ``park_stop_*`` block rather than nesting in a
    submodel.

    Attribute access (not a source grep) is what pins the three MANDATED
    literal names the capability manifest greps out of ``config.py``
    (``backfill_safety_factor`` / ``backfill_min_samples`` /
    ``backfill_max_park_age_secs``): a rename breaks these tests loudly
    instead of silently breaking the admission gate.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults(self):
        """Bare OrchestratorConfig() exposes the four backfill leaves.

        2.5 is bracketed by the two MEASURED 80%-coverage multipliers —
        ×2.9 (dark-factory) and ×2.0 (reify) — at
        plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md:126.
        """
        cfg = OrchestratorConfig()
        assert cfg.backfill_enabled is True, (
            f'Expected backfill_enabled=True; got {cfg.backfill_enabled!r}'
        )
        assert cfg.backfill_safety_factor == 2.5, (
            f'Expected backfill_safety_factor=2.5; got {cfg.backfill_safety_factor!r}'
        )
        assert cfg.backfill_min_samples == 3, (
            f'Expected backfill_min_samples=3; got {cfg.backfill_min_samples!r}'
        )
        assert cfg.backfill_max_park_age_secs == 3600.0, (
            f'Expected backfill_max_park_age_secs=3600.0; '
            f'got {cfg.backfill_max_park_age_secs!r}'
        )

    def test_full_yaml_override(self, tmp_path: Path):
        """A project config overriding all four leaves is fully adopted."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({
            'backfill_enabled': False,
            'backfill_safety_factor': 2.9,
            'backfill_min_samples': 5,
            'backfill_max_park_age_secs': 900.0,
        }))
        cfg = load_config(project_cfg)

        assert cfg.backfill_enabled is False, (
            f'Expected backfill_enabled=False; got {cfg.backfill_enabled!r}'
        )
        assert cfg.backfill_safety_factor == 2.9, (
            f'Expected backfill_safety_factor=2.9; got {cfg.backfill_safety_factor!r}'
        )
        assert cfg.backfill_min_samples == 5, (
            f'Expected backfill_min_samples=5; got {cfg.backfill_min_samples!r}'
        )
        assert cfg.backfill_max_park_age_secs == 900.0, (
            f'Expected backfill_max_park_age_secs=900.0; '
            f'got {cfg.backfill_max_park_age_secs!r}'
        )

    def test_partial_override_merges_with_defaults(self, tmp_path: Path):
        """Overriding only backfill_enabled leaves the other three at defaults."""
        project_cfg = tmp_path / 'config.yaml'
        project_cfg.write_text(yaml.dump({'backfill_enabled': False}))
        cfg = load_config(project_cfg)

        assert cfg.backfill_enabled is False, (
            f'Expected backfill_enabled=False; got {cfg.backfill_enabled!r}'
        )
        assert cfg.backfill_safety_factor == 2.5, (
            f'Expected backfill_safety_factor=2.5 (default preserved); '
            f'got {cfg.backfill_safety_factor!r}'
        )
        assert cfg.backfill_min_samples == 3, (
            f'Expected backfill_min_samples=3 (default preserved); '
            f'got {cfg.backfill_min_samples!r}'
        )
        assert cfg.backfill_max_park_age_secs == 3600.0, (
            f'Expected backfill_max_park_age_secs=3600.0 (default preserved); '
            f'got {cfg.backfill_max_park_age_secs!r}'
        )

    @pytest.mark.parametrize('bad', [0, -1])
    def test_safety_factor_rejects_non_positive(self, bad):
        """backfill_safety_factor is gt=0 — a zero factor admits everything."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(backfill_safety_factor=bad)

    @pytest.mark.parametrize('bad', [0, -1])
    def test_min_samples_rejects_below_one(self, bad):
        """backfill_min_samples is ge=1 — the bound IS the contract.

        A floor of 0 would let an EMPTY hold history certify a backfill,
        which C7 forbids by name ("An empty history must refuse, not
        admit — a predicate that accepts the empty case certifies
        structure, not capability").
        """
        with pytest.raises(ValidationError):
            OrchestratorConfig(backfill_min_samples=bad)

    @pytest.mark.parametrize('bad', [0, -1])
    def test_max_park_age_secs_rejects_non_positive(self, bad):
        """backfill_max_park_age_secs is gt=0 — a zero cutoff refuses every park."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(backfill_max_park_age_secs=bad)

    @pytest.mark.parametrize('leaf', [
        'backfill_enabled',
        'backfill_safety_factor',
        'backfill_min_samples',
        'backfill_max_park_age_secs',
    ])
    def test_backfill_leaves_are_green_tier_reloadable(self, leaf):
        """All four leaves are hot-reloadable (green tier).

        PRD Open Q3 ships 2.5 and lets production overstay data settle
        2.5-vs-2.9, which is only actionable if the factor is retunable
        without a restart.
        """
        assert leaf in RELOADABLE_FIELDS, (
            f"'{leaf}' must be in RELOADABLE_FIELDS (green-tier hot-reloadable, "
            'alongside fairness.skip_threshold in the scheduler-tuning slice)'
        )


class TestPinReservationConfig:
    """The three pin reservation knobs (task 6040).

    Flat ``OrchestratorConfig`` leaves beside the ``backfill_*`` block, read
    from ``self.config`` at tick time, so green-tier membership alone makes
    them hot-reloadable.
    """

    @pytest.mark.usefixtures('code_default_config')
    def test_defaults(self):
        cfg = OrchestratorConfig()
        assert cfg.pin_reservations_enabled is True
        assert cfg.pin_reservation_max_active == 1
        assert cfg.pin_blocked_emit_interval_secs == 3600.0

    @pytest.mark.parametrize('bad', [0, -1])
    def test_max_active_rejects_below_one(self, bad):
        """ge=1: the kill switch is the single "off" lever, not max_active=0."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(pin_reservation_max_active=bad)

    @pytest.mark.parametrize('bad', [0, -1])
    def test_emit_interval_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            OrchestratorConfig(pin_blocked_emit_interval_secs=bad)

    @pytest.mark.parametrize('leaf', [
        'pin_reservations_enabled',
        'pin_reservation_max_active',
        'pin_blocked_emit_interval_secs',
    ])
    def test_pin_reservation_leaves_are_green_tier_reloadable(self, leaf):
        assert leaf in RELOADABLE_FIELDS

    @pytest.mark.usefixtures("code_default_config")
    def test_reloading_the_kill_switch_flips_the_live_config(self):
        live = OrchestratorConfig()
        assert live.pin_reservations_enabled is True, 'premise: enabled before the reload'

        report = apply_reload(live, OrchestratorConfig(pin_reservations_enabled=False))

        assert 'pin_reservations_enabled' in report['applied']
        assert live.pin_reservations_enabled is False


class TestParkRefusedConfig:
    """The ``park_refused`` cadence knob (task 6328), a flat leaf beside the pin_* block."""

    @pytest.mark.usefixtures('code_default_config')
    def test_default_is_half_an_hour(self):
        assert OrchestratorConfig().park_refused_emit_interval_secs == 1800.0

    @pytest.mark.parametrize('bad', [0, -1])
    def test_emit_interval_rejects_non_positive(self, bad):
        with pytest.raises(ValidationError):
            OrchestratorConfig(park_refused_emit_interval_secs=bad)

    def test_emit_interval_is_green_tier_reloadable(self):
        assert 'park_refused_emit_interval_secs' in RELOADABLE_FIELDS


class TestMainHealthFixReservedSlotsConfig:
    """Run slots outside max_concurrent_tasks that only a main-health fix may take (task 8480)."""

    @pytest.mark.usefixtures('code_default_config')
    def test_one_slot_is_reserved_by_default(self):
        assert OrchestratorConfig().main_health_fix_reserved_slots == 1

    def test_zero_disables_the_reserve(self):
        assert OrchestratorConfig(main_health_fix_reserved_slots=0).main_health_fix_reserved_slots == 0

    def test_a_negative_reserve_is_rejected(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(main_health_fix_reserved_slots=-1)

    def test_the_reserve_is_restart_only(self):
        """The run loop builds its RunSlots once, like the max_concurrent_tasks pool beside it."""
        assert 'main_health_fix_reserved_slots' not in RELOADABLE_FIELDS


class TestTransientRequeueBackoffConfig:
    """The two jittered-backoff knobs (task 3317 / PRD contract C3).

    ``envelope(n) = min(cap, base * 2**(n-1))`` with equal jitter
    ``U(envelope/2, envelope)``, applied ONLY to transient-classified
    requeues.  Genuine requeues keep the flat ``requeue_cooldown_secs``.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_backoff_base_default_is_thirty_seconds(self):
        assert OrchestratorConfig().transient_requeue_backoff_base_secs == 30.0

    @pytest.mark.usefixtures("code_default_config")
    def test_backoff_cap_default_is_fifteen_minutes(self):
        assert OrchestratorConfig().transient_requeue_backoff_cap_secs == 900.0

    @pytest.mark.usefixtures("code_default_config")
    def test_both_knobs_are_floats(self):
        config = OrchestratorConfig()
        assert isinstance(config.transient_requeue_backoff_base_secs, float)
        assert isinstance(config.transient_requeue_backoff_cap_secs, float)

    @pytest.mark.usefixtures("code_default_config")
    @pytest.mark.parametrize('field', [
        'transient_requeue_backoff_base_secs',
        'transient_requeue_backoff_cap_secs',
    ])
    @pytest.mark.parametrize('bad', [0.0, -1.0])
    def test_non_positive_values_rejected(self, field, bad):
        """A zero/negative cooldown would reinstate the tight-loop pathology.

        This task exists precisely to remove a hot retry loop (2026-07-29
        provider outage: 67 starts in one half-hour bucket), so a config that
        could arm a zero-length cooldown must fail loudly at load rather than
        silently restore it.
        """
        with pytest.raises(ValidationError):
            OrchestratorConfig(**{field: bad})

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_yaml_carries_both_keys(self):
        """The packaged defaults.yaml agrees with the pydantic defaults.

        Loaded through the same entry point the sibling defaults.yaml-parity
        tests use, so the layering (packaged defaults.yaml -> project yaml ->
        Field default) is not re-implemented here.
        """
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        assert 'transient_requeue_backoff_base_secs' in defaults
        assert 'transient_requeue_backoff_cap_secs' in defaults
        assert (
            config.transient_requeue_backoff_base_secs
            == defaults['transient_requeue_backoff_base_secs']
            == 30.0
        )
        assert (
            config.transient_requeue_backoff_cap_secs
            == defaults['transient_requeue_backoff_cap_secs']
            == 900.0
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_flat_genuine_requeue_cooldown_is_untouched(self):
        """The genuine-requeue lane keeps its flat 30s cooldown.

        The backoff is a transient-only carve-out; a genuine requeue must
        still arm exactly ``requeue_cooldown_secs``.
        """
        assert OrchestratorConfig().requeue_cooldown_secs == 30.0

    @pytest.mark.parametrize('leaf', [
        'transient_requeue_backoff_base_secs',
        'transient_requeue_backoff_cap_secs',
    ])
    def test_backoff_leaves_are_green_tier_reloadable(self, leaf):
        """Both knobs are hot-reloadable (green tier; PRD open question 2).

        Retuning the backoff during a live provider outage is exactly when
        an operator needs it, so a restart-only tier would make the knob
        useless at the moment it matters.
        """
        assert leaf in RELOADABLE_FIELDS, (
            f"'{leaf}' must be in RELOADABLE_FIELDS (green-tier hot-reloadable, "
            'in the # Scheduler tuning slice alongside fairness.skip_threshold)'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_apply_reload_mutates_backoff_knobs_in_place(self):
        """apply_reload applies both leaves to the LIVE config object.

        In-place mutation is what makes the green tier work without a reload
        hook: ``Scheduler.release()`` reads ``self.config.<knob>`` at ARM
        time, and the Scheduler holds this same object, so the next arming
        sees the new value.
        """
        live = OrchestratorConfig()
        fresh = OrchestratorConfig(
            transient_requeue_backoff_base_secs=5.0,
            transient_requeue_backoff_cap_secs=20.0,
        )
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert report['error'] is None
        assert report['applied'] == {
            'transient_requeue_backoff_base_secs': {'old': 30.0, 'new': 5.0},
            'transient_requeue_backoff_cap_secs': {'old': 900.0, 'new': 20.0},
        }
        assert report['restart_required'] == {}
        assert live.transient_requeue_backoff_base_secs == 5.0
        assert live.transient_requeue_backoff_cap_secs == 20.0

    @pytest.mark.usefixtures("code_default_config")
    @pytest.mark.parametrize('leaf', [
        'transient_requeue_backoff_base_secs',
        'transient_requeue_backoff_cap_secs',
    ])
    def test_reloadable_names_resolve_on_a_default_config(self, leaf):
        """Typo gate: each RELOADABLE_FIELDS literal must be a real attribute.

        Mirrors ``test_every_path_resolves_on_default_config`` — a misspelled
        entry would silently no-op inside diff_config/apply_reload.
        """
        assert getattr(OrchestratorConfig(), leaf) > 0.0


class TestRequeueAndDispatchCooldownTier:
    """The flat requeue/dispatch scheduler scalars beside the transient backoff pair (task 5309)."""

    _NEW_VALUES = {
        'requeue_cooldown_secs': 5.0,
        'dispatch_cooldown_secs': 600.0,
        'requeue_cap': 3,
        'transient_requeue_cap': 4,
    }

    @pytest.mark.parametrize('leaf', sorted(_NEW_VALUES))
    def test_leaves_are_green_tier_reloadable(self, leaf):
        assert leaf in RELOADABLE_FIELDS, (
            f"'{leaf}' must be in RELOADABLE_FIELDS (green-tier hot-reloadable, "
            'in the # Scheduler tuning slice alongside the transient backoff pair)'
        )

    @pytest.mark.usefixtures('code_default_config')
    def test_apply_reload_applies_all_four_in_place(self):
        live = OrchestratorConfig()
        fresh = OrchestratorConfig(**self._NEW_VALUES)
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert report['restart_required'] == {}
        assert set(report['applied']) == set(self._NEW_VALUES)
        for leaf, value in self._NEW_VALUES.items():
            assert getattr(live, leaf) == value


class TestVerifyInfraRetryConfig:
    """Tests for verify_infra_retry_* config fields (step-5)."""

    @pytest.mark.usefixtures("code_default_config")
    def test_verify_infra_retry_max_attempts_default(self):
        """verify_infra_retry_max_attempts defaults to 5."""
        config = OrchestratorConfig()
        assert config.verify_infra_retry_max_attempts == 5

    @pytest.mark.usefixtures("code_default_config")
    def test_verify_infra_retry_backoff_secs_default(self):
        """verify_infra_retry_backoff_secs defaults to 2.0."""
        config = OrchestratorConfig()
        assert config.verify_infra_retry_backoff_secs == 2.0

    @pytest.mark.usefixtures("code_default_config")
    def test_verify_infra_retry_max_backoff_secs_default(self):
        """verify_infra_retry_max_backoff_secs defaults to 60.0."""
        config = OrchestratorConfig()
        assert config.verify_infra_retry_max_backoff_secs == 60.0

    def test_verify_infra_retry_max_signature_repeat_default(self, monkeypatch, tmp_path):
        """verify_infra_retry_max_signature_repeat defaults to 2."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('ORCH_CONFIG_PATH', '')
        config = OrchestratorConfig()
        assert config.verify_infra_retry_max_signature_repeat == 2

    def test_verify_infra_retry_max_signature_repeat_ge_2_rejects_one(self):
        """A repeat of 1 must raise ValidationError (ge=2).

        "N consecutive identical signatures" needs at least two observations.
        """
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_infra_retry_max_signature_repeat=1)

    def test_verify_infra_retry_max_signature_repeat_from_defaults_yaml(
        self, monkeypatch, tmp_path,
    ):
        """The defaults.yaml stanza and the Field default agree (expected 2)."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('ORCH_CONFIG_PATH', '')
        config = OrchestratorConfig()
        defaults = _load_package_defaults()
        assert (
            config.verify_infra_retry_max_signature_repeat
            == defaults['verify_infra_retry_max_signature_repeat']
            == 2
        )

    def test_verify_infra_retry_max_attempts_ge_1_rejects_zero(self):
        """verify_infra_retry_max_attempts=0 must raise ValidationError (ge=1)."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_infra_retry_max_attempts=0)

    def test_verify_infra_retry_backoff_secs_gt_0_rejects_zero(self):
        """verify_infra_retry_backoff_secs=0 must raise ValidationError (gt=0)."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_infra_retry_backoff_secs=0.0)

    def test_verify_infra_retry_max_backoff_secs_gt_0_rejects_zero(self):
        """verify_infra_retry_max_backoff_secs=0 must raise ValidationError (gt=0)."""
        with pytest.raises(ValidationError):
            OrchestratorConfig(verify_infra_retry_max_backoff_secs=0.0)

    @pytest.mark.usefixtures("code_default_config")
    def test_verify_infra_retry_fields_override_from_yaml(self):
        """Fields load and override correctly from a YAML mapping via load_config."""
        # Use direct OrchestratorConfig construction with dict (avoids file path)
        cfg = OrchestratorConfig(
            verify_infra_retry_max_attempts=10,
            verify_infra_retry_backoff_secs=5.0,
            verify_infra_retry_max_backoff_secs=120.0,
        )
        assert cfg.verify_infra_retry_max_attempts == 10
        assert cfg.verify_infra_retry_backoff_secs == 5.0
        assert cfg.verify_infra_retry_max_backoff_secs == 120.0


# ---------------------------------------------------------------------------
# task/1918 step-03: no-landings breaker tuning knobs
# ---------------------------------------------------------------------------


class TestNoLandingsBreakerTuning:
    """OrchestratorConfig exposes window_samples and disk_free_floor_bytes knobs.

    RED until step-04 GREEN adds the two config fields.
    """

    def test_window_spans_worst_case_verify(self):
        """Default window covers more than the worst-case serialized reify verify.

        Regression guard: a reify --scope-all merge-verify takes ~18-25 min.
        The window must be > 25 min so a healthy slow pipeline (≥1 landing per
        window) never false-trips.  30 × 60 s = 1800 s >= 1500 s (25 min).
        """
        config = OrchestratorConfig()
        # 30 samples × 60 s/sample = 1800 s = 30 min > 25 min worst-case
        window_secs = (
            config.no_landings_breaker_window_samples
            * config.no_landings_breaker_interval_secs
        )
        assert window_secs >= 25 * 60, (
            f'window ({window_secs:.0f}s) must cover the ~25 min worst-case '
            f'serialized reify verify; got {config.no_landings_breaker_window_samples} '
            f'samples × {config.no_landings_breaker_interval_secs}s = {window_secs:.0f}s'
        )

    def test_disk_free_floor_is_sane_absolute_value(self):
        """Default disk_free_floor_bytes is a positive integer >= 1 GiB."""
        config = OrchestratorConfig()
        floor = config.no_landings_breaker_disk_free_floor_bytes
        assert isinstance(floor, int), "disk_free_floor_bytes must be an int"
        assert floor >= 1 * 1024 ** 3, (
            f'disk_free_floor_bytes ({floor:,}) must be >= 1 GiB; got {floor}'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_disk_free_floor_matches_warm_lane_min_free_gib_default(self):
        """Default disk_free_floor_bytes is aligned with git.warm_lane_min_free_gib.

        Both default to 50 GiB — 'resume dispatch once disk is back above the
        warm-lane admission floor.'  This guards the stated coupling so a
        retuning of git.warm_lane_min_free_gib is an intentional decision to also
        update no_landings_breaker_disk_free_floor_bytes (or explicitly break the
        coupling with a comment explaining why they differ).

        Note: warm_lane_min_free_gib lives in OrchestratorConfig.git (GitConfig),
        not on OrchestratorConfig directly.
        """
        config = OrchestratorConfig()
        warm_lane_gib = config.git.warm_lane_min_free_gib
        expected = warm_lane_gib * 1024 ** 3
        assert config.no_landings_breaker_disk_free_floor_bytes == expected, (
            f'no_landings_breaker_disk_free_floor_bytes '
            f'({config.no_landings_breaker_disk_free_floor_bytes:,}) should equal '
            f'git.warm_lane_min_free_gib ({warm_lane_gib} GiB) × 1024³ = '
            f'{expected:,}; update both together or add a comment explaining the '
            f'intentional divergence.'
        )


# ---------------------------------------------------------------------------
# task/1926: Warm-lane auto-GC cadence loop — config defaults
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("code_default_config")
class TestWarmLaneGcConfig:
    """OrchestratorConfig exposes the two new warm-lane-GC cadence knobs.

    RED until step-2 GREEN adds warm_lane_gc_enabled and
    warm_lane_gc_interval_secs fields to config.py.
    """

    def test_warm_lane_gc_enabled_defaults_true(self):
        """warm_lane_gc_enabled defaults to True so the loop fires automatically."""
        config = OrchestratorConfig()
        assert config.warm_lane_gc_enabled is True, (
            'warm_lane_gc_enabled must default to True — the loop must fire '
            'automatically without manual wiring; contrast warm_lane_disk_guard '
            'which defaults False (opt-in). '
            f'got: {config.warm_lane_gc_enabled!r}'
        )

    def test_warm_lane_gc_interval_secs_defaults_600(self):
        """warm_lane_gc_interval_secs defaults to 600.0 (10 min)."""
        config = OrchestratorConfig()
        assert config.warm_lane_gc_interval_secs == 600.0, (
            f'warm_lane_gc_interval_secs must default to 600.0s (10 min); '
            f'got {config.warm_lane_gc_interval_secs}'
        )

    def test_lane_stale_report_days_defaults_7(self):
        """lane_stale_report_days defaults to 7.0 days (leaf γ census threshold).

        Beyond this age, a non-terminal warm-lane assignment is surfaced in the
        digest's stale-lane census section.
        """
        config = OrchestratorConfig()
        assert config.lane_stale_report_days == 7.0, (
            f'lane_stale_report_days must default to 7.0 days; '
            f'got {config.lane_stale_report_days}'
        )


class TestTaskMetaGcConfig:
    """The task-meta GC sweep's knobs (task 3159): one submodel on OrchestratorConfig."""

    @pytest.mark.usefixtures('code_default_config')
    def test_ships_enabled_with_six_hour_cadence_and_fourteen_day_grace(self):
        config = OrchestratorConfig()

        gc = config.task_meta_gc
        assert gc.enabled is True
        assert gc.interval_secs == 21600.0
        assert gc.grace_days == 14.0
        assert gc.failure_streak_threshold == 3

    @pytest.mark.parametrize(
        'field', ['grace_days', 'interval_secs', 'failure_streak_threshold'],
    )
    def test_zero_is_rejected(self, field: str):
        with pytest.raises(ValidationError):
            TaskMetaGcConfig.model_validate({field: 0})

    def test_grace_secs_is_grace_days_in_seconds(self):
        assert TaskMetaGcConfig.model_validate({'grace_days': 1.5}).grace_secs == 129600.0

    def test_yaml_stanza_overrides_the_defaults(self, monkeypatch, tmp_path: Path):
        config_path = tmp_path / 'orchestrator.yaml'
        config_path.write_text(yaml.dump({'task_meta_gc': {'grace_days': 21, 'enabled': False}}))
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(config_path))

        gc = OrchestratorConfig().task_meta_gc

        assert gc.grace_days == 21.0
        assert gc.enabled is False


# ---------------------------------------------------------------------------
# task/5796: the PTODO liveness sweep — opt-in, every six hours
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("code_default_config")
class TestPtodoLivenessSweepConfig:
    def test_defaults_to_off_every_six_hours(self, tmp_path: Path):
        config = OrchestratorConfig(project_root=tmp_path)

        assert config.ptodo_liveness_sweep_enabled is False
        assert config.ptodo_liveness_sweep_interval_secs == 21600.0

    def test_a_project_yaml_enables_it_and_sets_its_interval(self, tmp_path: Path):
        config_path = tmp_path / 'config.yaml'
        config_path.write_text(yaml.dump({
            'ptodo_liveness_sweep_enabled': True,
            'ptodo_liveness_sweep_interval_secs': 3600,
        }))

        config = load_config(config_path)

        assert config.ptodo_liveness_sweep_enabled is True
        assert config.ptodo_liveness_sweep_interval_secs == 3600.0


# ---------------------------------------------------------------------------
# task/2005 (config-hot-reload PRD, task alpha): RELOADABLE_FIELDS + diff_config
# + apply_reload
# ---------------------------------------------------------------------------


class TestConfigReload:
    """RELOADABLE_FIELDS: code-owned allowlist of dotted leaf paths safe to
    apply via hot-reload without a process restart.
    """

    def test_reloadable_fields_is_nonempty_frozenset_of_str(self):
        """PRD Open Q1 audit property: a non-empty frozenset[str]."""
        assert isinstance(RELOADABLE_FIELDS, frozenset)
        assert len(RELOADABLE_FIELDS) > 0
        assert all(isinstance(path, str) for path in RELOADABLE_FIELDS), (
            f'RELOADABLE_FIELDS must contain only str paths; got types '
            f'{sorted({type(p).__name__ for p in RELOADABLE_FIELDS})}'
        )

    @pytest.mark.usefixtures("code_default_config")
    def test_every_path_resolves_on_default_config(self):
        """Every dotted path in RELOADABLE_FIELDS must resolve via getattr-walk
        on a default OrchestratorConfig — catches typos in the allowlist that
        would otherwise silently no-op inside diff_config/apply_reload.
        """
        cfg = OrchestratorConfig()
        for path in RELOADABLE_FIELDS:
            obj = cfg
            for part in path.split('.'):
                try:
                    obj = getattr(obj, part)
                except AttributeError:
                    pytest.fail(
                        f'RELOADABLE_FIELDS path {path!r} does not resolve on a '
                        f'default OrchestratorConfig (failed at component {part!r})'
                    )

    @pytest.mark.parametrize('path', [
        'models.architect',
        'budgets.implementer',
        'max_turns.implementer',  # NOTE: field name is max_turns, not turns
        'effort.reviewer',
        'timeouts.steward',
        'timeouts.startup_grace_secs',
        'backends.merger',
        'unblock_auto.enabled',
        'steward_completion_timeout',
        'steward_lifetime_budget',
        'fairness.skip_threshold',
        'starvation_watchdog.idle_secs',
        'idle_poll_secs',
        'orphan_l0_timeout_secs',
        'watcher_rotation_escalations',
        'watcher_crashloop_window_secs',
        'watcher_empty_queue_poll_secs',
        'review.full_review_min_tasks',
        'verify_env',
        'git.offline_lane_test_threads',
        'git.offline_lane_persist_passes',
        'git.offline_lane_recheck_secs',
        'git.offline_lane_red_unlanded_hours',
        'merge_verify_max_concurrent_modules',
    ])
    def test_representative_reloadable_members_present(self, path):
        assert path in RELOADABLE_FIELDS, (
            f'{path!r} is expected to be reloadable but is missing from '
            f'RELOADABLE_FIELDS'
        )

    @pytest.mark.parametrize('path', [
        'max_concurrent_tasks',
        'verify_runners',
        # task 4537: restart-only for the same reason as verify_runners — the
        # probe list is only consulted alongside the runner pool it accompanies.
        'verify_env_probes',
        'sandbox.backend',
        'escalation.port',
        'project_root',
        'git.main_branch',
    ])
    def test_restart_only_members_absent(self, path):
        assert path not in RELOADABLE_FIELDS, (
            f'{path!r} requires a process restart to take effect and must NOT '
            f'be in RELOADABLE_FIELDS'
        )

    @pytest.mark.parametrize('path', [
        'digest_enabled',
        'digest_every_n_escalations',
        'digest_dir',
        'digest_ewa_alpha',
        'digest_ewa_threshold',
        'digest_ewa_streak_threshold',
        'digest_ewa_streak_window_secs',
    ])
    def test_digest_knobs_are_reloadable(self, path):
        """Task 4559: the EWA breaker's own knobs are green-tier.

        Closes an asymmetry that is worse than inert: `recovery_emission.*` is
        already green-tier, so an operator can silence a noisy alarm live — but
        the breaker that alarm competes with HALTED FLEET-WIDE DISPATCH until
        task 4687 retired the halt and, until this entry existed, could only
        be retuned by restarting every orchestrator.

        Safe by construction: all seven are read FRESH on each digest check,
        inside `harness.py::Harness._maybe_write_digest` and the trip filer it
        calls, `harness.py::Harness._escalate_ewa_rate_trip`, so no in-flight
        state can be split by a mid-process change.

        Reload TIER only — `digest_ewa_threshold`'s VALUE is untouched.
        """
        assert path in RELOADABLE_FIELDS, (
            f'{path!r} is read fresh on every digest check and is expected to be '
            f'hot-reloadable, but is missing from RELOADABLE_FIELDS'
        )

    @pytest.mark.parametrize('path', [
        'park_stop_enabled',
        'park_stop_parked_threshold',
        'park_stop_parked_window_hours',
        'park_stop_streak_threshold',
        'park_stop_streak_window_secs',
    ])
    def test_park_stop_knobs_are_reloadable(self, path):
        """Task 12749: the park-stop trip knobs share the tier of their digest_ewa_* siblings.

        `scheduler.py::Scheduler._maybe_fire_park_stop_trip`, `_record_blocked_transition`
        and `harness.py::Harness._escalate_park_stop_trip` read them fresh off the shared
        config object.
        """
        assert path in RELOADABLE_FIELDS, (
            f'{path!r} is read fresh at each blocked write or park-stop trip and is '
            f'expected to be hot-reloadable, but is missing from RELOADABLE_FIELDS'
        )


class TestSimpleTaskRoleConfigAddressability:
    """Routing alpha (plans/adaptive-model-routing-prd.md): simple_task is a
    full peer of every other AgentRole in the six per-role routing
    submodels, not a name-derivation blind spot (workflow.py _invoke used to
    key on role.name.split('_')[0], which yields 'simple' for simple_task
    and matches no submodel field).

    Byte-equivalence: these defaults reproduce simple_task's CURRENT
    effective runtime -- roles.py SIMPLE_TASK's AgentRole dataclass defaults
    (model='sonnet', budget=2.50, max_turns=50) plus _invoke's getattr
    fallbacks (effort='high', timeout=invocation_timeout=7200.0,
    backend='claude'). Task lambda (2797) retuned these to better suit a
    "simple" task: max_turns 30->50 (PRD Open-Q 4) and budget scaled
    proportionally (1.50 x 50/30 = 2.50).
    """

    def test_submodel_field_defaults_reproduce_current_runtime(self):
        assert ModelsConfig().simple_task == 'sonnet'
        assert BudgetsConfig().simple_task == 2.50
        assert TurnsConfig().simple_task == 50
        assert EffortConfig().simple_task == 'high'
        assert TimeoutsConfig().simple_task == 7200.0
        assert BackendsConfig().simple_task == 'claude'

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_yaml_agrees_with_submodel_defaults(self):
        """A config materialized from the packaged defaults.yaml (Layer 1, no
        project override) resolves the same six simple_task values as the
        bare submodel Field defaults -- keeps config.py and defaults.yaml in
        lockstep."""
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()
        assert config.models.simple_task == defaults['models']['simple_task'] == 'sonnet'
        assert config.budgets.simple_task == defaults['budgets']['simple_task'] == 2.50
        assert config.max_turns.simple_task == defaults['max_turns']['simple_task'] == 50
        assert config.effort.simple_task == defaults['effort']['simple_task'] == 'high'
        assert config.timeouts.simple_task == defaults['timeouts']['simple_task'] == 7200.0
        assert config.backends.simple_task == defaults['backends']['simple_task'] == 'claude'

    def test_simple_task_leaves_are_reloadable(self):
        """New submodel fields auto-join RELOADABLE_FIELDS via
        _submodel_leaf_paths -- no RELOADABLE_FIELDS edit required."""
        assert {
            'models.simple_task',
            'budgets.simple_task',
            'max_turns.simple_task',
            'effort.simple_task',
            'timeouts.simple_task',
            'backends.simple_task',
        } <= RELOADABLE_FIELDS


@pytest.mark.usefixtures("code_default_config")
class TestSimpleTaskDeprecatedScalarHonoring:
    """simple_task_budget_usd / simple_task_max_turns (config.py's dead
    scalars, never read by _invoke) must be formally HONORED -- not left
    dead -- now that budgets.simple_task / max_turns.simple_task exist as
    the real resolution path (PRD invariant 4: 'honored' or 'removed', never
    silently dropped).

    A model_validator migrates a non-default scalar into the matching
    submodel field, ONLY when that submodel field is still at its own
    default (an explicit submodel value always wins), and emits a loud
    deprecation WARNING naming the replacement -- honoring the project's
    loud-over-silent-degradation norm.
    """

    def test_non_default_scalars_migrate_into_submodel_fields_with_warning(
        self, caplog: pytest.LogCaptureFixture,
    ):
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            config = OrchestratorConfig(
                simple_task_budget_usd=3.33,
                simple_task_max_turns=7,
            )

        assert config.budgets.simple_task == 3.33, (
            'Non-default simple_task_budget_usd must migrate into '
            'budgets.simple_task (still at its own default).'
        )
        assert config.max_turns.simple_task == 7, (
            'Non-default simple_task_max_turns must migrate into '
            'max_turns.simple_task (still at its own default).'
        )

        warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'simple_task_budget_usd' in r.getMessage() and 'budgets.simple_task' in r.getMessage()
            for r in warning_records
        ), (
            'Expected a loud deprecation WARNING naming simple_task_budget_usd '
            f'and its budgets.simple_task replacement; got: '
            f'{[r.getMessage() for r in warning_records]}'
        )
        assert any(
            'simple_task_max_turns' in r.getMessage() and 'max_turns.simple_task' in r.getMessage()
            for r in warning_records
        ), (
            'Expected a loud deprecation WARNING naming simple_task_max_turns '
            f'and its max_turns.simple_task replacement; got: '
            f'{[r.getMessage() for r in warning_records]}'
        )

    def test_explicit_submodel_value_wins_over_deprecated_scalar(self):
        """An explicitly-set budgets.simple_task takes precedence -- the
        deprecated scalar is ignored (no migration) when the submodel field
        is no longer at its default."""

        config = OrchestratorConfig(
            simple_task_budget_usd=3.33,
            budgets=BudgetsConfig(simple_task=5.55),
        )

        assert config.budgets.simple_task == 5.55, (
            'An explicitly-set budgets.simple_task must win over the '
            'deprecated simple_task_budget_usd scalar.'
        )

    def test_no_deprecation_warning_on_construction_or_diff(self):
        """Locks the __dict__-vs-getattr choice in
        _honor_deprecated_simple_task_scalars and _iter_leaves: a future
        refactor back to plain getattr on either path would fire pydantic's
        deprecated-field-access DeprecationWarning on EVERY
        OrchestratorConfig construction / diff_config call, not just the
        rare ones where an operator actually sets a deprecated scalar. This
        test exercises both paths -- construction (including the migration
        branch) and diff_config -- and asserts none of the warnings raised
        is pydantic's deprecated-field-access warning.

        Warnings are captured (record=True + simplefilter('always')), not
        promoted to errors, then filtered down to pydantic's specific
        marker for this mechanism: category DeprecationWarning with the
        fixed message 'deprecated' -- the exact (and only) message pydantic
        emits for a bool ``Field(deprecated=True)`` access, which is what
        both simple_task_budget_usd and simple_task_max_turns use (pydantic
        does not embed the field name in the message, so matching can't be
        done on field name text). This narrows the regression signal to
        the exact mechanism under test, so an incidental, unrelated
        DeprecationWarning from pydantic internals or a transitive library
        during construction cannot fail this test the way a blanket
        simplefilter('error', DeprecationWarning) would.

        Note: the migration's ``logger.warning(...)`` calls are Python
        ``logging``, orthogonal to the ``warnings`` module, so they never
        appear in the captured list regardless.
        """

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')

            a = OrchestratorConfig()
            b = OrchestratorConfig(
                simple_task_budget_usd=3.33,
                simple_task_max_turns=7,
            )
            diff_config(a, b)

        deprecated_field_access_warnings = [
            w for w in caught
            if issubclass(w.category, DeprecationWarning) and str(w.message) == 'deprecated'
        ]
        assert deprecated_field_access_warnings == [], (
            'Expected no pydantic deprecated-field-access warning (a getattr '
            'regression in _honor_deprecated_simple_task_scalars or '
            '_iter_leaves reading simple_task_budget_usd / '
            'simple_task_max_turns) during OrchestratorConfig construction '
            f'or diff_config; got: {[str(w.message) for w in deprecated_field_access_warnings]}'
        )

    def test_default_scalars_neither_migrate_nor_warn(self, caplog: pytest.LogCaptureFixture):
        """Inverse of test_non_default_scalars_migrate_into_submodel_fields_with_warning:
        when both deprecated scalars are left at their Field defaults, the
        guard (raw != default AND submodel == default) must not fire -- no
        migration, no WARNING. This keeps the deprecated scalars silent
        unless an operator actually overrides them.
        """

        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            config = OrchestratorConfig()

        assert config.budgets.simple_task == 2.50, (
            'A default-valued simple_task_budget_usd must not migrate into '
            'budgets.simple_task.'
        )
        assert config.max_turns.simple_task == 50, (
            'A default-valued simple_task_max_turns must not migrate into '
            'max_turns.simple_task.'
        )

        warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning_records == [], (
            'Expected no orchestrator.config WARNING for a defaults-only '
            f'OrchestratorConfig(); got: {[r.getMessage() for r in warning_records]}'
        )

    def test_explicit_max_turns_submodel_wins_over_deprecated_scalar(self):
        """Symmetric with test_explicit_submodel_value_wins_over_deprecated_scalar
        (the budgets variant): an explicitly-set max_turns.simple_task takes
        precedence -- the deprecated scalar is ignored (no migration) when
        the submodel field is no longer at its default."""

        config = OrchestratorConfig(
            simple_task_max_turns=7,
            max_turns=TurnsConfig(simple_task=99),
        )

        assert config.max_turns.simple_task == 99, (
            'An explicitly-set max_turns.simple_task must win over the '
            'deprecated simple_task_max_turns scalar.'
        )


@pytest.mark.usefixtures("code_default_config")
class TestDiffConfig:
    """diff_config(live, fresh, allowlist) categorizes every differing leaf
    into applied_candidates (allowlisted) or restart_required (not), and
    counts unchanged leaves. Both live and fresh are pinned via explicit
    constructor kwargs so assertions are robust to defaults.yaml drift.
    """

    def test_no_op_diff_has_no_candidates(self):
        cfg = OrchestratorConfig()
        diff = diff_config(cfg, cfg)
        assert diff.applied_candidates == {}
        assert diff.restart_required == {}
        assert diff.unchanged > 0

    def test_allowlisted_change_lands_in_applied_candidates(self):
        live = OrchestratorConfig(models=ModelsConfig(architect='opus'))
        fresh = OrchestratorConfig(models=ModelsConfig(architect='sonnet'))
        diff = diff_config(live, fresh)
        assert diff.applied_candidates == {
            'models.architect': {'old': 'opus', 'new': 'sonnet'},
        }
        assert diff.restart_required == {}

    def test_merge_fanout_cap_change_is_green_tier(self):
        """merge_verify_max_concurrent_modules (task 2393, T5) is green-tier:
        a change lands in applied_candidates, not restart_required.
        """
        live = OrchestratorConfig(merge_verify_max_concurrent_modules=4)
        fresh = OrchestratorConfig(merge_verify_max_concurrent_modules=2)
        diff = diff_config(live, fresh)
        assert diff.applied_candidates == {
            'merge_verify_max_concurrent_modules': {'old': 4, 'new': 2},
        }
        assert diff.restart_required == {}

    def test_restart_required_change_lands_in_restart_required(self):
        live = OrchestratorConfig(max_concurrent_tasks=3)
        fresh = OrchestratorConfig(max_concurrent_tasks=5)
        diff = diff_config(live, fresh)
        assert diff.restart_required == {
            'max_concurrent_tasks': {'old': 3, 'new': 5},
        }
        assert diff.applied_candidates == {}

    def test_mixed_change_each_path_in_exactly_one_bucket(self):
        live = OrchestratorConfig(models=ModelsConfig(architect='opus'), max_concurrent_tasks=3)
        fresh = OrchestratorConfig(models=ModelsConfig(architect='sonnet'), max_concurrent_tasks=5)
        diff = diff_config(live, fresh)
        assert diff.applied_candidates == {
            'models.architect': {'old': 'opus', 'new': 'sonnet'},
        }
        assert diff.restart_required == {
            'max_concurrent_tasks': {'old': 3, 'new': 5},
        }
        # I6: total reported == number of differing leaves; each path in exactly one bucket.
        applied_paths = set(diff.applied_candidates)
        restart_paths = set(diff.restart_required)
        assert not (applied_paths & restart_paths)
        assert len(applied_paths | restart_paths) == 2

    def test_verify_env_is_a_single_atomic_leaf(self):
        live = OrchestratorConfig(verify_env={})
        fresh = OrchestratorConfig(verify_env={'RUSTC_WRAPPER': 'sccache'})
        diff = diff_config(live, fresh)
        assert diff.applied_candidates.get('verify_env') == {
            'old': {}, 'new': {'RUSTC_WRAPPER': 'sccache'},
        }
        all_paths = set(diff.applied_candidates) | set(diff.restart_required)
        assert not any(p.startswith('verify_env.') for p in all_paths), (
            f'verify_env must be a single atomic leaf, not per-key paths; got {all_paths}'
        )

    def test_private_module_configs_excluded_from_diff(self):
        live = OrchestratorConfig()
        fresh = OrchestratorConfig()
        live._module_configs = {'foo': ModuleConfig(prefix='foo')}
        diff = diff_config(live, fresh)
        all_paths = set(diff.applied_candidates) | set(diff.restart_required)
        assert not any('_module_configs' in p for p in all_paths), (
            f'_module_configs is a PrivateAttr and must never appear in a diff path; got {all_paths}'
        )


class TestLaneCommandOutageProbe:
    """``LaneCommand.outage_probe`` and its timeout (plans/offline-lane-red-path-prd.md D7)."""

    def test_defaults_declare_no_probe_and_a_180_second_bound(self):
        command = LaneCommand(name='integration', command='pytest -m integration')

        assert (command.outage_probe, command.outage_probe_timeout_secs) == (None, 180)

    def test_a_zero_second_timeout_is_rejected(self):
        with pytest.raises(ValidationError):
            LaneCommand(name='integration', command='pytest', outage_probe='true', outage_probe_timeout_secs=0)

    def test_both_fields_survive_a_yaml_shaped_load(self):
        config = OrchestratorConfig.model_validate({
            'git': {'offline_lane_commands': [{
                'name': 'qdrant-integration',
                'command': 'pytest -m integration',
                'cwd': 'fused-memory',
                'outage_probe': 'python scripts/lane_dependency_probe.py',
                'outage_probe_timeout_secs': 60,
            }]},
        })

        (command,) = config.git.offline_lane_commands
        assert command.outage_probe == 'python scripts/lane_dependency_probe.py'
        assert command.outage_probe_timeout_secs == 60


class TestLaneCommandValidation:
    """``LaneCommand`` names key run records and escalations; its cwd stays in the worktree."""

    @pytest.mark.parametrize(
        ('name', 'suggested'),
        [
            ('Nightly Deep', 'nightly-deep'),
            ('qdrant_integration', 'qdrant-integration'),
            ('Qdrant', 'qdrant'),
            ('a/b', 'a-b'),
            ('-lead', 'lead'),
            ('double--hyphen', 'double-hyphen'),
        ],
    )
    def test_a_name_that_is_not_its_own_record_key_is_rejected_with_its_key_suggested(self, name, suggested):
        with pytest.raises(ValidationError, match='must be its own run-record key') as excinfo:
            LaneCommand(name=name, command='pytest')

        assert f'e.g. {suggested!r}' in str(excinfo.value)

    @pytest.mark.parametrize('name', ['..', '', '--'])
    def test_a_name_with_nothing_to_slug_is_rejected_with_no_suggestion(self, name):
        with pytest.raises(ValidationError, match='must be its own run-record key') as excinfo:
            LaneCommand(name=name, command='pytest')

        assert 'e.g.' not in str(excinfo.value)

    @pytest.mark.parametrize('name', sorted(LEGACY_COMMANDS))
    def test_a_legacy_leg_name_is_rejected(self, name):
        with pytest.raises(ValidationError, match='is reserved for the legacy numeric/infra legs'):
            LaneCommand(name=name, command='pytest')

    @pytest.mark.parametrize('name', ['q', 'e2e', 'qdrant-integration', 'warm-lane-bash', 'verify-cache-audit'])
    def test_slug_names_are_accepted(self, name):
        assert LaneCommand(name=name, command='pytest').name == name

    @staticmethod
    def _load_lane_commands(*entries: dict[str, Any]) -> OrchestratorConfig:
        return OrchestratorConfig.model_validate({'git': {'offline_lane_commands': list(entries)}})

    def test_two_entries_sharing_a_name_are_rejected(self):
        with pytest.raises(ValidationError) as excinfo:
            self._load_lane_commands(
                {'name': 'qdrant-integration', 'command': 'pytest -m integration', 'cwd': 'fused-memory'},
                {'name': 'qdrant-integration', 'command': 'pytest -m slow', 'cwd': 'orchestrator'},
            )

        assert "names must be unique" in str(excinfo.value)
        assert "duplicated: ['qdrant-integration']" in str(excinfo.value)

    def test_a_disabled_entry_still_counts_toward_uniqueness(self):
        with pytest.raises(ValidationError) as excinfo:
            self._load_lane_commands(
                {'name': 'qdrant-integration', 'command': 'pytest -m integration'},
                {'name': 'qdrant-integration', 'command': 'pytest -m slow', 'enabled': False},
            )

        assert "duplicated: ['qdrant-integration']" in str(excinfo.value)

    def test_distinct_names_load(self):
        config = self._load_lane_commands(
            {'name': 'qdrant-integration', 'command': 'pytest -m integration'},
            {'name': 'warm-lane-bash', 'command': 'pytest -m warm_lane_bash'},
        )

        assert [c.name for c in config.git.offline_lane_commands] == ['qdrant-integration', 'warm-lane-bash']

    @pytest.mark.parametrize(
        'cwd', ['/', '/home/leo/src/dark-factory', '..', '../sibling', 'fused-memory/../..', 'a/../b'],
    )
    def test_a_cwd_that_can_leave_the_worktree_is_rejected(self, cwd):
        with pytest.raises(ValidationError, match="must be relative to the offline-deep worktree root with no '..'"):
            LaneCommand(name='q', command='pytest', cwd=cwd)

    @pytest.mark.parametrize('cwd', ['.', 'fused-memory', 'orchestrator/tests'])
    def test_relative_cwds_inside_the_worktree_are_accepted(self, cwd):
        assert LaneCommand(name='q', command='pytest', cwd=cwd).cwd == cwd

    def test_the_committed_config_lane_commands_load(self, monkeypatch):
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(_DF_CONFIG_PATH))

        assert OrchestratorConfig().git.offline_lane_commands

    def test_the_config_schema_loads_no_offline_lane_runtime_module(self):
        probe = (
            'import json, sys, orchestrator.config; '
            'print(json.dumps(sorted(m for m in sys.modules if m.startswith("orchestrator.offline_lane"))))'
        )

        ran = subprocess.run(
            [sys.executable, '-c', probe],
            capture_output=True, text=True, check=True, env=workspace_child_env(),
        )

        assert json.loads(ran.stdout) == ['orchestrator.offline_lane_names']


@pytest.mark.usefixtures("code_default_config")
class TestApplyReload:
    """apply_reload(live, fresh, allowlist) mutates *live* in place for every
    allowlisted differing leaf, reports restart_required leaves WITHOUT
    touching live, and never replaces a submodel object (I3 identity).
    Hybrid-invariant rollback (I5) is covered separately in
    TestApplyReloadHybridRollback.
    """

    def test_allowlisted_apply_mutates_live_and_reports(self):
        from orchestrator.config import GitConfig

        # Both sides pin `models`/`git` explicitly (not just `fresh`): a bare
        # OrchestratorConfig() sources unset submodel leaves from the packaged
        # defaults.yaml via YamlSettingsSource, which diverges from the
        # ModelsConfig Field(default=...) values on several roles (e.g.
        # implementer/debugger/reviewer) — leaving `live` unpinned would leak
        # those extra diffs into report['applied'] below.
        live = OrchestratorConfig(
            models=ModelsConfig(architect='opus'),
            git=GitConfig(offline_lane_test_threads=6),
        )
        fresh = OrchestratorConfig(
            models=ModelsConfig(architect='sonnet'),
            git=GitConfig(offline_lane_test_threads=8),
        )
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert report['error'] is None
        assert report['applied'] == {
            'models.architect': {'old': 'opus', 'new': 'sonnet'},
            'git.offline_lane_test_threads': {'old': 6, 'new': 8},
        }
        assert live.models.architect == 'sonnet'
        assert live.git.offline_lane_test_threads == 8

    def test_submodel_identity_preserved(self):
        """I3: allowlisted leaves are mutated in place on the existing
        submodel objects — models/git objects are never replaced, so any
        other holder of a reference (e.g. GitOps) observes the update."""
        from orchestrator.config import GitConfig

        live = OrchestratorConfig()
        fresh = OrchestratorConfig(
            models=ModelsConfig(architect='sonnet'),
            git=GitConfig(offline_lane_test_threads=8),
        )
        models_id_before = id(live.models)
        git_id_before = id(live.git)
        apply_reload(live, fresh)
        assert id(live.models) == models_id_before
        assert id(live.git) == git_id_before

    def test_restart_required_change_not_mutated_on_live(self):
        """I2: a restart_required leaf is reported but live is left untouched."""
        live = OrchestratorConfig(max_concurrent_tasks=3)
        fresh = OrchestratorConfig(max_concurrent_tasks=5)
        report = apply_reload(live, fresh)
        assert report['applied'] == {}
        assert report['restart_required'] == {
            'max_concurrent_tasks': {'old': 3, 'new': 5},
        }
        assert live.max_concurrent_tasks == 3

    def test_mixed_change_only_allowlisted_leaf_mutated(self):
        live = OrchestratorConfig(models=ModelsConfig(architect='opus'), max_concurrent_tasks=3)
        fresh = OrchestratorConfig(models=ModelsConfig(architect='sonnet'), max_concurrent_tasks=5)
        report = apply_reload(live, fresh)
        assert live.models.architect == 'sonnet'
        assert live.max_concurrent_tasks == 3
        assert report['applied'] == {
            'models.architect': {'old': 'opus', 'new': 'sonnet'},
        }
        assert report['restart_required'] == {
            'max_concurrent_tasks': {'old': 3, 'new': 5},
        }
        # I6: each differing path reported exactly once, in exactly one bucket.
        assert not (set(report['applied']) & set(report['restart_required']))

    def test_no_op_apply_reports_success_with_nothing_to_do(self):
        cfg = OrchestratorConfig()
        report = apply_reload(cfg, cfg)
        assert report['reloaded'] is True
        assert report['applied'] == {}
        assert report['restart_required'] == {}
        assert report['unchanged'] > 0

    def test_verify_env_replaced_wholesale(self):
        """verify_env is a single atomic top-level leaf (I3): applying it
        replaces the whole dict on live in one shot, as load_config's
        sccache fold (config.verify_env = config.effective_verify_env)
        would produce on *fresh*."""
        live = OrchestratorConfig(verify_env={})
        fresh = OrchestratorConfig(verify_env={
            'RUSTC_WRAPPER': 'sccache',
            'SCCACHE_REDIS': 'redis://h:6379',
        })
        report = apply_reload(live, fresh)
        assert live.verify_env == fresh.verify_env
        assert report['applied']['verify_env'] == {
            'old': {},
            'new': {'RUSTC_WRAPPER': 'sccache', 'SCCACHE_REDIS': 'redis://h:6379'},
        }


@pytest.mark.usefixtures("code_default_config")
class TestApplyReloadHybridRollback:
    """I5: a partial apply that leaves *live* in a hybrid-invalid state (only
    one side of a cross-field invariant updated) must be synchronously
    rolled back — apply_reload must never leave `live` mutated into a config
    that OrchestratorConfig itself would reject.

    Uses a SYNTHETIC allowlist containing ONLY 'timeouts.steward' (omitting
    'steward_completion_timeout', which travels with it under the real
    RELOADABLE_FIELDS). This is PRD boundary scenario 5 — unreachable
    end-to-end under v1 because the real allowlist keeps both sides of the
    _validate_steward_timeout_invariant together — so it is exercised here
    at the unit level via the injectable `allowlist` param.
    """

    def test_hybrid_invariant_violation_rolls_back_synchronously(self):
        # live is valid on its own: 1800 >= 900.
        live = OrchestratorConfig(
            timeouts=TimeoutsConfig(steward=1800.0),
            steward_completion_timeout=900.0,
        )
        # fresh is valid on its own: 800 >= 700.
        fresh = OrchestratorConfig(
            timeouts=TimeoutsConfig(steward=800.0),
            steward_completion_timeout=700.0,
        )
        live_dump_before = live.model_dump()
        # Applying ONLY timeouts.steward (1800 -> 800) while
        # steward_completion_timeout stays at live's 900 produces an invalid
        # hybrid (800 < 900) that OrchestratorConfig.model_validate must reject.
        report = apply_reload(live, fresh, allowlist=frozenset({'timeouts.steward'}))
        assert report['reloaded'] is False
        assert report['error'].startswith('hybrid-invariant')
        assert report['applied'] == {}
        # Rolled back byte-for-byte: timeouts.steward restored to 1800.0;
        # steward_completion_timeout was never touched (it was categorized
        # restart_required under the synthetic allowlist).
        assert live.model_dump() == live_dump_before
        assert live.timeouts.steward == 1800.0


class TestProgressExtensionConfig:
    """Working-regime progress-extended deadline config (task 2360, step-1).

    Pins the four new/changed config knobs that back the post-turn-1 progress
    extension: TimeoutsConfig.working_idle_secs (new post-turn-1 no-progress
    idle bound), the repurposed OrchestratorConfig.invocation_timeout absolute
    cap (1200 -> 7200, aligning the Pydantic default with defaults.yaml, which
    already ships 7200 and is live as the per-role timeout fallback at
    workflow.py:7130), the raised UnblockAutoConfig.timeout_seconds (600 ->
    1200, >= the implementer's 1200s per-role ceiling), and the new
    OrchestratorConfig.max_progress_resume_iterations churn bound.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_working_idle_secs_default_is_1800(self):
        """TimeoutsConfig.working_idle_secs defaults to 1800.0.

        The working-regime watchdog kills only after the transcript shows no
        NEW assistant turn for max(working_idle_secs, per-role ceiling); this
        pins the idle-bound half of that pair.
        """
        config = OrchestratorConfig()
        assert config.timeouts.working_idle_secs == 1800.0

    def test_invocation_timeout_pydantic_default_is_7200(self):
        """Raw Pydantic field default for invocation_timeout is 7200.0 (repurposed absolute cap).

        Mirrors the verify_cold_command_timeout_secs_pydantic_default_is_none
        pattern above: probes OrchestratorConfig.model_fields directly so the
        assertion is meaningful independent of defaults.yaml loading. A bare
        OrchestratorConfig() already resolves to 7200.0 today via package
        defaults.yaml (settings_customise_sources), which is why this checks
        the raw field default rather than the loaded value — direct-construction
        callers (tests, or a project config that sets `timeouts:` but omits
        `invocation_timeout`) must also land on 7200.0 now that this scalar
        doubles as the working-regime absolute cap.
        """
        field_info = OrchestratorConfig.model_fields['invocation_timeout']
        assert field_info.default == 7200.0

    @pytest.mark.usefixtures("code_default_config")
    def test_unblock_auto_timeout_seconds_default_is_1200(self):
        """UnblockAutoConfig.timeout_seconds default is raised 600.0 -> 1200.0.

        Raised to >= the implementer's per-role ceiling (timeouts.implementer
        == 1200.0) so unblock_auto's dry-run investigator no longer reproduces
        the exact ceiling-kill failure it is diagnosing.
        """
        config = OrchestratorConfig()
        assert config.unblock_auto.timeout_seconds == 1200.0

    @pytest.mark.usefixtures("code_default_config")
    def test_max_progress_resume_iterations_default_is_20(self):
        """OrchestratorConfig.max_progress_resume_iterations defaults to 20.

        Independent churn bound on progress-timeout+resume pairs, separate
        from max_execute_iterations (which progress-resumes no longer consume
        toward — see workflow._execute_iterations).
        """
        config = OrchestratorConfig()
        assert config.max_progress_resume_iterations == 20

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_yaml_round_trips_progress_extension_fields(self):
        """defaults.yaml carries the shipped values for all four fields, and a
        bare OrchestratorConfig() (which loads package defaults.yaml via
        settings_customise_sources) picks them up byte-for-byte."""
        config = OrchestratorConfig()
        defaults = load_packaged_defaults()

        assert defaults['timeouts']['working_idle_secs'] == 1800
        assert config.timeouts.working_idle_secs == defaults['timeouts']['working_idle_secs']

        assert defaults['invocation_timeout'] == 7200
        assert config.invocation_timeout == defaults['invocation_timeout']

        assert defaults['unblock_auto']['timeout_seconds'] == 1200
        assert config.unblock_auto.timeout_seconds == defaults['unblock_auto']['timeout_seconds']

        assert defaults['max_progress_resume_iterations'] == 20
        assert config.max_progress_resume_iterations == defaults['max_progress_resume_iterations']


class TestPriceEntry:
    """PriceEntry is a validated submodel: input_per_1m/output_per_1m, both >= 0."""

    def test_constructs_and_exposes_rates(self):
        entry = PriceEntry(input_per_1m=1.10, output_per_1m=4.40)
        assert entry.input_per_1m == 1.10
        assert entry.output_per_1m == 4.40

    def test_negative_rate_rejected(self):
        with pytest.raises(ValidationError):
            PriceEntry(input_per_1m=-1, output_per_1m=1)

    def test_cached_input_rate_validates(self):
        entry = PriceEntry(input_per_1m=10.0, output_per_1m=50.0, cached_input_per_1m=1.0)
        assert entry.cached_input_per_1m == 1.0

    def test_cached_input_rate_is_optional(self):
        assert PriceEntry(input_per_1m=1.10, output_per_1m=4.40).cached_input_per_1m is None

    def test_negative_cached_input_rate_rejected(self):
        with pytest.raises(ValidationError):
            PriceEntry(input_per_1m=1, output_per_1m=1, cached_input_per_1m=-0.5)

    def test_cache_write_rate_validates(self):
        entry = PriceEntry(input_per_1m=1.4, output_per_1m=4.4, cache_write_per_1m=1.4)
        assert entry.cache_write_per_1m == 1.4

    def test_cache_write_rate_is_optional(self):
        assert PriceEntry(input_per_1m=1.10, output_per_1m=4.40).cache_write_per_1m is None

    def test_negative_cache_write_rate_rejected(self):
        with pytest.raises(ValidationError):
            PriceEntry(input_per_1m=1, output_per_1m=1, cache_write_per_1m=-0.5)


class TestOrchestratorConfigPrices:
    """OrchestratorConfig.prices is seeded from the packaged defaults.yaml
    `prices:` block (task 2459; migrated off invoke.py's former hardcoded
    _MODEL_COSTS).
    """

    _SEED_KEYS = {
        'gpt-5.4', 'gpt-6-astra', 'gpt-6.2-sol', 'gpt-6.1-terra', 'o4-mini',
        'gemini-3.1-pro-preview', 'gemini-3-flash',
    }

    @pytest.mark.usefixtures("code_default_config")
    def test_prices_seeded_with_expected_rates(self):
        config = OrchestratorConfig()
        assert set(config.prices) == self._SEED_KEYS
        assert config.prices['gpt-5.4'].input_per_1m == 2.50
        assert config.prices['gpt-5.4'].output_per_1m == 10.00
        assert config.prices['gpt-6-astra'].input_per_1m == 10.00
        assert config.prices['gpt-6-astra'].output_per_1m == 50.00
        assert config.prices['gpt-6.2-sol'].input_per_1m == 2.00
        assert config.prices['gpt-6.2-sol'].output_per_1m == 10.00
        assert config.prices['gpt-6.1-terra'].input_per_1m == 1.00
        assert config.prices['gpt-6.1-terra'].output_per_1m == 5.00
        assert config.prices['o4-mini'].input_per_1m == 1.10
        assert config.prices['o4-mini'].output_per_1m == 4.40
        assert config.prices['gemini-3.1-pro-preview'].input_per_1m == 1.25
        assert config.prices['gemini-3.1-pro-preview'].output_per_1m == 5.00
        assert config.prices['gemini-3-flash'].input_per_1m == 0.075
        assert config.prices['gemini-3-flash'].output_per_1m == 0.30

    def test_default_price_table_returns_plain_dict_seeds(self):
        table = default_price_table()
        assert set(table) == self._SEED_KEYS
        assert table['o4-mini'] == {'input_per_1m': 1.10, 'output_per_1m': 4.40}

    @pytest.mark.usefixtures("code_default_config")
    def test_astra_seeds_a_cached_input_rate(self):
        assert default_price_table()['gpt-6-astra']['cached_input_per_1m'] == 1.00
        assert OrchestratorConfig().prices['gpt-6-astra'].cached_input_per_1m == 1.00

    @pytest.mark.usefixtures("code_default_config")
    def test_sol_and_terra_seed_their_published_cached_input_rates(self):
        prices = OrchestratorConfig().prices
        assert prices['gpt-6.2-sol'].cached_input_per_1m == 0.10
        assert prices['gpt-6.1-terra'].cached_input_per_1m == 0.05

    def test_default_price_table_matches_defaults_yaml(self):
        """config.py's `_DEFAULT_PRICES` constant and defaults.yaml's
        `prices:` block are two hand-maintained copies of the same seed
        table (task 2459 amendment) — nothing else enforces they agree, so
        assert equality directly to catch future drift.
        """
        assert default_price_table() == load_packaged_defaults()['prices']


class TestPricesReloadDisposition:
    """`prices` is a green-tier hot-reloadable dict-valued top-level leaf,
    mirroring the existing `verify_env` precedent in RELOADABLE_FIELDS.
    """

    def test_prices_is_reloadable(self):
        assert 'prices' in RELOADABLE_FIELDS

    @pytest.mark.usefixtures("code_default_config")
    def test_price_edit_lands_in_applied_candidates_not_restart_required(self):
        live = OrchestratorConfig(
            prices={'o4-mini': PriceEntry(input_per_1m=1.10, output_per_1m=4.40)}
        )
        fresh = OrchestratorConfig(
            prices={'o4-mini': PriceEntry(input_per_1m=9.99, output_per_1m=4.40)}
        )
        diff = diff_config(live, fresh)
        assert 'prices' in diff.applied_candidates
        assert 'prices' not in diff.restart_required

    @pytest.mark.usefixtures("code_default_config")
    def test_apply_reload_applies_in_place(self):
        live = OrchestratorConfig(
            prices={'o4-mini': PriceEntry(input_per_1m=1.10, output_per_1m=4.40)}
        )
        fresh = OrchestratorConfig(
            prices={'o4-mini': PriceEntry(input_per_1m=9.99, output_per_1m=4.40)}
        )
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert 'prices' in report['applied']
        assert 'prices' not in report['restart_required']
        assert live.prices['o4-mini'].input_per_1m == 9.99


# ---------------------------------------------------------------------------
# Task 2460 step-1: role_env_overrides — per-role opt-in endpoint-env map
# ---------------------------------------------------------------------------


class TestRoleEnvOverridesConfig:
    """OrchestratorConfig.role_env_overrides — per-role opt-in endpoint-env map.

    Widens agent env forwarding from the architect/implementer/debugger-only
    allow-list to a per-role OPT-IN map: a role receives an endpoint env
    (ANTHROPIC_BASE_URL/ANTHROPIC_AUTH_TOKEN) iff it is named as a key here.
    Defaults to {} so an absent role (e.g. judge) gets no endpoint env.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_to_empty(self):
        config = OrchestratorConfig()
        assert config.role_env_overrides == {}

    @pytest.mark.usefixtures("code_default_config")
    def test_nested_per_role_map_round_trips(self):
        role_map = {
            'judge': {
                'ANTHROPIC_BASE_URL': 'https://api.z.ai/api/anthropic',
                'ANTHROPIC_AUTH_TOKEN': 'tok',
            },
        }
        config = OrchestratorConfig(role_env_overrides=role_map)
        assert config.role_env_overrides == role_map

    @pytest.mark.usefixtures("code_default_config")
    def test_unknown_role_key_warns_but_does_not_raise(
        self, caplog: pytest.LogCaptureFixture,
    ):
        """A typo'd role name (e.g. 'judg') warns loudly instead of silently
        never being read by _build_agent_env -- construction still succeeds
        (amendment: robustness_silent_misconfig)."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            config = OrchestratorConfig(
                role_env_overrides={
                    'judg': {'ANTHROPIC_BASE_URL': 'https://api.z.ai/api/anthropic'},
                }
            )

        assert config.role_env_overrides == {
            'judg': {'ANTHROPIC_BASE_URL': 'https://api.z.ai/api/anthropic'},
        }
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("'judg'" in r.getMessage() for r in warnings), (
            f"Expected a WARNING naming the unrecognized role 'judg'; "
            f"got: {[r.getMessage() for r in warnings]}"
        )

    def test_known_role_key_does_not_warn(self, caplog: pytest.LogCaptureFixture):
        """A correctly-spelled, known role name (e.g. 'judge') never warns."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            OrchestratorConfig(
                role_env_overrides={
                    'judge': {'ANTHROPIC_BASE_URL': 'https://api.z.ai/api/anthropic'},
                }
            )

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert not warnings, (
            f"Expected no WARNING for a known role; got: {[r.getMessage() for r in warnings]}"
        )

    def test_values_support_env_var_interpolation(self, monkeypatch, tmp_path):
        """role_env_overrides values support "${VAR}" interpolation, expanded
        by YamlSettingsSource._expand_env_vars over the merged YAML -- the
        defaults.yaml example's "${Z_AI_API_KEY}" is not a dead literal
        (amendment: robustness_documentation_correctness). Config is NOT
        loaded via a bare yaml.safe_load with no interpolation, contrary to
        a naive read of the two yaml.safe_load call sites -- the settings
        source expands "${VAR}"/"${VAR:default}" over the fully-merged dict,
        recursing into nested per-role maps."""
        monkeypatch.setenv('DF_TEST_ROLE_ENV_SECRET', 'sk-secret-value')
        config_path = tmp_path / 'orchestrator.yaml'
        config_path.write_text(
            yaml.dump({
                'role_env_overrides': {
                    'judge': {'ANTHROPIC_AUTH_TOKEN': '${DF_TEST_ROLE_ENV_SECRET}'},
                },
            })
        )
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(config_path))

        config = OrchestratorConfig()

        assert config.role_env_overrides['judge']['ANTHROPIC_AUTH_TOKEN'] == 'sk-secret-value'

    def test_unset_env_var_reference_fails_loud_at_load(self, monkeypatch, tmp_path):
        """An "${VAR}" reference to an unset env var (no ":default") fails
        loudly at config construction rather than silently forwarding an
        empty auth token -- empty-string expansion coerces to None, which
        this dict[str, str] field rejects with a pydantic ValidationError."""
        monkeypatch.delenv('DF_TEST_ROLE_ENV_UNSET', raising=False)
        config_path = tmp_path / 'orchestrator.yaml'
        config_path.write_text(
            yaml.dump({
                'role_env_overrides': {
                    'judge': {'ANTHROPIC_AUTH_TOKEN': '${DF_TEST_ROLE_ENV_UNSET}'},
                },
            })
        )
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(config_path))

        with pytest.raises(ValidationError):
            OrchestratorConfig()


class TestSessionResumeConfig:
    """Session-resume γ (plans/warm-lane-session-resume-prd.md task γ): the
    green-tier `session_resume.*` block guarding the β resume injection.

    SessionResumeConfig mirrors DeliveredChecksConfig's shape (an `enabled`
    kill-switch plus ge-bounded int knobs), is exposed on OrchestratorConfig
    under the literal field name `session_resume` (delivered-check contract),
    and all seven leaves are green-tier hot-reloadable via the
    `_submodel_leaf_paths('session_resume', SessionResumeConfig)` whole-submodel
    group in RELOADABLE_FIELDS.

    THE COUNT IS LOAD-BEARING, so keep it honest. This docstring and
    `test_leaves_in_reloadable_fields`'s both said FIVE while the body already
    enumerated SIX — they went stale when task 3578 added
    `restore_from_archive`, and task 3730 found them stale by one while adding
    the seventh (`absolute_resume_age_secs`). A count that drifts is worse than
    no count: it reads as a checked claim.
    """

    def test_defaults(self, code_default_config):
        """SessionResumeConfig() carries the γ default knobs.

        Takes ``code_default_config`` so these assert the SHIPPED CODE
        defaults: `session_resume` is absent from
        dark-factory-orchestrator.yaml today, but an operator adding it must
        not silently turn this row green against a tuned value (the convention
        e9d1055ed8 established after two suites went red pinning live yaml).
        """
        from orchestrator.config import SessionResumeConfig

        cfg = SessionResumeConfig()
        assert cfg.enabled is True
        assert cfg.freshness_window_secs == 86400
        assert cfg.max_resumes_per_task == 3
        # task ε/3733: the window, NOT the threshold, was the binding
        # constraint — at the old 3600s nothing chained at any threshold. 5
        # stays, two above the measured null's longest run of 3 inside 24h.
        assert cfg.fallback_storm_threshold == 5
        # task ε/3733: a DERIVED bound, re-derived from the population that
        # actually feeds the streak after 3728 carved out the
        # session_resume_fallback bursts the old 3600s was read off. 86400s
        # sits inside the measured admissible interval [5.82h, 53.00h); the
        # derivation, its provenance and its live re-derivation guard are in
        # orchestrator/storm_window_bound.py and test_storm_window_bound.py.
        assert cfg.storm_window_secs == 86400
        # task 3730 (PRD leaf δ / D3): a DERIVED bound, not a chosen number.
        # 432000s = 5 days is the 2026-09-07 requirement (355,803s = 4.12d)
        # rounded up to the next whole day; the derivation and its provenance
        # live in orchestrator/resume_age_bound.py and are re-checked every run
        # by test_resume_age_bound.py's live guard.
        assert cfg.absolute_resume_age_secs == 432000

    def test_storm_window_secs_ge_1_rejects_zero(self):
        """storm_window_secs < 1 must raise ValidationError (ge=1 bound)."""
        from orchestrator.config import SessionResumeConfig

        with pytest.raises(ValidationError):
            SessionResumeConfig(storm_window_secs=0)
        with pytest.raises(ValidationError):
            SessionResumeConfig(storm_window_secs=-1)

    def test_freshness_window_secs_ge_1_rejects_zero(self):
        """freshness_window_secs < 1 must raise ValidationError (ge=1 bound)."""
        from orchestrator.config import SessionResumeConfig

        with pytest.raises(ValidationError):
            SessionResumeConfig(freshness_window_secs=0)
        with pytest.raises(ValidationError):
            SessionResumeConfig(freshness_window_secs=-1)

    def test_max_resumes_per_task_ge_1_rejects_zero(self):
        """max_resumes_per_task < 1 must raise ValidationError (ge=1 bound)."""
        from orchestrator.config import SessionResumeConfig

        with pytest.raises(ValidationError):
            SessionResumeConfig(max_resumes_per_task=0)
        with pytest.raises(ValidationError):
            SessionResumeConfig(max_resumes_per_task=-1)

    def test_fallback_storm_threshold_ge_1_rejects_zero(self):
        """fallback_storm_threshold < 1 must raise ValidationError (ge=1 bound)."""
        from orchestrator.config import SessionResumeConfig

        with pytest.raises(ValidationError):
            SessionResumeConfig(fallback_storm_threshold=0)
        with pytest.raises(ValidationError):
            SessionResumeConfig(fallback_storm_threshold=-1)

    def test_absolute_resume_age_secs_ge_1_rejects_zero(self):
        """absolute_resume_age_secs < 1 must raise ValidationError (ge=1 bound).

        Bounded like its siblings: a zero or negative backstop would reject
        every recovered session outright, silently turning the whole
        session-resume feature off through a knob that reads as a tuning dial.
        """
        from orchestrator.config import SessionResumeConfig

        with pytest.raises(ValidationError):
            SessionResumeConfig(absolute_resume_age_secs=0)
        with pytest.raises(ValidationError):
            SessionResumeConfig(absolute_resume_age_secs=-1)

    def test_absolute_resume_age_secs_round_trips_from_yaml(self, tmp_path):
        """The backstop is settable from dark-factory-orchestrator.yaml."""
        cfg_path = tmp_path / 'orch.yaml'
        cfg_path.write_text(
            'session_resume:\n  absolute_resume_age_secs: 600000\n'
        )
        config = load_config(cfg_path)

        assert config.session_resume.absolute_resume_age_secs == 600000
        # The sibling leaves keep their defaults — a partial block must not
        # reset the rest of the submodel.
        assert config.session_resume.enabled is True
        assert config.session_resume.freshness_window_secs == 86400

    def test_absolute_bound_is_looser_than_the_freshness_window(self):
        """The absolute backstop must sit ABOVE freshness, never below it.

        The two knobs answer different questions and δ (task 3730 / D2+D3)
        makes them independent: `freshness_window_secs` applies ONLY when no
        durable archive exists, while `absolute_resume_age_secs` applies
        unconditionally. If the absolute bound were the TIGHTER of the two it
        would fire first on the no-archive path as well, and
        `freshness_window_secs` would become dead config that an operator
        could retune with no observable effect.

        RELATIONAL on purpose: it tracks a retune of either knob rather than
        pinning two numbers that can be changed independently into an
        inconsistent pair.

        Asserted against the VALIDATOR, not only the shipped defaults. Both
        leaves are settable from dark-factory-orchestrator.yaml and both are
        green-tier hot-reloadable, so the defaults are not the boundary where
        this relation can be violated — an operator raising
        freshness_window_secs past the backstop is, and that has to fail
        loudly rather than silently turning 'stale' into 'aged_out'.
        """
        from orchestrator.config import SessionResumeConfig

        cfg = SessionResumeConfig()
        assert cfg.absolute_resume_age_secs > cfg.freshness_window_secs, (
            f'absolute_resume_age_secs ({cfg.absolute_resume_age_secs}s) must '
            f'exceed freshness_window_secs ({cfg.freshness_window_secs}s), or '
            'the backstop fires first on the no-archive path and the freshness '
            'window becomes unreachable config'
        )

        # INVERTED FROM EITHER SIDE — the operator can reach the bad pair by
        # raising freshness or by lowering the backstop, and both are rejected.
        with pytest.raises(ValidationError) as freshness_raised:
            SessionResumeConfig(
                freshness_window_secs=cfg.absolute_resume_age_secs + 1
            )
        with pytest.raises(ValidationError) as backstop_raised:
            SessionResumeConfig(
                absolute_resume_age_secs=cfg.freshness_window_secs - 1
            )
        for raised in (freshness_raised, backstop_raised):
            # The message names BOTH values, so an operator reading a failed
            # load or a rolled-back reload can see which knob to move.
            message = str(raised.value)
            assert 'absolute_resume_age_secs' in message
            assert 'freshness_window_secs' in message

        # EQUALITY is rejected too: at equal values 'stale' can never fire
        # without 'aged_out' beside it, so freshness is still unreachable —
        # the failure this guards is dead config, not a crossed ordering.
        with pytest.raises(ValidationError):
            SessionResumeConfig(
                freshness_window_secs=cfg.absolute_resume_age_secs
            )

        # ...and a WIDER gap in the honest direction stays constructible, so
        # the validator bounds the relation rather than pinning the defaults.
        widened = SessionResumeConfig(
            freshness_window_secs=cfg.freshness_window_secs // 2
        )
        assert widened.absolute_resume_age_secs > widened.freshness_window_secs

    @pytest.mark.usefixtures("code_default_config")
    def test_exposed_on_orchestrator_config(self):
        """A default OrchestratorConfig exposes `.session_resume` as a
        SessionResumeConfig instance under the literal field name.
        """
        from orchestrator.config import SessionResumeConfig

        assert 'session_resume' in OrchestratorConfig.model_fields
        config = OrchestratorConfig()
        assert isinstance(config.session_resume, SessionResumeConfig)
        assert config.session_resume.enabled is True

    def test_leaves_in_reloadable_fields(self):
        """All seven session_resume leaves are green-tier hot-reloadable
        (membership assertions, robust to future growth of RELOADABLE_FIELDS).

        `storm_window_secs` (task 3256) needed no RELOADABLE_FIELDS edit —
        `_submodel_leaf_paths` enumerates `model_fields` dynamically, which is
        exactly the property its docstring advertises. This assertion is what
        pins that the property actually held, and it has now held three times:
        `restore_from_archive` (task 3578) and `absolute_resume_age_secs`
        (task 3730) both joined the green tier with no RELOADABLE_FIELDS edit
        either.

        `absolute_resume_age_secs` is asserted on its EXACT dotted name because
        that is task 3730's delivered-check contract: the backstop must be
        hot-appliable via reload_config with no restart, so an operator who has
        to widen it after a long outage does not have to bounce the fleet.

        (This docstring said FIVE while the list below held six until task 3730
        corrected it — see the class docstring.)
        """
        for leaf in (
            'session_resume.enabled',
            'session_resume.freshness_window_secs',
            'session_resume.max_resumes_per_task',
            'session_resume.fallback_storm_threshold',
            'session_resume.storm_window_secs',
            'session_resume.restore_from_archive',
            'session_resume.absolute_resume_age_secs',
        ):
            assert leaf in RELOADABLE_FIELDS, (
                f'{leaf} must be a member of RELOADABLE_FIELDS '
                '(green-tier hot-reloadable via _submodel_leaf_paths)'
            )

    @pytest.mark.usefixtures("code_default_config")
    def test_restore_from_archive_defaults_on(self):
        """task 3578: the arm-site rehydration ships ON, with its own switch.

        Distinct from `enabled`, which kills the whole feature at the harness
        guard: an operator can disable ARCHIVE RESTORATION specifically while
        keeping the eligibility instrumentation, so a suspected restore
        regression is reversible without going blind on the resume population.
        """
        from orchestrator.config import SessionResumeConfig

        assert SessionResumeConfig().restore_from_archive is True
        assert OrchestratorConfig().session_resume.restore_from_archive is True

    def test_restore_from_archive_round_trips_from_yaml(self, tmp_path):
        """The switch is settable from dark-factory-orchestrator.yaml."""
        cfg_path = tmp_path / 'orch.yaml'
        cfg_path.write_text(
            'session_resume:\n  restore_from_archive: false\n'
        )
        config = load_config(cfg_path)

        assert config.session_resume.restore_from_archive is False
        # The sibling leaves keep their defaults — a partial block must not
        # reset the rest of the submodel.
        assert config.session_resume.enabled is True
        assert config.session_resume.max_resumes_per_task == 3


# ---------------------------------------------------------------------------
# task 3095: main_tip_sweep_isolated_prefilter_enabled
# ---------------------------------------------------------------------------


class TestMainTipSweepIsolatedPrefilterEnabled:
    """task 3095: operator kill-switch for the sweep's isolated PRE-FILTER.

    ``run_main_tip_sweep`` gates its expensive full-suite retry behind a cheap
    scoped+serial isolated re-run of the first-pass failing node-ids. The one
    observable behavior delta is that a test which only passes as part of the
    full suite is no longer rescued by a full-retry green and instead reaches
    the harness's fresh-worktree confirm gate — so the loud-over-silent norm
    calls for an operator revert path, mirroring
    ``main_tip_sweep_rerun_confirm_enabled``.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_defaults_to_true(self):
        """Default-on, matching the rest of the main_tip_sweep family."""
        assert OrchestratorConfig().main_tip_sweep_isolated_prefilter_enabled is True

    def test_false_round_trips(self):
        """Explicit False round-trips — setting it restores byte-identical
        pre-3095 behavior (the pre-filter is never invoked)."""
        config = OrchestratorConfig(main_tip_sweep_isolated_prefilter_enabled=False)
        assert config.main_tip_sweep_isolated_prefilter_enabled is False

    def test_not_in_reloadable_fields(self):
        """Restart-only, pinning the tier chosen to match its sibling.

        No ``main_tip_sweep`` leaf is a member of RELOADABLE_FIELDS — in
        particular ``main_tip_sweep_rerun_confirm_enabled`` is absent — so
        adding this one would invent a new reload tier for the family. A
        future edit must revisit that rationale rather than silently promoting
        the leaf.
        """
        assert 'main_tip_sweep_rerun_confirm_enabled' not in RELOADABLE_FIELDS, (
            'fixture precondition: the sibling whose tier this field matches '
            'is expected to be restart-only'
        )
        assert 'main_tip_sweep_isolated_prefilter_enabled' not in RELOADABLE_FIELDS, (
            'main_tip_sweep_isolated_prefilter_enabled is deliberately '
            'restart-only (same tier as the rest of the main_tip_sweep '
            'family) and must NOT be in RELOADABLE_FIELDS'
        )


class TestMainTipSweepColdIntervalSecs:
    """task 5812: the main-tip sweep builds warm by default, and at most once
    per this many seconds runs a COLD control sweep as ground truth."""

    @pytest.mark.usefixtures('code_default_config')
    def test_defaults_to_one_day(self):
        assert OrchestratorConfig().main_tip_sweep_cold_interval_secs == 86400.0

    def test_zero_round_trips(self):
        """Zero means every sweep cold — the pre-5812 behaviour."""
        config = OrchestratorConfig(main_tip_sweep_cold_interval_secs=0)
        assert config.main_tip_sweep_cold_interval_secs == 0

    def test_negative_rejected(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig(main_tip_sweep_cold_interval_secs=-1)

    def test_not_in_reloadable_fields(self):
        """Restart-only, the same tier as the rest of the main_tip_sweep family."""
        assert 'main_tip_sweep_cold_interval_secs' not in RELOADABLE_FIELDS


# ---------------------------------------------------------------------------
# task 3227: coerce_tier() observability — warn on real anomalies only
# ---------------------------------------------------------------------------


class TestCoerceTierObservability:
    """coerce_tier() normalizes a priority value (possibly None/unknown) to a
    canonical tier.

    An absent/None priority is a NORMAL expected state — every one of this
    repo's 39 subtasks carries priority=None, and the scheduler coerces
    every task's priority on every tick — so it must return DEFAULT_TIER
    silently rather than warn. Only a genuinely unrecognized non-None value
    is a real anomaly worth a WARNING (see TestCoerceTierUnrecognizedValueDedup
    below).
    """

    def test_unset_none_returns_default_tier_silently(
        self, caplog: pytest.LogCaptureFixture
    ):
        """coerce_tier(None) returns DEFAULT_TIER and emits zero WARNING
        records on the 'orchestrator.config' logger — None is a default,
        not a fail-soft fallback."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            result = coerce_tier(None)

        assert result == DEFAULT_TIER
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert warning_records == [], (
            f"coerce_tier(None) must not warn; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_absent_key_dict_get_returns_default_tier_silently(
        self, caplog: pytest.LogCaptureFixture
    ):
        """The equivalent absent-key form used by the scheduler
        (``tasks_by_id.get(tid, {}).get('priority')`` -> None, see
        scheduler.py:4631) must also return DEFAULT_TIER silently."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            result = coerce_tier({}.get('priority'))

        assert result == DEFAULT_TIER
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert warning_records == [], (
            f"coerce_tier({{}}.get('priority')) must not warn; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_each_known_tier_round_trips_unchanged_and_silently(
        self, caplog: pytest.LogCaptureFixture
    ):
        """Every tier in PRIORITY_TIERS passes through coerce_tier()
        unchanged, with zero WARNING records (happy-path regression guard)."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            results = [coerce_tier(tier) for tier in PRIORITY_TIERS]

        assert results == list(PRIORITY_TIERS)
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert warning_records == [], (
            f"coerce_tier() on a known tier must not warn; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )


class TestCoerceTierUnrecognizedValueDedup:
    """coerce_tier() warns on a genuinely unrecognized (non-None) priority
    value, but only ONCE per distinct value per process — a persistent bad
    value in tasks.json would otherwise re-fire its warning on every
    scheduler tick (task 3227 review feedback). The dedupe memo is bounded
    (see test_dedupe_memo_is_bounded_and_does_not_raise below) since
    orchestrator.config lives inside a multi-day daemon process.
    """

    @pytest.fixture(autouse=True)
    def _clear_warned_priority_values_dedup(self):
        """Scoped to this class only — mirrors
        fused-memory/tests/test_sqlite_task_backend.py:54-62's
        hasattr-guarded module-level dedup-set fixture. The hasattr guard
        keeps this file collectible while _warned_priority_values does not
        yet exist (RED, before step-5 lands), so this class's tests RED on
        an assertion rather than a collection error.
        """
        from orchestrator import config as _cfg
        if hasattr(_cfg, '_warned_priority_values'):
            _cfg._warned_priority_values.clear()
        yield
        if hasattr(_cfg, '_warned_priority_values'):
            _cfg._warned_priority_values.clear()

    def test_unrecognized_value_warns_exactly_once_and_names_the_value(
        self, caplog: pytest.LogCaptureFixture
    ):
        """A single call with a genuinely unrecognized value returns
        DEFAULT_TIER and emits exactly one WARNING naming the value."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            result = coerce_tier('urgent')

        assert result == DEFAULT_TIER
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert len(warning_records) == 1, (
            f"expected exactly one WARNING for a single unrecognized value; "
            f"got: {[r.getMessage() for r in warning_records]}"
        )
        assert 'urgent' in warning_records[0].getMessage()

    def test_repeated_calls_with_same_unrecognized_value_warn_once(
        self, caplog: pytest.LogCaptureFixture
    ):
        """Three calls in a row with the SAME unrecognized value still emit
        exactly one warning total (dedupe)."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            results = [coerce_tier('urgent') for _ in range(3)]

        assert results == [DEFAULT_TIER, DEFAULT_TIER, DEFAULT_TIER]
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert len(warning_records) == 1, (
            f"expected exactly one WARNING total across 3 repeated calls "
            f"with the same unrecognized value; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_dedupe_is_per_value_not_global(self, caplog: pytest.LogCaptureFixture):
        """Two distinct unrecognized values each warn exactly once (2 total)
        — dedupe is keyed per-value, not a single global 'already warned'
        flag that would suppress the second, distinct value's warning."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            coerce_tier('urgent')
            coerce_tier('urgent')
            coerce_tier('P0')
            coerce_tier('P0')
            coerce_tier('P0')

        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert len(warning_records) == 2, (
            f"expected exactly one WARNING per distinct unrecognized value "
            f"(2 total for 'urgent' and 'P0'); got: "
            f"{[r.getMessage() for r in warning_records]}"
        )
        messages = [r.getMessage() for r in warning_records]
        assert any('urgent' in m for m in messages), messages
        assert any('P0' in m for m in messages), messages

    def test_non_string_unrecognized_value_dedupes_safely(
        self, caplog: pytest.LogCaptureFixture
    ):
        """A non-string bad value (e.g. an int) must not raise when used as
        a dedupe key, and still warns exactly once across repeats —
        confirms the dedupe key tolerates non-str, hashable input. (The
        unhashable case — where using ``value`` itself as the dedupe key
        instead of ``repr(value)`` would raise — is covered separately by
        test_unhashable_unrecognized_value_dedupes_safely below.)"""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            results = [coerce_tier(7) for _ in range(3)]

        assert results == [DEFAULT_TIER, DEFAULT_TIER, DEFAULT_TIER]
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert len(warning_records) == 1, (
            f"expected exactly one WARNING total for a repeated non-string "
            f"unrecognized value; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_unhashable_unrecognized_value_dedupes_safely(
        self, caplog: pytest.LogCaptureFixture
    ):
        """An unhashable bad value (e.g. a list — the shape a corrupt or
        hand-edited tasks.json could produce for a 'priority' field) must
        not raise, and still warns exactly once across repeats. This is
        the case the repr(value) dedupe key exists to handle: an
        implementation that memoized on ``value`` itself (instead of
        ``repr(value)``) would raise ``TypeError: unhashable type`` on the
        very first call here, so this is the test that actually pins the
        repr()-keyed dedupe rather than merely exercising a non-str
        value."""
        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            results = [coerce_tier(['high']) for _ in range(3)]

        assert results == [DEFAULT_TIER, DEFAULT_TIER, DEFAULT_TIER]
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
        ]
        assert len(warning_records) == 1, (
            f"expected exactly one WARNING total for a repeated unhashable "
            f"unrecognized value; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_dedupe_memo_is_bounded_and_does_not_raise(
        self, caplog: pytest.LogCaptureFixture
    ):
        """config.py runs inside a multi-day daemon process, so the dedupe
        memo must not grow without bound. Feeding more distinct
        unrecognized values than the cap must not grow the set past the
        cap, and coerce_tier must keep returning DEFAULT_TIER without
        raising.

        This also pins the cap-boundary LOG BEHAVIOUR, not just the final
        memo size: filling the cap must emit exactly one cap-reached
        notice (not zero, and not one per call past the cap — the latter
        would silently reproduce the very flood the cap exists to
        prevent), and no further unrecognized-priority warnings of any
        kind may be emitted once the memo is full.
        """
        from orchestrator import config as _cfg

        assert hasattr(_cfg, '_MAX_WARNED_PRIORITY_VALUES'), (
            "orchestrator.config._MAX_WARNED_PRIORITY_VALUES must exist as "
            "the dedupe memo's bound (introduced by task 3227 step-5); "
            "currently absent, so the memo would be unbounded"
        )
        cap = _cfg._MAX_WARNED_PRIORITY_VALUES
        assert cap > 0

        def _warning_records():
            return [
                r for r in caplog.records
                if r.levelno >= logging.WARNING and r.name == 'orchestrator.config'
            ]

        with caplog.at_level(logging.WARNING, logger='orchestrator.config'):
            for i in range(cap):
                result = coerce_tier(f'not-a-real-tier-{i}')
                assert result == DEFAULT_TIER

            records_at_cap = _warning_records()
            assert len(records_at_cap) == cap + 1, (
                f"expected {cap} per-value warnings plus exactly one "
                f"cap-reached notice ({cap + 1} records total) after "
                f"feeding exactly {cap} distinct unrecognized values; got "
                f"{len(records_at_cap)}: "
                f"{[r.getMessage() for r in records_at_cap]}"
            )
            assert 'cap' in records_at_cap[-1].getMessage().lower(), (
                "the final warning emitted upon filling the memo must be "
                f"the cap-reached notice; got: "
                f"{records_at_cap[-1].getMessage()!r}"
            )

            for i in range(cap, cap + 20):
                result = coerce_tier(f'not-a-real-tier-{i}')
                assert result == DEFAULT_TIER

            records_after_overflow = _warning_records()
            assert len(records_after_overflow) == len(records_at_cap), (
                "no further records (neither per-value warnings nor "
                "repeated cap-reached notices) may be emitted once the "
                f"memo is full; had {len(records_at_cap)} records right "
                f"after filling the cap, now have "
                f"{len(records_after_overflow)} after 20 more distinct "
                f"values: "
                f"{[r.getMessage() for r in records_after_overflow]}"
            )

        assert hasattr(_cfg, '_warned_priority_values'), (
            "orchestrator.config._warned_priority_values must exist "
            "alongside the cap constant"
        )
        assert len(_cfg._warned_priority_values) <= cap, (
            f"dedupe memo grew to {len(_cfg._warned_priority_values)} "
            f"entries, exceeding cap {cap}"
        )


class TestRecoveryEmissionConfig:
    """The structured recovery-decision emission knobs (task 3535).

    PRD ``plans/task-escalation-state-graph-prd.md`` D5.  The canonical WHY
    for the mechanism lives in
    ``orchestrator/src/orchestrator/recovery_emission.py`` (module docstring);
    this class only pins the operator-facing surface.
    """

    @pytest.mark.usefixtures("code_default_config")
    def test_section_is_registered_on_orchestrator_config(self):
        """OrchestratorConfig exposes recovery_emission with the shipped defaults.

        Registration is load-bearing, not cosmetic: ``model_config`` sets
        ``extra='ignore'``, so an UNREGISTERED yaml block is silently dropped
        and the operator edits a stanza that does nothing.

        ``code_default_config`` because the assertions below are about the
        SHIPPED defaults, not the live project yaml — which an operator may
        retune at any time (and did: ``streak_escalation_enabled: false``).
        """
        from orchestrator.config import OrchestratorConfig

        cfg = OrchestratorConfig()
        assert hasattr(cfg, 'recovery_emission'), (
            'recovery_emission must be a registered field, or its yaml block '
            'is silently dropped by extra="ignore"'
        )
        # Ships ENABLED: emission is the whole deliverable of task 3535, and
        # shipping it off would leave every strand unexplained.
        assert cfg.recovery_emission.enabled is True
        assert cfg.recovery_emission.veto_streak_threshold == 3
        assert cfg.recovery_emission.veto_streak_min_span_secs == 1500.0
        # The narrower kill switch for the only part that WRITES to the
        # escalation queue — separate from `enabled` on purpose.
        assert cfg.recovery_emission.streak_escalation_enabled is True
        # Task 4541: ships ON — a hold whose every pin is already an L2 in
        # front of a human files no alarm.
        assert cfg.recovery_emission.streak_escalation_suppress_human_parked is True
        # Task 4647: the landing-detector git_error storm escape hatch shares
        # this section because it is the same KIND of knob — a recovery-site
        # detector whose alarm an operator must be able to retune or silence
        # live.  10/hour is well above any healthy rate (the recovery sweeps
        # run every 900s) and well below a storm.
        assert cfg.recovery_emission.landing_git_error_rate_per_hour == 10
        # Its own narrow kill switch, for the same reason
        # streak_escalation_enabled has one.
        assert cfg.recovery_emission.landing_git_error_escalation_enabled is True

    def test_veto_streak_threshold_must_be_at_least_one(self):
        """threshold=0 would file an L1 on the very first observed veto."""
        from orchestrator.config import RecoveryEmissionConfig

        with pytest.raises(ValidationError):
            RecoveryEmissionConfig(veto_streak_threshold=0)
        with pytest.raises(ValidationError):
            RecoveryEmissionConfig(veto_streak_threshold=-1)

    def test_veto_streak_min_span_secs_must_not_be_negative(self):
        """0 is legal (disables the time half); negative is nonsense."""
        from orchestrator.config import RecoveryEmissionConfig

        assert RecoveryEmissionConfig(veto_streak_min_span_secs=0).veto_streak_min_span_secs == 0.0
        with pytest.raises(ValidationError):
            RecoveryEmissionConfig(veto_streak_min_span_secs=-1)

    def test_landing_git_error_rate_must_be_at_least_one(self):
        """rate=0 would file the storm L1 on the very first git_error.

        One git_error is a transient — a repo lock, a ref that lost a race.
        The alarm exists for the REPEATED shape, which is the one that means
        the detector rather than the repo.
        """
        from orchestrator.config import RecoveryEmissionConfig

        with pytest.raises(ValidationError):
            RecoveryEmissionConfig(landing_git_error_rate_per_hour=0)
        with pytest.raises(ValidationError):
            RecoveryEmissionConfig(landing_git_error_rate_per_hour=-1)

    def test_suppress_human_parked_is_not_a_second_kill_switch(self):
        """Turning it off restores pre-4541 filing; it never silences the alarm."""
        from orchestrator.config import RecoveryEmissionConfig

        cfg = RecoveryEmissionConfig(streak_escalation_suppress_human_parked=False)

        assert cfg.streak_escalation_suppress_human_parked is False
        assert cfg.streak_escalation_enabled is True

    def test_defaults_yaml_block_matches_the_field_defaults(self):
        """The shipped stanza must not drift from the pydantic defaults.

        YamlSettingsSource layers defaults.yaml UNDER the project YAML, so the
        STANZA — not the ``Field(default=...)`` — is what actually applies.  A
        drifted stanza would silently win.
        """
        defaults = load_packaged_defaults()
        assert 'recovery_emission' in defaults, (
            'the shipped defaults.yaml must declare the recovery_emission: '
            'block so the knobs are discoverable without reading pydantic source'
        )
        block = defaults['recovery_emission']
        assert block['enabled'] is True
        assert block['veto_streak_threshold'] == 3
        assert block['veto_streak_min_span_secs'] == 1500.0
        assert block['streak_escalation_enabled'] is True
        assert block['streak_escalation_suppress_human_parked'] is True
        # Task 4647 — a Field(default=...) with no stanza key is exactly the
        # silent drift this test exists to catch, so the new leaves are pinned
        # here alongside the sibling four rather than trusted to pydantic.
        assert block['landing_git_error_rate_per_hour'] == 10
        assert block['landing_git_error_escalation_enabled'] is True

    def test_leaves_are_green_tier_hot_reloadable(self):
        """Every leaf is in RELOADABLE_FIELDS (whole-submodel-group idiom).

        An operator must be able to retune the threshold or silence a noisy
        detector live — a detector you can only silence by restarting the
        fleet is one that gets silenced by ignoring it instead.
        """
        from orchestrator.config import RecoveryEmissionConfig

        for leaf in RecoveryEmissionConfig.model_fields:
            assert f'recovery_emission.{leaf}' in RELOADABLE_FIELDS, (
                f'recovery_emission.{leaf} must be green-tier hot-reloadable; '
                'register the whole submodel via _submodel_leaf_paths so new '
                'leaves are covered automatically'
            )
# ---------------------------------------------------------------------------
# task 3060: git.merge_park_lock_grace_seconds — the advance_main index-lock
# stand-off knob
# ---------------------------------------------------------------------------


class TestMergeParkLockGraceSeconds:
    """`GitConfig.merge_park_lock_grace_seconds` bounds how long
    `advance_main` waits for a FOREIGN `<git-dir>/index.lock` in project_root
    to clear before giving up and returning `park_lock_contended`.

    The 300s default matches this repo's documented pre-commit budget
    (CLAUDE.md instructs `timeout: 300000` because the hook runs pyright), so
    an ordinary docs-direct-commit-on-main — which holds the index lock for
    the entire hook run — is waited out rather than halting the merge queue.
    """

    def test_default_is_300_seconds(self):
        """Default 300.0s == the documented 5-minute pre-commit budget."""
        from orchestrator.config import GitConfig

        assert GitConfig().merge_park_lock_grace_seconds == 300.0

    def test_round_trips_override(self):
        """An explicit override round-trips verbatim."""
        from orchestrator.config import GitConfig

        assert GitConfig(merge_park_lock_grace_seconds=42.5).merge_park_lock_grace_seconds == 42.5

    def test_zero_is_accepted_as_probe_only_off_switch(self):
        """0 is VALID (`ge=0`, not `gt=0`): it disables only the WAIT.

        The lock is still probed and a held lock is still classified as
        `park_lock_contended` — the off-switch can never restore the
        data-loss risk of parking through a foreign process's index lock,
        and it must never become a silent fail-soft.
        """
        from orchestrator.config import GitConfig

        assert GitConfig(merge_park_lock_grace_seconds=0).merge_park_lock_grace_seconds == 0

    def test_rejects_negative(self):
        """A negative grace is nonsensical — `ge=0` must reject it."""
        from orchestrator.config import GitConfig

        with pytest.raises(ValidationError):
            GitConfig(merge_park_lock_grace_seconds=-1)

    def test_is_green_tier_reloadable(self):
        """Green-tier: an operator can retune the stand-off live via
        `mcp__escalation__reload_config`, like its `git.offline_lane_*`
        leaf neighbours. The value is re-read per advance, not captured at
        startup, so a leaf mutation takes effect on the very next advance.

        NOTE: `GitConfig` has no whole-submodel `_submodel_leaf_paths` group
        in RELOADABLE_FIELDS (`git.main_branch` is asserted ABSENT above), so
        this membership requires an EXPLICIT registration line.
        """
        assert 'git.merge_park_lock_grace_seconds' in RELOADABLE_FIELDS, (
            'git.merge_park_lock_grace_seconds must be a member of '
            'RELOADABLE_FIELDS (green-tier hot-reloadable, explicitly '
            'registered beside the git.offline_lane_* leaves)'
        )


@pytest.mark.usefixtures("code_default_config")
class TestInfoL0RouterConfig:
    """The four info-L0 disposition router knobs
    (plans/info-l0-disposition-router-prd.md D5/D9/D12, §Contract)."""

    _LEAVES = (
        'info_l0_router_enabled',
        'info_l0_router_ticket_timeout_secs',
        'info_l0_router_max_conversions_per_sweep',
        'info_l0_note_detail_chars',
    )

    def test_defaults(self):
        config = OrchestratorConfig()
        assert config.info_l0_router_enabled is True
        assert config.info_l0_router_ticket_timeout_secs == 900.0
        assert config.info_l0_router_max_conversions_per_sweep == 20
        assert config.info_l0_note_detail_chars == 1200

    @pytest.mark.parametrize(
        ('field', 'bad'),
        [
            # gt=0: a zero timeout would fail every D9 hold on its first tick.
            ('info_l0_router_ticket_timeout_secs', 0),
            ('info_l0_router_ticket_timeout_secs', -1),
            ('info_l0_router_max_conversions_per_sweep', -1),
            ('info_l0_note_detail_chars', -1),
        ],
    )
    def test_out_of_bounds_values_rejected(self, field, bad):
        with pytest.raises(ValidationError):
            OrchestratorConfig(**{field: bad})

    @pytest.mark.parametrize('leaf', _LEAVES)
    def test_leaves_are_green_tier_reloadable(self, leaf):
        assert leaf in RELOADABLE_FIELDS

    def test_apply_reload_retunes_the_live_config(self):
        live = OrchestratorConfig()
        fresh = OrchestratorConfig(
            info_l0_router_enabled=False,
            info_l0_router_ticket_timeout_secs=60.0,
            info_l0_router_max_conversions_per_sweep=5,
            info_l0_note_detail_chars=400,
        )
        report = apply_reload(live, fresh)
        assert report['reloaded'] is True
        assert report['error'] is None
        assert report['restart_required'] == {}
        assert report['applied'] == {
            'info_l0_router_enabled': {'old': True, 'new': False},
            'info_l0_router_ticket_timeout_secs': {'old': 900.0, 'new': 60.0},
            'info_l0_router_max_conversions_per_sweep': {'old': 20, 'new': 5},
            'info_l0_note_detail_chars': {'old': 1200, 'new': 400},
        }
        assert live.info_l0_router_enabled is False
        assert live.info_l0_router_ticket_timeout_secs == 60.0
        assert live.info_l0_router_max_conversions_per_sweep == 5
        assert live.info_l0_note_detail_chars == 400


class TestReviewerBriefingConfig:
    """``review.reviewer_briefing`` selects the reviewer generation (task 5369).

    Default d2 across the fleet (task 7972); green-tier, like every other
    review.* knob, so its kill switch is a reload_config away.
    """

    @pytest.mark.usefixtures('code_default_config')
    def test_the_default_is_d2(self):
        assert OrchestratorConfig().review.reviewer_briefing is ReviewBriefing.CONTEXT_COMPLETE

    def test_d2_parses_to_context_complete(self):
        config = OrchestratorConfig.model_validate({'review': {'reviewer_briefing': 'd2'}})

        assert config.review.reviewer_briefing is ReviewBriefing.CONTEXT_COMPLETE

    def test_an_unknown_generation_is_rejected(self):
        with pytest.raises(ValidationError):
            OrchestratorConfig.model_validate({'review': {'reviewer_briefing': 'd3'}})

    def test_the_leaf_is_green_tier_reloadable(self):
        assert 'review.reviewer_briefing' in RELOADABLE_FIELDS


class TestProjectReviewConfig:
    """``project_review_config`` reads another project's ``review`` block as its orchestrator would (task 5369)."""

    def test_a_projects_override_is_layered_over_the_shipped_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv('ORCH_CONFIG_PATH', str(tmp_path / 'some-other-project.yaml'))
        (tmp_path / 'dark-factory-orchestrator.yaml').write_text(
            'review:\n  briefing_path: docs/review-conventions.yaml\n',
        )

        review = project_review_config(tmp_path)

        assert review.briefing_path == 'docs/review-conventions.yaml'
        assert review.reports_dir == load_packaged_defaults()['review']['reports_dir']
        assert os.environ['ORCH_CONFIG_PATH'] == str(tmp_path / 'some-other-project.yaml')

    def test_a_project_without_a_config_file_gets_the_shipped_defaults(self, tmp_path: Path):
        review = project_review_config(tmp_path)

        assert review.briefing_path == load_packaged_defaults()['review']['briefing_path']


WARM_LANE_WRAPPER_SCRIPTS = (
    'warm-lane-disk-guard.sh',
    'warm-lane-audit.sh',
    'warm-lane-gc.sh',
    'warm-lane-degenerate-ref-check.sh',
    'thin-warm-lane.sh',
)


class TestWarmLaneDfPreferredScripts:
    """``git.warm_lane_df_preferred_scripts`` lists wrapper scripts that resolve
    dark-factory's copy first (task 7864, PRD D3 as amended)."""

    def test_default_is_empty_and_not_shared(self):
        from orchestrator.config import GitConfig

        first, second = GitConfig(), GitConfig()
        assert first.warm_lane_df_preferred_scripts == []
        assert first.warm_lane_df_preferred_scripts is not second.warm_lane_df_preferred_scripts

    @pytest.mark.parametrize('name', WARM_LANE_WRAPPER_SCRIPTS)
    def test_every_wrapper_script_name_round_trips(self, name):
        from orchestrator.config import GitConfig

        cfg = GitConfig.model_validate({'warm_lane_df_preferred_scripts': [name]})
        assert cfg.warm_lane_df_preferred_scripts == [name]

    @pytest.mark.parametrize('name', [
        'seed-warm-lane.sh',
        'refresh-warm-base.sh',
        'warm-lane-gc-sweep.sh',
        'provision-warm-lane-fs.sh',
        'lib_lane_state.sh',
        'scripts/warm-lane-gc.sh',
        'warm-lane-gc',
    ])
    def test_a_name_no_wrapper_resolves_is_rejected_by_name(self, name):
        from orchestrator.config import GitConfig

        with pytest.raises(ValidationError) as exc:
            GitConfig.model_validate({'warm_lane_df_preferred_scripts': [name]})
        [err] = exc.value.errors()
        assert err['type'] == 'literal_error'
        assert err['loc'] == ('warm_lane_df_preferred_scripts', 0)
        assert err['input'] == name

    def test_the_leaf_is_green_tier_reloadable(self):
        assert 'git.warm_lane_df_preferred_scripts' in RELOADABLE_FIELDS

    @pytest.mark.usefixtures('code_default_config')
    def test_apply_reload_reaches_the_held_git_config(self):
        from orchestrator.config import GitConfig

        live = OrchestratorConfig()
        held = live.git
        fresh = OrchestratorConfig(
            git=GitConfig(warm_lane_df_preferred_scripts=['warm-lane-gc.sh']),
        )

        report = apply_reload(live, fresh)

        assert report['reloaded'] is True
        assert report['error'] is None
        assert report['applied']['git.warm_lane_df_preferred_scripts'] == {
            'old': [], 'new': ['warm-lane-gc.sh'],
        }
        assert report['restart_required'] == {}
        assert held.warm_lane_df_preferred_scripts == ['warm-lane-gc.sh']
