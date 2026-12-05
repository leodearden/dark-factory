"""The ``flake_ledger`` submodel: defaults, validation and hot-reload.

Task 3792; plans/flake-ledger-prd.md §5.6 and §10. The submodel holds the
ledger-health sweep's kill switch, cadence and thresholds, and every leaf is
read per sweep tick, so every leaf must be green-tier reloadable.

Configs come from the ``code_default_config`` fixture or an explicit kwarg, so
the shipped dark-factory-orchestrator.yaml never leaks into a default assertion.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from _packaged_defaults import load_packaged_defaults
from pydantic import ValidationError

from orchestrator.config import (
    RELOADABLE_FIELDS,
    FlakeLedgerConfig,
    OrchestratorConfig,
    apply_reload,
    load_config,
)

_PRD_DEFAULTS = {
    'enabled': True,
    'debt_age_escalate_days': 3,
    'gate_blind_rate_threshold': 0.25,
    'gate_blind_min_observations': 8,
    'gate_blind_window_hours': 168,
    'systemic_distinct_tests': 4,
    'systemic_window_minutes': 60,
    'health_sweep_interval_secs': 900.0,
}


@pytest.mark.usefixtures('code_default_config')
class TestDefaults:
    def test_model_carries_the_prd_section_10_values(self):
        assert FlakeLedgerConfig().model_dump() == _PRD_DEFAULTS

    def test_code_default_config_carries_the_submodel(self):
        assert OrchestratorConfig().flake_ledger == FlakeLedgerConfig()

    def test_defaults_yaml_block_round_trips(self):
        defaults = load_packaged_defaults()
        assert 'flake_ledger' in defaults
        assert defaults['flake_ledger'] == FlakeLedgerConfig().model_dump()


class TestValidation:
    @pytest.mark.parametrize(
        ('leaf', 'bad_value'),
        [
            ('debt_age_escalate_days', 0),
            ('gate_blind_rate_threshold', 0),
            ('gate_blind_rate_threshold', 1.5),
            ('gate_blind_min_observations', 0),
            ('gate_blind_window_hours', 0),
            ('systemic_distinct_tests', 1),
            ('systemic_window_minutes', 0),
            ('health_sweep_interval_secs', 0),
        ],
    )
    def test_out_of_bounds_leaf_is_rejected_by_name(self, leaf, bad_value):
        with pytest.raises(ValidationError) as excinfo:
            FlakeLedgerConfig(**{leaf: bad_value})
        assert leaf in str(excinfo.value)

    @pytest.mark.usefixtures('code_default_config')
    def test_rejected_at_load_from_a_project_yaml(self, tmp_path: Path):
        project_cfg = tmp_path / 'orchestrator.yaml'
        project_cfg.write_text(yaml.dump({'flake_ledger': {'systemic_distinct_tests': 1}}))
        with pytest.raises(ValidationError) as excinfo:
            load_config(project_cfg)
        assert 'systemic_distinct_tests' in str(excinfo.value)


class TestReload:
    @pytest.mark.parametrize('leaf', sorted(FlakeLedgerConfig.model_fields))
    def test_every_leaf_is_green_tier(self, leaf):
        assert f'flake_ledger.{leaf}' in RELOADABLE_FIELDS

    @pytest.mark.usefixtures('code_default_config')
    def test_thresholds_and_interval_apply_in_place_through_a_yaml_reload(self, tmp_path: Path):
        live = OrchestratorConfig(project_root=tmp_path)
        submodel = live.flake_ledger
        retuned = {
            'debt_age_escalate_days': 4,
            'gate_blind_rate_threshold': 0.4,
            'systemic_distinct_tests': 6,
            'health_sweep_interval_secs': 300,
        }
        project_cfg = tmp_path / 'orchestrator.yaml'
        project_cfg.write_text(yaml.dump({'flake_ledger': retuned}))

        result = apply_reload(live, load_config(project_cfg))

        assert result['reloaded'] is True
        for leaf in retuned:
            assert f'flake_ledger.{leaf}' in result['applied']
            assert f'flake_ledger.{leaf}' not in result['restart_required']
        assert live.flake_ledger is submodel
        assert submodel.debt_age_escalate_days == 4
        assert submodel.gate_blind_rate_threshold == 0.4
        assert submodel.systemic_distinct_tests == 6
        assert submodel.health_sweep_interval_secs == 300.0
