"""The promote-by-need knobs on GitConfig (task 6696 ruling 2): defaults, bounds, packaged mirror, green tier."""

from __future__ import annotations

import pytest
from _packaged_defaults import load_packaged_defaults
from pydantic import ValidationError

from orchestrator.config import RELOADABLE_FIELDS, GitConfig, OrchestratorConfig

_CARGO_BUILD_INPUTS = {
    'Cargo.lock', 'rust-toolchain.toml', 'rust-toolchain', '.cargo/config.toml', '.cargo/config',
}


class TestWarmBasePromoteDefaults:
    def test_the_base_may_trail_main_by_fifty_landings(self) -> None:
        assert GitConfig().warm_base_promote_max_landings_behind == 50

    def test_cargo_build_inputs_promote_at_once(self) -> None:
        assert _CARGO_BUILD_INPUTS.issubset(GitConfig().warm_base_promote_on_change_paths)

    @pytest.mark.usefixtures('code_default_config')
    def test_the_orchestrator_config_carries_the_same_defaults(self) -> None:
        git = OrchestratorConfig().git
        assert git.warm_base_promote_max_landings_behind == 50
        assert _CARGO_BUILD_INPUTS.issubset(git.warm_base_promote_on_change_paths)


class TestWarmBasePromoteBounds:
    def test_a_negative_lag_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            GitConfig(warm_base_promote_max_landings_behind=-1)

    def test_zero_promotes_after_every_eligible_landing(self) -> None:
        assert GitConfig(warm_base_promote_max_landings_behind=0).warm_base_promote_max_landings_behind == 0


class TestPackagedDefaultsMirror:
    def test_defaults_yaml_matches_the_code_defaults(self) -> None:
        git = load_packaged_defaults()['git']
        assert git['warm_base_promote_max_landings_behind'] == GitConfig().warm_base_promote_max_landings_behind
        assert git['warm_base_promote_on_change_paths'] == GitConfig().warm_base_promote_on_change_paths


class TestWarmBasePromoteReloadTier:
    @pytest.mark.parametrize(
        'field', ['git.warm_base_promote_max_landings_behind', 'git.warm_base_promote_on_change_paths'],
    )
    def test_the_knob_is_green_tier(self, field: str) -> None:
        assert field in RELOADABLE_FIELDS
