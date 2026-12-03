"""``curator.pack_sweep``: the packing sweep's config, plans/followup-packing-sweep-prd.md §4.3."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from shared.testing_own_time import run_on_own_time

from fused_memory.config.reload import RELOADABLE_FIELDS, apply_reload
from fused_memory.config.schema import FusedMemoryConfig, PackSweepConfig
from fused_memory.pack_bounds import PACK_MAX_ITEMS, PACK_MAX_UNION_KEYS

pytestmark = pytest.mark.medium

SHIPPED_CONFIG_YAML = Path(__file__).resolve().parent.parent / 'config' / 'config.yaml'


@pytest.fixture(autouse=True)
def _pin_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin CONFIG_PATH at a missing file so ``FusedMemoryConfig()`` is the schema's defaults."""
    monkeypatch.setenv('CONFIG_PATH', str(tmp_path / 'missing.yaml'))


def test_the_defaults_leave_the_sweep_off_and_the_bounds_at_the_generator_constants() -> None:
    sweep = FusedMemoryConfig().curator.pack_sweep

    assert sweep.model_dump() == {
        'mode': 'off',
        'interval_seconds': 86400.0,
        'max_pack_items': PACK_MAX_ITEMS,
        'max_union_keys': PACK_MAX_UNION_KEYS,
        'max_packs_per_run': 10,
        'max_judge_calls_per_run': 25,
        'write_failure_streak': 3,
    }


@pytest.mark.parametrize(
    ('field', 'bound'),
    [('max_pack_items', PACK_MAX_ITEMS), ('max_union_keys', PACK_MAX_UNION_KEYS)],
)
def test_config_may_tighten_a_generator_bound_but_never_loosen_it(field: str, bound: int) -> None:
    with pytest.raises(ValidationError, match=rf'{field}[\s\S]*less than or equal to {bound}'):
        PackSweepConfig.model_validate({field: bound + 1})

    assert getattr(PackSweepConfig.model_validate({field: bound - 1}), field) == bound - 1


@pytest.mark.parametrize(
    'overrides',
    [
        {'mode': 'sometimes'},
        {'interval_seconds': 0},
        {'max_pack_items': 0},
        {'max_union_keys': 0},
        {'write_failure_streak': 0},
        {'max_packs_per_run': -1},
        {'max_judge_calls_per_run': -1},
    ],
)
def test_an_out_of_range_leaf_is_refused_naming_it(overrides: dict[str, Any]) -> None:
    (field,) = overrides
    with pytest.raises(ValidationError, match=field):
        PackSweepConfig.model_validate(overrides)


@pytest.mark.parametrize('field', ['max_judge_calls_per_run', 'max_packs_per_run'])
def test_a_zero_per_run_cap_is_a_narrow_off_switch(field: str) -> None:
    assert getattr(PackSweepConfig.model_validate({field: 0}), field) == 0


def test_the_shipped_config_runs_the_sweep_in_observe_at_the_generator_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert SHIPPED_CONFIG_YAML.is_file(), f'expected config.yaml at {SHIPPED_CONFIG_YAML}'
    monkeypatch.setenv('CONFIG_PATH', str(SHIPPED_CONFIG_YAML))

    sweep = FusedMemoryConfig().curator.pack_sweep

    assert sweep.mode == 'observe'
    assert (sweep.max_pack_items, sweep.max_union_keys) == (PACK_MAX_ITEMS, PACK_MAX_UNION_KEYS)


def test_every_pack_sweep_leaf_is_hot_reloadable() -> None:
    leaves = {f'curator.pack_sweep.{name}' for name in PackSweepConfig.model_fields}

    assert leaves <= RELOADABLE_FIELDS


def test_a_reload_applies_the_mode_and_the_interval_with_no_restart() -> None:
    live = FusedMemoryConfig()
    fresh = FusedMemoryConfig()
    object.__setattr__(fresh.curator.pack_sweep, 'mode', 'observe')
    object.__setattr__(fresh.curator.pack_sweep, 'interval_seconds', 3600.0)

    report = apply_reload(live, fresh)

    assert report['applied'] == {
        'curator.pack_sweep.mode': {'old': 'off', 'new': 'observe'},
        'curator.pack_sweep.interval_seconds': {'old': 86400.0, 'new': 3600.0},
    }
    assert report['restart_required'] == {}


_IMPORT_PROBE_BUDGET_S = 120.0


def test_the_config_schema_loads_no_middleware_for_the_pack_bounds() -> None:
    probe = (
        'import sys, fused_memory.config.schema; '
        'print(sorted(m for m in sys.modules if m.startswith("fused_memory.middleware")))'
    )

    loaded = run_on_own_time([sys.executable, '-c', probe], budget=_IMPORT_PROBE_BUDGET_S)

    assert (loaded.returncode, loaded.stdout.strip()) == (0, '[]'), loaded.stderr
