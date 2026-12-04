"""A task-role legacy main probe re-runs only the modules red in the failing verify (task 12047).

``verify.verify_failure_is_preexisting_on_main`` runs its real
``run_scoped_verification`` in the probe worktree; ``MainProbeHarness``
supplies only the probe worktree and the main SHA, and ``run_verification`` is
a main-side recorder answering per module.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest
from _main_probe_doubles import PROBE_MODULES, MainProbeHarness
from _verify_artifact_fixtures import ARTIFACT_MODULES, ARTIFACT_ORCH_MC, SPAWN_SH, registry_config

from orchestrator import verify
from orchestrator.config import ModuleConfig, OrchestratorConfig
from orchestrator.verify import VerifyResult
from orchestrator.verify_evidence import VerifyUnit, module_leg_unit
from orchestrator.verify_runner import result_from_dict, result_to_dict

MAIN_SHA = 'feedface' * 5
A, B = PROBE_MODULES['A'], PROBE_MODULES['B']
TASK_FILES = ['A/tests/test_a.py', 'B/tests/test_b.py']
A_HINT = 'FAILED A/tests/test_a.py::test_x - AssertionError'


@dataclass(frozen=True)
class _Red:
    category: str
    cause_hint: str


A_RED = _Red('test_failure', A_HINT)
B_RED_OTHERWISE = _Red('lint_failure', 'B/src/b.py:1:1: F401 unused import')


class _MainSide:
    """Stands in for ``verify.run_verification`` on main: *red* maps a prefix to its failure."""

    def __init__(self, red: dict[str, _Red]) -> None:
        self.red = red
        self.prefixes: list[str] = []

    async def run_verification(self, worktree, config, module_config=None, **kwargs) -> VerifyResult:
        assert module_config is not None
        prefix = module_config.prefix
        self.prefixes.append(prefix)
        failure = self.red.get(prefix)
        if failure is None:
            return VerifyResult(
                passed=True, test_output='', lint_output='', type_output='', summary='All checks passed',
                category='passed', units=(module_leg_unit(prefix, 'test', 0),),
            )
        return VerifyResult(
            passed=False, test_output='', lint_output='', type_output='', summary='Failures: tests failed',
            category=failure.category, cause_hint=failure.cause_hint,
            units=(module_leg_unit(prefix, 'test', 1),),
        )


@pytest.fixture(autouse=True)
def _fresh_probe_caches() -> Iterator[None]:
    verify.clear_main_probe_caches()
    yield
    verify.clear_main_probe_caches()


@pytest.fixture
def config(tmp_path: Path) -> OrchestratorConfig:
    return registry_config([A, B], project_root=tmp_path, verify_admission_enabled=False)


def _harness_with_files(config: OrchestratorConfig, probe: Path, task_files: list[str]) -> MainProbeHarness:
    harness = MainProbeHarness(config, MAIN_SHA, probe)
    for task_file in task_files:
        path = probe / task_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('def test_x():\n    pass\n')
    return harness


@pytest.fixture
def harness(config: OrchestratorConfig, tmp_path: Path) -> MainProbeHarness:
    return _harness_with_files(config, tmp_path / 'probe', TASK_FILES)


def _failing(units: tuple[VerifyUnit, ...] | None, cause_hint: str = A_HINT) -> VerifyResult:
    return VerifyResult(
        passed=False, test_output='', lint_output='', type_output='', summary='Failures: tests failed',
        category='test_failure', cause_hint=cause_hint, units=units,
    )


A_RED_B_GREEN = (module_leg_unit('A', 'test', 1), module_leg_unit('B', 'test', 0))


def _probe(
    config: OrchestratorConfig,
    harness: MainProbeHarness,
    failing: VerifyResult,
    main_side: _MainSide,
    role: Literal['merge', 'task'] = 'task',
    module_configs: list[ModuleConfig] | None = None,
    task_files: list[str] | None = None,
) -> tuple[bool, str]:
    with patch.object(verify, 'run_verification', side_effect=main_side.run_verification):
        return asyncio.run(verify.verify_failure_is_preexisting_on_main(
            config.project_root, config, module_configs or [A, B], task_files or TASK_FILES, failing,
            harness.git_ops, role=role,
        ))


def test_only_the_modules_red_in_the_failing_verify_are_probed(config, harness):
    main_side = _MainSide({'A': A_RED})

    verdict = _probe(config, harness, _failing(A_RED_B_GREEN), main_side)

    assert verdict == (True, MAIN_SHA)
    assert set(main_side.prefixes) == {'A'}


def test_a_failing_verify_without_units_probes_the_full_scoped_plan(config, harness):
    main_side = _MainSide({'A': A_RED})

    _probe(config, harness, _failing(None), main_side)

    assert set(main_side.prefixes) == {'A', 'B'}


def test_units_arriving_over_the_wire_still_narrow_the_probe(config, harness):
    remote = result_from_dict(json.loads(json.dumps(result_to_dict(_failing(A_RED_B_GREEN)))))
    main_side = _MainSide({'A': A_RED})

    _probe(config, harness, remote, main_side)

    assert set(main_side.prefixes) == {'A'}


def test_a_red_module_outside_every_candidate_probes_the_full_scoped_plan(config, harness, caplog):
    main_side = _MainSide({'A': A_RED})

    with caplog.at_level(logging.INFO, logger=verify.logger.name):
        _probe(config, harness, _failing((*A_RED_B_GREEN, module_leg_unit('C', 'test', 1))), main_side)

    assert set(main_side.prefixes) == {'A', 'B'}
    assert 'module:C:test' in caplog.text


def test_a_failing_verify_with_no_red_module_leg_probes_the_full_scoped_plan(config, harness, caplog):
    main_side = _MainSide({'A': A_RED})
    all_green = (module_leg_unit('A', 'test', 0), module_leg_unit('B', 'test', 0))

    with caplog.at_level(logging.INFO, logger=verify.logger.name):
        _probe(config, harness, _failing(all_green), main_side)

    assert set(main_side.prefixes) == {'A', 'B'}
    assert 'no red module leg' in caplog.text


def test_a_red_module_the_plan_demands_from_the_registry_is_probed_alone(tmp_path):
    """'scripts' is in the registry but not the task's modules; the touched spawn script demands it."""
    config = registry_config(ARTIFACT_MODULES, project_root=tmp_path, verify_admission_enabled=False)
    task_files = ['orchestrator/src/mod.py', SPAWN_SH]
    harness = _harness_with_files(config, tmp_path / 'probe', task_files)
    scripts_hint = 'FAILED scripts/tests/test_legibility_inventory.py::test_x - AssertionError'
    failing = _failing(
        (
            module_leg_unit('orchestrator', 'test', 0),
            module_leg_unit('scripts', 'test', 1),
            module_leg_unit('tests/scripts', 'test', 0),
        ),
        cause_hint=scripts_hint,
    )
    main_side = _MainSide({'scripts': _Red('test_failure', scripts_hint)})

    verdict = _probe(
        config, harness, failing, main_side, module_configs=[ARTIFACT_ORCH_MC], task_files=task_files,
    )

    assert verdict == (True, MAIN_SHA)
    assert set(main_side.prefixes) == {'scripts'}


def test_a_module_green_in_the_failing_verify_never_enters_mains_signature(config, harness):
    main_side = _MainSide({'A': A_RED, 'B': B_RED_OTHERWISE})

    verdict = _probe(config, harness, _failing(A_RED_B_GREEN), main_side)

    assert verdict == (True, MAIN_SHA)
    assert 'B' not in main_side.prefixes


def test_a_merge_role_probe_keeps_its_full_breadth(config, harness):
    main_side = _MainSide({'A': A_RED})

    _probe(config, harness, _failing(A_RED_B_GREEN), main_side, role='merge')

    assert set(main_side.prefixes) == {'A', 'B'}
