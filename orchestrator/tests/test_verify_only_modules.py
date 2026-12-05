"""``run_scoped_verification(only_modules=...)`` runs only the named executed modules (task 12047).

The real scoping runs over the full module set; only ``run_verification``, the
per-module execution, is a recorder. Each kept module must run exactly as the
unrestricted plan would have run it.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest
from _main_probe_doubles import PROBE_MODULES
from _verify_artifact_fixtures import registry_config

from orchestrator import verify
from orchestrator.config import ModuleConfig, OrchestratorConfig
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.medium

A, B = PROBE_MODULES['A'], PROBE_MODULES['B']
BOTH_TEST_FILES = ['A/tests/test_a.py', 'B/tests/test_b.py']


class _Recorder:
    """Stands in for ``verify.run_verification``: records each module it is handed."""

    def __init__(self) -> None:
        self.runs: list[ModuleConfig] = []

    async def run_verification(self, worktree, config, module_config=None, **kwargs) -> VerifyResult:
        assert module_config is not None
        self.runs.append(module_config)
        return VerifyResult(
            passed=True, test_output='', lint_output='', type_output='', summary=f'{module_config.prefix} ran',
        )

    def prefixes(self) -> set[str]:
        return {mc.prefix for mc in self.runs}

    def run_of(self, prefix: str) -> tuple[str | None, str | None, str | None]:
        (mc,) = [mc for mc in self.runs if mc.prefix == prefix]
        return mc.test_command, mc.lint_command, mc.type_check_command


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    for prefix in ('A', 'B'):
        test_file = tmp_path / prefix / 'tests' / f'test_{prefix.lower()}.py'
        test_file.parent.mkdir(parents=True)
        test_file.write_text('def test_x():\n    pass\n')
    (tmp_path / 'conftest.py').write_text('')
    return tmp_path


@pytest.fixture
def config(tmp_path: Path) -> OrchestratorConfig:
    return registry_config([A, B], project_root=tmp_path, verify_admission_enabled=False)


def _verify(
    worktree: Path,
    config: OrchestratorConfig,
    task_files: list[str] | None,
    only_modules: frozenset[str] | None,
    role: Literal['merge', 'task'] = 'task',
) -> tuple[_Recorder, VerifyResult]:
    recorder = _Recorder()
    with patch.object(verify, 'run_verification', side_effect=recorder.run_verification):
        result = asyncio.run(verify.run_scoped_verification(
            worktree, config, [A, B], task_files=task_files, max_retries=0, role=role,
            only_modules=only_modules,
        ))
    return recorder, result


def _plan_runs_of(result: VerifyResult, prefix: str) -> list[dict]:
    assert result.plan is not None
    return [run for run in result.plan['runs'] if run['module_prefix'] == prefix]


class TestFileScoped:
    def test_unrestricted_runs_both_modules(self, worktree, config):
        recorder, _ = _verify(worktree, config, BOTH_TEST_FILES, None)

        assert recorder.prefixes() == {'A', 'B'}

    def test_only_the_named_module_runs_scoped_as_the_full_plan_scopes_it(self, worktree, config):
        full, _ = _verify(worktree, config, BOTH_TEST_FILES, None)
        cut, _ = _verify(worktree, config, BOTH_TEST_FILES, frozenset({'A'}))

        assert cut.prefixes() == {'A'}
        assert cut.run_of('A') == full.run_of('A')

    def test_the_attached_plan_records_only_what_ran(self, worktree, config):
        _, full = _verify(worktree, config, BOTH_TEST_FILES, None)
        _, cut = _verify(worktree, config, BOTH_TEST_FILES, frozenset({'A'}))

        assert cut.plan is not None
        assert {run['module_prefix'] for run in cut.plan['runs']} == {'A'}
        assert _plan_runs_of(cut, 'A') == _plan_runs_of(full, 'A')

    def test_a_named_module_that_does_not_execute_is_ignored(self, worktree, config):
        recorder, _ = _verify(worktree, config, BOTH_TEST_FILES, frozenset({'A', 'C'}))

        assert recorder.prefixes() == {'A'}

    def test_naming_no_executed_module_runs_everything(self, worktree, config):
        recorder, _ = _verify(worktree, config, BOTH_TEST_FILES, frozenset({'C'}))

        assert recorder.prefixes() == {'A', 'B'}


def test_subproject_scoped_runs_only_the_named_module_unscoped(worktree, config):
    recorder, _ = _verify(worktree, config, None, frozenset({'A'}))

    assert recorder.prefixes() == {'A'}
    assert recorder.run_of('A') == (A.test_command, A.lint_command, A.type_check_command)


def test_per_subproject_fan_out_runs_only_the_named_module_unscoped(worktree, config):
    recorder, _ = _verify(worktree, config, ['conftest.py'], frozenset({'A'}))

    assert recorder.prefixes() == {'A'}
    assert recorder.run_of('A') == (A.test_command, A.lint_command, A.type_check_command)


class TestOnlyModulesInvariant:
    def test_an_empty_set_is_refused(self, worktree, config):
        with pytest.raises(ValueError, match=r'only_modules.*frozenset\(\)'):
            _verify(worktree, config, BOTH_TEST_FILES, frozenset())

    def test_a_merge_verify_is_refused(self, worktree, config):
        with pytest.raises(ValueError, match=r'only_modules.*merge'):
            _verify(worktree, config, BOTH_TEST_FILES, frozenset({'A'}), role='merge')
