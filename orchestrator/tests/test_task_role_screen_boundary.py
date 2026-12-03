"""The task-role merge screen end to end: real pytest subprocesses, real git.

``plans/merge-pre-verify-screen-prd.md`` §7 rows 'Task-role catch', 'Task-role
screen error' and 'Task-role red main'. A red-main screen check is handled by
the legacy contagion guard, as ruled in esc-7920-2: task-role verify records no
junit ids, so the guard compares the (category, cause_hint) signature of the
task verify with that of the same scoped plan re-run on main.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import threading
from pathlib import Path

import pytest
from _orch_helpers import (
    VERIFY_CLI_PER_TEST_TIMEOUT,
    env_resolving_running_interpreter,
    git_env_with_ceiling,
)
from _screen_fixtures import head, lane_git_config
from _verify_artifact_fixtures import registry_config

from orchestrator.config import MergeScreenConfig, ModuleConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.verify import (
    VerifyResult,
    run_scoped_verification,
    verify_failure_is_preexisting_on_main,
)

pytestmark = [
    pytest.mark.xdist_group('task_role_screen_boundary'),
    pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT),
    pytest.mark.large,
]

MARKER = '# fixture-suppression: unowned'
MOD = 'orchestrator/src/mod.py'
OLD = 'orchestrator/src/old.py'
GATE_ID = 'scripts/tests/test_gate.py::test_no_unowned_suppression'
GHOST_ID = 'scripts/tests/test_gate.py::test_absent'

ORCH_MC = ModuleConfig(
    prefix='orchestrator', test_command='cd orchestrator && pytest tests',
    lint_command=None, type_check_command=None,
)
SCRIPTS_MC = ModuleConfig(
    prefix='scripts', test_command='pytest scripts/tests', lint_command=None, type_check_command=None,
)

_GATE = f'''\
from pathlib import Path

MARKER = {MARKER!r}


def test_no_unowned_suppression():
    tree = Path(__file__).resolve().parents[2]
    hits = [
        f'{{path.relative_to(tree).as_posix()}}:{{number}}'
        for path in sorted((tree / 'orchestrator').rglob('*.py'))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if MARKER in line
    ]
    assert not hits, 'unowned suppressions: ' + ', '.join(hits)
'''


def _manifest(*checks: tuple[str, str]) -> str:
    entries = ''.join(
        f'  - id: {check}\n    module: scripts\n    node_ids:\n      - {node_id}\n' for check, node_id in checks
    )
    return f'checks:\n{entries}'


def _write_tree(tree: Path, *, manifest: str = _manifest(('inline_suppressions', GATE_ID))) -> None:
    files = {
        '.gitignore': '.worktrees/\n__pycache__/\n.pytest_cache/\n',
        'orchestrator/pytest.ini': '[pytest]\n',
        MOD: 'VALUE = 1\n',
        'orchestrator/tests/test_ok.py': 'def test_ok():\n    assert True\n',
        'scripts/pytest.ini': '[pytest]\n',
        'scripts/tests/test_gate.py': _GATE,
        'scripts/merge_screen.yaml': manifest,
    }
    for relpath, text in files.items():
        path = tree / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _append(tree: Path, relpath: str, line: str) -> None:
    path = tree / relpath
    path.write_text(path.read_text() + line + '\n')


def _git(tree: Path, *args: str) -> None:
    subprocess.run(['git', *args], cwd=tree, env=git_env_with_ceiling(tree), check=True, capture_output=True)


def _commit_all(tree: Path, message: str) -> None:
    _git(tree, 'add', '-A')
    _git(tree, '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '-m', message)


def _init_repo(tree: Path) -> None:
    tree.mkdir()
    _git(tree, 'init', '-q', '-b', 'main')
    _write_tree(tree)


def _config(tree: Path) -> OrchestratorConfig:
    return registry_config(
        [ORCH_MC, SCRIPTS_MC],
        project_root=tree,
        git=lane_git_config(),
        verify_admission_enabled=False,
        verify_cold_preprovision_command='',
        verify_env={'PATH': env_resolving_running_interpreter(os.environ)['PATH']},
        merge_screen=MergeScreenConfig(manifest='scripts/merge_screen.yaml'),
    )


def _task_verify(tree: Path) -> VerifyResult:
    return asyncio.run(run_scoped_verification(
        tree, _config(tree), [ORCH_MC], task_files=[MOD], max_retries=0, role='task',
    ))


def _screen_runs(result: VerifyResult, check: str) -> list[dict]:
    assert result.plan is not None
    return [
        run for run in result.plan['runs']
        if run['module_prefix'] == 'scripts' and run['reason'].startswith('pytest:') and check in run['reason']
    ]


class TestTaskRoleCatch:
    def test_a_source_only_diff_fails_on_the_screen_of_an_untouched_module(self, tmp_path):
        tree = tmp_path / 'tree'
        tree.mkdir()
        _write_tree(tree)
        _append(tree, MOD, f'OTHER = 2  {MARKER}')

        result = _task_verify(tree)

        assert result.passed is False
        assert f'{MOD}:2' in result.test_output
        (run,) = _screen_runs(result, 'inline_suppressions')
        assert run['scoped_targets'] == [GATE_ID]

    def test_the_same_diff_without_the_marker_passes_and_still_runs_the_screen(self, tmp_path):
        tree = tmp_path / 'tree'
        tree.mkdir()
        _write_tree(tree)
        _append(tree, MOD, 'OTHER = 2')

        result = _task_verify(tree)

        assert result.passed is True, result.test_output
        assert len(_screen_runs(result, 'inline_suppressions')) == 1


class TestTaskRoleScreenError:
    def test_a_check_naming_an_undefined_test_is_a_note_and_the_verify_passes(self, tmp_path, caplog):
        tree = tmp_path / 'tree'
        tree.mkdir()
        _write_tree(tree, manifest=_manifest(('inline_suppressions', GATE_ID), ('ghost', GHOST_ID)))
        _append(tree, MOD, 'OTHER = 2')

        with caplog.at_level(logging.WARNING):
            result = _task_verify(tree)

        (warning,) = [record for record in caplog.records if 'merge screen' in record.getMessage()]
        assert warning.thread != threading.get_ident()
        assert result.passed is True, result.test_output
        assert result.plan is not None
        (note,) = [note for note in result.plan['screen_notes'] if note['check'] == 'ghost']
        assert 'test_absent is not defined' in note['message']
        (run,) = _screen_runs(result, 'inline_suppressions')
        assert GHOST_ID not in run['scoped_targets']


class TestTaskRoleRedMain:
    @staticmethod
    def _branch(tree: Path) -> None:
        _git(tree, 'checkout', '-q', '-b', 'task/x')

    def _guard(self, tree: Path, result: VerifyResult) -> tuple[bool, str]:
        return asyncio.run(verify_failure_is_preexisting_on_main(
            tree, _config(tree), [ORCH_MC], [MOD], result, GitOps(lane_git_config(), tree),
            role='task',
        ))

    def test_a_screen_check_red_on_main_is_preexisting_through_the_legacy_guard(self, tmp_path):
        tree = tmp_path / 'tree'
        _init_repo(tree)
        (tree / OLD).write_text(f'LEGACY = 0  {MARKER}\n')
        _commit_all(tree, 'main carries an unowned suppression')
        main_sha = head(tree)
        self._branch(tree)
        _append(tree, MOD, 'OTHER = 2')
        _commit_all(tree, 'a clean task edit')

        result = _task_verify(tree)

        assert result.passed is False
        assert f'{OLD}:1' in result.test_output
        assert self._guard(tree, result) == (True, main_sha)

    def test_a_screen_check_the_branch_breaks_is_not_preexisting(self, tmp_path):
        tree = tmp_path / 'tree'
        _init_repo(tree)
        _commit_all(tree, 'clean main')
        self._branch(tree)
        _append(tree, MOD, f'OTHER = 2  {MARKER}')
        _commit_all(tree, 'the task adds an unowned suppression')

        result = _task_verify(tree)

        assert result.passed is False
        assert self._guard(tree, result) == (False, '')
