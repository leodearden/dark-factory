"""On the shipped config, every task-role plan runs the repo-wide guards that six merges between 11-29 and 12-01 missed (task 12420).

The scope mechanism is decision 2 of plans/merge-pre-verify-screen-prd.md: each merge screen id joins its module's one pytest slot.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.config import load_config
from orchestrator.verify import _worktree_pkg_test_lister
from orchestrator.verify_evidence import Leg
from orchestrator.verify_plan import (
    ScopeKind,
    VerifyPlan,
    derive_verify_plan,
    module_of,
    planned_run_leg,
    task_screen,
    with_demanded_modules,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

GUARDS = (
    ('scripts', 'scripts/tests/test_inline_suppression_ratchet.py::test_the_live_tree_passes_the_gate_once_the_baseline_is_seeded'),
    ('scripts', 'scripts/tests/test_repo_wide_guard_family.py::test_every_repo_wide_test_module_is_a_guard_family_member'),
    ('tests/scripts', 'tests/scripts/test_repo_wide_guard_family.py::test_every_repo_wide_test_module_is_a_guard_family_member'),
    (
        'tests/scripts',
        'tests/scripts/test_atomic_write_regrowth.py::TestNoRegrownAtomicWriters::test_no_unapproved_renamers_in_source_trees',
    ),
)


def _read(path: str) -> str | None:
    try:
        return (REPO_ROOT / path).read_text()
    except (OSError, UnicodeDecodeError):
        return None


def _task_role_plan(monkeypatch: pytest.MonkeyPatch, touched: str, owner: str) -> VerifyPlan:
    monkeypatch.setenv('ORCH_PROJECT_ROOT', str(REPO_ROOT))
    config = load_config(REPO_ROOT / 'dark-factory-orchestrator.yaml')
    module_configs = [config.module_configs_or_empty[owner]]
    files = [touched]
    screen = task_screen(config, module_configs, files, 'task', _read)
    widened = with_demanded_modules(config, module_configs, files, 'task', screen)
    return derive_verify_plan(
        files, widened, config, _read, 'task',
        list_pkg_tests=_worktree_pkg_test_lister(REPO_ROOT), screen=screen,
    )


def _covers(plan: VerifyPlan, module: str, node_id: str) -> bool:
    node_file = node_id.partition('::')[0]
    return any(
        run.scope_kind is ScopeKind.FULL_SUITE or node_id in run.scoped_targets or node_file in run.scoped_targets
        for run in plan.runs
        if module_of(run) == module and planned_run_leg(run) is Leg.TEST
    )


@pytest.mark.parametrize(('touched', 'owner'), [
    pytest.param('orchestrator/src/orchestrator/verify_plan.py', 'orchestrator', id='orchestrator-production'),
    pytest.param('orchestrator/tests/test_screen_manifest.py', 'orchestrator', id='orchestrator-test-only'),
    pytest.param('fused-memory/src/fused_memory/server/tools.py', 'fused-memory', id='fused-memory-production'),
    pytest.param('shared/src/shared/safe_io.py', 'shared', id='shared-production'),
    pytest.param(
        'tests/scripts/test_task_role_floor_narrows_every_leg.py', 'tests/scripts', id='tests-scripts-test-only',
    ),
    pytest.param('scripts/inline_suppressions.py', 'scripts', id='scripts-production'),
])
def test_every_task_role_plan_runs_the_repo_wide_guards(
    monkeypatch: pytest.MonkeyPatch, touched: str, owner: str,
) -> None:
    plan = _task_role_plan(monkeypatch, touched, owner)

    uncovered = [(module, node_id) for module, node_id in GUARDS if not _covers(plan, module, node_id)]
    assert not uncovered, (uncovered, [(run.module_prefix, run.reason) for run in plan.runs])
    assert plan.screen_notes == ()
