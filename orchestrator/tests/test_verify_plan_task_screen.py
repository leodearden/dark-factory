"""The task-role merge screen in ``orchestrator.verify_plan``, through its public seams.

``plans/merge-pre-verify-screen-prd.md`` decisions 2 and 8: every task-role
plan also runs the manifest's screen node ids, merged into each manifest
module's one pytest slot, and a check that cannot run is a note, never a
failing run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import pytest
from _verify_artifact_fixtures import (
    ARTIFACT_MODULES,
    ARTIFACT_ORCH_MC,
    ARTIFACT_SCRIPTS_MC,
    ARTIFACT_TESTS_SCRIPTS_MC,
    registry_config,
)

from orchestrator.config import MergeScreenConfig, ModuleConfig, OrchestratorConfig
from orchestrator.verify_cmd import ToolKind, render
from orchestrator.verify_evidence import Leg
from orchestrator.verify_plan import (
    PlannedRun,
    ScopeKind,
    VerifyPlan,
    derive_verify_plan,
    executed_module_prefixes,
    planned_run_leg,
    scope_prefix_to_keyword,
)

MANIFEST_PATH = 'scripts/merge_screen.yaml'
GATE_ID = 'scripts/tests/test_gate.py::test_gate'
WIRE_ID_CWD_RELATIVE = 'tests/test_remote_gate.py::test_wire'
WIRE_ID = 'orchestrator/tests/test_remote_gate.py::test_wire'
COLLECT_ID = 'tests/scripts/test_collect.py'

MANIFEST_TEXT = f"""\
checks:
  - id: ratchet
    module: scripts
    node_ids:
      - {GATE_ID}
  - id: wire
    module: orchestrator
    node_ids:
      - {WIRE_ID_CWD_RELATIVE}
  - id: collect
    module: tests/scripts
    node_ids:
      - {COLLECT_ID}
"""

TREE: Mapping[str, str] = {
    MANIFEST_PATH: MANIFEST_TEXT,
    'scripts/tests/test_gate.py': 'def test_gate():\n    pass\n',
    'orchestrator/tests/test_remote_gate.py': 'def test_wire():\n    pass\n',
    'tests/scripts/test_collect.py': 'def test_collect():\n    pass\n',
}

ORCH_SOURCE = 'orchestrator/src/orchestrator/widget.py'
ORCH_TEST = 'orchestrator/tests/test_x.py'
PROSE = 'docs/x.md'
UNOWNED_SOURCE = 'skills/x.py'


def _config(manifest: str | None = MANIFEST_PATH) -> OrchestratorConfig:
    return registry_config(ARTIFACT_MODULES, merge_screen=MergeScreenConfig(manifest=manifest))


SCREEN_CONFIG = _config()
KILLED_CONFIG = _config(manifest=None)


def _reader(tree: Mapping[str, str] = TREE) -> Callable[[str], str | None]:
    return dict(tree).get


def _plan(
    files: list[str],
    modules: list[ModuleConfig] | None = None,
    config: OrchestratorConfig | None = SCREEN_CONFIG,
    role: Literal['merge', 'task'] = 'task',
    *,
    reader: Callable[[str], str | None] | None = None,
) -> VerifyPlan:
    return derive_verify_plan(
        files, ARTIFACT_MODULES if modules is None else modules, config,
        _reader() if reader is None else reader, role=role,
    )


def _runs_of(plan: VerifyPlan, prefix: str) -> list[PlannedRun]:
    return [run for run in plan.runs if run.module_prefix == prefix]


def _test_run(plan: VerifyPlan, prefix: str) -> PlannedRun:
    (run,) = [run for run in _runs_of(plan, prefix) if planned_run_leg(run) is Leg.TEST]
    return run


def _is_trivial(plan: VerifyPlan) -> bool:
    return len(plan.runs) == 1 and plan.runs[0].scope_kind is ScopeKind.TRIVIAL


def _assert_screen_only_module(plan: VerifyPlan, mc: ModuleConfig, node_id: str, check: str) -> None:
    runs = _runs_of(plan, mc.prefix)
    assert [planned_run_leg(run) for run in runs] == [Leg.LINT, Leg.TYPE, Leg.TEST]
    for run in runs[:2]:
        assert run.scope_kind is ScopeKind.SKIPPED
        assert run.cmd is None
    test_run = runs[2]
    assert test_run.scope_kind is ScopeKind.FILE_SCOPED
    assert test_run.scoped_targets == (node_id,)
    assert test_run.cmd is not None
    assert test_run.cmd.raw is None
    assert test_run.cmd.tool is ToolKind.PYTEST
    assert mc.test_command is not None
    assert render(test_run.cmd) == render(scope_prefix_to_keyword(mc.test_command, 'pytest', [node_id]))
    assert test_run.reason.startswith('pytest:')
    assert check in test_run.reason


class TestTaskRoleScreenRuns:
    def test_an_untouched_manifest_module_runs_only_its_screen_ids(self):
        plan = _plan([ORCH_SOURCE])

        _assert_screen_only_module(plan, ARTIFACT_SCRIPTS_MC, GATE_ID, 'ratchet')
        _assert_screen_only_module(plan, ARTIFACT_TESTS_SCRIPTS_MC, COLLECT_ID, 'collect')
        assert executed_module_prefixes(plan) == {'orchestrator', 'scripts', 'tests/scripts'}

    def test_a_file_scoped_run_is_extended_with_root_relative_screen_ids(self):
        plain = _plan([ORCH_TEST], config=KILLED_CONFIG)
        plan = _plan([ORCH_TEST])

        prior = _test_run(plain, 'orchestrator')
        run = _test_run(plan, 'orchestrator')
        assert prior.scope_kind is ScopeKind.FILE_SCOPED
        assert run.scope_kind is ScopeKind.FILE_SCOPED
        assert run.scoped_targets == (ORCH_TEST, WIRE_ID)
        assert run.reason.startswith(prior.reason)
        assert 'wire' in run.reason[len(prior.reason):]
        assert ARTIFACT_ORCH_MC.test_command is not None
        assert run.cmd == scope_prefix_to_keyword(ARTIFACT_ORCH_MC.test_command, 'pytest', [ORCH_TEST, WIRE_ID])

    def test_a_screen_id_whose_file_is_already_a_whole_file_target_is_not_added(self):
        plan = _plan(['orchestrator/tests/test_remote_gate.py'])

        assert _test_run(plan, 'orchestrator').scoped_targets == ('orchestrator/tests/test_remote_gate.py',)

    def test_a_full_suite_run_already_covers_the_screen_ids(self):
        plan = _plan([ORCH_SOURCE])

        run = _test_run(plan, 'orchestrator')
        assert run.scope_kind is ScopeKind.FULL_SUITE
        assert run == _test_run(_plan([ORCH_SOURCE], config=KILLED_CONFIG), 'orchestrator')

    @pytest.mark.parametrize(
        'files',
        [
            pytest.param([ORCH_SOURCE], id='orchestrator-source'),
            pytest.param([ORCH_TEST], id='orchestrator-test'),
            pytest.param(['orchestrator/tests/test_remote_gate.py'], id='screen-file-touched'),
            pytest.param([PROSE], id='prose'),
            pytest.param(['scripts/tool.py', ORCH_TEST], id='scripts-source-plus-test'),
        ],
    )
    def test_every_module_keeps_one_test_slot_and_screen_only_modules_lint_nothing(self, files):
        plan = _plan(files)

        for mc in ARTIFACT_MODULES:
            runs = _runs_of(plan, mc.prefix)
            assert [planned_run_leg(run) for run in runs].count(Leg.TEST) <= 1, mc.prefix
            if not any(path.startswith(f'{mc.prefix}/') for path in files):
                assert all(run.cmd is None for run in runs if planned_run_leg(run) is not Leg.TEST), mc.prefix

    def test_a_prose_only_diff_is_not_trivial_and_runs_every_screen_module(self):
        plan = _plan([PROSE])

        assert not _is_trivial(plan)
        _assert_screen_only_module(plan, ARTIFACT_ORCH_MC, WIRE_ID, 'wire')
        _assert_screen_only_module(plan, ARTIFACT_SCRIPTS_MC, GATE_ID, 'ratchet')
        _assert_screen_only_module(plan, ARTIFACT_TESTS_SCRIPTS_MC, COLLECT_ID, 'collect')
        assert plan.needs_pipeline_guard_check is False

    def test_a_clean_screen_renders_no_notes(self):
        plan = _plan([ORCH_SOURCE])

        assert plan.screen_notes == ()
        assert plan.to_dict()['screen_notes'] == []


class TestScreenStandsAside:
    @pytest.mark.parametrize(
        'files',
        [
            pytest.param([ORCH_SOURCE], id='orchestrator-source'),
            pytest.param([ORCH_TEST], id='orchestrator-test'),
            pytest.param([PROSE], id='prose'),
            pytest.param([UNOWNED_SOURCE], id='unowned-source'),
        ],
    )
    def test_the_kill_switch_reads_no_manifest_and_plans_as_without_a_config(self, files):
        reads: list[str] = []

        def recording_reader(path: str) -> str | None:
            reads.append(path)
            return TREE.get(path)

        plan = _plan(files, config=KILLED_CONFIG, reader=recording_reader)

        assert plan == _plan(files, config=None)
        assert MANIFEST_PATH not in reads
        assert plan.screen_notes == ()

    def test_a_prose_only_diff_stays_trivial_under_the_kill_switch(self):
        assert _is_trivial(_plan([PROSE], config=KILLED_CONFIG))

    @pytest.mark.parametrize('files', [[ORCH_SOURCE], [ORCH_TEST], [PROSE]])
    def test_merge_role_plans_as_without_the_screen(self, files):
        assert _plan(files, role='merge') == _plan(files, config=KILLED_CONFIG, role='merge')

    def test_source_owned_by_no_passed_module_keeps_the_case_b_fan_out(self):
        plan = _plan([UNOWNED_SOURCE], [ARTIFACT_ORCH_MC])

        assert plan == _plan([UNOWNED_SOURCE], [ARTIFACT_ORCH_MC], config=KILLED_CONFIG)
        assert executed_module_prefixes(plan) == frozenset()
        assert plan.screen_notes == ()
