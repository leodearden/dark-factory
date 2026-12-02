"""The task-role merge screen in ``orchestrator.verify_plan``, through its public seams.

``plans/merge-pre-verify-screen-prd.md`` decisions 2 and 8: every task-role
plan also runs the manifest's screen node ids, merged into each manifest
module's one pytest slot, and a check that cannot run is a note, never a
failing run.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import pytest
import yaml
from _serial_recovery_helpers import ORCH_SHAPED_PYPROJECT
from _verify_artifact_fixtures import (
    ARTIFACT_MODULES,
    ARTIFACT_ORCH_MC,
    ARTIFACT_SCRIPTS_MC,
    ARTIFACT_TESTS_SCRIPTS_MC,
    SPAWN_SH,
    registry_config,
)

from orchestrator.config import MergeScreenConfig, ModuleConfig, OrchestratorConfig
from orchestrator.screen_manifest import MANIFEST_SENTINEL, parse_screen_manifest_text
from orchestrator.verify_cmd import ToolKind, render
from orchestrator.verify_evidence import Leg
from orchestrator.verify_plan import (
    PlannedRun,
    ScopeKind,
    ScreenNote,
    TaskScreen,
    VerifyPlan,
    derive_verify_plan,
    executed_module_prefixes,
    planned_run_leg,
    scope_prefix_to_keyword,
    task_screen,
    with_artifact_consumer_modules,
    with_demanded_modules,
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


BASE_CHECKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ('ratchet', 'scripts', (GATE_ID,)),
    ('wire', 'orchestrator', (WIRE_ID_CWD_RELATIVE,)),
    ('collect', 'tests/scripts', (COLLECT_ID,)),
)


def _manifest_text(*extra: tuple[str, str, Sequence[str]]) -> str:
    checks = [*BASE_CHECKS, *extra]
    return yaml.safe_dump(
        {'checks': [{'id': check, 'module': module, 'node_ids': list(nodes)} for check, module, nodes in checks]},
        sort_keys=False,
    )


def _tree(*extra_checks: tuple[str, str, Sequence[str]], **files: str) -> dict[str, str]:
    return {**TREE, MANIFEST_PATH: _manifest_text(*extra_checks), **files}


def _screen_targets(plan: VerifyPlan) -> set[str]:
    return {target for run in plan.runs for target in run.scoped_targets}


def _note_for(plan: VerifyPlan, check: str) -> ScreenNote:
    (note,) = [note for note in plan.screen_notes if note.check == check]
    return note


def _assert_noted_and_dropped(plan: VerifyPlan, check: str, node_id: str, cause: str) -> None:
    assert node_id not in _screen_targets(plan)
    note = _note_for(plan, check)
    assert node_id in note.message
    assert cause in note.message


def _assert_base_checks_run(plan: VerifyPlan, *, except_modules: Sequence[str] = ()) -> None:
    expected = {'scripts': GATE_ID, 'orchestrator': WIRE_ID, 'tests/scripts': COLLECT_ID}
    for module, node_id in expected.items():
        if module not in except_modules:
            assert node_id in _test_run(plan, module).scoped_targets, module


BOX_FILE = 'scripts/tests/test_box.py'
BOX_CONTENT = """\
import pytest


class TestBox:
    def test_z(self):
        pass


@pytest.mark.parametrize('p', ['a/b'])
def test_p(p):
    pass
"""


BOUND_FILE = 'scripts/tests/test_bound.py'
BOUND_CONTENT = """\
from helpers import TestBase as TestImported, test_shared

test_generated = make_case()
test_left, *test_rest = make_cases()

if True:
    def test_conditional():
        pass


class TestChild(Base):
    pass


class TestClosed:
    def test_present(self):
        pass
"""
STAR_FILE = 'scripts/tests/test_star.py'


class TestScreenNotes:
    def test_a_node_id_whose_file_is_absent_is_noted_and_dropped(self):
        absent = 'scripts/tests/test_absent.py::test_a'
        plan = _plan([PROSE], reader=_tree(('absent', 'scripts', [absent])).get)

        _assert_noted_and_dropped(plan, 'absent', absent, 'not in the tree')
        _assert_base_checks_run(plan)

    def test_an_undefined_test_name_is_noted_and_defined_class_and_param_ids_are_kept(self):
        missing = 'scripts/tests/test_gate.py::test_missing'
        class_id = f'{BOX_FILE}::TestBox::test_z'
        param_id = f'{BOX_FILE}::test_p[a/b]'
        tree = _tree(('missing', 'scripts', [missing]), ('box', 'scripts', [class_id, param_id]), **{BOX_FILE: BOX_CONTENT})
        plan = _plan([PROSE], reader=tree.get)

        _assert_noted_and_dropped(plan, 'missing', missing, 'test_missing is not defined in scripts/tests/test_gate.py')
        assert _test_run(plan, 'scripts').scoped_targets == (GATE_ID, class_id, param_id)
        assert [note.check for note in plan.screen_notes] == ['missing']
        _assert_base_checks_run(plan)

    def test_names_bound_by_import_assignment_condition_inheritance_or_star_import_are_kept(self):
        kept = [
            *(
                f'{BOUND_FILE}::{name}'
                for name in (
                    'test_shared', 'TestImported::test_x', 'test_generated', 'test_rest', 'test_conditional',
                    'TestChild::test_inherited', 'TestClosed::test_present',
                )
            ),
            f'{STAR_FILE}::test_anything',
        ]
        tree = _tree(('bound', 'scripts', kept), **{BOUND_FILE: BOUND_CONTENT, STAR_FILE: 'from helpers import *\n'})
        plan = _plan([PROSE], reader=tree.get)

        assert set(kept) <= set(_test_run(plan, 'scripts').scoped_targets)
        assert plan.screen_notes == ()

    def test_a_name_missing_from_a_class_without_bases_is_still_noted(self):
        missing = f'{BOUND_FILE}::TestClosed::test_missing'
        plan = _plan([PROSE], reader=_tree(('closed', 'scripts', [missing]), **{BOUND_FILE: BOUND_CONTENT}).get)

        _assert_noted_and_dropped(plan, 'closed', missing, f'test_missing is not defined in {BOUND_FILE}')
        _assert_base_checks_run(plan)

    def test_a_node_id_whose_file_does_not_parse_is_noted_and_dropped(self):
        broken = 'scripts/tests/test_broken.py::test_b'
        tree = _tree(('broken', 'scripts', [broken]), **{'scripts/tests/test_broken.py': 'def (\n'})
        plan = _plan([PROSE], reader=tree.get)

        _assert_noted_and_dropped(plan, 'broken', broken, 'does not parse')
        _assert_base_checks_run(plan)

    def test_an_unregistered_module_check_carries_the_parsers_entry_error(self):
        text = _manifest_text(('stray', 'nowhere', ['tests/test_s.py']))
        plan = _plan([PROSE], reader={**TREE, MANIFEST_PATH: text}.get)

        registered = {mc.prefix for mc in ARTIFACT_MODULES}
        (error,) = parse_screen_manifest_text(text, registered, source=MANIFEST_PATH).errors
        assert _note_for(plan, 'stray') == ScreenNote(error.check, error.message)
        _assert_base_checks_run(plan)

    @pytest.mark.parametrize(
        'manifest',
        [pytest.param(None, id='manifest-absent'), pytest.param('checks: [', id='malformed-yaml')],
    )
    def test_a_whole_document_fault_is_one_sentinel_note_and_no_screen_runs(self, manifest):
        tree = {path: text for path, text in TREE.items() if path != MANIFEST_PATH}
        if manifest is not None:
            tree[MANIFEST_PATH] = manifest

        plan = _plan([ORCH_TEST], reader=tree.get)
        prose_plan = _plan([PROSE], reader=tree.get)

        assert plan.runs == _plan([ORCH_TEST], config=KILLED_CONFIG, reader=tree.get).runs
        (note,) = plan.screen_notes
        assert note.check == MANIFEST_SENTINEL
        assert MANIFEST_PATH in note.message
        assert _is_trivial(prose_plan)
        assert prose_plan.screen_notes == plan.screen_notes

    @pytest.mark.parametrize(
        'test_command',
        [pytest.param('make test', id='opaque'), pytest.param(None, id='no-test-command')],
    )
    def test_a_module_whose_test_command_cannot_be_scoped_is_noted_and_gets_no_screen_run(self, test_command):
        scripts = dataclasses.replace(ARTIFACT_SCRIPTS_MC, test_command=test_command)
        modules = [ARTIFACT_ORCH_MC, scripts, ARTIFACT_TESTS_SCRIPTS_MC]
        config = registry_config(modules, merge_screen=MergeScreenConfig(manifest=MANIFEST_PATH))

        plan = _plan([PROSE], modules, config)

        _assert_noted_and_dropped(plan, 'ratchet', GATE_ID, 'cannot be scoped to node ids')
        assert 'scripts' not in executed_module_prefixes(plan)
        _assert_base_checks_run(plan, except_modules=['scripts'])

    def test_a_module_whose_own_marker_expression_deselects_every_screen_file_is_noted(self):
        deselected = 'import pytest\npytestmark = pytest.mark.warm_lane_bash\n\ndef test_wire():\n    pass\n'
        tree = {
            **TREE,
            'orchestrator/pyproject.toml': ORCH_SHAPED_PYPROJECT,
            'orchestrator/tests/test_remote_gate.py': deselected,
        }
        plan = _plan([PROSE], reader=tree.get)

        _assert_noted_and_dropped(plan, 'wire', WIRE_ID, "all deselected by -m 'not warm_lane_bash'")
        assert 'orchestrator' not in executed_module_prefixes(plan)
        _assert_base_checks_run(plan, except_modules=['orchestrator'])

    def test_a_check_whose_own_files_are_all_deselected_is_noted_while_its_sibling_check_runs(self):
        marked = 'orchestrator/tests/test_marked.py::test_m'
        tree = {
            **_tree(('marked', 'orchestrator', ['tests/test_marked.py::test_m'])),
            'orchestrator/pyproject.toml': ORCH_SHAPED_PYPROJECT,
            'orchestrator/tests/test_marked.py': (
                'import pytest\npytestmark = pytest.mark.warm_lane_bash\n\ndef test_m():\n    pass\n'
            ),
        }
        plan = _plan([PROSE], reader=tree.get)

        _assert_noted_and_dropped(plan, 'marked', marked, "all deselected by -m 'not warm_lane_bash'")
        assert [note.check for note in plan.screen_notes] == ['marked']
        _assert_base_checks_run(plan)

    def test_a_check_whose_module_is_not_in_the_verify_module_set_is_noted(self):
        plan = _plan([ORCH_TEST], [ARTIFACT_ORCH_MC])

        _assert_noted_and_dropped(plan, 'ratchet', GATE_ID, "module scripts is not in this verify's module set")
        _assert_noted_and_dropped(
            plan, 'collect', COLLECT_ID, "module tests/scripts is not in this verify's module set",
        )
        assert WIRE_ID in _test_run(plan, 'orchestrator').scoped_targets

    def test_notes_render_as_check_and_message_dicts(self):
        absent = 'scripts/tests/test_absent.py::test_a'
        plan = _plan([PROSE], reader=_tree(('absent', 'scripts', [absent])).get)

        rendered = plan.to_dict()['screen_notes']
        assert rendered == [{'check': note.check, 'message': note.message} for note in plan.screen_notes]
        assert [entry['check'] for entry in rendered] == ['absent']


def _demanded(
    files: list[str],
    modules: list[ModuleConfig],
    config: OrchestratorConfig = SCREEN_CONFIG,
    role: Literal['merge', 'task'] = 'task',
    *,
    tree: Mapping[str, str] = TREE,
) -> list[ModuleConfig]:
    screen = task_screen(config, modules, files, role, _reader(tree))
    return list(with_demanded_modules(config, modules, files, role, screen))


class TestWithDemandedModules:
    def test_an_orchestrator_only_diff_appends_the_screen_modules_in_registry_order(self):
        assert _demanded([ORCH_SOURCE], [ARTIFACT_ORCH_MC]) == ARTIFACT_MODULES

    @pytest.mark.parametrize(
        ('files', 'modules'),
        [
            pytest.param([ORCH_SOURCE], [ARTIFACT_ORCH_MC], id='orchestrator-source'),
            pytest.param([PROSE], [], id='prose'),
            pytest.param([SPAWN_SH], [ARTIFACT_ORCH_MC], id='spawn-sh'),
        ],
    )
    def test_it_is_idempotent(self, files, modules):
        once = _demanded(files, modules)

        assert _demanded(files, once) == once

    @pytest.mark.parametrize(
        ('config', 'role', 'tree'),
        [
            pytest.param(KILLED_CONFIG, 'task', TREE, id='kill-switch'),
            pytest.param(SCREEN_CONFIG, 'merge', TREE, id='merge-role'),
            pytest.param(
                SCREEN_CONFIG, 'task', {path: text for path, text in TREE.items() if path != MANIFEST_PATH},
                id='manifest-absent',
            ),
        ],
    )
    def test_without_a_runnable_screen_it_is_the_artifact_consumer_widening(self, config, role, tree):
        for files in ([ORCH_SOURCE], [SPAWN_SH], [PROSE]):
            expected = with_artifact_consumer_modules(config, [ARTIFACT_ORCH_MC], files, role)
            assert _demanded(files, [ARTIFACT_ORCH_MC], config, role, tree=tree) == expected

    def test_unowned_source_keeps_the_fallback_and_the_case_b_fan_out(self):
        assert _demanded([UNOWNED_SOURCE], []) == []
        assert _demanded([UNOWNED_SOURCE], [ARTIFACT_ORCH_MC]) == [ARTIFACT_ORCH_MC]

    def test_a_prose_only_diff_with_no_modules_gets_every_screen_module(self):
        assert _demanded([PROSE], []) == ARTIFACT_MODULES

    def test_artifact_consumers_and_screen_modules_compose_without_a_duplicate_prefix(self):
        widened = _demanded([SPAWN_SH], [ARTIFACT_ORCH_MC])

        assert widened == ARTIFACT_MODULES
        assert len({mc.prefix for mc in widened}) == len(widened)

    def test_a_manifest_module_whose_every_id_is_uncollectable_is_not_added(self):
        tree = {path: text for path, text in TREE.items() if path != 'scripts/tests/test_gate.py'}

        assert _demanded([ORCH_SOURCE], [ARTIFACT_ORCH_MC], tree=tree) == [ARTIFACT_ORCH_MC, ARTIFACT_TESTS_SCRIPTS_MC]

    def test_the_widened_set_executes_every_screen_module(self):
        modules = _demanded([ORCH_SOURCE], [ARTIFACT_ORCH_MC])

        plan = _plan([ORCH_SOURCE], modules)

        assert executed_module_prefixes(plan) == {'orchestrator', 'scripts', 'tests/scripts'}
        assert plan.screen_notes == ()


class _CountingReader:
    """A non-caching tree reader that records every path it is asked for."""

    def __init__(self, tree: Mapping[str, str]) -> None:
        self._tree = dict(tree)
        self.requests: list[str] = []

    def __call__(self, path: str) -> str | None:
        self.requests.append(path)
        return self._tree.get(path)


def _composed(
    files: list[str],
    modules: list[ModuleConfig],
    config: OrchestratorConfig,
    reader: Callable[[str], str | None],
) -> tuple[TaskScreen, list[ModuleConfig], VerifyPlan]:
    """The executors' composition: one screen, shared by the module set and the plan."""
    screen = task_screen(config, modules, files, 'task', reader)
    widened = list(with_demanded_modules(config, modules, files, 'task', screen))
    return screen, widened, derive_verify_plan(files, widened, config, reader, role='task', screen=screen)


MARKED_GATE = 'import pytest\npytestmark = pytest.mark.warm_lane_bash\n\ndef test_gate():\n    pass\n'
WITHOUT_GATE_FILE = {path: text for path, text in TREE.items() if path != 'scripts/tests/test_gate.py'}
OPAQUE_SCRIPTS_CONFIG = registry_config(
    [ARTIFACT_ORCH_MC, dataclasses.replace(ARTIFACT_SCRIPTS_MC, test_command='make test'), ARTIFACT_TESTS_SCRIPTS_MC],
    merge_screen=MergeScreenConfig(manifest=MANIFEST_PATH),
)
MODULE_SET_CAUSE = "is not in this verify's module set"


class TestTheRealCauseSurvivesTheExecutorComposition:
    @pytest.mark.parametrize(
        ('config', 'tree', 'cause'),
        [
            pytest.param(SCREEN_CONFIG, WITHOUT_GATE_FILE, 'is not in the tree', id='absent-file'),
            pytest.param(
                SCREEN_CONFIG, {**TREE, 'scripts/tests/test_gate.py': 'def test_other():\n    pass\n'},
                'is not defined', id='undefined-name',
            ),
            pytest.param(
                SCREEN_CONFIG, {**TREE, 'scripts/tests/test_gate.py': 'def (\n'}, 'does not parse',
                id='unparseable-file',
            ),
            pytest.param(OPAQUE_SCRIPTS_CONFIG, TREE, 'cannot be scoped', id='opaque-test-command'),
            pytest.param(
                SCREEN_CONFIG,
                {**TREE, 'pyproject.toml': ORCH_SHAPED_PYPROJECT, 'scripts/tests/test_gate.py': MARKED_GATE},
                'all deselected', id='all-deselected',
            ),
        ],
    )
    def test_an_untouched_modules_unrunnable_check_keeps_its_own_cause(self, config, tree, cause):
        reader = _reader(tree)

        _, widened, plan = _composed([ORCH_SOURCE], [ARTIFACT_ORCH_MC], config, reader)

        assert 'scripts' not in executed_module_prefixes(plan)
        assert 'scripts' not in {mc.prefix for mc in widened}
        assert cause in _note_for(plan, 'ratchet').message
        assert not [note for note in plan.screen_notes if MODULE_SET_CAUSE in note.message]
        unshared = derive_verify_plan([ORCH_SOURCE], widened, config, reader, role='task')
        assert unshared.screen_notes == plan.screen_notes

    def test_the_absent_module_note_is_only_for_a_runnable_check(self):
        plan = _plan([ORCH_TEST], [ARTIFACT_ORCH_MC], reader=_reader(WITHOUT_GATE_FILE))

        assert 'is not in the tree' in _note_for(plan, 'ratchet').message
        assert MODULE_SET_CAUSE in _note_for(plan, 'collect').message
        assert [note.check for note in plan.screen_notes] == ['ratchet', 'collect']


SHARED_FILE = 'orchestrator/tests/test_remote_gate.py'
SHARED_FILE_TREE = {
    **TREE,
    MANIFEST_PATH: _manifest_text(('wire_twin', 'orchestrator', ['tests/test_remote_gate.py::test_twin'])),
    SHARED_FILE: 'def test_wire():\n    pass\n\ndef test_twin():\n    pass\n',
    'orchestrator/pyproject.toml': ORCH_SHAPED_PYPROJECT,
}


class TestOneEvaluationPerAttempt:
    def test_one_screen_evaluation_reads_each_path_at_most_once(self):
        reader = _CountingReader(SHARED_FILE_TREE)

        task_screen(SCREEN_CONFIG, [ARTIFACT_ORCH_MC], [ORCH_TEST], 'task', reader)

        assert SHARED_FILE in reader.requests
        assert 'orchestrator/pyproject.toml' in reader.requests
        assert [path for path, count in Counter(reader.requests).items() if count > 1] == []

    def test_the_module_set_and_the_plan_reuse_the_evaluated_screen(self):
        reader = _CountingReader(SHARED_FILE_TREE)
        screen = task_screen(SCREEN_CONFIG, [ARTIFACT_ORCH_MC], [ORCH_TEST], 'task', reader)
        reader.requests.clear()

        modules = list(with_demanded_modules(SCREEN_CONFIG, [ARTIFACT_ORCH_MC], [ORCH_TEST], 'task', screen))
        plan = derive_verify_plan([ORCH_TEST], modules, SCREEN_CONFIG, reader, role='task', screen=screen)

        assert MANIFEST_PATH not in reader.requests
        unshared = derive_verify_plan([ORCH_TEST], modules, SCREEN_CONFIG, _reader(SHARED_FILE_TREE), role='task')
        assert plan.runs == unshared.runs
        assert plan.screen_notes == unshared.screen_notes
        assert 'orchestrator/tests/test_remote_gate.py::test_twin' in _test_run(plan, 'orchestrator').scoped_targets


def _screen_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record for record in caplog.records
        if record.levelno == logging.WARNING and 'merge screen' in record.getMessage()
    ]


class TestOneWarningPerEvaluation:
    def test_the_evaluation_warns_once_and_a_plan_given_its_screen_adds_none(self, caplog):
        tree = _tree(('absent', 'scripts', ['scripts/tests/test_absent.py::test_a']))

        with caplog.at_level(logging.WARNING, logger='orchestrator.verify_plan'):
            screen = task_screen(SCREEN_CONFIG, ARTIFACT_MODULES, [PROSE], 'task', tree.get)
            evaluation_warnings = _screen_warnings(caplog)
            caplog.clear()
            plan = derive_verify_plan([PROSE], ARTIFACT_MODULES, SCREEN_CONFIG, tree.get, role='task', screen=screen)

        assert len(evaluation_warnings) == 1
        assert _screen_warnings(caplog) == []
        assert [note.check for note in plan.screen_notes] == ['absent']


def _parse_calls_of(monkeypatch: pytest.MonkeyPatch, content: str) -> list[str]:
    real_parse = ast.parse
    calls: list[str] = []

    def counting_parse(source, *args, **kwargs):
        if source == content:
            calls.append(source)
        return real_parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, 'parse', counting_parse)
    return calls


def _unique_test_file(*body: str) -> str:
    return '\n\n'.join((f'# {uuid.uuid4()}', *body)) + '\n'


class TestParseCost:
    def test_a_screen_file_is_parsed_once_across_evaluations(self, monkeypatch):
        path = 'scripts/tests/test_unique.py'
        content = _unique_test_file(
            'def test_a():\n    pass', 'def test_b():\n    pass', 'class TestBox:\n    def test_z(self):\n        pass',
        )
        ids = [f'{path}::test_a', f'{path}::test_b', f'{path}::TestBox::test_z']
        tree = _tree(('unique', 'scripts', ids), **{path: content})
        calls = _parse_calls_of(monkeypatch, content)

        screens = [
            task_screen(SCREEN_CONFIG, ARTIFACT_MODULES, [PROSE], 'task', _CountingReader(tree)) for _ in range(2)
        ]

        assert len(calls) == 1
        for screen in screens:
            assert set(ids) <= set(screen.node_ids_by_module['scripts'])

    def test_the_deselection_probe_refutes_on_the_smallest_file_first(self, monkeypatch):
        big = _unique_test_file(*(f'def test_big_{index}():\n    pass' for index in range(40)))
        small = 'def test_small():\n    pass\n'
        manifest = yaml.safe_dump({'checks': [
            {
                'id': 'pair', 'module': 'orchestrator',
                'node_ids': ['tests/test_big.py::test_big_0', 'tests/test_small.py::test_small'],
            },
        ]}, sort_keys=False)
        tree = {
            MANIFEST_PATH: manifest,
            'orchestrator/pyproject.toml': ORCH_SHAPED_PYPROJECT,
            'orchestrator/tests/test_big.py': big,
            'orchestrator/tests/test_small.py': small,
        }
        calls = _parse_calls_of(monkeypatch, big)

        screen = task_screen(SCREEN_CONFIG, ARTIFACT_MODULES, [PROSE], 'task', _CountingReader(tree))

        assert len(calls) == 1
        assert screen.node_ids_by_module['orchestrator'] == (
            'orchestrator/tests/test_big.py::test_big_0', 'orchestrator/tests/test_small.py::test_small',
        )
        assert screen.notes == ()


class TestTheGate:
    @pytest.mark.parametrize(
        ('config', 'role', 'files', 'modules'),
        [
            pytest.param(SCREEN_CONFIG, 'merge', [PROSE], ARTIFACT_MODULES, id='merge-role'),
            pytest.param(None, 'task', [PROSE], ARTIFACT_MODULES, id='no-config'),
            pytest.param(KILLED_CONFIG, 'task', [PROSE], ARTIFACT_MODULES, id='kill-switch'),
            pytest.param(SCREEN_CONFIG, 'task', [UNOWNED_SOURCE], [ARTIFACT_ORCH_MC], id='source-owned-by-no-module'),
            pytest.param(SCREEN_CONFIG, 'task', [UNOWNED_SOURCE], [], id='fallback'),
        ],
    )
    def test_where_the_screen_does_not_apply_it_is_empty_reads_nothing_and_warns_nothing(
        self, config, role, files, modules, caplog,
    ):
        reader = _CountingReader(_tree(('absent', 'scripts', ['scripts/tests/test_absent.py::test_a'])))

        with caplog.at_level(logging.WARNING, logger='orchestrator.verify_plan'):
            screen = task_screen(config, modules, files, role, reader)

        assert screen.node_ids_by_module == {}
        assert screen.notes == ()
        assert reader.requests == []
        assert _screen_warnings(caplog) == []

    def test_it_judges_the_module_set_as_the_artifact_consumers_widen_it(self):
        unowned_alone = task_screen(SCREEN_CONFIG, [ARTIFACT_ORCH_MC], ['scripts/tool.py'], 'task', _reader())
        owned_once_widened = task_screen(
            SCREEN_CONFIG, [ARTIFACT_ORCH_MC], [SPAWN_SH, 'scripts/tool.py'], 'task', _reader(),
        )

        assert unowned_alone.node_ids_by_module == {}
        assert set(owned_once_widened.node_ids_by_module) == {mc.prefix for mc in ARTIFACT_MODULES}
