"""scripts/hook_module_checks.py lists the hook's checks for a staged file set: the gate's units plus root:type and reader:<id>.

Driven through its CLI only (staged paths on stdin, ``unit<TAB>command`` lines
on stdout, exit 0 or 2) over throwaway layouts from ``hook_checks_fixture``.
Contract: plans/merge-lane-policy-prd.md D8 / §6 'Hook contract'.
"""
from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml
from hook_checks_fixture import (
    DEFAULT_MODULES,
    ESCALATION,
    ORCHESTRATOR,
    READER_MAP_REL,
    REPO_ROOT,
    SCREEN_MANIFEST_REL,
    SCRIPTS,
    SHARED,
    ModuleSpec,
    make_layout,
    run_helper,
    stub_uv_env,
    write_file,
)
from orchestrator.verify_cmd import (
    apply_pytest_numprocesses,
    parse_config_command,
    render,
    scope_to,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]


def _legs(module: ModuleSpec) -> dict[str, str]:
    legs = {'lint': module.lint_command, 'type': module.type_check_command}
    return {f'module:{module.prefix}:{leg}': cmd for leg, cmd in legs.items() if cmd is not None}


def _every_type_leg() -> dict[str, str]:
    return {
        f'module:{m.prefix}:type': m.type_check_command
        for m in DEFAULT_MODULES
        if m.type_check_command is not None
    }


def _assert_units(units: list[tuple[str, str]], expected: dict[str, str]) -> None:
    assert len(units) == len(dict(units)), f'a unit is listed twice: {units!r}'
    assert dict(units) == expected


def test_a_staged_scripts_file_lists_that_modules_legs_verbatim(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path), ['scripts/foo.py'])

    assert run.rc == 0, run.stderr
    _assert_units(run.units, _legs(SCRIPTS))


def test_source_and_test_files_of_one_module_list_only_that_module(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path), ['orchestrator/src/x.py', 'orchestrator/tests/test_y.py'])

    assert run.rc == 0, run.stderr
    _assert_units(run.units, _legs(ORCHESTRATOR))


@pytest.mark.parametrize('dependency', [SHARED, ESCALATION], ids=lambda m: m.prefix)
def test_a_dependency_module_type_checks_every_module(tmp_path: Path, dependency: ModuleSpec) -> None:
    run = run_helper(make_layout(tmp_path), [f'{dependency.prefix}/src/x.py'])

    assert run.rc == 0, run.stderr
    lint_leg = {unit: cmd for unit, cmd in _legs(dependency).items() if unit.endswith(':lint')}
    _assert_units(run.units, {**lint_leg, **_every_type_leg()})


def test_a_dependency_fan_out_skips_a_module_without_a_type_check(tmp_path: Path) -> None:
    untyped = ModuleSpec('sampler', 'uv run --directory sampler ruff check src/', None, None, True)
    run = run_helper(make_layout(tmp_path, (*DEFAULT_MODULES, untyped)), ['shared/src/x.py'])

    assert run.rc == 0, run.stderr
    assert 'module:sampler:type' not in dict(run.units)
    assert 'module:orchestrator:type' in dict(run.units)


@pytest.mark.parametrize(
    'staged',
    [['skills/x/run.py'], ['scripts/run.sh'], [], ['skills/spawn/hooks/stop.sh']],
    ids=[
        'py-under-no-module',
        'non-py-non-screen',
        'nothing-staged',
        'behavioural-artifact-consumed-by-registered-modules',
    ],
)
def test_nothing_to_check_is_an_empty_listing(tmp_path: Path, staged: list[str]) -> None:
    run = run_helper(make_layout(tmp_path), staged)

    assert (run.rc, run.units) == (0, []), run.stderr


def test_a_behavioural_artifact_beside_module_source_lists_only_that_modules_legs(
    tmp_path: Path,
) -> None:
    run = run_helper(make_layout(tmp_path), ['orchestrator/src/x.py', 'skills/spawn/hooks/stop.sh'])

    assert run.rc == 0, run.stderr
    _assert_units(run.units, _legs(ORCHESTRATOR))


def test_a_missing_top_level_config_cannot_list(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path, top_config=False), ['scripts/foo.py'])

    assert run.rc == 2
    assert run.units == []
    assert run.stderr.startswith('hook_module_checks: ')
    assert 'dark-factory-orchestrator.yaml' in run.stderr


def test_an_unregistered_dependency_module_cannot_list(tmp_path: Path) -> None:
    layout = make_layout(tmp_path, (SCRIPTS, SHARED, ORCHESTRATOR))

    run = run_helper(layout, ['scripts/foo.py'])

    assert run.rc == 2
    assert run.units == []
    assert 'escalation' in run.stderr
    assert 'dependency module' in run.stderr


ORCH_NODE_IDS = ['tests/test_a.py::test_x', 'tests/test_b.py']
SCRIPTS_NODE_IDS = ['scripts/tests/test_c.py']
ORCH_CHECK: dict[str, object] = {'id': 'orch_check', 'module': 'orchestrator', 'node_ids': ORCH_NODE_IDS}
SCRIPTS_CHECK: dict[str, object] = {'id': 'scripts_check', 'module': 'scripts', 'node_ids': SCRIPTS_NODE_IDS}
NODE_FILES = ('orchestrator/tests/test_a.py', 'orchestrator/tests/test_b.py', 'scripts/tests/test_c.py')
CHAINED = ModuleSpec('chained', None, None, 'uv run --project shared pytest chained/tests/ -q && echo done', False)


def _manifest(*checks: Mapping[str, object], **top: object) -> str:
    return yaml.safe_dump({'checks': list(checks), **top}, sort_keys=False)


def _reader_map(*entries: Mapping[str, object], **top: object) -> str:
    return yaml.safe_dump({'readers': list(entries), **top}, sort_keys=False)


def _screen_layout(
    root: Path,
    manifest: str | None = None,
    modules: tuple[ModuleSpec, ...] = DEFAULT_MODULES,
    reader_map: str = _reader_map(),
) -> Path:
    body = _manifest(ORCH_CHECK, SCRIPTS_CHECK) if manifest is None else manifest
    layout = make_layout(root, modules, screen_manifest=body, reader_map=reader_map)
    for rel in (*NODE_FILES, 'chained/tests/test_z.py'):
        write_file(layout, rel, 'def test_x():\n    pass\n')
    return layout


def _expected_scoped_command(module: ModuleSpec, node_ids: list[str]) -> str:
    assert module.test_command is not None
    parsed = parse_config_command(module.test_command)
    return render(apply_pytest_numprocesses(scope_to(parsed, node_ids), '0'))


@pytest.mark.parametrize(
    'staged', ['plans/x.md', 'docs/a.txt', 'review/r.txt', 'foo.json', 'scripts/baseline.json'],
)
def test_a_tree_read_file_runs_every_screen_check_in_manifest_order(tmp_path: Path, staged: str) -> None:
    run = run_helper(_screen_layout(tmp_path), [staged])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == ['screen:orch_check', 'screen:scripts_check']


@pytest.mark.parametrize('staged', ['shared/notes.md', 'orchestrator/x.yaml', 'scripts/foo.py'])
def test_package_data_and_python_do_not_trigger_the_screen(tmp_path: Path, staged: str) -> None:
    run = run_helper(_screen_layout(tmp_path), [staged])

    assert run.rc == 0, run.stderr
    assert not [unit for unit, _ in run.units if unit.startswith('screen:')]


def test_a_screen_command_is_its_modules_test_command_scoped_to_the_node_ids(tmp_path: Path) -> None:
    run = run_helper(_screen_layout(tmp_path), ['plans/x.md'])

    commands = dict(run.units)
    orch_command = commands['screen:orch_check']
    assert run.rc == 0, run.stderr
    assert orch_command == _expected_scoped_command(ORCHESTRATOR, ORCH_NODE_IDS)
    assert orch_command.startswith('cd orchestrator && uv run pytest')
    assert all(node_id in orch_command for node_id in ORCH_NODE_IDS)
    assert '-n 0' in orch_command
    assert 'tests/' not in orch_command.split()
    assert commands['screen:scripts_check'] == _expected_scoped_command(SCRIPTS, SCRIPTS_NODE_IDS)


@pytest.mark.parametrize(
    ('manifest', 'named'),
    [
        (_manifest({**ORCH_CHECK, 'extra': 1}), ['orch_check', 'extra']),
        (_manifest(ORCH_CHECK, other=1), ['other']),
        (_manifest({**ORCH_CHECK, 'module': 'nope'}), ['orch_check', 'nope']),
        (_manifest({**ORCH_CHECK, 'node_ids': []}), ['orch_check', 'node_ids']),
        (
            _manifest({**ORCH_CHECK, 'node_ids': ['tests/test_missing.py::test_x']}),
            ['orch_check', 'tests/test_missing.py'],
        ),
        (_manifest(ORCH_CHECK, ORCH_CHECK), ['orch_check', 'duplicate']),
        (_manifest({**ORCH_CHECK, 'id': 'bad id'}), ['bad id', 'whitespace']),
        (
            _manifest({'id': 'chained_check', 'module': 'chained', 'node_ids': ['chained/tests/test_z.py']}),
            ['chained_check', 'structured pytest'],
        ),
    ],
    ids=[
        'unknown-entry-key', 'unknown-top-key', 'unregistered-module', 'empty-node-ids',
        'missing-node-file', 'duplicate-id', 'whitespace-id', 'unscopable-test-command',
    ],
)
def test_an_invalid_manifest_cannot_list_a_triggered_screen(
    tmp_path: Path, manifest: str, named: list[str],
) -> None:
    run = run_helper(_screen_layout(tmp_path, manifest, (*DEFAULT_MODULES, CHAINED)), ['plans/x.md'])

    assert (run.rc, run.units) == (2, [])
    assert run.stderr.startswith('hook_module_checks: ')
    assert all(name in run.stderr for name in named), run.stderr


def test_a_missing_manifest_cannot_list_a_triggered_screen(tmp_path: Path) -> None:
    layout = make_layout(tmp_path)

    run = run_helper(layout, ['plans/x.md'])

    assert (run.rc, run.units) == (2, [])
    assert SCREEN_MANIFEST_REL in run.stderr


def test_an_untriggered_screen_never_reads_the_manifest(tmp_path: Path) -> None:
    layout = make_layout(tmp_path, screen_manifest='checks: [not: a, valid: entry\n')

    run = run_helper(layout, ['scripts/foo.py'])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == ['module:scripts:lint', 'module:scripts:type']


TOP_CONFIG_READER: dict[str, object] = {
    'id': 'orch_reader', 'module': 'orchestrator', 'paths': ['dark-factory-orchestrator.yaml'], 'node_ids': ORCH_NODE_IDS,
}
JSONL_READER: dict[str, object] = {
    'id': 'jsonl_reader', 'module': 'scripts', 'paths': ['*.jsonl'], 'node_ids': SCRIPTS_NODE_IDS,
}
SCREEN_UNITS = ['screen:orch_check', 'screen:scripts_check']


def _reader_layout(root: Path, *entries: Mapping[str, object]) -> Path:
    return _screen_layout(root, reader_map=_reader_map(*entries))


def test_a_staged_path_an_entry_names_lists_its_reader_unit_scoped_to_the_node_ids(tmp_path: Path) -> None:
    run = run_helper(_reader_layout(tmp_path, TOP_CONFIG_READER), ['dark-factory-orchestrator.yaml'])

    command = dict(run.units).get('reader:orch_reader')
    assert run.rc == 0, run.stderr
    assert command is not None, run.units
    assert command == _expected_scoped_command(ORCHESTRATOR, ORCH_NODE_IDS)
    assert command.startswith('cd orchestrator && uv run pytest')
    assert all(node_id in command for node_id in ORCH_NODE_IDS)
    assert '-n 0' in command
    assert 'tests/' not in command.split()


def test_a_reader_pattern_crosses_directories(tmp_path: Path) -> None:
    run = run_helper(_reader_layout(tmp_path, JSONL_READER), ['fused-memory/calibration/x.jsonl'])

    assert run.rc == 0, run.stderr
    assert run.units == [('reader:jsonl_reader', _expected_scoped_command(SCRIPTS, SCRIPTS_NODE_IDS))]


def test_a_mapped_root_yaml_lists_its_reader_and_keeps_the_screen(tmp_path: Path) -> None:
    run = run_helper(_reader_layout(tmp_path, TOP_CONFIG_READER), ['dark-factory-orchestrator.yaml'])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == ['reader:orch_reader', *SCREEN_UNITS]


@pytest.mark.parametrize(
    ('staged', 'expected'),
    [
        ('plans/x.md', SCREEN_UNITS),
        ('plans/other.yaml', SCREEN_UNITS),
        ('orchestrator/x.yaml', []),
        ('scripts/run.sh', []),
    ],
)
def test_a_file_no_entry_names_lists_what_it_did_before_readers(
    tmp_path: Path, staged: str, expected: list[str],
) -> None:
    run = run_helper(_reader_layout(tmp_path, TOP_CONFIG_READER, JSONL_READER), [staged])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == expected


def test_an_entry_lists_one_unit_however_many_staged_paths_it_reads(tmp_path: Path) -> None:
    staged = ['fused-memory/a.jsonl', 'fused-memory/b/c.jsonl', 'd.jsonl']

    run = run_helper(_reader_layout(tmp_path, JSONL_READER), staged)

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == ['reader:jsonl_reader']


def test_every_matching_entry_lists_its_unit_in_map_order(tmp_path: Path) -> None:
    zeta = {**JSONL_READER, 'id': 'zeta_reader'}
    alpha = {**TOP_CONFIG_READER, 'id': 'alpha_reader', 'paths': ['*.csv']}

    run = run_helper(_reader_layout(tmp_path, zeta, alpha), ['x.csv', 'fused-memory/a.jsonl'])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == ['reader:zeta_reader', 'reader:alpha_reader']


CHAINED_READER: dict[str, object] = {
    'id': 'chained_reader', 'module': 'chained', 'paths': ['*.jsonl'], 'node_ids': ['chained/tests/test_z.py'],
}


@pytest.mark.parametrize(
    ('reader_map', 'named'),
    [
        (_reader_map({**TOP_CONFIG_READER, 'extra': 1}), ['orch_reader', 'extra']),
        (_reader_map({k: v for k, v in TOP_CONFIG_READER.items() if k != 'paths'}), ['orch_reader', 'paths']),
        (_reader_map({**TOP_CONFIG_READER, 'paths': []}), ['orch_reader', 'paths']),
        (_reader_map({**TOP_CONFIG_READER, 'paths': [1]}), ['orch_reader', 'paths']),
        (_reader_map({**TOP_CONFIG_READER, 'paths': 'dark-factory-orchestrator.yaml'}), ['orch_reader', 'paths']),
        (yaml.safe_dump({'entries': [TOP_CONFIG_READER]}), ['entries']),
        (_reader_map(TOP_CONFIG_READER, other=1), ['other']),
        ('readers: {orch_reader: 1}\n', ['readers', 'list']),
        ('readers: [not: a, valid: entry\n', ['unreadable']),
        (_reader_map({**TOP_CONFIG_READER, 'module': 'nope'}), ['orch_reader', 'nope']),
        (_reader_map({**TOP_CONFIG_READER, 'node_ids': []}), ['orch_reader', 'node_ids']),
        (
            _reader_map({**TOP_CONFIG_READER, 'node_ids': ['tests/test_missing.py::test_x']}),
            ['orch_reader', 'tests/test_missing.py'],
        ),
        (_reader_map(TOP_CONFIG_READER, TOP_CONFIG_READER), ['orch_reader', 'duplicate']),
        (_reader_map({**TOP_CONFIG_READER, 'id': 'bad id'}), ['bad id', 'whitespace']),
        (_reader_map(CHAINED_READER), ['chained_reader', 'structured pytest']),
    ],
    ids=[
        'unknown-entry-key', 'missing-paths', 'empty-paths', 'non-string-pattern', 'paths-not-a-list',
        'wrong-top-key', 'unknown-top-key', 'readers-not-a-list', 'unparseable', 'unregistered-module',
        'empty-node-ids', 'missing-node-file', 'duplicate-id', 'whitespace-id', 'unscopable-test-command',
    ],
)
def test_an_invalid_reader_map_cannot_list(tmp_path: Path, reader_map: str, named: list[str]) -> None:
    layout = _screen_layout(tmp_path, modules=(*DEFAULT_MODULES, CHAINED), reader_map=reader_map)

    run = run_helper(layout, ['scripts/foo.py'])

    assert (run.rc, run.units) == (2, [])
    assert run.stderr.startswith('hook_module_checks: ')
    assert all(name in run.stderr for name in (READER_MAP_REL, *named)), run.stderr


def test_a_missing_reader_map_refuses_every_listing(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path, reader_map=None), ['scripts/foo.py'])

    assert (run.rc, run.units) == (2, [])
    assert run.stderr.startswith('hook_module_checks: ')
    assert READER_MAP_REL in run.stderr


ROOT_TYPE = 'root:type'
UNIT_KINDS = ('module', 'root', 'reader', 'screen')


def test_a_staged_root_py_lists_root_type_scoped_to_it(tmp_path: Path) -> None:
    layout = make_layout(tmp_path)
    write_file(layout, 'conftest.py')

    run = run_helper(layout, ['conftest.py'])

    assert run.rc == 0, run.stderr
    _assert_units(run.units, {ROOT_TYPE: 'uv run --project shared pyright conftest.py'})


def test_root_type_lists_only_staged_root_files_that_exist(tmp_path: Path) -> None:
    layout = make_layout(tmp_path)
    write_file(layout, 'df_pytest_isolation.py')

    run = run_helper(layout, ['gone.py', 'df_pytest_isolation.py', 'scripts/foo.py'])

    assert run.rc == 0, run.stderr
    assert dict(run.units).get(ROOT_TYPE) == 'uv run --project shared pyright df_pytest_isolation.py', run.units
    assert 'module:scripts:lint' in dict(run.units)


def test_units_list_module_then_root_then_reader_then_screen(tmp_path: Path) -> None:
    layout = _reader_layout(tmp_path, JSONL_READER)
    write_file(layout, 'df_pytest_isolation.py')

    run = run_helper(layout, ['plans/x.md', 'd.jsonl', 'df_pytest_isolation.py', 'scripts/foo.py'])

    kinds = [unit.split(':', 1)[0] for unit, _ in run.units]
    assert run.rc == 0, run.stderr
    assert set(kinds) == set(UNIT_KINDS), run.units
    assert kinds == sorted(kinds, key=UNIT_KINDS.index), run.units


def test_a_deleted_root_conftest_lists_nothing(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path), ['conftest.py'])

    assert (run.rc, run.units) == (0, []), run.stderr


def test_a_root_module_type_checks_every_module(tmp_path: Path) -> None:
    layout = make_layout(tmp_path)
    write_file(layout, 'df_pytest_isolation.py')

    run = run_helper(layout, ['df_pytest_isolation.py'])

    assert run.rc == 0, run.stderr
    _assert_units(
        run.units,
        {**_every_type_leg(), ROOT_TYPE: 'uv run --project shared pyright df_pytest_isolation.py'},
    )


def test_a_deleted_root_module_still_type_checks_every_module(tmp_path: Path) -> None:
    run = run_helper(make_layout(tmp_path), ['df_pytest_isolation.py'])

    assert run.rc == 0, run.stderr
    _assert_units(run.units, _every_type_leg())


def _committed_screen_units() -> list[str]:
    committed = yaml.safe_load((REPO_ROOT / SCREEN_MANIFEST_REL).read_text(encoding='utf-8'))
    return [f'screen:{check["id"]}' for check in committed['checks']]


def test_the_real_tree_screens_exactly_the_committed_manifest() -> None:
    run = run_helper(REPO_ROOT, ['plans/_probe.md'])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == _committed_screen_units()


def _reader_commands(units: list[tuple[str, str]]) -> dict[str, str]:
    return {unit: command for unit, command in units if unit.startswith('reader:')}


def test_the_real_top_config_lists_its_lifecycle_registry_reader() -> None:
    run = run_helper(REPO_ROOT, ['dark-factory-orchestrator.yaml'])

    screens = _committed_screen_units()
    units = [unit for unit, _ in run.units]
    screen_start = len(units) - len(screens)
    lifecycle = [
        command for command in _reader_commands(run.units).values()
        if 'tests/test_harness_lifecycle_registry.py' in command.split()
    ]
    assert run.rc == 0, run.stderr
    assert [command.startswith('cd orchestrator && ') for command in lifecycle] == [True], run.units
    assert units[screen_start:] == screens, run.units
    assert all(unit.startswith('reader:') for unit in units[:screen_start]), run.units


@pytest.mark.parametrize(
    ('staged', 'test_file'),
    [
        ('fused-memory/config/config.yaml', 'tests/test_link_heal_config.py'),
        (
            'fused-memory/calibration/consolidation_adjudicator_eval_set.jsonl',
            'tests/repo_guards/test_reify_closure_staleness_sweep_retired.py',
        ),
    ],
    ids=['link-heal-config-2026-11-16', 'retired-wiring-sweep-2026-11-17'],
)
def test_the_real_tree_maps_each_red_main_episode_file(staged: str, test_file: str) -> None:
    run = run_helper(REPO_ROOT, [staged])

    assert run.rc == 0, run.stderr
    assert [cmd for cmd in _reader_commands(run.units).values() if test_file in cmd.split()], run.units


@pytest.mark.parametrize('staged', ['plans/_probe.md', 'plans/_probe.yaml'])
def test_the_real_tree_lists_no_reader_for_docs_or_an_unread_yaml(staged: str) -> None:
    run = run_helper(REPO_ROOT, [staged])

    assert run.rc == 0, run.stderr
    assert [unit for unit, _ in run.units] == _committed_screen_units()


def _failed_collections(units: dict[str, str], tmp_path: Path) -> dict[str, str]:
    """Run every unit's command with --collect-only in parallel; the tail of each one that failed."""
    env = {**stub_uv_env(tmp_path, tmp_path / 'uv.log'), 'PYTEST_ADDOPTS': '--collect-only'}
    procs = {
        unit: subprocess.Popen(
            ['bash', '-c', command],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for unit, command in units.items()
    }
    collected: dict[str, tuple[int, str]] = {}
    try:
        for unit, proc in procs.items():
            out, _ = proc.communicate()
            collected[unit] = (proc.returncode, out)
    finally:
        for proc in procs.values():
            proc.kill()
            proc.wait()
    return {unit: out[-2000:] for unit, (rc, out) in collected.items() if rc != 0}


def test_every_real_screen_unit_collects_its_node_ids(tmp_path: Path) -> None:
    """A renamed screen test fails here, where the rename is made, not on main's next docs commit."""
    run = run_helper(REPO_ROOT, ['plans/_probe.md'])
    assert run.rc == 0, run.stderr

    assert _failed_collections(dict(run.units), tmp_path) == {}


def test_every_real_reader_entry_matches_a_tracked_file_and_collects(tmp_path: Path) -> None:
    """No entry is dead, and a renamed reader test fails here, where the rename is made."""
    tracked = subprocess.run(
        ['git', 'ls-files', '-z'], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.split('\0')
    committed = yaml.safe_load((REPO_ROOT / READER_MAP_REL).read_text(encoding='utf-8'))

    run = run_helper(REPO_ROOT, [path for path in tracked if path])

    readers = _reader_commands(run.units)
    assert run.rc == 0, run.stderr
    assert set(readers) == {f'reader:{entry["id"]}' for entry in committed['readers']}
    assert _failed_collections(readers, tmp_path) == {}


ROOT_TYPE_TIMEOUT_SECS = 300


def test_the_real_tree_type_checks_its_root_python(tmp_path: Path) -> None:
    """The root:type unit is green on this tree, so no direct commit to main inherits its debt."""
    run = run_helper(REPO_ROOT, ['conftest.py', 'df_pytest_isolation.py'])
    command = dict(run.units).get(ROOT_TYPE)
    assert run.rc == 0, run.stderr
    assert command == 'uv run --project shared pyright conftest.py df_pytest_isolation.py', run.units

    checked = subprocess.run(
        ['bash', '-c', command],
        cwd=REPO_ROOT,
        env=stub_uv_env(tmp_path, tmp_path / 'uv.log'),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=ROOT_TYPE_TIMEOUT_SECS,
    )

    assert checked.returncode == 0, checked.stdout[-2000:]
