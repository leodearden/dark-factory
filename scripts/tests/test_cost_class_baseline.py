"""scripts/cost_class_baseline.py: what each test cost class costs per verify module, from archived junit."""
from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import cost_class_baseline as ccb
import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from suite_census_evidence import ARCHIVED_JUNIT
from suite_census_fixtures import git_tree, junit_xml, write_gz

from df_pytest_cost_class import CostClass

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SMALL, MEDIUM, LARGE, HOST = CostClass.SMALL, CostClass.MEDIUM, CostClass.LARGE, CostClass.HOST
MODULES = ('orchestrator', 'scripts', 'tests/scripts')

MIX = 'orchestrator/tests/test_mix.py'
PLAIN = 'orchestrator/tests/test_plain.py'
DUP = 'tests/scripts/test_dup.py'

_TEST_MIX = '''import pytest

pytestmark = pytest.mark.medium


@pytest.mark.parametrize('x', [1, 2])
def test_unmarked(x):
    pass


@pytest.mark.large
def test_big():
    pass


@pytest.mark.host
class TestHosted:
    def test_h1(self):
        pass

    def test_h2(self):
        pass
'''

INHERIT = 'orchestrator/tests/test_inherit.py'
_TEST_INHERIT = '''import pytest

pytestmark = pytest.mark.medium


class _Base:
    @pytest.mark.large
    def test_inherited(self):
        pass


@pytest.mark.host
class TestChild(_Base):
    def test_own(self):
        pass
'''

_PLAIN_FUNCTIONS = tuple(f'test_f{n:02d}' for n in range(1, 12))
_TEST_PLAIN = ''.join(f'def {name}():\n    pass\n\n\n' for name in _PLAIN_FUNCTIONS)

_ORCHESTRATOR_RUNS = {
    'T1/attempt-1.orchestrator.junit-20261201T000000_1Z.xml.gz': ('2026-12-01T00:00:00+00:00', [
        ('tests.test_mix', 'test_unmarked[1]', 1.0, 'pass'),
        ('tests.test_mix', 'test_unmarked[2]@grp', 2.0, 'pass'),
        ('tests.test_mix', 'test_big', 5.0, 'pass'),
        ('tests.test_mix.TestHosted', 'test_h1', 2.0, 'pass'),
        ('tests.test_mix.TestHosted', 'test_h2', 2.0, 'pass'),
        ('tests.test_mix', 'test_gone', 0.5, 'pass'),
        ('tools.test_stray', 'test_stray', 0.25, 'pass'),
        *(('tests.test_plain', name, float(n), 'pass') for n, name in enumerate(_PLAIN_FUNCTIONS, start=1)),
    ]),
    'T2/attempt-1.orchestrator.junit-20261202T000000_1Z.xml.gz': ('2026-12-02T00:00:00+00:00', [
        ('tests.test_mix', 'test_unmarked[1]', 1.5, 'pass'),
        ('tests.test_mix', 'test_unmarked[2]@grp', 2.5, 'pass'),
        ('tests.test_mix', 'test_big', 7.0, 'pass'),
        ('tests.test_mix.TestHosted', 'test_h2', 2.0, 'pass'),
    ]),
    'T3/attempt-2.orchestrator.junit-20261203T000000_1Z.xml.gz': ('2026-12-03T00:00:00+00:00', [
        ('tests.test_mix', 'test_unmarked[1]', 2.0, 'pass'),
        ('tests.test_mix', 'test_unmarked[2]@grp', 1.0, 'pass'),
        ('tests.test_mix', 'test_big', 6.0, 'failure'),
    ]),
}
_LEG_RUNS = {
    'T4/attempt-1.scripts.junit-20261204T000000_1Z.xml.gz': ('2026-12-04T00:00:00+00:00', [
        ('tests.scripts.test_dup', 'test_d', 2.0, 'pass'),
    ]),
    'T4/attempt-1.tests_scripts.junit-20261205T000000_1Z.xml.gz': ('2026-12-05T00:00:00+00:00', [
        ('tests.scripts.test_dup', 'test_d', 4.0, 'pass'),
    ]),
}


def baseline_project(root: Path) -> Path:
    """Three verify modules (orchestrator, scripts, tests/scripts) and five archived junit runs.

    - test_mix (module medium): test_unmarked[1]+[2] sum to 3.0, 4.0 and 3.0 over three runs;
      @large test_big 5.0, 7.0 and 6.0 (failed in the last); @host TestHosted's test_h1
      2.0 once, test_h2 2.0 twice;
    - test_plain (unmarked): test_f01..test_f11 timed once at 1..11 s;
    - test_dup (tests/scripts, unmarked): 2.0 in the 'scripts' leg, 4.0 in 'tests_scripts';
    - test_mix::test_gone, which no file defines, and tools/test_stray.py, a tracked test
      under no verify module.
    """
    git_tree(root, {
        'orchestrator/orchestrator.yaml': '',
        'scripts/orchestrator.yaml': '',
        'tests/scripts/orchestrator.yaml': '',
        MIX: _TEST_MIX,
        PLAIN: _TEST_PLAIN,
        DUP: 'def test_d():\n    pass\n',
        'tools/test_stray.py': 'def test_stray():\n    pass\n',
    })
    for relative, (stamp, cases) in {**_ORCHESTRATOR_RUNS, **_LEG_RUNS}.items():
        write_gz(root / 'data' / 'verify-logs' / relative, junit_xml(stamp, cases))
    return root


@pytest.fixture(scope='module')
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return baseline_project(tmp_path_factory.mktemp('baseline'))


@pytest.fixture(scope='module')
def baseline(root: Path) -> ccb.Baseline:
    return ccb.measure(root, root)


def _head(tree: Path) -> str:
    return subprocess.run(
        ['git', '-C', str(tree), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True,
    ).stdout.strip()


def _top(cell: ccb.ClassCell) -> dict[str, ccb.PassCost]:
    return {cost.test: cost for cost in cell.top}


class TestPerTestCost:
    def test_params_sum_within_a_run_and_the_median_is_over_runs(self, baseline):
        (unmarked,) = baseline.cells['orchestrator'][MEDIUM].top
        assert unmarked == ccb.PassCost(test=f'{MIX}::test_unmarked', case_seconds=3.0, runs=3, total_s=10.0)

    def test_a_cell_sums_its_tests_medians(self, baseline):
        small = baseline.cells['orchestrator'][SMALL]
        assert (small.tests, small.case_seconds) == (11, 66.0)
        host = baseline.cells['orchestrator'][HOST]
        assert (host.tests, host.case_seconds) == (2, 4.0)

    def test_a_failed_run_still_prices_its_test(self, baseline):
        (big,) = baseline.cells['orchestrator'][LARGE].top
        assert big == ccb.PassCost(test=f'{MIX}::test_big', case_seconds=6.0, runs=3, total_s=18.0)


class TestClassAndModule:
    def test_the_class_comes_from_the_marks(self, baseline):
        cells = baseline.cells['orchestrator']
        assert set(_top(cells[MEDIUM])) == {f'{MIX}::test_unmarked'}
        assert set(_top(cells[LARGE])) == {f'{MIX}::test_big'}
        assert set(_top(cells[HOST])) == {f'{MIX}::TestHosted::test_h1', f'{MIX}::TestHosted::test_h2'}
        assert all(name.startswith(f'{PLAIN}::') for name in _top(cells[SMALL]))

    def test_a_test_counts_once_under_the_module_owning_its_file(self, baseline):
        (dup,) = baseline.cells['tests/scripts'][SMALL].top
        assert dup == ccb.PassCost(test=f'{DUP}::test_d', case_seconds=3.0, runs=2, total_s=6.0)
        assert all(cell.tests == 0 for cell in baseline.cells['scripts'].values())

    def test_a_file_belongs_to_the_longest_verify_module_holding_it(self, tmp_path):
        project = git_tree(tmp_path / 'nested', {
            'tests/orchestrator.yaml': '', 'tests/scripts/orchestrator.yaml': '',
            'tests/scripts/test_n.py': 'def test_n():\n    pass\n',
        })
        write_gz(
            project / 'data' / 'verify-logs' / 'T1' / 'attempt-1.tests.junit-20261201T000000_1Z.xml.gz',
            junit_xml('2026-12-01T00:00:00+00:00', [('scripts.test_n', 'test_n', 2.0, 'pass')]),
        )
        cells = ccb.measure(project, project).cells
        assert tuple(cells) == ('tests', 'tests/scripts')
        assert [cost.test for cost in cells['tests/scripts'][SMALL].top] == ['tests/scripts/test_n.py::test_n']
        assert all(cell.tests == 0 for cell in cells['tests'].values())

    def test_an_inherited_method_takes_its_modules_class_and_is_counted(self, tmp_path):
        project = git_tree(tmp_path / 'inherit', {
            'orchestrator/orchestrator.yaml': '', INHERIT: _TEST_INHERIT,
        })
        write_gz(
            project / 'data' / 'verify-logs' / 'T1' / 'attempt-1.orchestrator.junit-20261201T000000_1Z.xml.gz',
            junit_xml('2026-12-01T00:00:00+00:00', [
                ('tests.test_inherit.TestChild', 'test_inherited', 2.0, 'pass'),
                ('tests.test_inherit.TestChild', 'test_own', 1.0, 'pass'),
            ]),
        )
        measured = ccb.measure(project, project)
        cells = measured.cells['orchestrator']
        assert set(_top(cells[MEDIUM])) == {f'{INHERIT}::TestChild::test_inherited'}
        assert set(_top(cells[HOST])) == {f'{INHERIT}::TestChild::test_own'}
        assert measured.module_class_fallback == 1

    def test_no_test_of_a_tree_without_inheritance_is_classed_by_fallback(self, baseline):
        assert baseline.module_class_fallback == 0

    def test_every_module_carries_every_class_with_explicit_zero_cells(self, baseline):
        assert tuple(baseline.cells) == MODULES
        assert all(tuple(classes) == tuple(CostClass) for classes in baseline.cells.values())
        assert baseline.cells['tests/scripts'][LARGE] == ccb.ClassCell(
            tests=0, case_seconds=0.0, p50_s=None, p90_s=None, top=(),
        )


class TestCellStatistics:
    def test_p50_and_inclusive_p90_of_the_cells_medians(self, baseline):
        small = baseline.cells['orchestrator'][SMALL]
        assert (small.p50_s, small.p90_s) == (6.0, 10.0)

    def test_a_lone_test_is_its_own_p50_and_p90(self, baseline):
        medium = baseline.cells['orchestrator'][MEDIUM]
        assert (medium.p50_s, medium.p90_s) == (3.0, 3.0)

    def test_top_is_the_ten_costliest_by_per_pass_seconds(self, baseline):
        top = baseline.cells['orchestrator'][SMALL].top
        assert [cost.test for cost in top] == [f'{PLAIN}::test_f{n:02d}' for n in range(11, 1, -1)]
        assert top[0] == ccb.PassCost(test=f'{PLAIN}::test_f11', case_seconds=11.0, runs=1, total_s=11.0)

    def test_a_per_pass_tie_orders_by_name_not_by_window_total(self, baseline):
        h1, h2 = baseline.cells['orchestrator'][HOST].top
        assert (h1.test, h1.runs, h1.total_s) == (f'{MIX}::TestHosted::test_h1', 1, 2.0)
        assert (h2.test, h2.runs, h2.total_s) == (f'{MIX}::TestHosted::test_h2', 2, 4.0)


class TestProvenance:
    def test_a_case_naming_an_undefined_function_is_unresolved_and_in_no_cell(self, baseline):
        assert baseline.unresolved == 1
        named = {cost.test for classes in baseline.cells.values() for cell in classes.values() for cost in cell.top}
        assert not [name for name in named if 'test_gone' in name]

    def test_an_unreadable_junit_file_is_one_unresolved_record(self, tmp_path):
        project = git_tree(tmp_path / 'corrupt', {
            'orchestrator/orchestrator.yaml': '', 'orchestrator/tests/test_one.py': 'def test_one():\n    pass\n',
        })
        logs = project / 'data' / 'verify-logs' / 'T1'
        write_gz(
            logs / 'attempt-1.orchestrator.junit-20261201T000000_1Z.xml.gz',
            junit_xml('2026-12-01T00:00:00+00:00', [('tests.test_one', 'test_one', 2.0, 'pass')]),
        )
        (logs / 'attempt-2.orchestrator.junit-20261202T000000_1Z.xml.gz').write_bytes(b'not gzip')
        measured = ccb.measure(project, project)
        assert (measured.unresolved, measured.window.artefacts) == (1, 2)
        assert measured.cells['orchestrator'][SMALL].tests == 1

    def test_a_test_under_no_verify_module_is_unattributed(self, baseline):
        assert baseline.unattributed == 1
        assert sum(cell.tests for classes in baseline.cells.values() for cell in classes.values()) == 16

    def test_the_measured_trees_head_commit_is_recorded(self, root, baseline):
        assert baseline.measured_tree_sha == _head(root)

    def test_the_window_and_runs_read(self, baseline):
        window = baseline.window
        assert (window.artefacts, window.first, window.last) == (5, '2026-12-01T00:00:00Z', '2026-12-05T00:00:00Z')
        assert baseline.runs == 5


LABELS = ('small', 'medium', 'large', 'host')
MEASURED_ON = '2026-12-05'


def _document(baseline: ccb.Baseline) -> dict:
    return json.loads(ccb.render_json(baseline, measured_on=MEASURED_ON))


def _with_cell(baseline: ccb.Baseline, module: str, cost_class: CostClass, cell: ccb.ClassCell) -> ccb.Baseline:
    cells = {name: dict(classes) for name, classes in baseline.cells.items()}
    cells[module][cost_class] = cell
    return replace(baseline, cells=MappingProxyType({name: MappingProxyType(classes) for name, classes in cells.items()}))


class TestRenderJson:
    def test_a_design_note_and_a_schema_version(self, baseline):
        document = _document(baseline)
        assert isinstance(document['_README'], str) and document['_README']
        assert document['schema_version'] == 1

    def test_the_evidence_block_matches_the_baseline(self, root, baseline):
        assert _document(baseline)['evidence'] == {
            'pattern': baseline.window.pattern,
            'artefacts': 5,
            'first': '2026-12-01T00:00:00Z',
            'last': '2026-12-05T00:00:00Z',
            'runs': 5,
            'unresolved_records': 1,
            'unattributed_tests': 1,
            'module_class_fallback_tests': 0,
            'measured_tree_sha': _head(root),
            'measured_on': MEASURED_ON,
        }

    def test_every_module_carries_every_class_label(self, baseline):
        modules = _document(baseline)['modules']
        assert sorted(modules) == list(MODULES)
        assert all(sorted(classes) == sorted(LABELS) for classes in modules.values())
        host = modules['orchestrator']['host']
        assert {key: host[key] for key in ('tests', 'case_seconds', 'p50_s', 'p90_s')} == {
            'tests': 2, 'case_seconds': 4.0, 'p50_s': 2.0, 'p90_s': 2.0,
        }
        assert host['top'][1] == {
            'test': f'{MIX}::TestHosted::test_h2', 'case_seconds': 2.0, 'runs': 2, 'total_s': 4.0,
        }
        assert modules['scripts']['large'] == {
            'tests': 0, 'case_seconds': 0.0, 'p50_s': None, 'p90_s': None, 'top': [],
        }

    def test_seconds_are_rounded_to_three_decimals(self, baseline):
        cell = ccb.ClassCell(
            tests=1, case_seconds=1.23456, p50_s=1.23456, p90_s=1.23456,
            top=(ccb.PassCost(test='t', case_seconds=1.23456, runs=2, total_s=2.46912),),
        )
        rendered = _document(_with_cell(baseline, 'scripts', SMALL, cell))['modules']['scripts']['small']
        assert rendered == {
            'tests': 1, 'case_seconds': 1.235, 'p50_s': 1.235, 'p90_s': 1.235,
            'top': [{'test': 't', 'case_seconds': 1.235, 'runs': 2, 'total_s': 2.469}],
        }

    def test_the_ratchet_block_is_each_cells_case_seconds(self, baseline):
        document = _document(baseline)
        modules, ratchet = document['modules'], document['ratchet']
        assert {m: sorted(classes) for m, classes in ratchet.items()} == {
            m: sorted(classes) for m, classes in modules.items()
        }
        assert all(
            ratchet[m][c] == modules[m][c]['case_seconds'] for m in modules for c in modules[m]
        )
        assert ratchet['orchestrator'] == {'small': 66.0, 'medium': 3.0, 'large': 6.0, 'host': 4.0}

    def test_rendering_is_deterministic(self, baseline):
        once = ccb.render_json(baseline, measured_on=MEASURED_ON)
        assert once == ccb.render_json(baseline, measured_on=MEASURED_ON)
        assert once.endswith('\n')


COMMAND = 'python scripts/cost_class_baseline.py --root R --tree T --date 2026-12-05'


def _tables(text: str) -> dict[str, list[list[str]]]:
    """Each markdown table's body rows, keyed by its header's first cell."""
    tables: dict[str, list[list[str]]] = {}
    block: list[list[str]] = []
    for line in [*text.splitlines(), '']:
        if line.startswith('|'):
            block.append([cell.strip() for cell in line.strip().strip('|').split('|')])
        elif block:
            tables[block[0][0]] = block[2:]
            block = []
    return tables


@pytest.fixture(scope='module')
def summary(baseline: ccb.Baseline) -> dict[str, list[list[str]]]:
    return _tables(ccb.render_summary(baseline, measured_on=MEASURED_ON, command=COMMAND))


class TestRenderSummary:
    def test_the_header_names_the_date_command_tree_commit_and_window(self, root, baseline):
        text = ccb.render_summary(baseline, measured_on=MEASURED_ON, command=COMMAND)
        assert MEASURED_ON in text and COMMAND in text and f'`{_head(root)}`' in text
        assert baseline.window.pattern in text and '2026-12-01T00:00:00Z' in text

    @pytest.mark.parametrize('fact', ['2026-11-04', 'task 8398', 'never timed'])
    def test_a_fact_the_design_note_states_is_stated_once(self, baseline, fact):
        assert fact in ccb.BASELINE_README
        assert ccb.render_summary(baseline, measured_on=MEASURED_ON, command=COMMAND).count(fact) == 1

    def test_one_module_row_per_verify_module_with_a_total(self, summary):
        rows = {row[0]: row[1:] for row in summary['module']}
        assert list(rows) == list(MODULES)
        assert rows['orchestrator'] == ['11', '66.000', '1', '3.000', '1', '6.000', '2', '4.000', '15', '79.000']
        assert rows['tests/scripts'] == ['1', '3.000', '0', '0.000', '0', '0.000', '0', '0.000', '1', '3.000']
        assert rows['scripts'][-2:] == ['0', '0.000']

    def test_one_class_row_per_class_pooled_across_modules(self, summary):
        rows = {row[0]: row[1:] for row in summary['class']}
        assert list(rows) == list(LABELS)
        assert rows['small'] == ['12', '69.000', '84.1%', '5.500', '9.900']
        assert rows['medium'] == ['1', '3.000', '3.7%', '3.000', '3.000']
        assert rows['large'] == ['1', '6.000', '7.3%', '6.000', '6.000']
        assert rows['host'] == ['2', '4.000', '4.9%', '2.000', '2.000']
        assert sum(float(row[3].rstrip('%')) for row in summary['class']) == pytest.approx(100.0, abs=0.2)

    def test_a_class_no_test_declares_has_no_spread(self, tmp_path):
        project = git_tree(tmp_path / 'one', {
            'orchestrator/orchestrator.yaml': '', 'orchestrator/tests/test_one.py': 'def test_one():\n    pass\n',
        })
        write_gz(
            project / 'data' / 'verify-logs' / 'T1' / 'attempt-1.orchestrator.junit-20261201T000000_1Z.xml.gz',
            junit_xml('2026-12-01T00:00:00+00:00', [('tests.test_one', 'test_one', 2.0, 'pass')]),
        )
        text = ccb.render_summary(ccb.measure(project, project), measured_on=MEASURED_ON, command=COMMAND)
        rows = {row[0]: row[1:] for row in _tables(text)['class']}
        assert rows['small'] == ['1', '2.000', '100.0%', '2.000', '2.000']
        assert rows['host'] == ['0', '0.000', '0.0%', '—', '—']

    def test_the_suite_wide_top_ten_names_module_and_class(self, summary):
        rows = summary['rank']
        assert [row[0] for row in rows] == [str(n) for n in range(1, 11)]
        assert [row[1].strip('`') for row in rows] == [
            *(f'{PLAIN}::test_f{n:02d}' for n in (11, 10, 9, 8, 7)),
            f'{MIX}::test_big',
            *(f'{PLAIN}::test_f{n:02d}' for n in (6, 5, 4)),
            f'{MIX}::test_unmarked',
        ]
        assert rows[5][2:] == ['orchestrator', 'large', '6.000', '3', '18.000']


def _argv(root: Path, tree: Path, *extra: str) -> list[str]:
    return ['--root', str(root), '--tree', str(tree), '--date', MEASURED_ON, *extra]


class TestMain:
    def test_writes_both_outputs_at_their_default_paths(self, tmp_path, capsys):
        project = baseline_project(tmp_path / 'project')
        assert ccb.main(_argv(project, project)) == 0
        written = project / 'orchestrator' / 'tests' / 'cost_class_baseline.json'
        summary_md = project / 'plans' / 'quality-metrics' / f'cost-class-baseline-{MEASURED_ON}.md'
        assert written.read_text() == ccb.render_json(ccb.measure(project, project), measured_on=MEASURED_ON)
        assert _tables(summary_md.read_text())['module']
        out = capsys.readouterr().out
        assert str(written) in out and str(summary_md) in out

    def test_json_and_summary_override_the_paths(self, root, tmp_path):
        json_path, summary_path = tmp_path / 'b.json', tmp_path / 'deep' / 's.md'
        assert ccb.main(_argv(root, root, '--json', str(json_path), '--summary', str(summary_path))) == 0
        assert json.loads(json_path.read_text())['schema_version'] == 1
        assert summary_path.is_file()
        assert not (root / 'orchestrator' / 'tests' / 'cost_class_baseline.json').exists()

    def test_an_archive_free_root_is_refused_naming_the_pattern(self, root, tmp_path, capsys):
        empty = tmp_path / 'empty'
        empty.mkdir()
        outputs = ('--json', str(tmp_path / 'b.json'), '--summary', str(tmp_path / 's.md'))
        assert ccb.main(_argv(empty, root, *outputs)) == 2
        err = capsys.readouterr().err
        assert err.startswith('cost_class_baseline:') and ARCHIVED_JUNIT in err and str(empty) in err
        assert not list(tmp_path.glob('*.json')) and not list(tmp_path.glob('*.md'))

    def test_a_tree_no_archived_test_resolves_into_is_refused(self, root, tmp_path, capsys):
        other = git_tree(tmp_path / 'other', {
            'orchestrator/orchestrator.yaml': '', 'orchestrator/tests/test_other.py': 'def test_o():\n    pass\n',
        })
        assert ccb.main(_argv(root, other)) == 2
        assert ARCHIVED_JUNIT in capsys.readouterr().err
        assert not (other / 'orchestrator' / 'tests' / 'cost_class_baseline.json').exists()
        assert not (other / 'plans').exists()

    def test_tree_is_required_so_no_default_output_lands_in_the_root(self, root, capsys):
        with pytest.raises(SystemExit) as exited:
            ccb.main(['--root', str(root), '--date', MEASURED_ON])
        assert exited.value.code == 2
        assert '--tree' in capsys.readouterr().err
        assert not (root / 'orchestrator' / 'tests' / 'cost_class_baseline.json').exists()
        assert not (root / 'plans').exists()

    @pytest.mark.parametrize('flag', ['--root', '--tree'])
    def test_a_missing_directory_is_refused(self, root, tmp_path, flag, capsys):
        missing = tmp_path / 'missing'
        argv = _argv(missing if flag == '--root' else root, missing if flag == '--tree' else root)
        assert ccb.main(argv) == 2
        assert f'{flag} {missing}' in capsys.readouterr().err
