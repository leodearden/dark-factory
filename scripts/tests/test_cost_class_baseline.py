"""scripts/cost_class_baseline.py: what each test cost class costs per verify module, from archived junit."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import cost_class_baseline as ccb
import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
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

    def test_a_test_under_no_verify_module_is_unattributed(self, baseline):
        assert baseline.unattributed == 1
        assert sum(cell.tests for classes in baseline.cells.values() for cell in classes.values()) == 16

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

    def test_the_evidence_block_matches_the_baseline(self, baseline):
        assert _document(baseline)['evidence'] == {
            'pattern': baseline.window.pattern,
            'artefacts': 5,
            'first': '2026-12-01T00:00:00Z',
            'last': '2026-12-05T00:00:00Z',
            'runs': 5,
            'unresolved_testcases': 1,
            'unattributed_tests': 1,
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
