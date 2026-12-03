"""scripts/cost_class_census.py: summarise a cost-class census and apply its marks.

Rows are the JSONL lines df_pytest_cost_class.py writes under
DF_COST_CLASS_CENSUS. Everything here is tmp_path files and in-memory rows.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from cost_class_census import apply_edits, main, plan_marks, read_rows, summarize
from shared.pytest_mark_grammar import marker_name, pytestmark_elements

from df_pytest_cost_class import CostClass

SMALL, MEDIUM, LARGE, HOST = CostClass.SMALL, CostClass.MEDIUM, CostClass.LARGE, CostClass.HOST


def _row(path: Path, nodeid: str, required: str, declared: str = 'small') -> dict[str, object]:
    return {'nodeid': nodeid, 'path': str(path), 'declared': declared, 'required': required, 'calls': []}


def _write_census(census: Path, leg: str, worker: str, rows: list[dict[str, object]]) -> None:
    sink = census / leg / f'{worker}-1.jsonl'
    sink.parent.mkdir(parents=True, exist_ok=True)
    with sink.open('a', encoding='utf-8') as stream:
        stream.writelines(json.dumps(row) + '\n' for row in rows)


def _module_marks(source: str) -> list[str]:
    return [name for name in map(marker_name, pytestmark_elements(ast.parse(source).body)) if name]


def _apply(source: str, needs: dict[str, CostClass]) -> str:
    plan = plan_marks(source, needs)
    assert plan.unlocated == ()
    return apply_edits(source, plan.edits)


class TestSummarize:
    def test_the_max_required_class_wins_per_item_and_per_file(self, tmp_path: Path) -> None:
        test_file = tmp_path / 'orchestrator' / 'tests' / 'test_a.py'
        rows = [
            _row(test_file, 'tests/test_a.py::test_one', 'small'),
            _row(test_file, 'tests/test_a.py::test_one', 'medium'),
            _row(test_file, 'tests/test_a.py::test_two', 'small'),
        ]
        assert summarize(rows, repo_root=tmp_path) == {
            'orchestrator': {
                'small': {'items': 1, 'files': 0}, 'medium': {'items': 1, 'files': 1},
                'large': {'items': 0, 'files': 0}, 'host': {'items': 0, 'files': 0},
            },
        }

    def test_a_declared_class_counts_when_it_exceeds_the_observed_one(self, tmp_path: Path) -> None:
        rows = [_row(tmp_path / 'shared' / 'tests' / 'test_s.py', 'tests/test_s.py::test_s', 'small', 'large')]
        assert summarize(rows, repo_root=tmp_path)['shared']['large'] == {'items': 1, 'files': 1}

    @pytest.mark.parametrize(('relpath', 'package'), [
        ('orchestrator/tests/test_x.py', 'orchestrator'),
        ('fused-memory/tests/sub/test_x.py', 'fused-memory'),
        ('client-feed/tests/test_x.py', 'client-feed'),
        ('tests/scripts/test_x.py', 'tests/scripts'),
        ('tests/repo_guards/test_x.py', 'tests/repo_guards'),
        ('scripts/tests/test_x.py', 'scripts/tests'),
    ])
    def test_each_file_belongs_to_its_package(self, tmp_path: Path, relpath: str, package: str) -> None:
        rows = [_row(tmp_path / relpath, f'{relpath}::test_x', 'small')]
        assert set(summarize(rows, repo_root=tmp_path)) == {package}

    def test_main_prints_a_table_and_a_json_form(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        census = tmp_path / 'census'
        test_file = tmp_path / 'repo' / 'cockpit' / 'tests' / 'test_c.py'
        _write_census(census, 'cockpit', 'gw0', [_row(test_file, 'tests/test_c.py::test_c', 'medium')])
        _write_census(census, 'cockpit', 'gw1', [_row(test_file, 'tests/test_c.py::test_d', 'small')])
        assert main(['summarize', str(census), '--repo-root', str(tmp_path / 'repo')]) == 0
        table = capsys.readouterr().out
        assert 'cockpit' in table and 'medium' in table
        assert main(['summarize', str(census), '--repo-root', str(tmp_path / 'repo'), '--json']) == 0
        assert json.loads(capsys.readouterr().out)['cockpit']['medium'] == {'items': 1, 'files': 1}


_PLAIN = '''"""A test module."""
from pathlib import Path

import pytest


def test_a():
    pass


def test_b():
    pass
'''


class TestModuleMedium:
    def test_a_medium_file_gains_a_module_mark_after_its_imports(self) -> None:
        assert _apply(_PLAIN, {'test_a': MEDIUM, 'test_b': SMALL}) == _PLAIN.replace(
            'import pytest\n', 'import pytest\n\npytestmark = pytest.mark.medium\n',
        )

    def test_a_missing_pytest_import_is_added(self) -> None:
        source = _PLAIN.replace('import pytest\n', '')
        result = _apply(source, {'test_a': MEDIUM})
        tree = ast.parse(result)
        assert any(isinstance(node, ast.Import) and node.names[0].name == 'pytest' for node in tree.body)
        assert _module_marks(result) == ['medium']

    def test_a_single_existing_pytestmark_becomes_a_list_keeping_it(self) -> None:
        source = _PLAIN + '\npytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)\n'
        assert _apply(source, {'test_a': MEDIUM}) == _PLAIN + (
            '\npytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]\n'
        )

    def test_a_one_line_list_gains_the_element_before_its_bracket(self) -> None:
        source = _PLAIN + "\npytestmark = [pytest.mark.slow, pytest.mark.xdist_group('g')]\n"
        assert _apply(source, {'test_a': MEDIUM}) == _PLAIN + (
            "\npytestmark = [pytest.mark.slow, pytest.mark.xdist_group('g'), pytest.mark.medium]\n"
        )

    def test_a_multi_line_list_keeps_its_formatting(self) -> None:
        source = _PLAIN + "\npytestmark = [\n    pytest.mark.slow,\n    pytest.mark.timeout(  # keep\n        5,\n    ),\n]\n"
        assert _apply(source, {'test_a': MEDIUM}) == _PLAIN + (
            "\npytestmark = [\n    pytest.mark.slow,\n    pytest.mark.timeout(  # keep\n        5,\n    ),\n"
            '    pytest.mark.medium,\n]\n'
        )


_DECORATED = '''import pytest


@pytest.mark.parametrize('x', [1, 2])
def test_p(x):
    pass


class TestK:
    @pytest.mark.slow
    def test_m(self):
        pass

    async def test_async(self):
        pass


async def test_top():
    pass


def test_small():
    pass
'''


class TestOffGateMarks:
    def test_large_and_host_items_get_a_decorator_above_any_existing_one(self) -> None:
        result = _apply(_DECORATED, {
            'test_p': LARGE, 'TestK::test_m': LARGE, 'TestK::test_async': HOST, 'test_top': LARGE, 'test_small': SMALL,
        })
        assert result == (
            _DECORATED
            .replace("@pytest.mark.parametrize('x'", "@pytest.mark.large\n@pytest.mark.parametrize('x'")
            .replace('    @pytest.mark.slow\n', '    @pytest.mark.large\n    @pytest.mark.slow\n')
            .replace('    async def test_async', '    @pytest.mark.host\n    async def test_async')
            .replace('\nasync def test_top', '\n@pytest.mark.large\nasync def test_top')
        )
        assert _module_marks(result) == []

    @pytest.mark.parametrize('cost_class', [LARGE, HOST])
    def test_a_file_whose_every_item_is_off_gate_is_marked_at_module_level(self, cost_class: CostClass) -> None:
        result = _apply(_PLAIN, {'test_a': cost_class, 'test_b': cost_class})
        assert _module_marks(result) == [cost_class.label]
        assert result.count('@pytest.mark.') == 0

    def test_a_mixed_file_gets_module_medium_and_per_function_large(self) -> None:
        result = _apply(_PLAIN, {'test_a': MEDIUM, 'test_b': LARGE})
        assert _module_marks(result) == ['medium']
        assert '@pytest.mark.large\ndef test_b' in result
        assert '@pytest.mark.large\ndef test_a' not in result


class TestIdempotenceAndReporting:
    def test_re_applying_changes_nothing(self) -> None:
        needs = {'test_p': LARGE, 'TestK::test_m': MEDIUM, 'TestK::test_async': HOST, 'test_top': SMALL, 'test_small': SMALL}
        once = _apply(_DECORATED, needs)
        assert plan_marks(once, needs).edits == ()

    def test_a_mark_never_lowers_a_declared_class(self) -> None:
        source = _DECORATED.replace('async def test_top', '@pytest.mark.host\nasync def test_top')
        assert plan_marks(source, {'test_top': LARGE}).edits == ()
        module_large = _PLAIN + '\npytestmark = pytest.mark.large\n'
        assert plan_marks(module_large, {'test_a': MEDIUM}).edits == ()

    def test_an_unlocatable_item_is_reported(self) -> None:
        assert plan_marks(_PLAIN, {'test_gone': MEDIUM, 'TestK::test_m': LARGE}).unlocated == ('TestK::test_m', 'test_gone')

    def test_main_apply_marks_files_from_their_census_rows(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        repo = tmp_path / 'repo'
        test_file = repo / 'orchestrator' / 'tests' / 'test_k.py'
        test_file.parent.mkdir(parents=True)
        test_file.write_text(_DECORATED)
        census = tmp_path / 'census'
        _write_census(census, 'orchestrator', 'gw0', [
            _row(test_file, 'tests/test_k.py::test_p[1]', 'small'),
            _row(test_file, 'tests/test_k.py::test_small', 'small'),
        ])
        _write_census(census, 'orchestrator', 'gw1', [
            _row(test_file, 'tests/test_k.py::test_p[2]', 'large'),
            _row(test_file, 'tests/test_k.py::TestK::test_gone', 'medium'),
        ])
        assert main(['apply', str(census), '--dry-run']) == 1
        assert test_file.read_text() == _DECORATED
        assert 'TestK::test_gone' in capsys.readouterr().out
        assert main(['apply', str(census)]) == 1
        assert "@pytest.mark.large\n@pytest.mark.parametrize('x'" in test_file.read_text()
        assert _module_marks(test_file.read_text()) == ['medium']


def test_an_xdist_group_suffix_names_the_same_item(tmp_path: Path) -> None:
    test_file = tmp_path / 'repo' / 'shared' / 'tests' / 'test_g.py'
    test_file.parent.mkdir(parents=True)
    test_file.write_text(_PLAIN)
    census = tmp_path / 'census'
    _write_census(census, 'shared', 'gw0', [
        _row(test_file, 'tests/test_g.py::test_a@heavy_group', 'medium'),
        _row(test_file, 'tests/test_g.py::test_b[x]@heavy_group', 'small'),
    ])
    _write_census(census, 'shared', 'main', [_row(test_file, 'tests/test_g.py::test_a', 'small')])
    assert main(['apply', str(census)]) == 0
    assert _module_marks(test_file.read_text()) == ['medium']
    assert summarize(read_rows(census), repo_root=tmp_path / 'repo')['shared']['medium'] == {'items': 1, 'files': 1}
