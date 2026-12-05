"""The cost-class pytest wiring end to end, through in-process inner sessions.

Each inner session arms ``df_pytest_cost_class`` from its own conftest, exactly
as a test root does. The inner tests really spawn ``true``, so the module is
medium and stays on the gate; the one xdist case is a real nested pytest and is
marked large.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from nested_pytest_session import run_nested_pytest

from df_pytest_cost_class import CENSUS_ENV, MODE_ENV, VERIFY_ROLE_ENV
from df_verify_cache_plugin import ENFORCE_ENV as VERIFY_CACHE_ENFORCE_ENV

pytestmark = pytest.mark.medium

_ARMING_CONFTEST = (
    'import df_pytest_cost_class\n'
    '\n'
    '\n'
    'def pytest_configure(config):\n'
    '    df_pytest_cost_class.arm_cost_class_enforcement(config)\n'
)
_INI = (
    '[pytest]\n'
    'asyncio_default_fixture_loop_scope = function\n'
    'markers =\n'
    '    medium: cost class\n'
    '    large: cost class\n'
    '    host: cost class\n'
    '    integration: off-gate bucket\n'
)
_SPAWN = "subprocess.run(['true'], check=False)"


@pytest.fixture
def inner(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    for name in (MODE_ENV, VERIFY_ROLE_ENV, CENSUS_ENV):
        monkeypatch.delenv(name, raising=False)
    pytester.makeconftest(_ARMING_CONFTEST)
    pytester.makeini(_INI)
    return pytester


def _module(*body: str) -> str:
    return 'import subprocess\n\nimport pytest\n\nimport df_pytest_cost_class\n\n\n' + '\n\n'.join(body) + '\n'


class TestRaiseMode:
    @pytest.fixture(autouse=True)
    def _raise(self, inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(MODE_ENV, 'raise')

    def test_an_unmarked_spawn_fails_with_the_violation_message(self, inner: pytest.Pytester) -> None:
        inner.makepyfile(test_inner=_module(f'def test_spawns():\n    {_SPAWN}'))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(['*test_spawns*small*spawn `true` requires medium*'])

    @pytest.mark.parametrize('marking', [
        '@pytest.mark.medium\ndef test_spawns():',
        'pytestmark = pytest.mark.medium\n\n\ndef test_spawns():',
    ], ids=['decorator', 'module-pytestmark'])
    def test_a_medium_mark_admits_the_spawn(self, inner: pytest.Pytester, marking: str) -> None:
        inner.makepyfile(test_inner=_module(f'{marking}\n    {_SPAWN}'))
        inner.runpytest_inprocess().assert_outcomes(passed=1)

    def test_a_swallowed_violation_still_fails_the_test(self, inner: pytest.Pytester) -> None:
        inner.makepyfile(test_inner=_module(
            f'def test_swallows():\n    try:\n        {_SPAWN}\n    except Exception:\n        pass',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(failed=1)
        result.stdout.fnmatch_lines(['*CostClassViolation*', '*spawn `true` requires medium*'])

    def test_a_function_fixture_spawn_charges_its_requester_only(self, inner: pytest.Pytester) -> None:
        inner.makepyfile(test_inner=_module(
            f'@pytest.fixture\ndef spawned():\n    {_SPAWN}',
            'def test_requests(spawned):\n    pass',
            'def test_does_not():\n    pass',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, errors=1)
        result.stdout.fnmatch_lines(['*ERROR at setup of test_requests*'])

    @pytest.mark.parametrize('order', [('test_one', 'test_two'), ('test_two', 'test_one')])
    def test_a_session_fixture_spawn_charges_every_requester_whatever_the_order(
        self, inner: pytest.Pytester, order: tuple[str, str],
    ) -> None:
        inner.makepyfile(test_inner=_module(
            f"@pytest.fixture(scope='session')\ndef shared_tree():\n    {_SPAWN}\n    return 'built'",
            *(f'def {name}(shared_tree):\n    pass' for name in order),
            "@pytest.mark.medium\ndef test_marked(shared_tree):\n    assert shared_tree == 'built'",
            'def test_unrelated():\n    pass',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=2, errors=2)
        result.stdout.fnmatch_lines_random([
            '*ERROR at setup of test_one*', '*ERROR at setup of test_two*',
        ])
        assert result.stdout.str().count('fixture:shared_tree') >= 2

    @pytest.mark.parametrize('order', [('test_a.py', 'test_b.py'), ('test_b.py', 'test_a.py')])
    def test_same_named_module_fixtures_charge_only_their_own_modules_tests(
        self, inner: pytest.Pytester, order: tuple[str, str],
    ) -> None:
        inner.makepyfile(
            test_a=_module(
                'pytestmark = pytest.mark.medium',
                f"@pytest.fixture(scope='module')\ndef built():\n    {_SPAWN}",
                'def test_a(built):\n    pass',
            ),
            test_b=_module(
                "@pytest.fixture(scope='module')\ndef built():\n    return 'quiet'",
                'def test_b(built):\n    pass',
            ),
        )
        inner.runpytest_inprocess(*order).assert_outcomes(passed=2)

    def test_a_directory_conftest_fixture_charges_the_tests_under_that_directory_only(
        self, inner: pytest.Pytester,
    ) -> None:
        for directory in ('costly', 'quiet'):
            inner.mkpydir(directory)
        (inner.path / 'costly' / 'conftest.py').write_text(
            f"import subprocess\n\nimport pytest\n\n\n@pytest.fixture(scope='session')\ndef built():\n    {_SPAWN}\n"
        )
        (inner.path / 'quiet' / 'conftest.py').write_text(
            "import pytest\n\n\n@pytest.fixture(scope='session')\ndef built():\n    return 'quiet'\n"
        )
        (inner.path / 'costly' / 'test_costly.py').write_text(_module('def test_costly(built):\n    pass'))
        (inner.path / 'quiet' / 'test_quiet.py').write_text(_module('def test_quiet(built):\n    pass'))
        result = inner.runpytest_inprocess('costly', 'quiet')
        result.assert_outcomes(passed=1, errors=1)
        result.stdout.fnmatch_lines(['*ERROR at setup of test_costly*'])

    def test_each_param_of_a_wide_fixture_charges_only_its_own_items(self, inner: pytest.Pytester) -> None:
        inner.makepyfile(test_inner=_module(
            "@pytest.fixture(scope='module', params=['spawns', 'quiet'])\n"
            f"def built(request):\n    if request.param == 'spawns':\n        {_SPAWN}",
            'def test_built(built):\n    pass',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, errors=1)
        result.stdout.fnmatch_lines(['*ERROR at setup of test_built?spawns?*'])

    def test_an_override_is_charged_its_overridden_fixture_only_when_it_requests_it(
        self, inner: pytest.Pytester,
    ) -> None:
        inner.makeconftest(
            _ARMING_CONFTEST + '\n\nimport subprocess\n\nimport pytest\n\n\n'
            f"@pytest.fixture(scope='session')\ndef built():\n    {_SPAWN}\n    return 'base'\n"
        )
        inner.makepyfile(
            test_extends=_module(
                "@pytest.fixture(scope='module')\ndef built(built):\n    return built + '+'",
                'def test_extends(built):\n    pass',
            ),
            test_overrides=_module(
                "@pytest.fixture(scope='module')\ndef built():\n    return 'own'",
                'def test_overrides(built):\n    pass',
            ),
        )
        result = inner.runpytest_inprocess('test_extends.py', 'test_overrides.py')
        result.assert_outcomes(passed=1, errors=1)
        result.stdout.fnmatch_lines(['*ERROR at setup of test_extends*'])

    @pytest.mark.parametrize('order', [('test_marked', 'test_unmarked'), ('test_unmarked', 'test_marked')])
    def test_a_wide_fixture_got_mid_test_charges_every_getter_whatever_the_order(
        self, inner: pytest.Pytester, order: tuple[str, str],
    ) -> None:
        bodies = {
            'test_marked': "@pytest.mark.medium\ndef test_marked(request):\n    request.getfixturevalue('built')",
            'test_unmarked': "def test_unmarked(request):\n    request.getfixturevalue('built')",
        }
        inner.makepyfile(test_inner=_module(
            f"@pytest.fixture(scope='module')\ndef built():\n    {_SPAWN}",
            *(bodies[name] for name in order),
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(['*test_unmarked via fixture:built is small*'])

    def test_teardown_calls_are_not_charged(self, inner: pytest.Pytester) -> None:
        inner.makepyfile(test_inner=_module(
            f'@pytest.fixture\ndef tidies():\n    yield\n    {_SPAWN}',
            'def test_tidied(tidies):\n    pass',
        ))
        inner.runpytest_inprocess().assert_outcomes(passed=1)

    def test_a_collection_prebuild_charges_every_requester_of_its_fixture(
        self, inner: pytest.Pytester,
    ) -> None:
        inner.makeconftest(
            _ARMING_CONFTEST
            + '\n\ndef pytest_collection_finish(session):\n'
            "    with df_pytest_cost_class.charge_to_fixture(session.config, 'tree'):\n"
            "        import subprocess\n"
            f'        {_SPAWN}\n'
            '\n\nimport pytest\n\n\n'
            "@pytest.fixture(scope='session')\ndef tree():\n    return 'parsed'\n"
        )
        inner.makepyfile(test_inner=_module(
            'def test_reads_tree(tree):\n    pass',
            'def test_also_reads_tree(tree):\n    pass',
            'def test_no_tree():\n    pass',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, errors=2)
        assert result.stdout.str().count('fixture:tree') >= 2

    def test_arming_twice_in_one_session_is_a_no_op(self, inner: pytest.Pytester) -> None:
        inner.mkpydir('sub')
        (inner.path / 'sub' / 'conftest.py').write_text(_ARMING_CONFTEST)
        (inner.path / 'sub' / 'test_sub.py').write_text(_module(
            f'@pytest.mark.medium\ndef test_marked():\n    {_SPAWN}',
            f'def test_unmarked():\n    {_SPAWN}',
        ))
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, failed=1)
        assert 'already registered' not in result.stdout.str() + result.stderr.str()


def test_warn_mode_passes_and_reports_the_warning(inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MODE_ENV, 'warn')
    inner.makepyfile(test_inner=_module(f'def test_spawns():\n    {_SPAWN}'))
    result = inner.runpytest_inprocess()
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(['*CostClassWarning*requires medium*'])


def test_an_unknown_mode_is_a_usage_error_naming_the_variable(
    inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MODE_ENV, 'loud')
    inner.makepyfile(test_inner=_module('def test_nothing():\n    pass'))
    result = inner.runpytest_inprocess()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert MODE_ENV in result.stderr.str()


@pytest.mark.parametrize('mode', ['off', 'warn', 'raise'])
def test_the_census_writes_one_row_per_executed_item_under_every_mode(
    inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str,
) -> None:
    census = tmp_path / 'census'
    census.mkdir()
    monkeypatch.setenv(MODE_ENV, mode)
    monkeypatch.setenv(CENSUS_ENV, str(census))
    test_file = inner.makepyfile(test_census=_module(
        f"@pytest.fixture(scope='session')\ndef tree():\n    {_SPAWN}",
        f'@pytest.fixture\ndef prepared():\n    {_SPAWN}',
        f'@pytest.mark.medium\ndef test_costly(tree, prepared):\n    {_SPAWN}',
        'def test_quiet():\n    pass',
    ))
    inner.runpytest_inprocess().assert_outcomes(passed=2)
    rows = _census_rows(census)
    assert set(rows) == {'test_costly', 'test_quiet'}
    spawn = {'kind': 'spawn', 'detail': 'true', 'required': 'medium', 'task': None}
    identity = {'classes': [], 'callspec': None, 'outcome': 'passed', 'outcome_phase': None}
    assert rows['test_costly'] | {'calls': None} == identity | {
        'nodeid': f'{test_file.name}::test_costly', 'path': str(test_file), 'function': 'test_costly',
        'declared': 'medium', 'required': 'medium', 'calls': None,
    }
    assert sorted(rows['test_costly']['calls'], key=lambda call: call['via']) == [
        spawn | {'via': 'call'}, spawn | {'via': 'fixture:tree'}, spawn | {'via': 'setup'},
    ]
    assert rows['test_quiet'] == identity | {
        'nodeid': f'{test_file.name}::test_quiet', 'path': str(test_file), 'function': 'test_quiet',
        'declared': 'small', 'required': 'small', 'calls': [],
    }


def _census_rows(census: Path) -> dict[str, dict[str, Any]]:
    """Each census row keyed by its function name and parametrize id, read from structured fields."""
    rows = (row for path in census.glob('*.jsonl') for row in map(json.loads, path.read_text().splitlines()))
    return {row['function'] + (f"[{row['callspec']}]" if row['callspec'] else ''): row for row in rows}


@pytest.fixture
def census(inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    directory = tmp_path / 'census'
    monkeypatch.setenv(MODE_ENV, 'off')
    monkeypatch.setenv(CENSUS_ENV, str(directory))
    return directory


def test_the_census_records_how_each_item_ended_and_in_which_phase(inner: pytest.Pytester, census: Path) -> None:
    inner.makepyfile(test_census=_module(
        "@pytest.mark.skip(reason='not here')\ndef test_skipped_at_setup():\n    pass",
        f"def test_skipped_mid_call():\n    {_SPAWN}\n    pytest.skip('not here')",
        'def test_failed():\n    assert False',
        "@pytest.mark.xfail(reason='known')\ndef test_xfailed():\n    assert False",
        'def test_passed():\n    pass',
    ))
    inner.runpytest_inprocess().assert_outcomes(passed=1, failed=1, skipped=2, xfailed=1)
    ended = {name: (row['outcome'], row['outcome_phase']) for name, row in _census_rows(census).items()}
    assert ended == {
        'test_skipped_at_setup': ('skipped', 'setup'),
        'test_skipped_mid_call': ('skipped', 'call'),
        'test_failed': ('failed', 'call'),
        'test_xfailed': ('xfailed', 'call'),
        'test_passed': ('passed', None),
    }


def test_the_census_names_each_item_by_class_chain_function_and_callspec(
    inner: pytest.Pytester, census: Path,
) -> None:
    inner.makepyfile(test_census=_module(
        "class TestOuter:\n    class TestInner:\n"
        "        @pytest.mark.parametrize('x', ['a', 'b'])\n        def test_m(self, x):\n            pass",
    ))
    inner.runpytest_inprocess().assert_outcomes(passed=2)
    rows = _census_rows(census)
    assert {name: (row['classes'], row['function']) for name, row in rows.items()} == {
        'test_m[a]': (['TestOuter', 'TestInner'], 'test_m'),
        'test_m[b]': (['TestOuter', 'TestInner'], 'test_m'),
    }


def test_the_census_names_the_asyncio_task_each_call_came_from(inner: pytest.Pytester, census: Path) -> None:
    inner.makepyfile(test_census=_module(
        'import asyncio',
        f'async def helper():\n    {_SPAWN}',
        f'@pytest.mark.asyncio\nasync def test_tasks():\n    {_SPAWN}\n    await asyncio.create_task(helper())',
        f'def test_sync():\n    {_SPAWN}',
    ))
    inner.runpytest_inprocess().assert_outcomes(passed=2)
    rows = _census_rows(census)
    assert [call['task'] for call in rows['test_tasks']['calls']] == ['test_tasks', 'helper']
    assert [call['task'] for call in rows['test_sync']['calls']] == [None]


_OBSERVING_CONFTEST = _ARMING_CONFTEST + (
    '    seen = config.stash.setdefault(SEEN, [])\n'
    '    df_pytest_cost_class.add_item_observer(\n'
    '        config, lambda item: lambda call, via: seen.append((item.name, via, call.kind.value)),\n'
    '    )\n'
    '\n\nSEEN = __import__("pytest").StashKey()\n'
    '\n\ndef pytest_unconfigure(config):\n'
    '    import json, pathlib\n'
    "    pathlib.Path(config.rootpath, 'seen.json').write_text(json.dumps(config.stash.get(SEEN, [])))\n"
)


@pytest.mark.parametrize('mode', ['off', 'raise'])
def test_an_item_observer_sees_every_charged_call_with_its_via(
    inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    monkeypatch.setenv(MODE_ENV, mode)
    inner.makeconftest(_OBSERVING_CONFTEST)
    inner.makepyfile(test_inner=_module(
        f"@pytest.fixture(scope='module')\ndef tree():\n    {_SPAWN}",
        f'@pytest.mark.medium\ndef test_costly(tree):\n    {_SPAWN}',
        'def test_quiet():\n    pass',
    ))
    inner.runpytest_inprocess().assert_outcomes(passed=2)
    seen = json.loads((inner.path / 'seen.json').read_text())
    assert sorted(map(tuple, seen)) == [('test_costly', 'call', 'spawn'), ('test_costly', 'fixture:tree', 'spawn')]


def test_an_item_observer_added_before_arming_is_a_usage_error(inner: pytest.Pytester) -> None:
    inner.makeconftest(
        'import df_pytest_cost_class\n\n\ndef pytest_configure(config):\n'
        '    df_pytest_cost_class.add_item_observer(config, lambda item: lambda call, via: None)\n'
    )
    inner.makepyfile(test_inner=_module('def test_nothing():\n    pass'))
    result = inner.runpytest_inprocess()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert 'arm_cost_class_enforcement' in result.stderr.str()


_GATE_REFUSAL_MODULE = (
    'from pathlib import Path\n\nimport pytest\n\n\n'
    "def _ran(name):\n    Path(__file__).with_name(f'ran-{name}').touch()\n\n\n"
    "@pytest.mark.large\ndef test_large():\n    _ran('large')\n\n\n"
    "@pytest.mark.host\ndef test_host():\n    _ran('host')\n\n\n"
    "@pytest.mark.integration\ndef test_integration():\n    _ran('integration')\n\n\n"
    "def test_small():\n    _ran('small')\n"
)


class TestGateRefusal:
    @pytest.mark.parametrize('role', ['merge', 'task'])
    def test_a_gate_role_refuses_every_selected_large_or_host_item(
        self, inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, role: str,
    ) -> None:
        monkeypatch.setenv(VERIFY_ROLE_ENV, role)
        test_file = inner.makepyfile(test_refusal=_GATE_REFUSAL_MODULE)
        result = inner.runpytest_inprocess()
        result.assert_outcomes(passed=1, errors=3)
        result.stdout.fnmatch_lines_random([
            f'*{test_file.name}::test_large is large*cost-class-off-gate-<leg> offline-lane entry*',
            f'*{test_file.name}::test_host is host*cost-class-off-gate-<leg> offline-lane entry*',
            f'*{test_file.name}::test_integration is host*cost-class-off-gate-<leg> offline-lane entry*',
        ])
        assert sorted(p.name for p in inner.path.glob('ran-*')) == ['ran-small']

    def test_a_gate_marker_expression_deselects_before_refusal(
        self, inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(VERIFY_ROLE_ENV, 'merge')
        inner.makepyfile(test_refusal=_GATE_REFUSAL_MODULE)
        result = inner.runpytest_inprocess('-m', 'not large and not host and not integration')
        result.assert_outcomes(passed=1, deselected=3)

    @pytest.mark.parametrize('role', ['offline', 'background', None])
    def test_an_off_gate_role_runs_large_and_host_items(
        self, inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, role: str | None,
    ) -> None:
        if role is not None:
            monkeypatch.setenv(VERIFY_ROLE_ENV, role)
        inner.makepyfile(test_refusal=_GATE_REFUSAL_MODULE)
        inner.runpytest_inprocess().assert_outcomes(passed=4)


@pytest.mark.large
def test_a_gate_role_refuses_off_gate_items_under_xdist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (MODE_ENV, CENSUS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(VERIFY_ROLE_ENV, 'merge')
    nested_conftest = (
        'import sys\nfrom pathlib import Path\n\n'
        'sys.path.insert(0, str(Path(__file__).resolve().parent))\n\n' + _ARMING_CONFTEST
    )
    result = run_nested_pytest(
        tmp_path / 'root',
        {'conftest.py': nested_conftest, 'test_refusal.py': _GATE_REFUSAL_MODULE},
        targets=('-n', '2'),
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, output
    for name, cls in (('large', 'large'), ('host', 'host'), ('integration', 'host')):
        assert f'test_refusal.py::test_{name} is {cls}' in output, output
    assert '1 passed' in output, output


def test_enforcement_not_advice_is_the_default(inner: pytest.Pytester) -> None:
    inner.makepyfile(test_inner=_module(f'def test_spawns():\n    {_SPAWN}'))
    result = inner.runpytest_inprocess()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*CostClassViolation*spawn `true` requires medium*'])


@pytest.mark.defect('review:8398:23c57d1cdc78')
def test_resolving_a_spawned_program_reads_nothing_on_the_tests_behalf(
    inner: pytest.Pytester, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The classifier's PATH search is the plugin's own bookkeeping, so the
    verify-cache observer armed beside it must not charge it to the test."""
    monkeypatch.setenv(MODE_ENV, 'raise')
    monkeypatch.setenv(VERIFY_CACHE_ENFORCE_ENV, '1')
    monkeypatch.setenv(VERIFY_ROLE_ENV, 'task')
    inner.makeconftest(_ARMING_CONFTEST + (
        '    import df_verify_cache_plugin\n'
        '    df_verify_cache_plugin.arm_verify_cache_plugin(config)\n'
    ))
    inner.makepyfile(test_inner=_module(
        "@pytest.mark.medium\ndef test_git_in_tmp(tmp_path):\n"
        "    subprocess.run(['git', '--version'], cwd=tmp_path, check=True, capture_output=True)",
    ))
    result = inner.runpytest_inprocess()
    result.assert_outcomes(passed=1)
