"""The injected pytest plugin ``_df_defect_plugin``, observed through real pytest runs.

Every case runs a fixture project in a subprocess with ``-p _df_defect_plugin``
and the plugin directory on ``PYTHONPATH``, which is how verify injects it
(plans/defect-tests-prd.md decision 19). Nothing here imports the plugin: its
contract is the files it writes and the markers it registers. Each child
inherits no ``PYTEST_*`` setting but the private temp root verify gives each leg
(orchestrator/src/orchestrator/pytest_temp_root.py), and runs under its own
basetemp beside its project, so its exit never sweeps that root;
TestAChildLeavesTheTempRootItInheritsUntouched holds that, and
TestRunPytestOwnsTheChildsBasetemp keeps a caller from naming another. It runs with plugin
autoload off and loads only the plugin and xdist, so no other plugin in this
venv runs in it; TestNoInstalledPluginButXdistLoads holds that. The module fixtures hand out
runs from _project_a_runs and _outcome_runs, which spawn a fixture-project child
only when a test first asks for it, so a test's timeout window pays only for the
children it reads. TestEachTestWindowSpawnsOnlyTheChildrenItAsksFor holds the
builders to that: building spawns nothing, the first ask spawns only the child
asked for, and a run that raised is not remembered. Each child's wait is bounded
by the wall time its pytest item has left, below the module's pytest-timeout, so
a starved or hung child fails through run_on_own_time with its own-time reading
and its output; TestEveryRunEndsInsideItsItemsWallBudget holds that.

Decision 19 also requires the plugin to load in a target that has no ``shared``
installed. The interpreter running these cases DOES have it, so every run puts a
``shared`` package that refuses to import AHEAD of the plugin directory.
``PYTHONPATH`` precedes site-packages and is inherited by xdist workers, so any
``shared`` import from the plugin, in any process, fails the run.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, TypeVar

import pytest

from shared.defect_plugin_location import DEFECT_PLUGIN_DIR
from shared.defects import SideOutcome
from shared.testing_own_time import WallLimitExceeded, run_on_own_time
from shared.testing_pytest_temp_root import listing, seed_dead_session_dirs

pytestmark = pytest.mark.timeout(300)

_PYTEST_RUN_BUDGET_S = 240.0

#: The wall time one item's pytest runs share, below the module's pytest-timeout, so a starved or hung run fails through run_on_own_time with its reading and output.
_ITEM_WALL_BUDGET_S: float = pytestmark.args[0] - 20.0

_XDIST_ARGS: dict[str, tuple[str, ...]] = {'serial': (), 'xdist': ('-n', '2')}

_RunAndOutDir = tuple[subprocess.CompletedProcess[str], Path]
_RunAndOutcomeFile = tuple[subprocess.CompletedProcess[str], Path]


class _Spawn(Protocol):
    def __call__(self, project: Path, *args: str, deadline: float) -> subprocess.CompletedProcess[str]: ...


class _ProjectARuns(Protocol):
    def __call__(self, label: str, *, deadline: float) -> _RunAndOutDir: ...


class _OutcomeRuns(Protocol):
    def __call__(self, name: str, label: str, *, deadline: float) -> _RunAndOutcomeFile: ...


_DEFECT_REF = 'human:20261119T000000Z:abcdef12'
_SECOND_REF = 'human:20261119T000000Z:12345678'
_CLASS_REF = 'review:7045:aaaaaaaaaaaa'

_PROJECT_A_INI = """\
[pytest]
markers =
    own: the project's own marker
filterwarnings = error
pythonpath = .
"""

_PROJECT_A_TESTS = f"""\
import pytest

import testing


@pytest.mark.own
def test_own_marker():
    assert testing.ORIGIN == 'project'


@pytest.mark.defect({_DEFECT_REF!r})
def test_defect_one():
    pass


@pytest.mark.defect({_DEFECT_REF!r})
@pytest.mark.defect({_SECOND_REF!r})
def test_two_refs():
    pass


@pytest.mark.criterion('C-1')
def test_criterion():
    pass


class TestScoped:
    pytestmark = pytest.mark.defect({_CLASS_REF!r})

    def test_method(self):
        pass


@pytest.mark.defect(ref='x')
def test_malformed():
    pass


def test_plain():
    pass
"""

_EXPECTED_MAP_A = {
    'tests/test_a.py::test_defect_one': {'defects': [_DEFECT_REF], 'criterion': None},
    'tests/test_a.py::test_two_refs': {
        'defects': sorted([_DEFECT_REF, _SECOND_REF]),
        'criterion': None,
    },
    'tests/test_a.py::test_criterion': {'defects': [], 'criterion': 'C-1'},
    'tests/test_a.py::TestScoped::test_method': {'defects': [_CLASS_REF], 'criterion': None},
}


def _write_project(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding='utf-8')
    return root


_TARGET_HAS_NO_SHARED = 'targets have no shared (plans/defect-tests-prd.md decision 19)'


def _unimportable_shared_beside(project: Path) -> Path:
    root = project.parent / f'{project.name}-no-shared'
    package = root / 'shared'
    package.mkdir(parents=True, exist_ok=True)
    (package / '__init__.py').write_text(f'raise ImportError({_TARGET_HAS_NO_SHARED!r})\n', encoding='utf-8')
    return root


def _child_inherits(key: str) -> bool:
    return key == 'PYTEST_DEBUG_TEMPROOT' or not (key.startswith('PYTEST_') or key == 'PYTHONPATH')


def _basetemp_beside(project: Path, args: tuple[str, ...]) -> str:
    """The child's own ``--basetemp`` option, beside *project*; *args* may not name another."""
    smuggled = [arg for arg in args if arg == '--basetemp' or arg.startswith('--basetemp=')]
    if smuggled:
        raise ValueError(f'a child runs under its own basetemp beside its project; args may not set one: {smuggled}')
    return f'--basetemp={project.with_name(project.name + ".basetemp")}'


def _run_pytest(project: Path, *args: str, deadline: float) -> subprocess.CompletedProcess[str]:
    """Run pytest in *project* until it exits, by the ``time.monotonic()`` *deadline* its item's runs share."""
    basetemp = _basetemp_beside(project, args)
    env = {k: v for k, v in os.environ.items() if _child_inherits(k)}
    env['PYTHONPATH'] = os.pathsep.join([str(_unimportable_shared_beside(project)), str(DEFECT_PLUGIN_DIR)])
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    wall_limit = max(0.0, deadline - time.monotonic())
    return run_on_own_time(
        [
            sys.executable, '-m', 'pytest', '-p', '_df_defect_plugin', '-p', 'xdist', '-p', 'no:cacheprovider',
            basetemp, *args,
        ],
        budget=_PYTEST_RUN_BUDGET_S,
        wall_limit=wall_limit,
        cwd=project,
        env=env,
    )


def _read_map(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    return {
        nodeid: {**entry, 'defects': sorted(entry['defects'])} for nodeid, entry in raw.items()
    }


@pytest.fixture(scope='module')
def project_a(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_project(
        tmp_path_factory.mktemp('project_a'),
        {
            'pytest.ini': _PROJECT_A_INI,
            'testing.py': "ORIGIN = 'project'\n",
            'tests/test_a.py': _PROJECT_A_TESTS,
        },
    )


def _project_a_runs(
    project: Path,
    tmp_path_factory: pytest.TempPathFactory,
    *,
    spawn: _Spawn = _run_pytest,
) -> _ProjectARuns:
    memo: dict[str, _RunAndOutDir] = {}

    def run(label: str, *, deadline: float) -> _RunAndOutDir:
        if label not in memo:
            out = tmp_path_factory.mktemp(f'out_{label}')
            args = ('--strict-markers', f'--junitxml={out}/r.xml', *_XDIST_ARGS[label])
            memo[label] = spawn(project, *args, deadline=deadline), out
        return memo[label]

    return run


@pytest.fixture(scope='module')
def _project_a_memo(project_a: Path, tmp_path_factory: pytest.TempPathFactory) -> _ProjectARuns:
    return _project_a_runs(project_a, tmp_path_factory)


@pytest.fixture
def item_deadline() -> float:
    return time.monotonic() + _ITEM_WALL_BUDGET_S


_Run = TypeVar('_Run')


def _bound_to_item(runs: Callable[..., _Run], deadline: float) -> Callable[..., _Run]:
    """*runs*, with each ask carrying *deadline*, the deadline of the item that asks."""
    return functools.partial(runs, deadline=deadline)


@pytest.fixture
def project_a_runs(_project_a_memo: _ProjectARuns, item_deadline: float) -> Callable[[str], _RunAndOutDir]:
    return _bound_to_item(_project_a_memo, item_deadline)


class TestMarkersAndCollectionMap:
    @pytest.mark.large
    @pytest.mark.parametrize('label', ['serial', 'xdist'])
    def test_target_run_stays_green(self, project_a_runs, label):
        result, _ = project_a_runs(label)
        assert result.returncode == 0, result.stdout + result.stderr

    @pytest.mark.large
    @pytest.mark.parametrize('label', ['serial', 'xdist'])
    def test_map_lists_exactly_the_well_formed_marked_items(self, project_a_runs, label):
        _, out = project_a_runs(label)
        assert _read_map(out / 'r.xml.tests.json') == _EXPECTED_MAP_A

    @pytest.mark.large
    def test_serial_and_xdist_maps_agree(self, project_a_runs):
        serial = _read_map(project_a_runs('serial')[1] / 'r.xml.tests.json')
        xdist = _read_map(project_a_runs('xdist')[1] / 'r.xml.tests.json')
        assert serial == xdist

    @pytest.mark.large
    def test_no_junitxml_writes_no_map(self, project_a, item_deadline):
        result = _run_pytest(project_a, '--strict-markers', deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr
        for directory in (project_a, project_a / 'tests'):
            assert list(directory.glob('*.tests.json')) == []

    @pytest.mark.large
    def test_nothing_marked_still_writes_an_empty_map(self, tmp_path, item_deadline):
        project = _write_project(
            tmp_path / 'unmarked',
            {'pytest.ini': '[pytest]\n', 'tests/test_u.py': 'def test_u():\n    pass\n'},
        )
        result = _run_pytest(project, f'--junitxml={tmp_path}/out/r.xml', deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads((tmp_path / 'out' / 'r.xml.tests.json').read_text()) == {}

    @pytest.mark.large
    def test_markers_listing_keeps_the_projects_own(self, project_a, item_deadline):
        result = _run_pytest(project_a, '--markers', deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr
        for name in ('own', 'defect', 'criterion'):
            assert f'@pytest.mark.{name}' in result.stdout


class TestPluginDirectory:
    def test_holds_only_the_plugin_module(self):
        entries = {entry.name for entry in DEFECT_PLUGIN_DIR.iterdir()} - {'__pycache__'}
        assert entries == {'_df_defect_plugin.py'}


_CRASHING_TESTS = """\
import os


def test_before():
    pass


def test_crash():
    os._exit(1)


def test_after():
    pass
"""


class TestACrashedRunRecordsNothing:
    """A process that dies mid-run leaves no file, so absent keeps meaning "not recorded" under xdist too."""

    def _run_crashing(
        self, tmp_path: Path, xdist: tuple[str, ...], *, deadline: float
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        project = _write_project(
            tmp_path / 'crash', {'pytest.ini': '[pytest]\n', 'tests/test_crash.py': _CRASHING_TESTS},
        )
        out = tmp_path / 'out'
        result = _run_pytest(
            project, f'--df-defect-outcomes={out}/o.json', f'--junitxml={out}/r.xml', *xdist, deadline=deadline
        )
        assert result.returncode != 0, result.stdout + result.stderr
        return result, out

    @pytest.mark.large
    @pytest.mark.parametrize('xdist', [(), ('-n', '2')], ids=['serial', 'xdist'])
    def test_a_crash_writes_neither_file(self, tmp_path, item_deadline, xdist):
        result, out = self._run_crashing(tmp_path, xdist, deadline=item_deadline)
        assert not (out / 'o.json').exists(), result.stdout + result.stderr
        assert not (out / 'r.xml.tests.json').exists(), result.stdout + result.stderr

    @pytest.mark.large
    def test_an_xdist_crash_removes_a_stale_file(self, tmp_path, item_deadline):
        out = tmp_path / 'out'
        out.mkdir()
        for name in ('o.json', 'r.xml.tests.json'):
            (out / name).write_text('{"stale": {}}', encoding='utf-8')
        result, out = self._run_crashing(tmp_path, ('-n', '2'), deadline=item_deadline)
        assert 'crashed' in result.stdout + result.stderr
        assert sorted(p.name for p in out.iterdir() if p.name.endswith('.json')) == []


class TestTargetsWithoutShared:
    @pytest.mark.large
    @pytest.mark.parametrize('xdist', [(), ('-n', '2')], ids=['serial', 'xdist'])
    def test_shared_is_unimportable_in_every_process_the_plugin_runs_in(self, tmp_path, item_deadline, xdist):
        project = _write_project(
            tmp_path / 'probe',
            {
                'pytest.ini': '[pytest]\n',
                'tests/test_probe.py': f"""\
                    import pytest


                    @pytest.mark.parametrize('worker', range(4))
                    def test_shared_refuses(worker):
                        with pytest.raises(ImportError, match={re.escape(_TARGET_HAS_NO_SHARED)!r}):
                            import shared
                    """,
            },
        )
        result = _run_pytest(project, *xdist, deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr
        assert '4 passed' in result.stdout


class TestNoInstalledPluginButXdistLoads:
    """Each fixture-project child loads only pytest's own plugins, the plugin under test and xdist, in every process.

    That holds even when the parent names another plugin in ``PYTEST_PLUGINS``.
    """

    @pytest.mark.large
    @pytest.mark.parametrize('xdist', [(), ('-n', '2')], ids=['serial', 'xdist'])
    def test_in_every_process_the_plugin_runs_in(self, tmp_path, monkeypatch, item_deadline, xdist):
        project = _write_project(
            tmp_path / 'census',
            {
                'pytest.ini': '[pytest]\n',
                'named_in_parent_pytest_plugins.py': '',
                'tests/test_census.py': """\
                    import types

                    import pytest


                    @pytest.mark.parametrize('worker', range(4))
                    def test_only_builtins_the_plugin_and_xdist_are_loaded(worker, pytestconfig):
                        modules = [
                            plugin.__name__
                            for plugin in pytestconfig.pluginmanager.get_plugins()
                            if isinstance(plugin, types.ModuleType)
                        ]
                        assert {name.partition('.')[0] for name in modules} == {'_pytest', '_df_defect_plugin', 'xdist'}
                    """,
            },
        )
        monkeypatch.setenv('PYTEST_PLUGINS', 'named_in_parent_pytest_plugins')
        result = _run_pytest(project, *xdist, deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr


class TestAChildLeavesTheTempRootItInheritsUntouched:
    """A child keeps the leg's PYTEST_DEBUG_TEMPROOT but not its PYTEST_ADDOPTS retention option (task 11079)."""

    @pytest.mark.large
    def test_under_xdist(self, tmp_path, monkeypatch, item_deadline):
        inherited_root = tmp_path / 'inherited-root'
        seed_dead_session_dirs(inherited_root)
        before = listing(inherited_root)
        monkeypatch.setenv('PYTEST_DEBUG_TEMPROOT', str(inherited_root))
        project = _write_project(
            tmp_path / 'unit',
            {'pytest.ini': '[pytest]\n', 'tests/test_u.py': 'def test_u():\n    pass\n'},
        )

        result = _run_pytest(project, *_XDIST_ARGS['xdist'], deadline=item_deadline)

        assert result.returncode == 0, result.stdout + result.stderr
        after = listing(inherited_root)
        assert after == before, (
            f'the child swept the temp root it inherited\nbefore: {before}\nafter:  {after}'
        )


class TestRunPytestOwnsTheChildsBasetemp:
    @pytest.mark.parametrize('args', [('--basetemp', 'elsewhere'), ('--basetemp=elsewhere',)], ids=['split', 'joined'])
    def test_a_caller_cannot_name_another_basetemp(self, tmp_path, args):
        with pytest.raises(ValueError, match='may not set one'):
            _run_pytest(tmp_path / 'unit', *args, deadline=time.monotonic())


_PROJECT_B_TESTS = """\
import json

import pytest


@pytest.fixture
def attribute_error():
    json.definitely_absent_attr


@pytest.fixture
def nameless_import_error():
    raise ImportError('cannot import', name='m')


@pytest.fixture
def runtime_error():
    raise RuntimeError('boom')


def test_pass():
    pass


def test_assert():
    assert False


def test_skip():
    pytest.skip('not here')


@pytest.mark.xfail
def test_xfail():
    assert False


def test_attribute_fixture(attribute_error):
    pass


def test_nameless_import_fixture(nameless_import_error):
    pass


def test_runtime_fixture(runtime_error):
    pass


def test_call_phase_import():
    from json import definitely_absent_fn
"""


def _record(side_outcome, exc_type=None, module=None, symbol=None, owner_type=None):
    return {
        'side_outcome': side_outcome,
        'exc_type': exc_type,
        'module': module,
        'symbol': symbol,
        'owner_type': owner_type,
    }


_EXPECTED_OUTCOMES_B = {
    'tests/test_b.py::test_pass': _record('passed'),
    'tests/test_b.py::test_assert': _record('failed', 'builtins.AssertionError'),
    'tests/test_b.py::test_skip': _record('skipped'),
    'tests/test_b.py::test_xfail': _record('skipped'),
    'tests/test_b.py::test_attribute_fixture': _record(
        'error_attributed',
        'builtins.AttributeError',
        module='json',
        symbol='definitely_absent_attr',
        owner_type='builtins.module',
    ),
    'tests/test_b.py::test_nameless_import_fixture': _record(
        'error_unattributed', 'builtins.ImportError', module='m'
    ),
    'tests/test_b.py::test_runtime_fixture': _record('error_unattributed', 'builtins.RuntimeError'),
    'tests/test_b.py::test_call_phase_import': _record(
        'failed', 'builtins.ImportError', module='json', symbol='definitely_absent_fn'
    ),
}

_EXPECTED_OUTCOMES_C = {
    'tests/test_new_symbol.py': _record(
        'error_attributed', 'builtins.ImportError', module='json', symbol='definitely_absent_fn'
    ),
    'tests/test_new_module.py': _record(
        'error_attributed',
        'builtins.ModuleNotFoundError',
        module='definitely_absent_module_7045',
    ),
    'tests/test_ok.py::test_ok': _record('passed'),
}


_OUTCOME_PROJECTS: dict[str, tuple[dict[str, str], tuple[str, ...]]] = {
    'B': ({'pytest.ini': '[pytest]\n', 'tests/test_b.py': _PROJECT_B_TESTS}, ()),
    'C': (
        {
            'pytest.ini': '[pytest]\n',
            'tests/test_new_symbol.py': 'from json import definitely_absent_fn\n',
            'tests/test_new_module.py': 'import definitely_absent_module_7045\n',
            'tests/test_ok.py': 'def test_ok():\n    pass\n',
        },
        ('--continue-on-collection-errors',),
    ),
}


def _outcome_runs(
    projects: Mapping[str, tuple[Path, tuple[str, ...]]],
    tmp_path_factory: pytest.TempPathFactory,
    *,
    spawn: _Spawn = _run_pytest,
) -> _OutcomeRuns:
    memo: dict[tuple[str, str], _RunAndOutcomeFile] = {}

    def run(name: str, label: str, *, deadline: float) -> _RunAndOutcomeFile:
        if (name, label) not in memo:
            project, extra = projects[name]
            out = tmp_path_factory.mktemp(f'outcomes_{name}_{label}')
            args = (f'--df-defect-outcomes={out}/o.json', *extra, *_XDIST_ARGS[label])
            memo[name, label] = spawn(project, *args, deadline=deadline), out / 'o.json'
        return memo[name, label]

    return run


@pytest.fixture(scope='module')
def _outcome_memo(tmp_path_factory: pytest.TempPathFactory) -> _OutcomeRuns:
    projects = {
        name: (_write_project(tmp_path_factory.mktemp(f'project_{name.lower()}'), files), extra)
        for name, (files, extra) in _OUTCOME_PROJECTS.items()
    }
    return _outcome_runs(projects, tmp_path_factory)


@pytest.fixture
def outcome_runs(_outcome_memo: _OutcomeRuns, item_deadline: float) -> Callable[[str, str], _RunAndOutcomeFile]:
    return _bound_to_item(_outcome_memo, item_deadline)


def _read_outcomes(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding='utf-8'))


class TestOutcomeRecorder:
    @pytest.mark.large
    @pytest.mark.parametrize('label', ['serial', 'xdist'])
    def test_test_phase_outcomes(self, outcome_runs, label):
        result, path = outcome_runs('B', label)
        assert path.is_file(), result.stdout + result.stderr
        assert _read_outcomes(path) == _EXPECTED_OUTCOMES_B

    @pytest.mark.large
    @pytest.mark.parametrize('label', ['serial', 'xdist'])
    def test_collection_errors_record_the_structural_cause(self, outcome_runs, label):
        result, path = outcome_runs('C', label)
        assert path.is_file(), result.stdout + result.stderr
        assert _read_outcomes(path) == _EXPECTED_OUTCOMES_C

    @pytest.mark.large
    @pytest.mark.parametrize('name', ['B', 'C'])
    def test_serial_and_xdist_files_agree(self, outcome_runs, name):
        serial = _read_outcomes(outcome_runs(name, 'serial')[1])
        xdist = _read_outcomes(outcome_runs(name, 'xdist')[1])
        assert serial == xdist

    @pytest.mark.large
    def test_no_option_writes_no_outcome_file(self, tmp_path, item_deadline):
        project = _write_project(
            tmp_path / 'project',
            {'pytest.ini': '[pytest]\n', 'tests/test_u.py': 'def test_u():\n    pass\n'},
        )
        result = _run_pytest(project, f'--junitxml={tmp_path}/out/r.xml', deadline=item_deadline)
        assert result.returncode == 0, result.stdout + result.stderr
        assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == ['r.xml', 'r.xml.tests.json']

    @pytest.mark.large
    def test_records_span_the_side_outcome_vocabulary(self, outcome_runs):
        recorded = {
            record['side_outcome']
            for name, label in itertools.product(_OUTCOME_PROJECTS, _XDIST_ARGS)
            for record in _read_outcomes(outcome_runs(name, label)[1]).values()
        }
        assert recorded <= {outcome.value for outcome in SideOutcome}
        assert recorded == {outcome.value for outcome in SideOutcome} - {SideOutcome.NOT_COLLECTED.value}


_SpawnCall = tuple[Path, tuple[str, ...]]


def _recording_spawn(spawned: list[_SpawnCall]) -> _Spawn:
    def spawn(project: Path, *args: str, deadline: float) -> subprocess.CompletedProcess[str]:
        spawned.append((project, args))
        return subprocess.CompletedProcess(list(args), 0, '', '')

    return spawn


def _deadline_recording_spawn(deadlines: list[float]) -> _Spawn:
    def spawn(project: Path, *args: str, deadline: float) -> subprocess.CompletedProcess[str]:
        deadlines.append(deadline)
        return subprocess.CompletedProcess(list(args), 0, '', '')

    return spawn


class TestEachTestWindowSpawnsOnlyTheChildrenItAsksFor:
    def test_project_a_spawns_only_the_child_of_the_label_asked_for(self, tmp_path, tmp_path_factory, item_deadline):
        spawned: list[_SpawnCall] = []
        runs = _bound_to_item(_project_a_runs(tmp_path, tmp_path_factory, spawn=_recording_spawn(spawned)), item_deadline)
        assert spawned == []

        serial = runs('serial')
        assert runs('serial') is serial
        ((serial_project, serial_args),) = spawned
        assert serial_project == tmp_path
        assert '--strict-markers' in serial_args
        assert len([arg for arg in serial_args if arg.startswith('--junitxml=')]) == 1
        assert '-n' not in serial_args

        runs('xdist')
        assert len(spawned) == 2
        xdist_project, xdist_args = spawned[1]
        assert xdist_project == tmp_path
        assert xdist_args[-2:] == ('-n', '2')

        runs('serial')
        runs('xdist')
        assert len(spawned) == 2

    def test_outcome_runs_spawn_only_the_child_of_the_project_and_label_asked_for(
        self, tmp_path, tmp_path_factory, item_deadline
    ):
        spawned: list[_SpawnCall] = []
        projects = {
            'B': (tmp_path / 'b', ()),
            'C': (tmp_path / 'c', ('--continue-on-collection-errors',)),
        }
        runs = _bound_to_item(_outcome_runs(projects, tmp_path_factory, spawn=_recording_spawn(spawned)), item_deadline)
        assert spawned == []

        _, path = runs('C', 'serial')
        ((c_serial_project, c_serial_args),) = spawned
        assert c_serial_project == tmp_path / 'c'
        assert len([arg for arg in c_serial_args if arg.startswith('--df-defect-outcomes=')]) == 1
        assert '--continue-on-collection-errors' in c_serial_args
        assert '-n' not in c_serial_args
        assert path.name == 'o.json'

        pairs = list(itertools.product(('B', 'C'), ('serial', 'xdist')))
        for name, label in pairs * 2:
            runs(name, label)
        assert len(spawned) == 4
        name_of = {project: name for name, (project, _) in projects.items()}
        spawned_pairs = {
            (name_of[project], 'xdist' if args[-2:] == ('-n', '2') else 'serial') for project, args in spawned
        }
        assert spawned_pairs == set(pairs)
        assert sum('-n' in args for _, args in spawned) == 2
        for project, args in spawned:
            assert ('--continue-on-collection-errors' in args) == (name_of[project] == 'C')

    def test_a_run_that_raised_is_spawned_again_by_the_next_ask(self, tmp_path, tmp_path_factory, item_deadline):
        """A failure belongs to the test window it happened in, so it is never re-raised into a later test."""
        spawned: list[_SpawnCall] = []
        record = _recording_spawn(spawned)
        pending_failures = [TimeoutError('the first window ran out')]

        def spawn(project: Path, *args: str, deadline: float) -> subprocess.CompletedProcess[str]:
            if pending_failures:
                raise pending_failures.pop()
            return record(project, *args, deadline=deadline)

        runs = _bound_to_item(_project_a_runs(tmp_path, tmp_path_factory, spawn=spawn), item_deadline)
        with pytest.raises(TimeoutError):
            runs('serial')
        assert spawned == []

        result, _ = runs('serial')
        assert len(spawned) == 1
        assert result.returncode == 0


class TestEveryRunEndsInsideItsItemsWallBudget:
    @pytest.mark.large
    @pytest.mark.timing(reason='a run fails at the wall time its pytest item has left')
    def test_a_run_with_no_wall_time_left_fails_through_its_own_time_wait(self, tmp_path):
        """The child's one test sleeps for an hour, so it cannot exit before the wait's first wall check.

        Its own time can never exceed the wait's elapsed time, so only the wall check can trip.
        """
        project = _write_project(
            tmp_path / 'late',
            {'pytest.ini': '[pytest]\n', 'tests/test_u.py': 'import time\n\n\ndef test_u():\n    time.sleep(3600)\n'},
        )
        with pytest.raises(WallLimitExceeded) as raised:
            _run_pytest(project, deadline=time.monotonic())
        assert raised.value.wall_limit == 0
        assert '_df_defect_plugin' in '\n'.join(raised.value.__notes__)

    def test_each_builder_spawns_with_the_deadline_its_ask_carries(self, tmp_path, tmp_path_factory):
        """The memo is keyed on what is run alone, so a later window reuses a run whatever its deadline."""
        deadlines: list[float] = []
        spawn = _deadline_recording_spawn(deadlines)

        a_runs = _project_a_runs(tmp_path, tmp_path_factory, spawn=spawn)
        a_runs('serial', deadline=1234.5)
        assert deadlines == [1234.5]
        a_runs('serial', deadline=99.0)
        assert deadlines == [1234.5]

        b_runs = _outcome_runs({'B': (tmp_path / 'b', ())}, tmp_path_factory, spawn=spawn)
        b_runs('B', 'xdist', deadline=77.0)
        assert deadlines == [1234.5, 77.0]

    def test_a_bound_run_spawns_by_the_deadline_it_was_bound_to(self, tmp_path, tmp_path_factory):
        """What project_a_runs and outcome_runs hand a test, bound to that test's item_deadline."""
        deadlines: list[float] = []
        spawn = _deadline_recording_spawn(deadlines)

        _bound_to_item(_project_a_runs(tmp_path, tmp_path_factory, spawn=spawn), 1234.5)('serial')
        _bound_to_item(_outcome_runs({'B': (tmp_path / 'b', ())}, tmp_path_factory, spawn=spawn), 77.0)('B', 'xdist')

        assert deadlines == [1234.5, 77.0]
