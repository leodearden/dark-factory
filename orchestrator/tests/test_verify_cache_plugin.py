"""The per-test recorder's pytest plugin: read classes, modes and enforcement (task 5656)."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import zlib
from collections.abc import Mapping
from pathlib import Path

import df_verify_cache_plugin as plugin
import pytest
from _verify_cache_plugin_fixture import (
    RECORD_FIXTURE_FILES,
    SESSION_FIXTURE_FILES,
    UNTRACKED_MODULE,
    PluginRepo,
    outcomes,
    record_env,
)

from orchestrator.verify_cache import recording, tree_objects

pytestmark = pytest.mark.medium

ReadClass = plugin.ReadClass


@pytest.fixture
def scope(tmp_path: Path) -> plugin.ObservationScope:
    return plugin.ObservationScope(
        repo_root=tmp_path / 'repo',
        test_tmp=tmp_path / 'basetemp',
        system_tmp=tmp_path / 'systmp',
        environment_roots=(tmp_path / 'repo' / '.venv', tmp_path / 'env'),
        tracked=frozenset({'pkg/a.py', 'plans/x.yaml'}),
    )


def _read(path: Path | str, scope: plugin.ObservationScope, *, existed: bool = True, cwd: Path | None = None):
    return plugin.classify_read(path, scope, existed=existed, cwd=cwd or scope.repo_root)


class TestClassifyRead:
    def test_a_file_under_the_session_basetemp_is_scratch(self, scope):
        assert _read(scope.test_tmp / 'test_x0' / 'f.txt', scope).read_class is ReadClass.SCRATCH

    def test_a_file_under_the_system_tmp_outside_the_repo_is_scratch(self, scope):
        assert _read(scope.system_tmp / 'f.txt', scope).read_class is ReadClass.SCRATCH

    @pytest.mark.parametrize('root', [0, 1])
    def test_a_file_under_an_environment_root_is_environment_even_inside_the_repo(self, scope, root):
        path = scope.environment_roots[root] / 'lib' / 'site-packages' / 'x.py'

        access = _read(path, scope)

        assert access.read_class is ReadClass.ENVIRONMENT
        assert access.repo_path is None

    @pytest.mark.parametrize('path', ['/proc/self/status', '/sys/x', '/dev/null'])
    def test_kernel_pseudo_files_are_kernel(self, scope, path):
        assert _read(path, scope).read_class is ReadClass.KERNEL

    def test_a_tracked_repo_file_is_a_repo_read_of_its_tree_path(self, scope):
        access = _read(scope.repo_root / 'plans' / 'x.yaml', scope)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'plans/x.yaml'

    def test_an_untracked_repo_path_that_did_not_exist_is_a_repo_read_keyable_as_absent(self, scope):
        access = _read(scope.repo_root / 'pkg' / 'missing.py', scope, existed=False)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'pkg/missing.py'

    def test_an_untracked_repo_path_that_existed_is_unkeyable_naming_it(self, scope):
        access = _read(scope.repo_root / 'data' / 'orchestrator' / 'x.json', scope)

        assert access.read_class is ReadClass.UNKEYABLE
        assert 'data/orchestrator/x.json' in access.reason
        assert 'untracked' in access.reason

    def test_a_home_path_is_unkeyable_naming_it(self, scope):
        path = Path.home() / '.config' / 'systemd' / 'user' / 'x.service'

        access = _read(path, scope)

        assert access.read_class is ReadClass.UNKEYABLE
        assert str(path) in access.reason

    def test_a_relative_path_resolves_against_the_cwd(self, scope):
        access = _read('x.yaml', scope, cwd=scope.repo_root / 'plans')

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'plans/x.yaml'

    def test_a_repo_under_the_system_tmp_keeps_its_classes(self, tmp_path):
        system_tmp = tmp_path / 'systmp'
        nested = plugin.ObservationScope(
            repo_root=system_tmp / 'pytest-of-x' / 'repo',
            test_tmp=tmp_path / 'basetemp',
            system_tmp=system_tmp,
            environment_roots=(),
            tracked=frozenset({'pkg/a.py'}),
        )

        access = _read(nested.repo_root / 'pkg' / 'a.py', nested)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'pkg/a.py'


class TestClassifySubprocess:
    def test_a_subprocess_under_the_basetemp_is_scratch(self, scope):
        access = plugin.classify_subprocess(scope.test_tmp / 'repo', scope, process_cwd=scope.repo_root)

        assert access.read_class is ReadClass.SCRATCH

    def test_a_subprocess_in_the_repo_is_unkeyable_naming_its_cwd(self, scope):
        cwd = scope.repo_root / 'pkg'

        access = plugin.classify_subprocess(cwd, scope, process_cwd=scope.test_tmp)

        assert access.read_class is ReadClass.UNKEYABLE
        assert 'subprocess' in access.reason
        assert str(cwd) in access.reason

    def test_an_inherited_cwd_in_the_repo_is_unkeyable(self, scope):
        access = plugin.classify_subprocess(None, scope, process_cwd=scope.repo_root)

        assert access.read_class is ReadClass.UNKEYABLE
        assert str(scope.repo_root) in access.reason

    @pytest.mark.parametrize('where', ['outside', 'system_tmp'])
    def test_a_subprocess_outside_the_repo_is_not_unkeyable(self, scope, tmp_path, where):
        cwd = tmp_path / 'elsewhere' if where == 'outside' else scope.system_tmp / 'fixture'

        access = plugin.classify_subprocess(cwd, scope, process_cwd=scope.repo_root)

        assert access.read_class is not ReadClass.UNKEYABLE



    def test_a_python_child_outside_the_repo_is_unkeyable_naming_python(self, scope):
        spawn = plugin.Spawn(argv=('python3', '-c', 'pass'), runs_python=True)

        access = plugin.classify_subprocess(scope.test_tmp, scope, process_cwd=scope.test_tmp, spawn=spawn)

        assert access.read_class is ReadClass.UNKEYABLE
        assert 'Python' in access.reason

    @pytest.mark.parametrize('argv', [('git', '-C', '{repo}', 'ls-files'), ('tool', '--root={repo}/pkg')])
    def test_an_argument_naming_a_repo_path_is_unkeyable_wherever_it_runs(self, scope, argv):
        spawn = plugin.Spawn(argv=tuple(arg.format(repo=scope.repo_root) for arg in argv))

        access = plugin.classify_subprocess(scope.test_tmp, scope, process_cwd=scope.test_tmp, spawn=spawn)

        assert access.read_class is ReadClass.UNKEYABLE
        assert str(scope.repo_root) in access.reason

    def test_a_git_environment_naming_the_repo_is_unkeyable(self, scope):
        spawn = plugin.Spawn(argv=('git', 'status'), git_locations=(str(scope.repo_root / '.git'),))

        access = plugin.classify_subprocess(scope.test_tmp, scope, process_cwd=scope.test_tmp, spawn=spawn)

        assert access.read_class is ReadClass.UNKEYABLE

    def test_a_tool_on_scratch_arguments_outside_the_repo_is_scratch(self, scope):
        spawn = plugin.Spawn(argv=('git', 'init', str(scope.test_tmp / 'r'), '--quiet'))

        access = plugin.classify_subprocess(scope.test_tmp, scope, process_cwd=scope.test_tmp, spawn=spawn)

        assert access.read_class is ReadClass.SCRATCH


class TestClassifyListing:
    def test_a_tracked_directory_is_a_repo_read_of_its_tree_path(self, scope):
        access = plugin.classify_listing(scope.repo_root / 'pkg', scope, existed=True, cwd=scope.repo_root)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'pkg'

    def test_an_existing_directory_git_tracks_nothing_in_is_unkeyable(self, scope):
        access = plugin.classify_listing(scope.repo_root / 'data', scope, existed=True, cwd=scope.repo_root)

        assert access.read_class is ReadClass.UNKEYABLE
        assert "'data'" in access.reason

    def test_an_absent_untracked_directory_is_keyable_as_absent(self, scope):
        access = plugin.classify_listing(scope.repo_root / 'new', scope, existed=False, cwd=scope.repo_root)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'new'

    def test_the_repository_root_is_unkeyable(self, scope):
        access = plugin.classify_listing(scope.repo_root, scope, existed=True, cwd=scope.repo_root)

        assert access.read_class is ReadClass.UNKEYABLE

    def test_a_directory_outside_the_repo_keeps_its_read_class(self, scope):
        access = plugin.classify_listing(scope.test_tmp / 'd', scope, existed=True, cwd=scope.repo_root)

        assert access.read_class is ReadClass.SCRATCH

    def test_an_existence_probe_of_a_tracked_directory_is_a_repo_read(self, scope):
        access = _read(scope.repo_root / 'plans', scope)

        assert access.read_class is ReadClass.REPO
        assert access.repo_path == 'plans'


class TestClassifyConnect:
    def test_a_loopback_port_this_process_bound_is_not_unkeyable(self, scope):
        access = plugin.classify_connect(socket.AF_INET, ('127.0.0.1', 4242), scope, bound={4242})

        assert access.read_class is not ReadClass.UNKEYABLE

    @pytest.mark.parametrize('address', [('127.0.0.1', 4243), ('10.1.2.3', 4242)])
    def test_another_port_or_host_is_unkeyable_naming_host_and_port(self, scope, address):
        access = plugin.classify_connect(socket.AF_INET, address, scope, bound={4242})

        assert access.read_class is ReadClass.UNKEYABLE
        assert f'{address[0]}:{address[1]}' in access.reason

    def test_a_unix_socket_under_the_basetemp_is_not_unkeyable(self, scope):
        address = str(scope.test_tmp / 'test_x0' / 'sock')

        access = plugin.classify_connect(socket.AF_UNIX, address, scope, bound=set())

        assert access.read_class is not ReadClass.UNKEYABLE

    def test_a_unix_socket_elsewhere_is_unkeyable(self, scope):
        access = plugin.classify_connect(socket.AF_UNIX, '/run/user/1000/bus', scope, bound=set())

        assert access.read_class is ReadClass.UNKEYABLE
        assert '/run/user/1000/bus' in access.reason


class TestModesFromEnviron:
    def test_no_variables_are_inert(self):
        modes = plugin.modes_from_environ({})

        assert modes == plugin.Modes(record_dir=None, enforce=False, replay=None)

    def test_record_with_an_absolute_dir_records(self, tmp_path):
        modes = plugin.modes_from_environ({plugin.RECORD_ENV: '1', plugin.RECORD_DIR_ENV: str(tmp_path)})

        assert modes.record_dir == tmp_path
        assert modes.observes

    @pytest.mark.parametrize(('role', 'enforced'), [('task', True), ('merge', False)])
    def test_enforcement_is_armed_for_the_task_role_only(self, role, enforced):
        modes = plugin.modes_from_environ({plugin.ROLE_ENV: role, plugin.ENFORCE_ENV: '1'})

        assert modes.enforce is enforced

    @pytest.mark.parametrize('variable', [plugin.RECORD_ENV, plugin.ENFORCE_ENV])
    @pytest.mark.parametrize('value', ['yes', '2', 'true'])
    def test_a_switch_other_than_zero_or_one_is_a_usage_error_naming_it(self, variable, value):
        with pytest.raises(pytest.UsageError, match=variable):
            plugin.modes_from_environ({variable: value, plugin.ROLE_ENV: 'task'})

    @pytest.mark.parametrize('record_dir', [None, 'relative/dir'])
    def test_record_without_an_absolute_dir_is_a_usage_error_naming_the_dir_variable(self, record_dir):
        environ = {plugin.RECORD_ENV: '1'}
        if record_dir is not None:
            environ[plugin.RECORD_DIR_ENV] = record_dir

        with pytest.raises(pytest.UsageError, match=plugin.RECORD_DIR_ENV):
            plugin.modes_from_environ(environ)


_GIT_IN_REPO = """\
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


{marker}def test_git_in_repo():
    subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True)
"""
_GIT_IN_TMP_REPO = """\
import subprocess


def test_git_in_tmp_repo(tmp_path):
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(['git', 'status'], cwd=tmp_path, check=True, capture_output=True)
"""
_READ = """\
from pathlib import Path


def test_read():
    (Path(__file__).resolve().parent.parent / {relpath!r}).read_text()
"""
_CONNECT = """\
import socket


def test_connect():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.connect(('127.0.0.1', {port}))
        except ConnectionRefusedError:
            pass
"""

_UNMARKED_GIT = 'tests/test_git_unmarked.py::test_git_in_repo'
_MARKED_GIT = 'tests/test_git_marked.py::test_git_in_repo'
_TMP_GIT = 'tests/test_git_tmp.py::test_git_in_tmp_repo'
_TRACKED_READ = 'tests/test_tracked_read.py::test_read'
_UNTRACKED_READ = 'tests/test_untracked_read.py::test_read'
_CONNECT_NODE = 'tests/test_connect.py::test_connect'
_ENFORCE = {plugin.ROLE_ENV: 'task', plugin.ENFORCE_ENV: '1'}


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class EnforcementRepo:
    def __init__(self, root: Path) -> None:
        self.port = _closed_port()
        self.repo = PluginRepo.create(root, {
            '.gitignore': 'data/\n',
            'plans/x.yaml': 'x: 1\n',
            'tests/test_git_unmarked.py': _GIT_IN_REPO.format(marker=''),
            'tests/test_git_marked.py': _GIT_IN_REPO.format(marker='@pytest.mark.repo_state\n'),
            'tests/test_git_tmp.py': _GIT_IN_TMP_REPO,
            'tests/test_tracked_read.py': _READ.format(relpath='plans/x.yaml'),
            'tests/test_untracked_read.py': _READ.format(relpath='data/state.json'),
            'tests/test_connect.py': _CONNECT.format(port=self.port),
        })
        (root / 'data').mkdir()
        (root / 'data' / 'state.json').write_text('{}\n')
        self._runs: dict[str, subprocess.CompletedProcess[str]] = {}

    def run(self, name: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        if name not in self._runs:
            self._runs[name] = self.repo.run(env, '-rA', '-W', 'error::pytest.PytestUnknownMarkWarning')
        return self._runs[name]


@pytest.fixture(scope='class')
def enforcement(tmp_path_factory: pytest.TempPathFactory) -> EnforcementRepo:
    return EnforcementRepo(tmp_path_factory.mktemp('enforcement') / 'repo')


def _message_line(output: str, nodeid: str) -> str:
    lines = [line for line in output.splitlines() if line.startswith(f'{nodeid}: unkeyable input')]
    assert len(lines) == 1, output
    return lines[0]


class TestEnforcement:
    @pytest.mark.large
    def test_task_role_enforcement_fails_exactly_the_unmarked_unkeyable_tests(self, enforcement):
        done = enforcement.run('task', _ENFORCE)

        assert outcomes(done.stdout) == {
            _UNMARKED_GIT: 'FAILED',
            _MARKED_GIT: 'PASSED',
            _TMP_GIT: 'PASSED',
            _TRACKED_READ: 'PASSED',
            _UNTRACKED_READ: 'FAILED',
            _CONNECT_NODE: 'FAILED',
        }, done.stdout + done.stderr

    @pytest.mark.large
    def test_an_unmarked_subprocess_in_the_repo_names_its_cwd_and_the_marker(self, enforcement):
        line = _message_line(enforcement.run('task', _ENFORCE).stdout, _UNMARKED_GIT)

        assert f'subprocess {enforcement.repo.root}:' in line
        assert '@pytest.mark.repo_state' in line

    @pytest.mark.large
    def test_an_untracked_existing_read_names_its_path(self, enforcement):
        line = _message_line(enforcement.run('task', _ENFORCE).stdout, _UNTRACKED_READ)

        assert 'data/state.json' in line

    @pytest.mark.large
    def test_a_connection_to_a_port_it_did_not_bind_names_host_and_port(self, enforcement):
        line = _message_line(enforcement.run('task', _ENFORCE).stdout, _CONNECT_NODE)

        assert f'127.0.0.1:{enforcement.port}' in line

    @pytest.mark.large
    @pytest.mark.parametrize(('name', 'env'), [
        ('merge', {plugin.ROLE_ENV: 'merge', plugin.ENFORCE_ENV: '1'}),
        ('inert', {}),
    ])
    def test_without_task_role_enforcement_every_test_passes_and_the_marker_is_known(self, enforcement, name, env):
        done = enforcement.run(name, env)

        assert done.returncode == 0, done.stdout + done.stderr
        assert set(outcomes(done.stdout).values()) == {'PASSED'}, done.stdout
        assert len(outcomes(done.stdout)) == 6, done.stdout


_T = 'tests/test_x.py::test_t'
_RECORD_NODEIDS = {f'{_T}{n}' for n in range(1, 7)}

#: A test that re-runs its own node in a pytest child inheriting os.environ,
#: as fused-memory/tests/test_worker_id_fixture.py does; the child prints
#: which of the plugin's variables it saw, and fails if it saw any.
_NESTED_TEST = '''\
import os, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
HIDDEN = ('DF_VERIFY_CACHE_RECORD', 'DF_VERIFY_CACHE_RECORD_DIR', 'DF_VERIFY_CACHE_ENFORCE_REPO_STATE',
          'COVERAGE_PROCESS_START')
def test_nested():
    if os.environ.get('NESTED') == '1':
        seen = [name for name in HIDDEN if name in os.environ]
        print('child saw', seen)
        assert not seen
        return
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-s', '-p', 'no:cacheprovider', f'{__file__}::test_nested'],
        cwd=REPO, env={**os.environ, 'NESTED': '1'}, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
'''
_NESTED = 'tests/test_nested.py::test_nested'


class RecordRepo:
    def __init__(self, root: Path, files: Mapping[str, str]) -> None:
        self.repo = PluginRepo.create(root / 'repo', files)
        self._scratch = root
        self._runs: dict[str, tuple[subprocess.CompletedProcess[str], Path]] = {}

    def run(self, name: str, *args: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        if name not in self._runs:
            record_dir = self._scratch / f'record-{name}'
            self._runs[name] = (self.repo.run(record_env(self.repo, record_dir), *args), record_dir)
        return self._runs[name]

    def shards(self, name: str, *args: str) -> list[tuple[str, dict]]:
        done, record_dir = self.run(name, *args)
        assert done.returncode == 0, done.stdout + done.stderr
        return [(path.name, json.loads(path.read_text())) for path in sorted(record_dir.glob('shard-*.json'))]

    def shard(self, name: str, *args: str) -> dict:
        (shard,) = [shard for _name, shard in self.shards(name, *args)]
        return shard

    def tests(self, name: str, *args: str) -> dict[str, dict]:
        """Every recorded test by nodeid, each recorded once."""
        records = [test for _name, shard in self.shards(name, *args) for test in shard['tests']]
        nodeids = [record['nodeid'] for record in records]
        assert len(nodeids) == len(set(nodeids)), nodeids
        return {record['nodeid']: record for record in records}


@pytest.fixture(scope='class')
def recorded(tmp_path_factory: pytest.TempPathFactory) -> RecordRepo:
    return RecordRepo(tmp_path_factory.mktemp('record'), RECORD_FIXTURE_FILES)


class TestRecordMode:
    @pytest.mark.large
    def test_a_recording_session_passes_and_writes_shards_of_the_current_format(self, recorded):
        shards = recorded.shards('serial')

        assert shards
        assert {shard['format'] for _name, shard in shards} == {plugin.SHARD_FORMAT}

    @pytest.mark.large
    def test_each_test_is_recorded_once_under_its_repo_nodeid(self, recorded):
        assert set(recorded.tests('serial')) == _RECORD_NODEIDS

    @pytest.mark.large
    def test_each_test_covers_only_the_code_it_ran(self, recorded):
        tests = recorded.tests('serial')

        assert 'pkg/a.py' in tests[f'{_T}1']['covered']
        assert 'pkg/b.py' not in tests[f'{_T}1']['covered']
        assert 'pkg/b.py' in tests[f'{_T}2']['covered']
        assert 'pkg/a.py' not in tests[f'{_T}2']['covered']

    @pytest.mark.large
    def test_a_tracked_read_is_recorded(self, recorded):
        assert 'plans/x.yaml' in recorded.tests('serial')[f'{_T}2']['reads']

    @pytest.mark.large
    def test_the_source_of_a_body_the_test_never_called_is_recorded_as_read(self, recorded):
        tests = recorded.tests('serial')

        assert 'pkg/src.py' in tests[f'{_T}6']['reads']
        assert 'pkg/src.py' not in tests[f'{_T}6']['covered']
        assert 'pkg/src.py' not in tests[f'{_T}1']['reads']

    @pytest.mark.large
    def test_a_subprocess_in_the_repo_is_recorded_unkeyable_but_not_enforced(self, recorded):
        t3 = recorded.tests('serial')[f'{_T}3']

        assert len(t3['unkeyable']) == 1
        assert str(recorded.repo.root) in t3['unkeyable'][0]
        assert t3['outcome'] == 'passed'

    @pytest.mark.large
    def test_a_marked_test_and_a_skipped_test_say_so(self, recorded):
        tests = recorded.tests('serial')

        assert tests[f'{_T}4']['repo_state'] is True
        assert tests[f'{_T}1']['repo_state'] is False
        assert tests[f'{_T}5']['outcome'] == 'skipped'

    @pytest.mark.large
    def test_each_test_names_its_file_and_conftest_chain(self, recorded):
        for record in recorded.tests('serial').values():
            assert record['test_file'] == 'tests/test_x.py'
            assert record['conftests'] == ['conftest.py', 'tests/conftest.py']

    @pytest.mark.large
    def test_the_session_reads_name_the_root_plugin_and_the_ini_file(self, recorded):
        shards = recorded.shards('serial')

        assert shards
        for _name, shard in shards:
            assert {'df_verify_cache_plugin.py', 'pytest.ini'} <= set(shard['session_reads'])

    @pytest.mark.large
    def test_each_xdist_worker_writes_its_own_shard_and_each_test_appears_once(self, recorded):
        shards = recorded.shards('xdist', '-p', 'xdist', '-n', '2')

        assert shards
        assert all(name.startswith(('shard-gw0-', 'shard-gw1-')) for name, _shard in shards), shards
        assert set(recorded.tests('xdist', '-p', 'xdist', '-n', '2')) == _RECORD_NODEIDS

    @pytest.mark.large
    def test_recording_without_startup_coverage_is_a_usage_error_naming_its_variable(self, recorded, tmp_path):
        env = record_env(recorded.repo, tmp_path / 'record')
        del env[plugin.COVERAGE_ENV]

        done = recorded.repo.run(env)

        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert plugin.COVERAGE_ENV in done.stderr

    @pytest.mark.large
    def test_recording_on_a_core_other_than_ctrace_is_a_usage_error_naming_both(self, recorded, tmp_path):
        env = record_env(recorded.repo, tmp_path / 'record')
        rc_path = Path(env[plugin.COVERAGE_ENV])
        rc_path.write_text(rc_path.read_text().replace('core = ctrace', 'core = sysmon'))

        done = recorded.repo.run(env)

        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert 'sysmon' in done.stderr and 'ctrace' in done.stderr

    @pytest.mark.large
    def test_a_tree_git_cannot_list_ends_the_session_as_a_usage_error_not_a_red(self, tmp_path):
        repo = PluginRepo.create(tmp_path / 'repo', RECORD_FIXTURE_FILES)
        (repo.root / '.git').rename(tmp_path / 'git-away')

        done = repo.run(record_env(repo, tmp_path / 'record'))

        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert 'ls-files' in done.stderr

    @pytest.mark.large
    def test_recording_without_a_record_dir_is_a_usage_error_naming_it(self, recorded):
        done = recorded.repo.run({plugin.RECORD_ENV: '1'})

        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert plugin.RECORD_DIR_ENV in done.stderr

    @pytest.mark.large
    def test_a_nested_pytest_session_records_nothing_into_the_parents_record_dir(self, tmp_path):
        repo = PluginRepo.create(tmp_path / 'repo', {**RECORD_FIXTURE_FILES, 'tests/test_nested.py': _NESTED_TEST})
        record_dir = tmp_path / 'record'

        done = repo.run(record_env(repo, record_dir), 'tests/test_nested.py', '-n', '0')

        assert done.returncode == 0, done.stdout + done.stderr
        observations = recording.read_shards(record_dir)
        assert len(list(record_dir.glob('shard-*.json'))) == 1
        assert [observation.nodeid for observation in observations] == [_NESTED]


_LIMIT = 'tests/test_limit.py::test_limit'
_SERIAL = ('tests', '-n', '0')


@pytest.fixture(scope='module')
def session_recorded(tmp_path_factory: pytest.TempPathFactory) -> RecordRepo:
    recorded = RecordRepo(tmp_path_factory.mktemp('session'), SESSION_FIXTURE_FILES)
    (recorded.repo.root / UNTRACKED_MODULE).write_text('X = 1\n')
    return recorded


class TestSessionInputs:
    @pytest.mark.large
    def test_import_time_names_imported_modules_and_conftests_but_no_collected_test_module(self, session_recorded):
        import_time = set(session_recorded.shard('serial', *_SERIAL)['import_time'])

        assert {'pkg/__init__.py', 'pkg/c.py', 'pkg/d.py', 'tests/conftest.py'} <= import_time, import_time
        assert 'tests/test_limit.py' not in import_time

    @pytest.mark.large
    def test_session_reads_name_collection_reads_and_files_whose_function_bodies_ran(self, session_recorded):
        session_reads = set(session_recorded.shard('serial', *_SERIAL)['session_reads'])

        assert {'plans/y.yaml', 'pkg/d.py'} <= session_reads, session_reads
        assert 'pkg/c.py' not in session_reads

    @pytest.mark.large
    def test_a_test_covers_none_of_the_code_its_session_ran(self, session_recorded):
        covered = set(session_recorded.tests('serial', *_SERIAL)[_LIMIT]['covered'])

        assert not covered & {'pkg/c.py', 'pkg/d.py'}, covered

    @pytest.mark.large
    def test_a_session_with_no_unkeyable_access_at_collection_has_no_session_unkeyable(self, session_recorded):
        assert session_recorded.shard('serial', *_SERIAL)['session_unkeyable'] == []

    @pytest.mark.large
    def test_every_xdist_worker_shard_has_the_same_import_time(self, session_recorded):
        shards = session_recorded.shards('xdist', 'tests', '-p', 'xdist', '-n', '2')

        assert len(shards) == 2, shards
        import_times = {tuple(shard['import_time']) for _name, shard in shards}
        assert len(import_times) == 1, import_times
        assert 'pkg/c.py' in next(iter(import_times))

    @pytest.mark.large
    def test_a_subprocess_in_the_repo_at_collection_is_session_unkeyable_for_every_test(self, session_recorded):
        shard = session_recorded.shard('git', 'tests/collect_git_check.py', '-n', '0')
        _done, record_dir = session_recorded.run('git')

        assert any(str(session_recorded.repo.root) in entry for entry in shard['session_unkeyable']), shard
        (observed,) = recording.read_shards(record_dir)
        assert observed.unkeyable

    @pytest.mark.large
    def test_an_import_of_an_untracked_repository_file_is_session_unkeyable_naming_it(self, session_recorded):
        shard = session_recorded.shard('untracked', 'tests/untracked_import_check.py', '-n', '0')

        assert any(UNTRACKED_MODULE in entry for entry in shard['session_unkeyable']), shard


_C = 'tests/test_c.py::test_'
_G = 'tests/test_shared_git.py::test_g'


class TestSharedFixtures:
    @pytest.mark.large
    @pytest.mark.parametrize('name', ['a', 'b', 'plain'])
    def test_a_module_fixture_counts_for_every_test_of_its_file_whichever_set_it_up(self, session_recorded, name):
        record = session_recorded.tests('serial', *_SERIAL)[f'{_C}{name}']

        assert 'pkg/c.py' in record['covered'], record
        assert 'plans/z.yaml' in record['reads'], record

    @pytest.mark.large
    def test_a_module_fixture_counts_for_no_test_of_another_file(self, session_recorded):
        record = session_recorded.tests('serial', *_SERIAL)[_LIMIT]

        assert 'pkg/c.py' not in record['covered'], record
        assert 'plans/z.yaml' not in record['reads'], record

    @pytest.mark.large
    def test_a_session_fixture_of_a_conftest_counts_for_every_test_under_its_directory(self, session_recorded):
        tests = session_recorded.tests('serial', *_SERIAL)

        assert {f'{_C}a', _LIMIT} <= set(tests)
        assert [nodeid for nodeid, record in tests.items() if 'plans/s.yaml' not in record['reads']] == []

    @pytest.mark.large
    def test_an_unkeyable_module_fixture_makes_every_test_of_its_file_unkeyable(self, session_recorded):
        tests = session_recorded.tests('serial', *_SERIAL)

        for nodeid in (f'{_G}1', f'{_G}2'):
            assert any(str(session_recorded.repo.root) in entry for entry in tests[nodeid]['unkeyable']), tests[nodeid]


#: Tests whose inputs reach the repository other than through a file open or a
#: subprocess cwd in it: a Python child and `git -C` run from tmp, a directory
#: enumeration, and existence probes; plus a tool run purely on scratch.
_REACH_FIXTURE_FILES = {
    'pkg/__init__.py': '',
    'pkg/a.py': 'X = 1\n',
    'scripts/tool.py': 'print("tool")\n',
    'scripts/tool.sh': 'echo tool\n',
    'docs/thread.txt': 'thread\n',
    'docs/stat.txt': 'stat\n',
    'docs/gone.txt': 'gone\n',
    'docs/via_tmp.txt': 'via tmp\n',
    'pkg/target.md': 'target\n',
    'df_pytest_isolation.py': '''\
import subprocess


def run_in_new_session(cmd, *, cwd):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)
''',
    'tests/conftest.py': RECORD_FIXTURE_FILES['tests/conftest.py'],
    'tests/test_reach.py': '''\
import asyncio
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from df_pytest_isolation import run_in_new_session

REPO = Path(__file__).resolve().parent.parent


def test_repo_script_via_helper_in_repo():
    run_in_new_session(['bash', str(REPO / 'scripts' / 'tool.sh')], cwd=REPO)


def test_repo_script_via_helper_in_tmp(tmp_path):
    run_in_new_session(['bash', str(REPO / 'scripts' / 'tool.sh')], cwd=tmp_path)


def test_python_child_in_tmp(tmp_path):
    subprocess.run([sys.executable, str(REPO / 'scripts' / 'tool.py')], cwd=tmp_path, check=True)


def test_git_dash_c_in_tmp(tmp_path):
    subprocess.run(['git', '-C', str(REPO), 'ls-files'], cwd=tmp_path, check=True, capture_output=True)


def test_glob_count():
    assert sorted(path.name for path in (REPO / 'pkg').glob('*.py')) == ['__init__.py', 'a.py']


def test_probes():
    assert (REPO / 'pkg' / 'a.py').exists()
    assert not (REPO / 'pkg' / 'b.py').is_file()


def test_scratch_tool(tmp_path):
    subprocess.run(['git', 'init', '--quiet', str(tmp_path / 'r')], cwd=tmp_path, check=True)


def test_stat_probes():
    os.access(REPO / 'scripts' / 'tool.sh', os.X_OK)
    os.stat(REPO / 'pkg' / 'a.py')
    (REPO / 'docs' / 'stat.txt').lstat()
    os.path.getsize(REPO / 'scripts' / 'tool.py')


def test_resolve_only():
    (REPO / 'pkg' / '__init__.py').resolve()


def test_read_through_tracked_link():
    assert (REPO / 'docs' / 'link.md').read_text() == 'target\\n'


def test_read_through_link_leaving_the_repo():
    (REPO / 'docs' / 'passwd').exists()


def test_read_through_tmp_link_into_the_repo(tmp_path):
    (tmp_path / 'link').symlink_to(REPO / 'docs' / 'via_tmp.txt')
    assert (tmp_path / 'link').read_text() == 'via tmp\\n'


def test_reads_after_its_cwd_was_removed(tmp_path, monkeypatch):
    gone = tmp_path / 'gone'
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    assert (REPO / 'docs' / 'gone.txt').read_text() == 'gone\\n'
    assert (REPO / 'pkg' / 'a.py').exists()
    assert 'a.py' in os.listdir(REPO / 'pkg')


def test_spawns_after_its_cwd_was_removed(tmp_path, monkeypatch):
    gone = tmp_path / 'gone'
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    subprocess.run(['true'], check=True)


def test_thread_read():
    with ThreadPoolExecutor() as pool:
        pool.submit((REPO / 'docs' / 'thread.txt').read_text).result()


def test_to_thread_git_in_repo():
    asyncio.run(asyncio.to_thread(subprocess.run, ['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True))


@pytest.mark.asyncio
async def test_gathered_spawn_in_repo():
    (child,) = await asyncio.gather(
        asyncio.create_subprocess_exec('git', 'rev-parse', 'HEAD', cwd=REPO, stdout=asyncio.subprocess.PIPE),
    )
    await child.communicate()
''',
}
_R = 'tests/test_reach.py::test_'


#: Committed symlinks of the reach fixture: one to a tracked file, one leaving the repository.
_REACH_FIXTURE_LINKS = {'docs/link.md': '../pkg/target.md', 'docs/passwd': '/etc/passwd'}


@pytest.fixture(scope='class')
def reached(tmp_path_factory: pytest.TempPathFactory) -> RecordRepo:
    reach = RecordRepo(tmp_path_factory.mktemp('reach'), _REACH_FIXTURE_FILES)
    for link, target in _REACH_FIXTURE_LINKS.items():
        (reach.repo.root / link).symlink_to(target)
    reach.repo.commit({})
    return reach


class TestRecordModeReach:
    @pytest.mark.large
    @pytest.mark.parametrize('name', ['python_child_in_tmp', 'git_dash_c_in_tmp'])
    def test_a_child_reaching_the_repo_from_tmp_is_recorded_unkeyable(self, reached, name):
        record = reached.tests('serial')[f'{_R}{name}']

        assert record['unkeyable'], record

    @pytest.mark.large
    @pytest.mark.parametrize('name', ['repo_script_via_helper_in_repo', 'repo_script_via_helper_in_tmp'])
    def test_a_child_spawned_through_a_root_test_helper_is_the_tests(self, reached, name):
        record = reached.tests('serial')[f'{_R}{name}']

        assert record['unkeyable'], record

    @pytest.mark.large
    def test_a_child_on_scratch_alone_is_not_unkeyable(self, reached):
        assert reached.tests('serial')[f'{_R}scratch_tool']['unkeyable'] == []

    @pytest.mark.large
    def test_an_enumerated_tracked_directory_is_read_and_a_file_added_there_moves_its_oid(self, reached):
        record = reached.tests('serial')[f'{_R}glob_count']
        before = asyncio.run(tree_objects.tree_of(reached.repo.root, 'HEAD'))

        after = reached.repo.commit({'pkg/b.py': 'Y = 2\n'})

        assert 'pkg' in record['reads']
        assert record['unkeyable'] == []
        oids = [asyncio.run(tree_objects.keyed_ids(reached.repo.root, tree, ['pkg']))['pkg'] for tree in (before, after)]
        assert oids[0] != oids[1]

    @pytest.mark.large
    def test_existence_probes_record_present_and_absent_paths(self, reached):
        record = reached.tests('serial')[f'{_R}probes']

        assert {'pkg/a.py', 'pkg/b.py'} <= set(record['reads'])

    @pytest.mark.large
    def test_stat_class_probes_record_their_paths(self, reached):
        record = reached.tests('serial')[f'{_R}stat_probes']

        assert {'scripts/tool.sh', 'pkg/a.py', 'docs/stat.txt', 'scripts/tool.py'} <= set(record['reads'])

    @pytest.mark.large
    def test_resolving_a_path_probes_neither_it_nor_its_ancestors(self, reached):
        record = reached.tests('serial')[f'{_R}resolve_only']

        assert record['unkeyable'] == []
        assert 'pkg/__init__.py' not in record['reads']

    @pytest.mark.large
    def test_a_read_through_a_tracked_symlink_keys_the_link_and_its_target(self, reached):
        record = reached.tests('serial')[f'{_R}read_through_tracked_link']
        before = asyncio.run(tree_objects.tree_of(reached.repo.root, 'HEAD'))

        after = reached.repo.commit({'pkg/target.md': 'edited\\n'})

        assert {'docs/link.md', 'pkg/target.md'} <= set(record['reads']), record
        assert record['unkeyable'] == []
        ids = [asyncio.run(tree_objects.keyed_ids(reached.repo.root, tree, ['docs/link.md', 'pkg/target.md']))
               for tree in (before, after)]
        assert ids[0]['docs/link.md'] == ids[1]['docs/link.md']
        assert ids[0]['pkg/target.md'] != ids[1]['pkg/target.md']

    @pytest.mark.large
    def test_a_read_through_a_tracked_symlink_leaving_the_repo_is_unkeyable(self, reached):
        record = reached.tests('serial')[f'{_R}read_through_link_leaving_the_repo']

        assert 'docs/passwd' in record['reads']
        assert any('/etc/passwd' in entry for entry in record['unkeyable']), record

    @pytest.mark.large
    def test_a_read_through_a_scratch_symlink_into_the_repo_keys_the_file_it_reaches(self, reached):
        record = reached.tests('serial')[f'{_R}read_through_tmp_link_into_the_repo']

        assert 'docs/via_tmp.txt' in record['reads'], record
        assert record['unkeyable'] == []

    @pytest.mark.large
    def test_reads_after_the_cwd_was_removed_pass_and_are_recorded(self, reached):
        record = reached.tests('serial')[f'{_R}reads_after_its_cwd_was_removed']

        assert record['outcome'] == 'passed', record
        assert {'docs/gone.txt', 'pkg/a.py', 'pkg'} <= set(record['reads']), record
        assert record['unkeyable'] == []

    @pytest.mark.large
    def test_a_spawn_the_observer_cannot_place_passes_and_is_recorded_unkeyable(self, reached):
        record = reached.tests('serial')[f'{_R}spawns_after_its_cwd_was_removed']

        assert record['outcome'] == 'passed', record
        assert any('could not place' in entry for entry in record['unkeyable']), record

    @pytest.mark.large
    def test_a_read_on_a_worker_thread_is_the_tests(self, reached):
        assert 'docs/thread.txt' in reached.tests('serial')[f'{_R}thread_read']['reads']

    @pytest.mark.large
    @pytest.mark.parametrize('name', ['to_thread_git_in_repo', 'gathered_spawn_in_repo'])
    def test_a_spawn_in_the_repo_from_a_thread_or_a_loop_task_is_recorded_unkeyable(self, reached, name):
        record = reached.tests('serial')[f'{_R}{name}']

        assert record['outcome'] == 'passed', record
        assert any('subprocess runs in the repository' in entry for entry in record['unkeyable']), record


_RP = 'tests/test_r.py::test_t'
_ENV_NODE = 'tests/test_env.py::test_env'
_REPLAY_FIXTURE_FILES = {
    'tests/test_r.py': '''\
import pytest


def test_t1():
    pass


def test_t2():
    pass


def test_t3():
    pass


def test_t4():
    assert False


@pytest.mark.skip(reason='fixture')
def test_t5():
    pass
''',
    'tests/test_env.py': '''\
import os


def test_env():
    assert 'DF_VERIFY_CACHE_REPLAY' not in os.environ, os.environ['DF_VERIFY_CACHE_REPLAY']
''',
}


def _replay_entry(nodeid: str, decision: str) -> dict[str, object]:
    evidence = None if decision == 'miss' else zlib.crc32(nodeid.encode())
    return {'decision': decision, 'key': f'key:{nodeid}', 'evidence_event_id': evidence}


_ALL_REPLAY_NODES = (*(f'{_RP}{n}' for n in range(1, 6)), _ENV_NODE)


class ReplayRepo:
    def __init__(self, root: Path) -> None:
        self.repo = PluginRepo.create(root / 'repo', _REPLAY_FIXTURE_FILES)
        self._scratch = root
        self._sessions = 0

    def manifest(self, decisions: Mapping[str, str]) -> tuple[Path, Path]:
        """A manifest deciding *decisions* (nodeid -> decision), and its verdict dir."""
        self._sessions += 1
        verdict_dir = self._scratch / f'verdicts-{self._sessions}'
        manifest = self._scratch / f'manifest-{self._sessions}.json'
        manifest.write_text(json.dumps({
            'format': plugin.REPLAY_MANIFEST_FORMAT,
            'verdict_dir': str(verdict_dir),
            'tests': {nodeid: _replay_entry(nodeid, decision) for nodeid, decision in decisions.items()},
        }))
        return manifest, verdict_dir

    def replay(
        self, decisions: Mapping[str, str], *args: str, env: Mapping[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
        manifest, verdict_dir = self.manifest(decisions)
        done = self.repo.run({plugin.REPLAY_ENV: str(manifest), **(env or {})}, '-rA', *args)
        verdicts = [json.loads(path.read_text()) for path in sorted(verdict_dir.glob('verdict-*.json'))]
        return done, verdicts


@pytest.fixture(scope='class')
def replaying(tmp_path_factory: pytest.TempPathFactory) -> ReplayRepo:
    return ReplayRepo(tmp_path_factory.mktemp('replay'))


_MIXED = {
    f'{_RP}1': 'hit', f'{_RP}2': 'hit', f'{_RP}3': 'would_hit', f'{_RP}4': 'miss', f'{_RP}5': 'miss',
}


class TestReplay:
    @pytest.mark.large
    def test_hit_tests_are_deselected_and_the_rest_run(self, replaying):
        done, _verdicts = replaying.replay(_MIXED, '-n', '0')

        assert outcomes(done.stdout) == {
            f'{_RP}3': 'PASSED', f'{_RP}4': 'FAILED', _ENV_NODE: 'PASSED',
        }, done.stdout + done.stderr
        assert '1 skipped' in done.stdout, done.stdout

    @pytest.mark.large
    def test_one_verdict_names_each_replay_and_each_manifest_tests_outcome(self, replaying):
        done, verdicts = replaying.replay(_MIXED, '-n', '0')

        (verdict,) = verdicts
        assert verdict['format'] == plugin.VERDICT_FORMAT
        assert sorted(verdict['replayed'], key=lambda replayed: replayed['nodeid']) == [
            {'nodeid': nodeid, **{k: v for k, v in _replay_entry(nodeid, 'hit').items() if k != 'decision'}}
            for nodeid in (f'{_RP}1', f'{_RP}2')
        ], done.stdout + done.stderr
        assert verdict['outcomes'] == {f'{_RP}3': 'passed', f'{_RP}4': 'failed', f'{_RP}5': 'skipped'}

    @pytest.mark.large
    @pytest.mark.parametrize('workers', ['0', '2'])
    def test_the_verdict_counts_each_test_that_ran_outside_the_manifest(self, replaying, workers):
        done, verdicts = replaying.replay(_MIXED, '-n', workers)

        (verdict,) = verdicts
        assert verdict['ran_unlisted'] == 1, done.stdout + done.stderr

    @pytest.mark.large
    @pytest.mark.parametrize('workers', ['0', '2'])
    def test_a_session_whose_every_collected_test_replayed_passes(self, replaying, workers):
        done, verdicts = replaying.replay(dict.fromkeys(_ALL_REPLAY_NODES, 'hit'), '-n', workers)

        assert done.returncode == pytest.ExitCode.OK, done.stdout + done.stderr
        assert outcomes(done.stdout) == {}, done.stdout
        (verdict,) = verdicts
        assert sorted(replayed['nodeid'] for replayed in verdict['replayed']) == sorted(_ALL_REPLAY_NODES)
        assert verdict['outcomes'] == {}
        assert verdict['ran_unlisted'] == 0

    @pytest.mark.large
    def test_an_uncollected_hit_replays_nothing_and_keeps_pytests_own_status(self, replaying):
        done, verdicts = replaying.replay({'tests/test_gone.py::test_x': 'hit'}, '-n', '0', '-k', 'no_such_test')

        assert done.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, done.stdout + done.stderr
        (verdict,) = verdicts
        assert verdict['replayed'] == []
        assert verdict['outcomes'] == {}

    @pytest.mark.large
    def test_a_test_does_not_see_the_replay_variable(self, replaying):
        done, _verdicts = replaying.replay({f'{_RP}1': 'hit'}, '-n', '0')

        assert outcomes(done.stdout)[_ENV_NODE] == 'PASSED', done.stdout

    @pytest.mark.large
    @pytest.mark.parametrize('flaw', ['missing', 'not_json', 'wrong_format', 'unknown_decision'])
    def test_an_unreadable_manifest_is_a_usage_error_naming_the_variable_and_file(self, replaying, tmp_path, flaw):
        path = tmp_path / 'manifest.json'
        manifest = {'format': plugin.REPLAY_MANIFEST_FORMAT, 'verdict_dir': str(tmp_path), 'tests': {
            f'{_RP}1': {'decision': 'maybe' if flaw == 'unknown_decision' else 'hit', 'key': 'k', 'evidence_event_id': 1},
        }}
        if flaw == 'wrong_format':
            manifest['format'] = plugin.REPLAY_MANIFEST_FORMAT + 1
        if flaw != 'missing':
            path.write_text('not json' if flaw == 'not_json' else json.dumps(manifest))

        done = replaying.repo.run({plugin.REPLAY_ENV: str(path)}, '-n', '0')

        assert done.returncode == pytest.ExitCode.USAGE_ERROR, done.stdout + done.stderr
        assert plugin.REPLAY_ENV in done.stderr and str(path) in done.stderr, done.stderr

    @pytest.mark.large
    def test_without_the_replay_variable_nothing_is_deselected(self, replaying):
        done = replaying.repo.run({}, '-rA', '-n', '0')

        assert '1 skipped' in done.stdout, done.stdout
        assert set(outcomes(done.stdout)) == set(_ALL_REPLAY_NODES) - {f'{_RP}5'}, done.stdout
        assert 'deselected' not in done.stdout

    @pytest.mark.large
    def test_replay_under_task_role_enforcement_still_deselects(self, replaying):
        done, verdicts = replaying.replay(_MIXED, '-n', '0', env=_ENFORCE)

        assert set(outcomes(done.stdout)) == {f'{_RP}3', f'{_RP}4', _ENV_NODE}, done.stdout
        (verdict,) = verdicts
        assert len(verdict['replayed']) == 2


class TestReplayModes:
    def test_an_absolute_manifest_path_arms_replay(self, tmp_path):
        modes = plugin.modes_from_environ({plugin.REPLAY_ENV: str(tmp_path / 'manifest.json')})

        assert modes == plugin.Modes(record_dir=None, enforce=False, replay=tmp_path / 'manifest.json')

    def test_a_relative_manifest_path_is_a_usage_error_naming_the_variable(self):
        with pytest.raises(pytest.UsageError, match=plugin.REPLAY_ENV):
            plugin.modes_from_environ({plugin.REPLAY_ENV: 'manifest.json'})
