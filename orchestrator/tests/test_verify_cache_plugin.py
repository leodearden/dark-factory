"""The per-test recorder's pytest plugin: read classes, modes and enforcement (task 5656)."""

from __future__ import annotations

import socket
from pathlib import Path

import df_verify_cache_plugin as plugin
import pytest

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

        assert modes.inert
        assert modes.record_dir is None
        assert not modes.enforce

    def test_record_with_an_absolute_dir_records(self, tmp_path):
        modes = plugin.modes_from_environ({plugin.RECORD_ENV: '1', plugin.RECORD_DIR_ENV: str(tmp_path)})

        assert modes.record_dir == tmp_path
        assert not modes.inert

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
