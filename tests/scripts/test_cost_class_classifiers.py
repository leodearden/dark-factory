"""The cost-class vocabulary and its pure classifiers, in ``df_pytest_cost_class``.

Every case here passes literal argv, addresses and paths: nothing spawns,
sleeps, connects or walks. The definition of each class lives in
``docs/test-cost-classes.md``.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from df_pytest_cost_class import (
    COST_CLASS_MARKERS,
    DEFAULT_MODE,
    IMPLIED_COST_CLASSES,
    MODE_ENV,
    CostClass,
    Mode,
    classify_connect,
    classify_sleep,
    classify_spawn,
    classify_walk,
    declared_cost_class,
    resolve_mode,
)

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)


class TestCostClassVocabulary:
    def test_classes_are_totally_ordered_small_to_host(self) -> None:
        assert CostClass.SMALL < CostClass.MEDIUM < CostClass.LARGE < CostClass.HOST
        assert sorted(CostClass) == [CostClass.SMALL, CostClass.MEDIUM, CostClass.LARGE, CostClass.HOST]

    def test_small_is_the_absence_of_a_marker(self) -> None:
        assert CostClass.SMALL.marker is None
        assert [c.marker for c in CostClass if c is not CostClass.SMALL] == ['medium', 'large', 'host']

    def test_marker_table_maps_each_marker_to_its_class(self) -> None:
        assert dict(COST_CLASS_MARKERS) == {
            'medium': CostClass.MEDIUM, 'large': CostClass.LARGE, 'host': CostClass.HOST,
        }


class TestDeclaredCostClass:
    def test_no_cost_mark_is_small(self) -> None:
        assert declared_cost_class([]) is CostClass.SMALL
        assert declared_cost_class(['parametrize', 'timeout']) is CostClass.SMALL

    def test_the_max_of_several_marks_wins(self) -> None:
        assert declared_cost_class(['medium', 'large']) is CostClass.LARGE
        assert declared_cost_class(['host', 'medium']) is CostClass.HOST

    def test_off_gate_buckets_imply_their_class(self) -> None:
        assert dict(IMPLIED_COST_CLASSES) == {
            'integration': CostClass.HOST, 'smoke': CostClass.HOST, 'warm_lane_bash': CostClass.LARGE,
        }
        assert declared_cost_class(['integration']) is CostClass.HOST
        assert declared_cost_class(['warm_lane_bash', 'medium']) is CostClass.LARGE

    @pytest.mark.parametrize('name', ['slow', 'reads_git_history', 'timing'])
    def test_other_buckets_imply_nothing(self, name: str) -> None:
        assert declared_cost_class([name]) is CostClass.SMALL


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    named = {name: tmp_path / name for name in ('repo', 'temp', 'host_bin', 'elsewhere')}
    for path in named.values():
        path.mkdir()
    return named


def _executable(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text('#!/bin/sh\nexit 0\n')
    path.chmod(0o755)
    return path


def _spawn(
    argv: list[str], roots: dict[str, Path], path_env: str | None = None, cwd: Path | None = None,
) -> CostClass:
    searched = str(roots['elsewhere']) if path_env is None else path_env
    return classify_spawn(
        argv, path_env=searched, repo_root=roots['repo'], temp_root=roots['temp'],
        cwd=None if cwd is None else str(cwd),
    )


_TOOLCHAIN_NAMES = [
    'uv', 'uvx', 'pyright', 'basedpyright', 'npx', 'npm', 'node', 'bwrap',
    'cargo', 'docker', 'podman', 'playwright', 'chromium', 'pytest',
]


class TestClassifySpawn:
    @pytest.mark.parametrize('name', _TOOLCHAIN_NAMES)
    def test_toolchain_executables_are_large_by_basename(self, name: str, roots: dict[str, Path]) -> None:
        assert _spawn([name, 'run', 'x'], roots) is CostClass.LARGE
        real = _executable(roots['elsewhere'], name)
        assert _spawn([str(real)], roots) is CostClass.LARGE

    @pytest.mark.parametrize('name', _TOOLCHAIN_NAMES)
    @pytest.mark.defect('review:8398:bf9dd809f526')
    def test_a_toolchain_path_naming_no_file_is_medium(self, name: str, roots: dict[str, Path]) -> None:
        assert _spawn([str(roots['elsewhere'] / 'hermetic-uv' / name), 'run'], roots) is CostClass.MEDIUM

    @pytest.mark.defect('review:8398:bf9dd809f526')
    def test_the_absent_hermetic_uv_is_medium_bare_and_in_a_script(self, roots: dict[str, Path]) -> None:
        assert _spawn(['/nonexistent/hermetic-uv/uv', 'run'], roots) is CostClass.MEDIUM
        argv = ['bash', '-c', '/nonexistent/hermetic-uv/uv run --project orchestrator x']
        assert _spawn(argv, roots) is CostClass.MEDIUM

    @pytest.mark.defect('review:8398:bf9dd809f526')
    def test_a_toolchain_path_naming_a_non_executable_file_is_medium(self, roots: dict[str, Path]) -> None:
        unrunnable = roots['elsewhere'] / 'uv'
        unrunnable.write_text('#!/bin/sh\nexit 0\n')
        assert _spawn([str(unrunnable), 'run'], roots) is CostClass.MEDIUM

    @pytest.mark.defect('review:8398:bf9dd809f526')
    def test_python_dash_m_through_a_missing_interpreter_is_medium(self, roots: dict[str, Path]) -> None:
        missing = roots['repo'] / '.venv' / 'bin' / 'python3.13'
        assert _spawn([str(missing), '-m', 'pytest', 'tests/'], roots) is CostClass.MEDIUM

    @pytest.mark.defect('review:8398:bf9dd809f526')
    def test_an_unresolved_toolchain_searched_only_under_temp_is_medium(self, roots: dict[str, Path]) -> None:
        searched = [roots['temp'] / 'bin', roots['temp'] / 'tools']
        for directory in searched:
            directory.mkdir()
        path_env = ':'.join(str(directory) for directory in searched)
        assert _spawn(['uv', 'run'], roots, path_env=path_env) is CostClass.MEDIUM
        assert _spawn(['uv', 'run'], roots, path_env=str(searched[0])) is CostClass.MEDIUM
        assert _spawn(['sh', '-c', 'uv run x'], roots, path_env=path_env) is CostClass.MEDIUM

    def test_an_unresolved_toolchain_is_large_while_its_path_reaches_outside_temp(
        self, roots: dict[str, Path],
    ) -> None:
        assert _spawn(['uv', 'run'], roots, path_env=f'{roots["temp"]}/bin:{roots["elsewhere"]}') is CostClass.LARGE
        assert _spawn(['uv', 'run'], roots, path_env=str(roots['elsewhere'])) is CostClass.LARGE

    @pytest.mark.parametrize('name', ['uv', 'pytest', 'cargo'])
    def test_a_toolchain_name_resolving_to_a_fake_under_temp_is_medium(
        self, name: str, roots: dict[str, Path],
    ) -> None:
        fake = _executable(roots['temp'], name)
        _executable(roots['host_bin'], name)
        path_env = f'{roots["temp"]}:{roots["host_bin"]}'
        assert _spawn([name, 'run'], roots, path_env=path_env) is CostClass.MEDIUM
        assert _spawn([str(fake), 'run'], roots) is CostClass.MEDIUM
        assert _spawn(['bash', '-c', f'{name} run x'], roots, path_env=path_env) is CostClass.MEDIUM

    @pytest.mark.parametrize('where', ['host_bin', 'repo'])
    def test_a_toolchain_name_resolving_outside_temp_is_large(self, where: str, roots: dict[str, Path]) -> None:
        real = _executable(roots[where], 'uv')
        assert _spawn(['uv', 'run'], roots, path_env=str(roots[where])) is CostClass.LARGE
        assert _spawn([str(real), 'run'], roots) is CostClass.LARGE

    @pytest.mark.parametrize('module', ['pytest', 'pyright'])
    def test_python_dash_m_of_a_toolchain_module_is_large(self, module: str, roots: dict[str, Path]) -> None:
        venv_bin = roots['repo'] / '.venv' / 'bin'
        venv_bin.mkdir(parents=True)
        interpreter = _executable(venv_bin, 'python3.13')
        assert _spawn([str(interpreter), '-m', module, 'tests/'], roots) is CostClass.LARGE
        assert _spawn(['python', '-X', 'dev', '-m', module], roots) is CostClass.LARGE

    def test_python_running_another_module_is_medium(self, roots: dict[str, Path]) -> None:
        assert _spawn(['python', '-m', 'json.tool'], roots) is CostClass.MEDIUM
        assert _spawn(['python', '-c', 'print(1)'], roots) is CostClass.MEDIUM

    @pytest.mark.parametrize('name', ['systemctl', 'journalctl', 'loginctl', 'crontab', 'systemd-run', 'busctl'])
    def test_a_host_executable_resolving_outside_temp_and_repo_is_host(
        self, name: str, roots: dict[str, Path],
    ) -> None:
        _executable(roots['host_bin'], name)
        assert _spawn([name, '--user'], roots, path_env=str(roots['host_bin'])) is CostClass.HOST

    def test_a_host_executable_given_by_absolute_path_is_host(self, roots: dict[str, Path]) -> None:
        real = _executable(roots['host_bin'], 'systemctl')
        assert _spawn([str(real), 'status'], roots) is CostClass.HOST

    @pytest.mark.defect('review:8398:23c57d1cdc78')
    def test_a_tests_own_fake_filesystem_probes_do_not_steer_resolution(
        self, roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _executable(roots['host_bin'], 'systemctl')
        monkeypatch.setattr(os, 'access', lambda *_args, **_kwargs: False)
        monkeypatch.setattr(os.path, 'exists', lambda *_args, **_kwargs: False)
        monkeypatch.setattr(os.path, 'isdir', lambda *_args, **_kwargs: False)
        assert _spawn(['systemctl', 'status'], roots, path_env=str(roots['host_bin'])) is CostClass.HOST

    @pytest.mark.parametrize('where', ['temp', 'repo'])
    def test_the_same_name_resolving_to_a_fake_is_medium(self, where: str, roots: dict[str, Path]) -> None:
        fake_bin = roots[where] / 'bin'
        fake_bin.mkdir()
        _executable(fake_bin, 'systemctl')
        path_env = f'{fake_bin}:{roots["host_bin"]}'
        _executable(roots['host_bin'], 'systemctl')
        assert _spawn(['systemctl', 'status'], roots, path_env=path_env) is CostClass.MEDIUM

    def test_a_host_name_that_resolves_nowhere_is_medium(self, roots: dict[str, Path]) -> None:
        assert _spawn(['journalctl'], roots, path_env=str(roots['elsewhere'])) is CostClass.MEDIUM

    @pytest.mark.parametrize('argv', [
        ['git', 'status'], ['bash', 'x.sh'], ['/repo/scripts/first_party.py', '--flag'],
        ['/usr/bin/python3', '-c', 'pass'], ['true'],
    ])
    def test_any_other_spawn_is_medium(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.MEDIUM


    @pytest.mark.parametrize('argv', [
        ['/bin/sh', '-c', 'pytest -p no:xdist -q tests/'],
        ['bash', '-c', 'cd orchestrator && uv run pytest'],
        ['sh', '-c', 'FOO=1 exec npx pyright'],
        ['sh', '-c', 'echo ok; python -m pytest'],
    ])
    def test_a_shell_script_running_a_toolchain_is_large(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.LARGE

    def test_a_shell_script_running_a_host_executable_is_host(self, roots: dict[str, Path]) -> None:
        _executable(roots['host_bin'], 'systemctl')
        argv = ['/bin/sh', '-c', 'systemctl --user status x | cat']
        assert _spawn(argv, roots, path_env=str(roots['host_bin'])) is CostClass.HOST

    @pytest.mark.parametrize('argv', [
        ['bash', '-lc', 'uv run pytest'],
        ['sh', '-ec', 'npx pyright'],
        ['bash', '-o', 'pipefail', '-c', 'uv run x | cat'],
        ['bash', '-eo', 'pipefail', '-c', 'uv run x'],
        ['bash', '--norc', '--rcfile', 'rc', '-c', 'uv run x'],
        ['sh', '-e', '-c', 'pytest'],
        ['sh', '-c', '--', 'pytest'],
    ])
    def test_a_shell_script_after_leading_options_is_still_read(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.LARGE

    @pytest.mark.parametrize('argv', [
        ['bash', '-e', 'uv'],
        ['bash', '-o', 'pipefail', 'pytest'],
        ['bash', '--rcfile', 'uv', 'x.sh'],
    ])
    def test_a_shell_running_a_script_file_reads_no_script(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.MEDIUM

    @pytest.mark.parametrize('argv', [
        ['/usr/bin/bash', '-n', '-c', 'cd a && uv run pytest tests/ -n 4'],
        ['bash', '-nc', 'pytest -k "a && b" tests/'],
        ['sh', '-cn', 'npx pyright'],
        ['bash', '-o', 'noexec', '-c', 'uv run x'],
        ['bash', '-n', '-c', '--', 'pytest'],
    ])
    def test_a_shell_that_only_parses_its_script_runs_none_of_it(
        self, argv: list[str], roots: dict[str, Path],
    ) -> None:
        assert _spawn(argv, roots) is CostClass.MEDIUM

    @pytest.mark.parametrize('argv', [
        ['bash', '-n', '+n', '-c', 'uv run x'],
        ['bash', '-o', 'noexec', '+o', 'noexec', '-c', 'uv run x'],
        ['bash', '-O', 'noexec', '-c', 'uv run x'],
    ])
    def test_a_shell_whose_noexec_is_cleared_runs_its_script(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.LARGE

    def test_a_relative_program_path_resolves_against_the_spawn_cwd(self, roots: dict[str, Path]) -> None:
        bin_dir = roots['repo'] / 'node_modules' / '.bin'
        bin_dir.mkdir(parents=True)
        _executable(bin_dir, 'pyright')
        argv = ['./node_modules/.bin/pyright', '--outputjson']
        assert _spawn(argv, roots, cwd=roots['repo']) is CostClass.LARGE
        assert _spawn(argv, roots, cwd=roots['elsewhere']) is CostClass.MEDIUM
        assert _spawn(['sh', '-c', './node_modules/.bin/pyright'], roots, cwd=roots['repo']) is CostClass.LARGE

    @pytest.mark.parametrize('argv', [
        ['/bin/sh', '-c', 'echo hi && git status'],
        ['sh', '-c', "echo 'unterminated"],
        ['sh', '-c'],
    ])
    def test_any_other_shell_script_is_medium(self, argv: list[str], roots: dict[str, Path]) -> None:
        assert _spawn(argv, roots) is CostClass.MEDIUM


class TestClassifyConnect:
    def test_a_unix_socket_is_medium(self) -> None:
        assert classify_connect(socket.AF_UNIX, '/run/user/1000/bus') is CostClass.MEDIUM
        assert classify_connect(socket.AF_UNIX, b'\0abstract') is CostClass.MEDIUM

    @pytest.mark.parametrize(('family', 'address'), [
        (socket.AF_INET, ('127.0.0.1', 8002)),
        (socket.AF_INET, ('127.3.4.5', 80)),
        (socket.AF_INET, ('localhost', 80)),
        (socket.AF_INET6, ('::1', 80, 0, 0)),
        (socket.AF_INET6, ('::ffff:127.0.0.1', 80, 0, 0)),
    ])
    def test_loopback_is_medium(self, family: socket.AddressFamily, address: tuple[object, ...]) -> None:
        assert classify_connect(family, address) is CostClass.MEDIUM

    @pytest.mark.parametrize(('family', 'address'), [
        (socket.AF_INET, ('10.0.0.5', 6379)),
        (socket.AF_INET, ('api.openai.com', 443)),
        (socket.AF_INET6, ('2001:db8::1', 443, 0, 0)),
    ])
    def test_any_other_address_is_host(self, family: socket.AddressFamily, address: tuple[object, ...]) -> None:
        assert classify_connect(family, address) is CostClass.HOST


class TestClassifySleep:
    @pytest.mark.parametrize('seconds', [0, 0.001, 0.049])
    def test_a_short_sleep_costs_nothing(self, seconds: float) -> None:
        assert classify_sleep(seconds) is None

    @pytest.mark.parametrize('seconds', [0.05, 0.06, 2])
    def test_a_sleep_at_the_threshold_or_above_is_medium(self, seconds: float) -> None:
        assert classify_sleep(seconds) is CostClass.MEDIUM


class TestClassifyWalk:
    def _walk(self, root: str | bytes | Path, roots: dict[str, Path], *prefixes: Path, cwd: Path | None = None) -> CostClass | None:
        return classify_walk(
            root, repo_root=roots['repo'], temp_root=roots['temp'], prefixes=prefixes,
            cwd=cwd or roots['elsewhere'],
        )

    def test_a_walk_under_the_temp_root_costs_nothing(self, roots: dict[str, Path]) -> None:
        assert self._walk(roots['temp'] / 'pytest-of-x' / 'case', roots) is None

    def test_a_walk_under_an_interpreter_prefix_costs_nothing(self, roots: dict[str, Path]) -> None:
        venv = roots['repo'] / '.venv'
        assert self._walk(venv / 'lib' / 'python3.13' / 'site-packages', roots, venv) is None

    def test_a_walk_under_the_repo_root_is_medium(self, roots: dict[str, Path]) -> None:
        assert self._walk(roots['repo'] / 'orchestrator' / 'src', roots) is CostClass.MEDIUM
        assert self._walk(roots['repo'], roots) is CostClass.MEDIUM

    def test_a_walk_anywhere_else_is_host(self, roots: dict[str, Path]) -> None:
        assert self._walk('/etc', roots) is CostClass.HOST
        assert self._walk(roots['elsewhere'] / '.config', roots) is CostClass.HOST
        assert self._walk(roots['repo'].parent, roots) is CostClass.HOST

    def test_a_relative_root_resolves_against_the_given_cwd(self, roots: dict[str, Path]) -> None:
        assert self._walk('orchestrator', roots, cwd=roots['repo']) is CostClass.MEDIUM
        assert self._walk('.', roots, cwd=roots['temp']) is None
        assert self._walk(b'sub', roots, cwd=roots['elsewhere']) is CostClass.HOST


class TestResolveMode:
    @pytest.mark.parametrize(('value', 'mode'), [('off', Mode.OFF), ('warn', Mode.WARN), ('raise', Mode.RAISE)])
    def test_each_allowed_value_names_its_mode(self, value: str, mode: Mode) -> None:
        assert resolve_mode({MODE_ENV: value}) is mode

    def test_unset_falls_back_to_the_default(self) -> None:
        assert resolve_mode({}) is DEFAULT_MODE

    @pytest.mark.parametrize('value', ['', 'RAISE', 'strict', '1'])
    def test_any_other_value_is_a_usage_error(self, value: str) -> None:
        with pytest.raises(pytest.UsageError) as raised:
            resolve_mode({MODE_ENV: value})
        message = str(raised.value)
        assert MODE_ENV in message
        assert all(allowed in message for allowed in ('off', 'warn', 'raise'))
