"""Real calls through the cost-class interception layer, inside explicit inner scopes.

Only the innermost scope on the current thread is charged, so each costly call
below is held to the ``cost_class_scope`` the test opens, not to the item. The
calls are real (git, bash, fork, loopback connects), so the module is medium.
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from subprocess import Popen

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from df_pytest_cost_class import (
    REPO_ROOT,
    CallKind,
    CostClass,
    CostClassViolation,
    CostClassWarning,
    CostfulCall,
    Mode,
    cost_class_scope,
    install_interception,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_DIR = REPO_ROOT / 'docs'
SMALL, MEDIUM, LARGE = CostClass.SMALL, CostClass.MEDIUM, CostClass.LARGE

_WALKS = {
    'os.walk': lambda root: os.walk(root),
    'rglob': lambda root: Path(root).rglob('*.md'),
    'glob': lambda root: Path(root).glob('**/*.md'),
    'glob.glob': lambda root: glob.glob(f'{root}/**/*.md', recursive=True),
    'glob.iglob': lambda root: glob.iglob(f'{root}/**/*.md', recursive=True),
}
if sys.version_info >= (3, 12):
    _WALKS['Path.walk'] = lambda root: Path(root).walk()


@pytest.fixture
def listener() -> Iterator[tuple[str, int]]:
    with socket.create_server(('127.0.0.1', 0)) as server:
        yield server.getsockname()


@pytest.fixture
def fake_uv_path(tmp_path: Path) -> str:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    uv = bin_dir / 'uv'
    uv.write_text('#!/bin/sh\nexit 0\n')
    uv.chmod(0o755)
    return f'{bin_dir}{os.pathsep}{os.environ.get("PATH", "")}'


def _raising(declared: CostClass = SMALL):
    return cost_class_scope(declared=declared, mode=Mode.RAISE, label='inner')


class TestSmallScopeRaises:
    def test_a_spawn_raises_before_any_process_starts(self, tmp_path: Path) -> None:
        marker = tmp_path / 'spawned'
        with _raising(), pytest.raises(CostClassViolation):
            subprocess.run(['touch', str(marker)], check=False)
        assert not marker.exists()

    def test_the_message_names_class_call_requirement_remedy_and_docs(self) -> None:
        with _raising(), pytest.raises(CostClassViolation) as raised:
            subprocess.run(['true'], check=False)
        message = str(raised.value)
        assert 'small' in message
        assert f'`{shlex.join(["true"])}`' in message
        assert 'requires medium' in message
        assert 'mark it medium or call the entry point' in message
        assert 'docs/test-cost-classes.md' in message

    def test_a_pre_bound_popen_reference_raises(self) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            Popen(['true'])

    async def test_an_asyncio_subprocess_raises(self) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            await asyncio.create_subprocess_exec('true')

    def test_os_system_raises(self) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            os.system('true')

    @pytest.mark.parametrize(('name', 'program'), [('posix_spawn', shutil.which('true')), ('posix_spawnp', 'true')])
    def test_posix_spawn_raises(self, name: str, program: str) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            pid = getattr(os, name)(program, ['true'], dict(os.environ))
            os.waitpid(pid, 0)

    def test_os_fork_raises(self) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            pid = os.fork()
            if pid == 0:
                os._exit(0)
            os.waitpid(pid, 0)

    def test_a_long_sleep_raises_and_a_short_one_does_not(self) -> None:
        with _raising() as scope:
            time.sleep(0)
            with pytest.raises(CostClassViolation):
                time.sleep(0.06)
        assert [v.kind for v in scope.violations] == [CallKind.SLEEP]

    async def test_a_long_asyncio_sleep_raises_and_sleep_zero_does_not(self) -> None:
        with _raising() as scope:
            await asyncio.sleep(0)
            with pytest.raises(CostClassViolation):
                await asyncio.sleep(0.06)
        assert [v.kind for v in scope.violations] == [CallKind.SLEEP]

    def test_a_loopback_connect_raises(self, listener: tuple[str, int]) -> None:
        with _raising(), pytest.raises(CostClassViolation):
            socket.create_connection(listener)

    def test_connect_ex_raises(self, listener: tuple[str, int]) -> None:
        with socket.socket() as sock, _raising(), pytest.raises(CostClassViolation):
            sock.connect_ex(listener)

    @pytest.mark.parametrize('walk', list(_WALKS.values()), ids=list(_WALKS))
    def test_a_walk_over_the_repo_raises_and_over_tmp_path_does_not(self, walk, tmp_path: Path) -> None:
        with _raising() as scope:
            list(walk(tmp_path))
            with pytest.raises(CostClassViolation):
                list(walk(REPO_DIR))
        assert [v.kind for v in scope.violations] == [CallKind.WALK]

    @pytest.mark.parametrize('listing', [
        lambda root: Path(root).glob('*.md'),
        lambda root: glob.glob(f'{root}/*.md'),
        lambda root: glob.glob(f'{root}/**/*.md'),
    ], ids=['Path.glob', 'glob.glob', 'glob.glob-not-recursive'])
    def test_a_one_directory_glob_is_a_listing_not_a_walk(self, listing) -> None:
        with _raising() as scope:
            list(listing(REPO_DIR))
        assert scope.violations == []


class TestHigherClasses:
    def test_a_medium_scope_admits_git_and_a_first_party_script(self, tmp_path: Path) -> None:
        script = tmp_path / 'x.sh'
        script.write_text('exit 0\n')
        with _raising(MEDIUM) as scope:
            assert subprocess.run(['git', '--version'], capture_output=True, check=False).returncode == 0
            assert subprocess.run(['bash', str(script)], check=False).returncode == 0
            assert subprocess.run([sys.executable, '-c', 'pass'], check=False).returncode == 0
        assert scope.violations == []

    def test_a_medium_scope_refuses_a_toolchain_spawn(self) -> None:
        with _raising(MEDIUM), pytest.raises(CostClassViolation, match='requires large'):
            subprocess.run([sys.executable, '-m', 'pytest', '--version'], check=False)

    def test_a_large_scope_admits_a_toolchain_spawn(self) -> None:
        with _raising(LARGE) as scope, pytest.raises(FileNotFoundError):
            subprocess.run(['uv', 'run'], env={'PATH': str(REPO_DIR)}, check=False)
        assert scope.violations == []

    def test_a_relative_toolchain_path_is_classified_in_the_popen_cwd(self) -> None:
        bin_dir = Path(sys.executable).parent
        if not (bin_dir / 'pytest').is_file():
            pytest.skip(f'no pytest entry point beside {sys.executable}')
        with _raising(MEDIUM), pytest.raises(CostClassViolation, match='requires large'):
            subprocess.run(['./pytest', '--version'], cwd=bin_dir, check=False)

    def test_a_medium_scope_runs_a_faked_toolchain(self, fake_uv_path: str) -> None:
        with _raising(MEDIUM) as scope:
            assert subprocess.run(['uv', 'run'], env={'PATH': fake_uv_path}, check=False).returncode == 0
        assert scope.violations == []


class TestTheCodeUnderTestsPatches:
    def test_a_test_patching_shutil_which_still_spawns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(shutil, 'which', lambda name: None)
        with _raising(MEDIUM) as scope:
            assert subprocess.run(['true'], check=False).returncode == 0
        assert scope.violations == []


class TestModesAndRecording:
    def test_warn_lets_the_call_proceed_and_warns(self) -> None:
        with (
            cost_class_scope(declared=SMALL, mode=Mode.WARN, label='inner') as scope,
            pytest.warns(CostClassWarning, match='requires medium'),
        ):
            assert subprocess.run(['true'], check=False).returncode == 0
        assert scope.violations == [CostfulCall(CallKind.SPAWN, 'true', MEDIUM)]
        assert issubclass(CostClassWarning, UserWarning)

    def test_off_lets_the_call_proceed_silently_and_still_records(self) -> None:
        with cost_class_scope(declared=SMALL, mode=Mode.OFF, label='inner') as scope, warnings.catch_warnings():
            warnings.simplefilter('error')
            assert subprocess.run(['true'], check=False).returncode == 0
        assert scope.violations == [CostfulCall(CallKind.SPAWN, 'true', MEDIUM)]

    def test_a_swallowed_violation_is_still_recorded(self) -> None:
        with _raising() as scope, contextlib.suppress(Exception):
            os.walk(REPO_DIR)
        assert [v.kind for v in scope.violations] == [CallKind.WALK]

    def test_only_the_innermost_scope_is_charged(self) -> None:
        with (
            _raising(LARGE) as outer,
            cost_class_scope(declared=SMALL, mode=Mode.OFF, label='innermost') as inner,
        ):
            os.walk(REPO_DIR)
        assert [v.kind for v in inner.violations] == [CallKind.WALK]
        assert outer.violations == []

    def test_a_thread_started_inside_the_scope_is_not_charged(self) -> None:
        errors: list[BaseException] = []

        def work() -> None:
            try:
                os.walk(REPO_DIR)
            except BaseException as exc:
                errors.append(exc)

        with _raising() as scope:
            thread = threading.Thread(target=work)
            thread.start()
            thread.join()
        assert errors == []
        assert scope.violations == []

    def test_outside_any_scope_every_call_passes_through(self, listener: tuple[str, int]) -> None:
        install_interception()
        results: list[object] = []

        def work() -> None:
            results.append(next(os.walk(REPO_DIR))[0])
            with socket.create_connection(listener):
                results.append('connected')

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        assert results == [str(REPO_DIR), 'connected']


def test_a_message_naming_undecodable_bytes_is_still_utf8() -> None:
    root = os.fsencode(REPO_DIR) + b'/\xff'
    with _raising(), pytest.raises(CostClassViolation) as raised:
        os.walk(root)
    message = str(raised.value)
    assert message.encode('utf-8').decode('utf-8') == message
    assert '\\xff' in message or '\\udcff' in message


def test_a_walk_of_tmp_path_stays_free_when_a_test_rebases_tempfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    private = tmp_path / 'private'
    private.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(private))
    with _raising() as scope:
        os.walk(tmp_path / 'elsewhere-in-basetemp')
    assert scope.violations == []
