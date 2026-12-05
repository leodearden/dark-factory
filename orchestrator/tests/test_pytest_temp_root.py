"""The per-leg private pytest temp root: allocation, export and removal (task 10939)."""

from __future__ import annotations

import asyncio
import getpass
import itertools
import logging
import os
import secrets
import shlex
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
from _held_private_root_call import LEG_STEP_TIMEOUT_SECS, held_under_private_roots
from _orch_helpers import wait_responsive

from orchestrator.pytest_temp_root import (
    KEEP_EVERY_SESSION_ADDOPTS,
    PYTEST_ADDOPTS_ENV,
    PYTEST_TEMP_ROOT_ENV,
    STALE_ROOT_AGE_SECS,
    PytestTempRoot,
    private_pytest_temp_root,
    private_roots_dir,
)

pytestmark = pytest.mark.asyncio

AF_UNIX_PATH_LIMIT_BYTES = 108
SOCKET_HEADROOM_BYTES = 10
REPRESENTATIVE_HOST_TEMP_DIR = Path('/tmp')


@pytest.fixture
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'tmp'
    directory.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(directory))
    return directory


def build_pytest_shaped_tree(root: Path) -> None:
    test_dir = root / f'pytest-of-{getpass.getuser()}' / 'pytest-0' / 'popen-gw0' / 'test_x0'
    test_dir.mkdir(parents=True)
    (test_dir / 'file').write_text('x')
    read_only = root / 'read-only'
    read_only.mkdir()
    (read_only / 'file').write_text('x')
    read_only.chmod(0o500)


async def test_a_root_is_a_fresh_empty_dir_in_the_private_roots_dir(temp_dir: Path) -> None:
    assert private_roots_dir() == temp_dir / f'dfpt-{os.getuid()}'
    async with private_pytest_temp_root() as outer, private_pytest_temp_root() as inner:
        for root in (outer, inner):
            assert root.path is not None
            assert root.path.is_dir()
            assert list(root.path.iterdir()) == []
            assert root.path.parent == private_roots_dir()
        assert outer.path != inner.path


async def test_a_socket_in_a_tests_tmp_path_under_a_root_leaves_10_bytes_under_the_af_unix_limit(
    temp_dir: Path,
) -> None:
    async with private_pytest_temp_root() as root:
        assert root.path is not None
        root_on_the_host = REPRESENTATIVE_HOST_TEMP_DIR / root.path.relative_to(temp_dir)
    tmp_path_name_truncated_by_pytest = 't' * 30 + '0'
    socket_path = (
        root_on_the_host / 'pytest-of-leo' / 'pytest-0' / 'popen-gw3'
        / tmp_path_name_truncated_by_pytest / 'daemon.sock'
    )
    socket_path_bytes = len(os.fsencode(socket_path))
    headroom = AF_UNIX_PATH_LIMIT_BYTES - socket_path_bytes
    assert headroom >= SOCKET_HEADROOM_BYTES, (
        f'{socket_path} is {socket_path_bytes} bytes, leaving {headroom} under the '
        f'{AF_UNIX_PATH_LIMIT_BYTES}-byte AF_UNIX limit; at least {SOCKET_HEADROOM_BYTES} are required'
    )


LEG_ROOT = PytestTempRoot(Path('/leg-root'))


def addopts_tokens(env: dict[str, str]) -> list[str]:
    return shlex.split(env[PYTEST_ADDOPTS_ENV])


async def test_export_names_the_root_over_any_ambient_one_and_keeps_every_session_under_it() -> None:
    env = {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    exported = LEG_ROOT.export_into(env)
    assert exported.keys() == {'A', PYTEST_TEMP_ROOT_ENV, PYTEST_ADDOPTS_ENV}
    assert exported['A'] == '1'
    assert exported[PYTEST_TEMP_ROOT_ENV] == '/leg-root'
    assert addopts_tokens(exported) == list(KEEP_EVERY_SESSION_ADDOPTS)
    assert env == {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    assert PYTEST_TEMP_ROOT_ENV == 'PYTEST_DEBUG_TEMPROOT'
    assert PYTEST_ADDOPTS_ENV == 'PYTEST_ADDOPTS'


async def test_the_retention_option_is_the_whole_addopts_when_nothing_else_sets_it() -> None:
    exported = LEG_ROOT.export_into({}, overlaid_on={'A': '1'})
    assert addopts_tokens(exported) == list(KEEP_EVERY_SESSION_ADDOPTS)


async def test_the_retention_option_follows_the_envs_own_addopts() -> None:
    exported = LEG_ROOT.export_into({PYTEST_ADDOPTS_ENV: '-x --tb=short'})
    assert addopts_tokens(exported) == ['-x', '--tb=short', *KEEP_EVERY_SESSION_ADDOPTS]


async def test_the_retention_option_follows_the_addopts_the_env_is_overlaid_on() -> None:
    exported = LEG_ROOT.export_into({}, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'})
    assert addopts_tokens(exported) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]


async def test_the_envs_own_addopts_wins_over_the_one_it_is_overlaid_on() -> None:
    exported = LEG_ROOT.export_into(
        {PYTEST_ADDOPTS_ENV: '--tb=short'}, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'},
    )
    assert addopts_tokens(exported) == ['--tb=short', *KEEP_EVERY_SESSION_ADDOPTS]


async def test_an_addopts_already_carrying_the_retention_option_keeps_one_copy() -> None:
    outer_leg = LEG_ROOT.export_into({PYTEST_ADDOPTS_ENV: '-x'})
    assert addopts_tokens(LEG_ROOT.export_into(outer_leg)) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]
    nested = LEG_ROOT.export_into({}, overlaid_on=outer_leg)
    assert addopts_tokens(nested) == ['-x', *KEEP_EVERY_SESSION_ADDOPTS]


async def test_without_a_private_root_no_retention_option_is_exported() -> None:
    env = {'A': '1'}
    assert PytestTempRoot(None).export_into(env, overlaid_on={PYTEST_ADDOPTS_ENV: '-x'}) == env


async def test_the_root_and_everything_under_it_is_removed_on_exit(temp_dir: Path) -> None:
    async with private_pytest_temp_root() as root:
        assert root.path is not None
        build_pytest_shaped_tree(root.path)
    assert not root.path.exists()
    assert private_roots_dir().is_dir()


async def test_removal_never_follows_a_symlink_out_of_the_root(
    tmp_path: Path, temp_dir: Path,
) -> None:
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'kept').write_text('x')
    outside.chmod(0o500)
    try:
        async with private_pytest_temp_root() as root:
            assert root.path is not None
            read_only = root.path / 'read-only'
            read_only.mkdir()
            (read_only / 'link').symlink_to(outside)
            read_only.chmod(0o500)
        assert not root.path.exists()
        assert outside.stat().st_mode & 0o777 == 0o500
        assert (outside / 'kept').read_text() == 'x'
    finally:
        outside.chmod(0o700)


async def test_the_root_is_removed_when_the_body_raises(temp_dir: Path) -> None:
    class Boom(Exception):
        pass

    allocated: list[PytestTempRoot] = []
    with pytest.raises(Boom):
        async with private_pytest_temp_root() as root:
            allocated.append(root)
            assert root.path is not None
            build_pytest_shaped_tree(root.path)
            raise Boom
    [root] = allocated
    assert root.path is not None
    assert not root.path.exists()
    assert private_roots_dir().is_dir()


async def test_allocation_failure_runs_the_body_with_env_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'missing'))
    env = {'A': '1'}
    ran = False
    with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
        async with private_pytest_temp_root() as root:
            ran = True
            assert root.path is None
            assert root.export_into(env) == env
    assert ran
    assert any(
        record.name == 'orchestrator.pytest_temp_root' and record.levelno == logging.WARNING
        for record in caplog.records
    )


def _leg_dir_names_drawn_from(names: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Make secrets.token_hex hand out *names* in order, repeating the last."""
    drawn = itertools.chain(names, itertools.repeat(names[-1]))
    monkeypatch.setattr(secrets, 'token_hex', lambda *_: next(drawn))


def _taken_leg_dir(name: str) -> Path:
    private_roots_dir().mkdir(mode=0o700)
    taken = private_roots_dir() / name
    taken.mkdir()
    (taken / 'file').write_text('x')
    return taken


async def test_a_leg_dir_name_already_taken_is_skipped_not_adopted(
    temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _leg_dir_names_drawn_from(['beef', 'cafe'], monkeypatch)
    taken = _taken_leg_dir('beef')

    async with private_pytest_temp_root() as root:
        assert root.path is not None
        assert root.path == private_roots_dir() / 'cafe'
        assert list(root.path.iterdir()) == []

    assert [entry.name for entry in taken.iterdir()] == ['file']
    assert (taken / 'file').read_text() == 'x'


async def test_allocation_falls_back_to_pytests_default_when_every_leg_dir_name_is_taken(
    temp_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _leg_dir_names_drawn_from(['beef'], monkeypatch)
    taken = _taken_leg_dir('beef')
    env = {'A': '1'}

    with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
        async with private_pytest_temp_root() as root:
            assert root.path is None
            assert root.export_into(env) == env

    assert any(
        record.name == 'orchestrator.pytest_temp_root' and record.levelno == logging.WARNING
        for record in caplog.records
    )
    assert [entry.name for entry in taken.iterdir()] == ['file']
    assert (taken / 'file').read_text() == 'x'


def _symlinked_to_a_dir_elsewhere(parent: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir(mode=0o700)
    parent.symlink_to(elsewhere)
    return elsewhere


def _open_to_other_users(parent: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    parent.mkdir()
    parent.chmod(0o755)
    return parent


def _owned_by_another_uid(parent: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    real_uid = os.getuid()
    monkeypatch.setattr(os, 'getuid', lambda: real_uid + 1)
    return private_roots_dir()


@pytest.mark.parametrize(
    'arrange', [_symlinked_to_a_dir_elsewhere, _open_to_other_users, _owned_by_another_uid],
)
async def test_a_roots_dir_another_user_could_control_is_refused(
    tmp_path: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, arrange: Any,
) -> None:
    where_roots_would_land = arrange(private_roots_dir(), tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
        async with private_pytest_temp_root() as root:
            assert root.path is None
            assert root.export_into({'A': '1'}) == {'A': '1'}
    assert list(where_roots_would_land.iterdir()) == []
    assert any(
        record.name == 'orchestrator.pytest_temp_root' and str(private_roots_dir()) in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.skipif(os.geteuid() == 0, reason='root removes entries from a read-only directory')
async def test_a_root_that_cannot_be_removed_is_named_in_a_warning(
    temp_dir: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    parent = private_roots_dir()
    try:
        with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
            async with private_pytest_temp_root() as root:
                assert root.path is not None
                build_pytest_shaped_tree(root.path)
                parent.chmod(0o500)
        assert root.path.is_dir()
        assert any(
            record.levelno == logging.WARNING and str(root.path) in record.getMessage()
            for record in caplog.records
        )
    finally:
        parent.chmod(0o700)


async def _yield_to_the_loop(times: int) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


async def test_a_leg_cancelled_while_its_root_is_being_allocated_leaves_no_root(temp_dir: Path) -> None:
    async def leg() -> None:
        async with private_pytest_temp_root():
            pytest.fail('the leg body ran although the leg was cancelled while its root was being allocated')

    with held_under_private_roots(os, 'mkdir') as hold:
        task = asyncio.create_task(leg())
        await hold.entered()
        task.cancel()
        hold.release()
        await wait_responsive(asyncio.wait([task]), timeout=LEG_STEP_TIMEOUT_SECS, label='the cancelled leg to end')
        await hold.finished()

    assert task.cancelled()
    assert list(private_roots_dir().iterdir()) == []


async def test_a_leg_cancelled_again_while_its_root_is_being_removed_ends_only_once_the_root_is_gone(
    temp_dir: Path,
) -> None:
    roots: list[Path] = []
    in_body = asyncio.Event()

    async def leg() -> None:
        async with private_pytest_temp_root() as root:
            assert root.path is not None
            roots.append(root.path)
            in_body.set()
            await asyncio.Event().wait()

    with held_under_private_roots(os, 'rmdir') as hold:
        task = asyncio.create_task(leg())
        await wait_responsive(in_body.wait(), timeout=LEG_STEP_TIMEOUT_SECS, label='the leg to reach its body')
        task.cancel()
        await hold.entered()
        task.cancel()
        await _yield_to_the_loop(5)

        assert not task.done(), 'the leg ended while its root was still being removed'
        hold.release()
        await wait_responsive(asyncio.wait([task]), timeout=LEG_STEP_TIMEOUT_SECS, label='the leg to end once its root is removed')

    assert task.cancelled()
    [root] = roots
    assert not root.exists()


def _age(path: Path, by_secs: float) -> None:
    then = time.time() - by_secs
    os.utime(path, (then, then), follow_symlinks=False)


async def test_a_leg_ending_reaps_roots_older_than_a_day_and_keeps_younger_ones(temp_dir: Path) -> None:
    private_roots_dir().mkdir(mode=0o700)
    stale = private_roots_dir() / 'stale'
    stale.mkdir()
    build_pytest_shaped_tree(stale)
    _age(stale, 2 * STALE_ROOT_AGE_SECS)
    young = private_roots_dir() / 'young'
    young.mkdir()
    _age(young, 0.5 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root():
        pass

    assert [entry.name for entry in private_roots_dir().iterdir()] == ['young']


async def test_reaping_never_follows_a_symlink_in_the_roots_dir(tmp_path: Path, temp_dir: Path) -> None:
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'kept').write_text('x')
    private_roots_dir().mkdir(mode=0o700)
    link = private_roots_dir() / 'link'
    link.symlink_to(outside)
    outside.chmod(0o500)
    try:
        _age(link, 2 * STALE_ROOT_AGE_SECS)
        _age(outside, 2 * STALE_ROOT_AGE_SECS)

        async with private_pytest_temp_root():
            pass

        assert link.is_symlink()
        assert outside.stat().st_mode & 0o777 == 0o500
        assert (outside / 'kept').read_text() == 'x'
    finally:
        outside.chmod(0o700)


async def test_a_refused_roots_dir_is_never_reaped(
    tmp_path: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    elsewhere = _symlinked_to_a_dir_elsewhere(private_roots_dir(), tmp_path, monkeypatch)
    aged = elsewhere / 'aged'
    aged.mkdir()
    _age(aged, 2 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root() as root:
        assert root.path is None

    assert aged.is_dir()


def _stale_empty_root() -> Path:
    private_roots_dir().mkdir(mode=0o700, exist_ok=True)
    stale = private_roots_dir() / 'stale'
    stale.mkdir()
    _age(stale, 2 * STALE_ROOT_AGE_SECS)
    return stale


async def test_a_stale_root_one_leg_is_reaping_is_left_to_that_leg(
    temp_dir: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    _stale_empty_root()
    own_roots: list[Path] = []

    async def leg(in_body: asyncio.Event, leave: asyncio.Event) -> None:
        async with private_pytest_temp_root() as root:
            assert root.path is not None
            own_roots.append(root.path)
            in_body.set()
            await leave.wait()

    first_in_body, first_leaves, second_in_body, second_leaves = (asyncio.Event() for _ in range(4))
    with (
        caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'),
        held_under_private_roots(os, 'rmdir', unless=lambda path: path in own_roots) as hold,
    ):
        first = asyncio.create_task(leg(first_in_body, first_leaves))
        second = asyncio.create_task(leg(second_in_body, second_leaves))
        await wait_responsive(first_in_body.wait(), timeout=LEG_STEP_TIMEOUT_SECS, label='the first leg to reach its body')
        await wait_responsive(second_in_body.wait(), timeout=LEG_STEP_TIMEOUT_SECS, label='the second leg to reach its body')
        first_leaves.set()
        await hold.entered()

        second_leaves.set()
        await wait_responsive(
            asyncio.wait([second]), timeout=LEG_STEP_TIMEOUT_SECS, label='the second leg to end while the first still reaps the stale root',
        )
        second.result()
        hold.release()
        await wait_responsive(asyncio.wait([first]), timeout=LEG_STEP_TIMEOUT_SECS, label='the first leg to end once it has reaped the stale root')
        first.result()

    assert list(private_roots_dir().iterdir()) == []
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []


async def test_a_leg_cancelled_while_it_reaps_a_stale_root_ends_without_waiting_and_the_reap_still_finishes(
    temp_dir: Path,
) -> None:
    _stale_empty_root()
    own_roots: list[Path] = []

    async def leg() -> None:
        async with private_pytest_temp_root() as root:
            assert root.path is not None
            own_roots.append(root.path)

    with held_under_private_roots(os, 'rmdir', unless=lambda path: path in own_roots) as hold:
        task = asyncio.create_task(leg())
        await hold.entered()
        task.cancel()
        await wait_responsive(asyncio.wait([task]), timeout=LEG_STEP_TIMEOUT_SECS, label='the leg cancelled mid-reap to end')
        assert task.cancelled()
        assert list(private_roots_dir().iterdir()), 'the reap finished before it was released'
        hold.release()
        await hold.finished()

    assert list(private_roots_dir().iterdir()) == []


async def test_a_roots_dir_opened_to_other_users_during_a_leg_is_not_reaped_and_is_named_in_a_warning(
    temp_dir: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    private_roots_dir().mkdir(mode=0o700)
    aged = private_roots_dir() / 'aged'
    aged.mkdir()
    _age(aged, 2 * STALE_ROOT_AGE_SECS)

    with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
        async with private_pytest_temp_root() as root:
            assert root.path is not None
            private_roots_dir().chmod(0o755)

    assert [entry.name for entry in private_roots_dir().iterdir()] == ['aged']
    assert any(
        record.levelno == logging.WARNING and str(private_roots_dir()) in record.getMessage()
        for record in caplog.records
    )


async def test_an_unexpected_failure_removing_the_root_reaches_the_leg(
    temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Unexpected(Exception):
        pass

    real_rmdir = os.rmdir

    def rmdir_failing_under_the_roots_dir(target: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(target, (str, os.PathLike)) and Path(target).parent == private_roots_dir():
            raise Unexpected
        real_rmdir(target, *args, **kwargs)

    monkeypatch.setattr(os, 'rmdir', rmdir_failing_under_the_roots_dir)
    with pytest.raises(Unexpected):
        async with private_pytest_temp_root():
            pass


def _legacy_roots_dir(temp_dir: Path) -> Path:
    return temp_dir / f'df-pytest-temproots-{os.getuid()}'


def _aged_root_in(parent: Path, name: str, *, by_secs: float) -> Path:
    root = parent / name
    root.mkdir()
    build_pytest_shaped_tree(root)
    _age(root, by_secs)
    return root


async def test_a_leg_ending_reaps_stale_roots_in_the_legacy_roots_dir_and_keeps_younger_ones(
    temp_dir: Path,
) -> None:
    legacy = _legacy_roots_dir(temp_dir)
    legacy.mkdir(mode=0o700)
    _aged_root_in(legacy, 'stale', by_secs=2 * STALE_ROOT_AGE_SECS)
    _aged_root_in(legacy, 'young', by_secs=0.5 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root():
        pass

    assert [entry.name for entry in legacy.iterdir()] == ['young']


async def test_the_legacy_roots_dir_is_removed_once_its_last_root_is_reaped(temp_dir: Path) -> None:
    legacy = _legacy_roots_dir(temp_dir)
    legacy.mkdir(mode=0o700)
    _aged_root_in(legacy, 'stale', by_secs=2 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root():
        pass

    assert not os.path.lexists(legacy)
    assert private_roots_dir().is_dir()


async def test_a_host_without_a_legacy_roots_dir_reaps_without_a_warning(
    temp_dir: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger='orchestrator.pytest_temp_root'):
        async with private_pytest_temp_root():
            pass

    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert not os.path.lexists(_legacy_roots_dir(temp_dir))


@pytest.mark.parametrize(
    ('arrange', 'is_still_the_same_kind'),
    [(_symlinked_to_a_dir_elsewhere, stat.S_ISLNK), (_open_to_other_users, stat.S_ISDIR)],
)
async def test_a_legacy_roots_dir_another_user_could_control_is_neither_reaped_nor_removed(
    tmp_path: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
    arrange: Any, is_still_the_same_kind: Any,
) -> None:
    legacy = _legacy_roots_dir(temp_dir)
    where_its_roots_are = arrange(legacy, tmp_path, monkeypatch)
    aged = where_its_roots_are / 'aged'
    aged.mkdir()
    _age(aged, 2 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root() as root:
        assert root.path is not None

    assert aged.is_dir()
    assert is_still_the_same_kind(legacy.lstat().st_mode)


async def test_the_legacy_roots_dir_retired_is_the_one_beside_the_legs_own_roots_dir(
    tmp_path: Path, temp_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = _legacy_roots_dir(temp_dir)
    legacy.mkdir(mode=0o700)
    _aged_root_in(legacy, 'stale', by_secs=2 * STALE_ROOT_AGE_SECS)
    another_temp_dir = tmp_path / 'another-tmp'
    another_temp_dir.mkdir()
    another_legacy = _legacy_roots_dir(another_temp_dir)
    another_legacy.mkdir(mode=0o700)
    _aged_root_in(another_legacy, 'stale', by_secs=2 * STALE_ROOT_AGE_SECS)

    async with private_pytest_temp_root() as root:
        assert root.path is not None
        monkeypatch.setattr(tempfile, 'tempdir', str(another_temp_dir))

    assert not os.path.lexists(legacy)
    assert [entry.name for entry in another_legacy.iterdir()] == ['stale']
