"""The per-leg private pytest temp root: allocation, export and removal (task 10939)."""

from __future__ import annotations

import getpass
import logging
import os
import tempfile
from pathlib import Path

import pytest

from orchestrator.pytest_temp_root import (
    PYTEST_TEMP_ROOT_ENV,
    PytestTempRoot,
    private_pytest_temp_root,
    private_roots_dir,
)

pytestmark = pytest.mark.asyncio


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
    assert private_roots_dir() == temp_dir / f'df-pytest-temproots-{os.getuid()}'
    async with private_pytest_temp_root() as outer, private_pytest_temp_root() as inner:
        for root in (outer, inner):
            assert root.path is not None
            assert root.path.is_dir()
            assert list(root.path.iterdir()) == []
            assert root.path.parent == private_roots_dir()
        assert outer.path != inner.path


async def test_export_names_the_root_over_any_ambient_one(temp_dir: Path) -> None:
    env = {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    async with private_pytest_temp_root() as root:
        exported = root.export_into(env)
    assert exported == {'A': '1', PYTEST_TEMP_ROOT_ENV: str(root.path)}
    assert env == {'A': '1', PYTEST_TEMP_ROOT_ENV: '/ambient'}
    assert PYTEST_TEMP_ROOT_ENV == 'PYTEST_DEBUG_TEMPROOT'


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
