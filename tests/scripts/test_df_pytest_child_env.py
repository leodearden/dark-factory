"""The child-interpreter environment that resolves THIS checkout's workspace packages.

A test that spawns ``sys.executable`` gets a fresh interpreter: none of the
conftest ``sys.path`` inserts reach it. ``df_pytest_child_env`` builds the env
that puts every member's ``src`` dir on the child's PYTHONPATH. The ``-S``
cases below disable site-packages, so an editable install cannot be what makes
them pass.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from df_pytest_child_env import (
    WorkspaceMembersError,
    workspace_child_env,
    workspace_package_names,
    workspace_src_dirs,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_ROOT = Path(__file__).resolve().parents[2]
MEMBERS_KEY = '[tool.uv.workspace].members'
CHILD_TIMEOUT_SECS = 60
_ORIGIN_PROBE = (
    'import importlib.util, sys; print(importlib.util.find_spec(sys.argv[1]).origin)'
)


def _write_pyproject(root: Path, workspace_table: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pyproject = root / 'pyproject.toml'
    pyproject.write_text(f'[tool.uv.workspace]\n{workspace_table}', encoding='utf-8')
    return pyproject


def _workspace(root: Path, members: list[str]) -> Path:
    _write_pyproject(root, f'members = {json.dumps(members)}\n')
    return root


def _package(src: Path, name: str) -> None:
    (src / name).mkdir(parents=True)
    (src / name / '__init__.py').write_text('', encoding='utf-8')


def test_src_dirs_follow_declared_order_and_skip_src_less_members(tmp_path: Path) -> None:
    root = _workspace(tmp_path / 'repo', ['b', 'a', 'nosrc'])
    (root / 'b' / 'src').mkdir(parents=True)
    (root / 'a' / 'src').mkdir(parents=True)
    (root / 'nosrc').mkdir()

    assert workspace_src_dirs(repo_root=root) == (root / 'b' / 'src', root / 'a' / 'src')


@pytest.mark.parametrize(
    ('workspace_table', 'found'),
    [
        ('', None),
        ('members = []\n', []),
        ('members = ["a", 1]\n', ['a', 1]),
        ('members = ["a", ""]\n', ['a', '']),
    ],
    ids=['no-members-key', 'empty-list', 'non-str-entry', 'empty-str-entry'],
)
def test_src_dirs_refuse_a_members_value_that_is_not_a_list_of_names(
    tmp_path: Path, workspace_table: str, found: object,
) -> None:
    pyproject = _write_pyproject(tmp_path / 'repo', workspace_table)

    with pytest.raises(WorkspaceMembersError) as refused:
        workspace_src_dirs(repo_root=pyproject.parent)

    message = str(refused.value)
    assert str(pyproject) in message
    assert MEMBERS_KEY in message
    assert repr(found) in message


def test_package_names_are_the_init_bearing_dirs_under_each_src(tmp_path: Path) -> None:
    root = _workspace(tmp_path / 'repo', ['a', 'b'])
    _package(root / 'a' / 'src', 'pkg_a')
    _package(root / 'b' / 'src', 'pkg_b')
    (root / 'a' / 'src' / 'notapkg').mkdir()

    assert workspace_package_names(repo_root=root) == frozenset({'pkg_a', 'pkg_b'})


def _fixture_with_two_srcs(tmp_path: Path) -> tuple[Path, str]:
    root = _workspace(tmp_path / 'repo', ['b', 'a'])
    (root / 'b' / 'src').mkdir(parents=True)
    (root / 'a' / 'src').mkdir(parents=True)
    return root, os.pathsep.join([str(root / 'b' / 'src'), str(root / 'a' / 'src')])


def test_child_env_prepends_src_dirs_to_an_inherited_pythonpath(tmp_path: Path) -> None:
    root, src_path = _fixture_with_two_srcs(tmp_path)
    environ = {'PYTHONPATH': '/inherited', 'KEEP': '1'}

    env = workspace_child_env(environ, repo_root=root)

    assert env == {'PYTHONPATH': f'{src_path}{os.pathsep}/inherited', 'KEEP': '1'}
    assert environ == {'PYTHONPATH': '/inherited', 'KEEP': '1'}
    assert env is not environ


def test_child_env_without_inherited_pythonpath_has_no_trailing_separator(
    tmp_path: Path,
) -> None:
    root, src_path = _fixture_with_two_srcs(tmp_path)

    assert workspace_child_env({'KEEP': '1'}, repo_root=root)['PYTHONPATH'] == src_path


def test_child_env_reads_os_environ_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, src_path = _fixture_with_two_srcs(tmp_path)
    monkeypatch.setenv('DF_CHILD_ENV_MARKER', 'seen')
    monkeypatch.delenv('PYTHONPATH', raising=False)

    unset = workspace_child_env(repo_root=root)
    monkeypatch.setenv('PYTHONPATH', '/ambient')
    inherited = workspace_child_env(repo_root=root)

    assert unset['DF_CHILD_ENV_MARKER'] == 'seen'
    assert unset['PYTHONPATH'] == src_path
    assert inherited['PYTHONPATH'] == f'{src_path}{os.pathsep}/ambient'


def _bare_environ() -> dict[str, str]:
    return {
        key: value for key, value in os.environ.items()
        if key not in {'PYTHONPATH', 'PYTHONSAFEPATH'}
    }


def _child_origin(name: str, env: Mapping[str, str]) -> str:
    probe = subprocess.run(
        [sys.executable, '-S', '-c', _ORIGIN_PROBE, name],
        cwd=REPO_ROOT, env=dict(env), capture_output=True, text=True,
        timeout=CHILD_TIMEOUT_SECS,
    )
    assert probe.returncode == 0, f'origin probe for {name!r} failed:\n{probe.stderr}'
    return probe.stdout.strip()


def _this_checkouts_init(name: str) -> Path:
    candidates = sorted(REPO_ROOT.glob(f'*/src/{name}/__init__.py'))
    assert len(candidates) == 1, f'{name!r} should live in exactly one member: {candidates}'
    return candidates[0]


def test_a_site_less_child_resolves_every_workspace_package_to_this_checkout() -> None:
    names = sorted(workspace_package_names())
    assert names, 'workspace_package_names() found no package in this checkout'

    env = workspace_child_env(_bare_environ())

    resolved = {name: _child_origin(name, env) for name in names}
    expected = {name: str(_this_checkouts_init(name)) for name in names}
    assert resolved == expected


def test_without_the_helper_a_repo_root_child_binds_a_namespace_package() -> None:
    same_named = sorted(
        name for name in workspace_package_names()
        if (REPO_ROOT / name / 'src' / name / '__init__.py').is_file()
    )
    assert same_named, 'no member directory shares its package name; the control is vacuous'

    resolved = {name: _child_origin(name, _bare_environ()) for name in same_named}

    assert resolved == dict.fromkeys(same_named, 'None')
