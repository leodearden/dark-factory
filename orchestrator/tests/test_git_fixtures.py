"""Contract tests for ``_git_fixtures``: a copied template repo is indistinguishable
from a freshly built one, to porcelain AND plumbing, and costs one git spawn.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from _git_fixtures import (
    README_SEED,
    SEED_REPO_MAX_GIT_SPAWNS,
    RepoSeed,
    RepoTemplates,
    build_repo,
    copy_repo,
    seed_repo,
)
from _orch_helpers import git_env_with_ceiling
from _workflow_helpers import _init_git_repo, _init_repo, _init_transcript_repo

pytestmark = pytest.mark.medium


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['git', *args], cwd=repo, env=git_env_with_ceiling(repo),
        check=False, capture_output=True, text=True,
    )


def _out(repo: Path, *args: str) -> str:
    result = _git(repo, *args)
    assert result.returncode == 0, f'git {args} failed: {result.stderr}'
    return result.stdout.strip()


def _worktree_files(repo: Path) -> dict[str, str]:
    return {
        path.relative_to(repo).as_posix(): path.read_bytes().decode('utf-8')
        for path in repo.rglob('*')
        if path.is_file() and '.git' not in path.relative_to(repo).parts
    }


def _tracked_paths(repo: Path) -> set[str]:
    return set(_out(repo, 'ls-tree', '-r', '--name-only', 'HEAD').splitlines())


def _repo_facts(repo: Path) -> dict[str, object]:
    return {
        'head': _out(repo, 'symbolic-ref', 'HEAD'),
        'local_config': sorted(_out(repo, 'config', '--local', '--list').splitlines()),
        'commit_count': _out(repo, 'rev-list', '--count', 'HEAD'),
        'last_commit': _out(repo, 'log', '-1', '--format=%s%n%an%n%ae%n%cn%n%ce'),
        'tree': _out(repo, 'rev-parse', 'HEAD^{tree}'),
        'remotes': _out(repo, 'remote'),
        'files': _worktree_files(repo),
    }


def _install_git_spawn_counter(monkeypatch: pytest.MonkeyPatch, where: Path) -> Path:
    """Put a counting ``git`` shim first on PATH; return the log it appends to."""
    real_git = shutil.which('git')
    assert real_git is not None
    bin_dir = where / 'bin'
    bin_dir.mkdir(parents=True)
    log = where / 'git-spawns.log'
    log.touch()
    shim = bin_dir / 'git'
    shim.write_text(
        '#!/bin/sh\n'
        f'printf "x\\n" >> {shlex.quote(str(log))}\n'
        f'exec {shlex.quote(real_git)} "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    return log


def _spawns(log: Path) -> int:
    return len(log.read_text().splitlines())


@pytest.fixture
def templates(tmp_path: Path) -> RepoTemplates:
    return RepoTemplates(tmp_path / 'templates')


def test_a_copy_matches_a_fresh_build(templates: RepoTemplates, tmp_path: Path) -> None:
    copied = templates.seed(tmp_path / 'a', README_SEED)
    built = build_repo(tmp_path / 'b', README_SEED)

    assert copied == tmp_path / 'a'
    assert _repo_facts(copied) == _repo_facts(built)
    facts = _repo_facts(copied)
    assert facts['head'] == 'refs/heads/main'
    assert facts['commit_count'] == '1'
    assert facts['last_commit'] == 'Initial commit\nTest\ntest@test.com\nTest\ntest@test.com'
    assert facts['remotes'] == ''
    assert facts['files'] == {'README.md': '# Test\n'}


def test_a_copy_is_stat_clean_to_plumbing(templates: RepoTemplates, tmp_path: Path) -> None:
    repo = templates.seed(tmp_path / 'repo', README_SEED)

    assert _git(repo, 'diff-files', '--quiet').returncode == 0
    assert _git(repo, 'diff-index', '--quiet', 'HEAD').returncode == 0
    assert _out(repo, 'status', '--porcelain') == ''


def test_a_copy_carries_no_template_path(templates: RepoTemplates, tmp_path: Path) -> None:
    repo = templates.seed(tmp_path / 'repo', README_SEED)
    needles = {str(templates.root).encode(), str(templates.root.resolve()).encode()}

    leaks = [
        path.relative_to(repo).as_posix()
        for path in (repo / '.git').rglob('*')
        if path.is_file() and any(needle in path.read_bytes() for needle in needles)
    ]
    assert leaks == []


def test_mutating_a_copy_does_not_leak_into_the_next(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    first = templates.seed(tmp_path / 'first', README_SEED)
    initial_sha = _out(first, 'rev-parse', 'HEAD')
    (first / 'new.txt').write_text('new\n')
    _out(first, 'add', 'new.txt')
    _out(first, 'commit', '-m', 'mutation')
    _out(first, 'branch', 'side')
    _out(first, 'worktree', 'add', '../wt', '-b', 'wtb')
    hook = first / '.git' / 'hooks' / 'pre-commit'
    hook.write_text('#!/bin/sh\nexit 1\n')
    hook.chmod(0o755)
    _out(first, 'config', 'foo.bar', 'x')

    second = templates.seed(tmp_path / 'second', README_SEED)

    assert _out(second, 'rev-parse', 'HEAD') == initial_sha
    assert _out(second, 'branch', '--format=%(refname:short)').splitlines() == ['main']
    worktrees = _out(second, 'worktree', 'list', '--porcelain').splitlines()
    assert len([line for line in worktrees if line.startswith('worktree ')]) == 1
    assert not (second / '.git' / 'hooks' / 'pre-commit').exists()
    assert _git(second, 'config', 'foo.bar').returncode != 0


def test_distinct_seeds_get_distinct_contents(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    other_seed = RepoSeed(files=(('src/a.py', 'A = 1\n'),), message='other')

    other = templates.seed(tmp_path / 'other', other_seed)
    readme = templates.seed(tmp_path / 'readme', README_SEED)

    assert _tracked_paths(other) == {'src/a.py'}
    assert _worktree_files(other) == {'src/a.py': 'A = 1\n'}
    assert _out(other, 'log', '-1', '--format=%s') == 'other'
    assert _tracked_paths(readme) == {'README.md'}
    assert _worktree_files(readme) == {'README.md': '# Test\n'}
    assert _out(readme, 'log', '-1', '--format=%s') == 'Initial commit'


def _write_workspace_tree(src: Path) -> dict[str, str]:
    contents = {
        'Cargo.toml': '[workspace]\nmembers = ["crate_a", "crate_b"]\n',
        'crate_a/src/lib.rs': '// crate a — the first member\npub fn a() {}\n',
        'crate_b/Cargo.toml': '[package]\nname = "crate_b"\n',
    }
    for relpath, text in contents.items():
        target = src / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    return contents


def test_a_tree_seed_commits_every_file_under_the_directory(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    src = tmp_path / 'src'
    contents = {**_write_workspace_tree(src), 'dos.txt': 'one\r\ntwo\r\n'}
    (src / 'dos.txt').write_bytes(b'one\r\ntwo\r\n')
    seed = RepoSeed.from_tree(src, 'initial workspace')

    repo = templates.seed(tmp_path / 'repo', seed)

    assert _worktree_files(repo) == contents
    assert _tracked_paths(repo) == set(contents)
    assert _out(repo, 'log', '-1', '--format=%s') == 'initial workspace'


def test_tree_seeds_of_one_directory_are_equal(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    _write_workspace_tree(src)

    first = RepoSeed.from_tree(src, 'initial workspace')
    second = RepoSeed.from_tree(src, 'initial workspace')

    assert first == second
    assert hash(first) == hash(second)


def test_a_tree_seed_keeps_line_endings(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    _write_workspace_tree(src)
    (src / 'dos.txt').write_bytes(b'one\r\ntwo\r\n')

    assert dict(RepoSeed.from_tree(src, 'm').files)['dos.txt'] == 'one\r\ntwo\r\n'


def test_an_empty_tree_is_rejected(tmp_path: Path) -> None:
    src = tmp_path / 'empty'
    src.mkdir()

    with pytest.raises(ValueError, match='at least one file'):
        RepoSeed.from_tree(src, 'm')


@pytest.mark.parametrize('make_root', [
    pytest.param(lambda root: None, id='missing'),
    pytest.param(lambda root: root.write_text('not a tree\n', encoding='utf-8'), id='a-file'),
])
def test_a_missing_tree_is_rejected_by_path(
    make_root: Callable[[Path], object], tmp_path: Path,
) -> None:
    root = tmp_path / 'atomic_train'
    make_root(root)

    with pytest.raises(ValueError, match=re.escape(str(root))):
        RepoSeed.from_tree(root, 'm')


def test_a_tree_symlink_is_rejected_by_path(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    _write_workspace_tree(src)
    link = src / 'link.toml'
    link.symlink_to(src / 'Cargo.toml')

    with pytest.raises(ValueError, match=re.escape(str(link))):
        RepoSeed.from_tree(src, 'm')


def test_a_tree_executable_is_rejected_by_path(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    _write_workspace_tree(src)
    script = src / 'bin' / 'run.sh'
    script.parent.mkdir()
    script.write_text('#!/bin/sh\n', encoding='utf-8')
    script.chmod(0o755)

    with pytest.raises(ValueError, match=re.escape(str(script))):
        RepoSeed.from_tree(src, 'm')


def test_a_tree_binary_file_is_rejected_by_path(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    _write_workspace_tree(src)
    blob = src / 'blob.bin'
    blob.write_bytes(b'\xff\xfe\x00')

    with pytest.raises(ValueError, match=re.escape(str(blob))):
        RepoSeed.from_tree(src, 'm')


def test_a_non_empty_destination_commits_its_existing_files(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    dest = tmp_path / 'populated'
    dest.mkdir()
    (dest / 'extra.txt').write_text('already here\n')

    repo = templates.seed(dest, README_SEED)

    assert _tracked_paths(repo) == {'README.md', 'extra.txt'}
    assert _out(repo, 'rev-list', '--count', 'HEAD') == '1'
    assert _out(repo, 'log', '-1', '--format=%s') == 'Initial commit'


def test_a_copy_costs_exactly_one_git_spawn(
    templates: RepoTemplates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    templates.seed(tmp_path / 'warm', README_SEED)
    log = _install_git_spawn_counter(monkeypatch, tmp_path / 'shim')

    templates.seed(tmp_path / 'measured', README_SEED)

    assert _spawns(log) == 1


def test_a_non_empty_destination_costs_a_full_build(
    templates: RepoTemplates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated = tmp_path / 'populated'
    populated.mkdir()
    (populated / 'extra.txt').write_text('already here\n')
    log = _install_git_spawn_counter(monkeypatch, tmp_path / 'shim')

    build_repo(tmp_path / 'reference', README_SEED)
    full_build_cost = _spawns(log)
    templates.seed(populated, README_SEED)
    in_place_cost = _spawns(log) - full_build_cost

    assert full_build_cost > 1
    assert in_place_cost == full_build_cost


def test_seed_repo_max_git_spawns_is_the_costliest_seed_path(
    templates: RepoTemplates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated = tmp_path / 'populated'
    populated.mkdir()
    (populated / 'extra.txt').write_text('already here\n')
    log = _install_git_spawn_counter(monkeypatch, tmp_path / 'shim')

    costs: dict[str, int] = {}
    for seed_path, dest in (
        ('cold copy', tmp_path / 'cold'),
        ('warm copy', tmp_path / 'warm'),
        ('in place', populated),
    ):
        before = _spawns(log)
        templates.seed(dest, README_SEED)
        costs[seed_path] = _spawns(log) - before

    assert max(costs.values()) == SEED_REPO_MAX_GIT_SPAWNS, costs
    assert costs['cold copy'] == SEED_REPO_MAX_GIT_SPAWNS, costs


def test_copy_repo_carries_untracked_files_and_is_stat_clean_to_plumbing(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    source = templates.seed(tmp_path / 'source', README_SEED)
    notes = source / 'scratch' / 'notes.txt'
    notes.parent.mkdir()
    notes.write_text('untracked\n')

    copy = copy_repo(source, tmp_path / 'copy')

    assert copy == tmp_path / 'copy'
    assert _out(copy, 'rev-parse', 'HEAD') == _out(source, 'rev-parse', 'HEAD')
    copied_notes = copy / 'scratch' / 'notes.txt'
    assert copied_notes.read_text() == 'untracked\n'
    assert _git(copy, 'diff-files', '--quiet').returncode == 0
    assert _git(copy, 'diff-index', '--quiet', 'HEAD').returncode == 0
    copied_notes.write_text('changed in the copy\n')
    assert notes.read_text() == 'untracked\n'


def test_copy_repo_costs_exactly_one_git_spawn(
    templates: RepoTemplates, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = templates.seed(tmp_path / 'source', README_SEED)
    log = _install_git_spawn_counter(monkeypatch, tmp_path / 'shim')

    copy_repo(source, tmp_path / 'copy')

    assert _spawns(log) == 1


def test_copy_repo_refuses_a_non_empty_destination(
    templates: RepoTemplates, tmp_path: Path,
) -> None:
    source = templates.seed(tmp_path / 'source', README_SEED)
    dest = tmp_path / 'occupied'
    dest.mkdir()
    (dest / 'resident.txt').write_text('already here\n')

    with pytest.raises(ValueError, match=re.escape(str(dest))):
        copy_repo(source, dest)

    assert sorted(path.name for path in dest.iterdir()) == ['resident.txt']


def test_seed_repo_uses_the_session_templates(tmp_path: Path) -> None:
    repo = seed_repo(tmp_path / 'repo')

    assert repo == tmp_path / 'repo'
    assert (repo / 'README.md').read_text() == '# Test\n'
    assert _out(repo, 'symbolic-ref', 'HEAD') == 'refs/heads/main'
    assert _out(repo, 'log', '-1', '--format=%s') == 'Initial commit'
    assert _out(repo, 'config', 'user.email') == 'test@test.com'


def test_session_templates_live_under_this_runs_basetemp(
    pristine_repo_templates: RepoTemplates, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    basetemp = tmp_path_factory.getbasetemp().resolve()
    assert pristine_repo_templates.root.resolve().is_relative_to(basetemp)


Seeder = Callable[[Path], None]


@pytest.mark.parametrize(('seeder', 'files', 'subject'), [
    pytest.param(_init_git_repo, {'README.md': '# Test\n'}, 'init', id='_init_git_repo'),
    pytest.param(
        _init_repo,
        {
            'lib.py': 'def greet(name: str) -> str:\n    return f"Hello, {name}"\n',
            'test_lib.py': (
                'from lib import greet\n\ndef test_greet():\n'
                '    assert greet("world") == "Hello, world"\n'
            ),
        },
        'Initial commit',
        id='_init_repo',
    ),
    pytest.param(
        _init_transcript_repo,
        {'lib.py': 'def greet(name): return name\n'},
        'Initial commit',
        id='_init_transcript_repo',
    ),
])
class TestSharedWorkflowSeeders:
    def test_seeds_the_legacy_contract(
        self, seeder: Seeder, files: dict[str, str], subject: str, tmp_path: Path,
    ) -> None:
        repo = tmp_path / 'repo'
        repo.mkdir()

        seeder(repo)

        assert _tracked_paths(repo) == set(files)
        assert _worktree_files(repo) == files
        assert _out(repo, 'log', '-1', '--format=%s') == subject
        assert _out(repo, 'rev-list', '--count', 'HEAD') == '1'
        assert _out(repo, 'symbolic-ref', 'HEAD') == 'refs/heads/main'
        assert _out(repo, 'config', 'user.email') == 'test@test.com'
        assert _out(repo, 'config', 'user.name') == 'Test'
        assert _git(repo, 'diff-files', '--quiet').returncode == 0

    def test_a_warm_call_costs_exactly_one_git_spawn(
        self, seeder: Seeder, files: dict[str, str], subject: str,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        (tmp_path / 'warm').mkdir()
        seeder(tmp_path / 'warm')
        log = _install_git_spawn_counter(monkeypatch, tmp_path / 'shim')
        (tmp_path / 'measured').mkdir()

        seeder(tmp_path / 'measured')

        assert _spawns(log) == 1
