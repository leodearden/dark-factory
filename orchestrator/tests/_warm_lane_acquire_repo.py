"""A real git repo for driving ``GitOps.acquire_warm_lane`` down its routes.

The repo's seed script is ``CURRENT_LOCKING_SEED_SCRIPT``, which exits 3 when
an asserted lane lock is not actually held, so a seeding acquire that succeeds
against it also proves its seed ran under a genuinely held ``<lane_dir>.lock``.
Its ignore list is the caller's: reify ignores ``.task/`` and the seeded
``target/``, and a route that commits WIP on a lane commits whatever is not
ignored.
"""

from __future__ import annotations

from pathlib import Path

from _seed_script_stubs import (
    CURRENT_LOCKING_SEED_SCRIPT,
    commit_seed_script,
    make_seed_test_repo,
)

from orchestrator.git_ops import _run


async def git(args: list[str], cwd: Path) -> str:
    """Run ``git *args`` in *cwd*, failing the test on a non-zero exit."""
    rc, out, err = await _run(['git', *args], cwd=cwd)
    assert rc == 0, f'git {args} failed (rc={rc}): {err}'
    return out.strip()


async def build_locking_seed_repo(tmp_path: Path, *, ignored: tuple[str, ...]) -> Path:
    """A seeded warm-lane repo that ignores *ignored* and asserts its lane lock."""
    repo = make_seed_test_repo(tmp_path)
    (repo / '.gitignore').write_text(''.join(f'{pattern}\n' for pattern in ignored))
    await git(['add', '.gitignore'], repo)
    await git(['commit', '-m', 'ignore agent and build state'], repo)
    await commit_seed_script(repo, CURRENT_LOCKING_SEED_SCRIPT)
    return repo


async def commit_file(worktree: Path, name: str, text: str) -> None:
    """Write *name* in *worktree* and commit it there."""
    (worktree / name).write_text(text)
    await git(['add', name], worktree)
    await git(['commit', '-m', f'{name} work'], worktree)


async def orphan_branch_with_a_commit(
    repo: Path, scratch_root: Path, start_ref: str, branch: str,
) -> None:
    """Create *branch* one commit past *start_ref*, checked out in no worktree.

    That is what a released task leaves behind, and what makes an acquire of
    the same task take the reattach route.
    """
    scratch_worktree = scratch_root / f'scratch-{branch.replace("/", "-")}'
    await git(['worktree', 'add', '-b', branch, str(scratch_worktree), start_ref], repo)
    await commit_file(scratch_worktree, 'wip.txt', f'{branch} work\n')
    await git(['worktree', 'remove', '--force', str(scratch_worktree)], repo)
