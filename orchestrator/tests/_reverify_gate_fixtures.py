"""A verified merge rebased onto a main that moved under it: the scene ``gates.py::_reverify_rebased_tree`` decides over.

Imported by bare module name, like ``_merge_lane_fakes``: ``orchestrator/tests/`` has no ``__init__.py``.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import subprocess
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from _orch_helpers import git_env_with_ceiling
from df_pytest_isolation import git_redirect_env

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeRequest, QueuedBranch

GIT_CONFIG = GitConfig(
    main_branch='main', branch_prefix='task/', worktree_dir='.worktrees',
    push_after_advance=False,
)


def git(cwd: Path, *args: str) -> str:
    """Run git in *cwd*, confined to *cwd*'s repo, and return its stripped stdout."""
    env = git_env_with_ceiling(cwd)
    for key in git_redirect_env(env):
        del env[key]
    completed = subprocess.run(
        ['git', *args], cwd=cwd, env=env, check=True, capture_output=True, text=True,
    )
    return completed.stdout.strip()


def merge_request(config: OrchestratorConfig, task_id: str, worktree: Path) -> MergeRequest:
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(task_id, GIT_CONFIG.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
    )


@dataclasses.dataclass(frozen=True)
class RebasedMerge:
    """A verified merge commit, rebased onto a main that moved under its verify."""

    request: MergeRequest
    merge_wt: Path
    verified: str
    rebased_from: str
    rebased_onto: str
    rebased_sha: str


@contextlib.asynccontextmanager
async def rebased_merge(
    git_ops: GitOps, config: OrchestratorConfig, task_id: str, *,
    branch_change: Callable[[Path], object], drift: Callable[[Path], str],
) -> AsyncIterator[RebasedMerge]:
    """*branch_change* committed on *task_id*'s branch and merged; then main moves by *drift* and the merge rebases onto it.

    *drift* commits on the repo's main checkout and returns the new main sha. The merge
    worktree is cleaned up on exit unless the gate already removed it.
    """
    repo = git_ops.project_root
    branch_wt = (await git_ops.create_worktree(task_id)).path
    branch_change(branch_wt)
    merged = await git_ops.merge_to_main(branch_wt, task_id)
    assert merged.success and merged.merge_worktree is not None, merged
    merge_wt = merged.merge_worktree
    try:
        rebased_from = git(repo, 'rev-parse', 'main')
        verified = git(merge_wt, 'rev-parse', 'HEAD')
        rebased_onto = drift(repo)
        git(merge_wt, 'rebase', rebased_onto)
        yield RebasedMerge(
            request=merge_request(config, task_id, branch_wt),
            merge_wt=merge_wt,
            verified=verified,
            rebased_from=rebased_from,
            rebased_onto=rebased_onto,
            rebased_sha=git(merge_wt, 'rev-parse', 'HEAD'),
        )
    finally:
        if merge_wt.exists():
            await git_ops.cleanup_merge_worktree(merge_wt)
