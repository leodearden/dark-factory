"""Tests for git operations — worktree lifecycle."""

import ast
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from _backdated_index_lock import REIFY_LOCK_AGE_S, index_lock_written_ago
from _blocked_commit_fixture import commit_blocked_in_pre_commit_hook
from _constructed_proc_table import add_git_process, empty_proc_table
from _git_fixtures import _git, seed_repo
from _orch_helpers import (
    NonIsolatedGitRepoError,
    assert_isolated_git_repo,
    git_env_with_ceiling,
)
from _seed_script_stubs import seed_default_warm_base
from _worktree_registrations import lane_admin_dir, registered_worktree_paths
from shared.git_async import MAX_CONCURRENT_SPAWNS, GitResult
from shared.merge_subject import format_merge_subject

from orchestrator import git_ops as git_ops_module
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import GitConfig
from orchestrator.git_ops import (
    _EFFECT_SURVIVAL_AGGREGATE_THRESHOLD,
    _EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES,
    _EFFECT_SURVIVAL_PER_FILE_THRESHOLD,
    MERGE_PARK_REF,
    PERSISTENT_OFFLINE_DEEP_WORKTREE_NAME,
    CommitEffectProbe,
    GitOps,
    GitQueryFailed,
    IndexLockStandOff,
    MergeParkContentionError,
    MergeParkError,
    MergeParkLockContentionError,
    MergeResult,
    TrainStackResult,
    WorktreeConflictError,
    WorktreeInfo,
    WorktreeMissing,
    _assert_no_conflict_markers,
    _git_stderr_is_unresolved_ref,
    _run,
)
from orchestrator.index_lock_liveness import GitProcess, GitProcessScan, scan_index_lock_holders
from orchestrator.lane_branch_holder import BranchCheckedOutElsewhere, BranchHolderAction
from orchestrator.merge_lane.gates import _map_advance_failure
from orchestrator.quarantine_provenance import NOT_RELOCATED

pytestmark = pytest.mark.medium


# No warm base here: persistent-merge-worktree tests assert ``_merge-verify``
# is absent until lazily created, so warm-lane tests seed it themselves.
@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Create a temporary git repository with an initial commit."""
    return seed_repo(tmp_path / 'repo')


async def _inject_uu_state(cwd: Path, path: str, tag: str = '') -> None:
    """Inject unmerged (stage 1/2/3) index entries for *path* via index surgery.

    Uses ``git hash-object -w --stdin`` to write three blob objects and
    ``git update-index --index-info`` to register them at stages 1, 2, 3.
    The resulting UU entry is detectable by ``_detect_unmerged_paths`` without
    creating an actual conflicting merge commit or setting MERGE_HEAD.

    *tag* is interpolated into the blob content so that multiple calls in the
    same repository produce distinct shas even for different paths.

    ISOLATION INVARIANT (esc-3072-3): *cwd* must BE a git repository root, so
    this helper can only ever mutate the repo rooted exactly there.  Git's
    repository discovery walks UP the directory tree, so a *cwd* that is merely
    *inside* some repo silently retargets whatever encloses it — and when
    pytest's basetemp lives inside a live task worktree
    (``.worktrees/<task>/.pytest-tmp/``) that is production state.  This helper
    once wrote three blobs into a live worktree's object store and staged
    ``foo.py`` at stages 1/2/3, leaving a real task's index unmerged.

    Two layers enforce that invariant, and neither is redundant:

    * :func:`assert_isolated_git_repo` runs FIRST, before any subprocess, so a
      rejected call writes nothing anywhere.  Nothing weaker suffices —
      ``git hash-object -w`` below writes its blobs before ``git update-index``
      can fail, so a guard that only makes git error out mid-sequence still
      leaves objects behind in the victim.
    * :func:`git_env_with_ceiling` caps git's upward walk at *cwd*, so escape is
      impossible at the git level even if the pre-flight is ever refactored away.
    """
    assert_isolated_git_repo(cwd)
    env = git_env_with_ceiling(cwd)

    def _run_sync(cmd, **kwargs):
        return subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, check=True, env=env, **kwargs,
        )

    h1 = _run_sync(
        ['git', 'hash-object', '-w', '--stdin'],
        input=f'version base{tag}\n'.encode(),
    ).stdout.decode().strip()
    h2 = _run_sync(
        ['git', 'hash-object', '-w', '--stdin'],
        input=f'version ours{tag}\n'.encode(),
    ).stdout.decode().strip()
    h3 = _run_sync(
        ['git', 'hash-object', '-w', '--stdin'],
        input=f'version theirs{tag}\n'.encode(),
    ).stdout.decode().strip()

    index_info = (
        f'100644 {h1} 1\t{path}\n'
        f'100644 {h2} 2\t{path}\n'
        f'100644 {h3} 3\t{path}\n'
    )
    _run_sync(['git', 'update-index', '--index-info'], input=index_info.encode())


@pytest.fixture
def git_config() -> GitConfig:
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        # Default push off in tests; TestPushMain enables it explicitly per-case.
        push_after_advance=False,
    )


@pytest.fixture
def git_ops(git_config: GitConfig, git_repo: Path) -> GitOps:
    return GitOps(git_config, git_repo)


async def _setup_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    """Create a bare origin repo and a local clone for remote-fetch tests."""
    origin = tmp_path / 'origin.git'
    origin.mkdir()
    await _run(['git', 'init', '--bare', '-b', 'main'], cwd=origin)

    # Seed origin via a temp non-bare repo
    seed = seed_repo(tmp_path / 'seed')
    await _run(['git', 'remote', 'add', 'origin', str(origin)], cwd=seed)
    await _run(['git', 'push', 'origin', 'main'], cwd=seed)

    # Clone origin to local
    local = tmp_path / 'local'
    await _run(['git', 'clone', str(origin), str(local)])
    await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=local)
    await _run(['git', 'config', 'user.name', 'Test'], cwd=local)

    return origin, local


@pytest.fixture
def git_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    """Bare origin repo and a local clone with configured user (origin_path, local_path)."""
    return asyncio.run(_setup_repo_with_remote(tmp_path))


@pytest.fixture
def git_ops_with_remote(
    git_config: GitConfig,
    git_repo_with_remote: tuple[Path, Path],
) -> tuple[GitOps, Path]:
    """GitOps against a local clone that has a configured remote (origin)."""
    origin, local = git_repo_with_remote
    return GitOps(git_config, local), origin


async def _push_n_commits_to_origin(
    origin: Path,
    n: int,
    prefix: str = 'remote',
) -> None:
    """Push n new commits to the bare origin repo via a temporary clone."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td) / 'temp_push'
        await _run(['git', 'clone', str(origin), str(temp)])
        await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=temp)
        await _run(['git', 'config', 'user.name', 'Test'], cwd=temp)
        for i in range(n):
            (temp / f'{prefix}_{i}.txt').write_text(f'{prefix} content {i}\n')
            await _run(['git', 'add', '-A'], cwd=temp)
            await _run(['git', 'commit', '-m', f'{prefix} commit {i}'], cwd=temp)
        rc, _, err = await _run(['git', 'push', 'origin', 'main'], cwd=temp)
        assert rc == 0, f'push to bare origin failed: {err}'


def test_git_config_accepts_main_gate_commands():
    """GitConfig.main_gate_mark_command and main_gate_unmark_command default to None and round-trip."""
    # Defaults — feature off (unset => no-op, other projects unaffected)
    cfg_default = GitConfig()
    assert cfg_default.main_gate_mark_command is None
    assert cfg_default.main_gate_unmark_command is None

    # Both set — values round-trip correctly
    cfg = GitConfig(
        main_gate_mark_command='touch /tmp/sentinel',
        main_gate_unmark_command='rm -f /tmp/sentinel',
    )
    assert cfg.main_gate_mark_command == 'touch /tmp/sentinel'
    assert cfg.main_gate_unmark_command == 'rm -f /tmp/sentinel'

    # Only mark set — unmark stays None
    cfg_mark_only = GitConfig(main_gate_mark_command='echo mark')
    assert cfg_mark_only.main_gate_mark_command == 'echo mark'
    assert cfg_mark_only.main_gate_unmark_command is None


def test_git_config_accepts_main_gate_bypass_commands():
    """GitConfig.main_gate_bypass_command / _clear_command default to None and round-trip.

    These are the recover_red_main break-glass knobs (task 2877): a durable
    bypass of a project's always-on non-fast-forward main-gate guard, engaged
    immediately before recover_red_main's backward CAS update-ref and cleared
    immediately after.  Mirrors test_git_config_accepts_main_gate_commands for
    the mark/unmark pair.
    """
    # Defaults — feature off (unset => no-op, other projects unaffected)
    cfg_default = GitConfig()
    assert cfg_default.main_gate_bypass_command is None
    assert cfg_default.main_gate_bypass_clear_command is None

    # Both set — values round-trip correctly
    cfg = GitConfig(
        main_gate_bypass_command='git config reify.mainGate.bypass true',
        main_gate_bypass_clear_command='git config --unset reify.mainGate.bypass',
    )
    assert cfg.main_gate_bypass_command == 'git config reify.mainGate.bypass true'
    assert cfg.main_gate_bypass_clear_command == 'git config --unset reify.mainGate.bypass'

    # Only clear set (bypass unset) — harmless: the clear only ever runs when
    # the bypass was engaged, so clear-without-bypass is a permissive no-op.
    # (The reverse — bypass without clear — is REJECTED; see
    # test_git_config_rejects_bypass_command_without_clear.)
    cfg_clear_only = GitConfig(main_gate_bypass_clear_command='rm -f /tmp/flag')
    assert cfg_clear_only.main_gate_bypass_command is None
    assert cfg_clear_only.main_gate_bypass_clear_command == 'rm -f /tmp/flag'


def test_git_config_rejects_bypass_command_without_clear():
    """main_gate_bypass_command without main_gate_bypass_clear_command is REJECTED.

    A durable bypass with no clear command would leave the project's always-on
    non-fast-forward main-gate guard DISABLED for every later ref move — a
    silent safety-guard leak.  GitConfig._reject_bypass_command_without_clear
    fails fast at load time (loud-over-silent) rather than degrading at recovery
    time.  (The reverse — clear set, bypass unset — is a harmless no-op and
    stays permissive, asserted in test_git_config_accepts_main_gate_bypass_commands.)
    """
    import pydantic

    with pytest.raises((pydantic.ValidationError, ValueError)) as excinfo:
        GitConfig(main_gate_bypass_command='git config reify.mainGate.bypass true')
    assert 'main_gate_bypass_clear_command' in str(excinfo.value)


async def _build_cold_orphan_branch(
    git_ops: GitOps,
    task_id: str,
    *,
    wip_name: str = 'orphan_work.py',
    wip_content: str = 'value = 42\n',
) -> str:
    """Build the reaped-but-retained cold shape for *task_id*.

    Build ``task/<task_id>`` in a throwaway worktree OUTSIDE
    ``worktree_base``, commit a foreign WIP file onto it, then force-remove
    the worktree — leaving the branch as a dangling ref carrying a real
    commit beyond main, with ``worktree_base/<task_id>`` never having
    existed. Returns the full branch name (``task/<task_id>``).
    """
    full_branch = f'task/{task_id}'
    tmp_wt = git_ops.project_root.parent / f'tmp-{task_id}'
    rc, _, err = await _run(
        ['git', 'worktree', 'add', '-b', full_branch, str(tmp_wt), 'main'],
        cwd=git_ops.project_root,
    )
    assert rc == 0, err
    (tmp_wt / wip_name).write_text(wip_content)
    await _run(['git', 'add', '-A'], cwd=tmp_wt)
    await _run(['git', 'commit', '-m', 'orphan WIP commit'], cwd=tmp_wt)
    await _run(
        ['git', 'worktree', 'remove', '--force', str(tmp_wt)], cwd=git_ops.project_root,
    )
    return full_branch


@pytest.mark.asyncio
class TestWorktreeLifecycle:
    async def test_worktree_info_reify_debug_port_field(self, git_ops: GitOps):
        """WorktreeInfo.reify_debug_port defaults to None and can be set explicitly."""
        info_default = WorktreeInfo(path=git_ops.project_root, base_commit='a' * 40)
        assert info_default.reify_debug_port is None

        info_explicit = WorktreeInfo(
            path=git_ops.project_root, base_commit='a' * 40, reify_debug_port=39411,
        )
        assert info_explicit.reify_debug_port == 39411

    async def test_create_worktree_provisions_reify_debug_port(self, git_ops: GitOps):
        """create_worktree runs setup-worktree-debug-port.sh and stamps the port."""
        # Commit a fake script into the repo main that just prints the port
        scripts_dir = git_ops.project_root / 'scripts'
        scripts_dir.mkdir(exist_ok=True)
        script = scripts_dir / 'setup-worktree-debug-port.sh'
        script.write_text('#!/usr/bin/env bash\necho 39411\n')
        script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'add fake debug-port script'], cwd=git_ops.project_root)

        worktree_info = await git_ops.create_worktree('rdp-1')
        assert worktree_info.reify_debug_port == 39411

    async def test_create_worktree_reify_debug_port_best_effort(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """_provision_reify_debug_port is fail-open: None for missing/failing/bad-output scripts."""
        scripts_dir = git_ops.project_root / 'scripts'
        scripts_dir.mkdir(exist_ok=True)
        script = scripts_dir / 'setup-worktree-debug-port.sh'

        # (a) no script present: default repo — reify_debug_port stays None
        info_no_script = await git_ops.create_worktree('rdp-err-a')
        assert info_no_script.reify_debug_port is None
        assert info_no_script.path.exists()

        # (b) script exits non-zero
        script.write_text('#!/usr/bin/env bash\necho boom >&2\nexit 1\n')
        script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'add failing script'], cwd=git_ops.project_root)
        info_fail = await git_ops.create_worktree('rdp-err-b')
        assert info_fail.reify_debug_port is None
        assert info_fail.path.exists()

        # (c) script prints a non-integer
        script.write_text('#!/usr/bin/env bash\necho not-a-port\n')
        script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'add non-int script'], cwd=git_ops.project_root)
        info_bad = await git_ops.create_worktree('rdp-err-c')
        assert info_bad.reify_debug_port is None
        assert info_bad.path.exists()

    async def test_create_worktree_reuse_provisions_reify_debug_port(
        self, git_ops: GitOps,
    ):
        """Reuse/requeue path also runs the script and stamps the port."""
        scripts_dir = git_ops.project_root / 'scripts'
        scripts_dir.mkdir(exist_ok=True)
        script = scripts_dir / 'setup-worktree-debug-port.sh'
        script.write_text('#!/usr/bin/env bash\necho 39411\n')
        script.chmod(0o755)
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'add fake debug-port script'], cwd=git_ops.project_root)

        # First call: fresh-create path
        info1 = await git_ops.create_worktree('rdp-reuse')
        assert info1.reify_debug_port == 39411

        # Second call: reuse path
        info2 = await git_ops.create_worktree('rdp-reuse')
        assert info2.reify_debug_port == 39411

    async def test_create_worktree(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-1')
        assert worktree_info.path.exists()
        assert (worktree_info.path / 'README.md').exists()
        assert len(worktree_info.base_commit) == 40

    async def test_create_worktree_self_heals_duplicate_hooks_path(
        self, git_ops: GitOps,
    ):
        """create_worktree must converge core.hooksPath even when it is already
        duplicated in the shared config (task 4570).

        A plain single-value `git config core.hooksPath hooks` is REFUSED by
        git (exit 5, "cannot overwrite multiple values with a single value")
        once the key already holds two values — which is exactly the jammed
        state this self-heal exists to repair. Seed that jam directly (as an
        external/manual mutation would) and confirm create_worktree both
        succeeds and collapses the key back to a single "hooks" value.
        """
        await _run(['git', 'config', 'core.hooksPath', 'hooks'], cwd=git_ops.project_root)
        await _run(['git', 'config', '--add', 'core.hooksPath', 'echo'], cwd=git_ops.project_root)
        rc, dup_values, _ = await _run(
            ['git', 'config', '--get-all', 'core.hooksPath'], cwd=git_ops.project_root,
        )
        assert rc == 0
        assert dup_values.strip().splitlines() == ['hooks', 'echo']

        worktree_info = await git_ops.create_worktree('hooks-path-jam')
        assert worktree_info.path.exists()

        rc, resolved, _ = await _run(
            ['git', 'config', '--get-all', 'core.hooksPath'], cwd=git_ops.project_root,
        )
        assert rc == 0
        assert resolved.strip().splitlines() == ['hooks']

    async def test_create_worktree_logs_hooks_path_set_failure(
        self, git_ops: GitOps, caplog,
    ):
        """A failed core.hooksPath write is logged, not silently discarded (4570).

        --replace-all converges from the duplicated-key jam covered above, but
        not from every failure mode — e.g. `.git/config.lock` contention with a
        concurrent orchestrator/merge worker, or a read-only shared .git under
        the OS-sandbox write-set. Silently discarding that rc is precisely what
        let the exit-5 duplicate-value jam run unnoticed on every
        worktree-create, so the write must stay best-effort (never raises) while
        no longer being silent.
        """
        async def fake_run(cmd, cwd=None, **kwargs):
            if cmd[:2] == ['git', 'config'] and 'core.hooksPath' in cmd:
                return (
                    255, '',
                    "error: could not lock config file .git/config: File exists\n",
                )
            return await _run(cmd, cwd=cwd, **kwargs)

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
                patch('orchestrator.git_ops._run', side_effect=fake_run):
            worktree_info = await git_ops.create_worktree('hooks-path-set-failed')

        # Best-effort: a wrong hooksPath must not block worktree create/dispatch.
        assert worktree_info.path.exists()
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('failed to set core.hooksPath' in r.getMessage() for r in warnings), (
            f'All warnings: {[r.getMessage() for r in warnings]}'
        )

    async def test_create_worktree_returns_worktree_info(self, git_ops: GitOps):
        """create_worktree returns WorktreeInfo with path and base_commit."""
        result = await git_ops.create_worktree('feature-wi')
        assert isinstance(result, WorktreeInfo)
        assert isinstance(result.path, Path)
        assert result.path.exists()
        assert (result.path / 'README.md').exists()
        assert len(result.base_commit) == 40
        # Assert base_commit matches main's HEAD at creation time
        _, main_sha, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root
        )
        assert result.base_commit == main_sha.strip()

    async def test_create_worktree_replaces_stale_directory(self, git_ops: GitOps):
        """A directory that exists but is NOT a registered git worktree must be
        replaced with a real worktree — not silently reused (regression test for
        esc-158-11: stale .task/ dirs mistaken for valid worktrees)."""
        worktree_path = git_ops.worktree_base / 'stale-1'
        worktree_path.mkdir(parents=True, exist_ok=True)
        # Simulate a stale .task/ directory left from a previous run
        task_dir = worktree_path / '.task'
        task_dir.mkdir()
        (task_dir / 'state.json').write_text('{}')

        # The directory exists but is NOT a registered git worktree
        assert worktree_path.exists()

        worktree_info = await git_ops.create_worktree('stale-1')
        # Should have created a real worktree with repo content
        assert worktree_info.path.exists()
        assert (worktree_info.path / 'README.md').exists()
        assert len(worktree_info.base_commit) == 40

    async def test_create_worktree_reuses_registered_worktree(self, git_ops: GitOps):
        """A directory that IS a registered git worktree should be reused."""
        worktree_info = await git_ops.create_worktree('reuse-1')
        assert worktree_info.path.exists()
        assert (worktree_info.path / 'README.md').exists()

        # Call again — should reuse (not fail or recreate)
        worktree_info2 = await git_ops.create_worktree('reuse-1')
        assert worktree_info2.path == worktree_info.path
        assert (worktree_info2.path / 'README.md').exists()

    # ── Fix #3: conservative leftover-branch cleanup ──────────────────────
    # The blind `git branch -D` at create_worktree could destroy a leftover
    # branch carrying commits beyond main, or silently fail when the branch is
    # checked out in a worktree (the 3576 trigger).  The cleanup must prove the
    # leftover is non-destructive to remove before deleting, and escalate (raise)
    # otherwise — never destroying WIP or orphan commits.

    async def test_create_worktree_removes_clean_leftover_branch(
        self, git_ops: GitOps,
    ):
        """A leftover 0-commit branch with no holding worktree (the 3576 shape,
        minus the WIP) is provably non-destructive → removed, worktree created."""
        full_branch = 'task/lo-clean'
        # Dangling ref at main HEAD: no commits beyond main, no worktree.
        rc, _, err = await _run(
            ['git', 'branch', full_branch, 'main'], cwd=git_ops.project_root,
        )
        assert rc == 0, err

        info = await git_ops.create_worktree('lo-clean')

        assert info.path.exists()
        assert (info.path / 'README.md').exists()

    async def test_create_worktree_refuses_leftover_branch_in_dirty_worktree(
        self, git_ops: GitOps,
    ):
        """A leftover branch checked out in a DIRTY worktree must NOT be touched
        — raise with an actionable message; the worktree and its uncommitted
        edits survive intact (the precise 3576 trigger)."""
        full_branch = 'task/lo-dirty'
        holding = git_ops.project_root.parent / 'holding-lo-dirty'
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', full_branch, str(holding), 'main'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, err
        # Uncommitted WIP in the holding worktree.
        dirty_file = holding / 'uncommitted.py'
        dirty_file.write_text('work_in_progress = True\n')

        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree('lo-dirty')

        # Actionable error (distinct from the old opaque 'Failed to create
        # worktree: ... already exists') and nothing destroyed.
        assert 'refus' in str(excinfo.value).lower()
        assert dirty_file.exists(), 'uncommitted WIP must survive'
        assert dirty_file.read_text() == 'work_in_progress = True\n'
        rc, _, _ = await _run(['git', 'rev-parse', full_branch], cwd=git_ops.project_root)
        assert rc == 0, 'leftover branch must still exist'

    # ── Fix: cold-path γ reattach — resume a reaped-but-retained WIP branch ──
    # The stranded-in-progress reconciler's stale-lock path removes a
    # worktree's directory via cleanup_worktree but RETAINS the task branch
    # when it carries commits beyond main.  On re-dispatch, the cold path
    # used to treat that leftover branch identically to any other leftover
    # and raise via _cleanup_leftover_branch — wedging the task BLOCKED
    # forever.  The γ reattach guard re-attaches the worktree to the
    # surviving branch (no -b) and resumes, mirroring acquire_warm_lane's
    # create-once γ reattach site.

    async def test_create_worktree_reattaches_reaped_but_retained_wip_branch(
        self, git_ops: GitOps,
    ):
        """A leftover branch carrying a commit beyond main, whose worktree dir
        is gone (the reaped-but-retained shape), must be RE-ATTACHED and
        RESUMED — not destroyed via the old raise-on-leftover-branch path."""
        full_branch = await _build_cold_orphan_branch(git_ops, 'lo-commit')

        info = await git_ops.create_worktree('lo-commit')

        # Re-attached and resumed — no raise, and the WIP is intact.
        assert info.path.exists()
        assert (info.path / 'README.md').exists(), 'must carry main content'
        assert (info.path / 'orphan_work.py').exists(), 'WIP must be resumed, not destroyed'
        assert (info.path / 'orphan_work.py').read_text() == 'value = 42\n'

        # The branch must still carry commits beyond main — resumed, not
        # reset (exact SHA is not asserted: rebase_onto_main +
        # rebind_branch_to_head may re-parent the commit).
        rc, count_out, _ = await _run(
            ['git', 'rev-list', '--count', f'main..{full_branch}'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert int(count_out.strip()) > 0, 'branch must still carry commits beyond main'

    async def test_create_worktree_reattach_refuses_when_branch_checked_out_elsewhere(
        self, git_ops: GitOps,
    ):
        """When the γ reattach guard fires but the branch is still checked out
        in another LIVE worktree, `git worktree add` (no -b) fails — the
        helper must raise rather than fall through to any destructive
        cleanup.  The branch, its commit, and the holding worktree's content
        all survive intact."""
        # Deliberately does not use _build_cold_orphan_branch: that helper
        # force-removes its throwaway worktree at the end (producing the
        # dir-gone cold shape), but this test needs the OPPOSITE — the
        # worktree left checked out and live — so it keeps its own setup.
        full_branch = 'task/lo-live'
        holding = git_ops.project_root.parent / 'holding-lo-live'
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', full_branch, str(holding), 'main'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, err
        (holding / 'live_work.py').write_text('value = 7\n')
        await _run(['git', 'add', '-A'], cwd=holding)
        await _run(['git', 'commit', '-m', 'live WIP commit'], cwd=holding)
        _, commit_sha, _ = await _run(['git', 'rev-parse', full_branch], cwd=git_ops.project_root)
        commit_sha = commit_sha.strip()
        # `holding` is left checked out — worktree_base/'lo-live' (create_worktree's
        # target) is a distinct, nonexistent path.

        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree('lo-live')

        assert 'refus' in str(excinfo.value).lower()

        # The branch and its commit must be preserved (NOT deleted).
        rc, sha_after, _ = await _run(['git', 'rev-parse', full_branch], cwd=git_ops.project_root)
        assert rc == 0, 'leftover branch must still exist'
        assert sha_after.strip() == commit_sha, 'commit must be preserved'

        # The holding worktree's committed file must survive.
        assert (holding / 'live_work.py').exists()
        assert (holding / 'live_work.py').read_text() == 'value = 7\n'

    # ── Companion: retain-dir reuse preserves WIP + .task/ state ───────────
    # The harness-side no-lock reconcile guard
    # (harness._revert_in_progress_if_no_live_claimant) takes a DIFFERENT
    # defense than the γ reattach tests above: instead of letting the dir
    # get reaped and re-attaching a bare branch, it RETAINS the
    # still-registered worktree directory when the branch carries WIP
    # commits.  The next dispatch's create_worktree call then resumes it via
    # the ordinary registered-worktree REUSE path (`if worktree_path.
    # exists()`), NOT the γ reattach guard (which only fires once the dir is
    # already gone).  This test covers that handoff: a registered worktree
    # carrying both a WIP commit and a gitignored .task/plan.json survives a
    # second create_worktree call intact — proving the two-defense design
    # (retain-dir vs reaped-dir cold reattach) both resume correctly. A cold
    # γ reattach could NOT have restored the .task/plan.json (a fresh `git
    # worktree add` only restores the git tree; .task/ is gitignored and
    # never part of it), so retain-and-reuse is a strict improvement where
    # it applies.

    async def test_create_worktree_reuse_preserves_wip_and_task_state(
        self, git_ops: GitOps,
    ):
        """A registered worktree retained (not reaped) by the harness no-lock
        guard — carrying a WIP commit AND a gitignored .task/plan.json — is
        RESUMED by create_worktree's reuse path with both intact."""
        info = await git_ops.create_worktree('lo-retain')
        full_branch = 'task/lo-retain'

        # Simulate the WIP an agent left behind before the worktree's lock
        # was reaped (but the dir itself retained by the harness guard).
        (info.path / 'wip_work.py').write_text('value = 99\n')
        await _run(['git', 'add', '-A'], cwd=info.path)
        await _run(['git', 'commit', '-m', 'agent WIP commit'], cwd=info.path)

        # Simulate leftover .task/ state (plan.json) written directly into
        # the worktree — untracked, so it plays no part in the WIP commit
        # above and simply persists as a stray file, exactly like a real
        # retained worktree carrying scratch files across a reused
        # dispatch.
        task_dir = info.path / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "lo-retain"}\n')

        # Re-dispatch: create_worktree is called again against the RETAINED
        # (still-registered) directory — the reuse path, not the γ reattach.
        info2 = await git_ops.create_worktree('lo-retain')

        assert info2.path == info.path
        assert (info2.path / 'wip_work.py').exists(), 'WIP commit must survive reuse'
        assert (info2.path / 'wip_work.py').read_text() == 'value = 99\n'
        assert (info2.path / '.task' / 'plan.json').exists(), (
            '.task/plan.json must survive reuse — a cold γ reattach could not '
            'have restored it since .task/ is gitignored and untracked'
        )
        assert (
            (info2.path / '.task' / 'plan.json').read_text()
            == '{"task_id": "lo-retain"}\n'
        )

        rc, count_out, _ = await _run(
            ['git', 'rev-list', '--count', f'main..{full_branch}'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert int(count_out.strip()) > 0, 'branch must still carry commits beyond main'

    # ── Fix: worktree-wipe race — canonical-path match + liveness gate ────
    # esc-4146-268: reify's `.worktrees` became a symlink → a 17 TB mount on
    # 2026-05-28.  Worktrees whose admin entry was recorded under the symlink
    # path are listed by `git worktree list` in symlink form, but
    # `_is_registered_worktree` compared the RESOLVED path by exact string —
    # so a live worktree was judged unregistered and shutil.rmtree'd, losing
    # its gitignored .task/plan.json (which git cannot restore).  The fix
    # matches by canonical path on both sides, and the "not registered"
    # branch now refuses to delete anything that looks live.

    async def test_create_worktree_recognizes_symlink_form_registration(
        self, git_config: GitConfig, git_repo: Path, tmp_path: Path,
    ):
        """A worktree whose admin entry was recorded under a SYMLINK path
        (reify's `.worktrees`→mount migration shape) must be recognized as
        registered and REUSED — never wiped.  Core regression for
        esc-4146-268."""
        # Reproduce the migration: register the worktree while `.worktrees`
        # is a REAL dir (git records the plain path), then move that dir to
        # an out-of-tree "mount" and replace it with a symlink so the
        # recorded admin path now traverses a symlink (str != resolved).
        wt_real = git_repo / '.worktrees'
        wt_real.mkdir()
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', 'task/3546',
             str(wt_real / '3546'), 'main'],
            cwd=git_repo,
        )
        assert rc == 0, err
        mount = tmp_path / 'wt_mount'
        wt_real.rename(mount)                       # move real dir (+3546)
        (git_repo / '.worktrees').symlink_to(mount)  # swap in the symlink

        # GitOps resolves worktree_base → the mount, so the path it checks is
        # the RESOLVED form; the old exact-string compare never matched it.
        git_ops = GitOps(git_config, git_repo)
        resolved_path = git_ops.worktree_base / '3546'

        # Guard: git must report the worktree under its SYMLINK form (distinct
        # from the resolved form) — else the test wouldn't reproduce the
        # path-form mismatch that the exact-string compare missed.
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'], cwd=git_repo,
        )
        listed = [
            ln[len('worktree '):]
            for ln in out.splitlines() if ln.startswith('worktree ')
        ]
        assert any(
            Path(p).resolve() == resolved_path and p != str(resolved_path)
            for p in listed
        ), f'expected a symlink-form admin entry distinct from {resolved_path}:\n{out}'

        # The bug: the resolved path was judged NOT registered.
        assert await git_ops._is_registered_worktree(resolved_path) is True

        # A sentinel proves no rmtree: create_worktree must REUSE in place.
        sentinel = resolved_path / 'plan_sentinel.txt'
        sentinel.write_text('architect plan state\n')
        info = await git_ops.create_worktree('3546')
        assert info.path == resolved_path
        assert sentinel.exists(), \
            'symlink-form worktree must be reused, not rmtree-wiped'
        assert sentinel.read_text() == 'architect plan state\n'

    async def test_create_worktree_refuses_delinked_worktree_with_git_link(
        self, git_ops: GitOps,
    ):
        """A directory holding a `.git` link + source files but NOT registered
        (a worktree whose admin entry was lost — the 3546/3891 shape) must NOT
        be rmtree'd: raise instead, preserving the dir and its gitignored
        .task/ plan state."""
        wt = git_ops.worktree_base / '3546'
        wt.mkdir(parents=True)
        (wt / '.git').write_text('gitdir: /some/repo/.git/worktrees/3546\n')
        (wt / 'module.py').write_text('answer = 42\n')
        task_dir = wt / '.task'
        task_dir.mkdir()
        (task_dir / 'plan.json').write_text('{"plan": "precious"}')

        assert not await git_ops._is_registered_worktree(wt)
        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree('3546')

        assert 'refus' in str(excinfo.value).lower()
        # Nothing destroyed — the .git link, source, and plan state survive.
        assert (wt / '.git').exists()
        assert (wt / 'module.py').read_text() == 'answer = 42\n'
        assert (task_dir / 'plan.json').read_text() == '{"plan": "precious"}'

    async def test_create_worktree_refuses_delinked_dir_with_branch_commits(
        self, git_ops: GitOps,
    ):
        """The 4146 shape: the `.git` link is gone and the directory holds
        only .task/ residue, but the task branch still carries committed work.
        The branch-commits discriminator (git-based) must independently gate
        the delete → raise, preserving both the dir and the recoverable
        branch."""
        # Build task/4146 with a commit beyond main via a throwaway worktree,
        # then detach it so the branch is a dangling ref carrying that commit.
        tmp_wt = git_ops.project_root.parent / 'tmp-4146'
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', 'task/4146', str(tmp_wt), 'main'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, err
        (tmp_wt / 'recoverable.py').write_text('important = True\n')
        await _run(['git', 'add', '-A'], cwd=tmp_wt)
        await _run(['git', 'commit', '-m', 'committed work on task/4146'], cwd=tmp_wt)
        _, commit_sha, _ = await _run(
            ['git', 'rev-parse', 'task/4146'], cwd=git_ops.project_root,
        )
        commit_sha = commit_sha.strip()
        await _run(
            ['git', 'worktree', 'remove', '--force', str(tmp_wt)],
            cwd=git_ops.project_root,
        )

        # Leftover dir with NO .git link and only .task/ residue (so the
        # content/`.git` discriminators are both False — branch_has_work is
        # the sole trigger).
        wt = git_ops.worktree_base / '4146'
        wt.mkdir(parents=True)
        task_dir = wt / '.task'
        task_dir.mkdir()
        (task_dir / 'state.json').write_text('{}')

        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree('4146')

        assert 'refus' in str(excinfo.value).lower()
        # Dir survives, and the recoverable branch + its commit are untouched.
        assert (task_dir / 'state.json').exists()
        rc, sha_after, _ = await _run(
            ['git', 'rev-parse', 'task/4146'], cwd=git_ops.project_root,
        )
        assert rc == 0 and sha_after.strip() == commit_sha

    async def test_create_worktree_refuses_delinked_dir_with_source_content(
        self, git_ops: GitOps,
    ):
        """Git-independent fail-safe: a non-registered directory holding source
        files (beyond .task/) with no `.git` link and no task branch must still
        raise rather than rmtree.  The content discriminator never depends on a
        git command succeeding, so it holds even under ENOSPC / total git
        failure (the disk-pressure condition observed on reify's mount)."""
        wt = git_ops.worktree_base / 'orphan'
        wt.mkdir(parents=True)
        (wt / 'leftover_source.py').write_text('x = 1\n')

        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree('orphan')

        assert 'refus' in str(excinfo.value).lower()
        assert (wt / 'leftover_source.py').read_text() == 'x = 1\n'

    async def test_commit_in_worktree(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-2')
        (worktree_info.path / 'new_file.py').write_text('print("hello")\n')
        sha = await git_ops.commit(worktree_info.path, 'Add new file')
        assert sha is not None
        assert len(sha) == 40

    async def test_commit_nothing(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-3')
        sha = await git_ops.commit(worktree_info.path, 'Nothing')
        assert sha is None

    async def test_commit_refuses_unresolved_conflict(self, git_ops: GitOps):
        """commit() must not snapshot a worktree with unresolved (UU) conflicts.

        Guards the esc-2128-8 incident: a WIP-save commit blindly ran
        `git add -A` + committed conflict markers left behind by an
        unresolved stash-pop.  It must instead raise WorktreeConflictError
        BEFORE staging and leave HEAD untouched — no 'chore: save WIP'
        commit of the markers.
        """
        worktree_info = await git_ops.create_worktree('conflict-guard')
        wt = worktree_info.path
        _, sha_before, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wt)
        sha_before = sha_before.strip()

        conflicted_path = 'foo.py'
        await _inject_uu_state(wt, conflicted_path)
        # Marker tokens built via runtime concat — see step-5/6 design note —
        # so this test file itself carries no literal column-0 markers.
        open_marker = '<' * 7
        mid_marker = '=' * 7
        close_marker = '>' * 7
        (wt / conflicted_path).write_text(
            f'{open_marker} HEAD\nours\n{mid_marker}\ntheirs\n{close_marker} branch\n',
        )

        with pytest.raises(WorktreeConflictError) as excinfo:
            await git_ops.commit(
                wt, 'chore: save WIP before inter-iteration rebase',
            )

        assert conflicted_path in str(excinfo.value)

        _, sha_after, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=wt)
        assert sha_after.strip() == sha_before, (
            'commit() must not create a commit when the worktree has '
            'unresolved conflicts'
        )

    async def test_diff_from_base(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-4b')
        (worktree_info.path / 'base_change.py').write_text('y = 2\n')
        await git_ops.commit(worktree_info.path, 'Add base change')
        diff = await git_ops.get_diff_from_base(worktree_info.path, worktree_info.base_commit)
        assert 'base_change.py' in diff
        assert 'y = 2' in diff

    async def test_diff_from_base_stable_when_main_advances(self, git_ops: GitOps):
        """get_diff_from_base diffs from the base it is given, whatever main does since."""
        # Create worktree and capture base_commit
        worktree_info = await git_ops.create_worktree('feature-adv')
        base_commit = worktree_info.base_commit

        # Make a commit in the branch
        (worktree_info.path / 'branch_change.py').write_text('z = 3\n')
        await git_ops.commit(worktree_info.path, 'Add branch change')

        # Advance main with a separate commit (simulating another task merging)
        (git_ops.project_root / 'main_change.py').write_text('x = 1\n')
        await _run(['git', 'add', 'main_change.py'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'Advance main'], cwd=git_ops.project_root)

        # get_diff_from_base should still return branch changes
        diff = await git_ops.get_diff_from_base(worktree_info.path, base_commit)
        assert 'branch_change.py' in diff
        assert 'z = 3' in diff

    async def test_cleanup_worktree(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-5')
        assert worktree_info.path.exists()
        await git_ops.cleanup_worktree(worktree_info.path, 'feature-5')
        assert not worktree_info.path.exists()

    async def test_rename_worktree_moves_path_and_branch(
        self, git_ops: GitOps,
    ):
        info = await git_ops.create_worktree('orig-task')
        old_path = info.path
        new_path = git_ops.worktree_base / 'orig-task-skip-attempt'

        await git_ops.rename_worktree(
            old_path=old_path,
            new_path=new_path,
            old_branch='orig-task',
            new_branch='orig-task-skip-attempt',
        )

        assert not old_path.exists()
        assert new_path.exists()

        # Branch was renamed too
        rc, branches, _ = await _run(
            ['git', 'branch', '--list'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert 'task/orig-task-skip-attempt' in branches
        assert 'task/orig-task ' not in branches  # exact-match exclusion

        # New worktree is registered with git
        assert str(new_path.resolve()) in registered_worktree_paths(git_ops.project_root)

    async def test_rename_worktree_unregistered_path_raises(
        self, git_ops: GitOps,
    ):
        # An unregistered directory (not a real worktree) cannot be moved.
        bogus_old = git_ops.worktree_base / 'never-registered'
        bogus_old.mkdir(parents=True)
        new_path = git_ops.worktree_base / 'should-not-exist'

        with pytest.raises(RuntimeError, match='git worktree move'):
            await git_ops.rename_worktree(
                old_path=bogus_old,
                new_path=new_path,
                old_branch='never-registered',
                new_branch='renamed',
            )

    async def test_merge_to_main(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-6')
        (worktree_info.path / 'merged.py').write_text('merged = True\n')
        await git_ops.commit(worktree_info.path, 'Add merged file')

        result = await git_ops.merge_to_main(worktree_info.path, 'feature-6')
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None
        assert result.merge_worktree != git_ops.project_root

        # Merge worktree has the file
        assert (result.merge_worktree / 'merged.py').exists()

        # Main ref not advanced yet — project_root working tree untouched
        assert not (git_ops.project_root / 'merged.py').exists()

        # Advance main and verify
        assert (await git_ops.advance_main(result.merge_commit)).result == 'advanced'
        _, content, _ = await _run(
            ['git', 'show', 'main:merged.py'], cwd=git_ops.project_root,
        )
        assert 'merged = True' in content

        # File should also be in the working tree (working tree synced)
        assert (git_ops.project_root / 'merged.py').exists()

        await git_ops.cleanup_merge_worktree(result.merge_worktree)
        assert not result.merge_worktree.exists()

    async def test_advance_main_rejects_non_ancestor(self, git_ops: GitOps):
        """advance_main rejects a SHA that isn't a descendant of main."""
        # Use a commit from a branch that hasn't been merged
        worktree_info = await git_ops.create_worktree('orphan')
        (worktree_info.path / 'orphan.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Orphan commit')

        # Advance main to a different commit first
        worktree_info2 = await git_ops.create_worktree('advance-first')
        (worktree_info2.path / 'first.py').write_text('y = 1\n')
        await git_ops.commit(worktree_info2.path, 'First commit')
        result = await git_ops.merge_to_main(worktree_info2.path, 'advance-first')
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None
        await git_ops.advance_main(result.merge_commit)
        await git_ops.cleanup_merge_worktree(result.merge_worktree)

        # Now the orphan branch's commit is NOT a descendant of new main
        _, orphan_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=worktree_info.path,
        )
        assert (await git_ops.advance_main(orphan_sha)).result == 'not_descendant'

    async def test_get_current_branch(self, git_ops: GitOps):
        worktree_info = await git_ops.create_worktree('feature-7')
        branch = await git_ops.get_current_branch(worktree_info.path)
        assert branch == 'task/feature-7'

    async def test_merge_to_main_cleans_worktree_on_cancellation(
        self, git_ops: GitOps,
    ):
        """merge_to_main must clean up the merge worktree on CancelledError.

        Covers review issue [resource_leak_on_cancellation] at git_ops.py:495.
        The cleanup guard uses ``except Exception:`` which does NOT catch
        ``asyncio.CancelledError`` (a BaseException subclass).  This test
        fails with the old guard and passes with ``except BaseException:``.
        """
        # Set up a feature branch with a committed file.
        worktree_info = await git_ops.create_worktree('feature-cancel')
        (worktree_info.path / 'cancel_test.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Add cancel test file')

        # Patch the module-level _run to raise CancelledError on the `git
        # merge` invocation, simulating task cancellation at the point where
        # merge_wt has already been assigned (git merge runs after merge_wt
        # is set in merge_to_main's try-body) but the merge commit does not
        # yet exist and cleanup has not yet been called.  Delegate to the
        # real _run for every other command so create_worktree/commit
        # (already done above) and merge_to_main's own worktree setup
        # proceed normally.
        original_run = _run

        async def _cancel_on_merge(cmd, cwd=None, **kwargs):
            if cmd[:2] == ['git', 'merge']:
                raise asyncio.CancelledError
            return await original_run(cmd, cwd=cwd, **kwargs)

        with patch(
            'orchestrator.git_ops._run',
            side_effect=_cancel_on_merge,
        ), pytest.raises(asyncio.CancelledError):
            await git_ops.merge_to_main(worktree_info.path, 'feature-cancel')

        # After CancelledError, no _merge-* worktrees should be registered.
        _, worktree_list, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_ops.project_root,
        )
        leak_lines = [
            line for line in worktree_list.splitlines()
            if '_merge-' in line
        ]
        assert not leak_lines, (
            f'Leaked merge worktrees still registered: {leak_lines}'
        )

        # Also confirm no _merge-* directories exist on disk.
        worktree_base = git_ops.worktree_base
        if worktree_base.exists():
            leak_dirs = list(worktree_base.glob('_merge-*'))
            assert not leak_dirs, (
                f'Leaked merge worktree directories on disk: {leak_dirs}'
            )

    async def test_create_worktree_base_commit_race_safe_new_path(
        self, git_ops: GitOps,
    ):
        """Race regression: main advances between rev-parse and `worktree add`.

        Simulates fused-memory's ``TaskFileCommitter._schedule_commit`` racing
        against ``create_worktree``: the pre-positioning ``git rev-parse main``
        captures SHA-A, then a fire-and-forget commit advances main to SHA-B
        before ``git worktree add`` runs.  ``git worktree add ... main``
        resolves the symbolic ref at call time, so the new worktree HEAD is at
        SHA-B.  ``WorktreeInfo.base_commit`` MUST reflect the post-positioning
        fork point (SHA-B), not the pre-race captured SHA (SHA-A).

        Without the fix, downstream callers like ``_recover_if_already_merged``
        observe ``wt_head (SHA-B) != base_commit (SHA-A)`` on a worktree that
        has done zero implementation work, and silently mark the task DONE.
        See ``~/.claude/plans/do-2-3-misty-marshmallow.md``.
        """
        from orchestrator import git_ops as git_ops_mod

        real_run = git_ops_mod._run
        advance_state = {'fired': False, 'pre_race_sha': None}

        async def racing_run(cmd, cwd=None):
            # Detect the pre-positioning rev-parse on main and inject a
            # racing commit between its return and the subsequent
            # `git worktree add ... main`.  Only fire once so the
            # subsequent merge-base lookup runs unmodified.
            is_pre_positioning_revparse = (
                cmd[:2] == ['git', 'rev-parse']
                and len(cmd) == 3
                and cmd[2] == git_ops.config.main_branch
                and cwd == git_ops.project_root
                and not advance_state['fired']
            )
            result = await real_run(cmd, cwd=cwd)
            if is_pre_positioning_revparse:
                advance_state['fired'] = True
                advance_state['pre_race_sha'] = result[1].strip()
                # Inject the race: advance main with a new commit before
                # `git worktree add` runs.  This mirrors any concurrent
                # commit landing during the rev-parse → worktree-add window.
                (git_ops.project_root / 'racing_commit.txt').write_text(
                    'committed during create_worktree race window\n'
                )
                await real_run(
                    ['git', 'add', 'racing_commit.txt'],
                    cwd=git_ops.project_root,
                )
                await real_run(
                    ['git', 'commit', '-m', 'race: advance main mid-create_worktree'],
                    cwd=git_ops.project_root,
                )
            return result

        with patch('orchestrator.git_ops._run', side_effect=racing_run):
            wt_info = await git_ops.create_worktree('race-new-path')

        # Sanity: the race actually fired
        assert advance_state['fired'], (
            'Race injection never fired — test setup is broken'
        )

        # Read post-race state
        _, post_race_main_sha, _ = await _run(
            ['git', 'rev-parse', git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        post_race_main_sha = post_race_main_sha.strip()
        _, wt_head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=wt_info.path,
        )
        wt_head_sha = wt_head_sha.strip()

        # The pre-race SHA differs from the post-race main SHA — race is real
        assert advance_state['pre_race_sha'] != post_race_main_sha, (
            'Pre-race SHA must differ from post-race main SHA — race injection '
            'did not actually advance main'
        )

        # Worktree HEAD lands on the new main (`git worktree add` resolves
        # `main` at call time)
        assert wt_head_sha == post_race_main_sha, (
            f'Precondition: wt_head ({wt_head_sha[:8]}) must equal post-race '
            f'main ({post_race_main_sha[:8]}) since `git worktree add` '
            f'resolves the ref at call time'
        )

        # Race-immunity guarantee: base_commit equals the worktree's actual
        # fork point (= new main = wt_head), NOT the pre-race captured SHA
        assert wt_info.base_commit == wt_head_sha, (
            f'base_commit ({wt_info.base_commit[:8]}) must equal post-positioning '
            f'merge-base/HEAD ({wt_head_sha[:8]}), not the pre-race captured SHA '
            f'({advance_state["pre_race_sha"][:8]}). The fix in create_worktree '
            f'must compute base_commit from `git merge-base main HEAD` inside '
            f'the worktree AFTER positioning, not from rev-parse before it.'
        )
        assert wt_info.base_commit != advance_state['pre_race_sha'], (
            'base_commit must NOT equal the pre-race SHA — that is the bug'
        )

    async def test_create_worktree_base_commit_race_safe_reused_path(
        self, git_ops: GitOps,
    ):
        """Race regression for the reused-worktree path: main advances during rebase.

        Setup mirrors a requeued task: the worktree already exists with a
        real branch commit, main has advanced once, and a SECOND advance
        races the reused-path rev-parse → rebase window.

        After ``rebase_onto_main`` completes, ``WorktreeInfo.base_commit``
        must equal the post-rebase fork point (the new main SHA), not the
        pre-race captured SHA from line 478.  The rebase brings the branch
        onto current main (resolved at rebase time), so the worktree's
        merge-base with main equals the post-rebase main SHA.

        Without the fix, ``actual_base = base_sha.strip()`` on the success
        branch returns the stale pre-race SHA — producing the same false-
        positive in ``_recover_if_already_merged`` as the new-path bug.
        """
        from orchestrator import git_ops as git_ops_mod

        # 1. Pre-create the worktree and make a real branch commit
        wt_info1 = await git_ops.create_worktree('race-reused')
        wt = wt_info1.path
        (wt / 'branch_work.py').write_text('z = 3\n')
        await git_ops.commit(wt, 'Branch work for race-reused test')

        # 2. Advance main once via a separate commit (simulates an unrelated merge)
        (git_ops.project_root / 'first_advance.py').write_text('a = 1\n')
        await _run(['git', 'add', 'first_advance.py'], cwd=git_ops.project_root)
        await _run(
            ['git', 'commit', '-m', 'first main advance'],
            cwd=git_ops.project_root,
        )

        # 3. Set up race injection for the second advance
        real_run = git_ops_mod._run
        advance_state = {'fired': False, 'pre_race_sha': None}

        async def racing_run(cmd, cwd=None):
            is_pre_positioning_revparse = (
                cmd[:2] == ['git', 'rev-parse']
                and len(cmd) == 3
                and cmd[2] == git_ops.config.main_branch
                and cwd == git_ops.project_root
                and not advance_state['fired']
            )
            result = await real_run(cmd, cwd=cwd)
            if is_pre_positioning_revparse:
                advance_state['fired'] = True
                advance_state['pre_race_sha'] = result[1].strip()
                # Inject a SECOND advance to main — between the rev-parse
                # in create_worktree and the rebase_onto_main inside it.
                (git_ops.project_root / 'racing_advance.py').write_text(
                    'b = 2\n'
                )
                await real_run(
                    ['git', 'add', 'racing_advance.py'],
                    cwd=git_ops.project_root,
                )
                await real_run(
                    ['git', 'commit', '-m', 'race: advance main mid-reuse'],
                    cwd=git_ops.project_root,
                )
            return result

        # 4. Call create_worktree again → reused-worktree path → rebase →
        #    new merge-base capture.
        with patch('orchestrator.git_ops._run', side_effect=racing_run):
            wt_info2 = await git_ops.create_worktree('race-reused')

        assert advance_state['fired'], (
            'Race injection never fired — test setup is broken'
        )
        assert wt_info2.path == wt_info1.path, (
            'Reused-worktree path must return the same worktree path'
        )

        # 5. Compute expected post-rebase fork point and compare
        _, post_race_main_sha, _ = await _run(
            ['git', 'rev-parse', git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        post_race_main_sha = post_race_main_sha.strip()

        _, mb_actual, _ = await _run(
            ['git', 'merge-base', git_ops.config.main_branch, 'HEAD'],
            cwd=wt,
        )
        mb_actual = mb_actual.strip()

        # The pre-race SHA differs from the post-race main SHA
        assert advance_state['pre_race_sha'] != post_race_main_sha, (
            'Pre-race SHA must differ from post-race main SHA — race injection '
            'did not actually advance main'
        )

        # After a successful rebase, the branch's fork point with main is
        # current main.
        assert mb_actual == post_race_main_sha, (
            f'Precondition: post-rebase merge-base ({mb_actual[:8]}) must '
            f'equal post-race main ({post_race_main_sha[:8]})'
        )

        # Race-immunity: base_commit equals the post-rebase fork point, NOT
        # the pre-race captured SHA.
        assert wt_info2.base_commit == mb_actual, (
            f'base_commit ({wt_info2.base_commit[:8]}) must equal '
            f'post-rebase merge-base ({mb_actual[:8]}), not the pre-race '
            f'captured SHA ({advance_state["pre_race_sha"][:8]}). The fix in '
            f'create_worktree must promote the merge-base capture to the '
            f'rebase-success branch as well as the rebase-failed branch.'
        )
        assert wt_info2.base_commit != advance_state['pre_race_sha'], (
            'base_commit must NOT equal the pre-race SHA — that is the bug'
        )

    async def test_merge_to_main_absent_ref_falls_back_to_worktree_head(
        self, git_ops: GitOps,
    ):
        """merge_to_main falls back to the worktree HEAD when task/<id> ref is absent.

        Scenario: the named ref 'task/orphan' is deleted after the worktree's
        HEAD carries a commit beyond main (ref absent but work is present).
        merge_to_main must still succeed, merging via the worktree HEAD SHA, and
        the merge-commit subject must be 'Merge task/orphan into main' so that
        find_merge_marker keeps already_merged idempotency on re-dispatch.

        Fails today: absent ref → git merge --no-ff task/orphan on a non-existent
        ref → MergeResult.success=False.
        """
        # Create a worktree and commit a file (this creates refs/heads/task/orphan)
        wt = (await git_ops.create_worktree('orphan')).path
        (wt / 'orphan_work.py').write_text('orphan = True\n')
        await git_ops.commit(wt, 'Add orphan work file')

        # Detach HEAD so we can safely delete the branch ref without
        # git complaining about the worktree's current branch being deleted.
        await _run(['git', 'checkout', '--detach'], cwd=wt)

        # Delete the named branch ref — the worktree HEAD still carries commits
        await _run(
            ['git', 'branch', '-D', 'task/orphan'], cwd=git_ops.project_root,
        )

        # Sanity: confirm the ref is truly absent
        assert await git_ops.resolve_branch_sha('task/orphan') is None

        # merge_to_main must succeed using the worktree HEAD as the merge source
        result = await git_ops.merge_to_main(wt, 'orphan')

        assert result.success is True, f'Expected success but got: {result}'
        assert result.merge_commit is not None

        # Advance main so the merge commit lands
        advanced = await git_ops.advance_main(result.merge_commit)
        assert advanced.result == 'advanced'

        # The orphan_work.py file must now be on main (content merged correctly)
        rc, content, err = await _run(
            ['git', 'show', 'main:orphan_work.py'], cwd=git_ops.project_root,
        )
        assert rc == 0, f'File not found on main: {err}'
        assert 'orphan = True' in content

        # The merge-commit subject must be canonical 'Merge task/orphan into main'
        # so that find_merge_marker works on re-dispatch (already_merged idempotency).
        _, commit_msg, _ = await _run(
            ['git', 'log', '-1', '--format=%s', result.merge_commit.strip()],
            cwd=git_ops.project_root,
        )
        assert commit_msg.strip() == 'Merge task/orphan into main', (
            f'Unexpected merge-commit subject: {commit_msg.strip()!r}'
        )

        if result.merge_worktree:
            await git_ops.cleanup_merge_worktree(result.merge_worktree)


@pytest.mark.asyncio
class TestFreshenMain:
    async def test_freshen_main_no_remote(self, git_ops: GitOps):
        """Without a remote, _freshen_main returns main_branch."""
        ref = await git_ops._freshen_main()
        assert ref == git_ops.config.main_branch

    async def test_freshen_main_remote_ahead(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """When origin/main is 3 commits ahead, returns 'origin/main'."""
        git_ops, origin = git_ops_with_remote
        await _push_n_commits_to_origin(origin, 3)
        ref = await git_ops._freshen_main()
        assert ref == f'{git_ops.config.remote}/{git_ops.config.main_branch}'

    async def test_freshen_main_already_current(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """When local main == origin/main (no new commits), returns main_branch."""
        git_ops, _origin = git_ops_with_remote
        ref = await git_ops._freshen_main()
        assert ref == git_ops.config.main_branch

    async def test_freshen_main_diverged(
        self, git_ops_with_remote: tuple[GitOps, Path], caplog,
    ):
        """When local and remote have diverged, returns main_branch and logs a divergence warning."""
        git_ops, origin = git_ops_with_remote
        local = git_ops.project_root
        # Add a local-only commit (not pushed to origin)
        (local / 'local_only.txt').write_text('local only\n')
        await _run(['git', 'add', '-A'], cwd=local)
        await _run(['git', 'commit', '-m', 'Local only commit'], cwd=local)
        # Add a different commit to origin (creates divergence)
        await _push_n_commits_to_origin(origin, 1, prefix='remote_div')
        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            ref = await git_ops._freshen_main()
        # Diverged: use local ref to avoid losing advance_main commits
        assert ref == git_ops.config.main_branch
        assert any(
            r.levelno == logging.WARNING
            and r.name == 'orchestrator.git_ops'
            and 'diverged' in r.getMessage()
            for r in caplog.records
        )

    async def test_freshen_main_behind_rev_list_fails(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """When behind rev-list exits non-zero, _freshen_main returns main_branch."""
        git_ops, _origin = git_ops_with_remote

        async def fake_run(cmd, cwd=None):
            if 'fetch' in cmd:
                return (0, '', '')          # fetch succeeds
            return (128, '', 'fatal: bad revision')   # rev-list fails

        with patch('orchestrator.git_ops._run', side_effect=fake_run):
            ref = await git_ops._freshen_main()

        assert ref == git_ops.config.main_branch

    async def test_freshen_main_behind_count_value_error(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """When behind rev-list returns non-numeric stdout, _freshen_main returns main_branch."""
        git_ops, _origin = git_ops_with_remote

        async def fake_run(cmd, cwd=None):
            if 'fetch' in cmd:
                return (0, '', '')           # fetch succeeds
            return (0, 'not-a-number', '')   # rev-list returns garbage

        with patch('orchestrator.git_ops._run', side_effect=fake_run):
            ref = await git_ops._freshen_main()

        assert ref == git_ops.config.main_branch

    async def test_freshen_main_ahead_count_value_error(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """When ahead rev-list returns non-numeric stdout, falls back to main_branch."""
        git_ops, _origin = git_ops_with_remote

        remote_ref = f'{git_ops.config.remote}/'

        async def fake_run(cmd, cwd=None):
            if 'fetch' in cmd:
                return (0, '', '')           # fetch succeeds
            if 'rev-list' in cmd:
                # Distinguish behind vs ahead by which side of '..' the remote ref is on:
                #   behind range: <local>..<remote>  (e.g. main..origin/main)
                #   ahead  range: <remote>..<local>  (e.g. origin/main..main)
                range_arg = next((arg for arg in cmd if '..' in arg), '')
                if range_arg.startswith(remote_ref):
                    return (0, 'not-a-number', '')  # ahead rev-list: garbage
                return (0, '3', '')                 # behind rev-list: 3 behind
            return (0, '', '')

        with patch('orchestrator.git_ops._run', side_effect=fake_run):
            ref = await git_ops._freshen_main()

        # Falls back to local main
        assert ref == git_ops.config.main_branch

    async def test_freshen_main_ahead_rev_list_fails(
        self, git_ops_with_remote: tuple[GitOps, Path], caplog,
    ):
        """When ahead rev-list exits non-zero, _freshen_main returns main_branch and logs a warning."""
        git_ops, _origin = git_ops_with_remote

        call_count = 0

        async def fake_run(cmd, cwd=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return (0, '', '')                      # fetch succeeds
            elif call_count == 2:
                return (0, '3', '')                     # behind rev-list: 3 commits behind
            return (128, '', 'fatal: bad revision')     # ahead rev-list fails

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
             patch('orchestrator.git_ops._run', side_effect=fake_run):
            ref = await git_ops._freshen_main()

        assert ref == git_ops.config.main_branch
        assert any('rev-list (ahead) failed' in r.message for r in caplog.records)


@pytest.mark.asyncio
class TestCreateWorktreeFreshening:
    async def test_create_worktree_freshens_from_remote(
        self, git_ops_with_remote: tuple[GitOps, Path],
    ):
        """Worktree based on remote ref when origin is ahead — new file is present."""
        git_ops, origin = git_ops_with_remote
        await _push_n_commits_to_origin(origin, 1, prefix='fresh')
        worktree_info = await git_ops.create_worktree('freshen-test')
        assert (worktree_info.path / 'fresh_0.txt').exists()
        # base_commit must match origin/main SHA captured after create_worktree
        # (which internally fetched, so origin/main is now up-to-date in the local repo).
        _, expected_sha, _ = await _run(
            ['git', 'rev-parse', 'origin/main'], cwd=git_ops.project_root,
        )
        assert worktree_info.base_commit == expected_sha

    async def test_create_worktree_revparse_fallback(self, git_ops: GitOps):
        """When rev-parse of start_ref fails, create_worktree falls back to local main.

        _freshen_main returns 'origin/nonexistent-ref' (a ref that doesn't exist
        in this no-remote repo). The rev-parse should fail, triggering a fallback
        to local main. The worktree should still be created successfully with a
        valid base_commit SHA.
        """
        _, local_main_sha, _ = await _run(
            ['git', 'rev-parse', git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        local_main_sha = local_main_sha.strip()

        with patch.object(
            git_ops, '_freshen_main', return_value='origin/nonexistent-ref',
        ):
            worktree_info = await git_ops.create_worktree('revparse-fallback-test')

        assert (worktree_info.path / 'README.md').exists()
        assert len(worktree_info.base_commit) == 40
        assert worktree_info.base_commit == local_main_sha


@pytest.mark.asyncio
class TestMergeConflicts:
    async def test_conflict_detection(self, git_ops: GitOps):
        # Create BOTH branches before merging either (both fork from same main)
        wt_a_info = await git_ops.create_worktree('branch-a')
        wt_b_info = await git_ops.create_worktree('branch-b')

        # Both modify same file differently
        (wt_a_info.path / 'shared.py').write_text('value = "A"\n')
        await git_ops.commit(wt_a_info.path, 'Branch A change')

        (wt_b_info.path / 'shared.py').write_text('value = "B"\n')
        await git_ops.commit(wt_b_info.path, 'Branch B change')

        # Merge A first — should succeed
        result_a = await git_ops.merge_to_main(wt_a_info.path, 'branch-a')
        assert result_a.success
        assert result_a.merge_commit is not None
        assert result_a.merge_worktree is not None
        await git_ops.advance_main(result_a.merge_commit)
        await git_ops.cleanup_merge_worktree(result_a.merge_worktree)

        # Merge B — should conflict (main now has "A", branch has "B")
        result_b = await git_ops.merge_to_main(wt_b_info.path, 'branch-b')
        assert not result_b.success
        assert result_b.conflicts
        assert result_b.merge_worktree is not None


@pytest.mark.asyncio
class TestAdvanceMainCasRetrySha:
    """Regression: advance_main must expose the post-rebase SHA when CAS retry rebases."""

    async def test_advanced_sha_is_post_rebase_after_cas_retry(
        self, git_ops: GitOps,
    ):
        """When advance_main rebases the merge worktree onto a moved main,
        ``outcome.advanced_sha`` must hold the post-rebase SHA (the one
        actually on main), not the original pre-rebase
        ``MergeResult.merge_commit``.

        The pre-rebase SHA is what merge_queue used to forward to
        ``set_task_status('done', done_provenance={'kind':'merged', 'commit':...})``;
        fused-memory's ancestor backstop rejects it because that SHA only
        exists in the now-discarded merge worktree, not on main. Result was
        56+ tasks stuck in-progress in reify on 2026-04-27.
        """
        # Pin the initial main SHA — B's merge worktree will be based here,
        # simulating a speculative-merge stack where N+1's merge was prepared
        # before N landed.
        _, original_main_sha, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        original_main_sha = original_main_sha.strip()

        # Two branches that touch different files (no conflict on rebase).
        wt_a = await git_ops.create_worktree('cas-a')
        (wt_a.path / 'a.py').write_text('a = 1\n')
        await git_ops.commit(wt_a.path, 'Add a')

        wt_b = await git_ops.create_worktree('cas-b')
        (wt_b.path / 'b.py').write_text('b = 1\n')
        await git_ops.commit(wt_b.path, 'Add b')

        # Land A first — main now has A's merge commit.
        merge_a = await git_ops.merge_to_main(wt_a.path, 'cas-a')
        assert merge_a.success and merge_a.merge_commit and merge_a.merge_worktree
        assert (await git_ops.advance_main(merge_a.merge_commit)).result == 'advanced'
        await git_ops.cleanup_merge_worktree(merge_a.merge_worktree)

        # Merge B with merge worktree pinned to the ORIGINAL main — so B's
        # merge commit will not be a descendant of current main and
        # advance_main must rebase to land it.
        merge_b = await git_ops.merge_to_main(
            wt_b.path, 'cas-b', base_sha=original_main_sha,
        )
        assert merge_b.success and merge_b.merge_commit and merge_b.merge_worktree
        pre_rebase_sha = merge_b.merge_commit

        outcome = await git_ops.advance_main(
            pre_rebase_sha,
            merge_worktree=merge_b.merge_worktree,
            branch='cas-b',
        )
        assert outcome.result == 'advanced'

        # Returned outcome exposes a SHA that's actually on main.
        advanced_sha = outcome.advanced_sha
        assert advanced_sha is not None

        rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor',
             advanced_sha, git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'outcome.advanced_sha {advanced_sha} must be on main'

        # And the pre-rebase SHA is NOT on main (the bug we're guarding
        # against — passing this to done_provenance fails fused-memory's
        # ancestor backstop).
        rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor',
             pre_rebase_sha, git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        assert rc != 0, (
            f'pre-rebase SHA {pre_rebase_sha} should NOT be on main; '
            f'if it is, the test is no longer exercising the rebase path'
        )
        assert not hasattr(git_ops, '_last_advanced_sha'), (
            'the _last_advanced_sha side channel must be retired — '
            'advanced_sha rides the returned AdvanceOutcome only'
        )

        await git_ops.cleanup_merge_worktree(merge_b.merge_worktree)

    async def test_advanced_sha_equals_input_when_no_rebase_needed(
        self, git_ops: GitOps,
    ):
        """When no CAS retry is needed, ``outcome.advanced_sha`` matches the
        input merge_sha — fast-forward case, both SHAs are on main.
        """
        wt = await git_ops.create_worktree('ff-only')
        (wt.path / 'x.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add x')
        merge = await git_ops.merge_to_main(wt.path, 'ff-only')
        assert merge.success and merge.merge_commit
        outcome = await git_ops.advance_main(merge.merge_commit)
        assert outcome.result == 'advanced'
        assert outcome.advanced_sha == merge.merge_commit
        assert not hasattr(git_ops, '_last_advanced_sha'), (
            'the _last_advanced_sha side channel must be retired — '
            'advanced_sha rides the returned AdvanceOutcome only'
        )

    # -- AdvanceOutcome value-object contract (task 1997 / MQ-refactor μ) --
    #
    # advance_main returns an AdvanceOutcome value object (step-2). The
    # three side-channel attributes (_last_advanced_sha/_rebased_from/
    # _rebased_onto) are a transitional bridge retired in step-10. The
    # fast-forward and CAS-retry-advanced scenarios are already covered
    # above (test_advanced_sha_equals_input_when_no_rebase_needed and
    # test_advanced_sha_is_post_rebase_after_cas_retry); only the
    # reverify_on_rebase path — not exercised by either of those — gets a
    # dedicated test here.

    async def _prepare_cas_retry_landing(
        self, git_ops: GitOps,
    ) -> tuple[MergeResult, str]:
        """Land branch A, then prepare branch B's merge worktree pinned to
        the ORIGINAL (pre-A) main so a subsequent ``advance_main(merge_b...)``
        call must rebase B to land it (the CAS-retry path). Mirrors the setup
        in ``test_advanced_sha_is_post_rebase_after_cas_retry`` above.

        Returns ``(merge_b, original_main_sha)``; the caller drives the
        actual ``advance_main`` call and its assertions (the
        reverify_on_rebase scenario below exercises this with
        ``reverify_on_rebase=True``).
        """
        _, original_main_sha, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        original_main_sha = original_main_sha.strip()

        wt_a = await git_ops.create_worktree('cas-a-outcome')
        (wt_a.path / 'a.py').write_text('a = 1\n')
        await git_ops.commit(wt_a.path, 'Add a')

        wt_b = await git_ops.create_worktree('cas-b-outcome')
        (wt_b.path / 'b.py').write_text('b = 1\n')
        await git_ops.commit(wt_b.path, 'Add b')

        merge_a = await git_ops.merge_to_main(wt_a.path, 'cas-a-outcome')
        assert merge_a.success and merge_a.merge_commit and merge_a.merge_worktree
        assert (await git_ops.advance_main(merge_a.merge_commit)).result == 'advanced'
        await git_ops.cleanup_merge_worktree(merge_a.merge_worktree)

        merge_b = await git_ops.merge_to_main(
            wt_b.path, 'cas-b-outcome', base_sha=original_main_sha,
        )
        assert merge_b.success and merge_b.merge_commit and merge_b.merge_worktree
        return merge_b, original_main_sha

    async def test_advance_main_returns_outcome_object_with_reverify_on_rebase(
        self, git_ops: GitOps,
    ):
        """With reverify_on_rebase=True, a CAS-retry rebase returns
        'rebased_pending_reverify' with advanced_sha (post-rebase),
        rebased_from (original base) and rebased_onto (moved main) all
        populated on the returned object — no update-ref performed.
        """
        from orchestrator.git_ops import AdvanceOutcome

        merge_b, original_main_sha = await self._prepare_cas_retry_landing(git_ops)
        pre_rebase_sha = merge_b.merge_commit
        assert pre_rebase_sha is not None
        assert merge_b.merge_worktree is not None

        _, moved_main_sha, _ = await _run(
            ['git', 'rev-parse', git_ops.config.main_branch],
            cwd=git_ops.project_root,
        )
        moved_main_sha = moved_main_sha.strip()

        outcome = await git_ops.advance_main(
            pre_rebase_sha,
            merge_worktree=merge_b.merge_worktree,
            branch='cas-b-outcome',
            expected_main=original_main_sha,
            reverify_on_rebase=True,
        )

        assert isinstance(outcome, AdvanceOutcome)
        assert outcome.result == 'rebased_pending_reverify'
        assert outcome.advanced_sha is not None
        assert outcome.advanced_sha != pre_rebase_sha
        assert outcome.rebased_from == original_main_sha
        assert outcome.rebased_onto == moved_main_sha
        assert not hasattr(git_ops, '_last_advanced_sha'), (
            'the _last_advanced_sha side channel must be retired — '
            'advanced_sha rides the returned AdvanceOutcome only'
        )
        assert not hasattr(git_ops, '_rebased_from'), (
            'the _rebased_from side channel must be retired — '
            'rebased_from rides the returned AdvanceOutcome only'
        )
        assert not hasattr(git_ops, '_rebased_onto'), (
            'the _rebased_onto side channel must be retired — '
            'rebased_onto rides the returned AdvanceOutcome only'
        )

        await git_ops.cleanup_merge_worktree(merge_b.merge_worktree)


# -- Shared helpers for re-merge-fallback tests --------------------------------


async def _build_remerge_scenario(
    git_ops: GitOps,
    branch_a: str,
    branch_b: str,
):
    """Set up the 'A lands, B not a descendant' re-merge fallback scenario.

    Creates two non-conflicting branches (a.py / b.py), builds B's merge
    worktree against the ORIGINAL main (so B is not a descendant of main
    after A lands), captures verified_tip = M^2, lands A, and returns
    (merge_b, verified_tip, wt_b).  The caller may add a post-verify commit
    to wt_b.path before calling advance_main to simulate a moved branch ref.
    """
    _, original_main_sha, _ = await _run(
        ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
    )
    original_main_sha = original_main_sha.strip()

    wt_a = await git_ops.create_worktree(branch_a)
    (wt_a.path / 'a.py').write_text('a = 1\n')
    await git_ops.commit(wt_a.path, 'Add a')

    wt_b = await git_ops.create_worktree(branch_b)
    (wt_b.path / 'b.py').write_text('b = 1\n')
    await git_ops.commit(wt_b.path, 'Add b')

    merge_b = await git_ops.merge_to_main(
        wt_b.path, branch_b, base_sha=original_main_sha,
    )
    assert merge_b.success and merge_b.merge_commit and merge_b.merge_worktree

    _, verified_tip_raw, _ = await _run(
        ['git', 'rev-parse', f'{merge_b.merge_commit}^2'],
        cwd=merge_b.merge_worktree,
    )
    verified_tip = verified_tip_raw.strip()
    assert verified_tip, 'M^2 must be resolvable from the merge worktree'

    merge_a = await git_ops.merge_to_main(wt_a.path, branch_a)
    assert merge_a.success and merge_a.merge_commit and merge_a.merge_worktree
    assert (await git_ops.advance_main(merge_a.merge_commit)).result == 'advanced'
    await git_ops.cleanup_merge_worktree(merge_a.merge_worktree)

    return merge_b, verified_tip, wt_b


async def _failing_rebase_run(cmd, cwd=None):
    """Selective _run wrapper: forces 'git rebase main' to return rc=1.

    Used to deterministically route advance_main into the re-merge fallback.
    All other git commands are delegated to the real _run.
    """
    if cmd[:3] == ['git', 'rebase', 'main']:
        return (1, '', 'forced rebase failure for test')
    return await _run(cmd, cwd=cwd)


@pytest.mark.asyncio
class TestAdvanceMainRemergePin:
    """Regression: the re-merge fallback must pin to M^2 (verified branch tip),
    not the live branch ref, to prevent post-verify commits from landing on main.

    Reference: esc-1657-26 — advance_main's fallback re-merged a moving branch
    ref incorporating unverified commits committed during the verify/advance window.
    """

    async def test_advance_main_remerge_pins_to_verified_branch_tip(
        self, git_ops: GitOps,
    ):
        """When the rebase fallback runs, the landed tree must match M^2 (the
        verified branch tip), not the current live branch ref.

        Post-verify commit (stale.py) is pushed to B's branch, moving the live
        ref past M^2.  The rebase is forced to fail (deterministic fallback path).

        Assert: result == 'advanced' AND stale.py is absent from main
        (the advance must pin to M^2, not pick up the moved live ref).
        """
        merge_b, verified_tip, wt_b = await _build_remerge_scenario(
            git_ops, 'pin-a', 'pin-b',
        )
        assert merge_b.merge_commit is not None and merge_b.merge_worktree is not None

        # Post-verify commit: moves live ref (task/pin-b) past M^2.
        (wt_b.path / 'stale.py').write_text('stale = True\n')
        await git_ops.commit(wt_b.path, 'Post-verify stale commit')

        with patch('orchestrator.git_ops._run', side_effect=_failing_rebase_run):
            result = await git_ops.advance_main(
                merge_b.merge_commit,
                merge_worktree=merge_b.merge_worktree,
                branch='pin-b',
            )

        assert result.result == 'advanced', f'Expected advanced, got {result!r}'

        # KEY assertion: stale.py must NOT be in main — the advance must have
        # used M^2, not the moved live ref (which includes stale.py).
        _, tree_out, _ = await _run(
            ['git', 'ls-tree', '-r', 'main', '--name-only'],
            cwd=git_ops.project_root,
        )
        assert 'stale.py' not in tree_out, (
            f'stale.py must NOT land on main. '
            f'verified_tip={verified_tip[:8]}, '
            f'main tree: {tree_out!r}'
        )

        await git_ops.cleanup_merge_worktree(merge_b.merge_worktree)


@pytest.mark.asyncio
class TestAdvanceMainDivergenceWarning:
    """Regression canary: advance_main must emit a structured WARNING when the
    live branch ref has moved past the verified M^2 tip during the re-merge
    fallback (stale-tip divergence is self-evident in logs).

    Reference: esc-1657-26.
    """

    async def test_advance_main_warns_on_stale_branch_ref_divergence(
        self, git_ops: GitOps, caplog,
    ):
        """When the live branch ref has advanced past verified M^2, a WARNING
        is emitted recording both verified_branch_tip and the live ref tip.
        """
        merge_b, verified_tip, wt_b = await _build_remerge_scenario(
            git_ops, 'div-a', 'div-b',
        )
        assert merge_b.merge_commit is not None and merge_b.merge_worktree is not None

        # Post-verify commit advances live ref past M^2 — triggers divergence.
        (wt_b.path / 'stale.py').write_text('stale = True\n')
        await git_ops.commit(wt_b.path, 'Post-verify stale commit')

        # Resolve the live ref tip for assertion.
        _, live_tip_raw, _ = await _run(
            ['git', 'rev-parse', 'task/div-b'],
            cwd=git_ops.project_root,
        )
        live_tip = live_tip_raw.strip()
        assert live_tip != verified_tip, 'Live tip must have moved past M^2 for this test'

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
             patch('orchestrator.git_ops._run', side_effect=_failing_rebase_run):
            result = await git_ops.advance_main(
                merge_b.merge_commit,
                merge_worktree=merge_b.merge_worktree,
                branch='div-b',
            )

        assert result.result == 'advanced'

        # A WARNING must record both the verified tip and the live ref tip.
        divergence_warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and verified_tip[:8] in r.getMessage()
        ]
        assert divergence_warnings, (
            f'Expected a WARNING recording verified_tip={verified_tip[:8]} '
            f'when live ref ({live_tip[:8]}) diverged from M^2. '
            f'All warnings: {[r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]}'
        )
        # The warning must also mention the live ref tip.
        assert any(live_tip[:8] in r.getMessage() for r in divergence_warnings), (
            f'Divergence WARNING must include live ref tip {live_tip[:8]}. '
            f'Warning messages: {[r.getMessage() for r in divergence_warnings]}'
        )

        await git_ops.cleanup_merge_worktree(merge_b.merge_worktree)

    async def test_no_divergence_warning_when_branch_did_not_move(
        self, git_ops: GitOps, caplog,
    ):
        """When the live branch ref matches M^2 (no post-verify commits),
        no divergence WARNING is emitted.
        """
        merge_b, *_ = await _build_remerge_scenario(
            git_ops, 'nodiv-a', 'nodiv-b',
        )
        assert merge_b.merge_commit is not None and merge_b.merge_worktree is not None
        # Deliberately omit the post-verify commit — live ref == M^2.

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
             patch('orchestrator.git_ops._run', side_effect=_failing_rebase_run):
            result = await git_ops.advance_main(
                merge_b.merge_commit,
                merge_worktree=merge_b.merge_worktree,
                branch='nodiv-b',
            )

        assert result.result == 'advanced'

        # No divergence WARNING: live ref == M^2, nothing moved.
        divergence_warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'diverge' in r.getMessage().lower()
        ]
        assert not divergence_warnings, (
            f'No divergence WARNING expected (branch did not move). '
            f'Got: {[r.getMessage() for r in divergence_warnings]}'
        )

        await git_ops.cleanup_merge_worktree(merge_b.merge_worktree)


@pytest.mark.asyncio
class TestHasUncommittedWork:
    async def test_clean_worktree_returns_false(self, git_ops: GitOps):
        wt_info = await git_ops.create_worktree('clean-wt')
        assert not await git_ops.has_uncommitted_work(wt_info.path)

    async def test_untracked_file_returns_true(self, git_ops: GitOps):
        wt_info = await git_ops.create_worktree('untracked-wt')
        (wt_info.path / 'new_file.py').write_text('x = 1\n')
        assert await git_ops.has_uncommitted_work(wt_info.path)

    async def test_modified_tracked_file_returns_true(self, git_ops: GitOps):
        wt_info = await git_ops.create_worktree('modified-wt')
        (wt_info.path / 'README.md').write_text('# Changed\n')
        assert await git_ops.has_uncommitted_work(wt_info.path)

    async def test_file_only_in_task_dir_returns_false(self, git_ops: GitOps):
        """Production's repo-root .gitignore carries a tracked `.task/`
        entry (independent of the since-removed `_ensure_task_gitignore`
        nested gitignore) that every worktree inherits.  The `git_repo` fixture
        seeds a bare synthetic repo with no .gitignore at all, so commit
        one here first to exercise the same real-world condition
        `has_uncommitted_work` relies on.
        """
        (git_ops.project_root / '.gitignore').write_text('.task/\n')
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'add .gitignore'], cwd=git_ops.project_root)

        wt_info = await git_ops.create_worktree('taskdir-wt')
        task_dir = wt_info.path / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'plan.json').write_text('{}')
        assert not await git_ops.has_uncommitted_work(wt_info.path)


@pytest.mark.asyncio
class TestStructuralContamination:
    """This task's OWN copy of ω's B4 (test_lane_lifecycle_integration.py::
    TestB4Contamination::test_hostile_add_all_stages_zero_task_meta, line
    ~495): a hostile agent runs raw ``git add -A && git commit`` directly in
    a lane, deliberately bypassing ``GitOps.commit()`` (and every scrub guard
    it runs). The commit must stage ZERO task-meta paths — contamination
    prevention here is STRUCTURAL (the ``.task-meta`` sidecar lives OUTSIDE
    the worktree, see ``TaskArtifacts.meta_root_for``), not guard-defended,
    so this must keep passing after this task deletes the scrub guards below.
    """

    async def test_hostile_add_all_stages_zero_task_meta(self, git_ops: GitOps):
        wt_info = await git_ops.create_worktree('structural-contamination')
        lane = wt_info.path

        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name)
        ta = TaskArtifacts(lane, meta)
        ta.init('sc-1', 'Structural Contamination', 'test')
        ta.write_plan({'task_id': 'sc-1', 'title': 'Structural Contamination', 'steps': []})
        ta.append_iteration_log({'k': 1})

        # Metadata lives OUTSIDE the worktree: TaskArtifacts was pointed at
        # the sibling `meta` root, never at `lane/.task`.  Nothing writes
        # `<lane>/.task` any more — create_worktree's _ensure_task_gitignore
        # defense-in-depth guard, the last thing that unconditionally
        # created it, is gone — so the lane must carry no `.task/`
        # directory at all.
        assert (meta / 'plan.json').exists()
        assert not (lane / '.task').exists()
        assert not (lane / '.task-meta').exists()

        # Hostile agent uses RAW git — deliberately bypasses GitOps.commit so
        # NO scrub guard participates.
        (lane / 'hello.py').write_text('print(1)\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'hostile add -A'], cwd=lane)

        rc, out, _ = await _run(['git', 'ls-tree', '-r', '--name-only', 'HEAD'], cwd=lane)
        assert rc == 0
        assert 'hello.py' in out
        for forbidden in ('.task', '.task-meta', 'plan.json', 'metadata.json', 'iterations.jsonl'):
            assert forbidden not in out, f'{forbidden!r} leaked into the hostile commit tree'

        # The sidecar is untouched by the commit.
        assert (meta / 'plan.json').exists()

    async def test_commit_stays_clean_under_relocated_metadata(self, git_ops: GitOps):
        """GitOps.commit() must produce a clean tree under the relocated-
        metadata regime WITHOUT relying on the `:!.task` staging exclusion,
        the post-staging unstage net, or a `.task/.gitignore` self-ignore
        (all removed) — contamination prevention here is STRUCTURAL: nothing
        writes into `<lane>/.task` at all, so a plain `git add -A` inside
        commit() has nothing under `.task/` to stage in the first place.
        """
        wt_info = await git_ops.create_worktree('commit-relocated-metadata')
        lane = wt_info.path

        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, lane.name)
        ta = TaskArtifacts(lane, meta)
        ta.init('crm-1', 'Commit Relocated Metadata', 'test')
        ta.write_plan({'task_id': 'crm-1', 'title': 'Commit Relocated Metadata', 'steps': []})

        (lane / 'hello.py').write_text('print(1)\n')
        sha = await git_ops.commit(lane, 'Add hello.py')
        assert sha is not None

        rc, out, _ = await _run(['git', 'ls-tree', '-r', '--name-only', sha], cwd=lane)
        assert rc == 0
        assert 'hello.py' in out
        for forbidden in ('.task', '.task-meta', 'plan.json', 'metadata.json', 'iterations.jsonl'):
            assert forbidden not in out, f'{forbidden!r} leaked into the commit() tree'

        # The sidecar is untouched by the commit.
        assert (meta / 'plan.json').exists()


@pytest.mark.asyncio
class TestWorkingTreeSync:
    """Tests for the stash/read-tree/pop working-tree protection in advance_main."""

    async def _merge_and_advance(self, git_ops: GitOps, branch: str, filename: str, content: str):
        """Helper: create a file on a branch, merge it, advance main."""
        worktree_info = await git_ops.create_worktree(branch)
        (worktree_info.path / filename).write_text(content)
        await git_ops.commit(worktree_info.path, f'Add {filename}')
        result = await git_ops.merge_to_main(worktree_info.path, branch)
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None
        advance = await git_ops.advance_main(result.merge_commit)
        await git_ops.cleanup_merge_worktree(result.merge_worktree)
        return advance

    async def test_advance_syncs_working_tree(self, git_ops: GitOps):
        """Merged file appears in the working tree after advance_main."""
        result = await self._merge_and_advance(git_ops, 'sync-basic', 'synced.py', 'synced = True\n')
        assert result.result == 'advanced'
        assert (git_ops.project_root / 'synced.py').exists()
        assert 'synced = True' in (git_ops.project_root / 'synced.py').read_text()

    async def test_advance_stashes_and_restores_dirty_work(self, git_ops: GitOps):
        """Uncommitted tracked changes survive the merge advance."""
        # Modify a TRACKED file in project_root (uncommitted) — triggers stash/pop
        (git_ops.project_root / 'README.md').write_text('# work in progress\n')

        result = await self._merge_and_advance(git_ops, 'stash-restore', 'merged.py', 'merged = True\n')
        assert result.result == 'advanced'

        # Merged file should be in working tree
        assert (git_ops.project_root / 'merged.py').exists()
        # User's dirty tracked change should survive (stash/pop restored it)
        assert '# work in progress' in (git_ops.project_root / 'README.md').read_text()

    async def test_wip_overlap_blocks_advance(self, git_ops: GitOps):
        """Dirty file overlapping merge diff returns 'wip_overlap' without moving ref."""
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        # Create dirty change to README.md in project_root (don't commit)
        (git_ops.project_root / 'README.md').write_text('# Local WIP edit\n')

        # Merge a conflicting change to README.md
        worktree_info = await git_ops.create_worktree('overlap-readme')
        (worktree_info.path / 'README.md').write_text('# Merged from branch\n')
        await git_ops.commit(worktree_info.path, 'Change README on branch')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'overlap-readme')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'wip_overlap'

        # Main ref should NOT have moved
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

        # Working tree should be unchanged (no stash happened)
        assert (git_ops.project_root / 'README.md').read_text() == '# Local WIP edit\n'

        # Overlap files should be recorded
        assert hasattr(git_ops, '_last_overlap_files')
        assert 'README.md' in git_ops._last_overlap_files

    async def test_wip_overlap_with_staged_file(self, git_ops: GitOps):
        """Staged change overlapping merge diff returns 'wip_overlap'."""
        # Stage a change to README.md
        (git_ops.project_root / 'README.md').write_text('# Local WIP edit\n')
        await _run(['git', 'add', 'README.md'], cwd=git_ops.project_root)

        # Merge a branch that also modifies README.md
        worktree_info = await git_ops.create_worktree('pop-recovery')
        (worktree_info.path / 'new_file.py').write_text('x = 1\n')
        (worktree_info.path / 'README.md').write_text('# Merged from branch\n')
        await git_ops.commit(worktree_info.path, 'Change files on branch')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'pop-recovery')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        # Overlap detected before stash — staged README.md overlaps merge diff
        assert result.result == 'wip_overlap'

    async def test_pop_conflict_recovery_via_mock(self, git_ops: GitOps):
        """When stash apply fails, advance_main creates recovery branch and returns 'pop_conflict'."""
        # Create a merge commit
        worktree_info = await git_ops.create_worktree('pop-mock')
        (worktree_info.path / 'pop_file.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Add pop file')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'pop-mock')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Modify a tracked file (not overlapping merge diff) to trigger stash
        (git_ops.project_root / 'README.md').write_text('# WIP edit\n')

        # Mock _run: park (stash create) succeeds, stash apply fails (simulating conflict)
        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'apply']:
                return (1, '', 'CONFLICT: merge conflict in README.md')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(merge_result.merge_commit)

        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'pop_conflict'

        # Recovery branch should be recorded
        assert hasattr(git_ops, '_last_recovery_branch')
        recovery = git_ops._last_recovery_branch
        assert recovery is not None
        assert recovery.startswith('wip/recovery-')

    async def test_consecutive_advance_after_pop_conflict(self, git_ops: GitOps):
        """After pop_conflict recovery, a subsequent advance_main succeeds normally."""
        # Merge first file
        wt1_info = await git_ops.create_worktree('consec-1')
        (wt1_info.path / 'first.py').write_text('first = True\n')
        await git_ops.commit(wt1_info.path, 'Add first')
        merge1 = await git_ops.merge_to_main(wt1_info.path, 'consec-1')
        assert merge1.success
        assert merge1.merge_commit is not None
        assert merge1.merge_worktree is not None

        # Modify a tracked file so a park is triggered, mock stash apply failure
        (git_ops.project_root / 'README.md').write_text('# WIP edit\n')
        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'apply']:
                return (1, '', 'CONFLICT: merge conflict')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result1 = await git_ops.advance_main(merge1.merge_commit)
        await git_ops.cleanup_merge_worktree(merge1.merge_worktree)
        assert result1.result == 'pop_conflict'

        # Working tree should be clean after recovery (read-tree reset)
        _, unstaged, _ = await _run(
            ['git', 'diff', '--name-only'], cwd=git_ops.project_root,
        )
        _, staged, _ = await _run(
            ['git', 'diff', '--name-only', '--cached'], cwd=git_ops.project_root,
        )
        assert not unstaged.strip(), f'Unstaged changes after recovery: {unstaged}'
        assert not staged.strip(), f'Staged changes after recovery: {staged}'

        # Second merge should succeed normally (no stash needed, tree is clean)
        wt2_info = await git_ops.create_worktree('consec-2')
        (wt2_info.path / 'second.py').write_text('second = True\n')
        await git_ops.commit(wt2_info.path, 'Add second')
        merge2 = await git_ops.merge_to_main(wt2_info.path, 'consec-2')
        assert merge2.success
        assert merge2.merge_commit is not None
        assert merge2.merge_worktree is not None

        result2 = await git_ops.advance_main(merge2.merge_commit)
        await git_ops.cleanup_merge_worktree(merge2.merge_worktree)
        assert result2.result == 'advanced'

        # Both files should be on main
        _, content, _ = await _run(
            ['git', 'show', 'main:first.py'], cwd=git_ops.project_root,
        )
        assert 'first = True' in content
        _, content2, _ = await _run(
            ['git', 'show', 'main:second.py'], cwd=git_ops.project_root,
        )
        assert 'second = True' in content2

    async def test_wip_overlap_disjoint_files_proceeds(self, git_ops: GitOps):
        """Dirty file NOT overlapping merge diff proceeds normally."""
        # Create dirty file in a different path than what will be merged
        (git_ops.project_root / 'wip_unrelated.py').write_text('wip = True\n')

        # Merge a different file
        worktree_info = await git_ops.create_worktree('disjoint')
        (worktree_info.path / 'merged_file.py').write_text('merged = True\n')
        await git_ops.commit(worktree_info.path, 'Add merged file')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'disjoint')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'advanced'

        # Merged file appears on main
        _, content, _ = await _run(
            ['git', 'show', 'main:merged_file.py'], cwd=git_ops.project_root,
        )
        assert 'merged = True' in content

        # User's dirty file should survive
        assert (git_ops.project_root / 'wip_unrelated.py').exists()
        assert 'wip = True' in (git_ops.project_root / 'wip_unrelated.py').read_text()

    async def test_advance_no_stash_when_clean(self, git_ops: GitOps):
        """Clean working tree: no stash, but read-tree still syncs files."""
        result = await self._merge_and_advance(git_ops, 'clean-sync', 'clean.py', 'clean = True\n')
        assert result.result == 'advanced'
        assert (git_ops.project_root / 'clean.py').exists()

        # No stash entries should exist
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''

    async def test_advance_skips_sync_when_not_on_main(self, git_ops: GitOps):
        """When project_root is on another branch, working tree is untouched."""
        # Switch project_root to a different branch
        await _run(['git', 'checkout', '-b', 'other-branch'], cwd=git_ops.project_root)

        # Create a marker file to detect working tree changes
        marker_content = '# Should not change\n'
        (git_ops.project_root / 'README.md').write_text(marker_content)
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'Mark README'], cwd=git_ops.project_root)

        # Merge a file to main (via worktree from main)
        # Need to create worktree from main for the merge to work
        worktree_info = await git_ops.create_worktree('not-on-main')
        (worktree_info.path / 'should_not_appear.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Add file')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'not-on-main')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'advanced'

        # File should NOT appear in working tree (we're on other-branch)
        assert not (git_ops.project_root / 'should_not_appear.py').exists()
        # README should be unchanged
        assert (git_ops.project_root / 'README.md').read_text() == marker_content

    async def test_stash_failure_returns_stash_failed(self, git_ops: GitOps):
        """If git stash create fails, advance_main returns 'stash_failed' without moving the ref."""
        # Get current main SHA before the attempt
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        # Create a merge commit that could be advanced
        worktree_info = await git_ops.create_worktree('stash-fail')
        (worktree_info.path / 'stash_fail.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Add file')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'stash-fail')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Make working tree dirty with a TRACKED file (untracked files no longer
        # trigger stash — only tracked modifications do)
        (git_ops.project_root / 'README.md').write_text('# dirty tracked edit\n')

        # Sabotage git stash by making .git/refs/stash unwritable
        # Instead, use a simpler approach: lock the index
        from unittest.mock import patch

        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'create']:
                return (1, '', 'fatal: cannot stash changes')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(merge_result.merge_commit)

        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'stash_failed'

        # Main ref should NOT have moved
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

    async def test_stash_restored_on_cas_failure(self, git_ops: GitOps):
        """On CAS failure, stash is popped to restore the original working tree."""
        # Create and merge a file
        worktree_info = await git_ops.create_worktree('cas-stash')
        worktree = worktree_info.path
        (worktree / 'cas_file.py').write_text('cas = True\n')
        await git_ops.commit(worktree, 'Add file')
        merge_result = await git_ops.merge_to_main(worktree, 'cas-stash')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Make working tree dirty with a TRACKED file modification
        (git_ops.project_root / 'README.md').write_text('# WIP edit\n')

        # Force CAS failure by passing a wrong expected_main
        result = await git_ops.advance_main(
            merge_result.merge_commit,
            merge_result.merge_worktree,
            branch='cas-stash',
            expected_main='0000000000000000000000000000000000000000',
        )
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'cas_failed'

        # Dirty tracked file should be restored (stash popped)
        assert '# WIP edit' in (git_ops.project_root / 'README.md').read_text()

        # No leftover stash entries
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''

    async def test_sync_path_pop_conflict_still_uses_safe_helper(
        self, git_ops: GitOps,
    ):
        """After refactor, sync-path pop still returns 'pop_conflict' and leaves tree clean.

        This is a regression guard: the result code must remain 'pop_conflict'
        (merge DID advance), and _detect_unmerged_paths must return [] after
        recovery (proving the helper cleaned the tree).
        """
        # Create a merge commit
        wt = await git_ops.create_worktree('sync-safe-helper')
        (wt.path / 'sync_file.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add sync_file')
        merge_result = await git_ops.merge_to_main(wt.path, 'sync-safe-helper')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty tracked file so a park is created
        (git_ops.project_root / 'README.md').write_text('# WIP sync guard\n')

        # Mock: stash apply returns failure (simulates sync-path restore conflict)
        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'apply']:
                return (1, '', 'CONFLICT: merge conflict in README.md')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        # Sync path: merge DID advance, WIP conflicted — must still be 'pop_conflict'
        assert result.result == 'pop_conflict'

        # Tree must be fully clean (recovery helper ran read-tree reset)
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert unmerged == [], f'Expected clean tree after recovery, got: {unmerged}'

    async def test_cas_failure_pop_conflict_returns_pop_conflict_no_advance(
        self, git_ops: GitOps,
    ):
        """When CAS fails AND stash pop conflicts, advance_main returns 'pop_conflict_no_advance'.

        Main ref must not move, _last_recovery_branch must be set, and no
        unmerged paths may remain in project_root after the call.
        """
        # Create a merge commit (adds cas_pop.py — no overlap with README.md)
        wt = await git_ops.create_worktree('cas-pop-conflict')
        (wt.path / 'cas_pop.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add cas_pop')
        merge_result = await git_ops.merge_to_main(wt.path, 'cas-pop-conflict')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty tracked file (no overlap with merge diff) so stash is created
        (git_ops.project_root / 'README.md').write_text('# WIP for CAS pop conflict\n')

        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        # Mock: stash apply returns failure (simulates restore conflict after CAS failure)
        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'apply']:
                return (1, '', 'CONFLICT: merge conflict in README.md')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(
                merge_result.merge_commit,
                merge_result.merge_worktree,
                branch='cas-pop-conflict',
                expected_main='0' * 40,  # force CAS failure
            )
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'pop_conflict_no_advance'

        # Recovery branch must have been created and recorded
        assert hasattr(git_ops, '_last_recovery_branch')
        recovery = git_ops._last_recovery_branch
        assert recovery is not None and recovery.startswith('wip/recovery-')

        # Main ref must NOT have moved
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

        # No leftover unmerged paths
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert unmerged == []

    async def test_advance_main_halts_on_preexisting_unmerged_state(
        self, git_ops: GitOps,
    ):
        """advance_main returns 'unmerged_state' immediately when project_root has UU markers.

        No stash must be created and main ref must not advance.
        """
        # Step 1: prepare a valid merge commit via a clean worktree
        wt = await git_ops.create_worktree('uu-guard-advance')
        (wt.path / 'new_feature.py').write_text('feature = True\n')
        await git_ops.commit(wt.path, 'Add new_feature')
        merge_result = await git_ops.merge_to_main(wt.path, 'uu-guard-advance')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Record state before injecting UU markers
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        _, stash_before, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )

        # Step 2: inject unmerged (stage 1/2/3) entries into the index without
        # doing an actual merge commit or setting MERGE_HEAD.
        await _inject_uu_state(git_ops.project_root, 'uu_conflict_test.py')

        # Verify the UU state is detectable
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert len(unmerged) >= 1, f'Expected unmerged paths after index surgery, got: {unmerged}'

        # Step 3: advance_main must detect UU state and halt without touching main
        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        assert result.result == 'unmerged_state'

        # Main ref must NOT have moved
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

        # No stash was created during the halted advance attempt
        _, stash_after, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_before.strip() == stash_after.strip()

    async def test_advance_main_halts_on_preexisting_unmerged_state_speculative_shape(
        self, git_ops: GitOps,
    ):
        """advance_main with full speculative-worker call shape returns 'unmerged_state' without stash.

        Uses the full merge_queue.py call shape (branch, expected_main) and dirties
        README.md so the working-tree protection block is armed.  Without the
        unmerged-state guard, advance_main would reach the park block and return
        'stash_failed' (the git-stash-create-based park fails on a UU index with
        'you have unmerged paths') -- the guard must fire first so we see
        'unmerged_state' instead, and no park attempt is ever made.

        Mirrors the real caller in merge_queue.py:265-270:
            result = await self._git_ops.advance_main(
                merge_result.merge_commit, merge_wt,
                branch=req.branch, max_attempts=..., expected_main=main_sha,
            )
        """
        # Step 1: prepare a valid merge commit via a clean worktree
        wt = await git_ops.create_worktree('uu-guard-spec')
        (wt.path / 'new_spec_feature.py').write_text('spec_feature = True\n')
        await git_ops.commit(wt.path, 'Add new_spec_feature')
        merge_result = await git_ops.merge_to_main(wt.path, 'uu-guard-spec')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Record state before injecting UU markers and dirtying the tree
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        _, stash_before, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )

        # Step 2: dirty a tracked file so the working-tree protection block
        # would attempt a stash if the unmerged guard were not present.
        # Uses a DIFFERENT path (README.md) from the UU injection below so
        # 'dirty file' and 'unmerged index entry' are independent states.
        (git_ops.project_root / 'README.md').write_text('# WIP speculative guard test\n')

        # Step 3: inject unmerged (stage 1/2/3) entries on 'uu_conflict_spec.py'
        # via index surgery -- no real conflicting merge needed.
        await _inject_uu_state(git_ops.project_root, 'uu_conflict_spec.py', tag=' spec')

        # Precondition: confirm injected UU state is detectable
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert len(unmerged) >= 1, f'Expected unmerged paths after index surgery, got: {unmerged}'

        # Step 4: call advance_main with the full speculative-worker call shape.
        # expected_main is the REAL current main SHA -- without the guard the CAS
        # would succeed and the ref would advance.  A passing test therefore certifies
        # the guard fires BEFORE the entire happy path, not just before CAS.
        #
        # Orthogonal probe: record every _run invocation during advance_main to
        # assert that git stash create was never attempted (decisive narrowing that
        # the unmerged-state guard short-circuited the working-tree protection block).
        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None, **kwargs):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd, **kwargs)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await git_ops.advance_main(
                merge_result.merge_commit,
                merge_result.merge_worktree,
                branch='uu-guard-spec',
                expected_main=main_before.strip(),
            )
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'unmerged_state'

        # Decisive narrowing: the guard returned before the working-tree protection
        # block had any chance to invoke git stash create.
        assert not any(c[:3] == ['git', 'stash', 'create'] for c in recorded), (
            f'guard should fire before stash create; recorded stash cmds: '
            f'{[c for c in recorded if c[:2] == ["git", "stash"]]}'
        )

        # Positive-path: confirm the unmerged-state guard was actually entered.
        # _detect_unmerged_paths calls ['git', 'status', '--porcelain']; this
        # command does not appear in the pre-guard path (ls-tree / merge-base),
        # so its presence uniquely certifies that the guard ran rather than
        # short-circuiting for an unrelated reason.
        assert any(c[:2] == ['git', 'status'] and '--porcelain' in c for c in recorded), (
            f'expected _detect_unmerged_paths to invoke git status --porcelain '
            f'(guard path marker); recorded commands: {recorded}'
        )

        # Main ref must NOT have moved
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

        # Corroborating: stash list is unchanged (the guard returned before the stash
        # block, and even if the stash block had been entered it would have failed to
        # create an entry -- the decisive narrowing is the recording-_run probe above).
        _, stash_after, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_before.strip() == stash_after.strip()

    async def test_cas_failure_pop_conflict_does_not_cascade_to_stash_failed(
        self, git_ops: GitOps,
    ):
        """Full cascade regression guard: after pop_conflict_no_advance the tree is clean.

        Simulates the exact cascade the bug report describes:
        1. CAS failure → stash pop conflicts → pop_conflict_no_advance returned.
        2. Second advance_main call (no mocks, no dirty WIP) must NOT return
           'stash_failed' or 'unmerged_state' — it must succeed normally.
        This proves _safe_restore_park_with_recovery fully cleans the tree.
        """
        # Setup: create a merge commit
        wt = await git_ops.create_worktree('cascade-regr')
        (wt.path / 'cascade.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add cascade file')
        merge_result = await git_ops.merge_to_main(wt.path, 'cascade-regr')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty a tracked file so advance_main creates a stash
        (git_ops.project_root / 'README.md').write_text('# WIP cascade regression\n')

        # First call: force CAS failure AND mock stash apply to conflict
        original_run = _run

        async def mock_run_conflict(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'apply']:
                return (1, '', 'CONFLICT: merge conflict in README.md')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run_conflict):
            result1 = await git_ops.advance_main(
                merge_result.merge_commit,
                merge_result.merge_worktree,
                branch='cascade-regr',
                expected_main='0' * 40,  # force CAS failure
            )
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result1.result == 'pop_conflict_no_advance', f'Expected pop_conflict_no_advance, got {result1}'

        # Tree must be fully clean now (recovery helper ran read-tree reset)
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert unmerged == [], f'Tree not clean after first advance: {unmerged}'

        # Second call: create a fresh merge commit, no patching, no dirty WIP
        wt2 = await git_ops.create_worktree('cascade-regr-2')
        (wt2.path / 'cascade2.py').write_text('y = 2\n')
        await git_ops.commit(wt2.path, 'Add cascade2')
        merge_result2 = await git_ops.merge_to_main(wt2.path, 'cascade-regr-2')
        assert merge_result2.success

        assert merge_result2.merge_commit is not None
        result2 = await git_ops.advance_main(merge_result2.merge_commit)
        if merge_result2.merge_worktree:
            await git_ops.cleanup_merge_worktree(merge_result2.merge_worktree)

        # Must NOT cascade to stash_failed or unmerged_state
        assert result2.result not in ('stash_failed', 'unmerged_state'), (
            f'Cascade failure: second advance returned {result2!r} '
            f'(tree was not cleaned by recovery helper)'
        )
        assert result2.result == 'advanced', (
            f'Unexpected result: {result2!r} (fully controlled path: no CAS injection, '
            f'no mocks, no dirty WIP \u2014 cas_failed indicates an environmental regression)'
        )

    async def test_advance_main_mark_before_update_ref(self, git_repo: Path):
        """main_gate_mark_command fires immediately before the update-ref CAS call."""
        mark_cmd = 'echo mark-test'
        mark_ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
            ),
            git_repo,
        )

        # Create a merge commit to advance
        wt = await mark_ops.create_worktree('mark-test-a')
        (wt.path / 'mark_a.py').write_text('a = 1\n')
        await mark_ops.commit(wt.path, 'Add mark_a')
        merge_result = await mark_ops.merge_to_main(wt.path, 'mark-test-a')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await mark_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'advanced'

        # Find the mark call and update-ref call in the recorded sequence
        mark_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd == ['sh', '-c', mark_cmd]
        ]
        update_ref_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd[:2] == ['git', 'update-ref'] and 'refs/heads/main' in cmd
        ]
        assert len(mark_indices) >= 1, f'No mark call recorded; calls: {[c for c, _ in recorded]}'
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'

        # The last mark before update-ref must be immediately adjacent (no other
        # advance-related command between them)
        mark_idx = mark_indices[-1]
        update_ref_idx = update_ref_indices[-1]
        assert mark_idx < update_ref_idx, (
            f'mark (idx={mark_idx}) must precede update-ref (idx={update_ref_idx})'
        )
        # Specifically: mark is at exactly update_ref_idx - 1
        assert mark_idx == update_ref_idx - 1, (
            f'mark must be IMMEDIATELY before update-ref; '
            f'mark_idx={mark_idx}, update_ref_idx={update_ref_idx}, '
            f'intervening: {[c for c, _ in recorded[mark_idx+1:update_ref_idx]]}'
        )
        # Mark runs with cwd=project_root
        assert recorded[mark_idx][1] == mark_ops.project_root

    async def test_advance_main_no_mark_when_unset(self, git_ops: GitOps):
        """With default git_config (main_gate_mark_command=None), no sh -c call is recorded."""
        wt = await git_ops.create_worktree('no-mark-test')
        (wt.path / 'no_mark.py').write_text('x = 0\n')
        await git_ops.commit(wt.path, 'Add no_mark')
        merge_result = await git_ops.merge_to_main(wt.path, 'no-mark-test')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await git_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'advanced'
        # No shell invocation via sh -c
        assert not any(c[:2] == ['sh', '-c'] for c in recorded), (
            f'Unexpected sh -c call with feature off; recorded: {recorded}'
        )

    async def test_advance_main_mark_runs_per_attempt(self, git_repo: Path):
        """mark command fires once per advance_main invocation (re-runs each attempt)."""
        mark_cmd = 'echo mark-per-attempt'
        mark_ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
            ),
            git_repo,
        )

        # First merge + advance
        wt1 = await mark_ops.create_worktree('mark-attempt-1')
        (wt1.path / 'attempt1.py').write_text('a = 1\n')
        await mark_ops.commit(wt1.path, 'Add attempt1')
        merge1 = await mark_ops.merge_to_main(wt1.path, 'mark-attempt-1')
        assert merge1.success and merge1.merge_commit is not None

        original_run = _run
        all_recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            all_recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result1 = await mark_ops.advance_main(merge1.merge_commit)
        if merge1.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge1.merge_worktree)
        assert result1.result == 'advanced'

        # Count marks from first advance
        marks_first = sum(1 for c in all_recorded if c == ['sh', '-c', mark_cmd])

        all_recorded.clear()

        # Second merge + advance
        wt2 = await mark_ops.create_worktree('mark-attempt-2')
        (wt2.path / 'attempt2.py').write_text('b = 2\n')
        await mark_ops.commit(wt2.path, 'Add attempt2')
        merge2 = await mark_ops.merge_to_main(wt2.path, 'mark-attempt-2')
        assert merge2.success and merge2.merge_commit is not None

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result2 = await mark_ops.advance_main(merge2.merge_commit)
        if merge2.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge2.merge_worktree)
        assert result2.result == 'advanced'

        marks_second = sum(1 for c in all_recorded if c == ['sh', '-c', mark_cmd])

        # Each invocation emits exactly one mark call
        assert marks_first == 1, f'Expected 1 mark in first advance, got {marks_first}'
        assert marks_second == 1, f'Expected 1 mark in second advance, got {marks_second}'

    async def test_advance_main_unmarks_on_cas_failure(self, git_repo: Path):
        """main_gate_unmark_command fires after a failed update-ref, clearing the sentinel.

        Setup:
        - GitOps with both mark and unmark commands set.
        - Patch _run: returns (1,'','CAS mismatch') for update-ref, delegates
          everything else to the real _run so merge setup runs normally.
        - After advance_main, assert:
          (1) result == 'cas_failed'
          (2) mark call occurred BEFORE the failed update-ref
          (3) unmark call occurred AFTER the failed update-ref (no lingering mark)
        """
        mark_cmd = 'echo mark-unmark'
        unmark_cmd = 'echo unmark-cleanup'
        mark_ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
                main_gate_unmark_command=unmark_cmd,
            ),
            git_repo,
        )

        # Create a merge commit
        wt = await mark_ops.create_worktree('unmark-cas-fail')
        (wt.path / 'unmark_test.py').write_text('u = 1\n')
        await mark_ops.commit(wt.path, 'Add unmark_test')
        merge_result = await mark_ops.merge_to_main(wt.path, 'unmark-cas-fail')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            # Fail on update-ref to simulate CAS mismatch
            if cmd[:2] == ['git', 'update-ref']:
                recorded.append((list(cmd), cwd))
                return (1, '', 'CAS mismatch: refs/heads/main has been updated')
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await mark_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'cas_failed', f'Expected cas_failed, got {result!r}'

        commands = [cmd for cmd, _ in recorded]
        mark_indices = [i for i, c in enumerate(commands) if c == ['sh', '-c', mark_cmd]]
        unmark_indices = [i for i, c in enumerate(commands) if c == ['sh', '-c', unmark_cmd]]
        update_ref_indices = [
            i for i, c in enumerate(commands)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        ]

        assert len(mark_indices) >= 1, f'No mark call; commands: {commands}'
        assert len(unmark_indices) >= 1, f'No unmark call; commands: {commands}'
        assert len(update_ref_indices) >= 1, f'No update-ref call; commands: {commands}'

        mark_idx = mark_indices[-1]
        unmark_idx = unmark_indices[-1]
        update_ref_idx = update_ref_indices[-1]

        assert mark_idx < update_ref_idx, (
            f'mark (idx={mark_idx}) must precede failed update-ref (idx={update_ref_idx})'
        )
        assert unmark_idx > update_ref_idx, (
            f'unmark (idx={unmark_idx}) must come AFTER failed update-ref (idx={update_ref_idx}); '
            f'commands: {commands}'
        )

    async def test_advance_main_no_unmark_on_success(self, git_repo: Path):
        """unmark command is NOT invoked when update-ref succeeds.

        With both mark and unmark configured, a successful advance must fire
        mark (before update-ref) but must NOT fire unmark — that is failure
        cleanup only.  A regression that accidentally called unmark on success
        would clear a sentinel the hook should have consumed, or re-clear it
        after it was already consumed by the reference-transaction hook.
        """
        mark_cmd = 'echo mark-success-path'
        unmark_cmd = 'echo unmark-should-not-fire'
        mark_ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
                main_gate_unmark_command=unmark_cmd,
            ),
            git_repo,
        )

        wt = await mark_ops.create_worktree('no-unmark-success')
        (wt.path / 'success_test.py').write_text('s = 1\n')
        await mark_ops.commit(wt.path, 'Add success_test')
        merge_result = await mark_ops.merge_to_main(wt.path, 'no-unmark-success')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await mark_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'advanced', f'Expected advanced, got {result!r}'

        commands = [cmd for cmd, _ in recorded]
        # mark must have fired on the success path
        assert any(c == ['sh', '-c', mark_cmd] for c in commands), (
            f'No mark call recorded on success path; commands: {commands}'
        )
        # unmark must NOT have fired — it is failure cleanup only
        assert not any(c == ['sh', '-c', unmark_cmd] for c in commands), (
            f'Unexpected unmark call on success path; commands: {commands}'
        )

    async def test_advance_main_mark_failure_still_advances(self, git_repo: Path):
        """A non-zero mark command is best-effort: advance_main continues to
        update-ref and returns 'advanced' even when the mark exits non-zero.

        Prevents regressions where a logged WARNING becomes an early abort —
        the exact failure mode this task was written to prevent (bricking the
        merge queue because the sentinel write failed).
        """
        mark_ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command='exit 1',  # always fails non-zero
            ),
            git_repo,
        )

        wt = await mark_ops.create_worktree('mark-fail-advance')
        (wt.path / 'mark_fail.py').write_text('f = 1\n')
        await mark_ops.commit(wt.path, 'Add mark_fail')
        merge_result = await mark_ops.merge_to_main(wt.path, 'mark-fail-advance')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await mark_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await mark_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        # A failed mark must not abort the advance
        assert result.result == 'advanced', (
            f'Mark failure must not abort advance_main; got {result!r}'
        )
        # update-ref was still called despite the failed mark
        assert any(
            c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
            for c in recorded
        ), f'update-ref not called after failed mark; commands: {recorded}'

    async def test_preexisting_user_stash_survives_advance(self, git_ops: GitOps):
        """A pre-existing human stash entry survives a full merge+advance untouched.

        The merge worker parks its own WIP on MERGE_PARK_REF, never the
        shared refs/stash stack — a human's stash@{0} (created before the
        worker ever runs) must be byte-identical before and after.
        """
        # Establish a second tracked file on main so the "human" stash and
        # the "worker" WIP below can dirty two independent tracked files.
        (git_ops.project_root / 'human_target.py').write_text('human = False\n')
        await _run(['git', 'add', 'human_target.py'], cwd=git_ops.project_root)
        await _run(
            ['git', 'commit', '-m', 'Add human_target.py'], cwd=git_ops.project_root,
        )

        # Human stashes a change to human_target.py on the SHARED stash stack.
        (git_ops.project_root / 'human_target.py').write_text('human = True\n')
        await _run(['git', 'stash', 'push', '-m', 'human'], cwd=git_ops.project_root)
        _, stash_before, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_before.strip(), 'expected the human stash entry to exist'

        # The merge worker now dirties a DIFFERENT, non-overlapping tracked
        # file (README.md) — this is the WIP the worker will park.
        (git_ops.project_root / 'README.md').write_text('# worker WIP\n')

        result = await self._merge_and_advance(
            git_ops, 'human-stash-survives', 'disjoint_merge_file.py', 'merged = True\n',
        )
        assert result.result == 'advanced'

        # Merged file landed on main
        assert (git_ops.project_root / 'disjoint_merge_file.py').exists()

        # Worker WIP restored
        assert '# worker WIP' in (git_ops.project_root / 'README.md').read_text()

        # The human's stash entry is byte-identical before/after — the
        # worker never touched the shared stack.
        _, stash_after, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_after.strip() == stash_before.strip(), (
            'pre-existing human stash entry must survive the merge worker untouched'
        )

    async def test_overlapping_advances_never_contend_for_the_park_ref(self, git_ops: GitOps):
        """Two in-process advances over a dirty main checkout run one after the other.

        The merge worker has two main writers (the verifier's CAS and a
        docs-lane landing, task 10996).  Overlapping them must not make the
        second find the first's MERGE_PARK_REF ('stash_failed', which halts the
        queue) or its index.lock ('park_lock_contended').
        """
        merges = []
        for branch, filename in (('overlap-a', 'overlap_a.py'), ('overlap-b', 'overlap_b.py')):
            worktree_info = await git_ops.create_worktree(branch)
            (worktree_info.path / filename).write_text('x = 1\n')
            await git_ops.commit(worktree_info.path, f'Add {filename}')
            merged = await git_ops.merge_to_main(worktree_info.path, branch)
            assert merged.success and merged.merge_commit is not None
            merges.append(merged.merge_commit)
        wip_content = '# overlapping WIP\n'
        (git_ops.project_root / 'README.md').write_text(wip_content)

        outcomes = await asyncio.gather(*(git_ops.advance_main(sha) for sha in merges))

        results = [outcome.result for outcome in outcomes]
        assert results[0] == 'advanced'
        assert not {'stash_failed', 'park_lock_contended'} & set(results), results
        assert (git_ops.project_root / 'README.md').read_text() == wip_content
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF], cwd=git_ops.project_root,
        )
        assert rc != 0, 'MERGE_PARK_REF must not outlive the advances'

    async def test_worker_wip_roundtrips_via_private_ref(self, git_ops: GitOps):
        """Worker WIP round-trips exactly via MERGE_PARK_REF, cleaned up afterward."""
        wip_content = '# exact roundtrip content\n'
        (git_ops.project_root / 'README.md').write_text(wip_content)

        result = await self._merge_and_advance(
            git_ops, 'wip-roundtrip', 'roundtrip_file.py', 'roundtrip = True\n',
        )
        assert result.result == 'advanced'

        # WIP content restored EXACTLY
        assert (git_ops.project_root / 'README.md').read_text() == wip_content

        # MERGE_PARK_REF is gone after a successful round-trip
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', 'refs/dark-factory/merge-park'],
            cwd=git_ops.project_root,
        )
        assert rc != 0, 'expected refs/dark-factory/merge-park to be absent after advance'

        # The shared stash stack was never touched
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''

    async def test_advance_stale_merge_park_ref_halts_without_overwrite(
        self, git_ops: GitOps,
    ):
        """A stale MERGE_PARK_REF halts advance_main ('stash_failed') without being overwritten."""
        _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_ops.project_root)
        head_sha = head_sha.strip()

        # Pre-create the private ref at a KNOWN sha (simulating a stale
        # crash-leftover ref from a prior, unrecovered park).
        await _run(
            ['git', 'update-ref', 'refs/dark-factory/merge-park', head_sha],
            cwd=git_ops.project_root,
        )

        _, main_before, _ = await _run(['git', 'rev-parse', 'main'], cwd=git_ops.project_root)

        # Create a valid merge commit that could be advanced.
        wt = await git_ops.create_worktree('stale-park-halt')
        (wt.path / 'stale_park.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add stale_park')
        merge_result = await git_ops.merge_to_main(wt.path, 'stale-park-halt')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty a tracked file so the working-tree protection block (and
        # thus the park attempt) is armed.
        (git_ops.project_root / 'README.md').write_text('# WIP racing a stale park ref\n')

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'stash_failed'

        # The stale ref must be UNCHANGED — never overwritten.
        _, ref_after, _ = await _run(
            ['git', 'rev-parse', 'refs/dark-factory/merge-park'], cwd=git_ops.project_root,
        )
        assert ref_after.strip() == head_sha, 'stale merge-park ref must never be overwritten'

        # Main ref must NOT have moved.
        _, main_after, _ = await _run(['git', 'rev-parse', 'main'], cwd=git_ops.project_root)
        assert main_before.strip() == main_after.strip()

    async def test_stash_failed_captures_dirty_tracked_files(self, git_ops: GitOps):
        """When park fails (MergeParkError from a sabotaged `git stash create`),
        advance_main returns 'stash_failed' AND records the dirty TRACKED
        file(s) on the git_ops._last_stash_dirty_files side channel — so
        _map_advance_failure can name them in the halt escalation (task 2758).

        Mirrors the established _last_overlap_files side-channel pattern.
        RED: the attribute is never set today, so the equality check errors.
        """
        worktree_info = await git_ops.create_worktree('stash-fail-capture')
        (worktree_info.path / 'stash_fail_capture.py').write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, 'Add file')
        merge_result = await git_ops.merge_to_main(worktree_info.path, 'stash-fail-capture')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty a TRACKED file so the park attempt is armed.
        (git_ops.project_root / 'README.md').write_text('# dirty tracked edit\n')

        from unittest.mock import patch

        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:3] == ['git', 'stash', 'create']:
                return (1, '', 'fatal: cannot stash changes')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(merge_result.merge_commit)

        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'stash_failed'
        assert git_ops._last_stash_dirty_files == ['README.md'], (
            f'expected the dirty tracked file captured on the side channel, got '
            f'{getattr(git_ops, "_last_stash_dirty_files", "<unset>")!r}'
        )

    async def test_stash_failed_contention_captures_dirty_tracked_files(self, git_ops: GitOps):
        """The MergeParkContentionError park-failure path (a stale
        MERGE_PARK_REF) also records the dirty TRACKED file(s) on the
        git_ops._last_stash_dirty_files side channel (task 2758).

        RED: the attribute is never set today, so the equality check errors.
        """
        _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_ops.project_root)
        head_sha = head_sha.strip()

        # Pre-create the stale private ref (crash-leftover) → forces contention.
        await _run(
            ['git', 'update-ref', 'refs/dark-factory/merge-park', head_sha],
            cwd=git_ops.project_root,
        )

        wt = await git_ops.create_worktree('stale-park-capture')
        (wt.path / 'stale_park_capture.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add stale_park_capture')
        merge_result = await git_ops.merge_to_main(wt.path, 'stale-park-capture')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        # Dirty a tracked file to arm the park attempt.
        (git_ops.project_root / 'README.md').write_text('# WIP racing a stale park ref\n')

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'stash_failed'
        assert git_ops._last_stash_dirty_files == ['README.md'], (
            f'expected the dirty tracked file captured on the side channel, got '
            f'{getattr(git_ops, "_last_stash_dirty_files", "<unset>")!r}'
        )


@pytest.mark.asyncio
class TestAdvanceMainConflictMarkerGate:
    """advance_main must refuse a merge commit whose tree carries unresolved
    conflict markers (esc-2128-8 Layer-2 pre-merge backstop) — the last
    checkpoint before a marker-carrying tree reaches main via update-ref.
    """

    async def test_advance_main_rejects_tree_with_conflict_markers(
        self, git_ops: GitOps,
    ):
        """A merge commit whose tree contains a column-0 marker file is
        refused with result == 'conflict_markers' and main does not move."""
        wt = await git_ops.create_worktree('marker-gate-advance')
        open_marker = '<' * 7
        mid_marker = '=' * 7
        close_marker = '>' * 7
        (wt.path / 'marked.py').write_text(
            f'{open_marker} HEAD\nours = 1\n{mid_marker}\ntheirs = 2\n{close_marker} branch\n',
        )
        await git_ops.commit(wt.path, 'Add file with conflict markers')
        merge_result = await git_ops.merge_to_main(wt.path, 'marker-gate-advance')
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        result = await git_ops.advance_main(merge_result.merge_commit)
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'conflict_markers', (
            f"Expected result='conflict_markers' for a marker-carrying tree, got {result!r}"
        )

        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip(), (
            'main must NOT advance when the merge tree carries conflict markers'
        )

    async def test_advance_main_still_advances_clean_merge(
        self, git_ops: GitOps,
    ):
        """Companion case: a clean merge commit (no markers) still advances normally."""
        wt = await git_ops.create_worktree('marker-gate-clean-advance')
        (wt.path / 'clean.py').write_text('x = 1\n')
        await git_ops.commit(wt.path, 'Add clean file')
        merge_result = await git_ops.merge_to_main(wt.path, 'marker-gate-clean-advance')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        result = await git_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'advanced', (
            f'Expected a clean merge to still advance, got {result!r}'
        )

    async def test_advance_main_no_longer_blocks_on_task_dir(
        self, git_ops: GitOps,
    ):
        """W11 ι retires the _assert_no_task_dir tripwire: contamination
        prevention is now structural (task metadata lives outside the
        worktree entirely, see TaskArtifacts.meta_root_for), not guard-
        defended.  A merge commit whose tree carries a `.task/` entry —
        forced in via RAW git, deliberately bypassing GitOps.commit() so no
        filtering participates — must still advance normally instead of
        being refused with result == 'contaminated'.
        """
        wt = await git_ops.create_worktree('task-dir-no-longer-blocks')
        lane = wt.path

        # Force a `.task/` entry into the branch tree with RAW git.  Pin the
        # repo's excludes file to an empty one first: without it `git add -A`
        # honours the host user's global excludes (~/.config/git/ignore), and a
        # host that ignores `.task/` there would silently skip the hostile add.
        await _run(
            ['git', 'config', 'core.excludesFile', '/dev/null'], cwd=lane,
        )
        task_dir = lane / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'plan.json').write_text('{}')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'hostile add -A carrying .task/'], cwd=lane)

        # Guard the RED premise: the file really did land in the branch tip
        # tree (post-θ, nothing scrubs it — this must hold before AND after
        # this task removes the gate).
        rc, out, _ = await _run(
            ['git', 'ls-tree', '-r', '--name-only', 'HEAD'], cwd=lane,
        )
        assert rc == 0
        assert '.task/plan.json' in out, (
            f'.task/plan.json must be present in the branch tip tree for '
            f'this test to exercise the gate; tree: {out!r}'
        )

        merge_result = await git_ops.merge_to_main(lane, 'task-dir-no-longer-blocks')
        assert merge_result.success
        assert merge_result.merge_commit is not None

        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        result = await git_ops.advance_main(merge_result.merge_commit)
        if merge_result.merge_worktree:
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'advanced', (
            f"Expected 'advanced' now that _assert_no_task_dir is retired, "
            f"got {result!r}"
        )

        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() != main_after.strip(), (
            'main must advance past the .task/-carrying merge commit'
        )


@pytest.mark.asyncio
class TestUnmergedDetection:
    """Tests for the _detect_unmerged_paths helper."""

    async def test_detect_unmerged_paths_empty_on_clean_tree(self, git_ops: GitOps):
        """On a freshly-initialized repo with no conflicts, helper returns []."""
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert unmerged == []

    async def test_detect_unmerged_paths_returns_uu_files(self, git_ops: GitOps):
        """After a conflicting merge, helper returns paths containing the conflicted file."""
        # Create a divergent branch with a conflicting change to README.md
        await _run(
            ['git', 'checkout', '-b', 'conflict-b'],
            cwd=git_ops.project_root,
        )
        (git_ops.project_root / 'README.md').write_text('# From B\n')
        await _run(['git', 'add', 'README.md'], cwd=git_ops.project_root)
        await _run(
            ['git', 'commit', '-m', 'change README on B'],
            cwd=git_ops.project_root,
        )

        # Go back to main and make a divergent change
        await _run(['git', 'checkout', 'main'], cwd=git_ops.project_root)
        (git_ops.project_root / 'README.md').write_text('# From Main\n')
        await _run(['git', 'add', 'README.md'], cwd=git_ops.project_root)
        await _run(
            ['git', 'commit', '-m', 'change README on main'],
            cwd=git_ops.project_root,
        )

        # Trigger a conflicting merge — leaves UU markers in index/worktree
        rc, _, _ = await _run(
            ['git', 'merge', 'conflict-b'],
            cwd=git_ops.project_root,
        )
        assert rc != 0  # Must have conflicted

        # Now test the helper
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert 'README.md' in unmerged
        assert len(unmerged) >= 1

    async def test_inject_uu_state_helper_creates_unmerged_entries(
        self, git_ops: GitOps,
    ):
        """_inject_uu_state creates detectable UU index entries for the given path."""
        await _inject_uu_state(git_ops.project_root, 'helper_probe.py')
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert 'helper_probe.py' in unmerged, (
            f'Expected helper_probe.py in unmerged paths, got: {unmerged}'
        )

    async def test_inject_uu_state_raises_on_non_git_cwd(
        self, tmp_path: Path,
    ):
        """_inject_uu_state refuses a cwd that is not a git repository root.

        This expectation used to be ``pytest.raises(CalledProcessError)``, on
        the premise that "git fails in a non-git directory".  That premise was
        CONDITIONAL, and the condition was invisible: it holds only while
        pytest's basetemp is not itself nested inside a git repo.  Under a
        basetemp inside a live task worktree the bare ``tmp_path`` below IS
        inside a repo, git's upward walk resolves it, the injection SUCCEEDS,
        and the test then reports a puzzling "DID NOT RAISE" — long after the
        blobs have already landed in the victim's object store (esc-3072-3).

        ``NonIsolatedGitRepoError`` holds unconditionally, because the guard
        decides from the filesystem shape of *cwd* alone rather than from
        whatever git happens to find above it.  It is also unambiguous: a bare
        ``CalledProcessError`` can arise from any incidental git failure,
        whereas this type proves the isolation guard specifically fired.
        """
        with pytest.raises(NonIsolatedGitRepoError):
            await _inject_uu_state(tmp_path, 'foo.py')

    async def test_inject_uu_state_cannot_mutate_an_enclosing_repo(
        self, tmp_path: Path,
    ):
        """esc-3072-3 regression: a nested non-repo cwd must not reach its parent.

        Reconstructs the incident layout — a live task worktree with a pytest
        basetemp nested inside it (``.worktrees/3072/.pytest-tmp/``).  git's
        repository discovery walks UP, so ``_inject_uu_state`` handed that bare
        nested directory resolved the enclosing worktree and injected stages
        1/2/3 into a REAL task's index, leaving ``UU foo.py`` behind.

        Both halves are asserted, and the second is the load-bearing one.
        "The helper raised" is exactly what
        ``test_inject_uu_state_raises_on_non_git_cwd`` already claimed, and it
        did not prevent the incident: ``git hash-object -w`` writes its blobs
        BEFORE ``git update-index`` runs, so the corruption was complete before
        ``pytest.raises`` could report anything.  The property that actually
        matters — and the only assertion that would have caught this — is that
        no bytes reached the enclosing repo at all.
        """
        # Sentinel standing in for the live task worktree that was corrupted.
        sentinel = tmp_path / 'live-worktree'
        sentinel.mkdir()
        seed_repo(sentinel)

        # Stand-in for a pytest basetemp nested INSIDE that worktree.
        nested = sentinel / '.pytest-tmp' / 'test_x0'
        nested.mkdir(parents=True)

        # Pre-compute the three payload blob shas WITHOUT -w, so this probe
        # cannot itself write the very objects it is about to look for.
        payload_shas: list[str] = []
        for content in ('version base\n', 'version ours\n', 'version theirs\n'):
            rc, out, err = await _run(
                ['git', 'hash-object', '--stdin'], cwd=sentinel, input_text=content,
            )
            assert rc == 0, f'sha probe failed: {err}'
            payload_shas.append(out.strip())

        # Baseline: the untracked .pytest-tmp/ is expected to show up here, so
        # compare before/after rather than asserting a bare-clean tree.
        rc, status_before, err = await _run(
            ['git', 'status', '--porcelain'], cwd=sentinel,
        )
        assert rc == 0, err

        with pytest.raises(NonIsolatedGitRepoError):
            await _inject_uu_state(nested, 'foo.py')

        rc, unmerged, err = await _run(['git', 'ls-files', '-u'], cwd=sentinel)
        assert rc == 0, err
        assert unmerged.strip() == '', (
            f'esc-3072-3 recurrence: unmerged entries injected into the '
            f'enclosing repo: {unmerged!r}'
        )

        rc, status_after, err = await _run(
            ['git', 'status', '--porcelain'], cwd=sentinel,
        )
        assert rc == 0, err
        assert status_after == status_before, (
            f'enclosing repo state changed: {status_before!r} -> {status_after!r}'
        )

        assert not (sentinel / 'foo.py').exists(), (
            'the injected path materialised in the enclosing worktree'
        )

        for sha in payload_shas:
            rc, _, _ = await _run(['git', 'cat-file', '-e', sha], cwd=sentinel)
            assert rc != 0, (
                f'payload blob {sha} leaked into the enclosing object store — '
                f'a guard that only makes git fail mid-sequence is not enough; '
                f'the refusal must happen before the first subprocess'
            )


@pytest.mark.asyncio
class TestMergeParkRef:
    """Tests for the _park_wip_on_private_ref helper (task 2556).

    Parks pre-advance WIP on a private ref (refs/dark-factory/merge-park)
    the merge worker exclusively owns, never the shared stash stack — see
    MERGE_PARK_REF's docstring in git_ops.py.
    """

    async def test_park_wip_on_private_ref_uses_private_ref_not_stack(
        self, git_ops: GitOps,
    ):
        """_park_wip_on_private_ref parks WIP on the private ref, not refs/stash."""
        # Dirty a TRACKED file with known WIP content.
        wip_content = '# WIP parked via private ref\n'
        (git_ops.project_root / 'README.md').write_text(wip_content)

        await git_ops._park_wip_on_private_ref('lbl')

        # (1) The private ref was created.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', 'refs/dark-factory/merge-park'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, 'expected refs/dark-factory/merge-park to resolve after park'

        # (2) The parked commit's tree carries the WIP content.
        _, shown, _ = await _run(
            ['git', 'show', 'refs/dark-factory/merge-park:README.md'],
            cwd=git_ops.project_root,
        )
        assert shown.strip() == wip_content.strip()

        # (3) The shared stash stack was NOT touched.
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''

        # (4) The working tree is clean at HEAD after park (WIP moved off tree).
        _, unstaged, _ = await _run(
            ['git', 'diff', '--name-only'], cwd=git_ops.project_root,
        )
        _, staged, _ = await _run(
            ['git', 'diff', '--name-only', '--cached'], cwd=git_ops.project_root,
        )
        assert not unstaged.strip(), f'expected clean working tree, unstaged: {unstaged}'
        assert not staged.strip(), f'expected clean working tree, staged: {staged}'

    async def test_park_wip_stale_ref_raises_and_does_not_overwrite(
        self, git_ops: GitOps,
    ):
        """A pre-existing merge-park ref is never overwritten — raises instead."""
        _, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=git_ops.project_root,
        )
        head_sha = head_sha.strip()

        # Pre-create the private ref at a KNOWN sha (simulating a stale
        # crash-leftover ref from a prior, unrecovered park).
        await _run(
            ['git', 'update-ref', 'refs/dark-factory/merge-park', head_sha],
            cwd=git_ops.project_root,
        )

        # Dirty a tracked file so there is WIP to (attempt to) park.
        (git_ops.project_root / 'README.md').write_text('# WIP racing a stale ref\n')

        with pytest.raises(MergeParkContentionError):
            await git_ops._park_wip_on_private_ref('lbl')

        # The ref must be UNCHANGED — never overwritten.
        _, ref_after, _ = await _run(
            ['git', 'rev-parse', 'refs/dark-factory/merge-park'], cwd=git_ops.project_root,
        )
        assert ref_after.strip() == head_sha, (
            'stale merge-park ref must never be overwritten'
        )

        # The shared stash stack must still be untouched.
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''

    async def test_park_wip_update_ref_race_raises_contention(
        self, git_ops: GitOps,
    ):
        """The atomic create-only update-ref backstop raises when it loses a race.

        Distinct from test_park_wip_stale_ref_raises_and_does_not_overwrite
        above (which exercises the rev-parse pre-check guard): here the
        rev-parse pre-check reports MERGE_PARK_REF absent, but the
        create-only ``update-ref MERGE_PARK_REF <sha> 0…0`` still fails —
        simulating the ref appearing in the TOCTOU window between the two
        calls. This pins the belt-and-braces backstop itself, not just the
        primary guard.
        """
        (git_ops.project_root / 'README.md').write_text('# WIP racing update-ref\n')

        original_run = _run

        async def mock_run(cmd, cwd=None):
            if cmd[:5] == ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF]:
                return (1, '', '')
            if (
                cmd[:2] == ['git', 'update-ref']
                and len(cmd) == 5
                and cmd[2] == MERGE_PARK_REF
                and cmd[4] == '0' * 40
            ):
                return (128, '', "fatal: cannot lock ref 'refs/dark-factory/merge-park'")
            return await original_run(cmd, cwd=cwd)

        with (
            patch('orchestrator.git_ops._run', side_effect=mock_run),
            pytest.raises(MergeParkContentionError, match='appeared concurrently'),
        ):
            await git_ops._park_wip_on_private_ref('lbl')

        # The failed create-only update-ref must not leave a ref behind.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc != 0, 'ref must not exist after a failed create-only update-ref'

        # The shared stash stack must still be untouched.
        _, stash_list, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_list.strip() == ''


@pytest.mark.asyncio
class TestSafeStashPopWithRecovery:
    """Tests for the _safe_restore_park_with_recovery helper."""

    async def test_safe_stash_pop_success_returns_ok(self, git_ops: GitOps):
        """_safe_restore_park_with_recovery returns (True, None) on a clean apply.

        Dirty file content is restored, MERGE_PARK_REF is deleted, the shared
        stash list stays empty, and no recovery branch is created.
        """
        # Park a dirty tracked file via the private ref (not the shared stack).
        (git_ops.project_root / 'README.md').write_text('# WIP content\n')
        await git_ops._park_wip_on_private_ref('label-1')

        # Verify the private ref was created
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc == 0, 'expected MERGE_PARK_REF to resolve after park'

        # Call the helper — no conflict exists, should succeed
        ok, recovery = await git_ops._safe_restore_park_with_recovery('label-1')

        assert ok is True
        assert recovery is None

        # Dirty file content must be restored
        assert '# WIP content' in (git_ops.project_root / 'README.md').read_text()

        # No recovery branch was created
        _, branches, _ = await _run(['git', 'branch'], cwd=git_ops.project_root)
        assert 'wip/recovery' not in branches

        # MERGE_PARK_REF must be deleted after a clean restore
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc != 0, 'expected MERGE_PARK_REF to be deleted after successful restore'

        # The shared stash stack was never touched
        _, stash_after, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_after.strip() == ''

    async def test_safe_stash_pop_conflict_creates_recovery_branch(
        self, git_ops: GitOps,
    ):
        """_safe_restore_park_with_recovery returns (False, branch) and cleans up on conflict.

        The recovery branch points at the parked commit's tree, MERGE_PARK_REF
        is deleted, the shared stash list stays empty, and project_root has no
        leftover unmerged paths afterward.
        """
        # Write WIP content to README.md and park it via the private ref.
        (git_ops.project_root / 'README.md').write_text('# WIP content for conflict\n')
        await git_ops._park_wip_on_private_ref('label-2')

        # Capture the parked commit's tree before the apply attempt (to verify
        # the recovery branch later).
        _, parked_tree, _ = await _run(
            ['git', 'rev-parse', f'{MERGE_PARK_REF}^{{tree}}'], cwd=git_ops.project_root,
        )

        # Commit a DIFFERENT version of README.md on main so stash apply will
        # conflict.  Three-way merge scenario:
        #   base (parked commit's parent) : '# Test\n'
        #   ours (HEAD)                   : '# Main version…\n'
        #   theirs (parked commit)        : '# WIP content for conflict\n'
        (git_ops.project_root / 'README.md').write_text('# Main version — conflicts with WIP\n')
        await _run(['git', 'add', 'README.md'], cwd=git_ops.project_root)
        await _run(
            ['git', 'commit', '-m', 'Commit conflicting README'],
            cwd=git_ops.project_root,
        )

        # Call the helper — git stash apply will conflict (real git conflict)
        ok, recovery = await git_ops._safe_restore_park_with_recovery('label-2')

        assert ok is False
        assert recovery is not None
        assert recovery.startswith('wip/recovery-label-2-'), (
            f'Recovery branch name should start with wip/recovery-label-2-, got {recovery!r}'
        )

        # Recovery branch tree must match the parked commit's tree
        _, branch_tree, _ = await _run(
            ['git', 'rev-parse', f'{recovery}^{{tree}}'], cwd=git_ops.project_root,
        )
        assert parked_tree.strip() == branch_tree.strip(), (
            'Recovery branch tree must equal the parked commit tree'
        )

        # MERGE_PARK_REF must be deleted (WIP now reachable via the recovery branch)
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc != 0, 'expected MERGE_PARK_REF to be deleted after recovery'

        # The shared stash stack was never touched
        _, stash_after, _ = await _run(
            ['git', 'stash', 'list'], cwd=git_ops.project_root,
        )
        assert stash_after.strip() == ''

        # No unmerged paths remain in project_root
        unmerged = await git_ops._detect_unmerged_paths(git_ops.project_root)
        assert unmerged == [], f'Expected no unmerged paths after recovery, got: {unmerged}'


@pytest.mark.asyncio
class TestAssertNoConflictMarkers:
    """Unit tests for the _assert_no_conflict_markers Layer-2 pre-merge gate
    helper (esc-2128-8 defense-in-depth backstop for advance_main).

    Marker tokens are built via runtime concatenation ('<' * 7, etc.) rather
    than literal repeated characters, so this test file's own committed
    source never carries a literal column-0 marker sequence that could trip
    the very gate under test when this branch is merged.
    """

    async def test_raises_on_column_zero_conflict_markers(self, git_repo: Path):
        """A tracked file whose content carries real (column-0) conflict
        markers must be rejected, naming the offending file."""
        open_marker = '<' * 7
        mid_marker = '=' * 7
        close_marker = '>' * 7
        conflicted_path = 'marked.py'
        (git_repo / conflicted_path).write_text(
            f'{open_marker} HEAD\nours = 1\n{mid_marker}\ntheirs = 2\n{close_marker} branch\n',
        )
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'introduce marker file'], cwd=git_repo)
        _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        sha = sha.strip()

        with pytest.raises(RuntimeError) as excinfo:
            await _assert_no_conflict_markers(sha, git_repo, 'test')

        msg = str(excinfo.value)
        assert conflicted_path in msg
        # `git grep <tree> -- <pathspec>` prefixes each hit with
        # `<resolved-sha>:` — the helper strips it via
        # `line.partition(':')[2]`. A bare substring check would still pass
        # even if that stripping regressed (e.g. `git grep`'s resolved sha
        # followed by ':marked.py' is also a substring match on
        # 'marked.py'), so assert the sha-prefix is actually gone too.
        assert f':{conflicted_path}' not in msg, (
            f'expected the resolved-sha prefix to be stripped from the '
            f'reported path, but found a ":{conflicted_path}" suffix — the '
            f'sha-prefix stripping regressed: {msg!r}'
        )

    async def test_does_not_raise_on_clean_commit(self, git_repo: Path):
        (git_repo / 'clean.py').write_text('x = 1\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'clean file'], cwd=git_repo)
        _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        sha = sha.strip()

        await _assert_no_conflict_markers(sha, git_repo, 'test')  # must not raise

    async def test_does_not_raise_on_bare_equals_separator(self, git_repo: Path):
        """A bare column-0 '=======' line (e.g. a reStructuredText/Markdown
        heading underline) must NOT be treated as a conflict marker — only
        the unambiguous opening/closing brackets are unambiguous enough to
        gate on."""
        mid_marker = '=' * 7
        (git_repo / 'heading.rst').write_text(f'Title\n{mid_marker}\n\nBody text.\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'rst heading'], cwd=git_repo)
        _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        sha = sha.strip()

        await _assert_no_conflict_markers(sha, git_repo, 'test')  # must not raise

    async def test_does_not_raise_on_indented_marker_like_text(self, git_repo: Path):
        """Marker-like text that is NOT anchored at column 0 (e.g. a string
        literal inside a fixture/doc file) must not false-positive."""
        open_marker = '<' * 7
        close_marker = '>' * 7
        (git_repo / 'doc.py').write_text(
            f'    example = "{open_marker} HEAD"\n    other = "{close_marker} branch"\n',
        )
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'indented marker-like text'], cwd=git_repo)
        _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        sha = sha.strip()

        await _assert_no_conflict_markers(sha, git_repo, 'test')  # must not raise


@pytest.mark.asyncio
class TestPushMain:
    """Best-effort push of local main to <remote>/<main_branch>.

    Lives next to advance_main: each successful CAS advance is mirrored to
    origin so an external clone (humans, CI, mirrors) sees the same history
    the merge worker just produced.
    """

    async def test_push_main_pushes_local_advance(
        self, git_repo_with_remote: tuple[Path, Path],
    ):
        """Happy path: a commit added locally lands on the bare origin."""
        origin, local = git_repo_with_remote
        git_ops = GitOps(GitConfig(push_after_advance=True), local)

        (local / 'local.txt').write_text('local\n')
        await _run(['git', 'add', '-A'], cwd=local)
        await _run(['git', 'commit', '-m', 'local commit'], cwd=local)
        _, local_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=local)

        result = await git_ops.push_main()

        assert result == 'pushed'
        _, origin_sha, _ = await _run(['git', 'rev-parse', 'main'], cwd=origin)
        assert origin_sha == local_sha

    async def test_push_main_noop_when_disabled(
        self, git_repo_with_remote: tuple[Path, Path],
    ):
        """push_after_advance=False short-circuits to 'noop' without contacting origin."""
        origin, local = git_repo_with_remote
        cfg = GitConfig(push_after_advance=False)
        git_ops = GitOps(cfg, local)

        (local / 'local.txt').write_text('local\n')
        await _run(['git', 'add', '-A'], cwd=local)
        await _run(['git', 'commit', '-m', 'local commit'], cwd=local)
        _, origin_sha_before, _ = await _run(['git', 'rev-parse', 'main'], cwd=origin)

        result = await git_ops.push_main()

        assert result == 'noop'
        _, origin_sha_after, _ = await _run(['git', 'rev-parse', 'main'], cwd=origin)
        assert origin_sha_after == origin_sha_before  # origin unchanged

    async def test_push_main_rejected_on_diverged_origin(
        self, git_repo_with_remote: tuple[Path, Path], caplog,
    ):
        """When origin has commits we lack, push must be rejected and NOT forced."""
        origin, local = git_repo_with_remote
        git_ops = GitOps(GitConfig(push_after_advance=True), local)

        # Origin gets a commit we don't have
        await _push_n_commits_to_origin(origin, 1, prefix='diverge')

        # Local diverges with its own commit (without fetching/merging)
        (local / 'local.txt').write_text('local\n')
        await _run(['git', 'add', '-A'], cwd=local)
        await _run(['git', 'commit', '-m', 'local divergent commit'], cwd=local)

        _, origin_sha_before, _ = await _run(['git', 'rev-parse', 'main'], cwd=origin)

        with caplog.at_level(logging.ERROR, logger='orchestrator.git_ops'):
            result = await git_ops.push_main()

        assert result == 'rejected'
        # Origin must be unchanged — no force-push
        _, origin_sha_after, _ = await _run(['git', 'rev-parse', 'main'], cwd=origin)
        assert origin_sha_after == origin_sha_before
        assert any('rejected (non-fast-forward)' in r.message for r in caplog.records)

    async def test_push_main_error_on_unreachable_remote(
        self, tmp_path: Path, caplog,
    ):
        """Unreachable remote returns 'error' — best-effort, never raises."""
        # Local repo with origin pointing at a path that does not exist
        local = tmp_path / 'local'
        local.mkdir()
        await _run(['git', 'init', '-b', 'main'], cwd=local)
        await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=local)
        await _run(['git', 'config', 'user.name', 'Test'], cwd=local)
        (local / 'README.md').write_text('# Test\n')
        await _run(['git', 'add', '-A'], cwd=local)
        await _run(['git', 'commit', '-m', 'Initial commit'], cwd=local)
        await _run(
            ['git', 'remote', 'add', 'origin', str(tmp_path / 'does-not-exist')],
            cwd=local,
        )

        git_ops = GitOps(GitConfig(), local)

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.push_main()

        assert result == 'error'
        assert any('Push of main to origin failed' in r.message for r in caplog.records)


@pytest.mark.asyncio
class TestResolveBranchSha:
    async def test_returns_sha_for_existing_ref(self, git_ops: GitOps):
        """resolve_branch_sha returns the 40-char SHA for a branch that exists.

        Uses create_worktree to materialise a task/resolve-1 branch, then
        asserts the returned SHA matches a direct rev-parse call.
        """
        wt_info = await git_ops.create_worktree('resolve-1')
        # Confirm the branch was created
        assert wt_info is not None

        resolved = await git_ops.resolve_branch_sha('task/resolve-1')

        # Get the expected SHA via _run
        _, expected_sha, _ = await _run(
            ['git', 'rev-parse', 'task/resolve-1'],
            cwd=git_ops.project_root,
        )
        expected_sha = expected_sha.strip()

        assert resolved is not None
        assert resolved == expected_sha
        assert len(resolved) == 40

    async def test_returns_none_for_missing_ref(self, git_ops: GitOps):
        """resolve_branch_sha returns None (not empty string, not an exception)
        when the branch ref does not exist.

        Regression lock: a future refactor must not silently switch to raising
        or returning '' — both would break the harness fallback path.
        """
        result = await git_ops.resolve_branch_sha('task/does-not-exist')
        assert result is None

    @pytest.mark.parametrize(
        'bad_ref',
        [
            'task/does-not-exist',   # simply absent branch
            'not a valid ref',       # contains spaces — syntactically malformed
            '..bad..',               # double-dot traversal form — rejected by git
        ],
    )
    async def test_returns_none_for_bad_refs(self, git_ops: GitOps, bad_ref: str):
        """resolve_branch_sha returns None for any ref git cannot resolve.

        Covers both 'missing' (rc=128 from rev-parse not finding the ref) and
        'malformed' (rc=128 from git rejecting the name) error modes, locking
        in the rc-based fallback contract for the harness fallback path.
        """
        result = await git_ops.resolve_branch_sha(bad_ref)
        assert result is None


@pytest.mark.asyncio
class TestListLocalBranches:
    async def test_fresh_repo_lists_main(self, git_ops: GitOps):
        branches = await git_ops.list_local_branches()

        assert isinstance(branches, frozenset)
        assert 'main' in branches

    async def test_lists_a_created_task_branch_by_its_full_name(
        self, git_ops: GitOps,
    ):
        await git_ops.create_worktree('lb-1')

        branches = await git_ops.list_local_branches()

        assert branches is not None
        assert 'task/lb-1' in branches

    async def test_a_deleted_branch_is_no_longer_listed(self, git_ops: GitOps):
        wt_info = await git_ops.create_worktree('lb-1')
        assert wt_info is not None
        await git_ops.cleanup_worktree(wt_info.path, 'lb-1')

        branches = await git_ops.list_local_branches()

        assert branches is not None
        assert 'task/lb-1' not in branches

    async def test_agrees_with_resolve_branch_sha(self, git_ops: GitOps):
        await git_ops.create_worktree('lb-2')

        branches = await git_ops.list_local_branches()

        assert branches is not None
        for name in branches:
            assert await git_ops.resolve_branch_sha(name) is not None, name
        assert 'task/lb-absent' not in branches
        assert await git_ops.resolve_branch_sha('task/lb-absent') is None

    async def test_returns_none_outside_a_git_repository(
        self, git_config: GitConfig, tmp_path: Path,
    ):
        not_a_repo = tmp_path / 'not-a-repo'
        not_a_repo.mkdir()

        assert await GitOps(git_config, not_a_repo).list_local_branches() is None

    async def test_a_branch_sharing_its_name_with_a_tag_keeps_its_exact_name(
        self, git_ops: GitOps,
    ):
        for cmd in (['git', 'tag', 'dup'], ['git', 'branch', 'dup']):
            rc, _, stderr = await _run(cmd, cwd=git_ops.project_root)
            assert rc == 0, stderr

        branches = await git_ops.list_local_branches()

        assert branches is not None
        assert 'dup' in branches


@pytest.mark.asyncio
class TestFindMergeMarker:
    """Real-git tests for GitOps.find_merge_marker.

    Tests cover the four cases described in the plan:
    (a) branch deleted with a merge marker on main → returns SHA
    (b) branch still exists → returns None (resolve_branch_sha gate)
    (c) branch never existed, no marker → returns None
    (d) substring safety: task/1 query must not match 'Merge task/10 into main'
    """

    async def test_returns_merge_sha_when_branch_deleted_with_marker(
        self, git_ops: GitOps
    ):
        """find_merge_marker returns the merge commit SHA when the branch was
        merged to main and then deleted via cleanup_worktree.

        Real git fixture: create_worktree → commit → merge_to_main → advance_main
        → cleanup_merge_worktree → cleanup_worktree (branch deleted), then assert
        the returned SHA matches the merge commit SHA.
        """
        tid = 'mm-1'
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        result = await git_ops.merge_to_main(wt_info.path, tid)
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None

        adv = await git_ops.advance_main(result.merge_commit)
        assert adv.result == 'advanced'

        await git_ops.cleanup_merge_worktree(result.merge_worktree)
        await git_ops.cleanup_worktree(wt_info.path, tid)

        # Branch is now deleted — find_merge_marker should find the merge commit
        marker_sha = await git_ops.find_merge_marker(f'task/{tid}')

        assert marker_sha is not None
        assert marker_sha == result.merge_commit
        assert len(marker_sha) == 40

    async def test_returns_none_when_branch_still_exists(self, git_ops: GitOps):
        """find_merge_marker returns None when the branch ref still exists,
        even if there happens to be a merge commit matching the pattern.

        resolve_branch_sha gates the git-log search: if the branch is still
        present, is_ancestor is the authoritative check.
        """
        tid = 'still-here'
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        # Branch created but NOT merged — still exists

        result = await git_ops.find_merge_marker(f'task/{tid}')

        assert result is None

    async def test_returns_none_when_branch_never_existed_no_marker(
        self, git_ops: GitOps
    ):
        """find_merge_marker returns None when no such branch was ever created
        and no merge commit matching the pattern exists on main.
        """
        result = await git_ops.find_merge_marker('task/never-existed')
        assert result is None

    async def test_substring_safety_task_1_does_not_match_task_10(
        self, git_ops: GitOps
    ):
        """Substring safety: merging task/10 writes 'Merge task/10 into main'.
        find_merge_marker('task/1') must NOT match this commit.

        A marker's subject must EQUAL 'Merge task/1 into main', which
        'Merge task/10 into main' does not.
        """
        # Merge task/10 and delete branch
        tid = '10'
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'task_{tid}.py').write_text(f'task_{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add task {tid}')

        result = await git_ops.merge_to_main(wt_info.path, tid)
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None

        adv = await git_ops.advance_main(result.merge_commit)
        assert adv.result == 'advanced'

        await git_ops.cleanup_merge_worktree(result.merge_worktree)
        await git_ops.cleanup_worktree(wt_info.path, tid)

        # task/10 branch is deleted; merge marker 'Merge task/10 into main' exists
        # find_merge_marker('task/1') must NOT find it
        marker_sha = await git_ops.find_merge_marker('task/1')
        assert marker_sha is None

    async def test_returns_none_when_branch_deleted_without_merging(
        self, git_ops: GitOps
    ):
        """Branch was created and abandoned: deleted without ever being merged.

        This is subtly different from 'branch never existed' (case c): the
        branch ref existed at some point but was cleaned up without writing a
        merge commit on main.  find_merge_marker must return None because there
        is no matching marker subject to find.
        """
        tid = 'abandoned-1'
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        # Delete the worktree and branch WITHOUT merging to main
        await git_ops.cleanup_worktree(wt_info.path, tid)

        # Branch is gone but no merge marker was ever written on main
        result = await git_ops.find_merge_marker(f'task/{tid}')
        assert result is None

    async def test_returns_single_sha_when_branch_reopened_with_two_merges(
        self, git_ops: GitOps
    ):
        """find_merge_marker returns exactly one 40-char SHA in the re-opened-task
        scenario described in the function's own docstring: a task branch is merged,
        deleted, then re-created under the same name, merged again, and deleted again.
        Both merge commits share the same subject ('Merge task/reopened-1 into main'),
        so a git-log invocation with conflicting --max-count=1 and -n 5000 flags would
        return both SHAs newline-joined (last-wins: -n 5000 overrides --max-count=1),
        corrupting done_provenance={'commit': marker_sha} in harness reconcile.
        The newest marker must win, as a single SHA.
        """
        tid = 'reopened-1'

        # --- Iteration 1 ---
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'iter1_{tid}.py').write_text(f'iter1_{tid} = True\n')
        await git_ops.commit(wt_info.path, 'Add iter1')

        result1 = await git_ops.merge_to_main(wt_info.path, tid)
        assert result1.success
        assert result1.merge_commit is not None
        assert result1.merge_worktree is not None

        adv1 = await git_ops.advance_main(result1.merge_commit)
        assert adv1.result == 'advanced'

        await git_ops.cleanup_merge_worktree(result1.merge_worktree)
        await git_ops.cleanup_worktree(wt_info.path, tid)
        first_sha = result1.merge_commit

        # --- Iteration 2 (same tid — branch was deleted, so this is a fresh branch) ---
        wt_info2 = await git_ops.create_worktree(tid)
        assert wt_info2 is not None
        (wt_info2.path / f'iter2_{tid}.py').write_text(f'iter2_{tid} = True\n')
        await git_ops.commit(wt_info2.path, 'Add iter2')

        result2 = await git_ops.merge_to_main(wt_info2.path, tid)
        assert result2.success
        assert result2.merge_commit is not None
        assert result2.merge_worktree is not None

        adv2 = await git_ops.advance_main(result2.merge_commit)
        assert adv2.result == 'advanced'

        await git_ops.cleanup_merge_worktree(result2.merge_worktree)
        await git_ops.cleanup_worktree(wt_info2.path, tid)
        second_sha = result2.merge_commit

        # Both merge commits exist on main with the same subject.
        assert first_sha != second_sha  # sanity: two distinct commits

        # --- Assertion ---
        marker_sha = await git_ops.find_merge_marker(f'task/{tid}')

        assert marker_sha is not None
        assert '\n' not in marker_sha   # anti-multiline regression
        assert len(marker_sha) == 40    # single-SHA shape
        assert marker_sha == second_sha  # most-recent first (git log is newest-first)


@pytest.mark.asyncio
class TestMergeMarkerIndex:
    """The per-main-sha marker index behind GitOps.find_merge_marker.

    The index replaced a full-history ``git log --grep`` that ran once per
    dispatch candidate (~2.0s x ~721 candidates = the entire ~14min scheduler
    tick).  It is a PERFORMANCE change only, so the load-bearing property is
    that :meth:`GitOps._lookup_merge_marker` and the retained direct scan
    :meth:`GitOps._scan_merge_marker` agree on every input.

    ``TestFindMergeMarker`` above already exercises the indexed path end-to-end
    through real merges (including substring safety and most-recent-wins for a
    twice-merged branch); these tests pin the index's own seams.
    """

    async def test_index_and_direct_scan_agree(self, git_ops: GitOps):
        """Indexed lookup == direct scan, for both a hit and a miss."""
        repo = git_ops.project_root
        marker = format_merge_subject('task/agree', git_ops.config.main_branch)
        sha = await _seed_on_main(repo, {'agree.txt': 'x\n'}, marker)

        assert await git_ops.find_merge_marker('task/agree') == sha
        assert await git_ops._scan_merge_marker('task/agree') == sha

        assert await git_ops.find_merge_marker('task/absent') is None
        assert await git_ops._scan_merge_marker('task/absent') is None

    async def test_non_canonical_subject_stays_invisible(self, git_ops: GitOps):
        """A hand-written ``Merge task/x: ...`` subject is not a marker.

        dark-factory's main carries 46 such commits against 2,972 canonical
        ones.  They do not match ``format_merge_subject``'s ``into <main>`` shape and
        are invisible to the grep, so the index must not surface them either.
        """
        repo = git_ops.project_root
        await _seed_on_main(
            repo, {'nc.txt': 'x\n'}, 'Merge task/noncanon: isolate the thing',
        )

        assert await git_ops.find_merge_marker('task/noncanon') is None
        assert await git_ops._scan_merge_marker('task/noncanon') is None

    async def test_index_rebuilds_when_main_advances(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch,
    ):
        """A marker landing after the index was built is found on a later call."""
        monkeypatch.setattr(
            'orchestrator.git_ops._MERGE_MARKER_INDEX_RECHECK_SECS', 0.0,
        )
        repo = git_ops.project_root

        # Builds an index at a main sha that has no such marker.
        assert await git_ops.find_merge_marker('task/later') is None

        marker = format_merge_subject('task/later', git_ops.config.main_branch)
        sha = await _seed_on_main(repo, {'later.txt': 'x\n'}, marker)

        assert await git_ops.find_merge_marker('task/later') == sha

    async def test_index_is_not_rebuilt_on_every_lookup(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch,
    ):
        """Repeated lookups reuse one index — the whole point of the change.

        Without this the fix would be a no-op: rebuilding per candidate is
        strictly worse than the per-candidate grep it replaced.
        """
        builds: list[int] = []
        real = GitOps._build_merge_marker_index

        async def _counting(self: GitOps) -> dict[str, str] | None:
            builds.append(1)
            return await real(self)

        monkeypatch.setattr(GitOps, '_build_merge_marker_index', _counting)

        for i in range(6):
            assert await git_ops.find_merge_marker(f'task/miss-{i}') is None

        assert len(builds) == 1, f'expected one index build, got {len(builds)}'

    async def test_falls_back_to_scan_when_index_cannot_be_built(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch,
    ):
        """A failed index build degrades to the direct scan, not to a wrong answer."""
        repo = git_ops.project_root
        marker = format_merge_subject('task/fallback', git_ops.config.main_branch)
        sha = await _seed_on_main(repo, {'fb.txt': 'x\n'}, marker)

        async def _no_index(self: GitOps) -> dict[str, str] | None:
            return None

        monkeypatch.setattr(GitOps, '_build_merge_marker_index', _no_index)

        assert await git_ops.find_merge_marker('task/fallback') == sha
        assert git_ops._merge_marker_index is None

    async def test_transient_build_failure_is_not_cached(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch,
    ):
        """A one-off build failure must not pin a marker-absent verdict.

        Same rule as :data:`_EFFECT_PROBE_TRANSIENT_FAILURES`: caching a
        subprocess failure would freeze a spurious answer for the life of the
        current HEAD instead of self-healing on the next call.
        """
        monkeypatch.setattr(
            'orchestrator.git_ops._MERGE_MARKER_INDEX_RECHECK_SECS', 0.0,
        )
        repo = git_ops.project_root
        marker = format_merge_subject('task/flaky', git_ops.config.main_branch)
        sha = await _seed_on_main(repo, {'flaky.txt': 'x\n'}, marker)

        real = GitOps._build_merge_marker_index
        state = {'fail_next': True}

        async def _flaky(self: GitOps) -> dict[str, str] | None:
            if state['fail_next']:
                state['fail_next'] = False
                return None
            return await real(self)

        monkeypatch.setattr(GitOps, '_build_merge_marker_index', _flaky)

        # First call: build fails, answered by the direct scan, nothing cached.
        assert await git_ops.find_merge_marker('task/flaky') == sha
        assert git_ops._merge_marker_index is None
        # Second call: build succeeds and is cached — no failure was pinned.
        assert await git_ops.find_merge_marker('task/flaky') == sha
        assert git_ops._merge_marker_index is not None


async def _quote_marker_in_body(repo: Path, marker: str) -> None:
    await _seed_on_main(
        repo, {'notes.md': 'x\n'},
        f'docs: explain markers\n\nQuoting {marker} verbatim.\n',
    )


async def _body_quote_only(repo: Path, task_id: str, marker: str) -> str | None:
    """Task 4104 shape: e79f9b1094 quotes a marker in prose; nothing landed."""
    await _quote_marker_in_body(repo, marker)
    return None


async def _body_quote_newer_than_true_merge(
    repo: Path, task_id: str, marker: str,
) -> str | None:
    """Task 4181 shape: d0d67f0c53 quotes the marker after the real merge landed."""
    merge = await _land_branch(repo, task_id, {'landed.txt': 'x\n'})
    await _quote_marker_in_body(repo, marker)
    return merge


async def _revert_of_true_merge(repo: Path, task_id: str, marker: str) -> str | None:
    """Task 5668 shape: 3e7d55ce47 'Revert "<marker>"' contains the marker."""
    assert_isolated_git_repo(repo)
    merge = await _land_branch(repo, task_id, {'landed.txt': 'x\n'})
    rc, _, err = await _run(
        ['git', 'revert', '--no-edit', '-m', '1', merge], cwd=repo,
    )
    assert rc == 0, f'revert failed: {err}'
    return merge


async def _suffixed_subject(repo: Path, task_id: str, marker: str) -> str | None:
    """ce78ad8546 shape: '<marker>: extra words' is a longer subject."""
    await _seed_on_main(repo, {'suffixed.txt': 'x\n'}, f'{marker}: extra words')
    return None


async def _single_parent_exact_subject(
    repo: Path, task_id: str, marker: str,
) -> str | None:
    """task/176 shape: ba1bba2611 is a real marker with a single parent."""
    return await _seed_on_main(repo, {'single.txt': 'x\n'}, marker)


async def _wrapped_first_paragraph(repo: Path, task_id: str, marker: str) -> str | None:
    """git's %s joins a wrapped first paragraph back into the marker."""
    wrapped = marker.replace(' into ', '\ninto ', 1)
    return await _seed_on_main(repo, {'wrapped.txt': 'x\n'}, wrapped)


@pytest.mark.asyncio
class TestMergeMarkerIsExactSubject:
    """A marker is a commit whose git subject (``%s``) equals
    ``format_merge_subject(branch, main_branch)``; the body and the parent count are
    never consulted (task 5765).
    """

    @pytest.mark.parametrize(
        'build',
        [
            pytest.param(_body_quote_only, id='body_quote_only'),
            pytest.param(
                _body_quote_newer_than_true_merge,
                id='body_quote_newer_than_true_merge',
            ),
            pytest.param(_revert_of_true_merge, id='revert_of_true_merge'),
            pytest.param(_suffixed_subject, id='suffixed_subject'),
            pytest.param(
                _single_parent_exact_subject, id='single_parent_exact_subject',
            ),
            pytest.param(_wrapped_first_paragraph, id='wrapped_first_paragraph'),
        ],
    )
    async def test_marker_is_the_commit_whose_subject_is_exactly_the_merge_subject(
        self,
        git_ops: GitOps,
        build: Callable[[Path, str, str], Awaitable[str | None]],
    ):
        repo = git_ops.project_root
        task_id = '5765'
        branch = f'task/{task_id}'
        marker = format_merge_subject(branch, git_ops.config.main_branch)

        expected = await build(repo, task_id, marker)

        assert await git_ops.find_merge_marker(branch, gate_on_existing_ref=False) == expected
        assert await git_ops._scan_merge_marker(branch) == expected


@pytest.mark.asyncio
class TestBranchContentInMain:
    """Real-git tests for GitOps.branch_content_in_main (task 2313).

    The content-equivalence primitive that catches squashed/rebased/
    manually-applied landings where the branch is NOT an ancestor of main:
    (a) TRUE for a content-equivalent NON-ancestor landing.
    (b) FALSE when the branch's changed file differs from what landed on main.
    (c) FALSE for a degenerate branch with zero commits beyond its base (no
        changed files) — the empty-pathspec case must not false-positive.
    """

    async def test_true_for_content_equivalent_non_ancestor_landing(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Branch edits fileA; main independently commits byte-identical
        fileA content (squash/rebase/manual-apply stand-in).  is_ancestor is
        False (the branch commit is not reachable from main — they are
        siblings off the same base) but branch_content_in_main must return
        True because every file the branch touched is byte-identical on main.
        """
        branch = 'task/equiv-1'
        rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=git_repo)
        assert rc == 0, f'checkout {branch} failed: {err}'
        (git_repo / 'fileA.py').write_text('x = 1\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add fileA on branch'], cwd=git_repo,
        )
        assert rc == 0, f'commit on {branch} failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        # Independently apply the IDENTICAL content directly on main — a
        # distinct commit object (different parent/message/time), so the
        # branch commit is NOT an ancestor of main even though content matches.
        (git_repo / 'fileA.py').write_text('x = 1\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add fileA independently on main'], cwd=git_repo,
        )
        assert rc == 0, f'commit on main failed: {err}'

        assert await git_ops.is_ancestor(branch, 'main') is False, (
            'branch must NOT be an ancestor of main for this scenario'
        )
        assert await git_ops.branch_content_in_main(branch) is True

    async def test_false_when_branch_file_differs_from_main(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Main's independent commit carries DIFFERENT content for the file
        the branch touched — main never received the branch's change (or
        received a different version) — branch_content_in_main must be False.
        """
        branch = 'task/differs-1'
        rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=git_repo)
        assert rc == 0, f'checkout {branch} failed: {err}'
        (git_repo / 'fileA.py').write_text('x = 1\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add fileA on branch'], cwd=git_repo,
        )
        assert rc == 0, f'commit on {branch} failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        (git_repo / 'fileA.py').write_text('x = 2\n')  # different content
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add different fileA on main'], cwd=git_repo,
        )
        assert rc == 0, f'commit on main failed: {err}'

        assert await git_ops.is_ancestor(branch, 'main') is False
        assert await git_ops.branch_content_in_main(branch) is False

    async def test_false_for_degenerate_branch_with_no_changed_files(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A branch with zero commits beyond its base has an empty changed-
        files set — the degenerate/no-work guard must return False rather
        than trivially passing an empty pathspec diff.
        """
        branch = 'task/degenerate-1'
        rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=git_repo)
        assert rc == 0, f'checkout {branch} failed: {err}'
        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'

        assert await git_ops.branch_content_in_main(branch) is False

    async def test_true_despite_incomplete_work_when_touched_file_coincidentally_matches(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Pins the accepted false-positive risk documented on this method
        (task 2313 review): the primitive only compares files *branch* has
        touched so far, not the task's full intended scope.  Here the branch
        has only completed fileA — fileB is still pending, so the task is
        genuinely NOT done — but fileA coincidentally matches main's
        independent content for that path.  branch_content_in_main cannot
        distinguish this from a real landing and must still return True;
        this is the deliberate tradeoff, not a bug, and this test pins it so
        it can't silently change.
        """
        branch = 'task/partial-1'
        rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=git_repo)
        assert rc == 0, f'checkout {branch} failed: {err}'
        (git_repo / 'fileA.py').write_text('x = 1\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add fileA on branch (fileB still pending)'],
            cwd=git_repo,
        )
        assert rc == 0, f'commit on {branch} failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        # main independently carries byte-identical fileA content for
        # unrelated reasons — NOT because this task landed. fileB (the
        # branch's remaining, un-landed work) never touched main at all.
        (git_repo / 'fileA.py').write_text('x = 1\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add fileA independently on main'], cwd=git_repo,
        )
        assert rc == 0, f'commit on main failed: {err}'

        assert await git_ops.is_ancestor(branch, 'main') is False
        assert await git_ops.branch_content_in_main(branch) is True


@pytest.mark.asyncio
class TestCommitEffectPresentInMain:
    """Real-git tests for GitOps.commit_effect_present_in_main (task 2500).

    FIX 1 primitive for the found_on_main post-hoc-revert blind spot: a
    cited commit can remain an ancestor of main while a LATER commit on
    main changes the paths it touched — is_ancestor alone cannot see that
    the commit's own effect is gone.  Cases:
    (a) TRUE when the commit's own touched paths are still byte-identical
        on main (effect present — here the trivial "commit == main HEAD"
        shape).
    (b) FALSE when a later commit on main does not PRESERVE the lines the
        commit added — here a wholesale replacement, survival 0.0 — the
        commit is STILL an ancestor of main, but its own effect is gone
        from HEAD (the blind spot this primitive exists to catch).  Since
        task 3116 part (b) the trigger is no longer "any change to the
        touched paths": ordinary additive evolution reads as PRESENT.  A
        heavy REWRITE that drops most of those lines can still read as
        absent — the narrowed residual risk, documented on the primitive.
    (c) For a no-ff merge commit, the primitive checks EVERY non-first
        parent's (each merged branch's) content — the paths it touched
        since its fork point (``merge-base(parent1, other_parent)``) —
        against current main HEAD.  TRUE when that content is still
        present on main (the merged feature is intact); FALSE when a
        branch introduced no net content (empty touched set) or when
        main no longer carries it (e.g. a later revert of the merge's
        deliverable — the task-1175 "reverted merge" shape this replaces
        the old unconditional-True empty-diff-tree no-op to catch).  See
        ``test_true_for_merge_commit_when_branch_content_present_in_main``
        and ``test_false_for_merge_commit_when_branch_content_absent_from_main``.
    (d) FALSE (not a false-positive True) when a touched path contains
        non-ASCII bytes and a later commit genuinely changes it — pins
        that the primitive resolves the real path via
        ``-z``/``core.quotePath=false`` rather than git's quoted
        ``--name-only`` rendering, which would otherwise fail to match as
        a pathspec and silently read as "no difference".
    (e) FALSE for a merge commit whose branch nets ZERO content relative
        to its own fork point (added-then-removed before the merge) — an
        empty touched-set on a merge is fail-safe False, unlike the
        non-merge empty-touched case (c above stays True). See
        ``test_false_for_merge_commit_with_empty_branch_touched_set``.
    (f) For an OCTOPUS merge (3+ parents), EVERY parent is checked, not
        just the second — a later revert of a THIRD-or-later parent's
        deliverable must also flip this to FALSE. See
        ``test_false_for_octopus_merge_when_any_parent_content_absent_from_main``.
    """

    async def test_true_when_touched_paths_still_match_main(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A fix commit lands directly on main and nothing later touches
        its paths — the commit's own touched file is trivially
        byte-identical at main HEAD (the commit IS main HEAD), so the
        effect is present.
        """
        (git_repo / 'fileA.py').write_text('fixed\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        assert await git_ops.commit_effect_present_in_main(fix_sha) is True

    async def test_false_when_later_commit_changes_touched_paths(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The blind spot this primitive exists to catch: the fix commit is
        STILL an ancestor of main (it is never removed from history) but a
        LATER commit on main changes the exact paths it touched — the
        effect is gone from HEAD even though ancestry alone says "landed".
        The trigger is a change that does not PRESERVE the commit's added
        lines — here a full replacement, so survival is 0.0.  Since task 3116
        that is what "effect not present" means: ordinary additive evolution
        (another task appending to a file this one touched) now reads as
        PRESENT, because its added lines are still there.  See the
        ``_EFFECT_SURVIVAL_*`` thresholds and the residual-risk note on
        commit_effect_present_in_main's docstring.
        """
        (git_repo / 'fileA.py').write_text('fixed\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        (git_repo / 'fileA.py').write_text('changed again\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'later commit'], cwd=git_repo)
        assert rc == 0, f'later commit failed: {err}'

        assert await git_ops.is_ancestor(fix_sha, 'main') is True, (
            'fix commit must still be an ancestor of main — this is the blind spot'
        )
        assert await git_ops.commit_effect_present_in_main(fix_sha) is False

    async def test_true_for_merge_commit_when_branch_content_present_in_main(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A no-ff merge commit whose SECOND-PARENT (branch) content is
        still present at main HEAD — the merged feature file exists,
        byte-identical, on main — returns True under the second-parent
        effect check.  Positive counterpart to
        ``test_false_for_merge_commit_when_branch_content_absent_from_main``;
        together they replace the retired "empty diff-tree ⇒
        unconditional True" no-op for merge commits.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'feature'], cwd=git_repo)
        assert rc == 0, f'checkout feature failed: {err}'
        (git_repo / 'fileB.py').write_text('feature\n')
        await _run(['git', 'add', 'fileB.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'feature commit'], cwd=git_repo)
        assert rc == 0, f'feature commit failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'feature', '-m', 'Merge feature into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()

        assert await git_ops.commit_effect_present_in_main(merge_sha) is True

    async def test_false_for_merge_commit_when_branch_content_absent_from_main(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The task-1175 "reverted merge" shape: a no-ff merge commit
        remains an ancestor of main forever (immutable history) but a
        LATER commit on main removes the deliverable the branch
        introduced.  The merge commit's own plain (no -m/-c) diff-tree
        touched-set is empty by git's default behavior — the blind spot
        that used to make this primitive return True unconditionally for
        every merge commit — but the new second-parent check sees that
        the branch's own content (relative to its fork point) no longer
        matches main HEAD, so effect-present must be False.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/1175'], cwd=git_repo)
        assert rc == 0, f'checkout task/1175 failed: {err}'
        (git_repo / 'deliverable.py').write_text('deliverable\n')
        await _run(['git', 'add', 'deliverable.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'impl(1175): add deliverable'], cwd=git_repo,
        )
        assert rc == 0, f'deliverable commit failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/1175', '-m', 'Merge task/1175 into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()

        (git_repo / 'deliverable.py').unlink()
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'revert deliverable'], cwd=git_repo)
        assert rc == 0, f'revert commit failed: {err}'

        assert await git_ops.is_ancestor(merge_sha, 'main') is True, (
            'merge commit must still be an ancestor of main — this is the blind spot'
        )
        assert await git_ops.commit_effect_present_in_main(merge_sha) is False

    async def test_false_for_merge_commit_with_empty_branch_touched_set(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A no-ff merge commit whose SECOND-PARENT branch nets ZERO
        content relative to its own fork point (it added a file, then
        removed that same file again before the merge) has an empty
        touched-set.  Unlike the non-merge empty-touched case (which
        stays True — task 2500), this is fail-safe False: there is no
        branch deliverable for main to have kept or lost, so the merge's
        "effect" cannot be confirmed present.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'branch'], cwd=git_repo)
        assert rc == 0, f'checkout branch failed: {err}'
        (git_repo / 'temp.py').write_text('temp\n')
        await _run(['git', 'add', 'temp.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'add temp'], cwd=git_repo)
        assert rc == 0, f'add temp failed: {err}'
        (git_repo / 'temp.py').unlink()
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'remove temp again'], cwd=git_repo)
        assert rc == 0, f'remove temp failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'branch', '-m', 'Merge branch into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()

        assert await git_ops.commit_effect_present_in_main(merge_sha) is False

    async def test_false_for_octopus_merge_when_any_parent_content_absent_from_main(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Octopus-merge safety (3+ parents): every merged parent must be
        checked, not just the second.  This pins the closed blind spot
        where only ``parents[0]``/``parents[1]`` were compared — a later
        revert of a THIRD (or later) parent's deliverable used to be
        invisible to this primitive.  Two sibling branches are merged
        into main in a single octopus commit; branchA's file survives
        untouched, but branchB's file (the THIRD parent's deliverable) is
        later removed from main.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'branchA'], cwd=git_repo)
        assert rc == 0, f'checkout branchA failed: {err}'
        (git_repo / 'fileA.py').write_text('a\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'add fileA'], cwd=git_repo)
        assert rc == 0, f'add fileA failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(['git', 'checkout', '-b', 'branchB'], cwd=git_repo)
        assert rc == 0, f'checkout branchB failed: {err}'
        (git_repo / 'fileB.py').write_text('b\n')
        await _run(['git', 'add', 'fileB.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'add fileB'], cwd=git_repo)
        assert rc == 0, f'add fileB failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'branchA', 'branchB', '-m', 'Octopus merge'],
            cwd=git_repo,
        )
        assert rc == 0, f'octopus merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()

        rc, parents_out, err = await _run(
            ['git', 'rev-list', '--parents', '-n', '1', merge_sha], cwd=git_repo,
        )
        assert rc == 0, f'rev-list --parents failed: {err}'
        assert len(parents_out.split()[1:]) == 3, (
            f'expected a 3-parent octopus merge, got: {parents_out!r}'
        )

        # Both branches' content is intact — the octopus merge's effect is
        # fully present.
        assert await git_ops.commit_effect_present_in_main(merge_sha) is True

        # A LATER commit removes fileB.py — branchB's (the THIRD parent's)
        # deliverable — leaving fileA.py (the second parent's) untouched.
        # A second-parent-only check would still see fileA.py intact and
        # wrongly return True; every parent must be checked.
        (git_repo / 'fileB.py').unlink()
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'revert fileB'], cwd=git_repo)
        assert rc == 0, f'revert fileB failed: {err}'

        assert await git_ops.is_ancestor(merge_sha, 'main') is True, (
            'octopus merge commit must still be an ancestor of main'
        )
        assert await git_ops.commit_effect_present_in_main(merge_sha) is False

    async def test_detects_real_change_to_non_ascii_touched_path(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Path-quoting regression: a touched path containing non-ASCII
        bytes comes back QUOTED/escaped from a plain ``--name-only``
        diff-tree unless ``-z``/``-c core.quotePath=false`` is used.
        Without that, the quoted literal string (backslashes, octal
        escapes and all) fails to match the real file as a ``--``
        pathspec, so the terminal comparison silently sees nothing at all
        and reports a FALSE POSITIVE ("effect present") even though the
        file's content at main HEAD no longer carries the cited commit's
        lines. Confirmed False here pins that the primitive resolves the
        real path, not git's quoted rendering of it.  That is a PATH-QUOTING
        regression pin and is unaffected by the task-3116 survival semantics:
        the later commit here replaces the file's content wholesale, so
        survival is 0.0 under any threshold.
        """
        (git_repo / 'café.py').write_text('fixed\n')
        await _run(['git', 'add', 'café.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        (git_repo / 'café.py').write_text('changed again\n')
        await _run(['git', 'add', 'café.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'later commit'], cwd=git_repo)
        assert rc == 0, f'later commit failed: {err}'

        assert await git_ops.commit_effect_present_in_main(fix_sha) is False


@pytest.mark.asyncio
class TestDescribeCommitEffectInMain:
    """Real-git tests for GitOps.describe_commit_effect_in_main (task 3116).

    The DIAGNOSTIC companion to ``commit_effect_present_in_main``: the bool
    says only THAT the cited commit's effect is not present at main HEAD,
    which is why two live instances (tasks 3653/3640/3717 and the
    instance-2 co-touched-hot-file shape) each cost days of misdiagnosis.
    ``describe_commit_effect_in_main`` returns the SAME verdict plus the
    facts that explain it — WHICH paths diverged, WHICH anchor commit the
    comparison ran against, and WHICH structural failure (if any) short-
    circuited it.  ``commit_effect_present_in_main`` is a one-line wrapper
    over this method, so the bool and its explanation can never drift.

    These tests assert on DATACLASS FIELDS only, never on prose/docstrings.
    """

    async def test_present_for_non_merge_with_matching_paths(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A commit that IS main HEAD: its touched paths trivially match, so
        present is True with no divergence and no failure code, and the
        anchor is the commit itself.
        """
        (git_repo / 'fileA.py').write_text('fixed\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        probe = await git_ops.describe_commit_effect_in_main(fix_sha)

        assert isinstance(probe, CommitEffectProbe)
        assert probe.present is True
        assert probe.diverged_paths == ()
        assert probe.failure is None
        assert probe.anchor_sha == fix_sha

    async def test_names_diverged_path_for_non_merge(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The one line that would have resolved both reported instances: a
        later commit fully replaces the touched file, so the probe not only
        says absent but NAMES ``fileA.py`` as the diverged path.  The naming
        is the point here, not the bool.

        The failure code became ``'effect_not_survived'`` with task 3116 part
        (b).  The verdict is unchanged and so is the reason it is correct —
        this is a full REPLACEMENT (``fixed`` -> ``changed again``), so line
        survival is 0.0 and the commit's effect really is gone.  What changed
        is only which fact decides it: ``'paths_diverged'`` (byte-identity
        broken) is now a diagnostic that no longer decides anything, because
        95.4% of the corpus breaks byte-identity while their deliverables sit
        untouched at main.
        """
        (git_repo / 'fileA.py').write_text('fixed\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        (git_repo / 'fileA.py').write_text('changed again\n')
        await _run(['git', 'add', 'fileA.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'later commit'], cwd=git_repo)
        assert rc == 0, f'later commit failed: {err}'

        probe = await git_ops.describe_commit_effect_in_main(fix_sha)

        assert probe.present is False
        assert probe.failure == 'effect_not_survived'
        assert probe.aggregate_survival == 0.0
        assert probe.diverged_paths == ('fileA.py',)
        assert probe.anchor_sha == fix_sha

    async def test_merge_names_only_the_co_touched_hot_file(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """THE INSTANCE-2 SHAPE, in miniature.

        A task branch touches its own ``deliverable.py`` AND a shared hot
        file ``shared.manifest``.  Main independently edits a DISTANT,
        non-conflicting line of ``shared.manifest`` BEFORE the merge, so
        ``git merge --no-ff`` auto-merges cleanly and main HEAD carries
        BOTH edits — a perfectly clean landing.  Byte-identity against the
        second parent nonetheless fails, because the parent's pre-merge
        blob for ``shared.manifest`` lacks main's independent edit.

        SINCE TASK 3116 PART (b) THIS LANDING IS ACCEPTED, and the inversion
        of this assertion is the entire point of the task rather than a
        regression.  Nothing about the scenario changed — it was always a
        clean landing whose deliverable is intact at main — only the question
        being asked did.  Byte-identity ("has anyone touched these paths?")
        said absent; line survival ("are the branch's added lines still
        there?") says 1.0, because the merge integrated both edits exactly as
        git intended.  Under the old semantics this shape cost a full
        spurious dispatch: plan/verify/review re-run, a bogus task_failure
        escalation filed, days blocked, and the condition is ABSORBING, so
        every subsequent tick repeated it.

        ``diverged_paths`` is still asserted, and still names
        ``shared.manifest`` and NOT ``deliverable.py``.  That diagnostic is
        retained on a PRESENT verdict on purpose: it is the single most
        legible line in an escalation — it shows at a glance that the
        diverged path is a co-touched hot file rather than this task's
        deliverable, i.e. skew rather than a revert — it has simply stopped
        being the thing that decides the verdict.
        """
        (git_repo / 'shared.manifest').write_text(
            ''.join(f'line{i}\n' for i in range(1, 41))
        )
        await _run(['git', 'add', 'shared.manifest'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'seed manifest'], cwd=git_repo)
        assert rc == 0, f'seed manifest failed: {err}'

        rc, _, err = await _run(['git', 'checkout', '-b', 'task/9001'], cwd=git_repo)
        assert rc == 0, f'checkout task/9001 failed: {err}'
        (git_repo / 'deliverable.py').write_text('deliverable\n')
        lines = (git_repo / 'shared.manifest').read_text().split('\n')
        lines[0] = 'line1 touched by the task branch'
        (git_repo / 'shared.manifest').write_text('\n'.join(lines))
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'impl(9001): deliverable + manifest entry'],
            cwd=git_repo,
        )
        assert rc == 0, f'branch commit failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        lines = (git_repo / 'shared.manifest').read_text().split('\n')
        lines[39] = 'line40 touched independently on main'
        (git_repo / 'shared.manifest').write_text('\n'.join(lines))
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'unrelated: distant manifest edit'], cwd=git_repo,
        )
        assert rc == 0, f'main-side commit failed: {err}'

        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/9001', '-m', 'Merge task/9001 into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'clean no-ff merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()
        rc, second_parent, err = await _run(
            ['git', 'rev-parse', f'{merge_sha}^2'], cwd=git_repo,
        )
        assert rc == 0, f'rev-parse ^2 failed: {err}'
        second_parent = second_parent.strip()

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is True
        assert probe.failure is None
        assert probe.aggregate_survival == 1.0
        assert probe.diverged_paths == ('shared.manifest',)
        assert 'deliverable.py' not in probe.diverged_paths
        assert probe.anchor_sha == second_parent

    async def test_unresolvable_commit_reports_failure_code(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """An unresolvable sha is fail-safe absent, but distinguishable from
        a genuine path divergence — 'unresolvable_commit', not silence.
        """
        probe = await git_ops.describe_commit_effect_in_main('f' * 40)

        assert probe.present is False
        assert probe.failure == 'unresolvable_commit'
        assert probe.diverged_paths == ()

    async def test_empty_branch_merge_reports_failure_code(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A merge whose branch nets ZERO content vs its own fork point has
        no deliverable to confirm — fail-safe absent under the distinct
        'empty_branch_merge' code, never conflated with paths_diverged.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'branch'], cwd=git_repo)
        assert rc == 0, f'checkout branch failed: {err}'
        (git_repo / 'temp.py').write_text('temp\n')
        await _run(['git', 'add', 'temp.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'add temp'], cwd=git_repo)
        assert rc == 0, f'add temp failed: {err}'
        (git_repo / 'temp.py').unlink()
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'remove temp again'], cwd=git_repo)
        assert rc == 0, f'remove temp failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'branch', '-m', 'Merge branch into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        probe = await git_ops.describe_commit_effect_in_main(merge_sha.strip())

        assert probe.present is False
        assert probe.failure == 'empty_branch_merge'

    async def test_empty_non_merge_commit_stays_present(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Task-2500 behaviour preserved: a genuinely empty ordinary commit
        has an empty touched-set, for which path-based revert detection is
        inapplicable — present True, no failure code.
        """
        rc, _, err = await _run(
            ['git', 'commit', '--allow-empty', '-m', 'empty commit'], cwd=git_repo,
        )
        assert rc == 0, f'empty commit failed: {err}'
        rc, sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        probe = await git_ops.describe_commit_effect_in_main(sha.strip())

        assert probe.present is True
        assert probe.failure is None

    async def test_non_ascii_diverged_path_round_trips_unquoted(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The ``-z``/``core.quotePath=false`` hardening must survive into
        the new OUTPUT parsing, not just the touched-set stage: a git-quoted
        ``caf\\303\\251.py`` rendered into an escalation is a diagnostic that
        misleads the human reading it.
        """
        (git_repo / 'café.py').write_text('fixed\n')
        await _run(['git', 'add', 'café.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'fix commit'], cwd=git_repo)
        assert rc == 0, f'fix commit failed: {err}'
        rc, fix_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        fix_sha = fix_sha.strip()

        (git_repo / 'café.py').write_text('changed again\n')
        await _run(['git', 'add', 'café.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'later commit'], cwd=git_repo)
        assert rc == 0, f'later commit failed: {err}'

        probe = await git_ops.describe_commit_effect_in_main(fix_sha)

        assert probe.present is False
        assert probe.diverged_paths == ('café.py',)


async def _commit_all(repo: Path, message: str) -> str:
    """Stage everything under *repo* and commit, returning the new sha."""
    # esc-3072-3: git discovery walks UP, so a *repo* that is not itself a
    # repository root sends `git add -A` + `git commit` into whatever repo
    # encloses it — a real COMMIT into a live task worktree, sweeping up
    # whatever uncommitted work it was holding. FIRST statement, before any
    # subprocess, so a rejected call writes nothing anywhere.
    assert_isolated_git_repo(repo)
    await _run(['git', 'add', '-A'], cwd=repo)
    rc, _, err = await _run(['git', 'commit', '-m', message], cwd=repo)
    assert rc == 0, f'commit {message!r} failed: {err}'
    rc, sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    assert rc == 0, f'rev-parse failed: {err}'
    return sha.strip()


def _numbered(prefix: str, count: int) -> str:
    """Return *count* unique, non-blank lines.

    Uniqueness is load-bearing, not cosmetic: survival is measured by line-SET
    membership, so duplicate or short-common lines can be "present" at main by
    pure coincidence.  That is a real corpus hazard — motivating merge 3640 has
    18 of its 45 removed lines still literally present at main for exactly this
    reason (task 3116 b4) — and a fixture that tripped over it would measure
    coincidence instead of survival.
    """
    return ''.join(f'{prefix}_{i:05d} = {i}\n' for i in range(count))


async def _seed_on_main(
    repo: Path, files: dict[str, str | bytes], message: str,
) -> str:
    """Write *files* and commit them straight to main (pre-branch baseline)."""
    # Guarded ahead of the mkdir/write_text loop, not just inside _commit_all:
    # a rejected call must leave no fixture litter in the wrong directory
    # either (esc-3072-3).
    assert_isolated_git_repo(repo)
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    return await _commit_all(repo, message)


async def _land_branch(
    repo: Path,
    task_id: str,
    files: Mapping[str, str | bytes] | None = None,
    *,
    deletes: tuple[str, ...] = (),
    renames: tuple[tuple[str, str], ...] = (),
) -> str:
    """Create task/<id> off main, mutate the tree, merge --no-ff, return merge sha.

    *files* values may be ``bytes`` to write a binary blob.  *deletes* and
    *renames* exist because the vacuous cases (task 3116 b3) are defined by
    having no added lines at all, which a write-only helper cannot express.
    """
    # esc-3072-3: the branch create, `git mv`/`git rm`, tree writes and
    # `git merge --no-ff` below all mutate whatever repo encloses *repo* if it
    # is not itself a repository root — this helper would MERGE into a live
    # task worktree's main. FIRST statement, ahead of every subprocess and
    # every filesystem write.
    assert_isolated_git_repo(repo)
    rc, _, err = await _run(
        ['git', 'checkout', '-b', f'task/{task_id}', 'main'], cwd=repo,
    )
    assert rc == 0, f'branch create failed: {err}'
    for old_path, new_path in renames:
        rc, _, err = await _run(['git', 'mv', old_path, new_path], cwd=repo)
        assert rc == 0, f'git mv {old_path} -> {new_path} failed: {err}'
    for name in deletes:
        rc, _, err = await _run(['git', 'rm', '-q', name], cwd=repo)
        assert rc == 0, f'git rm {name} failed: {err}'
    for name, content in (files or {}).items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    await _commit_all(repo, f'work for task {task_id}')
    rc, _, err = await _run(['git', 'checkout', 'main'], cwd=repo)
    assert rc == 0, f'checkout main failed: {err}'
    rc, _, err = await _run(
        [
            'git', 'merge', '--no-ff',
            '-m', f'Merge task/{task_id} into main', f'task/{task_id}',
        ],
        cwd=repo,
    )
    assert rc == 0, f'merge failed: {err}'
    rc, sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    assert rc == 0, f'rev-parse failed: {err}'
    return sha.strip()


@pytest.mark.asyncio
class TestCommitEffectSurvival:
    """Threshold line-SURVIVAL replaces byte-identity (task 3116 part b).

    The predicate used to ask "does main still match the branch byte for
    byte?", which is a question about whether ANYONE has touched the files
    since — not about whether the branch's deliverable is still there.  On the
    full corpus (2827 ``Merge task/N into main`` commits, measured at main
    5bd7fd8489) that check reports effect_absent for 95.4% of all landings,
    a third of them within 24 hours of merging.  A predicate that returns the
    same answer for 95% of its population carries almost no information, and
    the condition is ABSORBING — byte-identity once lost is never restored —
    so each false False bought a full spurious dispatch (plan/verify/review, a
    bogus task_failure escalation, days blocked; ~5.80 USD across tasks
    3653/3640/3717).

    The replacement asks the honest question: do the branch's ADDED LINES
    still survive at main?  Verdict (constants pinned by test (f) below):

        aggregate survival >= 0.98
        AND every path with >= 25 added lines has per-file survival >= 0.90

    Every fixture here is SYNTHETIC and sits at survival exactly 1.0 or 0.0,
    so each case is unambiguous under ANY threshold in (0, 1) and no test
    silently encodes a guessed number.  The two MIXED cases (c) and (d) are
    the exceptions by necessity — they exist precisely to pin where the
    per-file guard and its floor sit relative to each other — and both state
    their arithmetic explicitly in the docstring.
    """

    async def test_additive_evolution_survives_the_task_3653_shape(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """THE DECISIVE MOTIVATING CASE, reconstructed synthetically.

        A merge lands +N/-0 into a file; main then ADDS further lines to that
        same file without touching any of the branch's.  Byte-identity is
        broken, so the pre-3116 predicate said effect_absent — but every added
        line is still literally there, so the effect plainly survived.

        This is the exact live shape that re-dispatched task 3653 and left it
        blocked four days: merge bd3d6f49b4 was +195/-0, additive edits landed
        15.5 hours later, and the real merge measures aggregate survival
        1.0000.  Mathematically 1.0 is guaranteed by construction here: a
        later commit that only appends can never remove an anchor line from
        main's line-set.

        ``diverged_paths`` is asserted NON-empty on a PRESENT verdict on
        purpose — byte-level divergence is still reported as a diagnostic, it
        is simply no longer decisive.
        """
        merge_sha = await _land_branch(
            git_repo, '3653', {'fileA.py': _numbered('branch', 6)},
        )
        (git_repo / 'fileA.py').write_text(
            _numbered('branch', 6) + _numbered('later', 40),
        )
        await _commit_all(git_repo, 'later additive evolution on main')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is True
        assert probe.failure is None
        assert probe.aggregate_survival == 1.0
        assert probe.diverged_paths == ('fileA.py',), (
            'byte-identity IS broken here — the path must still be reported '
            'as a diagnostic even though it no longer decides the verdict'
        )

    async def test_genuine_revert_is_still_rejected(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A real revert must still be caught — this is the task-1175 hole.

        The branch's added lines are removed wholesale by a later commit, so
        survival is exactly 0.0 and the verdict is False under any threshold.
        The failure code is the NEW ``'effect_not_survived'``, distinct from
        ``'paths_diverged'`` (which since part (b) means only "byte-identity
        broken" — a much weaker, no-longer-decisive fact).
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 10)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '1175',
            {'mod.py': _numbered('base', 10) + _numbered('deliverable', 40)},
        )
        (git_repo / 'mod.py').write_text(_numbered('base', 10))
        await _commit_all(git_repo, 'revert the deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is False
        assert probe.failure == 'effect_not_survived'
        assert probe.aggregate_survival == 0.0
        assert probe.diverged_paths == ('mod.py',)

    async def test_per_file_guard_vetoes_reverted_deliverable(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """THE PER-FILE GUARD BITES — b2's own objection, closed.

        b2 objected that a bare aggregate rule hides a reverted 20-line
        deliverable behind a 2000-line test file.  This is that shape:

            big_test.py    2000 added lines, untouched since  -> survival 1.00
            deliverable.py   30 added lines, fully reverted   -> survival 0.00
            aggregate = 2000/2030 = 0.9852  >= 0.98           -> PASSES

        So the aggregate rule alone would wave this through.  The per-file
        guard is what rejects it: deliverable.py carries 30 added lines, at or
        above the 25-line floor, and 0.00 < 0.90.  The assertion on
        ``aggregate_survival >= 0.98`` is load-bearing — it proves the GUARD
        bit and not the aggregate, which is the whole point of the case.

        On the real corpus this guard vetoes 40 merges that bare aggregate
        would have accepted, at a cost of 1.5 points of recovery.
        """
        await _seed_on_main(
            git_repo, {'deliverable.py': _numbered('base', 5)}, 'seed deliverable',
        )
        merge_sha = await _land_branch(
            git_repo, '2000',
            {
                'deliverable.py': _numbered('base', 5) + _numbered('gone', 30),
                'big_test.py': _numbered('kept', 2000),
            },
        )
        (git_repo / 'deliverable.py').write_text(_numbered('base', 5))
        await _commit_all(git_repo, 'revert only the deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is False
        assert probe.failure == 'effect_not_survived'
        assert probe.aggregate_survival is not None
        assert probe.aggregate_survival >= 0.98, (
            'the aggregate must PASS here — otherwise this case proves '
            'nothing about the per-file guard'
        )
        assert probe.worst_guarded_path == 'deliverable.py'
        assert probe.worst_guarded_survival == 0.0

    async def test_per_file_floor_protects_a_small_hot_file(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """THE FLOOR PROTECTS A SMALL HOT FILE — the task-3640 shape.

        A substantial deliverable survives intact while a small, frequently
        edited prose file the branch also touched is heavily rewritten:

            deliverable.py  1200 added lines, untouched  -> survival 1.00
            notes.md          20 added lines, rewritten  -> survival 0.00
            aggregate = 1200/1220 = 0.9836  >= 0.98      -> PASSES
            notes.md has 20 added lines < 25 floor       -> EXEMPT from guard

        Without the floor, a per-file rule rejects a motivating case: real
        merge ed56626ce0 (task 3640) has aggregate 0.9848 but per-file-MINIMUM
        0.6087, driven entirely by a 23-line hot SKILL.md.  25 is the SMALLEST
        floor that clears that anchor, keeping the guard as wide — as much
        veto power — as the anchors allow.

        ``notes.md`` is asserted present in ``diverged_paths`` to prove the
        floor is what saved this landing: the file genuinely did diverge.
        """
        await _seed_on_main(
            git_repo,
            {'deliverable.py': _numbered('base', 5), 'notes.md': _numbered('note', 5)},
            'seed deliverable and notes',
        )
        merge_sha = await _land_branch(
            git_repo, '3640',
            {
                'deliverable.py': _numbered('base', 5) + _numbered('kept', 1200),
                'notes.md': _numbered('note', 5) + _numbered('prose', 20),
            },
        )
        (git_repo / 'notes.md').write_text(_numbered('rewritten', 30))
        await _commit_all(git_repo, 'heavily rewrite the hot prose file')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is True
        assert probe.failure is None
        assert probe.aggregate_survival is not None
        assert probe.aggregate_survival >= 0.98
        assert 'notes.md' in probe.diverged_paths, (
            'notes.md genuinely diverged — the FLOOR is what saved this '
            'landing, not an absence of divergence'
        )

    async def test_probe_carries_the_structured_survival_facts(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The probe must carry WHY, not just THAT.

        The probe has to name the ratio measured, the thresholds and floor
        actually applied, and the worst offending guarded path.  An
        escalation that says only "effect absent" is what cost days of
        misdiagnosis twice.

        THIS test asserts the dataclass only.  That those fields actually
        reach the escalation body is a separate seam, pinned in
        ``test_landing_evidence.py`` by
        ``test_probe_carries_the_survival_facts_that_decided_it`` (threading
        through ``_record_effect_divergence``) and
        ``test_survival_measurement_is_rendered_not_just_carried``
        (rendering).  Stated explicitly because this docstring previously
        claimed ``format_unattributed_landing_detail`` "renders this
        verbatim" while nothing rendered it at all — the same
        prose-asserts-an-unimplemented-behaviour defect this task exists to
        remove.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 10)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '4242',
            {'mod.py': _numbered('base', 10) + _numbered('deliverable', 40)},
        )
        (git_repo / 'mod.py').write_text(_numbered('base', 10))
        await _commit_all(git_repo, 'revert the deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.added_lines_total == 40
        assert probe.aggregate_survival == 0.0
        assert probe.worst_guarded_path == 'mod.py'
        assert probe.worst_guarded_survival == 0.0
        assert probe.aggregate_threshold == _EFFECT_SURVIVAL_AGGREGATE_THRESHOLD
        assert probe.per_file_threshold == _EFFECT_SURVIVAL_PER_FILE_THRESHOLD
        assert (
            probe.per_file_min_added_lines
            == _EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES
        )

    async def test_repeated_added_lines_survive_only_as_often_as_main_kept_them(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Survival is a MULTISET intersection, not set membership.

        Every other fixture here uses ``_numbered``, whose lines are unique by
        construction — which is exactly why set membership looked correct.
        Real deliverables are not unique: a manifest gains 40 near-identical
        entries, a module gains 40 ``return None`` guards, a config gains a
        repeated import block.  Under set membership main retaining ONE copy
        scored ALL 40 as surviving, so a reverted deliverable cleared the 0.98
        aggregate.  That is a false ACCEPT, the one direction this check must
        never take.

        Here the anchor adds 40 identical lines and a later commit on main
        keeps exactly one of them.  Correct survival is 1/40 = 0.025.
        """
        await _seed_on_main(git_repo, {'manifest.txt': 'seed\n'}, 'seed manifest')
        repeated = 'entry = shared\n' * 40
        merge_sha = await _land_branch(
            git_repo, '9101', {'manifest.txt': 'seed\n' + repeated},
        )
        (git_repo / 'manifest.txt').write_text('seed\nentry = shared\n')
        await _commit_all(git_repo, 'revert all but one copy of the entry')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.added_lines_total == 40
        assert probe.aggregate_survival == pytest.approx(1 / 40), (
            'main kept ONE copy, so exactly one added line survived — set '
            'membership would have scored all 40 and accepted the landing'
        )
        assert probe.present is False
        assert probe.failure == 'effect_not_survived'

    async def test_main_renaming_the_deliverable_after_landing_reads_as_absent(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """KNOWN GAP, pinned so it is explicit rather than folklore.

        Survival is read PER PATH under the name the anchor used, so when a
        later commit on main simply MOVES the deliverable, ``git show
        <main>:<old path>`` fails, main's line multiset comes back None, and
        every added line counts as lost — even though all of them are present
        at main, intact, under the new name.

        This is a false POSITIVE (a spurious reject), i.e. the fail-safe
        direction, and it is a genuine member of the residual tail
        :meth:`describe_commit_effect_in_main` describes.  It is NOT closed
        here: resolving the path through ``git diff --name-status -M`` before
        the read would loosen the predicate, and every threshold in this
        module is calibrated against a full-corpus sweep taken WITHOUT that
        loosening.  Retuning is a measurement, not an edit.

        ``test_pure_rename_resolves_by_blob_not_line_set`` covers the mirror
        case — a rename performed by the ANCHOR — which is decided correctly.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 5)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '9102',
            {'mod.py': _numbered('base', 5) + _numbered('deliverable', 40)},
        )

        assert (await git_ops.describe_commit_effect_in_main(merge_sha)).present, (
            'precondition: the landing reads as present before the move'
        )

        rc, _, err = await _run(['git', 'mv', 'mod.py', 'renamed.py'], cwd=git_repo)
        assert rc == 0, f'rename on main failed: {err}'
        await _commit_all(git_repo, 'main moves the deliverable to a new path')

        assert _numbered('deliverable', 40) in (git_repo / 'renamed.py').read_text(), (
            'precondition: every added line is still at main, just moved'
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is False, (
            'CURRENT behaviour, deliberately pinned: a move by main reads as '
            'a total loss. Closing this needs rename resolution plus a '
            'corpus re-measurement, not a one-line edit'
        )
        assert probe.failure == 'effect_not_survived'
        assert probe.aggregate_survival == 0.0

    async def test_clean_paths_are_costed_in_one_batched_read(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Paths that did NOT diverge are read in ONE batch, not ~5 subprocesses
        each.

        This is the COMMON path — re-run for every landing candidate on every
        15s dispatch tick — and a clean landing touching many files used to
        pay a full ``git diff`` (plus, for a vacuous path, four existence/oid
        reads) for each one, all to learn a survival ratio that is 1.0 by
        construction.  The memo does not save it: a merge landing is exactly
        what advances main HEAD and invalidates every entry.

        Asserting the COMMAND COUNT is what pins it; the verdict assertions
        alone pass with the per-path loop restored.
        """
        await _seed_on_main(git_repo, {'seed.py': 'seed = 1\n'}, 'seed')
        files = {f'pkg/mod_{i:02d}.py': _numbered(f'body{i}', 30) for i in range(12)}
        merge_sha = await _land_branch(git_repo, '9103', files)

        with _git_command_spy() as recorded:
            probe = await git_ops.describe_commit_effect_in_main(merge_sha)
            cold = list(recorded)

        assert probe.present is True
        assert probe.added_lines_total == 12 * 30
        per_path_diffs = [
            cmd for cmd in cold
            if 'diff' in cmd and '--unified=0' in cmd and cmd[-2] == '--'
        ]
        assert len(per_path_diffs) <= 1, (
            f'12 non-diverged paths must not cost a diff each; saw '
            f'{len(per_path_diffs)} pathspec-scoped unified diffs'
        )
        assert len(cold) < 12, (
            f'the whole clean probe must cost well under one command per '
            f'touched path; saw {len(cold)}: {cold}'
        )


@pytest.mark.asyncio
class TestCommitEffectSurvivalVacuousCases:
    """ZERO-ADDED-LINES deliverables must not be waved through (task 3116 b3).

    An added-lines-survive predicate is TRIVIALLY TRUE for a branch that added
    no lines, so without a dedicated arm the detector silently becomes a NO-OP
    for a whole class of deliverables: pure deletions, file removals, renames,
    binaries, mode changes.  The amendment's words for that outcome are "the
    fix is a green light that proves nothing".

    The full corpus puts this class at 0.53% of merges (15 of 2822) — rare,
    but a silent always-True for a deletion-shaped deliverable is exactly the
    task-1175 clobber this gate exists to prevent, so rarity is not a reason
    to skip it.  A deletion that gets reverted is a REAL revert and must be
    caught; that is the whole point of the gate.

    Each arm is decided by the mechanism that actually applies to its shape:

        deleted path      still absent at main?          (presence)
        rename / binary   same blob oid at main?         (blob comparison)
        removed-only text removed lines still absent?    (line-set)

    Removed-line absence is used HERE AND ONLY HERE.  It is deliberately NOT a
    global conjunct on the survival path: corpus-wide only 73.0% of removed
    lines are still absent, and motivating merge 3640 has 18 of its 45 removed
    lines literally present again at main by short-common-line coincidence, so
    a global conjunct would reject a case this task exists to fix (b4).
    """

    async def test_pure_line_deletion_holds_then_is_restored(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A branch that ONLY removes lines: zero added lines throughout, so
        this can be decided only by whether the removed lines are still gone.

        Holding -> present.  Restored by a later commit -> absent: putting
        back what the deliverable deleted is a genuine revert.
        """
        await _seed_on_main(
            git_repo, {'mod.py': _numbered('base', 10)}, 'seed mod',
        )
        keep = ''.join(
            line + '\n' for line in _numbered('base', 10).split('\n')[:4] if line
        )
        merge_sha = await _land_branch(git_repo, '7001', {'mod.py': keep})

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is True, 'the deletion still holds at main'
        assert probe.aggregate_survival is None, (
            'no added lines were measured, so no survival ratio may be claimed'
        )

        (git_repo / 'mod.py').write_text(_numbered('base', 10))
        await _commit_all(git_repo, 'restore the deleted lines')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False
        assert probe.failure == 'vacuous_effect_absent'
        assert probe.vacuous_paths == ('mod.py',)

    async def test_file_deletion_holds_then_is_resurrected(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A branch whose deliverable IS a file removal.  Zero added lines, so
        the pre-b3 code measured nothing at all here.
        """
        await _seed_on_main(
            git_repo, {'obsolete.py': _numbered('old', 12)}, 'seed obsolete',
        )
        merge_sha = await _land_branch(git_repo, '7002', deletes=('obsolete.py',))

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is True, 'the file is still gone at main'

        (git_repo / 'obsolete.py').write_text(_numbered('old', 12))
        await _commit_all(git_repo, 'resurrect the deleted file')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False
        assert probe.failure == 'vacuous_effect_absent'
        assert 'obsolete.py' in probe.vacuous_paths

    async def test_pure_rename_resolves_by_blob_not_line_set(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A content-preserving rename must not be rescued by the identical
        content still sitting at the OLD path.

        MEASURED, and it corrected this test's original premise: git's rename
        detection collapses the touched set for a pure rename to the
        DESTINATION path alone (``diff --name-only`` reports only
        ``new_name.py``), and a path-scoped ``diff --unified=0`` cannot see
        the rename pair, so the destination reads as a plain 30-line ADD.  A
        pure rename is therefore NOT vacuous under this enumeration and never
        reaches the b3 arm — it is decided by ordinary line survival.

        That is still correct, and for a reason worth pinning: survival is
        measured PER PATH.  When the rename is undone, ``main:new_name.py``
        does not resolve at all, so its line set is empty and survival is 0.0
        no matter that the very same 30 lines are present at
        ``main:old_name.py``.  Per-path scoping is what stops content
        elsewhere in the tree from rescuing a reverted move; the assertion
        below on the old path's content is what would catch a future
        implementation that widened the line set beyond the path.
        """
        await _seed_on_main(
            git_repo, {'old_name.py': _numbered('body', 30)}, 'seed old_name',
        )
        merge_sha = await _land_branch(
            git_repo, '7003', renames=(('old_name.py', 'new_name.py'),),
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is True

        rc, _, err = await _run(
            ['git', 'mv', 'new_name.py', 'old_name.py'], cwd=git_repo,
        )
        assert rc == 0, f'rename revert failed: {err}'
        await _commit_all(git_repo, 'revert the rename')

        assert (git_repo / 'old_name.py').read_text() == _numbered('body', 30), (
            'precondition: every one of the moved lines is still present at '
            'main, just at the old path — this is what a path-blind line-set '
            'implementation would be fooled by'
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False, (
            'the rename was undone — identical line CONTENT at the old path '
            'must not read as the effect surviving'
        )
        assert probe.failure == 'effect_not_survived'
        assert probe.aggregate_survival == 0.0

    async def test_binary_blob_never_crashes_and_never_fakes_survival(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A binary deliverable.  ``git diff --unified=0`` emits "Binary files
        ... differ" and no + lines, so line survival is meaningless and must
        not be fabricated as 1.0.  Decoding the blob would raise
        UnicodeDecodeError inside _run, so the arm must never attempt it.
        """
        await _seed_on_main(
            git_repo, {'asset.bin': b'\x00\x01\x02seed'}, 'seed asset',
        )
        merge_sha = await _land_branch(
            git_repo, '7004', {'asset.bin': b'\x00\x01\x02delivered\xff'},
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is True
        assert probe.aggregate_survival is None, (
            'a binary contributes no measurable lines — reporting a survival '
            'ratio here would be a number that was never computed'
        )

        (git_repo / 'asset.bin').write_bytes(b'\x00\x01\x02clobbered\xfe')
        await _commit_all(git_repo, 'clobber the binary deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False
        assert probe.failure == 'vacuous_effect_absent'
        assert 'asset.bin' in probe.vacuous_paths

    async def test_content_lines_that_look_like_diff_headers_still_count(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A content line whose OWN TEXT starts with ``++`` is content, not a
        ``+++ b/<path>`` file header.

        ``git diff --unified=0`` prefixes every content line with exactly ONE
        '+'/'-' column, so a C ``++counter;`` statement renders as
        ``+++counter;`` and a SQL ``-- note`` comment renders as ``--- note``.
        Classifying by raw prefix discards both as headers.  Here that emptied
        the added-line set entirely and mis-routed a perfectly ordinary text
        deliverable to the VACUOUS arm, so survival was never measured at all.

        Real triggers are common: C/C++/Java/JS ``++i;``, SQL/Lua/Haskell
        ``--`` comments, TOML ``+++`` front matter, and ``.patch``/``.diff``
        fixture files.
        """
        await _seed_on_main(git_repo, {'mod.c': 'int seed;\n'}, 'seed mod.c')
        body = ''.join(f'++counter_{i};\n' for i in range(40))
        merge_sha = await _land_branch(
            git_repo, '7101', {'mod.c': 'int seed;\n' + body},
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.added_lines_total == 40, (
            'every ++-prefixed content line must be counted as added'
        )
        assert 'mod.c' not in probe.vacuous_paths, (
            'a 40-line text deliverable is not a zero-added-lines shape'
        )
        assert probe.aggregate_survival == 1.0
        assert probe.present is True

    async def test_revert_of_only_the_header_lookalike_lines_is_not_survival(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """THE FALSE ACCEPT.  A branch adds 30 ``++``-prefixed lines and 30
        ordinary ones; a later commit on main reverts ONLY the ``++`` half.

        Half the deliverable is gone, but if the ``++`` lines were never
        counted as added, the surviving half measures 1.0 and the gate marks
        the task done.  That is a false accept on the exact task-1175 revert
        class this check exists to catch — the one direction the primitive is
        documented never to take ('never claim an effect is present on
        doubt').
        """
        await _seed_on_main(git_repo, {'mod.c': 'int seed;\n'}, 'seed mod.c')
        looky = ''.join(f'++counter_{i};\n' for i in range(30))
        plain = ''.join(f'int plain_{i};\n' for i in range(30))
        merge_sha = await _land_branch(
            git_repo, '7102', {'mod.c': 'int seed;\n' + looky + plain},
        )

        # A later commit reverts ONLY the header-lookalike half.
        (git_repo / 'mod.c').write_text('int seed;\n' + plain)
        await _commit_all(git_repo, 'revert half the deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.added_lines_total == 60
        assert probe.aggregate_survival == pytest.approx(0.5), (
            'half the added lines are gone from main'
        )
        assert probe.present is False, (
            'a half-reverted deliverable must not read as a clean landing'
        )

    async def test_non_utf8_text_blob_is_fail_safe_not_a_crash(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A latin-1 text file has no NUL bytes, so git treats it as TEXT and
        ``git diff`` emits its raw bytes — which ``_run``'s strict
        ``.decode()`` cannot decode.

        Distinct from the binary case above, which uses NUL bytes and so only
        ever exercises git's ASCII "Binary files ... differ" output.  This one
        reaches the decode.  The contract is fail-safe throughout: any git
        error yields present=False, never a fabricated True and never an
        exception escaping into the dispatch gate.
        """
        await _seed_on_main(
            git_repo, {'t.txt': b'seed\n'}, 'seed t.txt',
        )
        merge_sha = await _land_branch(
            git_repo, '7103', {'t.txt': 'caf\xe9 na\xefve\n'.encode('latin-1')},
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is False
        assert probe.failure == 'diff_failed'

    async def test_vacuous_arm_and_text_arm_cannot_mask_each_other(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """MIXED branch — a text file with real added lines PLUS a deleted
        file.  Neither arm may override the other:

        - a surviving deletion must not rescue reverted text, and
        - surviving text must not rescue a resurrected deletion.

        Both directions are exercised, because a conservative-looking
        implementation can easily get one right and the other wrong.
        """
        await _seed_on_main(
            git_repo,
            {'obsolete.py': _numbered('old', 12), 'impl.py': _numbered('base', 5)},
            'seed obsolete and impl',
        )
        merge_sha = await _land_branch(
            git_repo, '7005',
            {'impl.py': _numbered('base', 5) + _numbered('feature', 40)},
            deletes=('obsolete.py',),
        )

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is True, 'both arms pass immediately after landing'

        # Direction 1: text reverted, deletion still holding.
        (git_repo / 'impl.py').write_text(_numbered('base', 5))
        revert_text = await _commit_all(git_repo, 'revert the text deliverable')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False, (
            'a surviving deletion must NOT mask reverted text'
        )
        assert probe.failure == 'effect_not_survived'

        # Direction 2: text restored, deletion resurrected.
        rc, _, err = await _run(
            ['git', 'revert', '--no-edit', revert_text], cwd=git_repo,
        )
        assert rc == 0, f'revert of the revert failed: {err}'
        (git_repo / 'obsolete.py').write_text(_numbered('old', 12))
        await _commit_all(git_repo, 'resurrect the deleted file')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert probe.present is False, (
            'surviving text must NOT mask a resurrected deletion'
        )
        assert probe.failure == 'vacuous_effect_absent'
        assert 'obsolete.py' in probe.vacuous_paths

    async def test_probe_distinguishes_a_vacuous_decision_from_a_survival_one(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The probe is rendered verbatim into the escalation a human reads,
        so it must never present a survival ratio it did not compute.

        An all-vacuous branch reports aggregate_survival None (undefined, not
        0.0 and not 1.0 — both would be assertions the code cannot support),
        names the paths the vacuous arm decided, and uses a failure code
        distinct from the survival path's 'effect_not_survived'.
        """
        await _seed_on_main(
            git_repo, {'obsolete.py': _numbered('old', 12)}, 'seed obsolete',
        )
        merge_sha = await _land_branch(git_repo, '7006', deletes=('obsolete.py',))
        (git_repo / 'obsolete.py').write_text(_numbered('old', 12))
        await _commit_all(git_repo, 'resurrect the deleted file')

        probe = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert probe.present is False
        assert probe.failure == 'vacuous_effect_absent'
        assert probe.failure != 'effect_not_survived'
        assert probe.aggregate_survival is None
        assert probe.added_lines_total == 0
        assert probe.worst_guarded_path is None
        assert probe.vacuous_paths == ('obsolete.py',)


@contextlib.contextmanager
def _git_command_spy():
    """Record every git command GitOps issues, delegating to the real ``_run``.

    Counting invocations through the module's ``_run`` seam is the only
    non-flaky way to assert a memo actually elided work: timing a subprocess
    round-trip on a loaded CI box measures the box, not the cache.
    """
    original_run = _run
    recorded: list[list[str]] = []

    async def recording_run(cmd, cwd=None, **kwargs):
        recorded.append(list(cmd))
        return await original_run(cmd, cwd=cwd, **kwargs)

    with patch('orchestrator.git_ops._run', side_effect=recording_run):
        yield recorded


@pytest.mark.asyncio
class TestCommitEffectProbeMemo:
    """The probe is memoized on (commit_sha, main_sha) (task 3116 b5).

    COST is a first-class constraint on part (b), not an afterthought.  The
    pre-3116 check was ONE ``git diff --quiet``; line survival needs a blob
    read plus a set comparison PER TOUCHED PATH.  The cheap byte-identity test
    cannot serve as a fast path either, because the full corpus measured 94.9%
    of merges failing it while their deliverables sit intact at main — so the
    expensive path is the COMMON path, re-run for every landing candidate on
    every ``idle_poll_secs`` (15s) dispatch tick.

    The KEY is the correctness core.  A memo keyed on ``commit_sha`` alone
    would freeze a verdict across exactly the event that changes the answer: a
    main HEAD advance.  Keying on the pair means a HEAD movement invalidates
    every entry by construction, and the value cached is the value computed
    against that HEAD.

    A warm hit still costs ONE command — ``git rev-parse main`` — because the
    memo cannot know whether HEAD moved without asking.  That single
    invocation is the pin used throughout this class: a cache hit issues
    exactly it and nothing else.
    """

    async def test_repeat_probe_at_same_main_head_issues_git_work_once(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(a) Two consecutive probes for the same commit at the same main
        HEAD return EQUAL probes, and the second issues no git work beyond the
        single HEAD resolution the key requires.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8001',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )

        with _git_command_spy() as recorded:
            first = await git_ops.describe_commit_effect_in_main(merge_sha)
            cold_cost = len(recorded)
            recorded.clear()
            second = await git_ops.describe_commit_effect_in_main(merge_sha)
            warm = list(recorded)

        assert first.present is True
        assert second == first, 'a warm hit must return the same verdict and facts'
        assert cold_cost > 1, (
            f'sanity: the cold probe must actually do git work, saw {cold_cost}'
        )
        assert warm == [['git', 'rev-parse', 'main']], (
            f'a warm hit must cost exactly the HEAD resolution, saw {warm}'
        )

    async def test_main_head_advance_invalidates_and_can_flip_the_verdict(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(b) THE correctness core: the memo must not survive the HEAD
        movement that changes the answer.

        Probe once while the deliverable is intact (present), advance main so
        it is reverted, probe again — the second call must RECOMPUTE and
        report absent.  A commit_sha-only key would serve the stale True
        forever, which is strictly worse than no memo: it would hand the
        dispatch gate a landing verdict for a deliverable that is gone.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8002',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )

        before = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert before.present is True

        (git_repo / 'mod.py').write_text(_numbered('base', 40))
        await _commit_all(git_repo, 'revert the deliverable on main')

        with _git_command_spy() as recorded:
            after = await git_ops.describe_commit_effect_in_main(merge_sha)
            recompute_cost = len(recorded)
            recorded.clear()
            again = await git_ops.describe_commit_effect_in_main(merge_sha)
            warm = list(recorded)

        assert after.present is False, 'the advance must be seen, not memoized away'
        assert after.failure == 'effect_not_survived'
        assert recompute_cost > 1, (
            f'a new HEAD must force real recomputation, saw {recompute_cost} commands'
        )
        assert again == after, 'the recomputed verdict is itself memoized'
        assert warm == [['git', 'rev-parse', 'main']]

    async def test_memo_drops_entries_keyed_on_a_superseded_main_head(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """The memo is BOUNDED: a HEAD advance invalidates every entry keyed
        on the old sha, so they are dropped rather than accumulated.

        The orchestrator holds one GitOps for the life of the process and
        probes on every 15s tick; an unbounded dict keyed on a moving HEAD is
        a slow leak that never gets collected.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8003',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )

        await git_ops.describe_commit_effect_in_main(merge_sha)
        old_main = await git_ops.get_main_sha()
        assert list(git_ops._effect_probe_memo) == [(merge_sha, old_main)]

        (git_repo / 'unrelated.md').write_text('later, unrelated work\n')
        await _commit_all(git_repo, 'unrelated advance on main')
        new_main = await git_ops.get_main_sha()
        await git_ops.describe_commit_effect_in_main(merge_sha)

        assert list(git_ops._effect_probe_memo) == [(merge_sha, new_main)], (
            'entries keyed on a superseded main sha must not accumulate'
        )

    async def test_distinct_commits_at_the_same_head_do_not_collide(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(c) Two commits probed at the same HEAD keep their own verdicts —
        one intact, one reverted — and neither is served the other's answer.
        """
        await _seed_on_main(
            git_repo,
            {'kept.py': _numbered('kept', 40), 'lost.py': _numbered('lost', 40)},
            'seed both files',
        )
        kept_sha = await _land_branch(
            git_repo, '8004',
            {'kept.py': _numbered('kept', 40) + _numbered('kept_new', 40)},
        )
        lost_sha = await _land_branch(
            git_repo, '8005',
            {'lost.py': _numbered('lost', 40) + _numbered('lost_new', 40)},
        )
        (git_repo / 'lost.py').write_text(_numbered('lost', 40))
        await _commit_all(git_repo, 'revert only task 8005 deliverable')

        kept_probe = await git_ops.describe_commit_effect_in_main(kept_sha)
        lost_probe = await git_ops.describe_commit_effect_in_main(lost_sha)

        assert kept_probe.present is True
        assert lost_probe.present is False
        assert kept_probe.anchor_sha != lost_probe.anchor_sha
        # And re-reading either one after the other was cached is unaffected.
        assert (await git_ops.describe_commit_effect_in_main(kept_sha)).present is True
        assert (await git_ops.describe_commit_effect_in_main(lost_sha)).present is False

    async def test_bool_wrapper_shares_the_memo_with_the_probe(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(d) The decision call (the bool) and the reject-path enrichment
        call (the probe) together cost ONE computation.

        This is what makes landing_evidence's decide-with-the-bool /
        enrich-with-the-probe split free — without a shared memo that split
        would double the cost of the gate's hottest check.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8006',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )

        with _git_command_spy() as recorded:
            probe = await git_ops.describe_commit_effect_in_main(merge_sha)
            recorded.clear()
            present = await git_ops.commit_effect_present_in_main(merge_sha)
            after_probe = list(recorded)

        assert present is probe.present
        assert after_probe == [['git', 'rev-parse', 'main']], (
            f'the bool must reuse the probe memo, saw {after_probe}'
        )

    async def test_probe_reuses_a_memo_warmed_by_the_bool_wrapper(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(d), other order: the bool warms the same memo the probe reads, so
        the enrichment call after a False decision is free too — which is the
        order landing_evidence actually uses.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8007',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )
        (git_repo / 'mod.py').write_text(_numbered('base', 40))
        await _commit_all(git_repo, 'revert the deliverable on main')

        with _git_command_spy() as recorded:
            present = await git_ops.commit_effect_present_in_main(merge_sha)
            recorded.clear()
            probe = await git_ops.describe_commit_effect_in_main(merge_sha)
            after_bool = list(recorded)

        assert present is False
        assert probe.present is False
        assert probe.failure == 'effect_not_survived'
        assert after_bool == [['git', 'rev-parse', 'main']], (
            f'the enrichment probe must reuse the bool\'s computation, '
            f'saw {after_bool}'
        )

    async def test_memo_is_per_instance_and_does_not_leak_across_gitops(
        self, git_ops: GitOps, git_config: GitConfig, git_repo: Path,
    ) -> None:
        """(e) The memo lives on the instance, not in a module global.

        A module-level cache would survive a config change — a different
        ``main_branch``, a different project_root — and answer for a
        repository it never measured.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8008',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )

        warmed = await git_ops.describe_commit_effect_in_main(merge_sha)
        other = GitOps(git_config, git_repo)
        assert other._effect_probe_memo == {}, 'a fresh instance starts cold'

        with _git_command_spy() as recorded:
            fresh = await other.describe_commit_effect_in_main(merge_sha)

        assert fresh == warmed
        assert len(recorded) > 1, (
            f'a second instance must recompute, not read a module global; '
            f'saw {len(recorded)} commands'
        )

    async def test_transient_git_failures_are_never_memoized(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A subprocess failure is NOT a repository fact and must not be
        pinned for the life of the current HEAD.

        The effect-absent condition is ABSORBING (byte-identity, once broken,
        is never restored), so a memoized transient failure means a guaranteed
        spurious full dispatch — plan/verify/review plus a task_failure
        escalation — rather than a self-healing re-check.  Only verdicts
        derived from repository CONTENT may be cached.
        """
        await _seed_on_main(git_repo, {'mod.py': _numbered('base', 40)}, 'seed mod')
        merge_sha = await _land_branch(
            git_repo, '8009',
            {'mod.py': _numbered('base', 40) + _numbered('added', 40)},
        )
        original_run = _run

        async def flaky_run(cmd, cwd=None, **kwargs):
            if cmd[:2] == ['git', 'merge-base']:
                return 128, '', 'fatal: simulated transient git failure'
            return await original_run(cmd, cwd=cwd, **kwargs)

        with patch('orchestrator.git_ops._run', side_effect=flaky_run):
            failed = await git_ops.describe_commit_effect_in_main(merge_sha)

        assert failed.present is False
        assert failed.failure == 'merge_base_unresolved'
        assert git_ops._effect_probe_memo == {}, (
            'a transient git failure must not be cached'
        )

        recovered = await git_ops.describe_commit_effect_in_main(merge_sha)
        assert recovered.present is True, (
            'the next tick must re-measure, not replay the cached failure'
        )

    async def test_memo_evicts_the_oldest_entry_at_the_bound(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """(f) The FIFO bound actually holds, and drops the OLDEST entry.

        Every other test in this class exercises the memo's correctness
        machinery; this one covers the only branch that enforces its stated
        SIZE bound.  It needs its own test precisely because the memo is a
        pure optimization: evicting the newest entry, or an off-by-one that
        drops the entry just inserted, leaves every functional test in this
        file green while the bound silently stops holding or the cache stops
        caching.

        The bound is patched down to 2 rather than probing 257 commits — the
        branch under test is ``len(memo) >= _EFFECT_PROBE_MEMO_MAX_ENTRIES``,
        and it does not care what the constant is.  All three probes run at
        ONE fixed main HEAD so the whole-memo staleness clear (a different
        mechanism, covered above) cannot be what does the dropping.
        """
        await _seed_on_main(
            git_repo,
            {'a.py': _numbered('a', 30), 'b.py': _numbered('b', 30),
             'c.py': _numbered('c', 30)},
            'seed three files',
        )
        shas = [
            await _land_branch(
                git_repo, f'85{i:02d}',
                {name: _numbered(name[0], 30) + _numbered(f'add{i}', 30)},
            )
            for i, name in enumerate(('a.py', 'b.py', 'c.py'))
        ]
        main_sha = await git_ops.get_main_sha()
        assert main_sha

        with patch('orchestrator.git_ops._EFFECT_PROBE_MEMO_MAX_ENTRIES', 2):
            for sha in shas:
                await git_ops.describe_commit_effect_in_main(sha)

        assert list(git_ops._effect_probe_memo) == [
            (shas[1], main_sha), (shas[2], main_sha),
        ], (
            'the bound must hold at 2 and the OLDEST key must be the one '
            'dropped — the newest probe must still be cached'
        )


@pytest.mark.asyncio
class TestFindTaskCitationCommit:
    """Real-git tests for GitOps.find_task_citation_commit (task 2675 FIX 2).

    git's ``--grep`` applies ``^``/``$`` per LINE across the whole commit
    message, not just the subject line.  DEFAULT_COMMIT_CITATION_PATTERN's
    alternatives are subject-shaped (``^(merge|impl|...)...`` /
    ``^Merge task/{tid} into ``), but a BODY line that happens to start
    with a conventional-commit token, or a body line of prose that itself
    starts with ``Merge task/{tid} into ``, also satisfies those
    line-anchored alternatives — creating a false citation from body
    prose that was never meant to be one.  The consumer must constrain
    matching to the SUBJECT line only.

    RED cases (a)/(b): a commit whose subject is innocuous but whose body
    contains a line matching one of the pattern's alternatives must
    return None (no citation) — this fails today (returns that commit's
    sha, since git's ``--grep`` matched the body line).

    GUARD cases (c)/(d): a genuine subject citation (the canonical no-ff
    merge subject, or a conventional-commit subject) must still return
    that commit's sha, both before and after the fix — pins no
    regression on the legitimate citation shapes.

    Ordering guard (e): the walk-order-plus-subject-retest interaction
    introduced by dropping ``--max-count=1`` — a NEWER commit whose BODY
    (not subject) matches the coarse ``--grep`` pre-filter must not
    shadow an OLDER commit with a genuine SUBJECT citation; the result
    must still be the older commit's sha. This is precisely the
    ordering guarantee documented on ``find_task_citation_commit``
    ("a body-only false match on a newer commit can never shadow an
    older genuine subject citation"), combining the RED shape from
    (a)/(b) with the GUARD shape from (c)/(d) in one history so a
    regression that returned the newer body-only sha, or that stopped
    at the first ``--grep`` hit instead of walking to the first
    SUBJECT match, would fail here while still passing (a)-(d) in
    isolation.

    Fail-safe guard (f): an override ``pattern_template`` that is not a
    valid Python ``re`` pattern must return None and log a WARNING
    rather than raise ``re.error``.
    """

    async def test_none_when_only_body_has_conventional_token_mentioning_task(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Subject is innocuous; a BODY line starts with a
        conventional-commit token ('fix') and separately mentions
        task/1175 later in the same line — today's full-message,
        per-line ``--grep`` matches that body line as a citation.
        Subject-anchored matching must return None.
        """
        (git_repo / 'unrelated.py').write_text('cleanup\n')
        await _run(['git', 'add', 'unrelated.py'], cwd=git_repo)
        rc, _, err = await _run(
            [
                'git', 'commit',
                '-m', 'chore: cleanup unrelated thing',
                '-m', 'fix the lingering task/1175 crash',
            ],
            cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') is None

    async def test_none_when_only_body_has_merge_prose_mentioning_task(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Subject is innocuous; a BODY line reads like merge prose
        ('Merge task/1175 into main was reverted') — today's
        full-message, per-line ``--grep`` matches ``^Merge task/{tid}
        into `` against that body line as a citation. Subject-anchored
        matching must return None.
        """
        (git_repo / 'notes.py').write_text('notes\n')
        await _run(['git', 'add', 'notes.py'], cwd=git_repo)
        rc, _, err = await _run(
            [
                'git', 'commit',
                '-m', 'chore: notes',
                '-m', 'Merge task/1175 into main was reverted',
            ],
            cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') is None

    async def test_returns_sha_for_genuine_merge_subject(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A genuine canonical no-ff merge subject ``Merge task/1175 into
        main`` still yields that commit's sha — positive guard for the
        merge-marker citation shape.
        """
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/1175'], cwd=git_repo)
        assert rc == 0, f'checkout task/1175 failed: {err}'
        (git_repo / 'deliverable.py').write_text('deliverable\n')
        await _run(['git', 'add', 'deliverable.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'add deliverable'], cwd=git_repo)
        assert rc == 0, f'deliverable commit failed: {err}'

        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/1175', '-m', 'Merge task/1175 into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge failed: {err}'
        rc, merge_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        merge_sha = merge_sha.strip()

        assert await git_ops.find_task_citation_commit('1175') == merge_sha

    async def test_returns_sha_for_conventional_commit_subject(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """A conventional-commit subject ``impl(1175): add thing`` still
        yields that commit's sha — positive guard for the
        conventional-commit citation shape.
        """
        (git_repo / 'thing.py').write_text('thing\n')
        await _run(['git', 'add', 'thing.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'impl(1175): add thing'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'
        rc, commit_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        commit_sha = commit_sha.strip()

        assert await git_ops.find_task_citation_commit('1175') == commit_sha

    async def test_returns_sha_for_hash_paren_citation(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B (task 2870): a subject citing the task as ``(#1175)`` — a
        capitalized, non-prefix leading word so it does NOT match the
        conventional-commit alternatives — still yields that commit's sha
        via the widened prefix-independent ``\\(#?{tid}\\)`` alternative.
        """
        (git_repo / 'a.py').write_text('a\n')
        await _run(['git', 'add', 'a.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Fix the bug (#1175)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'
        rc, commit_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') == commit_sha.strip()

    async def test_returns_sha_for_bare_paren_citation(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B (task 2870): a subject citing the task as a bare ``(1175)``
        still yields that commit's sha via the ``\\(#?{tid}\\)`` alternative
        (the ``#`` is optional). Leading word ``Cleanup`` is not a
        conventional-commit prefix token, so this is genuinely new.
        """
        (git_repo / 'b.py').write_text('b\n')
        await _run(['git', 'add', 'b.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Cleanup pass (1175)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'
        rc, commit_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') == commit_sha.strip()

    async def test_returns_sha_for_task_word_paren_citation(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B (task 2870): a subject citing the task as ``(task 1175)``
        (a space, not the ``task/1175`` slash form the original pattern
        required) still yields that commit's sha via the widened
        ``\\(task {tid}\\)`` alternative. Leading word ``Handle`` is not a
        conventional-commit prefix token.
        """
        (git_repo / 'c.py').write_text('c\n')
        await _run(['git', 'add', 'c.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Handle the edge case (task 1175)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'
        rc, commit_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') == commit_sha.strip()

    async def test_returns_sha_for_resolve_prefixed_paren_citation(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B (task 2870): a ``resolve:``-prefixed subject (``resolve`` is
        NOT in the conventional-commit prefix token list) that cites the task
        in parens is rescued by the prefix-independent, unanchored
        ``\\(#?{tid}\\)`` alternative — confirming the widening is not tied to
        the ``^(prefix)`` conventional-commit head.
        """
        (git_repo / 'd.py').write_text('d\n')
        await _run(['git', 'add', 'd.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'resolve: patch the thing (#1175)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'
        rc, commit_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') == commit_sha.strip()

    async def test_none_for_paren_citation_with_superstring_id(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B boundary guard (task 2870): the literal ``\\(``...``\\)``
        right-boundary prevents a substring overlap — a subject citing
        ``(11750)`` must NOT be returned for task ``1175``. The closing
        paren is the exact numeric boundary, so no ``\\b`` is needed. (Passes
        both before AND after the widening — a regression guard against a
        too-greedy alternative.)
        """
        (git_repo / 'e.py').write_text('e\n')
        await _run(['git', 'add', 'e.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'note about (11750)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') is None

    async def test_none_for_paren_citation_with_left_superstring_id(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B boundary guard (task 2870), symmetric LEFT-side case: the
        literal ``\\(`` left-boundary prevents a substring overlap — a
        subject citing ``(21175)`` must NOT be returned for task ``1175``.
        The opening paren must sit immediately before the id, so a longer
        number that merely ENDS in ``1175`` cannot match. Complements
        ``test_none_for_paren_citation_with_superstring_id`` (the right-side
        ``(11750)`` case); together they pin BOTH literal-paren boundaries.
        """
        (git_repo / 'f.py').write_text('f\n')
        await _run(['git', 'add', 'f.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'note about (21175)'], cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') is None

    async def test_none_when_only_body_has_paren_citation(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """FIX-B subject-only guard (task 2870): the widened unanchored paren
        alternatives (``\\(#?{tid}\\)`` / ``\\(task {tid}\\)``) are re-applied
        to the SUBJECT ONLY, exactly like the pre-existing alternatives. A
        commit whose subject is innocuous but whose BODY carries a bare
        ``(#1175)`` paren citation satisfies the coarse per-line ``--grep``
        pre-filter, yet must return None because the subject-anchored re-test
        rejects the body-only match. Pins that widening the pattern did NOT
        open a body-only false-citation hole via the new paren alternatives
        (the paren-form analogue of
        ``test_none_when_only_body_has_conventional_token_mentioning_task``).
        """
        (git_repo / 'g.py').write_text('g\n')
        await _run(['git', 'add', 'g.py'], cwd=git_repo)
        rc, _, err = await _run(
            [
                'git', 'commit',
                '-m', 'Documentation tweak after landing',
                '-m', 'follow-up to (#1175)',
            ],
            cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        assert await git_ops.find_task_citation_commit('1175') is None

    async def test_returns_older_subject_citation_when_newer_commit_only_matches_body(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Ordering guard: an OLDER commit with a genuine SUBJECT citation
        must win even when a NEWER commit's BODY (not subject) separately
        satisfies the coarse ``--grep`` pre-filter.

        This pins the exact walk-order-plus-subject-retest interaction
        that dropping ``--max-count=1`` introduces: git-log yields the
        newer commit first (most-recent-first order), but its subject
        (``chore: notes``) does not match, so it must be skipped in
        favor of the older commit's genuine ``impl(1175): add thing``
        subject. A regression that returned the newer body-only match
        (e.g. reverting to a bare ``--grep --max-count=1`` without the
        subject post-filter, or one that stopped at the first ``--grep``
        hit instead of continuing the walk) would return the NEWER
        commit's sha here and fail, even though it would still pass the
        independent RED cases (a)/(b) and GUARD cases (c)/(d) above.
        """
        (git_repo / 'thing.py').write_text('thing\n')
        await _run(['git', 'add', 'thing.py'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'impl(1175): add thing'], cwd=git_repo,
        )
        assert rc == 0, f'older commit failed: {err}'
        rc, older_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        older_sha = older_sha.strip()

        (git_repo / 'notes.py').write_text('notes\n')
        await _run(['git', 'add', 'notes.py'], cwd=git_repo)
        rc, _, err = await _run(
            [
                'git', 'commit',
                '-m', 'chore: notes',
                '-m', 'Merge task/1175 into main was reverted',
            ],
            cwd=git_repo,
        )
        assert rc == 0, f'newer commit failed: {err}'
        rc, newer_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0, f'rev-parse failed: {err}'
        newer_sha = newer_sha.strip()
        assert newer_sha != older_sha

        result = await git_ops.find_task_citation_commit('1175')
        assert result == older_sha, (
            f'expected the OLDER genuine-subject commit {older_sha!r}, '
            f'got {result!r} (newer body-only commit is {newer_sha!r})'
        )

    async def test_none_and_warns_for_uncompilable_pattern_template(
        self, git_ops: GitOps, caplog,
    ) -> None:
        """An override ``pattern_template`` that fails to compile as a
        Python ``re`` pattern is treated as fail-safe no-citation:
        returns None and logs a WARNING, mirroring the prior
        git-error-means-None behavior, rather than raising ``re.error``.
        """
        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.find_task_citation_commit(
                '1175', pattern_template='^(unterminated',
            )

        assert result is None
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('pattern_template' in r.getMessage() for r in warnings), (
            f'Expected a WARNING mentioning pattern_template for the '
            f'uncompilable override. All warnings: {[r.getMessage() for r in warnings]}'
        )


@pytest.mark.asyncio
class TestMergeSubjectContract:
    """End-to-end contract: the merge subject written to main by merge_to_main
    equals format_merge_subject output, and find_merge_marker locates that commit.

    If either the writer or reader drifts from format_merge_subject (e.g. an inline
    f-string replaces the helper call with a different format), at least one of
    the two roundtrip assertions will fail.
    """

    async def test_merge_subject_roundtrip(
        self, git_ops: GitOps
    ) -> None:
        """Assert the on-main subject equals format_merge_subject output and that
        find_merge_marker returns the same SHA.
        """
        tid = 'contract-1'
        full_branch = f'task/{tid}'

        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        result = await git_ops.merge_to_main(wt_info.path, tid)
        assert result.success
        assert result.merge_commit is not None
        assert result.merge_worktree is not None

        adv = await git_ops.advance_main(result.merge_commit)
        assert adv.result == 'advanced'

        await git_ops.cleanup_merge_worktree(result.merge_worktree)
        await git_ops.cleanup_worktree(wt_info.path, tid)

        # End-to-end roundtrip: the subject on main must equal helper output
        _, subject, _ = await _run(
            ['git', 'log', '--format=%s', '-n', '1', result.merge_commit],
            cwd=git_ops.project_root,
        )
        assert subject == format_merge_subject(full_branch, git_ops.config.main_branch)

        # find_merge_marker must locate the same commit
        marker_sha = await git_ops.find_merge_marker(full_branch)
        assert marker_sha == result.merge_commit


@pytest.mark.asyncio
class TestRunWorktreeMissing:
    """``_run`` raises typed :class:`WorktreeMissing` for deleted cwd.

    Distinguishes a deleted task worktree (recoverable race) from a
    PATH-missing binary (real bug).
    """

    async def test_deleted_cwd_raises_worktree_missing(self, tmp_path: Path) -> None:
        missing = tmp_path / 'gone'
        # Path does not exist — pre-flight should classify it.
        with pytest.raises(WorktreeMissing) as exc:
            await _run(['git', 'status'], cwd=missing)
        assert exc.value.path == missing
        assert isinstance(exc.value, FileNotFoundError)

    async def test_missing_binary_raises_plain_filenotfound(
        self, tmp_path: Path
    ) -> None:
        # cwd exists, but the binary does not — must be plain FileNotFoundError,
        # not WorktreeMissing.
        with pytest.raises(FileNotFoundError) as exc:
            await _run(['definitely-not-a-real-binary-xyz'], cwd=tmp_path)
        assert not isinstance(exc.value, WorktreeMissing)

    async def test_no_cwd_does_not_classify(self) -> None:
        # cwd=None — pre-flight is skipped; missing binary surfaces as plain.
        with pytest.raises(FileNotFoundError) as exc:
            await _run(['definitely-not-a-real-binary-xyz'])
        assert not isinstance(exc.value, WorktreeMissing)


async def _wait_for_child_pid(
    pid_file: Path, *, timeout: float = 30.0, interval: float = 0.1,
) -> int:
    """Poll for *pid_file* to appear and return its pid.

    The child writes its pid to a sibling ``<path>.tmp`` file and
    ``os.replace()``s it into place, so the *moment* ``pid_file.exists()``
    the file is guaranteed to hold complete, parseable content — no window
    where the parent can observe a just-created-but-empty file (the old
    ``open(path, 'w').write(...)`` pattern raced ``open``'s truncate against
    the buffered ``write``) nor a torn/partial read of an in-progress write
    (task 3851). Mirrors the monotonic-deadline + ``timeout``/``interval``
    convention used by ``wait_for_pgid_file`` in
    test_laptop_warm_verify_boundary.py.

    After task 4109, this poll is the sole remaining startup-timing bound in
    ``TestRunCancellationReapsChild``. ``timeout`` here is a diagnostic
    CEILING, not a deadline that must be beaten: the loop returns the
    instant ``pid_file`` exists, so the value is paid only when the child
    genuinely never starts. It is kept well under the 60s
    ``timeout``/``timeout_method = "thread"`` cap configured in
    ``orchestrator/pyproject.toml``, so a genuine never-started child surfaces
    as this function's own ``pytest.fail`` message below, not a generic
    thread-method kill. Contrast ``_assert_child_reaped``'s 5.0s, which is
    deliberately left unwidened — that is an ASSERTION window (prompt
    reaping is the property under test), not an arrange wait.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pid_file.exists():
            with contextlib.suppress(ValueError):
                return int(pid_file.read_text().strip())
        await asyncio.sleep(interval)
    pytest.fail(
        f'child never wrote its pid to {pid_file} within {timeout}s (it may '
        'never have started, or was killed before it could flush the pid '
        'write)'
    )


async def _assert_child_reaped(
    child_pid: int, *, timeout: float = 5.0, interval: float = 0.1,
) -> None:
    """Poll until *child_pid* is gone; fail if it outlives *timeout*."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(interval)
    pytest.fail(f'child pid {child_pid} was not reaped after cancellation')


# Cancellation timeout for the wait_for-shaped caller in
# TestRunCancellationReapsChild. NOT a tuned threshold: the child sleeps 60s
# AFTER publishing its pid, and _start_hung_child does not return until that
# pid is on disk, so this value only has to be SHORTER than 60s (a ~1200x
# margin). It fails safe — a slower box makes the timeout MORE likely to
# fire, never less. Contrast the single 5.0s deadline this replaced, which
# had to do both jobs at once and was tuned down to 0/40 misses on one box
# rather than eliminated (task 4109).
#
# A cancel landing while _run is still inside create_subprocess_exec's
# post-fork setup is closed structurally (task 6346):
# shared/src/shared/git_async.py::_spawn_session_leader shields the spawn and
# kills what it forked.
_CANCEL_TIMEOUT = 0.05


async def _start_hung_child(
    pid_file: Path, *, startup_delay: float = 0.0,
) -> tuple[asyncio.Task[tuple[int, str, str]], int]:
    """Spawn a child that publishes its pid then sleeps, and confirm it started.

    The single spawn-and-confirm arrange path shared by both tests in
    ``TestRunCancellationReapsChild``. Returns only once the child has
    PUBLISHED its pid, so the caller's cancellation is guaranteed to hit a
    live child and no caller-side timeout has to cover interpreter startup
    (task 4109). ``startup_delay`` exists so the contract guard can inject a
    startup slower than any caller timeout.
    """
    script = (
        'import os, time\n'
        f'time.sleep({startup_delay!r})\n'
        f"tmp = {str(pid_file)!r} + '.tmp'\n"
        "open(tmp, 'w').write(str(os.getpid()))\n"
        # Atomic tmp-write + rename — see _wait_for_child_pid (task 3851).
        f"os.replace(tmp, {str(pid_file)!r})\n"
        'time.sleep(60)\n'
    )
    task = asyncio.ensure_future(_run(['python3', '-c', script]))
    try:
        child_pid = await _wait_for_child_pid(pid_file)
    except BaseException:
        # Drive the cancellation to completion rather than just scheduling
        # it: _wait_for_child_pid's pytest.fail() raises a BaseException, and
        # if we returned immediately after task.cancel() the event loop would
        # never get a turn to run _run's own except BaseException: proc.kill()
        # + await proc.wait() cleanup. Without this await, a genuine
        # never-started-child diagnostic would itself leak the orphan
        # sleeping child this test class exists to catch (task 4109).
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        raise
    return task, child_pid


@pytest.mark.asyncio
class TestHungChildHelperContract:
    """Contract for the ``_start_hung_child`` arrange helper.

    Pins that the helper's arrange phase is deadline-independent: it waits
    for the observable fact of the child's pid landing on disk, however long
    interpreter startup takes, rather than racing a fixed clock (task 4109).
    """

    async def test_returns_only_after_pid_published_and_alive(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / 'child.pid'
        # 4x _CANCEL_TIMEOUT (0.05s) — the discriminating leg. A helper that
        # folded the spawn into any sub-second fixed deadline, or that
        # returned before the pid was published, fails the assertions below
        # here. This is the slow-interpreter-startup condition the old fixed
        # 5.0s deadline could only cover probabilistically, applied
        # deterministically instead of hoped for.
        task, child_pid = await _start_hung_child(pid_file, startup_delay=0.2)

        try:
            assert pid_file.read_text().strip() == str(child_pid), (
                f'pid_file contents {pid_file.read_text().strip()!r} do not '
                f'match the pid the helper returned ({child_pid!r}) — the '
                'returned pid must be the one the child actually published, '
                'not a guess'
            )

            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                pytest.fail(
                    f'child pid {child_pid} is not alive immediately after '
                    '_start_hung_child returned — any cancellation the '
                    'caller drives next would race a child that may already '
                    'be gone'
                )

            assert not task.done(), (
                'task is already done right after _start_hung_child '
                'returned — the _run future must still be pending inside '
                'await proc.communicate() so cancelling it exercises the '
                'kill+reap path under test rather than an already-completed '
                'no-op'
            )
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _assert_child_reaped(child_pid)


@pytest.mark.asyncio
class TestRunCancellationReapsChild:
    """``_run`` kills+reaps the spawned child on cancellation (task 2608).

    Regression coverage for the orphan-process leak: a caller wrapping
    ``_run`` in ``asyncio.wait_for(..., timeout=...)`` (as
    delivered_checks.py's ``_run_script_check`` does for script-kind
    delivered checks) cancels the ``await proc.communicate()`` inside
    ``_run`` on timeout. Before the fix, the spawned child kept running as
    an orphan with its stdout/stderr pipes open, leaking a process + FDs on
    every scheduler sweep for a persistently-hung script.

    Both tests below arrange through ``_start_hung_child``, which returns
    only once the child has published its pid, so neither cancellation path
    depends on interpreter-startup timing (task 4109).
    """

    async def test_timeout_kills_and_reaps_hung_child(self, tmp_path: Path) -> None:
        pid_file = tmp_path / 'child.pid'
        task, child_pid = await _start_hung_child(pid_file)

        # The wait_for-shaped caller this test exists to model
        # (delivered_checks._run_script_check) — but driven against an
        # ALREADY-STARTED future. The child is confirmed alive before the clock
        # starts, so _CANCEL_TIMEOUT does not have to cover interpreter startup;
        # it only has to be shorter than the child's 60s sleep. That removed a
        # fixed 5.0s from every run and the load-sensitive miss with it (task 4109).
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=_CANCEL_TIMEOUT)

        # The cancelled _run must have killed + reaped the child — no zombie,
        # no orphan still sleeping.
        await _assert_child_reaped(child_pid)

    async def test_cancelled_error_kills_and_reaps_child(self, tmp_path: Path) -> None:
        pid_file = tmp_path / 'child.pid'
        task, child_pid = await _start_hung_child(pid_file)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await _assert_child_reaped(child_pid)


def _write_stored_title(worktree: Path, title: str) -> None:
    """Write a ``.task/metadata.json`` carrying ``title`` into *worktree*."""
    task_dir = worktree / '.task'
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / 'metadata.json').write_text(
        json.dumps({'title': title, 'task_id': worktree.name})
    )


def _write_sibling_stored_title(worktree_base: Path, name: str, title: str) -> None:
    """Write a sibling ``.task-meta/<name>/metadata.json`` carrying *title*.

    Cold-path analogue of :func:`_write_stored_title`: on the cold path the
    worktree directory does not exist (only the branch survives), so
    :func:`~orchestrator.worktree_identity.read_worktree_title` can only read
    the SIBLING ``<worktree_base>/.task-meta/<name>`` root (which survives
    ``cleanup_worktree``'s removal of the worktree dir), not an in-worktree
    ``.task`` sidecar.
    """
    meta_root = TaskArtifacts.meta_root_for(worktree_base, name)
    meta_root.mkdir(parents=True, exist_ok=True)
    (meta_root / 'metadata.json').write_text(
        json.dumps({'title': title, 'task_id': name})
    )


@pytest.mark.asyncio
class TestWorktreeReuseIdentityGuard:
    """Fix C reuse path — create_worktree(expected_title=...) quarantines a
    recycled-id worktree instead of reusing it for the wrong task."""

    async def test_reuse_when_title_matches(self, git_ops: GitOps):
        info = await git_ops.create_worktree('reuse-match')
        _write_stored_title(info.path, 'Build the frobnicator')

        info2 = await git_ops.create_worktree(
            'reuse-match', expected_title='Build the frobnicator',
        )
        assert info2.path == info.path  # reused, not recreated
        assert not git_ops.quarantine_base.exists()  # nothing quarantined

    async def test_quarantine_and_fresh_create_on_mismatch(self, git_ops: GitOps):
        info = await git_ops.create_worktree('recycled')
        _write_stored_title(info.path, 'Trajectory beta: spline solver')
        # A tracked file that belongs to the WRONG (orphaned) task.
        (info.path / 'spline.rs').write_text('fn solve() {}\n')
        await git_ops.commit(info.path, 'trajectory WIP')

        info2 = await git_ops.create_worktree(
            'recycled', expected_title='Cycle-breaker beta: dedup edges',
        )

        # Fresh worktree at the original path, WITHOUT the orphan's file.
        assert info2.path == info.path
        assert info2.path.exists()
        assert (info2.path / 'README.md').exists()
        assert not (info2.path / 'spline.rs').exists()

        # The orphan was relocated to the sibling quarantine base, file intact.
        assert git_ops.quarantine_base.exists()
        quarantined = list(git_ops.quarantine_base.glob('recycled-*'))
        assert len(quarantined) == 1
        assert (quarantined[0] / 'spline.rs').exists()

    async def test_mismatch_stamps_the_live_plan_with_the_stored_title(
        self, git_ops: GitOps,
    ):
        info = await git_ops.create_worktree('recycled-plan')
        _write_stored_title(info.path, 'Trajectory beta: spline solver')
        live = TaskArtifacts.for_task(info.path, 'recycled-plan')
        live.task_root.mkdir(parents=True)
        live.write_plan({'task_id': 'recycled-plan', 'title': 'Cycle-breaker beta: dedup edges', 'steps': []})
        plan_before = live.read_plan()
        assert plan_before is not None

        await git_ops.create_worktree(
            'recycled-plan', expected_title='Cycle-breaker beta: dedup edges',
        )

        (parking,) = git_ops.quarantine_base.glob('recycled-plan-*')
        assert json.loads((parking / '.task' / 'plan.json').read_text()) == plan_before
        (entry,) = live.read_plan()['_quarantined_from']
        assert entry['reason'] == 'reuse-identity-mismatch'
        assert entry['stored_title'] == 'Trajectory beta: spline solver'
        assert entry['parking'] == str(parking)

    async def test_none_expected_title_skips_guard(self, git_ops: GitOps):
        info = await git_ops.create_worktree('reuse-noguard')
        _write_stored_title(info.path, 'Original task')

        # expected_title omitted → guard skipped → reused despite any mismatch.
        info2 = await git_ops.create_worktree('reuse-noguard')
        assert info2.path == info.path
        assert not git_ops.quarantine_base.exists()

    async def test_mismatch_relocates_foreign_meta_root_to_quarantine(
        self, git_ops: GitOps,
    ):
        """Mirrors TestColdReattachIdentityGuard's
        test_cold_reattach_mismatch_clears_foreign_meta_root: a confirmed
        identity mismatch on the REUSE path must also relocate the foreign
        sibling .task-meta/<id> root alongside the quarantined worktree —
        not just quarantine the branch. Otherwise the deleted task's
        plan.json survives at the old path and workflow.py's plan-resume
        adopts it onto the NEW task; and if it were merely deleted instead
        of relocated, an operator inspecting the quarantined worktree later
        would have no record of which task it belonged to."""
        task_id = 'reuse-clears-meta'
        info = await git_ops.create_worktree(task_id)
        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, task_id)
        _write_sibling_stored_title(
            git_ops.worktree_base, task_id, 'Trajectory beta: spline solver',
        )
        (meta / 'plan.json').write_text(json.dumps({
            'task_id': task_id,
            'title': 'Trajectory beta: spline solver',
            'steps': [],
            'confirmed': True,
        }))
        (info.path / 'spline.rs').write_text('fn solve() {}\n')
        await git_ops.commit(info.path, 'trajectory WIP')

        await git_ops.create_worktree(
            task_id, expected_title='Cycle-breaker beta: dedup edges',
        )

        assert not (meta / 'plan.json').exists(), (
            "the deleted task's plan.json must not survive at the old path"
        )
        quarantined = list(git_ops.quarantine_base.glob(f'{task_id}-*'))
        assert len(quarantined) == 1
        relocated_meta = TaskArtifacts.meta_root_for(
            git_ops.quarantine_base, quarantined[0].name,
        )
        assert (relocated_meta / 'plan.json').exists(), (
            'the sidecar must be relocated alongside the quarantined '
            'worktree, not deleted'
        )

    async def test_match_preserves_meta_root(self, git_ops: GitOps):
        """A same-task resume (matching title) must keep its own
        .task-meta artifacts in place — _relocate_foreign_meta_root must
        never be invoked on a same-task reuse route."""
        task_id = 'reuse-preserves-meta'
        await git_ops.create_worktree(task_id)
        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, task_id)
        _write_sibling_stored_title(
            git_ops.worktree_base, task_id, 'Build the frobnicator',
        )
        (meta / 'plan.json').write_text(json.dumps({
            'task_id': task_id,
            'title': 'Build the frobnicator',
            'steps': [],
            'confirmed': True,
        }))

        await git_ops.create_worktree(
            task_id, expected_title='Build the frobnicator',
        )

        assert (meta / 'plan.json').exists(), (
            'a same-task resume must preserve its own plan.json in place'
        )


@pytest.mark.asyncio
class TestColdReattachIdentityGuard:
    """create_worktree(expected_title=...)'s cold-path γ reattach guard —
    mirrors TestWorktreeReuseIdentityGuard above, but for the
    reaped-but-retained shape (worktree dir gone, only the branch survives)
    instead of a registered worktree."""

    async def test_cold_reattach_mismatch_stamps_the_live_plan_with_the_stored_title(
        self, git_ops: GitOps,
    ):
        await _build_cold_orphan_branch(git_ops, 'cold-stamp')
        _write_sibling_stored_title(
            git_ops.worktree_base, 'cold-stamp', 'Trajectory beta: spline solver',
        )
        live = TaskArtifacts.for_task(git_ops.worktree_base / 'cold-stamp', 'cold-stamp')
        live.task_root.mkdir(parents=True, exist_ok=True)
        live.write_plan({'task_id': 'cold-stamp', 'title': 'Cycle-breaker beta: dedup edges', 'steps': []})

        await git_ops.create_worktree('cold-stamp', expected_title='Cycle-breaker beta: dedup edges')

        (parking,) = git_ops.quarantine_base.glob('cold-stamp-*')
        assert (parking / '.task' / 'plan.json').is_file()
        entry = live.read_plan()['_quarantined_from'][-1]
        assert entry['reason'] == 'cold-reattach-identity-mismatch'
        assert entry['stored_title'] == 'Trajectory beta: spline solver'
        assert entry['parking'] == str(parking)

    async def test_cold_reattach_quarantines_on_identity_mismatch(
        self, git_ops: GitOps, caplog,
    ):
        """A recycled task id whose surviving orphan branch belongs to a
        DIFFERENT (deleted) task must be quarantined — not silently resumed
        onto the new task."""
        await _build_cold_orphan_branch(git_ops, 'cold-recycled')
        _write_sibling_stored_title(
            git_ops.worktree_base, 'cold-recycled', 'Trajectory beta: spline solver',
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            info = await git_ops.create_worktree(
                'cold-recycled', expected_title='Cycle-breaker beta: dedup edges',
            )

        assert info.path == git_ops.worktree_base / 'cold-recycled'
        assert info.path.exists()
        assert (info.path / 'README.md').exists(), 'must carry fresh main content'
        assert not (info.path / 'orphan_work.py').exists(), (
            "the foreign orphan's WIP must NOT be resumed onto the new task"
        )

        # The orphan (dir + branch) was relocated to quarantine, file intact.
        assert git_ops.quarantine_base.exists()
        quarantined = list(git_ops.quarantine_base.glob('cold-recycled-*'))
        assert len(quarantined) == 1
        assert (quarantined[0] / 'orphan_work.py').exists()

        # The new branch is fresh — no trace of the orphan's commit.
        rc, count_out, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/cold-recycled'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert int(count_out.strip()) == 0

        # Nothing was destroyed — the quarantined branch still exists.
        rc, branch_out, _ = await _run(
            ['git', 'branch', '--list', 'task/cold-recycled-*'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert branch_out.strip(), 'quarantined branch must survive — nothing destroyed'

        assert any(
            'mismatch' in r.message.lower() for r in caplog.records
        ), 'a WARNING naming the identity mismatch must be logged (loud-over-silent)'

    async def test_cold_reattach_mismatch_raises_when_quarantine_fails(
        self, git_ops: GitOps,
    ):
        """If quarantine_worktree cannot relocate the mismatched orphan, the
        caller must raise an actionable error — never fall through to the
        opaque `git worktree add -b` collision with the still-present
        branch and now-attached directory (the exact regression
        _cleanup_leftover_branch's raise-not-destroy contract eliminated)."""
        from unittest.mock import AsyncMock

        full_branch = await _build_cold_orphan_branch(git_ops, 'cold-quarantine-fails')
        _write_sibling_stored_title(
            git_ops.worktree_base,
            'cold-quarantine-fails',
            'Trajectory beta: spline solver',
        )
        _, sha_before, _ = await _run(
            ['git', 'rev-parse', full_branch], cwd=git_ops.project_root,
        )
        sha_before = sha_before.strip()

        # quarantine_worktree never raises by contract — it returns
        # NOT_RELOCATED when it could not relocate. Force that outcome.
        git_ops.quarantine_worktree = AsyncMock(return_value=NOT_RELOCATED)

        with pytest.raises(RuntimeError) as excinfo:
            await git_ops.create_worktree(
                'cold-quarantine-fails',
                expected_title='Cycle-breaker beta: dedup edges',
            )

        message = str(excinfo.value)
        assert 'refus' in message.lower()
        assert full_branch in message
        # Must NOT be the opaque fresh-create collision error a blind
        # fall-through would produce.
        assert 'Failed to create worktree' not in message
        assert 'already exists' not in message

        # Nothing was destroyed: the branch and its commit(s) survive intact.
        rc, sha_after, _ = await _run(
            ['git', 'rev-parse', full_branch], cwd=git_ops.project_root,
        )
        assert rc == 0, 'branch must still exist'
        assert sha_after.strip() == sha_before, 'commit must be preserved'

        rc, count_out, _ = await _run(
            ['git', 'rev-list', '--count', f'main..{full_branch}'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        assert int(count_out.strip()) > 0, 'branch must still carry commits beyond main'

    async def test_cold_reattach_resumes_on_title_match(self, git_ops: GitOps):
        """A matching stored title must resume the orphan's WIP, not
        quarantine it."""
        await _build_cold_orphan_branch(git_ops, 'cold-match')
        _write_sibling_stored_title(
            git_ops.worktree_base, 'cold-match', 'Cycle-breaker beta: dedup edges',
        )

        info = await git_ops.create_worktree(
            'cold-match', expected_title='Cycle-breaker beta: dedup edges',
        )

        assert (info.path / 'orphan_work.py').exists(), 'matching WIP must be resumed'
        assert not git_ops.quarantine_base.exists()

    async def test_cold_reattach_fails_open_on_titleless_orphan(self, git_ops: GitOps):
        """A legacy orphan with no readable stored title must never be
        quarantined — identities_match fails open."""
        await _build_cold_orphan_branch(git_ops, 'cold-titleless')
        # No .task-meta root written at all.

        info = await git_ops.create_worktree(
            'cold-titleless', expected_title='Some live task',
        )

        assert (info.path / 'orphan_work.py').exists(), 'title-less orphan must resume'
        assert not git_ops.quarantine_base.exists()

    async def test_cold_reattach_guard_skipped_when_expected_title_none(
        self, git_ops: GitOps,
    ):
        """expected_title=None (the default) must skip the guard entirely,
        exactly like the REUSE path's equivalent test."""
        await _build_cold_orphan_branch(git_ops, 'cold-noguard')
        _write_sibling_stored_title(
            git_ops.worktree_base, 'cold-noguard', 'Some unrelated foreign task',
        )

        info = await git_ops.create_worktree('cold-noguard')

        assert (info.path / 'orphan_work.py').exists(), 'guard opt-in only — must resume'
        assert not git_ops.quarantine_base.exists()

    async def test_cold_reattach_mismatch_clears_foreign_meta_root(
        self, git_ops: GitOps,
    ):
        """A confirmed identity mismatch must also clear the foreign sibling
        .task-meta/<id> root at its ORIGINAL path — otherwise the deleted
        task's plan.json survives there and workflow.py's plan-resume adopts
        it onto the NEW task (the cited reify task 3770 misattribution).
        Quarantining only the branch leaves this half of the hole open. The
        sidecar itself must not be destroyed, though — it is relocated
        alongside the quarantined worktree, not deleted (it is the only
        record tying the quarantined branch back to its original task)."""
        task_id = 'cold-clears-meta'
        await _build_cold_orphan_branch(git_ops, task_id)
        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, task_id)
        _write_sibling_stored_title(
            git_ops.worktree_base, task_id, 'Trajectory beta: spline solver',
        )
        (meta / 'plan.json').write_text(json.dumps({
            'task_id': task_id,
            'title': 'Trajectory beta: spline solver',
            'steps': [],
            'confirmed': True,
        }))

        await git_ops.create_worktree(
            task_id, expected_title='Cycle-breaker beta: dedup edges',
        )

        assert not (meta / 'plan.json').exists(), (
            "the deleted task's plan.json must not survive at the old path"
        )

        # ...and must reappear alongside the quarantined worktree, not be
        # destroyed outright.
        quarantined = list(git_ops.quarantine_base.glob(f'{task_id}-*'))
        assert len(quarantined) == 1
        relocated_meta = TaskArtifacts.meta_root_for(
            git_ops.quarantine_base, quarantined[0].name,
        )
        assert (relocated_meta / 'plan.json').exists(), (
            'the sidecar must be relocated alongside the quarantined '
            'worktree, not deleted'
        )

    async def test_cold_reattach_match_preserves_meta_root(self, git_ops: GitOps):
        """A same-task resume (matching title) must keep its own
        .task-meta artifacts intact IN PLACE — _relocate_foreign_meta_root
        (like _clear_foreign_meta_root before it) must never be invoked on
        a same-task reuse route, which owns and must preserve its own
        artifacts."""
        task_id = 'cold-preserves-meta'
        await _build_cold_orphan_branch(git_ops, task_id)
        meta = TaskArtifacts.meta_root_for(git_ops.worktree_base, task_id)
        _write_sibling_stored_title(
            git_ops.worktree_base, task_id, 'Cycle-breaker beta: dedup edges',
        )
        (meta / 'plan.json').write_text(json.dumps({
            'task_id': task_id,
            'title': 'Cycle-breaker beta: dedup edges',
            'steps': [],
            'confirmed': True,
        }))

        await git_ops.create_worktree(
            task_id, expected_title='Cycle-breaker beta: dedup edges',
        )

        assert (meta / 'plan.json').exists(), (
            'a same-task resume must preserve its own plan.json'
        )


async def _drop_admin_entry(git_ops: GitOps, worktree: Path) -> None:
    """Delete *worktree*'s ``.git/worktrees/<name>`` admin entry: the 2097 orphaned-registration state."""
    rc, admin_dir, err = await _run(['git', 'rev-parse', '--absolute-git-dir'], cwd=worktree)
    assert rc == 0, err
    shutil.rmtree(admin_dir.strip())
    assert str(worktree.resolve()) not in registered_worktree_paths(git_ops.project_root)


async def _branches_matching(git_ops: GitOps, pattern: str) -> str:
    rc, branches, err = await _run(['git', 'branch', '--list', pattern], cwd=git_ops.project_root)
    assert rc == 0, err
    return branches.strip()


async def _checked_out_ref(worktree: Path) -> str:
    rc, ref, err = await _run(['git', 'rev-parse', '--symbolic-full-name', 'HEAD'], cwd=worktree)
    assert rc == 0, err
    return ref.strip()


@pytest.mark.asyncio
class TestOrphanWorktreeHelpers:
    """Fix B git_ops helpers: quarantine_worktree, worktree_has_unsaved_work."""

    async def test_quarantine_preserves_conflicted_tree_when_commit_refuses(
        self, git_ops: GitOps,
    ):
        """quarantine_worktree's WIP-commit is best-effort: it wraps
        self.commit() in `except Exception` and continues (esc-2128-8 commit()
        guard now raises WorktreeConflictError instead of snapshotting a
        conflicted tree). Relocation must still happen and the unresolved
        conflict state — including the literal markers on disk — must
        survive the move, rather than being silently dropped or discarded.
        """
        info = await git_ops.create_worktree('q-conflict-task')
        wt = info.path
        conflicted_path = 'foo.py'
        await _inject_uu_state(wt, conflicted_path)
        open_marker = '<' * 7
        mid_marker = '=' * 7
        close_marker = '>' * 7
        marker_content = (
            f'{open_marker} HEAD\nours\n{mid_marker}\ntheirs\n{close_marker} branch\n'
        )
        (wt / conflicted_path).write_text(marker_content)

        outcome = await git_ops.quarantine_worktree(wt, 'q-conflict-task', 'unit-test')

        dest = outcome.dest
        assert dest is not None
        assert dest.parent == git_ops.quarantine_base
        assert not wt.exists()  # still relocated despite the refused commit
        # The conflicted file (with its unresolved markers) is preserved
        # verbatim on disk — never committed, but never lost either.
        assert (dest / conflicted_path).read_text() == marker_content
        # Still genuinely mid-conflict at the new location — quarantine
        # must not have silently resolved or committed it.
        unmerged = await git_ops._detect_unmerged_paths(dest)
        assert conflicted_path in unmerged

    async def test_quarantine_moves_and_preserves_committed_work(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-task')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')

        outcome = await git_ops.quarantine_worktree(info.path, 'q-task', 'unit-test')

        dest = outcome.dest
        assert dest is not None
        assert dest.parent == git_ops.quarantine_base
        assert (dest / 'work.py').exists()  # committed work preserved
        assert not info.path.exists()  # moved out of the scanned base
        # Original branch was renamed away.
        _, branches, _ = await _run(
            ['git', 'branch', '--list', 'task/q-task'], cwd=git_ops.project_root,
        )
        assert branches.strip() == ''

    async def test_quarantine_outcome_describes_the_parked_branch(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-count')
        (info.path / 'one.py').write_text('a = 1\n')
        await git_ops.commit(info.path, 'first commit beyond main')
        (info.path / 'two.py').write_text('b = 2\n')
        await git_ops.commit(info.path, 'second commit beyond main')

        outcome = await git_ops.quarantine_worktree(info.path, 'q-count', 'unit-test')

        assert outcome.dest is not None
        parked_branch = f'task/{outcome.dest.name}'
        assert outcome.branch == parked_branch
        assert outcome.tip_sha is not None
        assert await git_ops.resolve_branch_sha(parked_branch) == outcome.tip_sha
        assert outcome.unique_commit_count == 2

    async def test_commits_beyond_main_counts_or_reports_none(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-beyond')
        assert await git_ops.commits_beyond_main('task/q-beyond') == 0
        (info.path / 'one.py').write_text('a = 1\n')
        await git_ops.commit(info.path, 'a commit beyond main')

        assert await git_ops.commits_beyond_main('task/q-beyond') == 1
        assert await git_ops.commits_beyond_main('task/no-such-branch') is None

    async def test_quarantine_accepts_a_full_ref(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-full')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')

        outcome = await git_ops.quarantine_worktree(info.path, 'task/q-full', 'unit-test')

        dest = outcome.dest
        assert dest is not None
        assert dest.parent == git_ops.quarantine_base
        assert dest.name.startswith('q-full-')
        assert not (git_ops.quarantine_base / 'task').exists()
        parked_branch = f'task/{dest.name}'
        assert outcome.branch == parked_branch
        assert await git_ops.resolve_branch_sha(parked_branch) is not None
        assert await _branches_matching(git_ops, 'task/q-full') == ''
        assert await _branches_matching(git_ops, 'task/task/*') == ''
        assert not info.path.exists()

    async def test_quarantine_relocates_an_unregistered_worktree(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-orphan')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        await _drop_admin_entry(git_ops, info.path)

        outcome = await git_ops.quarantine_worktree(info.path, 'q-orphan', 'unit-test')

        assert not info.path.exists()
        assert outcome.dest is not None
        assert (outcome.dest / 'work.py').read_text() == 'x = 1\n'
        assert outcome.branch is not None
        assert await git_ops.resolve_branch_sha(outcome.branch) is not None
        assert outcome.unique_commit_count == 1
        assert await git_ops.resolve_branch_sha('task/q-orphan') is None

    async def test_quarantine_unregistered_dir_without_branch(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-nobranch')
        await _drop_admin_entry(git_ops, info.path)
        rc, _, err = await _run(['git', 'branch', '-D', 'task/q-nobranch'], cwd=git_ops.project_root)
        assert rc == 0, err

        outcome = await git_ops.quarantine_worktree(info.path, 'q-nobranch', 'unit-test')

        assert not info.path.exists()
        assert outcome.dest is not None
        assert outcome.dest.is_dir()
        assert outcome.branch is None

    async def test_an_unregistered_parking_never_aliases_the_reused_slot(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-alias')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        (info.path / 'wip.py').write_text('uncommitted\n')
        await _drop_admin_entry(git_ops, info.path)

        outcome = await git_ops.quarantine_worktree(info.path, 'q-alias', 'unit-test')
        assert outcome.dest is not None
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', 'task/q-alias-next', str(info.path)],
            cwd=git_ops.project_root,
        )
        assert rc == 0, err

        rc, head, _ = await _run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=outcome.dest)
        assert rc != 0, f'git in the parking resolved to a checkout: {head!r}'
        assert (outcome.dest / 'wip.py').read_text() == 'uncommitted\n'

    async def test_quarantine_snapshots_and_stamps_provenance(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-prov')
        ta = TaskArtifacts.for_task(info.path, 'q-prov')
        ta.init('q-prov', 'Provenance', 'd')
        ta.write_plan({
            'task_id': 'q-prov',
            'title': 'Provenance',
            'steps': [
                {'id': 'step-1', 'description': 'red', 'status': 'done', 'commit': 'abc'},
                {'id': 'step-2', 'description': 'green', 'status': 'pending'},
            ],
        })
        ta.ensure_lane_symlinks()
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        plan_before = ta.read_plan()

        outcome = await git_ops.quarantine_worktree(info.path, 'q-prov', 'unit-test')

        assert outcome.dest is not None
        parked_plan = outcome.dest / '.task' / 'plan.json'
        assert parked_plan.is_file()
        assert not parked_plan.is_symlink()
        assert json.loads(parked_plan.read_text()) == plan_before
        parked_metadata = outcome.dest / '.task' / 'metadata.json'
        assert parked_metadata.is_file()
        assert not parked_metadata.is_symlink()
        stamp = TaskArtifacts.for_task(info.path, 'q-prov').read_plan()['_quarantined_from'][-1]
        assert stamp['branch'] == outcome.branch
        assert stamp['tip_sha'] == outcome.tip_sha
        assert stamp['unique_commit_count'] == 1
        assert stamp['parking'] == str(outcome.dest)

    async def test_quarantine_without_a_plan_writes_no_plan(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-noplan')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')

        outcome = await git_ops.quarantine_worktree(info.path, 'q-noplan', 'unit-test')

        assert outcome.dest is not None
        assert not TaskArtifacts.for_task(info.path, 'q-noplan').artifact_path('plan.json').exists()

    async def test_quarantine_never_renames_a_branch_another_worktree_holds(
        self, git_ops: GitOps,
    ):
        holder = await git_ops.create_worktree('q-held')
        (holder.path / 'held.py').write_text('h = 1\n')
        await git_ops.commit(holder.path, 'held work')
        held_tip = await git_ops.resolve_branch_sha('task/q-held')
        foreign = await git_ops.create_worktree('q-foreign')
        (foreign.path / 'wip.py').write_text('w = 1\n')

        outcome = await git_ops.quarantine_worktree(
            foreign.path, 'q-held', 'recovery-record-divergence',
        )

        assert outcome.dest is not None
        assert outcome.dest.parent == git_ops.quarantine_base
        assert not foreign.path.exists()
        assert outcome.branch is None
        assert outcome.tip_sha is None
        assert outcome.unique_commit_count is None
        assert await _checked_out_ref(holder.path) == 'refs/heads/task/q-held'
        assert await git_ops.resolve_branch_sha('task/q-held') == held_tip
        assert await _branches_matching(git_ops, 'task/q-held-*') == ''
        assert await _checked_out_ref(outcome.dest) == 'refs/heads/task/q-foreign'
        assert (outcome.dest / 'wip.py').exists()
        assert await git_ops.commits_beyond_main('task/q-foreign') == 0

    async def test_quarantine_parks_the_branch_of_a_detached_worktree(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-detached')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        tip = await git_ops.resolve_branch_sha('task/q-detached')
        rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=info.path)
        assert rc == 0, err

        outcome = await git_ops.quarantine_worktree(info.path, 'q-detached', 'unit-test')

        assert outcome.dest is not None
        assert not info.path.exists()
        assert outcome.branch is not None
        assert outcome.tip_sha == tip
        assert outcome.unique_commit_count == 1
        assert await git_ops.resolve_branch_sha('task/q-detached') is None

    async def test_parking_a_detached_cold_incarnation_leaves_no_task_branch(
        self, git_ops: GitOps,
    ):
        info = await git_ops.create_worktree('q-recut')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        tip = await git_ops.resolve_branch_sha('task/q-recut')
        rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=info.path)
        assert rc == 0, err

        parked = await git_ops.park_prior_incarnation('q-recut', reason='recut')

        assert parked is not None and parked.parked_branch is not None
        assert await git_ops.resolve_branch_sha('task/q-recut') is None
        assert await git_ops.resolve_branch_sha(parked.parked_branch) == tip
        assert parked.parked_tip == tip
        assert parked.quarantined_worktree is not None
        assert not info.path.exists()

    async def test_a_failed_unregistered_move_restores_branch_and_gitfile(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-rollback')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        tip = await git_ops.resolve_branch_sha('task/q-rollback')
        await _drop_admin_entry(git_ops, info.path)
        gitfile_before = (info.path / '.git').read_bytes()
        git_ops.quarantine_base.parent.mkdir(parents=True, exist_ok=True)
        git_ops.quarantine_base.write_text('not a directory\n')

        outcome = await git_ops.quarantine_worktree(info.path, 'q-rollback', 'unit-test')

        assert outcome.dest is None
        assert info.path.is_dir()
        assert await git_ops.resolve_branch_sha('task/q-rollback') == tip
        assert await _branches_matching(git_ops, 'task/q-rollback-*') == ''
        assert (info.path / '.git').read_bytes() == gitfile_before

    async def test_a_failed_registered_move_restores_the_branch_checkout(self, git_ops: GitOps):
        info = await git_ops.create_worktree('q-held-rollback')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        tip = await git_ops.resolve_branch_sha('task/q-held-rollback')
        git_ops.quarantine_base.parent.mkdir(parents=True, exist_ok=True)
        git_ops.quarantine_base.write_text('not a directory\n')

        outcome = await git_ops.quarantine_worktree(info.path, 'q-held-rollback', 'unit-test')

        assert outcome == NOT_RELOCATED
        assert info.path.is_dir()
        assert await _checked_out_ref(info.path) == 'refs/heads/task/q-held-rollback'
        assert await git_ops.resolve_branch_sha('task/q-held-rollback') == tip
        assert await _branches_matching(git_ops, 'task/q-held-rollback-*') == ''

    async def test_a_failed_move_whose_branch_cannot_be_renamed_back_names_the_stranded_ref(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    ):
        info = await git_ops.create_worktree('q-stranded')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')
        tip = await git_ops.resolve_branch_sha('task/q-stranded')
        await _drop_admin_entry(git_ops, info.path)
        project_root = git_ops.project_root

        def rename_after_a_rival_takes_the_branch_name(source: object, destination: object) -> None:
            subprocess.run(['git', 'branch', 'task/q-stranded', 'HEAD'], cwd=project_root, check=True)
            raise OSError(18, 'Invalid cross-device link')

        monkeypatch.setattr(os, 'rename', rename_after_a_rival_takes_the_branch_name)
        with caplog.at_level(logging.ERROR, logger='orchestrator.git_ops'):
            outcome = await git_ops.quarantine_worktree(info.path, 'q-stranded', 'unit-test')

        assert outcome.dest is None
        assert info.path.is_dir()
        assert outcome.branch is not None
        assert outcome.branch.startswith('task/q-stranded-')
        assert outcome.tip_sha == tip
        assert outcome.unique_commit_count == 1
        assert await git_ops.resolve_branch_sha(outcome.branch) == tip
        assert f'STRANDED on {outcome.branch}' in caplog.text
        assert outcome.event_data('unit-test')['branch'] == outcome.branch

    async def test_a_parked_branch_that_cannot_be_measured_is_still_reported_moved(
        self, git_ops: GitOps, monkeypatch: pytest.MonkeyPatch,
    ):
        info = await git_ops.create_worktree('q-unmeasured')
        (info.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(info.path, 'committed work')

        async def unmeasurable(full_branch: str) -> int | None:
            raise RuntimeError(f'cannot count {full_branch}')

        monkeypatch.setattr(git_ops, 'commits_beyond_main', unmeasurable)
        outcome = await git_ops.quarantine_worktree(info.path, 'q-unmeasured', 'unit-test')

        assert outcome.dest is not None
        assert not info.path.exists()
        assert outcome.branch == f'task/{outcome.dest.name}'
        assert outcome.tip_sha is None
        assert outcome.unique_commit_count is None

    async def test_quarantine_relocates_a_registered_worktree_without_the_branch(
        self, git_ops: GitOps,
    ):
        other = await git_ops.create_worktree('q-other')

        outcome = await git_ops.quarantine_worktree(
            other.path, 'q-absent', 'recovery-record-divergence',
        )

        assert outcome.dest is not None
        assert not other.path.exists()
        assert outcome.branch is None
        assert str(outcome.dest.resolve()) in registered_worktree_paths(git_ops.project_root)

    async def test_quarantine_unregistered_dir_leaves_a_branch_checked_out_elsewhere(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        orphan = await git_ops.create_worktree('q-split')
        (orphan.path / 'work.py').write_text('x = 1\n')
        await git_ops.commit(orphan.path, 'committed work')
        await _drop_admin_entry(git_ops, orphan.path)
        live = tmp_path / 'live-q-split'
        rc, _, err = await _run(
            ['git', 'worktree', 'add', str(live), 'task/q-split'], cwd=git_ops.project_root,
        )
        assert rc == 0, err

        outcome = await git_ops.quarantine_worktree(
            orphan.path, 'q-split', 'recovery-record-divergence',
        )

        assert outcome.dest is not None
        assert not orphan.path.exists()
        assert outcome.branch is None
        assert await _checked_out_ref(live) == 'refs/heads/task/q-split'
        assert await git_ops.resolve_branch_sha('task/q-split') is not None
        assert await _branches_matching(git_ops, 'task/q-split-*') == ''

    async def test_unsaved_work_false_when_clean_no_commits(self, git_ops: GitOps):
        info = await git_ops.create_worktree('clean-wt')
        assert await git_ops.worktree_has_unsaved_work(info.path, 'clean-wt') is False

    async def test_unsaved_work_true_on_commit(self, git_ops: GitOps):
        info = await git_ops.create_worktree('commit-wt')
        (info.path / 'f.py').write_text('a = 1\n')
        await git_ops.commit(info.path, 'a commit beyond main')
        assert await git_ops.worktree_has_unsaved_work(info.path, 'commit-wt') is True

    async def test_unsaved_work_true_on_dirty_tree(self, git_ops: GitOps):
        info = await git_ops.create_worktree('dirty-wt')
        (info.path / 'untracked.py').write_text('a = 1\n')  # uncommitted WIP
        assert await git_ops.worktree_has_unsaved_work(info.path, 'dirty-wt') is True

    async def test_unsaved_work_failsafe_on_missing_branch(self, git_ops: GitOps):
        info = await git_ops.create_worktree('exists-wt')
        # Query a branch with no task/ ref → rev-list fails → fail-safe True.
        assert await git_ops.worktree_has_unsaved_work(info.path, 'no-such-branch') is True


@pytest.mark.asyncio
class TestTrainPredecessor:
    async def test_returns_predecessor_for_order_gt_zero(self, git_ops: GitOps):
        from orchestrator.git_ops import TrainMembership, TrainPredecessor

        # order=1, members=['a', 'b'] → predecessor is members[0] = 'a'
        result = await git_ops._train_predecessor(
            TrainMembership(id='T1', order=1, members=['a', 'b'])
        )
        assert isinstance(result, TrainPredecessor)
        assert result.task_id == 'a'
        assert result.branch == 'task/a'

        # order=2, members=['a', 'b', 'c'] → predecessor is members[1] = 'b'
        result2 = await git_ops._train_predecessor(
            TrainMembership(id='T1', order=2, members=['a', 'b', 'c'])
        )
        assert result2.task_id == 'b'
        assert result2.branch == 'task/b'

    async def test_raises_when_invariants_violated(self, git_ops: GitOps):
        from orchestrator.git_ops import TrainMembership

        # (a) order=0: caller should not invoke for degenerate trains
        with pytest.raises(ValueError, match='order=0'):
            await git_ops._train_predecessor(TrainMembership(id='T1', order=0, members=['a']))

        # (b) members missing entirely
        with pytest.raises(ValueError, match='members'):
            await git_ops._train_predecessor(TrainMembership(id='T1', order=1))

        # (c) members=None
        with pytest.raises(ValueError, match='members'):
            await git_ops._train_predecessor(TrainMembership(id='T1', order=1, members=None))

        # (d) members too short for the requested order
        with pytest.raises(ValueError, match='members'):
            await git_ops._train_predecessor(
                TrainMembership(id='T1', order=2, members=['a'])
            )


@pytest.mark.asyncio
class TestCreateWorktreeTrain:
    async def test_train_none_regression(self, git_ops: GitOps):
        """train=None must produce byte-identical behaviour to the old default."""
        # Capture main SHA before creating the worktree
        _, main_sha, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root
        )
        main_sha = main_sha.strip()

        info = await git_ops.create_worktree('feature-notrain', train=None)

        assert info.base_commit == main_sha

    async def test_train_order_zero_degenerate(self, git_ops: GitOps):
        """order=0 is degenerate — must branch from main, same as train=None."""
        from orchestrator.git_ops import TrainMembership

        _, main_sha, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root
        )
        main_sha = main_sha.strip()

        info = await git_ops.create_worktree(
            'feature-order0',
            train=TrainMembership(id='T1', order=0, members=['feature-z']),
        )

        assert info.base_commit == main_sha

    async def test_train_order_gt_zero_branches_from_predecessor_tip(
        self, git_ops: GitOps
    ):
        """PRD § 10 scenario-2: β branches from α's tip, not from main."""
        from orchestrator.git_ops import TrainMembership

        # Create α worktree and commit one file in it
        alpha_info = await git_ops.create_worktree('alpha')
        (alpha_info.path / 'alpha.py').write_text('x = 1\n')
        alpha_tip = await git_ops.commit(alpha_info.path, 'alpha commit')
        assert alpha_tip is not None

        # Create β with train metadata pointing to α as predecessor
        beta_info = await git_ops.create_worktree(
            'beta',
            train=TrainMembership(id='T1', order=1, members=['alpha', 'beta']),
        )

        # (1) WorktreeInfo.base_commit == α's branch tip SHA
        assert beta_info.base_commit == alpha_tip

        # (2) git merge-base task/beta task/alpha == α's tip (β forks from α)
        _, mb, _ = await _run(
            ['git', 'merge-base', 'task/beta', 'task/alpha'],
            cwd=git_ops.project_root,
        )
        assert mb.strip() == alpha_tip

        # (3) git log task/beta..task/alpha is empty (β already has all of α's commits)
        _, log_out, _ = await _run(
            ['git', 'log', 'task/beta..task/alpha', '--oneline'],
            cwd=git_ops.project_root,
        )
        assert log_out.strip() == ''

    async def test_missing_predecessor_branch_raises(self, git_ops: GitOps):
        """RuntimeError when the predecessor branch doesn't exist; no stale dir left."""
        from orchestrator.git_ops import TrainMembership

        with pytest.raises(RuntimeError) as exc_info:
            await git_ops.create_worktree(
                'beta',
                train=TrainMembership(
                    id='T1', order=1, members=['nonexistent-task', 'beta']
                ),
            )

        msg = str(exc_info.value)
        assert 'task/nonexistent-task' in msg
        assert 'T1' in msg
        assert 'beta' in msg

        # No stale worktree directory left on disk
        worktree_path = git_ops.worktree_base / 'beta'
        assert not worktree_path.exists()

    async def test_three_member_chain(self, git_ops: GitOps):
        """PRD § 4: transitive stacking — γ contains both α and β commits."""
        from orchestrator.git_ops import TrainMembership

        # α: create worktree, commit one file
        alpha_info = await git_ops.create_worktree('chain-alpha')
        (alpha_info.path / 'alpha.py').write_text('a = 1\n')
        alpha_tip = await git_ops.commit(alpha_info.path, 'alpha commit')
        assert alpha_tip is not None

        # β: stacks on α
        beta_info = await git_ops.create_worktree(
            'chain-beta',
            train=TrainMembership(
                id='T1', order=1, members=['chain-alpha', 'chain-beta', 'chain-gamma']
            ),
        )
        (beta_info.path / 'beta.py').write_text('b = 2\n')
        beta_tip = await git_ops.commit(beta_info.path, 'beta commit')
        assert beta_tip is not None

        # γ: stacks on β
        gamma_info = await git_ops.create_worktree(
            'chain-gamma',
            train=TrainMembership(
                id='T1', order=2, members=['chain-alpha', 'chain-beta', 'chain-gamma']
            ),
        )

        # (1) γ's base_commit == β's tip (NOT α's, NOT main)
        assert gamma_info.base_commit == beta_tip

        # (2) git log task/chain-gamma..task/chain-beta is empty
        _, log_bg, _ = await _run(
            ['git', 'log', 'task/chain-gamma..task/chain-beta', '--oneline'],
            cwd=git_ops.project_root,
        )
        assert log_bg.strip() == ''

        # (3) git log task/chain-gamma..task/chain-alpha is also empty (transitive)
        _, log_ag, _ = await _run(
            ['git', 'log', 'task/chain-gamma..task/chain-alpha', '--oneline'],
            cwd=git_ops.project_root,
        )
        assert log_ag.strip() == ''

    async def test_reuse_path_rebases_to_predecessor_tip(
        self, git_ops: GitOps
    ):
        """Requeued stacked train member must rebase onto predecessor tip (not main).

        Regression test for the reuse-existing-worktree path (git_ops.py):
          - beta is created stacked on alpha
          - beta's worktree already exists (simulating a requeue)
          - calling create_worktree again for beta must produce
            WorktreeInfo.base_commit == alpha_tip (predecessor tip, NOT main).
        """
        from orchestrator.git_ops import TrainMembership

        # α: create worktree, commit one file
        alpha_info = await git_ops.create_worktree('reuse-alpha')
        (alpha_info.path / 'alpha.py').write_text('a = 1\n')
        alpha_tip = await git_ops.commit(alpha_info.path, 'alpha commit')
        assert alpha_tip is not None

        # β: stacks on α (fresh create)
        train = TrainMembership(id='T-reuse', order=1, members=['reuse-alpha', 'reuse-beta'])
        beta_info = await git_ops.create_worktree('reuse-beta', train=train)
        (beta_info.path / 'beta.py').write_text('b = 2\n')
        await git_ops.commit(beta_info.path, 'beta commit')

        # Simulate requeue: call create_worktree again for the same branch.
        # The reuse path fires because worktree_path already exists.
        reused_info = await git_ops.create_worktree('reuse-beta', train=train)

        # (1) base_commit must be alpha_tip (predecessor tip), NOT main's SHA
        assert reused_info.base_commit == alpha_tip

        # (2) git log task/reuse-beta..task/reuse-alpha is empty
        # (β still contains all of α's commits after the rebase)
        _, log_out, _ = await _run(
            ['git', 'log', 'task/reuse-beta..task/reuse-alpha', '--oneline'],
            cwd=git_ops.project_root,
        )
        assert log_out.strip() == ''

    async def test_reuse_missing_predecessor_branch_raises(
        self, git_ops: GitOps
    ):
        """Reused worktree with a missing predecessor branch raises RuntimeError.

        If the predecessor branch no longer exists when a stacked train member
        is requeued, the reuse path must raise RuntimeError (mirroring the
        create-path guard) rather than silently rebasing onto main.
        """
        from orchestrator.git_ops import TrainMembership

        # Create a plain (non-train) worktree so the dir exists for reuse
        await git_ops.create_worktree('reuse-guard-beta')

        # Now re-invoke with train metadata pointing to a non-existent predecessor
        with pytest.raises(RuntimeError) as exc_info:
            await git_ops.create_worktree(
                'reuse-guard-beta',
                train=TrainMembership(
                    id='T-guard', order=1,
                    members=['ghost-predecessor', 'reuse-guard-beta'],
                ),
            )

        msg = str(exc_info.value)
        assert 'task/ghost-predecessor' in msg

    async def test_reuse_conflict_degrades_gracefully_for_stacked_member(
        self, git_ops: GitOps, caplog,
    ):
        """Rebase conflict on a reused stacked member logs ERROR and returns old base.

        Contract for the graceful-degradation path (conflict branch):
          - create_worktree returns normally (no exception raised)
          - WorktreeInfo.base_commit is the pre-rebase merge-base (old α tip)
          - the conflict is logged at ERROR level with train_id and order, not
            merely WARNING, so a broken stack is observable (Suggestion 2)

        Setup: β is stacked on α; α then advances with a conflicting change to
        the same file β already modified, so git rebase aborts.
        """
        from orchestrator.git_ops import TrainMembership

        # α: create worktree, write shared file
        alpha_info = await git_ops.create_worktree('reuse-conflict-alpha')
        (alpha_info.path / 'shared.py').write_text('x = 1\n')
        alpha_tip_v1 = await git_ops.commit(alpha_info.path, 'alpha v1: x=1')
        assert alpha_tip_v1 is not None

        # β: stacked on α (fresh create), modifies the same file
        train = TrainMembership(
            id='T-conflict', order=1,
            members=['reuse-conflict-alpha', 'reuse-conflict-beta'],
        )
        beta_info = await git_ops.create_worktree('reuse-conflict-beta', train=train)
        (beta_info.path / 'shared.py').write_text('x = 3\n')
        await git_ops.commit(beta_info.path, 'beta: x=3')

        # Advance α's tip with a conflicting change to the same file.
        # Both α (x→2) and β (x→3) diverge from the original x=1, so rebasing
        # β onto the new α tip will produce a merge conflict.
        (alpha_info.path / 'shared.py').write_text('x = 2\n')
        alpha_tip_v2 = await git_ops.commit(alpha_info.path, 'alpha v2: x=2')
        assert alpha_tip_v2 is not None
        assert alpha_tip_v2 != alpha_tip_v1

        # Simulate requeue of β: fire the reuse path.
        # The rebase onto the new α tip will conflict and be aborted.
        with caplog.at_level(logging.ERROR, logger='orchestrator.git_ops'):
            reused_info = await git_ops.create_worktree(
                'reuse-conflict-beta', train=train
            )

        # Must not raise — graceful degradation
        # base_commit falls back to the old merge-base (α tip v1, the divergence
        # point between the two branches before α advanced)
        assert reused_info.base_commit == alpha_tip_v1, (
            f'Expected base_commit={alpha_tip_v1!r} (alpha tip v1) after '
            f'conflict degradation, got {reused_info.base_commit!r}'
        )

        # ERROR must be logged with train_id and order (not merely WARNING)
        error_records = [
            r for r in caplog.records
            if r.levelno >= logging.ERROR
        ]
        assert error_records, (
            'Expected at least one ERROR log record for stacked-member rebase '
            f'conflict; got records: {[r.getMessage() for r in caplog.records]}'
        )
        error_msgs = [r.getMessage() for r in error_records]
        assert any('T-conflict' in m for m in error_msgs), (
            f'Expected train_id "T-conflict" in ERROR log; got: {error_msgs}'
        )
        assert any('order' in m for m in error_msgs), (
            f'Expected "order" in ERROR log message; got: {error_msgs}'
        )


# ---------------------------------------------------------------------------
# TestFindInflightMergeWorktree
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestFindInflightMergeWorktree:
    """Tests for GitOps.find_inflight_merge_worktree(branch).

    Uses real _merge-* worktrees created by merge_to_main, verified via HEAD
    subject matching against format_merge_subject.
    """

    async def _make_branch_with_commit(
        self, git_ops: GitOps, branch: str, filename: str | None = None
    ) -> WorktreeInfo:
        """Create a branch worktree, add a file, and commit."""
        name = filename or f'{branch}.py'
        wt_info = await git_ops.create_worktree(branch)
        (wt_info.path / name).write_text(f'# {branch}\n')
        await git_ops.commit(wt_info.path, f'Add {name}')
        return wt_info

    async def test_returns_worktree_path_for_matching_branch(
        self, git_ops: GitOps,
    ):
        """find_inflight_merge_worktree returns the _merge-* path for a matching branch."""
        branch = 'findme'
        wt_info = await self._make_branch_with_commit(git_ops, branch)
        result = await git_ops.merge_to_main(wt_info.path, branch)
        assert result.success, f'merge_to_main failed: {result}'

        try:
            found = await git_ops.find_inflight_merge_worktree(branch)
            assert found is not None, 'Expected a merge worktree to be found'
            assert found == result.merge_worktree
        finally:
            if result.merge_worktree is not None:
                await git_ops.cleanup_merge_worktree(result.merge_worktree)

    async def test_returns_none_when_no_merge_worktree_exists(
        self, git_ops: GitOps,
    ):
        """Returns None when no _merge-* worktree exists for the branch."""
        found = await git_ops.find_inflight_merge_worktree('nonexistent-branch')
        assert found is None

    async def test_returns_none_for_subject_mismatch(
        self, git_ops: GitOps,
    ):
        """Returns None when a _merge-* worktree exists but for a DIFFERENT branch.

        Specifically 'X0' must NOT match a query for 'X' — guards against
        substring-safety issues.
        """
        branch_x0 = 'prefixbranch0'
        branch_x = 'prefixbranch'

        wt_info = await self._make_branch_with_commit(git_ops, branch_x0)
        result = await git_ops.merge_to_main(wt_info.path, branch_x0)
        assert result.success, f'merge_to_main failed: {result}'

        try:
            # Searching for 'prefixbranch' must NOT match the 'prefixbranch0' worktree
            found = await git_ops.find_inflight_merge_worktree(branch_x)
            assert found is None, (
                f'Expected None for branch {branch_x!r} but got {found} '
                f'(merge worktree is for {branch_x0!r})'
            )
        finally:
            if result.merge_worktree is not None:
                await git_ops.cleanup_merge_worktree(result.merge_worktree)

    async def test_ignores_ordinary_task_worktrees(
        self, git_ops: GitOps,
    ):
        """Ordinary task worktrees (not _merge-*) are never returned."""
        branch = 'ordinary-task'
        await self._make_branch_with_commit(git_ops, branch)
        # the created worktree is a task worktree, NOT a _merge-* worktree
        found = await git_ops.find_inflight_merge_worktree(branch)
        assert found is None, (
            f'find_inflight_merge_worktree must ignore task worktrees, got {found}'
        )


# ---------------------------------------------------------------------------
# TestReclaimWorktreeBuildArtifacts — unit tests for the new helper
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestReclaimWorktreeBuildArtifacts:
    """GitOps.reclaim_worktree_build_artifacts removes regenerable build dirs.

    These tests cover the four cases described in the plan:
      (a) nominal reap — target/ exists, gets removed, path returned
      (b) idempotent no-op — calling again on the same (now-clean) worktree
      (c) dir_names override — only the named dir is reaped; 'target' survives
      (d) never-raises — non-existent worktree path returns [] without raising
    """

    async def test_nominal_reap(self, git_ops: GitOps):
        """(a) Creates a worktree, populates target/, reaps it via the helper."""
        wt_info = await git_ops.create_worktree('reap-nominal')
        wt = wt_info.path

        # Simulate a Rust/Cargo build cache under the worktree.
        target_dir = wt / 'target'
        target_dir.mkdir()
        (target_dir / 'cache.bin').write_bytes(b'\x00' * 1024)

        removed = await git_ops.reclaim_worktree_build_artifacts(wt)

        assert not target_dir.exists(), (
            'target/ must be removed by reclaim_worktree_build_artifacts'
        )
        assert removed == [target_dir], (
            f'expected [target_dir], got {removed}'
        )

    async def test_idempotent_noop(self, git_ops: GitOps):
        """(b) Calling a second time (target/ already gone) returns [] and does not raise."""
        wt_info = await git_ops.create_worktree('reap-idempotent')
        wt = wt_info.path

        # First call: create and reap target/
        target_dir = wt / 'target'
        target_dir.mkdir()
        (target_dir / 'file.txt').write_text('data\n')
        await git_ops.reclaim_worktree_build_artifacts(wt)
        assert not target_dir.exists()

        # Second call: target/ is absent — must return [] and not raise
        removed = await git_ops.reclaim_worktree_build_artifacts(wt)
        assert removed == [], (
            f'second call must return [] when target/ is absent, got {removed}'
        )

    async def test_explicit_dir_names_override(self, git_ops: GitOps):
        """(c) dir_names=['build'] reaps only 'build', leaves 'target' intact."""
        wt_info = await git_ops.create_worktree('reap-override')
        wt = wt_info.path

        build_dir = wt / 'build'
        build_dir.mkdir()
        (build_dir / 'artifact.o').write_bytes(b'\xff')

        target_dir = wt / 'target'
        target_dir.mkdir()
        (target_dir / 'cache.bin').write_bytes(b'\x00')

        removed = await git_ops.reclaim_worktree_build_artifacts(
            wt, dir_names=['build'],
        )

        assert not build_dir.exists(), 'build/ must be removed by override'
        assert target_dir.exists(), (
            'target/ must NOT be removed when dir_names=[\'build\']'
        )
        assert removed == [build_dir], (
            f'expected [build_dir], got {removed}'
        )

    async def test_never_raises_for_nonexistent_worktree(self, git_ops: GitOps):
        """(d) Non-existent worktree path returns [] without raising."""
        bogus_path = git_ops.worktree_base / 'does-not-exist-12345'
        assert not bogus_path.exists()

        removed = await git_ops.reclaim_worktree_build_artifacts(bogus_path)
        assert removed == [], (
            f'expected [] for non-existent path, got {removed}'
        )


# ---------------------------------------------------------------------------
# Task 1692 — persistent warm merge-verify worktree
# ---------------------------------------------------------------------------


async def _get_merge_commit(git_ops: GitOps, branch_name: str, filename: str) -> str:
    """Helper: create a feature branch, commit a file, merge to main, return merge_commit."""
    wt_info = await git_ops.create_worktree(branch_name)
    (wt_info.path / filename).write_text(f'{branch_name} = True\n')
    await git_ops.commit(wt_info.path, f'Add {filename}')
    result = await git_ops.merge_to_main(wt_info.path, branch_name)
    assert result.success and result.merge_commit
    return result.merge_commit


def test_git_config_persistent_merge_worktree_knobs():
    """GitConfig knobs for the persistent warm merge-verify worktree feature.

    Step 1 (RED): these fields do not yet exist — test must fail before impl.
    """
    # Defaults: feature off
    cfg_default = GitConfig()
    assert cfg_default.persistent_merge_worktree is False, (
        'persistent_merge_worktree must default to False (feature off)'
    )
    assert cfg_default.persistent_merge_worktree_safety_valve_every_n == 0, (
        'safety_valve_every_n must default to 0 (disabled)'
    )

    # Round-trip True
    cfg_on = GitConfig(persistent_merge_worktree=True)
    assert cfg_on.persistent_merge_worktree is True, (
        'persistent_merge_worktree=True must round-trip'
    )
    # safety_valve_every_n independent
    assert cfg_on.persistent_merge_worktree_safety_valve_every_n == 0

    # safety_valve_every_n set explicitly
    cfg_valve = GitConfig(
        persistent_merge_worktree=True,
        persistent_merge_worktree_safety_valve_every_n=5,
    )
    assert cfg_valve.persistent_merge_worktree is True
    assert cfg_valve.persistent_merge_worktree_safety_valve_every_n == 5

    # safety_valve_every_n >= 0 enforced (0 means disabled)
    import pydantic
    with pytest.raises((pydantic.ValidationError, ValueError)):
        GitConfig(persistent_merge_worktree_safety_valve_every_n=-1)


@pytest.mark.asyncio
class TestPersistentMergeWorktree:
    """Integration tests for reset_persistent_merge_worktree and its exemptions.

    Steps 3–10 of task 1692.
    """

    # ------------------------------------------------------------------
    # Step 3 — create-once path
    # ------------------------------------------------------------------

    async def test_persistent_merge_worktree_path_property(
        self, git_ops: GitOps,
    ):
        """persistent_merge_worktree_path == worktree_base / '_merge-verify'."""
        assert git_ops.persistent_merge_worktree_path == (
            git_ops.worktree_base / '_merge-verify'
        )

    async def test_reset_persistent_merge_worktree_create_once(
        self, git_ops: GitOps,
    ):
        """reset_persistent_merge_worktree creates worktree on first call.

        Step 3 (RED): method/property absent today — test must fail before impl.
        """
        merge_commit = await _get_merge_commit(
            git_ops, 'warm-create-1', 'warm_create.py',
        )

        warm_path = await git_ops.reset_persistent_merge_worktree(merge_commit)

        # Returns the fixed path
        assert warm_path == git_ops.persistent_merge_worktree_path
        assert warm_path.exists()

        # Path is a registered git worktree
        registered = registered_worktree_paths(git_ops.project_root)
        assert str(warm_path.resolve()) in registered, (
            f'_merge-verify not in registered worktrees: {registered}'
        )

        # HEAD of warm worktree == merge_commit
        _, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=warm_path,
        )
        assert head_sha.strip() == merge_commit.strip(), (
            f'warm worktree HEAD {head_sha.strip()!r} != merge_commit {merge_commit.strip()!r}'
        )

    # ------------------------------------------------------------------
    # Step 5 — reset-in-place on an EXISTING warm worktree
    # ------------------------------------------------------------------

    async def test_reset_persistent_merge_worktree_reset_in_place(
        self, git_ops: GitOps,
    ):
        """reset_persistent_merge_worktree resets in-place on a second call.

        Verifies:
        - Still the same single registered path after reset.
        - HEAD updated to the new merge_commit B.
        - Tracked source reflects B (not A).
        - target/cache.bin STILL EXISTS (target/ retained → warm).
        - stray.txt was removed (git clean -xfd cleaned except target/).

        Step 5 (RED): reset-in-place branch not yet implemented.
        """
        # --- First reset: create at merge_commit A ---
        merge_commit_a = await _get_merge_commit(
            git_ops, 'warm-reset-a', 'warm_a.py',
        )
        warm_path = await git_ops.reset_persistent_merge_worktree(merge_commit_a)
        assert warm_path.exists()

        # Simulate a warm build: write a build artifact and a stray file
        target_dir = warm_path / 'target'
        target_dir.mkdir()
        cache_bin = target_dir / 'cache.bin'
        cache_bin.write_bytes(b'\xde\xad\xbe\xef')
        stray_txt = warm_path / 'stray.txt'
        stray_txt.write_text('stray untracked\n')

        # --- Second reset: create a different merge_commit B ---
        merge_commit_b = await _get_merge_commit(
            git_ops, 'warm-reset-b', 'warm_b.py',
        )
        warm_path_b = await git_ops.reset_persistent_merge_worktree(merge_commit_b)

        # Same single registered path
        assert warm_path_b == git_ops.persistent_merge_worktree_path
        assert warm_path_b == warm_path, 'path must not change on second call'

        # Only one _merge-verify worktree registered
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        registered = [
            line[len('worktree '):].strip()
            for line in out.splitlines()
            if line.startswith('worktree ')
        ]
        merge_verify_paths = [p for p in registered if p.endswith('_merge-verify')]
        assert len(merge_verify_paths) == 1, (
            f'expected exactly 1 _merge-verify registration, got {merge_verify_paths}'
        )

        # HEAD == merge_commit_b (not A)
        _, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=warm_path_b,
        )
        assert head_sha.strip() == merge_commit_b.strip(), (
            f'HEAD should be B={merge_commit_b[:8]}, got {head_sha.strip()[:8]}'
        )

        # Source reflects B: warm_b.py present, warm_a.py absent
        assert (warm_path_b / 'warm_b.py').exists(), (
            'warm_b.py (B commit) should be present in warm worktree'
        )
        assert not (warm_path_b / 'warm_a.py').exists(), (
            'warm_a.py (A commit) should NOT be present after reset to B'
        )

        # target/cache.bin STILL EXISTS (target/ retained → warm)
        assert cache_bin.exists(), (
            'target/cache.bin must be retained (warm build artifact)'
        )

        # stray.txt removed (git clean -xfd removed it)
        assert not stray_txt.exists(), (
            'stray.txt must be cleaned by git clean -xfd'
        )

    # ------------------------------------------------------------------
    # Step 7 — cleanup_merge_worktree is a no-op on the fixed path
    # ------------------------------------------------------------------

    async def test_cleanup_merge_worktree_noop_on_persistent_path(
        self, git_ops: GitOps,
    ):
        """cleanup_merge_worktree is a no-op on _merge-verify (warm survives).

        Step 7 (RED): cleanup removes the fixed path today — must fail before
        the no-op guard is added in step-8.
        """
        merge_commit = await _get_merge_commit(
            git_ops, 'warm-cleanup-1', 'warm_cleanup.py',
        )
        warm_path = await git_ops.reset_persistent_merge_worktree(merge_commit)
        assert warm_path.exists()

        # Call cleanup on the fixed path — must be a no-op
        await git_ops.cleanup_merge_worktree(warm_path)

        # Warm worktree still registered and still on disk
        assert warm_path.exists(), 'warm worktree must survive cleanup_merge_worktree'
        assert await git_ops._is_registered_worktree(warm_path), (
            'warm worktree must still be registered after cleanup call'
        )

    async def test_cleanup_merge_worktree_removes_ephemeral(
        self, git_ops: GitOps,
    ):
        """cleanup_merge_worktree DOES remove an ephemeral _merge-<uuid> worktree.

        Step 7 (RED, control): the ephemeral path must still be removed.
        """
        # Use the internal helper to create a fresh ephemeral merge worktree
        merge_wt, _ = await git_ops._create_merge_worktree()
        assert merge_wt.exists()

        await git_ops.cleanup_merge_worktree(merge_wt)

        # Ephemeral worktree is gone
        assert not merge_wt.exists(), (
            'ephemeral _merge-<uuid> must be removed by cleanup_merge_worktree'
        )
        assert not await git_ops._is_registered_worktree(merge_wt), (
            'ephemeral _merge-<uuid> must be unregistered after cleanup'
        )

    async def test_cleanup_merge_worktree_crash_safe_shape1_leak(
        self, git_ops: GitOps,
    ):
        """cleanup_merge_worktree crash-safely removes a shape-1 leak (task 2922).

        Shape-1: an interrupted teardown (SIGTERM/restart mid-merge) leaves a
        full ``_merge-<uuid>`` checkout on disk while its
        ``.git/worktrees/<name>`` admin dir is already gone, so
        ``git worktree remove --force`` errors ('not a working tree') and the
        guarded primitive returns 'failed', leaving the tree. cleanup must
        inspect that outcome and crash-safely rmtree the on-disk tree + unlink
        the sibling ``.lock``, leaving NO ``_merge-*`` leak — and a re-call
        must be an idempotent clean no-op.

        RED on base: cleanup_merge_worktree fires-and-forgets the primitive's
        'failed' outcome, so the tree (and its orphan ``.lock``) survive.
        """
        import shutil

        merge_wt, _ = await git_ops._create_merge_worktree()
        assert merge_wt.exists()

        # Simulate shape-1: remove the .git/worktrees/<name> admin dir the
        # lane's .git pointer names — registration is gone while the on-disk
        # tree survives, exactly the interrupted-teardown on-disk shape.
        shutil.rmtree(lane_admin_dir(merge_wt))
        registered = registered_worktree_paths(git_ops.project_root)
        assert str(merge_wt.resolve()) not in registered, (
            f'shape-1 leak must be unregistered once its admin dir is gone (setup check): {registered}'
        )

        await git_ops.cleanup_merge_worktree(merge_wt)

        # The on-disk tree is gone...
        assert not merge_wt.exists(), (
            'shape-1 leak tree must be removed by crash-safe cleanup'
        )
        # ...and NO _merge-* directory OR sibling .lock orphan survives under
        # worktree_base (task 2924's strict no-leak glob).
        leaks = list(git_ops.worktree_base.glob('_merge-*'))
        assert not leaks, (
            f'no _merge-* dir OR lock-file orphan may survive crash-safe '
            f'cleanup: {leaks}'
        )

        # Idempotent: a SECOND cleanup is a clean no-op that never raises
        # (primitive → 'not_present' → wrapper early-return).
        await git_ops.cleanup_merge_worktree(merge_wt)
        assert not merge_wt.exists()

    # ------------------------------------------------------------------
    # Step 9 — _iter_merge_worktrees exempts _merge-verify
    # ------------------------------------------------------------------

    async def test_prune_skips_persistent_worktree(self, git_ops: GitOps):
        """prune_stale_merge_worktrees removes ephemeral but NOT _merge-verify.

        Step 9 (RED): prune force-removes _merge-verify today.
        """
        # Register the warm worktree
        merge_commit = await _get_merge_commit(
            git_ops, 'warm-prune-1', 'warm_prune.py',
        )
        warm_path = await git_ops.reset_persistent_merge_worktree(merge_commit)
        assert warm_path.exists()

        # Also create an ephemeral _merge-<uuid> worktree
        ephemeral_wt, _ = await git_ops._create_merge_worktree()
        assert ephemeral_wt.exists()

        # Prune: must remove ephemeral, NOT warm
        removed = await git_ops.prune_stale_merge_worktrees()

        assert any(
            '_merge-' in r and not r.endswith('_merge-verify')
            for r in removed
        ), f'ephemeral worktree must appear in removed list: {removed}'
        assert not any(
            r.endswith('_merge-verify') for r in removed
        ), f'_merge-verify must NOT appear in removed list: {removed}'

        # Warm worktree still on disk and registered
        assert warm_path.exists(), '_merge-verify must survive prune'
        assert await git_ops._is_registered_worktree(warm_path), (
            '_merge-verify must still be registered after prune'
        )

        # Ephemeral is gone
        assert not ephemeral_wt.exists(), (
            'ephemeral _merge-<uuid> must be gone after prune'
        )

    async def test_find_inflight_never_returns_persistent_path(
        self, git_ops: GitOps,
    ):
        """find_inflight_merge_worktree never returns _merge-verify.

        Step 9 (RED): _iter_merge_worktrees doesn't yet skip _merge-verify.
        """
        # Register the warm worktree at some merge commit
        merge_commit = await _get_merge_commit(
            git_ops, 'warm-inflight-1', 'warm_inflight.py',
        )
        warm_path = await git_ops.reset_persistent_merge_worktree(merge_commit)
        assert warm_path.exists()

        # find_inflight_merge_worktree(any branch) must never return warm_path
        result = await git_ops.find_inflight_merge_worktree('warm-inflight-1')
        assert result != warm_path, (
            'find_inflight_merge_worktree must never return _merge-verify'
        )

    # ------------------------------------------------------------------
    # Step 19 — multi-dir reap_build_artifact_dirs regression
    # ------------------------------------------------------------------

    async def test_reset_persistent_merge_worktree_multi_artifact_dirs(
        self, git_config: GitConfig, git_repo: Path,
    ):
        """Multi-dir reap_build_artifact_dirs: ALL configured dirs retained.

        Regression test for step-19: the buggy per-dir git-clean loop calls
        ``git clean -xfd -e build`` (which removes dist/) then
        ``git clean -xfd -e dist`` (which removes build/) — with >1 dir NONE
        survive, defeating the warm-cache purpose.

        With the fix (step-20: single invocation with all -e flags) both dirs
        must be retained after the reset-in-place.
        """
        cfg = git_config.model_copy(
            update={'reap_build_artifact_dirs': ['build', 'dist']}
        )
        multi_ops = GitOps(cfg, git_repo)

        # Create warm worktree at merge_commit_a
        merge_commit_a = await _get_merge_commit(
            multi_ops, 'multi-dir-a', 'multi_a.py',
        )
        warm_path = await multi_ops.reset_persistent_merge_worktree(merge_commit_a)
        assert warm_path.exists()

        # Simulate warm build artifacts in BOTH configured dirs + a stray file
        build_dir = warm_path / 'build'
        dist_dir = warm_path / 'dist'
        build_dir.mkdir()
        dist_dir.mkdir()
        build_cache = build_dir / 'cache.bin'
        dist_out = dist_dir / 'out.bin'
        build_cache.write_bytes(b'\xca\xfe\xba\xbe')
        dist_out.write_bytes(b'\xfe\xed\xfa\xce')
        stray_txt = warm_path / 'stray.txt'
        stray_txt.write_text('stray untracked\n')

        # Create a second merge_commit_b and reset in place
        merge_commit_b = await _get_merge_commit(
            multi_ops, 'multi-dir-b', 'multi_b.py',
        )
        await multi_ops.reset_persistent_merge_worktree(merge_commit_b)

        # BOTH configured build-artifact dirs must survive (warm retained)
        assert build_cache.exists(), (
            'build/cache.bin must be retained (build/ is a configured artifact dir)'
        )
        assert dist_out.exists(), (
            'dist/out.bin must be retained (dist/ is a configured artifact dir)'
        )

        # Stray untracked file must be cleaned
        assert not stray_txt.exists(), (
            'stray.txt must be cleaned by git clean -xfd'
        )


# ---------------------------------------------------------------------------
# Task 1952 — second persistent warm worktree `_offline-deep` (PRD δ / §5 C5)
# ---------------------------------------------------------------------------


def test_git_config_persistent_offline_deep_worktree_knob():
    """GitConfig knob for the second persistent offline-deep worktree.

    Mirrors test_git_config_persistent_merge_worktree_knobs.
    Step 3 (RED): the field does not yet exist — test must fail before impl.
    """
    # Default: feature off
    cfg_default = GitConfig()
    assert cfg_default.persistent_offline_deep_worktree is False, (
        'persistent_offline_deep_worktree must default to False (feature off)'
    )

    # Round-trip True
    cfg_on = GitConfig(persistent_offline_deep_worktree=True)
    assert cfg_on.persistent_offline_deep_worktree is True, (
        'persistent_offline_deep_worktree=True must round-trip'
    )


@pytest.mark.asyncio
class TestPersistentOfflineDeepWorktree:
    """Integration tests for reset_persistent_offline_deep_worktree and its exemptions.

    Steps 1–10 of task 1952 (PRD δ / §5 C5): a SECOND persistent warm
    worktree, dedicated to the offline-deep lane worker (β2), modeled on
    ``TestPersistentMergeWorktree`` above but with its OWN never-shared
    ``target/``.
    """

    # ------------------------------------------------------------------
    # Step 1 — module constant + path property
    # ------------------------------------------------------------------

    async def test_persistent_offline_deep_worktree_path_property(
        self, git_ops: GitOps,
    ):
        """persistent_offline_deep_worktree_path == worktree_base / '_offline-deep'.

        Step 1 (RED): constant and property are absent today
        (AttributeError/ImportError).
        """
        assert PERSISTENT_OFFLINE_DEEP_WORKTREE_NAME == '_offline-deep'
        assert git_ops.persistent_offline_deep_worktree_path == (
            git_ops.worktree_base / '_offline-deep'
        )

    # ------------------------------------------------------------------
    # Step 5 — create-once path + prune-exemption
    # ------------------------------------------------------------------

    async def test_reset_persistent_offline_deep_worktree_create_once_and_prune_exempt(
        self, git_ops: GitOps,
    ):
        """reset_persistent_offline_deep_worktree creates on first call; prune-exempt.

        Mirrors test_reset_persistent_merge_worktree_create_once +
        test_prune_skips_persistent_worktree, combined for the offline-deep
        worktree.

        Step 5 (RED): method absent today — test must fail before impl.
        """
        merge_commit = await _get_merge_commit(
            git_ops, 'offline-deep-create-1', 'offline_deep_create.py',
        )

        warm_path = await git_ops.reset_persistent_offline_deep_worktree(merge_commit)

        # Returns the fixed path
        assert warm_path == git_ops.persistent_offline_deep_worktree_path
        assert warm_path.exists()

        # Path is a registered git worktree
        registered = registered_worktree_paths(git_ops.project_root)
        assert str(warm_path.resolve()) in registered, (
            f'_offline-deep not in registered worktrees: {registered}'
        )

        # HEAD of warm worktree == merge_commit
        _, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=warm_path,
        )
        assert head_sha.strip() == merge_commit.strip(), (
            f'warm worktree HEAD {head_sha.strip()!r} != merge_commit {merge_commit.strip()!r}'
        )

        # --- Prune-exempt: create an ephemeral _merge-<uuid> worktree ---
        ephemeral_wt, _ = await git_ops._create_merge_worktree()
        assert ephemeral_wt.exists()

        removed = await git_ops.prune_stale_merge_worktrees()

        assert any(
            '_merge-' in r and not r.endswith('_offline-deep')
            for r in removed
        ), f'ephemeral worktree must appear in removed list: {removed}'
        assert not any(
            r.endswith('_offline-deep') for r in removed
        ), f'_offline-deep must NOT appear in removed list: {removed}'

        # _offline-deep worktree still on disk and registered
        assert warm_path.exists(), '_offline-deep must survive prune'
        assert await git_ops._is_registered_worktree(warm_path), (
            '_offline-deep must still be registered after prune'
        )

        # Ephemeral is gone
        assert not ephemeral_wt.exists(), (
            'ephemeral _merge-<uuid> must be gone after prune'
        )

    # ------------------------------------------------------------------
    # Step 7 — reset-in-place on an EXISTING warm worktree + dedicated target/
    # ------------------------------------------------------------------

    async def test_reset_persistent_offline_deep_worktree_reset_in_place_retains_own_target(
        self, git_ops: GitOps,
    ):
        """reset_persistent_offline_deep_worktree resets in-place on a second call.

        Verifies:
        - Still the same single registered path after reset.
        - HEAD updated to the new merge_commit B.
        - Tracked source reflects B (not A).
        - target/cache.bin STILL EXISTS (target/ retained — self-warming).
        - stray.txt was removed (git clean -xfd cleaned except target/).
        - C5: the offline-deep target/ is physically distinct from the merge
          lane's target/ (never shared or overlaid).

        Step 7 (RED): reset-in-place branch not yet implemented (second call
        currently hits create-once self-heal / raises or mis-behaves).
        """
        # --- First reset: create at merge_commit A ---
        merge_commit_a = await _get_merge_commit(
            git_ops, 'offline-deep-reset-a', 'offline_deep_a.py',
        )
        warm_path = await git_ops.reset_persistent_offline_deep_worktree(merge_commit_a)
        assert warm_path.exists()

        # Simulate a warm build: write a build artifact and a stray file
        target_dir = warm_path / 'target'
        target_dir.mkdir()
        cache_bin = target_dir / 'cache.bin'
        cache_bin.write_bytes(b'\xde\xad\xbe\xef')
        stray_txt = warm_path / 'stray.txt'
        stray_txt.write_text('stray untracked\n')

        # --- Second reset: create a different merge_commit B ---
        merge_commit_b = await _get_merge_commit(
            git_ops, 'offline-deep-reset-b', 'offline_deep_b.py',
        )
        warm_path_b = await git_ops.reset_persistent_offline_deep_worktree(merge_commit_b)

        # Same single registered path
        assert warm_path_b == git_ops.persistent_offline_deep_worktree_path
        assert warm_path_b == warm_path, 'path must not change on second call'

        # Only one _offline-deep worktree registered
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_ops.project_root,
        )
        assert rc == 0
        registered = [
            line[len('worktree '):].strip()
            for line in out.splitlines()
            if line.startswith('worktree ')
        ]
        offline_deep_paths = [p for p in registered if p.endswith('_offline-deep')]
        assert len(offline_deep_paths) == 1, (
            f'expected exactly 1 _offline-deep registration, got {offline_deep_paths}'
        )

        # HEAD == merge_commit_b (not A)
        _, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=warm_path_b,
        )
        assert head_sha.strip() == merge_commit_b.strip(), (
            f'HEAD should be B={merge_commit_b[:8]}, got {head_sha.strip()[:8]}'
        )

        # Source reflects B: offline_deep_b.py present, offline_deep_a.py absent
        assert (warm_path_b / 'offline_deep_b.py').exists(), (
            'offline_deep_b.py (B commit) should be present in warm worktree'
        )
        assert not (warm_path_b / 'offline_deep_a.py').exists(), (
            'offline_deep_a.py (A commit) should NOT be present after reset to B'
        )

        # target/cache.bin STILL EXISTS (target/ retained -> self-warming)
        assert cache_bin.exists(), (
            'target/cache.bin must be retained (self-warming build artifact)'
        )

        # stray.txt removed (git clean -xfd removed it)
        assert not stray_txt.exists(), (
            'stray.txt must be cleaned by git clean -xfd'
        )

        # C5: dedicated target/ — never shared with or overlaying the merge lane's
        assert (
            git_ops.persistent_offline_deep_worktree_path / 'target'
            != git_ops.persistent_merge_worktree_path / 'target'
        ), (
            'offline-deep target/ must be physically distinct from the merge '
            'lane target/ (C5)'
        )

    # ------------------------------------------------------------------
    # Step 9 — cleanup_merge_worktree is a no-op on the fixed offline-deep path
    # ------------------------------------------------------------------

    async def test_cleanup_merge_worktree_noop_on_offline_deep_path(
        self, git_ops: GitOps,
    ):
        """cleanup_merge_worktree is a no-op on _offline-deep (it survives).

        Mirrors test_cleanup_merge_worktree_noop_on_persistent_path.

        Step 9 (RED): the current guard only exempts
        persistent_merge_worktree_path, so the offline-deep path would be
        force-removed.
        """
        merge_commit = await _get_merge_commit(
            git_ops, 'offline-deep-cleanup-1', 'offline_deep_cleanup.py',
        )
        warm_path = await git_ops.reset_persistent_offline_deep_worktree(merge_commit)
        assert warm_path.exists()

        # Call cleanup on the fixed path — must be a no-op
        await git_ops.cleanup_merge_worktree(warm_path)

        # Offline-deep worktree still registered and still on disk
        assert warm_path.exists(), (
            '_offline-deep worktree must survive cleanup_merge_worktree'
        )
        assert await git_ops._is_registered_worktree(warm_path), (
            '_offline-deep worktree must still be registered after cleanup call'
        )


# ---------------------------------------------------------------------------
# Task 1699 — per-host disk-persistent attempt counter (step-3 RED)
# ---------------------------------------------------------------------------


class TestHostVerifyAttemptCounter:
    """Disk-persistent per-host attempt counter for the verify-merge CLI.

    Step-3 (RED): _bump_host_verify_attempt_count absent today — AttributeError.
    """

    def test_counter_monotonically_increasing(self, git_ops: GitOps):
        """Successive calls return 1-based monotonically increasing counts."""
        assert git_ops._bump_host_verify_attempt_count() == 1
        assert git_ops._bump_host_verify_attempt_count() == 2
        assert git_ops._bump_host_verify_attempt_count() == 3

    def test_counter_persists_across_instances(self, git_config: GitConfig, git_repo: Path):
        """Counter survives across separate stateless GitOps instances (separate CLI invocations)."""
        ops1 = GitOps(git_config, git_repo)
        ops2 = GitOps(git_config, git_repo)
        ops3 = GitOps(git_config, git_repo)

        c1 = ops1._bump_host_verify_attempt_count()
        c2 = ops2._bump_host_verify_attempt_count()
        c3 = ops3._bump_host_verify_attempt_count()

        assert c1 == 1
        assert c2 == 2
        assert c3 == 3

    def test_counter_failsafe_on_corrupt_file(self, git_config: GitConfig, git_repo: Path):
        """A corrupt counter file is treated as 0; next call returns 1 (no exception)."""
        ops = GitOps(git_config, git_repo)
        # Manually write garbage into the counter file location
        ops.worktree_base.mkdir(parents=True, exist_ok=True)
        counter_file = ops.worktree_base / '.merge_verify_host_attempts'
        counter_file.write_text('not-an-integer\n')

        # Must not raise; must treat corrupt file as 0 and return 1
        result = ops._bump_host_verify_attempt_count()
        assert result == 1, f'Corrupt file must be treated as 0; got count={result}'

    def test_counter_failsafe_missing_file(self, git_config: GitConfig, git_repo: Path):
        """A missing counter file is treated as 0; first call returns 1 (no exception)."""
        ops = GitOps(git_config, git_repo)
        # Ensure no counter file exists
        counter_file = ops.worktree_base / '.merge_verify_host_attempts'
        if counter_file.exists():
            counter_file.unlink()

        result = ops._bump_host_verify_attempt_count()
        assert result == 1, f'Missing file must be treated as 0; got count={result}'


# ---------------------------------------------------------------------------
# Task 1699 — acquire_host_verify_worktree integration tests (step-5 RED)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAcquireHostVerifyWorktree:
    """Integration tests for acquire_host_verify_worktree.

    Step-5 (RED): method absent today — AttributeError.
    """

    async def test_knob_off_returns_ephemeral(
        self, git_config: GitConfig, git_repo: Path,
    ):
        """Knob OFF: returns an ephemeral _merge-<uuid> path, NOT the fixed warm path."""
        ops = GitOps(git_config, git_repo)
        merge_sha = await _get_merge_commit(ops, 'knob-off-a', 'knob_off_a.py')

        wt = await ops.acquire_host_verify_worktree(merge_sha)
        try:
            warm_path = ops.persistent_merge_worktree_path
            assert wt.name.startswith('_merge-'), (
                f'Expected ephemeral _merge-<uuid>; got: {wt}'
            )
            assert wt.resolve() != warm_path.resolve(), (
                f'Knob OFF must not use the fixed warm path; got: {wt}'
            )
            assert not warm_path.exists(), (
                'Warm path must NOT be created when knob is off'
            )
        finally:
            await ops.cleanup_merge_worktree(wt)

    async def test_knob_on_every_n_0_returns_warm_path(
        self, git_config: GitConfig, git_repo: Path,
    ):
        """Knob ON, every_n=0 (disabled): consecutive calls return the same fixed warm path."""
        cfg = git_config.model_copy(update={
            'persistent_merge_worktree': True,
            'persistent_merge_worktree_safety_valve_every_n': 0,
        })
        ops = GitOps(cfg, git_repo)
        warm_path = ops.persistent_merge_worktree_path

        sha1 = await _get_merge_commit(ops, 'warm-call1', 'warm_call1.py')
        wt1 = await ops.acquire_host_verify_worktree(sha1)
        assert wt1.resolve() == warm_path.resolve(), (
            f'First call with knob ON must return warm path; got: {wt1}'
        )

        # Plant a fake target/ cache to verify invariant 1 (retained across reset)
        target_dir = warm_path / 'target'
        target_dir.mkdir(exist_ok=True)
        cache_file = target_dir / 'cache.bin'
        cache_file.write_bytes(b'\xde\xad\xbe\xef')

        sha2 = await _get_merge_commit(ops, 'warm-call2', 'warm_call2.py')
        wt2 = await ops.acquire_host_verify_worktree(sha2)
        assert wt2.resolve() == warm_path.resolve(), (
            f'Second call must also return the same warm path; got: {wt2}'
        )

        # Exactly one _merge-verify registered (not multiple ephemeral worktrees)
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_repo,
        )
        worktree_paths = [
            line.split(' ', 1)[1]
            for line in out.splitlines()
            if line.startswith('worktree ')
        ]
        merge_verify_paths = [p for p in worktree_paths if '_merge-verify' in p]
        assert len(merge_verify_paths) == 1, (
            f'Exactly one _merge-verify worktree expected; got: {merge_verify_paths}'
        )

        # target/ retained (invariant 1)
        assert cache_file.exists(), (
            'target/cache.bin must be retained across reset-in-place (warm invariant 1)'
        )

    async def test_knob_on_every_n_1_always_uses_ephemeral(
        self, git_config: GitConfig, git_repo: Path,
    ):
        """Knob ON, every_n=1: every call is safety-valve-due → ephemeral, warm NOT created."""
        cfg = git_config.model_copy(update={
            'persistent_merge_worktree': True,
            'persistent_merge_worktree_safety_valve_every_n': 1,
        })
        ops = GitOps(cfg, git_repo)
        warm_path = ops.persistent_merge_worktree_path

        sha = await _get_merge_commit(ops, 'valve-n1', 'valve_n1.py')
        wt = await ops.acquire_host_verify_worktree(sha)
        try:
            assert wt.resolve() != warm_path.resolve(), (
                'every_n=1: first call must be valve-due → ephemeral path'
            )
            assert not warm_path.exists(), (
                'every_n=1: fixed warm worktree must NOT be created'
            )
        finally:
            await ops.cleanup_merge_worktree(wt)

    async def test_knob_on_every_n_3_call3_uses_ephemeral(
        self, git_config: GitConfig, git_repo: Path,
    ):
        """Knob ON, every_n=3: calls 1 and 2 → warm; call 3 → ephemeral (valve due)."""
        cfg = git_config.model_copy(update={
            'persistent_merge_worktree': True,
            'persistent_merge_worktree_safety_valve_every_n': 3,
        })
        ops = GitOps(cfg, git_repo)
        warm_path = ops.persistent_merge_worktree_path

        sha1 = await _get_merge_commit(ops, 'valve-n3-a', 'valve_n3_a.py')
        wt1 = await ops.acquire_host_verify_worktree(sha1)
        assert wt1.resolve() == warm_path.resolve(), 'Call 1 must use warm path'

        sha2 = await _get_merge_commit(ops, 'valve-n3-b', 'valve_n3_b.py')
        wt2 = await ops.acquire_host_verify_worktree(sha2)
        assert wt2.resolve() == warm_path.resolve(), 'Call 2 must use warm path'

        sha3 = await _get_merge_commit(ops, 'valve-n3-c', 'valve_n3_c.py')
        wt3 = await ops.acquire_host_verify_worktree(sha3)
        try:
            assert wt3.resolve() != warm_path.resolve(), (
                'Call 3 (every_n=3) must be valve-due → ephemeral path'
            )
        finally:
            await ops.cleanup_merge_worktree(wt3)


# ---------------------------------------------------------------------------
# parse_diff_line_ranges — pure function unit tests (step-3)
# ---------------------------------------------------------------------------

CANNED_DIFF_TWO_FILES = """\
diff --git a/src/foo.rs b/src/foo.rs
index aaaaaa..bbbbbb 100644
--- a/src/foo.rs
+++ b/src/foo.rs
@@ -10,3 +10,2 @@
 context
-deleted line 1
-deleted line 2
+added replacement
@@ -40,1 +41,1 @@
-old single line
+new single line
diff --git a/src/bar.rs b/src/bar.rs
index cccccc..dddddd 100644
--- a/src/bar.rs
+++ b/src/bar.rs
@@ -5,2 +5,3 @@
 context
-removed line
+inserted a
+inserted b
+inserted c
"""

CANNED_DIFF_INSERTION_ONLY = """\
diff --git a/src/baz.rs b/src/baz.rs
index 000000..111111 100644
--- a/src/baz.rs
+++ b/src/baz.rs
@@ -7,0 +8,3 @@
+new line 1
+new line 2
+new line 3
"""

CANNED_DIFF_DELETION_ONLY = """\
diff --git a/src/qux.rs b/src/qux.rs
index 000000..111111 100644
--- a/src/qux.rs
+++ b/src/qux.rs
@@ -20,4 +20,0 @@
-del 1
-del 2
-del 3
-del 4
"""

# File completely deleted — +++ /dev/null, no new path.
CANNED_DIFF_FILE_DELETED = """\
diff --git a/src/gone.rs b/src/gone.rs
deleted file mode 100644
index aaaaaa..000000
--- a/src/gone.rs
+++ /dev/null
@@ -1,5 +0,0 @@
-line 1
-line 2
-line 3
-line 4
-line 5
"""

# Pure rename with no content changes (R100) — no --- / +++ / hunk lines.
CANNED_DIFF_PURE_RENAME = """\
diff --git a/src/old_name.rs b/src/new_name.rs
similarity index 100%
rename from src/old_name.rs
rename to src/new_name.rs
"""

# Rename with content changes — old path vanishes, new path gets hunk ranges.
CANNED_DIFF_RENAME_WITH_CHANGES = """\
diff --git a/src/old_mod.rs b/src/new_mod.rs
similarity index 80%
rename from src/old_mod.rs
rename to src/new_mod.rs
index aaaaaa..bbbbbb 100644
--- a/src/old_mod.rs
+++ b/src/new_mod.rs
@@ -10,3 +10,4 @@
 context
-deleted line
+added line 1
+added line 2
"""

# New file — --- /dev/null, +++ b/src/new.rs.
CANNED_DIFF_NEW_FILE = """\
diff --git a/src/new.rs b/src/new.rs
new file mode 100644
index 000000..bbbbbb
--- /dev/null
+++ b/src/new.rs
@@ -0,0 +1,5 @@
+line 1
+line 2
+line 3
+line 4
+line 5
"""

# An added *content* line whose text begins with '++ b/' renders in a unified
# diff as '+++ b/…' — indistinguishable at a string-prefix level from a real
# '+++ b/<path>' file header.  A robust new-side parser must only treat such a
# line as a header when it immediately follows the '--- ' old-side header, not
# when it sits in a hunk body.  Here the injected content line and the second
# real hunk both belong to src/real.rs.
CANNED_DIFF_CONTENT_LOOKS_LIKE_HEADER = """\
diff --git a/src/real.rs b/src/real.rs
index aaaaaa..bbbbbb 100644
--- a/src/real.rs
+++ b/src/real.rs
@@ -1,0 +2,3 @@
+normal added line
+++ b/injected.rs
+another normal line
@@ -50,0 +80,1 @@
+later hunk line
"""


class TestParseDiffLineRanges:
    """Unit tests for parse_diff_line_ranges (pure function, no git invocation)."""

    def _fn(self):
        from orchestrator.git_ops import parse_diff_line_ranges
        return parse_diff_line_ranges

    def test_two_files_multi_hunk(self):
        fn = self._fn()
        result = fn(CANNED_DIFF_TWO_FILES)
        # src/foo.rs: hunk @@ -10,3 → old_start=10, old_count=3 → (10, 12)
        #             hunk @@ -40,1 → old_start=40, old_count=1 → (40, 40)
        assert 'src/foo.rs' in result
        assert (10, 12) in result['src/foo.rs']
        assert (40, 40) in result['src/foo.rs']
        # src/bar.rs: hunk @@ -5,2 → old_start=5, old_count=2 → (5, 6)
        assert 'src/bar.rs' in result
        assert (5, 6) in result['src/bar.rs']

    def test_empty_diff_returns_empty_dict(self):
        fn = self._fn()
        assert fn('') == {}

    def test_insertion_only_hunk_uses_anchor_range(self):
        """@@ -7,0 +8,3 @@ (pure insertion) maps to a point range (7, 7)."""
        fn = self._fn()
        result = fn(CANNED_DIFF_INSERTION_ONLY)
        assert 'src/baz.rs' in result
        ranges = result['src/baz.rs']
        # old_start=7, old_count=0 → point range (7, 7)
        assert (7, 7) in ranges

    def test_deletion_only_hunk_counted_on_old_side(self):
        """@@ -20,4 +20,0 @@ maps to (20, 23)."""
        fn = self._fn()
        result = fn(CANNED_DIFF_DELETION_ONLY)
        assert 'src/qux.rs' in result
        ranges = result['src/qux.rs']
        # old_start=20, old_count=4 → (20, 23)
        assert (20, 23) in ranges

    def test_no_unexpected_keys(self):
        fn = self._fn()
        result = fn(CANNED_DIFF_TWO_FILES)
        assert set(result.keys()) == {'src/foo.rs', 'src/bar.rs'}

    # --- deleted / renamed / new-file edge cases (amendment, suggestion 1+2) ---

    def test_file_deletion_records_old_path_with_sentinel(self):
        """'+++ /dev/null' → old path represented with whole-file sentinel.

        A task that deletes a file must not appear stackable with any task that
        modifies the same file.  The sentinel ensures the shared-file intersection
        always returns non-stackable.
        """
        from orchestrator.git_ops import _WHOLE_FILE_SENTINEL
        fn = self._fn()
        result = fn(CANNED_DIFF_FILE_DELETED)
        assert 'src/gone.rs' in result, 'Deleted file path must be in result'
        assert _WHOLE_FILE_SENTINEL in result['src/gone.rs'], (
            'Deleted file must carry the whole-file sentinel'
        )
        # '/dev/null' must never appear as a key.
        assert all('/dev/null' not in k for k in result), (
            '/dev/null must not be a key in the result dict'
        )

    def test_pure_rename_records_old_path_with_sentinel(self):
        """Pure rename (R100, no hunks) → old path with sentinel; new path absent.

        The old file is gone; any task modifying the old name conflicts.
        """
        from orchestrator.git_ops import _WHOLE_FILE_SENTINEL
        fn = self._fn()
        result = fn(CANNED_DIFF_PURE_RENAME)
        assert 'src/old_name.rs' in result, 'Renamed-from path must be in result'
        assert _WHOLE_FILE_SENTINEL in result['src/old_name.rs'], (
            'Renamed-from path must carry the whole-file sentinel'
        )
        # New name has no hunks in a pure rename — absent from result.
        assert 'src/new_name.rs' not in result, (
            'Pure rename: new path has no hunk ranges, must not appear'
        )

    def test_rename_with_changes_records_old_sentinel_and_new_hunks(self):
        """Rename + content changes → old path sentinel + new path with hunk ranges."""
        from orchestrator.git_ops import _WHOLE_FILE_SENTINEL
        fn = self._fn()
        result = fn(CANNED_DIFF_RENAME_WITH_CHANGES)
        # Old path must carry the sentinel.
        assert 'src/old_mod.rs' in result, 'Old (renamed-from) path must be in result'
        assert _WHOLE_FILE_SENTINEL in result['src/old_mod.rs'], (
            'Old path must carry the whole-file sentinel'
        )
        # New path must carry hunk ranges from the content change.
        assert 'src/new_mod.rs' in result, 'New (renamed-to) path must be in result'
        # @@ -10,3 → old_start=10, old_count=3 → (10, 12)
        assert (10, 12) in result['src/new_mod.rs'], (
            'New path must record the content-change hunk range'
        )

    def test_new_file_records_new_path_normally(self):
        """'--- /dev/null' (new file) → new path recorded with hunk ranges; no /dev/null key."""
        fn = self._fn()
        result = fn(CANNED_DIFF_NEW_FILE)
        assert 'src/new.rs' in result, 'New file path must be in result'
        # @@ -0,0 +1,5 @@ → old_start=0, old_count=0 → point range (0, 0)
        assert (0, 0) in result['src/new.rs'], (
            'New-file insertion hunk must map to point range (0, 0)'
        )
        assert all('/dev/null' not in k for k in result), (
            '/dev/null must not be a key in the result dict'
        )


# ---------------------------------------------------------------------------
# get_changed_line_ranges — async method unit tests (step-5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestGetChangedLineRanges:
    """PRD merge-pre-verify-screen §7 S1.3 ref: real git, not a mocked ``_run``."""

    @staticmethod
    def _commit_on(repo: Path, branch: str, name: str, text: str = 'changed\n') -> None:
        _git(repo, 'checkout', '-q', '-b', branch, 'main')
        (repo / name).write_text(text)
        _git(repo, 'add', name)
        _git(repo, 'commit', '-q', '-m', f'add {name}')
        _git(repo, 'checkout', '-q', 'main')

    async def test_returns_exact_old_side_ranges_whatever_the_colour_config(
        self, git_config, git_repo,
    ):
        lines = [f'line {n}\n' for n in range(1, 11)]
        (git_repo / 'lines.txt').write_text(''.join(lines))
        _git(git_repo, 'add', 'lines.txt')
        _git(git_repo, 'commit', '-q', '-m', 'add lines.txt')
        lines[4] = 'line 5 changed\n'
        self._commit_on(git_repo, 'task/31', 'lines.txt', ''.join(lines))
        _git(git_repo, 'config', 'color.ui', 'always')
        ops = GitOps(git_config, git_repo)

        result = await ops.get_changed_line_ranges('31')

        assert result == {'lines.txt': [(5, 5)]}

    async def test_branch_with_no_commits_returns_empty_dict(self, git_config, git_repo):
        _git(git_repo, 'branch', 'task/789', 'main')
        ops = GitOps(git_config, git_repo)

        assert await ops.get_changed_line_ranges('789') == {}

    async def test_bare_id_diffs_the_task_branch_not_a_same_named_ref(self, git_config, git_repo):
        self._commit_on(git_repo, 'task/5563', 'task_file.txt')
        self._commit_on(git_repo, '5563', 'unrelated_file.txt')
        ops = GitOps(git_config, git_repo)

        result = await ops.get_changed_line_ranges('5563')

        assert set(result) == {'task_file.txt'}

    async def test_bare_id_never_resolves_as_an_abbreviated_commit_sha(
        self, git_config, git_repo,
    ):
        self._commit_on(git_repo, 'scratch', 'unrelated_file.txt')
        abbrev = subprocess.run(
            ['git', 'rev-parse', '--short=7', 'scratch'],
            cwd=git_repo, check=True, capture_output=True, text=True,
        ).stdout.strip()
        _git(git_repo, 'branch', '-q', '-D', 'scratch')
        self._commit_on(git_repo, f'task/{abbrev}', 'task_file.txt')
        ops = GitOps(git_config, git_repo)

        result = await ops.get_changed_line_ranges(abbrev)

        assert set(result) == {'task_file.txt'}

    async def test_prefixed_ref_still_works(self, git_config, git_repo):
        self._commit_on(git_repo, 'task/77', 'task_file.txt')
        ops = GitOps(git_config, git_repo)

        result = await ops.get_changed_line_ranges('task/77')

        assert set(result) == {'task_file.txt'}

    async def test_missing_ref_raises_naming_ref_rc_and_stderr(self, git_config, git_repo):
        ops = GitOps(git_config, git_repo)

        with pytest.raises(GitQueryFailed) as excinfo:
            await ops.get_changed_line_ranges('9999')

        message = str(excinfo.value)
        assert 'main...task/9999' in message
        assert 'exited 128' in message
        assert 'task/9999' in message.partition('exited 128')[2]


# ---------------------------------------------------------------------------
# parse_diff_added_line_ranges — NEW-side pure parser unit tests (task 2750)
# ---------------------------------------------------------------------------


class TestParseDiffAddedLineRanges:
    """Unit tests for parse_diff_added_line_ranges (pure function, no git).

    NEW-side (HEAD-relative) counterpart of parse_diff_line_ranges.  Reviewer
    ``location`` line numbers are new-side, so scoping post-amendment review
    to the amendment delta needs new-side hunk ranges, keyed by the
    ``+++ b/<path>`` new path.  A hunk header ``@@ -x,y +a,b @@`` describes
    new-side lines ``[a, a + max(b, 1) - 1]``; a hunk with new-count ``0``
    (pure deletion) contributes no new-side range.
    """

    def _fn(self):
        from orchestrator.git_ops import parse_diff_added_line_ranges
        return parse_diff_added_line_ranges

    def test_modified_file_new_side_ranges_keyed_by_new_path(self):
        """(a) A modified file yields new-side (start,end) tuples per +++ b/ path."""
        fn = self._fn()
        result = fn(CANNED_DIFF_TWO_FILES)
        # src/bar.rs: @@ -5,2 +5,3 @@ → new_start=5, new_count=3 → (5, 7)
        assert 'src/bar.rs' in result
        assert (5, 7) in result['src/bar.rs']

    def test_multiple_hunks_accumulate(self):
        """(b) Multiple hunks in one file accumulate as multiple new-side ranges."""
        fn = self._fn()
        result = fn(CANNED_DIFF_TWO_FILES)
        # src/foo.rs: @@ -10,3 +10,2 @@ → (10, 11); @@ -40,1 +41,1 @@ → (41, 41)
        assert 'src/foo.rs' in result
        assert (10, 11) in result['src/foo.rs']
        assert (41, 41) in result['src/foo.rs']

    def test_new_file_maps_to_full_new_side_range(self):
        """(c) A new file @@ -0,0 +1,N @@ → (1, N)."""
        fn = self._fn()
        result = fn(CANNED_DIFF_NEW_FILE)
        # @@ -0,0 +1,5 @@ → new_start=1, new_count=5 → (1, 5)
        assert 'src/new.rs' in result
        assert (1, 5) in result['src/new.rs']

    def test_pure_deletion_hunk_contributes_no_new_side_range(self):
        """(d) A pure-deletion hunk (new_count==0) contributes NO new-side range."""
        fn = self._fn()
        result = fn(CANNED_DIFF_DELETION_ONLY)
        # @@ -20,4 +20,0 @@ → new_count=0 → no new-side range recorded.
        assert result.get('src/qux.rs', []) == []

    def test_fully_deleted_file_produces_no_new_side_entry(self):
        """(e) A fully deleted file (+++ /dev/null) has no new-side entry."""
        fn = self._fn()
        result = fn(CANNED_DIFF_FILE_DELETED)
        assert 'src/gone.rs' not in result, (
            'A deleted file has no new-side path, so no entry'
        )
        assert all('/dev/null' not in k for k in result), (
            '/dev/null must never be a key in the result dict'
        )

    def test_empty_diff_returns_empty_dict(self):
        """(f) Empty/header-only diff → {}."""
        fn = self._fn()
        assert fn('') == {}

    def test_content_line_resembling_new_file_header_is_not_a_header(self):
        """(g) A hunk-body '+++ b/…' content line is NOT parsed as a file header.

        An added content line whose text begins with '++ b/' renders as
        '+++ b/…' in a unified diff.  It must not reset current_file: the bogus
        path must never become a key, and the file's later hunks must stay
        attributed to the real +++ b/ path.  (Regression: task 2750 amendment —
        reviewer robustness note on parse_diff_added_line_ranges.)
        """
        fn = self._fn()
        result = fn(CANNED_DIFF_CONTENT_LOOKS_LIKE_HEADER)
        assert 'injected.rs' not in result, (
            "a hunk-body '+++ b/injected.rs' content line must not be treated "
            'as a new-file header'
        )
        # Both hunks belong to the real file: (2,4) from @@ +2,3 and (80,80)
        # from @@ +80,1 — the second must not be misattributed to a bogus path.
        assert result.get('src/real.rs') == [(2, 4), (80, 80)]


@pytest.mark.asyncio
class TestGetNewSideChangedLineRanges:
    """Unit tests for GitOps.get_new_side_changed_line_ranges (task 2750).

    New-side counterpart of get_changed_line_ranges: runs the diff in the
    *worktree* (not project_root), over ``{from_sha}..HEAD`` (not
    ``main...ref``), and delegates to the new-side parser.
    """

    async def test_invokes_correct_git_command_in_worktree(
        self, git_config, git_repo,
    ):
        """git diff {from_sha}..HEAD --unified=0 --no-color, cwd=worktree."""
        ops = GitOps(git_config, git_repo)
        worktree = git_repo / 'wt'
        from_sha = 'abc123'

        captured: list[tuple[list[str], object]] = []

        async def mock_run(cmd, cwd=None):
            captured.append((cmd, cwd))
            return (0, CANNED_DIFF_TWO_FILES, '')

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            await ops.get_new_side_changed_line_ranges(worktree, from_sha)

        assert len(captured) == 1
        cmd, cwd = captured[0]
        assert 'git' in cmd
        assert 'diff' in cmd
        assert f'{from_sha}..HEAD' in cmd
        assert '--unified=0' in cmd
        assert '--no-color' in cmd
        assert cwd == worktree

    async def test_returns_new_side_parsed_ranges(self, git_config, git_repo):
        """Returns exactly parse_diff_added_line_ranges(<canned diff>)."""
        from orchestrator.git_ops import parse_diff_added_line_ranges
        ops = GitOps(git_config, git_repo)
        worktree = git_repo / 'wt'

        async def mock_run(cmd, cwd=None):
            return (0, CANNED_DIFF_TWO_FILES, '')

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await ops.get_new_side_changed_line_ranges(
                worktree, 'base-sha',
            )

        assert result == parse_diff_added_line_ranges(CANNED_DIFF_TWO_FILES)

    async def test_empty_diff_returns_empty_dict(self, git_config, git_repo):
        ops = GitOps(git_config, git_repo)
        worktree = git_repo / 'wt'

        async def mock_run(cmd, cwd=None):
            return (0, '', '')

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await ops.get_new_side_changed_line_ranges(
                worktree, 'base-sha',
            )

        assert result == {}


# ---------------------------------------------------------------------------
# Shared helpers: branch/worktree creation + clean-state assertion
# ---------------------------------------------------------------------------


async def _make_member(
    git_ops: GitOps,
    name: str,
    base_ref: str,
    filename: str,
    content: str,
) -> Path:
    """Create branch task/<name> off base_ref, write filename, commit.

    Returns the worktree path (git_ops.worktree_base/<name>).  Used by
    TestRebaseOntoArbitraryRef, TestStackTrainBranchesHappyPath, and
    TestStackTrainBranchesConflictEject — all need a branch with a single-file
    edit off an arbitrary base ref.  Mirrors the make_stacked_member helper in
    test_atomic_train_merge.py.
    """
    full_branch = f'{git_ops.config.branch_prefix}{name}'
    wt_path = git_ops.worktree_base / name
    wt_path.parent.mkdir(parents=True, exist_ok=True)
    await _run(
        ['git', 'worktree', 'add', '-b', full_branch, str(wt_path), base_ref],
        cwd=git_ops.project_root,
    )
    await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=wt_path)
    await _run(['git', 'config', 'user.name', 'Test'], cwd=wt_path)
    (wt_path / filename).write_text(content)
    await _run(['git', 'add', '-A'], cwd=wt_path)
    await _run(['git', 'commit', '-m', f'Add {filename}'], cwd=wt_path)
    return wt_path


async def _assert_no_rebase_in_progress(wt_path: Path) -> None:
    """Assert the worktree has no rebase in progress.

    Resolves the worktree's actual gitdir via ``git rev-parse --git-dir`` and
    checks that the ``rebase-merge`` directory is absent.  This is the correct
    clean-state check for both regular repos and ``git worktree add`` worktrees
    (where ``.git`` is a file pointer, not a directory).  A vacuous ``git
    status`` exit-code check does NOT distinguish mid-rebase from clean state.
    """
    _, gitdir_str, _ = await _run(['git', 'rev-parse', '--git-dir'], cwd=wt_path)
    gitdir = Path(gitdir_str.strip())
    if not gitdir.is_absolute():
        gitdir = wt_path / gitdir
    rebase_merge = gitdir / 'rebase-merge'
    assert not rebase_merge.exists(), (
        f'rebase-merge directory {rebase_merge} should not exist — '
        'rebase was not properly aborted'
    )


# ---------------------------------------------------------------------------
# step-1: rebase_onto_main generalized with optional onto= kwarg
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRebaseOntoArbitraryRef:
    """rebase_onto_main(worktree, onto=<ref>) rebases onto an arbitrary ref.

    Currently RED: rebase_onto_main has no `onto` kwarg — calling it with
    onto=... raises TypeError.
    """

    async def test_onto_sibling_branch_clean_returns_true(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """Rebasing a feature (edits fileB) onto a base branch (edits fileA)
        returns True and the feature worktree now contains fileA.
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        await _make_member(git_ops, 'base-rb', 'main', 'fileA.txt', 'content A\n')
        feature_wt = await _make_member(
            git_ops, 'feature-rb', 'main', 'fileB.txt', 'content B\n',
        )
        base_branch = f'{git_ops.config.branch_prefix}base-rb'

        result = await git_ops.rebase_onto_main(feature_wt, onto=base_branch)

        assert result is True
        # After rebasing onto the base branch, fileA should now be in the
        # feature worktree (it was introduced by the base branch).
        assert (feature_wt / 'fileA.txt').exists(), (
            'fileA.txt should be present after rebasing onto the base branch'
        )

    async def test_onto_sibling_branch_conflict_returns_false_and_clean(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """Rebasing a feature that conflicts (same lines as base) returns False
        and leaves the worktree clean (no .git/rebase-merge directory).
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        # base edits shared.txt with one value
        await _make_member(
            git_ops, 'base-conf', 'main', 'shared.txt', 'version: alpha\n',
        )
        # feature also edits shared.txt with a different value → conflict
        feature_wt = await _make_member(
            git_ops, 'feature-conf', 'main', 'shared.txt', 'version: beta\n',
        )
        base_branch = f'{git_ops.config.branch_prefix}base-conf'

        result = await git_ops.rebase_onto_main(feature_wt, onto=base_branch)

        assert result is False
        # Worktree must be clean — rebase was aborted.
        # git status exits 0 even mid-rebase so we check the gitdir directly.
        await _assert_no_rebase_in_progress(feature_wt)


# ---------------------------------------------------------------------------
# step-3: stack_train_branches happy path (all members survive)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestStackTrainBranchesHappyPath:
    """stack_train_branches happy path: anchor + two non-conflicting members.

    Currently RED: TrainStackResult and stack_train_branches do not exist.
    """

    async def test_all_members_survive_stackable_edits(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """Three branches off main each editing a different file.

        Expected: TrainStackResult(survivors=['A','B','C'], ejected=[])
        and the tip worktree (C) contains fileA, fileB, and fileC.
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        main_ref = 'main'

        # Anchor: edits fileA
        await _make_member(git_ops, 'A', main_ref, 'fileA.txt', 'content A\n')
        # Member B: edits fileB (independent of A)
        await _make_member(git_ops, 'B', main_ref, 'fileB.txt', 'content B\n')
        # Member C: edits fileC (independent of A and B)
        await _make_member(git_ops, 'C', main_ref, 'fileC.txt', 'content C\n')

        result = await git_ops.stack_train_branches(['A', 'B', 'C'])

        assert isinstance(result, TrainStackResult)
        assert result.survivors == ['A', 'B', 'C']
        assert result.ejected == []

        # The tip worktree (C) must carry all three files.
        tip_wt = git_ops.worktree_base / 'C'
        assert (tip_wt / 'fileA.txt').exists(), 'tip must contain fileA (from anchor)'
        assert (tip_wt / 'fileB.txt').exists(), 'tip must contain fileB (from B)'
        assert (tip_wt / 'fileC.txt').exists(), 'tip must contain fileC (own commit)'


# ---------------------------------------------------------------------------
# step-5: conflict-eject + re-link + clean-abort
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestStackTrainBranchesConflictEject:
    """Conflict-eject: member with conflicting edits is ejected; branch left clean.

    Currently RED: step-4 always returns ejected=[] (no conflict detection).
    """

    async def test_tail_conflict_eject(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """TAIL conflict: C edits the same line as A → C ejected, A+B survive.

        Setup:
          - anchor A: writes foo.txt with "version: alpha\n"
          - member B: writes bar.txt (different file, clean)
          - member C: writes foo.txt with "version: gamma\n" (conflicts with A)

        Expected:
          - survivors == ['A', 'B']
          - ejected  == ['C']
          - task/C branch left clean (git status exits 0, no rebase in progress)
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        main_ref = 'main'

        await _make_member(git_ops, 'ta', main_ref, 'foo.txt', 'version: alpha\n')
        await _make_member(git_ops, 'tb', main_ref, 'bar.txt', 'bar content\n')
        # C conflicts with A on foo.txt
        await _make_member(git_ops, 'tc', main_ref, 'foo.txt', 'version: gamma\n')

        result = await git_ops.stack_train_branches(['ta', 'tb', 'tc'])

        assert result.survivors == ['ta', 'tb'], f'got survivors={result.survivors}'
        assert result.ejected == ['tc'], f'got ejected={result.ejected}'

        # task/tc branch must be in a clean state (rebase properly aborted).
        # git status exits 0 even mid-rebase, so check the gitdir directly.
        tc_wt = git_ops.worktree_base / 'tc'
        await _assert_no_rebase_in_progress(tc_wt)

    async def test_middle_conflict_relink(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """MIDDLE conflict / re-link: B conflicts on A; C (clean) re-links onto A.

        Setup:
          - anchor A: writes foo.txt with "version: alpha\n"
          - member B: writes foo.txt with "version: beta\n" (conflicts with A)
          - member C: writes baz.txt (different file, clean)

        Expected:
          - survivors == ['A', 'C']   (C re-linked onto A, not the dropped B)
          - ejected  == ['B']
          - task/B branch left clean
          - tip worktree (C) contains foo.txt (from A) and baz.txt (own commit)
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        main_ref = 'main'

        await _make_member(git_ops, 'ma', main_ref, 'foo.txt', 'version: alpha\n')
        # B conflicts with A on foo.txt
        await _make_member(git_ops, 'mb', main_ref, 'foo.txt', 'version: beta\n')
        await _make_member(git_ops, 'mc', main_ref, 'baz.txt', 'baz content\n')

        result = await git_ops.stack_train_branches(['ma', 'mb', 'mc'])

        assert result.survivors == ['ma', 'mc'], f'got survivors={result.survivors}'
        assert result.ejected == ['mb'], f'got ejected={result.ejected}'

        # task/mb branch must be in a clean state (rebase properly aborted).
        # git status exits 0 even mid-rebase, so check the gitdir directly.
        mb_wt = git_ops.worktree_base / 'mb'
        await _assert_no_rebase_in_progress(mb_wt)

        # tip worktree (C) must have foo.txt (from A, since C re-linked onto A)
        # and its own baz.txt
        mc_wt = git_ops.worktree_base / 'mc'
        assert (mc_wt / 'foo.txt').exists(), 'tip C must contain foo.txt from anchor A'
        assert (mc_wt / 'baz.txt').exists(), 'tip C must contain its own baz.txt'

    async def test_missing_worktree_eject_and_relink(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """Missing worktree directory is treated as an eject; re-link invariant holds.

        Setup:
          - anchor A: worktree exists, edits fileA.txt
          - member MISSING: worktree directory never created
          - member C: worktree exists, edits fileC.txt (different file, clean)

        Expected:
          - 'missing' is ejected (wt_path.is_dir() → False)
          - last_good_id stays 'xa' (not advanced past the missing member)
          - 'xc' re-links onto 'xa' and survives (clean rebase)
          - survivors == ['xa', 'xc'], ejected == ['xmissing']
          - No exception is raised
        """
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        main_ref = 'main'

        await _make_member(git_ops, 'xa', main_ref, 'fileA.txt', 'content A\n')
        # xmissing: deliberately omit worktree creation
        await _make_member(git_ops, 'xc', main_ref, 'fileC.txt', 'content C\n')

        result = await git_ops.stack_train_branches(['xa', 'xmissing', 'xc'])

        assert result.survivors == ['xa', 'xc'], (
            f'xc should re-link onto xa after xmissing is ejected; '
            f'got survivors={result.survivors}'
        )
        assert result.ejected == ['xmissing'], (
            f'xmissing should be ejected; got ejected={result.ejected}'
        )
        # xc's tip must carry fileA (from xa, since it re-linked onto xa)
        xc_wt = git_ops.worktree_base / 'xc'
        assert (xc_wt / 'fileA.txt').exists(), (
            'xc must contain fileA from anchor xa after re-linking'
        )


# ---------------------------------------------------------------------------
# Task 1715 — TestRecoverRedMain
# Tests for GitOps.recover_red_main: enforce-safe CAS recovery ref-move.
# Mirrors the advance_main mark-ordering tests (task 1678) for the recovery
# path: main_gate_mark_command fires immediately before update-ref so that
# reify's reference-transaction hook records the move as SANCTIONED.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestRecoverRedMain:
    """Tests for GitOps.recover_red_main — enforce-safe CAS recovery ref-move."""

    async def _two_main_shas(self, repo: Path) -> tuple[str, str]:
        """Return (target_sha, expected_main).

        Makes one extra commit on main; the pre-commit HEAD is the 'good'
        target to restore to, the new HEAD simulates the 'bad merge' to undo.
        """
        _, old, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
        (repo / '_bad_merge.txt').write_text('simulated bad merge\n')
        await _run(['git', 'add', '_bad_merge.txt'], cwd=repo)
        await _run(['git', 'commit', '-m', 'Simulate bad merge on main'], cwd=repo)
        _, new, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
        return old.strip(), new.strip()

    async def test_recover_mark_before_update_ref(self, git_repo: Path):
        """main_gate_mark_command fires immediately before the CAS update-ref call."""
        mark_cmd = 'echo recover-mark-test'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'

        mark_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd == ['sh', '-c', mark_cmd]
        ]
        update_ref_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd[:2] == ['git', 'update-ref'] and 'refs/heads/main' in cmd
        ]
        assert len(mark_indices) >= 1, f'No mark call; commands: {[c for c, _ in recorded]}'
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'

        mark_idx = mark_indices[-1]
        update_ref_idx = update_ref_indices[-1]

        assert mark_idx == update_ref_idx - 1, (
            f'mark must be IMMEDIATELY before update-ref; '
            f'mark_idx={mark_idx}, update_ref_idx={update_ref_idx}, '
            f'intervening: {[c for c, _ in recorded[mark_idx + 1:update_ref_idx]]}'
        )
        assert recorded[mark_idx][1] == ops.project_root, (
            f'mark must run with cwd=project_root; got {recorded[mark_idx][1]}'
        )

        # CAS: update-ref must include expected_main as old-value
        update_ref_cmd = recorded[update_ref_idx][0]
        assert target_sha in update_ref_cmd, (
            f'target_sha not in update-ref args: {update_ref_cmd}'
        )
        assert expected_main in update_ref_cmd, (
            f'expected_main (CAS old-value) not in update-ref args: {update_ref_cmd}'
        )

    async def test_recover_no_mark_when_unset(self, git_repo: Path):
        """With default GitConfig (main_gate_mark_command=None), no sh -c call is recorded."""
        ops = GitOps(
            GitConfig(main_branch='main', branch_prefix='task/', push_after_advance=False),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'
        assert not any(c[:2] == ['sh', '-c'] for c in recorded), (
            f'Unexpected sh -c call with feature off; recorded: {recorded}'
        )

    async def test_recover_unmarks_on_cas_failure(self, git_repo: Path):
        """main_gate_unmark_command fires after a failed update-ref, clearing the sentinel.

        Setup: GitOps with both mark and unmark set; patch _run to fail on
        update-ref only; assert result=='cas_failed', mark before update-ref,
        unmark after update-ref.  Mirrors advance_main's unmark-on-CAS-failure
        test (TestWorkingTreeSync.test_advance_main_unmarks_on_cas_failure).
        """
        mark_cmd = 'echo recover-mark-unmark'
        unmark_cmd = 'echo recover-unmark-cleanup'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
                main_gate_unmark_command=unmark_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            if cmd[:2] == ['git', 'update-ref']:
                recorded.append((list(cmd), cwd))
                return (1, '', 'CAS mismatch: refs/heads/main has been updated')
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'cas_failed', f'Expected cas_failed, got {result!r}'

        commands = [cmd for cmd, _ in recorded]
        mark_indices = [i for i, c in enumerate(commands) if c == ['sh', '-c', mark_cmd]]
        unmark_indices = [i for i, c in enumerate(commands) if c == ['sh', '-c', unmark_cmd]]
        update_ref_indices = [
            i for i, c in enumerate(commands)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        ]

        assert len(mark_indices) >= 1, f'No mark call; commands: {commands}'
        assert len(unmark_indices) >= 1, f'No unmark call; commands: {commands}'
        assert len(update_ref_indices) >= 1, f'No update-ref call; commands: {commands}'

        mark_idx = mark_indices[-1]
        unmark_idx = unmark_indices[-1]
        update_ref_idx = update_ref_indices[-1]

        assert mark_idx < update_ref_idx, (
            f'mark (idx={mark_idx}) must precede failed update-ref (idx={update_ref_idx})'
        )
        assert unmark_idx > update_ref_idx, (
            f'unmark (idx={unmark_idx}) must come AFTER failed update-ref (idx={update_ref_idx}); '
            f'commands: {commands}'
        )

    async def test_recover_no_unmark_when_unmark_command_unset(self, git_repo: Path):
        """With main_gate_unmark_command=None, CAS failure returns 'cas_failed' without raising."""
        mark_cmd = 'echo recover-mark-only'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
                # main_gate_unmark_command intentionally unset
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            if cmd[:2] == ['git', 'update-ref']:
                recorded.append(list(cmd))
                return (1, '', 'CAS mismatch')
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'cas_failed', f'Expected cas_failed, got {result!r}'
        # No sh -c after the update-ref failure (no unmark command set)
        update_ref_idx = next(
            i for i, c in enumerate(recorded)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        )
        post_cmds = recorded[update_ref_idx + 1:]
        assert not any(c[:2] == ['sh', '-c'] for c in post_cmds), (
            f'Unexpected sh -c after failed update-ref with unmark unset; post: {post_cmds}'
        )

    # ── Break-glass bypass window (task 2877) ─────────────────────────────
    # A project with an always-on non-fast-forward main-gate guard (reify)
    # rejects recover_red_main's BACKWARD ref move even when sanctioned, so a
    # durable bypass must be engaged for exactly the CAS window and cleared on
    # every path.  These mirror the mark/unmark ordering tests above.

    async def test_recover_bypass_engaged_before_update_ref(self, git_repo: Path):
        """main_gate_bypass_command fires IMMEDIATELY before the CAS update-ref (no mark)."""
        bypass_cmd = 'echo recover-bypass-engage'
        # A clear command is required alongside the bypass (GitConfig rejects
        # bypass-without-clear); it runs AFTER the update-ref and does not
        # affect the engage-before-update-ref ordering asserted here.
        clear_cmd = 'echo recover-bypass-clear'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_bypass_command=bypass_cmd,
                main_gate_bypass_clear_command=clear_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[tuple[list[str], object]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append((list(cmd), cwd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'

        bypass_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd == ['sh', '-c', bypass_cmd]
        ]
        update_ref_indices = [
            i for i, (cmd, _) in enumerate(recorded)
            if cmd[:2] == ['git', 'update-ref'] and 'refs/heads/main' in cmd
        ]
        assert len(bypass_indices) >= 1, f'No bypass call; commands: {[c for c, _ in recorded]}'
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'

        bypass_idx = bypass_indices[-1]
        update_ref_idx = update_ref_indices[-1]

        assert bypass_idx == update_ref_idx - 1, (
            f'bypass must be IMMEDIATELY before update-ref; '
            f'bypass_idx={bypass_idx}, update_ref_idx={update_ref_idx}, '
            f'intervening: {[c for c, _ in recorded[bypass_idx + 1:update_ref_idx]]}'
        )
        assert recorded[bypass_idx][1] == ops.project_root, (
            f'bypass must run with cwd=project_root; got {recorded[bypass_idx][1]}'
        )

        # CAS: update-ref must include both target_sha (new) and expected_main (old)
        update_ref_cmd = recorded[update_ref_idx][0]
        assert target_sha in update_ref_cmd, (
            f'target_sha not in update-ref args: {update_ref_cmd}'
        )
        assert expected_main in update_ref_cmd, (
            f'expected_main (CAS old-value) not in update-ref args: {update_ref_cmd}'
        )

    async def test_recover_bypass_cleared_after_success(self, git_repo: Path):
        """main_gate_bypass_clear_command fires AFTER a successful update-ref."""
        bypass_cmd = 'echo recover-bypass-engage'
        clear_cmd = 'echo recover-bypass-clear'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_bypass_command=bypass_cmd,
                main_gate_bypass_clear_command=clear_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'

        clear_indices = [i for i, c in enumerate(recorded) if c == ['sh', '-c', clear_cmd]]
        update_ref_indices = [
            i for i, c in enumerate(recorded)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        ]
        assert len(clear_indices) >= 1, f'No clear call; commands: {recorded}'
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'

        clear_idx = clear_indices[-1]
        update_ref_idx = update_ref_indices[-1]
        assert clear_idx > update_ref_idx, (
            f'clear (idx={clear_idx}) must run AFTER the successful update-ref '
            f'(idx={update_ref_idx}); commands: {recorded}'
        )

    async def test_recover_bypass_clear_nonzero_rc_logs_warning(
        self, git_repo: Path, caplog,
    ):
        """A non-zero clear rc is surfaced as a WARNING and does NOT change the result.

        The durable-bypass clear is best-effort: if the clear command itself
        exits non-zero (leaving the bypass possibly still engaged) recover_red_main
        surfaces it LOUDLY via a WARNING but still returns the update-ref outcome
        ('rewound') — a failed clear must not mask an otherwise-successful recovery.
        """
        bypass_cmd = 'echo recover-bypass-engage'
        clear_cmd = 'exit 7'  # real non-zero rc via `sh -c 'exit 7'` (no _run patch)
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_bypass_command=bypass_cmd,
                main_gate_bypass_clear_command=clear_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
                patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        # A failed clear must NOT change the recovery outcome.
        assert result == 'rewound', (
            f'A non-zero clear rc must not change the result; got {result!r}'
        )
        # The clear command still ran (best-effort, in the finally) ...
        assert ['sh', '-c', clear_cmd] in recorded, (
            f'clear command must still run; commands: {recorded}'
        )
        # ... and its non-zero rc was surfaced LOUDLY, not swallowed.
        warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'main_gate_bypass_clear_command returned non-zero' in r.getMessage()
        ]
        assert warnings, (
            'Expected a WARNING for the non-zero clear rc; got: '
            f'{[r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]}'
        )

    async def test_recover_bypass_cleared_on_cas_failure(self, git_repo: Path):
        """bypass_clear STILL runs after a FAILED update-ref (both-paths clear via try/finally).

        This is the guarantee the mark's unmark does NOT provide: the durable
        bypass must be cleared on the CAS-failure path too, not only on success.
        """
        bypass_cmd = 'echo recover-bypass-engage'
        clear_cmd = 'echo recover-bypass-clear'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_bypass_command=bypass_cmd,
                main_gate_bypass_clear_command=clear_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            if cmd[:2] == ['git', 'update-ref']:
                recorded.append(list(cmd))
                return (1, '', 'CAS mismatch: refs/heads/main has been updated')
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'cas_failed', f'Expected cas_failed, got {result!r}'

        clear_indices = [i for i, c in enumerate(recorded) if c == ['sh', '-c', clear_cmd]]
        update_ref_indices = [
            i for i, c in enumerate(recorded)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        ]
        assert len(clear_indices) >= 1, (
            f'No clear call after CAS failure — durable bypass would leak; commands: {recorded}'
        )
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'

        clear_idx = clear_indices[-1]
        update_ref_idx = update_ref_indices[-1]
        assert clear_idx > update_ref_idx, (
            f'clear (idx={clear_idx}) must run AFTER the FAILED update-ref '
            f'(idx={update_ref_idx}); commands: {recorded}'
        )

    async def test_recover_bypass_supersedes_mark(self, git_repo: Path):
        """With BOTH mark AND bypass set (reify's real config), bypass supersedes mark.

        bypass runs; mark does NOT run (a written-but-unconsumed sentinel would
        linger — reify's hook `continue`s on the bypass before consuming the
        sentinel — and falsely sanction the NEXT ref move); unmark does NOT run
        on success; bypass_clear runs.
        """
        mark_cmd = 'echo recover-mark-SHOULD-NOT-RUN'
        unmark_cmd = 'echo recover-unmark-SHOULD-NOT-RUN'
        bypass_cmd = 'echo recover-bypass-engage'
        clear_cmd = 'echo recover-bypass-clear'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
                main_gate_unmark_command=unmark_cmd,
                main_gate_bypass_command=bypass_cmd,
                main_gate_bypass_clear_command=clear_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'

        assert ['sh', '-c', bypass_cmd] in recorded, f'bypass must run; commands: {recorded}'
        assert ['sh', '-c', clear_cmd] in recorded, f'bypass_clear must run; commands: {recorded}'
        assert ['sh', '-c', mark_cmd] not in recorded, (
            f'mark must NOT run when bypass supersedes it (unconsumed sentinel would '
            f'leak); commands: {recorded}'
        )
        assert ['sh', '-c', unmark_cmd] not in recorded, (
            f'unmark must NOT run on success (and mark was never written); '
            f'commands: {recorded}'
        )

    async def test_recover_mark_path_unchanged_when_bypass_unset(self, git_repo: Path):
        """With only mark set (bypass unset), the sanction-only mark path is unchanged.

        Backward-compat guard: mark still immediately precedes update-ref and no
        bypass/clear sh -c fires.  Projects with a sanction-only gate leave
        bypass unset and keep the existing behaviour.
        """
        mark_cmd = 'echo recover-mark-only-path'
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command=mark_cmd,
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'

        mark_indices = [i for i, c in enumerate(recorded) if c == ['sh', '-c', mark_cmd]]
        update_ref_indices = [
            i for i, c in enumerate(recorded)
            if c[:2] == ['git', 'update-ref'] and 'refs/heads/main' in c
        ]
        assert len(mark_indices) >= 1, f'No mark call; commands: {recorded}'
        assert len(update_ref_indices) >= 1, 'No update-ref call recorded'
        assert mark_indices[-1] == update_ref_indices[-1] - 1, (
            f'mark must remain IMMEDIATELY before update-ref; commands: {recorded}'
        )
        # Only the mark sh -c should fire — no bypass/clear commands
        sh_c_cmds = [c for c in recorded if c[:2] == ['sh', '-c']]
        assert sh_c_cmds == [['sh', '-c', mark_cmd]], (
            f'Only the mark sh -c should fire (no bypass/clear); got: {sh_c_cmds}'
        )

    async def test_recover_syncs_working_tree_when_on_main(self, git_repo: Path):
        """After a successful move, read-tree fires when project_root is on main.

        Mirrors advance_main's post-advance sync (TestWorkingTreeSync).
        """
        ops = GitOps(
            GitConfig(main_branch='main', branch_prefix='task/', push_after_advance=False),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)
        # git_repo starts on main (git init -b main in _git_fixtures.py::build_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'
        assert any(
            c[:3] == ['git', 'read-tree', '-u'] for c in recorded
        ), f'read-tree not called when on main; commands: {recorded}'

    async def test_recover_skips_read_tree_when_not_on_main(self, git_repo: Path):
        """read-tree is NOT called when project_root is not on main."""
        ops = GitOps(
            GitConfig(main_branch='main', branch_prefix='task/', push_after_advance=False),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        # Detach HEAD from main so symbolic-ref returns non-main
        await _run(['git', 'checkout', '--detach', expected_main], cwd=git_repo)
        # Now move main backward manually so the CAS can succeed
        # (recover_red_main's update-ref uses expected_main as old-value;
        # HEAD is detached so is_on_main will be False)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', f'Expected rewound, got {result!r}'
        assert not any(
            c[:3] == ['git', 'read-tree', '-u'] for c in recorded
        ), f'read-tree called when not on main; commands: {recorded}'

    async def test_recover_returns_error_for_invalid_sha(self, git_repo: Path):
        """recover_red_main returns 'error' (not 'cas_failed') when SHA pre-validation fails.

        A typo'd or non-existent target_sha must route the operator to 'fix the
        SHA', not into the 'retry' loop intended for genuine CAS races.
        No mark command should fire before we detect the bad input.
        """
        ops = GitOps(
            GitConfig(
                main_branch='main',
                branch_prefix='task/',
                push_after_advance=False,
                main_gate_mark_command='echo should-not-run',
            ),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)

        original_run = _run
        recorded: list[list[str]] = []

        async def recording_run(cmd, cwd=None):
            recorded.append(list(cmd))
            # Fail ALL rev-parse --verify calls (simulates invalid SHA)
            if cmd[:3] == ['git', 'rev-parse', '--verify']:
                return (128, '', f'fatal: Not a valid object name {cmd[-1]}')
            return await original_run(cmd, cwd=cwd)

        with patch('orchestrator.git_ops._run', side_effect=recording_run):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'error', f'Expected error for invalid SHA; got {result!r}'
        # Mark command must NOT have been issued (fail-fast before mark)
        assert not any(c[:2] == ['sh', '-c'] for c in recorded), (
            f'Unexpected sh -c (mark) fired before pre-validation completed; recorded: {recorded}'
        )

    async def test_recover_warns_on_dirty_tree_when_on_main(
        self, git_repo: Path, caplog,
    ):
        """recover_red_main emits a WARNING when the working tree is dirty and on main.

        A dirty tree would cause read-tree to silently discard uncommitted WIP;
        the warning gives operators a last-resort advisory even if they skipped
        the runbook's 'ensure clean tree' prerequisite.  The function still
        returns 'rewound' — the warning is advisory only.
        """
        ops = GitOps(
            GitConfig(main_branch='main', branch_prefix='task/', push_after_advance=False),
            git_repo,
        )
        target_sha, expected_main = await self._two_main_shas(git_repo)
        # git_repo is on main; dirty a tracked file (committed in _two_main_shas)
        (git_repo / '_bad_merge.txt').write_text('modified after commit — uncommitted WIP\n')

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await ops.recover_red_main(target_sha, expected_main)

        assert result == 'rewound', (
            f'Expected rewound even with dirty tree (warning is advisory only); got {result!r}'
        )
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'uncommitted' in r.getMessage() or 'WIP' in r.getMessage() or 'dirty' in r.getMessage()
            for r in warnings
        ), (
            f'No dirty-tree warning found in records; all warnings: '
            f'{[r.getMessage() for r in warnings]}'
        )


# ===========================================================================
# Step-13: RED — create_worktree routes through warm-lane pool (B8 + B10)
# ===========================================================================


async def _add_warm_lane_scripts(repo: Path, port: int = 39411) -> None:
    """Commit stub seed-warm-lane.sh + setup-worktree-debug-port.sh into repo."""
    # esc-3072-3: git discovery walks UP, so a *repo* that is not itself a
    # repository root sends the `git add -A` + `git commit` below into whatever
    # repo encloses it — a real COMMIT into a live task worktree, sweeping up
    # whatever uncommitted work it was holding. FIRST statement deliberately:
    # ahead of the mkdir and write_text calls too, so a rejected call leaves no
    # stub-script litter in the wrong directory either.
    assert_isolated_git_repo(repo)
    scripts_dir = repo / 'scripts'
    scripts_dir.mkdir(parents=True, exist_ok=True)
    seed_script = scripts_dir / 'seed-warm-lane.sh'
    seed_script.write_text(
        '#!/usr/bin/env bash\nmkdir -p "$2/target"\necho "seeded" > "$2/target/seeded.bin"\n'
    )
    seed_script.chmod(0o755)
    debug_script = scripts_dir / 'setup-worktree-debug-port.sh'
    debug_script.write_text(f'#!/usr/bin/env bash\necho {port}\n')
    debug_script.chmod(0o755)
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'add warm-lane scripts'], cwd=repo)


@pytest.mark.asyncio
class TestWarmLaneScriptsHelperIsolation:
    """_add_warm_lane_scripts cannot commit into a repo it was not handed.

    Same defect class as esc-3072-3 and the more dangerous shape of the two:
    ``_inject_uu_state`` leaked index entries, whereas this helper runs
    ``git add -A`` + ``git commit``, so an escaping call would write a real
    COMMIT into a live task worktree — sweeping up whatever uncommitted work
    that worktree happened to be holding.  Before this guard it was safe only
    by call-site discipline across ~33 callers.
    """

    async def test_cannot_commit_into_an_enclosing_repo(self, tmp_path: Path):
        sentinel = tmp_path / 'live-worktree'
        sentinel.mkdir()
        seed_repo(sentinel)

        # Stand-in for a pytest basetemp nested inside that live worktree.
        nested = sentinel / '.pytest-tmp' / 'test_x0'
        nested.mkdir(parents=True)

        rc, head_before, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=sentinel)
        assert rc == 0, err
        rc, status_before, err = await _run(
            ['git', 'status', '--porcelain'], cwd=sentinel,
        )
        assert rc == 0, err

        with pytest.raises(NonIsolatedGitRepoError):
            await _add_warm_lane_scripts(nested)

        rc, head_after, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=sentinel)
        assert rc == 0, err
        assert head_after == head_before, (
            f'a commit landed in the enclosing repo: {head_before.strip()} -> '
            f'{head_after.strip()}'
        )

        rc, status_after, err = await _run(
            ['git', 'status', '--porcelain'], cwd=sentinel,
        )
        assert rc == 0, err
        assert status_after == status_before, (
            f'enclosing repo state changed: {status_before!r} -> {status_after!r}'
        )

        # No filesystem litter either: the guard must run BEFORE the mkdir and
        # the two write_text calls, not merely before the git commands.
        assert not (nested / 'scripts').exists(), (
            'stub scripts were written into the rejected directory; the guard '
            'must be the first statement in the helper'
        )


@pytest.mark.asyncio
class TestCreateWorktreeWarmLaneRouting:
    """create_worktree uses the pool when enabled; raises on exhaustion (no cold fallback)."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    async def test_warm_path_returns_lane_not_branch_named_dir(
        self, git_repo: Path,
    ):
        """With pool enabled, create_worktree returns _lane-0 not <worktree_base>/A."""
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)

        info = await git_ops.create_worktree('A')

        expected_lane = git_ops.worktree_base / '_lane-0'
        assert info.path == expected_lane, (
            f'Expected _lane-0 ({expected_lane}), got {info.path}'
        )

    async def test_warm_path_lane_registered_on_task_branch(
        self, git_repo: Path,
    ):
        """The returned lane is a registered worktree on branch task/A."""
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')

        assert await git_ops._is_registered_worktree(info.path)
        _, branch, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=info.path,
        )
        assert branch.strip() == 'task/A'

    async def test_warm_path_landlock_confined_to_lane(
        self, git_repo: Path,
    ):
        """build_landlock_command with lane path produces --writable paths within the lane."""
        from orchestrator.agents.landlock import build_landlock_command

        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')

        # Simulate landlock wrapping with the returned path
        cmd = build_landlock_command(['cargo', 'test'], info.path, ['src'])

        # All --writable paths must be under the lane, not some other dir
        writable_paths = [
            cmd[i + 1] for i, arg in enumerate(cmd) if arg == '--writable'
        ]
        lane_resolved = str(info.path.resolve())
        for wp in writable_paths:
            assert wp.startswith(lane_resolved), (
                f'--writable {wp!r} is not under lane {lane_resolved!r}'
            )

    async def test_exhaustion_raises_no_cold_fallback(
        self, git_repo: Path,
    ):
        """Pool exhausted: create_worktree raises WarmLanePoolExhausted (no cold fallback).

        Design decision (task 1859 step-8): pool exhaustion is backpressure — the
        caller must requeue.  No cold worktree is created; the cold dir must not
        exist after the failed call.
        """
        from orchestrator.git_ops import WarmLanePoolExhausted
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)

        # Exhaust the pool
        info_A = await git_ops.create_worktree('A')
        assert info_A.path == git_ops.worktree_base / '_lane-0'

        # Pool exhausted — must raise, NOT fall back to a cold worktree dir
        cold_path = git_ops.worktree_base / 'B'
        with pytest.raises(WarmLanePoolExhausted):
            await git_ops.create_worktree('B')
        assert not cold_path.exists(), (
            f'Cold dir {cold_path} must NOT be created on pool exhaustion'
        )

    async def test_reseed_contaminated_raises_no_cold_fallback(
        self, git_repo: Path,
    ):
        """A RESEED_CONTAMINATED acquire (task 2854) maps to
        WarmLaneReseedContaminated (a WarmLaneRequeue) so the task requeues to
        re-acquire a DIFFERENT lane — NOT a generic RuntimeError, and NOT a
        cold-path fall-through onto the contaminated content."""
        from unittest.mock import AsyncMock

        from orchestrator.git_ops import (
            WarmLaneReseedContaminated,
            WarmLaneUnavailable,
        )
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)

        cold_path = git_ops.worktree_base / 'B'
        with patch.object(
            git_ops, 'acquire_warm_lane',
            AsyncMock(return_value=WarmLaneUnavailable.RESEED_CONTAMINATED),
        ), pytest.raises(WarmLaneReseedContaminated):
            await git_ops.create_worktree('B')
        assert not cold_path.exists(), (
            f'Cold dir {cold_path} must NOT be created on reseed contamination'
        )

    async def test_knob_off_cold_path_unchanged(
        self, git_ops: GitOps,
    ):
        """With warm_lane_pool=False (default fixture), create_worktree is byte-identical to today."""
        # Default git_ops fixture has warm_lane_pool=False, no warm_lane_pool_size
        assert git_ops.warm_lane_pool is None
        info = await git_ops.create_worktree('C')
        expected = git_ops.worktree_base / 'C'
        assert info.path == expected
        assert info.path.exists()


# ===========================================================================
# Step-15: RED — cleanup_worktree is pool-aware (releases lane, not removes)
# ===========================================================================


@pytest.mark.asyncio
class TestCleanupWorktreePoolAware:
    """cleanup_worktree routes to release_warm_lane for lanes; cold path unchanged."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    async def test_cleanup_lane_not_removed(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a lane retains the registered worktree (not removed)."""
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')

        # Cleanup the lane
        await git_ops.cleanup_worktree(info.path, 'A')

        # The lane dir must still exist as a registered worktree
        assert await git_ops._is_registered_worktree(info.path), (
            '_lane-0 must remain registered after cleanup (pool-aware)'
        )

    async def test_cleanup_lane_target_retained(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a lane retains target/ warmth."""
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')

        assert (info.path / 'target' / 'seeded.bin').exists(), 'prereq: seed ran'
        await git_ops.cleanup_worktree(info.path, 'A')

        assert (info.path / 'target').exists(), 'target/ must be retained after cleanup'

    async def test_cleanup_lane_pool_freed(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a lane flips the pool state back to FREE."""
        from orchestrator.warm_lane_pool import LaneState
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.ASSIGNED

        await git_ops.cleanup_worktree(info.path, 'A')

        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE

    async def test_cleanup_lane_branch_deleted(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a lane deletes branch task/A."""
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)
        info = await git_ops.create_worktree('A')

        await git_ops.cleanup_worktree(info.path, 'A')

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc != 0, 'task/A branch must be deleted after cleanup'

    async def test_cleanup_cold_worktree_removed(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a cold (non-lane) path removes the worktree as before.

        Pool exhaustion now raises rather than falling back to cold, so we create
        the cold worktree directly via 'git worktree add' to set up the precondition.
        """
        await _add_warm_lane_scripts(git_repo)
        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False, warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, warm_lane_pool_size=1)

        # Create a cold (non-lane) worktree directly — pool exhaustion raises,
        # so we bypass create_worktree and add the worktree via git directly.
        cold_path = git_ops.worktree_base / 'Z'
        cold_path.parent.mkdir(parents=True, exist_ok=True)
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/Z', str(cold_path), 'HEAD'],
            cwd=git_repo,
        )
        assert cold_path.exists()
        assert await git_ops._is_registered_worktree(cold_path)

        # Cleanup the cold worktree — must be removed
        await git_ops.cleanup_worktree(cold_path, 'Z')
        assert not cold_path.exists(), 'Cold worktree must be removed by cleanup'

    async def test_cleanup_knob_off_cold_path(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """With pool disabled (default fixture), cleanup_worktree removes the worktree."""
        info = await git_ops.create_worktree('D')
        assert info.path.exists()

        await git_ops.cleanup_worktree(info.path, 'D')

        assert not info.path.exists(), 'Cold worktree must be removed when pool disabled'

    async def test_cleanup_routes_spec_lane_to_release(
        self, git_repo: Path,
    ):
        """cleanup_worktree on a '_spec-' lane releases it back to the spec pool.

        Symmetric with the warm_lane_pool routing: a merge-speculation lane
        must be RELEASED (retain worktree + target/, flip FREE) rather than
        git-worktree-removed.  The crash-recovery sweep routes no-plan spec
        lanes through cleanup_worktree, so this routing is what prevents a
        spec lane from being destroyed (and its pool slot stranded) at
        recovery time.
        """
        from unittest.mock import AsyncMock, MagicMock

        config = GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees', push_after_advance=False,
            merge_spec_warm_lane_pool=True,
        )
        git_ops = GitOps(config, git_repo, merge_spec_warm_lane_pool_size=2)
        assert git_ops.spec_warm_lane_pool is not None
        assert git_ops.warm_lane_pool is None  # only the spec pool is active

        spec_lane = git_ops.worktree_base / '_spec-0'
        git_ops.spec_warm_lane_pool.is_lane = MagicMock(return_value=True)
        git_ops.release_spec_lane = AsyncMock()

        await git_ops.cleanup_worktree(spec_lane, '_spec-0')

        git_ops.release_spec_lane.assert_awaited_once_with(spec_lane, warm=True)


# ===========================================================================
# Step-25: RED — create_worktree requeue-of-a-warm-task end-to-end
#   + recycled-id identity guard
#
# Part (a): Requeue regression guard — same process requeue of a warm task
#   should reuse _lane-0, preserve .task/plan.json, commit WIP, retain target/.
#   This works today (steps 22-24 implemented live-requeue).
#
# Part (b): Recycled-id guard — after cleanup + re-dispatch with a DIFFERENT
#   expected_title, the disk backstop should NOT inherit the stale plan.json.
#   Today (step-24, no step-26): disk backstop detects task_id match → REUSE
#   → stale plan.json IS inherited → test FAILS → RED.
# ===========================================================================


@pytest.mark.asyncio
class TestCreateWorktreeRequeueAndRecycledId:
    """create_worktree requeue regression guard + recycled-id identity guard."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_requeue_same_lane_plan_preserved(self, git_repo: Path):
        """(a) Requeue: same task returns _lane-0 with .task/plan.json preserved."""
        import json as _json
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.create_worktree('A')
        lane = info1.path

        # Simulate agent work
        (lane / '.task').mkdir(exist_ok=True)
        plan_file = lane / '.task' / 'plan.json'
        plan_file.write_text('{"task_id": "A", "title": "Task A"}')
        (lane / 'README.md').write_text('WIP changes\n')

        # Requeue (no cleanup)
        info2 = await git_ops.create_worktree('A')

        assert info2.path == lane, f'Expected same _lane-0 ({lane}), got {info2.path}'
        assert plan_file.exists(), '.task/plan.json must be preserved on requeue'
        data = _json.loads(plan_file.read_text())
        assert data['task_id'] == 'A', f'plan.json was overwritten: {data}'

    async def test_requeue_wip_committed(self, git_repo: Path):
        """(a) Requeue: a WIP-save commit is created for uncommitted tracked changes."""
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.create_worktree('A')
        lane = info1.path
        (lane / '.task').mkdir(exist_ok=True)
        (lane / '.task' / 'plan.json').write_text('{"task_id": "A"}')
        (lane / 'README.md').write_text('WIP changes\n')

        info2 = await git_ops.create_worktree('A')
        assert info2.path == lane

        _, log_out, _ = await _run(['git', 'log', '--oneline'], cwd=lane)
        wip_commits = [
            line for line in log_out.splitlines()
            if 'save wip' in line.lower() or 'save WIP' in line
        ]
        assert wip_commits, f'No WIP-save commit found in log:\n{log_out}'

    async def test_requeue_target_retained(self, git_repo: Path):
        """(a) Requeue: target/cache.bin is retained (warmth preserved)."""
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info1 = await git_ops.create_worktree('A')
        lane = info1.path
        (lane / '.task').mkdir(exist_ok=True)
        (lane / '.task' / 'plan.json').write_text('{"task_id": "A"}')
        (lane / 'README.md').write_text('WIP\n')
        cache_file = lane / 'target' / 'cache.bin'
        cache_file.write_bytes(b'\xca\xfe' * 32)

        info2 = await git_ops.create_worktree('A')
        assert info2.path == lane

        assert cache_file.exists(), 'target/cache.bin must be retained on requeue'

    async def test_recycled_id_stale_plan_not_inherited(self, git_repo: Path):
        """(b) Recycled-id guard: new task with different expected_title should NOT
        inherit the stale .task/plan.json from the prior deleted task.

        Today (step-24, no step-26): disk backstop sees task_id 'A' == 'A'
        → REUSE → plan.json IS inherited → this assertion FAILS → RED.
        After step-26: identity guard checks read_worktree_title vs
        expected_title → 'Old Task' != 'New Task' → MISMATCH → FRESH reset
        → plan.json cleared → this assertion PASSES.
        """
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # First task 'A' runs on _lane-0 and writes plan.json with 'Old Task'
        info1 = await git_ops.create_worktree('A')
        lane = info1.path
        (lane / '.task').mkdir(exist_ok=True)
        plan_file = lane / '.task' / 'plan.json'
        plan_file.write_text('{"task_id": "A", "title": "Old Task"}')

        # Cleanup: lane returns to FREE; plan.json stays on disk
        await git_ops.cleanup_worktree(lane, 'A')
        assert plan_file.exists(), 'prereq: plan.json must still exist after cleanup'

        # Seed the lane→task routing key so the disk backstop MATCHES and the
        # identity guard this test exists to prove is genuinely reached.
        meta_root = TaskArtifacts.meta_root_for(lane.parent, lane.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text(
            '{"task_id": "A", "title": "Old Task"}'
        )

        # NEW task with recycled id 'A' but DIFFERENT title — should NOT inherit plan
        info2 = await git_ops.create_worktree('A', expected_title='New Task')
        assert info2.path == lane  # same pool lane

        # Without the guard: disk backstop reuses (task_id 'A' == 'A') → plan inherited
        # With it: identity mismatch ('Old Task' != 'New Task') → fresh reset → plan gone
        assert not plan_file.exists(), (
            'Recycled-id task MUST NOT inherit the prior task\'s plan.json '
            '(identity guard should route to fresh reset)'
        )


# ---------------------------------------------------------------------------
# Task 1809 step-13: get_merge_diff_files emits WARNING on rc!=0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestGetMergeDiffFilesWarning:
    """Task 1826: get_merge_diff_files returns (files, error) tuple contract.

    Error path: rc!=0 (non-existent SHA) → ([], Exception), WARNING emitted.
    Success path: valid base..head → (changed_files, None).
    """

    async def test_nonexistent_sha_returns_empty_tuple_and_warns(
        self, git_repo: Path, git_config: GitConfig, caplog,
    ) -> None:
        import logging

        ops = GitOps(git_config, git_repo)
        non_existent = 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef'

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            files, err = await ops.get_merge_diff_files(non_existent, 'HEAD')

        assert files == [], (
            f'Expected [] on git error; got {files!r}'
        )
        assert err is not None, (
            'Expected a non-None error on git diff rc!=0'
        )
        assert isinstance(err, Exception), (
            f'Expected err to be an Exception; got {type(err)!r}'
        )

        warning_texts = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning_texts, (
            'Expected a WARNING at orchestrator.git_ops when git diff fails; '
            'got no warnings'
        )
        assert any(
            'get_merge_diff_files' in t.lower() or 'diff' in t.lower()
            for t in warning_texts
        ), f'Expected WARNING to mention diff failure; got: {warning_texts}'

    async def test_success_returns_changed_files_and_no_error(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        """Success path: two files committed → (paths, None)."""
        # Capture the base SHA (initial commit)
        rc, base_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0
        base_sha = base_sha.strip()

        # Add two files and commit
        (git_repo / 'alpha.py').write_text('# alpha\n')
        (git_repo / 'beta.py').write_text('# beta\n')
        await _run(['git', 'add', 'alpha.py', 'beta.py'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'add alpha and beta'], cwd=git_repo)

        rc2, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc2 == 0
        head_sha = head_sha.strip()

        files, err = await git_ops.get_merge_diff_files(base_sha, head_sha)

        assert err is None, (
            f'Expected no error on successful diff; got {err!r}'
        )
        assert sorted(files) == ['alpha.py', 'beta.py'], (
            f'Expected [alpha.py, beta.py]; got {files!r}'
        )


# ---------------------------------------------------------------------------
# Task 1965: get_merge_commit_diff_files — first-parent diff excludes siblings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestGetMergeCommitDiffFiles:
    """Task 1965: done-time metadata.files must anchor to the merge commit's
    OWN first parent, not a task's stale ``_base_commit``.

    Reproduces the cross-task contamination scenario: two sibling tasks
    (A, B) both branch from the same ``main`` tip (C0) and merge in
    sequence — A's merge lands first (M_A), B's merge lands second (M_B).
    A done-reconcile for task B that (incorrectly) diffs its own stale
    base commit (C0) against the final merge SHA (M_B) unions in A's file
    too — this is the reported contamination.  The new first-parent diff
    (``M_B^1..M_B`` == ``M_A..M_B``) must include ONLY B's own file.
    """

    async def test_first_parent_diff_excludes_sibling_task_file(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        rc, c0, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0
        c0 = c0.strip()

        # Branch task/A from C0 and add a.py.
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/A'], cwd=git_repo)
        assert rc == 0, f'checkout task/A failed: {err}'
        (git_repo / 'a.py').write_text('a = 1\n')
        await _run(['git', 'add', 'a.py'], cwd=git_repo)
        rc, _, err = await _run(['git', 'commit', '-m', 'Add a.py'], cwd=git_repo)
        assert rc == 0, f'commit a.py failed: {err}'

        # Branch task/B from the SAME C0 (main hasn't moved yet) and add
        # b.py plus a directly-committed .task/ file (bypassing GitOps.commit's
        # :!.task staging exclusion) so the diff-time pathspec exclusion is
        # what's under test, not the staging-time exclusion.
        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/B'], cwd=git_repo)
        assert rc == 0, f'checkout task/B failed: {err}'
        (git_repo / 'b.py').write_text('b = 1\n')
        task_dir = git_repo / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'plan.json').write_text('{}')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add b.py and .task/plan.json'], cwd=git_repo,
        )
        assert rc == 0, f'commit b.py failed: {err}'

        # Merge task/A into main first — advances main to M_A.
        rc, _, err = await _run(['git', 'checkout', 'main'], cwd=git_repo)
        assert rc == 0, f'checkout main failed: {err}'
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/A', '-m', 'Merge task/A into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge task/A failed: {err}'
        rc, m_a, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0
        m_a = m_a.strip()

        # Merge task/B into main (now at M_A) second — advances main to M_B.
        rc, _, err = await _run(
            ['git', 'merge', '--no-ff', 'task/B', '-m', 'Merge task/B into main'],
            cwd=git_repo,
        )
        assert rc == 0, f'merge task/B failed: {err}'
        rc, m_b, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        assert rc == 0
        m_b = m_b.strip()
        assert m_a != m_b

        # (a) New first-parent diff: only B's own file; sibling A excluded.
        files, err_obj = await git_ops.get_merge_commit_diff_files(m_b)
        assert err_obj is None, f'expected no error; got {err_obj!r}'
        assert 'b.py' in files, f'expected b.py in {files!r}'
        assert 'a.py' not in files, (
            f"sibling task A's file must be excluded from B's own diff; got {files!r}"
        )

        # (c) .task/ exclusion is inherited from get_merge_diff_files.
        assert not any(f.startswith('.task/') for f in files), (
            f'.task/ files must be excluded; got {files!r}'
        )

        # (b) Contamination baseline: the OLD two-dot diff (stale base C0)
        # DOES include sibling A's file — documents the bug this fix removes.
        old_files, old_err = await git_ops.get_merge_diff_files(c0, m_b)
        assert old_err is None
        assert 'a.py' in old_files, (
            'contamination baseline: expected the stale two-dot diff to '
            f"include sibling A's file; got {old_files!r}"
        )
        assert 'b.py' in old_files


# ---------------------------------------------------------------------------
# Task 1825 step-1: get_files_touched_in_branch emits WARNING on rc!=0
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestGetFilesTouchedInBranchWarning:
    """get_files_touched_in_branch must emit a WARNING when git log exits
    non-zero (e.g. non-existent base SHA), and return the error with its
    empty file list rather than an empty list alone (task 3918).
    """

    async def test_nonexistent_sha_returns_empty_and_warns(
        self, git_repo: Path, git_config: GitConfig, caplog,
    ) -> None:
        import logging

        ops = GitOps(git_config, git_repo)
        non_existent = 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef'

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            files, err = await ops.get_files_touched_in_branch(non_existent, 'HEAD')

        assert files == [], f'Expected [] on git error; got {files!r}'
        assert isinstance(err, Exception), (
            f'Expected the git error to be returned; got {err!r}'
        )

        warning_texts = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning_texts, (
            'Expected a WARNING at orchestrator.git_ops when git log fails; '
            'got no warnings'
        )
        assert any(
            'get_files_touched_in_branch' in t.lower()
            for t in warning_texts
        ), f'Expected WARNING to mention get_files_touched_in_branch; got: {warning_texts}'


@pytest.mark.asyncio
class TestGetChangedFilesWarning:
    """Task 3493: get_changed_files keeps its fail-open ``[]`` on a git diff
    error but no longer swallows the failure silently: it WARNs.
    """

    async def test_nonexistent_sha_returns_empty_and_warns(
        self, git_ops: GitOps, caplog: pytest.LogCaptureFixture,
    ) -> None:
        unresolvable = 'deadbeef' * 5

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.get_changed_files(unresolvable, 'HEAD')

        assert result == [], f'Expected [] on git error; got {result!r}'
        warning_texts = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any('get_changed_files' in t for t in warning_texts), (
            f'Expected a WARNING naming get_changed_files; got: {warning_texts}'
        )

    async def test_success_lists_changed_files_without_warning(
        self, git_ops: GitOps, git_repo: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        (git_repo / 'base.py').write_text('# base\n')
        base_sha = await _commit_all(git_repo, 'base')
        (git_repo / 'alpha.py').write_text('# alpha\n')
        (git_repo / 'beta.py').write_text('# beta\n')
        head_sha = await _commit_all(git_repo, 'add alpha and beta')

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            files = await git_ops.get_changed_files(base_sha, head_sha)

        assert sorted(files) == ['alpha.py', 'beta.py']
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------------------
# TestMergeTreeConflicts — tests for merge_tree_conflicts() (PRD §5.2, task β)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestMergeTreeConflicts:
    """Unit tests for GitOps.merge_tree_conflicts(base_tip, branch_head).

    The primitive answers "would branch_head merge cleanly onto base_tip?"
    using git merge-tree --write-tree, with ZERO worktree creation and
    no mutations to refs, index, or checkout.
    """

    async def test_clean_merge_returns_probe_with_no_conflicts(
        self, git_ops: GitOps,
    ) -> None:
        """CLEAN case: two branches touching DIFFERENT files merge cleanly.

        Checks ConflictProbe.clean, ConflictProbe.conflicted_paths,
        and that tuple-destructuring works (NamedTuple contract).
        """
        # Build branch mt-a (writes a.py) and mt-b (writes b.py) off the same main.
        wt_a = await git_ops.create_worktree('mt-a')
        (wt_a.path / 'a.py').write_text('a = 1\n')
        await git_ops.commit(wt_a.path, 'Add a.py on mt-a')

        wt_b = await git_ops.create_worktree('mt-b')
        (wt_b.path / 'b.py').write_text('b = 1\n')
        await git_ops.commit(wt_b.path, 'Add b.py on mt-b')

        probe = await git_ops.merge_tree_conflicts('task/mt-a', 'task/mt-b')

        # Named-field access
        assert probe.clean is True
        assert probe.conflicted_paths == []

        # Tuple-destructuring (NamedTuple contract — PRD's "(clean, conflicted_paths)")
        clean, paths = probe
        assert clean is True
        assert paths == []

    async def test_single_file_conflict(self, git_ops: GitOps) -> None:
        """CONFLICT case: both branches rewrite the same line of shared.py.

        Asserts probe.clean is False and probe.conflicted_paths == ['shared.py']
        (EXACT list — forces the parser to stop at the blank-line section
        boundary and exclude informational messages like "CONFLICT (content):…").
        """
        # shared.py must exist on main before branching (merge-tree needs a
        # common ancestor that already has the file).
        (git_ops.project_root / 'shared.py').write_text('value = 0\n')
        await _run(['git', 'add', 'shared.py'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'Add shared.py on main'], cwd=git_ops.project_root)

        # Branch mt-c: change shared.py to "A"
        wt_c = await git_ops.create_worktree('mt-c')
        (wt_c.path / 'shared.py').write_text('value = "A"\n')
        await git_ops.commit(wt_c.path, 'Branch mt-c: value = A')

        # Branch mt-d: change shared.py to "B" (conflicts with A)
        wt_d = await git_ops.create_worktree('mt-d')
        (wt_d.path / 'shared.py').write_text('value = "B"\n')
        await git_ops.commit(wt_d.path, 'Branch mt-d: value = B')

        probe = await git_ops.merge_tree_conflicts('task/mt-c', 'task/mt-d')

        assert probe.clean is False
        assert probe.conflicted_paths == ['shared.py'], (
            f'Expected [\"shared.py\"], got {probe.conflicted_paths!r}'
        )

    async def test_multiple_file_conflicts(self, git_ops: GitOps) -> None:
        """CONFLICT case: two files both conflict.

        Asserts probe.clean is False and the set of conflicted_paths matches
        exactly {f1.txt, f2.txt}, with NO informational text leaked in
        (no 'CONFLICT' or 'Auto-merging' substrings in any path).
        """
        # Seed both files on main
        for fname, content in [('f1.txt', 'line1\n'), ('f2.txt', 'line2\n')]:
            (git_ops.project_root / fname).write_text(content)
        await _run(['git', 'add', 'f1.txt', 'f2.txt'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'Add f1.txt and f2.txt on main'], cwd=git_ops.project_root)

        # Branch mt-e: change both files to "X"
        wt_e = await git_ops.create_worktree('mt-e')
        (wt_e.path / 'f1.txt').write_text('X\n')
        (wt_e.path / 'f2.txt').write_text('X\n')
        await git_ops.commit(wt_e.path, 'Branch mt-e: both X')

        # Branch mt-f: change both files to "Y" (conflicts with X on both)
        wt_f = await git_ops.create_worktree('mt-f')
        (wt_f.path / 'f1.txt').write_text('Y\n')
        (wt_f.path / 'f2.txt').write_text('Y\n')
        await git_ops.commit(wt_f.path, 'Branch mt-f: both Y')

        probe = await git_ops.merge_tree_conflicts('task/mt-e', 'task/mt-f')

        assert probe.clean is False
        assert set(probe.conflicted_paths) == {'f1.txt', 'f2.txt'}, (
            f'Expected {{f1.txt, f2.txt}}, got {probe.conflicted_paths!r}'
        )
        # No informational text should leak into the paths list
        assert all(
            'CONFLICT' not in p and 'Auto-merging' not in p
            for p in probe.conflicted_paths
        ), f'Informational text leaked into conflicted_paths: {probe.conflicted_paths!r}'

    async def test_zero_worktree_creation_and_side_effect_free(
        self, git_ops: GitOps,
    ) -> None:
        """Headline: merge_tree_conflicts MUST NOT create worktrees or mutate refs.

        Sets up a conflicting pair, captures before-state (worktree count,
        worktree_base children, and SHAs of base_tip/branch_head/HEAD),
        calls merge_tree_conflicts TWICE, then asserts:

        1. Both calls return equal ConflictProbe results (deterministic/idempotent).
        2. git worktree list count is UNCHANGED.
        3. No _merge-* or any new child directory appeared under worktree_base.
        4. base_tip, branch_head, and HEAD SHAs are all unchanged (side-effect-free).
        """
        # Seed shared.py on main so there is a common ancestor
        (git_ops.project_root / 'shared.py').write_text('base = 0\n')
        await _run(['git', 'add', 'shared.py'], cwd=git_ops.project_root)
        await _run(['git', 'commit', '-m', 'Seed shared.py for side-effect test'], cwd=git_ops.project_root)

        # Build a conflicting pair
        wt_p = await git_ops.create_worktree('mt-p')
        (wt_p.path / 'shared.py').write_text('base = "P"\n')
        await git_ops.commit(wt_p.path, 'Branch mt-p: base = P')

        wt_q = await git_ops.create_worktree('mt-q')
        (wt_q.path / 'shared.py').write_text('base = "Q"\n')
        await git_ops.commit(wt_q.path, 'Branch mt-q: base = Q')

        # --- Capture before-state ---
        # 1) Count entries in git worktree list
        _, wt_list_before, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_ops.project_root,
        )
        wt_count_before = wt_list_before.count('\nworktree ')

        # 2) Children under worktree_base (may not exist yet)
        def _children(base: 'Path') -> 'set[str]':
            if not base.exists():
                return set()
            return {p.name for p in base.iterdir()}

        children_before = _children(git_ops.worktree_base)

        # 3) Resolve SHAs of the two refs and HEAD
        _, sha_p_before, _ = await _run(
            ['git', 'rev-parse', 'task/mt-p'], cwd=git_ops.project_root,
        )
        _, sha_q_before, _ = await _run(
            ['git', 'rev-parse', 'task/mt-q'], cwd=git_ops.project_root,
        )
        _, head_before, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=git_ops.project_root,
        )
        sha_p_before = sha_p_before.strip()
        sha_q_before = sha_q_before.strip()
        head_before = head_before.strip()

        # --- Call merge_tree_conflicts TWICE ---
        probe1 = await git_ops.merge_tree_conflicts('task/mt-p', 'task/mt-q')
        probe2 = await git_ops.merge_tree_conflicts('task/mt-p', 'task/mt-q')

        # --- Assert post-call state ---
        # 1) Idempotent: both calls return identical results
        assert probe1 == probe2, (
            f'merge_tree_conflicts is not idempotent: first={probe1!r}, second={probe2!r}'
        )
        assert probe1.clean is False  # they conflict

        # 2) worktree list count unchanged
        _, wt_list_after, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=git_ops.project_root,
        )
        wt_count_after = wt_list_after.count('\nworktree ')
        assert wt_count_after == wt_count_before, (
            f'git worktree list grew from {wt_count_before} to {wt_count_after} entries'
        )

        # 3) No _merge-* or new child under worktree_base
        children_after = _children(git_ops.worktree_base)
        new_children = children_after - children_before
        merge_children = {c for c in new_children if '_merge' in c}
        assert not merge_children, (
            f'_merge-* child(ren) appeared under worktree_base: {merge_children!r}'
        )
        assert not new_children, (
            f'New child dir(s) appeared under worktree_base: {new_children!r}'
        )

        # 4) Refs and HEAD unchanged
        _, sha_p_after, _ = await _run(
            ['git', 'rev-parse', 'task/mt-p'], cwd=git_ops.project_root,
        )
        _, sha_q_after, _ = await _run(
            ['git', 'rev-parse', 'task/mt-q'], cwd=git_ops.project_root,
        )
        _, head_after, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=git_ops.project_root,
        )
        assert sha_p_after.strip() == sha_p_before, 'task/mt-p ref was mutated'
        assert sha_q_after.strip() == sha_q_before, 'task/mt-q ref was mutated'
        assert head_after.strip() == head_before, 'HEAD was mutated'

    async def test_bad_revision_raises_runtime_error(
        self, git_ops: GitOps,
    ) -> None:
        """ERROR case: git merge-tree exits with an error rc for an unknown revision.

        merge_tree_conflicts must raise (not return a misleading ConflictProbe)
        when git exits with a non-{0,1} rc OR with rc==1 and empty stdout
        (git reports "not something we can merge" on stderr only).  A bad SHA
        is a caller bug; silently returning clean=True would admit a broken
        branch into verify, and returning clean=False would falsely bounce a
        mergeable branch.

        The error message must identify the offending rc (to distinguish the
        error path from the conflict path) and include the bogus ref (so the
        caller can pinpoint the bad input in logs).
        """
        bogus = 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeef'

        with pytest.raises(RuntimeError) as exc_info:
            await git_ops.merge_tree_conflicts('main', bogus)

        err_text = str(exc_info.value)
        # Must mention the rc — distinguishes the error branch from the
        # rc==1/non-empty-stdout genuine-conflict branch.
        assert 'rc=' in err_text, f'Expected rc= in error message; got: {err_text!r}'
        # Must include the offending ref — makes the caller bug locatable in logs.
        assert bogus in err_text, (
            f'Expected bogus ref {bogus!r} in error message; got: {err_text!r}'
        )


# ===========================================================================
# Task-1912 step-1: RED — release_warm_lane branch-retention guard
# ===========================================================================


@pytest.mark.asyncio
class TestReleaseWarmLaneBranchRetention:
    """release_warm_lane retains task/<id> when it carries commits beyond main;
    deletes it (on-main only) when the branch is at the main tip."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_retains_branch_when_unmerged(self, git_repo: Path):
        """release_warm_lane RETAINS task/A when the branch has commits beyond main.

        RED today: the unguarded `git branch -D task/A` destroys the branch
        before the pool.release(); this assertion will flip to PASS after
        step-2 introduces the _branch_has_commits_beyond_main guard.
        """
        from orchestrator.warm_lane_pool import LaneState

        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info = await git_ops.create_worktree('A')

        # Commit one file on the lane so task/A has 1 committed commit beyond main.
        (info.path / 'wip.txt').write_text('work in progress\n')
        await _run(['git', 'add', '-A'], cwd=info.path)
        await _run(['git', 'commit', '-m', 'wip'], cwd=info.path)

        await git_ops.release_warm_lane(info.path, 'A')

        # Branch must be RETAINED — it carries committed commits beyond main.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc == 0, (
            'task/A must be RETAINED after release_warm_lane when it carries '
            'commits beyond main'
        )

        # Cache lifecycle is independent — lane must be FREE regardless.
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE, (
            'lane must be FREE after release even when branch is retained'
        )

    async def test_deletes_branch_when_merged(self, git_repo: Path):
        """release_warm_lane DELETES task/A when the branch is at the main tip
        (0 commits beyond main — i.e. a fresh lane that was never used).

        This assertion passes today and is the regression guard that prevents
        an always-retain implementation from leaking branch refs forever.
        It also confirms the fresh-lane base == main tip premise.
        """
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Fresh lane: task/A == main tip, 0 commits beyond main.
        info = await git_ops.create_worktree('A')

        await git_ops.release_warm_lane(info.path, 'A')

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc != 0, (
            'task/A must be DELETED after release_warm_lane when it is at '
            'the main tip (0 commits beyond main)'
        )

    async def test_retains_branch_on_rev_list_failure(self, git_repo: Path):
        """release_warm_lane RETAINS task/A when the rev-list probe fails.

        Validates the fail-safe: when _branch_has_commits_beyond_main returns
        True due to a git error (rc != 0) or unparseable output, the branch
        must be RETAINED rather than deleted.  This is the safety-critical
        path that protects WIP from destruction on uncertainty.
        """
        from orchestrator.warm_lane_pool import LaneState

        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Fresh lane (no commits beyond main) — normally this branch would be
        # deleted.  With the fail-safe patched to True it must be retained.
        info = await git_ops.create_worktree('A')

        async def _always_has_commits(*args, **kwargs) -> bool:
            return True  # simulates git error / unparseable output → fail-safe True

        with patch.object(
            git_ops, '_branch_has_commits_beyond_main', side_effect=_always_has_commits,
        ):
            await git_ops.release_warm_lane(info.path, 'A')

        # Branch must be RETAINED — fail-safe returned True.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc == 0, (
            'task/A must be RETAINED when _branch_has_commits_beyond_main '
            'returns True (fail-safe on git error)'
        )

        # Cache lifecycle is independent — lane must be FREE regardless.
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.state(info.path) == LaneState.FREE, (
            'lane must be FREE after release even when branch is retained via fail-safe'
        )


# ===========================================================================
# Task-1912 step-3: RED — cold cleanup_worktree branch-retention guard
# ===========================================================================


@pytest.mark.asyncio
class TestCleanupWorktreeColdBranchRetention:
    """cold cleanup_worktree retains task/<id> when it carries commits beyond main;
    deletes it (on-main only) when the branch is at the main tip."""

    async def test_retains_branch_when_unmerged(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """cleanup_worktree RETAINS task/Z when the branch has commits beyond main.

        Uses the default git_ops fixture (pool disabled) so create_worktree
        yields a cold (non-lane) worktree — mirrors test_cleanup_knob_off_cold_path.

        RED today: the unguarded `git branch -D task/Z` destroys the branch;
        this assertion will flip to PASS after step-4 adds the guard.
        """
        info = await git_ops.create_worktree('Z')

        # Commit one file on the worktree so task/Z has 1 commit beyond main.
        (info.path / 'wip.txt').write_text('cold path wip\n')
        await _run(['git', 'add', '-A'], cwd=info.path)
        await _run(['git', 'commit', '-m', 'wip'], cwd=info.path)

        await git_ops.cleanup_worktree(info.path, 'Z')

        # Worktree directory must be REMOVED (cold path unchanged).
        assert not info.path.exists(), (
            'Cold worktree path must be removed by cleanup_worktree'
        )

        # Branch must be RETAINED — it carries committed commits beyond main.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/Z'], cwd=git_repo,
        )
        assert rc == 0, (
            'task/Z must be RETAINED after cold cleanup_worktree when it '
            'carries commits beyond main'
        )

    async def test_deletes_branch_when_merged(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """cleanup_worktree DELETES task/Z when the branch is at the main tip
        (0 commits beyond main — fresh worktree, never committed to).

        This assertion passes today and is the regression guard that prevents
        an always-retain implementation from leaking branch refs forever.
        """
        info = await git_ops.create_worktree('Z')

        # Fresh worktree: task/Z == main tip, 0 commits beyond main.
        await git_ops.cleanup_worktree(info.path, 'Z')

        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/Z'], cwd=git_repo,
        )
        assert rc != 0, (
            'task/Z must be DELETED after cold cleanup_worktree when it is '
            'at the main tip (0 commits beyond main)'
        )

    async def test_retains_branch_on_rev_list_failure(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """cleanup_worktree RETAINS task/Z when the rev-list probe fails.

        Validates the fail-safe: when _branch_has_commits_beyond_main returns
        True due to a git error (rc != 0) or unparseable output, the branch
        must be RETAINED rather than deleted.  The worktree is still removed
        (cold path's worktree removal is orthogonal to the branch guard).
        """
        # Fresh worktree (no commits beyond main) — normally this branch
        # would be deleted.  With the fail-safe patched to True it must be
        # retained.
        info = await git_ops.create_worktree('Z')

        async def _always_has_commits(*args, **kwargs) -> bool:
            return True  # simulates git error / unparseable output → fail-safe True

        with patch.object(
            git_ops, '_branch_has_commits_beyond_main', side_effect=_always_has_commits,
        ):
            await git_ops.cleanup_worktree(info.path, 'Z')

        # Worktree directory must be REMOVED (cold path unchanged).
        assert not info.path.exists(), (
            'Cold worktree path must be removed by cleanup_worktree even '
            'when branch is retained via fail-safe'
        )

        # Branch must be RETAINED — fail-safe returned True.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/Z'], cwd=git_repo,
        )
        assert rc == 0, (
            'task/Z must be RETAINED when _branch_has_commits_beyond_main '
            'returns True (fail-safe on git error)'
        )


def _worktree_listing_unreadable(git_ops: GitOps):
    """Patch context forcing ``GitOps._settle_branch_checkout``'s fail-open read.

    An unreadable ``git worktree list`` leaves the settle with no holder, so
    the acquire enters its route as it did before task 5565 and the route's
    own reattach rc guard is what must hold.
    """
    async def _no_holder(full_branch: str) -> None:
        return None

    return patch.object(git_ops, '_worktree_holding_branch', side_effect=_no_holder)


# ===========================================================================
# Task-1914 step-5: RED — create-once leftover protective guard + fail-safe
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneCreateOnceLeftoverGuard:
    """create-once site NEVER destroys a leftover task/<id> branch that carries
    commits beyond main.  A leftover checked out in a worktree outside the pool
    is refused before the route (BranchCheckedOutElsewhere, task 5565); when
    that pre-route read fails open and re-attach is refused by git, acquire
    returns WarmLaneUnavailable.FAULT while leaving the branch intact.
    Fail-safe: _branch_has_commits_beyond_main True (including on git error)
    → reattach/retain direction taken on both paths."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_create_once_leftover_with_commits_not_destroyed_when_unattachable(
        self, git_repo: Path, tmp_path: Path,
    ):
        """Create-once leftover carrying commits is NEVER destroyed when it cannot
        be re-attached (already checked out in another worktree).

        Setup: create task/A with commits via a temp worktree and LEAVE the
        worktree in place (not removed).

        With the worktree listing readable, the pre-route settle refuses with
        BranchCheckedOutElsewhere(REFUSE_FOREIGN_WORKTREE) and no lane is
        created.  With it unreadable (fail-open), acquire enters the
        create-once route, `git worktree add <lane> task/A` is refused by git
        → FAULT, and the branch must NOT be deleted as a fallback.
        """
        from orchestrator.git_ops import WarmLaneUnavailable

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        # Create task/A with 2 commits AND leave the worktree checked out.
        # git_repo is at tmp_path/repo; tmp_path is the shared temp root.
        tmp_wt_a = tmp_path / 'kept_wt_A'
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/A', str(tmp_wt_a), start_ref],
            cwd=git_repo,
        )
        for i in range(2):
            (tmp_wt_a / f'wip_{i}.txt').write_text(f'work item {i}\n')
            await _run(['git', 'add', '-A'], cwd=tmp_wt_a)
            await _run(['git', 'commit', '-m', f'wip {i}'], cwd=tmp_wt_a)

        # Capture count BEFORE acquire (for regression comparison)
        _, count_before_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_before = int(count_before_raw.strip())
        assert count_before >= 2, f'Expected >=2 commits for task/A, got {count_before}'

        # FRESH pool — _lane-0 never acquired
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        pool = git_ops.warm_lane_pool
        assert pool is not None
        (lane_path,) = pool.lane_paths()

        with pytest.raises(BranchCheckedOutElsewhere) as refused:
            await git_ops.acquire_warm_lane('A', start_ref)
        assert refused.value.action is BranchHolderAction.REFUSE_FOREIGN_WORKTREE
        assert refused.value.holder.resolve() == tmp_wt_a.resolve()
        assert pool.assignment_for('A') is None
        assert not pool.is_assigned(lane_path)
        assert not lane_path.exists(), 'the refusal must come before any lane is created'

        with _worktree_listing_unreadable(git_ops):
            result = await git_ops.acquire_warm_lane('A', start_ref)

        # Must return WarmLaneUnavailable.FAULT, NOT WorktreeInfo
        assert result is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT for unattachable orphan, got {result!r}'
        )

        # task/A branch must be RETAINED — never destroyed regardless of failure
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'task/A branch must be RETAINED after unattachable reattach attempt '
            '— the never-destroy contract must hold even on FAULT'
        )

        # Commit count must be UNCHANGED (no commits lost)
        _, count_after_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_after = int(count_after_raw.strip())
        assert count_after == count_before, (
            f'task/A commit count must be unchanged: expected {count_before}, '
            f'got {count_after} — the branch was modified when it should not have been'
        )

    async def test_reattach_fail_safe_when_commits_probe_true(
        self, git_repo: Path, tmp_path: Path,
    ):
        """Reattach guard takes the retain/reattach direction when
        _branch_has_commits_beyond_main returns True (including on git error).

        Mirrors α's test_retains_branch_on_rev_list_failure: patches the probe
        to always-True (simulating a git error or unparseable output).  The
        guard must fire on the reset-in-place path and reattach rather than
        resetting to start_ref (which would destroy the commits).

        Validates the fail-safe direction: uncertainty → retain, not reset.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        # Create orphan task/A with 2 commits via a temp worktree, then remove it.
        tmp_wt_a = tmp_path / 'orphan_wt_A'
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/A', str(tmp_wt_a), start_ref],
            cwd=git_repo,
        )
        for i in range(2):
            (tmp_wt_a / f'wip_{i}.txt').write_text(f'work item {i}\n')
            await _run(['git', 'add', '-A'], cwd=tmp_wt_a)
            await _run(['git', 'commit', '-m', f'wip {i}'], cwd=tmp_wt_a)
        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_before = int(count_raw.strip())
        # Remove the temp worktree (task/A becomes orphan: exists but not checked out)
        await _run(['git', 'worktree', 'remove', '--force', str(tmp_wt_a)], cwd=git_repo)

        # Register+free _lane-0 to hit the reset-in-place path on next acquire.
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None
        info_seed = await git_ops.acquire_warm_lane('seed', start_ref)
        assert isinstance(info_seed, WorktreeInfo), (
            f'Seed acquire failed: {info_seed!r}'
        )
        await git_ops.warm_lane_pool.release(info_seed.path)

        # Patch _branch_has_commits_beyond_main to always-True (simulates git error)
        async def _always_has_commits(*args, **kwargs) -> bool:
            return True

        with patch.object(
            git_ops, '_branch_has_commits_beyond_main', side_effect=_always_has_commits,
        ):
            result = await git_ops.acquire_warm_lane('A', start_ref)

        # Reattach/retain direction: result must be WorktreeInfo (not FAULT)
        assert isinstance(result, WorktreeInfo), (
            f'Expected WorktreeInfo (reattach) when fail-safe is True, got {result!r}'
        )

        # task/A must be RETAINED and commit count PRESERVED (not reset to 0)
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'task/A branch must be RETAINED when fail-safe fires (probe → True)'
        )
        _, count_after_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_after = int(count_after_raw.strip())
        assert count_after >= count_before, (
            f'task/A commit count must be preserved (>=original): '
            f'expected >={count_before}, got {count_after}'
        )

    async def test_create_once_reattach_seed_failure_returns_fault_and_retains_branch(
        self, git_repo: Path, tmp_path: Path,
    ):
        """Seed failure on the create-once reattach path (worktree add succeeds
        but _seed_warm_lane returns non-zero) must:
          - Return WarmLaneUnavailable (FAULT)
          - Release the lane back to FREE
          - Leave task/<id> branch + commits intact (never-destroy contract)

        Exercises git_ops.py lines 1828-1849 — the worktree-remove + pool-
        release block that fires when _seed_warm_lane returns a non-zero rc
        during the create-once reattach path (after a successful worktree add).
        This path had no dedicated test; a bug here (e.g. forgetting to release
        the lane) would leak a lane or strand a registered worktree silently.
        """
        from orchestrator.git_ops import WarmLaneUnavailable
        from orchestrator.warm_lane_pool import LaneState

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        # Create orphan task/A with 2 commits, then remove the temp worktree so
        # task/A is a dangling branch (not checked out anywhere — worktree add
        # during reattach will succeed, letting us exercise the seed-failure branch).
        tmp_wt_a = tmp_path / 'orphan_seed_fail_wt'
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/A', str(tmp_wt_a), start_ref],
            cwd=git_repo,
        )
        for i in range(2):
            (tmp_wt_a / f'seed_fail_{i}.txt').write_text(f'work {i}\n')
            await _run(['git', 'add', '-A'], cwd=tmp_wt_a)
            await _run(['git', 'commit', '-m', f'seed-fail wip {i}'], cwd=tmp_wt_a)
        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_before = int(count_raw.strip())
        assert count_before >= 2, f'Expected >=2 commits for task/A, got {count_before}'
        await _run(['git', 'worktree', 'remove', '--force', str(tmp_wt_a)], cwd=git_repo)

        # FRESH pool — _lane-0 never acquired (create-once path).
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None

        # Capture lane path before the call so we can verify its state afterwards.
        lane_path = next(iter(git_ops.warm_lane_pool._lanes))

        # Patch _seed_warm_lane to return 1 (generic seed failure).
        async def _failing_seed(*args, **kwargs) -> int:
            return 1

        with patch.object(git_ops, '_seed_warm_lane', side_effect=_failing_seed):
            result = await git_ops.acquire_warm_lane('A', start_ref)

        # Must return WarmLaneUnavailable (FAULT), not WorktreeInfo
        assert isinstance(result, WarmLaneUnavailable), (
            f'Expected WarmLaneUnavailable for seed failure on create-once reattach '
            f'path, got {result!r}'
        )

        # Lane must be released back to FREE (pool.release was called)
        lane_state = git_ops.warm_lane_pool.state(lane_path)
        assert lane_state == LaneState.FREE, (
            f'Lane must be released to FREE after seed failure on reattach path, '
            f'got {lane_state!r} — indicates pool.release was not called'
        )

        # task/A branch + commits must be RETAINED (never-destroy contract)
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'task/A branch must be RETAINED after seed failure on reattach path '
            '— the branch must not be deleted even when seeding fails'
        )
        _, count_after_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_after = int(count_after_raw.strip())
        assert count_after == count_before, (
            f'task/A commit count must be unchanged after seed failure: '
            f'expected {count_before}, got {count_after}'
        )


# ===========================================================================
# Task-1914 step-7: RED — reset-in-place checkout failure must NOT silently
# proceed on the WRONG branch
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneResetInPlaceCheckoutGuard:
    """reset-in-place reattach site must capture the rc of `git checkout -f`
    and raise (→ WarmLaneUnavailable.FAULT) when checkout fails, rather than
    silently calling _reuse_warm_lane against the wrong (previous-occupant)
    branch.

    Mirrors the create-once site (~1805-1826) which already checks the
    worktree-add rc and raises.  Makes both reattach sites symmetric."""

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_reset_in_place_checkout_failure_does_not_proceed_on_wrong_branch(
        self, git_repo: Path, tmp_path: Path,
    ):
        """When git checkout -f task/<id> fails in the reset-in-place reattach
        path (e.g. already checked out in another live worktree after a process
        restart), acquire must return WarmLaneUnavailable.FAULT instead of
        silently calling _reuse_warm_lane on the wrong branch.

        Setup:
        (a) Create task/A with 2 commits via tmp_wt_a; LEAVE it checked out.
        (b) Register+free _lane-0 as 'seed' so the lane is on task/seed and
            the next acquire for 'A' hits the registered (else) path.
        (c) Acquire for 'A' with the worktree listing readable: the pre-route
            settle refuses with BranchCheckedOutElsewhere(REFUSE_FOREIGN_WORKTREE)
            and the lane stays FREE on task/seed.
        (d) Acquire for 'A' with the listing unreadable (fail-open): the
            reattach guard fires (task/A exists + commits) but git checkout -f
            task/A inside the lane FAILS because task/A is already checked out
            in tmp_wt_a.  The rc is captured; non-zero → RuntimeError →
            top-level except → WarmLaneUnavailable.FAULT, task/A intact.
        """
        from orchestrator.git_ops import WarmLaneUnavailable

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        # (a) Create task/A with 2 commits and LEAVE tmp_wt_a checked out.
        tmp_wt_a = tmp_path / 'kept_wt_A_rip'
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/A', str(tmp_wt_a), start_ref],
            cwd=git_repo,
        )
        for i in range(2):
            (tmp_wt_a / f'wip_{i}.txt').write_text(f'work item {i}\n')
            await _run(['git', 'add', '-A'], cwd=tmp_wt_a)
            await _run(['git', 'commit', '-m', f'wip {i}'], cwd=tmp_wt_a)

        # (c) Capture count before acquire (regression guard)
        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_before = int(count_raw.strip())
        assert count_before >= 2, f'Expected >=2 commits for task/A, got {count_before}'

        # (b) Register+free _lane-0 as 'seed' so next acquire for 'A' hits
        #     the registered else-branch (reset-in-place path).
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None
        info_seed = await git_ops.acquire_warm_lane('seed', start_ref)
        assert isinstance(info_seed, WorktreeInfo), (
            f'Seed acquire failed (setup): {info_seed!r}'
        )
        lane_path = info_seed.path
        await git_ops.warm_lane_pool.release(lane_path)

        # Confirm the lane is currently on task/seed (previous occupant).
        _, seed_head_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane_path,
        )
        assert seed_head_raw.strip() == 'task/seed', (
            f'Lane should be on task/seed before reattach attempt, got {seed_head_raw.strip()!r}'
        )

        # (c) Listing readable — refused before the route touches the lane.
        with pytest.raises(BranchCheckedOutElsewhere) as refused:
            await git_ops.acquire_warm_lane('A', start_ref)
        assert refused.value.action is BranchHolderAction.REFUSE_FOREIGN_WORKTREE
        assert refused.value.holder.resolve() == tmp_wt_a.resolve()
        assert git_ops.warm_lane_pool.assignment_for('A') is None
        assert not git_ops.warm_lane_pool.is_assigned(lane_path)
        _, refused_head_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane_path,
        )
        assert refused_head_raw.strip() == 'task/seed', (
            f'The refusal must leave the lane on task/seed, got {refused_head_raw.strip()!r}'
        )

        # (d) Listing unreadable — hits reset-in-place site → reattach guard
        #     fires → git checkout -f task/A FAILS (task/A checked out in tmp_wt_a)
        with _worktree_listing_unreadable(git_ops):
            result = await git_ops.acquire_warm_lane('A', start_ref)

        # PRIMARY discriminator: must return WarmLaneUnavailable.FAULT, NOT WorktreeInfo
        assert result is WarmLaneUnavailable.FAULT, (
            f'Expected WarmLaneUnavailable.FAULT when checkout -f task/A fails '
            f'(branch already checked out in another worktree), got {result!r}. '
            f'The reset-in-place site must capture the checkout rc and raise, '
            f'not silently call _reuse_warm_lane on the wrong branch.'
        )

        # task/A must be RETAINED — never destroyed on the FAULT path
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'task/A branch must be RETAINED after checkout failure '
            '— never-destroy contract must hold on FAULT path'
        )
        _, count_after_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        count_after = int(count_after_raw.strip())
        assert count_after == count_before, (
            f'task/A commit count must be unchanged: expected {count_before}, '
            f'got {count_after} — branch was modified when it should not have been'
        )

        # Clarifying assert: the previous-occupant branch task/seed must have
        # gained no spurious WIP (lane was NOT silently committed onto it).
        _, seed_count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/seed'], cwd=git_repo,
        )
        seed_count = int(seed_count_raw.strip())
        assert seed_count == 0, (
            f'task/seed must have 0 commits beyond main (lane was not silently '
            f'used), got {seed_count} — indicates _reuse_warm_lane ran on wrong branch'
        )

    async def test_reset_in_place_reattach_clears_previous_occupant_task_dir(
        self, git_repo: Path, tmp_path: Path,
    ):
        """Successful reset-in-place reattach must clear the previous
        occupant's .task/ scratch (reify esc-4920-163).

        Reaching the reattach guard means the lane's .task/ belongs to the
        lane's PREVIOUS occupant — the same-task case already returned via
        the disk-backstop reuse (plan.json task_id match).  ``checkout -f``
        replaces tracked files but leaves untracked .task/ intact, and
        _reuse_warm_lane preserves .task/ by design (same-task contract), so
        without an explicit clear the incoming task inherits a foreign
        plan.json/iterations.jsonl/reviews/ (incident: _lane-26 re-acquired
        for reify task 4920 surfaced task 4949's plan and iteration entries
        as its own).
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        # (a) Create task/A with a commit beyond main, then REMOVE its
        #     worktree so the branch is orphaned-with-commits (reattachable)
        #     and free to be checked out inside the lane.
        tmp_wt_a = tmp_path / 'tmp_wt_A_taskscrub'
        await _run(
            ['git', 'worktree', 'add', '-b', 'task/A', str(tmp_wt_a), start_ref],
            cwd=git_repo,
        )
        (tmp_wt_a / 'wip.txt').write_text('work\n')
        await _run(['git', 'add', '-A'], cwd=tmp_wt_a)
        await _run(['git', 'commit', '-m', 'wip'], cwd=tmp_wt_a)
        await _run(
            ['git', 'worktree', 'remove', '--force', str(tmp_wt_a)], cwd=git_repo,
        )

        # (b) Register+free _lane-0 as 'seed' (previous occupant), leaving
        #     its .task/ scratch behind exactly as a released lane does.
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        assert git_ops.warm_lane_pool is not None
        info_seed = await git_ops.acquire_warm_lane('seed', start_ref)
        assert isinstance(info_seed, WorktreeInfo), (
            f'Seed acquire failed (setup): {info_seed!r}'
        )
        lane_path = info_seed.path
        task_dir = lane_path / '.task'
        (task_dir / 'reviews').mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text(
            '{"task_id": "seed", "title": "seed plan"}'
        )
        (task_dir / 'iterations.jsonl').write_text(
            '{"iteration": 1, "agent": "implementer", "task": "seed"}\n'
        )
        (task_dir / 'reviews' / 'merge.json').write_text('{"task": "seed"}')
        await git_ops.warm_lane_pool.release(lane_path)

        # (c) Acquire for 'A' — registered lane + orphan task/A with commits
        #     + foreign plan.json ⇒ reset-in-place reattach path, checkout
        #     succeeds this time.
        result = await git_ops.acquire_warm_lane('A', start_ref)
        assert isinstance(result, WorktreeInfo), (
            f'Reattach acquire must succeed, got {result!r}'
        )

        # (d) Previous occupant's scratch must be GONE — none of seed's
        #     artifacts may survive into task/A's session.
        assert not (task_dir / 'iterations.jsonl').exists(), (
            "previous occupant's iterations.jsonl survived the reattach — "
            'provenance contamination (esc-4920-163 class)'
        )
        assert not (task_dir / 'reviews' / 'merge.json').exists(), (
            "previous occupant's reviews/ survived the reattach — "
            'provenance contamination (esc-4920-163 class)'
        )
        if (task_dir / 'plan.json').exists():
            import json as _json
            leftover = _json.loads((task_dir / 'plan.json').read_text())
            assert leftover.get('task_id') != 'seed', (
                "previous occupant's plan.json survived the reattach — the "
                'incoming task would surface it as its own prior plan'
            )


# ===========================================================================
# Task-1923 step-1: RED — rebind_branch_to_head contract
# ===========================================================================


@pytest.mark.asyncio
class TestRebindBranchToHead:
    """GitOps.rebind_branch_to_head(worktree, full_branch) contract.

    RED today: AttributeError — method does not exist.
    GREEN after step-2 implements `git checkout -B <full_branch>`.
    """

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_rebind_reattaches_detached_lane_and_updates_ref(
        self, git_repo: Path,
    ):
        """(a) On a DETACHED lane: rebind_branch_to_head returns True, rebinds
        refs/heads/task/X to the lane HEAD, and attaches the lane onto task/X.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Acquire a lane on task/X
        info = await git_ops.acquire_warm_lane('X', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        # Commit a WIP file onto the lane so task/X has commits beyond main
        (lane / 'wip.txt').write_text('work in progress\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip commit'], cwd=lane)

        # Detach the lane (mirror what release_warm_lane does)
        rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=lane)
        assert rc == 0, f'checkout --detach failed: {err}'

        # Confirm detached
        _, abbrev_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert abbrev_raw.strip() == 'HEAD', (
            f'Lane should be DETACHED, got {abbrev_raw.strip()!r}'
        )

        # Get the current HEAD SHA on the detached lane
        _, head_sha_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        head_sha = head_sha_raw.strip()

        # === THE CALL UNDER TEST ===
        result = await git_ops.rebind_branch_to_head(lane, 'task/X')

        assert result is True, (
            f'rebind_branch_to_head should return True on success, got {result!r}'
        )

        # refs/heads/task/X must now point at the lane's HEAD
        _, ref_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/X'], cwd=git_repo,
        )
        assert ref_sha_raw.strip() == head_sha, (
            f'refs/heads/task/X must equal lane HEAD ({head_sha[:8]}), '
            f'got {ref_sha_raw.strip()[:8]}'
        )

        # Lane must be attached to task/X (not detached)
        _, attached_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert attached_raw.strip() == 'task/X', (
            f'Lane must be ON task/X after rebind, got {attached_raw.strip()!r}'
        )

    async def test_rebind_idempotent_when_already_on_branch(
        self, git_repo: Path,
    ):
        """(b) When the lane is already on task/X, a second call is idempotent:
        still returns True, ref still == HEAD, no error.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info = await git_ops.acquire_warm_lane('X', start_ref)
        assert isinstance(info, WorktreeInfo)
        lane = info.path

        # Commit WIP so the branch has content
        (lane / 'wip.txt').write_text('work\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip'], cwd=lane)

        # Confirm lane is already on task/X
        _, abbrev_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert abbrev_raw.strip() == 'task/X', (
            f'Expected lane on task/X before idempotent test, got {abbrev_raw.strip()!r}'
        )

        _, head_sha_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        head_sha = head_sha_raw.strip()

        # First call
        result1 = await git_ops.rebind_branch_to_head(lane, 'task/X')
        assert result1 is True, f'First call should return True, got {result1!r}'

        # Second call (idempotent)
        result2 = await git_ops.rebind_branch_to_head(lane, 'task/X')
        assert result2 is True, f'Second call should return True, got {result2!r}'

        # ref must still equal HEAD
        _, ref_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/X'], cwd=git_repo,
        )
        assert ref_sha_raw.strip() == head_sha, (
            f'refs/heads/task/X must equal HEAD after idempotent rebind, '
            f'got {ref_sha_raw.strip()[:8]} vs {head_sha[:8]}'
        )

    async def test_rebind_returns_false_and_never_raises_on_git_error(
        self, git_repo: Path,
    ):
        """(c) best-effort / never-raise: when git checkout -B fails (e.g. invalid
        branch name), rebind_branch_to_head returns False and does NOT raise.

        NOTE on "branch checked out in another worktree": git checkout -B bypasses
        git's linked-worktree single-checkout guard (unlike bare `git checkout`).
        The "fail-safe" for that collision scenario is thus NOT enforced by git
        itself; it is an edge case that implies duplicate dispatch.  This test
        verifies the observable never-raise contract via an invalid branch name
        (which IS reliably rejected by git regardless of worktree state).
        Escalation esc-1923-18 records the false premise in the original design.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        info = await git_ops.acquire_warm_lane('X', start_ref)
        assert isinstance(info, WorktreeInfo)
        lane = info.path

        # Commit WIP so the lane has content
        (lane / 'wip.txt').write_text('work\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip'], cwd=lane)

        # Detach the lane (mirrors release_warm_lane)
        await _run(['git', 'checkout', '--detach'], cwd=lane)

        # === THE CALL UNDER TEST ===
        # Use an invalid branch name — git rejects these reliably
        # (double-dots are not allowed in branch names per git-check-ref-format)
        result = await git_ops.rebind_branch_to_head(lane, 'task/in..valid..name')

        # Must return False (best-effort contract) — never raise
        assert result is False, (
            f'rebind_branch_to_head must return False when git checkout -B fails '
            f'(invalid branch name), got {result!r}'
        )

        # Lane HEAD must be intact — the rebased WIP is not destroyed by a failed rebind
        rc_head, _, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        assert rc_head == 0, 'Lane HEAD must be resolvable after a failed rebind'

    async def test_rebind_succeeds_even_when_branch_checked_out_in_other_worktree(
        self, git_repo: Path,
    ):
        """(d) Documents the actual collision behavior on git 2.43.0.

        git checkout -B bypasses the linked-worktree single-checkout guard.
        When *full_branch* is concurrently checked out in a second live
        worktree, the call still returns True (rc=0) and force-resets the
        branch ref — leaving BOTH worktrees tracking the same branch.
        This is a duplicate-dispatch hazard, NOT the fail-safe the original
        docstring claimed (esc-1923-18).  The test pins this actual behavior
        so any future git version change that restores a non-zero rc for the
        collision case is immediately surfaced.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Acquire a lane on task/C and commit WIP
        info = await git_ops.acquire_warm_lane('C', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        (lane / 'col_wip.txt').write_text('collision test\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'collision wip'], cwd=lane)

        _, lane_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        lane_head = lane_head_raw.strip()

        # Create a SECOND worktree also on task/C (requires --force since task/C
        # is already checked out in the first lane)
        second_wt = git_repo / 'col_second_wt'
        rc_add, _, err_add = await _run(
            ['git', 'worktree', 'add', '--force', str(second_wt), 'task/C'],
            cwd=git_repo,
        )
        assert rc_add == 0, f'git worktree add --force failed: {err_add}'

        # Confirm second worktree is on task/C
        _, second_branch_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=second_wt,
        )
        assert second_branch_raw.strip() == 'task/C', (
            f'Second worktree should be on task/C, got {second_branch_raw.strip()!r}'
        )

        # Detach the FIRST lane (mirrors release_warm_lane)
        await _run(['git', 'checkout', '--detach'], cwd=lane)

        # === THE CALL UNDER TEST ===
        # task/C is checked out in second_wt — checkout -B does NOT refuse it
        result = await git_ops.rebind_branch_to_head(lane, 'task/C')

        # On git 2.43.0: rc=0 (bypasses single-checkout guard)
        assert result is True, (
            f'rebind_branch_to_head returned {result!r} when task/C is checked out '
            f'in a second worktree.  Expected True — checkout -B bypasses the '
            f'single-checkout guard and does NOT fail safe for this collision.  '
            f'If git changed this behavior, update the docstring + this assertion.'
        )

        # The ref was force-moved to the first lane's current HEAD
        _, ref_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/C'], cwd=git_repo,
        )
        assert ref_sha_raw.strip() == lane_head, (
            f'refs/heads/task/C must be moved to first-lane HEAD ({lane_head[:8]}), '
            f'got {ref_sha_raw.strip()[:8]}'
        )

        # The first lane is now attached to task/C
        _, attached_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert attached_raw.strip() == 'task/C', (
            f'First lane must be ON task/C after rebind, got {attached_raw.strip()!r}'
        )

        # Clean up the second worktree
        await _run(['git', 'worktree', 'remove', '--force', str(second_wt)], cwd=git_repo)

    async def _lane_with_one_commit_on_x(
        self, git_repo: Path,
    ) -> tuple[GitOps, Path, str]:
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        info = await git_ops.acquire_warm_lane('X', start_ref_raw.strip())
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        (info.path / 'wip.txt').write_text('work\n')
        await _run(['git', 'add', '-A'], cwd=info.path)
        await _run(['git', 'commit', '-m', 'wip'], cwd=info.path)
        _, x_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/X'], cwd=git_repo,
        )
        return git_ops, info.path, x_sha_raw.strip()

    async def test_rebind_refuses_a_lane_attached_to_a_foreign_branch(
        self, git_repo: Path,
    ):
        """(e) task 10991: a lane on task/F must never become task/X's tip.

        reify task/10089 lost its commit when its resume ran ``checkout -B``
        over a lane a foreign checkout had left on another task's branch.
        """
        git_ops, lane, x_sha = await self._lane_with_one_commit_on_x(git_repo)
        _, main_sha_raw, _ = await _run(['git', 'rev-parse', 'main'], cwd=git_repo)
        await _run(['git', 'branch', 'task/F', 'main'], cwd=git_repo)
        rc, _, err = await _run(['git', 'checkout', 'task/F'], cwd=lane)
        assert rc == 0, err

        result = await git_ops.rebind_branch_to_head(lane, 'task/X')

        assert result is False
        _, ref_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/X'], cwd=git_repo,
        )
        assert ref_sha_raw.strip() == x_sha
        _, attached_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert attached_raw.strip() == 'task/F'
        _, f_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/F'], cwd=git_repo,
        )
        assert f_sha_raw.strip() == main_sha_raw.strip()

    async def test_rebind_refuses_a_lane_detached_off_the_branch_lineage(
        self, git_repo: Path,
    ):
        """(f) Detached at neither task/X's tip nor a descendant: refused."""
        git_ops, lane, x_sha = await self._lane_with_one_commit_on_x(git_repo)
        rc, _, err = await _run(['git', 'checkout', '--detach', 'main'], cwd=lane)
        assert rc == 0, err

        result = await git_ops.rebind_branch_to_head(lane, 'task/X')

        assert result is False
        _, ref_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/X'], cwd=git_repo,
        )
        assert ref_sha_raw.strip() == x_sha


# ===========================================================================
# Task-1923 step-5: RED — disk-backstop route end-to-end via acquire_warm_lane
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireDiskBackstopReuseDetachedRebind:
    """End-to-end test of the PROVEN residual route: disk-backstop reuse (route 2)
    on an already-detached lane.

    RED today (before step-4 fix): after release_warm_lane detaches the lane,
    re-acquire via disk-backstop calls _reuse_warm_lane on a DETACHED HEAD,
    the ref stays stale (0-beyond-main), and the second release_warm_lane
    DELETES task/D (α's retention guard sees 0 commits and deletes it).

    GREEN after step-4 inserted rebind_branch_to_head in _reuse_warm_lane.
    """

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_disk_backstop_reuse_on_detached_lane_retains_on_second_release(
        self, git_repo: Path,
    ):
        """After release(detach) → re-acquire-via-disk-backstop → second release:
        task/D must be RETAINED by α (not deleted as 0-beyond-main).

        Sequence:
        1. Acquire lane on 'D', seed the meta root's metadata.json, commit WIP
        2. Advance main
        3. release_warm_lane('D') → detach + retain task/D (WIP > 0) + FREE
        4. acquire_warm_lane('D', main_HEAD) → disk-backstop route (route 2)
        5. Assert: WorktreeInfo; refs/heads/task/D == lane HEAD; lane ON task/D
        6. release_warm_lane('D') again → MUST RETAIN task/D (α protects rebased work)

        Acceptance criteria 1+2 from the plan.
        """
        import json as _json

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Step 1: Acquire lane on 'D', seed metadata.json, commit WIP
        info = await git_ops.acquire_warm_lane('D', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        # metadata.json with task_id='D' is the lane→task routing key that
        # forces the disk-backstop route on re-acquire.
        meta_root = TaskArtifacts.meta_root_for(lane.parent, lane.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'metadata.json').write_text(_json.dumps({'task_id': 'D'}))

        # Commit WIP so task/D has commits beyond main
        (lane / 'wip_d.txt').write_text('work for task D\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip for D'], cwd=lane)

        # Step 2: Advance main with an unrelated commit
        (git_repo / 'main_advance.txt').write_text('main advance\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'advance main'], cwd=git_repo)

        _, main_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        main_head = main_head_raw.strip()

        # Step 3: release_warm_lane → detach + retain + FREE
        await git_ops.release_warm_lane(lane, 'D')

        # Verify: detached, task/D retained, metadata.json intact
        _, abbrev_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert abbrev_raw.strip() == 'HEAD', (
            f'Lane should be DETACHED after release, got {abbrev_raw.strip()!r}'
        )
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/D'], cwd=git_repo,
        )
        assert rc_verify == 0, 'task/D must be RETAINED after first release (α)'
        assert (meta_root / 'metadata.json').exists(), (
            'metadata.json must survive release_warm_lane '
            '(it is the disk-backstop re-acquire routing key)'
        )

        # Step 4: re-acquire via disk-backstop route
        # (pool sees lane as FREE+registered, metadata.json task_id=='D' → route 2)
        info2 = await git_ops.acquire_warm_lane('D', main_head)

        # Step 5: assertions on re-acquire result
        assert isinstance(info2, WorktreeInfo), (
            f'Re-acquire must return WorktreeInfo via disk-backstop route, got {info2!r}'
        )
        assert info2.path == lane, (
            f'Re-acquire must reuse same lane ({lane}), got {info2.path}'
        )

        # refs/heads/task/D must equal lane HEAD (the rebind closed the drift)
        rc_verify2, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/D'], cwd=git_repo,
        )
        assert rc_verify2 == 0, (
            'task/D must resolve after disk-backstop re-acquire '
            '(RED today: rebind missing, ref stays stale and α deletes it)'
        )

        _, lane_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        lane_head = lane_head_raw.strip()

        _, ref_raw, _ = await _run(['git', 'rev-parse', 'task/D'], cwd=git_repo)
        assert ref_raw.strip() == lane_head, (
            f'task/D ({ref_raw.strip()[:8]}) must equal lane HEAD ({lane_head[:8]}) '
            f'after disk-backstop re-acquire '
            f'(RED today: ref drifts from rebased detached HEAD)'
        )

        # Lane must be ON task/D (attached)
        _, abbrev2_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert abbrev2_raw.strip() == 'task/D', (
            f'Lane must be ON task/D after re-acquire, got {abbrev2_raw.strip()!r}'
        )

        # Step 6: second release_warm_lane — must RETAIN task/D (acceptance 1+2)
        await git_ops.release_warm_lane(lane, 'D')

        rc_verify3, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/D'], cwd=git_repo,
        )
        assert rc_verify3 == 0, (
            'task/D must be RETAINED after second release_warm_lane — α must '
            'protect the real rebased commits '
            '(RED today: α sees 0-beyond-main on stale ref and deletes task/D)'
        )

        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/D'], cwd=git_repo,
        )
        count = int(count_raw.strip())
        assert count > 0, (
            f'task/D must carry commits beyond main after second release (α retained it), '
            f'got count={count}'
        )


# ===========================================================================
# Task-1923 step-3: RED — _reuse_warm_lane on a DETACHED lane rebinds ref
# ===========================================================================


@pytest.mark.asyncio
class TestReuseWarmLaneBranchAware:
    """_reuse_warm_lane called on a DETACHED lane must leave the lane attached
    on task/R, with refs/heads/task/R equal to the rebased lane HEAD.

    RED today: _reuse_warm_lane runs commit+rebase on the detached HEAD but
    never rebinds refs/heads/task/R — the ref stays at the pre-detach tip
    (which diverges from the rebased detached HEAD).
    GREEN after step-4 inserts rebind_branch_to_head inside _reuse_warm_lane.
    """

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_reuse_on_detached_lane_rebinds_ref_and_attaches(
        self, git_repo: Path,
    ):
        """_reuse_warm_lane on a detached lane:
        (a) returns WorktreeInfo (not an error)
        (b) refs/heads/task/R resolves (rc==0) AND equals the lane HEAD
        (c) lane is ON task/R (--abbrev-ref HEAD == 'task/R')
        (d) task/R carries commits beyond main (rebase preserved the WIP)
        (e) the uncommitted WIP file (added before _reuse_warm_lane) is reachable
            from task/R (commit() committed it during _reuse_warm_lane)
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Acquire a lane on task/R with an initial committed WIP commit (1 beyond main)
        info = await git_ops.acquire_warm_lane('R', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        (lane / 'initial_wip.txt').write_text('initial work\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'initial wip commit'], cwd=lane)

        # Advance main with an unrelated commit (so rebase_onto_main has work to do)
        (git_repo / 'main_advance.txt').write_text('main advance\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'advance main'], cwd=git_repo)

        # Remember pre-detach tip of task/R (this is the STALE ref after detach)
        _, pre_detach_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/R'], cwd=git_repo,
        )
        pre_detach_sha = pre_detach_sha_raw.strip()

        # Detach the lane (mirrors what release_warm_lane does)
        rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=lane)
        assert rc == 0, f'checkout --detach failed: {err}'

        # Confirm detached AND that task/R ref still points at pre-detach tip
        _, abbrev_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert abbrev_raw.strip() == 'HEAD', (
            f'Lane should be DETACHED before _reuse_warm_lane, got {abbrev_raw.strip()!r}'
        )
        _, ref_before_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/R'], cwd=git_repo,
        )
        assert ref_before_raw.strip() == pre_detach_sha, (
            'refs/heads/task/R should still point at pre-detach tip before _reuse_warm_lane'
        )

        # Add uncommitted WIP on the detached lane (to be committed by _reuse_warm_lane)
        (lane / 'new_wip.txt').write_text('new work on detached lane\n')

        # === THE CALL UNDER TEST ===
        result = await git_ops._reuse_warm_lane(lane, 'task/R')

        # (a) Returns WorktreeInfo
        assert isinstance(result, WorktreeInfo), (
            f'_reuse_warm_lane must return WorktreeInfo on a detached lane, got {result!r}'
        )

        # (b) refs/heads/task/R resolves and equals lane HEAD
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'refs/heads/task/R'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'refs/heads/task/R must resolve after _reuse_warm_lane on a detached lane '
            '(RED today: ref stays at stale pre-detach tip which was deleted by α)'
        )

        _, lane_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        lane_head = lane_head_raw.strip()

        _, ref_after_raw, _ = await _run(
            ['git', 'rev-parse', 'refs/heads/task/R'], cwd=git_repo,
        )
        assert ref_after_raw.strip() == lane_head, (
            f'refs/heads/task/R ({ref_after_raw.strip()[:8]}) must equal lane HEAD '
            f'({lane_head[:8]}) after _reuse_warm_lane '
            f'(RED today: ref drifts from rebased detached HEAD)'
        )

        # (c) Lane is ON task/R (attached, not detached)
        _, attached_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert attached_raw.strip() == 'task/R', (
            f'Lane must be ON task/R after _reuse_warm_lane, got {attached_raw.strip()!r}'
        )

        # (d) task/R carries commits beyond main
        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/R'], cwd=git_repo,
        )
        count = int(count_raw.strip())
        assert count > 0, (
            f'task/R must carry commits beyond main after _reuse_warm_lane, got {count}'
        )

        # (e) New WIP file is reachable from task/R (was committed during _reuse)
        rc_show, _, _ = await _run(
            ['git', 'show', 'task/R:new_wip.txt'], cwd=git_repo,
        )
        assert rc_show == 0, (
            'new_wip.txt must be reachable from task/R after _reuse_warm_lane '
            '(commit() in _reuse_warm_lane committed the uncommitted WIP file)'
        )


# ===========================================================================
# Step-3 (1933): RED — git_ops reclaim-on-exhaustion integration tests
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneReclaimOnExhaustion:
    """Integration tests for the reclaim-on-exhaustion safety valve (task 1933).

    warm_lane_pool_size=1 so one task exhausts the pool; then acquiring for a
    second task hits the reclaim path.

    All tests RED today: warm_lane_reclaim_candidate_provider and
    warm_lane_dispatched_predicate attributes do not exist; _try_reclaim_lane_for
    does not exist; acquire_warm_lane returns EXHAUSTED unconditionally when
    all lanes are ASSIGNED.
    """

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def _setup_exhausted_pool(
        self, git_repo: Path
    ) -> tuple[GitOps, Path, str]:
        """Set up a size-1 pool with V already occupying _lane-0.

        Returns (git_ops, lane_path, start_ref).
        """
        await _add_warm_lane_scripts(git_repo)
        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)

        # Get start_ref (main branch SHA)
        _, sha_raw, _ = await _run(['git', 'rev-parse', 'main'], cwd=git_repo)
        start_ref = sha_raw.strip()

        # Acquire _lane-0 for victim 'V' → pool exhausted
        v_result = await git_ops.acquire_warm_lane('V', start_ref)
        assert isinstance(v_result, WorktreeInfo), (
            f'setup: expected WorktreeInfo for V, got {v_result!r}'
        )
        lane = v_result.path
        assert git_ops.warm_lane_pool is not None
        assert git_ops.warm_lane_pool.assignment_for('V') == lane

        return git_ops, lane, start_ref

    async def test_reclaim_warm_returns_worktree_info(self, git_repo: Path, caplog):
        """(a) With callbacks wired: acquire_warm_lane returns WorktreeInfo, not EXHAUSTED."""
        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # Wire reclaim callbacks: provider returns all candidates as non-terminal;
        # predicate never marks anything as dispatched.
        async def _provider(c):
            return set(c)
        git_ops.warm_lane_reclaim_candidate_provider = _provider
        git_ops.warm_lane_dispatched_predicate = lambda b: False

        pool = git_ops.warm_lane_pool
        assert pool is not None

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'With reclaim callbacks wired, acquire_warm_lane must return WorktreeInfo '
            f'(not EXHAUSTED); got {result!r}'
        )
        assert result.path == lane, (
            f'Reclaimed lane path must be _lane-0 ({lane}), got {result.path}'
        )

        # Lane HEAD must be on task/Z
        _, branch_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert branch_raw.strip() == 'task/Z', (
            f'Lane HEAD must be on task/Z after reclaim, got {branch_raw.strip()!r}'
        )

        # Assignment map: V dropped, Z → _lane-0
        assert pool.assignment_for('V') is None, (
            'V assignment must be dropped after reclaim'
        )
        assert pool.assignment_for('Z') == lane, (
            'Z must be assigned to _lane-0 after reclaim'
        )

        # The steal must be logged at WARNING — this is the only ops signal
        # that the safety valve fired (= real pool pressure); a regression
        # that silently downgrades or drops it should fail this test.
        assert any(
            'reclaim-on-exhaustion — stole lane' in r.message
            for r in caplog.records
        ), (
            f'Expected a WARNING logging the reclaim steal; got: '
            f'{[r.getMessage() for r in caplog.records]}'
        )

    async def test_never_steal_dispatched(self, git_repo: Path):
        """(b) Dispatched victim is never stolen → EXHAUSTED."""
        from orchestrator.git_ops import WarmLaneUnavailable

        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # predicate says V is dispatched → reclaim must be skipped
        async def _provider(c):
            return set(c)
        git_ops.warm_lane_reclaim_candidate_provider = _provider
        git_ops.warm_lane_dispatched_predicate = lambda b: b == 'V'

        pool = git_ops.warm_lane_pool
        assert pool is not None

        result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert result is WarmLaneUnavailable.EXHAUSTED, (
            f'Dispatched victim must never be stolen → EXHAUSTED, got {result!r}'
        )
        # V's lane must be untouched
        assert pool.assignment_for('V') == lane, (
            'V assignment must be untouched when victim is dispatched'
        )

    async def test_not_wired_byte_identical(self, git_repo: Path):
        """(c) With both callbacks None (default), acquire_warm_lane returns EXHAUSTED."""
        from orchestrator.git_ops import WarmLaneUnavailable

        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # Both callbacks are None (the default, not wired)
        assert git_ops.warm_lane_reclaim_candidate_provider is None  # type: ignore[attr-defined]
        assert git_ops.warm_lane_dispatched_predicate is None  # type: ignore[attr-defined]

        result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert result is WarmLaneUnavailable.EXHAUSTED, (
            f'Unwired (both callbacks None) must return EXHAUSTED (byte-identical), got {result!r}'
        )

    async def test_wip_preserved_on_victim_branch(self, git_repo: Path):
        """(d) Uncommitted WIP in victim lane is committed before reset; task/V ref survives.

        What this actually exercises: ``git checkout -f -B task/Z`` on the
        stolen lane only repoints/creates the branch the lane checks out next
        — it never deletes the ``task/V`` ref, so task/V survives the steal
        regardless of any separate retention/GC policy. The property under
        test is that the pre-reset ``commit()`` call lands the victim's WIP
        onto that still-intact ref *before* the lane is repointed, so a
        resumed victim can recover it via the reattach path. This test does
        not drive a branch-deletion/GC path, so it is not itself a guard on
        1912 branch-retention behaviour.
        """
        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # Leave uncommitted tracked WIP on V's lane
        wip_file = lane / 'victim_wip.txt'
        wip_file.write_text('uncommitted WIP from task V\n')
        await _run(['git', 'add', 'victim_wip.txt'], cwd=lane)
        # Deliberately do NOT commit — the reclaim should commit it

        # Wire reclaim callbacks
        async def _provider(c):
            return set(c)
        git_ops.warm_lane_reclaim_candidate_provider = _provider
        git_ops.warm_lane_dispatched_predicate = lambda b: False

        result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'With WIP-preservation reclaim, must return WorktreeInfo; got {result!r}'
        )

        # task/V branch ref must still exist: `checkout -f -B task/Z` only
        # repoints the lane's newly-checked-out branch — it never deletes
        # task/V, so the ref survives independent of any retention/GC policy.
        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'refs/heads/task/V'], cwd=git_repo,
        )
        assert rc_verify == 0, (
            'task/V branch ref must survive reclaim '
            '(checkout -f -B task/Z repoints the lane, it does not delete '
            'task/V; this test does not exercise branch GC/retention)'
        )

        # task/V must carry at least 1 commit beyond main — this is what
        # actually proves the pre-reset commit() call landed the WIP onto
        # task/V before the lane was repointed, not merely that the ref
        # happens to still exist.
        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/V'], cwd=git_repo,
        )
        wip_commits = int(count_raw.strip())
        assert wip_commits >= 1, (
            f'task/V must carry at least 1 WIP commit beyond main, got {wip_commits} '
            '(commit-before-reset must have saved the uncommitted changes onto '
            'task/V prior to the lane being repointed to task/Z)'
        )

    async def test_empty_eligible_set_returns_exhausted(self, git_repo: Path):
        """(e) Provider returns set() → _try_reclaim_lane_for returns None → EXHAUSTED."""
        from orchestrator.git_ops import WarmLaneUnavailable

        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # Provider returns empty set — no eligible victims even though pool is exhausted
        async def _empty_provider(c):
            return set()
        git_ops.warm_lane_reclaim_candidate_provider = _empty_provider
        git_ops.warm_lane_dispatched_predicate = lambda b: False

        pool = git_ops.warm_lane_pool
        assert pool is not None

        result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert result is WarmLaneUnavailable.EXHAUSTED, (
            f'Empty eligible set must yield EXHAUSTED (no victim to steal), got {result!r}'
        )
        # V's assignment must be untouched
        assert pool.assignment_for('V') == lane, (
            'V assignment must be untouched when provider returns empty eligible set'
        )

    async def test_commit_failure_does_not_block_reclaim(self, git_repo: Path, monkeypatch):
        """(f) If commit() raises during WIP-save, reclaim proceeds and returns WorktreeInfo."""
        git_ops, lane, start_ref = await self._setup_exhausted_pool(git_repo)

        # Force commit() to raise to exercise the except branch in _try_reclaim_lane_for
        async def _failing_commit(worktree: 'Path', message: str) -> None:
            raise RuntimeError('simulated commit failure')
        monkeypatch.setattr(git_ops, 'commit', _failing_commit)

        async def _provider(c):
            return set(c)
        git_ops.warm_lane_reclaim_candidate_provider = _provider
        git_ops.warm_lane_dispatched_predicate = lambda b: False

        result = await git_ops.acquire_warm_lane('Z', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'commit() failure must not block reclaim — expect WorktreeInfo, got {result!r}'
        )
        assert result.path == lane, (
            f'Reclaimed lane path must be _lane-0 ({lane}) even after commit failure'
        )


# ===========================================================================
# Task 2097: RED — orphaned-lane reuse guard (registration check +
# repair/reattach fallback) in acquire_warm_lane
# ===========================================================================


@pytest.mark.asyncio
class TestAcquireWarmLaneOrphanedReuseGuard:
    """The REUSE path (in-memory map hit -> reused=True) assumes a mapped
    lane is a valid registered worktree.  When a lane's directory + .git
    pointer file survive but its .git/worktrees/<name> admin dir was wiped
    (git worktree prune during a mount-down startup window), the reuse
    branch runs _reuse_warm_lane -> commit() against a lane git no longer
    recognizes, hard-faulting with 'not a git repository'.  The identity-
    MISMATCH branch's _reset_warm_lane call makes the same registered-
    worktree assumption and faults identically.

    RED today: both faults surface as WarmLaneUnavailable.FAULT instead of
    a recovered WorktreeInfo (task 2097).
    GREEN after step-2/step-4: the guard demotes an orphaned reuse into the
    existing create-once self-heal/reattach path (or repairs it in place),
    never FAULTing a healable orphan.
    """

    @pytest.fixture(autouse=True)
    def _warm_base(self, git_repo: Path) -> None:
        seed_default_warm_base(git_repo)

    def _warm_config(self) -> GitConfig:
        return GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            push_after_advance=False,
            warm_lane_pool=True,
        )

    async def test_pruned_admin_dir_reuse_reattaches_and_does_not_fault(
        self, git_repo: Path,
    ):
        """A REUSE candidate (in-memory map hit) whose admin dir was pruned
        must reattach to the retained task/A branch instead of FAULTing.

        RED today: the reuse branch calls _reuse_warm_lane -> commit()
        directly against the unregistered lane, which hard-faults with
        'fatal: not a git repository: <repo>/.git/worktrees/A' — converted
        by the top-level except to WarmLaneUnavailable.FAULT.
        """
        import shutil

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        info = await git_ops.acquire_warm_lane('A', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        # task/A gains a commit beyond main.
        (lane / 'committed.txt').write_text('committed work\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip on task/A'], cwd=lane)

        task_dir = lane / '.task'
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "A"}')

        # Advance main with an unrelated commit.
        (git_repo / 'main_advance.txt').write_text('main advance\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'advance main'], cwd=git_repo)
        _, main_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        main_head = main_head_raw.strip()

        # DO NOT release — 'A' stays mapped in warm_lane_pool._assignments,
        # so the next acquire_for('A') returns reused=True.

        # Simulate the prune wipe: delete the lane's admin dir.
        admin_dir = lane_admin_dir(lane)
        shutil.rmtree(admin_dir)
        assert not await git_ops._is_registered_worktree(lane), (
            'lane must be unregistered after its admin dir is wiped (setup check)'
        )

        result = await git_ops.acquire_warm_lane('A', main_head)

        assert isinstance(result, WorktreeInfo), (
            f'Expected WorktreeInfo (recovered via reattach), got {result!r} — '
            f'a healable orphan must never FAULT (task 2097)'
        )

        _, branch_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=result.path,
        )
        assert branch_raw.strip() == 'task/A', (
            f'Reattached lane must be ON task/A, got {branch_raw.strip()!r}'
        )
        assert (result.path / 'committed.txt').exists(), (
            'committed work must survive the reattach (recovered from task/A)'
        )

        _, count_raw, _ = await _run(
            ['git', 'rev-list', '--count', 'main..task/A'], cwd=git_repo,
        )
        assert int(count_raw.strip()) > 0, (
            'task/A must still carry commits beyond main (never-destroy)'
        )

    async def test_pruned_admin_dir_reuse_identity_mismatch_does_not_fault(
        self, git_repo: Path,
    ):
        """Same orphan setup, but with an expected_title MISMATCH on re-acquire.

        RED today: the identity-mismatch branch calls _reset_warm_lane
        against the unregistered lane, which hard-faults identically to the
        matched-identity case.  The orphan guard must demote to create-once
        reattach BEFORE the mismatch branch's _reset_warm_lane call is ever
        reached.
        """
        import shutil

        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        info = await git_ops.acquire_warm_lane('A', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        (lane / 'committed.txt').write_text('committed work\n')
        await _run(['git', 'add', '-A'], cwd=lane)
        await _run(['git', 'commit', '-m', 'wip on task/A'], cwd=lane)

        task_dir = lane / '.task'
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "A"}')
        _write_stored_title(lane, 'OLD TITLE')

        (git_repo / 'main_advance.txt').write_text('main advance\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'advance main'], cwd=git_repo)
        _, main_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        main_head = main_head_raw.strip()

        admin_dir = lane_admin_dir(lane)
        shutil.rmtree(admin_dir)
        assert not await git_ops._is_registered_worktree(lane), (
            'lane must be unregistered after its admin dir is wiped (setup check)'
        )

        result = await git_ops.acquire_warm_lane(
            'A', main_head, expected_title='NEW TITLE',
        )

        assert isinstance(result, WorktreeInfo), (
            f'Expected WorktreeInfo (recovered via reattach) even on an '
            f'identity MISMATCH, got {result!r} — the orphan guard must fire '
            f"before the mismatch branch's _reset_warm_lane call (task 2097)"
        )

        rc_verify, _, _ = await _run(
            ['git', 'rev-parse', '--verify', 'task/A'], cwd=git_repo,
        )
        assert rc_verify == 0, 'task/A branch must be RETAINED (never-destroy)'

    async def test_registered_reuse_unaffected_by_orphan_guard(
        self, git_repo: Path,
    ):
        """Regression guard: a normally-registered reuse (the common case)
        must be a strict no-op under the new guard — protects 1923/1912.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        info = await git_ops.acquire_warm_lane('C', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        task_dir = lane / '.task'
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "C"}')

        # Do NOT release; do NOT touch the admin dir — lane stays registered.
        result = await git_ops.acquire_warm_lane('C', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'Registered reuse must succeed unchanged, got {result!r}'
        )
        assert result.path == lane, 'registered reuse must return the SAME lane'
        assert (task_dir / 'plan.json').exists(), (
            '.task/plan.json must survive a registered reuse'
        )

        _, lane_head_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
        lane_head = lane_head_raw.strip()
        _, branch_head_raw, _ = await _run(['git', 'rev-parse', 'task/C'], cwd=git_repo)
        assert branch_head_raw.strip() == lane_head, (
            'task/C ref must equal lane HEAD after reuse (rebind intact, 1923)'
        )

    async def test_repairable_orphan_reuse_repairs_in_place_and_preserves_task_dir(
        self, git_repo: Path,
    ):
        """A REUSE candidate whose admin dir has a corrupted (but linkable)
        gitdir pointer must be repaired IN PLACE — not demoted to reattach.

        Distinct from the pruned-admin-dir fixture (step-1's `rm -rf`, which
        `git worktree repair` cannot heal): here the admin dir itself
        survives — only its `gitdir` pointer is stale. `git worktree repair`
        fixes this class of orphan without touching the lane's working
        directory, so .task/plan.json and any uncommitted WIP survive
        UNTOUCHED (unlike the demote/reattach path, which rmtree's the lane).

        RED after step-2: the demote-only guard cannot distinguish a
        repairable orphan from an unrepairable one — it always drops the
        assignment and routes into the create-once branch, which self-heal
        rmtree's the lane (destroying .task/plan.json and the uncommitted
        WIP) and then fails outright: task/R already exists with 0 commits
        beyond main, so `_orphan_has_commits` is False and the plain
        `git worktree add -b task/R` collides with the existing branch,
        returning WarmLaneUnavailable.FAULT.
        """
        await _add_warm_lane_scripts(git_repo)
        _, start_ref_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=git_repo)
        start_ref = start_ref_raw.strip()

        git_ops = GitOps(self._warm_config(), git_repo, warm_lane_pool_size=1)
        info = await git_ops.acquire_warm_lane('R', start_ref)
        assert isinstance(info, WorktreeInfo), f'Acquire failed: {info!r}'
        lane = info.path

        task_dir = lane / '.task'
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / 'plan.json').write_text('{"task_id": "R"}')
        (lane / 'uncommitted_wip.txt').write_text('uncommitted work\n')

        # DO NOT release — 'R' stays mapped, so the next acquire_for('R')
        # returns reused=True.

        # Construct a REPAIRABLE orphan: corrupt the admin dir's gitdir
        # pointer (lane dir + admin dir both survive and stay linkable).
        admin_dir = lane_admin_dir(lane)
        (admin_dir / 'gitdir').write_text('/tmp/bogus/.git\n')
        assert not await git_ops._is_registered_worktree(lane), (
            'lane must appear unregistered once its admin dir gitdir '
            'pointer is corrupted (setup check)'
        )

        result = await git_ops.acquire_warm_lane('R', start_ref)

        assert isinstance(result, WorktreeInfo), (
            f'Expected WorktreeInfo (repaired in place), got {result!r} — '
            f'a repairable orphan must never FAULT nor lose in-place state '
            f'(task 2097)'
        )
        assert await git_ops._is_registered_worktree(lane), (
            'git worktree repair must have restored the registration in place'
        )
        assert (task_dir / 'plan.json').exists(), (
            '.task/plan.json must survive ON DISK — repair must not rmtree '
            'the lane (that would prove reattach, not in-place repair)'
        )

        _, branch_raw, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        assert branch_raw.strip() == 'task/R', (
            f'Repaired lane must be ON task/R, got {branch_raw.strip()!r}'
        )

        rc_show, _, _ = await _run(
            ['git', 'show', 'task/R:uncommitted_wip.txt'], cwd=git_repo,
        )
        assert rc_show == 0, (
            'previously-uncommitted WIP must be recoverable on task/R '
            "(committed by _reuse_warm_lane's commit() after repair)"
        )


# ---------------------------------------------------------------------------
# Task 2112 step-1/2 — GitOps.warm_lane_ref_is_degenerate unit tests
# ---------------------------------------------------------------------------


def _write_degenerate_ref_check_stub(scripts_dir: Path) -> None:
    """Write a warm-lane-degenerate-ref-check.sh stub into scripts_dir.

    Mirrors the disk-guard stub-script pattern in
    test_warm_lane_disk_guard.py: appends the full argv (one line) to
    ``<repo>/.test_degenerate_ref_call_log`` and exits with the code read
    from ``<repo>/.test_degenerate_ref_exit`` (defaults to 0 when absent).
    """
    script = scripts_dir / 'warm-lane-degenerate-ref-check.sh'
    script.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'ROOT="$(dirname "$DIR")"\n'
        'echo "$*" >> "$ROOT/.test_degenerate_ref_call_log"\n'
        'if [ -f "$ROOT/.test_degenerate_ref_exit" ]; then\n'
        '    rc=$(cat "$ROOT/.test_degenerate_ref_exit")\n'
        'else\n'
        '    rc=0\n'
        'fi\n'
        'exit "${rc:-0}"\n'
    )
    script.chmod(0o755)


def _set_degenerate_ref_exit(repo: Path, code: int) -> None:
    """Set the exit code the stub script will return on its next invocation."""
    (repo / '.test_degenerate_ref_exit').write_text(str(code))


def _read_degenerate_ref_call_log(repo: Path) -> list[str]:
    log = repo / '.test_degenerate_ref_call_log'
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if line.strip()]


@pytest.mark.asyncio
class TestWarmLaneRefIsDegenerate:
    """Unit tests for GitOps.warm_lane_ref_is_degenerate (task 2112 step-2).

    Wraps reify's read-only classifier script
    ``scripts/warm-lane-degenerate-ref-check.sh``: exit 0 (degenerate) is the
    ONLY code that yields True; every other documented exit (1=live,
    4=landed, 5=absent) plus an absent script must fail-soft to False.
    """

    async def test_absent_script_returns_false(self, git_ops: GitOps):
        """No scripts/ dir at all (fresh git_repo fixture) → fail-soft False."""
        assert await git_ops.warm_lane_ref_is_degenerate('123') is False

    async def test_exit_0_returns_true(self, git_ops: GitOps, git_repo: Path):
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_degenerate_ref_check_stub(scripts_dir)
        _set_degenerate_ref_exit(git_repo, 0)

        assert await git_ops.warm_lane_ref_is_degenerate('123') is True

    @pytest.mark.parametrize('rc', [1, 4, 5])
    async def test_nonzero_exit_returns_false(
        self, git_ops: GitOps, git_repo: Path, rc: int,
    ):
        """rc=1 (live), rc=4 (landed), rc=5 (absent) all fail-soft to False."""
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_degenerate_ref_check_stub(scripts_dir)
        _set_degenerate_ref_exit(git_repo, rc)

        assert await git_ops.warm_lane_ref_is_degenerate('123') is False

    async def test_invokes_expected_argv(self, git_ops: GitOps, git_repo: Path):
        """Invoked argv carries --task/--main-ref/--branch-prefix/--repo."""
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_degenerate_ref_check_stub(scripts_dir)
        _set_degenerate_ref_exit(git_repo, 0)

        await git_ops.warm_lane_ref_is_degenerate('456')

        [line] = _read_degenerate_ref_call_log(git_repo)
        assert '--task 456' in line
        assert '--main-ref main' in line
        assert '--branch-prefix task/' in line
        assert f'--repo {git_repo}' in line

    async def test_run_exception_returns_false(
        self, git_ops: GitOps, git_repo: Path, caplog,
    ):
        """The except-Exception branch of the fail-soft contract.

        An unexpected exception from ``_run`` (e.g. an OS-level exec
        failure) must fail-soft to False — never raise — and log a
        WARNING, mirroring ``_run_warm_lane_disk_guard``'s exception
        handling.
        """
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_degenerate_ref_check_stub(scripts_dir)
        _set_degenerate_ref_exit(git_repo, 0)

        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
            patch('orchestrator.git_ops._run', side_effect=RuntimeError('boom')),
        ):
            result = await git_ops.warm_lane_ref_is_degenerate('789')

        assert result is False, (
            'an exception from _run must fail-soft to False, never raise'
        )
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'warm_lane_ref_is_degenerate' in r.getMessage() for r in warnings
        ), (
            f'Expected a WARNING log on the exception path, got: '
            f'{[r.getMessage() for r in warnings]}'
        )


# ---------------------------------------------------------------------------
# Task 2442 step-3/4 — GitOps.thin_warm_lane unit tests (§9.5 η)
# ---------------------------------------------------------------------------


def _write_thin_warm_lane_stub(scripts_dir: Path) -> None:
    """Write a thin-warm-lane.sh stub into scripts_dir.

    Mirrors _write_degenerate_ref_check_stub: appends the full argv (one
    line) to ``<repo>/.test_thin_warm_lane_call_log`` and exits with the code
    read from ``<repo>/.test_thin_warm_lane_exit`` (defaults to 0 when absent).
    """
    script = scripts_dir / 'thin-warm-lane.sh'
    script.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'ROOT="$(dirname "$DIR")"\n'
        'echo "$*" >> "$ROOT/.test_thin_warm_lane_call_log"\n'
        'if [ -f "$ROOT/.test_thin_warm_lane_exit" ]; then\n'
        '    rc=$(cat "$ROOT/.test_thin_warm_lane_exit")\n'
        'else\n'
        '    rc=0\n'
        'fi\n'
        'exit "${rc:-0}"\n'
    )
    script.chmod(0o755)


def _set_thin_warm_lane_exit(repo: Path, code: int) -> None:
    """Set the exit code the stub script will return on its next invocation."""
    (repo / '.test_thin_warm_lane_exit').write_text(str(code))


def _read_thin_warm_lane_call_log(repo: Path) -> list[str]:
    log = repo / '.test_thin_warm_lane_call_log'
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if line.strip()]


@pytest.mark.asyncio
class TestThinWarmLane:
    """Unit tests for GitOps.thin_warm_lane (task 2442 step-4).

    Fail-soft, never-raise wrapper around reify δ's
    scripts/thin-warm-lane.sh (§9.5 η): an absent script, a benign
    already-re-acquired skip (rc=75), and an unexpected exception must all
    fail-soft (127 sentinel or pass-through); only genuine errors log at
    WARNING — rc=75 is a benign skip and must NEVER warn (inv.11).
    """

    async def test_absent_script_returns_127_no_spawn(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """No scripts/ dir at all (fresh git_repo fixture) → fail-soft 127, no spawn."""
        from unittest.mock import AsyncMock

        lane = git_repo / '_lane-0'
        lane.mkdir()
        mock_run = AsyncMock(return_value=(0, '', ''))

        with patch('orchestrator.git_ops._run', mock_run):
            rc = await git_ops.thin_warm_lane(lane)

        assert rc == 127
        mock_run.assert_not_called()

    async def test_exit_0_returns_0_and_invokes_expected_argv(
        self, git_ops: GitOps, git_repo: Path,
    ):
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_stub(scripts_dir)
        _set_thin_warm_lane_exit(git_repo, 0)
        lane = git_repo / '_lane-0'
        lane.mkdir()

        rc = await git_ops.thin_warm_lane(lane)

        assert rc == 0
        [line] = _read_thin_warm_lane_call_log(git_repo)
        assert line == str(lane), (
            f'expected argv to be exactly the lane_dir positional, got {line!r}'
        )

    async def test_exit_75_returns_75_and_no_warning(
        self, git_ops: GitOps, git_repo: Path, caplog,
    ):
        """rc=75 (EX_TEMPFAIL — lane already re-acquired, flock held) is a
        benign skip: returned as-is, but NEVER logged at WARNING (inv.11)."""
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_stub(scripts_dir)
        _set_thin_warm_lane_exit(git_repo, 75)
        lane = git_repo / '_lane-0'
        lane.mkdir()

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            rc = await git_ops.thin_warm_lane(lane)

        assert rc == 75
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert not warnings, (
            f'rc=75 is a benign re-acquire skip and must never WARN; got '
            f'{[r.getMessage() for r in warnings]}'
        )

    async def test_exit_1_returns_1_and_logs_warning(
        self, git_ops: GitOps, git_repo: Path, caplog,
    ):
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_stub(scripts_dir)
        _set_thin_warm_lane_exit(git_repo, 1)
        lane = git_repo / '_lane-0'
        lane.mkdir()

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
            rc = await git_ops.thin_warm_lane(lane)

        assert rc == 1
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('thin_warm_lane' in r.getMessage() for r in warnings), (
            f'Expected a WARNING naming thin_warm_lane, got '
            f'{[r.getMessage() for r in warnings]}'
        )

    async def test_run_exception_returns_127_and_logs_warning(
        self, git_ops: GitOps, git_repo: Path, caplog,
    ):
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_stub(scripts_dir)
        _set_thin_warm_lane_exit(git_repo, 0)
        lane = git_repo / '_lane-0'
        lane.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
            patch('orchestrator.git_ops._run', side_effect=RuntimeError('boom')),
        ):
            rc = await git_ops.thin_warm_lane(lane)

        assert rc == 127, 'an exception from _run must fail-soft to 127, never raise'
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('thin_warm_lane' in r.getMessage() for r in warnings), (
            f'Expected a WARNING naming thin_warm_lane, got '
            f'{[r.getMessage() for r in warnings]}'
        )

    async def test_skipped_when_pool_in_use_and_storage_absent(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """pool_in_use() True and pool_storage_present() False → skipped
        (returns 127, script not spawned) — mirrors
        _run_warm_lane_gc_reclaim's pool-storage guard (task 2099)."""
        from orchestrator.warm_lane_pool import WarmLanePool

        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_stub(scripts_dir)
        _set_thin_warm_lane_exit(git_repo, 0)
        lane = git_repo / '_lane-0'
        lane.mkdir()
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        git_ops.warm_lane_pool = WarmLanePool(worktree_base=git_ops.worktree_base, size=1)
        assert git_ops.pool_in_use()
        assert not git_ops.pool_storage_present()

        rc = await git_ops.thin_warm_lane(lane)

        assert rc == 127
        assert _read_thin_warm_lane_call_log(git_repo) == [], (
            'script must not be spawned when pool storage is absent/unmounted'
        )


# ---------------------------------------------------------------------------
# Task 2442 amend — real flock contention for thin_warm_lane's rc=75 path
# (review: git_ops.py:2323 — the rc=75 benign-skip path was previously only
# exercised via a forced stub exit code, never an actual flock conflict on
# <lane_dir>.lock, the mechanism a concurrent re-acquire actually relies on)
# ---------------------------------------------------------------------------


def _write_thin_warm_lane_flock_stub(scripts_dir: Path) -> None:
    """Write a thin-warm-lane.sh stub that mirrors the REAL T3 flock gate.

    Unlike ``_write_thin_warm_lane_stub`` above (a configurable-exit stub
    used to unit-test each branch of ``thin_warm_lane`` in isolation
    without caring *why* a given rc was produced), this stub reproduces the
    shape of reify's actual ``scripts/thin-warm-lane.sh`` T3 block: it opens
    ``<lane_dir>.lock`` (a sibling lock file, trailing slash stripped —
    same convention as the real script) and acquires it via non-blocking
    ``flock -n``, exiting 75 if — and only if — it genuinely cannot.
    Otherwise it exits 0. This lets a test hold a real OS-level flock on
    that same lock file from the test process and observe
    ``thin_warm_lane`` correctly propagate the rc=75 that real
    contention produces, rather than one a stub was merely told to return.
    """
    script = scripts_dir / 'thin-warm-lane.sh'
    script.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'ROOT="$(dirname "$DIR")"\n'
        'LANE_DIR="${1%/}"\n'
        'echo "$*" >> "$ROOT/.test_thin_warm_lane_call_log"\n'
        'LANE_LOCK="${LANE_DIR}.lock"\n'
        'exec 9>"$LANE_LOCK"\n'
        'if ! flock -n 9; then\n'
        '    exec 9>&-\n'
        '    exit 75\n'
        'fi\n'
        'exit 0\n'
    )
    script.chmod(0o755)


@pytest.mark.asyncio
class TestThinWarmLaneFlockContention:
    """rc=75 exercised against a REAL held flock, not a scripted exit code.

    Amendment requested by the task 2442 code review (git_ops.py:2323):
    ``TestThinWarmLane.test_exit_75_returns_75_and_no_warning`` only
    proves ``thin_warm_lane`` *interprets* rc=75 correctly once told to
    return it — it says nothing about whether genuine contention on
    ``<lane_dir>.lock`` (the T3 mechanism a concurrent re-acquire actually
    relies on — see the "Flock contract" note on ``thin_warm_lane``'s
    docstring and reify PRD §9.3 invariant T3 / §9.5 inv.10) is observed
    correctly end-to-end. These tests hold a genuine OS-level flock from the
    test process itself, against a stub that performs the real ``flock -n``
    gate, to close that gap.
    """

    async def test_contended_lock_yields_75_and_no_warning(
        self, git_ops: GitOps, git_repo: Path, caplog,
    ):
        """Test process holds the lane's flock → the stub genuinely fails
        to acquire it and exits 75 → wrapper propagates 75 and never WARNs
        (inv.11: a benign re-acquire race is not a fault)."""
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_flock_stub(scripts_dir)
        lane = git_repo / '_lane-0'
        lane.mkdir()
        lock_path = Path(f'{lane}.lock')
        lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

            with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
                rc = await git_ops.thin_warm_lane(lane)

            assert rc == 75, (
                'a genuinely held flock on <lane_dir>.lock must surface as '
                'rc=75, exactly like a concurrent re-acquire racing this '
                'release would produce'
            )
            assert _read_thin_warm_lane_call_log(git_repo) == [str(lane)], (
                'the script must actually have been spawned and attempted '
                'the flock — this is real contention, not a skipped call'
            )
            warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert not warnings, (
                f'rc=75 from real contention must never WARN (inv.11); got '
                f'{[r.getMessage() for r in warnings]}'
            )
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    async def test_uncontended_lock_yields_0(
        self, git_ops: GitOps, git_repo: Path,
    ):
        """Control for the above: with nobody holding the lock, the SAME
        flock-real stub acquires it and exits 0 — proving the stub
        genuinely discriminates on contention rather than being hardcoded
        to 75, so the rc=75 assertion above is meaningful."""
        scripts_dir = git_repo / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_flock_stub(scripts_dir)
        lane = git_repo / '_lane-1'
        lane.mkdir()

        rc = await git_ops.thin_warm_lane(lane)

        assert rc == 0, (
            'with no concurrent holder, the flock-real stub must acquire '
            'the lock and exit 0 (thinned)'
        )


# ---------------------------------------------------------------------------
# Task 2599 — pin that _seed_warm_lane NOW takes <lane_dir>.lock, closing
# the coupling gap flagged by the task 2442 review (git_ops.py:2570): the
# "never thinned while ASSIGNED" safety argument for release-thin's rc=75
# benign-skip path holds only if the re-acquire side ALSO honors the
# lane-lock contract. _seed_warm_lane now does, via an outer blocking
# exclusive flock -x <lane_dir>.lock spanning the whole seed subprocess.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSeedWarmLaneTakesLaneLock:
    """Pins the lane-lock coupling gap CLOSED (task 2599).

    ``thin_warm_lane``'s rc=75 benign-skip protection (see its
    "Lane-lock coupling gap" docstring note) only actually serializes a
    concurrent re-acquire against release-thin if the re-acquire side ALSO
    takes ``<lane_dir>.lock``. Previously ``_seed_warm_lane`` (the
    re-acquire side's CoW-seed step) did not — it took only a *shared*
    flock on the separate per-gen-dir lock file, scoped to protecting the
    shared CoW base during copy (see the now-replaced
    ``test_seed_proceeds_even_when_lane_lock_is_held``, formerly in
    ``TestSeedWarmLaneDoesNotTakeLaneLock``). It now does: the seed
    subprocess is wrapped in an outer blocking exclusive
    ``flock -x <lane_dir>.lock`` for its full duration, giving thin's
    non-blocking ``flock -n`` a real counterparty. This test proves that
    concretely — a real, externally-held ``<lane_dir>.lock`` now BLOCKS
    ``_seed_warm_lane``'s progress until released, rather than being
    ignored — so ``thin_warm_lane``'s "Flock contract" note is now
    backed by genuine DF-side enforcement on both sides of the race. If
    this test ever starts failing, ``_seed_warm_lane``'s locking model
    changed and the coupling-gap docstring note on both methods must be
    revisited (the gap may have reopened).
    """

    async def test_seed_blocks_until_lane_lock_released(
        self, git_ops: GitOps, git_repo: Path,
    ):
        lane = git_repo / '_lane-0'
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True)
        marker = lane / 'seeded.marker'
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text(
            f'#!/usr/bin/env bash\nset -euo pipefail\necho seeded > {marker}\nexit 0\n'
        )
        script.chmod(0o755)

        # Simulate a concurrent release-thin holding <lane_dir>.lock for the
        # duration of its rm -rf — the exact lock thin_warm_lane's real
        # script contends on (see TestThinWarmLaneFlockContention above).
        lock_path = Path(f'{lane}.lock')
        lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_held = True

        task = asyncio.create_task(git_ops._seed_warm_lane(lane, '--fresh-checkout'))
        try:
            await asyncio.sleep(0.3)

            assert not task.done(), (
                '_seed_warm_lane must block on the outer flock -x '
                '<lane_dir>.lock while a concurrent release-thin holds it'
            )
            assert not marker.exists(), (
                'seed-warm-lane.sh must not have run yet — _seed_warm_lane '
                'is still waiting to acquire <lane_dir>.lock'
            )

            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            lock_held = False

            rc = await asyncio.wait_for(task, 10)

            assert rc == 0, (
                f'_seed_warm_lane must succeed once the lane lock is '
                f'released, got rc={rc!r}'
            )
            assert marker.exists(), (
                'seed-warm-lane.sh must have run and written the marker '
                'once _seed_warm_lane acquired <lane_dir>.lock'
            )
        finally:
            if not task.done():
                task.cancel()
            if lock_held:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

    # -----------------------------------------------------------------
    # Amendment (code review of task 2599): the test above only exercises
    # the non-symlink `else` branch of _seed_warm_lane, since git_repo /
    # git_config leave warm_lane_base_target_path as a plain directory. Per
    # _seed_warm_lane's own D8 docstring, the base is normally a
    # reify-created SYMLINK to a gen dir, making the symlink branch — which
    # builds a nested `flock -x <lane_dir>.lock flock -s <gen_dir>.lock
    # script ...` command — the production-realistic path. A regression
    # that dropped or reordered the outer lane-lock flock in that nested
    # form would go undetected by the plain-branch test alone. This variant
    # closes that gap by pointing warm_lane_base_target_path at a real
    # target -> .gen.0 symlink (mirrors _make_gendir_base in
    # test_warm_base_coherence.py) and re-running the same block/release
    # proof against the resulting nested command.
    # -----------------------------------------------------------------

    async def test_seed_blocks_until_lane_lock_released_symlink_branch(
        self, git_config: GitConfig, git_repo: Path,
    ):
        base_dir = git_repo / 'bases'
        base_dir.mkdir()
        gen_dir = base_dir / '.gen.0'
        gen_dir.mkdir()
        (gen_dir / 'sentinel').write_text('gen-dir-content\n')
        target_symlink = base_dir / 'target'
        # Relative sibling, matches reify's: ln -sfn .gen.N target
        target_symlink.symlink_to('.gen.0')
        # Reader-refcount GC lock file, pre-created by reify alongside the
        # gen dir (mirrors _make_gendir_base in test_warm_base_coherence.py).
        (base_dir / '.gen.0.lock').touch()

        config = git_config.model_copy(
            update={'warm_lane_base_target_dir': str(target_symlink)},
        )
        git_ops = GitOps(config, git_repo)

        lane = git_repo / '_lane-1'
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True)
        marker = lane / 'seeded.marker'
        args_marker = lane / 'seed_args.txt'
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            f'echo "$1" > {args_marker}\n'
            f'echo seeded > {marker}\n'
            'exit 0\n'
        )
        script.chmod(0o755)

        lock_path = Path(f'{lane}.lock')
        lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_held = True

        task = asyncio.create_task(git_ops._seed_warm_lane(lane, '--fresh-checkout'))
        try:
            await asyncio.sleep(0.3)

            assert not task.done(), (
                'symlink branch: _seed_warm_lane must block on the outer '
                'flock -x <lane_dir>.lock — nested ahead of the inner '
                'flock -s <gen_dir>.lock — while a concurrent release-thin '
                'holds it'
            )
            assert not marker.exists(), (
                'seed-warm-lane.sh must not have run yet — _seed_warm_lane '
                'is still waiting to acquire <lane_dir>.lock'
            )

            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            lock_held = False

            rc = await asyncio.wait_for(task, 10)

            assert rc == 0, (
                f'_seed_warm_lane must succeed once the lane lock is '
                f'released, got rc={rc!r}'
            )
            assert marker.exists(), (
                'seed-warm-lane.sh must have run and written the marker '
                'once _seed_warm_lane acquired <lane_dir>.lock'
            )
            assert args_marker.read_text().strip() == str(gen_dir), (
                'sanity check: the script must have received the RESOLVED '
                'gen dir as $1, confirming this exercised the symlink '
                'branch (outer lane lock nested around the inner gen lock), '
                'not the plain-dir branch'
            )
        finally:
            if not task.done():
                task.cancel()
            if lock_held:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)


# ---------------------------------------------------------------------------
# Task 2599 amendment — the bounded-wait timeout branch (rc=124) added by
# _seed_warm_lane's "Bounded wait, not unbounded" docstring note is not
# exercised by TestSeedWarmLaneTakesLaneLock above: both of its tests
# release the externally-held lock after ~0.3s, well inside the real 30s
# bound, so they only ever prove the block-then-succeed path. This closes
# that gap by monkeypatching the wait down to a small value and holding the
# lock past it, forcing the timeout branch itself.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSeedWarmLaneLockTimeout:
    """Pins the bounded-wait timeout path (task 2599 amendment).

    ``_seed_warm_lane``'s outer ``<lane_dir>.lock`` flock -x is acquired
    with ``-w _SEED_WARM_LANE_LOCK_WAIT_SECS -E _SEED_WARM_LANE_LOCK_TIMEOUT_RC``
    (see its "Bounded wait, not unbounded" docstring note), not a plain
    unbounded wait, so a live-but-wedged holder must fail closed with
    rc=124 once the bound elapses rather than stalling the
    latency-sensitive acquire path forever. A regression that dropped the
    ``-w``/``-E`` args (reverting to an unbounded ``flock -x``) or
    mishandled the 124 rc would pass every other lane-lock test in this
    file and only be caught here.
    """

    async def test_lock_held_past_bound_returns_124_and_skips_script(
        self, git_ops: GitOps, git_repo: Path, monkeypatch, caplog,
    ):
        from orchestrator import git_ops as git_ops_mod

        # Shrink the bound from the real 30s so the test doesn't have to
        # wait that long — _SEED_WARM_LANE_LOCK_WAIT_SECS is a plain module
        # constant with no env override (by design — see its docstring), so
        # monkeypatching the module attribute is the only way to shorten it.
        monkeypatch.setattr(git_ops_mod, '_SEED_WARM_LANE_LOCK_WAIT_SECS', 0.5)

        lane = git_repo / '_lane-0'
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True)
        marker = lane / 'seeded.marker'
        script = scripts_dir / 'seed-warm-lane.sh'
        script.write_text(
            f'#!/usr/bin/env bash\nset -euo pipefail\necho seeded > {marker}\nexit 0\n'
        )
        script.chmod(0o755)

        # Hold <lane_dir>.lock from the test process for LONGER than the
        # monkeypatched 0.5s bound, so the outer flock -w must genuinely
        # time out rather than eventually acquire it.
        lock_path = Path(f'{lane}.lock')
        lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
                rc = await asyncio.wait_for(
                    git_ops._seed_warm_lane(lane, '--fresh-checkout'), 10,
                )

            assert rc == 124, (
                'a lane lock held past the bounded wait must surface as '
                'rc=124 (_SEED_WARM_LANE_LOCK_TIMEOUT_RC) — a regression '
                'that dropped the -w/-E args (reverting to an unbounded '
                'flock -x) would instead hang until the '
                'asyncio.wait_for(10) bound fires this assertion'
            )
            assert not marker.exists(), (
                'seed-warm-lane.sh must never have run — the outer '
                'flock -x timed out before the script was even spawned'
            )
            timeout_warnings = [
                r.getMessage() for r in caplog.records
                if r.levelno >= logging.WARNING and 'timed out' in r.getMessage()
            ]
            assert timeout_warnings, (
                'a lock-wait timeout must log its own fail-closed WARNING, '
                'distinct from the generic non-zero-rc warning branch'
            )
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)


# ---------------------------------------------------------------------------
# Task 2599 (step-3) — end-to-end guard: _seed_warm_lane's new <lane_dir>.lock
# and thin_warm_lane's real script both agree on the SAME inode, so a
# genuine concurrent seed really does make a racing thin exit 75 (benign
# skip) — not just each side's lock behavior proven in isolation above.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSeedAndThinMutualExclusion:
    """End-to-end: a live ``_seed_warm_lane`` holding ``<lane_dir>.lock``
    makes a concurrent ``thin_warm_lane``'s real ``flock -n`` gate exit
    75.

    ``TestSeedWarmLaneTakesLaneLock`` proves ``_seed_warm_lane`` blocks
    against an externally-held lock; ``TestThinWarmLaneFlockContention``
    proves ``thin_warm_lane``'s real script surfaces rc=75 against an
    externally-held lock. Neither, alone, proves the two sides actually
    contend with EACH OTHER on the same file. This test drives both real
    code paths at once — a genuine ``_seed_warm_lane`` in flight, and a
    genuine ``thin_warm_lane`` racing it — closing that last gap.
    """

    async def test_seed_holding_lane_lock_makes_concurrent_thin_skip(
        self, git_ops: GitOps, git_repo: Path,
    ):
        lane = git_repo / '_lane-0'
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True)
        seed_started = lane / 'seed_started'
        seed_release = lane / 'seed_release'
        seed_script = scripts_dir / 'seed-warm-lane.sh'
        seed_script.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            f'touch {seed_started}\n'
            f'while [ ! -e {seed_release} ]; do\n'
            '    sleep 0.02\n'
            'done\n'
            'exit 0\n'
        )
        seed_script.chmod(0o755)

        # Real-T3 thin stub — the SAME stub TestThinWarmLaneFlockContention
        # uses — so this exercises the genuine flock -n gate, not a scripted rc.
        thin_scripts_dir = git_repo / 'scripts'
        thin_scripts_dir.mkdir(parents=True, exist_ok=True)
        _write_thin_warm_lane_flock_stub(thin_scripts_dir)

        seed_task = asyncio.create_task(
            git_ops._seed_warm_lane(lane, '--fresh-checkout')
        )
        try:
            async def _wait_for_seed_started():
                while not seed_started.exists():
                    await asyncio.sleep(0.01)

            try:
                await asyncio.wait_for(_wait_for_seed_started(), 10)
            except TimeoutError as exc:
                raise AssertionError(
                    'seed-warm-lane.sh stub never started — _seed_warm_lane '
                    'did not acquire <lane_dir>.lock and run the script'
                ) from exc

            # seed_started existing proves _seed_warm_lane has acquired the
            # outer flock -x <lane_dir>.lock and is now blocking on release.
            thin_rc = await git_ops.thin_warm_lane(lane)

            assert thin_rc == 75, (
                'a concurrent thin_warm_lane must exit 75 (benign skip) '
                'while _seed_warm_lane genuinely holds <lane_dir>.lock — the '
                'two sides must contend on the SAME lock file'
            )

            seed_release.touch()

            seed_rc = await asyncio.wait_for(seed_task, 10)
            assert seed_rc == 0, (
                f'_seed_warm_lane must complete successfully once released, '
                f'got rc={seed_rc!r}'
            )
        finally:
            seed_release.touch()  # idempotent unblock in case of failure above
            if not seed_task.done():
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(seed_task, 10)


# ---------------------------------------------------------------------------
# Task 2382 step-11: GitOps.get_branch_changed_files — three-dot diff vs main
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestGetBranchChangedFiles:
    """Step-11 (RED): get_branch_changed_files(ref) computes a branch's
    changed files vs ``main_branch`` using a three-dot diff, excluding
    ``.task/`` — the merge-skew pipeline-landing tripwire's per-branch
    overlap source (task 2382).

    Mirrors get_merge_diff_files' total (never-raises) (files, error)
    contract: success → (files, None); any error (bogus ref, non-zero rc)
    → ([], Exception).
    """

    async def test_branch_diff_lists_source_file_and_excludes_task_dir(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        # Branch off main and commit a source-file change plus a .task/ file.
        rc, _, err = await _run(['git', 'checkout', '-b', 'task/2382'], cwd=git_repo)
        assert rc == 0, f'checkout task/2382 failed: {err}'

        (git_repo / 'feature.py').write_text('feature = 1\n')
        task_dir = git_repo / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'plan.json').write_text('{}')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'Add feature.py and .task/plan.json'],
            cwd=git_repo,
        )
        assert rc == 0, f'commit failed: {err}'

        files, returned_err = await git_ops.get_branch_changed_files('task/2382')

        assert returned_err is None, f'expected no error; got {returned_err!r}'
        assert 'feature.py' in files, f'expected feature.py in {files!r}'
        assert not any(f.startswith('.task/') for f in files), (
            f'.task/ files must be excluded; got {files!r}'
        )

    async def test_bogus_ref_returns_error(
        self, git_ops: GitOps, git_repo: Path,
    ) -> None:
        files, err = await git_ops.get_branch_changed_files('does-not-exist-xyz')

        assert files == [], f'expected [] on bogus ref; got {files!r}'
        assert err is not None, (
            'expected a non-None error on a bogus ref (total-never-raises)'
        )
        assert isinstance(err, Exception), (
            f'expected err to be an Exception; got {type(err)!r}'
        )

    async def test_bogus_ref_logged_at_debug_not_warning(
        self, git_ops: GitOps, git_repo: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Amendment (reviewer efficiency-and-log-noise): a not-yet-branched
        ref (git's "unknown/bad revision" fatal) is a quiet DEBUG skip, not a
        WARNING — the merge-skew tripwire scans every in-flight task, so a
        project with many pending (branchless) tasks must not burst one
        WARNING per branchless task on every load-bearing landing. The (files,
        error) contract is unchanged; only the log level drops."""
        with caplog.at_level(logging.DEBUG, logger='orchestrator.git_ops'):
            files, err = await git_ops.get_branch_changed_files('does-not-exist-xyz')

        assert files == [] and err is not None  # contract unchanged
        recs = [r for r in caplog.records if 'get_branch_changed_files' in r.message]
        assert recs, 'expected a get_branch_changed_files log record'
        assert all(r.levelno < logging.WARNING for r in recs), (
            'unresolved ref must not WARN; got '
            f'{[(r.levelname, r.message) for r in recs]}'
        )
        assert any(r.levelno == logging.DEBUG for r in recs), (
            'expected the unresolved-ref skip to be logged at DEBUG'
        )


class TestGitStderrIsUnresolvedRef:
    """Amendment (reviewer efficiency-and-log-noise): _git_stderr_is_unresolved_ref
    classifies git's "ref does not resolve" fatals (quiet DEBUG skip in
    get_branch_changed_files) apart from genuine git faults (which still
    WARN)."""

    @pytest.mark.parametrize(
        'stderr',
        [
            # three-dot diff with a `--` path separator, nonexistent ref
            "fatal: bad revision 'main...task/999'",
            # two-dot / no separator, nonexistent ref
            "fatal: ambiguous argument 'main...nope': unknown revision or path "
            "not in the working tree.",
            # older git wording
            "fatal: Not a valid object name main...task/7",
            # case-insensitive
            "FATAL: BAD REVISION 'x'",
        ],
    )
    def test_unresolved_ref_markers_classified_true(self, stderr: str) -> None:
        assert _git_stderr_is_unresolved_ref(stderr) is True

    @pytest.mark.parametrize(
        'stderr',
        [
            '',  # empty → not evidence of a mere absent ref → genuine failure
            '   \n  ',  # whitespace-only → same
            'fatal: unable to read tree (I/O error)',
            "error: could not lock config file .git/config: Permission denied",
            'fatal: index file corrupt',
        ],
    )
    def test_genuine_failures_classified_false(self, stderr: str) -> None:
        assert _git_stderr_is_unresolved_ref(stderr) is False


@pytest.mark.asyncio
class TestGetHeadTreeHash:
    """Tests for GitOps.get_head_tree_hash — the verdict-cache key source."""

    async def test_returns_head_tree_hash(self, git_ops: GitOps, git_repo: Path):
        result = await git_ops.get_head_tree_hash(git_repo)
        _, expected, _ = await _run(
            ['git', 'rev-parse', 'HEAD^{tree}'], cwd=git_repo
        )
        assert result == expected.strip()
        assert result  # non-empty

    async def test_stable_across_calls(self, git_ops: GitOps, git_repo: Path):
        first = await git_ops.get_head_tree_hash(git_repo)
        second = await git_ops.get_head_tree_hash(git_repo)
        assert first == second

    async def test_changes_after_new_commit(self, git_ops: GitOps, git_repo: Path):
        before = await git_ops.get_head_tree_hash(git_repo)
        (git_repo / 'new_file.txt').write_text('new content\n')
        await _run(['git', 'add', '-A'], cwd=git_repo)
        await _run(['git', 'commit', '-m', 'Add new_file'], cwd=git_repo)
        after = await git_ops.get_head_tree_hash(git_repo)
        assert after != before
        assert after  # non-empty

    async def test_non_git_dir_returns_none(
        self, git_ops: GitOps, git_repo: Path, monkeypatch
    ):
        """Fail-safe: a non-git directory yields None, never raises.

        The non-repo directory is placed INSIDE a live repo on purpose.  The
        old version used a bare ``tmp_path / 'not-a-repo'``, whose "this is not
        a git directory" premise was only ever true by accident of where
        pytest's basetemp happened to live: under a basetemp nested inside a
        git checkout, ``git rev-parse HEAD^{tree}`` walks UP, resolves the
        enclosing repo and returns a real tree hash, so the ``is None``
        assertion silently stops testing what it claims (esc-3072-3, same
        defect class as ``_inject_uu_state``).

        Nesting it makes the hazard the DEFAULT case rather than an
        environmental accident, so the contract is asserted where it is hard
        rather than where it is easy.
        """
        not_a_repo = git_repo / 'not-a-repo'
        not_a_repo.mkdir()

        # Cap git's upward walk at not_a_repo so the fail-soft contract holds by
        # construction rather than by luck of directory layout.  ``_run`` spawns
        # its child with ``{**os.environ, ...}``, so setenv is the right seam
        # here (the git call is made by production code, not by a subprocess
        # this test spawns).  Same pattern as test_warm_base_coherence.py:409,
        # test_session_hooks.py:1491 and _orch_helpers.git_env_with_ceiling.
        #
        # NOTE: this pins the TEST's hermeticity ONLY.  Whether production
        # get_head_tree_hash should itself refuse to fail-soft into an enclosing
        # repo when handed a non-repo path is a separate production-behaviour
        # question, with its own callers and blast radius, tracked as a
        # follow-up — do not read this ceiling as a production guarantee.
        monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(not_a_repo.resolve().parent))

        assert await git_ops.get_head_tree_hash(not_a_repo) is None


# ---------------------------------------------------------------------------
# step-1 RED: module-level _run helper feeds optional input_text to child stdin
# ---------------------------------------------------------------------------
#
# git patch-id reads its patch only from stdin, so find_equivalent_commit needs
# _run to be able to feed a diff to a child process. This is the primitive that
# capability rests on; keep it hermetic (cat echoes stdin; git --version needs
# no stdin).


@pytest.mark.asyncio
class TestRunInputText:
    async def test_input_text_is_fed_to_child_stdin(self):
        """When input_text is provided, it is written to the child stdin and
        the child sees it (cat echoes stdin verbatim)."""
        rc, out, _ = await _run(['cat'], input_text='hello world')
        assert rc == 0
        assert out == 'hello world'

    async def test_input_text_omitted_still_runs_with_no_stdin(self):
        """The default (input_text omitted) path is unchanged: a command that
        needs no stdin still runs and returns its output."""
        rc, out, _ = await _run(['git', '--version'])
        assert rc == 0
        assert out.startswith('git version')


@pytest.mark.asyncio
class TestDisableSharedRepoAutoMaintenance:
    """PRD plans/os-sandbox-worktree-containment-prd.md task α5 (D2 corollary).

    Orchestrator-managed shared repos must have ``gc.auto=0`` +
    ``maintenance.auto=false`` set idempotently so background
    auto-gc/maintenance never fires under the narrow shared-.git write-set
    (α2: .git root + packed-refs are RO), where it would fail
    benignly-but-noisily.
    """

    async def test_disable_shared_repo_auto_maintenance_sets_and_is_idempotent(
        self, git_ops: GitOps,
    ):
        """Both keys are set repo-locally, and a second call is a no-op-in-effect
        (it leaves identical values)."""
        await git_ops.disable_shared_repo_auto_maintenance()

        rc_gc, gc_val, _ = await _run(
            ['git', 'config', '--get', 'gc.auto'], cwd=git_ops.project_root,
        )
        rc_mt, mt_val, _ = await _run(
            ['git', 'config', '--get', 'maintenance.auto'], cwd=git_ops.project_root,
        )
        assert rc_gc == 0
        assert gc_val.strip() == '0'
        assert rc_mt == 0
        assert mt_val.strip() == 'false'

        # Idempotency: a second call leaves identical values.
        await git_ops.disable_shared_repo_auto_maintenance()
        rc_gc2, gc_val2, _ = await _run(
            ['git', 'config', '--get', 'gc.auto'], cwd=git_ops.project_root,
        )
        rc_mt2, mt_val2, _ = await _run(
            ['git', 'config', '--get', 'maintenance.auto'], cwd=git_ops.project_root,
        )
        assert rc_gc2 == 0
        assert gc_val2.strip() == '0'
        assert rc_mt2 == 0
        assert mt_val2.strip() == 'false'

    @pytest.mark.parametrize(
        ('key', 'value', 'stale'),
        [('gc.auto', '0', '1'), ('maintenance.auto', 'false', 'true')],
    )
    async def test_disable_shared_repo_auto_maintenance_converges_duplicated_key(
        self, git_ops: GitOps, key: str, value: str, stale: str,
    ):
        """A key already holding multiple values (manual ``git config --add``)
        is converged to exactly one value; a plain ``git config`` would be
        refused with exit 5 and leave it duplicated."""
        cwd = git_ops.project_root
        rc_set, _, _ = await _run(['git', 'config', key, stale], cwd=cwd)
        rc_add, _, _ = await _run(['git', 'config', '--add', key, value], cwd=cwd)
        assert rc_set == 0
        assert rc_add == 0
        rc_pre, out_pre, _ = await _run(['git', 'config', '--get-all', key], cwd=cwd)
        assert rc_pre == 0
        assert out_pre.splitlines() == [stale, value]

        await git_ops.disable_shared_repo_auto_maintenance()

        rc, out, _ = await _run(['git', 'config', '--get-all', key], cwd=cwd)
        assert rc == 0
        assert out.splitlines() == [value]

    async def test_disable_shared_repo_auto_maintenance_degrades_loudly_on_rc(
        self, git_ops: GitOps, caplog,
    ):
        """A non-zero git rc degrades loudly, not fatally: the method returns
        normally (never raises) and emits a WARNING naming each failed key + rc.

        This is the core of the best-effort/loud contract (loud-over-silent
        degradation) the docstring and PRD α5 emphasise: failing to set the key
        merely leaves auto-gc enabled (itself only benign-but-noisy) and must
        not block orchestrator startup or a task dispatch. A regression that
        turned the WARNING into a raise, or dropped the rc!=0 check, is caught
        here.
        """
        async def fake_run(cmd, cwd=None):
            # Both `git config <key> <val>` writes fail with a non-zero rc.
            return (1, '', 'fatal: could not write config')

        with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'), \
                patch('orchestrator.git_ops._run', side_effect=fake_run):
            # Returns normally — a config-set failure must never raise.
            result = await git_ops.disable_shared_repo_auto_maintenance()
        assert result is None

        warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'disable_shared_repo_auto_maintenance' in r.getMessage()
        ]
        # Both keys hit the rc!=0 branch → one loud WARNING each (naming key,
        # rc, and stderr). Asserting BOTH keys guards against a regression that
        # drops the rc check for either write.
        messages = ' '.join(r.getMessage() for r in warnings)
        assert 'gc.auto' in messages
        assert 'maintenance.auto' in messages
        assert 'rc=1' in messages, (
            f'expected the non-zero rc surfaced loudly; got: {messages!r}'
        )

    async def test_create_worktree_disables_auto_maintenance(
        self, git_ops: GitOps,
    ):
        """The worktree-create path applies the config to the shared repo, so a
        dispatch (and any config drift/re-clone) reasserts gc.auto=0 /
        maintenance.auto=false — mirrors the create_worktree reify-debug-port
        tests' 'call create_worktree, then assert a side effect' shape."""
        await git_ops.create_worktree('gc-1')

        rc_gc, gc_val, _ = await _run(
            ['git', 'config', '--get', 'gc.auto'], cwd=git_ops.project_root,
        )
        rc_mt, mt_val, _ = await _run(
            ['git', 'config', '--get', 'maintenance.auto'], cwd=git_ops.project_root,
        )
        assert rc_gc == 0
        assert gc_val.strip() == '0'
        assert rc_mt == 0
        assert mt_val.strip() == 'false'


# ---------------------------------------------------------------------------
# task 3778 step-3: _run delegates its spawn to shared.git_async (INV-5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunDelegatesToSharedGitAsync:
    """``_run`` owns the WorktreeMissing taxonomy; ``shared.git_async`` owns the spawn.

    The primitive (``create_subprocess_exec`` + LC_ALL=C child env + optional
    stdin + the task-2608 kill+reap) grew here and is now needed verbatim by
    fused-memory's live-workflow probes.  Rather than clone it (INV-5,
    no-lockstep-duplication) it moved to ``shared/`` and ``_run`` became a thin
    adapter.  What must NOT change is ``_run``'s own surface: the
    ``WorktreeMissing`` pre-flight and re-classification, and the
    ``(returncode, stdout, stderr)`` 3-tuple that git_ops' ~12k lines of call
    sites destructure.
    """

    async def test_shared_helper_is_the_single_spawn_seam(self, tmp_path: Path) -> None:
        """Patching the shared entry point AS BOUND IN git_ops intercepts _run.

        Bare-name binding (``from shared.git_async import run_git``) is what
        makes ``git_ops.run_git`` the patchable seam; a qualified
        ``shared.git_async.run_git(...)`` call would leave this patch applying
        cleanly but no longer intercepting.
        """
        sentinel = GitResult(returncode=7, stdout='intercepted', stderr='se')
        with patch('orchestrator.git_ops.run_git', return_value=sentinel) as spawn:
            rc, out, err = await _run(['git', 'status'], cwd=tmp_path)

        assert spawn.await_count == 1, 'the spawn did not route through shared.git_async'
        assert (rc, out, err) == (7, 'intercepted', 'se')

    async def test_returns_the_same_three_tuple_shape(self, tmp_path: Path) -> None:
        """Not the new GitResult dataclass — no call site changes."""
        result = await _run(['git', 'init', '-q'], cwd=tmp_path)

        assert isinstance(result, tuple)
        assert len(result) == 3
        rc, out, err = result
        assert isinstance(rc, int)
        assert isinstance(out, str)
        assert isinstance(err, str)
        assert rc == 0

    async def test_cwd_vanishing_between_preflight_and_spawn_is_reclassified(
        self, tmp_path: Path,
    ) -> None:
        """The race the pre-flight alone cannot catch.

        cwd exists when ``_run`` checks it and is gone by the time the child is
        spawned.  The helper surfaces a plain ``FileNotFoundError``; ``_run``
        must re-classify it as :class:`WorktreeMissing` so callers still see a
        deleted worktree as the recoverable race it is.
        """
        doomed = tmp_path / 'doomed'
        doomed.mkdir()

        async def _vanish_then_fail(*args, **kwargs):
            shutil.rmtree(doomed)
            raise FileNotFoundError(2, 'No such file or directory')

        with (
            patch('orchestrator.git_ops.run_git', new=_vanish_then_fail),
            pytest.raises(WorktreeMissing) as exc,
        ):
            await _run(['git', 'status'], cwd=doomed)

        assert exc.value.path == doomed

    async def test_filenotfound_with_live_cwd_propagates_unchanged(
        self, tmp_path: Path,
    ) -> None:
        """A missing BINARY is a real bug, not a vanished worktree."""

        async def _boom(*args, **kwargs):
            raise FileNotFoundError(2, 'No such file or directory')

        with (
            patch('orchestrator.git_ops.run_git', new=_boom),
            pytest.raises(FileNotFoundError) as exc,
        ):
            await _run(['git', 'status'], cwd=tmp_path)

        assert not isinstance(exc.value, WorktreeMissing)

    async def test_a_long_running_script_cannot_delay_a_concurrent_git_call(
        self,
    ) -> None:
        """``_run`` opts OUT of the shared per-loop spawn bound.

        ``run_git``'s ``MAX_CONCURRENT_SPAWNS`` bound is sized for
        fused-memory's live-workflow fan-out (hundreds of short-lived git
        probes).  ``_run`` is the orchestrator's GENERAL subprocess runner:
        ``delivered_checks`` puts operator-supplied script checks through it
        and gathers them concurrently, ``merge_skew_tripwire`` runs its oracle
        through it, and it also runs every merge-lane and scheduler git call.
        If those shared one 8-slot queue, a handful of slow or abandoned
        scripts would head-of-line block the merge lane.

        Causal, not wall-clock: the fake children stay alive until an Event
        this test controls, so the git call can only have spawned by NOT
        having queued behind them.
        """
        released = asyncio.Event()
        spawned: list[str] = []

        class _Blocking:
            pid = -1
            returncode = 0

            def __init__(self, tag: str) -> None:
                self._tag = tag

            async def communicate(self, input: bytes | None = None):
                spawned.append(self._tag)
                await released.wait()
                return b'', b''

            def kill(self) -> None:
                return None

            async def wait(self) -> int:
                return 0

        async def _fake_spawn(*args: object, **kwargs: object) -> object:
            return _Blocking('git' if args and args[0] == 'git' else 'script')

        # Comfortably more scripts than the shared bound, so a bound that
        # applied here would certainly be saturated.
        script_count = MAX_CONCURRENT_SPAWNS * 2

        with patch.object(asyncio, 'create_subprocess_exec', _fake_spawn):
            scripts = [
                asyncio.create_task(_run(['sh', '-c', 'sleep forever']))
                for _ in range(script_count)
            ]
            git_call = asyncio.create_task(_run(['git', 'rev-parse', 'HEAD']))
            try:
                deadline = asyncio.get_running_loop().time() + 2.0
                while (
                    'git' not in spawned
                    and asyncio.get_running_loop().time() < deadline
                ):
                    await asyncio.sleep(0)

                assert spawned.count('script') == script_count, (
                    'script checks queued on a spawn bound _run must not have'
                )
                assert 'git' in spawned, (
                    'the git call never spawned: _run is queueing behind '
                    'long-running script children (it must pass bounded=False)'
                )
            finally:
                released.set()
                await asyncio.wait_for(
                    asyncio.gather(git_call, *scripts, return_exceptions=True),
                    timeout=5,
                )

class TestGitOpsHoldsNoSecondSpawnPrimitive:
    """Source-level guard against a REGROWN duplicate of the spawn primitive.

    A source scan rather than a behavioural assertion because the failure mode
    is additive: a future edit that reintroduces a second
    ``create_subprocess_exec`` into git_ops would leave every behavioural test
    in the sibling class green while the two copies silently drift apart.

    AST-based, not a substring scan: ``WorktreeMissing``'s docstring
    legitimately NAMES ``asyncio.create_subprocess_exec`` when explaining where
    the generic ``FileNotFoundError`` comes from, and prose should not be
    collateral damage of a guard aimed at calls.
    """

    def test_git_ops_makes_no_direct_create_subprocess_exec_call(self) -> None:
        source = Path(git_ops_module.__file__).read_text()
        tree = ast.parse(source)

        offenders = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'create_subprocess_exec'
        ]

        assert offenders == [], (
            f'git_ops calls create_subprocess_exec directly at line(s) {offenders}; '
            'it must delegate its spawn to shared.git_async instead of keeping a '
            'second copy of the primitive (INV-5 no-lockstep-duplication)'
        )

# task 3060: advance_main stands off from a FOREIGN project_root index.lock
# ---------------------------------------------------------------------------


_HOLDER_PID = 728_900
_HOLDER_COMMAND = 'git commit --only plans/x.md'
_LATER_READER_COMMAND = 'git cherry main abc123'
# A stand-off budget that still polls but costs no real wait.  The stale bar
# is max(budget, _INDEX_LOCK_STALE_FLOOR_S), so it changes no verdict.
_POLLED_BUDGET_S = 0.01


def _table_holding_one_git_process(
    tmp_path: Path, project_root: Path, *, command: str, started_at: float,
) -> Path:
    proc_root = empty_proc_table(tmp_path)
    add_git_process(
        proc_root, _HOLDER_PID, cwd=project_root, command=command, started_at=started_at,
    )
    return proc_root


async def _park_lock_reason(git_ops: GitOps, merge_commit: str) -> str:
    outcome = await _map_advance_failure(
        git_ops, 'park_lock_contended',
        task_id='t5229',
        merge_commit_fallback=merge_commit,
        halt=MagicMock(),
        unhalt=MagicMock(),
        cas_retries={},
    )
    return outcome.reason


class _MergedNotAdvanced(NamedTuple):
    """The two already-narrowed fields the stand-off tests need off a merge.

    ``MergeResult.merge_commit``/``merge_worktree`` are declared ``| None``,
    and pyright does NOT carry a helper's internal ``assert ... is not None``
    across the return boundary — every caller would see ``str | None`` again.
    Handing back this pair narrows once, in the helper, instead of making all
    six call sites re-assert.
    """

    merge_commit: str
    merge_worktree: Path


@pytest.mark.asyncio
class TestAdvanceMainIndexLockStandoff:
    """A concurrent `git commit --only <path>` in project_root holds
    `.git/index.lock` for the ENTIRE pre-commit hook run (this repo's hook
    runs pyright; CLAUDE.md instructs callers to pass `timeout: 300000`).

    Verified on git 2.43.0: with the lock held and a dirty tracked file,
    `git status --porcelain` and `git diff --name-only` both succeed (rc=0)
    while `git stash create` exits **rc=1 with EMPTY stdout AND stderr** — so
    advance_main's park detects WIP, fails to stash it, and returns
    `stash_failed`, which is in `_HALT_ADVANCE_RESULTS` and halts the WHOLE
    merge queue behind an L1 escalation. That is the recurring 2+/day halt.

    The fix stands off: wait (bounded by
    `git.merge_park_lock_grace_seconds`) for the foreign lock to clear, and
    if it is still held at the deadline return the new transient
    `park_lock_contended` code having touched NOTHING — no ref move, no tree
    write, no park, and the foreign lock left strictly alone.
    """

    @staticmethod
    async def _make_merge(
        git_ops: GitOps, branch: str, filename: str,
    ) -> _MergedNotAdvanced:
        """Create a mergeable commit on *branch* and merge it, returning its
        (merge_commit, merge_worktree) pair — merged, but not yet advanced."""
        worktree_info = await git_ops.create_worktree(branch)
        (worktree_info.path / filename).write_text('x = 1\n')
        await git_ops.commit(worktree_info.path, f'Add {filename}')
        merge_result = await git_ops.merge_to_main(worktree_info.path, branch)
        assert merge_result.success
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None
        return _MergedNotAdvanced(
            merge_result.merge_commit, merge_result.merge_worktree,
        )

    async def test_held_index_lock_returns_park_lock_contended_not_stash_failed(
        self, git_ops: GitOps,
    ):
        """The headline regression: a held foreign index.lock must produce the
        transient `park_lock_contended`, NOT the queue-halting `stash_failed`.

        No `_run` mocking — a REAL `.git/index.lock` file is created, exactly
        what a concurrent `git commit --only` leaves behind, so the real
        rc=1/empty-stderr `git stash create` failure is what the gate is
        protecting against.
        """
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        merge_result = await self._make_merge(
            git_ops, 'lock-standoff', 'lock_standoff.py',
        )

        # Dirty a TRACKED file so the park would be armed.
        dirty = '# dirty tracked edit racing a concurrent commit --only\n'
        (git_ops.project_root / 'README.md').write_text(dirty)

        # grace=0 == probe-only fail-fast. Direct attribute mutation is safe:
        # GitConfig declares no model_config, so it is neither frozen nor
        # validate_assignment.
        git_ops.config.merge_park_lock_grace_seconds = 0

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('')
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended', (
            'a foreign index.lock must be classified as transient contention, '
            f'never as the queue-halting stash_failed; got {result.result!r}'
        )

        # (2) main did NOT move — nothing landed.
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

        # (3) The dirty edit is untouched: advance_main did NOT run
        # `read-tree -u --reset`, which would have clobbered the concurrent
        # commit's staged/working state.
        assert (git_ops.project_root / 'README.md').read_text() == dirty

    async def test_foreign_lock_file_is_never_deleted(self, git_ops: GitOps):
        """We stand off; we never break another process's lock.

        Deleting a live `git commit --only`'s index.lock would corrupt the
        in-flight commit — the whole point of standing off is that when a
        foreign process owns the index, the only safe action is to touch
        nothing and come back later.
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-untouched', 'lock_untouched.py',
        )
        (git_ops.project_root / 'README.md').write_text('# dirty\n')
        git_ops.config.merge_park_lock_grace_seconds = 0

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('sentinel-contents')
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
            assert result.result == 'park_lock_contended'
            assert lock_path.exists(), (
                'advance_main must never delete a foreign index.lock'
            )
            assert lock_path.read_text() == 'sentinel-contents', (
                'the foreign lock file must be left byte-identical'
            )
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

    async def test_lock_clearing_during_grace_lets_the_merge_land(
        self, git_ops: GitOps,
    ):
        """The transient case must LAND, not merely be classified.

        Simulates the ordinary docs-direct-commit-on-main: the lock is held
        when advance_main starts and is released partway through, as the
        concurrent `git commit --only` finishes its pre-commit hook. Once
        clear, every downstream step must be byte-identical to today — the
        park/apply round-trip runs normally and the merge lands.

        Deliberately asserts NO elapsed-wall-clock bound: the contract is
        "waits until clear, then proceeds", not a latency figure.

        The release is triggered by OBSERVATION COUNT, not by a sleep. A
        pass-through spy on `_index_lock_state` unlinks the REAL lock file
        after the gate has observed it held twice, so the waiter is proven
        to have looped at least once and the test cannot flake on how long
        advance_main's preamble happens to take. Everything the spy reports
        is the real on-disk state; only the moment of the (real) unlink is
        made deterministic.
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-clears', 'lock_clears.py',
        )

        wip = '# WIP that must survive the stand-off\n'
        (git_ops.project_root / 'README.md').write_text(wip)

        git_ops.config.merge_park_lock_grace_seconds = 5

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('')

        original_state = git_ops._index_lock_state
        observations: list[bool] = []

        async def spy_index_lock_state():
            present, age = await original_state()
            observations.append(present)
            # Release on the 2nd held observation: the waiter has polled at
            # least once, so this genuinely exercises the wait loop.
            if present and sum(observations) >= 2:
                with contextlib.suppress(FileNotFoundError):
                    lock_path.unlink()
            return (present, age)

        try:
            with patch.object(
                git_ops, '_index_lock_state', side_effect=spy_index_lock_state,
            ):
                result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert sum(observations) >= 2, (
            'the gate must have observed the lock HELD and then polled again '
            f'— observations: {observations!r}'
        )

        # (1) It landed.
        assert result.result == 'advanced', (
            'once the foreign lock clears, the advance must proceed exactly '
            f'as it does today; got {result.result!r}'
        )

        # (2) main moved to the merge commit.
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_after.strip() == merge_result.merge_commit

        # (3) The park/apply round-trip ran normally — WIP is back.
        assert (git_ops.project_root / 'README.md').read_text() == wip

        # (4) The park ref was cleaned up.
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc != 0, f'expected {MERGE_PARK_REF} to be absent after advance'

    async def test_clean_tree_race_is_gated_too(self, git_ops: GitOps):
        """The stand-off must key on `is_on_main`, NOT on `dirty_tracked`.

        With a CLEAN project_root tree the code skips the park entirely,
        advances the ref, and then syncs the working tree with
        `git read-tree -u --reset HEAD`. That sync's failure is only LOGGED
        while the outcome still reports 'advanced' — so under a foreign lock
        main LANDS with a stale project_root tree, and the NEXT advance then
        reads the whole old-main→new-main delta as "dirty" WIP, cascading
        into wip_overlap/park damage.

        A gate placed inside `if dirty_tracked:` would leave that hole wide
        open, because no park is attempted on this path at all.
        """
        _, main_before, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )

        merge_result = await self._make_merge(
            git_ops, 'clean-tree-race', 'clean_tree_race.py',
        )

        # Deliberately leave project_root free of TRACKED modifications, so
        # advance_main's `dirty_tracked` set is empty and no park is ever
        # attempted. (An untracked-only `?? .worktrees/` entry is expected
        # here and deliberately does NOT arm the park — untracked entries
        # survive read-tree without conflict.)
        _, unstaged, _ = await _run(
            ['git', 'diff', '--name-only'], cwd=git_ops.project_root,
        )
        _, staged, _ = await _run(
            ['git', 'diff', '--name-only', '--cached'], cwd=git_ops.project_root,
        )
        assert unstaged.strip() == '' and staged.strip() == '', (
            'this test requires NO tracked modifications in project_root; got '
            f'unstaged={unstaged!r} staged={staged!r}'
        )

        git_ops.config.merge_park_lock_grace_seconds = 0

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('')
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended', (
            'a foreign index lock must gate the CLEAN-tree path too — the '
            'post-advance read-tree sync writes project_root just as the '
            f'park does; got {result.result!r}'
        )

        # main must NOT have moved: landing it here is precisely the silent
        # stale-tree failure described above.
        _, main_after, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert main_before.strip() == main_after.strip()

    async def test_lock_appearing_after_the_gate_is_still_transient(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """TOCTOU: a lock that appears BETWEEN the gate and `git stash create`
        must still be classified as transient, not halt the queue.

        The gate is a probe, so the window it cannot cover is the one where a
        concurrent `git commit --only` starts right after the probe. The park
        itself must therefore re-probe on failure and raise
        MergeParkLockContentionError rather than the generic MergeParkError.
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-toctou', 'lock_toctou.py',
        )
        (git_ops.project_root / 'README.md').write_text('# dirty during toctou\n')
        git_ops.config.merge_park_lock_grace_seconds = 0
        git_ops.proc_root = empty_proc_table(tmp_path)

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        original_run = _run

        async def mock_run(cmd, cwd=None, **kwargs):
            if cmd[:3] == ['git', 'stash', 'create']:
                # The concurrent `git commit --only` grabs the index right
                # after the gate probed it clear. Reproduce git 2.43's real
                # signature: rc=1 with EMPTY stdout AND stderr.
                lock_path.write_text('')
                return (1, '', '')
            return await original_run(cmd, cwd=cwd, **kwargs)

        try:
            with patch('orchestrator.git_ops._run', side_effect=mock_run):
                result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended', (
            'a lock appearing inside the TOCTOU window must still be '
            f'transient, never a queue halt; got {result.result!r}'
        )
        scan = git_ops._last_park_lock_info.get('holder_scan')
        assert scan == GitProcessScan((), confirmed=True), (
            f'the mid-park side channel must carry its own holder scan; got {scan!r}'
        )
        reason = await _park_lock_reason(git_ops, merge_result.merge_commit)
        assert 'rm -f' not in reason, (
            f'a lock watched appearing is young, never a crashed leftover; got {reason!r}'
        )

    async def test_park_raises_lock_contention_error_when_lock_present(
        self, git_ops: GitOps,
    ):
        """_park_wip_on_private_ref itself raises the subclass, so the
        classification lives at the source rather than being re-derived by
        every caller."""
        (git_ops.project_root / 'README.md').write_text('# dirty for park\n')

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        original_run = _run

        async def mock_run(cmd, cwd=None, **kwargs):
            if cmd[:3] == ['git', 'stash', 'create']:
                lock_path.write_text('')
                return (1, '', '')
            return await original_run(cmd, cwd=cwd, **kwargs)

        try:
            with (
                patch('orchestrator.git_ops._run', side_effect=mock_run),
                pytest.raises(MergeParkLockContentionError),
            ):
                await git_ops._park_wip_on_private_ref('lbl')
        finally:
            if lock_path.exists():
                lock_path.unlink()

        # It must remain a MergeParkError subclass so any existing
        # `except MergeParkError` handler still catches it.
        assert issubclass(MergeParkLockContentionError, MergeParkError)

    async def test_read_tree_failure_under_a_lock_is_NOT_transient(
        self, git_ops: GitOps,
    ):
        """A read-tree failure must halt loudly even with a lock present.

        read-tree runs AFTER `update-ref` has already created
        MERGE_PARK_REF.  Classifying it as transient lock contention would
        return a per-task 'park_lock_contended' that neither deletes the ref
        nor applies it, leaving MERGE_PARK_REF dangling — and the NEXT
        advance's single-flight guard would raise MergeParkContentionError
        -> 'stash_failed', halting the WHOLE queue.  That converts a
        transient race into a guaranteed later halt, so this site keeps the
        generic MergeParkError (WIP safe on the ref, recovered this cycle).
        """
        (git_ops.project_root / 'README.md').write_text('# dirty for read-tree\n')

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        original_run = _run

        async def mock_run(cmd, cwd=None, **kwargs):
            if cmd[:3] == ['git', 'read-tree', '-u']:
                # A foreign `git commit --only` grabs the index between the
                # successful update-ref and the tree clean.
                lock_path.write_text('')
                return (1, '', '')
            return await original_run(cmd, cwd=cwd, **kwargs)

        try:
            with (
                patch('orchestrator.git_ops._run', side_effect=mock_run),
                pytest.raises(MergeParkError) as excinfo,
            ):
                await git_ops._park_wip_on_private_ref('lbl')
        finally:
            if lock_path.exists():
                lock_path.unlink()

        assert not isinstance(excinfo.value, MergeParkLockContentionError), (
            'the post-update-ref read-tree failure must NOT be classified as '
            'transient lock contention — that leaves MERGE_PARK_REF dangling '
            f'and halts the queue on the NEXT advance; got {excinfo.value!r}'
        )

        # The WIP really is preserved on the ref, which is what justifies
        # halting loudly here rather than pretending nothing happened.
        rc, sha, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )
        assert rc == 0 and sha.strip(), (
            'MERGE_PARK_REF must still hold the parked WIP after a read-tree '
            'failure, so the halt is recoverable'
        )
        await _run(
            ['git', 'update-ref', '-d', MERGE_PARK_REF],
            cwd=git_ops.project_root,
        )

    async def test_stash_failure_without_a_lock_still_halts(self, git_ops: GitOps):
        """NON-REGRESSION: a genuine park failure with NO index.lock present
        keeps its existing loud queue-halt semantics.

        The fix must narrow `stash_failed` to exactly the shared-hygiene
        fault it was meant to report — not weaken it.
        """
        merge_result = await self._make_merge(
            git_ops, 'stash-fail-nolock', 'stash_fail_nolock.py',
        )
        (git_ops.project_root / 'README.md').write_text('# dirty tracked edit\n')

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        assert not lock_path.exists(), 'this test requires NO index.lock present'

        original_run = _run

        async def mock_run(cmd, cwd=None, **kwargs):
            if cmd[:3] == ['git', 'stash', 'create']:
                return (1, '', 'fatal: cannot stash changes')
            return await original_run(cmd, cwd=cwd, **kwargs)

        with patch('orchestrator.git_ops._run', side_effect=mock_run):
            result = await git_ops.advance_main(merge_result.merge_commit)

        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'stash_failed', (
            'a park failure with no lock present must keep halting the queue; '
            f'got {result.result!r}'
        )
        assert git_ops._last_stash_dirty_files == ['README.md'], (
            'the stash_failed escalation must still name the dirty tracked '
            f'file(s); got {getattr(git_ops, "_last_stash_dirty_files", "<unset>")!r}'
        )

    async def test_side_channel_carries_the_age_seen_BEFORE_the_standoff(
        self, git_ops: GitOps,
    ):
        """The side channel must report the age observed at the FIRST probe.

        `_await_index_lock_clear` probes the lock once before waiting — the
        only observation that predates the stand-off — and today DISCARDS it,
        so the gate re-probes afterwards and reports
        `age_seconds == initial_age + waited + epsilon`.  With grace=300 a
        live `git commit --only` that started 2s before the advance reports
        302s, and an hour-old crashed-git leftover reports 3900s: both exceed
        `waited`, so a downstream staleness test keyed on the post-wait age
        cannot discriminate them at all.  Only an age measured BEFORE the wait
        carries the information.

        LIVE-COMMIT SHAPE: a lock created moments ago, whose holder simply
        outlives the grace.  Its reported age must exclude the stand-off.
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-initial-age', 'lock_initial_age.py',
        )
        (git_ops.project_root / 'README.md').write_text('# dirty for initial age\n')

        # A short-but-real grace so the stand-off genuinely runs and the two
        # probes are separated by a measurable interval.
        git_ops.config.merge_park_lock_grace_seconds = 1.5

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('')  # freshly created => initial age ~0
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'

        info = git_ops._last_park_lock_info
        assert 'initial_age_seconds' in info, (
            'the pre-wait observation must reach the side channel; got keys '
            f'{sorted(info)!r}'
        )
        # Deliberately NOT an absolute bound on `initial_age_seconds`.  The
        # first probe sits behind advance_main's whole preamble (merge-base,
        # rev-parse, unmerged-state and symbolic-ref subprocesses), so on a
        # loaded box — 16 xdist workers — a lock created "moments ago" can
        # legitimately read >1s old at that probe.  Bounding it by a constant
        # measures the preamble, not the behaviour, and flakes.
        #
        # The load-independent fact: `age_seconds` and `initial_age_seconds`
        # come from the SAME `time.time() - mtime` expression over the SAME
        # (never rewritten) mtime, so their difference is exactly the interval
        # between the two probes — and the entire stand-off lies inside it.
        # The bug this pins (re-probing AFTER the wait and calling the result
        # "initial") collapses that difference to ~0, whatever the load.  The
        # epsilon absorbs time.time()/time.monotonic() source skew only.
        assert (
            info['age_seconds'] - info['initial_age_seconds']
            >= info['waited_seconds'] - 0.05
        ), (
            'the first-probe age must predate the stand-off, so the post-wait '
            're-probe must be older by at least the wait; got '
            f'initial={info["initial_age_seconds"]!r} '
            f'age={info["age_seconds"]!r} '
            f'waited={info["waited_seconds"]!r}'
        )
        assert info['grace_seconds'] == 1.5, (
            'the grace actually applied must travel in the side channel so '
            'the mapper stays a pure function of it; got '
            f'{info.get("grace_seconds", "<unset>")!r}'
        )

    async def test_side_channel_reports_a_crashed_leftover_as_old(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """CRASHED-LEFTOVER SHAPE: a lock already ancient at the first probe,
        and a complete holder scan that found no git process.

        This is the ONLY shape for which destructive `rm -f` recovery advice
        is defensible, so the side channel must make it distinguishable from
        the live-commit shape above.  grace=0 (probe-only fail-fast) keeps the
        test from sleeping.  The process table is an empty one, the proof of
        no holder: whether the host's /proc yields a CONFIRMED scan depends on
        every other process on it (see test_index_lock_liveness.py).
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-stale-age', 'lock_stale_age.py',
        )
        (git_ops.project_root / 'README.md').write_text('# dirty for stale age\n')

        git_ops.config.merge_park_lock_grace_seconds = 0
        git_ops.proc_root = empty_proc_table(tmp_path)

        lock_path = index_lock_written_ago(git_ops.project_root, 1000)
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'

        info = git_ops._last_park_lock_info
        assert info['initial_age_seconds'] >= 900, (
            'a backdated lock must be reported as OLD at the first probe; got '
            f'{info.get("initial_age_seconds", "<unset>")!r}'
        )
        assert info['grace_seconds'] == 0, (
            'grace=0 must travel through as-is — the fail-fast off-switch is '
            'still a real, comparable grace downstream; got '
            f'{info.get("grace_seconds", "<unset>")!r}'
        )
        assert info.get('holder_scan') == GitProcessScan((), confirmed=True), (
            'the side channel must carry the holder scan that proves no git '
            f'process holds the lock; got {info.get("holder_scan", "<unset>")!r}'
        )

    async def test_a_live_commit_in_its_hook_is_named_not_called_a_leftover(
        self, git_ops: GitOps,
    ):
        """THE REIFY INCIDENT (task 5229), end to end through the reason.

        A healthy `git commit --only` in its pre-commit hook holds the index
        lock with no fd on it, its git process alive in project_root.  The
        lock is NOT backdated: a real commit's git starts before it writes
        the lock, and backdating fakes the opposite.  The hour-old shape is
        pinned on a constructed process table below.
        """
        merge_result = await self._make_merge(
            git_ops, 'lock-live-holder', 'lock_live_holder.py',
        )
        (git_ops.project_root / 'README.md').write_text('# a commit in its hook\n')
        git_ops.config.merge_park_lock_grace_seconds = 0
        try:
            with commit_blocked_in_pre_commit_hook(git_ops.project_root, 'README.md') as git_pid:
                result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'
        scan = git_ops._last_park_lock_info.get('holder_scan')
        assert isinstance(scan, GitProcessScan), (
            f'the side channel must carry a holder scan; got {scan!r}'
        )
        assert git_pid in {process.pid for process in scan.processes}

        reason = await _park_lock_reason(git_ops, merge_result.merge_commit)
        assert f'pid {git_pid}' in reason
        assert '--only README.md' in reason
        assert 'rm -f' not in reason, (
            f'a lock a live commit holds must never be offered removal; got {reason!r}'
        )

    async def test_an_old_lock_with_a_live_holder_is_still_waited_on(
        self, git_ops: GitOps, tmp_path: Path, caplog,
    ):
        """Age past the floor no longer skips the stand-off when a live git
        holds the lock: the reify commit finished minutes after the deferral.

        `waited > 0.0` is load-independent: the short-circuit returns exactly
        0.0, and the poll loop runs to its own monotonic deadline.
        """
        from orchestrator.git_ops import _INDEX_LOCK_STALE_FLOOR_S

        lock_path = index_lock_written_ago(
            git_ops.project_root, _INDEX_LOCK_STALE_FLOOR_S + 1000,
        )
        git_ops.proc_root = _table_holding_one_git_process(
            tmp_path, git_ops.project_root,
            command=_HOLDER_COMMAND, started_at=lock_path.stat().st_mtime - 60,
        )
        try:
            with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
                standoff = await git_ops._await_index_lock_clear(
                    timeout_s=_POLLED_BUDGET_S, context='live-holder-old-lock',
                )
        finally:
            lock_path.unlink()

        assert standoff.cleared is False
        assert standoff.initial_age_s > _INDEX_LOCK_STALE_FLOOR_S
        assert standoff.waited_s > 0.0, (
            f'a lock a live git process holds must be waited on; got waited={standoff.waited_s!r}'
        )
        assert any(f'pid {_HOLDER_PID}' in record.getMessage() for record in caplog.records), (
            'the stand-off warning must name the live holder; got '
            f'{[record.getMessage() for record in caplog.records]!r}'
        )

    async def test_an_hour_old_lock_whose_holder_predates_it_is_named_not_called_a_leftover(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """THE REIFY SHAPE with an OLD lock: a commit 55 minutes into its
        pre-commit hook.  Its git started before it wrote the lock, so the
        lock's age, however great, never earns `rm -f`."""
        merge_result = await self._make_merge(
            git_ops, 'lock-old-holder', 'lock_old_holder.py',
        )
        git_ops.config.merge_park_lock_grace_seconds = 0
        lock_path = index_lock_written_ago(git_ops.project_root, REIFY_LOCK_AGE_S)
        git_ops.proc_root = _table_holding_one_git_process(
            tmp_path, git_ops.project_root,
            command=_HOLDER_COMMAND, started_at=lock_path.stat().st_mtime - 60,
        )
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'
        reason = await _park_lock_reason(git_ops, merge_result.merge_commit)
        assert f'pid {_HOLDER_PID}' in reason
        assert _HOLDER_COMMAND in reason
        assert 'rm -f' not in reason, (
            f'a lock whose holder predates it must never be offered removal; got {reason!r}'
        )

    async def test_a_git_process_started_after_an_old_lock_does_not_mask_a_crashed_leftover(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """The merge worker's own read-only `git cherry` / `git log` children
        sit in project_root about half the time.  One that started after the
        lock was written cannot have created it, so an hour-old lock nobody
        else holds is still a crashed leftover."""
        merge_result = await self._make_merge(
            git_ops, 'lock-later-reader', 'lock_later_reader.py',
        )
        git_ops.config.merge_park_lock_grace_seconds = 0
        lock_path = index_lock_written_ago(git_ops.project_root, REIFY_LOCK_AGE_S)
        git_ops.proc_root = _table_holding_one_git_process(
            tmp_path, git_ops.project_root,
            command=_LATER_READER_COMMAND, started_at=time.time(),
        )
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'
        assert git_ops._last_park_lock_info['holder_scan'] == GitProcessScan(
            (), confirmed=True,
        )
        reason = await _park_lock_reason(git_ops, merge_result.merge_commit)
        assert f'rm -f {lock_path}' in reason, (
            f'a crashed leftover must still get its recovery advice; got {reason!r}'
        )
        assert 'git cherry' not in reason

    async def test_a_git_process_started_after_an_old_lock_does_not_cost_the_standoff(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        lock_path = index_lock_written_ago(git_ops.project_root, REIFY_LOCK_AGE_S)
        git_ops.proc_root = _table_holding_one_git_process(
            tmp_path, git_ops.project_root,
            command=_LATER_READER_COMMAND, started_at=time.time(),
        )
        try:
            standoff = await git_ops._await_index_lock_clear(
                timeout_s=1.0, context='later-reader-old-lock',
            )
        finally:
            lock_path.unlink()

        assert standoff.cleared is False
        assert standoff.waited_s == 0.0, (
            'a git process that started after the lock must not turn a crashed '
            f'leftover into a stand-off; got waited={standoff.waited_s!r}'
        )

    async def test_a_skipped_standoff_reports_the_scan_it_decided_on(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        from orchestrator.git_ops import _INDEX_LOCK_STALE_FLOOR_S

        git_ops.proc_root = empty_proc_table(tmp_path)
        lock_path = index_lock_written_ago(
            git_ops.project_root, _INDEX_LOCK_STALE_FLOOR_S + 1000,
        )
        try:
            result = await git_ops._await_index_lock_clear(
                timeout_s=1.0, context='skipped-standoff-scan',
            )
        finally:
            lock_path.unlink()

        assert result.cleared is False
        assert result.waited_s == 0.0
        assert result.holder_scan == GitProcessScan((), confirmed=True)

    async def test_a_timed_out_standoff_reports_a_scan_taken_at_its_deadline(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        from orchestrator.git_ops import _INDEX_LOCK_STALE_FLOOR_S

        lock_path = index_lock_written_ago(
            git_ops.project_root, _INDEX_LOCK_STALE_FLOOR_S + 1000,
        )
        git_ops.proc_root = _table_holding_one_git_process(
            tmp_path, git_ops.project_root,
            command=_HOLDER_COMMAND, started_at=lock_path.stat().st_mtime - 60,
        )
        try:
            timed_out = await git_ops._await_index_lock_clear(
                timeout_s=_POLLED_BUDGET_S, context='timed-out-standoff-scan',
            )
        finally:
            lock_path.unlink()
        unheld = await git_ops._await_index_lock_clear(
            timeout_s=1.0, context='no-lock-standoff-scan',
        )

        assert timed_out.cleared is False
        assert timed_out.waited_s > 0.0
        assert timed_out.holder_scan is not None
        assert [process.pid for process in timed_out.holder_scan.processes] == [_HOLDER_PID]
        assert unheld.cleared is True
        assert unheld.holder_scan is None

    async def test_a_short_circuited_deferral_keeps_the_rm_f_advice_when_a_git_process_appears_later(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """The stand-off and the reason must judge the SAME scan.  A git
        process that shows up after the scan that skipped the wait would
        otherwise pair "waited 0s" with "wait for that process to exit"."""
        merge_result = await self._make_merge(
            git_ops, 'lock-one-scan', 'lock_one_scan.py',
        )
        git_ops.config.merge_park_lock_grace_seconds = 0
        git_ops.proc_root = empty_proc_table(tmp_path)
        lock_path = index_lock_written_ago(git_ops.project_root, REIFY_LOCK_AGE_S)
        late_arrival = GitProcessScan(
            (GitProcess(4_000_000, _LATER_READER_COMMAND),), confirmed=True,
        )
        scans_taken: list[Path] = []

        def first_scan_real_then_a_late_arrival(
            lock: Path, work_tree: Path, *, proc_root: Path,
        ) -> GitProcessScan:
            scans_taken.append(lock)
            if len(scans_taken) > 1:
                return late_arrival
            return scan_index_lock_holders(lock, work_tree, proc_root=proc_root)

        git_ops.holder_scanner = first_scan_real_then_a_late_arrival
        try:
            result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        assert result.result == 'park_lock_contended'
        info = git_ops._last_park_lock_info
        assert info['waited_seconds'] == 0.0
        assert info['holder_scan'] == GitProcessScan((), confirmed=True)
        reason = await _park_lock_reason(git_ops, merge_result.merge_commit)
        assert f'rm -f {lock_path}' in reason, (
            f'the reason must come from the scan that skipped the wait; got {reason!r}'
        )
        assert '4000000' not in reason

    async def test_an_old_lock_with_an_unconfirmed_scan_is_still_waited_on(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """Unknown is never "none": a scan that could not enumerate the
        process table cannot prove the holder dead, so the wait still runs."""
        from orchestrator.git_ops import _INDEX_LOCK_STALE_FLOOR_S

        git_ops.proc_root = tmp_path / 'no-proc-mounted'
        lock_path = index_lock_written_ago(
            git_ops.project_root, _INDEX_LOCK_STALE_FLOOR_S + 1000,
        )
        try:
            standoff = await git_ops._await_index_lock_clear(
                timeout_s=_POLLED_BUDGET_S, context='unconfirmed-scan-old-lock',
            )
        finally:
            lock_path.unlink()

        assert standoff.cleared is False
        assert standoff.waited_s > 0.0, (
            f'an unconfirmed scan must not skip the stand-off; got waited={standoff.waited_s!r}'
        )

    async def test_post_advance_sync_failure_under_a_lock_is_retried(
        self, git_ops: GitOps,
    ):
        """The RESIDUAL TOCTOU window at the post-advance tree sync.

        The pre-snapshot gate is a PROBE, so a foreign `git commit --only`
        can still grab the index between it and the post-advance
        `read-tree -u --reset HEAD` — and on the CLEAN-tree path there is no
        park, hence no mid-park re-probe to catch it.  Left alone that is the
        exact silent failure the gate exists to prevent: the sync's failure is
        only LOGGED while the outcome still reports 'advanced', so main lands
        with a stale project_root tree and the NEXT advance reads the whole
        old-main->new-main delta as "dirty" WIP.

        Returning 'park_lock_contended' here would be a LIE (update-ref has
        already run), so the contract is a bounded stand-off and a RETRY of
        the sync in place.
        """
        merge_result = await self._make_merge(
            git_ops, 'sync-retry', 'sync_retry.py',
        )
        synced_file = git_ops.project_root / 'sync_retry.py'
        assert not synced_file.exists(), (
            'the merge commit is not in project_root\'s tree until the '
            'post-advance sync runs — that is what this test measures'
        )

        git_ops.config.merge_park_lock_grace_seconds = 5

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        original_run = _run
        read_tree_calls: list[int] = []

        async def mock_run(cmd, cwd=None, **kwargs):
            if cmd[:3] == ['git', 'read-tree', '-u'] and cwd == git_ops.project_root:
                read_tree_calls.append(1)
                if len(read_tree_calls) == 1:
                    # A foreign `git commit --only` grabbed the index in the
                    # window the gate cannot cover. git 2.43's real signature:
                    # rc=1 with EMPTY stdout AND stderr.
                    lock_path.write_text('')
                    return (1, '', '')
            return await original_run(cmd, cwd=cwd, **kwargs)

        original_state = git_ops._index_lock_state
        held_observations: list[bool] = []

        async def spy_index_lock_state():
            present, age = await original_state()
            held_observations.append(present)
            # Release once the stand-off has actually observed it held, so the
            # retry is reached without the test depending on wall-clock.
            if present:
                with contextlib.suppress(FileNotFoundError):
                    lock_path.unlink()
            return (present, age)

        try:
            with (
                patch('orchestrator.git_ops._run', side_effect=mock_run),
                patch.object(
                    git_ops, '_index_lock_state',
                    side_effect=spy_index_lock_state,
                ),
            ):
                result = await git_ops.advance_main(merge_result.merge_commit)
        finally:
            if lock_path.exists():
                lock_path.unlink()
            await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)

        # (1) main landed — this site must NOT claim transient contention.
        assert result.result == 'advanced', (
            'update-ref already ran, so the outcome must stay \'advanced\'; '
            f'got {result.result!r}'
        )

        # (2) The sync was RETRIED, not merely logged and abandoned.
        assert len(read_tree_calls) >= 2, (
            'a read-tree failure with a foreign lock held must be retried '
            f'after standing off; got {len(read_tree_calls)} call(s)'
        )
        assert any(held_observations), (
            'the retry path must have observed the foreign lock held; got '
            f'{held_observations!r}'
        )

        # (3) The tree really is in sync with the new HEAD — the whole point.
        assert synced_file.exists(), (
            'project_root\'s working tree must match the advanced HEAD, or '
            'the NEXT advance reads the delta as dirty WIP'
        )

    async def test_already_stale_lock_skips_the_standoff(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """A crashed-git leftover must not cost the queue the whole grace.

        A crashed leftover is a PRE-wait age past
        `max(grace, _INDEX_LOCK_STALE_FLOOR_S)` AND a complete holder scan
        that found no git process (here, an empty process table).  Waiting
        cannot change that verdict, so waiting only burns the full grace in
        the SERIALIZED merge worker for EVERY queued task until an operator
        clears the file — a slow-motion version of the stall this gate exists
        to remove.

        Asserted by PROBE COUNT, not elapsed time: a short-circuit takes the
        single pre-wait probe and nothing more.
        """
        from orchestrator.git_ops import _INDEX_LOCK_STALE_FLOOR_S

        git_ops.proc_root = empty_proc_table(tmp_path)
        lock_path = index_lock_written_ago(
            git_ops.project_root, _INDEX_LOCK_STALE_FLOOR_S + 1000,
        )

        original_state = git_ops._index_lock_state
        probes: list[bool] = []

        async def counting_state():
            present, age = await original_state()
            probes.append(present)
            return (present, age)

        try:
            with patch.object(
                git_ops, '_index_lock_state', side_effect=counting_state,
            ):
                standoff = (
                    await git_ops._await_index_lock_clear(
                        timeout_s=60.0, context='stale-shortcircuit',
                    )
                )
        finally:
            lock_path.unlink()

        assert standoff.cleared is False
        assert standoff.waited_s == 0.0, (
            'an already-stale lock must not be waited on at all; got '
            f'waited={standoff.waited_s!r}'
        )
        assert standoff.initial_age_s > _INDEX_LOCK_STALE_FLOOR_S
        assert len(probes) == 1, (
            'the short-circuit must take exactly the pre-wait probe — more '
            f'probes mean the poll loop ran anyway; got {probes!r}'
        )

    async def test_a_young_lock_is_still_waited_on(
        self, git_ops: GitOps, tmp_path: Path,
    ):
        """The stale short-circuit must not over-fire.

        The ordinary docs-direct-commit-on-main window is a YOUNG lock, and
        that is precisely the case the stand-off exists for — it must still
        get its full budget.  Contrast the test above.

        The scan is complete and empty and the lock is older than the grace,
        so the staleness floor alone withholds the short-circuit.
        """
        git_ops.proc_root = empty_proc_table(tmp_path)
        lock_path = index_lock_written_ago(git_ops.project_root, 10.0)

        original_state = git_ops._index_lock_state
        probes: list[bool] = []

        async def counting_state():
            present, age = await original_state()
            probes.append(present)
            return (present, age)

        try:
            with patch.object(
                git_ops, '_index_lock_state', side_effect=counting_state,
            ):
                standoff = (
                    await git_ops._await_index_lock_clear(
                        timeout_s=_POLLED_BUDGET_S, context='young-lock',
                    )
                )
        finally:
            lock_path.unlink()

        assert standoff.cleared is False
        assert len(probes) >= 2, (
            'a young lock must be POLLED, not short-circuited — the whole '
            f'point of the stand-off; got {probes!r}'
        )

    async def test_index_lock_path_resolves_a_dot_git_FILE_layout(
        self, git_ops: GitOps,
    ):
        """`_index_lock_path`'s fallback branch — the only one that forks.

        A linked worktree (and a submodule) has a `.git` FILE, not a
        directory, so the `<project_root>/.git/index.lock` fast path is wrong
        there: the real lock lives in the LINKED git-dir
        (`<main-git-dir>/worktrees/<name>/index.lock`).  A wrong answer here
        degrades silently to "no lock detected", i.e. straight back to the
        halting behaviour this task removes — so the branch that resolves it
        via `rev-parse --absolute-git-dir` needs its own pin.
        """
        worktree_info = await git_ops.create_worktree('dot-git-file-layout')
        wt_path = worktree_info.path
        try:
            assert (wt_path / '.git').is_file(), (
                'this test requires the .git-FILE layout a linked worktree '
                'produces; got a directory'
            )

            linked = GitOps(git_ops.config, wt_path)
            resolved = await linked._index_lock_path()

            # (1) The fast path was NOT taken — that is the bug being pinned.
            assert resolved != wt_path / '.git' / 'index.lock', (
                'a .git FILE is not a directory to hang index.lock off; got '
                f'{resolved}'
            )
            # (2) It is the linked git-dir git itself reports.
            _, abs_git_dir, _ = await _run(
                ['git', 'rev-parse', '--absolute-git-dir'], cwd=wt_path,
            )
            assert resolved == Path(abs_git_dir.strip()) / 'index.lock'
            assert 'worktrees' in resolved.parts, (
                f'expected a linked-worktree git-dir; got {resolved}'
            )
            assert resolved.parent.is_dir()

            # (3) End-to-end: a lock written THERE is actually detected.
            assert await linked._index_lock_state() == (False, 0.0)
            resolved.write_text('')
            try:
                present, age = await linked._index_lock_state()
                assert present is True, (
                    'a lock in the linked git-dir must be detected, or the '
                    'stand-off silently degrades to today\'s halt'
                )
                assert age >= 0.0
            finally:
                resolved.unlink()

            # (4) Memoised — the git-dir cannot move under a live GitOps.
            assert await linked._index_lock_path() == resolved
        finally:
            await git_ops.cleanup_worktree(wt_path, 'dot-git-file-layout')

    async def test_standoff_deadline_is_monotonic_and_re_announces(
        self, git_ops: GitOps, caplog,
    ):
        """The stand-off's budget is monotonic, and a long wait is LOUD.

        Two behaviours with no wall-clock cost, pinned with a fake clock:

        (a) The deadline keys on `time.monotonic()`, so a wall-clock
            adjustment mid-wait can neither extend nor truncate the budget.
            The fake wall clock below jumps an HOUR BACKWARD on every poll;
            a `time.time()`-keyed deadline would never expire.
        (b) A wait that outlives `_INDEX_LOCK_WARN_INTERVAL_S` re-announces
            itself, so a stand-off is never a silent stall.
        """
        from orchestrator.git_ops import (
            _INDEX_LOCK_POLL_INTERVAL_S,
            _INDEX_LOCK_WARN_INTERVAL_S,
        )

        lock_path = git_ops.project_root / '.git' / 'index.lock'
        lock_path.write_text('')
        # Warm the git-dir memo BEFORE the clock is faked, so the wait itself
        # touches nothing but `stat` and the (faked) clock.
        await git_ops._index_lock_path()

        budget = 3 * _INDEX_LOCK_WARN_INTERVAL_S

        class _FakeClock:
            """Monotonic under our control; wall clock deliberately hostile."""

            def __init__(self) -> None:
                self.mono = 1_000.0
                self.wall = time.time()

            def monotonic(self) -> float:
                return self.mono

            def time(self) -> float:
                return self.wall

        clock = _FakeClock()

        async def fake_sleep(secs):
            clock.mono += max(0.0, secs)
            clock.wall -= 3600.0  # hostile wall-clock adjustment

        class _FakeAsyncio:
            def __init__(self, sleep) -> None:
                self.sleep = sleep
                self.to_thread = asyncio.to_thread

        try:
            with (
                caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
                patch('orchestrator.git_ops.time', clock),
                patch('orchestrator.git_ops.asyncio', _FakeAsyncio(fake_sleep)),
            ):
                standoff = (
                    await git_ops._await_index_lock_clear(
                        timeout_s=budget, context='fake-clock',
                    )
                )
        finally:
            lock_path.unlink()

        # (a) It gave up at its own monotonic deadline, despite the wall clock
        # running backwards by an hour per poll.
        assert standoff.cleared is False
        assert standoff.waited_s == pytest.approx(budget, abs=_INDEX_LOCK_POLL_INTERVAL_S), (
            'the budget must be measured on the MONOTONIC clock; got '
            f'waited={standoff.waited_s!r} for a {budget}s budget'
        )

        # (b) The wait re-announced itself rather than stalling silently.
        still_waiting = [
            r for r in caplog.records if 'Still waiting' in r.message
        ]
        assert len(still_waiting) >= 2, (
            'a wait spanning several warn intervals must re-announce itself; '
            f'got {[r.message for r in caplog.records]!r}'
        )


class TestIndexLockStandOffInvariant:
    """A stand-off carries the holder scan its reason is rendered from exactly
    when the lock was not cleared."""

    def test_a_held_lock_without_a_scan_is_refused(self):
        with pytest.raises(ValueError, match=r'(?s)cleared=False.*holder_scan=None'):
            IndexLockStandOff(
                cleared=False, waited_s=1.0, initial_age_s=12.0, holder_scan=None,
            )

    def test_a_cleared_lock_with_a_scan_is_refused(self):
        with pytest.raises(ValueError, match=r'(?s)cleared=True.*GitProcessScan'):
            IndexLockStandOff(
                cleared=True, waited_s=0.0, initial_age_s=0.0,
                holder_scan=GitProcessScan((), confirmed=True),
            )


@pytest.mark.asyncio
class TestIsAncestorChecked:
    """The ancestry read tells a git error (None) from a plain no (False)."""

    @staticmethod
    async def _first_and_diverged(repo: Path) -> tuple[str, str, str]:
        (repo / 'first.txt').write_text('first\n')
        first = await _commit_all(repo, 'first')
        (repo / 'second.txt').write_text('second\n')
        second = await _commit_all(repo, 'second')
        rc, _, err = await _run(['git', 'checkout', '-b', 'side', first], cwd=repo)
        assert rc == 0, err
        (repo / 'side.txt').write_text('side\n')
        side = await _commit_all(repo, 'side')
        return first, second, side

    async def test_an_ancestor_is_true(self, git_ops: GitOps, git_repo: Path):
        first, second, _ = await self._first_and_diverged(git_repo)
        assert await git_ops.is_ancestor_checked(first, second) is True
        assert await git_ops.is_ancestor(first, second) is True

    async def test_a_non_ancestor_is_false(self, git_ops: GitOps, git_repo: Path):
        _, second, side = await self._first_and_diverged(git_repo)
        assert await git_ops.is_ancestor_checked(side, second) is False
        assert await git_ops.is_ancestor(side, second) is False

    async def test_an_unknown_sha_is_none_and_not_an_ancestor(
        self, git_ops: GitOps, git_repo: Path,
    ):
        first, _, _ = await self._first_and_diverged(git_repo)
        unknown = '0123456789abcdef0123456789abcdef01234567'
        assert await git_ops.is_ancestor_checked(unknown, first) is None
        assert await git_ops.is_ancestor_checked(first, unknown) is None
        assert await git_ops.is_ancestor(unknown, first) is False
