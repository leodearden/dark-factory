"""Tests for GitOps.ephemeral_worktree() — task θ (verify-plan PRD).

GitOps.ephemeral_worktree(kind, sha) is the single extraction point for the
two main-tip probes' (verify_failure_is_preexisting_on_main, run_main_tip_sweep
in orchestrator/src/orchestrator/verify.py) copy-pasted worktree lifecycle:
mint a path under worktree_base with a kind-specific prefix, retry
`git worktree add --detach` on lock contention, and GUARANTEE scoped cleanup
(`git worktree remove --force` + rmtree) with NO `git worktree prune` ever
issued (DD5 — the comment-only invariant that failed in the 2026-07-04
warm-lane broad-prune registration-wipe incident, df 2097-2100).

Test coverage:
  step-1: WorktreeKind enum + E2 PROTECTED_PREFIXES registration
  step-3: GitOps.ephemeral_worktree CM behavior (naming, retry, cleanup,
          raise-on-add-failure)
  step-5: E1 — both probes route through the CM and NEVER issue
          ['git', 'worktree', 'prune']
  amend-1: no-leak-on-add-failure regression, both probes' fail-safe
           `except EphemeralWorktreeError` handlers, and the
           EphemeralWorktreeError -> BlockDisposition table row
  task 2507 step-1: flock-liveness guard — TestEphemeralWorktreeFlock (lock
           held across the CM body and acquired BEFORE `git worktree add`,
           modelling reify warm-lane-gc.sh's `flock -n` orphan-removal
           contender with an independent Python OFD; released+unlinked on
           normal exit and on a body exception; no lock-file leak when
           `git worktree add` exhausts its retries)
  task 2507 step-3: flock-denied path — TestEphemeralWorktreeFlockDenied (a
           LOCK_NB-denied acquire raises EphemeralWorktreeError BEFORE any
           `git worktree add`, the CM body never runs, and a pre-existing
           foreign-held lock file is never unlinked)
  task 6794: TestEphemeralWorktreeCancellationSafeCleanup, TestEphemeralWorktreeRemoveFailureIsReported, TestEphemeralWorktreeResidueKeepsLock
  task 11479: TestWarmEphemeralWorktree (the strict, never-cold warm_ephemeral_worktree)
"""
from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, call, patch

import pytest
from _drift_lanes import registered_drift_lanes
from _git_fixtures import seed_repo
from _seed_script_stubs import (
    CURRENT_LOCKING_SEED_SCRIPT,
    commit_seed_script,
    make_seed_test_repo,
    warm_pool_git_config,
)
from _worktree_add_fakes import make_fake_run
from _worktree_registrations import registered_worktree_paths

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import (
    PROTECT_GLOB_OWNED_POOL_BANDS,
    PROTECTED_PREFIXES,
    EphemeralWorktreeError,
    GitOps,
    SeedLaneLock,
    WarmBaseHealth,
    WarmSeedUnavailable,
    WorktreeKind,
    render_protect_glob,
)
from orchestrator.verify import VerifyResult
from orchestrator.verify_cancel import lane_lock_path

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# step-1: WorktreeKind enum + E2 registration
# ---------------------------------------------------------------------------


class TestWorktreeKindRegistration:
    """step-1: WorktreeKind enum exists, its values are the probe/sweep
    prefixes, and both are registered in PROTECTED_PREFIXES /
    GitOps.protected_prefixes() (E2) with a non-empty owner.

    RED today: WorktreeKind does not exist yet, so every test here fails on
    the (deliberately in-test, not module-level) import.
    """

    def test_worktree_kind_import_and_values(self) -> None:
        from orchestrator.git_ops import WorktreeKind

        assert WorktreeKind.MAIN_PROBE.value == '_mainprobe-'
        assert WorktreeKind.MAIN_SWEEP.value == '_mainsweep-'

    def test_worktree_kind_values_registered_in_module_prefixes(self) -> None:
        from orchestrator.git_ops import WorktreeKind

        for kind in (WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP):
            assert kind.value in PROTECTED_PREFIXES, (
                f'expected {kind.value!r} to be a key in PROTECTED_PREFIXES; '
                f'got keys={list(PROTECTED_PREFIXES)!r}'
            )
            owner = PROTECTED_PREFIXES[kind.value]
            assert isinstance(owner, str) and owner, (
                f'expected a non-empty owner tag for {kind.value!r}; got {owner!r}'
            )

    def test_worktree_kind_values_registered_in_instance_protected_prefixes(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.git_ops import WorktreeKind

        git_ops = GitOps(GitConfig(), tmp_path)
        registry = git_ops.protected_prefixes()

        for kind in (WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP):
            assert kind.value in registry, (
                f'expected {kind.value!r} in protected_prefixes(); '
                f'got keys={list(registry)!r}'
            )
            assert registry[kind.value] == PROTECTED_PREFIXES[kind.value], (
                f'expected protected_prefixes() owner for {kind.value!r} to '
                f'match the module registry owner; got '
                f'{registry[kind.value]!r} != {PROTECTED_PREFIXES[kind.value]!r}'
            )


# ---------------------------------------------------------------------------
# step-3: GitOps.ephemeral_worktree CM behavior
# ---------------------------------------------------------------------------

MAIN_SHA = 'c' * 40


def _make_fake_run(add_rcs: list[int], calls: list[list[str]]):
    """``make_fake_run`` driven by ``git worktree add`` return codes alone.

    A non-zero rc is given the ``lock contention`` stderr these tests'
    retry assertions assume — a shape the shared retryability predicate
    classifies as transient.
    """
    return make_fake_run(
        [(rc, '', '' if rc == 0 else 'lock contention') for rc in add_rcs],
        calls,
    )


class TestEphemeralWorktreeNamingAndAdd:
    """step-3 (a)/(b): yielded path naming + ``git worktree add`` argv.

    RED today: GitOps has no ``ephemeral_worktree`` method.
    """

    def test_yields_path_under_worktree_base_with_mainprobe_prefix(
        self, tmp_path: Path,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> Path:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA) as p:
                return p

        with patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)):
            yielded = asyncio.run(_body())

        assert yielded.parent == git_ops.worktree_base, (
            f'expected {yielded!r} to be a direct child of worktree_base={git_ops.worktree_base}'
        )
        assert yielded.name.startswith('_mainprobe-'), (
            f"expected name to start with '_mainprobe-'; got {yielded.name!r}"
        )

    def test_yields_path_under_worktree_base_with_mainsweep_prefix(
        self, tmp_path: Path,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> Path:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_SWEEP, MAIN_SHA) as p:
                return p

        with patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)):
            yielded = asyncio.run(_body())

        assert yielded.parent == git_ops.worktree_base, (
            f'expected {yielded!r} to be a direct child of worktree_base={git_ops.worktree_base}'
        )
        assert yielded.name.startswith('_mainsweep-'), (
            f"expected name to start with '_mainsweep-'; got {yielded.name!r}"
        )

    def test_issues_worktree_add_detach_with_sha(self, tmp_path: Path) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                pass

        with patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)):
            asyncio.run(_body())

        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 1, f'expected exactly 1 add call; got {add_calls}'
        add_cmd = add_calls[0]
        assert '--detach' in add_cmd, f'expected --detach in add argv: {add_cmd}'
        assert MAIN_SHA in add_cmd, f'expected {MAIN_SHA!r} in add argv: {add_cmd}'


class TestEphemeralWorktreeCleanup:
    """step-3 (c)/(d): guaranteed scoped cleanup, no prune — on both normal
    exit and a body-raised exception.

    RED today: GitOps has no ``ephemeral_worktree`` method.
    """

    def test_normal_exit_removes_scoped_and_never_prunes(self, tmp_path: Path) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> Path:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA) as p:
                assert p.exists(), 'expected the minted path to exist inside the CM body'
                return p

        with patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)):
            p = asyncio.run(_body())

        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert len(remove_calls) == 1, f'expected exactly 1 remove call; got {remove_calls}'
        assert '--force' in remove_calls[0], f'expected --force in remove argv: {remove_calls[0]}'
        assert str(p) in remove_calls[0], f'expected {p} in remove argv: {remove_calls[0]}'
        assert not any(
            'git' in c and 'worktree' in c and 'prune' in c for c in calls
        ), f'CM must NEVER issue a prune argv (DD5/E1); got calls={calls}'
        assert not p.exists(), (
            'expected the unconditional shutil.rmtree to remove the minted '
            'directory after the CM exits'
        )

    def test_cleanup_runs_and_never_prunes_when_body_raises(
        self, tmp_path: Path,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        captured: dict[str, Path] = {}

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA) as p:
                captured['path'] = p
                raise RuntimeError('simulated body crash')

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            pytest.raises(RuntimeError, match='simulated body crash'),
        ):
            asyncio.run(_body())

        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert len(remove_calls) == 1, (
            f'expected cleanup to still issue a remove when the body raises; got {remove_calls}'
        )
        assert not any(
            'git' in c and 'worktree' in c and 'prune' in c for c in calls
        ), f'CM must NEVER issue a prune argv (DD5/E1); got calls={calls}'
        assert not captured['path'].exists(), (
            'expected cleanup (rmtree) to still run when the body raises'
        )


class TestEphemeralWorktreeRetry:
    """step-3 (e)/(f): retry-on-lock-contention + raise-after-exhaustion.

    RED today: GitOps has no ``ephemeral_worktree`` method and
    ``EphemeralWorktreeError`` does not exist.
    """

    def test_retries_add_and_enters_body_on_eventual_success(
        self, tmp_path: Path,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 0], calls)),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
        ):
            asyncio.run(_body())

        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 3, f'expected exactly 3 add attempts; got {len(add_calls)}'
        # All 3 attempts must target the SAME minted path (retry reuses it;
        # it does not mint a fresh path per attempt).
        detach_targets = {c[c.index('--detach') + 1] for c in add_calls}
        assert len(detach_targets) == 1, (
            f'expected all retries to target the same path; got {detach_targets}'
        )
        assert entered, 'expected the CM body to run once add eventually succeeds'
        # asyncio.sleep is patched so the 2 backoff waits between the 3
        # attempts don't add real wall-clock time to the suite; still pin
        # the linear-backoff durations (0.5 * (attempt + 1)) requested for
        # the 2 failed attempts.
        assert mock_sleep.await_args_list == [call(0.5), call(1.0)], (
            f'expected backoff sleeps of 0.5s then 1.0s; got {mock_sleep.await_args_list}'
        )

    def test_raises_ephemeral_worktree_error_after_exhausting_retries(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True  # must never run

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 1], calls)),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 3, f'expected exactly 3 add attempts; got {len(add_calls)}'
        assert not entered, 'expected the CM body to NEVER run when add exhausts retries'
        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert not remove_calls, (
            f'expected NO git worktree remove when add never succeeded; got {remove_calls}'
        )
        # asyncio.sleep is patched to avoid 1.5s of real backoff delay; the
        # CM only sleeps BETWEEN attempts (2 sleeps for 3 attempts, none
        # after the final exhausted attempt).
        assert mock_sleep.await_args_list == [call(0.5), call(1.0)], (
            f'expected backoff sleeps of 0.5s then 1.0s; got {mock_sleep.await_args_list}'
        )

    def test_add_failure_leaves_no_leaked_directory_under_worktree_base(
        self, tmp_path: Path,
    ) -> None:
        """Amendment (reviewer_comprehensive robustness_resource_leak,
        git_ops.py:1188): a failed ``git worktree add`` can still leave a
        partial/empty directory at tmp_path — real git creates the target
        directory early during add, before it can fail — and because this
        prefix is PROTECTED_PREFIXES-registered, the reaper will NEVER
        reclaim it. The CM must clean up tmp_path itself before raising, or
        the directory leaks under worktree_base permanently. Restores the
        pre-extraction probes' unconditional 'rmtree in case ... the
        worktree add never ran' cleanup guarantee.
        """
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        entered = False

        async def _fake_run_leaves_partial_dir(cmd, **kwargs):
            if 'worktree' in cmd and 'add' in cmd:
                # Simulate real `git worktree add` creating its target
                # directory before it fails on lock contention.
                detach_idx = cmd.index('--detach')
                Path(cmd[detach_idx + 1]).mkdir(parents=True, exist_ok=True)
                return (1, '', 'lock contention')
            return (0, '', '')  # pragma: no cover — no other command expected

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True  # must never run

        with (
            patch('orchestrator.git_ops._run', side_effect=_fake_run_leaves_partial_dir),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        assert not entered, 'expected the CM body to NEVER run when add exhausts retries'
        leaked = list(git_ops.worktree_base.glob('_mainprobe-*'))
        assert not leaked, (
            f'expected no leaked _mainprobe-* directory under worktree_base '
            f'after add exhausts retries; found {leaked}'
        )
        # asyncio.sleep is patched to avoid 1.5s of real backoff delay.
        assert mock_sleep.await_args_list == [call(0.5), call(1.0)], (
            f'expected backoff sleeps of 0.5s then 1.0s; got {mock_sleep.await_args_list}'
        )


# ---------------------------------------------------------------------------
# task 2507 step-1: flock-liveness guard on GitOps.ephemeral_worktree
# ---------------------------------------------------------------------------


class TestEphemeralWorktreeFlock:
    """task 2507 step-1: ephemeral_worktree acquires a sibling ``<name>.lock``
    flock BEFORE ``git worktree add`` and holds it across the whole worktree
    lifetime, releasing it (and unlinking the file, only when THIS call was
    the one to acquire it) on every exit path.

    Models reify warm-lane-gc.sh's Pass-2 orphan-removal contender (``exec
    8>"$orphan_lock"; flock -n 8``, gc.sh:564-574) with an independent
    Python open-file-description: a second ``os.open`` + ``fcntl.flock(
    LOCK_EX|LOCK_NB)`` on the SAME lock path. flock is a kernel advisory
    lock keyed on the inode, so this reproduces gc.sh's preserve-while-held
    / reclaim-after-release contract hermetically, with no dependency on
    the external reify repo (which may be absent in CI).

    RED today: ephemeral_worktree takes no lock at all, so no sibling
    ``.lock`` file is ever created and a second-OFD ``LOCK_NB`` acquire
    always SUCCEEDS instead of raising ``BlockingIOError``.
    """

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_lock_held_during_body_and_released_after_normal_exit(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        """(a) + (c): while the CM body is running, the sibling lock file
        exists and is held exclusively (an independent second OFD's
        non-blocking LOCK_EX acquire raises BlockingIOError — models gc.sh's
        contender). After NORMAL exit, the lock file is unlinked and a
        fresh LOCK_EX|LOCK_NB acquire on a recreated file now succeeds."""
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        captured: dict[str, Path] = {}

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(kind, MAIN_SHA) as p:
                lock_path = p.parent / f'{p.name}.lock'
                captured['lock_path'] = lock_path
                assert lock_path.exists(), (
                    f'expected sibling lock file {lock_path} to exist while '
                    f'the CM body is running'
                )
                fd2 = os.open(lock_path, os.O_RDWR)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd2)

        with patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)):
            asyncio.run(_body())

        lock_path = captured['lock_path']
        assert not lock_path.exists(), (
            f'expected the sibling lock file {lock_path} to be unlinked '
            f'after normal CM exit'
        )
        # A fresh independent OFD can now acquire the (recreated) lock
        # file's LOCK_EX|LOCK_NB without contention.
        fd2 = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)  # must not raise
        finally:
            os.close(fd2)

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_lock_acquired_before_worktree_add(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        """(b): the lock is already held BEFORE ``git worktree add`` runs.
        A fake ``_run`` that, on the ``worktree add`` argv, tries a
        second-OFD LOCK_EX|LOCK_NB acquire on the derived lock path BEFORE
        creating the ``--detach`` target records whether it was denied —
        i.e. the lock was present+held before the worktree dir exists."""
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        observed: dict[str, bool] = {}

        async def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if 'worktree' in cmd and 'add' in cmd:
                detach_idx = cmd.index('--detach')
                target = Path(cmd[detach_idx + 1])
                assert not target.exists(), (
                    'expected the worktree target to not exist yet at the '
                    'point the lock contention is probed'
                )
                lock_path = target.parent / f'{target.name}.lock'
                fd2 = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    observed['denied_before_add'] = True
                else:
                    observed['denied_before_add'] = False
                finally:
                    os.close(fd2)
                target.mkdir(parents=True, exist_ok=True)
                return (0, '', '')
            return (0, '', '')

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(kind, MAIN_SHA):
                pass

        with patch('orchestrator.git_ops._run', side_effect=_fake_run):
            asyncio.run(_body())

        assert observed.get('denied_before_add') is True, (
            'expected the sibling lock to already be held (LOCK_NB denied) '
            'by the time `git worktree add` runs — the lock must be '
            'acquired BEFORE the worktree exists on disk'
        )

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_lock_unlinked_after_body_exception(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        """(d): on a body-EXCEPTION exit the lock file is still unlinked
        (the finally ran)."""
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        captured: dict[str, Path] = {}

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(kind, MAIN_SHA) as p:
                captured['lock_path'] = p.parent / f'{p.name}.lock'
                raise RuntimeError('simulated body crash')

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            pytest.raises(RuntimeError, match='simulated body crash'),
        ):
            asyncio.run(_body())

        lock_path = captured['lock_path']
        assert not lock_path.exists(), (
            f'expected the sibling lock file {lock_path} to be unlinked '
            f'even when the CM body raises (finally ran)'
        )

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_no_lock_file_leaks_when_add_exhausts_retries(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        """(e): when ``git worktree add`` fails on every retry (->
        EphemeralWorktreeError), no sibling ``<kind.value><hex>.lock`` file
        leaks under worktree_base either — mirrors the existing
        no-leak-directory regression (amend-1,
        test_add_failure_leaves_no_leaked_directory_under_worktree_base) but
        for the lock file this task adds. A regression here would also flip
        that existing test's glob('_mainprobe-*') no-leak assertion, since
        the sibling lock name matches the same glob.
        """
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)

        async def _fake_run_leaves_partial_dir(cmd, **kwargs):
            if 'worktree' in cmd and 'add' in cmd:
                # Simulate real `git worktree add` creating its target
                # directory before it fails on lock contention.
                detach_idx = cmd.index('--detach')
                Path(cmd[detach_idx + 1]).mkdir(parents=True, exist_ok=True)
                return (1, '', 'lock contention')
            return (0, '', '')  # pragma: no cover — no other command expected

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(kind, MAIN_SHA):
                pass  # pragma: no cover — must never run

        with (
            patch('orchestrator.git_ops._run', side_effect=_fake_run_leaves_partial_dir),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock),
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        leaked_locks = list(git_ops.worktree_base.glob(f'{kind.value}*.lock'))
        assert not leaked_locks, (
            f'expected no leaked {kind.value}*.lock file under worktree_base '
            f'after add exhausts retries; found {leaked_locks}'
        )


# ---------------------------------------------------------------------------
# task 2507 step-3: flock-denied path raises EphemeralWorktreeError
# ---------------------------------------------------------------------------


class TestEphemeralWorktreeFlockDenied:
    """task 2507 step-3: a LOCK_NB-denied flock acquire (another live
    consumer already holds the sibling lock — should never happen in
    practice, since ephemeral_worktree mints a fresh uuid4 hex per call,
    but must fail safe if it ever does) converts to
    ``EphemeralWorktreeError`` BEFORE any ``git worktree add`` is
    attempted: the CM body never runs, and — critically — a lock file we
    did not acquire is NEVER unlinked out from under its real holder.

    Patches ``orchestrator.git_ops.fcntl.flock`` directly to raise
    ``BlockingIOError``, modelling the denial without needing a real
    second holder process.

    RED today: step-2 leaves the ``fcntl.flock`` acquire un-wrapped, so
    the raised ``BlockingIOError`` propagates as a bare
    ``BlockingIOError`` instead of ``EphemeralWorktreeError``.
    """

    def test_flock_denied_raises_ephemeral_worktree_error_before_add(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False
        fixed_uuid = uuid.UUID('11111111-2222-3333-4444-555555555555')

        # Derive the EXACT lock path ephemeral_worktree will compute (by
        # patching uuid4 to the same fixed value), so a foreign-held lock
        # file can be pre-created there and asserted untouched afterward.
        expected_name = f'{WorktreeKind.MAIN_PROBE.value}{fixed_uuid.hex[:8]}'
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        lock_path = git_ops.worktree_base / f'{expected_name}.lock'
        lock_path.write_text('foreign holder')

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True  # must never run

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch('orchestrator.git_ops.uuid.uuid4', return_value=fixed_uuid),
            patch(
                'orchestrator.git_ops.fcntl.flock',
                side_effect=BlockingIOError(11, 'Resource temporarily unavailable'),
            ),
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        assert not entered, (
            'expected the CM body to NEVER run when the flock acquire is denied'
        )
        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert not add_calls, (
            f'expected NO git worktree add when the flock acquire is denied; '
            f'got {add_calls}'
        )
        assert lock_path.exists(), (
            'expected the pre-existing foreign-held lock file to survive the '
            'failure untouched — we must never unlink a lock we did not acquire'
        )
        assert lock_path.read_text() == 'foreign holder', (
            'expected the foreign lock file contents to be untouched'
        )


# ---------------------------------------------------------------------------
# step-5: E1 — both probes route through the CM; the CM never prunes
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> OrchestratorConfig:
    return OrchestratorConfig(
        project_root=tmp_path,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )


_PASSING_RESULT = VerifyResult(
    passed=True, test_output='', lint_output='', type_output='',
    summary='all checks passed',
)


class TestBothProbesRouteThroughEphemeralWorktree:
    """step-5 (E1 — the hard-leaf, load-bearing incident-prevention signal
    this task exists to add): both main-tip probes
    (verify_failure_is_preexisting_on_main, run_main_tip_sweep — both in
    verify.py) must build their throwaway worktree by calling
    GitOps.ephemeral_worktree(), and neither may EVER issue
    ``['git', 'worktree', 'prune']`` (DD5) — only a scoped
    ``git worktree remove --force``.

    RED today: both probes still build their own worktree inline (bespoke
    path build + retry-add + finally-cleanup) and never call
    ``git_ops.ephemeral_worktree`` — the spy sees 0 calls.
    """

    def test_verify_failure_is_preexisting_on_main_routes_through_cm(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()

        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        # A category/cause_hint combo unique to this test so its key can
        # never collide with another test's entry in the process-wide
        # (module-level) verify._PROBE_CACHE.
        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='theta_e1_mainprobe_signal',
            cause_hint='task theta E1 ephemeral_worktree routing signal (mainprobe)',
            category='task_theta_e1_mainprobe',
        )

        calls: list[list[str]] = []

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=_PASSING_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(
                git_ops, 'ephemeral_worktree', wraps=git_ops.ephemeral_worktree,
            ) as spied_cm,
        ):
            asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, git_ops,
                    role='task',
                )
            )

        assert spied_cm.call_count >= 1, (
            'expected verify_failure_is_preexisting_on_main to build its probe '
            'worktree via git_ops.ephemeral_worktree(); got 0 calls'
        )
        assert not any(
            'worktree' in c and 'prune' in c for c in calls
        ), f'probe must NEVER issue a prune argv (DD5/E1); got calls={calls}'
        assert any(
            'worktree' in c and 'remove' in c and '--force' in c for c in calls
        ), f'expected a scoped "git worktree remove --force" argv; got calls={calls}'

    def test_run_main_tip_sweep_routes_through_cm(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        calls: list[list[str]] = []

        async def _fake_full_verify(project_root, cfg, **kwargs) -> VerifyResult:
            return _PASSING_RESULT

        with (
            patch.object(verify_module, 'run_full_verification', side_effect=_fake_full_verify),
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(
                git_ops, 'ephemeral_worktree', wraps=git_ops.ephemeral_worktree,
            ) as spied_cm,
        ):
            result = asyncio.run(verify_module.run_main_tip_sweep(config, git_ops))

        assert result is not None, f'expected a (sha, VerifyResult) tuple, got {result!r}'
        assert spied_cm.call_count >= 1, (
            'expected run_main_tip_sweep to build its sweep worktree via '
            'git_ops.ephemeral_worktree(); got 0 calls'
        )
        assert not any(
            'worktree' in c and 'prune' in c for c in calls
        ), f'probe must NEVER issue a prune argv (DD5/E1); got calls={calls}'
        assert any(
            'worktree' in c and 'remove' in c and '--force' in c for c in calls
        ), f'expected a scoped "git worktree remove --force" argv; got calls={calls}'


# ---------------------------------------------------------------------------
# amend-1: both probes' fail-safe `except EphemeralWorktreeError` handlers
# ---------------------------------------------------------------------------


class TestBothProbesFailSafeOnEphemeralWorktreeError:
    """Amendment (reviewer_comprehensive test_coverage): the CM's raise is
    covered by TestEphemeralWorktreeRetry, and CM-routing on the happy path
    is covered by TestBothProbesRouteThroughEphemeralWorktree, but no test
    previously drove an actual EphemeralWorktreeError THROUGH a probe
    caller. This pins the fail-safe ``except EphemeralWorktreeError``
    handler each probe carries — previously an inline early ``return``
    before ``ephemeral_worktree`` existed — so a regression there (e.g. the
    exception propagating uncaught) is caught here rather than in
    production.
    """

    def test_verify_failure_is_preexisting_on_main_fails_safe_when_add_exhausts_retries(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()

        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        # A category/cause_hint combo unique to this test so its key can
        # never collide with another test's entry in the process-wide
        # (module-level) verify._PROBE_CACHE.
        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='theta_amend_addfail_mainprobe_signal',
            cause_hint='task theta amendment add-exhaustion fail-safe signal (mainprobe)',
            category='task_theta_amend_addfail_mainprobe',
        )

        calls: list[list[str]] = []

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=_PASSING_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 1], calls)),
            caplog.at_level(logging.WARNING, logger='orchestrator.verify'),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, git_ops,
                    role='task',
                )
            )

        assert result == (False, ''), (
            f"expected the fail-safe sentinel (False, '') when "
            f'ephemeral_worktree exhausts add retries; got {result!r}'
        )
        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 3, f'expected 3 add attempts; got {len(add_calls)}'
        assert not any(
            'worktree' in c and 'remove' in c for c in calls
        ), f'expected no remove call when add never succeeded; got {calls}'
        assert any(
            'contagion guard disabled' in r.getMessage() for r in caplog.records
        ), (
            f'expected a WARNING noting the contagion guard was disabled; '
            f'got: {[r.getMessage() for r in caplog.records]}'
        )

    def test_run_main_tip_sweep_fails_safe_when_add_exhausts_retries(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        calls: list[list[str]] = []
        full_verify_called = False

        async def _fake_full_verify(project_root, cfg, **kwargs) -> VerifyResult:
            nonlocal full_verify_called
            full_verify_called = True  # must never run
            return _PASSING_RESULT

        with (
            patch.object(verify_module, 'run_full_verification', side_effect=_fake_full_verify),
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 1], calls)),
            caplog.at_level(logging.WARNING, logger='orchestrator.verify'),
        ):
            result = asyncio.run(verify_module.run_main_tip_sweep(config, git_ops))

        assert result is None, (
            f'expected the fail-safe sentinel None when ephemeral_worktree '
            f'exhausts add retries; got {result!r}'
        )
        assert not full_verify_called, (
            'expected run_full_verification to NEVER run when add exhausts retries'
        )
        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 3, f'expected 3 add attempts; got {len(add_calls)}'
        assert not any(
            'worktree' in c and 'remove' in c for c in calls
        ), f'expected no remove call when add never succeeded; got {calls}'
        assert any(
            'sweep skipped for this tick' in r.getMessage() for r in caplog.records
        ), (
            f'expected a WARNING noting the sweep was skipped; got: '
            f'{[r.getMessage() for r in caplog.records]}'
        )


# ---------------------------------------------------------------------------
# amend-1: EphemeralWorktreeError -> BlockDisposition table row
# ---------------------------------------------------------------------------


class TestEphemeralWorktreeErrorDisposition:
    """Amendment (reviewer_comprehensive test_coverage): EphemeralWorktreeError
    gained an explicit ``workflow_types._disposition_table()`` row (BD-2
    completeness — commit cced1c0adb, resolving esc-2147-3) but the row's
    resolved BlockDisposition was untested. The canonical home for
    classify_failure()-table pins is test_block_disposition.py's
    TestClassifyFailureKnownRows, which sits outside this task's locked
    module scope (git_ops.py/verify.py + the 4 verify/ephemeral-worktree
    test files) — this is a scoped-in stand-in pinning the same contract
    for the row this task added.
    """

    def test_classify_failure_resolves_the_expected_disposition(self) -> None:
        from orchestrator.git_ops import EphemeralWorktreeError
        from orchestrator.unblock_types import BlockClass
        from orchestrator.verify_categories import FailureCategory
        from orchestrator.workflow_types import RequeueKind, classify_failure

        disposition = classify_failure(EphemeralWorktreeError('add failed after retries'))

        assert disposition.category is FailureCategory.NONE
        assert disposition.escalate_to_human is True
        assert disposition.requeue_kind is RequeueKind.BLOCK
        assert disposition.counts_against_requeue_cap is True
        assert disposition.block_class is BlockClass.AGENT_FAILURE
        assert disposition.reason_prefix == 'Ephemeral probe worktree add failed after retries'


# ---------------------------------------------------------------------------
# task 2567 step-1 / task 4913: GitOps._seed_warm_lane's lane_lock mode
# ---------------------------------------------------------------------------


class TestSeedWarmLaneLaneLock:
    """Pins how ``GitOps._seed_warm_lane``'s ``lane_lock`` mode
    (:class:`SeedLaneLock`) shapes the outer ``<lane_dir>.lock`` wrapper —
    the deadlock-avoidance seam for ``ephemeral_worktree``'s CM-routed seed
    (task 2567: the CM already holds ``<lane_dir>.lock`` for its entire
    lifetime, so a seed that re-took it would self-deadlock against the SAME
    lock path and time out after ``_SEED_WARM_LANE_LOCK_WAIT_SECS``).  Only
    ``TAKE`` builds the wrapper.
    """

    @staticmethod
    def _make_plain_base_and_script(git_ops: GitOps, lane: Path) -> None:
        base = git_ops.warm_lane_base_target_path
        base.mkdir(parents=True, exist_ok=True)
        (base / 'sentinel').write_text('base content')
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True, exist_ok=True)
        (scripts_dir / 'seed-warm-lane.sh').write_text('#!/usr/bin/env bash\nexit 0\n')

    @pytest.mark.parametrize(
        'lane_lock', [SeedLaneLock.HELD_BY_CALLER, SeedLaneLock.LEFT_TO_SCRIPT],
    )
    def test_non_take_modes_omit_outer_flock(
        self, tmp_path: Path, lane_lock: SeedLaneLock,
    ) -> None:
        """(a): any mode but TAKE -> argv[0] is the script path and
        '<lane_dir>.lock' appears nowhere in argv."""
        git_ops = GitOps(GitConfig(), tmp_path)
        lane = tmp_path / '_lane-0'
        self._make_plain_base_and_script(git_ops, lane)
        calls: list[list[str]] = []

        async def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            return (0, '', '')

        with patch('orchestrator.git_ops._run', side_effect=_fake_run):
            rc = asyncio.run(
                git_ops._seed_warm_lane(lane, '--fresh-checkout', lane_lock=lane_lock)
            )

        assert rc == 0, f'expected rc=0 from the fake script; got {rc}'
        assert len(calls) == 1, f'expected exactly 1 subprocess call; got {calls}'
        cmd = calls[0]
        script_path = str(lane / 'scripts' / 'seed-warm-lane.sh')
        lane_lock_file = str(lane) + '.lock'
        assert cmd[0] == script_path, (
            f'expected argv[0] to be the script path when lane_lock={lane_lock.name}; '
            f'got {cmd!r}'
        )
        assert lane_lock_file not in cmd, (
            f'expected {lane_lock_file!r} to be absent from argv; got {cmd!r}'
        )

    def test_default_take_includes_outer_flock(self, tmp_path: Path) -> None:
        """(b): default (lane_lock=TAKE) -> argv begins with
        'flock -x -w 30 -E 124 <lane_dir>.lock' then the script."""
        git_ops = GitOps(GitConfig(), tmp_path)
        lane = tmp_path / '_lane-0'
        self._make_plain_base_and_script(git_ops, lane)
        calls: list[list[str]] = []

        async def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            return (0, '', '')

        with patch('orchestrator.git_ops._run', side_effect=_fake_run):
            rc = asyncio.run(git_ops._seed_warm_lane(lane, '--fresh-checkout'))

        assert rc == 0, f'expected rc=0 from the fake script; got {rc}'
        assert len(calls) == 1, f'expected exactly 1 subprocess call; got {calls}'
        cmd = calls[0]
        lane_lock = str(lane) + '.lock'
        script_path = str(lane / 'scripts' / 'seed-warm-lane.sh')
        assert cmd[:6] == ['flock', '-x', '-w', '30', '-E', '124'], (
            f'expected the outer flock -x -w 30 -E 124 prefix; got {cmd!r}'
        )
        assert cmd[6] == lane_lock, (
            f'expected the lane lock path right after the flock flags; got {cmd!r}'
        )
        assert cmd[7] == script_path, (
            f'expected the script path right after the outer flock argv; got {cmd!r}'
        )

    def test_symlink_base_caller_held_lock_keeps_inner_gen_flock(
        self, tmp_path: Path,
    ) -> None:
        """(c): a symlink base (target -> .gen.N) with HELD_BY_CALLER still
        includes the INNER 'flock -s <gen>.lock' wrapper — only the OUTER
        lane lock is dropped."""
        base_dir = tmp_path / 'bases'
        base_dir.mkdir()
        gen_dir = base_dir / '.gen.0'
        gen_dir.mkdir()
        (gen_dir / 'sentinel').write_text('gen content')
        target_symlink = base_dir / 'target'
        target_symlink.symlink_to('.gen.0')
        (base_dir / '.gen.0.lock').touch()

        config = GitConfig(warm_lane_base_target_dir=str(target_symlink))
        git_ops = GitOps(config, tmp_path)
        lane = tmp_path / '_lane-1'
        scripts_dir = lane / 'scripts'
        scripts_dir.mkdir(parents=True)
        (scripts_dir / 'seed-warm-lane.sh').write_text('#!/usr/bin/env bash\nexit 0\n')

        calls: list[list[str]] = []

        async def _fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            return (0, '', '')

        with patch('orchestrator.git_ops._run', side_effect=_fake_run):
            rc = asyncio.run(
                git_ops._seed_warm_lane(
                    lane, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
                )
            )

        assert rc == 0, f'expected rc=0 from the fake script; got {rc}'
        assert len(calls) == 1, f'expected exactly 1 subprocess call; got {calls}'
        cmd = calls[0]
        lane_lock = str(lane) + '.lock'
        gen_lock = str(gen_dir) + '.lock'
        assert lane_lock not in cmd, (
            f'expected the OUTER lane lock to be absent from argv; got {cmd!r}'
        )
        assert cmd[:3] == ['flock', '-s', gen_lock], (
            f'expected the INNER flock -s <gen_dir>.lock prefix to remain; got {cmd!r}'
        )


# ---------------------------------------------------------------------------
# task 2567 step-3: GitOps.ephemeral_worktree gains warm_seed
# ---------------------------------------------------------------------------


class TestEphemeralWorktreeWarmSeed:
    """task 2567 step-3: pins the new ``warm_seed`` param on
    ``ephemeral_worktree`` — the reflink-seed integration point for the
    main-health probe. When True and the warm-lane CoW seed base is
    resolvable, the CM seeds the minted worktree's ``target/`` from the
    shared base (via ``_seed_warm_lane(..., lane_lock=HELD_BY_CALLER)``,
    since the CM already holds ``<lane_dir>.lock``) before the body runs. Any
    seed fault is fail-soft (proceed COLD, body still runs); a
    non-resolvable base skips the seed subprocess entirely; default False
    keeps ``run_main_tip_sweep`` (MAIN_SWEEP) byte-identical.

    RED today: ``ephemeral_worktree`` has no ``warm_seed`` kwarg, so any
    call passing it raises ``TypeError``.
    """

    def test_warm_seed_true_and_base_ok_seeds_fresh_checkout_under_the_cm_held_lock(
        self, tmp_path: Path,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered_paths: list[Path] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(
                WorktreeKind.MAIN_PROBE, MAIN_SHA, warm_seed=True,
            ) as p:
                entered_paths.append(p)
                assert p.exists(), 'expected the minted path to exist inside the CM body'

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=0)) as mock_seed,
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=WarmBaseHealth.OK),
        ):
            asyncio.run(_body())

        assert len(entered_paths) == 1, 'expected the CM body to run exactly once'
        mock_seed.assert_awaited_once_with(
            entered_paths[0], '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
        )

    @pytest.mark.parametrize('seed_rc', [75, 127])
    def test_warm_seed_fails_soft_on_nonzero_seed_rc(
        self, tmp_path: Path, seed_rc: int,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(
                WorktreeKind.MAIN_PROBE, MAIN_SHA, warm_seed=True,
            ):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=seed_rc)),
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=WarmBaseHealth.OK),
        ):
            asyncio.run(_body())  # must not raise

        assert entered, 'expected the CM body to still run (fail-soft) on a seed fault'
        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert len(remove_calls) == 1, f'expected cleanup remove to still run; got {remove_calls}'

    @pytest.mark.parametrize('raiser', ['_warm_lane_base_resolvable', '_seed_warm_lane'])
    def test_warm_seed_gate_exception_is_structural_fail_soft(
        self, tmp_path: Path, raiser: str,
    ) -> None:
        """task 2567 amendment: an unexpected exception escaping the
        warm-seed gate (not just a non-zero seed rc) must not propagate
        out of the CM and must not skip the scoped ``git worktree remove
        --force`` cleanup. The gate is wrapped in its own broad
        ``except Exception`` so this is structural, not merely dependent
        on ``_warm_lane_base_resolvable``/``_seed_warm_lane`` each
        catching everything internally today.
        """
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(
                WorktreeKind.MAIN_PROBE, MAIN_SHA, warm_seed=True,
            ):
                entered = True

        patches = [
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=WarmBaseHealth.OK),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=0)),
        ]
        if raiser == '_warm_lane_base_resolvable':
            patches[1] = patch.object(
                git_ops, '_warm_lane_base_resolvable', side_effect=RuntimeError('boom'),
            )
        else:
            patches[2] = patch.object(
                git_ops, '_seed_warm_lane', new=AsyncMock(side_effect=RuntimeError('boom')),
            )

        with patches[0], patches[1], patches[2]:
            asyncio.run(_body())  # must not raise

        assert entered, 'expected the CM body to still run (fail-soft) on a gate exception'
        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert len(remove_calls) == 1, f'expected cleanup remove to still run; got {remove_calls}'

    @pytest.mark.parametrize('health', [WarmBaseHealth.ABSENT, WarmBaseHealth.INDETERMINATE])
    def test_warm_seed_skipped_when_base_not_ok(
        self, tmp_path: Path, health: WarmBaseHealth,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(
                WorktreeKind.MAIN_PROBE, MAIN_SHA, warm_seed=True,
            ):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=0)) as mock_seed,
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=health),
        ):
            asyncio.run(_body())

        mock_seed.assert_not_awaited()
        assert entered, 'expected the CM body to still run cold when the base is not OK'

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_default_warm_seed_false_never_seeds(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(kind, MAIN_SHA):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], calls)),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=0)) as mock_seed,
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=WarmBaseHealth.OK),
        ):
            asyncio.run(_body())

        mock_seed.assert_not_awaited()
        assert entered, 'expected the CM body to run normally'


# ---------------------------------------------------------------------------
# task 5140 step-9: both retrying sites converge on ONE predicate + ONE driver
# ---------------------------------------------------------------------------


class TestEphemeralWorktreeSharedRetryDriver:
    """task 5140 step-9: ``ephemeral_worktree`` routes its ``git worktree
    add`` through the SAME ``GitOps._worktree_add_with_retry`` driver
    ``_create_merge_worktree`` uses — one retry loop and one retryability
    predicate in git_ops.py, not two — and thereby GAINS the ENOSPC
    fast-fail it never had (its old inline loop branched solely on
    ``rc == 0`` and blanket-retried every non-zero rc, a full disk
    included).

    RED before the re-point: the driver exists but ``ephemeral_worktree``
    still runs its own inline loop.
    """

    def test_routes_through_the_shared_driver(self, tmp_path: Path) -> None:
        """Pins "no second retry loop" — this fails the moment someone
        reintroduces an inline one."""
        git_ops = GitOps(GitConfig(), tmp_path)
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([0], [])),
            patch.object(
                GitOps, '_worktree_add_with_retry',
                new_callable=AsyncMock, return_value=(0, '', '', 1),
            ) as mock_driver,
        ):
            asyncio.run(_body())

        assert entered
        assert mock_driver.await_count == 1, (
            f'expected ephemeral_worktree to mint via the shared driver exactly '
            f'once; got {mock_driver.await_count} awaits'
        )
        assert mock_driver.await_args is not None, 'await_args must be set after one await'
        (path_arg, ref_arg), _kwargs = mock_driver.await_args
        assert Path(path_arg).name.startswith(WorktreeKind.MAIN_PROBE.value), (
            f'expected the minted _mainprobe-* path handed to the driver; got {path_arg}'
        )
        assert ref_arg == MAIN_SHA

    def test_enospc_fails_fast_without_retry_or_remove(self, tmp_path: Path) -> None:
        """NEW behaviour from task 5140: the old inline loop retried a full
        disk three times. A disk does not free itself in 1.5s of backoff."""
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True  # must never run

        with (
            patch(
                'orchestrator.git_ops._run',
                side_effect=make_fake_run(
                    [(1, '', 'No space left on device')], calls,
                ),
            ),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 1, (
            f'expected exactly ONE add attempt on a full disk; got {len(add_calls)}'
        )
        assert mock_sleep.await_args_list == [], (
            f'expected NO backoff on ENOSPC; got {mock_sleep.await_args_list}'
        )
        assert not entered, 'expected the CM body to NEVER run when the add fails'
        remove_calls = [c for c in calls if 'worktree' in c and 'remove' in c]
        assert not remove_calls, (
            f'expected NO git worktree remove when add never succeeded; got {remove_calls}'
        )

    def test_error_text_carries_rc_and_both_streams(self, tmp_path: Path) -> None:
        """Today's message carries rc and stderr only — stdout is discarded,
        the same diagnostic loss task 5140 closes on the merge path."""
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                pass  # must never run

        with (
            patch(
                'orchestrator.git_ops._run',
                side_effect=make_fake_run(
                    [(1, 'OUT-MARKER', 'ERR-MARKER')], calls,
                ),
            ),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock),
            pytest.raises(EphemeralWorktreeError) as exc_info,
        ):
            asyncio.run(_body())

        msg = str(exc_info.value)
        assert 'rc=1' in msg, f'expected the rc in the message; got {msg!r}'
        assert 'ERR-MARKER' in msg, f'expected stderr in the message; got {msg!r}'
        assert 'OUT-MARKER' in msg, f'expected stdout in the message; got {msg!r}'

    def test_non_enospc_retry_contract_is_unchanged(self, tmp_path: Path) -> None:
        """The driver swap must be provably BEHAVIOUR-PRESERVING on the
        non-ENOSPC path: same 3 attempts, same [0.5, 1.0] backoff, same
        single target path. (``TestEphemeralWorktreeRetry`` above pins the
        same contract and must also stay green, untouched.)"""
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        entered = False

        async def _body() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                entered = True

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 0], calls)),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock) as mock_sleep,
        ):
            asyncio.run(_body())

        add_calls = [c for c in calls if 'worktree' in c and 'add' in c]
        assert len(add_calls) == 3, f'expected exactly 3 add attempts; got {len(add_calls)}'
        detach_targets = {c[c.index('--detach') + 1] for c in add_calls}
        assert len(detach_targets) == 1, (
            f'expected all retries to target the same path; got {detach_targets}'
        )
        assert entered, 'expected the CM body to run once add eventually succeeds'
        assert mock_sleep.await_args_list == [call(0.5), call(1.0)], (
            f'expected backoff sleeps of 0.5s then 1.0s; got {mock_sleep.await_args_list}'
        )

    def test_no_remove_when_add_never_succeeded(self, tmp_path: Path) -> None:
        """The no-remove-when-never-added guarantee survives the extraction
        (design decision 4: the driver issues NO git subprocess between
        attempts — no scoped ``remove --force`` and, under DD5, never a
        ``prune``)."""
        from orchestrator.git_ops import EphemeralWorktreeError

        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                pass  # must never run

        with (
            patch('orchestrator.git_ops._run', side_effect=_make_fake_run([1, 1, 1], calls)),
            patch('orchestrator.git_ops.asyncio.sleep', new_callable=AsyncMock),
            pytest.raises(EphemeralWorktreeError),
        ):
            asyncio.run(_body())

        assert not [c for c in calls if 'worktree' in c and 'remove' in c]
        assert not [c for c in calls if 'worktree' in c and 'prune' in c], (
            'git worktree prune is categorically forbidden (DD5)'
        )


# ---------------------------------------------------------------------------
# task 6794: teardown survives cancellation, and a failed remove is reported
# ---------------------------------------------------------------------------


def _head_sha(repo: Path) -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()


def _assert_no_residue(repo: Path, path: Path) -> None:
    lock_path = lane_lock_path(path)
    assert not path.exists(), f'expected the minted tree {path} to be removed'
    assert not lock_path.exists(), f'expected the sibling lock {lock_path} to be unlinked'
    assert str(path) not in registered_worktree_paths(repo), (
        f'expected {path} to be deregistered from git'
    )


def _cancel_current_task() -> None:
    current = asyncio.current_task()
    assert current is not None
    current.cancel()


class TestEphemeralWorktreeCancellationSafeCleanup:
    """task 6794: a cancellation at body exit, during the warm seed, or
    repeatedly through the teardown itself still removes the tree, its git
    registration and its lock. Real git, no ``_run`` patch."""

    @pytest.mark.parametrize('kind', [WorktreeKind.MAIN_PROBE, WorktreeKind.MAIN_SWEEP])
    def test_pending_cancellation_at_body_exit_still_removes_tree_and_lock(
        self, tmp_path: Path, kind: WorktreeKind,
    ) -> None:
        repo = seed_repo(tmp_path / 'repo')
        git_ops = GitOps(GitConfig(), repo)
        minted: list[Path] = []

        async def consumer() -> None:
            async with git_ops.ephemeral_worktree(kind, _head_sha(repo)) as p:
                minted.append(p)
                (p / 'target').mkdir(parents=True)
                (p / 'target' / 'artifact').write_text('built')
                _cancel_current_task()

        async def scenario() -> None:
            task = asyncio.create_task(consumer())
            with pytest.raises(asyncio.CancelledError):
                await task
            assert task.cancelled()

        asyncio.run(scenario())

        assert len(minted) == 1
        _assert_no_residue(repo, minted[0])

    def test_repeated_cancellation_through_body_and_teardown_still_removes_everything(
        self, tmp_path: Path,
    ) -> None:
        repo = seed_repo(tmp_path / 'repo')
        git_ops = GitOps(GitConfig(), repo)
        minted: list[Path] = []

        async def scenario() -> None:
            entered = asyncio.Event()

            async def consumer() -> None:
                async with git_ops.ephemeral_worktree(
                    WorktreeKind.MAIN_SWEEP, _head_sha(repo),
                ) as p:
                    minted.append(p)
                    entered.set()
                    await asyncio.sleep(3600)

            consumer_task = asyncio.create_task(consumer())

            async def canceller() -> None:
                await entered.wait()
                while not consumer_task.done():
                    consumer_task.cancel()
                    await asyncio.sleep(0.005)

            canceller_task = asyncio.create_task(canceller())
            with pytest.raises(asyncio.CancelledError):
                await consumer_task
            await canceller_task
            assert consumer_task.cancelled()

        asyncio.run(scenario())

        assert len(minted) == 1
        _assert_no_residue(repo, minted[0])

    def test_cancellation_during_warm_seed_still_tears_down(self, tmp_path: Path) -> None:
        repo = seed_repo(tmp_path / 'repo')
        git_ops = GitOps(GitConfig(), repo)
        minted: list[Path] = []
        entered = False

        async def _cancel_self(path: Path, *args: object, **kwargs: object) -> int:
            minted.append(path)
            _cancel_current_task()
            await asyncio.sleep(0)
            return 0

        async def consumer() -> None:
            nonlocal entered
            async with git_ops.ephemeral_worktree(
                WorktreeKind.MAIN_PROBE, _head_sha(repo), warm_seed=True,
            ):
                entered = True  # must never run

        async def scenario() -> None:
            task = asyncio.create_task(consumer())
            with pytest.raises(asyncio.CancelledError):
                await task
            assert task.cancelled()

        with (
            patch.object(git_ops, '_warm_lane_base_resolvable', return_value=WarmBaseHealth.OK),
            patch.object(git_ops, '_seed_warm_lane', new=_cancel_self),
        ):
            asyncio.run(scenario())

        assert not entered, 'expected the CM body to never run after a cancelled seed'
        assert len(minted) == 1
        _assert_no_residue(repo, minted[0])


def _fake_run_with_remove(
    calls: list[list[str]], remove_outcome: Callable[[], tuple[int, str, str]],
):
    """Fake ``_run``: a ``worktree add`` succeeds and mkdirs its target; a
    ``worktree remove`` answers *remove_outcome* (which may raise)."""

    async def _fake_run(cmd, **kwargs) -> tuple[int, str, str]:
        calls.append(list(cmd))
        if 'worktree' in cmd and 'add' in cmd:
            Path(cmd[-2]).mkdir(parents=True, exist_ok=True)
            return (0, '', '')
        if 'worktree' in cmd and 'remove' in cmd:
            return remove_outcome()
        return (0, '', '')

    return _fake_run


def _git_ops_warnings_naming(caplog: pytest.LogCaptureFixture, path: Path) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.name == 'orchestrator.git_ops'
        and r.levelno >= logging.WARNING
        and str(path) in r.getMessage()
    ]


class TestEphemeralWorktreeRemoveFailureIsReported:
    """task 6794: a ``git worktree remove`` that fails or cannot run is a
    WARNING naming the path, never a silent DEBUG. The ``rm`` half is pinned
    in test_tree_removal.py."""

    def test_nonzero_worktree_remove_is_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        minted: list[Path] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_SWEEP, MAIN_SHA) as p:
                minted.append(p)

        fake = _fake_run_with_remove(calls, lambda: (128, '', 'fatal: simulated remove failure'))
        with (
            patch('orchestrator.git_ops._run', side_effect=fake),
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        ):
            asyncio.run(_body())

        (p,) = minted
        records = _git_ops_warnings_naming(caplog, p)
        assert len(records) == 1, f'expected one WARNING naming {p}; got {records}'
        message = records[0].getMessage()
        assert 'rc=128' in message, message
        assert 'simulated remove failure' in message, message
        assert not p.exists(), 'expected remove_tree to still delete the tree'

    def test_worktree_remove_that_raises_is_a_warning_and_does_not_escape(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        minted: list[Path] = []

        def _raise() -> tuple[int, str, str]:
            raise OSError('simulated spawn failure')

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA) as p:
                minted.append(p)

        with (
            patch('orchestrator.git_ops._run', side_effect=_fake_run_with_remove(calls, _raise)),
            caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
        ):
            asyncio.run(_body())  # must not raise

        (p,) = minted
        records = _git_ops_warnings_naming(caplog, p)
        assert records, f'expected a WARNING naming {p}'
        assert all(r.exc_info for r in records), 'expected the WARNING to carry exc_info'
        assert not p.exists(), 'expected remove_tree to still delete the tree'


def _assert_lock_unheld(lock_path: Path) -> None:
    """A second open-file-description takes LOCK_NB, as gc.sh's ``flock -n`` would."""
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _make_undeletable(tree: Path) -> Path:
    """Give *tree* a subdirectory whose file an unprivileged rm cannot delete."""
    ro = tree / 'ro'
    ro.mkdir(parents=True)
    (ro / 'f').write_text('pinned')
    ro.chmod(0o500)
    return ro


@pytest.mark.skipif(os.geteuid() == 0, reason='root bypasses permission bits')
class TestEphemeralWorktreeResidueKeepsLock:
    """task 6794: a tree that survives teardown keeps its ``<name>.lock``,
    unheld, so the residue stays visible to gc.sh's ``flock -n`` reclaim and
    the #5584 sweep instead of becoming an unregistered, lock-less orphan."""

    def test_residue_surviving_teardown_keeps_an_unheld_lock_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        repo = seed_repo(tmp_path / 'repo')
        git_ops = GitOps(GitConfig(), repo)
        minted: list[Path] = []
        pinned: list[Path] = []

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_SWEEP, _head_sha(repo)) as p:
                minted.append(p)
                pinned.append(_make_undeletable(p / 'target'))

        try:
            with caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'):
                asyncio.run(_body())  # must not raise

            (p,) = minted
            lock_path = lane_lock_path(p)
            assert p.exists(), 'expected the undeletable tree to survive as residue'
            assert str(p) not in registered_worktree_paths(repo)
            assert lock_path.exists(), f'expected {lock_path} to outlive the residue'
            _assert_lock_unheld(lock_path)
            assert [
                r for r in _git_ops_warnings_naming(caplog, p)
                if str(lock_path) in r.getMessage()
            ], 'expected a WARNING naming the residue and its retained lock'
        finally:
            for ro in pinned:
                ro.chmod(0o700)

    def test_failed_add_with_unremovable_residue_keeps_lock_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)
        calls: list[list[str]] = []
        targets: list[Path] = []
        pinned: list[Path] = []

        async def _fake_run(cmd, **kwargs) -> tuple[int, str, str]:
            calls.append(list(cmd))
            if 'worktree' in cmd and 'add' in cmd:
                target = Path(cmd[-2])
                targets.append(target)
                pinned.append(_make_undeletable(target))
                return (1, '', 'No space left on device')
            return (0, '', '')

        async def _body() -> None:
            async with git_ops.ephemeral_worktree(WorktreeKind.MAIN_PROBE, MAIN_SHA):
                pass  # must never run

        try:
            with (
                patch('orchestrator.git_ops._run', side_effect=_fake_run),
                caplog.at_level(logging.WARNING, logger='orchestrator.git_ops'),
                pytest.raises(EphemeralWorktreeError),
            ):
                asyncio.run(_body())

            (target,) = targets
            lock_path = lane_lock_path(target)
            assert target.exists(), 'expected the undeletable add residue to survive'
            assert lock_path.exists(), f'expected {lock_path} to outlive the residue'
            _assert_lock_unheld(lock_path)
            assert [
                r for r in _git_ops_warnings_naming(caplog, target)
                if str(lock_path) in r.getMessage()
            ], 'expected a WARNING naming the residue and its retained lock'
            assert not [c for c in calls if 'worktree' in c and 'remove' in c]
        finally:
            for ro in pinned:
                ro.chmod(0o700)


# ---------------------------------------------------------------------------
# task 11479: GitOps.warm_ephemeral_worktree, the strict never-cold sibling
# ---------------------------------------------------------------------------

# The real script's disk guard refuses below 50 GiB free with rc 75.
_REFUSING_SEED_SCRIPT = '#!/usr/bin/env bash\nexit 75\n'


def _drift_check_residue(git_ops: GitOps, repo: Path) -> list[str]:
    """Every ``_driftcheck-*`` entry on disk, and every drift lane in git's worktree list."""
    on_disk = [p.name for p in git_ops.worktree_base.glob(f'{WorktreeKind.DRIFT_CHECK.value}*')]
    return on_disk + registered_drift_lanes(repo)


async def _warm_scene(tmp_path: Path, script: str, *, warm_base: bool = True) -> tuple[GitOps, Path, str]:
    repo = make_seed_test_repo(tmp_path, warm_base=warm_base)
    await commit_seed_script(repo, script)
    return GitOps(warm_pool_git_config(), repo), repo, _head_sha(repo)


class TestWarmEphemeralWorktree:
    """task 11479: a warm-required throwaway is CoW-seeded under its held lock,
    or it raises WarmSeedUnavailable before its body runs and leaves nothing
    behind. Real git and the reify seed-script stubs; the one patch forces the
    never-raising seed call to raise."""

    def test_seeds_target_under_the_held_lock_and_tears_down(self, tmp_path: Path) -> None:
        observed: list[tuple[Path, bool]] = []

        async def scenario() -> GitOps:
            git_ops, _repo, head = await _warm_scene(tmp_path, CURRENT_LOCKING_SEED_SCRIPT)
            async with git_ops.warm_ephemeral_worktree(WorktreeKind.DRIFT_CHECK, head) as wt:
                observed.append((wt, (wt / 'target' / 'seeded.bin').exists()))
            return git_ops

        git_ops = asyncio.run(scenario())

        ((wt, seeded),) = observed
        assert wt.parent == git_ops.worktree_base
        assert wt.name.startswith(WorktreeKind.DRIFT_CHECK.value)
        assert seeded, 'expected target/seeded.bin from the locking seed stub inside the body'
        assert not wt.exists()
        assert not lane_lock_path(wt).exists()

    @pytest.mark.parametrize(
        ('script', 'warm_base', 'reason_fragment'),
        [
            pytest.param(CURRENT_LOCKING_SEED_SCRIPT, False, 'not resolvable', id='no-warm-base'),
            pytest.param(_REFUSING_SEED_SCRIPT, True, 'rc=75', id='seed-refused'),
        ],
    )
    def test_unseedable_raises_before_the_body_and_leaves_nothing(
        self, tmp_path: Path, script: str, warm_base: bool, reason_fragment: str,
    ) -> None:
        entered = False

        async def scenario() -> tuple[GitOps, Path]:
            nonlocal entered
            git_ops, repo, head = await _warm_scene(tmp_path, script, warm_base=warm_base)
            with pytest.raises(WarmSeedUnavailable) as raised:
                async with git_ops.warm_ephemeral_worktree(WorktreeKind.DRIFT_CHECK, head):
                    entered = True
            assert isinstance(raised.value, EphemeralWorktreeError)
            assert reason_fragment in str(raised.value)
            return git_ops, repo

        git_ops, repo = asyncio.run(scenario())

        assert not entered, 'the body must never run when the seed did not happen'
        assert _drift_check_residue(git_ops, repo) == []

    def test_an_unresolvable_warm_base_is_refused_before_anything_is_minted(
        self, tmp_path: Path,
    ) -> None:
        async def scenario() -> GitOps:
            git_ops, _repo, head = await _warm_scene(
                tmp_path, CURRENT_LOCKING_SEED_SCRIPT, warm_base=False,
            )
            assert not git_ops.worktree_base.exists()
            with pytest.raises(WarmSeedUnavailable):
                async with git_ops.warm_ephemeral_worktree(WorktreeKind.DRIFT_CHECK, head):
                    pass
            return git_ops

        git_ops = asyncio.run(scenario())

        assert not git_ops.worktree_base.exists(), (
            'a refused warm base must not reach ephemeral_worktree, which creates the base dir'
        )

    def test_a_raising_seed_gate_raises_unavailable_not_the_fault(self, tmp_path: Path) -> None:
        """``_seed_warm_lane`` never raises by contract, so only a patch reaches this branch."""
        entered = False

        async def scenario() -> tuple[GitOps, Path]:
            nonlocal entered
            git_ops, repo, head = await _warm_scene(tmp_path, CURRENT_LOCKING_SEED_SCRIPT)
            fault = AsyncMock(side_effect=RuntimeError('boom'))
            with (
                patch.object(git_ops, '_seed_warm_lane', new=fault),
                pytest.raises(WarmSeedUnavailable, match='warm-seed gate raised RuntimeError: boom'),
            ):
                async with git_ops.warm_ephemeral_worktree(WorktreeKind.DRIFT_CHECK, head):
                    entered = True
            return git_ops, repo

        git_ops, repo = asyncio.run(scenario())

        assert not entered
        assert _drift_check_residue(git_ops, repo) == []

    def test_drift_check_band_is_registered_and_rendered(self, tmp_path: Path) -> None:
        git_ops = GitOps(GitConfig(), tmp_path)

        assert WorktreeKind.DRIFT_CHECK.value in git_ops.protected_prefixes()
        rendered = render_protect_glob(owned=PROTECT_GLOB_OWNED_POOL_BANDS).split(',')
        assert f'{WorktreeKind.DRIFT_CHECK.value}*' in rendered
