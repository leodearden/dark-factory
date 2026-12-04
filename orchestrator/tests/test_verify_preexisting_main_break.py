"""Tests for verify_failure_is_preexisting_on_main — the broken-main contagion helper.

The helper detects whether a verify failure that occurred on a task branch
already exists on main (i.e. was inherited from the rebase target, not
introduced by this task).  Tests are organised as:

  1. Happy path: same signature on main -> True
  2. False cases: main passes / different signature -> False
  3. Cheapness refinement: only non-flaky categories reach the helper
  4. Lifecycle / cleanup: probe worktree create + remove in finally, no task-wt mutation
  5. Placement: probe is under git_ops.worktree_base, not the system temp dir
  6. Integration: real git repo + real GitOps; only run_scoped_verification is stubbed
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, patch

import pytest
from _main_probe_doubles import PROBE_MODULES, MainProbeHarness

from orchestrator import verify as verify_module
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps, WorktreeKind
from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import INFRA_TRANSIENT_CATEGORIES
from orchestrator.verify_fallback_floor import NO_TESTS_RAN_CATEGORY

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Helpers / constants
# ---------------------------------------------------------------------------

MAIN_SHA = 'aabbcc1122334455'

FAILING_RESULT = VerifyResult(
    passed=False,
    test_output='',
    lint_output='',
    type_output='error TS2769: foo.tsx:12',
    summary='TS2769 compile_error',
    cause_hint='error TS2769: foo.tsx:12',
    category='compile_error',
)

SAME_RESULT = VerifyResult(
    passed=False,
    test_output='',
    lint_output='',
    type_output='error TS2769: foo.tsx:12',
    summary='TS2769 compile_error',
    cause_hint='error TS2769: foo.tsx:12',
    category='compile_error',
)

PASSING_RESULT = VerifyResult(
    passed=True,
    test_output='',
    lint_output='',
    type_output='',
    summary='all checks passed',
)

DIFFERENT_RESULT = VerifyResult(
    passed=False,
    test_output='FAILED test_bar',
    lint_output='',
    type_output='',
    summary='test_failure',
    cause_hint='AssertionError in test_bar',
    category='test_failure',
)


def _seed_probe_verdict(
    failing: VerifyResult, verdict: bool, *, role: Literal['merge', 'task'],
) -> None:
    """Pre-seed *role*'s signature-probe cache: *failing* on MAIN_SHA is *verdict*."""
    import time as time_module

    from orchestrator import verify as verify_module
    from orchestrator.workflow import _normalize_cause_hint as _norm

    key = (MAIN_SHA, failing.category or '', _norm(failing.cause_hint))
    verify_module._signature_probe_cache(role)[key] = (time_module.monotonic(), verdict)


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


# ---------------------------------------------------------------------------
# Test 1 — happy path: same failure signature on main -> True
# ---------------------------------------------------------------------------


class TestVerifyFailureIsPreexistingOnMain:
    """Step-1 / test-expectation #1: same (category, cause_hint) on main -> True."""

    def test_returns_true_when_same_signature_on_main(self, tmp_path: Path) -> None:
        """When main probe reproduces the same (category, cause_hint) -> True."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        module_configs: list = []
        task_files = ['src/foo.tsx']

        # Real GitOps (behavior-preserving swap from MagicMock — the helper
        # only touches get_main_sha/worktree_base/module-level _run, all
        # present on a real instance) with get_main_sha patched.
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        # run_scoped_verification on main -> same failure
        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            return SAME_RESULT

        # _run (git) -> always succeed (rc=0)
        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch(
                'orchestrator.git_ops._run',  # lazy-imported inside the helper
                side_effect=_fake_run,
            ),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, module_configs, task_files,
                    FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert result == (True, MAIN_SHA), (
            f'Expected (True, {MAIN_SHA!r}) — same signature reproduced on main means inherited; got {result!r}'
        )


class TestNoTestsRanIsNeverInheritedFromMain:
    """A no_tests_ran failure reproduces on main whenever main runs the same fallback
    over the same files, so a signature match there would halt the queue for a
    property of the diff's scoping (task 7041)."""

    def test_identical_signature_on_main_is_not_probed(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        failing_result = VerifyResult(
            passed=False,
            test_output='',
            lint_output='',
            type_output='',
            summary='no tests ran',
            category=NO_TESTS_RAN_CATEGORY,
            cause_hint='no_tests_ran: pkg/mod.py',
        )

        git_ops = GitOps(config.git, config.project_root)
        get_main_sha = AsyncMock(return_value=MAIN_SHA)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        probe = AsyncMock(return_value=failing_result)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(git_ops, 'get_main_sha', new=get_main_sha),
            patch.object(verify_module, 'run_scoped_verification', new=probe),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['pkg/mod.py'], failing_result, git_ops,
                    role='task',
                )
            )

        assert result == (False, '')
        get_main_sha.assert_not_awaited()
        probe.assert_not_awaited()


# ---------------------------------------------------------------------------
# Test 2 — false cases: main passes -> False; different signature -> False
# ---------------------------------------------------------------------------


class TestVerifyFailureIsPreexistingFalseCases:
    """Step-3 / test-expectation #2 + invariant a: non-inherited cases return False."""

    def _run_helper(
        self, tmp_path: Path, failing_result: VerifyResult, main_result: VerifyResult,
    ) -> tuple[bool, str]:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()

        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            return main_result

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            return asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, mock_git_ops,
                    role='task',
                )
            )

    def test_returns_false_when_main_passes(self, tmp_path: Path) -> None:
        """Main probe passes -> break is task-own -> False.

        Invariant (a): a sibling's already-landed hotfix makes main clean,
        so the helper correctly reports 'not inherited' and lets the debugger run.
        """
        result = self._run_helper(tmp_path, FAILING_RESULT, PASSING_RESULT)
        is_preexisting, probe_sha = result
        assert not is_preexisting, (
            'Main passes after sibling hotfix — should return (False, ...) so debugger runs.'
        )

    def test_returns_false_when_different_signature_on_main(self, tmp_path: Path) -> None:
        """Main fails with a DIFFERENT (category, cause_hint) -> different break -> False."""
        result = self._run_helper(tmp_path, FAILING_RESULT, DIFFERENT_RESULT)
        is_preexisting, probe_sha = result
        assert not is_preexisting, (
            'Different failure signature on main — not the same inherited break, should return (False, ...).'
        )


# ---------------------------------------------------------------------------
# Test 3 — lifecycle: temp worktree created + removed in finally, no task-wt mutation
# ---------------------------------------------------------------------------


class TestVerifyFailureIsPreexistingLifecycle:
    """Step-5 / test-expectation #6: cleanup runs even when probe raises; task-wt untouched."""

    def test_worktree_add_and_remove_are_called(self, tmp_path: Path) -> None:
        """A ``git worktree add --detach <tmp> <sha>`` and matching remove are issued."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        run_calls: list[list[str]] = []

        async def _fake_run(cmd, **kwargs):
            run_calls.append(list(cmd))
            return (0, '', '')

        with (
            # AsyncMock is required because run_scoped_verification is awaited;
            # a plain return_value=SAME_RESULT would produce a TypeError that the
            # helper's except-swallows, exercising the error path instead of the
            # intended happy probe path.
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=SAME_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        add_calls = [c for c in run_calls if 'worktree' in c and 'add' in c]
        remove_calls = [c for c in run_calls if 'worktree' in c and 'remove' in c]
        assert len(add_calls) == 1, f'Expected 1 worktree add; got: {add_calls}'
        assert len(remove_calls) == 1, f'Expected 1 worktree remove; got: {remove_calls}'
        add_cmd = add_calls[0]
        assert '--detach' in add_cmd, f'worktree add must use --detach: {add_cmd}'
        assert MAIN_SHA in add_cmd, f'worktree add must target main_sha: {add_cmd}'
        # The task worktree path must NOT appear in any _run invocation
        for c in run_calls:
            assert str(worktree) not in c, (
                f'Task worktree path leaked into git command: {c}'
            )

    def test_cleanup_runs_even_when_probe_raises(self, tmp_path: Path) -> None:
        """Cleanup (worktree remove + rmtree) runs even when run_scoped_verification raises."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        run_calls: list[list[str]] = []

        async def _fake_run(cmd, **kwargs):
            run_calls.append(list(cmd))
            return (0, '', '')

        async def _raising_verify(*args, **kwargs):
            raise RuntimeError('simulated probe crash')

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_raising_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        # Fail-safe: exception does not propagate; returns (False, '') tuple
        is_preexisting, probe_sha = result
        assert not is_preexisting, 'Probe exception must return (False, ...) (fail-safe), not propagate.'
        remove_calls = [c for c in run_calls if 'worktree' in c and 'remove' in c]
        assert len(remove_calls) == 1, (
            f'Cleanup must run even when probe raises; remove calls: {remove_calls}'
        )


# ---------------------------------------------------------------------------
# Test 4 — step-17: probe worktree is created under git_ops.worktree_base,
#           NOT the system temp dir (environment-parity invariant)
# ---------------------------------------------------------------------------


class TestVerifyFailureProbeWorktreePlacement:
    """Step-17 / review-fix: probe worktree must be under git_ops.worktree_base.

    A /tmp probe cannot resolve node_modules / repo-root shared installs by
    upward directory traversal, so an inherited TS/compile break would surface
    a DIFFERENT signature ('Cannot find module' / 'tsc not found') — branch_sig
    != main_sig — and the contagion guard would silently never fire.

    Placement under worktree_base restores identical upward resolution to task
    worktrees.  Prune-safety is achieved via the '_mainprobe-' prefix (the disk-
    pressure prune targets '_merge-*' only).
    """

    def test_probe_path_is_under_worktree_base_not_tmp(self, tmp_path: Path) -> None:
        """The 'git worktree add --detach' target must be a child of git_ops.worktree_base."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()

        # Real GitOps so git_ops.worktree_base is the actual resolved value
        # (not a manually-built parallel path) — pins the placement invariant.
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        probe_paths: list[str] = []

        async def _spy_run(cmd, **kwargs):
            if 'worktree' in cmd and 'add' in cmd and '--detach' in cmd:
                detach_idx = cmd.index('--detach')
                probe_paths.append(cmd[detach_idx + 1])
            return (0, '', '')

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=SAME_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_spy_run),
        ):
            asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert len(probe_paths) == 1, f'Expected exactly 1 worktree add call; got: {probe_paths}'
        probe_path = Path(probe_paths[0])

        # MUST be a direct child of worktree_base with the '_mainprobe-' prefix.
        # This pins the environment-parity invariant: task worktrees live at
        # worktree_base/<name> and resolve node_modules / repo-root installs by
        # upward traversal that reaches project_root.  A probe at an independent
        # mkdtemp path (old behaviour: /tmp/df-mainprobe-xxx/probe) cannot reach
        # project_root via upward traversal, so inherited TS/compile breaks surface
        # a different signature ('Cannot find module') and the guard silently never fires.
        assert probe_path.parent == mock_git_ops.worktree_base, (
            f'Probe path {probe_path!r} must be a direct child of '
            f'worktree_base={mock_git_ops.worktree_base} (not a sub-directory of some other dir). '
            f'Actual parent: {probe_path.parent}'
        )
        assert probe_path.name.startswith('_mainprobe-'), (
            f"Probe dir name {probe_path.name!r} must start with '_mainprobe-' "
            f"(distinct from '_merge-*' so the disk-pressure prune never reclaims it mid-run)"
        )
        # Belt check: the probe is NOT the task worktree itself or a sub-path of it
        assert probe_path != worktree, f'Probe must differ from task worktree {worktree}'


# ---------------------------------------------------------------------------
# Test 6 — step-19: integration test with a REAL git repo and a REAL GitOps
# ---------------------------------------------------------------------------


class TestVerifyFailureIsPreexistingIntegration:
    """Step-19: integration test — real git + real GitOps; only run_scoped_verification stubbed.

    This is the test that would have caught the /tmp placement bug: it exercises
    a real ``git worktree add`` (not mocked), so the probe path must physically
    live under git_ops.worktree_base for it to succeed.  A /tmp path would fail
    to resolve node_modules upward and surface a wrong signature; this test
    asserts the probe actually exists on disk inside worktree_base during verify.
    """

    def test_real_git_probe_lifecycle(self, tmp_path: Path) -> None:
        """Real git repo: probe created under worktree_base, deregistered after, task-wt intact."""
        from orchestrator import verify as verify_module
        from orchestrator.config import GitConfig, OrchestratorConfig
        from orchestrator.git_ops import GitOps

        # ── Set up a real git repo ──────────────────────────────────────────
        project_root = tmp_path / 'repo'
        project_root.mkdir()
        for cmd in [
            ['git', 'init', '-b', 'main'],
            ['git', 'config', 'user.email', 'test@test.com'],
            ['git', 'config', 'user.name', 'Test'],
        ]:
            subprocess.run(cmd, cwd=project_root, check=True, capture_output=True)
        (project_root / 'file.txt').write_text('hello')
        subprocess.run(['git', 'add', '.'], cwd=project_root, check=True, capture_output=True)
        subprocess.run(
            ['git', 'commit', '-m', 'init'], cwd=project_root, check=True, capture_output=True,
        )

        # Record the real main SHA before the probe runs
        main_sha_before = subprocess.run(
            ['git', 'rev-parse', 'main'], cwd=project_root, capture_output=True, text=True,
        ).stdout.strip()

        # ── Construct real GitOps ────────────────────────────────────────────
        config = OrchestratorConfig(
            project_root=project_root,
            max_concurrent_tasks=1,
            git=GitConfig(
                main_branch='main',
                branch_prefix='task/',
                remote='origin',
                worktree_dir='.worktrees',
            ),
        )
        git_ops = GitOps(config.git, project_root)

        # Create a task worktree directory (placeholder; helper reads its path, not content)
        task_wt = git_ops.worktree_base / 'task-123'
        task_wt.mkdir(parents=True, exist_ok=True)

        # ── Stub ONLY run_scoped_verification ────────────────────────────────
        # The stub asserts from within that the probe physically exists on disk
        # and is under worktree_base — exactly what the /tmp-path bug prevented.
        probe_worktrees_seen: list[Path] = []

        async def _stub_verify(worktree_arg: Path, *args, **kwargs) -> VerifyResult:
            # Probe must exist on disk (git worktree add created it)
            assert worktree_arg.exists(), (
                f'Probe worktree {worktree_arg} must physically exist during verify; '
                f'a /tmp path may fail git worktree add for the same git repo'
            )
            # Probe must be under worktree_base for env-parity
            assert worktree_arg.is_relative_to(git_ops.worktree_base), (
                f'Probe {worktree_arg} must be under worktree_base={git_ops.worktree_base}'
            )
            probe_worktrees_seen.append(worktree_arg)
            return SAME_RESULT

        with patch.object(verify_module, 'run_scoped_verification', side_effect=_stub_verify):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    task_wt, config, [], ['file.txt'], FAILING_RESULT, git_ops,
                    role='task',
                )
            )

        # (a) Helper returns (True, main_sha_before)
        is_preexisting, probe_sha = result
        assert is_preexisting, f'Expected (True, ...) — same signature on main; got {result!r}'
        assert probe_sha == main_sha_before, (
            f'Returned sha {probe_sha!r} must match real main SHA {main_sha_before!r}'
        )

        # (b) Probe dir is gone after return; git worktree list shows no _mainprobe-* leftover
        assert len(probe_worktrees_seen) == 1, 'Exactly one probe verify call expected'
        probe_path = probe_worktrees_seen[0]
        assert not probe_path.exists(), (
            f'Probe dir {probe_path} must be removed by cleanup (git worktree remove + rmtree)'
        )
        wt_list = subprocess.run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=project_root, capture_output=True, text=True,
        ).stdout
        assert '_mainprobe-' not in wt_list, (
            f'No _mainprobe-* worktrees should remain registered after cleanup:\n{wt_list}'
        )

        # (c) main SHA unchanged — helper never modified the repo state
        main_sha_after = subprocess.run(
            ['git', 'rev-parse', 'main'], cwd=project_root, capture_output=True, text=True,
        ).stdout.strip()
        assert main_sha_after == main_sha_before, (
            f'main SHA changed from {main_sha_before} to {main_sha_after}; '
            f'helper must never modify the repo or task worktree'
        )


# ---------------------------------------------------------------------------
# Test 7 — task 2567: probe warm-seeds its target/ via ephemeral_worktree
# ---------------------------------------------------------------------------


class TestVerifyFailureProbeWarmSeed:
    """task 2567: the probe's ephemeral_worktree call passes warm_seed=True
    (CoW-seeding target/ from the shared warm-lane base instead of a cold
    from-scratch build), stays in the warm verify-timeout tier (no .task/,
    is_merge_verify not forced True), and degrades fail-soft to cold on a
    seed fault without changing the verdict.

    RED today: verify.py's probe CM call passes no warm_seed kwarg, so the
    spy sees warm_seed absent (falls back to ephemeral_worktree's own
    warm_seed=False default) instead of True.
    """

    def test_probe_calls_ephemeral_worktree_with_warm_seed_true(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=SAME_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
            patch.object(
                git_ops, 'ephemeral_worktree', wraps=git_ops.ephemeral_worktree,
            ) as spied_cm,
        ):
            asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, git_ops,
                    role='task',
                )
            )

        assert spied_cm.call_count == 1, (
            f'expected exactly 1 ephemeral_worktree call; got {spied_cm.call_count}'
        )
        call_args = spied_cm.call_args.args
        call_kwargs = spied_cm.call_args.kwargs
        assert call_args and call_args[0] is WorktreeKind.MAIN_PROBE, (
            f'expected the probe to mint a MAIN_PROBE-kind worktree; got args={call_args!r}'
        )
        assert call_kwargs.get('warm_seed') is True, (
            f'expected verify_failure_is_preexisting_on_main to call '
            f'ephemeral_worktree(..., warm_seed=True); got kwargs={call_kwargs!r}'
        )

    def test_probe_stays_in_warm_timeout_tier(self, tmp_path: Path) -> None:
        """Warm-tier regression: no .task/ dir and is_merge_verify is not
        forced True, so the probe resolves the WARM verify-timeout budget
        (matching its now-warm-seeded build) rather than the cold one."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        captured: dict[str, object] = {}

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        async def _capturing_verify(worktree_arg, *args, **kwargs) -> VerifyResult:
            captured['worktree'] = worktree_arg
            captured['kwargs'] = kwargs
            return SAME_RESULT

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_capturing_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, git_ops,
                    role='task',
                )
            )

        assert 'worktree' in captured, 'expected run_scoped_verification to have been called'
        captured_worktree = captured['worktree']
        assert isinstance(captured_worktree, Path)
        assert verify_module._is_verify_cold(captured_worktree, None) is False, (
            'expected the probe worktree (no .task/ dir) to resolve WARM in '
            '_is_verify_cold — a future edit must not flip this to cold'
        )
        captured_kwargs = captured['kwargs']
        assert isinstance(captured_kwargs, dict)
        assert captured_kwargs.get('is_merge_verify') is not True, (
            'expected the probe to NOT force is_merge_verify=True (that would '
            'push it onto the cold verify-timeout tier)'
        )

    def test_probe_verdict_unchanged_when_seed_fails_soft(self, tmp_path: Path) -> None:
        """End-to-end fail-soft: base resolvable OK on disk, but
        _seed_warm_lane itself faults (rc=75) — the probe must still
        degrade to cold and produce the SAME verdict as before this task
        (same-signature main -> (True, MAIN_SHA))."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        # A resolvable warm base on disk (OK), so the seed subprocess is
        # actually attempted rather than short-circuited by the base gate.
        base = git_ops.warm_lane_base_target_path
        base.mkdir(parents=True, exist_ok=True)
        (base / 'sentinel').write_text('base content')

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=SAME_RESULT)),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
            patch.object(git_ops, '_seed_warm_lane', new=AsyncMock(return_value=75)) as mock_seed,
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, git_ops,
                    role='task',
                )
            )

        mock_seed.assert_awaited_once()
        assert result == (True, MAIN_SHA), (
            f'expected the verdict to be unchanged by a seed fault '
            f'(fail-soft to cold); got {result!r}'
        )


# ---------------------------------------------------------------------------
# Test 8 — step-11 (task μ, verify-scope-inversion-prd.md): pure baseline-diff
#          helpers, diff_new_failures / is_wholly_preexisting — the decision
#          core of B1.  Unlike the rest of this file these are plain
#          synchronous unit tests: no worktree, no GitOps, no async — the
#          helpers are pure set operations over failing-test-id iterables.
# ---------------------------------------------------------------------------


class TestBaselineDiffHelpers:
    """diff_new_failures(branch, baseline) is set difference (branch - baseline);
    is_wholly_preexisting(branch, baseline) is True iff branch is non-empty and
    every id in branch also appears in baseline."""

    def test_diff_new_failures_is_set_difference(self) -> None:
        from orchestrator.verify import diff_new_failures

        assert diff_new_failures(['x::1', 'y::2'], ['x::1']) == frozenset({'y::2'})

    def test_diff_new_failures_row4_shape(self) -> None:
        """row-4: branch={X,Y}, baseline={X} -> new={Y} (mixed: one new id, one preexisting)."""
        from orchestrator.verify import diff_new_failures

        assert diff_new_failures({'X', 'Y'}, {'X'}) == frozenset({'Y'})

    def test_diff_new_failures_row5_shape(self) -> None:
        """row-5: branch={X}, baseline={X,Z} -> new=set() (branch wholly covered by baseline)."""
        from orchestrator.verify import diff_new_failures

        assert diff_new_failures({'X'}, {'X', 'Z'}) == frozenset()

    def test_diff_new_failures_empty_branch_is_empty(self) -> None:
        from orchestrator.verify import diff_new_failures

        assert diff_new_failures([], ['X']) == frozenset()

    def test_is_wholly_preexisting_true_for_row5_shape(self) -> None:
        """row-5: branch subset-of baseline and branch non-empty -> True."""
        from orchestrator.verify import is_wholly_preexisting

        assert is_wholly_preexisting({'X'}, {'X', 'Z'}) is True

    def test_is_wholly_preexisting_true_when_baseline_exactly_matches(self) -> None:
        from orchestrator.verify import is_wholly_preexisting

        assert is_wholly_preexisting({'X'}, {'X'}) is True

    def test_is_wholly_preexisting_false_for_row4_shape(self) -> None:
        """row-4: branch has a new id (Y) absent from baseline -> False."""
        from orchestrator.verify import is_wholly_preexisting

        assert is_wholly_preexisting({'X', 'Y'}, {'X'}) is False

    def test_is_wholly_preexisting_false_when_branch_has_any_id_absent_from_baseline(self) -> None:
        from orchestrator.verify import is_wholly_preexisting

        assert is_wholly_preexisting({'a::1', 'b::2'}, {'a::1'}) is False

    def test_is_wholly_preexisting_false_for_empty_branch(self) -> None:
        """An empty branch (no failures at all) is trivially False -- nothing to attribute."""
        from orchestrator.verify import is_wholly_preexisting

        assert is_wholly_preexisting([], ['X', 'Y']) is False


# ---------------------------------------------------------------------------
# Test 9 — step-13 (task μ, verify-scope-inversion-prd.md): per-main-SHA
#          baseline cache + probe — seed_main_baseline / main_baseline_failing_ids.
# ---------------------------------------------------------------------------


async def _fake_git_run(cmd, **kwargs):
    return (0, '', '')


class TestMainBaselineFailingIds:
    """seed_main_baseline seeds the cache for free (B2, every successful gate
    run); main_baseline_failing_ids is cache-first and probes (ONE full-suite,
    merge-role run, no task_files scoping) only on a genuine miss."""

    @pytest.fixture(autouse=True)
    def _clear_baseline_cache(self):
        """Scoped to this class only — the cache doesn't exist before step-14
        lands, so an autouse fixture at module scope would error out every
        already-passing test in this file during this step's RED phase."""
        from orchestrator.verify import _BASELINE_FAILING_IDS_CACHE
        _BASELINE_FAILING_IDS_CACHE.clear()
        yield
        _BASELINE_FAILING_IDS_CACHE.clear()

    def test_seeded_baseline_is_returned_without_probing(self, tmp_path: Path) -> None:
        """seed_main_baseline(sha, ids) primes the cache; a subsequent
        main_baseline_failing_ids for that sha must be served from cache —
        run_scoped_verification/ephemeral_worktree must NOT be invoked."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        verify_module.seed_main_baseline(MAIN_SHA, frozenset())

        async def _explode(*args, **kwargs):
            raise AssertionError('probe must not run on a cache hit')

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_explode),
            patch.object(git_ops, 'ephemeral_worktree', side_effect=_explode),
        ):
            result = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )

        assert result == frozenset(), f'expected the seeded (empty) baseline; got {result!r}'

    def test_cache_miss_probes_once_full_suite_merge_role_and_caches(self, tmp_path: Path) -> None:
        """A cold sha invokes exactly ONE probe — full-suite (no task_files
        scoping) and merge-role — and the result is cached: a second call
        for the same sha does not re-probe."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        probe_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', failing_test_ids=['m::1'],
        )
        probe_calls: list[dict] = []

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            probe_calls.append(kwargs)
            return probe_result

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            result = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )
            assert result == frozenset({'m::1'}), (
                f'expected the probe-derived id set; got {result!r}'
            )
            assert len(probe_calls) == 1, f'expected exactly 1 probe call; got {len(probe_calls)}'
            assert probe_calls[0].get('role') == 'merge', (
                f"expected a merge-role probe; got kwargs={probe_calls[0]!r}"
            )
            assert not probe_calls[0].get('task_files'), (
                f'expected no task_files scoping (full-suite); got kwargs={probe_calls[0]!r}'
            )

            # Second call for the SAME sha: served from cache, no re-probe.
            result2 = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )
        assert result2 == frozenset({'m::1'})
        assert len(probe_calls) == 1, 'second call must be served from cache, no re-probe'

    def test_probe_yielding_no_failing_test_ids_degrades_to_none_and_is_not_cached(
        self, tmp_path: Path,
    ) -> None:
        """A probe result with failing_test_ids=None (OPAQUE / unreadable junit)
        degrades to None (B3) and must NOT be cached — a transient hiccup
        shouldn't pin a falsely-empty baseline for the SHA's life."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        opaque_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='opaque failure', failing_test_ids=None,
        )
        probe_calls: list[dict] = []

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            probe_calls.append(kwargs)
            return opaque_result

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            result = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, 'anothersha')
            )
            assert result is None, (
                f'expected degrade (None) when the probe yields no junit ids; got {result!r}'
            )

            # Not cached: a second call for the same sha must probe again.
            asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, 'anothersha')
            )
        assert len(probe_calls) == 2, (
            f'a None probe result must not be cached — expected a re-probe; '
            f'got {len(probe_calls)} call(s)'
        )

    @staticmethod
    def _probe_main_twice(
        tmp_path: Path, probe_result: VerifyResult,
    ) -> tuple[frozenset[str] | None, int]:
        """The first answer for MAIN_SHA, and how many probes two asks made."""
        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        probe_calls: list[dict] = []

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            probe_calls.append(kwargs)
            return probe_result

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            first = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )
            asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )
        return first, len(probe_calls)

    @pytest.mark.parametrize('host_category', sorted(INFRA_TRANSIENT_CATEGORIES))
    @pytest.mark.parametrize(
        'recorded_as',
        [
            pytest.param(
                lambda host: ('test_failure', ['test_failure', host]),
                id='behind-a-test-failure-leg',
            ),
            pytest.param(lambda host: (host, None), id='run-category-only'),
        ],
    )
    def test_a_probe_that_hit_a_host_failure_is_unconfirmable_and_not_cached(
        self, tmp_path: Path, host_category: str, recorded_as,
    ) -> None:
        category, leg_categories = recorded_as(str(host_category))
        host_hit = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='main side', failing_test_ids=['m::1'],
            category=category, failing_leg_categories=leg_categories,
        )

        answer, probes = self._probe_main_twice(tmp_path, host_hit)

        assert answer is None
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset()
        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) is None
        assert probes == 2

    def test_a_red_probe_with_only_code_verdict_legs_is_cached(self, tmp_path: Path) -> None:
        code_red = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='main side', failing_test_ids=['m::1'],
            category='test_failure', failing_leg_categories=['test_failure', 'lint_error'],
        )

        answer, probes = self._probe_main_twice(tmp_path, code_red)

        assert answer == frozenset({'m::1'})
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset({'m::1'})
        assert probes == 1

    # Task 5627: a SHA is immutable, so its baseline is valid for as long as
    # that SHA can be main's tip. The cache is bounded by recency, not by a
    # wall-clock TTL.

    @staticmethod
    def _probe_recorder(calls: list[str]):
        def _explode(*args, **kwargs):
            calls.append('probe')
            raise AssertionError('probe must not run on a cache hit')

        return _explode

    def test_cache_is_bounded_by_recency(self) -> None:
        from orchestrator import verify as verify_module

        for n in range(1000):
            verify_module.seed_main_baseline(f'sha-{n:04d}', frozenset())

        assert verify_module.cached_main_baseline_failing_ids('sha-0000') is None
        assert verify_module.cached_main_baseline_failing_ids('sha-0999') == frozenset()
        assert verify_module.cached_main_baseline_failing_ids('sha-0998') == frozenset()

    def test_a_baseline_in_use_survives_a_stream_of_new_seeds(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        verify_module.seed_main_baseline('hot', frozenset({'h::1'}))
        probe_calls: list[str] = []

        async def _read_hot_between_seeds() -> list[frozenset[str] | None]:
            answers = []
            for n in range(1000):
                verify_module.seed_main_baseline(f'fresh-{n:04d}', frozenset())
                answers.append(
                    await verify_module.main_baseline_failing_ids(config, [], git_ops, 'hot')
                )
            return answers

        with (
            patch.object(
                verify_module, 'run_scoped_verification',
                side_effect=self._probe_recorder(probe_calls),
            ),
            patch.object(
                git_ops, 'ephemeral_worktree', side_effect=self._probe_recorder(probe_calls),
            ),
        ):
            answers = asyncio.run(_read_hot_between_seeds())

        assert probe_calls == []
        assert set(answers) == {frozenset({'h::1'})}
        assert verify_module.cached_main_baseline_failing_ids('hot') == frozenset({'h::1'})


# ---------------------------------------------------------------------------
# Task 5627: main_baseline_failing_ids(..., red_module_prefixes=...) probes
# main only for the red modules it does not already know, each with its
# registered (unchanged) command, all inside ONE MAIN_PROBE worktree.
# ---------------------------------------------------------------------------

@pytest.fixture
def main_probe(tmp_path: Path):
    harness = MainProbeHarness(_make_config(tmp_path), MAIN_SHA, tmp_path / 'main-probe')
    with harness.patched():
        yield harness


class TestMainBaselineRedModuleProbe:
    """Each red module's main-side verdict is probed at most once per SHA,
    with the command the branch gate ran, never an id-selected one."""

    def test_only_the_red_module_is_probed_with_its_registered_command(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.main_ids = {'B': ['b1']}

        assert main_probe.baseline('B') == frozenset({'b1'})

        assert main_probe.worktrees == [(WorktreeKind.MAIN_PROBE, MAIN_SHA, True)]
        [(module_config, kwargs)] = main_probe.module_runs
        assert module_config == PROBE_MODULES['B']
        assert module_config.test_command == 'pytest b/tests'
        assert kwargs.get('role') == 'merge'
        assert kwargs.get('max_retries') == 0
        assert kwargs.get('is_merge_verify') is not True
        assert main_probe.whole_tree_runs == []

    def test_a_known_module_is_not_probed_again(self, main_probe: MainProbeHarness) -> None:
        main_probe.main_ids = {'B': ['b1'], 'C': ['c1']}
        main_probe.baseline('B')

        assert main_probe.baseline('B') == frozenset({'b1'})
        assert main_probe.probed_prefixes() == ['B']
        assert len(main_probe.worktrees) == 1

        assert main_probe.baseline('B', 'C') == frozenset({'b1', 'c1'})
        assert main_probe.probed_prefixes() == ['B', 'C']
        assert len(main_probe.worktrees) == 2

    def test_red_modules_share_one_worktree_and_their_ids_are_unioned(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.main_ids = {'A': ['a1'], 'C': ['c1', 'c2']}

        assert main_probe.baseline('A', 'C') == frozenset({'a1', 'c1', 'c2'})

        assert sorted(main_probe.probed_prefixes()) == ['A', 'C']
        assert len(main_probe.worktrees) == 1

    def test_a_whole_tree_seed_answers_without_probing(self, main_probe: MainProbeHarness) -> None:
        verify_module.seed_main_baseline(MAIN_SHA, frozenset())

        assert main_probe.baseline('B') == frozenset()
        assert main_probe.worktrees == []
        assert main_probe.module_runs == []

    def test_no_red_module_needs_no_probe(self, main_probe: MainProbeHarness) -> None:
        assert main_probe.baseline() == frozenset()
        assert main_probe.worktrees == []
        assert main_probe.module_runs == []
        assert main_probe.whole_tree_runs == []

    def test_an_unregistered_prefix_falls_back_to_the_whole_tree_probe(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.whole_tree_ids = ['m::1']

        assert main_probe.baseline('__fallback__') == frozenset({'m::1'})

        [whole_tree_run] = main_probe.whole_tree_runs
        assert whole_tree_run.get('role') == 'merge'
        assert not whole_tree_run.get('task_files')
        assert main_probe.module_runs == []
        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) == frozenset({'m::1'})

    def test_a_module_that_collects_nothing_degrades_and_is_not_cached(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.main_ids = {'B': None, 'C': ['c1']}

        assert main_probe.baseline('B') is None
        assert main_probe.baseline('B') is None
        assert main_probe.probed_prefixes() == ['B', 'B']

        assert main_probe.baseline('B', 'C') is None
        probes_so_far = len(main_probe.module_runs)
        assert main_probe.baseline('C') == frozenset({'c1'})
        assert len(main_probe.module_runs) == probes_so_far

    def test_a_probe_that_raises_degrades_and_caches_nothing(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.main_ids = {'B': RuntimeError('probe blew up')}

        assert main_probe.baseline('B') is None
        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) is None
        assert main_probe.baseline('B') is None
        assert main_probe.probed_prefixes() == ['B', 'B']

    @pytest.mark.parametrize(
        ('c_outcome', 'c_leg_categories'),
        [
            pytest.param(['c1'], ['test_failure', 'env_transient'], id='with-junit'),
            pytest.param(None, ['env_transient'], id='no-junit'),
        ],
    )
    def test_a_host_failure_in_any_probed_module_leaves_the_whole_probe_uncached(
        self, main_probe: MainProbeHarness,
        c_outcome: list[str] | None, c_leg_categories: list[str],
    ) -> None:
        main_probe.main_ids = {'B': ['b1'], 'C': c_outcome}
        main_probe.leg_categories = {'C': c_leg_categories}

        assert main_probe.baseline('B', 'C') is None
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset()
        assert verify_module.cached_main_baseline_failing_ids(
            MAIN_SHA, red_module_prefixes=frozenset({'B'}),
        ) is None

        main_probe.baseline('B', 'C')
        assert sorted(main_probe.probed_prefixes()) == ['B', 'B', 'C', 'C']

    def test_the_peek_answers_only_scopes_it_knows_completely(
        self, main_probe: MainProbeHarness,
    ) -> None:
        peek = verify_module.cached_main_baseline_failing_ids
        main_probe.main_ids = {'B': ['b1']}
        assert peek(MAIN_SHA) is None
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B'})) is None
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset()

        main_probe.baseline('B')

        assert peek(MAIN_SHA) is None
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B'})) == frozenset({'b1'})
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B', 'C'})) is None
        assert peek(MAIN_SHA, red_module_prefixes=frozenset()) == frozenset()
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset({'b1'})

    def test_a_whole_tree_seed_answers_every_scope(self) -> None:
        peek = verify_module.cached_main_baseline_failing_ids
        verify_module.seed_main_baseline(MAIN_SHA, frozenset({'w'}))

        assert peek(MAIN_SHA) == frozenset({'w'})
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B'})) == frozenset({'w'})
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B', 'C'})) == frozenset({'w'})
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset({'w'})

    def test_a_degraded_module_leaves_its_scope_unknown(
        self, main_probe: MainProbeHarness,
    ) -> None:
        peek = verify_module.cached_main_baseline_failing_ids
        main_probe.main_ids = {'B': None, 'C': ['c1']}

        main_probe.baseline('B', 'C')

        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'B', 'C'})) is None
        assert peek(MAIN_SHA, red_module_prefixes=frozenset({'C'})) == frozenset({'c1'})
        assert verify_module.known_failing_ids_on_main(MAIN_SHA) == frozenset({'c1'})

    def test_without_red_modules_the_whole_tree_probe_runs(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.whole_tree_ids = ['w1']

        served = asyncio.run(verify_module.main_baseline_failing_ids(
            main_probe.config, list(PROBE_MODULES.values()), main_probe.git_ops, MAIN_SHA,
        ))

        assert served == frozenset({'w1'})
        assert len(main_probe.whole_tree_runs) == 1
        assert main_probe.module_runs == []

    def test_concurrent_probes_of_one_sha_keep_each_others_modules(
        self, main_probe: MainProbeHarness,
    ) -> None:
        main_probe.main_ids = {'B': ['b1'], 'C': ['c1']}
        b_entered, b_release = main_probe.hold('B')

        async def _probe_c_while_b_runs() -> tuple[frozenset[str] | None, ...]:
            b_probe = asyncio.create_task(main_probe.probe('B'))
            await b_entered.wait()
            c_answer = await main_probe.probe('C')
            b_release.set()
            return c_answer, await b_probe

        assert asyncio.run(_probe_c_while_b_runs()) == (frozenset({'c1'}), frozenset({'b1'}))
        assert verify_module.cached_main_baseline_failing_ids(
            MAIN_SHA, red_module_prefixes=frozenset({'B', 'C'}),
        ) == frozenset({'b1', 'c1'})

    def test_a_seed_landing_mid_probe_is_kept(self, main_probe: MainProbeHarness) -> None:
        main_probe.main_ids = {'B': ['b1']}
        b_entered, b_release = main_probe.hold('B')

        async def _seed_while_b_runs() -> None:
            b_probe = asyncio.create_task(main_probe.probe('B'))
            await b_entered.wait()
            verify_module.seed_main_baseline(MAIN_SHA, frozenset({'w'}))
            b_release.set()
            await b_probe

        asyncio.run(_seed_while_b_runs())

        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) == frozenset({'w'})


class TestRedModulePrefixesOf:
    """The modules holding a result's red ids, or None when the result's
    module attribution does not account for every red id."""

    @pytest.mark.parametrize(
        ('failing_test_ids', 'by_module', 'expected'),
        [
            pytest.param(['b1'], {'A': [], 'B': ['b1']}, frozenset({'B'}), id='one-red-module'),
            pytest.param(['b1'], None, None, id='no-attribution'),
            pytest.param(None, {'B': ['b1']}, None, id='no-failing-ids'),
            pytest.param(['b1', 'zz'], {'B': ['b1']}, None, id='an-id-no-module-owns'),
            pytest.param([], {'A': []}, frozenset(), id='no-red-ids'),
        ],
    )
    def test_red_module_prefixes_of(
        self,
        failing_test_ids: list[str] | None,
        by_module: dict[str, list[str]] | None,
        expected: frozenset[str] | None,
    ) -> None:
        result = VerifyResult(
            passed=not failing_test_ids, test_output='', lint_output='', type_output='',
            summary='branch side', failing_test_ids=failing_test_ids,
            failing_test_ids_by_module=by_module,
        )

        assert verify_module.red_module_prefixes_of(result) == expected


class TestPreexistingForkProbesOnlyRedModules:
    """The classifier's baseline-diff fork asks main only about the modules
    that hold the branch's red ids, read from the branch result's structured
    module attribution; ids it cannot attribute fall back to the whole tree."""

    @staticmethod
    def _branch_red(
        failing_test_ids: list[str], by_module: dict[str, list[str]] | None,
    ) -> VerifyResult:
        return VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', failing_test_ids=failing_test_ids,
            failing_test_ids_by_module=by_module,
        )

    @staticmethod
    def _classify(
        main_probe: MainProbeHarness, tmp_path: Path, failing_result: VerifyResult,
    ) -> tuple[bool, str]:
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        return asyncio.run(verify_module.verify_failure_is_preexisting_on_main(
            worktree, main_probe.config, list(PROBE_MODULES.values()),
            ['b/src/x.py'], failing_result, main_probe.git_ops,
            role='merge',
        ))

    def test_red_ids_wholly_on_main_in_their_one_module(
        self, main_probe: MainProbeHarness, tmp_path: Path,
    ) -> None:
        main_probe.main_ids = {'B': ['b1', 'b2']}
        branch = self._branch_red(['b1'], {'A': [], 'B': ['b1'], 'C': []})

        assert self._classify(main_probe, tmp_path, branch) == (True, MAIN_SHA)
        assert main_probe.probed_prefixes() == ['B']

    def test_a_red_id_main_does_not_have_blames_the_branch(
        self, main_probe: MainProbeHarness, tmp_path: Path,
    ) -> None:
        main_probe.main_ids = {'B': []}
        branch = self._branch_red(['b1'], {'A': [], 'B': ['b1'], 'C': []})

        assert self._classify(main_probe, tmp_path, branch) == (False, '')
        assert main_probe.probed_prefixes() == ['B']

    def test_two_red_modules_are_answered_by_their_union(
        self, main_probe: MainProbeHarness, tmp_path: Path,
    ) -> None:
        main_probe.main_ids = {'A': ['a1'], 'C': ['c1']}
        branch = self._branch_red(['a1', 'c1'], {'A': ['a1'], 'C': ['c1']})

        assert self._classify(main_probe, tmp_path, branch) == (True, MAIN_SHA)
        assert sorted(main_probe.probed_prefixes()) == ['A', 'C']
        assert len(main_probe.worktrees) == 1

    @pytest.mark.parametrize(
        ('failing_test_ids', 'by_module'),
        [
            pytest.param(['x'], None, id='no-attribution'),
            pytest.param(['b1', 'zz'], {'B': ['b1']}, id='an-id-no-module-owns'),
            pytest.param(['f1'], {'__fallback__': ['f1']}, id='unregistered-prefix'),
        ],
    )
    def test_unattributable_red_ids_fall_back_to_the_whole_tree_probe(
        self,
        main_probe: MainProbeHarness,
        tmp_path: Path,
        failing_test_ids: list[str],
        by_module: dict[str, list[str]] | None,
    ) -> None:
        main_probe.whole_tree_ids = failing_test_ids
        branch = self._branch_red(failing_test_ids, by_module)

        assert self._classify(main_probe, tmp_path, branch) == (True, MAIN_SHA)
        [whole_tree_run] = main_probe.whole_tree_runs
        assert whole_tree_run.get('role') == 'merge'
        assert not whole_tree_run.get('task_files')
        assert main_probe.module_runs == []

    def test_a_red_with_no_failing_ids_needs_no_probe(
        self, main_probe: MainProbeHarness, tmp_path: Path,
    ) -> None:
        branch = self._branch_red([], {'A': []})

        assert self._classify(main_probe, tmp_path, branch) == (False, '')
        assert main_probe.worktrees == []
        assert main_probe.module_runs == []
        assert main_probe.whole_tree_runs == []


# ---------------------------------------------------------------------------
# Test 10 — step-15 (task μ, verify-scope-inversion-prd.md): the baseline-diff
#           fork of verify_failure_is_preexisting_on_main.  When
#           failing_result.failing_test_ids is not None, the helper decides
#           via main_baseline_failing_ids + is_wholly_preexisting instead of
#           probing main and comparing (category, cause_hint).  A None
#           baseline (degrade, B3) falls through to the legacy probe path;
#           failing_test_ids=None always takes the legacy path unchanged.
# ---------------------------------------------------------------------------


class TestVerifyFailureIsPreexistingBaselineDiffFork:
    """Step-15: baseline-diff decision core wired into the shared classifier.

    Each test stubs out main_baseline_failing_ids AND run_scoped_verification
    (the legacy probe's engine) as separate AsyncMocks so assertions can pin
    exactly which path ran, rather than relying on the returned (bool, str)
    tuple alone — a swallowed-exception fallback could otherwise coincidentally
    reproduce the expected tuple for the wrong reason.
    """

    def _run(
        self, tmp_path: Path, failing_result: VerifyResult, baseline: object,
    ) -> tuple[tuple[bool, str], AsyncMock, AsyncMock]:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        baseline_mock = AsyncMock(return_value=baseline)
        # A legacy-probe stub that would produce a DEFINITE, DIFFERENT verdict
        # if wrongly invoked — so an accidental fallthrough to the legacy path
        # can't coincidentally reproduce the expected baseline-diff verdict.
        legacy_probe_mock = AsyncMock(return_value=DIFFERENT_RESULT)

        with (
            patch.object(verify_module, 'main_baseline_failing_ids', new=baseline_mock),
            patch.object(verify_module, 'run_scoped_verification', new=legacy_probe_mock),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, mock_git_ops,
                    role='merge',
                )
            )
        return result, baseline_mock, legacy_probe_mock

    def test_branch_wholly_subset_of_baseline_returns_true_and_skips_legacy_probe(
        self, tmp_path: Path,
    ) -> None:
        """row-5 shape: branch={X} subset of baseline={X,Z} -> (True, main_sha);
        the legacy category+cause_hint probe must NOT run."""
        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', failing_test_ids=['X'],
        )
        result, baseline_mock, legacy_probe_mock = self._run(
            tmp_path, failing_result, frozenset({'X', 'Z'}),
        )
        assert result == (True, MAIN_SHA), (
            f'branch wholly covered by baseline must route MAIN_HEALTH_RED -> '
            f'(True, main_sha); got {result!r}'
        )
        baseline_mock.assert_awaited_once()
        legacy_probe_mock.assert_not_awaited()

    def test_branch_with_new_id_returns_false_and_skips_legacy_probe(
        self, tmp_path: Path,
    ) -> None:
        """row-4 shape: branch={X,Y}, baseline={X} -> new id Y present -> (False, '');
        the legacy category+cause_hint probe must NOT run."""
        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', failing_test_ids=['X', 'Y'],
        )
        result, baseline_mock, legacy_probe_mock = self._run(
            tmp_path, failing_result, frozenset({'X'}),
        )
        assert result == (False, ''), (
            f"branch with a new id not on main must blame the branch -> (False, ''); got {result!r}"
        )
        baseline_mock.assert_awaited_once()
        legacy_probe_mock.assert_not_awaited()

    def test_baseline_none_falls_back_to_legacy_probe_path(self, tmp_path: Path) -> None:
        """A None baseline (degrade signal, B3) must fall through to today's
        category+cause_hint probe — NOT short-circuit to (False, '')."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='',
            type_output='error TS2769: foo.tsx:12',
            summary='TS2769 compile_error', cause_hint='error TS2769: foo.tsx:12',
            category='compile_error', failing_test_ids=['X'],
        )

        baseline_mock = AsyncMock(return_value=None)
        legacy_probe_mock = AsyncMock(return_value=SAME_RESULT)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'main_baseline_failing_ids', new=baseline_mock),
            patch.object(verify_module, 'run_scoped_verification', new=legacy_probe_mock),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, mock_git_ops,
                    role='merge',
                )
            )

        assert result == (True, MAIN_SHA), (
            f'a None baseline must degrade to the legacy probe path (same '
            f'signature reproduces on main -> True); got {result!r}'
        )
        baseline_mock.assert_awaited_once()
        legacy_probe_mock.assert_awaited_once()

    def test_failing_test_ids_none_takes_legacy_path_unchanged(self, tmp_path: Path) -> None:
        """failing_test_ids=None (e.g. task-verify at workflow.py:5848) must take
        the EXISTING category+cause_hint path byte-identically; the new
        baseline-diff helper must not even be called."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        assert FAILING_RESULT.failing_test_ids is None  # sanity: legacy fixture shape

        baseline_mock = AsyncMock(return_value=frozenset())
        legacy_probe_mock = AsyncMock(return_value=SAME_RESULT)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        with (
            patch.object(verify_module, 'main_baseline_failing_ids', new=baseline_mock),
            patch.object(verify_module, 'run_scoped_verification', new=legacy_probe_mock),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='merge',
                )
            )

        assert result == (True, MAIN_SHA), (
            f'failing_test_ids=None must take the legacy probe path unchanged; got {result!r}'
        )
        baseline_mock.assert_not_awaited()
        legacy_probe_mock.assert_awaited_once()

    def test_baseline_diff_fork_never_reaches_the_isolated_flake_confirm_gate(
        self, tmp_path: Path,
    ) -> None:
        """(reviewer_comprehensive finding 6, task 3597 amendment) The
        isolated-rerun confirm gate (_main_probe_failure_is_isolated_flake)
        is scoped to the signature-comparison path only — the task-mu
        baseline-diff fork above must return BEFORE the gate is ever
        reached. Pins this by patching verify.run_verification (the gate's
        isolated-rerun engine) and asserting it is never awaited when a
        baseline is available and the branch is wholly preexisting, so a
        future refactor that moves the gate above this fork (or makes the
        fork fall through) cannot silently start paying for isolated
        re-runs on the merge_verify_breadth='full' path without a test
        failing here."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed', failing_test_ids=['X'],
        )
        baseline_mock = AsyncMock(return_value=frozenset({'X', 'Z'}))
        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)

        with (
            patch.object(verify_module, 'main_baseline_failing_ids', new=baseline_mock),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], failing_result, mock_git_ops,
                    role='merge',
                )
            )

        assert result == (True, MAIN_SHA), result
        baseline_mock.assert_awaited_once()
        isolated_rerun_mock.assert_not_awaited()


# ---------------------------------------------------------------------------
# task 3597: _main_probe_failure_is_isolated_flake — main-probe confirm gate
#
# verify._main_probe_failure_is_isolated_flake(probe_worktree, config,
# module_configs, main_result) -> list[str] | None
#
# Before verify_failure_is_preexisting_on_main returns (True, main_sha), this
# gate re-runs JUST the node-ids named in the MAIN PROBE's own failing output,
# in isolation (scoped + forced-serial + generous-timeout), inside the
# ALREADY-OPEN probe worktree pinned at main. A returned list[str] means every
# named test demonstrably passed in isolation — the caller MAY downgrade to
# (False, ''). None means every other (fail-safe) path — the caller keeps
# today's (True, main_sha) verdict.
# ---------------------------------------------------------------------------

PROBE_NODE_ID = 'tests/test_concurrent_verify_boundary.py::test_concurrent_verify_boundary'

LOAD_FLAKE_MAIN_RESULT = VerifyResult(
    passed=False,
    test_output=f'FAILED {PROBE_NODE_ID}\n[gw14] node down: Not properly terminated\n',
    lint_output='',
    type_output='',
    summary='test_failure',
    cause_hint=f'FAILED {PROBE_NODE_ID}',
    category='test_failure',
)

# On-disk layout materialized directly under the probe worktree (no real git
# checkout involved for these unit tests) so _group_node_ids_by_subproject's
# Path.exists() probes resolve PROBE_NODE_ID to the 'orchestrator' subproject.
_PROBE_CONFIRM_PROJECT_LAYOUT = {
    'orchestrator/tests/test_concurrent_verify_boundary.py': (
        'def test_concurrent_verify_boundary():\n    pass\n'
    ),
}


def _write_probe_layout(worktree: Path, layout: dict[str, str]) -> None:
    for relpath, content in layout.items():
        p = worktree / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


class TestMainProbeIsolatedFlakeConfirmGate:
    """step-1/step-3: verify._main_probe_failure_is_isolated_flake."""

    # -- step-1: POSITIVE path ---------------------------------------------

    def test_returns_node_ids_when_isolated_rerun_passes(self, tmp_path: Path) -> None:
        """All named failing tests pass on isolated re-run -> the confirmed
        node-id list, run against the SAME probe worktree (no second `git
        worktree add`).

        RED today: _main_probe_failure_is_isolated_flake does not exist.
        """
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        rv = AsyncMock(return_value=PASSING_RESULT)

        def _fail_if_called(cmd, **kwargs):
            raise AssertionError(
                f'orchestrator.git_ops._run should not be called (same-tree '
                f'gate, no second worktree) — got {cmd!r}'
            )

        with (
            patch.object(verify_module, 'run_verification', rv),
            patch('orchestrator.git_ops._run', side_effect=_fail_if_called),
        ):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, LOAD_FLAKE_MAIN_RESULT,
                    role='task',
                )
            )

        assert result == [PROBE_NODE_ID], f'Expected [{PROBE_NODE_ID!r}], got {result!r}'

        rv.assert_awaited_once()
        assert rv.call_args.args[0] == probe_worktree, (
            f'Expected run_verification against the SAME probe worktree '
            f'{probe_worktree}, got {rv.call_args.args[0]!r}'
        )
        called_mc = rv.call_args.args[2]
        assert '-p no:xdist' in called_mc.test_command, called_mc.test_command
        assert '-o addopts=' in called_mc.test_command, called_mc.test_command
        assert '--timeout 300' in called_mc.test_command, called_mc.test_command
        assert PROBE_NODE_ID in called_mc.test_command, called_mc.test_command
        assert called_mc.lint_command is None, called_mc.lint_command
        assert called_mc.type_check_command is None, called_mc.type_check_command

    # -- step-3: FAIL-SAFE (None) paths --------------------------------------

    def test_returns_none_when_isolated_rerun_still_fails(self, tmp_path: Path) -> None:
        """(a) Isolated re-run FAILS on every attempt -> None (fail-safe: the
        caller keeps today's preexisting verdict), and run_verification was
        awaited exactly _SWEEP_CONFIRM_MAX_ATTEMPTS times — the bounded retry
        from _run_isolated_confirm_group."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        still_failing = VerifyResult(
            passed=False,
            test_output=f'FAILED {PROBE_NODE_ID}\n',
            lint_output='',
            type_output='',
            summary='test_failure',
            cause_hint=f'FAILED {PROBE_NODE_ID}',
            category='test_failure',
        )
        rv = AsyncMock(return_value=still_failing)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, LOAD_FLAKE_MAIN_RESULT,
                    role='task',
                )
            )

        assert result is None, f'Expected None when isolated re-run still fails, got {result!r}'
        assert rv.await_count == verify_module._SWEEP_CONFIRM_MAX_ATTEMPTS, (
            f'Expected exactly {verify_module._SWEEP_CONFIRM_MAX_ATTEMPTS} attempts, '
            f'got {rv.await_count}'
        )

    def test_returns_none_when_no_recoverable_node_id(self, tmp_path: Path) -> None:
        """(b) main_result.test_output='' -> no extractable node-id -> None,
        and run_verification is NEVER awaited (the cheap early-out pays no
        subprocess)."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        opaque_main_result = VerifyResult(
            passed=False,
            test_output='',
            lint_output='',
            type_output='',
            summary='opaque_failure',
            cause_hint='opaque_failure',
            category='opaque_failure',
        )
        rv = AsyncMock(return_value=PASSING_RESULT)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, opaque_main_result,
                    role='task',
                )
            )

        assert result is None, f'Expected None (no recoverable node-id), got {result!r}'
        rv.assert_not_awaited()

    def test_returns_none_when_no_recoverable_node_id_lint_shaped(self, tmp_path: Path) -> None:
        """(b) variant: a lint/type-shaped failure (test_output='', a
        type_output naming a TS error) -> no extractable node-id -> None, and
        run_verification is NEVER awaited."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        lint_shaped_main_result = VerifyResult(
            passed=False,
            test_output='',
            lint_output='',
            type_output='error TS2769: foo.tsx:12',
            summary='TS2769 compile_error',
            cause_hint='error TS2769: foo.tsx:12',
            category='compile_error',
        )
        rv = AsyncMock(return_value=PASSING_RESULT)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, lint_shaped_main_result,
                    role='task',
                )
            )

        assert result is None, f'Expected None (no recoverable node-id), got {result!r}'
        rv.assert_not_awaited()

    def test_returns_none_when_node_id_unmappable(self, tmp_path: Path) -> None:
        """(c) node-id present in the output but module_configs=[] (no
        discovered subproject can own it — the shape every existing test in
        this file uses) -> None, and run_verification is never awaited."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        rv = AsyncMock(return_value=PASSING_RESULT)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, [], LOAD_FLAKE_MAIN_RESULT,
                    role='task',
                )
            )

        assert result is None, f'Expected None (unmappable node-id), got {result!r}'
        rv.assert_not_awaited()

    def test_returns_none_when_isolated_rerun_is_internalerror(self, tmp_path: Path) -> None:
        """(d) run_verification -> passed=True, category='pytest_internalerror'
        (deliberately paired with passed=True to pin that the category check
        is FIRST and independent of the passed flag) -> None."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        internalerror_result = VerifyResult(
            passed=True,
            test_output=(
                'INTERNALERROR> Traceback (most recent call last):\n'
                'INTERNALERROR>   KeyError: <WorkerController gw3>\n'
            ),
            lint_output='',
            type_output='',
            summary='pytest_internalerror',
            cause_hint='INTERNALERROR> KeyError: <WorkerController gw3>',
            category='pytest_internalerror',
        )
        rv = AsyncMock(return_value=internalerror_result)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, LOAD_FLAKE_MAIN_RESULT,
                    role='task',
                )
            )

        assert result is None, (
            f'Expected None on pytest_internalerror (unconfirmable), got {result!r}'
        )

    def test_returns_none_when_isolated_rerun_raises(self, tmp_path: Path) -> None:
        """(e) run_verification raises RuntimeError on every attempt -> None,
        and the helper does NOT propagate (never raises)."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        rv = AsyncMock(side_effect=RuntimeError('boom'))

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, LOAD_FLAKE_MAIN_RESULT,
                    role='task',
                )
            )

        assert result is None, f'Expected None (never raises), got {result!r}'

    # -- amendment: reviewer_comprehensive finding 1 (co-occurring lint/type
    # break precondition) ----------------------------------------------------

    def test_returns_none_when_main_result_has_lint_output(self, tmp_path: Path) -> None:
        """A genuine, co-occurring lint break on main (main_result.lint_output
        non-empty) alongside an otherwise-recoverable test node-id -> None,
        and run_verification is NEVER awaited. The gate may only downgrade a
        PURELY test-leg failure — downgrading here would silently absolve a
        real lint break on main by re-running just the flaky tests."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        co_occurring_lint_break = VerifyResult(
            passed=False,
            test_output=LOAD_FLAKE_MAIN_RESULT.test_output,
            lint_output='foo.py:1:1: E999 SyntaxError: invalid syntax',
            type_output='',
            summary='Failures: tests failed, lint issues',
            cause_hint=f'FAILED {PROBE_NODE_ID}',
            category='test_failure',
        )
        rv = AsyncMock(return_value=PASSING_RESULT)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, co_occurring_lint_break,
                    role='task',
                )
            )

        assert result is None, (
            f'Expected None: a co-occurring lint break on main must not be '
            f'masked by a green test-only isolated re-run; got {result!r}'
        )
        rv.assert_not_awaited()

    def test_returns_none_when_main_result_has_type_output(self, tmp_path: Path) -> None:
        """Same as above for a co-occurring type-check break
        (main_result.type_output non-empty)."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        co_occurring_type_break = VerifyResult(
            passed=False,
            test_output=LOAD_FLAKE_MAIN_RESULT.test_output,
            lint_output='',
            type_output='error TS2769: foo.tsx:12',
            summary='Failures: tests failed, type errors',
            cause_hint=f'FAILED {PROBE_NODE_ID}',
            category='test_failure',
        )
        rv = AsyncMock(return_value=PASSING_RESULT)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, co_occurring_type_break,
                    role='task',
                )
            )

        assert result is None, (
            f'Expected None: a co-occurring type-check break on main must not '
            f'be masked by a green test-only isolated re-run; got {result!r}'
        )
        rv.assert_not_awaited()

    # -- amendment: reviewer_comprehensive finding 6 (multi-group coverage) --

    def test_second_group_still_failing_returns_none_after_first_group_confirms(
        self, tmp_path: Path,
    ) -> None:
        """Two subproject groups: the FIRST group's isolated re-run confirms
        green but the SECOND group's still fails -> overall None (fail-safe).
        Exercises the per-group loop's `return None` firing on a LATER
        iteration, not just the only (first) one — a partial confirmation
        must never leak into a downgrade."""
        from orchestrator import verify as verify_module
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        probe_worktree = tmp_path / 'mainprobe-wt'
        probe_worktree.mkdir()
        _write_probe_layout(probe_worktree, _PROBE_CONFIRM_PROJECT_LAYOUT)
        other_node_id = 'tests/test_other_thing.py::test_other'
        _write_probe_layout(probe_worktree, {
            'other/tests/test_other_thing.py': 'def test_other():\n    pass\n',
        })

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            ),
            ModuleConfig(
                prefix='other',
                test_command='uv run --project other --directory other pytest tests/ -q',
            ),
        ]

        two_group_main_result = VerifyResult(
            passed=False,
            test_output=f'FAILED {PROBE_NODE_ID}\nFAILED {other_node_id}\n',
            lint_output='',
            type_output='',
            summary='test_failure',
            cause_hint=f'FAILED {PROBE_NODE_ID}',
            category='test_failure',
        )

        def _fake_run_verification(worktree, config, module_config, **kwargs):
            if other_node_id in module_config.test_command:
                return VerifyResult(
                    passed=False,
                    test_output=f'FAILED {other_node_id}\n',
                    lint_output='',
                    type_output='',
                    summary='test_failure',
                    cause_hint=f'FAILED {other_node_id}',
                    category='test_failure',
                )
            return PASSING_RESULT

        rv = AsyncMock(side_effect=_fake_run_verification)

        with patch.object(verify_module, 'run_verification', rv):
            result = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    probe_worktree, config, module_configs, two_group_main_result,
                    role='task',
                )
            )

        assert result is None, (
            f'Expected None: the second group still fails in isolation even '
            f'though the first group confirmed green; got {result!r}'
        )
        called_commands = [c.args[2].test_command for c in rv.await_args_list]
        assert any(PROBE_NODE_ID in cmd for cmd in called_commands), (
            f'Expected the first (orchestrator) group to have been attempted '
            f'too, not short-circuited; got {called_commands!r}'
        )
        assert any(other_node_id in cmd for cmd in called_commands), (
            f'Expected the second (other) group to have been attempted; '
            f'got {called_commands!r}'
        )


# ---------------------------------------------------------------------------
# task 3597: verify_failure_is_preexisting_on_main — end-to-end confirm-gate
# integration. This is the LEAF SIGNAL this task exists to fix (ground
# truth: esc-3514-2 / task 3514 — a CPU-starvation load flake starved the
# SAME timing-sensitive test on both the task branch and the main probe,
# matching signatures on a main that was actually green).
# ---------------------------------------------------------------------------


def _fmt_log(call) -> str:
    """Render a mocked ``logger.<level>(fmt, *args)`` call to its final text,
    so a substring assertion sees what an operator would actually read."""
    args = call.args
    if not args:
        return ''
    return (args[0] % args[1:]) if len(args) > 1 else str(args[0])


class TestPreexistingVerdictDowngradedByIsolatedRerun:
    """step-5/step-7: verify_failure_is_preexisting_on_main wired to
    _main_probe_failure_is_isolated_flake — the load-flake downgrade and its
    safety envelope (genuine red main preserved, unconfirmable keeps today's
    verdict, gate never runs on non-match paths, cache-hit path untouched)."""

    def _setup(self, tmp_path: Path):
        """Shared fixture: real GitOps (get_main_sha AsyncMock'd) + a fake
        ``orchestrator.git_ops._run`` that, on a ``git worktree add --detach
        <path> <sha>`` (path at cmd[4] — the exact argv
        GitOps.ephemeral_worktree issues), materializes an ``orchestrator/``
        subproject layout under <path> so _group_node_ids_by_subproject can
        map PROBE_NODE_ID. Mirrors test_verify_main_tip_sweep.py's
        _make_confirm_fake_run for the MAIN_PROBE kind."""
        from orchestrator.config import ModuleConfig

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()

        git_ops = GitOps(config.git, config.project_root)
        git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        module_configs = [
            ModuleConfig(
                prefix='orchestrator',
                test_command=(
                    'uv run --project orchestrator --directory orchestrator '
                    'pytest tests/ --tb=short -q'
                ),
            )
        ]

        run_calls: list = []

        async def _fake_run(cmd, **kwargs):
            run_calls.append(list(cmd))
            if 'worktree' in cmd and 'add' in cmd:
                target = Path(cmd[4])
                target.mkdir(parents=True, exist_ok=True)
                for relpath, content in _PROBE_CONFIRM_PROJECT_LAYOUT.items():
                    p = target / relpath
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content)
            return (0, '', '')

        return config, worktree, git_ops, module_configs, run_calls, _fake_run

    def test_load_flake_signature_match_downgrades_to_false(self, tmp_path: Path) -> None:
        """(step-5) Branch and main-probe share a load-flake signature
        (category='test_failure', a '[gwN] node down' crash naming the same
        node-id) that would reproduce -> (True, MAIN_SHA) pre-3597. The
        confirm gate re-runs the named node-id in isolation on the probe
        worktree; it passes -> downgrade to (False, ''), not cached, with a
        loud WARNING and a durable _suppressed_flake_records entry.

        RED today: the gate is not yet wired into
        verify_failure_is_preexisting_on_main (step-6), so this returns
        (True, MAIN_SHA) and caches it.
        """
        from orchestrator import verify as verify_module

        config, worktree, git_ops, module_configs, _run_calls, fake_run = self._setup(tmp_path)

        scoped_probe_mock = AsyncMock(return_value=LOAD_FLAKE_MAIN_RESULT)
        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)
        pre_run_registry_len = len(verify_module._suppressed_flake_records)

        with (
            patch.object(verify_module, 'run_scoped_verification', scoped_probe_mock),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
            patch('orchestrator.git_ops._run', side_effect=fake_run),
            patch.object(verify_module, 'logger') as mock_logger,
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, module_configs, ['src/foo.py'],
                    LOAD_FLAKE_MAIN_RESULT, git_ops,
                    role='task',
                )
            )

            # (a) the downgrade, not the pre-3597 (True, MAIN_SHA)
            assert result == (False, ''), (
                f"Expected (False, '') — the isolated re-run confirmed a "
                f'load flake, not a real preexisting main break; got {result!r}'
            )

            # (b) the isolated re-run actually ran in the probe worktree
            isolated_rerun_mock.assert_awaited_once()
            called_mc = isolated_rerun_mock.call_args.args[2]
            assert '-p no:xdist' in called_mc.test_command, called_mc.test_command
            assert '-o addopts=' in called_mc.test_command, called_mc.test_command
            assert '--timeout 300' in called_mc.test_command, called_mc.test_command
            assert PROBE_NODE_ID in called_mc.test_command, called_mc.test_command

            # (c) part 1: the downgrade must not be cached
            task_cache = verify_module._signature_probe_cache('task')
            assert task_cache == {}, (
                f'Downgraded verdict must NOT be cached (transient host '
                f'state, not a fact about main); got {task_cache!r}'
            )

            # (d) exactly one new suppressed-flake record, tagged distinctly
            # from task 2370's 'isolated_rerun'
            new_records = verify_module._suppressed_flake_records[pre_run_registry_len:]
            assert len(new_records) == 1, f'Expected exactly 1 new record, got {new_records!r}'
            record = new_records[0]
            assert record['sha'] == MAIN_SHA, record
            assert record['node_ids'] == [PROBE_NODE_ID], record
            assert record['suppressed_via'] == 'main_probe_isolated_rerun', record

            # (reviewer_comprehensive finding 4) repeat-count observability:
            # a positive int is recorded (>=1). NOTE: not asserted == 1 —
            # verify._MAIN_PROBE_DOWNGRADE_REPEAT_COUNTS is a process-global
            # with no per-test reset fixture (unlike _PROBE_CACHE /
            # _BASELINE_FAILING_IDS_CACHE, see conftest.py's
            # _clear_probe_cache and its "adding new verify.py
            # process-globals" maintainer note — out of this task's locked
            # scope, filed as a follow-up), so a prior xdist-worker-shared
            # run of this same test could have already bumped it.
            assert isinstance(record['repeat_count'], int) and record['repeat_count'] >= 1, record
            first_repeat_count = record['repeat_count']

            # (e) a WARNING naming the downgrade
            warned = any(
                MAIN_SHA[:8] in _fmt_log(call) or PROBE_NODE_ID in _fmt_log(call)
                for call in mock_logger.warning.call_args_list
            )
            assert warned, (
                f'Expected a WARNING naming the downgrade; got '
                f'{[_fmt_log(c) for c in mock_logger.warning.call_args_list]!r}'
            )

            # (c) part 2: a second identical call re-probes (no cache entry
            # survived the downgrade)
            second_result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, module_configs, ['src/foo.py'],
                    LOAD_FLAKE_MAIN_RESULT, git_ops,
                    role='task',
                )
            )
            assert second_result == (False, ''), second_result
            assert scoped_probe_mock.await_count == 2, (
                f'A second identical call must re-probe (no cache entry from '
                f'the downgrade); got {scoped_probe_mock.await_count} probe calls'
            )

            # (reviewer_comprehensive finding 4) the repeat counter advances
            # on the second downgrade of the SAME signature, making the
            # re-probe amplification observable rather than silent.
            second_new_records = verify_module._suppressed_flake_records[pre_run_registry_len + 1:]
            assert len(second_new_records) == 1, second_new_records
            assert second_new_records[0]['repeat_count'] == first_repeat_count + 1, (
                second_new_records[0]
            )

    # -- step-7: LEAF SIGNAL direction 2 (genuine red main) + envelope ------

    def test_genuine_red_main_preserved(self, tmp_path: Path) -> None:
        """(step-7a) The isolated re-run STILL FAILS on the main probe -> the
        signature-match verdict (True, MAIN_SHA) is preserved exactly as
        before, IS cached, and no suppressed-flake record is appended."""
        from orchestrator import verify as verify_module

        config, worktree, git_ops, module_configs, _run_calls, fake_run = self._setup(tmp_path)

        scoped_probe_mock = AsyncMock(return_value=LOAD_FLAKE_MAIN_RESULT)
        still_failing = VerifyResult(
            passed=False,
            test_output=f'FAILED {PROBE_NODE_ID}\n',
            lint_output='',
            type_output='',
            summary='test_failure',
            cause_hint=f'FAILED {PROBE_NODE_ID}',
            category='test_failure',
        )
        isolated_rerun_mock = AsyncMock(return_value=still_failing)
        pre_run_registry_len = len(verify_module._suppressed_flake_records)

        with (
            patch.object(verify_module, 'run_scoped_verification', scoped_probe_mock),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
            patch('orchestrator.git_ops._run', side_effect=fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, module_configs, ['src/foo.py'],
                    LOAD_FLAKE_MAIN_RESULT, git_ops,
                    role='task',
                )
            )

        assert result == (True, MAIN_SHA), (
            f'Expected the preexisting verdict PRESERVED when the isolated '
            f're-run still fails; got {result!r}'
        )
        assert verify_module._signature_probe_cache('task') != {}, (
            'Expected the (True, main_sha) verdict to be cached, same as pre-3597'
        )
        new_records = verify_module._suppressed_flake_records[pre_run_registry_len:]
        assert new_records == [], f'Expected no new suppressed-flake record, got {new_records!r}'

    def test_unconfirmable_keeps_todays_verdict(self, tmp_path: Path) -> None:
        """(step-7b) A compile_error-shaped signature match with
        module_configs=[] (no recoverable node-id / no discovered
        subproject — the shape the whole pre-existing 993-line suite uses)
        -> (True, MAIN_SHA) unchanged, cached, and run_verification never
        awaited. Byte-identical-behaviour guard for that suite."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=SAME_RESULT)),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert result == (True, MAIN_SHA), f'Expected (True, {MAIN_SHA!r}), got {result!r}'
        assert verify_module._signature_probe_cache('task') != {}, 'Expected the verdict to be cached'
        isolated_rerun_mock.assert_not_awaited()

    def test_gate_never_runs_when_main_passes(self, tmp_path: Path) -> None:
        """(step-7c) Main probe PASSES -> (False, '') with run_verification
        never awaited — the gate only runs after a signature match. Stubs
        run_verification to return PASSING_RESULT so an accidental
        invocation could not be mistaken for the right answer."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=PASSING_RESULT)),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert result == (False, ''), result
        isolated_rerun_mock.assert_not_awaited()

    def test_gate_never_runs_on_different_signature(self, tmp_path: Path) -> None:
        """(step-7c) A DIFFERENT (category, cause_hint) on main -> (False, '')
        with run_verification never awaited."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        async def _fake_run(cmd, **kwargs):
            return (0, '', '')

        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)

        with (
            patch.object(verify_module, 'run_scoped_verification',
                         new=AsyncMock(return_value=DIFFERENT_RESULT)),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert result == (False, ''), result
        isolated_rerun_mock.assert_not_awaited()

    def test_cache_hit_path_untouched(self, tmp_path: Path) -> None:
        """(step-7d) A pre-seeded task-role cache True entry short-circuits to
        (True, MAIN_SHA) without running the probe or the gate."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.get_main_sha = AsyncMock(return_value=MAIN_SHA)  # type: ignore[method-assign]
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        _seed_probe_verdict(FAILING_RESULT, True, role='task')

        scoped_probe_mock = AsyncMock(return_value=PASSING_RESULT)
        isolated_rerun_mock = AsyncMock(return_value=PASSING_RESULT)

        with (
            patch.object(verify_module, 'run_scoped_verification', scoped_probe_mock),
            patch.object(verify_module, 'run_verification', isolated_rerun_mock),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.tsx'], FAILING_RESULT, mock_git_ops,
                    role='task',
                )
            )

        assert result == (True, MAIN_SHA), result
        scoped_probe_mock.assert_not_awaited()
        isolated_rerun_mock.assert_not_awaited()


# ---------------------------------------------------------------------------
# Test 11 — step-11 (task 3226): the PARALLEL per-main-SHA SKIPPED-id baseline
#           cache.  A skipped test id is evidence that main NEVER RAN that
#           test — categorically different from "main ran it and it passed",
#           which is all the failing-id baseline can express.  Without a
#           second cache the bare-main probe's SKIP is indistinguishable from
#           a PASS (the 2026-07-29 reify-allowlist incident's shape).
#
#           Deliberately a PARALLEL dict rather than a widened
#           _BASELINE_FAILING_IDS_CACHE value tuple: the 2-tuple shape is
#           pinned by test_merge_queue_main_health.py's
#           _BASELINE_FAILING_IDS_CACHE['abcsha'] unpack, and
#           seed_main_baseline's 2-arg call is pinned by every existing
#           caller.
# ---------------------------------------------------------------------------


class TestMainBaselineSkippedIds:
    """seed_main_baseline's *skipped* side and cached_main_baseline_skipped_ids
    mirror the failing-side pair.  A skipped entry always describes the same
    run as the failing entry seeded beside it; a run with no skip evidence
    leaves the skipped side UNKNOWN (None), never a confident empty set."""

    def test_seed_then_cached_round_trips_a_frozenset(self) -> None:
        """seed_main_baseline(sha, ..., skipped=ids) -> cached_main_baseline_skipped_ids(sha)
        returns exactly those ids as a frozenset."""
        from orchestrator import verify as verify_module

        verify_module.seed_main_baseline(MAIN_SHA, (), skipped=['t::a', 't::b', 't::a'])

        got = verify_module.cached_main_baseline_skipped_ids(MAIN_SHA)
        assert got == frozenset({'t::a', 't::b'}), f'expected the seeded ids; got {got!r}'
        assert isinstance(got, frozenset), f'expected a frozenset; got {type(got).__name__}'

    def test_unseeded_sha_returns_none(self) -> None:
        """An sha that was never probed/seeded is None — NOT an empty set.  The
        distinction matters: empty means "main was probed and skipped nothing",
        None means "we know nothing about main", and only the former licenses
        a confident task-fault verdict."""
        from orchestrator import verify as verify_module

        assert verify_module.cached_main_baseline_skipped_ids('neverseensha') is None

    def test_entry_is_evicted_together_with_its_failing_side(self) -> None:
        """A skipped entry leaves the cache with the failing entry it was seeded
        beside — one recency bound for both sides, so a merge-seeded sha never
        has a warm failing baseline and a forgotten skipped one."""
        from orchestrator import verify as verify_module

        verify_module.seed_main_baseline(MAIN_SHA, ['t::fails'], skipped=['t::stale'])
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) == frozenset({'t::stale'})

        for n in range(1000):
            verify_module.seed_main_baseline(f'sha-{n:04d}', frozenset())

        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) is None
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) is None, (
            'an evicted sha must not keep a skipped entry'
        )

    def test_one_probe_seeds_both_caches(self, tmp_path: Path) -> None:
        """A single cache-miss probe of bare main seeds the failing AND the
        skipped baseline — one probe, two caches, so a later cache-only peek at
        either side sees the same sha as probed."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        probe_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed',
            failing_test_ids=['m::fails'],
            skipped_test_ids=['m::skipped', 'm::also_skipped'],
        )

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            return probe_result

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            failing = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )

        assert failing == frozenset({'m::fails'})
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) == frozenset(
            {'m::skipped', 'm::also_skipped'}
        ), 'the same probe must seed the skipped baseline'

    def test_probe_with_no_skip_evidence_leaves_the_skipped_side_unknown(
        self, tmp_path: Path,
    ) -> None:
        """A probe whose skipped_test_ids is None collected no skip evidence, so
        the skipped side reads None ("unknown"), NOT frozenset() ("main skipped
        nothing") — the latter is a claim that run never made."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        probe_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed',
            failing_test_ids=['m::fails'],
            skipped_test_ids=None,
        )

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            return probe_result

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, MAIN_SHA)
            )

        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) == frozenset({'m::fails'})
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) is None, (
            'a None skipped_test_ids is unknown and must not seed a confident empty set'
        )

    def test_omitting_skipped_records_unknown_not_an_empty_set(self) -> None:
        """A caller that forgets skipped= must not quietly record "main skipped
        nothing"."""
        from orchestrator import verify as verify_module

        verify_module.seed_main_baseline(MAIN_SHA, ['t::fails'])

        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) is None

    def test_reseeding_without_skip_evidence_forgets_the_old_skipped_entry(self) -> None:
        """The skipped entry describes the same run as the failing entry, or is
        absent: a later seed with no skip evidence must not leave an earlier
        run's skipped ids paired with its own failing ids."""
        from orchestrator import verify as verify_module

        verify_module.seed_main_baseline(MAIN_SHA, ['t::old'], skipped=['t::old_skip'])
        verify_module.seed_main_baseline(MAIN_SHA, ['t::new'], skipped=None)

        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) == frozenset({'t::new'})
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) is None

    def test_degraded_probe_seeds_neither_cache(self, tmp_path: Path) -> None:
        """The B3 degrade (failing_test_ids is None) still caches nothing on
        EITHER side — the early return above the seed call is untouched."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        git_ops = GitOps(config.git, config.project_root)
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        opaque = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='opaque failure', failing_test_ids=None, skipped_test_ids=['m::s'],
        )

        async def _fake_verify(*args, **kwargs) -> VerifyResult:
            return opaque

        with (
            patch.object(verify_module, 'run_scoped_verification', side_effect=_fake_verify),
            patch('orchestrator.git_ops._run', side_effect=_fake_git_run),
        ):
            result = asyncio.run(
                verify_module.main_baseline_failing_ids(config, [], git_ops, 'degradedsha')
            )

        assert result is None
        assert verify_module.cached_main_baseline_skipped_ids('degradedsha') is None, (
            'a degraded (B3) probe must not seed the skipped side either'
        )

    def test_the_two_populations_stay_apart(self) -> None:
        """One seed fills both sides without mixing them: the failing ids read
        back only as failing, the skipped ids only as skipped.  The 2-arg call
        is itself the arity pin — every pre-3226 caller seeds positionally."""
        from orchestrator import verify as verify_module

        verify_module.seed_main_baseline(MAIN_SHA, ['t::fails'], skipped=['t::skips'])

        assert verify_module.cached_main_baseline_failing_ids(MAIN_SHA) == frozenset({'t::fails'})
        assert verify_module.cached_main_baseline_skipped_ids(MAIN_SHA) == frozenset({'t::skips'})


# ---------------------------------------------------------------------------
# Test 12 — step-13 (task 3226): the id-diff fast path must not read a SKIP as
#           a PASS.  `is_wholly_preexisting` returning False means "some
#           branch-failing id is absent from main's FAILING baseline" — which
#           conflates two very different worlds:
#
#             main RAN it and it passed  -> the branch broke it (task fault)
#             main NEVER RAN it (skipped) -> the diff proves nothing
#
#           Only the first licenses the confident `(False, '')` task-fault
#           verdict.  This is the exact shape of the 2026-07-29 incident: a
#           guard that skips on one side of the comparison and is pass-shaped
#           on the other.  When EVERY new id is unattributable the function
#           must FALL THROUGH to the legacy (category, cause_hint) signature
#           comparison instead of blaming the branch; one id main ran green
#           is enough to blame it.
# ---------------------------------------------------------------------------


class TestIdDiffFastPathSkippedOnMainGuard:
    """Cases seed BOTH real baselines (so main_baseline_failing_ids is a cache
    hit and no probe worktree is ever minted) and seed the merge-role
    signature cache with a known signature verdict, so "did we fall through?"
    is observable in the returned tuple rather than inferred."""

    # A failing result whose (category, cause_hint) signature is what the
    # seeded signature-cache entries below are keyed on.
    CATEGORY = 'test_failure'
    CAUSE_HINT = 'AssertionError in t::x'

    def _run(
        self,
        tmp_path: Path,
        branch_ids: list[str],
        main_failing: set[str],
        main_skipped: set[str],
        signature_verdict: bool,
    ) -> tuple[tuple[bool, str], AsyncMock]:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        worktree = tmp_path / 'task-wt'
        worktree.mkdir()
        mock_git_ops = GitOps(config.git, config.project_root)
        mock_git_ops.worktree_base.mkdir(parents=True, exist_ok=True)

        verify_module.seed_main_baseline(MAIN_SHA, main_failing, skipped=main_skipped)

        failing_result = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='Failures: tests failed',
            cause_hint=self.CAUSE_HINT, category=self.CATEGORY,
            failing_test_ids=branch_ids,
        )
        _seed_probe_verdict(failing_result, signature_verdict, role='merge')
        # Would mint a probe worktree if the seeded signature-cache entry were
        # somehow missed — asserted un-awaited so a real probe can't hide.
        legacy_probe_mock = AsyncMock(return_value=DIFFERENT_RESULT)

        with (
            patch.object(verify_module, 'run_scoped_verification', new=legacy_probe_mock),
            patch.object(mock_git_ops, 'get_main_sha', new=AsyncMock(return_value=MAIN_SHA)),
        ):
            result = asyncio.run(
                verify_module.verify_failure_is_preexisting_on_main(
                    worktree, config, [], ['src/foo.py'], failing_result, mock_git_ops,
                    role='merge',
                )
            )
        return result, legacy_probe_mock

    def test_branch_failure_skipped_on_main_falls_through_not_task_fault(
        self, tmp_path: Path,
    ) -> None:
        """THE BUG.  The branch fails t::skipped_on_main; main's FAILING
        baseline lacks it but main's SKIPPED baseline has it.  Main never RAN
        that test, so the id diff carries no evidence either way — the
        confident task-fault verdict must NOT be returned from the diff."""
        result, legacy_probe_mock = self._run(
            tmp_path,
            branch_ids=['t::skipped_on_main'],
            main_failing=set(),
            main_skipped={'t::skipped_on_main'},
            signature_verdict=True,
        )

        assert result == (True, MAIN_SHA), (
            'a branch-failing id that main SKIPPED is unattributable — the fast '
            'path must fall through to the signature comparison (which here says '
            f"preexisting), not return the task-fault verdict; got {result!r}"
        )
        legacy_probe_mock.assert_not_awaited()

    def test_id_main_ran_and_passed_still_returns_task_fault(self, tmp_path: Path) -> None:
        """Byte-identical to today: an id absent from BOTH baselines means main
        RAN it and it passed, so the branch broke it.  The seeded signature-cache
        entry says (True, MAIN_SHA) — getting (False, '') proves the fast path
        returned directly rather than falling through."""
        result, legacy_probe_mock = self._run(
            tmp_path,
            branch_ids=['t::genuinely_new'],
            main_failing=set(),
            main_skipped={'t::unrelated_skip'},
            signature_verdict=True,
        )

        assert result == (False, ''), (
            f"an id main ran and passed must still blame the branch; got {result!r}"
        )
        legacy_probe_mock.assert_not_awaited()

    def test_wholly_preexisting_is_unchanged(self, tmp_path: Path) -> None:
        """Branch failures wholly contained in main's failing baseline still
        return (True, main_sha) from the early return, untouched.  The seeded
        signature verdict is False here, so a fall-through would show up as
        (False, '')."""
        result, legacy_probe_mock = self._run(
            tmp_path,
            branch_ids=['t::red_on_main'],
            main_failing={'t::red_on_main', 't::other'},
            main_skipped={'t::red_on_main'},
            signature_verdict=False,
        )

        assert result == (True, MAIN_SHA), (
            f'the wholly-preexisting early return must be untouched; got {result!r}'
        )
        legacy_probe_mock.assert_not_awaited()

    def test_an_id_main_ran_green_blames_the_branch_beside_a_skipped_one(
        self, tmp_path: Path,
    ) -> None:
        """A branch-failing set MIXING a genuinely-new id with a skipped-on-main
        id is task fault: the id main ran green is positive evidence on its
        own, and the skipped id cannot cancel it.  The seeded signature verdict
        says preexisting, so a fall-through would show up as (True, MAIN_SHA).
        This is the same partition the merge-queue block reason counts by."""
        result, legacy_probe_mock = self._run(
            tmp_path,
            branch_ids=['t::genuinely_new', 't::skipped_on_main'],
            main_failing=set(),
            main_skipped={'t::skipped_on_main'},
            signature_verdict=True,
        )

        assert result == (False, ''), (
            f'an id main ran green must blame the branch; got {result!r}'
        )
        legacy_probe_mock.assert_not_awaited()

    def test_only_the_new_ids_need_be_skipped_on_main_to_fall_through(
        self, tmp_path: Path,
    ) -> None:
        """An id already red on main is not new; when every NEW id was skipped
        on main the diff proves nothing and the signature comparison decides."""
        result, legacy_probe_mock = self._run(
            tmp_path,
            branch_ids=['t::red_on_main', 't::skipped_on_main'],
            main_failing={'t::red_on_main'},
            main_skipped={'t::skipped_on_main'},
            signature_verdict=True,
        )

        assert result == (True, MAIN_SHA), (
            f'every new id was skipped on main, so the probe must decide; got {result!r}'
        )
        legacy_probe_mock.assert_not_awaited()
