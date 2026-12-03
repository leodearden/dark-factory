"""Cold-verify shared-venv pre-provision — task 2997 (esc-2913-3).

On a COLD verify worktree the shared ``.venv`` is populated only as a SIDE
EFFECT of the TEST leg's ``cd <module> && uv run pytest``.  The full-repo-scope
root LINT (``uv run ruff check …``) and TYPE (``… npx pyright``) commands need
ruff + dev-deps that live in ``shared/pyproject.toml`` and each module's dev
group.  Launched ~11 ms alongside TEST in one ``asyncio.gather``, they observe a
freshly-created-but-empty ``.venv`` and fail spuriously (``Failed to spawn:
ruff``; ``Import "pytest" could not be resolved``).

The fix: when ``config.verify_cold_preprovision_command`` is non-empty,
``run_verification`` runs that command ONCE (coalesced per worktree) through
``_run_cmd`` BEFORE the concurrent test/lint/type gather, gated on ``is_cold``,
so the venv is populated before the racing commands spawn.

These tests reuse test_verify_sequential_lint_first.py's
``patch('orchestrator.verify._run_cmd', side_effect=fake_cmd)`` seam: fake_cmd
records every ``(cmd, cwd)`` in invocation order and returns
``(rc, out, timed_out)`` by token substring.  All check legs use ``echo``
commands (ToolKind.OPAQUE, never PYTEST) so the pytest-only env-recovery retry
never fires — only the behaviour under test is exercised.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orchestrator import verify
from orchestrator.config import OrchestratorConfig
from orchestrator.verify_runner import (
    MergeVerifySpec,
    UnscopedTypecheckSpec,
    VerifyCommand,
    run_merge_verify_on_worktree,
)

pytestmark = pytest.mark.medium

# Distinct tokens so the spy can attribute each _run_cmd invocation to a leg.
# Mirror the ACTUAL deployed command (dark-factory-orchestrator.yaml) so the test
# doubles as living documentation; ``_is_provision`` matches the 'uv sync'
# substring, so the exact flags are immaterial to the spy.
PROVISION_CMD = 'uv sync --all-packages'
TEST_CMD = 'echo TESTLEG'
LINT_CMD = 'echo LINTLEG'
TYPE_CMD = 'echo TYPELEG'
_CHECK_TOKENS = ('TESTLEG', 'LINTLEG', 'TYPELEG')


def _is_provision(cmd: str) -> bool:
    return 'uv sync' in cmd


def _is_check(cmd: str) -> bool:
    return any(tok in cmd for tok in _CHECK_TOKENS)


def _make_config(project_root: Path, *, preprovision: str = '') -> OrchestratorConfig:
    """A concurrent-verify config whose three legs are OPAQUE echo commands."""
    return OrchestratorConfig(
        project_root=project_root,
        test_command=TEST_CMD,
        lint_command=LINT_CMD,
        type_check_command=TYPE_CMD,
        concurrent_verify=True,
        verify_cold_preprovision_command=preprovision,
    )


def _spy(invoked: list[tuple[str, Path]], *, provision_rc: int = 0, provision_out: str = ''):
    """A fake ``_run_cmd`` that records (cmd, cwd) and returns rc/out by leg.

    The provision leg (``uv sync``) returns ``(provision_rc, provision_out)`` so
    a caller can force the fail-open path; every check leg returns rc=0.
    """

    async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
        invoked.append((cmd, cwd))
        if _is_provision(cmd):
            return provision_rc, provision_out, False
        return 0, '', False

    return fake_cmd


def _make_warm_worktree(tmp_path: Path) -> Path:
    """A worktree that ``_is_verify_cold`` classifies WARM (``.task/verify_warmed``)."""
    task_dir = tmp_path / '.task'
    task_dir.mkdir()
    (task_dir / 'verify_warmed').touch()
    return tmp_path


@pytest.fixture(autouse=True)
def _reset_preprovision_guard():
    """Clear the module-level coalescing guard so each test is hermetic.

    The guard is keyed by resolved worktree path and pytest ``tmp_path`` is
    unique per test, so keys never collide — but clearing keeps tests
    independent regardless of ordering.  Tolerant of the guard not existing yet
    (the RED steps before the impl lands) via ``getattr`` so those tests fail on
    their own assertion, not a fixture AttributeError.
    """
    def _clear() -> None:
        for name in ('_PREPROVISION_LOCKS', '_PREPROVISION_DONE'):
            obj = getattr(verify, name, None)
            if obj is not None:
                obj.clear()

    _clear()
    yield
    _clear()


class TestColdPreprovisionCore:
    """Core behaviour + the two inherent guards (empty-knob no-op, warm skip)."""

    @pytest.mark.asyncio
    async def test_cold_concurrent_provision_runs_first(self, tmp_path: Path):
        """(a) COLD (is_merge_verify) + concurrent + knob set ⇒ the provision
        command runs through ``_run_cmd`` in the worktree cwd and is the FIRST
        invocation, before any of the test/lint/type check legs — regardless of
        gather scheduling.  RED today: no pre-provision code exists yet."""
        config = _make_config(tmp_path, preprovision=PROVISION_CMD)
        invoked: list[tuple[str, Path]] = []
        with patch('orchestrator.verify._run_cmd', side_effect=_spy(invoked)):
            result = await verify.run_verification(tmp_path, config, is_merge_verify=True)

        provisions = [(c, cwd) for (c, cwd) in invoked if _is_provision(c)]
        assert len(provisions) == 1, f'provision must run exactly once: {invoked!r}'
        # First _run_cmd invocation overall is the provision, in the worktree cwd.
        assert _is_provision(invoked[0][0]), f'provision must be first: {invoked!r}'
        assert invoked[0][1] == tmp_path, f'provision cwd must be the worktree: {invoked!r}'
        # All three checks still ran, and every one of them ran AFTER the provision.
        checks_idx = [i for i, (c, _) in enumerate(invoked) if _is_check(c)]
        assert len(checks_idx) == 3, f'all three checks must run: {invoked!r}'
        assert min(checks_idx) > 0, f'provision must precede every check: {invoked!r}'
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_empty_knob_never_provisions(self, tmp_path: Path):
        """(b) Knob at its '' default ⇒ provision is NEVER executed (only the
        three check legs run) and the verify still passes — byte-identical to
        pre-2997 behaviour for every unconfigured target/test double."""
        config = _make_config(tmp_path, preprovision='')
        invoked: list[tuple[str, Path]] = []
        with patch('orchestrator.verify._run_cmd', side_effect=_spy(invoked)):
            result = await verify.run_verification(tmp_path, config, is_merge_verify=True)

        assert [c for (c, _) in invoked if _is_provision(c)] == [], (
            f'no provision when knob empty: {invoked!r}'
        )
        assert len([c for (c, _) in invoked if _is_check(c)]) == 3, invoked
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_warm_verify_never_provisions(self, tmp_path: Path):
        """(c) WARM verify (is_cold False via ``.task/verify_warmed``) + knob set
        ⇒ provision is NEVER executed.  The race only exists on a cold/possibly-
        empty venv; a warm lane retains its populated venv."""
        wt = _make_warm_worktree(tmp_path)
        config = _make_config(wt, preprovision=PROVISION_CMD)
        invoked: list[tuple[str, Path]] = []
        with patch('orchestrator.verify._run_cmd', side_effect=_spy(invoked)):
            # is_merge_verify defaults False → is_cold = _is_verify_cold(wt) = False.
            result = await verify.run_verification(wt, config)

        assert [c for (c, _) in invoked if _is_provision(c)] == [], (
            f'no provision on a warm worktree: {invoked!r}'
        )
        assert result.passed is True


class TestColdPreprovisionFailOpen:
    """A non-zero provision rc must fail-open (never raise, always proceed to the
    gather) and be loud (WARNING naming the failure)."""

    @pytest.mark.asyncio
    async def test_provision_failure_is_fail_open_and_loud(
        self, tmp_path: Path, caplog
    ):
        """Provision returns rc=1 while the checks return rc=0 ⇒ run_verification
        (1) does NOT raise, (2) STILL runs the test/lint/type gather and returns a
        verdict reflecting the CHECK outcomes (passed=True — the provision failure
        does not itself fail the verify), and (3) emits a WARNING naming the
        provision failure.  RED today: step-2 silently ignores rc and logs no
        warning."""
        config = _make_config(tmp_path, preprovision=PROVISION_CMD)
        invoked: list[tuple[str, Path]] = []
        spy = _spy(invoked, provision_rc=1, provision_out='error: Failed to spawn: ruff')
        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.verify'),
            patch('orchestrator.verify._run_cmd', side_effect=spy),
        ):
            # (1) does not raise — reaching the asserts below is the proof.
            result = await verify.run_verification(tmp_path, config, is_merge_verify=True)

        # Provision was attempted (and failed rc=1) ...
        assert [c for (c, _) in invoked if _is_provision(c)], f'provision must run: {invoked!r}'
        # (2) ... yet all three checks still ran afterward and the verdict is theirs.
        assert len([c for (c, _) in invoked if _is_check(c)]) == 3, invoked
        assert result.passed is True, 'provision failure must not fail the verify (fail-open)'
        # (3) a WARNING record names the pre-provision failure (loud-over-silent).
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            'pre-provision' in m.lower() and 'uv sync' in m for m in warnings
        ), f'a WARNING must name the pre-provision failure: {warnings!r}'


class TestColdPreprovisionCoalesce:
    """Under a concurrent fan-out (post-merge per-module type-only pyright /
    task-role multi-subproject) the provision must be coalesced to EXACTLY ONCE
    per worktree — never N concurrent ``uv sync`` on the same cold venv, which is
    itself the concurrent-uv-on-cold-venv operation this task eliminates."""

    @pytest.mark.asyncio
    async def test_concurrent_fanout_provisions_exactly_once(self, tmp_path: Path):
        """Two run_verification calls race on the SAME cold worktree with the
        knob set; the provision ``_run_cmd`` blocks until both calls have reached
        the guard, so they genuinely overlap.  The provision must execute exactly
        once across both, while each call still runs its own three checks.  RED
        today: step-2/4 run the provision once per call (== 2)."""
        wt = tmp_path
        config = _make_config(wt, preprovision=PROVISION_CMD)
        invoked: list[str] = []
        counts = {'provision': 0}
        first_entered = asyncio.Event()
        release = asyncio.Event()

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            invoked.append(cmd)
            if _is_provision(cmd):
                counts['provision'] += 1
                first_entered.set()
                # Block so a concurrent provision (RED) — or a concurrent caller
                # blocked on the per-worktree lock (GREEN) — genuinely overlaps
                # this in-flight one rather than serialising behind it.
                await release.wait()
                return 0, '', False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            t1 = asyncio.create_task(
                verify.run_verification(wt, config, is_merge_verify=True)
            )
            t2 = asyncio.create_task(
                verify.run_verification(wt, config, is_merge_verify=True)
            )
            await first_entered.wait()  # one provision is in-flight (blocked)
            for _ in range(5):          # let the sibling reach its guard/lock
                await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(t1, t2)

        assert counts['provision'] == 1, (
            f'provision must be coalesced to exactly one across the concurrent '
            f'fan-out, got {counts["provision"]}: {invoked!r}'
        )
        # Each call still ran its own three checks (2 calls × 3 legs = 6).
        assert len([c for c in invoked if _is_check(c)]) == 6, invoked
        assert all(r.passed for r in results), results


class TestRemoteMergeVerifyLegUsesDispatcherPreprovision:
    """Task 6127: the remote ``verify-merge`` leg ran the HOST's pre-provision
    command, because the spec carried none.  On a host whose own value is ''
    the provision was a no-op, and the root type leg raced the test legs'
    ``uv run`` venv creation (task 6021).  The dispatcher's command now rides
    the spec and is applied onto the host config before the real
    ``run_scoped_verification`` reaches ``_preprovision_shared_venv``."""

    @pytest.mark.asyncio
    async def test_dispatcher_command_provisions_before_every_check(self, tmp_path: Path):
        host_config = OrchestratorConfig(
            project_root=tmp_path,
            concurrent_verify=True,
            verify_cold_preprovision_command='',
            merge_verify_workspace=False,
            merge_verify_breadth='scoped',
        )
        spec = MergeVerifySpec(
            verify_commands=(),
            unscoped_typecheck=UnscopedTypecheckSpec(commands=()),
            task_files=None,
            verify_env={},
            cold_timeout_secs=60.0,
            global_verify_command=VerifyCommand(
                prefix='',
                test_command=TEST_CMD,
                lint_command=LINT_CMD,
                type_check_command=TYPE_CMD,
            ),
            verify_cold_preprovision_command=PROVISION_CMD,
        )
        gate_clean = MagicMock(
            broken=False, timed_out=False, failing_subprojects=[], timed_out_subprojects=[],
        )
        invoked: list[tuple[str, Path]] = []
        with patch('orchestrator.verify._run_cmd', side_effect=_spy(invoked)):
            result = await run_merge_verify_on_worktree(
                tmp_path, host_config, spec,
                run_unscoped=AsyncMock(return_value=gate_clean),
            )

        provisions = [(c, cwd) for (c, cwd) in invoked if _is_provision(c)]
        assert provisions == [(PROVISION_CMD, tmp_path)], (
            f"the dispatcher's provision must run exactly once in the worktree: {invoked!r}"
        )
        checks_idx = [i for i, (c, _) in enumerate(invoked) if _is_check(c)]
        assert checks_idx, f'the check legs must run: {invoked!r}'
        provision_idx = invoked.index((PROVISION_CMD, tmp_path))
        assert provision_idx < min(checks_idx), f'provision must precede every check: {invoked!r}'
        assert result.passed is True
