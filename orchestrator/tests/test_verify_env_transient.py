"""Tests for env-transient shared-venv-mutation detection — task 2048.

A concurrent `uv sync` from another orchestrator process on the shared
/home/leo/src/dark-factory/.venv can transiently mutate that venv (a
non-atomic remove-then-readd window) WHILE a consumer is mid-pytest against
it. Observed on task 2045: an identical `pytest -n auto` that first passed
later failed with `unrecognized arguments: -n --dist --max-worker-restart=0`;
`python -c "import xdist"` raised ModuleNotFoundError; `python -m pip`
reported "No module named pip". A serial run (`-o addopts=""`) passed,
confirming it was environmental, not a code regression.

These signatures are test-harness-infrastructure-absence signatures
(xdist/pip vanished) that application code does not normally emit, so they
must classify as 'env_transient' — an infra transient, NOT a code
regression — so verify auto-recovers via a bounded serial retry instead of
misattributing the loss as test drift (see the module's
INVERSE-MISATTRIBUTION GUARDRAIL discussion).

Test coverage:
  step-1: _classify_failure grounded env_transient signatures + negative guards
  step-3: non-misattribution wiring (_worst_category, PREEXISTING_BREAK_SKIP_CATEGORIES,
          _should_archive_category, _CATEGORY_PRIORITY)
  step-5: _force_serial_pytest pure helper (migrated to
          test_verify_cmd.TestSerialPytest, task 2125 step-26)
  step-7: run_verification env-recovery retry (integration, mocked _run_cmd)
  step-9: run_main_tip_sweep env_transient infra sentinel (mocked run_full_verification)
  step-11: pip-absence word-boundary regression guard (negative + positive preservation)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from _xdist_crash_fixtures import (
    XDIST_CRASH_ATTRIBUTED_FAILED_LINE,
    XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT,
    XDIST_FAILED_THEN_CRASHED_OUTPUT,
    XDIST_IN_FLIGHT_NODEID,
    XDIST_WORKER_CRASH_OUTPUT,
)

from orchestrator import verify
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.verify import VerifyResult
from orchestrator.verify_classify import classify_failure
from orchestrator.verify_cmd import ToolKind

pytestmark = pytest.mark.medium


class TestClassifyFailureEnvTransient:
    """step-1: _classify_failure recognises grounded shared-venv-mutation signatures.

    Each test imports nothing extra — `_classify_failure` already exists;
    only the 'env_transient' category is new. RED today because no pattern
    ladder branch produces 'env_transient' yet.
    """

    def _classify(self, output: str, rc: int, timed_out: bool) -> str:
        return classify_failure(ToolKind.PYTEST, rc, output, timed_out)

    def test_xdist_usage_error_is_env_transient(self):
        """pytest usage error (rc=4) when the xdist plugin vanished mid-run.

        Grounded in task 2045's exact observed line: an identical
        `pytest -n auto` invocation that had just passed failed with this
        usage error once a concurrent `uv sync` removed the xdist plugin.
        """
        output = (
            'usage: pytest [options] [file_or_dir] [file_or_dir] [...]\n'
            'pytest: error: unrecognized arguments: -n --dist --max-worker-restart=0\n'
        )
        assert self._classify(output, rc=4, timed_out=False) == 'env_transient'

    def test_no_module_named_pip_is_env_transient(self):
        """`python -m pip` reports this when pip itself vanished from the venv.

        Grounded in task 2045's observation: `python -m pip` -> "No module
        named pip" during the same concurrent uv sync window.
        """
        output = '/home/leo/src/dark-factory/.venv/bin/python3.12: No module named pip\n'
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'

    def test_modulenotfounderror_xdist_is_env_transient(self):
        """`import xdist` raises ModuleNotFoundError when the plugin vanished.

        Grounded in task 2045's observation: `python -c "import xdist"` ->
        ModuleNotFoundError during the same concurrent uv sync window.
        """
        output = (
            'Traceback (most recent call last):\n'
            '  File "<string>", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'xdist'\n"
        )
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'

    def test_modulenotfounderror_pytest_xdist_is_env_transient(self):
        """`import pytest_xdist` raises ModuleNotFoundError when the plugin vanished.

        Separate module-name spelling from the 'xdist' case above — pytest's
        own plugin bookkeeping sometimes surfaces the distribution name
        ('pytest_xdist') rather than the import name ('xdist').
        """
        output = (
            'Traceback (most recent call last):\n'
            '  File "<string>", line 1, in <module>\n'
            "ModuleNotFoundError: No module named 'pytest_xdist'\n"
        )
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'

    def test_plain_test_failure_not_env_transient(self):
        """A genuine test failure (no xdist/pip absence signature) stays test_failure.

        Negative guard: env_transient patterns must be narrow enough that an
        ordinary FAILED line is not swept up into the infra bucket.
        """
        output = 'FAILED orchestrator/tests/test_x.py::test_y - AssertionError\n'
        assert self._classify(output, rc=1, timed_out=False) == 'test_failure'

    def test_ordinary_error_not_env_transient(self):
        """A generic non-xdist `error:` line must not be misclassified as env_transient.

        Negative guard: application/cargo-style 'error: ...' lines unrelated
        to xdist/pip absence must not be swept into env_transient.
        """
        output = 'error: something went wrong unrelated to xdist or pip\n'
        assert self._classify(output, rc=1, timed_out=False) == 'unknown_test_failure'


class TestEnvTransientNonMisattributionWiring:
    """step-3: env_transient must be wired into every non-misattribution collection.

    Classifying the failure correctly (step 1/2) is not enough on its own —
    downstream selection (_worst_category), the preexisting-main-break probe,
    and archival must all treat env_transient as an infra category, not a
    human-triage-worthy or drift-worthy one. RED today: env_transient is
    absent from all three collections.
    """

    def test_worst_category_keeps_another_legs_test_failure_over_env_transient(self):
        """Across legs, a test red is never masked by another leg's env_transient.

        ``_worst_category`` only ever decides between DIFFERENT legs. Task
        #4103: a genuine test red plus a guard-3 false env_transient type leg
        must not be held by the merge lane as transient infra (task 4843
        inverted task 2048's original pin). Task 2048's own case is WITHIN one
        leg: xdist-death output carrying both the env_transient signature and
        collateral FAILED lines. ``classify_failure`` decides that one by arm
        order, pinned in
        test_xdist_death_with_collateral_failed_line_is_env_transient_within_the_leg.
        """
        assert verify._worst_category(['test_failure', 'env_transient']) == 'test_failure'

    def test_xdist_death_with_collateral_failed_line_is_env_transient_within_the_leg(self):
        """Task 2048's property, pinned where it lives: inside ONE pytest leg,
        the xdist-vanished usage error beats a collateral FAILED line."""
        output = (
            'usage: pytest [options] [file_or_dir] [file_or_dir] [...]\n'
            'pytest: error: unrecognized arguments: -n --dist --max-worker-restart=0\n'
            'FAILED orchestrator/tests/test_x.py::test_y - AssertionError\n'
        )
        assert classify_failure(ToolKind.PYTEST, 4, output, False) == 'env_transient'

    def test_env_transient_skips_preexisting_break_probe(self):
        """env_transient is non-deterministic to re-probe on main (like infra_timeout)."""
        assert 'env_transient' in verify.PREEXISTING_BREAK_SKIP_CATEGORIES

    def test_env_transient_archived_for_human_triage(self):
        """env_transient IS archived, since task 3683.

        This test previously asserted False on "env_transient is infra, not
        human-triage-worthy". The audit found infra and human-triage-worthy
        are not exclusive here: the ENV_SERIAL retry is a SINGLE bounded
        re-run (verify.py:5221-5233) that per task 3367 fires only when the
        TEST leg failed, so a lint/type env_transient gets no retry at all —
        and past it, workflow.py:9020's default-5-attempt window stamps
        escalate_to_human=True / category='infra_issue' on exhaustion
        (:9060-9067) and files a blocking level-1 escalation (:14791).
        Archival is decided per attempt from the category alone
        (verify.py:1902), so archive=False discarded the log on the attempt
        that hands the incident to a human too. See
        TestEnvTransientArchivesForHumanTriage in test_verify_categories.py.
        """
        assert verify._should_archive_category('env_transient') is True

    def test_test_failure_ranked_above_env_transient_in_category_priority(self):
        """test_failure must outrank env_transient in the severity list.

        The list only decides between legs, and a host condition reported by
        one leg must never mask another leg's verdict about the branch (task
        #4103, task 4843). The within-leg xdist-death case task 2048 cared
        about is decided by ``classify_failure``'s arm order instead.
        """
        assert 'env_transient' in verify._CATEGORY_PRIORITY
        assert (
            verify._CATEGORY_PRIORITY.index('test_failure')
            < verify._CATEGORY_PRIORITY.index('env_transient')
        )


_XDIST_VANISHED_OUTPUT = (
    'usage: pytest [options] [file_or_dir] [file_or_dir] [...]\n'
    'pytest: error: unrecognized arguments: -n --dist --max-worker-restart=0\n'
)


class TestRunVerificationEnvRecovery:
    """step-7: run_verification auto-recovers from a shared-venv-mutation
    transient via a single bounded serial retry (serial_pytest, task 2125
    step-25/26 — the VerifyCmd mutator that replaced _force_serial_pytest)
    instead of misattributing it as test drift.

    Mirrors TestRunVerificationColdFirstUse's `_run_cmd` mocking pattern.
    RED today: the env-recovery retry still renders through the deleted
    _force_serial_pytest's format (flags appended after targets, quoted
    ``addopts=''``); the VerifyCmd model's structured render puts flags
    before targets and does not quote a bare-safe ``addopts=`` — see
    RECOVERED_TEST_COMMAND, computed the same way
    test_verify_cmd.TestSerialPytest.test_structured_single_invocation_appends_flags
    pins it for the mutator in isolation.
    """

    # The exact recovery command for `_make_config`'s test_command
    # ('uv run pytest tests/'), rendered via
    # render(serial_pytest(parse_config_command(test_command))): the
    # structured (non-chained) render path puts base_flags before targets
    # and shlex.quote leaves the safe 'addopts=' token unquoted — distinct
    # from the deleted _force_serial_pytest's append-at-end, quoted
    # ``addopts=''`` form. It is what CheckRun.cmd persists; the spawned
    # command additionally carries the default defect mode's
    # ``-p _df_defect_plugin``.
    RECOVERED_TEST_COMMAND = 'uv run pytest -p no:xdist -o addopts= tests/'
    SPAWNED_RECOVERY_COMMAND = 'uv run pytest -p no:xdist -o addopts= -p _df_defect_plugin tests/'

    def _make_config(self, tmp_path: Path) -> OrchestratorConfig:
        # lint/type are non-Optional str fields on OrchestratorConfig (unlike
        # ModuleConfig, which allows None to mean "skip") — use harmless
        # always-succeeding placeholders so only the 'test' check is under
        # test here.
        return OrchestratorConfig(
            project_root=tmp_path,
            test_command='uv run pytest tests/',
            lint_command='echo lint',
            type_check_command='echo type',
        )

    @pytest.mark.asyncio
    async def test_env_transient_recovers_on_serial_retry(self, tmp_path: Path):
        """Case A: the original run hits the xdist usage-error; the serial
        (serial_pytest-rewritten) retry passes -> GREEN, env recovered."""
        config = self._make_config(tmp_path)
        invoked_cmds: list[str] = []

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            invoked_cmds.append(cmd)
            if 'pytest' in cmd and '-o addopts=' not in cmd:
                return 4, _XDIST_VANISHED_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is True, f'Expected recovery to pass, got {result!r}'
        assert result.category == 'passed'
        pytest_invocations = [c for c in invoked_cmds if 'pytest' in c]
        assert len(pytest_invocations) == 2, (
            f'Expected exactly 2 pytest invocations (original + one bounded '
            f'recovery retry), got {len(pytest_invocations)}: {pytest_invocations!r}'
        )
        assert any(c == self.SPAWNED_RECOVERY_COMMAND for c in pytest_invocations), (
            f'Expected the serial_pytest()-rendered recovery command '
            f'{self.SPAWNED_RECOVERY_COMMAND!r} to be invoked, got {pytest_invocations!r}'
        )

    @pytest.mark.asyncio
    async def test_env_transient_preserved_when_retry_still_transient(self, tmp_path: Path):
        """Case B: both the original run AND the serial retry hit the
        xdist-vanished signature -> category stays 'env_transient' (NOT
        misattributed as unknown_test_failure/test_failure), and the
        recovery retry must actually have been attempted."""
        config = self._make_config(tmp_path)
        invoked_cmds: list[str] = []

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            invoked_cmds.append(cmd)
            if 'pytest' in cmd:
                return 4, _XDIST_VANISHED_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert result.category == 'env_transient', (
            f'Expected env_transient to be preserved (not misattributed), '
            f'got category={result.category!r}'
        )
        pytest_invocations = [c for c in invoked_cmds if 'pytest' in c]
        assert len(pytest_invocations) == 2, (
            f'Expected exactly 2 pytest invocations (original + one bounded '
            f'recovery retry — the retry must actually fire, not just leave '
            f'the first-pass category untouched), got {len(pytest_invocations)}: '
            f'{pytest_invocations!r}'
        )
        assert any(c == self.SPAWNED_RECOVERY_COMMAND for c in pytest_invocations), (
            f'Expected the bounded recovery retry to invoke the '
            f'serial_pytest()-rendered command {self.SPAWNED_RECOVERY_COMMAND!r}, '
            f'got {pytest_invocations!r}'
        )

    @pytest.mark.asyncio
    async def test_env_transient_recovery_logs_addopts_clearing_note(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        """The recovery WARNING shows the addopts the recovery run applies.

        serial_pytest's `-o addopts=<value>` replaces the ini addopts, and a
        blank one lets the recovery run exercise a broader test selection than
        the original. The WARNING carries the recovered command itself, so an
        operator investigating a recovery-path result reads which addopts it
        ran under (task 5079; originally reviewer_comprehensive
        robustness_false_signal).
        """
        import logging

        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd and '-o addopts=' not in cmd:
                return 4, _XDIST_VANISHED_OUTPUT, False
            return 0, '', False

        with (
            caplog.at_level(logging.WARNING, logger='orchestrator.verify'),
            patch('orchestrator.verify._run_cmd', side_effect=fake_cmd),
        ):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is True
        addopts_warnings = [
            r for r in caplog.records
            if 'shared-venv transient' in r.getMessage() and '-o addopts=' in r.getMessage()
        ]
        assert addopts_warnings, (
            f'Expected the recovery WARNING to carry the recovered command and '
            f'its -o addopts= value; got: {[r.getMessage() for r in caplog.records]}'
        )

    @pytest.mark.asyncio
    async def test_env_transient_recovery_retry_itself_times_out(
        self, tmp_path: Path,
    ):
        """Case C: the env-recovery retry itself hits the wall-clock timeout.

        Amendment regression (reviewer_comprehensive robustness_stale_state,
        verify.py:2681): the recovery block recomputed `passed`/`category`/
        `cause_hint`/`summary` from the retried test result but NOT
        `timed_out` (set once, before the recovery run, from the first
        pass).  Before the fix this left an inconsistent VerifyResult —
        category='infra_timeout' but timed_out=False — which both (a) wrongly
        marked the worktree warm (`not result.timed_out` at the warm-marking
        check) despite the recovery run having timed out, and (b) hid the
        timeout from callers that special-case `result.timed_out`
        (merge_queue.py, workflow.py).
        """
        (tmp_path / '.task').mkdir()
        config = self._make_config(tmp_path)
        invoked_cmds: list[str] = []

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            invoked_cmds.append(cmd)
            if '-o addopts=' in cmd:
                return 1, f'Command timed out after {timeout}s: {cmd}', True
            if 'pytest' in cmd:
                return 4, _XDIST_VANISHED_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert result.category == 'infra_timeout'
        assert result.timed_out is True, (
            f'Expected timed_out=True to stay consistent with category='
            f'{result.category!r} after the recovery retry itself timed out '
            f'(got timed_out={result.timed_out!r})'
        )
        assert not (tmp_path / '.task' / 'verify_warmed').exists(), (
            'A recovery run that times out must not mark the worktree warm'
        )
        pytest_invocations = [c for c in invoked_cmds if 'pytest' in c]
        assert len(pytest_invocations) == 2, (
            f'Expected exactly 2 pytest invocations (original + one bounded '
            f'recovery retry), got {len(pytest_invocations)}: {pytest_invocations!r}'
        )

    @pytest.mark.asyncio
    async def test_env_recovery_wall_clock_persists_consistent_timeout(
        self, tmp_path: Path,
    ):
        """Characterization guard (task 2133): identical scenario to Case C
        above, but with ``attempt_id``/``task_id`` passed so persistence
        actually runs — exercising ``runs=[c.to_dict() for c in
        attempt.checks]`` -> ``_persist_attempt_logs`` ->
        ``_build_summary_payload`` end-to-end, which Case C (:306) does not
        (it passes neither, so persistence is a no-op there). Expected GREEN
        both before and after the CheckRun/VerifyAttempt refactor — this is
        behavior-preserving; the persisted summary.json must show the SAME
        category='infra_timeout' / timed_out=True consistency that Case C
        pins on the returned VerifyResult, proving the single-source
        VerifyAttempt formula reaches the on-disk artifact too.
        """
        (tmp_path / '.task').mkdir()
        config = self._make_config(tmp_path)
        invoked_cmds: list[str] = []

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            invoked_cmds.append(cmd)
            if '-o addopts=' in cmd:
                return 1, f'Command timed out after {timeout}s: {cmd}', True
            if 'pytest' in cmd:
                return 4, _XDIST_VANISHED_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(
                tmp_path, config, attempt_id=1, task_id='t2133',
            )

        assert result.passed is False
        assert result.category == 'infra_timeout'
        assert result.timed_out is True
        assert not (tmp_path / '.task' / 'verify_warmed').exists(), (
            'A recovery run that times out must not mark the worktree warm'
        )
        pytest_invocations = [c for c in invoked_cmds if 'pytest' in c]
        assert len(pytest_invocations) == 2, (
            f'Expected exactly 2 pytest invocations (original + one bounded '
            f'recovery retry), got {len(pytest_invocations)}: {pytest_invocations!r}'
        )

        summary_path = tmp_path / '.task' / 'verify' / 'attempt-1.summary.json'
        payload = json.loads(summary_path.read_text(encoding='utf-8'))
        assert payload['category'] == 'infra_timeout'
        assert payload['timed_out'] is True, (
            f'Expected the persisted summary.json to carry the same '
            f'timed_out=True consistency as the returned VerifyResult, got '
            f'payload={payload!r}'
        )
        test_command_entry = next(c for c in payload['commands'] if c['label'] == 'test')
        assert test_command_entry['timed_out'] is True
        assert test_command_entry['cmd'] == self.RECOVERED_TEST_COMMAND


class TestRunMainTipSweepEnvTransient:
    """step-9: run_main_tip_sweep treats env_transient exactly like
    pytest_internalerror — an infra crash, not drift — so it returns the
    None sentinel (retry next tick, no false-positive L1 drift escalation)
    instead of surfacing a false main-branch break.

    Mirrors test_verify_main_tip_sweep.py's INTERNALERROR test structure
    (mock strategy: monkeypatch orchestrator.git_ops._run for worktree
    add/remove, and orchestrator.verify.run_full_verification for the sweep
    itself). RED today: run_main_tip_sweep only special-cases
    'pytest_internalerror', so category='env_transient' falls through to a
    normal (sha, result) drift return instead of None.
    """

    MAIN_SHA = 'b' * 40

    ENV_TRANSIENT_RESULT = VerifyResult(
        passed=False,
        test_output=_XDIST_VANISHED_OUTPUT,
        lint_output='',
        type_output='',
        summary='env_transient',
        cause_hint='pytest: error: unrecognized arguments: -n --dist --max-worker-restart=0',
        category='env_transient',
    )

    FAILING_RESULT = VerifyResult(
        passed=False,
        test_output='FAILED test_x',
        lint_output='',
        type_output='',
        summary='test_failure',
        cause_hint='FAILED test_x',
        category='test_failure',
    )

    def _make_config(self, tmp_path: Path) -> OrchestratorConfig:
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

    def _make_git_ops(self, tmp_path: Path) -> GitOps:
        """Real GitOps with get_main_sha patched (behavior-preserving swap
        from MagicMock — run_main_tip_sweep only touches worktree_base /
        get_main_sha / module-level _run, all present on a real instance)."""
        git_ops = GitOps(self._make_config(tmp_path).git, tmp_path)
        git_ops.get_main_sha = AsyncMock(return_value=self.MAIN_SHA)  # type: ignore[method-assign]
        git_ops.worktree_base.mkdir(parents=True, exist_ok=True)
        return git_ops

    def test_env_transient_first_pass_returns_none(self, tmp_path: Path):
        """First-pass env_transient -> None (infra sentinel); cleanup still runs."""
        config = self._make_config(tmp_path)
        git_ops = self._make_git_ops(tmp_path)
        run_calls: list = []

        async def _fake_run(cmd, **kwargs):
            run_calls.append(cmd)
            return (0, '', '')

        async def _fake_full_verify(*args, **kwargs):
            return self.ENV_TRANSIENT_RESULT

        with (
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
            patch.object(verify, 'run_full_verification', side_effect=_fake_full_verify),
        ):
            result = asyncio.run(verify.run_main_tip_sweep(config, git_ops))

        assert result is None, (
            f'Expected None (infra sentinel) when category=env_transient, got {result!r}'
        )
        remove_calls = [c for c in run_calls if 'worktree' in c and 'remove' in c]
        assert remove_calls, (
            'git worktree remove --force must run even when returning None for '
            'env_transient (cleanup-in-finally guarantee)'
        )

    def test_env_transient_on_retry_returns_none(self, tmp_path: Path):
        """First-pass FAIL (non-transient category) + retry env_transient -> None.

        Mirrors test_run_main_tip_sweep_internalerror_on_retry_returns_none:
        the retry, not just the first pass, must also be checked for the
        infra sentinel category.
        """
        config = self._make_config(tmp_path)
        git_ops = self._make_git_ops(tmp_path)
        run_calls: list = []

        async def _fake_run(cmd, **kwargs):
            run_calls.append(cmd)
            return (0, '', '')

        rfv = AsyncMock(side_effect=[self.FAILING_RESULT, self.ENV_TRANSIENT_RESULT])

        with (
            patch('orchestrator.git_ops._run', side_effect=_fake_run),
            patch.object(verify, 'run_full_verification', rfv),
        ):
            result = asyncio.run(verify.run_main_tip_sweep(config, git_ops))

        assert result is None, (
            f'Expected None (infra sentinel) when retry returns env_transient, '
            f'got {result!r}'
        )
        remove_calls = [c for c in run_calls if 'worktree' in c and 'remove' in c]
        assert remove_calls, (
            'git worktree remove --force must run even when retry returns '
            'env_transient (cleanup-in-finally guarantee)'
        )


class TestClassifyFailurePipWordBoundary:
    """step-11: word-boundary regression guard for the pip-absence pattern
    (fixes reviewer_comprehensive robustness_misclassification at verify.py:440).

    The original `_ENV_TRANSIENT_PATTERNS` pip pattern
    (``No module named ['"]?pip['"]?``) left the trailing quote optional and
    had no boundary after 'pip', so `re.search` substring-matched any
    ModuleNotFoundError whose module name merely STARTS with 'pip'
    (pipeline, pipx, pipenv, pip_audit, pip-tools). That reproduces the exact
    INVERSE misattribution this feature forbids: a genuine import/code
    regression would be silently relabelled 'env_transient', auto-retried via
    _force_serial_pytest, kept off the archive deny-list, and treated as a
    None infra sentinel by run_main_tip_sweep — i.e. never surfaced for human
    triage. RED today: all five pip-prefixed variants currently match.
    """

    def _classify(self, output: str, rc: int, timed_out: bool) -> str:
        return classify_failure(ToolKind.PYTEST, rc, output, timed_out)

    @pytest.mark.parametrize(
        'module_name',
        ['pipx', 'pipenv', 'pip_audit', 'pip-tools'],
    )
    def test_pip_prefixed_module_name_not_env_transient(self, module_name: str):
        """A ModuleNotFoundError whose module name merely starts with 'pip'
        must NOT be swept into env_transient — it's a real import/code
        regression, not a pip-absence signature."""
        output = f"ModuleNotFoundError: No module named '{module_name}'\n"
        assert self._classify(output, rc=1, timed_out=False) != 'env_transient'

    def test_pipeline_module_not_found_is_unknown_test_failure(self):
        """A genuine 'No module named pipeline' import regression must stay
        RED and be surfaced for human triage — 'unknown_test_failure'
        specifically — not silently relabelled environmental, auto-retried,
        and archive-denied."""
        output = "ModuleNotFoundError: No module named 'pipeline'\n"
        assert self._classify(output, rc=1, timed_out=False) == 'unknown_test_failure'

    def test_unquoted_runpy_pip_absence_still_env_transient(self):
        """The grounded task-2045 runpy line — unquoted, no
        'ModuleNotFoundError:' prefix (emitted by `python -m pip` itself, not
        a bare `import pip`) — must still classify as env_transient."""
        output = '/home/leo/src/dark-factory/.venv/bin/python3.12: No module named pip\n'
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'

    def test_single_quoted_pip_still_env_transient(self):
        """The quoted 'ModuleNotFoundError: No module named 'pip'' form must
        still classify as env_transient after the word-boundary fix."""
        output = "ModuleNotFoundError: No module named 'pip'\n"
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'

    def test_double_quoted_pip_still_env_transient(self):
        """The double-quoted form must still classify as env_transient after
        the word-boundary fix."""
        output = 'ModuleNotFoundError: No module named "pip"\n'
        assert self._classify(output, rc=1, timed_out=False) == 'env_transient'


class TestClassifyFailureXdistUsageErrorPytestScoped:
    """Amendment regression guard for reviewer_comprehensive
    misclassification_risk at verify.py:427.

    The original xdist usage-error pattern
    (``^.*unrecognized arguments:.*(?:-n\\b|--dist\\b|--max-worker-restart\\b).*$``)
    matched ANY line containing 'unrecognized arguments:' followed by
    -n/--dist/--max-worker-restart — not just pytest's own argparse usage
    error. A different CLI tool emitting a similarly shaped
    'unrecognized arguments: -n ...' line would have been swept into
    'env_transient', auto-retried via _force_serial_pytest, and kept off the
    archive deny-list — the same inverse-misattribution hazard the pip
    pattern's word-boundary fix (TestClassifyFailurePipWordBoundary) guards
    against. RED before the fix: the non-pytest sample below matched
    env_transient; the fix anchors the pattern to the literal
    'pytest: error: unrecognized arguments:' prefix argparse emits for
    pytest's own CLI (prog='pytest').
    """

    def _classify(self, output: str, rc: int, timed_out: bool) -> str:
        return classify_failure(ToolKind.PYTEST, rc, output, timed_out)

    def test_non_pytest_unrecognized_arguments_not_env_transient(self):
        """A different CLI tool's usage error must not be swept into
        env_transient, even though it shares the same -n/--dist/
        --max-worker-restart flag vocabulary as the grounded pytest
        signature — the '{prog}: error: ...' prefix names a different,
        unrelated tool, so this is a genuine CLI usage failure to surface
        for human triage, not the xdist-vanished signature."""
        output = (
            'usage: sometool [options]\n'
            'sometool: error: unrecognized arguments: -n --dist --max-worker-restart=0\n'
        )
        assert self._classify(output, rc=4, timed_out=False) == 'unknown_test_failure'

    def test_pytest_usage_error_still_env_transient_after_scoping(self):
        """The grounded task-2045 pytest usage error must still classify as
        env_transient after anchoring to the 'pytest: error:' prefix."""
        output = (
            'usage: pytest [options] [file_or_dir] [file_or_dir] [...]\n'
            'pytest: error: unrecognized arguments: -n --dist --max-worker-restart=0\n'
        )
        assert self._classify(output, rc=4, timed_out=False) == 'env_transient'


# esc-2971-13 (steward-verified): the installed pytest-xdist actually quotes
# the worker id too — ``worker 'gw24' crashed while running '<nodeid>'`` —
# not just the trailing nodeid as XDIST_WORKER_CRASH_OUTPUT models.
# This models the FULL real-world combined output, where the node-down line
# and the quoted worker-crash line appear together. On its own it does NOT
# prove quote-tolerance: the ``[gwNN] node down`` line here already matches
# two other, unchanged alternatives of _XDIST_WORKER_CRASH_RE regardless of
# how the worker-crash alternative is spelled. The isolating check —
# asserting the regex against a node-down-free quoted-crash line — lives in
# test_bare_worker_crash_with_quoted_worker_id_is_true below.
_XDIST_WORKER_CRASH_QUOTED_WORKER_ID_OUTPUT = (
    'orchestrator/tests/test_config.py ....\n'
    '[gw24] node down: Not properly terminated\n'
    "worker 'gw24' crashed while running 'orchestrator/tests/test_config.py::TestFoo::test_bar'\n"
)

# Same crash signature, but WITH a genuine failure alongside it (collateral
# FAILED line from the dead worker's run) — the conservative discriminator
# must treat this as a real failure and NOT reclassify it.
_XDIST_CRASH_WITH_REAL_FAILURE_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'E   AssertionError: expected 3, got 4\n'
    + 'FAILED orchestrator/tests/test_x.py::test_real - AssertionError\n'
    + '========== 1 failed, 2 passed in 5.00s ==========\n'
)

# Same crash signature, co-occurring with a FAILED line for
# test_cli.py::test_verify_merge_cancel_end_to_end — the one test a retired
# allow-list (esc-2496-3) used to exempt as a known load flake. No test is
# exempt any more, so this is a real failure like any other.
_XDIST_CRASH_WITH_FORMERLY_EXEMPT_TEST_FAILURE_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'E   AssertionError: expected process group to be alive\n'
    + 'FAILED orchestrator/tests/test_cli.py::test_verify_merge_cancel_end_to_end - '
    'AssertionError: expected process group to be alive\n'
    + '========== 1 failed, 2 passed in 5.00s ==========\n'
)

# Crash signature + a FAILED line with no extractable pytest node-id (no
# ``.py::`` substring — e.g. a doctest target). The veto keys on the FAILED
# line itself, never on a parseable node-id.
_XDIST_CRASH_WITH_UNPARSEABLE_FAILED_NODEID_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'FAILED some_doctest.txt::x\n'
)


# task 4066: a TRIMMED, VERBATIM transcription of the real captured verify log
# data/verify-logs/2829/attempt-1.fused-memory.test-20260720T142419_980341Z.log
# (log lines 84-87, 106-107 and 144-155). That run had 8 GENUINE failures, yet
# _is_bare_xdist_worker_crash returned True on it: the xdist worker crashes
# aborted the session through an INTERNALERROR in xdist's own loadscope
# scheduler, so pytest never printed the per-test ``FAILED`` short-summary
# block NOR the decorated ``=== N failed ===`` stats line — leaving a marker
# profile of ZERO ``^FAILED `` lines, ZERO ``^E   `` lines, ZERO ``^ERROR ``
# lines and 47 ``^INTERNALERROR>`` lines, with an UNDECORATED final tally.
#
# Transcribed inline rather than checked in as a log asset: data/ is untracked
# runtime state (absent from task worktrees entirely), and this module's
# established _XDIST_*_OUTPUT convention keeps the marker profile visible at
# the assertion site — which matters here, because the point of the fixture is
# what is ABSENT from it.
_XDIST_CRASH_REAL_LOG_2829_OUTPUT = (
    '...[gw14] node down: Not properly terminated\n'
    'F[gw24] node down: Not properly terminated\n'
    'F.[gw2] node down: Not properly terminated\n'
    'F...F................................................................... [ 73%]\n'
    '........................INTERNALERROR> Traceback (most recent call last):\n'
    'INTERNALERROR>   File "/home/leo/src/dark-factory/.worktrees/_merge-337571ee/.venv/lib/python3.13/site-packages/_pytest/main.py", line 318, in wrap_session\n'
    'INTERNALERROR>   File "/home/leo/src/dark-factory/.worktrees/_merge-337571ee/.venv/lib/python3.13/site-packages/xdist/scheduler/loadscope.py", line 354, in schedule\n'
    'INTERNALERROR>     self._reschedule(node)\n'
    'INTERNALERROR>     ~~~~~~~~~~~~~~~~^^^^^^\n'
    'INTERNALERROR>   File "/home/leo/src/dark-factory/.worktrees/_merge-337571ee/.venv/lib/python3.13/site-packages/xdist/scheduler/loadscope.py", line 336, in _reschedule\n'
    'INTERNALERROR>     self._assign_work_unit(node)\n'
    'INTERNALERROR>     ~~~~~~~~~~~~~~~~~~~~~~^^^^^^\n'
    'INTERNALERROR>   File "/home/leo/src/dark-factory/.worktrees/_merge-337571ee/.venv/lib/python3.13/site-packages/xdist/scheduler/loadscope.py", line 275, in _assign_work_unit\n'
    'INTERNALERROR>     worker_collection = self.registered_collections[node]\n'
    'INTERNALERROR>                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^\n'
    'INTERNALERROR> KeyError: <WorkerController gw35>\n'
    '\n'
    '8 failed, 6971 passed, 216 warnings in 131.42s (0:02:11)\n'
)

# task 4066, ISOLATING fixture: crash signature + INTERNALERROR ONLY. No tally
# line of EITHER form, no FAILED line, no ``E   `` line — so the summary-regex
# widening cannot green this and only the INTERNALERROR veto in the
# no-FAILED-lines fallback can. The FAILED-lines branch has vetoed on this same
# surface since task 3514 (see _XDIST_CRASH_KNOWN_FLAKE_PLUS_INTERNALERROR_OUTPUT
# above, its direct analogue); the no-FAILED-lines fallback had not, and that
# asymmetry is the defect.
_XDIST_CRASH_NO_FAILED_PLUS_INTERNALERROR_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'INTERNALERROR> Traceback (most recent call last):\n'
    + 'INTERNALERROR> KeyError: <WorkerController gw35>\n'
)

# task 4066, ISOLATING fixture: crash signature + an ERROR (fixture/setup)
# short-summary line ONLY. Same isolation discipline as above — no tally, no
# FAILED, no ``E   `` line.
_XDIST_CRASH_NO_FAILED_PLUS_ERROR_NODEID_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'ERROR orchestrator/tests/test_other.py::test_needs_fixture - '
    'Exception: fixture setup failed\n'
)

# task 4066, ISOLATING fixture: crash signature + a whole-module collection
# ERROR (bare file, no ``::``) ONLY. Same isolation discipline as above.
_XDIST_CRASH_NO_FAILED_PLUS_COLLECTION_ERROR_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + "ERROR orchestrator/tests/test_broken.py - ImportError: cannot import name 'foo'\n"
)

# task 4066, ISOLATING fixture: crash signature + an UNDECORATED tally line
# ONLY — no INTERNALERROR, no ``ERROR``, no ``FAILED``, no ``E   `` line, so
# none of the vetoes added alongside it can green this and only the
# failure-summary widening can. Shape grounded in `pytest -q`, whose terminal
# reporter writes the stats line with no ``=`` separator (verified by running
# it: ``1 failed, 1 passed in 0.02s``); verify-log 2829's INTERNALERROR abort
# produces the same undecorated shape.
_XDIST_CRASH_NO_FAILED_PLUS_UNDECORATED_SUMMARY_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + '8 failed, 6971 passed, 216 warnings in 131.42s (0:02:11)\n'
)

# task 4066 amendment: the CRASH-INDUCED internal error — an INTERNALERROR
# whose frames are all xdist's own scheduler, raised BY the node-down handling
# under --max-worker-restart=0 rather than by any test. Zero genuine failures:
# no tally of either form, no FAILED line, no ``E   `` line. This is the case
# the fallback's INTERNALERROR veto costs us (it returns False, routing to the
# debugger rather than the bounded infra-retry); the fixture exists so that
# cost is pinned as a decision rather than discovered as a surprise. Frames
# transcribed from the same verify-log 2829 tail as
# _XDIST_CRASH_REAL_LOG_2829_OUTPUT above, with the real run's failures
# removed — which is precisely what makes it the isolating counterpart.
_XDIST_CRASH_INDUCED_LOADSCOPE_INTERNALERROR_OUTPUT = (
    XDIST_WORKER_CRASH_OUTPUT
    + 'INTERNALERROR> Traceback (most recent call last):\n'
    + 'INTERNALERROR>   File ".../xdist/scheduler/loadscope.py", line 336, in _reschedule\n'
    + 'INTERNALERROR>     self._assign_work_unit(node)\n'
    + 'INTERNALERROR>   File ".../xdist/scheduler/loadscope.py", line 275, in _assign_work_unit\n'
    + 'INTERNALERROR>     worker_collection = self.registered_collections[node]\n'
    + 'INTERNALERROR> KeyError: <WorkerController gw35>\n'
)


# task 5082, facet 1 STRICTNESS guard: the crash-attributed FAILED line PLUS a
# genuine, independently-failing test. Widening the acceptance predicate must
# never become a licence to discount every FAILED line just because a worker
# died — the "never mask a real failure" norm that motivates every veto in
# _is_bare_xdist_worker_crash, and that task 4066 billed a concrete incident
# for (8 genuine failures silently reclassified as infra).
_XDIST_CRASH_ATTRIBUTED_PLUS_GENUINE_OUTPUT = (
    XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT
    + 'E   AssertionError: expected 3, got 4\n'
    + 'FAILED orchestrator/tests/test_x.py::test_real - AssertionError\n'
)

# task 5082, facet 1: the crash-attributed FAILED line PLUS an INTERNALERROR.
# The task-4066 INTERNALERROR veto must keep dominating the NEW acceptance
# clause — an INTERNALERROR produces no FAILED line of its own, so discounting
# the crash-attributed FAILED line must never discount it too.
_XDIST_CRASH_ATTRIBUTED_PLUS_INTERNALERROR_OUTPUT = (
    XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT
    + 'INTERNALERROR> Traceback (most recent call last):\n'
    + 'INTERNALERROR> KeyError: <WorkerController gw35>\n'
)

# task 5082, facet 1: a worker death with NO ``crashed while running`` notice —
# the shape a run without a FAILURES body (e.g. ``--tb=no``) leaves behind —
# plus a FAILED line for the test that was in flight. Nothing attributes that
# line to the crash, so it must be treated as the verdict it claims to be.
_XDIST_FAILED_LINE_WITHOUT_CRASH_NOTICE_OUTPUT = (
    'orchestrator/tests/test_config.py ....\n'
    '[gw3] node down: Not properly terminated\n'
    + XDIST_CRASH_ATTRIBUTED_FAILED_LINE
)


# The crash notice XDIST_WORKER_CRASH_OUTPUT carries for its in-flight test.
_IN_FLIGHT_CRASH_NOTICE = f"crashed while running '{XDIST_IN_FLIGHT_NODEID}'"


def _failed_lines(output: str) -> list[str]:
    """The ``FAILED`` short-summary lines of a fixture, read off its text."""
    return [line for line in output.splitlines() if line.startswith('FAILED ')]


class TestBareXdistWorkerCrashDetector:
    """task 2365 step-1: verify._is_bare_xdist_worker_crash(output) pure helper.

    RED today: the helper does not exist yet (AttributeError).
    """

    def test_bare_worker_crash_is_true(self):
        """A bare node-down/worker-crash signature with no real failure marker -> True."""
        assert verify._is_bare_xdist_worker_crash(XDIST_WORKER_CRASH_OUTPUT) is True

    def test_bare_worker_crash_with_quoted_worker_id_is_true(self):
        """esc-2971-13: the real pytest-xdist quoted form -- ``worker 'gwNN'
        crashed while running '...'`` -- with no real failure marker -> True.

        The installed pytest-xdist quotes the worker id itself, not just the
        trailing nodeid; _XDIST_WORKER_CRASH_RE must tolerate the optional
        quotes or this class of bare worker-crash silently falls through to
        the debugger/human instead of the bounded infra retry.

        First isolates the changed alternative directly against a line with
        NO ``node down`` substring: _XDIST_WORKER_CRASH_QUOTED_WORKER_ID_OUTPUT
        alone would stay green even if quote-tolerance were reverted, since
        its node-down line independently matches two other, unchanged
        alternatives of the pattern.
        """
        assert (
            verify._XDIST_WORKER_CRASH_RE.search(
                "worker 'gw24' crashed while running "
                "'orchestrator/tests/test_config.py::TestFoo::test_bar'"
            )
            is not None
        )

        result = verify._is_bare_xdist_worker_crash(
            _XDIST_WORKER_CRASH_QUOTED_WORKER_ID_OUTPUT
        )
        assert result is True

    def test_crash_with_real_failure_markers_is_false(self):
        """The same crash signature PLUS genuine E/FAILED/summary lines -> False.

        Never mask a genuine failure: any real pytest failure marker alongside
        the crash signature suppresses reclassification.
        """
        assert verify._is_bare_xdist_worker_crash(_XDIST_CRASH_WITH_REAL_FAILURE_OUTPUT) is False

    def test_plain_failure_with_no_crash_signature_is_false(self):
        """An ordinary FAILED line with no crash signature at all -> False."""
        output = 'FAILED orchestrator/tests/test_y.py::test_y - AssertionError\n'
        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_crash_signature_with_traceback_e_line_is_false(self):
        """Crash signature plus a lone `E   ...` traceback line -> False.

        Guards the narrower case where only the traceback E-line (not a
        FAILED line or failure summary) accompanies the crash signature.
        """
        output = (
            '[gw3] node down: Not properly terminated\n'
            'E   TypeError: unexpected keyword argument\n'
        )
        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_crash_with_formerly_exempt_test_failure_is_false(self):
        """Crash signature + a FAILED line for the once-allow-listed test -> False.

        test_cli.py::test_verify_merge_cancel_end_to_end was exempted as a
        known load flake (esc-2496-3) until the exemption outlived its fix
        (task 2733). A failure of that test beside a crash is a real failure:
        it must reach the debugger, not the bounded infra retry.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_WITH_FORMERLY_EXEMPT_TEST_FAILURE_OUTPUT
        )
        assert result is False

    def test_crash_with_lone_unparseable_failed_line_is_false(self):
        """A FAILED line is a veto on its own, node-id or no node-id -> False.

        The only fixture whose sole failure surface is the FAILED line (no
        ``E   `` traceback, no summary), so it is what pins the FAILED-line
        term of the veto set.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_WITH_UNPARSEABLE_FAILED_NODEID_OUTPUT
        )
        assert result is False

    def test_real_captured_log_2829_with_internalerror_is_false(self):
        """task 4066: the REAL captured verify-log 2829 output -> False.

        Provenance: data/verify-logs/2829/attempt-1.fused-memory.test-
        20260720T142419_980341Z.log — a real run with 8 GENUINE failures,
        transcribed inline here because data/ is untracked runtime state and
        so cannot be referenced as a checked-in asset.

        The asymmetry this closes: _is_bare_xdist_worker_crash's FAILED-lines
        branch already vetoes on INTERNALERROR / ERROR-nodeid / ERROR-file,
        but its no-FAILED-lines fallback did not. Because the
        INTERNALERROR aborted the session, pytest printed NO ``FAILED`` short
        summary and NO decorated ``=== N failed ===`` stats line, so BOTH of
        the fallback's two markers missed and a run carrying 8 real failures
        was reclassified as transient infra and silently retried.

        The four marker assertions pin exactly WHY the pre-fix code returned
        True, so a later edit to the transcription (or to a regex) that
        changes the shape fails loudly instead of silently weakening this
        test into a tautology.
        """
        output = _XDIST_CRASH_REAL_LOG_2829_OUTPUT
        assert verify._XDIST_WORKER_CRASH_RE.search(output) is not None
        assert verify._PYTEST_FAILED_LINE_RE.findall(output) == []
        assert verify._PYTEST_TRACEBACK_E_RE.findall(output) == []
        assert len(verify._PYTEST_INTERNALERROR_RE.findall(output)) > 0

        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_no_failed_lines_plus_internalerror_is_false(self):
        """task 4066: crash signature + INTERNALERROR and NO FAILED line -> False.

        _is_bare_xdist_worker_crash's FAILED-lines branch has vetoed on
        ``INTERNALERROR>`` since task 3514; its no-FAILED-lines fallback
        did not, so an output carrying this surface and
        no FAILED line was reclassified as transient infra. An INTERNALERROR
        produces no FAILED line of its own, which is precisely why it lands
        in THIS branch — the least defensible place to omit the veto.

        Isolating by construction: no tally line of either form, so the
        failure-summary regex widening cannot green this test.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_NO_FAILED_PLUS_INTERNALERROR_OUTPUT
        )
        assert result is False

    def test_no_failed_lines_plus_error_nodeid_is_false(self):
        """task 4066: crash signature + an ERROR (fixture/setup) line and NO
        FAILED line -> False.

        Same asymmetry as above for the ``ERROR <nodeid>`` surface: vetoed in
        _is_bare_xdist_worker_crash's FAILED-lines branch, absent from its
        no-FAILED-lines fallback. A fixture/setup ERROR produces no FAILED
        line of its own, so this branch is where it is actually seen.

        Isolating by construction: no tally line of either form.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_NO_FAILED_PLUS_ERROR_NODEID_OUTPUT
        )
        assert result is False

    def test_no_failed_lines_plus_collection_error_is_false(self):
        """task 4066: crash signature + a whole-module collection ERROR (bare
        file, no ``::``) and NO FAILED line -> False.

        Same asymmetry as the two cases above, for the ``ERROR <file.py>``
        collection-failure surface, vetoed in _is_bare_xdist_worker_crash's
        FAILED-lines branch only. A collection failure produces no FAILED
        line of its own.

        Isolating by construction: no tally line of either form.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_NO_FAILED_PLUS_COLLECTION_ERROR_OUTPUT
        )
        assert result is False

    def test_no_failed_lines_plus_undecorated_summary_is_false(self):
        """task 4066: crash signature + an UNDECORATED ``N failed, ...`` tally
        and NO FAILED line -> False.

        Defense-in-depth, and honestly so: with the INTERNALERROR veto in
        place the real verify-log 2829 shape is already caught by that veto,
        so this fixture is not what rescues the motivating case. Its value is
        that it proves the failure-summary marker vetoes INDEPENDENTLY — if a
        future refactor drops or re-scopes the INTERNALERROR veto (exactly the
        drift that caused task 4066 in the first place), the 2829 shape is
        still caught here.

        The shape is not hypothetical: `pytest -q` writes the stats line with
        no ``=`` separator (verified by running it: ``1 failed, 1 passed in
        0.02s``), which is a genuinely reachable undecorated tally with no
        INTERNALERROR anywhere in the output.

        Isolating by construction: no INTERNALERROR / ERROR / FAILED / ``E``
        line, so only the failure-summary regex widening can green this.
        """
        result = verify._is_bare_xdist_worker_crash(
            _XDIST_CRASH_NO_FAILED_PLUS_UNDECORATED_SUMMARY_OUTPUT
        )
        assert result is False

    def test_crash_induced_loadscope_internalerror_is_false_by_design(self):
        """task 4066 amendment: a crash-INDUCED loadscope INTERNALERROR with
        ZERO genuine failures -> False, deliberately.

        This is the acknowledged cost of the fallback's INTERNALERROR veto,
        pinned so it reads as a decision rather than an oversight. Under
        ``--max-worker-restart=0`` a node-down can trip xdist's own scheduler
        (``xdist/scheduler/loadscope.py … KeyError: <WorkerController gwNN>``)
        — an artefact of the crash handling, attributable to no test. So this
        output IS a bare worker crash by intent, yet the veto returns False
        and routes it to the debugger instead of the bounded infra-retry.

        Why the veto is nevertheless kept un-narrowed: verify-log 2829's own
        INTERNALERROR is scheduler-origin too (compare the frames here with
        _XDIST_CRASH_REAL_LOG_2829_OUTPUT — identical modulo the removed
        failures), so excluding scheduler-origin frames would leave the
        motivating 8-real-failures case resting on the failure-summary marker
        alone, restoring the single-point-of-failure that billed for this bug.
        The failure direction is also the safe one: an infra crash sent to the
        debugger is loud and self-correcting, whereas the bug being fixed sent
        8 real failures to a silent retry.

        If a future change decides this cost is too high, THIS test is what it
        must consciously flip — see the second 'Accepted tradeoff' paragraph
        of _is_bare_xdist_worker_crash's docstring.
        """
        output = _XDIST_CRASH_INDUCED_LOADSCOPE_INTERNALERROR_OUTPUT
        # Pin the isolation: this is a crash + INTERNALERROR and nothing else,
        # so the verdict below is attributable to the INTERNALERROR veto alone.
        assert verify._XDIST_WORKER_CRASH_RE.search(output) is not None
        assert verify._PYTEST_FAILED_LINE_RE.findall(output) == []
        assert verify._PYTEST_TRACEBACK_E_RE.findall(output) == []
        assert verify._PYTEST_FAILURE_SUMMARY_RE.search(output) is None

        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_crash_attributed_failed_line_is_true(self):
        """task 5082: a FAILED line naming the CRASHED WORKER'S OWN in-flight
        test is an xdist artefact, not a verdict -> True.

        The esc-4292-3 shape. `xdist/dsession.py::handle_crashitem` synthesizes
        the report itself with ``outcome="failed"``, ``when="???"`` and a
        longrepr that is the crash message rather than a traceback; pytest then
        prints an ordinary-looking FAILED line for it. Before this widening
        that fabricated line defeated the discriminator and routed the run to
        the DEBUGGER to chase a test that never actually failed (and passes in
        isolation), instead of to the bounded infra retry.

        The marker profile is pinned on the fixture text first so the verdict
        is attributable: the crash notice and the ONLY FAILED line name the
        same test, and no INTERNALERROR / ERROR surface is present to veto.
        """
        output = XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT
        assert _failed_lines(output) == [f'FAILED {XDIST_IN_FLIGHT_NODEID}']
        assert _IN_FLIGHT_CRASH_NOTICE in output
        assert 'INTERNALERROR' not in output
        assert not any(line.startswith('ERROR ') for line in output.splitlines())

        assert verify._is_bare_xdist_worker_crash(output) is True

    def test_crash_attributed_failed_plus_unrelated_failed_is_false(self):
        """Crash-attributed FAILED line PLUS a genuine independent failure -> False.

        Strictness guard, the same one _XDIST_CRASH_KNOWN_FLAKE_PLUS_GENUINE_OUTPUT
        enforces for the allow-list clause: a real in-scope failure must still
        route to the debugger. Widening the acceptance predicate is never a
        licence to discount every FAILED line just because a worker died —
        task 4066 bills a concrete incident for that direction of error.
        """
        output = _XDIST_CRASH_ATTRIBUTED_PLUS_GENUINE_OUTPUT
        # Pin that BOTH failed lines are present and that no crash notice names
        # the second, so a False verdict here can only come from that one.
        assert len(_failed_lines(output)) == 2
        assert "crashed while running 'orchestrator/tests/test_x.py::test_real'" not in output

        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_crash_attributed_failed_plus_internalerror_is_false(self):
        """Crash-attributed FAILED line PLUS an INTERNALERROR -> False.

        The task-4066 veto must keep DOMINATING the new acceptance clause. An
        INTERNALERROR produces no FAILED line of its own, so the per-FAILED-line
        check would never see it — which is exactly why the veto sits above the
        per-line loop and must stay there untouched.
        """
        output = _XDIST_CRASH_ATTRIBUTED_PLUS_INTERNALERROR_OUTPUT
        # Isolate: the only FAILED line IS the crash-attributed one, so without
        # the veto the widened predicate alone would green this.
        assert _failed_lines(output) == _failed_lines(XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT)
        assert 'INTERNALERROR>' in output

        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_crashed_test_that_had_already_failed_is_false(self):
        """The crashed worker's in-flight test on TWO FAILED lines -> False.

        It failed in its call phase and THEN its worker died in teardown, so
        xdist forwarded the genuine report before adding its synthesized one.
        `handle_crashitem` synthesizes at most one report per node-id, so the
        second line is a real verdict and must reach the debugger: a crash
        notice naming a test is no licence to discount every line naming it.
        """
        output = XDIST_FAILED_THEN_CRASHED_OUTPUT
        # Both FAILED lines name the crash-attributed test, so a False verdict
        # can only come from the one-artefact-per-node-id rule.
        assert _failed_lines(output) == [
            f'FAILED {XDIST_IN_FLIGHT_NODEID} - AssertionError',
            f'FAILED {XDIST_IN_FLIGHT_NODEID}',
        ]
        assert _IN_FLIGHT_CRASH_NOTICE in output

        assert verify._is_bare_xdist_worker_crash(output) is False

    def test_failed_line_without_a_crash_notice_is_false(self):
        """A worker died, but no notice names the test it was running -> False.

        Attribution is read only from xdist's ``crashed while running`` notice,
        never guessed from the crash signature alone, so a FAILED line that no
        notice names stays the verdict it claims to be.
        """
        output = _XDIST_FAILED_LINE_WITHOUT_CRASH_NOTICE_OUTPUT
        assert 'node down: Not properly terminated' in output
        assert 'crashed while running' not in output
        assert _failed_lines(output) == [f'FAILED {XDIST_IN_FLIGHT_NODEID}']

        assert verify._is_bare_xdist_worker_crash(output) is False


class TestPytestFailureSummaryRegex:
    """task 4066: _PYTEST_FAILURE_SUMMARY_RE must match pytest's UNDECORATED
    tally line as well as the decorated one.

    pytest prints the stats line without ``=`` bars in two real, observed
    situations: when an ``INTERNALERROR`` aborts the session (verify-log 2829:
    ``8 failed, 6971 passed, 216 warnings in 131.42s (0:02:11)``), and under
    ``-q`` (``1 failed, 1 passed in 0.02s``). The original
    ``^=+ \\d+ failed.*=+$`` matched neither, which is half of why a run with
    8 genuine failures reclassified as transient infra.

    The regex has exactly two consumers, and both benefit: the
    no-FAILED-lines fallback in _is_bare_xdist_worker_crash (where a wider
    match strictly INCREASES strictness — it can only flip True -> False) and
    _extract_cause_hint's pattern-ladder rung 3.
    """

    # Decorated forms already matched before task 4066 — these are the
    # preservation guards for the widening, not new coverage.
    DECORATED_SAMPLES = (
        '========== 1 failed, 2 passed in 5.00s ==========',
        '=========================== 3 failed in 0.12s ============================',
    )

    # Undecorated forms, both transcribed verbatim from real output.
    UNDECORATED_SAMPLES = (
        '8 failed, 6971 passed, 216 warnings in 131.42s (0:02:11)',
        '1 failed, 1 passed in 0.56s',
    )

    # Over-reach guards: dropping the trailing ``=+$`` requirement must not
    # turn this into "any line mentioning failure".
    #
    # The two ``failed to fetch`` samples are the reason the pattern keeps
    # pytest's tally SHAPE (comma-joined ``<N> <word>`` parts + an ``in <N>s``
    # duration) instead of ``.*$``: this repo's verify path runs chained
    # ``cargo … && uv run pytest`` commands, so non-pytest retry chatter shares
    # the output. Rung 3 of _extract_cause_hint sits AHEAD of the ``error: ``,
    # ``… FAILED``, timeout-wrapper and ``ERROR: `` rungs, so a line matched
    # here pre-empts a genuinely more informative hint. Note the second one
    # carries an ``in 30s`` of its own — requiring a duration alone is not
    # enough to reject it.
    NON_SUMMARY_SAMPLES = (
        '1 xfailed, 2 passed in 3s',
        'no tests ran in 0.01s',
        'FAILED orchestrator/tests/test_x.py::test_y - AssertionError',
        '0 failedcases reported',
        '2 failed to fetch dependencies; retrying',
        '2 failed to fetch dependencies; retrying in 30s',
    )

    # A bar-only separator line immediately preceding an undecorated tally —
    # the shape wrapper/CI output produces when it echoes pytest's separator
    # but not its stats decoration.
    BAR_LINE_THEN_TALLY = (
        '=========================\n'
        '8 failed, 6971 passed in 1.00s\n'
    )

    def test_decorated_summary_forms_still_match(self):
        """PRESERVATION: the ``=``-decorated forms the existing fixtures use
        must keep matching after the widening."""
        for sample in self.DECORATED_SAMPLES:
            assert verify._PYTEST_FAILURE_SUMMARY_RE.search(sample) is not None, (
                f'decorated summary no longer matches: {sample!r}'
            )

    def test_undecorated_summary_forms_match(self):
        """The real undecorated tallies — verify-log 2829's INTERNALERROR-abort
        line and the `pytest -q` form — must match."""
        for sample in self.UNDECORATED_SAMPLES:
            assert verify._PYTEST_FAILURE_SUMMARY_RE.search(sample) is not None, (
                f'undecorated summary not matched: {sample!r}'
            )

    def test_non_failure_lines_do_not_match(self):
        """Over-reach guards: an xfail tally, a no-tests-ran line, a FAILED
        node-id line, ``0 failedcases`` (word-boundary guard) and non-pytest
        ``N failed to …`` retry chatter must all stay unmatched."""
        for sample in self.NON_SUMMARY_SAMPLES:
            assert verify._PYTEST_FAILURE_SUMMARY_RE.search(sample) is None, (
                f'over-reach — matched a non-summary line: {sample!r}'
            )

    def test_match_never_spans_a_line_break(self):
        """The optional ``=`` decoration group must not swallow a NEWLINE.

        ``\\s`` matches ``\\n``, so under re.MULTILINE an optional ``(?:=+\\s+)?``
        prefix happily starts on a bar-only separator line and runs into the
        tally on the NEXT line — making group(0) two lines long.
        _extract_cause_hint returns ``m.group(0).strip()[:200]`` and documents
        the result as a single line, so that match would put a line break into
        a cause hint that flows on into failure reports and events. Pinning
        the horizontal-whitespace class here because every other sample in
        this class is a single-line string and so cannot catch it.
        """
        match = verify._PYTEST_FAILURE_SUMMARY_RE.search(self.BAR_LINE_THEN_TALLY)
        assert match is not None, 'the tally line itself must still match'
        assert '\n' not in match.group(0), (
            f'match spans a line break: {match.group(0)!r}'
        )
        assert match.group(0) == '8 failed, 6971 passed in 1.00s'


class TestRunVerificationXdistWorkerCrashRetry:
    """task 2365 step-3/4: run_verification raises VerifyInfraError on a bare
    pytest-xdist worker crash so the task-path retry wrapper
    (_run_scoped_verification_with_infra_retry) retries the whole scoped
    verification with backoff instead of the debugfix loop invoking the
    DEBUGGER on a non-reproducible infra flake (esc-2286-21).

    Mirrors TestRunVerificationEnvRecovery's `_run_cmd` mocking pattern.
    RED today (before step-4): case (a) returns a failed VerifyResult
    (category='unknown_test_failure') instead of raising; cases (b)/(c) are
    guards that must hold both before and after step-4.
    """

    def _make_config(self, tmp_path: Path) -> OrchestratorConfig:
        # lint/type are non-Optional str fields on OrchestratorConfig (unlike
        # ModuleConfig, which allows None to mean "skip") — use harmless
        # always-succeeding placeholders so only the 'test' check is under
        # test here.
        return OrchestratorConfig(
            project_root=tmp_path,
            test_command='uv run pytest tests/',
            lint_command='echo lint',
            type_check_command='echo type',
        )

    @pytest.mark.asyncio
    async def test_bare_worker_crash_raises_verify_infra_error(self, tmp_path: Path):
        """Case (a): a bare worker crash raises VerifyInfraError(phase='xdist_worker_crash')."""
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, XDIST_WORKER_CRASH_OUTPUT, False
            return 0, '', False

        with (
            patch('orchestrator.verify._run_cmd', side_effect=fake_cmd),
            pytest.raises(verify.VerifyInfraError) as exc_info,
        ):
            await verify.run_verification(tmp_path, config)

        assert exc_info.value.phase == 'xdist_worker_crash'
        assert exc_info.value.errno is None
        assert XDIST_IN_FLIGHT_NODEID in str(exc_info.value)

    @staticmethod
    def _make_persisting_config(
        tmp_path: Path, test_command: str = 'uv run pytest tests/',
    ) -> OrchestratorConfig:
        (tmp_path / '.task').mkdir(exist_ok=True)
        return OrchestratorConfig(
            project_root=tmp_path,
            test_command=test_command,
            lint_command='echo lint',
            type_check_command='echo type',
            verify_admission_enabled=False,
            verify_cold_preprovision_command='',
        )

    @staticmethod
    def _streaming_fake_cmd(pytest_result):
        """A `_run_cmd` stub that streams pytest output to *log_path* as the real one does.

        *pytest_result* maps the spawn's cwd to the ``(rc, output)`` pytest returns.
        """

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' not in cmd:
                return 0, '', False
            rc, output = pytest_result(Path(cwd))
            if log_path is not None:
                Path(log_path).write_text(output)
            return rc, output, False

        return fake_cmd

    @pytest.mark.asyncio
    async def test_task_path_crash_archives_its_log_before_raising(self, tmp_path: Path):
        config = self._make_persisting_config(tmp_path)
        archive_root = tmp_path / 'verify-logs'
        fake_cmd = self._streaming_fake_cmd(
            lambda cwd: (1, XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT),
        )

        with (
            patch('orchestrator.verify._run_cmd', side_effect=fake_cmd),
            pytest.raises(verify.VerifyInfraError) as exc_info,
        ):
            await verify.run_verification(
                tmp_path, config, attempt_id=1, task_id='5527', archive_root=archive_root,
            )

        exc = exc_info.value
        assert exc.phase == 'xdist_worker_crash'
        assert exc.errno is None
        archived_logs = list((archive_root / '5527').glob('attempt-1.test-*.log'))
        assert len(archived_logs) == 1
        assert XDIST_IN_FLIGHT_NODEID in archived_logs[0].read_text()
        archived_summaries = list((archive_root / '5527').glob('attempt-1.summary-*.json'))
        assert len(archived_summaries) == 1
        summary = json.loads(archived_summaries[0].read_text())
        assert summary['role'] == 'task'
        assert summary['category'] == classify_failure(
            ToolKind.PYTEST, 1, XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT, False,
        ) == 'test_failure'
        assert 'xdist_worker_crash' in summary['cause_hint']
        assert (tmp_path / '.task' / 'verify' / 'attempt-1.summary.json').exists()
        assert XDIST_IN_FLIGHT_NODEID in str(exc)
        assert str(archived_logs[0]) in str(exc)

    @pytest.mark.asyncio
    async def test_segmented_task_leg_crash_archives_the_aggregated_log(
        self, tmp_path: Path,
    ):
        config = self._make_persisting_config(
            tmp_path,
            test_command='cd shared && uv run pytest tests/ && cd ../orchestrator && uv run pytest tests/',
        )
        (tmp_path / 'shared').mkdir()
        (tmp_path / 'orchestrator').mkdir()
        archive_root = tmp_path / 'verify-logs'
        fake_cmd = self._streaming_fake_cmd(
            lambda cwd: (
                (1, XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT)
                if cwd.name == 'shared'
                else (0, '3 passed in 0.10s\n')
            ),
        )

        with (
            patch('orchestrator.verify._run_cmd', side_effect=fake_cmd),
            pytest.raises(verify.VerifyInfraError) as exc_info,
        ):
            await verify.run_verification(
                tmp_path, config, attempt_id=1, task_id='5527',
                archive_root=archive_root, segment_chained_test=True,
            )

        worktree_test_log = tmp_path / '.task' / 'verify' / 'attempt-1.test.log'
        assert worktree_test_log.exists()
        assert XDIST_IN_FLIGHT_NODEID in worktree_test_log.read_text()
        archived_logs = list((archive_root / '5527').glob('attempt-1.test-*.log'))
        assert len(archived_logs) == 1
        assert XDIST_IN_FLIGHT_NODEID in archived_logs[0].read_text()
        assert str(archived_logs[0]) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_crash_without_archive_root_names_the_worktree_log(self, tmp_path: Path):
        config = self._make_persisting_config(tmp_path)
        fake_cmd = self._streaming_fake_cmd(
            lambda cwd: (1, XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT),
        )

        with (
            patch('orchestrator.verify._run_cmd', side_effect=fake_cmd),
            pytest.raises(verify.VerifyInfraError) as exc_info,
        ):
            await verify.run_verification(
                tmp_path, config, attempt_id=1, task_id='5527', archive_root=None,
            )

        worktree_test_log = tmp_path / '.task' / 'verify' / 'attempt-1.test.log'
        assert worktree_test_log.exists()
        assert XDIST_IN_FLIGHT_NODEID in str(exc_info.value)
        assert str(worktree_test_log) in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_genuine_failure_beside_crash_is_not_force_archived(self, tmp_path: Path):
        config = self._make_persisting_config(tmp_path)
        archive_root = tmp_path / 'verify-logs'
        fake_cmd = self._streaming_fake_cmd(
            lambda cwd: (1, _XDIST_CRASH_WITH_REAL_FAILURE_OUTPUT),
        )

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(
                tmp_path, config, attempt_id=1, task_id='5527', archive_root=archive_root,
            )

        assert result.passed is False
        assert result.category == 'test_failure'
        assert list((archive_root / '5527').glob('attempt-1.test-*.log')) == []

    @pytest.mark.asyncio
    async def test_merge_verify_crash_still_returns_and_archives(self, tmp_path: Path):
        config = self._make_persisting_config(tmp_path)
        archive_root = tmp_path / 'verify-logs'
        fake_cmd = self._streaming_fake_cmd(
            lambda cwd: (1, XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT),
        )

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(
                tmp_path, config, is_merge_verify=True, role='merge',
                task_id='5527', archive_root=archive_root,
            )

        assert result.passed is False
        assert result.archive_log_paths
        assert all(Path(p).exists() for p in result.archive_log_paths)

    @pytest.mark.asyncio
    async def test_crash_with_real_failure_does_not_raise(self, tmp_path: Path):
        """Case (b): a real failure alongside the crash signature must NOT be
        masked — run_verification returns a failed VerifyResult instead of
        raising."""
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, _XDIST_CRASH_WITH_REAL_FAILURE_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert result.category == 'test_failure'

    @pytest.mark.asyncio
    async def test_crash_with_formerly_exempt_test_failure_does_not_raise(
        self, tmp_path: Path,
    ):
        """Acceptance: a failure of the once-allow-listed test beside a crash
        routes to the debugger as a real failure — no infra retry."""
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, _XDIST_CRASH_WITH_FORMERLY_EXEMPT_TEST_FAILURE_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert result.category == 'test_failure'

    @pytest.mark.asyncio
    async def test_merge_verify_does_not_raise(self, tmp_path: Path):
        """Case (c): the merge path (is_merge_verify=True) has no VerifyInfraError
        handler — an uncaught raise there would stall the merge queue, so the
        gate must not fire."""
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, XDIST_WORKER_CRASH_OUTPUT, False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config, is_merge_verify=True)

        assert result.passed is False

    @pytest.mark.asyncio
    async def test_crash_with_concurrent_lint_failure_does_not_raise(self, tmp_path: Path):
        """Co-occurrence guard: a bare worker crash on the test leg must not
        divert a genuine, simultaneous lint failure onto the infra-retry path.

        _is_bare_xdist_worker_crash only inspects test_out, so a real lint
        regression happening at the same time as the crash would otherwise be
        silently discarded by the raise (routing to infra_hold/retry instead
        of being surfaced). The gate additionally requires lint_rc == 0 and
        type_rc == 0 so it only fires when the crashed test leg is the ONLY
        non-zero check.
        """
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, XDIST_WORKER_CRASH_OUTPUT, False
            if 'lint' in cmd:
                return 1, 'file.py:10:1: E501 line too long\n', False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert 'lint issues' in result.summary

    @pytest.mark.asyncio
    async def test_crash_with_concurrent_type_failure_does_not_raise(self, tmp_path: Path):
        """Same co-occurrence guard as above, for the type-check leg."""
        config = self._make_config(tmp_path)

        async def fake_cmd(cmd, cwd, timeout, env=None, log_path=None, **kwargs):
            if 'pytest' in cmd:
                return 1, XDIST_WORKER_CRASH_OUTPUT, False
            if 'type' in cmd:
                return 1, 'file.py:3: error: Incompatible return value type\n', False
            return 0, '', False

        with patch('orchestrator.verify._run_cmd', side_effect=fake_cmd):
            result = await verify.run_verification(tmp_path, config)

        assert result.passed is False
        assert 'type errors' in result.summary
