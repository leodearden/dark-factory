"""Tests for the ONE isolated-rerun discriminator (flake-ledger PRD task β).

`plans/flake-ledger-prd.md` §8.1: extract a single
``confirm_isolated_rerun_verdict`` that both existing gates
(``confirm_merge_verify_flake_suppressible`` and
``_main_probe_failure_is_isolated_flake``) become thin wrappers over, so the
two can no longer drift into different notions of "passes in isolation"
(INV-5, no-lockstep-duplication), and so the facts each gate currently drops
on the floor as a bare ``return None`` become a typed ``FlakeSuppression``
verdict (INV-2, structured-facts-at-failure).

The discriminator lives in ``orchestrator/src/orchestrator/verify.py``, NOT in
``flake_ledger.py``: both existing suites patch verify's MODULE GLOBALS by
attribute (``patch.object(verify_module, 'run_verification', ...)`` etc.), and
a discriminator holding its own ``from orchestrator.verify import ...``
binding would silently miss every one of those patches. It imports only the
three vocabulary types (``FlakeVerdict``, ``FlakeCallSite``,
``FlakeSuppression``) from ``flake_ledger`` and never re-declares them.

Test structure mirrors test_verify_merge_flake_suppression.py and
test_verify_preexisting_main_break.py — the house style for this area: a fake
on-disk project layout so the node-id -> subproject existence mapping runs
against real files, ``run_verification`` patched so no real subprocess runs,
a REAL ``OrchestratorConfig`` (never a bare MagicMock — the
``check_bare_magicmock_config`` lint gate), and ``unittest.mock.patch``
exclusively (neither existing file uses pytest ``monkeypatch``).
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _sibling_leg_fixtures import sibling_without_verdict_session
from _uv_lock_fixture import minimal_uv_lock
from _xdist_crash_fixtures import (
    COMPLETE_SESSION_FAILED_NODEID,
    PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT,
    XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT,
    XDIST_IN_FLIGHT_NODEID,
    XDIST_Q_KILLED_AFTER_RECOVERED_CRASH_OUTPUT,
    XDIST_Q_RECOVERED_OUTPUT,
    XDIST_Q_TRUNCATED_OUTPUT,
    XDIST_Q_TRUNCATED_THEN_COMPLETED_MODULE_OUTPUT,
    XDIST_SESSION_ABORTED_OUTPUT,
)

from orchestrator.config import GitConfig, ModuleConfig, OrchestratorConfig
from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import FailureCategory


def _make_config(tmp_path: Path, *, test_command: str | None = None) -> OrchestratorConfig:
    """A real minimal OrchestratorConfig (never a bare MagicMock — the
    check_bare_magicmock_config lint gate). run_verification is fully patched
    in these tests, so only project_root/git are load-bearing, plus the root
    *test_command* where given, which outranks the operational yaml's.
    """
    config = OrchestratorConfig(
        project_root=tmp_path,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )
    return config if test_command is None else config.model_copy(update={'test_command': test_command})


def _materialize(worktree: Path, *relpaths: str) -> None:
    """Create real files at *relpaths* under *worktree* so the node-id ->
    subproject existence mapping (`(worktree / prefix / file).exists()` etc.)
    resolves against disk without a real git checkout.
    """
    for rel in relpaths:
        p = worktree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('def test_x():\n    pass\n')


def _role_asked_at(call_site: str) -> Literal['merge', 'task']:
    """The role each gate's wrapper binds: the merge gate asks at merge."""
    return 'merge' if call_site == 'merge_gate' else 'task'


def _module_config(prefix: str) -> ModuleConfig:
    """A subproject whose commands mirror dark_factory's per-subproject
    shape (``uv run --project X --directory X pytest ...``).

    Retains the PAIRED spelling deliberately: task 3830 retired that pairing
    from the live orchestrator.yaml files (now ``--directory X`` alone), but
    uv still accepts it and this fixture exercises the parser's both-flags
    path, so it is real coverage rather than a stale mirror.
    """
    return ModuleConfig(
        prefix=prefix,
        test_command=(
            f'uv run --project {prefix} --directory {prefix} '
            'pytest tests/ --tb=short -q'
        ),
        lint_command=f'uv run --project {prefix} ruff check src/',
        type_check_command=f'uv run --project {prefix} pyright src/',
    )


def _result(passed: bool, *, category: str = '') -> VerifyResult:
    return VerifyResult(
        passed=passed,
        test_output='',
        lint_output='',
        type_output='',
        summary='ok' if passed else 'fail',
        category=category or ('' if passed else 'test_failure'),
    )


def _rerun_result(
    test_output: str, *, category: str = 'unknown_test_failure',
) -> VerifyResult:
    """A red re-run that names its failures in *test_output*, as `_result` cannot."""
    return VerifyResult(
        passed=False,
        test_output=test_output,
        lint_output='',
        type_output='',
        summary='fail',
        category=category,
    )


def _fmt_log(call) -> str:
    """Render a mocked ``logger.<level>(fmt, *args)`` call to its final text,
    so a substring assertion sees what an operator would actually read."""
    args = call.args
    if not args:
        return ''
    return (args[0] % args[1:]) if len(args) > 1 else str(args[0])


# ---------------------------------------------------------------------------
# Shared fixtures: two FAILED node-ids owned by one subproject file, so they
# group into ONE isolated re-run (mirrors test_verify_merge_flake_suppression's
# B1), from a session that ran to completion. The merge gate refuses a
# worker-death output before any re-run (task 5492); that is
# TestTruncatedSessionIsUnconfirmable's.
# ---------------------------------------------------------------------------

FAILED_ID = 'orchestrator/tests/test_x.py::test_y'
SECOND_FAILED_ID = 'orchestrator/tests/test_x.py::test_z'
TEST_OUTPUT = (
    f'FAILED {FAILED_ID}\n'
    f'FAILED {SECOND_FAILED_ID}\n'
    '2 failed, 21081 passed in 1500.00s\n'
)

#: A test_output with no recoverable pytest node-id (a lint-shaped failure).
NO_NODEID_TEST_OUTPUT = 'ruff: 3 errors found in src/\n'


def _failing_result(
    test_output: str = TEST_OUTPUT,
    *,
    lint_output: str = '',
    type_output: str = '',
    failing_leg_categories: Sequence[str] | None = ('test_failure',),
) -> VerifyResult:
    """The failing VerifyResult handed to the discriminator.

    Records one category per failing leg by default, as production
    ``run_verification`` always does; pass ``None`` or ``()`` to model a
    result whose legs were never recorded.
    """
    return VerifyResult(
        passed=False,
        test_output=test_output,
        lint_output=lint_output,
        type_output=type_output,
        summary='fail',
        category='test_failure',
        cause_hint=f'FAILED {FAILED_ID}',
        failing_leg_categories=(
            None if failing_leg_categories is None else list(failing_leg_categories)
        ),
    )


# ---------------------------------------------------------------------------
# S1: the 3-valued isolated-rerun outcome that `_run_isolated_confirm_group`
# currently destroys by collapsing "genuinely failed" and "could not be
# re-run" into one False.
# ---------------------------------------------------------------------------

#: A category in INFRA_TRANSIENT_CATEGORIES — never trusted as confirmation
#: EITHER WAY (its own log line already says "unconfirmable, not counted as a
#: pass"; today that fact dies in the log while the bool says False).
_INFRA_CATEGORY = 'pytest_internalerror'

#: pytest REJECTED the argv we synthesised for the re-run (task 5580), so no
#: test ran and nothing in the result is a verdict about the code. Deliberately
#: NOT a member of INFRA_TRANSIENT_CATEGORIES — that set drives bounded retry
#: windows, and re-running a byte-identical rejected command cannot help.
_REJECTED_CATEGORY = 'pytest_usage_error'


class TestRunIsolatedConfirmGroupOutcome:
    """`_run_isolated_confirm_group_observation().outcome` -> `_RerunOutcome`
    (3-valued).

    RED today: neither `_RerunOutcome` nor
    `_run_isolated_confirm_group_observation` exists.

    Pins the OUTCOME off the observation directly — the source of truth — so no
    pass-through layer has to exist merely to give these assertions a name.
    """

    def _run(self, verify_module, config, tmp_path):
        return asyncio.run(
            verify_module._run_isolated_confirm_group_observation(
                tmp_path, config, _module_config('orchestrator'), role='task',
            )
        ).outcome

    def test_any_attempt_passing_yields_passed_and_short_circuits(
        self, tmp_path: Path,
    ) -> None:
        """A pass on attempt 1 short-circuits — no second attempt is spent."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.passed, outcome
        assert rv.await_count == 1, (
            f'A pass must short-circuit the attempt loop, got '
            f'{rv.await_count} awaits'
        )

    def test_all_attempts_ordinary_failure_yields_failed(
        self, tmp_path: Path,
    ) -> None:
        """Every attempt returns an ordinary red -> `failed`, and the full
        `_SWEEP_CONFIRM_MAX_ATTEMPTS` budget is spent."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(False))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.failed, outcome
        assert rv.await_count == verify_module._SWEEP_CONFIRM_MAX_ATTEMPTS, (
            rv.await_count
        )

    def test_all_attempts_infra_sentinel_yields_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        """An infra-sentinel category is "we could not re-run", NEVER "the test
        is really red" — the distinction the bool return destroys."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(False, category=_INFRA_CATEGORY))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.unconfirmable, outcome

    def test_infra_sentinel_paired_with_passed_true_is_still_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        """Category-first, deliberately independent of the passed flag —
        mirrors run_main_tip_sweep's own INFRA_TRANSIENT_CATEGORIES branch."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True, category=_INFRA_CATEGORY))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.unconfirmable, outcome

    def test_all_attempts_rejected_command_yields_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        """pytest refusing our argv is "we could not re-run", not a red.

        The engine judges a command IT constructed. A rejection says the
        command was malformed — which is a fact about this module, not about
        the branch — so calling it `failed` would launder a defect here into
        a verdict about the code under test. That is exactly what 350 merge
        gate observations did.
        """
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(False, category=_REJECTED_CATEGORY))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.unconfirmable, outcome

    def test_rejected_command_paired_with_passed_true_is_still_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        """Category-FIRST, like the infra-sentinel arm beside it: a rejected
        command is not trusted as confirmation in EITHER direction."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True, category=_REJECTED_CATEGORY))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.unconfirmable, outcome

    def test_every_attempt_raising_yields_unconfirmable_and_never_propagates(
        self, tmp_path: Path,
    ) -> None:
        """A raise is "could not re-run", not evidence of a real red."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(side_effect=RuntimeError('boom'))
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.unconfirmable, outcome
        assert rv.await_count == verify_module._SWEEP_CONFIRM_MAX_ATTEMPTS, (
            rv.await_count
        )

    def test_mixed_infra_then_ordinary_failure_yields_failed(
        self, tmp_path: Path,
    ) -> None:
        """A genuine failure observed ANYWHERE outranks "could not re-run"
        (and a pass anywhere outranks both) — the precedence that keeps an
        unconfirmable verdict honest rather than merely absorbing reds."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(side_effect=[
            _result(False, category=_INFRA_CATEGORY),
            _result(False),
        ])
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.failed, outcome

    def test_mixed_ordinary_failure_then_pass_yields_passed(
        self, tmp_path: Path,
    ) -> None:
        """A pass outranks a prior genuine failure — today's semantics
        (`return True` as soon as any attempt passes) preserved exactly."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        rv = AsyncMock(side_effect=[_result(False), _result(True)])
        with patch.object(verify_module, 'run_verification', rv):
            outcome = self._run(verify_module, config, tmp_path)

        assert outcome is verify_module._RerunOutcome.passed, outcome


class TestRunIsolatedConfirmGroupBackCompat:
    """`_run_isolated_confirm_group` still returns a plain `bool`.

    Its ONE remaining caller, `confirm_main_tip_failure_is_real`, must not
    observe the S2 refactor at all: True iff `passed`, False for BOTH `failed`
    and `unconfirmable`. (The merge gate and the main probe were the other two
    callers before they became thin wrappers over the discriminator, which
    consumes the observation directly.)
    """

    def _run(self, verify_module, config, tmp_path):
        return asyncio.run(
            verify_module._run_isolated_confirm_group(
                tmp_path, config, _module_config('orchestrator'),
            )
        )

    def test_pass_returns_true(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            got = self._run(verify_module, config, tmp_path)

        assert got is True, got

    def test_ordinary_failure_returns_false(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(False)),
        ):
            got = self._run(verify_module, config, tmp_path)

        assert got is False, got

    def test_infra_sentinel_returns_false_not_true(self, tmp_path: Path) -> None:
        """`unconfirmable` must NOT leak out of the bool shim as a pass — that
        would newly suppress reds at the legacy call site."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        with patch.object(
            verify_module,
            'run_verification',
            AsyncMock(return_value=_result(False, category=_INFRA_CATEGORY)),
        ):
            got = self._run(verify_module, config, tmp_path)

        assert got is False, got

    def test_raising_attempts_return_false_and_never_propagate(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        with patch.object(
            verify_module, 'run_verification', AsyncMock(side_effect=RuntimeError('boom')),
        ):
            got = self._run(verify_module, config, tmp_path)

        assert got is False, got


# ---------------------------------------------------------------------------
# S3: the ONE discriminator — `confirm_isolated_rerun_verdict` — and its
# fully-populated FlakeSuppression on the happy path.
# ---------------------------------------------------------------------------


def _psi(cpu_some10: float, *, read_ok: bool = True):
    """A shared.psi.PsiSample with only cpu_some10 / read_ok load-bearing."""
    from shared.psi import PsiSample

    return PsiSample(
        cpu_some10=cpu_some10,
        mem_some10=0.0,
        mem_full10=0.0,
        io_some10=0.0,
        read_ok=read_ok,
    )


class TestConfirmIsolatedRerunVerdictMergeGate:
    """`confirm_isolated_rerun_verdict(worktree, config, module_configs,
    failing_result, *, call_site, ...) -> FlakeSuppression` at the merge gate.

    RED today: confirm_isolated_rerun_verdict does not exist.
    """

    def _run(self, verify_module, config, module_configs, failing, worktree, **kw):
        return asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                worktree, config, module_configs, failing,
                call_site='merge_gate', role='merge', **kw,
            )
        )

    def test_happy_path_returns_populated_flake_suppression(
        self, tmp_path: Path,
    ) -> None:
        """A clean isolated re-run yields a FULLY-populated FlakeSuppression —
        the whole point of β: the verdict is an object with provenance, not a
        bare list."""
        from datetime import datetime

        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import (
            FlakeCallSite,
            FlakeSuppression,
            FlakeVerdict,
        )

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))

        with (
            patch.object(verify_module, 'run_verification', rv),
            patch.object(
                verify_module, 'read_psi_sample', MagicMock(return_value=_psi(12.5)),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert isinstance(s, FlakeSuppression), s
        assert s.verdict is FlakeVerdict.passes_in_isolation, s.verdict
        # RAW extracted node-ids in extraction order — never the
        # prefix-qualified group ids the re-run command is built from.
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids
        assert s.call_site == FlakeCallSite.merge_gate, s.call_site
        assert s.unconfirmable_reason is None, s.unconfirmable_reason
        assert s.runner == 'local', s.runner
        # ISO-8601 and TIMEZONE-AWARE — asserted by parsing, never by matching
        # a literal string.
        stamped = datetime.fromisoformat(s.observed_at)
        assert stamped.tzinfo is not None, s.observed_at
        assert s.psi_cpu_some10 == 12.5, s.psi_cpu_some10

    def test_psi_read_not_ok_maps_to_none(self, tmp_path: Path) -> None:
        """`read_ok=False` is shared.psi's documented fail-open sentinel; the
        contract says psi_cpu_some10 is None in that case, NOT 0.0."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(
                verify_module,
                'read_psi_sample',
                MagicMock(return_value=_psi(0.0, read_ok=False)),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s.verdict
        assert s.psi_cpu_some10 is None, s.psi_cpu_some10

    def test_psi_is_optional_float_without_patching(self, tmp_path: Path) -> None:
        """Unpatched, against the real host: still None-or-float, never a
        crash and never a str."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.psi_cpu_some10 is None or isinstance(s.psi_cpu_some10, float), (
            s.psi_cpu_some10
        )

    def test_isolated_command_shape_and_same_tree(self, tmp_path: Path) -> None:
        """INV-3 (SAME-TREE) + INV-4 (serial, isolated, generous timeout), and
        the merge gate's single-shot merge-role call shape."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))

        with patch.object(verify_module, 'run_verification', rv):
            self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        rv.assert_awaited_once()
        # SAME-TREE: the discriminator judges the tree it was HANDED.
        assert rv.call_args.args[0] is tmp_path, rv.call_args.args[0]
        called_mc = rv.call_args.args[2]
        assert '-p no:xdist' in called_mc.test_command, called_mc.test_command
        assert '-o addopts=' in called_mc.test_command, called_mc.test_command
        assert (
            f'--timeout {verify_module._MERGE_FLAKE_CONFIRM_TIMEOUT_SECS}'
            in called_mc.test_command
        ), called_mc.test_command
        assert FAILED_ID in called_mc.test_command, called_mc.test_command
        assert called_mc.lint_command is None, called_mc.lint_command
        assert called_mc.type_check_command is None, called_mc.type_check_command
        # Merge-role, single-shot, cold-timeout semantics.
        assert rv.call_args.kwargs['max_retries'] == 0, rv.call_args.kwargs
        assert rv.call_args.kwargs['is_merge_verify'] is True, rv.call_args.kwargs
        assert rv.call_args.kwargs['role'] == 'merge', rv.call_args.kwargs

    def test_injected_now_is_used_verbatim(self, tmp_path: Path) -> None:
        """`now=` is the determinism seam (α's own open_debt(..., now=None)
        precedent), so a test can pin observed_at without a wall-clock race."""
        from datetime import UTC, datetime

        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        fixed = datetime(2026, 8, 7, 12, 34, 56, tzinfo=UTC)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path, now=fixed,
            )

        assert s.observed_at == fixed.isoformat(), s.observed_at

    def test_runner_defaults_to_local_and_is_overridable(
        self, tmp_path: Path,
    ) -> None:
        """`runner` exists so task ε can supply the true origin at the remote
        boundary; 'local' is correct for both of β's in-process call sites."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path, runner='builder-07',
            )

        assert s.runner == 'builder-07', s.runner

    def test_xdist_loadgroup_ids_are_rerun_and_recorded_without_their_group_suffix(
        self, tmp_path: Path,
    ) -> None:
        """Task 7091: pytest rejects ``<id>@<group>`` as 'not found', which once
        turned every loadgroup flake into fails_in_isolation."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        grouped_output = (
            'FAILED orchestrator/tests/test_x.py::test_y[p]@grp - AssertionError: boom\n'
            'FAILED orchestrator/tests/test_x.py::TestBox::test_z@grp - AssertionError: boom\n'
            '2 failed, 21081 passed in 1500.00s\n'
        )

        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(test_output=grouped_output), tmp_path,
            )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s.verdict
        assert s.test_ids == (
            'orchestrator/tests/test_x.py::test_y[p]',
            'orchestrator/tests/test_x.py::TestBox::test_z',
        ), s.test_ids
        rerun_command = rv.call_args.args[2].test_command
        assert 'orchestrator/tests/test_x.py::test_y[p]' in shlex.split(rerun_command), rerun_command
        assert '@grp' not in rerun_command, rerun_command


# ---------------------------------------------------------------------------
# S5: TOTALITY (INV-2) — every non-pass path returns a FlakeSuppression, never
# None, and `unconfirmable` is DISTINGUISHABLE from `fails_in_isolation`.
# ---------------------------------------------------------------------------


class TestTheMergeGateReRunsOnlyAtMerge:
    """The merge gate's policy fixes its re-run role. Asked at another role, the
    discriminator refuses before it re-runs anything, naming the site and the role."""

    def test_a_merge_gate_asked_at_task_is_refused(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        rerun = AsyncMock(return_value=_result(True))

        with (
            patch.object(verify_module, 'run_verification', rerun),
            pytest.raises(ValueError, match=r"call_site=merge_gate .*role='task'"),
        ):
            asyncio.run(
                verify_module.confirm_isolated_rerun_verdict(
                    tmp_path, _make_config(tmp_path), [_module_config('orchestrator')],
                    _failing_result(), call_site='merge_gate', role='task',
                )
            )

        rerun.assert_not_awaited()


class TestConfirmIsolatedRerunVerdictTotality:
    """The whole point of β: the facts both gates drop today as a bare
    `return None` become typed verdicts with named reasons."""

    def _run(self, verify_module, config, module_configs, failing, worktree):
        return asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                worktree, config, module_configs, failing,
                call_site='merge_gate', role='merge',
            )
        )

    def test_no_recoverable_node_ids_is_unconfirmable(self, tmp_path: Path) -> None:
        """A lint-shaped failure names no test — we examined NOTHING, so
        test_ids is empty and no re-run is attempted."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(NO_NODEID_TEST_OUTPUT), tmp_path,
            )

        assert s is not None, s
        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.test_ids == (), s.test_ids
        assert s.unconfirmable_reason == 'no_recoverable_node_ids', (
            s.unconfirmable_reason
        )
        rv.assert_not_awaited()

    def test_unmapped_node_id_is_unconfirmable_and_keeps_the_ids(
        self, tmp_path: Path,
    ) -> None:
        """Nothing materialized on disk -> the real helper returns its None
        sentinel. We DID examine specific tests, so they are named (PRD B6)."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s is not None, s
        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids
        assert s.unconfirmable_reason == 'node_ids_unmapped_to_subproject', (
            s.unconfirmable_reason
        )
        rv.assert_not_awaited()

    def test_grouping_none_sentinel_is_unconfirmable(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        with (
            patch.object(verify_module, 'run_verification', rv),
            patch.object(
                verify_module,
                '_group_node_ids_by_subproject',
                MagicMock(return_value=None),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == 'node_ids_unmapped_to_subproject', (
            s.unconfirmable_reason
        )
        rv.assert_not_awaited()

    def test_grouping_empty_dict_sentinel_is_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        """An empty dict is ZERO evidence and must never reach the "all groups
        confirmed" return — pins the `not groups` guard, not an `is None`
        check. Falling through would suppress a genuinely red merge having run
        zero isolated re-runs."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))
        with (
            patch.object(verify_module, 'run_verification', rv),
            patch.object(
                verify_module,
                '_group_node_ids_by_subproject',
                MagicMock(return_value={}),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == 'node_ids_unmapped_to_subproject', (
            s.unconfirmable_reason
        )
        rv.assert_not_awaited()

    def test_rerun_still_failing_is_fails_in_isolation(self, tmp_path: Path) -> None:
        """A REAL red — the one verdict that means "this is not a flake"."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(False)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids
        assert s.unconfirmable_reason is None, s.unconfirmable_reason

    def test_infra_sentinel_rerun_is_unconfirmable_naming_the_category(
        self, tmp_path: Path,
    ) -> None:
        """An infra sentinel is never trusted as confirmation EITHER WAY — so
        it must NOT be reported as a real red. Category-first, deliberately
        independent of the passed flag."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        with patch.object(
            verify_module,
            'run_verification',
            AsyncMock(return_value=_result(True, category=_INFRA_CATEGORY)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason is not None
        assert s.unconfirmable_reason.startswith('infra_transient_rerun:'), (
            s.unconfirmable_reason
        )
        assert _INFRA_CATEGORY in s.unconfirmable_reason, s.unconfirmable_reason
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids

    def test_unconfirmable_is_never_conflated_with_not_a_flake(
        self, tmp_path: Path,
    ) -> None:
        """THE claim this task is built on, spelled out: for BOTH mapping
        failures the answer is a verdict that is neither None nor
        `fails_in_isolation`. "We could not tell" is not "it is really red"."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        config = _make_config(tmp_path)
        module_configs = [_module_config('orchestrator')]

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            # (a) nothing to examine
            no_ids = self._run(
                verify_module, config, module_configs,
                _failing_result(NO_NODEID_TEST_OUTPUT), tmp_path,
            )
            # (b) examined, but unmappable
            unmapped = self._run(
                verify_module, config, module_configs, _failing_result(), tmp_path,
            )

        for s in (no_ids, unmapped):
            assert s is not None, 'the discriminator is TOTAL — never None'
            assert s.verdict != FlakeVerdict.fails_in_isolation, s.verdict
            assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
            assert s.unconfirmable_reason, s.unconfirmable_reason

    def test_unmapped_path_still_logs_not_suppressing_with_the_node_id(
        self, tmp_path: Path,
    ) -> None:
        """The merge-lane operator line survives the extraction verbatim —
        `test_unmapped_node_id_logs_not_suppressing` in the existing suite
        matches on exactly this."""
        from orchestrator import verify as verify_module

        config = _make_config(tmp_path)
        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(verify_module, 'logger') as mock_logger,
        ):
            self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        rendered = [_fmt_log(call) for call in mock_logger.info.call_args_list]
        matching = [
            msg for msg in rendered
            if 'not suppressing' in msg and FAILED_ID in msg
        ]
        assert len(matching) == 1, (
            f'Expected exactly ONE merge-lane INFO naming both the offending '
            f'node-id and the "not suppressing" verdict; got {rendered!r}'
        )


# ---------------------------------------------------------------------------
# S7: NEVER RAISES + fail CLOSED (INV-1), and the unsupported-call-site path.
# ---------------------------------------------------------------------------


class TestConfirmIsolatedRerunVerdictNeverRaises:
    """The merge path (merge_queue.py) has NO VerifyInfraError handler, so an
    uncaught raise here stalls the merge queue. Every test asserts
    `result is not None` FIRST, so a regression to a bare None return is
    caught as a distinct failure rather than as a confusing attribute error.
    """

    def _run(self, verify_module, config, module_configs, failing, worktree, **kw):
        kw.setdefault('call_site', 'merge_gate')
        kw.setdefault('role', _role_asked_at(kw['call_site']))
        return asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                worktree, config, module_configs, failing, **kw,
            )
        )

    def test_run_verification_raising_fails_closed_to_red(
        self, tmp_path: Path,
    ) -> None:
        """Merge stays RED. Fail-closed, not fail-open."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeSuppression, FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(side_effect=RuntimeError('boom')),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s is not None, 'the discriminator is TOTAL — never None'
        assert isinstance(s, FlakeSuppression), s
        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict

    def test_grouping_helper_raising_fails_closed_to_red(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(
                verify_module,
                '_group_node_ids_by_subproject',
                MagicMock(side_effect=RuntimeError('boom')),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s is not None
        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict

    def test_node_id_extraction_raising_fails_closed_with_a_tuple(
        self, tmp_path: Path,
    ) -> None:
        """The handler must not itself blow up on an unbound local — so
        node_ids and call_site have to be bound BEFORE the try (α's
        record_flake_occurrence sets this precedent)."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(
                verify_module,
                '_extract_failing_test_ids',
                MagicMock(side_effect=RuntimeError('boom')),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s is not None
        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict
        assert isinstance(s.test_ids, tuple), s.test_ids

    def test_psi_read_raising_does_not_change_the_verdict(
        self, tmp_path: Path,
    ) -> None:
        """A TELEMETRY read must never change a gate's answer: still
        passes_in_isolation on a clean re-run, with psi simply absent."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(
                verify_module,
                'read_psi_sample',
                MagicMock(side_effect=OSError('/proc/pressure/cpu unreadable')),
            ),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s is not None
        assert s.verdict is FlakeVerdict.passes_in_isolation, s.verdict
        assert s.psi_cpu_some10 is None, s.psi_cpu_some10

    def test_chronic_marker_call_site_is_unconfirmable_not_an_exception(
        self, tmp_path: Path,
    ) -> None:
        """A real FlakeCallSite member with no β policy (task κ owns it) is a
        KNOWN-UNKNOWN, not a defect: `unconfirmable` with a naming reason is
        the honest, countable answer. Routing it through the fail-closed
        exception path would both mislabel it and hide it from θ's class-1
        rate."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))

        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path, call_site='chronic_marker',
            )

        assert s is not None
        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == 'unsupported_call_site:chronic_marker', (
            s.unconfirmable_reason
        )
        assert s.test_ids == (), s.test_ids
        rv.assert_not_awaited()

    def test_uncoercible_call_site_fails_closed_without_raising(
        self, tmp_path: Path,
    ) -> None:
        """A garbage call_site is a PROGRAMMING error, so it fails closed —
        but it still may not raise into the merge path."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeSuppression, FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path, call_site='not_a_real_site',
            )

        assert s is not None
        assert isinstance(s, FlakeSuppression), s
        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict


# ---------------------------------------------------------------------------
# S9: the `main_probe` policy — the SAME discriminator, different knobs.
# ---------------------------------------------------------------------------

#: A node-id owned by a SECOND subproject, so a two-group run can be built.
OTHER_ID = 'fused-memory/tests/test_q.py::test_q'
TWO_GROUP_TEST_OUTPUT = f'FAILED {FAILED_ID}\nFAILED {OTHER_ID}\n'


class TestConfirmIsolatedRerunVerdictMainProbe:
    """Same body, main_probe calibration: the BOUNDED 2-attempt engine, its own
    timeout constant, and its own log label."""

    def _run(self, verify_module, config, module_configs, failing, worktree, **kw):
        return asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                worktree, config, module_configs, failing,
                call_site='main_probe', role='task', **kw,
            )
        )

    def test_clean_isolated_rerun_passes_in_isolation(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s.verdict
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids
        assert s.call_site == FlakeCallSite.main_probe, s.call_site

    def test_uses_the_bounded_two_attempt_engine(self, tmp_path: Path) -> None:
        """The main probe retries; the merge gate does not. Asserted against
        the CONSTANT so retuning the bound never silently passes here."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(False))

        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict
        assert rv.await_count == verify_module._SWEEP_CONFIRM_MAX_ATTEMPTS, (
            f'The main probe uses the BOUNDED multi-attempt engine, not the '
            f'merge gate single shot; got {rv.await_count} awaits'
        )

    def test_isolated_command_uses_the_main_probe_timeout_constant(
        self, tmp_path: Path,
    ) -> None:
        """A constant SEPARATE from the merge gate's BY DESIGN — asserted
        against the constant, not the literal 300, so retuning one can never
        silently retune the other."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(True))

        with patch.object(verify_module, 'run_verification', rv):
            self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        called_mc = rv.call_args.args[2]
        assert '-p no:xdist' in called_mc.test_command, called_mc.test_command
        assert '-o addopts=' in called_mc.test_command, called_mc.test_command
        assert (
            f'--timeout {verify_module._MAIN_PROBE_CONFIRM_TIMEOUT_SECS}'
            in called_mc.test_command
        ), called_mc.test_command
        assert called_mc.lint_command is None, called_mc.lint_command
        assert called_mc.type_check_command is None, called_mc.type_check_command

    def test_run_verification_called_with_exactly_three_positionals(
        self, tmp_path: Path,
    ) -> None:
        """The caller's role and no is_merge_verify: the main probe re-runs at
        the role it was asked at. The sync side_effect would TypeError on a
        fourth positional; this mirrors the existing suite's fake and is the
        load-bearing shape pin."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        seen: list[dict] = []

        def _fake_run_verification(worktree, config, module_config, **kwargs):
            seen.append(kwargs)
            return _result(True)

        rv = AsyncMock(side_effect=_fake_run_verification)
        with patch.object(verify_module, 'run_verification', rv):
            self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert len(rv.call_args.args) == 3, rv.call_args.args
        assert rv.call_args.args[0] is tmp_path, rv.call_args.args[0]
        assert seen == [{'max_retries': 0, 'role': 'task'}], seen

    def test_grouping_helper_receives_the_main_probe_log_label(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        spy = MagicMock(return_value={'orchestrator': [FAILED_ID]})

        with (
            patch.object(
                verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
            ),
            patch.object(verify_module, '_group_node_ids_by_subproject', spy),
        ):
            self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert spy.call_count == 1, spy.call_args_list
        assert spy.call_args.kwargs['log_label'] == (
            'verify_failure_is_preexisting_on_main confirm gate'
        ), spy.call_args.kwargs

    def test_second_group_still_failing_yields_fails_in_isolation(
        self, tmp_path: Path,
    ) -> None:
        """Two subprojects: the first confirms, the second does not — ALL
        groups must confirm green, and both node-ids are re-run."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(
            tmp_path,
            'orchestrator/tests/test_x.py',
            'fused-memory/tests/test_q.py',
        )
        config = _make_config(tmp_path)
        rv = AsyncMock(side_effect=[_result(True), _result(False), _result(False)])

        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config,
                [_module_config('orchestrator'), _module_config('fused-memory')],
                _failing_result(TWO_GROUP_TEST_OUTPUT), tmp_path,
            )

        assert s.verdict is FlakeVerdict.fails_in_isolation, s.verdict
        commands = [c.args[2].test_command for c in rv.await_args_list]
        assert any(FAILED_ID in cmd for cmd in commands), commands
        assert any(OTHER_ID in cmd for cmd in commands), commands

    @staticmethod
    def _per_group_results(infra_prefix: str):
        """A `run_verification` stub keyed on the SCOPED GROUP rather than on
        the call index, so the stub itself encodes no group ordering — the
        cross-group tests below must hold whichever order the grouping yields.
        """
        def _fake(_worktree, _config, module_config, **_kwargs):
            if module_config.prefix == infra_prefix:
                return _result(False, category=_INFRA_CATEGORY)
            return _result(False)

        return _fake

    def test_unconfirmable_group_never_outranks_a_genuine_red_elsewhere(
        self, tmp_path: Path,
    ) -> None:
        """CROSS-GROUP PRECEDENCE: one group hits an infra sentinel while
        another is genuinely red -> `fails_in_isolation`, in BOTH orderings.

        An `unconfirmable` group must not short-circuit the groups still to
        run. Short-circuiting would make the recorded verdict depend on
        `_group_node_ids_by_subproject`'s prefix ordering, and would report
        "we could not tell" for a run that DID observe a real red — the "some
        groups were uninformative" case `_RerunOutcome`'s precedence doctrine
        forbids. Both verdicts still map to None at today's wrappers; the
        verdict itself is what ε records and θ counts.
        """
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(
            tmp_path,
            'orchestrator/tests/test_x.py',
            'fused-memory/tests/test_q.py',
        )
        config = _make_config(tmp_path)
        module_configs = [
            _module_config('orchestrator'), _module_config('fused-memory'),
        ]

        commands_per_run: list[list[str]] = []
        for infra_prefix in ('orchestrator', 'fused-memory'):
            rv = AsyncMock(side_effect=self._per_group_results(infra_prefix))
            with patch.object(verify_module, 'run_verification', rv):
                s = self._run(
                    verify_module, config, module_configs,
                    _failing_result(TWO_GROUP_TEST_OUTPUT), tmp_path,
                )

            assert s.verdict is FlakeVerdict.fails_in_isolation, (
                f'infra_prefix={infra_prefix!r} gave {s.verdict} '
                f'(reason={s.unconfirmable_reason!r}) — a genuine red observed '
                f'in ANY group outranks "could not re-run" in another'
            )
            commands_per_run.append(
                [c.args[2].test_command for c in rv.await_args_list]
            )

        assert any(
            any(FAILED_ID in cmd for cmd in cmds)
            and any(OTHER_ID in cmd for cmd in cmds)
            for cmds in commands_per_run
        ), (
            f'In the ordering that re-runs the infra-sentinel group FIRST, the '
            f'remaining group must still be re-run — that is the only way its '
            f'genuine red can be observed at all; got {commands_per_run!r}'
        )

    def test_every_group_unconfirmable_is_unconfirmable_naming_the_category(
        self, tmp_path: Path,
    ) -> None:
        """The other half of the precedence rule: `unconfirmable` survives only
        when NO group was genuinely red — and every group is still re-run."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(
            tmp_path,
            'orchestrator/tests/test_x.py',
            'fused-memory/tests/test_q.py',
        )
        config = _make_config(tmp_path)
        rv = AsyncMock(return_value=_result(False, category=_INFRA_CATEGORY))

        with patch.object(verify_module, 'run_verification', rv):
            s = self._run(
                verify_module, config,
                [_module_config('orchestrator'), _module_config('fused-memory')],
                _failing_result(TWO_GROUP_TEST_OUTPUT), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason is not None
        assert s.unconfirmable_reason.startswith('infra_transient_rerun:'), (
            s.unconfirmable_reason
        )
        assert _INFRA_CATEGORY in s.unconfirmable_reason, s.unconfirmable_reason
        commands = [c.args[2].test_command for c in rv.await_args_list]
        assert any(FAILED_ID in cmd for cmd in commands), commands
        assert any(OTHER_ID in cmd for cmd in commands), commands


# ---------------------------------------------------------------------------
# Task 5580: a re-run command pytest REFUSED is not a verdict about the code.
# ---------------------------------------------------------------------------


class TestRerunCommandRejectedIsUnconfirmable:
    """The discriminator must not launder a rejected command into a red.

    This is INV-2 applied to the fact that cost the most: between 2026-08-30
    and 2026-09-17 every one of 350 merge-gate isolated re-runs exited rc=4 on
    a pytest usage error — pytest never ran a test — and every one was
    recorded as `fails_in_isolation`, a verdict about code that was never
    executed. Flake suppression was off fleet-wide and the ledger read as if
    it were working.

    The reason string is its own prefix rather than the existing
    `infra_transient_rerun:` one, because a triager acts on the two
    differently: `infra_transient_rerun` says the HOST was unusable and the
    response is to wait or look at the box; `rerun_command_rejected` says OUR
    OWN argv was malformed and the response is to read the rendered command —
    the diagnosis that took a human session to reach this time. Folding them
    together would have filed a code defect as host pressure.
    """

    def _run(self, verify_module, config, module_configs, failing, worktree,
             *, call_site='merge_gate', **kw):
        return asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                worktree, config, module_configs, failing,
                call_site=call_site, role=_role_asked_at(call_site), **kw,
            )
        )

    def test_merge_gate_rejected_command_names_its_own_reason(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        with patch.object(
            verify_module,
            'run_verification',
            AsyncMock(return_value=_result(False, category=_REJECTED_CATEGORY)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == (
            f'rerun_command_rejected:{_REJECTED_CATEGORY}'
        ), s.unconfirmable_reason
        # §8 permits empty test_ids only when NOTHING was examined; these
        # node-ids were examined, the re-run of them just never started.
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids

    def test_main_probe_names_the_same_reason(self, tmp_path: Path) -> None:
        """INV-5: both gates share the ONE discriminator, so neither may
        drift into its own vocabulary for the same observation."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        with patch.object(
            verify_module,
            'run_verification',
            AsyncMock(return_value=_result(False, category=_REJECTED_CATEGORY)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path, call_site='main_probe',
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == (
            f'rerun_command_rejected:{_REJECTED_CATEGORY}'
        ), s.unconfirmable_reason

    def test_the_existing_reason_vocabulary_is_untouched(
        self, tmp_path: Path,
    ) -> None:
        """θ's class-1 rate and any operator grep read the existing string, so
        every category that produced it before must still produce it
        byte-for-byte."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        with patch.object(
            verify_module,
            'run_verification',
            AsyncMock(return_value=_result(False, category=_INFRA_CATEGORY)),
        ):
            s = self._run(
                verify_module, config, [_module_config('orchestrator')],
                _failing_result(), tmp_path,
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s.verdict
        assert s.unconfirmable_reason == (
            f'infra_transient_rerun:{_INFRA_CATEGORY}'
        ), s.unconfirmable_reason

    def test_a_genuine_red_elsewhere_still_outranks_a_rejected_command(
        self, tmp_path: Path,
    ) -> None:
        """CROSS-GROUP PRECEDENCE is unchanged, in BOTH orderings.

        The new outcome joins the existing `unconfirmable` rung rather than
        adding a fourth: a group that genuinely failed is still decisive, so
        this change can only ever turn a false red into "we could not tell",
        never a true red into a suppression.
        """
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(
            tmp_path,
            'orchestrator/tests/test_x.py',
            'fused-memory/tests/test_q.py',
        )
        config = _make_config(tmp_path)
        module_configs = [
            _module_config('orchestrator'), _module_config('fused-memory'),
        ]

        for rejected_prefix in ('orchestrator', 'fused-memory'):
            def _fake(_worktree, _config, module_config, _p=rejected_prefix, **_kw):
                if module_config.prefix == _p:
                    return _result(False, category=_REJECTED_CATEGORY)
                return _result(False)

            with patch.object(
                verify_module, 'run_verification', AsyncMock(side_effect=_fake),
            ):
                s = self._run(
                    verify_module, config, module_configs,
                    _failing_result(TWO_GROUP_TEST_OUTPUT), tmp_path,
                )

            assert s.verdict is FlakeVerdict.fails_in_isolation, (
                f'rejected_prefix={rejected_prefix!r} gave {s.verdict} '
                f'(reason={s.unconfirmable_reason!r})'
            )


# ---------------------------------------------------------------------------
# Task 3880: a re-run that only errored at setup did not reproduce a FAILED.
# ---------------------------------------------------------------------------

#: The measured ``-p no:xdist`` shape: bare ERROR summary lines, no reason.
SETUP_ERRORS_ONLY_OUTPUT = (
    f'ERROR {FAILED_ID}\nERROR {SECOND_FAILED_ID}\n2 errors in 0.10s\n'
)
_SETUP_ERRORS_ONLY_REASON = 'rerun_setup_errors_only:unknown_test_failure'


class TestRerunSetupErrorsOnlyIsUnconfirmable:
    """The serial re-run unregisters xdist, and with it xdist's ``worker_id``
    fixture, so a test that FAILED under xdist can come back as a setup ERROR
    the re-run's own form caused. That is not a reproduction of the original:
    a setup or collection ERROR confirms only an original ERROR, the rule whose
    one home is ``verify.py::reproduced_failures``.
    """

    def _run(self, verify_module, config, module_configs, failing, worktree,
             *, call_site='merge_gate', **kw):
        """Also fails if the verdict came from the fail-closed exception path,
        which answers ``fails_in_isolation`` too."""
        with patch.object(verify_module.logger, 'warning') as warning:
            suppression = asyncio.run(
                verify_module.confirm_isolated_rerun_verdict(
                    worktree, config, module_configs, failing,
                    call_site=call_site, role=_role_asked_at(call_site), **kw,
                )
            )
        rendered = [_fmt_log(call) for call in warning.call_args_list]
        assert not [line for line in rendered if 'unexpected error' in line], rendered
        return suppression

    def _run_one_group(self, tmp_path, rerun, *, failing=None, call_site='merge_gate'):
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        mock = (
            AsyncMock(side_effect=rerun) if isinstance(rerun, list)
            else AsyncMock(return_value=rerun)
        )
        with patch.object(verify_module, 'run_verification', mock):
            return self._run(
                verify_module, _make_config(tmp_path), [_module_config('orchestrator')],
                failing or _failing_result(), tmp_path, call_site=call_site,
            )

    def _run_two_groups(self, tmp_path, rerun_by_prefix, *, failing_output=TWO_GROUP_TEST_OUTPUT):
        from orchestrator import verify as verify_module

        _materialize(
            tmp_path, 'orchestrator/tests/test_x.py', 'fused-memory/tests/test_q.py',
        )
        module_configs = [_module_config('orchestrator'), _module_config('fused-memory')]

        def _fake(_worktree, _config, module_config, **_kw):
            return rerun_by_prefix[module_config.prefix]

        with patch.object(
            verify_module, 'run_verification', AsyncMock(side_effect=_fake),
        ):
            return self._run(
                verify_module, _make_config(tmp_path), module_configs,
                _failing_result(failing_output), tmp_path,
            )

    def test_merge_gate_setup_errors_only_rerun_is_unconfirmable(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(tmp_path, _rerun_result(SETUP_ERRORS_ONLY_OUTPUT))

        assert s.verdict is FlakeVerdict.unconfirmable, (s.verdict, s.unconfirmable_reason)
        assert s.unconfirmable_reason == _SETUP_ERRORS_ONLY_REASON, s.unconfirmable_reason
        assert s.test_ids == (FAILED_ID, SECOND_FAILED_ID), s.test_ids

    def test_main_probe_names_the_same_reason(self, tmp_path: Path) -> None:
        """INV-5: one discriminator, one vocabulary, at both gates."""
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path, _rerun_result(SETUP_ERRORS_ONLY_OUTPUT), call_site='main_probe',
        )

        assert s.verdict is FlakeVerdict.unconfirmable, (s.verdict, s.unconfirmable_reason)
        assert s.unconfirmable_reason == _SETUP_ERRORS_ONLY_REASON, s.unconfirmable_reason

    def test_a_rerun_that_also_failed_stays_red(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path, _rerun_result(f'FAILED {FAILED_ID}\nERROR {SECOND_FAILED_ID}\n'),
        )

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)

    def test_an_original_that_itself_errored_stays_red(self, tmp_path: Path) -> None:
        """A genuine setup break, reproduced, is a red."""
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path, _rerun_result(SETUP_ERRORS_ONLY_OUTPUT),
            failing=_failing_result(f'ERROR {FAILED_ID}\nFAILED {SECOND_FAILED_ID}\n'),
        )

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)

    def test_a_rerun_naming_nothing_stays_red(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(tmp_path, _result(False))

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)

    def test_a_genuine_red_in_any_group_outranks_setup_errors_only_in_another(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        errored = {'orchestrator': f'ERROR {FAILED_ID}\n', 'fused-memory': f'ERROR {OTHER_ID}\n'}
        failed = {'orchestrator': f'FAILED {FAILED_ID}\n', 'fused-memory': f'FAILED {OTHER_ID}\n'}
        for errored_prefix in ('orchestrator', 'fused-memory'):
            rerun_by_prefix = {
                prefix: _rerun_result(
                    errored[prefix] if prefix == errored_prefix else failed[prefix],
                )
                for prefix in errored
            }

            s = self._run_two_groups(tmp_path, rerun_by_prefix)

            assert s.verdict is FlakeVerdict.fails_in_isolation, (
                f'errored_prefix={errored_prefix!r} gave {s.verdict} '
                f'(reason={s.unconfirmable_reason!r})'
            )

    def test_all_groups_setup_errors_only_is_unconfirmable_with_the_new_reason(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_two_groups(
            tmp_path,
            {
                'orchestrator': _rerun_result(f'ERROR {FAILED_ID}\n'),
                'fused-memory': _rerun_result(f'ERROR {OTHER_ID}\n'),
            },
        )

        assert s.verdict is FlakeVerdict.unconfirmable, (s.verdict, s.unconfirmable_reason)
        assert s.unconfirmable_reason == _SETUP_ERRORS_ONLY_REASON, s.unconfirmable_reason

    def test_another_groups_original_error_does_not_keep_this_group_red(
        self, tmp_path: Path,
    ) -> None:
        """Each group is judged against its own originals only."""
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_two_groups(
            tmp_path,
            {
                'orchestrator': _rerun_result(f'ERROR {FAILED_ID}\n'),
                'fused-memory': _result(True),
            },
            failing_output=f'FAILED {FAILED_ID}\nERROR {OTHER_ID}\n',
        )

        assert s.verdict is FlakeVerdict.unconfirmable, (s.verdict, s.unconfirmable_reason)
        assert s.unconfirmable_reason == _SETUP_ERRORS_ONLY_REASON, s.unconfirmable_reason

    def test_an_original_error_of_another_test_does_not_confirm_this_ones(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path, _rerun_result(f'ERROR {SECOND_FAILED_ID}\n'),
            failing=_failing_result(f'ERROR {FAILED_ID}\nFAILED {SECOND_FAILED_ID}\n'),
        )

        assert s.verdict is FlakeVerdict.unconfirmable, (s.verdict, s.unconfirmable_reason)
        assert s.unconfirmable_reason == _SETUP_ERRORS_ONLY_REASON, s.unconfirmable_reason

    def test_a_subproject_relative_original_error_is_reproduced_from_the_root(
        self, tmp_path: Path,
    ) -> None:
        """The module ran from its own directory and the re-run from the
        worktree root, so the two name one test by different ids."""
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path, _rerun_result(f'ERROR {FAILED_ID}\n'),
            failing=_failing_result('ERROR tests/test_x.py::test_y\n'),
        )

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)

    @pytest.mark.parametrize('red_first', [True, False])
    def test_main_probe_a_red_attempt_naming_nothing_is_not_laundered_by_setup_errors(
        self, tmp_path: Path, red_first: bool,
    ) -> None:
        """A timed-out attempt names no test and is still red evidence."""
        from orchestrator.flake_ledger import FlakeVerdict

        timed_out = VerifyResult(
            passed=False, test_output='', lint_output='', type_output='',
            summary='fail', category='test_failure', timed_out=True,
        )
        setup_errors_only = _rerun_result(SETUP_ERRORS_ONLY_OUTPUT)
        attempts = [timed_out, setup_errors_only] if red_first else [setup_errors_only, timed_out]

        s = self._run_one_group(tmp_path, attempts, call_site='main_probe')

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)

    def test_main_probe_a_genuine_failed_attempt_is_not_laundered_by_a_later_one(
        self, tmp_path: Path,
    ) -> None:
        """A later non-verdict attempt's ERROR lines are not evidence about the
        code, so they cannot outrank an earlier genuine red."""
        from orchestrator.flake_ledger import FlakeVerdict

        s = self._run_one_group(
            tmp_path,
            [
                _rerun_result(f'FAILED {FAILED_ID}\n'),
                _rerun_result(SETUP_ERRORS_ONLY_OUTPUT, category='env_transient'),
            ],
            call_site='main_probe',
        )

        assert s.verdict is FlakeVerdict.fails_in_isolation, (s.verdict, s.unconfirmable_reason)


# ---------------------------------------------------------------------------
# Task 5492: a session an xdist worker death truncated is never confirmable.
# ---------------------------------------------------------------------------

_CALL_SITES = ('merge_gate', 'main_probe')

_WORKER_DEATH_SPECIMENS = [
    pytest.param(XDIST_Q_TRUNCATED_OUTPUT, id='q_truncated'),
    pytest.param(XDIST_CRASH_ATTRIBUTED_FAILED_OUTPUT, id='bailout_with_attributed_failed'),
    pytest.param(XDIST_SESSION_ABORTED_OUTPUT, id='bailout_without_failed_line'),
    pytest.param(
        XDIST_Q_TRUNCATED_THEN_COMPLETED_MODULE_OUTPUT,
        id='q_truncated_module_joined_before_a_completed_one',
    ),
    pytest.param(XDIST_Q_RECOVERED_OUTPUT, id='recovered_crash_refused_by_design'),
]


def _confirm_with_passing_rerun(
    verify_module, tmp_path, test_output, *, call_site,
    failing_leg_categories: Sequence[str] | None = ('test_failure',),
):
    """Run THE discriminator on *test_output* with every isolated re-run
    patched to PASS; return the verdict and the re-run mock."""
    _materialize(tmp_path, 'orchestrator/tests/test_config.py')
    rerun = AsyncMock(return_value=_result(True))
    with patch.object(verify_module, 'run_verification', rerun):
        s = asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                tmp_path, _make_config(tmp_path), [_module_config('orchestrator')],
                _failing_result(
                    test_output, failing_leg_categories=failing_leg_categories,
                ),
                call_site=call_site, role=_role_asked_at(call_site),
            )
        )
    return s, rerun


class TestTruncatedSessionIsUnconfirmable:
    """A worker death means the named failures are not the only unmeasured
    tests: under ``--max-worker-restart=0`` xdist abandons the queued
    remainder, so an isolated pass of the crash victim cannot speak for the
    session (INV-1). The merge gate refuses it before spending a re-run,
    because there a ``passes_in_isolation`` LANDS the tree; it still names the
    crash victim so the ledger can count it per test. The main probe judges
    the same shapes differently: TestMainProbeStillJudgesCrashCoOccurringFailures.

    The re-run is patched to PASS throughout, so a refusal here can only come
    from the precondition, never from the re-run's answer.
    """

    @pytest.mark.parametrize('test_output', _WORKER_DEATH_SPECIMENS)
    def test_worker_death_is_unconfirmable_without_a_rerun(
        self, tmp_path: Path, test_output: str,
    ) -> None:
        """Every worker-death shape -> ``unconfirmable('session_truncated')``.

        ``recovered_crash_refused_by_design`` is a DECISION, not an oversight:
        there xdist replaced the worker (a cap above 0) and the session did
        complete, but on the '\\n'-joined multi-module -q output the gate
        reads, recovery and truncation are indistinguishable
        (``q_truncated_module_joined_before_a_completed_one`` is the
        truncation that looks complete). The gate fails closed, which keeps a
        merge red that could have landed; the opposite error lands an unrun
        suite. A change that wants this case confirmable must flip this pin
        consciously.
        """
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, test_output, call_site='merge_gate',
        )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'session_truncated', s
        assert s.test_ids == (XDIST_IN_FLIGHT_NODEID,), s.test_ids
        assert s.call_site == FlakeCallSite.merge_gate, s.call_site
        rerun.assert_not_awaited()

    @pytest.mark.parametrize('call_site', _CALL_SITES)
    def test_complete_session_failure_is_still_rerun_and_confirmed(
        self, tmp_path: Path, call_site: str,
    ) -> None:
        """The control: a session that ran to [100%] with an ordinary failure
        is exactly what the isolated re-run exists to judge (task 2768)."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT,
            call_site=call_site,
        )

        rerun.assert_awaited()
        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert s.test_ids == (COMPLETE_SESSION_FAILED_NODEID,), s.test_ids


class TestMainProbeStillJudgesCrashCoOccurringFailures:
    """At the main probe a ``passes_in_isolation`` only downgrades "main is
    broken" to "task-own red", so nothing lands. Refusing a worker-death
    session there would declare main broken on no evidence, and task 3597's
    ground truth (esc-3514-2) is exactly an aborted xdist run.
    """

    @pytest.mark.parametrize('test_output', _WORKER_DEATH_SPECIMENS)
    def test_worker_death_is_still_rerun_at_the_main_probe(
        self, tmp_path: Path, test_output: str,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, test_output, call_site='main_probe',
        )

        rerun.assert_awaited()
        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert s.unconfirmable_reason is None, s
        assert s.test_ids == (XDIST_IN_FLIGHT_NODEID,), s.test_ids
        assert s.call_site == FlakeCallSite.main_probe, s.call_site

    def test_wrapper_downgrades_a_crash_co_occurring_load_flake(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_config.py')
        rerun = AsyncMock(return_value=_result(True))
        with patch.object(verify_module, 'run_verification', rerun):
            downgrade_ids = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    tmp_path, _make_config(tmp_path), [_module_config('orchestrator')],
                    _failing_result(XDIST_Q_TRUNCATED_OUTPUT), role='task',
                )
            )

        assert downgrade_ids == [XDIST_IN_FLIGHT_NODEID], downgrade_ids
        rerun.assert_awaited()


# ---------------------------------------------------------------------------
# Task 6247: a session with a failing leg that reached no test verdict is never
# confirmable at the merge gate.
# ---------------------------------------------------------------------------

#: The merge gate's allowlist, stated here independently of verify.py: the leg
#: categories verify_classify.py::classify_failure assigns once tests ran.
_VERDICT_BEARING_LEG_CATEGORIES = ('test_failure', 'unknown_test_failure')

#: Every other category, derived from the enum so that a category added later
#: is refused by default.
_LEG_CATEGORIES_WITHOUT_VERDICT = [
    pytest.param(c.value, id=c.value or 'none')
    for c in FailureCategory
    if c.value not in _VERDICT_BEARING_LEG_CATEGORIES
]

#: An ERROR-only -q session: a fixture-setup timeout names its node-id on an
#: ERROR line and no test FAILED.
_ERROR_ONLY_SESSION_OUTPUT = (
    '.' * 72 + ' [ 99%]\n'
    + 'E.........'.ljust(73) + '[100%]\n'
    + ' short test summary info '.center(80, '=') + '\n'
    + f'ERROR {COMPLETE_SESSION_FAILED_NODEID} - Failed: Timeout >60.0s\n'
    + '21082 passed, 1 error in 1500.00s\n'
)


class TestLegWithoutVerdictIsUnconfirmable:
    """Re-running the tests a session named vouches only for legs whose tests
    ran to a verdict. Any other category (a leg our wall clock or an external
    signal stopped, a full disk, an INTERNALERROR, a compile error) means that
    leg's suite was never judged, and its partial output names no test. At the
    merge gate a ``passes_in_isolation`` replaces the WHOLE joined result with
    a pass and lands the tree, so that suite would land with no verdict at all
    (INV-1). The gate therefore refuses before spending a re-run, naming the
    category, and still names the flake so the ledger counts it.

    The re-run is patched to PASS throughout, so a refusal here can only come
    from the precondition. The main probe keeps re-running: there a pass only
    downgrades "main is broken", and nothing lands.
    """

    @pytest.mark.parametrize('sibling_first', [False, True], ids=['flake_first', 'sibling_first'])
    @pytest.mark.parametrize('sibling_category', _LEG_CATEGORIES_WITHOUT_VERDICT)
    def test_a_leg_without_a_verdict_is_unconfirmable_without_a_rerun(
        self, tmp_path: Path, sibling_category: str, sibling_first: bool,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        test_output, legs = sibling_without_verdict_session(
            sibling_category, sibling_first=sibling_first,
        )
        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, test_output,
            call_site='merge_gate', failing_leg_categories=legs,
        )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == f'leg_without_verdict:{sibling_category}', s
        assert s.test_ids == (COMPLETE_SESSION_FAILED_NODEID,), s.test_ids
        assert s.call_site == FlakeCallSite.merge_gate, s.call_site
        rerun.assert_not_awaited()

    def test_a_stopped_leg_outranks_the_worker_death_it_truncated(
        self, tmp_path: Path,
    ) -> None:
        """A recovered crash and then a kill: the structural stop is the more
        specific reason than the crash marker the kill cut short."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, XDIST_Q_KILLED_AFTER_RECOVERED_CRASH_OUTPUT,
            call_site='merge_gate', failing_leg_categories=['infra_kill'],
        )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'leg_without_verdict:infra_kill', s
        rerun.assert_not_awaited()

    @pytest.mark.parametrize('sibling_category', _LEG_CATEGORIES_WITHOUT_VERDICT)
    def test_main_probe_still_reruns_a_session_with_a_leg_without_a_verdict(
        self, tmp_path: Path, sibling_category: str,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        test_output, legs = sibling_without_verdict_session(
            sibling_category, sibling_first=True,
        )
        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, test_output,
            call_site='main_probe', failing_leg_categories=legs,
        )

        rerun.assert_awaited()
        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert s.unconfirmable_reason is None, s

    @pytest.mark.parametrize(
        ('test_output', 'legs'),
        [
            pytest.param(PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT, ['test_failure'], id='failed_line'),
            pytest.param(_ERROR_ONLY_SESSION_OUTPUT, ['unknown_test_failure'], id='error_only'),
            pytest.param(
                PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT,
                list(_VERDICT_BEARING_LEG_CATEGORIES),
                id='both',
            ),
        ],
    )
    def test_verdict_bearing_legs_are_still_rerun_and_confirmed(
        self, tmp_path: Path, test_output: str, legs: list[str],
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, test_output,
            call_site='merge_gate', failing_leg_categories=legs,
        )

        rerun.assert_awaited()
        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert s.test_ids == (COMPLETE_SESSION_FAILED_NODEID,), s.test_ids

    def test_an_error_only_session_classifies_into_the_allowlist(self) -> None:
        """Why ``unknown_test_failure`` is admitted: the pytest ladder's
        fall-through is where an ERROR-only session lands, and it still names
        its node-ids. If the classifier ever gives such a session its own
        category, this fails and the allowlist must be revisited."""
        from orchestrator.verify_classify import classify_failure
        from orchestrator.verify_cmd import ToolKind

        category = classify_failure(ToolKind.PYTEST, 1, _ERROR_ONLY_SESSION_OUTPUT, False)

        assert category == 'unknown_test_failure', category


class TestUnrecordedLegCategoriesAreUnconfirmable:
    """The contract on verify.py::VerifyResult.failing_leg_categories: ``None``
    means NOT RECORDED and is the fail-closed default no consumer may treat as
    a licence, and ``[]`` on a failing result is no licence either. Without
    the record the merge gate cannot tell whether a sibling leg was stopped
    before its verdict, so it refuses rather than land on missing data. This
    mirrors the merge_lane/worker.py veto gate's ``legs and all(...)``
    reading of the same field.

    Absent evidence ranks last: a worker death the output does show is the
    more specific reason. The main probe keeps re-running, since nothing lands
    there.
    """

    @pytest.mark.parametrize('legs', [None, []], ids=['none', 'empty'])
    def test_unrecorded_legs_are_unconfirmable_without_a_rerun(
        self, tmp_path: Path, legs: list[str] | None,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT,
            call_site='merge_gate', failing_leg_categories=legs,
        )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'leg_categories_unrecorded', s
        assert s.test_ids == (COMPLETE_SESSION_FAILED_NODEID,), s.test_ids
        rerun.assert_not_awaited()

    @pytest.mark.parametrize('legs', [None, []], ids=['none', 'empty'])
    def test_main_probe_still_reruns_unrecorded_legs(
        self, tmp_path: Path, legs: list[str] | None,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, PYTEST_Q_COMPLETE_ONE_FAILED_OUTPUT,
            call_site='main_probe', failing_leg_categories=legs,
        )

        rerun.assert_awaited()
        assert s.verdict is FlakeVerdict.passes_in_isolation, s

    def test_a_shown_worker_death_outranks_unrecorded_legs(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        s, rerun = _confirm_with_passing_rerun(
            verify_module, tmp_path, XDIST_Q_TRUNCATED_OUTPUT,
            call_site='merge_gate', failing_leg_categories=None,
        )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'session_truncated', s
        rerun.assert_not_awaited()


class TestFailingLintOrTypeLegIsUnconfirmableAtBothGates:
    """The isolated re-run is evidence about the NAMED tests only, never about
    a co-occurring lint or type break, so a failing lint/type leg bails both
    gates before any work.

    At the merge gate a ``passes_in_isolation`` replaces the WHOLE result with
    a pass and lands the tree, and the post-suppression unscoped gate
    (verify_runner.py::LocalRunner.run_merge_verify) re-checks types but not
    lint, so a genuine lint red would land beside the flake. At the main
    probe, ``_summarize_checks``/``_worst_category`` picks ONE category across
    the legs, so a matched signature does not prove the lint/type legs were
    clean, and a pass would wrongly downgrade a genuinely red main.
    """

    @pytest.mark.parametrize(
        'other_leg',
        [
            pytest.param({'lint_output': 'E501 line too long\n'}, id='lint'),
            pytest.param({'type_output': 'error: incompatible type\n'}, id='type'),
        ],
    )
    @pytest.mark.parametrize('call_site', _CALL_SITES)
    def test_a_failing_lint_or_type_leg_bails_at_both_gates(
        self, tmp_path: Path, call_site: str, other_leg: dict[str, str],
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        rerun = AsyncMock(return_value=_result(True))
        failing = _failing_result(
            failing_leg_categories=['test_failure', 'unknown_test_failure'],
            **other_leg,
        )

        with patch.object(verify_module, 'run_verification', rerun):
            s = asyncio.run(
                verify_module.confirm_isolated_rerun_verdict(
                    tmp_path, _make_config(tmp_path), [_module_config('orchestrator')],
                    failing, call_site=call_site, role=_role_asked_at(call_site),
                )
            )

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'other_leg_failed', s
        assert s.test_ids == (), s.test_ids
        rerun.assert_not_awaited()


# ---------------------------------------------------------------------------
# S11: PURITY (INV-5) and SAME-TREE (INV-3), asserted BEHAVIOURALLY — no
# source-text greps.
# ---------------------------------------------------------------------------


class TestConfirmIsolatedRerunVerdictIsPure:
    """The discriminator OBSERVES; it does not act.

    Side-effects belong to the recorder (task ε). This purity is what lets the
    discriminator run wherever the worktree is — local or remote — with the
    dispatcher doing the recording.
    """

    def _drive_both_sites(self, verify_module, config, tmp_path, rerun_result):
        """Drive merge_gate and main_probe through the same re-run outcome."""
        out = []
        for site in ('merge_gate', 'main_probe'):
            out.append(
                asyncio.run(
                    verify_module.confirm_isolated_rerun_verdict(
                        tmp_path, config, [_module_config('orchestrator')],
                        _failing_result(), call_site=site, role=_role_asked_at(site),
                    )
                )
            )
        return out

    def test_emits_no_event_and_touches_no_streak(self, tmp_path: Path) -> None:
        """Both side-effects live on ``flake_recorder`` after task ε, so the fence
        patches them THERE.  Patching the (now absent) ``verify`` attributes would
        raise rather than silently pass, but naming the real owner is what keeps
        this a fence around the discriminator rather than around a stale name."""
        from orchestrator import flake_recorder
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        before = flake_recorder._merge_flake_suppression_streak

        for rerun in (_result(True), _result(False)):
            emit = MagicMock()
            bump = MagicMock()
            with (
                patch.object(
                    verify_module, 'run_verification', AsyncMock(return_value=rerun),
                ),
                patch.object(flake_recorder, '_emit_merge_flake_suppressed', emit),
                patch.object(
                    flake_recorder, '_bump_suppression_streak_and_maybe_escalate', bump,
                ),
            ):
                self._drive_both_sites(verify_module, config, tmp_path, rerun)

            emit.assert_not_called()
            bump.assert_not_called()

        assert flake_recorder._merge_flake_suppression_streak == before, (
            'the discriminator must not mutate the suppression streak'
        )

    def test_writes_no_ledger_row(self, tmp_path: Path) -> None:
        """Recording is the recorder's job (task ε) — and NOT writing is
        exactly what makes the discriminator safe to run on a remote host."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        for rerun in (_result(True), _result(False)):
            record = MagicMock()
            debt = MagicMock()
            with (
                patch.object(
                    verify_module, 'run_verification', AsyncMock(return_value=rerun),
                ),
                patch('orchestrator.flake_ledger.record_flake_occurrence', record),
                patch('orchestrator.flake_ledger.open_debt', debt),
            ):
                self._drive_both_sites(verify_module, config, tmp_path, rerun)

            record.assert_not_called()
            debt.assert_not_called()

    def test_same_tree_never_mints_a_worktree(self, tmp_path: Path) -> None:
        """INV-3: the discriminator judges the tree it was HANDED. No `git
        worktree add`/`remove`, and every re-run targets that same path."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        git_calls: list = []

        def _record_git(cmd, **kwargs):
            git_calls.append(cmd)
            raise AssertionError(f'no git call expected, got {cmd!r}')

        rv = AsyncMock(return_value=_result(True))
        with (
            patch.object(verify_module, 'run_verification', rv),
            patch('orchestrator.git_ops._run', side_effect=_record_git),
        ):
            self._drive_both_sites(verify_module, config, tmp_path, _result(True))

        assert git_calls == [], git_calls
        for call in rv.await_args_list:
            assert call.args[0] is tmp_path, (
                f'every isolated re-run must target the GIVEN worktree, got '
                f'{call.args[0]!r}'
            )

    def test_injected_now_makes_observed_at_reproducible(
        self, tmp_path: Path,
    ) -> None:
        """§8.3's (test_id, observed_at, call_site) idempotency key depends on
        the stamp being taken at OBSERVATION time — so an injected `now` must
        reproduce exactly across two back-to-back calls."""
        from datetime import UTC, datetime

        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)
        fixed = datetime(2026, 8, 7, 12, 34, 56, tzinfo=UTC)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            stamps = [
                asyncio.run(
                    verify_module.confirm_isolated_rerun_verdict(
                        tmp_path, config, [_module_config('orchestrator')],
                        _failing_result(), call_site='merge_gate', role='merge', now=fixed,
                    )
                ).observed_at
                for _ in range(2)
            ]

        assert stamps[0] == stamps[1] == fixed.isoformat(), stamps

    def test_uninjected_now_advances_between_observations(
        self, tmp_path: Path,
    ) -> None:
        """With now=None the stamp is wall-clock and strictly increasing, so
        two genuine observations of the same test are distinct ledger rows
        rather than one deduped away."""
        from orchestrator import verify as verify_module

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        config = _make_config(tmp_path)

        with patch.object(
            verify_module, 'run_verification', AsyncMock(return_value=_result(True)),
        ):
            stamps = [
                asyncio.run(
                    verify_module.confirm_isolated_rerun_verdict(
                        tmp_path, config, [_module_config('orchestrator')],
                        _failing_result(), call_site='merge_gate', role='merge',
                    )
                ).observed_at
                for _ in range(2)
            ]

        assert stamps[0] < stamps[1], stamps


# ---------------------------------------------------------------------------
# S13: both gates are THIN WRAPPERS over the one discriminator.
#
# INV-5's no-lockstep-duplication property expressed as behaviour: the gates
# cannot drift into different notions of "passes in isolation" because there is
# only ONE implementation left to drift from. Each wrapper keeps its exact
# existing signature and its `list[str] | None` return type — every non-pass
# verdict (both `fails_in_isolation` AND both flavours of `unconfirmable`) maps
# to None, which is precisely today's fail-closed / keep-today's-verdict
# behaviour. Widening either return type is tasks γ/δ/ε's work.
# ---------------------------------------------------------------------------

_WRAPPER_TEST_IDS = ('a/tests/test_a.py::t1', 'b/tests/test_b.py::t2')


def _suppression(
    verdict,
    *,
    test_ids: tuple[str, ...] = _WRAPPER_TEST_IDS,
    call_site: str = 'merge_gate',
    reason: str | None = None,
):
    """A canned discriminator answer, built through the REAL FlakeSuppression
    (never a MagicMock) so a wrapper reading a field α does not define fails
    here rather than passing vacuously."""
    from orchestrator.flake_ledger import FlakeSuppression

    return FlakeSuppression(
        verdict=verdict,
        test_ids=test_ids,
        observed_at='2026-08-07T12:34:56+00:00',
        call_site=call_site,  # type: ignore[arg-type]
        runner='local',
        psi_cpu_some10=None,
        unconfirmable_reason=reason,
    )


class TestMergeGateWrapperDelegates:
    """`confirm_merge_verify_flake_suppressible` holds no re-run logic of its
    own — it asks the discriminator and (since task ε) returns its observation
    UNCHANGED, rather than collapsing it to `list[str] | None`."""

    def _call(self, verify_module, config, tmp_path):
        return asyncio.run(
            verify_module.confirm_merge_verify_flake_suppressible(
                config,
                _failing_result(),
                worktree=tmp_path,
                module_configs=[_module_config('orchestrator')],
            )
        )

    def test_delegates_with_merge_gate_call_site_and_the_given_arguments(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        config = _make_config(tmp_path)
        module_configs = [_module_config('orchestrator')]
        failing = _failing_result()
        spy = AsyncMock(
            return_value=_suppression(FlakeVerdict.passes_in_isolation),
        )

        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            asyncio.run(
                verify_module.confirm_merge_verify_flake_suppressible(
                    config, failing,
                    worktree=tmp_path, module_configs=module_configs,
                )
            )

        spy.assert_awaited_once()
        call = spy.await_args
        assert call is not None, 'await_args unset despite assert_awaited_once'
        assert call.args[0] is tmp_path, call.args
        assert call.args[1] is config, call.args
        assert call.args[2] is module_configs, call.args
        assert call.args[3] is failing, call.args
        assert FlakeCallSite(call.kwargs['call_site']) is FlakeCallSite.merge_gate, (
            call.kwargs
        )

    def test_passes_in_isolation_returns_the_observation_unchanged(
        self, tmp_path: Path,
    ) -> None:
        """The discriminator's object, not a copy and not a projection of it:
        the recorder needs `observed_at`/`psi_cpu_some10`/`runner` too."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        expected = _suppression(FlakeVerdict.passes_in_isolation)
        spy = AsyncMock(return_value=expected)
        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            out = self._call(verify_module, _make_config(tmp_path), tmp_path)

        assert out is expected, out
        assert out.verdict is FlakeVerdict.passes_in_isolation, out
        assert tuple(out.test_ids) == tuple(_WRAPPER_TEST_IDS), out

    def test_fails_in_isolation_is_returned_not_collapsed_to_none(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        expected = _suppression(FlakeVerdict.fails_in_isolation)
        spy = AsyncMock(return_value=expected)
        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            out = self._call(verify_module, _make_config(tmp_path), tmp_path)

        assert out is expected, out
        assert out.verdict is FlakeVerdict.fails_in_isolation, out

    def test_both_unconfirmable_flavours_keep_their_reason(self, tmp_path: Path) -> None:
        """β's `list[str] | None` collapse is GONE (task ε): the reason is what
        θ's class-1 unconfirmable rate is computed from, so it must survive to
        the caller instead of being flattened into a shared `None`."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        for reason in ('no_recoverable_node_ids', 'node_ids_unmapped_to_subproject'):
            spy = AsyncMock(
                return_value=_suppression(
                    FlakeVerdict.unconfirmable, test_ids=(), reason=reason,
                ),
            )
            with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
                out = self._call(verify_module, _make_config(tmp_path), tmp_path)

            assert out.verdict is FlakeVerdict.unconfirmable, (reason, out)
            assert out.unconfirmable_reason == reason, (reason, out)

    def test_unconfirmable_carrying_test_ids_is_not_a_suppression(
        self, tmp_path: Path,
    ) -> None:
        """Non-empty test_ids on an unconfirmable verdict must NOT be mistaken
        for a suppression: the VERDICT is what unlocks the remedy, never the
        presence of node-ids."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        spy = AsyncMock(
            return_value=_suppression(
                FlakeVerdict.unconfirmable,
                reason='node_ids_unmapped_to_subproject',
            ),
        )
        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            out = self._call(verify_module, _make_config(tmp_path), tmp_path)

        assert out.verdict is not FlakeVerdict.passes_in_isolation, out
        assert out.verdict is FlakeVerdict.unconfirmable, out
        assert tuple(out.test_ids) == tuple(_WRAPPER_TEST_IDS), out

    def test_wrapper_holds_no_second_rerun_path(self, tmp_path: Path) -> None:
        """With the discriminator patched out, the wrapper must do NO re-run
        work of its own — that is what "thin" means."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        rv = AsyncMock(return_value=_result(True))
        group = MagicMock(return_value={'orchestrator': list(_WRAPPER_TEST_IDS)})
        spy = AsyncMock(
            return_value=_suppression(FlakeVerdict.passes_in_isolation),
        )
        with (
            patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy),
            patch.object(verify_module, 'run_verification', rv),
            patch.object(verify_module, '_group_node_ids_by_subproject', group),
        ):
            self._call(verify_module, _make_config(tmp_path), tmp_path)

        rv.assert_not_awaited()
        group.assert_not_called()


class TestMainProbeWrapperDelegates:
    """`_main_probe_failure_is_isolated_flake` — the mirror of the merge gate,
    over the SAME discriminator with a different call_site."""

    def _call(self, verify_module, config, tmp_path):
        return asyncio.run(
            verify_module._main_probe_failure_is_isolated_flake(
                tmp_path, config, [_module_config('orchestrator')], _failing_result(),
                role='task',
            )
        )

    def test_delegates_with_main_probe_call_site_and_the_given_arguments(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        config = _make_config(tmp_path)
        module_configs = [_module_config('orchestrator')]
        main_result = _failing_result()
        spy = AsyncMock(
            return_value=_suppression(
                FlakeVerdict.passes_in_isolation, call_site='main_probe',
            ),
        )

        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    tmp_path, config, module_configs, main_result, role='task',
                )
            )

        spy.assert_awaited_once()
        call = spy.await_args
        assert call is not None, 'await_args unset despite assert_awaited_once'
        assert call.args[0] is tmp_path, call.args
        assert call.args[1] is config, call.args
        assert call.args[2] is module_configs, call.args
        assert call.args[3] is main_result, call.args
        assert FlakeCallSite(call.kwargs['call_site']) is FlakeCallSite.main_probe, (
            call.kwargs
        )

    def test_passes_in_isolation_returns_a_list_of_node_ids(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        spy = AsyncMock(
            return_value=_suppression(
                FlakeVerdict.passes_in_isolation, call_site='main_probe',
            ),
        )
        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            out = self._call(verify_module, _make_config(tmp_path), tmp_path)

        assert out == list(_WRAPPER_TEST_IDS), out
        assert isinstance(out, list), type(out)

    def test_fails_in_isolation_returns_none(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        spy = AsyncMock(
            return_value=_suppression(
                FlakeVerdict.fails_in_isolation, call_site='main_probe',
            ),
        )
        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            out = self._call(verify_module, _make_config(tmp_path), tmp_path)

        assert out is None, out

    def test_every_unconfirmable_reason_keeps_todays_verdict(
        self, tmp_path: Path,
    ) -> None:
        """ONE-WAY RATCHET: only a POSITIVE `passes_in_isolation` may downgrade
        a red-main verdict; every unconfirmable flavour keeps today's."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        reasons = (
            'no_recoverable_node_ids',
            'node_ids_unmapped_to_subproject',
            'other_leg_failed',
            'infra_transient_rerun:pytest_internalerror',
        )
        for reason in reasons:
            spy = AsyncMock(
                return_value=_suppression(
                    FlakeVerdict.unconfirmable,
                    test_ids=(), call_site='main_probe', reason=reason,
                ),
            )
            with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
                out = self._call(verify_module, _make_config(tmp_path), tmp_path)

            assert out is None, (reason, out)

    def test_wrapper_holds_no_second_rerun_path(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        rv = AsyncMock(return_value=_result(True))
        group = MagicMock(return_value={'orchestrator': list(_WRAPPER_TEST_IDS)})
        spy = AsyncMock(
            return_value=_suppression(
                FlakeVerdict.passes_in_isolation, call_site='main_probe',
            ),
        )
        with (
            patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy),
            patch.object(verify_module, 'run_verification', rv),
            patch.object(verify_module, '_group_node_ids_by_subproject', group),
        ):
            self._call(verify_module, _make_config(tmp_path), tmp_path)

        rv.assert_not_awaited()
        group.assert_not_called()


class TestBothGatesShareOneDiscriminator:
    """INV-5, stated as behaviour rather than as a source-text grep."""

    def test_both_wrappers_route_through_the_same_attribute(
        self, tmp_path: Path,
    ) -> None:
        """Patch `confirm_isolated_rerun_verdict` ONCE, call BOTH gates, and
        see two awaits: there is only one implementation left to drift from."""
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict

        config = _make_config(tmp_path)
        module_configs = [_module_config('orchestrator')]
        spy = AsyncMock(
            return_value=_suppression(FlakeVerdict.passes_in_isolation),
        )

        with patch.object(verify_module, 'confirm_isolated_rerun_verdict', spy):
            merge_out = asyncio.run(
                verify_module.confirm_merge_verify_flake_suppressible(
                    config, _failing_result(),
                    worktree=tmp_path, module_configs=module_configs,
                )
            )
            probe_out = asyncio.run(
                verify_module._main_probe_failure_is_isolated_flake(
                    tmp_path, config, module_configs, _failing_result(), role='task',
                )
            )

        assert spy.await_count == 2, spy.await_args_list
        sites = [
            FlakeCallSite(c.kwargs['call_site']) for c in spy.await_args_list
        ]
        assert sites == [FlakeCallSite.merge_gate, FlakeCallSite.main_probe], sites
        # Same discriminator, same verdict -> the same node-ids at both gates.
        # The SHAPES now differ by design: task ε widened the merge gate to
        # return the observation itself, while the main probe still collapses to
        # `list[str] | None` (task δ's territory, deliberately untouched here).
        assert merge_out.verdict is FlakeVerdict.passes_in_isolation, merge_out
        assert list(merge_out.test_ids) == probe_out == list(_WRAPPER_TEST_IDS), (
            merge_out, probe_out,
        )


class TestRegisteredModuleWithUvSyncFlagsIsRerunScoped:
    """A registered module whose test command carries uv sync flags.

    ``uv run --extra ...`` parses OPAQUE, so without the sync-flag peel the
    isolated re-run would run the module's whole xdist suite with no node id
    and no ``--timeout``, and report a pass of it as ``passes_in_isolation``.
    """

    _MODULE = ModuleConfig(
        prefix='pkg',
        test_command='uv run --extra dev --directory pkg pytest tests/ -n auto',
        lint_command=None,
        type_check_command=None,
    )
    _FAILED = 'pkg/tests/test_x.py::test_y'

    def _rerun_module(self, tmp_path: Path, call_site: str) -> ModuleConfig:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'pkg/tests/test_x.py')
        rv = AsyncMock(return_value=_result(True))
        with patch.object(verify_module, 'run_verification', rv):
            s = asyncio.run(
                verify_module.confirm_isolated_rerun_verdict(
                    tmp_path, _make_config(tmp_path), [self._MODULE],
                    _failing_result(test_output=f'FAILED {self._FAILED}\n1 failed, 3 passed in 2.00s\n'),
                    call_site=call_site, role=_role_asked_at(call_site),
                )
            )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert rv.await_count == 1, rv.await_args_list
        rerun = rv.call_args.args[2]
        assert rerun.prefix == 'pkg', rerun
        return rerun

    @staticmethod
    def _assert_scoped_serial_and_bounded(rerun: ModuleConfig, timeout_secs: int, failed: str) -> None:
        assert rerun.test_command is not None
        tokens = shlex.split(rerun.test_command)
        assert tokens[:4] == ['uv', 'run', '--extra', 'dev'], tokens
        assert 'pytest' in tokens, tokens
        assert failed in tokens, tokens
        timeout_at = tokens.index('--timeout')
        assert tokens[timeout_at + 1] == str(timeout_secs), tokens
        assert '-p no:xdist' in rerun.test_command, rerun.test_command
        assert '-n' not in tokens and 'auto' not in tokens, tokens
        assert rerun.lint_command is None, rerun
        assert rerun.type_check_command is None, rerun

    def test_merge_gate_rerun_is_scoped_serial_and_bounded(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        rerun = self._rerun_module(tmp_path, 'merge_gate')

        self._assert_scoped_serial_and_bounded(
            rerun, verify_module._MERGE_FLAKE_CONFIRM_TIMEOUT_SECS, self._FAILED,
        )

    def test_main_probe_rerun_is_scoped_serial_and_bounded(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module

        rerun = self._rerun_module(tmp_path, 'main_probe')

        self._assert_scoped_serial_and_bounded(
            rerun, verify_module._MAIN_PROBE_CONFIRM_TIMEOUT_SECS, self._FAILED,
        )


ROOT_FAILED_IDS = ('tests/test_a.py::test_b', 'tests/test_a.py::test_c')
ROOT_TEST_OUTPUT = (
    f'FAILED {ROOT_FAILED_IDS[0]}\n'
    f'FAILED {ROOT_FAILED_IDS[1]}\n'
    '2 failed, 40 passed in 12.00s\n'
)
SCP_ROOT_TEST_COMMAND = "uv run --extra dev pytest -m 'not slow' -n auto --dist loadgroup"
SC_ROOT_TEST_COMMAND = "uv run --locked --extra dev --extra web pytest -m 'not slow' --ignore=tests/e2e"
SI_ROOT_TEST_COMMAND = 'uv run pytest'


def _root_rerun_verdict(
    tmp_path: Path,
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    *,
    call_site: str = 'merge_gate',
    rerun_passes: bool = True,
    test_output: str = ROOT_TEST_OUTPUT,
):
    """THE discriminator's verdict with every isolated re-run patched; also returns the re-run mock."""
    from orchestrator import verify as verify_module

    rv = AsyncMock(return_value=_result(rerun_passes))
    with patch.object(verify_module, 'run_verification', rv):
        s = asyncio.run(
            verify_module.confirm_isolated_rerun_verdict(
                tmp_path, config, module_configs,
                _failing_result(test_output=test_output),
                call_site=call_site, role=_role_asked_at(call_site),
            )
        )
    return s, rv


class TestRootFallbackRerunWithoutModuleConfigs:
    """A project with no registered modules re-runs its root pytest command.

    scp, sc and si register no module configs, so before task 8410 every one of
    their failures was ``unconfirmable('node_ids_unmapped_to_subproject')``
    without a re-run. The fallback applies only when the root command is one
    pytest run from the worktree root and every failing file is there.
    """

    @staticmethod
    def _assert_root_rerun(rv: AsyncMock, tmp_path: Path, root_command: str, timeout_secs: int) -> None:
        assert rv.await_count == 1, rv.await_args_list
        assert rv.call_args.args[0] == tmp_path, rv.call_args
        rerun = rv.call_args.args[2]
        assert rerun.prefix == '__fallback__', rerun
        assert rerun.test_command is not None
        tokens = shlex.split(rerun.test_command)
        root_tokens = shlex.split(root_command)
        wrapper = root_tokens[: root_tokens.index('pytest') + 1]
        assert tokens[: len(wrapper)] == wrapper, tokens
        for node_id in ROOT_FAILED_IDS:
            assert node_id in tokens, tokens
        assert tokens[tokens.index('--timeout') + 1] == str(timeout_secs), tokens
        for dropped in ('-n', 'auto', 'loadgroup', 'not slow', '--ignore=tests/e2e'):
            assert dropped not in tokens, tokens
        assert rerun.lint_command is None, rerun
        assert rerun.type_check_command is None, rerun

    @pytest.mark.parametrize(
        'root_command',
        [
            pytest.param(SCP_ROOT_TEST_COMMAND, id='scp'),
            pytest.param(SC_ROOT_TEST_COMMAND, id='sc'),
            pytest.param(SI_ROOT_TEST_COMMAND, id='si'),
        ],
    )
    def test_merge_gate_reruns_the_root_command_scoped_to_the_failures(
        self, tmp_path: Path, root_command: str,
    ) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')

        s, rv = _root_rerun_verdict(tmp_path, _make_config(tmp_path, test_command=root_command), [])

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert s.test_ids == ROOT_FAILED_IDS, s.test_ids
        assert s.unconfirmable_reason is None, s.unconfirmable_reason
        self._assert_root_rerun(
            rv, tmp_path, root_command, verify_module._MERGE_FLAKE_CONFIRM_TIMEOUT_SECS,
        )

    def test_a_red_root_rerun_fails_in_isolation(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')

        s, rv = _root_rerun_verdict(
            tmp_path, _make_config(tmp_path, test_command=SCP_ROOT_TEST_COMMAND), [], rerun_passes=False,
        )

        assert s.verdict is FlakeVerdict.fails_in_isolation, s
        assert s.test_ids == ROOT_FAILED_IDS, s.test_ids
        assert rv.await_count >= 1, rv.await_args_list

    def test_main_probe_reruns_the_root_command_with_its_own_timeout(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')

        s, rv = _root_rerun_verdict(
            tmp_path, _make_config(tmp_path, test_command=SCP_ROOT_TEST_COMMAND), [], call_site='main_probe',
        )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        self._assert_root_rerun(
            rv, tmp_path, SCP_ROOT_TEST_COMMAND, verify_module._MAIN_PROBE_CONFIRM_TIMEOUT_SECS,
        )

    @staticmethod
    def _assert_unmapped(s, rv: AsyncMock) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        assert s.verdict is FlakeVerdict.unconfirmable, s
        assert s.unconfirmable_reason == 'node_ids_unmapped_to_subproject', s
        assert s.test_ids == ROOT_FAILED_IDS, s.test_ids
        assert rv.await_count == 0, rv.await_args_list

    def test_a_failing_file_missing_at_the_root_stays_unmapped(self, tmp_path: Path) -> None:
        s, rv = _root_rerun_verdict(tmp_path, _make_config(tmp_path, test_command=SI_ROOT_TEST_COMMAND), [])

        self._assert_unmapped(s, rv)

    @pytest.mark.parametrize(
        'make_config',
        [
            pytest.param(
                lambda p: _make_config(
                    p, test_command='cd shared && uv run pytest tests/ && cd ../orchestrator && uv run pytest tests/',
                ),
                id='cd-chain',
            ),
            pytest.param(lambda p: _make_config(p, test_command='cd sub && uv run pytest'), id='cd-subdir'),
            pytest.param(lambda p: _make_config(p, test_command='uv run --directory sub pytest tests/'), id='uv-directory'),
            pytest.param(lambda p: _make_config(p, test_command='cargo test'), id='not-pytest'),
            pytest.param(lambda p: _make_config(p, test_command='uv run --extra dev python -m pytest'), id='opaque-pytest'),
        ],
    )
    def test_a_root_command_that_is_not_one_root_pytest_stays_unmapped(
        self, tmp_path: Path, make_config,
    ) -> None:
        _materialize(tmp_path, 'tests/test_a.py')

        s, rv = _root_rerun_verdict(tmp_path, make_config(tmp_path), [])

        self._assert_unmapped(s, rv)

    def test_registered_modules_never_fall_back_to_the_root_command(self, tmp_path: Path) -> None:
        _materialize(tmp_path, 'tests/test_a.py')

        s, rv = _root_rerun_verdict(
            tmp_path, _make_config(tmp_path, test_command=SI_ROOT_TEST_COMMAND), [_module_config('orchestrator')],
        )

        self._assert_unmapped(s, rv)

    def test_registered_modules_map_as_before(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')

        s, rv = _root_rerun_verdict(
            tmp_path, _make_config(tmp_path, test_command=SI_ROOT_TEST_COMMAND), [_module_config('orchestrator')],
            test_output=TEST_OUTPUT,
        )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert rv.await_count == 1, rv.await_args_list
        rerun = rv.call_args.args[2]
        assert rerun.prefix == 'orchestrator', rerun
        assert '--project orchestrator' in (rerun.test_command or ''), rerun.test_command


class TestRerunTimeoutFollowsThePytestTimeoutPlugin:
    """The confirm re-run passes ``--timeout`` only where pytest-timeout can be in play.

    scp, sc and si install no pytest-timeout, so a re-run carrying ``--timeout``
    exits rc=4 (a usage error) without running a test. The unit tests above
    patch ``run_verification`` and the end-to-end tests run in dark-factory's
    venv, which has the plugin, so neither could see that.
    """

    @staticmethod
    def _rerun_tokens(rv: AsyncMock) -> list[str]:
        assert rv.await_count == 1, rv.await_args_list
        command = rv.call_args.args[2].test_command
        assert command is not None
        return shlex.split(command)

    def test_a_lock_without_the_plugin_drops_the_timeout(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')
        (tmp_path / 'uv.lock').write_text(minimal_uv_lock('pytest'))

        s, rv = _root_rerun_verdict(tmp_path, _make_config(tmp_path, test_command=SCP_ROOT_TEST_COMMAND), [])

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        tokens = self._rerun_tokens(rv)
        for node_id in ROOT_FAILED_IDS:
            assert node_id in tokens, tokens
        assert '--timeout' not in tokens, tokens

    def test_a_lock_listing_the_plugin_keeps_the_timeout(self, tmp_path: Path) -> None:
        from orchestrator import verify as verify_module
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')
        (tmp_path / 'uv.lock').write_text(minimal_uv_lock('pytest', 'pytest-timeout'))

        s, rv = _root_rerun_verdict(tmp_path, _make_config(tmp_path, test_command=SCP_ROOT_TEST_COMMAND), [])

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        tokens = self._rerun_tokens(rv)
        assert tokens[tokens.index('--timeout') + 1] == str(verify_module._MERGE_FLAKE_CONFIRM_TIMEOUT_SECS), tokens

    def test_a_registered_module_without_the_plugin_drops_the_timeout(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'orchestrator/tests/test_x.py')
        (tmp_path / 'uv.lock').write_text(minimal_uv_lock('pytest'))

        s, rv = _root_rerun_verdict(
            tmp_path, _make_config(tmp_path), [_module_config('orchestrator')], test_output=TEST_OUTPUT,
        )

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        tokens = self._rerun_tokens(rv)
        rerun = rv.call_args.args[2]
        assert rerun.prefix == 'orchestrator', rerun
        assert '--project orchestrator' in (rerun.test_command or ''), rerun.test_command
        assert '--timeout' not in tokens, tokens

    def test_addopts_blocking_the_plugin_drop_the_timeout(self, tmp_path: Path) -> None:
        from orchestrator.flake_ledger import FlakeVerdict

        _materialize(tmp_path, 'tests/test_a.py')
        (tmp_path / 'pyproject.toml').write_text('[tool.pytest.ini_options]\naddopts = "-p no:timeout"\n')

        s, rv = _root_rerun_verdict(tmp_path, _make_config(tmp_path, test_command=SI_ROOT_TEST_COMMAND), [])

        assert s.verdict is FlakeVerdict.passes_in_isolation, s
        assert '--timeout' not in self._rerun_tokens(rv)
