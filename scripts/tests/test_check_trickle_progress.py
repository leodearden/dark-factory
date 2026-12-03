"""Tests for scripts/legibility/check_trickle_progress.py — the PROGRESS
predicate ("did signal flow?"), sibling to check_trickle_liveness.sh's
LIVENESS predicate ("did the unit run?").

Driven by SUBPROCESS with ``trickle_state.STATE_ROOT_ENV`` pointed at
tmp_path and a
FAKE ``git`` shimmed onto PATH that only leaves a marker if ever invoked
— lifted from scripts/tests/test_check_trickle_liveness.py (COPIED, not
imported, matching how that file itself copies the fake-`systemctl`
convention from test_deploy_w5_recon_reliability.py). Every case asserts
the marker is absent, so PRD decision 7's "never a git-history probe"
stays an ASSERTION for the new probe too, not an assumption.

State files are seeded by calling ``trickle_state.record_run`` directly,
so the probe is exercised against REAL writer output rather than a
hand-rolled fixture that could drift from it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from legibility import trickle_state

pytestmark = pytest.mark.medium

_BUDGET_REMEDY = trickle_state.BARREN_REMEDIES[trickle_state.BarrenDoor.BUDGET]
_SAMPLING_CUT_REMEDY = trickle_state.BARREN_REMEDIES[
    trickle_state.BarrenDoor.SAMPLING_CUT
]

SCRIPT = Path(__file__).parent.parent / "legibility" / "check_trickle_progress.py"

_FAKE_GIT_SRC = '''#!/usr/bin/env bash
# Fake `git` for testing check_trickle_progress.py -- decision 7 forbids
# inferring pipeline health from the repo's contents. Any invocation drops
# a marker file so the test can assert git was NEVER called.
set -euo pipefail
: > "$FAKE_GIT_CALLED_MARKER"
exit 0
'''


def _bin_dir(tmp_path):
    """Write an executable fake `git` into <tmp_path>/bin/. Returns
    (bin_dir, git_marker_path)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)

    fake_git = bin_dir / "git"
    fake_git.write_text(_FAKE_GIT_SRC)
    fake_git.chmod(0o755)

    return bin_dir, tmp_path / "git_was_called"


def _run_probe(tmp_path, *args, extra_env=None, cwd=None):
    """Run the probe by subprocess with the legibility state root at
    tmp_path and the fake git on PATH. Returns (CompletedProcess,
    git_marker_path)."""
    bin_dir, git_marker = _bin_dir(tmp_path)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env[trickle_state.STATE_ROOT_ENV] = str(tmp_path / "state")
    env["FAKE_GIT_CALLED_MARKER"] = str(git_marker)
    if extra_env:
        env.update(extra_env)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), *[str(a) for a in args]],
        env=env, capture_output=True, text=True, timeout=30, cwd=cwd,
    )
    return result, git_marker


# Exit code, cap deferral AND counters per entry, so a failed or deferred
# night can follow productive or barren ones in one seed: the histories the
# verdicts need are productive nights then a crash, and a barren streak then
# a capped night.
_SEED_OUTCOMES = {
    "productive": (0, False, dict(selected_count=2)),
    "quiet": (0, False, dict(zero_signal_dropped=5)),
    "barren-budget": (0, False, dict(budget_skipped=4)),
    "barren-cut": (0, False, dict(below_sampling_cut=3)),
    # Signal in, run broke downstream -- the 2026-08-18 reify shape.
    "failed": (1, False, dict(selected_count=1)),
    # Failed with NOTHING selected -- `run_nightly` pre-seeds
    # `NightlyResult(exit_code=1, ...)` BEFORE the digest stage and records
    # that sentinel when any later stage raises, so a night whose sampler
    # selected nothing (a quiet night, a codebook/merge crash, an extractor
    # crash) records `failed` with selected_count=0. Distinct seed entry
    # because the verdict's claim about WHERE the pipeline broke differs.
    "failed-early": (1, False, dict()),
    # Signal in, coding deferred by the usage cap at a clean exit.
    "deferred": (0, True, dict(selected_count=2)),
}


def _seed(tmp_path, monkeypatch, *, outcomes, project_id="dark_factory",
          recorded_at=None, escalated_on=()):
    """Build a real state file by driving record_run for each entry in
    *outcomes* (a key of :data:`_SEED_OUTCOMES`). The LAST entry's
    recorded_at is *recorded_at* (default: now), so freshness is exercised
    against the real writer. Each entry covers the day before the one it is
    recorded on, as the scheduled pass does, so an owed date ages as it does
    live. The entries whose positions are in
    *escalated_on* record ``barren_escalated=True``; every other one False.

    The state root stays SET for the remainder of the test. It is the same
    root ``_run_probe`` pins into the child env, so nothing needs it
    unset — and unsetting it would drop
    ``conftest.py::_isolate_legibility_trickle_state`` for every line
    after the seed, aiming any later in-process ``record_run`` or
    ``trickle_state_path`` call at the operator's live
    ``~/.local/state/dark-factory/legibility/<project>/`` (this helper's
    default project_id is the literal ``dark_factory``). That fixture's
    own contract is that only a test deliberately exercising the
    passwd-anchored DEFAULT may delenv, and must then assert on the
    resolved path alone; seeding is not that test."""
    monkeypatch.setenv(trickle_state.STATE_ROOT_ENV, str(tmp_path / "state"))
    stamp = recorded_at or datetime.now(UTC)

    state = None
    for i, outcome in enumerate(outcomes):
        # Space earlier runs a day apart, ending on `stamp`.
        at = stamp - timedelta(days=(len(outcomes) - 1 - i))
        entry_exit_code, capped, counters = _SEED_OUTCOMES[outcome]
        full: dict[str, int] = dict(
            zero_signal_dropped=0, dedupe_collapsed=0, below_sampling_cut=0,
            budget_skipped=0, selected_count=0,
        )
        # Derived, so every seeded night satisfies SampleResult's
        # conservation identity by construction.
        full.update(counters)
        full["total_records"] = sum(full.values())
        state = trickle_state.record_run(
            project_id,
            trickle_state.NightRun(
                target_date=at.date() - timedelta(days=1),
                recorded_at=at,
                exit_code=entry_exit_code,
                counters=trickle_state.RunCounters(**full),
                census=None,
                capped=capped,
            ),
            barren_escalated=i in escalated_on,
        )
    return state


def _rewrite_state(project_id, edit):
    """Apply *edit* to the recorded JSON document in place, to hand-write a
    document the current writer would not produce."""
    path = trickle_state.trickle_state_path(project_id)
    doc = json.loads(path.read_text(encoding="utf-8"))
    edit(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _assert_no_git(git_marker):
    assert not git_marker.exists(), (
        "check_trickle_progress.py must never invoke git (PRD decision 7): "
        "it reads what the PIPELINE recorded, never what the repo contains"
    )


# ---------------------------------------------------------------------------
# The probe itself
# ---------------------------------------------------------------------------

def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK), (
        f"Expected {SCRIPT} to be executable (os.X_OK); it is not. "
        f"deterministic_runner._default_run_script EXECs a bound predicate "
        f"directly, so a non-executable probe is a dead probe. "
        f"Run: chmod +x {SCRIPT}"
    )

def test_probe_reads_the_path_the_writer_wrote_under_a_divergent_environment(
    tmp_path, monkeypatch
):
    """The writer and the reader are DIFFERENT PROCESSES with
    independently-sourced environments; this pins that they still agree on
    one file.

    The writer is ``legibility-trickle@<project>.service`` under the
    ``systemd --user`` manager. The reader is the health timer, an
    orchestrator-EXEC'd ``before_done`` predicate inheriting whatever
    shell launched the orchestrator, or a dev shell. Under the
    pre-task-4514 code this exact shape returned ``('missing', None)``:
    the probe took branch 1 and exited 1 PERMANENTLY, which for a
    milestone binding is a born-at-L2 ``milestone_check_failed`` for a
    pipeline that is running perfectly — the outcome the 2026-09-14
    triage predicted would arrive the moment the probe was bound.
    """
    # The root _run_probe pins into the CHILD env; the writer below is
    # pointed at the same one, so the only thing left disagreeing between
    # the two sides is the ambient environment.
    state_root = tmp_path / "state"
    monkeypatch.setenv(trickle_state.STATE_ROOT_ENV, str(state_root))

    # The writer's ambient environment.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "writer-xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "writer-home"))
    trickle_state.record_run(
        "dark_factory",
        trickle_state.NightRun(
            target_date=date(2026, 7, 1),
            recorded_at=datetime.now(UTC),
            exit_code=0,
            counters=trickle_state.RunCounters(
                total_records=2, zero_signal_dropped=0, dedupe_collapsed=0,
                below_sampling_cut=0, budget_skipped=0, selected_count=2,
            ),
            census=None,
        ),
        barren_escalated=False,
    )

    # Asserted, not assumed: both sides must land on ONE tmp root. That is
    # the only thing keeping this test off the operator's real state file,
    # and a silent disagreement here would make the assertion below pass or
    # fail for the wrong reason.
    assert os.environ[trickle_state.STATE_ROOT_ENV] == str(state_root)

    # The reader's ambient environment, disagreeing on both levers.
    result, git_marker = _run_probe(
        tmp_path, "dark_factory", 3,
        extra_env={
            "XDG_STATE_HOME": str(tmp_path / "reader-xdg"),
            "HOME": str(tmp_path / "reader-home"),
        },
    )

    assert result.returncode == 0, (
        f"the probe resolved a different file than the writer wrote; "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "productive" in result.stdout, (
        f"the probe must report the outcome the writer recorded; "
        f"stdout={result.stdout!r}"
    )
    _assert_no_git(git_marker)


def test_streak_below_threshold_exits_zero(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive", "barren-budget"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "OK" in result.stdout
    _assert_no_git(git_marker)


def test_streak_at_threshold_exits_nonzero(tmp_path, monkeypatch):
    _seed(
        tmp_path, monkeypatch,
        outcomes=["barren-budget", "barren-budget", "barren-budget"],
    )
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "3" in result.stderr, "must name the streak count"
    assert "barren" in result.stderr, "must name the outcome"
    assert "trickle-state.json" in result.stderr, "must name the state file"
    _assert_no_git(git_marker)


def test_streak_above_threshold_exits_nonzero(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["barren-budget"] * 5)
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


def test_budget_door_streak_names_the_budget_remedy(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["barren-budget"] * 3, escalated_on=(2,))
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert _BUDGET_REMEDY in result.stderr
    assert "top_fraction" not in result.stderr, (
        "the two doors have DIFFERENT remedies and must never be conflated "
        "(SampleResult's own docstring)"
    )
    assert "barren_escalated=True" in result.stderr
    _assert_no_git(git_marker)


def test_sampling_cut_streak_names_the_sampling_remedy(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["barren-cut"] * 3)
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert _SAMPLING_CUT_REMEDY in result.stderr
    assert "max_daily_digest_bytes" not in result.stderr, (
        "raising the byte budget does nothing for a below_sampling_cut record"
    )
    assert "barren_escalated=False" in result.stderr
    _assert_no_git(git_marker)


@pytest.mark.parametrize(
    ("streak", "threshold", "fails"),
    [(2, 3, False), (3, 3, True), (4, 3, True), (4, 5, False), (5, 5, True)],
)
def test_the_barren_verdict_fires_once_the_streak_reaches_the_threshold(
    tmp_path, monkeypatch, streak, threshold, fails,
):
    _seed(tmp_path, monkeypatch, outcomes=["barren-budget"] * streak)

    result, git_marker = _run_probe(tmp_path, "dark_factory", threshold)

    assert (result.returncode != 0) is fails, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


def test_a_quiet_night_never_fails_the_progress_probe(tmp_path, monkeypatch):
    """THE false-alarm guard. A genuinely quiet night must pass — this is
    PRD decision 7's guarantee in executable form at the probe boundary,
    and it is what lets this probe exist at all."""
    _seed(tmp_path, monkeypatch, outcomes=["quiet"] * 6)
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"a quiet night must never alarm; stdout={result.stdout!r} "
        f"stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


def test_a_productive_night_exits_zero(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "productive" in result.stdout
    _assert_no_git(git_marker)


def test_missing_state_file_is_its_own_verdict(tmp_path):
    """"Never recorded a run" is a DIFFERENT failure from a barren streak
    — a probe that cannot say WHICH absence it found is the trap this task
    exists to close."""
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert "never recorded a run" in result.stderr.lower()
    assert "streak" not in result.stderr.lower()
    _assert_no_git(git_marker)


def test_corrupt_state_file_is_its_own_verdict(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    trickle_state.trickle_state_path("dark_factory").write_text("{corrupt")

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    lowered = result.stderr.lower()
    assert "unreadable" in lowered or "corrupt" in lowered
    assert "never recorded a run" not in lowered
    _assert_no_git(git_marker)


def test_stale_recorder_exits_nonzero(tmp_path, monkeypatch):
    """The pipeline stopped writing state at all — distinct from a barren
    streak, and the recorded outcome alone would look healthy."""
    old = datetime.now(UTC) - timedelta(hours=100)
    _seed(tmp_path, monkeypatch, outcomes=["productive"], recorded_at=old)

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72)

    assert result.returncode != 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "72" in result.stderr, "must name the window"
    assert "100" in result.stderr or "h" in result.stderr, "must name the age"
    assert "barren_escalated=False" in result.stderr
    _assert_no_git(git_marker)


def test_just_inside_the_freshness_window_exits_zero(tmp_path, monkeypatch):
    recent = datetime.now(UTC) - timedelta(hours=71)
    _seed(tmp_path, monkeypatch, outcomes=["productive"], recorded_at=recent)

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("recorded_at", "not-a-timestamp"),
        ("outcome", "exploded"),
        ("consecutive_barren_runs", "three"),
    ],
)
def test_an_invalid_field_reads_as_the_unreadable_verdict_naming_it(
    tmp_path, monkeypatch, field, bad_value,
):
    """A document the codec rejects is unreadable, whichever field broke,
    and the verdict carries the codec's reason so the operator sees which."""
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    _rewrite_state("dark_factory", lambda doc: doc.update({field: bad_value}))

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    [verdict] = [
        line for line in result.stderr.splitlines() if line.startswith("ERROR:")
    ]
    lowered = verdict.lower()
    assert "unreadable" in lowered or "corrupt" in lowered
    assert field in verdict, "the verdict must name the field it could not read"
    assert "never recorded a run" not in lowered
    _assert_no_git(git_marker)


def test_max_age_hours_defaults_to_seventy_two(tmp_path, monkeypatch):
    """Third arg is optional and defaults to kappa's 72h window."""
    old = datetime.now(UTC) - timedelta(hours=100)
    _seed(tmp_path, monkeypatch, outcomes=["productive"], recorded_at=old)

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert "72" in result.stderr
    _assert_no_git(git_marker)


def test_wrong_arity_prints_usage(tmp_path):
    result, git_marker = _run_probe(tmp_path, "dark_factory")

    assert result.returncode != 0
    assert "usage" in result.stderr.lower()
    _assert_no_git(git_marker)


def test_too_many_args_prints_usage(tmp_path):
    """Arity widened from 2-3 to 2-4 in task 4514 (the new optional
    ``[max_failed_runs]``), so the over-arity case moves from 4 args to 5.

    Safe to change: tasks 2587/2615 bound only ``check_trickle_liveness.sh``,
    so no ``done_provenance`` rests on THIS script's arity."""
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72, 2, "extra")

    assert result.returncode != 0
    assert "usage" in result.stderr.lower()
    _assert_no_git(git_marker)


def test_non_integer_max_barren_prints_usage(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", "three")

    assert result.returncode != 0
    assert "usage" in result.stderr.lower()
    _assert_no_git(git_marker)


def test_non_integer_max_age_prints_usage(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, "soon")

    assert result.returncode != 0
    assert "usage" in result.stderr.lower()
    _assert_no_git(git_marker)


def test_probe_imports_only_stdlib_under_bare_python(tmp_path, monkeypatch):
    """Pins the constraint that deterministic_runner._default_run_script
    EXECs this file directly — no `uv run`, no project venv, no package
    context. Run with PYTHONNOUSERSITE=1 from OUTSIDE the repo: it must
    still produce a VERDICT, not an ImportError traceback."""
    _seed(tmp_path, monkeypatch, outcomes=["productive"])

    outside = tmp_path / "elsewhere"
    outside.mkdir()

    result, git_marker = _run_probe(
        tmp_path, "dark_factory", 3,
        extra_env={"PYTHONNOUSERSITE": "1", "PYTHONPATH": ""},
        cwd=str(outside),
    )

    assert "Traceback" not in result.stderr, (
        f"the probe must not depend on a project venv or package context; "
        f"stderr={result.stderr!r}"
    )
    assert result.returncode in (0, 1), (
        f"expected a verdict exit code; got {result.returncode} "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


# ---------------------------------------------------------------------------
# The `failed` verdict (task 4514)
# ---------------------------------------------------------------------------


def test_a_failed_streak_exits_nonzero(tmp_path, monkeypatch):
    """THE regression. Before task 4514 this identical history recorded
    ``outcome=productive``, ``consecutive_barren_runs=0`` and exited 0
    FOREVER — a permanently broken coder reading as a healthy pipeline."""
    _seed(tmp_path, monkeypatch, outcomes=["failed", "failed"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    _assert_no_git(git_marker)


def test_the_failed_verdict_is_distinct_from_the_barren_one(
    tmp_path, monkeypatch
):
    """This file's "every failure verdict is DISTINCT" contract. A probe
    that cannot say WHICH absence it found is the trap it exists to close
    — and here the barren doors' remedies are actively WRONG."""
    _seed(tmp_path, monkeypatch, outcomes=["failed", "failed"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    stderr = result.stderr
    assert "failed" in stderr, "must name the outcome"
    assert "2" in stderr, "must name the consecutive count"
    assert "exit_code" in stderr or "exit code" in stderr
    assert "last_productive_at" in stderr
    assert "journalctl" in stderr, "must name where to read the crash"
    assert "barren_escalated=False" in stderr

    assert "max_daily_digest_bytes" not in stderr, (
        "raising the byte budget does nothing for a run that crashed"
    )
    assert "top_fraction" not in stderr, (
        "the sampling cut is not the problem when the pipeline broke "
        "downstream of it"
    )
    _assert_no_git(git_marker)


def test_the_failed_verdict_takes_precedence_over_the_barren_one(
    tmp_path, monkeypatch
):
    """record_run CARRIES the barren streak forward across failed runs, so
    a barren streak read during a failure window is stale by construction.
    Report the failure."""
    _seed(
        tmp_path, monkeypatch,
        outcomes=["barren-budget", "barren-budget", "failed", "failed"],
    )
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert "journalctl" in result.stderr, "the FAILED verdict must be the one"
    assert "max_daily_digest_bytes" not in result.stderr
    _assert_no_git(git_marker)


def test_a_sub_threshold_failed_night_reads_honestly(tmp_path, monkeypatch):
    """The "OK: last run was productive 0h ago" lie. Below the threshold
    the probe still exits 0 — one crash is already owned elsewhere — but
    it must not claim the last run was productive when it was not."""
    _seed(tmp_path, monkeypatch, outcomes=["productive", "failed"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "failed" in result.stdout, "the last run's outcome, reported"
    assert "consecutive_failed_runs=1" in result.stdout
    assert "was productive" not in result.stdout, (
        "the last run was NOT productive; reporting it as such is the "
        "exact lie this task closes"
    )
    _assert_no_git(git_marker)


def test_max_failed_runs_is_a_fourth_optional_positional(
    tmp_path, monkeypatch
):
    _seed(tmp_path, monkeypatch, outcomes=["failed", "failed"])
    loose, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72, 5)
    assert loose.returncode == 0, (
        f"stdout={loose.stdout!r} stderr={loose.stderr!r}"
    )
    _assert_no_git(git_marker)

    _seed(tmp_path, monkeypatch, outcomes=["failed"])
    tight, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72, 1)
    assert tight.returncode != 0
    _assert_no_git(git_marker)


def test_max_failed_runs_defaults_to_the_module_constant(
    tmp_path, monkeypatch
):
    """Pins ``trickle_state.DEFAULT_MAX_FAILED_RUNS`` as the default under
    BOTH shorter arities, so neither can drift from it."""
    assert trickle_state.DEFAULT_MAX_FAILED_RUNS == 2

    _seed(tmp_path, monkeypatch, outcomes=["failed", "failed"])
    two_arg, git_marker = _run_probe(tmp_path, "dark_factory", 3)
    assert two_arg.returncode != 0
    _assert_no_git(git_marker)

    three_arg, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72)
    assert three_arg.returncode != 0
    _assert_no_git(git_marker)


def test_non_integer_max_failed_prints_usage(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3, 72, "twice")

    assert result.returncode != 0
    assert "usage" in result.stderr.lower()
    _assert_no_git(git_marker)


def test_a_failed_streak_that_selected_nothing_makes_no_downstream_claim(
    tmp_path, monkeypatch
):
    """The failed verdict must not assert "signal DID reach the digest
    stage" next to ``selected_count=0``.

    MEASURED in this worktree before this test was written, seeding two
    ``failed`` nights with empty counters::

        ... has not COMPLETED for 2 consecutive runs (threshold 2); last
        recorded exit_code=1. Signal DID reach the digest stage
        (selected_count=0) and the pipeline broke DOWNSTREAM of it ...

    A sentence that contradicts itself inside its own parenthesis, in the
    one verdict whose whole job is to steer the remedy. ``run_nightly``
    pre-seeds ``NightlyResult(exit_code=1, ...)`` before the digest stage
    and records that sentinel when any later stage raises, so an empty
    selection under a ``failed`` outcome is an ordinary production shape,
    not a contrived one.
    """
    _seed(tmp_path, monkeypatch, outcomes=["failed-early", "failed-early"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert "Signal DID reach" not in stderr, (
        "nothing was selected, so the probe cannot claim signal reached "
        "the digest stage"
    )
    assert "selected_count=0" in stderr, "the counter is still reported"
    assert "UNKNOWN" in stderr, (
        "an unfinished night's counters do not say where signal stopped"
    )
    assert "journalctl" in stderr, "the remedy is still the journal"
    assert "max_daily_digest_bytes" not in stderr
    assert "top_fraction" not in stderr
    _assert_no_git(git_marker)


def test_a_failed_streak_that_did_select_keeps_the_downstream_claim(
    tmp_path, monkeypatch
):
    """The other half of the same conditional: when the counter IS
    positive the claim is true and must survive verbatim, because it is
    what steers the operator away from the sampler."""
    _seed(tmp_path, monkeypatch, outcomes=["failed", "failed"])
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert "Signal DID reach the digest stage (selected_count=1)" in result.stderr
    assert "DOWNSTREAM" in result.stderr
    _assert_no_git(git_marker)


def test_a_carried_forward_barren_streak_is_its_own_verdict(
    tmp_path, monkeypatch
):
    """A barren streak CARRIED FORWARD under a ``failed`` last run must
    not be reported in barren-door prose.

    MEASURED in this worktree before this test was written, seeding
    ``barren, barren, barren, failed`` (streak 3 carried forward,
    failed streak 1, so the failed branch does not fire at the default
    threshold of 2)::

        ERROR: ... has been failed for 3 consecutive runs (threshold 3):
        real signal reached the sampling/budget stage and nothing was
        digested. Doors: below_sampling_cut=0 budget_skipped=0. Remedy:
        inspect the recorded counters -- no door counter is set, which
        should be impossible for a barren run.

    Three lies in one line: the FAILED outcome interpolated into barren
    prose, zero doors reported for a "barren" run, and a closing sentence
    telling the operator the state they are in is impossible. The doors
    come from the FAILED night, which legitimately has none.
    """
    _seed(
        tmp_path, monkeypatch,
        outcomes=["barren-budget"] * 3 + ["failed"],
    )
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0, (
        "three unresolved barren nights do not stop being a finding "
        "because the fourth night crashed"
    )
    stderr = result.stderr
    assert "should be impossible" not in stderr, (
        "the probe must never tell an operator their recorded state is "
        "impossible when the writer produces it by design"
    )
    assert "has been failed for" not in stderr, (
        "the FAILED outcome must never be interpolated into barren prose"
    )
    assert "carrying a barren streak" in stderr, (
        "the carry-forward is the thing that actually happened; name it"
    )
    assert "'failed'" in stderr, "name the last recorded outcome"
    assert "journalctl" in stderr, (
        "the crashed run is what must be cleared first"
    )
    assert "max_daily_digest_bytes" not in stderr, (
        "no door-specific remedy can be prescribed from a record whose "
        "counters describe the failed night"
    )
    assert "top_fraction" not in stderr
    _assert_no_git(git_marker)


def test_a_barren_streak_under_a_barren_run_keeps_the_door_verdict(
    tmp_path, monkeypatch
):
    """The gate added for the carry-forward case must not silence the
    ordinary barren streak — the verdict this probe exists for."""
    _seed(tmp_path, monkeypatch, outcomes=["barren-budget"] * 3)
    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode != 0
    assert "max_daily_digest_bytes" in result.stderr
    assert "carrying a barren streak" not in result.stderr, (
        "the last run WAS barren; this is the door verdict, not the "
        "carry-forward one"
    )
    _assert_no_git(git_marker)


# ---------------------------------------------------------------------------
# The recorded barren_escalated fact, and the deferred outcome (task 6744)
# ---------------------------------------------------------------------------


def test_the_ok_line_prints_a_recorded_escalation(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["barren-budget"] * 3, escalated_on=(2,))

    result, git_marker = _run_probe(tmp_path, "dark_factory", 5)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "last run was barren" in result.stdout
    assert "barren_escalated=True" in result.stdout
    _assert_no_git(git_marker)


def test_the_ok_line_prints_no_escalation_after_a_productive_night(
    tmp_path, monkeypatch
):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0
    assert "barren_escalated=False" in result.stdout
    _assert_no_git(git_marker)


def test_a_document_from_before_the_field_reads_unrecorded(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])
    _rewrite_state("dark_factory", lambda doc: doc.pop("barren_escalated"))

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "barren_escalated=unrecorded" in result.stdout
    _assert_no_git(git_marker)


def test_a_deferred_night_reads_healthy_and_keeps_last_productive_at(
    tmp_path, monkeypatch
):
    productive = _seed(tmp_path, monkeypatch, outcomes=["productive"])
    assert productive is not None and productive.last_productive_at is not None
    _seed(tmp_path, monkeypatch, outcomes=["deferred"])

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "last run was deferred" in result.stdout
    assert (
        f"last_productive_at={productive.last_productive_at.isoformat()}"
        in result.stdout
    )
    _assert_no_git(git_marker)


def test_a_barren_streak_carried_under_a_deferred_night_names_the_deferral(
    tmp_path, monkeypatch
):
    """A capped night coded nothing, so it re-observed neither door: the
    streak stands unresolved, and the remedy is to wait for a completed run,
    not to read the journal for a crash that did not happen."""
    _seed(
        tmp_path, monkeypatch,
        outcomes=["barren-budget"] * 3 + ["deferred"], escalated_on=(2,),
    )

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert "deferred" in stderr
    assert "usage cap" in stderr
    assert "journalctl" not in stderr
    assert "max_daily_digest_bytes" not in stderr
    assert "top_fraction" not in stderr
    assert "barren_escalated=False" in stderr
    _assert_no_git(git_marker)


# ---------------------------------------------------------------------------
# An owed date past recovery (task 6998)
# ---------------------------------------------------------------------------

_EMPTY_BACKLOG = "retry_backlog=0 owed"
_WINDOW = trickle_state.RETRY_MAX_AGE_DAYS


def _backlog_fact(state):
    """The retry-backlog fact the probe prints for *state*'s backlog."""
    oldest = min(state.retry_backlog).isoformat()
    return (
        f"retry_backlog={len(state.retry_backlog)} owed "
        f"(oldest {oldest}, window {_WINDOW} days)"
    )


def _assert_no_barren_door_or_crash(stderr):
    assert "max_daily_digest_bytes" not in stderr
    assert "top_fraction" not in stderr
    assert "has not COMPLETED" not in stderr


def test_an_owed_date_past_recovery_is_its_own_verdict(tmp_path, monkeypatch):
    """One deferred night is weather; a deferral the retry backlog can no
    longer recover from is not, and its remedy is the journal's DEFERRED
    reason, never a barren door or a crash."""
    state = _seed(
        tmp_path, monkeypatch, outcomes=["productive"] + ["deferred"] * _WINDOW
    )
    assert state is not None and state.last_productive_at is not None

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert "usage cap" in stderr
    assert (
        f"can no longer recover owed date {min(state.retry_backlog).isoformat()}"
        in stderr
    )
    assert f"{_WINDOW}-day retry window" in stderr
    assert f"consecutive_deferred_runs={_WINDOW} " in stderr
    assert "consecutive_failed_runs=0," in stderr
    assert "journalctl" in stderr
    assert "no pool accounts resolved" in stderr
    assert (
        f"last_productive_at={state.last_productive_at.isoformat()}" in stderr
    )
    assert "barren_escalated=False" in stderr
    _assert_no_barren_door_or_crash(stderr)
    _assert_no_git(git_marker)


def test_a_deferral_the_backlog_still_recovers_reads_ok(tmp_path, monkeypatch):
    """Leo's directive (task 4736): all-accounts-capped is weather, so a
    deferral that has lost no owed date reads OK, with the streak and the
    owed dates visible on the OK line."""
    short = _WINDOW - 1
    state = _seed(tmp_path, monkeypatch, outcomes=["deferred"] * short)
    assert state is not None and len(state.retry_backlog) == short

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stdout = result.stdout
    assert "last run was deferred" in stdout
    assert f"consecutive_deferred_runs={short}," in stdout
    assert _backlog_fact(state) in stdout
    assert _EMPTY_BACKLOG not in stdout
    _assert_no_git(git_marker)


def test_a_crash_inside_the_deferral_does_not_hide_the_loss(
    tmp_path, monkeypatch
):
    """One failed night is under the failed-streak threshold and leaves the
    deferred streak short of the window, yet it retried nothing either, so
    the backlog has still lost its oldest date."""
    state = _seed(
        tmp_path, monkeypatch,
        outcomes=["productive"] + ["deferred"] * 3 + ["failed"]
        + ["deferred"] * (_WINDOW - 4),
    )
    assert state is not None

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert (
        f"can no longer recover owed date {min(state.retry_backlog).isoformat()}"
        in stderr
    )
    assert f"consecutive_deferred_runs={_WINDOW - 1} " in stderr
    assert "consecutive_failed_runs=1," in stderr
    assert "no pool accounts resolved" in stderr
    _assert_no_barren_door_or_crash(stderr)
    _assert_no_git(git_marker)


def test_a_loss_recorded_on_a_failed_night_names_the_crash(
    tmp_path, monkeypatch
):
    """The last night crashed, so the verdict says so and points the
    journal read at its error as well as at the DEFERRED reason."""
    _seed(
        tmp_path, monkeypatch,
        outcomes=["productive"] + ["deferred"] * (_WINDOW - 1) + ["failed"],
    )

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert "last recorded outcome of 'failed' with exit_code=1" in stderr
    assert "consecutive_failed_runs=1," in stderr
    assert "for a failed run its error" in stderr
    _assert_no_git(git_marker)


def test_the_past_recovery_verdict_takes_precedence_over_a_barren_streak_carried_under_it(
    tmp_path, monkeypatch
):
    """The barren-under-deferral verdict says the deferral clears at the cap
    reset, which is false for a deferral that has lost a date."""
    _seed(
        tmp_path, monkeypatch,
        outcomes=["barren-budget"] * 3 + ["deferred"] * _WINDOW,
    )

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert f"consecutive_deferred_runs={_WINDOW} " in stderr
    assert "no pool accounts resolved" in stderr
    assert "clears at the cap reset" not in stderr
    assert "consecutive_barren_runs=3" in stderr
    assert "max_daily_digest_bytes" not in stderr
    _assert_no_git(git_marker)


def test_the_failed_verdict_takes_precedence_over_an_owed_date_past_recovery(
    tmp_path, monkeypatch
):
    """Two crashes are the more specific fault, even once the backlog has
    lost a date."""
    state = _seed(
        tmp_path, monkeypatch,
        outcomes=["deferred"] * _WINDOW + ["failed", "failed"],
    )
    assert state is not None
    assert trickle_state.unrecoverable_owed_date(state) is not None

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 1, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    stderr = result.stderr
    assert "has not COMPLETED" in stderr
    assert "journalctl" in stderr
    assert "no pool accounts resolved" not in stderr
    _assert_no_git(git_marker)


def test_the_ok_line_prints_an_empty_retry_backlog(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, outcomes=["productive"])

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "consecutive_deferred_runs=0," in result.stdout
    assert f"{_EMPTY_BACKLOG}," in result.stdout
    _assert_no_git(git_marker)


def test_a_deferred_streak_with_nothing_owed_reads_ok(tmp_path, monkeypatch):
    """The verdict reads the backlog, not the streak: with no owed date
    there is nothing to lose, however long the deferral."""
    _seed(tmp_path, monkeypatch, outcomes=["deferred"] * _WINDOW)
    _rewrite_state("dark_factory", lambda doc: doc.update(retry_backlog={}))

    result, git_marker = _run_probe(tmp_path, "dark_factory", 3)

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert f"consecutive_deferred_runs={_WINDOW}," in result.stdout
    assert f"{_EMPTY_BACKLOG}," in result.stdout
    _assert_no_git(git_marker)
