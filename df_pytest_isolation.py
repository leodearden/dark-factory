"""Suite-wide pytest isolation: git can never escape the basetemp into a repo.

Incident esc-3072-3.  Git repository discovery walks UP the directory tree, so
a git command run with ``cwd=<some tmp dir>`` does not operate on the directory
the caller named — it operates on *whatever repo encloses that directory*.  When
pytest's basetemp lives inside a live task worktree
(``.worktrees/<task>/.pytest-tmp/``), that enclosing repo is production state:
three blobs were written into a real task's object store and ``foo.py`` was
staged at stages 1/2/3, leaving ``UU foo.py`` in its index.

THE ONE NON-OBVIOUS FACT — the ceiling must equal the basetemp ITSELF:

    Git stops the upward walk only when the walk would ascend INTO or above a
    ``GIT_CEILING_DIRECTORIES`` entry.  Everything strictly BELOW an entry is
    still inspected.  So a ceiling at an *ancestor* of the basetemp — the
    tempting ``/tmp``, or ``tempfile.gettempdir()`` — is entirely inert against
    this incident: the walk from ``/tmp/…/.pytest-tmp/test_x0/sub`` still finds
    the repo sitting below ``/tmp``.  Verified against real git before this
    module was written.  Anyone "simplifying" this to a value computable in
    ``pytest_configure`` (where basetemp is not yet derivable without the
    private ``config._tmp_path_factory``) silently disarms the whole defence.

That precision is also what makes a suite-wide ceiling SAFE: a repo created
under the basetemp — every legitimate ``tmp_path`` repo and linked worktree —
sits below the ceiling entry and keeps resolving normally.

Complementary per-call layers from task 3182, which remain in force and are
strictly tighter than this one (``cwd.parent`` rather than the basetemp):

* ``_orch_helpers.assert_isolated_git_repo`` — a pure-filesystem pre-flight
  that runs BEFORE any subprocess, so a rejected call writes nothing anywhere.
  A ceiling cannot give that guarantee: it makes git fail mid-sequence, after
  an earlier ``git hash-object -w`` has already written its blobs.
* ``_orch_helpers.git_env_with_ceiling`` — the same ceiling mechanism applied
  per call, on a private env copy.

SECOND DEFENCE — a test run can never falsify REAL fleet-redeploy coordination
state: either deploy clock, or task 4755's in-flight lease.

Task 3797.  ``scripts/restart-all-orchestrators.sh`` resolves its ``CLOCK_FILE``
from ``$ORCH_FLEET_DEPLOY_CLOCK``, defaulting to
``$REPO_DIR/data/orchestrator/last_redeploy_orchestrator.json`` — the live
checkout the script sits in — and stamps it on its verified-fresh exit-0 path.
``scripts/tests/test_restart_all_orchestrators.py`` drove that path against a
fake ``systemctl`` without setting the env var, so an ordinary green test run
wrote a REAL "the fleet just redeployed" stamp.  Nothing distinguishes it from
a genuine one: ``scripts/orchestrator-watchdog.py`` reads the file and SKIPS
its staleness pass for ``ORCH_RESTART_MIN_INTERVAL_SECS`` (8h default), so the
fleet-staleness backstop was silently disarmed for the rest of the day.

Same structure as the ceiling above — pure helpers (``deploy_clock_guard_roots``
/ ``deploy_clock_snapshot`` / ``deploy_clock_violation_reason``) plus a thin
session-scoped autouse fixture wiring them — and the same reason for living
here: the defence must be suite-wide and impossible to opt out of, because the
defect class is "a spawner that forgets the env var" and the next one has not
been written yet.

Task 4755 widened the defence from clocks to fleet-redeploy coordination state
generally, by registering its IN-FLIGHT LEASE
(``data/orchestrator/fleet_redeploy_lease.json``, env ``ORCH_FLEET_LEASE``) in
the same table.  It gets the REDIRECT half of this defence and deliberately not
the change-detection half — ``REDIRECT_ONLY_RELPATHS`` implements that split and
the comment at ``FLEET_LEASE_RELPATH`` states why, once.  Do not restate it
here.

Task 5299 closed an asymmetry the guard's own message used to invite: the
GUARD above is autoused into all nine conftests that import this module, but
until this task the MITIGATION — redirecting ``ORCH_FLEET_DEPLOY_CLOCK`` and
``FM_DEPLOY_CLOCK`` at a tmp file — existed only in
``scripts/tests/conftest.py``.  Any other suite (``shared/tests``,
``escalation/tests``, ...) that happened to be running when a REAL fleet
redeploy fired watched the live path with nothing pointing it away, and failed
for a cause entirely outside that task's control (incident esc-4892-7).  The
redirect now lives inside ``_df_deploy_clocks_unwritten`` itself, below, rather
than in a second fixture every conftest would need to import on top of the
first — the shape that produced the gap in the first place.

Unlike the ceiling, this one guards TWO roots when it runs inside a task
worktree: that worktree AND the main checkout enclosing it.  The bash script
derives its clock path from its own location (so a worktree run hits the
worktree), but ``scripts/orchestrator-watchdog.py`` HARDCODES ``REPO_DIR``, so
its fused-memory clock and the fleet script it spawns land in the main checkout
whichever worktree invoked them.  One root would have left the second protected
path watched-but-unwritable-to, i.e. green and useless.

THAT SECOND ROOT IS ALSO WHAT MADE THE GUARD ACCUSE THE INNOCENT, and task 4823
is the fix.  The main checkout is machine-operated, so a GENUINE redeploy there
moves a clock a worktree suite is watching, and the guard had no way to tell
that apart from a test writing the file.  It now ATTRIBUTES the stamp instead of
blaming the run: both writers emit ``source`` and ``pytest_session`` alongside
``ts``/``iso``, ``clock_stamp_provenance`` parses that pair, and only a
POSITIVELY attributed external write is downgraded — to a
``DeployClockRedeployWarning``, run still green.  Everything else still fails,
exactly as before.

``df_pytest_isolation.py::deploy_clock_change_report`` owns that decision and is
the ONE place the incident, the discriminator and the full verdict table are
stated; every other site here points at it rather than restating it, so a reader
correcting the record has one copy to correct.

THE RESIDUAL GAPS, stated plainly rather than left to be rediscovered.  There
are exactly TWO, both accepted, and both narrower than the measured cost they
replace.

(1) A LOST TOKEN.  A test that spawns a clock writer through an env-SCRUBBING
seam — a fake ``systemd-run`` transient unit, say — loses the token, so its
write carries an empty ``pytest_session`` and reads as external.  3797's actual
defect class is a spawner that copies ``dict(os.environ)`` and merely forgets
the clock var, which is covered in full.  If a scrubbing spawner is ever added,
the fix is to thread the token through it, not to retire the downgrade.

(2) AN OVERWRITTEN FALSIFICATION.  Attribution reads the surviving body, so a
test stamp that a GENUINE redeploy later overwrites on the SAME clock inside one
run is attributed to that redeploy and the run stays green.  The pre-4823 guard
caught this, because it keyed on "the bytes moved" alone; this is the one place
the defence genuinely narrows.  Narrow: it needs both writes, to one clock,
inside the same 26-41 minute run, against an 8h redeploy cadence.

Closing (2) means observing the INTERMEDIATE states, which the session-scoped
snapshot pair cannot do — and the obvious cheap patch does not work: the
``before`` entry is read before any test runs, so it can never carry this run's
own token, and parsing its provenance would buy nothing.  The real fix is
continuous observation (a per-test guard, or a watch on the file), which is
exactly the cost :func:`_df_deploy_clocks_unwritten` documents rejecting when it
chose SESSION scope.  Revisit that trade before adding a check here.

THIRD DEFENCE — a test's spawn timeout can never leak a process group.

Task 3798.  Both pytest harnesses that drive
``scripts/restart-all-orchestrators.sh --drain`` used a plain
``subprocess.run(..., timeout=N)``.  On POSIX that timeout path ``kill()``s the
DIRECT CHILD ONLY, so the poll loops the drain script forks outlive it, get
reparented to ``systemd --user``, and sit spending their grace — 86 concurrent
orphans on 2026-08-06 and 82 more on 2026-08-07, each holding a hand-typed
``99999``-second (27.8 HOUR) grace.  That number is the second half of the
defect: an orphan that lives 27.8h outlives pytest's tmpdir GC, at which point
its ``PATH`` no longer resolves ``systemctl`` to the test's fake and its
expiry restarts REAL units and stamps a REAL fleet-deploy clock.

Same structure and the same reason for living here as the two defences above —
``run_in_new_session`` / ``wait_proof_grace_secs`` / ``leaked_drain_processes``
as pure helpers plus a thin session-scoped autouse fixture — because the defect
class is again "a spawner that forgets" and the next one has not been written
yet.  Centralising the spawn matters twice over here: ``tests/scripts/`` and
``scripts/tests/`` cannot import each other's test modules, so their two
copies of this harness could only ever be kept in step by a cross-checking
test (``test_boundary_fake_systemctl_matches_unit_suite_verbatim`` exists for
exactly that reason).  This module is the one place BOTH already import.

FOURTH DEFENCE — a test run can never reach the LIVE fleet directory.

Task 3799.  ``ORCH_FLEET_DIR`` was unset for the whole suite, so
``scripts/restart-all-orchestrators.sh``'s ``FLEET_DIR`` default and
``drain_check.DEFAULT_FLEET_DIR``
both fell through to their machine-global default,
``/home/leo/src/dark-factory/data/fleet``.  That is a CROSS-PROJECT rendezvous
directory — measured 2026-08-07 and re-measured 2026-08-09 holding live
heartbeats for SEVEN different projects' orchestrators — so a test-spawned drain
gate read five other projects' live PRODUCTION heartbeats and decided the real
fleet's drain state from them.  ``_df_fleet_dir_redirect`` closes that, and
``_df_no_synthetic_heartbeats_in_live_fleet`` is the regression guard behind it.

The guard is keyed on the SYNTHETIC unit-name prefix rather than on "the fleet
dir is untouched", and that is the load-bearing detail: the live directory is
rewritten by the running orchestrators roughly every 30s (six of seven files
moved between two readings five minutes apart), so an untouched-content guard
would fail on essentially every run and be indistinguishable from a real leak.
Keying it on a name no production process can produce is only POSSIBLE because
the same task renamed every PATH-exposed fixture unit to ``orchestrator-fake*``
(:data:`SYNTHETIC_UNIT_PREFIX`, enforced at each fake-``systemctl`` seam by
:func:`assert_synthetic_units`) — which is why the rename and the guard are one
defence, not two.

Task 3950 closed the last two exceptions to that claim —
``scripts/tests/test_restart_orchestrator.py`` and
``scripts/tests/test_deploy_w11_lane_lifecycle.py``, which task 3799 had to
leave holding real unit names — so it now holds unqualified across all five
members of the fake-``systemctl`` family.  HOW, because the mechanism is the
reusable part: neither was convertible by renaming a constant.  The unit flowed
SCRIPT → fake → assertion, so a synthetic name would only have broken the
assertions while closing nothing; ``restart-orchestrator.sh``'s target had to
become env-overridable (``ORCH_RESTART_UNIT``) FIRST, inverting the flow to
FIXTURE → script → fake → assertion.  That inversion is the general remedy for
any future harness in the same position.  THE COST, stated plainly rather than
left to be rediscovered: retiring those two literals deleted the only pins on
``restart-orchestrator.sh``'s production default, which is why
``tests/scripts/test_orchestrator_watchdog.py::test_restart_orchestrator_unit_default_matches_across_tiers``
exists.  Converting a fixture literal to a synthetic name silently DELETES
whatever production contract that literal was also carrying — check for one,
and replace it, before converting.  Finally, the seam in both files is
``_run_script``, not the fake factory as in the other three harnesses, because
both fakes parse argv and discard the unit token outright: the name never
reaches the factory, only the real subprocess.  That divergence is deliberate;
do not "fix" it back into line with the others.

WHICH ROOTDIRS THE DRAIN-SCRIPT DEFENCES ARE ARMED IN.  Ten conftests
call :func:`arm_test_root_isolation`, so the git ceiling and the deploy-clock
guard are in all ten.  :func:`arm_leaked_drain_process_guard` arms
``_df_no_leaked_drain_processes`` in nine: the ROOT conftest (covering
``tests/``) and ``scripts/tests/conftest.py`` — the two rootdirs that spawn
the drain script — and the seven subproject rootdirs (``cockpit``,
``dashboard``, ``escalation``, ``fused-memory``, ``orchestrator``,
``sampler``, ``shared``), each of which runs as its own pytest session and so
stamps its own token.  In those nine a
green run means the teardown sweep ran; see ``_df_no_leaked_drain_processes``
for its detection window.  The tenth, ``client-feed``, does not arm this
guard, so no sweep runs there and a green ``client-feed`` run is unmeasured.

Task 3799's ``_df_fleet_dir_redirect`` / ``_df_no_synthetic_heartbeats_in_live_fleet``
pair is a SEPARATE defence, armed by :func:`arm_fleet_dir_isolation` in three
rootdirs: root ``tests/``,
``scripts/tests/`` and ``orchestrator/tests/``.  The last is the fleet
heartbeat's PRODUCER rootdir rather than a drain-script spawner (see the next
two paragraphs).  The other six subproject rootdirs above carry neither; that
gap is still open and is out of this module's scope to close, since none of
those six subprojects drives the fleet heartbeat producer path.

THE WRITE-SIDE GAP IN THAT RATIONALE, stated explicitly rather than left to be
rediscovered.  "The rootdirs that spawn the drain script" is the right criterion
for ``_df_no_leaked_drain_processes``, whose hazard is a forked poll loop, but it
covers only the READ direction of the fleet dir.  ``orchestrator/tests/`` is the
rootdir of the fleet heartbeat's PRODUCER — ``Harness._write_merge_heartbeat``
calls ``fleet_heartbeat.resolve_fleet_dir()``, which reads bare ``os.environ`` —
so an orchestrator test that drives the run loop without setting
``ORCH_FLEET_DIR`` writes a heartbeat straight into the machine-global
cross-project directory, and with a REAL unit name that
``_df_no_synthetic_heartbeats_in_live_fleet`` is deliberately blind to.

That gap was live, and CLOSED BY TASK 3951 exactly as this paragraph prescribed.
Task 3799 accepted it as latent on the basis that every producer call site in
``orchestrator/tests/`` took an explicit env, and named its own invalidation
condition: the FIRST orchestrator test that writes a heartbeat without an
explicit ``ORCH_FLEET_DIR``.  That condition was met.  MEASURED:
``data/fleet/unknown-unit.json`` at mtime 2026-08-10 00:50:32 (esc-3799-6, which
reproduced the advance INSIDE a ``pytest tests/`` run of this suite) and again
2026-08-17 02:28:46 during task 3951 — the write comes not from the two
heartbeat-writing test modules (which do set the var) but from the ~20 modules
that drive ``harness.run()`` for real and never think about heartbeats at all,
which is why per-test patching was never the tractable fix.  Worse than inert
pollution whenever ``ORCH_UNIT`` is set: it is AMBIENT-SET in an
orchestrator-dispatched agent session (measured: ``orchestrator-dark-factory.service``,
inherited from the systemd unit), so there the same forgetful test overwrites the
REAL unit's heartbeat — the file ``scripts/drain_check.py`` and
``scripts/orchestrator-watchdog.py`` read BY NAME — rather than the inert
``unknown-unit.json``, and ``_df_no_synthetic_heartbeats_in_live_fleet`` is
deliberately blind to both.  Task 3951 wired the two fixtures into
``orchestrator/tests/conftest.py`` rather than patching any one test, because
the defect class is "a spawner that forgets" and the producer's rootdir is where
the next forgetful one will be written.  Its own proofs — including the
producer-side one, that ``resolve_fleet_dir()`` read against the ambient env
lands in this run's basetemp — live in
``orchestrator/tests/test_fleet_dir_isolation.py``.

FIFTH DEFENCE — a leaked ``GIT_DIR`` can never redirect a test's git.

Incident 2026-08-31.  ``git -C <path>`` reads as "act on <path>" but ``-C`` only
changes directory; ``GIT_DIR`` and its siblings SKIP repository discovery, so an
ambient ``GIT_DIR`` redirects every such call into the repository it names with
the ``-C`` argument inert.  139 test files here run ``git config user.*`` or
``git commit`` against a ``tmp_path`` repo; under a leaked ``GIT_DIR`` all 139
write somewhere else.  Measured in the live checkout: placeholder content
committed onto ``main`` and ``[user] name=Test email=test@example.com`` plus
``commit.gpgsign = false`` written into the real ``.git/config``.

This is NOT covered by the first defence, and the two are easy to conflate.  A
``GIT_CEILING_DIRECTORIES`` ceiling bounds the upward WALK; an explicit
``GIT_DIR`` never walks, so the ceiling is bypassed rather than weakened
(verified against real git: ceiling armed at the basetemp AND ``GIT_DIR`` set
still wrote to the ``GIT_DIR`` repo).  ``_df_git_env_hermetic`` is FUNCTION
scoped, unlike all four siblings, because its hazard is introduced MID-session
by another test rather than present at session start — task 4966 measured
exactly that as a 1-in-3 flake, green standalone and green in its own file.

SIXTH DEFENCE — an ambient ``CLAUDE_BINARY`` can never reroute a faked ``claude``.

Since task 4448 every shared claude spawn takes ``CLAUDE_BINARY`` ahead of PATH,
so a test that hides or fakes ``claude`` by editing PATH, and proves it with
``shutil.which``, passes for the wrong reason under an operator's override: the
spawn runs the real CLI.  ``_df_claude_binary_unset`` is function scoped, for
the same mid-session reason as the fifth.  The literal name is pinned to
shared's resolver behaviourally by
``tests/scripts/test_claude_binary_isolation.py``.

SEVENTH DEFENCE — a ``UsageGate`` a test builds in-process never sweeps the real
tempdir.

Its dead-PID probe-dir sweep (task 3086) is confined to a private per-test root
in the five rootdirs that build gates — ``shared``, ``orchestrator``,
``fused-memory``, ``scripts/tests`` and ``escalation`` — each armed by
:func:`arm_usage_gate_sweep_confinement`.  That list is the known coverage
boundary, and nothing checks it: a sixth rootdir that starts building gates
sweeps the real tempdir, with no test failing, until its conftest arms the
plugin too.  The plugin patches this process, so it cannot reach a spawned
child: a gate built in a child sweeps whatever tempdir the child inherits, and
that child's spawner must pass a private ``TMPDIR``, as
``orchestrator/tests/test_sighup.py::_exit_after_hup_then_term`` does.

EIGHTH DEFENCE — a mock can never leave a mock-derived directory in the CWD.

``_df_no_mock_derived_stray_dirs`` fails, and cleans up after, any test that
leaves a tree such as ``AsyncMock/`` or ``MagicMock/`` in the CWD, the shape
``Path(mock).mkdir()`` produces.  Every test-root conftest arms it through
:func:`arm_test_root_isolation`, as
``tests/scripts/test_basetemp_git_isolation.py::_REQUIRED_ARMED_FIXTURES``
enforces; tasks 3223 and 4592 committed such trees from the orchestrator and
fused-memory suites.

Import constraint: STDLIB + PYTEST ONLY.  Every subproject conftest imports this
module, so it must import cleanly inside every member venv — escalation's lacks
aiosqlite and stubs ``shared`` in ``sys.modules``, so nothing under ``shared/src``
may be depended on here.  That is why the protected clock paths below are
LITERALS rather than an import of
``orchestrator.service_restart.FLEET_DEPLOY_CLOCK_RELPATH``, exactly as the
stdlib watchdog and the bash script duplicate it; all four mirrors are pinned
together by
``tests/scripts/test_orchestrator_watchdog.py::test_fleet_deploy_clock_path_matches_across_tiers``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest.mock
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, assert_never

import pytest

# ---------------------------------------------------------------------------
# Shared test-support plumbing for the liveness pins below
# ---------------------------------------------------------------------------

# pytest's fixture marker is private and has MOVED: <=8.x hangs it off the
# decorated function as `_pytestfixturefunction`, 9.x wraps the function in a
# `FixtureFunctionDefinition` carrying `_fixture_function_marker`. Both spellings
# are accepted, and neither-found is an explicit failure rather than a skipped
# assertion — a private-API pin that silently stops finding its target is worse
# than no pin, because it still reads as coverage.
_FIXTURE_MARKER_ATTRS = ('_fixture_function_marker', '_pytestfixturefunction')


def fixture_marker(fixture: object) -> Any:
    """Return pytest's fixture marker for *fixture*, whatever this pytest calls it.

    Lives HERE rather than in one test module because each of this module's
    suite-wide defences needs the same "is it really session-scoped and autouse"
    pin, and the two test roots (``tests/scripts/`` and ``scripts/tests/``)
    cannot import each other's test modules — this module is the one place both
    already import.  Every caller now resolves THIS symbol: task 3960 deleted
    the private copy ``tests/scripts/test_deploy_clock_isolation.py`` carried,
    and with it a test-module-imports-test-module import in
    ``test_drain_process_leak_isolation.py``.  That single-definition property
    is held by ``test_deploy_clock_isolation.py::
    test_fixture_marker_is_the_shared_one_not_a_local_copy``, so the next time
    pytest moves its private fixture API there is exactly one place to fix.

    ``Any``, not ``object``, is the honest annotation and is load-bearing for the
    type gate: the two :data:`_FIXTURE_MARKER_ATTRS` spellings hang DIFFERENT
    private classes off the fixture, neither of which pytest exports, so there is
    no real static type covering both — and ``object`` makes every ``.scope`` /
    ``.autouse`` read at the call site a ``reportAttributeAccessIssue``.  Do not
    "tighten" this back to ``object``; pin the attributes with assertions
    instead, as the callers do.
    """
    for attr in _FIXTURE_MARKER_ATTRS:
        marker = getattr(fixture, attr, None)
        if marker is not None:
            return marker
    pytest.fail(
        f'cannot find pytest\'s fixture marker on {fixture!r} under any of '
        f'{_FIXTURE_MARKER_ATTRS}. pytest moved its private fixture API again — '
        'find the new spelling and add it, do NOT delete this assertion.',
        pytrace=False,
    )


_CEILING_ENV = 'GIT_CEILING_DIRECTORIES'

# This repo's own definition of "this directory is a live worktree root",
# taken verbatim from .gitignore:15-17 rather than invented in parallel here.
_WORKTREE_ROOT_COMPONENTS = frozenset({
    '.worktrees',
    '.worktrees-orphaned',
    '.eval-worktrees',
})


def git_ceiling_value(basetemp: str | os.PathLike[str], existing: str | None = None) -> str:
    """Build the ``GIT_CEILING_DIRECTORIES`` value that contains *basetemp*.

    *basetemp* is made absolute and symlink-resolved: git IGNORES non-absolute
    entries outright, and compares entries against the RESOLVED cwd, so an
    unresolved or relative entry is not a weaker ceiling but no ceiling at all.

    Any *existing* value is PRESERVED and the basetemp entry appended after it.
    Git treats the variable as a colon-separated list where any single entry can
    stop the walk, so appending is strictly additive containment — overwriting
    would silently discard an operator- or CI-set ceiling.

    The append is idempotent: conftests nest (a run whose rootdir is the repo
    root loads both the root conftest and a subproject conftest), so re-entry
    must not accumulate duplicate entries.
    """
    entry = str(Path(basetemp).resolve())
    if not existing:
        return entry
    if entry in existing.split(':'):
        return existing
    return f'{existing}:{entry}'


def basetemp_rejection_reason(path: str | os.PathLike[str]) -> str | None:
    """Explain why *path* is an unsafe pytest basetemp, or ``None`` if it is fine.

    Deliberately NARROW: it refuses only a basetemp sitting inside one of this
    repo's own gitignored worktree roots.  The tempting general rule — "reject
    any basetemp with an enclosing git repo" — would hard-fail every developer
    and CI setup that legitimately points ``--basetemp`` inside a checkout,
    turning a safety net into an outage.

    Matching is on resolved path COMPONENTS, never substrings: a directory
    merely *containing* the name (``my.worktrees-backup``) is a different,
    perfectly safe directory.  Resolution is what catches the shape that
    actually caused the incident — ``--basetemp=.pytest-tmp`` run from inside
    the worktree, where the flag value never mentions ``.worktrees`` at all.
    """
    resolved = Path(path).resolve()
    offenders = _WORKTREE_ROOT_COMPONENTS.intersection(resolved.parts)
    if not offenders:
        return None
    return (
        f'unsafe --basetemp: {resolved} is inside a live task worktree '
        f'({"/".join(sorted(offenders))}).\n'
        'Git repository discovery walks UP the directory tree, so every '
        'git command a test runs under that basetemp resolves against the '
        "enclosing worktree's repo and mutates production state "
        '(incident esc-3072-3: blobs written and a file staged at stages '
        '1/2/3 in a live task). The untracked tree it creates can also be '
        'swept into a commit by `git add -A` or trip a clean-worktree gate.\n'
        'Fix: pass --basetemp somewhere OUTSIDE the worktree, or omit it '
        'entirely and let pytest default to /tmp/pytest-of-<user>/.'
    )


def reject_unsafe_basetemp(config: object) -> None:
    """Fail collection loudly when ``--basetemp`` points inside a worktree.

    Reads only the PUBLIC ``config.option.basetemp`` CLI option, which is
    populated by the time ``pytest_configure`` runs.  It deliberately does not
    consult ``config._tmp_path_factory``: that attribute is private and its
    availability during a *conftest* ``pytest_configure`` depends on plugin
    hook ordering.

    A no-op when no ``--basetemp`` was passed — the verify lane's case, which
    runs bare ``uv run pytest tests/`` and lands in ``/tmp/pytest-of-<user>/``.

    ``pytest.UsageError`` is the right register here: pytest renders it as a
    clean ``ERROR: ...`` and exits without a traceback, which is what an
    operator/agent misconfiguration deserves.
    """
    basetemp = getattr(getattr(config, 'option', None), 'basetemp', None)
    if not basetemp:
        return
    reason = basetemp_rejection_reason(basetemp)
    if reason is not None:
        raise pytest.UsageError(reason)


@pytest.fixture(scope='session', autouse=True)
def _df_git_ceiling_at_basetemp(tmp_path_factory: pytest.TempPathFactory):
    """Contain git's upward walk inside this run's pytest basetemp.

    SESSION scope is deliberate, on two counts.  Cost: the repo already
    documents this concern for ``_ABSENT_WARM_LANE_SCRIPT_DIR`` in
    ``orchestrator/tests/conftest.py`` — a per-test fixture runs "thousands of
    times, times every xdist worker".  Coverage: a function-scoped autouse
    fixture would miss git run from module- and session-scoped fixtures, which
    is exactly where expensive repo setup tends to live.

    Under xdist each worker process gets its own ``popen-gwN`` basetemp and
    sets its own ceiling in its own environment; no coordination is needed.

    Restores the previous value EXACTLY on teardown, including restoring
    absence by deleting the key rather than setting an empty string — git reads
    an empty entry as the "subsequent entries are not symlinks" marker, not as
    "unset".
    """
    saved = os.environ.get(_CEILING_ENV)
    os.environ[_CEILING_ENV] = git_ceiling_value(
        tmp_path_factory.getbasetemp(), existing=saved,
    )
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(_CEILING_ENV, None)
        else:
            os.environ[_CEILING_ENV] = saved


# ---------------------------------------------------------------------------
# Deploy-clock isolation (task 3797)
# ---------------------------------------------------------------------------

# The first two entries are MIN-INTERVAL deploy clocks:
# scripts/orchestrator-watchdog.py reads each as "this component was redeployed
# at <ts>" and SKIPS its staleness pass while the corresponding min-interval
# window is open (8h by default — ORCH_RESTART_MIN_INTERVAL_SECS /
# FM_RESTART_MIN_INTERVAL_SECS). Falsifying either one therefore SUPPRESSES a
# staleness backstop for the rest of the day, invisibly and with every test
# still green.
#
# The fused-memory clock is included even though only the fleet clock has
# actually been falsified so far, because it is the identical defect class, not
# an adjacent one: the same watchdog, the same semantics, and it is stamped
# from a chained `--stamp-fm-deploy-clock` SUBPROCESS — the same shape (a
# spawned process resolving its target from the environment) that produced the
# fleet-clock bug.
#
# LITERALS, not imports: see the module docstring's import constraint. All four
# mirrors of these paths are pinned together by
# tests/scripts/test_orchestrator_watchdog.py::test_fleet_deploy_clock_path_matches_across_tiers.
#
# Each clock is NAMED as well as tabulated, so a reader — and the fleet-clock
# fixture at the bottom of this section — can identify one by MEANING rather
# than by its position in the table. Position carries no identity here: the
# ordering below is the order deploy_clock_violation_reason reports offenders
# in, and a future reorder for message-reading reasons must not silently
# repoint anything that meant "the fleet clock, not the fused-memory one".
FLEET_DEPLOY_CLOCK_RELPATH = 'data/orchestrator/last_redeploy_orchestrator.json'
FM_DEPLOY_CLOCK_RELPATH = 'data/fused-memory/last_redeploy_fused_memory.json'

# NOT a clock — task 4755's IN-FLIGHT LEASE, written by
# scripts/restart-all-orchestrators.sh while a fleet sweep is running and
# removed on every catchable exit path. It gets the REDIRECT half of this
# section's defence and deliberately NOT the change-detection half; the split
# is stated here once, and REDIRECT_ONLY_RELPATHS below is what implements it.
#
# REDIRECT: yes, and it is what a lease actually needs. Its exposure is a TEST
# spawning the producer without $ORCH_FLEET_LEASE set, and a lease is exposed
# in BOTH directions where a clock is exposed in one — one left behind
# SUPPRESSES real redeploys until the max-age bound expires, and a
# lease_release run against the live path DELETES a genuine in-flight sweep's
# lease. Pointing the var at a tmp file removes that at the source. Registered
# in the table below rather than given a parallel fixture precisely because
# that table exists to make two structures naming different files (or
# different vars) for the same thing unrepresentable (heuristic 11, SPOT).
#
# CHANGE DETECTION: no, and it CANNOT work for a lease, for two independent
# reasons. (i) deploy_clock_guard_roots deliberately watches the MAIN checkout
# as well as this one, and a real sweep creates, per-unit rewrites and removes
# the live lease there for its whole duration — so a real sweep IS a benign
# external write, which is the only reason that root is watched at all, and a
# verify run straddling either end of one would fail an innocent branch
# (REWRITTEN / DELETED / CREATED). That is the false-positive class task 4823
# closed, with a far wider window than a clock, which moves once and
# instantaneously. (ii) Unlike a clock, no provenance in the body could rescue
# it: the DELETED case has after=None and leaves nothing to attribute.
#
# ACCEPTED RESIDUAL, named rather than left to be discovered: a spawner that
# HARDCODES the lease path instead of reading $ORCH_FLEET_LEASE is no longer
# detected. Nothing in the repo does that, and what keeps it true is the
# four-way drift pin plus the per-test monkeypatch.setenv('ORCH_FLEET_LEASE',
# ...) discipline the existing lease tests follow.
#
# Its four mirrors are pinned by
# tests/scripts/test_orchestrator_watchdog.py::test_fleet_lease_path_matches_across_tiers,
# and the behaviour above by
# tests/scripts/test_deploy_clock_isolation.py::TestALeaseOnlyChangeIsNeverReported.
FLEET_LEASE_RELPATH = 'data/orchestrator/fleet_redeploy_lease.json'

# The env var a forgetful spawner needed to set to avoid stamping each protected
# relpath — and, since task 5299, the SINGLE table everything else in this
# section derives from: the watched-relpath tuple below, the failure message
# (which names the fix) and the suite-wide redirect fixture all read it, so no
# two of them can name a different var — or a different SET of files — for the
# same clock. Task 5299 folded a second table doing this by hand with an
# `if 'fused-memory' in relpath` check into this one.
PROTECTED_DEPLOY_CLOCK_ENV_VARS: dict[str, str] = {
    FLEET_DEPLOY_CLOCK_RELPATH: 'ORCH_FLEET_DEPLOY_CLOCK',
    FM_DEPLOY_CLOCK_RELPATH: 'FM_DEPLOY_CLOCK',
    FLEET_LEASE_RELPATH: 'ORCH_FLEET_LEASE',
}

# Which entries of the table above get the REDIRECT half of the defence only,
# and not change detection. A NAMED, structured statement of that split rather
# than an `if 'lease' in relpath` string test (heuristic 12) and rather than a
# second literal list of files (which is exactly what task 5299 folded away).
# The reasoning for the one member is at FLEET_LEASE_RELPATH above.
REDIRECT_ONLY_RELPATHS: frozenset[str] = frozenset({FLEET_LEASE_RELPATH})

# DERIVED, not a second literal list (heuristic 11, SPOT): a protected clock the
# guard watches but the table above omits would have made the message path raise
# KeyError from the session-teardown `finally` below — replacing the actionable
# 3am message with a traceback at exactly the moment a REAL clock was falsified.
# Deriving makes that state unrepresentable. Dicts preserve insertion order, so
# the reporting order documented above is retained.
PROTECTED_DEPLOY_CLOCK_RELPATHS: tuple[str, ...] = tuple(
    relpath
    for relpath in PROTECTED_DEPLOY_CLOCK_ENV_VARS
    if relpath not in REDIRECT_ONLY_RELPATHS
)

# A real clock body is ~70 bytes (`{"ts": <int>, "iso": "<timestamp>"}`), so this
# truncates nothing legitimate; it exists only so a failure message stays
# readable if the guard ever fires on a file that is not a clock at all.
_MAX_CLOCK_BODY_CHARS = 200


def deploy_clock_guard_roots(
    module_root: str | os.PathLike[str],
) -> tuple[Path, ...]:
    """Every checkout whose deploy clocks a run in *module_root* must leave alone.

    Always *module_root* itself — the checkout this module sits in, which is the
    ``REPO_DIR`` ``scripts/restart-all-orchestrators.sh`` derives from its own
    path, hence the file a forgetful spawner hits in an ordinary worktree run.

    PLUS, when that checkout is a task worktree (``…/.worktrees/<id>``), the MAIN
    checkout enclosing it.  That second root is not belt-and-braces: the OTHER
    protected clock is written against a HARDCODED path.
    ``scripts/orchestrator-watchdog.py`` fixes ``REPO_DIR =
    "/home/leo/src/dark-factory"``, so its ``FM_DEPLOY_CLOCK_PATH`` default — and
    the fleet restart script it spawns — resolve into the main checkout no matter
    which worktree the suite runs from.  A guard rooted only at the worktree would
    watch a path nothing writes and report all-clear while the REAL production
    clock was being falsified, which is the same "green and useless" failure the
    relpath drift pin exists to prevent.

    The cost of that second root — a GENUINE concurrent redeploy in the
    machine-operated main checkout failing a WORKTREE suite, not just a
    main-checkout one — was accepted deliberately, and
    :func:`deploy_clock_change_report` has since removed most of it by
    attributing such a stamp rather than failing on it.  What remains is the
    fail-closed default for a stamp bearing NO provenance or another run's
    token, so widening the guarded roots is still a decision about how loudly
    to fail on a change this run cannot clear — and it is why the message
    prints the absolute path plus both observed bodies, so "real redeploy"
    stays one glance away from "test bug" for exactly that residue.

    Own checkout FIRST and deduped, so the message names the run's own checkout
    when both were touched, and so a suite running in the main checkout (where
    ``module_root`` has no ``.worktrees`` parent) snapshots it exactly once.
    """
    root = Path(module_root).resolve()
    roots = [root]
    if root.parent.name in _WORKTREE_ROOT_COMPONENTS and len(root.parents) >= 2:
        enclosing = root.parents[1]
        if enclosing != root:
            roots.append(enclosing)
    return tuple(roots)


def deploy_clock_snapshot(
    root: str | os.PathLike[str],
) -> dict[str, tuple[bytes, int] | None]:
    """Record every protected deploy clock under *root*.

    One entry per :data:`PROTECTED_DEPLOY_CLOCK_RELPATHS`, mapping the relpath
    to ``(bytes, st_mtime_ns)`` when the file exists and ``None`` when it does
    not.  Absence is a FIRST-CLASS value rather than an omitted key: the common
    case is absence (a fresh worktree has no ``data/`` dir at all), so "the file
    was created during the run" — the exact shape of this bug — is only
    detectable if absence is recorded.

    ``(bytes, st_mtime_ns)`` rather than bytes alone.  ``stamp_fleet_deploy_clock``
    writes ``{"ts": <integer seconds>, "iso": ...}`` at ONE-SECOND resolution, so
    two stamps landing inside the same second are byte-identical; mtime is the
    only remaining signal, and a rapid restamp is precisely what a test suite
    produces.

    Never raises on a missing file or a missing ``data/`` directory — that is
    the ordinary state, not an error.
    """
    base = Path(root)
    snapshot: dict[str, tuple[bytes, int] | None] = {}
    for relpath in PROTECTED_DEPLOY_CLOCK_RELPATHS:
        target = base / relpath
        try:
            snapshot[relpath] = (target.read_bytes(), target.stat().st_mtime_ns)
        except OSError:
            snapshot[relpath] = None
    return snapshot


# The provenance vocabulary (task 4823) — the three spellings four tiers must
# agree on and none can import from another (see the module docstring's
# stdlib+pytest import constraint). `scripts/restart-all-orchestrators.sh` and
# `scripts/_watchdog_state.py` (the watchdog's clock writer) each mirror them as
# their own literals, and all three mirrors are pinned together by
# tests/scripts/test_restart_all_orchestrators.py and
# tests/scripts/test_watchdog_state.py, which assert against THESE
# objects rather than against strings of their own.
PYTEST_SESSION_TOKEN_ENV = 'DF_PYTEST_SESSION_ID'
CLOCK_PROVENANCE_SOURCE_KEY = 'source'
CLOCK_PROVENANCE_SESSION_KEY = 'pytest_session'


def run_session_token(workerinput: Mapping[str, object] | None) -> str:
    """The deploy-clock token for this pytest RUN; never falsy.

    xdist hands every worker of one run the same ``workerinput['testrunuid']``
    (pytest-xdist ``workermanage``/``remote``), so the workers adopt it: with
    per-worker tokens a sibling worker's stamp read as another session's (task
    5282).  A plain or nested session has no *workerinput* and mints its own
    ``uuid4().hex``, as does a worker whose uid is empty or not a ``str`` — an
    empty token would make every test-spawned writer stamp ``''`` and read as a
    real redeploy.
    """
    testrunuid = (workerinput or {}).get('testrunuid')
    if isinstance(testrunuid, str) and testrunuid:
        return testrunuid
    return uuid.uuid4().hex


class DeployClockRedeployWarning(UserWarning):
    """A REAL deploy stamped a protected clock while a test run was in flight.

    The BENIGN reading of a moved clock, and the one
    :func:`_df_deploy_clocks_unwritten` could name but never rule in before task
    4823.  Seeing this in a verify or merge-lane run means a genuine fleet or
    component redeploy straddled that run: the branch is not at fault, no test
    or spawner wrote the file, and there is nothing to fix.

    A ``UserWarning`` subclass on purpose.  This repo's only ``filterwarnings``
    entries (``orchestrator/pyproject.toml``) are targeted
    ``error:<message-regex>:<category>`` pairs on ``RuntimeWarning`` /
    ``PytestUnraisableExceptionWarning`` / ``PytestWarning``; a fresh
    ``UserWarning`` subclass matches none of them, so the downgrade cannot be
    silently re-escalated back into the failure it replaces.  Dedicated rather
    than a bare ``UserWarning`` so a suite that wants the old strictness can
    filter exactly this one to an error.
    """


def clock_stamp_provenance(entry: tuple[bytes, int] | None) -> dict[str, str] | None:
    """Who wrote this clock stamp, or ``None`` when the stamp cannot say.

    Parses one :func:`deploy_clock_snapshot` entry into
    ``{CLOCK_PROVENANCE_SOURCE_KEY: <writer>, CLOCK_PROVENANCE_SESSION_KEY:
    <token>}``, where the token is the ambient :data:`PYTEST_SESSION_TOKEN_ENV`
    the writer ran under — empty when no pytest session was an ancestor of the
    write, which is the shape every genuine machine-operated deploy emits.

    ``None`` IS THE FAIL-CLOSED VALUE, and every not-exactly-right shape maps to
    it: an absent file, an unparseable or non-object body, the pre-4823 legacy
    ``{ts, iso}``, a body carrying only one of the two keys, or either key
    holding a non-``str``.  An unattributable stamp must keep TODAY's
    fail-the-run behaviour, so a writer added later without provenance — or one
    that emits a half-migrated body — cannot buy itself an exemption by
    omission.  That is also what makes this change safe to land with no
    coordinated writer rollout.

    WHY THE DECISION KEYS ON ``pytest_session`` AND NEVER ON ``source``.  The
    defect this guard exists to catch (task 3797) is a TEST running the REAL
    writer: ``scripts/tests/test_restart_all_orchestrators.py`` drove
    ``scripts/restart-all-orchestrators.sh`` against a fake ``systemctl``
    without redirecting the clock, and that write carries a perfectly
    legitimate ``source`` — it IS the production script.  So an allowlist of
    trusted ``source`` values would clear exactly the write that must fail.
    The only property that actually differs between a test-spawned write and a
    real deploy is process ANCESTRY, which is what the ambient token records
    (the same mechanism :data:`LEAK_TOKEN_ENV` established for the drain-leak
    guard).  ``source`` is triage prose: it makes the file self-describing for
    an operator reading it by hand, and nothing branches on it.

    Never raises.  This runs inside a session-teardown fixture, where an
    exception would replace the guard's own message — which names the clock
    that moved and both observed bodies — with a traceback about JSON.

    No coercion, deliberately: ``None`` must not become ``''``, because the
    empty string is the POSITIVE assertion "no pytest session was an ancestor
    of this write", i.e. the one value that forgives a change.
    """
    if entry is None:
        return None
    try:
        payload = json.loads(entry[0].decode('utf-8'))
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    source = payload.get(CLOCK_PROVENANCE_SOURCE_KEY)
    session = payload.get(CLOCK_PROVENANCE_SESSION_KEY)
    if not isinstance(source, str) or not isinstance(session, str):
        return None
    return {
        CLOCK_PROVENANCE_SOURCE_KEY: source,
        CLOCK_PROVENANCE_SESSION_KEY: session,
    }


def _clock_change_kind(
    before: tuple[bytes, int] | None, after: tuple[bytes, int] | None,
) -> str | None:
    """Name how a single clock entry changed, or ``None`` if it did not."""
    if before == after:
        return None
    if before is None:
        return 'CREATED during the test run'
    if after is None:
        return 'DELETED during the test run'
    if before[0] != after[0]:
        return 'REWRITTEN during the test run (contents changed)'
    return (
        'RESTAMPED during the test run (contents identical, mtime moved — the '
        'clock writes whole seconds, so two stamps in one second look the same)'
    )


def _describe_clock_entry(entry: tuple[bytes, int] | None) -> str:
    """Render one snapshot reading for the failure message.

    The body is printed, not just the fact that it changed, because
    distinguishing a test stamp from a GENUINE concurrent redeploy means
    comparing the ``{ts, iso}`` against the deploy you expect — and by the time
    anyone reads the failure the file may have moved again, so re-reading it is
    not a substitute.  Both readings are already in hand in the snapshot tuples;
    withholding them just makes triage a second investigation.
    """
    if entry is None:
        return 'absent'
    body, mtime_ns = entry
    text = body.decode('utf-8', errors='replace').strip()
    if len(text) > _MAX_CLOCK_BODY_CHARS:
        text = f'{text[:_MAX_CLOCK_BODY_CHARS]}…(truncated)'
    return f'{text!r} st_mtime_ns={mtime_ns}'


class ClockVerdict(enum.Enum):
    """What a changed protected clock is attributed to.

    A member, not a string, because both values are BRANCH KEYS — the fixture
    and :func:`deploy_clock_violation_reason` each select their whole behaviour
    by comparing one, and a mistyped literal would silently pick the other path
    with nothing to catch it (docs/code-quality.md heuristic 12).  A mistyped
    member raises instead.  ``_clock_change_kind`` deliberately stays a plain
    string: its value is only ever concatenated into prose.

    :func:`deploy_clock_change_report` is the sole producer and states what each
    verdict means and which inputs reach it.
    """

    FALSIFIED = 'falsified'
    EXTERNAL_REDEPLOY = 'external_redeploy'


class _StampAttribution(enum.Enum):
    """Who a provenance-bearing stamp says wrote it, relative to this run."""

    NO_RUN_TOKEN = 'no_run_token'
    THIS_RUN = 'this_run'
    OTHER_RUN = 'other_run'
    NO_PYTEST_ANCESTOR = 'no_pytest_ancestor'


@dataclasses.dataclass(frozen=True)
class _AttributedStamp:
    """A stamp's self-declared writer and its attribution against this run."""

    source: str
    attribution: _StampAttribution


def _attribute_stamp(
    entry: tuple[bytes, int] | None, session_token: str | None,
) -> _AttributedStamp | None:
    """Classify one snapshot entry against this run's *session_token*.

    ``None`` when the stamp carries no usable provenance — the fail-closed
    value, as in :func:`clock_stamp_provenance`.  The falsy-token check
    precedes the empty-stamp one: an unstamped run must fail closed, never read
    an empty stamp token as "no pytest ancestor".
    """
    provenance = clock_stamp_provenance(entry)
    if provenance is None:
        return None
    stamp_token = provenance[CLOCK_PROVENANCE_SESSION_KEY]
    if not session_token:
        attribution = _StampAttribution.NO_RUN_TOKEN
    elif not stamp_token:
        attribution = _StampAttribution.NO_PYTEST_ANCESTOR
    elif stamp_token == session_token:
        attribution = _StampAttribution.THIS_RUN
    else:
        attribution = _StampAttribution.OTHER_RUN
    return _AttributedStamp(provenance[CLOCK_PROVENANCE_SOURCE_KEY], attribution)


def deploy_clock_change_report(
    before: dict[str, tuple[bytes, int] | None],
    after: dict[str, tuple[bytes, int] | None],
    *,
    session_token: str | None,
    root: str | os.PathLike[str] | None = None,
) -> tuple[ClockVerdict, str] | None:
    """Attribute the changed protected clocks, or ``None`` if none changed.

    Returns ``(verdict, message)``, where *verdict* is a :class:`ClockVerdict`:

    :attr:`ClockVerdict.FALSIFIED`
        The change cannot be attributed to anything but this run, or cannot be
        attributed at all.  This is the DEFAULT — today's behaviour, unchanged —
        and it covers a provenance-free (pre-4823) body, an unparseable one, a
        DELETED file, a missing *session_token*, a stamp carrying THIS run's
        token, and a stamp carrying another pytest RUN's token.
    :attr:`ClockVerdict.EXTERNAL_REDEPLOY`
        A provenance-aware writer stamped the clock with an EMPTY session token,
        i.e. no pytest session was an ancestor of the write.  A REAL fleet or
        component redeploy straddled this run; the run is not at fault.

    THE INCIDENT, stated once here because this function owns the decision; no
    other site in the repo restates it, they point here.  Task 4823.  The
    pre-existing guard could see only that the bytes moved, so the benign
    reading its own message names ("a REAL fleet redeploy fired while this suite
    was running") could be raised but never RULED IN.  It therefore failed
    closed on every change — correct as a default, and wrong often enough on a
    busy merge queue, where a post-merge orchestrator verify runs 26-41 minutes
    against a documented 8h redeploy cadence, to have blocked FOUR innocent
    branches across two independent recovery sessions (tasks 3594, 4215, 3803,
    4274), with 17 occurrences in the archived verify logs.

    THE DISCRIMINATOR is *session_token*, which is what removes that ambiguity:
    see :func:`clock_stamp_provenance` for why it is the token and never the
    writer's ``source``.  Correcting this record means correcting it here.

    FAIL-CLOSED ON A FALSY *session_token*, mirroring
    :func:`leaked_drain_processes` on its own token: an unstamped token must
    never be read as "nothing can be ours, so everything is external", which
    would silently forgive every write the first time the fixture failed to
    stamp one.

    A FOREIGN token (neither empty nor this run's) stays
    :attr:`~ClockVerdict.FALSIFIED`, under its own CONCURRENT-session headline
    and remedy (task 5282).  It is not a warning because the writing run may be
    killed before its own teardown reports anything, and because a nested
    session or a test that sets ``$DF_PYTEST_SESSION_ID`` itself stamps a
    foreign token from inside this run.  Every xdist worker of one run shares
    one token (:func:`run_session_token`), so "foreign" means a writer outside
    this pytest invocation.

    PRECEDENCE: :attr:`~ClockVerdict.FALSIFIED` anywhere outranks
    :attr:`~ClockVerdict.EXTERNAL_REDEPLOY` anywhere, so EVERY protected relpath
    is inspected before a benign verdict is returned.  Among changes of the SAME
    verdict the first in :data:`PROTECTED_DEPLOY_CLOCK_RELPATHS` order is
    reported.

    That is not a tie-break detail, it is the whole contract: the benign reading
    is an exemption for the RUN's innocence, and one clock being provably
    external is no evidence at all about a DIFFERENT file.  The two protected
    clocks have different writers — ``scripts/restart-all-orchestrators.sh``
    stamps the fleet one, ``scripts/orchestrator-watchdog.py`` the fused-memory
    one — so they can genuinely disagree within a single run.  Concretely, the
    masking this replaced: a real fleet redeploy stamps
    ``data/orchestrator/last_redeploy_orchestrator.json`` while a test falsifies
    ``data/fused-memory/last_redeploy_fused_memory.json``, and because the
    benign clock comes FIRST in protected order the earlier version returned on
    it and never inspected the second — disarming task 3797's defence for
    exactly the redeploy-in-flight window this task's downgrade exists to serve.
    Do not re-introduce an early ``return`` believing first-changed-wins was
    intentional; it was not, and
    ``TestAFalsificationIsNeverMaskedByABenignChange`` pins every CROSS-clock
    direction of it.  Two writes to the SAME clock are a different matter and
    are residual gap (2) in this module's docstring.

    A benign change IS deliberately swallowed for a root that also carries a
    falsification.  ``pytest.fail`` is the louder and the only actionable
    signal, and :func:`_falsified_message` already carries the full attribution,
    so adding a warning about an unrelated file alongside it would dilute the
    one message a reader must act on.

    *root* is optional and cosmetic-but-load-bearing in BOTH verdicts: pass the
    checkout the snapshots were taken against and the message names the ABSOLUTE
    file.  A run guards more than one checkout (see
    :func:`deploy_clock_guard_roots`), so a bare relpath leaves the reader unable
    to tell which one moved.
    """
    benign: tuple[ClockVerdict, str] | None = None
    for relpath in PROTECTED_DEPLOY_CLOCK_RELPATHS:
        before_entry, after_entry = before.get(relpath), after.get(relpath)
        kind = _clock_change_kind(before_entry, after_entry)
        if kind is None:
            continue
        where = relpath if root is None else str(Path(root) / relpath)
        observed = (
            f'observed before: {_describe_clock_entry(before_entry)}\n'
            f'observed after:  {_describe_clock_entry(after_entry)}\n'
        )
        stamp = _attribute_stamp(after_entry, session_token)
        if (
            stamp is not None
            and stamp.attribution is _StampAttribution.NO_PYTEST_ANCESTOR
        ):
            # Hold it, keep scanning: a later clock may still be falsified, and
            # that outranks this.  Only the FIRST benign change is kept, so the
            # reported one stays first in protected order.
            if benign is None:
                benign = (
                    ClockVerdict.EXTERNAL_REDEPLOY,
                    _external_redeploy_message(
                        where, kind, observed, stamp.source,
                    ),
                )
            continue
        return (
            ClockVerdict.FALSIFIED,
            _falsified_message(relpath, where, kind, observed, stamp),
        )
    return benign


def _clock_attribution_line(stamp: _AttributedStamp | None) -> str:
    """One line saying what provenance the stamp carried and why it did not clear.

    Appended to the falsified message so a reader is never left guessing whether
    attribution was attempted — the difference between "this write is provably
    yours" and "nothing in this file says who wrote it" is the whole reason the
    two readings below can be told apart at all.
    """
    if stamp is None:
        return (
            'Attribution: the stamp carries no usable provenance (no '
            f'{CLOCK_PROVENANCE_SOURCE_KEY!r}/{CLOCK_PROVENANCE_SESSION_KEY!r} '
            'pair of strings), so it cannot be told apart from a test stamp and '
            'is treated as one. A provenance-bearing stamp written outside a '
            'pytest session would have been reported as a benign redeploy.'
        )
    source = stamp.source
    match stamp.attribution:
        case _StampAttribution.NO_RUN_TOKEN:
            return (
                f'Attribution: the stamp names {source!r} as its writer, but '
                f'this run has no ${PYTEST_SESSION_TOKEN_ENV} of its own to '
                'compare it against, so nothing here can be cleared. '
                'Fail-closed by design — an unstamped token must never read as '
                '"every write is external".'
            )
        case _StampAttribution.THIS_RUN:
            return (
                f'Attribution: {source!r} wrote this stamp FROM INSIDE this run '
                f'— it carries this run\'s own ${PYTEST_SESSION_TOKEN_ENV}, so '
                'a real redeploy is ruled out and a test spawned the writer.'
            )
        case _StampAttribution.OTHER_RUN:
            return (
                f'Attribution: {source!r} wrote this stamp under a '
                f'${PYTEST_SESSION_TOKEN_ENV} that is neither this run\'s nor '
                'empty, so a real redeploy is ruled out and some other pytest '
                'session ran the writer. This run reports it rather than '
                'absolving a token it cannot verify.'
            )
        case _StampAttribution.NO_PYTEST_ANCESTOR:
            raise ValueError(
                'a stamp with no pytest ancestor is the benign verdict and has '
                'no falsification attribution line'
            )
        case _:
            assert_never(stamp.attribution)


def _falsified_message(
    relpath: str,
    where: str,
    kind: str,
    observed: str,
    stamp: _AttributedStamp | None,
) -> str:
    """The accusing message: one of two headlines sharing one signature string.

    The literal ``'falsified a REAL deploy clock'`` is in BOTH headlines because
    triage notes, ``OPERATIONS.md`` and the end-to-end tests key on it, and
    ``_external_redeploy_message`` must never contain it.  A stamp carrying
    another run's token (task 5282) gets the CONCURRENT-session headline and
    remedy; every other reading keeps this run's headline and remedy
    byte-for-byte.  Both end with the attribution line.
    """
    if stamp is not None and stamp.attribution is _StampAttribution.OTHER_RUN:
        headline = (
            'a CONCURRENT pytest session, not this run, falsified a REAL '
            'deploy clock'
        )
        remedy = _concurrent_session_remedy()
    else:
        headline = 'this test run falsified a REAL deploy clock'
        remedy = _own_run_remedy(PROTECTED_DEPLOY_CLOCK_ENV_VARS[relpath])
    return (
        f'{headline}: {where} was {kind}.\n'
        + observed
        + 'scripts/orchestrator-watchdog.py reads that file as "this component '
        'was redeployed at <ts>" and SKIPS its staleness pass while the '
        'min-interval window is open (8h by default), so the stamp silently '
        'disarms staleness recovery for the rest of the day.\n'
        + remedy
        + _clock_attribution_line(stamp)
    )


def _own_run_remedy(env_var: str) -> str:
    """The Fix and Benign-alternative paragraphs for a stamp this run may own.

    The Fix names the suite-wide redirect in :func:`_df_deploy_clocks_unwritten`
    (task 5299), not the ``scripts/tests`` conftest fixture that used to own it.
    """
    return (
        f'Fix (the usual cause): a test spawned a process that resolved its '
        f'clock path from the environment and reached the live checkout '
        f'anyway. Since task 5299 the suite-wide redirect in '
        f'df_pytest_isolation.py::_df_deploy_clocks_unwritten already points '
        f'{env_var} at a tmp file for EVERY rootdir, so nobody "forgot to '
        'set it" — the spawner either built its subprocess env without '
        'copying os.environ, or hardcoded the path. Copy os.environ (as '
        'scripts/tests/test_restart_all_orchestrators.py::_run_script does), '
        'or pass the clock path explicitly per call (as tests/scripts/'
        'test_orchestrator_watchdog.py::_boundary_run_drain_script does with '
        'its REQUIRED clock_file parameter).\n'
        'Benign alternative, worth ruling out first in a machine-operated '
        'checkout: a REAL fleet redeploy (the deployed watchdog, or an '
        'operator running restart-all-orchestrators.sh --drain) fired while '
        'this suite was running. That is a genuine stamp and not a test bug — '
        'the two bodies printed above ARE that comparison: check the {ts, iso} '
        'against the deploy you expect.\n'
    )


def _concurrent_session_remedy() -> str:
    """The remedy for a stamp carrying another run's token.

    No real-redeploy alternative: a non-empty token already rules one out.
    """
    return (
        'This run is most likely NOT the writer: re-run it. The writer is the '
        f'pytest run whose token is the {CLOCK_PROVENANCE_SESSION_KEY!r} value '
        'in the "observed after" body above, and that run\'s own guard prints '
        'the same body — search the concurrent verify logs for that token and '
        'fix that branch\'s spawner. If no log carries it, that run was killed '
        'before its teardown and this report is the only record.\n'
        'Rule out first: a nested pytest session spawned by this run (it mints '
        f'its own token), or a test here that sets ${PYTEST_SESSION_TOKEN_ENV} '
        'itself before running a real writer.\n'
    )


def _external_redeploy_message(
    where: str, kind: str, observed: str, source: str,
) -> str:
    """The benign message: a real redeploy straddled the run.

    Self-contained triage, because it is read in a merge-lane verify log by
    someone who did not run the suite: the absolute file, the change kind, both
    observed bodies and the writer.  It must NOT contain
    ``'falsified a REAL deploy clock'`` — that string is the accusing verdict's
    signature and two end-to-end tests distinguish the two paths by it.
    """
    return (
        f'a REAL deploy stamped a protected clock while this run was in flight: '
        f'{where} was {kind}.\n'
        'This run is NOT at fault — no branch, test or spawner here caused it.\n'
        + observed
        + f'writer: {source} (its {CLOCK_PROVENANCE_SESSION_KEY!r} is empty, '
        f'i.e. no pytest session was an ancestor of that write — a test-spawned '
        f'writer would have inherited this run\'s ${PYTEST_SESSION_TOKEN_ENV} '
        'and been reported as a falsification instead).\n'
        'Nothing to do: the clock now holds a genuine deploy time, which is '
        'what scripts/orchestrator-watchdog.py should read. This is reported '
        'rather than swallowed so an unexpected redeploy is still visible.'
    )


def deploy_clock_violation_reason(
    before: dict[str, tuple[bytes, int] | None],
    after: dict[str, tuple[bytes, int] | None],
    root: str | os.PathLike[str] | None = None,
) -> str | None:
    """Explain which protected deploy clock the run falsified, or ``None``.

    The :attr:`~ClockVerdict.FALSIFIED`-only half of
    :func:`deploy_clock_change_report`, which is the attributing entry point and
    the one the fixture calls — a change this function passes over is not
    necessarily unchanged, it may have been attributed to a REAL redeploy.  Kept
    at its original three-argument signature, so the session token can only come
    from the ambient :data:`PYTEST_SESSION_TOKEN_ENV`, which is exactly where
    every spawner picks it up.

    Reports the FIRST offending relpath in :data:`PROTECTED_DEPLOY_CLOCK_RELPATHS`
    order, what happened to it, the before/after readings actually observed, and
    both readings of that observation — a spawner that escaped the suite-wide
    redirect (the common case, with the concrete remedy) and a genuine concurrent
    redeploy in a machine-operated checkout (not a bug at all).  Naming only the
    first would invite the reader to assume whichever one they thought of first.

    *root* is optional and cosmetic-but-load-bearing: pass the checkout the
    snapshots were taken against and the message names the ABSOLUTE file.  A run
    guards more than one checkout (see :func:`deploy_clock_guard_roots`), so a
    bare relpath leaves the reader unable to tell which one was falsified.
    """
    report = deploy_clock_change_report(
        before, after,
        session_token=os.environ.get(PYTEST_SESSION_TOKEN_ENV),
        root=root,
    )
    if report is None or report[0] is not ClockVerdict.FALSIFIED:
        return None
    return report[1]


@pytest.fixture(scope='session', autouse=True)
def _df_deploy_clocks_unwritten(
    tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config,
):
    """Fail the run if it falsified a REAL deploy clock in any guarded checkout.

    The roots come from :func:`deploy_clock_guard_roots`, seeded with
    ``Path(__file__).resolve().parent`` — this module SITS at the repo root, and
    in a task worktree that correctly yields the WORKTREE root, which is
    precisely the ``REPO_DIR`` that ``scripts/restart-all-orchestrators.sh``
    computes for its ``CLOCK_FILE`` default.  Under a worktree the enclosing MAIN
    checkout is guarded too, because ``scripts/orchestrator-watchdog.py``
    hardcodes its ``REPO_DIR`` and so writes there regardless of which worktree
    spawned it.  So the guard watches exactly the files a forgetful spawner would
    hit, in every checkout it could hit them in.

    ATTRIBUTES rather than accuses: it stamps one token per pytest run, shared
    by its xdist workers (:func:`run_session_token`), into
    :data:`PYTEST_SESSION_TOKEN_ENV` and hands it to
    :func:`deploy_clock_change_report` at teardown, which decides what a moved
    clock means — fail, or warn with :class:`DeployClockRedeployWarning` and
    leave the run green — and states why, including why another run's token
    still fails.

    The token lives in the ENVIRONMENT for the same reason
    :data:`LEAK_TOKEN_ENV` does, and that fixture established the mechanism:
    every spawner here builds its child env from ``dict(os.environ)``, so
    descendants are tagged for free — including the ones nobody has written yet,
    which is the whole population this defence exists for.  The prior value is
    saved and restored exactly (popped when it was absent), because conftests
    nest and this module's own end-to-end tests run nested pytest sessions that
    must read THEIR token, not an outer one.

    SESSION scope for the same two reasons ``_df_git_ceiling_at_basetemp``
    documents — cost (a function-scoped autouse fixture runs once per test,
    times every xdist worker) and coverage (a write from a module- or
    session-scoped fixture must be caught too, and that is where expensive
    subprocess setup tends to live).

    DETECTS ONLY — it never restores or rolls the file back.  The main checkout
    is machine-operated (CLAUDE.md): the deployed watchdog and a real
    ``restart-all-orchestrators.sh --drain`` can legitimately stamp the clock
    while a suite runs there.  A restoring guard would silently roll back a
    GENUINE fleet-deploy stamp, re-opening the very 8h window this defence
    exists to close — and doing it invisibly, which is strictly worse than the
    bug.  Attribution does not change that: knowing a stamp is genuine is a
    reason to leave it alone, not a licence to touch it.

    A failure raised in teardown surfaces as a run-level ERROR with a non-zero
    exit code even when every test passed.  That is the intended loudness: the
    damage is to production state, not to any one test's result.

    THE MITIGATION LIVES HERE TOO, as of task 5299.  Before task 3797's guard
    above ever fires, EVERY entry of :data:`PROTECTED_DEPLOY_CLOCK_ENV_VARS`
    is pointed at a tmp file for the WHOLE session — the same redirect
    ``scripts/tests/conftest.py::_df_fleet_deploy_clock_redirect`` used to apply
    for that one rootdir only.  The guard above is wired into all NINE
    conftests that import this module (root plus the eight subproject
    rootdirs), so a test that spawns ``restart-all-orchestrators.sh`` or
    ``scripts/orchestrator-watchdog.py`` from ANY of them — not just
    ``scripts/tests`` — now inherits a redirected env var instead of falling
    through to the live checkout default. Folding the redirect into this
    already-universally-wired fixture, rather than adding a second fixture that
    every conftest would need to import separately, is what keeps mitigation
    and guard from drifting apart again (heuristic 11, SPOT) — a second,
    independently-wired mitigation fixture is exactly the shape that produced
    the scripts-tests-only gap this task closes.

    Deliberately does NOT close the gap for a GENUINE external redeploy: a real
    ``restart-all-orchestrators.sh --drain`` (the deployed watchdog, or an
    operator) runs as its own process with its own environment and writes the
    literal default path directly, regardless of what this session's
    ``os.environ`` says. This redirect only reaches processes THIS session
    spawns. The guard's roots therefore still watch the literal live paths, and
    a concurrent genuine redeploy still moves one of them mid-run — that case
    is what the ATTRIBUTION above (task 4823) is for: a provenance-bearing
    stamp with no pytest ancestor is downgraded to a warning rather than
    failing the run. The two defences are complementary, not redundant: the
    redirect keeps this session's own spawners off the live clocks, and
    attribution tells the guard that whatever still moved them was not us.

    Restored EXACTLY on teardown — popping each key when it was absent rather
    than setting an empty string, for the same reason
    ``_df_git_ceiling_at_basetemp`` restores absence by deletion: an empty
    value is not "unset" to the shell scripts' ``${VAR:-…}`` defaults.
    """
    token = run_session_token(getattr(pytestconfig, 'workerinput', None))
    prior = os.environ.get(PYTEST_SESSION_TOKEN_ENV)
    os.environ[PYTEST_SESSION_TOKEN_ENV] = token
    roots = deploy_clock_guard_roots(Path(__file__).resolve().parent)
    before = [(root, deploy_clock_snapshot(root)) for root in roots]
    saved_env = {
        env_var: os.environ.get(env_var)
        for env_var in PROTECTED_DEPLOY_CLOCK_ENV_VARS.values()
    }
    redirect_dir = tmp_path_factory.mktemp('deploy-clock-redirect')
    # THE SUITE-WIDE REDIRECT (task 5299) — the answer to "who sets
    # ORCH_FLEET_DEPLOY_CLOCK / FM_DEPLOY_CLOCK for this suite?", which this
    # fixture's name (about DETECTION) does not advertise. Grep lands here.
    for relpath, env_var in PROTECTED_DEPLOY_CLOCK_ENV_VARS.items():
        os.environ[env_var] = str(redirect_dir / Path(relpath).name)
    try:
        yield
    finally:
        # Restore BEFORE evaluating: nested sessions (this module's own
        # end-to-end tests run some) must not inherit a token that has stopped
        # being current. Mirrors _df_no_leaked_drain_processes exactly.
        if prior is None:
            os.environ.pop(PYTEST_SESSION_TOKEN_ENV, None)
        else:
            os.environ[PYTEST_SESSION_TOKEN_ENV] = prior
        for env_var, saved in saved_env.items():
            if saved is None:
                os.environ.pop(env_var, None)
            else:
                os.environ[env_var] = saved
        for root, snapshot in before:
            report = deploy_clock_change_report(
                snapshot, deploy_clock_snapshot(root),
                session_token=token, root=root,
            )
            if report is None:
                continue
            verdict, message = report
            if verdict is ClockVerdict.EXTERNAL_REDEPLOY:
                warnings.warn(message, DeployClockRedeployWarning, stacklevel=1)
                continue
            pytest.fail(message, pytrace=False)


@pytest.fixture(scope='session')
def _df_fleet_deploy_clock_redirect(_df_deploy_clocks_unwritten) -> Path:
    """The ``ORCH_FLEET_DEPLOY_CLOCK`` path this session's redirect resolved to.

    NOT autouse: the redirect itself is applied unconditionally by
    :func:`_df_deploy_clocks_unwritten`, which :func:`arm_test_root_isolation`
    arms alongside this fixture in every test root.  This fixture exists only so a test that wants to
    assert ON the redirected path (rather than merely benefit from it) can take
    it BY NAME instead of reading ``os.environ`` bare — deleting the fixture
    then fails collection with a message naming it, instead of quietly passing
    off a leftover env var, mirroring ``_df_fleet_dir_redirect``'s convention.

    Requesting ``_df_deploy_clocks_unwritten`` as a parameter (rather than
    relying on its autouse ordering) makes the dependency explicit: pytest
    resolves it before this fixture's body runs, so the env var this reads is
    guaranteed already redirected.

    Formerly ``scripts/tests/conftest.py``'s own fixture (task 3797); promoted
    here and generalized to the whole-session redirect (task 5299) so
    ``scripts/tests`` is no longer the only rootdir that mitigates what the
    guard above catches everywhere.

    Identifies its clock by :data:`FLEET_DEPLOY_CLOCK_RELPATH`, never by
    position in :data:`PROTECTED_DEPLOY_CLOCK_RELPATHS`: that tuple's order is
    the guard message's reporting order, so a reorder made for readability
    must not silently repoint this fixture at the fused-memory clock.
    """
    return Path(os.environ[PROTECTED_DEPLOY_CLOCK_ENV_VARS[FLEET_DEPLOY_CLOCK_RELPATH]])


# ---------------------------------------------------------------------------
# Session-isolated spawning (task 3798)
# ---------------------------------------------------------------------------

# How long the post-kill drain may take before we give up on collecting the
# child's partial output. Bounded on purpose — see run_in_new_session. Generous
# because it is a CEILING, not a latency: once the group is SIGKILLed every
# write end of the pipe is closed and the drain returns in milliseconds.
_POST_KILL_DRAIN_SECS = 10

# How long to wait for a child we have already SIGKILLed and stopped draining.
# Short: it has been killed, so this is a reap, not a wait for work to finish.
_ABANDONED_CHILD_REAP_SECS = 5


# ---------------------------------------------------------------------------
# The wait-proving grace (task 3798, fix (c))
# ---------------------------------------------------------------------------

# How far the grace must exceed the spawn timeout that will kill it. 4x absorbs
# scheduling jitter under 32-way xdist load with room to spare, which is the
# load the existing 20s timeout was itself chosen against.
WAIT_PROOF_GRACE_MULTIPLIER = 4

# A purely multiplicative grace off a 1-3s timeout lands near the script's own
# startup cost, so the defer line the test is waiting for might never print.
WAIT_PROOF_GRACE_FLOOR_SECS = 30

# The other side of the invariant: how long a poller that ESCAPES its kill may
# live before its own grace expires and it exits.
#
# DECLARATIVE — nothing computes from it. It is the budget every value
# wait_proof_grace_secs() returns is checked against (in the tests, which is
# where a violation can be caught before it ships), and the number to move if
# that budget ever needs to change. Do not add an assertion on its magnitude:
# comparing this literal to another literal in the same file cannot fail except
# when someone edits it, which the tests here would catch anyway.
LEAK_SELF_TERMINATION_CEILING_SECS = 90

# The other half of that invariant, from the caller's side: the largest spawn
# timeout a wait-proving test may use.
#
# DERIVED, not chosen. wait_proof_grace_secs(t) = max(FLOOR, ceil(t * MULTIPLIER)),
# so with the values above t=22 -> 88 <= 90 (legal) and t=23 -> 92 > 90 (illegal).
# 22 is therefore the largest spawn timeout whose derived grace still lets a
# poller that escapes its kill expire inside the ceiling. The same arithmetic is
# already spelled out inline at
# ``scripts/tests/test_restart_all_orchestrators.py`` for the force-fire test's
# own ``spawn_timeout = 22``; this constant is what stops the NEXT site
# re-deriving it by hand -- which is how a grace gets chosen freehand, and how
# 86 orphan pollers accumulated on 2026-08-06.
#
# Unlike LEAK_SELF_TERMINATION_CEILING_SECS above -- documented as DECLARATIVE,
# with nothing computing from it -- this one IS computed from, so moving either
# WAIT_PROOF_GRACE_MULTIPLIER or the ceiling must be reflected here.
# ``tests/scripts/test_drain_process_leak_isolation.py::
# TestWaitProofGraceSecs::test_the_spawn_timeout_cap_is_the_largest_the_ceiling_permits``
# asserts BOTH that this value is legal and that value+1 is not, so it cannot
# silently drift out of date in either direction.
WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS = 22


def wait_proof_grace_secs(spawn_timeout_secs: float) -> int:
    """The grace a wait-proving test should hand the script it spawns.

    Several tests prove ``restart-all-orchestrators.sh`` is genuinely POLLING
    rather than fail-opening, by setting a grace large enough that the script
    is still waiting when the test's own short ``subprocess`` timeout kills it,
    then asserting no restart was recorded. That shape needs a number, and all
    three sites independently picked ``99999`` — 27.8 HOURS.

    Each choice was locally reasonable: bigger is safer against the ONE
    constraint the code stated. The unstated second constraint is what this
    function exists to make explicit, because the number is two things at once:

    * LARGE enough that the wait is provably still a real wait at the moment
      the caller's own ``subprocess`` timeout kills it — at least
      :data:`WAIT_PROOF_GRACE_MULTIPLIER` times that timeout, never below
      :data:`WAIT_PROOF_GRACE_FLOOR_SECS`. Too small and the script force-fires
      mid-test, records the restart, and the assertion fails.
    * SMALL enough that a poller which nevertheless escapes the kill
      self-terminates within :data:`LEAK_SELF_TERMINATION_CEILING_SECS`. Too
      large and it does not: 86 concurrent orphans on 2026-08-06 and 82 more on
      2026-08-07, each with 27.8h left to run.

    THE COUNTER-INTUITIVE PART, because it is the objection a reviewer will
    raise: shrinking the grace makes an escaped orphan reach expiry and issue a
    REAL ``systemctl --user restart`` SOONER. That is strictly SAFER, not
    riskier. At 30-80s the fake ``systemctl`` in the test's tmpdir under
    ``/tmp/pytest-of-<user>/pytest-NNN/`` still exists, so the orphan's PATH
    still resolves to the FAKE and its restart goes nowhere. It was only the
    27.8h survivor that outlived pytest's tmpdir GC, fell through to
    ``/usr/bin/systemctl``, and restarted real units while stamping a real
    fleet-deploy clock. A short grace is what keeps an escape contained inside
    the lifetime of its own containment.

    Returns an ``int``: the value is stringified into an env var and compared
    by bash's integer operators, which reject ``30.0``.
    """
    derived = math.ceil(spawn_timeout_secs * WAIT_PROOF_GRACE_MULTIPLIER)
    return max(WAIT_PROOF_GRACE_FLOOR_SECS, derived)


def load_scaled_grace(base_secs: int, *, cap_secs: int = 30) -> int:
    """Scale a subprocess budget by host load-per-core, floored and capped.

    The promoted, SHARED form of ``tests/scripts/test_spawn_claude.py``'s
    module-private ``_load_scaled_grace`` (task 2733, promoted by task 4890).
    Promoted rather than copied because ``scripts/tests/`` cannot import a
    ``tests/scripts/`` test module -- the two test roots cannot import each
    other's modules at all, for the reason already written down at
    ``tests/scripts/test_orchestrator_watchdog.py::_boundary_run_drain_script``
    -- and this module is where the cross-root helpers already live.

    THE FLOOR IS THE POINT. An idle host (``loadavg_1min <= cpu_count``) gives
    ``factor == 1.0`` exactly, and ``max(base, min(cap, ceil(base * 1.0)))``
    is exactly ``base_secs`` for every ``base_secs <= cap_secs``. So adopting
    this at an existing call site can only LENGTHEN that site's budget under
    contention; it can never shorten one, and it cannot slow an unloaded run
    by so much as a millisecond. That is what makes it safe to swap in under
    a fixed literal without re-deriving the literal.

    Capped at *cap_secs* so a pathologically loaded host stays bounded, and
    fails safe to *base_secs* where the platform has no loadavg. Note the
    ``max``/``min`` ORDER: a *cap_secs* below *base_secs* returns *base_secs*,
    never the smaller cap, because callers derive caps from unrelated ceilings
    rather than choosing them above every base.

    That regime is SAFE but INERT, and it WARNS (task 4890 amendment). With
    ``cap_secs < base_secs`` the ``min`` can never raise the result above the
    cap and the ``max`` can never let it fall below the base, so the answer is
    ``base_secs`` at every load: the call site gets exactly zero load
    protection, which is the opposite of what adopting this function looks
    like it bought. Returning the safe value SILENTLY would make a
    mis-derived cap undiscoverable -- the silent-degradation failure this
    repo's design invariants name -- so a ``RuntimeWarning`` is emitted and
    the returned value is unchanged. A warning rather than a raise because
    the regime is REACHABLE by construction, not a programming error: caps
    here come from unrelated ceilings (a per-test timeout axe, a leak
    self-termination bound) that a future base may legitimately outgrow, and
    failing the caller outright would trade an inert budget for a red suite.

    LOAD-PER-CORE, not worker count, is the right signal for the two test
    roots that use this and for ``orchestrator/tests``' row discovery ceiling,
    which delegates here, and it STAYS right now that they run under xdist.
    Task 5408 put ``-n auto --dist loadgroup`` on the ``scripts`` module's
    test_command, which is the command that runs both ``tests/scripts/`` and
    ``scripts/tests/``, so the clause this paragraph used to carry -- "they run
    SERIALLY (no xdist, no random ordering)" -- is false and is corrected rather
    than softened.
    Nothing about the function changes, for two independent reasons. Loadavg is
    a WHOLE-HOST signal, so it already counts this suite's own workers
    alongside every other suite's -- the contention is no longer purely
    EXTERNAL, but it is still fully visible, which is all this reads it for.
    And the result is a FLOOR: at ``factor == 1.0`` it returns ``base_secs``
    exactly, so every call site can only be LENGTHENED under contention, never
    shortened. A worker-count heuristic would still be the wrong signal: it
    would see this root's own 8 workers and nothing of the other suites sharing
    the 32-core host.

    Returns an ``int``: callers stringify these budgets into env vars that
    bash's integer operators compare, and those reject ``30.0`` -- the same
    constraint :func:`wait_proof_grace_secs` records.
    """
    if cap_secs < base_secs:
        # BEFORE the loadavg read, so the warning does not depend on the
        # platform having one: the inertness is a property of the two
        # arguments alone and holds identically on the fail-safe path.
        warnings.warn(
            f'load_scaled_grace(base_secs={base_secs}, cap_secs={cap_secs}): '
            f'cap_secs is BELOW base_secs, so this budget is INERT -- '
            f'max(base, min(cap, ...)) returns {base_secs} at every load and '
            f'this call site gets no load protection at all. The value '
            f'returned is still safe (never shorter than base_secs), which is '
            f'why this warns instead of raising. Fix by raising cap_secs or '
            f'lowering base_secs; if the cap is derived from a ceiling the '
            f'base has outgrown, that ceiling is the thing to revisit.',
            RuntimeWarning,
            stacklevel=2,
        )
    try:
        load1 = os.getloadavg()[0]
    except (OSError, AttributeError):
        return base_secs
    factor = max(1.0, load1 / (os.cpu_count() or 1))
    return max(base_secs, min(cap_secs, math.ceil(base_secs * factor)))


def _unsafe_pgid_reason(pgid: int) -> str | None:
    """Return why *pgid* is unsafe to ``killpg``, or ``None`` if it is fine.

    Ported (not imported — see the module docstring's stdlib-only constraint)
    from ``shared.proc_group.unsafe_pgid_reason``, which is the canonical
    async sibling of this function and the place to look for the full history.

    This is not belt-and-braces. That module's docstring records task 845: a
    ``killpg`` aimed via ``os.getpgid(pid)`` at a pid the kernel had already
    RECYCLED resolved to the new owner's group, which in practice was the
    ``systemd --user`` manager's — and killed the user's entire login session.
    The hazard is unusually live in this module's case, because the orphans it
    exists to reap are themselves reparented to ``systemd --user``.

    Takes no ``proc_pid`` companion argument, unlike the ``shared`` version:
    every pgid reaching here is the ``p.pid`` that :func:`_spawn_in_new_session`
    captured at the instant of spawn, so a ``pgid != proc.pid`` check would
    compare a variable against itself.
    """
    if pgid <= 1:
        return f'pgid <= 1 ({pgid!r})'
    if pgid == os.getpid():
        return f'pgid == os.getpid() ({pgid})'
    try:
        ppid = os.getppid()
    except OSError:
        ppid = None
    if ppid is not None and pgid == ppid:
        return f'pgid == os.getppid() ({pgid})'
    try:
        own_pgrp = os.getpgrp()
    except OSError:
        own_pgrp = None
    if own_pgrp is not None and pgid == own_pgrp:
        return f'pgid == os.getpgrp() ({pgid})'
    return None


def run_in_new_session(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    cwd: str | os.PathLike[str] | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    """``subprocess.run``, except a timeout kills the whole process GROUP.

    A drop-in for ``subprocess.run(cmd, env=..., capture_output=True,
    text=True, timeout=...)``: same ``CompletedProcess`` on the ordinary path,
    same ``subprocess.TimeoutExpired`` with partial output attached on the slow
    one. Two things differ, both of them the point.

    FIRST — the child leads its own session, and the timeout signals the GROUP.
    ``subprocess.run``'s timeout path calls ``Popen.kill()``, which signals the
    direct child and nothing else. A script that backgrounds a poll loop
    therefore survives its own caller's timeout: the loop is reparented to
    ``systemd --user`` and keeps running until its grace expires. That is task
    3798's 86-orphan pileup, and it is only reachable by signalling the group.

    The pgid is CAPTURED as ``p.pid`` immediately after a ``start_new_session=
    True`` spawn, and that frozen int is what gets signalled. Deliberately NOT
    ``os.killpg(os.getpgid(p.pid), ...)``, the obvious spelling: once the child
    is reaped the kernel may reuse its pid, and ``os.getpgid`` on a reused pid
    returns the NEW owner's group — task 845, where that resolved to the user's
    ``systemd --user`` session. POSIX guarantees the child is the leader of its
    own group with ``pgid == pid`` at the instant of a new-session spawn, so
    capturing it there closes the TOCTOU completely.
    :func:`_unsafe_pgid_reason` is the residual defence, and a refusal falls
    back to ``p.kill()`` — the direct child only, i.e. exactly today's
    behaviour — rather than signalling a group we are unsure of.

    SECOND — the post-kill drain is BOUNDED. This is the non-obvious half, and
    it is what keeps the DEGRADED paths above safe. A surviving grandchild
    inherits the stdout/stderr pipe WRITE ENDS, so a drain run against it never
    sees EOF; unbounded, it blocks forever and the caller's ``timeout=`` stops
    being a wall-clock bound at all. Measured against real processes: a direct
    ``communicate()`` after a plain ``kill()`` of such a child does hang.

    Whenever the group kill lands this is moot — the whole group dies, every
    write end closes, and the drain returns in milliseconds. It becomes real on
    exactly the two fallbacks: an ``_unsafe_pgid_reason`` refusal and a failed
    ``killpg``, both of which degrade to ``p.kill()`` and so leave a
    pipe-holding grandchild alive. Capping at ``_POST_KILL_DRAIN_SECS`` makes
    the worst case ``timeout + drain`` on every path.

    (For the record, since it is the obvious next question: stock
    ``subprocess.run`` does NOT hang here. Its POSIX timeout branch calls
    ``process.wait()``, not a second ``communicate()`` — verified by inspection
    of CPython. Its defect is solely the un-reached grandchild, not a hang.)

    The re-raised ``TimeoutExpired`` carries whatever was drained, because the
    existing callers assert on the script's output from the TIMEOUT path (via
    their ``_decode`` / ``_boundary_decode`` helpers, which normalise both
    ``bytes`` and ``str`` and so keep working unchanged).
    """
    p, pgid = _spawn_in_new_session(cmd, env=env, cwd=cwd, text=text)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as expired:
        out, err = _stop_group_and_drain(p, pgid, text=text)
        # `expired.timeout`, not the `timeout` parameter, and not by accident.
        # The parameter is `float | None`, but typeshed pins both
        # `TimeoutExpired.__init__(cmd, timeout: float, ...)` and the attribute
        # `TimeoutExpired.timeout: float` — and reaching this handler already
        # implies a real timeout was passed, since `communicate(timeout=None)`
        # never raises. So sourcing it from the caught exception is the honest
        # narrowing, and is runtime-identical: CPython raises
        # `TimeoutExpired(self.args, orig_timeout)`. Do not "simplify" it back
        # to `timeout` — that is a reportArgumentType error (task 3960).
        raise subprocess.TimeoutExpired(cmd, expired.timeout, output=out, stderr=err) from None
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


# How often run_in_new_session_until re-reads its condition while the child
# runs. A retried `communicate()` loses no output, so this only sets latency.
_CONDITION_POLL_SLICE_SECS = 0.05


@dataclasses.dataclass(frozen=True)
class RunUntilOutcome:
    """How a :func:`run_in_new_session_until` run ended, short of its deadline.

    ``stopped_on_condition`` is False when the child exited on its own first,
    in which case ``completed`` is exactly what ``run_in_new_session`` would
    have returned. When True, the group was stopped mid-run and ``completed``
    carries the output printed up to the stop.
    """

    completed: subprocess.CompletedProcess
    stopped_on_condition: bool


def run_in_new_session_until(
    cmd: list[str],
    *,
    condition: Callable[[], bool],
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    text: bool = True,
) -> RunUntilOutcome:
    """:func:`run_in_new_session`, stopping the whole group once *condition* holds.

    For a proof that must observe the child MID-RUN: "the script is still
    waiting" is established by stopping it on an observable readiness
    condition (a ledger the script writes, a file it creates) instead of by a
    wall-clock kill, so how fast the host happens to be cannot decide the
    verdict. *timeout* is a must-not-hang deadline, paid only when the
    condition never holds; it raises ``TimeoutExpired`` with the partial
    output, exactly as ``run_in_new_session`` does.

    Spawned and contained exactly as ``run_in_new_session`` is, through the
    same stop, and every exit path stops the group -- including an exception
    raised by *condition* itself, which then propagates.
    """
    return _run_in_new_session_until(
        cmd, condition_for=lambda _pid: condition, timeout=timeout, env=env, cwd=cwd, text=text,
    )


def _run_in_new_session_until(
    cmd: list[str],
    *,
    condition_for: Callable[[int], Callable[[], bool]],
    timeout: float,
    env: dict[str, str] | None,
    cwd: str | os.PathLike[str] | None,
    text: bool,
) -> RunUntilOutcome:
    """:func:`run_in_new_session_until` on the condition ``condition_for(pid)``
    makes for the spawned child, made inside the region that stops the group on
    any exception, so a factory that raises leaks nothing either."""
    p, pgid = _spawn_in_new_session(cmd, env=env, cwd=cwd, text=text)
    deadline = time.monotonic() + timeout
    try:
        condition = condition_for(p.pid)
        while True:
            try:
                out, err = p.communicate(timeout=_CONDITION_POLL_SLICE_SECS)
            except subprocess.TimeoutExpired:
                pass
            else:
                completed = subprocess.CompletedProcess(cmd, p.returncode, out, err)
                return RunUntilOutcome(completed, stopped_on_condition=False)
            stopped_on_condition = condition()
            if stopped_on_condition or time.monotonic() >= deadline:
                break
    except BaseException:
        with contextlib.suppress(Exception):
            _stop_group_and_drain(p, pgid, text=text)
        raise
    out, err = _stop_group_and_drain(p, pgid, text=text)
    if not stopped_on_condition:
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
    completed = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    return RunUntilOutcome(completed, stopped_on_condition=True)


def run_in_new_session_while_progressing(
    cmd: list[str],
    *,
    progress: Callable[[], object],
    stall_timeout: float,
    stall_clock: Callable[[int], Callable[[], float]],
    env: dict[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    """:func:`run_in_new_session` whose deadline counts only time WITHOUT progress.

    The stall is measured on ``stall_clock(pid)``, made once for the spawned
    child inside the region that stops the group on any exception. The bound
    re-arms whenever *progress* returns a value unequal to its previous one, so
    a slow child that is still advancing is never killed and a stuck one is,
    *stall_timeout* clock seconds after its last change. *progress* is called
    every ``_CONDITION_POLL_SLICE_SECS`` and must be cheap and safe to call
    while the child runs.

    Callers pass ``shared/src/shared/testing_own_time.py::OwnTimeClock``, the
    child's own time, so time the child spends queued for a CPU on a loaded
    host is never read as a stall. It is injected rather than imported because
    of this module's stdlib-only import constraint (module docstring).

    Raises ``TimeoutExpired`` (``timeout == stall_timeout``, partial output
    attached) on a stall; an exception from *progress* or *stall_clock* stops
    the group and propagates.
    """
    outcome = _run_in_new_session_until(
        cmd,
        condition_for=lambda pid: _stall_detector(progress, stall_clock(pid), stall_timeout),
        timeout=math.inf, env=env, cwd=cwd, text=text,
    )
    if outcome.stopped_on_condition:
        raise subprocess.TimeoutExpired(
            cmd, stall_timeout,
            output=outcome.completed.stdout, stderr=outcome.completed.stderr,
        )
    return outcome.completed


def _stall_detector(
    progress: Callable[[], object], clock: Callable[[], float], stall_timeout: float,
) -> Callable[[], bool]:
    """A condition that holds once *progress* has not changed for *stall_timeout*
    seconds on *clock*."""
    last: object = object()
    last_change = clock()

    def stalled() -> bool:
        nonlocal last, last_change
        current = progress()
        if current != last:
            last, last_change = current, clock()
            return False
        return clock() - last_change >= stall_timeout

    return stalled


def _spawn_in_new_session(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    cwd: str | os.PathLike[str] | None,
    text: bool,
) -> tuple[subprocess.Popen, int]:
    """Spawn *cmd* as its own session leader; return it with its FROZEN pgid.

    The spawn half of the containment both spawners share, paired with
    :func:`_stop_group_and_drain` as the stop half. The reasoning for the
    frozen pgid is :func:`run_in_new_session`'s docstring.
    """
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
        start_new_session=True,
    )
    # IMMEDIATELY, and never re-derived: this is the whole task-845 defence.
    return p, p.pid


def _stop_group_and_drain(
    p: subprocess.Popen, pgid: int, *, text: bool,
) -> tuple[Any, Any]:
    """SIGKILL the captured *pgid*, then collect what the child printed, BOUNDED.

    The stop half of the containment both spawners share, paired with
    :func:`_spawn_in_new_session` as the spawn half; the reasoning for each
    half of the stop (the frozen pgid, the bounded drain) is
    :func:`run_in_new_session`'s docstring.
    """
    _kill_process_group(p, pgid)
    try:
        return p.communicate(timeout=_POST_KILL_DRAIN_SECS)
    except subprocess.TimeoutExpired:
        # Something still holds the pipe open despite the group kill. Give up
        # on the output rather than on the bound: the caller asked for one and
        # gets it.
        p.kill()
        _release_abandoned_child(p)
        return ('', '') if text else (b'', b'')


def _release_abandoned_child(p: subprocess.Popen) -> None:
    """Reap *p* and close its pipes after a drain we gave up on.

    Reachable only from :func:`_stop_group_and_drain`'s last-resort branch,
    where the bounded second ``communicate()`` itself timed out. Nothing has waited on
    the child there and nothing has closed the two pipe fds ``Popen`` opened for
    it, so without this they survive until ``Popen.__del__`` runs — a
    ``ResourceWarning`` plus two leaked descriptors PER OCCURRENCE, inside the
    one module whose whole subject is spawn hygiene. And this is precisely the
    branch taken when something is STILL holding those pipes, i.e. the one most
    likely to repeat within a single run.

    Every step is best-effort and swallowed: the caller is already on its way
    out of the spawn, usually raising ``TimeoutExpired``, and replacing a legible
    timeout with a cleanup error would hide the thing the caller needs to see.
    """
    with contextlib.suppress(Exception):
        p.wait(timeout=_ABANDONED_CHILD_REAP_SECS)
    for stream in (p.stdout, p.stderr):
        if stream is not None:
            with contextlib.suppress(OSError, ValueError):
                stream.close()


def _kill_process_group(p: subprocess.Popen, pgid: int) -> None:
    """SIGKILL the captured *pgid*, degrading to the direct child if unsure.

    Every failure mode degrades to ``p.kill()`` rather than propagating: the
    caller is already on its way out of the spawn, usually raising
    ``TimeoutExpired``, and masking that with a signalling error would replace
    a legible timeout with a confusing one. ``ProcessLookupError`` is the
    ordinary case of a child that exited between the timeout and the signal.

    The ``Popen`` sibling of
    ``shared/src/shared/proc_group.py::sigkill_process_group``, ported rather
    than imported per this module's import constraint (see the module
    docstring), so a fix to either belongs in both.
    """
    reason = _unsafe_pgid_reason(pgid)
    if reason is not None:
        p.kill()
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        p.kill()


# ---------------------------------------------------------------------------
# Shared probes for the containment tests (task 3798)
# ---------------------------------------------------------------------------
#
# Three test modules prove "a timeout reaches the grandchild too", one per
# spawner plus this module's own. They need the same three things: a script that
# forks a survivor, a way to learn that survivor's pid, and a way to wait for it
# to die. The wait counts a zombie as dead; a caller that needs the pid to name
# no process at all checks `read_proc_state(pid) is None` instead. Those live
# HERE for exactly the reason `run_in_new_session` does —
# `tests/scripts/` and `scripts/tests/` cannot import each other's test modules,
# so a copy in each is a copy that can only be kept in step by hand. Centralising
# the spawn while leaving its probes triplicated would just move the "which of
# the copies did I fix" hazard (task 3336;
# test_boundary_fake_systemctl_matches_unit_suite_verbatim) one function over.
#
# The PIPE-HOLDING variant is deliberately NOT here: it is a probe for this
# module's own bounded drain and has exactly one caller.

# PIPE-CLOSING: the background child redirects its stdio away from the pipes it
# inherited, so nothing holds their write ends open. That is load-bearing for
# the two tests that drive the REAL spawners — it makes their assertions depend
# only on "is the grandchild alive", never on what a spawner does after its
# kill. Requires LEAK_PIDFILE in the child env.
PIPE_CLOSING_LEAKER_SRC = '''\
sleep 300 >/dev/null 2>&1 &
echo $! > "$LEAK_PIDFILE"
echo MAIN_UP
sleep 300
'''


def read_leaked_pid(pidfile: Path, *, timeout: float = 10.0) -> int:
    """Poll until the leaker has recorded its grandchild's pid, then return it.

    Polls rather than reading once: the file is created by a ``>`` redirection
    and filled by a separate write, so a single read can catch it empty.

    Fails the calling test if the pid never appears, and says so in those terms
    — a harness that never spawned proves nothing either way about containment,
    and must not be mistaken for a leak that was cleaned up.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            text = Path(pidfile).read_text().strip()
        except OSError:
            text = ''
        if text.isdigit():
            return int(text)
        if time.monotonic() >= deadline:
            pytest.fail(
                f'the leaker never recorded a pid in {pidfile} within {timeout}s '
                f'(last read: {text!r}); the harness is broken, which says nothing '
                'either way about process-group containment.',
                pytrace=False,
            )
        time.sleep(0.05)


class ProcState(NamedTuple):
    """A pid's ``/proc/<pid>/stat`` state letter and parent pid."""

    state: str
    ppid: int

    @property
    def exited(self) -> bool:
        """A zombie has terminated and is only awaiting its (possibly reparented) parent's reap."""
        return self.state in ('Z', 'X')


def read_proc_state(pid: int, *, _proc_root: Path = Path('/proc')) -> ProcState | None:
    """*pid*'s :class:`ProcState`, or None when it has no ``/proc`` entry at all.

    None means neither running nor a zombie; an unreadable entry raises its
    ``OSError`` and a malformed one ``ValueError``, rather than reading as gone.
    Parsed after the LAST ``') '`` exactly as
    :func:`orchestrator.verify_cancel.read_ppid_map` does, since ``comm`` may
    hold spaces or parens, and decoded with replacement as ``comm`` is arbitrary
    bytes.  A stdlib port of
    ``shared/src/shared/proc_group.py::read_stat_fields`` (see the module
    docstring's import constraint); ``_proc_root`` is a test seam.
    """
    stat = _proc_root / str(pid) / 'stat'
    try:
        raw = stat.read_bytes().decode('utf-8', 'replace')
    except (FileNotFoundError, ProcessLookupError):
        return None
    try:
        fields = raw.rsplit(') ', 1)[1].split()
        return ProcState(state=fields[0], ppid=int(fields[1]))
    except (IndexError, ValueError) as exc:
        raise ValueError(f'unparseable {stat}: {raw!r}') from exc


def wait_pids_exited(
    pids: set[int],
    *,
    timeout: float,
    interval: float = 0.05,
    _read_state: Callable[[int], ProcState | None] = read_proc_state,
    _clock: Callable[[], float] = time.monotonic,
) -> dict[int, ProcState]:
    """Poll until every pid in *pids* has exited; return the still-RUNNING ones.

    Each survivor maps to its last observed :class:`ProcState`; an empty dict
    means every pid exited.  A zombie counts as exited: reaping a reparented
    orphan is its subreaper's job (``systemd --user`` on this fleet), not the
    code under test's -- the same criterion as
    ``shared/src/shared/proc_group.py::pid_running`` (task 3955).

    The verdict is always the probe of the returning iteration, so a caller
    descheduled across the deadline never asserts on a stale observation;
    ``timeout=0`` is exactly one probe.
    """
    deadline = _clock() + timeout
    while True:
        running = {
            pid: state for pid in pids
            if (state := _read_state(pid)) is not None and not state.exited
        }
        if not running or _clock() >= deadline:
            return running
        time.sleep(interval)


def wait_pid_gone(pid: int, *, timeout: float = 3.0) -> bool:
    """Poll until *pid* has exited; False if it is still running at *timeout*.

    Exited means no ``/proc`` entry, or a zombie (:attr:`ProcState.exited`)
    awaiting its possibly-reparented parent's reap.  ``timeout=0`` is one probe.
    """
    return not wait_pids_exited({pid}, timeout=timeout)


# ---------------------------------------------------------------------------
# The in-suite leak guard (task 3798)
# ---------------------------------------------------------------------------

# Stamped into os.environ for the session, so EVERY spawner that builds its
# child env from `dict(os.environ)` — both of today's, plus any future one —
# tags its descendants with no per-spawner change. Same mechanism and same
# "the defect class is a spawner that forgets" reasoning as 3797's clock
# redirect.
LEAK_TOKEN_ENV = 'DF_PYTEST_LEAK_TAG'

# Every per-session marker this module's guards stamp into os.environ before any
# test runs. A guard whose marker a test cannot see is blind, so the secret-env
# scrub (shared/src/shared/pytest_secret_env.py) must leave each one in place;
# shared/tests and orchestrator/tests check that over this tuple, which is where
# a new marker joins.
ISOLATION_ENV_MARKERS: tuple[str, ...] = (PYTEST_SESSION_TOKEN_ENV, LEAK_TOKEN_ENV)

# The one script whose survivors are worth failing a run over.
DRAIN_SCRIPT_CMDLINE_MARKER = 'restart-all-orchestrators.sh'


def read_drain_poll_trace(
    path: str | os.PathLike[str], *, complete_only: bool = False,
) -> list[tuple[str, str]]:
    """Read the drain gate's poll ledger as one ``(verdict, unit)`` pair per poll.

    ``scripts/restart-all-orchestrators.sh::drain_check_verdict`` appends one
    ``<verdict>\\t<unit>`` record per drain poll when
    ``ORCH_DRAIN_POLL_TRACE_FILE`` is set, AFTER python3 has read the
    heartbeat. So the ledger's LENGTH is a load-independent count of what the
    gate actually did, which is what lets a test assert on the script's
    progress instead of on how long its own clock ran (task 4486). It lives
    here because both test roots read it and cannot import each other's test
    modules.

    An absent ledger reads as ``[]``, so a caller whose ledger never appeared
    fails on its own diagnostic rather than on a bare ``FileNotFoundError``.

    ``complete_only`` is for a reader racing the script: it drops the text
    after the last newline, a record still being appended, which must never
    count. A finished ledger is read whole, so a torn final record fails the
    field check instead of vanishing. The failure is a ``ValueError``, not
    ``pytest.fail``: a watcher thread collecting ``Exception`` must see it,
    and ``Failed`` is a ``BaseException``.
    """
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return []
    if complete_only:
        text = text[: text.rfind('\n') + 1]
    records = []
    for raw_line in text.splitlines():
        fields = raw_line.split('\t')
        if len(fields) != 2:
            raise ValueError(
                f'poll-trace records are <verdict>\\t<unit>, exactly two fields; '
                f'got {raw_line!r} in {path}'
            )
        records.append((fields[0], fields[1]))
    return records


def leaked_drain_processes(
    token: str | None, *, proc_root: str | os.PathLike[str] = Path('/proc'),
) -> list[tuple[int, str]]:
    """Every live drain-script process belonging to THIS pytest session.

    Returns ``(pid, cmdline)`` for each process whose ``/proc/<pid>/cmdline``
    contains :data:`DRAIN_SCRIPT_CMDLINE_MARKER` AND whose
    ``/proc/<pid>/environ`` carries ``LEAK_TOKEN_ENV=<token>``.

    WHY BOTH, RATHER THAN THE OBVIOUS ``pgrep -f restart-all-orchestrators.sh``:

    * The token is what makes the guard ATTRIBUTABLE. ``merge_verify_breadth:
      "full"`` means many worktrees run this same suite concurrently, and the
      main checkout is machine-operated (CLAUDE.md) — the deployed watchdog and
      the merge coordinator both run ``--drain`` for real. Asserted literally,
      the bare pgrep is a false-positive generator that fails runs for other
      people's processes and for genuine production activity. Requiring this
      session's own token means a match provably belongs to US.
    * The marker is what keeps the guard QUIET. These two test directories hold
      ~90 files that spawn subprocesses; scanning for "any surviving descendant"
      would flake constantly on all of them.

    Fails CLOSED on a falsy token — an empty token must never be read as "match
    everything", which would turn the guard into a suite-wide false-positive
    generator the first time the fixture failed to stamp it.

    Every per-pid read is individually guarded: scanning /proc races process
    exit by construction, and a pid that vanishes mid-scan is the ordinary case,
    not an error. Mirrors the same invariant in ``shared.proc_group``, the
    canonical async sibling of this module's process handling.
    """
    if not token:
        return []

    # The exact NUL-delimited assignment, so a token that merely PREFIXES
    # another session's cannot cross-match. /proc separates entries with NUL
    # and the first entry has no leading one, hence the two accepted forms.
    assignment = LEAK_TOKEN_ENV.encode() + b'=' + token.encode() + b'\x00'
    marker = DRAIN_SCRIPT_CMDLINE_MARKER.encode()

    leaks: list[tuple[int, str]] = []
    try:
        entries = sorted(Path(proc_root).iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / 'cmdline').read_bytes()
            if marker not in cmdline:
                continue
            environ = (entry / 'environ').read_bytes()
        except OSError:
            continue
        if not (environ.startswith(assignment) or b'\x00' + assignment in environ):
            continue
        # errors='replace' only for the human-readable rendering: environ and
        # cmdline are raw bytes and need not be valid UTF-8.
        leaks.append((
            int(entry.name),
            cmdline.replace(b'\x00', b' ').decode('utf-8', errors='replace').strip(),
        ))
    return leaks


def _still_the_drain(
    pid: int, *, proc_root: str | os.PathLike[str] = Path('/proc'),
) -> bool:
    """Whether *pid* is STILL a live drain-script process, re-read right now.

    Called immediately before signalling, never inferred from an earlier sweep.
    A pid captured during a ``/proc`` scan is stale the instant that scan ends:
    the process can exit and the kernel can hand its number to something
    unrelated before the signal lands. Signalling a recycled pid is task 845's
    failure, recorded in ``shared/src/shared/proc_group.py`` — reached there via
    ``os.getpgid`` rather than a scan, but the staleness is identical and what
    it took out was the user's entire ``systemd --user`` login session.

    Checks the MARKER only, deliberately, so both callers can share it: the
    fixture already established the token during its sweep, while the end-to-end
    test's reaper is looking at a NESTED session's process and cannot know that
    session's token at all. The marker is in any case the property that makes a
    process worth killing — a recycled pid that is somehow also running the
    drain script is a leak on its own terms.
    """
    try:
        cmdline = (Path(proc_root) / str(pid) / 'cmdline').read_bytes()
    except OSError:
        return False
    return DRAIN_SCRIPT_CMDLINE_MARKER.encode() in cmdline


def leaked_drain_process_reason(leaks: list[tuple[int, str]]) -> str | None:
    """Explain which drain processes this run leaked, or ``None`` if it did not.

    Names every pid and its cmdline, the mechanism, and the remedy SYMBOL —
    mirroring :func:`deploy_clock_violation_reason`'s convention that a guard's
    message has to be actionable without a second investigation.
    """
    if not leaks:
        return None
    listed = '\n'.join(f'  pid {pid}: {cmdline}' for pid, cmdline in leaks)
    return (
        f'this test run LEAKED {len(leaks)} drain-script process(es) (task 3798):\n'
        f'{listed}\n'
        f'Each carries this session\'s own {LEAK_TOKEN_ENV}, so they are '
        'provably ours — not a concurrent worktree\'s run and not a genuine '
        'machine-operated --drain.\n'
        'Mechanism: a spawn whose timeout kill did not reach the process group. '
        "subprocess.run's timeout path kill()s the DIRECT CHILD only, so a poll "
        'loop the script forked survives, is reparented to systemd --user, and '
        'spends its grace unattended — then issues a REAL systemctl restart if '
        'it outlives the tmpdir holding the fake one.\n'
        'Fix: spawn via df_pytest_isolation.run_in_new_session, which starts a '
        'new session and SIGKILLs the whole group on timeout.\n'
        'These processes have been reaped, so the box is clean; this failure is '
        'the signal, not the damage.'
    )


@pytest.fixture(scope='session', autouse=True)
def _df_no_leaked_drain_processes():
    """Reap, then fail, if this run leaked a drain-script process.

    Stamps a fresh per-session token into ``os.environ`` and, at teardown, scans
    ``/proc`` for live processes carrying BOTH that token and the drain script's
    name.  The token lives in the ENVIRONMENT rather than being threaded through
    any spawner because every spawner here builds its child env from
    ``dict(os.environ)``: descendants are tagged for free, including the ones
    nobody has written yet.  Same "the defect class is a spawner that forgets"
    reasoning as 3797's clock redirect — a per-call-site tag would be opted out
    of by exactly the spawner this guard exists to catch.

    SESSION scope for the same two reasons ``_df_git_ceiling_at_basetemp`` and
    ``_df_deploy_clocks_unwritten`` document — cost (a function-scoped autouse
    fixture runs once per test across ~90 spawning files, times every xdist
    worker, and each run here is a full /proc sweep) and coverage (a leak from a
    module- or session-scoped fixture must be caught too, and that is where
    expensive subprocess setup tends to live).

    ONE DELIBERATE DIVERGENCE from :func:`_df_deploy_clocks_unwritten`, which is
    DETECT-ONLY: this guard REAPS what it reports.  That guard must not touch
    what it finds, because the main checkout is machine-operated and rolling a
    clock back could silently undo a GENUINE fleet-deploy stamp.  Here the token
    removes that ambiguity entirely — a match provably belongs to THIS session,
    so it can be neither a concurrent worktree's run nor a real
    machine-operated ``--drain``.  And leaving a confirmed orphan alive is not
    neutral: it goes on to spend its grace and then issue a REAL ``systemctl
    restart``, which is the second-order hazard this task exists to close.  Reap
    first, then fail — the message is the signal, the kill is the containment.

    A failure raised in teardown surfaces as a run-level ERROR with a non-zero
    exit code even when every test passed.  That is the intended loudness: the
    damage is to the box, not to any one test's result.

    KNOWN LIMIT, and it is a real one: this is a BACKSTOP, not the defence.  The
    sweep happens exactly once, at session teardown, so it can only see leaks
    still ALIVE at that moment.  :func:`wait_proof_grace_secs` — landed in the
    same task — caps a leaked poller's life at
    :data:`LEAK_SELF_TERMINATION_CEILING_SECS`, so on a multi-minute suite a
    process leaked early self-terminates long before teardown and this guard
    reports all-clear.  The effective detection window is roughly the last
    ``LEAK_SELF_TERMINATION_CEILING_SECS`` of a run.  That interaction is
    deliberate and the right trade — a leak that dies in 90s is not the
    incident; the 27.8h survivor that outlived pytest's tmpdir GC and restarted
    REAL units was — but it means a green run is NOT proof that nothing leaked.
    :func:`run_in_new_session` is the primary defence, and the two behavioural
    tests that drive the real spawners are what actually pin it.  Making
    detection continuous (sampling from ``pytest_runtest_teardown``) would close
    the window at the cost of a /proc sweep per test across ~90 spawning files
    times every xdist worker; it has not been measured and is not in scope here.
    """
    token = uuid.uuid4().hex
    prior = os.environ.get(LEAK_TOKEN_ENV)
    os.environ[LEAK_TOKEN_ENV] = token
    try:
        yield
    finally:
        # Restore BEFORE scanning: nested sessions (this module's own end-to-end
        # test runs one) must not inherit a token that has stopped being current.
        if prior is None:
            os.environ.pop(LEAK_TOKEN_ENV, None)
        else:
            os.environ[LEAK_TOKEN_ENV] = prior
        leaks = leaked_drain_processes(token)
        reason = leaked_drain_process_reason(leaks)
        if reason is not None:
            for pid, _cmdline in leaks:
                # Re-read /proc before signalling: the sweep above is already
                # in the past, and a pid that exited since then may have been
                # recycled onto something unrelated.
                if not _still_the_drain(pid):
                    continue
                # The pid, never os.killpg(pid, ...): a leaked process is by
                # definition one whose spawner did NOT put it in a session of
                # its own, so its pid is not necessarily a pgid and signalling
                # that number as a group could reach an unrelated one — task
                # 845's failure, recorded in shared/src/shared/proc_group.py.
                # Killing the drain script itself stops the poll loop, which is
                # the whole hazard; its `sleep`/`systemctl` children carry no
                # grace of their own.
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            pytest.fail(reason, pytrace=False)


def arm_fixtures(config: pytest.Config, *fixtures: Callable[..., object]) -> None:
    """Register each of *fixtures* for this session, from ``pytest_configure``.

    Idempotent per fixture, because a session that collects several test roots
    runs each root's ``pytest_configure``. The import of this function is a used
    call, so a conftest needs no binding of the fixture itself.
    """
    for fixture in fixtures:
        name = getattr(fixture, 'name', None) or fixture.__name__
        plugin_name = f'df-isolation:{name}'
        if not config.pluginmanager.has_plugin(plugin_name):
            config.pluginmanager.register(type(plugin_name, (), {name: fixture}), plugin_name)


def arm_test_root_isolation(config: pytest.Config) -> None:
    """Arm the defences every test root carries, from its conftest's ``pytest_configure``."""
    arm_fixtures(
        config,
        _df_git_ceiling_at_basetemp,
        _df_deploy_clocks_unwritten,
        _df_fleet_deploy_clock_redirect,
        _df_git_env_hermetic,
        _df_claude_binary_unset,
        _df_no_mock_derived_stray_dirs,
    )


def arm_fleet_dir_isolation(config: pytest.Config) -> None:
    """Arm the fleet-dir redirect and the live-fleet heartbeat guard, from ``pytest_configure``."""
    arm_fixtures(config, _df_fleet_dir_redirect, _df_no_synthetic_heartbeats_in_live_fleet)


def arm_leaked_drain_process_guard(config: pytest.Config) -> None:
    """Arm :func:`_df_no_leaked_drain_processes` for this session, from ``pytest_configure``."""
    arm_fixtures(config, _df_no_leaked_drain_processes)


# ---------------------------------------------------------------------------
# UsageGate probe-dir sweep confinement (tasks 5328, 6275)
# ---------------------------------------------------------------------------


@pytest.fixture(scope='session')
def _df_usage_gate_sweep_parent(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp('usage-gate-sweep')


@pytest.fixture
def usage_gate_sweep_root(_df_usage_gate_sweep_parent: Path) -> Path:
    """The private, initially empty dir every UsageGate probe-dir sweep in this test is confined to.

    Request it to plant dirs the sweep should see.
    """
    return Path(tempfile.mkdtemp(dir=_df_usage_gate_sweep_parent))


@pytest.fixture
def real_probe_dir_sweep() -> bool:
    """Opt this test out of :func:`confine_usage_gate_sweep` (task 3086).

    The test must itself redirect ``tempfile.gettempdir`` — e.g.
    ``patch('shared.config_dir.tempfile.gettempdir', return_value=str(tmp_path))``
    — because the real sweep deletes under it.
    """
    return True


# Above Linux's PID_MAX_LIMIT (2**22): no process can ever own this PID.
_NEVER_LIVE_PID = 2**22 + 1


@pytest.fixture
def plant_dead_pid_dir() -> Callable[[Path, str], Path]:
    """Return ``plant(base, prefix)``, making a dir that a dead-PID sweep of *prefix* under *base* reclaims.

    The dir is ``<base>/<prefix>ghost-<pid>`` for a PID no process can own. Like
    a real probe dir it holds a ``.credentials.json``, and it is aged an hour,
    past the sweep's min-age floor.
    """

    def plant(base: Path, prefix: str) -> Path:
        ghost = base / f'{prefix}ghost-{_NEVER_LIVE_PID}'
        ghost.mkdir()
        (ghost / '.credentials.json').write_text('')
        an_hour_ago = time.time() - 3600
        os.utime(ghost, (an_hour_ago, an_hour_ago))
        return ghost

    return plant


def confine_usage_gate_sweep(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    usage_gate_module: ModuleType,
) -> None:
    """Re-base, not stub, the probe-dir sweep of every UsageGate this test builds in-process.

    ``UsageGate.__init__`` sweeps dead-PID probe dirs under the system tempdir.
    Confining that sweep for every test means safety no longer rests on which
    test first set the once-per-process mark. ``real_probe_dir_sweep`` is the
    escape hatch. ``usage_gate_sweep_root`` is resolved on the first sweep, so a
    test that builds no gate and does not request it creates no directory.
    *usage_gate_module* is ``shared.usage_gate``, passed in because this module
    may not import ``shared`` (see the module docstring's import constraint).
    """
    if 'real_probe_dir_sweep' in request.fixturenames:
        return
    real_sweep = usage_gate_module.sweep_stale_pid_dirs

    def _confined_sweep(prefix: str, **kwargs: Any) -> int:
        if 'base_dir' not in kwargs:
            kwargs['base_dir'] = request.getfixturevalue('usage_gate_sweep_root')
        return real_sweep(prefix, **kwargs)

    monkeypatch.setattr(usage_gate_module, 'sweep_stale_pid_dirs', _confined_sweep, raising=True)


_USAGE_GATE_SWEEP_PLUGIN = 'df-usage-gate-sweep-confinement'


def arm_usage_gate_sweep_confinement(config: pytest.Config, usage_gate_module: ModuleType) -> None:
    """Confine every test's UsageGate probe-dir sweep for this session, from ``pytest_configure``.

    Registers :func:`usage_gate_sweep_root`, :func:`real_probe_dir_sweep`,
    :func:`plant_dead_pid_dir` and an autouse fixture applying
    :func:`confine_usage_gate_sweep` to
    *usage_gate_module*. Idempotent, because a session that collects several
    test roots runs each root's ``pytest_configure``. Only the first arm's
    module is patched, so a re-arm with a different module object is refused
    with ``pytest.UsageError`` rather than leaving that module's gates unconfined.
    """
    armed = config.pluginmanager.get_plugin(_USAGE_GATE_SWEEP_PLUGIN)
    if armed is not None:
        if armed.usage_gate_module is not usage_gate_module:
            raise pytest.UsageError(
                f'the UsageGate probe-dir sweep confinement already patches '
                f'{armed.usage_gate_module!r}, so it cannot also confine '
                f'{usage_gate_module!r}; every test root must arm it with the '
                f'one shared.usage_gate module object this session imports'
            )
        return

    @pytest.fixture(autouse=True)
    def confine(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
        confine_usage_gate_sweep(request, monkeypatch, usage_gate_module)

    plugin = type(
        '_UsageGateSweepConfinementPlugin',
        (),
        {
            'usage_gate_module': usage_gate_module,
            '_df_usage_gate_sweep_parent': _df_usage_gate_sweep_parent,
            'usage_gate_sweep_root': usage_gate_sweep_root,
            'real_probe_dir_sweep': real_probe_dir_sweep,
            'plant_dead_pid_dir': plant_dead_pid_dir,
            '_df_confine_usage_gate_sweep': confine,
        },
    )
    config.pluginmanager.register(plugin, _USAGE_GATE_SWEEP_PLUGIN)


# ---------------------------------------------------------------------------
# Synthetic fixture unit names (task 3799)
# ---------------------------------------------------------------------------

# The one prefix that makes a unit name a FIXTURE name.
#
# WHY A POSITIVE ALLOWLIST-BY-SHAPE, and not a denylist of the real installed
# unit names. A denylist needs its own drift pin against the installed fleet (or
# against the watchdog's WATCHED table) and goes stale SILENTLY the day an
# eighth project's orchestrator is added — at which point the guard reports
# all-clear on the newest and least-reviewed real unit. Nothing a future real
# project can be named will start with `orchestrator-fake`, so the allowlist
# needs no drift pin and cannot decay. It also keeps the rule readable at the
# call site: `assert_synthetic_units(units, where=...)` says what it wants,
# rather than what it happens to know about today.
#
# WHY THE NAMES STILL MATCH THE REAL `orchestrator-*.service` GLOB that
# `scripts/restart-all-orchestrators.sh` passes to `systemctl list-units`. A
# fixture name OUTSIDE that glob would make the harness less faithful, not
# safer: the fake would be answering a question the real binary never gets
# asked, and the very enumeration the tests exist to exercise would stop being
# modelled. Containment comes from the name not existing as an installed unit,
# not from it being unenumerable.
#
# Deliberately keeps the bare `orchestrator-fake.service` literal in
# tests/scripts/test_restart_all_orchestrators.py's UNIT_NAME legal — it
# predates this task and is the precedent the prefix was chosen around.
SYNTHETIC_UNIT_PREFIX = 'orchestrator-fake'


def synthetic_unit(stem: str) -> str:
    """Build the fixture unit name for *stem* (``'reify'`` → the fake reify unit).

    THE builder for every fake-``systemctl`` fixture in both test roots, so one
    vocabulary governs them instead of three ad-hoc conventions. Its output is
    always accepted by :func:`non_synthetic_unit_names` — a round-trip pinned in
    ``tests/scripts/test_fleet_dir_isolation.py``, because two symbols encoding
    one convention is exactly how a convention rots.

    *stem* names what the fixture is STANDING IN FOR (``synthetic_unit('reify')``
    for a test about the reify orchestrator), so the test still reads as being
    about that unit while the name it puts on ``PATH`` is inert.
    """
    return f'{SYNTHETIC_UNIT_PREFIX}-{stem}.service'


def non_synthetic_unit_names(units: Iterable[str]) -> list[str]:
    """Every entry of *units* that is NOT a synthetic fixture unit name.

    Order and duplicates are PRESERVED as given: the failure message names
    offenders in the caller's own order, so each one maps straight back to its
    argument position — which a deduping or sorting helper would break for the
    multi-unit fixtures (``running_units=[...]``) this exists to check.

    Empty in, empty out; a fixture with no units is not an error.
    """
    prefix = SYNTHETIC_UNIT_PREFIX
    return [unit for unit in units if not str(unit).startswith(prefix)]


def assert_synthetic_units(units: Iterable[str], *, where: str) -> None:
    """Fail loudly unless every entry of *units* is a synthetic fixture name.

    Called at each PATH-shimming construction point — the seam where a unit name
    is handed to a fake ``systemctl`` that a REAL script subprocess will resolve
    — so it covers fixtures nobody has written yet and is structurally incapable
    of touching a contract pin. (``tests/scripts/test_orchestrator_watchdog.py``
    contains ~40 REAL unit-name literals that assert against real production
    configuration; a guard that grepped test sources would false-positive on
    every one of them and could only be silenced by an exclusion list, which is
    itself the thing that rots.)

    WHEN THE NAME TRAVELS BY ENVIRONMENT rather than by argument, one call at the
    construction point does not cover the seam -- check the EFFECTIVE value
    immediately before the spawn as well.
    ``scripts/tests/test_restart_orchestrator.py::_run_script`` and its
    ``test_deploy_w11_lane_lifecycle.py`` twin do both: they hand
    ``restart-orchestrator.sh`` its target through ``ORCH_RESTART_UNIT`` and merge
    a caller-supplied ``env=`` LAST (so a per-test override wins), which makes the
    keyword and the environment two independent routes to the same subprocess.
    Only the second, post-merge check sees both; guarding the keyword alone ships
    the guard together with a documented way around it.

    *where* is the caller's own ``<file>::<factory>`` label. It is required and
    keyword-only because the message is read far from here: a bare "a real unit
    name was used" leaves the reader grepping five files for the seam that fired.

    ``pytest.fail`` (not ``assert``) raises ``Failed``, a BaseException, so a
    fixture's own ``except Exception`` cannot swallow it; ``pytrace=False``
    because the traceback into this module tells the reader nothing the message
    does not.
    """
    offenders = non_synthetic_unit_names(units)
    if not offenders:
        return
    listed = ', '.join(repr(offender) for offender in offenders)
    pytest.fail(
        f'{where} was handed REAL orchestrator unit name(s): {listed}.\n'
        'A fake-systemctl fixture shadows `systemctl` only for as long as its '
        'tmpdir sits on PATH. A poll loop that outlives the test — task 3798 '
        'measured orphans surviving 27.8 HOURS, well past pytest tmpdir GC — '
        'resolves /usr/bin/systemctl instead and issues a REAL restart of '
        'whatever unit name this fixture handed it.\n'
        f'Fix: build the name with df_pytest_isolation.synthetic_unit(...), e.g. '
        f'synthetic_unit(\'reify\') -> {synthetic_unit("reify")!r}. Every name it '
        f'produces starts with {SYNTHETIC_UNIT_PREFIX!r}, matches the real '
        "`orchestrator-*.service` glob the script enumerates with, and names no "
        'installed unit — so the worst case above becomes a no-op.\n'
        'If this name is a CONTRACT PIN rather than a fixture (asserting against '
        'real production configuration, as the watchdog WATCHED-table tests do), '
        'it does not belong at a PATH-shimming seam: assert it in-process against '
        'a monkeypatched subprocess.run instead.',
        pytrace=False,
    )


# ---------------------------------------------------------------------------
# Live-fleet isolation (task 3799)
# ---------------------------------------------------------------------------

_FLEET_DIR_ENV = 'ORCH_FLEET_DIR'

# The machine-global fleet-heartbeat directory.
#
# A MACHINE-GLOBAL, CROSS-PROJECT RENDEZVOUS DIRECTORY, not a dark-factory
# artifact. Measured 2026-08-07 and re-measured 2026-08-09: it holds live
# heartbeats for SEVEN different projects' orchestrators. It lives under
# dark-factory/data/ only because dark-factory is the fleet HOST. That is why
# the bash script's default is absolute while the deploy clock six lines below
# it is $REPO_DIR-relative — an asymmetry that looks like an oversight and is
# not, so scripts/restart-all-orchestrators.sh carries the rationale inline and
# tests/scripts/test_orchestrator_watchdog.py::
# test_fleet_dir_default_matches_across_tiers pins all four mirrors together.
#
# A LITERAL, not an import of drain_check.DEFAULT_FLEET_DIR or
# orchestrator.fleet_heartbeat.DEFAULT_FLEET_DIR: see the module docstring's
# import constraint (STDLIB + PYTEST ONLY — escalation's venv stubs `shared`),
# exactly as PROTECTED_DEPLOY_CLOCK_RELPATHS above is a literal for the same
# reason. The cross-tier pin is what keeps the four copies honest.
LIVE_FLEET_DIR = Path('/home/leo/src/dark-factory/data/fleet')

# What a heartbeat file is CALLED, both mid-write and after.
# `orchestrator.fleet_heartbeat.write_heartbeat` writes `<unit>.json.tmp` and
# then `os.replace`s it onto `<unit>.json`, so a writer killed between the two
# leaves ONLY the residue. Both spellings are evidence of the same leak; a
# tuple (not a bare `.json`) so `str.endswith` takes them in one call and the
# two rules are visibly one decision.
HEARTBEAT_SUFFIXES = ('.json', '.json.tmp')


def fleet_dir_redirect_violation_reason(
    value: str | None,
    basetemp: str | os.PathLike[str],
) -> str | None:
    """Explain why *value* is not an acceptable ``ORCH_FLEET_DIR`` redirect.

    ``None`` when the redirect is sound: a non-empty path, inside this run's
    *basetemp*, and neither the live fleet dir nor anything under it.

    THE RULE LIVES HERE, not in the tests, because EVERY test root must prove
    its own wiring and each therefore has its own copy of the test function.
    Two copies of a ~20-line assertion body drift — the first two already had, at
    birth, in the text of the basetemp message.  Each root keeps the one-line
    test (which is what proves ITS conftest wiring is real) and shares the
    comparison and the messages, exactly as ``scripts/tests/`` already reuses
    :func:`deploy_clock_snapshot` rather than re-implementing it.

    BOTH DIRECTIONS, since task 3951: this is the rule a READER's rootdir fails
    by (``scripts/restart-all-orchestrators.sh``'s ``${VAR:-…}`` default and
    ``drain_check``, which then decide the real fleet's drain state from other
    projects' live heartbeats) AND the rule a WRITER's fails by
    (``orchestrator.fleet_heartbeat.resolve_fleet_dir``, called from
    ``Harness._write_merge_heartbeat``, reads the same bare ``os.environ`` and
    falls back to the same default — so an orchestrator test driving the run
    loop OVERWRITES a live heartbeat).  The messages name both, because the
    rootdir that trips this rule is as likely to be a producer as a consumer.

    Ordered most-specific-first: a value pointing AT the live dir is reported as
    that, not as the generic "outside basetemp" it also happens to be.
    """
    if not value:
        return (
            f'{_FLEET_DIR_ENV} is {value!r}. Unset AND empty both fall through '
            "the script's ${VAR:-…} default — and fleet_heartbeat."
            'resolve_fleet_dir\'s — to the machine-global '
            f'{LIVE_FLEET_DIR}, so a test-spawned drain gate reads other '
            "projects' LIVE production heartbeats, and a test that drives the "
            'harness run loop OVERWRITES one. '
            'Fix: df_pytest_isolation._df_fleet_dir_redirect.'
        )

    resolved = Path(value).resolve()
    live = LIVE_FLEET_DIR.resolve()
    if resolved == live or resolved.is_relative_to(live):
        return (
            f'{_FLEET_DIR_ENV}={resolved} is the live fleet dir {live} (or '
            'inside it). That directory is a MACHINE-GLOBAL, CROSS-PROJECT '
            "rendezvous dir holding seven projects' live orchestrator "
            'heartbeats — read by scripts/drain_check.py and written by '
            'Harness._write_merge_heartbeat. '
            'Fix: df_pytest_isolation._df_fleet_dir_redirect.'
        )

    basetemp = Path(basetemp).resolve()
    if not resolved.is_relative_to(basetemp):
        return (
            f'{_FLEET_DIR_ENV}={resolved} is outside this run\'s basetemp '
            f'{basetemp}. The redirect must land in pytest tmp space, or the '
            'suite is reading or writing heartbeats somewhere that outlives it. '
            'Fix: df_pytest_isolation._df_fleet_dir_redirect.'
        )

    return None


def fleet_dir_redirect_target(
    existing_value: str | None,
    basetemp: str | os.PathLike[str],
) -> Path | None:
    """The already-sound ``ORCH_FLEET_DIR`` to ADOPT, or ``None`` to create one.

    Defined ON TOP of :func:`fleet_dir_redirect_violation_reason`: adopt
    *existing_value* exactly when that rule finds no violation in it. One rule,
    not two -- a second copy of the soundness test would drift, and adoption is
    the one place where accepting a value the tests reject would silently undo
    the whole defence.

    WHY ADOPTION EXISTS (task 4398): :func:`_df_fleet_dir_redirect` is
    session-scoped AND autouse, and a conftest that binds it by import gets
    its own copy. A session collecting two such roots runs BOTH instances; without adoption
    each unconditionally ``mktemp``s and overwrites the env var, so the root
    whose fixture ran first yields a path that no longer matches
    ``ORCH_FLEET_DIR`` and its per-root identity assertion fails. One basetemp
    per session, so "inside this run's basetemp" is well-defined for the check.

    A value from a PREVIOUS session is not adopted: it lands outside this run's
    basetemp, which the rule already refuses.
    """
    if not existing_value:
        return None
    if fleet_dir_redirect_violation_reason(existing_value, basetemp) is not None:
        return None
    return Path(existing_value)


@pytest.fixture(scope='session', autouse=True)
def _df_fleet_dir_redirect(tmp_path_factory: pytest.TempPathFactory):
    """Point ``ORCH_FLEET_DIR`` at a tmp dir for this whole session (task 3799).

    ``scripts/restart-all-orchestrators.sh``'s ``FLEET_DIR`` default and
    ``drain_check.DEFAULT_FLEET_DIR``
    both resolve their fleet dir from ``${ORCH_FLEET_DIR:-…}``, defaulting to
    :data:`LIVE_FLEET_DIR`.  With the var unset — its state in this environment
    before this fixture — a test-spawned drain gate READS five other projects'
    LIVE production heartbeats and decides the real fleet's drain state from
    them.  Nothing about that is visible in a green run.

    A conftest fixture rather than an extra assignment in each spawner, for the
    reason 3797's clock redirect spells out: the defect class is "a spawner that
    forgets the env var", so fixing today's spawners leaves the hole open for the
    next one.  Every spawner — present and future — inherits this for free
    because each builds its child env from ``dict(os.environ)``.  A per-test or
    per-call override still WINS, since every spawner applies its own ``env=``
    last (``scripts/tests/test_restart_all_orchestrators.py``'s ``_run_script``,
    ``tests/scripts/test_orchestrator_watchdog.py``'s ``_boundary_run_drain_script``).
    Do not weaken this fixture to make room for one.

    The directory is CREATED and left EMPTY.  That is the correct hermetic
    default, not a gap: ``drain_check`` classifies a missing heartbeat as
    ABSENT, which is the script's documented fail-toward-convergence branch, so
    a spawner that forgets to write its own heartbeats gets a defined, LOCAL
    answer instead of a reading taken from production.

    SESSION scope for the same two reasons its three sibling defences document —
    cost (an autouse function-scoped fixture runs once per test across ~90
    spawning files, times every xdist worker) and coverage (module-/session-scoped
    fixtures that spawn the script must be covered too, and that is where
    expensive subprocess setup tends to live).

    Restores the previous value EXACTLY on teardown, POPPING the key when it was
    absent rather than setting an empty string — an empty ``ORCH_FLEET_DIR`` is
    not "unset" to a ``${VAR:-…}`` default, so leaking one would fall straight
    through to the production path, i.e. be its own bug.

    IDEMPOTENT ACROSS TEST ROOTS (task 4398).  A conftest that binds this
    session-scoped fixture by import gets its own copy, so a session collecting
    two such roots runs both.  When :func:`fleet_dir_redirect_target` says the value already set is
    sound for this run, this instance ADOPTS it and touches neither ``mktemp``
    nor ``os.environ`` — otherwise the second instance to run would overwrite the
    env var out from under the first, leaving the first yielding a path the var
    no longer holds (which is exactly the failure 4398 reported), and its
    teardown would then pop a value the owning instance still needs.

    Adoption is NOT the weakening the paragraph above warns against, and the
    distinction is precise: it is gated on the value already satisfying the very
    rule every one of these tests asserts, so it can never accept something
    :func:`fleet_dir_redirect_violation_reason` would reject.  All three
    properties survive it — hermeticity (the adopted value is inside this run's
    basetemp and is not the live dir), the per-root PROOF (each root's test still
    takes this fixture BY NAME, so deleting a conftest's arm call still fails
    collection), and per-call ``env=`` overrides still winning.

    WHAT THE RULE CHECKS IS THE PATH, NOT THE FILESYSTEM, so the adopting branch
    re-establishes the "directory is CREATED" contract itself with an idempotent
    ``mkdir`` (task 4890 amendment) rather than trusting that whoever set the
    variable had already made the directory.  A second soundness test here would
    drift from :func:`fleet_dir_redirect_violation_reason`; simply making the
    directory cannot, and is a no-op in the ordinary case where the owning
    instance ``mktemp``'d it.

    NOT gated on an ownership flag, deliberately.  The failure such a flag would
    guard — some unrelated code leaving a basetemp-internal value behind for this
    to inherit — needs that value to be present when this SESSION-scoped fixture
    first runs, i.e. set by another root's instance of this very fixture, which
    is the case adoption exists for.  A module-global flag would add mutable
    process state whose own correctness then needs pinning, in exchange for
    refusing a value that already satisfies the shared rule.  The branch is
    instead proven end-to-end, in a real two-root session, by
    ``tests/scripts/test_fleet_dir_isolation.py::TestTheAdoptBranchHoldsInARealSession``.
    """
    saved = os.environ.get(_FLEET_DIR_ENV)
    adopted = fleet_dir_redirect_target(saved, tmp_path_factory.getbasetemp())
    if adopted is not None:
        # Another root's instance already established a sound redirect for this
        # session. Yield IT and touch os.environ NOT AT ALL: creating a second
        # dir here would overwrite the env var out from under the instance that
        # owns it, and popping it on teardown would strip a value that instance
        # still needs.
        #
        # The one thing this branch does do is make the directory, because
        # fleet_dir_redirect_target rules on the PATH and cannot know whether it
        # exists -- see the docstring. Idempotent, and a no-op for the owning
        # instance's mktemp'd dir.
        adopted.mkdir(parents=True, exist_ok=True)
        yield adopted
        return

    fleet_dir = tmp_path_factory.mktemp('fleet-dir')
    os.environ[_FLEET_DIR_ENV] = str(fleet_dir)
    try:
        yield fleet_dir
    finally:
        if saved is None:
            os.environ.pop(_FLEET_DIR_ENV, None)
        else:
            os.environ[_FLEET_DIR_ENV] = saved


def synthetic_heartbeats_in(fleet_dir: str | os.PathLike[str]) -> list[str]:
    """Names of the SYNTHETIC-unit heartbeat files sitting in *fleet_dir*.

    Only ``<SYNTHETIC_UNIT_PREFIX>*.json`` — a real unit's heartbeat is IGNORED.
    That is the property that makes the guard immune to genuine production
    churn: the live fleet dir is rewritten by the running orchestrators roughly
    every ~30s, so anything keyed on "did it change" fires constantly, while
    nothing in production can produce an ``orchestrator-fake*`` name.

    ``.json.tmp`` COUNTS TOO.  ``orchestrator.fleet_heartbeat.write_heartbeat``
    is a write-then-``os.replace`` atomic writer whose intermediate file is
    ``<unit>.json.tmp``, so a test-spawned writer killed between the two — the
    orphan/timeout scenario task 3798 established as this family's hazard model
    — leaves the residue and never the final name.  That residue is just as
    attributable and just as much operator debris; reporting all-clear on it
    would blind the guard to precisely the interrupted-writer case.

    NEVER RAISES.  A missing directory, an unreadable one, a path that is not a
    directory at all — every one of them is an empty result.  This runs in
    SESSION TEARDOWN, where an exception would mask whatever the run was
    actually reporting.

    SORTED, so the failure message is stable across filesystems (readdir order
    is not guaranteed) and diffable between runs.
    """
    try:
        entries = list(Path(fleet_dir).iterdir())
    except OSError:
        return []
    return sorted(
        entry.name
        for entry in entries
        if entry.name.startswith(SYNTHETIC_UNIT_PREFIX)
        and entry.name.endswith(HEARTBEAT_SUFFIXES)
    )


def leaked_fleet_heartbeat_reason(names: list[str]) -> str | None:
    """Explain which synthetic heartbeats leaked into the live fleet dir.

    ``None`` when *names* is empty.  Otherwise names every offending file, the
    absolute directory, the mechanism and the remedy SYMBOL — the actionable
    message convention :func:`deploy_clock_violation_reason` and
    :func:`leaked_drain_process_reason` established, so triage is not a second
    investigation.
    """
    if not names:
        return None
    listed = '\n'.join(f'  {name}' for name in names)
    return (
        f'this test run LEAKED {len(names)} synthetic heartbeat(s) into the LIVE '
        f'fleet directory {LIVE_FLEET_DIR} (task 3799):\n'
        f'{listed}\n'
        f'Those names start with {SYNTHETIC_UNIT_PREFIX!r}, so they are provably '
        'test fixtures — no production orchestrator can produce one.\n'
        'Mechanism: a spawner let ORCH_FLEET_DIR fall through to the '
        "machine-global default in restart-all-orchestrators.sh's FLEET_DIR / "
        'drain_check.DEFAULT_FLEET_DIR, so its heartbeat write (or the drain '
        'gate it drove) landed in the CROSS-PROJECT rendezvous directory that '
        'seven projects\' '
        'orchestrators use to decide the real fleet\'s drain state.\n'
        'Fix: let df_pytest_isolation._df_fleet_dir_redirect cover the spawner '
        '(arm it from that rootdir\'s conftest with arm_fleet_dir_isolation), or '
        'set ORCH_FLEET_DIR explicitly '
        'in the call\'s own env=, which is applied after the os.environ copy.\n'
        'DETECT-ONLY: these files have NOT been deleted. Remove them by hand '
        'once you have attributed them — and check the other direction too, '
        'since a leaked heartbeat can also make a REAL drain gate read a '
        'fixture\'s idea of merge state.'
    )


@pytest.fixture(scope='session', autouse=True)
def _df_no_synthetic_heartbeats_in_live_fleet():
    """Fail the run if a synthetic heartbeat appeared in the LIVE fleet dir.

    WHY THIS SHAPE AND NOT "the real data/fleet is untouched (content+mtime)",
    which is what the task literally proposed.  MEASURED 2026-08-09, two
    independent readings ~5 minutes apart (mtimes 19:43:46-19:44:05, then
    19:48:16-19:48:23): SIX of the seven live unit heartbeat files moved between
    them, because the running orchestrators rewrite their heartbeat roughly every
    30s (``orchestrator.harness``'s ``write_heartbeat`` call).  An untouched-content
    guard would therefore fail on essentially every run in every checkout, and
    its failures would be indistinguishable from a real leak — a false-positive
    generator, strictly worse than no guard, and the same "green and useless"
    failure mode this defence family exists to avoid.  Keyed on the SYNTHETIC
    name it is deterministic instead, cannot fire on genuine production churn,
    and is strictly more specific about the defect.  It is also only POSSIBLE
    because task 3799's rename made fixture unit names self-identifying: that is
    the substantive reason those two halves are one task.

    Snapshots before the session and re-reads at teardown, failing only on a NEW
    name — a synthetic file that was ALREADY there is someone else's leak (or an
    earlier run's, not yet cleaned up), and reporting it here would send this
    run's reader after evidence that predates them.

    DETECT-ONLY — it names the file and does NOT delete it, diverging from its
    sibling :func:`_df_no_leaked_drain_processes`, which reaps what it reports.
    That guard can safely reap because its per-session ``DF_PYTEST_LEAK_TAG``
    proves a match belongs to THIS session.  A FILENAME carries no such token.
    ``data/fleet/`` is machine-global and cross-project, and
    ``merge_verify_breadth: "full"`` means several worktrees run this suite
    concurrently, so a deleting guard could remove a CONCURRENT session's
    evidence — destroying exactly the artifact an operator needs to attribute the
    leak.  Same stance, and the same reasoning about acting on machine-operated
    state, as :func:`_df_deploy_clocks_unwritten`.

    Pure-helpers-plus-thin-fixture split and SESSION scope for the same
    cost/coverage reasons as its three siblings.  A failure raised in teardown
    surfaces as a run-level ERROR with a non-zero exit even when every test
    passed.  That is the intended loudness: the damage is to machine-global
    production state, not to any one test's result.
    """
    before = set(synthetic_heartbeats_in(LIVE_FLEET_DIR))
    try:
        yield
    finally:
        new = [
            name
            for name in synthetic_heartbeats_in(LIVE_FLEET_DIR)
            if name not in before
        ]
        reason = leaked_fleet_heartbeat_reason(new)
        if reason is not None:
            pytest.fail(reason, pytrace=False)


# ---------------------------------------------------------------------------
# Ambient git redirection (incident 2026-08-31)
# ---------------------------------------------------------------------------

# The vars that retarget git WITHOUT walking anywhere. Deliberately NARROW:
# only names that change WHICH repository (or which config) a command acts on.
# GIT_CONFIG_PARAMETERS is git's own `-c` propagation channel, read at
# command-line precedence (it can inject a core.hooksPath). Identity vars
# (GIT_AUTHOR_*, GIT_COMMITTER_*) are left alone -- they change what a commit
# says, never where it lands, and tests legitimately set them for determinism.
#
# GIT_CEILING_DIRECTORIES is NOT here and must never be: it is the first
# defence's own mechanism (:func:`_df_git_ceiling_at_basetemp`), so scrubbing it
# would disarm the guard above this one.
_GIT_REDIRECT_ENV = (
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_INDEX_FILE',
    'GIT_COMMON_DIR',
    'GIT_OBJECT_DIRECTORY',
    'GIT_ALTERNATE_OBJECT_DIRECTORIES',
    'GIT_NAMESPACE',
    'GIT_CONFIG_GLOBAL',
    'GIT_CONFIG_SYSTEM',
    'GIT_CONFIG_COUNT',
    'GIT_CONFIG_PARAMETERS',
)

# GIT_CONFIG_COUNT's pairs are an INDEXED family (GIT_CONFIG_KEY_0/VALUE_0, ...),
# so they cannot be enumerated by name. (`git -c` itself propagates through
# GIT_CONFIG_PARAMETERS above, not through this family.)
_GIT_REDIRECT_ENV_PREFIXES = ('GIT_CONFIG_KEY_', 'GIT_CONFIG_VALUE_')


def git_redirect_env(env: Iterable[str]) -> list[str]:
    """The names in *env* that would retarget git away from the path it is given.

    Pure and total over the key set, so the fixture below and any harness
    building a subprocess env can share one definition of "redirecting" instead
    of maintaining two lists that drift.
    """
    return sorted(
        key for key in env
        if key in _GIT_REDIRECT_ENV
        or key.startswith(_GIT_REDIRECT_ENV_PREFIXES)
    )


@pytest.fixture(autouse=True)
def _df_git_env_hermetic():
    """FIFTH DEFENCE — a leaked ``GIT_DIR`` can never redirect a test's git.

    Incident 2026-08-31.  ``git -C <path>`` READS as "act on <path>", but ``-C``
    only changes directory: ``GIT_DIR`` and its siblings SKIP repository
    discovery outright, so a single ambient ``GIT_DIR`` silently redirects every
    such call into whatever repository it names, with the ``-C`` argument inert.
    139 test files in this repo run ``git config user.*`` / ``git commit``
    against a ``tmp_path`` repo they created; under a leaked ``GIT_DIR`` all 139
    write to the leaked repository instead.  Measured outcome in the live
    checkout: placeholder content committed onto ``main``, and ``[user] name=Test
    email=test@example.com`` plus ``commit.gpgsign = false`` written into the real
    ``.git/config`` -- the literal values from one harness's tmp-pinned fixture.

    WHY THE FIRST DEFENCE DOES NOT COVER THIS, since the two look alike and one
    is directly above the other.  ``GIT_CEILING_DIRECTORIES`` bounds the upward
    WALK of repository discovery.  An explicit ``GIT_DIR`` never walks, so the
    ceiling is not weakened by the leak -- it is bypassed entirely.  Verified
    against real git before this fixture was written: with the ceiling armed at
    the basetemp AND ``GIT_DIR`` set, ``git -C <under-basetemp> config
    user.email`` still wrote to the ``GIT_DIR`` repo.  The two defences cover
    disjoint halves of "git acted on a repo the caller did not name", and
    neither subsumes the other.

    FUNCTION scope, diverging from all four siblings, and the divergence is the
    whole point.  Their hazard is ambient state present when the session STARTS,
    which a session-scoped fixture fixes once.  This one's hazard is a leak
    introduced MID-SESSION -- task 4966 measured it as a 1-in-3 flake that is
    green standalone and green when its own file runs alone, i.e. produced by an
    earlier test in the same process mutating ``os.environ`` and not restoring
    it.  A session-scoped scrub would run before that leaker and close nothing.
    The cost objection those siblings answer does not apply: this is a handful of
    dict lookups with no subprocess and no filesystem access.

    Restores the pre-test value EXACTLY on teardown, including restoring absence
    by deleting the key.  That keeps the fixture a shield rather than a cleaner:
    a test that deliberately sets ``GIT_DIR`` for its own subprocess still sees
    it, and a leak is contained to the test that produced it instead of being
    silently repaired (which would hide the leaker from task 4966's hunt).
    """
    saved = {key: os.environ[key] for key in git_redirect_env(os.environ)}
    for key in saved:
        del os.environ[key]
    try:
        yield
    finally:
        for key in git_redirect_env(os.environ):
            del os.environ[key]
        os.environ.update(saved)


# ---------------------------------------------------------------------------
# Ambient claude-binary override
# ---------------------------------------------------------------------------

CLAUDE_BINARY_ENV = 'CLAUDE_BINARY'


@pytest.fixture(autouse=True)
def _df_claude_binary_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """SIXTH DEFENCE — an ambient ``CLAUDE_BINARY`` never reaches a test body.

    ``shared.cli_invoke::claude_binary_spec`` reads it ahead of PATH, so a test
    that hides or fakes ``claude`` by editing PATH can still be routed to the
    real CLI, and verify inherits the orchestrator's environment. FUNCTION
    scoped like :func:`_df_git_env_hermetic`, because a leak can arrive
    mid-session. ``monkeypatch`` restores the pre-test value, and a test may
    still set the variable deliberately.
    """
    monkeypatch.delenv(CLAUDE_BINARY_ENV, raising=False)


# ---------------------------------------------------------------------------
# Mock-derived stray directories (task 5145)
# ---------------------------------------------------------------------------


def _public_mock_classes() -> tuple[type, ...]:
    public = (getattr(unittest.mock, name) for name in unittest.mock.__all__)
    return tuple(sorted(
        (c for c in public if isinstance(c, type) and issubclass(c, unittest.mock.NonCallableMock)),
        key=lambda cls: cls.__name__,
    ))


# Every one's repr, and so str(), is '<ClassName ...>': the FILE shape a mock
# passed to sqlite3.connect(str(...)) leaves, PathLike or not.
STDLIB_MOCK_CLASSES = _public_mock_classes()


def mock_fspath_root_names(classes: Iterable[type]) -> tuple[str, ...]:
    """The sorted leading ``os.fspath()`` components of the PathLike mocks in *classes*.

    A class whose instances are not PathLike contributes nothing.  Raises
    ValueError for a component that is not a plain class name, because the
    guard rmtree's ``cwd / name`` and a ``..`` or ``/`` would reach past the CWD.
    """
    names = set()
    for cls in classes:
        try:
            fspath = os.fspath(cls())
        except TypeError:
            continue
        name = next(iter(Path(fspath).parts), '')
        if not name.isidentifier():
            raise ValueError(
                f'os.fspath({cls.__qualname__}()) is {fspath!r}, whose leading '
                f'component {name!r} is not a class name; the stray-dir guard '
                'would rmtree outside the CWD with it.'
            )
        names.add(name)
    return tuple(sorted(names))


# Every MagicMixin-based mock's os.fspath() is '<its own class name>/<mock
# name>/<id>'. DERIVED from the public stdlib classes, so a Python release that
# adds one is covered with no edit; on 3.13 that is AsyncMock, MagicMock,
# NonCallableMagicMock and ThreadingMock. AsyncMock is NOT a MagicMock subclass:
# it shares MagicMixin, which is why a MagicMock-only list missed it.
MOCK_FSPATH_ROOT_NAMES = mock_fspath_root_names(STDLIB_MOCK_CLASSES)


def mock_derived_stray_dirs(cwd: Path) -> list[Path]:
    """The mock-derived directory trees directly under *cwd*, in name order."""
    return [cwd / name for name in MOCK_FSPATH_ROOT_NAMES if (cwd / name).is_dir()]


def mock_derived_stray_dir_reason(nodeid: str, strays: list[Path]) -> str | None:
    """The failure message for *strays* left by test *nodeid*, or None when clean."""
    if not strays:
        return None
    left = ', '.join(map(str, strays))
    classes = ', '.join(MOCK_FSPATH_ROOT_NAMES)
    return (
        f'{nodeid} left mock-derived directories: {left}. '
        f"unittest.mock's {classes} are valid "
        "os.PathLike[str] whose os.fspath() is repr-derived "
        "('<ClassName>/<mock name>/<id>'), so passing one where real code calls "
        'Path(...).mkdir() creates a real tree under the CWD. Give the mock a '
        'genuine path (e.g. `git_ops.project_root = tmp_path`) instead of letting '
        'the attribute auto-spec into a child mock. The stray tree has been '
        'removed so following tests are unaffected.'
    )


@pytest.fixture(autouse=True)
def _df_no_mock_derived_stray_dirs(request):
    """EIGHTH DEFENCE — a mock can never leave a mock-derived directory tree in the CWD.

    Production code that coerces a mock with ``Path()`` and creates directories
    materialises its repr-derived fspath for real; tasks 3223 (``MagicMock/``)
    and 4592 (``AsyncMock/``) each landed such a tree in a commit.

    FUNCTION scope, like ``_df_git_env_hermetic``.  The CWD and the trees already
    in it are captured at SETUP: a test that chdir's without restoring cannot
    hide its tree, and only a tree that APPEARED during the test is blamed and
    removed.  So a tree left before the session is never pinned on a test (nor
    seen until removed by hand; ``.gitignore`` contains it).  Every xdist worker
    shares one CWD, so the named test is the one whose teardown first saw the
    tree: usually, not always, the leaker.  Removing it keeps one polluter from
    failing every later test.

    Deliberately NOT matched: the ``<ClassName ...>`` repr FILE shape.
    ``.gitignore`` contains it everywhere, and in the orchestrator suite
    ``orchestrator/tests/conftest.py::_no_mock_repr_stray_entries`` fails a
    test that leaves one.
    """
    cwd = Path.cwd()
    present_at_setup = set(mock_derived_stray_dirs(cwd))
    yield
    strays = [d for d in mock_derived_stray_dirs(cwd) if d not in present_at_setup]
    for stray in strays:
        shutil.rmtree(stray, ignore_errors=True)
    reason = mock_derived_stray_dir_reason(request.node.nodeid, strays)
    if reason is not None:
        pytest.fail(reason, pytrace=False)
