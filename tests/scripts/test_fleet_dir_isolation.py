"""Guard tests: a test run can never reach the LIVE fleet directory (task 3799).

Two coupled defects, both of the same class as the three defences this repo
already carries in ``df_pytest_isolation``:

DEFECT A — the fake-``systemctl`` harnesses hand REAL unit names to a REAL
restart script.  Five pytest files shim a fake ``systemctl`` onto ``PATH`` and
drive ``scripts/restart-all-orchestrators.sh`` (or its per-unit sibling)
through it.  Three of them passed genuinely installed unit names —
``orchestrator-reify.service`` and ``orchestrator-dark-factory.service``, the
unit this whole factory runs on.  The fake shadows ``systemctl`` only for as
long as its tmpdir lives on ``PATH``: task 3798 measured poll loops that
outlived their test by 27.8 HOURS, well past pytest's tmpdir GC, at which point
``systemctl`` resolves to ``/usr/bin/systemctl`` and the orphan issues a REAL
restart of whatever unit name the fixture handed it.  A SYNTHETIC name makes
that worst case a no-op against a unit that does not exist.

DEFECT B — ``ORCH_FLEET_DIR`` was unset for the whole suite, so
``scripts/restart-all-orchestrators.sh``'s ``FLEET_DIR`` default and
``drain_check.DEFAULT_FLEET_DIR``
both fell through to their machine-global default,
``/home/leo/src/dark-factory/data/fleet``.  That directory is a CROSS-PROJECT
rendezvous dir — measured 2026-08-07 and re-measured 2026-08-09 holding live
heartbeats for seven different projects' orchestrators — so a test-spawned
drain gate read five other projects' live production heartbeats and decided the
real fleet's drain state from them.

This module covers the suite-wide, opt-out-impossible layer in the root
``df_pytest_isolation`` module — the one that catches the next spawner that
forgets:

* the shared synthetic-unit vocabulary (``synthetic_unit`` /
  ``non_synthetic_unit_names`` / ``assert_synthetic_units``), which is what
  makes a leaked fixture heartbeat SELF-IDENTIFYING;
* a session-scoped autouse fixture redirecting ``ORCH_FLEET_DIR`` away from the
  live checkout, and the shared rule it is judged by
  (``fleet_dir_redirect_violation_reason``);
* the pure helpers behind the live-fleet leak guard (``synthetic_heartbeats_in``
  / ``leaked_fleet_heartbeat_reason``), directly testable without a nested
  pytest run;
* that BOTH fixtures are actually armed in the process running this file —
  defined, shaped session/autouse, and registered by a conftest's arm call — since
  every pure-helper test above stays green against a dead defence; and
* what a violation DOES to a run, through a real nested pytest session: the
  process exits non-zero even though every one of its tests passed.

Shaped like ``test_deploy_clock_isolation.py``, ``test_drain_process_leak_isolation.py``
and ``test_basetemp_git_isolation.py`` — the modules covering this repo's other
three suite-wide isolation defences — so the four read as one family.

NOTHING here writes to, or asserts the content of, the real
``LIVE_FLEET_DIR``.  A test that touched it would BE the defect under guard.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from nested_pytest_session import arming_conftest, run_nested_pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

import df_pytest_isolation
from df_pytest_child_env import workspace_child_env
from df_pytest_isolation import (
    LIVE_FLEET_DIR,
    SYNTHETIC_UNIT_PREFIX,
    assert_synthetic_units,
    fixture_marker,
    fleet_dir_redirect_target,
    fleet_dir_redirect_violation_reason,
    leaked_fleet_heartbeat_reason,
    non_synthetic_unit_names,
    synthetic_heartbeats_in,
    synthetic_unit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# NOT `from df_pytest_isolation import _df_...`. Importing a FIXTURE into a test
# module binds it as a module-scoped fixture that SHADOWS the conftest's — which
# would make the liveness tests below resolve their own import and pass even with
# the conftest wiring removed, i.e. exactly the dead defence they exist to
# detect. Reach them through the module instead.
_REDIRECT_NAME = '_df_fleet_dir_redirect'
_GUARD_NAME = '_df_no_synthetic_heartbeats_in_live_fleet'

_FLEET_DIR_ENV = 'ORCH_FLEET_DIR'


class TestSyntheticUnit:
    """The builder every fake-systemctl fixture takes its unit names from."""

    def test_it_builds_a_fake_prefixed_service_name(self) -> None:
        """The one spelling the whole family shares, pinned literally."""
        assert synthetic_unit('reify') == 'orchestrator-fake-reify.service'

    def test_what_it_builds_is_accepted_by_the_checker(self) -> None:
        """Round-trip: the builder and the rule cannot drift apart.

        Two symbols encoding one convention is exactly how a convention rots —
        a later tightening of the rule (say, requiring a different separator)
        would otherwise leave every existing call site silently illegal.
        """
        for stem in ('reify', 'alpha', 'bravo', 'dark-factory'):
            assert non_synthetic_unit_names([synthetic_unit(stem)]) == []

    def test_it_still_matches_the_real_list_units_glob(self) -> None:
        """A fixture name must still be one the REAL enumeration could produce.

        ``restart-all-orchestrators.sh`` enumerates via
        ``systemctl list-units 'orchestrator-*.service'``.  A fixture name
        outside that glob would make the harness LESS faithful, not safer — the
        fake would be answering questions the real binary never gets asked.
        """
        name = synthetic_unit('reify')
        assert name.startswith('orchestrator-')
        assert name.endswith('.service')


class TestNonSyntheticUnitNames:
    """Which names the rule rejects, and which it must keep legal."""

    def test_it_reports_a_real_reify_unit(self) -> None:
        """``orchestrator-reify.service`` is INSTALLED on this box."""
        assert non_synthetic_unit_names(['orchestrator-reify.service']) == [
            'orchestrator-reify.service',
        ]

    def test_it_reports_the_real_dark_factory_unit(self) -> None:
        """``orchestrator-dark-factory.service`` runs this entire factory."""
        assert non_synthetic_unit_names(['orchestrator-dark-factory.service']) == [
            'orchestrator-dark-factory.service',
        ]

    def test_the_bare_fake_literal_stays_legal(self) -> None:
        """``orchestrator-fake.service`` — with NO hyphenated stem — is already
        in use as ``tests/scripts/test_restart_all_orchestrators.py``'s
        ``UNIT_NAME`` and the prefix rule is chosen specifically to keep it
        legal.

        Pinned explicitly so a later "tighten it to require a hyphen" cannot
        silently invalidate the one good literal that predates this task.
        """
        assert non_synthetic_unit_names([
            'orchestrator-fake.service',
            'orchestrator-fake-alpha.service',
        ]) == []

    def test_empty_input_is_empty_output(self) -> None:
        """The no-fixtures case is not an error."""
        assert non_synthetic_unit_names([]) == []

    def test_order_and_duplicates_are_preserved(self) -> None:
        """Reported in the CALLER's own order, duplicates intact.

        The message names offenders in the order the caller listed them, so a
        reader can map each one straight back to its argument position — and a
        deduping/sorting helper would break that mapping for the multi-unit
        fixtures (``running_units=[...]``) this exists to check.
        """
        units = [
            'orchestrator-reify.service',
            synthetic_unit('alpha'),
            'orchestrator-dark-factory.service',
            'orchestrator-reify.service',
        ]
        assert non_synthetic_unit_names(units) == [
            'orchestrator-reify.service',
            'orchestrator-dark-factory.service',
            'orchestrator-reify.service',
        ]

    def test_the_prefix_is_the_rule(self) -> None:
        """The exported constant IS what the rule tests, not a parallel copy."""
        assert SYNTHETIC_UNIT_PREFIX == 'orchestrator-fake'
        assert non_synthetic_unit_names([SYNTHETIC_UNIT_PREFIX]) == []


class TestAssertSyntheticUnits:
    """The seam check the fake-systemctl factories call."""

    def test_it_is_a_no_op_for_synthetic_names(self) -> None:
        """The ordinary path costs the caller nothing and returns None."""
        assert assert_synthetic_units(
            [synthetic_unit('alpha'), 'orchestrator-fake.service'],
            where='tests::factory',
        ) is None

    def test_empty_input_is_a_no_op(self) -> None:
        assert assert_synthetic_units([], where='tests::factory') is None

    def test_a_real_name_fails_loudly(self) -> None:
        """``pytest.fail`` raises ``Failed`` (a BaseException), NOT an
        AssertionError — so a production ``except Exception`` in the code under
        test cannot swallow it, and so ``-p no:cacheprovider``-style rewriting
        is irrelevant.  Asserted as such, not via ``pytest.raises(AssertionError)``.
        """
        with pytest.raises(pytest.fail.Exception) as excinfo:
            assert_synthetic_units(
                ['orchestrator-reify.service'],
                where='scripts/tests/test_restart_all_orchestrators.py::_make_fake_systemctl',
            )
        message = str(excinfo.value)
        # Both assertions are on DATA THE CALLER PASSED IN, so they pin real
        # message-construction behaviour.  A prose pin (the remedy symbol, the
        # word "systemctl") would instead freeze wording: it can be satisfied
        # by a useless message and broken by a purely cosmetic rewrite.  If the
        # message's quality matters, fix the text once in df_pytest_isolation.
        # (a) the offending literal
        assert 'orchestrator-reify.service' in message
        # (b) the caller's own `where` label
        assert (
            'scripts/tests/test_restart_all_orchestrators.py::_make_fake_systemctl'
            in message
        )

    def test_it_names_every_offender(self) -> None:
        """All of them, in caller order — fixing one at a time is a rerun each."""
        with pytest.raises(pytest.fail.Exception) as excinfo:
            assert_synthetic_units(
                [
                    'orchestrator-reify.service',
                    synthetic_unit('alpha'),
                    'orchestrator-dark-factory.service',
                ],
                where='tests::factory',
            )
        message = str(excinfo.value)
        assert 'orchestrator-reify.service' in message
        assert 'orchestrator-dark-factory.service' in message
        assert message.index('orchestrator-reify.service') < message.index(
            'orchestrator-dark-factory.service',
        )


def test_df_pytest_isolation_stays_stdlib_and_pytest_only() -> None:
    """The import constraint the module docstring states, pinned.

    Every subproject conftest imports ``df_pytest_isolation`` and must be able
    to, from inside its own venv — escalation's lacks aiosqlite and stubs
    ``shared`` in ``sys.modules``.  An import of ``drain_check`` or
    ``orchestrator.fleet_heartbeat`` here would break collection for a whole
    subproject, loudly but far from the edit that caused it.

    BEHAVIOURAL, not textual.  This deliberately imports the module in a clean
    interpreter and inspects ``sys.modules`` rather than scanning the source
    for forbidden substrings.  The substring form was tried and removed: it let
    ``from orchestrator.fleet_heartbeat import DEFAULT_FLEET_DIR`` — the single
    most likely real regression, and the exact line the comments here forbid —
    through untouched, while false-positiving on PROSE (the comment at the
    FLEET_DIR literal reads "not an import of drain_check…" and passed only by
    the accident of the word "of").  Asking sys.modules catches every spelling,
    cannot be broken by rewording a comment, and cannot confuse a docstring
    mention for a real import.

    That the shared vocabulary is REACHABLE from this root needs no test of its
    own: the module-scope ``from df_pytest_isolation import (...)`` above is the
    reachability proof, and it is load-bearing — drop a symbol and this file
    dies at COLLECTION, before any assertion could run.  A ``hasattr`` loop over
    the same names lived here until it was found to be unfailable, and only
    pinned spelling a rename would have to edit twice.

    An ALLOWLIST, not a denylist of the three first-party roots this task
    happened to care about.  The constraint is "the stdlib and pytest", so a
    regression that added ``import yaml`` or ``import psutil`` is the same defect
    and would break collection in the same venvs — a denylist would have waved
    both through.  The baseline is captured AFTER ``import pytest``, which makes
    "and whatever pytest itself needs" (``pluggy``, ``iniconfig``, …) fall out of
    the measurement instead of having to be enumerated and maintained here.
    """
    probe = '\n'.join((
        'import sys',
        # Baseline AFTER importing the one permitted third-party dep, so its own
        # transitive imports are covered without naming them.
        'import pytest',
        'allowed = {m.split(".")[0] for m in sys.modules}',
        'allowed |= set(sys.stdlib_module_names) | {"df_pytest_isolation"}',
        'import df_pytest_isolation',
        'leaked = sorted({m.split(".")[0] for m in sys.modules} - allowed)',
        'if leaked:',
        '    sys.exit("df_pytest_isolation pulled in: " + ", ".join(leaked))',
    ))
    # cwd=REPO_ROOT so the bare `import df_pytest_isolation` resolves: the
    # module sits at the repo root, and `python -c` puts cwd on sys.path.
    result = subprocess.run(
        [sys.executable, '-c', probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=workspace_child_env(),
    )
    assert result.returncode == 0, (
        f'df_pytest_isolation must import with nothing but the stdlib and '
        f'pytest, so every subproject venv can import it.\n'
        f'exit={result.returncode}\nstdout={result.stdout}\n'
        f'stderr={result.stderr}'
    )


def test_fleet_dir_is_redirected_away_from_the_live_checkout(
    _df_fleet_dir_redirect: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """``ORCH_FLEET_DIR`` must point somewhere hermetic for the WHOLE session.

    THE CONSEQUENCE of it being unset, which is what this pins and why the
    assertion messages say it out loud: ``restart-all-orchestrators.sh``'s
    ``FLEET_DIR`` default and ``drain_check.DEFAULT_FLEET_DIR``
    both resolve their fleet dir from ``${ORCH_FLEET_DIR:-…}``,
    so an unset (or EMPTY — ``${VAR:-…}`` treats those identically) value falls
    through to the machine-global ``/home/leo/src/dark-factory/data/fleet``.  A
    test-spawned drain gate then reads five other projects' LIVE production
    heartbeats and decides the real fleet's drain state from them.

    Takes the redirect from the fixture BY NAME rather than reading
    ``os.environ`` bare: deleting the fixture then fails collection with a
    message naming ``_df_fleet_dir_redirect``, instead of this test quietly
    passing off some other suite's leftover env var or failing with a bare
    KeyError that names nothing.

    This is the ``tests/`` root's own proof.  ``scripts/tests/`` has its own copy
    (``test_restart_all_orchestrators.py``), because the two roots are wired
    separately and a green test in one says nothing about the other.  Only the
    WIRING differs between the two copies, so only the wiring is duplicated: the
    comparison and its messages live once, in
    ``df_pytest_isolation.fleet_dir_redirect_violation_reason``, whose own cases
    are unit-tested below.  Two copies of the assertion body had already drifted
    in message text before they were a day old.
    """
    value = os.environ.get(_FLEET_DIR_ENV)
    reason = fleet_dir_redirect_violation_reason(
        value, tmp_path_factory.getbasetemp(),
    )
    assert reason is None, reason

    # The fixture's yielded value IS the redirect, not a parallel path. This is
    # the part that is genuinely per-root: it proves THIS rootdir's conftest
    # bound a LIVE instance of the fixture -- which then either ESTABLISHED the
    # value checked above or ADOPTED one another root's instance had already
    # established (df_pytest_isolation.fleet_dir_redirect_target, task 4890).
    # The two are indistinguishable from here, deliberately: what this pins is
    # that the yielded path and the env var AGREE, which is exactly what
    # stopped holding in a two-root session before adoption existed.
    assert Path(_df_fleet_dir_redirect).resolve() == Path(value or '').resolve()


class TestFleetDirRedirectViolationReason:
    """The shared rule behind both roots' one-line redirect tests."""

    def test_a_redirect_inside_basetemp_is_clean(self, tmp_path: Path) -> None:
        assert fleet_dir_redirect_violation_reason(
            str(tmp_path / 'fleet-dir0'), tmp_path,
        ) is None

    def test_an_unset_redirect_is_a_violation(self, tmp_path: Path) -> None:
        """``None`` is the state this environment was in before task 3799."""
        reason = fleet_dir_redirect_violation_reason(None, tmp_path)
        assert reason is not None
        assert str(LIVE_FLEET_DIR) in reason

    def test_an_empty_redirect_is_a_violation(self, tmp_path: Path) -> None:
        """``${VAR:-…}`` treats empty and unset IDENTICALLY, so this must too —
        an empty value falls through to the machine-global default just as an
        absent one does.
        """
        reason = fleet_dir_redirect_violation_reason('', tmp_path)
        assert reason is not None
        assert str(LIVE_FLEET_DIR) in reason

    def test_a_redirect_outside_basetemp_is_a_violation(self, tmp_path: Path) -> None:
        """Outside pytest tmp space means the suite writes somewhere that
        outlives it — nothing GCs a directory pytest did not create.
        """
        outside = tmp_path / 'elsewhere'
        reason = fleet_dir_redirect_violation_reason(
            str(outside), tmp_path / 'basetemp',
        )
        assert reason is not None
        # The RESOLVED spelling, which is what the message prints: pytest's
        # tmp root can sit behind a symlink, and pinning the unresolved form
        # would make this hostage to that rather than to the rule.
        assert str(outside.resolve()) in reason

    def test_the_live_fleet_dir_itself_is_a_violation(self, tmp_path: Path) -> None:
        """Reported as THE LIVE DIR, not as the generic "outside basetemp" it
        also is: most-specific-first, so the message names the actual hazard.
        """
        reason = fleet_dir_redirect_violation_reason(str(LIVE_FLEET_DIR), tmp_path)
        assert reason is not None
        assert 'CROSS-PROJECT' in reason

    def test_a_path_inside_the_live_fleet_dir_is_a_violation(
        self, tmp_path: Path,
    ) -> None:
        """A subdirectory is still inside the cross-project rendezvous dir, and
        a drain gate pointed there still writes into production state.
        """
        reason = fleet_dir_redirect_violation_reason(
            str(LIVE_FLEET_DIR / 'sub'), tmp_path,
        )
        assert reason is not None
        assert 'CROSS-PROJECT' in reason

    def test_every_reason_names_the_remedy(self, tmp_path: Path) -> None:
        """The remedy SYMBOL, not a ``<file>:<line>`` pointer (those went stale
        inside the very commit series that wrote them).  Asserted for all three
        branches at once so a new branch cannot ship without one.
        """
        for value in (None, str(LIVE_FLEET_DIR), str(tmp_path / 'elsewhere')):
            reason = fleet_dir_redirect_violation_reason(value, tmp_path / 'basetemp')
            assert reason is not None, value
            assert '_df_fleet_dir_redirect' in reason, value


class TestFleetDirRedirectTarget:
    """Which already-set ``ORCH_FLEET_DIR`` the session fixture may ADOPT.

    THE FLAKE (task 4398): ``_df_fleet_dir_redirect`` is session-scoped AND
    autouse, and each test root's conftest binds its OWN copy. A session
    collecting two roots therefore runs both instances; each unconditionally
    ``mktemp``s a fresh dir and overwrites the env var, so whichever ran
    FIRST yields a path that no longer matches ``ORCH_FLEET_DIR`` and its
    per-root identity assertion fails. Reachable from the ordinary
    ``pytest scripts/tests/... tests/scripts/...`` command both roots are
    actually gated by.

    The helper answers "adopt this value, or create a fresh one?", and
    defines adoption as "already passes the very rule the redirect tests
    assert" -- so adoption can never accept a value
    :func:`fleet_dir_redirect_violation_reason` would reject. That is what
    makes it safe by construction rather than by a second, drifting copy of
    the soundness test.
    """

    def test_a_sound_existing_value_is_adopted(self, tmp_path: Path) -> None:
        """THE MULTI-ROOT CASE: a value already sound for this run is reused.

        This is what stops a second root's session fixture clobbering the
        first root's -- both end up yielding the same directory the env var
        actually holds.
        """
        existing = tmp_path / 'fleet-dir0'
        existing.mkdir()
        assert fleet_dir_redirect_target(str(existing), tmp_path) == existing

    def test_an_unset_value_means_create(self, tmp_path: Path) -> None:
        """The ordinary single-root first-run case: nothing to adopt."""
        assert fleet_dir_redirect_target(None, tmp_path) is None

    def test_an_empty_value_means_create(self, tmp_path: Path) -> None:
        """``''`` is not "set" to a ``${VAR:-…}`` default -- the same
        distinction the fixture's own teardown already turns on, so an empty
        value must never be adopted as though it were a redirect.
        """
        assert fleet_dir_redirect_target('', tmp_path) is None

    def test_the_live_fleet_dir_is_never_adopted(self, tmp_path: Path) -> None:
        """Adopting the machine-global cross-project dir would BE the defect
        this whole family guards against.
        """
        assert fleet_dir_redirect_target(str(LIVE_FLEET_DIR), tmp_path) is None

    def test_a_path_inside_the_live_fleet_dir_is_never_adopted(
        self, tmp_path: Path,
    ) -> None:
        """A subdirectory is still inside the live rendezvous dir."""
        assert fleet_dir_redirect_target(str(LIVE_FLEET_DIR / 'sub'), tmp_path) is None

    def test_a_value_outside_this_runs_basetemp_means_create(
        self, tmp_path: Path,
    ) -> None:
        """A stale env var left by a PREVIOUS session must not be inherited.

        Adoption is scoped to this run's basetemp precisely so a leftover
        value cannot silently make a fresh session write outside its own tmp
        space -- which is the same thing the "outside basetemp" branch of the
        violation rule already refuses.
        """
        leftover = tmp_path / 'another-run'
        leftover.mkdir()
        assert fleet_dir_redirect_target(str(leftover), tmp_path / 'basetemp') is None

    def test_adoption_agrees_with_the_violation_rule_exactly(
        self, tmp_path: Path,
    ) -> None:
        """The two helpers are one rule, not two: adopt iff no violation.

        Pinned as a biconditional over every case above rather than left
        implicit, so a later tightening of the violation rule cannot leave
        adoption accepting something the tests now reject.
        """
        sound = tmp_path / 'fleet-dirX'
        sound.mkdir()
        for value in (
            str(sound), None, '', str(LIVE_FLEET_DIR),
            str(LIVE_FLEET_DIR / 'sub'), str(tmp_path / 'elsewhere'),
        ):
            adopted = fleet_dir_redirect_target(value, tmp_path)
            clean = fleet_dir_redirect_violation_reason(value, tmp_path) is None
            assert (adopted is not None) == clean, (
                f'adoption and the violation rule disagree on {value!r}: '
                f'adopted={adopted!r} violation_free={clean}'
            )


class TestSyntheticHeartbeatsIn:
    """Which files in a fleet dir the leak guard counts as evidence.

    Exercised ONLY against tmp dirs — never the real LIVE_FLEET_DIR, since a
    test that wrote there would BE the defect under guard.
    """

    def test_it_ignores_real_unit_heartbeats(self, tmp_path: Path) -> None:
        """THE property that makes the guard immune to production churn.

        The live fleet dir is rewritten by the running orchestrators roughly
        every 30s (measured 2026-08-09: six of seven files moved between two
        readings five minutes apart), so a guard keyed on "did anything change"
        would fail on essentially every run.  Keyed on the SYNTHETIC name, it
        fires only on a file no production process can produce.
        """
        (tmp_path / 'orchestrator-reify.service.json').write_text('{}')
        (tmp_path / 'orchestrator-dark-factory.service.json').write_text('{}')
        (tmp_path / f'{synthetic_unit("reify")}.json').write_text('{}')

        assert synthetic_heartbeats_in(tmp_path) == [
            f'{synthetic_unit("reify")}.json',
        ]

    def test_results_are_sorted(self, tmp_path: Path) -> None:
        """So the failure message is stable across filesystems (readdir order
        is not guaranteed), which is what makes it diffable between runs.
        """
        for stem in ('zulu', 'alpha', 'mike'):
            (tmp_path / f'{synthetic_unit(stem)}.json').write_text('{}')

        assert synthetic_heartbeats_in(tmp_path) == sorted(
            f'{synthetic_unit(stem)}.json' for stem in ('zulu', 'alpha', 'mike')
        )

    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path: Path) -> None:
        """It runs in SESSION TEARDOWN, where an exception would mask whatever
        the run was actually reporting.  A fleet dir that does not exist is the
        ordinary state on a box that has never hosted the fleet.
        """
        assert synthetic_heartbeats_in(tmp_path / 'nope') == []

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores mode bits')
    def test_an_unreadable_directory_is_empty_not_an_error(
        self, tmp_path: Path,
    ) -> None:
        """Same reason.  Chmod 0 rather than a mocked OSError, so this pins the
        real syscall behaviour and not a stub's idea of it.
        """
        blocked = tmp_path / 'blocked'
        blocked.mkdir()
        (blocked / f'{synthetic_unit("reify")}.json').write_text('{}')
        blocked.chmod(0o000)
        try:
            assert synthetic_heartbeats_in(blocked) == []
        finally:
            blocked.chmod(0o755)

    def test_an_empty_directory_is_empty(self, tmp_path: Path) -> None:
        assert synthetic_heartbeats_in(tmp_path) == []

    def test_it_ignores_non_json_files(self, tmp_path: Path) -> None:
        """A heartbeat is ``<unit>.json``; anything else in that directory is
        not one, and reporting it would send the reader after the wrong file.

        Paired deliberately with the ``.json.tmp`` case below: the two suffix
        rules are one decision, and pinning only the exclusion would let a
        "tighten it back to a bare .json" edit pass.
        """
        (tmp_path / f'{synthetic_unit("reify")}.txt').write_text('')
        assert synthetic_heartbeats_in(tmp_path) == []

    def test_it_reports_the_atomic_writer_s_tmp_residue(self, tmp_path: Path) -> None:
        """``write_heartbeat`` writes ``<unit>.json.tmp`` and then ``os.replace``s
        it into place, so a writer KILLED between the two — the orphan/timeout
        scenario task 3798 measured — leaves only the residue.  It is exactly as
        attributable as the final file, and missing it would blind the guard to
        the one leak shape this family's own hazard model predicts.
        """
        (tmp_path / f'{synthetic_unit("reify")}.json.tmp').write_text('{}')

        assert synthetic_heartbeats_in(tmp_path) == [
            f'{synthetic_unit("reify")}.json.tmp',
        ]

    def test_a_real_unit_s_tmp_residue_is_still_ignored(self, tmp_path: Path) -> None:
        """The tmp suffix widens WHICH FILES count, never WHOSE.  A production
        writer's own interrupted write is genuine production churn, and
        reporting it would resurrect exactly the false-positive generator this
        guard was reshaped to avoid.
        """
        (tmp_path / 'orchestrator-reify.service.json.tmp').write_text('{}')
        assert synthetic_heartbeats_in(tmp_path) == []


class TestLeakedFleetHeartbeatReason:
    """The message the guard fails with."""

    def test_no_leak_is_none(self) -> None:
        assert leaked_fleet_heartbeat_reason([]) is None

    def test_it_names_every_offender(self) -> None:
        names = [f'{synthetic_unit("alpha")}.json', f'{synthetic_unit("bravo")}.json']
        reason = leaked_fleet_heartbeat_reason(names)
        assert reason is not None
        for name in names:
            assert name in reason

    def test_it_names_the_live_directory(self) -> None:
        """WHERE the leak landed — the one part of the message that is DATA.

        Scoped deliberately to :data:`LIVE_FLEET_DIR`, a module constant, so the
        assertion tracks the constant rather than the sentence around it.  The
        message's other content (the mechanism, the remedy) is prose: pinning it
        by substring would freeze vocabulary the guard is free to improve, and
        the two ``<file>:<line>`` pointers this test used to pin went stale
        inside the very commit series that wrote them.  The remedy for that
        staleness is at the SOURCE — the messages in ``df_pytest_isolation``
        cite symbols (``FLEET_DIR``, ``DEFAULT_FLEET_DIR``) rather than
        ``<file>:<line>`` — not a further test asserting over their prose.
        """
        reason = leaked_fleet_heartbeat_reason([f'{synthetic_unit("alpha")}.json'])
        assert reason is not None
        assert str(LIVE_FLEET_DIR) in reason


class TestBothFixturesAreLiveInThisRun:
    """The two fixtures are WIRED, not merely defined.

    Everything above tests pure functions against ``tmp_path`` dirs; all of it
    would stay green if neither fixture were ever loaded by any conftest — the
    ``arm_fleet_dir_isolation(config)`` calls in ``conftest.py`` and
    ``scripts/tests/conftest.py`` could be deleted and only this class would notice.  That is the difference
    between a wired defence and a dead one, and a silently-dead guard is the
    exact failure mode this whole task family exists to prevent.

    The redirect has a second, independent liveness proof —
    ``test_fleet_dir_is_redirected_away_from_the_live_checkout`` requests it BY
    NAME — but its SHAPE does not: a function-scoped or non-autouse variant
    would keep that test green while protecting nothing.  Shaped after
    ``test_deploy_clock_isolation.py::TestGuardIsLiveInThisRun``.
    """

    @pytest.mark.parametrize('name', [_REDIRECT_NAME, _GUARD_NAME])
    def test_the_fixture_exists(self, name: str) -> None:
        assert hasattr(df_pytest_isolation, name), (
            f'df_pytest_isolation defines no {name}; the pure helpers above '
            'protect nothing on their own.'
        )

    @pytest.mark.parametrize('name', [_REDIRECT_NAME, _GUARD_NAME])
    def test_the_fixture_is_session_scoped_and_autouse(self, name: str) -> None:
        """Both properties pinned STRUCTURALLY, not inferred from behaviour.

        Function scope would miss writes from module-/session-scoped fixtures,
        which is where expensive subprocess setup tends to live, and would
        re-point ``ORCH_FLEET_DIR`` at a fresh directory per test so a spawner
        and its own teardown could disagree about where its heartbeats went.
        Without ``autouse`` nothing would ever request either one.
        """
        marker = fixture_marker(getattr(df_pytest_isolation, name))

        assert marker.scope == 'session', f'{name} scope is {marker.scope!r}'
        assert marker.autouse is True, f'{name} must be autouse — nothing requests it'

    @pytest.mark.parametrize('name', [_REDIRECT_NAME, _GUARD_NAME])
    def test_the_fixture_is_registered_in_this_run(self, name: str, request) -> None:
        """The conftest's arm call is real WIRING, not a dormant definition.

        pytest only collects fixtures a plugin or conftest registers, which is
        why each test-root conftest calls ``arm_fleet_dir_isolation(config)`` from its
        ``pytest_configure``. Deleting that call breaks nothing visible except
        this assertion.
        """
        try:
            request.getfixturevalue(name)
        except pytest.FixtureLookupError:
            pytest.fail(
                f'{name} is not registered for this rootdir. Call '
                'arm_fleet_dir_isolation(config) from the test-root conftest\'s '
                'pytest_configure; without that, this whole suite runs with no '
                'live-fleet defence.',
                pytrace=False,
            )


# ---------------------------------------------------------------------------
# The leak guard's FAILURE contract, exercised through a real nested pytest run.
#
# Everything above pins the helpers, the markers and the registration; none of it
# pins what a violation actually DOES to the run. A refactor that warned instead
# of failing, or moved the check into a fixture nobody requests, would leave every
# test in this file green while the defence emitted nothing an exit code could
# carry. Only a nested run can observe "the process exits non-zero even though
# every test passed", because a fixture cannot fail its own session.
#
# The nested session's LIVE_FLEET_DIR is repointed at its own tmp tree, so this
# never reads or writes the real directory — a test that touched it would BE the
# defect under guard.
# ---------------------------------------------------------------------------

# The name a leaked fixture heartbeat would carry. Built with the real builder,
# so a change to SYNTHETIC_UNIT_PREFIX moves the nested harness with it.
_NESTED_HEARTBEAT = f'{synthetic_unit("nested")}.json'

# A DISTINCT stem, so the two filenames are individually addressable in the
# assertions: the before-snapshot tests turn on which of the two is named.
_PREEXISTING_HEARTBEAT = f'{synthetic_unit("preexisting")}.json'

def _nested_conftest_source(*, preexisting: bool) -> str:
    """Source for the nested conftest, parameterised by the seed.

    A FUNCTION rather than a second near-copy of the template: the seeding
    variant differs from the plain one by four lines, and two templates
    drifting apart is how the nested harness would quietly stop testing what
    its name claims.

    When *preexisting*, a synthetic heartbeat is written at conftest IMPORT
    time -- immediately after the fleet dir is created and therefore strictly
    BEFORE the session-scoped guard's ``before = set(...)`` snapshot runs.
    That ordering is the whole point of the seam: it is the only way to put a
    file in the guard's inherited set.
    """
    seed = (
        f"""
(df_pytest_isolation.LIVE_FLEET_DIR / {_PREEXISTING_HEARTBEAT!r}).write_text("{{}}")
"""
        if preexisting
        else ''
    )
    return arming_conftest(_GUARD_NAME, setup=f"""\
import df_pytest_isolation

# Repoint the guard at THIS tmp tree before arming it. The fixture reads the
# module global at call time, so this is what keeps the nested run away from the
# real machine-global fleet directory.
df_pytest_isolation.LIVE_FLEET_DIR = Path(__file__).resolve().parent / 'fleet'
df_pytest_isolation.LIVE_FLEET_DIR.mkdir(parents=True, exist_ok=True)
{seed}
""")



def _nested_test_source(*, leaks: bool) -> str:
    """Source for the nested test module — which PASSES either way."""
    body = (
        (
            "    fleet = Path(__file__).resolve().parent / 'fleet'\n"
            f'    (fleet / {_NESTED_HEARTBEAT!r}).write_text("{{}}")\n'
        )
        if leaks
        else '    pass\n'
    )
    return (
        'from pathlib import Path\n'
        '\n'
        '\n'
        'def test_a_forgetful_spawner():\n'
        '    """PASSES. The damage is to machine-global state, not to this result."""\n'
        + body
    )


def _nested_run(
    tmp_path: Path, *, leaks: bool, preexisting: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a throwaway pytest session wired to the guard, in its own tmp tree.

    *leaks* writes a synthetic heartbeat DURING the nested test; *preexisting*
    seeds one from the nested conftest at import time, i.e. before the guard's
    before-snapshot. They are independent, so all four combinations are
    reachable. ``preexisting=False`` is the default, which keeps the two
    original call sites byte-identical in behaviour.
    """
    # Unique per variant, so the (up to) four trees cannot collide under one
    # tmp_path when a single test drives more than one.
    root = tmp_path / (
        f"{'leaking' if leaks else 'clean'}"
        f"{'-seeded' if preexisting else ''}"
    )
    return run_nested_pytest(root, {
        'conftest.py': _nested_conftest_source(preexisting=preexisting),
        'test_forgetful.py': _nested_test_source(leaks=leaks),
    })


# ---------------------------------------------------------------------------
# The redirect fixture's ADOPT branch, proven in a real two-root session
# (task 4890 amendment; the behavioural fix for task 4398).
#
# TestFleetDirRedirectTarget covers the pure RULE. Nothing covered the FIXTURE
# branch that consumes it, so an inverted condition or a dropped `return` in
# _df_fleet_dir_redirect would have left every unit test above green -- and a
# scoped run of either root alone stays green too, because the failure needs
# two session-scoped instances live in ONE session. Only the top-level
# both-roots command (scripts/orchestrator.yaml's test_command) reached it, and
# a gating command is not a test: it says which RUN went red, not which branch.
#
# This reduces 4398 to its essentials in a nested pytest session -- two
# sub-rootdirs, each with its own conftest -- so the branch is pinned by
# something that names it.
# ---------------------------------------------------------------------------

# Importing the fixture into each sub-root's conftest gives every root its own
# instance of one session-scoped fixture in a single session. The real roots no
# longer do this -- they arm it once per session -- but it is the only wiring
# that still reaches the adopt branch, so it is kept on purpose.
_ADOPTION_CONFTEST = """\
import sys
from pathlib import Path

# The copied df_pytest_isolation sits in the nested ROOT, one level above this
# sub-root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from df_pytest_isolation import _df_fleet_dir_redirect  # noqa: F401
"""

# The production wiring (conftest.py, scripts/tests/conftest.py,
# orchestrator/tests/conftest.py): each root arms the pair from its
# pytest_configure. Arming also arms the live-fleet heartbeat guard, so the copy
# is repointed at the nested tree first, keeping the run off the real directory.
_ARMING_CONFTEST = """\
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import df_pytest_isolation

df_pytest_isolation.LIVE_FLEET_DIR = Path(__file__).resolve().parent.parent / 'fleet'


def pytest_configure(config):
    df_pytest_isolation.arm_fleet_dir_isolation(config)
"""

# Each nested test RECORDS what its own root's instance yielded, so the outer
# test can compare the two roots against each other -- the assertion that
# discriminates adoption from clobbering, and the only one that does so
# independently of the order pytest happens to run the modules in.
_ADOPTION_TEST_TEMPLATE = """\
import os
from pathlib import Path


def test_records_what_this_roots_fixture_yielded(_df_fleet_dir_redirect):
    '''Takes the fixture BY NAME, exactly as each real root's own test does.'''
    env = os.environ.get('ORCH_FLEET_DIR')

    observed = Path(__file__).resolve().parent.parent / 'observed'
    observed.mkdir(exist_ok=True)
    (observed / __RECORD__).write_text(f'{_df_fleet_dir_redirect}\\n{env}\\n')

    # The per-root identity assertion both real roots carry. THIS is what broke
    # in task 4398: the instance that ran first kept yielding a path the env var
    # no longer held once the second instance overwrote it.
    assert Path(_df_fleet_dir_redirect).resolve() == Path(env or '').resolve()
    # The fixture's "the directory is CREATED and left EMPTY" contract must
    # survive adoption, which rules on the PATH and not on the filesystem.
    assert Path(_df_fleet_dir_redirect).is_dir()
"""


def _adoption_test_source(record: str) -> str:
    return _ADOPTION_TEST_TEMPLATE.replace('__RECORD__', repr(record))


def _nested_adoption_run(
    root: Path, sub_root_conftest: str,
) -> subprocess.CompletedProcess[str]:
    """Run one pytest session spanning TWO sub-rootdirs, each wired by *sub_root_conftest*.

    The module order on the command line is A, B, A -- the shape task 4398
    actually reported (``pytest scripts/tests/... tests/scripts/...
    scripts/tests/...``), where the first root's SECOND module is the one that
    runs after the other root's instance has had its chance to clobber the env
    var. The outer assertions do not DEPEND on that order holding, since
    comparing the two roots' recorded paths discriminates either way; it is
    here because it costs one file and reproduces the original report exactly.
    """
    return run_nested_pytest(
        root,
        {
            'root_a/conftest.py': sub_root_conftest,
            'root_b/conftest.py': sub_root_conftest,
            'root_a/test_a_first.py': _adoption_test_source('a-first'),
            'root_b/test_b_only.py': _adoption_test_source('b-only'),
            'root_a/test_a_second.py': _adoption_test_source('a-second'),
        },
        targets=(
            'root_a/test_a_first.py', 'root_b/test_b_only.py',
            'root_a/test_a_second.py',
        ),
    )


def _assert_both_roots_yield_the_one_redirect_the_env_var_holds(
    root: Path, sub_root_conftest: str, *, suspect: str,
) -> None:
    """Run the two-root session wired by *sub_root_conftest* and assert ONE redirect.

    Asserts the PROPERTY, not the mechanism: whatever the wiring does
    internally, both roots must agree on ONE directory and that directory must
    be what ``ORCH_FLEET_DIR`` holds while each root's tests run. Both halves
    are load-bearing -- agreeing on a path neither root exported would satisfy
    the first one alone. *suspect* names the mechanism the caller pins, so a
    red run points at it.
    """
    result = _nested_adoption_run(root, sub_root_conftest)
    combined = result.stdout + result.stderr

    assert result.returncode == 0, (
        f'the two-root nested session exited {result.returncode}: a per-root '
        'identity assertion failed or the session never reached its tests -- '
        f'{suspect}. stdout={result.stdout!r} stderr={result.stderr!r}'
    )
    assert '3 passed' in combined, (
        'the nested session did not run all three modules, so it proves '
        f'nothing about two roots sharing one redirect. output={combined!r}'
    )

    records = {
        p.name: p.read_text().splitlines()
        for p in sorted((root / 'observed').iterdir())
    }
    assert set(records) == {'a-first', 'a-second', 'b-only'}, records

    yielded = {name: rec[0] for name, rec in records.items()}
    env_seen = {name: rec[1] for name, rec in records.items()}

    assert len(set(yielded.values())) == 1, (
        'the two roots yielded DIFFERENT redirects, so at least one is '
        'handing its tests a directory the env var does not name -- '
        f'{suspect}. yielded={yielded!r}'
    )
    assert set(env_seen.values()) == set(yielded.values()), (
        'every root agreed on a directory that is not what ORCH_FLEET_DIR '
        'actually held, so a spawned script would read somewhere else '
        f'entirely. yielded={yielded!r} env={env_seen!r}'
    )


class TestTheAdoptBranchHoldsInARealSession:
    """Two roots, two instances of the redirect, one session, one redirect."""

    @pytest.mark.large
    def test_both_roots_yield_the_one_redirect_the_env_var_holds(
        self, tmp_path: Path,
    ) -> None:
        """The end-to-end proof of ``_df_fleet_dir_redirect``'s adopt branch.

        Each sub-root imports the fixture into its conftest, so the session
        holds two instances of it. Without adoption this fails on the recorded
        paths (``fleet-dir0`` vs ``fleet-dir1`` under one basetemp, which is
        verbatim what 4398 reported) and, when the A-B-A order holds, on the
        nested run's own exit code as well.

        Note the nested session INHERITS this session's ``ORCH_FLEET_DIR``,
        which points into the OUTER basetemp -- so the first instance correctly
        REFUSES it (a previous run's value is never adoptable) and mktemps, and
        only the second adopts: the create path and the adopt path in one run.
        """
        _assert_both_roots_yield_the_one_redirect_the_env_var_holds(
            tmp_path / 'two-roots', _ADOPTION_CONFTEST,
            suspect=(
                "_df_fleet_dir_redirect's adopt branch is not running, so its "
                'two instances clobber each other across roots (task 4398)'
            ),
        )


class TestArmingFromTwoRootsYieldsOneRedirect:
    """The production wiring: two roots arm the redirect, one session, one redirect."""

    @pytest.mark.large
    def test_both_roots_yield_the_one_redirect_the_env_var_holds(
        self, tmp_path: Path,
    ) -> None:
        """Each sub-root calls ``arm_fleet_dir_isolation`` as the real roots do.

        ``arm_fixtures`` registers the redirect once per session by plugin
        name, so the second root's arm call is a no-op and the session holds a
        single instance. If that idempotency broke, the second call would
        register a duplicate plugin and abort the session at configure time.
        """
        _assert_both_roots_yield_the_one_redirect_the_env_var_holds(
            tmp_path / 'two-roots', _ARMING_CONFTEST,
            suspect=(
                'check that arm_fixtures still registers each fixture once per '
                'session by plugin name, and that arm_fleet_dir_isolation still '
                'arms _df_fleet_dir_redirect'
            ),
        )


class TestTheGuardFailsTheRunEndToEnd:
    """A leak must cost the RUN, not merely log something."""

    @pytest.mark.large
    def test_a_leaked_heartbeat_fails_a_session_whose_tests_all_passed(
        self, tmp_path: Path,
    ) -> None:
        result = _nested_run(tmp_path, leaks=True)
        combined = result.stdout + result.stderr

        assert result.returncode != 0, (
            'a run that leaked a synthetic heartbeat into the fleet dir exited 0 '
            f'— the guard is inert. stdout={result.stdout!r}'
        )
        assert '1 passed' in combined, (
            'the nested TEST must still pass, or this proves nothing about a '
            f'green suite being caught. output={combined!r}'
        )
        # The LEAKED FILENAME, which is DATA the guard was handed — not a phrase
        # from its prose, which it stays free to improve.
        assert _NESTED_HEARTBEAT in combined, combined

    @pytest.mark.large
    def test_the_same_harness_without_the_leak_exits_zero(self, tmp_path: Path) -> None:
        """Non-vacuity control: the identical nested tree, minus the write.

        Without it the failure above could be any nested-harness breakage — a bad
        ini, an unimportable module, a missing pytest.
        """
        result = _nested_run(tmp_path, leaks=False)

        assert result.returncode == 0, (
            f'the control run failed for an unrelated reason: '
            f'stdout={result.stdout!r} stderr={result.stderr!r}'
        )
        assert _NESTED_HEARTBEAT not in result.stdout

    @pytest.mark.large
    def test_a_heartbeat_that_predates_the_session_is_not_reported(
        self, tmp_path: Path,
    ) -> None:
        """The BEFORE-SNAPSHOT branch: the guard subtracts what it inherited.

        ``_df_no_synthetic_heartbeats_in_live_fleet`` snapshots the fleet dir at
        session start and reports only names that appear AFTER. Nothing else in
        this file exercises that subtraction -- the leaking variant writes its
        heartbeat DURING the nested test, and the nested conftest creates the
        fleet dir EMPTY, so no existing case has a file present before the
        snapshot runs. Deleting ``before = set(...)`` outright would leave every
        other test here green.

        That matters in production, not just for coverage: this repo runs
        several worktrees' suites concurrently against one machine-global fleet
        dir, so a session inheriting ANOTHER session's in-flight synthetic
        heartbeat must not attribute it to itself. Without the subtraction the
        guard would fail runs for leaks they did not cause -- and a guard that
        cries wolf gets deleted.
        """
        result = _nested_run(tmp_path, leaks=False, preexisting=True)

        assert result.returncode == 0, (
            'a session that merely INHERITED a synthetic heartbeat was failed; '
            'the guard must subtract its before-snapshot. '
            f'stdout={result.stdout!r} stderr={result.stderr!r}'
        )
        assert _PREEXISTING_HEARTBEAT not in result.stdout + result.stderr, (
            'the inherited heartbeat was named in the output of a run that did '
            f'not create it. stdout={result.stdout!r}'
        )

    @pytest.mark.large
    def test_a_new_leak_is_reported_and_the_inherited_one_is_not(
        self, tmp_path: Path,
    ) -> None:
        """The DISCRIMINATING half, and the reason the case above is not enough.

        A guard that simply ignored everything would pass the previous test.
        This one proves the subtraction is a SET difference rather than a mute
        button: with both files present the run must still fail, and must name
        the newly-leaked file WITHOUT naming the inherited one -- which is what
        makes the failure attributable to the session that actually caused it.
        """
        result = _nested_run(tmp_path, leaks=True, preexisting=True)
        combined = result.stdout + result.stderr

        assert result.returncode != 0, (
            'a genuine leak went unreported because an inherited heartbeat was '
            f'also present -- the subtraction is too broad. output={combined!r}'
        )
        assert _NESTED_HEARTBEAT in combined, (
            f'the newly-leaked file was not named. output={combined!r}'
        )
        assert _PREEXISTING_HEARTBEAT not in combined, (
            'the INHERITED file was named as a leak of this session. '
            f'output={combined!r}'
        )
