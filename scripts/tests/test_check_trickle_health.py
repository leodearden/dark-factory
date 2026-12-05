"""Tests for scripts/legibility/check_trickle_health.py — the thing that
finally RUNS the two trickle probes.

The defect this module closes is not a wrong verdict, it is an ABSENT
CALLER — the full account is OPERATIONS.md §"Legibility trickle health
probe (04:30)". So the tests that matter most here are the ones pinning
that this module EXECUTES the sibling scripts by path.

Almost every test injects EVERY probe runner, and none may shell out to a
real ``systemctl``; ``scripts/tests/conftest.py::
_isolate_legibility_trickle_state`` is the backstop if one ever slips.
The exception is :class:`TestTheDefaultRunnersReallyExecute`, which runs
the REAL progress and census probes against seeded state under that same
tmp root — without it ``_run`` and the default runners would be dead code here, and
the module's central claim (it EXECUTES the probes) would be pinned only
as a string.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from legibility import check_trickle_health, trickle_state
from shared.testing_mcp_stub import StubMcpServer
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = Path(__file__).parent.parent / 'legibility' / 'check_trickle_health.py'


def _ok(*_args, **_kwargs):
    return 0, 'OK: probe passed'


def _fails(message):
    def _runner(*_args, **_kwargs):
        return 1, message
    return _runner


def _raises(exc):
    def _runner(*_args, **_kwargs):
        raise exc
    return _runner


def _check(**kwargs):
    """Run the aggregate with both runners injected and escalation off."""
    kwargs.setdefault('project_id', 'dark_factory')
    kwargs.setdefault('progress_runner', _ok)
    kwargs.setdefault('liveness_runner', _ok)
    kwargs.setdefault('census_runner', _ok)
    kwargs.setdefault('poster', lambda url, arguments: None)
    return check_trickle_health.run_health_check(**kwargs)


def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK), (
        f'Expected {SCRIPT} to be executable (os.X_OK); it is not. A systemd '
        f'ExecStart and every sibling probe in this directory rely on it. '
        f'Run: chmod +x {SCRIPT}'
    )


class TestAggregateVerdict:
    """ONE verdict for the whole invocation, never one per probe — the same
    rule ``run_nightly`` states as "ONE escalation for the whole night"."""

    def test_both_probes_passing_is_healthy(self):
        result = _check()

        assert result.exit_code == check_trickle_health.EXIT_HEALTHY
        assert result.progress_ok is True
        assert result.liveness_ok is True
        assert 'progress' in result.reason.lower()
        assert 'liveness' in result.reason.lower()

    def test_a_failing_progress_probe_fails_the_aggregate(self):
        result = _check(progress_runner=_fails('ERROR: barren streak'))

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.progress_ok is False
        assert result.liveness_ok is True

    def test_a_failing_liveness_probe_fails_the_aggregate(self):
        """A unit that ran and failed fails the aggregate on its own."""
        result = _check(liveness_runner=_fails('ERROR: Result=failed'))

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.progress_ok is True
        assert result.liveness_ok is False

    def test_both_probes_run_even_when_the_first_fails(self):
        """Never short-circuits: the operator needs BOTH answers in one
        place, and a progress failure is often explained by the liveness
        one."""
        result = _check(
            progress_runner=_fails('ERROR: progress detail here'),
            liveness_runner=_fails('ERROR: liveness detail here'),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.progress_ok is False
        assert result.liveness_ok is False
        assert 'progress detail here' in result.progress_output
        assert 'liveness detail here' in result.liveness_output

    @pytest.mark.parametrize('exc', [
        pytest.param(FileNotFoundError('no such probe'), id='FileNotFoundError'),
        pytest.param(
            subprocess.TimeoutExpired(cmd=['probe'], timeout=1.0),
            id='TimeoutExpired',
        ),
    ])
    def test_a_probe_that_cannot_RUN_is_a_failed_probe(self, exc):
        """A probe that cannot run is not evidence of health. Never a pass,
        never an uncaught traceback."""
        result = _check(progress_runner=_raises(exc))

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.progress_ok is False
        assert type(exc).__name__ in result.progress_output, (
            'the reason a probe could not run must be named, not swallowed'
        )


    def test_a_failing_census_probe_fails_the_aggregate(self):
        result = _check(census_runner=_fails('ERROR: census fired unadvanced'))

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.census_ok is False
        assert result.progress_ok is True
        assert result.liveness_ok is True
        assert 'census=FAILED' in result.reason

    def test_all_three_probes_run_even_when_the_first_two_fail(self):
        result = _check(
            progress_runner=_fails('ERROR: progress detail here'),
            liveness_runner=_fails('ERROR: liveness detail here'),
            census_runner=_fails('ERROR: census detail here'),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert (result.progress_ok, result.liveness_ok, result.census_ok) == (
            False, False, False,
        )
        assert 'census detail here' in result.census_output

    def test_a_raising_census_runner_is_a_failed_probe(self):
        result = _check(census_runner=_raises(FileNotFoundError('no probe')))

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.census_ok is False
        assert 'FileNotFoundError' in result.census_output


class TestTheProbesItActuallyTargets:
    """THE GAP-2 regression tests. The defect was that nothing referenced
    either probe, so pinning the argv BY CONSTRUCTION is what keeps a
    rename from silently orphaning one again.

    These pin the argv as a STRING. :class:`TestTheDefaultRunnersReallyExecute`
    pins that the string runs."""

    def test_progress_argv_targets_the_sibling_script(self):
        argv = check_trickle_health.progress_argv(
            'dark_factory', max_barren_runs=3, max_age_hours=72,
            max_failed_runs=2,
        )

        assert argv == [
            sys.executable,
            str(SCRIPT.parent / 'check_trickle_progress.py'),
            'dark_factory', '3', '72', '2',
        ]

    def test_liveness_argv_targets_the_sibling_script(self):
        argv = check_trickle_health.liveness_argv('dark_factory', hours=72)

        assert argv == [
            'bash',
            str(SCRIPT.parent / 'check_trickle_liveness.sh'),
            'dark_factory', '72',
        ]

    def test_census_progress_argv_targets_the_sibling_script(self):
        argv = check_trickle_health.census_progress_argv(
            'dark_factory', max_unadvanced_census_fires=3,
        )

        assert argv == [
            sys.executable,
            str(SCRIPT.parent / 'check_census_progress.py'),
            'dark_factory', '3',
        ]

    def test_every_probe_path_exists(self):
        assert check_trickle_health.PROGRESS_SCRIPT.is_file()
        assert check_trickle_health.LIVENESS_SCRIPT.is_file()
        assert check_trickle_health.CENSUS_PROGRESS_SCRIPT.is_file()


class TestCli:
    """``main(argv) -> exit-code``, the shape a systemd ExecStart runs."""

    def test_exactly_one_of_config_or_project_id_is_required(self, capsys):
        with pytest.raises(SystemExit):
            check_trickle_health.main([])
        assert 'project-id' in capsys.readouterr().err

    def test_defaults_are_read_from_the_module_not_hardcoded(self):
        """The two halves cannot drift: the probe's default thresholds ARE
        ``trickle_state``'s constants, by reference."""
        parser = check_trickle_health.build_parser()
        defaults = vars(parser.parse_args(['--project-id', 'dark_factory']))

        assert defaults['max_barren_runs'] == trickle_state.DEFAULT_MAX_BARREN_RUNS
        assert defaults['max_failed_runs'] == trickle_state.DEFAULT_MAX_FAILED_RUNS
        assert defaults['max_age_hours'] == 72
        assert defaults['max_unadvanced_census_fires'] == (
            trickle_state.DEFAULT_MAX_UNADVANCED_CENSUS_FIRES
        )

    def test_main_forwards_the_census_threshold(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            check_trickle_health, 'run_health_check',
            lambda **kw: seen.update(kw) or check_trickle_health.HealthResult(
                exit_code=check_trickle_health.EXIT_HEALTHY,
                progress_ok=True, liveness_ok=True,
                progress_output='', liveness_output='',
                census_ok=True, census_output='', escalated=False,
                reason='synthetic healthy reason',
            ),
        )

        check_trickle_health.main([
            '--project-id', 'dark_factory', '--max-unadvanced-census-fires', '5',
        ])

        assert seen['max_unadvanced_census_fires'] == 5

    def test_config_only_is_accepted_by_main(self, tmp_path, monkeypatch):
        """``--config`` alone is a valid arity and stays one: the REVIEW
        FIX 1 change is in project-id RESOLUTION, not in argument
        validation."""
        seen = {}
        monkeypatch.setattr(
            check_trickle_health, 'run_health_check',
            lambda **kw: seen.update(kw) or check_trickle_health.HealthResult(
                exit_code=check_trickle_health.EXIT_HEALTHY,
                progress_ok=True, liveness_ok=True,
                progress_output='', liveness_output='',
                census_ok=True, census_output='', escalated=False,
                reason='synthetic healthy reason',
            ),
        )
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        assert check_trickle_health.main(['--config', str(config_path)]) == (
            check_trickle_health.EXIT_HEALTHY
        )

        assert seen['project_id'] is None
        assert seen['config_path'] == str(config_path)

    def test_the_reason_goes_to_stderr_on_a_non_zero_exit(
        self, capsys, monkeypatch
    ):
        monkeypatch.setattr(
            check_trickle_health, 'run_health_check',
            lambda **kw: check_trickle_health.HealthResult(
                exit_code=check_trickle_health.EXIT_DEGRADED,
                progress_ok=False, liveness_ok=True,
                progress_output='', liveness_output='',
                census_ok=True, census_output='', escalated=False,
                reason='synthetic failure reason',
            ),
        )

        assert check_trickle_health.main(['--project-id', 'dark_factory']) == (
            check_trickle_health.EXIT_DEGRADED
        )

        captured = capsys.readouterr()
        assert 'synthetic failure reason' in captured.err
        assert 'synthetic failure reason' not in captured.out

    def test_the_reason_goes_to_stdout_when_healthy(self, capsys, monkeypatch):
        monkeypatch.setattr(
            check_trickle_health, 'run_health_check',
            lambda **kw: check_trickle_health.HealthResult(
                exit_code=check_trickle_health.EXIT_HEALTHY,
                progress_ok=True, liveness_ok=True,
                progress_output='', liveness_output='',
                census_ok=True, census_output='', escalated=False,
                reason='synthetic healthy reason',
            ),
        )

        assert check_trickle_health.main(['--project-id', 'dark_factory']) == (
            check_trickle_health.EXIT_HEALTHY
        )

        captured = capsys.readouterr()
        assert 'synthetic healthy reason' in captured.out
        assert 'synthetic healthy reason' not in captured.err


# ---------------------------------------------------------------------------
# Escalation, and the anti-double-alarm rule
# ---------------------------------------------------------------------------

def _write_project_config(tmp_path, *, project_id, escalation_port=8199):
    """Write a minimal valid legibility.yaml for *project_id* under a fresh
    search root, returning the CONFIG PATH.

    Copied in shape from ``test_install_trickle_timer.py::
    _write_project_config``, per this directory's deliberate
    copy-not-share convention, so ``cfg.escalation_port`` is a real
    resolved value rather than a mock."""
    project_root = tmp_path / 'search-root' / project_id
    legibility_dir = project_root / 'docs' / 'legibility'
    legibility_dir.mkdir(parents=True, exist_ok=True)
    config_path = legibility_dir / 'legibility.yaml'
    config_path.write_text(
        f'project_id: {project_id}\n'
        f'project_root: {project_root}\n'
        f'escalation_port: {escalation_port}\n'
        f'cwd_prefixes:\n'
        f'  - {project_root}\n',
        encoding='utf-8',
    )
    return config_path


def _seed_state(project_id, *, outcomes, last_recorded_at=None, escalated_on=()):
    """Seed real state through the REAL writer, one night per entry, so the
    suppression rule is exercised against genuine recorder output.

    *last_recorded_at* is the stamp the LAST seeded night carries,
    defaulting to now. Passing an older stamp is how a FROZEN document (a
    recorder that stopped) is seeded without hand-writing one: keeping the
    real writer in the loop is why these tests cannot drift from recorder
    output. The nights whose positions are in *escalated_on* record
    ``barren_escalated=True`` (the nightly's streak post landed); every
    other one False."""
    counters = {
        'productive': (0, dict(selected_count=2)),
        'barren': (0, dict(budget_skipped=4)),
        'failed': (1, dict(selected_count=1)),
    }
    now = last_recorded_at if last_recorded_at is not None else datetime.now(UTC)
    state = None
    for i, outcome in enumerate(outcomes):
        exit_code, extra = counters[outcome]
        full = dict(
            zero_signal_dropped=0, dedupe_collapsed=0, below_sampling_cut=0,
            budget_skipped=0, selected_count=0,
        )
        full.update(extra)
        state = trickle_state.record_run(
            project_id,
            trickle_state.NightRun(
                target_date=date(2026, 7, 1),
                recorded_at=now - timedelta(days=(len(outcomes) - 1 - i)),
                exit_code=exit_code,
                counters=trickle_state.RunCounters(
                    total_records=sum(full.values()), **full
                ),
                census=None,
            ),
            barren_escalated=i in escalated_on,
        )
    return state


class TestEscalation:
    """POST iff the PROGRESS probe failed — except when the fresh record
    says the nightly's own barren-streak escalation landed for that night.

    The escalation predicate is deliberately NARROWER than the exit-code
    one: the exit code is a verdict an operator or predicate reads on
    demand, while an escalation is an INTERRUPT.
    """

    def _posted(self, tmp_path, **kwargs):
        posted = []
        config_path = _write_project_config(tmp_path, project_id='dark_factory')
        kwargs.setdefault('progress_runner', _ok)
        kwargs.setdefault('liveness_runner', _ok)
        kwargs.setdefault('census_runner', _ok)
        result = check_trickle_health.run_health_check(
            project_id='dark_factory',
            config_path=config_path,
            poster=lambda url, arguments: posted.append((url, arguments)),
            **kwargs,
        )
        return result, posted

    def test_a_failing_progress_probe_posts_exactly_one_escalation(self, tmp_path):
        result, posted = self._posted(
            tmp_path, progress_runner=_fails('ERROR: barren streak'),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.escalated is True
        assert len(posted) == 1, 'ONE escalation for the whole invocation'

        _url, arguments = posted[0]
        assert arguments['category'] == 'infra_issue'
        assert arguments['severity'] == 'info'
        assert arguments['agent_role'] == 'legibility-trickle-health'
        assert arguments['task_id'] == 'legibility-trickle-health-dark_factory', (
            "distinct from nightly's legibility-trickle-<project_id>, so the "
            'two escalation histories stay separately readable'
        )

    def test_the_detail_carries_both_probes_output(self, tmp_path):
        _result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('PROGRESS-MARKER barren streak'),
            liveness_runner=_fails('LIVENESS-MARKER Result=failed'),
        )

        detail = posted[0][1]['detail']
        assert 'PROGRESS-MARKER' in detail
        assert 'LIVENESS-MARKER' in detail
        assert 'check_trickle_progress.py' in detail, 'name the re-run command'
        assert 'check_trickle_liveness.sh' in detail

    def test_a_liveness_only_failure_posts_nothing(self, tmp_path):
        """A unit that RAN and FAILED is already owned by the nightly's own
        decision-8 escalation for that same run, and by
        ``check_trickle_liveness.sh``'s ``Result != success`` gate now that
        something finally runs it. Posting here would be exactly the
        double-alarm this task forbids.

        NO COVERAGE IS LOST, and the enumeration is what makes that
        checkable: a unit that never ran leaves the state ``missing``; one
        that stopped firing leaves ``recorded_at`` stale; one that fails
        repeatedly becomes a ``consecutive_failed_runs`` streak — all three
        fail the PROGRESS probe and do post."""
        result, posted = self._posted(
            tmp_path, liveness_runner=_fails('ERROR: Result=failed'),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED, 'still loud'
        assert result.escalated is False
        assert posted == []

    def test_a_census_only_failure_posts_exactly_one_escalation(self, tmp_path):
        """Nothing else escalates an unadvanced-fire streak, so the
        progress probe's suppression rules do not apply to this one."""
        result, posted = self._posted(
            tmp_path, census_runner=_fails('CENSUS-MARKER fired unadvanced'),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.escalated is True
        assert len(posted) == 1
        arguments = posted[0][1]
        assert 'census' in arguments['summary']
        assert 'progress' not in arguments['summary']
        detail = arguments['detail']
        assert '--- check_census_progress.py output ---\nCENSUS-MARKER' in detail
        assert ' '.join(check_trickle_health.census_progress_argv(
            'dark_factory',
            max_unadvanced_census_fires=(
                trickle_state.DEFAULT_MAX_UNADVANCED_CENSUS_FIRES
            ),
        )) in detail

    def test_a_census_failure_posts_on_the_nightly_barren_edge_night(
        self, tmp_path,
    ):
        _seed_state('dark_factory', outcomes=['barren'] * 3, escalated_on=(2,))

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            census_runner=_fails('ERROR: census fired unadvanced'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1

    def test_two_green_probes_post_nothing(self, tmp_path):
        result, posted = self._posted(tmp_path)

        assert result.exit_code == check_trickle_health.EXIT_HEALTHY
        assert result.escalated is False
        assert posted == []

    def test_silent_when_the_record_says_the_nightly_escalated(self, tmp_path):
        """The nightly posted the streak escalation for this very night and
        recorded that it did; posting here duplicates it."""
        _seed_state('dark_factory', outcomes=['barren'] * 3, escalated_on=(2,))

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.escalated is False
        assert posted == []

    def test_posts_when_the_record_says_the_nightly_did_not_escalate(
        self, tmp_path
    ):
        """The nightly's post did not land, or a nightly at another
        threshold never reached its edge: nothing has interrupted anyone."""
        _seed_state('dark_factory', outcomes=['barren'] * 3)

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1

    def test_a_frozen_threshold_document_does_not_suppress_forever(
        self, tmp_path
    ):
        """THE regression test.

        The suppression used to be a predicate over the recorded document
        ALONE, with no freshness condition. Measured in this worktree: a
        ``['barren'] * 3`` document stamped 30 days ago gives
        ``exit_code=1, escalated=False, 0 posted`` — and since the
        document is frozen, that repeats EVERY NIGHT indefinitely. A
        recorder that dies on a night landing exactly on the threshold
        (timer disabled, unit 203/EXEC, recorder crash) then fails the
        progress probe's STALENESS branch forever while never once
        posting: the journal stays loud, and the only interrupt an
        operator actually receives is permanently suppressed."""
        _seed_state(
            'dark_factory', outcomes=['barren'] * 3, escalated_on=(2,),
            last_recorded_at=datetime.now(UTC) - timedelta(days=30),
        )

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: stale recorder'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1

    @pytest.mark.parametrize('offset_hours, expected_escalations', [
        pytest.param(71, 0, id='inside-the-window-suppressed'),
        pytest.param(73, 1, id='outside-the-window-posts'),
    ])
    def test_the_suppression_window_is_the_freshness_window(
        self, tmp_path, offset_hours, expected_escalations
    ):
        """The boundary, asserted as a RELATION to ``max_age_hours`` rather
        than as a literal.

        The suppression can never outlive the nightly's edge-trigger: the
        moment a record is stale enough for the progress probe to call it
        stale, it is also too stale to be evidence that anyone alarmed."""
        _seed_state(
            'dark_factory', outcomes=['barren'] * 3, escalated_on=(2,),
            last_recorded_at=datetime.now(UTC) - timedelta(hours=offset_hours),
        )

        _result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=3,
            max_age_hours=72,
        )

        assert len(posted) == expected_escalations

    def test_an_unparseable_recorded_at_is_post_worthy_not_suppression_grounds(
        self, tmp_path
    ):
        """An unparseable ``recorded_at`` reads malformed, and ``missing`` and
        ``malformed`` are VERDICTS rather than suppression grounds: a
        document whose freshness cannot be assessed must never be treated
        as fresh."""
        _seed_state('dark_factory', outcomes=['barren'] * 3, escalated_on=(2,))
        path = trickle_state.trickle_state_path('dark_factory')
        doc = json.loads(path.read_text(encoding='utf-8'))
        doc['recorded_at'] = 'not-a-timestamp'
        path.write_text(json.dumps(doc), encoding='utf-8')

        _result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: unparseable recorded_at'),
            max_barren_runs=3,
        )

        assert len(posted) == 1

    def test_posts_once_the_nightly_has_gone_silent(self, tmp_path):
        """Night four falls between the nightly's escalation points and
        records that it did not escalate, so this probe takes over."""
        _seed_state('dark_factory', outcomes=['barren'] * 4, escalated_on=(2,))

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1

    def test_the_barren_edge_suppression_does_not_apply_to_a_failed_streak(
        self, tmp_path
    ):
        """A failed streak is a different alarm with a different remedy;
        the nightly never fires for it at all."""
        _seed_state('dark_factory', outcomes=['failed', 'failed'])

        result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: failed streak'),
            max_barren_runs=3,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1

    @pytest.mark.parametrize(
        ('escalated_on', 'expected_escalations'),
        [
            pytest.param((4,), 0, id='nightly-at-5-escalated-tonight'),
            pytest.param((2,), 1, id='nightly-at-3-escalated-two-nights-ago'),
        ],
    )
    def test_a_non_default_threshold_reads_the_recorded_fact(
        self, tmp_path, escalated_on, expected_escalations
    ):
        """BOUNDARY ROW 6, probe half. The probe's threshold never decides
        the suppression: re-deriving it from the CLI value stayed silent
        on a night (streak == threshold) on which no nightly had posted."""
        _seed_state('dark_factory', outcomes=['barren'] * 5, escalated_on=escalated_on)

        _result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=5,
        )

        assert len(posted) == expected_escalations

    def test_a_document_from_before_the_field_posts_and_says_so(self, tmp_path):
        """BOUNDARY ROW 7. A fresh barren-at-threshold document written
        before ``barren_escalated`` existed cannot tell whether the nightly
        escalated, so it does not suppress, and the post says why."""
        _seed_state('dark_factory', outcomes=['barren'] * 3, escalated_on=(2,))
        path = trickle_state.trickle_state_path('dark_factory')
        doc = json.loads(path.read_text(encoding='utf-8'))
        del doc['barren_escalated']
        path.write_text(json.dumps(doc), encoding='utf-8')

        _result, posted = self._posted(
            tmp_path,
            progress_runner=_fails('ERROR: barren streak'),
            max_barren_runs=3,
        )

        [(_url, arguments)] = posted
        assert 'barren_escalated unrecorded' in arguments['detail']

    def test_a_missing_state_file_is_post_worthy_not_suppression_grounds(
        self, tmp_path
    ):
        result, posted = self._posted(
            tmp_path, progress_runner=_fails('ERROR: never recorded a run'),
        )

        assert len(posted) == 1

    def test_a_raising_poster_is_swallowed_best_effort(self, tmp_path, caplog):
        """A down escalation server must never mask the verdict, and the
        finding reaches the journal before the post is tried."""
        def _boom(url, arguments):
            raise RuntimeError('escalation server is down')

        config_path = _write_project_config(tmp_path, project_id='dark_factory')

        with caplog.at_level('WARNING'):
            result = check_trickle_health.run_health_check(
                project_id='dark_factory',
                config_path=config_path,
                progress_runner=_fails('ERROR: barren streak'),
                liveness_runner=_ok,
                census_runner=_ok,
                poster=_boom,
            )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED, 'the verdict is unchanged'
        assert result.escalated is False
        assert len([r for r in caplog.records if r.levelname == 'WARNING']) == 1
        [journaled] = [r.getMessage() for r in caplog.records if r.levelname == 'ERROR']
        assert journaled.startswith(
            'legibility trickle health: progress probe(s) FAILED for project dark_factory -- '
        )

    def test_an_absent_config_degrades_to_a_loud_verdict_not_a_traceback(
        self, tmp_path
    ):
        result = check_trickle_health.run_health_check(
            project_id='dark_factory',
            config_path=tmp_path / 'nope' / 'legibility.yaml',
            progress_runner=_fails('ERROR: barren streak'),
            liveness_runner=_ok,
            census_runner=_ok,
            poster=lambda url, arguments: None,
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.escalated is False

    def test_under_pytest_the_default_poster_refuses_a_real_post(self, tmp_path):
        with StubMcpServer(stateful=True) as server:
            port = int(server.url.rsplit(':', 1)[1])
            config_path = _write_project_config(
                tmp_path, project_id='dark_factory', escalation_port=port,
            )
            result = check_trickle_health.run_health_check(
                project_id='dark_factory',
                config_path=config_path,
                progress_runner=_fails('ERROR: barren streak'),
                liveness_runner=_ok,
                census_runner=_ok,
            )
            requests = server.requests

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert result.escalated is False
        assert requests == ()


class TestProjectIdResolution:
    """Which project id actually REACHES the two probes.

    THE MEASURED DEFECT, reproduced in this worktree before these tests
    were written: ``main()`` accepts ``--config`` without ``--project-id``,
    and ``run_health_check`` then handed ``project_id or ''`` to both
    probes. With a valid ``legibility.yaml`` for a HEALTHY project,
    ``check_trickle_health.py --config <yaml>`` exits 1 with ``legibility
    trickle health DEGRADED for : progress=FAILED liveness=FAILED`` — the
    progress probe resolving ``.../legibility//trickle-state.json`` and
    reporting ``missing``, the liveness probe interrogating the literal
    TEMPLATE unit ``legibility-trickle@.service``. With a reachable server
    it also POSTS one escalation stamped
    ``task_id=legibility-trickle-health-<project>``: a fabricated alarm
    attributed to a healthy project.

    This is the same divergence class GAP 3 closed at the path layer — a
    probe that guesses at the project id reads a different state file than
    the writer wrote.
    """

    def _recorder(self, calls, *, returncode=0, output='OK: probe passed'):
        """A runner that records the ``project_id`` positional it is handed."""
        def _runner(project_id, **_kwargs):
            calls.append(project_id)
            return returncode, output
        return _runner

    def test_config_only_sends_the_configs_project_id_to_both_probes(
        self, tmp_path
    ):
        """THE regression test."""
        progress_calls, liveness_calls, census_calls = [], [], []
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        check_trickle_health.run_health_check(
            project_id=None,
            config_path=config_path,
            progress_runner=self._recorder(progress_calls),
            liveness_runner=self._recorder(liveness_calls),
            census_runner=self._recorder(census_calls),
            poster=lambda url, arguments: None,
        )

        assert progress_calls == ['proj_a']
        assert liveness_calls == ['proj_a']
        assert census_calls == ['proj_a']
        # Asserted separately and deliberately: '' is the sentinel this fix
        # deletes, and asserting only the positive would still pass if a
        # future change reintroduced a DIFFERENT falsy default.
        assert '' not in progress_calls
        assert '' not in liveness_calls
        assert '' not in census_calls

    def test_config_only_on_a_healthy_project_is_quiet(self, tmp_path):
        """The operator-visible consequence, end to end."""
        posted = []
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        result = check_trickle_health.run_health_check(
            project_id=None,
            config_path=config_path,
            progress_runner=_ok,
            liveness_runner=_ok,
            census_runner=_ok,
            poster=lambda url, arguments: posted.append(arguments),
        )

        assert result.exit_code == check_trickle_health.EXIT_HEALTHY
        assert result.escalated is False
        assert posted == []
        assert 'proj_a' in result.reason
        assert 'for :' not in result.reason, (
            'the exact legibility artefact the empty project id produced'
        )

    def test_project_id_takes_precedence_over_the_configs(self, tmp_path):
        """Pins the precedence DIRECTION.

        ``scripts/legibility/check_transcript_persistence.py::_load_config``
        resolves ``--config`` FIRST for the CONFIG, but never had to
        arbitrate a project id — so the rule is stated here rather than
        assumed from the sibling."""
        progress_calls, liveness_calls, census_calls = [], [], []
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        check_trickle_health.run_health_check(
            project_id='dark_factory',
            config_path=config_path,
            progress_runner=self._recorder(progress_calls),
            liveness_runner=self._recorder(liveness_calls),
            census_runner=self._recorder(census_calls),
            poster=lambda url, arguments: None,
        )

        assert progress_calls == ['dark_factory']
        assert liveness_calls == ['dark_factory']
        assert census_calls == ['dark_factory']

    def test_the_escalation_names_the_project_that_was_actually_probed(
        self, tmp_path
    ):
        """The precedence rule must hold for the ESCALATION too, not only
        for the probes.

        MEASURED before this test was written:
        the escalation builder derived its project id from
        ``cfg.project_id`` while both probes ran with the RESOLVED one, so
        ``--project-id dark_factory --config <reify yaml>`` probed
        dark_factory and filed
        ``task_id=legibility-trickle-health-reify`` — an alarm
        misattributed to a project that was never probed. Same
        identity-divergence class GAP 3 closed at the path layer, one
        layer up: the id that names the finding must be the id that
        produced it."""
        posted = []
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        result = check_trickle_health.run_health_check(
            project_id='dark_factory',
            config_path=config_path,
            progress_runner=_fails('ERROR: never recorded a run'),
            liveness_runner=_ok,
            census_runner=_ok,
            poster=lambda url, arguments: posted.append(arguments),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1
        arguments = posted[0]
        assert arguments['task_id'] == 'legibility-trickle-health-dark_factory'
        assert arguments['agent_role'] == 'legibility-trickle-health'
        assert 'proj_a' not in arguments['task_id']
        assert 'proj_a' not in arguments['summary'], (
            'the summary must name the project that was probed, not the '
            'one whose yaml happened to supply the escalation port'
        )
        assert 'dark_factory' in arguments['summary']
        # The re-run commands must reproduce THIS verdict, so they carry
        # the probed id too.
        assert 'proj_a' not in arguments['detail']

    def test_an_unresolvable_config_without_a_project_id_runs_neither_probe(
        self, tmp_path
    ):
        """There is no project id to probe and no escalation port to post
        to, so running the probes could only manufacture the same false
        DEGRADED this fix removes.

        Non-zero rather than 0 because ``_invoke``'s own rule — a probe
        that cannot run is not evidence of health — applies a fortiori to a
        probe that was never invoked."""
        posted = []
        progress_calls, liveness_calls, census_calls = [], [], []
        config_path = tmp_path / 'nope' / 'legibility.yaml'

        result = check_trickle_health.run_health_check(
            project_id=None,
            config_path=config_path,
            progress_runner=self._recorder(progress_calls),
            liveness_runner=self._recorder(liveness_calls),
            census_runner=self._recorder(census_calls),
            poster=lambda url, arguments: posted.append(arguments),
        )

        assert result.exit_code == check_trickle_health.EXIT_UNRESOLVED
        assert result.escalated is False
        assert posted == []
        assert progress_calls == [], 'the progress probe must never be invoked'
        assert liveness_calls == [], 'the liveness probe must never be invoked'
        assert census_calls == [], 'the census probe must never be invoked'
        assert str(config_path) in result.reason, (
            'the journal line must distinguish a misconfigured invocation '
            'from a genuine probe failure'
        )

    def test_the_escalation_path_never_sees_an_empty_project_id(self, tmp_path):
        """The half of the defect that reaches an operator's inbox rather
        than a journal."""
        posted = []
        config_path = _write_project_config(tmp_path, project_id='proj_a')

        result = check_trickle_health.run_health_check(
            project_id=None,
            config_path=config_path,
            progress_runner=_fails('ERROR: never recorded a run'),
            liveness_runner=_ok,
            census_runner=_ok,
            poster=lambda url, arguments: posted.append(arguments),
        )

        assert result.exit_code == check_trickle_health.EXIT_DEGRADED
        assert len(posted) == 1
        arguments = posted[0]
        assert arguments['task_id'] == 'legibility-trickle-health-proj_a'
        assert 'for :' not in arguments['summary']
        assert 'for :' not in arguments['detail']


class TestTheDefaultRunnersReallyExecute:
    """The module's whole claim is that it EXECUTES the two probes rather
    than re-deriving their verdicts — and every other test in this file
    injects both runners, which leaves ``_run``, ``_default_progress_runner``
    and ``_default_liveness_runner`` unexecuted under pytest.

    That gap has the exact shape of the defect this task exists to close.
    ``TestTheProbesItActuallyTargets`` asserts the argv STRING; an arity
    change in ``check_trickle_progress.py`` (which gained a 4th positional
    in this same task) or a rename of a probe script would leave every one
    of those assertions green while the 04:30 timer failed nightly in
    production — shipped, bound, and quietly broken.

    Only the PROGRESS and CENSUS probes are executed for real. They read
    JSON files and never shell out, so
    ``conftest.py::_isolate_legibility_trickle_state`` is sufficient
    isolation and the subprocess inherits that same root. The liveness
    probe runs ``systemctl``, which no test in this directory may touch.
    """

    _THRESHOLDS = dict(max_barren_runs=3, max_age_hours=72, max_failed_runs=2)

    def test_the_default_progress_runner_executes_the_real_probe(self):
        """The built argv is ACCEPTED by the probe's own arity guard and
        produces its healthy verdict — the assertion an arity change would
        break."""
        _seed_state('proj_defaults_ok', outcomes=['productive'])

        returncode, output = check_trickle_health._default_progress_runner(
            'proj_defaults_ok', **self._THRESHOLDS,
        )

        assert returncode == 0, output
        assert 'OK:' in output
        assert 'productive' in output
        assert 'usage:' not in output, (
            'a usage line means the arity contract drifted, not that the '
            'pipeline is unhealthy'
        )

    def test_the_default_progress_runner_conveys_a_real_failure(self):
        """The other direction: a genuine barren streak reaches the caller
        as a non-zero returncode carrying the probe's own words."""
        _seed_state('proj_defaults_barren', outcomes=['barren'] * 3)

        returncode, output = check_trickle_health._default_progress_runner(
            'proj_defaults_barren', **self._THRESHOLDS,
        )

        assert returncode != 0
        assert 'barren' in output
        assert 'max_daily_digest_bytes' in output, (
            "the door-specific remedy must survive the subprocess boundary "
            "intact — this module forwards the probe's verdict, never its "
            "own summary of it"
        )

    def test_the_default_census_runner_executes_the_real_probe(self, tmp_path):
        census_state = tmp_path / 'census-state.json'
        census_state.write_text(json.dumps({'last_census_at': '2026-08-02'}))
        for day in (1, 2, 3):
            trickle_state.record_run(
                'dark_factory',
                trickle_state.NightRun(
                    target_date=date(2026, 9, day),
                    recorded_at=datetime.now(UTC),
                    exit_code=0,
                    counters=trickle_state.RunCounters(
                        total_records=0, zero_signal_dropped=0,
                        dedupe_collapsed=0, below_sampling_cut=0,
                        budget_skipped=0, selected_count=0,
                    ),
                    census=trickle_state.CensusObservation(
                        fired=True, last_census_at='2026-08-02',
                        census_state_path=str(census_state),
                    ),
                ),
                barren_escalated=False,
            )

        returncode, output = check_trickle_health._default_census_runner(
            'dark_factory', max_unadvanced_census_fires=3,
        )

        assert returncode == 1, output
        assert 'consecutive' in output
        assert 'usage:' not in output

    def test_run_health_check_defaults_to_the_real_progress_probe(
        self, tmp_path
    ):
        """End to end through the aggregate, with only the LIVENESS runner
        injected. Nothing else in this file proves the default runner is
        actually WIRED to ``run_health_check`` rather than merely
        importable."""
        _seed_state('proj_defaults_e2e', outcomes=['productive'])

        result = check_trickle_health.run_health_check(
            project_id='proj_defaults_e2e',
            config_path=tmp_path / 'absent' / 'legibility.yaml',
            liveness_runner=_ok,
            census_runner=_ok,
            poster=lambda url, arguments: None,
        )

        assert result.exit_code == check_trickle_health.EXIT_HEALTHY
        assert result.progress_ok is True
        assert 'OK:' in result.progress_output
        assert 'proj_defaults_e2e' in result.progress_output

    def test_a_renamed_probe_script_is_a_FAILED_verdict(
        self, tmp_path, monkeypatch
    ):
        """The rename regression, made executable. GAP 2 was a probe
        nothing invoked; a probe invoked at a path that no longer exists is
        the same absence with a unit around it, so it must be LOUD."""
        monkeypatch.setattr(
            check_trickle_health, 'PROGRESS_SCRIPT',
            tmp_path / 'renamed_away.py',
        )

        returncode, output = check_trickle_health._default_progress_runner(
            'proj_defaults_ok', **self._THRESHOLDS,
        )

        assert returncode != 0
        assert 'renamed_away.py' in output, (
            'the output must name the path it could not find, so the '
            'journal line says what to fix'
        )

    def test_a_probe_binary_that_cannot_be_EXECUTED_is_a_FAILED_verdict(
        self, tmp_path
    ):
        """``_run``'s ``OSError`` branch, unreachable through the two
        default argvs (their argv[0] is ``sys.executable`` and ``bash``).
        A probe that cannot run is not evidence of health — never a
        traceback out of the unit, never a pass."""
        returncode, output = check_trickle_health._run(
            [str(tmp_path / 'no-such-binary'), 'dark_factory'],
        )

        assert returncode == 1
        assert 'no-such-binary' in output
        assert 'not evidence of health' in output


class TestNoVerdictIsNeverAVerdictCode:
    """A crash and a verdict are distinguishable by exit status alone —
    the property ``check_trickle_health_liveness.sh`` relies on. Runs the
    REAL script, because Python's own uncaught-exception status is what a
    top-level import failure produces, and no in-process call reaches it."""

    @pytest.mark.parametrize('argv, stderr_marker', [
        pytest.param(
            [
                sys.executable, '-c',
                "import runpy, sys; sys.modules['legibility.alarm'] = None; "
                f"sys.argv = [{str(SCRIPT)!r}, '--project-id', 'proj_a']; "
                f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')",
            ],
            'ModuleNotFoundError',
            id='import-failure',
        ),
        pytest.param([sys.executable, str(SCRIPT)], 'usage', id='usage-error'),
    ])
    def test_a_run_that_reaches_no_verdict_exits_with_neither_verdict_code(
        self, argv, stderr_marker
    ):
        completed = subprocess.run(
            argv, capture_output=True, text=True, timeout=60, check=False,
        )

        assert completed.returncode not in (
            check_trickle_health.EXIT_HEALTHY, check_trickle_health.EXIT_DEGRADED,
        ), (
            f'exit {completed.returncode} is a verdict code, so a liveness '
            f'probe would read this crash as a verdict.\n'
            f'stdout: {completed.stdout}\nstderr: {completed.stderr}'
        )
        assert stderr_marker in completed.stderr, completed.stderr
