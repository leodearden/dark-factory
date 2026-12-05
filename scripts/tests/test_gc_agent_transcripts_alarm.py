"""Tests for scripts/gc_agent_transcripts_alarm.py, which escalates off the retention sweep's JSON report.

The sweep (scripts/gc_agent_transcripts.py) always exits 0, so its one-line
report is the only signal; the alarm reads that line on stdin and files one
escalate_info per alarm reason. Driven through its public seams only: the
escalation poster is injected, the scripts/tests/test_quality_snapshot_alarm.py
precedent, and the real escalation server is never touched. The end-to-end test
at the bottom feeds the REAL sweep's stdout to the alarm, which pins that the
alarm reads exactly the key names the sweep emits.
"""
from __future__ import annotations

import copy
import datetime
import io
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gc_agent_transcripts_alarm as alarm
import pytest
from escalation.categories import require_registered_category
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

NOW = datetime.datetime(2026, 12, 2, 1, 16, tzinfo=datetime.UTC)
ESCALATION_URL = 'http://x/mcp'
ROOT = '/srv/dark-factory/data/orchestrator/agent-transcripts'
JOURNAL_COMMAND = 'journalctl --user -u transcript-retention-sweep.service'
ARGUMENT_KEYS = {'task_id', 'agent_role', 'category', 'severity', 'summary', 'detail', 'evidence'}
EVIDENCE_KEYS = {'observation', 'measured_at', 'ref'}
SWEEP = Path(__file__).resolve().parent.parent / 'gc_agent_transcripts.py'
DAY = 86_400


def _clean_report() -> dict:
    """A report in the shape the sweep prints, with nothing to alarm on."""
    return {
        'root': ROOT,
        'now': 1_764_638_160.0,
        'check': False,
        'caps': {'max_age_days': 90, 'max_task_dirs': 100_000},
        'scanned': 7320,
        'kept': 6199,
        'pruned': 1121,
        'reason_counts': {'age': 1121},
        'count_cap': {
            'bound': False,
            'age_axis_disabled': False,
            'max_task_dirs': 100_000,
            'pruned': 0,
            'truncated': 0,
            'oldest_dropped_age_days': None,
            'effective_window_days': None,
        },
        'derived_bound': {
            'measured': True,
            'peak_per_day': 170,
            'mean_per_day': 53.7,
            'complete_days': 136,
            'safety_factor': 3,
            'required_max_task_dirs': 45_900,
            'max_task_dirs': 100_000,
            'breached': False,
        },
        'removed': 1121,
        'removed_paths': [],
        'failed': 0,
        'failed_paths': [],
    }


def _with_failures(report: dict, paths: list[str]) -> dict:
    report = copy.deepcopy(report)
    report['failed'] = len(paths)
    report['failed_paths'] = paths
    return report


def _with_truncation(report: dict, *, age_axis_disabled: bool = False) -> dict:
    report = copy.deepcopy(report)
    report['count_cap'].update(
        bound=True,
        age_axis_disabled=age_axis_disabled,
        max_task_dirs=5000,
        pruned=2400,
        truncated=2300,
        oldest_dropped_age_days=89.5,
        effective_window_days=41.3,
    )
    return report


def _with_breach(report: dict) -> dict:
    report = copy.deepcopy(report)
    report['derived_bound'].update(peak_per_day=412, required_max_task_dirs=111_240, breached=True)
    return report


def _parsed(report: dict) -> alarm.GcReport:
    return alarm.parse_report(json.dumps(report))


def _kinds(report: dict) -> list[alarm.AlarmKind]:
    return [one.kind for one in alarm.alarms(_parsed(report))]


def _only(report: dict, kind: alarm.AlarmKind) -> alarm.Alarm:
    (one,) = [one for one in alarm.alarms(_parsed(report)) if one.kind is kind]
    return one


class TestAlarms:
    def test_a_clean_report_raises_nothing(self):
        assert alarm.alarms(_parsed(_clean_report())) == ()

    def test_rmtree_failures_are_an_infra_issue_naming_the_paths(self):
        paths = [f'{ROOT}/4101', f'{ROOT}/4102']

        found = _only(_with_failures(_clean_report(), paths), alarm.AlarmKind.PRUNE_FAILURES)

        assert _kinds(_with_failures(_clean_report(), paths)) == [alarm.AlarmKind.PRUNE_FAILURES]
        assert found.kind.category == 'infra_issue'
        assert '2' in found.summary
        for path in paths:
            assert path in found.detail

    def test_a_long_failure_list_is_bounded_and_points_at_the_journal(self):
        extra = 3
        paths = [f'{ROOT}/t{n:04d}' for n in range(alarm.FAILED_PATHS_SHOWN + extra)]

        detail = _only(_with_failures(_clean_report(), paths), alarm.AlarmKind.PRUNE_FAILURES).detail

        for path in paths[:alarm.FAILED_PATHS_SHOWN]:
            assert path in detail
        for path in paths[alarm.FAILED_PATHS_SHOWN:]:
            assert path not in detail
        assert f'{extra} more' in detail
        assert JOURNAL_COMMAND in detail

    def test_a_count_cap_that_truncates_the_age_window_is_a_risk(self):
        found = _only(_with_truncation(_clean_report()), alarm.AlarmKind.WINDOW_TRUNCATED)

        assert _kinds(_with_truncation(_clean_report())) == [alarm.AlarmKind.WINDOW_TRUNCATED]
        assert found.kind.category == 'risk_identified'
        for fact in ('41.3', '5000', '2300'):
            assert fact in found.summary + found.detail, fact

    def test_count_only_retention_binding_as_configured_is_not_an_alarm(self):
        assert _kinds(_with_truncation(_clean_report(), age_axis_disabled=True)) == []

    def test_a_breached_derived_bound_is_a_risk_carrying_its_numbers_and_remedy(self):
        found = _only(_with_breach(_clean_report()), alarm.AlarmKind.DERIVED_BOUND_BREACHED)

        assert _kinds(_with_breach(_clean_report())) == [alarm.AlarmKind.DERIVED_BOUND_BREACHED]
        assert found.kind.category == 'risk_identified'
        text = found.summary + found.detail
        for fact in ('412', '111240', '100000'):
            assert fact in text, fact
        for pointer in (
            'scripts/gc_agent_transcripts.py::required_max_task_dirs',
            'MEASURED_PEAK_PER_DAY',
            'plans/transcript-preservation-seam-prd.md',
            'D8',
            'D11',
        ):
            assert pointer in found.detail, pointer

    def test_several_conditions_raise_one_alarm_each(self):
        report = _with_breach(_with_truncation(_with_failures(_clean_report(), [f'{ROOT}/1'])))

        assert sorted(_kinds(report), key=lambda kind: kind.slug) == sorted(
            [
                alarm.AlarmKind.PRUNE_FAILURES,
                alarm.AlarmKind.WINDOW_TRUNCATED,
                alarm.AlarmKind.DERIVED_BOUND_BREACHED,
            ],
            key=lambda kind: kind.slug,
        )

    @pytest.mark.parametrize('kind', list(alarm.AlarmKind), ids=lambda kind: kind.slug)
    def test_every_kind_files_under_a_category_the_escalation_server_registers(self, kind):
        require_registered_category(kind.category)


def _drop(report: dict, *path: str) -> dict:
    report = copy.deepcopy(report)
    block = report
    for key in path[:-1]:
        block = block[key]
    del block[path[-1]]
    return report


class TestParseReport:
    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('', id='empty'),
            pytest.param('\n', id='blank-line'),
            pytest.param('gc_agent_transcripts: Traceback (most recent call last)', id='not-json'),
            pytest.param('[1, 2]', id='json-array'),
            pytest.param('"report"', id='json-string'),
        ],
    )
    def test_text_that_is_not_a_report_object_is_unreadable(self, text):
        with pytest.raises(alarm.ReportUnreadable):
            alarm.parse_report(text)

    @pytest.mark.parametrize(
        'path',
        [
            ('check',),
            ('failed',),
            ('failed_paths',),
            ('count_cap',),
            ('count_cap', 'bound'),
            ('count_cap', 'age_axis_disabled'),
            ('count_cap', 'effective_window_days'),
            ('derived_bound',),
            ('derived_bound', 'breached'),
            ('derived_bound', 'required_max_task_dirs'),
        ],
        ids=lambda path: '.'.join(path),
    )
    def test_a_report_missing_a_key_the_alarm_reads_is_unreadable_naming_it(self, path):
        with pytest.raises(alarm.ReportUnreadable, match=path[-1]):
            alarm.parse_report(json.dumps(_drop(_clean_report(), *path)))

    def test_a_key_of_the_wrong_type_is_unreadable(self):
        report = _clean_report()
        report['failed'] = '3'

        with pytest.raises(alarm.ReportUnreadable, match='failed'):
            alarm.parse_report(json.dumps(report))

    def test_it_reads_the_sweep_line_with_its_trailing_newline(self):
        parsed = alarm.parse_report(json.dumps(_with_breach(_clean_report())) + '\n')

        assert parsed.check is False
        assert parsed.derived_bound.breached is True


class TestEscalationArguments:
    @pytest.mark.parametrize(
        'report',
        [
            pytest.param(_with_failures(_clean_report(), [f'{ROOT}/1']), id='failures'),
            pytest.param(_with_truncation(_clean_report()), id='truncation'),
            pytest.param(_with_breach(_clean_report()), id='breach'),
        ],
    )
    def test_every_alarm_files_one_info_under_the_sweeps_own_task_id(self, report):
        (one,) = alarm.alarms(_parsed(report))

        arguments = alarm.escalation_arguments(one, now=NOW)

        assert set(arguments) == ARGUMENT_KEYS
        assert arguments['task_id'] == 'transcript-retention-sweep'
        assert arguments['agent_role'] == 'transcript-retention-sweep'
        assert arguments['severity'] == 'info'
        assert arguments['category'] == one.kind.category
        assert arguments['summary'] == one.summary != ''
        assert arguments['detail'] == one.detail
        (evidence,) = arguments['evidence']
        assert set(evidence) == EVIDENCE_KEYS
        assert evidence['measured_at'] == NOW.isoformat()
        assert evidence['ref'] == one.kind.slug


class _Recorder:
    def __init__(self, reply: object = None, raises: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._reply = {'status': 'queued'} if reply is None else reply
        self._raises = raises

    def __call__(self, base_url: str, arguments: Mapping[str, object]) -> object:
        self.calls.append((base_url, dict(arguments)))
        if self._raises is not None:
            raise self._raises
        return self._reply

    @property
    def refs(self) -> list[str]:
        return [arguments['evidence'][0]['ref'] for _, arguments in self.calls]


def _main(text: str, poster: _Recorder) -> int:
    return alarm.main(['--escalation-url', ESCALATION_URL], stdin=io.StringIO(text), poster=poster)


class TestMain:
    def test_a_clean_report_posts_nothing_and_exits_0(self, capsys):
        poster = _Recorder()

        assert _main(json.dumps(_clean_report()), poster) == 0

        assert poster.calls == []
        assert capsys.readouterr().err == ''

    def test_each_alarm_is_posted_to_the_named_servers_base_as_its_own_escalation(self, capsys):
        report = _with_breach(_with_truncation(_with_failures(_clean_report(), [f'{ROOT}/1'])))
        poster = _Recorder()

        assert _main(json.dumps(report), poster) == 0

        assert {base for base, _ in poster.calls} == {'http://x'}
        assert sorted(poster.refs) == sorted([
            alarm.AlarmKind.PRUNE_FAILURES.slug,
            alarm.AlarmKind.WINDOW_TRUNCATED.slug,
            alarm.AlarmKind.DERIVED_BOUND_BREACHED.slug,
        ])
        err = capsys.readouterr().err
        for _, arguments in poster.calls:
            assert f'gc_agent_transcripts_alarm: {arguments["summary"]}' in err

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('', id='empty'),
            pytest.param('not json', id='not-json'),
            pytest.param('[]', id='json-array'),
            pytest.param(json.dumps(_drop(_clean_report(), 'derived_bound')), id='missing-key'),
        ],
    )
    def test_no_readable_report_files_one_report_unreadable_infra_issue(self, text, capsys):
        poster = _Recorder()

        assert _main(text, poster) == 0

        ((_, arguments),) = poster.calls
        assert arguments['evidence'][0]['ref'] == alarm.AlarmKind.REPORT_UNREADABLE.slug
        assert arguments['category'] == 'infra_issue'
        assert JOURNAL_COMMAND in arguments['detail']
        assert arguments['summary'] in capsys.readouterr().err

    def test_a_dry_run_report_prints_what_it_would_file_posts_nothing_and_exits_3(self, capsys):
        report = _with_breach(_with_failures(_clean_report(), [f'{ROOT}/1']))
        report['check'] = True
        poster = _Recorder()

        assert _main(json.dumps(report), poster) == 3

        assert poster.calls == []
        err = capsys.readouterr().err
        for one in alarm.alarms(_parsed(report)):
            assert one.summary in err
        assert 'would file' in err

    @pytest.mark.parametrize(
        ('text', 'would_file'),
        [
            pytest.param('', 'left no readable report', id='no-report'),
            pytest.param(
                json.dumps(_with_breach(_clean_report())),
                'count cap is below its derived bound',
                id='an-alarming-real-run-report',
            ),
        ],
    )
    def test_check_prints_what_it_would_file_and_posts_nothing_whatever_the_report_says(
        self, text, would_file, capsys,
    ):
        poster = _Recorder()

        code = alarm.main(['--check', '--escalation-url', ESCALATION_URL], stdin=io.StringIO(text), poster=poster)

        assert code == 3
        assert poster.calls == []
        (line,) = capsys.readouterr().err.splitlines()
        assert line.startswith('gc_agent_transcripts_alarm: would file: ')
        assert would_file in line

    def test_a_dry_run_with_nothing_to_file_exits_0_silently(self, capsys):
        poster = _Recorder()

        code = alarm.main(
            ['--check', '--escalation-url', ESCALATION_URL], stdin=io.StringIO(json.dumps(_clean_report())), poster=poster,
        )

        assert code == 0
        assert poster.calls == []
        assert capsys.readouterr().err == ''

    @pytest.mark.parametrize(
        'poster',
        [
            pytest.param(_Recorder(raises=ConnectionError('refused')), id='raises'),
            pytest.param(_Recorder(reply={'error': 'nope'}), id='refused'),
        ],
    )
    def test_a_post_that_does_not_land_exits_2_after_attempting_every_alarm(self, poster, capsys):
        report = _with_breach(_with_truncation(_clean_report()))

        assert _main(json.dumps(report), poster) == 2

        assert len(poster.calls) == 2
        assert 'Traceback' not in capsys.readouterr().err

    def test_the_default_poster_fails_loud_against_an_unreachable_server(self, capsys):
        code = alarm.main(
            ['--escalation-url', 'http://127.0.0.1:1/mcp'],
            stdin=io.StringIO(json.dumps(_with_breach(_clean_report()))),
        )

        assert code == 2
        err = capsys.readouterr().err
        assert '127.0.0.1:1' in err, err
        assert 'Traceback' not in err

    def test_it_posts_to_the_server_the_factory_roots_config_names(self, tmp_path):
        (tmp_path / 'dark-factory-orchestrator.yaml').write_text('escalation:\n  port: 8102\n')
        poster = _Recorder()

        code = alarm.main(
            ['--factory-root', str(tmp_path)], stdin=io.StringIO(json.dumps(_with_breach(_clean_report()))), poster=poster,
        )

        assert code == 0
        assert [base for base, _ in poster.calls] == ['http://127.0.0.1:8102']

    def test_a_factory_root_naming_no_escalation_server_exits_2_posting_nothing(self, tmp_path, capsys):
        poster = _Recorder()

        code = alarm.main(
            ['--factory-root', str(tmp_path)], stdin=io.StringIO(json.dumps(_with_breach(_clean_report()))), poster=poster,
        )

        assert code == 2
        assert poster.calls == []
        err = capsys.readouterr().err
        assert 'could not be found' in err
        assert str(tmp_path) in err


class TestDefaultEscalationUrl:
    def test_it_is_the_url_the_factory_roots_orchestrator_config_names(self, tmp_path):
        (tmp_path / 'dark-factory-orchestrator.yaml').write_text('escalation:\n  port: 8102\n')

        assert alarm.default_escalation_url(tmp_path) == 'http://127.0.0.1:8102/mcp'

    def test_a_root_that_names_no_escalation_server_is_refused_naming_the_root(self, tmp_path):
        with pytest.raises(alarm.NoEscalationServer, match=str(tmp_path)):
            alarm.default_escalation_url(tmp_path)


def _archive_one_dir_per_day(root: Path, *, now: float, days: int) -> None:
    """One task dir per UTC day for *days* days ending at *now*: enough complete days to measure a rate."""
    for age in range(days):
        transcript = root / f'task{age:02d}' / 'enc' / 'session.jsonl'
        transcript.parent.mkdir(parents=True)
        transcript.write_bytes(b'x')
        mtime = now - age * DAY
        os.utime(transcript, (mtime, mtime))


def test_the_alarm_fires_off_the_real_sweeps_report_while_the_sweep_exits_0(tmp_path):
    """The acceptance demonstration: success by exit code, alarm off the report.

    A cap of 2 over ten fresh dirs truncates the age window (WINDOW_TRUNCATED)
    and sits far below a 1/day peak's requirement (DERIVED_BOUND_BREACHED).
    """
    root = tmp_path / 'agent-transcripts'
    now = 1_000_000_000.0
    _archive_one_dir_per_day(root, now=now, days=10)

    sweep = subprocess.run(
        [sys.executable, str(SWEEP), '--root', str(root), '--now', str(now), '--max-task-dirs', '2'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sweep.returncode == 0, sweep.stderr

    poster = _Recorder()
    assert alarm.main(
        ['--escalation-url', ESCALATION_URL], stdin=io.StringIO(sweep.stdout), poster=poster,
    ) == 0

    assert sorted(poster.refs) == sorted([
        alarm.AlarmKind.WINDOW_TRUNCATED.slug,
        alarm.AlarmKind.DERIVED_BOUND_BREACHED.slug,
    ])
