"""Tests for scripts/sitting/fleet_state.py — stamped fleet measurements for the return brief (task 5376)."""
from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
import subprocess
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import orchestrator_projects
import pytest
from escalation.models import Escalation
from escalation.shadow_ruling import ShadowRuling, agreement_report
from fake_systemctl import install_fake_systemctl, systemctl_calls
from landing_history import landing_repo
from orchestrator.decision_registry import DecisionRecord, normalize_escalations_dir
from shared.testing_landing_history import LandingRepo, record_merge_done, record_train
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from sitting import fleet_state as mod
from sitting import inventory, payloads
from sitting.payloads import AgreedMarker, PreparedMarker

from orchestrator import digest

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

NOW = datetime(2026, 9, 26, 5, 30, tzinfo=UTC)
WINDOW = mod.Window(NOW - timedelta(days=1), NOW)
IN_WINDOW = '2026-09-25T18:00:00+00:00'
BEFORE_WINDOW = '2026-09-20T18:00:00+00:00'
THREE_DAYS_AGO = (NOW - timedelta(days=3)).isoformat()
TWENTY_DAYS_AGO = (NOW - timedelta(days=20)).isoformat()
UNIT = 'orchestrator-dark-factory.service'
NO_UNITS = mod.OrchestratorUnits(
    scan=orchestrator_projects.UnitScan(roots={}, problems=()), active_state=lambda _unit: 'inactive')

_RUNS_SCHEMA = """
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, run_id TEXT NOT NULL, task_id TEXT,
    event_type TEXT NOT NULL, phase TEXT, role TEXT, data TEXT DEFAULT '{}', cost_usd REAL, duration_ms INTEGER
);
CREATE TABLE invocations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, task_id TEXT, project_id TEXT NOT NULL,
    account_name TEXT NOT NULL, model TEXT NOT NULL, role TEXT NOT NULL, cost_usd REAL NOT NULL DEFAULT 0.0,
    duration_ms INTEGER NOT NULL DEFAULT 0, capped INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL, completed_at TEXT NOT NULL
);
CREATE TABLE task_results (
    run_id TEXT NOT NULL, task_id TEXT NOT NULL, project_id TEXT NOT NULL, title TEXT,
    outcome TEXT NOT NULL, completed_at TEXT, PRIMARY KEY (run_id, task_id)
);
CREATE TABLE scheduler_state (
    project_id TEXT PRIMARY KEY, pause_reason TEXT NOT NULL, pause_at TEXT NOT NULL, set_by_run_id TEXT NOT NULL,
    ewa_value REAL, pause_class TEXT, hold_owner TEXT, expires_at TEXT
);
"""


def _completed(conn: sqlite3.Connection, task_id: str, outcome: str, at: str) -> None:
    conn.execute(
        "INSERT INTO events (timestamp, run_id, task_id, event_type, data) VALUES (?, 'r1', ?, 'task_completed', ?)",
        (at, task_id, json.dumps({'outcome': outcome})),
    )


def _invocation(conn: sqlite3.Connection, task_id: str | None, model: str, role: str, cost: float, capped: int,
                at: str = IN_WINDOW) -> None:
    conn.execute(
        'INSERT INTO invocations (run_id, task_id, project_id, account_name, model, role, cost_usd, capped, '
        "started_at, completed_at) VALUES ('r1', ?, 'dark_factory', 'acct', ?, ?, ?, ?, ?, ?)",
        (task_id, model, role, cost, capped, at, at),
    )


def _build_runs_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_RUNS_SCHEMA)
        for task_id in ('1', '2', '3'):
            _completed(conn, task_id, 'done', IN_WINDOW)
        _completed(conn, '4', 'blocked', IN_WINDOW)
        _completed(conn, '5', 'done', BEFORE_WINDOW)
        _completed(conn, '6', 'done', IN_WINDOW)
        _invocation(conn, '1', 'claude-opus', 'implementer', 1.5, 0)
        _invocation(conn, '1', 'claude-opus', 'implementer', 2.5, 1)
        _invocation(conn, '4', 'claude-sonnet', 'reviewer', 0.5, 0)
        _invocation(conn, '9', 'claude-opus', 'implementer', 9.0, 1, at=BEFORE_WINDOW)
        conn.execute("INSERT INTO task_results VALUES ('r1', '1', 'dark_factory', 't1', 'done', ?)", (IN_WINDOW,))
        conn.execute("INSERT INTO task_results VALUES ('r1', '4', 'dark_factory', 't4', 'blocked', ?)", (IN_WINDOW,))
        conn.commit()
    finally:
        conn.close()
    return path


def _record_landings(runs_db: Path, repo: LandingRepo) -> None:
    """One landing before the window, then a fast-forward and a two-member train inside it: 3 landed."""
    conn = sqlite3.connect(runs_db)
    try:
        record_merge_done(conn, '5', repo.fast_forward('landed before the window'), BEFORE_WINDOW)
        record_merge_done(conn, '1', repo.fast_forward('task 1'), IN_WINDOW)
        record_train(conn, '3', ['2', '3'], repo.merge('task/2'), IN_WINDOW)
        conn.commit()
    finally:
        conn.close()


def _write_escalation(queue: Path, *, subdir: str = '', **fields) -> Escalation:
    fields.setdefault('task_id', fields['id'].split('-')[1])
    fields.setdefault('agent_role', 'escalation-watcher-auto')
    fields.setdefault('severity', 'blocking')
    fields.setdefault('category', 'design_concern')
    fields.setdefault('summary', f"summary of {fields['id']}")
    fields.setdefault('timestamp', '2026-09-24T05:30:00+00:00')
    esc = Escalation(**fields)
    target = queue / subdir if subdir else queue
    target.mkdir(parents=True, exist_ok=True)
    (target / f'{esc.id}.json').write_text(esc.to_json())
    return esc


def _resolved(queue: Path, esc_id: str, *, resolved_at: str = IN_WINDOW, **fields) -> Escalation:
    fields.setdefault('level', 2)
    fields.setdefault('resolved_by', 'interactive')
    return _write_escalation(queue, id=esc_id, status='resolved', resolved_at=resolved_at, **fields)


def _write_decision(fleet: Path, **fields) -> DecisionRecord:
    fields.setdefault('project', 'dark_factory')
    fields.setdefault('text', f"question {fields['id']}")
    fields.setdefault('filed_at', IN_WINDOW)
    record = DecisionRecord(**fields)
    decisions = fleet / 'decisions'
    decisions.mkdir(parents=True, exist_ok=True)
    (decisions / f'{record.id}.json').write_text(record.to_json())
    return record


def _prepared(recommendation: str = 'A', no_lean_reason: str = '') -> str:
    return payloads.render_prepared_marker(PreparedMarker(
        recommendation=recommendation, no_lean_reason=no_lean_reason, sitting_id='s1', prepared_at=IN_WINDOW,
    ))


def _agreed(answer: str, agreed: bool | None) -> str:
    return payloads.render_agreed_marker(AgreedMarker(answer=answer, agreed=agreed, answer_rounds=1, at=IN_WINDOW))


def _note(*lines: str) -> str:
    return payloads.append_markers('Leo ruled; triage note prose', *lines)


def _snapshot(root: Path) -> dict[Path, tuple[bytes, int]]:
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob('*') if path.is_file()}


@pytest.fixture
def df(tmp_path, make_tasks_db, project_root_with_tasks_db) -> Path:
    root = tmp_path / 'src' / 'dark-factory'
    make_tasks_db([
        {'id': 10, 'status': 'blocked', 'title': 'blocked behind an open escalation'},
        {'id': 11, 'status': 'blocked', 'title': 'blocked with nothing open'},
        {'id': 12, 'status': 'pending'},
        {'id': 13, 'status': 'done'},
    ], directory=project_root_with_tasks_db(root).parent)
    _record_landings(_build_runs_db(mod.runs_db_path(root)), landing_repo(root))
    queue = root / 'data' / 'escalations'
    _write_escalation(queue, id='esc-10-1', level=1, category='infra_issue')
    _resolved(queue, 'esc-10-2')
    _write_escalation(queue, id='esc-12-1', level=2)
    return root


def _pending(*queues: Path, tmp_path: Path):
    return inventory.collect_open_items(queue_dirs=[str(q) for q in queues], decisions_root=tmp_path / 'fleet',
                                        now=NOW).pending


class TestMeasurement:
    def test_is_frozen_and_stamped(self):
        measurement = mod.Measurement(3, NOW.isoformat(), 'runs.db', 'ok')

        assert (measurement.value, measurement.measured_at, measurement.source, measurement.status) == (
            3, NOW.isoformat(), 'runs.db', 'ok')
        assert measurement.ok
        with pytest.raises(dataclasses.FrozenInstanceError):
            measurement.value = 4  # type: ignore[misc]

    @pytest.mark.parametrize('status', ['', 'OK', 'missing', 'degraded'])
    def test_rejects_a_status_outside_the_vocabulary(self, status):
        with pytest.raises(ValueError, match='status'):
            mod.Measurement(0, NOW.isoformat(), 'runs.db', status)  # type: ignore[arg-type]

    @pytest.mark.parametrize('field', ['measured_at', 'source'])
    def test_an_unstamped_measurement_is_unrepresentable(self, field):
        stamped = {'value': 0, 'measured_at': NOW.isoformat(), 'source': 'runs.db', 'status': 'ok'}

        with pytest.raises(ValueError, match=field):
            mod.Measurement(**{**stamped, field: ''})

    @pytest.mark.parametrize('status', ['source_missing', 'unreadable'])
    def test_a_flagged_measurement_must_state_its_shortfall(self, status):
        with pytest.raises(ValueError, match='shortfall'):
            mod.Measurement(0, NOW.isoformat(), 'runs.db', status)

        flagged = mod.Measurement(0, NOW.isoformat(), 'runs.db', status,
                                  shortfalls=(inventory.Shortfall('runs_db', 'runs.db', 'absent'),))
        assert not flagged.ok

    def test_window_is_aware_and_ordered(self):
        assert mod.Window.trailing(NOW, days=1) == WINDOW
        with pytest.raises(ValueError, match='aware'):
            mod.Window(datetime(2026, 9, 25), datetime(2026, 9, 26))
        with pytest.raises(ValueError, match='start'):
            mod.Window(NOW, NOW - timedelta(days=1))


class TestLanded:
    def test_counts_landings_as_the_digest_does_not_done_runs(self, df):
        runs_db = mod.runs_db_path(df)

        measurement = mod.landed(runs_db, WINDOW, now=NOW, repo=df)

        conn = sqlite3.connect(runs_db)
        try:
            digest_landings = digest.query_landings_in_window(conn, df, *WINDOW.iso())
            done_runs = digest.query_count_done_in_window(conn, *WINDOW.iso())
        finally:
            conn.close()
        assert measurement.status == 'ok'
        assert measurement.value == digest_landings == 3
        assert measurement.value != done_runs
        assert measurement.measured_at == NOW.isoformat()
        assert measurement.source == str(runs_db)

    def test_a_root_that_is_not_a_git_repository_is_unreadable(self, df, tmp_path):
        plain = tmp_path / 'plain'
        plain.mkdir()

        measurement = mod.landed(mod.runs_db_path(df), WINDOW, now=NOW, repo=plain)

        assert (measurement.value, measurement.status) == (0, 'unreadable')
        (gap,) = measurement.shortfalls
        assert gap.path == str(plain)
        assert 'GitUnavailable' in gap.reason

    def test_a_train_event_with_neither_payload_is_unreadable(self, df):
        runs_db = mod.runs_db_path(df)
        conn = sqlite3.connect(runs_db)
        try:
            conn.execute(
                'INSERT INTO events (timestamp, run_id, task_id, event_type, data) '
                "VALUES (?, 'r1', '7', 'train_merged', '{}')",
                (IN_WINDOW,),
            )
            conn.commit()
        finally:
            conn.close()

        measurement = mod.landed(runs_db, WINDOW, now=NOW, repo=df)

        assert (measurement.value, measurement.status) == (0, 'unreadable')
        (gap,) = measurement.shortfalls
        assert gap.path == str(df)
        assert 'UnrecognisedTrainEvent' in gap.reason

    def test_a_missing_runs_db_is_a_flagged_zero(self, df, tmp_path):
        runs_db = tmp_path / 'absent' / 'runs.db'

        measurement = mod.landed(runs_db, WINDOW, now=NOW, repo=df)

        assert (measurement.value, measurement.status) == (0, 'source_missing')
        assert str(runs_db) in measurement.shortfalls[0].path
        assert not runs_db.parent.exists()

    def test_a_file_that_is_not_a_database_is_unreadable(self, df, tmp_path):
        runs_db = tmp_path / 'runs.db'
        runs_db.write_bytes(b'this is not sqlite at all, not even close' * 4)

        measurement = mod.landed(runs_db, WINDOW, now=NOW, repo=df)

        assert (measurement.value, measurement.status) == (0, 'unreadable')

    def test_a_database_without_the_events_table_is_unreadable_not_zero(self, df, tmp_path):
        runs_db = tmp_path / 'runs.db'
        conn = sqlite3.connect(runs_db)
        conn.execute('CREATE TABLE unrelated (x INTEGER)')
        conn.close()

        measurement = mod.landed(runs_db, WINDOW, now=NOW, repo=df)

        assert measurement.status == 'unreadable'
        assert 'events' in measurement.shortfalls[0].reason


def _drifted_runs_db(path: Path) -> Path:
    """Every table the digest's queries read, none of the columns they read."""
    conn = sqlite3.connect(path)
    conn.executescript('CREATE TABLE events (id INTEGER); CREATE TABLE invocations (id INTEGER); '
                       'CREATE TABLE task_results (id INTEGER);')
    conn.close()
    return path


class TestQueryFailureIsUnreadableNotZero:
    """The digest's readers answer a failed query with the zero of a quiet night; the page must not."""

    @pytest.mark.parametrize('measure', [
        lambda runs_db, repo: mod.landed(runs_db, WINDOW, now=NOW, repo=repo),
        lambda runs_db, _repo: mod.spend_and_cap_hits(runs_db, WINDOW, now=NOW),
    ], ids=['landed', 'spend'])
    def test_a_query_over_drifted_columns_is_unreadable_not_zero(self, df, tmp_path, measure):
        runs_db = _drifted_runs_db(tmp_path / 'runs.db')

        measurement = measure(runs_db, df)

        assert measurement.status == 'unreadable'
        assert 'no such column' in measurement.shortfalls[0].reason
        assert measurement.shortfalls[0].path == str(runs_db)

    def test_with_logging_disabled_a_clean_read_is_ok_and_a_failed_one_unreadable(self, df, tmp_path):
        logging.disable(logging.CRITICAL)
        try:
            clean = mod.landed(mod.runs_db_path(df), WINDOW, now=NOW, repo=df)
            failed = mod.landed(_drifted_runs_db(tmp_path / 'runs.db'), WINDOW, now=NOW, repo=df)
        finally:
            logging.disable(logging.NOTSET)

        assert (clean.status, clean.value) == ('ok', 3)
        assert failed.status == 'unreadable'
        assert 'no such column' in failed.shortfalls[0].reason

    def test_a_clean_read_is_still_ok(self, df):
        assert mod.landed(mod.runs_db_path(df), WINDOW, now=NOW, repo=df).status == 'ok'


class TestStuck:
    def test_one_row_per_blocked_task_with_its_open_escalation_or_an_explicit_none(self, df, tmp_path):
        pending = _pending(df / 'data' / 'escalations', tmp_path=tmp_path)

        measurement = mod.stuck(df, pending, now=NOW)

        assert measurement.status == 'ok'
        assert measurement.source == str(df / '.taskmaster' / 'tasks' / 'tasks.db')
        rows = {row.task_id: row for row in measurement.value}
        assert set(rows) == {'10', '11'}
        assert rows['10'].open_escalations is not None
        (open_esc,) = rows['10'].open_escalations
        assert (open_esc.escalation_id, open_esc.category, open_esc.level) == ('esc-10-1', 'infra_issue', 1)
        assert open_esc.age_days == pytest.approx(2.0)
        assert open_esc.queue_dir == normalize_escalations_dir(df / 'data' / 'escalations')
        assert 'esc-10-1' in rows['10'].reason and 'infra_issue' in rows['10'].reason
        assert 'data/escalations' in rows['10'].reason
        assert rows['11'].open_escalations == ()
        assert rows['11'].reason == mod.NO_OPEN_ESCALATION == 'blocked with no open escalation'
        assert rows['10'].title == 'blocked behind an open escalation'

    def test_reasons_come_from_the_inventorys_parse_not_a_later_read_of_the_queue(self, df, tmp_path):
        queue = df / 'data' / 'escalations'
        pending = _pending(queue, tmp_path=tmp_path)
        (queue / 'esc-10-1.json').unlink()
        _write_escalation(queue, id='esc-11-1', level=1)

        rows = {row.task_id: row for row in mod.stuck(df, pending, now=NOW).value}

        assert [e.escalation_id for e in rows['10'].open_escalations or ()] == ['esc-10-1']
        assert rows['11'].open_escalations == ()

    def test_an_unreadable_root_record_is_a_stated_shortfall(self, df, tmp_path):
        queue = df / 'data' / 'escalations'
        (queue / 'esc-11-9.json').write_text('{not json')

        measurement = mod.stuck(df, _pending(queue, tmp_path=tmp_path), now=NOW)

        assert measurement.status == 'ok'
        assert [s.path for s in measurement.shortfalls] == [str(queue / 'esc-11-9.json')]

    def test_rows_are_frozen(self, df, tmp_path):
        row = mod.stuck(df, _pending(df / 'data' / 'escalations', tmp_path=tmp_path), now=NOW).value[0]

        with pytest.raises(dataclasses.FrozenInstanceError):
            row.title = 'changed'  # type: ignore[misc]

    def test_an_unindexed_queue_makes_the_reason_unknown_never_none_open(self, df):
        measurement = mod.stuck(df, {}, now=NOW)

        assert {row.open_escalations for row in measurement.value} == {None}
        assert all(row.reason != mod.NO_OPEN_ESCALATION for row in measurement.value)
        assert measurement.shortfalls

    @pytest.mark.parametrize(('contents', 'status'), [(None, 'source_missing'), (b'garbage' * 20, 'unreadable')])
    def test_an_unreadable_tasks_db_is_a_stated_shortfall(self, tmp_path, contents, status):
        root = tmp_path / 'proj'
        if contents is not None:
            db = root / '.taskmaster' / 'tasks' / 'tasks.db'
            db.parent.mkdir(parents=True)
            db.write_bytes(contents)

        measurement = mod.stuck(root, {}, now=NOW)

        assert (measurement.value, measurement.status) == ((), status)
        assert 'tasks.db' in measurement.shortfalls[0].path


class TestSpendAndCapHits:
    def test_equals_the_digest_model_role_rollup_cells(self, df):
        runs_db = mod.runs_db_path(df)

        measurement = mod.spend_and_cap_hits(runs_db, WINDOW, now=NOW)

        expected = digest.model_role_rollup(runs_db, WINDOW.start.isoformat(), WINDOW.end.isoformat())
        assert measurement.status == 'ok'
        assert measurement.value == tuple(expected.rows)
        cells = {(row.model, row.role): row for row in measurement.value}
        opus = cells[('claude-opus', 'implementer')]
        assert (opus.total_cost_usd, opus.cap_hit_rate, opus.cost_per_done) == (4.0, 0.5, 4.0)
        assert cells[('claude-sonnet', 'reviewer')].cost_per_done is None

    def test_a_missing_runs_db_is_a_flagged_empty_rollup(self, tmp_path):
        measurement = mod.spend_and_cap_hits(tmp_path / 'runs.db', WINDOW, now=NOW)

        assert (measurement.value, measurement.status) == ((), 'source_missing')

    @pytest.mark.parametrize('table', ['events', 'invocations', 'task_results'])
    def test_a_runs_db_missing_a_table_the_rollup_reads_is_unreadable_naming_it(self, tmp_path, table):
        runs_db = _build_runs_db(tmp_path / 'runs.db')
        conn = sqlite3.connect(runs_db)
        try:
            conn.execute(f'DROP TABLE {table}')
            conn.commit()
        finally:
            conn.close()

        measurement = mod.spend_and_cap_hits(runs_db, WINDOW, now=NOW)

        assert (measurement.value, measurement.status) == ((), 'unreadable')
        assert table in measurement.shortfalls[0].reason


class TestAutonomousCloses:
    """Windowed on when a close HAPPENED (``closed_at``), never on when its decision was filed."""

    @pytest.fixture
    def fleet(self, tmp_path) -> Path:
        fleet = tmp_path / 'fleet'
        evidence = 'Leo 2026-09-25: "take option A"\nquoted from esc-5580-4'
        _write_decision(fleet, id='answered-in', state='answered', escalation_id='esc-1-1', closing_evidence=evidence,
                        closed_at='2026-09-25T20:00:00+00:00')
        _write_decision(fleet, id='dropped-in', state='dropped', closing_evidence='superseded by task 7',
                        closed_at='2026-09-25T19:00:00+00:00')
        _write_decision(fleet, id='filed-before-closed-in', state='answered', filed_at=BEFORE_WINDOW,
                        closing_evidence='a long-open gate closed last night', closed_at='2026-09-25T21:00:00+00:00')
        _write_decision(fleet, id='closed-before', state='answered', filed_at=BEFORE_WINDOW,
                        closing_evidence='an older close', closed_at='2026-09-21T00:00:00+00:00')
        _write_decision(fleet, id='evidence-undated', state='answered', closing_evidence='closed before closed_at')
        _write_decision(fleet, id='evidence-bad-stamp', state='dropped', closing_evidence='hand-edited',
                        closed_at='last tuesday')
        _write_decision(fleet, id='answered-bare', state='answered')
        _write_decision(fleet, id='open-with-evidence', closing_evidence='never closed')
        return fleet

    def test_window_closes_carry_evidence_verbatim_and_a_lifetime_count(self, fleet):
        measurement = mod.autonomous_closes(fleet, WINDOW, now=NOW)

        assert measurement.status == 'ok'
        closes = {close.decision_id: close for close in measurement.value.in_window}
        assert closes['answered-in'].evidence == 'Leo 2026-09-25: "take option A"\nquoted from esc-5580-4'
        assert (closes['answered-in'].state, closes['answered-in'].escalation_id) == ('answered', 'esc-1-1')
        assert measurement.value.lifetime == 6

    def test_a_close_filed_before_the_window_counts_when_it_closed_inside_it(self, fleet):
        closes = mod.autonomous_closes(fleet, WINDOW, now=NOW).value

        assert [close.decision_id for close in closes.in_window] == [
            'dropped-in', 'answered-in', 'filed-before-closed-in',
        ]
        late = closes.in_window[-1]
        assert (late.filed_at, late.closed_at) == (BEFORE_WINDOW, '2026-09-25T21:00:00+00:00')

    def test_an_undated_close_is_shown_never_dropped(self, fleet):
        closes = mod.autonomous_closes(fleet, WINDOW, now=NOW).value

        assert [(close.decision_id, close.closed_at) for close in closes.undated] == [
            ('evidence-bad-stamp', 'last tuesday'), ('evidence-undated', ''),
        ]
        assert not {'evidence-bad-stamp', 'evidence-undated', 'closed-before'} & {
            close.decision_id for close in closes.in_window
        }

    def test_an_unreadable_record_is_a_shortfall_not_a_silent_skip(self, fleet):
        (fleet / 'decisions' / 'corrupt.json').write_text('{not json')

        measurement = mod.autonomous_closes(fleet, WINDOW, now=NOW)

        assert measurement.status == 'ok'
        assert [shortfall.path for shortfall in measurement.shortfalls] == [str(fleet / 'decisions' / 'corrupt.json')]

    def test_a_missing_registry_is_flagged(self, tmp_path):
        measurement = mod.autonomous_closes(tmp_path / 'no-fleet', WINDOW, now=NOW)

        assert measurement.status == 'source_missing'
        assert (measurement.value.in_window, measurement.value.undated, measurement.value.lifetime) == ((), (), 0)


def _shadow(ruling_class: str, action: str) -> str:
    return ShadowRuling(ruling_class=ruling_class, proposed_action=action, evidence='probe cleared',
                        confidence=0.9).to_note_line()


class TestStandingPolicyRulings:
    def test_folds_the_per_queue_agreement_reports(self, tmp_path):
        first, second = tmp_path / 'a' / 'data' / 'escalations', tmp_path / 'b' / 'data' / 'escalations'
        cls = 'infra_issue_transient_self_cleared'
        _resolved(first, 'esc-1-1', triage_note=_shadow(cls, 'close_only'), resolution_action='close_only',
                  ruled_by_human=True)
        _resolved(first, 'esc-1-2', triage_note=_shadow(cls, 'close_only'), resolution_action='resume',
                  ruled_by_human=True)
        _resolved(second, 'esc-2-1', triage_note=_shadow(cls, 'close_only'), resolution_action='close_only',
                  ruled_by_human=True)
        _write_escalation(second, id='esc-2-2', triage_note=_shadow(cls, 'resume'))

        measurement = mod.standing_policy_rulings([str(first), str(second)], WINDOW, now=NOW)

        per_queue = [agreement_report(q, since=WINDOW.start, until=WINDOW.end) for q in (first, second)]
        queue_rows = [row for report in per_queue if (row := report.for_class(cls)) is not None]
        folded = measurement.value.report.for_class(cls)
        assert measurement.status == 'ok'
        assert folded is not None
        assert (folded.agreed, folded.diverged) == (2, 1) == (
            sum(row.agreed for row in queue_rows), sum(row.diverged for row in queue_rows))
        assert measurement.value.report.unresolved_lifetime == 1
        assert (measurement.value.report.since, measurement.value.report.until) == (WINDOW.start, WINDOW.end)

    def test_with_no_adopted_class_it_states_shadow_only_rather_than_rendering_empty(self, df):
        measurement = mod.standing_policy_rulings([str(df / 'data' / 'escalations')], WINDOW, now=NOW)

        assert measurement.status == 'ok'
        assert measurement.value.report.classes == ()
        assert 'shadow-only' in measurement.value.statement
        assert 'measurement' in measurement.value.statement

    def test_no_existing_queue_is_flagged(self, tmp_path):
        measurement = mod.standing_policy_rulings([str(tmp_path / 'nowhere')], WINDOW, now=NOW)

        assert measurement.status == 'source_missing'
        assert measurement.shortfalls[0].path == str(tmp_path / 'nowhere')


class TestPreparerTrial:
    @pytest.fixture
    def queue(self, tmp_path) -> Path:
        queue = tmp_path / 'data' / 'escalations'
        _resolved(queue, 'esc-1-1', triage_note=_note(_prepared('A'), _agreed('A', True)), resolution_turns=1)
        _resolved(queue, 'esc-2-1', triage_note=_note(_prepared('A'), _agreed('B', False)), resolution_turns=3)
        _resolved(queue, 'esc-3-1', triage_note=_note(_prepared('', 'two live readings'), _agreed('B', None)),
                  resolution_turns=2)
        _resolved(queue, 'esc-4-1', subdir='archive/2026-09-25',
                  triage_note=_note(_prepared('A'), _agreed('B', False), _agreed('A', True)))
        _resolved(queue, 'esc-5-1', triage_note=_note('x_prepared: {not json', _agreed('A', True)))
        _resolved(queue, 'esc-6-1', triage_note=_note(_prepared('A')))
        _resolved(queue, 'esc-7-1', triage_note=_note(_prepared('A'), 'x_agreed: {"answer": "A"}'))
        _resolved(queue, 'esc-8-1', resolved_at=BEFORE_WINDOW, triage_note=_note(_prepared('A'), _agreed('A', True)),
                  resolution_turns=9)
        _write_escalation(queue, id='esc-9-1', level=2, triage_note=_note(_prepared('A'), _agreed('A', True)))
        _resolved(queue, 'esc-10-1', resolution_turns=5)
        _resolved(queue, 'esc-11-1', level=1, resolution_turns=7)
        return queue

    def test_agreement_counts_the_last_agreed_marker_and_excludes_rejected_ones(self, queue):
        measurement = mod.preparer_trial([str(queue)], WINDOW, now=NOW)

        trial = measurement.value
        assert measurement.status == 'ok'
        trailing = trial.trailing
        assert (trailing.n, trailing.denominator, trailing.numerator) == (6, 4, 3)
        assert trailing.rate == pytest.approx(3 / 4)
        assert (trailing.no_lean, trailing.unanswered, trailing.rejected) == (1, 1, 2)
        assert trial.lifetime == trailing

    def test_resolution_turns_distribution_over_resolved_l2s_in_the_window(self, queue):
        turns = mod.preparer_trial([str(queue)], WINDOW, now=NOW).value.resolution_turns

        assert (turns.resolved, turns.with_turns, turns.median, turns.total) == (8, 4, 2.5, 11)

    def test_a_record_resolved_three_days_ago_counts_in_the_trailing_and_lifetime_agreement_not_the_turns(
        self, tmp_path,
    ):
        queue = tmp_path / 'data' / 'escalations'
        _resolved(queue, 'esc-1-1', resolved_at=THREE_DAYS_AGO,
                  triage_note=_note(_prepared('A'), _agreed('A', True)), resolution_turns=4)

        trial = mod.preparer_trial([str(queue)], WINDOW, now=NOW).value

        assert (trial.trailing.n, trial.trailing.numerator, trial.trailing.denominator) == (1, 1, 1)
        assert (trial.lifetime.n, trial.lifetime.numerator, trial.lifetime.denominator) == (1, 1, 1)
        turns = trial.resolution_turns
        assert (turns.resolved, turns.with_turns, turns.median, turns.total) == (0, 0, None, 0)

    def test_a_record_resolved_twenty_days_ago_counts_in_lifetime_only(self, tmp_path):
        queue = tmp_path / 'data' / 'escalations'
        _resolved(queue, 'esc-1-1', resolved_at=TWENTY_DAYS_AGO,
                  triage_note=_note(_prepared('A'), _agreed('A', True)))

        trial = mod.preparer_trial([str(queue)], WINDOW, now=NOW).value

        assert (trial.trailing.n, trial.trailing.denominator, trial.trailing.rate) == (0, 0, None)
        assert (trial.lifetime.n, trial.lifetime.numerator, trial.lifetime.denominator) == (1, 1, 1)

    def test_the_trailing_window_reaches_back_trial_window_days(self, tmp_path):
        queue = tmp_path / 'data' / 'escalations'
        bound = NOW - timedelta(days=mod.TRIAL_WINDOW_DAYS)
        _resolved(queue, 'esc-1-1', resolved_at=(bound + timedelta(hours=1)).isoformat(),
                  triage_note=_note(_prepared('A'), _agreed('A', True)))
        _resolved(queue, 'esc-2-1', resolved_at=(bound - timedelta(hours=1)).isoformat(),
                  triage_note=_note(_prepared('A'), _agreed('B', False)))

        trial = mod.preparer_trial([str(queue)], WINDOW, now=NOW).value

        assert (trial.trailing.n, trial.trailing.numerator, trial.trailing.denominator) == (1, 1, 1)
        assert (trial.lifetime.n, trial.lifetime.numerator, trial.lifetime.denominator) == (2, 1, 2)

    def test_a_resolved_record_with_no_parsable_resolved_at_counts_in_lifetime_only(self, tmp_path):
        queue = tmp_path / 'data' / 'escalations'
        _resolved(queue, 'esc-1-1', resolved_at='', triage_note=_note(_prepared('A'), _agreed('A', True)))

        trial = mod.preparer_trial([str(queue)], WINDOW, now=NOW).value

        assert trial.trailing.n == 0
        assert trial.lifetime.n == 1

    def test_a_queue_with_no_marker_stamped_record_reads_zero_of_zero_in_both_windows(self, tmp_path):
        queue = tmp_path / 'data' / 'escalations'
        _resolved(queue, 'esc-1-1', resolution_turns=2)
        _resolved(queue, 'esc-2-1', resolved_at=TWENTY_DAYS_AGO)

        measurement = mod.preparer_trial([str(queue)], WINDOW, now=NOW)

        assert measurement.status == 'ok'
        for agreement in (measurement.value.trailing, measurement.value.lifetime):
            assert (agreement.n, agreement.denominator, agreement.rate) == (0, 0, None)

    def test_no_existing_queue_is_flagged(self, tmp_path):
        measurement = mod.preparer_trial([str(tmp_path / 'nowhere')], WINDOW, now=NOW)

        assert measurement.status == 'source_missing'


class TestCrossProject:
    def test_keyed_by_canonical_token_and_an_absent_root_is_stated_not_omitted(self, df, tmp_path):
        bare = tmp_path / 'src' / 'reify'
        bare.mkdir(parents=True)
        pending = _pending(df / 'data' / 'escalations', tmp_path=tmp_path)

        states = mod.measure_projects([df, bare], pending, window=WINDOW, now=NOW, units=NO_UNITS)

        assert set(states) == {'dark_factory', 'reify'}
        assert states['dark_factory'].landed.value == 3
        assert states['dark_factory'].root == str(df)
        reify = states['reify']
        for measurement in (reify.landed, reify.stuck, reify.spend, reify.standing_policy, reify.trial):
            assert measurement.status == 'source_missing'
            assert measurement.shortfalls
            assert measurement.measured_at == NOW.isoformat()

    def test_a_projects_queues_are_its_own(self, df, tmp_path):
        recon = df / 'data' / 'reconciliation' / 'escalations'
        _write_escalation(recon, id='esc-11-1', level=0, category='risk_identified')
        pending = _pending(df / 'data' / 'escalations', recon, tmp_path=tmp_path)

        state = mod.measure_projects([df], pending, window=WINDOW, now=NOW, units=NO_UNITS)['dark_factory']

        rows = {row.task_id: row for row in state.stuck.value}
        assert rows['11'].open_escalations is not None
        assert [(e.escalation_id, e.queue_dir) for e in rows['11'].open_escalations] == [
            ('esc-11-1', normalize_escalations_dir(recon))]
        assert 'data/reconciliation/escalations' in rows['11'].reason
        assert state.standing_policy.source == ', '.join(
            normalize_escalations_dir(q) for q in (df / 'data' / 'escalations', recon))

    def test_a_second_root_folding_to_a_measured_token_is_flagged_on_every_measurement(self, df, tmp_path):
        twin = tmp_path / 'elsewhere' / 'dark_factory'
        twin.mkdir(parents=True)

        states = mod.measure_projects([df, twin], _pending(tmp_path=tmp_path), window=WINDOW, now=NOW, units=NO_UNITS)

        assert list(states) == ['dark_factory']
        kept = states['dark_factory']
        assert kept.root == str(df) and kept.landed.value == 3
        for measurement in (kept.landed, kept.stuck, kept.spend, kept.standing_policy, kept.trial):
            collision = [s for s in measurement.shortfalls if s.path == str(twin)]
            assert collision and 'dark_factory' in collision[0].reason and str(df) in collision[0].reason

    def test_one_root_spelled_twice_is_measured_once_with_no_collision(self, df, tmp_path):
        states = mod.measure_projects([df, f'{df}/'], _pending(tmp_path=tmp_path), window=WINDOW, now=NOW, units=NO_UNITS)

        assert list(states) == ['dark_factory']
        assert not any(s.source == 'project_root' for s in states['dark_factory'].landed.shortfalls)

    def test_a_measurement_that_raises_is_unreadable_and_the_others_still_answer(self, df, tmp_path, monkeypatch):
        def pathological(*_args, **_kwargs):
            raise RuntimeError('pathological record: simulated')

        monkeypatch.setattr(mod, 'agreement_report', pathological)
        pending = _pending(df / 'data' / 'escalations', tmp_path=tmp_path)

        state = mod.measure_projects([df], pending, window=WINDOW, now=NOW, units=NO_UNITS)['dark_factory']

        assert state.standing_policy.status == 'unreadable'
        (failure,) = state.standing_policy.shortfalls
        assert 'RuntimeError' in failure.reason and 'simulated' in failure.reason
        assert state.standing_policy.measured_at == NOW.isoformat()
        assert (state.landed.status, state.stuck.status, state.spend.status, state.trial.status) == ('ok',) * 4

    def test_a_naive_now_is_still_a_configuration_error(self, df, tmp_path):
        with pytest.raises(ValueError, match='aware'):
            mod.measure_projects([df], _pending(tmp_path=tmp_path), window=WINDOW, now=NOW.replace(tzinfo=None), units=NO_UNITS)


def _units_by_root(states: Mapping[Path, str]) -> mod.OrchestratorUnits:
    """One unit per root, named after it, whose ActiveState is *states*' entry for that root."""
    by_unit = {f'orchestrator-{root.name}.service': state for root, state in states.items()}
    scan = orchestrator_projects.UnitScan(
        roots={root.resolve(): (f'orchestrator-{root.name}.service',) for root in states}, problems=())
    return mod.OrchestratorUnits(scan=scan, active_state=by_unit.__getitem__)


def _units(root: Path, probe: Callable[[str], str], *, problems: tuple[str, ...] = ()) -> mod.OrchestratorUnits:
    scan = orchestrator_projects.UnitScan(roots={root.resolve(): (UNIT,)}, problems=problems)
    return mod.OrchestratorUnits(scan=scan, active_state=probe)


def _pause(runs_db: Path, reason: str) -> None:
    conn = sqlite3.connect(runs_db)
    try:
        conn.execute("INSERT INTO scheduler_state (project_id, pause_reason, pause_at, set_by_run_id) "
                     "VALUES ('dark_factory', ?, ?, 'r1')", (reason, IN_WINDOW))
        conn.commit()
    finally:
        conn.close()


class TestSystemctlActiveState:
    def test_returns_the_printed_state_of_the_user_unit(self, tmp_path, monkeypatch):
        calls = install_fake_systemctl(tmp_path / 'bin', monkeypatch, {UNIT: 'active'})

        assert mod.systemctl_active_state(UNIT) == 'active'
        assert systemctl_calls(calls) == [['--user', 'show', '--property=ActiveState', '--value', UNIT]]

    def test_a_failing_systemctl_raises(self, tmp_path, monkeypatch):
        install_fake_systemctl(tmp_path / 'bin', monkeypatch, {UNIT: 'active'}, exit_code=1)

        with pytest.raises(subprocess.CalledProcessError):
            mod.systemctl_active_state(UNIT)

    def test_a_missing_binary_raises(self, tmp_path, monkeypatch):
        empty = tmp_path / 'empty-path'
        empty.mkdir()
        monkeypatch.setenv('PATH', str(empty))

        with pytest.raises(OSError):
            mod.systemctl_active_state(UNIT)


class TestUnitActive:
    @pytest.mark.parametrize(('state', 'active'), [('active', True), ('reloading', True), ('inactive', False),
                                                   ('failed', False)])
    def test_the_units_state_decides(self, df, state, active):
        measurement = mod.unit_active(df, _units(df, {UNIT: state}.__getitem__), now=NOW)

        assert (measurement.value, measurement.status) == (active, 'ok')
        assert UNIT in measurement.source
        assert measurement.measured_at == NOW.isoformat()

    def test_a_root_no_unit_names_is_unreadable_while_the_scan_has_problems(self, df, tmp_path):
        other = tmp_path / 'src' / 'reify'
        other.mkdir(parents=True)
        problems = ('/units/orchestrator-x.service: no ExecStart',)

        measurement = mod.unit_active(other, _units(df, {UNIT: 'active'}.__getitem__, problems=problems), now=NOW)

        assert (measurement.value, measurement.status) == (False, 'unreadable')
        assert 'no orchestrator unit' in measurement.source
        assert [gap.reason for gap in measurement.shortfalls] == list(problems)

    def test_a_clean_scan_naming_no_unit_for_the_root_is_a_measured_not_running(self, df, tmp_path):
        other = tmp_path / 'src' / 'reify'
        other.mkdir(parents=True)

        measurement = mod.unit_active(other, _units(df, {UNIT: 'active'}.__getitem__), now=NOW)

        assert (measurement.value, measurement.status, measurement.shortfalls) == (False, 'ok', ())

    def test_an_inactive_named_unit_is_unreadable_while_the_scan_has_problems(self, df):
        problems = ('/units/orchestrator-x.service: no ExecStart',)

        measurement = mod.unit_active(df, _units(df, {UNIT: 'inactive'}.__getitem__, problems=problems), now=NOW)

        assert (measurement.value, measurement.status) == (False, 'unreadable')
        assert set(problems) <= {gap.reason for gap in measurement.shortfalls}

    def test_a_probe_that_raises_is_unreadable_naming_the_unit_and_exception(self, df):
        def probe(_unit: str) -> str:
            raise subprocess.CalledProcessError(1, ['systemctl'])

        measurement = mod.unit_active(df, _units(df, probe), now=NOW)

        assert measurement.status == 'unreadable'
        (gap,) = measurement.shortfalls
        assert gap.path == UNIT
        assert 'CalledProcessError' in gap.reason


class TestSchedulerPause:
    def test_a_pause_row_is_its_reason(self, df):
        _pause(mod.runs_db_path(df), 'cost ceiling reached')

        measurement = mod.scheduler_pause(mod.runs_db_path(df), now=NOW)

        assert (measurement.value, measurement.status) == ('cost ceiling reached', 'ok')

    def test_no_row_is_none(self, df):
        measurement = mod.scheduler_pause(mod.runs_db_path(df), now=NOW)

        assert (measurement.value, measurement.status) == (None, 'ok')

    def test_a_runs_db_without_the_table_is_unreadable(self, tmp_path):
        runs_db = tmp_path / 'runs.db'
        conn = sqlite3.connect(runs_db)
        conn.execute('CREATE TABLE events (id INTEGER)')
        conn.close()

        assert mod.scheduler_pause(runs_db, now=NOW).status == 'unreadable'

    def test_a_missing_runs_db_is_source_missing(self, tmp_path):
        runs_db = tmp_path / 'absent' / 'runs.db'

        assert mod.scheduler_pause(runs_db, now=NOW).status == 'source_missing'
        assert not runs_db.parent.exists()


class TestNewEscalations:
    def test_counts_records_filed_in_the_window_in_either_tier_at_any_level_and_status(self, df):
        queue = df / 'data' / 'escalations'
        _write_escalation(queue, id='esc-20-1', level=0, timestamp=IN_WINDOW)
        _resolved(queue, 'esc-21-1', subdir='archive', timestamp=IN_WINDOW)
        _write_escalation(queue, id='esc-22-1', level=2, timestamp=BEFORE_WINDOW)

        measurement = mod.new_escalations([str(queue)], WINDOW, now=NOW)

        assert (measurement.value, measurement.status, measurement.shortfalls) == (2, 'ok', ())

    def test_an_unparsable_record_is_a_shortfall_on_an_ok_measurement(self, df):
        queue = df / 'data' / 'escalations'
        (queue / 'esc-99-1.json').write_text('{not json')

        measurement = mod.new_escalations([str(queue)], WINDOW, now=NOW)

        assert (measurement.value, measurement.status) == (0, 'ok')
        assert [gap.path for gap in measurement.shortfalls] == [str(queue / 'esc-99-1.json')]

    def test_no_existing_queue_is_source_missing(self, tmp_path):
        measurement = mod.new_escalations([str(tmp_path / 'nowhere')], WINDOW, now=NOW)

        assert (measurement.value, measurement.status) == (0, 'source_missing')


def _quiet_root(tmp_path: Path, name: str = 'reify', *, git: bool = True) -> Path:
    """A root with a runs.db and an empty queue, no landing and no escalation; a git repo unless *git* is False."""
    root = tmp_path / 'src' / name
    root.mkdir(parents=True)
    if git:
        landing_repo(root)
    runs_db = mod.runs_db_path(root)
    runs_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(runs_db)
    conn.executescript(_RUNS_SCHEMA)
    conn.close()
    (root / 'data' / 'escalations').mkdir(parents=True)
    return root


def _measure(root: Path, state: str) -> mod.ProjectState:
    (measured,) = mod.measure_projects([root], {}, window=WINDOW, now=NOW, units=_units_by_root({root: state})).values()
    return measured


class TestActivity:
    def test_every_root_given_appears_exactly_once(self, df, tmp_path):
        quiet = _quiet_root(tmp_path)

        states = mod.measure_projects([df, quiet], {}, window=WINDOW, now=NOW,
                                      units=_units_by_root({df: 'active', quiet: 'inactive'}))

        assert [state.root for state in states.values()] == [str(df), str(quiet)]

    def test_an_active_unit_with_a_pause_row_is_active_and_paused(self, df):
        _pause(mod.runs_db_path(df), 'cost ceiling reached')

        state = _measure(df, 'active')

        assert state.active and state.inactive_reason is None
        assert (state.unit_active.value, state.pause_reason.value) == (True, 'cost ceiling reached')

    def test_an_inactive_unit_with_no_landing_and_no_escalation_is_inactive(self, tmp_path):
        state = _measure(_quiet_root(tmp_path), 'inactive')

        assert not state.active
        assert state.inactive_reason == mod.INACTIVE_REASON

    def test_a_landing_in_the_window_keeps_an_inactive_unit_active(self, tmp_path):
        quiet = _quiet_root(tmp_path)
        conn = sqlite3.connect(mod.runs_db_path(quiet))
        record_merge_done(conn, '1', landing_repo(quiet).fast_forward('landed'), IN_WINDOW)
        conn.commit()
        conn.close()

        state = _measure(quiet, 'inactive')

        assert state.landed.value == 1 and state.active

    def test_an_escalation_filed_in_the_window_keeps_an_inactive_unit_active(self, tmp_path):
        quiet = _quiet_root(tmp_path)
        _write_escalation(quiet / 'data' / 'escalations', id='esc-30-1', timestamp=IN_WINDOW)

        state = _measure(quiet, 'inactive')

        assert state.new_escalations.value == 1 and state.active

    def test_an_unmeasured_zero_never_hides_a_project(self, tmp_path):
        state = _measure(_quiet_root(tmp_path, git=False), 'inactive')

        assert state.landed.status == 'unreadable'
        assert state.active and state.inactive_reason is None

    def test_an_unlistable_units_dir_never_hides_a_quiet_project(self, tmp_path):
        quiet = _quiet_root(tmp_path)
        units = mod.OrchestratorUnits(orchestrator_projects.scan_units(tmp_path / 'no-such-units'),
                                      lambda _unit: 'inactive')

        (state,) = mod.measure_projects([quiet], {}, window=WINDOW, now=NOW, units=units).values()

        assert state.unit_active.status == 'unreadable'
        assert state.active and state.inactive_reason is None

    def test_activity_is_derived_from_the_measurements_of_a_frozen_state(self, tmp_path):
        state = _measure(_quiet_root(tmp_path), 'inactive')

        pytest.raises(dataclasses.FrozenInstanceError, setattr, state, 'unit_active', state.unit_active)
        revived = dataclasses.replace(state, unit_active=dataclasses.replace(state.unit_active, value=True))
        assert (state.active, revived.active) == (False, True)
        assert revived.inactive_reason is None


class TestReadOnly:
    def test_no_gatherer_writes_anything(self, df, tmp_path):
        fleet = tmp_path / 'fleet'
        _write_decision(fleet, id='answered-in', state='answered', closing_evidence='quoted')
        queue = df / 'data' / 'escalations'
        before = _snapshot(tmp_path)
        dirs_before = sorted(path for path in tmp_path.rglob('*') if path.is_dir())

        pending = _pending(queue, tmp_path=tmp_path)
        mod.landed(mod.runs_db_path(df), WINDOW, now=NOW, repo=df)
        mod.spend_and_cap_hits(mod.runs_db_path(df), WINDOW, now=NOW)
        mod.stuck(df, pending, now=NOW)
        mod.autonomous_closes(fleet, WINDOW, now=NOW)
        mod.standing_policy_rulings([str(queue), str(tmp_path / 'nowhere')], WINDOW, now=NOW)
        mod.preparer_trial([str(queue)], WINDOW, now=NOW)
        mod.measure_projects([df, tmp_path / 'src' / 'absent'], pending, window=WINDOW, now=NOW, units=NO_UNITS)

        assert _snapshot(tmp_path) == before
        assert sorted(path for path in tmp_path.rglob('*') if path.is_dir()) == dirs_before
        assert not list(tmp_path.rglob('*.lock'))
