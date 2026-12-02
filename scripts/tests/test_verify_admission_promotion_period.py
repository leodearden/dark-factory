"""Tests for verify_admission_promotion_period.py — the p95 task-leg admission wait, rounded up to the hour.

A task-role leg's wait is ``granted_at - arrived_at`` from its ISO stamps. Rows
count when their event timestamp is in [start, end + 1 day), legs when their
arrival is in [start, end).
"""
from __future__ import annotations

import sqlite3
import statistics
from datetime import UTC, datetime, timedelta

import pytest
import verify_admission_promotion_period as mod

END = datetime(2026, 11, 30, tzinfo=UTC)
WINDOW = mod.window_ending(END, days=14)
START = END - timedelta(days=14)
MID = START + timedelta(days=7)


def _leg(arrived_at: datetime, wait_secs: float | None, *, waited_secs: float = 1.0) -> dict:
    granted_at = None if wait_secs is None else (arrived_at + timedelta(seconds=wait_secs)).isoformat()
    return {
        'plan_id': 'p', 'module': 'm', 'scope_kind': 'full_suite', 'order': 'arrival',
        'arrived_at': arrived_at.isoformat(), 'granted_at': granted_at, 'waited_secs': waited_secs,
        'depth_at_arrival': 0, 'slot_held': True, 'flock_wait_secs': 0.01, 'held_secs': 5.0,
        'rc': 0, 'timed_out': False,
    }


def _row(timestamp: datetime, legs: list[dict], *, role: str = 'task') -> dict:
    return {
        'timestamp': timestamp.isoformat(), 'event_type': 'verify_admission_plan',
        'task_id': '42' if role == 'task' else None, 'phase': 'verify', 'role': role,
        'data': {
            'plan_id': 'p', 'task_id': '42' if role == 'task' else None, 'role': role,
            'outcome': 'returned', 'order': 'arrival', 'plan_arrival_at': timestamp.isoformat(),
            'completed_at': timestamp.isoformat(), 'legs': legs,
        },
    }


def test_a_task_legs_wait_is_granted_minus_arrived_not_its_waited_secs(make_runs_db):
    db = make_runs_db([_row(MID + timedelta(hours=1), [_leg(MID, 600.0, waited_secs=1.0)])])

    assert mod.load_task_waits(db, WINDOW).waits == (600.0,)


def test_background_legs_are_excluded_and_counted(make_runs_db):
    db = make_runs_db([
        _row(MID, [_leg(MID, 60.0)]),
        _row(MID, [_leg(MID, 9000.0), _leg(MID, 9000.0)], role='background'),
    ])

    sample = mod.load_task_waits(db, WINDOW)

    assert sample.waits == (60.0,)
    assert sample.background_legs == 2


def test_a_leg_never_granted_does_not_count(make_runs_db):
    db = make_runs_db([_row(MID, [_leg(MID, None), _leg(MID, 30.0)])])

    sample = mod.load_task_waits(db, WINDOW)

    assert sample.waits == (30.0,)
    assert sample.ungranted_legs == 1


def test_legs_count_by_arrival_in_the_half_open_window(make_runs_db):
    db = make_runs_db([_row(END, [
        _leg(START - timedelta(seconds=1), 1.0),
        _leg(START, 2.0),
        _leg(END - timedelta(seconds=1), 3.0),
        _leg(END, 4.0),
    ])])

    assert mod.load_task_waits(db, WINDOW).waits == (2.0, 3.0)


def test_rows_count_by_timestamp_up_to_a_day_past_the_window(make_runs_db):
    late_leg = END - timedelta(hours=1)
    db = make_runs_db([
        _row(START - timedelta(seconds=1), [_leg(START, 1.0)]),
        _row(END + timedelta(hours=23), [_leg(late_leg, 2.0)]),
        _row(END + timedelta(days=1), [_leg(late_leg, 3.0)]),
    ])

    assert mod.load_task_waits(db, WINDOW).waits == (2.0,)


def test_the_window_ends_at_end_and_spans_days():
    assert (WINDOW.start, WINDOW.end) == (START, END)


@pytest.mark.parametrize('values', [[0.0, 100.0], [float(v) for v in range(1, 101)], [5.0, 1.0, 3.0, 9.0]])
def test_the_p95_is_linear_interpolation(values):
    assert mod.p95(values) == pytest.approx(statistics.quantiles(values, n=100, method='inclusive')[94])


def test_the_p95_of_two_points_interpolates_between_them():
    assert mod.p95([0.0, 100.0]) == pytest.approx(95.0)


@pytest.mark.parametrize(('p95_secs', 'period'), [
    (13135.0, 14400), (14400.0, 14400), (3600.5, 7200), (1.0, 3600),
])
def test_the_period_is_the_p95_rounded_up_to_the_hour(p95_secs, period):
    assert mod.promotion_period(p95_secs) == period


def test_the_report_names_n_the_window_the_raw_p95_and_the_config_line(make_runs_db, capsys):
    db = make_runs_db([_row(MID, [_leg(MID, 13135.0) for _ in range(21)])])

    rc = mod.main(['--db', str(db), '--end', END.isoformat(), '--days', '14'])

    out = capsys.readouterr().out
    assert rc == 0
    assert 'n=21' in out
    assert START.isoformat() in out and END.isoformat() in out
    assert '13135' in out
    assert out.rstrip().splitlines()[-1] == 'verify_admission_priority_age_secs: 14400'


def test_no_qualifying_legs_says_so_and_exits_non_zero(make_runs_db, capsys):
    db = make_runs_db([_row(MID, [_leg(MID, 60.0)], role='background')])

    rc = mod.main(['--db', str(db), '--end', END.isoformat()])

    assert rc != 0
    captured = capsys.readouterr()
    assert 'no task-role legs' in captured.out + captured.err
    assert 'verify_admission_priority_age_secs' not in captured.out


def test_the_db_is_opened_read_only_so_a_missing_db_is_an_error_not_a_new_file(tmp_path):
    missing = tmp_path / 'absent.db'

    with pytest.raises(sqlite3.OperationalError):
        mod.load_task_waits(missing, WINDOW)
    assert not missing.exists()
