"""Tests for scripts/merge_lane_throughput.py — the merge-lane baseline reporter.

Every number asserted here is a KNOWN ANSWER computed by hand from a
programmatically-built fixture ``runs.db``. Deliberately NO test asserts a
number read from a live store: ``data/orchestrator/runs.db`` is mutated
continuously by the running orchestrator, so a live-number assertion would be
non-hermetic and would self-invalidate within hours (plan decision 3).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import merge_lane_throughput as mlt
import pytest
from shared.project_layout import default_project_root, runs_db

# ---------------------------------------------------------------------------
# parse_window — clock-free: ``now`` is always injected, never read inside.
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 5, 12, 30, tzinfo=UTC)


def test_parse_window_relative_14d_is_now_minus_14_days():
    lo, hi = mlt.parse_window('14d', NOW)
    assert hi == NOW
    assert lo == NOW - timedelta(days=14)
    assert lo.tzinfo is not None and hi.tzinfo is not None
    assert lo.utcoffset() == timedelta(0)
    assert hi.utcoffset() == timedelta(0)


def test_parse_window_relative_30d_is_now_minus_30_days():
    lo, hi = mlt.parse_window('30d', NOW)
    assert (lo, hi) == (NOW - timedelta(days=30), NOW)


def test_parse_window_dated_range_is_exactly_those_two_instants():
    # The dated form is how a caller reproduces the PRD's dated baseline;
    # `14d` resolves relative to NOW and therefore cannot (plan decision 3).
    lo, hi = mlt.parse_window(
        '2026-08-20T16:10:00+00:00..2026-09-03T16:10:00+00:00', NOW
    )
    assert lo == datetime(2026, 8, 20, 16, 10, tzinfo=UTC)
    assert hi == datetime(2026, 9, 3, 16, 10, tzinfo=UTC)


def test_parse_window_naive_iso_endpoint_is_interpreted_as_utc():
    lo, hi = mlt.parse_window('2026-08-20T16:10:00..2026-09-03T16:10:00', NOW)
    assert lo == datetime(2026, 8, 20, 16, 10, tzinfo=UTC)
    assert hi == datetime(2026, 9, 3, 16, 10, tzinfo=UTC)
    assert lo.utcoffset() == timedelta(0)


def test_parse_window_mixed_naive_and_aware_endpoints_both_utc():
    lo, hi = mlt.parse_window('2026-08-20T16:10:00..2026-09-03T16:10:00+00:00', NOW)
    assert lo == datetime(2026, 8, 20, 16, 10, tzinfo=UTC)
    assert hi == datetime(2026, 9, 3, 16, 10, tzinfo=UTC)


def test_parse_window_date_only_endpoints_are_midnight_utc():
    lo, hi = mlt.parse_window('2026-08-20..2026-09-03', NOW)
    assert lo == datetime(2026, 8, 20, 0, 0, tzinfo=UTC)
    assert hi == datetime(2026, 9, 3, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize('spec', ['', 'd', '14', '14x', 'a..b', '0d', '-3d'])
def test_parse_window_rejects_malformed_specs_loudly(spec):
    with pytest.raises(argparse.ArgumentTypeError) as exc:
        mlt.parse_window(spec, NOW)
    # The offending text must be echoed back — a bare "bad window" would make
    # the operator guess which of several --window flags was wrong.
    assert repr(spec) in str(exc.value)


def test_parse_window_rejects_reversed_range():
    spec = '2026-09-03T16:10:00+00:00..2026-08-20T16:10:00+00:00'
    with pytest.raises(argparse.ArgumentTypeError) as exc:
        mlt.parse_window(spec, NOW)
    assert repr(spec) in str(exc.value)


def test_parse_window_rejects_empty_range_lo_equals_hi():
    spec = '2026-09-03T16:10:00+00:00..2026-09-03T16:10:00+00:00'
    with pytest.raises(argparse.ArgumentTypeError) as exc:
        mlt.parse_window(spec, NOW)
    assert repr(spec) in str(exc.value)


def test_parse_window_rejects_three_part_range():
    spec = '2026-08-20..2026-08-25..2026-09-03'
    with pytest.raises(argparse.ArgumentTypeError) as exc:
        mlt.parse_window(spec, NOW)
    assert repr(spec) in str(exc.value)


def test_iso_formats_the_spelling_the_events_table_stores():
    # Window bounds are used directly as SQL string comparands against the
    # `timestamp` TEXT column, so the spelling must match byte-for-byte.
    assert mlt._iso(datetime(2026, 8, 20, 16, 10, tzinfo=UTC)) == (
        '2026-08-20T16:10:00+00:00'
    )


# runs.db is built in tmp_path by conftest's `make_runs_db`, never checked in
# as a binary blob, so every asserted number's input stays legible in a diff.


def _make_project_root(
    make_runs_db: Callable[..., Path], tmp_path: Path, name: str,
    events: list[dict[str, Any]],
) -> Path:
    """Materialise a synthetic project root holding data/orchestrator/runs.db."""
    root = tmp_path / name
    (root / 'data' / 'orchestrator').mkdir(parents=True)
    make_runs_db(events, directory=root / 'data' / 'orchestrator')
    return root


# ---------------------------------------------------------------------------
# The shared KNOWN-ANSWER corpus, for two synthetic project roots.
#
# Window: CORPUS_LO .. CORPUS_HI = 2026-08-10T12:00Z .. 2026-08-15T00:00Z.
# `lo` is deliberately MID-DAY so Aug 10 is a partial leading bucket, and `hi`
# is midnight so there is no partial trailing bucket. Complete day buckets are
# therefore Aug 11, 12, 13, 14 (n_days=4).
#
# ROOT A known answers
#   landings/day (state == 'done', complete buckets only):
#       Aug 11: 3, Aug 12: 1, Aug 13: 0 (zero-filled), Aug 14: 4
#       -> median 2.0, max 4
#     Aug 10 also holds 5 `done` rows; keeping that partial bucket would give
#     median 3, max 5. Aug 12 also holds 2 'blocked' + 1 'superseded'; counting
#     all states would give median 3.5. Both wrong answers are pinned below.
#   speculation: 10 speculative_merge, 3 verdict_voided(chain_dead) -> 0.30
#
# ROOT B known answers
#   landings/day: Aug 11: 1, Aug 12: 2, Aug 13: 2, Aug 14: 1
#       -> median 1.5, max 2
#   speculation: 12 speculative_merge, 7 verdict_voided(chain_dead) -> 7/12
#
# The two void rates are deliberately far apart (0.30 vs ~0.58): that spread —
# reported PER PROJECT, never merged into one tally — is the shape the PRD's
# downstream void-rate decomposition needs.
# ---------------------------------------------------------------------------

CORPUS_LO = '2026-08-10T12:00:00+00:00'
CORPUS_HI = '2026-08-15T00:00:00+00:00'
CORPUS_WINDOW = f'{CORPUS_LO}..{CORPUS_HI}'
CORPUS_LO_DT = datetime(2026, 8, 10, 12, 0, tzinfo=UTC)
CORPUS_HI_DT = datetime(2026, 8, 15, 0, 0, tzinfo=UTC)


def _ts(day: int, hour: int = 0, minute: int = 0) -> str:
    """An events-table-shaped ISO-8601 timestamp in August 2026, UTC."""
    return f'2026-08-{day:02d}T{hour:02d}:{minute:02d}:00+00:00'


def _fin(task_id, day, hour, state='done', **data) -> dict[str, Any]:
    return {
        'event_type': 'merge_finalized',
        'task_id': task_id,
        'timestamp': _ts(day, hour),
        'data': {'branch': f'task/{task_id}', 'state': state, **data},
    }


def corpus_a() -> list[dict[str, Any]]:
    """Event corpus for synthetic project root A (see known answers above)."""
    events: list[dict[str, Any]] = []

    # Out-of-window landing: must never be counted.
    events.append(_fin('a00', 9, 3))

    # Partial leading bucket (Aug 10, cut mid-day by CORPUS_LO): 5 landings.
    events += [_fin(f'a0{i}', 10, 13 + i) for i in range(1, 6)]
    # Complete buckets.
    events += [_fin('a06', 11, 1), _fin('a07', 11, 5), _fin('a08', 11, 9)]
    events.append(_fin('a09', 12, 3))
    events += [
        _fin('x01', 12, 4, state='blocked'),
        _fin('x02', 12, 5, state='blocked'),
        _fin('x03', 12, 6, state='superseded'),
    ]
    # Aug 13 deliberately empty -> must zero-fill.
    events += [
        _fin('a10', 14, 2, landed_via_chain=1),
        _fin('a11', 14, 6, landed_via_chain=1),
        _fin('a12', 14, 10),
        _fin('a13', 14, 14),
    ]

    # Lead-time: a06 re-queues (gate_retry churn) before landing at 01:00.
    events += [
        {'event_type': 'merge_queued', 'task_id': 'a06',
         'timestamp': _ts(11, 0, 0), 'data': {'branch': 'task/a06', 'queue_depth': 2}},
        {'event_type': 'merge_queued', 'task_id': 'a06',
         'timestamp': _ts(11, 0, 20), 'data': {'branch': 'task/a06', 'queue_depth': 1}},
        {'event_type': 'merge_dequeued', 'task_id': 'a06',
         'timestamp': _ts(11, 0, 30), 'data': {'branch': 'task/a06', 'queue_depth': 0}},
        {'event_type': 'merge_verify', 'task_id': 'a06', 'timestamp': _ts(11, 0, 45),
         'data': {'runner': 'local', 'passed': True, 'duration_ms': 600_000,
                  'attempt': 1, 'depth': 0, 'speculative': False, 'chain_items': 1},
         'duration_ms': None},
        {'event_type': 'merge_queued', 'task_id': 'a07',
         'timestamp': _ts(11, 4, 0), 'data': {'branch': 'task/a07', 'queue_depth': 1}},
        {'event_type': 'merge_dequeued', 'task_id': 'a07',
         'timestamp': _ts(11, 4, 5), 'data': {'branch': 'task/a07', 'queue_depth': 0}},
        {'event_type': 'merge_verify', 'task_id': 'a07', 'timestamp': _ts(11, 4, 10),
         'data': {'runner': 'laptop', 'passed': True, 'duration_ms': 300_000,
                  'attempt': 1, 'depth': 2, 'speculative': True, 'chain_items': 3},
         'duration_ms': None},
    ]

    # Heartbeats: depth series [3, 1, 0, 2]; two hosts.
    for day, hour, depth, local, laptop in (
        (11, 0, 3, 'busy', 'free'),
        (11, 6, 1, 'free', 'busy'),
        (12, 0, 0, 'free', 'free'),
        (14, 0, 2, 'busy', 'free'),
    ):
        events.append({
            'event_type': 'merge_heartbeat', 'task_id': None,
            'timestamp': _ts(day, hour),
            'data': {
                'depth': depth, 'verify_in_progress': depth > 0,
                'hosts': [
                    {'name': 'local', 'is_local': True, 'slot_state': local},
                    {'name': 'laptop', 'is_local': False, 'slot_state': laptop},
                ],
            },
        })

    # merge_attempt outcome mix, including the out-of-OutcomeKind 'superseded'.
    for i, outcome in enumerate(
        ['success'] * 4 + ['gate_retry', 'gate_retry', 'conflict', 'superseded']
    ):
        events.append({
            'event_type': 'merge_attempt', 'task_id': f'a{i:02d}',
            'timestamp': _ts(11, 2, i), 'data': {'outcome': outcome},
        })

    # Speculation: 10 speculative_merge, 3 chain_dead voids -> 0.30.
    for i in range(10):
        events.append({
            'event_type': 'speculative_merge', 'task_id': f'a{i:02d}',
            'timestamp': _ts(11, 3, i),
            'data': {'base_sha': f'sha{i}', 'depth': str(i % 3)},
        })
    for i, point in enumerate(['dispatch', 'dispatch', 'adoption']):
        events.append({
            'event_type': 'verdict_voided', 'task_id': f'a{i:02d}',
            'timestamp': _ts(11, 7, i),
            'data': {'dead_link': f'link{i}', 'reason': 'chain_dead', 'point': point},
        })
    return events


def corpus_b() -> list[dict[str, Any]]:
    """Event corpus for synthetic project root B (see known answers above)."""
    events: list[dict[str, Any]] = [
        _fin('b01', 11, 3),
        _fin('b02', 12, 3), _fin('b03', 12, 9),
        _fin('b04', 13, 3), _fin('b05', 13, 9),
        _fin('b06', 14, 3),
    ]
    events += [
        {'event_type': 'merge_queued', 'task_id': 'b01',
         'timestamp': _ts(11, 1, 0), 'data': {'branch': 'task/b01', 'queue_depth': 1}},
        {'event_type': 'merge_dequeued', 'task_id': 'b01',
         'timestamp': _ts(11, 1, 30), 'data': {'branch': 'task/b01', 'queue_depth': 0}},
        {'event_type': 'merge_verify', 'task_id': 'b01', 'timestamp': _ts(11, 2, 0),
         'data': {'runner': 'laptop', 'passed': True, 'duration_ms': 1_200_000,
                  'attempt': 1, 'depth': 1, 'speculative': True, 'chain_items': 2}},
        {'event_type': 'merge_heartbeat', 'task_id': None, 'timestamp': _ts(11, 0),
         'data': {'depth': 5, 'hosts': [
             {'name': 'laptop', 'is_local': False, 'slot_state': 'busy'}]}},
        {'event_type': 'merge_heartbeat', 'task_id': None, 'timestamp': _ts(13, 0),
         'data': {'depth': 1, 'hosts': [
             {'name': 'laptop', 'is_local': False, 'slot_state': 'free'}]}},
        {'event_type': 'merge_attempt', 'task_id': 'b01', 'timestamp': _ts(11, 2),
         'data': {'outcome': 'success'}},
        {'event_type': 'merge_attempt', 'task_id': 'b02', 'timestamp': _ts(12, 2),
         'data': {'outcome': 'cas_retry'}},
    ]
    # Speculation: 12 speculative_merge, 7 chain_dead voids -> 7/12 (~0.583).
    for i in range(12):
        events.append({
            'event_type': 'speculative_merge', 'task_id': f'b{i:02d}',
            'timestamp': _ts(12, 4, i),
            'data': {'base_sha': f'shb{i}', 'depth': str(i % 4)},
        })
    for i in range(7):
        events.append({
            'event_type': 'verdict_voided', 'task_id': f'b{i:02d}',
            'timestamp': _ts(12, 8, i),
            'data': {'dead_link': f'linkb{i}', 'reason': 'chain_dead',
                     'point': 'dispatch' if i % 2 else 'adoption'},
        })
    return events


@pytest.fixture
def corpus_roots(tmp_path, make_runs_db):
    """Two synthetic project roots, A and B, each with its own runs.db."""
    return (
        _make_project_root(make_runs_db, tmp_path, 'proj_a', corpus_a()),
        _make_project_root(make_runs_db, tmp_path, 'proj_b', corpus_b()),
    )


# ---------------------------------------------------------------------------
# The I/O rim: _connect_ro + load_events.
# ---------------------------------------------------------------------------


def test_connect_ro_opens_readable_and_refuses_writes(make_runs_db):
    db = make_runs_db([{'event_type': 'merge_verify'}])
    conn = mlt._connect_ro(db)
    try:
        assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 1
        # The mode=ro pin. If this ever starts passing silently, the script has
        # gained the ability to mutate a live orchestrator store.
        with pytest.raises(sqlite3.OperationalError, match='readonly database'):
            conn.execute(
                "INSERT INTO events (timestamp, run_id, event_type) "
                "VALUES ('x', 'y', 'z')"
            )
    finally:
        conn.close()


def test_connect_ro_refuses_a_missing_database(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        mlt._connect_ro(tmp_path / 'nope.db')


def test_load_events_returns_only_in_window_rows_of_the_requested_type(make_runs_db):
    db = make_runs_db([
        # Before lo.
        {'event_type': 'merge_verify', 'task_id': 'early', 'timestamp': _ts(10, 11),
         'data': {'runner': 'local'}},
        # Exactly at lo -> inclusive.
        {'event_type': 'merge_verify', 'task_id': 'at_lo', 'timestamp': CORPUS_LO,
         'data': {'runner': 'local'}},
        {'event_type': 'merge_verify', 'task_id': 'mid', 'timestamp': _ts(12, 3),
         'data': {'runner': 'laptop'}},
        # Exactly at hi -> exclusive.
        {'event_type': 'merge_verify', 'task_id': 'at_hi', 'timestamp': CORPUS_HI,
         'data': {'runner': 'local'}},
        # Right type, out of window on the far side.
        {'event_type': 'merge_verify', 'task_id': 'late', 'timestamp': _ts(16, 3),
         'data': {'runner': 'local'}},
        # In window, wrong type.
        {'event_type': 'merge_finalized', 'task_id': 'other', 'timestamp': _ts(12, 4),
         'data': {'state': 'done'}},
    ])
    conn = mlt._connect_ro(db)
    try:
        rows = mlt.load_events(conn, 'merge_verify', CORPUS_LO_DT, CORPUS_HI_DT)
    finally:
        conn.close()
    assert [r['task_id'] for r in rows] == ['at_lo', 'mid']
    assert rows[0] == {'timestamp': CORPUS_LO, 'task_id': 'at_lo',
                       'data': {'runner': 'local'}}


def test_load_events_degrades_malformed_and_null_data_to_empty_dict(make_runs_db):
    db = make_runs_db([
        {'event_type': 'merge_verify', 'task_id': 'bad', 'timestamp': _ts(12, 1),
         'data': '{not json'},
        {'event_type': 'merge_verify', 'task_id': 'null', 'timestamp': _ts(12, 2),
         'data': None},
        {'event_type': 'merge_verify', 'task_id': 'scalar', 'timestamp': _ts(12, 3),
         'data': '42'},
        {'event_type': 'merge_verify', 'task_id': 'ok', 'timestamp': _ts(12, 4),
         'data': {'runner': 'local'}},
    ])
    conn = mlt._connect_ro(db)
    try:
        rows = mlt.load_events(conn, 'merge_verify', CORPUS_LO_DT, CORPUS_HI_DT)
    finally:
        conn.close()
    # emit() is fire-and-forget, so a truncated row is possible and must not
    # abort the read of every other row in the window.
    assert [r['data'] for r in rows] == [{}, {}, {}, {'runner': 'local'}]


def test_load_events_returns_empty_list_when_nothing_matches(make_runs_db):
    db = make_runs_db([
        {'event_type': 'merge_verify', 'timestamp': _ts(12, 1), 'data': {}},
    ])
    conn = mlt._connect_ro(db)
    try:
        assert mlt.load_events(conn, 'verdict_voided', CORPUS_LO_DT, CORPUS_HI_DT) == []
    finally:
        conn.close()


def test_corpus_roots_materialise_both_dbs_at_the_expected_path(corpus_roots):
    root_a, root_b = corpus_roots
    for root in (root_a, root_b):
        assert (root / 'data' / 'orchestrator' / 'runs.db').is_file()
    conn = mlt._connect_ro(root_a / 'data' / 'orchestrator' / 'runs.db')
    try:
        fins = mlt.load_events(conn, 'merge_finalized', CORPUS_LO_DT, CORPUS_HI_DT)
    finally:
        conn.close()
    # 16 in-window merge_finalized rows (13 done + 3 non-done); the Aug 9 row
    # is out of window.
    assert len(fins) == 16
    assert sum(1 for f in fins if f['data']['state'] == 'done') == 13


def test_percentile_returns_none_on_an_empty_series():
    # NOT 0.0 — "no laptop verify in this window" must never render as a p50 of
    # zero minutes.
    assert mlt._percentile([], 50) is None


def test_percentile_uses_linear_interpolation_between_order_statistics():
    assert mlt._percentile([10.0], 50) == 10.0
    assert mlt._percentile([0.0, 1.0, 3.0, 4.0], 50) == 2.0
    assert mlt._percentile([0.0, 1.0, 2.0, 3.0], 90) == pytest.approx(2.7)
    # Unsorted input must be sorted internally.
    assert mlt._percentile([4.0, 0.0, 3.0, 1.0], 50) == 2.0


# ---------------------------------------------------------------------------
# compute_landings_per_day
#
# The definition is load-bearing and was pinned empirically (plan decision 1):
# `merge_finalized` with data.state == 'done', bucketed by UTC calendar date,
# COMPLETE buckets only. The two plausible-but-wrong variants — counting every
# state, and keeping the partial leading bucket — are pinned as regressions
# below, because each yields a different median from the same rows.
# ---------------------------------------------------------------------------


def _in_window(events, event_type) -> list[dict[str, Any]]:
    """The corpus rows of *event_type* inside the corpus window, load_events-shaped."""
    return [
        {'timestamp': e['timestamp'], 'task_id': e['task_id'], 'data': e['data']}
        for e in events
        if e['event_type'] == event_type
        and CORPUS_LO <= e['timestamp'] < CORPUS_HI
    ]


def _landings_fixture() -> list[dict[str, Any]]:
    """Corpus A's in-window merge_finalized rows."""
    return _in_window(corpus_a(), 'merge_finalized')


def test_landings_counts_only_done_over_complete_buckets():
    result = mlt.compute_landings_per_day(
        _landings_fixture(), CORPUS_LO_DT, CORPUS_HI_DT
    )
    assert result['per_day'] == {
        '2026-08-11': 3,
        '2026-08-12': 1,
        '2026-08-13': 0,
        '2026-08-14': 4,
    }
    assert result['n_days'] == 4
    assert result['median'] == 2.0
    assert result['max'] == 4


def test_landings_excludes_the_partial_leading_bucket():
    result = mlt.compute_landings_per_day(
        _landings_fixture(), CORPUS_LO_DT, CORPUS_HI_DT
    )
    # Aug 10 holds 5 `done` rows, but CORPUS_LO cuts it mid-day, so counting it
    # would compare a half-day against four whole ones.
    assert '2026-08-10' not in result['per_day']
    # REGRESSION PIN: keeping it would give median 3, max 5 — a different table.
    assert (result['median'], result['max']) != (3, 5)


def test_landings_ignores_non_done_states():
    result = mlt.compute_landings_per_day(
        _landings_fixture(), CORPUS_LO_DT, CORPUS_HI_DT
    )
    # Aug 12 carries 1 done + 2 blocked + 1 superseded.
    assert result['per_day']['2026-08-12'] == 1
    # REGRESSION PIN: counting every state would give Aug 12: 4 and median 3.5.
    assert result['median'] != 3.5


def test_landings_zero_fills_an_empty_interior_day():
    result = mlt.compute_landings_per_day(
        _landings_fixture(), CORPUS_LO_DT, CORPUS_HI_DT
    )
    # Aug 13 saw no landing. Dropping the day instead of zero-filling would
    # inflate the median by shortening the series.
    assert result['per_day']['2026-08-13'] == 0
    assert result['n_days'] == 4


def test_landings_buckets_by_utc_calendar_date():
    events = [
        {'timestamp': '2026-08-11T23:59:59+00:00', 'task_id': 't1',
         'data': {'state': 'done'}},
        {'timestamp': '2026-08-12T00:00:01+00:00', 'task_id': 't2',
         'data': {'state': 'done'}},
    ]
    result = mlt.compute_landings_per_day(
        events,
        datetime(2026, 8, 11, 0, 0, tzinfo=UTC),
        datetime(2026, 8, 13, 0, 0, tzinfo=UTC),
    )
    assert result['per_day'] == {'2026-08-11': 1, '2026-08-12': 1}


def test_landings_keeps_but_labels_a_partial_trailing_bucket():
    # ASYMMETRY, deliberate: the leading partial bucket is dropped, the
    # trailing one is kept and named. Dropping both is more symmetric but is
    # NOT the rule the PRD's table was computed under — on the live dated
    # window it gives median 13.0 over 13 buckets against the PRD's 12.0 over
    # 14. Keeping it silent would be the real defect, so it is labelled.
    events = [
        {'timestamp': '2026-08-11T02:00:00+00:00', 'task_id': 't1',
         'data': {'state': 'done'}},
        {'timestamp': '2026-08-12T02:00:00+00:00', 'task_id': 't2',
         'data': {'state': 'done'}},
        {'timestamp': '2026-08-13T02:00:00+00:00', 'task_id': 't3',
         'data': {'state': 'done'}},
    ]
    result = mlt.compute_landings_per_day(
        events,
        datetime(2026, 8, 11, 0, 0, tzinfo=UTC),
        datetime(2026, 8, 13, 6, 0, tzinfo=UTC),   # mid-day hi
    )
    assert result['per_day'] == {
        '2026-08-11': 1, '2026-08-12': 1, '2026-08-13': 1,
    }
    assert result['n_days'] == 3
    assert result['partial_trailing_day'] == '2026-08-13'


def test_landings_reports_no_partial_trailing_day_when_hi_is_midnight():
    result = mlt.compute_landings_per_day(
        _landings_fixture(), CORPUS_LO_DT, CORPUS_HI_DT
    )
    assert result['partial_trailing_day'] is None


def test_landings_reports_none_when_no_complete_bucket_exists():
    events = [
        {'timestamp': '2026-08-11T13:00:00+00:00', 'task_id': 't1',
         'data': {'state': 'done'}},
    ]
    result = mlt.compute_landings_per_day(
        events,
        datetime(2026, 8, 11, 12, 0, tzinfo=UTC),
        datetime(2026, 8, 11, 18, 0, tzinfo=UTC),
    )
    assert result['n_days'] == 0
    assert result['per_day'] == {}
    # None, not 0 — "the window is too short to hold a whole day" is not the
    # same finding as "a whole day passed with no landing".
    assert result['median'] is None
    assert result['max'] is None


def test_landings_tolerates_a_row_with_no_state_key():
    events = [
        {'timestamp': '2026-08-11T02:00:00+00:00', 'task_id': 't1', 'data': {}},
        {'timestamp': '2026-08-11T03:00:00+00:00', 'task_id': 't2',
         'data': {'state': 'done'}},
    ]
    result = mlt.compute_landings_per_day(
        events,
        datetime(2026, 8, 11, 0, 0, tzinfo=UTC),
        datetime(2026, 8, 12, 0, 0, tzinfo=UTC),
    )
    assert result['per_day'] == {'2026-08-11': 1}


def test_landings_corpus_b_known_answer():
    events = _in_window(corpus_b(), 'merge_finalized')
    result = mlt.compute_landings_per_day(events, CORPUS_LO_DT, CORPUS_HI_DT)
    assert result['per_day'] == {
        '2026-08-11': 1, '2026-08-12': 2, '2026-08-13': 2, '2026-08-14': 1,
    }
    assert result['median'] == 1.5
    assert result['max'] == 2


# ---------------------------------------------------------------------------
# compute_lead_time — the lead-time split
#   merge_queued -> merge_dequeued+ -> sum(merge_verify.data.duration_ms)
#                -> merge_finalized
#
# The join is on the LAST merge_queued STRICTLY BEFORE the landing, per task_id
# (plan decision 2). A task re-enters the queue on gate_retry, cas_retry and
# supersede, so a first-queued join measures "time since the task first tried",
# not lead time — live, that was off by 18x at p90.
#
# LEAD-TIME FIXTURE, hand-computed (minutes):
#   task  lead  wait  verify  residual   note
#   T1     60    10      15        35    queued THREE times before landing
#   T2     40    20       0        20    no merge_verify row in window
#   T3     20     5      10         5    re-queued AFTER landing (must not join)
#   T4     80    15      30        35
#   T5      -     -       -         -    landing with no preceding queue
#   T6      -     -       -         -    finalized 'blocked' -> not a landing
# lead     sorted [20,40,60,80] -> p50 50.0, p90 74.0
# wait     sorted [5,10,15,20]  -> p50 12.5, p90 18.5
# requeued [0,0,0,0]            -> every T-task has exactly one dispatch
# verify   sorted [10,15,30]    -> p50 15.0, p90 27.0  (n=3: T2 has no rows)
# residual sorted [5,20,35,35]  -> p50 27.5, p90 35.0
# last_verify_to_land sorted [14,35,60] -> p50 35.0   (n=3: T2 has no rows)
# ---------------------------------------------------------------------------


def _q(task_id, hour, minute) -> dict[str, Any]:
    return {'timestamp': _ts(11, hour, minute), 'task_id': task_id,
            'data': {'branch': f'task/{task_id}', 'queue_depth': 1}}


def _v(task_id, hour, minute, duration_ms, **extra) -> dict[str, Any]:
    return {'timestamp': _ts(11, hour, minute), 'task_id': task_id,
            'data': {'runner': 'local', 'passed': True,
                     'duration_ms': duration_ms, **extra}}


def _f(task_id, hour, minute, state='done') -> dict[str, Any]:
    return {'timestamp': _ts(11, hour, minute), 'task_id': task_id,
            'data': {'branch': f'task/{task_id}', 'state': state}}


def _lead_fixture():
    queued = [
        _q('T1', 0, 0), _q('T1', 0, 30), _q('T1', 1, 0),
        _q('T2', 3, 0),
        _q('T3', 5, 0),
        _q('T3', 6, 0),          # re-queue AFTER T3 landed at 05:20
        _q('T4', 7, 0),
        _q('T6', 10, 0),
    ]
    dequeued = [
        _q('T1', 1, 10), _q('T2', 3, 20), _q('T3', 5, 5), _q('T4', 7, 15),
        _q('T6', 10, 5),
    ]
    verify = [
        _v('T1', 1, 15, 300_000), _v('T1', 1, 25, 600_000),
        _v('T3', 5, 6, 600_000),
        _v('T4', 7, 20, 1_800_000),
    ]
    finalized = [
        _f('T1', 2, 0), _f('T2', 3, 40), _f('T3', 5, 20), _f('T4', 8, 20),
        _f('T5', 9, 0),                       # no preceding merge_queued
        _f('T6', 10, 30, state='blocked'),    # not a landing
    ]
    return queued, dequeued, verify, finalized


def _lead_result():
    q, d, v, f = _lead_fixture()
    return mlt.compute_lead_time(q, d, v, f, CORPUS_LO_DT, CORPUS_HI_DT)


def test_lead_time_joins_on_the_last_queued_strictly_before_the_landing():
    result = _lead_result()
    assert result['lead']['p50'] == 50.0
    assert result['lead']['p90'] == pytest.approx(74.0)
    assert result['lead']['n'] == 4
    # REGRESSION PIN: a FIRST-queued join would take T1's 00:00 row and give a
    # 120-minute lead, moving p50 to 60.0. Live, the same mistake moved p90
    # from 171 to 3114 minutes.
    assert result['lead']['p50'] != 60.0


def test_lead_time_ignores_a_requeue_that_happened_after_the_landing():
    result = _lead_result()
    # T3 was re-queued at 06:00, twenty minutes AFTER it landed at 05:20.
    # Taking the last queued row overall (rather than the last one BEFORE the
    # landing) would give a negative lead.
    assert result['lead']['min'] == 20.0


def test_lead_time_queue_wait_is_dequeued_minus_last_queued():
    result = _lead_result()
    assert result['wait']['p50'] == 12.5
    assert result['wait']['p90'] == pytest.approx(18.5)
    assert result['wait']['n'] == 4


def test_lead_time_verify_sums_the_payload_duration_not_the_column():
    q, d, v, f = _lead_fixture()
    # The events table's duration_ms COLUMN is NULL for merge_verify; the real
    # figure lives in data['duration_ms']. Poison the column to prove it is
    # never read.
    v = [dict(row, duration_ms=999_999_999) for row in v]
    result = mlt.compute_lead_time(q, d, v, f, CORPUS_LO_DT, CORPUS_HI_DT)
    assert result['verify']['p50'] == 15.0
    assert result['verify']['p90'] == pytest.approx(27.0)
    # n=3, not 4: T2 has no merge_verify row in the window, and a zero there
    # would drag the verify percentile down as if the verify were instant.
    assert result['verify']['n'] == 3


def test_lead_time_residual_is_lead_minus_the_other_segments():
    result = _lead_result()
    assert result['residual']['p50'] == 27.5
    assert result['residual']['p90'] == pytest.approx(35.0)
    assert result['residual']['n'] == 4


def test_lead_time_reports_a_residual_when_verify_rows_are_absent():
    q, d, _v_rows, f = _lead_fixture()
    result = mlt.compute_lead_time(q, d, [], f, CORPUS_LO_DT, CORPUS_HI_DT)
    # With no verify rows at all the split still resolves: residual absorbs the
    # unattributed time rather than the section vanishing.
    assert result['verify']['n'] == 0
    assert result['verify']['p50'] is None
    assert result['residual']['n'] == 4
    # residuals become lead - wait: [50, 20, 15, 65] -> sorted [15,20,50,65]
    assert result['residual']['p50'] == 35.0


def test_lead_time_excludes_a_landing_with_no_preceding_queue():
    result = _lead_result()
    # T5 landed without a merge_queued row in the supplied set. It is counted
    # and reported, never silently folded into the matched series.
    assert result['matched'] == 4
    assert result['unmatched'] == 1
    assert 'T5' in result['unmatched_task_ids']


def test_lead_time_ignores_non_done_finalize_rows():
    result = _lead_result()
    # T6 was queued, dequeued and finalized 'blocked'. It is not a landing, so
    # it appears in neither the matched nor the unmatched tally.
    assert 'T6' not in result['unmatched_task_ids']
    assert result['matched'] + result['unmatched'] == 5


def test_lead_time_is_empty_but_not_zero_on_an_empty_window():
    result = mlt.compute_lead_time([], [], [], [], CORPUS_LO_DT, CORPUS_HI_DT)
    for series in ('lead', 'wait', 'requeued', 'verify', 'residual',
                   'last_verify_to_land'):
        assert result[series]['n'] == 0
        assert result[series]['p50'] is None
        assert result[series]['p90'] is None
    assert result['matched'] == 0
    assert result['unmatched'] == 0


def test_lead_time_wait_needs_a_dequeue_after_the_joined_queue():
    q = [_q('Z1', 1, 0)]
    d = [_q('Z1', 0, 30)]          # dequeue predates the joined queue row
    f = [_f('Z1', 2, 0)]
    result = mlt.compute_lead_time(q, d, [], f, CORPUS_LO_DT, CORPUS_HI_DT)
    assert result['lead']['n'] == 1
    assert result['wait']['n'] == 0
    # Residual needs a wait to mean "finalize + CAS", so it is not invented.
    assert result['residual']['n'] == 0


# ---------------------------------------------------------------------------
# THE VERIFY SUM IS SCOPED TO THE JOINED ATTEMPT.
#
# The lead join takes the LAST merge_queued strictly before the landing, so the
# verify sum has to be scoped the same way: a re-queued task's earlier,
# superseded merge_verify rows are still in the window under the same task_id,
# and summing all of them charges this attempt for work it did not do.
#
# SCOPING FIXTURE, hand-computed (task R1, day 11):
#   00:00  merge_queued          <- the SUPERSEDED attempt's queue row
#   01:00  merge_verify  50 min  <- belongs to that superseded attempt
#   02:00  merge_queued          <- the JOINED queue row
#   02:05  merge_dequeued
#   02:15  merge_verify   5 min  <- the only row inside [02:00, 02:20)
#   02:16  merge_verify  True    <- duration_ms is a BOOL: not a duration
#   02:20  merge_finalized done
# scoped:   lead 20.0, wait 5.0, verify  5.0, residual  10.0
# unscoped: lead 20.0, wait 5.0, verify 55.0, residual -40.0  (meaningless)
# ---------------------------------------------------------------------------


def _scoping_fixture():
    queued = [_q('R1', 0, 0), _q('R1', 2, 0)]
    dequeued = [_q('R1', 2, 5)]
    verify = [
        _v('R1', 1, 0, 3_000_000),    # 50 min, before the joined queue row
        _v('R1', 2, 15, 300_000),     # 5 min, inside the joined attempt
        _v('R1', 2, 16, True),        # bool duration_ms — never a duration
    ]
    finalized = [_f('R1', 2, 20)]
    return queued, dequeued, verify, finalized


def _scoping_result():
    q, d, v, f = _scoping_fixture()
    return mlt.compute_lead_time(q, d, v, f, CORPUS_LO_DT, CORPUS_HI_DT)


def test_lead_time_verify_excludes_rows_from_a_superseded_attempt():
    result = _scoping_result()
    assert result['lead']['p50'] == 20.0
    assert result['wait']['p50'] == 5.0
    # 5.0, not 55.0: the 01:00 row belongs to the attempt that was superseded
    # when the task re-queued at 02:00.
    assert result['verify']['n'] == 1
    assert result['verify']['p50'] == 5.0


def test_lead_time_residual_is_never_negative_once_verify_is_scoped():
    result = _scoping_result()
    # REGRESSION PIN: summing every in-window verify row for the task gives
    # 55.0 and a residual of -40.0, which is meaningless as finalize+CAS time.
    assert result['residual']['p50'] == 10.0
    assert result['residual']['min'] >= 0
    assert result['n_negative_residual'] == 0


def test_lead_time_verify_ignores_a_bool_duration_ms():
    result = _scoping_result()
    # `_duration_minutes` rejects a bool; the old inline filter accepted it via
    # isinstance(True, int) and added 1 ms (1.667e-05 min) to the sum. An exact
    # 5.0 pins that the two code paths agree on what a usable duration is.
    assert result['verify']['p50'] == 5.0
    assert mlt._duration_minutes({'duration_ms': True}) is None


def test_lead_time_counts_a_negative_residual_rather_than_hiding_it():
    # A single verify whose duration reaches back before its own queue row is
    # emitted at completion, so it lands in-span and scoping cannot exclude
    # it. That is reported, not swallowed inside a percentile.
    q = [_q('N1', 1, 0)]
    d = [_q('N1', 1, 1)]
    v = [_v('N1', 1, 5, 3_000_000)]    # 50 min of verify inside a 10-min lead
    f = [_f('N1', 1, 10)]
    result = mlt.compute_lead_time(q, d, v, f, CORPUS_LO_DT, CORPUS_HI_DT)
    assert result['residual']['min'] < 0
    assert result['n_negative_residual'] == 1


def test_lead_time_reports_no_negative_residuals_on_the_main_fixture():
    assert _lead_result()['n_negative_residual'] == 0


# ---------------------------------------------------------------------------
# AN INTERNAL RE-QUEUE IS ITS OWN SEGMENT.
#
# The lane re-queues a request internally (merge_lane/worker.py::
# SpeculativeMergeWorker._requeue_request) without emitting merge_queued, so
# the re-queue shows only as a further merge_dequeued under the same joined
# queue row. The landing splits at its in-span dispatches D:
#   lead = wait (D[0]-queued) + requeued (D[-1]-D[0]) + verify + residual
# and verify counts only the landing attempt, [D[-1], landing).
#
# RE-QUEUE FIXTURE, hand-computed (day 11, one task per case, so n=1):
#   case  rows (hh:mm)                                lead wait  req verify resid v->land
#   A1    q 00:00, d 00:05, d 01:30, v 02:10 30m,      135    5   85     30    15      5
#         f 02:15 (the aborted attempt has NO verify row)
#   A2    q 03:00, d 03:02, v 03:30 25m FAIL, d 03:40,  85    2   38     35    10      5
#         v 04:20 35m, f 04:25
#   A3    q 05:00, v 05:30 20m, f 05:35, d 05:35,       35    -    -     20     -      5
#         d 05:36 (every dequeue is AT or AFTER the landing)
#   A4    q 06:00, d 06:05, v 06:30 20m FAIL, d 06:40,  60    5   35      -    20      -
#         f 07:00 (the landing attempt has NO verify row)
# old first-dequeue-only split: A1 residual 100.0; A3 wait 35.0, residual -20.0
# ---------------------------------------------------------------------------

_REQUEUE_CASES = {
    'A1': (
        [_q('A1', 0, 0)],
        [_q('A1', 0, 5), _q('A1', 1, 30)],
        [_v('A1', 2, 10, 1_800_000)],
        [_f('A1', 2, 15)],
    ),
    'A2': (
        [_q('A2', 3, 0)],
        [_q('A2', 3, 2), _q('A2', 3, 40)],
        [_v('A2', 3, 30, 1_500_000, passed=False), _v('A2', 4, 20, 2_100_000)],
        [_f('A2', 4, 25)],
    ),
    'A3': (
        [_q('A3', 5, 0)],
        [_q('A3', 5, 35), _q('A3', 5, 36)],
        [_v('A3', 5, 30, 1_200_000)],
        [_f('A3', 5, 35)],
    ),
    'A4': (
        [_q('A4', 6, 0)],
        [_q('A4', 6, 5), _q('A4', 6, 40)],
        [_v('A4', 6, 30, 1_200_000, passed=False)],
        [_f('A4', 7, 0)],
    ),
}


def _requeue_result(case: str) -> dict[str, Any]:
    q, d, v, f = _REQUEUE_CASES[case]
    return mlt.compute_lead_time(q, d, v, f, CORPUS_LO_DT, CORPUS_HI_DT)


def _only(result: dict[str, Any], series: str) -> float:
    assert result[series]['n'] == 1
    return result[series]['p50']


def test_lead_time_reports_an_internal_requeue_as_its_own_segment():
    result = _requeue_result('A1')
    split = {key: _only(result, key) for key in (
        'lead', 'wait', 'requeued', 'verify', 'residual', 'last_verify_to_land'
    )}
    # REGRESSION PIN: the first-dequeue-only split charged the aborted
    # attempt's re-queue wait to finalize+CAS and gave residual 100.0 here.
    assert split == {'lead': 135.0, 'wait': 5.0, 'requeued': 85.0,
                     'verify': 30.0, 'residual': 15.0,
                     'last_verify_to_land': 5.0}
    assert split['lead'] == (
        split['wait'] + split['requeued'] + split['verify'] + split['residual']
    )


def test_lead_time_verify_counts_only_the_landing_attempt_after_a_requeue():
    result = _requeue_result('A2')
    assert _only(result, 'lead') == 85.0
    assert _only(result, 'wait') == 2.0
    assert _only(result, 'requeued') == 38.0
    # 35.0, not 60.0: the 03:30 row is the aborted attempt's, before the last
    # dispatch. Counting it beside the re-queued interval gives residual -15.0.
    assert _only(result, 'verify') == 35.0
    assert _only(result, 'residual') == 10.0
    assert _only(result, 'last_verify_to_land') == 5.0
    assert result['n_negative_residual'] == 0


def test_lead_time_ignores_a_dequeue_stamped_at_or_after_the_landing():
    result = _requeue_result('A3')
    assert _only(result, 'lead') == 35.0
    # REGRESSION PIN: the unbounded first-at-or-after dequeue took 05:35 as the
    # wait (35.0 = lead) and gave residual -20.0. The landing bound is
    # half-open, so the dequeue stamped exactly at it is out of span too.
    for series in ('wait', 'requeued', 'residual'):
        assert result[series]['n'] == 0
    # With no in-span dispatch the verify scope falls back to the joined row.
    assert _only(result, 'verify') == 20.0
    assert _only(result, 'last_verify_to_land') == 5.0
    assert result['n_negative_residual'] == 0


def test_lead_time_leaves_an_earlier_attempts_verify_in_requeued():
    result = _requeue_result('A4')
    # The 06:30 row is the aborted attempt's: it is before the last dispatch,
    # so it stays inside re-queued rather than standing in for the landing
    # attempt's missing verify.
    for series in ('verify', 'last_verify_to_land'):
        assert result[series]['n'] == 0
    assert _only(result, 'lead') == 60.0
    assert _only(result, 'wait') == 5.0
    assert _only(result, 'requeued') == 35.0
    assert _only(result, 'residual') == 20.0
    assert result['n_negative_residual'] == 0


def test_lead_time_main_fixture_has_no_requeue_and_times_verify_to_land():
    result = _lead_result()
    assert result['requeued']['p50'] == 0.0
    assert result['requeued']['max'] == 0.0
    assert result['requeued']['n'] == 4
    assert result['last_verify_to_land']['n'] == 3
    assert result['last_verify_to_land']['p50'] == 35.0


# ---------------------------------------------------------------------------
# compute_verify_by_runner
#
# RUNNER FIXTURE, hand-computed:
#   local:  durations 10, 20, 30, 40 min; passed T,T,T,F -> pass rate 0.75
#           p50 25.0, p90 37.0
#   laptop: durations 5, 15 min;          passed T,F     -> pass rate 0.5
#           p50 10.0, p90 14.0
#   (unknown): one row with runner=None
# ---------------------------------------------------------------------------


def _runner_fixture() -> list[dict[str, Any]]:
    rows = [
        _v('r1', 1, 0, 600_000, runner='local', passed=True),
        _v('r2', 1, 1, 1_200_000, runner='local', passed=True),
        _v('r3', 1, 2, 1_800_000, runner='local', passed=True),
        _v('r4', 1, 3, 2_400_000, runner='local', passed=False),
        _v('r5', 1, 4, 300_000, runner='laptop', passed=True),
        _v('r6', 1, 5, 900_000, runner='laptop', passed=False),
    ]
    # _v seeds runner='local'/passed=True; the kwargs above override.
    return [dict(r, data={**r['data']}) for r in rows]


def test_verify_by_runner_groups_and_summarises_each_runner():
    result = mlt.compute_verify_by_runner(_runner_fixture())
    assert set(result['runners']) == {'local', 'laptop'}
    local = result['runners']['local']
    assert local['n'] == 4
    assert local['p50'] == 25.0
    assert local['p90'] == pytest.approx(37.0)
    assert local['pass_rate'] == 0.75
    laptop = result['runners']['laptop']
    assert laptop['n'] == 2
    assert laptop['p50'] == 10.0
    assert laptop['p90'] == pytest.approx(14.0)
    assert laptop['pass_rate'] == 0.5


def test_verify_by_runner_reads_payload_duration_not_the_column():
    rows = [dict(r, duration_ms=999_999_999) for r in _runner_fixture()]
    result = mlt.compute_verify_by_runner(rows)
    assert result['runners']['local']['p50'] == 25.0


def test_verify_by_runner_omits_a_runner_with_no_rows():
    result = mlt.compute_verify_by_runner(
        [r for r in _runner_fixture() if r['data']['runner'] == 'local']
    )
    # Absent, not reported as a zero — "no laptop verify ran in this window" is
    # not the same finding as "the laptop verified instantly, and never passed".
    assert 'laptop' not in result['runners']


def test_verify_by_runner_buckets_a_missing_runner_under_an_explicit_label():
    rows = _runner_fixture()
    rows.append(_v('r7', 1, 6, 600_000, runner=None, passed=True))
    rows.append({'timestamp': _ts(11, 1, 7), 'task_id': 'r8',
                 'data': {'duration_ms': 600_000, 'passed': True}})
    result = mlt.compute_verify_by_runner(rows)
    unknown = result['runners'][mlt.UNKNOWN]
    assert unknown['n'] == 2


def test_verify_by_runner_skips_a_row_with_no_usable_duration():
    rows = [
        _v('r1', 1, 0, 600_000, runner='local', passed=True),
        _v('r2', 1, 1, None, runner='local', passed=True),
        {'timestamp': _ts(11, 1, 2), 'task_id': 'r3',
         'data': {'runner': 'local', 'passed': False}},
    ]
    result = mlt.compute_verify_by_runner(rows)
    local = result['runners']['local']
    assert local['n'] == 3            # every row counts toward the pass rate
    assert local['n_durations'] == 1  # only one carried a usable duration
    assert local['p50'] == 10.0


# FORWARD COMPAT: `fallback_reason` is a task-C key. Task C is downstream of
# this one, so on main NO merge_verify row carries it. "This window contains no
# row with the key" must stay distinguishable from "the key was present and the
# count was 0", or a pre-task-C window reads as evidence that busy-fallbacks
# never happen.


def test_verify_by_runner_reports_fallback_as_key_not_present_before_task_c():
    result = mlt.compute_verify_by_runner(_runner_fixture())
    assert result['fallback_key_present'] is False
    for runner in result['runners'].values():
        assert runner['fallback_reasons'] == {}


def test_verify_by_runner_counts_fallback_reason_per_runner_once_task_c_lands():
    rows = _runner_fixture()
    rows.append(_v('r7', 1, 6, 600_000, runner='local', passed=True,
                   fallback_reason='remote_busy'))
    rows.append(_v('r8', 1, 7, 600_000, runner='local', passed=True,
                   fallback_reason='remote_busy'))
    rows.append(_v('r9', 1, 8, 600_000, runner='laptop', passed=True,
                   fallback_reason='quarantined'))
    result = mlt.compute_verify_by_runner(rows)
    assert result['fallback_key_present'] is True
    assert result['runners']['local']['fallback_reasons'] == {'remote_busy': 2}
    assert result['runners']['laptop']['fallback_reasons'] == {'quarantined': 1}


def test_verify_by_runner_is_empty_on_no_rows():
    result = mlt.compute_verify_by_runner([])
    assert result['runners'] == {}
    assert result['fallback_key_present'] is False


# ---------------------------------------------------------------------------
# compute_occupancy — THREE estimators, side by side, never reconciled.
#
# OCCUPANCY FIXTURE. Window 2026-08-11 00:00Z .. 10:00Z (600 min). Heartbeats
# are at irregular intervals and hosts drop in and out of the `hosts` list, so
# each host's LOCF integral is over ITS OWN samples.
#
#   laptop  samples 00:00 busy, 01:00 busy, 03:00 free, 04:00 busy, 09:00 free
#           LOCF busy = 60 + 120 + 0 + 300 + 0 = 480 / 600 = 0.80
#           raw-sample = 3 busy / 5 samples          = 0.60
#           verify-duration = 60 min / 600           = 0.10
#   local   samples 00:00 free, 02:00 busy, 03:00 free, 05:00 busy
#           LOCF busy = 60 + 300 (last sample carried to hi) = 360 / 600 = 0.60
#           raw-sample = 2 / 4                        = 0.50
#           verify-duration = 120 min / 600           = 0.20
#   idle    samples 00:00 parked, 05:00 None -> never busy: 0.0, not None
#
# All three estimators differ for BOTH real hosts, so a test that conflated any
# two of them fails. That spread is the finding (plan decision 4): the live
# measurement on reify over the dated 14d window was LOCF 22.2% (the PRD row)
# against raw-sample 33.4% against verify-duration-sum 1.3%.
# ---------------------------------------------------------------------------

OCC_LO = datetime(2026, 8, 11, 0, 0, tzinfo=UTC)
OCC_HI = datetime(2026, 8, 11, 10, 0, tzinfo=UTC)


def _hb(hour, hosts, depth=0) -> dict[str, Any]:
    return {'timestamp': _ts(11, hour), 'task_id': None,
            'data': {'depth': depth,
                     'hosts': [{'name': n, 'is_local': n == 'local',
                                'slot_state': s} for n, s in hosts]}}


def _occ_fixture():
    heartbeats = [
        _hb(0, [('laptop', 'busy'), ('local', 'free'), ('idle', 'parked')]),
        _hb(1, [('laptop', 'busy')]),
        _hb(2, [('local', 'busy')]),
        _hb(3, [('laptop', 'free'), ('local', 'free')]),
        _hb(4, [('laptop', 'busy')]),
        _hb(5, [('local', 'busy'), ('idle', None)]),
        _hb(9, [('laptop', 'free')]),
    ]
    verify = [
        _v('v1', 1, 0, 3_600_000, runner='laptop'),
        _v('v2', 2, 0, 5_400_000, runner='local'),
        _v('v3', 6, 0, 1_800_000, runner='local'),
    ]
    return heartbeats, verify


def _occ_result():
    hb, v = _occ_fixture()
    return mlt.compute_occupancy(hb, v, OCC_LO, OCC_HI)


def test_occupancy_reports_all_three_estimators_for_every_host():
    hosts = _occ_result()['hosts']
    assert set(hosts) == {'laptop', 'local', 'idle'}
    for entry in hosts.values():
        # None suppressed, none reconciled, no "preferred" figure.
        assert set(entry) >= {
            'locf_busy_fraction', 'raw_sample_fraction',
            'verify_duration_fraction', 'slot_states', 'n_samples',
        }


def test_occupancy_locf_integral_carries_each_sample_to_the_next():
    hosts = _occ_result()['hosts']
    assert hosts['laptop']['locf_busy_fraction'] == pytest.approx(0.80)
    assert hosts['local']['locf_busy_fraction'] == pytest.approx(0.60)


def test_occupancy_raw_sample_fraction_disagrees_with_the_locf_integral():
    hosts = _occ_result()['hosts']
    assert hosts['laptop']['raw_sample_fraction'] == pytest.approx(0.60)
    assert hosts['local']['raw_sample_fraction'] == pytest.approx(0.50)
    for name in ('laptop', 'local'):
        assert (hosts[name]['raw_sample_fraction']
                != hosts[name]['locf_busy_fraction'])


def test_occupancy_verify_duration_fraction_disagrees_with_both():
    hosts = _occ_result()['hosts']
    assert hosts['laptop']['verify_duration_fraction'] == pytest.approx(0.10)
    assert hosts['local']['verify_duration_fraction'] == pytest.approx(0.20)
    for name in ('laptop', 'local'):
        entry = hosts[name]
        assert len({entry['locf_busy_fraction'], entry['raw_sample_fraction'],
                    entry['verify_duration_fraction']}) == 3


def test_occupancy_counts_parked_and_none_as_not_busy_but_tallies_them():
    idle = _occ_result()['hosts']['idle']
    assert idle['locf_busy_fraction'] == 0.0
    assert idle['raw_sample_fraction'] == 0.0
    # The states themselves are reported — 'parked' is a quarantine signal, not
    # an unremarkable idle, and must not disappear into "not busy".
    assert idle['slot_states'] == {'parked': 1, mlt.UNKNOWN: 1}


def test_occupancy_last_sample_is_carried_forward_to_the_window_end():
    # local's final sample is 'busy' at 05:00; the 300 minutes to `hi` are the
    # difference between 0.60 and 0.10.
    hosts = _occ_result()['hosts']
    assert hosts['local']['locf_busy_fraction'] == pytest.approx(0.60)


def test_occupancy_denominator_starts_at_a_hosts_first_sample():
    hb = [_hb(5, [('late', 'busy')])]
    result = mlt.compute_occupancy(hb, [], OCC_LO, OCC_HI)
    late = result['hosts']['late']
    # The host was unobserved for the window's first five hours. Charging it
    # with those hours as "not busy" would report 0.5 for a host that was busy
    # for every minute it was actually seen.
    assert late['locf_busy_fraction'] == pytest.approx(1.0)
    assert late['observed_span_minutes'] == pytest.approx(300.0)


def test_occupancy_tolerates_a_heartbeat_with_an_empty_hosts_list():
    hb = [
        {'timestamp': _ts(11, 0), 'task_id': None,
         'data': {'depth': 0, 'hosts': []}},
        _hb(1, [('laptop', 'busy')]),
    ]
    result = mlt.compute_occupancy(hb, [], OCC_LO, OCC_HI)
    # `hosts` is [] before the allocator has ever dispatched; that contributes
    # no host rather than an unnamed one, and must not crash.
    assert set(result['hosts']) == {'laptop'}


def test_occupancy_tolerates_a_heartbeat_with_no_hosts_key_at_all():
    hb = [{'timestamp': _ts(11, 0), 'task_id': None, 'data': {'depth': 3}}]
    result = mlt.compute_occupancy(hb, [], OCC_LO, OCC_HI)
    assert result['hosts'] == {}


def test_occupancy_is_none_not_zero_on_a_window_with_no_heartbeats():
    result = mlt.compute_occupancy([], [], OCC_LO, OCC_HI)
    assert result['hosts'] == {}
    # A window with no heartbeat is unmeasured, not idle.
    assert result['n_heartbeats'] == 0


def test_occupancy_verify_fraction_is_none_when_a_host_ran_no_verify():
    hosts = _occ_result()['hosts']
    assert hosts['idle']['verify_duration_fraction'] is None


def test_occupancy_stamps_the_window_span_it_divided_by():
    result = _occ_result()
    assert result['window_span_minutes'] == pytest.approx(600.0)


def test_occupancy_keeps_a_host_that_verified_but_never_appeared_in_a_heartbeat():
    # A remote dropped from the allocator's roster mid-window, or one whose
    # registration postdates every heartbeat in the window: 'ghost' ran a
    # 60-minute verify and is in nobody's `hosts` list. Dropping it would
    # discard the one estimator we DO have for it.
    hb, v = _occ_fixture()
    v = [*v, _v('v4', 7, 0, 3_600_000, runner='ghost')]
    hosts = mlt.compute_occupancy(hb, v, OCC_LO, OCC_HI)['hosts']
    assert 'ghost' in hosts
    ghost = hosts['ghost']
    assert ghost['verify_minutes'] == pytest.approx(60.0)
    assert ghost['verify_duration_fraction'] == pytest.approx(60.0 / 600.0)
    # Unobserved is not idle: the two sample-based estimators are None, never
    # 0.0, and the sample tally says plainly that there were none.
    assert ghost['locf_busy_fraction'] is None
    assert ghost['raw_sample_fraction'] is None
    assert ghost['observed_span_minutes'] is None
    assert ghost['n_samples'] == 0
    assert ghost['slot_states'] == {}
    # The heartbeat-observed hosts are unaffected.
    assert set(hosts) == {'laptop', 'local', 'idle', 'ghost'}


def test_occupancy_renders_a_verify_only_host_as_unobserved_not_idle():
    hb, v = _occ_fixture()
    v = [*v, _v('v4', 7, 0, 3_600_000, runner='ghost')]
    section = mlt.compute_occupancy(hb, v, OCC_LO, OCC_HI)
    rendered = '\n'.join(mlt._format_occupancy(section, (CORPUS_LO, CORPUS_HI)))
    ghost_line = next(
        ln for ln in rendered.splitlines() if ln.strip().startswith('ghost')
    )
    assert 'LOCF     n/a' in ghost_line
    assert 'raw-sample     n/a' in ghost_line
    assert '10.0%' in ghost_line          # the real verify-duration estimator
    assert '0 sample(s)' in rendered


# ---------------------------------------------------------------------------
# compute_speculation
#
# The depth ASYMMETRY is the trap: `_emit_speculative` str-coerces every value,
# so speculative_merge.data.depth is a STR ("0"), while merge_verify.data.depth
# is a native int|None. The two distributions are kept SEPARATE so nothing ever
# aggregates across the types.
# ---------------------------------------------------------------------------


def _sm(task_id, minute, depth) -> dict[str, Any]:
    return {'timestamp': _ts(11, 3, minute), 'task_id': task_id,
            'data': {'base_sha': f'sha{minute}', 'depth': depth}}


def _vv(task_id, minute, point, reason='chain_dead') -> dict[str, Any]:
    return {'timestamp': _ts(11, 7, minute), 'task_id': task_id,
            'data': {'dead_link': f'l{minute}', 'reason': reason, 'point': point}}


def _spec_fixture():
    speculative = [
        _sm('s1', 0, '0'), _sm('s2', 1, '0'), _sm('s3', 2, '1'),
        _sm('s4', 3, '2'), _sm('s5', 4, None), _sm('s6', 5, 'not-a-depth'),
    ]
    voided = [
        _vv('s1', 0, 'dispatch'), _vv('s2', 1, 'dispatch'),
        _vv('s3', 2, 'adoption'), _vv('s4', 3, 'dispatch', reason='other'),
    ]
    verify = [
        _v('L1', 4, 0, 600_000, depth=0, speculative=False),
        _v('L2', 4, 1, 600_000, depth=1, speculative=True),
        _v('L3', 4, 2, 600_000, depth=1, speculative=False),
        _v('L4', 4, 3, 600_000, depth=None, speculative=False),
    ]
    finalized = [_f('L1', 5, 0), _f('L2', 5, 1), _f('L3', 5, 2)]
    return speculative, voided, verify, finalized


def _spec_result():
    return mlt.compute_speculation(*_spec_fixture())


def test_speculation_coerces_str_depth_and_skips_unusable_values():
    dist = _spec_result()['speculative_depth']
    # "0","0","1","2" coerce; None and 'not-a-depth' are skipped, not crashes
    # and not a zero bucket.
    assert dist['distribution'] == {0: 2, 1: 1, 2: 1}
    assert dist['n_coerced'] == 4
    assert dist['n_skipped'] == 2


def test_speculation_keeps_the_verify_depth_distribution_separate():
    result = _spec_result()
    assert result['verify_depth']['distribution'] == {0: 1, 1: 2}
    assert result['verify_depth']['n_skipped'] == 1
    # Two distributions, never summed: one is keyed off str depths, the other
    # off native ints, and merging them would silently double-count.
    assert result['verify_depth'] is not result['speculative_depth']


def test_speculation_void_rate_counts_only_chain_dead():
    result = _spec_result()
    # 3 chain_dead voids over 6 speculative merges. The fourth voided row
    # carries reason='other' and is excluded from the numerator.
    assert result['void_rate'] == pytest.approx(0.5)
    assert result['n_voided_chain_dead'] == 3
    assert result['n_speculative'] == 6


def test_speculation_tallies_the_void_point():
    assert _spec_result()['void_points'] == {'dispatch': 2, 'adoption': 1}


def test_speculation_ahead_landing_share_is_matched_over_total():
    result = _spec_result()
    # L1 had a speculative_merge? No — but L2 has a speculative merge_verify,
    # and L3 has neither. Only tasks with speculative evidence count.
    assert result['speculative_ahead']['total'] == 3
    assert result['speculative_ahead']['matched'] == 1
    assert result['speculative_ahead']['share'] == pytest.approx(1 / 3)


def test_speculation_ahead_counts_a_preceding_speculative_merge_too():
    speculative, voided, verify, finalized = _spec_fixture()
    speculative = [*speculative, _sm('L3', 6, '1')]
    result = mlt.compute_speculation(speculative, voided, verify, finalized)
    assert result['speculative_ahead']['matched'] == 2


def test_speculation_ignores_a_speculative_merge_after_the_landing():
    speculative, voided, verify, finalized = _spec_fixture()
    # _sm builds a 03:xx timestamp; this landing is at 02:00, so the
    # speculative merge happened afterwards and is not evidence for it.
    finalized = [{'timestamp': _ts(11, 2, 0), 'task_id': 'LATE',
                  'data': {'state': 'done'}}]
    speculative = [*speculative, _sm('LATE', 7, '1')]
    result = mlt.compute_speculation(speculative, voided, verify, finalized)
    assert result['speculative_ahead']['matched'] == 0


def test_speculation_returns_none_rates_on_a_zero_speculation_window():
    result = mlt.compute_speculation([], [], [], [])
    # None, not 0.0: "nothing speculated in this window" is not "speculation
    # was tried and never voided".
    assert result['void_rate'] is None
    assert result['speculative_ahead']['share'] is None
    assert result['n_speculative'] == 0
    assert result['speculative_depth']['distribution'] == {}


def test_speculation_void_rate_is_none_when_voids_exist_without_speculation():
    result = mlt.compute_speculation([], [_vv('x', 0, 'dispatch')], [], [])
    assert result['void_rate'] is None
    assert result['n_voided_chain_dead'] == 1


# ---------------------------------------------------------------------------
# compute_speculation — the STRICT "adopted" speculative-ahead measure.
#
# `speculative_ahead` counts a landing whenever the task had ANY speculation
# strictly before it, INCLUDING speculations subsequently voided. That
# over-counts precisely in the project whose voids dominate, which is the
# artifact task 5058's diagnosis had to name. `speculative_ahead_adopted`
# additionally requires that no `verdict_voided` row for that task falls
# strictly between the LAST preceding speculation and the landing — so a
# speculation that was thrown away before it could help does not count as
# having run ahead of the landing.
#
# Both measures live side by side; the loose one is the landed contract that
# the downstream before/after reports compare against and is never redefined.
# ---------------------------------------------------------------------------


def _adopted_fixture():
    """Five landings that separate the LOOSE ahead measure from the STRICT one.

    ``_sm`` stamps 03:MM, ``_vv`` stamps 07:MM, ``_f`` stamps HH:MM — so the
    orderings below are read straight off the helper arguments.

      A1  spec 03:00, void 07:00, lands 09:00 -> loose YES, adopted NO
      A2  spec 03:01,             lands 09:01 -> loose YES, adopted YES
      A3  spec 03:02, lands 05:00, void 07:02 -> loose YES, adopted YES
                                                 (the void is AFTER the landing)
      A4  no speculation at all,   lands 09:03 -> loose NO,  adopted NO
      A5  spec 03:04, void 07:04, RE-spec 08:00, lands 09:04
                                              -> loose YES, adopted YES
                                                 (the void precedes the LAST
                                                  speculation, so it does not
                                                  disqualify the landing)
    """
    speculative = [
        _sm('A1', 0, '0'), _sm('A2', 1, '0'), _sm('A3', 2, '1'),
        _sm('A5', 4, '1'),
        {'timestamp': _ts(11, 8, 0), 'task_id': 'A5',
         'data': {'base_sha': 'sha-re', 'depth': '1'}},
    ]
    voided = [
        _vv('A1', 0, 'dispatch'), _vv('A3', 2, 'dispatch'),
        _vv('A5', 4, 'dispatch'),
    ]
    finalized = [
        _f('A1', 9, 0), _f('A2', 9, 1), _f('A3', 5, 0), _f('A4', 9, 3),
        _f('A5', 9, 4),
    ]
    return speculative, voided, [], finalized


def _adopted_result():
    return mlt.compute_speculation(*_adopted_fixture())


def test_adopted_ahead_drops_a_landing_whose_speculation_was_voided_first():
    result = _adopted_result()
    # A1 speculated at 03:00, was voided at 07:00, and only landed at 09:00.
    # The loose measure still credits it; the strict one must not.
    assert result['speculative_ahead']['matched'] == 4
    assert result['speculative_ahead_adopted']['matched'] == 3


def test_adopted_ahead_keeps_a_landing_whose_speculation_was_never_voided():
    result = _adopted_result()
    # A2 is the plain case: speculated, never voided, landed. Both measures
    # must count it, or the strict measure is not a subset but a different one.
    assert result['speculative_ahead']['total'] == 5
    assert result['speculative_ahead_adopted']['total'] == 5
    assert result['speculative_ahead']['share'] == pytest.approx(4 / 5)
    assert result['speculative_ahead_adopted']['share'] == pytest.approx(3 / 5)


def test_adopted_ahead_ignores_a_void_that_lands_after_the_landing():
    # A3 landed at 05:00 and was voided at 07:02 — a void for a LATER
    # speculation cannot retroactively disqualify a landing that already
    # happened. Isolate it so the count is unambiguous.
    speculative = [_sm('A3', 2, '1')]
    voided = [_vv('A3', 2, 'dispatch')]
    result = mlt.compute_speculation(speculative, voided, [], [_f('A3', 5, 0)])
    assert result['speculative_ahead']['matched'] == 1
    assert result['speculative_ahead_adopted']['matched'] == 1


def test_adopted_ahead_void_must_fall_after_the_LAST_preceding_speculation():
    # A5 was voided at 07:04 and then re-speculated at 08:00 before landing at
    # 09:04. The disqualifying window is (last preceding speculation, landing),
    # so a void that precedes the re-speculation is not disqualifying.
    speculative = [
        _sm('A5', 4, '1'),
        {'timestamp': _ts(11, 8, 0), 'task_id': 'A5',
         'data': {'base_sha': 'sha-re', 'depth': '1'}},
    ]
    result = mlt.compute_speculation(
        speculative, [_vv('A5', 4, 'dispatch')], [], [_f('A5', 9, 4)]
    )
    assert result['speculative_ahead_adopted']['matched'] == 1
    # Drop the re-speculation and the same void now disqualifies it.
    result = mlt.compute_speculation(
        speculative[:1], [_vv('A5', 4, 'dispatch')], [], [_f('A5', 9, 4)]
    )
    assert result['speculative_ahead']['matched'] == 1
    assert result['speculative_ahead_adopted']['matched'] == 0


def test_adopted_ahead_is_disqualified_only_by_a_CHAIN_DEAD_void():
    # Every other number in compute_speculation is computed over the
    # chain_dead-filtered voids, and the void rate's docstring states that
    # filter as a deliberate property: a NEW void reason shows up as a
    # shrinking numerator rather than being silently counted. The strict
    # measure must not invert that — an unfiltered index would let a new
    # reason quietly shrink the adopted share, where the drop reads as
    # "speculation helped less" with nothing on the surface to say otherwise.
    speculative = [_sm('C1', 0, '0')]
    landing = [_f('C1', 9, 0)]
    other = mlt.compute_speculation(
        speculative, [_vv('C1', 0, 'dispatch', reason='other')], [], landing
    )
    assert other['n_voided_chain_dead'] == 0
    assert other['speculative_ahead']['matched'] == 1
    assert other['speculative_ahead_adopted']['matched'] == 1
    # The same void with reason='chain_dead' DOES disqualify it, so the test
    # pins the filter rather than a landing that could never be disqualified.
    dead = mlt.compute_speculation(
        speculative, [_vv('C1', 0, 'dispatch')], [], landing
    )
    assert dead['speculative_ahead']['matched'] == 1
    assert dead['speculative_ahead_adopted']['matched'] == 0


def test_adopted_ahead_has_the_same_shape_as_the_loose_measure():
    result = _adopted_result()
    assert set(result['speculative_ahead_adopted']) == set(
        result['speculative_ahead']
    ) == {'matched', 'total', 'share'}


def test_adopted_ahead_share_is_none_not_zero_on_an_empty_denominator():
    adopted = mlt.compute_speculation([], [], [], [])['speculative_ahead_adopted']
    # None, not 0.0 — same contract as every other rate in this module: an
    # empty window is "nobody landed", not "nobody landed with speculation".
    assert adopted['share'] is None
    assert adopted == {'matched': 0, 'total': 0, 'share': None}


def test_adopted_ahead_leaves_the_existing_loose_measure_untouched():
    # The landed contract: the loose key's known answers from
    # test_speculation_ahead_landing_share_is_matched_over_total must be
    # byte-identical after the strict measure is added beside it.
    result = _spec_result()
    assert result['speculative_ahead'] == {
        'matched': 1, 'total': 3, 'share': pytest.approx(1 / 3),
    }
    # No task in that fixture was voided between its speculation and its
    # landing, so the strict measure agrees there — the two only diverge on
    # the voided-then-landed population.
    assert result['speculative_ahead_adopted'] == {
        'matched': 1, 'total': 3, 'share': pytest.approx(1 / 3),
    }


# ---------------------------------------------------------------------------
# compute_speculation — the VOID ANATOMY.
#
# The intuitive reading of a 58% void rate is "58% of verify capacity burned".
# It is not: the dispatch-point void in `merge_queue.py::SpeculativeMergeWorker`
# fires BEFORE host acquisition, so it discards a merge BUILD and never a
# verify. These tests pin the split that makes the difference visible — a void
# is `verify_burned` only when a `merge_verify` for the same task actually ran
# between the item's last preceding speculation and the void — plus the
# `dead_link` fan-out that says whether voids are independent stragglers or one
# dead base cascading into many.
# ---------------------------------------------------------------------------


def _vv_link(task_id, minute, dead_link) -> dict[str, Any]:
    """A chain_dead void carrying an EXPLICIT dead_link.

    ``_vv`` derives a unique link per minute; the fan-out tests need several
    voids to share one dead base SHA.
    """
    event = _vv(task_id, minute, 'dispatch')
    event['data']['dead_link'] = dead_link
    return event


def _anatomy_fixture():
    """Four chain-dead voids covering both arms of the split.

    ``_sm`` stamps 03:MM, ``_v`` stamps HH:MM, ``_vv`` stamps 07:MM.

      V1  spec 03:00, merge_verify 05:00, void 07:00 -> verify_burned
      V2  spec 03:01,                     void 07:01 -> pre_verify
      V3  no speculation at all,          void 07:02 -> pre_verify
      V4  spec 03:03, void 07:03, merge_verify 08:00 -> pre_verify
                                          (the verify ran AFTER the void)
    """
    speculative = [_sm('V1', 0, '0'), _sm('V2', 1, '0'), _sm('V4', 3, '1')]
    voided = [
        _vv('V1', 0, 'dispatch'), _vv('V2', 1, 'dispatch'),
        _vv('V3', 2, 'dispatch'), _vv('V4', 3, 'dispatch'),
    ]
    verify = [
        _v('V1', 5, 0, 600_000, depth=1, speculative=True),
        _v('V4', 8, 0, 600_000, depth=1, speculative=True),
    ]
    return speculative, voided, verify, []


def _anatomy_result():
    return mlt.compute_speculation(*_anatomy_fixture())['void_anatomy']


def test_void_anatomy_counts_a_verify_between_speculation_and_void_as_burned():
    # V1 alone: a merge_verify actually ran on the doomed item before the void
    # discarded it. That is the expensive arm the measure exists to detect.
    assert _anatomy_result()['verify_burned'] == 1


def test_void_anatomy_counts_a_void_with_no_intervening_verify_as_pre_verify():
    # V2 (verify never ran) and V4 (the verify ran only AFTER the void) are
    # both pre-verify: the void cost a merge build and a re-merge, not a verify.
    assert _anatomy_result()['pre_verify'] == 3


def test_void_anatomy_classifies_a_void_whose_task_never_speculated():
    # V3 has no preceding speculative_merge at all. It must still be
    # classified — dropping it silently would shrink the denominator and
    # inflate whichever arm survives.
    result = mlt.compute_speculation([], [_vv('V3', 2, 'dispatch')], [], [])
    assert result['void_anatomy']['pre_verify'] == 1
    assert result['void_anatomy']['verify_burned'] == 0


def test_void_anatomy_counts_only_a_SPECULATIVE_verify_as_burned():
    # The join key is the task COLUMN, not a request id, so a NON-speculative
    # merge_verify in the interval (a post-merge verify, or a rebased-gate
    # verify for an earlier attempt on the same task) is not evidence that a
    # speculative verify was discarded. Booking it as verify_burned would be
    # an INFLATIONARY error in the one arm whose non-zero-ness is the trigger
    # to revisit the diagnosis's headline.
    speculative = [_sm('B1', 0, '0')]
    voided = [_vv('B1', 0, 'dispatch')]
    non_spec = [_v('B1', 5, 0, 600_000, depth=1, speculative=False)]
    anatomy = mlt.compute_speculation(
        speculative, voided, non_spec, []
    )['void_anatomy']
    assert anatomy['verify_burned'] == 0
    assert anatomy['pre_verify'] == 1
    # Flip that same row to speculative and it IS the expensive arm — so the
    # test pins the filter, not merely a quiet zero.
    spec_verify = [_v('B1', 5, 0, 600_000, depth=1, speculative=True)]
    anatomy = mlt.compute_speculation(
        speculative, voided, spec_verify, []
    )['void_anatomy']
    assert anatomy['verify_burned'] == 1
    assert anatomy['pre_verify'] == 0


def test_void_anatomy_tallies_an_unreadable_void_as_unclassifiable():
    # A void with an unparseable timestamp and one with a NULL task_id cannot
    # be placed in either arm. They get their own tally rather than riding in
    # pre_verify, which would silently spend them on the cheap arm — the arm
    # this module's own conclusion rests on.
    bad_ts = _vv('U1', 0, 'dispatch')
    bad_ts['timestamp'] = 'not-a-timestamp'
    no_task = _vv('U2', 1, 'dispatch')
    no_task['task_id'] = None
    anatomy = mlt.compute_speculation(
        [], [bad_ts, no_task, _vv('U3', 2, 'dispatch')], [], []
    )['void_anatomy']
    assert anatomy['unclassifiable'] == 2
    assert anatomy['pre_verify'] == 1
    assert anatomy['verify_burned'] == 0
    # Still counted as chain-dead voids and still tallied into the fan-out:
    # unreadable for the arm split is not unreadable for everything.
    assert anatomy['dead_link_distinct'] == 3


def test_void_anatomy_arms_partition_the_chain_dead_voids():
    anatomy = _anatomy_result()
    assert (
        anatomy['verify_burned'] + anatomy['pre_verify']
        + anatomy['unclassifiable']
    ) == 4
    # And over the shared fixture, where one voided row carries
    # reason='other': the anatomy is over CHAIN-DEAD voids only, so the arms
    # sum to n_voided_chain_dead and not to len(voided_events).
    result = _spec_result()
    anatomy = result['void_anatomy']
    assert (
        anatomy['verify_burned'] + anatomy['pre_verify']
        + anatomy['unclassifiable']
    ) == result['n_voided_chain_dead'] == 3


def test_void_anatomy_reports_dead_link_fan_out():
    # One dead base SHA voided two items; two more voided one each.
    voided = [
        _vv_link('F1', 0, 'deadA'), _vv_link('F2', 1, 'deadA'),
        _vv_link('F3', 2, 'deadB'), _vv_link('F4', 3, 'deadC'),
    ]
    anatomy = mlt.compute_speculation([], voided, [], [])['void_anatomy']
    assert anatomy['dead_link_distinct'] == 3
    assert anatomy['dead_link_max_voids'] == 2


def test_void_anatomy_tallies_a_void_with_no_dead_link_under_the_sentinel():
    stray = _vv('F5', 4, 'dispatch')
    del stray['data']['dead_link']
    anatomy = mlt.compute_speculation(
        [], [_vv_link('F1', 0, 'deadA'), stray], [], []
    )['void_anatomy']
    # The module's UNKNOWN sentinel, same idiom as void_points — not a crash
    # and not a silent drop.
    assert anatomy['dead_link_unknown'] == 1
    # ONE real dead base. The sentinel is counted beside the fan-out, never
    # among it: rows that name no base at all are not a dead base, and
    # including them would present N unattributable voids as "N voids from one
    # base" — the shape a reader takes for cascade amplification.
    assert anatomy['dead_link_distinct'] == 1
    assert mlt.UNKNOWN == '(unknown)'


def test_void_anatomy_fan_out_max_ignores_a_large_sentinel_bucket():
    # The failure the exclusion prevents, at the scale that would matter: one
    # real base voiding a single item, beside three voids naming no base. With
    # the sentinel included the fan-out would read "max 3 voids from one dead
    # base" and the diagnosis's cascade-amplification check would fire on rows
    # that identify no base whatsoever.
    strays = []
    for i, task in enumerate(('S1', 'S2', 'S3')):
        stray = _vv(task, 10 + i, 'dispatch')
        del stray['data']['dead_link']
        strays.append(stray)
    anatomy = mlt.compute_speculation(
        [], [_vv_link('F1', 0, 'deadA'), *strays], [], []
    )['void_anatomy']
    assert anatomy['dead_link_distinct'] == 1
    assert anatomy['dead_link_max_voids'] == 1
    assert anatomy['dead_link_unknown'] == 3


def test_void_anatomy_fan_out_is_none_when_every_void_lacks_a_dead_link():
    stray = _vv('S1', 0, 'dispatch')
    del stray['data']['dead_link']
    anatomy = mlt.compute_speculation([], [stray], [], [])['void_anatomy']
    # No REAL base was named, so "the worst base killed n" has no answer —
    # None, not 0 and not 1, exactly as on an empty window.
    assert anatomy['dead_link_distinct'] == 0
    assert anatomy['dead_link_max_voids'] is None
    assert anatomy['dead_link_unknown'] == 1


def test_void_anatomy_is_zero_and_none_shaped_on_an_empty_window():
    anatomy = mlt.compute_speculation([], [], [], [])['void_anatomy']
    # Counts are a real 0 (nothing was voided); the max is None, never 0,
    # because "no void had a dead base" is not "the worst base killed none".
    assert anatomy == {
        'verify_burned': 0,
        'pre_verify': 0,
        'unclassifiable': 0,
        'dead_link_distinct': 0,
        'dead_link_max_voids': None,
        'dead_link_unknown': 0,
    }


# ---------------------------------------------------------------------------
# compute_queue_depth / compute_mixes
# ---------------------------------------------------------------------------


def test_queue_depth_percentiles_over_the_heartbeat_depth_field():
    hb = [_hb(h, [], depth=d) for h, d in enumerate([0, 1, 2, 3])]
    result = mlt.compute_queue_depth(hb)
    assert result['p50'] == 1.5
    assert result['p90'] == pytest.approx(2.7)
    assert result['max'] == 3
    assert result['n'] == 4


def test_queue_depth_is_none_not_zero_on_an_empty_window():
    result = mlt.compute_queue_depth([])
    assert result['p50'] is None and result['p90'] is None
    assert result['max'] is None
    assert result['n'] == 0


def test_queue_depth_skips_a_heartbeat_with_no_usable_depth():
    hb = [_hb(0, [], depth=4), {'timestamp': _ts(11, 1), 'data': {}},
          {'timestamp': _ts(11, 2), 'data': {'depth': None}}]
    assert mlt.compute_queue_depth(hb)['n'] == 1


def _mix_fixture():
    attempts = [
        {'timestamp': _ts(11, 2, i), 'task_id': f'm{i}', 'data': {'outcome': o}}
        for i, o in enumerate([
            'done', 'done', 'conflict',
            'gate_retry', 'gate_retry', 'cas_retry',
            'superseded',            # emitted by workflow.py, OUTSIDE OutcomeKind
            'a_future_outcome',      # vocabulary this script has never seen
        ])
    ]
    attempts.append({'timestamp': _ts(11, 2, 9), 'task_id': 'm9', 'data': {}})
    finalized = [
        _f('f1', 3, 0), _f('f2', 3, 1),
        _f('f3', 3, 2, state='blocked'),
        _f('f4', 3, 3, state='a_future_state'),
        {'timestamp': _ts(11, 3, 4), 'task_id': 'f5', 'data': {}},
    ]
    return attempts, finalized


def test_mixes_tally_outcomes_including_values_outside_the_enum():
    result = mlt.compute_mixes(*_mix_fixture())
    counts = result['attempt_outcomes']['counts']
    # 'superseded' is emitted from workflow.py and is deliberately NOT an
    # OutcomeKind member; validating against an imported enum would drop it.
    assert counts['superseded'] == 1
    assert counts['a_future_outcome'] == 1
    assert counts['done'] == 2
    assert counts[mlt.UNKNOWN] == 1
    assert result['attempt_outcomes']['total'] == 9
    assert result['attempt_outcomes']['shares']['done'] == pytest.approx(2 / 9)


def test_mixes_split_non_terminal_outcomes_from_terminal_ones():
    result = mlt.compute_mixes(*_mix_fixture())
    outcomes = result['attempt_outcomes']
    # gate_retry/cas_retry mean "the attempt is still live". Folding them in
    # with terminal outcomes makes the mix read as a landing tally.
    assert outcomes['non_terminal'] == {'gate_retry': 2, 'cas_retry': 1}
    assert outcomes['n_non_terminal'] == 3
    assert outcomes['n_terminal'] == 6
    assert 'superseded' in outcomes['terminal']


def test_mixes_tally_finalize_states_including_unknown_ones():
    result = mlt.compute_mixes(*_mix_fixture())
    states = result['finalize_states']
    assert states['counts'] == {
        'done': 2, 'blocked': 1, 'a_future_state': 1, mlt.UNKNOWN: 1,
    }
    assert states['total'] == 5
    assert states['shares']['done'] == pytest.approx(0.4)


def test_mixes_are_empty_not_zero_on_an_empty_window():
    result = mlt.compute_mixes([], [])
    assert result['attempt_outcomes']['counts'] == {}
    assert result['attempt_outcomes']['total'] == 0
    assert result['attempt_outcomes']['shares'] == {}
    assert result['finalize_states']['counts'] == {}


# ---------------------------------------------------------------------------
# compute_chains — `landed_via_chain` is an INT that is SUMMED.
#
# event_store.py documents it on the merge_finalized payload as "1 on an item
# landed by a deep merge-ahead chain walk, None otherwise" (the task 3186
# delta). It is designed to be SUMmed — scripts/merge-deep-canary-predicate.sh
# is the existing consumer that pins the unit that way. It is NOT a boolean
# flag and NOT the chain size.
# ---------------------------------------------------------------------------


def _chain_fixture():
    finalized = [
        _f('c1', 4, 0), _f('c2', 4, 1), _f('c3', 4, 2),
        _f('c4', 4, 3), _f('c5', 4, 4), _f('c6', 4, 5),
    ]
    for event, value in zip(
        finalized, [1, 1, None, '__absent__', 1, 2], strict=True
    ):
        if value != '__absent__':
            event['data']['landed_via_chain'] = value
    verify = [
        _v('c1', 5, 0, 600_000, chain_items=1),
        _v('c2', 5, 1, 600_000, chain_items=1),
        _v('c5', 5, 2, 600_000, chain_items=3),
        _v('c6', 5, 3, 600_000, chain_items=2),
    ]
    return finalized, verify


def test_chains_sums_landed_via_chain_rather_than_counting_rows():
    result = mlt.compute_chains(*_chain_fixture())
    # Values are 1, 1, None, absent, 1, 2 -> the SUM is 5 over 4 chain
    # landings. Treating the field as a boolean flag would give 4; treating it
    # as a row count would also give 4.
    assert result['items_landed_via_chain'] == 5
    assert result['n_chain_landings'] == 4
    assert result['items_landed_via_chain'] != result['n_chain_landings']


def test_chains_share_is_chain_landings_over_all_landings():
    result = mlt.compute_chains(*_chain_fixture())
    assert result['n_landings'] == 6
    assert result['chain_landed_share'] == pytest.approx(4 / 6)


def test_chains_chain_items_distribution_comes_from_merge_verify():
    result = mlt.compute_chains(*_chain_fixture())
    # chain_items is >= 1 always and never None — a non-chained verify is a
    # chain of one, not a missing value.
    assert result['chain_items']['distribution'] == {1: 2, 2: 1, 3: 1}
    assert result['chain_items']['n'] == 4


def test_chains_items_per_deep_verify_averages_only_the_deep_ones():
    result = mlt.compute_chains(*_chain_fixture())
    # Deep = chain_items > 1: the 3 and the 2. Averaging in the two 1s would
    # dilute the figure toward 1 and hide how long real chains get.
    assert result['chain_items']['n_deep'] == 2
    assert result['chain_items']['items_per_deep_verify'] == pytest.approx(2.5)


def test_chains_reports_zero_items_and_a_real_zero_share_when_none_chained():
    finalized = [_f('n1', 4, 0), _f('n2', 4, 1)]
    result = mlt.compute_chains(finalized, [])
    assert result['items_landed_via_chain'] == 0
    assert result['n_chain_landings'] == 0
    # 0.0, not None: two landings were observed and neither chained. Reporting
    # None here would imply chains went unmeasured.
    assert result['chain_landed_share'] == 0.0


def test_chains_share_is_none_when_there_were_no_landings_at_all():
    result = mlt.compute_chains([], [])
    assert result['n_landings'] == 0
    assert result['chain_landed_share'] is None
    assert result['chain_items']['items_per_deep_verify'] is None


def test_chains_ignores_non_done_finalize_rows():
    finalized, verify = _chain_fixture()
    finalized.append({'timestamp': _ts(11, 4, 9), 'task_id': 'c9',
                      'data': {'state': 'blocked', 'landed_via_chain': 1}})
    result = mlt.compute_chains(finalized, verify)
    assert result['n_landings'] == 6
    assert result['items_landed_via_chain'] == 5


def test_chains_tolerates_a_non_numeric_landed_via_chain():
    finalized = [_f('c1', 4, 0)]
    finalized[0]['data']['landed_via_chain'] = 'yes'
    result = mlt.compute_chains(finalized, [])
    assert result['items_landed_via_chain'] == 0
    assert result['n_unusable_landed_via_chain'] == 1


# ---------------------------------------------------------------------------
# Multi-project extent — `--project-root` is REPEATABLE (plan decision 5).
#
# The `events` table has no project column, and `account_events.project_id`
# lives in a different store entirely (shared/src/shared/cost_store.py) with a
# disjoint event vocabulary and no join key. So "by project" is not derivable
# from one root: the only way to get it is to read one runs.db PER root and
# label every bundle with the root it came from. Merging two roots into one
# undifferentiated tally would destroy exactly the signal the PRD's void-rate
# decomposition needs (root A 0.30 vs root B ~0.58 below).
# ---------------------------------------------------------------------------


def test_project_root_flag_is_repeatable(corpus_roots):
    root_a, root_b = corpus_roots
    args = mlt.build_parser().parse_args(
        ['--project-root', str(root_a), '--project-root', str(root_b)]
    )
    assert args.project_root == [str(root_a), str(root_b)]
    assert mlt.resolve_project_roots(args.project_root) == [
        root_a.resolve(), root_b.resolve()
    ]


def test_resolve_project_roots_normalises_every_root(tmp_path):
    # The root is the project LABEL, not just an input path, so '.' and a
    # trailing '/..' must not produce two different labels for one project.
    (tmp_path / 'scripts').mkdir()
    roots = mlt.resolve_project_roots([str(tmp_path / 'scripts' / '..')])
    assert roots == [tmp_path.resolve()]
    assert roots[0].is_absolute()


def test_resolve_project_roots_deduplicates_order_preservingly(corpus_roots):
    root_a, root_b = corpus_roots
    # Same project spelled two ways. Without de-duplication main's --json
    # payload (keyed by the label) would collapse them while the text report
    # printed the block twice, so the two renderings would disagree about how
    # many projects were read.
    roots = mlt.resolve_project_roots([
        str(root_b), str(root_a), str(root_a / 'data' / '..'), str(root_b),
    ])
    assert roots == [root_b.resolve(), root_a.resolve()]


def test_main_reports_a_repeated_root_once_in_both_renderings(capsys, corpus_roots):
    root_a, _ = corpus_roots
    argv = ['--project-root', str(root_a),
            '--project-root', str(root_a / 'data' / '..'),
            '--window', CORPUS_WINDOW]
    _, text, _ = _run(capsys, *argv)
    _, raw, _ = _run(capsys, *argv, '--json')
    assert text.count('=== project: ') == 1
    assert len(json.loads(raw)['projects']) == 1


def test_project_root_defaults_to_the_main_checkout_when_not_given():
    args = mlt.build_parser().parse_args([])
    # argparse's append action leaves None, not []; the default is applied by
    # resolve_project_roots so a caller passing None gets the same answer.
    assert args.project_root is None
    assert mlt.resolve_project_roots(args.project_root) == [default_project_root()]


def test_collect_project_labels_its_bundle_with_the_root_it_read(corpus_roots):
    root_a, _ = corpus_roots
    bundle = mlt.collect_project(root_a, CORPUS_LO_DT, CORPUS_HI_DT)
    assert bundle['project_root'] == str(root_a)
    assert bundle['runs_db'] == str(runs_db(root_a))
    assert bundle['error'] is None
    assert bundle['window'] == (CORPUS_LO, CORPUS_HI)


def test_collect_project_computes_every_always_on_section(corpus_roots):
    root_a, _ = corpus_roots
    sections = mlt.collect_project(root_a, CORPUS_LO_DT, CORPUS_HI_DT)['sections']
    assert set(sections) == {
        'landings_per_day', 'lead_time', 'verify_by_runner',
        'occupancy', 'queue_depth', 'mixes',
    }
    # Known answer for root A: complete buckets Aug 11..14 = [3, 1, 0, 4].
    assert sections['landings_per_day']['median'] == 2.0
    assert sections['landings_per_day']['max'] == 4
    assert sections['landings_per_day']['n_days'] == 4


def test_collect_project_adds_chains_and_speculation_only_when_asked(corpus_roots):
    root_a, _ = corpus_roots
    default = mlt.collect_project(root_a, CORPUS_LO_DT, CORPUS_HI_DT)
    assert 'chains' not in default['sections']
    assert 'speculation' not in default['sections']

    both = mlt.collect_project(
        root_a, CORPUS_LO_DT, CORPUS_HI_DT, chains=True, speculation=True
    )
    assert both['sections']['speculation']['void_rate'] == pytest.approx(0.30)
    # Corpus A lands two rows carrying landed_via_chain=1.
    assert both['sections']['chains']['items_landed_via_chain'] == 2


def test_collect_projects_reads_both_roots_and_never_merges_them(corpus_roots):
    root_a, root_b = corpus_roots
    bundles = mlt.collect_projects(
        [root_a, root_b], CORPUS_LO_DT, CORPUS_HI_DT
    )
    assert [b['project_root'] for b in bundles] == [str(root_a), str(root_b)]

    landings = [b['sections']['landings_per_day'] for b in bundles]
    # Root A's known answer is median 2.0/max 4; root B's is 1.5/2. A merged
    # tally would be [4, 3, 2, 5] -> median 3.5, matching NEITHER row.
    assert (landings[0]['median'], landings[0]['max']) == (2.0, 4)
    assert (landings[1]['median'], landings[1]['max']) == (1.5, 2)
    assert landings[0]['per_day'] != landings[1]['per_day']


def test_collect_projects_with_a_single_root_still_works_unchanged(corpus_roots):
    root_a, _ = corpus_roots
    solo = mlt.collect_projects([root_a], CORPUS_LO_DT, CORPUS_HI_DT)
    assert len(solo) == 1
    assert solo[0] == mlt.collect_project(root_a, CORPUS_LO_DT, CORPUS_HI_DT)


def test_speculation_void_rate_is_reported_per_project(corpus_roots):
    root_a, root_b = corpus_roots
    bundles = mlt.collect_projects(
        [root_a, root_b], CORPUS_LO_DT, CORPUS_HI_DT, speculation=True
    )
    a, b = (bundle['sections']['speculation'] for bundle in bundles)
    # Root A: 10 speculative_merge, 3 chain_dead voids. Root B: 12 and 7.
    assert (a['n_speculative'], a['n_voided_chain_dead']) == (10, 3)
    assert (b['n_speculative'], b['n_voided_chain_dead']) == (12, 7)
    assert a['void_rate'] == pytest.approx(0.30)
    assert b['void_rate'] == pytest.approx(7 / 12)


def test_void_rate_by_project_keys_the_spread_by_root(corpus_roots):
    root_a, root_b = corpus_roots
    bundles = mlt.collect_projects(
        [root_a, root_b], CORPUS_LO_DT, CORPUS_HI_DT, speculation=True
    )
    by_project = mlt.void_rate_by_project(bundles)
    assert list(by_project) == [str(root_a), str(root_b)]
    assert by_project[str(root_a)]['void_rate'] == pytest.approx(0.30)
    assert by_project[str(root_b)]['void_rate'] == pytest.approx(7 / 12)
    # The spread IS the finding — a pooled rate (10/22) would erase it.
    assert by_project[str(root_a)]['void_rate'] != by_project[str(root_b)]['void_rate']


def test_void_rate_by_project_skips_a_bundle_that_errored(tmp_path, corpus_roots):
    root_a, _ = corpus_roots
    missing = tmp_path / 'no_such_project'
    bundles = mlt.collect_projects(
        [root_a, missing], CORPUS_LO_DT, CORPUS_HI_DT, speculation=True
    )
    by_project = mlt.void_rate_by_project(bundles)
    # The failed root is absent rather than present with a rate of 0.0 — a
    # project whose DB could not be read has NO measured void rate.
    assert list(by_project) == [str(root_a)]


# ---------------------------------------------------------------------------
# void_rate_by_project must carry EVERY headline rate the diagnosis quotes.
#
# The point of the cross-project section is that ONE block reproduces the
# two-project headline. A reader who has to go back into each project's own
# speculation section to assemble the comparison is doing by hand what this
# section exists to do — and the void rate alone is the rate most likely to be
# misread, since it says nothing about what the void cost.
# ---------------------------------------------------------------------------


def _by_project(corpus_roots, **kwargs):
    root_a, root_b = corpus_roots
    bundles = mlt.collect_projects(
        [root_a, root_b], CORPUS_LO_DT, CORPUS_HI_DT, **kwargs
    )
    return str(root_a), str(root_b), mlt.void_rate_by_project(bundles)


def test_void_rate_by_project_keeps_the_three_existing_keys_unchanged(corpus_roots):
    a, b, by_project = _by_project(corpus_roots, speculation=True)
    assert by_project[a]['n_speculative'] == 10
    assert by_project[a]['n_voided_chain_dead'] == 3
    assert by_project[a]['void_rate'] == pytest.approx(0.30)
    assert by_project[b]['n_speculative'] == 12
    assert by_project[b]['n_voided_chain_dead'] == 7
    assert by_project[b]['void_rate'] == pytest.approx(7 / 12)


def test_void_rate_by_project_carries_both_ahead_shares_side_by_side(corpus_roots):
    a, b, by_project = _by_project(corpus_roots, speculation=True)
    # Root A: of 13 landings, a07/a08/a09 speculated before landing and none
    # of them was voided in between — the two measures agree there.
    assert by_project[a]['speculative_ahead'] == {
        'matched': 3, 'total': 13, 'share': pytest.approx(3 / 13),
    }
    assert by_project[a]['speculative_ahead_adopted'] == {
        'matched': 3, 'total': 13, 'share': pytest.approx(3 / 13),
    }
    # Root B is where they diverge, which is the whole point: b03/b04/b05/b06
    # each speculated at 04:0i on Aug 12, were VOIDED at 08:0i, and only landed
    # afterwards. The loose measure credits all four; the strict one credits
    # none. Only b01 — matched via a speculative merge_verify that was never
    # voided before its landing — survives.
    assert by_project[b]['speculative_ahead'] == {
        'matched': 5, 'total': 6, 'share': pytest.approx(5 / 6),
    }
    assert by_project[b]['speculative_ahead_adopted'] == {
        'matched': 1, 'total': 6, 'share': pytest.approx(1 / 6),
    }


def test_void_rate_by_project_carries_the_void_anatomy_split(corpus_roots):
    a, b, by_project = _by_project(corpus_roots, speculation=True)
    # No merge_verify ran between any item's speculation and its void in
    # either corpus, so every void is pre-verify: 3 and 7, side by side. The
    # spread the section reports is now a spread in what was WASTED, not just
    # in how often.
    assert by_project[a]['void_anatomy']['pre_verify'] == 3
    assert by_project[a]['void_anatomy']['verify_burned'] == 0
    assert by_project[b]['void_anatomy']['pre_verify'] == 7
    assert by_project[b]['void_anatomy']['verify_burned'] == 0
    # Fan-out: every void in both corpora carries its own dead_link.
    assert by_project[a]['void_anatomy']['dead_link_distinct'] == 3
    assert by_project[b]['void_anatomy']['dead_link_distinct'] == 7
    assert by_project[a]['void_anatomy']['dead_link_max_voids'] == 1


def test_void_rate_by_project_skips_an_errored_bundle_for_the_new_keys_too(
    tmp_path, corpus_roots
):
    root_a, _ = corpus_roots
    missing = tmp_path / 'no_such_project'
    bundles = mlt.collect_projects(
        [root_a, missing], CORPUS_LO_DT, CORPUS_HI_DT, speculation=True
    )
    by_project = mlt.void_rate_by_project(bundles)
    # Same guarantee as the void rate: the unreadable project has no measured
    # ahead share and no measured anatomy either, so it is ABSENT — never
    # present with a 0-filled split that would read as "nothing was wasted".
    assert list(by_project) == [str(root_a)]
    assert 'speculative_ahead_adopted' in by_project[str(root_a)]
    assert 'void_anatomy' in by_project[str(root_a)]


def test_void_rate_by_project_is_empty_without_the_speculation_flag(corpus_roots):
    _, _, by_project = _by_project(corpus_roots)
    # The --json schema contract: no --speculation means no speculation
    # section anywhere, not a section of zeros.
    assert by_project == {}


def test_collect_project_reports_a_missing_db_as_a_labelled_error(tmp_path):
    missing = tmp_path / 'no_such_project'
    bundle = mlt.collect_project(missing, CORPUS_LO_DT, CORPUS_HI_DT)
    assert bundle['project_root'] == str(missing)
    assert bundle['error'] is not None
    # Loud: the message names the path that was actually looked for, so the
    # operator can see whether it was the root or the layout that was wrong.
    assert str(runs_db(missing)) in bundle['error']
    # And empty — NOT a bundle of zeros. "This DB could not be read" must never
    # render identically to "this project landed nothing in the window".
    assert bundle['sections'] == {}


def test_collect_project_reports_an_unreadable_db_as_a_labelled_error(tmp_path):
    root = tmp_path / 'corrupt'
    (root / 'data' / 'orchestrator').mkdir(parents=True)
    (root / 'data' / 'orchestrator' / 'runs.db').write_text('not a sqlite database')
    bundle = mlt.collect_project(root, CORPUS_LO_DT, CORPUS_HI_DT)
    assert bundle['error'] is not None
    assert str(runs_db(root)) in bundle['error']
    assert bundle['sections'] == {}


def test_collect_projects_keeps_reporting_when_one_root_fails(tmp_path, corpus_roots):
    root_a, root_b = corpus_roots
    missing = tmp_path / 'no_such_project'
    bundles = mlt.collect_projects(
        [missing, root_a, root_b], CORPUS_LO_DT, CORPUS_HI_DT
    )
    # Order is preserved and the failure does not abort the two good roots.
    assert [b['project_root'] for b in bundles] == [
        str(missing), str(root_a), str(root_b)
    ]
    assert bundles[0]['error'] is not None
    assert bundles[1]['error'] is None and bundles[2]['error'] is None
    assert bundles[1]['sections']['landings_per_day']['median'] == 2.0
    assert bundles[2]['sections']['landings_per_day']['median'] == 1.5


def test_collect_projects_flags_that_some_bundle_errored(tmp_path, corpus_roots):
    root_a, _ = corpus_roots
    good = mlt.collect_projects([root_a], CORPUS_LO_DT, CORPUS_HI_DT)
    assert mlt.any_bundle_failed(good) is False
    mixed = mlt.collect_projects(
        [root_a, tmp_path / 'nope'], CORPUS_LO_DT, CORPUS_HI_DT
    )
    assert mlt.any_bundle_failed(mixed) is True


# ---------------------------------------------------------------------------
# The None -> 'n/a' rendering contract.
#
# The compute layer is careful to return None rather than 0.0 for an empty
# series, because "the laptop ran no verify this window" and "the laptop's
# verifies took 0.0 minutes" are different findings. That care is worth
# nothing if the four functions that translate None into TEXT get it wrong,
# so they are pinned directly: a regression that prints 0.0 for an unmeasured
# series would otherwise ship green (the compute-layer assertions all pass
# with _num/_count/_pct/_rate rewritten to render None as zero).
#
# The converse is pinned too: a REAL zero must still print as a zero. An
# empty window with complete day buckets genuinely landed nothing, and
# `median 0.0` is the right rendering of that.
# ---------------------------------------------------------------------------

_NA_WINDOW = (CORPUS_LO, CORPUS_HI)


@pytest.mark.parametrize(
    'render', [mlt._num, mlt._count, mlt._pct, mlt._rate],
    ids=['_num', '_count', '_pct', '_rate'],
)
def test_every_renderer_turns_none_into_n_a_never_a_zero(render):
    assert render(None) == 'n/a'


def test_the_renderers_still_format_a_real_value():
    assert mlt._num(12.34) == '12.3'
    assert mlt._num(12.34, 3) == '12.340'
    assert mlt._num(0.0) == '0.0'
    assert mlt._count(27) == '27'
    assert mlt._count(0) == '0'
    assert mlt._pct(0.222) == '22.2%'
    assert mlt._rate(0.3) == '0.300'


def test_lead_time_renders_an_empty_series_as_n_a_never_zero():
    section = mlt.compute_lead_time([], [], [], [], CORPUS_LO_DT, CORPUS_HI_DT)
    body = '\n'.join(mlt._format_lead_time(section, _NA_WINDOW))
    # Six series rows x p50/p90/min/max, every one unmeasured.
    assert body.count('n/a') == 24
    assert '0.0' not in body


def test_lead_time_renders_the_requeue_and_verify_to_land_rows_in_order():
    bundle = {
        'project_root': '/nowhere',
        'runs_db': '/nowhere/data/orchestrator/runs.db',
        'window': _NA_WINDOW,
        'error': None,
        'sections': {'lead_time': _requeue_result('A1')},
    }
    lines = mlt.format_report([bundle]).splitlines()
    labels = ['lead', 'queue wait', 're-queued', 'verify', 'finalize+CAS',
              'verify->land']
    positions = [
        next(i for i, line in enumerate(lines) if line.startswith(f'    {label} '))
        for label in labels
    ]
    assert positions == sorted(positions)
    p50 = {label: lines[i].split()[-5] for label, i in zip(labels, positions, strict=True)}
    assert p50['re-queued'] == '85.0'
    assert p50['verify->land'] == '5.0'


def test_queue_depth_renders_an_empty_series_as_n_a_never_zero():
    body = '\n'.join(mlt._format_queue_depth(mlt.compute_queue_depth([]), _NA_WINDOW))
    assert body.count('n/a') == 4
    assert '0.0' not in body


def test_verify_by_runner_renders_a_runner_with_no_duration_as_n_a():
    # The scenario the contract exists for: the host appears, so it is not
    # omitted, but nothing it did in this window is timed.
    section = mlt.compute_verify_by_runner(
        [_v('t1', 1, 0, None, runner='laptop')]
    )
    body = '\n'.join(mlt._format_verify_by_runner(section, _NA_WINDOW))
    assert 'p50     n/a' in body
    assert 'p90     n/a' in body
    assert '0.0' not in body


def test_format_report_renders_a_real_zero_as_a_zero_not_as_n_a():
    # A window with four complete, empty day buckets DID measure something:
    # nothing landed. That is 0.0, and rendering it as n/a would be the
    # mirror-image error.
    bundle = {
        'project_root': '/nowhere',
        'runs_db': '/nowhere/data/orchestrator/runs.db',
        'window': _NA_WINDOW,
        'error': None,
        'sections': {
            'landings_per_day': mlt.compute_landings_per_day(
                [], CORPUS_LO_DT, CORPUS_HI_DT
            ),
            'lead_time': mlt.compute_lead_time(
                [], [], [], [], CORPUS_LO_DT, CORPUS_HI_DT
            ),
            'queue_depth': mlt.compute_queue_depth([]),
        },
    }
    out = mlt.format_report([bundle])
    assert 'median 0.0' in out          # measured: four empty day buckets
    assert 'n/a' in out                 # unmeasured: no landing to time


# ---------------------------------------------------------------------------
# End-to-end CLI — main(argv) over the two fixture roots.
#
# ALWAYS-ON vs FLAGGED. The always-on sections are landings/day, the lead-time
# split, verify by runner, occupancy, queue depth and the outcome mixes;
# `--chains` and `--speculation` are OFF by default and add theirs when passed.
# (The step text lists speculation in both places; the explicit "off by
# default" clause governs, and it agrees with the module docstring and with
# collect_project's keyword defaults.)
#
# Every section header carries the CONCRETE RESOLVED window it was computed
# over (plan decision 3). The PRD's § Background table is not single-windowed
# — seven rows are 14d and four are 30d — so a header without its window lets
# a 14d row and a 30d row be read as if they were the same measurement.
# ---------------------------------------------------------------------------

CORPUS_WINDOW_LABEL = f'{CORPUS_LO} .. {CORPUS_HI}'

ALWAYS_ON = (
    'landings_per_day', 'lead_time', 'verify_by_runner',
    'occupancy', 'queue_depth', 'mixes',
)


def _run(capsys, *argv) -> tuple[int, str, str]:
    """Run main(argv) and return (exit code, stdout, stderr)."""
    code = mlt.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _both(corpus_roots) -> list[str]:
    root_a, root_b = corpus_roots
    return [
        '--project-root', str(root_a), '--project-root', str(root_b),
        '--window', CORPUS_WINDOW,
    ]


def test_main_returns_zero_and_prints_every_always_on_section(capsys, corpus_roots):
    code, out, _ = _run(capsys, *_both(corpus_roots))
    assert code == 0
    for key in ALWAYS_ON:
        assert mlt.SECTION_TITLES[key] in out


def _project_blocks(out: str) -> dict[str, str]:
    """Split the text report into its per-project blocks, keyed by root.

    Substring checks over the WHOLE report cannot test the never-pooled
    property: the document carries dozens of formatted floats, so an absence
    assertion breaks on any unrelated percentile that happens to collide and
    passes for a pooling bug that happens to produce some other number. The
    property is "each project's own block carries that project's own number",
    which needs the blocks separated first.
    """
    blocks: dict[str, str] = {}
    current: str | None = None
    for line in out.splitlines():
        if line.startswith('=== project: ') and line.endswith(' ==='):
            current = line[len('=== project: '):-len(' ===')]
            blocks[current] = ''
        elif current is not None:
            blocks[current] += line + '\n'
    return blocks


def test_main_labels_each_project_and_never_merges_them(capsys, corpus_roots):
    root_a, root_b = corpus_roots
    _, out, _ = _run(capsys, *_both(corpus_roots))
    blocks = _project_blocks(out)
    # Exactly two blocks, one per root, each labelled with the root it read.
    assert set(blocks) == {str(root_a.resolve()), str(root_b.resolve())}
    # Root A's landings median is 2.0 and root B's is 1.5 — each printed in its
    # OWN block. A pooled tally would put one median in both (3.5 for these
    # fixtures, but the point is the per-block value, not that one number).
    assert 'median 2.0' in blocks[str(root_a.resolve())]
    assert 'median 1.5' in blocks[str(root_b.resolve())]
    assert 'median 1.5' not in blocks[str(root_a.resolve())]
    assert 'median 2.0' not in blocks[str(root_b.resolve())]


def test_main_chains_and_speculation_are_off_by_default(capsys, corpus_roots):
    _, out, _ = _run(capsys, *_both(corpus_roots))
    assert mlt.SECTION_TITLES['chains'] not in out
    assert mlt.SECTION_TITLES['speculation'] not in out


def test_main_chains_flag_adds_the_chain_section(capsys, corpus_roots):
    _, out, _ = _run(capsys, *_both(corpus_roots), '--chains')
    assert mlt.SECTION_TITLES['chains'] in out
    assert mlt.SECTION_TITLES['speculation'] not in out


def test_main_speculation_flag_adds_the_section_and_the_by_project_spread(
    capsys, corpus_roots
):
    root_a, root_b = corpus_roots
    _, out, _ = _run(capsys, *_both(corpus_roots), '--speculation')
    assert mlt.SECTION_TITLES['speculation'] in out
    assert mlt.SECTION_TITLES['chains'] not in out
    # Root A 3/10 = 0.300, root B 7/12 = 0.583 — each on its OWN line, in one
    # invocation. A pooled rate would be a single 10/22 line instead; asserting
    # the numerator/denominator pair pins that per-project shape, where a bare
    # '0.455' not in out would pass for any other pooled value.
    tail = out[out.index(mlt.VOID_RATE_BY_PROJECT_TITLE):]
    assert f'{root_a.resolve()}: 3/10 = 0.300' in tail
    assert f'{root_b.resolve()}: 7/12 = 0.583' in tail
    assert '10/22' not in tail


# ---------------------------------------------------------------------------
# Both output surfaces must carry the new rates.
#
# The user-observable signal for the speculation diagnosis is a command whose
# PRINTED output reproduces the report's headline. A measure that exists only
# in `--json` (or only in a function's return value) does not satisfy that, so
# the text report and the JSON payload are pinned together here.
# ---------------------------------------------------------------------------


def test_main_speculation_block_prints_the_strict_ahead_share_distinctly(
    capsys, corpus_roots
):
    root_a, _ = corpus_roots
    _, out, _ = _run(capsys, *_both(corpus_roots), '--speculation')
    block = _project_blocks(out)[str(root_a.resolve())]
    # Root A: 13 landings, 3 with speculation ahead, none voided in between —
    # so the two measures agree numerically and only the LABEL separates them.
    # That is exactly the case where mistakable wording would go unnoticed.
    assert 'landed with speculation ahead: 3/13 (0.231)' in block
    assert (
        'landed with speculation ahead and NOT voided first (strict): '
        '3/13 (0.231)'
    ) in block


def test_main_speculation_block_prints_the_void_anatomy_and_fan_out(
    capsys, corpus_roots
):
    root_a, root_b = corpus_roots
    _, out, _ = _run(capsys, *_both(corpus_roots), '--speculation')
    blocks = _project_blocks(out)
    # A void rate on its own invites the reading "that much verify capacity
    # burned". The split has to be on the same screen as the rate, or the
    # misreading is the default one.
    assert (
        'void anatomy: 3 pre-verify (build discarded before host '
        'acquisition), 0 verify-burned'
    ) in blocks[str(root_a.resolve())]
    assert (
        'void anatomy: 7 pre-verify (build discarded before host '
        'acquisition), 0 verify-burned'
    ) in blocks[str(root_b.resolve())]
    assert (
        'dead_link fan-out: 3 distinct dead base(s), max 1 void(s) from one, '
        '0 with no dead_link'
    ) in blocks[str(root_a.resolve())]


def test_main_cross_project_block_prints_both_shares_and_the_pre_verify_count(
    capsys, corpus_roots
):
    root_a, root_b = corpus_roots
    code, out, _ = _run(capsys, *_both(corpus_roots), '--speculation')
    assert code == 0
    tail = out[out.index(mlt.VOID_RATE_BY_PROJECT_TITLE):]
    # The existing per-root rate line is unchanged...
    assert f'{root_a.resolve()}: 3/10 = 0.300' in tail
    assert f'{root_b.resolve()}: 7/12 = 0.583' in tail
    # ...and each root now carries its own two shares and its own waste split,
    # so this one block reproduces the whole two-project headline.
    assert (
        'ahead 3/13 (0.231) loose, 3/13 (0.231) strict; '
        '3 pre-verify void(s), 0 verify-burned'
    ) in tail
    assert (
        'ahead 5/6 (0.833) loose, 1/6 (0.167) strict; '
        '7 pre-verify void(s), 0 verify-burned'
    ) in tail


def test_main_json_carries_the_new_keys_on_both_surfaces(capsys, corpus_roots):
    root_a, root_b = corpus_roots
    _, raw, _ = _run(capsys, *_both(corpus_roots), '--speculation', '--json')
    payload = json.loads(raw)
    spec_b = payload['projects'][str(root_b)]['sections']['speculation']
    assert spec_b['speculative_ahead_adopted'] == {
        'matched': 1, 'total': 6, 'share': pytest.approx(1 / 6),
    }
    assert spec_b['void_anatomy']['pre_verify'] == 7
    assert spec_b['void_anatomy']['verify_burned'] == 0
    by_project = payload['void_rate_by_project']
    assert by_project[str(root_a)]['speculative_ahead_adopted']['matched'] == 3
    assert by_project[str(root_b)]['void_anatomy']['dead_link_distinct'] == 7


def test_main_without_the_flag_prints_no_block_and_empties_the_mapping(
    capsys, corpus_roots
):
    # NB the test name deliberately avoids the word this asserts is absent:
    # pytest derives tmp_path from the test name and the report prints that
    # path, so a name containing it would make the absence check unfalsifiable.
    _, out, _ = _run(capsys, *_both(corpus_roots))
    assert mlt.SECTION_TITLES['speculation'] not in out
    assert 'void anatomy' not in out
    assert 'dead_link fan-out' not in out
    # '(strict)' with its parentheses, not the bare word: the lead-time
    # section legitimately says "strictly before them" on every run.
    assert '(strict)' not in out
    _, raw, _ = _run(capsys, *_both(corpus_roots), '--json')
    payload = json.loads(raw)
    # The schema contract: the key is always present and always empty without
    # the flag — never a section of zeros.
    assert payload['void_rate_by_project'] == {}


def test_main_every_section_header_carries_the_resolved_window(capsys, corpus_roots):
    _, out, _ = _run(capsys, *_both(corpus_roots), '--chains', '--speculation')
    headers = [ln for ln in out.splitlines() if ln.startswith(mlt.SECTION_PREFIX)]
    # Eight sections per project across two projects.
    assert len(headers) == 16
    for header in headers:
        assert CORPUS_WINDOW_LABEL in header, header


def test_main_stamps_the_window_it_actually_resolved_not_the_spec(
    capsys, corpus_roots
):
    root_a, _ = corpus_roots
    _, out, _ = _run(
        capsys, '--project-root', str(root_a), '--window', '2026-08-10..2026-08-15'
    )
    # The bare-date spec resolves to midnight UTC on both ends; the header must
    # show the resolved instants, so a 14d row and a 30d row can never be
    # confused for one another.
    assert '2026-08-10T00:00:00+00:00 .. 2026-08-15T00:00:00+00:00' in out
    assert '--window' not in out


def test_main_occupancy_prints_all_three_estimators(capsys, corpus_roots):
    _, out, _ = _run(capsys, *_both(corpus_roots))
    lowered = out.lower()
    # They disagree by design; suppressing any one of them destroys the signal.
    assert 'locf' in lowered
    assert 'raw-sample' in lowered
    assert 'verify-duration' in lowered


def test_main_json_is_parseable_and_keyed_by_project_root(capsys, corpus_roots):
    root_a, root_b = corpus_roots
    code, out, _ = _run(capsys, *_both(corpus_roots), '--json')
    assert code == 0
    payload = json.loads(out)
    assert list(payload['projects']) == [str(root_a), str(root_b)]
    assert payload['window'] == [CORPUS_LO, CORPUS_HI]


def test_main_json_carries_the_same_numbers_as_the_text_report(capsys, corpus_roots):
    root_a, root_b = corpus_roots
    _, text, _ = _run(capsys, *_both(corpus_roots), '--speculation')
    _, raw, _ = _run(capsys, *_both(corpus_roots), '--speculation', '--json')
    payload = json.loads(raw)

    landings_a = payload['projects'][str(root_a)]['sections']['landings_per_day']
    landings_b = payload['projects'][str(root_b)]['sections']['landings_per_day']
    assert (landings_a['median'], landings_a['max']) == (2.0, 4)
    assert (landings_b['median'], landings_b['max']) == (1.5, 2)
    assert 'median 2.0' in text and 'median 1.5' in text

    spec_a = payload['projects'][str(root_a)]['sections']['speculation']
    assert spec_a['void_rate'] == pytest.approx(0.30)
    assert payload['void_rate_by_project'][str(root_b)]['void_rate'] == (
        pytest.approx(7 / 12)
    )


def test_main_json_prints_no_human_prose_to_stdout(capsys, corpus_roots):
    _, out, _ = _run(capsys, *_both(corpus_roots), '--json')
    # json.loads over the WHOLE stream: a single line of prose before or after
    # the payload would make this raise.
    json.loads(out)
    assert mlt.SECTION_TITLES['landings_per_day'] not in out


def test_main_returns_nonzero_when_a_projects_db_is_unreadable(
    capsys, tmp_path, corpus_roots
):
    root_a, _ = corpus_roots
    missing = tmp_path / 'no_such_project'
    code, out, err = _run(
        capsys, '--project-root', str(root_a), '--project-root', str(missing),
        '--window', CORPUS_WINDOW,
    )
    assert code != 0
    # Loud on stderr, naming the path actually looked for...
    assert str(runs_db(missing)) in err
    # ...and the healthy project's rows are still printed.
    assert 'median 2.0' in out
    assert str(root_a) in out


def test_main_json_still_reports_the_failed_project_in_the_payload(
    capsys, tmp_path, corpus_roots
):
    root_a, _ = corpus_roots
    missing = tmp_path / 'no_such_project'
    code, out, _ = _run(
        capsys, '--project-root', str(root_a), '--project-root', str(missing),
        '--window', CORPUS_WINDOW, '--json',
    )
    assert code != 0
    payload = json.loads(out)
    failed = payload['projects'][str(missing)]
    assert failed['error'] is not None
    # Empty, not zeros: an unreadable store is not a quiet fortnight.
    assert failed['sections'] == {}


def test_main_default_window_is_14d_relative_to_the_injected_now(
    capsys, corpus_roots
):
    root_a, _ = corpus_roots
    now = datetime(2026, 8, 15, 0, 0, tzinfo=UTC)
    code = mlt.main(['--project-root', str(root_a)], now=now)
    out = capsys.readouterr().out
    assert code == 0
    assert '2026-08-01T00:00:00+00:00 .. 2026-08-15T00:00:00+00:00' in out


def test_main_rejects_a_malformed_window_loudly_without_a_traceback(capsys):
    code, out, err = _run(capsys, '--window', '14x')
    assert code != 0
    assert "'14x'" in err
    assert out == ''


def test_main_defaults_to_the_main_checkout_when_no_project_root_is_given(capsys):
    # Read-only against the main checkout's store, window-bounded; asserts
    # only the LABEL, never a number (runs.db is mutated continuously by the
    # running orchestrator).
    main_checkout = default_project_root()
    code, out, _ = _run(capsys, '--window', '2026-01-01..2026-01-02', '--json')
    payload = json.loads(out)
    assert list(payload['projects']) == [str(main_checkout)]
    # The exit code is derived rather than hardcoded: a host whose main
    # checkout has no data/orchestrator/runs.db (a fresh clone, a CI runner)
    # must not fail where the live host passes — the non-hermeticity this
    # module's docstring forbids. Deriving it pins the contract on BOTH:
    # readable store -> 0, unreadable -> 1.
    has_store = runs_db(main_checkout).is_file()
    assert code == (0 if has_store else 1)
    assert (payload['projects'][str(main_checkout)]['error'] is None) is has_store


# ---------------------------------------------------------------------------
# Lane policy signals (--policy) — merge-lane-policy PRD D10, task 8523.
#
# KNOWN ANSWERS for _policy_fixture():
#   runner_reason  prefer_remote_free 2, remote_busy 1, (unknown) 1 (pre-α row)
#   base_relation  main 1, stacked 1, (unknown) 2 (a null and a pre-α row)
#   anchor_reason  no_tip 1, live_tip 1, (unknown) 2 (a null and a pre-11002 row)
#   cancelled      n 4; cascade 2, shutdown 1, operator_halt 1;
#                  elapsed (1.8M + 3.6M + 5.4M) ms = 3.0 h (one row has none);
#                  fraction p50 over [0.5, 1.5] = 1.0 (two rows are null)
#   voided         n 4, 2 with item_commit; head_failed 2, gate_rebased 1,
#                  (unknown) 1 (pre-α row with no killer)
#   queue_to_land  done rows [10, 30, 20] -> p50 20.0, p90 28.0, min 10, max 30;
#                  1 done row without the key; a blocked row's 999 is excluded
# ---------------------------------------------------------------------------


def _vp(task_id, minute, **facts) -> dict[str, Any]:
    return _v(task_id, 4, minute, 60_000, **facts)


def _vc(task_id, minute, cause, elapsed_ms, fraction) -> dict[str, Any]:
    return {'timestamp': _ts(11, 5, minute), 'task_id': task_id,
            'data': {'cause': cause, 'elapsed_ms': elapsed_ms,
                     'fraction': fraction, 'host': 'laptop'}}


def _vk(task_id, minute, site, item_commit) -> dict[str, Any]:
    void = _vv(task_id, minute, 'dispatch')
    void['data'].update(
        killer={'site': site, 'task_id': 'A'}, item_commit=item_commit,
    )
    return void


def _fq(task_id, minute, state='done', **queue_to_land) -> dict[str, Any]:
    finalized = _f(task_id, 6, minute, state)
    finalized['data'].update(queue_to_land)
    return finalized


def _policy_fixture():
    verify = [
        _vp('T1', 0, runner_reason='prefer_remote_free', base_relation='main',
            anchor_reason='no_tip'),
        _vp('T2', 1, runner_reason='prefer_remote_free', base_relation='stacked',
            anchor_reason='live_tip'),
        _vp('T3', 2, runner_reason='remote_busy', base_relation=None, anchor_reason=None),
        _vp('T4', 3),
    ]
    cancelled = [
        _vc('T2', 0, 'cascade', 1_800_000, 0.5),
        _vc('T3', 1, 'cascade', 3_600_000, None),
        _vc('T4', 2, 'shutdown', 5_400_000, 1.5),
        _vc('T5', 3, 'operator_halt', None, None),
    ]
    voided = [
        _vk('T2', 0, 'head_failed', 'c2'),
        _vk('T3', 1, 'head_failed', 'c3'),
        _vk('T4', 2, 'gate_rebased', None),
        _vv('T5', 3, 'adoption'),
    ]
    finalized = [
        _fq('T1', 0, queue_to_land_secs=10.0),
        _fq('T2', 1, queue_to_land_secs=30.0),
        _fq('T3', 2, queue_to_land_secs=20.0),
        _fq('T4', 3),
        _fq('T5', 4, 'blocked', queue_to_land_secs=999.0),
    ]
    return verify, cancelled, voided, finalized


def _policy_result():
    return mlt.compute_policy_signals(*_policy_fixture())


def test_policy_tallies_runner_reason_with_pre_alpha_rows_as_unknown():
    tally = _policy_result()['runner_reason']
    assert tally['counts'] == {
        'prefer_remote_free': 2, 'remote_busy': 1, mlt.UNKNOWN: 1,
    }
    assert tally['total'] == 4


def test_policy_tallies_base_relation_with_null_and_missing_as_unknown():
    assert _policy_result()['base_relation']['counts'] == {
        'main': 1, 'stacked': 1, mlt.UNKNOWN: 2,
    }


def test_policy_tallies_anchor_reason_with_null_and_missing_as_unknown():
    assert _policy_result()['anchor_reason']['counts'] == {
        'no_tip': 1, 'live_tip': 1, mlt.UNKNOWN: 2,
    }


def test_policy_summarises_cancelled_verifies():
    cancelled = _policy_result()['cancelled']
    assert cancelled['n'] == 4
    assert cancelled['causes']['counts'] == {
        'cascade': 2, 'shutdown': 1, 'operator_halt': 1,
    }
    assert cancelled['elapsed_hours'] == pytest.approx(3.0)
    assert cancelled['fraction_p50'] == pytest.approx(1.0)


def test_policy_summarises_void_provenance():
    voided = _policy_result()['voided']
    assert voided['n'] == 4
    assert voided['n_with_item_commit'] == 2
    assert voided['killer_sites']['counts'] == {
        'head_failed': 2, 'gate_rebased': 1, mlt.UNKNOWN: 1,
    }


def test_policy_queue_to_land_is_over_done_rows_only_and_counts_missing():
    queue_to_land = _policy_result()['queue_to_land']
    assert queue_to_land['p50'] == pytest.approx(20.0)
    assert queue_to_land['p90'] == pytest.approx(28.0)
    assert (queue_to_land['min'], queue_to_land['max']) == (10.0, 30.0)
    assert queue_to_land['n'] == 3
    assert queue_to_land['n_missing'] == 1


def test_policy_is_none_shaped_not_zero_on_an_empty_window():
    empty = mlt.compute_policy_signals([], [], [], [])
    assert empty['cancelled']['n'] == 0
    assert empty['cancelled']['fraction_p50'] is None
    assert empty['queue_to_land']['p50'] is None
    assert empty['runner_reason']['total'] == 0


def _policy_events() -> list[dict[str, Any]]:
    verify, cancelled, voided, finalized = _policy_fixture()
    typed = [
        ('merge_verify', verify), ('merge_verify_cancelled', cancelled),
        ('verdict_voided', voided), ('merge_finalized', finalized),
    ]
    return [
        {'event_type': event_type, **event}
        for event_type, events in typed
        for event in events
    ]


@pytest.fixture
def policy_root(tmp_path, make_runs_db) -> Path:
    return _make_project_root(make_runs_db, tmp_path, 'policy', _policy_events())


def test_collect_project_adds_policy_signals_only_when_asked(policy_root):
    default = mlt.collect_project(policy_root, CORPUS_LO_DT, CORPUS_HI_DT)
    assert 'policy_signals' not in default['sections']

    policy = mlt.collect_project(
        policy_root, CORPUS_LO_DT, CORPUS_HI_DT, policy=True,
    )['sections']['policy_signals']
    assert policy == _policy_result()
    assert policy['cancelled']['n'] == 4


def test_format_report_renders_the_policy_section_under_its_window(policy_root):
    bundle = mlt.collect_project(policy_root, CORPUS_LO_DT, CORPUS_HI_DT, policy=True)
    report = mlt.format_report([bundle])
    [header] = [
        line for line in report.splitlines()
        if line.startswith('-- lane policy signals  [')
    ]
    assert CORPUS_WINDOW_LABEL in header
    for rendered in (
        'prefer_remote_free 2', 'stacked 1', 'cascade 2', 'head_failed 2',
        'p50 20.0', 'p90 28.0', 'merge_verify anchor_reason (n=4):', 'live_tip 1',
        'overlap-hour(s)', '% of overlap)',
        "unstacked share of classified overlap: ", "(the share task 11002's signal reads)",
    ):
        assert rendered in report, rendered


def test_main_policy_flag_prints_the_section_and_json_carries_it(capsys, policy_root):
    argv = ['--policy', '--project-root', str(policy_root), '--window', CORPUS_WINDOW]
    code, out, _ = _run(capsys, *argv)
    assert code == 0
    assert mlt.SECTION_TITLES['policy_signals'] in out

    _, raw, _ = _run(capsys, *argv, '--json')
    sections = json.loads(raw)['projects'][str(policy_root)]['sections']
    assert sections['policy_signals']['voided']['n_with_item_commit'] == 2


def test_main_policy_section_is_off_by_default(capsys, policy_root):
    _, out, _ = _run(
        capsys, '--project-root', str(policy_root), '--window', CORPUS_WINDOW,
    )
    assert 'lane policy signals' not in out


# ---------------------------------------------------------------------------
# Unstacked overlap (task 11002): of the time two verifies ran at once on
# different hosts, how much had the later one built on main or a stale base.
# ---------------------------------------------------------------------------


def _ov(task_id, runner, start, minutes, **facts) -> dict[str, Any]:
    """A merge_verify row on *runner* that started *start* minutes after 09:00."""
    end = start + minutes
    return {'timestamp': _ts(11, 9 + end // 60, end % 60), 'task_id': task_id,
            'data': {'runner': runner, 'passed': True,
                     'duration_ms': minutes * 60_000, **facts}}


def _oc(task_id, host, start, minutes) -> dict[str, Any]:
    """A merge_verify_cancelled row for a verify on *host* that ran from *start*."""
    end = start + minutes
    return {'timestamp': _ts(11, 9 + end // 60, end % 60), 'task_id': task_id,
            'data': {'cause': 'cascade', 'elapsed_ms': minutes * 60_000,
                     'fraction': None, 'host': host}}


def test_a_stacked_later_verify_is_not_unstacked():
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'laptop', 0, 60, base_relation='main', anchor_reason='no_tip'),
        _ov('B', 'local', 30, 60, base_relation='stacked', anchor_reason='live_tip'),
    ], [])
    assert overlap['overlap_hours'] == pytest.approx(0.5)
    assert overlap['unstacked_hours'] == pytest.approx(0.0)
    assert overlap['unstacked_share'] == pytest.approx(0.0)
    assert overlap['unstacked_hours_by_anchor_reason'] == {}


def test_an_unstacked_later_verify_lands_under_its_anchor_reason():
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'laptop', 0, 60, base_relation='main', anchor_reason='no_tip'),
        _ov('B', 'local', 30, 60, base_relation='main', anchor_reason='no_permit'),
    ], [])
    assert overlap['unstacked_hours'] == pytest.approx(0.5)
    assert overlap['unstacked_share'] == pytest.approx(1.0)
    assert overlap['unstacked_hours_by_anchor_reason'] == {'no_permit': pytest.approx(0.5)}


def test_a_stale_later_verify_is_unstacked_and_a_missing_reason_is_unknown():
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'laptop', 0, 60, base_relation='stacked'),
        _ov('B', 'local', 30, 60, base_relation='stale'),
    ], [])
    assert overlap['unstacked_hours_by_anchor_reason'] == {mlt.UNKNOWN: pytest.approx(0.5)}


def test_verifies_that_do_not_overlap_have_no_overlap():
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'laptop', 0, 30, base_relation='main'),
        _ov('B', 'local', 30, 30, base_relation='main'),
    ], [])
    assert overlap['overlap_hours'] == pytest.approx(0.0)
    assert overlap['unstacked_share'] is None


def test_verifies_on_the_same_runner_are_never_paired():
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'local', 0, 60, base_relation='main'),
        _ov('B', 'local', 30, 60, base_relation='main', anchor_reason='no_permit'),
    ], [])
    assert overlap['overlap_hours'] == pytest.approx(0.0)
    assert overlap['unstacked_hours'] == pytest.approx(0.0)


def test_a_three_way_overlap_counts_each_pair():
    """(A, B) overlap 50 min with B on main; (A, C) 40 min and (B, C) 50 min
    with C stacked, so 50 of 140 overlap-minutes are unstacked."""
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'local', 0, 60, base_relation='main', anchor_reason='no_tip'),
        _ov('B', 'laptop', 10, 60, base_relation='main', anchor_reason='no_permit'),
        _ov('C', 'laptop2', 20, 60, base_relation='stacked', anchor_reason='live_tip'),
    ], [])
    assert overlap['overlap_hours'] == pytest.approx(140 / 60)
    assert overlap['unstacked_hours'] == pytest.approx(50 / 60)
    assert overlap['unstacked_share'] == pytest.approx(50 / 140)
    assert overlap['unstacked_hours_by_anchor_reason'] == {'no_permit': pytest.approx(50 / 60)}


def test_a_cancelled_or_unrelated_later_verify_counts_as_unknown():
    """(A, C) overlap 30 min with C cancelled; (A, B) and (C, B) 15 min each
    with B carrying no base_relation."""
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'local', 0, 60, base_relation='main'),
        _ov('B', 'laptop2', 45, 30),
    ], [_oc('C', 'laptop', 30, 30)])
    assert overlap['overlap_hours'] == pytest.approx(1.0)
    assert overlap['unknown_hours'] == pytest.approx(1.0)
    assert overlap['unstacked_hours'] == pytest.approx(0.0)
    assert overlap['classified_hours'] == pytest.approx(0.0)
    assert overlap['unstacked_share'] is None


def test_the_unstacked_share_leaves_unknown_overlap_out_of_its_denominator():
    """(A, B) overlap 30 min with B on main; (A, C) and (B, C) 15 min each
    with C cancelled. A cancelled verify records no base, so its 30 minutes
    are unknown, not stacked: B's 30 minutes are all of the classified 30."""
    overlap = mlt.compute_unstacked_overlap([
        _ov('A', 'laptop', 0, 60, base_relation='main', anchor_reason='no_tip'),
        _ov('B', 'local', 30, 30, base_relation='main', anchor_reason='no_permit'),
    ], [_oc('C', 'laptop2', 45, 15)])
    assert overlap['overlap_hours'] == pytest.approx(1.0)
    assert overlap['unknown_hours'] == pytest.approx(0.5)
    assert overlap['unknown_share'] == pytest.approx(0.5)
    assert overlap['classified_hours'] == pytest.approx(0.5)
    assert overlap['unstacked_share'] == pytest.approx(1.0)


def test_policy_carries_the_unstacked_overlap_of_its_rows():
    verify, cancelled, _, _ = _policy_fixture()
    assert _policy_result()['unstacked_overlap'] == mlt.compute_unstacked_overlap(
        verify, cancelled,
    )
