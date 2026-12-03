"""Tests for orchestrator.hold_history — the module hold-duration predictor.

Task 3822 / plans/scheduler-dispatch-scoring-and-lock-layer-prd.md task ζ.

Every expected duration and median asserted here is hand-computed in
``_hold_history_fixtures`` from a fixed whole-second timeline; nothing is read
back out of the implementation under test.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime

import _hold_history_fixtures as F
import pytest
from df_pytest_child_env import workspace_child_env

from orchestrator.event_store import EventStore
from orchestrator.hold_history import HoldHistory, HoldSpan, iter_hold_spans, modules_of

pytestmark = pytest.mark.medium


def _offset(posix_seconds: float) -> float:
    """Seconds since ``BASE_TS`` — the scale every timestamp assertion uses.

    ``pytest.approx`` is RELATIVE by default (rel=1e-6), so comparing raw POSIX
    epoch values (~1.79e9) carries a ~1800s tolerance — wide enough to swallow
    every offset in this fixture, making such an assertion unable to fail for
    the difference it claims to detect.  Comparing offsets keeps the tolerance
    at the sub-millisecond scale where it belongs.
    """
    return posix_seconds - F.BASE_TS.timestamp()


def _by_key(spans) -> dict[tuple[str, str], HoldSpan]:
    """Index spans by (task_id, module) — unique for every trace used here.

    ``iter_hold_spans`` is a generator, so materialise before counting: a
    second pass over an exhausted iterator would silently see zero spans.
    """
    materialized = list(spans)
    indexed = {(s.task_id, s.module): s for s in materialized}
    assert len(indexed) == len(materialized), 'trace produced duplicate (task, module) keys'
    return indexed


# --- clean acquire -> release pairing -------------------------------------


def test_clean_pair_yields_one_span_with_the_hand_computed_duration():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.release(2, 60, 'T1', ['orchestrator/src']),
    ]

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 1
    span = spans[0]
    assert isinstance(span, HoldSpan)
    assert span.task_id == 'T1'
    assert span.module == 'orchestrator/src'
    assert span.duration == pytest.approx(60.0)
    assert span.truncated is False


def test_multi_module_acquire_yields_one_span_per_task_module_pair():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src', 'shared/src']),
        F.release(2, 90, 'T1', ['orchestrator/src', 'shared/src']),
    ]

    spans = _by_key(iter_hold_spans(rows))

    assert set(spans) == {('T1', 'orchestrator/src'), ('T1', 'shared/src')}
    for span in spans.values():
        assert span.duration == pytest.approx(90.0)
        assert span.truncated is False


def test_span_start_and_end_are_the_row_timestamps_in_posix_seconds():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.release(2, 60, 'T1', ['orchestrator/src']),
    ]

    span = list(iter_hold_spans(rows))[0]

    assert _offset(span.start) == pytest.approx(0.0, abs=1e-6)
    assert _offset(span.end) == pytest.approx(60.0)


# --- partial (plan_refinement) release ------------------------------------


def test_partial_release_closes_only_the_modules_it_names():
    """``release_subset`` names only the narrowed-away modules (scheduler.py:6954-6959).

    The task keeps holding everything else, so a partial release must NOT
    close the whole hold — shared/src runs on to its own later release.
    """
    rows = [
        F.acquire(3, 100, 'T2', ['orchestrator/src', 'shared/src']),
        F.release(4, 220, 'T2', ['orchestrator/src'], reason='plan_refinement'),
        F.release(5, 300, 'T2', ['shared/src']),
    ]

    spans = _by_key(iter_hold_spans(rows))

    assert spans[('T2', 'orchestrator/src')].duration == pytest.approx(120.0)  # 220 - 100
    # 300 - 100, NOT 220 - 100: the partial release left this module open.
    assert spans[('T2', 'shared/src')].duration == pytest.approx(200.0)
    assert all(not s.truncated for s in spans.values())


# --- orphan release --------------------------------------------------------


def test_orphan_release_yields_no_span():
    """PARKING_MODEL_REPORT.md:100 — "release ignored; span never opened"."""
    rows = [F.release(6, 350, 'T3', ['orchestrator/src'])]

    assert list(iter_hold_spans(rows)) == []


def test_orphan_release_does_not_disturb_a_concurrent_holder():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.release(6, 350, 'T3', ['orchestrator/src']),  # different task — orphan
        F.release(2, 400, 'T1', ['orchestrator/src']),
    ]

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 1
    assert spans[0].task_id == 'T1'
    assert spans[0].duration == pytest.approx(400.0)


def test_clean_prefix_of_the_canonical_trace():
    """Rows 1-6 of the canonical fixture: two clean holds, one partial, one orphan."""
    rows = F.build_trace()[:6]

    spans = _by_key(iter_hold_spans(rows))

    assert set(spans) == {
        ('T1', 'orchestrator/src'),
        ('T2', 'orchestrator/src'),
        ('T2', 'shared/src'),
    }
    assert spans[('T1', 'orchestrator/src')].duration == pytest.approx(60.0)
    assert spans[('T2', 'orchestrator/src')].duration == pytest.approx(120.0)
    assert spans[('T2', 'shared/src')].duration == pytest.approx(200.0)
    assert all(not s.truncated for s in spans.values())


# --- double acquire --------------------------------------------------------


def test_double_acquire_force_closes_the_previous_span_at_the_new_acquire():
    """PARKING_MODEL_REPORT.md:101 — "previous span force-closed at new acquire".

    Rows 7-9 of the canonical trace.  The first hold is real — it DID block
    other tasks from 400 to 580 — so it must be yielded, marked ``truncated``
    because its end was imposed rather than observed.
    """
    rows = F.build_trace()[6:9]

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 2, 'the force-closed span must be yielded, not discarded'
    first, second = spans
    assert (first.task_id, first.module) == ('T4', 'orchestrator/src')
    assert first.duration == pytest.approx(180.0)  # 580 - 400
    assert first.truncated is True
    assert second.duration == pytest.approx(120.0)  # 700 - 580, the reopened span
    assert second.truncated is False


def test_double_acquire_reopens_at_the_new_acquire_not_the_original():
    """The re-opened span must start at 580, so a later release measures 700-580.

    Keeping the ORIGINAL start would report 300s — silently double-counting the
    already-yielded 180s prefix.
    """
    rows = F.build_trace()[6:9]

    second = list(iter_hold_spans(rows))[1]

    assert _offset(second.start) == pytest.approx(580.0)
    assert _offset(second.start) != pytest.approx(400.0)  # NOT the original acquire
    assert _offset(second.end) == pytest.approx(700.0)


def test_double_acquire_closes_only_the_re_acquired_module():
    """A re-acquire naming one module must not disturb the task's other holds."""
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src', 'shared/src']),
        F.acquire(2, 50, 'T1', ['orchestrator/src']),          # DOUBLE on one module
        F.release(3, 200, 'T1', ['orchestrator/src', 'shared/src']),
    ]

    spans = list(iter_hold_spans(rows))

    by_module: dict[str, list] = {}
    for s in spans:
        by_module.setdefault(s.module, []).append(s)

    assert [s.duration for s in by_module['orchestrator/src']] == [
        pytest.approx(50.0),   # force-closed at the re-acquire
        pytest.approx(150.0),  # 200 - 50
    ]
    assert by_module['orchestrator/src'][0].truncated is True
    assert by_module['orchestrator/src'][1].truncated is False
    # shared/src was never re-acquired: one clean 200s span, start untouched.
    assert len(by_module['shared/src']) == 1
    assert by_module['shared/src'][0].duration == pytest.approx(200.0)
    assert by_module['shared/src'][0].truncated is False


# --- service_restart era boundary ------------------------------------------


def test_service_restart_closes_open_spans_and_yields_them_truncated():
    """PARKING_MODEL_REPORT.md:102 — "span closed at process death".

    The hold is NOT discarded: "the lock did block others until then", so the
    observed prefix is a real lower bound and must be counted, flagged
    ``truncated`` because the end was imposed by the boundary.
    """
    rows = F.build_trace()[9:11]  # acquire T5 @800, service_restart @1000

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 1
    span = spans[0]
    assert (span.task_id, span.module) == ('T5', 'fused-memory/src')
    assert span.duration == pytest.approx(200.0)  # 1000 - 800
    assert span.end == pytest.approx(F.BASE_TS.timestamp() + 1000.0)
    assert span.truncated is True


def test_service_restart_closes_every_open_span_not_just_one():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.acquire(2, 100, 'T2', ['shared/src', 'fused-memory/src']),
        F.service_restart(3, 500),
    ]

    spans = list(iter_hold_spans(rows))

    assert {(s.task_id, s.module) for s in spans} == {
        ('T1', 'orchestrator/src'),
        ('T2', 'shared/src'),
        ('T2', 'fused-memory/src'),
    }
    assert all(s.truncated for s in spans)
    assert all(s.end == pytest.approx(F.BASE_TS.timestamp() + 500.0) for s in spans)


def test_service_restart_task_id_is_a_trigger_not_a_holder():
    """The emit site stamps a *trigger* task id (service_restart.py:747-759).

    Treating it as a lock holder would open a phantom span keyed on a task that
    never acquired anything.  Only the boundary timestamp is load-bearing.
    """
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.service_restart(2, 300, task_id=F.SERVICE_RESTART_TRIGGER_TASK),
        F.release(3, 400, 'T1', ['orchestrator/src']),
    ]

    spans = list(iter_hold_spans(rows))

    assert [s.task_id for s in spans] == ['T1']
    assert F.SERVICE_RESTART_TRIGGER_TASK not in {s.task_id for s in spans}
    # The boundary already closed T1's span, so the later release is an orphan.
    assert spans[0].duration == pytest.approx(300.0)
    assert spans[0].truncated is True


def test_service_restart_with_nothing_open_yields_nothing():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.release(2, 60, 'T1', ['orchestrator/src']),
        F.service_restart(3, 900),
    ]

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 1
    assert spans[0].truncated is False  # closed cleanly before the boundary


# --- run_id transition era boundary ----------------------------------------


def test_run_id_transition_closes_open_spans_at_the_last_row_of_the_prior_run():
    """A run change is an era boundary too — ``service_restart`` alone is not enough.

    ``fetch_events_by_type_all_runs`` spans runs by construction, and
    ``service_restart`` has a single emit site scoped to a *backing service*
    (service_restart.py:747-759): an orchestrator crash or systemd restart
    emits no such row at all.  Rows 14-17 of the canonical trace: T7 acquires
    at 1300 and never releases in run-a, whose last row is at 1400.
    """
    rows = F.build_trace()[13:17]

    spans = list(iter_hold_spans(rows))

    by_key = {(s.task_id, s.module): s for s in spans}
    assert by_key[('T8', 'orchestrator/src')].duration == pytest.approx(40.0)
    assert by_key[('T8', 'orchestrator/src')].truncated is False

    stranded = by_key[('T7', 'shared/src')]
    assert stranded.duration == pytest.approx(100.0)  # 1400 - 1300
    assert stranded.end == pytest.approx(F.BASE_TS.timestamp() + 1400.0)
    assert stranded.truncated is True


def test_run_id_transition_closes_at_the_prior_run_not_at_the_new_row():
    """Closing at the NEW run's first row would invent the inter-run gap.

    1400 is the last instant the trace shows the lock still held; 1500 is the
    first instant of a different era.  Only the former is observed.

    Asserted on the OFFSET from ``BASE_TS``, never on the raw epoch value:
    ``pytest.approx`` is relative by default, so at epoch scale (~1.79e9) its
    tolerance is ~1800s and a 100s discrepancy would pass unnoticed.
    """
    rows = F.build_trace()[13:17]

    stranded = {(s.task_id, s.module): s for s in iter_hold_spans(rows)}[('T7', 'shared/src')]
    end_offset = stranded.end - F.BASE_TS.timestamp()

    assert end_offset == pytest.approx(1400.0)  # last row of run-a
    assert end_offset != pytest.approx(1500.0)  # NOT run-b's first row
    assert stranded.duration == pytest.approx(100.0)


def test_run_transition_does_not_wait_for_a_later_service_restart():
    """The D11 infinite-hold failure, directly.

    Without the run-transition boundary the stranded span would stay open until
    the next ``service_restart`` — here two runs and three days later — and
    report a ~259200s hold that never happened.
    """
    three_days = 3 * 24 * 3600
    rows = [
        F.acquire(1, 0, 'T1', ['shared/src']),                       # run-a, never released
        F.release(2, 60, 'T2', ['orchestrator/src']),                # orphan; last run-a row
        F.acquire(3, three_days, 'T3', ['orchestrator/src'], run_id='run-b'),
        F.service_restart(4, three_days + 100, run_id='run-b'),
    ]

    spans = list(iter_hold_spans(rows))

    stranded = {(s.task_id, s.module): s for s in spans}[('T1', 'shared/src')]
    assert stranded.duration == pytest.approx(60.0)  # NOT three_days + 100
    assert stranded.duration < three_days
    assert stranded.truncated is True


def test_rows_within_one_run_are_not_a_boundary():
    """Only a CHANGE of run_id is a boundary; a long quiet stretch is not."""
    rows = [
        F.acquire(1, 0, 'T1', ['shared/src']),
        F.acquire(2, 100, 'T2', ['orchestrator/src']),
        F.release(3, 200, 'T2', ['orchestrator/src']),
        F.release(4, 5000, 'T1', ['shared/src']),
    ]

    spans = _by_key(iter_hold_spans(rows))

    assert spans[('T1', 'shared/src')].duration == pytest.approx(5000.0)
    assert all(not s.truncated for s in spans.values())


# --- end of stream ---------------------------------------------------------


def test_span_open_at_end_of_stream_is_dropped():
    """No observed end at all — closing it at "now" would fabricate a duration.

    Distinct from a truncated span, whose end was observed-but-imposed.  This is
    the same refuse-rather-than-fabricate rule the min_samples gate enforces,
    applied at the span layer.
    """
    rows = [F.acquire(1, 0, 'T1', ['orchestrator/src'])]

    assert list(iter_hold_spans(rows)) == []


def test_end_of_stream_drop_leaves_earlier_spans_untouched():
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        F.release(2, 60, 'T1', ['orchestrator/src']),
        F.acquire(3, 100, 'T2', ['shared/src']),  # open at EOS
    ]

    spans = list(iter_hold_spans(rows))

    assert [(s.task_id, s.module) for s in spans] == [('T1', 'orchestrator/src')]


# --- the whole canonical trace, end to end ---------------------------------


def test_canonical_trace_reproduces_the_hand_computed_samples():
    """The full 21-row oracle: every residue class at once.

    Expectations come from ``_hold_history_fixtures``' hand-computed timeline,
    never read back out of the implementation.
    """
    spans = list(iter_hold_spans(F.build_trace()))

    assert len(spans) == F.EXPECTED_SPAN_COUNT

    by_module: dict[str, list[float]] = {}
    for s in spans:
        by_module.setdefault(s.module, []).append(s.duration)

    assert by_module.keys() == F.EXPECTED_SAMPLES.keys()
    for module, expected in F.EXPECTED_SAMPLES.items():
        assert by_module[module] == pytest.approx(expected), module

    assert {(s.task_id, s.module) for s in spans if s.truncated} == F.EXPECTED_TRUNCATED_SPANS


def test_canonical_trace_omits_the_orphan_and_the_end_of_stream_holder():
    spans = list(iter_hold_spans(F.build_trace()))

    holders = {s.task_id for s in spans}
    assert 'T3' not in holders, 'orphan release must not produce a span'
    assert 'T10' not in holders, 'span open at end of stream must be dropped'
    assert F.SERVICE_RESTART_TRIGGER_TASK not in holders


# ===========================================================================
# HoldHistory — the rolling per-module window and its pooled median
# ===========================================================================
#
# Every history built below carries at least three pooled samples, so these
# assertions stay green once the ``min_samples`` refusal gate lands (step-10).
# The refusal contract itself is asserted separately, not here.


def _history_of(durations: dict[str, list[float]], **kwargs) -> HoldHistory:
    """A :class:`HoldHistory` fed *durations* per module, in the order given."""
    history = HoldHistory(**kwargs)
    for module, values in durations.items():
        for value in values:
            history.record(module, value)
    return history


# --- record_span -----------------------------------------------------------


def test_record_span_files_the_span_under_its_own_module():
    history = HoldHistory(window=10, min_samples=3)

    for start, end in ((0.0, 60.0), (100.0, 220.0), (400.0, 580.0)):
        history.record_span(HoldSpan('T1', 'orchestrator/src', start, end))

    # [60, 120, 180] -> median 120.0
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(120.0)
    assert history.sample_count(['orchestrator/src']) == 3


def test_record_span_counts_a_truncated_span():
    """PARKING_MODEL_REPORT.md:102 — "the lock did block others until then".

    A truncated span's end was IMPOSED, not fabricated, so its duration is a
    real lower bound on a real hold.  Dropping it would bias the window toward
    the short, tidy holds — exactly the ones least worth predicting.
    """
    history = HoldHistory(window=10, min_samples=3)

    history.record_span(HoldSpan('T1', 'shared/src', 0.0, 10.0))
    history.record_span(HoldSpan('T2', 'shared/src', 0.0, 20.0))
    history.record_span(HoldSpan('T3', 'shared/src', 0.0, 900.0, truncated=True))

    assert history.sample_count(['shared/src']) == 3
    # [10, 20, 900] -> median 20.0.  Were the truncated span dropped, only two
    # samples would remain and this would not be 20.0 at all.
    assert history.predicted_hold(['shared/src']) == pytest.approx(20.0)


def test_record_span_ignores_the_holding_task_identity():
    """The window is per-MODULE: who held it is not part of the key."""
    history = HoldHistory(window=10, min_samples=3)

    history.record_span(HoldSpan('T1', 'shared/src', 0.0, 10.0))
    history.record_span(HoldSpan('T2', 'shared/src', 0.0, 30.0))
    history.record_span(HoldSpan('T3', 'shared/src', 0.0, 50.0))

    assert history.sample_count(['shared/src']) == 3
    assert history.predicted_hold(['shared/src']) == pytest.approx(30.0)


# --- pooling across the modules named --------------------------------------


def test_predicted_hold_pools_every_sample_from_every_module_named():
    """Pooled median — NOT a median of per-module medians, nor the first module's.

    The sample counts are deliberately lopsided (5 vs 3) so the three candidate
    answers separate: pooled median 10.0, median-of-medians 55.0, first-module
    median 10.0 but second-module median 100.0.  Only pooling gives 10.0 while
    ALSO giving 100.0 for ['slow/src'] alone.
    """
    history = _history_of(
        {'fast/src': [10.0] * 5, 'slow/src': [100.0] * 3},
        window=10,
        min_samples=3,
    )

    assert history.predicted_hold(['fast/src']) == pytest.approx(10.0)
    assert history.predicted_hold(['slow/src']) == pytest.approx(100.0)

    # pooled n=8: [10,10,10,10,10,100,100,100] -> (10+10)/2 = 10.0
    pooled = history.predicted_hold(['fast/src', 'slow/src'])
    assert pooled == pytest.approx(10.0)
    assert pooled != pytest.approx(55.0), 'median-of-medians, not a pooled median'
    assert history.sample_count(['fast/src', 'slow/src']) == 8


def test_predicted_hold_is_order_independent_across_the_modules_named():
    history = _history_of({'fast/src': [10.0] * 5, 'slow/src': [100.0] * 3})

    assert history.predicted_hold(['slow/src', 'fast/src']) == pytest.approx(
        history.predicted_hold(['fast/src', 'slow/src'])
    )


def test_predicted_hold_matches_the_canonical_traces_hand_computed_medians():
    """End-to-end against the fixture oracle: spans in, hand-computed medians out."""
    history = HoldHistory(window=10, min_samples=3)
    for span in iter_hold_spans(F.build_trace()):
        history.record_span(span)

    for module, expected in F.EXPECTED_MEDIANS.items():
        assert history.predicted_hold([module]) == pytest.approx(expected), module

    assert history.predicted_hold(list(F.EXPECTED_MEDIANS)) == pytest.approx(
        F.EXPECTED_POOLED_MEDIAN
    )
    assert history.sample_count(list(F.EXPECTED_MEDIANS)) == F.EXPECTED_SPAN_COUNT


# --- the rolling window is real --------------------------------------------


#: 15 durations: five long ones, then ten short ones.
#: - last 10 -> [10..100], median (50+60)/2 = 55.0
#: - all 15  -> median is the 8th of the sorted 15 = 80.0
_FIFTEEN = [1000.0] * 5 + [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]


def test_window_keeps_only_the_last_ten_samples():
    """N=10 must be a real eviction, not a slice taken at read time.

    55.0 (last ten) and 80.0 (all fifteen) are far apart precisely so this
    cannot pass by accident.
    """
    history = _history_of({'churn/src': _FIFTEEN}, window=10, min_samples=3)

    assert history.sample_count(['churn/src']) == 10
    assert history.predicted_hold(['churn/src']) == pytest.approx(55.0)
    assert history.predicted_hold(['churn/src']) != pytest.approx(80.0), 'window not enforced'


def test_default_window_is_also_ten():
    """The stock constructor must be bounded too — an unbounded default would
    make the predictor answer from holds that stopped being representative
    months ago (PARKING_MODEL_REPORT.md:116-126 measures the last-10 median)."""
    history = _history_of({'churn/src': _FIFTEEN})

    assert history.sample_count(['churn/src']) == 10
    assert history.predicted_hold(['churn/src']) == pytest.approx(55.0)


def test_each_module_gets_its_own_window():
    """Overflow on one module must not evict another's samples."""
    history = _history_of(
        {'churn/src': _FIFTEEN, 'quiet/src': [7.0, 8.0, 9.0]},
        window=10,
        min_samples=3,
    )

    assert history.sample_count(['churn/src']) == 10
    assert history.sample_count(['quiet/src']) == 3
    assert history.sample_count(['churn/src', 'quiet/src']) == 13
    assert history.predicted_hold(['quiet/src']) == pytest.approx(8.0)


def test_window_size_is_configurable():
    history = _history_of({'churn/src': _FIFTEEN}, window=3, min_samples=3)

    assert history.sample_count(['churn/src']) == 3
    # last three: [80, 90, 100] -> 90.0
    assert history.predicted_hold(['churn/src']) == pytest.approx(90.0)


# --- the refusal contract --------------------------------------------------
#
# PRD :459-461 — "An empty history must refuse, not admit — a predicate that
# accepts the empty case certifies structure, not capability."  These are the
# assertions that fail if the predictor ever learns to fabricate a default.


def _assert_refuses(history: HoldHistory, modules: list[str], why: str) -> None:
    """``predicted_hold`` must return None — not 0.0, not any other float."""
    result = history.predicted_hold(modules)
    assert result is None, f'{why}: expected a refusal, got {result!r}'
    assert not isinstance(result, (int, float)), (
        f'{why}: a fabricated number is worse than no answer — 0.0 reads as '
        f'"instant hold" to every caller'
    )


def test_empty_history_refuses():
    _assert_refuses(HoldHistory(), ['orchestrator/src'], 'empty history')


def test_module_never_seen_refuses():
    history = _history_of({'orchestrator/src': [10.0, 20.0, 30.0]})

    _assert_refuses(history, ['never/seen'], 'unknown module')


def test_empty_module_list_refuses():
    history = _history_of({'orchestrator/src': [10.0, 20.0, 30.0]})

    _assert_refuses(history, [], 'no modules named')


@pytest.mark.parametrize('n_samples', [1, 2])
def test_below_min_samples_refuses(n_samples: int):
    """One or two holds are an anecdote, not a distribution."""
    history = _history_of({'orchestrator/src': [10.0] * n_samples}, min_samples=3)

    assert history.sample_count(['orchestrator/src']) == n_samples
    _assert_refuses(history, ['orchestrator/src'], f'{n_samples} sample(s)')


def test_exactly_min_samples_admits():
    """The floor is inclusive — at exactly 3 the predictor answers.

    Paired with the refusal above, this is what makes the gate a real
    threshold rather than a blanket "never answer".
    """
    history = _history_of({'orchestrator/src': [10.0, 20.0, 30.0]}, min_samples=3)

    assert history.sample_count(['orchestrator/src']) == 3
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(20.0)


def test_refusal_is_driven_by_the_pooled_count_not_the_per_module_count():
    """The gate counts what the prediction is actually made from.

    Three modules with one sample each pool to 3 and admit; two pool to 2 and
    refuse.  A per-module gate would refuse both — and a gate that ignored
    counts entirely would admit both.
    """
    three = _history_of({'a/src': [10.0], 'b/src': [20.0], 'c/src': [30.0]}, min_samples=3)
    assert three.sample_count(['a/src', 'b/src', 'c/src']) == 3
    assert three.predicted_hold(['a/src', 'b/src', 'c/src']) == pytest.approx(20.0)

    two = _history_of({'a/src': [10.0], 'b/src': [20.0]}, min_samples=3)
    assert two.sample_count(['a/src', 'b/src']) == 2
    _assert_refuses(two, ['a/src', 'b/src'], 'two modules, one sample each')


def test_refusing_for_one_module_does_not_refuse_for_a_well_evidenced_one():
    history = _history_of(
        {'thin/src': [10.0], 'thick/src': [10.0, 20.0, 30.0, 40.0]},
        min_samples=3,
    )

    _assert_refuses(history, ['thin/src'], 'thin module alone')
    assert history.predicted_hold(['thick/src']) == pytest.approx(25.0)


def test_min_samples_is_configurable_and_not_read_from_config():
    """``min_samples`` is a constructor parameter with default 3.

    Task η owns the ``backfill_min_samples`` config leaf; this module must not
    reach for it, or ζ would not stand alone.
    """
    strict = _history_of({'orchestrator/src': [10.0, 20.0, 30.0]}, min_samples=4)
    _assert_refuses(strict, ['orchestrator/src'], 'min_samples=4 with 3 samples')

    lax = _history_of({'orchestrator/src': [10.0]}, min_samples=1)
    assert lax.predicted_hold(['orchestrator/src']) == pytest.approx(10.0)


def test_default_min_samples_is_three():
    """The stock constructor refuses at 2 and admits at 3 — no config needed."""
    assert HoldHistory().predicted_hold(['m/src']) is None

    two = _history_of({'m/src': [10.0, 20.0]})
    _assert_refuses(two, ['m/src'], 'default min_samples, 2 samples')

    three = _history_of({'m/src': [10.0, 20.0, 30.0]})
    assert three.predicted_hold(['m/src']) == pytest.approx(20.0)


def test_min_samples_may_be_a_provider_resolved_at_read_time():
    """A callable floor is re-resolved on EVERY ``predicted_hold`` call.

    Task 3823 review fix 1.  ``backfill_min_samples`` is declared green-tier
    hot-reloadable, but its only consumer builds the predictor once at
    Scheduler construction — a floor captured by value there is frozen for the
    process era, so an operator's reload lands in ``applied`` and changes
    nothing.  Accepting a zero-argument provider lets the owner of a
    reloadable leaf keep the floor live WITHOUT this module ever learning what
    a config object is.

    Resolution must happen at READ time, not once at construction: the whole
    point is that the same ``HoldHistory`` instance answers differently after
    the value behind the provider moves.
    """
    floor = {'value': 4}
    history = _history_of(
        {'orchestrator/src': [10.0, 20.0, 30.0]},
        min_samples=lambda: floor['value'],
    )

    _assert_refuses(history, ['orchestrator/src'], 'provider floor 4, 3 samples')
    assert history.min_samples == 4

    # Loosen — the operator scenario that made the finding: the SAME instance,
    # no reconstruction, must now answer.
    floor['value'] = 3
    assert history.min_samples == 3
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(20.0)

    # Tighten — the direction that matters for safety: a floor raised past the
    # evidence must start refusing again, immediately.
    floor['value'] = 10
    assert history.min_samples == 10
    _assert_refuses(history, ['orchestrator/src'], 'provider floor raised to 10')


def test_a_non_numeric_min_samples_literal_still_fails_at_construction():
    """Widening to accept a provider must not make a bad literal quiet.

    ``int('later')`` raises today; the provider branch must be selected on
    ``callable(...)`` alone, so every non-callable keeps the eager coercion and
    its loud failure at the construction site rather than surfacing as a
    confusing comparison error inside ``predicted_hold``.
    """
    with pytest.raises((TypeError, ValueError)):
        HoldHistory(min_samples='later')  # type: ignore[arg-type]


def test_the_module_still_stands_alone_without_config():
    """Importing ζ must not drag in ``orchestrator.config``.

    The provider is a bare ``Callable[[], int]`` precisely so this stays true:
    the alternative — taking the config object — would trade ζ's stand-alone
    property (hold_history.py:591-593) for the same liveness.  Checked against
    the real import graph in a fresh interpreter rather than by reading the
    source, so an indirect import through a new dependency is caught too.
    """
    import subprocess
    import sys

    probe = subprocess.run(
        [
            sys.executable,
            '-c',
            'import sys, orchestrator.hold_history; '
            'print("orchestrator.config" in sys.modules)',
        ],
        capture_output=True,
        text=True,
        env=workspace_child_env(),
    )

    assert probe.returncode == 0, f'probe failed to import ζ at all: {probe.stderr}'
    assert probe.stdout.strip() == 'False', (
        'orchestrator.hold_history now pulls in orchestrator.config — ζ was '
        'meant to stand alone and take a bare callable instead'
    )


def test_zero_length_holds_still_count_as_samples():
    """A 0.0 sample is an OBSERVATION; a 0.0 *prediction* from no samples is a
    fabrication.  The gate must not conflate them — three instant holds are
    real evidence that this module's holds are instant."""
    history = _history_of({'fast/src': [0.0, 0.0, 0.0]}, min_samples=3)

    assert history.sample_count(['fast/src']) == 3
    assert history.predicted_hold(['fast/src']) == pytest.approx(0.0)


def test_module_match_is_exact_not_prefix():
    """Modules are depth-coarsened path prefixes already (``_get_modules``).

    Matching 'orchestrator/src' against 'orchestrator/src/orchestrator' here
    would pool holds from a key the lock layer treats as different.
    """
    history = _history_of(
        {'orchestrator/src': [10.0, 20.0, 30.0], 'orchestrator/tests': [900.0] * 3},
    )

    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(20.0)
    assert history.sample_count(['orchestrator/src']) == 3
    assert history.sample_count(['orchestrator']) == 0


# ===========================================================================
# seed_from_event_store — the durable seed off a REAL EventStore
# ===========================================================================


@pytest.fixture
def seeded_store(tmp_path) -> EventStore:
    """A real ``EventStore`` sqlite file carrying the canonical 21-row trace.

    A real store, not a stub: the seed's whole job is to survive what
    ``fetch_events_by_type_all_runs`` actually returns — three separate
    per-type result sets, JSON-decoded ``data``, rows spanning two ``run_id``
    values.  ``_RecordingEventStore`` implements only ``emit()`` and has no
    fetch API at all, so it cannot exercise any of that.
    """
    store = EventStore(tmp_path / 'runs.db', F.RUN_A)
    written = F.write_trace(store)
    assert written == len(F.build_trace())
    return store


def test_seed_reproduces_the_hand_computed_medians(seeded_store):
    """The PRD's headline signal, end to end: sqlite rows in, module medians out.

    The expectations are the literals hand-computed in ``_hold_history_fixtures``
    from a fixed whole-second timeline — never read back out of the code here.
    """
    history = HoldHistory()

    recorded = history.seed_from_event_store(seeded_store)

    assert recorded == F.EXPECTED_SPAN_COUNT
    for module, expected in F.EXPECTED_MEDIANS.items():
        assert history.predicted_hold([module]) == pytest.approx(expected), module
    assert history.predicted_hold(list(F.EXPECTED_MEDIANS)) == pytest.approx(
        F.EXPECTED_POOLED_MEDIAN
    )


def test_seed_carries_the_per_module_samples_not_just_the_medians(seeded_store):
    history = HoldHistory()

    history.seed_from_event_store(seeded_store)

    for module, samples in F.EXPECTED_SAMPLES.items():
        assert history.sample_count([module]) == len(samples), module


def test_seed_merges_the_three_event_types_in_row_id_order(seeded_store):
    """Each type is fetched SEPARATELY — the merge must restore one stream.

    Concatenating the per-type lists would put every release after every
    acquire, so T4's 400->580 double-acquire and the T5 service_restart
    boundary would both resolve against the wrong neighbours.  The
    give-away is the truncated set: it is exactly the three spans whose end
    was imposed, and no ordering other than by row ``id`` produces it.
    """
    history = HoldHistory()

    history.seed_from_event_store(seeded_store)

    # orchestrator/src's five samples in close order — [60, 120, 180, 120, 40].
    # Any per-type concatenation reorders or loses these.
    assert history.sample_count(['orchestrator/src']) == 5
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(120.0)
    # 200 is T5's service_restart-truncated hold; it only measures 200 if the
    # restart row was interleaved between the acquire at 800 and the rows after.
    assert history.predicted_hold(['fused-memory/src']) == pytest.approx(200.0)


def test_seed_drops_the_orphan_and_the_end_of_stream_holder(seeded_store):
    """The residue classes must survive the round trip through sqlite."""
    history = HoldHistory()

    history.seed_from_event_store(seeded_store)

    # T3's orphan release and T10's never-released acquire contribute nothing:
    # 11 spans, not 12 or 13.
    assert history.sample_count(list(F.EXPECTED_SAMPLES)) == F.EXPECTED_SPAN_COUNT


def test_seeding_twice_does_not_double_count(seeded_store):
    """Seed-once. A second call must be a no-op, returning 0.

    ``finish_startup`` is not guaranteed to run exactly once across a
    reconfigure, and a double seed would halve every module's effective window
    while leaving the medians looking plausible — a silent corruption.
    """
    history = HoldHistory()

    first = history.seed_from_event_store(seeded_store)
    second = history.seed_from_event_store(seeded_store)

    assert first == F.EXPECTED_SPAN_COUNT
    assert second == 0, 'second seed must be a no-op'
    assert history.sample_count(list(F.EXPECTED_SAMPLES)) == F.EXPECTED_SPAN_COUNT
    for module, expected in F.EXPECTED_MEDIANS.items():
        assert history.predicted_hold([module]) == pytest.approx(expected), module


def test_seed_is_fail_soft_when_the_store_raises():
    """A broken store must not take the scheduler down with it.

    The seed runs inside ``finish_startup``; propagating here would turn an
    unreadable history — a degradation the refusal contract already handles —
    into a failure to start at all.
    """
    class _ExplodingStore:
        def fetch_events_by_type_all_runs(self, event_type, *, task_id=None):
            raise sqlite3.OperationalError('database is locked')

    history = HoldHistory()

    # Duck-typed double: the seed only ever calls fetch_events_by_type_all_runs,
    # but the parameter is annotated with the concrete store the Scheduler holds.
    assert history.seed_from_event_store(_ExplodingStore()) == 0  # type: ignore[arg-type]
    assert history.sample_count(['orchestrator/src']) == 0
    assert history.predicted_hold(['orchestrator/src']) is None


def test_seed_of_an_empty_store_records_nothing_and_still_refuses(tmp_path):
    """A fresh deployment has no history; it must refuse, not seed a default."""
    history = HoldHistory()

    assert history.seed_from_event_store(EventStore(tmp_path / 'empty.db', 'run-x')) == 0
    assert history.predicted_hold(['orchestrator/src']) is None


def test_seed_respects_the_window(seeded_store):
    """The seed feeds the same bounded windows the live path does."""
    history = HoldHistory(window=2, min_samples=1)

    history.seed_from_event_store(seeded_store)

    assert history.sample_count(['orchestrator/src']) == 2
    # last two of [60, 120, 180, 120, 40] -> [120, 40] -> median 80.0
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(80.0)


# ===========================================================================
# The in-process feed — observe_acquired / observe_released
# ===========================================================================


#
# The scheduler feeds holds as they happen; the seed feeds the ones that
# already happened.  Both must mean the same thing by "a hold", so the
# equivalence test below replays one trace through both paths (INV-5).


def _at(offset_secs: float) -> float:
    """POSIX seconds ``offset_secs`` after the fixture's ``BASE_TS``."""
    return F.BASE_TS.timestamp() + offset_secs


def _replay_live(history: HoldHistory, rows: list[dict]) -> None:
    """Feed *rows* through the LIVE ``observe_*`` path, as the scheduler would."""
    for r in rows:
        at = datetime.fromisoformat(r['timestamp']).timestamp()
        modules = list(r['data'].get('modules') or [])
        if r['event_type'] == 'lock_acquired':
            history.observe_acquired(r['task_id'], modules, at=at)
        elif r['event_type'] == 'lock_released':
            history.observe_released(r['task_id'], modules, at=at)


def test_observe_pair_records_one_sample_per_module():
    history = HoldHistory(min_samples=1)

    history.observe_acquired('T1', ['orchestrator/src', 'shared/src'], at=_at(0))
    history.observe_released('T1', ['orchestrator/src', 'shared/src'], at=_at(90))

    assert history.sample_count(['orchestrator/src']) == 1
    assert history.sample_count(['shared/src']) == 1
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(90.0)


def test_observe_released_for_a_module_never_acquired_records_nothing():
    """ORPHAN-RELEASE, live.  Same rule as the seed path."""
    history = HoldHistory(min_samples=1)

    history.observe_released('T3', ['orchestrator/src'], at=_at(350))

    assert history.sample_count(['orchestrator/src']) == 0
    assert history.predicted_hold(['orchestrator/src']) is None


def test_observe_partial_release_leaves_the_unnamed_modules_open():
    """``release_subset`` names only the narrowed-away modules."""
    history = HoldHistory(min_samples=1)

    history.observe_acquired('T2', ['orchestrator/src', 'shared/src'], at=_at(100))
    history.observe_released('T2', ['orchestrator/src'], at=_at(220))
    history.observe_released('T2', ['shared/src'], at=_at(300))

    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(120.0)
    assert history.predicted_hold(['shared/src']) == pytest.approx(200.0)


def test_double_observe_acquired_force_closes_and_records():
    """DOUBLE-ACQUIRE, live: the first hold really did block others."""
    history = HoldHistory(min_samples=1)

    history.observe_acquired('T4', ['orchestrator/src'], at=_at(400))
    history.observe_acquired('T4', ['orchestrator/src'], at=_at(580))
    history.observe_released('T4', ['orchestrator/src'], at=_at(700))

    # [180, 120] — the force-closed prefix AND the re-opened span, and the
    # second measures 700-580, not 700-400 (which would re-count the prefix).
    assert history.sample_count(['orchestrator/src']) == 2
    assert history.predicted_hold(['orchestrator/src']) == pytest.approx(150.0)


def test_live_feed_and_seed_path_agree_on_the_same_trace():
    """INV-5: one set of pairing rules, two feeds.

    Rows 1-9 of the canonical trace are a single run with no era boundary, so
    the live path has nothing to derive that the seed path does not — any
    divergence here is the two implementations drifting apart.
    """
    rows = F.build_trace()[:9]

    live = HoldHistory(min_samples=1)
    _replay_live(live, rows)

    seeded = HoldHistory(min_samples=1)
    for span in iter_hold_spans(rows):
        seeded.record_span(span)

    for module in ('orchestrator/src', 'shared/src'):
        assert live.sample_count([module]) == seeded.sample_count([module]), module
        assert live.predicted_hold([module]) == pytest.approx(
            seeded.predicted_hold([module])
        ), module


def test_live_observation_extends_a_seeded_history(seeded_store):
    """The feed CONTINUES from the seed — it does not start over.

    A fresh window after every restart is the amnesia the durable seed exists
    to prevent; a seed the live feed then ignores is the same bug wearing a
    different hat.
    """
    history = HoldHistory()
    history.seed_from_event_store(seeded_store)
    before = history.sample_count(['shared/src'])

    history.observe_acquired('T99', ['shared/src'], at=_at(9000))
    history.observe_released('T99', ['shared/src'], at=_at(9080))

    assert history.sample_count(['shared/src']) == before + 1
    # [200, 100, 60, 80] -> sorted [60, 80, 100, 200] -> (80+100)/2 = 90.0
    assert history.predicted_hold(['shared/src']) == pytest.approx(90.0)


# --- predicted_remaining ---------------------------------------------------


def _holding(module: str, samples: list[float], *, task_id: str = 'T1', since: float = 0.0):
    """A history with *samples* on *module* and *task_id* currently holding it."""
    history = _history_of({module: samples}, min_samples=3)
    history.observe_acquired(task_id, [module], at=_at(since))
    return history


def test_predicted_remaining_is_the_prediction_minus_the_elapsed_hold():
    history = _holding('orchestrator/src', [100.0, 200.0, 300.0], since=0.0)

    # predicted_hold = 200.0; elapsed = 50 -> 150 remaining.
    assert history.predicted_remaining('T1', now=_at(50)) == pytest.approx(150.0)


def test_predicted_remaining_floors_at_zero_for_an_overdue_holder():
    """Exactly 0.0 — a float, not None, and never negative.

    None means "no prediction"; 0.0 means "predicted to finish already, and
    hasn't".  Collapsing an overdue holder into None would erase the one case a
    caller most needs to distinguish, and a negative number would read as time
    credit that does not exist.
    """
    history = _holding('orchestrator/src', [100.0, 200.0, 300.0], since=0.0)

    remaining = history.predicted_remaining('T1', now=_at(5000))

    assert remaining == pytest.approx(0.0)
    assert remaining is not None
    assert remaining >= 0.0


def test_predicted_remaining_refuses_when_the_task_holds_nothing():
    history = _history_of({'orchestrator/src': [100.0, 200.0, 300.0]}, min_samples=3)

    assert history.predicted_remaining('T1', now=_at(50)) is None


def test_predicted_remaining_refuses_after_the_hold_is_released():
    history = _holding('orchestrator/src', [100.0, 200.0, 300.0], since=0.0)

    history.observe_released('T1', ['orchestrator/src'], at=_at(10))

    assert history.predicted_remaining('T1', now=_at(50)) is None


def test_predicted_remaining_refuses_when_the_modules_cannot_be_predicted():
    """The refusal composes: no prediction for the modules, none for the remainder."""
    history = HoldHistory(min_samples=3)
    history.record('thin/src', 100.0)  # one sample — below the floor
    history.observe_acquired('T1', ['thin/src'], at=_at(0))

    assert history.predicted_hold(['thin/src']) is None
    assert history.predicted_remaining('T1', now=_at(10)) is None


def test_predicted_remaining_measures_from_the_earliest_open_hold():
    """A task holding several modules has been blocking since its FIRST acquire.

    Measuring from the latest would under-count the elapsed hold and over-state
    how much time is left — the optimistic direction, which is the one that
    hurts: it keeps a waiting task waiting.
    """
    history = _history_of({'a/src': [200.0] * 3, 'b/src': [200.0] * 3}, min_samples=3)
    history.observe_acquired('T1', ['a/src'], at=_at(0))
    history.observe_acquired('T1', ['b/src'], at=_at(100))

    # predicted_hold(['a/src','b/src']) = 200.0; elapsed from 0, not from 100.
    assert history.predicted_remaining('T1', now=_at(150)) == pytest.approx(50.0)


def test_predicted_remaining_pools_only_the_modules_actually_held():
    history = _history_of(
        {'held/src': [100.0, 100.0, 100.0], 'idle/src': [9000.0] * 3},
        min_samples=3,
    )
    history.observe_acquired('T1', ['held/src'], at=_at(0))

    assert history.predicted_remaining('T1', now=_at(40)) == pytest.approx(60.0)


def test_predicted_remaining_is_scoped_to_the_asking_task():
    history = _history_of({'orchestrator/src': [100.0, 200.0, 300.0]}, min_samples=3)
    history.observe_acquired('T1', ['orchestrator/src'], at=_at(0))

    assert history.predicted_remaining('T1', now=_at(50)) == pytest.approx(150.0)
    assert history.predicted_remaining('T2', now=_at(50)) is None


# ===========================================================================
# Defensive branches — the ones whose rationale is in a docstring
# ===========================================================================
#
# Each branch below exists to keep bad data out of the window rather than to
# implement a feature, so none of them is reachable from the canonical trace.
# Left untested, a regression that made one of them swallow REAL data (say
# ``modules_of`` returning [] for a well-formed payload) would pass the whole
# suite — the failure is silent by construction, which is exactly why it needs
# a direct test rather than incidental coverage.


def test_duration_clamps_a_span_that_ends_before_it_starts():
    """A clock step (NTP correction, VM resume) can put a release before its
    acquire.  ``start``/``end`` stay faithful to the rows they came from; the
    clamp is what stops a NEGATIVE sample — time credit that never existed —
    from entering the window and dragging the median below zero."""
    span = HoldSpan('T1', 'orchestrator/src', 100.0, 40.0)

    assert span.duration == 0.0
    assert (span.start, span.end) == (100.0, 40.0), 'the raw row values must survive'


def test_unparseable_timestamp_drops_only_its_own_row():
    """A malformed ``timestamp`` costs its own row and nothing else.

    The alternative — letting it through as 0.0, or aborting the replay — would
    either file a hold of epoch length or throw away every span after it.
    """
    rows = [
        F.acquire(1, 0, 'T1', ['orchestrator/src']),
        dict(F.acquire(2, 10, 'T2', ['shared/src']), timestamp='not-a-date'),
        F.release(3, 60, 'T1', ['orchestrator/src']),
        F.release(4, 90, 'T2', ['shared/src']),
    ]

    spans = _by_key(iter_hold_spans(rows))

    # T1's span is untouched by its malformed neighbour.
    assert spans[('T1', 'orchestrator/src')].duration == pytest.approx(60.0)
    # T2's acquire never happened, so its release is an orphan — no span at all.
    assert ('T2', 'shared/src') not in spans


def test_a_missing_timestamp_column_drops_the_row_too():
    rows = [
        dict(F.acquire(1, 0, 'T1', ['orchestrator/src']), timestamp=None),
        F.release(2, 60, 'T1', ['orchestrator/src']),
    ]

    assert list(iter_hold_spans(rows)) == []


@pytest.mark.parametrize(
    'data',
    [
        pytest.param(None, id='data-is-None'),
        pytest.param('orchestrator/src', id='data-is-a-string'),
        pytest.param({'modules': None}, id='modules-is-None'),
        pytest.param({'modules': 42}, id='modules-is-not-a-list'),
        pytest.param({}, id='no-modules-key'),
    ],
)
def test_a_lock_row_with_an_unusable_payload_opens_nothing(data):
    """No modules means no span — never a phantom key like '' or 'None'."""
    rows = [
        dict(F.row(1, 0, 'lock_acquired', task_id='T1'), data=data),
        F.release(2, 60, 'T1', ['orchestrator/src']),
    ]

    assert list(iter_hold_spans(rows)) == []


def test_a_bare_string_modules_payload_is_read_as_one_module():
    """It is coerced, not dropped: a string is unambiguous about which single
    module it names, so discarding it would throw away a real hold.  (Both
    consumers now get this from ``modules_of``; analyze_modules carried its own
    copy of the coercion until task 3869.)"""
    rows = [
        dict(F.row(1, 0, 'lock_acquired', task_id='T1'), data={'modules': 'orchestrator/src'}),
        F.release(2, 60, 'T1', ['orchestrator/src']),
    ]

    spans = _by_key(iter_hold_spans(rows))

    assert spans[('T1', 'orchestrator/src')].duration == pytest.approx(60.0)


def test_non_string_and_empty_module_entries_are_filtered_out():
    """Both feeds guard their module lists.  An empty-string key would collect
    samples under a module no lock event can ever name again, quietly polluting
    every pooled prediction that happens to include it.

    The ill-typed entries are the POINT — the guard exists because ``modules``
    is reconstructed from a JSON event payload, which the annotation cannot
    enforce — hence the ignores rather than a well-typed list.
    """
    history = HoldHistory(min_samples=1)

    history.observe_acquired('T1', ['', None, 42, 'ok/src'], at=_at(0))  # type: ignore[list-item]

    assert history.open_modules('T1') == ['ok/src']

    history.observe_released('T1', ['', None, 42, 'ok/src'], at=_at(30))  # type: ignore[list-item]

    assert history.sample_count(['ok/src']) == 1
    assert history.sample_count(['']) == 0
    assert history.predicted_hold(['ok/src']) == pytest.approx(30.0)


def test_record_ignores_an_empty_module_key():
    history = HoldHistory(min_samples=1)

    history.record('', 100.0)

    assert history.sample_count(['']) == 0


# ===========================================================================
# modules_of — the ONE "which modules does this event name" rule
# ===========================================================================
#
# Public (task 3869) because ``analyze_modules`` needs the same answer for its
# dispatch/skip counters, which ``iter_hold_spans`` does not supply.  The
# alternative — a second copy of the coercion in the CLI — is the lockstep
# duplication INV-5 exists to forbid, so the rule is pinned directly here
# rather than only through the spans it feeds.


def test_modules_of_returns_the_payload_list_verbatim_and_in_order():
    """Order is part of the contract: ``analyze_modules`` renders these keys."""
    row = F.acquire(1, 0, 'T1', ['shared/src', 'orchestrator/src'])

    assert modules_of(row) == ['shared/src', 'orchestrator/src']


def test_modules_of_coerces_a_bare_string_to_a_one_element_list():
    """A string is unambiguous about which single module it names, so coercing
    keeps a real hold that dropping would throw away."""
    row = dict(F.row(1, 0, 'lock_acquired', task_id='T1'), data={'modules': 'orchestrator/src'})

    assert modules_of(row) == ['orchestrator/src']


@pytest.mark.parametrize(
    'row',
    [
        pytest.param({'event_type': 'lock_acquired'}, id='no-data-key'),
        pytest.param({'data': None}, id='data-is-None'),
        pytest.param({'data': 'orchestrator/src'}, id='data-is-not-a-dict'),
        pytest.param({'data': ['orchestrator/src']}, id='data-is-a-list'),
        pytest.param({'data': {'modules': 42}}, id='modules-is-not-a-list-or-str'),
        pytest.param({'data': {'modules': None}}, id='modules-is-None'),
        pytest.param({'data': {}}, id='modules-key-absent'),
    ],
)
def test_modules_of_returns_empty_for_every_unusable_payload(row):
    """No modules means no keys — never a phantom '' or 'None' module."""
    assert modules_of(row) == []


def test_modules_of_drops_non_string_and_empty_entries_inside_the_list():
    """``modules`` is reconstructed from a JSON payload, so the annotation
    cannot enforce its element type.  An empty-string key would collect samples
    under a module no lock event can ever name again."""
    row = dict(F.row(1, 0, 'lock_acquired', task_id='T1'), data={'modules': ['ok', '', 3, None]})

    assert modules_of(row) == ['ok']


def test_modules_of_survives_an_unhashable_entry():
    """De-duplication must not turn junk into a crash.

    ``modules`` is reconstructed from JSON, so it can carry a nested list —
    unhashable, and therefore fatal to ``dict.fromkeys`` if the de-dup ran
    before the type filter.  It is dropped like any other non-string.
    """
    row = dict(F.row(1, 0, 'lock_acquired', task_id='T1'),
               data={'modules': ['ok/src', ['nested'], {'k': 'v'}]})

    assert modules_of(row) == ['ok/src']


def test_modules_of_de_duplicates_a_repeated_module():
    """One event names a module once, however many times its payload repeats it.

    Not cosmetic: ``_apply_acquire`` reads the second occurrence as a
    DOUBLE-ACQUIRE against the span the first just opened (see the next test).
    """
    row = F.acquire(1, 0, 'T1', ['shared/src', 'orchestrator/src', 'shared/src'])

    assert modules_of(row) == ['shared/src', 'orchestrator/src'], \
        'de-duplicated, and in FIRST-seen order'


def test_a_repeated_module_in_one_acquire_yields_no_phantom_span():
    """The end-to-end consequence of the de-dup, pinned on the spans themselves.

    Without it the second ``shared/src`` force-closes the span the first opened
    at the very same timestamp, so a clean 60s pair reported TWO samples — a
    0.0s ``truncated`` one and the real one — halving the mean and inventing a
    censoring signal out of nothing.
    """
    rows = [
        F.acquire(1, 0, 'T1', ['shared/src', 'shared/src']),
        F.release(2, 60, 'T1', ['shared/src']),
    ]

    spans = list(iter_hold_spans(rows))

    assert len(spans) == 1
    assert spans[0].duration == pytest.approx(60.0)
    assert spans[0].truncated is False


def test_the_live_feed_de_duplicates_a_repeated_module_too():
    """``observe_acquired`` shares ``_clean_modules`` with the durable seed, so
    the live feed cannot drift into recording the phantom span the seed no
    longer produces."""
    history = HoldHistory(min_samples=1)

    history.observe_acquired('T1', ['shared/src', 'shared/src'], at=_at(0))
    history.observe_released('T1', ['shared/src'], at=_at(60))

    assert history.sample_count(['shared/src']) == 1
    assert history.predicted_hold(['shared/src']) == pytest.approx(60.0)


# ===========================================================================
# truncated_fraction — how much of the evidence is censored
# ===========================================================================
#
# A truncated sample is a right-censored LOWER BOUND: the hold was still
# running when its end was imposed.  Such samples are counted (record_span),
# but a prediction made mostly from them is biased low-to-unknown, and task η
# cannot down-weight what it cannot see.  On the production event log the
# durable seed produces far more acquires than releases, so this is not a
# hypothetical: 28.3% of the spans replayed from the 2026-08-09 runs.db were
# truncated.


def test_truncated_fraction_is_zero_for_cleanly_observed_holds():
    history = HoldHistory(min_samples=1)

    for start, end in ((0.0, 10.0), (0.0, 20.0), (0.0, 30.0)):
        history.record_span(HoldSpan('T1', 'clean/src', start, end))

    assert history.truncated_fraction(['clean/src']) == pytest.approx(0.0)


def test_truncated_fraction_counts_the_censored_share():
    history = HoldHistory(min_samples=1)

    history.record_span(HoldSpan('T1', 'mixed/src', 0.0, 10.0))
    history.record_span(HoldSpan('T2', 'mixed/src', 0.0, 20.0, truncated=True))
    history.record_span(HoldSpan('T3', 'mixed/src', 0.0, 30.0, truncated=True))
    history.record_span(HoldSpan('T4', 'mixed/src', 0.0, 40.0))

    assert history.truncated_fraction(['mixed/src']) == pytest.approx(0.5)
    # The flag changes NOTHING about the prediction itself — [10,20,30,40].
    assert history.predicted_hold(['mixed/src']) == pytest.approx(25.0)


def test_truncated_fraction_pools_across_the_modules_named():
    """Same pooling rule as ``predicted_hold``, so the two answers describe the
    same evidence rather than two different subsets of it."""
    history = HoldHistory(min_samples=1)

    history.record_span(HoldSpan('T1', 'a/src', 0.0, 10.0, truncated=True))
    history.record_span(HoldSpan('T2', 'b/src', 0.0, 20.0))
    history.record_span(HoldSpan('T3', 'b/src', 0.0, 30.0))

    assert history.truncated_fraction(['a/src', 'b/src']) == pytest.approx(1 / 3)
    # Deduplicated, exactly like the pooled median.
    assert history.truncated_fraction(['a/src', 'b/src', 'a/src']) == pytest.approx(1 / 3)


def test_truncated_fraction_refuses_when_there_are_no_samples():
    """None, not 0.0.  A fraction of nothing is not "clean evidence" — it is no
    evidence, and 0.0 would read as the former to every caller.  Same refusal
    shape as ``predicted_hold``."""
    history = HoldHistory(min_samples=1)

    assert history.truncated_fraction(['never/seen']) is None
    assert history.truncated_fraction([]) is None


def test_truncated_fraction_survives_the_rolling_window():
    """The flag is evicted WITH its duration, not decoupled from it."""
    history = HoldHistory(window=2, min_samples=1)

    history.record_span(HoldSpan('T1', 'm/src', 0.0, 10.0, truncated=True))
    history.record_span(HoldSpan('T2', 'm/src', 0.0, 20.0))
    history.record_span(HoldSpan('T3', 'm/src', 0.0, 30.0))

    # The truncated sample has been evicted; only the two clean ones remain.
    assert history.sample_count(['m/src']) == 2
    assert history.truncated_fraction(['m/src']) == pytest.approx(0.0)


def test_the_canonical_trace_reports_its_own_truncated_share():
    """Exact, from the fixture's own hand-listed truncated set."""
    history = HoldHistory(min_samples=1)
    for span in iter_hold_spans(F.build_trace()):
        history.record_span(span)

    expected = len(F.EXPECTED_TRUNCATED_SPANS) / F.EXPECTED_SPAN_COUNT

    assert history.truncated_fraction(list(F.EXPECTED_SAMPLES)) == pytest.approx(expected)


# ===========================================================================
# forget — reconciling the live open-span map
# ===========================================================================
#
# ``observe_released`` closes only the modules it is NAMED, so a hold whose
# release never reaches the feed stays open for the life of the process.  That
# residue is not inert: predicted_remaining keeps answering for the phantom,
# and once elapsed exceeds the prediction it answers a floored 0.0 — the
# "overdue holder" reading — forever.  0.0 vs None is the whole contract, so a
# permanent 0.0 is the worst-shaped output this API can produce.


def test_forget_drops_every_open_hold_for_the_task():
    history = _history_of({'a/src': [100.0] * 3, 'b/src': [100.0] * 3}, min_samples=3)
    history.observe_acquired('T1', ['a/src', 'b/src'], at=_at(0))

    assert history.forget('T1') == 2

    assert history.open_modules('T1') == []
    assert history.predicted_remaining('T1', now=_at(10)) is None


def test_forget_is_scoped_to_the_task_it_names():
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3)
    history.observe_acquired('T1', ['a/src'], at=_at(0))
    history.observe_acquired('T2', ['a/src'], at=_at(0))

    assert history.forget('T1') == 1

    assert history.open_modules('T2') == ['a/src']
    assert history.predicted_remaining('T2', now=_at(50)) == pytest.approx(50.0)


def test_forget_records_no_sample_for_the_dropped_holds():
    """DROPPED, not closed at "now".  An entry that survives to ``forget`` means
    the bookkeeping for that key is already broken, so its ``start`` may be
    arbitrarily stale; charging a duration against it would file a fabricated
    sample — the same refusal ``iter_hold_spans`` makes for a span still open at
    end of stream."""
    history = HoldHistory(min_samples=1)
    history.observe_acquired('T1', ['a/src'], at=_at(0))

    history.forget('T1')

    assert history.sample_count(['a/src']) == 0
    assert history.predicted_hold(['a/src']) is None


def test_forget_for_a_task_holding_nothing_is_a_no_op():
    history = HoldHistory(min_samples=1)

    assert history.forget('T1') == 0


def test_forget_leaves_already_recorded_samples_alone():
    """It reconciles the OPEN map only — the window is history, not state."""
    history = HoldHistory(min_samples=1)
    history.observe_acquired('T1', ['a/src'], at=_at(0))
    history.observe_released('T1', ['a/src'], at=_at(30))

    assert history.forget('T1') == 0

    assert history.sample_count(['a/src']) == 1
    assert history.predicted_hold(['a/src']) == pytest.approx(30.0)


# --- the staleness backstop ------------------------------------------------


def test_predicted_remaining_refuses_a_hold_older_than_the_staleness_ceiling():
    """The backstop for a release that never reached the feed at all.

    Without it the answer is 0.0 — "predicted to have finished already, and
    hasn't" — asserted forever about a task that is not holding anything.
    """
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['a/src'], at=_at(0))

    # Inside the ceiling: the overdue reading is preserved, because an overdue
    # holder is a real and actionable fact.
    assert history.predicted_remaining('T1', now=_at(999)) == pytest.approx(0.0)
    # Past it: no answer at all.
    assert history.predicted_remaining('T1', now=_at(1001)) is None


def test_the_staleness_ceiling_also_drops_the_phantom_entry():
    """Otherwise ``_open`` grows without bound for the life of the process."""
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['a/src'], at=_at(0))

    history.predicted_remaining('T1', now=_at(5000))

    assert history.open_modules('T1') == []


def test_the_staleness_ceiling_is_absolute_not_a_multiple_of_the_prediction():
    """A hold running 10x its module's median is exactly the overdue holder this
    method exists to surface.  A relative ceiling would silence it."""
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['a/src'], at=_at(0))

    assert history.predicted_remaining('T1', now=_at(900)) == pytest.approx(0.0)


def test_the_default_staleness_ceiling_is_a_day():
    """Far above any real hold — the orchestrator's own role timeouts are tens
    of minutes — so it can only ever catch a lost release."""
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3)
    history.observe_acquired('T1', ['a/src'], at=_at(0))

    assert history.predicted_remaining('T1', now=_at(86_000)) == pytest.approx(0.0)
    assert history.predicted_remaining('T1', now=_at(86_401)) is None


# --- the staleness backstop is PER-KEY, not per-task -----------------------
#
# The ceiling asks "is THIS hold bookkeeping residue?" — a per-hold question.
# Answering it by dropping the whole task took a live sibling hold down with
# the phantom: no prediction for a task that really is holding, and the live
# hold's real ``lock_released`` then arrives at an ``_open`` map that no longer
# has its span, so ``_apply_release`` discards it as an orphan and a genuinely
# observed hold never becomes a sample.


def test_a_stale_hold_does_not_discard_a_live_sibling_hold():
    """The headline case: one phantom must not cost the task its prediction."""
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))       # release never arrived
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))    # genuinely live

    assert history.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)
    assert history.open_modules('T1') == ['fresh/src']


def test_the_surviving_hold_still_records_its_sample_on_release():
    """The collateral half: sweeping the live span orphans its real release.

    ``_apply_release`` records nothing for a module with no open span, so a
    hold the feed observed end to end would never become a sample — the
    predictor silently degrading its own training data.
    """
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    history.predicted_remaining('T1', now=_at(1540))
    history.observe_released('T1', ['fresh/src'], at=_at(1560))

    assert history.sample_count(['fresh/src']) == 4


def test_the_remainder_measures_from_the_earliest_SURVIVING_hold():
    """The earliest-open rule survives the sweep — applied to the LIVE holds.

    Measuring from the phantom (t=0) is what the ceiling rejects; measuring
    from the latest (1700 -> 350.0) would under-count elapsed, the optimistic
    direction the rule exists to refuse.  1500 is the answer: 150.0.
    """
    history = _history_of(
        {'b/src': [400.0] * 3, 'c/src': [400.0] * 3}, min_samples=3, stale_open_secs=1000.0
    )
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['b/src'], at=_at(1500))
    history.observe_acquired('T1', ['c/src'], at=_at(1700))

    assert history.predicted_remaining('T1', now=_at(1750)) == pytest.approx(150.0)
    assert history.open_modules('T1') == ['b/src', 'c/src']


def test_every_open_hold_stale_still_refuses_and_empties_the_task():
    """The backstop keeps its purpose: nothing survives, so nothing is answered."""
    history = _history_of({'a/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['a/src'], at=_at(0))
    history.observe_acquired('T1', ['b/src'], at=_at(100))

    assert history.predicted_remaining('T1', now=_at(2000)) is None
    assert history.open_modules('T1') == []


def test_the_stale_sweep_is_scoped_to_the_asking_task():
    """It sweeps the asking task's keys, never the whole ``_open`` map."""
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))
    history.observe_acquired('T2', ['t2ghost/src'], at=_at(0))

    history.predicted_remaining('T1', now=_at(1540))

    assert history.open_modules('T2') == ['t2ghost/src']


def test_forget_is_still_all_or_nothing_when_only_some_holds_are_stale():
    """The contract this deliberately does NOT change.

    ``forget`` answers a different question — ``Scheduler.release`` is the
    single writer that drops ALL of a task's locks — so it must not inherit the
    per-key rule the staleness backstop needs.
    """
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    assert history.forget('T1') == 2
    assert history.open_modules('T1') == []


# --- what the staleness warning tells the operator -------------------------
#
# This is the ONE channel that says which entries the backstop consumed, so a
# message that over-claims sends an operator hunting a hold that is still live.
# The two outcomes the sweep can now produce — a partial drop that still
# answers, and an all-stale drop that refuses — must be distinguishable here.


def _warnings(caplog):
    """The records this module emitted, never another logger's."""
    return [r for r in caplog.records if r.name == 'orchestrator.hold_history']


def test_the_stale_warning_names_only_the_holds_it_dropped(caplog):
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    with caplog.at_level(logging.WARNING, logger='orchestrator.hold_history'):
        assert history.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)

    records = _warnings(caplog)
    assert len(records) == 1
    # The facts, off the %-args rather than the rendered prose — the wording is
    # the operator's to reword, the args are the contract.
    assert records[0].args[0] == 'T1'
    assert records[0].args[1] == 1                  # one hold consumed
    assert records[0].args[3] == ['ghost/src']      # and it names exactly that one
    # The one property only the whole rendered line can carry: a live hold must
    # not appear anywhere in it, however the message is phrased.
    assert 'fresh/src' not in records[0].getMessage()


def test_the_stale_warning_reports_the_surviving_hold_count(caplog):
    """The partial drop and the total drop must be distinguishable."""
    partial = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    partial.observe_acquired('T1', ['ghost/src'], at=_at(0))
    partial.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    with caplog.at_level(logging.WARNING, logger='orchestrator.hold_history'):
        assert partial.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)
    assert _warnings(caplog)[-1].args[1] == 1  # dropped
    assert _warnings(caplog)[-1].args[4] == 1  # survived

    caplog.clear()
    all_stale = _history_of({'a/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    all_stale.observe_acquired('T1', ['a/src'], at=_at(0))
    all_stale.observe_acquired('T1', ['b/src'], at=_at(100))

    with caplog.at_level(logging.WARNING, logger='orchestrator.hold_history'):
        assert all_stale.predicted_remaining('T1', now=_at(2000)) is None
    assert _warnings(caplog)[-1].args[1] == 2  # dropped
    assert _warnings(caplog)[-1].args[4] == 0  # nothing survived


def test_the_sweep_warns_once_per_missed_release_not_once_per_call(caplog):
    """The sweep must DELETE, not just report — this method runs per scan.

    ``predicted_remaining`` is called once per blocking holder per park owner
    per scored scan (``_compute_provable_assembly_delay``), so a sweep that
    computed ``dropped`` without removing the keys would keep every other
    assertion here green while logging a WARNING per holder per tick forever.
    """
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['ghost/src'], at=_at(0))
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    with caplog.at_level(logging.WARNING, logger='orchestrator.hold_history'):
        assert history.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)
        assert history.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)

    assert len(_warnings(caplog)) == 1


def test_a_task_holding_only_fresh_locks_says_nothing(caplog):
    """The quiet happy path — the overwhelmingly common one."""
    history = _history_of({'fresh/src': [100.0] * 3}, min_samples=3, stale_open_secs=1000.0)
    history.observe_acquired('T1', ['fresh/src'], at=_at(1500))

    with caplog.at_level(logging.WARNING, logger='orchestrator.hold_history'):
        assert history.predicted_remaining('T1', now=_at(1540)) == pytest.approx(60.0)

    assert _warnings(caplog) == []
