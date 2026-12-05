"""Tests for the flake-ledger operator report (plans/flake-ledger-prd.md, task ι).

DB-backed fixtures seed ``flake_occurrence`` / ``flake_debt`` with
``flake_ledger.ensure_schema`` plus raw ``sqlite3`` INSERTs, never through
``record_flake_occurrence`` / ``open_debt`` / ``resolve_debt``.  That follows
``test_flake_ledger.py``'s stated convention of bypassing the module under test for
on-disk truth, and it additionally keeps ι's suite decoupled from the two write paths
tasks ζ and η are concurrently rewriting.

STRUCTURAL CONSTRAINT — sync and async tests live in strictly separate classes.
``orchestrator/pyproject.toml`` sets no ``asyncio_mode`` (pytest-asyncio STRICT) and
promotes the mark-mismatch warning to an ERROR-level filterwarning.  Every test here is
a plain sync ``def test_`` and no class in this file carries ``@pytest.mark.asyncio``;
the async owner corroboration is tested in ``test_flake_report_owner_liveness.py``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from _flake_ledger_seed import seed_debt, seed_occurrence
from click.testing import CliRunner
from shared.testing_mcp_stub import StubMcpServer

from orchestrator.cli import main
from orchestrator.config import FlakeLedgerConfig
from orchestrator.flake_ledger import (
    UNKNOWN_TEST_ID,
    DebtRow,
    FlakeCallSite,
    FlakeOccurrenceRow,
    FlakeVerdict,
    ensure_schema,
)
from orchestrator.flake_report import (
    LEDGER_ABSENT,
    LEDGER_NO_TABLES,
    LEDGER_OK,
    LEDGER_UNREADABLE,
    DebtReportRow,
    FlakeLedgerReport,
    GateBlindCounter,
    NonConvergenceCounter,
    SystemicCounter,
    _parse_stamp,
    build_chains,
    build_configured_report,
    build_report,
    compute_gate_blind,
    compute_non_convergence,
    compute_systemic,
    format_age,
    is_over_age,
    probe_ledger,
    render_report,
)
from orchestrator.fm_retry import FM_NULL_SENTINEL_URL

pytestmark = pytest.mark.medium

_NOW = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)


# Every ledger WRITE entry point; the read-only report must reach none of them.
_WRITERS = (
    'record_flake_occurrence',
    'open_debt',
    'resolve_debt',
    'enqueue_debt',
    'delete_due_item',
    'record_failed_due_attempt',
    'name_stale_due_items',
)


def _occ(
    *,
    test_id: str = 'tests/test_a.py::test_one',
    verdict: str = FlakeVerdict.passes_in_isolation,
    observed_at: str = '2026-08-08T12:00:00+00:00',
    call_site: str = FlakeCallSite.merge_gate,
    psi: float | None = None,
    row_id: int = 1,
) -> FlakeOccurrenceRow:
    """A hand-built occurrence row — the pure counter tests need no DB at all."""
    return FlakeOccurrenceRow(
        id=row_id,
        observed_at=observed_at,
        test_id=test_id,
        project_id='dark_factory',
        verdict=str(verdict),
        call_site=str(call_site),
        runner='local',
        merge_sha=None,
        task_id=None,
        psi_cpu_some10=psi,
        detail='{}',
    )


def _debt(
    *,
    test_id: str = 'tests/test_a.py::test_one',
    opened_at: str = '2026-08-09T12:00:00+00:00',
    resolved_at: str | None = None,
    owner_task_id: str | None = '3552',
    open_count: int = 1,
    prior_resolved_at: str | None = None,
    prior_resolving_commit: str | None = None,
    last_occurrence_at: str = '2026-08-09T12:00:00+00:00',
) -> DebtRow:
    """A hand-built debt row — the pure counter tests need no DB at all."""
    return DebtRow(
        test_id=test_id,
        project_id='dark_factory',
        opened_at=opened_at,
        resolved_at=resolved_at,
        owner_task_id=owner_task_id,
        open_count=open_count,
        prior_resolved_at=prior_resolved_at,
        prior_resolving_commit=prior_resolving_commit,
        last_occurrence_at=last_occurrence_at,
    )


class TestStampAndAge:
    """The two rendering primitives every other section leans on."""

    def test_canonical_utc_stamp_parses_to_aware_utc(self):
        parsed = _parse_stamp('2026-08-08T12:00:00+00:00')
        assert parsed is not None
        assert parsed.tzinfo is not None, 'a parsed stamp must be timezone-AWARE'
        assert parsed.utcoffset() == timedelta(0)
        assert parsed == datetime(2026, 8, 8, 12, 0, 0, tzinfo=UTC)

    def test_naive_stamp_is_assumed_utc(self):
        # Mirrors flake_ledger._canonicalize_utc: a naive value gets UTC ATTACHED,
        # never .astimezone(), which would apply the HOST's local offset and silently
        # shift the stamp by the dispatcher's timezone.
        parsed = _parse_stamp('2026-08-08T12:00:00')
        assert parsed is not None
        assert parsed.tzinfo is not None
        assert parsed == datetime(2026, 8, 8, 12, 0, 0, tzinfo=UTC)

    def test_z_and_offset_spellings_are_the_same_instant(self):
        # flake_ledger stores canonicalised '+00:00', but a hand-built stamp may
        # arrive as '…Z'.  Both spellings must name one instant, or an age computed
        # from one and a window bound from the other disagree.
        assert _parse_stamp('2026-08-08T12:00:00Z') == _parse_stamp('2026-08-08T12:00:00+00:00')

    def test_malformed_stamp_returns_none_and_does_not_raise(self):
        # One bad row must not take down the whole report: a read path an operator
        # cannot rely on is worse than a row rendered 'unknown'.
        assert _parse_stamp('not-a-date') is None

    def test_none_stamp_returns_none(self):
        assert _parse_stamp(None) is None

    def test_format_age_renders_days_and_hours(self):
        assert format_age(timedelta(days=3, hours=4)) == '3d 4h'

    def test_format_age_renders_zero_days_explicitly(self):
        assert format_age(timedelta(hours=5)) == '0d 5h'

    def test_format_age_of_a_future_stamp_is_marked_not_rendered_negative(self):
        # Python's floor semantics on // and % render timedelta(hours=-1) as '-1d 23h'
        # and timedelta(hours=-25) as '-2d 23h' — wrong in exactly the way that invites
        # an operator to interpret them.  α accepts wire-supplied stamps from remote
        # discriminator hosts, so host/dispatcher clock skew reaches this function.
        assert format_age(timedelta(hours=-1)) == '(future-dated)'
        assert format_age(timedelta(hours=-25)) == '(future-dated)'
        assert '-1d' not in format_age(timedelta(hours=-1))
        # The boundary is still a real age, not a marker.
        assert format_age(timedelta(0)) == '0d 0h'

    def test_format_age_of_none_says_unknown_not_zero(self):
        # The dangerous direction: an unparseable opened_at rendered as '0d 0h' makes a
        # stale debt row look brand new and suppresses it from the age backstop.
        rendered = format_age(None)
        assert 'unknown' in rendered, rendered
        assert rendered != '0d 0h'


class TestGateBlindCounter:
    """§5.6 class 1 — the unconfirmable rate, i.e. "the gate has gone blind"."""

    def test_rate_over_a_mixed_window(self):
        rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, test_id=UNKNOWN_TEST_ID, row_id=i)
            for i in range(3)
        ] + [
            _occ(
                verdict=(
                    FlakeVerdict.passes_in_isolation if i % 2 else FlakeVerdict.fails_in_isolation
                ),
                test_id=f'tests/test_a.py::test_{i}',
                row_id=10 + i,
            )
            for i in range(9)
        ]
        counter = compute_gate_blind(rows)
        assert counter.unconfirmable == 3
        assert counter.confirmed == 9
        assert counter.total == 12
        assert counter.rate == pytest.approx(0.25)

    def test_empty_window_has_a_none_rate_never_zero(self):
        # α's read_occurrences docstring names the hazard directly: a zero-row answer
        # "reads as 'healthy' rather than as a broken query".  0.00 for an empty window
        # is precisely the silent degradation this PRD exists to end.
        counter = compute_gate_blind([])
        assert counter.rate is None
        assert counter.total == 0
        assert counter.exceeds_threshold is False

    def test_below_the_observation_floor_is_insufficient(self):
        two_rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, row_id=1),
            _occ(verdict=FlakeVerdict.passes_in_isolation, row_id=2),
        ]
        assert compute_gate_blind(two_rows).sufficient is False

    def test_at_or_above_the_observation_floor_is_sufficient(self):
        twelve_rows = [_occ(row_id=i) for i in range(12)]
        assert compute_gate_blind(twelve_rows).sufficient is True

    def test_sentinel_test_id_rows_still_count(self):
        # The sentinel IS the class-1 signal (§5.6: "6 unconfirmable lines sat at INFO
        # for a month").  Dropping these rows because they name no test would reproduce
        # exactly the blindness this counter exists to measure.
        rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, test_id=UNKNOWN_TEST_ID, row_id=i)
            for i in range(4)
        ]
        counter = compute_gate_blind(rows)
        assert counter.unconfirmable == 4
        assert counter.total == 4

    def test_exceeds_threshold_requires_sufficiency(self):
        # 1-of-2 unconfirmable is rate 0.5 — well over the 0.25 threshold — but the §10
        # min_observations floor exists precisely so the class cannot fire on it.
        rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, row_id=1),
            _occ(verdict=FlakeVerdict.passes_in_isolation, row_id=2),
        ]
        counter = compute_gate_blind(rows)
        assert counter.rate == pytest.approx(0.5)
        assert counter.sufficient is False
        assert counter.exceeds_threshold is False

    def test_exceeds_threshold_when_sufficient_and_over_rate(self):
        rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, test_id=UNKNOWN_TEST_ID, row_id=i)
            for i in range(6)
        ] + [_occ(verdict=FlakeVerdict.fails_in_isolation, row_id=10 + i) for i in range(6)]
        counter = compute_gate_blind(rows)
        assert counter.sufficient is True
        assert counter.rate == pytest.approx(0.5)
        assert counter.exceeds_threshold is True


class TestNonConvergenceCounter:
    """§5.6 class 2 — a de-flake cycle that is not converging."""

    def test_recurrence_is_open_count_over_one(self):
        rows = [
            _debt(test_id='a', open_count=3),
            _debt(test_id='b', open_count=1),
        ]
        counter = compute_non_convergence(rows, _NOW)
        assert counter.open_tests == 2
        assert counter.recurrent_tests == 1

    def test_over_age_uses_the_injected_now(self):
        rows = [
            _debt(test_id='old', opened_at='2026-08-06T12:00:00+00:00'),  # 4d before now
            _debt(test_id='new', opened_at='2026-08-08T12:00:00+00:00'),  # 2d before now
        ]
        assert compute_non_convergence(rows, _NOW).over_age_tests == 1

    def test_exactly_at_the_threshold_is_not_over_age(self):
        # Strictly greater: a row opened exactly age_days ago has not yet EXCEEDED the
        # bound, so pinning the boundary keeps the backstop from firing a day early.
        rows = [_debt(test_id='boundary', opened_at='2026-08-07T12:00:00+00:00')]  # exactly 3d
        assert compute_non_convergence(rows, _NOW).over_age_tests == 0

    def test_missing_owner_counts_as_an_invariant_breach(self):
        rows = [
            _debt(test_id='unowned', owner_task_id=None),
            _debt(test_id='owned', owner_task_id='3552'),
        ]
        assert compute_non_convergence(rows, _NOW).unowned_tests == 1

    def test_malformed_opened_at_is_counted_and_never_treated_as_age_zero(self):
        rows = [_debt(test_id='bad', opened_at='not-a-date')]
        counter = compute_non_convergence(rows, _NOW)
        assert counter.unparseable_opened_at == 1
        # Never silently age-zero: that would hide a stale row from the backstop.
        assert counter.over_age_tests == 0

    def test_oldest_age_reflects_the_oldest_parseable_row(self):
        rows = [
            _debt(test_id='bad', opened_at='not-a-date'),
            _debt(test_id='old', opened_at='2026-08-06T12:00:00+00:00'),
            _debt(test_id='new', opened_at='2026-08-09T12:00:00+00:00'),
        ]
        assert compute_non_convergence(rows, _NOW).oldest_age == timedelta(days=4)

    def test_a_future_dated_row_is_counted_and_is_never_over_age(self):
        # Same fact as an unparseable stamp — this row's clock cannot be trusted — via a
        # different route, and with a real consequence: a future-dated row can never trip
        # the age backstop, so nothing else in class 2 would ever surface it.
        rows = [_debt(test_id='skewed', opened_at='2026-08-11T12:00:00+00:00')]
        counter = compute_non_convergence(rows, _NOW)
        assert counter.future_dated == 1
        assert counter.over_age_tests == 0
        assert counter.unparseable_opened_at == 0

    def test_a_normal_row_is_not_counted_as_future_dated(self):
        assert compute_non_convergence([_debt()], _NOW).future_dated == 0

    def test_oldest_age_is_none_when_nothing_parses(self):
        rows = [_debt(test_id='bad', opened_at='not-a-date')]
        assert compute_non_convergence(rows, _NOW).oldest_age is None


class TestSystemicCounter:
    """§5.6 class 3 — systemic host pressure, not N independent flaky tests."""

    def test_four_distinct_tests_in_one_window_exceeds(self):
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x', observed_at=f'2026-08-08T12:{i:02d}:00+00:00',
                 row_id=i)
            for i in range(4)
        ]
        counter = compute_systemic(rows)
        assert counter.peak_distinct_tests == 4
        assert counter.exceeds_threshold is True

    def test_one_test_suppressed_six_times_is_not_systemic(self):
        # §5.6's own discriminator, pinned: one test suppressing repeatedly is class 2
        # (non-convergence), six DIFFERENT tests suppressing at once is class 3.
        rows = [
            _occ(test_id='tests/test_a.py::test_one',
                 observed_at=f'2026-08-08T12:{i * 5:02d}:00+00:00', row_id=i)
            for i in range(6)
        ]
        counter = compute_systemic(rows)
        assert counter.peak_distinct_tests == 1
        assert counter.exceeds_threshold is False

    def test_the_window_actually_bounds_the_count(self):
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x',
                 observed_at=f'2026-08-08T{12 + i * 2:02d}:00:00+00:00', row_id=i)
            for i in range(4)
        ]
        counter = compute_systemic(rows)
        assert counter.peak_distinct_tests < 4, 'a 6-hour spread must not read as one window'
        assert counter.exceeds_threshold is False

    def test_only_passes_in_isolation_rows_count(self):
        # fails_in_isolation is a real red, not a suppression — four of them are four
        # genuine failures, and counting them would manufacture a systemic-pressure
        # signal out of ordinary breakage.
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x', verdict=FlakeVerdict.fails_in_isolation,
                 observed_at=f'2026-08-08T12:{i:02d}:00+00:00', row_id=i)
            for i in range(4)
        ]
        counter = compute_systemic(rows)
        assert counter.peak_distinct_tests == 0
        assert counter.exceeds_threshold is False

    def test_peak_window_psi_carries_the_max_seen(self):
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x', observed_at=f'2026-08-08T12:{i:02d}:00+00:00',
                 psi=float(i) * 10.0, row_id=i)
            for i in range(4)
        ]
        assert compute_systemic(rows).peak_window_psi == pytest.approx(30.0)

    def test_peak_window_psi_is_none_when_every_row_lacks_it(self):
        # A missing PSI read must never render as 0.0 pressure — that would read as
        # "the host was idle", the opposite of "we could not measure the host".
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x', observed_at=f'2026-08-08T12:{i:02d}:00+00:00',
                 psi=None, row_id=i)
            for i in range(4)
        ]
        assert compute_systemic(rows).peak_window_psi is None

    def test_empty_input_is_zero_and_below_threshold(self):
        counter = compute_systemic([])
        assert counter.peak_distinct_tests == 0
        assert counter.peak_window_start is None
        assert counter.exceeds_threshold is False


class TestSystemicWindowEquivalence:
    """The two-pointer sweep must agree with the naive per-event re-scan, exactly.

    ``compute_systemic`` was a quadratic scan (one full re-filter of the event list per
    event) and is now a single sorted sweep with two monotonically-advancing indices.
    That is a behaviour-preserving rewrite, so it is pinned against the ORIGINAL form
    rather than against a handful of hand-picked expectations: the inclusive end bound,
    the tie handling at a shared start stamp, the first-window-wins rule for equal peaks,
    and the max-non-null-psi rule are all properties the naive form defines, and any one
    of them can be broken without breaking a spot check.
    """

    @staticmethod
    def _naive(rows, *, window_minutes: int) -> tuple[int, str | None, float | None]:
        """The pre-amendment O(n^2) implementation, kept ONLY as a test oracle."""
        window = timedelta(minutes=window_minutes)
        events = []
        for row in rows:
            if row.verdict != FlakeVerdict.passes_in_isolation:
                continue
            stamp = _parse_stamp(row.observed_at)
            if stamp is None:
                continue
            events.append((stamp, row.test_id, row.psi_cpu_some10))
        events.sort(key=lambda e: (e[0], e[1]))
        peak_count, peak_start, peak_psi = 0, None, None
        for start, _, _ in events:
            end = start + window
            in_window = [e for e in events if start <= e[0] <= end]
            distinct = {e[1] for e in in_window}
            if len(distinct) > peak_count:
                peak_count = len(distinct)
                peak_start = start.isoformat()
                psis = [e[2] for e in in_window if e[2] is not None]
                peak_psi = max(psis) if psis else None
        return peak_count, peak_start, peak_psi

    @staticmethod
    def _corpus(seed: int, n: int) -> list[FlakeOccurrenceRow]:
        """A deterministic pseudo-random occurrence list (fixed seed — never wall-clock).

        Deliberately dense in the things that break a sliding window: repeated identical
        stamps, out-of-order input, rows that fall out of the window, unparseable stamps,
        non-``passes_in_isolation`` verdicts, and missing PSI readings.
        """
        import random

        rnd = random.Random(seed)
        base = datetime(2026, 8, 8, 12, 0, 0, tzinfo=UTC)
        rows = []
        for i in range(n):
            # Minute granularity over a ~3h span with only 8 distinct tests, so windows
            # genuinely overlap and stamps genuinely collide.
            stamp = base + timedelta(minutes=rnd.randrange(0, 180))
            verdict = rnd.choice([
                FlakeVerdict.passes_in_isolation,
                FlakeVerdict.passes_in_isolation,
                FlakeVerdict.fails_in_isolation,
                FlakeVerdict.unconfirmable,
            ])
            rows.append(_occ(
                test_id=f'tests/test_{rnd.randrange(0, 8)}.py::test_x',
                observed_at=stamp.isoformat(),
                verdict=verdict,
                psi=rnd.choice([None, 12.5, 88.0, 40.0]),
                row_id=i,
            ))
        # One row whose clock cannot be read: the sweep must drop it, not position it.
        rows.append(_occ(test_id='tests/test_bad.py::test_x', observed_at='not-a-date', row_id=n))
        return rows

    @pytest.mark.parametrize('seed', [1, 2, 3, 4, 5])
    @pytest.mark.parametrize('window_minutes', [1, 15, 60])
    def test_agrees_with_the_naive_scan(self, seed, window_minutes):
        rows = self._corpus(seed, 120)
        counter = compute_systemic(rows, window_minutes=window_minutes)
        assert (
            counter.peak_distinct_tests,
            counter.peak_window_start,
            counter.peak_window_psi,
        ) == self._naive(rows, window_minutes=window_minutes)

    def test_identical_stamps_stay_inside_their_own_window(self):
        # Four tests sharing one instant: the window anchored at that instant must
        # contain all four, which is precisely what a `lo` pointer that advanced past
        # ties would silently lose.
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x', observed_at='2026-08-08T12:00:00+00:00',
                 row_id=i)
            for i in range(4)
        ]
        assert compute_systemic(rows, window_minutes=60).peak_distinct_tests == 4

    def test_a_test_leaving_the_window_is_decremented_from_the_distinct_count(self):
        # test_0 at 12:00 and test_1 at 12:30 fall out before test_2/test_3 arrive, so no
        # 60m window holds more than two: a multiset that never decremented would report
        # four.
        rows = [
            _occ(test_id='tests/test_0.py::test_x', observed_at='2026-08-08T12:00:00+00:00', row_id=0),
            _occ(test_id='tests/test_1.py::test_x', observed_at='2026-08-08T12:30:00+00:00', row_id=1),
            _occ(test_id='tests/test_2.py::test_x', observed_at='2026-08-08T14:00:00+00:00', row_id=2),
            _occ(test_id='tests/test_3.py::test_x', observed_at='2026-08-08T14:30:00+00:00', row_id=3),
        ]
        assert compute_systemic(rows, window_minutes=60).peak_distinct_tests == 2

    def test_a_repeated_test_in_the_window_is_counted_once(self):
        # The multiset must be a multiset: three sightings of one test inside the window
        # are one DISTINCT test, and its count must survive until the third drops out.
        rows = [
            _occ(test_id='tests/test_0.py::test_x',
                 observed_at=f'2026-08-08T12:{i:02d}:00+00:00', row_id=i)
            for i in range(3)
        ] + [_occ(test_id='tests/test_1.py::test_x', observed_at='2026-08-08T12:05:00+00:00', row_id=9)]
        assert compute_systemic(rows, window_minutes=60).peak_distinct_tests == 2


class TestChains:
    """Per-test recurrence chains — the union of open debt and windowed occurrences."""

    @staticmethod
    def _lookup(rows: dict[str, DebtRow]):
        """An injected debt_lookup, so the chain unit tests need no DB."""
        return lambda test_id: rows.get(test_id)

    def test_a_test_with_occurrences_but_no_debt_row_still_appears(self):
        # This is what makes task κ's signal observable: a CHRONIC-FLAKY marker produces
        # an occurrence BEFORE any debt exists, and κ's acceptance is that it appears in
        # THE REPORT (and files no second de-flake task).
        occurrences = [_occ(test_id='tests/test_new.py::test_x')]
        chains = build_chains(occurrences, [], self._lookup({}))
        assert [c.test_id for c in chains] == ['tests/test_new.py::test_x']
        assert chains[0].debt is None
        assert chains[0].occurrence_count == 1

    def test_call_site_counts_separate_chronic_marker_from_the_gates(self):
        occurrences = [
            _occ(test_id='t', call_site=FlakeCallSite.chronic_marker, row_id=1,
                 observed_at='2026-08-08T12:00:00+00:00'),
            _occ(test_id='t', call_site=FlakeCallSite.merge_gate, row_id=2,
                 observed_at='2026-08-08T12:01:00+00:00'),
            _occ(test_id='t', call_site=FlakeCallSite.merge_gate, row_id=3,
                 observed_at='2026-08-08T12:02:00+00:00'),
            _occ(test_id='t', call_site=FlakeCallSite.main_probe, row_id=4,
                 observed_at='2026-08-08T12:03:00+00:00'),
        ]
        chains = build_chains(occurrences, [], self._lookup({}))
        assert chains[0].call_site_counts == {
            'chronic_marker': 1,
            'merge_gate': 2,
            'main_probe': 1,
        }
        assert chains[0].occurrence_count == 4

    def test_sentinel_occurrences_produce_no_chain(self):
        # A sentinel names no test, so it can own no chain — open_debt itself REFUSES it
        # for the same reason.  It still counts toward the gate-blind rate (TestGateBlind).
        occurrences = [_occ(test_id=UNKNOWN_TEST_ID, verdict=FlakeVerdict.unconfirmable)]
        assert build_chains(occurrences, [], self._lookup({})) == []

    def test_open_debt_with_no_windowed_occurrences_still_appears(self):
        debt = _debt(test_id='quiet', open_count=2, prior_resolved_at='2026-07-01T00:00:00+00:00',
                     prior_resolving_commit='abc1234')
        chains = build_chains([], [debt], self._lookup({'quiet': debt}))
        assert [c.test_id for c in chains] == ['quiet']
        assert chains[0].occurrence_count == 0
        assert chains[0].debt is not None
        assert chains[0].debt.open_count == 2
        assert chains[0].debt.prior_resolved_at == '2026-07-01T00:00:00+00:00'
        assert chains[0].debt.prior_resolving_commit == 'abc1234'

    def test_a_currently_resolved_test_with_occurrences_still_shows_its_chain(self):
        # The motivating case: test_spawn_claude.py, 7 de-flake tasks in 7 weeks, must
        # read as ONE chain even between cycles.  list_open_debt filters on
        # resolved_at IS NULL, so a chain built from it alone goes blank exactly when
        # each fix appears to have worked.
        resolved = _debt(test_id='chronic', resolved_at='2026-08-01T00:00:00+00:00',
                         open_count=7, prior_resolved_at='2026-07-25T00:00:00+00:00',
                         prior_resolving_commit='deadbee')
        chains = build_chains([_occ(test_id='chronic')], [], self._lookup({'chronic': resolved}))
        assert [c.test_id for c in chains] == ['chronic']
        assert chains[0].debt is not None
        assert chains[0].debt.open_count == 7
        assert chains[0].debt.prior_resolving_commit == 'deadbee'

    def test_ordering_is_deterministic_recurrence_first_then_test_id(self):
        occurrences = [
            _occ(test_id='zzz', row_id=1),
            _occ(test_id='aaa', row_id=2),
            _occ(test_id='mmm', row_id=3),
        ]
        lookup = self._lookup({'mmm': _debt(test_id='mmm', open_count=5)})
        chains = build_chains(occurrences, [], lookup)
        assert [c.test_id for c in chains] == ['mmm', 'aaa', 'zzz']
        # Byte-stability of the rendered report depends on this being repeatable.
        assert [c.test_id for c in build_chains(occurrences, [], lookup)] == ['mmm', 'aaa', 'zzz']

    def test_last_observed_at_is_the_most_recent_occurrence(self):
        occurrences = [
            _occ(test_id='t', observed_at='2026-08-08T12:00:00+00:00', row_id=1),
            _occ(test_id='t', observed_at='2026-08-09T09:00:00+00:00', row_id=2),
        ]
        chains = build_chains(occurrences, [], self._lookup({}))
        assert chains[0].last_observed_at == '2026-08-09T09:00:00+00:00'


class TestBuildReport:
    """build_report against a real on-disk ledger, seeded with raw sqlite3."""

    def _seeded(self, tmp_path: Path) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        # Two open debt rows, deliberately out of insertion order relative to opened_at
        # so the pinned `opened_at, test_id` print order is actually exercised.
        seed_debt(db_path, test_id='tests/test_b.py::test_two',
                   opened_at='2026-08-09T12:00:00+00:00', owner_task_id='4001')
        seed_debt(db_path, test_id='tests/test_a.py::test_one',
                   opened_at='2026-08-06T12:00:00+00:00', owner_task_id='4000', open_count=3,
                   prior_resolved_at='2026-07-20T00:00:00+00:00',
                   prior_resolving_commit='cafe123')
        for i in range(6):
            seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                             observed_at=f'2026-08-09T1{i}:00:00+00:00')
        for i in range(3):
            seed_occurrence(db_path, test_id=UNKNOWN_TEST_ID,
                             observed_at=f'2026-08-09T0{i}:00:00+00:00',
                             verdict=FlakeVerdict.unconfirmable)
        seed_occurrence(db_path, test_id='tests/test_b.py::test_two',
                         observed_at='2026-08-09T20:00:00+00:00',
                         verdict=FlakeVerdict.fails_in_isolation)
        return db_path

    def test_report_sees_the_db(self, tmp_path):
        report = build_report(self._seeded(tmp_path), now=_NOW)
        assert report.db_present is True

    def test_open_debt_rows_carry_owner_and_age_in_pinned_order(self, tmp_path):
        report = build_report(self._seeded(tmp_path), now=_NOW)
        # α pins list_open_debt's `opened_at, test_id` ordering as contractual because
        # ι prints this list; relied on directly rather than re-sorted here.
        assert [r.debt.test_id for r in report.open_debt] == [
            'tests/test_a.py::test_one',
            'tests/test_b.py::test_two',
        ]
        assert [r.debt.owner_task_id for r in report.open_debt] == ['4000', '4001']
        assert report.open_debt[0].age == timedelta(days=4)
        assert report.open_debt[1].age == timedelta(days=1)

    def test_chains_cover_both_seeded_tests(self, tmp_path):
        report = build_report(self._seeded(tmp_path), now=_NOW)
        assert {c.test_id for c in report.chains} == {
            'tests/test_a.py::test_one',
            'tests/test_b.py::test_two',
        }
        by_id = {c.test_id: c for c in report.chains}
        assert by_id['tests/test_a.py::test_one'].occurrence_count == 6
        assert by_id['tests/test_a.py::test_one'].debt is not None
        assert by_id['tests/test_a.py::test_one'].debt.open_count == 3
        assert by_id['tests/test_a.py::test_one'].debt.prior_resolving_commit == 'cafe123'

    def test_all_three_counters_are_populated(self, tmp_path):
        report = build_report(self._seeded(tmp_path), now=_NOW)
        # 3 unconfirmable + 7 confirmed == 10 observations, rate 0.3, over the floor of 8.
        assert report.gate_blind_by_call_site['merge_gate'].unconfirmable == 3
        assert report.gate_blind_by_call_site['merge_gate'].confirmed == 7
        assert report.gate_blind_by_call_site['merge_gate'].rate == pytest.approx(0.3)
        assert report.gate_blind_by_call_site['merge_gate'].sufficient is True
        assert report.gate_blind_by_call_site['merge_gate'].exceeds_threshold is True
        # Class 2: one recurrent (open_count 3), one over the 3d age bound.
        assert report.non_convergence.open_tests == 2
        assert report.non_convergence.recurrent_tests == 1
        assert report.non_convergence.over_age_tests == 1
        assert report.non_convergence.unowned_tests == 0
        # Class 3: one test suppressed six times is NOT systemic.
        assert report.systemic_by_call_site['merge_gate'].peak_distinct_tests == 1
        assert report.systemic_by_call_site['merge_gate'].exceeds_threshold is False

    def test_window_since_is_derived_from_now_and_window_hours(self, tmp_path):
        report = build_report(self._seeded(tmp_path), now=_NOW, window_hours=24)
        since = _parse_stamp(report.window_since)
        assert since == _NOW - timedelta(hours=24)

    def test_an_occurrence_older_than_the_window_is_excluded_from_the_counters(self, tmp_path):
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        seed_debt(db_path, test_id='tests/test_old.py::test_x',
                   opened_at='2026-01-01T00:00:00+00:00')
        # Far outside any window: 2025.
        seed_occurrence(db_path, test_id='tests/test_old.py::test_x',
                         observed_at='2025-01-01T00:00:00+00:00')
        report = build_report(db_path, now=_NOW, window_hours=168)
        assert report.gate_blind_by_call_site['merge_gate'].total == 0, 'a pre-window occurrence must not be counted'
        # ...but its test still resolves a debt row, so the chain remains visible.
        assert [c.test_id for c in report.chains] == ['tests/test_old.py::test_x']
        assert report.chains[0].debt is not None
        assert report.chains[0].occurrence_count == 0


class TestThresholdPlumbing:
    """Every threshold must actually be a PARAMETER, and must actually reach its counter.

    The module's headline design claim is that θ's ``FlakeLedgerConfig`` will pass its
    configured values through these same keyword arguments rather than re-deriving any
    counter at a second site (INV-5).  That claim is only worth anything if the keywords
    are wired: a dropped or swapped forward in ``build_report`` would pin every counter
    silently to its default while leaving the rest of this suite green, and silently
    pinning a configured threshold to a default is precisely the failure θ exists to
    avoid.  Every value below is distinct so a SWAP is caught, not just a drop.
    """

    def test_gate_blind_threshold_is_a_parameter(self):
        # 2 unconfirmable of 8 == 0.25, which the DEFAULT threshold (0.25, strict >) does
        # not exceed.  A lower configured threshold must flip it.
        rows = [_occ(verdict=FlakeVerdict.unconfirmable, row_id=i) for i in range(2)]
        rows += [_occ(row_id=10 + i) for i in range(6)]
        assert compute_gate_blind(rows).exceeds_threshold is False
        flipped = compute_gate_blind(rows, threshold=0.2)
        assert flipped.exceeds_threshold is True
        assert flipped.threshold == 0.2

    def test_gate_blind_min_observations_is_a_parameter(self):
        rows = [_occ(verdict=FlakeVerdict.unconfirmable, row_id=i) for i in range(8)]
        assert compute_gate_blind(rows).sufficient is True
        raised = compute_gate_blind(rows, min_observations=9)
        assert raised.sufficient is False
        assert raised.min_observations == 9
        # ...and an insufficient window cannot be OVER THRESHOLD, whatever the rate.
        assert raised.exceeds_threshold is False

    def test_gate_blind_window_hours_is_carried_for_the_render(self):
        assert compute_gate_blind([], window_hours=42).window_hours == 42

    def test_non_convergence_age_days_is_a_parameter(self):
        rows = [_debt(test_id='aged', opened_at='2026-08-06T12:00:00+00:00')]  # 4d at _NOW
        assert compute_non_convergence(rows, _NOW).over_age_tests == 1
        relaxed = compute_non_convergence(rows, _NOW, age_days=10)
        assert relaxed.over_age_tests == 0
        assert relaxed.age_threshold_days == 10

    def test_systemic_distinct_tests_is_a_parameter(self):
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x',
                 observed_at=f'2026-08-08T12:{i:02d}:00+00:00', row_id=i)
            for i in range(3)
        ]
        assert compute_systemic(rows).exceeds_threshold is False
        tightened = compute_systemic(rows, distinct_tests=3)
        assert tightened.exceeds_threshold is True
        assert tightened.threshold == 3

    def test_systemic_window_minutes_is_a_parameter(self):
        # Three tests 45m apart: a 60m window holds two, a 120m window holds all three.
        rows = [
            _occ(test_id=f'tests/test_{i}.py::test_x',
                 observed_at=(datetime(2026, 8, 8, 12, tzinfo=UTC)
                              + timedelta(minutes=45 * i)).isoformat(), row_id=i)
            for i in range(3)
        ]
        assert compute_systemic(rows, window_minutes=60).peak_distinct_tests == 2
        wider = compute_systemic(rows, window_minutes=120)
        assert wider.peak_distinct_tests == 3
        assert wider.window_minutes == 120

    def _seeded(self, tmp_path: Path) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        seed_debt(db_path, test_id='tests/test_a.py::test_one',
                   opened_at='2026-08-06T12:00:00+00:00')
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                         observed_at='2026-08-09T12:00:00+00:00')
        return db_path

    @staticmethod
    def _custom_report(db_path: Path) -> FlakeLedgerReport:
        """build_report with every threshold configured — all values distinct on purpose,
        so a SWAPPED forward shows up and not just a dropped one.  Spelled out rather
        than splatted from a dict so the keyword types stay checkable."""
        return build_report(
            db_path,
            now=_NOW,
            window_hours=23,
            age_days=11,
            gate_blind_threshold=0.77,
            gate_blind_min_observations=13,
            systemic_distinct_tests=17,
            systemic_window_minutes=19,
        )

    def _assert_forwarded(self, report: FlakeLedgerReport) -> None:
        assert report.gate_blind_by_call_site['merge_gate'].window_hours == 23
        assert report.gate_blind_by_call_site['merge_gate'].threshold == 0.77
        assert report.gate_blind_by_call_site['merge_gate'].min_observations == 13
        assert report.non_convergence.age_threshold_days == 11
        assert report.systemic_by_call_site['merge_gate'].threshold == 17
        assert report.systemic_by_call_site['merge_gate'].window_minutes == 19

    def test_build_report_forwards_every_threshold(self, tmp_path):
        self._assert_forwarded(self._custom_report(self._seeded(tmp_path)))

    def test_the_forward_survives_the_not_measured_paths(self, tmp_path):
        # The absent/unreadable exits build their counters separately, so an operator
        # must still be shown the thresholds they are being measured against — and θ
        # must not see a default it never configured.
        self._assert_forwarded(self._custom_report(tmp_path / 'nope' / 'runs.db'))
        corrupt = tmp_path / 'runs.db'
        corrupt.write_bytes(b'not a database')
        self._assert_forwarded(self._custom_report(corrupt))

    def test_a_forwarded_threshold_changes_the_verdict_not_just_the_label(self, tmp_path):
        # The seeded debt row is 4 days old: over the default 3d backstop, under a
        # configured 11d one.  A forward that dropped age_days would leave this at 1.
        db_path = self._seeded(tmp_path)
        assert build_report(db_path, now=_NOW).non_convergence.over_age_tests == 1
        assert self._custom_report(db_path).non_convergence.over_age_tests == 0


class TestConfiguredReport:
    """``build_configured_report`` is the ONE mapping from ``FlakeLedgerConfig`` leaves to
    ``build_report``'s keywords, shared by the health sweep and the CLI, so the operator
    report and the sweep can never disagree about what "over threshold" means."""

    _CFG = FlakeLedgerConfig(
        debt_age_escalate_days=1,
        gate_blind_rate_threshold=0.5,
        gate_blind_min_observations=2,
        gate_blind_window_hours=24,
        systemic_distinct_tests=2,
        systemic_window_minutes=30,
    )

    def _seeded(self, tmp_path: Path) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        seed_debt(db_path, test_id='tests/test_a.py::test_one',
                  opened_at=(_NOW - timedelta(days=2)).isoformat())
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                        observed_at=(_NOW - timedelta(hours=1)).isoformat())
        seed_occurrence(db_path, test_id='tests/test_b.py::test_two',
                        observed_at=(_NOW - timedelta(hours=30)).isoformat())
        return db_path

    def test_every_leaf_reaches_its_counter(self, tmp_path):
        report = build_configured_report(self._seeded(tmp_path), self._CFG, now=_NOW)
        assert report.non_convergence.age_threshold_days == 1
        assert report.non_convergence.over_age_tests == 1
        gate_blind = report.gate_blind_by_call_site['merge_gate']
        assert (gate_blind.threshold, gate_blind.min_observations, gate_blind.window_hours) == (
            0.5, 2, 24,
        )
        systemic = report.systemic_by_call_site['merge_gate']
        assert (systemic.threshold, systemic.window_minutes) == (2, 30)

    def test_the_read_is_bounded_by_the_configured_window(self, tmp_path):
        report = build_configured_report(self._seeded(tmp_path), self._CFG, now=_NOW)
        assert report.gate_blind_by_call_site['merge_gate'].total == 1
        assert report.window_since == (_NOW - timedelta(hours=24)).isoformat()

    def test_a_window_override_replaces_the_configured_window_for_the_read(self, tmp_path):
        report = build_configured_report(
            self._seeded(tmp_path), self._CFG, now=_NOW, window_hours=48,
        )
        assert report.gate_blind_by_call_site['merge_gate'].total == 2
        assert report.gate_blind_by_call_site['merge_gate'].window_hours == 48


class TestIsOverAge:
    """The public class-2 age predicate the health sweep shares with the renderer."""

    def test_strictly_greater_than_the_threshold(self):
        assert is_over_age(timedelta(days=3), 3) is False
        assert is_over_age(timedelta(days=3, seconds=1), 3) is True

    def test_an_unknown_age_is_never_over_age(self):
        assert is_over_age(None, 0) is False


class TestDegradeBranches:
    """The documented "this should be unreachable" paths — pinned, not assumed."""

    def test_an_unrecognised_verdict_inflates_neither_bucket_nor_the_denominator(self):
        # record_flake_occurrence coerces on the way in, so this should be unreachable —
        # but a row of unknown meaning in the DENOMINATOR would understate the rate,
        # which is the dangerous direction for a blindness counter.
        rows = [
            _occ(verdict=FlakeVerdict.unconfirmable, row_id=1),
            _occ(verdict=FlakeVerdict.passes_in_isolation, row_id=2),
            _occ(verdict='wat', row_id=3),
        ]
        counter = compute_gate_blind(rows)
        assert counter.unconfirmable == 1
        assert counter.confirmed == 1
        assert counter.total == 2, 'an unknown verdict must not reach the denominator'
        assert counter.rate == pytest.approx(0.5)

    def test_an_unrecognised_verdict_is_not_systemic_either(self):
        assert compute_systemic([_occ(verdict='wat', row_id=1)]).peak_distinct_tests == 0

    def test_an_unrecognised_call_site_stays_visible_under_its_own_key(self):
        # 'merge-gate' is not 'merge_gate'.  Folding it into a neighbour would silently
        # move counts between sites; dropping it would delete an observation.
        chains = build_chains(
            [_occ(test_id='t', call_site='merge-gate', row_id=1),
             _occ(test_id='t', call_site=FlakeCallSite.merge_gate, row_id=2)],
            [],
            lambda t: None,
        )
        assert chains[0].call_site_counts == {'merge-gate': 1, 'merge_gate': 1}
        assert chains[0].occurrence_count == 2
        rendered = render_report(_report(chains=chains))
        assert 'merge-gate=1' in rendered, rendered

    def test_a_non_positive_occurrence_limit_is_rejected_not_silently_truncated(self, tmp_path):
        # α clamps to max(0, limit) and returns [], so `0 >= 0` used to mark the report
        # TRUNCATED — rendering "no occurrences in window" and "PARTIAL window" on the
        # same page.  A zero-row cap is no measurement at all, so it is refused.
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        for limit in (0, -1):
            with pytest.raises(ValueError, match='occurrence_limit must be positive'):
                build_report(db_path, now=_NOW, occurrence_limit=limit)

    def test_the_limit_is_validated_before_the_absent_db_guard(self, tmp_path):
        # Otherwise the bug is invisible for exactly the projects with no ledger yet.
        with pytest.raises(ValueError):
            build_report(tmp_path / 'nope' / 'runs.db', now=_NOW, occurrence_limit=0)


class TestReadAmplification:
    """One report must not fan out into one ledger connection per test.

    Every ``read_debt`` goes through α's ``_open``, which opens a fresh connection,
    applies the durability pragmas (including a ``journal_mode=WAL`` switch) and runs
    ``executescript(_SCHEMA)`` — against the same live ``runs.db`` the merge lane holds
    a 5s busy timeout on.  A per-test lookup therefore costs far more than a SELECT, and
    the open rows it would re-fetch are already in hand from ``list_open_debt``.
    """

    RESOLVED = 'tests/test_resolved_00.py::test_x'

    def _seeded(self, tmp_path: Path, *, between_cycles: int = 1) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        for name in ('a', 'b', 'c'):
            seed_debt(db_path, test_id=f'tests/test_{name}.py::test_x',
                       opened_at='2026-08-09T12:00:00+00:00', owner_task_id='4000')
            seed_occurrence(db_path, test_id=f'tests/test_{name}.py::test_x',
                             observed_at='2026-08-09T13:00:00+00:00')
        # BETWEEN CYCLES: resolved, so absent from list_open_debt — the one case that
        # genuinely needs a debt read the open-row scan cannot serve.  Parametrized by
        # COUNT because the acceptance is precisely that the ledger connection count
        # does NOT move with it.
        for i in range(between_cycles):
            test_id = f'tests/test_resolved_{i:02d}.py::test_x'
            seed_debt(db_path, test_id=test_id,
                       opened_at='2026-08-07T12:00:00+00:00',
                       resolved_at='2026-08-08T12:00:00+00:00', open_count=2,
                       prior_resolved_at='2026-08-01T12:00:00+00:00',
                       prior_resolving_commit='c0ffee')
            seed_occurrence(db_path, test_id=test_id,
                             observed_at='2026-08-09T14:00:00+00:00')
        return db_path

    def test_open_debt_rows_are_not_re_read_per_test(self, tmp_path, monkeypatch):
        """ONE batched call, carrying exactly the between-cycles remainder.

        Two claims in one assertion: the three OPEN rows are still served from the
        single ``list_open_debt`` scan (so they never reach the ledger a second time),
        and what is left over is fetched as ONE batch rather than N lookups.
        """
        import orchestrator.flake_report as report_module

        calls: list[list[str]] = []
        real = report_module.read_debt_many

        def _counting(db_path, test_ids):
            ids = list(test_ids)
            calls.append(ids)
            return real(db_path, ids)

        # Patched on flake_report, not flake_ledger: this module binds the name at
        # import time, so patching the source module would not intercept the call.
        monkeypatch.setattr(report_module, 'read_debt_many', _counting)

        build_report(self._seeded(tmp_path), now=_NOW)

        assert len(calls) == 1, f'expected one batched read, got {len(calls)}: {calls}'
        assert sorted(calls[0]) == [self.RESOLVED], calls[0]

    def test_ledger_connection_count_is_constant_in_test_count(self, tmp_path, monkeypatch):
        """THE ACCEPTANCE, pinned as an integer: O(1) ledger connections, not O(N).

        Deliberately NOT a wall-clock threshold.  The evidence behind this task is a
        timing measurement (0.187s vs 0.029s over 400 tests), but any duration bound
        would be flaky under CI load and tuned to one observed output rather than
        derived.  The connection COUNT is the mechanism that timing measures, it is
        deterministic, and it states the acceptance literally.

        Two fixture sizes are compared rather than an absolute number asserted, so the
        test survives a reader being added to or removed from ``build_report``.
        """
        counts: list[int] = []
        sizes = (3, 30)
        for n in sizes:
            db_path = self._seeded(tmp_path / f'n{n}', between_cycles=n)

            opened: list = []
            real_connect = sqlite3.connect

            def _recording(*args, _opened=opened, _real=real_connect, **kwargs):
                _opened.append(args)
                return _real(*args, **kwargs)

            monkeypatch.setattr(sqlite3, 'connect', _recording)
            report = build_report(db_path, now=_NOW)
            monkeypatch.undo()

            # The fixture really does differ in test count — otherwise the two counts
            # would agree trivially and the assertion below would prove nothing.
            assert len(report.chains) == 3 + n
            counts.append(len(opened))

        assert counts[0] == counts[1], (
            f'ledger connections scale with test count: {sizes[0]} tests -> {counts[0]}, '
            f'{sizes[1]} tests -> {counts[1]}'
        )
        # ...and the constant is genuinely a constant, not merely equal: fewer
        # connections than there are between-cycles tests is the "not O(N)" claim
        # itself, so the bound is derived rather than tuned.
        assert counts[1] < sizes[1], counts

    def test_the_between_cycles_chain_is_still_complete(self, tmp_path):
        # The batching must not cost the resolved-row lookup that makes a chain readable
        # across cycles — the PRD's motivating case is a test between de-flake tasks.
        # Every prior-cycle field is checked, not just `resolved_at`: the report prints
        # the whole cycle, and a batched reader that dropped one would still satisfy a
        # `resolved_at`-only assertion.
        report = build_report(self._seeded(tmp_path), now=_NOW)
        by_id = {c.test_id: c for c in report.chains}
        resolved = by_id[self.RESOLVED]
        assert resolved.debt is not None
        assert resolved.debt.resolved_at == '2026-08-08T12:00:00+00:00'
        assert resolved.debt.open_count == 2
        assert resolved.debt.prior_resolved_at == '2026-08-01T12:00:00+00:00'
        assert resolved.debt.prior_resolving_commit == 'c0ffee'
        # ...and the open rows still resolve to their own debt, from the list already read.
        assert by_id['tests/test_a.py::test_x'].debt is not None
        assert by_id['tests/test_a.py::test_x'].debt.resolved_at is None

    def test_chains_group_occurrences_once_rather_than_re_scanning_per_test(self):
        # Grouping is a single pass, so a test's occurrences must still land under that
        # test and nowhere else even when the input is interleaved and out of order.
        rows = [
            _occ(test_id=f'tests/test_{i % 3}.py::test_x',
                 observed_at=f'2026-08-08T12:{i:02d}:00+00:00', row_id=i)
            for i in range(9)
        ]
        chains = build_chains(list(reversed(rows)), [], lambda t: None)
        assert {c.test_id: c.occurrence_count for c in chains} == {
            'tests/test_0.py::test_x': 3,
            'tests/test_1.py::test_x': 3,
            'tests/test_2.py::test_x': 3,
        }


class TestReadOnlyContract:
    """The report must never write — including never PROVISIONING a DB it finds absent."""

    def test_an_absent_ledger_is_not_provisioned(self, tmp_path):
        # α's readers all route through `_open`, which does
        # `parent.mkdir(parents=True, exist_ok=True)` -> connect (which CREATES the
        # file) -> `executescript(_SCHEMA)`.  So an unguarded "read-only" report would
        # provision data/orchestrator/runs.db plus WAL sidecars as a side effect of
        # PRINTING.  Neither the file nor its parent exists here.
        db_path = tmp_path / 'project' / 'data' / 'orchestrator' / 'runs.db'
        assert not db_path.parent.exists()

        build_report(db_path, now=_NOW)

        assert not db_path.exists(), 'the report must not create the ledger DB'
        assert not db_path.parent.exists(), 'the report must not create data/orchestrator/'
        assert not (tmp_path / 'project' / 'data' / 'orchestrator' / 'runs.db-wal').exists()
        assert not (tmp_path / 'project' / 'data' / 'orchestrator' / 'runs.db-shm').exists()

    def test_an_absent_ledger_reports_absence_honestly(self, tmp_path):
        db_path = tmp_path / 'project' / 'data' / 'orchestrator' / 'runs.db'
        report = build_report(db_path, now=_NOW)
        assert report.db_present is False
        assert report.open_debt == []
        assert report.chains == []
        # Absence must not render as a healthy 0.0 rate — that is exactly the silent
        # degradation the PRD exists to end.
        assert report.gate_blind_by_call_site['merge_gate'].rate is None
        assert report.gate_blind_by_call_site['merge_gate'].sufficient is False

    def test_the_report_module_binds_no_write_entry_point(self):
        # A direct structural check on the read-only contract, and the one that survives
        # `from x import y` binding: if a future edit imports a writer into this module,
        # this fails immediately rather than waiting for a call site to exercise it.
        import orchestrator.flake_report as report_module

        for writer in _WRITERS:
            assert not hasattr(report_module, writer), (
                f'flake_report must not bind the write entry point {writer}'
            )

    def test_build_report_succeeds_with_every_writer_booby_trapped(self, tmp_path, monkeypatch):
        # Plain SYNC raisers even though open_debt/resolve_debt are `async def`: the
        # assertion is that they are never AWAITED, so an AsyncMock would only be needed
        # if the code under test were expected to await them — precisely what this
        # forbids.  A sync raiser also fails louder if one is called and not awaited.
        def _boom(*args, **kwargs):
            raise AssertionError('the read-only report reached a ledger WRITE entry point')

        for writer in _WRITERS:
            monkeypatch.setattr(f'orchestrator.flake_ledger.{writer}', _boom)

        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        seed_debt(db_path, test_id='tests/test_a.py::test_one',
                   opened_at='2026-08-09T12:00:00+00:00')
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                         observed_at='2026-08-09T13:00:00+00:00')

        report = build_report(db_path, now=_NOW)
        assert report.db_present is True
        assert len(report.open_debt) == 1
        assert report.gate_blind_by_call_site['merge_gate'].total == 1


class TestUnreadableLedger:
    """A ledger that could not be READ must never render as a ledger that is HEALTHY.

    α's readers are B12 entry points: they swallow every exception, log a warning and
    return ``[]``.  The CLI echoes only the rendered string, so that warning reaches
    nobody — which means a corrupt, truncated or lock-contended runs.db would otherwise
    print "(no open debt) … status: ok" over a database nothing ever read.  That is the
    same silent degradation the absent-DB guard exists to prevent, one layer down.
    """

    def _corrupt(self, tmp_path: Path) -> Path:
        db_path = tmp_path / 'runs.db'
        db_path.write_bytes(b'this is definitely not a sqlite database\n' * 32)
        return db_path

    def _tableless(self, tmp_path: Path) -> Path:
        """A runs.db that exists but has never had the flake ledger written into it.

        Not a hypothetical: ``run_store.py`` owns this same file for the orchestrator's
        own events, so every project that has ever run the orchestrator without the
        flake subsystem writing is in exactly this state.
        """
        db_path = tmp_path / 'runs.db'
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute('CREATE TABLE runs (id INTEGER PRIMARY KEY)')
            conn.commit()
        finally:
            conn.close()
        return db_path

    def test_a_corrupt_ledger_is_reported_as_unreadable(self, tmp_path):
        report = build_report(self._corrupt(tmp_path), now=_NOW)
        assert report.db_present is True
        assert report.measured is False

    def test_a_corrupt_ledger_does_not_render_as_healthy(self, tmp_path):
        rendered = render_report(build_report(self._corrupt(tmp_path), now=_NOW))
        assert 'UNREADABLE' in rendered, rendered
        assert 'NOT a measurement' in rendered, rendered
        # The specific lie this prevents: three "status: ok" lines over a database that
        # was never read.
        assert 'status: ok' not in rendered, rendered

    def test_a_runs_db_with_no_flake_tables_says_so(self, tmp_path):
        report = build_report(self._tableless(tmp_path), now=_NOW)
        assert report.db_present is True
        assert report.db_status == LEDGER_NO_TABLES
        assert report.measured is False
        rendered = render_report(report)
        assert 'NO FLAKE TABLES' in rendered, rendered
        assert 'status: ok' not in rendered, rendered

    def test_a_tableless_runs_db_is_never_given_the_flake_schema(self, tmp_path):
        # α's `_open` runs `executescript(_SCHEMA)` on EVERY read, so an unguarded
        # "read-only" report would CREATE flake_debt/flake_occurrence inside a live
        # project's runs.db as a side effect of printing.  Reading is not schema
        # migration; ι does neither.
        db_path = self._tableless(tmp_path)
        build_report(db_path, now=_NOW)
        conn = sqlite3.connect(str(db_path))
        try:
            names = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()}
        finally:
            conn.close()
        assert names == {'runs'}, names

    def test_an_absent_ledger_is_also_not_a_measurement(self, tmp_path):
        report = build_report(tmp_path / 'nope' / 'runs.db', now=_NOW)
        assert report.db_status == LEDGER_ABSENT
        assert report.measured is False
        assert 'status: ok' not in render_report(report)

    def test_a_healthy_ledger_still_reads_as_measured(self, tmp_path):
        # The guard must not turn every report into a caveat: a real ledger measures.
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                         observed_at='2026-08-09T12:00:00+00:00')
        report = build_report(db_path, now=_NOW)
        assert report.db_status == LEDGER_OK
        assert report.measured is True
        rendered = render_report(report)
        assert 'UNREADABLE' not in rendered, rendered
        assert 'NOT a measurement' not in rendered, rendered
        assert 'status: ok' in rendered, rendered

    def test_probe_classifies_each_state(self, tmp_path):
        good, tableless, corrupt = (tmp_path / n for n in ('good', 'tableless', 'corrupt'))
        for d in (good, tableless, corrupt):
            d.mkdir()
        ensure_schema(good / 'runs.db')
        assert probe_ledger(good / 'runs.db') == LEDGER_OK
        assert probe_ledger(self._tableless(tableless)) == LEDGER_NO_TABLES
        assert probe_ledger(self._corrupt(corrupt)) == LEDGER_UNREADABLE

    def test_the_command_surfaces_an_unreadable_ledger(self, tmp_path):
        # End to end: the CLI prints only the rendered string, so if the banner is not in
        # the render the operator gets a clean bill of health over a broken database.
        import yaml

        project = tmp_path
        cfg = project / 'dark-factory-orchestrator.yaml'
        cfg.write_text(yaml.dump({'project_root': str(project)}))
        db_path = project / 'data' / 'orchestrator' / 'runs.db'
        db_path.parent.mkdir(parents=True)
        db_path.write_bytes(b'not a database at all')

        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        assert 'UNREADABLE' in result.output, result.output
        assert 'status: ok' not in result.output, result.output


class TestTruncationHonesty:
    """A limit-capped read must not silently yield a rate over an unknown window."""

    def _seed_n(self, tmp_path: Path, n: int) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        for i in range(n):
            seed_occurrence(db_path, test_id=f'tests/test_{i}.py::test_x',
                             observed_at=f'2026-08-09T12:00:{i:02d}+00:00')
        return db_path

    def test_a_filled_limit_marks_the_counter_truncated(self, tmp_path):
        db_path = self._seed_n(tmp_path, 10)
        report = build_report(db_path, now=_NOW, occurrence_limit=5)
        assert report.gate_blind_by_call_site['merge_gate'].truncated is True

    def test_a_limit_above_the_row_count_is_not_truncated(self, tmp_path):
        db_path = self._seed_n(tmp_path, 10)
        report = build_report(db_path, now=_NOW, occurrence_limit=500)
        assert report.gate_blind_by_call_site['merge_gate'].truncated is False

    def test_the_render_caveats_a_truncated_window(self, tmp_path):
        # α's read_occurrences docstring: "a count over a limit-capped read is a count
        # over an unknown window, and dividing by it is meaningless".  A silently-wrong
        # rate is worse than a caveated one, so the caveat must reach the operator.
        db_path = self._seed_n(tmp_path, 10)
        rendered = render_report(build_report(db_path, now=_NOW, occurrence_limit=5))
        caveats = [ln for ln in rendered.splitlines() if 'TRUNCATED' in ln]
        assert caveats, rendered
        assert 'PARTIAL' in caveats[0], caveats

    def test_an_untruncated_render_carries_no_caveat(self, tmp_path):
        db_path = self._seed_n(tmp_path, 10)
        rendered = render_report(build_report(db_path, now=_NOW, occurrence_limit=500))
        # Scanned per-line and case-sensitively on purpose: the db_path printed in the
        # header sits under pytest's tmp_path, whose directory name embeds this test's
        # own name — a bare `'truncated' not in rendered.lower()` matches the word
        # "untruncated" in that path and fails against a perfectly correct render.
        assert not [ln for ln in rendered.splitlines() if 'TRUNCATED' in ln], rendered


def _report(
    *,
    db_present: bool = True,
    open_debt: list[DebtReportRow] | None = None,
    chains: list | None = None,
    gate_blind_by_call_site: dict[str, GateBlindCounter] | None = None,
    non_convergence: NonConvergenceCounter | None = None,
    systemic_by_call_site: dict[str, SystemicCounter] | None = None,
) -> FlakeLedgerReport:
    """A hand-built report object — the render tests need no DB."""
    return FlakeLedgerReport(
        db_path=Path('/proj/data/orchestrator/runs.db'),
        db_present=db_present,
        generated_at=_NOW,
        window_since='2026-08-03T12:00:00+00:00' if db_present else None,
        open_debt=open_debt or [],
        chains=chains or [],
        gate_blind_by_call_site=gate_blind_by_call_site or {'merge_gate': compute_gate_blind([])},
        non_convergence=non_convergence or compute_non_convergence([], _NOW),
        systemic_by_call_site=systemic_by_call_site or {'merge_gate': compute_systemic([])},
    )


_ALL_CALL_SITES = {m.value for m in FlakeCallSite}


def _seed_merge_gate(db_path: Path) -> None:
    """Ten merge-gate observations: 3 unconfirmable, 5 passes of one test, 2 fails."""
    for i in range(3):
        seed_occurrence(db_path, test_id=UNKNOWN_TEST_ID,
                         observed_at=f'2026-08-09T0{i}:00:00+00:00',
                         verdict=FlakeVerdict.unconfirmable)
    for i in range(5):
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                         observed_at=f'2026-08-09T1{i}:00:00+00:00')
    for i in range(2):
        seed_occurrence(db_path, test_id='tests/test_b.py::test_two',
                         observed_at=f'2026-08-09T2{i}:00:00+00:00',
                         verdict=FlakeVerdict.fails_in_isolation)


def _seed_offline_lane(db_path: Path) -> None:
    """Ten lane observations: 6 unconfirmable, and 4 distinct tests cleared in one hour."""
    for i in range(6):
        seed_occurrence(db_path, test_id=UNKNOWN_TEST_ID,
                         observed_at=f'2026-08-09T0{i}:30:00+00:00',
                         verdict=FlakeVerdict.unconfirmable,
                         call_site=FlakeCallSite.offline_lane)
    for i in range(4):
        seed_occurrence(db_path, test_id=f'tests/test_lane.py::test_{i}',
                         observed_at=f'2026-08-09T15:0{i}:00+00:00',
                         call_site=FlakeCallSite.offline_lane)


def _ledger(tmp_path: Path, name: str, *seeders) -> Path:
    db_path = tmp_path / name / 'runs.db'
    db_path.parent.mkdir(parents=True)
    ensure_schema(db_path)
    for seed in seeders:
        seed(db_path)
    return db_path


def _blocks(rendered: str) -> dict[str, list[str]]:
    """The HEALTH COUNTERS section's per-call-site blocks, keyed by call site, in order."""
    blocks: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in rendered.splitlines():
        if line.startswith('  call site ') and line.endswith(':'):
            current = blocks.setdefault(line.removeprefix('  call site ').removesuffix(':'), [])
        elif not line.startswith('    '):
            current = None
        elif current is not None:
            current.append(line.strip())
    return blocks


class TestPerCallSiteCounters:
    """Gate-blind and systemic are counted per stored call site (offline-lane PRD D6):
    lane rows must not move the merge gate's numbers, and a call site that has never
    written is a different fact from one with nothing in the window."""

    def test_lane_rows_leave_the_merge_gates_counters_as_they_were(self, tmp_path):
        merge_only = build_report(_ledger(tmp_path, 'm', _seed_merge_gate), now=_NOW)
        both = build_report(
            _ledger(tmp_path, 'b', _seed_merge_gate, _seed_offline_lane), now=_NOW,
        )

        assert both.gate_blind_by_call_site['merge_gate'] == (
            merge_only.gate_blind_by_call_site['merge_gate']
        )
        assert both.systemic_by_call_site['merge_gate'] == (
            merge_only.systemic_by_call_site['merge_gate']
        )
        lane = both.gate_blind_by_call_site['offline_lane']
        assert (lane.unconfirmable, lane.confirmed, lane.total) == (6, 4, 10)
        assert lane.exceeds_threshold is True
        lane_systemic = both.systemic_by_call_site['offline_lane']
        assert (lane_systemic.peak_distinct_tests, lane_systemic.exceeds_threshold) == (4, True)
        for report in (merge_only, both):
            assert set(report.gate_blind_by_call_site) >= _ALL_CALL_SITES
            assert set(report.gate_blind_by_call_site) == set(report.systemic_by_call_site)

    def test_an_off_vocabulary_call_site_keeps_its_own_key(self, tmp_path):
        def _misspelled(db_path: Path) -> None:
            seed_occurrence(db_path, test_id='t', observed_at='2026-08-09T12:00:00+00:00',
                             call_site='merge-gate')

        report = build_report(_ledger(tmp_path, 'x', _misspelled), now=_NOW)

        assert report.gate_blind_by_call_site['merge-gate'].total == 1
        assert report.gate_blind_by_call_site['merge_gate'].total == 0
        assert report.systemic_by_call_site['merge-gate'].peak_distinct_tests == 1

    def test_an_empty_ledger_still_reports_the_merge_gate(self, tmp_path):
        report = build_report(_ledger(tmp_path, 'e'), now=_NOW)

        assert 'merge_gate' in report.gate_blind_by_call_site
        assert set(report.systemic_by_call_site) == _ALL_CALL_SITES

    def test_non_convergence_is_not_partitioned(self, tmp_path):
        report = build_report(_ledger(tmp_path, 'n', _seed_merge_gate), now=_NOW)

        assert isinstance(report.non_convergence, NonConvergenceCounter)

    def test_one_block_per_call_site_in_sorted_order(self, tmp_path):
        rendered = render_report(
            build_report(_ledger(tmp_path, 'b', _seed_merge_gate, _seed_offline_lane), now=_NOW),
        )

        headers = [ln for ln in rendered.splitlines() if ln.startswith('  call site ')]
        assert headers == [f'  call site {key}:' for key in sorted(_ALL_CALL_SITES)]

    def test_a_never_written_call_site_says_so(self, tmp_path):
        blocks = _blocks(render_report(
            build_report(_ledger(tmp_path, 'm', _seed_merge_gate), now=_NOW),
        ))

        assert blocks['offline_lane'] == ['no rows ever written from this call site']
        assert 'no rows ever written from this call site' not in blocks['merge_gate']

    def test_a_call_site_with_only_old_rows_is_not_never_written(self, tmp_path):
        def _old_lane_row(db_path: Path) -> None:
            seed_occurrence(db_path, test_id='t', observed_at='2025-01-01T00:00:00+00:00',
                             call_site=FlakeCallSite.offline_lane)

        blocks = _blocks(render_report(build_report(_ledger(tmp_path, 'o', _old_lane_row), now=_NOW)))

        assert 'no occurrences in window' in blocks['offline_lane']
        assert 'no rows ever written from this call site' not in blocks['offline_lane']

    def test_an_unmeasured_report_claims_nothing_about_history(self, tmp_path):
        rendered = render_report(build_report(tmp_path / 'nope' / 'runs.db', now=_NOW))
        blocks = _blocks(rendered)

        assert set(blocks) == _ALL_CALL_SITES
        for lines in blocks.values():
            assert 'status: not measured (no ledger reading)' in lines, lines
        assert 'no rows ever written' not in rendered

    def test_a_truncated_read_warns_once(self, tmp_path):
        def _many(db_path: Path) -> None:
            for i in range(10):
                seed_occurrence(db_path, test_id=f't{i}', observed_at=f'2026-08-09T12:00:{i:02d}+00:00',
                                 call_site=FlakeCallSite.offline_lane if i % 2 else FlakeCallSite.merge_gate)

        rendered = render_report(
            build_report(_ledger(tmp_path, 't', _many), now=_NOW, occurrence_limit=5),
        )

        assert len([ln for ln in rendered.splitlines() if 'TRUNCATED' in ln]) == 1, rendered

    @pytest.mark.parametrize(
        ('gate_blind_keys', 'systemic_keys'),
        [({'offline_lane'}, {'offline_lane'}), ({'merge_gate'}, {'merge_gate', 'offline_lane'})],
        ids=['no-merge-gate', 'differing-keys'],
    )
    def test_the_report_refuses_maps_that_break_the_partition(
        self, gate_blind_keys, systemic_keys,
    ):
        with pytest.raises(ValueError, match='merge_gate|offline_lane'):
            _report(
                gate_blind_by_call_site={k: compute_gate_blind([]) for k in gate_blind_keys},
                systemic_by_call_site={k: compute_systemic([]) for k in systemic_keys},
            )


class TestRenderReport:
    """render_report's operator-facing contract."""

    def test_three_section_headings_are_present(self):
        rendered = render_report(_report()).upper()
        assert 'OPEN DEBT' in rendered
        assert 'RECURRENCE CHAIN' in rendered
        assert 'HEALTH COUNTER' in rendered

    def test_an_open_row_shows_test_id_owner_and_age(self):
        # INV-7 is discharged by an owner AND a bound both being operator-visible.
        row = DebtReportRow(debt=_debt(test_id='tests/test_a.py::test_one',
                                       owner_task_id='3552'), age=timedelta(days=2, hours=3))
        rendered = render_report(_report(open_debt=[row]))
        assert 'tests/test_a.py::test_one' in rendered
        assert '3552' in rendered
        assert '2d 3h' in rendered

    def test_a_missing_owner_renders_loudly_not_as_a_blank_cell(self):
        # A debt row with no owner means a flaky test is silently no longer blocking
        # anything and nobody owns fixing it (§5.7/§5.9) — the single most consequential
        # state this report can encounter.  A blank cell would render the breach as
        # missing data instead of as the breach it is.
        row = DebtReportRow(debt=_debt(test_id='orphan', owner_task_id=None),
                            age=timedelta(days=1))
        rendered = render_report(_report(open_debt=[row]))
        breach_lines = [ln for ln in rendered.splitlines() if 'orphan' in ln]
        assert breach_lines, rendered
        assert 'NO OWNER' in breach_lines[0].upper(), breach_lines

    def test_an_unparseable_opened_at_renders_unknown_not_zero(self):
        row = DebtReportRow(debt=_debt(test_id='badclock', opened_at='not-a-date'), age=None)
        line = [ln for ln in render_report(_report(open_debt=[row])).splitlines()
                if 'badclock' in ln][0]
        assert 'unknown' in line, line
        assert '0d 0h' not in line, line

    def test_the_over_age_marker_and_the_summary_never_disagree(self):
        # One predicate, two renderings on the SAME page: the per-row OVER-AGE marker and
        # the over_age=N summary.  Pinned against a NON-DEFAULT threshold, which is the
        # case that used to be able to drift — the renderer compared independently, so it
        # agreed with the counter only by coincidence.
        rows = [_debt(test_id='old', open_count=1), _debt(test_id='young', open_count=1)]
        nc = compute_non_convergence(
            [_debt(test_id='old', opened_at='2026-08-01T12:00:00+00:00'),
             _debt(test_id='young', opened_at='2026-08-06T12:00:00+00:00')],
            _NOW,
            age_days=5,
        )
        rendered = render_report(_report(
            open_debt=[DebtReportRow(debt=rows[0], age=timedelta(days=9)),
                       DebtReportRow(debt=rows[1], age=timedelta(days=4))],
            non_convergence=nc,
        ))
        marked = [ln for ln in rendered.splitlines() if 'OVER-AGE' in ln]
        assert nc.over_age_tests == 1
        assert len(marked) == nc.over_age_tests, rendered
        assert 'old' in marked[0], marked
        assert 'over_age=1' in rendered, rendered

    def test_a_future_dated_row_warns_and_never_renders_a_negative_age(self):
        nc = compute_non_convergence(
            [_debt(test_id='skewed', opened_at='2026-08-11T12:00:00+00:00')], _NOW
        )
        rendered = render_report(_report(
            open_debt=[DebtReportRow(debt=_debt(test_id='skewed'), age=timedelta(hours=-24))],
            non_convergence=nc,
        ))
        row_line = [ln for ln in rendered.splitlines() if 'skewed' in ln][0]
        assert 'future-dated' in row_line, row_line
        assert '-1d' not in row_line and '-2d' not in row_line, row_line
        # And the counter says it out loud, because a future-dated row can never reach
        # the age backstop.
        assert 'FUTURE-DATED' in rendered, rendered

    def test_a_chain_shows_its_cycle_fields_and_call_site_split(self):
        chain = build_chains(
            [
                _occ(test_id='chronic', call_site=FlakeCallSite.chronic_marker, row_id=1),
                _occ(test_id='chronic', call_site=FlakeCallSite.merge_gate, row_id=2,
                     observed_at='2026-08-08T13:00:00+00:00'),
                _occ(test_id='chronic', call_site=FlakeCallSite.main_probe, row_id=3,
                     observed_at='2026-08-08T14:00:00+00:00'),
            ],
            [],
            lambda t: _debt(test_id='chronic', open_count=7,
                            prior_resolved_at='2026-07-25T00:00:00+00:00',
                            prior_resolving_commit='deadbee'),
        )
        rendered = render_report(_report(chains=chain))
        assert 'chronic' in rendered
        assert '7' in rendered
        assert '2026-07-25' in rendered
        assert 'deadbee' in rendered
        # κ's signal must stay distinguishable from the two gates.
        assert 'chronic_marker' in rendered
        assert 'merge_gate' in rendered
        assert 'main_probe' in rendered

    def test_insufficient_observations_is_said_not_a_rate(self):
        two = [_occ(verdict=FlakeVerdict.unconfirmable, row_id=1), _occ(row_id=2)]
        rendered = render_report(_report(gate_blind_by_call_site={'merge_gate': compute_gate_blind(two)}))
        assert 'insufficient observations' in rendered.lower(), rendered

    def test_a_none_rate_renders_as_n_a_never_zero(self):
        rendered = render_report(_report(gate_blind_by_call_site={'merge_gate': compute_gate_blind([])}))
        # Matched on the full phrase, not a bare 'rate': the header's "generated_at"
        # contains that substring and would otherwise be picked as the rate line.
        rate_lines = [ln for ln in rendered.splitlines() if 'unconfirmable rate' in ln.lower()]
        assert rate_lines, rendered
        assert 'n/a' in rate_lines[0].lower(), rate_lines
        assert '0.00' not in rate_lines[0], rate_lines

    def test_all_three_counters_print(self):
        rendered = render_report(_report()).lower()
        assert 'gate blind' in rendered
        assert 'non-convergence' in rendered
        assert 'systemic' in rendered

    def test_an_empty_report_says_so_explicitly(self):
        rendered = render_report(_report()).lower()
        assert rendered.strip(), 'an empty report must not render as an empty string'
        assert 'no open debt' in rendered, rendered
        assert 'no occurrences' in rendered, rendered

    def test_render_is_byte_deterministic(self):
        report = _report(open_debt=[DebtReportRow(debt=_debt(), age=timedelta(days=1))])
        assert render_report(report) == render_report(report)

    def test_the_db_path_is_stated_and_absence_is_explicit(self):
        assert '/proj/data/orchestrator/runs.db' in render_report(_report())
        absent = render_report(_report(db_present=False)).lower()
        assert 'no ledger' in absent or 'not present' in absent, absent


class TestFlakeLedgerCommand:
    """`orchestrator flake-ledger` end to end.  All sync — the command runs its own event
    loop for the live owner read.

    A test whose ledger has an owned open row reads that owner over the real McpSession
    wire, so it carries ``real_mcp_session``: against :class:`StubMcpServer`, or against
    the null sentinel, which is all the default fused-memory URL ever reaches here.
    """

    @pytest.fixture(autouse=True)
    def _fused_memory_unreachable(self, monkeypatch):
        # The default fused_memory.url is the LIVE server; the null sentinel refuses at
        # once with no retry window (mcp_lifecycle.fm_session).
        monkeypatch.setenv('ORCH_FUSED_MEMORY__URL', FM_NULL_SENTINEL_URL)

    def _project(self, tmp_path: Path, *, seed: bool = True) -> tuple[Path, Path]:
        """Write a config YAML pointing at a tmp project; optionally seed its ledger.

        The project root IS ``tmp_path``, not a ``tmp_path/project`` subdir.  conftest's
        autouse ``_isolate_orch_config`` pins ``ORCH_PROJECT_ROOT`` to ``tmp_path``, and
        ``settings_customise_sources`` (config.py:4635) orders ``env_settings`` AHEAD of
        the YAML source — so a nested root would be silently overridden and the command
        would resolve its ledger path somewhere this fixture never seeded.  Writing the
        same value into the YAML keeps config and env in agreement, which is exactly the
        arrangement that fixture's docstring prescribes for config-loading tests.  Do
        not unset the env var: the pin is a deliberate isolation guard that stops tests
        writing scheduler state into the live tree.
        """
        import yaml

        project = tmp_path
        # Config at the project root — CLAUDE.md's canonical
        # <project_root>/dark-factory-orchestrator.yaml layout.
        cfg = project / 'dark-factory-orchestrator.yaml'
        cfg.write_text(yaml.dump({'project_root': str(project)}))
        if seed:
            db_path = project / 'data' / 'orchestrator' / 'runs.db'
            db_path.parent.mkdir(parents=True)
            ensure_schema(db_path)
            seed_debt(db_path, test_id='tests/test_a.py::test_one',
                       opened_at='2026-08-06T12:00:00+00:00', owner_task_id='4242')
            seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                             observed_at='2026-08-09T12:00:00+00:00')
        return cfg, project

    def test_the_command_is_registered(self):
        assert 'flake-ledger' in main.commands

    @pytest.mark.real_mcp_session
    def test_it_prints_the_report_and_exits_zero(self, tmp_path):
        cfg, _ = self._project(tmp_path)
        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        assert 'OPEN DEBT' in result.output, result.output
        assert 'RECURRENCE CHAINS' in result.output, result.output
        assert 'HEALTH COUNTERS' in result.output, result.output
        assert 'tests/test_a.py::test_one' in result.output, result.output
        assert '4242' in result.output, result.output

    def test_no_config_and_no_env_exits_one_with_an_error(self, tmp_path, monkeypatch):
        # OPERATIONS.md §3's no-auto-discovery rule: the orchestrator never guesses the
        # target project from cwd, and this command is no exception.
        monkeypatch.delenv('ORCH_CONFIG_PATH', raising=False)
        result = CliRunner().invoke(main, ['flake-ledger'])
        assert result.exit_code == 1, result.output
        assert 'Error:' in result.output, result.output

    def test_a_project_with_no_data_dir_is_never_provisioned(self, tmp_path):
        cfg, project = self._project(tmp_path, seed=False)
        assert not (project / 'data').exists()
        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        assert 'NO LEDGER' in result.output, result.output
        assert not (project / 'data' / 'orchestrator' / 'runs.db').exists(), result.output
        assert not (project / 'data').exists(), result.output

    @pytest.mark.real_mcp_session
    def test_every_writer_booby_trapped_and_the_command_still_succeeds(
        self, tmp_path, monkeypatch
    ):
        # cli.py lazy-imports inside command bodies, so patching at the SOURCE module
        # path is what actually intercepts.  Plain sync raisers even though
        # open_debt/resolve_debt are `async def`: the assertion is that they are never
        # awaited, which an AsyncMock would only be needed to permit.
        def _boom(*args, **kwargs):
            raise AssertionError('the flake-ledger command reached a ledger WRITE path')

        for writer in _WRITERS:
            monkeypatch.setattr(f'orchestrator.flake_ledger.{writer}', _boom)
        cfg, _ = self._project(tmp_path)
        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output

    @pytest.mark.real_mcp_session
    def test_it_reads_the_owners_from_the_configured_fused_memory(self, tmp_path, monkeypatch):
        def tools(name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
            return {'statuses': {'4242': 'done'}}

        cfg, project = self._project(tmp_path)
        with StubMcpServer(stateful=False, tools=tools) as fused_memory:
            monkeypatch.setenv('ORCH_FUSED_MEMORY__URL', fused_memory.url)
            result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        (row,) = [ln for ln in lines if 'tests/test_a.py::test_one' in ln and 'owner=' in ln]
        assert 'owner=4242 *** OWNER DONE, DEBT CYCLE NOT CLOSED' in row, row
        assert [ln for ln in lines if 'owner liveness: read live (1 owner(s))' in ln], lines
        calls = [
            r.body['params'] for r in fused_memory.requests
            if isinstance(r.body, dict) and r.body.get('method') == 'tools/call'
        ]
        assert [
            (c['name'], c['arguments']['project_root'], c['arguments']['ids']) for c in calls
        ] == [('get_statuses', str(project), ['4242'])]

    def test_it_reports_against_the_configured_thresholds(self, tmp_path):
        import yaml

        cfg, project = self._project(tmp_path, seed=False)
        cfg.write_text(yaml.dump({
            'project_root': str(project),
            'flake_ledger': {'debt_age_escalate_days': 5, 'gate_blind_rate_threshold': 0.4},
        }))
        db_path = project / 'data' / 'orchestrator' / 'runs.db'
        db_path.parent.mkdir(parents=True)
        ensure_schema(db_path)
        # A call site that has never written a row renders no thresholds at all.
        seed_occurrence(db_path, test_id='tests/test_a.py::test_one',
                        observed_at=datetime.now(UTC).isoformat())
        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        assert 'age backstop 5d' in result.output, result.output
        assert 'threshold=0.40' in result.output, result.output

    @pytest.mark.real_mcp_session
    def test_an_unreachable_fused_memory_reads_as_read_failed(self, tmp_path):
        cfg, _ = self._project(tmp_path)
        result = CliRunner().invoke(main, ['flake-ledger', '--config', str(cfg)])
        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        assert [ln for ln in lines if 'owner liveness: READ FAILED' in ln], result.output
        (row,) = [ln for ln in lines if 'tests/test_a.py::test_one' in ln and 'owner=' in ln]
        assert 'owner=4242' in row, row
        assert 'invariant breach' not in row, row


def _seed_due(
    db_path: Path,
    *,
    test_id: str,
    enqueued_at: str,
    observed_at: str = '2026-08-10T11:00:00+00:00',
) -> None:
    """Insert one flake_debt_due item with raw sqlite3 (never through enqueue_debt)."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            'INSERT INTO flake_debt_due '
            '(test_id, project_id, observed_at, call_site, head, observing_task_id, '
            ' context, enqueued_at, next_attempt_at) '
            "VALUES (?, 'dark_factory', ?, 'merge_gate', NULL, NULL, '{}', ?, ?)",
            (test_id, observed_at, enqueued_at, enqueued_at),
        )
        conn.commit()
    finally:
        conn.close()


class TestDueListInTheReport:
    """Task 6934: an ownerless row whose test has an item on the due list is a filing
    still PENDING, not a breach; and one line states the due list's size and age."""

    def _ledger(self, tmp_path: Path) -> Path:
        db_path = tmp_path / 'runs.db'
        ensure_schema(db_path)
        return db_path

    def _line(self, rendered: str, needle: str) -> str:
        (line,) = [ln for ln in rendered.splitlines() if needle in ln]
        return line

    def test_an_unowned_row_with_an_item_reads_filing_pending_since_its_oldest_item(
        self, tmp_path: Path,
    ) -> None:
        db_path = self._ledger(tmp_path)
        seed_debt(db_path, test_id='pending', opened_at='2026-08-10T11:00:00+00:00',
                   owner_task_id=None)
        _seed_due(db_path, test_id='pending', enqueued_at='2026-08-10T11:50:00+00:00',
                  observed_at='2026-08-10T11:00:01+00:00')
        _seed_due(db_path, test_id='pending', enqueued_at='2026-08-10T11:40:00+00:00')

        report = build_report(db_path, now=_NOW)

        assert report.open_debt[0].pending_since == '2026-08-10T11:40:00+00:00'
        line = self._line(render_report(report), '  pending  ')
        assert 'filing pending since 2026-08-10T11:40:00+00:00' in line, line
        assert 'NO OWNER' not in line.upper(), line

    def test_an_unowned_row_with_no_item_still_renders_the_breach(self, tmp_path: Path) -> None:
        db_path = self._ledger(tmp_path)
        seed_debt(db_path, test_id='orphan', opened_at='2026-08-10T11:00:00+00:00',
                   owner_task_id=None)
        _seed_due(db_path, test_id='someone-else', enqueued_at='2026-08-10T11:40:00+00:00')

        line = self._line(render_report(build_report(db_path, now=_NOW)), '  orphan  ')

        assert '*** NO OWNER (invariant breach) ***' in line, line

    def test_an_owned_row_renders_its_owner_even_with_an_item(self, tmp_path: Path) -> None:
        db_path = self._ledger(tmp_path)
        seed_debt(db_path, test_id='owned', opened_at='2026-08-10T11:00:00+00:00',
                   owner_task_id='4242')
        _seed_due(db_path, test_id='owned', enqueued_at='2026-08-10T11:40:00+00:00')

        line = self._line(render_report(build_report(db_path, now=_NOW)), '  owned  ')

        assert 'owner=4242' in line and 'pending' not in line, line

    def test_an_empty_due_list_says_so(self, tmp_path: Path) -> None:
        rendered = render_report(build_report(self._ledger(tmp_path), now=_NOW))

        assert 'due list: empty' in rendered.splitlines(), rendered

    def test_the_due_line_gives_the_count_and_the_oldest_age_within_the_bound(
        self, tmp_path: Path,
    ) -> None:
        db_path = self._ledger(tmp_path)
        _seed_due(db_path, test_id='a', enqueued_at='2026-08-10T11:45:00+00:00')
        _seed_due(db_path, test_id='b', enqueued_at='2026-08-10T11:50:00+00:00')

        line = self._line(render_report(build_report(db_path, now=_NOW)), 'due list:')

        assert line == 'due list: 2 item(s), oldest enqueued 2026-08-10T11:45:00+00:00 (age 0d 0h)'

    def test_the_due_line_flags_an_item_past_the_bound(self, tmp_path: Path) -> None:
        db_path = self._ledger(tmp_path)
        _seed_due(db_path, test_id='a', enqueued_at='2026-08-10T09:00:00+00:00')

        line = self._line(render_report(build_report(db_path, now=_NOW)), 'due list:')

        assert line == (
            'due list: 1 item(s), oldest enqueued 2026-08-10T09:00:00+00:00 (age 0d 3h)'
            ' — PAST THE 30-MINUTE BOUND'
        )

    def test_an_unread_due_list_is_unreadable_and_an_unmeasured_ledger_is_not_measured(
        self, tmp_path: Path,
    ) -> None:
        assert 'due list: UNREADABLE' in render_report(_report()).splitlines()
        absent = build_report(tmp_path / 'nope' / 'runs.db', now=_NOW)
        assert 'due list: not measured' in render_report(absent).splitlines()
