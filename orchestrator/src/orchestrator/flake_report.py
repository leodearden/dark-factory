"""Flake ledger operator report (plans/flake-ledger-prd.md, task ι) — the READ path.

This is PRD §1 surface 3: the one surface in the flake subsystem an operator can run
without wondering what it changed.  It aggregates the ledger written by task α
(:mod:`orchestrator.flake_ledger`) into three outputs — open debt, per-test recurrence
chains, and the three §5.6 health counters, gate-blind and systemic per call site — and
renders them as text.

BINDING CONTRACT — READ ONLY.  Nothing in this module opens debt, files a task,
resolves anything, or escalates.  All ledger DATA comes from α's public READ API
(``list_open_debt`` / ``read_occurrences`` / ``read_debt_many`` / ``summarize_due`` /
``read_call_sites_written``);
the only SQL of its
own is :func:`probe_ledger`'s single ``sqlite_master`` SELECT, which mutates strictly
less than those readers do (no DDL, no journal-mode pragma).  The only read outside the
ledger is :func:`corroborate_owners`' caller-supplied ``get_statuses`` read of the open
rows' owners, and it writes nothing.  One consequence is not
obvious and is enforced by :func:`build_report`'s guards: α's readers PROVISION on read
(``_open`` does ``parent.mkdir`` → ``connect`` → ``executescript(_SCHEMA)``), so calling
one against a project that has no ledger would create ``data/orchestrator/runs.db`` plus
its WAL sidecars as a side effect of PRINTING a report — and calling one against a
``runs.db`` that has no flake tables yet would CREATE those tables in it.  Absence and
unreadability are therefore both established BEFORE any read, and reported honestly
rather than papered over by a freshly-provisioned empty result.

NOT-A-MEASUREMENT IS ITS OWN STATE.  α's readers are B12 entry points: they swallow
every exception, warn, and return ``[]``.  A corrupt, truncated, or lock-contended
ledger therefore hands this module the same empty lists a healthy quiet one does, and a
report that could not tell them apart would print "(no open debt) … status: ok" over a
database it never actually read — the exact silent degradation the absent-DB guard
exists to prevent, one layer down.  :func:`probe_ledger` classifies the file first and
:func:`render_report` says loudly when the counters are not a measurement.

THRESHOLDS ARE PARAMETERS, not hardcoded comparisons.  The ``DEFAULT_*`` constants below
are read off ``FlakeLedgerConfig``'s code defaults (PRD §10), and every counter function
takes them as keyword arguments.  :func:`build_configured_report` passes a configured
``FlakeLedgerConfig`` into these same functions for both the CLI and the health sweep,
instead of re-deriving any counter at a second site — INV-5 (no-lockstep-duplication) is
the failure mode this PRD exists to fix, and two sites computing one rate slightly
differently is exactly how it recurs.

LAYERING.  Aggregation and rendering are not storage, so they do not live in α's module.
:func:`render_report` returns a string and imports no ``click``; the CLI command only
echoes it — the same split as ``eval-list-fixtures`` →
``evals.task_sampler.format_stratification_table``.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

from shared.task_statuses import OwnerLiveness, owner_liveness

from orchestrator.config import FlakeLedgerConfig
from orchestrator.flake_ledger import (
    DUE_ITEM_STALE_AFTER,
    DUE_ITEM_STALE_MINUTES,
    UNKNOWN_TEST_ID,
    DebtRow,
    DueSummary,
    FlakeCallSite,
    FlakeOccurrenceRow,
    FlakeVerdict,
    list_open_debt,
    read_call_sites_written,
    read_debt_many,
    read_occurrences,
    summarize_due,
)

# --- PRD §10 defaults --------------------------------------------------------
#
# Their one home is orchestrator.config.FlakeLedgerConfig; read off its code defaults.
_CODE_DEFAULTS = FlakeLedgerConfig()

# §5.6 class 2 BACKSTOP: an open debt row older than this is over age.
DEFAULT_DEBT_AGE_ESCALATE_DAYS = _CODE_DEFAULTS.debt_age_escalate_days

# §5.6 class 1: unconfirmable / (unconfirmable + confirmed) above this rate is
# "the gate has gone blind" ...
DEFAULT_GATE_BLIND_RATE_THRESHOLD = _CODE_DEFAULTS.gate_blind_rate_threshold

# ... but only once the window carries at least this many observations, so the class
# cannot fire on 1-of-2.
DEFAULT_GATE_BLIND_MIN_OBSERVATIONS = _CODE_DEFAULTS.gate_blind_min_observations

# The window the class-1 rate is computed over.
DEFAULT_GATE_BLIND_WINDOW_HOURS = _CODE_DEFAULTS.gate_blind_window_hours

# §5.6 class 3: this many DISTINCT tests suppressed inside one window is systemic
# host pressure, not N independent flaky tests.
DEFAULT_SYSTEMIC_DISTINCT_TESTS = _CODE_DEFAULTS.systemic_distinct_tests
DEFAULT_SYSTEMIC_WINDOW_MINUTES = _CODE_DEFAULTS.systemic_window_minutes

# The occurrence read is bounded (``flake_occurrence`` is append-only and unpruned by
# design — α's module docstring, §11 Q1).  A read that fills this limit is surfaced as
# truncated rather than silently yielding a rate over an unknown window.
DEFAULT_OCCURRENCE_READ_LIMIT = 20000

# An interactive report must not ride out fused-memory's ~120s restart retry window.
DEFAULT_OWNER_READ_BUDGET_SECS = 15.0


# --- ledger reachability -----------------------------------------------------
#
# Four states, because collapsing them is how a report starts lying.  α's readers
# collapse the last three into "[]" all on their own (B12: swallow, warn, return empty),
# and the CLI prints only the rendered string, so that warning reaches nobody.

# No runs.db at this path at all.
LEDGER_ABSENT = 'absent'
# A readable SQLite database carrying both flake tables — the only state in which the
# counters below are an actual measurement.
LEDGER_OK = 'ok'
# A readable SQLite database with no flake tables: the orchestrator's own runs.db exists
# (run_store.py owns that file too) but nothing has ever written the flake ledger into it.
LEDGER_NO_TABLES = 'no_flake_tables'
# The file would not open, or would not answer a trivial query: corrupt, truncated,
# mid-write, or locked beyond the connection timeout.
LEDGER_UNREADABLE = 'unreadable'


def probe_ledger(db_path: Path) -> str:
    """Classify the ledger file at *db_path* — one of the ``LEDGER_*`` states above.

    Call only for a path that EXISTS: this opens the file read-write (as α's readers do),
    so a probe of an absent path would create it.

    The probe is one ``sqlite_master`` SELECT.  It deliberately does NOT run
    ``PRAGMA quick_check``/``integrity_check``, which walk the whole database — this is
    an interactive operator command and ``runs.db`` reaches hundreds of megabytes in
    production (``analyze_modules.py`` measures 136MB).  A header-level corruption or a
    lock the connection cannot get past both surface on the first query anyway, which is
    the failure this needs to catch: not "is every page sound" but "did we actually read
    this database, or are the empty lists downstream a lie".

    Distinguishing :data:`LEDGER_NO_TABLES` from :data:`LEDGER_UNREADABLE` matters twice
    over.  It is the common benign case (a project whose orchestrator has run but whose
    flake ledger has never been written), so folding it into "unreadable" would cry wolf
    — and routing it AWAY from α's readers is what stops the read-only report from
    running ``executescript(_SCHEMA)`` against a live ``runs.db`` and creating the flake
    tables in it.
    """
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name IN ('flake_debt', 'flake_occurrence')"
            ).fetchall()
        finally:
            conn.close()
    except Exception:
        # Deliberately broad: sqlite3 raises DatabaseError for a corrupt header,
        # OperationalError for a lock or a permission problem, and the honest answer to
        # every one of them is the same — this is not a measurement.
        return LEDGER_UNREADABLE
    if {'flake_debt', 'flake_occurrence'} <= {row[0] for row in rows}:
        return LEDGER_OK
    return LEDGER_NO_TABLES


def _parse_stamp(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 ledger stamp to an aware UTC datetime, or ``None``.

    A naive value is assumed UTC and gets the tzinfo ATTACHED, never
    ``.astimezone()`` — mirroring :func:`flake_ledger._canonicalize_utc`, where
    ``.astimezone()`` on a naive datetime would apply the HOST's local offset and
    silently shift the stamp by the dispatcher's timezone.

    Returns ``None`` (never raises) on a malformed or missing stamp.  α's own
    ``_normalize_observed_at`` raises by design and is private, so ι cannot reuse it;
    this is the single spelling of the naive-means-UTC rule for the whole report.
    Degrading to ``None`` rather than to zero is the safe direction: an unparseable
    ``opened_at`` rendered as ``0d`` would make a stale debt row look brand new and
    silently suppress it from the age backstop, whereas ``unknown`` is visibly wrong.
    One bad row must also not take down the report — a read path an operator cannot
    rely on is worse than a caveated one.
    """
    if raw is None:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_age(delta: timedelta | None) -> str:
    """Render an age as a compact ``'Nd Nh'`` string; ``None`` renders as unknown.

    ``None`` must NOT render as ``'0d 0h'``: those two states mean opposite things to
    an operator (a brand-new row vs. a row whose clock could not be read at all).

    A NEGATIVE age — a row stamped in the future — gets its own marker for the same
    reason, and this is not hypothetical: α accepts wire-supplied ``observed_at`` /
    ``opened_at`` stamps from remote discriminator hosts, so any clock skew between such
    a host and the dispatcher lands here.  Python's floor semantics on ``//`` and ``%``
    would otherwise render an hour in the future as ``'-1d 23h'`` and a day-and-an-hour
    as ``'-2d 23h'`` — values wrong in the specific way that invites an operator to try
    to interpret them.
    """
    if delta is None:
        return '(unknown age)'
    if delta < timedelta(0):
        return '(future-dated)'
    total_hours = int(delta.total_seconds() // 3600)
    return f'{total_hours // 24}d {total_hours % 24}h'


def is_over_age(age: timedelta | None, age_days: int) -> bool:
    """The §5.6 class-2 age BACKSTOP predicate — the ONE site this comparison is spelled.

    Both the ``over_age=N`` summary and the per-row ``OVER-AGE`` marker on the same page
    come from here, and so does the health sweep's class-2 backstop.  The summary and the
    marker previously compared independently, which is INV-5's failure mode in
    miniature: they agreed only by coincidence, and a single later change (an inclusive
    bound, a per-test threshold) would have desynchronised a row's marker from the count
    of marked rows in the same render.

    Strictly greater: a row opened exactly *age_days* ago has not yet EXCEEDED the bound.
    An unknown age is NOT over age — see :func:`_parse_stamp` on why degrading to unknown
    beats degrading to a number.
    """
    return age is not None and age > timedelta(days=age_days)


# --- §5.6 class 1: the gate has gone blind ----------------------------------


@dataclass(frozen=True)
class GateBlindCounter:
    """The unconfirmable RATE over a window, plus everything needed to read it honestly.

    ``rate`` is ``None`` — never ``0.0`` — when ``total`` is zero, and ``sufficient``
    is separate from ``exceeds_threshold`` so the renderer can say "insufficient
    observations" rather than "below threshold".  Those two states mean opposite things
    to an operator: one is "the gate looks fine", the other is "we cannot tell".
    """

    unconfirmable: int
    confirmed: int
    total: int
    rate: float | None
    threshold: float
    min_observations: int
    sufficient: bool
    exceeds_threshold: bool
    window_hours: int
    truncated: bool


def compute_gate_blind(
    occurrences: Sequence[FlakeOccurrenceRow],
    *,
    threshold: float = DEFAULT_GATE_BLIND_RATE_THRESHOLD,
    min_observations: int = DEFAULT_GATE_BLIND_MIN_OBSERVATIONS,
    window_hours: int = DEFAULT_GATE_BLIND_WINDOW_HOURS,
    truncated: bool = False,
) -> GateBlindCounter:
    """Count ``unconfirmable`` against confirmed verdicts over *occurrences*.

    Rows carrying the ``UNKNOWN_TEST_ID`` sentinel are COUNTED, deliberately: an
    unconfirmable observation that resolved no node-ids is the entire class-1 signal
    (§5.6 — "6 unconfirmable lines sat at INFO for a month"), so filtering it out
    because it names no test would delete the measurement.

    Verdicts are bucketed on :class:`FlakeVerdict` members, never on bare string
    literals, so a typo cannot silently split a bucket.  An unrecognised verdict string
    should be unreachable (``record_flake_occurrence`` coerces on the way in) but is
    excluded from BOTH buckets and from ``total`` if it ever appears — inflating the
    denominator with rows of unknown meaning would understate the rate, which is the
    dangerous direction for a blindness counter.
    """
    unconfirmable = 0
    confirmed = 0
    for row in occurrences:
        if row.verdict == FlakeVerdict.unconfirmable:
            unconfirmable += 1
        elif row.verdict in (FlakeVerdict.passes_in_isolation, FlakeVerdict.fails_in_isolation):
            confirmed += 1
    total = unconfirmable + confirmed
    rate = (unconfirmable / total) if total else None
    sufficient = total >= min_observations
    return GateBlindCounter(
        unconfirmable=unconfirmable,
        confirmed=confirmed,
        total=total,
        rate=rate,
        threshold=threshold,
        min_observations=min_observations,
        sufficient=sufficient,
        exceeds_threshold=sufficient and rate is not None and rate > threshold,
        window_hours=window_hours,
        truncated=truncated,
    )


# --- §5.6 class 2: the de-flake cycle is not converging ----------------------


@dataclass(frozen=True)
class OwnerStatuses:
    """One successful live read of the open rows' owners.  An id the read omitted is a
    corroborated absence, so it classifies ``CLOSED``."""

    statuses: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'statuses', MappingProxyType(dict(self.statuses)))

    def liveness(self, owner_task_id: str) -> OwnerLiveness:
        return owner_liveness(self.statuses.get(owner_task_id))


@dataclass(frozen=True)
class OwnerReadFailed:
    """The owner read produced nothing, so no verdict on any owner is made."""

    error: str


@dataclass(frozen=True)
class NonConvergenceCounter:
    """Open debt that is not resolving: recurrence, age, and unowned rows."""

    open_tests: int
    recurrent_tests: int
    over_age_tests: int
    unowned_tests: int
    unparseable_opened_at: int
    oldest_age: timedelta | None
    age_threshold_days: int
    # A row stamped in the FUTURE — the same fact as an unparseable stamp (this row's
    # clock cannot be trusted), reached by a different route: α accepts wire-supplied
    # stamps from remote hosts, so skew between such a host and the dispatcher lands
    # here.  Counted separately because the two have different fixes.
    future_dated: int = 0
    # Owned rows whose owner reads DONE / cancelled-or-gone; None = owners not read.
    owner_done_tests: int | None = None
    owner_closed_tests: int | None = None


def _terminal_owner_counts(
    open_debt_rows: Sequence[DebtRow],
    owner_statuses: OwnerStatuses | None,
) -> tuple[int | None, int | None]:
    """(DONE, CLOSED) owned-row counts, or ``(None, None)`` when the owners were not read."""
    if owner_statuses is None:
        return None, None
    verdicts = [
        owner_statuses.liveness(row.owner_task_id)
        for row in open_debt_rows
        if row.owner_task_id
    ]
    return verdicts.count(OwnerLiveness.DONE), verdicts.count(OwnerLiveness.CLOSED)


def compute_non_convergence(
    open_debt_rows: Sequence[DebtRow],
    now: datetime,
    *,
    age_days: int = DEFAULT_DEBT_AGE_ESCALATE_DAYS,
    owner_statuses: OwnerStatuses | None = None,
) -> NonConvergenceCounter:
    """Summarise open debt against §5.6's class-2 triggers.

    READING THE TWO TRIGGERS (§5.6): ``recurrent_tests`` (``open_count > 1``) is the
    PRIMARY signal — a test that has been in debt more than once has already had a fix
    that did not hold.  ``over_age_tests`` is only the BACKSTOP.  The PRD's "0 of 35
    de-flake tasks ever exceeded 3 days" figure must NOT be read as evidence the
    backstop is inert: §2 records that it is survivorship-filtered over CLOSED tasks,
    so the rows it would have caught are precisely the ones missing from the sample.

    ``unowned_tests`` counts open rows with no ``owner_task_id`` — a live §5.9 invariant
    breach, and the single most consequential state this report can encounter, because
    §5.7's suppression LANDS the merge: once a test is suppressed, nothing except the
    debt invariant keeps it visible at all.  Counting it (and rendering it loudly) is a
    READ of the ledger; ι files nothing.  An owner that *owner_statuses* reads DONE or
    cancelled/gone is the same §5.9 breach, since no live task owns the test; those are
    counted separately (``owner_done_tests`` / ``owner_closed_tests``) because the
    remedies differ.

    An unparseable ``opened_at`` is counted in its own bucket and contributes to neither
    ``over_age_tests`` nor ``oldest_age``, so a row whose clock cannot be read is
    visibly unknown rather than silently brand-new.
    """
    recurrent = 0
    over_age = 0
    unowned = 0
    unparseable = 0
    future_dated = 0
    oldest: timedelta | None = None
    for row in open_debt_rows:
        if row.open_count > 1:
            recurrent += 1
        if row.owner_task_id is None:
            unowned += 1
        opened = _parse_stamp(row.opened_at)
        if opened is None:
            unparseable += 1
            continue
        age = now - opened
        if age < timedelta(0):
            future_dated += 1
        # Shared with the renderer's per-row marker, so the count and the marked rows
        # can never disagree — see :func:`is_over_age`.
        if is_over_age(age, age_days):
            over_age += 1
        if oldest is None or age > oldest:
            oldest = age
    owner_done, owner_closed = _terminal_owner_counts(open_debt_rows, owner_statuses)
    return NonConvergenceCounter(
        open_tests=len(open_debt_rows),
        recurrent_tests=recurrent,
        over_age_tests=over_age,
        unowned_tests=unowned,
        unparseable_opened_at=unparseable,
        oldest_age=oldest,
        age_threshold_days=age_days,
        future_dated=future_dated,
        owner_done_tests=owner_done,
        owner_closed_tests=owner_closed,
    )


# --- §5.6 class 3: systemic host pressure -----------------------------------


@dataclass(frozen=True)
class SystemicCounter:
    """The peak number of DISTINCT tests suppressed inside any one window."""

    peak_distinct_tests: int
    peak_window_start: str | None
    peak_window_psi: float | None
    exceeds_threshold: bool
    threshold: int
    window_minutes: int


def compute_systemic(
    occurrences: Sequence[FlakeOccurrenceRow],
    *,
    distinct_tests: int = DEFAULT_SYSTEMIC_DISTINCT_TESTS,
    window_minutes: int = DEFAULT_SYSTEMIC_WINDOW_MINUTES,
) -> SystemicCounter:
    """Find the busiest suppression window and report its distinct-test count.

    §5.6's discriminator between class 2 and class 3 is DISTINCTNESS, not volume: one
    test suppressed six times in an hour is a single non-converging test, while six
    different tests suppressed in the same hour is the host, not the tests.  Counting
    distinct ``test_id``s per window is what keeps those two apart.

    Only ``passes_in_isolation`` rows count — a ``fails_in_isolation`` verdict is a real
    red, and folding those in would manufacture a pressure signal out of ordinary
    breakage.  Rows whose ``observed_at`` will not parse are dropped rather than being
    given a default position on the timeline.

    ``peak_window_psi`` is the max NON-NULL ``psi_cpu_some10`` in the peak window, and
    stays ``None`` when no row in it carried a reading.  α binds a missing PSI to SQL
    NULL specifically so it never becomes ``0.0``; rendering ``0.0`` here would say "the
    host was idle" when the truth is "the host was not measured".

    COMPLEXITY: O(n log n) — one sort, then a TWO-POINTER sweep in which each of the two
    indices only ever advances, so the window scan itself is O(n).  It was previously a
    per-event re-scan of the whole list, i.e. O(n²), justified by the caller's
    ``since``/``limit`` bound; that justification did not hold, because the module's own
    cap (:data:`DEFAULT_OCCURRENCE_READ_LIMIT`, 20000) admits a list large enough to
    stall an interactive CLI for tens of seconds with no output.  The ``since``/``limit``
    bound is still required — a count over an unbounded read is a count over an unknown
    window — but it is a HONESTY bound on the counters, never a licence for a quadratic
    scan.
    """
    window = timedelta(minutes=window_minutes)
    events: list[tuple[datetime, str, float | None]] = []
    for row in occurrences:
        if row.verdict != FlakeVerdict.passes_in_isolation:
            continue
        stamp = _parse_stamp(row.observed_at)
        if stamp is None:
            continue
        events.append((stamp, row.test_id, row.psi_cpu_some10))
    events.sort(key=lambda e: (e[0], e[1]))

    # `lo` is the first event at or after the candidate window start, `hi` one past the
    # last event at or before its (INCLUSIVE) end.  Candidate starts are taken in sorted
    # order, so both bounds are monotonically non-decreasing and neither pointer ever
    # rewinds.  `counts` is the live multiset of test_ids inside [lo, hi), maintained
    # incrementally, so `distinct` is available in O(1) per candidate window.
    counts: dict[str, int] = {}
    distinct = 0
    lo = 0
    hi = 0
    peak_count = 0
    peak_start: str | None = None
    peak_slice = (0, 0)
    for i in range(len(events)):
        start = events[i][0]
        end = start + window
        while hi < len(events) and events[hi][0] <= end:
            tid = events[hi][1]
            counts[tid] = counts.get(tid, 0) + 1
            if counts[tid] == 1:
                distinct += 1
            hi += 1
        # Strictly `<`, so events sharing this exact start stamp stay INSIDE the window —
        # the same inclusive-both-ends bound the per-event re-scan had.
        while lo < i and events[lo][0] < start:
            tid = events[lo][1]
            counts[tid] -= 1
            if counts[tid] == 0:
                del counts[tid]
                distinct -= 1
            lo += 1
        if distinct > peak_count:
            peak_count = distinct
            peak_start = start.isoformat()
            peak_slice = (lo, hi)

    # Deferred to here rather than maintained incrementally: a max is not removable from
    # a sliding window in O(1), and the peak window is needed exactly once.
    psis = [e[2] for e in events[peak_slice[0]:peak_slice[1]] if e[2] is not None]
    peak_psi = max(psis) if psis else None

    return SystemicCounter(
        peak_distinct_tests=peak_count,
        peak_window_start=peak_start,
        peak_window_psi=peak_psi,
        exceeds_threshold=peak_count >= distinct_tests,
        threshold=distinct_tests,
        window_minutes=window_minutes,
    )


# --- recurrence chains -------------------------------------------------------


@dataclass(frozen=True)
class ChainRow:
    """One test's recurrence chain: its debt cycle plus its windowed occurrences."""

    test_id: str
    debt: DebtRow | None
    occurrence_count: int
    call_site_counts: dict[str, int]
    last_observed_at: str | None


def _chain_universe(
    occurrences: Sequence[FlakeOccurrenceRow],
    open_debt_rows: Sequence[DebtRow],
) -> set[str]:
    """The set of test_ids a chain is built for — the ONE spelling of that union.

    :func:`build_chains` iterates it and :func:`build_report` pre-fetches debt for it,
    and those two sets must not merely happen to agree.  INV-5 (no-lockstep-duplication)
    is the failure this module's docstrings already name twice, and :func:`is_over_age`
    was extracted here for exactly this reason after a count and a per-row marker
    "agreed only by coincidence".  Spelled twice, a later change to the universe — say,
    including tests named only by a RESOLVED debt row — would desynchronise the
    pre-fetched set from the looked-up set, and the symptom would be a silently blank
    ``debt:`` line on a chain rather than an error.

    ``UNKNOWN_TEST_ID`` is excluded: a sentinel names no test, so it can own no chain —
    ``open_debt`` itself refuses it for the same reason.  It still counts toward the
    gate-blind rate, where it is the entire point.
    """
    universe: set[str] = {row.test_id for row in open_debt_rows}
    universe |= {row.test_id for row in occurrences if row.test_id != UNKNOWN_TEST_ID}
    return universe


def build_chains(
    occurrences: Sequence[FlakeOccurrenceRow],
    open_debt_rows: Sequence[DebtRow],
    debt_lookup: Callable[[str], DebtRow | None],
) -> list[ChainRow]:
    """Per-test chains over the UNION of open debt and windowed occurrences.

    The union is what makes the chain readable across cycles.  ``list_open_debt``
    filters on ``resolved_at IS NULL``, so a chain built from it alone goes blank
    exactly when a test is BETWEEN cycles — hiding the PRD's motivating case
    (``test_spawn_claude.py``, 7 de-flake tasks in 7 weeks) at the very moment each fix
    appears to have worked.  ``debt_lookup`` therefore reaches α's debt reader (today,
    :func:`build_report` backs it with a batched ``read_debt_many`` pre-fetch), which
    returns RESOLVED rows too (§5.2 retains them deliberately, because the recurrence
    trigger reads them).

    Including tests that have occurrences but NO debt row is also what makes task κ's
    signal real: κ's acceptance check is that a ``CHRONIC-FLAKY`` marker with no JSONL
    present produces an occurrence that appears in THIS REPORT and no second de-flake
    task, which requires the report to show occurrences carrying no debt.

    ``UNKNOWN_TEST_ID`` is excluded: a sentinel names no test, so it can own no chain —
    ``open_debt`` itself refuses it for exactly this reason.  It still counts toward the
    gate-blind rate, where it is the entire point.

    ``call_site_counts`` is keyed on :class:`FlakeCallSite` values, so ``chronic_marker``
    stays visible beside ``merge_gate`` and ``main_probe`` rather than hiding inside a
    single per-test total — which is what would leave κ with no way to demonstrate its
    signal, and would let θ's future per-site rates be derived a second, divergent way.

    Ordering is deterministic — highest ``open_count`` first, then ``test_id`` — because
    the rendered report must be byte-stable.

    COMPLEXITY: occurrences are grouped by ``test_id`` in ONE pass and then indexed.  The
    earlier form re-filtered the whole occurrence list once per test in the universe,
    which is O(tests × occurrences) — quietly the dominant cost on exactly the ledger
    this report is for, since a chronically flaky suite grows in BOTH factors at once.
    """
    by_test: dict[str, list[FlakeOccurrenceRow]] = {}
    for row in occurrences:
        by_test.setdefault(row.test_id, []).append(row)

    chains: list[ChainRow] = []
    for test_id in _chain_universe(occurrences, open_debt_rows):
        mine = by_test.get(test_id, ())
        counts: dict[str, int] = {}
        for row in mine:
            # Bucket on the enum's value where the string is a known member, so an
            # unrecognised call_site stays visible under its own key instead of being
            # dropped or folded into a neighbour.
            try:
                key = FlakeCallSite(row.call_site).value
            except ValueError:
                key = row.call_site
            counts[key] = counts.get(key, 0) + 1
        stamps = [row.observed_at for row in mine]
        chains.append(
            ChainRow(
                test_id=test_id,
                debt=debt_lookup(test_id),
                occurrence_count=len(mine),
                call_site_counts=counts,
                last_observed_at=max(stamps) if stamps else None,
            )
        )
    chains.sort(key=lambda c: (-(c.debt.open_count if c.debt else 0), c.test_id))
    return chains


# --- the assembled report ----------------------------------------------------


@dataclass(frozen=True)
class DebtReportRow:
    """One open debt row plus its computed age (``None`` when ``opened_at`` won't parse),
    and, when its test has items on the due list, the oldest item's ``enqueued_at``: the
    owner filing is pending, not missing."""

    debt: DebtRow
    age: timedelta | None
    pending_since: str | None = None


@dataclass(frozen=True)
class FlakeLedgerReport:
    """Everything the operator report prints, already aggregated.

    ``db_present`` is carried explicitly because "no ledger here" and "an empty ledger"
    are different facts, and α's readers cannot distinguish them: they PROVISION on
    read, so reading an absent DB would hand back an empty result set from a database
    this report had just created.

    The gate-blind and systemic counters are keyed by STORED ``call_site`` string, one
    entry for every :class:`FlakeCallSite` member and for any other spelling in the
    window, so a lane row can never move the merge gate's numbers.

    ``db_status`` carries the same distinction one layer down, for a file that IS present
    (see :func:`probe_ledger`).  :attr:`measured` is the single predicate every consumer
    should ask — including task θ, which must not act on counters that were never read.
    It defaults to :data:`LEDGER_OK` so a hand-built report (the render tests build them
    directly) means what it looks like it means.
    """

    db_path: Path
    db_present: bool
    generated_at: datetime
    window_since: str | None
    open_debt: list[DebtReportRow]
    chains: list[ChainRow]
    gate_blind_by_call_site: Mapping[str, GateBlindCounter]
    non_convergence: NonConvergenceCounter
    systemic_by_call_site: Mapping[str, SystemicCounter]
    db_status: str = LEDGER_OK
    due: DueSummary | None = None
    # Every call site that has EVER written a row; None = not read, so no
    # never-written claim is made.
    call_sites_written: frozenset[str] | None = None
    # The live read of the open rows' owners; None means the owners were not read.
    owner_read: OwnerStatuses | OwnerReadFailed | None = None

    def __post_init__(self) -> None:
        gate_blind, systemic = set(self.gate_blind_by_call_site), set(self.systemic_by_call_site)
        if gate_blind != systemic or FlakeCallSite.merge_gate.value not in gate_blind:
            raise ValueError(
                'the per-call-site counters must share one key set that includes '
                f'merge_gate; gate-blind keys {sorted(gate_blind)}, systemic keys '
                f'{sorted(systemic)}'
            )

    @property
    def measured(self) -> bool:
        """True only when the counters are an actual reading of an actual ledger."""
        return self.db_present and self.db_status == LEDGER_OK


def _group_by_call_site(
    occurrences: Sequence[FlakeOccurrenceRow],
) -> dict[str, list[FlakeOccurrenceRow]]:
    """*occurrences* by their STORED ``call_site``, uncoerced, so an off-vocabulary
    spelling stays visible under its own key instead of folding into a member."""
    groups: dict[str, list[FlakeOccurrenceRow]] = {}
    for row in occurrences:
        groups.setdefault(row.call_site, []).append(row)
    return groups


def _call_site_keys(groups: Mapping[str, object]) -> list[str]:
    """The one spelling of the counters' key universe: every member, plus any other
    stored spelling, sorted."""
    return sorted({m.value for m in FlakeCallSite} | groups.keys())


def _counters_by_call_site(
    occurrences: Sequence[FlakeOccurrenceRow],
    *,
    truncated: bool,
    window_hours: int,
    gate_blind_threshold: float,
    gate_blind_min_observations: int,
    systemic_distinct_tests: int,
    systemic_window_minutes: int,
) -> tuple[dict[str, GateBlindCounter], dict[str, SystemicCounter]]:
    """The gate-blind and systemic counters, computed once per call site over its own
    rows (an empty group for a call site with none in the window)."""
    groups = _group_by_call_site(occurrences)
    keys = _call_site_keys(groups)
    gate_blind = {
        key: compute_gate_blind(
            groups.get(key, []),
            threshold=gate_blind_threshold,
            min_observations=gate_blind_min_observations,
            window_hours=window_hours,
            truncated=truncated,
        )
        for key in keys
    }
    systemic = {
        key: compute_systemic(
            groups.get(key, []),
            distinct_tests=systemic_distinct_tests,
            window_minutes=systemic_window_minutes,
        )
        for key in keys
    }
    return gate_blind, systemic


def _unmeasured_report(
    db_path: Path,
    *,
    db_present: bool,
    db_status: str,
    now: datetime,
    window_hours: int,
    age_days: int,
    gate_blind_threshold: float,
    gate_blind_min_observations: int,
    systemic_distinct_tests: int,
    systemic_window_minutes: int,
) -> FlakeLedgerReport:
    """An empty report for a ledger that was never read — absent, tableless, unreadable.

    The counters are still built (from empty input) rather than left ``None``: every
    threshold the operator is being measured against stays visible, and
    :attr:`FlakeLedgerReport.measured` is what says the numbers are not a reading.
    """
    gate_blind, systemic = _counters_by_call_site(
        [],
        truncated=False,
        window_hours=window_hours,
        gate_blind_threshold=gate_blind_threshold,
        gate_blind_min_observations=gate_blind_min_observations,
        systemic_distinct_tests=systemic_distinct_tests,
        systemic_window_minutes=systemic_window_minutes,
    )
    return FlakeLedgerReport(
        db_path=db_path,
        db_present=db_present,
        db_status=db_status,
        generated_at=now,
        window_since=None,
        open_debt=[],
        chains=[],
        gate_blind_by_call_site=gate_blind,
        non_convergence=compute_non_convergence([], now, age_days=age_days),
        systemic_by_call_site=systemic,
    )


def build_report(
    db_path: Path,
    *,
    now: datetime | None = None,
    window_hours: int = DEFAULT_GATE_BLIND_WINDOW_HOURS,
    age_days: int = DEFAULT_DEBT_AGE_ESCALATE_DAYS,
    gate_blind_threshold: float = DEFAULT_GATE_BLIND_RATE_THRESHOLD,
    gate_blind_min_observations: int = DEFAULT_GATE_BLIND_MIN_OBSERVATIONS,
    systemic_distinct_tests: int = DEFAULT_SYSTEMIC_DISTINCT_TESTS,
    systemic_window_minutes: int = DEFAULT_SYSTEMIC_WINDOW_MINUTES,
    occurrence_limit: int = DEFAULT_OCCURRENCE_READ_LIMIT,
) -> FlakeLedgerReport:
    """Read the ledger at *db_path* and aggregate it into a :class:`FlakeLedgerReport`.

    All ledger DATA comes from α's public read API — ``list_open_debt`` /
    ``read_occurrences`` / ``read_debt_many`` / ``summarize_due`` /
    ``read_call_sites_written``; the only SQL of this module's own is
    :func:`probe_ledger`'s ``sqlite_master`` SELECT, which decides whether those readers
    are safe to call at all.  *now* defaults to the wall clock and is injectable so the
    whole report is deterministic under test.

    The occurrence read is bounded on BOTH axes: ``since`` (so the counters divide by a
    known window) and ``limit`` (because ``flake_occurrence`` is append-only and
    unpruned by design).  α's docstring is explicit that a count over a ``limit``-capped
    read is a count over an unknown window and dividing by it is meaningless, so a read
    that fills the limit is surfaced rather than silently yielding a rate.

    Raises:
        ValueError: if *occurrence_limit* is not positive.  α clamps a negative limit to
            ``max(0, limit)`` and returns ``[]``, which would sail straight past the
            truncation check (``0 >= 0``) and render "no occurrences in window" and
            "TRUNCATED … PARTIAL window" on the same page — two statements that cannot
            both be acted on.  A zero-row cap is not a small window, it is no measurement
            at all, and the caller that asked for one has a bug worth hearing about.
    """
    if occurrence_limit <= 0:
        raise ValueError(
            f'occurrence_limit must be positive, got {occurrence_limit}: a report over a '
            'zero-row cap is not a measurement'
        )
    now = now or datetime.now(UTC)

    # Shared by both not-a-measurement exits below, so the thresholds an operator is
    # being shown stay identical whichever guard fired.
    def _unmeasured(*, db_present: bool, db_status: str) -> FlakeLedgerReport:
        return _unmeasured_report(
            db_path,
            db_present=db_present,
            db_status=db_status,
            now=now,
            window_hours=window_hours,
            age_days=age_days,
            gate_blind_threshold=gate_blind_threshold,
            gate_blind_min_observations=gate_blind_min_observations,
            systemic_distinct_tests=systemic_distinct_tests,
            systemic_window_minutes=systemic_window_minutes,
        )

    # READ-ONLY GUARD — load-bearing, not defensive.  Every one of α's readers routes
    # through `_open`, which does `db_path.parent.mkdir(parents=True, exist_ok=True)`,
    # `sqlite3.connect()` (which CREATES the file) and `executescript(_SCHEMA)`, plus
    # `-wal`/`-shm` sidecars from the `journal_mode=WAL` pragma.  So calling ANY read
    # here against a project that has no ledger would provision
    # `data/orchestrator/runs.db` and two sidecar files as a side effect of printing a
    # report.  Reporting absence is also strictly more informative than reporting an
    # empty ledger, since α's readers cannot tell "no data" from "freshly provisioned".
    if not db_path.exists():
        return _unmeasured(db_present=False, db_status=LEDGER_ABSENT)

    # SECOND GUARD — an unreadable ledger is not an empty one.  α's readers swallow every
    # exception and return `[]` (B12), so a corrupt, truncated or lock-contended runs.db
    # would otherwise render as "(no open debt) … status: ok" with the only trace being a
    # logger.warning the CLI never surfaces.  The tableless case is routed out here too,
    # because α's `_open` would CREATE the flake tables in a runs.db that lacks them —
    # the read-only report writing DDL into a live project database.
    db_status = probe_ledger(db_path)
    if db_status != LEDGER_OK:
        return _unmeasured(db_present=True, db_status=db_status)

    since = (now - timedelta(hours=window_hours)).isoformat()
    open_rows = list_open_debt(db_path)
    due = summarize_due(db_path, stale_before=now - DUE_ITEM_STALE_AFTER)
    pending_since = {} if due is None else due.pending_since
    occurrences = read_occurrences(db_path, since=since, limit=occurrence_limit)
    truncated = len(occurrences) >= occurrence_limit
    gate_blind, systemic = _counters_by_call_site(
        occurrences,
        truncated=truncated,
        window_hours=window_hours,
        gate_blind_threshold=gate_blind_threshold,
        gate_blind_min_observations=gate_blind_min_observations,
        systemic_distinct_tests=systemic_distinct_tests,
        systemic_window_minutes=systemic_window_minutes,
    )

    # The chain build reads debt for every test in the universe, and it must cost a
    # CONSTANT number of ledger connections rather than one per test: each `read_debt`
    # would go through α's `_open`, which opens a fresh connection, applies the
    # durability pragmas (including a `journal_mode=WAL` switch) and runs
    # `executescript(_SCHEMA)` against the LIVE runs.db the merge lane is also using —
    # so an N+1 turns a nominally read-only report into N schema executions contending
    # on that database.  Two reads cover the whole universe here.  Every OPEN row is
    # already in hand from the single `list_open_debt` scan above; the remainder is the
    # BETWEEN-CYCLES case — a test with occurrences whose debt is currently RESOLVED,
    # and so absent from that scan — which the chain exists to show, and which α now
    # exposes `read_debt_many` for.  ι still writes no SQL of its own.
    open_by_test = {row.test_id: row for row in open_rows}
    # `_chain_universe` rather than a second spelling of the union: this pre-fetched set
    # and the set `build_chains` iterates must not merely happen to agree (INV-5).
    resolved_by_test = read_debt_many(
        db_path, _chain_universe(occurrences, open_rows) - open_by_test.keys()
    )

    def _debt_lookup(test_id: str) -> DebtRow | None:
        # `is not None` rather than `or`, so a falsy-but-present row can never be
        # misread as a miss and silently fall through to the second lookup.
        hit = open_by_test.get(test_id)
        return hit if hit is not None else resolved_by_test.get(test_id)

    # `list_open_debt`'s `opened_at, test_id` ordering is contractual (its docstring
    # names ι as the reason), so it is relied on directly and never re-sorted here.
    open_debt = [
        DebtReportRow(
            debt=row,
            age=(now - opened) if (opened := _parse_stamp(row.opened_at)) is not None else None,
            pending_since=pending_since.get(row.test_id),
        )
        for row in open_rows
    ]

    return FlakeLedgerReport(
        db_path=db_path,
        db_present=True,
        generated_at=now,
        window_since=since,
        open_debt=open_debt,
        chains=build_chains(occurrences, open_rows, _debt_lookup),
        gate_blind_by_call_site=gate_blind,
        non_convergence=compute_non_convergence(open_rows, now, age_days=age_days),
        systemic_by_call_site=systemic,
        due=due,
        call_sites_written=read_call_sites_written(db_path),
    )


def build_configured_report(
    db_path: Path,
    cfg: FlakeLedgerConfig,
    *,
    now: datetime | None = None,
    window_hours: int | None = None,
) -> FlakeLedgerReport:
    """:func:`build_report` against *cfg*'s thresholds — the ONE mapping from config
    leaves to its keywords.

    The CLI and the health sweep both build their report here, so the operator report
    and the sweep agree on what "over threshold" means.  *window_hours* overrides
    ``cfg.gate_blind_window_hours`` as the bound of the occurrence read.
    """
    return build_report(
        db_path,
        now=now,
        window_hours=cfg.gate_blind_window_hours if window_hours is None else window_hours,
        age_days=cfg.debt_age_escalate_days,
        gate_blind_threshold=cfg.gate_blind_rate_threshold,
        gate_blind_min_observations=cfg.gate_blind_min_observations,
        systemic_distinct_tests=cfg.systemic_distinct_tests,
        systemic_window_minutes=cfg.systemic_window_minutes,
    )


# --- live owner corroboration -----------------------------------------------

# The FlakeLedgerTaskClient.get_statuses shape: a SchedulerChronicFlakeTaskClient's bound
# get_statuses is passed as-is, so this module imports nothing from chronic_flake.
OwnerStatusReader = Callable[[list[str]], Awaitable[tuple[Mapping[str, str], Exception | None]]]


def _owner_ids(report: FlakeLedgerReport) -> list[str]:
    """The open rows' distinct owner ids, sorted: what one owner read asks about."""
    return sorted({row.debt.owner_task_id for row in report.open_debt if row.debt.owner_task_id})


async def _read_owner_statuses(
    read_statuses: OwnerStatusReader, ids: list[str], budget_secs: float,
) -> OwnerStatuses | OwnerReadFailed:
    """*ids*' live statuses, bounded by *budget_secs*.  A raise, the budget expiring and
    an in-band error all land on the one failure path, as in
    :func:`flake_ledger._read_owner`; a TimeoutError the reader raises itself keeps its
    own message."""
    deadline = asyncio.timeout(budget_secs)
    try:
        async with deadline:
            statuses, error = await read_statuses(ids)
        if error is None:
            return OwnerStatuses(statuses)
    except TimeoutError as exc:
        error = TimeoutError(f'no answer within {budget_secs}s') if deadline.expired() else exc
    except Exception as exc:
        error = exc
    return OwnerReadFailed(f'{type(error).__name__}: {error}')


async def corroborate_owners(
    report: FlakeLedgerReport,
    read_statuses: OwnerStatusReader,
    *,
    budget_secs: float = DEFAULT_OWNER_READ_BUDGET_SECS,
) -> FlakeLedgerReport:
    """*report* with its open rows' owners read live and its non-convergence recomputed.

    READ ONLY, and never raises.  This is §5.9's second enforcement point, INV-3 on the
    read side: a stored owner is a snapshot, so a DONE or vanished owner shows only when
    it is read.  An unmeasured report comes back unchanged and unread.  Task θ calls this
    with its own task client.
    """
    if not report.measured:
        return report
    ids = _owner_ids(report)
    read = await _read_owner_statuses(read_statuses, ids, budget_secs) if ids else OwnerStatuses({})
    return replace(
        report,
        owner_read=read,
        non_convergence=compute_non_convergence(
            [row.debt for row in report.open_debt],
            report.generated_at,
            age_days=report.non_convergence.age_threshold_days,
            owner_statuses=read if isinstance(read, OwnerStatuses) else None,
        ),
    )


# --- rendering ---------------------------------------------------------------


def _due_line(report: FlakeLedgerReport) -> str:
    """The due list's size and its oldest item's age, flagged once that item is past the
    stale bound (the drain's escalation reads the same bound)."""
    due = report.due
    if not report.measured:
        return 'due list: not measured'
    if due is None:
        return 'due list: UNREADABLE'
    if due.oldest is None:
        return 'due list: empty'
    enqueued = _parse_stamp(due.oldest.enqueued_at)
    age = None if enqueued is None else report.generated_at - enqueued
    past = f' — PAST THE {DUE_ITEM_STALE_MINUTES}-MINUTE BOUND' if due.stale else ''
    return (
        f'due list: {due.size} item(s), oldest enqueued {due.oldest.enqueued_at} '
        f'(age {format_age(age)}){past}'
    )


_NEVER_WRITTEN = 'no rows ever written from this call site'

_OWNER_LIVENESS_SUFFIX: Mapping[OwnerLiveness, str] = MappingProxyType({
    OwnerLiveness.DONE: ' *** OWNER DONE, DEBT CYCLE NOT CLOSED (invariant breach) ***',
    OwnerLiveness.CLOSED: ' *** OWNER CANCELLED OR GONE (invariant breach) ***',
    OwnerLiveness.DEFERRED: ' (deferred: filed, never released)',
    OwnerLiveness.OPEN: '',
})

_STORED_POINTER_CAVEAT = 'the owners above are stored pointers, not live statuses'


def _owner_cell(row: DebtReportRow, owner_read: OwnerStatuses | OwnerReadFailed | None) -> str:
    """*row*'s owner cell.  A §5.9 breach renders loudly, never as a blank cell:
    suppression LANDS the merge (§5.7), so a test with no live owner is silently no
    longer blocking anything and nobody owns fixing it.  An item on the due list means
    the drain has not filed the owner YET, which is expected, not a breach.  Only a
    successful live read marks an owned row; a stored owner alone proves nothing."""
    d = row.debt
    if not d.owner_task_id:
        if row.pending_since is not None:
            return f'filing pending since {row.pending_since}'
        return '*** NO OWNER (invariant breach) ***'
    suffix = (
        _OWNER_LIVENESS_SUFFIX[owner_read.liveness(d.owner_task_id)]
        if isinstance(owner_read, OwnerStatuses) else ''
    )
    return f'owner={d.owner_task_id}{suffix}'


def _count_or_na(count: int | None) -> str:
    return 'n/a' if count is None else str(count)


def _owner_liveness_lines(report: FlakeLedgerReport) -> list[str]:
    """A WARNING per kind of dead owner, then the one line saying whether the owners were
    read live, could not be read, or were not consulted.  Nothing for an unmeasured
    report: its header already says the counters are not a measurement, and it has no
    owners to speak of."""
    if not report.measured:
        return []
    nc = report.non_convergence
    lines: list[str] = []
    if nc.owner_done_tests:
        lines.append(
            f'      WARNING: {nc.owner_done_tests} row(s) are owned by a DONE de-flake task '
            'whose debt cycle never closed, so no live task owns them (a §5.9 breach)'
        )
    if nc.owner_closed_tests:
        lines.append(
            f'      WARNING: {nc.owner_closed_tests} row(s) are owned by a cancelled or '
            'deleted task, so no live task owns them (a §5.9 breach)'
        )
    match report.owner_read:
        case OwnerStatuses():
            lines.append(f'      owner liveness: read live ({len(_owner_ids(report))} owner(s))')
        case OwnerReadFailed(error=error):
            lines.append(f'      owner liveness: READ FAILED ({error}) — {_STORED_POINTER_CAVEAT}')
        case None:
            lines.append(f'      owner liveness: not consulted — {_STORED_POINTER_CAVEAT}')
    return lines


def _gate_blind_lines(gb: GateBlindCounter, *, measured: bool) -> list[str]:
    lines = [f'    gate blind (class 1, {gb.window_hours}h window):']
    if not gb.total:
        lines.append('        no occurrences in window')
    # `n/a`, never `0.00`: α warns that a zero-row answer "reads as healthy rather than
    # as a broken query", and "we cannot tell" must not print as "the gate is fine".
    rate_txt = 'n/a' if gb.rate is None else f'{gb.rate:.2f}'
    lines.append(
        f'        unconfirmable rate: {rate_txt}  '
        f'({gb.unconfirmable} unconfirmable / {gb.total} observations)  '
        f'threshold={gb.threshold:.2f}'
    )
    if not measured:
        # `ok` is a claim about the ledger, and there is no ledger reading to make it
        # from.  Saying "not measured" is the whole point of the guards in build_report.
        lines.append('        status: not measured (no ledger reading)')
    elif not gb.sufficient:
        # DISTINCT from "below threshold": those two states mean opposite things.
        lines.append(
            f'        status: insufficient observations '
            f'(need {gb.min_observations}, have {gb.total})'
        )
    else:
        lines.append(f'        status: {"OVER THRESHOLD" if gb.exceeds_threshold else "ok"}')
    return lines


def _systemic_lines(sy: SystemicCounter, *, measured: bool) -> list[str]:
    psi_txt = 'n/a' if sy.peak_window_psi is None else f'{sy.peak_window_psi:.1f}'
    status = (
        'not measured (no ledger reading)' if not measured
        else 'OVER THRESHOLD' if sy.exceeds_threshold else 'ok'
    )
    return [
        f'    systemic (class 3, {sy.window_minutes}m window):',
        f'        peak distinct tests: {sy.peak_distinct_tests}  threshold={sy.threshold}  '
        f'peak_window_start={sy.peak_window_start or "-"}  peak_psi_cpu_some10={psi_txt}',
        f'        status: {status}',
    ]


def _call_site_block(report: FlakeLedgerReport, call_site: str) -> list[str]:
    """One call site's counters; a measured call site that has never written a row says
    so, which is a different fact from having no rows in the window."""
    lines = [f'  call site {call_site}:']
    written = report.call_sites_written
    if report.measured and written is not None and call_site not in written:
        return [*lines, f'    {_NEVER_WRITTEN}']
    lines += _gate_blind_lines(report.gate_blind_by_call_site[call_site], measured=report.measured)
    lines += _systemic_lines(report.systemic_by_call_site[call_site], measured=report.measured)
    return lines


def render_report(report: FlakeLedgerReport) -> str:
    """Render *report* as text.

    Pure and byte-deterministic — the same :class:`FlakeLedgerReport` always renders
    identically (fixed section order, every section rendered even when empty, no
    wall-clock or dict-iteration-order dependence), following
    ``format_stratification_table``'s determinism property.  No ``click`` import: this
    returns a string and the CLI only echoes it.
    """
    nc = report.non_convergence
    lines: list[str] = [
        f'flake ledger: {report.db_path}',
        f'generated_at: {report.generated_at.isoformat()}',
    ]
    if not report.db_present:
        # Absence is a DIFFERENT fact from an empty ledger, and α's readers cannot tell
        # them apart (they provision on read).  Say which one this is.
        lines.append('  NO LEDGER: this project has no runs.db — nothing has been recorded yet.')
    elif report.db_status == LEDGER_UNREADABLE:
        # The loudest line in the report, because it is the one state in which every
        # number below is fiction: α's readers degrade a corrupt/locked database to `[]`
        # and warn to a logger the CLI never prints.
        lines.append(
            '  *** LEDGER UNREADABLE: this runs.db did not answer a trivial query '
            '(corrupt, truncated, or locked) — the counters below are NOT a '
            'measurement. ***'
        )
    elif report.db_status == LEDGER_NO_TABLES:
        lines.append(
            '  NO FLAKE TABLES: this runs.db carries no flake ledger tables — nothing '
            'has been recorded yet, and the counters below are NOT a measurement.'
        )
    else:
        lines.append(f'window since: {report.window_since}')
    if any(c.truncated for c in report.gate_blind_by_call_site.values()):
        # α's read_occurrences docstring: a count over a limit-capped read is a count
        # over an unknown window, and dividing by it is meaningless.  The counters are
        # still printed — a bounded read is better than an unbounded one — but they are
        # labelled so an operator cannot mistake them for a full-window measurement.
        lines.append(
            '  WARNING: the occurrence read was TRUNCATED at its limit — the counters '
            'below cover a PARTIAL window, not the full one.'
        )
    lines.append(_due_line(report))

    # --- section 1: open debt ---
    lines += ['', 'OPEN DEBT', '-' * 60]
    if not report.open_debt:
        lines.append('  (no open debt)')
    for row in report.open_debt:
        d = row.debt
        owner = _owner_cell(row, report.owner_read)
        # Same predicate the `over_age=N` summary below counts with — never a second
        # spelling of the comparison (INV-5).
        over = ' OVER-AGE' if is_over_age(row.age, nc.age_threshold_days) else ''
        lines.append(
            f'  {d.test_id}  age={format_age(row.age)}  {owner}  '
            f'open_count={d.open_count}{over}'
        )

    # --- section 2: recurrence chains ---
    lines += ['', 'RECURRENCE CHAINS', '-' * 60]
    if not report.chains:
        lines.append('  (no occurrences in window and no open debt)')
    for chain in report.chains:
        d = chain.debt
        lines.append(f'  {chain.test_id}')
        if d is None:
            # κ's case: an occurrence with no debt row at all must still be visible.
            lines.append('      debt: (none — occurrences only, no debt row)')
        else:
            state = 'resolved' if d.resolved_at else 'open'
            lines.append(
                f'      debt: {state}  open_count={d.open_count}  '
                f'prior_resolved_at={d.prior_resolved_at or "-"}  '
                f'prior_resolving_commit={d.prior_resolving_commit or "-"}'
            )
        # Sorted so the split is byte-stable, and every site is spelled out rather than
        # summed, so κ's chronic_marker cannot hide inside a merge_gate total.
        sites = '  '.join(f'{k}={v}' for k, v in sorted(chain.call_site_counts.items()))
        lines.append(
            f'      occurrences: {chain.occurrence_count}  [{sites or "none in window"}]  '
            f'last={chain.last_observed_at or "-"}'
        )

    # --- section 3: health counters ---
    lines += ['', 'HEALTH COUNTERS', '-' * 60]
    for call_site in sorted(report.gate_blind_by_call_site):
        lines += _call_site_block(report, call_site)

    lines.append(f'  non-convergence (class 2, age backstop {nc.age_threshold_days}d):')
    lines.append(
        f'      open={nc.open_tests}  recurrent={nc.recurrent_tests}  '
        f'over_age={nc.over_age_tests}  unowned={nc.unowned_tests}  '
        f'owner_done={_count_or_na(nc.owner_done_tests)}  '
        f'owner_closed={_count_or_na(nc.owner_closed_tests)}  '
        f'oldest={format_age(nc.oldest_age)}'
    )
    if nc.unparseable_opened_at:
        lines.append(
            f'      WARNING: {nc.unparseable_opened_at} row(s) have an unreadable '
            'opened_at and are excluded from the age figures above'
        )
    if nc.future_dated:
        # Not cosmetic: a future-dated row can never trip the age backstop, so its debt
        # is invisible to the one trigger that would otherwise catch it eventually.
        lines.append(
            f'      WARNING: {nc.future_dated} row(s) are FUTURE-DATED (opened_at is '
            'ahead of now — clock skew) and can never reach the age backstop'
        )
    lines += _owner_liveness_lines(report)

    return '\n'.join(lines)
