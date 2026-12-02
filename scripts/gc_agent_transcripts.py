#!/usr/bin/env python3
"""Retention GC sweep over the agent-transcript archive.

Task 2731 (δ of plans/agent-transcript-archival-prd.md). The α producer hook
(:mod:`shared.transcript_archive`, task 2742) copies each finished agent
session's transcripts to a durable archive root outside the per-task worktree,
laid out as ``<root>/<task_id>/<enc>/<session_id>.jsonl`` with each archived
copy carrying the SOURCE transcript's mtime (mirrored via ``os.utime``). Nothing
prunes that tree, so it grows without bound; this sweep is the δ consumer that
enforces α's ``retention.*`` config knobs (``max_age_days`` / ``max_task_dirs``)
to keep archive disk bounded.

Retention model
---------------
Each immediate child dir of ``<root>`` is one per-task archive dir. Its
retention "age" is the newest ``.jsonl`` mtime among its descendants
(recursive), falling back to the dir's own mtime when it holds no files —
because α mirrors the source transcript mtime onto each archived copy, that
newest mtime is the real time the task's most recent agent session last wrote,
and is stable across re-archival.

A task dir is pruned when it fails EITHER bound (union):

* **age cap** — its age exceeds ``max_age_days`` (reason ``age``);
* **count cap** — it falls outside the newest ``max_task_dirs`` dirs, oldest
  first (reason ``count``).

A dir failing both is tagged ``age+count``. A NON-POSITIVE cap DISABLES that
axis (fail-safe: a mis-set ``0`` imposes no bound and never wipes the whole
archive rather than being read as "keep zero"). Both caps non-positive is a
pure no-op sweep.

The two prune causes are NOT interchangeable. The count axis prunes
OLDEST-FIRST, so whenever it drops a dir the age cap would have KEPT (reason
exactly ``count``) it truncates the ``max_age_days`` window from the FORENSIC
end while the sweep still advertises the full policy. That is no longer
silent: such a run emits a distinct, greppable ``COUNT CAP BOUND`` WARNING and
a machine-readable ``count_cap`` block in the JSON report (see
:func:`summarize_count_cap`), carrying how deep the retention window has
actually been truncated to and how to re-derive the cap. A dir tagged
``age+count`` does NOT raise it — the age cap was discarding that dir anyway,
so the count cap cost no history. Under count-only retention
(``max_age_days <= 0``) there is no advertised window to truncate, so the
report carries ``count_cap.age_axis_disabled`` and the WARNING switches to a
variant that states what the cap costs without the window claim. ``max_task_dirs`` is sized as a DERIVED
bound precisely so this alarm stays quiet in normal operation; see
:func:`required_max_task_dirs`. Every sweep re-measures that derivation
against the archive it just scanned and reports it as a ``derived_bound``
block (see :func:`summarize_derived_bound`), whose ``breached`` warns before
the cap ever binds.

Posture: best-effort, LOUD, never-raise (mirrors α's archival posture and
docs/legibility/design-invariants.md INV-4 loud-over-silent). Every dropped
dir and a summary count are logged with a stable greppable ``gc_agent_transcripts:``
prefix; a count-cap bind that truncates the age window is a distinct WARNING
plus a ``count_cap`` block in the report rather than a silent prune; a per-dir
``shutil.rmtree`` failure is logged at WARNING and counted while its siblings
are still pruned; the run always exits 0. An empty or absent
archive root is a no-op.

Usage
-----
  # Dry-run (default via --check): scan + classify + log would-prune, delete
  # nothing, exit 0. Doubles as the delivered_check for a dependent task
  # (kind='script', args=['--check'], expect exit 0).
  python3 scripts/gc_agent_transcripts.py --check

  # Enforce retention against the default archive root and caps.
  python3 scripts/gc_agent_transcripts.py

  # Override root / caps.
  python3 scripts/gc_agent_transcripts.py --root /path/to/archive \
      --max-age-days 90 --max-task-dirs 100000

  # Deterministic age reference clock (tests / reproducible runs).
  python3 scripts/gc_agent_transcripts.py --now 1000000000

Scheduling
----------
Scheduled nightly at 01:15, once its timer is armed, by
``scripts/transcript-retention-sweep.{service,timer}`` through the wrapper
``scripts/transcript-retention-sweep.sh``. Its JSON report
goes to the journal, and ``scripts/gc_agent_transcripts_alarm.py`` files an
escalate_info off the report's fields (``failed``, ``count_cap``,
``derived_bound``), never off the exit status. Runbook: OPERATIONS.md §12
"Transcript retention sweep (01:15)".

This module imports only the stdlib and shared's stdlib-only layout leaf, by
design: it does NOT import/load ``OrchestratorConfig`` (``load_config`` is
config-required and side-effectful), so it runs from any checkout of this repo
with plain ``python3``.
Its default root is derived from the main checkout and its caps are module
constants that MIRROR α's config, pinned against silent drift by a drift-guard
test against ``orchestrator.config.TranscriptArchiveConfig`` / ``RetentionConfig``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import _checkout as _checkout
from shared.project_layout import agent_transcripts_dir, default_project_root

logger = logging.getLogger('gc_agent_transcripts')

# Stable greppable prefix on every operator-facing log line.
_LOG_PREFIX = 'gc_agent_transcripts:'

SECONDS_PER_DAY = 86_400

# Stdlib-only mirrors of α's canonical retention config
# (orchestrator.config.TranscriptArchiveConfig / RetentionConfig). Pinned
# against silent drift by test_gc_agent_transcripts.py's drift-guard test —
# see the module docstring for why the GC does not import OrchestratorConfig.
# Mirrors RetentionConfig().max_age_days / .max_task_dirs.
DEFAULT_MAX_AGE_DAYS = 90
DEFAULT_MAX_TASK_DIRS = 100000

# The live archive's peak daily rate that DEFAULT_MAX_TASK_DIRS was derived
# from: the raw-max statistic of observed_daily_rate, the same clock the
# report's derived_bound block reads. Measured 2026-11-25 by offline-lane pass 20261125T230534-1e3e47:
# 6,632 task dirs over 132 days (130 complete), mean 50.8/day. Upward-only:
# day buckets shrink as dirs migrate to their newest-session day, so never
# lower this to follow a smaller re-measurement. The tests derive their
# reference peak from it, so a re-derivation updates it here.
MEASURED_PEAK_PER_DAY = 187

# Headroom multiplier on the plain (max_age_days x observed peak daily rate)
# projection, so max_task_dirs is a DERIVED bound and the AGE cap is the only
# policy that binds in normal operation. Implements the D8 ruling of
# plans/transcript-preservation-seam-prd.md (Leo, 2026-08-04), which raised the
# cap because it prunes OLDEST-FIRST and therefore truncates the 90-day window
# from the forensic end whenever it binds.
#
# With required(peak) = ceil(DEFAULT_MAX_AGE_DAYS x peak x this factor)
# (:func:`required_max_task_dirs`), DEFAULT_MAX_TASK_DIRS is chosen inside
# [required(MEASURED_PEAK_PER_DAY), required(2 x MEASURED_PEAK_PER_DAY)): it
# holds a full age window at the recorded peak (187/day -> 50,490, a 1.98x
# margin under 100,000), and a doubling of throughput breaches the nightly
# report's derived_bound, so the cap re-derives rather than sits still. That
# block breaches above 100,000 / (90 x 3) = 370.4 dirs/day; the 2026-12-02
# re-measurement read a raw max of 170/day over 136 complete days, requiring
# 45,900 (a 2.18x margin). The factor is low enough that ordinary burstiness
# cannot flap the alarm, high enough that it is a live tripwire rather than a
# formality. Must be >= 1: below 1 the cap would be sized UNDER the plain
# max_age_days projection and quietly re-admit the truncation. Ruling:
# plans/transcript-preservation-seam-prd.md D11.
RETENTION_SAFETY_FACTOR = 3

# Smallest number of COMPLETE interior day buckets :func:`observed_daily_rate`
# will report a rate from. Below it the sample is too sparse to read a peak
# out of, and the sampler returns None rather than a weak number: absence must
# never read as a ZERO rate, because a zero rate satisfies any cap trivially
# and would leave a derived-bound check permanently green while measuring
# nothing. 7 days is the smallest window spanning a full weekend/idle cycle —
# the live archive genuinely has consecutive zero-arrival days.
MIN_RATE_SAMPLE_DAYS = 7


def default_archive_root() -> Path:
    """Return the default archive root: ``agent_transcripts_dir`` of the main checkout.

    The single resolution site for the CLI ``--root`` default, mirroring the
    ``resolve_*`` helper shape of :mod:`drain_check`. ``--root`` overrides it;
    there is no env knob (the archive root is a fixed data-dir convention).
    """
    return agent_transcripts_dir(default_project_root())


@dataclass
class GcDecision:
    """Classification of scanned task dirs into keep / prune sets.

    ``keep`` is the list of task-dir paths retained. ``prune`` pairs each
    dropped task-dir path with its reason (``age`` / ``count`` / ``age+count``).
    Pure value object — no I/O.
    """

    keep: list[Path] = field(default_factory=list)
    prune: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def keep_paths(self) -> set[Path]:
        """Set of retained task-dir paths."""
        return set(self.keep)

    @property
    def prune_paths(self) -> set[Path]:
        """Set of pruned task-dir paths."""
        return {path for path, _reason in self.prune}

    @property
    def reasons(self) -> dict[Path, str]:
        """Map each pruned task-dir path to its prune reason."""
        return {path: reason for path, reason in self.prune}


# The prune-reason vocabulary. These three strings are WIRE FORMAT: they land
# in the JSON report's `reason_counts`, in every per-dir prune log line, and in
# the count-axis classification the count-cap alarm keys on. Named here and
# emitted from :func:`select_prunable` below, then consumed by
# :func:`summarize_count_cap` via `_COUNT_REASONS`, so the emitter and the
# classifier are genuinely single-sourced rather than two independently
# editable sets of literals (INV-5). That matters because the divergence fails
# QUIETLY: rename a tag at the emit site alone and the alarm stops firing
# instead of erroring, which is the exact silence this leaf exists to remove.
REASON_AGE = 'age'
REASON_COUNT = 'count'
REASON_AGE_COUNT = 'age+count'


def select_prunable(
    task_dirs: list[tuple[Path, float]],
    now: float,
    max_age_days: int,
    max_task_dirs: int,
) -> GcDecision:
    """Classify ``(path, mtime)`` task dirs into keep / prune sets (pure).

    Prune = UNION of the two bounds; a dir failing either (or both) is dropped:

    * **age** — ``max_age_days > 0`` and ``mtime`` is strictly older than
      ``now - max_age_days * 86400``. A dir sitting exactly on the cutoff
      (``now - mtime == max_age_days*86400``) is KEPT (strict ``<``), and one
      second older is pruned.
    * **count** — dirs are ranked newest-first by ``mtime`` (deterministic
      tiebreak on path); a dir whose newest-first rank is ``>= max_task_dirs``
      falls outside the retained window.

    A non-positive cap disables that axis entirely (fail-safe: a mis-set ``0``
    imposes no bound rather than pruning everything). The prune reason is
    tagged ``age`` / ``count`` / ``age+count`` accordingly; ``keep`` is the
    complement. Result ordering is newest-first and deterministic regardless of
    input order.
    """
    age_cutoff: float | None = None
    if max_age_days > 0:
        age_cutoff = now - max_age_days * SECONDS_PER_DAY

    # Newest-first rank (mtime desc, path asc as a deterministic tiebreak).
    ordered = sorted(task_dirs, key=lambda item: (-item[1], str(item[0])))

    keep: list[Path] = []
    prune: list[tuple[Path, str]] = []
    for rank, (path, mtime) in enumerate(ordered):
        is_age = age_cutoff is not None and mtime < age_cutoff
        is_count = max_task_dirs > 0 and rank >= max_task_dirs
        if is_age and is_count:
            prune.append((path, REASON_AGE_COUNT))
        elif is_age:
            prune.append((path, REASON_AGE))
        elif is_count:
            prune.append((path, REASON_COUNT))
        else:
            keep.append(path)

    return GcDecision(keep=keep, prune=prune)


# The two prune reasons the COUNT axis produces, DERIVED from the vocabulary
# the emitter uses (REASON_* above) rather than restated as literals here — so
# a rename is one edit both sides follow, and the alarm cannot silently drift
# out of agreement with the classifier. The distinction is the whole point of
# :func:`summarize_count_cap`: 'count' means the AGE policy would have kept
# that dir, while 'age+count' means the age policy was discarding it anyway.
_COUNT_ONLY_REASON = REASON_COUNT
_COUNT_REASONS = frozenset({REASON_COUNT, REASON_AGE_COUNT})


def summarize_count_cap(
    task_dirs: list[tuple[Path, float]],
    decision: GcDecision,
    now: float,
    max_task_dirs: int,
    max_age_days: int,
) -> dict:
    """Summarise what the COUNT axis actually cost, as a structured fact (pure).

    The count cap prunes OLDEST-FIRST, so whenever it binds it truncates the
    ``max_age_days`` retention window from the FORENSIC end while the sweep
    still reports the full age policy. Age prunes and count prunes are
    otherwise indistinguishable in the output — this block is what separates
    them, for an operator reading the log AND for a cron/watchdog reading the
    JSON report (INV-2: a consumer must never have to re-parse the log to
    recover a fact the emitter already held in a variable).

    Joins ``decision.prune`` reasons against the scanned ``(path, mtime)``
    pairs to age each dropped dir in days. Returns a STABLE seven-key block:

    * ``bound`` — the alarm. True iff at least one dir carries the reason
      EXACTLY ``count``.
    * ``age_axis_disabled`` — True iff ``max_age_days <= 0``, i.e. there is no
      age policy for the count axis to have truncated. See below.
    * ``max_task_dirs`` — the cap actually applied (echoed so the block stands
      alone in a log or an alert).
    * ``pruned`` — every dir the count axis dropped (``count`` +
      ``age+count``).
    * ``truncated`` — the subset tagged exactly ``count``, i.e. the dirs that
      cost real retention window.
    * ``oldest_dropped_age_days`` — age of the oldest dir the count axis
      dropped, over the whole count-reason set.
    * ``effective_window_days`` — age of the NEWEST count-ONLY drop. Everything
      younger survived, so this is the depth the retention window has ACTUALLY
      been truncated to, against the ``max_age_days`` the sweep advertises.

    ``bound`` is deliberately NARROW: an ``age+count`` dir fails the age cap
    INDEPENDENTLY, so the count cap cost nothing by dropping it and warning
    there would be a false positive. INV-4 asks for loud-over-silent, not
    noisy-over-useful — an alarm that fires on routine age prunes is one
    operators learn to ignore, which is how the real signal gets missed.

    A non-positive ``max_task_dirs`` disables the axis upstream in
    :func:`select_prunable`, which then emits no count reason at all, so a
    disabled cap reports unbound with no special case here.

    ``age_axis_disabled`` is the mirror case, and it is REPORTED rather than
    folded into ``bound``. When ``max_age_days <= 0`` the age axis is off, so
    EVERY count drop is tagged exactly ``count`` and ``bound`` is True on every
    sweep — correctly, in the sense the plan's design decision 1 rules: with
    the age axis off the count cap genuinely is the only retention policy in
    force. But the interesting claim the alarm makes elsewhere — that an
    ADVERTISED ``max_age_days`` window is being truncated from the forensic
    end — is not available there, and its remediation (re-derive the cap as
    ``max_age_days x rate x factor``) degenerates to zero. So the flag ships as
    a structured fact and :func:`main` renders a DIFFERENT, truthful line for
    that mode, rather than repeating a window claim that has no window behind
    it. A machine reader that only wants genuine window truncation reads
    ``bound and not age_axis_disabled``.

    The age fields are ``None`` — never ``0`` — when the corresponding set is
    empty, so absence of a measurement can never be read as a measured zero.
    The key set does not change with ``bound``: machine readers branch on the
    ``bound`` VALUE, never on key presence.
    """
    mtimes = dict(task_dirs)

    pruned = 0
    truncated = 0
    count_ages: list[float] = []
    truncated_ages: list[float] = []
    for path, reason in decision.prune:
        if reason not in _COUNT_REASONS:
            continue
        truncating = reason == _COUNT_ONLY_REASON
        # Count from the REASON, not from a successful mtime join, so a path
        # missing from *task_dirs* can never silently understate the drop.
        pruned += 1
        truncated += int(truncating)
        mtime = mtimes.get(path)
        if mtime is None:
            continue
        age_days = (now - mtime) / SECONDS_PER_DAY
        count_ages.append(age_days)
        if truncating:
            truncated_ages.append(age_days)

    return {
        'bound': truncated > 0,
        'age_axis_disabled': max_age_days <= 0,
        'max_task_dirs': max_task_dirs,
        'pruned': pruned,
        'truncated': truncated,
        'oldest_dropped_age_days': max(count_ages) if count_ages else None,
        'effective_window_days': min(truncated_ages) if truncated_ages else None,
    }


def _warn_stat_skip(kind: str, path: Path, err: OSError) -> None:
    """LOUD, greppable WARNING for a ``stat`` that failed mid-scan (best-effort).

    The archive is written CONCURRENTLY by the α producer hook, so a path can
    vanish (or briefly become unreadable) between the directory walk and the
    ``stat`` call — a classic TOCTOU race. :func:`scan_task_dirs` skips the
    offending *path* and keeps sweeping rather than aborting, mirroring
    :func:`prune_task_dirs`' per-dir ``OSError`` posture and the module's
    never-raise / always-exit-0 contract. Every line carries the greppable
    ``gc_agent_transcripts:`` prefix.
    """
    logger.warning(
        '%s failed to stat %s %s (errno=%s): %s — skipping',
        _LOG_PREFIX,
        kind,
        path,
        err.errno,
        err,
    )


def scan_task_dirs(root: Path) -> list[tuple[Path, float]]:
    """Scan the archive *root* into ``(task_dir, mtime)`` pairs (filesystem I/O).

    Each immediate child DIR of *root* is one per-task archive dir. Its
    reported mtime is the NEWEST descendant file mtime (recursive), which —
    because α mirrors the source transcript mtime onto each archived copy —
    measures the task's most recent agent-session activity. A task dir holding
    no files falls back to its own directory mtime. Stray non-directory entries
    directly under *root* are skipped.

    Returns ``[]`` when *root* is absent or is not a directory (so a missing or
    empty archive is a clean no-op). Output is sorted by task-dir path for
    deterministic ordering.

    Best-effort + never-raise: because the archive is written concurrently by
    the α producer hook, any per-entry ``stat`` may fail with an ``OSError``
    (a file/dir that vanishes or becomes unreadable between the walk and the
    ``stat`` — a TOCTOU race). Every such failure is skipped LOUDLY (see
    :func:`_warn_stat_skip`) and the sweep continues, so one torn-down path
    can never abort the scan or violate the module's always-exit-0 contract.
    """
    root = Path(root)
    if not root.is_dir():
        return []

    scanned: list[tuple[Path, float]] = []
    for child in sorted(root.iterdir()):
        try:
            if not child.is_dir():
                continue
        except OSError as err:
            # The child vanished / became unstattable between iterdir and here.
            _warn_stat_skip('archive entry', child, err)
            continue

        # Newest descendant FILE mtime, guarding EVERY per-file stat: an
        # archived transcript can vanish (or briefly become unreadable) between
        # the rglob walk and the stat call. A failed file is skipped LOUDLY;
        # the remaining readable files still set the dir's age.
        file_mtimes: list[float] = []
        for descendant in child.rglob('*'):
            try:
                if descendant.is_file():
                    file_mtimes.append(descendant.stat().st_mtime)
            except OSError as err:
                _warn_stat_skip('archive file', descendant, err)

        if file_mtimes:
            mtime = max(file_mtimes)
        else:
            # No readable files — fall back to the dir's own mtime, guarding
            # that stat too (the dir itself may have just vanished).
            try:
                mtime = child.stat().st_mtime
            except OSError as err:
                _warn_stat_skip('task dir', child, err)
                continue
        scanned.append((child, mtime))
    return scanned


@dataclass
class ObservedRate:
    """Measured task-dir ARRIVAL RATE over the archive's observed span.

    ``peak_per_day`` is the busiest complete day; ``mean_per_day`` averages the
    complete days (idle days included, so it stays honest about steady state);
    ``complete_days`` is how many complete day buckets were sampled;
    ``span_days`` is every observed bucket including the two partial ends; and
    ``sample_dirs`` is the WHOLE input sample, including the dirs in the dropped
    boundary buckets. Pure value object — no I/O.
    """

    peak_per_day: int
    mean_per_day: float
    complete_days: int
    sample_dirs: int
    span_days: int


def observed_daily_rate(
    task_dirs: list[tuple[Path, float]],
) -> ObservedRate | None:
    """Measure the daily task-dir arrival rate from scanned pairs (pure).

    Takes the ``(task_dir, mtime)`` pairs :func:`scan_task_dirs` produces and
    inherits their retention-age semantics exactly: each mtime is the NEWEST
    descendant transcript mtime, i.e. the time that task's most recent agent
    session last wrote. So a dir is counted on the day the retention sweep
    itself ages it from, and the derived rate is measured against the same
    clock the count cap prunes on rather than a parallel notion of "arrival".

    Each dir is bucketed by UTC day (``int(mtime // SECONDS_PER_DAY)``). EVERY
    day across the observed span is materialised, including ZERO-arrival days:
    an idle day is still a day, so it lowers the mean rather than being deleted
    from the denominator, and the live archive genuinely has idle days.

    The FIRST and LAST buckets are dropped as PARTIAL BY CONSTRUCTION — the
    sample begins and ends mid-day, so neither bucket saw a whole day of
    arrivals. The direction of that error is what matters: a partial bucket
    UNDERSTATES the rate (measured 2026-08-19, the live trailing bucket held 6
    dirs against an 89/day interior peak), and an understated rate would
    silently weaken any bound derived from it.

    Returns ``None`` — never a zero rate — when the sample is empty or leaves
    fewer than :data:`MIN_RATE_SAMPLE_DAYS` complete buckets. A caller must be
    able to tell "too sparse to measure" from "measured and fine"; a zero rate
    would satisfy any cap trivially and read as the latter.
    """
    if not task_dirs:
        return None

    per_day: dict[int, int] = {}
    for _path, mtime in task_dirs:
        day = int(mtime // SECONDS_PER_DAY)
        per_day[day] = per_day.get(day, 0) + 1

    first_day, last_day = min(per_day), max(per_day)
    # range() over the span materialises the zero-arrival interior days that
    # per_day has no key for, and excludes both partial boundary buckets.
    interior = [per_day.get(day, 0) for day in range(first_day + 1, last_day)]
    if len(interior) < MIN_RATE_SAMPLE_DAYS:
        return None

    return ObservedRate(
        peak_per_day=max(interior),
        mean_per_day=sum(interior) / len(interior),
        complete_days=len(interior),
        sample_dirs=len(task_dirs),
        span_days=last_day - first_day + 1,
    )


def required_max_task_dirs(
    peak_per_day: float,
    max_age_days: int,
    safety_factor: float,
) -> int:
    """Smallest ``max_task_dirs`` that keeps the AGE cap the only binding policy.

    *peak_per_day* is the busiest complete day's task-dir count (see
    :func:`observed_daily_rate`); *max_age_days* is the retention window the
    count cap must be able to hold in full; *safety_factor* is the headroom
    multiplier over that plain projection (see
    :data:`RETENTION_SAFETY_FACTOR`).

    The count cap prunes OLDEST-FIRST, so whenever it binds it truncates the
    retention window from the forensic end — the sweep would still report a
    90-day policy while actually holding rather less. Sizing the cap at
    ``peak x window x factor`` means the count axis stays slack and the age cap
    remains the only policy that decides what is kept.

    Rounds UP: a fractional requirement must never round down into headroom the
    archive does not have.

    To RE-DERIVE the cap, measure the live archive and read the answer here::

        rate = observed_daily_rate(scan_task_dirs(default_archive_root()))
        required_max_task_dirs(
            rate.peak_per_day, DEFAULT_MAX_AGE_DAYS, RETENTION_SAFETY_FACTOR
        )
    """
    return math.ceil(peak_per_day * max_age_days * safety_factor)


def summarize_derived_bound(
    task_dirs: list[tuple[Path, float]],
    max_age_days: int,
    max_task_dirs: int,
) -> dict:
    """Re-measure the count cap's derived bound against this sweep's scan (pure).

    This is the nightly re-measurement that replaced the verify-time live guard
    (plans/transcript-preservation-seam-prd.md D11). ``breached`` means the
    applied ``max_task_dirs`` could no longer hold a full ``max_age_days``
    window at the observed raw-max daily peak x :data:`RETENTION_SAFETY_FACTOR`:
    the count cap has not necessarily bound yet, but it is now sized below its
    own derivation and will truncate the window if the peak is sustained.

    The rate is :func:`observed_daily_rate` and the requirement is
    :func:`required_max_task_dirs`, so the formula lives in one place. A
    requirement exists only when the rate is measurable and both caps are
    positive: a disabled count axis prunes nothing, and a disabled age axis
    has no window to hold.

    Returns a STABLE eight-key block under the same contract as
    :func:`summarize_count_cap`: measurements that do not exist are ``None``,
    never ``0``, and readers branch on values, never on key presence.
    """
    rate = observed_daily_rate(task_dirs)
    required = None
    if rate is not None and max_age_days > 0 and max_task_dirs > 0:
        required = required_max_task_dirs(
            rate.peak_per_day, max_age_days, RETENTION_SAFETY_FACTOR
        )
    return {
        'measured': rate is not None,
        'peak_per_day': rate.peak_per_day if rate is not None else None,
        'mean_per_day': rate.mean_per_day if rate is not None else None,
        'complete_days': rate.complete_days if rate is not None else None,
        'safety_factor': RETENTION_SAFETY_FACTOR,
        'required_max_task_dirs': required,
        'max_task_dirs': max_task_dirs,
        'breached': required is not None and required > max_task_dirs,
    }


@dataclass
class PruneOutcome:
    """Result of a :func:`prune_task_dirs` sweep.

    ``removed`` lists the task-dir paths successfully deleted; ``failed`` lists
    those whose ``shutil.rmtree`` raised ``OSError`` (logged at WARNING and
    counted, never re-raised). In a dry-run both stay empty. Pure value object.
    """

    removed: list[Path] = field(default_factory=list)
    failed: list[Path] = field(default_factory=list)


def prune_task_dirs(
    prune_records: list[tuple[Path, str]],
    *,
    dry_run: bool,
) -> PruneOutcome:
    """Delete each pruned task dir, best-effort and LOUD (filesystem I/O).

    Iterates ``(path, reason)`` records. In ``dry_run`` mode nothing is
    deleted — each dir is logged with a stable ``would prune`` INFO line and
    skipped. Otherwise each dir is removed via ``shutil.rmtree`` inside a
    ``try/except OSError``: a success logs a LOUD per-removal INFO line and is
    appended to ``removed``; an ``OSError`` is logged at WARNING (path / reason
    / errno) and appended to ``failed`` while the sweep continues. The sweep
    NEVER re-raises, so one wedged dir cannot stop its siblings from being
    pruned. Every line carries the greppable ``gc_agent_transcripts:`` prefix.
    """
    outcome = PruneOutcome()
    for path, reason in prune_records:
        if dry_run:
            logger.info(
                '%s would prune task dir %s (reason=%s)', _LOG_PREFIX, path, reason
            )
            continue
        try:
            shutil.rmtree(path)
        except OSError as err:
            logger.warning(
                '%s failed to prune task dir %s (reason=%s, errno=%s): %s',
                _LOG_PREFIX,
                path,
                reason,
                err.errno,
                err,
            )
            outcome.failed.append(path)
        else:
            logger.info(
                '%s pruned task dir %s (reason=%s)', _LOG_PREFIX, path, reason
            )
            outcome.removed.append(path)
    return outcome


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI arg parser (unit-testable in isolation).

    ``--root`` defaults to :func:`default_archive_root`; the caps default to the
    drift-guarded α mirrors; ``--check`` is a dry-run flag; ``--now`` overrides
    the age reference clock (epoch seconds) for deterministic/reproducible runs.
    """
    parser = argparse.ArgumentParser(
        prog='gc_agent_transcripts.py',
        description=(
            'Retention GC sweep over the agent-transcript archive '
            '(age/count cap, best-effort, LOUD).'
        ),
    )
    parser.add_argument(
        '--root',
        default=None,
        help="Archive root to sweep (default: the main checkout's agent-transcript archive).",
    )
    parser.add_argument(
        '--max-age-days',
        type=int,
        default=DEFAULT_MAX_AGE_DAYS,
        help=(
            'Prune task dirs older than this many days; a non-positive value '
            'disables the age axis (default: %(default)s).'
        ),
    )
    parser.add_argument(
        '--max-task-dirs',
        type=int,
        default=DEFAULT_MAX_TASK_DIRS,
        help=(
            'Keep at most this many newest task dirs, pruning older ones; a '
            'non-positive value disables the count axis (default: %(default)s).'
        ),
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help=(
            'Dry-run: scan + classify + log would-prune lines, delete nothing, '
            'exit 0. Doubles as the delivered_check for a dependent task.'
        ),
    )
    parser.add_argument(
        '--now',
        type=float,
        default=time.time(),
        help=(
            'Age reference clock in epoch seconds (default: the current time). '
            'Pin it for deterministic age-based pruning in tests.'
        ),
    )
    return parser


def build_gc_report(
    root: Path,
    scanned: list[tuple[Path, float]],
    decision: GcDecision,
    outcome: PruneOutcome,
    caps: tuple[int, int],
    now: float,
    check: bool,
) -> dict:
    """Assemble the machine-readable JSON report (pure — no I/O).

    ``removed`` is the count actually deleted (0 in a dry-run); ``pruned`` is
    the count CLASSIFIED as prunable (non-zero even in a dry-run). ``failed``
    carries the best-effort per-dir ``rmtree`` failures — the machine-readable
    failure signal (INV-4 loud-over-silent) that a cron/watchdog wrapper reads
    without alarming on the always-0 exit code.

    ``count_cap`` (see :func:`summarize_count_cap`) is the second such signal:
    ``reason_counts`` says how many dirs each reason dropped, but not whether
    the count axis TRUNCATED the advertised retention window. The block is
    always present under a stable schema, so a reader keys on
    ``count_cap['bound']`` rather than on key presence.

    ``derived_bound`` (see :func:`summarize_derived_bound`) is the third: it
    re-measures the cap's derivation from this same scan and says, in
    ``breached``, whether the cap has fallen below it before it ever binds.
    """
    max_age_days, max_task_dirs = caps
    reason_counts: dict[str, int] = {}
    for _path, reason in decision.prune:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        'root': str(root),
        'now': now,
        'check': check,
        'caps': {'max_age_days': max_age_days, 'max_task_dirs': max_task_dirs},
        'scanned': len(scanned),
        'kept': len(decision.keep),
        'pruned': len(decision.prune),
        'reason_counts': reason_counts,
        'count_cap': summarize_count_cap(
            scanned, decision, now, max_task_dirs, max_age_days
        ),
        'derived_bound': summarize_derived_bound(
            scanned, max_age_days, max_task_dirs
        ),
        'removed': len(outcome.removed),
        'removed_paths': [str(p) for p in outcome.removed],
        'failed': len(outcome.failed),
        'failed_paths': [str(p) for p in outcome.failed],
    }


def _fmt_days(value: float | None) -> str:
    """Render an age in days for the operator log, tolerating a missing one.

    The count-cap alarm must never be the thing that breaks this module's
    never-raise / always-exit-0 contract. ``bound`` is derived from the prune
    REASONS, while the ages come from joining those paths back to their scanned
    mtimes, so a caller that hand-builds a mismatched decision can be bound with
    no age to report. That is a programming error rather than an operational
    one — but the right response is to say ``unknown`` LOUDLY, not to crash and
    not to fall silent about a truncated retention window.
    """
    return 'unknown' if value is None else f'{value:.1f}'


def main(argv: list[str] | None = None) -> int:
    """Run the sweep: scan → classify → prune (or dry-run), report, exit 0.

    Best-effort and never-raising by design — the JSON report on stdout and the
    LOUD summary on stderr carry the signal (including any per-dir failures);
    the process always exits 0 so a cron/watchdog hook does not alarm on routine
    per-dir hiccups. ``--check`` never deletes.

    A count-cap bind additionally raises a distinct ``COUNT CAP BOUND``
    WARNING, read STRAIGHT OFF the report block so the human line and the
    machine-readable one cannot drift. It has two wordings: the
    window-truncation alarm, and — when ``max_age_days <= 0`` leaves the count
    cap as the ONLY retention bound — a count-only variant that reports what
    the cap is actually costing without claiming an age window it has no way
    to truncate. Both carry the same greppable ``COUNT CAP BOUND`` marker.
    """
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args(argv)

    root = Path(args.root) if args.root is not None else default_archive_root()
    scanned = scan_task_dirs(root)
    decision = select_prunable(
        scanned, args.now, args.max_age_days, args.max_task_dirs
    )
    outcome = prune_task_dirs(decision.prune, dry_run=args.check)

    report = build_gc_report(
        root=root,
        scanned=scanned,
        decision=decision,
        outcome=outcome,
        caps=(args.max_age_days, args.max_task_dirs),
        now=args.now,
        check=args.check,
    )
    print(json.dumps(report))

    # LOUD on the operator-facing channel when the count axis truncated the
    # retention window. Reads the report block rather than recomputing it, so
    # the log line and the JSON can never disagree (INV-5: one derivation
    # site). Emitted in a dry-run too — --check is precisely when an operator
    # wants to hear that the cap is about to bite.
    #
    # WORDING IS CONSTRAINED, not free prose: this line must not contain the
    # substring 'pruned task dir' or 'would prune', because those are the
    # greppable markers of the per-removal and dry-run lines above. An alarm
    # that collides with them silently inflates any count an operator (or a
    # test) derives by grepping for them — an earlier draft read
    # 'count-pruned task dirs' and did exactly that. Both exclusions are
    # pinned by tests.
    count_cap = report['count_cap']
    if count_cap['bound'] and count_cap['age_axis_disabled']:
        # COUNT-ONLY RETENTION. With the age axis off there is no advertised
        # window to truncate, so the branch below would state something false
        # ('the effective retention window is now X days against
        # max_age_days=0') and print a remediation that evaluates to a required
        # cap of ZERO. Still LOUD — the count cap really is the only thing
        # bounding this archive, and how far back it reaches is worth saying —
        # but it says the true thing, and it does not ask for a re-derivation
        # that has no age term to derive from.
        logger.warning(
            '%s COUNT CAP BOUND — max_task_dirs=%d is the ONLY retention bound '
            'in force: --max-age-days=%d disables the age axis, so the count '
            'axis dropped %d of %d scanned dirs oldest-first (kept=%d) and the '
            'archive now reaches back %s days (oldest drop was %s days old). '
            'No advertised age window is being truncated here because none is '
            'configured, so this is the count-only policy binding as asked, '
            'NOT a cap that needs re-deriving — enable the age axis if you '
            'want a time-based retention guarantee.',
            _LOG_PREFIX,
            count_cap['max_task_dirs'],
            args.max_age_days,
            count_cap['pruned'],
            report['scanned'],
            report['kept'],
            _fmt_days(count_cap['effective_window_days']),
            _fmt_days(count_cap['oldest_dropped_age_days']),
        )
    elif count_cap['bound']:
        logger.warning(
            '%s COUNT CAP BOUND — max_task_dirs=%d dropped %d of %d '
            'count-axis drops that the age policy would have KEPT '
            '(kept=%d): the count axis prunes oldest-first, so the effective '
            'retention window is now %s days (oldest drop was %s days old) '
            'against max_age_days=%d. RE-DERIVE the cap as max_age_days x the '
            'observed peak daily arrival rate x a safety factor (see '
            'gc_agent_transcripts.required_max_task_dirs) and raise every '
            'lock-step site in ONE commit — ruling: '
            'plans/transcript-preservation-seam-prd.md D8.',
            _LOG_PREFIX,
            count_cap['max_task_dirs'],
            count_cap['truncated'],
            count_cap['pruned'],
            report['kept'],
            _fmt_days(count_cap['effective_window_days']),
            _fmt_days(count_cap['oldest_dropped_age_days']),
            args.max_age_days,
        )

    logger.info(
        '%s sweep complete — root=%s scanned=%d kept=%d pruned=%d removed=%d '
        'failed=%d check=%s',
        _LOG_PREFIX,
        root,
        report['scanned'],
        report['kept'],
        report['pruned'],
        report['removed'],
        report['failed'],
        args.check,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
