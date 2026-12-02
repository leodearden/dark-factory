"""Tests for scripts/gc_agent_transcripts.py — the retention GC sweep over the
agent-transcript archive (task 2731, δ of
plans/agent-transcript-archival-prd.md).

step-1: the pure age-cap arm of select_prunable(task_dirs, now, max_age_days,
max_task_dirs) exercised with synthetic (Path, mtime) tuples — NO filesystem,
fixed NOW. A dir older than now - max_age_days*86400 prunes with reason 'age';
a fresh dir is kept; the exact boundary (now - mtime == max_age_days*86400) is
KEPT (strict >, not >=); max_age_days <= 0 disables the age axis.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import gc_agent_transcripts as gct
import pytest
from gc_agent_transcripts import select_prunable

LOG_PREFIX = "gc_agent_transcripts:"

DAY = 86_400
NOW = 1_000_000_000.0

# A count cap far larger than any dir count used in the age tests, so the
# count arm (once implemented in step-4) never perturbs a pure-age assertion.
HIGH_COUNT_CAP = 10_000


def _dir(name: str) -> Path:
    return Path("/archive") / name


# ---------------------------------------------------------------------------
# step-1: pure age-cap arm
# ---------------------------------------------------------------------------

def test_age_arm_prunes_dir_older_than_cutoff():
    cutoff = NOW - 90 * DAY
    old = _dir("old")
    fresh = _dir("fresh")
    task_dirs = [(old, cutoff - DAY), (fresh, NOW)]

    decision = select_prunable(task_dirs, NOW, max_age_days=90, max_task_dirs=HIGH_COUNT_CAP)

    assert decision.prune_paths == {old}
    assert decision.keep_paths == {fresh}
    assert decision.reasons[old] == "age"


def test_age_arm_keeps_fresh_dir():
    fresh = _dir("fresh")
    decision = select_prunable([(fresh, NOW)], NOW, max_age_days=90, max_task_dirs=HIGH_COUNT_CAP)

    assert decision.keep_paths == {fresh}
    assert decision.prune_paths == set()


def test_age_boundary_exact_is_kept_one_second_older_is_pruned():
    """now - mtime == max_age_days*86400 exactly is KEPT (strict >, not >=);
    one second older is pruned."""
    cutoff = NOW - 90 * DAY
    boundary = _dir("boundary")  # mtime == cutoff -> now - mtime == 90*DAY exactly
    just_old = _dir("just_old")  # one second older than the boundary
    task_dirs = [(boundary, cutoff), (just_old, cutoff - 1)]

    decision = select_prunable(task_dirs, NOW, max_age_days=90, max_task_dirs=HIGH_COUNT_CAP)

    assert decision.keep_paths == {boundary}
    assert decision.prune_paths == {just_old}
    assert decision.reasons[just_old] == "age"


def test_non_positive_max_age_disables_age_pruning():
    """max_age_days <= 0 imposes no age bound: even an ancient dir is kept
    (count also disabled here, so nothing prunes at all)."""
    ancient = _dir("ancient")
    task_dirs = [(ancient, NOW - 10_000 * DAY)]

    for disabled in (0, -1):
        decision = select_prunable(
            task_dirs, NOW, max_age_days=disabled, max_task_dirs=0,
        )
        assert decision.keep_paths == {ancient}
        assert decision.prune_paths == set()


# ---------------------------------------------------------------------------
# step-3: pure count-cap arm + union / reason tagging
# ---------------------------------------------------------------------------

def _fresh_dirs(n: int) -> list[tuple[Path, float]]:
    """n fresh dirs (well within any age window), strictly descending mtime:
    t0 is newest, t{n-1} the oldest."""
    return [(_dir(f"t{i}"), NOW - i * DAY) for i in range(n)]


def test_count_arm_keeps_newest_cap_prunes_older_tail():
    dirs = _fresh_dirs(4)  # t0 newest .. t3 oldest
    decision = select_prunable(dirs, NOW, max_age_days=0, max_task_dirs=2)

    assert decision.keep_paths == {_dir("t0"), _dir("t1")}
    assert decision.prune_paths == {_dir("t2"), _dir("t3")}
    assert decision.reasons[_dir("t2")] == "count"
    assert decision.reasons[_dir("t3")] == "count"


def test_count_exactly_at_cap_keeps_all():
    dirs = _fresh_dirs(2)
    decision = select_prunable(dirs, NOW, max_age_days=0, max_task_dirs=2)

    assert decision.keep_paths == {_dir("t0"), _dir("t1")}
    assert decision.prune_paths == set()


def test_count_cap_plus_one_prunes_single_oldest():
    dirs = _fresh_dirs(3)  # t0 newest .. t2 oldest
    decision = select_prunable(dirs, NOW, max_age_days=0, max_task_dirs=2)

    assert decision.prune_paths == {_dir("t2")}
    assert decision.reasons[_dir("t2")] == "count"
    assert decision.keep_paths == {_dir("t0"), _dir("t1")}


def test_non_positive_max_task_dirs_disables_count_pruning():
    dirs = _fresh_dirs(5)
    for disabled in (0, -1):
        decision = select_prunable(dirs, NOW, max_age_days=0, max_task_dirs=disabled)
        assert decision.prune_paths == set()
        assert decision.keep_paths == {path for path, _mtime in dirs}


def test_age_reason_alone_when_within_count_cap():
    """An old dir that still sits within the count cap is tagged 'age' only —
    the union logic must not spuriously add 'count'."""
    cutoff = NOW - 90 * DAY
    young = _dir("young")
    old = _dir("old")
    task_dirs = [(young, NOW), (old, cutoff - DAY)]

    decision = select_prunable(task_dirs, NOW, max_age_days=90, max_task_dirs=5)

    assert decision.keep_paths == {young}
    assert decision.reasons[old] == "age"


def test_union_age_and_count_reasons():
    """A dir failing BOTH bounds is 'age+count'; a dir failing only the count
    bound is 'count'."""
    cutoff = NOW - 90 * DAY
    young_a = _dir("young_a")   # newest — within count + age -> keep
    young_b = _dir("young_b")   # 2nd newest — within count + age -> keep
    young_c = _dir("young_c")   # beyond count cap but fresh -> 'count'
    old_d = _dir("old_d")       # beyond count cap AND older than cutoff -> 'age+count'
    task_dirs = [
        (young_a, NOW),
        (young_b, NOW - DAY),
        (young_c, NOW - 2 * DAY),
        (old_d, cutoff - DAY),
    ]

    decision = select_prunable(task_dirs, NOW, max_age_days=90, max_task_dirs=2)

    assert decision.keep_paths == {young_a, young_b}
    assert decision.prune_paths == {young_c, old_d}
    assert decision.reasons[young_c] == "count"
    assert decision.reasons[old_d] == "age+count"


def test_prune_reason_vocabulary_is_single_sourced():
    """AMENDMENT (review): the reason tags are emitted from the REASON_*
    constants the count-cap classifier consumes, not from parallel literals.

    The tags are wire format — they land in the JSON report's `reason_counts`,
    in the per-dir log lines, and in the count-axis classification the alarm
    keys on. Two independently editable sets of literals would let a rename at
    the emit site silently stop the alarm firing (a non-count reason simply
    falls through the `_COUNT_REASONS` filter) rather than raising. This pins
    both halves: the constants ARE the wire strings, and the classifier's set
    is derived from them.
    """
    assert (gct.REASON_AGE, gct.REASON_COUNT, gct.REASON_AGE_COUNT) == (
        "age",
        "count",
        "age+count",
    )
    assert gct._COUNT_ONLY_REASON == gct.REASON_COUNT
    assert set(gct._COUNT_REASONS) == {gct.REASON_COUNT, gct.REASON_AGE_COUNT}
    # ...and the emitter really draws from that vocabulary: across both axes,
    # every reason select_prunable produces is one of the three constants.
    task_dirs = [
        (_dir("a"), NOW),
        (_dir("b"), NOW - DAY),
        (_dir("c"), NOW - 100 * DAY),
    ]
    vocabulary = {gct.REASON_AGE, gct.REASON_COUNT, gct.REASON_AGE_COUNT}

    tight = set(select_prunable(task_dirs, NOW, 90, 1).reasons.values())
    slack = set(select_prunable(task_dirs, NOW, 90, HIGH_COUNT_CAP).reasons.values())

    assert tight == {gct.REASON_COUNT, gct.REASON_AGE_COUNT}
    assert slack == {gct.REASON_AGE}
    assert (tight | slack) == vocabulary  # all three exercised, none invented


# ---------------------------------------------------------------------------
# step-5: scan_task_dirs(root) against a real filesystem archive
# ---------------------------------------------------------------------------

def _touch(path: Path, mtime: float) -> None:
    """Create *path* (and parents) as a small file with the given mtime."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (mtime, mtime))


def test_scan_reports_newest_descendant_mtime_per_task_dir(tmp_path):
    root = tmp_path / "agent-transcripts"
    # task dir "100": a single main-session transcript.
    _touch(root / "100" / "enc" / "sid1.jsonl", NOW - 10 * DAY)
    # task dir "200": two files at different mtimes -> newest wins.
    _touch(root / "200" / "enc" / "sid2.jsonl", NOW - 50 * DAY)
    _touch(root / "200" / "enc" / "sid3.jsonl", NOW - 5 * DAY)
    # task dir "300": nested subagent transcript only.
    _touch(root / "300" / "enc" / "sid4" / "subagents" / "agent-1.jsonl", NOW - 3 * DAY)
    # a stray non-directory file directly under root -> ignored.
    _touch(root / "loose.jsonl", NOW)

    result = dict(gct.scan_task_dirs(root))

    assert set(result.keys()) == {root / "100", root / "200", root / "300"}
    assert result[root / "100"] == pytest.approx(NOW - 10 * DAY, abs=1)
    assert result[root / "200"] == pytest.approx(NOW - 5 * DAY, abs=1)  # max of the two
    assert result[root / "300"] == pytest.approx(NOW - 3 * DAY, abs=1)


def test_scan_empty_task_dir_falls_back_to_own_mtime(tmp_path):
    root = tmp_path / "agent-transcripts"
    empty = root / "999"
    empty.mkdir(parents=True)
    os.utime(empty, (NOW - 7 * DAY, NOW - 7 * DAY))

    result = dict(gct.scan_task_dirs(root))

    assert set(result.keys()) == {empty}
    assert result[empty] == pytest.approx(NOW - 7 * DAY, abs=1)


def test_scan_missing_root_returns_empty(tmp_path):
    assert gct.scan_task_dirs(tmp_path / "does-not-exist") == []


def test_scan_existing_but_empty_root_returns_empty(tmp_path):
    root = tmp_path / "agent-transcripts"
    root.mkdir(parents=True)
    assert gct.scan_task_dirs(root) == []


# ---------------------------------------------------------------------------
# amend (review): scan_task_dirs must be best-effort + never-raise under a
# stat() failure mid-scan. The archive is written CONCURRENTLY by the α
# producer hook, so a descendant transcript / task dir can vanish or become
# unstattable between the rglob walk and the stat() call (a classic TOCTOU
# race). The module docstring loudly promises "never-raise / always exit 0";
# an unguarded stat() OSError would propagate scan_task_dirs -> main ->
# traceback -> exit 1 before any pruning even starts, breaking that contract
# (unlike prune_task_dirs, which is already tested for OSError resilience).
#
# PermissionError/EACCES stands in for the whole OSError class the guard must
# survive: a bare FileNotFoundError/ENOENT is swallowed by Path.is_file() /
# Path.is_dir() (which ignore ENOENT and return False) BEFORE the guarded
# stat runs, so it cannot exercise — or crash — this code path at all.
# ---------------------------------------------------------------------------

def test_scan_survives_stat_failure_on_descendant_file(tmp_path, caplog, monkeypatch):
    """A descendant transcript that becomes unstattable mid-scan is skipped
    LOUDLY; the remaining readable files still set the dir's age and sibling
    task dirs are still scanned — the sweep never raises."""
    caplog.set_level(logging.WARNING, logger="gc_agent_transcripts")
    root = tmp_path / "agent-transcripts"
    good = root / "100" / "enc" / "good.jsonl"
    vanished = root / "100" / "enc" / "vanished.jsonl"
    _touch(good, NOW - 20 * DAY)
    _touch(vanished, NOW - 1 * DAY)  # the newest file — but it fails to stat
    _touch(root / "200" / "enc" / "sib.jsonl", NOW - 8 * DAY)

    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == vanished:
            raise PermissionError(13, "Permission denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)

    result = dict(gct.scan_task_dirs(root))  # must NOT raise

    # Sibling dir unaffected; the failing dir is still reported off its one
    # readable file (the unstattable newest file is skipped, not fatal).
    assert set(result.keys()) == {root / "100", root / "200"}
    assert result[root / "100"] == pytest.approx(NOW - 20 * DAY, abs=1)
    assert result[root / "200"] == pytest.approx(NOW - 8 * DAY, abs=1)

    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        LOG_PREFIX in m and str(vanished) in m for m in warn_msgs
    ), f"missing LOUD WARNING for the unstattable descendant; got {warn_msgs}"


def test_scan_survives_stat_failure_on_task_dir(tmp_path, caplog, monkeypatch):
    """A task dir that becomes unstattable mid-scan is skipped LOUDLY and the
    sibling dirs are still scanned — the sweep never raises."""
    caplog.set_level(logging.WARNING, logger="gc_agent_transcripts")
    root = tmp_path / "agent-transcripts"
    bad = root / "100"
    bad.mkdir(parents=True)
    _touch(root / "200" / "enc" / "sib.jsonl", NOW - 8 * DAY)

    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == bad:
            raise PermissionError(13, "Permission denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)

    result = dict(gct.scan_task_dirs(root))  # must NOT raise

    assert set(result.keys()) == {root / "200"}  # the unstattable dir dropped
    assert result[root / "200"] == pytest.approx(NOW - 8 * DAY, abs=1)

    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        LOG_PREFIX in m and str(bad) in m for m in warn_msgs
    ), f"missing LOUD WARNING for the unstattable task dir; got {warn_msgs}"


# ---------------------------------------------------------------------------
# step-7: prune_task_dirs(prune_records, *, dry_run) — best-effort + LOUD
# ---------------------------------------------------------------------------

def _make_task_dirs(root: Path, records: list[tuple[str, str]]) -> list[tuple[Path, str]]:
    """Materialise ``(name, reason)`` specs as populated task dirs under *root*;
    return the ``(task_dir_path, reason)`` prune-record list."""
    out: list[tuple[Path, str]] = []
    for name, reason in records:
        d = root / name
        (d / "enc").mkdir(parents=True)
        (d / "enc" / "x.jsonl").write_bytes(b"x")
        out.append((d, reason))
    return out


def test_prune_removes_dirs_and_logs_loud_per_removal(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gc_agent_transcripts")
    records = _make_task_dirs(tmp_path, [("100", "age"), ("200", "count")])

    outcome = gct.prune_task_dirs(records, dry_run=False)

    for d, _reason in records:
        assert not d.exists()
    assert set(outcome.removed) == {d for d, _ in records}
    assert outcome.failed == []

    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    for d, reason in records:
        assert any(
            LOG_PREFIX in m and str(d) in m and reason in m for m in info_msgs
        ), f"missing LOUD removal line for {d} (reason={reason}); got {info_msgs}"


def test_prune_dry_run_removes_nothing_but_logs_would_prune(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gc_agent_transcripts")
    records = _make_task_dirs(tmp_path, [("100", "age"), ("200", "count")])

    outcome = gct.prune_task_dirs(records, dry_run=True)

    for d, _reason in records:
        assert d.exists()  # dry-run deletes nothing
    assert outcome.removed == []
    assert outcome.failed == []

    msgs = [r.getMessage() for r in caplog.records]
    for d, _reason in records:
        assert any(
            LOG_PREFIX in m and "would prune" in m and str(d) in m for m in msgs
        ), f"missing 'would prune' line for {d}; got {msgs}"


def test_prune_best_effort_on_rmtree_oserror(tmp_path, caplog, monkeypatch):
    """A per-dir rmtree OSError is logged at WARNING + counted in `failed`, the
    sweep never raises, and the sibling dirs are still removed."""
    caplog.set_level(logging.INFO, logger="gc_agent_transcripts")
    records = _make_task_dirs(
        tmp_path, [("100", "age"), ("200", "count"), ("300", "age+count")]
    )
    fail_dir = records[1][0]  # the "200" dir

    real_rmtree = shutil.rmtree

    def fake_rmtree(path, *args, **kwargs):
        if Path(path) == fail_dir:
            raise OSError(28, "No space left on device")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fake_rmtree)

    outcome = gct.prune_task_dirs(records, dry_run=False)  # must not raise

    assert fail_dir.exists()  # the failing dir survives
    assert fail_dir in outcome.failed
    assert set(outcome.removed) == {records[0][0], records[2][0]}
    assert not records[0][0].exists()
    assert not records[2][0].exists()

    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        LOG_PREFIX in m and str(fail_dir) in m for m in warn_msgs
    ), f"missing WARNING line for failed dir {fail_dir}; got {warn_msgs}"


# ---------------------------------------------------------------------------
# step-9: drift guard — the stdlib mirror must equal α's canonical config
# ---------------------------------------------------------------------------

def test_default_constants_match_orchestrator_config():
    """DRIFT GUARD: the GC is stdlib-only and mirrors α's retention caps as
    module constants instead of importing OrchestratorConfig, and takes its
    archive root from shared.project_layout.agent_transcripts_dir. Neither may
    silently diverge from the canonical
    orchestrator.config.{TranscriptArchiveConfig,RetentionConfig} defaults — a
    divergence here would prune against the wrong root/caps. Value equality
    (not docstring/introspection), mirroring
    test_drain_check.test_default_fleet_dir_matches_orchestrator_fleet_heartbeat.
    """
    from orchestrator.config import RetentionConfig, TranscriptArchiveConfig
    from shared.project_layout import agent_transcripts_dir

    assert agent_transcripts_dir(Path('/p')) == Path('/p') / TranscriptArchiveConfig().root
    assert gct.DEFAULT_MAX_AGE_DAYS == RetentionConfig().max_age_days == 90
    # max_task_dirs is a DERIVED bound, re-derived against the live archive by
    # test_max_task_dirs_is_derived_from_live_archive_rate below. Kept as exact
    # equality on both sides: this guard exists to catch one site moving
    # without the others, which an inequality would let through.
    assert gct.DEFAULT_MAX_TASK_DIRS == RetentionConfig().max_task_dirs == 100000


# ---------------------------------------------------------------------------
# step-11: CLI end-to-end via subprocess — build_parser() / main()
# ---------------------------------------------------------------------------

SCRIPT = Path(__file__).parent.parent / "gc_agent_transcripts.py"


def _run_cli(*args):
    """Drive the GC CLI as a real subprocess (inherits the parent env / PATH).

    stdout carries the machine-readable JSON report; stderr carries the LOUD
    human log lines (basicConfig logs to stderr), so ``json.loads(stdout)`` sees
    pure JSON.
    """
    return subprocess.run(
        ["python3", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def _make_cli_archive(root: Path, specs: list[tuple[str, float]]) -> None:
    """Build ``<root>/<name>/enc/session.jsonl`` for each ``(name, mtime)``,
    stamping the transcript mtime via ``os.utime`` so ``scan_task_dirs`` reads
    it as that task dir's retention age."""
    root.mkdir(parents=True, exist_ok=True)
    for name, mtime in specs:
        transcript = root / name / "enc" / "session.jsonl"
        transcript.parent.mkdir(parents=True)
        transcript.write_bytes(b"x")
        os.utime(transcript, (mtime, mtime))


# 5 fresh dirs (all within the age cap), distinct mtimes: "100" newest ...
# "104" oldest. Newest-first order is 100, 101, 102, 103, 104.
def _five_fresh_specs() -> list[tuple[str, float]]:
    return [(str(100 + i), NOW - i * DAY) for i in range(5)]


def test_cli_count_cap_prunes_oldest_over_cap(tmp_path):
    """(a) A low --max-task-dirs over an N>cap archive removes the oldest
    (N-cap) dirs from disk, prints a LOUD log to stderr, exits 0, and emits a
    JSON report with removed>0."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "0",  # disable the age axis — isolate the count cap
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    # cap=2 keeps the 2 newest (100, 101); prunes the 3 oldest (102, 103, 104).
    assert (root / "100").exists()
    assert (root / "101").exists()
    for name in ("102", "103", "104"):
        assert not (root / name).exists(), f"{name} should have been pruned"

    report = json.loads(result.stdout)
    assert report["removed"] == 3
    assert report["check"] is False
    # LOUD: the greppable prefix reaches stderr; real-run, not a dry-run.
    assert LOG_PREFIX in result.stderr
    assert "would prune" not in result.stderr


def test_cli_default_caps_keep_everything(tmp_path):
    """(b) With the default (large) caps, nothing is removed and exit is 0."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli("--root", str(root), "--now", str(NOW))

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    for i in range(5):
        assert (root / str(100 + i)).exists()
    report = json.loads(result.stdout)
    assert report["removed"] == 0


def test_cli_check_is_dry_run(tmp_path):
    """(c) --check over the same over-cap archive exits 0, deletes NOTHING,
    logs 'would prune', and reports check=true / removed=0."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "0",
        "--check",
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    for i in range(5):
        assert (root / str(100 + i)).exists()  # dry-run deletes nothing
    report = json.loads(result.stdout)
    assert report["check"] is True
    assert report["removed"] == 0
    assert "would prune" in result.stderr


def test_cli_empty_root_is_noop(tmp_path):
    """(d) An existing-but-empty archive root is a no-op, exit 0."""
    root = tmp_path / "agent-transcripts"
    root.mkdir(parents=True)

    result = _run_cli("--root", str(root), "--now", str(NOW))

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    report = json.loads(result.stdout)
    assert report["removed"] == 0


def test_cli_absent_root_is_noop(tmp_path):
    """(e) An ABSENT archive root is a no-op, exit 0."""
    root = tmp_path / "does-not-exist"

    result = _run_cli("--root", str(root), "--now", str(NOW))

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    report = json.loads(result.stdout)
    assert report["removed"] == 0


# ---------------------------------------------------------------------------
# step-1 (task 3621): observed_daily_rate(task_dirs) — the DERIVED task-dir
# arrival-rate sampler that sizes the count cap.
#
# The cap must be a DERIVED bound that re-derives itself against real archive
# throughput, not a magic number that silently binds when the fleet speeds up.
# These tests pin the sampler against a SYNTHETIC archive with a per-day
# arrival pattern known by construction, fed through the production
# scan_task_dirs so the sampler consumes exactly the (path, mtime) shape the
# GC already prunes on.
# ---------------------------------------------------------------------------

# The UTC day bucket holding NOW, so a synthetic archive can be stamped into
# known consecutive day buckets exactly the way scan_task_dirs' mtimes fall.
NOW_DAY = int(NOW // DAY)


def _archive_with_daily_arrivals(root: Path, counts: list[int]) -> None:
    """Materialise an archive whose task dirs land in KNOWN consecutive UTC day
    buckets: ``counts[i]`` task dirs in the i-th day, OLDEST day first, with the
    last entry landing in NOW's own day bucket.

    Each dir holds one transcript stamped MID-day, so the bucket a dir falls in
    is unambiguous regardless of rounding. ``counts[0]`` and ``counts[-1]`` must
    be > 0: they define the observed span's boundary buckets, which
    observed_daily_rate drops as partial by construction.
    """
    first_day = NOW_DAY - (len(counts) - 1)
    for offset, count in enumerate(counts):
        mtime = (first_day + offset) * DAY + DAY / 2
        for n in range(count):
            _touch(root / f"d{offset}_{n}" / "enc" / "session.jsonl", mtime)


def _rate_for(root: Path):
    """Derive the observed rate the same way the live guard does: scan the
    archive with the production scanner, then sample its mtimes."""
    return gct.observed_daily_rate(gct.scan_task_dirs(root))


def test_observed_rate_peak_is_the_busiest_complete_day(tmp_path):
    """(a) peak_per_day IS the injected burst-day dir count, and the other
    fields report the sample honestly rather than only the buckets that
    happened to drive the peak."""
    root = tmp_path / "agent-transcripts"
    #        boundary  <------------ interior (8 days) ------------>  boundary
    counts = [3,        1, 1, 5, 1, 1, 1, 1, 1,                       2]
    _archive_with_daily_arrivals(root, counts)

    rate = _rate_for(root)

    assert rate is not None
    assert rate.peak_per_day == 5          # the injected burst day
    assert rate.complete_days == 8         # span minus the two partial ends
    assert rate.span_days == 10            # every observed bucket, ends included
    assert rate.sample_dirs == sum(counts) == 17   # the WHOLE sample, honestly
    assert rate.mean_per_day == pytest.approx(12 / 8)  # interior dirs / interior days


def test_observed_rate_counts_idle_interior_days_as_days(tmp_path):
    """(b) A zero-arrival interior day IS a day: it lowers the mean and does
    NOT shrink complete_days. The live archive has genuinely idle days, and
    dropping them would inflate the mean and overstate steady-state throughput.
    """
    root = tmp_path / "agent-transcripts"
    #        bnd  <-------- interior: 3 of the 8 days are idle -------->  bnd
    counts = [1,   2, 0, 0, 2, 2, 2, 0, 2,                                1]
    _archive_with_daily_arrivals(root, counts)

    rate = _rate_for(root)

    assert rate is not None
    # Idle days are still days. Were they dropped instead, this would read
    # complete_days == 5 and mean_per_day == 2.0.
    assert rate.complete_days == 8
    assert rate.mean_per_day == pytest.approx(10 / 8)
    assert rate.peak_per_day == 2
    assert rate.sample_dirs == sum(counts) == 12


def test_observed_rate_drops_partial_boundary_buckets(tmp_path):
    """(c) The FIRST and LAST day buckets are partial BY CONSTRUCTION (the
    sample starts and ends mid-day), so neither may set the peak — even when it
    holds more dirs than any complete interior day.

    Direction matters: a partial trailing bucket UNDERSTATES the rate (the live
    archive's trailing bucket held a handful of dirs against a ~90-dir peak), and
    silently weakening the derived bound is the exact failure the derived cap
    exists to prevent.
    """
    root = tmp_path / "agent-transcripts"
    #        BIG boundary  <---- interior: every day holds 1 ---->  BIG boundary
    counts = [12,           1, 1, 1, 1, 1, 1, 1, 1,                 9]
    _archive_with_daily_arrivals(root, counts)

    rate = _rate_for(root)

    assert rate is not None
    assert rate.peak_per_day == 1, (
        "a partial boundary bucket must never set the peak"
    )
    assert rate.complete_days == 8
    assert rate.span_days == 10
    # The dropped dirs are still reported in the raw sample size — dropping them
    # from the RATE is a methodology choice, not a reason to under-report.
    assert rate.sample_dirs == sum(counts) == 29


def test_observed_rate_is_none_for_absent_root(tmp_path):
    """(d) An absent archive root yields no sample — None, never a zero rate.

    A zero rate would satisfy any cap trivially, so absence MUST be
    distinguishable from "measured and fine".
    """
    assert _rate_for(tmp_path / "does-not-exist") is None


def test_observed_rate_is_none_for_empty_root(tmp_path):
    """(d) An existing-but-empty archive root likewise yields None."""
    root = tmp_path / "agent-transcripts"
    root.mkdir(parents=True)

    assert _rate_for(root) is None


def test_observed_rate_is_none_below_min_sample_days(tmp_path):
    """(d) A sample with fewer than MIN_RATE_SAMPLE_DAYS COMPLETE interior days
    is too sparse to read a peak from, and returns None rather than a weak
    number. Pinned either side of the threshold, driven off the constant."""
    min_days = gct.MIN_RATE_SAMPLE_DAYS

    # span = min_days + 1  ->  complete interior days = min_days - 1: too sparse.
    sparse = tmp_path / "sparse"
    _archive_with_daily_arrivals(sparse, [1] * (min_days + 1))
    assert _rate_for(sparse) is None

    # One more day of span clears the bar: complete interior days == min_days.
    enough = tmp_path / "enough"
    _archive_with_daily_arrivals(enough, [1] * (min_days + 2))
    rate = _rate_for(enough)
    assert rate is not None
    assert rate.complete_days == min_days


def test_observed_rate_is_none_for_single_day_sample(tmp_path):
    """(d) A one-day span has NO complete interior bucket at all (both ends are
    partial), so it must return None rather than a degenerate zero-day mean."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, [5])

    assert _rate_for(root) is None


# ---------------------------------------------------------------------------
# step-3 (task 3621): required_max_task_dirs(...) — the NON-VACUITY proof.
#
# The live derived-bound guard (below) is inert in a fresh checkout by design:
# with no archive to measure it skips. So the guarantee that the bound is a
# REAL check and not arithmetic-on-literals-that-can-never-fail has to be made
# here, host-independently: over a synthetic archive whose peak is known by
# construction, the exact comparison the live guard makes is shown to FAIL for
# a too-small cap and PASS for an adequate one.
# ---------------------------------------------------------------------------

def test_required_max_task_dirs_is_falsifiable_against_a_known_peak(tmp_path):
    """(a)+(b) The live guard's comparison CAN fail.

    Over an archive whose derived peak is 5/day by construction, a
    deliberately-small cap sits BELOW the requirement and an adequate one
    clears it — the same `cap >= required_max_task_dirs(peak, age, factor)`
    expression, evaluating both ways.
    """
    root = tmp_path / "agent-transcripts"
    #        bnd  <---- interior: 8 days, busiest holds 5 ---->  bnd
    _archive_with_daily_arrivals(root, [1, 1, 5, 1, 1, 1, 1, 1, 1, 1])

    rate = _rate_for(root)
    assert rate is not None
    assert rate.peak_per_day == 5  # known by construction

    required = gct.required_max_task_dirs(
        rate.peak_per_day, gct.DEFAULT_MAX_AGE_DAYS, gct.RETENTION_SAFETY_FACTOR
    )
    # 5/day x 90 days x factor — nothing here is a literal the test controls.
    assert required == 5 * gct.DEFAULT_MAX_AGE_DAYS * gct.RETENTION_SAFETY_FACTOR

    too_small = required - 1
    assert not (too_small >= required), (
        "the derived-bound comparison must be able to FAIL — a guard that "
        "cannot go red is measuring nothing"
    )
    # ...and it CLEARS for an adequate cap. Both sides use the shipped
    # constant rather than a value this test made up, so neither direction is
    # arithmetic on locally-chosen numbers.
    assert required <= gct.DEFAULT_MAX_TASK_DIRS

    # AND THE SHIPPED CAP ITSELF IS REACHABLE. The two assertions above show
    # the COMPARISON can go either way; this one shows the live guard's actual
    # subject can. A plausible throughput rise — twice the module's recorded
    # measurement, read from the module rather than copied here so one
    # re-derivation updates one place — really does exceed the cap we ship.
    # Without this, raising DEFAULT_MAX_TASK_DIRS to 10**9 would leave every
    # test in this file green while the live guard became permanently vacuous,
    # which is the exact failure mode this section exists to rule out.
    doubled_peak = 2 * gct.MEASURED_PEAK_PER_DAY
    required_at_doubled_peak = gct.required_max_task_dirs(
        doubled_peak, gct.DEFAULT_MAX_AGE_DAYS, gct.RETENTION_SAFETY_FACTOR
    )
    assert required_at_doubled_peak > gct.DEFAULT_MAX_TASK_DIRS, (
        f"a {doubled_peak}/day peak requires "
        f"{required_at_doubled_peak} dirs but DEFAULT_MAX_TASK_DIRS is "
        f"{gct.DEFAULT_MAX_TASK_DIRS} — the shipped cap is now so large that "
        "no realistic archive rate can trip the live derived-bound guard, "
        "which makes that guard vacuous. Either the cap was raised far beyond "
        "its derivation, or this test's reference peak needs re-deriving from "
        "a fresh measurement (see "
        "scripts/gc_agent_transcripts.py::MEASURED_PEAK_PER_DAY)."
    )


def test_shipped_cap_clears_the_recorded_peak_measurement():
    """The shipped cap holds a full age window at the last RECORDED live peak.

    Host-independent: the live guard skips wherever there is no archive (any
    checkout on a host without the live archive, e.g. a fresh clone
    elsewhere), so this checks the shipped cap against
    the module's recorded measurement instead. With the falsifiability test
    above it holds the cap inside [required(peak), required(2 x peak)).
    """
    peak = gct.MEASURED_PEAK_PER_DAY
    assert isinstance(peak, int)
    # A zero recorded peak would make the bound below satisfiable by any cap.
    assert peak > 0

    required = gct.required_max_task_dirs(
        peak, gct.DEFAULT_MAX_AGE_DAYS, gct.RETENTION_SAFETY_FACTOR
    )
    assert required <= gct.DEFAULT_MAX_TASK_DIRS, (
        f"the recorded peak of {peak}/day requires {required} dirs but "
        f"DEFAULT_MAX_TASK_DIRS is {gct.DEFAULT_MAX_TASK_DIRS} — the shipped "
        "cap would prune oldest-first at the fleet's last measured throughput."
    )


def test_required_max_task_dirs_strictly_increases_with_peak_rate():
    """(c) A throughput RISE genuinely raises the bar; it is not absorbed.

    This is the property that makes the cap re-derive rather than sit green
    forever — the live peak already moved 71 -> ~90/day between the PRD's
    measurement and this task's.
    """
    requirements = [
        gct.required_max_task_dirs(peak, gct.DEFAULT_MAX_AGE_DAYS, gct.RETENTION_SAFETY_FACTOR)
        for peak in (1, 2, 50, 90, 91, 200)
    ]
    assert requirements == sorted(requirements)
    assert len(set(requirements)) == len(requirements)  # STRICTLY increasing


def test_required_max_task_dirs_strictly_increases_with_safety_factor():
    """(c) A larger safety factor demands a larger cap, monotonically."""
    requirements = [
        gct.required_max_task_dirs(90, gct.DEFAULT_MAX_AGE_DAYS, factor)
        for factor in (1, 1.5, 2, 3, 5)
    ]
    assert requirements == sorted(requirements)
    assert len(set(requirements)) == len(requirements)  # STRICTLY increasing


def test_required_max_task_dirs_rounds_up():
    """(d) A fractional requirement rounds UP, never down into false headroom.

    Rounding 1.5 down to 1 would report the cap as adequate when it is half a
    dir short — small per-day, but it is the direction that hides truncation.
    """
    assert gct.required_max_task_dirs(1, 1, 1.5) == 2
    assert gct.required_max_task_dirs(2.5, 1, 1) == 3
    assert gct.required_max_task_dirs(1, 3, 1.1) == 4  # 3.3 -> 4
    # An exact integer is NOT inflated by the rounding.
    assert gct.required_max_task_dirs(2, 3, 2) == 12


def test_retention_safety_factor_is_at_least_one():
    """(e) A factor below 1 would size the cap UNDER the plain 90-day
    projection of the observed rate — quietly re-admitting the very truncation
    the derived bound exists to prevent."""
    assert gct.RETENTION_SAFETY_FACTOR >= 1


# ---------------------------------------------------------------------------
# task 5278: summarize_derived_bound(task_dirs, max_age_days, max_task_dirs) —
# the derived bound re-measured on every sweep, as a block of the JSON report.
#
# The live re-measurement of the count cap runs on the nightly sweep, not in
# verify (plans/transcript-preservation-seam-prd.md D11): the report carries
# `derived_bound`, and scripts/gc_agent_transcripts_alarm.py escalates a
# breach. These tests pin that block over synthetic archives whose peak is
# known by construction, read back through the production scan_task_dirs.
# ---------------------------------------------------------------------------

# Every derived_bound block carries exactly these keys, measured or not, so a
# machine reader branches on values and never on key presence.
DERIVED_BOUND_KEYS = {
    "measured",
    "peak_per_day",
    "mean_per_day",
    "complete_days",
    "safety_factor",
    "required_max_task_dirs",
    "max_task_dirs",
    "breached",
}

#                        bnd  <---- interior: 8 days, busiest holds 5 ---->  bnd
_KNOWN_PEAK_ARRIVALS = [1,   1, 5, 1, 1, 1, 1, 1, 1,                        1]
_KNOWN_PEAK = 5


def _derived_bound_for(root: Path, *, max_age_days: int, max_task_dirs: int) -> dict:
    return gct.summarize_derived_bound(
        gct.scan_task_dirs(root), max_age_days, max_task_dirs
    )


def _known_peak_requirement(max_age_days: int = gct.DEFAULT_MAX_AGE_DAYS) -> int:
    return gct.required_max_task_dirs(
        _KNOWN_PEAK, max_age_days, gct.RETENTION_SAFETY_FACTOR
    )


def test_derived_bound_breached_when_the_cap_is_below_the_measured_requirement(tmp_path):
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)
    required = _known_peak_requirement()

    block = _derived_bound_for(
        root, max_age_days=gct.DEFAULT_MAX_AGE_DAYS, max_task_dirs=required - 1
    )

    assert block["breached"] is True
    assert block["measured"] is True
    assert block["peak_per_day"] == _KNOWN_PEAK
    assert block["mean_per_day"] == pytest.approx(12 / 8)
    assert block["complete_days"] == 8
    assert block["required_max_task_dirs"] == required
    assert block["max_task_dirs"] == required - 1
    assert block["safety_factor"] == gct.RETENTION_SAFETY_FACTOR
    assert set(block) == DERIVED_BOUND_KEYS


def test_derived_bound_holds_at_a_cap_equal_to_the_requirement(tmp_path):
    """The boundary: a cap that exactly equals the requirement holds a full
    window at the measured peak, so it is not a breach."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)
    required = _known_peak_requirement()

    block = _derived_bound_for(
        root, max_age_days=gct.DEFAULT_MAX_AGE_DAYS, max_task_dirs=required
    )

    assert block["breached"] is False
    assert block["measured"] is True
    assert block["required_max_task_dirs"] == required
    assert set(block) == DERIVED_BOUND_KEYS


@pytest.mark.parametrize("archive", ["too_sparse", "absent"])
def test_derived_bound_unmeasured_sample_reports_none_never_zero(tmp_path, archive):
    """A sample observed_daily_rate cannot measure is reported as unmeasured.

    Its measurements are None, never 0: a zero peak would make any cap look
    adequate, so absence must read as absence. An unmeasured bound is never
    breached — there is nothing to breach it with.
    """
    root = tmp_path / "agent-transcripts"
    if archive == "too_sparse":
        _archive_with_daily_arrivals(root, [1] * (gct.MIN_RATE_SAMPLE_DAYS + 1))

    block = _derived_bound_for(
        root, max_age_days=gct.DEFAULT_MAX_AGE_DAYS, max_task_dirs=1
    )

    assert block["measured"] is False
    assert block["peak_per_day"] is None
    assert block["mean_per_day"] is None
    assert block["complete_days"] is None
    assert block["required_max_task_dirs"] is None
    assert block["breached"] is False
    assert block["max_task_dirs"] == 1
    assert block["safety_factor"] == gct.RETENTION_SAFETY_FACTOR
    assert set(block) == DERIVED_BOUND_KEYS


@pytest.mark.parametrize("max_task_dirs", [0, -1])
def test_derived_bound_never_breaches_a_disabled_count_axis(tmp_path, max_task_dirs):
    """A non-positive cap disables the count axis: it prunes nothing, so it
    cannot truncate any window and there is no requirement for it to meet."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)

    block = _derived_bound_for(
        root, max_age_days=gct.DEFAULT_MAX_AGE_DAYS, max_task_dirs=max_task_dirs
    )

    assert block["breached"] is False
    assert block["required_max_task_dirs"] is None
    assert block["measured"] is True
    assert block["peak_per_day"] == _KNOWN_PEAK
    assert block["max_task_dirs"] == max_task_dirs
    assert set(block) == DERIVED_BOUND_KEYS


@pytest.mark.parametrize("max_age_days", [0, -1])
def test_derived_bound_has_no_requirement_without_an_age_window(tmp_path, max_age_days):
    """With the age axis off there is no window for the count cap to hold, so
    the requirement (window x peak x factor) is undefined rather than zero."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)

    block = _derived_bound_for(root, max_age_days=max_age_days, max_task_dirs=1)

    assert block["required_max_task_dirs"] is None
    assert block["breached"] is False
    assert block["measured"] is True
    assert set(block) == DERIVED_BOUND_KEYS


def test_gc_report_carries_the_derived_bound_block(tmp_path):
    """build_gc_report measures the derived bound from the scan and caps it
    already holds — no second scan, no extra arguments."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)
    scanned = gct.scan_task_dirs(root)
    caps = (gct.DEFAULT_MAX_AGE_DAYS, _known_peak_requirement() - 1)

    report = gct.build_gc_report(
        root=root,
        scanned=scanned,
        decision=select_prunable(scanned, NOW, *caps),
        outcome=gct.PruneOutcome(),
        caps=caps,
        now=NOW,
        check=True,
    )

    assert report["derived_bound"] == gct.summarize_derived_bound(scanned, *caps)
    assert report["derived_bound"]["breached"] is True


def test_cli_reports_a_breached_derived_bound_and_still_exits_zero(tmp_path):
    """The breach is a FORECAST carried in the report: the count cap has not
    bound yet (22 dirs against a cap of over a thousand), the sweep exits 0,
    and the report is the only place the signal lives."""
    root = tmp_path / "agent-transcripts"
    _archive_with_daily_arrivals(root, _KNOWN_PEAK_ARRIVALS)
    required = _known_peak_requirement()

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", str(required - 1),
        "--check",
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    report = json.loads(result.stdout)
    assert report["derived_bound"]["breached"] is True
    assert report["derived_bound"]["peak_per_day"] == _KNOWN_PEAK
    assert report["derived_bound"]["required_max_task_dirs"] == required
    assert report["count_cap"]["bound"] is False
    assert report["pruned"] == 0


# ---------------------------------------------------------------------------
# step-5 (task 3621): the count cap re-derived against the LIVE archive.
#
# Meaningful on a live host, inert in a fresh checkout: with no archive (or too
# sparse a one) it SKIPS rather than passing, so silence stays legible in the
# pytest output as "not measured" instead of masquerading as a green check.
# ---------------------------------------------------------------------------

def test_max_task_dirs_is_derived_from_live_archive_rate():
    """DERIVED BOUND: max_task_dirs must hold a FULL max_age_days window of the
    archive's real peak throughput, with headroom.

    The count cap prunes OLDEST-FIRST, so if it binds it truncates the 90-day
    retention window from the forensic end while the sweep still reports a
    90-day policy. This guard re-measures the live archive every run, so a
    fleet that speeds up trips the test instead of silently losing history.
    """
    root = gct.default_archive_root()
    if not root.is_dir():
        pytest.skip(
            f"no live archive at {root} — nothing to derive the cap from "
            "(host-independent falsifiability is covered by "
            "test_required_max_task_dirs_is_falsifiable_against_a_known_peak)"
        )

    scanned = gct.scan_task_dirs(root)
    rate = gct.observed_daily_rate(scanned)
    if rate is None:
        pytest.skip(
            f"live archive at {root} holds {len(scanned)} task dirs spanning "
            f"fewer than {gct.MIN_RATE_SAMPLE_DAYS} complete days — too sparse "
            "to derive a rate from"
        )

    # NON-DEGENERATE before it is consumed. A zero rate would make the bound
    # below satisfiable by ANY cap, leaving this guard permanently green while
    # measuring nothing — the exact vacuity trap it exists to avoid.
    assert rate.sample_dirs > 0, "degenerate sample: no task dirs measured"
    assert rate.peak_per_day > 0, "degenerate sample: zero peak arrival rate"

    required = gct.required_max_task_dirs(
        rate.peak_per_day, gct.DEFAULT_MAX_AGE_DAYS, gct.RETENTION_SAFETY_FACTOR
    )

    assert required <= gct.DEFAULT_MAX_TASK_DIRS, (
        "retention count cap is too small for the archive's MEASURED "
        "throughput: it will prune oldest-first and silently truncate the "
        f"{gct.DEFAULT_MAX_AGE_DAYS}-day retention window.\n"
        f"  archive root ..... {root}\n"
        f"  sample ........... {rate.sample_dirs} task dirs over "
        f"{rate.span_days} days ({rate.complete_days} complete)\n"
        f"  observed peak .... {rate.peak_per_day}/day "
        f"(mean {rate.mean_per_day:.1f}/day)\n"
        f"  safety factor .... {gct.RETENTION_SAFETY_FACTOR} (provenance is the "
        "RETENTION_SAFETY_FACTOR comment; the measurement it was derived from "
        "is scripts/gc_agent_transcripts.py::MEASURED_PEAK_PER_DAY — "
        "re-measure before trusting it)\n"
        f"  REQUIRED cap ..... {required} = ceil({rate.peak_per_day}/day"
        f" x {gct.DEFAULT_MAX_AGE_DAYS} days x {gct.RETENTION_SAFETY_FACTOR})\n"
        f"  current cap ...... {gct.DEFAULT_MAX_TASK_DIRS}\n"
        "TO FIX: re-derive the cap from the numbers above (ruling: "
        "plans/transcript-preservation-seam-prd.md D8) and raise ALL FIVE "
        "lock-step sites in ONE commit, or any single commit is red:\n"
        "  1. orchestrator/src/orchestrator/config.py  RetentionConfig.max_task_dirs\n"
        "  2. scripts/gc_agent_transcripts.py  DEFAULT_MAX_TASK_DIRS and "
        "MEASURED_PEAK_PER_DAY (record the observed peak above; never lower "
        "it to follow a smaller re-measurement), plus the module docstring's "
        "--max-task-dirs usage example\n"
        "  3. orchestrator/tests/test_transcript_archive_config.py  defaults test\n"
        "  4. orchestrator/tests/test_transcript_archive_config.py  whole-submodel "
        "reload rider assertion\n"
        "  5. scripts/tests/test_transcript_archival_boundary_gate.py  the E8 "
        "gate's default-caps no-op assertion\n"
        "  ...plus this file's test_default_constants_match_orchestrator_config "
        "drift guard.\n"
        "The authoritative list is whatever "
        "`grep -rn 'DEFAULT_MAX_TASK_DIRS\\|max_task_dirs' --include='*.py' "
        "--include='*.yaml'` returns outside plans/ and .worktrees/ — that "
        "grep found site 5 only AFTER a commit raising the other four left the "
        "tree red (esc-3621-2). Re-run it; do not trust this list to have "
        "stayed complete."
    )


# ---------------------------------------------------------------------------
# step-7 (task 3621): summarize_count_cap(task_dirs, decision, now,
# max_task_dirs, max_age_days) — a binding count cap is a STRUCTURED FACT, not
# a silent one.
#
# The count axis prunes OLDEST-FIRST, so when it binds it truncates the age
# window from the forensic end while the sweep still reports the full
# max_age_days policy. The defect this leaf fixes is that the two prune causes
# are INDISTINGUISHABLE in the output. These tests pin the pure summariser
# that makes them distinguishable, driven through the production
# select_prunable so the reasons under test are the ones the GC really emits.
#
# The alarm is deliberately NARROW: it fires only on a dir whose reason is
# EXACTLY 'count' — fresh enough to keep by age, dropped by count. A dir tagged
# 'age+count' would have died of age anyway, so the cap cost nothing and
# warning about it would be a false positive (INV-4 is loud-over-silent, not
# noisy-over-useful: an alarm that cries wolf trains operators to ignore it).
# ---------------------------------------------------------------------------

# Every count_cap block carries exactly these keys, bound or not, so a machine
# reader keys on `bound` and never has to branch on key presence.
COUNT_CAP_KEYS = {
    "bound",
    "age_axis_disabled",
    "max_task_dirs",
    "pruned",
    "truncated",
    "oldest_dropped_age_days",
    "effective_window_days",
}


def _summarize(task_dirs, *, max_age_days, max_task_dirs):
    """Classify *task_dirs* through the production select_prunable, then
    summarise the count axis over that real decision."""
    decision = select_prunable(task_dirs, NOW, max_age_days, max_task_dirs)
    return gct.summarize_count_cap(
        task_dirs, decision, NOW, max_task_dirs, max_age_days
    )


def test_count_cap_unbound_when_nothing_was_pruned():
    """Nothing pruned at all — the cap is slack, which is the normal posture
    the raised (derived) cap is sized to guarantee."""
    block = _summarize(_fresh_dirs(3), max_age_days=90, max_task_dirs=HIGH_COUNT_CAP)

    assert block["bound"] is False
    assert block["max_task_dirs"] == HIGH_COUNT_CAP
    assert block["pruned"] == 0
    assert block["truncated"] == 0
    # Age fields are None (not 0) when the count axis dropped nothing: absence
    # of a measurement must not read as a measured zero.
    assert block["oldest_dropped_age_days"] is None
    assert block["effective_window_days"] is None
    assert set(block) == COUNT_CAP_KEYS


def test_count_cap_unbound_when_only_the_age_axis_pruned():
    """An AGE prune is the policy working as designed — it must never raise
    the count-cap alarm."""
    task_dirs = [
        (_dir("a"), NOW),
        (_dir("b"), NOW - DAY),
        (_dir("old"), NOW - 100 * DAY),
    ]

    decision = select_prunable(task_dirs, NOW, 90, 5)
    assert decision.reasons == {_dir("old"): "age"}  # the count axis is slack

    block = gct.summarize_count_cap(task_dirs, decision, NOW, 5, 90)
    assert block["bound"] is False
    assert block["pruned"] == 0
    assert block["truncated"] == 0
    assert block["oldest_dropped_age_days"] is None
    assert block["effective_window_days"] is None


def test_count_cap_unbound_when_the_axis_is_disabled():
    """A non-positive cap DISABLES the count axis; a disabled axis cannot be
    binding, whatever the age axis did."""
    task_dirs = [
        (_dir("a"), NOW),
        (_dir("b"), NOW - DAY),
        (_dir("c"), NOW - 2 * DAY),
    ]

    for disabled in (0, -1):
        block = _summarize(task_dirs, max_age_days=90, max_task_dirs=disabled)
        assert block["bound"] is False, disabled
        assert block["pruned"] == 0
        assert block["truncated"] == 0
        assert block["max_task_dirs"] == disabled
        assert set(block) == COUNT_CAP_KEYS


def test_count_cap_reports_when_the_AGE_axis_is_disabled():
    """AMENDMENT (review): under count-only retention the block SAYS so.

    With ``max_age_days <= 0`` the age axis is off, so select_prunable tags
    every count drop exactly 'count' and `bound` is True on every single sweep.
    Design decision 1 rules that fire correct — with the age axis off the count
    cap genuinely IS the only retention policy — so `bound` is left alone. What
    was missing is the CONTEXT that makes it readable: there is no advertised
    age window for the cap to have truncated, so the window-truncation claim
    and its 'x max_age_days x rate x factor' remediation do not apply. That is
    now a structured fact rather than something a reader has to infer from
    `caps`, and a consumer wanting only genuine truncation reads
    `bound and not age_axis_disabled`.
    """
    task_dirs = [
        (_dir("a"), NOW),
        (_dir("b"), NOW - DAY),
        (_dir("c"), NOW - 2 * DAY),
    ]

    for disabled in (0, -1):
        block = _summarize(task_dirs, max_age_days=disabled, max_task_dirs=1)

        assert block["age_axis_disabled"] is True, disabled
        # D1 stands: the count cap is the only policy, so it still fires.
        assert block["bound"] is True, disabled
        assert block["pruned"] == 2
        assert block["truncated"] == 2
        assert set(block) == COUNT_CAP_KEYS

    # ...and the flag is keyed on the AGE cap alone: an enabled age axis reads
    # False whether or not the count axis is the thing that bound.
    for max_task_dirs in (1, HIGH_COUNT_CAP):
        block = _summarize(task_dirs, max_age_days=90, max_task_dirs=max_task_dirs)
        assert block["age_axis_disabled"] is False, max_task_dirs


def test_count_cap_unbound_when_every_count_drop_would_have_died_of_age():
    """THE FALSE-ALARM CASE. The count axis dropped dirs, but every one is
    tagged 'age+count' — each fails the age cap independently, so the count cap
    cost no forensic window and must NOT alarm. `pruned` still reports the
    drops honestly; only `truncated` (and therefore `bound`) stays at zero."""
    task_dirs = [
        (_dir("a"), NOW),                  # rank 0 — kept
        (_dir("b"), NOW - DAY),            # rank 1 — kept
        (_dir("c"), NOW - 100 * DAY),      # rank 2 — beyond cap AND past age
        (_dir("d"), NOW - 120 * DAY),      # rank 3 — beyond cap AND past age
    ]

    decision = select_prunable(task_dirs, NOW, 90, 2)
    assert decision.reasons == {_dir("c"): "age+count", _dir("d"): "age+count"}

    block = gct.summarize_count_cap(task_dirs, decision, NOW, 2, 90)
    assert block["bound"] is False
    assert block["pruned"] == 2       # the count axis really did touch both
    assert block["truncated"] == 0    # ...but neither cost a day of window
    assert block["oldest_dropped_age_days"] == 120.0
    # No dir was dropped INSIDE the age window, so there is no truncated
    # window depth to report.
    assert block["effective_window_days"] is None


def test_count_cap_bound_when_a_dir_fresh_enough_to_keep_is_dropped_by_count():
    """THE ALARM CASE. A dir tagged EXACTLY 'count' was fresh enough for the
    age policy to keep and was dropped anyway — that is the 90-day window being
    truncated from the forensic end."""
    task_dirs = [
        (_dir("a"), NOW),                  # rank 0 — kept
        (_dir("b"), NOW - DAY),            # rank 1 — kept
        (_dir("c"), NOW - 2 * DAY),        # rank 2 — 'count': fresh, dropped
        (_dir("d"), NOW - 3 * DAY),        # rank 3 — 'count': fresh, dropped
        (_dir("e"), NOW - 100 * DAY),      # rank 4 — 'age+count'
    ]

    decision = select_prunable(task_dirs, NOW, 90, 2)
    assert decision.reasons[_dir("c")] == "count"
    assert decision.reasons[_dir("e")] == "age+count"

    block = gct.summarize_count_cap(task_dirs, decision, NOW, 2, 90)
    assert block["bound"] is True
    assert block["max_task_dirs"] == 2
    assert block["pruned"] == 3        # every dir the count axis dropped
    assert block["truncated"] == 2     # ...of which 2 cost real window
    # The oldest dir the count axis dropped, over the whole count-reason set.
    assert block["oldest_dropped_age_days"] == 100.0
    # The NEWEST count-only drop: everything younger than this survived, so
    # this is the depth the retention window has ACTUALLY been truncated to —
    # 2 days, against a declared 90-day policy.
    assert block["effective_window_days"] == 2.0
    assert set(block) == COUNT_CAP_KEYS


def test_count_cap_effective_window_tracks_the_newest_count_only_drop():
    """`effective_window_days` is the newest count-ONLY drop, not the newest
    count-reason drop: an 'age+count' dir cannot define the surviving window
    because the age policy was discarding it anyway."""
    task_dirs = [(_dir("keep"), NOW)]
    # Ranks 1..3: fresh, dropped by count at ages 10/20/30 days.
    task_dirs += [(_dir(f"c{d}"), NOW - d * DAY) for d in (10, 20, 30)]
    # Rank 4: past the age cap, so it must not set the effective window.
    task_dirs.append((_dir("ancient"), NOW - 200 * DAY))

    block = _summarize(task_dirs, max_age_days=90, max_task_dirs=1)

    assert block["bound"] is True
    assert block["pruned"] == 4
    assert block["truncated"] == 3
    assert block["oldest_dropped_age_days"] == 200.0
    assert block["effective_window_days"] == 10.0


def test_count_cap_bound_with_no_measurable_age_reports_unknown(caplog, monkeypatch, tmp_path):
    """AMENDMENT (review): the never-raise defensive branch is EXERCISED.

    `bound` is derived from the prune REASONS while the ages come from joining
    those paths back to their scanned mtimes, so a caller that hands
    summarize_count_cap a decision referencing a path absent from `task_dirs`
    is bound with no age to report. That is a programming error, not an
    operational one — but this module's contract is never-raise / always-exit-0
    and loud-over-silent, so the documented response is to say `unknown`
    LOUDLY, not to crash and not to fall silent about a truncated window.

    Nothing exercised it before, which left a `%d`-style formatting slip in the
    one code path that is supposed to guarantee never-raise discoverable only
    in production. Covered here in both halves: the pure block, and the alarm
    actually rendering through main().
    """
    ghost = Path("/archive/ghost")
    decision = gct.GcDecision(keep=[], prune=[(ghost, gct.REASON_COUNT)])

    # (a) the pure summariser: bound on the REASON, ages honestly absent.
    block = gct.summarize_count_cap([], decision, NOW, 1, 90)
    assert block["bound"] is True
    assert block["pruned"] == 1          # counted from the reason, not the join
    assert block["truncated"] == 1
    assert block["oldest_dropped_age_days"] is None
    assert block["effective_window_days"] is None
    assert block["age_axis_disabled"] is False
    assert set(block) == COUNT_CAP_KEYS

    assert gct._fmt_days(None) == "unknown"
    assert gct._fmt_days(2.0) == "2.0"    # a real measurement still renders

    # (b) end-to-end through main(), which is where the format string lives.
    # scan_task_dirs returns nothing, so every prune path is unjoinable.
    monkeypatch.setattr(gct, "scan_task_dirs", lambda root: [])
    monkeypatch.setattr(
        gct, "select_prunable", lambda *args, **kwargs: decision
    )
    monkeypatch.setattr(
        gct, "prune_task_dirs", lambda records, *, dry_run: gct.PruneOutcome()
    )

    with caplog.at_level(logging.WARNING, logger="gc_agent_transcripts"):
        assert gct.main(
            ["--root", str(tmp_path), "--now", str(NOW),
             "--max-task-dirs", "1", "--max-age-days", "90", "--check"]
        ) == 0

    alarms = [
        record.getMessage()
        for record in caplog.records
        if COUNT_CAP_MARKER in record.getMessage()
    ]
    assert len(alarms) == 1, f"expected exactly one alarm, got {alarms!r}"
    # It renders — no ValueError/TypeError from the format string — and it says
    # `unknown` rather than a fabricated 0.0.
    assert "unknown" in alarms[0]
    assert "0.0 days" not in alarms[0]


def test_gc_report_carries_a_stable_count_cap_block_bound_and_unbound():
    """The `count_cap` key is ALWAYS present in the JSON report under the same
    schema, so a cron/watchdog reader never branches on key presence (INV-2:
    the emitter had the fact in a variable; it must not make a consumer
    re-derive it from the log)."""
    task_dirs = [
        (_dir("a"), NOW),
        (_dir("b"), NOW - DAY),
        (_dir("c"), NOW - 2 * DAY),
    ]

    def _report(max_task_dirs):
        decision = select_prunable(task_dirs, NOW, 90, max_task_dirs)
        return gct.build_gc_report(
            root=Path("/archive"),
            scanned=task_dirs,
            decision=decision,
            outcome=gct.PruneOutcome(),
            caps=(90, max_task_dirs),
            now=NOW,
            check=True,
        )

    bound = _report(1)["count_cap"]
    unbound = _report(HIGH_COUNT_CAP)["count_cap"]

    assert set(bound) == COUNT_CAP_KEYS
    assert set(unbound) == COUNT_CAP_KEYS
    assert bound["bound"] is True
    assert bound["truncated"] == 2
    assert bound["effective_window_days"] == 1.0
    assert unbound["bound"] is False
    assert unbound["truncated"] == 0
    assert unbound["effective_window_days"] is None
    # The block reports the cap that was ACTUALLY applied, matching `caps`.
    assert bound["max_task_dirs"] == 1
    assert unbound["max_task_dirs"] == HIGH_COUNT_CAP


# ---------------------------------------------------------------------------
# step-9 (task 3621): the sweep SAYS SO — CLI end-to-end over a real archive.
#
# step-7/8 made the count-cap bind a structured fact in the JSON report. This
# closes the loop on the operator-facing half: a bind must also be LOUD on
# stderr, and the two prune causes must be DISTINGUISHABLE in the output —
# which is the exact defect this leaf fixes.
# ---------------------------------------------------------------------------

# The operator-facing GREP CONTRACT. This substring is what a human or a
# cron/watchdog wrapper searches stderr for, so it is pinned deliberately:
# changing it is a breaking change to the alarm, not a wording tweak.
COUNT_CAP_MARKER = "COUNT CAP BOUND"


def _count_cap_warnings(stderr: str) -> list[str]:
    """The count-cap alarm records in a CLI run's stderr.

    ``logging.basicConfig`` writes one ``LEVELNAME:logger:message`` line per
    record, so a line-wise filter recovers exactly the alarm records — and
    lets an assertion address the WARNING itself rather than the whole stream,
    which in a dry-run also carries the pre-existing 'would prune' INFO lines.
    """
    return [
        line
        for line in stderr.splitlines()
        if line.startswith("WARNING:") and COUNT_CAP_MARKER in line
    ]


def test_cli_count_cap_bind_is_loud_and_carries_the_same_numbers(tmp_path):
    """(a) The age axis is ON and the cap still bites, so the dropped dirs are
    tagged 'count' — fresh enough to keep, dropped anyway. stderr must carry a
    LOUD, greppable WARNING, and stdout's JSON must carry the SAME numbers, so
    a cron/watchdog wrapper never has to re-parse the log to recover a fact the
    emitter already held in a variable (INV-2)."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "90",  # age axis ON — every drop below is 'count'
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"

    block = json.loads(result.stdout)["count_cap"]
    assert block["bound"] is True
    assert block["max_task_dirs"] == 2
    assert block["pruned"] == 3
    assert block["truncated"] == 3          # all three were inside the age window
    assert block["oldest_dropped_age_days"] == 4.0
    assert block["effective_window_days"] == 2.0
    # A 90-day policy that in practice retains 2 days: the whole point.
    assert block["effective_window_days"] < 90

    warnings = _count_cap_warnings(result.stderr)
    assert len(warnings) == 1, f"expected exactly one alarm, got {warnings!r}"
    alarm = warnings[0]

    assert LOG_PREFIX in alarm                        # greppable prefix
    assert f"max_task_dirs={block['max_task_dirs']}" in alarm
    assert str(block["truncated"]) in alarm
    assert f"{block['oldest_dropped_age_days']:.1f}" in alarm
    assert f"{block['effective_window_days']:.1f}" in alarm
    # It must tell the operator what to DO, not merely that something happened.
    assert "re-derive" in alarm.lower()
    assert "plans/transcript-preservation-seam-prd.md" in alarm
    # (d) The alarm is not a dry-run line. The pre-existing
    # test_cli_count_cap_prunes_oldest_over_cap asserts 'would prune' is absent
    # from a REAL run's stderr and must keep passing unmodified.
    assert "would prune" not in alarm
    # ...and it is not a per-removal line either. 'pruned task dir' is the
    # greppable marker of the per-dir removal log, which the E8 boundary gate
    # counts by grepping for it. An alarm carrying that substring silently
    # inflates that count by one — an earlier draft read 'count-pruned task
    # dirs' and broke the gate exactly this way. The alarm must be greppable
    # as ITSELF, never as one of the lines it sits beside.
    assert "pruned task dir" not in alarm


def test_cli_age_only_prune_is_not_a_count_cap_alarm(tmp_path):
    """(b) An age prune is the retention policy working as designed. It must
    emit NO alarm and report bound=False — the two prune causes are now
    DISTINGUISHABLE, which is the defect this leaf fixes."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(
        root,
        [("100", NOW), ("101", NOW - DAY), ("ancient", NOW - 200 * DAY)],
    )

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "10",  # count axis slack
        "--max-age-days", "90",
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"

    report = json.loads(result.stdout)
    assert report["removed"] == 1                     # the age axis really pruned
    assert report["reason_counts"] == {"age": 1}
    block = report["count_cap"]
    assert block["bound"] is False
    assert block["pruned"] == 0
    assert block["truncated"] == 0
    assert block["oldest_dropped_age_days"] is None
    assert block["effective_window_days"] is None

    assert _count_cap_warnings(result.stderr) == []


def test_cli_check_still_warns_while_deleting_nothing(tmp_path):
    """(c) A dry run is PRECISELY when an operator wants to hear that the cap
    is about to truncate the window, so --check must still alarm."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "90",
        "--check",
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    for i in range(5):
        assert (root / str(100 + i)).exists()  # dry-run deletes nothing

    report = json.loads(result.stdout)
    assert report["check"] is True
    assert report["removed"] == 0
    assert report["count_cap"]["bound"] is True       # classified, not deleted
    assert report["count_cap"]["truncated"] == 3

    warnings = _count_cap_warnings(result.stderr)
    assert len(warnings) == 1, f"expected exactly one alarm, got {warnings!r}"
    # (d) at its sharpest: this stderr DOES carry the pre-existing dry-run
    # 'would prune' INFO lines, and the alarm is still a separate record that
    # does not contain that substring.
    assert "would prune" in result.stderr
    assert "would prune" not in warnings[0]


def test_cli_count_only_retention_alarms_without_the_window_claim(tmp_path):
    """AMENDMENT (review): with the AGE axis disabled the alarm must not claim
    a truncated age window, nor print a remediation that evaluates to zero.

    `--max-age-days 0` is a supported fail-safe config (two CLI tests above run
    in it) under which the count cap is deliberately the only retention bound.
    Every count drop is then tagged exactly 'count', so `bound` is True on
    every sweep — which design decision 1 rules correct, and which this test
    does NOT contest. What it pins is that the LINE stays true in that mode:
    the previous single wording asserted 'the effective retention window is now
    X days ... against max_age_days=0' (there is no such window) and told the
    operator to 're-derive the cap as max_age_days x rate x factor' (which is
    0 x rate x factor). Both are gone; the count-only variant reports what the
    cap actually costs instead.
    """
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "0",  # age axis OFF — count-only retention
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"

    report = json.loads(result.stdout)
    block = report["count_cap"]
    assert block["age_axis_disabled"] is True
    assert block["bound"] is True           # D1: the count cap is the only policy
    assert block["pruned"] == 3

    warnings = _count_cap_warnings(result.stderr)
    assert len(warnings) == 1, f"expected exactly one alarm, got {warnings!r}"
    alarm = warnings[0]

    # Still LOUD and still greppable as the same alarm.
    assert LOG_PREFIX in alarm
    assert COUNT_CAP_MARKER in alarm
    assert f"max_task_dirs={block['max_task_dirs']}" in alarm
    # It SAYS the age axis is what is missing, and points at the real remedy.
    assert "--max-age-days=0" in alarm
    assert "disables the age axis" in alarm
    # ...and it makes NEITHER false claim.
    assert "re-derive" not in alarm.lower(), (
        "the cap-re-derivation remedy is max_age_days x rate x factor, which "
        "is zero when the age axis is off — it must not be printed there"
    )
    assert "against max_age_days=0" not in alarm
    assert "retention window is now" not in alarm
    # The wording constraints of the other variant hold here too: the alarm is
    # not a dry-run line and not a per-removal line.
    assert "would prune" not in alarm
    assert "pruned task dir" not in alarm


def test_cli_age_enabled_bind_keeps_the_window_truncation_wording(tmp_path):
    """The count-only variant must not have swallowed the ORIGINAL alarm: with
    the age axis ON, a bind still gets the window-truncation wording and its
    re-derivation remedy (the case the whole leaf exists for)."""
    root = tmp_path / "agent-transcripts"
    _make_cli_archive(root, _five_fresh_specs())

    result = _run_cli(
        "--root", str(root),
        "--now", str(NOW),
        "--max-task-dirs", "2",
        "--max-age-days", "90",
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert json.loads(result.stdout)["count_cap"]["age_axis_disabled"] is False

    warnings = _count_cap_warnings(result.stderr)
    assert len(warnings) == 1, f"expected exactly one alarm, got {warnings!r}"
    assert "re-derive" in warnings[0].lower()
    assert "against max_age_days=90" in warnings[0]
