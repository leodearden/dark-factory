#!/usr/bin/env python3
"""Are task-verify lanes in service on a remote verify host?

Reads the dispatch records the task-verify dispatcher writes under a verify-log
archive (``<verify-logs>/<task>/attempt-N.dispatch-<stamp>.json``), keeps those
whose ``remote_runner`` is --host and whose ``recorded_at`` is at or after
--since, and answers with the exit table of PRD C10
(plans/task-verify-lanes-prd.md). A record is selected by its fields alone:
no task, attempt or time is read from a file name.

A lane run is a record whose ``host_lane`` is set. A record is
lane-configured when its lane keys are present and ``host_lane`` or
``host_lane_note`` is set; a fallback is a lane-configured record with no
``host_lane``. A lane run was compared with a local verdict when it carries
``cross_check`` or ``red_confirmed_locally``; it agreed when the two verdicts
there are equal.

The table is evaluated in order and the first match wins:

  1   a compared lane run disagreed with its local verdict, or the latest
      lane-configured record is a fallback
  0   at least --min-runs lane runs, the latest record ran in a lane with
      ``host_lane_kept`` true, and at least one compared lane run agreed
  2   records for the host exist since --since but none is lane-configured:
      the gate the host runs predates lanes, or lanes are off
  75  not yet: too few lane runs, or no compared lane run yet
  64  usage error

One JSON line on stdout carries the verdict, the counts (``compared_with_local``,
``agreed`` and ``disagreed`` are over lane runs), the latest record, and the
median ``remote_wall_secs`` of the lane runs and of the host's records before
--since, for the operator to read: no threshold on them changes the exit. A
one-line summary goes to stderr.
"""
from __future__ import annotations

import argparse
import enum
import json
import logging
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

RECORD_GLOB = "*/attempt-*.dispatch-*.json"

REMOTE_RUNNER = "remote_runner"
RECORDED_AT = "recorded_at"
HOST_LANE = "host_lane"
HOST_LANE_KEPT = "host_lane_kept"
HOST_LANE_NOTE = "host_lane_note"
REMOTE_WALL_SECS = "remote_wall_secs"
CROSS_CHECK = "cross_check"
RED_CONFIRMED_LOCALLY = "red_confirmed_locally"
REMOTE_PASSED = "remote_passed"
LOCAL_PASSED = "local_passed"

LANE_KEYS = (HOST_LANE, HOST_LANE_KEPT, HOST_LANE_NOTE)

EXIT_IN_SERVICE = 0
EXIT_DIVERGED_OR_FALLBACK = 1
EXIT_NOT_LANE_CONFIGURED = 2
EXIT_USAGE = 64
EXIT_NOT_YET = 75

_LOG_PREFIX = "check_task_verify_lanes_in_service:"
_log = logging.getLogger("check_task_verify_lanes_in_service")


class Verdict(enum.Enum):
    DIVERGED = "diverged"
    FALLBACK = "fallback"
    IN_SERVICE = "in_service"
    NOT_LANE_CONFIGURED = "not_lane_configured"
    NOT_YET = "not_yet"


EXIT_CODE_OF = {
    Verdict.DIVERGED: EXIT_DIVERGED_OR_FALLBACK,
    Verdict.FALLBACK: EXIT_DIVERGED_OR_FALLBACK,
    Verdict.IN_SERVICE: EXIT_IN_SERVICE,
    Verdict.NOT_LANE_CONFIGURED: EXIT_NOT_LANE_CONFIGURED,
    Verdict.NOT_YET: EXIT_NOT_YET,
}


class MalformedRecord(ValueError):
    """A record for the host that cannot be placed in time or read for lanes."""


@dataclass(frozen=True)
class DispatchRecord:
    path: Path
    recorded_at: datetime
    lane_keys_present: bool
    host_lane: str
    host_lane_kept: bool
    host_lane_note: str
    remote_wall_secs: float | None
    local_agreement: bool | None

    @property
    def lane_configured(self) -> bool:
        return self.lane_keys_present and bool(self.host_lane or self.host_lane_note)

    @property
    def ran_in_lane(self) -> bool:
        return bool(self.host_lane)

    @property
    def is_fallback(self) -> bool:
        return self.lane_configured and not self.host_lane


def parse_time(text: str) -> datetime:
    """An ISO-8601 instant; a naive value is read as UTC."""
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _recorded_at(payload: Mapping[str, object]) -> datetime:
    stamp = payload.get(RECORDED_AT)
    if not isinstance(stamp, str):
        raise MalformedRecord(f"{RECORDED_AT} is {stamp!r}")
    try:
        return parse_time(stamp)
    except ValueError as exc:
        raise MalformedRecord(f"{RECORDED_AT} {stamp!r} is not an ISO-8601 time") from exc


def _lane_fields(payload: Mapping[str, object]) -> tuple[str, bool, str] | None:
    """The record's (host_lane, host_lane_kept, host_lane_note), or None when it predates them."""
    present = [key for key in LANE_KEYS if key in payload]
    if not present:
        return None
    if len(present) != len(LANE_KEYS):
        raise MalformedRecord(f"only some lane keys are present: {present}")
    host_lane, kept, note = (payload[key] for key in LANE_KEYS)
    if not (isinstance(host_lane, str) and isinstance(kept, bool) and isinstance(note, str)):
        raise MalformedRecord(f"wrongly typed lane keys: {host_lane!r}, {kept!r}, {note!r}")
    return host_lane, kept, note


def _local_agreement(payload: Mapping[str, object]) -> bool | None:
    """Whether the remote verdict matched the local re-run, or None when not compared."""
    for key in (CROSS_CHECK, RED_CONFIRMED_LOCALLY):
        comparison = payload.get(key)
        if comparison is None:
            continue
        if not isinstance(comparison, dict):
            raise MalformedRecord(f"{key} is {comparison!r}, not an object")
        verdicts = (comparison.get(REMOTE_PASSED), comparison.get(LOCAL_PASSED))
        if not all(isinstance(verdict, bool) for verdict in verdicts):
            raise MalformedRecord(f"{key} has no boolean {REMOTE_PASSED}/{LOCAL_PASSED}")
        return verdicts[0] == verdicts[1]
    return None


def _wall_secs(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def record_of(path: Path, payload: Mapping[str, object]) -> DispatchRecord:
    lanes = _lane_fields(payload)
    host_lane, host_lane_kept, host_lane_note = lanes if lanes is not None else ("", False, "")
    return DispatchRecord(
        path=path,
        recorded_at=_recorded_at(payload),
        lane_keys_present=lanes is not None,
        host_lane=host_lane,
        host_lane_kept=host_lane_kept,
        host_lane_note=host_lane_note,
        remote_wall_secs=_wall_secs(payload.get(REMOTE_WALL_SECS)),
        local_agreement=_local_agreement(payload),
    )


def _load_payload(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise MalformedRecord(f"cannot read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise MalformedRecord(f"{path} does not hold a JSON object")
    return payload


def read_host_records(verify_logs: Path, host: str) -> tuple[list[DispatchRecord], int]:
    """Every record whose ``remote_runner`` is *host*, and the malformed-record count."""
    records: list[DispatchRecord] = []
    malformed = 0
    for path in sorted(verify_logs.glob(RECORD_GLOB)):
        try:
            payload = _load_payload(path)
            if payload.get(REMOTE_RUNNER) != host:
                continue
            records.append(record_of(path, payload))
        except MalformedRecord:
            malformed += 1
    return records, malformed


def latest_of(records: Iterable[DispatchRecord]) -> DispatchRecord | None:
    """The record with the greatest time; on a tie, the greater path."""
    return max(records, key=lambda record: (record.recorded_at, str(record.path)), default=None)


def _describe(record: DispatchRecord) -> str:
    return (
        f"{record.recorded_at.isoformat()} host_lane={record.host_lane!r}"
        f" kept={record.host_lane_kept} note={record.host_lane_note!r}"
    )


def decide(window: Sequence[DispatchRecord], min_runs: int) -> tuple[Verdict, str]:
    lane_runs = [record for record in window if record.ran_in_lane]
    disagreed = [record for record in lane_runs if record.local_agreement is False]
    latest_disagreed = latest_of(disagreed)
    if latest_disagreed is not None:
        return Verdict.DIVERGED, (
            f"{len(disagreed)} lane run(s) disagreed with the local verdict;"
            f" the latest at {_describe(latest_disagreed)}"
        )
    configured = [record for record in window if record.lane_configured]
    latest_configured = latest_of(configured)
    if latest_configured is not None and latest_configured.is_fallback:
        return Verdict.FALLBACK, (
            f"the latest lane-configured record is a fallback: {_describe(latest_configured)}"
        )
    latest = latest_of(window)
    agreed = sum(1 for record in lane_runs if record.local_agreement is True)
    latest_kept_in_lane = latest is not None and latest.ran_in_lane and latest.host_lane_kept
    if len(lane_runs) >= min_runs and latest_kept_in_lane and agreed:
        return Verdict.IN_SERVICE, (
            f"{len(lane_runs)} lane runs, {agreed} agreed with a local verdict,"
            " the latest kept its lane"
        )
    if window and not configured:
        return Verdict.NOT_LANE_CONFIGURED, (
            f"{len(window)} record(s) for the host, none lane-configured:"
            " the host's gate predates lanes, or lanes are off"
        )
    latest_text = "none" if latest is None else _describe(latest)
    return Verdict.NOT_YET, (
        f"{len(lane_runs)} of {min_runs} lane runs, {agreed} agreed with a local verdict;"
        f" the latest record: {latest_text}"
    )


def counts_of(
    window: Sequence[DispatchRecord], before_since: Sequence[DispatchRecord], malformed: int
) -> dict[str, int]:
    lane_runs = [record for record in window if record.ran_in_lane]
    compared = [record for record in lane_runs if record.local_agreement is not None]
    return {
        "records": len(window),
        "lane_configured": sum(record.lane_configured for record in window),
        "lane_runs": len(lane_runs),
        "kept_lane_runs": sum(record.host_lane_kept for record in lane_runs),
        "fallbacks": sum(record.is_fallback for record in window),
        "without_lane_keys": sum(not record.lane_keys_present for record in window),
        "compared_with_local": len(compared),
        "agreed": sum(record.local_agreement is True for record in compared),
        "disagreed": sum(record.local_agreement is False for record in compared),
        "before_since": len(before_since),
        "malformed": malformed,
    }


def median_wall_secs(records: Iterable[DispatchRecord]) -> float | None:
    values = [record.remote_wall_secs for record in records if record.remote_wall_secs is not None]
    return statistics.median(values) if values else None


def _latest_report(latest: DispatchRecord | None) -> dict[str, object] | None:
    if latest is None:
        return None
    return {
        RECORDED_AT: latest.recorded_at.isoformat(),
        HOST_LANE: latest.host_lane,
        HOST_LANE_KEPT: latest.host_lane_kept,
        HOST_LANE_NOTE: latest.host_lane_note,
    }


class _UsageExitParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _iso_instant(text: str) -> datetime:
    try:
        return parse_time(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an ISO-8601 time: {text!r}") from exc


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {value}")
    return value


def _existing_directory(text: str) -> Path:
    path = Path(text)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {text!r}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = _UsageExitParser(
        prog="check_task_verify_lanes_in_service.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--verify-logs", type=_existing_directory, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--since", type=_iso_instant, required=True)
    parser.add_argument("--min-runs", type=_positive_int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    records, malformed = read_host_records(args.verify_logs, args.host)
    window = [record for record in records if record.recorded_at >= args.since]
    before_since = [record for record in records if record.recorded_at < args.since]
    verdict, reason = decide(window, args.min_runs)
    exit_code = EXIT_CODE_OF[verdict]
    report = {
        "verdict": verdict.value,
        "exit_code": exit_code,
        "reason": reason,
        "host": args.host,
        "since": args.since.isoformat(),
        "counts": counts_of(window, before_since, malformed),
        "latest": _latest_report(latest_of(window)),
        "median_remote_wall_secs": {
            "lane_runs": median_wall_secs(record for record in window if record.ran_in_lane),
            "before_since": median_wall_secs(before_since),
        },
    }
    print(json.dumps(report))
    _log.info(
        "%s %s (exit %d) for host %s since %s: %s",
        _LOG_PREFIX,
        verdict.value,
        exit_code,
        args.host,
        args.since.isoformat(),
        reason,
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
