"""The in-service check of scripts/deploy/check_task_verify_lanes_in_service.py.

Driven as a CLI over fixture dispatch records written by the real writer,
``orchestrator.task_verify_dispatch.DispatchDecision.to_dict``, so a rename of
a field the check reads breaks this suite. Each test asserts the exit code and
the verdict of the C10 table in plans/task-verify-lanes-prd.md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from cli_subprocess_timeout import cli_timeout_from_env
from orchestrator.task_verify_dispatch import (
    LOCAL_RUNNER,
    CrossCheck,
    DispatchDecision,
    RedConfirmation,
)
from orchestrator.task_verify_lane import LaneNote
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = (
    Path(__file__).resolve().parents[1] / "deploy" / "check_task_verify_lanes_in_service.py"
)
CLI_TIMEOUT = cli_timeout_from_env("CHECK_TASK_VERIFY_LANES_IN_SERVICE_TEST_TIMEOUT")

HOST = "leo-laptop"
OTHER_HOST = "leo-builder"
LANE = "_task-verify-0"
SINCE = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
LANE_KEYS = ("host_lane", "host_lane_kept", "host_lane_note")


def at(minutes: int) -> datetime:
    return SINCE + timedelta(minutes=minutes)


def record(
    minutes: int,
    *,
    host: str | None = HOST,
    host_lane: str = "",
    kept: bool = False,
    note: str = LaneNote.NONE,
    remote_wall_secs: float | None = 60.0,
    cross_check: tuple[bool, bool] | None = None,
    red_confirmed_local_passed: bool | None = None,
    without_lane_keys: bool = False,
) -> dict[str, Any]:
    """One dispatch record as the dispatcher writes it, by default with lanes off.

    *cross_check* is (remote_passed, local_passed); a cross-check or a
    red-confirm returns the local verdict, so ``runner`` is the local host
    while ``remote_runner`` still names *host*.
    """
    if host is None:
        reason, runner = "no_host", LOCAL_RUNNER
        host_lane, kept, note, remote_wall_secs = "", False, "", None
    elif cross_check is not None:
        reason, runner = "cross_check", LOCAL_RUNNER
    elif red_confirmed_local_passed is not None:
        reason, runner = "red_confirm", LOCAL_RUNNER
    else:
        reason, runner = "remote", host
    decision = DispatchDecision(
        runner=runner,
        reason=reason,
        tip_sha="a" * 40,
        base_sha="b" * 40,
        remote_wall_secs=remote_wall_secs,
        lease_held_secs=None if host is None else 1.0,
        cross_check=None if cross_check is None else CrossCheck(*cross_check),
        red_confirmed_locally=(
            None
            if red_confirmed_local_passed is None
            else RedConfirmation(local_passed=red_confirmed_local_passed)
        ),
        remote_wait_secs=None if host is None else 0.5,
        recorded_at=at(minutes),
        remote_runner=host,
        host_lane=host_lane,
        host_lane_kept=kept,
        host_lane_note=note,
    )
    payload = decision.to_dict()
    if without_lane_keys:
        for key in LANE_KEYS:
            del payload[key]
    return payload


def lane_run(
    minutes: int, *, kept: bool = True, note: str = LaneNote.NONE, **fields: Any
) -> dict[str, Any]:
    """A record of a verify that ran in LANE, by default reusing its kept directories."""
    return record(minutes, host_lane=LANE, kept=kept, note=note, **fields)


def fallback(minutes: int, note: str = LaneNote.NO_FREE_LANE) -> dict[str, Any]:
    """A lane-configured record whose verify fell back to a throwaway tree."""
    return record(minutes, note=note)


def write_file(verify_logs: Path, task: str, name: str, text: str) -> None:
    task_dir = verify_logs / task
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / name).write_text(text)


def write_records(
    tmp_path: Path, records: list[dict[str, Any]], *, task: str | None = None
) -> Path:
    """Each record under its own task directory, named as the dispatcher names it."""
    verify_logs = tmp_path / "verify-logs"
    verify_logs.mkdir(parents=True, exist_ok=True)
    for index, payload in enumerate(records):
        stamp = datetime.fromisoformat(payload["recorded_at"]).strftime("%Y%m%dT%H%M%S_%fZ")
        write_file(
            verify_logs,
            task or str(1000 + index),
            f"attempt-{index + 1}.dispatch-{stamp}.json",
            json.dumps(payload, indent=2, sort_keys=True),
        )
    return verify_logs


def run_check(
    verify_logs: Path,
    *,
    host: str = HOST,
    since: str | None = None,
    min_runs: str | None = "3",
) -> tuple[int, dict[str, Any], str]:
    min_runs_args = [] if min_runs is None else ["--min-runs", min_runs]
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "--verify-logs",
            str(verify_logs),
            "--host",
            host,
            "--since",
            since if since is not None else SINCE.isoformat(),
            *min_runs_args,
        ],
        capture_output=True,
        text=True,
        timeout=CLI_TIMEOUT,
        env={**os.environ, "TZ": "UTC"},
    )
    report = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, report, proc.stderr


def in_service_set() -> list[dict[str, Any]]:
    """Three lane runs, the first recreated and the latest kept, one agreeing: row 0."""
    return [
        lane_run(0, kept=False, note=LaneNote.LANE_RECREATED),
        lane_run(1, cross_check=(True, True)),
        lane_run(2),
    ]


class TestDiverged:
    def test_a_cross_checked_lane_run_that_disagrees(self, tmp_path: Path) -> None:
        records = [lane_run(0), lane_run(1, cross_check=(True, False))]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 1
        assert report["verdict"] == "diverged"

    def test_a_remote_red_the_workstation_contradicts(self, tmp_path: Path) -> None:
        records = [
            *in_service_set(),
            lane_run(3, red_confirmed_local_passed=True),
            lane_run(4),
        ]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 1
        assert report["verdict"] == "diverged"


class TestFallback:
    def test_the_latest_lane_configured_record_is_a_fallback(self, tmp_path: Path) -> None:
        records = [*in_service_set(), lane_run(3), fallback(4)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 1
        assert report["verdict"] == "fallback"


class TestInService:
    def test_enough_lane_runs_latest_kept_and_one_agreeing(self, tmp_path: Path) -> None:
        code, report, _ = run_check(write_records(tmp_path, in_service_set()))
        assert code == 0
        assert report["verdict"] == "in_service"


class TestNotLaneConfigured:
    def test_every_lane_field_at_its_default(self, tmp_path: Path) -> None:
        records = [record(i) for i in range(5)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 2
        assert report["verdict"] == "not_lane_configured"

    def test_records_without_the_lane_keys(self, tmp_path: Path) -> None:
        records = [record(i, without_lane_keys=True) for i in range(5)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 2
        assert report["verdict"] == "not_lane_configured"


class TestNotYet:
    def test_no_record_for_the_host(self, tmp_path: Path) -> None:
        records = [lane_run(i, host=OTHER_HOST) for i in range(5)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 75
        assert report["verdict"] == "not_yet"

    def test_fewer_lane_runs_than_min_runs(self, tmp_path: Path) -> None:
        records = [lane_run(0), lane_run(1, cross_check=(True, True))]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 75
        assert report["verdict"] == "not_yet"

    def test_enough_kept_lane_runs_but_none_compared_locally(self, tmp_path: Path) -> None:
        records = [lane_run(i) for i in range(5)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 75
        assert report["verdict"] == "not_yet"

    def test_the_latest_lane_run_did_not_keep_its_lane(self, tmp_path: Path) -> None:
        records = [*in_service_set(), lane_run(3, kept=False, note=LaneNote.LANE_RECREATED)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 75
        assert report["verdict"] == "not_yet"

    def test_the_latest_record_has_lanes_off(self, tmp_path: Path) -> None:
        code, report, _ = run_check(write_records(tmp_path, [*in_service_set(), record(3)]))
        assert code == 75
        assert report["verdict"] == "not_yet"


class TestFirstMatchWins:
    def test_a_disagreement_beats_an_in_service_set(self, tmp_path: Path) -> None:
        records = [*in_service_set(), lane_run(3, cross_check=(False, True)), lane_run(4)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 1
        assert report["verdict"] == "diverged"


class TestSelection:
    def test_other_hosts_and_local_only_dispatches_are_ignored(self, tmp_path: Path) -> None:
        records = [
            *in_service_set(),
            lane_run(3, host=OTHER_HOST, cross_check=(True, False)),
            record(4, host=None),
        ]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 0
        assert report["verdict"] == "in_service"
        assert report["counts"]["records"] == 3

    def test_records_before_since_never_decide_but_feed_the_baseline(
        self, tmp_path: Path
    ) -> None:
        records = [
            lane_run(-10, cross_check=(True, False), remote_wall_secs=300.0),
            *in_service_set(),
        ]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 0
        assert report["counts"]["before_since"] == 1
        assert report["median_remote_wall_secs"]["before_since"] == 300.0

    def test_file_names_never_select(self, tmp_path: Path) -> None:
        plain_code, plain, _ = run_check(write_records(tmp_path / "plain", in_service_set()))
        one_dir_code, one_dir, _ = run_check(
            write_records(tmp_path / "one-dir", in_service_set(), task="1000")
        )
        misleading = tmp_path / "misleading" / "verify-logs"
        for index, payload in enumerate(in_service_set()):
            write_file(
                misleading,
                "9999",
                f"attempt-{9 - index}.dispatch-20200101T000000_000000Z.json",
                json.dumps(payload),
            )
        misleading_code, misleading_report, _ = run_check(misleading)
        assert plain_code == one_dir_code == misleading_code == 0
        assert plain["counts"] == one_dir["counts"] == misleading_report["counts"]
        assert plain["latest"] == one_dir["latest"] == misleading_report["latest"]

    def test_a_naive_since_is_read_as_utc(self, tmp_path: Path) -> None:
        records = [lane_run(-5, cross_check=(True, False)), *in_service_set()]
        code, report, _ = run_check(
            write_records(tmp_path, records), since=SINCE.replace(tzinfo=None).isoformat()
        )
        assert code == 0
        assert report["counts"]["before_since"] == 1


class TestReport:
    def test_counts_medians_and_latest(self, tmp_path: Path) -> None:
        records = [
            lane_run(-30, remote_wall_secs=200.0),
            record(-20, remote_wall_secs=300.0),
            lane_run(0, kept=False, note=LaneNote.LANE_RECREATED, remote_wall_secs=100.0),
            lane_run(1, cross_check=(True, True), remote_wall_secs=40.0),
            lane_run(2, remote_wall_secs=60.0),
            fallback(3),
            record(4),
            record(5, without_lane_keys=True),
            lane_run(6, remote_wall_secs=50.0),
        ]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 0
        assert report["host"] == HOST
        assert report["since"] == SINCE.isoformat()
        assert report["counts"] == {
            "records": 7,
            "lane_configured": 5,
            "lane_runs": 4,
            "kept_lane_runs": 3,
            "fallbacks": 1,
            "without_lane_keys": 1,
            "compared_with_local": 1,
            "agreed": 1,
            "disagreed": 0,
            "before_since": 2,
            "malformed": 0,
        }
        assert report["median_remote_wall_secs"] == {"lane_runs": 55.0, "before_since": 250.0}
        assert report["latest"] == {
            "recorded_at": at(6).isoformat(),
            "host_lane": LANE,
            "host_lane_kept": True,
            "host_lane_note": "",
        }

    def test_medians_are_null_without_values(self, tmp_path: Path) -> None:
        records = [lane_run(i, remote_wall_secs=None) for i in range(2)]
        _, report, _ = run_check(write_records(tmp_path, records))
        assert report["median_remote_wall_secs"] == {"lane_runs": None, "before_since": None}

    def test_no_wall_time_threshold_changes_the_exit(self, tmp_path: Path) -> None:
        records = [
            lane_run(-30, remote_wall_secs=10.0),
            lane_run(0, remote_wall_secs=10_000.0),
            lane_run(1, cross_check=(True, True), remote_wall_secs=10_000.0),
            lane_run(2, remote_wall_secs=10_000.0),
        ]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 0
        assert report["median_remote_wall_secs"] == {
            "lane_runs": 10_000.0,
            "before_since": 10.0,
        }

    def test_malformed_records_are_counted_and_skipped(self, tmp_path: Path) -> None:
        verify_logs = write_records(tmp_path, in_service_set())
        no_time = lane_run(10, cross_check=(True, False))
        del no_time["recorded_at"]
        other_host_no_time = lane_run(11, host=OTHER_HOST)
        del other_host_no_time["recorded_at"]
        write_file(verify_logs, "2000", "attempt-1.dispatch-x.json", "not json at all")
        write_file(verify_logs, "2001", "attempt-1.dispatch-x.json", json.dumps(no_time))
        write_file(
            verify_logs, "2002", "attempt-1.dispatch-x.json", json.dumps(other_host_no_time)
        )
        code, report, _ = run_check(verify_logs)
        assert code == 0
        assert report["verdict"] == "in_service"
        assert report["counts"]["malformed"] == 2

    def test_stderr_carries_a_prefixed_summary(self, tmp_path: Path) -> None:
        _, _, stderr = run_check(write_records(tmp_path, in_service_set()))
        assert "check_task_verify_lanes_in_service:" in stderr


class TestUsage:
    def test_missing_min_runs_is_a_usage_error(self, tmp_path: Path) -> None:
        code, report, _ = run_check(write_records(tmp_path, in_service_set()), min_runs=None)
        assert code == 64
        assert report == {}

    def test_verify_logs_that_is_not_a_directory_is_a_usage_error(
        self, tmp_path: Path
    ) -> None:
        not_a_dir = tmp_path / "records.json"
        not_a_dir.write_text("{}")
        code, report, _ = run_check(not_a_dir)
        assert code == 64
        assert report == {}

    def test_min_runs_zero_is_a_usage_error(self, tmp_path: Path) -> None:
        code, _, _ = run_check(write_records(tmp_path, in_service_set()), min_runs="0")
        assert code == 64
