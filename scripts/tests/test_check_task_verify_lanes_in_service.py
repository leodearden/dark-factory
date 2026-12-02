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
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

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
    host_lane: str = LANE,
    kept: bool = True,
    note: str = "",
    remote_wall_secs: float | None = 60.0,
    cross_check: tuple[bool, bool] | None = None,
    red_confirmed_local_passed: bool | None = None,
    without_lane_keys: bool = False,
) -> dict[str, Any]:
    """One dispatch record as the dispatcher writes it.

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


def lane_run(minutes: int, **fields: Any) -> dict[str, Any]:
    return record(minutes, **fields)


def fallback(minutes: int, note: str = "no_free_lane") -> dict[str, Any]:
    return record(minutes, host_lane="", kept=False, note=note)


def lanes_off(minutes: int, **fields: Any) -> dict[str, Any]:
    return record(minutes, host_lane="", kept=False, note="", **fields)


def write_records(
    tmp_path: Path, records: list[dict[str, Any]], *, task: str | None = None
) -> Path:
    verify_logs = tmp_path / "verify-logs"
    verify_logs.mkdir(exist_ok=True)
    for index, payload in enumerate(records):
        task_dir = verify_logs / (task or str(1000 + index))
        task_dir.mkdir(exist_ok=True)
        stamp = datetime.fromisoformat(payload["recorded_at"]).strftime("%Y%m%dT%H%M%S_%fZ")
        path = task_dir / f"attempt-{index + 1}.dispatch-{stamp}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return verify_logs


def run_check(
    verify_logs: Path,
    *,
    host: str = HOST,
    since: str | None = None,
    min_runs: str = "3",
    extra: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any], str]:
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
            "--min-runs",
            min_runs,
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=CLI_TIMEOUT,
        env={**os.environ, "TZ": "UTC"},
    )
    report = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, report, proc.stderr


def in_service_set() -> list[dict[str, Any]]:
    """Three kept lane runs, the latest kept, one cross-checked and agreeing: row 0."""
    return [
        lane_run(0, kept=False, note="lane_recreated"),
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
        records = [lanes_off(i) for i in range(5)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 2
        assert report["verdict"] == "not_lane_configured"

    def test_records_without_the_lane_keys(self, tmp_path: Path) -> None:
        records = [lane_run(i, without_lane_keys=True) for i in range(5)]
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


class TestFirstMatchWins:
    def test_a_disagreement_beats_an_in_service_set(self, tmp_path: Path) -> None:
        records = [*in_service_set(), lane_run(3, cross_check=(False, True)), lane_run(4)]
        code, report, _ = run_check(write_records(tmp_path, records))
        assert code == 1
        assert report["verdict"] == "diverged"
