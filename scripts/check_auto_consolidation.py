#!/usr/bin/env python3
"""Whether the consolidation adjudicator's code is running, live and clean, and whether its rejections need Leo.

Three checks, each printing ONE JSON line ``{check, verdict, reasons, producers,
read}`` and exiting 0 when the verdict is ``pass``, else 1:

  code-live    any of the project's five newest Stage 1 summaries carries the
               adjudicator identity the executor publishes on every cycle
  live-clean   the executor summary says mode ``live``, its identity holds a
               ``pass`` calibration, and no watched record is open
  rejections   the monthly alarm over the project's ruled proposals

The "executor summary" is the newest of those five summaries carrying the
identity: the harness writes a backstop summary without executor stats when
Stage 1 raised early, so the newest row alone can say nothing. A project with no
Stage 1 summary at all fails every check as ``no_producer`` (INV-13), and
``reasons`` lists every failed condition, not only the first.

Standard library only: the predicate runner calls it with the system
interpreter. It reads the fused-memory server's recon ledger read-only, and the
fused-memory vocabulary it needs is mirrored below, each value pinned against
its home by scripts/tests/test_check_auto_consolidation.py. The ledger is the
one file of every project the server serves: ``--project-root`` only finds it,
and ``--project-id`` picks the project.

EXIT CODES
  0  pass
  1  fail, including a ledger that could not be read
  2  usage error, with nothing on stdout

Design: plans/consolidation-adjudicator-prd.md N8 (task chi), gates Gamma and phi,
chain rho2.

Usage
-----
  python3 scripts/check_auto_consolidation.py code-live
  python3 scripts/check_auto_consolidation.py live-clean --project-id dark_factory
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import _checkout as _checkout
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.project_id import project_id_for_root
from shared.project_layout import (
    CheckoutRootError,
    default_project_root,
    main_checkout_of,
    reconciliation_ledger_db,
)
from shared.sqlite_readonly import connect_readonly

EXIT_PASS = 0
EXIT_FAIL = 1

#: How many of the project's newest Stage 1 summaries the executor summary is looked for in.
SUMMARY_WINDOW = 5

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[1] / 'fused-memory' / 'config' / 'consolidation-review.yaml'

# Mirrored fused-memory vocabulary; each value's home is named beside it.
#: fused_memory/reconciliation/recon_pool_map.py::CYCLE_SUMMARY_KIND
CYCLE_SUMMARY_KIND = 'cycle_summary'
#: fused_memory/models/reconciliation.py::StageId.memory_consolidator
STAGE1_FLAG_TYPE = 'memory_consolidator'
#: fused_memory/reconciliation/summary_pool.py::write_cycle_summary (the state it writes)
SUMMARY_STATE = 'active'
#: fused_memory/reconciliation/consolidation_auto_executor.py::auto_consolidation_initial_stats
IDENTITY_STAT = 'auto_consolidation_adjudicator_identity'
#: fused_memory/reconciliation/consolidation_auto_executor.py::auto_consolidation_initial_stats
MODE_STAT = 'auto_consolidation_mode'


class Check(StrEnum):
    CODE_LIVE = 'code-live'
    LIVE_CLEAN = 'live-clean'
    REJECTIONS = 'rejections'


class Verdict(StrEnum):
    PASS = 'pass'
    FAIL = 'fail'


class Reason(StrEnum):
    LEDGER_UNREADABLE = 'ledger_unreadable'
    NO_PRODUCER = 'no_producer'
    IDENTITY_PUBLISHED = 'identity_published'
    IDENTITY_ABSENT = 'identity_absent'


class ProducerState(StrEnum):
    WRITTEN = 'written'
    NO_PRODUCER = 'no_producer'


@dataclass(frozen=True)
class CheckResult:
    check: Check
    verdict: Verdict
    reasons: tuple[Reason, ...]
    producers: Mapping[str, ProducerState] = field(default_factory=dict)
    read: Mapping[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return EXIT_PASS if self.verdict is Verdict.PASS else EXIT_FAIL

    def to_json_line(self) -> str:
        return json.dumps(
            {
                'check': self.check,
                'verdict': self.verdict,
                'reasons': list(self.reasons),
                'producers': dict(self.producers),
                'read': dict(self.read),
            },
            sort_keys=True,
            default=str,
        )


# --------------------------------------------------------------------------- #
# Reading the ledger
# --------------------------------------------------------------------------- #


class LedgerUnreadable(Exception):
    """The ledger cannot be found or read: no main checkout, no file, no recon_ledger table, or a SQLite error."""


def open_ledger_readonly(db_path: Path) -> sqlite3.Connection:
    """A read-only connection to *db_path*, refused before any open unless it holds a recon_ledger table."""
    if not db_path.is_file():
        raise LedgerUnreadable(f'{db_path}: no such file')
    try:
        conn = connect_readonly(db_path)
    except sqlite3.Error as exc:
        raise _sqlite_failure(db_path, exc) from exc
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'recon_ledger'",
        ).fetchone()
    except sqlite3.Error as exc:
        conn.close()
        raise _sqlite_failure(db_path, exc) from exc
    if table is None:
        conn.close()
        raise LedgerUnreadable(f'{db_path}: no recon_ledger table, so this is not a recon ledger')
    return conn


def _sqlite_failure(db_path: Path, exc: sqlite3.Error) -> LedgerUnreadable:
    return LedgerUnreadable(f'{db_path}: {type(exc).__name__}: {exc}')


@dataclass(frozen=True)
class Stage1Summary:
    run_id: str
    created_at: str
    stats: Mapping[str, Any]

    @property
    def identity(self) -> str | None:
        value = self.stats.get(IDENTITY_STAT)
        return value if isinstance(value, str) and value else None


def read_stage1_summaries(
    conn: sqlite3.Connection, project_id: str, limit: int = SUMMARY_WINDOW,
) -> tuple[Stage1Summary, ...]:
    """The project's newest *limit* Stage 1 summaries, newest first."""
    rows = conn.execute(
        'SELECT run_id, created_at, payload_json FROM recon_ledger '
        'WHERE project_id = ? AND record_kind = ? AND flag_type = ? AND state = ? '
        'ORDER BY created_at DESC, run_id DESC LIMIT ?',
        (project_id, CYCLE_SUMMARY_KIND, STAGE1_FLAG_TYPE, SUMMARY_STATE, limit),
    ).fetchall()
    return tuple(
        Stage1Summary(run_id=run_id, created_at=created_at, stats=_summary_stats(payload_json))
        for run_id, created_at, payload_json in rows
    )


def _summary_stats(payload_json: str) -> Mapping[str, Any]:
    """The payload's stats object; an undecodable payload or a non-object reads as none."""
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError):
        return {}
    stats = payload.get('stats') if isinstance(payload, dict) else None
    return stats if isinstance(stats, dict) else {}


def executor_summary(summaries: Sequence[Stage1Summary]) -> Stage1Summary | None:
    """The newest summary the executor filled: the newest carrying an identity."""
    return next((summary for summary in summaries if summary.identity is not None), None)


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Target:
    ledger: Path
    project_id: str


def _summaries_read(summaries: Sequence[Stage1Summary]) -> dict[str, Any]:
    found = executor_summary(summaries)
    return {
        'summaries': [summary.run_id for summary in summaries],
        'executor_summary': None if found is None else found.run_id,
        'identity': None if found is None else found.identity,
    }


def code_live(summaries: Sequence[Stage1Summary]) -> CheckResult:
    published = executor_summary(summaries) is not None
    return CheckResult(
        check=Check.CODE_LIVE,
        verdict=Verdict.PASS if published else Verdict.FAIL,
        reasons=(Reason.IDENTITY_PUBLISHED if published else Reason.IDENTITY_ABSENT,),
    )


def evaluate(check: Check, conn: sqlite3.Connection, target: Target) -> CheckResult:
    """*check* over the open ledger; a project with no Stage 1 summary fails as ``no_producer``."""
    summaries = read_stage1_summaries(conn, target.project_id)
    base_read = {'ledger': str(target.ledger), 'project_id': target.project_id, **_summaries_read(summaries)}
    if not summaries:
        return CheckResult(
            check=check,
            verdict=Verdict.FAIL,
            reasons=(Reason.NO_PRODUCER,),
            producers={'stage1_summaries': ProducerState.NO_PRODUCER},
            read=base_read,
        )
    if check is not Check.CODE_LIVE:
        raise NotImplementedError(check)
    result = code_live(summaries)
    return dataclasses.replace(
        result,
        producers={'stage1_summaries': ProducerState.WRITTEN, **result.producers},
        read={**base_read, **result.read},
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(
        description=(
            'Check the consolidation adjudicator from the recon ledger. '
            'Prints one JSON line; exit 0 = pass, 1 = fail.'
        ),
    )
    parser.add_argument('check', type=Check, choices=list(Check), help='which check to run')
    parser.add_argument(
        '--project-root', default=None,
        help='any path inside a checkout of the fused-memory server whose stores to read; a linked '
        'worktree is followed to its main checkout (default: the main checkout holding this script)',
    )
    parser.add_argument(
        '--project-id', default=None,
        help='the project to check (default: the id of the main checkout --project-root names)',
    )
    parser.add_argument(
        '--thresholds', type=Path, default=DEFAULT_THRESHOLDS,
        help='the rejection alarm thresholds read by `rejections` (default: this checkout\'s '
        'fused-memory/config/consolidation-review.yaml)',
    )
    return parser


def resolve_target(args: argparse.Namespace) -> Target:
    """The main checkout's ledger and the project to check, from ``--project-root``/``--project-id``."""
    try:
        checkout = main_checkout_of(args.project_root) if args.project_root is not None else default_project_root()
    except CheckoutRootError as exc:
        raise LedgerUnreadable(f'cannot locate the ledger: {exc}') from exc
    if args.project_id is not None:
        return Target(ledger=reconciliation_ledger_db(checkout), project_id=args.project_id)
    try:
        project_id = project_id_for_root(checkout)
    except ValueError as exc:
        raise LedgerUnreadable(f'{exc}, or pass --project-id') from exc
    return Target(ledger=reconciliation_ledger_db(checkout), project_id=project_id)


def check_target(check: Check, target: Target) -> CheckResult:
    conn = open_ledger_readonly(target.ledger)
    try:
        return evaluate(check, conn, target)
    except sqlite3.Error as exc:
        raise _sqlite_failure(target.ledger, exc) from exc
    finally:
        conn.close()


def run(args: argparse.Namespace, *, now: datetime) -> int:
    """Run the check named in *args* at *now*, print its one JSON line, and return its exit code."""
    check = Check(args.check)
    try:
        target = resolve_target(args)
        result = check_target(check, target)
    except LedgerUnreadable as exc:
        result = CheckResult(
            check=check,
            verdict=Verdict.FAIL,
            reasons=(Reason.LEDGER_UNREADABLE,),
            read={'error': str(exc)},
        )
    print(result.to_json_line())
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv), now=datetime.now(UTC))


if __name__ == '__main__':
    sys.exit(run_cli(main))
