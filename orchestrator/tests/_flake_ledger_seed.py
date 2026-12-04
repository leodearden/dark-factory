"""Raw-sqlite seeders for the flake ledger's ``flake_occurrence`` and ``flake_debt`` tables.

Shared by the flake-ledger report, health-sweep and harness tests so none of them has to
import another test file.  The caller creates the schema first with
``orchestrator.flake_ledger.ensure_schema``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from orchestrator.flake_ledger import FlakeCallSite, FlakeVerdict


def seed_occurrence(
    db_path: Path,
    *,
    test_id: str,
    observed_at: str,
    verdict: str = FlakeVerdict.passes_in_isolation,
    call_site: str = FlakeCallSite.merge_gate,
    psi: float | None = None,
) -> None:
    """Insert one flake_occurrence row with raw sqlite3.

    Deliberately NOT via record_flake_occurrence: test_flake_ledger.py's header
    establishes the raw-sqlite convention for on-disk truth, and here it additionally
    keeps ι's suite off the write paths tasks ζ and η are concurrently rewriting.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            'INSERT INTO flake_occurrence '
            '(observed_at, test_id, project_id, verdict, call_site, runner, '
            ' merge_sha, task_id, psi_cpu_some10, detail) '
            "VALUES (?, ?, 'dark_factory', ?, ?, 'local', NULL, NULL, ?, '{}')",
            (observed_at, test_id, str(verdict), str(call_site), psi),
        )
        conn.commit()
    finally:
        conn.close()


def seed_debt(
    db_path: Path,
    *,
    test_id: str,
    opened_at: str,
    resolved_at: str | None = None,
    owner_task_id: str | None = '3552',
    open_count: int = 1,
    prior_resolved_at: str | None = None,
    prior_resolving_commit: str | None = None,
    last_occurrence_at: str | None = None,
) -> None:
    """Insert one flake_debt row with raw sqlite3 (never through open_debt/resolve_debt)."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            'INSERT INTO flake_debt '
            '(test_id, project_id, opened_at, resolved_at, owner_task_id, open_count, '
            ' prior_resolved_at, prior_resolving_commit, last_occurrence_at) '
            "VALUES (?, 'dark_factory', ?, ?, ?, ?, ?, ?, ?)",
            (
                test_id,
                opened_at,
                resolved_at,
                owner_task_id,
                open_count,
                prior_resolved_at,
                prior_resolving_commit,
                last_occurrence_at or opened_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()
