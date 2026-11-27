"""The scheduler's durable eligibility clock: two stamps per task.

Both stamps are taken the first tick a task is a dispatch candidate, and
both are kept across process restarts and across transient candidacy gaps (a
cooldown, a PSI hold, one tick off the candidate list).  They differ only in
who drops them:

- the starvation watchdog's anchor, ``eligible_since``, is dropped when the
  task dispatches, leaves ``pending``, or goes terminal (``forget``);
- the first-eligible stamp (plans/priority-at-later-gates-prd.md §6.2), the
  age the later gates order by, survives dispatch and re-pend and is dropped
  only once the task is done or cancelled (``drop_first_eligible``).

Because candidacy already requires satisfied dependencies, the age measured
from either stamp excludes any dependency wait before the task's first
candidacy.  A wait after it is counted: a still-pending task that loses
candidacy (a dependency reopens, an external-dependency hold) keeps its
stamps, as for any other candidacy gap.  Because the stamps are
reloaded at startup, a restart re-stamps nothing, so the backlog cannot be
stamped into one cohort that ages past the watchdog's floor together.

Stamps live in their own SQLite file (``scheduler_eligibility.db``), beside
``park_eviction_requests.db`` and apart from the overrides schema that
fused-memory hand-mirrors.  A store fault never stops the scheduler: the
in-memory maps stay authoritative for the process and the fault is logged.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from shared.sqlite_sync_base import apply_full_durability_pragmas_sync

from orchestrator.config import OrchestratorConfig

logger = logging.getLogger(__name__)

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS eligibility_anchors (
    project_root    TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    eligible_since  TEXT NOT NULL,
    PRIMARY KEY (project_root, task_id)
);
CREATE TABLE IF NOT EXISTS first_eligible (
    project_root    TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    at              TEXT NOT NULL,
    seeded_from     TEXT,
    PRIMARY KEY (project_root, task_id)
);
"""


@dataclass(frozen=True)
class FirstEligibleRow:
    """One stored first-eligible stamp; *seeded_from* is None when observed."""

    at: datetime
    seeded_from: str | None


def _stored_instant(at: datetime) -> str:
    return at.astimezone(UTC).isoformat()


class EligibilityClockStore:
    """Connect-per-call SQLite persistence for both eligibility stamps."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(_SCHEMA)
        finally:
            conn.close()

    @classmethod
    def from_config(cls, config: OrchestratorConfig) -> EligibilityClockStore:
        return cls(config.eligibility_clock_db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        apply_full_durability_pragmas_sync(conn, busy_timeout_ms=5000)
        return conn

    def load(self, project_root: str) -> dict[str, datetime]:
        conn = self._connect()
        try:
            rows = conn.execute(
                'SELECT task_id, eligible_since FROM eligibility_anchors '
                'WHERE project_root=?',
                (project_root,),
            ).fetchall()
        finally:
            conn.close()
        return {task_id: datetime.fromisoformat(since) for task_id, since in rows}

    def first_eligible_rows(self, project_root: str) -> dict[str, FirstEligibleRow]:
        conn = self._connect()
        try:
            rows = conn.execute(
                'SELECT task_id, at, seeded_from FROM first_eligible '
                'WHERE project_root=?',
                (project_root,),
            ).fetchall()
        finally:
            conn.close()
        return {
            task_id: FirstEligibleRow(datetime.fromisoformat(at), seeded_from)
            for task_id, at, seeded_from in rows
        }

    def stamp(self, project_root: str, anchors: Mapping[str, datetime]) -> None:
        """Persist *anchors* as both stamps; a task keeps any stamp it has."""
        rows = [
            (project_root, task_id, _stored_instant(since))
            for task_id, since in anchors.items()
        ]
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    'INSERT OR IGNORE INTO eligibility_anchors '
                    '(project_root, task_id, eligible_since) VALUES (?, ?, ?)',
                    rows,
                )
                conn.executemany(
                    'INSERT OR IGNORE INTO first_eligible '
                    '(project_root, task_id, at) VALUES (?, ?, ?)',
                    rows,
                )
        finally:
            conn.close()

    def forget(self, project_root: str, task_ids: Iterable[str]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    'DELETE FROM eligibility_anchors '
                    'WHERE project_root=? AND task_id=?',
                    [(project_root, task_id) for task_id in task_ids],
                )
        finally:
            conn.close()

    def drop_first_eligible(self, project_root: str, task_ids: Iterable[str]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    'DELETE FROM first_eligible WHERE project_root=? AND task_id=?',
                    [(project_root, task_id) for task_id in task_ids],
                )
        finally:
            conn.close()


class EligibilityClock:
    """In-memory stamps for one project, loaded once and written through.

    *store* None gives a memory-only clock (bare-Scheduler unit tests).
    """

    def __init__(self, store: EligibilityClockStore | None, project_root: str) -> None:
        self._store = store
        self._project_root = project_root
        self._anchors: dict[str, datetime] = {}
        self._first_eligible: dict[str, datetime] = {}
        self._load()

    def _load(self) -> None:
        if self._store is None:
            return
        try:
            anchors = self._store.load(self._project_root)
            rows = self._store.first_eligible_rows(self._project_root)
        except sqlite3.Error:
            logger.warning(
                'eligibility clock: cannot load stamps from %s; starting empty',
                self._store.db_path, exc_info=True,
            )
            return
        self._anchors = anchors
        self._first_eligible = {tid: row.at for tid, row in rows.items()}

    def observe(self, task_ids: Iterable[str], now: datetime) -> None:
        """Stamp *now* for every candidate missing either stamp."""
        new = {
            tid: now for tid in task_ids
            if tid not in self._anchors or tid not in self._first_eligible
        }
        if not new:
            return
        for tid in new:
            self._anchors.setdefault(tid, now)
            self._first_eligible.setdefault(tid, now)
        if self._store is None:
            return
        try:
            self._store.stamp(self._project_root, new)
        except sqlite3.Error:
            logger.warning(
                'eligibility clock: cannot persist %d stamp(s); they hold in '
                'memory for this process only', len(new), exc_info=True,
            )

    def age_secs(self, task_id: str, now: datetime) -> float:
        anchor = self._anchors.get(task_id)
        if anchor is None:
            return 0.0
        return max(0.0, (now - anchor).total_seconds())

    def forget(self, task_ids: Iterable[str]) -> None:
        """Drop the watchdog anchor; the first-eligible stamp is never touched."""
        gone = [tid for tid in task_ids if self._anchors.pop(tid, None) is not None]
        if not gone or self._store is None:
            return
        try:
            self._store.forget(self._project_root, gone)
        except sqlite3.Error:
            logger.warning(
                'eligibility clock: cannot forget %d anchor(s) durably; a '
                'restart will reload them', len(gone), exc_info=True,
            )

    def task_ids(self) -> frozenset[str]:
        return frozenset(self._anchors)

    def first_eligible_at(self, task_id: str) -> datetime | None:
        return self._first_eligible.get(task_id)

    def first_eligible_ids(self) -> frozenset[str]:
        return frozenset(self._first_eligible)

    def drop_first_eligible(self, task_ids: Iterable[str]) -> None:
        gone = [
            tid for tid in task_ids
            if self._first_eligible.pop(tid, None) is not None
        ]
        if not gone or self._store is None:
            return
        try:
            self._store.drop_first_eligible(self._project_root, gone)
        except sqlite3.Error:
            logger.warning(
                'eligibility clock: cannot drop %d first-eligible stamp(s) '
                'durably; a restart will reload them', len(gone), exc_info=True,
            )
