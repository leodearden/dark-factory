"""A ColdFallbackReporter bound to a real tmp escalation queue and event store, and reads over both."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.cold_fallback import (
    ColdFallbackReporter,
    ColdFallbackSite,
    ShortfallReason,
    cold_fallback_sentinel,
)
from orchestrator.event_store import EventStore, EventType


@dataclass(frozen=True)
class ReportedStores:
    """The stores one bound reporter writes to."""

    queue: EscalationQueue
    events_db: Path
    reporter: ColdFallbackReporter

    def pending(self, site: ColdFallbackSite, reason: ShortfallReason) -> list[Escalation]:
        return self.queue.get_by_task(
            cold_fallback_sentinel(site, reason), status='pending', level=1,
        )

    def all_pending(self) -> list[Escalation]:
        return self.queue.get_pending()

    def events(self) -> list[dict]:
        return cold_fallback_events(self.events_db)


def cold_fallback_events(events_db: Path) -> list[dict]:
    """The data of every cold_build_fallback row in *events_db*, oldest first."""
    if not events_db.exists():
        return []
    conn = sqlite3.connect(events_db)
    try:
        rows = conn.execute(
            'SELECT data FROM events WHERE event_type = ? ORDER BY id',
            (EventType.cold_build_fallback.value,),
        ).fetchall()
    finally:
        conn.close()
    return [json.loads(row[0]) for row in rows]


def bound_reporter(
    tmp_path: Path, *, project_id: str = 'proj-x', host: str = 'host-a',
) -> ReportedStores:
    """A reporter bound to a queue at ``tmp_path/'queue'`` and an event store at ``tmp_path/'runs.db'``."""
    queue = EscalationQueue(tmp_path / 'queue')
    events_db = tmp_path / 'runs.db'
    reporter = ColdFallbackReporter(project_id=project_id, host=host)
    reporter.bind(
        escalation_queue=queue,
        event_store=EventStore(events_db, 'run-x'),
        filing_claimant_run_id='run-x',
    )
    return ReportedStores(queue=queue, events_db=events_db, reporter=reporter)
