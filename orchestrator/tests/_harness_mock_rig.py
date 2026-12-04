"""A Harness over a real Scheduler, a spied RunStore and a real EventStore.

Shared by the harness pause, digest and EWA test files, so none of them
imports a builder from another test file.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

from orchestrator.config import OrchestratorConfig
from orchestrator.event_store import EventStore
from orchestrator.harness import Harness
from orchestrator.run_store import RunStore


def make_harness_with_mocks(tmp_path: Path) -> tuple[Harness, MagicMock, EventStore]:
    """Build a Harness with a real Scheduler, a MagicMock RunStore, and a real EventStore.

    The Harness is built without ``run()``, which needs a running MCP server;
    the RunStore is a spec'd MagicMock so a test can spy on persistence calls,
    and the EventStore writes to a tmp DB that ``query_events`` reads back.
    """
    config = OrchestratorConfig(project_root=tmp_path)
    harness = Harness(config)

    mock_run_store = MagicMock(spec=RunStore)
    harness._run_store = mock_run_store
    harness._run_id = 'run-test-0001'

    event_store = EventStore(tmp_path / 'events.db', 'run-test-0001')
    harness.event_store = event_store

    return harness, mock_run_store, event_store


def query_events(event_store: EventStore, event_type_str: str) -> list[dict]:
    """Query all rows matching event_type_str from the EventStore's DB."""
    conn = sqlite3.connect(str(event_store.db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        'SELECT * FROM events WHERE event_type = ? ORDER BY id',
        (event_type_str,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
