"""Read-only access to the ``verify_admission_plan`` events in an orchestrator runs.db."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

# Copied from orchestrator/src/orchestrator/event_store.py::EventType.verify_admission_plan, not
# imported: scripts/tests run under `uv run --project shared`, which installs no orchestrator.
PLAN_EVENT_TYPE = 'verify_admission_plan'


def plan_rows(db_path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Every ``verify_admission_plan`` event in *db_path* as ``(timestamp, payload)``, in write order.

    The database is opened read-only: a live orchestrator's runs.db is never written."""
    conn = sqlite3.connect(f'{db_path.resolve().as_uri()}?mode=ro', uri=True)
    try:
        rows = conn.execute(
            'SELECT timestamp, data FROM events WHERE event_type = ? ORDER BY id', (PLAN_EVENT_TYPE,),
        ).fetchall()
    finally:
        conn.close()
    return [(timestamp, json.loads(data)) for timestamp, data in rows]
