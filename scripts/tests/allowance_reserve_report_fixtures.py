"""Stores for the allowance-reserve report's tests, every row written by the real producers."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections import Counter
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from shared.cost_store import CostStore
from shared.project_layout import runs_db
from shared.testing_reserve import DEFAULT_RESERVE_BLOCK, ReserveClock, reserve_gate
from shared.usage_gate import UsageGate

SCRIPT = Path(__file__).resolve().parents[1] / 'allowance_reserve_report.py'
WRITE_TIMEOUT_SECS = 5.0
_WEEKDAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')


class RecordingCostStore(CostStore):
    """A CostStore that signals each account event it has finished writing."""

    def __init__(self, db_path: Path) -> None:
        super().__init__(db_path)
        self._written: Counter[str] = Counter()
        self._changed = asyncio.Condition()

    async def save_account_event(
        self,
        *,
        account_name: str,
        event_type: str,
        project_id: str | None,
        run_id: str | None,
        details: str | None,
        created_at: str,
    ) -> None:
        await super().save_account_event(
            account_name=account_name,
            event_type=event_type,
            project_id=project_id,
            run_id=run_id,
            details=details,
            created_at=created_at,
        )
        async with self._changed:
            self._written[event_type] += 1
            self._changed.notify_all()

    async def written(self, event_type: str, count: int = 1, timeout: float = WRITE_TIMEOUT_SECS) -> None:
        """Return once *count* rows of *event_type* have been written."""
        async with self._changed:
            await asyncio.wait_for(
                self._changed.wait_for(lambda: self._written[event_type] >= count), timeout
            )


def protected_block(now: datetime) -> dict[str, object]:
    """The default reserve block, its weekly reset two hours before *now*: *now* is protected."""
    reset = (now - timedelta(hours=2)).replace(second=0, microsecond=0)
    return {**DEFAULT_RESERVE_BLOCK, 'weekly_reset_utc': f'{_WEEKDAYS[reset.weekday()]} {reset:%H:%M}'}


def real_now() -> datetime:
    return datetime.now(UTC)


@asynccontextmanager
async def attached_gate(
    store_path: Path,
    gate_dir: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str,
) -> AsyncIterator[tuple[UsageGate, RecordingCostStore]]:
    """A reserve gate on *now*'s clock, attached to a store at *store_path*; its config row is written."""
    gate_dir.mkdir(parents=True, exist_ok=True)
    store = RecordingCostStore(store_path)
    await store.open()
    gate = reserve_gate(gate_dir, clock=ReserveClock(now), block=block)
    gate.run_id = run_id
    gate.project_id = project_id
    try:
        gate.attach_cost_store(store)
        if block is not None:
            await store.written('reserve_config')
        yield gate, store
    finally:
        await gate.shutdown()
        await store.close()


async def store_with_config(
    store_path: Path,
    tmp: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str,
) -> Path:
    """Write *store_path* as a process with reserve *block* would at start; return it."""
    async with attached_gate(
        store_path, tmp / f'gate-{run_id}', now=now, block=block, run_id=run_id, project_id=project_id
    ):
        pass
    return store_path


async def project_store_with_config(
    root: Path,
    tmp: Path,
    *,
    now: datetime,
    block: Mapping[str, object] | None,
    run_id: str,
    project_id: str,
) -> Path:
    """Write *root*'s runs.db as a process with reserve *block* would at start; return the store."""
    return await store_with_config(
        runs_db(root), tmp, now=now, block=block, run_id=run_id, project_id=project_id
    )


def report_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != 'DASHBOARD_KNOWN_PROJECT_ROOTS'}
    env.update(extra or {})
    env['TZ'] = 'UTC'
    return env


def run_report(args: Sequence[str], env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=report_env(env),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
