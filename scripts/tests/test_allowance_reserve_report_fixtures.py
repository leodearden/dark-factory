"""scripts/tests/allowance_reserve_report_fixtures.py: the reserve waits it records for the report's tests."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import allowance_reserve_report as report
import pytest
from allowance_reserve_report_fixtures import (
    LOW_WAIT_SECS,
    attached_gate,
    protected_block,
    real_now,
    record_reserve_waits,
)
from shared.account_reserve import WorkClass, WorkKind
from shared.project_layout import runs_db
from shared.testing_reserve import RESERVE_ACCOUNT, cap_all_but_reserve

pytestmark = pytest.mark.medium


@pytest.mark.timing(reason='the real stall of the worker it injects before the gate parks is the behaviour under test')
def _stalls_on_first_resolution(work_class: WorkClass, stall_secs: float) -> Callable[[], WorkClass]:
    stalled = False

    def resolve() -> WorkClass:
        nonlocal stalled
        if not stalled:
            stalled = True
            time.sleep(stall_secs)
        return work_class

    return resolve


@pytest.mark.timing(reason='a real stall of the worker before the gate parks is the behaviour under test')
async def test_a_worker_stall_before_the_gate_parks_still_records_the_wait(tmp_path: Path):
    now = real_now()
    store_path = runs_db(tmp_path / 'eta')
    t1 = WorkClass(kind=WorkKind.TASK, project_id='eta', tier='low', task_id='t1', role='implementer')
    async with attached_gate(
        store_path, tmp_path / 'gate-eta', now=now, block=protected_block(now), run_id='run-e1', project_id='eta',
    ) as (gate, store):
        cap_all_but_reserve(gate)
        await record_reserve_waits(gate, store, [_stalls_on_first_resolution(t1, 2 * LOW_WAIT_SECS)])

    store_ref = report.Store('eta', store_path)
    reading = report.read_store(store_ref, report.config_rows_of(store_ref), RESERVE_ACCOUNT, now - timedelta(days=1))
    assert [(wait.task_id, wait.waited_secs > 0) for wait in reading.waits] == [('t1', True)]
    assert len(reading.wait_starts) == 1


async def test_a_caller_the_gate_serves_fails_by_its_position_before_any_hold(tmp_path: Path):
    now = real_now()
    t1 = WorkClass(kind=WorkKind.TASK, project_id='eta', tier='low', task_id='t1', role='implementer')
    async with attached_gate(
        runs_db(tmp_path / 'eta'), tmp_path / 'gate-eta', now=now, block=protected_block(now), run_id='run-e1',
        project_id='eta',
    ) as (gate, store):
        with pytest.raises(AssertionError, match=r'until all had parked; these ended, by position: \{0: '):
            await record_reserve_waits(gate, store, [t1])
