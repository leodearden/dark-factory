"""The recon-progress stall alarm (task 3767).

``file_cycle_stall`` puts one stall episode on the recon queue (minted, or
folded into its own pending record) and reports whether it is on record;
``CycleProgressAlarm`` ages each in-flight cycle's progress and files once per
stall episode.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest
from escalation.queue import EscalationQueue

from fused_memory.reconciliation.cycle_progress_alarm import (
    CycleStall,
    file_cycle_stall,
)

PROJECT_ID = 'dark_factory'
RUN_ID = '0123abcd-4567-89ef-0123-456789abcdef'
STARTED_AT = '2026-11-24T06:00:00+00:00'
PROGRESSED_AT = datetime(2026, 11, 24, 6, 5, tzinfo=UTC)
SUBJECT = f'recon-{RUN_ID[:8]}'


def _stall(progressed_at: datetime = PROGRESSED_AT) -> CycleStall:
    return CycleStall(
        project_id=PROJECT_ID,
        run_id=RUN_ID,
        stage='memory_consolidator',
        stage_run_id=RUN_ID,
        started_at=STARTED_AT,
        progressed_at=progressed_at,
        stalled_for_seconds=2701.4,
        threshold_seconds=2700.0,
    )


def _pending(queue: EscalationQueue, subject: str = SUBJECT):
    return queue.get_by_task(subject, status='pending')


# ---------------------------------------------------------------------------
# file_cycle_stall
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filing_a_stall_mints_one_l1_blocking_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')

    assert await file_cycle_stall(queue, _stall()) is True

    (esc,) = _pending(queue)
    assert esc.category == 'recon_cycle_stalled'
    assert esc.level == 1
    assert esc.severity == 'blocking'
    for text in (esc.summary, esc.detail):
        assert PROJECT_ID in text
        assert RUN_ID in text
        assert 'memory_consolidator' in text
    assert '2701' in esc.detail
    assert '2700' in esc.detail
    assert STARTED_AT in esc.detail
    assert PROGRESSED_AT.isoformat() in esc.detail
    assert esc.evidence and esc.evidence[0]['measured_at']
    assert esc.dedupe_fingerprint


@pytest.mark.asyncio
async def test_identical_stall_folds_into_the_pending_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')
    assert await file_cycle_stall(queue, _stall()) is True

    assert await file_cycle_stall(queue, _stall()) is True

    assert len(_pending(queue)) == 1


@pytest.mark.asyncio
async def test_a_later_stall_episode_is_its_own_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')
    assert await file_cycle_stall(queue, _stall()) is True

    later = PROGRESSED_AT + timedelta(minutes=50)
    assert await file_cycle_stall(queue, _stall(later)) is True

    assert len(_pending(queue)) == 2


@pytest.mark.asyncio
async def test_no_queue_files_nothing():
    assert await file_cycle_stall(None, _stall()) is False


class _IdFailingQueue:
    def make_id(self, key: str) -> str:
        raise OSError('disk gone')


@pytest.mark.asyncio
async def test_a_failed_write_reports_not_delivered_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        assert await file_cycle_stall(_IdFailingQueue(), _stall()) is False
    assert any(
        rec.levelno == logging.WARNING and RUN_ID in rec.getMessage()
        for rec in caplog.records
    )
