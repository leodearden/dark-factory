"""The recon-progress stall alarm (task 3767).

``file_cycle_stall`` puts one stall episode on the recon queue (minted, or
folded into its own pending record) and reports whether it is on record;
``CycleProgressAlarm`` ages each in-flight cycle's progress and files once per
stall episode.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from fused_memory.config.schema import ReconciliationConfig
from fused_memory.reconciliation.active_runs import ActiveRunRegistry
from fused_memory.reconciliation.cli_stage_runner import newest_transcript_write
from fused_memory.reconciliation.cycle_progress_alarm import (
    CycleProgressAlarm,
    CycleStall,
    file_cycle_stall,
    minimum_stall_threshold_seconds,
)
from reconciliation._cycle_progress_fixtures import FakeClock, touch_transcript

PROJECT_ID = 'dark_factory'
RUN_ID = '0123abcd-4567-89ef-0123-456789abcdef'
STARTED_AT = '2026-11-24T06:00:00+00:00'
PROGRESSED_AT = datetime(2026, 11, 24, 6, 5, tzinfo=UTC)
STALLED_FOR = timedelta(seconds=3001.4)
SUBJECT = f'recon-{RUN_ID[:8]}'


def _stall(progressed_at: datetime = PROGRESSED_AT) -> CycleStall:
    return CycleStall(
        project_id=PROJECT_ID,
        run_id=RUN_ID,
        stage='memory_consolidator',
        stage_run_id=RUN_ID,
        started_at=STARTED_AT,
        progressed_at=progressed_at,
        observed_at=progressed_at + STALLED_FOR,
        threshold_seconds=3000.0,
    )


def _pending(queue: EscalationQueue, subject: str = SUBJECT):
    return queue.get_by_task(subject, status='pending')


# ---------------------------------------------------------------------------
# file_cycle_stall
# ---------------------------------------------------------------------------


def test_filing_a_stall_mints_one_l1_blocking_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')

    assert file_cycle_stall(queue, _stall()) is True

    (esc,) = _pending(queue)
    assert esc.category == 'recon_cycle_stalled'
    assert esc.level == 1
    assert esc.severity == 'blocking'
    for text in (esc.summary, esc.detail):
        assert PROJECT_ID in text
        assert RUN_ID in text
        assert 'memory_consolidator' in text
    assert '3001' in esc.detail
    assert '3000' in esc.detail
    assert STARTED_AT in esc.detail
    assert PROGRESSED_AT.isoformat() in esc.detail
    assert esc.evidence and esc.evidence[0]['measured_at'] == (
        (PROGRESSED_AT + STALLED_FOR).isoformat()
    )
    assert esc.dedupe_fingerprint


def test_identical_stall_folds_into_the_pending_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')
    assert file_cycle_stall(queue, _stall()) is True

    assert file_cycle_stall(queue, _stall()) is True

    assert len(_pending(queue)) == 1


def test_a_later_stall_episode_is_its_own_record(tmp_path):
    queue = EscalationQueue(tmp_path / 'esc')
    assert file_cycle_stall(queue, _stall()) is True

    later = PROGRESSED_AT + timedelta(minutes=50)
    assert file_cycle_stall(queue, _stall(later)) is True

    assert len(_pending(queue)) == 2


def test_no_queue_files_nothing():
    assert file_cycle_stall(None, _stall()) is False


class _IdFailingQueue(EscalationQueue):
    """A real queue whose id mint fails, as on a vanished disk."""

    def make_id(self, key: str) -> str:
        raise OSError('disk gone')


def test_a_failed_write_reports_not_delivered_and_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert file_cycle_stall(_IdFailingQueue(tmp_path / 'esc'), _stall()) is False
    assert any(
        rec.levelno == logging.WARNING and RUN_ID in rec.getMessage()
        for rec in caplog.records
    )


class _UnlandedQueue(EscalationQueue):
    """A real queue whose submit accepts a record but writes it only once ``lands``."""

    def __init__(self, queue_dir):
        super().__init__(queue_dir)
        self.submitted: list[Escalation] = []
        self.lands = False

    def submit(self, escalation: Escalation) -> str:
        self.submitted.append(escalation)
        if self.lands:
            return super().submit(escalation)
        return escalation.id


def test_an_unconfirmed_write_reports_not_delivered_and_warns(tmp_path, caplog):
    queue = _UnlandedQueue(tmp_path / 'esc')

    with caplog.at_level(logging.WARNING):
        assert file_cycle_stall(queue, _stall()) is False

    assert any(
        rec.levelno == logging.WARNING and RUN_ID in rec.getMessage()
        for rec in caplog.records
    )
    assert not any(
        'reconciliation.cycle_stalled' in rec.getMessage() for rec in caplog.records
    )
    assert queue.get_pending() == []
    assert len(queue.submitted) == 1


# ---------------------------------------------------------------------------
# CycleProgressAlarm
# ---------------------------------------------------------------------------

THRESHOLD = 3000.0
GRACE = 450.0
STAGE = 'memory_consolidator'


class _Rig:
    """A real registry, real per-run transcript dirs and a real queue."""

    def __init__(self, tmp_path, *, read_transcript_write=None, file_stall=None):
        self.clock = FakeClock()
        self.registry = ActiveRunRegistry(clock=self.clock)
        self.data_dir = tmp_path / 'data'
        self.queue = EscalationQueue(tmp_path / 'esc')
        self.alarm = CycleProgressAlarm(
            read_cycles=self.registry.progress_snapshot,
            read_transcript_write=read_transcript_write or (
                lambda rid: newest_transcript_write(self.data_dir, rid)
            ),
            file_stall=file_stall or (lambda s: file_cycle_stall(self.queue, s)),
            threshold_seconds=THRESHOLD,
            stage_startup_grace_secs=GRACE,
            clock=self.registry.clock,
        )

    def track(self, run_id: str = RUN_ID):
        return self.registry.track(run_id, PROJECT_ID, STARTED_AT)

    def touch(self, run_id: str, *, ago: float = 60.0) -> None:
        touch_transcript(self.data_dir, run_id, at=self.clock() - timedelta(seconds=ago))

    def stalled_records(self):
        return [e for e in self.queue.get_pending() if e.category == 'recon_cycle_stalled']


@pytest.mark.asyncio
async def test_a_cycle_without_progress_past_the_threshold_files_one_stall(tmp_path):
    rig = _Rig(tmp_path)
    with rig.track() as active:
        active.stage(STAGE)
        rig.clock.advance(THRESHOLD + 1)

        (stall,) = await rig.alarm.check_once()

    assert stall.project_id == PROJECT_ID
    assert stall.run_id == RUN_ID
    assert stall.stage == STAGE
    assert stall.stalled_for_seconds >= THRESHOLD + 1
    assert len(rig.stalled_records()) == 1


@pytest.mark.asyncio
async def test_one_record_per_stall_episode_and_none_resolved(tmp_path):
    rig = _Rig(tmp_path)
    with rig.track() as active:
        active.stage(STAGE)
        rig.clock.advance(THRESHOLD + 1)
        assert len(await rig.alarm.check_once()) == 1
        (first,) = rig.stalled_records()

        for _ in range(2):
            rig.clock.advance(60)
            assert await rig.alarm.check_once() == []
        assert len(rig.stalled_records()) == 1

        active.stage('task_knowledge_sync')
        rig.clock.advance(THRESHOLD + 1)
        assert len(await rig.alarm.check_once()) == 1
        assert len(rig.stalled_records()) == 2

    other_run = 'fedcba98-7654-3210-fedc-ba9876543210'
    with rig.track(other_run) as active:
        active.stage(STAGE)
        rig.clock.advance(THRESHOLD + 1)
        (stall,) = await rig.alarm.check_once()
        assert stall.run_id == other_run

    assert len(rig.stalled_records()) == 3
    record = rig.queue.get(first.id)
    assert record is not None and record.status == 'pending'


@pytest.mark.asyncio
async def test_a_long_stage_whose_transcript_keeps_advancing_never_alarms(tmp_path):
    rig = _Rig(tmp_path)
    with rig.track() as active:
        active.stage(STAGE)
        for _ in range(10):
            rig.clock.advance(810)
            rig.touch(RUN_ID)
            assert await rig.alarm.check_once() == []

        rig.registry.enter_stage(
            RUN_ID, 'task_knowledge_sync', stage_run_id='remediation-run',
        )
        for _ in range(10):
            rig.clock.advance(810)
            rig.touch('remediation-run')
            assert await rig.alarm.check_once() == []

    assert rig.queue.get_pending() == []


@pytest.mark.asyncio
async def test_a_transcript_read_glitch_cannot_mint_a_phantom_episode(tmp_path):
    reads: list[datetime | None] = []

    def read_transcript_write(run_id: str) -> datetime | None:
        return reads[-1]

    rig = _Rig(tmp_path, read_transcript_write=read_transcript_write)
    with rig.track() as active:
        active.stage(STAGE)
        reads.append(rig.clock() + timedelta(seconds=100))
        rig.clock.advance(100 + THRESHOLD + 1)
        assert len(await rig.alarm.check_once()) == 1

        reads.append(None)
        rig.clock.advance(60)
        assert await rig.alarm.check_once() == []

    assert len(rig.stalled_records()) == 1


@pytest.mark.asyncio
async def test_the_sentinel_is_claimed_only_on_delivery(tmp_path):
    calls: list[CycleStall] = []

    def file_stall(stall: CycleStall) -> bool:
        calls.append(stall)
        return len(calls) > 1

    rig = _Rig(tmp_path, file_stall=file_stall)
    with rig.track() as active:
        active.stage(STAGE)
        rig.clock.advance(THRESHOLD + 1)

        assert await rig.alarm.check_once() == []
        rig.clock.advance(60)
        (stall,) = await rig.alarm.check_once()
        assert stall.run_id == RUN_ID
        rig.clock.advance(60)
        assert await rig.alarm.check_once() == []

    assert len(calls) == 2


@pytest.mark.asyncio
async def test_an_unconfirmed_write_is_refiled_on_the_next_tick(tmp_path):
    unlanded = _UnlandedQueue(tmp_path / 'unlanded')
    rig = _Rig(tmp_path, file_stall=lambda s: file_cycle_stall(unlanded, s))
    with rig.track() as active:
        active.stage(STAGE)
        rig.clock.advance(THRESHOLD + 1)

        assert await rig.alarm.check_once() == []
        rig.clock.advance(60)
        assert await rig.alarm.check_once() == []
        assert len(unlanded.submitted) == 2

        unlanded.lands = True
        rig.clock.advance(60)
        (stall,) = await rig.alarm.check_once()
        assert stall.run_id == RUN_ID
        (record,) = unlanded.get_pending()
        assert record.category == 'recon_cycle_stalled'

        rig.clock.advance(60)
        assert await rig.alarm.check_once() == []


def test_the_threshold_floor_is_pre_spawn_allowance_plus_cap_wait_plus_startup_grace():
    assert minimum_stall_threshold_seconds(GRACE) == 600.0 + 1800.0 + GRACE


@pytest.mark.parametrize('threshold', [2700.0, 600.0 + 1800.0 + GRACE])
def test_a_threshold_at_or_below_the_floor_is_refused(threshold):
    with pytest.raises(ValueError) as excinfo:
        CycleProgressAlarm(
            read_cycles=tuple,
            read_transcript_write=lambda rid: None,
            file_stall=lambda s: file_cycle_stall(None, s),
            threshold_seconds=threshold,
            stage_startup_grace_secs=GRACE,
            clock=FakeClock(),
        )
    message = str(excinfo.value)
    for number in (f'{threshold:g}', '2850', '600', '1800', '450'):
        assert number in message


def test_the_config_defaults_clear_the_floor():
    config = ReconciliationConfig()
    assert config.cycle_progress_stall_threshold_seconds > minimum_stall_threshold_seconds(
        config.stage_startup_grace_secs,
    )
    CycleProgressAlarm(
        read_cycles=tuple,
        read_transcript_write=lambda rid: None,
        file_stall=lambda s: file_cycle_stall(None, s),
        threshold_seconds=config.cycle_progress_stall_threshold_seconds,
        stage_startup_grace_secs=config.stage_startup_grace_secs,
        clock=FakeClock(),
    )


@pytest.mark.asyncio
async def test_run_forever_survives_a_failed_check_and_cancels_cleanly(caplog):
    calls: list[int] = []
    checked_after_the_failure = asyncio.Event()

    def read_cycles():
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError('registry read failed')
        if len(calls) >= 3:
            checked_after_the_failure.set()
        return ()

    alarm = CycleProgressAlarm(
        read_cycles=read_cycles,
        read_transcript_write=lambda rid: None,
        file_stall=lambda s: file_cycle_stall(None, s),
        threshold_seconds=THRESHOLD,
        stage_startup_grace_secs=GRACE,
        clock=FakeClock(),
    )
    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(alarm.run_forever(interval_seconds=0))
        await checked_after_the_failure.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert any(
        rec.levelno == logging.WARNING and 'registry read failed' in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_a_wedged_default_executor_cannot_silence_the_alarm(tmp_path):
    release = threading.Event()
    wedged = ThreadPoolExecutor(max_workers=1)
    wedged.submit(release.wait)
    asyncio.get_running_loop().set_default_executor(wedged)
    rig = _Rig(tmp_path)
    try:
        with rig.track() as active:
            active.stage(STAGE)
            rig.clock.advance(THRESHOLD + 1)

            (stall,) = await rig.alarm.check_once()
    finally:
        release.set()
        rig.alarm.close()

    assert stall.run_id == RUN_ID
    assert len(rig.stalled_records()) == 1


class _OverrunSignal(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.seen = asyncio.Event()

    def emit(self, record: logging.LogRecord) -> None:
        if 'still running' in record.getMessage():
            self.seen.set()


@pytest.mark.asyncio
async def test_a_check_blocked_on_its_worker_thread_is_reported_while_blocked(tmp_path):
    release = threading.Event()

    def blocked_read(run_id: str) -> datetime | None:
        release.wait()
        return None

    rig = _Rig(tmp_path, read_transcript_write=blocked_read)
    signal = _OverrunSignal()
    alarm_logger = logging.getLogger('fused_memory.reconciliation.cycle_progress_alarm')
    alarm_logger.addHandler(signal)
    try:
        with rig.track() as active:
            active.stage(STAGE)
            task = asyncio.create_task(rig.alarm.run_forever(interval_seconds=0))
            await signal.seen.wait()
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        release.set()
        alarm_logger.removeHandler(signal)
        rig.alarm.close()
