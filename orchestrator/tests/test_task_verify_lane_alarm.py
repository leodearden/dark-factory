"""DegradedLaneAlarm: one remote host's run of degraded lane results, filed and cleared.

PRD ``plans/task-verify-lanes-prd.md`` §5 C9, row 20.  Driven through the
public seam only: ``bind_queue`` with a real :class:`EscalationQueue` on disk,
then ``observe(host, result)`` with results carrying the three lane facts.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from escalation.models import (
    BORN_AT_L2_SEVERITIES,
    HARNESS_SENTINEL_ROLE_PREFIXES,
    Escalation,
)
from escalation.queue import EscalationQueue

from orchestrator.task_verify_lane_alarm import (
    DegradedLaneAlarm,
    degraded_lane_sentinel,
    lane_degraded,
)
from orchestrator.verify import VerifyResult

_ALARM_LOGGER = 'orchestrator.task_verify_lane_alarm'


def _lane_result(lane: str = '', kept: bool = False, note: str = '') -> VerifyResult:
    return VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='green',
        host_lane=lane, host_lane_kept=kept, host_lane_note=note,
    )


_DEGRADED = _lane_result('', False, 'no_free_lane')
_KEPT = _lane_result('_task-verify-0', True, '')
_LANES_OFF = _lane_result('', False, '')


def pending(queue: EscalationQueue, host: str) -> list[Escalation]:
    return queue.get_by_task(degraded_lane_sentinel(host), status='pending')


class _RecordingQueue(EscalationQueue):
    """A real queue that notes (observation index, thread id) and the operation at each
    read or write; ``hold_next_read`` parks the next read until that event is set."""

    def __init__(self, queue_dir: Path, *, read_fails: Exception | None = None) -> None:
        super().__init__(queue_dir)
        self.observation = 0
        self.touches: list[tuple[int, int]] = []
        self.ops: list[str] = []
        self.read_fails = read_fails
        self.fail_next_resolve: Exception | None = None
        self.hold_next_read: threading.Event | None = None
        self.read_held = threading.Event()

    def note_touch(self, op: str) -> None:
        self.touches.append((self.observation, threading.get_ident()))
        self.ops.append(op)

    def get_by_task(
        self, task_id: str, status: str | None = None, level: int | None = None,
        agent_role: str | None = None,
    ) -> list[Escalation]:
        self.note_touch('read')
        hold, self.hold_next_read = self.hold_next_read, None
        if hold is not None:
            self.read_held.set()
            hold.wait()
        if self.read_fails is not None:
            raise self.read_fails
        return super().get_by_task(task_id, status=status, level=level, agent_role=agent_role)

    def submit(self, escalation: Escalation) -> str:
        self.note_touch('submit')
        return super().submit(escalation)

    def resolve(self, escalation_id: str, resolution: str, dismiss: bool = False, **kwargs: Any) -> Escalation | None:
        self.note_touch('resolve')
        failure, self.fail_next_resolve = self.fail_next_resolve, None
        if failure is not None:
            raise failure
        return super().resolve(escalation_id, resolution, dismiss, **kwargs)

    def touched_at(self) -> set[int]:
        return {observation for observation, _ in self.touches}


async def _observe_each(
    alarm: DegradedLaneAlarm, queue: _RecordingQueue, host: str, results: list[VerifyResult],
) -> None:
    for index, result in enumerate(results, start=1):
        queue.observation = index
        await alarm.observe(host, result)


async def _yield_to_spawned_tasks() -> None:
    """Let every task already spawned run as far as it can without waiting on a thread."""
    for _ in range(3):
        await asyncio.sleep(0)


def _bound(tmp_path: Path) -> tuple[DegradedLaneAlarm, EscalationQueue]:
    queue = EscalationQueue(tmp_path / 'esc')
    alarm = DegradedLaneAlarm()
    alarm.bind_queue(queue)
    return alarm, queue


class TestLaneDegraded:
    @pytest.mark.parametrize(('lane', 'kept', 'note'), [
        pytest.param('_task-verify-0', False, '', id='first-run-in-a-new-lane'),
        pytest.param('', False, 'no_free_lane', id='no-free-lane'),
        pytest.param('', False, 'lane_root_unavailable', id='lane-root-unavailable'),
        pytest.param('_task-verify-0', False, 'kept_dropped_low_disk', id='kept-dropped'),
        pytest.param('_task-verify-0', False, 'lane_recreated', id='lane-recreated'),
    ])
    def test_a_lane_result_that_kept_nothing_is_degraded(
        self, lane: str, kept: bool, note: str,
    ) -> None:
        assert lane_degraded(_lane_result(lane, kept, note)) is True

    @pytest.mark.parametrize(('lane', 'kept', 'note'), [
        pytest.param('_task-verify-0', True, '', id='kept'),
        pytest.param('', False, '', id='lanes-off'),
        pytest.param('', True, '', id='kept-without-a-lane-name'),
    ])
    def test_a_kept_or_laneless_result_is_healthy(self, lane: str, kept: bool, note: str) -> None:
        assert lane_degraded(_lane_result(lane, kept, note)) is False


@pytest.mark.asyncio
class TestDegradedLaneL1:
    async def test_the_second_consecutive_degraded_result_files_one_l1(
        self, tmp_path: Path,
    ) -> None:
        alarm, queue = _bound(tmp_path)

        await alarm.observe('laptop', _lane_result('', False, 'no_free_lane'))
        assert pending(queue, 'laptop') == []

        await alarm.observe('laptop', _lane_result('_task-verify-0', False, 'lane_recreated'))

        [record] = pending(queue, 'laptop')
        assert record.task_id == '__task_verify_lane_degraded__laptop'
        assert (record.level, record.category, record.severity, record.agent_role) == (
            1, 'infra_issue', 'blocking', 'orchestrator-verify-host-monitor',
        )
        assert 'no_free_lane' in record.detail
        assert 'lane_recreated' in record.detail

    async def test_a_third_degraded_result_files_nothing_more(self, tmp_path: Path) -> None:
        alarm, queue = _bound(tmp_path)
        await alarm.observe('laptop', _DEGRADED)
        await alarm.observe('laptop', _DEGRADED)
        [filed] = pending(queue, 'laptop')

        await alarm.observe('laptop', _DEGRADED)

        assert [record.id for record in pending(queue, 'laptop')] == [filed.id]

    async def test_a_kept_result_resolves_the_l1(self, tmp_path: Path) -> None:
        alarm, queue = _bound(tmp_path)
        await alarm.observe('laptop', _DEGRADED)
        await alarm.observe('laptop', _DEGRADED)
        [filed] = pending(queue, 'laptop')

        await alarm.observe('laptop', _KEPT)

        assert pending(queue, 'laptop') == []
        resolved = queue.get(filed.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

    async def test_an_l1_closed_by_hand_while_still_degraded_is_refiled(
        self, tmp_path: Path,
    ) -> None:
        alarm, queue = _bound(tmp_path)
        await alarm.observe('laptop', _DEGRADED)
        await alarm.observe('laptop', _DEGRADED)
        [filed] = pending(queue, 'laptop')
        queue.resolve(filed.id, 'closed by hand', resolution_class='benign')

        await alarm.observe('laptop', _DEGRADED)
        assert pending(queue, 'laptop') == []

        await alarm.observe('laptop', _DEGRADED)
        [refiled] = pending(queue, 'laptop')
        assert refiled.id != filed.id
        assert refiled.level == 1

    async def test_each_host_keeps_its_own_streak(self, tmp_path: Path) -> None:
        alarm, queue = _bound(tmp_path)

        await alarm.observe('laptop', _DEGRADED)
        await alarm.observe('box', _DEGRADED)
        await alarm.observe('laptop', _DEGRADED)

        assert len(pending(queue, 'laptop')) == 1
        assert pending(queue, 'box') == []

    async def test_an_unbound_alarm_files_nothing_and_raises_nothing(
        self, tmp_path: Path,
    ) -> None:
        alarm = DegradedLaneAlarm()

        for _ in range(10):
            await alarm.observe('laptop', _DEGRADED)

        queue = EscalationQueue(tmp_path / 'esc')
        alarm.bind_queue(queue)
        assert queue.get_by_task(degraded_lane_sentinel('laptop')) == []

    async def test_the_queue_is_touched_only_when_a_check_is_due_and_off_the_loop(
        self, tmp_path: Path,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc')
        alarm = DegradedLaneAlarm()
        alarm.bind_queue(queue)
        loop_thread = threading.get_ident()

        await _observe_each(alarm, queue, 'laptop', [
            _DEGRADED, _DEGRADED, _DEGRADED, _DEGRADED, _KEPT, _DEGRADED, _KEPT,
        ])

        assert queue.touched_at() == {2, 4, 5}
        assert all(thread != loop_thread for _, thread in queue.touches)

    async def test_a_queue_failure_is_logged_and_swallowed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc', read_fails=OSError('disk gone'))
        alarm = DegradedLaneAlarm()
        alarm.bind_queue(queue)
        caplog.set_level(logging.WARNING, logger=_ALARM_LOGGER)

        await alarm.observe('laptop', _DEGRADED)
        await alarm.observe('laptop', _DEGRADED)

        assert len(queue.touches) == 1
        assert any(
            record.name == _ALARM_LOGGER and record.levelno == logging.WARNING
            for record in caplog.records
        )

    @pytest.mark.defect('review:10737:07fe3145403a')
    async def test_a_failed_resolve_is_retried_at_the_next_healthy_result(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc')
        alarm = DegradedLaneAlarm()
        alarm.bind_queue(queue)
        caplog.set_level(logging.WARNING, logger=_ALARM_LOGGER)
        await alarm.observe('laptop', _KEPT)
        await _degraded_times(alarm, 2)
        [filed] = pending(queue, 'laptop')

        queue.fail_next_resolve = OSError('disk gone')
        await alarm.observe('laptop', _KEPT)
        assert any(
            record.name == _ALARM_LOGGER and record.levelno == logging.WARNING
            for record in caplog.records
        )
        assert [record.id for record in pending(queue, 'laptop')] == [filed.id]

        await alarm.observe('laptop', _KEPT)
        assert pending(queue, 'laptop') == []
        resolved = queue.get(filed.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

        touches = len(queue.touches)
        await alarm.observe('laptop', _KEPT)
        assert len(queue.touches) == touches

    async def test_a_cancelled_observe_holds_the_queue_until_its_section_ends(
        self, tmp_path: Path,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc')
        alarm = DegradedLaneAlarm()
        alarm.bind_queue(queue)
        await alarm.observe('laptop', _DEGRADED)
        release = threading.Event()
        queue.hold_next_read = release
        filing = asyncio.create_task(alarm.observe('laptop', _DEGRADED))
        try:
            assert await asyncio.to_thread(queue.read_held.wait, 10)
            filing.cancel()
            clearing = asyncio.create_task(alarm.observe('laptop', _KEPT))
            await _yield_to_spawned_tasks()
            assert not filing.done()
            assert not clearing.done()
            assert queue.ops == ['read']
        finally:
            release.set()

        with pytest.raises(asyncio.CancelledError):
            await filing
        await clearing

        assert queue.ops == ['read', 'submit', 'read', 'resolve']
        assert pending(queue, 'laptop') == []


async def _degraded_times(alarm: DegradedLaneAlarm, n: int, host: str = 'laptop') -> None:
    for _ in range(n):
        await alarm.observe(host, _DEGRADED)


@pytest.mark.asyncio
class TestDegradedLaneL2:
    async def test_the_tenth_degraded_result_files_an_l2_that_supersedes_the_l1(
        self, tmp_path: Path,
    ) -> None:
        alarm, queue = _bound(tmp_path)
        await _degraded_times(alarm, 2)
        [l1] = pending(queue, 'laptop')

        await _degraded_times(alarm, 8)

        [l2] = pending(queue, 'laptop')
        assert l2.level == 2
        assert l2.severity in BORN_AT_L2_SEVERITIES
        assert l2.agent_role.startswith(HARNESS_SENTINEL_ROLE_PREFIXES)
        assert l2.task_id == degraded_lane_sentinel('laptop')
        superseded = queue.get(l1.id)
        assert superseded is not None
        assert superseded.status == 'resolved'
        assert superseded.resolution is not None
        assert l2.id in superseded.resolution

    async def test_an_l1_the_l2_failed_to_supersede_is_superseded_at_the_next_check(
        self, tmp_path: Path,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc')
        alarm = DegradedLaneAlarm()
        alarm.bind_queue(queue)
        await _degraded_times(alarm, 9)
        [l1] = pending(queue, 'laptop')

        queue.fail_next_resolve = OSError('disk gone')
        await alarm.observe('laptop', _DEGRADED)
        assert sorted(record.level for record in pending(queue, 'laptop')) == [1, 2]

        await _degraded_times(alarm, 2)

        [l2] = pending(queue, 'laptop')
        assert l2.level == 2
        superseded = queue.get(l1.id)
        assert superseded is not None
        assert superseded.status == 'resolved'
        assert superseded.resolution is not None
        assert l2.id in superseded.resolution

    async def test_an_l2_closed_while_still_degraded_returns_at_l2(self, tmp_path: Path) -> None:
        alarm, queue = _bound(tmp_path)
        await _degraded_times(alarm, 10)
        [l2] = pending(queue, 'laptop')
        queue.resolve(l2.id, 'closed by hand', resolution_class='benign')

        await alarm.observe('laptop', _DEGRADED)
        assert pending(queue, 'laptop') == []

        await alarm.observe('laptop', _DEGRADED)
        [returned] = pending(queue, 'laptop')
        assert returned.id != l2.id
        assert returned.level == 2

    async def test_a_lanes_off_result_resolves_the_l2_and_resets_the_streak(
        self, tmp_path: Path,
    ) -> None:
        alarm, queue = _bound(tmp_path)
        await _degraded_times(alarm, 10)
        assert len(pending(queue, 'laptop')) == 1

        await alarm.observe('laptop', _LANES_OFF)
        assert pending(queue, 'laptop') == []

        await alarm.observe('laptop', _DEGRADED)
        assert pending(queue, 'laptop') == []


@pytest.mark.asyncio
class TestAcrossARestart:
    async def test_the_first_healthy_result_after_a_restart_clears_an_alarm_left_open(
        self, tmp_path: Path,
    ) -> None:
        queue = _RecordingQueue(tmp_path / 'esc')
        before_restart = DegradedLaneAlarm()
        before_restart.bind_queue(queue)
        await _degraded_times(before_restart, 2)
        assert len(pending(queue, 'laptop')) == 1

        after_restart = DegradedLaneAlarm()
        after_restart.bind_queue(queue)
        await after_restart.observe('laptop', _KEPT)
        assert pending(queue, 'laptop') == []

        touches = len(queue.touches)
        await after_restart.observe('laptop', _KEPT)
        assert len(queue.touches) == touches

    async def test_a_healthy_result_while_unbound_does_not_use_up_the_restart_check(
        self, tmp_path: Path,
    ) -> None:
        queue = EscalationQueue(tmp_path / 'esc')
        before_restart = DegradedLaneAlarm()
        before_restart.bind_queue(queue)
        await _degraded_times(before_restart, 2)
        [left_open] = pending(queue, 'laptop')

        after_restart = DegradedLaneAlarm()
        await after_restart.observe('laptop', _KEPT)
        after_restart.bind_queue(queue)
        await after_restart.observe('laptop', _KEPT)

        assert pending(queue, 'laptop') == []
        resolved = queue.get(left_open.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

    async def test_an_unbound_alarm_keeps_counting_toward_the_l2(self, tmp_path: Path) -> None:
        alarm = DegradedLaneAlarm()
        await _degraded_times(alarm, 11)
        queue = EscalationQueue(tmp_path / 'esc')
        alarm.bind_queue(queue)

        await alarm.observe('laptop', _DEGRADED)

        [record] = pending(queue, 'laptop')
        assert record.level == 2
