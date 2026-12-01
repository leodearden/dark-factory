"""DegradedLaneAlarm: one remote host's run of degraded lane results, filed and cleared.

PRD ``plans/task-verify-lanes-prd.md`` §5 C9, row 20.  Driven through the
public seam only: ``bind_queue`` with a real :class:`EscalationQueue` on disk,
then ``observe(host, result)`` with results carrying the three lane facts.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import pytest
from escalation.models import Escalation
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


def pending(queue: EscalationQueue, host: str) -> list[Escalation]:
    return queue.get_by_task(degraded_lane_sentinel(host), status='pending')


class _RecordingQueue(EscalationQueue):
    """A real queue that notes (observation index, thread id) at each read or write."""

    def __init__(self, queue_dir: Path, *, read_fails: Exception | None = None) -> None:
        super().__init__(queue_dir)
        self.observation = 0
        self.touches: list[tuple[int, int]] = []
        self.read_fails = read_fails

    def note_touch(self) -> None:
        self.touches.append((self.observation, threading.get_ident()))

    def get_by_task(
        self, task_id: str, status: str | None = None, level: int | None = None,
        agent_role: str | None = None,
    ) -> list[Escalation]:
        self.note_touch()
        if self.read_fails is not None:
            raise self.read_fails
        return super().get_by_task(task_id, status=status, level=level, agent_role=agent_role)

    def submit(self, escalation: Escalation) -> str:
        self.note_touch()
        return super().submit(escalation)

    def resolve(self, escalation_id: str, resolution: str, dismiss: bool = False, **kwargs: Any) -> Escalation | None:
        self.note_touch()
        return super().resolve(escalation_id, resolution, dismiss, **kwargs)

    def touched_at(self) -> set[int]:
        return {observation for observation, _ in self.touches}


async def _observe_each(
    alarm: DegradedLaneAlarm, queue: _RecordingQueue, host: str, results: list[VerifyResult],
) -> None:
    for index, result in enumerate(results, start=1):
        queue.observation = index
        await alarm.observe(host, result)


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
