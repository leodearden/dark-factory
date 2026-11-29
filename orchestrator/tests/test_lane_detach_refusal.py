"""The L1 a lane-checkout reconciler files when it cannot detach a dead task's lane (task 7957)."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from escalation.models import HARNESS_SENTINEL_ROLE_PREFIXES
from escalation.queue import EscalationQueue

from orchestrator.lane_detach_refusal import (
    LANE_DETACH_REFUSED_ROLE,
    LaneDetachRefusal,
    file_lane_detach_refusal,
    lane_detach_refused_sentinel,
)

_TASK_ID = '3965'


@pytest.fixture
def queue(tmp_path: Path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'escalations')


def _lane(tmp_path: Path, name: str = '_lane-5') -> Path:
    return tmp_path / 'wt' / name


def _file(
    queue: EscalationQueue | None, lane: Path, task_status: str | None, task_id: str = _TASK_ID,
) -> str | None:
    return file_lane_detach_refusal(
        queue,
        LaneDetachRefusal(task_id=task_id, lane=lane, task_status=task_status),
        branch_prefix='task/',
        filing_claimant_run_id='run-x',
    )


def _open_l1s(queue: EscalationQueue, lane: Path):
    return queue.get_by_task(lane_detach_refused_sentinel(lane.name), status='pending', level=1)


def test_files_one_pending_l1_naming_the_lane_for_a_deleted_task(
    queue: EscalationQueue, tmp_path: Path,
):
    lane = _lane(tmp_path)

    filed = _file(queue, lane, None)

    assert filed is not None
    [esc] = _open_l1s(queue, lane)
    assert esc.id == filed
    assert esc.level == 1
    assert esc.severity == 'blocking'
    assert esc.category == 'infra_issue'
    assert esc.agent_role == LANE_DETACH_REFUSED_ROLE
    assert esc.agent_role.startswith(HARNESS_SENTINEL_ROLE_PREFIXES)
    assert esc.filing_claimant_run_id == 'run-x'
    assert len(esc.summary) <= 200
    assert str(lane) in esc.summary and _TASK_ID in esc.summary
    assert str(lane) in esc.detail
    assert f'task/{_TASK_ID}' in esc.detail
    assert 'deleted' in esc.detail
    assert f'git -C {lane} status' in esc.detail


def test_terminal_task_status_is_named(queue: EscalationQueue, tmp_path: Path):
    lane = _lane(tmp_path)

    filed = _file(queue, lane, 'done')

    assert filed is not None
    [esc] = _open_l1s(queue, lane)
    assert 'terminal (done)' in esc.detail
    assert 'deleted' not in esc.detail


def test_the_action_first_checks_the_lane_is_still_on_the_named_branch(
    queue: EscalationQueue, tmp_path: Path,
):
    lane = _lane(tmp_path)

    _file(queue, lane, 'done')

    [esc] = _open_l1s(queue, lane)
    assert f'Branch: task/{_TASK_ID}' in esc.detail
    guard = f'git -C {lane} branch --show-current'
    assert esc.suggested_action.startswith(f'First run `{guard}`'), esc.suggested_action
    assert 'touch nothing' in esc.suggested_action


def test_a_repeat_refusal_refreshes_the_one_open_l1(queue: EscalationQueue, tmp_path: Path):
    lane = _lane(tmp_path)

    first = _file(queue, lane, None)
    second = _file(queue, lane, None)

    assert first is not None
    assert second == first
    [esc] = _open_l1s(queue, lane)
    assert esc.dedupe_count == 1


def test_a_later_task_refused_on_the_same_lane_is_named_by_the_open_l1(
    queue: EscalationQueue, tmp_path: Path,
):
    lane = _lane(tmp_path)
    later_task = '4100'

    _file(queue, lane, 'done')
    _file(queue, lane, None, task_id=later_task)

    [esc] = _open_l1s(queue, lane)
    assert later_task in esc.summary
    assert f'Branch: task/{later_task}' in esc.detail
    assert f'task/{_TASK_ID}' not in esc.summary + esc.detail
    assert f'{later_task} (deleted)' in esc.detail


def test_a_different_lane_files_its_own_l1(queue: EscalationQueue, tmp_path: Path):
    lane_5 = _lane(tmp_path, '_lane-5')
    lane_6 = _lane(tmp_path, '_lane-6')

    assert _file(queue, lane_5, None) is not None
    assert _file(queue, lane_6, None) is not None

    assert len(_open_l1s(queue, lane_5)) == 1
    assert len(_open_l1s(queue, lane_6)) == 1


def test_no_queue_returns_none(tmp_path: Path):
    assert _file(None, _lane(tmp_path), None) is None


def test_filing_failure_is_logged_not_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
):
    lane = _lane(tmp_path)
    broken = MagicMock(spec=EscalationQueue)
    broken.get_by_task.return_value = []
    broken.make_id.return_value = 'esc-broken-1'
    broken.submit.side_effect = RuntimeError('disk full')

    with caplog.at_level(logging.WARNING, logger='orchestrator.lane_detach_refusal'):
        filed = _file(broken, lane, None)

    assert filed is None
    assert any(
        str(lane) in record.getMessage() for record in caplog.records
        if record.name == 'orchestrator.lane_detach_refusal' and record.levelno == logging.WARNING
    ), caplog.text
