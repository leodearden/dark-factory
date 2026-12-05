"""The architect-stage block sites stamp a typed CharterClass (PRD decision 9).

Each site runs the REAL ``TaskWorkflow._mark_blocked`` against a real
EscalationQueue, and is observed through the TerminalReport it leaves and the
escalation records it files.  The classified set is exactly the one
``shared/src/shared/quality_series/rows.py::_CHARTER_BACKFILL_PREFIXES``
classifies, so the charter series does not step when the producer lands.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _recording_event_store import _RecordingEventStore
from escalation.queue import EscalationQueue
from shared.quality_series.rows import CharterClass
from test_workflow import _CheckSequence, _make_workflow, _wire_scope_backend
from test_workflow_already_done import (
    _arm_queue,
    _assert_held_behind_one_provenance_l1,
    _Fixture,
    _make,
    _refusal_delivered_checks_block,
    _refusal_malformed_false_premise,
    _refusal_malformed_report,
    _refusal_malformed_sha,
    _refusal_malformed_unactionable_task,
    _refusal_reachability_unanswered,
    _refusal_rejected_mark_done,
    _refusal_unattributed_hold,
    _refusal_unreachable_commit,
)

from orchestrator.agents.invoke import AgentResult
from orchestrator.merge_lane import PLAN_FILES_NOT_TOUCHED_REASON_PREFIX
from orchestrator.merge_lane.gates import PlanFilesTouchedResult
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome
from orchestrator.workflow_types import TerminalReport

pytestmark = pytest.mark.medium


def _terminal(wf: TaskWorkflow) -> TerminalReport:
    report = wf._terminal_report
    assert report is not None
    return report


def _unactionable_report(wf: TaskWorkflow) -> Awaitable[WorkflowOutcome]:
    return wf._handle_unactionable_task_report()


def _false_premise_report(wf: TaskWorkflow) -> Awaitable[WorkflowOutcome]:
    return wf._handle_false_premise_report()


def _already_done_report(wf: TaskWorkflow) -> Awaitable[WorkflowOutcome]:
    return wf._handle_already_done_report()


def _first_detail_lines(queue: EscalationQueue, task_id: str) -> list[str]:
    return [esc.detail.split('\n', 1)[0] for esc in queue.get_by_task(task_id)]


def _assert_stamped(
    wf: TaskWorkflow, queue: EscalationQueue, *,
    charter_class: CharterClass, reason_prefix: str,
) -> None:
    report = _terminal(wf)
    assert report.charter_class is charter_class
    assert report.reason.startswith(reason_prefix)
    first_lines = _first_detail_lines(queue, wf.task_id)
    assert first_lines, 'the block filed no escalation'
    assert first_lines == [f'charter_class: {charter_class.value}'] * len(first_lines)


@dataclass(frozen=True)
class _Site:
    arm: Callable[[Path, pytest.MonkeyPatch], _Fixture]
    handle: Callable[[TaskWorkflow], Awaitable[WorkflowOutcome]]
    charter_class: CharterClass
    reason_prefix: str
    level: int


def _unactionable(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_unactionable_task(reason='spec contradicts main', evidence='e')
    return f


def _false_premise(tmp_path: Path, _mp: pytest.MonkeyPatch) -> _Fixture:
    f = _make(worktree=tmp_path / 'wt', project_root=tmp_path / 'proj')
    f.artifacts.write_false_premise(
        classification='exactness', premise='p', evidence='e', proposed_resolution='r',
    )
    return f


_ALREADY_DONE = 'Architect reported task already done'

_SITES = {
    'unactionable': _Site(
        _unactionable, _unactionable_report,
        CharterClass.UNDER_SPECIFIED, 'Architect reported task unactionable', level=1,
    ),
    'false_premise': _Site(
        _false_premise, _false_premise_report,
        CharterClass.UNDER_SPECIFIED, 'Architect reported false RED-test premise', level=1,
    ),
    'already_done_not_reachable': _Site(
        _refusal_unreachable_commit, _already_done_report,
        CharterClass.STALE_CHARTER, _ALREADY_DONE, level=0,
    ),
    'already_done_git_could_not_answer': _Site(
        _refusal_reachability_unanswered, _already_done_report,
        CharterClass.STALE_CHARTER, _ALREADY_DONE, level=0,
    ),
    'already_done_delivered_checks_absent': _Site(
        _refusal_delivered_checks_block, _already_done_report,
        CharterClass.STALE_CHARTER, _ALREADY_DONE, level=0,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize('site', _SITES.values(), ids=_SITES.keys())
async def test_an_architect_block_site_stamps_its_charter_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: _Site,
):
    f = site.arm(tmp_path, monkeypatch)
    queue = _arm_queue(f, tmp_path)

    outcome = await site.handle(f.wf)

    assert outcome == WorkflowOutcome.BLOCKED
    _assert_stamped(
        f.wf, queue, charter_class=site.charter_class, reason_prefix=site.reason_prefix,
    )
    assert site.level in {esc.level for esc in queue.get_by_task(f.wf.task_id)}


@pytest.mark.asyncio
async def test_an_unattributed_hold_is_stale_charter_and_files_nothing_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    f = _refusal_unattributed_hold(tmp_path, monkeypatch)
    queue = _arm_queue(f, tmp_path)

    outcome = await _already_done_report(f.wf)

    _assert_held_behind_one_provenance_l1(f, queue, outcome)
    report = _terminal(f.wf)
    assert report.charter_class is CharterClass.STALE_CHARTER
    assert report.reason.startswith(_ALREADY_DONE)


_UNCLASSIFIED = {
    'malformed_already_done': (_refusal_malformed_report, _already_done_report),
    'malformed_sha': (_refusal_malformed_sha, _already_done_report),
    'malformed_unactionable_task': (_refusal_malformed_unactionable_task, _unactionable_report),
    'malformed_false_premise': (_refusal_malformed_false_premise, _false_premise_report),
    'already_done_rejected': (_refusal_rejected_mark_done, _already_done_report),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('arm', 'handle'), _UNCLASSIFIED.values(), ids=_UNCLASSIFIED.keys(),
)
async def test_a_block_the_backfill_leaves_unclassified_stays_unclassified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    arm: Callable[[Path, pytest.MonkeyPatch], _Fixture],
    handle: Callable[[TaskWorkflow], Awaitable[WorkflowOutcome]],
):
    f = arm(tmp_path, monkeypatch)
    queue = _arm_queue(f, tmp_path)

    outcome = await handle(f.wf)

    assert outcome == WorkflowOutcome.BLOCKED
    assert _terminal(f.wf).charter_class is None
    filed = queue.get_by_task(f.wf.task_id)
    assert filed
    assert not any('charter_class:' in esc.detail for esc in filed)


_GATE_TASK_ID = '2656'


def _arm_plan_files_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[TaskWorkflow, EscalationQueue]:
    """test_workflow_narrowing_exit_reports.py::_arm_gate, with the REAL
    _mark_blocked, a real queue and a narrowing pass that stages no report."""
    wf = _make_workflow(tmp_path=tmp_path, task_id=_GATE_TASK_ID)
    artifacts = wf.artifacts
    assert artifacts is not None
    monkeypatch.setattr(wf, 'event_store', _RecordingEventStore())

    async def fake_run(cmd, **_kw):
        if cmd[:2] == ['git', 'cherry']:
            return 0, '- 1111111\n', ''
        return 0, 'branch_head_sha\n', ''
    monkeypatch.setattr('orchestrator.workflow._run', fake_run)
    monkeypatch.setattr(
        'orchestrator.merge_lane.gates._check_plan_files_touched_in_branch',
        _CheckSequence([PlanFilesTouchedResult(not_touched=['a.py'])]),
    )

    async def fake_invoke(role, prompt, cwd, **_kw):
        del role, prompt, cwd
        artifacts.write_plan({'files': ['a.py', 'b.py', 'c.py']})
        return AgentResult(success=True, output='', cost_usd=0.0, turns=1)
    monkeypatch.setattr(wf, '_invoke', fake_invoke)
    wf.briefing.build_plan_tightening_prompt = AsyncMock(return_value='PROMPT')
    _wire_scope_backend(wf, ['a.py', 'b.py', 'c.py'])
    wf.merge_queue = asyncio.Queue()
    wf.task = {
        'id': _GATE_TASK_ID, 'title': 'T', 'description': 'd',
        'metadata': {'files': ['a.py']},
    }

    wf.scheduler.set_task_status = AsyncMock()
    wf.scheduler.update_task = AsyncMock(return_value=True)
    wf.scheduler.get_status = AsyncMock(return_value='in-progress')
    queue = EscalationQueue(tmp_path / 'escalations')
    wf.escalation_queue = queue
    wf.config.unblock_auto.enabled = False
    return wf, queue


@pytest.mark.asyncio
async def test_the_plan_files_gate_block_is_plan_files_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    wf, queue = _arm_plan_files_gate(tmp_path, monkeypatch)

    outcome = await wf._submit_to_merge_queue(_GATE_TASK_ID, merge_phase=True)

    assert outcome == WorkflowOutcome.BLOCKED
    _assert_stamped(
        wf, queue, charter_class=CharterClass.PLAN_FILES_UNTOUCHED,
        reason_prefix=PLAN_FILES_NOT_TOUCHED_REASON_PREFIX,
    )
    assert {esc.level for esc in queue.get_by_task(_GATE_TASK_ID)} == {1}
