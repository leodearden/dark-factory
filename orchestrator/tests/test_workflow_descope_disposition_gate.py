"""γ refuses a merge submission whose descope records the branch contradicts (task 4033).

``plans/task-amendment-delivery-prd.md`` C6/D13: the refusal happens before
enqueue, its block reason is rebase-stable so the merge-outcome thrash bound
applies, and an honoured or ride-along record proceeds to the queue. The
worktree is a real git checkout; reaching the queue is observed through a fake
whose ``put`` raises.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Protocol
from unittest.mock import AsyncMock

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merged_in_branch import git
from _workflow_helpers import _make, _make_git_ops
from escalation.categories import EscalationCategory
from shared.task_metadata import RetryLedger

from orchestrator.plan_descope import DESCOPED_STEPS_KEY
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

pytestmark = pytest.mark.asyncio

_SEED = RepoSeed(files=(('.gitignore', '.task/\n'), ('p.txt', 'p0\n')), message='base')


class _Request(Protocol):
    task_id: str


class _Enqueued(Exception):
    def __init__(self, request: _Request) -> None:
        super().__init__('the submission reached the merge queue')
        self.request = request


class _RaisingQueue(asyncio.Queue[_Request]):
    def __init__(self) -> None:
        super().__init__()
        self.put_calls = 0

    async def put(self, item: _Request) -> None:
        self.put_calls += 1
        raise _Enqueued(item)


class _Scene:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo', _SEED)
        self.base = git(self.repo, 'rev-parse', 'HEAD')
        self.worktree = tmp_path / 'wt'
        git(self.repo, 'worktree', 'add', '-q', '-b', 'task/50', str(self.worktree))
        self.x = self.commit({'p.txt': 'pX\n'}, 'X')
        git(self.worktree, 'branch', 'keep-x', self.x)

    def commit(self, files: dict[str, str], message: str) -> str:
        for rel, text in files.items():
            (self.worktree / rel).write_text(text)
        git(self.worktree, 'add', '-A')
        git(self.worktree, 'commit', '-q', '-m', message)
        return git(self.worktree, 'rev-parse', 'HEAD')

    def drop_x(self) -> None:
        git(self.worktree, 'reset', '-q', '--hard', self.base)
        self.commit({'q.txt': 'q1\n'}, 'unrelated task work')

    def rebase_x_onto_a_new_tip(self) -> None:
        self.drop_x()
        git(self.worktree, 'cherry-pick', self.x)


def _entry(commit: str, disposition: str) -> dict:
    return {
        'step_id': 'step-1',
        'commit': commit,
        'disposition': disposition,
        'authority': 'esc-4033-2',
        'note': 'dropped by a revalidation',
    }


def _reasons(mark_blocked: AsyncMock) -> list[str]:
    return [
        call.args[0] if call.args else call.kwargs['reason']
        for call in mark_blocked.call_args_list
    ]


def _workflow(
    scene: _Scene, monkeypatch: pytest.MonkeyPatch, disposition: str = 'orphan',
) -> tuple[TaskWorkflow, AsyncMock, _RaisingQueue]:
    wf = _make(worktree=scene.worktree, project_root=scene.repo).wf
    wf.git_ops = _make_git_ops(scene.repo)
    monkeypatch.setattr(wf.git_ops, 'rebind_branch_to_head', AsyncMock(return_value=True))
    wf.plan = {DESCOPED_STEPS_KEY: [_entry(scene.x, disposition)]}
    queue = _RaisingQueue()
    wf.merge_queue = queue
    wf.merge_inflight_registry = None
    wf._module_configs = []
    mark_blocked = AsyncMock(return_value=WorkflowOutcome.BLOCKED)
    monkeypatch.setattr(wf, '_mark_blocked', mark_blocked)
    return wf, mark_blocked, queue


async def test_an_orphan_that_lands_is_refused_before_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = _Scene(tmp_path)
    wf, mark_blocked, queue = _workflow(scene, monkeypatch)

    outcome = await wf._submit_to_merge_queue('50', merge_phase=True)

    assert outcome is WorkflowOutcome.BLOCKED
    mark_blocked.assert_awaited_once()
    kwargs = mark_blocked.call_args.kwargs
    [reason] = _reasons(mark_blocked)
    for part in (scene.x, 'step-1', 'orphan'):
        assert part in reason
    assert kwargs['merge_phase'] is True
    assert kwargs['category'] == EscalationCategory.DESCOPE_DISPOSITION_NOT_HONOURED
    assert kwargs['evidence']
    assert queue.put_calls == 0


async def test_the_refusal_signature_survives_a_rebase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = _Scene(tmp_path)
    wf, mark_blocked, _queue = _workflow(scene, monkeypatch)

    await wf._submit_to_merge_queue('50', merge_phase=True)
    first = wf._merge_outcome_signature()
    scene.rebase_x_onto_a_new_tip()
    await wf._submit_to_merge_queue('50', merge_phase=True)

    assert mark_blocked.await_count == 2
    reasons = _reasons(mark_blocked)
    assert reasons[0] == reasons[1]
    assert first == RetryLedger.compute_merge_outcome_signature(
        EscalationCategory.DESCOPE_DISPOSITION_NOT_HONOURED.value, reasons[0],
    )
    assert first != RetryLedger.compute_merge_outcome_signature('', '', '')
    assert wf._merge_outcome_signature() == first


async def test_an_honoured_orphan_proceeds_to_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = _Scene(tmp_path)
    scene.drop_x()
    wf, mark_blocked, _queue = _workflow(scene, monkeypatch)

    with pytest.raises(_Enqueued) as enqueued:
        await wf._submit_to_merge_queue('50', merge_phase=True)

    assert enqueued.value.request.task_id == '50'
    mark_blocked.assert_not_awaited()


async def test_a_ride_along_record_proceeds_to_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = _Scene(tmp_path)
    wf, mark_blocked, _queue = _workflow(scene, monkeypatch, disposition='ride-along')

    with pytest.raises(_Enqueued):
        await wf._submit_to_merge_queue('50', merge_phase=True)

    mark_blocked.assert_not_awaited()
