"""The amendment-delivery scene: one real task worktree, dispatched again and again.

Shared by ``test_amendment_delivery_boundary.py`` (task 4037, η), which runs
``plans/task-amendment-delivery-prd.md`` §10 rows 1–12 as dispatch chains.

The scene holds what outlives a dispatch: a real repo and task worktree, a real
GitOps, the task's durable ``.task-meta`` roots, a real EventStore and a
merge-faithful metadata store. Each ``dispatch`` builds a FRESH TaskWorkflow
over them and fakes only the agent subprocess: ``invoke_with_cap_retry`` is
replaced by a stand-in that records the prompt it was handed and runs scripted
actions through the real plan tools. The real ``_invoke`` and the real
BriefingAssembler stay in the path, so a row reads the prompt the agent got.

A dispatch opens its artifacts as ``TaskWorkflow._setup_worktree_and_artifacts``
does: fresh TaskArtifacts over the roots the workflow resolves, the prior
dispatch's base read before ``init`` rewrites it at this dispatch's fork point,
then the lane symlinks. The rest of that setup is not run: the scene owns the
worktree and its rebases, so there is no worktree creation, venv sync,
iteration-log hygiene, lineage retirement or ``_base_commit`` (the merge
submission's plan-files gate stays off, as in γ's own workflow test).

Every reach into workflow internals lives in this module, so the test file
reads as postconditions only.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

from _briefing_helpers import memory_transport
from _git_fixtures import RepoSeed, seed_repo
from _merged_in_branch import git
from _raising_merge_queue import Enqueued, QueuedRequest, RaisingMergeQueue
from _workflow_helpers import (
    FakeMcp,
    FakeMetadataBackend,
    _config,
    _make_git_ops,
    wire_metadata_backend,
)
from shared.cli_invoke import AgentResult

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.artifacts import PLAN_TASK_TEXT_FP_KEY, TaskArtifacts
from orchestrator.event_store import EventStore, EventType
from orchestrator.mcp.plan_tools import (
    _add_plan_step,
    _confirm_plan,
    _create_plan,
    _record_descoped_step,
)
from orchestrator.scheduler import TaskAssignment
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

TASK_ID = '4037'
TITLE = 'Greet the caller'
PLAN_FILE = 'greeter/greet.py'
UNRELATED_FILE = 'elsewhere/notes.txt'

_REPLAYS = Path(__file__).parent / 'fixtures' / 'amendment_delivery' / 'replays.json'

_SEED = RepoSeed(
    files=(
        ('.gitignore', '.task/\n'),
        (PLAN_FILE, 'def greet(name):\n    return name\n'),
        (UNRELATED_FILE, 'notes\n'),
    ),
    message='base',
)

Action = Callable[['AmendmentScene'], object]
"""What a stand-in agent does during its turn, against the live scene."""


class _TaskText(TypedDict):
    description: str
    details: str | None


def _ok(envelope: Mapping[str, Any]) -> None:
    assert envelope.get('status') == 'ok', envelope


def create_plan(files: Sequence[str] = (PLAN_FILE,)) -> Action:
    """``create_plan`` over whatever plan exists, as the architect's MCP call makes it."""
    return lambda scene: _ok(
        _create_plan(scene.artifacts, TASK_ID, TITLE, 'analysis', list(files)),
    )


def add_step(step_id: str, step_type: str, description: str | None = None) -> Action:
    return lambda scene: _ok(
        _add_plan_step(scene.artifacts, step_id, step_type, description or f'{step_id} {step_type}'),
    )


def confirm() -> Action:
    return lambda scene: _ok(_confirm_plan(scene.artifacts))


def wipe_to(*step_ids: str, files: Sequence[str] = (PLAN_FILE,)) -> Action:
    """``create_plan`` over the existing plan, then each of *step_ids* as a fresh pending impl step."""
    actions = [create_plan(files), *(add_step(step_id, 'impl') for step_id in step_ids)]

    def act(scene: AmendmentScene) -> None:
        for action in actions:
            action(scene)
    return act


def record_drop(
    step_id: str, commit: str, disposition: str, authority: str, note: str,
) -> Action:
    """The descope record, written by the plan tool a revalidating architect calls."""
    return lambda scene: _ok(
        _record_descoped_step(scene.artifacts, step_id, commit, disposition, authority, note),
    )


def replay(name: str) -> dict:
    """A recorded incident shape from ``fixtures/amendment_delivery/replays.json``."""
    return json.loads(_REPLAYS.read_text())[name]


def commit(files: Mapping[str, str], message: str) -> Action:
    """A real commit on the task branch writing *files*."""
    return lambda scene: scene.commit(files, message)


def mark(step_id: str, sha: str | None = None) -> Action:
    """Mark *step_id* done at *sha*, by default the task branch's HEAD."""
    def act(scene: AmendmentScene) -> None:
        assert scene.artifacts.mark_step_committed(step_id, sha or scene.head())
    return act


@dataclass(frozen=True)
class Step:
    """A plan step to seed: done at *commit* when one is given, else pending."""

    id: str
    type: str
    commit: str | None = None


@dataclass(frozen=True)
class Dispatch:
    outcome: WorkflowOutcome
    prompts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Execution:
    outcome: WorkflowOutcome
    session_id: str
    prompts: list[str]


@dataclass(frozen=True)
class Submission:
    """A merge submission: refused with a block, or observed reaching the queue."""

    outcome: WorkflowOutcome | None
    enqueued: QueuedRequest | None
    put_calls: int
    block_reason: str | None
    block_category: str | None


class AmendmentScene:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo', _SEED)
        self.worktree = tmp_path / 'wt'
        git(self.repo, 'worktree', 'add', '-q', '-b', f'task/{TASK_ID}', str(self.worktree))
        self.git_ops = _make_git_ops(self.repo)
        self.config = _config(
            self.repo, revalidation_skip_enabled=True, plan_text_fp_gate_enabled=True,
            max_execute_iterations=1,
        )
        self.artifacts = TaskArtifacts.for_task(self.worktree, TASK_ID)
        """The plan tools' view of the task's artifacts, outside any one dispatch."""
        self.event_store = EventStore(tmp_path / 'runs.db', run_id='amendment-delivery')
        self._metadata = FakeMetadataBackend()
        self._text: _TaskText = {'description': '', 'details': None}
        self._refused_recall = AsyncMock(side_effect=ConnectionRefusedError('no memory in tests'))
        with memory_transport(self._refused_recall):
            self.briefing = BriefingAssembler(self.config)

    def main_sha(self) -> str:
        return git(self.repo, 'rev-parse', 'main')

    def advance_main(self, files: Mapping[str, str]) -> str:
        """A real commit on main writing *files*; returns main's new sha."""
        for rel, text in files.items():
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git(self.repo, 'add', '--', *files)
        git(self.repo, 'commit', '-q', '-m', f'main advances: {", ".join(files)}')
        return self.main_sha()

    def head(self) -> str:
        return git(self.worktree, 'rev-parse', 'HEAD')

    def fork_point(self) -> str:
        """Where the task branch leaves main: a reused lane's dispatch base."""
        return git(self.worktree, 'merge-base', 'main', 'HEAD')

    def commit(
        self, files: Mapping[str, str], message: str, *, also: Sequence[str] = (),
    ) -> str:
        """A real commit on the task branch writing *files*, plus paths *also* already staged."""
        for rel, text in files.items():
            path = self.worktree / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git(self.worktree, 'add', '--', *files, *also)
        git(self.worktree, 'commit', '-q', '-m', message)
        return self.head()

    def resolves(self, sha: str) -> bool:
        """Whether *sha* names a commit object in the repo."""
        probe = subprocess.run(
            ['git', 'cat-file', '-e', f'{sha}^{{commit}}'], cwd=self.repo, capture_output=True,
        )
        return probe.returncode == 0

    def recreate_branch_from_main(self) -> None:
        """The requeue shape: the task branch reset to main, nothing ahead of it."""
        git(self.worktree, 'reset', '-q', '--hard', 'main')

    def branch_commits(self) -> list[str]:
        """The task branch's commits that main does not carry, newest first."""
        return git(self.worktree, 'rev-list', 'main..HEAD').split()

    def blob(self, rev: str, path: str) -> str:
        return git(self.worktree, 'rev-parse', f'{rev}:{path}')

    def drop(self, sha: str) -> None:
        """Rebuild the task branch without *sha*, replaying the commits after it."""
        git(self.worktree, 'rebase', '-q', '--onto', f'{sha}^', sha)

    def cherry_pick(self, sha: str) -> str:
        git(self.worktree, 'cherry-pick', sha)
        return self.head()

    def restore(
        self, path: str, *, to_parent_of: str,
        rewrite: Mapping[str, str] | None = None, message: str = 'hand revert',
    ) -> str:
        """A commit putting *path* back to its blob before *to_parent_of*, plus any *rewrite*."""
        git(self.worktree, 'checkout', f'{to_parent_of}^', '--', path)
        return self.commit({**(rewrite or {})}, message, also=[path])

    def edit(self, path: str, text: str) -> str:
        return self.commit({path: text}, f'a kept step edits {path}')

    def amend_commit(self, files: Mapping[str, str]) -> str:
        return self.commit(files, f'amend: {", ".join(files)}')

    def main_cherry_pick(self, sha: str) -> str:
        """Main takes a patch-equivalent of *sha*."""
        git(self.repo, 'cherry-pick', sha)
        return self.main_sha()

    def rebase_onto_main(self) -> None:
        git(self.worktree, 'rebase', '-q', 'main')

    def plan(self) -> dict:
        return self.artifacts.read_plan()

    async def seed_plan(
        self, description: str, steps: Sequence[Step], files: Sequence[str] = (PLAN_FILE,),
    ) -> None:
        """An authored, confirmed, stamped plan, written by a real authoring dispatch at *description*."""
        authoring = await self.dispatch(description, architect=[
            create_plan(files),
            *(add_step(step.id, step.type) for step in steps),
            *(mark(step.id, step.commit) for step in steps if step.commit is not None),
            confirm(),
        ])
        assert authoring.outcome is WorkflowOutcome.PLANNED, authoring.outcome

    def strip_fingerprint(self) -> None:
        """The post-migration plan: every key it has, less ``_task_text_fp``."""
        plan = self.artifacts.read_plan()
        del plan[PLAN_TASK_TEXT_FP_KEY]
        self.artifacts.write_plan(plan)

    def metadata(self) -> dict:
        return dict(self._metadata.blob)

    def metadata_writes(self) -> list[dict]:
        """The payload of every metadata write the workflows made, in order."""
        return [call['metadata'] for call in self._metadata.update_task_calls]

    def events(self, event_type: EventType, **data: object) -> list[dict]:
        """The data of every *event_type* event whose data carries each of *data*."""
        return [
            event['data'] for event in self.event_store.fetch_events_by_type(event_type)
            if all(event['data'].get(key) == value for key, value in data.items())
        ]

    def count(self, event_type: EventType, **data: object) -> int:
        return len(self.events(event_type, **data))

    def no_plan_failures(self) -> int:
        return self.metadata()['retry_ledger']['consecutive_no_plan_failures']

    async def dispatch(
        self,
        description: str,
        details: str | None = None,
        architect: Sequence[Action] = (),
        remedy: Sequence[Action] | None = None,
    ) -> Dispatch:
        """One PLAN phase of a fresh dispatch at this task text.

        The architect runs *architect*; a second invocation, the done-step
        integrity remedy pass, runs *remedy*.
        """
        workflow = self._workflow(description, details)
        passes = [architect] if remedy is None else [architect, remedy]
        prompts: list[str] = []
        with self._agent(prompts, passes):
            outcome = await workflow._plan()
        return Dispatch(outcome=outcome, prompts=prompts)

    async def execute(
        self,
        description: str,
        details: str | None = None,
        *,
        implementer: Sequence[Action],
        amend_to: tuple[str, str | None] | None = None,
    ) -> Execution:
        """A dispatch that takes the plan as it stands, then runs ONE implementer iteration.

        The PLAN phase must take the revalidation skip, which hands the plan to
        this session as production does. *amend_to* rewrites the task text in
        the task store AND on this running workflow's own task dict, during the
        implementer's turn.
        """
        workflow = self._workflow(description, details)
        with self._agent([], []):
            planned = await workflow._plan()
        assert planned is WorkflowOutcome.PLANNED, planned

        def amend() -> None:
            if amend_to is not None:
                self._text = {'description': amend_to[0], 'details': amend_to[1]}
                workflow.task.update(self._text)

        prompts: list[str] = []
        with self._agent(prompts, [[*implementer, lambda _scene: amend()]]):
            outcome = await workflow._execute_iterations()
        return Execution(outcome=outcome, session_id=workflow.session_id, prompts=prompts)

    async def submit(self) -> Submission:
        """A fresh workflow's merge submission of the plan on disk, from MERGE.

        The settings are γ's own workflow test's: a raising merge queue, no
        in-flight registry, no module configs, and ``rebind_branch_to_head``
        stubbed. ``_mark_blocked`` runs for real; with no escalation queue it
        files nothing, and its terminal report carries the block.
        """
        workflow = self._workflow(**self._text)
        workflow.plan = self.artifacts.read_plan()
        queue = RaisingMergeQueue()
        workflow.merge_queue = queue
        workflow.merge_inflight_registry = None
        workflow._module_configs = []
        rebind = AsyncMock(return_value=True)
        try:
            with patch.object(self.git_ops, 'rebind_branch_to_head', rebind):
                outcome = await workflow._submit_to_merge_queue(TASK_ID, merge_phase=True)
        except Enqueued as enqueued:
            return Submission(None, enqueued.request, queue.put_calls, None, None)
        report = workflow._terminal_report
        return Submission(
            outcome, None, queue.put_calls,
            report.reason if report else None, report.block_category if report else None,
        )

    @contextmanager
    def _agent(
        self, prompts: list[str], passes: Sequence[Sequence[Action]],
    ) -> Iterator[None]:
        """Stand in for the agent subprocess: record the prompt, run the next pass, succeed.

        Invocation n runs ``passes[n]``; an invocation no pass was scripted
        for fails the row.
        """
        async def stand_in_agent(**kwargs: Any) -> AgentResult:
            assert len(prompts) < len(passes), (
                f'the stand-in agent was invoked {len(prompts) + 1} times; '
                f'{len(passes)} pass(es) were scripted'
            )
            actions = passes[len(prompts)]
            prompts.append(kwargs['prompt'])
            for action in actions:
                action(self)
            return AgentResult(
                success=True, output='done', cost_usd=0.5, duration_ms=1_000, turns=3,
            )

        with (
            patch('orchestrator.workflow.invoke_with_cap_retry', side_effect=stand_in_agent),
            memory_transport(self._refused_recall),
        ):
            yield

    def _stored_task(self) -> dict:
        return {
            'id': TASK_ID, 'title': TITLE, **self._text,
            'status': 'in-progress', 'metadata': self.metadata(),
        }

    def _workflow(self, description: str, details: str | None) -> TaskWorkflow:
        """A fresh dispatch, reading this task text and the stored metadata."""
        self._text = {'description': description, 'details': details}
        task = self._stored_task()
        scheduler = MagicMock()
        scheduler.set_task_status = AsyncMock()
        wire_metadata_backend(scheduler, self._metadata, seed=task['metadata'], grants=True)
        scheduler.get_task = AsyncMock(side_effect=lambda _task_id: self._stored_task())
        workflow = TaskWorkflow(
            assignment=TaskAssignment(task_id=TASK_ID, task=task, modules=[]),
            config=self.config,
            git_ops=self.git_ops,
            scheduler=scheduler,
            briefing=self.briefing,
            mcp=FakeMcp(),
            event_store=self.event_store,
        )
        workflow.worktree = self.worktree
        self._open_artifacts(workflow)
        return workflow

    def _open_artifacts(self, workflow: TaskWorkflow) -> None:
        """The artifact half of ``TaskWorkflow._setup_worktree_and_artifacts``."""
        artifacts = TaskArtifacts(self.worktree, *workflow._artifact_roots(self.worktree))
        assert (artifacts.lane_root, artifacts.task_root) == (
            self.artifacts.lane_root, self.artifacts.task_root,
        ), 'the plan tools must open the roots the dispatch resolved'
        workflow._old_plan_base = artifacts.read_base_commit()
        artifacts.init(
            TASK_ID, TITLE, workflow.task.get('description', ''), base_commit=self.fork_point(),
        )
        artifacts.ensure_lane_symlinks()
        workflow.artifacts = artifacts
