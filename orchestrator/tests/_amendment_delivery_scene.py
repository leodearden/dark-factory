"""The amendment-delivery scene: one real task worktree, dispatched again and again.

Shared by ``test_amendment_delivery_boundary.py`` (task 4037, η), which runs
``plans/task-amendment-delivery-prd.md`` §10 rows 1–12 as dispatch chains.

The scene holds what outlives a dispatch: a real repo and task worktree, a real
GitOps, real TaskArtifacts, a real EventStore and a merge-faithful metadata
store. Each ``dispatch`` builds a FRESH TaskWorkflow over them, as production
does, and fakes only the agent subprocess: ``invoke_with_cap_retry`` is
replaced by a stand-in that records the prompt it was handed and runs scripted
actions through the real plan tools. The real ``_invoke`` and the real
BriefingAssembler stay in the path, so a row reads the prompt the agent got.

Every reach into workflow internals lives in this module, so the test file
reads as postconditions only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from _briefing_helpers import memory_transport
from _git_fixtures import RepoSeed, seed_repo
from _merged_in_branch import git
from _workflow_helpers import (
    FakeMcp,
    FakeMetadataBackend,
    _config,
    _make_git_ops,
    wire_metadata_backend,
)
from shared.cli_invoke import AgentResult

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.artifacts import TaskArtifacts
from orchestrator.event_store import EventStore, EventType
from orchestrator.mcp.plan_tools import _add_plan_step, _confirm_plan, _create_plan
from orchestrator.scheduler import TaskAssignment
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome

TASK_ID = '4037'
TITLE = 'Greet the caller'
PLAN_FILE = 'greeter/greet.py'
UNRELATED_FILE = 'elsewhere/notes.txt'

_SEED = RepoSeed(
    files=(
        ('.gitignore', '.task/\n'),
        (PLAN_FILE, 'def greet(name):\n    return name\n'),
        (UNRELATED_FILE, 'notes\n'),
    ),
    message='base',
)

ArchitectAction = Callable[[TaskArtifacts], object]


def _ok(envelope: Mapping[str, Any]) -> None:
    assert envelope.get('status') == 'ok', envelope


def create_plan(files: Sequence[str] = (PLAN_FILE,)) -> ArchitectAction:
    """``create_plan`` over whatever plan exists, as the architect's MCP call makes it."""
    return lambda artifacts: _ok(
        _create_plan(artifacts, TASK_ID, TITLE, 'analysis', list(files)),
    )


def add_step(step_id: str, step_type: str, description: str | None = None) -> ArchitectAction:
    return lambda artifacts: _ok(
        _add_plan_step(artifacts, step_id, step_type, description or f'{step_id} {step_type}'),
    )


def confirm() -> ArchitectAction:
    return lambda artifacts: _ok(_confirm_plan(artifacts))


@dataclass(frozen=True)
class Dispatch:
    outcome: WorkflowOutcome
    prompts: list[str] = field(default_factory=list)


class AmendmentScene:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = seed_repo(tmp_path / 'repo', _SEED)
        self.worktree = tmp_path / 'wt'
        git(self.repo, 'worktree', 'add', '-q', '-b', f'task/{TASK_ID}', str(self.worktree))
        self.git_ops = _make_git_ops(self.repo)
        self.config = _config(
            self.repo, revalidation_skip_enabled=True, plan_text_fp_gate_enabled=True,
        )
        self.artifacts = TaskArtifacts(self.worktree)
        self.artifacts.init(TASK_ID, TITLE, '', base_commit=self.main_sha())
        self.event_store = EventStore(tmp_path / 'runs.db', run_id='amendment-delivery')
        self._metadata = FakeMetadataBackend()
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

    def plan(self) -> dict:
        return self.artifacts.read_plan()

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

    async def dispatch(
        self,
        description: str,
        details: str | None = None,
        architect: Sequence[ArchitectAction] = (),
    ) -> Dispatch:
        """One PLAN phase of a fresh dispatch at this task text; the architect runs *architect*."""
        workflow = self._workflow(description, details)
        prompts: list[str] = []

        async def stand_in_agent(**kwargs: Any) -> AgentResult:
            assert not prompts, 'the scripted architect was invoked a second time'
            prompts.append(kwargs['prompt'])
            for action in architect:
                action(self.artifacts)
            return AgentResult(
                success=True, output='done', cost_usd=0.5, duration_ms=1_000, turns=3,
            )

        with (
            patch('orchestrator.workflow.invoke_with_cap_retry', side_effect=stand_in_agent),
            memory_transport(self._refused_recall),
        ):
            outcome = await workflow._plan()
        return Dispatch(outcome=outcome, prompts=prompts)

    def _workflow(self, description: str, details: str | None) -> TaskWorkflow:
        metadata = self.metadata()
        task = {
            'id': TASK_ID, 'title': TITLE, 'description': description, 'details': details,
            'status': 'in-progress', 'metadata': metadata,
        }
        scheduler = MagicMock()
        scheduler.set_task_status = AsyncMock()
        wire_metadata_backend(scheduler, self._metadata, seed=metadata, grants=True)
        workflow = TaskWorkflow(
            assignment=TaskAssignment(task_id=TASK_ID, task=task, modules=[]),
            config=self.config,
            git_ops=self.git_ops,
            scheduler=scheduler,
            briefing=self.briefing,
            mcp=FakeMcp(),  # type: ignore[arg-type]
            event_store=self.event_store,
        )
        workflow.worktree = self.worktree
        workflow.artifacts = self.artifacts
        workflow._old_plan_base = self.artifacts.read_base_commit()
        return workflow
