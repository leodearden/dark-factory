"""Amendment delivery, fused-memory half of the B+H gate (task 4037, η).

``plans/task-amendment-delivery-prd.md`` §10 is the row table. This file owns
rows 13–16; rows 1–12 run in ``orchestrator/tests/test_amendment_delivery_boundary.py``,
because verify is scoped per package.

Every row drives the public MCP tools over a real SQLite store, event buffer,
write journal and ticket store. The plan fingerprint reaches a task exactly as
the orchestrator's ``Scheduler.update_task`` mirror sends it, so the stamp δ
reads is the one α writes. Rows 15 and 16 stage their race inside the curator's
verdict, through the same MCP status and claimant writes a dispatch makes, so
the combine δ would journal is the one ε refuses.
"""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import os
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from _curator_helpers import curator_double
from _task_write_stack import BuildStack, Stack, payload_of
from _task_write_stack import build_stack as build_stack
from shared.task_text_fingerprint import task_text_fingerprint

from fused_memory.middleware.curator_types import CuratorDecision, RewrittenTask

pytestmark = [pytest.mark.asyncio, pytest.mark.medium]

AGENT = 'claude-test'
AUTHORED_AT = '2026-10-01T00:00:00+00:00'
DETAILS = 'Touch only greeter.py.'

ORIGINAL = 'Greet the caller by name.\nKeep the reply under foo words.'
AMENDED = 'Greet the caller by name and title.\nKeep the reply under foo words.'
REFLOWED = 'Greet the caller   by name.  Keep the\nreply under foo words.'
CASE_ONLY = 'Greet the caller by name.\nKeep the reply under Foo words.'


async def mirror_plan_text_fp(stack: Stack, task_id: str, description: str) -> dict[str, Any]:
    """The orchestrator's plan_text_fp mirror, in the wire shape Scheduler.update_task sends."""
    return await stack.call(
        'update_task',
        id=task_id,
        metadata=json.dumps({
            'plan_text_fp': task_text_fingerprint(description, DETAILS),
            'plan_authored_at': AUTHORED_AT,
        }),
        metadata_mode='merge',
    )


async def seed_planned(
    stack: Stack, description: str = ORIGINAL, *, title: str = 'Greet the caller',
) -> str:
    task_id = await stack.seed(title=title, description=description, details=DETAILS)
    mirrored = await mirror_plan_text_fp(stack, task_id, description)
    assert mirrored['updated'] is True, mirrored
    return task_id


async def test_row_13_the_mirror_write_itself_is_not_an_amendment(build_stack: BuildStack) -> None:
    stack = await build_stack()
    task_id = await stack.seed(description=ORIGINAL, details=DETAILS)

    mirrored = await mirror_plan_text_fp(stack, task_id, ORIGINAL)

    assert mirrored['updated'] is True, mirrored
    assert 'amendment_advisory' not in mirrored
    assert await stack.amended_events() == []


@pytest.mark.parametrize(
    'description', [AMENDED, CASE_ONLY], ids=['amended', 'case_only_is_an_amendment'],
)
async def test_row_13_an_amendment_against_the_mirrored_stamp_is_advised_and_journalled(
    build_stack: BuildStack, description: str,
) -> None:
    stack = await build_stack()
    task_id = await seed_planned(stack)

    result = await stack.call('update_task', id=task_id, description=description, agent_id=AGENT)

    assert result['updated_task']['description'] == description
    expected = {
        'task_id': task_id,
        'plan_authored_at': AUTHORED_AT,
        'fields_changed': ['description'],
        'will_replan': True,
        'plan_text_fp_before': task_text_fingerprint(ORIGINAL, DETAILS),
        'task_text_fp_after': task_text_fingerprint(description, DETAILS),
    }
    assert result['amendment_advisory'] == expected
    [event] = await stack.amended_events()
    assert payload_of(event) == {**expected, 'writer_source': 'update_task', 'agent_id': AGENT}


async def test_row_13_a_whitespace_reflow_of_the_mirrored_text_is_not_an_amendment(
    build_stack: BuildStack,
) -> None:
    stack = await build_stack()
    task_id = await seed_planned(stack)

    result = await stack.call('update_task', id=task_id, description=REFLOWED, agent_id=AGENT)

    assert result['updated_task']['description'] == REFLOWED
    assert 'amendment_advisory' not in result
    assert await stack.amended_events() == []


@dataclass(frozen=True)
class Touch:
    call: str
    target: str
    thread: int


class IoTripwire:
    """Records each subprocess spawn and each filesystem path touched, then delegates."""

    _PATH_CALLS = ('stat', 'lstat', 'scandir', 'listdir')

    def __init__(self) -> None:
        self.touches: list[Touch] = []

    def _record(self, call: str, target: object) -> None:
        if isinstance(target, (str, bytes, os.PathLike)):
            target = os.fsdecode(target)
        self.touches.append(Touch(call, str(target), threading.get_ident()))

    def _path_call(self, call: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def traced(*args: Any, **kwargs: Any) -> Any:
            self._record(call, args[0] if args else kwargs.get('path', kwargs.get('file', '.')))
            return real(*args, **kwargs)
        return traced

    def arm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in self._PATH_CALLS:
            monkeypatch.setattr(os, name, self._path_call(f'os.{name}', getattr(os, name)))
        traced_open = self._path_call('open', builtins.open)
        monkeypatch.setattr(builtins, 'open', traced_open)
        monkeypatch.setattr(io, 'open', traced_open)
        tripwire = self

        class TracedPopen(subprocess.Popen[Any]):
            def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:
                tripwire._record('subprocess.Popen', args)
                super().__init__(args, *rest, **kwargs)

        monkeypatch.setattr(subprocess, 'Popen', TracedPopen)

    def spawns(self) -> list[Touch]:
        return [touch for touch in self.touches if touch.call == 'subprocess.Popen']

    def paths_touched(self) -> list[Touch]:
        return [touch for touch in self.touches if touch.call != 'subprocess.Popen']


def plant_trap(path: Path, task_text_fp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'_task_text_fp': task_text_fp}))


def is_trap_read(touch: Touch, trap_dirs: list[Path]) -> bool:
    target = Path(touch.target)
    return target.name == 'plan.json' or any(target.is_relative_to(d) for d in trap_dirs)


def beyond_the_root_walk(touches: list[Touch], root: Path) -> list[Touch]:
    """Every touch of a path other than *root* and its ancestors, which resolving *root* stats."""
    walk = {str(path) for path in (root, *root.parents)}
    return [touch for touch in touches if touch.target not in walk]


LOAD = 32


async def test_row_14_under_load_the_advisory_path_touches_only_the_root_walk_and_spawns_nothing(
    build_stack: BuildStack, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack = await build_stack()
    descriptions = [f'{ORIGINAL} Variant {n}.' for n in range(LOAD)]
    task_ids = [
        await seed_planned(stack, description, title=f'Greet caller {n}')
        for n, description in enumerate(descriptions)
    ]
    root = Path(stack.root)
    trap_dirs = [root / '.worktrees' / '.task-meta', root / '.task']
    plant_trap(root / '.task' / 'plan.json', task_text_fingerprint('the worktree plan', None))
    for task_id in task_ids:
        plant_trap(
            root / '.worktrees' / '.task-meta' / task_id / 'plan.json',
            task_text_fingerprint(f'the task-meta plan of {task_id}', None),
        )
    warm_up = await seed_planned(stack, 'A warm-up task.', title='Warm up')
    await stack.call('update_task', id=warm_up, description='A warmed-up task.', agent_id=AGENT)
    tripwire = IoTripwire()

    with monkeypatch.context() as armed:
        tripwire.arm(armed)
        results = await asyncio.gather(*(
            stack.call(
                'update_task', id=task_id, description=f'{description} Amended.', agent_id=AGENT,
            )
            for task_id, description in zip(task_ids, descriptions, strict=True)
        ))

    stamps = [task_text_fingerprint(description, DETAILS) for description in descriptions]
    assert [result['amendment_advisory']['plan_text_fp_before'] for result in results] == stamps
    assert tripwire.spawns() == []
    assert beyond_the_root_walk(tripwire.paths_touched(), root) == []
    trap_reads = [touch for touch in tripwire.paths_touched() if is_trap_read(touch, trap_dirs)]
    assert trap_reads == []


async def test_row_14_the_tripwire_sees_the_reads_and_spawns_it_guards_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    trap = tmp_path / '.task' / 'plan.json'
    plant_trap(trap, task_text_fingerprint('the worktree plan', None))
    tripwire = IoTripwire()

    with monkeypatch.context() as armed:
        tripwire.arm(armed)
        await asyncio.to_thread(trap.read_text)
        await asyncio.to_thread(trap.exists)
        child = await asyncio.create_subprocess_exec(sys.executable, '-c', 'pass')
        await child.wait()

    assert len(tripwire.spawns()) == 1
    reads = [touch for touch in tripwire.paths_touched() if is_trap_read(touch, [trap.parent])]
    assert {touch.call for touch in reads} >= {'open', 'os.stat'}
    assert beyond_the_root_walk(tripwire.paths_touched(), tmp_path) != []
    assert {touch.thread for touch in reads} != {threading.get_ident()}


_COMBINE_AUDIT_2951 = Path(__file__).parent / 'fixtures' / 'combine_audit_2951.json'


def recorded_combine_2951() -> dict[str, Any]:
    """The live combine-audit record of the combine into task 2951 (PRD §10 row 15)."""
    return json.loads(_COMBINE_AUDIT_2951.read_text())['record']


DISPATCHED_BY = 'orchestrator'
RUN_ID = 'run-4037:sess-1:1'
HEARTBEAT_AT = '2026-12-01T00:00:00+00:00'

StageRace = Callable[[Stack], Awaitable[object]]


def dispatched(task_id: str) -> StageRace:
    """The scheduler's dispatch-time pending -> in-progress write, claimant stamp included."""
    async def dispatch(stack: Stack) -> None:
        result = await stack.call(
            'set_task_status', id=task_id, status='in-progress',
            claimant_run_id=RUN_ID, heartbeat_at=HEARTBEAT_AT, agent_id=DISPATCHED_BY,
        )
        assert 'error' not in result, result
    return dispatch


def claimed(task_id: str) -> StageRace:
    """A claimant stamp on a task whose status is still pending."""
    async def claim(stack: Stack) -> None:
        result = await stack.call(
            'set_task_claimant', id=task_id, claimant_run_id=RUN_ID, heartbeat_at=HEARTBEAT_AT,
        )
        assert 'error' not in result, result
    return claim


def combine_into(target_id: str, *, target_title: str, title: str, description: str,
                 justification: str) -> CuratorDecision:
    return CuratorDecision(
        action='combine',
        target_id=target_id,
        target_fingerprint=target_title,
        rewritten_task=RewrittenTask(
            title=title,
            description=description,
            details=DETAILS,
            files_to_modify=['greeter.py'],
            priority='high',
        ),
        justification=justification,
    )


async def file_candidate(stack: Stack, *, title: str, description: str) -> dict[str, Any]:
    submitted = await stack.call('submit_task', title=title, description=description)
    assert 'ticket' in submitted, submitted
    return await stack.resolve(submitted['ticket'])


async def assert_refused_and_filed_apart(
    stack: Stack, filed: dict[str, Any], *, target_id: str, target_before: dict[str, Any],
    candidate_title: str, refused_reason: str, target_status: str,
) -> None:
    assert filed['status'] == 'created', filed
    assert str(filed['task_id']) != target_id
    candidate = await stack.backend.get_task(str(filed['task_id']), stack.root)
    assert candidate['title'] == candidate_title
    target = await stack.backend.get_task(target_id, stack.root)
    text = ('title', 'description', 'details')
    assert {key: target[key] for key in text} == {key: target_before[key] for key in text}
    assert target['status'] == target_status
    [audit] = stack.combine_audit_records()
    assert (audit['target_id'], audit['refused_reason']) == (target_id, refused_reason)
    assert audit['old']['status'] == target_status
    assert await stack.amended_events() == []


async def test_row_15_a_combine_into_a_target_dispatched_mid_curation_is_refused_2951_replay(
    build_stack: BuildStack,
) -> None:
    recorded = recorded_combine_2951()
    stack = await build_stack(curator=curator_double())
    target_id = await seed_planned(
        stack, recorded['old']['description_truncated'], title=recorded['old']['title'],
    )
    target_before = await stack.backend.get_task(target_id, stack.root)
    assert target_before['status'] == 'pending'
    stack.answer_after(dispatched(target_id), combine_into(
        target_id,
        target_title=recorded['old']['title'],
        title=recorded['new']['title'],
        description=recorded['new']['description_truncated'],
        justification=recorded['justification_truncated'],
    ))

    filed = await file_candidate(
        stack, title=recorded['new']['title'], description=recorded['new']['description_truncated'],
    )

    await assert_refused_and_filed_apart(
        stack, filed, target_id=target_id, target_before=target_before,
        candidate_title=recorded['new']['title'],
        refused_reason='target_not_pending', target_status='in-progress',
    )


async def test_row_16_a_combine_into_a_claimed_pending_target_is_refused(
    build_stack: BuildStack,
) -> None:
    stack = await build_stack(curator=curator_double())
    target_id = await seed_planned(stack)
    target_before = await stack.backend.get_task(target_id, stack.root)
    stack.answer_after(claimed(target_id), combine_into(
        target_id,
        target_title=target_before['title'],
        title='Greet the caller by name and title',
        description=AMENDED,
        justification='duplicate of the planned greeting task, which is pending',
    ))

    filed = await file_candidate(
        stack, title='Greet the caller by name and title', description=AMENDED,
    )

    await assert_refused_and_filed_apart(
        stack, filed, target_id=target_id, target_before=target_before,
        candidate_title='Greet the caller by name and title',
        refused_reason='target_claimed', target_status='pending',
    )
