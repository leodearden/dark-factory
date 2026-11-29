"""The repromote sweep: promotions whose trigger's write landed without them, re-driven from the store (task 11541).

A lost trigger is simulated by writing straight to the store, past the interceptor, so the state a
promotion was owed for is there and the promotion is not. The sweep runs through the interceptor's
public ``repromote_followup_holds`` and results are read back through ``get_task`` and the
journaled events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from _submit_stack import Stack, TwoProjects
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from _submit_stack import stack as stack
from _submit_stack import two_projects as two_projects
from pydantic import ValidationError
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.project_layout import escalation_queue_dir

from fused_memory.config.schema import FollowupHoldConfig, FusedMemoryConfig
from fused_memory.middleware import followup_promotion_escalation
from fused_memory.middleware.followup_hold import (
    FollowupHolders,
    hold_at_create,
    run_repromote_sweep_loop,
)
from fused_memory.models.reconciliation import EventType
from fused_memory.server import main as server_main

_FOLLOWUP = {'source': 'agent-followup', 'spawn_context': 'agent_followup', 'spawned_from': '101'}
_SET_MEMBER = {
    'source': 'review-all', 'x_finding_key': ['fk-1'], 'finding_set_hold': {'ruling': 'Leo 2026-11-12 on fk-1'},
}
_HELD_AT = '2026-11-19T00:00:00+00:00'


async def _unannounced(project_root: str, holder_id: int) -> None:
    return None


@dataclass(frozen=True)
class _Project:
    """One project's store, seeded past the interceptor."""

    stack: Stack
    holder: int

    async def held(
        self, title: str, *, metadata: Mapping[str, Any] = _FOLLOWUP, dependencies: Sequence[int] = (),
    ) -> int:
        kwargs, held_metadata = hold_at_create(
            {'title': title, 'description': f'{title}: one observation.', 'priority': 'low',
             'dependencies': ','.join(str(dependency) for dependency in dependencies)},
            metadata, self.holder, held_at=_HELD_AT,
        )
        return await self._add(metadata=held_metadata, **kwargs)

    async def plain(
        self, title: str, *, status: str = 'pending', dependencies: Sequence[int] = (),
        external_deps: Sequence[str] = (),
    ) -> int:
        metadata: dict[str, Any] = {'files': ['src/app/a.py']}
        if external_deps:
            metadata['external_deps'] = list(external_deps)
        return await self._add(
            title=title, description=f'{title}: one task.', priority='medium', status=status,
            dependencies=','.join(str(dependency) for dependency in dependencies), metadata=metadata,
        )

    async def _add(self, *, metadata: Mapping[str, Any], **fields: Any) -> int:
        created = await self.stack.backend.add_task(
            project_root=self.stack.root, metadata=json.dumps(metadata), **fields,
        )
        return int(created['id'])

    async def sweep(self, *known_roots: str) -> tuple[int, ...]:
        return await self.stack.interceptor.repromote_followup_holds(
            self.stack.root, known_roots=[self.stack.root, *known_roots],
        )

    async def is_held(self, task_id: int) -> bool:
        row = await self.stack.backend.get_task(str(task_id), self.stack.root)
        return str(self.holder) in [str(dependency) for dependency in row.get('dependencies') or []]

    async def promotion(self, task_id: int) -> dict[str, Any] | None:
        row = await self.stack.backend.get_task(str(task_id), self.stack.root)
        return row['metadata'][FOLLOWUP_HOLD_METADATA_KEY].get('promoted')

    async def assert_promoted(self, task_id: int, *, by: str, ref: str) -> None:
        assert not await self.is_held(task_id), task_id
        promotion = await self.promotion(task_id)
        assert promotion is not None, task_id
        assert (promotion['by'], promotion['ref']) == (by, ref), promotion

    async def assert_held(self, task_id: int) -> None:
        assert await self.is_held(task_id), task_id
        assert await self.promotion(task_id) is None, task_id

    async def events(self, event_type: EventType) -> list[dict[str, Any]]:
        return await self.stack.events(event_type)

    def pending_escalations(self) -> list[Any]:
        from escalation.queue import EscalationQueue  # type: ignore[import-untyped]

        queue = EscalationQueue(escalation_queue_dir(self.stack.root))
        return queue.get_by_task(followup_promotion_escalation.ANCHOR_TASK_ID, status='pending')


async def _project(stack: Stack) -> _Project:
    holder = await FollowupHolders(on_minted=_unannounced).ensure_holder(stack.backend, stack.root)
    return _Project(stack=stack, holder=holder)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['pending', 'in-progress', 'blocked'])
async def test_a_waiting_local_dependent_of_a_held_task_promotes_it(stack: Stack, status: str) -> None:
    project = await _project(stack)
    held = await project.held('The retry loop swallows the timeout')
    dependent = await project.plain('Ship the retry budget', status=status, dependencies=[held])

    assert await project.sweep() == (held,)

    await project.assert_promoted(held, by='dependent', ref=str(dependent))
    assert await project.events(EventType.followup_promoted) == [
        {'task_id': str(held), 'by': 'dependent', 'ref': str(dependent)},
    ]


@pytest.mark.asyncio
async def test_a_waiting_task_in_another_project_naming_a_held_task_promotes_it(two_projects: TwoProjects) -> None:
    home = await _project(two_projects.home)
    held = await home.held('The retry loop swallows the timeout')
    other = _Project(stack=two_projects.other, holder=home.holder)
    dependent = await other.plain('Ship the retry budget', external_deps=[f'proj:{held}'])

    assert await home.sweep(two_projects.other.root) == (held,)

    await home.assert_promoted(held, by='dependent', ref=f'other:{dependent}')


@pytest.mark.asyncio
async def test_a_held_task_carrying_a_citation_is_promoted_by_it(stack: Stack) -> None:
    project = await _project(stack)
    held = await project.held('The retry loop swallows the timeout', metadata={**_FOLLOWUP, 'x_finding_key': ['fk-1']})

    assert await project.sweep() == (held,)

    await project.assert_promoted(held, by='citation', ref='fk-1')


@pytest.mark.asyncio
async def test_a_held_finding_set_member_is_not_promoted_nor_deferred_again(stack: Stack) -> None:
    project = await _project(stack)
    member = await project.held('Finding fk-1: the cache key ignores the tenant', metadata=_SET_MEMBER)

    assert await project.sweep() == ()

    await project.assert_held(member)
    assert await project.events(EventType.followup_promotion_deferred) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('dependent_kind', ['held', 'deferred'])
async def test_a_dependent_that_does_not_wait_promotes_nothing(stack: Stack, dependent_kind: str) -> None:
    project = await _project(stack)
    held = await project.held('The retry loop swallows the timeout')
    if dependent_kind == 'held':
        await project.held('The tenant leaks into the log', dependencies=[held])
    else:
        await project.plain('Ship the retry budget', status='deferred', dependencies=[held])

    assert await project.sweep() == ()

    await project.assert_held(held)


@pytest.mark.asyncio
async def test_a_project_with_no_held_task_promotes_nothing(stack: Stack) -> None:
    project = await _project(stack)
    await project.plain('Ship the retry budget')

    assert await project.sweep() == ()


@pytest.mark.asyncio
async def test_a_second_sweep_promotes_nothing_and_journals_nothing(stack: Stack) -> None:
    project = await _project(stack)
    held = await project.held('The retry loop swallows the timeout')
    await project.plain('Ship the retry budget', dependencies=[held])
    assert await project.sweep() == (held,)
    journaled = await project.events(EventType.followup_promoted)

    assert await project.sweep() == ()

    assert await project.events(EventType.followup_promoted) == journaled


@pytest.mark.asyncio
async def test_a_failed_read_promotes_nothing_and_escalates(
    two_projects: TwoProjects, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = await _project(two_projects.home)
    held = await home.held('The retry loop swallows the timeout')
    await home.plain('Ship the retry budget', dependencies=[held])
    backend = two_projects.home.backend
    read = backend.get_tasks
    unreadable = two_projects.other.root

    async def get_tasks(project_root: str, *args: Any, **kwargs: Any) -> Any:
        if project_root == unreadable:
            raise RuntimeError('other project store locked')
        return await read(project_root, *args, **kwargs)

    monkeypatch.setattr(backend, 'get_tasks', get_tasks)

    assert await home.sweep(unreadable) == ()

    await home.assert_held(held)
    [escalation] = home.pending_escalations()
    assert 'stage=repromote_sweep' in escalation.detail


# -- the loop, its config and its start --------------------------------------------------------------


class _OnePass:
    """An injected sleep that records its interval and ends the loop, so no wall clock runs."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_the_loop_sweeps_every_root_in_order_then_sleeps_the_interval() -> None:
    swept: list[str] = []

    async def sweep(root: str) -> tuple[int, ...]:
        swept.append(root)
        return ()

    sleep = _OnePass()
    with pytest.raises(asyncio.CancelledError):
        await run_repromote_sweep_loop(sweep, ['/a', '/b', '/c'], interval_secs=42.0, sleep=sleep)

    assert swept == ['/a', '/b', '/c']
    assert sleep.slept == [42.0]


@pytest.mark.asyncio
async def test_a_failing_sweep_is_logged_and_the_other_roots_are_still_swept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    swept: list[str] = []

    async def sweep(root: str) -> tuple[int, ...]:
        swept.append(root)
        if root == '/b':
            raise RuntimeError('store unreadable under /b')
        return ()

    caplog.set_level(logging.ERROR, logger='fused_memory.middleware.followup_hold')
    with pytest.raises(asyncio.CancelledError):
        await run_repromote_sweep_loop(sweep, ['/a', '/b', '/c'], interval_secs=1.0, sleep=_OnePass())

    assert swept == ['/a', '/b', '/c']
    assert any('/b' in record.getMessage() for record in caplog.records if record.levelno == logging.ERROR)


def test_the_sweep_is_on_every_fifteen_minutes_by_default() -> None:
    hold = FusedMemoryConfig().followup_hold

    assert (hold.repromote_enabled, hold.repromote_interval_seconds) == (True, 900.0)


def test_the_sweep_interval_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        FollowupHoldConfig(repromote_interval_seconds=0)


class _RecordingRepromoter:
    def __init__(self, expected_calls: int) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.done = asyncio.Event()
        self._expected_calls = expected_calls

    async def repromote_followup_holds(self, project_root: str, *, known_roots: Sequence[str]) -> tuple[int, ...]:
        self.calls.append((project_root, list(known_roots)))
        if len(self.calls) >= self._expected_calls:
            self.done.set()
        return ()


@pytest.mark.asyncio
async def test_a_disabled_sweep_is_not_started() -> None:
    repromoter = _RecordingRepromoter(expected_calls=1)
    config = FusedMemoryConfig.model_validate({'followup_hold': {'repromote_enabled': False}})

    assert server_main.start_followup_repromote_sweep(config, repromoter, ['/a']) is None
    assert repromoter.calls == []


@pytest.mark.asyncio
async def test_the_started_sweep_passes_over_every_real_root(tmp_path: pathlib.Path) -> None:
    for name in ('first', 'last'):
        (tmp_path / name).mkdir()
    real_roots = [str(tmp_path / 'first'), str(tmp_path / 'last')]
    phantom = str(tmp_path / 'phantom')
    repromoter = _RecordingRepromoter(expected_calls=len(real_roots))

    task = server_main.start_followup_repromote_sweep(
        FusedMemoryConfig(), repromoter, [real_roots[0], phantom, real_roots[1]],
    )
    assert task is not None
    try:
        await asyncio.wait_for(repromoter.done.wait(), timeout=30)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert repromoter.calls[:2] == [(root, real_roots) for root in real_roots]
