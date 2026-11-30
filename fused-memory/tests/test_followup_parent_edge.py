"""A follow-up filed while its spawned_from parent is unfinished is born depending on that parent.

docs/task-authoring.md §3.5. Every scenario files through ``submit_task`` / ``resolve_ticket`` on the
real submit stack and reads the edges back through ``get_task``.
"""

from __future__ import annotations

from typing import Any

import pytest
from _submit_stack import Stack
from _submit_stack import curator_creates as curator_creates
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from _submit_stack import stack as stack
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.task_statuses import ACTIVE, TERMINAL

from fused_memory.middleware.curator_types import PreparedCandidate
from fused_memory.models.reconciliation import EventType

_FILE = 'src/app/a.py'
_NO_SUCH_TASK = '999'


def _followup(parent: object, **extra: Any) -> dict[str, Any]:
    return {
        'source': 'agent-followup',
        'spawn_context': 'agent_followup',
        'spawned_from': parent,
        'files': [_FILE],
        **extra,
    }


async def _parent(stack: Stack, status: str = 'in-progress', *, title: str = 'Ship the retry budget') -> str:
    return await stack.seed(title, {'files': [_FILE]}, status=status)


async def _file(stack: Stack, title: str, metadata: dict[str, Any], *, priority: str = 'medium', **args: Any) -> str:
    return await stack.file_normal(
        title=title, description=f'{title}: one observation.', priority=priority, metadata=metadata, **args,
    )


async def _edges(stack: Stack, task_id: str) -> set[str]:
    return set(await stack.dependencies(task_id))


@pytest.mark.asyncio
@pytest.mark.parametrize('status', sorted(ACTIVE))
async def test_a_followup_of_an_unfinished_parent_is_born_depending_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate], status: str,
) -> None:
    parent = await _parent(stack, status)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
@pytest.mark.parametrize('status', sorted(TERMINAL))
async def test_a_followup_of_a_finished_parent_is_born_with_no_dependencies(
    stack: Stack, curator_creates: list[PreparedCandidate], status: str,
) -> None:
    parent = await _parent(stack, status)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert await _edges(stack, child) == set()


@pytest.mark.asyncio
async def test_a_review_suggestion_of_an_unfinished_parent_depends_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)

    suggestion = await _file(
        stack, 'Reviewer: name the retry budget',
        {'spawn_context': 'review_suggestions', 'spawned_from': parent, 'files': [_FILE]},
    )

    assert await _edges(stack, suggestion) == {parent}


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', [
    pytest.param({'source': 'steward-triage', 'spawn_context': 'steward-triage'}, id='steward-triage'),
    pytest.param({}, id='bare-spawned-from'),
])
async def test_a_filing_that_is_not_a_followup_gets_no_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate], shape: dict[str, Any],
) -> None:
    parent = await _parent(stack)

    filed = await _file(stack, 'Redo the retry budget', {**shape, 'spawned_from': parent, 'files': [_FILE]})

    assert await _edges(stack, filed) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize('spawned_from', [_NO_SUCH_TASK, 'not-a-task'])
async def test_a_followup_whose_parent_names_no_task_is_created_with_no_dependencies(
    stack: Stack, curator_creates: list[PreparedCandidate], spawned_from: str,
) -> None:
    await _parent(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(spawned_from))

    assert await _edges(stack, child) == set()


@pytest.mark.asyncio
async def test_an_integer_spawned_from_gets_the_same_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(int(parent)))

    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
async def test_a_caller_edge_on_the_parent_is_kept_as_the_one_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent), dependencies=parent)

    assert await stack.dependencies(child) == [parent]


@pytest.mark.asyncio
async def test_a_caller_edge_on_another_task_is_kept_beside_the_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)
    other = await _parent(stack, 'pending', title='Name the cache key')

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent), dependencies=other)

    assert await _edges(stack, child) == {other, parent}


@pytest.mark.asyncio
async def test_a_low_followup_of_an_unfinished_parent_is_born_held_and_waiting_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent), priority='low')

    [holder] = await stack.holder_ids()
    assert await _edges(stack, child) == {parent, holder}
    assert FOLLOWUP_HOLD_METADATA_KEY in await stack.metadata(child)


@pytest.mark.asyncio
async def test_a_parent_edge_between_two_held_followups_promotes_neither(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    held_parent = await _file(stack, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK), priority='low')

    child = await _file(stack, 'The tenant leaks into the log', _followup(held_parent), priority='low')

    [holder] = await stack.holder_ids()
    assert await _edges(stack, child) == {held_parent, holder}
    assert await stack.dependencies(held_parent) == [holder]
    assert await stack.events(EventType.followup_promoted) == []


@pytest.mark.asyncio
async def test_a_medium_followup_of_a_held_parent_promotes_it_by_dependent(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    held_parent = await _file(stack, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK), priority='low')
    [holder] = await stack.holder_ids()

    child = await _file(stack, 'The tenant leaks into the log', _followup(held_parent))

    assert holder not in await stack.dependencies(held_parent)
    promotion = (await stack.metadata(held_parent))[FOLLOWUP_HOLD_METADATA_KEY]['promoted']
    assert (promotion['by'], promotion['ref']) == ('dependent', child), promotion
    assert await _edges(stack, child) == {held_parent}


async def _file_planned(stack: Stack, title: str, metadata: dict[str, Any]) -> str:
    return await stack.file_planned(
        title=title, description=f'{title}: a planning-mode follow-up.', priority='medium', metadata=metadata,
    )


@pytest.mark.asyncio
async def test_a_planned_followup_of_an_unfinished_parent_depends_on_it_before_and_after_commit(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack)

    child = await _file_planned(stack, 'PRD leaf: name the retry budget', _followup(parent))

    assert (await stack.row(child))['status'] == 'deferred'
    assert await _edges(stack, child) == {parent}
    committed = await stack.call('set_task_status', id=child, status='pending')
    assert 'error' not in committed, committed
    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
async def test_a_planned_followup_of_a_done_parent_is_born_with_no_dependencies(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _parent(stack, 'done')

    child = await _file_planned(stack, 'PRD leaf: name the retry budget', _followup(parent))

    assert await _edges(stack, child) == set()
