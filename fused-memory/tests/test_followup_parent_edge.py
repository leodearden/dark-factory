"""A follow-up filed while its spawned_from parent is unfinished is born depending on that parent.

docs/task-authoring.md §3.5. Every scenario files through ``submit_task`` / ``resolve_ticket`` on the
real submit stack and reads the edges back through ``get_task``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

import pytest
from _submit_stack import CuratorScript, Stack, TwoProjects
from _submit_stack import curator_creates as curator_creates
from _submit_stack import curator_script as curator_script
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from _submit_stack import stack as stack
from _submit_stack import two_projects as two_projects
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.task_statuses import ACTIVE, TERMINAL

from fused_memory.backends.task_backend_errors import TASKMASTER_UNAVAILABLE, TaskmasterError
from fused_memory.backends.task_backend_types import UpdateTaskResult
from fused_memory.middleware.curator_types import CuratorDecision, PreparedCandidate, RewrittenTask
from fused_memory.models.reconciliation import EventType
from fused_memory.models.scope import resolve_project_id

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


async def _seed_task(stack: Stack, status: str = 'in-progress', *, title: str = 'Ship the retry budget') -> str:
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
    parent = await _seed_task(stack, status)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
@pytest.mark.parametrize('status', sorted(TERMINAL))
async def test_a_followup_of_a_finished_parent_is_born_with_no_dependencies(
    stack: Stack, curator_creates: list[PreparedCandidate], status: str,
) -> None:
    parent = await _seed_task(stack, status)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert await _edges(stack, child) == set()


@pytest.mark.asyncio
async def test_a_review_suggestion_of_an_unfinished_parent_depends_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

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
    parent = await _seed_task(stack)

    filed = await _file(stack, 'Redo the retry budget', {**shape, 'spawned_from': parent, 'files': [_FILE]})

    assert await _edges(stack, filed) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize('spawned_from', [_NO_SUCH_TASK, 'not-a-task'])
async def test_a_followup_whose_parent_names_no_task_is_created_with_no_dependencies(
    stack: Stack, curator_creates: list[PreparedCandidate], spawned_from: str,
) -> None:
    await _seed_task(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(spawned_from))

    assert await _edges(stack, child) == set()


@pytest.mark.asyncio
async def test_an_integer_spawned_from_gets_the_same_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(int(parent)))

    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
async def test_a_caller_edge_on_the_parent_is_kept_as_the_one_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent), dependencies=parent)

    assert await stack.dependencies(child) == [parent]


@pytest.mark.asyncio
async def test_a_caller_edge_on_another_task_is_kept_beside_the_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)
    other = await _seed_task(stack, 'pending', title='Name the cache key')

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent), dependencies=other)

    assert await _edges(stack, child) == {other, parent}


@pytest.mark.asyncio
async def test_a_low_followup_of_an_unfinished_parent_is_born_held_and_waiting_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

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


@pytest.mark.asyncio
async def test_a_followup_whose_spawned_from_names_the_followup_holder_gets_no_edge_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    await _file(stack, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK), priority='low')
    [holder] = await stack.holder_ids()

    child = await _file(stack, 'The tenant leaks into the log', _followup(holder))

    assert await _edges(stack, child) == set()


@pytest.mark.asyncio
async def test_a_followup_filed_from_another_project_gets_no_edge_on_a_same_numbered_task(
    two_projects: TwoProjects, curator_creates: list[PreparedCandidate],
) -> None:
    target = two_projects.other
    colliding = await _seed_task(target)

    child = await _file(
        target, 'The retry loop swallows the timeout',
        _followup(colliding, filed_from_project=resolve_project_id(two_projects.home.root)),
    )

    assert await _edges(target, child) == set()


@pytest.mark.asyncio
async def test_a_followup_filed_from_another_project_neither_waits_on_nor_promotes_a_held_task_with_the_parents_id(
    two_projects: TwoProjects, curator_creates: list[PreparedCandidate],
) -> None:
    target = two_projects.other
    held = await _file(target, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK), priority='low')
    [holder] = await target.holder_ids()

    child = await _file(
        target, 'The tenant leaks into the log',
        _followup(held, filed_from_project=resolve_project_id(two_projects.home.root)),
    )

    assert await _edges(target, child) == set()
    assert await target.dependencies(held) == [holder]
    assert await target.events(EventType.followup_promoted) == []


@pytest.mark.asyncio
async def test_a_followup_filed_from_another_project_logs_the_skip_naming_both_projects(
    two_projects: TwoProjects, curator_creates: list[PreparedCandidate], caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    target = two_projects.other
    stamp = resolve_project_id(two_projects.home.root)
    colliding = await _seed_task(target)

    await _file(target, 'The retry loop swallows the timeout', _followup(colliding, filed_from_project=stamp))

    here = resolve_project_id(target.root)
    assert any(
        record.levelno == logging.INFO and _names_all(record.getMessage(), 'filed_from_project', stamp, here)
        for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


def _names_all(message: str, *words: str) -> bool:
    return all(re.search(rf'\b{re.escape(word)}\b', message) for word in words)


@pytest.mark.asyncio
@pytest.mark.parametrize('stamp_for', [
    pytest.param(resolve_project_id, id='own-project'),
    pytest.param(lambda root: resolve_project_id(root).upper(), id='own-project-unnormalised'),
])
async def test_a_followup_stamped_with_its_own_project_keeps_the_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate], stamp_for: Callable[[str], str],
) -> None:
    parent = await _seed_task(stack)

    child = await _file(
        stack, 'The retry loop swallows the timeout', _followup(parent, filed_from_project=stamp_for(stack.root)),
    )

    assert await _edges(stack, child) == {parent}


@pytest.mark.asyncio
@pytest.mark.parametrize('stamp', [pytest.param('', id='blank'), pytest.param(7, id='not-a-string')])
async def test_a_followup_whose_stamp_names_no_project_keeps_the_parent_edge(
    stack: Stack, curator_creates: list[PreparedCandidate], stamp: object,
) -> None:
    parent = await _seed_task(stack)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent, filed_from_project=stamp))

    assert await _edges(stack, child) == {parent}


async def _file_planned(stack: Stack, title: str, metadata: dict[str, Any]) -> str:
    return await stack.file_planned(
        title=title, description=f'{title}: a planning-mode follow-up.', priority='medium', metadata=metadata,
    )


@pytest.mark.asyncio
async def test_a_planned_followup_of_an_unfinished_parent_depends_on_it_before_and_after_commit(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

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
    parent = await _seed_task(stack, 'done')

    child = await _file_planned(stack, 'PRD leaf: name the retry budget', _followup(parent))

    assert await _edges(stack, child) == set()


def _fail_reads_of(stack: Stack, monkeypatch: pytest.MonkeyPatch, task_id: str) -> None:
    """Every read of *task_id* fails with a backend outage; every other read answers as before."""
    read = stack.backend.get_task

    async def _outage_for_task(requested: str, project_root: str, tag: str | None = None) -> dict:
        if str(requested) == task_id:
            raise TaskmasterError(TASKMASTER_UNAVAILABLE, f'store unreachable reading task {task_id}')
        return await read(requested, project_root, tag)

    monkeypatch.setattr(stack.backend, 'get_task', _outage_for_task)


@pytest.mark.asyncio
async def test_a_failed_parent_read_fails_the_ticket_and_creates_no_task(
    stack: Stack, curator_creates: list[PreparedCandidate], monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = await _seed_task(stack)
    count_before = await stack.task_count()
    _fail_reads_of(stack, monkeypatch, parent)

    _ticket, resolved = await stack.submit(
        title='The retry loop swallows the timeout', description='One observation.',
        priority='medium', metadata=_followup(parent),
    )

    assert resolved.get('status') == 'failed', resolved
    assert await stack.task_count() == count_before


@pytest.mark.asyncio
async def test_a_failed_parent_read_fails_a_planned_followup_with_an_error_answer(
    stack: Stack, curator_creates: list[PreparedCandidate], monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = await _seed_task(stack)
    count_before = await stack.task_count()
    _fail_reads_of(stack, monkeypatch, parent)

    answer = await stack.call(
        'submit_task', planning_mode=True, title='PRD leaf: name the retry budget',
        description='A planning-mode follow-up.', priority='medium', metadata=_followup(parent),
    )

    assert answer.get('error_type') == 'TaskmasterError', answer
    assert parent in answer['error'], answer
    assert await stack.task_count() == count_before


_FOLLOWUPS_KEY = 'x_followups'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', sorted(ACTIVE | TERMINAL))
async def test_a_followup_is_recorded_on_its_parent_whatever_the_parents_status(
    stack: Stack, curator_creates: list[PreparedCandidate], status: str,
) -> None:
    parent = await _seed_task(stack, status)

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert (await stack.metadata(parent))[_FOLLOWUPS_KEY] == [child]


@pytest.mark.asyncio
async def test_two_followups_are_recorded_on_their_parent_in_filing_order(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

    first = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))
    second = await _file(stack, 'The tenant leaks into the log', _followup(parent))

    assert (await stack.metadata(parent))[_FOLLOWUPS_KEY] == [first, second]


@pytest.mark.asyncio
async def test_a_planned_followup_is_recorded_on_its_parent(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await _seed_task(stack)

    child = await _file_planned(stack, 'PRD leaf: name the retry budget', _followup(parent))

    assert (await stack.metadata(parent))[_FOLLOWUPS_KEY] == [child]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', [
    pytest.param({'source': 'steward-triage', 'spawn_context': 'steward-triage'}, id='steward-triage'),
    pytest.param({}, id='bare-spawned-from'),
])
async def test_a_filing_that_is_not_a_followup_is_not_recorded_on_the_task_it_names(
    stack: Stack, curator_creates: list[PreparedCandidate], shape: dict[str, Any],
) -> None:
    parent = await _seed_task(stack)

    await _file(stack, 'Redo the retry budget', {**shape, 'spawned_from': parent, 'files': [_FILE]})

    assert _FOLLOWUPS_KEY not in await stack.metadata(parent)


@pytest.mark.asyncio
async def test_a_followup_filed_from_another_project_is_not_recorded_on_a_same_numbered_task(
    two_projects: TwoProjects, curator_creates: list[PreparedCandidate],
) -> None:
    target = two_projects.other
    colliding = await _seed_task(target)

    await _file(
        target, 'The retry loop swallows the timeout',
        _followup(colliding, filed_from_project=resolve_project_id(two_projects.home.root)),
    )

    assert _FOLLOWUPS_KEY not in await target.metadata(colliding)


@pytest.mark.asyncio
async def test_a_followup_whose_spawned_from_names_the_followup_holder_is_not_recorded_on_it(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    await _file(stack, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK), priority='low')
    [holder] = await stack.holder_ids()

    await _file(stack, 'The tenant leaks into the log', _followup(holder))

    assert _FOLLOWUPS_KEY not in await stack.metadata(holder)


@pytest.mark.asyncio
async def test_a_followup_the_curator_combines_into_an_existing_task_is_not_recorded_on_its_parent(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    parent = await _seed_task(stack, 'done')
    target_title = 'Harden the retry loop'
    target = await _seed_task(stack, 'pending', title=target_title)
    curator_script.decisions.append(CuratorDecision(
        action='combine', target_id=target, target_fingerprint=target_title,
        rewritten_task=RewrittenTask(
            title=target_title, description='Fold the retry follow-ups into one task.',
            details='- retry timeout', files_to_modify=[_FILE], priority='medium',
        ),
        justification='the same retry loop',
    ))

    _ticket, resolved = await stack.submit(
        title='The retry loop swallows the timeout', description='One observation.',
        priority='medium', metadata=_followup(parent),
    )

    assert {key: resolved.get(key) for key in ('status', 'task_id')} == {'status': 'combined', 'task_id': target}
    assert _FOLLOWUPS_KEY not in await stack.metadata(parent)


@pytest.mark.asyncio
async def test_a_followup_that_collides_on_an_existing_candidate_key_is_not_recorded_on_its_parent(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    first_parent = await _seed_task(stack, 'done')
    second_parent = await _seed_task(stack, 'done', title='Ship the tenant scoping')
    first = await _file(stack, 'The retry loop swallows the timeout', _followup(first_parent))

    _ticket, resolved = await stack.submit(
        title='The retry loop swallows the timeout', description='The same observation, again.',
        priority='medium', metadata=_followup(second_parent),
    )

    assert {key: resolved.get(key) for key in ('status', 'task_id')} == {'status': 'combined', 'task_id': first}
    assert _FOLLOWUPS_KEY not in await stack.metadata(second_parent)


@pytest.mark.asyncio
async def test_a_followup_whose_parent_names_no_task_is_still_created(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    bystander = await _seed_task(stack)

    await _file(stack, 'The retry loop swallows the timeout', _followup(_NO_SUCH_TASK))

    assert _FOLLOWUPS_KEY not in await stack.metadata(bystander)


def _fail_updates_of(stack: Stack, monkeypatch: pytest.MonkeyPatch, task_id: str) -> None:
    """Every update of *task_id* fails with a backend outage; every other update runs as before."""
    update = stack.backend.update_task

    async def _outage_for_task(requested: str, project_root: str, *args: Any, **kwargs: Any) -> UpdateTaskResult:
        if str(requested) == task_id:
            raise TaskmasterError(TASKMASTER_UNAVAILABLE, f'store unreachable updating task {task_id}')
        return await update(requested, project_root, *args, **kwargs)

    monkeypatch.setattr(stack.backend, 'update_task', _outage_for_task)


@pytest.mark.asyncio
async def test_a_failed_parent_pointer_write_still_creates_the_followup_and_warns(
    stack: Stack, curator_creates: list[PreparedCandidate], monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    parent = await _seed_task(stack)
    _fail_updates_of(stack, monkeypatch, parent)
    caplog.set_level(logging.WARNING)

    _ticket, resolved = await stack.submit(
        title='The retry loop swallows the timeout', description='One observation.',
        priority='medium', metadata=_followup(parent),
    )

    assert resolved.get('status') == 'created', resolved
    child = str(resolved['task_id'])
    assert any(
        record.levelno == logging.WARNING and _names_all(record.getMessage(), _FOLLOWUPS_KEY, parent, child)
        for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


@pytest.mark.asyncio
async def test_a_parent_whose_followups_value_is_not_a_list_ends_with_the_child(
    stack: Stack, curator_creates: list[PreparedCandidate],
) -> None:
    parent = await stack.seed('Ship the retry budget', {'files': [_FILE], _FOLLOWUPS_KEY: 'not-a-list'})

    child = await _file(stack, 'The retry loop swallows the timeout', _followup(parent))

    assert (await stack.metadata(parent))[_FOLLOWUPS_KEY] == [child]
