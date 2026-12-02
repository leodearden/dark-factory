"""The follow-up filing shape gate: plans/follow-up-filing-shape-prd.md §4.4, end to end.

Each ``test_row_<n>_...`` is the §4.4 row it names. Every row drives the public MCP tools on the real
submit stack. The curator double sits at the LLM boundary only (``CuratorLlm``), so every curator
stage behind it runs for real, and what the curator showed the LLM is read from the prompts it sent.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import pytest_asyncio
from _curator_helpers import CuratorLlm, pooled_task_ids
from _submit_stack import Stack, built_stack
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from shared.declared_scope import DECLARED_SCOPE_METADATA_KEY, DeclaredScope
from shared.followup_hold_records import FINDING_SET_HOLD_METADATA_KEY, FOLLOWUP_HOLD_METADATA_KEY
from shared.followup_items import FOLLOWUP_ITEMS_METADATA_KEY, item_key

from fused_memory.config.schema import FusedMemoryConfig
from fused_memory.middleware.curator_types import render_declared_scope
from fused_memory.models.reconciliation import EventType
from fused_memory.models.scope import resolve_project_id
from fused_memory.server.main import backfill_followup_holds_at_startup

_AREA_FILES = ['src/app/a.py', 'src/app/b.py', 'src/app/c.py']
_I1 = {'summary': 'The retry loop swallows the timeout', 'files': ['src/app/a.py']}
_I2 = {'summary': 'The cache key ignores the tenant', 'files': ['src/app/b.py']}
_I3 = {'summary': 'The lock is never released on error', 'files': ['src/app/c.py']}
_BUNDLE_ITEMS = (_I1, _I2, _I3)
_I4 = {'summary': 'The retry budget is read twice per attempt', 'files': ['src/app/a.py']}
_I5 = {'summary': 'The tenant id leaks into the log line', 'files': ['src/app/b.py']}
_I6 = {'summary': 'The lock timeout is hard-coded', 'files': ['src/app/c.py']}
_REWRITE = {
    'title': 'Harden the src/app request path',
    'description': 'The request-path follow-ups as one task.',
    'details': '- retry timeout\n- tenant cache key\n- lock release',
    'files_to_modify': list(_AREA_FILES),
    'priority': 'low',
}

_BATCH_ITEMS = {
    'A': {'summary': 'The retry loop swallows its timeout', 'files': ['src/app/retry.py']},
    'B': {'summary': 'The retry loop never backs off', 'files': ['src/app/retry.py']},
    'C': {'summary': 'The lock leaks on error', 'files': ['src/app/lock.py']},
}
_BATCH_TITLES = {'A': 'Retry loop swallows its timeout', 'B': 'Retry loop never backs off', 'C': 'Lock leaks on error'}


_DEPLOY_DAY_STOCK = 1332
"""The pending low follow-ups df held on deploy day, the population of PRD §2 that rows 14 and 17 name."""
_PRE_DEPLOY_FOLLOWUP = {'source': 'agent-followup', 'spawn_context': 'agent_followup', 'spawned_from': '101'}


class ScenarioOne(NamedTuple):
    parent: str
    bundle: str
    holder: str


@pytest_asyncio.fixture
async def gate(tmp_path: Path) -> AsyncIterator[tuple[Stack, CuratorLlm]]:
    llm = CuratorLlm()
    async with built_stack(tmp_path, invoke=llm.invoke) as stack:
        yield stack, llm


def _followup_bundle(spawned_from: str, *items: dict[str, Any]) -> dict[str, Any]:
    return {
        'source': 'agent-followup',
        'spawn_context': 'agent_followup',
        'spawned_from': spawned_from,
        'files': list(_AREA_FILES),
        FOLLOWUP_ITEMS_METADATA_KEY: list(items),
    }


def _key(item: dict[str, Any], origin: str) -> str:
    return item_key(origin_task=origin, files=item['files'], summary=item['summary'])


def _keys(items: Sequence[dict[str, Any]], origin: str) -> list[str]:
    return [_key(item, origin) for item in items]


def _ok(answer: Any) -> None:
    assert isinstance(answer, dict) and 'error' not in answer, answer


async def _stored_keys(stack: Stack, task_id: str) -> list[str]:
    return [item['key'] for item in (await stack.metadata(task_id))[FOLLOWUP_ITEMS_METADATA_KEY]]


async def _task_ids(stack: Stack) -> set[str]:
    return {str(task['id']) for task in (await stack.call('get_tasks'))['tasks']}


async def _file_parent(stack: Stack) -> str:
    return await stack.file_normal(
        title='Ship the retry budget', description='The parent an implementer works on.',
        priority='medium', metadata={'files': list(_AREA_FILES)},
    )


async def _start(stack: Stack, task_id: str) -> None:
    _ok(await stack.call('set_task_status', id=task_id, status='in-progress'))
    assert (await stack.row(task_id))['status'] == 'in-progress', task_id


async def _land(stack: Stack, task_id: str) -> None:
    """Settle *task_id* done as a landing would: its declared files exist, and the close cites evidence.

    The stack's root is no git checkout, so the evidence is the no-code close, which needs no commit.
    """
    for relpath in (await stack.metadata(task_id)).get('files', []):
        landed = Path(stack.root, relpath)
        landed.parent.mkdir(parents=True, exist_ok=True)
        landed.touch()
    _ok(await stack.call(
        'set_task_status', id=task_id, status='done', done_provenance={
            'kind': 'operational-verified', 'escalation_id': f'esc-{task_id}-1', 'note': 'landed in the gate',
        },
    ))
    assert (await stack.row(task_id))['status'] == 'done', task_id


async def _file_bundle(stack: Stack, parent: str) -> str:
    return await stack.file_normal(
        title='Follow-ups in src/app', description='Three observations in one area.',
        priority='low', metadata=_followup_bundle(parent, *_BUNDLE_ITEMS),
    )


async def _scenario_one(stack: Stack) -> ScenarioOne:
    """§4.4 scenario 1: an in-progress parent's implementer files a bundle of three items in one area."""
    parent = await _file_parent(stack)
    await _start(stack, parent)
    bundle = await _file_bundle(stack, parent)
    [holder] = await stack.holder_ids()
    return ScenarioOne(parent=parent, bundle=bundle, holder=holder)


def _combine_onto(target_id: str, target_title: str) -> dict[str, Any]:
    return {
        'action': 'combine', 'target_id': target_id, 'target_fingerprint': target_title,
        'rewritten_task': dict(_REWRITE), 'justification': 'the same request path',
    }


def _batch_filing(parent: str, name: str) -> dict[str, Any]:
    """A low follow-up of *parent* carrying batch item *name*, its files that item's area."""
    item = _BATCH_ITEMS[name]
    return {
        'title': _BATCH_TITLES[name], 'description': f'Follow-up {name} of {parent}.', 'priority': 'low',
        'metadata': {
            'source': 'agent-followup', 'spawn_context': 'agent_followup', 'spawned_from': parent,
            'files': list(item['files']), FOLLOWUP_ITEMS_METADATA_KEY: [dict(item)],
        },
    }


def _batch_create() -> dict[str, Any]:
    return {'action': 'create', 'justification': 'new work'}


def _batch_drop_onto(index: int) -> dict[str, Any]:
    return {
        'action': 'drop', 'target_id': None, 'batch_target_index': index,
        'justification': f'a duplicate of batch item {index}',
    }


def _batch_combine_onto(index: int, sibling: str) -> dict[str, Any]:
    return {
        'action': 'combine', 'target_id': None, 'batch_target_index': index,
        'target_fingerprint': _BATCH_TITLES[sibling], 'rewritten_task': dict(_REWRITE),
        'justification': f'the same retry loop as batch item {index}',
    }


def _batch_verdict(*decisions: dict[str, Any]) -> dict[str, Any]:
    return {'decisions': [{'candidate_index': index, **decision} for index, decision in enumerate(decisions)]}


def _batch_key(parent: str, name: str) -> str:
    return _key(_BATCH_ITEMS[name], parent)


def _audit_rows() -> list[dict[str, Any]]:
    path = Path(os.environ['DARK_FACTORY_DATA_DIR']) / 'combine_audit.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


async def _started_parent(stack: Stack) -> str:
    parent = await _file_parent(stack)
    await _start(stack, parent)
    return parent


async def _assert_held(stack: Stack, task_id: str, holder: str) -> None:
    assert holder in await stack.dependencies(task_id), task_id
    hold = (await stack.metadata(task_id))[FOLLOWUP_HOLD_METADATA_KEY]
    assert (str(hold['holder']), hold.get('promoted')) == (holder, None), (task_id, hold)


async def _assert_unheld(stack: Stack, task_id: str, holder: str) -> None:
    assert holder not in await stack.dependencies(task_id), task_id
    assert FOLLOWUP_HOLD_METADATA_KEY not in await stack.metadata(task_id), task_id


async def _promoted_by(stack: Stack, task_id: str, holder: str) -> tuple[str, str | None]:
    """The (by, ref) of *task_id*'s promotion, once its holder edge is asserted gone."""
    assert holder not in await stack.dependencies(task_id), task_id
    promotion = (await stack.metadata(task_id))[FOLLOWUP_HOLD_METADATA_KEY].get('promoted')
    assert promotion is not None, task_id
    return promotion['by'], promotion.get('ref')


async def _assert_ready(stack: Stack, task_id: str) -> None:
    """A dispatch candidate: pending, with every dependency satisfied by the scheduler's own predicate."""
    assert (await stack.row(task_id))['status'] == 'pending', task_id
    assert await stack.dependencies_satisfied(task_id), (task_id, await stack.dependencies(task_id))


async def _landed_parent(stack: Stack) -> str:
    parent = await _started_parent(stack)
    await _land(stack, parent)
    return parent


async def _file_held(stack: Stack, parent: str, item: dict[str, Any]) -> str:
    """A low follow-up of *parent* carrying the one *item*, asserted born held."""
    held = await stack.file_normal(
        title=item['summary'], description=f'{item["summary"]}: one observation.', priority='low',
        metadata=_followup_bundle(parent, item),
    )
    [holder] = await stack.holder_ids()
    await _assert_held(stack, held, holder)
    return held


async def _file_medium(stack: Stack, title: str) -> str:
    return await stack.file_normal(
        title=title, description=f'{title}: ordinary work.', priority='medium', metadata={'files': list(_AREA_FILES)},
    )


def _finding_set_member(title: str) -> dict[str, Any]:
    return {
        'title': title, 'description': f'{title}: one member of a finding set.', 'priority': 'low',
        'metadata': {
            'source': 'review-all', 'x_finding_key': ['fk-7b'],
            FINDING_SET_HOLD_METADATA_KEY: {'ruling': 'Leo 2026-12-02 on fk-7b'}, 'files': list(_AREA_FILES),
        },
    }


async def _promoted_events(stack: Stack) -> list[dict[str, Any]]:
    return await stack.events(EventType.followup_promoted)


@pytest.mark.asyncio
async def test_row_1_a_bundle_of_three_items_lands_as_one_held_task(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate

    parent, bundle, holder = await _scenario_one(stack)

    assert await _task_ids(stack) == {parent, bundle, holder}
    metadata = await stack.metadata(bundle)
    assert await _stored_keys(stack, bundle) == _keys(_BUNDLE_ITEMS, parent)
    assert metadata[DECLARED_SCOPE_METADATA_KEY]['basis'] == 'submit'
    assert sorted(await stack.dependencies(bundle)) == sorted([parent, holder])
    assert str(metadata[FOLLOWUP_HOLD_METADATA_KEY]['holder']) == holder
    assert await stack.events(EventType.followup_held) == [{'task_id': bundle, 'holder_id': holder}]


@pytest.mark.asyncio
async def test_row_2_re_filing_one_item_resolves_onto_the_bundle(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent, bundle, _holder = await _scenario_one(stack)
    tasks_before = await stack.task_count()

    _ticket, resolved = await stack.submit(
        title='The retry loop, seen again', description='One observation, re-filed.',
        priority='low', metadata=_followup_bundle(parent, _I2),
    )

    assert {key: resolved.get(key) for key in ('status', 'reason')} == {
        'status': 'combined', 'reason': 'idempotency_hit',
    }, resolved
    assert str(resolved['task_id']) == bundle
    assert await stack.task_count() == tasks_before


@pytest.mark.asyncio
async def test_row_3_the_bundles_own_implementer_re_files_an_item_as_new_held_work(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, _llm = gate
    parent, bundle, holder = await _scenario_one(stack)

    refiled = await stack.file_normal(
        title='The lock leak survived the fix', description='An unfinished item of the bundle.',
        priority='low', metadata=_followup_bundle(bundle, _I3),
    )

    assert refiled not in {parent, bundle, holder}
    assert await _stored_keys(stack, refiled) == [_key(_I3, bundle)]
    assert _key(_I3, bundle) != _key(_I3, parent)
    await _assert_held(stack, refiled, holder)


@pytest.mark.asyncio
async def test_row_3b_an_item_of_a_done_bundle_re_observed_is_new_work(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent, bundle, _holder = await _scenario_one(stack)
    await _land(stack, bundle)

    _ticket, resolved = await stack.submit(
        title='The cache key still ignores the tenant', description='Re-observed after the bundle landed.',
        priority='low', metadata=_followup_bundle(parent, _I2),
    )

    assert resolved.get('status') == 'created', resolved
    assert str(resolved['task_id']) != bundle


@pytest.mark.asyncio
async def test_row_6_a_submission_supplying_declared_scope_is_refused(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    tasks_before = await stack.task_count()

    answer = await stack.call(
        'submit_task', title='A self-declared narrow task', description='It claims its own band.',
        priority='medium', metadata={
            'files': ['src/app/a.py'],
            DECLARED_SCOPE_METADATA_KEY: {
                'band': 'narrow', 'files': 1, 'text_chars': 10, 'basis': 'submit', 'rule': 'v1',
            },
        },
    )

    assert answer.get('error_type') == 'DeclaredScopeWriteAuthorityError', answer
    assert 'ticket' not in answer, answer
    assert await stack.task_count() == tasks_before


@pytest.mark.asyncio
async def test_row_20_a_task_filed_with_no_files_is_undeclared_and_the_curator_sees_it(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, llm = gate

    task_id = await stack.file_normal(
        title='Name the retry budget', description='A task that declares no files.', priority='medium',
    )

    stored = (await stack.metadata(task_id))[DECLARED_SCOPE_METADATA_KEY]
    assert stored['band'] == 'undeclared'
    [prompt] = llm.prompts('task_curator')
    rendered = render_declared_scope(DeclaredScope.model_validate(stored))
    assert f'  declared_scope: {rendered}' in prompt.splitlines(), prompt


@pytest.mark.asyncio
async def test_row_4_two_combinable_siblings_in_one_worker_batch_resolve_as_one_task(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, llm = gate
    parent = await _started_parent(stack)
    llm.batch.append(_batch_verdict(_batch_create(), _batch_combine_onto(0, 'A'), _batch_create()))

    answered = await stack.submit_as_one_batch([_batch_filing(parent, name) for name in 'ABC'])

    assert len(llm.prompts('task_curator_batch')) == 1
    (_ticket_a, a), (_ticket_b, b), (_ticket_c, c) = answered
    assert [answer['status'] for answer in (a, b, c)] == ['created', 'combined', 'created'], answered
    survivor = str(a['task_id'])
    assert str(b['task_id']) == survivor
    assert str(c['task_id']) != survivor
    assert await _stored_keys(stack, survivor) == [_batch_key(parent, 'A'), _batch_key(parent, 'B')]
    assert (await stack.metadata(survivor))[DECLARED_SCOPE_METADATA_KEY]['basis'] == 'combine'
    [audit] = [row for row in _audit_rows() if row.get('action') == 'combine']
    assert {key: audit.get(key) for key in ('batch_internal', 'items_before', 'items_after')} == {
        'batch_internal': True,
        'items_before': [_batch_key(parent, 'A')],
        'items_after': [_batch_key(parent, 'A'), _batch_key(parent, 'B')],
    }


@pytest.mark.asyncio
async def test_row_5_a_combine_onto_a_dropped_sibling_is_created_on_its_own(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, llm = gate
    parent = await _started_parent(stack)
    llm.batch.append(_batch_verdict(_batch_create(), _batch_drop_onto(0), _batch_combine_onto(1, 'B')))

    answered = await stack.submit_as_one_batch([_batch_filing(parent, name) for name in 'CBA'])

    assert len(llm.prompts('task_curator_batch')) == 1
    (_ticket_c, c), (_ticket_b, b), (_ticket_a, a) = answered
    assert (c['status'], b['status'], a['status']) == ('created', 'combined', 'created'), answered
    assert str(a['task_id']) not in {str(c['task_id']), str(b['task_id'])}
    assert 'batch-target-not-create' in a['reason'], a
    [refusal] = [row for row in _audit_rows() if row.get('refused_reason')]
    assert {key: refusal.get(key) for key in ('action', 'refused_reason', 'batch_internal')} == {
        'action': 'combine', 'refused_reason': 'batch-target-not-create', 'batch_internal': True,
    }
    assert await _stored_keys(stack, str(a['task_id'])) == [_batch_key(parent, 'A')]


@pytest.mark.asyncio
async def test_row_12_a_medium_candidate_combining_into_a_held_target_promotes_it(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, llm = gate
    parent, bundle, holder = await _scenario_one(stack)
    bundle_title = (await stack.row(bundle))['title']
    llm.single.append(_combine_onto(bundle, bundle_title))

    ticket, resolved = await stack.submit(
        title='The retry budget is read twice', description='One more observation in src/app.',
        priority='medium', metadata=_followup_bundle(parent, _I4),
    )

    assert {key: resolved.get(key) for key in ('status', 'task_id')} == {'status': 'combined', 'task_id': bundle}
    hold = (await stack.metadata(bundle))[FOLLOWUP_HOLD_METADATA_KEY]
    assert hold['promoted']['by'] == 'combine', hold
    assert holder not in await stack.dependencies(bundle)
    assert await _stored_keys(stack, bundle) == [*_keys(_BUNDLE_ITEMS, parent), _key(_I4, parent)]
    promoted = await stack.events(EventType.followup_promoted)
    assert [(event['task_id'], event['by']) for event in promoted] == [(bundle, 'combine')], promoted


@pytest.mark.asyncio
async def test_row_16_the_holder_is_in_no_pool_stream_and_never_a_combine_target(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, llm = gate
    _parent, bundle, holder = await _scenario_one(stack)
    holder_before = await stack.row(holder)
    llm.single.append(_combine_onto(holder, holder_before['title']))

    _ticket, resolved = await stack.submit(
        title='The lock leak has a second path', description='An observation anchored on the held bundle.',
        priority='low', metadata=_followup_bundle(bundle, _I3),
    )

    pools = [pooled_task_ids(prompt) for prompt in llm.prompts('task_curator')]
    assert all(holder not in pooled for pooled in pools), pools
    assert pools[-1].get(bundle) == 'anchor', pools[-1]
    assert resolved.get('status') == 'created', resolved
    assert str(resolved['task_id']) != holder
    assert await stack.row(holder) == holder_before


@pytest.mark.asyncio
async def test_row_7_a_medium_a_planned_and_a_cited_followup_are_not_held(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent, _bundle, holder = await _scenario_one(stack)

    medium = await stack.file_normal(
        title='The retry budget is unnamed', description='A medium follow-up.', priority='medium',
        metadata=_followup_bundle(parent, _I4),
    )
    planned = await stack.file_planned(
        title='PRD leaf: name the retry budget', description='A planning-mode follow-up.', priority='low',
        metadata={**_followup_bundle(parent, _I5), 'prd_path': 'plans/retry-budget-prd.md'},
    )
    cited = await stack.file_normal(
        title='The tenant leaks into the log', description='A cited follow-up.', priority='low',
        metadata={**_followup_bundle(parent, _I6), 'x_finding_key': ['fk-7']},
    )

    for task_id in (medium, planned, cited):
        await _assert_unheld(stack, task_id, holder)


@pytest.mark.asyncio
async def test_row_7b_a_finding_set_member_is_held_on_both_filing_paths(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate

    ticketed = await stack.file_normal(**_finding_set_member('Step 1: add the public name'))
    planned = await stack.file_planned(**_finding_set_member('Step 2: judge.py imports it'))

    [holder] = await stack.holder_ids()
    held_events = await stack.events(EventType.followup_held)
    for task_id in (ticketed, planned):
        await _assert_held(stack, task_id, holder)
        assert {'task_id': task_id, 'holder_id': holder} in held_events, held_events
    _ok(await stack.call('commit_planning', task_ids=planned))
    assert (await stack.row(planned))['status'] == 'pending'
    await _assert_held(stack, planned, holder)


@pytest.mark.asyncio
async def test_row_8_an_edge_from_a_pending_task_promotes_the_held_task(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent, bundle, holder = await _scenario_one(stack)
    await _land(stack, parent)
    new = await _file_medium(stack, 'Wire the retry budget into the client')
    pending_since = (await stack.metadata(bundle)).get('pending_since')

    _ok(await stack.call('add_dependency', id=new, depends_on=bundle))

    assert await _promoted_by(stack, bundle, holder) == ('dependent', new)
    assert (await stack.metadata(bundle)).get('pending_since') == pending_since
    assert await _promoted_events(stack) == [{'task_id': bundle, 'by': 'dependent', 'ref': new}]
    await _assert_ready(stack, bundle)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['in-progress', 'blocked'])
async def test_row_8b_an_edge_from_an_in_progress_or_blocked_task_promotes_the_held_task(
    gate: tuple[Stack, CuratorLlm], status: str,
) -> None:
    stack, _llm = gate
    _parent, bundle, holder = await _scenario_one(stack)
    dependent = await _file_medium(stack, 'Wire the retry budget into the client')
    _ok(await stack.call('set_task_status', id=dependent, status=status))
    assert (await stack.row(dependent))['status'] == status

    _ok(await stack.call('add_dependency', id=dependent, depends_on=bundle))

    assert await _promoted_by(stack, bundle, holder) == ('dependent', dependent)


@pytest.mark.asyncio
@pytest.mark.parametrize('flip', ['commit_planning', 'set_task_status', 'deferral_sweep'])
async def test_row_9_a_planned_dependent_promotes_the_held_task_when_it_flips_to_pending(
    gate: tuple[Stack, CuratorLlm], flip: str,
) -> None:
    stack, _llm = gate
    _parent, bundle, holder = await _scenario_one(stack)
    dependent = await stack.file_planned(
        title='PRD leaf: ship the retry budget', description='A planning-mode task.', priority='medium',
        metadata={'files': list(_AREA_FILES)},
    )
    assert (await stack.row(dependent))['status'] == 'deferred'

    _ok(await stack.call('add_dependency', id=dependent, depends_on=bundle))

    await _assert_held(stack, bundle, holder)
    assert await _promoted_events(stack) == []
    if flip == 'commit_planning':
        _ok(await stack.call('commit_planning', task_ids=dependent))
    elif flip == 'set_task_status':
        _ok(await stack.call('set_task_status', id=dependent, status='pending'))
    else:
        _ok(await stack.call(
            'set_task_status', id=dependent, status='pending', client_op_id=f'deferral-sweep-{uuid.uuid4()}',
        ))
    assert (await stack.row(dependent))['status'] == 'pending'
    assert await _promoted_by(stack, bundle, holder) == ('dependent', dependent)


@pytest.mark.asyncio
async def test_row_9b_a_cited_held_task_promotes_its_held_dependency_and_waits_for_it_to_land(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, _llm = gate
    parent = await _landed_parent(stack)
    upstream = await _file_held(stack, parent, _I1)
    cited = await _file_held(stack, parent, _I2)
    [holder] = await stack.holder_ids()

    _ok(await stack.call('add_dependency', id=cited, depends_on=upstream))
    await _assert_held(stack, cited, holder)
    await _assert_held(stack, upstream, holder)

    _ok(await stack.call('update_task', id=cited, metadata={'x_finding_key': ['fk-9b']}, metadata_mode='additive'))
    assert await _promoted_by(stack, cited, holder) == ('citation', 'fk-9b')
    assert await _promoted_by(stack, upstream, holder) == ('dependent', cited)
    assert (await stack.row(upstream))['status'] == 'pending'
    assert not await stack.dependencies_satisfied(cited)

    await _land(stack, upstream)
    await _assert_ready(stack, cited)


@pytest.mark.asyncio
@pytest.mark.parametrize('settled', ['done', 'cancelled'])
async def test_row_9c_a_settled_dependent_promotes_the_held_task_only_when_reopened(
    gate: tuple[Stack, CuratorLlm], settled: str,
) -> None:
    stack, _llm = gate
    _parent, bundle, holder = await _scenario_one(stack)
    dependent = await _file_medium(stack, 'Wire the retry budget into the client')
    if settled == 'done':
        await _land(stack, dependent)
    else:
        _ok(await stack.call('set_task_status', id=dependent, status='cancelled'))
    assert (await stack.row(dependent))['status'] == settled

    _ok(await stack.call('add_dependency', id=dependent, depends_on=bundle))
    await _assert_held(stack, bundle, holder)

    _ok(await stack.call(
        'set_task_status', id=dependent, status='pending', reopen_reason='reopened: the retry budget regressed',
    ))
    assert (await stack.row(dependent))['status'] == 'pending'
    assert await _promoted_by(stack, bundle, holder) == ('dependent', dependent)


@pytest.mark.asyncio
async def test_row_10_an_edge_between_two_held_followups_promotes_neither(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent, bundle, holder = await _scenario_one(stack)
    other = await _file_held(stack, parent, _I4)

    _ok(await stack.call('add_dependency', id=other, depends_on=bundle))

    await _assert_held(stack, bundle, holder)
    await _assert_held(stack, other, holder)
    assert await _promoted_events(stack) == []


@pytest.mark.asyncio
async def test_row_11_citing_a_held_task_promotes_it_by_citation(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    _parent, bundle, holder = await _scenario_one(stack)

    _ok(await stack.call('update_task', id=bundle, metadata={'x_finding_key': ['fk-11']}, metadata_mode='additive'))

    assert await _promoted_by(stack, bundle, holder) == ('citation', 'fk-11')


@pytest.mark.asyncio
async def test_row_11b_citing_a_finding_set_member_defers_until_a_human_removes_the_holder_edge(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, _llm = gate
    member = await stack.file_normal(**_finding_set_member('Step 1: add the public name'))
    [holder] = await stack.holder_ids()

    _ok(await stack.call(
        'update_task', id=member, metadata={'x_finding_key': ['fk-7b', 'fk-11b']}, metadata_mode='additive',
    ))

    await _assert_held(stack, member, holder)
    [deferred] = await stack.events(EventType.followup_promotion_deferred)
    assert (deferred['guard'], deferred['by']) == ('finding_set_hold', 'citation'), deferred
    _ok(await stack.call('remove_dependency', id=member, depends_on=holder))
    by, _ref = await _promoted_by(stack, member, holder)
    assert by == 'human'


@pytest.mark.asyncio
async def test_row_13_a_human_removing_the_holder_edge_makes_the_task_ready(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    parent = await _landed_parent(stack)
    held = await _file_held(stack, parent, _I1)
    [holder] = await stack.holder_ids()

    _ok(await stack.call('remove_dependency', id=held, depends_on=holder))

    by, ref = await _promoted_by(stack, held, holder)
    assert by == 'human'
    assert await _promoted_events(stack) == [{'task_id': held, 'by': 'human', 'ref': ref}]
    await _assert_ready(stack, held)


@pytest.mark.asyncio
async def test_row_14b_setting_trigger_met_on_the_holder_is_refused(gate: tuple[Stack, CuratorLlm]) -> None:
    stack, _llm = gate
    _parent, _bundle, holder = await _scenario_one(stack)

    answer = await stack.call('update_task', id=holder, metadata={'trigger_met': True})

    assert answer.get('error_type') == 'FollowupHolderProtectedError', answer
    metadata = await stack.metadata(holder)
    assert 'trigger_met' not in metadata
    assert metadata['deferred_watch']


@pytest.mark.asyncio
async def test_row_15_releasing_the_holder_promotes_its_three_held_tasks_by_human(
    gate: tuple[Stack, CuratorLlm],
) -> None:
    stack, _llm = gate
    parent = await _landed_parent(stack)
    held = [await _file_held(stack, parent, item) for item in _BUNDLE_ITEMS]
    [holder] = await stack.holder_ids()

    _ok(await stack.call('set_task_status', id=holder, status='cancelled', release_holder=True))

    assert (await stack.row(holder))['status'] == 'cancelled'
    for task_id in held:
        assert holder not in await stack.dependencies(task_id), task_id
        await _assert_ready(stack, task_id)
    events = await _promoted_events(stack)
    assert sorted(event['task_id'] for event in events) == sorted(held), events
    assert [event['by'] for event in events] == ['human'] * 3, events


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_rows_17_and_14_the_deploy_day_stock_is_held_once_and_its_holder_refuses_a_bare_cancel(
    tmp_path: Path,
) -> None:
    async with built_stack(tmp_path) as stack:
        seeded = [
            await stack.seed(f'Pre-deploy follow-up {n}', dict(_PRE_DEPLOY_FOLLOWUP), priority='low')
            for n in range(_DEPLOY_DAY_STOCK)
        ]

        await backfill_followup_holds_at_startup(FusedMemoryConfig(), stack.interceptor, [stack.root])

        [holder] = await stack.holder_ids()
        held = await stack.held_ids()
        assert sorted(held) == sorted(seeded)
        dependencies = {str(task['id']): task.get('dependencies') for task in (await stack.call('get_tasks'))['tasks']}
        assert {task_id: [str(dep) for dep in dependencies[task_id]] for task_id in held} == {
            task_id: [holder] for task_id in seeded
        }
        assert await stack.events(EventType.followup_hold_backfilled) == [
            {'project_id': resolve_project_id(stack.root), 'count': _DEPLOY_DAY_STOCK},
        ]
        assert await stack.events(EventType.task_modified) == []
        assert await stack.events(EventType.followup_held) == []

    async with built_stack(tmp_path) as restarted:
        await backfill_followup_holds_at_startup(FusedMemoryConfig(), restarted.interceptor, [restarted.root])

        assert await restarted.held_ids() == held
        backfilled = await restarted.events(EventType.followup_hold_backfilled)
        assert [event['count'] for event in backfilled] == [_DEPLOY_DAY_STOCK, 0]

        refused = await restarted.call('set_task_status', id=holder, status='cancelled')

        assert (refused.get('error_type'), refused.get('held_count')) == (
            'FollowupHolderProtectedError', _DEPLOY_DAY_STOCK,
        ), refused
        assert (await restarted.row(holder))['status'] == 'pending'
        assert len(await restarted.events(EventType.followup_holder_protected)) == 1
        assert await restarted.pending_escalations() == []
