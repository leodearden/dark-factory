"""The follow-up filing shape gate: plans/follow-up-filing-shape-prd.md §4.4, end to end.

Each ``test_row_<n>_...`` is the §4.4 row it names. Every row drives the public MCP tools on the real
submit stack. The curator double sits at the LLM boundary only (``CuratorLlm``), so every curator
stage behind it runs for real, and what the curator showed the LLM is read from the prompts it sent.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import pytest_asyncio
from _curator_helpers import CuratorLlm
from _submit_stack import Stack, built_stack
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from shared.declared_scope import DECLARED_SCOPE_METADATA_KEY, DeclaredScope
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.followup_items import FOLLOWUP_ITEMS_METADATA_KEY, item_key

from fused_memory.middleware.curator_types import render_declared_scope
from fused_memory.models.reconciliation import EventType

_AREA_FILES = ['src/app/a.py', 'src/app/b.py', 'src/app/c.py']
_I1 = {'summary': 'The retry loop swallows the timeout', 'files': ['src/app/a.py']}
_I2 = {'summary': 'The cache key ignores the tenant', 'files': ['src/app/b.py']}
_I3 = {'summary': 'The lock is never released on error', 'files': ['src/app/c.py']}
_BUNDLE_ITEMS = (_I1, _I2, _I3)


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


async def _assert_held(stack: Stack, task_id: str, holder: str) -> None:
    assert holder in await stack.dependencies(task_id), task_id
    assert str((await stack.metadata(task_id))[FOLLOWUP_HOLD_METADATA_KEY]['holder']) == holder, task_id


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
