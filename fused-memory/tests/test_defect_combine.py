"""B15: a curator combine carries a candidate's defect declarations, through the real submit stack.

plans/defect-tests-prd.md decision 7 and B15 (θ1): a combine onto a pending target lands the
candidate's ``metadata.defects`` on the target as Declare/Sighting events, and a target that cannot
take them makes the curator create the candidate as its own task, carrying them.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

import pytest
from _submit_stack import CuratorScript, Stack
from _submit_stack import curator_script as curator_script
from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
from _submit_stack import stack as stack
from shared.defects import (
    DEFECTS_METADATA_KEY,
    DefectDeclaration,
    DefectOrigin,
    DefectStatus,
    mint_followup_ref,
    mint_human_ref,
)
from shared.followup_items import FOLLOWUP_ITEMS_METADATA_KEY
from shared.project_layout import tasks_db
from shared.task_text_fingerprint import task_text_fingerprint

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.middleware.curator_types import CuratorDecision, RewrittenTask
from fused_memory.models.reconciliation import EventType

_FILES = ['src/app/a.py', 'src/app/b.py']
_DECLARED_AT = datetime(2026, 11, 28, 9, 30, tzinfo=UTC)
_REWRITE = RewrittenTask(
    title='Harden the src/app request path',
    description='Fold the request-path defects into one task.',
    details='- retry timeout\n- tenant cache key',
    files_to_modify=list(_FILES),
    priority='medium',
)


def _entry(summary: str, origin: DefectOrigin = DefectOrigin.HUMAN, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        'ref': mint_human_ref(_DECLARED_AT, summary),
        'origin': origin,
        'summary': summary,
        'declared_at': _DECLARED_AT,
        'declared_by': 'claude-task-101-implementer',
        'status': DefectStatus.OPEN,
        **overrides,
    }
    return DefectDeclaration(**fields).model_dump(mode='json')


_R = _entry('The retry loop swallows the timeout')
_S = _entry('The cache key ignores the tenant')
_T = _entry('The lock is never released on error')


def _combine_into(script: CuratorScript, target_id: str, target_title: str) -> None:
    script.decisions.append(CuratorDecision(
        action='combine', target_id=target_id, target_fingerprint=target_title,
        rewritten_task=_REWRITE, justification='the same request path',
    ))


def _candidate(*entries: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {'source': 'manual', 'files': list(_FILES)}
    if entries:
        metadata[DEFECTS_METADATA_KEY] = list(entries)
    return {'title': 'Fix the request path', 'description': 'Two defects.', 'metadata': metadata}


def _corrupt(stack: Stack, task_id: str, metadata: dict[str, Any]) -> None:
    """Write *metadata* straight into the row, a state no writer produces."""
    with contextlib.closing(sqlite3.connect(tasks_db(stack.root))) as conn, conn:
        conn.execute('UPDATE tasks SET metadata = ? WHERE id = ?', (json.dumps(metadata), int(task_id)))


@pytest.mark.asyncio
async def test_a_pending_target_gains_the_candidate_s_declarations(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    target_title = 'The request path'
    target = await stack.seed(target_title, {'files': list(_FILES)})
    _combine_into(curator_script, target, target_title)

    _ticket, resolved = await stack.submit(**_candidate(_R, _S))

    assert {key: resolved.get(key) for key in ('status', 'task_id')} == {'status': 'combined', 'task_id': target}
    assert (await stack.metadata(target))[DEFECTS_METADATA_KEY] == [_R, _S]
    [handed] = curator_script.handed
    assert [d.model_dump(mode='json') for d in handed.candidate.defects] == [_R, _S]


@pytest.mark.asyncio
async def test_a_ref_the_target_already_declares_is_sighted(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    target_title = 'The request path'
    target = await stack.seed(target_title, {'files': list(_FILES), DEFECTS_METADATA_KEY: [_R]})
    _combine_into(curator_script, target, target_title)
    resighted = {**_R, 'summary': 'The same timeout, reported again', 'declared_by': 'another-agent'}

    _ticket, resolved = await stack.submit(**_candidate(resighted, _S))

    assert resolved.get('status') == 'combined', resolved
    assert (await stack.metadata(target))[DEFECTS_METADATA_KEY] == [{**_R, 'sightings': 2}, _S]


@pytest.mark.asyncio
async def test_an_in_progress_target_makes_the_candidate_its_own_task(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    target_title = 'The request path'
    target = await stack.seed(target_title, {'files': list(_FILES)}, status='in-progress')
    before = await stack.row(target)
    _combine_into(curator_script, target, target_title)

    _ticket, resolved = await stack.submit(**_candidate(_R, _S))

    assert resolved.get('status') == 'created', resolved
    assert resolved['task_id'] != target
    assert await stack.row(target) == before
    assert (await stack.metadata(resolved['task_id']))[DEFECTS_METADATA_KEY] == [_R, _S]


@pytest.mark.asyncio
async def test_unreadable_target_records_make_the_candidate_its_own_task(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    target_title = 'The request path'
    target = await stack.seed(target_title, {'files': list(_FILES)})
    _corrupt(stack, target, {'files': list(_FILES), DEFECTS_METADATA_KEY: 'not-a-list'})
    before = await stack.row(target)
    _combine_into(curator_script, target, target_title)

    _ticket, resolved = await stack.submit(**_candidate(_R, _T))

    assert resolved.get('status') == 'created', resolved
    assert await stack.row(target) == before
    assert (await stack.metadata(resolved['task_id']))[DEFECTS_METADATA_KEY] == [_R, _T]


@pytest.mark.asyncio
async def test_a_candidate_without_declarations_writes_no_defects_key(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    target_title = 'The request path'
    target = await stack.seed(target_title, {'files': list(_FILES)})
    _combine_into(curator_script, target, target_title)

    _ticket, resolved = await stack.submit(**_candidate())

    assert resolved.get('status') == 'combined', resolved
    assert DEFECTS_METADATA_KEY not in await stack.metadata(target)


@pytest.mark.asyncio
async def test_a_follow_up_bundle_declares_an_agent_followup_defect(
    stack: Stack, curator_script: CuratorScript,
) -> None:
    unreffed = {
        key: value
        for key, value in _entry('The retry loop swallows the timeout').items()
        if key not in ('ref', 'sightings', 'proof', 'closure', 'ruling')
    }
    unreffed['origin'] = DefectOrigin.AGENT_FOLLOWUP.value
    bundle = {
        'source': 'agent-followup',
        'spawn_context': 'agent_followup',
        'spawned_from': '202',
        'files': list(_FILES),
        FOLLOWUP_ITEMS_METADATA_KEY: [
            {'summary': 'The retry loop swallows the timeout', 'files': ['src/app/a.py']},
            {'summary': 'No test covers the timeout', 'files': ['src/app/b.py']},
        ],
        DEFECTS_METADATA_KEY: [unreffed],
    }

    _ticket, resolved = await stack.submit(
        title='Follow-ups from 202', description='Two.', metadata=bundle,
    )

    assert resolved.get('status') == 'created', resolved
    created = await stack.metadata(resolved['task_id'])
    [declared] = created[DEFECTS_METADATA_KEY]
    assert declared['origin'] == DefectOrigin.AGENT_FOLLOWUP.value
    assert declared['ref'] == mint_followup_ref(202, created['suggestion_hash'])


@pytest.mark.asyncio
async def test_a_failed_declaration_write_creates_the_candidate_carrying_them(
    stack: Stack, curator_script: CuratorScript, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The trade-off: the rewrite has landed, so the candidate's work is on two tasks.

    The rewritten target is finished like any combine (journalled and reembedded), and the
    candidate is created as well so its declarations are not lost.
    """
    async def _unwritable(self: SqliteTaskBackend, *args: Any, **kwargs: Any) -> Any:
        raise OSError('disk full')

    monkeypatch.setattr(SqliteTaskBackend, 'apply_defect_events', _unwritable)
    target_title = 'The request path'
    planned = {'description': 'The original request path.', 'details': '- retry timeout'}
    target = await stack.seed(target_title, {
        'files': list(_FILES),
        'plan_text_fp': task_text_fingerprint(planned['description'], planned['details']),
        'plan_authored_at': '2026-11-27T00:00:00+00:00',
    }, **planned)
    _combine_into(curator_script, target, target_title)

    _ticket, resolved = await stack.submit(**_candidate(_R, _S))
    await stack.interceptor.drain()

    assert resolved.get('status') == 'created', resolved
    assert resolved['task_id'] != target
    rewritten = await stack.row(target)
    assert (rewritten['title'], rewritten['metadata']['curator_action']) == (_REWRITE.title, 'combine')
    assert DEFECTS_METADATA_KEY not in rewritten['metadata']
    assert [event['task_id'] for event in await stack.events(EventType.task_text_amended)] == [target]
    assert curator_script.reembedded == [target]
    assert (await stack.metadata(resolved['task_id']))[DEFECTS_METADATA_KEY] == [_R, _S]
