"""End-to-end tests for the live task status block in a dispatched briefing's ``# Context``.

fused-memory attaches a C3 ``task_facts`` field to every ``search`` and
``get_entity`` reply (plans/live-task-facts-at-recall-prd.md). One dispatch's
fields combine into ONE block, printed after the provenance caveat and before
the first recalled section, without the dispatched task itself. Every test
drives the public implementer prompt builder and answers the memory service
at its one transport seam, :func:`_briefing_helpers.memory_transport`. The
parse, combine and render functions are tested directly in
``test_live_task_status.py``.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest
from _briefing_helpers import (
    _edge,
    _entity_envelope,
    _found_task,
    _mcp_search_envelope,
    _node,
    _result,
    _task_facts,
    memory_transport,
)
from shared.briefing_queries import BriefingScope, queries_for
from shared.project_id import normalize_project_id

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.agents.memory_recall import MEMORY_CONTEXT_CAVEAT

_PLAN = {
    'task_id': '3609',
    'title': 'Print the live task status block in dispatched briefings',
    'files': ['orchestrator/src/orchestrator/agents/memory_recall.py'],
    'steps': [],
}
"""A dispatch with an id, a title and declared files, so the task-scoped query table fires."""

_SCOPE = BriefingScope.from_plan(_PLAN)

LIVE_HEADER = (
    '**Live task status** (read from the task store at 15:04Z; '
    'status words inside the memory text below are history)'
)
UNREADABLE = '**Live task status** could not be read from the task store: '


def _ref(briefing: BriefingAssembler, task_id: str) -> str:
    return f'{normalize_project_id(briefing.project_id)}:{task_id}'


def _answering(search_replies: list[dict], entity_reply: dict) -> AsyncMock:
    """Answer each search in turn with the next of *search_replies*, and get_entity with *entity_reply*."""
    searches = iter(search_replies)

    async def dispatch(_url, _method, params, **_kwargs):
        return entity_reply if params['name'] == 'get_entity' else next(searches)

    return AsyncMock(side_effect=dispatch)


async def _context(briefing: BriefingAssembler, transport: AsyncMock) -> str:
    """The ``# Context`` block, which the implementer prompt puts ahead of its identity."""
    with memory_transport(transport):
        prompt = await briefing.build_implementer_prompt(_PLAN)
    return prompt.split('\n\n## Agent Identity', 1)[0]


def _live_block(context: str) -> list[str]:
    """The lines of the paragraph that opens with the live block's bold label."""
    start = context.index('**Live task status**')
    return context[start:].split('\n\n', 1)[0].splitlines()


def _search(content: str, task_facts: dict | None) -> dict:
    return _mcp_search_envelope([_result('1', content, source_store='mem0')], task_facts)


def _entity(task_facts: dict | None) -> dict:
    return _entity_envelope(
        nodes=[_node('Task 3609', 'Prints live task status.')],
        edges=[_edge('Task 3609 follows task 4725.')],
        task_facts=task_facts,
    )


@pytest.mark.asyncio
class TestOneLiveBlockPerBriefing:
    async def test_every_reply_s_tasks_combine_into_one_block_without_the_dispatched_task(
        self, briefing: BriefingAssembler,
    ):
        assert len(queries_for(_SCOPE)) == 2, 'the dispatch must fire both searches'
        transport = _answering(
            [
                _search('Task 3609 builds on task 3651.', _task_facts(
                    _found_task(_ref(briefing, '3609'), status='pending', title='Print live task status'),
                    _found_task(
                        _ref(briefing, '3651'), title='Bind recalled results',
                        finished={'how': 'merged', 'commit': '8ca12d33a1b2c3d4'},
                    ),
                )),
                _search('Task 3127 moved retries.', _task_facts(
                    _found_task(_ref(briefing, '3127'), binding='mentioned', title='Move retries into the caller'),
                )),
            ],
            _entity(_task_facts(_found_task(
                _ref(briefing, '4725'), title='Date the graph edges',
                finished={'how': 'found_on_main', 'commit': None},
            ))),
        )

        context = await _context(briefing, transport)

        assert context.count('**Live task status**') == 1
        caveat = MEMORY_CONTEXT_CAVEAT.format(project_id=briefing.project_id)
        assert context.index(caveat) < context.index(LIVE_HEADER) < context.index('\n## ')
        assert _live_block(context) == [
            LIVE_HEADER,
            '- done: 3651 "Bind recalled results" (merged 8ca12d33a1) · 4725 "Date the graph edges" (found on main)',
            '- mentioned in the text only, check the title: 3127 "Move retries into the caller" (done)',
        ]
        assert '3609' not in '\n'.join(_live_block(context))

    async def test_every_reply_unavailable_prints_the_one_line_form_once(
        self, briefing: BriefingAssembler,
    ):
        unavailable = {'unavailable': 'no task store configured'}
        transport = _answering(
            [_search('A recalled fact.', unavailable), _search('Another fact.', unavailable)],
            _entity(unavailable),
        )

        context = await _context(briefing, transport)

        line = f'{UNREADABLE}no task store configured'
        assert context.count('**Live task status**') == 1
        assert _live_block(context) == [line]
        assert context.index(line) < context.index('\n## ')


@pytest.mark.asyncio
class TestTheFieldIsAdditive:
    async def test_a_malformed_field_is_named_in_the_block_and_warned(
        self, briefing: BriefingAssembler, caplog: pytest.LogCaptureFixture,
    ):
        malformed = {**_task_facts(), 'tasks': 'oops'}
        transport = _answering(
            [_search('A recalled fact.', malformed), _search('Another fact.', None)],
            _entity(None),
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.agents.memory_recall'):
            context = await _context(briefing, transport)

        (line,) = _live_block(context)
        assert line.startswith(f"{UNREADABLE}the memory reply's task_facts field is malformed: ")
        assert "'oops'" in line
        assert any(
            record.levelno == logging.WARNING and 'task_facts' in record.getMessage()
            for record in caplog.records
        ), caplog.text

    async def test_replies_without_task_facts_print_no_live_block(self, briefing: BriefingAssembler):
        transport = _answering(
            [_search('A recalled fact.', None), _search('Another fact.', None)], _entity(None),
        )

        context = await _context(briefing, transport)

        assert 'A recalled fact.' in context
        assert 'Live task status' not in context
