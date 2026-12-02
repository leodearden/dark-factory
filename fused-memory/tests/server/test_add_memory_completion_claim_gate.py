"""The completion-claim gate wired into the `add_memory` tool (task 4715).

`test_completion_claim_gate_ingestion.py` pins the same gate on `add_episode`;
this pins that `add_memory` runs it too: a contradicted or unconfirmable claim
naming concrete work is INGESTED and TAGGED (never rejected), the tag reaches
the service at both of the tool's call sites, the flag is echoed on the
response, and one operator escalation is filed per ref, only once the service
has accepted the write.

The emitter is NOT monkeypatched. Every server registers `dark_factory` at
`tmp_path`, so the real `emit_unverified_claim_escalation` files into
`tmp_path/data/escalations` and each assertion about escalations reads the
queue through its own API.

The content says "has been applied": `applied` is outside
`recon_prose_grammar.PRESENT_TENSE_COMPLETION_RE`, so the recon-only 2824 gate cannot
fire on it and a recon-stage agent_id observes THIS gate in isolation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import DEFAULT, AsyncMock, MagicMock

import pytest
from _task_facts_rows import task_facts_rows
from escalation.queue import EscalationQueue  # type: ignore[import-untyped]

from fused_memory.memory_metadata import MemoryMetadataValidationError, MetadataViolation
from fused_memory.server.tools import create_mcp_server

# The shared write-triage harness (tests/server/write_triage_harness.py),
# imported rather than re-derived: reaching add_memory's C1 fallback call site
# needs triage enabled with a calibrated candidate.
from server.write_triage_harness import (
    configure_pass_through_add_memory,
    configure_triage_config,
    search_candidate,
)

_PROJECT_ID = 'dark_factory'
_CLAIM_CONTENT = "task 5422's de-flake fix has been applied"
_NO_CLAIM_CONTENT = 'renamed the helper for clarity'
_IN_PROGRESS = {'5422': 'in-progress'}


def _mock_service(**config_overrides) -> AsyncMock:
    mock_service = AsyncMock()
    configure_pass_through_add_memory(mock_service)
    configure_triage_config(
        mock_service,
        **{'enabled': False, 'near_dup_guard_enabled': False, **config_overrides},
    )
    return mock_service


def _server(mock_service, root: Path, *, statuses: dict | None = None):
    return _multi_project_server(
        mock_service,
        known_projects={_PROJECT_ID: str(root)},
        get_task_facts=AsyncMock(return_value=task_facts_rows(statuses or {})),
    )


def _multi_project_server(
    mock_service, *, known_projects: dict[str, str], get_task_facts: AsyncMock,
):
    task_interceptor = MagicMock()
    task_interceptor.get_task_facts = get_task_facts
    task_interceptor.get_ticket_row = AsyncMock(return_value=None)
    server = create_mcp_server(
        mock_service,
        task_interceptor=task_interceptor,
        known_projects=known_projects,
    )
    return server, task_interceptor


async def _call(server, **overrides) -> dict:
    args = {
        'content': _CLAIM_CONTENT,
        'category': 'decisions_and_rationale',
        'agent_id': 'claude-interactive',
        'project_id': _PROJECT_ID,
    }
    args.update(overrides)
    return await server._tool_manager.call_tool('add_memory', args)


def _reads_before_the_write(mock_service: AsyncMock, get_task_facts: AsyncMock) -> list[dict]:
    """The task-store reads made before the service write: the completion-claim
    gate's, not the reply's ``task_facts`` echo, which reads after it."""
    reads: list[dict] = []

    def snapshot(*_args, **_kwargs):
        reads.extend(dict(call.kwargs) for call in get_task_facts.await_args_list)
        return DEFAULT

    mock_service.add_memory.side_effect = snapshot
    return reads


def _pending_escalations(root: Path) -> list:
    queue_dir = root / 'data' / 'escalations'
    if not queue_dir.exists():
        return []
    return EscalationQueue(queue_dir).get_pending()


def _gate_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith('completion_claim_gate.unverified')
    ]


class TestContradictedClaimsAreTagged:

    @pytest.mark.asyncio
    async def test_contradicted_claim_on_a_graph_write_is_ingested_and_tagged(self, tmp_path):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server)

        assert 'error' not in result, f'the gate must tag, never reject: {result!r}'
        mock_service.add_memory.assert_awaited_once()
        assert mock_service.add_memory.call_args.kwargs.get('unverified_claim') is True
        flag = result.get('unverified_claim')
        assert isinstance(flag, dict), f'no structured flag on the response: {result!r}'
        assert flag.get('tag') == 'unverified_claim'
        claims = flag.get('claims')
        assert isinstance(claims, list) and len(claims) == 1, f'{flag!r}'
        entry = claims[0]
        assert entry.get('ref') == '5422', f'{entry!r}'
        assert entry.get('subject') == 'task', f'{entry!r}'
        assert entry.get('status') == 'mismatch', f'{entry!r}'
        assert entry.get('observed') == 'in-progress', f'{entry!r}'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'category', ['decisions_and_rationale', 'procedural_knowledge', None],
    )
    async def test_gate_is_category_independent(self, tmp_path, category):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server, category=category)

        assert 'error' not in result, f'category={category!r}: {result!r}'
        assert mock_service.add_memory.call_args.kwargs.get('unverified_claim') is True, (
            f'category={category!r} was not tagged'
        )
        assert result.get('unverified_claim', {}).get('claims'), (
            f'category={category!r}: no flag on the response: {result!r}'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'agent_id',
        [
            'recon-stage-task_knowledge_sync',
            'claude-task-5422-implementer',
            'claude-interactive',
            None,
        ],
    )
    async def test_gate_is_not_recon_stage_scoped(self, tmp_path, agent_id):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server, agent_id=agent_id)

        assert 'error' not in result, f'agent_id={agent_id!r} was rejected: {result!r}'
        mock_service.add_memory.assert_awaited_once()
        assert mock_service.add_memory.call_args.kwargs.get('unverified_claim') is True, (
            f'agent_id={agent_id!r} was not tagged'
        )
        assert result.get('unverified_claim', {}).get('claims'), (
            f'agent_id={agent_id!r}: no flag on the response: {result!r}'
        )


class TestInertPaths:

    @pytest.mark.asyncio
    async def test_no_claim_write_is_untouched(self, tmp_path):
        mock_service = _mock_service()
        server, task_interceptor = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server, content=_NO_CLAIM_CONTENT)

        task_interceptor.get_task_facts.assert_not_awaited()
        task_interceptor.get_ticket_row.assert_not_awaited()
        assert 'unverified_claim' not in mock_service.add_memory.call_args.kwargs
        assert 'unverified_claim' not in result
        assert _pending_escalations(tmp_path) == []

    @pytest.mark.asyncio
    async def test_verified_claim_is_inert(self, tmp_path):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses={'5422': 'done'})

        result = await _call(server)

        assert 'unverified_claim' not in mock_service.add_memory.call_args.kwargs
        assert 'unverified_claim' not in result
        assert _pending_escalations(tmp_path) == []


class TestOperatorEscalation:

    @pytest.mark.asyncio
    async def test_tagged_write_files_one_operator_escalation(self, tmp_path):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server)

        pending = _pending_escalations(tmp_path)
        assert len(pending) == 1, f'{pending!r}'
        esc = pending[0]
        assert esc.category == 'unverified_completion_claim'
        assert esc.task_id == 'unverified-claim-5422'
        assert result['unverified_claim'].get('escalation_id') == esc.id

        await _call(server)

        assert [e.id for e in _pending_escalations(tmp_path)] == [esc.id], (
            'a repeated claim about the same ref must fold onto the open escalation'
        )


class TestGateOrdering:

    @pytest.mark.asyncio
    async def test_a_rejected_write_consults_no_authority_and_files_nothing(self, tmp_path):
        mock_service = _mock_service(near_dup_guard_enabled=True)
        mock_service.search.return_value = [search_candidate('m1', 0.97, content=_CLAIM_CONTENT)]
        server, task_interceptor = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server, category='procedural_knowledge')

        assert result.get('error_type') == 'ProceduralKnowledgeNearDuplicateWriteRejected', (
            f'{result!r}'
        )
        mock_service.add_memory.assert_not_awaited()
        task_interceptor.get_task_facts.assert_not_awaited()
        assert _pending_escalations(tmp_path) == []

    @pytest.mark.asyncio
    async def test_a_service_level_metadata_reject_reports_nothing(self, tmp_path, caplog):
        # What MemoryService.add_memory raises under memory_metadata.enforce
        # when a violation is fatal; the claim was checked, the write never landed.
        mock_service = _mock_service()
        mock_service.add_memory.side_effect = MemoryMetadataValidationError([
            MetadataViolation(
                key='topic', code='invalid_topic_slug',
                message='topic is malformed', fatal=True,
            ),
        ])
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        with caplog.at_level(logging.DEBUG):
            result = await _call(server)

        assert result.get('error_type') == 'MemoryMetadataValidationError', f'{result!r}'
        assert mock_service.add_memory.call_args.kwargs.get('unverified_claim') is True
        assert _pending_escalations(tmp_path) == [], (
            'an escalation saying the write was ingested was filed for a write '
            'the service rejected'
        )
        assert _gate_warnings(caplog) == [], (
            f'the INGESTED-and-tagged line was logged for a rejected write: '
            f'{_gate_warnings(caplog)!r}'
        )


class TestNonAssertiveMoodIsNotTagged:
    """Task 6677: phrasing that mentions a task's landing without asserting it
    reaches the service untagged, files nothing and consults no authority."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('content', 'ref'),
        [
            pytest.param(
                '- esc-unverified-claim-5471-3: "#5471 owns the shipped Bool-balance '
                '... examples" while 5471 was pending.',
                '5471',
                id='esc-unverified-claim-5471-4',
            ),
            pytest.param(
                'Doing it BEFORE #7407 stamps the PRD SHIPPED is the correct order',
                '7407',
                id='esc-unverified-claim-7407-3',
            ),
            pytest.param(
                "check #8246's status for whether it has landed)",
                '8246',
                id='esc-unverified-claim-8246-5',
            ),
            pytest.param(
                '(3) PRD2 ε #5471 owns the shipped Bool-balance and stock-size '
                'examples, so a new Bool exemplar here would duplicate it',
                '5471',
                id='esc-unverified-claim-5471-1',
            ),
        ],
    )
    async def test_non_assertive_phrasing_is_not_tagged(self, tmp_path, content, ref):
        mock_service = _mock_service()
        server, task_interceptor = _server(
            mock_service, tmp_path, statuses={ref: 'in-progress'},
        )

        result = await _call(server, content=content)

        assert 'error' not in result, f'{result!r}'
        assert 'unverified_claim' not in mock_service.add_memory.call_args.kwargs
        assert 'unverified_claim' not in result, f'{result!r}'
        assert _pending_escalations(tmp_path) == []
        task_interceptor.get_task_facts.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_declarative_landing_is_still_tagged(self, tmp_path):
        mock_service = _mock_service()
        server, _ = _server(mock_service, tmp_path, statuses={'8246': 'in-progress'})

        result = await _call(server, content='#8246 landed in abc123')

        assert mock_service.add_memory.call_args.kwargs.get('unverified_claim') is True
        claims = result.get('unverified_claim', {}).get('claims')
        assert isinstance(claims, list) and len(claims) == 1, f'{result!r}'
        entry = claims[0]
        assert entry.get('ref') == '8246', f'{entry!r}'
        assert entry.get('subject') == 'task', f'{entry!r}'
        assert entry.get('status') == 'mismatch', f'{entry!r}'
        assert entry.get('observed') == 'in-progress', f'{entry!r}'


class TestBothServiceCallSitesCarryTheTag:

    @pytest.mark.asyncio
    async def test_write_triage_fallback_retry_carries_the_tag(self, tmp_path):
        mock_service = _mock_service(enabled=True)
        mem_result = MagicMock()
        mem_result.model_dump.return_value = {'id': 'fallback-id'}
        mock_service.add_memory.side_effect = [
            RuntimeError('parent_id rejected by the write seam'),
            mem_result,
        ]
        mock_service.search.return_value = [search_candidate('m1', 0.97, content=_CLAIM_CONTENT)]
        server, _ = _server(mock_service, tmp_path, statuses=_IN_PROGRESS)

        result = await _call(server, category='procedural_knowledge')

        assert 'error' not in result, f'the write was blocked: {result!r}'
        assert mock_service.add_memory.await_count == 2, (
            f'expected attach then fallback: {mock_service.add_memory.await_args_list!r}'
        )
        for label, call in zip(
            ('attach', 'fallback'), mock_service.add_memory.await_args_list, strict=True,
        ):
            assert call.kwargs.get('unverified_claim') is True, (
                f'the {label} call dropped the tag: {call.kwargs!r}'
            )
        assert result.get('unverified_claim', {}).get('claims'), f'{result!r}'


# Mem0 baa4473a-3bb7-4adf-b8df-7718a4511f14, verbatim: a solar_challenge agent
# naming the dark_factory task it filed, in the hyphenated spelling.
_SPECIMEN_6141 = (
    'Gotcha seen on solar_challenge task 121 (2026-10-01, dark-factory main '
    '1e6a7074c0): when a task branch cannot rebase onto main, every requeue '
    're-dispatches a full architect revalidation even if main has not moved. The '
    "prompt's \"Files Changed on Main\" list is then the fork-point diff "
    '(merge-base..main), not the diff since the last confirm_plan, because '
    "confirm_plan never advances metadata.json's base_commit, so the Lever B "
    'revalidation skip never fires (filed as dark-factory task 6141). Check '
    "main's reflog against the plan's _finalized_at, then compare the plan's "
    'recorded blob IDs and the `git merge-tree --write-tree main HEAD` output: if '
    'nothing changed, call confirm_plan without re-running tests.'
)


class TestForeignQualifiedRefIsAdjudicatedInItsOwnProject:
    """Task 6142: a ref qualified by another registered project, in any spelling
    the shared project-id fold accepts, is checked in THAT project's store."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('content', 'status'),
        [
            pytest.param(_SPECIMEN_6141, 'pending', id='esc-unverified-claim-6141-1'),
            pytest.param(
                'dark-factory task 6141 has been applied', 'done', id='hyphenated-applied',
            ),
        ],
    )
    async def test_claim_is_verified_against_the_named_project(
        self, tmp_path, content, status,
    ):
        df_root = tmp_path / 'dark-factory'
        solar_root = tmp_path / 'solar-challenge'
        df_root.mkdir()
        solar_root.mkdir()

        async def facts_by_root(*, project_root, ids):
            return task_facts_rows({'6141': status} if project_root == str(df_root) else {})

        get_task_facts = AsyncMock(side_effect=facts_by_root)
        mock_service = _mock_service()
        server, _ = _multi_project_server(
            mock_service,
            known_projects={'dark_factory': str(df_root), 'solar_challenge': str(solar_root)},
            get_task_facts=get_task_facts,
        )

        consulted = _reads_before_the_write(mock_service, get_task_facts)

        result = await _call(server, content=content, project_id='solar_challenge')

        assert {'project_root': str(df_root), 'ids': ['6141']} in consulted, consulted
        assert all(kw.get('project_root') != str(solar_root) for kw in consulted), consulted
        assert 'unverified_claim' not in mock_service.add_memory.call_args.kwargs
        assert 'unverified_claim' not in result, f'{result!r}'
        assert _pending_escalations(df_root) == []
        assert _pending_escalations(solar_root) == []
