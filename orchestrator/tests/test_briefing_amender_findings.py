"""The amender briefing names the kind of finding it hands over (task 9921).

A no-queue review cap hands the implementer the reviewer's blocking issues through the same
``build_amender_prompt`` that delivers in-scope suggestions; ``AmendmentFindings`` picks the
wording, and the suggestion wording stays the default.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _briefing_helpers import memory_transport
from _review_fixtures import review_issue

from orchestrator.agents.amendment_findings import AmendmentFindings
from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.config import GitConfig, OrchestratorConfig

pytestmark = pytest.mark.asyncio

_PLAN = {'task_id': '1', 'title': 'T', 'analysis': 'A'}
_BLOCKER = review_issue('b1', 'blocking')


@pytest.fixture
def briefing(tmp_path: Path) -> Iterator[BriefingAssembler]:
    config = OrchestratorConfig(
        project_root=tmp_path,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )
    with memory_transport(AsyncMock(side_effect=ConnectionRefusedError('no memory in tests'))):
        yield BriefingAssembler(config)


async def _amender(briefing: BriefingAssembler, **kwargs) -> str:
    return await briefing.build_amender_prompt(
        _PLAN, [_BLOCKER], ['src/b1.py'], context='', task_id='1', **kwargs,
    )


async def test_blocking_issues_are_rendered_under_their_own_heading(
    briefing: BriefingAssembler,
):
    prompt = await _amender(briefing, findings=AmendmentFindings.BLOCKING_ISSUES)

    heading_at = prompt.index(AmendmentFindings.BLOCKING_ISSUES.heading)
    for field in ('description', 'location', 'suggested_fix'):
        assert prompt.index(_BLOCKER[field]) > heading_at


async def test_blocking_issues_are_not_presented_as_suggestions(briefing: BriefingAssembler):
    prompt = await _amender(briefing, findings=AmendmentFindings.BLOCKING_ISSUES)

    assert AmendmentFindings.SUGGESTIONS.heading not in prompt


async def test_the_default_findings_are_suggestions(briefing: BriefingAssembler):
    prompt = await _amender(briefing)

    assert AmendmentFindings.SUGGESTIONS.heading in prompt
    assert AmendmentFindings.BLOCKING_ISSUES.heading not in prompt
