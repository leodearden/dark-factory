"""Amendment delivery, orchestrator half of the B+H gate (task 4037, η).

``plans/task-amendment-delivery-prd.md`` §10 is the row table. This file owns
rows 1–12; rows 13–16 run in ``fused-memory/tests/test_amendment_delivery_boundary.py``,
because verify is scoped per package.

Every row is a chain of dispatches over one real worktree. Each dispatch is a
fresh workflow reading the task text and metadata as a real dispatch does. Only
the agent subprocess is faked: the stand-in records the prompt it was handed
and acts through the real plan tools. So a fingerprint one dispatch stamps is
the one the next dispatch reads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _amendment_delivery_scene import (
    UNRELATED_FILE,
    AmendmentScene,
    add_step,
    confirm,
    create_plan,
)
from shared.task_text_fingerprint import task_text_fingerprint

from orchestrator.event_store import EventType
from orchestrator.workflow import WorkflowOutcome

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('code_default_config')]

_SKIP = 'revalidation_skipped_no_overlap'

_ORIGINAL = 'Greet the caller by name.\nKeep the reply under foo words.'
_AMENDED = 'Greet the caller by name and title.\nKeep the reply under foo words.'
_REFLOWED = 'Greet the caller   by name.  Keep the\nreply under foo words.'
_CASE_ONLY = 'Greet the caller by name.\nKeep the reply under Foo words.'

_AUTHORING = [create_plan(), add_step('step-1', 'test'), add_step('step-2', 'impl'), confirm()]


async def _authored(tmp_path: Path) -> AmendmentScene:
    """A plan authored at ``_ORIGINAL``, then main advanced outside the plan's files."""
    scene = AmendmentScene(tmp_path)
    authoring = await scene.dispatch(_ORIGINAL, architect=_AUTHORING)
    assert authoring.outcome is WorkflowOutcome.PLANNED
    scene.advance_main({UNRELATED_FILE: 'main moved on\n'})
    return scene


async def test_the_authoring_dispatch_mirrors_the_fingerprint_it_stamped(tmp_path: Path) -> None:
    scene = AmendmentScene(tmp_path)

    await scene.dispatch(_ORIGINAL, architect=_AUTHORING)

    plan = scene.plan()
    assert plan['_task_text_fp'] == task_text_fingerprint(_ORIGINAL, None)
    assert plan['_base_commit'] == scene.main_sha()
    mirror = {'plan_text_fp': plan['_task_text_fp'], 'plan_authored_at': plan['_created_at']}
    assert mirror in scene.metadata_writes()
    assert {key: scene.metadata()[key] for key in mirror} == mirror


async def test_row_1_an_amendment_is_revalidated_and_briefed_with_the_amended_text(
    tmp_path: Path,
) -> None:
    scene = await _authored(tmp_path)

    amended = await scene.dispatch(_AMENDED, architect=[confirm()])

    assert amended.outcome is WorkflowOutcome.PLANNED
    assert len(scene.events(EventType.plan_revalidated)) == 1
    [prompt] = amended.prompts
    assert _AMENDED in prompt
    assert scene.events(EventType.phase_skipped, reason=_SKIP) == []
    assert [event['drift'] for event in scene.events(EventType.plan_text_drift)] == ['amended']


async def test_row_2_an_unamended_task_still_skips_revalidation(tmp_path: Path) -> None:
    scene = await _authored(tmp_path)

    again = await scene.dispatch(_ORIGINAL)

    assert again.outcome is WorkflowOutcome.PLANNED
    assert again.prompts == []
    assert len(scene.events(EventType.phase_skipped, reason=_SKIP)) == 1
    assert scene.metadata()['optimistic_path'] == 'revalidation_skip'


async def test_row_5_a_whitespace_reflow_is_not_an_amendment(tmp_path: Path) -> None:
    assert task_text_fingerprint(_REFLOWED, None) == task_text_fingerprint(_ORIGINAL, None)
    scene = await _authored(tmp_path)

    reflowed = await scene.dispatch(_REFLOWED)

    assert reflowed.outcome is WorkflowOutcome.PLANNED
    assert reflowed.prompts == []
    assert len(scene.events(EventType.phase_skipped, reason=_SKIP)) == 1
    assert scene.events(EventType.plan_text_drift) == []


async def test_row_6_a_case_only_edit_is_an_amendment(tmp_path: Path) -> None:
    scene = await _authored(tmp_path)

    recased = await scene.dispatch(_CASE_ONLY, architect=[confirm()])

    assert recased.outcome is WorkflowOutcome.PLANNED
    assert len(scene.events(EventType.plan_revalidated)) == 1
    assert scene.events(EventType.phase_skipped, reason=_SKIP) == []
    assert [event['drift'] for event in scene.events(EventType.plan_text_drift)] == ['amended']
