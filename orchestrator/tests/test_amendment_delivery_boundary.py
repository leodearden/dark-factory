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
    PLAN_FILE,
    UNRELATED_FILE,
    AmendmentScene,
    add_step,
    commit,
    confirm,
    create_plan,
    mark,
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
_FP_ORIGINAL = task_text_fingerprint(_ORIGINAL, None)
_PROVENANCE_KEYS = ('_session_id', '_created_at', '_base_commit', '_finalized_at', '_schema_version')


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


async def test_row_3_a_mid_execute_amendment_does_not_self_clear(tmp_path: Path) -> None:
    scene = AmendmentScene(tmp_path)
    await scene.dispatch(_ORIGINAL, architect=_AUTHORING)
    authored = scene.plan()

    execution = await scene.execute(
        _ORIGINAL,
        implementer=[commit({PLAN_FILE: 'def greet(name):\n    return f"hi {name}"\n'}, 'step-1'),
                     mark('step-1')],
        amend_to=(_AMENDED, None),
    )

    restamped = scene.plan()
    assert restamped['_session_id'] == execution.session_id != authored['_session_id']
    assert restamped['_created_at'] != authored['_created_at']
    assert restamped['_task_text_fp'] == _FP_ORIGINAL
    assert scene.metadata()['plan_text_fp'] == _FP_ORIGINAL

    replan = await scene.dispatch(_AMENDED, architect=[confirm()])

    assert len(scene.events(EventType.plan_revalidated)) == 1
    assert [event['drift'] for event in scene.events(EventType.plan_text_drift)] == ['amended']
    [prompt] = replan.prompts
    assert _AMENDED in prompt


async def test_row_4_a_missing_fingerprint_is_a_fault_counted_per_dispatch(tmp_path: Path) -> None:
    scene = await _authored(tmp_path)
    scene.strip_fingerprint()
    unstamped = scene.plan()
    assert '_task_text_fp' not in unstamped
    assert all(key in unstamped for key in _PROVENANCE_KEYS)

    for dispatches in (1, 2):
        # The architect leaves the plan as it is, so nothing re-mints the fingerprint.
        redispatch = await scene.dispatch(_ORIGINAL, architect=[])

        assert len(redispatch.prompts) == 1
        assert scene.events(EventType.phase_skipped, reason=_SKIP) == []
        assert scene.count(EventType.plan_text_drift, drift='unstamped') == dispatches
