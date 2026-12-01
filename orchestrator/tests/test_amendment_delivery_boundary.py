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
    Step,
    add_step,
    commit,
    confirm,
    create_plan,
    mark,
    record_drop,
    replay,
    wipe_to,
)
from shared.task_text_fingerprint import task_text_fingerprint

from orchestrator.event_store import EventType
from orchestrator.plan_descope import (
    DESCOPED_STEPS_KEY,
    RESCOPED_AT_KEY,
    RESCOPED_BY_KEY,
    RESCOPED_NOTE_KEY,
)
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


def _step(plan: dict, step_id: str) -> dict:
    return next(step for step in plan['steps'] if step['id'] == step_id)


def _descoped(plan: dict) -> list[tuple[str, str, str, str]]:
    return [
        (entry['step_id'], entry['commit'], entry['disposition'], entry['authority'])
        for entry in plan[DESCOPED_STEPS_KEY]
    ]


async def test_row_7_a_silent_done_step_wipe_is_refused_naming_the_drop(tmp_path: Path) -> None:
    scene = AmendmentScene(tmp_path)
    done = scene.commit({PLAN_FILE: 'def test_greet(): ...\n'}, 'step-1: the greeting test')
    await scene.seed_plan(_ORIGINAL, [Step('step-1', 'test', done), Step('step-2', 'impl')])
    silent_wipe = [wipe_to('step-1', 'step-2'), confirm()]

    revalidation = await scene.dispatch(_AMENDED, architect=silent_wipe, remedy=silent_wipe)

    assert revalidation.outcome is WorkflowOutcome.BLOCKED
    assert len(revalidation.prompts) == 2
    [refusal] = scene.events(EventType.done_step_integrity_refused)
    assert refusal['undisposed_drops'] == [{'step_id': 'step-1', 'commit': done}]
    restored = _step(scene.plan(), 'step-1')
    assert (restored['status'], restored['commit']) == ('done', done)
    assert scene.no_plan_failures() == 1


async def test_row_8_the_2971_recorded_descope_is_accepted(tmp_path: Path) -> None:
    incident = replay('2971')
    dropped, _pending = incident['before_plan']['steps']
    [kept] = incident['after_plan']['steps']
    after_files = incident['after_plan']['files']
    record = incident['descope']
    scene = AmendmentScene(tmp_path)
    x = scene.commit(
        {path: 'def test_narrowing(): ...\n' for path in dropped['commit_files']},
        dropped['commit_subject'],
    )
    await scene.seed_plan(
        _ORIGINAL, [Step('step-1', dropped['type'], x), Step('step-2', _pending['type'])],
    )
    keeper = scene.commit({path: 'NARROWED = True\n' for path in after_files}, 'the re-applied keeper')

    revalidation = await scene.dispatch(_AMENDED, architect=[
        wipe_to(kept['id'], files=after_files),
        mark(kept['id'], keeper),
        record_drop(record['step_id'], x, record['disposition'], record['authority'], record['note']),
        confirm(),
    ])

    assert revalidation.outcome is WorkflowOutcome.PLANNED
    plan = scene.plan()
    assert all(key in plan for key in (RESCOPED_AT_KEY, RESCOPED_BY_KEY, RESCOPED_NOTE_KEY))
    assert _descoped(plan) == [(record['step_id'], x, record['disposition'], record['authority'])]
    assert scene.events(EventType.done_step_integrity_refused) == []


async def test_row_9_the_3143_phantom_done_wipe_is_accepted(tmp_path: Path) -> None:
    incident = replay('3143')
    phantoms = incident['done_steps']
    scene = AmendmentScene(tmp_path)
    await scene.seed_plan(
        _ORIGINAL, [Step(phantom['step_id'], 'impl', phantom['commit']) for phantom in phantoms],
    )
    scene.advance_main({UNRELATED_FILE: 'the requeue saw this main\n'})
    scene.recreate_branch_from_main()
    assert scene.head() == scene.main_sha()
    assert not any(scene.resolves(phantom['commit']) for phantom in phantoms)

    revalidation = await scene.dispatch(_AMENDED, architect=[
        wipe_to('step-1'),
        *(
            record_drop(
                phantom['step_id'], phantom['commit'],
                incident['disposition'], incident['authority'], incident['note'],
            )
            for phantom in phantoms
        ),
        confirm(),
    ])

    assert revalidation.outcome is WorkflowOutcome.PLANNED
    assert len(scene.plan()[DESCOPED_STEPS_KEY]) == len(phantoms) == 19
    assert scene.events(EventType.done_step_integrity_refused) == []


async def test_row_10_a_duplicate_done_sha_the_revalidation_introduces_is_refused(
    tmp_path: Path,
) -> None:
    scene = AmendmentScene(tmp_path)
    shared = scene.commit({PLAN_FILE: 'def test_greet(): ...\n'}, 'step-1: the greeting test')
    await scene.seed_plan(_ORIGINAL, [Step('step-1', 'test', shared), Step('step-2', 'impl')])

    revalidation = await scene.dispatch(
        _AMENDED, architect=[mark('step-2', shared), confirm()], remedy=[confirm()],
    )

    assert revalidation.outcome is WorkflowOutcome.BLOCKED
    [refusal] = scene.events(EventType.done_step_integrity_refused)
    assert refusal['introduced_duplicates'] == [{'commit': shared, 'step_ids': ['step-1', 'step-2']}]
