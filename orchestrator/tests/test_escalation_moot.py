"""The moot judge: when is an open escalation safe to close (task 3587)?

Pure tests over ``orchestrator.escalation_moot``: Escalation values and plain
task-row dicts in, structured enums out.  No queue, no scheduler, no harness.
"""

from __future__ import annotations

from typing import Any

import pytest
from escalation.classify import (
    DONE_STEP_COMMIT_SUGGESTED_ACTION,
    SCOPE_DIVERGENCE_SUGGESTED_ACTION,
)
from escalation.models import Escalation

from orchestrator.escalation_moot import (
    MootClass,
    SubjectState,
    moot_class,
    subject_state,
)

ALLOWLIST = frozenset({'task_failure', 'stranded_blocked', 'milestone_gate'})


def _record(**overrides: Any) -> Escalation:
    fields: dict[str, Any] = {
        'id': 'esc-3587-1',
        'task_id': '3587',
        'agent_role': 'orchestrator',
        'severity': 'blocking',
        'category': 'task_failure',
        'summary': 'a record',
        'level': 1,
        **overrides,
    }
    return Escalation(**fields)


def _done_row(kind: str | None) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if kind is not None:
        metadata['done_provenance'] = {'kind': kind, 'commit': 'abc123'}
    return {'id': '3587', 'status': 'done', 'metadata': metadata}


class TestSubjectState:
    @pytest.mark.parametrize(
        'kind',
        ['merged', 'dispatch-gate-marker-found', 'dispatch-gate-content-equivalent'],
    )
    def test_done_with_merged_provenance_is_done_merged(self, kind):
        assert subject_state('done', _done_row(kind)) is SubjectState.DONE_MERGED

    @pytest.mark.parametrize(
        'task',
        [
            _done_row('found_on_main'),
            _done_row('operational-verified'),
            _done_row(None),
            {'id': '3587', 'status': 'done', 'metadata': 'not-a-dict'},
            {'id': '3587', 'status': 'done', 'metadata': {'done_provenance': 'merged'}},
            None,
        ],
        ids=[
            'found-on-main', 'commitless-kind', 'no-provenance',
            'metadata-not-dict', 'provenance-not-dict', 'no-row',
        ],
    )
    def test_done_without_merged_provenance_is_done(self, task):
        assert subject_state('done', task) is SubjectState.DONE

    @pytest.mark.parametrize('landed', [False, True])
    def test_cancelled_is_cancelled(self, landed):
        assert subject_state('cancelled', None, landed=landed) is SubjectState.CANCELLED

    @pytest.mark.parametrize('status', ['in-progress', 'blocked'])
    def test_a_landed_branch_on_a_running_status_is_landed(self, status):
        assert subject_state(status, None, landed=True) is SubjectState.LANDED

    @pytest.mark.parametrize('status', ['pending', 'deferred'])
    def test_a_marker_on_a_reopened_task_stays_live(self, status):
        assert subject_state(status, None, landed=True) is SubjectState.LIVE

    @pytest.mark.parametrize(
        'status',
        ['pending', 'in-progress', 'blocked', 'deferred', 'review',
         'merge-deferred', 'infra-hold'],
    )
    def test_other_live_statuses_are_live(self, status):
        assert subject_state(status, None) is SubjectState.LIVE

    @pytest.mark.parametrize('status', [None, '', 'archived', 'DONE'])
    def test_an_absent_or_unrecognised_status_is_unknown(self, status):
        assert subject_state(status, None) is SubjectState.UNKNOWN


class TestMootClass:
    @pytest.mark.parametrize(
        ('agent_role', 'level'),
        [('orchestrator', 0), ('harness-orphan-reaper', 1)],
        ids=['filed-l0', 'promoted-l1'],
    )
    @pytest.mark.parametrize(
        'action',
        [DONE_STEP_COMMIT_SUGGESTED_ACTION, SCOPE_DIVERGENCE_SUGGESTED_ACTION],
    )
    def test_a_harness_filed_landing_action_is_landing_keyed(
        self, agent_role, level, action,
    ):
        record = _record(
            agent_role=agent_role, level=level, category='infra_issue',
            suggested_action=action,
        )

        assert moot_class(record, ALLOWLIST) is MootClass.LANDING_KEYED

    @pytest.mark.parametrize(
        'action',
        [DONE_STEP_COMMIT_SUGGESTED_ACTION, SCOPE_DIVERGENCE_SUGGESTED_ACTION],
    )
    def test_an_agent_copying_the_action_is_not_landing_keyed(self, action):
        record = _record(
            agent_role='implementer', category='infra_issue', suggested_action=action,
        )

        assert moot_class(record, ALLOWLIST) is MootClass.UNCOVERED

    def test_the_landing_action_needs_the_infra_issue_category(self):
        record = _record(
            category='design_concern',
            suggested_action=SCOPE_DIVERGENCE_SUGGESTED_ACTION,
        )

        assert moot_class(record, frozenset()) is MootClass.UNCOVERED

    @pytest.mark.parametrize('category', sorted(ALLOWLIST))
    def test_an_allowlisted_category_is_allowlisted(self, category):
        record = _record(agent_role='orchestrator-deterministic', category=category)

        assert moot_class(record, ALLOWLIST) is MootClass.ALLOWLISTED

    def test_the_allowlist_is_the_callers(self):
        record = _record(category='milestone_gate')

        assert moot_class(record, frozenset({'task_failure'})) is MootClass.UNCOVERED

    def test_allowlist_wins_over_info_severity(self):
        record = _record(category='task_failure', severity='info')

        assert moot_class(record, ALLOWLIST) is MootClass.ALLOWLISTED

    def test_info_outside_the_allowlist_is_info(self):
        record = _record(category='design_concern', severity='info')

        assert moot_class(record, ALLOWLIST) is MootClass.INFO

    @pytest.mark.parametrize('category', ['infra_issue', 'design_concern'])
    def test_anything_else_is_uncovered(self, category):
        record = _record(category=category, suggested_action='investigate_and_retry')

        assert moot_class(record, ALLOWLIST) is MootClass.UNCOVERED
