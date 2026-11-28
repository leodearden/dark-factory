"""The moot judge: when is an open escalation safe to close (task 3587)?

Pure tests over ``orchestrator.escalation_moot``: Escalation values and plain
task-row dicts in, structured enums out.  No queue, no scheduler, no harness.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
from escalation.classify import (
    DONE_STEP_COMMIT_SUGGESTED_ACTION,
    SCOPE_DIVERGENCE_SUGGESTED_ACTION,
)
from escalation.models import Escalation, cascade_resolved_by
from escalation.queue import index_pending_l2_parents
from shared.task_statuses import TaskStatus

from orchestrator.escalation_moot import (
    MOOTING_STATES,
    MootClass,
    MootEvidence,
    MootReason,
    SubjectState,
    Verdict,
    is_eligible,
    judge,
    moot_class,
    needs_landing_evidence,
    subject_state,
    successor_lookup_ids,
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


SWEEP_ROLE = 'harness-escalation-revalidation-sweep'
TERMINAL = (SubjectState.DONE, SubjectState.DONE_MERGED, SubjectState.CANCELLED)


def _evidence(
    state: SubjectState | None,
    *,
    task_id: str = '3587',
    successor_owned: frozenset[str] = frozenset(),
    pending: list[Escalation] | None = None,
) -> MootEvidence:
    return MootEvidence(
        subjects={} if state is None else {task_id: state},
        members={},
        pending_parents=index_pending_l2_parents(pending or []),
        successor_owned=successor_owned,
    )


def _amendment(agent_role: str) -> dict[str, Any]:
    return {
        'timestamp': '2026-11-28T00:00:00+00:00', 'agent_role': agent_role,
        'root_cause': '', 'summary': 'a ruling', 'detail': '', 'options': [],
    }


def _verdict(record: Escalation, evidence: MootEvidence) -> tuple[Verdict, MootReason]:
    result = judge(record, evidence, ALLOWLIST)
    return result.verdict, result.reason


class TestJudgeASingleRecord:
    @pytest.mark.parametrize('level', [1, 2])
    @pytest.mark.parametrize('state', [*TERMINAL, SubjectState.LANDED])
    def test_an_allowlisted_record_closes_on_a_settled_subject(self, level, state):
        result = judge(_record(level=level), _evidence(state), ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)
        assert result.subject_state is state

    @pytest.mark.parametrize('level', [1, 2])
    @pytest.mark.parametrize('state', [SubjectState.LIVE, SubjectState.UNKNOWN, None])
    def test_an_allowlisted_record_holds_on_a_live_subject(self, level, state):
        verdict = _verdict(_record(level=level), _evidence(state))

        assert verdict == (Verdict.HOLD, MootReason.SUBJECT_LIVE)

    def test_a_milestone_gate_closes_on_a_cancelled_carrier(self):
        gate = _record(
            level=2, agent_role='orchestrator-deterministic', category='milestone_gate',
        )

        verdict = _verdict(gate, _evidence(SubjectState.CANCELLED))

        assert verdict == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)

    @pytest.mark.parametrize(
        'record',
        [
            _record(category='infra_issue', suggested_action='investigate_and_retry'),
            _record(category='design_concern', level=2),
        ],
        ids=['infra-issue-l1', 'design-concern-l2'],
    )
    @pytest.mark.parametrize('state', [*TERMINAL, SubjectState.LANDED])
    def test_an_uncovered_record_is_flagged_never_closed(self, record, state):
        verdict = _verdict(record, _evidence(state))

        assert verdict == (Verdict.FLAG, MootReason.CLASS_NOT_COVERED)

    @pytest.mark.parametrize(
        'state', [SubjectState.DONE_MERGED, SubjectState.CANCELLED, SubjectState.LANDED],
    )
    def test_a_landing_keyed_record_closes_once_its_content_landed(self, state):
        record = _record(
            category='infra_issue', agent_role='harness-orphan-reaper',
            suggested_action=SCOPE_DIVERGENCE_SUGGESTED_ACTION,
        )

        assert _verdict(record, _evidence(state)) == (
            Verdict.CLOSE, MootReason.TERMINAL_SUBJECT,
        )

    def test_a_landing_keyed_record_is_flagged_on_unmerged_done(self):
        record = _record(
            category='infra_issue', suggested_action=DONE_STEP_COMMIT_SUGGESTED_ACTION,
        )

        assert _verdict(record, _evidence(SubjectState.DONE)) == (
            Verdict.FLAG, MootReason.STATE_NOT_MOOTING,
        )


class TestJudgeAnInfoRecord:
    @staticmethod
    def _info(**overrides: Any) -> Escalation:
        return _record(category='design_concern', severity='info', **overrides)

    def test_an_unowned_info_record_is_flagged(self):
        assert _verdict(self._info(), _evidence(SubjectState.DONE)) == (
            Verdict.FLAG, MootReason.INFO_UNOWNED,
        )

    @pytest.mark.parametrize('state', TERMINAL)
    def test_a_successor_owned_info_record_closes(self, state):
        record = self._info()

        verdict = _verdict(
            record, _evidence(state, successor_owned=frozenset({record.id})),
        )

        assert verdict == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)

    def test_a_human_ruled_info_record_closes(self):
        record = self._info(amendments=[_amendment('interactive')])

        assert _verdict(record, _evidence(SubjectState.DONE)) == (
            Verdict.CLOSE, MootReason.TERMINAL_SUBJECT,
        )

    @pytest.mark.parametrize('role', [SWEEP_ROLE, 'escalation-watcher-auto'])
    def test_an_automated_amendment_is_not_a_ruling(self, role):
        record = self._info(amendments=[_amendment(role)])

        assert _verdict(record, _evidence(SubjectState.DONE)) == (
            Verdict.FLAG, MootReason.INFO_UNOWNED,
        )

    def test_an_info_record_ignores_landing_evidence(self):
        record = self._info(amendments=[_amendment('interactive')])

        assert _verdict(record, _evidence(SubjectState.LANDED)) == (
            Verdict.HOLD, MootReason.SUBJECT_LIVE,
        )


class TestJudgeEligibility:
    @pytest.mark.parametrize('state', [*TERMINAL, SubjectState.LANDED])
    def test_an_l0_is_never_eligible(self, state):
        assert _verdict(_record(level=0), _evidence(state)) == (
            Verdict.HOLD, MootReason.NOT_ELIGIBLE,
        )

    @pytest.mark.parametrize('status', ['resolved', 'dismissed'])
    def test_a_closed_record_is_never_eligible(self, status):
        assert _verdict(_record(status=status), _evidence(SubjectState.DONE)) == (
            Verdict.HOLD, MootReason.NOT_ELIGIBLE,
        )

    def test_an_l1_with_a_pending_parent_defers_to_it(self):
        member = _record(id='esc-3587-1')
        parent = _record(id='esc-3587-2', level=2, members=['esc-3587-1'])

        verdict = _verdict(
            member, _evidence(SubjectState.CANCELLED, pending=[member, parent]),
        )

        assert verdict == (Verdict.HOLD, MootReason.DEFERRED_TO_PARENT)

    def test_a_parked_member_defers_to_its_parent_at_level_2(self):
        member = _record(id='esc-3587-1', level=2, resolution_action='park')
        parent = _record(id='esc-3587-2', level=2, members=['esc-3587-1'])

        verdict = _verdict(
            member, _evidence(SubjectState.CANCELLED, pending=[member, parent]),
        )

        assert verdict == (Verdict.HOLD, MootReason.DEFERRED_TO_PARENT)


def _member(esc_id: str, task_id: str, **overrides: Any) -> Escalation:
    return _record(id=esc_id, task_id=task_id, **overrides)


def _cluster(
    members: list[Escalation | tuple[str, None]],
    subjects: Mapping[str, SubjectState],
    *,
    l2: Escalation | None = None,
) -> tuple[Escalation, MootEvidence]:
    ids = [m[0] if isinstance(m, tuple) else m.id for m in members]
    parent = l2 if l2 is not None else _record(
        id='esc-T1-9', task_id='T1', level=2, members=ids,
    )
    by_id = {
        (m[0] if isinstance(m, tuple) else m.id): (None if isinstance(m, tuple) else m)
        for m in members
    }
    pending = [parent, *(m for m in by_id.values() if m is not None)]
    evidence = MootEvidence(
        subjects=dict(subjects),
        members=by_id,
        pending_parents=index_pending_l2_parents(pending),
        successor_owned=frozenset(),
    )
    return parent, evidence


class TestJudgeAClusterMemberByMember:
    def test_a_member_on_a_live_task_keeps_the_cluster_open(self):
        l2, evidence = _cluster(
            [_member('m1', 'T1'), _member('m2', 'T2')],
            {'T1': SubjectState.DONE, 'T2': SubjectState.LIVE},
        )

        result = judge(l2, evidence, ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.FLAG, MootReason.MEMBER_NOT_MOOT)
        assert result.blocking_members == ('m2',)

    def test_a_cluster_whose_every_member_is_moot_closes(self):
        l2, evidence = _cluster(
            [_member('m1', 'T1'), _member('m2', 'T2', category='stranded_blocked')],
            {'T1': SubjectState.DONE, 'T2': SubjectState.CANCELLED},
        )

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)

    def test_an_uncovered_member_keeps_the_cluster_open(self):
        l2, evidence = _cluster(
            [_member('m1', 'T1'), _member('m2', 'T1', category='infra_issue')],
            {'T1': SubjectState.DONE},
        )

        result = judge(l2, evidence, ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.FLAG, MootReason.MEMBER_NOT_MOOT)
        assert result.blocking_members == ('m2',)

    def test_an_unreadable_member_keeps_the_cluster_open(self):
        l2, evidence = _cluster(
            [_member('m1', 'T1'), ('m2', None)], {'T1': SubjectState.DONE},
        )

        result = judge(l2, evidence, ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.FLAG, MootReason.MEMBER_UNREADABLE)
        assert result.blocking_members == ('m2',)

    @pytest.mark.parametrize('status', ['resolved', 'dismissed'])
    def test_a_closed_member_holds_nothing(self, status):
        closed = _member('m2', 'T2', status=status, resolved_by='interactive')
        l2, evidence = _cluster(
            [_member('m1', 'T1'), closed],
            {'T1': SubjectState.DONE, 'T2': SubjectState.LIVE},
        )

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)

    def test_a_ruling_on_the_l2_covers_its_info_members(self):
        info = {'category': 'design_concern', 'severity': 'info'}
        l2 = _record(
            id='esc-T1-9', task_id='T1', level=2, members=['m1', 'm2'],
            amendments=[_amendment('interactive')], **info,
        )
        l2, evidence = _cluster(
            [_member('m1', 'T1', **info), _member('m2', 'T2', **info)],
            {'T1': SubjectState.DONE, 'T2': SubjectState.CANCELLED},
            l2=l2,
        )

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)


class TestJudgeACoParentOrphan:
    @staticmethod
    def _orphan(*, category: str, resolved_by: str) -> tuple[Escalation, MootEvidence]:
        member = _member(
            'esc-3713-9', '3713', status='dismissed', resolved_by=resolved_by,
        )
        l2 = _record(
            id='esc-3713-12', task_id='3713', level=2, category=category,
            members=['esc-3713-9'],
        )
        return _cluster([member], {}, l2=l2)

    @pytest.mark.parametrize('state', [SubjectState.LIVE, SubjectState.DONE, None])
    @pytest.mark.parametrize('category', ['design_concern', 'task_failure'])
    def test_an_l2_whose_members_a_sibling_closed_is_closed(self, state, category):
        l2, evidence = self._orphan(
            category=category, resolved_by=cascade_resolved_by('esc-3713-10'),
        )
        if state is not None:
            evidence = replace(evidence, subjects={'3713': state})

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.COPARENT_ORPHAN)

    @pytest.mark.parametrize(
        'resolved_by', ['interactive', cascade_resolved_by('esc-3713-12')],
        ids=['direct', 'own-cascade'],
    )
    def test_members_closed_otherwise_fall_through_to_the_subject_rules(
        self, resolved_by,
    ):
        l2, evidence = self._orphan(category='design_concern', resolved_by=resolved_by)
        live = replace(evidence, subjects={'3713': SubjectState.LIVE})

        assert _verdict(l2, live) == (Verdict.HOLD, MootReason.SUBJECT_LIVE)

    def test_one_pending_member_means_no_orphan(self):
        closed = _member(
            'm1', 'T1', status='dismissed', resolved_by=cascade_resolved_by('esc-x'),
        )
        l2, evidence = _cluster(
            [closed, _member('m2', 'T2')], {'T1': SubjectState.LIVE, 'T2': SubjectState.LIVE},
        )

        assert _verdict(l2, evidence) == (Verdict.HOLD, MootReason.SUBJECT_LIVE)

    def test_an_l2_with_no_members_is_never_an_orphan(self):
        l2 = _record(id='esc-T1-9', task_id='T1', level=2, category='design_concern')
        _, evidence = _cluster([], {'T1': SubjectState.LIVE}, l2=l2)

        assert _verdict(l2, evidence) == (Verdict.HOLD, MootReason.SUBJECT_LIVE)


def _pin() -> dict[str, Any]:
    return {
        'pin_declared_by': ['task-3546-second-deviation-notice'],
        'pin_declared_reason': 'a specimen relies on it',
    }


class TestJudgeDeclaredPins:
    """A close a declared pin forbids is a flag (escalation/declared_pins.py)."""

    def test_a_pinned_record_on_a_mooting_subject_is_flagged(self):
        record = _record(**_pin())

        result = judge(record, _evidence(SubjectState.DONE), ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.FLAG, MootReason.DECLARED_PIN)
        assert result.blocking_members == (record.id,)

    def test_a_pinned_record_on_a_live_subject_is_left_alone(self):
        assert _verdict(_record(**_pin()), _evidence(SubjectState.LIVE)) == (
            Verdict.HOLD, MootReason.SUBJECT_LIVE,
        )

    def test_a_pinned_member_keeps_its_cluster_open(self):
        l2, evidence = _cluster(
            [_member('m1', 'T1'), _member('m2', 'T2', **_pin())],
            {'T1': SubjectState.DONE, 'T2': SubjectState.CANCELLED},
        )

        result = judge(l2, evidence, ALLOWLIST)

        assert (result.verdict, result.reason) == (Verdict.FLAG, MootReason.DECLARED_PIN)
        assert result.blocking_members == ('m2',)

    def test_a_closed_members_pin_blocks_nothing(self):
        closed = _member('m2', 'T2', status='dismissed', resolved_by='interactive', **_pin())
        l2, evidence = _cluster(
            [_member('m1', 'T1'), closed],
            {'T1': SubjectState.DONE, 'T2': SubjectState.LIVE},
        )

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)

    def test_a_pinned_co_parent_orphan_is_flagged(self):
        member = _member(
            'esc-3713-9', '3713', status='dismissed',
            resolved_by=cascade_resolved_by('esc-3713-10'),
        )
        l2 = _record(
            id='esc-3713-12', task_id='3713', level=2, category='design_concern',
            members=['esc-3713-9'], **_pin(),
        )
        l2, evidence = _cluster([member], {}, l2=l2)

        assert _verdict(l2, evidence) == (Verdict.FLAG, MootReason.DECLARED_PIN)


class TestEvidencePolicy:
    """What evidence the sweep must fetch is the judge's policy, stated once."""

    @pytest.mark.parametrize(
        ('record', 'eligible'),
        [
            (_record(level=1), True),
            (_record(level=2), True),
            (_record(level=0), False),
            (_record(level=2, status='dismissed'), False),
        ],
        ids=['pending-l1', 'pending-l2', 'pending-l0', 'dismissed-l2'],
    )
    def test_is_eligible(self, record, eligible):
        assert is_eligible(record) is eligible

    @pytest.mark.parametrize('status', [*TaskStatus, None, 'bogus'])
    def test_the_landing_gate_agrees_with_the_derivation(self, status):
        assert needs_landing_evidence(status) == (
            subject_state(status, None, landed=True) is SubjectState.LANDED
        )

    @pytest.mark.parametrize(
        ('status', 'needed'),
        [
            ('in-progress', True), ('blocked', True), ('pending', False),
            ('deferred', False), ('done', False), ('cancelled', False),
        ],
    )
    def test_landing_evidence_is_needed_only_for_running_subjects(self, status, needed):
        assert needs_landing_evidence(status) is needed

    @staticmethod
    def _info(**overrides: Any) -> Escalation:
        return _record(category='design_concern', severity='info', **overrides)

    @staticmethod
    def _lookup(
        record: Escalation, subjects: Mapping[str, SubjectState],
        members: Mapping[str, Escalation | None] | None = None,
    ) -> tuple[str, ...]:
        return successor_lookup_ids(
            record, subjects=subjects, members=members or {}, allowlist=ALLOWLIST,
        )

    @pytest.mark.parametrize('state', list(SubjectState))
    def test_an_info_l1_is_looked_up_on_the_states_that_moot_info(self, state):
        record = self._info()
        expected = (record.id,) if state in MOOTING_STATES[MootClass.INFO] else ()

        assert self._lookup(record, {record.task_id: state}) == expected

    def test_an_info_l1_on_a_done_subject_is_looked_up(self):
        record = self._info()

        assert self._lookup(record, {'3587': SubjectState.DONE}) == (record.id,)

    def test_an_info_l1_on_a_live_subject_is_not_looked_up(self):
        assert self._lookup(self._info(), {'3587': SubjectState.LIVE}) == ()

    def test_a_non_info_allowlisted_l1_is_not_looked_up(self):
        assert self._lookup(_record(), {'3587': SubjectState.DONE}) == ()

    @staticmethod
    def _allowlisted_l2_over_an_info_member(
        member_state: SubjectState,
    ) -> tuple[Escalation, dict[str, SubjectState], dict[str, Escalation | None]]:
        member = _member('m1', 'T2', category='design_concern', severity='info')
        l2 = _record(id='esc-T1-9', task_id='T1', level=2, members=['m1', 'gone'])
        subjects = {'T1': SubjectState.DONE, 'T2': member_state}
        return l2, subjects, {'m1': member, 'gone': None}

    def test_an_info_member_on_a_done_task_puts_the_cluster_up_for_lookup(self):
        l2, subjects, members = self._allowlisted_l2_over_an_info_member(SubjectState.DONE)

        ids = self._lookup(l2, subjects, members)

        assert ids == ('esc-T1-9', 'm1')
        assert 'gone' not in ids, 'an unreadable member cannot be looked up'

    def test_an_info_member_on_a_live_task_needs_no_lookup(self):
        l2, subjects, members = self._allowlisted_l2_over_an_info_member(SubjectState.LIVE)

        assert self._lookup(l2, subjects, members) == ()

    def test_the_looked_up_ids_are_the_ones_the_judge_reads(self):
        member = _member('m1', 'T2', category='design_concern', severity='info')
        l2 = _record(id='esc-T1-9', task_id='T1', level=2, members=['m1'])
        subjects = {'T1': SubjectState.DONE, 'T2': SubjectState.DONE}
        members = {'m1': member}

        evidence = MootEvidence(
            subjects=subjects,
            members=members,
            pending_parents=index_pending_l2_parents([l2, member]),
            successor_owned=frozenset(self._lookup(l2, subjects, members)),
        )

        assert _verdict(l2, evidence) == (Verdict.CLOSE, MootReason.TERMINAL_SUBJECT)
