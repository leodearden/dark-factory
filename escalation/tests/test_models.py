"""Tests for escalation data model — BORN_AT_L2_SEVERITIES constant, level field, and L2 cluster fields."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from shared.cancel_dispositions import (
    ChildRelation,
    ChildRow,
    DispositionSource,
    RepointDisposition,
    children_to_json,
    parse_children,
    qualified_task_ref,
    rows_to_json,
    stamp_entry,
)
from shared.task_statuses import TaskStatus

from escalation.models import (
    BORN_AT_L2_SEVERITIES,
    KNOWN_SEVERITIES,
    RESOLUTION_CLASSES,
    SEVERITY_RANK,
    Amendment,
    DeliveredCheckOwner,
    Escalation,
    EvidenceEntry,
    EwaRateTripFacts,
    IndexHealthState,
    LateResolution,
    ParkStopTripFacts,
    RetryCapTripFacts,
    ReviewDueState,
    TaskMetaGcFailureFacts,
    TrainState,
    max_severity,
    normalised_severity,
)


class TestBornAtL2Severities:
    """BORN_AT_L2_SEVERITIES constant is defined, typed correctly, and contains expected values."""

    def test_constant_is_frozenset(self):
        """BORN_AT_L2_SEVERITIES is a frozenset."""
        assert isinstance(BORN_AT_L2_SEVERITIES, frozenset)

    def test_constant_contains_critical(self):
        """BORN_AT_L2_SEVERITIES contains 'critical'."""
        assert 'critical' in BORN_AT_L2_SEVERITIES

    def test_constant_contains_urgent(self):
        """BORN_AT_L2_SEVERITIES contains 'urgent'."""
        assert 'urgent' in BORN_AT_L2_SEVERITIES

    def test_constant_contains_exactly_critical_and_urgent(self):
        """BORN_AT_L2_SEVERITIES contains exactly {'critical', 'urgent'} — no extras."""
        assert frozenset({'critical', 'urgent'}) == BORN_AT_L2_SEVERITIES


class TestNormalisedSeverity:
    """The one severity normalisation every severity classifier compares against."""

    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [
            ('info', 'info'),
            (' Info ', 'info'),
            ('BLOCKING', 'blocking'),
            ('', ''),
            (None, ''),
        ],
    )
    def test_folds_case_whitespace_and_null(self, raw: str | None, expected: str):
        assert normalised_severity(raw) == expected


class TestEscalationLevelDefault:
    """Escalation default level is 0."""

    def test_default_level_is_zero(self):
        """Escalation() has level=0 by default."""
        esc = Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='implementer',
            severity='blocking',
            category='scope_violation',
            summary='default level test',
        )
        assert esc.level == 0


class TestEscalationLevelRoundTrip:
    """Escalation(level=2) round-trips correctly through to_dict/from_dict and to_json/from_json."""

    def _make_l2_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='implementer',
            severity='critical',
            category='scope_violation',
            summary='level=2 round-trip test',
            level=2,
        )

    def test_level2_preserved_in_to_dict(self):
        """Escalation(level=2).to_dict() preserves level=2."""
        esc = self._make_l2_esc()
        d = esc.to_dict()
        assert d['level'] == 2

    def test_level2_preserved_in_from_dict(self):
        """Escalation.from_dict(esc.to_dict()) round-trips level=2."""
        esc = self._make_l2_esc()
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.level == 2

    def test_level2_preserved_in_to_json(self):
        """Escalation(level=2).to_json() contains level=2 in the serialised output."""
        esc = self._make_l2_esc()
        import json
        d = json.loads(esc.to_json())
        assert d['level'] == 2

    def test_level2_preserved_in_from_json(self):
        """Escalation.from_json(esc.to_json()) round-trips level=2."""
        esc = self._make_l2_esc()
        restored = Escalation.from_json(esc.to_json())
        assert restored.level == 2


class TestL2Fields:
    """Escalation dataclass has L2 cluster fields: members, root_cause, options."""

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster test',
        )

    # --- Default values ---

    def test_members_defaults_to_empty_list(self):
        """Escalation() has members=[] by default."""
        esc = self._make_base_esc()
        assert esc.members == []

    def test_root_cause_defaults_to_empty_string(self):
        """Escalation() has root_cause='' by default."""
        esc = self._make_base_esc()
        assert esc.root_cause == ''

    def test_options_defaults_to_empty_list(self):
        """Escalation() has options=[] by default."""
        esc = self._make_base_esc()
        assert esc.options == []

    def test_default_members_is_mutable_and_independent(self):
        """Two Escalation instances do not share the same members list (default_factory)."""
        esc1 = self._make_base_esc()
        esc2 = self._make_base_esc()
        esc1.members.append('esc-x-1')
        assert esc2.members == [], 'Default members lists must be independent (field uses default_factory)'

    def test_default_options_is_mutable_and_independent(self):
        """Two Escalation instances do not share the same options list (default_factory)."""
        esc1 = self._make_base_esc()
        esc2 = self._make_base_esc()
        esc1.options.append('A: some option')
        assert esc2.options == [], 'Default options lists must be independent (field uses default_factory)'

    # --- to_dict round-trips ---

    def test_members_roundtrip_via_to_dict_from_dict(self):
        """Escalation(members=[...]).to_dict()/from_dict() preserves members list."""
        esc = Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='test',
            level=2,
            members=['esc-l1-1', 'esc-l1-2'],
            root_cause='bad merge',
            options=['A: rollback', 'B: fix forward'],
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.members == ['esc-l1-1', 'esc-l1-2']
        assert restored.root_cause == 'bad merge'
        assert restored.options == ['A: rollback', 'B: fix forward']

    def test_members_roundtrip_via_to_json_from_json(self):
        """Escalation(members=[...]).to_json()/from_json() preserves members list."""
        esc = Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='test',
            level=2,
            members=['esc-l1-3'],
            root_cause='repeated timeout',
            options=['A: disable', 'B: add retry', 'C: alert on-call'],
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.members == ['esc-l1-3']
        assert restored.root_cause == 'repeated timeout'
        assert restored.options == ['A: disable', 'B: add retry', 'C: alert on-call']

    def test_empty_defaults_serialise_to_json(self):
        """Default-valued L2 fields appear in the serialised JSON (empty list / empty str)."""
        esc = self._make_base_esc()
        d = json.loads(esc.to_json())
        assert 'members' in d, "to_json() must include 'members' key"
        assert 'root_cause' in d, "to_json() must include 'root_cause' key"
        assert 'options' in d, "to_json() must include 'options' key"
        assert d['members'] == []
        assert d['root_cause'] == ''
        assert d['options'] == []

    def test_old_json_without_l2_fields_deserialises_to_defaults(self):
        """from_json() on a pre-L2 JSON blob (missing members/root_cause/options) returns defaults.

        This validates that old on-disk files (written before the L2 fields were added)
        deserialise correctly without migration — new fields default to [] / ''.
        """
        # Build a dict without the L2 fields and serialise it
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'old-format escalation',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            # NOTE: members, root_cause, options are absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.members == [], f"Expected members=[], got {restored.members!r}"
        assert restored.root_cause == '', f"Expected root_cause='', got {restored.root_cause!r}"
        assert restored.options == [], f"Expected options=[], got {restored.options!r}"


class TestEscalationTrainState:
    """Escalation dataclass has a train_state field (PRD § 9.8 park-prefix derail context)."""

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-103-0001',
            task_id='103',
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='train member blocked',
        )

    # --- (a) default is None ---

    def test_train_state_default_is_none(self):
        """Escalation constructed without train_state has train_state=None."""
        esc = self._make_base_esc()
        assert esc.train_state is None

    # --- (b) round-trip ---

    def test_train_state_round_trip_via_to_dict_from_dict(self):
        """train_state dict is preserved through to_dict() / from_dict()."""
        ts: TrainState = {'id': 'T1', 'order': 2, 'parked_members': ['101', '102'], 'failing_member': '103'}
        esc = Escalation(
            id='esc-task-103-0001',
            task_id='103',
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='train member blocked',
            level=1,
            train_state=ts,
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.train_state == ts

    def test_train_state_round_trip_via_to_json_from_json(self):
        """train_state dict is preserved through to_json() / from_json()."""
        ts: TrainState = {'id': 'T1', 'order': 2, 'parked_members': ['101', '102'], 'failing_member': '103'}
        esc = Escalation(
            id='esc-task-103-0001',
            task_id='103',
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='train member blocked',
            level=1,
            train_state=ts,
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.train_state == ts

    def test_train_state_appears_in_to_json_output(self):
        """train_state is serialised (not silently dropped) when set."""
        ts: TrainState = {'id': 'T1', 'order': 2, 'parked_members': ['101'], 'failing_member': '103'}
        esc = Escalation(
            id='esc-task-103-0001',
            task_id='103',
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='train member blocked',
            train_state=ts,
        )
        d = json.loads(esc.to_json())
        assert 'train_state' in d
        assert d['train_state'] == ts

    # --- (c) legacy JSON backward compat ---

    def test_from_dict_legacy_json_omits_train_state(self):
        """from_json() on JSON without train_state key returns train_state=None (backward compat)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without train_state',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            # NOTE: train_state is intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.train_state is None, (
            f"Expected train_state=None for legacy JSON, got {restored.train_state!r}"
        )


class TestEscalationIndexHealthField:
    """Escalation carries a structured index_health payload (task 3709, PRD δ D8+D11).

    A `recon_missing_index` escalation must expose the drifted graph and the
    missing index specs as FIRST-CLASS FIELDS (INV-2), so no consumer parses
    `summary`/`detail` prose to recover a fact the emitter had in a variable.
    These three properties are exactly what the additive zero-migration
    precedent (`train_state`, `granted_files`) relies on.
    """

    def _make_base_esc(self, **kwargs) -> Escalation:
        # Annotated dict[str, Any]: without it the literal infers as
        # dict[str, str], and the ** unpack then reports every non-str field
        # (level, index_health, evidence, ...) as a type error.
        base: dict[str, Any] = {
            'id': 'esc-graph:dark_factory-0001',
            'task_id': 'graph:dark_factory',
            'agent_role': 'reconciliation-index-drift',
            'severity': 'blocking',
            'category': 'recon_missing_index',
            'summary': 'graph dark_factory is missing 3 expected indices',
        }
        base.update(kwargs)
        return Escalation(**base)

    # --- (a) default is None ---

    def test_index_health_default_is_none(self):
        """Escalation constructed without index_health has index_health=None."""
        esc = self._make_base_esc()
        assert esc.index_health is None

    def test_index_health_default_is_none_in_to_dict(self):
        """to_dict() surfaces the None default rather than dropping the key."""
        esc = self._make_base_esc()
        d = esc.to_dict()
        assert 'index_health' in d
        assert d['index_health'] is None

    # --- (b) round-trip with nested lists preserved ---

    def test_index_health_round_trip_via_to_dict_from_dict(self):
        """index_health payload is preserved through to_dict() / from_dict()."""
        ih: IndexHealthState = {
            'group_id': 'dark_factory',
            'missing': [['Entity', 'NODE', 'name', 'RANGE']],
            'unexpected': [],
            'expected_total': 38,
        }
        esc = self._make_base_esc(level=1, index_health=ih)
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.index_health == ih

    def test_index_health_round_trip_via_to_json_from_json(self):
        """index_health survives JSON serialisation with nested lists intact.

        Specs are carried as JSON LISTS (not tuples) precisely so the on-disk
        record round-trips identically — a tuple would come back as a list and
        break equality for any consumer that compares payloads.
        """
        ih: IndexHealthState = {
            'group_id': 'dark_factory',
            'missing': [['Entity', 'NODE', 'name', 'RANGE']],
            'unexpected': [],
            'expected_total': 38,
        }
        esc = self._make_base_esc(level=1, index_health=ih)
        restored = Escalation.from_json(esc.to_json())
        assert restored.index_health == ih
        assert restored.index_health is not None
        assert restored.index_health['missing'] == [['Entity', 'NODE', 'name', 'RANGE']]
        assert restored.to_json() == esc.to_json()

    def test_index_health_appears_in_to_json_output(self):
        """index_health is serialised (not silently dropped) when set."""
        ih: IndexHealthState = {
            'group_id': 'dark_factory',
            'missing': [['Entity', 'NODE', 'name', 'RANGE'], ['Episodic', 'NODE', 'uuid', 'RANGE']],
            'unexpected': [['Entity', 'NODE', 'custom_field', 'RANGE']],
            'expected_total': 38,
        }
        esc = self._make_base_esc(index_health=ih)
        d = json.loads(esc.to_json())
        assert 'index_health' in d
        assert d['index_health'] == ih
        assert d['index_health']['group_id'] == 'dark_factory'
        assert len(d['index_health']['missing']) == 2

    # --- (c) legacy JSON backward compat (zero migration) ---

    def test_from_dict_legacy_json_omits_index_health(self):
        """from_json() on JSON without index_health returns None (backward compat).

        The `__dataclass_fields__` filter in from_dict is what makes the field
        additive: pre-3709 records on disk deserialise unchanged, no migration.
        """
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without index_health',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            # NOTE: index_health is intentionally absent
        }
        restored = Escalation.from_json(json.dumps(old_dict))
        assert restored.index_health is None, (
            f'Expected index_health=None for legacy JSON, got {restored.index_health!r}'
        )


class TestEscalationDeliveredCheckOwnerField:
    """Escalation carries the failing delivered check's owner as data (task 7514).

    A `dependency_capability` record's task is the blocked DEPENDENT; the
    check belongs to the dependency named here. Same additive zero-migration
    contract as `index_health`.
    """

    _OWNER: DeliveredCheckOwner = {
        'task_id': '5405',
        'check_name': 'pattern-module-substrate',
        'sidecar': {
            'path': 'docs/prds/v0_6/eradicate-silent-undef.capability-manifest.yaml',
            'on_main': 'declares',
        },
    }
    _OWNER_WITHOUT_SIDECAR: DeliveredCheckOwner = {
        'task_id': '6371',
        'check_name': 'x-cap',
        'sidecar': None,
    }

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-5542-0001',
            'task_id': '5542',
            'agent_role': 'orchestrator-scheduler',
            'severity': 'critical',
            'category': 'dependency_capability',
            'summary': 'DEP_CAPABILITY_NOT_DELIVERED: task 5542 - dep 5405 done',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_default_is_none_and_surfaces_in_to_dict(self):
        esc = self._make_base_esc()
        assert esc.delivered_check_owner is None
        assert esc.to_dict()['delivered_check_owner'] is None

    @pytest.mark.parametrize('owner', [_OWNER, _OWNER_WITHOUT_SIDECAR])
    def test_round_trip_via_to_dict_from_dict(self, owner):
        esc = self._make_base_esc(delivered_check_owner=owner)
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.delivered_check_owner == owner

    @pytest.mark.parametrize('owner', [_OWNER, _OWNER_WITHOUT_SIDECAR])
    def test_round_trip_via_to_json_from_json(self, owner):
        esc = self._make_base_esc(delivered_check_owner=owner)
        restored = Escalation.from_json(esc.to_json())
        assert restored.delivered_check_owner == owner
        assert restored.to_json() == esc.to_json()

    def test_legacy_json_without_the_key_deserialises_to_none(self):
        payload = self._make_base_esc().to_dict()
        del payload['delivered_check_owner']
        restored = Escalation.from_json(json.dumps(payload))
        assert restored.delivered_check_owner is None


class TestEscalationRuledByHumanField:
    """Escalation carries the caller's human-ruling assertion (plans/instruments-honesty-prd.md decision 9).

    Same additive zero-migration contract as `delivered_check_owner`.
    """

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-8562-0001',
            'task_id': '8562',
            'agent_role': 'orchestrator',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'test escalation for ruled_by_human',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_default_is_none_and_surfaces_in_to_dict(self):
        esc = self._make_base_esc()
        assert esc.ruled_by_human is None
        assert esc.to_dict()['ruled_by_human'] is None

    @pytest.mark.parametrize('flag', [True, False])
    def test_round_trip_via_to_dict_from_dict_keeps_the_bool(self, flag):
        esc = self._make_base_esc(ruled_by_human=flag)
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.ruled_by_human is flag

    @pytest.mark.parametrize('flag', [True, False])
    def test_round_trip_via_to_json_from_json_keeps_the_bool(self, flag):
        esc = self._make_base_esc(ruled_by_human=flag)
        restored = Escalation.from_json(esc.to_json())
        assert restored.ruled_by_human is flag
        assert restored.to_json() == esc.to_json()

    def test_legacy_json_without_the_key_deserialises_to_none(self):
        payload = self._make_base_esc().to_dict()
        del payload['ruled_by_human']
        restored = Escalation.from_json(json.dumps(payload))
        assert restored.ruled_by_human is None


class TestReviewDueField:
    """Escalation carries the human gate's review_due payload (PRD
    completion-driven-triggers C4). Same additive zero-migration contract as
    `index_health`."""

    _FINAL: ReviewDueState = {
        'skill': 'review',
        'project_id': 'dark_factory',
        'project_root': '/home/leo/src/dark-factory',
        'run_id': 'review-dark_factory-20261004',
        'human_gate_task_id': '42',
        'completion_gate_task_id': '41',
        'verdict': {'verdict': 'pass', 'share': 0.75, 'by_priority': {'high': [3, 1, 0]}},
        'fired_at': '2026-10-05T00:00:00+00:00',
        'launched_from': 'esc-42-1',
    }
    _INTERIM: ReviewDueState = {
        **_FINAL,
        'completion_gate_task_id': None,
        'verdict': None,
    }

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-42-1',
            'task_id': '42',
            'agent_role': 'orchestrator-deterministic',
            'severity': 'critical',
            'category': 'review_due',
            'summary': 'Run /review on dark_factory (review-dark_factory-20261004 landed)',
            'level': 2,
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_default_is_none_and_surfaces_in_to_dict(self):
        esc = self._make_base_esc()
        assert esc.review_due is None
        d = esc.to_dict()
        assert 'review_due' in d
        assert d['review_due'] is None

    @pytest.mark.parametrize('payload', [_FINAL, _INTERIM], ids=['final', 'interim'])
    def test_round_trip_via_to_dict_from_dict(self, payload):
        esc = self._make_base_esc(review_due=payload)
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.review_due == payload

    @pytest.mark.parametrize('payload', [_FINAL, _INTERIM], ids=['final', 'interim'])
    def test_round_trip_via_to_json_from_json(self, payload):
        esc = self._make_base_esc(review_due=payload)
        restored = Escalation.from_json(esc.to_json())
        assert restored.review_due == payload
        assert restored.to_json() == esc.to_json()

    def test_legacy_json_without_the_key_deserialises_to_none(self):
        payload = self._make_base_esc().to_dict()
        del payload['review_due']
        restored = Escalation.from_json(json.dumps(payload))
        assert restored.review_due is None

_EWA_RATE_TRIP: EwaRateTripFacts = {
    'ewa': 73.59,
    'threshold': 24.6,
    'ratio': 82.0,
    'window_secs': 3600.0,
    'dones_in_window': 1,
    'submissions_in_step': 82,
    'dominant_category': {
        'category': 'retry_cap_exhausted',
        'count': 22,
        'total': 29,
        'top_cause': {'cause': 'warm_lane_steal_failed', 'count': 22},
    },
}

_EWA_RATE_TRIP_EMPTY_WINDOW: EwaRateTripFacts = {
    'ewa': 30.5,
    'threshold': 24.6,
    'ratio': 30.0,
    'window_secs': 600.0,
    'dones_in_window': 0,
    'submissions_in_step': 30,
    'dominant_category': None,
}

_PARK_STOP_TRIP: ParkStopTripFacts = {
    'blocked_in_window': 15,
    'window_secs': 3600.0,
    'threshold': 15,
}


class TestEscalationTripFactsFields:
    """A non-halting pause detector's escalation carries its trip facts as fields.

    PRD scheduler-pause-halt-retirement §6 invariant 5 (INV-2): no consumer
    scrapes prose for a number the detector held in a variable.
    """

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-orchestrator-0001',
            'task_id': 'orchestrator',
            'agent_role': 'orchestrator',
            'severity': 'blocking',
            'category': 'task_failure',
            'summary': 'pause detector tripped',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_both_default_to_none_and_serialise_as_none(self):
        esc = self._make_base_esc()

        assert esc.ewa_rate_trip is None
        assert esc.park_stop_trip is None
        d = esc.to_dict()
        assert d['ewa_rate_trip'] is None
        assert d['park_stop_trip'] is None

    def test_ewa_rate_trip_round_trips_with_numeric_types(self):
        esc = self._make_base_esc(ewa_rate_trip=_EWA_RATE_TRIP)

        restored = Escalation.from_json(esc.to_json())

        assert restored.ewa_rate_trip == _EWA_RATE_TRIP
        assert restored.ewa_rate_trip is not None
        assert type(restored.ewa_rate_trip['dones_in_window']) is int
        assert type(restored.ewa_rate_trip['submissions_in_step']) is int
        assert type(restored.ewa_rate_trip['window_secs']) is float
        assert type(restored.ewa_rate_trip['ewa']) is float

    @pytest.mark.parametrize(
        'facts', [_EWA_RATE_TRIP, _EWA_RATE_TRIP_EMPTY_WINDOW],
        ids=['dominant-category', 'empty-window'],
    )
    def test_ewa_rate_trip_round_trips_its_dominant_category(self, facts):
        esc = self._make_base_esc(ewa_rate_trip=facts)

        assert Escalation.from_json(esc.to_json()).ewa_rate_trip == facts

    def test_park_stop_trip_round_trips_with_numeric_types(self):
        esc = self._make_base_esc(park_stop_trip=_PARK_STOP_TRIP)

        restored = Escalation.from_json(esc.to_json())

        assert restored.park_stop_trip == _PARK_STOP_TRIP
        assert restored.park_stop_trip is not None
        assert type(restored.park_stop_trip['blocked_in_window']) is int
        assert type(restored.park_stop_trip['threshold']) is int
        assert type(restored.park_stop_trip['window_secs']) is float

    def test_legacy_json_without_either_key_reads_none(self):
        legacy = self._make_base_esc().to_dict()
        del legacy['ewa_rate_trip']
        del legacy['park_stop_trip']

        restored = Escalation.from_json(json.dumps(legacy))

        assert restored.ewa_rate_trip is None
        assert restored.park_stop_trip is None


_TASK_META_GC_FAILURE: TaskMetaGcFailureFacts = {
    'reclaimed': 3,
    'consecutive_failed_passes': 2,
    'threshold': 2,
    'failed_total': 2,
    'failed': [
        {
            'kind': 'remove',
            'path': '/b/.task-meta/task-5/reviews',
            'errno': 13,
            'reason': 'Permission denied',
        },
        {'kind': 'status_read', 'path': '/b/.task-meta/task-6', 'errno': None, 'reason': 'fm down'},
    ],
}


class TestEscalationTaskMetaGcFailureField:
    """The task-meta GC sweep's failure escalation carries its facts as a field (INV-2)."""

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-__task_meta_gc__-0001',
            'task_id': '__task_meta_gc__',
            'agent_role': 'orchestrator',
            'severity': 'blocking',
            'category': 'infra_issue',
            'summary': 'task-meta gc: 2 consecutive passes failed',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_defaults_to_none_and_serialises_as_none(self):
        esc = self._make_base_esc()

        assert esc.task_meta_gc_failure is None
        assert esc.to_dict()['task_meta_gc_failure'] is None

    def test_round_trips_with_errno_types(self):
        esc = self._make_base_esc(task_meta_gc_failure=_TASK_META_GC_FAILURE)

        restored = Escalation.from_json(esc.to_json())

        assert restored.task_meta_gc_failure == _TASK_META_GC_FAILURE
        assert restored.task_meta_gc_failure is not None
        failed = restored.task_meta_gc_failure['failed']
        assert type(failed[0]['errno']) is int
        assert failed[1]['errno'] is None

    def test_legacy_json_without_the_key_reads_none(self):
        legacy = self._make_base_esc().to_dict()
        del legacy['task_meta_gc_failure']

        restored = Escalation.from_json(json.dumps(legacy))

        assert restored.task_meta_gc_failure is None


_RETRY_CAP_TRIP: RetryCapTripFacts = {
    'requeue_cause': 'warm_lane_steal_failed',
    'cap': 3,
    'requeue_count': 3,
}


class TestRetryCapTripFactsField:
    """A retry_cap_exhausted escalation carries the cap trip's facts as fields.

    INV-2: the requeue cause that tripped the cap is a structured value, so the
    EWA storm annotation never scrapes the summary prose for it.
    """

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-t1-0001',
            'task_id': 't1',
            'agent_role': 'orchestrator',
            'severity': 'blocking',
            'category': 'retry_cap_exhausted',
            'summary': 'retry cap exhausted',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_defaults_to_none_and_serialises_as_none(self):
        esc = self._make_base_esc()

        assert esc.retry_cap_trip is None
        assert esc.to_dict()['retry_cap_trip'] is None

    def test_round_trips_with_field_types(self):
        esc = self._make_base_esc(retry_cap_trip=_RETRY_CAP_TRIP)

        restored = Escalation.from_json(esc.to_json())

        assert restored.retry_cap_trip == _RETRY_CAP_TRIP
        assert restored.retry_cap_trip is not None
        assert type(restored.retry_cap_trip['cap']) is int
        assert type(restored.retry_cap_trip['requeue_count']) is int
        assert type(restored.retry_cap_trip['requeue_cause']) is str

    def test_legacy_json_without_the_key_reads_none(self):
        legacy = self._make_base_esc().to_dict()
        del legacy['retry_cap_trip']

        restored = Escalation.from_json(json.dumps(legacy))

        assert restored.retry_cap_trip is None


_CANCEL_PARENT = 5869
_CANCEL_PROJECT = 'dark_factory'


def _cancel_child_row() -> ChildRow:
    return ChildRow(
        id=6905,
        project_id=_CANCEL_PROJECT,
        title='repoint me',
        status=TaskStatus.PENDING,
        relation=ChildRelation.DEPENDENT,
        declared_files_total=2,
        declared_files_missing_from_main=('a.py',),
        declared_files_missing_from_main_total=1,
        depends_on_superseder=False,
        named_superseder=False,
        has_live_children=False,
        existing_disposition=stamp_entry(
            RepointDisposition(onto=(8032,)),
            parent=qualified_task_ref(_CANCEL_PROJECT, _CANCEL_PARENT),
            stamped_at=datetime(2026, 11, 3, 12, 0, tzinfo=UTC),
            stamped_by='claude-x',
            source=DispositionSource.CANCELLER,
        ),
    )


def _parse_cancel_children(raw: object):
    return parse_children(raw, parent_id=_CANCEL_PARENT, parent_project_id=_CANCEL_PROJECT)


class TestEscalationCancelChildrenFields:
    """A cancel-with-children residue or abandon record carries the contract as plain JSON.

    plans/cancel-with-children-prd.md §4.11-§4.12: the rows and the map cross this record's
    JSON boundary through shared.cancel_dispositions' one serializer each, and re-validate.
    """

    def _make_base_esc(self, **kwargs) -> Escalation:
        base: dict[str, Any] = {
            'id': 'esc-5869-1',
            'task_id': str(_CANCEL_PARENT),
            'agent_role': 'reconciliation',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'cancelled parent left live children',
        }
        base.update(kwargs)
        return Escalation(**base)

    def test_all_three_default_to_none_and_serialise_as_none(self):
        esc = self._make_base_esc()

        assert (esc.cancel_children, esc.children, esc.superseded_by) == (None, None, None)
        d = esc.to_dict()
        assert (d['cancel_children'], d['children'], d['superseded_by']) == (None, None, None)

    def test_cancel_children_rows_round_trip_and_revalidate(self):
        row = _cancel_child_row()
        esc = self._make_base_esc(cancel_children=rows_to_json([row]))

        restored = Escalation.from_json(esc.to_json())

        assert restored.cancel_children == rows_to_json([row])
        assert restored.cancel_children is not None
        assert ChildRow.model_validate(restored.cancel_children[0]) == row

    def test_children_map_round_trips_and_reparses(self):
        parsed = _parse_cancel_children(
            {
                '6905': {'action': 'repoint', 'onto': [8032]},
                'reify:44': {'action': 'repoint', 'onto': [8033]},
            }
        )
        esc = self._make_base_esc(children=children_to_json(parsed))

        restored = Escalation.from_json(esc.to_json())

        assert restored.children is not None
        assert _parse_cancel_children(restored.children) == parsed

    def test_superseded_by_round_trips_as_ints(self):
        esc = self._make_base_esc(superseded_by=[8032, 8033])

        restored = Escalation.from_json(esc.to_json())

        assert restored.superseded_by == [8032, 8033]
        assert restored.superseded_by is not None
        assert all(type(task_id) is int for task_id in restored.superseded_by)

    def test_legacy_json_without_the_three_keys_reads_none(self):
        legacy = self._make_base_esc().to_dict()
        for key in ('cancel_children', 'children', 'superseded_by'):
            del legacy[key]

        restored = Escalation.from_json(json.dumps(legacy))

        assert (restored.cancel_children, restored.children, restored.superseded_by) == (
            None,
            None,
            None,
        )


class TestEscalationResolutionAction:
    """Escalation dataclass has a resolution_action field (C1 § action enum for resolve_issue)."""

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-200-0001',
            task_id='200',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test escalation for resolution_action',
        )

    # --- (a) default is None ---

    def test_resolution_action_default_is_none(self):
        """Escalation constructed without resolution_action has resolution_action=None."""
        esc = self._make_base_esc()
        assert esc.resolution_action is None

    # --- (b) round-trip to_dict / from_dict ---

    def test_resolution_action_round_trip_via_to_dict_from_dict(self):
        """resolution_action='park' is preserved through to_dict() / from_dict()."""
        esc = Escalation(
            id='esc-task-200-0001',
            task_id='200',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_action round-trip',
            resolution_action='park',
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.resolution_action == 'park'

    # --- (c) round-trip to_json / from_json ---

    def test_resolution_action_round_trip_via_to_json_from_json(self):
        """resolution_action='abandon' is preserved through to_json() / from_json()."""
        esc = Escalation(
            id='esc-task-200-0001',
            task_id='200',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_action json round-trip',
            resolution_action='abandon',
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.resolution_action == 'abandon'

    # --- (d) appears in serialised JSON ---

    def test_resolution_action_appears_in_to_json_output(self):
        """resolution_action is serialised (not silently dropped) when set."""
        esc = Escalation(
            id='esc-task-200-0001',
            task_id='200',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_action in json',
            resolution_action='resume',
        )
        d = json.loads(esc.to_json())
        assert 'resolution_action' in d
        assert d['resolution_action'] == 'resume'

    # --- (e) legacy JSON backward compat ---

    def test_from_dict_legacy_json_omits_resolution_action(self):
        """from_json() on JSON without resolution_action key returns resolution_action=None (backward compat)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without resolution_action',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            # NOTE: resolution_action is intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.resolution_action is None, (
            f"Expected resolution_action=None for legacy JSON, got {restored.resolution_action!r}"
        )


class TestEscalationResolutionClass:
    """Escalation dataclass has a resolution_class field (escalation-lifecycle-dashboard-prd.md Seam 1)."""

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-300-0001',
            task_id='300',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test escalation for resolution_class',
        )

    # --- (a) default is None ---

    def test_resolution_class_default_is_none(self):
        """Escalation constructed without resolution_class has resolution_class=None."""
        esc = self._make_base_esc()
        assert esc.resolution_class is None

    # --- (b) RESOLUTION_CLASSES constant ---

    def test_resolution_classes_is_frozenset(self):
        """RESOLUTION_CLASSES is a frozenset."""
        assert isinstance(RESOLUTION_CLASSES, frozenset)

    def test_resolution_classes_contains_exactly_the_legal_values(self):
        """RESOLUTION_CLASSES contains exactly {'benign', 'actionable',
        'moot-terminal-subject', 'stale-strand', 'addressed', 'observation-consumed',
        'converted', 'status-info', 'note-to-file'} — no extras.

        'moot-terminal-subject' is the distinct, non-benign stamp the task-2724
        revalidation sweep writes.

        'stale-strand' (task 3172) is the distinguishable, NON-benign stamp the
        startup restart dismissal (``EscalationQueue.dismiss_all_pending``)
        writes for a level-0 escalation that had already been pending for
        ``>= strand_age_secs`` when the orchestrator restarted.  It EXTENDS the
        task-2724 vocabulary rather than forking a second scheme, so a 20h
        strand and a 90s restart artifact stop reading identically.

        'addressed', 'observation-consumed', 'converted' and 'status-info' are
        the info-L0 disposition classes of plans/info-l0-disposition-router-prd.md D14.

        'note-to-file' is the filer-declared note-to-file class of
        plans/plan-deviation-recording-prd.md D2.
        """
        assert (
            frozenset({
                'benign', 'actionable', 'moot-terminal-subject', 'stale-strand',
                'addressed', 'observation-consumed', 'converted', 'status-info',
                'note-to-file',
            })
            == RESOLUTION_CLASSES
        )
        assert 'moot-terminal-subject' in RESOLUTION_CLASSES
        assert 'stale-strand' in RESOLUTION_CLASSES

    # --- (c) round-trip to_dict/from_dict and to_json/from_json ---

    def test_resolution_class_round_trip_via_to_dict_from_dict(self):
        """resolution_class='benign' is preserved through to_dict() / from_dict()."""
        esc = Escalation(
            id='esc-task-300-0001',
            task_id='300',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_class round-trip',
            resolution_class='benign',
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.resolution_class == 'benign'

    def test_resolution_class_round_trip_via_to_json_from_json(self):
        """resolution_class='benign' is preserved through to_json() / from_json()."""
        esc = Escalation(
            id='esc-task-300-0001',
            task_id='300',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_class json round-trip',
            resolution_class='benign',
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.resolution_class == 'benign'

    def test_resolution_class_appears_in_to_json_output(self):
        """resolution_class is serialised (not silently dropped) when set."""
        esc = Escalation(
            id='esc-task-300-0001',
            task_id='300',
            agent_role='orchestrator',
            severity='blocking',
            category='scope_violation',
            summary='test resolution_class in json',
            resolution_class='actionable',
        )
        d = json.loads(esc.to_json())
        assert 'resolution_class' in d
        assert d['resolution_class'] == 'actionable'

    # --- (d) legacy JSON backward compat ---

    def test_from_dict_legacy_json_omits_resolution_class(self):
        """from_json() on JSON without resolution_class key returns resolution_class=None (backward compat)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without resolution_class',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            'resolution_action': None,
            # NOTE: resolution_class is intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.resolution_class is None, (
            f"Expected resolution_class=None for legacy JSON, got {restored.resolution_class!r}"
        )


class TestEscalationTriageFields:
    """Escalation dataclass has triage-ack marker fields: triaged_at, triaged_by, triage_note, updated_at.

    These are an annotation (not a resolution) — a durable "I looked at this" marker
    plus a "changed since I triaged it" signal, so escalation-watcher-auto rotations
    can skip re-deriving the disposition of a still-pending item every rotation.
    """

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='scope_violation',
            summary='test escalation for triage fields',
        )

    # --- (a) defaults ---

    def test_triaged_at_default_is_none(self):
        """Escalation constructed without triaged_at has triaged_at=None."""
        esc = self._make_base_esc()
        assert esc.triaged_at is None

    def test_triaged_by_default_is_none(self):
        """Escalation constructed without triaged_by has triaged_by=None."""
        esc = self._make_base_esc()
        assert esc.triaged_by is None

    def test_triage_note_default_is_empty_string(self):
        """Escalation constructed without triage_note has triage_note=''."""
        esc = self._make_base_esc()
        assert esc.triage_note == ''

    def test_updated_at_default_is_none(self):
        """Escalation constructed without updated_at has updated_at=None."""
        esc = self._make_base_esc()
        assert esc.updated_at is None

    # --- (b) round-trip via to_dict / from_dict ---

    def test_triage_fields_round_trip_via_to_dict_from_dict(self):
        """triaged_at/triaged_by/triage_note/updated_at are preserved through to_dict()/from_dict()."""
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='scope_violation',
            summary='test triage fields round-trip',
            triaged_at='2026-07-14T00:00:00+00:00',
            triaged_by='orchestrator-escalation-watcher-auto',
            triage_note='task-604 status==done | probe: get_task 604 -> status=done',
            updated_at='2026-07-14T00:00:00+00:00',
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.triaged_at == '2026-07-14T00:00:00+00:00'
        assert restored.triaged_by == 'orchestrator-escalation-watcher-auto'
        assert restored.triage_note == 'task-604 status==done | probe: get_task 604 -> status=done'
        assert restored.updated_at == '2026-07-14T00:00:00+00:00'

    # --- (c) round-trip via to_json / from_json ---

    def test_triage_fields_round_trip_via_to_json_from_json(self):
        """triaged_at/triaged_by/triage_note/updated_at are preserved through to_json()/from_json()."""
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='scope_violation',
            summary='test triage fields json round-trip',
            triaged_at='2026-07-14T00:00:00+00:00',
            triaged_by='orchestrator-escalation-watcher-auto',
            triage_note='task-604 status==done | probe: get_task 604 -> status=done',
            updated_at='2026-07-14T00:00:00+00:00',
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.triaged_at == '2026-07-14T00:00:00+00:00'
        assert restored.triaged_by == 'orchestrator-escalation-watcher-auto'
        assert restored.triage_note == 'task-604 status==done | probe: get_task 604 -> status=done'
        assert restored.updated_at == '2026-07-14T00:00:00+00:00'

    # --- (d) appear in serialised JSON ---

    def test_triage_fields_appear_in_to_json_output(self):
        """triaged_at/triaged_by/triage_note/updated_at are serialised (not silently dropped) when set."""
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='scope_violation',
            summary='test triage fields in json',
            triaged_at='2026-07-14T00:00:00+00:00',
            triaged_by='orchestrator-escalation-watcher-auto',
            triage_note='task-604 status==done | probe: get_task 604 -> status=done',
            updated_at='2026-07-14T00:00:00+00:00',
        )
        d = json.loads(esc.to_json())
        assert 'triaged_at' in d
        assert 'triaged_by' in d
        assert 'triage_note' in d
        assert 'updated_at' in d
        assert d['triaged_at'] == '2026-07-14T00:00:00+00:00'
        assert d['triaged_by'] == 'orchestrator-escalation-watcher-auto'
        assert d['triage_note'] == 'task-604 status==done | probe: get_task 604 -> status=done'
        assert d['updated_at'] == '2026-07-14T00:00:00+00:00'

    # --- (e) legacy JSON backward compat ---

    def test_from_dict_legacy_json_omits_triage_fields(self):
        """from_json() on JSON without the triage fields returns their defaults (backward compat)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without triage fields',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            'resolution_action': None,
            'resolution_class': None,
            # NOTE: triaged_at, triaged_by, triage_note, updated_at are intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.triaged_at is None, (
            f"Expected triaged_at=None for legacy JSON, got {restored.triaged_at!r}"
        )
        assert restored.triaged_by is None, (
            f"Expected triaged_by=None for legacy JSON, got {restored.triaged_by!r}"
        )
        assert restored.triage_note == '', (
            f"Expected triage_note='' for legacy JSON, got {restored.triage_note!r}"
        )
        assert restored.updated_at is None, (
            f"Expected updated_at=None for legacy JSON, got {restored.updated_at!r}"
        )


class TestEscalationEvidence:
    """Escalation dataclass has an `evidence` field (task 2558 — structured raw-observation entries).

    Mirrors the zero-migration round-trip pattern of TestEscalationTrainState /
    TestEscalationResolutionAction.  Each entry is a plain dict
    {observation, measured_at, ref} — stored/returned verbatim, no shape
    validation.  The values are plain dict literals (annotated
    `list[EvidenceEntry]` only to satisfy the invariant-`list` type check;
    EvidenceEntry is a plain dict at runtime), so this reads identically pre-
    and post-implementation.
    """

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='orchestrator',
            severity='critical',
            category='infra_issue',
            summary='test escalation for evidence',
        )

    # --- (a) default is [] ---

    def test_evidence_default_is_empty_list(self):
        """Escalation constructed without evidence has evidence == []."""
        esc = self._make_base_esc()
        assert esc.evidence == []

    # --- (b) default_factory independence (no shared mutable default) ---

    def test_evidence_default_not_shared_between_instances(self):
        """Two escalations do not share the same default evidence list object."""
        esc1 = self._make_base_esc()
        esc2 = self._make_base_esc()
        assert esc1.evidence is not esc2.evidence
        esc1.evidence.append({'observation': 'x', 'measured_at': 'y', 'ref': 'z'})
        assert esc2.evidence == []

    # --- (c) round-trip to_dict / from_dict ---

    def test_evidence_round_trip_via_to_dict_from_dict(self):
        """evidence list is preserved through to_dict() / from_dict()."""
        ev: list[EvidenceEntry] = [{'observation': 'main red at abc123', 'measured_at': '2026-07-14T00:00:00+00:00', 'ref': 'HEAD=abc123'}]
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='orchestrator',
            severity='critical',
            category='infra_issue',
            summary='test evidence round-trip',
            evidence=ev,
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.evidence == ev

    # --- (c) round-trip to_json / from_json ---

    def test_evidence_round_trip_via_to_json_from_json(self):
        """evidence list is preserved through to_json() / from_json()."""
        ev: list[EvidenceEntry] = [{'observation': 'main red at abc123', 'measured_at': '2026-07-14T00:00:00+00:00', 'ref': 'HEAD=abc123'}]
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='orchestrator',
            severity='critical',
            category='infra_issue',
            summary='test evidence json round-trip',
            evidence=ev,
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.evidence == ev

    # --- (d) appears in serialised JSON ---

    def test_evidence_appears_in_to_json_output(self):
        """evidence is serialised (not silently dropped) when set."""
        ev: list[EvidenceEntry] = [{'observation': 'main red at abc123', 'measured_at': '2026-07-14T00:00:00+00:00', 'ref': 'HEAD=abc123'}]
        esc = Escalation(
            id='esc-task-400-0001',
            task_id='400',
            agent_role='orchestrator',
            severity='critical',
            category='infra_issue',
            summary='test evidence in json',
            evidence=ev,
        )
        d = json.loads(esc.to_json())
        assert 'evidence' in d
        assert d['evidence'] == ev

    # --- (e) legacy JSON backward compat ---

    def test_from_dict_legacy_json_omits_evidence(self):
        """from_json() on JSON without evidence key returns evidence == [] (backward compat, zero migration)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without evidence',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            'resolution_action': None,
            'resolution_class': None,
            # NOTE: evidence is intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.evidence == [], (
            f"Expected evidence=[] for legacy JSON, got {restored.evidence!r}"
        )


class TestEscalationGrantedFiles:
    """Escalation dataclass has a granted_files field (task 2505 steward scope-grant channel).

    granted_files is the steward's structured scope-expansion grant (file-level,
    project-relative paths), consumed by the orchestrator resume path — distinct
    from the free-text `resolution` rationale string.
    """

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-500-0001',
            task_id='500',
            agent_role='implementer',
            severity='blocking',
            category='scope_violation',
            summary='test escalation for granted_files',
        )

    # --- (a) default is [] (not None) ---

    def test_granted_files_defaults_to_empty_list(self):
        """Escalation constructed without granted_files has granted_files=[] (not None)."""
        esc = self._make_base_esc()
        assert esc.granted_files == []

    def test_default_granted_files_is_mutable_and_independent(self):
        """Two Escalation instances do not share the same granted_files list (default_factory)."""
        esc1 = self._make_base_esc()
        esc2 = self._make_base_esc()
        esc1.granted_files.append('a/b.py')
        assert esc2.granted_files == [], (
            'Default granted_files lists must be independent (field uses default_factory)'
        )

    # --- (b) round-trip via to_dict / from_dict ---

    def test_granted_files_round_trip_via_to_dict_from_dict(self):
        """granted_files=['a/b.py'] is preserved through to_dict() / from_dict()."""
        esc = Escalation(
            id='esc-task-500-0001',
            task_id='500',
            agent_role='implementer',
            severity='blocking',
            category='scope_violation',
            summary='test granted_files round-trip',
            granted_files=['a/b.py'],
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.granted_files == ['a/b.py']

    # --- (c) round-trip via to_json / from_json ---

    def test_granted_files_round_trip_via_to_json_from_json(self):
        """granted_files=['a/b.py'] is preserved through to_json() / from_json()."""
        esc = Escalation(
            id='esc-task-500-0001',
            task_id='500',
            agent_role='implementer',
            severity='blocking',
            category='scope_violation',
            summary='test granted_files json round-trip',
            granted_files=['a/b.py'],
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.granted_files == ['a/b.py']

    # --- (d) appears in serialised JSON ---

    def test_granted_files_appears_in_to_json_output(self):
        """granted_files is serialised (not silently dropped) when set."""
        esc = Escalation(
            id='esc-task-500-0001',
            task_id='500',
            agent_role='implementer',
            severity='blocking',
            category='scope_violation',
            summary='test granted_files in json',
            granted_files=['crate/Cargo.toml'],
        )
        d = json.loads(esc.to_json())
        assert 'granted_files' in d
        assert d['granted_files'] == ['crate/Cargo.toml']

    # --- (e) legacy JSON backward compat (zero-migration) ---

    def test_from_dict_legacy_json_omits_granted_files(self):
        """from_json() on JSON without granted_files key returns granted_files=[] (backward compat)."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without granted_files',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            'resolution_action': None,
            'resolution_class': None,
            'triaged_at': None,
            'triaged_by': None,
            'triage_note': '',
            'updated_at': None,
            # NOTE: granted_files is intentionally absent
        }
        old_json = json.dumps(old_dict)
        restored = Escalation.from_json(old_json)
        assert restored.granted_files == [], (
            f"Expected granted_files=[] for legacy JSON, got {restored.granted_files!r}"
        )


class TestFilingClaimantRunId:
    """Escalation carries the FILING incarnation's claimant identity (task 3533).

    These tests pin the FIELD's storage/round-trip behaviour only.  What the
    identity MEANS, and the fail-safe rule applied to it, are documented once
    on ``escalation.pins.classify_pins`` and exercised in tests/test_pins.py.
    """

    #: Real ``compose_claimant_run_id`` output shape.
    IDENTITY = 'run-abc/3533-f3af2d2a/pid=1234'

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-task-3533-0001',
            task_id='3533',
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='s',
        )

    # --- (a) default is None ---

    def test_filing_claimant_run_id_defaults_to_none(self):
        """A minimally-constructed Escalation has filing_claimant_run_id=None."""
        esc = self._make_base_esc()
        assert esc.filing_claimant_run_id is None

    # --- (b) construction preserves a real identity string ---

    def test_filing_claimant_run_id_preserved_on_construction(self):
        """filing_claimant_run_id is stored verbatim (no parsing/normalisation)."""
        esc = Escalation(
            id='esc-task-3533-0001',
            task_id='3533',
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='s',
            filing_claimant_run_id=self.IDENTITY,
        )
        assert esc.filing_claimant_run_id == self.IDENTITY

    # --- (c) round-trip via to_dict / from_dict ---

    def test_filing_claimant_run_id_appears_in_to_dict(self):
        """to_dict() carries the key (not silently dropped)."""
        esc = Escalation(
            id='esc-task-3533-0001',
            task_id='3533',
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='s',
            filing_claimant_run_id=self.IDENTITY,
        )
        d = esc.to_dict()
        assert 'filing_claimant_run_id' in d
        assert d['filing_claimant_run_id'] == self.IDENTITY

    def test_filing_claimant_run_id_round_trip_via_to_dict_from_dict(self):
        """Escalation.from_dict(esc.to_dict()) round-trips the identity exactly."""
        esc = Escalation(
            id='esc-task-3533-0001',
            task_id='3533',
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='s',
            filing_claimant_run_id=self.IDENTITY,
        )
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.filing_claimant_run_id == self.IDENTITY

    # --- (d) round-trip via to_json / from_json ---

    def test_filing_claimant_run_id_round_trip_via_to_json_from_json(self):
        """Escalation.from_json(esc.to_json()) round-trips the identity exactly."""
        esc = Escalation(
            id='esc-task-3533-0001',
            task_id='3533',
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='s',
            filing_claimant_run_id=self.IDENTITY,
        )
        restored = Escalation.from_json(esc.to_json())
        assert restored.filing_claimant_run_id == self.IDENTITY

    # --- (e) legacy JSON backward compat (zero-migration) ---

    def _legacy_payload(self) -> dict:
        """A pre-3533 on-disk payload — every field EXCEPT filing_claimant_run_id."""
        return {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without filing_claimant_run_id',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'evidence': [],
            'train_state': None,
            'resolution_action': None,
            'resolution_class': None,
            'triaged_at': None,
            'triaged_by': None,
            'triage_note': '',
            'updated_at': None,
            'granted_files': [],
            # NOTE: filing_claimant_run_id is intentionally absent
        }

    def test_from_dict_legacy_payload_omits_filing_claimant_run_id(self):
        """Legacy JSON without the key deserialises to None — zero migration."""
        restored = Escalation.from_dict(self._legacy_payload())
        assert restored.filing_claimant_run_id is None, (
            f'Expected None for legacy JSON, got {restored.filing_claimant_run_id!r}'
        )

    def test_from_json_legacy_payload_does_not_raise(self):
        """Legacy JSON deserialises through from_json without raising."""
        restored = Escalation.from_json(json.dumps(self._legacy_payload()))
        assert restored.id == 'esc-task-1-0001'
        assert restored.filing_claimant_run_id is None

    # --- (f) the __dataclass_fields__ filter is not weakened ---

    def test_unknown_extra_key_is_still_dropped(self):
        """An unknown payload key is dropped by from_dict's __dataclass_fields__ filter."""
        payload = self._legacy_payload()
        payload['not_a_real_field'] = 'boom'
        restored = Escalation.from_dict(payload)
        assert not hasattr(restored, 'not_a_real_field')


class TestEscalationAmendments:
    """`amendments` / `amendments_truncated` — the preserved-incoming-framing fields (task 3997).

    `queue.add_members_to_l2` is the SOLE writer: when a fold carries framing
    (root_cause / evidence / options / summary) that would otherwise be silently
    discarded, it is APPENDED here instead.  Pinned by exactly the two properties
    this repo already pins for train_state / members / granted_files: a verbatim
    round-trip, and legacy JSON without the keys deserialising to the defaults so
    no on-disk migration is required.
    """

    def _seeded(self, **kwargs: Any) -> Escalation:
        """An L2 carrying its own original framing, plus whatever kwargs override."""
        return Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='task_failure',
            summary='original one-line hypothesis',
            detail='the ORIGINAL human-facing evidence',
            root_cause='original root cause',
            options=['A: rollback', 'B: fix forward'],
            level=2,
            **kwargs,
        )

    def test_amendments_field_roundtrips_and_defaults_empty(self):
        """Amendments survive to_json/from_json verbatim; legacy JSON defaults to empty."""
        # --- (a) ROUND-TRIP: the amendment dict and the counter survive verbatim.
        amendment: Amendment = {
            'timestamp': '2026-08-11T00:00:00+00:00',
            'agent_role': 'escalation-watcher-auto',
            'root_cause': 'rc',
            'summary': 's',
            'detail': 'incoming evidence',
            'options': ['A: x'],
        }
        esc = self._seeded(amendments=[amendment], amendments_truncated=2)

        restored = Escalation.from_json(esc.to_json())

        assert restored.amendments == [amendment], (
            f'amendment lost or mangled through to_json/from_json: {restored.amendments!r}'
        )
        assert restored.amendments_truncated == 2, (
            f'truncation counter lost: {restored.amendments_truncated!r}'
        )
        # The record's OWN framing is a separate thing and is untouched by the
        # amendment — that separation is the whole point of appending.
        assert restored.root_cause == 'original root cause'
        assert restored.detail == 'the ORIGINAL human-facing evidence'

        # --- (b) ZERO MIGRATION: legacy on-disk JSON has neither key.
        legacy = esc.to_dict()
        del legacy['amendments']
        del legacy['amendments_truncated']

        from_legacy = Escalation.from_dict(legacy)

        assert from_legacy.amendments == [], (
            f'legacy record without the key must default to []: {from_legacy.amendments!r}'
        )
        assert from_legacy.amendments_truncated == 0, (
            f'legacy record without the key must default to 0: '
            f'{from_legacy.amendments_truncated!r}'
        )

        # --- (c) PER-INSTANCE default: field(default_factory=list), not a shared
        # mutable default.  Without this, one L2's amendment would appear on every
        # other default-constructed record in the process.
        a = self._seeded()
        b = self._seeded()
        a.amendments.append(amendment)
        assert b.amendments == [], (
            'default amendments list is SHARED between instances — '
            'a mutable default leaked one record\'s framing onto another'
        )



class TestEscalationLateResolutions:
    """`late_resolutions` / `late_resolutions_truncated` — the non-lossy
    already-terminal capture fields (task 4495, esc-3902-1).

    `queue.resolve()`'s already-terminal branch is the SOLE writer: when a
    substantive `resolve_issue` lands on a record an AUTOMATED sweep already
    dismissed (the W9-δ steward auto-dismiss race), the incoming text used to be
    dropped on the floor.  It is APPENDED here instead, and the record's own
    terminal state (`status` / `resolution` / `resolved_at` / `resolved_by`) is
    never overwritten — exactly the append-only shape `amendments` established.

    Pinned by the same two properties this repo pins for amendments /
    train_state / members / granted_files: a verbatim round-trip, and legacy
    JSON without the keys deserialising to the defaults so no on-disk migration
    is required.
    """

    def _seeded(self, **kwargs: Any) -> Escalation:
        """An L0 an automated sweep already dismissed, plus whatever kwargs override."""
        return Escalation(
            id='esc-task-3902-1',
            task_id='3902',
            agent_role='implementer',
            severity='blocking',
            category='task_failure',
            summary='original one-line summary',
            detail='the ORIGINAL filing detail',
            level=0,
            status='dismissed',
            resolution='Auto-dismissed: steward interrupted (attempt cap)',
            resolved_by='auto-dismissed',
            resolution_class='benign',
            **kwargs,
        )

    def test_late_resolutions_field_roundtrips_and_defaults_empty(self):
        """Late resolutions survive to_json/from_json verbatim; legacy JSON defaults to empty."""
        # --- (a) DEFAULTS: an unpopulated record carries the empty/zero defaults.
        fresh = self._seeded()
        assert fresh.late_resolutions == [], (
            f'late_resolutions must default to []: {fresh.late_resolutions!r}'
        )
        assert fresh.late_resolutions_truncated == 0, (
            f'late_resolutions_truncated must default to 0: '
            f'{fresh.late_resolutions_truncated!r}'
        )
        assert fresh.late_resolutions_chars_elided == 0, (
            f'late_resolutions_chars_elided must default to 0: '
            f'{fresh.late_resolutions_chars_elided!r}'
        )

        # --- (b) ROUND-TRIP: the entry dict and the counter survive verbatim,
        # through BOTH the dict pair and the JSON pair (the on-disk path).
        entry: LateResolution = {
            'timestamp': '2026-09-06T00:00:00+00:00',
            'resolution': "the steward's real finding",
            'resolved_by': 'claude-task-3902-steward',
            'dismiss': False,
            'prior_resolution_class': 'benign',
        }
        esc = self._seeded(
            late_resolutions=[entry],
            late_resolutions_truncated=2,
            late_resolutions_chars_elided=417,
        )

        via_dict = Escalation.from_dict(esc.to_dict())
        assert via_dict.late_resolutions == [entry], (
            f'entry lost or mangled through to_dict/from_dict: {via_dict.late_resolutions!r}'
        )

        restored = Escalation.from_json(esc.to_json())
        assert restored.late_resolutions == [entry], (
            f'entry lost or mangled through to_json/from_json: {restored.late_resolutions!r}'
        )
        assert restored.late_resolutions[0].keys() == entry.keys(), (
            f'a LateResolution key was dropped in the round-trip: '
            f'{sorted(restored.late_resolutions[0])} != {sorted(entry)}'
        )
        assert restored.late_resolutions_truncated == 2, (
            f'truncation counter lost: {restored.late_resolutions_truncated!r}'
        )
        # The BYTE-side counter is what makes the per-entry elision's loss
        # assertable from the record rather than log-only (INV-8), so it has to
        # survive the round-trip too.
        assert restored.late_resolutions_chars_elided == 417, (
            f'elision counter lost: {restored.late_resolutions_chars_elided!r}'
        )
        # The record's OWN terminal state is a separate thing and is untouched by
        # the capture — that separation is the whole point of appending.
        assert restored.status == 'dismissed'
        assert restored.resolution == 'Auto-dismissed: steward interrupted (attempt cap)'
        assert restored.resolved_by == 'auto-dismissed'

        # --- (c) ZERO MIGRATION: legacy on-disk JSON has neither key.
        legacy = esc.to_dict()
        del legacy['late_resolutions']
        del legacy['late_resolutions_truncated']
        del legacy['late_resolutions_chars_elided']

        from_legacy = Escalation.from_dict(legacy)

        assert from_legacy.late_resolutions == [], (
            f'legacy record without the key must default to []: '
            f'{from_legacy.late_resolutions!r}'
        )
        assert from_legacy.late_resolutions_truncated == 0, (
            f'legacy record without the key must default to 0: '
            f'{from_legacy.late_resolutions_truncated!r}'
        )
        assert from_legacy.late_resolutions_chars_elided == 0, (
            f'legacy record without the key must default to 0: '
            f'{from_legacy.late_resolutions_chars_elided!r}'
        )

    def test_default_late_resolutions_list_is_per_instance(self):
        """field(default_factory=list), not a shared mutable default.

        Without this, one record's captured late resolution would appear on
        every other default-constructed Escalation in the process.
        """
        a = self._seeded()
        b = self._seeded()
        a.late_resolutions.append({
            'timestamp': '2026-09-06T00:00:00+00:00',
            'resolution': 'mine alone',
            'resolved_by': 'claude-task-3902-steward',
            'dismiss': False,
            'prior_resolution_class': 'benign',
        })
        assert b.late_resolutions == [], (
            'default late_resolutions list is SHARED between instances — '
            "a mutable default leaked one record's captured resolution onto another"
        )


class TestTimestampIsStampedFromTheLiveClock:
    """REGRESSION PIN, not a fix — no timestamp defect exists (task 3236).

    ``Escalation.timestamp`` is stamped by a per-instance
    ``field(default_factory=...)`` off the live clock, so the backdating the
    task asked about has no cause in the stamping code.  This pins the two
    falsifiable regression classes: a stamp hoisted to an import-time
    ``field(default=...)`` (every record in a process would share one value),
    and a tz-naive stamp (``datetime.now()`` without UTC).
    """

    def test_two_constructions_get_distinct_non_decreasing_aware_timestamps(self):
        """Each construction gets its own tz-aware stamp from the live clock."""
        import time
        from datetime import datetime

        first = Escalation(
            id='esc-1-1', task_id='1', agent_role='implementer',
            severity='blocking', category='infra_issue', summary='s',
        )
        time.sleep(0.01)
        second = Escalation(
            id='esc-1-2', task_id='1', agent_role='implementer',
            severity='blocking', category='infra_issue', summary='s',
        )

        assert first.timestamp != second.timestamp, (
            'Both Escalations share one timestamp — the stamp looks hoisted to '
            'an import-time constant rather than a per-instance default_factory'
        )
        assert datetime.fromisoformat(first.timestamp).tzinfo is not None, (
            f'Naive timestamp: {first.timestamp!r}'
        )
        assert datetime.fromisoformat(second.timestamp) >= datetime.fromisoformat(
            first.timestamp,
        ), 'Timestamps must be non-decreasing across constructions'


class TestSeverityRank:
    """`escalation.models` owns a COMPLETE, public severity ordering (task 3976).

    The ordering `info < blocking < critical < urgent` is not invented here: it
    mirrors the repo's only other canonical escalation-severity ranking,
    `cockpit/src/cockpit/priority.py:257` `_ESCALATION_SEVERITIES` and its
    `severity_weights` (`:98-115`, urgent 6.0 > critical 5.0 > blocking 2.5 >
    info 0.25).  Keeping the two traceably one decision is the point — two
    independent guesses would drift.

    These tests exist because `queue._SEVERITY_RANK` was `{'info': 0,
    'blocking': 1}`: `critical`/`urgent` both fell to the rank-0 unknown
    fail-soft, making the fold ORDER-DEPENDENT for them.
    """

    def test_rank_is_total_over_known_severities(self):
        """(a) SEVERITY_RANK covers exactly KNOWN_SEVERITIES — no gaps, no extras.

        A severity added to the vocabulary without a rank must be a loud test
        failure, not a silent rank-0 that reads as info-level.
        """
        assert set(SEVERITY_RANK) == set(KNOWN_SEVERITIES), (
            f'SEVERITY_RANK keys {sorted(SEVERITY_RANK)} != '
            f'KNOWN_SEVERITIES {sorted(KNOWN_SEVERITIES)}'
        )

    def test_ordering_is_info_blocking_critical_urgent(self):
        """(b) Ranks ascend info < blocking < critical < urgent."""
        assert (
            SEVERITY_RANK['info']
            < SEVERITY_RANK['blocking']
            < SEVERITY_RANK['critical']
            < SEVERITY_RANK['urgent']
        ), f'Unexpected ordering: {SEVERITY_RANK}'

    def test_born_at_l2_severities_all_outrank_blocking(self):
        """(b) Every born-at-L2 severity outranks 'blocking'."""
        for sev in BORN_AT_L2_SEVERITIES:
            assert SEVERITY_RANK[sev] > SEVERITY_RANK['blocking'], (
                f'{sev!r} (born-at-L2) must outrank blocking; got {SEVERITY_RANK}'
            )

    @pytest.mark.parametrize(
        ('a', 'b', 'expected'),
        [
            ('info', 'blocking', 'blocking'),
            ('info', 'critical', 'critical'),
            ('info', 'urgent', 'urgent'),
            ('blocking', 'critical', 'critical'),
            ('blocking', 'urgent', 'urgent'),
            ('critical', 'urgent', 'urgent'),
        ],
    )
    def test_max_severity_returns_higher_urgency(self, a: str, b: str, expected: str):
        """(c) max_severity returns the higher-urgency of the two."""
        assert max_severity(a, b) == expected
        assert max_severity(b, a) == expected

    @pytest.mark.parametrize('a', sorted(KNOWN_SEVERITIES))
    @pytest.mark.parametrize('b', sorted(KNOWN_SEVERITIES))
    def test_max_severity_is_order_independent(self, a: str, b: str):
        """(c) max_severity(x, y) == max_severity(y, x) over every known pair."""
        assert max_severity(a, b) == max_severity(b, a), (
            f'Order-dependent fold: max_severity({a!r}, {b!r}) != '
            f'max_severity({b!r}, {a!r})'
        )

    def test_info_vs_critical_regression(self):
        """(c) Explicit regression for the live bug in queue._SEVERITY_RANK.

        `queue._max_severity('info', 'critical')` returned `'info'` — both
        arguments fell to rank 0 and the `>=` tie-break handed the win to `a`.
        """
        assert max_severity('info', 'critical') == 'critical'
        assert max_severity('critical', 'info') == 'critical'

    def test_unknown_severity_fails_soft_to_rank_zero(self, caplog):
        """(d) An unknown severity is treated as rank 0 and WARNs — never raises."""
        with caplog.at_level(logging.WARNING, logger='escalation.models'):
            result = max_severity('warn', 'blocking')

        assert result == 'blocking'
        warned = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and 'warn' in r.getMessage()
        ]
        assert warned, (
            'Expected a WARNING naming the unrecognised severity; '
            f'got records: {[r.getMessage() for r in caplog.records]}'
        )

    def test_unknown_vs_unknown_is_deterministic(self):
        """(e) Unknown-vs-unknown resolves on the first argument, not arbitrarily."""
        assert max_severity('warn', 'wat') == 'warn'
        assert max_severity('wat', 'warn') == 'wat'


class TestEscalationRootCauseVariants:
    """`root_cause_variants` / `root_cause_variants_truncated` — over-fold evidence (task 3998).

    Canonicalising the root-cause match makes MORE promotes fold, so its failure
    mode is OVER-folding: distinct causes silently merged under one canonical
    key.  These fields are that failure's only observable signature — the
    DISTINCT pre-canonical spellings an L2 has been addressed by.
    `queue.add_members_to_l2` is the SOLE writer and sole trimmer, exactly as for
    `amendments`, whose shape they mirror one-for-one.
    """

    def _seeded(self, **kwargs: Any) -> Escalation:
        return Escalation(
            id='esc-task-1-0001',
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='original one-line hypothesis',
            root_cause='Watcher lease stolen.',
            level=2,
            **kwargs,
        )

    def test_variant_fields_default_empty_and_zero(self):
        """(a) An L2 minted today carries no variants and no truncation."""
        esc = self._seeded()

        assert esc.root_cause_variants == [], (
            f'expected an empty variant list, got {esc.root_cause_variants!r}'
        )
        assert esc.root_cause_variants_truncated == 0, (
            f'expected 0, got {esc.root_cause_variants_truncated!r}'
        )

    def test_legacy_json_without_the_keys_deserialises_to_defaults(self):
        """(b) ZERO MIGRATION — the from_dict __dataclass_fields__ filter path.

        Every L2 already on disk predates these fields, so a payload missing both
        keys must hydrate to the defaults rather than raising.
        """
        legacy = json.loads(self._seeded().to_json())
        del legacy['root_cause_variants']
        del legacy['root_cause_variants_truncated']

        from_legacy = Escalation.from_dict(legacy)

        assert from_legacy.root_cause_variants == [], (
            f'legacy record must default to []: {from_legacy.root_cause_variants!r}'
        )
        assert from_legacy.root_cause_variants_truncated == 0, (
            f'legacy record must default to 0: {from_legacy.root_cause_variants_truncated!r}'
        )

    def test_variants_roundtrip_verbatim(self):
        """(c) Both fields survive to_json -> from_json unchanged.

        The TRUE distinct count is `len(root_cause_variants) +
        root_cause_variants_truncated`, so the counter is as load-bearing as the
        list — losing it would make the loss at the cap log-only (INV-8).
        """
        variants = ['Watcher lease stolen.', 'watcher  lease STOLEN', 'WATCHER-LEASE-STOLEN']
        esc = self._seeded(root_cause_variants=variants, root_cause_variants_truncated=4)

        restored = Escalation.from_json(esc.to_json())

        assert restored.root_cause_variants == variants, (
            f'variant spellings lost or reordered: {restored.root_cause_variants!r}'
        )
        assert restored.root_cause_variants_truncated == 4, (
            f'truncation counter lost: {restored.root_cause_variants_truncated!r}'
        )
        assert len(restored.root_cause_variants) + restored.root_cause_variants_truncated == 7

    def test_default_variant_list_is_not_shared_between_instances(self):
        """The default_factory guard — a shared mutable default would cross-link records."""
        a = self._seeded()
        b = self._seeded()

        a.root_cause_variants.append('a spelling')

        assert b.root_cause_variants == [], (
            'default root_cause_variants list is SHARED between instances — '
            f'b saw {b.root_cause_variants!r}'
        )

    def test_unknown_extra_key_is_still_dropped(self):
        """(d) from_dict's filter surface is unchanged by the two added fields."""
        payload = json.loads(self._seeded().to_json())
        payload['not_a_real_field'] = 'should be dropped, not raise'

        restored = Escalation.from_dict(payload)

        assert not hasattr(restored, 'not_a_real_field')
        assert restored.root_cause_variants == []


class TestCitationShaAndRefileSuppressionFields:
    """`citation_sha` / `refiles_suppressed` — the auto-dismiss triple (task 4499).

    `citation_sha` is the evidence commit whose landing a
    `provenance_unattributed` filing could not attribute.  Stamped at FILING
    time, it survives onto the RESOLUTION, where it becomes the identity half
    of the `(task_id, category, citation_sha)` triple that suppresses an
    identical refile — closing the close-then-refile ping-pong an absorbing
    reject condition otherwise drives forever.  `refiles_suppressed` is that
    suppression's INV-4 storm counter: how many identical refiles this
    record's resolution has absorbed, kept as a durable structured fact rather
    than log-only (INV-2).
    """

    def _seeded(self, **kwargs: Any) -> Escalation:
        return Escalation(
            id='esc-4499-1',
            task_id='4499',
            agent_role='harness-reconcile',
            severity='blocking',
            category='provenance_unattributed',
            summary='landing evidence could not be attributed',
            level=1,
            **kwargs,
        )

    def test_citation_and_suppression_fields_default_to_none_and_zero(self):
        """(a) A record minted today carries no citation and no absorbed refiles."""
        esc = self._seeded()

        assert esc.citation_sha is None, (
            f'expected no citation identity, got {esc.citation_sha!r}'
        )
        assert esc.refiles_suppressed == 0, (
            f'expected 0, got {esc.refiles_suppressed!r}'
        )

    def test_citation_and_counter_roundtrip_verbatim(self):
        """(b) Both fields survive to_json -> from_json unchanged.

        The suppression decision is made by re-reading the PERSISTED record, so
        a field that did not round-trip would silently never suppress.
        """
        esc = self._seeded(citation_sha='b' * 40, refiles_suppressed=3)

        restored = Escalation.from_json(esc.to_json())

        assert restored.citation_sha == 'b' * 40, (
            f'citation identity lost: {restored.citation_sha!r}'
        )
        assert restored.refiles_suppressed == 3, (
            f'storm counter lost: {restored.refiles_suppressed!r}'
        )

    def test_legacy_json_without_the_keys_deserialises_to_defaults(self):
        """(c) ZERO MIGRATION — the from_dict __dataclass_fields__ filter path.

        Every archived provenance record already on disk predates these fields,
        so a payload missing both keys must hydrate to the defaults rather than
        raising.  Those legacy records are exactly what the suppression lookup
        scans, so a hydration failure here would break the reject path.
        """
        legacy = json.loads(self._seeded().to_json())
        del legacy['citation_sha']
        del legacy['refiles_suppressed']

        from_legacy = Escalation.from_dict(legacy)

        assert from_legacy.citation_sha is None, (
            f'legacy record must default to None: {from_legacy.citation_sha!r}'
        )
        assert from_legacy.refiles_suppressed == 0, (
            f'legacy record must default to 0: {from_legacy.refiles_suppressed!r}'
        )

    def test_unknown_extra_key_is_still_dropped(self):
        """(d) from_dict's filter surface is unchanged by the two added fields."""
        payload = json.loads(self._seeded(citation_sha='b' * 40).to_json())
        payload['not_a_real_field'] = 'should be dropped, not raise'

        restored = Escalation.from_dict(payload)

        assert not hasattr(restored, 'not_a_real_field')
        assert restored.citation_sha == 'b' * 40


class TestDeclaredPinMarker:
    """`pin_declared_by` / `pin_declared_reason` — the declared-dependency marker (task 4377).

    An OPEN escalation record is a PRESERVATION MECHANISM for its subject task
    (`orchestrator/task_ground_truth.py::_RECOVERY` has no row for the pinned
    shape, so it falls through to ``RecoveryAction.LEAVE``), which makes closing
    a record a state-changing act on that task even under ``action='close_only'``.
    These two fields are what makes that dependency DECLARABLE on the record
    itself instead of living in prose nothing links from.

    These tests pin the FIELDS' storage/round-trip behaviour only.  The
    enforcement seam is `escalation/declared_pins.py::blocking_pin_declarations`
    consulted by `escalation/server.py::resolve_issue`, exercised in
    tests/test_declared_pins.py and tests/test_server.py.
    """

    #: A real declarer pair — WHAT relies on the record, not WHO stamped it.
    DECLARED_BY = ['task-3546-second-deviation-notice', 'esc-3914-1']
    REASON = 'mu-gate validation specimen; see task 3546 SECOND DEVIATION NOTICE'

    def _make_base_esc(self) -> Escalation:
        return Escalation(
            id='esc-3105-3',
            task_id='3105',
            agent_role='implementer',
            severity='blocking',
            category='risk_identified',
            summary='test escalation for the declared-pin marker',
        )

    def _seeded(self) -> Escalation:
        esc = self._make_base_esc()
        esc.pin_declared_by = list(self.DECLARED_BY)
        esc.pin_declared_reason = self.REASON
        return esc

    # --- (a) Default values ---

    def test_pin_declared_by_defaults_to_empty_list(self):
        """A minimally-constructed Escalation has pin_declared_by=[] (not None)."""
        assert self._make_base_esc().pin_declared_by == []

    def test_pin_declared_reason_defaults_to_empty_string(self):
        """A minimally-constructed Escalation has pin_declared_reason='' (not None)."""
        assert self._make_base_esc().pin_declared_reason == ''

    def test_default_pin_declared_by_is_not_shared_between_instances(self):
        """The default list uses default_factory — instances do not share it."""
        a = self._make_base_esc()
        b = self._make_base_esc()

        a.pin_declared_by.append('task-3546-second-deviation-notice')

        assert b.pin_declared_by == [], (
            'default pin_declared_by list is SHARED between instances — '
            f'b saw {b.pin_declared_by!r}'
        )

    def test_construction_preserves_the_marker_verbatim(self):
        """Both fields are stored verbatim (no parsing/normalisation at the model layer)."""
        esc = Escalation(
            id='esc-3105-3',
            task_id='3105',
            agent_role='implementer',
            severity='blocking',
            category='risk_identified',
            summary='s',
            pin_declared_by=list(self.DECLARED_BY),
            pin_declared_reason=self.REASON,
        )
        assert esc.pin_declared_by == self.DECLARED_BY
        assert esc.pin_declared_reason == self.REASON

    # --- (b) both keys present in serialised JSON at their defaults ---

    def test_both_keys_present_in_serialised_json_at_defaults(self):
        """to_json() emits both keys even when unset — never silently dropped."""
        payload = json.loads(self._make_base_esc().to_json())

        assert 'pin_declared_by' in payload
        assert 'pin_declared_reason' in payload
        assert payload['pin_declared_by'] == []
        assert payload['pin_declared_reason'] == ''

    # --- (c) to_dict / to_json round-trips ---

    def test_marker_round_trips_via_to_dict_from_dict(self):
        """Escalation.from_dict(esc.to_dict()) round-trips both fields exactly."""
        restored = Escalation.from_dict(self._seeded().to_dict())

        assert restored.pin_declared_by == self.DECLARED_BY
        assert restored.pin_declared_reason == self.REASON

    def test_marker_round_trips_via_to_json_from_json(self):
        """Escalation.from_json(esc.to_json()) round-trips both fields exactly."""
        restored = Escalation.from_json(self._seeded().to_json())

        assert restored.pin_declared_by == self.DECLARED_BY
        assert restored.pin_declared_reason == self.REASON

    def test_declarer_order_is_preserved(self):
        """Declarer order survives a round-trip — the list is ordered, not a set."""
        restored = Escalation.from_json(self._seeded().to_json())

        assert restored.pin_declared_by[0] == 'task-3546-second-deviation-notice'
        assert restored.pin_declared_by[1] == 'esc-3914-1'

    # --- (e) legacy JSON backward compat (zero-migration) ---

    def _legacy_payload(self) -> dict:
        """A pre-4377 on-disk payload — every field EXCEPT the two marker keys."""
        return {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without the declared-pin marker',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'evidence': [],
            'train_state': None,
            'index_health': None,
            'resolution_action': None,
            'resolution_class': None,
            'triaged_at': None,
            'triaged_by': None,
            'triage_note': '',
            'updated_at': None,
            'granted_files': [],
            'filing_claimant_run_id': None,
            'amendments': [],
            'amendments_truncated': 0,
            'amendments_chars_elided': 0,
            'root_cause_variants': [],
            'root_cause_variants_truncated': 0,
            'citation_sha': None,
            'refiles_suppressed': 0,
            # NOTE: pin_declared_by / pin_declared_reason are intentionally absent
        }

    def test_from_dict_legacy_payload_deserialises_to_defaults(self):
        """Legacy JSON without the keys deserialises to []/'' — zero migration."""
        restored = Escalation.from_dict(self._legacy_payload())

        assert restored.pin_declared_by == []
        assert restored.pin_declared_reason == ''

    def test_from_json_legacy_payload_does_not_raise(self):
        """Legacy JSON deserialises through from_json without raising."""
        restored = Escalation.from_json(json.dumps(self._legacy_payload()))

        assert restored.id == 'esc-task-1-0001'
        assert restored.pin_declared_by == []
        assert restored.pin_declared_reason == ''

    # --- (f) the __dataclass_fields__ filter is not weakened ---

    def test_unknown_extra_key_is_still_dropped(self):
        """from_dict's filter surface is unchanged by the two added fields."""
        payload = self._legacy_payload()
        payload['not_a_real_field'] = 'should be dropped, not raise'

        restored = Escalation.from_dict(payload)

        assert not hasattr(restored, 'not_a_real_field')
        assert restored.pin_declared_by == []


class TestEscalationProjectId:
    """`project_id` — the SUBJECT project of a record on a cross-project queue (task 4951).

    These tests pin the FIELD's storage/round-trip behaviour only; which
    producers stamp it and how the reader prefers it are pinned at those
    producers' and that reader's own tests.
    """

    def _make_base_esc(self, **overrides) -> Escalation:
        return Escalation(
            id='esc-4951-1',
            task_id='4951',
            agent_role='implementer',
            severity='blocking',
            category='risk_identified',
            summary='test escalation for project_id',
            **overrides,
        )

    # --- (a) default is None ---

    def test_project_id_default_is_none(self):
        """Escalation constructed without project_id has project_id=None (unstamped)."""
        assert self._make_base_esc().project_id is None

    # --- (b) round-trip to_dict / from_dict ---

    def test_project_id_round_trip_via_to_dict_from_dict(self):
        """project_id='dark_factory' is preserved through to_dict() / from_dict()."""
        esc = self._make_base_esc(project_id='dark_factory')
        restored = Escalation.from_dict(esc.to_dict())
        assert restored.project_id == 'dark_factory'

    # --- (c) round-trip to_json / from_json ---

    def test_project_id_round_trip_via_to_json_from_json(self):
        """project_id='reify' is preserved through to_json() / from_json().

        A DIFFERENT value from the to_dict case above, so an implementation
        hardcoding one constant cannot satisfy both round-trips.
        """
        esc = self._make_base_esc(project_id='reify')
        restored = Escalation.from_json(esc.to_json())
        assert restored.project_id == 'reify'

    # --- (d) appears in serialised JSON ---

    def test_project_id_appears_in_to_json_output(self):
        """project_id is serialised (not silently dropped) when set."""
        esc = self._make_base_esc(project_id='autopilot_video')
        payload = json.loads(esc.to_json())
        assert 'project_id' in payload
        assert payload['project_id'] == 'autopilot_video'

    # --- (e) legacy JSON backward compat (zero-migration) ---

    def test_from_json_legacy_json_omits_project_id(self):
        """from_json() on JSON without the project_id key returns None — zero migration."""
        old_dict = {
            'id': 'esc-task-1-0001',
            'task_id': 'task-1',
            'agent_role': 'implementer',
            'severity': 'blocking',
            'category': 'scope_violation',
            'summary': 'legacy escalation without project_id',
            'detail': '',
            'suggested_action': '',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'status': 'pending',
            'resolution': None,
            'worktree': None,
            'workflow_state': None,
            'level': 0,
            'resolved_at': None,
            'resolved_by': None,
            'resolution_turns': None,
            'dedupe_count': 0,
            'dedupe_children': [],
            'dedupe_fingerprint': None,
            'members': [],
            'root_cause': '',
            'options': [],
            'train_state': None,
            # NOTE: project_id is intentionally absent
        }
        restored = Escalation.from_json(json.dumps(old_dict))
        assert restored.project_id is None, (
            f'Expected project_id=None for legacy JSON, got {restored.project_id!r}'
        )


class TestNoteToFileField:
    """`note_to_file` — a filer-declared record that requests nothing
    (plans/plan-deviation-recording-prd.md D2).

    These tests pin the FIELD's default and round-trip only; the never-pending
    invariant is pinned at its enforcement points in test_note_to_file.py.
    """

    def _make_base_esc(self, **overrides) -> Escalation:
        return Escalation(
            id='esc-5751-1',
            task_id='5751',
            agent_role='implementer',
            severity='info',
            category='design_concern',
            summary='test escalation for note_to_file',
            **overrides,
        )

    def test_note_to_file_default_is_false(self):
        """Escalation constructed without note_to_file has note_to_file=False."""
        assert self._make_base_esc().note_to_file is False

    def test_from_dict_legacy_dict_omits_note_to_file(self):
        """from_dict() on a dict without the note_to_file key yields False — zero migration."""
        legacy = self._make_base_esc().to_dict()
        del legacy['note_to_file']
        assert Escalation.from_dict(legacy).note_to_file is False

    def test_note_to_file_round_trips(self):
        """note_to_file=True survives to_dict/from_dict and to_json/from_json."""
        esc = self._make_base_esc(note_to_file=True)
        assert Escalation.from_dict(esc.to_dict()).note_to_file is True
        assert Escalation.from_json(esc.to_json()).note_to_file is True
