"""Tests for orchestrator.pause_policy: the pause-class enum and its policy table."""
from __future__ import annotations

import pytest

from orchestrator.pause_policy import (
    Bound,
    HaltNotPermittedError,
    LiveRecovery,
    PauseClass,
    PausePolicy,
    Rehydration,
    Retestability,
    policy_for,
    stored_pause_class,
)


class TestPauseClass:
    def test_has_exactly_the_six_classes(self):
        assert {c.value for c in PauseClass} == {
            'ewa_rate',
            'park_stop',
            'cost_ceiling',
            'no_landings',
            'watcher_guard',
            'operator',
        }

    def test_watcher_guard_is_an_enum_member(self):
        assert PauseClass.WATCHER_GUARD.value == 'watcher_guard'


class TestPolicyFor:
    @pytest.mark.parametrize('pause_class', list(PauseClass))
    def test_table_is_total_and_self_keyed(self, pause_class):
        assert policy_for(pause_class).pause_class is pause_class

    def test_accepts_a_plain_string_equal_to_a_member_value(self):
        assert policy_for('ewa_rate').pause_class is PauseClass.EWA_RATE

    def test_rejects_a_non_member_naming_it_and_the_valid_values(self):
        with pytest.raises(ValueError) as excinfo:
            policy_for('bogus')
        message = str(excinfo.value)
        assert 'bogus' in message
        for pause_class in PauseClass:
            assert pause_class.value in message


def _policy(
    pause_class: PauseClass,
    predicate_retestable: Retestability,
    *,
    rehydration: Rehydration = Rehydration.REASSERT,
    live_recovery: LiveRecovery = LiveRecovery.NEVER,
    may_halt: bool = True,
    persisted: bool = True,
    bound: Bound = Bound.UNBOUNDED,
) -> PausePolicy:
    return PausePolicy(
        pause_class=pause_class,
        may_halt=may_halt,
        predicate_retestable=predicate_retestable,
        persisted=persisted,
        rehydration=rehydration,
        live_recovery=live_recovery,
        bound=bound,
    )


class TestPolicyTable:
    @pytest.mark.parametrize(
        'expected',
        [
            _policy(
                PauseClass.EWA_RATE,
                Retestability.NO,
                may_halt=False,
                persisted=False,
                rehydration=Rehydration.NOT_APPLICABLE,
                live_recovery=LiveRecovery.NOT_APPLICABLE,
                bound=Bound.NOT_APPLICABLE,
            ),
            _policy(
                PauseClass.PARK_STOP,
                Retestability.NO,
                may_halt=False,
                persisted=False,
                rehydration=Rehydration.NOT_APPLICABLE,
                live_recovery=LiveRecovery.NOT_APPLICABLE,
                bound=Bound.NOT_APPLICABLE,
            ),
            _policy(PauseClass.COST_CEILING, Retestability.YES),
            _policy(
                PauseClass.NO_LANDINGS,
                Retestability.PARTIAL,
                live_recovery=LiveRecovery.OWN_EVIDENCE,
            ),
            _policy(PauseClass.WATCHER_GUARD, Retestability.NO),
            _policy(PauseClass.OPERATOR, Retestability.NOT_APPLICABLE),
        ],
        ids=lambda policy: policy.pause_class.value,
    )
    def test_row_matches_current_behaviour(self, expected):
        assert policy_for(expected.pause_class) == expected

    def test_halting_classes_without_a_retestable_predicate(self):
        """The load-bearing rule's ratchet (PRD §1): only these may still halt blind."""
        blind_halters = {
            c
            for c in PauseClass
            if policy_for(c).may_halt
            and policy_for(c).predicate_retestable is Retestability.NO
        }
        assert blind_halters == {PauseClass.WATCHER_GUARD}


class TestRequireMayHalt:
    def test_raises_for_a_class_that_may_not_halt(self):
        policy = _policy(PauseClass.EWA_RATE, Retestability.NO, may_halt=False)
        with pytest.raises(HaltNotPermittedError) as excinfo:
            policy.require_may_halt()
        message = str(excinfo.value)
        assert 'ewa_rate' in message
        assert 'invariant 1' in message

    def test_returns_none_for_a_class_that_may_halt(self):
        policy = _policy(PauseClass.COST_CEILING, Retestability.YES)
        assert policy.require_may_halt() is None

    def test_ewa_rate_may_not_halt(self):
        """PRD §6 invariant 1 at the table: the EWA escalates and never halts (task 4687)."""
        with pytest.raises(HaltNotPermittedError, match='ewa_rate'):
            policy_for(PauseClass.EWA_RATE).require_may_halt()

    def test_park_stop_may_not_halt(self):
        """PRD §6 invariant 1 at the table: the park-stop escalates and never halts (task 4688)."""
        with pytest.raises(HaltNotPermittedError, match='park_stop'):
            policy_for(PauseClass.PARK_STOP).require_may_halt()


class TestStoredPauseClass:
    def test_null_reads_as_operator(self):
        assert stored_pause_class(None) is PauseClass.OPERATOR

    def test_member_value_reads_as_its_class(self):
        assert stored_pause_class('cost_ceiling') is PauseClass.COST_CEILING

    def test_unrecognised_value_reads_as_operator(self):
        assert stored_pause_class('not-a-class') is PauseClass.OPERATOR
