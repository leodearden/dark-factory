"""Tests for orchestrator.warm_base_promote: the promote-by-need policy (task 6696 ruling 2)."""

import pytest

from orchestrator.warm_base_promote import (
    BaseLag,
    PromoteDecision,
    PromotePolicy,
    PromoteReason,
    decide_promote,
)

_STAMP = 'a' * 40
_CARGO_PATHS = ('Cargo.lock', 'rust-toolchain.toml')


def _policy(max_landings_behind: int = 50) -> PromotePolicy:
    return PromotePolicy(max_landings_behind=max_landings_behind, on_change_paths=_CARGO_PATHS)


class TestDecidePromote:
    def test_an_unreadable_stamp_is_due(self) -> None:
        lag = BaseLag(stamp=None, landings_behind=None, build_inputs_changed=None)
        decision = decide_promote(lag, _policy())
        assert decision.reason is PromoteReason.STAMP_UNREADABLE
        assert decision.due
        assert decision.lag == lag

    @pytest.mark.parametrize(
        ('landings_behind', 'build_inputs_changed'),
        [(None, False), (3, None), (None, None)],
    )
    def test_a_stamp_git_cannot_measure_is_due(
        self, landings_behind: int | None, build_inputs_changed: bool | None,
    ) -> None:
        lag = BaseLag(
            stamp=_STAMP, landings_behind=landings_behind, build_inputs_changed=build_inputs_changed,
        )
        decision = decide_promote(lag, _policy())
        assert decision.reason is PromoteReason.STAMP_UNRESOLVABLE
        assert decision.due

    def test_changed_build_inputs_win_over_a_small_lag(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=1, build_inputs_changed=True)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.BUILD_INPUTS_CHANGED
        assert decision.due

    def test_more_than_the_maximum_landings_behind_is_due(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=51, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.BEHIND
        assert decision.due

    def test_exactly_the_maximum_landings_behind_is_not_due(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=50, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.WITHIN_LAG
        assert not decision.due

    def test_a_zero_maximum_promotes_after_every_eligible_landing(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=1, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(0))
        assert decision.reason is PromoteReason.BEHIND
        assert decision.due


class TestPromoteDecisionDueness:
    @pytest.mark.parametrize('reason', list(PromoteReason))
    def test_due_follows_from_the_reason(self, reason: PromoteReason) -> None:
        not_due = {PromoteReason.PIN_FAILED, PromoteReason.WITHIN_LAG}
        assert PromoteDecision(reason=reason, lag=None).due is (reason not in not_due)
