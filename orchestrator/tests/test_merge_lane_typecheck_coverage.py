"""Whether a landing re-runs the post-landing type-check (task 10998).

``orchestrator.merge_lane.typecheck_coverage`` holds the coverage fact a passed
merge verify hands its landing, and the one pure decision over it.
"""

from __future__ import annotations

import pytest

from orchestrator.merge_lane.typecheck_coverage import (
    PostLandingTypecheck,
    TypecheckCoverage,
    post_landing_typecheck,
)

_GATE = TypecheckCoverage(gate_commit='c-gate', gate_tree='t1')


class TestPostLandingTypecheck:
    def test_no_coverage_runs_the_check_even_when_every_other_fact_would_vouch(self) -> None:
        assert (
            post_landing_typecheck(
                None, landed_tree='t1', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.ran
        )

    def test_a_landed_tree_equal_to_the_gate_tree_is_tree_verified(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t1', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.skipped_tree_verified
        )

    def test_tree_verified_needs_neither_ancestry_nor_the_gate_commit_tree(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t1', gate_commit_tree=None, landed_below_gate=False
            )
            is PostLandingTypecheck.skipped_tree_verified
        )

    def test_a_landing_below_the_gated_commit_with_the_gate_tree_is_vouched(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t2', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.skipped_vouched
        )

    def test_a_landing_outside_the_gated_commit_runs_the_check(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t2', gate_commit_tree='t1', landed_below_gate=False
            )
            is PostLandingTypecheck.ran
        )

    @pytest.mark.parametrize('gate_commit_tree', ['t9', None])
    def test_a_gated_commit_whose_tree_is_not_the_checked_tree_runs_the_check(
        self, gate_commit_tree: str | None
    ) -> None:
        assert (
            post_landing_typecheck(
                _GATE,
                landed_tree='t2',
                gate_commit_tree=gate_commit_tree,
                landed_below_gate=True,
            )
            is PostLandingTypecheck.ran
        )

    def test_an_unknown_landed_tree_outside_the_gated_commit_runs_the_check(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree=None, gate_commit_tree='t1', landed_below_gate=False
            )
            is PostLandingTypecheck.ran
        )


class TestTypecheckCoverage:
    @pytest.mark.parametrize('gate_tree', [None, ''])
    def test_reported_without_a_tree_is_no_coverage(self, gate_tree: str | None) -> None:
        assert TypecheckCoverage.reported(gate_commit='c', gate_tree=gate_tree) is None

    def test_reported_with_a_tree_reads_back(self) -> None:
        coverage = TypecheckCoverage.reported(gate_commit='c', gate_tree='t')
        assert coverage == TypecheckCoverage(gate_commit='c', gate_tree='t')
        assert coverage is not None
        assert (coverage.gate_commit, coverage.gate_tree) == ('c', 't')

    @pytest.mark.parametrize(
        ('gate_commit', 'gate_tree'), [('', 't'), ('c', ''), ('', '')]
    )
    def test_an_empty_field_is_refused_naming_the_invariant_and_the_values(
        self, gate_commit: str, gate_tree: str
    ) -> None:
        with pytest.raises(ValueError) as caught:
            TypecheckCoverage(gate_commit=gate_commit, gate_tree=gate_tree)
        message = str(caught.value)
        assert 'non-empty' in message
        assert f'gate_commit={gate_commit!r}' in message
        assert f'gate_tree={gate_tree!r}' in message


def test_the_decision_vocabulary_is_the_runs_db_payload_vocabulary() -> None:
    assert [member.value for member in PostLandingTypecheck] == [
        'ran',
        'skipped_tree_verified',
        'skipped_vouched',
    ]
