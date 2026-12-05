"""A review-suggestion follow-up's reported commit is attributed when its parent task's landing merge brought it into main.

Real git over the scene in ``_review_parent_landing_scene``: ``task/5494``
landed its work and a review amend, ``task/7777`` landed unrelated work, and
both refs are gone.  The follow-up is task 9973, spawned by 5494's review.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from _review_parent_landing_scene import PARENT_BRANCH, ReviewParentScene
from _review_parent_landing_scene import scene as scene
from _scene_git import git
from _workflow_helpers import _make_git_ops

from orchestrator.git_ops import GitOps
from orchestrator.merge_lane.landing_evidence import (
    DifferentialOutcome,
    LandingMethod,
    LandingReason,
    LandingVerdict,
    found_on_main_note,
    validate_reported_landing,
)

pytestmark = pytest.mark.medium

_NOTE = 'architect-reported task already on main; evidence: x'

#: True from the scene's first main commit on, so no commit makes it true.
_ALWAYS_TRUE_CHECK = {'name': 'base-present', 'kind': 'grep', 'pattern': 'base_0001', 'expect': 'present'}


async def _report(
    git_ops: GitOps, sha: str, *,
    review_parent_branch: str | None,
    declared_files: list[str] | None = None,
    delivered_checks: list[dict] | None = None,
) -> LandingVerdict:
    return await validate_reported_landing(
        git_ops, '9973', 'task/9973',
        reported_sha=sha,
        declared_files=declared_files or [],
        delivered_checks=delivered_checks or [],
        delivered_checks_enabled=True,
        review_parent_branch=review_parent_branch,
    )


@pytest.mark.asyncio
class TestReviewParentAttribution:
    async def test_the_parent_landings_amend_is_accepted_and_disclosed(
        self, scene: ReviewParentScene,
    ) -> None:
        verdict = await _report(
            _make_git_ops(scene.root), scene.parent_amend, review_parent_branch=PARENT_BRANCH,
        )

        assert verdict.accepted is True
        assert verdict.reason == LandingReason.landed
        assert verdict.method == LandingMethod.reported_claim
        assert verdict.evidence_sha == scene.parent_amend
        assert verdict.probe['attribution_basis'] == 'review_parent_landing'
        assert verdict.probe['review_parent_branch'] == PARENT_BRANCH
        assert verdict.probe['review_parent_landing_merge'] == scene.parent_landing
        note = found_on_main_note(_NOTE, verdict)
        assert note.startswith(_NOTE)
        assert PARENT_BRANCH in note
        assert scene.parent_landing[:12] in note

    async def test_unconfirmed_delivered_checks_still_reach_the_parents_landing(
        self, scene: ReviewParentScene,
    ) -> None:
        verdict = await _report(
            _make_git_ops(scene.root), scene.parent_amend,
            review_parent_branch=PARENT_BRANCH, delivered_checks=[_ALWAYS_TRUE_CHECK],
        )

        assert verdict.accepted is True
        assert verdict.evidence_sha == scene.parent_amend
        assert verdict.probe['attribution_basis'] == 'review_parent_landing'
        assert verdict.probe['delivered_checks_outcome'] == DifferentialOutcome.no_signal
        assert verdict.rescued_by_delivered_checks is False

    @pytest.mark.parametrize('commit', ['unrelated_work', 'main_only'])
    async def test_a_commit_the_parent_landing_did_not_bring_in_is_refused_as_before(
        self, scene: ReviewParentScene, commit: str,
    ) -> None:
        verdict = await _report(
            _make_git_ops(scene.root), getattr(scene, commit), review_parent_branch=PARENT_BRANCH,
        )

        assert verdict.accepted is False
        assert verdict.reason == LandingReason.no_attribution
        assert verdict.probe['attribution_basis'] == 'nothing_declared'
        assert verdict.evidence_sha is None

    async def test_a_task_no_review_spawned_keeps_todays_refusal(
        self, scene: ReviewParentScene,
    ) -> None:
        verdict = await _report(_make_git_ops(scene.root), scene.parent_amend, review_parent_branch=None)

        assert verdict.reason == LandingReason.no_attribution
        assert verdict.probe['attribution_basis'] == 'nothing_declared'
        assert 'review_parent_landing_merge' not in verdict.probe

    async def test_an_ordinary_declared_files_accept_keeps_its_note(
        self, scene: ReviewParentScene,
    ) -> None:
        verdict = await _report(
            _make_git_ops(scene.root), scene.parent_amend,
            review_parent_branch=None, declared_files=['pkg/review.py'],
        )

        assert verdict.accepted is True
        assert verdict.probe['attribution_basis'] == 'declared_files'
        assert found_on_main_note(_NOTE, verdict) == _NOTE

    async def test_declared_files_the_commit_never_touched_still_refuse(
        self, scene: ReviewParentScene,
    ) -> None:
        verdict = await _report(
            _make_git_ops(scene.root), scene.parent_amend,
            review_parent_branch=PARENT_BRANCH, declared_files=['unrelated/x.py'],
        )

        assert verdict.reason == LandingReason.no_attribution
        assert verdict.probe['attribution_basis'] == 'declared_files_untouched'

    async def test_a_reverted_parent_amend_is_still_accepted(
        self, scene: ReviewParentScene,
    ) -> None:
        """Revert-blind by the non-decay invariant: the amend's patch stays in main's history."""
        scene.revert_on_main(scene.parent_amend)

        verdict = await _report(
            _make_git_ops(scene.root), scene.parent_amend, review_parent_branch=PARENT_BRANCH,
        )

        assert verdict.accepted is True
        assert verdict.reason == LandingReason.landed
        assert verdict.evidence_sha == scene.parent_amend

    async def test_an_empty_commit_the_parent_relanded_is_attributed_then_refused_as_a_no_op(
        self, scene: ReviewParentScene,
    ) -> None:
        """The no-op guard's reachable shape: files attribution reads the same
        ``<sha>^1..<sha>`` diff, so only review-parent attribution can hand
        the guard an empty change."""
        scene.restore_branch(PARENT_BRANCH, scene.parent_amend)
        git(scene.root, 'checkout', PARENT_BRANCH)
        git(scene.root, 'commit', '--allow-empty', '-m', 'amend: nothing left to change')
        empty = git(scene.root, 'rev-parse', 'HEAD')
        git(scene.root, 'checkout', 'main')
        git(scene.root, 'merge', '--no-ff', PARENT_BRANCH, '-m', f'Merge {PARENT_BRANCH} into main')
        relanding = git(scene.root, 'rev-parse', 'HEAD')

        verdict = await _report(
            _make_git_ops(scene.root), empty, review_parent_branch=PARENT_BRANCH,
        )

        assert verdict.accepted is False
        assert verdict.reason == LandingReason.no_op_landing
        assert verdict.probe['attribution_basis'] == 'review_parent_landing'
        assert verdict.probe['review_parent_landing_merge'] == relanding
        assert verdict.probe['net_diff_is_empty'] is True
        assert 'containment_by_ancestry' not in verdict.probe

    async def test_a_root_git_cannot_read_is_a_git_error_not_a_refusal(
        self, scene: ReviewParentScene, tmp_path: Path,
    ) -> None:
        plain = tmp_path / 'plain'
        plain.mkdir()

        verdict = await _report(
            _make_git_ops(plain), scene.parent_amend, review_parent_branch=PARENT_BRANCH,
        )

        assert verdict.reason == LandingReason.git_error
        assert verdict.probe['git_error_stage'] == 'review_parent_landing'
        assert verdict.probe['attribution_basis'] == 'undetermined'
