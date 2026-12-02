"""Which commits a branch's landing merge brought into main."""

from __future__ import annotations

from dataclasses import dataclass

from orchestrator.git_ops import GitOps, GitQueryFailed


@dataclass(frozen=True)
class BranchLandingMembership:
    """A branch's landing marker on main (None when it never landed by one) and whether it brought a commit in."""

    landing_merge: str | None
    introduced: bool


async def branch_landing_membership(git_ops: GitOps, sha: str, branch: str) -> BranchLandingMembership:
    """Whether *branch*'s landing merge M brought *sha* into main: *sha* is reachable from M and not from M^1.

    The marker on main is the authority, so the answer holds after the branch
    ref is deleted or moved.  Raises :class:`GitQueryFailed` when git cannot
    answer, never reading that as "not introduced".
    """
    marker = await git_ops.find_merge_marker_checked(branch)
    if marker is None:
        return BranchLandingMembership(landing_merge=None, introduced=False)
    introduced = (
        await _is_ancestor(git_ops, sha, marker)
        and not await _is_ancestor(git_ops, sha, f'{marker}^1')
    )
    return BranchLandingMembership(landing_merge=marker, introduced=introduced)


async def _is_ancestor(git_ops: GitOps, ancestor: str, descendant: str) -> bool:
    answer = await git_ops.is_ancestor_checked(ancestor, descendant)
    if answer is None:
        raise GitQueryFailed(f'is-ancestor {ancestor} {descendant} could not be answered')
    return answer
