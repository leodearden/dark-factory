"""Whether a landing re-runs the post-landing type-check (task 10998).

A merge verify's unscoped type gate is fail-closed: it passes only when every
module it checks is clean on the verified tree.  The post-landing type-check
(``gates.py::_check_post_merge_pyright``) is a fail-open signal over a subset of
those modules.  Leo ruled on 2026-11-20 that the signal is redundant where a
passed gate already covers the landed commit:

1. a landed commit whose tree is the tree the gate passed on needs no check
   (``skipped_tree_verified``);
2. a pass on the laptop alone counts;
3. chain members below a verified tip need no check of their own
   (``skipped_vouched``).

Everything else keeps running it (``ran``), as it does today.

What "covered" means per landing kind:

- A front request landing the commit it verified: tree verified.
- A front request rebased by the compare-and-swap and cleared without a fresh
  verify: tree verified only when the rebase left the tree identical, else ran.
  A full re-verify is its own dispatch and earns its own coverage.
- A chain: every member below the tip is an ancestor of it, so vouched; the
  last link is the tip itself, so tree verified.
- An entry adopted on a containing verify's vouch: vouched only when that
  verify's commit really contains its commit.
- Trains, narrow and trivial verdicts, and any runner that reports no tree
  carry no coverage, so the check runs.

"Vouched" is decided by commit ancestry, not by the adoption record
(``InflightEntry.vouch``): task 10995 found that a head could be adopted on a
tip that did not contain it, and a vouch keyed on that record would skip the
check for exactly such an uncovered entry.  The vouch also requires the gated commit's own
tree to be the tree the gate reported, so the lane's pairing of a reported tree
with the commit it dispatched is proved at use rather than trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PostLandingTypecheck(StrEnum):
    """What one landing did about the post-landing type-check.

    ``ran`` means coverage did not skip the check, not that a type command
    ran: a landing with no module carrying a ``type_check_command`` records
    ``ran`` and runs nothing, so a count of real check runs leaves those out.
    """

    ran = 'ran'
    skipped_tree_verified = 'skipped_tree_verified'
    skipped_vouched = 'skipped_vouched'


@dataclass(frozen=True)
class TypecheckCoverage:
    """A passed merge verify's type gate: the commit it was dispatched on, and
    the tree its fail-closed unscoped type gate passed on."""

    gate_commit: str
    gate_tree: str

    def __post_init__(self) -> None:
        if not self.gate_commit or not self.gate_tree:
            raise ValueError(
                'TypecheckCoverage needs a non-empty gate_commit and gate_tree, '
                f'got gate_commit={self.gate_commit!r} gate_tree={self.gate_tree!r}'
            )

    @classmethod
    def reported(cls, gate_commit: str, gate_tree: str | None) -> TypecheckCoverage | None:
        """The coverage a verify of *gate_commit* reported, or ``None`` when it
        reported no tree."""
        if not gate_tree:
            return None
        return cls(gate_commit=gate_commit, gate_tree=gate_tree)


def post_landing_typecheck(
    coverage: TypecheckCoverage | None,
    *,
    landed_tree: str | None,
    gate_commit_tree: str | None,
    landed_below_gate: bool,
) -> PostLandingTypecheck:
    """Decide the post-landing type-check for one landed commit.

    *landed_tree* is the landed commit's tree, *gate_commit_tree* the gated
    commit's own tree, and *landed_below_gate* whether the landed commit is an
    ancestor of the gated commit.  An unknown tree is ``None``.
    """
    if coverage is None:
        return PostLandingTypecheck.ran
    if landed_tree == coverage.gate_tree:
        return PostLandingTypecheck.skipped_tree_verified
    if landed_below_gate and gate_commit_tree == coverage.gate_tree:
        return PostLandingTypecheck.skipped_vouched
    return PostLandingTypecheck.ran
