"""Which in-flight entries a passing verify's tested tree provably contains (task 10995).

Containment is commit identity on ``InflightEntry.tree``
(plans/merge-pool-batches-prd.md §6.1 tree): an entry ahead is contained when
the tree holds its successor base as a built-on member's merge commit.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

from orchestrator.merge_lane.remerge_base import entry_successor_base
from orchestrator.merge_lane.tested_tree import TestedTree
from orchestrator.merge_lane.types import InflightEntry, InflightVerifyResult

__all__ = ['contained_entries', 'entries_to_adopt', 'stack_is_current']


def _built_on_commits(tree: TestedTree) -> frozenset[str]:
    return frozenset(member.merge_commit for member in tree.members if not member.own)


def stack_is_current(tree: TestedTree, main_sha: str) -> bool:
    """Whether main is still *tree*'s root, or moved only by landing a built-on member."""
    main = main_sha.strip()
    if not main or tree.root_commit is None:
        return False
    return main == tree.root_commit or main in _built_on_commits(tree)


def contained_entries(
    tree: TestedTree, ahead: Sequence[InflightEntry],
) -> tuple[InflightEntry, ...]:
    """The newest run of *ahead* (oldest first) whose successor bases *tree* holds.

    Walked newest to oldest: a passthrough is skipped, and the first entry
    the tree does not hold ends the run.
    """
    held = _built_on_commits(tree)
    run: list[InflightEntry] = []
    for entry in reversed(ahead):
        base = entry_successor_base(entry)
        if base is None:
            continue
        if base not in held:
            break
        run.append(entry)
    return tuple(reversed(run))


class _Claim(enum.Enum):
    ADOPT = 'adopt'
    KEEP = 'keep'
    REFUSE = 'refuse'


_LANDED = frozenset({'done', 'already_merged'})


def _delivered(entry: InflightEntry) -> _Claim | None:
    """KEEP a delivered landing, REFUSE any other delivery, None while undelivered.

    Read off the request alone: a terminal verify path resolves the request
    before its task finishes unwinding."""
    future = entry.item.request.result
    if not future.done():
        return None
    if future.cancelled() or future.exception() is not None:
        return _Claim.REFUSE
    return _Claim.KEEP if future.result().status in _LANDED else _Claim.REFUSE


def _claim(entry: InflightEntry) -> _Claim:
    """ADOPT an undecided or undelivered-red entry; KEEP one already decided
    on its own pass, a vouch or a landing; REFUSE one whose finalize will fail."""
    task = entry.verify_task
    if entry.vacated:
        return _Claim.REFUSE
    if entry.lands_on_vouch or task is None:
        return _Claim.KEEP
    delivered = _delivered(entry)
    if delivered is not None:
        return delivered
    if not task.done():
        return _Claim.ADOPT
    if task.cancelled() or task.exception() is not None:
        return _Claim.REFUSE
    result = task.result()
    if not isinstance(result, InflightVerifyResult) or result.status is not None:
        return _Claim.REFUSE
    return _Claim.KEEP if result.outcome is None else _Claim.ADOPT


def entries_to_adopt(contained: Sequence[InflightEntry]) -> tuple[InflightEntry, ...]:
    """The entries of *contained* a green verify lands on its verdict, in order;
    none at all when any of them is vacated, delivered or its verify broke."""
    claims = [(entry, _claim(entry)) for entry in contained]
    if any(claim is _Claim.REFUSE for _, claim in claims):
        return ()
    return tuple(entry for entry, claim in claims if claim is _Claim.ADOPT)
