"""The one base-choice policy: where a merge is built, the live frontier tip or main.

The live tip is the NEWEST frontier entry that can still land; entries above
it that cannot are walked past.  With no live entry, or no permit to stack
with, the item falls to main with the reason recorded
(plans/merge-lane-policy-prd.md D1 as amended by task 11002; contract §6).
Recovery re-merges claim it through :func:`claim_remerge_base`, and a
dispatch applies it through :func:`dispatch_anchor`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Container, Sequence

from orchestrator.merge_lane.speculation_controller import PermitLedger
from orchestrator.merge_lane.types import (
    InflightEntry,
    InflightVerifyResult,
    RealMergeItem,
    RemergeBase,
    SpecPermit,
)
from orchestrator.merge_verify_facts import RemergeReason


def entry_commit(entry: InflightEntry) -> str | None:
    """*entry*'s merge commit, or None when its item built none."""
    item = entry.item
    if isinstance(item, RealMergeItem) and item.merge_result.merge_commit:
        return item.merge_result.merge_commit.strip() or None
    return None


def entry_successor_base(entry: InflightEntry) -> str | None:
    """What a successor of *entry* stacks on: the chain tip when *entry*'s
    dispatch chained links (task 7720), else *entry*'s own merge commit."""
    chain = entry.chain
    if chain is not None and chain.links:
        return chain.tip.strip() or None
    return entry_commit(entry)


def entry_bases(entry: InflightEntry) -> frozenset[str]:
    """Every commit *entry* stands for: its own merge commit and its successor base."""
    return frozenset(filter(None, (entry_commit(entry), entry_successor_base(entry))))


def frontier_tip(entries: Sequence[InflightEntry]) -> str | None:
    """The newest successor base among *entries*, or None when there is none."""
    for entry in reversed(entries):
        base = entry_successor_base(entry)
        if base is not None:
            return base
    return None


def _verify_alive(entry: InflightEntry) -> bool:
    task = entry.verify_task
    if entry.gate is not None or task is None or task.cancelled():
        return False
    if not task.done():
        return True
    if task.exception() is not None:
        return False
    result = task.result()
    return (
        isinstance(result, InflightVerifyResult)
        and result.outcome is None
        and result.status is None
    )


def _breaks_chain(entry: InflightEntry, main_sha: str, dead_bases: Container[str]) -> bool:
    """INV-3's base-dead-and-not-main rule (worker.py::_chain_dead_link), plus
    the entry's own commit or its successor base being dead."""
    item = entry.item
    if not isinstance(item, RealMergeItem):
        return False
    base = item.base_sha.strip()
    if base and base != main_sha and base in dead_bases:
        return True
    return any(sha in dead_bases for sha in entry_bases(entry))


def _owner_refusal(
    at: int, main_sha: str, dead_bases: Container[str], frontier: Sequence[InflightEntry],
) -> RemergeReason | None:
    """Why the entry at *at* cannot anchor a successor, or None when it can:
    its successor base is dead, an entry up to it breaks the chain or is
    vacated, or its own verify is no longer alive."""
    if entry_successor_base(frontier[at]) in dead_bases:
        return RemergeReason.TIP_DEAD
    chain = frontier[:at + 1]
    if any(_breaks_chain(entry, main_sha, dead_bases) for entry in chain):
        return RemergeReason.TIP_DEAD
    if any(entry.vacated for entry in chain):
        return RemergeReason.TIP_VACATED
    if not _verify_alive(frontier[at]):
        return RemergeReason.TIP_VERIFY_DEAD
    return None


def _newest_live_base(
    main_sha: str, dead_bases: Container[str], frontier: Sequence[InflightEntry],
) -> RemergeBase:
    """Walk *frontier* newest to oldest to the first entry with no refusal.

    With none, the reason is the newest refusal's, or NO_TIP when nothing
    was refused.  A base equal to *main_sha* ends the walk: it and every
    entry below it have landed.
    """
    newest_refusal: RemergeReason | None = None
    for at in reversed(range(len(frontier))):
        base = entry_successor_base(frontier[at])
        if base is None:
            continue
        if base == main_sha:
            break
        refusal = _owner_refusal(at, main_sha, dead_bases, frontier)
        if refusal is None:
            return RemergeBase(base, RemergeReason.LIVE_TIP)
        newest_refusal = newest_refusal or refusal
    return RemergeBase(None, newest_refusal or RemergeReason.NO_TIP)


def choose_remerge_base(
    main_sha: str,
    dead_bases: Container[str],
    frontier: Sequence[InflightEntry],
    *,
    permit_available: bool,
) -> RemergeBase:
    """Anchor on the newest live *frontier* entry, else fall to main with the reason.

    Live means: its successor base is not main and not dead, its verify is
    alive, and every entry up to it is chain-intact and not vacated.
    *frontier* is ordered oldest first.  A live tip still falls to main when
    no permit is available, since a stacked item must hold one.
    """
    anchor = _newest_live_base(main_sha.strip(), dead_bases, frontier)
    if anchor.speculative and not permit_available:
        return RemergeBase(None, RemergeReason.NO_PERMIT)
    return anchor


def tree_contains(base_sha: str, commit: str, frontier: Sequence[InflightEntry]) -> bool:
    """Whether a tree built on *base_sha* already holds *commit*.

    Read through the frontier's recorded base chain, newest to oldest: a base
    owned by an entry steps to that entry's own base, and a chain tip holds
    its entry's own commit.  It decides only a dispatch's restack, from
    recorded bases, before a tree exists; adoption reads containment off
    InflightEntry.tree instead (merge_lane/contained_entries.py, task 10995).
    """
    target = commit.strip()
    current = base_sha.strip()
    if not target:
        return False
    for entry in reversed(frontier):
        if current == target:
            return True
        item = entry.item
        if current not in entry_bases(entry) or not isinstance(item, RealMergeItem):
            continue
        if current == entry_successor_base(entry) and target in entry_bases(entry):
            return True
        current = item.base_sha.strip()
    return current == target


def _live_permit(permit: SpecPermit | None) -> SpecPermit | None:
    """*permit* while it is still held, else None: a released permit is no permit."""
    return permit if permit is not None and not permit.released else None


@dataclasses.dataclass(frozen=True)
class RemergeClaim:
    """A re-anchor decision and the permit the replacement leaves with: a
    speculative anchor holds exactly one permit, a fall to main holds none."""

    anchor: RemergeBase
    permit: SpecPermit | None

    def __post_init__(self) -> None:
        if self.permit is not None and self.permit.released:
            raise ValueError(
                'RemergeClaim must not hold a released permit; got '
                f'reason={self.anchor.reason.value!r} permit={self.permit!r}',
            )
        if self.anchor.speculative != (self.permit is not None):
            raise ValueError(
                'RemergeClaim holds a permit iff its anchor is speculative; got '
                f'reason={self.anchor.reason.value!r} permit={self.permit!r}',
            )


def claim_remerge_base(
    *,
    main_sha: str,
    dead_bases: Container[str],
    frontier: Sequence[InflightEntry],
    held_permit: SpecPermit | None,
    ledger: PermitLedger[SpecPermit],
) -> RemergeClaim:
    """Decide the anchor once, with the permit already in hand.

    The replacement keeps *held_permit* while it is still live, or takes a
    free slot without waiting; a permit it cannot use (a fall to main) is
    released here.
    """
    held = _live_permit(held_permit)
    taken = held if held is not None else ledger.try_acquire()
    anchor = choose_remerge_base(
        main_sha, dead_bases, frontier, permit_available=taken is not None,
    )
    if taken is not None and not anchor.speculative:
        ledger.release(taken)
        taken = None
    return RemergeClaim(anchor, taken)


@dataclasses.dataclass(frozen=True)
class DispatchAnchor:
    """The base policy's anchor for an item at dispatch, and whether the
    item's tree lacks it, so the item is re-merged onto it first."""

    anchor: RemergeBase
    restack: bool

    def __post_init__(self) -> None:
        if self.restack and not self.anchor.speculative:
            raise ValueError(
                'DispatchAnchor restacks only onto a speculative anchor; got '
                f'reason={self.anchor.reason.value!r} tip={self.anchor.tip!r}',
            )


def dispatch_anchor(
    item: RealMergeItem,
    *,
    main_sha: str,
    dead_bases: Container[str],
    frontier: Sequence[InflightEntry],
    ledger: PermitLedger[SpecPermit],
) -> DispatchAnchor:
    """Where *item* should be built at dispatch, and whether it must restack.

    A permit counts as available when *item* still holds one or the ledger
    has a free slot.  Pure: it never acquires.
    """
    permit_available = _live_permit(item.permit) is not None or ledger.slot_available > 0
    anchor = choose_remerge_base(
        main_sha, dead_bases, frontier, permit_available=permit_available,
    )
    restack = anchor.tip is not None and not tree_contains(item.base_sha, anchor.tip, frontier)
    return DispatchAnchor(anchor, restack)
