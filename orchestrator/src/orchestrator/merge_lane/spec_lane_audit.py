"""Report `_spec-` pool lanes held ASSIGNED that no live in-flight verify accounts for (task 11485)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from orchestrator.merge_lane.types import InflightEntry
from orchestrator.warm_lane_pool import WarmLanePool


def spec_lane_leak_violations(
    pool: WarmLanePool | None, live_entries: Iterable[InflightEntry],
) -> list[str]:
    """One violation when more lanes are ASSIGNED unnamed than entries may be acquiring one.

    A lane is named by an entry's verify handle, its adopted ``merge_wt``,
    its chain's lane or its gate candidate's worktree.  A running LOCAL
    verify that has not yet published its worktree may hold a lane it does
    not name: ``GitOps.acquire_spec_lane`` keeps the lane ASSIGNED through
    its re-seed before a speculative swap publishes it on the handle, and a
    chain build publishes its lane only when the build returns.  Each such
    entry excuses one unnamed lane; a verify that already published, even a
    cold or serial worktree, excuses none.
    """
    if pool is None:
        return []
    entries = list(live_entries)
    named = set().union(*(_pool_lanes_named(pool, entry) for entry in entries))
    unnamed = [
        lane for lane in pool.lane_paths() if pool.is_assigned(lane) and lane not in named
    ]
    allowance = sum(1 for entry in entries if _may_be_acquiring(entry))
    if len(unnamed) <= allowance:
        return []
    return [
        'spec-lane leak: ASSIGNED _spec- lanes named by no in-flight verify: '
        f'{", ".join(lane.name for lane in unnamed)} (unnamed={len(unnamed)})'
    ]


def _named_paths(entry: InflightEntry) -> Iterator[Path]:
    if entry.verify_wt is not None and entry.verify_wt.merge_wt is not None:
        yield entry.verify_wt.merge_wt
    if entry.merge_wt is not None:
        yield entry.merge_wt
    if entry.chain is not None and entry.chain.lane is not None:
        yield entry.chain.lane
    if entry.gate is not None:
        yield entry.gate.candidate.merge_wt


def _pool_lanes_named(pool: WarmLanePool, entry: InflightEntry) -> set[Path]:
    return {lane for path in _named_paths(entry) if (lane := pool.canonical_lane(path)) is not None}


def _may_be_acquiring(entry: InflightEntry) -> bool:
    verify = entry.verify_task
    return (
        verify is not None
        and not verify.done()
        and entry.lease is not None
        and entry.lease.is_local
        and _nothing_published(entry)
    )


def _nothing_published(entry: InflightEntry) -> bool:
    """The verify builds a planned chain first and swaps only when no chain came back."""
    handle = entry.verify_wt
    if entry.chain is not None or handle is None or handle.swapped:
        return False
    return entry.item.speculative or entry.chain_plan is not None
