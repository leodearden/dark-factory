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
    its chain's lane or its gate candidate's worktree.  A LOCAL verify still
    running and naming no pool lane may hold one it has not published yet:
    ``GitOps.acquire_spec_lane`` keeps the lane ASSIGNED through its re-seed,
    and a chain build publishes its lane only when the build returns.  Each
    such entry therefore excuses one unnamed lane.
    """
    if pool is None:
        return []
    entries = list(live_entries)
    named = set().union(*(_pool_lanes_named(pool, entry) for entry in entries))
    unnamed = [
        lane for lane in pool.lane_paths() if pool.is_assigned(lane) and lane not in named
    ]
    allowance = sum(1 for entry in entries if _may_be_acquiring(pool, entry))
    if len(unnamed) <= allowance:
        return []
    return [
        'spec-lane leak: ASSIGNED _spec- lanes named by no in-flight verify: '
        f'{", ".join(lane.name for lane in unnamed)} '
        f'(unnamed={len(unnamed)}, mid-acquire allowance={allowance})'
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


def _may_be_acquiring(pool: WarmLanePool, entry: InflightEntry) -> bool:
    verify = entry.verify_task
    return (
        verify is not None
        and not verify.done()
        and entry.lease is not None
        and entry.lease.is_local
        and not _pool_lanes_named(pool, entry)
    )
