"""Build a base commit from main and several branch tips in the object store,
and record its edges (task 12587; PRD ``plans/start-on-queued-work-prd.md``
section 5.5 step 2).

The base is a chain of two-parent merge commits on top of main, one per tip in
merge order (first-enqueue time, then THE id tie-break): the first parent is
the base so far, the second the tip.  git computes each merge base from real
commits, so a tip whose history already holds an earlier tip merges
correctly.  A tip already contained still gets its commit, so the base is
never main.  Each build stamps its commits with an id of its own, so two
builds of the same tips in the same second never share a base, nor race to
write its edges.  Only objects and the ledger's edge refs are written: the
builder takes no worktree, so it cannot touch one.

A base that cannot be built is a :class:`BaseRefusal` whose reason is
structured, so a caller can tell content (tips that do not merge) from a git
fault and from a ledger fault.  A caller's bad input raises ValueError instead.

Layering: this module imports ``orchestrator/src/orchestrator/branch_stack.py``,
``orchestrator/src/orchestrator/ref_ledger.py`` and
``orchestrator/src/orchestrator/id_tie_break.py`` downward, and none of them
imports it.  The git runner is injected, as
``orchestrator/src/orchestrator/branch_stack.py::restack_trial`` receives it.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from orchestrator.branch_stack import (
    BaseEdge,
    BaseEdgesRead,
    StackBaseLedger,
    TreeMergeOutcome,
    merge_in_object_store,
    one_edge_per_task,
    require_full_sha,
)
from orchestrator.id_tie_break import id_tie_break
from orchestrator.ref_ledger import GitRunner


@dataclass(frozen=True)
class BaseTip:
    """*edge*'s tip, and when its task was first enqueued to merge (epoch seconds)."""

    edge: BaseEdge
    first_enqueued_at: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.first_enqueued_at):
            raise ValueError(
                f'a base tip needs a finite first-enqueue time, got {self.first_enqueued_at!r}',
            )


@dataclass(frozen=True)
class BuiltBase:
    """The base *commit* built on *main* from *tips*, in merge order: never main
    itself, and one tip per task."""

    commit: str
    main: str
    tips: tuple[BaseTip, ...]

    def __post_init__(self) -> None:
        require_full_sha(self.commit, 'a built base commit')
        require_full_sha(self.main, 'the main a base was built on')
        one_edge_per_task(tip.edge for tip in self.tips)
        if self.commit == self.main:
            raise ValueError(f'a built base cannot be main itself, got {self.commit} for both')

    @property
    def edges(self) -> frozenset[BaseEdge]:
        return frozenset(tip.edge for tip in self.tips)


class BaseRefusalReason(StrEnum):
    #: The tips, or a tip and main, conflict.
    TIPS_DO_NOT_MERGE = 'tips_do_not_merge'
    #: Main or a tip did not resolve, a merge had no answer, or a commit failed.
    GIT_FAILED = 'git_failed'
    #: The edges did not read back as written.
    EDGES_UNRECORDED = 'edges_unrecorded'


@dataclass(frozen=True)
class BaseRefusal:
    """No base was built from *tips*, all of them in merge order.

    ``failed_tip`` is the tip whose merge stopped the build (always set for
    TIPS_DO_NOT_MERGE), and only TIPS_DO_NOT_MERGE names conflicted paths.
    """

    reason: BaseRefusalReason
    tips: tuple[BaseTip, ...]
    failed_tip: BaseTip | None = None
    conflicted_paths: tuple[str, ...] = ()
    detail: str = ''

    def __post_init__(self) -> None:
        if not self.tips:
            raise ValueError(f'a {self.reason} refusal needs the tips it refused, got none')
        content = self.reason is BaseRefusalReason.TIPS_DO_NOT_MERGE
        if content and self.failed_tip is None:
            raise ValueError(f'a {self.reason} refusal needs the tip that failed')
        if self.failed_tip is not None and self.failed_tip not in self.tips:
            raise ValueError(
                f'the failed tip of task {self.failed_tip.edge.task!r} is not one of the refused tips',
            )
        if self.conflicted_paths and not content:
            raise ValueError(
                f'a {self.reason} refusal cannot name conflicted paths {self.conflicted_paths}',
            )


@dataclass(frozen=True)
class _Refusals:
    """Builds every refusal of one build, each carrying all *tips* in merge order."""

    tips: tuple[BaseTip, ...]

    def refuse(
        self, reason: BaseRefusalReason, *, failed_tip: BaseTip | None = None,
        conflicted_paths: tuple[str, ...] = (), detail: str = '',
    ) -> BaseRefusal:
        return BaseRefusal(reason, self.tips, failed_tip, conflicted_paths, detail)


def _merge_order(tips: Iterable[BaseTip]) -> tuple[BaseTip, ...]:
    return tuple(
        sorted(tips, key=lambda tip: (tip.first_enqueued_at, id_tie_break(tip.edge.task))),
    )


async def build_base(
    run: GitRunner, repo_root: Path, *, main: str, tips: Sequence[BaseTip],
) -> BuiltBase | BaseRefusal:
    """Merge *tips* onto *main* in merge order, in the object store, and record
    the base's edges.  Refuses rather than raises on anything git or the
    ledger answers; raises ValueError for no tips or two tips of one task."""
    edges = one_edge_per_task(tip.edge for tip in tips)
    ordered = _merge_order(tips)
    refusals = _Refusals(ordered)
    rc, out, err = await run(['git', 'rev-parse', '--verify', f'{main}^{{commit}}'], cwd=repo_root)
    if rc != 0:
        return refusals.refuse(
            BaseRefusalReason.GIT_FAILED,
            detail=f'main {main!r} does not resolve: {err.strip() or f"exit {rc}"}',
        )
    main_sha = base = out.strip()
    build_id = uuid.uuid4().hex
    for tip in ordered:
        merged = await _merge_tip(run, repo_root, base, tip, refusals, build_id=build_id)
        if isinstance(merged, BaseRefusal):
            return merged
        base = merged
    read = await StackBaseLedger(repo_root, run).record_edges(base, edges)
    if not read.names(edges):
        return refusals.refuse(
            BaseRefusalReason.EDGES_UNRECORDED, detail=_read_back_detail(base, read),
        )
    return BuiltBase(base, main_sha, ordered)


async def _merge_tip(
    run: GitRunner, repo_root: Path, base: str, tip: BaseTip, refusals: _Refusals, *,
    build_id: str,
) -> str | BaseRefusal:
    """The merge commit of *tip* onto *base*, stamped with *build_id*, or the
    refusal that stops the build."""
    edge = tip.edge
    merged = await merge_in_object_store(run, repo_root, ours=base, theirs=edge.tip)
    if merged.outcome is TreeMergeOutcome.CONFLICT:
        return refusals.refuse(
            BaseRefusalReason.TIPS_DO_NOT_MERGE, failed_tip=tip,
            conflicted_paths=merged.conflicted_paths,
            detail=f'task {edge.task} at {edge.tip[:12]} conflicts with main and the tips before it',
        )
    if merged.outcome is TreeMergeOutcome.UNKNOWN or merged.tree is None:
        return refusals.refuse(
            BaseRefusalReason.GIT_FAILED, failed_tip=tip,
            detail=f'merging task {edge.task} at {edge.tip[:12]}: {merged.detail}',
        )
    message = f'Early-start base: merge task {edge.task} ({edge.kind}) at {edge.tip[:12]}'
    rc, out, err = await run(
        [
            'git', 'commit-tree', merged.tree, '-p', base, '-p', edge.tip,
            '-m', message, '-m', f'Base-build: {build_id}',
        ],
        cwd=repo_root,
    )
    if rc != 0:
        return refusals.refuse(
            BaseRefusalReason.GIT_FAILED, failed_tip=tip,
            detail=f'committing the merge of task {edge.task}: {err.strip() or f"exit {rc}"}',
        )
    return out.strip()


def _read_back_detail(base: str, read: BaseEdgesRead) -> str:
    found = read.detail or ', '.join(
        sorted(f'{edge.kind} {edge.task} at {edge.tip[:12]}' for edge in read.edges),
    )
    return f'the edges of {base} read back {read.state}: {found or "no edges"}'
