"""Build a base commit from main and several branch tips in the object store,
and record its edges (task 12587; PRD ``plans/start-on-queued-work-prd.md``
section 5.5 step 2).

The base is a chain of two-parent merge commits on top of main, one per tip in
merge order (first-enqueue time, then THE id tie-break): the first parent is
the base so far, the second the tip.  git computes each merge base from real
commits, so a tip whose history already holds an earlier tip merges
correctly.  A tip already contained still gets its commit, so the base is
never main.  Only objects and the ledger's edge refs are written: the builder
takes no worktree, so it cannot touch one.

Layering: this module imports ``orchestrator/src/orchestrator/branch_stack.py``,
``orchestrator/src/orchestrator/ref_ledger.py`` and
``orchestrator/src/orchestrator/id_tie_break.py`` downward, and none of them
imports it.  The git runner is injected, as
``orchestrator/src/orchestrator/branch_stack.py::restack_trial`` receives it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from orchestrator.branch_stack import (
    BaseEdge,
    StackBaseLedger,
    TreeMergeOutcome,
    merge_in_object_store,
)
from orchestrator.id_tie_break import id_tie_break
from orchestrator.ref_ledger import GitRunner, git_out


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
    """The base *commit* built on *main* from *tips*, in merge order."""

    commit: str
    main: str
    tips: tuple[BaseTip, ...]

    @property
    def edges(self) -> frozenset[BaseEdge]:
        return frozenset(tip.edge for tip in self.tips)


def _merge_order(tips: Iterable[BaseTip]) -> tuple[BaseTip, ...]:
    return tuple(
        sorted(tips, key=lambda tip: (tip.first_enqueued_at, id_tie_break(tip.edge.task))),
    )


async def build_base(
    run: GitRunner, repo_root: Path, *, main: str, tips: Sequence[BaseTip],
) -> BuiltBase:
    """Merge *tips* onto *main* in merge order, in the object store, and record
    the base's edges."""
    ordered = _merge_order(tips)
    main_sha = (await git_out(run, repo_root, 'rev-parse', '--verify', f'{main}^{{commit}}')).strip()
    base = main_sha
    for tip in ordered:
        base = await _merge_tip(run, repo_root, base, tip)
    await StackBaseLedger(repo_root, run).record_edges(base, (tip.edge for tip in ordered))
    return BuiltBase(base, main_sha, ordered)


async def _merge_tip(run: GitRunner, repo_root: Path, base: str, tip: BaseTip) -> str:
    """The merge commit of *tip* onto *base*."""
    edge = tip.edge
    merged = await merge_in_object_store(run, repo_root, ours=base, theirs=edge.tip)
    if merged.outcome is not TreeMergeOutcome.CLEAN or merged.tree is None:
        raise RuntimeError(f'task {edge.task} tip {edge.tip} does not merge: {merged}')
    message = f'Early-start base: merge task {edge.task} ({edge.kind}) at {edge.tip[:12]}'
    commit = await git_out(
        run, repo_root, 'commit-tree', merged.tree, '-p', base, '-p', edge.tip, '-m', message,
    )
    return commit.strip()
