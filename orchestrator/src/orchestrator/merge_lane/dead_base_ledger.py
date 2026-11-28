"""The INV-3 dead-base ledger: merge commits that break a chain built on them, because
their content will never reach main as built, what killed each, and where a verdict
built on one was voided.

Rationale: ``plans/merge-verdict-integrity-prd.md`` §1 INV-3 for the ledger,
``plans/merge-lane-policy-prd.md`` D10 for the killer provenance.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from enum import StrEnum


class DeadBaseSite(StrEnum):
    """The worker site whose lane event recorded a commit dead."""

    #: The head-failure cascade's failed head.
    HEAD_FAILED = 'head_failed'
    #: A downstream entry the head-failure cascade re-merged.
    CASCADE_REMERGE = 'cascade_remerge'
    #: A verdict voided at adoption and re-merged.
    ADOPTION_VOID = 'adoption_void'
    #: An entry re-merged after its host reported RUNNER_UNAVAILABLE.
    RUNNER_UNAVAILABLE = 'runner_unavailable'
    #: A head that landed rebased, superseding its pre-rebase commit.
    GATE_REBASED = 'gate_rebased'
    #: A successor torn down so it re-anchors on its head's gate-rebased commit.
    GATE_REANCHOR = 'gate_reanchor'
    #: A gate-rebased commit whose head left the lane without landing it.
    GATE_UNLANDED = 'gate_unlanded'
    #: A dead-base straggler discarded and re-merged at dispatch.
    DISPATCH_VOID = 'dispatch_void'
    #: A stale merge discarded at dispatch (Mechanism 2).
    STALE_DISCARD = 'stale_discard'
    #: A deep chain tip whose reserved links did not all land (task 7720).
    CHAIN_RELEASED = 'chain_released'
    #: A built item whose request went back to the queue to merge afresh.
    REQUEUED = 'requeued'
    #: A built item whose request was abandoned (its waiter gone) before it landed.
    ABANDONED = 'abandoned'


class VoidPoint(StrEnum):
    """The INV-3 enforcement point that voided a verdict built on a dead base."""

    DISPATCH = 'dispatch'
    ADOPTION = 'adoption'


@dataclasses.dataclass(frozen=True)
class DeadBaseKiller:
    """The site and task whose lane event first recorded a commit dead."""

    site: DeadBaseSite
    task_id: str

    def to_wire(self) -> dict[str, str]:
        return {'site': self.site.value, 'task_id': self.task_id}


class DeadBaseLedger:
    """A bounded FIFO of dead commits, each mapped to its first killer, and of the dead commits since released.

    Past *cap* the oldest commit of each is evicted. A re-record of a present
    commit keeps its first killer and its FIFO position: first death is the
    provenance, and a release keeps it too. Blank SHAs are ignored and every
    SHA is whitespace-stripped.
    """

    def __init__(self, *, cap: int) -> None:
        if cap < 1:
            raise ValueError(f'DeadBaseLedger cap must be >= 1, got cap={cap}')
        self._cap = cap
        self._killers: dict[str, DeadBaseKiller] = {}
        self._released: dict[str, DeadBaseKiller] = {}

    def record(self, sha: str, killer: DeadBaseKiller) -> None:
        key = sha.strip()
        if not key or key in self._killers:
            return
        _put_bounded(self._killers, key, killer, self._cap)

    def release_landed_modulo_docs(self, *shas: str) -> None:
        """Release each dead commit of *shas*: its content landed on main through a rebase that differs only by a docs-class main delta.

        A PASS built on such a commit stays adoptable (task 6661): the
        successor's own CAS rebase re-gates that docs-class delta. Nothing
        re-checks a FAIL, which the delta may have cured, so a released commit
        stays known (:meth:`landed_modulo_docs`) and a red built on it is still
        voided. Blank, unknown and already-released SHAs are no-ops, and every
        SHA is stripped.
        """
        for sha in shas:
            key = sha.strip()
            killer = self._killers.pop(key, None)
            if killer is not None:
                _put_bounded(self._released, key, killer, self._cap)

    def landed_modulo_docs(self, sha: str) -> bool:
        """Whether *sha* was released by :meth:`release_landed_modulo_docs` and is not dead again."""
        key = sha.strip()
        return key in self._released and key not in self._killers

    def killer_of(self, sha: str) -> DeadBaseKiller | None:
        """The first killer of *sha*, dead or released; None when the ledger has never held it or evicted it."""
        key = sha.strip()
        return self._killers.get(key) or self._released.get(key)

    def __contains__(self, sha: object) -> bool:
        return isinstance(sha, str) and sha.strip() in self._killers

    def __len__(self) -> int:
        return len(self._killers)

    def __bool__(self) -> bool:
        return bool(self._killers)

    def __iter__(self) -> Iterator[str]:
        return iter(self._killers)


def _put_bounded(entries: dict[str, DeadBaseKiller], key: str, killer: DeadBaseKiller, cap: int) -> None:
    """Add *key* to the FIFO *entries*, evicting the oldest past *cap*."""
    entries[key] = killer
    while len(entries) > cap:
        del entries[next(iter(entries))]
