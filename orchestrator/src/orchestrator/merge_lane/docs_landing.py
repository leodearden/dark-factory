"""How a docs-lane request lands: verified alone on the main tip, landed through its own CAS.

A docs-lane request never joins the speculative chain (task 10996). It holds the
local verify host, where a narrow gate's checks run, for the whole landing,
merges onto the main tip, and runs the docs checks only when the narrow gate
decides that real merge is docs-only; any other decision returns it to the
normal lane. When main moves under it, the
docs gate is decided again on the rebased tree against the new main tip, as a
fresh docs-lane merge onto that tip would be. Only a miss in the request's own
change returns it. An operator or admission halt holds the landing before main
advances. A landing that raises or is cancelled after its merge still discards
the merge worktree. Rationale: docs/narrow-merge-gate.md.
"""
from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar

from orchestrator.merge_lane.reverify_gate_decision import DecidedGate
from orchestrator.merge_lane.types import Decided, MergeOutcome, MergeRequest
from orchestrator.narrow_gate_class import GateMiss, MergeGateResolution, MissReason, is_docs_path
from orchestrator.verify import narrow_merge_gate_decision

if TYPE_CHECKING:
    from orchestrator.git_ops import AdvanceOutcome
    from orchestrator.narrow_gate_plan import NarrowGateDecision
    from orchestrator.verify_runner import HostLease


@dataclass(frozen=True)
class DocsMerge:
    """A docs-lane request merged in *merge_wt* as *merge_sha*, on the main *base_sha*."""

    merge_wt: Path
    merge_sha: str
    base_sha: str


@dataclass(frozen=True)
class DocsSettled:
    """The request reached terminal *outcome*: landed on main, decided at the merge, red, or blocked."""

    outcome: MergeOutcome


@dataclass(frozen=True)
class DocsReturned:
    """The request's own change was not docs-only, by *miss*, so it goes back to the normal lane."""

    miss: GateMiss


@dataclass(frozen=True)
class DocsAbandoned:
    """The request was cancelled before main advanced."""


@dataclass(frozen=True)
class DocsHeld:
    """A halt arrived before main advanced; the request goes back to its lane unchanged."""


DocsLandingResult = DocsSettled | DocsReturned | DocsAbandoned | DocsHeld
_Ending = TypeVar('_Ending', bound=DocsLandingResult)


class DocsLandingPorts(Protocol):
    """What a docs landing needs from the merge worker."""

    async def lease_local_host(self) -> HostLease:
        """The local verify host, once free: ``verify_runner.py::HostAllocator.acquire_local_when_free``."""
        ...

    async def release_host(self, lease: HostLease) -> None:
        """Give *lease* back: ``verify_runner.py::HostAllocator.release``."""
        ...

    async def main_sha(self) -> str:
        """The tip of main: ``git_ops.py::GitOps.get_main_sha``."""
        ...

    async def merge_onto(self, req: MergeRequest, main_sha: str) -> DocsMerge | Decided:
        """*req* merged onto *main_sha*: ``worker.py::classify_and_merge``, never speculative."""
        ...

    async def verify(
        self, req: MergeRequest, merge: DocsMerge, lease: HostLease, gate: DecidedGate,
    ) -> MergeOutcome | None:
        """*gate*'s checks on *merge*, None when green: ``post_merge_verify.py::run_post_merge_verify``."""
        ...

    async def advance(self, req: MergeRequest, merge: DocsMerge, expected_main: str) -> AdvanceOutcome:
        """One CAS of main to *merge*, rebasing behind the gate: ``worker.py::_journal_landed_then_advance``."""
        ...

    async def settle(self, req: MergeRequest, merge: DocsMerge, advance: AdvanceOutcome) -> MergeOutcome:
        """The outcome of the advance that ended the loop: ``worker.py::_finalize_advanced_merge`` or the failure mapping."""
        ...

    async def discard(self, merge: DocsMerge) -> None:
        """Remove *merge*'s worktree: ``git_ops.py::GitOps.cleanup_merge_worktree``."""
        ...

    def abandoned(self, req: MergeRequest) -> bool:
        """Whether *req* was cancelled: its result future is settled."""
        ...

    def halted(self) -> bool:
        """An operator halt or an admission halt is in force, from ``worker.py::SpeculativeMergeWorker`` halt predicates."""
        ...


async def land_docs_request(
    ports: DocsLandingPorts, req: MergeRequest, *, max_cas_retries: int,
) -> DocsLandingResult:
    """Land *req* alone on the main tip, holding the local verify host until the landing ends."""
    lease = await ports.lease_local_host()
    try:
        if ports.halted():
            return DocsHeld()
        merge = await ports.merge_onto(req, await ports.main_sha())
        if isinstance(merge, Decided):
            return DocsSettled(merge.outcome)
        return await _land_merge(ports, req, lease, merge, max_cas_retries)
    finally:
        await ports.release_host(lease)


async def _land_merge(
    ports: DocsLandingPorts, req: MergeRequest, lease: HostLease, merge: DocsMerge, max_cas_retries: int,
) -> DocsLandingResult:
    """Verify and advance *merge*; a raise or cancel discards its worktree, which every rebased candidate shares."""
    try:
        gate = await narrow_merge_gate_decision(
            merge.merge_wt, req.config, base_sha=merge.base_sha, merge_sha=merge.merge_sha,
        )
        ending = await _docs_verify(ports, req, lease, merge, gate, base_sha=merge.base_sha)
        if ending is not None:
            return await _discarded(ports, merge, ending)
        return await _advance_until_settled(ports, req, lease, merge, max_cas_retries)
    except BaseException:
        with contextlib.suppress(Exception):
            await ports.discard(merge)
        raise


async def _docs_verify(
    ports: DocsLandingPorts, req: MergeRequest, lease: HostLease, merge: DocsMerge,
    gate: NarrowGateDecision, *, base_sha: str,
) -> DocsSettled | DocsReturned | DocsHeld | None:
    """The docs checks *gate* decided, run on *merge*: None when green, else how the landing ends."""
    if gate.resolution is not MergeGateResolution.DOCS:
        return DocsReturned(_docs_miss(gate, req.config.narrow_merge_gate.docs_paths))
    if ports.halted():
        return DocsHeld()
    red = await ports.verify(req, merge, lease, DecidedGate(gate, base_sha, decided_by='docs_lane'))
    return None if red is None else DocsSettled(red)


async def _advance_until_settled(
    ports: DocsLandingPorts, req: MergeRequest, lease: HostLease, merge: DocsMerge, max_cas_retries: int,
) -> DocsLandingResult:
    """CAS main to the verified candidate; a lost CAS retries it, a rebase re-decides its docs gate."""
    candidate, expected_main, retries = merge, merge.base_sha, 0
    while True:
        stopped = _stopped(ports, req)
        if stopped is not None:
            return await _discarded(ports, candidate, stopped)
        advance = await ports.advance(req, candidate, expected_main)
        if advance.result not in ('cas_failed', 'rebased_pending_reverify'):
            return DocsSettled(await ports.settle(req, candidate, advance))
        if retries >= max_cas_retries:
            return await _discarded(ports, candidate, _retries_exhausted(advance, retries))
        retries += 1
        if advance.result == 'cas_failed':
            expected_main = await ports.main_sha()
            continue
        rebased = await _reverified_rebase(ports, req, lease, candidate, advance)
        if not isinstance(rebased, DocsMerge):
            return rebased
        candidate = rebased
        expected_main = rebased.base_sha


async def _reverified_rebase(
    ports: DocsLandingPorts, req: MergeRequest, lease: HostLease, verified: DocsMerge, advance: AdvanceOutcome,
) -> DocsMerge | DocsSettled | DocsReturned | DocsHeld:
    """The tree *advance* rebased onto a moved main, once its docs gate against the new tip passes."""
    if advance.advanced_sha is None or advance.rebased_onto is None:
        raise AssertionError(f'advance_main returned rebased_pending_reverify without SHA fields (task {req.task_id})')
    rebased = DocsMerge(verified.merge_wt, advance.advanced_sha, advance.rebased_onto)
    gate = await narrow_merge_gate_decision(
        rebased.merge_wt, req.config, base_sha=rebased.base_sha, merge_sha=rebased.merge_sha,
    )
    ending = await _docs_verify(ports, req, lease, rebased, gate, base_sha=rebased.base_sha)
    if ending is not None:
        return await _discarded(ports, rebased, ending)
    return rebased


def _stopped(ports: DocsLandingPorts, req: MergeRequest) -> DocsAbandoned | DocsHeld | None:
    """Why the landing stops before advancing main, if it does: abandon before halt, as ``inflight_verify.py`` orders them."""
    if ports.abandoned(req):
        return DocsAbandoned()
    return DocsHeld() if ports.halted() else None


def _docs_miss(gate: NarrowGateDecision, docs_paths: Sequence[str]) -> GateMiss:
    """Why *gate* is not the docs gate: its own miss, or the first non-docs path of a comments-only change."""
    if gate.miss is not None:
        return gate.miss
    path = next((path for path in gate.changed_paths if not is_docs_path(path, docs_paths)), None)
    return GateMiss(MissReason.NOT_ALLOWLISTED, path)


def _retries_exhausted(advance: AdvanceOutcome, retries: int) -> DocsSettled:
    return DocsSettled(MergeOutcome(
        'blocked', reason=f'Docs-lane advance did not settle after {retries} retries (last: {advance.result})',
    ))


async def _discarded(ports: DocsLandingPorts, merge: DocsMerge, ending: _Ending) -> _Ending:
    await ports.discard(merge)
    return ending
