"""Shared landing-evidence helper for already-landed re-derivation sites (task 2678).

These always-on call sites re-derive "has this task's work already landed on
main?" from live git state before stamping a task ``done``.  The list was
re-measured 2026-08-25, re-verified 2026-08-29 and updated by task 4648, which
repointed sites 1 and 3 and added site 8.  It said "five" until task
4647 recounted it: the two it omitted were the pair that never had a
``Harness`` or worker method to be named after.  Each site is cited by
ENCLOSING SYMBOL rather than by line, because a line pin into these files
rots within days:

  1. ``orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate``'s
     ancestry arm, which calls :func:`branch_work_landed`
  2. the same function's branch-deleted merge-marker arm
  3. the same function's off-main-tip arm, which calls
     :func:`branch_work_landed`.  It was the content-equivalence fallback
     gated by ``branch_content_in_main`` until task 4648.
  4. the stranded-in-progress sweep
     (``orchestrator/src/orchestrator/harness.py::Harness._reconcile_one_stranded``)
  5. ``orchestrator/src/orchestrator/merge_lane/member_redrive.py::MemberRedriver.redrive``
     (the parked-member re-drive)
  6. and 7. the escalation server's ``merge_status`` git-authority tier,
     ``escalation/src/escalation/git_authority.py::_marker_arm`` and
     ``::_ancestor_arm`` (task 4887).  It is a read-only report rather than a
     recovery action, which is why it is easy to miss when counting "sites
     that stamp a task done".  It is nonetheless a site: it shows a human
     the same verdict the other sites act on.
  8. ``orchestrator/src/orchestrator/workflow.py::TaskWorkflow._discovered_landing_sha``,
     the workflow recovery guard (task 4704)

Which policy each site keeps, and why, is recorded in
``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md``
§7 rather than restated here.

Prior to task 2678 each site inlined its own subset of two primitives landed
by task 2675 (dep δ): ``git_ops.find_task_citation_commit`` (FIX 2,
subject-anchored citation discovery) and ``git_ops.commit_effect_present_in_main``
(FIX 1', merge second-parent/octopus-aware effect-still-present check —
since task 3116 a threshold LINE-SURVIVAL test, not byte-identity) — an
inline-per-site shape that let two of the five sites (the merge-marker path
and the coalesce re-drive) ship WITHOUT the effect-present guard at all (the
task-1175 clobber: a merge marker whose branch netted no change still read as
a genuine landing) and let
two more lean on a silent ``x or <fallback-sha>`` expression that fabricated
provenance when discovery came up empty.

This module is the single, INV-5 extraction point: ONE async function,
:func:`validate_landing_evidence`, that every landing-evidence call site
delegates to.

Task 4647 added a SECOND producer beside it — :func:`branch_work_landed`, the
PRD "landed-not-done-recovery" Contract's NON-DECAYING patch-id policy — plus
the two closed vocabularies both producers share (:class:`LandingReason`,
:class:`LandingMethod`), the :class:`LandingTally` storm escape, and the
:class:`LandingVerdict` rename (``LandingEvidenceVerdict`` is now an alias).
See **ONE PRODUCER FAMILY** below for how the two relate.  It removed no
effect-present call site: the complete enumeration of those, the ruling on
which are in scope for leaf ε, and the re-derived precision arithmetic ε must
cite live in
``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md``.

**Module-level, not a method** — a standalone function taking ``git_ops`` as
its first parameter, deliberately NOT a ``GitOps`` method and NOT a
``Harness`` method:

- ``harness.py`` already imports from ``merge_queue.py``; a helper living in
  either module risks an import cycle from the other. A standalone module
  both simply import (duck-typing ``git_ops``) has none.
- Existing gate-wiring tests construct ``h.git_ops = MagicMock()`` and stub
  its sub-methods (``find_task_citation_commit`` / ``is_ancestor`` /
  ``commit_effect_present_in_main``, and optionally
  ``describe_commit_effect_in_main`` for the task-3116 divergence
  diagnostics). A ``GitOps`` *method* named
  ``validate_landing_evidence`` would auto-mock under that MagicMock and
  silently bypass the real logic under test; a module-level function that
  merely CALLS those same (already-stubbed) sub-methods keeps exercising the
  real, shared decision logic.

**Pure / read-only** — this function never marks a task done, never
escalates, and never mutates git or task state. It returns a frozen
:class:`LandingVerdict` describing whether the evidence is
attributable and effect-present; each call site owns its own stamp-vs-
escalate-vs-revert action, which differs per site (the dispatch gate returns
a bool, the sweep reverts to pending, the coalesce re-drive calls
``redrive_member``).

**THE ONE CARVE-OUT, and it is narrow on purpose** (task 4647): the G7 storm
escape — :class:`LandingTally` and
:func:`file_landing_git_error_storm_escalation` — DOES write to the escalation
queue.  It is a claim about DETECTOR HEALTH, never about a task: it still
never marks a task done, never changes any task's status, and never mutates
git.  It is filed against a synthetic sentinel id rather than a real task
precisely so it cannot be read as a hold on one, which is what keeps the
promise above intact for task state.  The carve-out exists because a landing
detector fails SILENTLY by construction — every verdict a broken one produces
rejects, so an unreadable repo is indistinguishable from a repo with nothing
landed in it — and a purity rule that forbids saying so buys purity by
guaranteeing the failure goes unnoticed.  It is rate-gated, deduped and
kill-switched (``recovery_emission.landing_git_error_escalation_enabled``) so
the write stays one alarm per storm.

**ONE PRODUCER FAMILY, not two functions** (task 4647).  This module exposes
two producers — :func:`branch_work_landed` (the PRD Contract's NON-DECAYING
patch-id policy) and :func:`validate_landing_evidence` (the legacy
citation + effect-present policy) — and they share every observable:

- ONE verdict type, :class:`LandingVerdict` (``LandingEvidenceVerdict`` is an
  alias, not a second dataclass), so a consumer never has to know which
  producer answered in order to read the answer.
- ONE reason vocabulary, :class:`LandingReason`, carrying the Contract's codes
  and the legacy ones together.  A second enum would be two authorities that
  must be kept in step forever, and a code reaching a formatter that cannot
  explain it renders ``'Unrecognized reason code'`` into an L1 body a human
  reads.
- ONE exit path, :func:`_stamped_verdict`, so the tally cannot be bypassed.
- :attr:`LandingVerdict.method` as the EXPLICIT mode/policy discriminator —
  the shape the PRD's epsilon bullet mandates in place of two functions a
  consumer must tell apart by which one it happened to call.  It is what lets
  a consumer distinguish a verdict from the non-decaying patch-id contract
  from one produced by the legacy effect-present policy.

``validate_landing_evidence`` is therefore best read as a MODE over that
family rather than as a separate helper: its two arms set
:attr:`LandingMethod.merge_marker` and :attr:`LandingMethod.citation` (or
:attr:`LandingMethod.content_equivalence` when DISCOVERY's citation-miss
fallback accepts), and everything else about its public surface is unchanged.
:func:`validate_reported_landing` (task 4704) is a third mode,
:attr:`LandingMethod.reported_claim`, for a commit an agent REPORTS as the
task's work: it corroborates the report against the task's declared files or
checks, then judges the attributed commit by the patch-id contract
(:func:`_patch_id_commit_verdict`, task 11477), reusing
:func:`branch_work_landed`'s no-op guard and containment arms.

**Two modes**, selected by whether ``candidate_sha`` is given:

- **DISCOVERY** (``candidate_sha=None``) — the branch ref is live: discover
  a citation via ``find_task_citation_commit``, classify the effect anchor
  with ``is_ancestor(citation, branch)`` (True → an in-branch work commit,
  anchor on ``branch_tip_sha``; False → this branch's own no-ff merge commit
  OR a divergent/realigned branch ref, anchor on the citation itself), then
  apply the FIX 1' effect-present guard to that anchor. **Task 2870 removed
  the former FIX 2 bidirectional lineage HARD-REJECT** (a citation an
  ancestor of the branch in NEITHER direction used to reject as
  ``lineage_mismatch``): every DISCOVERY caller already establishes the
  branch's content is on main before delegating here, and
  ``find_task_citation_commit`` greps ``git log main`` so its citation is by
  construction reachable from main — branch-ref ancestry is NOT the landing
  authority, so a stale/divergent/realigned branch tip that fails both
  directions is still a genuine landing (reify esc-5252-9); hard-rejecting
  it caused a close↔refile ping-pong that never self-resolved. The FIX 1'
  effect-present guard stays the real gate. The ``branch_tip_sha`` anchor
  for an in-branch work-commit citation handles a stale intermediate commit
  (the branch's actual final state is its tip); the citation anchor for a
  no-ff merge commit is NOT a no-op — task 2675 made
  ``commit_effect_present_in_main`` merge-aware, so it diffs each of the
  merge commit's non-first parents' content against current main HEAD,
  correctly catching a reverted no-ff merge, and an empty-net-diff one (the
  task-1175 shape) through its empty-touched-set fail-safe. Used by
  the coalesce re-drive and the workflow recovery guard. A citation miss
  first tries one upgrade-only fallback
  (:func:`_content_equivalence_anchor`, task 4862); it is inert for an
  ancestor-of-main tip, so only a caller holding a non-ancestor tip can
  reach its accept.
- **CANDIDATE** (``candidate_sha`` given) — attribution was already
  established by the caller (a merge-marker subject match, or a stranded-
  sweep ground-truth report): skip citation discovery and the lineage guard
  entirely, and apply ONLY the FIX 1' effect-present guard to
  ``candidate_sha``. Used by the dispatch gate's and Tier-3.5's merge-marker
  arms and by the stranded-in-progress sweep.

A second shared predicate lives here for the same INV-5 reason (task 3103):
:func:`branch_is_degenerate` (with its :func:`is_valid_sha_40` helper) answers
"did this branch ever advance past its recorded creation point?" — the #1226
degeneracy signal that must run BEFORE :func:`validate_landing_evidence` on
every already-landed re-derivation. Both were previously private to
``harness.py``, which left the escalation server's ``merge_status`` Tier-3.5
and ``merge_request`` fast-path unguarded against a branch parked at an OLD
main commit: such a branch IS an ancestor of main and is NOT at main's tip,
so an ancestry-only check answers a confident ``done`` against a commit
containing none of the task's work. Consumers: ``harness.py`` (×2 sites, via
the ``Harness._branch_is_degenerate`` delegation),
``escalation/git_authority.py::_ancestor_arm``, ``merge_request``'s
``already_merged`` fast-path, and :func:`branch_work_landed` itself, which
judges degeneracy for every site it decides.

Also shared here (INV-5): :func:`format_unattributed_landing_detail` renders
a rejected verdict into a human-facing ``(summary, detail)`` pair, and
:func:`file_unattributed_landing_escalation` is the dedup-guarded L1 filing
boilerplate (queue-None guard, ``has_open_l1`` dedup, the terminal-record
auto-dismiss, ``Escalation`` construction) that both
``Harness._file_unattributed_landing_escalation`` and
``SpeculativeMergeWorker._file_unattributed_landing_escalation`` delegate
to — the two differ only in the ``agent_role`` they pass.

That filer carries TWO complementary dedup guards, and the pair is what
closes the close-then-refile ping-pong for an ABSORBING reject condition —
the same failure shape task 2870 hit with ``lineage_mismatch`` and
documented above (task 4499). ``has_open_l1`` asks *is a duplicate still
OPEN?* and reads PENDING records only, so it necessarily goes False the
moment the auto-watcher resolves the L1 — and the next tick refiles the
identical finding, forever. ``EscalationQueue.find_terminal_by_citation``
asks the complementary question, *was this exact evidence already
ADJUDICATED?*, against RESOLVED and DISMISSED records carrying the same
``citation_sha`` this filing would stamp. The asymmetry is deliberate: a
filing is suppressed ONLY against a terminal record with an identical
citation sha, so genuine new evidence — a different sha, no sha at all, a
different task, a different category — always gets through. Suppression is
the only outcome that LOSES an escalation, so every uncertain path resolves
toward filing.
"""

from __future__ import annotations

import collections
import enum
import logging
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard

from escalation.models import Escalation
from shared.storm_counter import StormCounter

from orchestrator.config import RecoveryEmissionConfig
from orchestrator.git_ops import CitationPatternInvalid, GitQueryFailed, _run, task_citation_pattern
from orchestrator.merge_lane.branch_landing import branch_landing_membership
from orchestrator.merge_lane.git_read import git_read

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from escalation.queue import EscalationQueue

    from orchestrator.git_ops import GitOps

logger = logging.getLogger('orchestrator.merge_lane')


class PatchContainment(enum.StrEnum):
    """What ``git cherry <upstream> <head>`` says about *head*'s commits."""

    #: Output is non-empty and every line is ``-``: each commit is in upstream.
    contained = 'contained'
    #: rc 0 and no output: *head* has no non-merge commit outside upstream.
    #: Either it is already ON upstream, or (git cherry skips merges) every
    #: commit it has beyond upstream is a merge.
    vacuous = 'vacuous'
    #: Some ``+`` line: at least one commit is absent from upstream.
    not_contained = 'not_contained'
    #: rc != 0: git could not answer.
    unreadable = 'unreadable'


async def _classify_patch_containment(
    head: str, upstream: str, git_ops: GitOps,
) -> PatchContainment:
    rc, out, _ = await _run(
        ['git', 'cherry', upstream, head],
        cwd=git_ops.project_root,
    )
    if rc != 0:
        return PatchContainment.unreadable
    if not out.strip():
        return PatchContainment.vacuous
    if any(line.startswith('+') for line in out.splitlines()):
        return PatchContainment.not_contained
    return PatchContainment.contained


class Containment(enum.StrEnum):
    """The D10 answer: is every commit a tip carries beyond the target already on it?

    'git could not answer' is UNKNOWN, never NOT_CONTAINED.
    """

    CONTAINED = 'contained'
    NOT_CONTAINED = 'not_contained'
    UNKNOWN = 'unknown'


class _AncestryReading(NamedTuple):
    on_target: bool | None
    containment: Containment


async def _containment_by_ancestry(
    git_ops: GitOps, tip: str, target: str,
) -> _AncestryReading:
    """Empty ``git cherry`` output is containment only when *tip* is ON *target*.

    There git cherry has nothing to list for a genuine landing.  Elsewhere the
    branch has no non-merge commit beyond *target*, so nothing of its own is
    proven present.  An unanswerable ancestry probe is a git error.
    """
    on_target = await git_ops.is_ancestor_checked(tip, target)
    if on_target is None:
        containment = Containment.UNKNOWN
    elif on_target:
        containment = Containment.CONTAINED
    else:
        containment = Containment.NOT_CONTAINED
    return _AncestryReading(on_target, containment)


_CONTAINMENT_OF_CHERRY: dict[PatchContainment, Containment] = {
    PatchContainment.contained: Containment.CONTAINED,
    PatchContainment.not_contained: Containment.NOT_CONTAINED,
    PatchContainment.unreadable: Containment.UNKNOWN,
}


async def classify_containment(
    git_ops: GitOps, *, tip: str, target: str,
) -> Containment:
    """Whether every commit *tip* has beyond *target* is on *target* by patch id.

    One ``git cherry`` read; its empty answer is settled by ancestry, because
    a tip whose only commits beyond *target* are merges proves nothing landed.
    """
    cherry = await _classify_patch_containment(tip, target, git_ops)
    if cherry is PatchContainment.vacuous:
        return (await _containment_by_ancestry(git_ops, tip, target)).containment
    return _CONTAINMENT_OF_CHERRY[cherry]


@dataclass(frozen=True)
class RangePatchIds:
    """What a commit range carries, by content.

    ``patch_ids`` holds the ``git patch-id --stable`` ids of the range's
    non-merge commits, sorted: the canonical form of a multiset, so two values
    compare with ``==``.
    """

    patch_ids: tuple[str, ...]
    has_merge_commit: bool


async def range_patch_ids(
    git_ops: GitOps, *, target: str, tip: str,
) -> RangePatchIds:
    """The patch ids of ``target..tip``: one ``git log`` and one ``git patch-id``, whatever its length.

    The range is the set ``target..tip``, the one ``git cherry target tip``
    reads, and the D6 ``merge-base(target, tip)..tip`` whenever that merge base
    is unique.  A merge shows no diff, so it contributes no id; the parent list
    on its ``commit`` line is what flags it.  A git error raises
    :class:`~orchestrator.merge_lane.git_read.GitReadFailed`.
    """
    log = await git_read(git_ops, [
        'git', 'log', '-p', '--no-color', '--format=commit %H %P', f'{target}..{tip}',
    ])
    if not log.strip():
        return RangePatchIds(patch_ids=(), has_merge_commit=False)
    has_merge_commit = any(
        len(line.split()) > 3 for line in log.splitlines() if line.startswith('commit ')
    )
    ids = await git_read(git_ops, ['git', 'patch-id', '--stable'], input_text=log)
    return RangePatchIds(
        patch_ids=tuple(sorted(line.split()[0] for line in ids.splitlines() if line.strip())),
        has_merge_commit=has_merge_commit,
    )


async def patch_content_contained(
    head: str,
    upstream: str,
    git_ops: GitOps,
) -> bool:
    """Return True if every commit in *head* is already present (by patch-id) in *upstream*.

    Uses ``git cherry upstream head``: lines without a leading ``+`` are
    commits already applied; ``+`` lines are commits NOT yet in *upstream*.
    An empty ``+``-line set → fully contained → True.  That includes EMPTY
    output, which this helper still reads as contained, unlike
    :func:`branch_work_landed`.

    Fail-open: returns False on any git error (``rc != 0``) so that the
    caller falls through to a full merge attempt rather than incorrectly
    declaring the branch "already merged".

    This is also the α2/D6 submit-time fast-path machinery: a branch whose
    content is fully cherry-picked/rebased into main is "already merged" even
    when its tip is not a literal ancestor.  The ``is_ancestor``-only
    fast-path was wired in task 1629; the patch-id extension (this helper)
    for escalation/server.py is not yet scheduled as a separate task.
    """
    return await _classify_patch_containment(head, upstream, git_ops) in (
        PatchContainment.contained, PatchContainment.vacuous,
    )

__all__ = [
    'LANDING_GIT_ERROR_STORM_CATEGORY',
    'LANDING_GIT_ERROR_STORM_SENTINEL',
    'LANDING_TALLY',
    'Containment',
    'DifferentialBaseline',
    'DifferentialOutcome',
    'EvidenceSource',
    'LandingEvidenceVerdict',
    'LandingMethod',
    'LandingReason',
    'LandingTally',
    'LandingVerdict',
    'PatchContainment',
    'RangePatchIds',
    'branch_is_degenerate',
    'branch_tip_landed',
    'branch_work_landed',
    'classify_containment',
    'file_landing_git_error_storm_escalation',
    'file_unattributed_landing_escalation',
    'format_unattributed_landing_detail',
    'found_on_main_note',
    'is_valid_sha_40',
    'range_patch_ids',
    'validate_attributed_landing',
    'validate_landing_evidence',
    'validate_reported_landing',
]


class LandingReason(enum.StrEnum):
    """The closed vocabulary of landing-evidence verdict codes.

    Genuine ``str`` members (mirrors ``orchestrator.recovery_emission``'s
    ``RecoverySite`` / ``LeaveReason`` and ``escalation.pins.PinClass``) so
    equality against a plain string holds without an explicit ``.value``, a
    member resolves as a plain-string dict key — which
    :data:`_REASON_EXPLANATIONS` depends on — and a member JSON-encodes as its
    spelling.

    Values are written out LITERALLY rather than produced by ``enum.auto()``.
    That is not style: this task's ``metadata.delivered_checks`` greps this
    module for the literal ``'no_attribution'``, so an ``auto()`` declaration
    would build an identical runtime vocabulary and silently fail the gate.

    ONE vocabulary, not two.  The first six members are the PRD Contract's
    closed set, emitted by :func:`branch_work_landed`;
    :func:`validate_reported_landing` emits ``landed`` / ``no_op_landing`` /
    ``not_landed`` / ``no_attribution`` / ``git_error``, and
    :func:`validate_attributed_landing` the same less ``no_attribution``.  The last three
    are the PRE-CONTRACT spelling :func:`validate_landing_evidence` still
    emits, kept
    here rather than in a separate legacy enum because a second vocabulary
    would be two authorities that must be kept in step forever, and because a
    legacy code reaching a formatter that cannot explain it renders
    ``'Unrecognized reason code: ...'`` into an L1 body a human reads.  Leaf
    epsilon (task 4648) repointed the sites in its scope to
    :func:`branch_work_landed`.  Its one producer edit narrowed that
    producer's evidence tier to patch-id only (esc-4648-5; the reason is
    :func:`_resolve_main_reachable_evidence`'s docstring) and left
    :func:`validate_landing_evidence` as it was, so the legacy three now mark
    exactly the sites that keep the legacy policy
    (``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7).
    """

    #: Accepted — the branch's work is attributably present on main.
    landed = 'landed'
    #: Rejected — a landing marker exists but the branch's NET contribution is
    #: empty, so the task delivered nothing (the task-1175 shape).
    no_op_landing = 'no_op_landing'
    #: Rejected — the branch's work is genuinely absent from main.
    not_landed = 'not_landed'
    #: Rejected — no main-reachable commit could be attributed to this task,
    #: so there is nothing to anchor provenance on.  The Contract's rename of
    #: the legacy ``no_citation``; also the reported-claim mode's reject when
    #: nothing the task declares corroborates the reported commit.
    no_attribution = 'no_attribution'
    #: Rejected — a provisioning-only branch whose tip never advanced past its
    #: recorded ``branch_base_sha`` (#1226).  Patch-id-contained in main by
    #: construction, which is exactly why it needs its own code.
    degenerate_branch = 'degenerate_branch'
    #: Rejected — git could not answer.  A FAIL-SOFT DEGRADATION and the one
    #: code whose repetition means THE DETECTOR is broken rather than the task
    #: being unlanded.  No consumer may collapse it into ``not_landed``.
    git_error = 'git_error'

    #: Legacy (``validate_landing_evidence`` accept).
    ok = 'ok'
    #: Legacy (``validate_landing_evidence`` DISCOVERY miss).  The Contract's
    #: spelling is :attr:`no_attribution`, which :func:`branch_work_landed`
    #: emits.
    no_citation = 'no_citation'
    #: Legacy (``validate_landing_evidence`` survival reject, FIX 1').
    effect_absent = 'effect_absent'


class LandingMethod(enum.StrEnum):
    """The closed vocabulary of HOW a landing was attributed.

    Genuine ``str`` members, for the same reasons as :class:`LandingReason`.

    This is the explicit mode/policy discriminator the PRD's epsilon bullet
    demands in place of two separate functions: it maps one-to-one onto the
    production attribution paths, so any consumer can read which policy
    decided a verdict — in particular whether it came from the NON-DECAYING
    patch-id contract or from the legacy effect-present policy.  Which
    landing-detection site carries which method is recorded in
    ``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7.
    """

    #: :func:`branch_work_landed` — ``git cherry`` patch-id equivalence.  The
    #: non-decaying path.
    patch_id = 'patch_id'
    #: :func:`validate_attributed_landing` — the caller attributed the commit
    #: (a merge-marker subject match, or the stranded sweep's ground-truth
    #: sha); the no-op guard and containment on main judged it, which do not
    #: decay.
    merge_marker = 'merge_marker'
    #: :func:`validate_landing_evidence` DISCOVERY mode — attribution by
    #: ``find_task_citation_commit`` subject-anchored citation discovery.
    citation = 'citation'
    #: :func:`validate_landing_evidence` DISCOVERY's fallback on a citation
    #: miss: every path the branch touched is byte-identical on main, and the
    #: anchor is the tip's patch-id twin there (task 4862).
    content_equivalence = 'content_equivalence'
    #: :func:`validate_reported_landing` — an agent-REPORTED commit
    #: corroborated against the task's own declared files or checks, then
    #: given a no-op guard on its own change and containment on main, which
    #: do not decay.
    reported_claim = 'reported_claim'
    #: No attribution path ran: the verdict was hand-constructed rather than
    #: produced by this module (the shape several gate-wiring test files
    #: build).  The default, so existing four-keyword constructions are
    #: unchanged.
    unspecified = 'unspecified'


class DifferentialOutcome(enum.StrEnum):
    """``probe['delivered_checks_outcome']``: what the delivered-checks differential concluded.

    Genuine ``str`` members, for the same reasons as :class:`LandingReason`.
    Absent from the probe when the differential never ran.
    """

    #: A declared check was made true by the evidence commit.  In
    #: :func:`validate_landing_evidence` that rescues a survival reject
    #: (:attr:`LandingVerdict.rescued_by_delivered_checks`); in
    #: :func:`validate_reported_landing` it attributes the reported commit.
    confirmed = 'confirmed'
    #: No check confirmed, or the differential failed: the reject stands.
    no_signal = 'no_signal'
    #: ``delivered_checks.enabled`` is false, so no check ran.
    disabled = 'disabled'


class DifferentialBaseline(enum.StrEnum):
    """``probe['delivered_checks_baseline']``: which rung named the differential's parent leg.

    See :func:`_differential_parent_ref` for the ladder.
    """

    #: The branch tip's merge base with main, while the tip is still off main.
    fork_point = 'fork_point'
    #: The task's recorded ``branch_base_sha``, a strict ancestor of a tip
    #: already on main whose every own commit since it cites the task.
    recorded_branch_base = 'recorded_branch_base'
    #: ``<sha>^1``: every non-branch-tip anchor, and a branch tip's fallback
    #: when its fork point is unresolved or no usable record exists.
    first_parent = 'first_parent'
    #: No ref stands for "before this branch": a MERGE-COMMIT tip already on
    #: main with no trusted record.  Its ``^1`` predates only one side of the
    #: merge, so the differential runs no check and reports no signal.
    unavailable = 'unavailable'


class EvidenceSource(enum.StrEnum):
    """``probe['evidence_source']``: which attribution tier answered, or why none could search."""

    #: A commit on main cites the task.
    citation = 'citation'
    #: The tip has no merge base with main, so the patch-id tier had no range to search.
    merge_base_unresolved = 'merge_base_unresolved'
    #: A commit on main is the tip's patch-id twin.
    patch_id_equivalent = 'patch_id_equivalent'
    #: The patch-id tier searched from the fork point and found no twin.
    no_equivalent_on_main = 'no_equivalent_on_main'


@dataclass(frozen=True)
class BranchTipAnchor:
    """A differential anchored on the task's BRANCH TIP, with what shows which commits the branch owns.

    Only :func:`validate_landing_evidence` builds one, when it anchors on the
    branch tip; every other anchor passes none.  *branch_base_sha* is the
    task's raw ``metadata.branch_base_sha``, still unvalidated.  See
    :func:`_differential_parent_ref` for how each field is consulted.
    """

    task_id: str
    branch_base_sha: str | None
    pattern_template: str | None


#: Category used for BOTH the storm filing and its ``has_open_l1`` dedup
#: filter.  Its OWN category, deliberately NOT ``'provenance_unattributed'``:
#: category scoping is load-bearing after the task-4105 incident (see
#: :func:`file_unattributed_landing_escalation`), and a detector-health alarm
#: sharing a category with a provenance defect would let each silently
#: suppress the other.
LANDING_GIT_ERROR_STORM_CATEGORY = 'landing_detector_git_error'

#: The SYNTHETIC task id the storm alarm is filed against.
#:
#: Never a real task id, for two reasons.  A storm spans every task the sweep
#: touched, so any single id would be arbitrary — the alarm is a claim about
#: the DETECTOR, not about one task's work.  And an open L1 on a real task is
#: read by the recovery predicates as a hold, so filing there would deepen the
#: very strand the alarm reports.  Same shape and same reasoning as
#: ``recovery_emission.RECOVERY_VETO_STREAK_SENTINEL_PREFIX``.
LANDING_GIT_ERROR_STORM_SENTINEL = '__landing_git_error_storm__'

#: agent_role stamped on the storm alarm.
_GIT_ERROR_STORM_ROLE = 'orchestrator-landing-evidence'


class LandingTally:
    """A monotonic per-reason count of the verdicts this module has produced.

    **Why a counter at all.** ``git_error`` is the one landing reason whose
    REPETITION means the DETECTOR is broken rather than the task being
    unlanded, and a broken detector is SILENT BY CONSTRUCTION: every verdict
    it produces rejects, so a repo whose git is unreadable looks exactly like
    a repo with nothing landed in it.  Nothing downstream can tell those apart
    from a single verdict — only the RATE can.  This is the object that makes
    that rate observable, and :func:`file_landing_git_error_storm_escalation`
    is the escape hatch it feeds.

    **Two different questions, deliberately kept apart.**

    - :meth:`snapshot` answers "what has this detector said, ever".  It is
      MONOTONIC: no count ever decreases, so an operator reading it late still
      sees what happened early.
    - :meth:`git_error_count_in_window` answers "is it failing RIGHT NOW".  It
      slides, because a latched alarm that never clears is one that gets
      ignored rather than fixed.  Its window is a shared ``StormCounter`` used
      only to append/prune/count (INV-5): the FIRE stays in the escape hatch,
      deduped by the open L1 rather than by time, as pinned by
      ``orchestrator/tests/test_branch_work_landed.py::TestGitErrorStormEscape``.

    Collapsing the two would break whichever question lost.

    The count is keyed from the :class:`LandingReason` ENUM rather than from a
    literal list, so a reason added to the vocabulary is tallied the day it
    ships.  A reason that is not a member is dropped LOUDLY (a WARNING) rather
    than silently widening the keyspace — the closed keyspace is what lets a
    reader trust that a zero row means "never happened" rather than "never
    counted".

    **Deliberately NOT thread-safe.**  The orchestrator runs a single event
    loop and every caller of this module is awaited on it, so a lock here
    would buy nothing and would only add a way for the counter to deadlock a
    recovery sweep.  If a second loop ever charges it, the counts drift by at
    most the interleaved increments — a telemetry inaccuracy, never a wrong
    verdict, because nothing reads the tally to DECIDE a landing.
    """

    #: The trailing span the ``git_error`` rate is measured over.  One hour,
    #: matching the ``landing_git_error_rate_per_hour`` config leaf's units.
    DEFAULT_WINDOW_SECS = 3600.0

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        window_secs: float = DEFAULT_WINDOW_SECS,
    ) -> None:
        self.window_secs = window_secs
        self._counts: collections.Counter[LandingReason] = collections.Counter(
            dict.fromkeys(LandingReason, 0),
        )
        #: Injectable so the window can be driven deterministically in tests.
        #: ``time.monotonic`` and not ``time.time``: an NTP step backwards
        #: would otherwise appear as a burst of stamps inside the window.
        self._git_errors = StormCounter(time_provider=clock)

    def record(self, reason: LandingReason | str) -> None:
        """Charge one verdict.  Called for EVERY verdict, accepted or not.

        Accepts the bare spelling as well as a member — matching
        :attr:`LandingVerdict.reason`, which is what every caller passes, and
        ``recovery_emission.py``'s ``record``/``streak``/``span``/``clear``.
        The coercion below already treated it that way; only the annotation
        disagreed.
        """
        try:
            key = LandingReason(reason)
        except ValueError:
            logger.warning(
                'landing tally: unrecognised reason %r was not counted; the '
                'tally keyspace is closed over LandingReason by design',
                reason,
            )
            return
        self._counts[key] += 1
        if key is LandingReason.git_error:
            self._git_errors.observe(window_seconds=self.window_secs)

    def git_error_count_in_window(self) -> int:
        """How many ``git_error`` verdicts fall in the trailing window."""
        return self._git_errors.prune(self.window_secs)

    def snapshot(self) -> dict[LandingReason, int]:
        """A COPY of the cumulative per-reason counts.

        A copy so a caller that mutates what it got back — an escalation body
        builder, say — cannot corrupt the counter it is describing.
        """
        return dict(self._counts)

    def render(self) -> str:
        """One grep-friendly line, every reason present including the zeros.

        Fixed shape on purpose: a row that disappears when its count is zero
        makes ``grep`` answer "no such reason" and "never happened"
        identically.
        """
        return ' '.join(f'{reason}={self._counts[reason]}' for reason in LandingReason)


#: The process-lifetime tally every :func:`branch_work_landed` verdict charges.
#:
#: Module-level rather than per-call because the question it answers — "is this
#: detector failing repeatedly?" — is not a property of any one call.  Tests
#: replace this attribute with a fresh instance for isolation.
LANDING_TALLY = LandingTally()


def _resolve_recovery_emission(
    recovery_emission: RecoveryEmissionConfig | None,
) -> RecoveryEmissionConfig:
    """The caller's live config submodel, or the shipped defaults.

    Lazily imported so this module stays importable without pulling in the
    config stack, and constructed from ``RecoveryEmissionConfig`` rather than
    from local literals so the thresholds have exactly ONE authority.  A
    second copy of ``10`` here would drift from the stanza the operator edits.
    """
    if recovery_emission is not None:
        return recovery_emission

    return RecoveryEmissionConfig()


def _observe_landing_verdict(
    verdict: LandingVerdict,
    *,
    escalation_queue: EscalationQueue | None = None,
    recovery_emission: RecoveryEmissionConfig | None = None,
) -> None:
    """Tally, log, and rate-gate the storm alarm for one verdict.

    Wholly best-effort: :func:`branch_work_landed` promises never to raise, and
    an alarm that cannot be recorded must not be allowed to destroy the verdict
    it was describing.  A recovery sweep that dies because its own telemetry
    failed stops recovering every OTHER task in the same pass.
    """
    try:
        tally = LANDING_TALLY
        tally.record(verdict.reason)
        # Logged EVERY pass, at INFO: a counter nobody can read without a
        # dashboard is a second silence layered on the first.
        logger.info('landing tally (cumulative, per reason): %s', tally.render())
        if verdict.reason is not LandingReason.git_error:
            return
        config = _resolve_recovery_emission(recovery_emission)
        if not config.landing_git_error_escalation_enabled:
            return
        file_landing_git_error_storm_escalation(
            escalation_queue,
            tally=tally,
            rate_per_hour=config.landing_git_error_rate_per_hour,
        )
    except Exception:
        logger.warning(
            'landing tally/storm-escape failed (non-fatal); the verdict is '
            'unaffected',
            exc_info=True,
        )


def is_valid_sha_40(s: object) -> TypeGuard[str]:
    """Return True iff *s* is a well-formed 40-char lowercase hex SHA.

    Used to validate ``branch_base_sha`` values read from task metadata
    before comparing them against live git output.  Any non-conforming
    value is treated as missing so the reconciler falls through to the
    existing citation-grep guard rather than making a bogus comparison.
    """
    return (
        isinstance(s, str)
        and len(s) == 40
        and all(c in '0123456789abcdef' for c in s)
    )


async def branch_is_degenerate(
    git_ops: GitOps, branch: str, metadata: dict[str, Any],
    *, branch_tip_sha: str | None = None,
) -> bool:
    """Return True iff the branch is a provisioning-only degenerate branch.

    A branch is degenerate when its live tip SHA equals the recorded
    branch_base_sha (#1226), meaning zero commits were ever pushed beyond
    the creation point.  Such a branch is still an ancestor of main and is
    still distinct from main's tip, so every ancestry-based already-landed
    check needs this predicate to avoid attributing a foreign commit's
    content to the task.

    Returns False when:
    - branch_base_sha is absent or not a valid 40-hex SHA (backward compat
      for pre-#1226 tasks or tasks whose metadata write failed transiently);
    - resolve_branch_sha returns None (branch ref vanished mid-sweep —
      treat as non-degenerate so the caller falls through to escalate); or
    - the live tip has advanced past the recorded base SHA.

    The metadata check deliberately precedes the git call: an absent or
    malformed base must cost nothing and must never reach a comparison
    against live git output.

    Args:
        git_ops: A ``GitOps`` instance (or a duck-typed stand-in exposing
            ``resolve_branch_sha``).  Not consulted when *branch_tip_sha*
            is supplied.
        branch: The task's branch name (e.g. ``f'task/{task_id}'``).
        metadata: The task's metadata dict, read for ``branch_base_sha``.
        branch_tip_sha: An already-resolved tip for *branch*.  When given,
            it is used verbatim and ``resolve_branch_sha`` is NOT called.
            This is not merely a saved subprocess: a caller that already
            ran an ancestry (or patch-id) check against a tip it observed
            must judge degeneracy against that SAME tip.  Re-reading the
            ref here would let a concurrent warm-lane reseed land between
            the two reads, so a branch whose ancestry was checked at SHA A
            could be judged degenerate/non-degenerate at SHA B and the
            resulting verdict would be anchored on evidence validated for
            a tip that is no longer current (task 3103 review).  Pass
            ``None`` (the default) only when you have not resolved the ref
            yourself — the harness call sites do exactly that.
    """
    branch_base_sha = metadata.get('branch_base_sha')
    if not is_valid_sha_40(branch_base_sha):
        return False
    if branch_tip_sha is None:
        branch_tip_sha = await git_ops.resolve_branch_sha(branch)
    return branch_tip_sha is not None and branch_tip_sha == branch_base_sha


async def _landing_introduces_tip(
    git_ops: GitOps, landing_sha: str | None, branch_tip_sha: str | None,
) -> bool:
    if landing_sha is None or branch_tip_sha is None:
        return False
    if await git_ops.is_ancestor_checked(branch_tip_sha, landing_sha) is not True:
        return False
    return await git_ops.is_ancestor_checked(branch_tip_sha, f'{landing_sha}^1') is False


async def branch_tip_landed(
    git_ops: GitOps, branch: str, branch_tip_sha: str | None,
    *, landing_sha: str | None,
) -> bool:
    """Return True iff *branch_tip_sha* is among the commits a landing brought onto main.

    The landing is *landing_sha*, else *branch*'s own ``Merge <branch> into
    main`` marker; the tip lies in ``landing^1..landing`` of one of them, so
    the branch carries landed work whatever its tip subject says.  Any git
    error answers False.
    """
    if await _landing_introduces_tip(git_ops, landing_sha, branch_tip_sha):
        return True
    marker = await git_ops.find_merge_marker(branch, gate_on_existing_ref=False)
    if marker is None or marker == landing_sha:
        return False
    return await _landing_introduces_tip(git_ops, marker, branch_tip_sha)


@dataclass(frozen=True)
class LandingVerdict:
    """The verdict of this module's landing-evidence producers.

    ONE verdict type for the whole producer family — :func:`branch_work_landed`
    and :func:`validate_landing_evidence` both return this — so a consumer
    never has to know which produced the verdict in order to read it, and there
    is no second shape that must be kept in step forever.  Formerly named
    ``LandingEvidenceVerdict``; that spelling survives as a module-level alias
    (below) and remains valid.

    Attributes:
        accepted: Whether the evidence is attributable AND landed by the
            producing policy (see :class:`LandingMethod`): effect-present
            for :func:`validate_landing_evidence`, patch-id for
            :func:`branch_work_landed` and :func:`validate_reported_landing`.
        evidence_sha: The commit sha to anchor provenance on when
            ``accepted`` is True (the discovered citation, the citation-miss
            fallback's patch-id twin, ``candidate_sha`` in CANDIDATE mode, or
            the reported commit); ``None`` when rejected.
        reason: Machine-readable code; which :class:`LandingReason` members
            each producer emits is listed there.  For
            :func:`validate_landing_evidence`: ``'ok'`` when accepted, else
            ``'no_citation'`` (DISCOVERY only — no commit on main cites the
            task and the content-equivalence fallback declined, see
            ``probe['content_fallback']``) or ``'effect_absent'`` (FIX 1': the evidence sha's effect
            is not present at current main HEAD). (Task 2870 removed the
            former ``'lineage_mismatch'`` DISCOVERY reject — a citation
            unreachable from the branch in both directions is now accepted;
            see :func:`validate_landing_evidence`.)
        probe: Structured facts about the check — ``task_id``, ``branch``,
            ``branch_tip_sha``, ``citation`` (the discovered citation, the
            candidate or the reported commit), ``effect_check_sha`` (the sha
            the final landing check judged), and ``reason`` — so a caller can
            build a structured-facts escalation without prose-parsing.

            Wherever line survival rejected the evidence — an
            ``'effect_absent'`` reject, or an accept the delivered-checks
            differential rescued — ``survival_rejected`` is True and these
            keys carry the divergence diagnostics beside the survival
            measurements :func:`_record_effect_divergence` lists (task 3116;
            absent wherever survival was not measured or held):

            - ``diverged_paths`` — the touched paths that no longer match
              main HEAD, as a list.  ``None`` means "could not be
              determined" (the probe itself failed); ``[]`` means
              "determined, and empty".  The two are deliberately DISTINCT —
              collapsing them would render an unprobeable ``git_ops``
              stand-in as a clean no-divergence result.
            - ``effect_failure`` — the probe's structured failure code (see
              :class:`~orchestrator.git_ops.CommitEffectProbe`), or ``None``
              when the re-probe found the effect PRESENT, which means main
              HEAD advanced between the decision and the probe.
            - ``effect_anchor_sha`` — the commit the divergence comparison
              actually ran against (a merge citation is judged against a
              parent, not against ``effect_check_sha`` itself).
            - ``effect_probe_error`` — present only when the probe raised;
              the ``repr`` of the exception.  Recorded rather than swallowed
              so the escalation states plainly that the paths are unknown.
        method: WHICH attribution path produced this verdict — the explicit
            mode discriminator (see :class:`LandingMethod`).
            ``LandingMethod.unspecified`` means no path ran: the verdict was
            hand-constructed rather than produced by this module.  LAST and
            defaulted on purpose, so every existing positional and
            four-keyword construction is unchanged.
    """

    accepted: bool
    evidence_sha: str | None
    #: ``| str`` mirrors the house spelling for a closed StrEnum vocabulary
    #: whose callers legitimately pass the bare spelling
    #: (``recovery_emission.py``'s ``site: RecoverySite | str`` /
    #: ``reason: LeaveReason | str | None``).  Load-bearing here, not stylistic:
    #: sibling test files OUTSIDE this task's scope hand-construct this verdict
    #: with ``reason='ok'`` / ``'no_citation'`` / ``'effect_absent'``, and the
    #: alias above promises them zero edits — a promise a narrowed annotation
    #: would keep at runtime but break under the type checker.  The vocabulary
    #: stays closed where it is actually enforced: `_REASON_EXPLANATIONS`
    #: completeness is machine-checked against the enum, and this module's own
    #: producers are annotated to emit :class:`LandingReason` members.
    reason: LandingReason | str
    probe: dict[str, Any]
    method: LandingMethod = LandingMethod.unspecified

    @property
    def rescued_by_delivered_checks(self) -> bool:
        """Accepted by the delivered-checks differential, NOT by effect survival.

        The rescue discriminant for every reader in this package.  A rescue
        needs a survival rejection (``probe['survival_rejected']``) that the
        differential then overturned: its ``evidence_sha`` IS on main but its
        effect is ABSENT at main HEAD — the shape FIX 1' guards — so
        ``accepted``/``evidence_sha`` alone cannot tell it from a
        fully-guarded accept (see :func:`_delivered_checks_differential`).
        A confirmed differential that ATTRIBUTED a reported commit
        (:func:`validate_reported_landing`, attribution basis
        ``delivered_checks``) rescued nothing, because the patch-id step never
        measures survival.  Equality, not truthiness: ``no_signal`` and
        ``disabled`` are truthy yet only reach a reject.
        ``escalation/src/escalation/git_authority.py::_evidence_verdict`` still
        repeats the comparison inline, reading only
        :func:`validate_landing_evidence` verdicts, where the two agree; task
        4500's call-site audit owns repointing it here.
        """
        return (
            self.accepted
            and self.probe.get('survival_rejected') is True
            and self.probe.get('delivered_checks_outcome') == DifferentialOutcome.confirmed
        )

    @property
    def fork_point_unresolved(self) -> bool:
        """The patch-id tier had no fork point to search from.

        A reject carrying it describes the detector, not the task.
        """
        return self.probe.get('evidence_source') == EvidenceSource.merge_base_unresolved


#: Backward-compatible alias for the pre-rename spelling.  ``harness.py`` and
#: ``merge_queue.py`` import this name and use it as an annotation, and four
#: sibling test files construct it by keyword; the alias keeps every one of
#: them working with zero edits.  Deliberately an ALIAS and not a second
#: dataclass or a subclass — two verdict types that must agree forever is
#: exactly the lockstep duplication this task exists to avoid.
LandingEvidenceVerdict = LandingVerdict


async def _record_effect_divergence(
    git_ops: GitOps, effect_check_sha: str, probe: dict[str, Any],
) -> None:
    """Enrich *probe* with WHICH paths diverged, on the effect_absent reject
    path only (task 3116).

    Awaits ``git_ops.describe_commit_effect_in_main(effect_check_sha)`` and
    writes ``diverged_paths`` / ``effect_failure`` / ``effect_anchor_sha``,
    plus the part-(b) SURVIVAL facts that actually decided the verdict
    (``aggregate_survival`` and its ``added_lines_total`` denominator, the
    worst guarded file and its ratio, the three thresholds applied, and any
    ``vacuous_paths``).

    Carrying the survival numbers is not decoration.  Since part (b),
    ``diverged_paths`` is an explicitly DEMOTED diagnostic — it no longer
    decides anything — so an escalation that printed only the paths would
    show the reader everything except the measurement the rejection was
    actually based on, and invite exactly the "it says diverged, so it was
    reverted" leap this task exists to stop.  The thresholds ride along so a
    later retune is visible in the output instead of silently changing what
    the same numbers mean.

    Called ONLY after the boolean ``commit_effect_present_in_main`` has
    already rejected, and never on the accept path — the decision is the
    bool's, this is only its explanation.  The extra git work is free in
    practice because both calls hit the same ``(commit_sha, main_sha)`` memo.

    Diagnostic-only, so it must NEVER break a gate decision: any exception is
    contained.  But it is NOT swallowed — the failure is recorded into
    ``probe``, which is rendered verbatim into the escalation a human reads,
    and logged at WARNING with a traceback.  That is the repo's
    structured-facts-at-failure / no-silent-fail-soft invariant applied to
    this try/except.  The realistic trigger is a duck-typed ``git_ops``
    stand-in predating this method (the shape seven gate-wiring test files
    construct), which raises AttributeError here.

    On failure ``diverged_paths`` is set to None — "could not be determined",
    deliberately distinct from ``[]`` — so a formatter can never render an
    unprobeable stand-in as a clean no-divergence result.

    It records the rejection itself (``survival_rejected``) as well as its
    diagnostics, before the probe that can fail, so a rescue reads as one
    even when the diagnostics are missing.
    """
    probe['survival_rejected'] = True
    try:
        result = await git_ops.describe_commit_effect_in_main(effect_check_sha)
        probe['diverged_paths'] = list(result.diverged_paths)
        probe['effect_failure'] = result.failure
        probe['effect_anchor_sha'] = result.anchor_sha
        probe['aggregate_survival'] = result.aggregate_survival
        probe['added_lines_total'] = result.added_lines_total
        probe['worst_guarded_path'] = result.worst_guarded_path
        probe['worst_guarded_survival'] = result.worst_guarded_survival
        probe['aggregate_threshold'] = result.aggregate_threshold
        probe['per_file_threshold'] = result.per_file_threshold
        probe['per_file_min_added_lines'] = result.per_file_min_added_lines
        probe['vacuous_paths'] = list(result.vacuous_paths)
    except Exception as exc:
        probe['diverged_paths'] = None
        probe['effect_probe_error'] = repr(exc)
        logger.warning(
            'describe_commit_effect_in_main failed for %s — the effect_absent '
            'escalation will report that diverged paths could not be determined',
            effect_check_sha, exc_info=True,
        )


#: Per-check differential verdicts recorded in
#: ``probe['delivered_checks_legs']`` (task 3116).  ``'made_true_by_this_commit'``
#: is the only one that confirms; every other value is explicitly NO SIGNAL,
#: never evidence against a landing.
_DIFFERENTIAL_CONFIRMED = 'made_true_by_this_commit'


def _main_ref(git_ops: GitOps) -> str:
    """The project's main BRANCH NAME, honouring ``config.main_branch``.

    ``main`` is a configurable Pydantic field, not a constant, and a project
    that sets it to anything else would otherwise have the differential's
    third leg permanently dead: an unresolvable ref makes
    ``run_delivered_check`` return ERRORED, which degrades to no_signal and
    silently declines every upgrade, with no diagnostic saying why (amendment
    pass, review finding).

    The BRANCH NAME, deliberately not a sha resolved here — see
    :func:`_delivered_checks_differential`'s docstring for why the third leg
    must ask about HEAD *now*.

    Falls back to ``'main'`` for a duck-typed ``git_ops`` stand-in carrying no
    config (the shape several gate-wiring test files construct), which is the
    pre-amendment behaviour rather than a crash.
    """
    ref = getattr(getattr(git_ops, 'config', None), 'main_branch', None)
    return ref if isinstance(ref, str) and ref else 'main'


async def _usable_branch_base(
    git_ops: GitOps, recorded: object, head: str,
) -> str | None:
    """*recorded* (a task's raw ``metadata.branch_base_sha``) when it can be
    trusted as a baseline for *head*, else None: it must be a 40-hex sha and
    an ancestor of *head*, so a malformed, foreign or rebase-stale value falls
    through to the caller's next rung instead of naming a wrong baseline.
    """
    if is_valid_sha_40(recorded) and await git_ops.is_ancestor(recorded, head):
        return recorded
    return None


async def _fork_point(git_ops: GitOps, sha: str) -> str | None:
    """*sha*'s merge base with main, or None when it cannot be resolved.

    None covers a stand-in git_ops without
    :meth:`~orchestrator.git_ops.GitOps.merge_base_with_main`, a deleted
    branch, and any git failure (logged).
    """
    resolver = getattr(git_ops, 'merge_base_with_main', None)
    if resolver is None:
        return None
    try:
        fork_point = await resolver(sha)
    except Exception:
        logger.warning(
            'fork-point resolution failed for %s — the delivered-checks '
            'differential falls back to its first parent',
            sha, exc_info=True,
        )
        return None
    return fork_point if isinstance(fork_point, str) and fork_point else None


async def _range_cites_only(
    git_ops: GitOps, base: str, tip: str, *, task_id: str, pattern_template: str | None,
) -> bool:
    """True when ``base..tip`` holds at least one non-merge commit and every
    non-merge commit's SUBJECT cites *task_id*.

    False for an opted-out (``''``) or invalid citation pattern, and for a
    stand-in *git_ops* without a git config: ownership cannot be shown.
    """
    try:
        pattern = task_citation_pattern(
            task_id, pattern_template,
            branch_prefix=git_ops.config.branch_prefix, main_branch=git_ops.config.main_branch,
        )
    except (AttributeError, CitationPatternInvalid):
        return False
    if pattern is None:
        return False
    out = await git_read(git_ops, [
        'git', 'log', '--no-merges', '-z', '--format=%s', f'{base}..{tip}',
    ])
    subjects = [subject for subject in out.split('\0') if subject.strip()]
    cites = re.compile(pattern)
    return bool(subjects) and all(cites.search(subject) for subject in subjects)


async def _is_merge_commit(git_ops: GitOps, sha: str) -> bool:
    out = await git_read(git_ops, ['git', 'log', '-1', '--format=%P', sha])
    return len(out.split()) > 1


async def _differential_parent_ref(
    git_ops: GitOps, effect_check_sha: str, branch_tip: BranchTipAnchor | None,
) -> tuple[str | None, DifferentialBaseline]:
    """The ref that stands for "before this landing" in the differential, and
    the rung that named it; None when no ref can.

    ``<sha>^1`` for a MERGE-COMMIT or citation anchor (no *branch_tip*): the
    first parent is main-before-the-merge, exactly the pre-merge baseline the
    sequence needs.

    A BRANCH-TIP anchor's ``^1`` is the branch's own previous commit, which
    already carries any capability an earlier branch commit delivered.  Its
    ladder:

    1. fork point from main unresolved: ``tip^1``, the pre-amendment
       behaviour, a weaker baseline that can only cost an upgrade, never
       manufacture one;
    2. fork point differs from the tip, so the tip is still off main: the
       fork point;
    3. fork point IS the tip, so the tip is already on main (task 7836): the
       recorded ``branch_base_sha``, when :func:`_usable_branch_base` trusts
       it, it differs from the tip, and every non-merge commit in
       ``record..tip`` cites the task;
    4. otherwise ``tip^1`` for a single-parent tip, and no baseline at all
       for a merge-commit tip.

    The parent leg never names the anchor itself: a parent equal to the
    citation leg makes FAILED -> DELIVERED -> DELIVERED impossible.  The
    record is the oldest, most permissive baseline.  The workflow keeps it at
    the dispatch-time main after an in-place rebase or a merge of main, and
    then ``record..tip`` carries other tasks' commits, whose capabilities this
    task must never be credited with: rung 3's citation test is what refuses
    such a record.  It cannot tell a foreign commit from the factory's own
    uncited ones (``wip: amendment round N``, ``chore: save WIP before …``),
    so those refuse the record too, by decision: the landing falls to rung 4,
    which can cost an upgrade but never manufacture one.  Pinned by
    ``orchestrator/tests/test_landing_evidence.py::TestDeliveredChecksDifferentialRealGitDiscovery``.
    """
    first_parent = (f'{effect_check_sha}^1', DifferentialBaseline.first_parent)
    if branch_tip is None:
        return first_parent
    fork = await _fork_point(git_ops, effect_check_sha)
    if fork is None:
        return first_parent
    if fork != effect_check_sha:
        return fork, DifferentialBaseline.fork_point
    recorded = await _usable_branch_base(git_ops, branch_tip.branch_base_sha, effect_check_sha)
    if (
        recorded is not None and recorded != effect_check_sha
        and await _range_cites_only(
            git_ops, recorded, effect_check_sha,
            task_id=branch_tip.task_id, pattern_template=branch_tip.pattern_template,
        )
    ):
        return recorded, DifferentialBaseline.recorded_branch_base
    if await _is_merge_commit(git_ops, effect_check_sha):
        return None, DifferentialBaseline.unavailable
    return first_parent


async def _differential_leg(
    git_ops: GitOps, check: dict[str, Any], *, parent_ref: str, citation_ref: str, main_ref: str,
) -> tuple[dict[str, Any], bool]:
    """*check*'s three-leg record for ``probe['delivered_checks_legs']``, and
    whether it was FAILED at the parent and DELIVERED at the citation and main.

    A non-grep check is an explicit no-signal carve-out, run at no ref: a
    script check execs against the LIVE CHECKOUT, so running it three times
    would answer identically each time.

    LAZY import (``# noqa: PLC0415``), mirroring
    :func:`file_unattributed_landing_escalation`'s ``escalation.models``
    import: this module deliberately imports nothing from ``orchestrator`` at
    module level (see the module docstring) because
    ``orchestrator.delivered_checks`` imports ``orchestrator.git_ops``, and a
    module-level edge here would re-create the harness<->merge_queue cycle
    this module was extracted to avoid.
    """
    from orchestrator.delivered_checks import (
        DeliveredCheckResult,
        run_delivered_check,
    )

    kind = check.get('kind')
    if kind != 'grep':
        verdict = 'script_kind_no_signal' if kind == 'script' else 'unsupported_kind_no_signal'
        return {'name': check.get('name'), 'kind': kind, 'verdict': verdict}, False
    results = {}
    for label, ref in (('parent', parent_ref), ('citation', citation_ref), ('main', main_ref)):
        results[label] = await run_delivered_check(
            check, project_root=git_ops.project_root, ref=ref,
        )
    made_true = (
        results['parent'] is DeliveredCheckResult.FAILED
        and results['citation'] is DeliveredCheckResult.DELIVERED
        and results['main'] is DeliveredCheckResult.DELIVERED
    )
    return {
        'name': check.get('name'),
        'kind': kind,
        'expect': check.get('expect'),
        'parent': results['parent'].value,
        'citation': results['citation'].value,
        'main': results['main'].value,
        'verdict': _DIFFERENTIAL_CONFIRMED if made_true else 'no_signal',
    }, made_true


async def _delivered_checks_differential(
    git_ops: GitOps,
    effect_check_sha: str,
    delivered_checks: list[dict[str, Any]],
    probe: dict[str, Any],
    *,
    branch_tip: BranchTipAnchor | None = None,
    enabled: bool,
) -> bool:
    """The SECOND accept path: did *effect_check_sha* MAKE a declared
    capability true? (task 3116 part b.)

    Threshold line survival (``commit_effect_present_in_main``) recovers most
    of the false-positive class, but it remains a heuristic over line sets.
    This is orthogonal POSITIVE evidence, and it is the task's OWN declared
    ground truth: run each ``metadata.delivered_checks`` entry at three refs —

        PARENT        the pre-branch baseline: ``<sha>^1`` for a merge-commit
                      or citation anchor; for a *branch_tip* anchor, its fork
                      point while off main, the recorded ``branch_base_sha``
                      once on main when every own commit since it cites the
                      task, else ``^1`` or none (see
                      :func:`_differential_parent_ref`)
        ``<sha>``     the citation itself
        MAIN          current HEAD, named by ``config.main_branch``

    — and confirm when a check was FALSE at the parent, TRUE at the citation
    and TRUE now.  That sequence is the whole signal: a check that merely
    passes at main proves nothing, because the capability may have arrived by
    any other route or have been true all along.  Only the three legs together
    say THIS commit made it true, which no amount of line-set decay can argue
    with.

    **UPGRADE-ONLY.**  This is called from inside the ``effect_absent`` reject
    branch and nowhere else, so it is structurally incapable of rejecting a
    landing that survival accepted — the rule holds by construction rather
    than by care.  That matters because the stored checks are NOT trustworthy
    input: they rot when a path is renamed (erroring forever), they are
    sometimes written broad enough to have been true before the merge, and 2
    of the 458 live entries are ``script`` kind, which takes no ref at all.
    Every one of those degrades to NO SIGNAL.

    ``expect`` is honoured ONE LAYER DOWN and must not be re-applied here.
    :func:`~orchestrator.delivered_checks.run_delivered_check` already
    resolves it (for ``expect='absent'`` it is NO-match that means DELIVERED),
    so the leg pattern reads uniformly for both expects.  Inverting again for
    the 43 stored ``expect='absent'`` checks would read a capability a LATER
    commit removed as proof that this one delivered it — the exact
    double-inversion this docstring exists to prevent.

    The main leg deliberately names the BRANCH (``config.main_branch``, via
    :func:`_main_ref`) rather than a sha resolved here: it asks whether the
    capability holds at HEAD *now*, which is the question, and it matches
    ``run_delivered_check``'s own contract (grep is evaluated against the
    committed tree at *ref*).  The first two legs are immutable history, so a
    HEAD advance mid-differential can only change the freshness of the third,
    not the "this commit made it true" core.

    KILL SWITCH.  Honours *enabled*, the caller's ``delivered_checks.enabled``
    leaf, the same flag ``Harness._delivered_checks_withhold`` honours for the
    mark-done gate.  Without it, disabling the delivered-checks feature would
    still leave this consumer of it running task-declared checks (amendment
    pass, review finding).  Nothing is read off *git_ops*: a real
    ``GitOps.config`` is the ``git`` sub-config, which carries no such field.

    Writes ``delivered_checks_legs`` (every check's three-leg outcome) and
    ``delivered_checks_outcome`` (a :class:`DifferentialOutcome`) into
    *probe*, so the escalation can say "capability X was made true by this
    merge" or state plainly that there was no signal.  Returns True only on a
    confirmation; any exception is contained, recorded in
    ``delivered_checks_error`` and logged, and declines the upgrade — the
    fail-safe direction for an accept path is to not accept.
    """
    if not enabled:
        # Switched off fleet-wide. Recorded, never silent: an operator who
        # disabled the feature must be able to see in the escalation that the
        # second accept path was not merely unlucky.
        probe['delivered_checks_legs'] = []
        probe['delivered_checks_outcome'] = DifferentialOutcome.disabled
        return False

    main_ref = _main_ref(git_ops)
    legs: list[dict[str, Any]] = []
    confirmed = False
    try:
        parent_ref, baseline = await _differential_parent_ref(
            git_ops, effect_check_sha, branch_tip,
        )
        probe['delivered_checks_parent_ref'] = parent_ref
        probe['delivered_checks_baseline'] = baseline
        if parent_ref is not None:
            for check in delivered_checks:
                leg, made_true = await _differential_leg(
                    git_ops, check,
                    parent_ref=parent_ref, citation_ref=effect_check_sha, main_ref=main_ref,
                )
                legs.append(leg)
                confirmed = confirmed or made_true
    except Exception as exc:
        # Contained but NOT swallowed (structured-facts-at-failure): the whole
        # differential declines rather than upgrading on partial evidence.
        confirmed = False
        probe['delivered_checks_error'] = repr(exc)
        logger.warning(
            'delivered-checks differential failed for %s — the landing will '
            'be reported as unattributed with no differential signal',
            effect_check_sha, exc_info=True,
        )
    probe['delivered_checks_legs'] = legs
    probe['delivered_checks_outcome'] = (
        DifferentialOutcome.confirmed if confirmed else DifferentialOutcome.no_signal
    )
    return confirmed


async def _resolve_main_reachable_evidence(
    git_ops: GitOps, task_id: str, head: str, probe: dict[str, Any],
    *, pattern_template: str | None,
) -> str | None:
    """Resolve a MAIN-REACHABLE commit carrying *task_id*'s work, or None.

    Contract invariant 3 in one place: the sha :func:`branch_work_landed`
    anchors provenance on must be a commit reachable from main that carries
    this task's work.  Two tiers, tried in order, and NO third tier:

    1. **Citation** — ``find_task_citation_commit``, by the project's
       *pattern_template* (none on a ``''`` opt-out), walks
       ``config.main_branch``'s own history, so anything it returns is
       main-reachable by construction; no extra reachability check is needed
       (and none is done, which is what keeps this leg off the decaying
       path-set predicates — see :func:`branch_work_landed`).
    2. **Patch-id equivalent** — :func:`_patch_id_equivalent_on_main`, by
       patch-id ONLY.  ``find_equivalent_commit``'s unique-subject tier is
       excluded because its hit need not carry *head*'s diff: on a reseeded
       ancestor tip (containment is vacuous there) one later main commit
       repeating the tip's subject would otherwise be stamped as this task's
       landing (esc-4648-5, the narrowing task 4862 applied to the content
       fallback).

    Returns ``None`` when NEITHER tier resolves.  The caller turns that into
    :attr:`LandingReason.no_attribution` rather than accepting: anchoring on
    the branch tip (which in the rebase-landing shape is not on main at all)
    or on main's current tip (which is whatever landed most recently, from any
    task) would FABRICATE provenance — the exact defect the citation guard was
    introduced to prevent, re-created one layer down.

    *head* is used as the equivalence target as-is.  A tip that carries no
    diff of its own — an empty commit, or a merge commit, whose ``git log -p``
    output git suppresses by default — simply fails to resolve and lands on
    ``no_attribution``; it is never guessed around.  (The sync-merge tip
    shape, boundary row B2, is handled explicitly by a later step of this
    task; until then it degrades to a refusal, not to a wrong answer.)

    Every decision is recorded in *probe* under ``evidence_source`` so a
    reader of the escalation can see WHICH tier answered, or which one
    declined.
    """
    citation = await git_ops.find_task_citation_commit(
        task_id, pattern_template=pattern_template,
    )
    if citation:
        probe['citation'] = citation
        probe['evidence_source'] = EvidenceSource.citation
        return citation
    return await _patch_id_equivalent_on_main(git_ops, head, probe)


async def _patch_id_equivalent_on_main(
    git_ops: GitOps, head: str, probe: dict[str, Any],
) -> str | None:
    """The commit on main whose diff is patch-id equivalent to *head*'s, or None.

    ``find_equivalent_commit`` over ``merge-base(main, head)..HEAD`` in
    ``project_root``, whose HEAD is main.  The map it builds is keyed on
    ``git patch-id --stable``, so the sha it returns is the commit on main
    whose diff is equivalent to *head*'s — the replayed twin a rebase landing
    produces.  An ambiguous patch-id yields ``None`` rather than an arbitrary
    pick, a refuse-to-guess posture inherited here deliberately.  The search
    is patch-id ONLY: ``find_equivalent_commit``'s subject tier is never
    used, because its hit need not carry *head*'s diff, and every caller
    anchors provenance on the answer.
    """
    base = await git_ops.merge_base_with_main(head)
    probe['merge_base'] = base
    if base is None:
        probe['evidence_source'] = EvidenceSource.merge_base_unresolved
        return None

    equivalent = await git_ops.find_equivalent_commit(
        git_ops.project_root, base, head, patch_id_only=True,
    )
    probe['evidence_source'] = (
        EvidenceSource.patch_id_equivalent if equivalent
        else EvidenceSource.no_equivalent_on_main
    )
    return equivalent


async def _unresolvable_endpoints(git_ops: GitOps, *refs: str) -> list[str]:
    """Which of *refs* do NOT resolve to a commit in this repo right now.

    The health re-probe behind :func:`branch_work_landed`'s ``not_contained``
    arm: before a ``+`` line is believed as "this task never landed", git is
    asked a question whose failure is unambiguous.

    Implemented as ``is_ancestor(ref, ref)``: ``git merge-base --is-ancestor
    X X`` succeeds for every commit (a commit is its own ancestor) and fails
    for anything that does not resolve, so the rc alone answers "does this
    ref exist?" without a second ref-resolution authority in the module and
    without :meth:`resolve_branch_sha`'s ``refs/heads/`` restriction — the
    endpoints here are a raw sha and a branch NAME, and only one of them is a
    local branch.

    Returns the refs that failed, in the order given, so the caller can
    record WHICH endpoint was unreadable rather than only that one was.
    """
    unresolvable: list[str] = []
    for ref in refs:
        if not await git_ops.is_ancestor(ref, ref):
            unresolvable.append(ref)
    return unresolvable


class _NoOpQuestion(NamedTuple):
    """Which two commit-ishes the no-op guard should diff, if any.

    Three distinguishable outcomes, and collapsing any pair of them
    re-introduces a bug this task exists to remove:

    - ``left``/``right`` both set — ask ``left..right``.
    - both ``None`` with ``indeterminate=False`` — the question is
      INAPPLICABLE (no baseline exists for this shape).  The guard is skipped
      and the verdict is decided by the arms after it.
    - both ``None`` with ``indeterminate=True`` — git could not answer.  That
      is a broken DETECTOR, never a statement about the task, so the caller
      maps it to ``git_error``.
    """

    left: str | None
    right: str | None
    indeterminate: bool


async def _no_op_question(
    git_ops: GitOps,
    upstream: str,
    head: str,
    metadata: dict[str, Any] | None,
    probe: dict[str, Any],
) -> _NoOpQuestion:
    """Resolve the baseline the no-op guard measures *head*'s contribution from.

    A LADDER, tried in order, because no single formula is correct for every
    landing shape.  Which rung answered is recorded in
    ``probe['no_op_baseline']``; a reader of the escalation can then see what
    the emptiness claim was measured against, which the bare boolean cannot
    say.

    1. **The recorded ``branch_base_sha``** — the fork point the orchestrator
       wrote down when it CREATED the branch, and the only rung that stays
       correct for a COALESCED landing: a merge train brings several tasks in
       at once, so the train merge's own diff is non-empty even when this
       branch contributed nothing to it.  Rungs 2 and 3 would both read that
       as "not a no-op".  Validated by :func:`_usable_branch_base`, so a
       malformed, foreign or rebase-stale value falls through instead of
       making ``git diff`` fail.
    2. **``merge-base(upstream, head)``** — the honest fork point while the
       branch is still OUTSIDE ``upstream``'s history (the unlanded and
       rebase-landing shapes).
    3. **The landing merge's own contribution** — used exactly when rung 2
       degenerates, i.e. when *head* is ALREADY an ancestor of *upstream* and
       the merge base is therefore *head* itself.  See
       :meth:`~orchestrator.git_ops.GitOps.landing_merge_for`: taking rung 2's
       answer at face value here would report EVERY merged landing as a no-op
       and re-dispatch it forever.

    When rung 3 finds no merge either — a fast-forward landing, or a branch
    parked at an old ``upstream`` commit with no metadata — there is no
    baseline at all and the question is declared INAPPLICABLE rather than
    answered.  That is a deliberate, recorded degradation: the guard goes
    quiet and the later arms decide, so the cost is a no-op landing that must
    be caught by attribution instead.  Supplying ``branch_base_sha`` (rung 1)
    removes it, which is why every orchestrator-dispatched caller has one.
    """
    recorded = await _usable_branch_base(
        git_ops, (metadata or {}).get('branch_base_sha'), head,
    )
    if recorded is not None:
        probe['no_op_baseline'] = 'recorded_branch_base'
        return _NoOpQuestion(recorded, head, False)

    fork_point = await git_ops.merge_base_with_main(head)
    probe['no_op_fork_point'] = fork_point
    if fork_point is None:
        # Two disconnected histories, an unreadable object or a locked repo.
        # NOT "the branch has content" and NOT "the branch delivered nothing".
        probe['no_op_baseline'] = 'indeterminate'
        return _NoOpQuestion(None, None, True)
    if fork_point != head:
        probe['no_op_baseline'] = 'merge_base'
        return _NoOpQuestion(fork_point, head, False)

    landing_merge = await git_ops.landing_merge_for(head, upstream)
    if landing_merge is not None:
        probe['no_op_baseline'] = 'landing_merge'
        probe['no_op_landing_merge'] = landing_merge
        return _NoOpQuestion(f'{landing_merge}^1', landing_merge, False)

    probe['no_op_baseline'] = 'unavailable'
    return _NoOpQuestion(None, None, False)


def _new_probe(
    *,
    task_id: str,
    branch: str,
    branch_tip_sha: str | None,
    method: LandingMethod,
    **extra: Any,
) -> dict[str, Any]:
    """Seed the structured-facts probe every producer mode carries.

    ``method`` is seeded UP FRONT, and :func:`_stamped_verdict` restamps the
    method each verdict is built with, on a reject as on an accept: a
    consumer reading a REJECTED verdict is precisely the one that needs to
    know whether the answer came from the non-decaying patch-id contract or
    from the legacy effect-present policy.

    *extra* carries each producer's own seeds — ``upstream_ref`` for
    :func:`branch_work_landed`, ``effect_check_sha`` and
    ``delivered_checks_state`` for :func:`validate_landing_evidence` (plus
    ``declared_files`` and ``review_parent_branch`` for
    :func:`validate_reported_landing`).  They
    stay per-producer rather than being unioned here: a key seeded for a
    producer that never writes it would read as "measured, and absent" when
    the truth is "never asked".
    """
    probe: dict[str, Any] = {
        'task_id': task_id,
        'branch': branch,
        'branch_tip_sha': branch_tip_sha,
        'citation': None,
        'method': method,
    }
    probe.update(extra)
    return probe


def _stamped_verdict(
    *,
    accepted: bool,
    evidence_sha: str | None,
    reason: LandingReason,
    probe: dict[str, Any],
    method: LandingMethod,
    escalation_queue: EscalationQueue | None,
    recovery_emission: RecoveryEmissionConfig | None,
) -> LandingVerdict:
    """Build, tally and return one verdict — the family's single exit.

    Every verdict either producer returns comes through here, which is what
    makes the tally trustworthy: a counter that some exits bypass reports a
    healthier detector than the one that is running, and the one exit most
    likely to be forgotten is the exception handler — the exact path that
    matters most.

    ``probe`` is COPIED into the verdict, so the caller may keep mutating its
    working dict across later arms without retroactively editing a verdict it
    already returned.
    """
    probe['reason'] = reason
    probe['method'] = method
    verdict = LandingVerdict(
        accepted=accepted,
        evidence_sha=evidence_sha,
        reason=reason,
        probe=dict(probe),
        method=method,
    )
    _observe_landing_verdict(
        verdict,
        escalation_queue=escalation_queue,
        recovery_emission=recovery_emission,
    )
    return verdict


def _accept_verdict(
    evidence_sha: str,
    *,
    reason: LandingReason,
    probe: dict[str, Any],
    method: LandingMethod,
    escalation_queue: EscalationQueue | None = None,
    recovery_emission: RecoveryEmissionConfig | None = None,
) -> LandingVerdict:
    """An accepted verdict anchored on *evidence_sha*.

    ``reason`` is explicit and not defaulted because the two producers accept
    under DIFFERENT codes — :attr:`LandingReason.landed` for the Contract's
    patch-id producer, the legacy :attr:`LandingReason.ok` for
    :func:`validate_landing_evidence`, whose callers are exactly the sites
    that keep the legacy policy
    (``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7).
    Defaulting it would let a caller silently emit the other one's spelling.
    """
    return _stamped_verdict(
        accepted=True, evidence_sha=evidence_sha, reason=reason,
        probe=probe, method=method,
        escalation_queue=escalation_queue, recovery_emission=recovery_emission,
    )


def _reject_verdict(
    reason: LandingReason,
    *,
    probe: dict[str, Any],
    method: LandingMethod,
    escalation_queue: EscalationQueue | None = None,
    recovery_emission: RecoveryEmissionConfig | None = None,
) -> LandingVerdict:
    """A rejected verdict.  ``evidence_sha`` is always ``None``.

    Structurally, not by convention: a rejected verdict carrying a sha is an
    invitation for a caller to stamp provenance on evidence this module just
    refused to attribute.
    """
    return _stamped_verdict(
        accepted=False, evidence_sha=None, reason=reason,
        probe=probe, method=method,
        escalation_queue=escalation_queue, recovery_emission=recovery_emission,
    )


async def _containment_rejection(
    git_ops: GitOps, head: str, upstream: str, probe: dict[str, Any],
) -> LandingReason | None:
    """The containment arm of :func:`branch_work_landed`: None when contained."""
    containment = await _classify_patch_containment(head, upstream, git_ops)
    probe['patch_id_containment'] = containment
    if containment is PatchContainment.contained:
        return None
    if containment is PatchContainment.vacuous:
        return await _ancestry_containment_rejection(git_ops, head, upstream, probe)
    if containment is PatchContainment.unreadable:
        probe['git_error_stage'] = 'patch_id_containment'
        return LandingReason.git_error
    # A not_contained answer means "this task never landed", the verdict that
    # re-dispatches, so it is re-probed before it is believed: both endpoints
    # were resolved before the call, so if either fails to re-resolve NOW the
    # repo changed under the call and the answer is not about the task.
    unresolvable = await _unresolvable_endpoints(git_ops, head, upstream)
    probe['containment_unresolvable'] = unresolvable
    probe['containment_recheck'] = 'unhealthy' if unresolvable else 'healthy'
    if unresolvable:
        probe['git_error_stage'] = 'patch_id_containment'
        return LandingReason.git_error
    return LandingReason.not_landed


async def _no_op_rejection(
    git_ops: GitOps, left: str, right: str, probe: dict[str, Any],
) -> LandingReason | None:
    """The no-op arm: ``no_op_landing`` when *left* to *right* changes nothing, None when it changes something.

    TRI-STATE, and the third state is NOT "not a no-op": collapsing it would
    launder a broken merge-base or an unreadable commit into a statement about
    the task, so an unanswered diff is ``git_error``.  The probe out-parameter
    carries the measured commit's parent shas and merge-base into the verdict,
    so an escalation body can show whether it is a merge without re-running git.
    """
    net_empty = await git_ops.net_diff_is_empty(left, right, probe=probe)
    probe['net_diff_is_empty'] = net_empty
    if net_empty is None:
        probe['git_error_stage'] = 'net_diff_is_empty'
        return LandingReason.git_error
    return LandingReason.no_op_landing if net_empty else None


async def _ancestry_containment_rejection(
    git_ops: GitOps, head: str, upstream: str, probe: dict[str, Any],
) -> LandingReason | None:
    """Containment decided by :func:`_containment_by_ancestry`: None when *head* is on *upstream*.

    The vacuous arm of :func:`_containment_rejection`, and the whole
    containment arm of :func:`_patch_id_commit_verdict`.
    """
    reading = await _containment_by_ancestry(git_ops, head, upstream)
    probe['containment_by_ancestry'] = reading.on_target
    if reading.containment is Containment.UNKNOWN:
        probe['git_error_stage'] = 'patch_id_containment'
        return LandingReason.git_error
    return None if reading.containment is Containment.CONTAINED else LandingReason.not_landed


async def branch_work_landed(
    git_ops: GitOps,
    task_id: str,
    branch: str,
    *,
    branch_tip_sha: str | None,
    metadata: dict[str, Any] | None = None,
    pattern_template: str | None,
    escalation_queue: EscalationQueue | None = None,
    recovery_emission: RecoveryEmissionConfig | None = None,
) -> LandingVerdict:
    """Has *branch*'s work landed on main, by PATCH-ID equivalence?

    The PRD "landed-not-done-recovery" Contract's producer, and the
    NON-DECAYING counterpart to :func:`validate_landing_evidence`.  Both
    return the same :class:`LandingVerdict`; this one sets
    :attr:`LandingMethod.patch_id` so a consumer can read which policy
    decided.

    **Why a second producer rather than a fix to the first.** The existing
    landing-detection policy asks two questions that DECAY: "does a commit on
    main cite this task?" (a rebase landing rewrites the shas and drops the
    citation, so there is nothing to cite) and "is the cited commit's effect
    still present at main HEAD?" (later commits touching the same paths erode
    line survival past the 0.98/0.90 thresholds).  Patch-id equivalence asks
    instead "is an equivalent patch anywhere in main's history?", which no
    later commit can un-answer.

    **Containment is by ``git cherry``**, through
    :func:`_classify_patch_containment` in this module, the one owner of that
    call and its parse (``patch_content_contained`` derives from it), so the
    repo keeps a single patch-id authority.

    **Mind the argument order at that call**: the classifier is called
    ``(head, upstream)`` but shells ``git cherry <upstream> <head>``.  Passing
    them the way the shell command reads would invert the question into "is
    main's history contained in the branch?", which a freshly-created branch
    answers YES to.

    ``git cherry`` SKIPS merge commits (measured, not assumed — see
    ``TestBoundaryFixtures.test_git_cherry_skips_merge_commits``), which is what
    makes a sync-merge tip safe here: a branch that pulled main in to resolve
    a conflict has a merge commit at its tip carrying main's own history, and
    a containment check that counted it would report a landed branch as
    unlanded.  The containment question is therefore already restricted to the
    branch's OWN non-merge commits, with no extra filtering needed.  EMPTY
    output from a tip that is NOT an ancestor of main is refused as
    ``not_landed``: a branch with no non-merge commit beyond main has nothing
    whose containment could be proven.  That is the same rule as check (c) in
    ``skills/_shared/deriving-landed-sha.md``, which likewise applies only off
    the ancestor arm; a tip already on main prints nothing for a genuine
    landing, and ``probe['containment_by_ancestry']`` records which arm ran.

    **THE NON-DECAY INVARIANT — the PRD's headline, and it may not be
    waived.** Once this function has reported a branch landed, NO subsequent
    commit on main may change that verdict unless the work is GENUINELY
    REMOVED from main's history.  Later commits that touch, rewrite or churn
    the very same paths must not weaken it, and neither must a post-hoc
    ``git revert`` (which ADDS an inverse commit and leaves the original
    patch-ids in place).  Its regression pin is
    ``test_branch_work_landed.py``'s ``TestB1NonDecay``, which re-runs this
    function after EVERY one of five same-path churn commits — sampling the
    whole sequence, because "never decayed" and "decayed and recovered" are
    indistinguishable from a single end-state check.

    It is the headline invariant because the legacy policy's false negative is
    MONOTONIC: each later commit touching those paths erodes line survival
    further, so every detection attempt is strictly less likely to succeed
    than the one before it.  A stranded task therefore becomes progressively
    LESS recoverable the longer it goes unnoticed, and past some point is not
    recoverable at all — the failure mode that stranded tasks 3103 and 3916.
    A merely-flaky detector is an annoyance; a monotonically-decaying one
    converts a transient miss into a permanent loss.

    Concretely, that forbids two things in this function's body, and both are
    pinned at a zero call count by ``TestB2SyncMergeTip.
    test_neither_decaying_predicate_is_ever_awaited`` across every boundary
    row: ``git_ops.branch_content_in_main`` (byte-identity of the touched
    paths against main RIGHT NOW) and ``git_ops.commit_effect_present_in_main``
    / ``describe_commit_effect_in_main`` (line survival against main HEAD).
    Both answer questions about main's CURRENT state, so both decay by
    construction — including on the evidence-resolution path, where a
    reachability check must never be implemented by diffing a path set.

    The one construction that DOES flip the verdict is a genuine rewind: if
    the commits are no longer in main's history, their patch-ids are genuinely
    absent and the answer is ``not_landed``.  That keeps the invariant
    conditional rather than vacuous.

    **THE ORDERING RULE, and it is NORMATIVE — not defensive.** The arms run
    in exactly this order and may not be reordered::

        git preflight -> degenerate_branch -> no_op_landing -> patch-id
                      -> landed / not_landed

    Both guards describe states in which the patch-id arm would confidently
    ACCEPT, which is why they must precede it rather than merely accompany it:

    - a **no-op landing** really was merged, so every one of its commits is
      patch-id-present in main — and its net contribution is nonetheless
      empty.  ``git cherry`` is answering truthfully; the question it answers
      is just not the one that decides whether anything shipped.
    - a **degenerate branch** is patch-id-contained BY CONSTRUCTION: it is
      parked at an old main commit and contributes no commits of its own, so
      containment holds vacuously.

    Run in the other order, the producer does not merely mis-report — it
    attributes a FOREIGN commit's content to the task and stamps provenance
    on it, with full confidence.  That is strictly worse than any false
    negative here, because a false negative re-dispatches a task while a
    false positive closes one that never delivered.  The ordering is pinned
    mechanically by ``test_branch_work_landed.py``'s ``TestOrderingRule``,
    which asserts what never runs rather than only what the verdict says.

    **``git_error`` IS A FAIL-SOFT DEGRADATION, AND NO CONSUMER MAY COLLAPSE
    IT INTO ``not_landed``.** The two codes answer different questions.
    ``not_landed`` is a claim ABOUT THE TASK — the work is not on main, so
    dispatch it.  ``git_error`` is a claim about the DETECTOR — it could not
    look, and says nothing whatsoever about the task.  A repo lock, a corrupt
    object or an unresolvable ref silently reading as "not landed" re-dispatches
    a task whose work is already on main, and keeps re-dispatching it, because
    re-running the check does not fix whatever broke it.  That is the defect
    this PRD exists to fix, so producing it here would be strictly worse than
    shipping nothing.  A consumer that cannot act on ``git_error`` must
    escalate or retry — never treat it as a negative.

    Every git failure therefore reaches the caller as ``git_error`` with the
    failing operation named in ``probe['git_error_stage']``, which is
    structured facts at failure rather than a bare code:

    - ``resolve_branch_sha`` — the branch ref did not resolve.
    - ``no_op_baseline`` — no fork point could be computed (see
      :func:`_no_op_question`; distinct from "no baseline EXISTS for this
      shape", which is recorded as ``no_op_baseline == 'unavailable'`` and is
      not an error).
    - ``net_diff_is_empty`` — the tri-state primitive returned ``None``.
    - ``patch_id_containment`` — ``git cherry`` itself failed
      (``probe['patch_id_containment'] == 'unreadable'``), the re-probe below
      found an endpoint unresolvable, or the ancestry answer on empty cherry
      output was unreadable (``probe['containment_by_ancestry'] is None``).
    - ``unexpected_exception`` — with ``probe['exception']`` carrying the
      repr and a traceback logged at WARNING.

    **The not-contained re-probe.** The containment classification is
    recorded in ``probe['patch_id_containment']``.  A ``not_contained`` one
    would mean "this task never landed", so it is re-probed instead of
    believed: both endpoints were resolved before the call, so if either fails
    to re-resolve afterwards the repo changed under the call.  Which branch was
    taken is recorded in ``probe['containment_recheck']`` (``'healthy'`` /
    ``'unhealthy'``) and ``probe['containment_unresolvable']``, so a reader can
    see a genuine negative distinguished from an unreadable repo without
    re-running git.

    Two legs remain fail-soft rather than fail-closed, recorded here so the
    residue is known rather than discovered: :func:`branch_is_degenerate`
    returns a plain ``bool`` and so cannot report its own git failures (a
    failure there reads as "not degenerate" and the later arms decide), and
    the evidence-resolution tiers degrade to ``no_attribution`` rather than
    ``git_error`` — a refusal that escalates for a human rather than one that
    re-dispatches, with ``probe['evidence_source']`` (an :class:`EvidenceSource`)
    naming which tier declined.

    It NEVER RAISES.  Whatever happens, a verdict comes back — it never
    accepts on doubt and never propagates.

    Pure and read-only, exactly as :func:`validate_landing_evidence` is: it
    never stamps a task done, never escalates and never mutates git or task
    state.  The caller owns the action.

    Args:
        git_ops: A ``GitOps`` instance, or a stand-in exposing every
            ``GitOps`` method this function and its helpers call.  A missing
            one does not raise: it surfaces as ``git_error`` at stage
            ``unexpected_exception``.
        task_id: Bare task id (no ``task/`` prefix).
        branch: The task's branch name (e.g. ``f'task/{task_id}'``).
        branch_tip_sha: An already-resolved tip for *branch*, or ``None`` to
            resolve it here.  REQUIRED-BY-KEYWORD rather than defaulted, so a
            caller must state which it means: a caller that already anchored
            other checks on a tip it observed must pass that SAME tip, or a
            concurrent warm-lane reseed between the two reads would anchor
            this verdict on a tip that is no longer current (the hazard
            :func:`branch_is_degenerate` documents from the task 3103 review).
        metadata: The task's metadata dict.  A documented WIDENING of the
            Contract's sketched signature — boundary row B6 needs
            ``branch_base_sha``, which the sketched four-argument form cannot
            supply.  Consumed by the degenerate-branch guard.
        pattern_template: The citation tier's pattern, with the same meaning
            as :func:`validate_landing_evidence`'s.  ``None`` means
            ``DEFAULT_COMMIT_CITATION_PATTERN``; ``''`` is the project's
            opt-out, so the citation tier answers None and attribution falls
            to the patch-id twin.  A consumer holding an OrchestratorConfig
            passes ``config.git.commit_citation_pattern``.  REQUIRED-BY-KEYWORD
            for the same reason as *branch_tip_sha*: a default would silently
            apply the default pattern for a caller that forgot the project's.
        escalation_queue: The queue the ``git_error`` storm-escape L1 is filed
            on (see :func:`file_landing_git_error_storm_escalation`).
            ``None`` means "no queue available", which is a SUPPORTED shape
            and not a degraded one — every verdict this function returns is
            correct without one; a missing queue costs the storm alarm and
            nothing else.
        recovery_emission: The live ``config.recovery_emission`` submodel,
            supplying the storm gate's rate and kill switch.  Pass the
            OrchestratorConfig's own submodel (a reference, not a copy) so the
            green-tier hot-reload of those leaves takes effect without a
            restart.  ``None`` falls back to the shipped defaults, which is
            what the bare-harness construction sites want.

    Returns:
        A :class:`LandingVerdict` with ``method`` set to
        :attr:`LandingMethod.patch_id`.
    """
    upstream = _main_ref(git_ops)
    probe = _new_probe(
        task_id=task_id, branch=branch, branch_tip_sha=branch_tip_sha,
        method=LandingMethod.patch_id, upstream_ref=upstream,
    )

    def _reject(reason: LandingReason) -> LandingVerdict:
        return _reject_verdict(
            reason, probe=probe, method=LandingMethod.patch_id,
            escalation_queue=escalation_queue, recovery_emission=recovery_emission,
        )

    def _accept(evidence_sha: str) -> LandingVerdict:
        return _accept_verdict(
            evidence_sha, reason=LandingReason.landed, probe=probe,
            method=LandingMethod.patch_id,
            escalation_queue=escalation_queue, recovery_emission=recovery_emission,
        )

    try:
        head = branch_tip_sha
        if head is None:
            head = await git_ops.resolve_branch_sha(branch)
            probe['branch_tip_sha'] = head
        if head is None:
            # An unresolvable ref is a broken DETECTOR, not an unlanded task.
            probe['git_error_stage'] = 'resolve_branch_sha'
            return _reject(LandingReason.git_error)

        # GUARD 1 — degenerate branch.  Passing the ALREADY-RESOLVED tip is
        # mandatory, not an optimisation: re-reading the ref would let a
        # concurrent warm-lane reseed land between the two reads, so the verdict
        # could be anchored on a tip that is no longer the one the later arms
        # judge (task 3103 review; see branch_is_degenerate's own docstring).
        degenerate = await branch_is_degenerate(
            git_ops, branch, metadata or {}, branch_tip_sha=head,
        )
        probe['degenerate'] = degenerate
        if degenerate:
            return _reject(LandingReason.degenerate_branch)

        # GUARD 2 — no-op landing.  The BASELINE comes from a ladder rather than
        # from `upstream` directly (see _no_op_question): once the branch has
        # merged, merge-base(upstream, head) IS head, so asking the question
        # against `upstream` reports every landed branch as a no-op.
        question = await _no_op_question(git_ops, upstream, head, metadata, probe)
        if question.indeterminate:
            probe['git_error_stage'] = 'no_op_baseline'
            return _reject(LandingReason.git_error)
        if question.left is not None and question.right is not None:
            no_op = await _no_op_rejection(git_ops, question.left, question.right, probe)
            if no_op is not None:
                return _reject(no_op)

        rejection = await _containment_rejection(git_ops, head, upstream, probe)
        if rejection is not None:
            return _reject(rejection)

        evidence_sha = await _resolve_main_reachable_evidence(
            git_ops, task_id, head, probe, pattern_template=pattern_template,
        )
        if evidence_sha is None:
            return _reject(LandingReason.no_attribution)
        return _accept(evidence_sha)
    except Exception as exc:
        # CONTAINED but not SWALLOWED, the same discipline as
        # _record_effect_divergence and _delivered_checks_differential above.
        # Every caller is a RECOVERY path — a stranded-task sweep, a dispatch
        # gate, a merge-status query — so an exception escaping here does not
        # fail one check, it stops every OTHER task in the same sweep from
        # being recovered.  The repr goes into the probe (structured facts for
        # the escalation body) and a traceback goes to the log, so a contained
        # failure is never mistakable for a clean negative.
        logger.warning(
            'branch_work_landed: unexpected failure for task %s on %s; '
            'returning git_error rather than a claim about the task',
            task_id, branch, exc_info=True,
        )
        probe['git_error_stage'] = 'unexpected_exception'
        probe['exception'] = repr(exc)
        return _reject(LandingReason.git_error)


def _delivered_checks_state(
    delivered_checks: list[dict[str, Any]] | None,
) -> str:
    """The supply state of *delivered_checks*, recorded in every probe.

    Wiring is a property of the CALL SITE, not of the outcome, so an accepted
    verdict must show it too — otherwise the only way to learn a site is
    unwired is to wait for it to reject.  ``None`` (not supplied) and ``[]``
    (supplied, nothing declared) are deliberately distinct states.
    """
    if delivered_checks is None:
        return 'unwired'
    return 'evaluated' if delivered_checks else 'none_declared'


def _checks_enabled_leaf(
    delivered_checks: list[dict[str, Any]] | None, checks_enabled: bool | None,
) -> bool:
    """The kill switch for *delivered_checks*; supplied checks require the leaf.

    A call site that supplies checks, even ``[]``, must state the project's
    ``delivered_checks.enabled``: no default can stand in for it, because
    ``True`` arms the rescue with the feature switched off and ``False``
    renders "disabled" while it is on.  An unwired site (``None``) never
    reaches the differential, so its leaf is never consulted.
    """
    if checks_enabled is None and delivered_checks is not None:
        raise TypeError(
            'validate_landing_evidence: supplied delivered_checks (state '
            f'{_delivered_checks_state(delivered_checks)!r}) require checks_enabled, '
            "the project's delivered_checks.enabled leaf; pass "
            'checks_enabled=<OrchestratorConfig>.delivered_checks.enabled'
        )
    return bool(checks_enabled)


async def _candidate_effect_verdict(
    git_ops: GitOps,
    candidate_sha: str,
    delivered_checks: list[dict[str, Any]] | None,
    probe: dict[str, Any],
    *,
    method: LandingMethod,
    checks_enabled: bool,
) -> LandingVerdict:
    """The FIX 1' effect-present guard on an ALREADY-ATTRIBUTED sha.

    :func:`validate_landing_evidence` CANDIDATE mode's final step, and only
    that mode's: :func:`validate_reported_landing` ends in
    :func:`_patch_id_commit_verdict` instead (task 11477).  Accepts under the
    legacy ``ok`` spelling on survival; on a survival reject it records the
    divergence diagnostics and tries the delivered-checks differential, which
    lives INSIDE the reject branch on purpose: it can only ever rescue a
    rejection, never produce one (task 3116).
    """
    probe['citation'] = candidate_sha
    probe['effect_check_sha'] = candidate_sha
    if await git_ops.commit_effect_present_in_main(candidate_sha):
        return _accept_verdict(
            candidate_sha, reason=LandingReason.ok, probe=probe, method=method,
        )
    await _record_effect_divergence(git_ops, candidate_sha, probe)
    if delivered_checks and await _delivered_checks_differential(
        git_ops, candidate_sha, delivered_checks, probe, enabled=checks_enabled,
    ):
        return _accept_verdict(
            candidate_sha, reason=LandingReason.ok, probe=probe, method=method,
        )
    return _reject_verdict(LandingReason.effect_absent, probe=probe, method=method)


async def _patch_id_commit_verdict(
    git_ops: GitOps,
    sha: str,
    probe: dict[str, Any],
    *,
    method: LandingMethod,
) -> LandingVerdict:
    """The patch-id contract's landing check on ONE attributed commit claimed to be on main.

    :func:`branch_work_landed`'s arms in their normative order, applied to
    *sha* itself rather than to a branch: the no-op guard asks rung 3 of
    :func:`_no_op_question` of the commit (its own change relative to its
    first parent), then containment asks whether it is in main's
    history.  Neither question decays, and neither touches line survival or
    the delivered-checks differential.
    """
    upstream = _main_ref(git_ops)
    probe['effect_check_sha'] = sha
    probe['upstream_ref'] = upstream
    rejection = (
        await _no_op_rejection(git_ops, f'{sha}^1', sha, probe)
        or await _ancestry_containment_rejection(git_ops, sha, upstream, probe)
    )
    if rejection is not None:
        return _reject_verdict(rejection, probe=probe, method=method)
    return _accept_verdict(sha, reason=LandingReason.landed, probe=probe, method=method)


async def _content_equivalence_anchor(
    git_ops: GitOps, branch_tip_sha: str | None, probe: dict[str, Any],
) -> str | None:
    """An uncited tip's main-reachable anchor when its content is on main, else None.

    UPGRADE-ONLY: every exit records ``probe['content_fallback']``, and any
    failure reproduces the pre-task ``no_citation`` verdict.  It is passed the
    TIP SHA, not the branch name, so the content check and the anchor judge one
    tip (task 3103).  The anchor is always a main-reachable patch-id twin,
    never main HEAD or the tip (task 2678).  Inert for an ancestor-of-main tip,
    since ``branch_content_in_main`` is False when merge-base == tip.  Because
    it DECAYS, only :func:`validate_landing_evidence` uses it, never
    :func:`branch_work_landed`, whose non-decay invariant forbids
    ``branch_content_in_main``.
    """
    if branch_tip_sha is None:
        probe['content_fallback'] = 'no_branch_tip'
        return None
    try:
        if not await git_ops.branch_content_in_main(branch_tip_sha):
            probe['content_fallback'] = 'not_content_equivalent'
            return None
        anchor = await _patch_id_equivalent_on_main(git_ops, branch_tip_sha, probe)
    except Exception as exc:
        probe['content_fallback'] = 'error'
        probe['content_fallback_error'] = repr(exc)
        logger.warning(
            'content-equivalence fallback failed for task %s at tip %s; '
            'the verdict stays no_citation',
            probe['task_id'], branch_tip_sha, exc_info=True,
        )
        return None
    if not is_valid_sha_40(anchor):
        probe['content_fallback'] = 'unanchored'
        return None
    probe['content_fallback'] = 'attributed'
    return anchor


async def _citation_miss_verdict(
    git_ops: GitOps, branch_tip_sha: str | None, probe: dict[str, Any],
) -> LandingVerdict:
    """DISCOVERY's citation-miss arm: the content-equivalence fallback, else ``no_citation``.

    The accept runs no effect-present check: byte-identity of every touched
    path at main HEAD subsumes the twin's line survival.
    """
    anchor = await _content_equivalence_anchor(git_ops, branch_tip_sha, probe)
    if anchor is None:
        return _reject_verdict(
            LandingReason.no_citation, probe=probe, method=LandingMethod.citation,
        )
    logger.info(
        'task %s: no citation on main, but tip %s is content-equivalent there; '
        'anchored on its patch-id twin %s',
        probe['task_id'], branch_tip_sha, anchor,
    )
    return _accept_verdict(
        anchor, reason=LandingReason.ok, probe=probe,
        method=LandingMethod.content_equivalence,
    )


async def validate_landing_evidence(
    git_ops: GitOps,
    task_id: str,
    branch: str,
    *,
    branch_tip_sha: str | None,
    candidate_sha: str | None = None,
    pattern_template: str | None = None,
    delivered_checks: list[dict[str, Any]] | None = None,
    checks_enabled: bool | None = None,
    branch_base_sha: str | None = None,
) -> LandingVerdict:
    """Validate already-landed evidence for *task_id* on *branch*.

    See the module docstring for the DISCOVERY (``candidate_sha=None``) vs
    CANDIDATE (``candidate_sha`` given) mode split, and for the
    ONE-PRODUCER-FAMILY shape this function is a MODE of: it sets
    :attr:`LandingMethod.merge_marker` in CANDIDATE mode and, in DISCOVERY
    mode, :attr:`LandingMethod.citation` or, when the citation-miss fallback
    accepts, :attr:`LandingMethod.content_equivalence`, so a consumer can read
    which policy decided without inferring it from the reason code.

    **The reason codes it EMITS are the legacy spellings, deliberately**
    (task 4647).  ``'ok'`` on accept, ``'no_citation'`` on a DISCOVERY miss and
    ``'effect_absent'`` on a survival reject — now as :class:`LandingReason`
    members, which are genuine ``str`` subclasses, so every incumbent
    comparison against a plain string holds and no production call site
    needed an edit.

    ``no_attribution`` is the Contract's RENAME of ``no_citation``.  Both are
    REGISTERED in :class:`LandingReason`, so the vocabulary and its
    operator-facing prose cover both spellings, and no escalation can render
    the literal ``'Unrecognized reason code'`` into an L1 body.  Leaf epsilon
    (task 4648) did not flip this function's emitted value.  It repointed
    the sites in its scope to :func:`branch_work_landed`, which emits the
    Contract's spellings, so the legacy spellings now mark exactly the sites
    that keep the legacy policy
    (``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7).

    Args:
        git_ops: A ``GitOps`` instance (or a duck-typed stand-in exposing
            ``find_task_citation_commit`` / ``is_ancestor`` /
            ``commit_effect_present_in_main``, plus
            ``describe_commit_effect_in_main`` for the effect_absent
            divergence diagnostics — a stand-in lacking that last method
            still decides identically; the failure is recorded in
            ``probe['effect_probe_error']``).  ``branch_content_in_main`` /
            ``merge_base_with_main`` / ``find_equivalent_commit`` /
            ``project_root`` are consulted only on a DISCOVERY citation miss,
            and a stand-in lacking them decides identically, with the failure
            recorded in ``probe['content_fallback_error']``.
        task_id: Bare task id (no ``task/`` prefix).
        branch: The task's branch name (e.g. ``f'task/{task_id}'``), used
            for the FIX 2 lineage guard in DISCOVERY mode. Not consulted in
            CANDIDATE mode (attribution is already established).
        branch_tip_sha: The branch's current tip sha, used as the
            effect-present anchor in DISCOVERY mode when the citation is an
            in-branch work commit. May be ``None`` in CANDIDATE mode (the
            branch may no longer exist).
        candidate_sha: When given, switches to CANDIDATE mode: skip
            discovery/lineage and apply the effect-present guard to this
            sha only.
        pattern_template: Optional override forwarded to
            ``find_task_citation_commit`` (DISCOVERY mode only).
        delivered_checks: The task's ``metadata.delivered_checks`` list,
            enabling the SECOND accept path (task 3116; see
            :func:`_delivered_checks_differential`). THREE-STATE, and the
            states are not interchangeable: ``None`` means NOT SUPPLIED — a
            call site that has not been wired yet — while ``[]`` means
            supplied by a task that declares no checks. Both are recorded in
            ``probe['delivered_checks_state']`` so a permanently-unwired site
            is distinguishable from a task with nothing to check; collapsing
            them would leave the capstone task that makes this parameter
            required with no signal to act on. Consulted ONLY on the
            ``effect_absent`` reject path, so it can upgrade a rejection to an
            acceptance and can NEVER do the reverse (b6: the interface stays
            binary — omitting this parameter reproduces the pre-task behaviour
            exactly).

            STAGING, NAMED SO IT CANNOT GO PERMANENT (amendment pass, review
            finding — task 3116 shipped this with no production caller; an
            unwired site's only live effect is the escalation text "this call
            site is unwired"). The call sites are owned by other tasks:

              task 4496  harness.py x2 (``_already_landed_dispatch_gate``'s
                         marker arm + ``_reconcile_one_stranded``) — WIRED
              task 4497  merge_lane/member_redrive.py x1 (the coalesce
                         re-drive)
              task 4498  escalation/git_authority.py x1
                         (``_evidence_verdict``, the marker arm) — WIRED
              task 4704  workflow.py x1
                         (``TaskWorkflow._discovered_landing_sha``) — WIRED
              task 4500  CAPSTONE — flips this parameter to REQUIRED and
                         keyword-only once all five are wired, so no future
                         caller can inherit the default silently

            Task 4648 took the count from seven to five by moving the
            dispatch gate's two live-branch arms to :func:`branch_work_landed`.
            If ``delivered_checks_state == 'unwired'`` is still appearing in
            escalations after 4500 has landed, that is the bug: one of the
            five sites regressed to the default.
        checks_enabled: The project's ``delivered_checks.enabled`` leaf,
            the kill switch's only source (a real ``GitOps.config`` carries no
            ``delivered_checks``). False disarms the second accept path,
            recorded as ``probe['delivered_checks_outcome'] == 'disabled'``.
            REQUIRED whenever *delivered_checks* is supplied, ``[]``
            included: omitting it then raises TypeError. The capstone (task
            4500/5297) makes it required together with *delivered_checks*.
        branch_base_sha: The task's raw ``metadata.branch_base_sha``,
            validated here and consulted only for a branch-tip anchor
            already on main, as the differential parent leg (see
            :func:`_differential_parent_ref`).

    Returns:
        A :class:`LandingVerdict`.
    """
    enabled = _checks_enabled_leaf(delivered_checks, checks_enabled)
    # THE MODE, made explicit.  The two arms below have always been two
    # policies; until now the only way to tell which one produced a verdict was
    # to know which branch the caller's arguments had taken.  Naming it here
    # makes it readable off the verdict itself.
    method = (
        LandingMethod.merge_marker if candidate_sha is not None
        else LandingMethod.citation
    )
    probe = _new_probe(
        task_id=task_id, branch=branch, branch_tip_sha=branch_tip_sha,
        method=method,
        effect_check_sha=None,
        delivered_checks_state=_delivered_checks_state(delivered_checks),
    )

    def _reject(reason: LandingReason) -> LandingVerdict:
        return _reject_verdict(reason, probe=probe, method=method)

    def _accept(evidence_sha: str) -> LandingVerdict:
        # LEGACY spelling, deliberately: it marks a legacy-policy site.  See
        # this function's docstring.
        return _accept_verdict(
            evidence_sha, reason=LandingReason.ok, probe=probe, method=method,
        )

    if candidate_sha is not None:
        # CANDIDATE mode: attribution is already established by the caller
        # (a merge-marker subject match, or a stranded-sweep ground-truth
        # report) — skip discovery and the FIX 2 lineage guard entirely and
        # apply ONLY the FIX 1' effect-present guard to candidate_sha.
        return await _candidate_effect_verdict(
            git_ops, candidate_sha, delivered_checks, probe, method=method,
            checks_enabled=enabled,
        )

    citation = await git_ops.find_task_citation_commit(
        task_id, pattern_template=pattern_template,
    )
    if citation is None:
        return await _citation_miss_verdict(git_ops, branch_tip_sha, probe)
    probe['citation'] = citation

    # Citation-anchor selection (task 2870, esc-5252-9; formerly the FIX 2
    # bidirectional lineage HARD-REJECT). is_ancestor(citation, branch) still
    # classifies the anchor for the FIX 1' effect-present guard below — True
    # for a WORK commit ON the branch (anchor on the branch tip, which may
    # have advanced past this intermediate commit); False for this branch's
    # OWN no-ff merge commit OR a divergent/realigned branch ref (anchor on
    # the citation itself). A citation unreachable from the branch in BOTH
    # directions is NO LONGER rejected as 'lineage_mismatch': every DISCOVERY
    # caller has already established the branch's content is on main before
    # delegating here (the dispatch-gate ancestry path, the
    # content-equivalence fallback, and the coalesce re-drive), and
    # find_task_citation_commit greps `git log main` so its citation is by
    # construction reachable from main — branch-ref ancestry is NOT the
    # landing authority. A stale/divergent/realigned branch tip that fails
    # both is_ancestor directions is still a genuine landing; hard-rejecting
    # it caused a close<->refile ping-pong (the auto-watcher closes the
    # benign L1, the gate re-opens it) that never self-resolved. The FIX 1'
    # effect-present guard below stays the real gate against a reverted or
    # empty-net-diff (task-1175) landing.
    citation_on_branch = await git_ops.is_ancestor(citation, branch)

    # FIX 1' effect-present guard (task 2500/2675): ancestry alone doesn't
    # mean the effect survives at HEAD — a later commit on main may have
    # REVERTED or rewritten the lines the citation ADDED. Task 3116 part b
    # replaced byte-identity with line-survival here, so ordinary additive
    # later evolution of those same paths no longer reads as a revert.
    # Anchor on the branch
    # TIP for an in-branch work commit (it may be a stale intermediate
    # commit); anchor on the citation itself for a no-ff merge commit (task
    # 2675 made this a REAL check — it diffs each non-first parent's content
    # against current main HEAD, not a no-op; see
    # commit_effect_present_in_main), for a divergent/realigned branch ref
    # (task 2870 — citation_on_branch False, the branch tip is not
    # authoritative), or in the defensive case a DISCOVERY caller omitted
    # branch_tip_sha despite citation_on_branch.
    effect_check_sha = citation
    branch_tip: BranchTipAnchor | None = None
    if citation_on_branch and branch_tip_sha is not None:
        effect_check_sha = branch_tip_sha
        branch_tip = BranchTipAnchor(
            task_id=task_id, branch_base_sha=branch_base_sha,
            pattern_template=pattern_template,
        )
    probe['effect_check_sha'] = effect_check_sha
    if not await git_ops.commit_effect_present_in_main(effect_check_sha):
        await _record_effect_divergence(git_ops, effect_check_sha, probe)
        # SECOND ACCEPT PATH — anchored on the sha the survival check actually
        # ran against, so both modes ask the same question.  Inside the reject
        # branch, so it is structurally upgrade-only (task 3116).  The
        # branch-tip anchor travels with it because it decides what "before
        # this landing" means: a tip's ^1 is the branch's own previous commit,
        # not a pre-branch baseline (see _differential_parent_ref).
        if delivered_checks and await _delivered_checks_differential(
            git_ops, effect_check_sha, delivered_checks, probe,
            branch_tip=branch_tip, enabled=enabled,
        ):
            return _accept(citation)
        return _reject(LandingReason.effect_absent)

    return _accept(citation)


#: ``probe['attribution_basis']`` of a reported commit its review parent's landing merge brought into main.
_REVIEW_PARENT_BASIS = 'review_parent_landing'
#: ``probe['attribution_basis']`` of a reported commit a declared check was made true by.
_DELIVERED_CHECKS_BASIS = 'delivered_checks'


async def _attribute_reported_commit(
    git_ops: GitOps,
    reported_sha: str,
    declared_files: Sequence[str],
    delivered_checks: list[dict[str, Any]],
    probe: dict[str, Any],
    *,
    checks_enabled: bool,
    review_parent_branch: str | None,
) -> LandingReason | None:
    """Corroborate *reported_sha* against the task's OWN declarations.

    Returns ``None`` when attributed, else the reject reason, and records the
    rule that decided in ``probe['attribution_basis']``:

    - ``declared_files`` / ``declared_files_untouched`` — the task declares
      ``metadata.files``, so the commit's own diff (``sha^1..sha``) must touch
      one of them.  Untouched is COUNTER-evidence and rejects even when checks
      are also declared: a check passing at main proves the capability exists
      somewhere, not that THIS commit delivered it.
    - ``delivered_checks`` / ``delivered_checks_unconfirmed`` — no files, so
      a declared check must have been MADE TRUE by this commit: false at its
      parent, true at it and at main (:func:`_delivered_checks_differential`).
      A check merely passing at main would accept any surviving commit.
      Unconfirmed covers both no signal and a disarmed ``checks_enabled``;
      ``probe['delivered_checks_outcome']`` says which.
    - ``nothing_declared`` — nothing to verify the claim against.
    - ``review_parent_landing`` — a review-suggestion follow-up whose
      declarations attribute nothing WITHOUT counter-evidence, and whose
      parent's landing merge brought the commit into main
      (:func:`_attribute_to_review_parent`).
    - ``undetermined`` — git could not answer (``git_error``, never a
      negative).
    """
    if declared_files:
        return await _attribute_by_declared_files(git_ops, reported_sha, declared_files, probe)
    if delivered_checks and await _delivered_checks_differential(
        git_ops, reported_sha, delivered_checks, probe, enabled=checks_enabled,
    ):
        probe['attribution_basis'] = _DELIVERED_CHECKS_BASIS
        return None
    probe['attribution_basis'] = 'delivered_checks_unconfirmed' if delivered_checks else 'nothing_declared'
    if review_parent_branch is None:
        return LandingReason.no_attribution
    return await _attribute_to_review_parent(git_ops, reported_sha, review_parent_branch, probe)


async def _attribute_by_declared_files(
    git_ops: GitOps,
    reported_sha: str,
    declared_files: Sequence[str],
    probe: dict[str, Any],
) -> LandingReason | None:
    """The ``declared_files`` rule of :func:`_attribute_reported_commit`."""
    commit_files, err = await git_ops.get_merge_commit_diff_files(reported_sha)
    if err is not None:
        probe['attribution_basis'] = 'undetermined'
        probe['git_error_stage'] = 'reported_commit_diff'
        probe['exception'] = repr(err)
        return LandingReason.git_error
    touched = sorted(set(declared_files) & set(commit_files))
    probe['reported_commit_files'] = list(commit_files)
    probe['declared_files_touched'] = touched
    if not touched:
        probe['attribution_basis'] = 'declared_files_untouched'
        return LandingReason.no_attribution
    probe['attribution_basis'] = 'declared_files'
    return None


async def _attribute_to_review_parent(
    git_ops: GitOps,
    reported_sha: str,
    review_parent_branch: str,
    probe: dict[str, Any],
) -> LandingReason | None:
    """Attribute *reported_sha* when *review_parent_branch*'s landing merge brought it into main.

    A non-member keeps the declarations' basis and refuses ``no_attribution``
    exactly as before; only "could not ask" changes it, to ``undetermined``.
    """
    try:
        membership = await branch_landing_membership(git_ops, reported_sha, review_parent_branch)
    except GitQueryFailed as err:
        probe['attribution_basis'] = 'undetermined'
        probe['git_error_stage'] = 'review_parent_landing'
        probe['exception'] = repr(err)
        return LandingReason.git_error
    probe['review_parent_landing_merge'] = membership.landing_merge
    if not membership.introduced:
        return LandingReason.no_attribution
    probe['attribution_basis'] = _REVIEW_PARENT_BASIS
    return None


async def validate_reported_landing(
    git_ops: GitOps,
    task_id: str,
    branch: str,
    *,
    reported_sha: str,
    declared_files: Sequence[str],
    delivered_checks: list[dict[str, Any]],
    delivered_checks_enabled: bool,
    review_parent_branch: str | None,
) -> LandingVerdict:
    """Validate an agent-REPORTED landing of *task_id* at *reported_sha*.

    The third mode of the producer family (:attr:`LandingMethod.reported_claim`),
    for a commit an agent names as the task's work — the architect's
    ``already_done`` report.  Neither existing mode fits: DISCOVERY searches
    for a citation rather than judging a named sha, and CANDIDATE assumes the
    caller already attributed it.  Here the report's prose is never
    attribution; the task's own declarations are (see
    :func:`_attribute_reported_commit`).  Once attributed, the commit is
    judged by the patch-id contract (task 11477,
    :func:`_patch_id_commit_verdict`): a non-empty change of its own, still in
    main's history.  That does not decay, so a later rewrite or revert of its
    lines on main never refuses it.

    The caller establishes that *reported_sha* is reachable from main before
    calling, and this producer re-checks that premise itself, by ancestry,
    rather than relying on it.  No added-line survival fallback exists: every
    attribution rule needs ``<sha>^1``, so an attributed commit always has the
    first parent the no-op guard measures from
    (``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7).
    ``probe['citation']`` is the reported sha on every verdict, so a filed L1
    carries it as ``citation_sha`` and an identical refile is recognisable
    (task 4499).

    Both declaration lists are REQUIRED: a caller that silently passed
    nothing would turn every report into a ``nothing_declared`` refusal.  So
    is *delivered_checks_enabled*, the project's ``delivered_checks.enabled``
    leaf: disarmed, the declared checks do not attribute.  And so
    is *review_parent_branch*: the branch of the task whose review spawned
    this one, None for every other task.
    """
    method = LandingMethod.reported_claim
    probe = _new_probe(
        task_id=task_id, branch=branch, branch_tip_sha=None, method=method,
        effect_check_sha=None,
        delivered_checks_state=_delivered_checks_state(delivered_checks),
        declared_files=sorted(declared_files),
        review_parent_branch=review_parent_branch,
    )
    probe['citation'] = reported_sha
    reject_reason = await _attribute_reported_commit(
        git_ops, reported_sha, declared_files, delivered_checks, probe,
        checks_enabled=delivered_checks_enabled,
        review_parent_branch=review_parent_branch,
    )
    if reject_reason is not None:
        return _reject_verdict(reject_reason, probe=probe, method=method)
    return await _patch_id_commit_verdict(git_ops, reported_sha, probe, method=method)


async def validate_attributed_landing(
    git_ops: GitOps,
    task_id: str,
    branch: str,
    *,
    landing_sha: str,
    branch_tip_sha: str | None,
) -> LandingVerdict:
    """Judge *landing_sha*, a commit the CALLER already attributed to *task_id*.

    The caller's attribution is a merge marker's subject match or the stranded
    sweep's ground-truth sha; the commit is judged by the patch-id contract
    (:func:`_patch_id_commit_verdict`, :attr:`LandingMethod.merge_marker`).
    That does not decay, so it is revert-blind.  Which sites call it:
    ``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md`` §7.
    """
    method = LandingMethod.merge_marker
    probe = _new_probe(
        task_id=task_id, branch=branch, branch_tip_sha=branch_tip_sha, method=method,
        effect_check_sha=None,
    )
    probe['citation'] = landing_sha
    return await _patch_id_commit_verdict(git_ops, landing_sha, probe, method=method)


#: Operator-facing prose for every :class:`LandingReason` member.
#:
#: COMPLETE by contract, machine-checked in
#: test_landing_contract_vocabulary.py by iterating the enum: a member with no
#: entry here makes :func:`format_unattributed_landing_detail` render the
#: literal ``'Unrecognized reason code: ...'`` into the L1 body a human reads.
_REASON_EXPLANATIONS: dict[str, str] = {
    'landed': (
        "The branch's work is present on main by PATCH-ID equivalence and a "
        'main-reachable commit was attributed to this task. Accepted.'
    ),
    'no_op_landing': (
        'A landing marker for this task is on main, but the branch '
        'contributes NO NET CHANGE relative to where it forked — its own '
        'commits cancel out (added then removed, or reverted within the '
        'branch). The merge is genuine; the deliverable is not. Stamping '
        'this done would record a task as delivered when nothing shipped '
        '(the task-1175 shape), so it is rejected on purpose. Check whether '
        'the work was backed out mid-branch or landed on a different branch. '
        'For an agent-reported commit (method reported_claim) the reported '
        "commit's own change relative to its first parent is empty: it "
        "carries none of the task's work, so check whether another commit "
        'did.'
    ),
    'not_landed': (
        "The branch's commits are genuinely absent from main: no commit on "
        'main carries an equivalent patch. This is the ordinary negative — '
        'the task has not landed and should be dispatched normally. For an '
        'agent-reported commit (method reported_claim) the reported commit '
        "is not in main's history, and the task is held, not dispatched."
    ),
    'no_attribution': (
        'No main-reachable commit could be attributed to THIS task. For a '
        'branch check (method patch_id) the work IS on main, but no commit '
        'cites the task and no equivalent commit resolved. For an '
        'agent-reported commit (method reported_claim) nothing the task '
        'declares corroborates the report — it declares neither '
        'metadata.files nor delivered_checks, the commit touches none of its '
        'declared files, or the commit made none of its declared checks '
        'true; see probe.attribution_basis. A review-suggestion follow-up '
        'that declares no files is also attributed a commit its parent '
        "task's own landing merge brought into main; any other commit, "
        "including another task's, is still refused. Either way there "
        'is no sha to anchor provenance on, and this module refuses to '
        'guess: anchoring on the branch tip, on main\'s current tip or on an '
        'uncorroborated report would fabricate provenance, which is the '
        'defect the citation guard exists to prevent. The Contract\'s '
        'rename of the legacy "no_citation".'
    ),
    'degenerate_branch': (
        'The branch never advanced past its recorded branch_base_sha '
        '(#1226): zero commits were ever pushed beyond the creation point. '
        'Such a branch is patch-id-contained in main BY CONSTRUCTION, so '
        'every containment check reads it as a confident landing of a '
        "foreign commit's content. Rejected before any attribution runs. "
        'The task has no work to attribute; investigate why the branch is '
        'empty rather than why the check failed.'
    ),
    'git_error': (
        'Git could not answer. This is a FAIL-SOFT DEGRADATION of the '
        'DETECTOR, not a statement about the task: a repo lock, a corrupt '
        'object, an unresolvable ref or an unreadable merge-base all land '
        'here. It must NEVER be read as "not landed" — a git failure '
        'silently reading as unlanded re-dispatches an already-landed task '
        'on every tick forever, which is the defect this machinery exists '
        'to fix rather than an instance of it. See probe.git_error_stage '
        'for which operation failed. If this code repeats, the detector is '
        'broken; fix the repo or the ref, do not re-dispatch the task.'
    ),
    'ok': (
        'The evidence is attributable and its effect is present at main '
        'HEAD. Accepted. (The pre-Contract spelling of an accept; '
        ':attr:`LandingReason.landed` is the Contract\'s.)'
    ),
    'no_citation': (
        'No commit on main cites this task (find_task_citation_commit found '
        'nothing) AND the content-equivalence fallback did not attribute it '
        '— there is no positive evidence to attribute a landing to. '
        'probe.content_fallback says why the fallback declined '
        '(not_content_equivalent / unanchored / no_branch_tip / error).'
    ),
    'effect_absent': (
        "The evidence commit's own effect did not SURVIVE to current main "
        "HEAD (FIX 1', task 2500/2675, survival semantics from task 3116) "
        '— too few of the lines it added are still present at main. This '
        'is no longer the old byte-identity question ("has anyone touched '
        'these paths since?"), so ordinary additive evolution — a later '
        'task appending to the same file, a co-touched hot file, an '
        'unrelated edit a merge integrated cleanly — does NOT land here. '
        'What does land here is a genuine revert of the deliverable, a '
        'heavy rewrite that replaced most of those lines (a refactor, a '
        'reformat, an extraction), or a revert paired with unrelated '
        'additions in the same files; this check cannot separate those '
        'from one another. Judge the diverged paths below against what '
        "this task actually delivered: if the task's deliverable is still "
        'recognisably present at main, this is a rewrite reading as a '
        'revert rather than a real one.'
    ),
}


#: Operator-facing prose for every :class:`LandingMethod` member — WHICH
#: attribution path decided.  Complete by contract, machine-checked the same
#: way :data:`_REASON_EXPLANATIONS` is.
_METHOD_EXPLANATIONS: dict[str, str] = {
    'patch_id': (
        'Attributed by patch-id equivalence (`git cherry`): every commit the '
        'branch contributes is already present in main as an equivalent '
        'patch. This is the NON-DECAYING path — later commits touching the '
        'same paths cannot make an equivalent patch stop existing in '
        "main's history."
    ),
    'merge_marker': (
        'Attribution was established by the CALLER (a merge-marker subject '
        'match or a stranded-sweep ground-truth report) — '
        'validate_attributed_landing. The commit was then given a no-op guard '
        'on its own change (relative to its first parent) and a containment '
        "check on main's history. Both are NON-DECAYING: later commits "
        'rewriting or reverting its lines do not refuse it.'
    ),
    'citation': (
        "Attributed by subject-anchored citation discovery over main's "
        'history (find_task_citation_commit) — validate_landing_evidence '
        'DISCOVERY mode. Depends on a commit on main naming the task, so a '
        'rebase landing that dropped the citation is invisible to the '
        'citation search itself; DISCOVERY then tries the content_equivalence '
        'fallback.'
    ),
    'content_equivalence': (
        'No commit on main cites the task, BUT every path the branch touched '
        'is byte-identical on main (branch_content_in_main) — the fallback '
        'validate_landing_evidence DISCOVERY runs on a citation miss. The '
        "evidence is the branch tip's patch-id equivalent on main. A DECAYING "
        'policy, unlike patch_id: byte-identity is judged against main HEAD, '
        'so later edits to those paths stop it holding.'
    ),
    'reported_claim': (
        "An agent REPORTED this commit as the task's work (e.g. the "
        "architect's already_done claim) — validate_reported_landing. The "
        "report's prose is never attribution: the commit was corroborated "
        "against the task's own declarations (its diff must touch a declared "
        'metadata.files entry; with no files declared, the commit must '
        'have made a declared delivered_check true; a review-suggestion '
        'follow-up declaring no files may instead name a commit its parent '
        "task's own landing merge brought into main), then given a no-op "
        'guard on its own change (relative to its first parent) and a '
        "containment check on main's history. Both are NON-DECAYING: later "
        'commits rewriting or reverting its lines do not refuse it.'
    ),
    'unspecified': (
        'No attribution path ran: this verdict was hand-constructed rather '
        'than produced by this module (the shape several gate-wiring tests '
        'build). Not a landing claim.'
    ),
}


#: What happened to the task, for a verdict from the branch-landing modes:
#: their callers leave it pending (or flip it there), so it is redispatched.
_REDISPATCH_DISPOSITION = (
    'The task was NOT marked done. It is left pending (or flipped to '
    'pending by the coalesce re-drive, from merge-deferred), which means '
    'it will be DISPATCHED TO AN AGENT on the next dispatch tick — a '
    'full plan/verify/review cycle, not a cheap idempotent re-check. If '
    'this landing is genuine, that dispatch is pure waste and will '
    'REPEAT every tick, because this condition does not heal on its own. '
    'Investigate why attribution/effect-survival failed (e.g. a heavy '
    'rewrite of the touched paths, a branch-alias landing, a genuine '
    'reverted merge, an unattributed commit, or a missing task-citing '
    'commit); resolve this escalation once confirmed.'
)

#: What happened to the task, for a :attr:`LandingMethod.reported_claim`
#: verdict: the workflow that received the report holds it blocked.
_HELD_BLOCKED_DISPOSITION = (
    'The task was NOT marked done. An agent reported it as already on main '
    'at the cited commit, and the report could not be corroborated, so the '
    'task is held BLOCKED pending this escalation; nothing redispatches it '
    'meanwhile. Verify whether the cited commit carries this task\'s work. '
    'If it does, declare the metadata.files that commit touches (or '
    'delivered_checks that prove the capability) and unblock the task or '
    'mark it done by hand. If it does not, unblock the task so it is '
    'implemented. Resolve this escalation once decided.'
)


class _Disposition(NamedTuple):
    """Which producer a rejected verdict came from, and what became of its task."""

    producer: str
    closing: str


_BRANCH_LANDING_DISPOSITION = _Disposition(
    'validate_landing_evidence', _REDISPATCH_DISPOSITION,
)

#: Keyed on the structured :attr:`LandingVerdict.method`; every method not
#: listed renders :data:`_BRANCH_LANDING_DISPOSITION`.
_DISPOSITION_BY_METHOD: dict[LandingMethod, _Disposition] = {
    LandingMethod.merge_marker: _Disposition(
        'validate_attributed_landing', _REDISPATCH_DISPOSITION,
    ),
    LandingMethod.reported_claim: _Disposition(
        'validate_reported_landing', _HELD_BLOCKED_DISPOSITION,
    ),
}


def format_unattributed_landing_detail(
    task_id: str, branch: str, verdict: LandingVerdict,
) -> tuple[str, str]:
    """Render a rejected :class:`LandingVerdict` as (summary, detail).

    Shared (INV-5) across every escalating call site — the harness
    ``_file_unattributed_landing_escalation`` helper and the merge_queue
    coalesce re-drive escalation — so the human-facing message is
    single-sourced rather than five independently-drifting inline f-strings.

    Args:
        task_id: The task id the escalation is filed for.
        branch: The branch the evidence check ran against.
        verdict: A rejected verdict (``accepted`` False); the reason and
            probe are rendered into the detail text regardless of value,
            but this is intended to be called only on rejection.

    The opening line and the closing disposition are keyed on
    ``verdict.method``: a :attr:`LandingMethod.reported_claim` verdict comes
    from :func:`validate_reported_landing` and its task is held blocked, so the
    redispatch paragraph the branch-landing modes need would be false for it.

    Returns:
        A ``(summary, detail)`` tuple — ``summary`` is a one-line, ``[:200]``-
        safe string suitable for ``Escalation.summary``; ``detail`` is a
        multi-line block for ``Escalation.detail``.
    """
    disposition = _DISPOSITION_BY_METHOD.get(
        verdict.method, _BRANCH_LANDING_DISPOSITION,
    )
    explanation = _REASON_EXPLANATIONS.get(
        verdict.reason, f'Unrecognized reason code: {verdict.reason}',
    )
    divergence_block, summary_fragment = _render_effect_divergence(verdict)
    differential_block = _render_delivered_checks_differential(verdict)
    summary = (
        f'Task {task_id}: landing evidence on branch {branch!r} could not '
        f'be attributed ({verdict.reason}){summary_fragment}'
    )[:200]
    detail = (
        f'{disposition.producer} rejected the landing evidence for task '
        f'{task_id} on branch {branch!r}.\n\n'
        f'reason: {verdict.reason}\n'
        f'{explanation}\n\n'
        f'{divergence_block}'
        f'{differential_block}'
        f'probe: {verdict.probe}\n\n'
        f'{disposition.closing}'
    )
    return summary, detail


def found_on_main_note(note: str, verdict: LandingVerdict) -> str:
    """*note* for a ``found_on_main`` provenance stamp, disclosing a rescue or an attribution.

    Unchanged unless *verdict* was rescued by the delivered-checks
    differential, attributed to the landing of the task whose review spawned
    this one, or attributed by the delivered-checks differential.  The three
    are mutually exclusive by construction: ``attribution_basis`` is
    single-valued, and a reported claim never records ``survival_rejected``.
    A rescued accept must never reach provenance reading as if its effect
    were verified at main HEAD (advisory esc-4887-6).
    """
    note += _review_parent_disclosure(verdict) + _checks_attribution_disclosure(verdict)
    if not verdict.rescued_by_delivered_checks:
        return note
    return (
        f'{note} [accepted by the delivered-checks differential, not by effect '
        f"survival: the evidence commit's added lines do not survive at main "
        f'HEAD; confirmed check(s): {_confirmed_check_names(verdict.probe)}]'
    )


def _confirmed_check_names(probe: dict[str, Any]) -> str:
    return ', '.join(
        str(leg.get('name'))
        for leg in probe.get('delivered_checks_legs') or []
        if leg.get('verdict') == _DIFFERENTIAL_CONFIRMED
    ) or '<unnamed>'


def _review_parent_disclosure(verdict: LandingVerdict) -> str:
    probe = verdict.probe
    if not verdict.accepted or probe.get('attribution_basis') != _REVIEW_PARENT_BASIS:
        return ''
    return (
        f' [attributed to the review that spawned this task: '
        f"{probe['review_parent_branch']}'s landing merge "
        f"{str(probe['review_parent_landing_merge'])[:12]} brought "
        f'{str(verdict.evidence_sha)[:12]} into main]'
    )


def _checks_attribution_disclosure(verdict: LandingVerdict) -> str:
    probe = verdict.probe
    if not verdict.accepted or probe.get('attribution_basis') != _DELIVERED_CHECKS_BASIS:
        return ''
    return (
        f' [attributed by the delivered-checks differential: '
        f'{str(verdict.evidence_sha)[:12]} made check(s) '
        f'{_confirmed_check_names(probe)} true; the landing was judged by the '
        f"patch-id check, a non-empty change in main's history]"
    )


def _survival_lines(probe: dict[str, Any]) -> list[str]:
    """Render the part-(b) survival MEASUREMENT that decided the verdict.

    Returns [] for a probe that carries no survival keys at all — a legacy
    probe, or one written before this was threaded through — so an older
    caller still renders cleanly rather than printing "None/None".

    This is the block that answers "why was this rejected?".  The diverged
    paths above it are a demoted diagnostic; these numbers are the decision.
    The denominator is printed with the ratio on purpose: 2/3 lines
    surviving and 2000/3000 are the same ratio and warrant very different
    confidence, and a bare "0.67" invites over-trusting a 3-line sample.
    Thresholds are printed beside the values they gate so the reader can see
    WHICH arm failed without reading the source, and so a later retune shows
    up in the escalation instead of silently changing what the number means.
    """
    if 'aggregate_survival' not in probe:
        return []

    lines: list[str] = []
    aggregate = probe.get('aggregate_survival')
    total = probe.get('added_lines_total') or 0
    threshold = probe.get('aggregate_threshold')

    if aggregate is None:
        lines.append(
            'survival: not measured — no touched path contributed any added '
            'lines (all vacuous), or resolution failed before the '
            'measurement stage'
        )
    else:
        survived = round(aggregate * total)
        verdict_word = (
            'BELOW threshold' if threshold is not None and aggregate < threshold
            else 'at or above threshold'
        )
        gate = '' if threshold is None else f', threshold {threshold}'
        lines.append(
            f'survival (aggregate): {aggregate:.4f} — about {survived} of '
            f'{total} added lines still present at main{gate} '
            f'[{verdict_word}]'
        )

    worst_path = probe.get('worst_guarded_path')
    worst = probe.get('worst_guarded_survival')
    if worst_path and worst is not None:
        per_file = probe.get('per_file_threshold')
        floor = probe.get('per_file_min_added_lines')
        gate = '' if per_file is None else f', threshold {per_file}'
        scope = '' if floor is None else f' (guard applies at >= {floor} added lines)'
        state = (
            'BELOW threshold' if per_file is not None and worst < per_file
            else 'at or above threshold'
        )
        lines.append(
            f'worst guarded file: {worst_path} at {worst:.4f}{gate} '
            f'[{state}]{scope}'
        )

    vacuous = probe.get('vacuous_paths')
    if vacuous:
        lines.append(
            'vacuous paths (zero added lines — decided by deletion/rename/'
            'blob comparison, not by line survival):'
        )
        lines.extend(f'  - {path}' for path in vacuous)
    return lines


def _render_effect_divergence(
    verdict: LandingVerdict,
) -> tuple[str, str]:
    """Render the effect_absent divergence diagnostics (task 3116).

    Returns a ``(detail_block, summary_fragment)`` pair; both are empty
    strings for any reason other than ``'effect_absent'`` and for a legacy
    ``probe={}`` that predates the diagnostics, so a caller constructing
    either still renders cleanly.

    The labelled block is the point: the raw ``probe: {...}`` dict repr
    already contained the paths, but nothing pointed a reader at them.
    Naming them under a header is the one line that resolves the
    "is this a revert or just skew?" question the reason prose now poses.

    The paths are followed by :func:`_survival_lines`, the part-(b)
    MEASUREMENT that actually decided the verdict.  Order is deliberate and
    the header says so: paths first because they are the most legible line
    in the escalation, but explicitly labelled a diagnostic, because since
    the survival semantics they no longer decide anything.  Printing them
    alone would show the reader everything except the basis of the
    rejection.
    """
    if verdict.reason != 'effect_absent':
        return '', ''
    probe = verdict.probe
    if 'diverged_paths' not in probe:
        return '', ''

    paths = probe['diverged_paths']
    if paths is None:
        error = probe.get('effect_probe_error', '<no detail recorded>')
        return (
            f'diverged paths could not be determined: {error}\n\n'
        ), ''

    if not paths:
        failure = probe.get('effect_failure')
        if failure:
            # Still emit the survival block: on a structural failure it says
            # "not measured", which is the fact the reader needs — silence
            # here would read as "measured and fine".
            tail = _survival_lines(probe)
            suffix = ('\n' + '\n'.join(tail)) if tail else ''
            return (
                'no path divergence recorded — the effect check failed '
                f'structurally: {failure}{suffix}\n\n'
            ), ''
        # The decision said absent but the re-probe says present: main HEAD
        # advanced between the two calls.  Render the race rather than let
        # the escalation silently contradict itself.
        return (
            'no path divergence recorded — the re-probe found the effect '
            'present; main HEAD may have advanced between the decision and '
            'this probe.\n\n'
        ), ''

    lines = [
        'diverged paths (touched by the evidence commit, no longer '
        'matching main HEAD — a DIAGNOSTIC; since the survival semantics '
        'these do not decide the verdict):',
    ]
    lines.extend(f'  - {path}' for path in paths)
    anchor = probe.get('effect_anchor_sha')
    if anchor:
        lines.append(f'effect anchor: {anchor}')
    failure = probe.get('effect_failure')
    if failure:
        lines.append(f'effect failure: {failure}')
    lines.extend(_survival_lines(probe))
    block = '\n'.join(lines) + '\n\n'

    fragment = f'; diverged: {paths[0]}'
    if len(paths) > 1:
        fragment += f' +{len(paths) - 1} more'
    return block, fragment


def _differential_baseline_lines(probe: dict[str, Any]) -> list[str]:
    """The differential block's parent-leg line, naming the
    :class:`DifferentialBaseline` rung that chose it; none for a probe that
    recorded no parent leg.

    An ``unavailable`` baseline gets its own sentence because it ran no
    check: without one, its block would read like a run whose every check
    found no signal.
    """
    baseline = probe.get('delivered_checks_baseline')
    if baseline == DifferentialBaseline.unavailable:
        return [
            '  no pre-landing baseline (unavailable): the branch tip is a merge '
            'commit already on main with no trusted branch_base_sha, so no '
            'check was run'
        ]
    parent_ref = probe.get('delivered_checks_parent_ref')
    if not parent_ref:
        return []
    return [f'  pre-landing baseline (the parent leg): {parent_ref} ({baseline})']


def _what_declaring_a_check_would_change(verdict: LandingVerdict) -> str:
    """The ``none_declared`` block's closing sentence, true for *verdict*'s producer and reason.

    A declared check rescues a survival reject and attributes a reported
    commit.  It cannot overturn a reported commit's empty change or its
    absence from main, which the patch-id check judges after attribution.
    """
    if (
        verdict.method == LandingMethod.reported_claim
        and verdict.reason != LandingReason.no_attribution
    ):
        return (
            'Declaring one would not change this verdict: a declared check '
            'only attributes a reported commit, and this one was refused '
            'after attribution, by the patch-id check.'
        )
    return 'Declaring one would give this landing a second, independent way to be accepted.'


def _render_delivered_checks_differential(
    verdict: LandingVerdict,
) -> str:
    """Render the delivered-checks differential outcome (task 3116 part b).

    Returns a detail block, or ``''`` for a legacy ``probe`` predating the
    key so a caller constructing one still renders cleanly.

    The UNWIRED state is named EXPLICITLY, and separately from
    ``none_declared``.  Omitting it would hide precisely the degradation this
    second accept path introduces: a call site nobody wired reads, in an
    escalation, exactly like a task that declares nothing to check — and the
    two are fixed by different people.  An unwired site is an orchestrator
    gap; a task with no checks is a task-authoring gap.
    """
    state = verdict.probe.get('delivered_checks_state')
    if state is None:
        return ''
    if state == 'unwired':
        return (
            'delivered-checks differential: NOT RUN — this call site is '
            'unwired (it passes no delivered_checks), so the second accept '
            'path could not be attempted. If this landing is genuine, wiring '
            "the site is what would let the task's own declared capability "
            'checks confirm it.\n\n'
        )
    if state == 'none_declared':
        return (
            'delivered-checks differential: NOT RUN — this task declares '
            'no delivered_checks, so there is no capability to confirm it '
            f'delivered. {_what_declaring_a_check_would_change(verdict)}\n\n'
        )

    outcome = verdict.probe.get('delivered_checks_outcome')
    if outcome is None:
        # Checks were supplied but the differential never ran: no survival
        # rejection existed for it to rescue.
        return (
            'delivered-checks differential: not consulted (no survival '
            'rejection for it to rescue).\n\n'
        )
    if outcome == DifferentialOutcome.disabled:
        return (
            'delivered-checks differential: NOT RUN — delivered_checks.enabled '
            'is false in this project config, so the task\'s declared checks '
            'were not run and could not confirm this landing (the same kill '
            'switch the mark-done delivered-check gate honours).\n\n'
        )
    lines = [f'delivered-checks differential: {outcome}']
    lines.extend(_differential_baseline_lines(verdict.probe))
    for leg in verdict.probe.get('delivered_checks_legs') or []:
        name = leg.get('name')
        if 'parent' not in leg:
            lines.append(f'  - {name}: {leg.get("verdict")}')
            continue
        lines.append(
            f'  - {name}: parent={leg.get("parent")} '
            f'citation={leg.get("citation")} main={leg.get("main")} '
            f'-> {leg.get("verdict")}'
        )
    error = verdict.probe.get('delivered_checks_error')
    if error:
        lines.append(f'  differential error: {error}')
    lines.append(
        '  (a check must FAIL at the parent and PASS at both the citation '
        'and main to confirm — a static pass at main proves nothing)'
    )
    return '\n'.join(lines) + '\n\n'


def file_unattributed_landing_escalation(
    escalation_queue: EscalationQueue | None,
    task_id: str,
    branch: str,
    verdict: LandingVerdict,
    *,
    agent_role: str,
    filing_claimant_run_id: str | None = None,
) -> None:
    """Best-effort, dedup-guarded L1 escalation for unattributable landing
    evidence (task 2678, INV-5; extracted in the amendment pass — review
    finding: ``Harness._file_unattributed_landing_escalation`` and
    ``SpeculativeMergeWorker._file_unattributed_landing_escalation`` were a
    near-verbatim copy of this filing boilerplate, differing only in
    ``agent_role``).

    Called by every site that found a positive landing signal but no
    attributable one: a merge marker or an on-main coalesce member whose
    :func:`validate_landing_evidence` verdict came back rejected (an
    unattributed or effect-absent landing), or the dispatch gate's
    off-main-tip arm, whose :func:`branch_work_landed` verdict is
    ``no_attribution`` (the branch's commits are patch-id present on main,
    but nothing attributes them).  Neither may be silently stamped done (the
    task-1175 clobber this task closes).
    Escalate-instead-of-stamp is deliberately non-status-blocking: the
    caller leaves the task/member row pending (or flips it to pending) and
    it is re-evaluated next tick. The caller's open-L1 veto stops it re-filing,
    but for a pending task that veto means "dispatch normally", so nothing
    holds the task back from an agent — no status transition happens here.
    (The workflow's reported-claim caller,
    ``TaskWorkflow._handle_already_done_report``, is the exception: it holds
    its task blocked itself, after filing.)

    Best-effort (a no-op when *escalation_queue* is None, e.g. bare-harness
    or bare-worker unit tests) and deduped via ``has_open_l1`` so repeated
    ticks re-observing the same unattributable evidence don't stack
    duplicate L1s — one open escalation per task PER CATEGORY at a time.

    **The category scoping is load-bearing** (task 3116). This call used to
    pass a bare ``task_id``, and ``category=None`` matches ANY open L1 on the
    task — a two-way blindfold in which an unrelated pending escalation (a
    ``task_failure``, say) silently suppressed a ``provenance_unattributed``
    filing, so a provenance defect hid behind an escalation that had nothing
    to do with it. Observed live on task 4105. The narrower dedup
    deliberately accepts slightly higher L1 volume — a task can now hold one
    open L1 per category rather than one overall — in exchange for not hiding
    provenance defects behind unrelated escalations. Do not widen it back.

    **The filed record carries its evidence identity** (task 4499). The
    rejected verdict's ``probe['citation']`` — the commit whose landing could
    not be attributed — is stamped onto the record as ``citation_sha``, so
    that after the auto-watcher resolves it the ARCHIVED resolution still
    answers "which evidence was this?". That read-after-resolve is what makes
    an identical refile recognisable. ``.get`` rather than ``[...]``: this is
    a best-effort helper and a caller passing a hand-built probe without the
    key must degrade to ``None`` (no identity, never suppressed) rather than
    raise. ``probe['citation']`` is populated in BOTH validation modes
    (CANDIDATE = the candidate sha; DISCOVERY = the discovered citation) and
    stays ``None`` for a ``no_citation`` reject, which returns before the
    citation is ever assigned — so that arm carries no identity by
    construction.  Neither does :func:`branch_work_landed`'s
    ``no_attribution``, so after its L1 is resolved the gate's next tick
    refiles it (follow-up ticket tkt_0RX5SZAFHBEV57JWSVYJR86F95).

    **The CITATION is the identity, deliberately NOT the effect-check anchor**
    (task 4499, amendment pass — recorded here so the next reader does not have
    to re-derive it). The two are the same sha in CANDIDATE mode, but they
    diverge in DISCOVERY mode: when the citation is an in-branch work commit
    ``validate_landing_evidence`` anchors the survival check on
    ``branch_tip_sha`` instead, and it is that ``probe['effect_check_sha']``,
    not the citation, whose survival was actually measured. Stamping the anchor
    would look like the more precise identity and is the WRONG choice here,
    because the two shas have opposite stability: the citation is the newest
    main commit whose SUBJECT cites the task and moves only when the task lands
    again, while the branch tip moves on every commit added to the branch.
    Keying suppression on a moving anchor would re-open the ping-pong on each
    tip advance — the exact storm this guard exists to close — so the frozen
    design decision is that the sha, not the probe diagnostics, is the identity.

    The accepted residue: a second incarnation under the same task id that
    re-lands from a re-created branch is measured against a different anchor,
    yet suppressed against the earlier adjudication if it still resolves to the
    same citation commit. That is bounded rather than open-ended —
    ``find_task_citation_commit`` returns the MOST RECENT subject-citing commit
    on main, so any re-landing that itself cites the task shifts the citation
    and lifts the suppression automatically. The window is a re-landing that
    adds no new subject-citing commit, and the trade is taken knowingly: the
    alternative fails toward a permanent storm rather than a narrow one.
    ``test_same_citation_under_a_different_effect_anchor_is_still_suppressed``
    pins this as intended behaviour, not an oversight.

    **An identical refile is auto-dismissed** (task 4499). ``has_open_l1``
    above cannot close the close-then-refile ping-pong, and never could: it
    reads PENDING records, so it goes False by design the moment the
    auto-watcher resolves the L1 — and because this reject condition is
    ABSORBING (main only moves forward, so evidence that stopped surviving
    stays gone) the next tick re-observes the identical finding and refiles
    it, forever. The second guard therefore consults
    ``find_terminal_by_citation`` for a RESOLVED or DISMISSED record on this
    task carrying the same ``citation_sha``, and returns without filing when
    one exists. The two guards are complementary — *is a duplicate still
    OPEN?* versus *was this exact evidence already ADJUDICATED?* — and the
    category scoping on the first one is task 3116's, load-bearing, and not
    re-derived here.

    The asymmetry is deliberate and is the safety property: suppression
    applies ONLY against a terminal record with an IDENTICAL citation sha, so
    genuine new evidence always gets through — a different sha, no sha at all
    (a ``no_citation`` reject can never suppress, by the falsy-key
    short-circuit), a different task, or a different category. Suppression is
    the only outcome that LOSES an escalation, so it is the narrowest of the
    two guards by construction.

    For the same reason the suppression lookup **fails open**: it is wrapped in
    its own ``try/except`` (and its attribute ``getattr``-guarded, so an older
    or duck-typed queue stand-in files as before) rather than being allowed to
    reach the outer blanket ``except`` below, which would drop the filing
    entirely. Its failure direction has to be "file, possibly a duplicate", not
    "lose this escalation now" — the policy ``find_dedupe_parent``'s falsy-key
    short-circuit and ``gate_backlog_fingerprint_key``'s documented
    fail-toward-duplicates rule already encode. The counter bump is wrapped
    separately for the mirror-image reason: it is observability, not the
    decision, so its failure must not re-open the storm.

    Note the resulting, deliberate CONTRAST with ``has_open_l1``: a raising
    ``has_open_l1`` still DOES drop the filing (it reaches the outer blanket
    except, as ``test_raising_queue_is_contained`` pins), because ITS failure
    direction is "file a duplicate on the next tick" — recoverable. A raising
    ``find_terminal_by_citation`` is not, so it is handled differently.

    Args:
        escalation_queue: The caller's ``EscalationQueue``, or ``None``.
        task_id: The task (or coalesce member) id the escalation is filed for.
        branch: The branch the evidence check ran against.
        verdict: A rejected :class:`LandingVerdict`.
        agent_role: The filing caller's role, e.g. ``'harness-reconcile'``
            or ``'orchestrator-merge-worker'`` — the only thing that
            distinguishes the two call sites.
        filing_claimant_run_id: The filing workflow incarnation's run id,
            stamped onto the record (task 3550's rule that every workflow
            filing names its incarnation, kept true for a filing routed
            through this shared helper).  ``None`` for the harness and
            merge-worker callers, which file no incarnation.
    """
    if not escalation_queue:
        return
    try:
        if escalation_queue.has_open_l1(
            task_id, category='provenance_unattributed',
        ):
            return
        citation_sha = verdict.probe.get('citation')
        # AUTO-DISMISS an identical refile (task 4499).  Sits AFTER the pending
        # guard above — the two are complementary, not redundant: that one asks
        # "is a duplicate still OPEN?" (pending-only), this one asks "was this
        # exact evidence already ADJUDICATED?" (terminal-only).  It must run
        # BEFORE make_id below, so a suppressed refile burns no sequence number.
        #
        # It FAILS OPEN, in its own try/except rather than the function's outer
        # blanket one below.  Suppression is the ONLY outcome here that LOSES an
        # escalation, so the two failure directions are not symmetric: a guard
        # that errs toward FILING costs a duplicate record someone closes, while
        # one that errs toward SUPPRESSING costs a provenance defect nobody ever
        # sees.  Letting this call reach the outer except would take the second
        # direction — it would drop the filing on the floor.  Same policy as
        # ``find_dedupe_parent``'s falsy-key short-circuit and
        # ``gate_backlog_fingerprint_key``'s fail-toward-duplicates rule.
        #
        # ``getattr`` for the attribute itself so a duck-typed or older queue
        # stand-in that lacks the method files as before rather than raising.
        prior = None
        finder = getattr(escalation_queue, 'find_terminal_by_citation', None)
        if finder is not None:
            try:
                prior = finder(task_id, 'provenance_unattributed', citation_sha)
            except Exception:
                logger.warning(
                    'Suppression lookup failed for task %s (citation %s) — '
                    'filing anyway rather than risk losing the escalation',
                    task_id, citation_sha, exc_info=True,
                )
        if prior is not None:
            # INV-4 storm counter: record the suppression ON the resolution
            # that absorbed it, so the storm is a durable structured fact and
            # not merely the WARNING below (INV-2).  Deliberately
            # UNTHRESHOLDED — escalating at a count would file the very
            # escalation this guard exists to suppress, recreating the
            # close-then-refile storm one level up.
            #
            # Its OWN try/except: a bookkeeping-counter failure must never
            # turn into a re-opened escalation, and must never propagate out
            # of this best-effort helper.  ``getattr`` for the same
            # duck-typed-stand-in reason as the lookup itself.
            absorbed = None
            noter = getattr(escalation_queue, 'note_suppressed_refile', None)
            if noter is not None:
                try:
                    counted = noter(prior.id)
                    absorbed = getattr(counted, 'refiles_suppressed', None)
                except Exception:
                    logger.warning(
                        'Failed to count a suppressed provenance_unattributed '
                        'refile against %s — suppressing anyway',
                        prior.id, exc_info=True,
                    )
            logger.warning(
                'Suppressing provenance_unattributed refile for task %s '
                '(branch %s, citation %s): already adjudicated by %s '
                '(%s by %s); refiles absorbed so far: %s',
                task_id, branch, citation_sha, prior.id, prior.status,
                prior.resolved_by, absorbed if absorbed is not None else 'uncounted',
            )
            return

        summary, detail = format_unattributed_landing_detail(task_id, branch, verdict)
        esc = Escalation(
            id=escalation_queue.make_id(task_id),
            task_id=task_id,
            agent_role=agent_role,
            severity='blocking',
            category='provenance_unattributed',
            summary=summary,
            detail=detail,
            suggested_action='investigate_unattributed_landing_evidence',
            level=1,
            # The evidence identity this filing could not attribute — the
            # identity half of the ``(task_id, category, citation_sha)``
            # triple read back AFTER this record is resolved to suppress an
            # identical refile.  Without the stamp there is nothing to match
            # on and the close-then-refile ping-pong cannot be closed.
            # ``.get``, not ``[...]``: a caller passing a hand-built probe
            # without the key must degrade to None (= never suppress) rather
            # than raise inside this best-effort helper.
            citation_sha=citation_sha,
            filing_claimant_run_id=filing_claimant_run_id,
        )
        escalation_queue.submit(esc)
        logger.warning(
            'Filed provenance_unattributed escalation %s for task %s '
            '(branch %s, reason %s, agent_role %s)',
            esc.id, task_id, branch, verdict.reason, agent_role,
        )
    except Exception:
        logger.warning(
            'Failed to file provenance_unattributed escalation for task %s '
            '(branch %s) — continuing without it',
            task_id, branch, exc_info=True,
        )


def file_landing_git_error_storm_escalation(
    escalation_queue: EscalationQueue | None,
    *,
    tally: LandingTally,
    rate_per_hour: int,
    agent_role: str = _GIT_ERROR_STORM_ROLE,
) -> bool:
    """Best-effort, rate-gated, dedup-guarded L1 for a ``git_error`` STORM.

    The G7 storm escape (task 4647).  ``git_error`` is a FAIL-SOFT
    DEGRADATION: one of them is a transient — a repo lock, a ref that lost a
    race — and says nothing about any task.  A STREAM of them says the
    detector itself is broken, and a broken landing detector is silent by
    construction, because every verdict it produces rejects and a rejecting
    detector is indistinguishable from a repo with nothing landed in it.  This
    is the one thing that makes that silence audible.

    **Strict exceedance.**  The configured rate is quiet; only ``> rate`` in
    the trailing window files.  That keeps the shipped default a ceiling an
    operator can reason about rather than a fence they trip over.

    **Exactly one alarm per storm.**  The dedup is ``has_open_l1`` under
    :data:`LANDING_GIT_ERROR_STORM_CATEGORY`, so re-observing the same storm
    on the next sweep re-files nothing.  One L1 per verdict would BE the storm
    this function exists to report.

    **Category-scoped, never a bare id.**  ``category=None`` matches ANY open
    L1, so an unrelated escalation would silently suppress this filing and a
    broken detector would hide behind whatever else happened to be open — the
    task-4105 two-way blindfold documented at
    :func:`file_unattributed_landing_escalation`.  Do not widen it.

    **Filed against a synthetic sentinel**, never a real task — see
    :data:`LANDING_GIT_ERROR_STORM_SENTINEL` for why filing it against a task
    would deepen the very strand it reports.

    Best-effort in the same sense as its sibling filer: a ``None`` queue is a
    supported shape (bare-harness and bare-worker unit tests construct exactly
    that), and any failure to build or submit the alarm is logged and
    swallowed.  Every verdict the producer returns is correct without it.

    Args:
        escalation_queue: The caller's ``EscalationQueue``, or ``None``.
        tally: The :class:`LandingTally` whose window and counts are reported.
        rate_per_hour: ``recovery_emission.landing_git_error_rate_per_hour``.
        agent_role: The filing role stamped on the alarm.

    Returns:
        True iff an escalation was actually submitted.  Reported rather than
        merely applied so a caller (and a test) can tell "suppressed by the
        dedup" from "below the rate" from "filed".
    """
    observed = tally.git_error_count_in_window()
    if observed <= rate_per_hour:
        return False
    if not escalation_queue:
        return False
    try:
        if escalation_queue.has_open_l1(
            LANDING_GIT_ERROR_STORM_SENTINEL,
            category=LANDING_GIT_ERROR_STORM_CATEGORY,
        ):
            return False

        window_hours = tally.window_secs / 3600.0
        summary = (
            f'Landing detector produced {observed} git_error verdicts in the '
            f'trailing {window_hours:.0f} hour (threshold {rate_per_hour}) — '
            'THE DETECTOR IS BROKEN, not the tasks unlanded'
        )
        detail = (
            f'Observed git_error verdicts: {observed}\n'
            f'Window: the trailing {window_hours:.0f} hour '
            f'({tally.window_secs:.0f}s)\n'
            f'Threshold (strict exceedance): {rate_per_hour} per hour '
            '(recovery_emission.landing_git_error_rate_per_hour)\n'
            f'Cumulative tally by reason: {tally.render()}\n'
            '\n'
            'WHAT THIS IS NOT: these are NOT not_landed verdicts.  '
            'not_landed is a claim ABOUT A TASK — its work is not on main, so '
            'dispatch it.  git_error is a claim about the DETECTOR — it could '
            'not look, and says nothing whatsoever about any task.  Do not '
            'read the rejections above as "these tasks never landed"; that '
            'inference, made by a human or by code, is the exact defect the '
            'landed-not-done-recovery PRD exists to prevent.\n'
            '\n'
            'WHY IT MATTERS: a repo lock, a corrupt object or an unresolvable '
            'ref reading as "not landed" re-dispatches tasks whose work is '
            'already on main, and keeps re-dispatching them, because '
            're-running the check does not fix whatever broke it.  While this '
            'holds, every landing verdict from this detector should be treated '
            'as unknown rather than negative.\n'
            '\n'
            'WHERE TO LOOK: the failing stage is named per verdict in '
            "probe['git_error_stage'] — resolve_branch_sha, no_op_baseline, "
            'net_diff_is_empty, patch_id_containment, reported_commit_diff '
            'or unexpected_exception '
            "(the last also carries probe['exception']).  Grep the "
            "orchestrator log for 'landing tally' to see the per-reason "
            'counts over time.\n'
            '\n'
            f'This alarm is filed against a SYNTHETIC sentinel task id '
            f'({LANDING_GIT_ERROR_STORM_SENTINEL}), never against a real '
            'task: a storm spans every task the sweep touched, and an open L1 '
            'on a real task is read by the recovery predicates as a hold, so '
            'filing it there would deepen the very strand it reports.'
        )
        esc = Escalation(
            id=escalation_queue.make_id(LANDING_GIT_ERROR_STORM_SENTINEL),
            task_id=LANDING_GIT_ERROR_STORM_SENTINEL,
            agent_role=agent_role,
            severity='blocking',
            category=LANDING_GIT_ERROR_STORM_CATEGORY,
            summary=summary,
            detail=detail,
            suggested_action=(
                'Investigate git health in project_root and the task '
                'worktrees (index locks, corrupt objects, unresolvable refs) '
                'before acting on ANY recent landing verdict.  If the storm '
                'is understood and the alarm is the noisy part, retune or '
                'silence it live via the green-tier config leaves '
                'recovery_emission.{landing_git_error_rate_per_hour,'
                'landing_git_error_escalation_enabled} — no fleet restart '
                'needed.'
            ),
            level=1,
        )
        escalation_queue.submit(esc)
    except Exception:
        logger.warning(
            'Failed to file %s escalation for the landing detector '
            '(%d git_error verdicts observed) — continuing without it',
            LANDING_GIT_ERROR_STORM_CATEGORY, observed, exc_info=True,
        )
        return False
    logger.warning(
        'Filed %s escalation %s — %d git_error landing verdicts in the '
        'trailing %.0fs (threshold %d/hour); the DETECTOR is broken, not the '
        'tasks unlanded',
        LANDING_GIT_ERROR_STORM_CATEGORY, esc.id, observed,
        tally.window_secs, rate_per_hour,
    )
    return True
