"""Git worktree and merge operations.

.task/ contamination — now structural, not guard-defended (W11 θ/ι)
===================================================================
The .task/ directory is an ephemeral scratch space for orchestrator agents.
It used to leak onto main via worktree inheritance, `git add -A`, and merge
commits, so this module carried a "belts and braces" scrub layer on top of
it: scrub_task_dir_from_tree(), called from create_worktree(), acquire(),
merge_to_main(), and advance_main()'s retry loop, plus a post-staging
unstage net in commit().

That scrub layer has been removed.  .task/ execution metadata now lives
OUTSIDE the git worktree entirely, at <worktree_base>/.task-meta/<name>
(see TaskArtifacts.meta_root_for()) — so .task/ contamination of the git
tree is structurally impossible rather than merely guarded against:
nothing ever writes task metadata into a path git tracks.

Both migration-window safeguards have since been dropped too (W11 ι):

- _assert_no_task_dir() — the cheap tripwire that hard-asserted a given
  commit SHA carried no .task/ entries before advance_main() — is gone.
  Contamination is structural, so the tripwire had nothing left to catch.
  This removes the last commit-time checkpoint before main; that is an
  intentional defense-in-depth trade-off (not an oversight) now that
  relocation makes contamination structurally impossible rather than
  merely guarded against — see task 2262 (W11 ι) design decisions.
- _ensure_task_gitignore() — which used to write .task/.gitignore so any
  leftover <worktree>/.task/ scratch directory self-ignored under `git add
  -A` / `git status` — is gone too: the orchestrator hot path no longer
  writes task metadata under <worktree>/.task (it lives under .task-meta
  instead, see TaskArtifacts.meta_root_for()), so there was nothing left
  for a nested .gitignore to defend. A few non-hot-path callers still
  construct TaskArtifacts with meta_root=None (e.g. cli.py's eval flow)
  and do write under <worktree>/.task; that residual directory remains
  untracked via this repo's root .gitignore .task/ entry, independently
  of the removed nested one.

No .task-specific guards remain in this module.
"""

import asyncio
import contextlib
import fcntl
import functools
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import Counter
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Concatenate, Literal, NamedTuple, ParamSpec, TypedDict, TypeGuard

from shared.branch_names import bare_queued_branch_id, canonical_queued_branch_name
from shared.git_async import run_git
from shared.merge_subject import (
    MergeSubject,
    format_merge_subject,
    merge_subject_pattern,
    parse_merge_subject,
)
from shared.proc_group import (
    reap_process_groups,
    scan_process_groups_under_path,
    snapshot_process_group,
)
from shared.process_identity import PROC_ROOT
from shared.transcript_archive import archive_before_delete

from orchestrator import branch_stack, rebase_recovery
from orchestrator.artifacts import TaskArtifacts
from orchestrator.branch_stack import (
    PreStackTip,
    RestackOutcome,
    RestackResult,
    RestackTrial,
    RestackTrialOutcome,
    StackBaseLedger,
    StackBaseRead,
    StackRecordState,
    StackTarget,
    TipRestore,
    TipRestoreOutcome,
    UnstackOutcome,
    UnstackResult,
    base_owners,
    foreign_commit_cut,
    rebase_own_delta,
)
from orchestrator.cold_fallback import (
    ColdFallbackReporter,
    ColdFallbackSite,
    ShortfallReason,
    WarmShortfall,
    reporter_or_log_only,
)
from orchestrator.config import (
    TASK_META_DIRNAME,
    GitConfig,
    TranscriptArchiveConfig,
    WarmLaneWrapperScript,
)
from orchestrator.index_lock_liveness import (
    GitProcessScan,
    IndexLockHolderScanner,
    IndexLockVerdict,
    describe_holders,
    diagnose_index_lock,
    scan_index_lock_holders,
)
from orchestrator.lane_attach import (
    HeadRelation,
    branch_tip,
    check_out_branch_over_foreign_head,
    describe_head,
    head_relation,
    restore_branch_tip,
)
from orchestrator.lane_branch_holder import (
    BranchCheckedOutElsewhere,
    BranchHolderAction,
    decide_branch_holder,
)
from orchestrator.lane_lifecycle import (
    ACQUIRE_ROUTE_TRANSITIONS,
    LANE_STATE_DIRNAME,
    POOL_ROOT_SENTINEL,  # noqa: F401  re-export shim (test_pool_storage_guard.py)
    AcquireRoute,
    LaneLifecycle,
    LaneLiveness,
    LaneState,
)
from orchestrator.lane_task_dir import archive_root_for, evict_previous_occupant
from orchestrator.quarantine_provenance import (
    NOT_RELOCATED,
    QuarantineOutcome,
    record_quarantine_provenance,
)
from orchestrator.rebase_drops import RebaseDropLedger, run_rebase_reporting_drops
from orchestrator.recut_ruling import ParkedIncarnation, RecutRuling, RecutRulingViolation
from orchestrator.script_warnings import log_warnings_despite_success
from orchestrator.staged_gitlinks import unstage_new_gitlinks
from orchestrator.teardown import complete_despite_cancellation, path_confirmed_absent
from orchestrator.tree_removal import remove_tree
from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
    lane_lock_holder_pids,
    lane_lock_path,
    read_lock_holder_pgid,
    release_merge_verify_flock,
    remove_lock_holder_pgid,
    write_lock_holder_pgid,
)
from orchestrator.verify_classify import reports_disk_full
from orchestrator.warm_base_promote import (
    PromoteDecision,
    PromotePolicy,
    promote_if_due,
    unpin_built_commit,
)
from orchestrator.warm_lane_gc_summary import log_reclaim_outcome
from orchestrator.warm_lane_pool import WarmLanePool, WarmLanePoolCensus, WarmLanePoolShrink
from orchestrator.worktree_admin_entries import unlock_dangling_locked_entries
from orchestrator.worktree_hooks_arm import arm_worktree_hooks
from orchestrator.worktree_identity import identities_match, read_worktree_title

logger = logging.getLogger(__name__)

# Return type for advance_main — lets callers distinguish transient
# (CAS) failures from permanent ones (not-a-descendant, contamination).
AdvanceResult = Literal[
    'advanced', 'cas_failed', 'not_descendant', 'contaminated',
    'stash_failed', 'wip_overlap', 'pop_conflict',
    'unmerged_state', 'pop_conflict_no_advance',
    'rebased_pending_reverify', 'conflict_markers',
    'park_lock_contended',
]


@dataclass(frozen=True)
class AdvanceOutcome:
    """Value object returned by :meth:`GitOps.advance_main`.

    result: the :data:`AdvanceResult` code — same literal values and retry
        semantics as before; this is BEHAVIOR-PRESERVING, only the carrier
        changed from a bare literal to a field.
    advanced_sha: the SHA actually placed on main (or parked, for
        ``'rebased_pending_reverify'``).  Populated on ``'advanced'``,
        ``'pop_conflict'``, and ``'rebased_pending_reverify'``; ``None`` on
        every other (failure) result.
    rebased_from: the original base SHA the caller expected main to be at
        (``expected_main``), populated only on ``'rebased_pending_reverify'``.
    rebased_onto: the current main SHA the merge commit was rebased onto,
        populated only on ``'rebased_pending_reverify'``.
    """
    result: AdvanceResult
    advanced_sha: str | None = None
    rebased_from: str | None = None
    rebased_onto: str | None = None


PushResult = Literal['pushed', 'noop', 'rejected', 'error']


# Return type for recover_red_main — distinguishes a successful CAS move
# from an atomic abort (another writer beat us to the ref).
RecoverResult = Literal['rewound', 'cas_failed', 'error']


# How GitOps._find_replay matched a replayed commit: the exact patch-id tier,
# or the unique exact-subject fallback.
ReplayMatch = Literal['patch-id', 'subject']


class RebasedCitation(TypedDict):
    """GitOps.resolve_rebased_citation's answer: the commit on main a cited SHA landed as."""
    landed: str
    subject: str
    method: ReplayMatch


# Return type for remove_merge_worktree_guarded — the C1 lease-enforced
# removal primitive (PRD merge-worktree-lifecycle-integrity.md, task alpha).
# 'removed'            — uncontended: the flock was free, the path existed,
#                         and `git worktree remove --force` succeeded.
# 'skipped_lease_held' — a LIVE merge-verify holds the tree's flock; removal
#                         is skipped (never deferred/retried — true leaks are
#                         collected later by the merge reaper's age-grace
#                         sweep). A dead/stale holder never produces this
#                         outcome: the kernel auto-releases a crashed
#                         holder's flock, so the non-blocking acquire simply
#                         succeeds and removal proceeds (fail-open).
# 'skipped_persistent' — path resolves to persistent_merge_worktree_path or
#                         persistent_offline_deep_worktree_path; persistent
#                         lanes are never removed regardless of lease.
# 'not_present'        — the flock was acquired but the path no longer
#                         exists.
# 'failed'              — the flock was acquired and the path existed, but
#                         `git worktree remove --force` itself returned
#                         non-zero.
# 'skipped_lock_error' — the lane's `<path>.lock` could not be opened at all
#                         (OSError from acquire_merge_verify_flock's pre-wait
#                         mkdir/os.open: ENOSPC, EACCES, EMFILE, EROFS).
#                         Removal is skipped and the tree is left for the
#                         merge reaper. Deliberately NOT 'failed': 'failed'
#                         means the lease acquire SUCCEEDED and proved no
#                         live holder, which is what licenses
#                         cleanup_merge_worktree's force-rmtree fallback. An
#                         unopenable lock proves nothing about holders (a
#                         live verify can hold the flock on an existing lock
#                         inode while our own open fails), so this outcome
#                         must never reach that fallback.
RemovalOutcome = Literal[
    'removed', 'skipped_lease_held', 'skipped_persistent', 'not_present', 'failed',
    'skipped_lock_error',
]


# Single source of truth for the WIP safety-commit subject prefix produced by
# _inter_iteration_rebase (workflow.py), and the requeue-rebase /
# warm-lane-reclaim paths below (commit() call sites in this module). Any
# code that mints a new "save WIP before X" safety-commit must share this
# prefix so is_wip_safety_commit() (and therefore TaskWorkflow.
# _detect_tip_wip_commits) keeps recognizing it.
WIP_SAFETY_COMMIT_PREFIXES = ('chore: save WIP before ',)


def is_wip_safety_commit(subject: str) -> bool:
    """Return True if ``subject`` is one of the harness's WIP safety-commits.

    These are auto-commits the harness makes to snapshot uncommitted work
    before a rebase/requeue/reclaim operation. They can land a still-pending
    plan step's complete implementation at branch HEAD before mark_step_done
    is called for that step — see TaskWorkflow._detect_tip_wip_commits.
    """
    return subject.strip().startswith(WIP_SAFETY_COMMIT_PREFIXES)


# Single source of truth for the private ref advance_main uses to park
# pre-advance WIP (task 2556).  Exclusively owned by the merge worker —
# never the shared refs/stash stack, which a human or other session in
# project_root can race (incident 13674d3c68: the worker popped/dropped a
# human's stash).  See GitOps._park_wip_on_private_ref and
# _safe_restore_park_with_recovery.
MERGE_PARK_REF = 'refs/dark-factory/merge-park'


# Poll cadence (seconds) for GitOps._await_index_lock_clear's stand-off on a
# FOREIGN <git-dir>/index.lock, and how often that wait re-announces itself.
# Deliberately module constants, not config knobs: the operator-facing budget
# is the single `git.merge_park_lock_grace_seconds` knob — these only control
# how finely that budget is sampled and how chatty a long wait is.
_INDEX_LOCK_POLL_INTERVAL_S = 1.0
_INDEX_LOCK_WARN_INTERVAL_S = 30.0

# Minimum first-observed age (seconds) of an index.lock that a COMPLETE holder
# scan found unowned before it counts as a crashed-git LEFTOVER (tasks 3060 and
# 5229).  It is NOT a bound on how long a pre-commit hook runs (a reify one runs
# 10-60+ minutes): a live holder is decided by the scan, at any age, and this
# floor only covers a holder that just exited or that the scan cannot see.
#
# Both consumers pass it to
# orchestrator/src/orchestrator/index_lock_liveness.py::diagnose_index_lock:
#   * `GitOps._await_index_lock_clear` skips its stand-off only on
#     CRASHED_LEFTOVER, and hands the side channel the very scan it decided on;
#   * `merge_gates._map_advance_failure` (aliasing this as `_STALE_LOCK_FLOOR_S`)
#     offers `rm -f <lock>` only on the same verdict, re-derived from that scan.
# So a skipped wait's reason always carries the stand-off's own verdict.  After
# a full wait the side channel carries a scan taken at the deadline instead.
# Defined HERE because the import direction is merge_gates -> git_ops.
_INDEX_LOCK_STALE_FLOOR_S = 300.0


@dataclass(frozen=True)
class IndexLockStandOff:
    """How `GitOps._await_index_lock_clear`'s stand-off on a foreign index lock ended.

    ``initial_age_s`` is the lock's age at the first probe, before any wait
    (0.0 when no lock was held).  ``holder_scan`` is set exactly when the lock
    was NOT cleared: the scan a skipped wait was decided on, or one taken at a
    full wait's deadline.
    """

    cleared: bool
    waited_s: float
    initial_age_s: float
    holder_scan: GitProcessScan | None

    def __post_init__(self) -> None:
        if (self.holder_scan is None) != self.cleared:
            raise ValueError(
                'an index-lock stand-off carries a holder scan exactly when the lock '
                f'was NOT cleared; got cleared={self.cleared!r}, '
                f'holder_scan={self.holder_scan!r}'
            )


# Bounded attempt budget for `git worktree add`, shared by the three sites
# that RETRY one, via git_ops.py::GitOps._worktree_add_with_retry.
_WORKTREE_ADD_MAX_ATTEMPTS = 3


def _worktree_add_failure_is_retryable(rc: int, out: str, err: str) -> bool:
    """Is a failed ``git worktree add`` worth retrying?

    The shape is deliberately NEGATIVE — retry by default, fail fast only on
    a known non-transient cause — rather than a positive "is this
    contention?" allow-list. The archived transient samples share no token
    (a ``fatal: Invalid path`` on an ADMINISTRATIVE registration dir — the
    add's own, or in 4777 a concurrently-removed sibling's — and a bare
    ``Preparing worktree`` progress line with no cause at all), so an
    allow-list built from either would silently stop retrying the other,
    and stop retrying whatever shape appears next.

    ENOSPC is the counter-case: a full disk does not heal in 1.5s of
    backoff, so retrying there only delays the operator signal.
    """
    return not reports_disk_full(f'{out}\n{err}')


class MergeParkError(Exception):
    """Base class for failures parking pre-advance WIP on MERGE_PARK_REF.

    Raised by :meth:`GitOps._park_wip_on_private_ref` when the ``git stash
    create`` / ``git update-ref`` infra sequence itself fails (not a
    contention condition — see :class:`MergeParkContentionError` and
    :class:`MergeParkLockContentionError` for those).
    ``advance_main`` catches this and returns the existing
    ``AdvanceResult 'stash_failed'`` code (loud CRITICAL log + permanent
    halt to prevent code loss).
    """


class MergeParkLockContentionError(MergeParkError):
    """Raised when the park failed because a FOREIGN git process holds
    project_root's ``<git-dir>/index.lock``.

    Transient, never a queue halt: ``advance_main`` maps this to the
    ``AdvanceResult 'park_lock_contended'`` code, which is DELIBERATELY
    absent from ``merge_queue._HALT_ADVANCE_RESULTS``.  The dominant cause is
    a concurrent ``git commit --only <path>`` in project_root, which holds
    the index lock for the ENTIRE pre-commit hook run — self-clearing, unlike
    the shared-hygiene fault that ``'stash_failed'`` reports.

    Classification MUST be by positive lock-FILE detection, never by stderr
    matching: verified on git 2.43.0, ``git stash create`` under a held
    ``index.lock`` exits **rc=1 with EMPTY stdout AND EMPTY stderr** (while
    ``git status --porcelain`` and ``git diff --name-only`` both still
    succeed with rc=0).  There is simply no stderr text to classify on — which
    is also why the resulting halt escalation used to read
    ``rc=1, stdout='', stderr=''``.  See :meth:`GitOps._index_lock_state`.
    """


class MergeParkContentionError(MergeParkError):
    """Raised when MERGE_PARK_REF already exists at park time.

    The merge worker is serialized, so a stale ref here is either an
    invariant violation or a crash-leftover holding real, unrecovered WIP.
    Never overwritten — :meth:`GitOps._park_wip_on_private_ref` raises this
    instead so the caller can halt loudly rather than silently destroying
    the preserved work.
    """


class TrainMembership(TypedDict, total=False):
    """Train metadata passed from task.metadata.train.

    All keys are optional at the type level; _train_predecessor validates
    presence of required keys at runtime with diagnostic error messages.
    """
    id: str
    order: int
    members: list[str] | None


def _is_train_successor(train: TrainMembership | None) -> TypeGuard[TrainMembership]:
    """Whether *train* places its task after the train's anchor (order > 0),
    so the task's branch stacks on its predecessor's tip rather than main."""
    return train is not None and train.get('order', 0) > 0


def _log_reused_on_old_base(
    worktree_path: Path, train: TrainMembership | None, base: str,
) -> None:
    """Say that a reused worktree continues on its old base *base*.  For a
    train successor that breaks the stacking invariant, so it is an ERROR,
    visible rather than silently shipped on a stale base."""
    if _is_train_successor(train):
        logger.error(
            'Rebase conflict for stacked train member %s (train_id=%r, '
            'order=%s) — continuing on stale base %s; stack integrity is '
            'degraded.',
            worktree_path, train.get('id'), train.get('order'), base[:8],
        )
    else:
        logger.warning(
            'Rebase failed for reused worktree %s — continuing on old base %s',
            worktree_path, base[:8],
        )


@dataclass(frozen=True)
class TrainPredecessor:
    """Resolved predecessor for a train member with order > 0."""
    task_id: str
    branch: str


@dataclass(frozen=True)
class TrainStackResult:
    """Result of stack_train_branches: which members survived and which were ejected.

    survivors: member ids that were successfully rebased into the linear stack
               (or are the anchor, which is the base).  Empty when the
               anchor could not be un-stacked from an earlier unlanded base.
    ejected:   member ids that conflicted during stacking and were dropped;
               their branches are left clean (rebase aborted) so they can
               merge solo.  Holds only the anchor when the anchor could not
               be un-stacked from an earlier unlanded base; that branch is
               left as found (a dirty tree stays dirty).
    pre_stack_tips: one restore point per stacked survivor, so a train that
               does not land can hand it back.  Never the anchor: it is not
               stacked onto anything, and un-stacking it is never undone.
    """
    survivors: list[str]
    ejected: list[str]
    pre_stack_tips: tuple[PreStackTip, ...] = ()


# Default commit-citation pattern for ``find_task_citation_commit``.
#
# Matches dark-factory / reify conventions on main:
#   - Conventional-commit subjects that cite the task id in parens or
#     after a colon: ``impl(50): xyz`` / ``fix(50): xyz`` / ``test(50: ...)``.
#   - Subjects that mention the task branch directly: ``... task/50 ...``
#     anywhere in the subject line.
#   - The ``{merge_subject}`` slot: the landing subject ``merge_to_main``
#     writes, rendered by ``render_citation_pattern`` from
#     ``shared/src/shared/merge_subject.py::merge_subject_pattern`` with the
#     configured ``branch_prefix``/``main_branch`` and anchored to the whole
#     subject line.
#   - Prefix-independent, unanchored paren citations anywhere in the
#     subject (task 2870): ``(50)`` and ``(#50)`` (via ``\(#?{tid}\)``) and
#     ``(task 50)`` (via ``\(task {tid}\)``). These are NOT tied to the
#     ``^(prefix)`` conventional-commit head, so they also rescue
#     otherwise-unmatched subjects such as a ``resolve:``-prefixed commit
#     that cites the task in parens — closing a latent false ``no_citation``
#     that stranded genuinely-landed tasks using one of these forms.
#   - A trailing qualifier after the id in the conventional-scope and
#     ``(task N)`` alternatives (task 4862): ``impl(4369 step-8):``,
#     ``feat(3043/step-16):``, ``fix(N, esc-N-2):``, ``(task 5018 step-3)``,
#     ``(task 3770, step-19)``. The separator is the CLOSED class ``[ ,/]``:
#     a dot would let subtask ``(15.2 …)`` cite parent 15, a hyphen would
#     read ``(2-phase …)`` or a range ``(4369-4370)`` as a citation, and the
#     class plus ``\b`` keeps ``(43690 …)`` from citing 4369. The bare
#     ``({tid})`` arm is deliberately NOT widened: ``(30 s)`` / ``(3 files)``
#     is the task-4705 false-positive class.
#
# ``render_citation_pattern`` fills the ``{tid}`` placeholder with the
# escaped task id; a ``\b`` (word boundary) at each side of the
# conventional-commit / ``task/{tid}`` alternatives blocks substring overlap
# so ``task/3399`` doesn't match a row that cites ``task/339``. The paren
# alternatives instead use the literal ``\(``...``\)`` as an exact numeric
# boundary (no ``\b`` needed): ``(1175)`` never matches tid ``117`` or
# ``11750``. ``#`` and the space in ``(task 50)`` are literals in both
# engines, and ``[ ,/]``, ``[^)]`` and ``?`` are standard in both, so the
# widened pattern stays valid as ERE and as Python ``re``.
#
# Collision assumption (task 2870, esc-5252-9): the unanchored ``(#{tid})``
# and bare ``({tid})`` alternatives assume a parenthesized number in a
# subject on main is ALWAYS a task citation in THIS repo — never a GitHub
# PR number, squash-merge suffix, or trailing issue number. This holds
# because dark-factory's merge worker writes the landing subject of
# ``shared.merge_subject`` (see ``merge_to_main``), not a
# GitHub-style ``(#PR)`` squash suffix, and the repo does not take PR
# merges. The assumption matters because relaxing the FIX-2 bidirectional
# lineage guard (task 2870) left the FIX-1' effect-present check as the SOLE
# attribution gate: a landed but unrelated commit whose subject happened to
# carry ``(1175)`` for a non-task reason WOULD be attributed to task 1175
# (its effect genuinely is on main). That collision is accepted as a
# deliberate tradeoff given the convention above. The widened
# ``(task N <words>)`` arm likewise reads a parenthetical mention of ANOTHER
# task, e.g. ``(task 4211 lock-contention seam)`` in a 4930 commit, as citing
# it: the same accepted collision, tolerable because every landing caller
# pre-establishes the branch's content on main. If this repo ever begins
# emitting ``(#N)``/``(N)`` where N is a non-task number (e.g. a PR id),
# narrow these two alternatives to a citation-prefix-qualified form (or drop
# the bare-number arm) to restore disambiguation.
#
# Subject-only (task 2675 FIX 2): this pattern is written with ``^``
# anchors as if applied to a single SUBJECT line, but git's ``--grep``
# applies ``^``/``$`` per LINE across the whole commit message — a BODY
# line that happens to start with a conventional-commit token, or that is
# a landing subject, or that carries a bare paren citation like
# ``(#50)``, would otherwise false-cite.
# ``find_task_citation_commit`` uses ``--grep`` only as a coarse
# full-message PRE-filter (a sound superset) and then re-applies this
# same pattern string, compiled as a Python ``re`` (no ``re.MULTILINE``,
# so ``^`` anchors to the start of the string), to each candidate's
# SUBJECT ONLY — body-only matches (including via the unanchored paren
# alternatives) are therefore never treated as citations. A caller-supplied
# ``pattern_template`` override must therefore be valid as both a git
# ``--extended-regexp`` (ERE) pattern *and* a Python ``re`` pattern.
DEFAULT_COMMIT_CITATION_PATTERN: str = (
    r'^(merge|impl|amend|fix|test|feat|chore|docs|refactor|style|build)'
    r'(\(\b{tid}\b([):]|[ ,/][^)]*\))|.*\btask/{tid}\b)'
    r'|{merge_subject}'
    r'|\(#?{tid}\)'
    r'|\(task {tid}([ ,/][^)]*)?\)'
)


def render_citation_pattern(template: str, tid: str, *, branch_prefix: str, main_branch: str) -> str:
    """Fill a citation template's ``{tid}`` and ``{merge_subject}`` slots; the merge slot is the anchored whole-line landing subject for the configured naming."""
    return template.format(
        tid=re.escape(tid),
        merge_subject=merge_subject_pattern(
            branch_prefix=branch_prefix, task_id=tid, main_branch=main_branch,
        ),
    )


def task_citation_pattern(
    tid: str, pattern_template: str | None = None, *, branch_prefix: str, main_branch: str,
) -> str | None:
    """*tid*'s citation regex for the configured naming, valid as both git ERE and Python ``re``; None when *pattern_template* is ``''`` (opted out).

    Raises :class:`CitationPatternInvalid` when the template does not render
    for *tid* (a literal brace such as an ERE ``{2}`` quantifier is a format
    field, and a *tid* no branch can name has no merge subject) or renders to
    something Python ``re`` cannot compile.
    """
    template = pattern_template if pattern_template is not None else DEFAULT_COMMIT_CITATION_PATTERN
    if template == '':
        return None
    try:
        pattern = render_citation_pattern(
            template, tid, branch_prefix=branch_prefix, main_branch=main_branch,
        )
        re.compile(pattern)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError, re.error) as exc:
        raise CitationPatternInvalid(template) from exc
    return pattern

# Fixed name for the persistent warm merge-verify worktree (task 1692).
# Lives at <worktree_base>/_merge-verify.  Excluded from prune and
# find_inflight enumeration (see _iter_merge_worktrees).
PERSISTENT_MERGE_WORKTREE_NAME: str = '_merge-verify'

# Bounded-wait timeout (seconds) for GitOps.merge_verify_lease()'s
# acquire_merge_verify_flock() call (task 2315, BUG 1; raised 10s -> 300s in
# task 2828). The lease now RAISES MergeVerifyLeaseContended (deferring the
# dispatch) instead of yielding unprotected on timeout, so this is the window
# a starting verify patiently blocks for the lane lock before it gives up and
# requeues. 300s (5 min) is <0.5% overhead on a 1--2h verify, yet comfortably
# outlasts every SHORT legitimate holder (a reseed/thin/gc/reset — seconds to
# low minutes) so they never force a needless requeue, while a genuinely long
# contender (another 1--2h verify) times out and correctly defers. The acquire
# runs OFF the event loop via asyncio.to_thread (see merge_verify_lease), so a
# minutes-long poll never freezes the orchestrator.
#
# A LOCAL constant rather than importing cli.MERGE_VERIFY_FLOCK_WAIT_SECS:
# cli.py imports GitOps, so a git_ops -> cli import would be architecturally
# backwards. Distinct from cli.py's own env-overridable
# MERGE_VERIFY_FLOCK_WAIT_SECS (the laptop host lane — task 2828 out of scope).
# A plain module constant (no config knob, no env override), monkeypatchable
# in tests via the module global, mirroring the sibling
# _SEED_WARM_LANE_LOCK_WAIT_SECS below.
_MERGE_VERIFY_LEASE_WAIT_SECS: float = 300.0

# Bounded-wait timeout (seconds) for GitOps.task_verify_lease()'s
# acquire_merge_verify_flock() call — the warm-lane consumer-hold (task 3027).
# task_verify_lease holds the SHARED <lane_dir>.lock across a task-lane verify
# so a concurrent reify warm-lane-gc.sh reclaim's per-lane `flock -n` refuses
# (reify task 5354, the paired acquire-time guard), preventing an in-flight
# nextest's test binaries from being reclaimed out from under it (esc-5236-7 /
# esc-5275-10). A SEPARATE constant from _MERGE_VERIFY_LEASE_WAIT_SECS keeps the
# task-lane wait independently tunable. Unlike the merge lease this one fails
# OPEN on timeout (WARNING + proceed unprotected, see task_verify_lease), so
# this window is only how long a task verify patiently waits for a racing
# reseed to finish before proceeding anyway — a modest 300s (5 min) comfortably
# outlasts every SHORT legitimate holder (a reseed/thin/gc — seconds to low
# minutes) so the common case takes the hold, while never blocking the verify.
# The acquire runs OFF the event loop via asyncio.to_thread (see
# task_verify_lease). A plain module constant (no config knob, no env override),
# monkeypatchable in tests via the module global, mirroring the sibling
# _MERGE_VERIFY_LEASE_WAIT_SECS above.
_TASK_VERIFY_LEASE_WAIT_SECS: float = 300.0

# Bounded-wait timeout (seconds) for GitOps._seed_warm_lane()'s outer
# <lane_dir>.lock flock -x (task 2599 amendment). Seeding runs on the
# latency-sensitive warm-lane acquisition hot path; a plain unbounded
# blocking flock -x would stall it indefinitely against a live-but-wedged
# holder (thin's rm -rf, GC reclaim, or another seed's cp --reflink) since
# flock only auto-releases a lock on holder *death*, never on a
# stuck-but-live process. All legitimate holders are bounded operations, so
# 30s gives generous headroom over normal (even slow-disk) durations while
# still turning a wedged holder into a diagnosable, bounded failure instead
# of a silent, unbounded one. A plain module constant, no config knob and no
# env override — mirrors _MERGE_VERIFY_LEASE_WAIT_SECS's own
# independently-defaulted, non-overridable copy above, and keeps this fix
# inside git_ops.py rather than reaching into config.py's green/red
# reload-tier surface for what is a narrow, self-contained safety margin.
#
# Declared `int` (task 2599 amendment), not `float`: the value is passed to
# the `flock(1)` CLI as `str(_SEED_WARM_LANE_LOCK_WAIT_SECS)` for `-w`, and
# an int stringifies to an unambiguous whole-second literal ("30") rather
# than a fractional one ("30.0"). Fractional `-w` parses fine on current
# util-linux, but this is the only place in git_ops.py that hands a
# CLI-parsed wait value to `flock` itself (`_MERGE_VERIFY_LEASE_WAIT_SECS`
# is only ever passed to an in-process helper, never a CLI arg) — no reason
# to lean on fractional-timeout CLI parsing for what is a whole-second value.
_SEED_WARM_LANE_LOCK_WAIT_SECS: int = 30

# Bounded-wait timeout (seconds) for GitOps.reset_persistent_merge_worktree()'s
# own <lane_dir>.lock acquire (task 3003).  SPLIT OUT of the shared
# _SEED_WARM_LANE_LOCK_WAIT_SECS above at the SAME value (30) — the split is
# the point, not a retune: the reset previously borrowed the seed's constant,
# which coupled two unrelated call sites with opposite tuning pressures.
#
# Why 30 here and NOT task 2828's 300s (_MERGE_VERIFY_LEASE_WAIT_SECS above):
#   1. 2828 chose 300s so a SHORT legitimate holder (a reseed/thin/gc —
#      seconds to low minutes) never forces a needless requeue.  That argument
#      barely applies on this path: the observed holder class is a 1--2h
#      verify or a speculative merge-ahead train, which outlasts 30s and 300s
#      identically.  No bounded wait short of HOURS changes the outcome for
#      the incident this constant was split for — the CLASSIFICATION of the
#      timeout (MergeVerifyLeaseContended -> DEFER, below) is the fix, not the
#      length of the wait.
#   2. Raising the seed constant in place would have been actively harmful:
#      _seed_warm_lane stringifies it straight into `flock(1) -w`
#      (str(_SEED_WARM_LANE_LOCK_WAIT_SECS), hence its `int` declaration) on
#      the latency-sensitive warm-lane ACQUISITION hot path.
#   3. This same acquire also backs the laptop `verify-merge` CLI via
#      acquire_host_verify_worktree, where cli.py treats the timeout as a
#      TERMINAL bail ("verify exits without ever building") rather than a
#      requeue — 300s there would buy up to 5 min of dead laptop wall-clock
#      per contended run for no benefit.
# Declared `int` to mirror the seed constant's whole-second convention; unlike
# it, this value is never handed to a CLI, only to the in-process
# acquire_merge_verify_flock helper.  A plain module constant (no config knob,
# no env override), monkeypatchable in tests via the module global.
_RESET_WARM_LANE_LOCK_WAIT_SECS: int = 30

# Bounded wait (seconds) for GitOps._acquire_warm_lane_impl's own
# <lane_dir>.lock hold, taken before any acquire route touches the lane.  Split
# out per call site like _RESET_WARM_LANE_LOCK_WAIT_SECS above, and kept at the
# seed's prior 30s so the acquire hot path's contention latency is unchanged (a
# release-thin racing a just-freed lane is still absorbed).  Monkeypatchable in
# tests via the module global.
_ACQUIRE_WARM_LANE_LOCK_WAIT_SECS: float = 30.0

#: Bounded wait for a merge screen lane's flock. Short on purpose: a contended
#: lane falls back to a cold ephemeral worktree rather than stalling the merger.
SCREEN_LANE_LOCK_WAIT_SECS: float = 5.0

#: What a screen lane keeps across resets, beyond the configured artifact dirs:
#: the warmth that makes the lane cheaper than a cold worktree.
SCREEN_LANE_RETAINED: tuple[str, ...] = ('.venv/', '__pycache__/')

# flock's --conflict-exit-code (-E) for _SEED_WARM_LANE_LOCK_WAIT_SECS above.
# Deliberately mirrors timeout(1)'s well-known 124 "command timed out"
# convention so the sentinel is self-documenting in logs, and is chosen
# distinct from every other rc _seed_warm_lane's docstring documents (0
# success, 75 disk-pressure, 77 lane-lock refusal, 127 absent-script/exception
# sentinel; any other value is a generic script fault). A genuine seed-warm-lane.sh exit code of
# 124 would be misattributed to a lock-wait timeout, but no script
# convention in this codebase uses 124 for anything else.
_SEED_WARM_LANE_LOCK_TIMEOUT_RC: int = 124

# The reify seed-warm-lane.sh opt-out flag a caller passes to assert it ALREADY
# holds ${LANE_DIR}.lock, so seed skips its own acquire instead of self-refusing
# against that lock (flock is not re-entrant across a process tree).  See
# :meth:`GitOps._seed_warm_lane` for why this is load-bearing (reify 5556).
_SEED_ASSUME_LANE_LOCK_HELD_FLAG = '--assume-lane-lock-held'

# ── reclaim-on-exhaustion steal-path retry (task 4930) ───────────────────────
#
# How many DIFFERENT lanes one acquire_warm_lane call may steal before giving
# up.  The reclaim-on-exhaustion safety valve (_try_reclaim_lane_for) hands out
# whatever reclaim_victim re-keys WITHOUT validating the victim lane's state —
# conflicted index, branch already checked out at another worktree, a lock lost
# to a concurrent GC reseed — so ~2% of the measured ~65 steals/day land on a
# hostile lane.  At that rate 3 attempts drives residual exposure to ~1e-5 per
# acquire while bounding worst-case added latency to two extra reset+seed
# rounds on a path that is already the rare exhausted-pool case.
#
# A plain module constant, not a GitConfig field, following this file's own
# established convention for narrow self-contained safety margins on this exact
# code path (_SEED_WARM_LANE_LOCK_WAIT_SECS above states the reasoning
# verbatim: "keeps this fix inside git_ops.py rather than reaching into
# config.py's green/red reload-tier surface").  Monkeypatchable in tests via
# the module global, so it costs no testability.
_WARM_LANE_STEAL_MAX_ATTEMPTS: int = 3

# Which acquire outcomes justify stealing a DIFFERENT lane.  All three are
# LANE-scoped: the hostility lives in the lane that was just stolen, so another
# lane is genuinely likely to be healthy.  LANE_LOCK_CONTENDED joined FAULT and
# LANE_LOCK_TIMEOUT when acquire began holding <lane_dir>.lock up front (task
# 12581): like LANE_LOCK_TIMEOUT it means a live holder on THAT lane, such as a
# GC reseed, so a different lane helps.  It is now the only lock-contention
# outcome the acquire path produces, since the seeds inside acquire run
# HELD_BY_CALLER and can no longer time out on the lock.
#
# Deliberately ABSENT, and each for its own reason — do not widen this set
# without one:
#   * DISK_PRESSURE / SOFT_PRESSURE / BASE_ABSENT — HOST-scoped (one disk, one
#     CoW base serves every lane).  Retrying another lane cannot help and would
#     burn the acquire hot path re-confirming a condition already established.
#   * RESEED_CONTAMINATED — already requeues onto a different lane through its
#     own typed exception (task 2854); retrying here would duplicate that.
#   * EXHAUSTED / STEAL_FAILED / DISABLED — not per-lane outcomes at all.
_STEAL_RETRYABLE: frozenset['WarmLaneUnavailable'] = frozenset()  # populated below
# The seed-warm-lane.sh opt-in flag under which BOTH of the script's lane-lock
# refusal arms — the ``flock -n`` immediate refusal and the ``flock -w`` queue
# timeout — exit 77 with a ``LANE_LOCK_CONTENDED:`` stderr marker instead of the
# shared 75.  Passed for every :class:`SeedLaneLock` mode; see
# :meth:`GitOps._seed_warm_lane` for why.
_SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG = '--distinct-lock-refusal-rc'


# ── warm-lane script resolution (task 3072, PRD leaf α) ───────────────────────
#
# dark-factory ships its own copies of the project-agnostic warm-lane scripts
# under orchestrator/scripts/warm-lane/ so a project that carries no warm-lane
# tooling still gets GC, disk guarding, thinning and auditing of its lane pool.
#
# Resolved repo-relative from this file (PRD open question 1 / design decision
# D3): orchestrator/pyproject.toml packages only ``src/orchestrator`` in the
# wheel and the deployed orchestrator runs ``uv run --project orchestrator``
# from a checkout, so a repo-relative walk is both sufficient and the smallest
# change — making the scripts package data would need a build-backend change
# that buys nothing for the only deployment mode in use.  Same idiom and same
# depth as workflow.py's ``_ORCH_PROJECT_DIR``, so it survives worktrees and
# CWD changes identically.  If dark-factory is ever installed as a wheel this
# path simply will not exist, and resolution then fails LOUDLY through
# :meth:`GitOps._resolve_warm_lane_script`'s both-paths WARNING at the call
# sites rather than silently — exactly the migration landmine leaf α exists to
# remove.
_DF_WARM_LANE_SCRIPT_DIR: Path = (
    Path(__file__).resolve().parents[2] / 'scripts' / 'warm-lane'
)

#: Test-only override for :data:`_DF_WARM_LANE_SCRIPT_DIR`.  Production NEVER
#: sets this: resolution is repo-relative.  It exists because ~200 existing
#: tests build a synthetic tmp_path repo and assert the "script absent →
#: fail-soft sentinel" path; without a seam an unconditional repo-relative
#: fallback would make every one of them execute the REAL warm-lane scripts
#: (rm -rf on lane dirs, flock acquisition, df probes) against tmp_path.  The
#: autouse ``_isolate_warm_lane_script_dir`` fixture in tests/conftest.py pins
#: it at a guaranteed-absent directory suite-wide.
_DF_WARM_LANE_SCRIPT_DIR_ENV = 'ORCH_WARM_LANE_SCRIPT_DIR'


def _df_warm_lane_script_dir() -> Path:
    """Return the directory holding dark-factory's own warm-lane scripts.

    Reads :data:`_DF_WARM_LANE_SCRIPT_DIR_ENV` at CALL time (not import time)
    so ``monkeypatch.setenv`` is effective without a module reload; falls back
    to the repo-relative :data:`_DF_WARM_LANE_SCRIPT_DIR`, which is what
    production always uses.
    """
    override = os.environ.get(_DF_WARM_LANE_SCRIPT_DIR_ENV)
    if override:
        return Path(override)
    return _DF_WARM_LANE_SCRIPT_DIR


# ── seed-script capability probing ───────────────────────────────────────────
#
# Both optional flags below are read from the LANE's OWN checked-out copy of
# seed-warm-lane.sh, so availability varies per lane: a lane on an older base
# predates the flag and would reject it as a usage error (exit 2), converting a
# working seed into a hard fault.  A text probe is the cheapest reliable
# capability check — a supported flag's string appears in that version's arg
# parser, an unsupported one's nowhere.


@functools.lru_cache(maxsize=256)
def _seed_script_text(script: Path, mtime_ns: int, size: int) -> str:
    """Cached read of a lane seed script, keyed on its on-disk IDENTITY.

    ``mtime_ns`` / ``size`` are unused in the body — they are cache-key
    components supplied by :func:`_seed_script_supports` so a script REPLACED
    at the same path invalidates the entry instead of serving the previous
    vintage's answer.  ``acquire_warm_lane``'s create-once route re-adds
    ``_lane-N`` at a fixed path and a reseed rewrites the checkout in place, so
    one path can hold scripts of different vintages.

    Keying on the path alone would allow a stale TRUE, which is NOT
    safe-by-degradation: the flag would reach a parser that rejects it, the
    script would exit 2, and :func:`_seed_rc_to_unavailable` maps that to
    ``FAULT`` — blocked + L1, strictly WORSE than the rc-75 fallback a stale
    FALSE gives.

    Returns ``''`` — "advertises no optional flag" — on any read error, the
    fail-CLOSED answer for every caller.
    """
    del mtime_ns, size  # cache-key components only; see docstring
    try:
        return script.read_text(encoding='utf-8', errors='replace')
    except OSError:
        logger.debug(
            '_seed_script_text: unreadable %s — treating it as advertising '
            'no optional flags', script, exc_info=True,
        )
        return ''


def _seed_script_supports(script: Path, flag: str) -> bool:
    """Does this lane's ``seed-warm-lane.sh`` accept ``flag``?

    Fails CLOSED (``False``) on any stat/read error, and omitting either flag
    is a safe degradation:

    * ``--assume-lane-lock-held`` omitted means the script never takes the lane
      lock itself.
    * ``--distinct-lock-refusal-rc`` omitted means a lane-lock refusal exits 75
      and surfaces as :attr:`WarmLaneUnavailable.DISK_PRESSURE`.

    The ``stat`` is what makes the shared :func:`_seed_script_text` cache
    self-invalidating on a same-path script swap — see there for why a stale
    TRUE would not be a safe degradation.
    """
    try:
        st = script.stat()
    except OSError:
        logger.debug(
            '_seed_script_supports(%s): cannot stat %s — assuming unsupported',
            flag, script, exc_info=True,
        )
        return False
    return flag in _seed_script_text(script, st.st_mtime_ns, st.st_size)


def _seed_script_supports_assume_lane_lock_held(script: Path) -> bool:
    """Named probe for ``--assume-lane-lock-held`` (see :func:`_seed_script_supports`)."""
    return _seed_script_supports(script, _SEED_ASSUME_LANE_LOCK_HELD_FLAG)


def _seed_script_supports_distinct_lock_refusal_rc(script: Path) -> bool:
    """Named probe for ``--distinct-lock-refusal-rc`` (see :func:`_seed_script_supports`)."""
    return _seed_script_supports(script, _SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG)


# Short window (seconds) over which the θ soft-floor defer path memoizes the
# α warm-lane-audit (:meth:`GitOps._warm_lane_audit_cached`).  α is
# observability-only (inv.12), so a slightly-stale HEADROOM in the defer
# WARNING is acceptable; the memo exists so a SUSTAINED soft-pressure
# condition — which requeues the same fresh allocation across many dispatch
# cycles — does not re-fork the audit subprocess on every cycle (amendment,
# reviewer_comprehensive performance-efficiency).  Read as a module global
# (not a default arg) so tests can monkeypatch it (0.0 disables the memo).
_WARM_LANE_AUDIT_CACHE_TTL_SECS: float = 30.0

# Re-fire cadence for the structural-exhaustion loudness callback once the
# pool-GLOBAL consecutive-EXHAUSTED counter is at-or-above threshold (task 2988,
# review amendment — efficiency).  The callback fires on the EXACT threshold
# crossing and then only every _STRUCTURAL_EXHAUSTION_L2_REFIRE_EVERY-th
# subsequent consecutive EXHAUSTED — NOT on every acquire.  Rationale: the
# harness filer's dedup scan (find_pending_l2_by_root_cause) is
# O(pending-escalations) and runs on the acquire chokepoint; unlike the
# WarmLanePool drift-counter (self-correcting: resets on every successful round)
# the consecutive-EXHAUSTED counter NEVER resets while the pool stays stuck (a
# structurally exhausted pool serves no fresh lane), so firing on every trip
# would run that scan on every acquire until a lane frees.  The periodic re-fire
# keeps the born-at-L2 recoverable — it re-files if an operator resolves the L2
# while the pool remains structurally exhausted — without a per-acquire scan.
# A fixed interval (not `count % threshold`) so a sensitive threshold=1 config
# still rate-limits instead of firing every trip.
_STRUCTURAL_EXHAUSTION_L2_REFIRE_EVERY: int = 50

# Fixed name for the SECOND persistent warm worktree (task 1952, PRD δ /
# §5 C5), dedicated to the offline-deep lane worker (β2).  Lives at
# <worktree_base>/_offline-deep.  Deliberately NOT prefixed `_merge-`, so it
# is structurally exempt from _iter_merge_worktrees / prune_stale_merge_worktrees
# / find_inflight_merge_worktree — the same mechanism that already exempts
# _spec-*/_lane-*/_solo-* worktrees — with no explicit skip required.
PERSISTENT_OFFLINE_DEEP_WORKTREE_NAME: str = '_offline-deep'

# Sentinel filename marking worktree_base as backed by live pool storage
# (task 2099).  Lives ON the pool storage itself (plain dir or real mount
# alike — substrate-independent, no config knob), so it disappears along
# with an unmounted mountpoint even though the mountpoint DIR still exists.
# See GitOps.pool_storage_present() / mark_pool_storage_present().
#
# Folded into orchestrator.lane_lifecycle (W11 gamma sentinel fold): the
# sentinel FS read/write now live ONLY there (LaneLifecycle.
# pool_storage_present() / mark_pool_storage_present()), and this name is a
# re-export so `from orchestrator.git_ops import POOL_ROOT_SENTINEL` (and
# the literal '.pool-root') keep working for existing callers/tests.

# The _iact-* band (worktree_base/<iact_prefix><slug>, config.iact_prefix
# default '_iact-') minted by GitOps.create_interactive_worktree is
# invariantly disjoint from the _lane-* warm_lane_pool band and the _spec-*
# spec_warm_lane_pool band: create_interactive_worktree and its cap
# enumeration never read or mutate either pool, and the pools never
# enumerate, acquire, or release an _iact-* directory (isolation invariant
# I1). See InteractiveWorktreeInfo / InteractiveWorktreeLimitError /
# GitOps.create_interactive_worktree below for the full contract.

class WorktreeKind(Enum):
    """Ephemeral verify-worktree kinds minted by
    :meth:`GitOps.ephemeral_worktree` (task θ, verify-plan PRD).

    Each member's value IS both the directory-name prefix
    ``ephemeral_worktree`` mints under ``worktree_base`` (e.g.
    ``_mainprobe-<hex>``) AND the :data:`PROTECTED_PREFIXES` registry key
    that keeps the reaper from ever reclaiming it mid-run — making the enum
    the single source of truth for both so naming and protection cannot
    drift apart.
    """

    MAIN_PROBE = '_mainprobe-'
    MAIN_SWEEP = '_mainsweep-'
    DRIFT_CHECK = '_driftcheck-'
    MERGE_SCREEN = '_mergescreen-'


#: The kinds :meth:`GitOps.ephemeral_worktree` may warm-seed, and the site each
#: reports a cold fallback at.  Here rather than in ``cold_fallback`` because
#: that module must not import this one.
_WARM_SEED_SITES: Mapping[WorktreeKind, ColdFallbackSite] = {
    WorktreeKind.MAIN_PROBE: ColdFallbackSite.MAIN_PROBE_SEED,
    WorktreeKind.MAIN_SWEEP: ColdFallbackSite.MAIN_SWEEP_SEED,
}


def _require_warm_seed_site(kind: WorktreeKind, warm_seed: bool) -> None:
    if warm_seed and kind not in _WARM_SEED_SITES:
        raise ValueError(
            f'ephemeral_worktree({kind.name}): warm_seed=True has no cold-fallback site',
        )


class ScreenLane(Enum):
    """The merge screen's persistent warm lanes, held through :meth:`GitOps.screen_lane`.

    Each value is the lane's exact worktree name under ``worktree_base`` AND
    its :data:`PROTECTED_PREFIXES` key, as with :class:`WorktreeKind`. Both
    names stay outside the ``_merge-*`` band, so
    :meth:`GitOps._iter_merge_worktrees`, :meth:`GitOps.prune_stale_merge_worktrees`
    and the merge worker's ledger audits never see a lane.
    """

    MERGER = '_screen-merger'
    CHAIN = '_screen-chain'


class ScreenLaneUnavailable(RuntimeError):
    """A screen lane's flock was not won within the wait; the lane is untouched."""

    def __init__(self, lane: ScreenLane, lock_path: Path, wait_secs: float) -> None:
        super().__init__(
            f'merge screen lane {lane.value} is unavailable: its flock {lock_path} '
            f'was not acquired within {wait_secs}s, so the lane was left untouched'
        )
        self.lane = lane
        self.lock_path = lock_path
        self.wait_secs = wait_secs


#: The merge-speculation pool's lane-name prefix.
SPEC_LANE_PREFIX = '_spec-'

# Band-ownership registry for worktree_base's ephemeral-worktree namespace
# (gitops-chokepoints PRD, Mechanism 3 / task ε).  Maps a band TOKEN to an
# owner tag identifying the subsystem that mints/reaps it.  A key ending in
# '-' is a PREFIX (matched via str.startswith); a key not ending in '-' is
# an EXACT worktree name (matched via ==).  Consulted by
# GitOps._refuse_foreign_band (via GitOps.protected_prefixes(), which also
# merges in the config-driven _iact-* band) so a destructive cleanup sweep
# can never remove a band it does not own — see that method's docstring for
# the full contract.  Exact-name keys use the persistent-name constants
# above (not independent literals) so this registry cannot drift from them.
PROTECTED_PREFIXES: dict[str, str] = {
    '_lane-': 'warm-lane-pool',
    SPEC_LANE_PREFIX: 'merge-speculation-pool',
    '_merge-': 'merge-queue',
    '_solo-': 'attribution-solo',
    '_substrate-gate-': 'harness-substrate-gate',
    PERSISTENT_MERGE_WORKTREE_NAME: 'persistent-merge-verify',
    PERSISTENT_OFFLINE_DEEP_WORKTREE_NAME: 'persistent-offline-deep',
    LANE_STATE_DIRNAME: 'warm-lane-lifecycle',
    TASK_META_DIRNAME: 'task-artifacts',
    # Ephemeral verify-probe bands minted by GitOps.ephemeral_worktree() —
    # keyed by WorktreeKind.*.value so this registry cannot drift from the
    # CM's own naming (task θ).
    WorktreeKind.MAIN_PROBE.value: 'verify-main-probe',
    WorktreeKind.MAIN_SWEEP.value: 'verify-main-sweep',
    WorktreeKind.DRIFT_CHECK.value: 'merge-drift-check',
    ScreenLane.MERGER.value: 'merge-screen-lane',
    ScreenLane.CHAIN.value: 'merge-screen-lane',
    WorktreeKind.MERGE_SCREEN.value: 'merge-screen-fallback',
}


#: Bands a warm-lane POOL SWEEP owns, and must therefore never be handed as
#: protected.  Excluding them from a rendered protect glob is LOAD-BEARING, not
#: cosmetic: ``warm-lane-gc.sh``'s whole job is reclaiming ``_lane-*``/
#: ``_spec-*`` entries, so a naive render of :data:`PROTECTED_PREFIXES` would
#: make it skip every pool lane in both passes — reclaim would stop entirely and
#: the pool would accrete straight back to the 2026-07-10 ENOSPC outage the
#: sweep exists to prevent.  Named explicitly, in the same band-ownership
#: vocabulary :meth:`GitOps._refuse_foreign_band` already takes an ``owned``
#: argument in, so the Python guard and the bash consumer agree on what
#: "owned" means.
PROTECT_GLOB_OWNED_POOL_BANDS: frozenset[str] = frozenset({'_lane-', SPEC_LANE_PREFIX})


def default_protected_prefixes(iact_prefix: str | None = None) -> dict[str, str]:
    """The static band registry merged with ONE interactive band.

    :data:`PROTECTED_PREFIXES` alone is not the authoritative band map: the
    ``_iact-*`` band is config-shaped (:attr:`GitConfig.iact_prefix`), so it
    lives outside the constant.  Called with no argument this is the
    process-wide DEFAULT view, for callers with no :class:`GitOps` instance to
    ask; :meth:`GitOps.protected_prefixes` passes its own instance's prefix, so
    the registry + iact-band merge exists in exactly one place.

    Args:
        iact_prefix: The interactive band token to merge in.  ``None`` means
            :attr:`GitConfig.iact_prefix`'s field default.  Note this REPLACES
            the band rather than adding to it: a deployment that renamed its
            interactive band must not also get the default ``_iact-`` treated
            as protected, or :meth:`GitOps._refuse_foreign_band` would guard a
            band that deployment never mints.

    Returns a fresh dict; mutating it cannot affect the module registry.

    The bash bridge (``lane_protect_glob`` in
    ``orchestrator/scripts/warm-lane/lib_lane_state.sh``) has no
    :class:`GitOps` instance to ask, so it passes the deployment's band through
    the ``REIFY_WARM_LANE_IACT_PREFIX`` environment variable.  Leaving it unset
    there means the same thing as ``None`` here — the field default — which is
    correct only for a deployment that did not rename its band.
    """
    # Declared str, not a rebind of the str|None parameter: FieldInfo.default is
    # typed Any, so assigning it back into `iact_prefix` widens the rendered key
    # type to `str | None` and the return type stops matching dict[str, str].
    # GitConfig.iact_prefix is a required-typed `str` field, so its field default
    # is always a str.
    band: str = (
        iact_prefix
        if iact_prefix is not None
        else GitConfig.model_fields['iact_prefix'].default
    )
    return {**PROTECTED_PREFIXES, band: 'interactive'}


def render_protect_glob(
    prefixes: Mapping[str, str] | None = None,
    *,
    owned: Iterable[str] = (),
) -> str:
    """Render a band map as the comma-separated protect glob a sweep consumes.

    Pure — no I/O, no config read beyond the default band map.  Applies the two
    key semantics :data:`PROTECTED_PREFIXES` already documents, rather than
    inventing a third: a key ending in ``-`` is a PREFIX and renders
    ``<key>*``; a key not ending in ``-`` is an EXACT worktree name and renders
    verbatim.  Both directions matter — rendering an exact name as a glob
    silently WIDENS the protected set, and rendering a prefix verbatim silently
    NARROWS it, which is the direction that gets a live managed worktree
    reclaimed.

    Args:
        prefixes: The band map to render.  ``None`` means
            :func:`default_protected_prefixes`.
        owned: Band tokens the calling sweep OWNS, excluded from the output.
            Pass :data:`PROTECT_GLOB_OWNED_POOL_BANDS` for a warm-lane pool
            sweep; see that constant for why omitting them is load-bearing.

    Returns:
        The bands, comma-joined in the map's own iteration order (deterministic,
        and what an operator diffs against a previous default).

    The bash consumer is ``lane_protect_glob`` in
    ``orchestrator/scripts/warm-lane/lib_lane_state.sh``.  Its static fallback,
    ``LANE_PROTECT_GLOB_FALLBACK``, is the one artifact that CAN drift from this
    registry, and the INV-5 gate for that drift is
    ``orchestrator/tests/test_lane_state_lib.py::TestProtectGlobFallbackDrift``.
    """
    mapping = default_protected_prefixes() if prefixes is None else prefixes
    owned_set = frozenset(owned)
    return ','.join(
        f'{key}*' if key.endswith('-') else key
        for key in mapping
        if key not in owned_set
    )


# Positive-match namespace classifier for a worktree_base entry name (C2).
WorktreeClass = Literal['task', 'merge', 'infra']


def classify_worktree_entry(name: str) -> WorktreeClass:
    """Classify a ``worktree_base`` directory-entry name by namespace (C2).

    PRD: docs/prds/merge-worktree-lifecycle-integrity.md, task beta (§4
    Contract C2 — namespace invariant).

    This is the POSITIVE-match complement of :data:`PROTECTED_PREFIXES`
    (and reify's ``warm-lane-gc`` PROTECT_GLOB): rather than a NEGATIVE,
    hand-maintained per-name exclusion list — the whack-a-mole the
    2026-07-22 task/5326 incident proved unmaintainable, when the
    crash-recovery sweep force-removed the persistent ``_merge-verify`` 21s
    after the same process dispatched a verify into it — it encodes ONE
    invariant keyed on the ``_``/``.`` name prefix that every current AND
    future infra band already obeys (see PROTECTED_PREFIXES: ``_lane-``,
    ``_spec-``, ``_merge-``, ``_solo-``, ``_substrate-gate-``,
    ``_mainprobe-``, ``_mainsweep-``, ``_offline-deep``, ``.lane-state``,
    ``.task-meta``):

        * ``_merge-``-prefixed          => ``'merge'`` — the merge-queue band.
          The crash-recovery sweep / orphan reaper only SKIP + REPORT these
          to the merge reaper (``_reap_orphaned_merge_worktrees``, which
          owns their guarded readopt/age-grace disposition via
          :meth:`GitOps.remove_merge_worktree_guarded`); they NEVER remove a
          ``_merge-*`` directly.
        * any other ``_``/``.``-prefixed => ``'infra'`` — an infra-owned band
          left to its owner (the sweep/reaper skip it explicitly).
        * everything else                => ``'task'`` — the task-id-shaped
          namespace the sweep/reaper may act on.

    WARNING — only ``_lane-`` warm lanes carry recoverable task work, yet
    they are labelled ``'infra'``: a caller that adopts warm lanes MUST check
    ``warm_lane_pool.is_lane()`` first.  ``_spec-`` lanes carry none, so
    ``'infra'`` is right for them (owner: the merge worker's spec pool,
    PROTECTED_PREFIXES ``'_spec-'``); a caller may still skip them earlier
    through ``spec_warm_lane_pool.is_lane()``.

    Fail-safe direction: a mis-shaped task name is left alone / leaked
    (recoverable by an operator), never destroyed.
    """
    if name.startswith('_merge-'):
        return 'merge'
    if name.startswith(('_', '.')):
        return 'infra'
    return 'task'


# ---------------------------------------------------------------------------
# Final-defense gate helpers (advance_main)
# ---------------------------------------------------------------------------

async def _assert_no_conflict_markers(sha: str, cwd: Path, context: str) -> None:
    """Raise RuntimeError if the given commit SHA's tree has tracked files
    carrying unresolved git conflict markers at column 0 (esc-2128-8).

    Layer-2 defense-in-depth backstop: the primary guard lives in
    :meth:`GitOps.commit` (unmerged-index detection, BEFORE the tree is
    even staged); this is the last checkpoint before a marker-carrying
    tree could reach main via :meth:`GitOps.advance_main`.

    Matches ONLY the unambiguous opening/closing brackets — ``^<<<<<<< ``
    and ``^>>>>>>> `` (exactly 7 chars + a trailing space, git's exact
    marker format) — anchored at column 0.  Deliberately does NOT match a
    bare ``^=======`` line: that would false-positive on reStructuredText /
    Markdown heading underlines, which are common and legitimate.  Marker-
    like text that isn't anchored at column 0 (e.g. inside a string
    literal) is not matched either.  The trailing space is intentionally
    required: it is git's canonical marker format (``<<<<<<< <label>`` /
    ``>>>>>>> <label>``), so a label-less bare ``<<<<<<<``/``>>>>>>>`` with
    no following text will not match — real git conflicts always emit the
    trailing ref label, so this does not narrow real-world coverage.

    Fail-open (no raise) when git reports no match (``git grep`` exits 1)
    OR on a git error: a broken git invocation must not itself become a
    false block.  Unlike the clean no-match case, a git-error fail-open is
    logged at WARNING (with stderr) so operators can tell a genuinely clean
    tree apart from one this gate failed to evaluate.
    """
    rc, out, err = await _run(
        ['git', 'grep', '-lE', r'^(<{7}|>{7}) ', sha, '--', '.'],
        cwd=cwd,
    )
    if rc == 0 and out.strip():
        # `git grep <tree> -- <pathspec>` prefixes each hit with
        # `<resolved-sha>:` — strip it down to the bare path.
        files = [line.partition(':')[2] for line in out.strip().splitlines()]
        raise RuntimeError(
            f'CONFLICT MARKER GATE FAILED ({context}): commit {sha[:8]} '
            f'contains {len(files)} file(s) with unresolved conflict '
            f'marker(s): {", ".join(files[:5])}. Refusing to advance main. '
            f'Resolve the conflict marker(s) (or abort the operation that '
            f'left them) and re-run.'
        )
    elif rc not in (0, 1):
        # A broken git invocation (rc >= 2) fails open just like a clean
        # no-match (rc == 1) — but silently doing so here would let a
        # genuinely-conflicted tree through undetected while looking
        # identical to "confirmed clean". Log it so operators can tell the
        # difference.
        logger.warning(
            'CONFLICT MARKER GATE (%s): git grep errored (rc=%d) scanning '
            'commit %s — gate could NOT be evaluated; treating as '
            'unevaluated (fail-open), NOT confirmed-clean: %s',
            context, rc, sha[:8], err.strip()[:300],
        )


@dataclass
class MergeResult:
    success: bool
    conflicts: bool = False
    details: str = ''
    merge_commit: str | None = None
    pre_merge_sha: str | None = None
    merge_worktree: Path | None = None
    # Set ONLY by :meth:`GitOps.merge_branch_into_worktree` (task 3184).
    # ``success=False`` with ``already_up_to_date=True`` means the merge was a
    # NO-OP because the source is already an ancestor of the destination —
    # git printed "Already up to date.", exited 0, and created no commit.
    # That is NOT a fault: the item's work is already in the base, and the
    # sequential path's ``_is_genuinely_merged`` renders its real verdict.
    # ``merge_to_main`` never sets it (its destination is a fresh
    # ``_merge-<hex8>`` at main HEAD, where the case cannot arise).
    already_up_to_date: bool = False
    # Set ONLY by :meth:`GitOps.merge_to_main`'s conflict arm (task 7302): the
    # merge worktree's unmerged paths, as data. ``()`` when the merge did not
    # conflict; ``None`` when it did but git could not name the paths.
    conflicted_paths: tuple[str, ...] | None = ()


class WarmBaseHealth(Enum):
    """Tri-state health of the warm-lane CoW seed base (task 2061).

    Returned by :meth:`GitOps._warm_lane_base_resolvable`, which resolves the
    base with the SAME D8 rule as :meth:`GitOps._seed_warm_lane`
    (``base.parent / base.readlink()``, NOT ``Path.resolve()``) so its verdict
    matches what a real seed invocation would experience.

    * ``OK`` — the concrete base dir exists and is non-empty; safe to acquire.
    * ``ABSENT`` — the concrete base dir is provably missing or empty; a
      real seed would fail its ``cp``.  This is a HOST-SCOPED pool condition
      (one base serves every lane), so a definite ``ABSENT`` reading drives a
      single fail-open signal (:class:`WarmLanePoolHardDown` / the scheduler's
      warm-base hard-down latch) rather than a per-task fault.
    * ``INDETERMINATE`` — a stat/readlink error occurred while resolving the
      base (e.g. a torn read racing a concurrent rewrite, an EINTR, a
      non-directory base).  Treated as fail-safe "hold" by every consumer:
      never engages, clears, or promotes a hard-down latch, and never blocks
      an acquire — a transient hiccup must never masquerade as a genuine
      outage.
    """
    OK = 'ok'
    ABSENT = 'absent'
    INDETERMINATE = 'indeterminate'


_WARM_BASE_SHORTFALLS: Mapping[WarmBaseHealth, ShortfallReason] = {
    WarmBaseHealth.ABSENT: ShortfallReason.WARM_BASE_ABSENT,
    WarmBaseHealth.INDETERMINATE: ShortfallReason.WARM_BASE_INDETERMINATE,
}


class SeedLaneLock(Enum):
    """Who holds ``<lane_dir>.lock`` while seed-warm-lane.sh runs — the one
    axis :meth:`GitOps._seed_warm_lane`'s locking varies on (task 4913).

    * ``TAKE`` — ``_seed_warm_lane`` takes the lock itself with its bounded
      outer ``flock -x`` and tells the script it is held.  The default, used
      by prewarm, spec-lane readying and interactive worktrees.
    * ``HELD_BY_CALLER`` — the caller already holds it for the whole call, as
      pool acquire and the warm ephemeral worktree seed do.  No outer flock
      (re-taking it would self-deadlock into rc 124), but the script is still
      told it is held, otherwise a self-locking script refuses against the
      caller's own lock.
    * ``LEFT_TO_SCRIPT`` — nobody holds it.  No outer flock and no assertion;
      a self-locking script takes it itself.  No production caller uses it.
    """
    TAKE = 'take'
    HELD_BY_CALLER = 'held_by_caller'
    LEFT_TO_SCRIPT = 'left_to_script'


class WarmLaneUnavailable(Enum):
    """Discriminated failure result from :meth:`acquire_warm_lane`.

    Returned instead of bare ``None`` so callers can distinguish:

    * ``EXHAUSTED`` — all pool lanes are ASSIGNED; signal backpressure / requeue.
    * ``FAULT`` — seed/worktree-add failure or absent seed script; signal blocked + L1.
    * ``DISK_PRESSURE`` — seed exited 75 (EX_TEMPFAIL); transient infra; requeue.
      Caveat: on a lane whose seed script lacks
      ``--distinct-lock-refusal-rc`` this ALSO covers a lane-lock refusal,
      which exits 75 there too; see :func:`_seed_rc_to_unavailable`.
    * ``SOFT_PRESSURE`` — θ proactive soft-floor throttle (task 2443, §9.5):
      the reify ε script's ``check --soft`` reported soft pressure (rc=3,
      above the hard floor but below the soft one) for a FRESH allocation
      (no lane already mapped to the branch).  Distinct from
      ``DISK_PRESSURE``'s exit-75 — this is pure backpressure/defer
      (inv.11), never an escalation or a fault, and the pool lane is never
      touched (stays FREE).  A REUSE of an already-mapped branch is never
      throttled this way.
    * ``BASE_ABSENT`` — the warm-lane CoW seed base is provably absent/empty
      (:meth:`GitOps._warm_lane_base_resolvable` returned
      :attr:`WarmBaseHealth.ABSENT`), detected either by the pre-acquire gate
      (no lane touched) or via a seed exit-76 (reify contract, DORMANT until
      a shipped seed-warm-lane.sh emits it).  HOST-SCOPED pool condition —
      requeue (:class:`WarmLanePoolHardDown`), never a per-task BLOCKED+L1.
    * ``RESEED_CONTAMINATED`` — a FRESH-reseed acquire
      (:attr:`AcquireRoute.RECYCLE` / :attr:`AcquireRoute.CREATE_ONCE_FRESH`)
      failed its post-reseed verification
      (:meth:`GitOps._reseed_verified_clean`): the lane's checked-out branch
      is not at the base, still carrying a PRIOR occupant's retained commits
      (reify incident 2026-07-20: ``_lane-12`` acquired for task 5279 while
      ``task/5279`` sat at task 5264's commits).  A data-integrity /
      reseed-consistency defect — :meth:`create_worktree` maps it to
      :class:`WarmLaneReseedContaminated` so the task requeues to re-acquire a
      DIFFERENT lane rather than dispatch onto the stale tree (task 2854).
    * ``LANE_LOCK_TIMEOUT`` — :meth:`GitOps._seed_warm_lane` timed out waiting
      for ``<lane_dir>.lock`` (seed rc ``124`` =
      ``_SEED_WARM_LANE_LOCK_TIMEOUT_RC``, flock's ``--conflict-exit-code``
      for the bounded ``_SEED_WARM_LANE_LOCK_WAIT_SECS`` wait) against a
      LIVE-but-wedged holder — a concurrent GC reseed, a thin, or another
      seed.  The seed script never ran, so the lane was left untouched, and
      the lane has already been released back to FREE.  TRANSIENT contention
      (requeue via :class:`WarmLaneLockTimeout`), never a per-task fault: the
      holder is on THAT lane, so a different lane — or a later attempt —
      succeeds.  Distinct from ``DISK_PRESSURE``: exit-75 means disk, and a
      lock race implicates neither disk nor this task.
    * ``STEAL_FAILED`` — the reclaim-on-exhaustion safety valve
      (:meth:`GitOps._try_reclaim_lane_for`) stole one or more lanes for this
      acquire and EVERY attempt failed to provision, or a retry attempt found
      no further eligible victim (task 4930).  Each attempted lane has already
      been released back to FREE — no ASSIGNED leak, and the thief holds
      nothing.  A POOL-PRESSURE condition (requeue via
      :class:`WarmLaneStealFailed`), never a per-task fault: nothing about the
      requeued task caused it.  Deliberately NOT ``EXHAUSTED`` — reusing that
      sentinel would corrupt both the :class:`WarmLanePoolCensus` line an
      operator reads and the ``_consecutive_exhausted`` counter that fires the
      structural-exhaustion escalation, mislabelling a hostile-lane event as
      structural exhaustion.
    * ``LANE_LOCK_CONTENDED`` — another live consumer holds
      ``<lane_dir>.lock``: either acquire's own bounded hold on it timed out
      before any route touched the lane (task 12581), or seed exited 77,
      refusing rather than seeding.  Explicitly NOT disk pressure — seed has no
      disk-pressure exit-75 path at all.  Transient
      shared-resource contention — requeue
      (:class:`WarmLaneLockContention`), never a per-task fault.  Contract:
      :func:`_seed_rc_to_unavailable`.
    * ``DISABLED`` — pool knob is off (``warm_lane_pool is None``); programming-error
      sentinel returned when :meth:`acquire_warm_lane` is called without first
      checking ``self.warm_lane_pool is not None``.  A disabled pool is NOT
      equivalent to backpressure — callers that receive ``DISABLED`` should NOT
      requeue; they should fall back to the cold path or raise.  The canonical
      caller (:meth:`create_worktree`) is already guarded and will never observe
      this value; it is provided solely to surface caller bugs clearly rather
      than silently requeuing forever.

    A lane is always released back to FREE before this value is returned, so no
    ASSIGNED lanes are ever leaked on failure.
    """
    EXHAUSTED = 'exhausted'
    FAULT = 'fault'
    DISK_PRESSURE = 'disk_pressure'
    SOFT_PRESSURE = 'soft_pressure'
    BASE_ABSENT = 'base_absent'
    RESEED_CONTAMINATED = 'reseed_contaminated'
    LANE_LOCK_TIMEOUT = 'lane_lock_timeout'
    STEAL_FAILED = 'steal_failed'
    LANE_LOCK_CONTENDED = 'lane_lock_contended'
    DISABLED = 'disabled'


def _seed_rc_to_unavailable(rc: int) -> WarmLaneUnavailable:
    """Discriminate a seed-warm-lane.sh exit code into a WarmLaneUnavailable.

    Shared by every seed-rc call site in :meth:`GitOps.acquire_warm_lane` so
    the 75/76/77/other mapping lives in exactly one place.

    * ``75`` (EX_TEMPFAIL) → ``DISK_PRESSURE`` — transient disk pressure.
    * ``76`` → ``BASE_ABSENT`` — reify contract for "CoW base missing".
      **DORMANT**: no shipped seed-warm-lane.sh emits 76 today: this branch
      is inert until a future reify version adopts the exit-76 convention. It
      is harmless meanwhile (no script exits 76, so it is simply never hit).
    * ``124`` (``_SEED_WARM_LANE_LOCK_TIMEOUT_RC``) → ``LANE_LOCK_TIMEOUT`` —
      the bounded ``<lane_dir>.lock`` wait expired against a live holder
      (task 4930).  Unlike 76 this branch is anything but dormant: the reify
      ``reify-warm-lane-gc.timer`` fires every 15 min while a GC pass takes
      ~30 min, so passes OVERLAP, and a measured GC lock hold runs 25--88s
      (median ~34s) against the 30s ``_SEED_WARM_LANE_LOCK_WAIT_SECS`` wait.
      A 124 here is therefore EXPECTED under normal GC overlap, not exotic —
      which is exactly why it must classify as transient contention
      (requeue) rather than falling through to the per-task-blocking FAULT
      below.  The wait itself deliberately stays at 30s: waiting longer buys
      nothing that trying a DIFFERENT lane does not buy instantly, while
      adding dead latency on the acquisition hot path.
    * ``77`` → ``LANE_LOCK_CONTENDED`` — a lane-lock REFUSAL: another live
      consumer holds ``<lane_dir>.lock``.  Emitted by both of
      ``reify/scripts/seed-warm-lane.sh``'s refusal arms (``flock -n``
      immediate refusal, ``flock -w`` queue timeout), each carrying a
      ``LANE_LOCK_CONTENDED:`` stderr marker, but ONLY when DF passes the
      opt-in ``--distinct-lock-refusal-rc`` flag; the per-lane capability probe
      :func:`_seed_script_supports_distinct_lock_refusal_rc` decides whether to
      pass it, and fails CLOSED.
    * anything else (including ``127``, the absent-script / unexpected-
      exception sentinel) → ``FAULT`` — generic infra fault.

    75 deliberately KEEPS its DISK_PRESSURE meaning for two independent
    reasons.  (1) A lane whose script lacks the flag still exits 75 for a lock
    refusal, so narrowing 75 would change behaviour for exactly the lanes that
    cannot signal 77.  (2) DF has a genuine exit-75 producer that is not seed at
    all — the ε pre-acquire disk-guard path in
    :meth:`GitOps.acquire_warm_lane`.  Disambiguation is therefore purely
    additive: only the opt-in 77, never a re-reading of 75.
    """
    if rc == 75:
        return WarmLaneUnavailable.DISK_PRESSURE
    if rc == 76:
        return WarmLaneUnavailable.BASE_ABSENT
    if rc == _SEED_WARM_LANE_LOCK_TIMEOUT_RC:
        return WarmLaneUnavailable.LANE_LOCK_TIMEOUT
    if rc == 77:
        return WarmLaneUnavailable.LANE_LOCK_CONTENDED
    return WarmLaneUnavailable.FAULT


# Populated here rather than at the constant's documented home above because
# WarmLaneUnavailable is defined between the two (the constant block sits at
# module line ~490, the enum at ~925).  See that comment block for which
# sentinels are in the set, which are deliberately out, and why.
_STEAL_RETRYABLE = frozenset({
    WarmLaneUnavailable.FAULT,
    WarmLaneUnavailable.LANE_LOCK_TIMEOUT,
    WarmLaneUnavailable.LANE_LOCK_CONTENDED,
})


@dataclass
class WorktreeInfo:
    """Return value from create_worktree - captures worktree path and base commit.

    The base_commit is the SHA of main at worktree creation time. A review
    or judge diff re-derives its base at use time instead, with
    ``orchestrator/src/orchestrator/branch_base.py::own_work_base``.

    reify_debug_port: per-worktree reify-debug port allocated during provisioning
    by running scripts/setup-worktree-debug-port.sh in the worktree.  None when
    no such script is present (non-reify projects) or provisioning failed (fail-open).
    """
    path: Path
    base_commit: str
    reify_debug_port: int | None = None


@dataclass
class PoolPrewarmResult:
    """Structured outcome of :meth:`GitOps.prewarm_pool` (task 2879).

    Makes an under-provisioned warm-lane pool observable at startup — the
    VISIBLE SIGNAL the task requires so a disk/floor shortfall can never
    silently cap the pool below ``effective_N``:

    * ``target`` — the number of pool lanes prewarm attempted to materialize
      (``len(warm_lane_pool.lane_paths())`` == ``effective_N``).
    * ``already_resident`` — lanes already registered on disk, left untouched
      (no worktree add, no reseed) — the idempotent resident-skip count.
    * ``materialized`` — lanes freshly created + seeded this pass.
    * ``failed`` — lanes that could not be materialized (worktree-add or seed
      failure); each half-created worktree is torn down and NOT left resident.
    * ``failures`` — per-lane ``(lane, rc)`` diagnostics for every failed lane
      (``rc`` is the ``git worktree add`` exit code or the ``_seed_warm_lane``
      rc — e.g. 75 disk-pressure, 127 seed-script-absent).

    Invariant: ``already_resident + materialized + failed == target`` after a
    full pass.  Two early returns are the exceptions: the disabled-pool no-op
    (``warm_lane_pool is None``) returns ``PoolPrewarmResult(target=0)``, and
    the ABSENT-base short-circuit returns ``target == len(lanes)`` with all
    three counters zeroed — no lane is touched because the CoW seed base is
    provably missing, so that early return does NOT satisfy the invariant (it
    logs its own dedicated base-absent WARNING instead of the shortfall one).
    When ``already_resident + materialized < target`` after a full pass the
    pool could not reach ``effective_N`` and prewarm logs a shortfall WARNING.
    """
    target: int
    already_resident: int = 0
    materialized: int = 0
    failed: int = 0
    failures: list[tuple[Path, int]] = field(default_factory=list)


# Validation for create_interactive_worktree's slug argument.  slug is
# interpolated directly into a filesystem path segment
# (worktree_base / f'{iact_prefix}{slug}') and a git branch name
# (f'{branch_prefix}{slug}'), so it is restricted to a conservative safe
# charset — no '/' (would turn the f-string into a multi-component path via
# the Path '/' operator — traversal), no whitespace, no leading '.'/'-'.
# '..' is rejected separately below since it passes this charset but is
# invalid in a git ref component.
_INTERACTIVE_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


@dataclass(frozen=True)
class InteractiveWorktreeInfo:
    """Return value from create_interactive_worktree — an isolated interactive worktree.

    Deliberately NOT WorktreeInfo: an interactive worktree is not a
    WarmLanePool/dispatch artifact (isolation invariant I1 — see
    GitOps.create_interactive_worktree).  The shape mirrors the documented
    escalation claim/release contract ``{path, branch, warm, base_ref}``
    (task 2010) consumed by the β claim/release verbs.

    path: the interactive worktree's location,
        ``worktree_base / f'{iact_prefix}{slug}'``.
    branch: the full branch name, ``f'{branch_prefix}{slug}'``.
    warm: True iff the CoW seed (_seed_warm_lane) ran and exited 0; False on
        any seed fault (fail-soft — the worktree is still usable, just cold).
    base_ref: the resolved SHA the worktree was created from (``start_ref``
        or the local ``main_branch`` tip, rev-parsed at creation time —
        deterministic, no remote fetch).
    """
    path: Path
    branch: str
    warm: bool
    base_ref: str


@dataclass(frozen=True)
class ReapedInteractiveWorktree:
    """Record of one ``_iact-*`` worktree removed by ``reap_interactive_worktrees``.

    Returned by :meth:`GitOps.reap_interactive_worktrees` (task δ/2012) — one
    entry per worktree the reaper force-removed during a sweep.

    path: the on-disk location that was removed (``worktree_base/_iact-<slug>``).
    branch: the full branch name that was checked out there (``task/<slug>``).
    slug: the interactive session's claim identity (the ``_iact-`` /
        ``branch_prefix`` suffix).
    reason: why it was reaped — one of ``'landed'`` (a merge marker for this
        branch exists on main), ``'ttl_idle'`` (no activity for longer than
        ``config.interactive_worktree_ttl``), ``'disk_pressure'`` (evicted
        under disk pressure despite being within TTL — idle-only, never a
        worktree carrying unmerged work), or ``'stale_no_stamp'`` (the
        ``.task/interactive.json`` stamp was missing/corrupt and the
        worktree carried no unmerged work).
    """
    path: Path
    branch: str
    slug: str
    reason: str


# ── FIX 1′ effect-survival constants (task 3116 part b) ──────────────────────
# Byte-identity ("does main still match the branch byte for byte?") was the
# wrong question: it asks whether ANYONE has touched the paths since, not
# whether the branch's deliverable is still there.  Replaced by threshold line
# SURVIVAL.  These three numbers are MEASURED, not guessed — see
# describe_commit_effect_in_main's docstring for the full table and
# task 3116 metadata.x_effect_survival_measurement for the raw record.
#
# Full-corpus sweep: ALL 2827 `Merge task/N into main` commits on main, 2822
# usable, measured at main 5bd7fd8489.  Byte-identity reports effect_absent
# for 95.4% of them.  Residual still-absent among the 2680 currently-rejected:
#
#   threshold      1.00    0.99    0.98    0.95    0.90    0.80    0.50
#   aggregate     75.3%   66.0%   59.3%   45.9%   34.7%   24.3%   12.0%
#   per-file-min  75.3%   73.2%   70.2%   62.8%   55.0%   44.1%   26.7%
#
# Aggregate strictly DOMINATES per-file-minimum at every threshold, so
# aggregate is the primary unit and per-file-min is disqualified as a
# standalone one (task 3640 sits at per-file-min 0.6087 on a 23-line hot
# SKILL.md, so any per-file-min rule >= 0.80 rejects a motivating case).
#
# Hybrid floor sweep — residual % for (aggregate >= T_agg AND every file with
# >= FLOOR added lines has survival >= T_file):
#
#   T_agg/T_file   FLOOR=0  10     25     50     100
#   0.98 / 0.90     62.9%  61.6%  60.8%  59.8%  59.5%
#   0.98 / 0.80     61.2%  60.0%  59.7%  59.4%  59.3%
#   0.95 / 0.90     57.0%  54.5%  52.3%  49.5%  47.7%
#   0.90 / 0.90     55.0%  51.6%  48.0%  43.8%  40.5%
#
# Each constant below is the TIGHTEST (most revert-catching) swept value that
# still satisfies all three acceptance anchors:
#
#   bd3d6f49b4 (task 3653)  aggregate 1.0000, per-file-min 1.0000
#   ed56626ce0 (task 3640)  aggregate 0.9848, per-file-min 0.6087 on a
#                           23-add SKILL.md; worst GUARDED file 0.9568
#   6163c0c12d (task 3717)  aggregate 0.9976, worst guarded file 0.9939
#
# Net effect of the chosen triple: 1050 of the 2680 currently-rejected merges
# recovered (39.2%), the per-file guard vetoing 40 that bare aggregate would
# have waved through, and 0 of the 111 near-total-revert tail (aggregate
# < 0.05) accepted.

#: Fraction of the anchor's added lines that must survive across the WHOLE
#: branch.  0.98 because task 3640's aggregate is 0.9848 — 0.99 and 1.00 both
#: reject that anchor, so 0.98 is the tightest value that passes.
_EFFECT_SURVIVAL_AGGREGATE_THRESHOLD = 0.98

#: Per-file survival floor, applied only to files at or above
#: _EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES.  0.90 because task 3717's worst
#: guarded file is 0.9939 (1322 adds), so 0.90 clears with margin and is the
#: tightest swept value.  This guard is what closes b2's own objection that a
#: bare aggregate hides a reverted 20-line deliverable behind a 2000-line test
#: file.
_EFFECT_SURVIVAL_PER_FILE_THRESHOLD = 0.90

#: Minimum added-line count for a file to be subject to the per-file guard.
#: 25 because task 3640's hot SKILL.md carries 23 added lines — floors of 0
#: and 10 reject that anchor, so 25 is the SMALLEST floor that passes, keeping
#: the guard as WIDE (as much veto power) as the anchors allow.  Below this a
#: small, frequently-edited prose file cannot veto an otherwise clean landing.
_EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES = 25

#: git's canonical empty-tree object.  Used as the diff base when an anchor
#: has no parent (a root commit), so added-line extraction never has to
#: special-case one.
_EMPTY_TREE_SHA = '4b825dc642cb6eb9a060e54bf8d69288fbee4904'

#: Upper bound on GitOps._effect_probe_memo (task 3116 b5).  A main HEAD
#: advance already invalidates every live entry at once — they all share one
#: main sha by construction — so this cap only bites while HEAD sits still and
#: distinct candidate commits keep arriving.  256 is far above the handful of
#: landing candidates any single tick considers, and bounds the dict for a
#: process that holds ONE GitOps for its whole lifetime.
_EFFECT_PROBE_MEMO_MAX_ENTRIES = 256

#: Failure codes that report a SUBPROCESS problem rather than a repository
#: fact, and so are never memoized (task 3116 b5).  Caching one would pin a
#: spurious effect-absent verdict for the life of the current HEAD; because
#: the condition is ABSORBING (byte-identity, once broken, is never restored)
#: that is not a self-healing re-check on the next tick but a guaranteed
#: spurious full dispatch — plan/verify/review plus a task_failure escalation.
#: Only verdicts derived from repository CONTENT are cached.
_EFFECT_PROBE_TRANSIENT_FAILURES = frozenset({
    'unresolvable_commit',
    'merge_base_unresolved',
    'touched_enumeration_failed',
    'diff_failed',
    'main_sha_unresolved',
})

#: How long GitOps._lookup_merge_marker may reuse its marker index without
#: re-resolving main's sha.  The staleness check is one `git rev-parse`, and
#: `git rev-parse main` was measured at ~29ms on the dark-factory repo — paid
#: once per CANDIDATE (~721 branch-absent candidates on a scheduler tick) that
#: is ~21s of pure subprocess, which would eat the entire latency budget this
#: index exists to reclaim.  A short recheck window collapses that to one or
#: two calls per tick.
#:
#: Reusing a marginally stale index is SAFE IN ONE DIRECTION, which is what
#: makes this sound rather than merely cheap: git history is append-only here,
#: so an index built at an older main sha can only LACK markers that landed
#: since — it can never contain a marker that is not on main.  A missing marker
#: makes find_merge_marker return None, which is exactly its behaviour on a
#: genuine miss: the gate declines to auto-done and the task dispatches
#: normally, and the next tick sees the rebuilt index.  The failure mode is
#: therefore a one-tick delay in an auto-done that has never once fired in
#: production, not a false positive that could mark unlanded work complete.
_MERGE_MARKER_INDEX_RECHECK_SECS = 2.0


#: The ``git log`` output shape :func:`_merge_markers_by_branch` parses.
_MERGE_MARKER_LOG_FORMAT: tuple[str, ...] = ('-z', '--format=%H%x1f%s')


def _merge_markers_by_branch(log_output: str, main_branch: str) -> dict[str, str]:
    """Map each branch to its marker sha, from ``git log`` run with
    :data:`_MERGE_MARKER_LOG_FORMAT`.  ``git log`` walks newest-first, so
    ``setdefault`` keeps the most recent marker of a branch merged more than
    once (measured: ``task/958``, ``task/924`` and ``task/791`` each twice).

    A marker's SUBJECT is exactly a landing into *main_branch*, read by
    ``shared/src/shared/merge_subject.py::parse_merge_subject``, so a body
    quote, a ``Revert "..."`` subject or a suffixed subject is not a marker
    (task 5765).
    """
    markers: dict[str, str] = {}
    for record in log_output.split('\0'):
        sha, _, subject = record.partition('\x1f')
        match parse_merge_subject(subject):
            case MergeSubject(branch=branch, main_branch=target) if target == main_branch:
                markers.setdefault(branch, sha.strip())
    return markers


@dataclass(frozen=True)
class CommitEffectProbe:
    """Result of :meth:`GitOps.describe_commit_effect_in_main` (task 3116).

    The DIAGNOSTIC form of the effect check that
    :meth:`GitOps.commit_effect_present_in_main` reduces to a bare bool.
    Both come from ONE implementation — the bool method is a one-line
    wrapper over this probe's ``present`` — so a verdict and the facts
    that explain it can never drift apart.

    This exists because the bool alone cost days of misdiagnosis twice:
    an ``effect_absent`` escalation could say THAT the cited commit's
    effect was gone but never WHICH path had moved, so a clean landing
    whose branch merely co-touched a hot shared file read identically to
    a genuine revert.  Naming the diverged path resolves both reported
    instances in one line.

    Fields
    ------
    present:
        The verdict — True iff the commit's effect is still present at
        main HEAD.  Byte-identical in meaning to
        ``commit_effect_present_in_main``'s return value.
    diverged_paths:
        The touched paths that no longer match main HEAD, in git's own
        order.  Since task 3116 part (b) this is a pure DIAGNOSTIC and is
        populated on ``present=True`` verdicts too — byte-level divergence
        no longer decides anything, because 95.4% of the merge corpus
        breaks byte-identity while the deliverables sit untouched at main.
        It is retained because it is the single most legible line in an
        escalation: it names the co-touched hot file in both reported
        instances, letting a reader tell skew from a revert at a glance.
        Paths are resolved with ``-z``/``core.quotePath=false`` and so
        are byte-faithful — never git's quoted ``caf\\303\\251.py``
        rendering, which would mislead a human reading the escalation
        this feeds.
    anchor_sha:
        The commit the comparison actually ran against — the commit
        itself for a non-merge, and for a merge the non-first parent
        under examination (the FAILING one when a parent fails, the last
        one checked on success).  Recorded because a merge citation's
        effect is judged against a parent, not against the sha the
        caller passed, and an escalation naming paths from the wrong
        commit is worse than one naming none.  None when resolution
        failed before any anchor was established.
    failure:
        Why ``present`` is False, or None when it is True.  The vocabulary
        is exhaustive:

        - ``None`` — the effect is present (``present=True``).
        - ``'effect_not_survived'`` — the decisive verdict since task 3116
          part (b): the anchor's added lines do not survive at main to the
          measured thresholds (aggregate below
          ``_EFFECT_SURVIVAL_AGGREGATE_THRESHOLD``, or some file at or
          above the added-lines floor below the per-file threshold).  The
          survival fields below carry the numbers behind it.
        - ``'vacuous_effect_absent'`` — a path contributing NO added
          lines failed its own shape's arm (task 3116 b3): a deletion was
          undone, a rename reverted, or a binary/rename blob no longer
          matches.  Distinct from ``'effect_not_survived'`` so a rendered
          escalation can never imply a survival ratio that was never
          computed.  Carries ``vacuous_paths``.
        - ``'paths_diverged'`` — retained for the residual case where
          byte-identity is broken but neither arm could reach a decision.
          Note it no longer means "the effect is gone": for any path that
          added lines, divergence is now reported through
          ``diverged_paths`` on PRESENT verdicts too.
        - ``'unresolvable_commit'`` — ``git rev-list --parents`` errored
          or returned nothing (e.g. the sha does not resolve).
        - ``'merge_base_unresolved'`` — a merge parent's ``git merge-base``
          call errored or returned empty.
        - ``'touched_enumeration_failed'`` — the touched-set diff
          (``diff --name-only`` / ``diff-tree``) errored.
        - ``'empty_branch_merge'`` — a merge parent nets ZERO content
          against its own fork point, so there is no deliverable to
          confirm on main.  Fail-safe False, deliberately unlike the
          non-merge empty-touched-set case, which stays True (task 2500).
        - ``'diff_failed'`` — the terminal comparison against main errored
          for a reason other than "paths differ".
        - ``'main_sha_unresolved'`` — ``git rev-parse <main_branch>``
          errored or returned nothing, so there is no HEAD to compare
          against and no key to memoize under (task 3116 b5).

        ``'paths_diverged'`` and ``'diff_failed'`` are separated on
        purpose: the pre-3116 code folded rc==1 (paths genuinely differ)
        and rc>1 (git errored) into one indistinguishable False even
        though its own docstring claimed to separate them.

    Survival fields (task 3116 part b)
    ----------------------------------
    All are None/0 when survival was not measured — i.e. when resolution
    failed before the terminal stage, or every touched path was vacuous.
    They are populated on PRESENT verdicts as well as absent ones, so an
    escalation can state the ratio it actually measured rather than
    asserting a conclusion it cannot support.

    aggregate_survival:
        Fraction of the anchor's added lines (across all touched paths)
        still present at main.  The primary unit: it strictly dominates
        per-file-minimum at every swept threshold.
    added_lines_total:
        Denominator of ``aggregate_survival`` — how many added lines the
        ratio was measured over.  A ratio without its denominator invites
        the reader to over-trust a 3-line sample.
    worst_guarded_path / worst_guarded_survival:
        The GUARDED file (at or above the added-lines floor) with the
        lowest survival, and its ratio.  None when no touched file met the
        floor.  This is what names a reverted deliverable that a healthy
        aggregate would otherwise hide.
    aggregate_threshold / per_file_threshold / per_file_min_added_lines:
        The constants actually applied, recorded alongside the result so a
        rendered escalation is self-explaining and a later retune is
        visible in the output rather than silent.
    vacuous_paths:
        Touched paths decided by the VACUOUS arm rather than by line
        survival — those contributing zero added lines, where an
        added-lines test is trivially true.  On a
        ``'vacuous_effect_absent'`` verdict these are the paths that
        FAILED; the arm short-circuits on the first, so it names the
        offender, not the whole vacuous set.
    """
    present: bool
    diverged_paths: tuple[str, ...] = ()
    anchor_sha: str | None = None
    failure: str | None = None
    aggregate_survival: float | None = None
    added_lines_total: int = 0
    worst_guarded_path: str | None = None
    worst_guarded_survival: float | None = None
    aggregate_threshold: float | None = None
    per_file_threshold: float | None = None
    per_file_min_added_lines: int | None = None
    vacuous_paths: tuple[str, ...] = ()


class ConflictProbe(NamedTuple):
    """Result of merge_tree_conflicts — a lightweight, tuple-destructurable probe.

    Fields
    ------
    clean:
        True  → branch_head would merge onto base_tip without conflicts.
        False → at least one file conflict was detected.
    conflicted_paths:
        Paths of conflicting files (relative to repo root).  Empty when clean.

    As a NamedTuple, supports both named-field access and tuple destructuring::

        probe = await git_ops.merge_tree_conflicts(base_tip, branch_head)
        # named-field access:
        if probe.clean: ...
        # tuple-destructuring (PRD §5.2 contract):
        clean, paths = probe
    """

    clean: bool
    conflicted_paths: list[str]


class GitQueryFailed(RuntimeError):
    """A read-only git lookup could not answer, as distinct from answering "none"."""


class CitationPatternInvalid(ValueError):
    """A citation lookup's pattern does not render for its task id, or is not a valid Python ``re``: a caller's error, not git's."""

    def __init__(self, pattern: str) -> None:
        super().__init__(
            f'citation pattern does not render for the task id or is not a valid Python re; raising: {pattern!r}'
        )
        self.pattern = pattern


async def _none_if_query_failed(lookup: Awaitable[str | None]) -> str | None:
    """Await a checked lookup and read :class:`GitQueryFailed` as no answer (the fail-safe twins)."""
    try:
        return await lookup
    except GitQueryFailed:
        return None


class WorktreeMissing(FileNotFoundError):
    """Raised when a subprocess cannot start because its ``cwd`` does not exist.

    The orchestrator races against humans who may delete a task's worktree
    out-of-band.  When that happens, ``asyncio.create_subprocess_exec`` raises
    a generic ``FileNotFoundError`` whose ``.filename`` is the missing
    directory.  We re-raise as this typed exception so callers can distinguish
    a missing worktree (recoverable: task may already be done) from a missing
    binary (real bug).
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        super().__init__(f'Worktree missing: {self.path}')


class InteractiveWorktreeLimitError(Exception):
    """Raised by create_interactive_worktree when the _iact-* cap is reached.

    REJECT policy (task 2010 design decision): rather than evicting an idle
    interactive worktree, creation is simply refused once the on-disk
    ``_iact-*`` count under ``worktree_base`` reaches
    ``config.max_interactive_worktrees``.  Evict-oldest-idle would require
    TTL/idle discrimination that belongs to the δ reaper, not this primitive.
    Raised BEFORE any git operation — callers must free a slot (the β release
    verb, a direct ``git worktree remove``, or the δ reaper) and retry.

    The count is raw on-disk ``_iact-*`` directory names under
    ``worktree_base`` — it is NOT cross-checked against ``git worktree
    list``, so a stale/unregistered ``_iact-*`` directory (e.g. left behind
    by a crashed create, before self-heal removes it on its own next
    attempt) occupies a cap slot too.  Reclaiming those is the δ reaper's
    job, not this primitive's.
    """


class EphemeralWorktreeError(Exception):
    """Raised by :meth:`GitOps.ephemeral_worktree` when ``git worktree add``
    fails on every retry attempt (task θ, verify-plan PRD).

    Raised BEFORE the context manager yields, so the caller's ``async with``
    body never runs and no cleanup ``git worktree remove`` is issued (the
    add never succeeded, so there is nothing registered to remove) — mirrors
    :class:`InteractiveWorktreeLimitError`'s raise-before-any-git-op
    contract.  Callers should catch this and fall back to their existing
    fail-safe behavior (e.g. the main-tip probes in verify.py return their
    established sentinel and log a warning).
    """


class WarmSeedUnavailable(EphemeralWorktreeError):
    """A warm-required ephemeral worktree could not be CoW-seeded; raised before the body runs, with the worktree already removed."""


class WarmLaneRequeue(Exception):
    """Base class for warm-lane failures that should requeue (not block + L1).

    Raised by :meth:`GitOps.create_worktree` when warm_lane_pool is enabled
    and the pool cannot allocate a seeded lane for a transient reason.
    Callers (workflow.run()) should return :attr:`WorkflowOutcome.REQUEUED`
    rather than letting this propagate to the broad ``except Exception`` handler.

    Subclasses:
        WarmLanePoolExhausted — all lanes ASSIGNED (backpressure).
        WarmLaneDiskPressure  — seed exited 75 (EX_TEMPFAIL, transient infra).
        WarmLanePoolHardDown  — warm base absent (host-scoped pool condition).
        WarmLaneSoftPressure  — θ proactive soft-floor throttle (task 2443,
            §9.5): pure backpressure/defer for a FRESH allocation, distinct
            from WarmLaneDiskPressure's exit-75 hard floor.
        WarmLaneReseedContaminated — fresh reseed failed verification: the
            lane still carries a prior occupant's commits (task 2854,
            data-integrity); requeue to re-acquire a DIFFERENT lane.
        WarmLaneLockTimeout — the bounded <lane_dir>.lock wait expired
            against a live holder (seed rc=124, task 4930); transient
            shared-resource contention.
        WarmLaneStealFailed — every reclaim-on-exhaustion steal this acquire
            attempted failed to provision (task 4930); pool pressure.
        WarmLaneLockContention — seed refused because another live consumer
            holds <lane_dir>.lock (seed exit 77); transient
            shared-resource contention, deliberately distinct from
            WarmLaneDiskPressure.
    """


class WarmLanePoolExhausted(WarmLaneRequeue):
    """All pool lanes are ASSIGNED; task must be requeued (backpressure).

    Scheduler should release the task and re-dispatch it when a lane frees up.
    """


class WarmLaneSoftPressure(WarmLaneRequeue):
    """θ proactive soft-floor throttle detected soft pressure for a FRESH
    allocation (task 2443, §9.5 inv.11) — pure backpressure/defer.

    Raised by :meth:`GitOps.create_worktree` when ``config.warm_lane_soft_floor``
    is enabled and :meth:`GitOps._warm_lane_soft_pressure_defer` reports soft
    disk pressure (rc=3), OR hard disk pressure (rc=75) while
    ``warm_lane_disk_guard`` is disabled (amendment, reviewer_comprehensive
    robustness — a gap-closing belt-and-suspenders for the soft-only
    configuration; see that method's docstring), for a branch with no lane
    already mapped to it (a reuse/live-requeue is never throttled this way).
    Distinct from :class:`WarmLaneDiskPressure` (ε's exit-75 hard floor):
    this is NEVER an escalation or a fault — it is deliberately weaker
    backpressure than the hard floor's requeue, and its disposition-table
    row sets ``counts_against_requeue_cap=False`` so it never contributes to
    a requeue-cap escalation.

    Note (amendment, reviewer_comprehensive robustness — confirmed intended
    per inv.11): a FRESH allocation under *sustained* soft pressure requeues
    indefinitely with no escalation — by design, this is pure backpressure,
    not a fault, so it must never itself trip an escalation path. The only
    operator-facing signal is the per-defer WARNING journal line (grep for
    ``warm_lane_soft_pressure`` / the θ soft-floor throttle message) and the
    ``warm_lane_soft_pressure (backpressure)`` disposition reason_prefix. A
    bounded consecutive-defer counter promoting to an info-level escalation
    would need to track state across dispatch/requeue cycles — that lives in
    the scheduler/harness layer, outside this task's locked module scope —
    so it is intentionally left as a possible future follow-up rather than
    implemented here.
    """


class WarmLaneDiskPressure(WarmLaneRequeue):
    """Seed exited 75 (EX_TEMPFAIL) — transient disk pressure / infra issue.

    Task should be requeued with a ``warm_lane_disk_pressure (transient infra)``
    block-reason annotation so the requeue is distinguishable from backpressure.
    """


class WarmLanePoolHardDown(WarmLaneRequeue):
    """Warm-lane CoW seed base is absent — a HOST-SCOPED pool condition
    (task 2061), not a per-task fault.

    Raised instead of a generic FAULT/RuntimeError so the workflow requeues
    (fail-open, inv.6) rather than escalating a per-task blocked+L1 — one
    dispatched task hitting this is symptomatic of a host-wide condition that
    would otherwise produce N identical escalations for N dispatched tasks.
    The scheduler's warm-base hard-down watchdog (see
    ``Scheduler._apply_warm_base_hard_down_watchdog``) is the PRIMARY
    defense (halts dispatch before any task attempts an acquire); this
    exception is defense-in-depth for any task already in flight when the
    base vanishes.  Task should be requeued with a
    ``warm_lane_pool_hard_down`` block-reason annotation.  Run
    reify/scripts/ensure-warm-base.sh to rebuild the base.
    """


class WarmLaneReseedContaminated(WarmLaneRequeue):
    """A fresh-reseed acquire (RECYCLE / CREATE_ONCE_FRESH) failed its
    post-reseed verification — the lane's branch is not at the base, still
    carrying a PRIOR occupant's retained commits (task 2854).

    A data-integrity / reseed-consistency FAULT, not transient backpressure:
    raised by :meth:`GitOps.create_worktree` instead of a generic
    FAULT/RuntimeError so the workflow REQUEUES (via the shared
    :class:`WarmLaneRequeue` base handler) to re-acquire a DIFFERENT lane
    rather than dispatch a task onto the stale tree.
    :meth:`GitOps.acquire_warm_lane` returns
    :attr:`WarmLaneUnavailable.RESEED_CONTAMINATED` for this condition and has
    already released the contaminated lane back to FREE — retaining the
    commit-bearing branch, so a re-grab of the SAME single-pool lane converges
    to the existing reattach→:class:`BranchResetError` block instead of a
    silent livelock.

    Unlike the transient WarmLaneDiskPressure / WarmLanePoolHardDown /
    WarmLaneSoftPressure rows, its disposition-table row sets
    ``counts_against_requeue_cap=True`` so a persistent/pathological
    contamination eventually trips the requeue-cap escalation — a loud human
    signal — instead of requeuing forever silently.
    """


class WarmLaneLockTimeout(WarmLaneRequeue):
    """:meth:`GitOps._seed_warm_lane` lost the bounded ``<lane_dir>.lock``
    wait to a live holder — seed rc ``124``
    (``_SEED_WARM_LANE_LOCK_TIMEOUT_RC``, flock's ``--conflict-exit-code`` for
    the ``_SEED_WARM_LANE_LOCK_WAIT_SECS`` wait).  Task 4930.

    **What produced it**: a concurrent GC reseed, a thin, or another seed
    already held that lane's lock for longer than the 30s wait.  The measured
    GC hold runs 25--88s (median ~34s) and ``reify-warm-lane-gc.timer`` fires
    every 15 min while a pass takes ~30 min, so passes overlap — this is an
    EXPECTED contention outcome under normal GC cadence, not an exotic one.

    **Lane state on exit**: untouched.  The seed script never ran (the lock
    guards its whole body), and :meth:`GitOps.acquire_warm_lane` has already
    released the lane back to FREE.

    **Why it requeues rather than blocks**: nothing about the requeued task
    caused a lock race, and the condition clears on its own the moment the
    holder finishes — the same shape as its
    :class:`WarmLaneDiskPressure` / :class:`WarmLaneSoftPressure` neighbours,
    so its disposition-table row likewise sets
    ``counts_against_requeue_cap=False``.  Before task 4930 rc=124 fell through
    to ``FAULT``, the one warm-lane discriminant that is not a
    :class:`WarmLaneRequeue`, so a lost lock race hard-BLOCKed the task at
    ``agent_invocations=0``.  Deliberately NOT :class:`WarmLaneDiskPressure`:
    exit-75 means disk, and a lock race implicates neither disk nor this task.
    """


class WarmLaneStealFailed(WarmLaneRequeue):
    """Every reclaim-on-exhaustion steal this acquire attempted failed to
    provision — or a retry attempt found no further eligible victim.
    Task 4930.

    **What produced it**: :meth:`GitOps.acquire_warm_lane`'s bounded
    steal-path retry stole up to ``_WARM_LANE_STEAL_MAX_ATTEMPTS`` DIFFERENT
    lanes via :meth:`GitOps._try_reclaim_lane_for` and each one failed with a
    lane-scoped sentinel (``FAULT`` / ``LANE_LOCK_TIMEOUT``).  The valve is the
    one acquisition route that hands out a lane WITHOUT validating its state:
    it takes whatever :meth:`WarmLanePool.reclaim_victim` re-keys — a
    quarantined lane with a conflicted index, a lane whose branch is already
    checked out at another worktree, a lane mid-GC-reseed.

    **Lane state on exit**: every attempted lane has already been released back
    to FREE by :meth:`GitOps._abort_lane_acquisition`, and the thief holds no
    assignment — no ASSIGNED leak.

    **Why it requeues rather than blocks**: this is the disposition the
    2026-08-29 incident's three born-at-L2 escalations (tasks 5711 / 5747 /
    6362) should have received.  All three were hostile-lane events on the
    steal path, and each stranded a task at BLOCKED + L1 with
    ``agent_invocations=0`` — a per-task escalation for a pool-level
    condition the task had no part in.

    Unlike the transient :class:`WarmLaneDiskPressure` /
    :class:`WarmLanePoolHardDown` / :class:`WarmLaneSoftPressure` rows, its
    disposition-table row sets ``counts_against_requeue_cap=True``: chronic
    pool pressure keeps producing hostile lanes, so this condition does NOT
    self-clear, and counting it preserves a bounded loud path (the requeue-cap
    escalation) in place of the per-task BLOCKED+L1 being removed — the task
    must not go from "always escalates" to "requeues forever in silence"."""


class WarmLaneLockContention(WarmLaneRequeue):
    """Another live consumer holds ``<lane_dir>.lock``: acquire's own bounded
    hold on it timed out before any route touched the lane, or seed exited 77,
    REFUSING to seed.

    See :func:`_seed_rc_to_unavailable` for the rc-77 contract and
    :data:`_SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG` for the opt-in flag that makes
    it reachable; on a lane whose script lacks that flag the refusal still
    exits 75 and still surfaces as :class:`WarmLaneDiskPressure`.  Distinct
    from that class deliberately: the requeue routing matches, the
    operator-facing signal must not.

    Transient SHARED-RESOURCE contention and never a fault of this task, so it
    requeues via the :class:`WarmLaneRequeue` base handler and its
    disposition-table row sets ``counts_against_requeue_cap=False`` — the
    :class:`WarmLaneDiskPressure` / :class:`WarmLanePoolHardDown` /
    :class:`WarmLaneSoftPressure` shape, deliberately NOT
    :class:`WarmLaneReseedContaminated`'s ``True`` (that is a per-task
    data-integrity fault; burning this task's requeue cap for someone else's
    lock hold would punish the wrong party).
    """


class WorktreeConflictError(RuntimeError):
    """Raised by :meth:`GitOps.commit` when the worktree has unresolved
    (unmerged-index) conflicts at commit time (esc-2128-8).

    All harness WIP-save auto-commits ('chore: save WIP before …') funnel
    through :meth:`GitOps.commit`.  Without this guard, a prior unresolved
    stash-pop (or any other operation that leaves ``UU``/``AA``/``DD``
    index entries) would be silently snapshotted VERBATIM — including any
    ``<<<<<<<``/``=======``/``>>>>>>>`` conflict markers left in the tree —
    by the unconditional ``git add -A`` + ``git commit``.

    Subclasses ``RuntimeError`` so existing ``RuntimeError``→blocked+L1
    routing (e.g. the requeue reuse path in ``create_worktree``) handles it
    for free without any change on that side; callers that need to
    distinguish this specific condition (e.g. the inter-iteration rebase
    path in ``workflow.run()``) can catch it explicitly.

    ``conflicted_paths`` carries the sorted list of paths reported by
    :meth:`GitOps._detect_unmerged_paths` at raise time.
    """

    def __init__(self, worktree: Path, conflicted_paths: list[str]):
        self.worktree = worktree
        self.conflicted_paths = conflicted_paths
        super().__init__(
            f'Refusing to commit in {worktree}: {len(conflicted_paths)} '
            f'unresolved conflict(s) in the index: '
            f'{", ".join(conflicted_paths[:10])}. Resolve the conflict(s) '
            f'(or abort the operation that caused them) before committing.'
        )


class GuardedStep(Enum):
    """The step a :class:`BranchResetError` refused; its value names it in the message."""

    REBASE = 'requeue/inter-iteration rebase'
    RESUME_ATTACH = 'resume attach'


class BranchResetError(RuntimeError):
    """Raised by :meth:`GitOps.rebase_preserving_task_commits` when a
    requeue/inter-iteration rebase would collapse a task branch to zero
    commits ahead of main, silently destroying committed work (RCA: task
    2403 — during merge-train churn around a frozen-prefix merge tip, this
    exact path reset task/2261 and task/2223 to that tip with zero commits
    ahead of main, wiping each task's WIP).

    ``git rebase <ref>`` (the ``rebase_onto_main`` primitive) reports
    success even when its result collapses the branch onto main (or an
    unrelated tip) — nothing about the primitive's return value
    distinguishes "clean rebase, work retained" from "branch silently
    zeroed". :meth:`GitOps.rebase_preserving_task_commits` adds the missing
    POST-CONDITION: if the branch carried commits beyond its rebase
    baseline before the rebase (*n_before* > 0) and carries none after —
    and that isn't just a patch-id dedup of work already applied there,
    see the guard method's docstring — the wipe is detected and a
    ``git reset --hard`` back to the pre-rebase HEAD is attempted before
    this is raised.

    Subclasses ``RuntimeError`` — like :class:`WorktreeConflictError` — so
    it flows to ``TaskWorkflow.run()``'s shared ``except Exception``
    handler, where a dedicated ``isinstance(e, BranchResetError)`` branch
    routes it to a targeted human escalation (``category='branch_reset'``,
    ``escalate_to_human=True``) rather than the generic
    ``'Workflow error:'`` steward-routed path.

    ``worktree``/``onto``/``pre_rebase_head``/``n_before`` carry the
    diagnostic context captured by the guard at raise time. ``restore_ok``
    (default ``True``, kept for back-compat with existing direct
    constructions e.g. in tests) records whether the recovery
    ``git reset --hard`` itself actually succeeded — when it did NOT, the
    work is not confirmed safe, and the message says so explicitly instead
    of asserting the pre-rebase HEAD was restored.

    ``step`` names what was refused.  :attr:`GuardedStep.RESUME_ATTACH` is
    raised by ``GitOps._reuse_warm_lane`` when re-attaching a resumed lane
    lost commits the branch carried (task 10991).  That attach has already
    run, so the message says it was undone, not refused; *pre_rebase_head* is
    the branch's entry tip, the commit restored, and *n_before* its commits
    over main.  Its restore is ``git reset --keep``, and only while the lane
    is on the branch (``orchestrator/src/orchestrator/lane_attach.py::restore_branch_tip``).
    """

    def __init__(
        self,
        worktree: Path,
        onto: str | None,
        pre_rebase_head: str,
        n_before: int,
        restore_ok: bool = True,
        *,
        step: GuardedStep = GuardedStep.REBASE,
    ):
        self.worktree = worktree
        self.onto = onto
        self.pre_rebase_head = pre_rebase_head
        self.n_before = n_before
        self.restore_ok = restore_ok
        self.step = step
        if step is GuardedStep.RESUME_ATTACH:
            lead = 'Undid' if restore_ok else 'Could not undo'
            loss = (
                f'it dropped commits the branch carried ({n_before} commit(s) '
                f'over main at its entry tip {pre_rebase_head})'
            )
            restored = f'the branch to its entry tip {pre_rebase_head}'
            why_not = "the lane was not on the branch or 'git reset --keep' refused"
        else:
            lead = 'Refusing'
            loss = (
                f'it would collapse the branch from {n_before} commit(s) over '
                f'main to 0 (onto={onto})'
            )
            restored = f'pre-rebase HEAD {pre_rebase_head}'
            why_not = "the recovery 'git reset --hard' itself failed"
        if restore_ok:
            restore_note = f'restored {restored}'
        else:
            restore_note = (
                f"FAILED TO RESTORE {restored} — {why_not}, so the task's "
                f'work may still be lost from the worktree; recover '
                f'manually from git reflog before proceeding'
            )
        super().__init__(f'{lead} {step.value} in {worktree}: {loss}; {restore_note}')


class StackRecordUnconfirmed(RuntimeError):
    """A branch :meth:`GitOps.create_worktree` stacked on a commit is in place,
    but the stack-base ledger does not answer that commit, so no later reader
    could tell the branch's own commits from its base's."""

    def __init__(self, full_branch: str, expected_base: str, read_back: StackBaseRead) -> None:
        self.full_branch = full_branch
        self.expected_base = expected_base
        self.read_back = read_back
        super().__init__(
            f'{full_branch} is stacked on {expected_base}, but its stack-base record '
            f'reads back {read_back.state} {read_back.base}'
            f'{f" ({read_back.detail})" if read_back.detail else ""}'
        )


class _ParkedBranchStranded(RuntimeError):
    """A quarantine move failed after its branch was renamed aside, and git refused the rename back."""

    def __init__(self, parked_branch: str, move_error: Exception):
        self.parked_branch = parked_branch
        super().__init__(
            f'{move_error}; the branch could not be renamed back, so the work '
            f'is stranded on {parked_branch}'
        )


def _stranded_branch(error: Exception) -> str | None:
    """The parked ref a failed quarantine move left its work on, or None when it left none."""
    return error.parked_branch if isinstance(error, _ParkedBranchStranded) else None


class MergeVerifyLeaseHeld(RuntimeError):
    """Raised by :meth:`GitOps.reset_persistent_merge_worktree` when a
    DIFFERENT live process holds the merge-verify lease (task 2315, BUG 1).

    Incident: the persistent ``_merge-verify`` worktree was clobbered (a
    reset-in-place ``git reset --hard`` or a create-once stale-dir
    ``shutil.rmtree``) while a verify was still running in it, racing the
    in-flight build out from under itself. The merge-verify flock +
    holder-pgid lease (task 2306) already records who is running a verify
    there — this guard refuses to reset when that lease is held by a pgid
    other than our own (fail-CLOSED). Lease *detection*
    (:meth:`GitOps._merge_verify_lease_active`) is fail-OPEN — a stale,
    dead, or unreadable holder is never treated as held — so this guard can
    never permanently wedge a legitimate reset.

    A caller hitting this should back off and retry once the in-flight
    verify completes and releases the lease.
    """

    def __init__(self, warm_path: Path, holder_pgid: int | None):
        self.warm_path = warm_path
        self.holder_pgid = holder_pgid
        super().__init__(
            f'Refusing to reset persistent merge worktree {warm_path}: '
            f'merge-verify lease is held by a different live process '
            f'(holder pgid={holder_pgid}, self pgid={os.getpgrp()})'
        )


class MergeVerifyLeaseContended(RuntimeError):
    """Raised when the shared merge-verify ``<lane_dir>.lock`` stays contended
    past a bounded wait, so the caller must DEFER rather than proceed
    unprotected.

    TWO raise sites, both on the SAME lock inode with the SAME correct
    response:

    * :meth:`GitOps.merge_verify_lease` — the verify-span lease (task 2828,
      limb 2).  Before that task a contended flock
      (``acquire_merge_verify_flock``'s bounded wait timing out) made the
      lease yield WITHOUT recording a lease — the local verify then ran 1--2h
      fully UNPROTECTED, so a concurrent reseed/thin/gc could clobber its
      working tree mid-run.
    * :meth:`GitOps.reset_persistent_merge_worktree` — the warm-swap RESET's
      own acquire, reached via ``_acquire_warm_verify_worktree`` (task 3003).
      Here the raise means the warm worktree was NEVER touched (fail-CLOSED,
      the tree is left exactly as the holder found it) — NOT that a verify ran
      unprotected.  It fires BEFORE any verify is dispatched at all.

    Both propagate to the merge worker's requeue seam
    (``VerifyDispatcher.run_inflight_verify``), which DEFERS the dispatch — re-queued to try
    again later — instead of resolving a ``MergeOutcome('blocked')``.  That
    placement matters: a blocked resolution here would carry a DETERMINISTIC
    reason string, producing an identical ``merge_outcome_signature`` on every
    attempt and tripping workflow.py's ``consecutive_merge_thrash`` ladder into
    a false-positive human escalation.

    Modeled on :class:`MergeVerifyLeaseHeld` (a RuntimeError carrying lock
    context). Its workflow_types disposition row (REQUEUE,
    ``counts_against_requeue_cap=False``) mirrors MergeVerifyLeaseHeld's — a
    contended lane is a transient "come back later," not a task failure.

    The message states only what was OBSERVED — the lock, the wait, the
    acquire, and the refusal to proceed — never what the caller will do next
    (task 3003 amend, reviewer_comprehensive error_message_accuracy).  The
    disposition is NOT a property of this exception: the merge worker defers and
    re-queues (and logs so itself), while ``cli.py``'s ``verify-merge`` lets the
    same raise propagate as a TERMINAL bail — "deferring this dispatch" would
    tell that operator the exact opposite of what just happened.

    Args:
        lock_path: The contended ``<lane_dir>.lock``.
        wait_secs: The bounded wait that elapsed before giving up.
        operation: Name of the acquire that contended, so an operator log says
            WHICH one lost the race.  Defaults to the task-2828 lease acquire
            (the original raiser), so the ``(lock_path, wait_secs)`` positional
            signature keeps working unchanged for every existing caller and
            test.  ONE message template, not one per raiser: nothing matches on
            the wording (only on ``lock_path``/``wait_secs``), so a second
            f-string would be duplication whose only real effect is letting the
            two variants drift (task 3003 amend, reviewer_comprehensive
            simplification).
        protected_path: Optional tree the refusal is protecting, named in the
            message when given.  The reset's replaced bare ``RuntimeError`` said
            "refusing to mutate {warm_path} unprotected"; this keeps that one
            piece of context — WHICH tree was being guarded — which the lock
            path alone does not convey.
        holder_facts: Optional already-rendered kernel-holder attribution
            (task 3081), appended verbatim.  Attributing reify ``esc-5548-5``
            took manual ``/proc/locks`` + ``stat -c %i`` forensics across a
            roughly three-hour fleet stall; naming the holder costs nothing once
            :func:`~orchestrator.verify_cancel.lane_lock_holder_pids` exists and
            honours the structured-facts-at-failure invariant.  Rendered by the
            raise site rather than here so this class stays a pure carrier and
            performs no I/O in a constructor.  Still ONE template: the facts are
            an appended clause, not a second message.
    """

    def __init__(
        self,
        lock_path: Path,
        wait_secs: float,
        *,
        operation: str = 'the merge-verify lease acquire',
        protected_path: Path | None = None,
        holder_facts: str | None = None,
    ):
        self.lock_path = lock_path
        self.wait_secs = wait_secs
        self.operation = operation
        self.protected_path = protected_path
        self.holder_facts = holder_facts
        _protecting = (
            f' (protecting {protected_path})' if protected_path is not None else ''
        )
        _facts = f'; {holder_facts}' if holder_facts else ''
        super().__init__(
            f'merge-verify lane lock {lock_path} still contended after a '
            f'{wait_secs}s bounded wait during {operation}{_protecting} — '
            f'refusing to proceed unprotected{_facts}'
        )


class LaneLockSelfOwnedLeak(MergeVerifyLeaseContended):
    """Raised when the contended ``<lane_dir>.lock`` is held by an fd in THIS
    process that nothing will ever release — a SELF-OWNED LEAK, not contention
    (task 3081; PRD ``plans/warm-lane-infra-repatriation-prd.md`` §D8/B13).

    Incident anchor: reify ``esc-5548-5``.  A cancelled
    :func:`asyncio.to_thread` acquire won the flock after its awaiting coroutine
    had already gone away, so the fd was discarded unreleased and the lane lock
    stayed held until process exit.  Three tasks then blocked behind one
    identical ``merge_outcome_signature``, and because the symptom was
    indistinguishable from ordinary contention nothing surfaced until an
    unattended restart roughly three hours later.  Kernel forensics — by hand,
    at the time — read ``/proc/locks`` and inode-matched
    ``FLOCK ADVISORY WRITE 588232 07:1d:4300647613`` against
    ``_merge-verify.lock``.  This class is that diagnosis, made automatic.

    Explicitly NOT either neighbouring case:

    * NOT foreign contention.  A reify ``flock(1)``, a ``verify-merge`` CLI
      subprocess, or another orchestrator holding the lane is healthy, and stays
      on the plain :class:`MergeVerifyLeaseContended` fail-closed path.
    * NOT DF 3003's long-holder case.  A genuine live verify holding the lane
      past the bounded wait is contention too; it defers quietly rather than
      raising this.

    IS-A :class:`MergeVerifyLeaseContended`, and payload-compatible with it.
    That is load-bearing, not taxonomy: both merge-worker consumers
    (``merge_queue.py``'s cross-check fail-safe and its bounded contended-defer
    arm) are isinstance-based on the parent, so a standalone type would fall
    through to the generic ``except Exception`` → ``MergeOutcome('blocked')``
    with a DETERMINISTIC reason string — an identical
    ``merge_outcome_signature`` on every attempt, tripping ``workflow.py``'s
    ``consecutive_merge_thrash`` ladder into precisely the false-positive human
    escalation DF 3003 was chartered to stop.  ``operation`` and
    ``protected_path`` are forwarded, and the message keeps both of the parent's
    contractual properties (it names the protected tree; it never says
    "deferring", since this raise also reaches ``cli.py``'s ``verify-merge``
    where it is a TERMINAL bail).

    Detection is REPORT-ONLY — the leaked fd is deliberately not released.  B12
    (the shielded acquire) is the mechanism that guarantees the hold ends; this
    is the backstop diagnosis for any residual path.  Blind-releasing an fd
    whose true owner we could not identify would risk yanking the lock out from
    under a live in-process span whose registration we failed to observe,
    converting a diagnosable stall into a silent tree clobber — the exact
    failure class the lane lock exists to prevent.

    Args:
        lock_path: The leaked ``<lane_dir>.lock``.
        wait_secs: The bounded wait that elapsed before giving up.
        holder_pids: Kernel-reported FLOCK holders of that lock's inode; our own
            pid is among them, which is what makes this a leak.
        self_pid: This process's pid.
        self_pgid: This process's pgid — the corroborating fact the holder-pgid
            rendezvous would have carried had the orphaned acquire ever
            completed (it writes the rendezvous only AFTER the acquire returns,
            which is exactly why a pgid-only check cannot see this fault).
        operation: Forwarded to the parent — WHICH acquire hit the leak.
        protected_path: Forwarded to the parent — the tree being guarded.
        holder_pgid: The recorded rendezvous pgid at detection time, or ``None``
            when unset.  ``None`` is the expected reading for a genuine leak and
            is stated in the message so an operator can tell "nothing recorded"
            from "recorded but dead".
    """

    def __init__(
        self,
        lock_path: Path,
        wait_secs: float,
        *,
        holder_pids: Iterable[int],
        self_pid: int,
        self_pgid: int,
        operation: str = 'the merge-verify lease acquire',
        protected_path: Path | None = None,
        holder_pgid: int | None = None,
    ):
        self.holder_pids = list(holder_pids)
        self.self_pid = self_pid
        self.self_pgid = self_pgid
        self.holder_pgid = holder_pgid
        super().__init__(
            lock_path,
            wait_secs,
            operation=operation,
            protected_path=protected_path,
            holder_facts=(
                f'SELF-OWNED LEAK — this process (pid={self_pid}, pgid={self_pgid}) '
                f'is itself among the kernel FLOCK holders {self.holder_pids} of '
                f'that lock, with no in-process hold registered and no live '
                f'merge-verify lease (recorded holder pgid={holder_pgid}): an '
                f'earlier acquire in this process leaked its fd, and nothing will '
                f'release it before process exit'
            ),
        )


# ---------------------------------------------------------------------------
# In-process held-lane-lock registry (task 3081, D8/B13 layer 2)
#
# Layer (1) of the leak predicate — "is our pid among the kernel's FLOCK
# holders" — cannot tell a LEAKED fd from a LIVE one, because both are held by
# this process.  This registry is the discriminator: every in-process lane-lock
# acquire records its fd here and every release forgets it, so a lock the kernel
# attributes to us with NO entry here is held by an fd no code path owns.
#
# Keyed on ``(st_dev, st_ino)``, NOT on a path string, so that layers (1) and
# (2) agree on what "the same lock" means.  Layer (1) inode-matches /proc/locks
# against os.stat(lock_path) (see lane_lock_holder_pids, which explains why the
# kernel's lock table leaves no other choice), while a lane lock FILE can be
# unlinked and recreated at the same path while an fd still holds the OLD inode
# — remove_merge_worktree_guarded does exactly that on every tree-gone outcome,
# unlinking the lock path inside its finally while the fd is still registered.
# A path-keyed registration could then be consulted for a DIFFERENT inode now
# living at that path, masking a genuine leak.  The registered identity is read
# from os.fstat(fd) — the inode the fd actually holds — which no later
# unlink/recreate can invalidate.
#
# Completeness is what makes layer (2) sound, so all three in-process acquire
# sites register: both leases (via _acquire_lane_flock_off_thread) and
# remove_merge_worktree_guarded's sub-millisecond sync acquire.  That last one
# is ephemeral-lane-only and would almost never overlap — but
# merge_verify_lease(lane_dir=...) can be handed an ephemeral lane (the DF 2822
# per-land cross-check), so the inodes CAN coincide, and a false leak report is
# a loud human escalation that must not be reachable from a legitimate hold.
#
# Asymmetric by design: a MISSED forget can only mask a real leak (a false
# negative, degrading to today's behaviour), whereas a missed register would
# libel a healthy hold.  When in doubt, register — hence the ``None`` identity
# below, which reads as "a hold whose inode could not be determined" and
# suppresses detection rather than risking the accusation.
# ---------------------------------------------------------------------------

#: fd -> ``(st_dev, st_ino)`` of the lane lock it holds, for every lane lock
#: currently held by this process.  A ``None`` value means "held, but its inode
#: could not be read"; see :func:`_lane_lock_held_in_process` for why that masks
#: rather than accuses.
_HELD_LANE_LOCK_FDS: dict[int, tuple[int, int] | None] = {}

#: Guards :data:`_HELD_LANE_LOCK_FDS`.  A plain ``threading.Lock`` and not an
#: asyncio primitive: registration happens on ``asyncio.to_thread`` WORKER
#: THREADS (that is the whole point of the off-thread acquire), so the mutation
#: is genuinely cross-thread, not merely cross-coroutine.
_HELD_LANE_LOCK_FDS_LOCK = threading.Lock()


def _lane_lock_identity(lock_path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of *lock_path*, or ``None`` if it cannot be stat'ed.

    The SAME identity :func:`~orchestrator.verify_cancel.lane_lock_holder_pids`
    inode-matches ``/proc/locks`` against, so layers (1) and (2) of the leak
    predicate cannot disagree about which lock is under discussion.  Matching on
    the inode also subsumes what the old resolved-path comparison bought (a lane
    reached through a symlinked ``worktree_base`` and the same lane reached
    directly stat to one inode) without the per-call ``Path.resolve()``.
    """
    try:
        st = os.stat(lock_path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _register_held_lane_lock(fd: int, lock_path: Path) -> None:
    """Record *fd* as a LIVE in-process hold of *lock_path*'s inode.

    The identity is read from the FD (``os.fstat``) rather than from
    *lock_path*, so a later unlink/recreate at that path cannot silently
    re-point this registration at an inode the fd does not hold.  *lock_path* is
    only the fallback for the (practically unreachable) case of an fd that
    cannot be fstat'ed; when neither can be read the hold is registered with an
    unknown identity, which masks rather than accuses.
    """
    try:
        st = os.fstat(fd)
        identity: tuple[int, int] | None = (st.st_dev, st.st_ino)
    except OSError:
        identity = _lane_lock_identity(lock_path)
    with _HELD_LANE_LOCK_FDS_LOCK:
        _HELD_LANE_LOCK_FDS[fd] = identity


def _release_and_forget_held_lane_lock(fd: int) -> None:
    """Drop *fd*'s kernel flock and its registration ATOMICALLY.

    Atomicity is the point, because BOTH orderings are wrong on their own:

    * **forget, then release** leaves a window in which the kernel still
      attributes the flock to this pid (layer 1 true) while the registry no
      longer records it (layer 2 false).  A concurrent same-process acquire
      whose bounded wait has just expired — e.g.
      :meth:`GitOps.reset_persistent_merge_worktree`, which proceeds past
      :meth:`GitOps._merge_verify_lease_active` when the holder shares our pgid
      — would then report a FALSE self-owned leak against a perfectly healthy
      hold.  That is a loud, human-escalating event.
    * **release, then forget** closes the fd first, and the fd NUMBER can be
      handed straight back out by another thread's ``open`` before the pop
      lands; the pop would then erase a different, LIVE registration — the same
      libel, one step removed.

    Holding :data:`_HELD_LANE_LOCK_FDS_LOCK` across both closes each window:
    :func:`_lane_lock_held_in_process` and :func:`_register_held_lane_lock` take
    the same lock, so an observer sees either "registered and the kernel holds
    it" or "not registered and the kernel does not" — never the inconsistent
    middle, and no reused fd can be registered inside the critical section.
    Both operations are non-blocking syscalls (``LOCK_UN`` + ``close``), so the
    section stays sub-millisecond.

    Idempotent, so a double release is harmless.  Must run on EVERY release,
    including the orphan-callback release, or a reused fd number could later be
    mistaken for a live hold.
    """
    with _HELD_LANE_LOCK_FDS_LOCK:
        release_merge_verify_flock(fd)
        _HELD_LANE_LOCK_FDS.pop(fd, None)


def _lane_lock_held_in_process(lock_path: Path) -> bool:
    """True iff some live in-process hold is registered for *lock_path*'s inode.

    Compares ``(st_dev, st_ino)`` rather than path strings, so this agrees with
    both the kernel-side matching in :func:`lane_lock_holder_pids` and the
    identity captured at register time.

    Answers ``True`` whenever the truth is genuinely UNKNOWN — the path cannot
    be stat'ed, or some registered hold's inode could not be read.  This
    function exists only to VETO leak reports, and the module's asymmetry says
    an unidentifiable hold must mask a report, never provoke one.  An EMPTY
    registry is unambiguous and still answers ``False``, which is the reading
    the genuine-leak case depends on.
    """
    target = _lane_lock_identity(lock_path)
    with _HELD_LANE_LOCK_FDS_LOCK:
        held = set(_HELD_LANE_LOCK_FDS.values())
    if not held:
        return False  # nothing at all is held in-process — unambiguous
    if target is None or None in held:
        return True  # unidentifiable: refuse to accuse a possibly-live hold
    return target in held


#: Bound on how long a contended-raise path RE-READS an EMPTY kernel holder
#: set before degrading (task 3783).  Two-sided derivation, both halves load-
#: bearing — see :func:`_settled_lane_lock_holder_pids` for the full statement.
#: Deliberately NOT the test side's ``_LANE_LOCK_STRICT_READ_SECS = 2.0``
#: despite retrying the same read class: 2.0 would breach the pytest-timeout
#: ceiling for every consumer that drives a contended raise inside
#: ``foreign_lane_lock_holder``.
_LANE_LOCK_HOLDER_SETTLE_SECS: float = 0.5

#: Gap between re-reads inside the settle bound.  A ``/proc/locks`` read is
#: microsecond-scale, so this is chosen to give the bound ~25 attempts rather
#: than to pace the kernel.
_LANE_LOCK_HOLDER_SETTLE_INTERVAL_SECS: float = 0.02


async def _settled_lane_lock_holder_pids(
    lock_path: Path,
    *,
    timeout: float | None = None,
    interval: float | None = None,
) -> list[int]:
    """Read *lock_path*'s kernel FLOCK holders, re-reading past a LOSSY empty.

    For the two acquire-TIMEOUT sites only (:meth:`GitOps.merge_verify_lease`
    and :meth:`GitOps.reset_persistent_merge_worktree`).  Both used to read the
    kernel lock table exactly ONCE there and feed that snapshot to a predicate
    and a message; this adds a read POLICY on top of the reader, the way
    :func:`~orchestrator.verify_cancel.lane_lock_holder_pids` is itself a thin
    policy wrapper over ``lane_lock_holder_pids_strict``.

    TWO LAYERS, NOT A DUPLICATE OF ONE (task 4227 — read this before deleting
    either).  They answer DIFFERENT questions on DIFFERENT time scales:

    * READER layer (``lane_lock_holder_pids``, MICROSECONDS, never sleeps) —
      recovers a record the CHUNKED READ dropped.  It reads the table K times
      back-to-back and returns the union, so it heals a lossy read of a SINGLE
      instant.  It applies to every consumer of the reader, unconditionally
      and by construction.
    * SETTLE layer (THIS helper, 0.5s, sleeps) — asks something no re-read of
      one instant can answer: did the holder genuinely RELEASE between the
      acquire timeout and the probe?  That is a question about the passage of
      TIME, which is why its trigger is emptiness and why it stays after the
      reader is fixed.

    The reader layer strictly shrinks how often this one is reached — the very
    first read below is now a K-read union, so a lossy read no longer starts a
    0.5s poll by itself — and it hardens each of the ~25 iterations that a
    genuinely empty table still costs.  It cannot REPLACE this layer: deleting
    this helper as redundant would restore the "an empty read contradicts the
    timeout that produced it" gap.  Deleting the reader's confirm loop would
    re-expose both layers' reads AND the two ``holder_pids is None`` branches
    below, which never had a settle layer — though be accurate about those
    two: no production call site takes them (both acquire-timeout sites pass
    *holder_pids* explicitly), so they are a test-reached seam whose tolerance
    is inherited, not a live production exposure.

    WHAT IT ABSORBS.  ``/proc/locks`` is a seq_file the kernel serves one PAGE
    per ``read(2)`` regardless of the caller's buffer (a 13062-byte table took
    4 reads even for a 1 MiB request), and each read restarts the per-CPU
    lock-list walk from a POSITIONAL index — so a lock released at an earlier
    position between chunks shifts every later record down and ours is skipped
    outright.  Measured on this host at 1.54% of reads (144/9337) against a
    real held flock with 24 concurrent churners.  Note that this is a
    SUCCESSFUL but lossy read, not a failed one, which is why
    ``lane_lock_holder_pids_strict`` (task 3604) buys nothing here: nothing
    raises, so a strict reader would have no signal to propagate.

    WHY EMPTINESS IS THE RETRY TRIGGER.  At these call sites the read happens
    immediately after a bounded-wait acquire TIMED OUT: we waited the full wait
    and did not get the lock, so somebody held it.  "Nobody holds it"
    contradicts the very timeout that produced the question.  It is not
    impossible — the holder may genuinely have released in between, which is
    exactly what ``_lane_lock_holder_facts``' degraded clause says — so an
    empty snapshot is RE-READ, not disbelieved.

    FAIL-SAFE.  A still-empty result after the bound is returned unchanged and
    the call site degrades to exactly today's behaviour.  This helper decorates
    a raise; it can neither raise itself nor convert a diagnostic degradation
    into a merge failure.

    WHAT SAMPLING REPEATEDLY COSTS (task 3783 review amendment).  Polling turns
    one glimpse of the kernel table into ~25, which also means ~25 chances to
    catch an IN-PROCESS SIBLING mid-acquire — and precisely in the case an
    empty first read describes, where the lane has just been released and a
    waiter is most likely to win it.  A sibling's healthy hold looks, at
    layer (1) of :meth:`GitOps._lane_lock_self_owned_leak`, exactly like our own
    leak; only layer (2)'s registry tells them apart.  That is why
    :meth:`GitOps._acquire_lane_flock_off_thread` registers a won fd on its own
    worker thread rather than after the awaiting coroutine resumes: were the
    registry allowed to lag the kernel by an event-loop scheduling hop, this
    poll would convert that lag into a LOUD B13 false alarm against a perfectly
    healthy hold.  Widening the bound beyond the FLOOR below therefore buys
    nothing and samples that window more.

    THE ``_lane_lock_identity`` SHORT-CIRCUIT.  An unstat-able *lock_path*
    yields ``[]`` because ``os.stat`` raised inside ``lane_lock_holder_pids``
    before a single row was examined — a STRUCTURAL empty no re-read can
    change (task 3604's headline case, a held lane whose lock file was
    unlinked, keeps failing the same stat).  Returning immediately there also
    keeps the stubbed-acquire contended tests, which never create a lock file,
    from paying the bound.

    THE BOUND (``_LANE_LOCK_HOLDER_SETTLE_SECS`` / ``..._INTERVAL_SECS``),
    derived from both sides:

    * FLOOR — 0.5s at 0.02s gives ~25 POLL ITERATIONS, and the bound must
      survive all of them losing the record.  Stated per ITERATION, because
      task 4227 changed what one iteration is: each is now a K-read UNION in
      the reader, so an iteration loses the record with probability p^K rather
      than the per-READ p.  At the measured p = 1.54% and K = 3 that is ~4e-6
      per iteration; even at a deliberately pessimistic 50%-per-read
      correlated-burst rate it is 12.5%.  The old figures (~1e-45 and ~3e-8)
      applied the per-READ rate directly across those ~25 iterations; they are
      stale in DETAIL only, and in the SAFE direction — the total-loss
      probability is now p^(K x 25), strictly smaller than either, so the
      conclusion that this bound sits amply clear of the floor only gets
      stronger.  Note the reader's confirm reads are a READ-COUNT bound
      with no sleep, so they add microseconds and move NO wall-clock figure
      here.  A re-read either succeeds in microseconds or is structurally
      broken, so a wider bound only delays a certain answer — the same
      reasoning that sized the test side's ``_LANE_LOCK_STRICT_READ_SECS``.
    * CEILING — this is what forbids simply copying that 2.0.  Every test that
      drives a contended raise inside a ``with foreign_lane_lock_holder(...)``
      block pays this bound ON TOP of that helper's 34.0s unconditional stack
      (12 startup + 12 attribution + 10 reap wall limit) against a
      ceiling of 0.6 x 60s = 36.0s — 2.0s of headroom total, and task 3836's
      amendment states explicitly that a further bounded wait paid inside the
      block is not covered by that computation.  0.5s leaves such a consumer
      at 35.5s worst case; 2.0s would breach the ceiling, and breaching it
      does not merely slow a failure — under ``timeout_method="thread"`` with
      ``--max-worker-restart=0``, pytest-timeout ``os._exit()``\\ s the xdist
      worker and destroys the diagnostics.  Made executable by
      ``test_settle_bound_stays_clear_of_the_foreign_holder_ceiling``.

    WHY ASYNC.  This module's standing rule — the stated reason
    :meth:`GitOps._acquire_lane_flock_off_thread` exists at all — is that no
    synchronous poll may run on the event loop, because a stalled loop freezes
    the whole orchestrator.  Only the WAITING needs to leave the loop, so
    :func:`asyncio.sleep` suffices; an :func:`asyncio.to_thread` hop per read
    would cost more than the microsecond-scale procfs read it wrapped.  The
    new await is a new cancellation point, which is safe here and only here:
    it runs after the acquire already returned ``None``, so no fd is in flight
    and a cancellation landing inside the poll cannot orphan the lane.

    *timeout* / *interval* default to ``None`` and are resolved from the
    module globals INSIDE the body, and ``lane_lock_holder_pids`` is likewise
    called by bare module-global name — so a ``monkeypatch.setattr`` on either
    is honoured, the same call-time-resolution seam
    ``wait_for_lane_lock_holder`` documents on the test side.  Passing them
    EXPLICITLY is the second, independent knob, and not dead surface: it is
    how ``test_a_permanently_empty_read_degrades_and_never_raises`` bounds the
    poll without a wall clock at all (``interval=0``), where narrowing the
    global instead would leave its read count riding on two ``asyncio.sleep``
    calls landing inside a 50ms budget.  BOTH production sites deliberately
    pass neither, so the two raise sites cannot drift apart on the bound — a
    per-site override is exactly the divergence the shared constant prevents.
    """
    pids = lane_lock_holder_pids(lock_path)
    if pids or _lane_lock_identity(lock_path) is None:
        # A real answer, or a STRUCTURAL empty no re-read can change.
        return pids
    settle = _LANE_LOCK_HOLDER_SETTLE_SECS if timeout is None else timeout
    gap = (
        _LANE_LOCK_HOLDER_SETTLE_INTERVAL_SECS if interval is None else interval
    )
    deadline = time.monotonic() + settle
    while time.monotonic() < deadline:
        await asyncio.sleep(gap)
        pids = lane_lock_holder_pids(lock_path)
        if pids:
            return pids
    return pids  # still empty: degrade exactly as a one-shot read would have


def _lane_lock_holder_facts(
    lock_path: Path, holder_pids: list[int] | None = None,
) -> str:
    """Render the kernel's view of who holds *lock_path*, for a failure message.

    Names each holder pid and its pgid, flagging any that shares ours — the two
    facts the incident's manual ``/proc/locks`` + ``stat -c %i`` forensics had to
    reconstruct by hand.  Fail-safe throughout: an unreadable procfs or a holder
    that exits mid-render degrades the clause, never the raise it decorates.

    *holder_pids* lets a caller that has ALREADY read the kernel lock table pass
    that snapshot in (both acquire-timeout sites do, task 3081).  Besides
    halving the procfs I/O on the ordinary-contention path, it guarantees the
    rendered clause describes the very holder set the leak predicate evaluated;
    a second independent read could observe a different one and quietly
    misdescribe the decision during exactly the forensics this exists for.

    ``None`` READS HERE, and that read is now CHUNK-TOLERANT (task 4227) — but
    note WHO takes it.  Both production callers pass *holder_pids* positionally
    for the reason above (task 3081), so this branch is reached only from
    TESTS; what the reader fix buys in production is that the snapshot handed
    in was itself read tolerantly, by :func:`_settled_lane_lock_holder_pids`.
    The tolerance here is the same property arriving by a different route: a
    chunked skip would otherwise degrade this clause to "the kernel reports no
    FLOCK holder" precisely when the lane WAS contended, dropping the holder
    pid+pgid — the one datum DF 3003/3081 had to reconstruct by hand.  Nothing
    was rewired to get it; the tolerance lives in the reader every site here
    binds, so all four consume it BY CONSTRUCTION and per-site divergence is
    impossible.  That binding is itself pinned by
    ``test_git_ops_binds_the_fail_safe_wrapper_not_the_strict_core``.
    """
    pids = lane_lock_holder_pids(lock_path) if holder_pids is None else holder_pids
    if not pids:
        return (
            'the kernel reports no FLOCK holder of that lock (it was likely '
            'released between the timeout and this probe)'
        )
    ours = os.getpgrp()
    rendered = []
    for pid in pids:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            # Exited between the /proc/locks read and here, or not ours to see.
            rendered.append(f'pid {pid} (pgid unknown)')
            continue
        rendered.append(f'pid {pid} (pgid {pgid}{", ours" if pgid == ours else ""})')
    return 'kernel FLOCK holders: ' + ', '.join(rendered)


def _utc_stamp() -> str:
    """The UTC suffix a renamed-aside branch or worktree carries."""
    return datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')


async def _run(
    cmd: list[str], cwd: Path | None = None, *, input_text: str | None = None,
) -> tuple[int, str, str]:
    """Run an arbitrary subprocess command and return (returncode, stdout, stderr).

    Used throughout for git invocations and for any other subprocess call
    (e.g. project setup scripts).  Raises :class:`WorktreeMissing` if ``cwd``
    is provided but does not exist, so the caller can distinguish a deleted
    worktree (recoverable race) from other ``FileNotFoundError``\\ s (e.g.
    missing binary on ``PATH``).

    A thin adapter over :func:`shared.git_async.run_git` (task 3778), which
    owns the spawn mechanism and its rationale: the ``LC_ALL=C`` locale pin
    :func:`_git_clean_failure_is_benign` depends on, stdin feeding, and the
    process-group kill+reap on cancellation (tasks 2608/4155).  What stays
    here is orchestrator-specific: the :class:`WorktreeMissing` taxonomy and
    the 3-tuple return.  ``run_git`` is imported by bare name so
    ``git_ops.run_git`` is the single patchable spawn seam.

    ``input_text``, when given, is piped to the child's stdin, e.g. a diff
    into ``git patch-id`` (see :meth:`GitOps.find_equivalent_commit`).

    No ``timeout`` is passed: callers that want one wrap this call in their
    own ``asyncio.wait_for``, whose cancellation the kill+reap covers.

    Deliberately UNBOUNDED (``bounded=False``): this runs operator scripts
    and oracle commands as well as git, and a caller-side ``wait_for`` would
    otherwise count queue time as a verdict.  The shared module's "WHO SHOULD
    OPT OUT OF THE BOUND" section is the full argument;
    ``test_a_long_running_script_cannot_delay_a_concurrent_git_call`` pins it.
    """
    # Pre-flight: a missing cwd surfaces as a generic FileNotFoundError from
    # posix_spawn whose .filename is not reliably set.  Check explicitly so we
    # can raise a typed exception consumers can pattern-match on.
    if cwd is not None and not Path(cwd).is_dir():
        raise WorktreeMissing(cwd)
    try:
        result = await run_git(cmd, cwd, input_text=input_text, bounded=False)
    except FileNotFoundError as e:
        # Race: cwd existed at the pre-flight check but vanished before spawn.
        # Re-classify as WorktreeMissing if cwd is now gone; otherwise the
        # error is about the binary itself.  This is precisely why the shared
        # helper must NOT swallow FileNotFoundError.
        if cwd is not None and not Path(cwd).is_dir():
            raise WorktreeMissing(cwd) from e
        raise
    return result.returncode, result.stdout, result.stderr


async def _git_query(
    cmd: list[str], cwd: Path, *, input_text: str | None = None,
) -> str:
    """*cmd*'s stdout; raises :class:`GitQueryFailed` when it exits non-zero."""
    rc, out, err = await _run(cmd, cwd=cwd, input_text=input_text)
    if rc != 0:
        raise GitQueryFailed(f"{' '.join(cmd)} exited {rc}: {err.strip()[:200]}")
    return out


_FULL_OID = re.compile(r'[0-9a-f]{40}|[0-9a-f]{64}')


def _git_clean_failure_is_benign(stderr: str) -> bool:
    """Return True iff every non-empty stderr line is a benign ENOENT ``failed to remove`` warning.

    git 2.43+ emits ``warning: failed to remove '<path>': No such file or
    directory`` (via ``warning_errno("failed to remove %s")``) when a path it
    planned to remove was already deleted by a concurrent process (e.g. the
    detached ``rm -rf`` from reify's warm-lane reseed).  This is the R3 race
    from the 4892-class warm-lane FAULT: we can safely ignore it because the
    desired outcome (path gone) is already achieved.

    Decision criteria:
    - Empty stderr (no lines) → **not benign** — an unknown non-zero exit with
      no diagnostic context must still raise so we do not silently swallow
      genuine failures.
    - Any line that does NOT contain both ``'failed to remove'`` AND
      ``'No such file or directory'`` → **not benign** — could be a real error
      (permission denied, I/O error, …) co-occurring with an ENOENT line.
    - All non-empty lines are ENOENT ``failed to remove`` warnings → benign.

    Substring matching is robust to path quoting and multi-line output ordering.
    """
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return False
    return all(
        'failed to remove' in line and 'No such file or directory' in line
        for line in lines
    )


def _git_stderr_is_unresolved_ref(stderr: str) -> bool:
    """Return True iff *stderr* is git's "this ref does not resolve" diagnostic.

    A ``git diff <base>...<ref>`` for a ``<ref>`` that does not exist (e.g. a
    not-yet-dispatched ``pending`` task whose ``task/<id>`` branch has never
    been created) fails non-zero with a *fatal* rev-parse diagnostic rather
    than a genuine git fault:

    * ``fatal: bad revision 'main...task/999'``
    * ``fatal: ambiguous argument 'main...nope': unknown revision or path not
      in the working tree.``
    * ``fatal: Not a valid object name ...`` (older git)

    Callers that legitimately expect some refs to be absent — the merge-skew
    pipeline-landing tripwire scans every in-flight task, many of which have
    no branch yet — use this to classify the absent-ref case as an expected
    quiet skip (DEBUG) while a genuine git failure (corrupt repo, I/O error,
    permission denied — none of which carry these markers) still surfaces
    loudly (WARNING), so the absent-ref noise never buries a real diff error.

    Empty stderr → False: with no diagnostic there is no evidence it is a mere
    absent ref, so it is treated as a genuine failure rather than silently
    downgraded.  Substring matching is case-insensitive and robust to git's
    ref/path quoting and version-to-version wording.
    """
    haystack = stderr.lower()
    if not haystack.strip():
        return False
    return any(
        marker in haystack
        for marker in (
            'unknown revision',
            'bad revision',
            'ambiguous argument',
            'not a valid object name',
        )
    )


def _merge_worktree_remove_argv(path: Path) -> list[str]:
    """``git worktree remove`` for a ``_merge-*`` tree, overriding git's lock.

    git refuses a single ``--force`` on a locked tree. Nothing in this repo
    locks a worktree, so a lock on a ``_merge-*`` tree is git's abandoned
    ``initializing`` marker (task 4828), never a liveness signal.
    """
    return ['git', 'worktree', 'remove', '--force', '--force', str(path)]


# Sentinel range used to represent files that are fully deleted or renamed.
# The range (0, 2**30) spans every plausible line number, so an intersection
# check against any real hunk range always returns True (not stackable).
_WHOLE_FILE_SENTINEL: tuple[int, int] = (0, 2**30)


def parse_diff_line_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse a unified diff and return old-side (BASE) line ranges per file.

    Given the output of ``git diff <main>...<ref> --unified=0 --no-color``,
    returns a mapping of file path → list of (start, end) tuples representing
    old-side (BASE/main-relative) changed line ranges.  Using old-side ranges
    from both branches diffed against the same main makes ranges directly
    comparable for stackability checks.

    Pure insertion hunks (old_count == 0, e.g. ``@@ -7,0 +8,3 @@``) are
    mapped to a point range ``(old_start, old_start)`` so they are still
    comparable; ``@@ -N,0 ... @@`` anchors at line N (the line *before* the
    insertion in the old file).

    Deleted files (``+++ /dev/null``), pure renames (``rename from``), and
    renames with content changes (``--- a/old`` → ``+++ b/new``) are
    represented via ``_WHOLE_FILE_SENTINEL`` on the old-side path.  This
    ensures that a modify/delete or rename/modify pair between two tasks is
    always flagged non-stackable by the stackability gate.

    Returns an empty dict for an empty or header-only diff.
    """
    import re

    result: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    old_path: str | None = None  # from '--- a/<path>'; reset per diff block

    hunk_re = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@')

    for line in diff_text.splitlines():
        if line.startswith('diff --git '):
            # Start of a new file block — reset per-file state.
            current_file = None
            old_path = None
        elif line.startswith('--- a/'):
            # Record old-side path for deletion / rename detection below.
            old_path = line[6:]
        elif line.startswith('+++ b/'):
            new_path = line[6:]
            # Rename with content changes: old_path ≠ new_path.  The old file is
            # gone; represent it with a sentinel so tasks touching the old name
            # are flagged non-stackable with this rename.
            if old_path and old_path != new_path and old_path not in result:
                result[old_path] = [_WHOLE_FILE_SENTINEL]
            current_file = new_path
            if current_file not in result:
                result[current_file] = []
        elif line.startswith('+++ /dev/null'):
            # File deletion: old file is completely gone.  Represent old_path
            # with the whole-file sentinel so any task modifying this file is
            # flagged non-stackable with the deletion.
            if old_path and old_path not in result:
                result[old_path] = [_WHOLE_FILE_SENTINEL]
            current_file = None  # no new file; skip hunk parsing
        elif line.startswith('rename from '):
            # Pure rename (R100) header — no --- / +++ lines follow for the old
            # path.  Add it with the sentinel so tasks touching the old name are
            # flagged.  For renames with content changes the --- a/ handler above
            # also runs, but the 'not in result' guard prevents a double-insert.
            renamed_from = line[len('rename from '):]
            if renamed_from not in result:
                result[renamed_from] = [_WHOLE_FILE_SENTINEL]
        elif current_file is not None:
            m = hunk_re.match(line)
            if m:
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                # Pure insertion: old_count == 0 → point range at old_start.
                end = old_start + max(old_count, 1) - 1
                result[current_file].append((old_start, end))

    return result


def parse_diff_added_line_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse a unified diff and return new-side (HEAD) line ranges per file.

    NEW-side counterpart of :func:`parse_diff_line_ranges`.  Given the output
    of ``git diff <from>..HEAD --unified=0 --no-color``, returns a mapping of
    new file path (from ``+++ b/<path>``) → list of (start, end) tuples
    representing the new-side (HEAD-relative) changed line ranges.  Reviewer
    ``location`` line numbers are new-side, so these ranges — not the old-side
    ranges the sibling parser produces — are what a suggestion's line number
    is matched against when scoping a post-amendment review to the amendment
    delta.

    A hunk header ``@@ -x,y +a,b @@`` describes new-side lines
    ``[a, a + max(b, 1) - 1]`` (``,b`` defaults to 1 when absent).  Hunks whose
    new-side count is ``0`` (pure deletions, e.g. ``@@ -5,3 +4,0 @@``)
    contribute NO new-side range.  A fully deleted file (``+++ /dev/null``) has
    no new-side path and produces no entry.  Pure renames (no ``+++ b/`` line,
    no content change) likewise produce no new-side entry.

    A ``+++ b/…`` / ``+++ /dev/null`` line is treated as a file header only when
    it immediately follows the ``--- `` old-side header.  An added *content*
    line whose text begins with ``++ b/`` renders in a unified diff as
    ``+++ b/…`` — indistinguishable at a string-prefix level from a real header;
    the preceding-line guard keeps such a hunk-body line from being misread as a
    new-file header and silently resetting the current file (which would drop
    that file's later hunks onto a bogus path).

    Returns an empty dict for an empty or header-only diff.
    """
    import re

    result: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    # True iff the previous line was the ``--- `` old-side diff header; gates
    # the ``+++`` header branches below (see docstring).
    prev_is_old_header = False

    hunk_re = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')

    for line in diff_text.splitlines():
        if line.startswith('diff --git '):
            # Start of a new file block — reset per-file state.
            current_file = None
        elif prev_is_old_header and line.startswith('+++ b/'):
            current_file = line[6:]
            if current_file not in result:
                result[current_file] = []
        elif prev_is_old_header and line.startswith('+++ /dev/null'):
            # File deletion: no new-side path — skip hunk parsing for this block.
            current_file = None
        elif current_file is not None:
            m = hunk_re.match(line)
            if m:
                new_start = int(m.group(1))
                new_count = int(m.group(2)) if m.group(2) is not None else 1
                # Pure-deletion hunk (new_count == 0): no new-side lines.
                if new_count == 0:
                    continue
                end = new_start + new_count - 1
                result[current_file].append((new_start, end))
        prev_is_old_header = line.startswith('--- ')

    return result



_AdvanceArgs = ParamSpec('_AdvanceArgs')


def _one_advance_at_a_time(
    advance: Callable[Concatenate['GitOps', _AdvanceArgs], Awaitable[AdvanceOutcome]],
) -> Callable[Concatenate['GitOps', _AdvanceArgs], Awaitable[AdvanceOutcome]]:
    """Run *advance* only while holding its instance's ``_advance_main_lock``.

    The merge worker has two in-process writers of main (the verifier's CAS
    and a docs-lane landing, task 10996).  ``GitOps.advance_main``'s WIP park
    on MERGE_PARK_REF, its index.lock stand-off and its ``_last_*`` side
    channels all assume no second advance overlaps them, so a second call
    waits until the first has returned.
    """
    @functools.wraps(advance)
    async def serialized(
        self: 'GitOps', *args: _AdvanceArgs.args, **kwargs: _AdvanceArgs.kwargs,
    ) -> AdvanceOutcome:
        async with self._advance_main_lock:
            return await advance(self, *args, **kwargs)
    return serialized


class GitOps:
    """Git worktree and merge operations."""

    def __init__(
        self,
        config: GitConfig,
        project_root: Path,
        *,
        warm_lane_pool_size: int = 0,
        merge_spec_warm_lane_pool_size: int = 0,
        transcript_archive: TranscriptArchiveConfig | None = None,
        proc_root: Path = PROC_ROOT,
        holder_scanner: IndexLockHolderScanner = scan_index_lock_holders,
        cold_fallbacks: ColdFallbackReporter | None = None,
    ):
        self.config = config
        self.project_root = project_root
        # Reports a warm lane wanted and not obtained (cold_fallback.py).  The
        # cli/recover/evals sites pass none and get a log-only reporter.
        self._cold_fallbacks = reporter_or_log_only(cold_fallbacks, project_root=project_root)
        self.proc_root = proc_root
        self.holder_scanner = holder_scanner
        # Teardown-archival backstop config (task 2786,
        # agent-transcript-archival-prd β).  None at the 3 non-dispatch
        # construction sites (cli/recover/evals) so the cleanup_worktree
        # backstop is byte-identical (inert) there; the live submodel is
        # installed only by Harness (harness.py), which holds the full
        # OrchestratorConfig — passing the reference (not a copy) preserves
        # in-place green-tier hot-reload of enabled/root.
        self.transcript_archive = transcript_archive
        self.worktree_base = (project_root / config.worktree_dir).resolve()
        # Durable per-lane lifecycle record writer (W11 gamma).  Shared by
        # acquire_warm_lane/release_warm_lane (durable ASSIGNED/RELEASED
        # writes below) and the .pool-root sentinel delegators. escalation_
        # queue=None: GitOps has no escalation queue wired (mirrors the other
        # unwired-callback attributes in this constructor) — delta/harness can
        # inject a real one later. quarantine_worktree is wired now (harmless
        # in gamma; consumed by delta).
        self._lane_lifecycle = LaneLifecycle(
            self.worktree_base, quarantine_worktree=self.quarantine_worktree,
        )
        # Warm-lane pool — None when knob off or size=0 (default-off, trivially
        # revertible, mirrors persistent_merge_worktree).  Size is passed from
        # OrchestratorConfig.max_concurrent_tasks by Harness at startup (D9).
        self._warm_lane_pool_size = warm_lane_pool_size
        if warm_lane_pool_size > 0 and config.warm_lane_pool:
            self.warm_lane_pool: WarmLanePool | None = WarmLanePool(
                worktree_base=self.worktree_base,
                size=warm_lane_pool_size,
                drift_l2_threshold=config.warm_lane_drift_l2_threshold,
            )
            # Wire the shared durable-record writer so the pool is the SOLE
            # writer of ASSIGNED/RELEASED .lane-state records at the moment the
            # in-memory state flips (task 2986, W2b I1: record ≡ map after every
            # mutation).  Previously only harness crash-recovery wired this;
            # doing it here makes write-through + fail-open hold UNCONDITIONALLY,
            # including GitOps-level unit tests.  The harness crash-recovery
            # set_lane_lifecycle call is now a redundant idempotent no-op (same
            # LaneLifecycle instance).
            self.warm_lane_pool.set_lane_lifecycle(self._lane_lifecycle)
        else:
            self.warm_lane_pool = None
        # Merge-speculation warm-lane pool — None when knob off or size=0.
        # Second WarmLanePool instance with name_prefix='_spec-' for K>1 LOCAL
        # speculative verify slots.  Size K = speculation_depth, sized from the
        # SAME shared K source as the worker (steps 5-6, harness.py).
        # Default-off, byte-identical at default, mirrors warm_lane_pool above.
        self._merge_spec_warm_lane_pool_size = merge_spec_warm_lane_pool_size
        if merge_spec_warm_lane_pool_size > 0 and config.merge_spec_warm_lane_pool:
            self.spec_warm_lane_pool: WarmLanePool | None = WarmLanePool(
                worktree_base=self.worktree_base,
                size=merge_spec_warm_lane_pool_size,
                name_prefix=SPEC_LANE_PREFIX,
            )
        else:
            self.spec_warm_lane_pool = None
        # Serialize first-time `git worktree add` for _spec- lanes.
        # Git serializes worktree administration via a repo-level lock; concurrent
        # adds from the same project_root can transiently fail during the initial
        # K>1 warm-up burst.  Reset-in-place (already-registered) acquires are
        # per-lane and don't contend, so this only guards the one-time create path.
        self._spec_wt_create_lock: asyncio.Lock = asyncio.Lock()
        self._lane_liveness = LaneLiveness()
        # Serialize create_interactive_worktree's cap-count + create-once span
        # on THIS instance (task 2010 amendment) — mirrors _spec_wt_create_lock
        # above.  Without it, two concurrent calls can both observe the
        # on-disk _iact-* count under max_interactive_worktrees and both
        # proceed, overrunning the REJECT cap (TOCTOU).  In-process only —
        # matches the pool's own in-process concurrency scope, not
        # cross-process safe.
        self._interactive_wt_lock: asyncio.Lock = asyncio.Lock()
        # Held for the whole of each advance_main call (_one_advance_at_a_time).
        self._advance_main_lock: asyncio.Lock = asyncio.Lock()
        # Reclaim-on-exhaustion safety valve callbacks (task 1933).
        # Declared here (default None), installed by Harness.__init__ when
        # config.git.warm_lane_reclaim_on_exhaustion is True — mirrors the
        # _on_park_stop_trip / _on_external_dep_block declare-in-callee /
        # install-in-harness pattern.  Both default None so an unwired GitOps
        # (cli/recover/evals, knob-off) is byte-identical.
        self.warm_lane_reclaim_candidate_provider: (
            Callable[[list[str]], Awaitable[set[str]]] | None
        ) = None
        self.warm_lane_dispatched_predicate: Callable[[str], bool] | None = None
        # Pool-storage-absent safety-valve callback (task 2099).  Declared
        # here (default None), installed by Harness.__init__ — mirrors the
        # declare-on-callee / install-in-harness pattern used by
        # warm_lane_reclaim_candidate_provider above.  Fired best-effort by
        # _note_pool_storage_absent() from every destructive-sweep guard site
        # (prune_worktrees, _run_warm_lane_gc_reclaim, acquire create-once)
        # when pool_storage_present() is False.  None (unwired) is
        # byte-identical to today — e.g. cli/recover/evals call sites.
        self._on_pool_storage_absent: Callable[..., Any] | None = None
        # Structural-exhaustion (PRD ε pole-2) loudness callback (task 2988).
        # A pool-GLOBAL consecutive-EXHAUSTED counter: incremented at the single
        # EXHAUSTED return in _acquire_warm_lane_impl (via
        # _note_structural_exhaustion), reset to 0 on any successful FRESH lane
        # allocation (acquire_for reused=False) or safety-valve reclaim.  Once it
        # reaches config.warm_lane_structural_exhaustion_l2_threshold and the
        # callback is installed, fires _on_structural_exhaustion(count, census)
        # best-effort so the Harness files ONE deduped born-at-L2 — the sole loud
        # signal for a pool stuck emitting EXHAUSTED forever (silent-infinite-
        # requeue).  Declared here (default None), installed by Harness.__init__
        # when a pool exists — same declare-on-callee / install-in-harness
        # pattern as _on_pool_storage_absent above (None = byte-identical when
        # unwired: cli/recover/evals, knob-off, pool-less).
        self._consecutive_exhausted: int = 0
        self._on_structural_exhaustion: (
            Callable[[int, WarmLanePoolCensus], None] | None
        ) = None
        # θ soft-floor defer α-audit memo (task 2443, amendment): a
        # (monotonic_deadline, headroom) pair, or None before the first defer.
        # Consulted only by _warm_lane_audit_cached() on the (non-hot) defer
        # path; see _WARM_LANE_AUDIT_CACHE_TTL_SECS.  This GitOps is long-lived
        # (Harness holds one for the process lifetime), so the memo genuinely
        # survives across the requeue cycles a sustained soft-pressure
        # condition produces.
        self._warm_lane_audit_cache: tuple[float, str | None] | None = None
        # Effect-probe memo (task 3116 b5), keyed on (commit_sha, main_sha).
        # Line survival costs a blob read plus a set comparison PER TOUCHED
        # PATH where byte-identity cost one `git diff --quiet`, and the cheap
        # check cannot serve as a fast path because 94.9% of the merge corpus
        # fails it while the deliverables sit intact at main — so the
        # expensive path is the COMMON path, re-run for every landing
        # candidate on every idle_poll_secs (15s) dispatch tick.  main_sha is
        # in the KEY, not just the value: a HEAD advance is exactly the event
        # that changes the answer, so a commit_sha-only key would freeze a
        # stale verdict across it.  See describe_commit_effect_in_main.
        self._effect_probe_memo: dict[tuple[str, str], CommitEffectProbe] = {}
        # Merge-marker index: {branch: merge_commit_sha} for every marker on
        # main, built in ONE `git log` pass and reused until main advances.
        # Replaces a full-history `git log --grep` PER CANDIDATE — measured on
        # this repo at ~2.0s a miss against 62,942 commits, x ~721 branch-absent
        # candidates a tick, i.e. the whole ~14min scheduler tick.  One index
        # build serves every lookup at that main sha.
        #
        # Unbounded by design, unlike _effect_probe_memo above: its size is the
        # number of merge markers in history (~3,000 here), not a function of
        # how many candidates arrive, and exactly one index is live at a time.
        # _merge_marker_index_checked_at is a time.monotonic() stamp guarding
        # the rev-parse staleness check — see _MERGE_MARKER_INDEX_RECHECK_SECS.
        self._merge_marker_index: dict[str, str] | None = None
        self._merge_marker_index_sha: str | None = None
        self._merge_marker_index_checked_at: float | None = None
        # Merge serialization is handled by MergeWorker in merge_queue.py.
        # See task 292 for design rationale (ghost loops, lock starvation,
        # branch drift at 64 max concurrency with external actors).

    def protected_prefixes(self) -> dict[str, str]:
        """Authoritative band-ownership registry for this instance.

        Returns the module-level :data:`PROTECTED_PREFIXES` (the static
        bands) merged with this instance's config-driven interactive band
        (``self.config.iact_prefix`` -> ``'interactive'``).  The iact band
        is config-shaped (:attr:`GitConfig.iact_prefix` may be overridden
        per deployment), so a single module constant cannot capture the
        authoritative band map — the per-instance view is the correct one
        for callers to consult, including :meth:`_refuse_foreign_band`.

        Built on :func:`default_protected_prefixes` so the registry +
        iact-band merge exists in exactly one place.  This instance's
        ``iact_prefix`` is passed in rather than layered on top, so an
        override REPLACES the default band instead of widening the map with
        an ``_iact-`` this deployment never mints.
        """
        return default_protected_prefixes(self.config.iact_prefix)

    def _refuse_foreign_band(
        self, path: Path, owned: frozenset[str], context: str,
    ) -> bool:
        """True if *path* belongs to a protected band this sweep does not own.

        Band-ownership guard for destructive worktree cleanup — defense in
        depth against a filter bug that steers a foreign band's directory
        into a sweep's removal step (gitops-chokepoints PRD, Mechanism 3).
        This is a band-ownership check, not a general ACL: it fails OPEN
        (returns False, i.e. "proceed") for anything outside its narrow
        scope —

        - *path* is not a direct child of :attr:`worktree_base` (task
          worktrees, quarantine dirs, and other nested paths are outside
          this check).
        - *path*'s name matches no band token in :meth:`protected_prefixes`.
        - The matched band token is already in *owned*.

        Otherwise this logs a WARNING naming the matched band token, its
        owner, and *context*, and returns True.  Callers must skip the
        destructive call for this one candidate (never raise) — every call
        site sits inside a best-effort / never-raise sweep.
        """
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved.parent != self.worktree_base:
            return False

        registry = self.protected_prefixes()
        name = resolved.name
        exact_match = next(
            (key for key in registry if not key.endswith('-') and name == key),
            None,
        )
        prefix_match = next(
            (key for key in registry if key.endswith('-') and name.startswith(key)),
            None,
        )
        # Exact-name keys take precedence over prefix keys: e.g. the
        # persistent `_merge-verify` worktree matches both its own exact
        # name and the `_merge-` prefix, and must resolve to the exact
        # persistent-merge-verify token so a plain `_merge-` owner still
        # refuses it (see the design_decisions entry on exact-first
        # precedence).
        token = exact_match if exact_match is not None else prefix_match
        if token is None:
            return False
        if token in owned:
            return False

        logger.warning(
            '%s: refusing to remove %s — belongs to protected band %r '
            '(owner=%r), not owned by this sweep (owned=%r)',
            context, path, token, registry[token], sorted(owned),
        )
        return True

    def refuse_foreign_band(
        self, path: Path, owned: frozenset[str], context: str,
    ) -> bool:
        """Public entry point for the :meth:`_refuse_foreign_band` guard.

        Cross-module callers (e.g. harness.py's substrate-gate pre-clean)
        should consult the band-ownership guard through this supported
        public method rather than reaching across the module boundary into
        the leading-underscore internal name — mirrors
        :meth:`protected_prefixes`, which is public for the same reason.
        Delegates to :meth:`_refuse_foreign_band`; see that method's
        docstring for the full contract (fail-open rules, WARNING
        semantics, never-raise guarantee). Kept as a thin wrapper (rather
        than renaming the internal method) so existing intra-class callers
        and unit tests targeting the primitive directly are undisturbed.
        """
        return self._refuse_foreign_band(path, owned, context)

    async def _worktree_add_with_retry(
        self, path: Path, ref: str, *, label: str, detach: bool = True,
    ) -> tuple[int, str, str, int]:
        """Run ``git worktree add [--detach] <path> <ref>`` with bounded retry.

        The only retrying add in this module: the three sites that retry a
        ``git worktree add`` — git_ops.py::GitOps._create_merge_worktree,
        git_ops.py::GitOps.ephemeral_worktree and
        git_ops.py::GitOps.create_worktree — all mint through here, so
        exactly one retry loop and one retryability predicate
        (git_ops.py::_worktree_add_failure_is_retryable) exist. Every
        attempt targets the SAME *path*.

        Returns ``(rc, stdout, stderr, attempts)`` from the LAST attempt
        made, and NEVER raises on a failed add. The callers raise
        different exception types (``RuntimeError`` for the merge and task
        worktrees, whose callers catch broadly on it, vs the typed
        :class:`EphemeralWorktreeError` that verify.py's two probes
        pattern-match on and that has a :class:`BlockDisposition` row), so a
        driver that raised would force one of them to catch-and-retranslate,
        losing the rc and streams it needs to build its own message.

        :class:`WorktreeMissing` and any bare ``OSError`` from ``_run``
        propagate UNRETRIED: the child never ran, so neither is an add
        failure, and both are typed signals already handled upstream.

        Args:
            path: The worktree path to mint. Reused across every attempt.
                A directory already there before the first attempt is never
                removed; only what a failed attempt left behind is.
            ref: With *detach*, the commit-ish to pin the worktree at;
                without it, an EXISTING branch to check out.
            label: Diagnostic prefix naming the calling site in the WARNING
                emitted for each absorbed retry, so an operator can grep
                which one flaked.
            detach: Whether the worktree gets a detached HEAD.

        Note:
            Issues NO other git subprocess between attempts — in particular
            never ``git worktree prune``, categorically forbidden under DD5
            because a broad prune deregisters every concurrently-active
            sibling worktree, and never a scoped ``git worktree remove
            --force``, since nothing was successfully registered from this
            call's perspective.
        """
        argv = ['git', 'worktree', 'add', *(['--detach'] if detach else []), str(path), ref]
        path_predates_call = path.exists()
        rc, out, err, attempt = 1, '', 'not attempted', 0
        for attempt in range(1, _WORKTREE_ADD_MAX_ATTEMPTS + 1):
            rc, out, err = await _run(argv, cwd=self.project_root)
            if rc == 0:
                return rc, out, err, attempt
            if not _worktree_add_failure_is_retryable(rc, out, err):
                break
            if attempt < _WORKTREE_ADD_MAX_ATTEMPTS:
                # An absorbed flake must stay greppable — otherwise the
                # retry silently hides the very recurring failure rate
                # this driver exists to measure.
                logger.warning(
                    '%s: git worktree add failed (rc=%d, attempt %d/%d) for %s '
                    'at %s; retrying after backoff. stderr=%r stdout=%r',
                    label, rc, attempt, _WORKTREE_ADD_MAX_ATTEMPTS, path, ref,
                    err, out,
                )
                # git creates the target directory before it can fail.
                # Leaving that residue would make the next attempt fail
                # deterministically with "'<path>' already exists", naming a
                # self-inflicted cause instead of the real one.
                if not path_predates_call:
                    await remove_tree(path, ignore_errors=True)
                await asyncio.sleep(0.5 * attempt)
        return rc, out, err, attempt

    @contextlib.asynccontextmanager
    async def ephemeral_worktree(
        self, kind: WorktreeKind, sha: str, *, warm_seed: bool = False,
    ) -> AsyncIterator[Path]:
        """Mint a throwaway detached worktree pinned at *sha*, with
        GUARANTEED scoped cleanup on exit (task θ, verify-plan PRD).

        Single extraction point for the main-tip probes' (
        ``verify_failure_is_preexisting_on_main``, ``run_main_tip_sweep`` —
        both in verify.py) previously copy-pasted worktree lifecycle: mint
        ``worktree_base/<kind.value><hex>`` (*kind*'s value IS both the
        directory-name prefix and its :data:`PROTECTED_PREFIXES` registry
        key — see :class:`WorktreeKind`), retry ``git worktree add
        --detach`` up to :data:`_WORKTREE_ADD_MAX_ATTEMPTS` times with
        ``0.5 * attempt``\\ s linear backoff on a transient failure such as
        lock contention (concurrent sibling probes serialise on git's
        repo-level metadata lock), then yield the path.  That retry is NOT
        spelled here: it is delegated to
        git_ops.py::GitOps._worktree_add_with_retry (task 5140).  A
        NON-retryable add failure (ENOSPC) is not retried at all — see (c) under
        ``Raises`` below.

        On exit — normal return, a body exception, OR a cancellation (even
        one delivered during the warm seed or cleanup) — cleanup ALWAYS runs
        to completion via teardown.py::complete_despite_cancellation, which
        re-raises the cancellation afterwards: scoped ``git worktree remove
        --force <path>`` (a failure is a WARNING), then ``remove_tree(path,
        ignore_errors=True)``.  This method NEVER issues ``git worktree prune``
        (DD5 — the comment-only invariant that failed in the 2026-07-04
        warm-lane broad-prune registration-wipe incident, df 2097-2100): a
        broad prune would deregister ANY concurrently-active sibling
        probe/merge worktree, not just this one.  Scoped ``remove --force``
        deregisters ONLY the path minted here.

        Args:
            kind: Selects the minted directory's prefix band (also its
                :data:`PROTECTED_PREFIXES` key, so the reaper never
                reclaims it mid-run).
            sha: Commit-ish to pin the detached worktree at.
            warm_seed: When True AND the warm-lane CoW seed base is
                resolvable (:meth:`_warm_lane_base_resolvable` returns
                :attr:`WarmBaseHealth.OK`), CoW-seeds the minted
                worktree's ``target/`` from the shared warm base via
                :meth:`_seed_warm_lane` (mode ``'--fresh-checkout'``,
                ``lane_lock=SeedLaneLock.HELD_BY_CALLER``, since this CM
                holds ``<lane_dir>.lock`` for its lifetime — see the Note
                below) after a successful add and BEFORE the body runs,
                turning a cold from-scratch build into a warm incremental
                one. Any non-zero seed rc (absent script, disk pressure,
                generic fault) leaves the CM proceeding COLD — a
                seed fault never breaks the probe (fail-soft, mirrors
                :meth:`create_interactive_worktree`'s
                seed-then-retain-cold-on-fault contract). The whole gate
                (base-health check + seed call) is also wrapped in a
                broad ``except Exception`` so this holds even if an
                unexpected exception escapes those helpers. A
                non-resolvable base (ABSENT/INDETERMINATE) skips the seed
                subprocess. Every cold fallback is logged with its reason,
                at INFO for a ``MAIN_SWEEP`` (its warm/cold mode is a
                verdict input) and DEBUG for a hot-path ``MAIN_PROBE``.
                While :meth:`pool_in_use`, a cold fallback is also reported
                (``cold_fallback.py``); with no pool in use the cold build is
                deliberate.  Only ``MAIN_PROBE`` and ``MAIN_SWEEP`` may pass
                True: any other kind raises ``ValueError`` before anything
                is minted.  Default ``False``: cold.

        Yields:
            The minted worktree path, already checked out at *sha*.

        Raises:
            EphemeralWorktreeError: either (a) the sibling ``<name>.lock``
                flock (task 2507 — see below) was already held by another
                consumer (``fcntl.flock(LOCK_EX|LOCK_NB)`` denied) — raised
                BEFORE ``git worktree add`` is even attempted, so no
                worktree is minted and no add argv is issued; or (b)
                ``git worktree add`` itself failed on all
                :data:`_WORKTREE_ADD_MAX_ATTEMPTS` attempts; or (c) the add
                failed with a NON-retryable cause (ENOSPC — a full disk
                does not heal in 1.5s of backoff), in which case only ONE
                attempt was made and no backoff was slept.  In all three
                cases the caller's ``async with`` body never runs.
                For (b) and (c), because the add never succeeded, no cleanup ``git
                worktree remove`` is issued (there is nothing registered to
                remove) — but a ``remove_tree`` of *tmp_path* runs before
                the exception propagates, in case a failed add left a
                partial directory behind (this prefix is
                :data:`PROTECTED_PREFIXES`-registered, so the reaper would
                never reclaim a leaked directory itself).

        Note:
            Acquires an exclusive, non-blocking ``fcntl.flock`` on a
            sibling ``<worktree_base>/<kind.value><hex>.lock`` file BEFORE
            minting the worktree, and holds it for the CM's entire
            lifetime (task 2507). This is the exact lock path reify
            warm-lane-gc.sh derives (``${WORKTREES_DIR}/${name}.lock``,
            gc.sh:488/564) for its own ``flock -n`` orphan-removal
            contender, so a live probe/sweep here is correctly seen as a
            "live consumer" by gc.sh and preserved rather than force-
            removed mid-verify. The lock file is unlinked on exit ONLY
            when this call acquired it (never a foreign holder's lock — see
            the ``EphemeralWorktreeError`` case above) AND *tmp_path* is
            confirmed absent (teardown.py::path_confirmed_absent): residue
            keeps an unheld ``<name>.lock``, visible to gc.sh's ``flock -n``
            and the #5584 reclaim.  A cancelled ``git worktree add`` is not
            torn down in-process.
        """
        _require_warm_seed_site(kind, warm_seed)
        base = self.worktree_base
        base.mkdir(parents=True, exist_ok=True)
        tmp_path = base / f'{kind.value}{uuid.uuid4().hex[:8]}'
        # Sibling flock path — EXACTLY the shape reify warm-lane-gc.sh
        # derives (`${WORKTREES_DIR}/${name}.lock`, gc.sh:488/564). Held
        # for the CM's entire lifetime so gc.sh's `flock -n` orphan-removal
        # contender (gc.sh:564-574) sees a live consumer and preserves this
        # worktree instead of force-removing it out from under a still-
        # running probe/sweep (task 2507).
        lock_path = lane_lock_path(tmp_path)

        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        acquired = False
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (BlockingIOError, OSError) as e:
                # Someone else already holds this lock — should never
                # happen in practice (tmp_path's hex is a fresh uuid4 per
                # call), but fail safe rather than proceed unprotected.
                # `acquired` stays False, so the outer finally below closes
                # our fd WITHOUT unlinking the foreign holder's lock file.
                # Deliberately catches bare OSError too, not just
                # BlockingIOError/EWOULDBLOCK: ANY flock failure here means
                # we cannot safely assert liveness, so we fail safe either
                # way. But a bare OSError (e.g. EINTR/EIO/EBADF) is not
                # necessarily lock contention, so the message carries the
                # underlying exception class + text rather than asserting
                # "live consumer" unconditionally — lets an operator tell
                # genuine EWOULDBLOCK contention apart from an OS-level fault.
                raise EphemeralWorktreeError(
                    f'ephemeral_worktree({kind.name}): flock LOCK_NB denied on '
                    f'{lock_path} ({e.__class__.__name__}: {e}) — likely a live '
                    f'consumer holds it (could also be a lock-fault); skipping'
                ) from e

            rc, out, err, attempts = await self._worktree_add_with_retry(
                tmp_path, sha, label=f'ephemeral_worktree({kind.name})',
            )
            if rc != 0:
                # A failed add can leave a directory no reaper reclaims (PROTECTED_PREFIXES).
                await remove_tree(tmp_path, ignore_errors=True)
                raise EphemeralWorktreeError(
                    f'ephemeral_worktree({kind.name}): git worktree add failed '
                    f'after {attempts} attempt(s) (rc={rc}); '
                    f'stderr={err!r}; stdout={out!r}'
                )

            try:
                if warm_seed:
                    await self._warm_seed_fail_soft(tmp_path, kind, sha)
                yield tmp_path
            finally:
                await complete_despite_cancellation(
                    self._remove_ephemeral_worktree(tmp_path, kind),
                )
        finally:
            # Never touch a lock this call did not acquire; unlink while still holding the
            # flock, so a later contender always creates a fresh inode.
            if acquired and path_confirmed_absent(tmp_path):
                with contextlib.suppress(Exception):
                    os.unlink(lock_path)
            elif acquired:
                logger.warning(
                    'ephemeral_worktree(%s): %s survived cleanup; keeping %s so the residue '
                    'stays lock-bearing for the flock-based reclaim',
                    kind.name, tmp_path, lock_path,
                )
            with contextlib.suppress(Exception):
                os.close(lock_fd)

    def _warm_base_shortfall(self) -> WarmShortfall | None:
        """Why no seed can run from the warm-lane base right now, or None when one can."""
        health = self._warm_lane_base_resolvable()
        if health is WarmBaseHealth.OK:
            return None
        return WarmShortfall(
            _WARM_BASE_SHORTFALLS[health], f'warm base not resolvable ({health.name})',
        )

    async def _attempt_warm_seed(self, path: Path) -> WarmShortfall | None:
        """CoW-seed *path*'s ``target/`` from the warm-lane base; never raises.

        Returns None once seeded, else why *path* is unseeded; what an unseeded
        tree means is the caller's decision.  ``HELD_BY_CALLER``: the caller
        holds ``<name>.lock`` across the seed.
        """
        try:
            unready = self._warm_base_shortfall()
            if unready is not None:
                return unready
            seed_rc = await self._seed_warm_lane(
                path, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
            )
        except Exception as e:
            logger.warning('warm-seed gate raised unexpectedly for %s', path, exc_info=True)
            return WarmShortfall(
                ShortfallReason.SEED_RAISED,
                f'warm-seed gate raised {e.__class__.__name__}: {e}',
            )
        if seed_rc == 0:
            return None
        return WarmShortfall(ShortfallReason.SEED_FAILED, f'warm seed failed (rc={seed_rc})')

    async def _warm_seed_fail_soft(self, path: Path, kind: WorktreeKind, sha: str) -> None:
        """:meth:`_attempt_warm_seed`, logging an unseeded *path* as a COLD fallback.

        At INFO for a ``MAIN_SWEEP``, whose warm/cold mode is a verdict input,
        and DEBUG for the hot-path ``MAIN_PROBE``.  While :meth:`pool_in_use`,
        the fallback is also reported; with no pool in use it is deliberate.
        """
        shortfall = await self._attempt_warm_seed(path)
        if shortfall is not None:
            logger.log(
                {WorktreeKind.MAIN_SWEEP: logging.INFO}.get(kind, logging.DEBUG),
                'ephemeral_worktree(%s): %s for %s — proceeding COLD (fail-soft)',
                kind.name, shortfall.detail, path,
            )
            self._report_warm_seed_fallback(kind, shortfall, sha)

    def _report_warm_seed_fallback(
        self, kind: WorktreeKind, shortfall: WarmShortfall, sha: str,
    ) -> None:
        """Report an unseeded warm-seed tree, unless no pool is in use, which makes it deliberate."""
        if self.pool_in_use():
            self._cold_fallbacks.report(
                _WARM_SEED_SITES[kind], shortfall,
                commit=sha, wanted_lane=str(self.warm_lane_base_target_path),
            )

    @contextlib.asynccontextmanager
    async def warm_ephemeral_worktree(self, kind: WorktreeKind, sha: str) -> AsyncIterator[Path]:
        """:meth:`ephemeral_worktree`, but CoW-seeded or not at all: never silently cold.

        The lifecycle (lock, naming, guaranteed teardown) is
        :meth:`ephemeral_worktree`'s; the seed runs under its held ``<name>.lock``.

        Raises:
            WarmSeedUnavailable: the seed did not happen and the body never ran.
                An unresolvable warm base is refused before anything is minted;
                a seed that fails leaves its minted tree already removed.
        """
        unready = self._warm_base_shortfall()
        if unready is not None:
            raise WarmSeedUnavailable(
                f'warm_ephemeral_worktree({kind.name}): {unready.detail} at {sha[:8]}; '
                'nothing minted'
            )
        async with self.ephemeral_worktree(kind, sha) as path:
            shortfall = await self._attempt_warm_seed(path)
            if shortfall is not None:
                raise WarmSeedUnavailable(
                    f'warm_ephemeral_worktree({kind.name}): {shortfall.detail} '
                    f'for {path} at {sha[:8]}'
                )
            yield path

    async def _remove_ephemeral_worktree(self, path: Path, kind: WorktreeKind) -> None:
        """Scoped ``git worktree remove --force``, never a prune (DD5), then ``remove_tree``; failures are WARNINGs."""
        try:
            rc, _out, err = await _run(
                ['git', 'worktree', 'remove', '--force', str(path)],
                cwd=self.project_root,
            )
        except Exception:
            logger.warning(
                'ephemeral_worktree(%s): git worktree remove could not run for %s',
                kind.name, path, exc_info=True,
            )
        else:
            if rc != 0:
                logger.warning(
                    'ephemeral_worktree(%s): git worktree remove --force %s failed (rc=%d): %s',
                    kind.name, path, rc, err.strip(),
                )
        finally:
            await remove_tree(path, ignore_errors=True)

    def pool_in_use(self) -> bool:
        """True iff a warm or spec lane pool is configured on this host (task 2099).

        ``pool_storage_present()``'s only writer (:meth:`_seed_warm_lane` on
        ``rc == 0``) never runs unless a pool is configured, so on a
        pool-less host (``warm_lane_pool=False`` and
        ``merge_spec_warm_lane_pool=False``, the default) ``.pool-root`` is
        NEVER written and ``pool_storage_present()`` is permanently False by
        design — not because a mount went down. The destructive-sweep guards
        gate on ``pool_in_use() and not pool_storage_present()`` rather than
        ``not pool_storage_present()`` alone so that a pool-less host is
        never mistaken for a mount-down incident.
        """
        return self.warm_lane_pool is not None or self.spec_warm_lane_pool is not None

    def pool_storage_present(self) -> bool:
        """True iff worktree_base is backed by live pool storage (task 2099).

        Thin delegator (W11 gamma sentinel fold) to
        ``self._lane_lifecycle.pool_storage_present()`` — the ``.pool-root``
        sentinel FS read now lives only in ``lane_lifecycle.py``.  Public
        contract (fail-safe on ``OSError``, never raises) is unchanged; see
        :meth:`LaneLifecycle.pool_storage_present` for the full rationale.
        """
        return self._lane_lifecycle.pool_storage_present()

    def mark_pool_storage_present(self) -> None:
        """Write the ``.pool-root`` sentinel marking storage as present.

        Thin delegator (W11 gamma sentinel fold) to
        ``self._lane_lifecycle.mark_pool_storage_present()`` — the
        ``.pool-root`` sentinel FS write now lives only in
        ``lane_lifecycle.py``.  Public contract (idempotent, best-effort,
        never raises) is unchanged; see
        :meth:`LaneLifecycle.mark_pool_storage_present` for the full
        rationale.

        Called from exactly ONE chokepoint — :meth:`_seed_warm_lane` on
        ``rc == 0`` — because a successful seed proves the mount is present
        and writable (see that method's docstring for the full rationale).
        """
        self._lane_lifecycle.mark_pool_storage_present()

    def _note_pool_storage_absent(self) -> None:
        """Best-effort dispatch to the injected ``_on_pool_storage_absent`` hook.

        No-op when unwired (default None).  Swallows any exception raised by
        the callback so a guard site can never be broken by escalation-filing
        failing — mirrors the other declare-on-callee callback dispatchers in
        this class.

        **No dedup/debounce here (review-fix, gitops-chokepoints α)**: this
        dispatcher fires on EVERY refusal with no rate-limiting of its own.
        Since :meth:`_prune_registrations` is now the chokepoint for all six
        callers (``prune_worktrees`` plus five converted sweep sites,
        including hot paths like ``create_worktree``'s leftover-branch
        cleanup and ``reap_interactive_worktrees``), a sustained mount-down
        can drive many calls here per tick.  Collapsing those repeats into a
        single operator-visible signal is entirely the installed handler's
        responsibility, not this method's — in production that's
        ``Harness._file_pool_storage_absent_escalation``, which dedupes via
        ``has_open_l1`` so only one pool-storage-absent escalation is ever
        open at a time.  A handler wired without that dedup would see one
        escalation attempt per refused prune.
        """
        if self._on_pool_storage_absent is None:
            return
        try:
            self._on_pool_storage_absent()
        except Exception:
            logger.warning(
                '_note_pool_storage_absent: callback raised', exc_info=True,
            )

    def _pool_storage_bootstrap_ok(self) -> bool:
        """True iff a missing ``.pool-root`` is a first-seed BOOTSTRAP rather
        than an unmounted mountpoint (task 2099 review-fix).

        The ``.pool-root`` sentinel has exactly one writer — :meth:`_seed_warm_lane`
        on ``rc == 0`` — which is reached only AFTER the create-once
        discriminators (:meth:`acquire_warm_lane` / :meth:`acquire_spec_lane`).
        Those discriminators refuse when ``worktree_base.exists() and not
        pool_storage_present()``.  On a genuinely fresh host the sentinel has
        never been written, so absent a bootstrap escape the very first lane
        acquisition is refused forever, the seed never runs, the sentinel is
        never written, and the pool is permanently disabled — a
        chicken-and-egg deadlock.

        This predicate breaks the cycle by recognising the ONE case where a
        missing sentinel is provably safe to seed through: the warm-lane CoW
        seed base resolves ``OK`` (present AND non-empty) AND lives INSIDE
        :attr:`worktree_base`.  A populated base target under worktree_base
        cannot exist on an empty, unmounted mountpoint — so its presence is
        substrate-independent proof that worktree_base's own storage is
        mounted and writable.  When that holds, the create-once site marks the
        sentinel and proceeds (a real seed then re-marks it idempotently).

        Fail-safe (returns False → refuse, never bootstrap) when:
        - the base is ABSENT/INDETERMINATE (empty unmounted mountpoint, or a
          transient stat/readlink hiccup), or
        - the base is configured OFF worktree_base
          (``config.warm_lane_base_target_dir`` points elsewhere) — its
          presence on a different mount says nothing about worktree_base's
          own mount, so a bootstrap there could still create a shadow lane on
          the underlying root fs of an unmounted mountpoint.

        **Spec-only-host caveat (review-fix)**: this same predicate is the
        bootstrap discriminator for :meth:`acquire_spec_lane`, but it always
        proxies through the WARM-lane base (``_warm_lane_base_resolvable`` /
        ``warm_lane_base_target_path``) — there is no spec-pool-specific
        substrate signal.  On a host that configures
        ``spec_warm_lane_pool`` without a ``warm_lane_pool``, this means the
        spec pool's own bootstrap depends on the merge-verify warm base
        being populated: if that base is empty/absent (no warm-lane seed or
        ``refresh_warm_base`` has run yet), this returns False and the spec
        pool's create-once discriminator cold-falls-back indefinitely
        instead of bootstrapping ``.pool-root`` itself, even though
        ``worktree_base`` may in fact be mounted.  This is the conservative
        (never-shadow-an-unmounted-mount) direction, not a correctness bug,
        but it means a spec-only host stays cold-fallback-only until some
        other path (e.g. a warm-lane seed) populates the warm base and
        writes the sentinel.
        """
        if self._warm_lane_base_resolvable() is not WarmBaseHealth.OK:
            return False
        try:
            return self.warm_lane_base_target_path.is_relative_to(self.worktree_base)
        except (OSError, ValueError):
            return False

    def _reconcile_pool_storage_before_sweep(self, context: str) -> bool:
        """Shared pre-sweep gate for the two destructive-sweep sites (task 2315, BUG 2).

        Both :meth:`_run_warm_lane_gc_reclaim` and :meth:`_prune_registrations`
        must refuse to run against an unmounted mountpoint (the Jul-3 task
        2099 incident), but a HEALTHY mount that merely lost its
        ``.pool-root`` sentinel must self-heal rather than refuse forever.
        Pre-2315, one sweep site had no bootstrap escape at all and the
        other only SKIPPED without recreating the sentinel — a
        chicken-and-egg deadlock (sweeps refused -> stale lanes never
        reseeded -> the only sentinel writer, :meth:`_seed_warm_lane` on
        ``rc == 0``, never runs -> sentinel stays missing forever). This
        helper lifts the acquire-side create-once "bootstrap-ok => mark
        sentinel + proceed" pattern (see :meth:`acquire_warm_lane` /
        :meth:`acquire_spec_lane`) into both sweep sites uniformly.

        Args:
            context: Short identifier for the calling sweep, threaded into
                the refusal WARNING so operators can attribute which caller
                asked (mirrors the ``context`` argument already threaded
                through :meth:`_prune_registrations`).

        Returns:
            True  — safe to proceed with the sweep. Either pool storage
                    was never in play (:meth:`pool_in_use` False), the
                    sentinel was already present, or the sentinel was
                    absent but provably a first-seed bootstrap
                    (:meth:`_pool_storage_bootstrap_ok` True) — in that
                    last case the sentinel is recreated
                    (:meth:`mark_pool_storage_present`) before returning.
            False — refuse. The sentinel is absent and NOT provably a
                    bootstrap (a suspected unmount) — :meth:`_note_pool_storage_absent`
                    is invoked to notify the installed callback.

        Pure predicate plus best-effort sentinel recreation; never raises.
        """
        if not (self.pool_in_use() and not self.pool_storage_present()):
            return True
        if self._pool_storage_bootstrap_ok():
            logger.info(
                '%s: .pool-root absent but mount confirmed present at %s '
                '(CoW seed base already resolves underneath it) — '
                'recreating sentinel and proceeding',
                context, self.worktree_base,
            )
            self.mark_pool_storage_present()
            return True
        logger.warning(
            '%s: pool storage absent/unmounted at %s — refusing sweep',
            context, self.worktree_base,
        )
        self._note_pool_storage_absent()
        return False

    def _merge_verify_lease_active(self) -> bool:
        """True iff a merge-verify lease is currently held by a LIVE holder
        (task 2315, BUG 1).

        Reads the holder-pgid rendezvous key recorded by either
        :meth:`merge_verify_lease` (the local in-process span) or the host
        verify-merge CLI (``cli.py:444-512`` — the SAME
        ``write_lock_holder_pgid`` key), then liveness-checks it via
        ``os.killpg(pgid, 0)``.

        Fail-OPEN: a missing, stale (dead), or unreadable holder-pgid is
        treated as NOT held, so a lease can never permanently wedge a
        legitimate caller merely because a prior holder died without
        cleanup. Contrast with the fail-CLOSED *use* of this predicate in
        :meth:`reset_persistent_merge_worktree` (refuses when a DIFFERENT
        live holder holds the lease).
        """
        pgid = read_lock_holder_pgid(self.worktree_base)
        if pgid is None:
            return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False  # holder is dead — stale lease, ignore it
        except PermissionError:
            return True  # process exists but we can't signal it — still alive
        except OSError:
            return False  # any other signal failure — fail-open, not held
        return True

    def _lane_lock_self_owned_leak(
        self,
        lock_path: Path,
        wait_secs: float,
        *,
        holder_pids: list[int] | None = None,
        **ctx,
    ) -> LaneLockSelfOwnedLeak | None:
        """Return a :class:`LaneLockSelfOwnedLeak` iff *lock_path* is leaked BY
        US, else ``None`` (task 3081, D8/B13).

        Called only after a bounded-wait acquire has already timed out, to ask
        the one question that timeout cannot answer on its own: is somebody else
        legitimately busy, or did WE leak this lock?

        Three layers, ALL required — each alone yields a false positive, and a
        leak report is a LOUD, human-escalating event:

        1. **Kernel** — our pid is among the FLOCK holders of the lock's inode
           (:func:`~orchestrator.verify_cancel.lane_lock_holder_pids`).  Any
           other holder — reify's ``flock(1)``, a ``verify-merge`` CLI
           subprocess, another orchestrator — is foreign contention and stays on
           the fail-closed path where it belongs.
        2. **Registry** — no fd is registered for that path
           (:func:`_lane_lock_held_in_process`).  Without this, every legitimate
           concurrent in-process holder would be libelled, most sharply
           :meth:`task_verify_lease`, which by design never writes the
           rendezvous layer 3 reads.  This layer gets strictly more important
           as in-process holds widen — and task 4189 is that widening made
           concrete: :meth:`merge_verify_lease` on an EPHEMERAL
           ``_merge-<hash>`` lane now also declines to write the rendezvous,
           so layer 3 no longer vetoes there and this registry is what keeps a
           healthy ephemeral hold (a cold-shadow verify, a drift check, the
           DF-2822 cross-check) from being libelled as a self-owned leak.
           :meth:`_acquire_lane_flock_off_thread` registers every won fd on its
           OWN worker thread (task 3783), so the registry never lags the
           kernel and this substitution is exact.
        3. **Liveness** — no live recorded verify
           (:meth:`_merge_verify_lease_active`, reused unchanged with its
           fail-OPEN semantics).  A genuine long verify holding the lane past
           the bounded wait is DF 3003's case: contention, to be deferred
           quietly, not a leak.

        The ``logger.error`` here is the LOUD first-occurrence signal, and is
        deliberately independent of whatever the caller does with the returned
        fault.  On the merge path this exception IS-A
        :class:`MergeVerifyLeaseContended` and so is caught by DF 3003's bounded
        contended-defer arm BEFORE the block-disposition table is ever
        consulted — relying on that row's ``escalate_to_human`` alone would let
        a permanent-until-process-exit leak defer quietly for up to four hours,
        the same outage shape as the incident (~3h to an unattended restart).

        *holder_pids* accepts an ALREADY-READ kernel snapshot, which both
        acquire-timeout callers pass so that one ``/proc/locks`` read drives
        both this decision and the ``holder_facts`` clause rendered beside it
        (:func:`_lane_lock_holder_facts`).  Two independent reads could observe
        different holder sets, leaving the message describing a set the
        predicate never evaluated.  ``None`` reads the table here instead,
        keeping direct callers (and the tests) two-argument.

        EVERY read behind this predicate IS CHUNK-TOLERANT (task 4227), and
        that is where the production win is — NOT in the ``None`` branch below.
        ``/proc/locks`` is served one page per ``read(2)`` with each read
        restarting the walk from a positional index, so a single read can
        silently DROP our row (measured: 1.54%, 144/9337, under 24 churners).
        The lane lock is ``LOCK_EX``, so the target inode has at most ONE
        holder row — losing it surfaces as ``[]``, layer (1) evaluates
        ``self_pid not in []``, and a genuine self-owned B13 leak reads as
        ordinary foreign contention.  That read SUCCEEDS, so no strict /
        errno-keyed variant can see it.  BOTH production callers reach here
        with *holder_pids* already supplied by
        :func:`_settled_lane_lock_holder_pids`, so what the reader fix hardens
        for them is that helper's OWN reads: its first read is now a K-read
        union (so the 0.5s settle poll is ENTERED less often at all), and each
        of the ~25 poll iterations behind it is tolerant in turn.

        The ``None`` branch itself is reached only from TESTS today — every
        production call site passes *holder_pids* explicitly, deliberately, for
        the snapshot-sharing reason above.  Its coverage in
        ``test_lane_lock_leak_guard`` is therefore a CONTRACT PIN on a
        public-ish seam, not a fix for a live outage: it says that a direct
        two-argument caller gets the same tolerance the settled path gets.
        That equivalence is free rather than wired, and that is the point — the
        fix went into the READER every site binds rather than into any site, so
        all four are tolerant by construction and per-site divergence is
        impossible.

        WHY THE UNION IS SAFE FOR A LOUD PREDICATE.  The reader returns the
        union of the pids seen across its K back-to-back reads, which can only
        ADD an attribution that was TRUE OF THE KERNEL at some instant during
        the query — a chunked read drops records, it never invents them.  So
        layer (1) can only gain a true attribution, while layers (2) and (3)
        are read AFTERWARDS and can only VETO: the same asymmetry task 3783's
        poll already relies on.  The union's staleness window is microseconds
        (no sleep) against that poll's 0.5s, so it is strictly less exposed to
        the in-process-sibling race documented there and needs no new argument
        of its own.

        *ctx* forwards ``operation``/``protected_path`` to the fault so it keeps
        the parent's full payload contract.
        """
        if holder_pids is None:
            holder_pids = lane_lock_holder_pids(lock_path)
        self_pid = os.getpid()
        if self_pid not in holder_pids:
            return None  # layer 1: somebody else holds it — foreign contention
        if _lane_lock_held_in_process(lock_path):
            return None  # layer 2: a registered in-process hold is LIVE
        if self._merge_verify_lease_active():
            return None  # layer 3: a live recorded verify — DF 3003's case
        leak = LaneLockSelfOwnedLeak(
            lock_path,
            wait_secs,
            holder_pids=holder_pids,
            self_pid=self_pid,
            self_pgid=os.getpgrp(),
            holder_pgid=read_lock_holder_pgid(self.worktree_base),
            **ctx,
        )
        logger.error('%s', leak)
        return leak

    @staticmethod
    async def _acquire_lane_flock_off_thread(
        lock_path: Path, wait_secs: float,
    ) -> int | None:
        """Bounded-wait acquire of a lane's ``<lane_dir>.lock`` flock, OFF the
        event loop.

        Shared acquire skeleton of :meth:`merge_verify_lease` and
        :meth:`task_verify_lease` (task 3027): the acquire itself is identical
        in both leases — they diverge only in their timeout constant, their
        fail-mode on a ``None`` return, and (merge only) the holder-pgid write.
        Factored out so the two leases cannot drift on the off-thread acquire.

        Runs via :func:`asyncio.to_thread` because
        :func:`acquire_merge_verify_flock` is a synchronous ``time.sleep`` poll
        whose bounded wait is now minutes, so an inline call would freeze the
        whole orchestrator (mirrors :meth:`reset_persistent_merge_worktree`'s
        off-thread acquire).

        Returns the held fd, or ``None`` if the bounded wait timed out
        (contended). Each lease encodes its OWN policy on that ``None``:
        :meth:`merge_verify_lease` RAISES :class:`MergeVerifyLeaseContended`;
        :meth:`task_verify_lease` fails OPEN (WARNING + proceed).

        A won fd is registered as a LIVE in-process hold (task 3081), so
        :meth:`GitOps._lane_lock_self_owned_leak` can tell this legitimate hold
        from a leaked one — at kernel level the two are identical, both being
        flocks attributed to our pid.

        REGISTRATION ORDERING (task 3783 review amendment) — that register runs
        INSIDE the worker-thread callable, immediately after the acquire
        returns, and NOT on the event loop once ``await asyncio.shield(inner)``
        resumes.  The two are separated by an event-loop scheduling hop, which
        is unbounded precisely under load, and across it the kernel already
        attributes the flock to our pid (leak layer 1 TRUE) while
        :data:`_HELD_LANE_LOCK_FDS` is still empty (layer 2 answers False, and
        an EMPTY registry is the one case that function calls unambiguous).
        A SIBLING coroutine whose own bounded wait has just expired reads the
        kernel table exactly there — and now re-reads it up to ~25 times across
        :data:`_LANE_LOCK_HOLDER_SETTLE_SECS` (:func:`_settled_lane_lock_holder_pids`),
        so the gap is SAMPLED REPEATEDLY rather than glimpsed once.  Layer 3
        cannot rescue it either: :func:`write_lock_holder_pgid` likewise runs
        only after the acquire returns.  The outcome would be a LOUD,
        human-escalating B13 leak report against a perfectly healthy hold —
        the same false accusation :func:`_release_and_forget_held_lane_lock`
        closes on the release side, and the reason this module registers when
        in doubt.  On the worker thread the window shrinks to the two syscalls
        between the flock and the registry insert, which no scheduling delay
        can stretch.  Pinned by
        ``test_a_won_fd_is_registered_on_the_acquires_own_thread_not_on_the_loop``.

        CANCELLATION (task 3081, D8/B12) — a cancelled acquire can NEVER orphan
        the fd. The worker thread is uninterruptible BY DESIGN: cancelling the
        awaiter does not stop the acquire, it only stops anyone from seeing what
        the acquire wins. So the contract cannot be "don't win"; it must be
        "ownership of a late win TRANSFERS to the canceller's cleanup path",
        which is what :meth:`_release_orphaned_lane_flock` implements.

        The :func:`asyncio.shield` is LOAD-BEARING, not defensive styling —
        verified empirically. Under a plain ``await``, cancelling the awaiter
        cancels the inner future too; ``asyncio.futures._copy_future_state``
        then bails on ``dest.cancelled()`` and DISCARDS the thread's return
        value, so the fd is unreachable and no code path can ever release it —
        the lane stays locked until process exit (reify ``esc-5548-5``: three
        tasks blocked behind one lane, diagnosed only by hand from
        ``/proc/locks``). Shielded, the inner future stays uncancelled and still
        delivers the fd to the done-callback, which releases it.

        Both module globals — :func:`acquire_merge_verify_flock` and
        :func:`_register_held_lane_lock` — are deliberately called by BARE NAME
        from inside the worker-thread callable, i.e. resolved at CALL time
        rather than bound earlier, keeping the suite's
        ``monkeypatch.setattr('orchestrator.git_ops.acquire_merge_verify_flock',
        ...)`` seam — and its off-the-event-loop-thread pin — intact.
        """
        def _acquire_and_register() -> int | None:
            """The whole acquire, ON the worker thread: win, then register.

            One callable rather than two statements either side of the await,
            so the kernel fact and the registry fact cannot be separated by an
            event-loop scheduling hop — see REGISTRATION ORDERING above.
            """
            fd = acquire_merge_verify_flock(lock_path, wait_secs)
            if fd is not None:
                _register_held_lane_lock(fd, lock_path)
            return fd

        inner = asyncio.ensure_future(asyncio.to_thread(_acquire_and_register))
        try:
            fd = await asyncio.shield(inner)
        except asyncio.CancelledError:
            # We are gone, but the acquire is not: hand whatever it wins to the
            # orphan-release callback rather than dropping it on the floor.
            inner.add_done_callback(
                functools.partial(GitOps._release_orphaned_lane_flock, lock_path)
            )
            raise
        return fd

    @staticmethod
    def _release_orphaned_lane_flock(lock_path: Path, fut: asyncio.Future) -> None:
        """Release a lane flock won by an acquire whose awaiter was CANCELLED
        (task 3081, D8/B12).

        Runs as the shielded acquire's done-callback, i.e. on the event loop
        AFTER the cancelling coroutine has already resumed — the only place that
        can still see the late-won fd.

        Three outcomes, all handled: the acquire itself was cancelled or raised
        (nothing was won — return, and note that calling ``fut.exception()``
        also marks it retrieved so asyncio does not log it as unhandled); it
        timed out and returned ``None`` (nothing is held —
        :meth:`_release_lane_flock`'s existing ``None`` guard makes this a
        silent no-op rather than a ``TypeError`` from ``fcntl.flock(None, ...)``
        surfacing through the loop exception handler); or it won an fd, which is
        released here.

        Logged at WARNING because a lane lock won by nobody is worth seeing in
        the record even though it is now handled: it means a verify/reset was
        cancelled mid-acquire, and the frequency of that is a real signal.
        Released through :meth:`_release_lane_flock` so the in-process held-fd
        registry stays consistent.  Since task 3783 that pop is LOAD-BEARING
        rather than the harmless no-op it once was: registration now happens on
        the acquire's own worker thread, so a late win IS registered even
        though its awaiter is long gone.  That is the wanted ordering — between
        the late win and this callback the kernel attributes the lane to our
        pid, and a registry that did not say so would leave a sibling's leak
        probe looking at layer 1 TRUE / layer 2 FALSE, i.e. a false B13 report
        against an fd that is about to be released cleanly.  Popping here keeps
        the registry symmetric so the entry cannot outlive the fd and mask a
        LATER, genuine leak on the same inode.
        """
        if fut.cancelled():
            return
        if fut.exception() is not None:
            return
        fd = fut.result()
        if fd is None:
            return
        logger.warning(
            'lane flock for %s was won AFTER its acquire was cancelled; '
            'releasing the orphaned fd rather than leaking the lane '
            '(task 3081, D8/B12)',
            lock_path,
        )
        GitOps._release_lane_flock(fd)

    @staticmethod
    def _release_lane_flock(fd: int | None) -> None:
        """Release a lane flock from :meth:`_acquire_lane_flock_off_thread`,
        guarding the fail-open ``None`` case (task 3027).

        A ``None`` fd means the acquire timed out and the lease proceeded
        WITHOUT the hold (:meth:`task_verify_lease`'s fail-open path); calling
        :func:`release_merge_verify_flock` on it would raise an unsuppressed
        ``TypeError`` (``fcntl.flock(None, ...)``). :meth:`merge_verify_lease`
        never reaches its finally with a ``None`` fd (it raises on contention
        first), so the guard is a harmless no-op there — a shared release that
        is safe for both leases.

        Also drops *fd*'s in-process hold registration (task 3081), keeping the
        registry symmetric with :meth:`_acquire_lane_flock_off_thread`.  The
        kernel release and the registry pop happen ATOMICALLY, via
        :func:`_release_and_forget_held_lane_lock` — not merely adjacently:
        either order taken alone leaves a window in which a concurrent
        same-process acquire could libel this healthy hold as a leak.  See that
        function for both windows.
        """
        if fd is not None:
            _release_and_forget_held_lane_lock(fd)

    @contextlib.asynccontextmanager
    async def merge_verify_lease(self, lane_dir: Path | None = None):
        """Async context manager recording the merge-verify lease for the
        duration of a span (task 2315, BUG 1; lock path converged onto the
        shared ``<lane_dir>.lock`` in task 2685).

        Mirrors the host verify-merge CLI's acquire -> write-holder-pgid ->
        finally-release-and-clear span (``cli.py:444-512``) so that
        :meth:`reset_persistent_merge_worktree` and
        :meth:`_run_warm_lane_gc_reclaim` can consult the SAME lease
        (:meth:`_merge_verify_lease_active`) regardless of whether the
        in-flight verify is dispatched locally (in-process, via this ctx
        mgr) or remotely (via the CLI, which already records it).

        Holds the SHARED ``<lane_dir>.lock``
        (:func:`~orchestrator.verify_cancel.lane_lock_path` of
        :attr:`persistent_merge_worktree_path`, i.e.
        ``<worktree_base>/_merge-verify.lock`` for the singleton persistent
        merge lane) — the SAME lock reify's ``seed-warm-lane.sh`` /
        ``thin-warm-lane.sh`` / ``warm-lane-gc.sh`` and DF's own
        :meth:`_seed_warm_lane` take (task 2685; reify PRD
        ``warm-lane-pool-cow-seeding.md`` §9.3/§9.5 inv.11), NOT the
        divergent ``.merge_verify.lock`` (task 2306's original lock). As of
        task 2830 the laptop host verify-merge CLI span ALSO holds this shared
        lane lock as its PRIMARY; it retains ``.merge_verify.lock`` only as a
        transitional rollout co-lock (so an in-flight OLD verify-merge still
        mutually excludes during checkout-sync rollout — see
        ``verify_cancel.merge_verify_lock_path``), and a post-rollout follow-up
        drops that co-lock, leaving the CLI on the lane lock alone (matching
        this lease). Converging onto one lock is what makes a reify/DF reseed,
        thin, or gc of the lane mutually exclude with a live local (or laptop)
        verify — the flock holder-pgid rendezvous below is unchanged.

        *lane_dir* selects WHICH lane's ``<lane_dir>.lock`` inode is flocked.
        Defaults to ``None`` → :attr:`persistent_merge_worktree_path` (the
        singleton persistent merge lane), which keeps the sole no-arg caller
        (``merge_queue.py``'s LOCAL-dispatch guard) and every existing lease
        test byte-identical. A non-``None`` *lane_dir* (e.g. the EPHEMERAL
        ``_merge-<hash>`` speculation worktree the DF 2822 per-land REMOTE-green
        cross-check actually verifies in) flocks THAT lane instead, so the
        cross-check mutually excludes a concurrent reseed/reclaim of its OWN
        lane (task 2873).

        The GLOBAL holder-pgid rendezvous below — the single FIXED-key
        ``verify_cancel.LOCK_HOLDER_PGID_KEY`` file under
        :attr:`worktree_base`, a fail-open liveness hint consumed only by
        PERSISTENT-lane actors — is written AND removed ONLY when *lane_dir*
        is ``None`` or satisfies :meth:`is_persistent_merge_lane` (task 4189).
        An ephemeral lane still gets the flock and the
        fail-closed contended raise below; it simply never touches the
        global. Task 2873 kept the rendezvous unconditional as "a safe
        over-approximation", but that argument contemplated only the SHORT
        DF-2822 cross-check and only the DEFER direction, and it cost two
        things:

        (i) :meth:`_run_warm_lane_gc_reclaim` defers (127) unconditionally
            while the rendezvous names a live pgid and deliberately does NOT
            exclude self, so an hours-long cold-shadow verify on an ephemeral
            lane (``merge_shadow.py``) blocked warm-lane reclaim for its WHOLE
            window — while touching nothing in the pool that reclaim resets.

        (ii) The key is not refcounted and carries no owner check (last writer
            wins, first remover wins). Shadow compares run as background
            asyncio tasks alongside the NEXT merge's persistent-lane verify,
            so whichever lease exited FIRST stripped the other's LIVE
            rendezvous — the exact remove-side stomp
            :meth:`task_verify_lease`'s docstring already cites as its own
            reason for being flock-only. On an ephemeral lane the two leases
            now agree on the rendezvous.

        :meth:`reset_persistent_merge_worktree` is unaffected either way: its
        guard already excludes our own pgid, so an in-process ephemeral lease
        never blocked it. The ``records_rendezvous`` flag is computed ONCE,
        before the acquire, and reused for both the write and the ``finally``'s
        remove, so the pair can never go asymmetric (a write with no remove
        would leak a permanently live-looking rendezvous; a remove with no
        write is stomp (ii) itself).

        Neither side of that pair may orphan the won flock. The write runs
        AFTER the acquire but BEFORE the ``try`` that owns the release, and
        ``write_pgid_file`` is ``mkdir`` + ``write_text`` + ``os.replace`` with
        nothing suppressed, so an ENOSPC/EACCES/EROFS there is caught only to
        release the fd and re-raise; the remove sits inside a nested ``try``
        whose ``finally`` IS the release, because ``remove_pgid_file``
        suppresses ``FileNotFoundError`` alone. Both keep
        :meth:`_release_lane_flock` reachable on every path out — the B12
        orphaned-lane-flock invariant, which the pool-full case (when
        warm-lane GC matters most) is the likeliest to test.

        On a contended flock (the bounded wait in
        :func:`acquire_merge_verify_flock` times out after
        ``_MERGE_VERIFY_LEASE_WAIT_SECS``), RAISES
        :class:`MergeVerifyLeaseContended` so the caller DEFERS/requeues the
        dispatch rather than running the verify unprotected (task 2828, limb
        2) — the old behaviour yielded without a lease, letting a 1--2h verify
        race a concurrent reseed/thin/gc clobber. When the kernel attributes
        that contended lock to THIS process with no registered in-process hold
        and no live verify, the raise is instead the
        :class:`LaneLockSelfOwnedLeak` subclass naming our pid/pgid (task 3081,
        D8/B13) — a leaked fd is not contention, and the two were previously
        indistinguishable. The acquire runs OFF the
        event loop via :func:`asyncio.to_thread`, because the now-minutes-long
        synchronous poll would otherwise freeze the orchestrator (mirroring
        :meth:`reset_persistent_merge_worktree`'s off-thread acquire). The
        bounded-wait flock remains the primary cross-process serialization;
        this lease is defense-in-depth on top of it for the DF-side
        teardown/GC actors.
        """
        lock_path = lane_lock_path(
            lane_dir if lane_dir is not None else self.persistent_merge_worktree_path
        )
        # Does this lease record the GLOBAL holder-pgid rendezvous?  ONLY for
        # the persistent merge lane (task 4189).  The full argument — both
        # consequences it retires, and why it is keyed on the RESOLVED PATH
        # rather than on "was an argument passed" — is in the docstring above;
        # the comparison itself lives once, in is_persistent_merge_lane.  The
        # two facts a reader AT THIS LINE needs:
        #
        #   * computed ONCE, so the write below and the finally's remove can
        #     never go asymmetric (a write with no remove leaks a permanently
        #     live-looking rendezvous that wedges warm-lane GC until process
        #     exit; a remove with no write IS the cross-lease stomp being
        #     fixed);
        #   * computed BEFORE the acquire, so anything it raises raises while
        #     NO fd is held and can never orphan a lane flock (B12).
        records_rendezvous = (
            lane_dir is None or self.is_persistent_merge_lane(lane_dir)
        )
        # Off-thread bounded-wait acquire (shared skeleton, task 3027):
        # _acquire_lane_flock_off_thread wraps the asyncio.to_thread(
        # acquire_merge_verify_flock, ...) that both leases use identically.
        fd = await self._acquire_lane_flock_off_thread(
            lock_path, _MERGE_VERIFY_LEASE_WAIT_SECS,
        )
        if fd is None:
            # ONE SETTLED kernel snapshot drives both the decision and the
            # message (tasks 3081, 3783) — see reset_persistent_merge_worktree's
            # identical read, which this must stay in step with.
            #
            # ONE, because a second, independent /proc/locks read for the
            # render could observe a different holder set than the predicate
            # evaluated, misdescribing the very decision an operator is trying
            # to reconstruct.
            #
            # SETTLED, because a single read can come back EMPTY through no
            # fault of the lane: /proc/locks is a seq_file served one page per
            # read(2) and each read restarts the walk from a positional index,
            # so a release at an earlier position skips our record outright
            # (1.54% of reads under load).  An empty snapshot HERE contradicts
            # the acquire timeout that just produced it, and it used to cost
            # both consumers at once — the message degraded to "no FLOCK
            # holder" and layer (1) of the leak predicate below silently
            # failed OPEN.  Bounded, fail-safe, and still empty afterwards
            # means it degrades exactly as before.
            #
            # Safe to await here, and only here: the acquire has already
            # returned None, so NO fd is in flight and a cancellation landing
            # inside the poll cannot orphan the lane (B12 untouched).  The
            # later snapshot is a safe asymmetry — layer (1) can only GAIN a
            # kernel attribution that is TRUE OF THE KERNEL, while layers (2)
            # and (3) are read afterwards and can only VETO.  "True of the
            # kernel" is not by itself "our leak", so that asymmetry rests on
            # layer (2) never LAGGING the kernel: an in-process sibling can win
            # this very lane mid-poll, and it is _acquire_lane_flock_off_thread
            # registering the won fd on its own worker thread — not after an
            # event-loop hop — that keeps its healthy hold from reading as a
            # leak here.  See that method's REGISTRATION ORDERING note.
            holder_pids = await _settled_lane_lock_holder_pids(lock_path)
            # Is this OUR OWN leaked lock rather than somebody else's live
            # hold?  Asked first, because the answer changes the diagnosis
            # entirely (task 3081) — and only ever REPORTS: the refusal below
            # is unchanged either way.
            leak = self._lane_lock_self_owned_leak(
                lock_path, _MERGE_VERIFY_LEASE_WAIT_SECS, holder_pids=holder_pids,
            )
            if leak is not None:
                raise leak
            # Contended past the bounded wait: RAISE so the dispatch is
            # DEFERRED/requeued rather than run unprotected (task 2828, limb
            # 2). The old path yielded without a lease here, letting a 1--2h
            # verify race a concurrent reseed/thin/gc clobber.
            raise MergeVerifyLeaseContended(
                lock_path,
                _MERGE_VERIFY_LEASE_WAIT_SECS,
                holder_facts=_lane_lock_holder_facts(lock_path, holder_pids),
            )
        if records_rendezvous:
            # The flock is WON here but the try/finally that releases it has
            # not been entered yet, and this write is not a pure in-memory op:
            # write_pgid_file does mkdir + write_text + os.replace, none of
            # them suppressed, so ENOSPC/EACCES/EROFS raises with `fd` HELD
            # and unreleased — the lane would stay locked until process exit,
            # the orphaned-lane-flock outage shape B12 exists to prevent. Most
            # likely to fire when the pool mount is full, i.e. exactly when
            # warm-lane GC matters most. Release, then re-raise (loudly — a
            # lease that cannot record its rendezvous must not run as if it
            # had). The write/remove pair stays symmetric by construction: a
            # failed write never enters the try, so the finally can never
            # remove a file this lease did not write, which would be stomp
            # (ii) against whoever's rendezvous is actually live.
            try:
                write_lock_holder_pgid(self.worktree_base, os.getpgrp())
            except OSError:
                self._release_lane_flock(fd)
                raise
        try:
            yield
        finally:
            # Nested finally, not two statements: remove_pgid_file suppresses
            # only FileNotFoundError, so an EACCES/EROFS unlink raising here
            # would skip the release and orphan the lane the same way. The
            # release must be unconditional BY CONSTRUCTION, not by the
            # happenstance that the line above usually cannot raise.
            try:
                if records_rendezvous:
                    remove_lock_holder_pgid(self.worktree_base)
            finally:
                self._release_lane_flock(fd)

    @contextlib.asynccontextmanager
    async def task_verify_lease(self, lane_dir: Path):
        """Async context manager holding the warm-lane consumer-hold across a
        task-lane verify window (task 3027).

        Holds the SHARED ``<lane_dir>.lock``
        (:func:`~orchestrator.verify_cancel.lane_lock_path` of *lane_dir*, the
        task's warm lane) for the duration of the block — the SAME per-lane
        inode reify's ``seed-warm-lane.sh`` / ``thin-warm-lane.sh`` /
        ``warm-lane-gc.sh`` and DF's own :meth:`_seed_warm_lane` flock. Holding
        it across the task-lane verify makes a concurrent reify
        ``warm-lane-gc.sh reclaim``'s per-lane ``flock -n`` REFUSE/queue (reify
        task 5354, the paired reify-side acquire-time guard) rather than reseed
        a lane whose LIVE consumer is mid-nextest and delete its in-flight test
        binaries out from under it (esc-5236-7 / esc-5275-10, the exit-127
        vanished-artifact storm this closes).

        Deliberately DIFFERENT from :meth:`merge_verify_lease` in two ways:

        * **flock-ONLY** — it does NOT write the merge-verify holder-pgid
          rendezvous (:func:`write_lock_holder_pgid`). That single GLOBAL key
          (keyed to :attr:`worktree_base`) is read fail-CLOSED by
          :meth:`reset_persistent_merge_worktree` and by
          :meth:`_run_warm_lane_gc_reclaim`; many concurrent task-lane verifies
          would stomp it (one lease's finally clearing it while others still
          hold) and would spuriously gate merge-lane resets/GC. The per-lane
          flock alone is the cross-process mechanism reify consults, so the
          rendezvous stays single-purpose to the merge lane.

          As of task 4189 this is no longer a CONTRAST on non-persistent
          lanes: :meth:`merge_verify_lease` records the rendezvous only for
          the PERSISTENT merge lane, so on an ephemeral ``_merge-<hash>``
          speculation lane the two leases now agree — flock held, rendezvous
          untouched. The stomp rationale written just above was the reason
          this lease never wrote it, and is now the SHARED justification for
          both; the ephemeral merge lane hit exactly that shape (a cold-shadow
          compare's finally clearing the next merge's live persistent-lane
          hold). What still diverges is the fail-mode (fail-OPEN below vs.
          :meth:`merge_verify_lease`'s raise) and the timeout constant.
        * **fail-OPEN on contention** — on acquire timeout (a racing reseed
          held the lane lock past ``_TASK_VERIFY_LEASE_WAIT_SECS``) it logs a
          WARNING and yields WITHOUT the hold, rather than raising. The hold is
          defense-in-depth over reify's per-lane guard; blocking or aborting the
          task's OWN verify would be more disruptive than proceeding, and
          proceeding-without-the-hold is exactly today's baseline (nothing held
          it), so fail-open is strictly non-regressive. Contrast
          :meth:`merge_verify_lease`, which RAISES
          :class:`MergeVerifyLeaseContended` (safe there because the merge
          worker cleanly requeues the dispatch; a task verify has no such clean
          requeue and must never be blocked by its own lane lease).

        No change is made to :meth:`_run_warm_lane_gc_reclaim`: it honors the
        hold transitively by invoking reify's ``warm-lane-gc.sh``, which does
        the per-lane ``flock -n`` check itself.
        """
        lock_path = lane_lock_path(lane_dir)
        # Off-thread bounded-wait acquire (shared skeleton with
        # merge_verify_lease, task 3027): _acquire_lane_flock_off_thread wraps
        # the asyncio.to_thread(acquire_merge_verify_flock, ...) both leases use.
        fd = await self._acquire_lane_flock_off_thread(
            lock_path, _TASK_VERIFY_LEASE_WAIT_SECS,
        )
        if fd is None:
            # Contended past the bounded wait: FAIL OPEN. Proceed WITHOUT the
            # hold rather than raise/block — the task verify must never be
            # aborted by its own lane lease, and running unprotected is exactly
            # today's baseline (nothing held it). Only the rare racing reseed
            # holds this lane lock, so this WARNING is the diagnosable signal
            # that the defense-in-depth hold was skipped for this run.
            logger.warning(
                'task_verify_lease: contended lane lock %s (no acquire within '
                '%.1fs) — proceeding without the hold (fail-open)',
                lock_path, _TASK_VERIFY_LEASE_WAIT_SECS,
            )
        try:
            yield
        finally:
            # Shared None-guarded release (task 3027): on the fail-open path
            # fd is None and _release_lane_flock skips the release, avoiding the
            # unsuppressed TypeError from fcntl.flock(None, ...).
            self._release_lane_flock(fd)

    @contextlib.asynccontextmanager
    async def lane_in_use(self, lane_dir: Path | None):
        """Hold a warm lane's durable record at IN_USE while a dark-factory
        child runs in it (leaf δ, task 3076).

        Observable as ``<worktree_base>/.lane-state/<lane>.json`` reading
        ``"state": "in_use"`` inside the block and ``"assigned"`` after it,
        however the block exits; with nested spans on one lane, only the last
        exit steps it back (``LaneLiveness.span``). A no-op for ``None``, a
        pool-less GitOps, or a worktree that is not a pool lane. Unrelated to
        :meth:`pool_in_use`, which asks whether a warm-lane pool is enabled.
        Which spawn sites hold it: plans/warm-lane-infra-repatriation-prd.md
        §11 q2.
        """
        pool = self.warm_lane_pool
        if lane_dir is None or pool is None or not pool.is_lane(lane_dir):
            yield
            return
        with self._lane_liveness.span(lane_dir, self._lane_lifecycle):
            yield

    def reset_stale_lane_in_use_records(self) -> list[str]:
        """Step every IN_USE lane record with no live span here back to ASSIGNED.

        Delegates to ``LaneLifecycle.reset_stale_in_use``, sparing the lanes
        this process holds a ``lane_in_use`` span on. Never raises; returns
        the names of the lanes it reset.
        """
        return self._lane_lifecycle.reset_stale_in_use(
            skip=self._lane_liveness.live_lane_names(),
        )

    async def _is_registered_worktree(self, path: Path) -> bool:
        """Check if *path* is a registered git worktree.

        Uses ``git worktree list --porcelain`` and matches by **canonical
        (resolved) path on both sides** — each listed ``worktree <path>``
        is ``Path.resolve()``-d and compared against ``path.resolve()``.
        This recognizes a registration recorded under a *symlink* path
        (e.g. reify's ``.worktrees`` symlinked to a mount after migration,
        esc-4146-268) that an exact-string compare would miss, while still
        rejecting stale directories (containing only .task/ state files)
        that were never registered.
        """
        resolved = path.resolve()
        rc, output, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=self.project_root,
        )
        if rc != 0:
            return False  # fail-safe is provided by the destroy gate in create_worktree
        for line in output.splitlines():
            if line.startswith('worktree ') and Path(line[9:]).resolve() == resolved:
                return True
        return False

    async def _repair_orphaned_reuse_lane(self, lane: Path, branch_name: str) -> bool:
        """Attempt in-place recovery of a REUSE lane whose worktree registration
        was lost (task 2097).

        Runs ``git worktree repair <lane>`` from ``project_root`` (cheapest
        recovery — restores a stale/broken registration WITHOUT touching
        ``.task/plan.json`` or uncommitted WIP) and re-checks registration
        with ``_is_registered_worktree`` REGARDLESS of the repair
        subprocess's exit code (review, task 2097): exit code alone is not
        treated as authoritative, since what the caller ultimately cares
        about — and bases its routing decision on — is whether the lane is
        ACTUALLY registered afterwards, not whether the repair subprocess
        happened to report success. Checking unconditionally also means a
        False return here is a fresh, just-taken confirmation, not a stale
        snapshot — safe for the caller to treat as decisive without a
        further re-probe of its own.

        Returns:
            True when the lane is a registered worktree afterwards (safe to
            proceed with the normal reuse path); False when the caller must
            drop the assignment and fall through to the create-once
            self-heal/reattach path.

        NOTE: cannot reconstruct a fully-deleted ``.git/worktrees/<name>``
        admin dir (``git worktree prune`` wipe) — returns False there, and
        reattach recovers the committed work instead.
        """
        if not lane.exists():
            return False
        rc, _, err = await _run(
            ['git', 'worktree', 'repair', str(lane)], cwd=self.project_root,
        )
        if await self._is_registered_worktree(lane):
            logger.info(
                'acquire_warm_lane: lane %s is a registered worktree after '
                '`git worktree repair` (rc=%d) — registration is the '
                'authoritative signal, not exit code (review, task 2097); '
                '.task/ + WIP preserved',
                lane, rc,
            )
            return True
        logger.warning(
            'acquire_warm_lane: git worktree repair could not restore lane %s '
            'for branch %s (rc=%d: %s) — dropping assignment, routing to '
            'create-once reattach',
            lane, branch_name, rc, err.strip(),
        )
        return False

    async def _freshen_main(self) -> str:
        """Fetch from remote and return the freshest ref to use as worktree base.

        Returns:
            The git ref to pass to ``git worktree add`` / ``git rev-parse``:
            the remote-tracking ref when local main is strictly behind it,
            otherwise local main.  The behind/ahead counts are logged here
            and not returned.

        Design decisions:
        - Best-effort fetch: if fetch fails (no remote in tests), return
          main_branch silently — matches the pattern in
          ``_create_merge_worktree``.
        - No mutation of local main ref: advance_main() uses CAS on the local
          main ref; updating it here could cause spurious CAS failures.  We
          return the remote-tracking ref (origin/main) as the start-point
          instead.
        - Divergence guard: if local main has commits not in origin/main (e.g.
          from advance_main calls not yet pushed), using origin/main would lose
          those commits.  In the diverged case we fall back to local main and
          log a warning.
        """
        remote_ref = f'{self.config.remote}/{self.config.main_branch}'

        # Best-effort fetch — silently ignore failure (no remote in tests)
        rc, _, _ = await _run(
            ['git', 'fetch', self.config.remote, self.config.main_branch],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.debug(
                '_freshen_main: fetch from %s failed — using local %s',
                self.config.remote, self.config.main_branch,
            )
            return self.config.main_branch

        # Count commits local main is BEHIND origin/main
        rc, behind_out, _ = await _run(
            ['git', 'rev-list', '--count',
             f'{self.config.main_branch}..{remote_ref}'],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                '_freshen_main: rev-list (behind) failed (rc=%d) — using local %s',
                rc, self.config.main_branch,
            )
            return self.config.main_branch
        try:
            behind = int(behind_out.strip())
        except ValueError:
            logger.warning(
                '_freshen_main: unexpected behind-count output: %r', behind_out,
            )
            return self.config.main_branch

        if behind == 0:
            return self.config.main_branch

        # Check for divergence: count commits local main is AHEAD of origin/main
        rc, ahead_out, _ = await _run(
            ['git', 'rev-list', '--count',
             f'{remote_ref}..{self.config.main_branch}'],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                '_freshen_main: rev-list (ahead) failed (rc=%d) — using local %s',
                rc, self.config.main_branch,
            )
            return self.config.main_branch
        try:
            ahead = int(ahead_out.strip())
        except ValueError:
            logger.warning(
                '_freshen_main: unexpected ahead-count output: %r', ahead_out,
            )
            return self.config.main_branch

        if ahead > 0:
            logger.warning(
                '_freshen_main: local %s diverged from %s (%d ahead, %d behind) '
                '— using local ref to avoid losing advance_main commits',
                self.config.main_branch, remote_ref, ahead, behind,
            )
            return self.config.main_branch

        # Strictly behind: use remote-tracking ref as worktree start-point
        logger.info(
            '_freshen_main: local %s is %d commits behind %s — using %s',
            self.config.main_branch, behind, remote_ref, remote_ref,
        )
        return remote_ref

    async def _train_predecessor(self, train: TrainMembership) -> TrainPredecessor:
        """Resolve the predecessor for a train member with order > 0.

        Reads train['members'][order - 1] and derives its branch name using
        the configured branch_prefix.  Raises ValueError when invariants are
        violated (order <= 0, members absent/None, members too short).
        """
        order = train.get('order', 0)
        if order <= 0:
            raise ValueError(
                f'_train_predecessor called with order={order!r}; '
                'must only be called when order > 0'
            )
        members = train.get('members')
        if not members or not isinstance(members, list):
            raise ValueError(
                f'_train_predecessor: members is {members!r}; '
                'expected a non-empty list of task ids'
            )
        if len(members) < order:
            raise ValueError(
                f'_train_predecessor: members has {len(members)} entries but '
                f'order={order} requires at least {order} entries; members={members!r}'
            )
        predecessor_id = str(members[order - 1])
        return TrainPredecessor(
            task_id=predecessor_id,
            branch=f'{self.config.branch_prefix}{predecessor_id}',
        )

    async def _resolve_predecessor_tip(
        self, train: TrainMembership, branch_name: str
    ) -> tuple[str, str]:
        """Resolve predecessor branch tip SHA and branch name for a train member.

        Returns ``(predecessor_sha, predecessor_branch)`` where
        *predecessor_sha* is the 40-char tip SHA of the predecessor's branch
        and *predecessor_branch* is its full branch name.

        Raises ``RuntimeError`` when the predecessor branch does not exist.
        Both the initial-create path and the reuse path share this invariant:
        the predecessor must be present before any successor can be created or
        requeued.  Centralising the guard here prevents the two callers from
        drifting apart — the pre-refactor duplication would have allowed the
        two error messages (and their None-guard logic) to diverge, silently
        reintroducing the main-rebase corruption this task fixes.
        """
        predecessor = await self._train_predecessor(train)
        predecessor_sha = await self.resolve_branch_sha(predecessor.branch)
        if predecessor_sha is None:
            raise RuntimeError(
                f'create_worktree: predecessor branch {predecessor.branch!r} '
                f'does not exist (train_id={train.get("id")!r}, '
                f'order={train.get("order")}, branch_name={branch_name!r}). '
                'The predecessor branch must exist before any successor can be '
                'created or requeued.'
            )
        return predecessor_sha, predecessor.branch

    async def _train_stack_target(
        self, train: TrainMembership, branch_name: str,
    ) -> StackTarget:
        sha, predecessor_branch = await self._resolve_predecessor_tip(train, branch_name)
        return StackTarget(predecessor_branch, sha)

    async def _confirm_stack_base(
        self, full_branch: str, stack: StackTarget, info: WorktreeInfo,
    ) -> WorktreeInfo:
        """*info* with the stacked commit as its base, once the ledger answers it."""
        read = await self._stack_ledger().ensure_record(full_branch, stack.commit)
        if not read.names(stack.commit):
            raise StackRecordUnconfirmed(full_branch, stack.commit, read)
        return replace(info, base_commit=stack.commit)

    async def disable_shared_repo_auto_maintenance(self) -> None:
        """Disable git auto-gc/maintenance on this orchestrator-managed shared repo.

        PRD plans/os-sandbox-worktree-containment-prd.md task α5 (D2 corollary):
        under the OS-sandbox narrow shared-.git write-set (α2: the .git root and
        packed-refs are read-only), background auto-gc/maintenance would fail
        benignly-but-noisily.  Set ``gc.auto=0`` and ``maintenance.auto=false``
        repo-locally (``.git/config``) so it never fires; gc ownership moves
        out-of-band to the orchestrator/operator (see
        docs/shared-repo-git-maintenance.md).

        Idempotent: ``git config --replace-all`` converges from any prior state
        (absent, single, or duplicated value) to exactly one value, so calling
        this repeatedly (harness startup + every create_worktree) leaves the
        same result.  A plain ``git config`` would be refused (exit 5) on an
        already-multivalued key.  Best-effort/loud: a non-zero git rc is logged at WARNING but
        never raised — failing to set the key merely leaves auto-gc enabled
        (itself only a benign-but-noisy failure), which must not block
        orchestrator startup or a task dispatch (loud-over-silent-degradation).
        """
        for key, value in (('gc.auto', '0'), ('maintenance.auto', 'false')):
            rc, _, stderr = await _run(
                ['git', 'config', '--replace-all', key, value],
                cwd=self.project_root,
            )
            if rc != 0:
                logger.warning(
                    'disable_shared_repo_auto_maintenance: failed to set '
                    '%s=%s on %s (rc=%s): %s',
                    key, value, self.project_root, rc, stderr.strip(),
                )

    async def create_worktree(
        self,
        branch_name: str,
        *,
        expected_title: str | None = None,
        train: TrainMembership | None = None,
        recut_ruling: RecutRuling | None = None,
        stack_on: StackTarget | None = None,
    ) -> WorktreeInfo:
        """Create a git worktree for a task branch, based off main.

        Returns a WorktreeInfo with the worktree path and the base commit SHA
        (main's SHA at creation time) so diffs remain stable even if main
        advances during task execution.

        ``train`` — when supplied and ``train['order'] > 0``, the worktree is
        branched from the prior train member's branch tip instead of
        ``origin/main``.  See PRD § 9.4 for the full train-branching spec.
        ``train=None`` (default) and ``train['order'] == 0`` both fall through
        to the existing ``_freshen_main()`` path unchanged.

        If the worktree/branch already exist (e.g., from a requeued task),
        reuses them instead of failing — UNLESS ``expected_title`` is supplied
        and the existing worktree's stored title fails to match it (a recycled
        task id whose orphaned worktree holds unrelated WIP).  On mismatch the
        stale worktree is quarantined and a fresh one is created instead.
        ``expected_title=None`` (the default) skips this guard entirely, so all
        existing callers/tests are unaffected.

        ``recut_ruling`` — a pending re-cut ruling: raise
        :class:`RecutRulingViolation` before any git mutation while a prior
        incarnation of the branch survives.

        ``stack_on`` (``orchestrator/src/orchestrator/branch_stack.py::StackTarget``)
        — start the branch at that commit of a predecessor's branch instead
        of main, from the warm pool where there is one.  A train successor
        is stacked the same way on its predecessor's tip, so the two are
        exclusive (ValueError).  A stacked branch is returned only once the
        stack-base ledger answers the commit (else
        :class:`StackRecordUnconfirmed`), and its ``base_commit`` is that
        commit.
        """
        if stack_on is not None and _is_train_successor(train):
            raise ValueError(
                f'create_worktree({branch_name!r}): stack_on={stack_on} and a train '
                f'successor (train_id={train.get("id")!r}) both choose the base',
            )
        worktree_path = self.worktree_base / branch_name
        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        full_branch = f'{self.config.branch_prefix}{branch_name}'
        await self._refuse_prior_incarnation(branch_name, recut_ruling)

        # ── Ensure core.hooksPath is set ──────────────────────────────
        # The pre-commit hook in hooks/pre-commit strips .task/ from the
        # staging area on ALL branches.  core.hooksPath must point to
        # hooks/ (relative) so worktrees find the hook via their own
        # working tree.  Uses --replace-all rather than a plain set: a
        # plain `git config core.hooksPath hooks` is REFUSED by git (exit
        # 5, "cannot overwrite multiple values with a single value") if
        # the key ever ends up holding more than one value (e.g. an
        # external/manual `git config --add`), which would wedge every
        # future worktree-create.  --replace-all instead CONVERGES from
        # any prior state — absent, single, or duplicated — to exactly
        # one value, so this call is safe to run every time.
        #
        # Best-effort but LOUD (loud-over-silent-degradation, same shape as
        # disable_shared_repo_auto_maintenance below): --replace-all converges
        # from a duplicated key but NOT from every failure mode — e.g.
        # .git/config.lock contention with a concurrent orchestrator/merge
        # worker, or a read-only shared .git under the OS-sandbox write-set.
        # Discarding the rc is precisely what let the exit-5 duplicate-value
        # jam run unnoticed on every worktree-create, so log a non-zero rc
        # rather than raising (a wrong hooksPath must not block dispatch).
        rc, _, stderr = await _run(
            ['git', 'config', '--replace-all', 'core.hooksPath', 'hooks'],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                'create_worktree: failed to set core.hooksPath on %s '
                '(rc=%s): %s',
                self.project_root, rc, stderr.strip(),
            )

        # ── Disable auto-gc/maintenance on the shared repo ─────────────
        # PRD os-sandbox α5 (D2 corollary): reassert gc.auto=0 /
        # maintenance.auto=false on every worktree-create so background
        # auto-gc never fires under the narrow shared-.git write-set (and
        # any config drift/re-clone is re-covered).  Idempotent & best-effort
        # (never raises) — safe to run every time.  Like the core.hooksPath
        # block above it uses --replace-all, so it converges from a
        # duplicated key too.
        await self.disable_shared_repo_auto_maintenance()

        # ── Resolve start-ref: a stack commit or freshened main ─────────
        # PRD § 9.4: a train member with order > 0 branches from the prior
        # member's tip, *train_tip*, so the chain is contiguous (the guard
        # raising RuntimeError on a missing predecessor is in
        # _resolve_predecessor_tip).  *stack_on* names the commit for any
        # other stacked branch.  The two are exclusive (checked above), and
        # *stack* is whichever applies.  order=0 (degenerate train) and
        # train=None without stack_on both fall through to _freshen_main().
        train_tip = (
            await self._train_stack_target(train, branch_name)
            if _is_train_successor(train) else None
        )
        stack = stack_on or train_tip
        if stack is not None:
            start_ref = stack.commit
        else:
            # ── Freshen main from remote (best-effort) ────────────────────
            # If origin/main has advanced since session start, use the remote-
            # tracking ref as the worktree base so agents start from the freshest
            # code.  Falls back to local main silently when no remote is configured
            # (e.g. in test repos).  Never mutates the local main ref — that would
            # interfere with advance_main's CAS logic.
            start_ref = await self._freshen_main()
        logger.info('create_worktree: start ref=%s', start_ref)

        # Capture the freshened ref's SHA (used as stable base for diffs)
        rc, base_sha, _ = await _run(
            ['git', 'rev-parse', start_ref] if stack is None
            else ['git', 'rev-parse', '--verify', f'{start_ref}^{{commit}}'],
            cwd=self.project_root,
        )
        if rc != 0:
            if stack is not None:
                # Falling back to main would silently violate the stacking
                # invariant (a train's, or a dependent's started early on its
                # predecessor), so raise instead.
                raise RuntimeError(
                    f'create_worktree: stack commit {start_ref!r} of '
                    f'{stack.branch!r} does not resolve to a commit (rc={rc}); '
                    f'{full_branch} is not created on {self.config.main_branch} '
                    f'instead'
                )
            logger.warning(
                'create_worktree: rev-parse %s failed (rc=%d) — falling back to local %s',
                start_ref, rc, self.config.main_branch,
            )
            start_ref = self.config.main_branch
            rc, base_sha, _ = await _run(
                ['git', 'rev-parse', start_ref],
                cwd=self.project_root,
            )
            if rc != 0:
                raise RuntimeError(
                    f'create_worktree: rev-parse of local {start_ref} also failed (rc={rc})'
                )

        # ── Warm-lane pool (ζ): try to allocate a pre-seeded lane ──────────
        # Only for non-train, non-reuse-by-name fresh dispatches.  Train-
        # stacked members (predecessor-tip branching) and identity-guard
        # reuse-by-name have bespoke logic below; pooling them is out of ζ's
        # scope and the cold path stays correct.
        # Pool exhaustion / absent seed script / seed failure all fall through
        # to the unchanged cold path below (inv.6: never block/deadlock).
        if (
            self.warm_lane_pool is not None
            and (train is None or train.get('order', 0) == 0)
            and not await self._is_registered_worktree(worktree_path)
        ):
            pool_info = await self.acquire_warm_lane(
                branch_name, start_ref, expected_title=expected_title, stack_on=stack_on,
            )
            if isinstance(pool_info, WorktreeInfo):
                if stack is not None:
                    return await self._confirm_stack_base(full_branch, stack, pool_info)
                return pool_info
            # β: pool is enabled — no cold-path fall-through.  Route discriminant
            # to the appropriate exception so callers get typed failure signals.
            if pool_info is WarmLaneUnavailable.EXHAUSTED:
                # Task 2984 (PRD α): APPEND the typed census to the message
                # (prefix preserved so bare pytest.raises sites with no match=
                # stay green) via the single render() shared with the WARNING
                # at the EXHAUSTED return.
                census = self._assemble_warm_lane_census()
                raise WarmLanePoolExhausted(
                    f'warm-lane pool exhausted for branch {branch_name!r}; '
                    f'requeue — {census.render()}'
                )
            if pool_info is WarmLaneUnavailable.DISK_PRESSURE:
                raise WarmLaneDiskPressure(
                    f'warm-lane seed disk pressure for branch {branch_name!r}; requeue'
                )
            if pool_info is WarmLaneUnavailable.SOFT_PRESSURE:
                raise WarmLaneSoftPressure(
                    f'warm-lane soft-floor backpressure for branch {branch_name!r}; '
                    f'defer/requeue'
                )
            if pool_info is WarmLaneUnavailable.BASE_ABSENT:
                raise WarmLanePoolHardDown(
                    f'warm-lane base absent (host-scoped pool hard-down) for '
                    f'branch {branch_name!r}; requeue (fail-open) — run '
                    f'reify/scripts/ensure-warm-base.sh'
                )
            if pool_info is WarmLaneUnavailable.RESEED_CONTAMINATED:
                # Data-integrity / reseed-consistency fault (task 2854): the
                # fresh reseed left the lane carrying a prior occupant's
                # commits. Requeue (WarmLaneRequeue) to re-acquire a DIFFERENT
                # lane rather than dispatch onto the stale tree — never a
                # cold-path fall-through onto the contaminated content.
                raise WarmLaneReseedContaminated(
                    f'warm-lane reseed contamination for branch {branch_name!r} '
                    f"(lane retained a prior occupant's commits beyond base); "
                    f'requeue to re-acquire a different lane (task 2854)'
                )
            if pool_info is WarmLaneUnavailable.LANE_LOCK_CONTENDED:
                # Another live consumer holds <lane_dir>.lock: acquire's own
                # bounded hold timed out, or seed exited 77.  Transient
                # shared-resource contention: requeue (WarmLaneRequeue), and
                # say so.  The message deliberately never mentions disk
                # pressure; see WarmLaneLockContention.
                raise WarmLaneLockContention(
                    f'warm-lane lane lock contention for branch {branch_name!r} '
                    f'(another consumer holds the lane lock); requeue'
                )
            if pool_info is WarmLaneUnavailable.LANE_LOCK_TIMEOUT:
                # Transient shared-resource contention (task 4930): the seed
                # lost the bounded <lane_dir>.lock wait to a live holder
                # (rc=124), so the script never ran and the lane is untouched.
                raise WarmLaneLockTimeout(
                    f'warm-lane seed lost the {_SEED_WARM_LANE_LOCK_WAIT_SECS}s '
                    f'<lane>.lock wait (rc={_SEED_WARM_LANE_LOCK_TIMEOUT_RC}) for '
                    f'branch {branch_name!r} — a concurrent GC reseed / thin / '
                    f'seed still holds it; requeue (transient contention)'
                )
            if pool_info is WarmLaneUnavailable.STEAL_FAILED:
                # Pool pressure (task 4930): the reclaim-on-exhaustion safety
                # valve stole one or more DIFFERENT lanes and every one failed
                # to provision, or a retry found no further eligible victim.
                # The message deliberately states NO lane count: STEAL_FAILED is
                # returned from two places — the driver after
                # _WARM_LANE_STEAL_MAX_ATTEMPTS failures, and the impl after a
                # SINGLE attempt when no further victim remains — so any fixed
                # number would be a lie half the time, which is the exact defect
                # the FAULT rewrite below removes. The per-lane detail (each
                # lane and the sentinel it produced) is in the preceding
                # `acquire_warm_lane: steal-retry` WARNING. Carry the SAME typed
                # census the EXHAUSTED row above appends, via the single shared
                # render(), so an operator sees the pinned/free counts that
                # drove the steal pressure in the same line.
                census = self._assemble_warm_lane_census()
                raise WarmLaneStealFailed(
                    f'warm-lane reclaim-on-exhaustion steal failed for branch '
                    f'{branch_name!r}: every stolen lane failed to provision, or '
                    f'no further eligible victim remained (at most '
                    f'{_WARM_LANE_STEAL_MAX_ATTEMPTS} attempts per acquire); the '
                    f'per-lane detail is in the preceding `acquire_warm_lane: '
                    f'steal-retry` WARNING. Requeue — {census.render()}'
                )
            if pool_info is WarmLaneUnavailable.DISABLED:
                # A PROGRAMMING ERROR, not an infra fault: the caller reached
                # acquire_warm_lane without first checking
                # `self.warm_lane_pool is not None`. Split out of the
                # fall-through below (task 4930) so the message names the bug
                # instead of borrowing seed/worktree-add wording that cannot
                # apply — DISABLED short-circuits before any lane is touched.
                # Still a RuntimeError, so blocked+L1 surfaces the bug rather
                # than requeueing forever against a pool that is switched off.
                raise RuntimeError(
                    f'warm-lane acquire returned DISABLED for branch '
                    f'{branch_name!r} — programming error: the caller invoked '
                    f'acquire_warm_lane without checking `warm_lane_pool is '
                    f'not None` first. No lane was touched.'
                )
            # Residual FAULT → RuntimeError reuses existing blocked+L1 plumbing:
            # an unclassified infra fault genuinely is a per-task block.
            #
            # Task 4930 rewrote this message. It used to claim "seed/worktree-add
            # failure, absent seed script, or pool disabled". ONE of those three
            # was wrong: a disabled pool is DISABLED, handled just above, and
            # never reaches here. The other two are genuine FAULT producers and
            # are kept — in particular an absent seed SCRIPT is rc=127, which
            # _seed_rc_to_unavailable maps to FAULT (an absent CoW BASE is the
            # different rc=76 → BASE_ABSENT/WarmLanePoolHardDown condition; do
            # not conflate them). The real defect was that the old text stopped
            # at three terse causes and never pointed at the journal line whose
            # traceback already carried the actual root cause.
            raise RuntimeError(
                f'warm-lane acquire fault for branch {branch_name!r}: the pool '
                f'could not provision a lane and the failure matched none of '
                f'the typed requeue classes (WarmLanePoolExhausted, '
                f'WarmLaneDiskPressure, WarmLaneSoftPressure, '
                f'WarmLanePoolHardDown, WarmLaneReseedContaminated, '
                f'WarmLaneLockContention, WarmLaneLockTimeout, WarmLaneStealFailed). '
                f'Actual producers: '
                f'a `git worktree add` failure; a seed script fault (including '
                f'rc=127, script absent from the lane); a lane-reset fault that '
                f'persisted across the in-process retry; or an unexpected '
                f'exception during provisioning, such as a conflicted index on '
                f'a recycled lane or a branch already checked out in another '
                f'worktree. The root cause is in the preceding '
                f'`acquire_warm_lane:` WARNING and its traceback — read that, '
                f'not this message.'
            )

        # If worktree already exists, reuse it (common after requeue) —
        # but ONLY if it is a real registered git worktree.  A stale
        # directory (e.g. containing only .task/ state files from a previous
        # run) must be removed so a fresh worktree can be created.
        if worktree_path.exists():
            reuse_ok = await self._is_registered_worktree(worktree_path)
            # ── Identity guard (Fix C, defense-in-depth) ──────────────
            # A registered worktree whose stored title does not match the
            # live task's title is a recycled-id collision: the dir name
            # equals the new task's numeric id but the contents belong to a
            # deleted task.  Quarantine it (preserving its WIP) and fall
            # through to a fresh create.  identities_match fails open, so a
            # title-less legacy worktree is reused as before.
            if reuse_ok and expected_title is not None:
                stored_title = read_worktree_title(worktree_path)
                if not identities_match(stored_title, expected_title):
                    logger.warning(
                        'create_worktree: reuse identity MISMATCH for %s — '
                        'stored title %r != expected %r; quarantining and '
                        'creating fresh',
                        worktree_path, stored_title, expected_title,
                    )
                    outcome = await self.quarantine_worktree(
                        worktree_path, branch_name, 'reuse-identity-mismatch',
                        stored_title=stored_title,
                    )
                    # Relocate (not delete) the foreign sibling .task-meta
                    # root alongside the quarantined worktree — mirrors the
                    # cold-reattach guard's identical call below; see
                    # _relocate_foreign_meta_root's docstring. Skipped when
                    # outcome.dest is None (relocation failed): worktree_path is
                    # still a live registered worktree, so the elif
                    # self-heal branch below raises rather than destroying
                    # anything, and the sidecar is correctly left in place.
                    if outcome.dest is not None:
                        await self._relocate_foreign_meta_root(worktree_path, outcome.dest)
                    reuse_ok = False
            if reuse_ok:
                logger.info(f'Reusing existing worktree at {worktree_path} on branch {full_branch}')

                # Save any uncommitted tracked work before rebasing
                # (.task/ is gitignored so plan.json is unaffected)
                await self.commit(
                    worktree_path,
                    'chore: save WIP before requeue rebase',
                )

                rebased, base_ref = await self._move_reused_branch_onto_base(
                    worktree_path, full_branch, stack_on=stack_on, train_tip=train_tip,
                )
                # The worktree's own merge-base: race-immune to concurrent
                # base-ref advances during rev-parse / rebase, and truthful
                # when the move failed and the branch stayed on its old base.
                _, mb_out, _ = await _run(
                    ['git', 'merge-base', base_ref, 'HEAD'],
                    cwd=worktree_path,
                )
                actual_base = mb_out.strip() or base_sha.strip()
                if not rebased:
                    _log_reused_on_old_base(worktree_path, train, actual_base)

                await arm_worktree_hooks(worktree_path)
                # Re-run on reuse so the requeued agent re-acquires a free
                # port and re-patches its .mcp.json.  The script must be
                # idempotent (return the same port for the same worktree dir)
                # to avoid leaking ports across requeues — see the docstring
                # of _provision_reify_debug_port for the full contract.
                port = await self._provision_reify_debug_port(worktree_path)
                reused = WorktreeInfo(
                    path=worktree_path,
                    base_commit=actual_base,
                    reify_debug_port=port,
                )
                if stack is not None and rebased:
                    return await self._confirm_stack_base(full_branch, stack, reused)
                return reused
            elif worktree_path.exists():
                # The directory exists but git does not recognize it as a
                # registered worktree.  Two very different cases share this
                # branch, and conflating them is what destroyed live work in
                # esc-4146-268 (the silent rmtree below):
                #   (a) a genuinely stale leftover — only .task/ residue (and/
                #       or empty), no .git link, no branch — safe to remove;
                #   (b) a de-registered LIVE worktree whose admin entry was
                #       lost (reify's symlink migration, or a stray prune) —
                #       its .git link or source files are still on disk, or
                #       its task branch still carries commits.  Deleting it
                #       destroys work, including the gitignored .task/plan.json
                #       that git cannot restore.
                # Discriminate git-independently (so the gate still holds under
                # ENOSPC / total git failure): a .git link present, or content
                # beyond .task/, or a branch with commits beyond main => live.
                # Mirror _cleanup_leftover_branch: raise rather than delete
                # anything live (RuntimeError from create_worktree routes to
                # blocked + L1, non-stranding via Harness Fix #1a — see below).
                entries = {p.name for p in worktree_path.iterdir()}
                has_git_link = '.git' in entries
                has_substantive_content = bool(entries - {'.task', '.git'})
                rc_v, _, _ = await _run(
                    ['git', 'rev-parse', '--verify', full_branch],
                    cwd=self.project_root,
                )
                branch_has_work = (
                    rc_v == 0
                    and await self._branch_has_commits_beyond_main(full_branch)
                )
                if has_git_link or has_substantive_content or branch_has_work:
                    raise RuntimeError(
                        f'create_worktree: refusing to delete directory '
                        f'{worktree_path} — it looks like a live worktree whose '
                        f'git registration was lost (a .git link is present, '
                        f'source files exist, or branch {full_branch!r} carries '
                        f'commits beyond {self.config.main_branch}). Deleting '
                        f'would destroy work, including the gitignored .task/ '
                        f'plan state that git cannot restore. Recover by '
                        f're-registering it (`git worktree repair '
                        f'{worktree_path}`) and re-dispatching, or quarantine it '
                        f'manually once any wanted work is preserved. (fail-safe; '
                        f'was the silent rmtree at git_ops.py:702)'
                    )
                if self._refuse_foreign_band(
                    worktree_path, frozenset(), 'create_worktree-self-heal',
                ):
                    # Refused: the WARNING has already been emitted by the
                    # helper. This site's legitimate target is always a
                    # non-band task worktree, so this branch is unreachable
                    # in real usage — pure defense-in-depth. Never delete a
                    # protected band here; leave it in place (the `git
                    # worktree add` below will then fail loudly on the
                    # still-non-empty directory rather than silently
                    # destroying foreign-band content).
                    pass
                else:
                    logger.warning(
                        f'Directory {worktree_path} exists but is NOT a registered '
                        f'git worktree, and holds no live work (no .git link, only '
                        f'.task/ residue, branch has no commits beyond '
                        f'{self.config.main_branch}) — removing stale directory and '
                        f'creating fresh worktree'
                    )
                    await remove_tree(worktree_path)

        # If the branch ref already exists (stale from a previous run, or — the
        # 3576 trigger — still checked out in a leftover worktree), clean it up
        # ONLY when deterministically non-destructive.  The old code ran a blind
        # `git branch -D` and ignored its rc: when the branch was checked out in
        # a leftover worktree the delete silently failed, then `git worktree add`
        # raised the opaque "a branch named ... already exists" (2026-05-29).
        # Worse, a blind delete of a branch carrying commits beyond main would
        # have destroyed orphan work.  Hard rule: never delete uncommitted WIP
        # or orphan commits — prove the cleanup is non-destructive, else raise
        # (→ blocked + L1, now non-stranding via Harness Fix #1a).
        rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', full_branch],
            cwd=self.project_root,
        )
        if rc == 0:
            # ── γ reattach guard (cold path) ──────────────────────────────
            # Mirrors acquire_warm_lane's create-once γ reattach site: if the
            # leftover branch's worktree dir is gone (e.g. the stranded-in-
            # progress reconciler's stale-lock path reaped it via
            # cleanup_worktree, which retains a branch carrying commits
            # beyond main) AND the branch still carries commits beyond main,
            # re-attach and resume it instead of raising via
            # _cleanup_leftover_branch. _orphan_has_commits is existence-
            # gated (False for a nonexistent/zero-commit branch), so brand-
            # new task ids fall through to _cleanup_leftover_branch /
            # fresh-create unchanged.
            if not worktree_path.exists() and await self._orphan_has_commits(full_branch):
                reattached = await self._reattach_cold_worktree(
                    worktree_path, full_branch,
                    branch_name=branch_name, expected_title=expected_title,
                    keep_stack=_is_train_successor(train), stack_on=stack_on,
                )
                if reattached is not None and stack_on is not None:
                    return await self._confirm_stack_base(full_branch, stack_on, reattached)
                if reattached is not None:
                    return reattached
                # Mismatch quarantined full_branch — skip
                # _cleanup_leftover_branch (it would rev-list a now-gone
                # branch, hit the fail-safe True, and raise spuriously).
            else:
                await self._cleanup_leftover_branch(full_branch, branch_name)

        # Branch first, then a retried add of it: `git worktree add -b` creates
        # its branch BEFORE the step that races concurrent `.git/worktrees/`
        # churn, so retrying `-b` itself would fail on its own leftover branch.
        rc, out, err = await _run(
            ['git', 'branch', full_branch, start_ref], cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(
                f'Failed to create worktree: git branch {full_branch} '
                f'{start_ref} failed (rc={rc}); stderr={err!r}; stdout={out!r}'
            )
        rc, out, err, attempts = await self._worktree_add_with_retry(
            worktree_path, full_branch, label='create_worktree', detach=False,
        )
        if rc != 0:
            raise RuntimeError(
                f'Failed to create worktree: git worktree add {worktree_path} '
                f'{full_branch} failed after {attempts} attempt(s) (rc={rc}); '
                f'stderr={err!r}; stdout={out!r}'
            )

        logger.info(
            'Created worktree at %s on branch %s (base=%s)',
            worktree_path, full_branch, base_sha[:8],
        )

        # Re-capture base from the worktree's own merge-base after
        # positioning.  merge-base from inside the freshly-created worktree
        # is race-immune to concurrent main advances between rev-parse and
        # `git worktree add`: it is the fork point of HEAD with the
        # freshened start_ref regardless of when main advanced.  We use
        # start_ref (the ref the worktree was actually based on — may be
        # origin/main when local main lags) rather than
        # self.config.main_branch, so the freshen-from-remote semantic is
        # preserved (see test_create_worktree_freshens_from_remote).
        _, mb_out, _ = await _run(
            ['git', 'merge-base', start_ref, 'HEAD'],
            cwd=worktree_path,
        )
        post_create_base = mb_out.strip() or base_sha.strip()
        await arm_worktree_hooks(worktree_path)
        port = await self._provision_reify_debug_port(worktree_path)
        created = WorktreeInfo(
            path=worktree_path,
            base_commit=post_create_base,
            reify_debug_port=port,
        )
        if stack is not None:
            return await self._confirm_stack_base(full_branch, stack, created)
        return created

    async def _move_reused_branch_onto_base(
        self, worktree_path: Path, full_branch: str, *,
        stack_on: StackTarget | None, train_tip: StackTarget | None,
    ) -> tuple[bool, str]:
        """Move the reused *full_branch* in *worktree_path* onto the base it
        is dispatched on; return whether it moved, and the ref its base is
        measured against.

        A stack target re-stacks the branch's own delta onto it (raising
        RestackFailed when that stops).  A train successor rebases onto its
        predecessor's tip, *train_tip*, so the stacking invariant holds across
        requeues.  Any other branch is un-stacked from an unlanded base, then
        rebased onto main.  Plan revalidation needs this: the architect must
        see current file contents from the right base.

        rebase_preserving_task_commits, not the bare primitive, guards against
        a silent branch-reset wipe (task 2403); its BranchResetError
        propagates to _drive()'s exception handler.
        """
        if stack_on is not None:
            await self._restack_reused_branch(worktree_path, full_branch, stack_on)
            return True, stack_on.commit
        if train_tip is not None:
            rebased = await self.rebase_preserving_task_commits(
                worktree_path, onto=train_tip.commit,
            )
            return rebased, train_tip.branch
        rebased = await self._rebase_requeued_onto_main(
            worktree_path, full_branch, keep_stack=False,
        )
        return rebased, self.config.main_branch

    async def _reattach_cold_worktree(
        self,
        worktree_path: Path,
        full_branch: str,
        *,
        branch_name: str,
        expected_title: str | None = None,
        keep_stack: bool = False,
        stack_on: StackTarget | None = None,
    ) -> 'WorktreeInfo | None':
        """Re-attach ``worktree_path`` to a surviving orphan ``full_branch``.

        Called by :meth:`create_worktree`'s cold path (the γ reattach guard)
        when the worktree directory is gone but the branch still carries
        commits beyond main — the reaped-but-retained shape left behind by
        ``cleanup_worktree`` -> ``_delete_branch_if_on_main``. Mirrors
        :meth:`acquire_warm_lane`'s create-once γ reattach site
        (``git worktree add`` with no ``-b``, raise-not-destroy on failure,
        delegate the resume tail to :meth:`_reuse_warm_lane`) minus the
        warm-lane-pool-only seeding/route-recording calls, which do not apply
        to the cold (unpooled) path.

        Base-ref divergence: unlike :meth:`create_worktree`'s fresh-create
        tail — which computes its merge-base off the freshened ``start_ref``
        (may be ``origin/main`` when local main lags, preserving the
        freshen-from-remote semantic; see
        ``test_create_worktree_freshens_from_remote``) — the resume tail
        here (:meth:`_reuse_warm_lane`) rebases onto ``self.config.
        main_branch`` (LOCAL main only). A resumed cold worktree may
        therefore start from a staler base than a worktree freshly created
        in the same dispatch tick. This matches :meth:`acquire_warm_lane`'s
        γ reattach tail exactly (same tradeoff, same delegate), so cold and
        warm re-attach stay consistent with each other — it just means a
        cold re-attach is not guaranteed to reflect a same-tick remote
        fetch the way a fresh create would.

        Identity guard (mirrors the REUSE path's ``expected_title`` guard on
        create_worktree's reuse-existing block, git_ops.py ~3564-3576):
        once the orphan is attached above, if *expected_title* is not
        ``None`` its stored title — read via :func:`read_worktree_title`,
        which resolves the sibling ``.task-meta/<branch_name>`` root first
        (the only root that can survive a gone worktree dir) — is compared
        against *expected_title* via :func:`identities_match`. A confirmed
        mismatch means the orphan belongs to a DIFFERENT (deleted) task
        whose id was recycled: the attached worktree + branch are
        quarantined (preserving the WIP) and ``None`` is returned so the
        caller falls through to a fresh create. The check runs AFTER the
        attach (not before) because :meth:`quarantine_worktree` ->
        :meth:`rename_worktree` starts with ``git worktree move``, which
        requires a registered worktree directory — attaching first is
        non-destructive and is what makes that existing primitive usable
        unchanged here. ``identities_match`` fails open (returns ``True``)
        when either side is blank, so a title-less legacy orphan is never
        falsely quarantined. ``expected_title=None`` (the default) skips the
        guard entirely, so every existing caller is unaffected.

        Args:
            branch_name: The bare branch name (no ``branch_prefix``) — used
                only for the identity-guard quarantine relocation
                (:meth:`quarantine_worktree` takes the bare name and derives
                the full branch itself).
            expected_title: The live task's title, or ``None`` to skip the
                identity guard.
            keep_stack: Passed to :meth:`_reuse_warm_lane`; True for a train
                successor, which keeps its predecessor's commits.
            stack_on: Passed to :meth:`_reuse_warm_lane`: re-stack onto it.

        Raises:
            RuntimeError: ``git worktree add`` failed (e.g. *full_branch* is
                still checked out in another live worktree). The branch is
                left intact; the caller's RuntimeError routes to blocked+L1
                (non-stranding via Harness Fix #1a) rather than destroying
                anything.

        Returns:
            WorktreeInfo for the resumed worktree; or ``None`` if a confirmed identity
            mismatch caused the orphan to be quarantined — the caller must
            fall through to a fresh create.
        """
        logger.info(
            'create_worktree: cold-path reattach — orphan %s has commits; '
            'attaching %s without -b',
            full_branch, worktree_path,
        )
        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        rc, _, err = await _run(
            ['git', 'worktree', 'add', str(worktree_path), full_branch],
            cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(
                f'create_worktree: refusing to reset {full_branch!r} — it '
                f'carries commits beyond {self.config.main_branch} and '
                f'cannot be safely re-attached to {worktree_path} (git '
                f'worktree add failed: {err.strip()!r}). This would destroy '
                f'work. Inspect the branch and, once any wanted work is '
                f'preserved, remove the other worktree and retry: '
                f'`git branch -D {full_branch}` only after preserving work.'
            )

        # Identity guard — see docstring for why this runs after the attach.
        if expected_title is not None:
            stored_title = read_worktree_title(worktree_path)
            if not identities_match(stored_title, expected_title):
                logger.warning(
                    'create_worktree: cold-reattach identity MISMATCH for %s — '
                    'stored title %r != expected %r; quarantining orphan %s and '
                    'creating fresh',
                    worktree_path, stored_title, expected_title, full_branch,
                )
                outcome = await self.quarantine_worktree(
                    worktree_path, branch_name, 'cold-reattach-identity-mismatch',
                    stored_title=stored_title,
                )
                if outcome.dest is None:
                    # quarantine_worktree never raises — a None dest means
                    # the relocation could not complete, so the branch is
                    # STILL task/<branch_name> and worktree_path is STILL
                    # attached. Falling through here would make the caller's
                    # fresh `git worktree add -b` collide with both, surfacing
                    # the opaque "a branch named ... already exists" —
                    # precisely the regression _cleanup_leftover_branch's
                    # raise-not-destroy contract eliminated. Raise instead:
                    # nothing is deleted, and this routes to blocked+L1
                    # (non-stranding via Harness Fix #1a), matching this
                    # method's `git worktree add` failure branch above.
                    raise RuntimeError(
                        f'create_worktree: refusing to proceed for {worktree_path} '
                        f'— the orphan branch {full_branch!r} carries commits '
                        f'belonging to a different task (stored title '
                        f'{stored_title!r} != expected {expected_title!r}) and '
                        f'could not be quarantined. Nothing was deleted: the '
                        f'branch, its commits, and the re-attached worktree are '
                        f'intact. Inspect them and, once any wanted work is '
                        f'preserved, relocate them manually (`git worktree move` '
                        f'+ `git branch -m`) and re-dispatch.'
                    )
                # Relocate (not delete) the foreign sibling .task-meta root
                # alongside the quarantined worktree — see
                # _relocate_foreign_meta_root's docstring for why this must
                # be a move, not a delete. Placement is load-bearing: runs
                # AFTER read_worktree_title (which reads this same root to
                # detect the mismatch) and ONLY on this confirmed-mismatch
                # route — never on the match/fail-open path below, a
                # same-task resume whose own artifacts must be preserved.
                await self._relocate_foreign_meta_root(worktree_path, outcome.dest)
                return None

        return await self._reuse_warm_lane(
            worktree_path, full_branch, keep_stack=keep_stack, stack_on=stack_on,
        )

    async def create_interactive_worktree(
        self, slug: str, *, start_ref: str | None = None,
    ) -> 'InteractiveWorktreeInfo':
        """Mint an isolated interactive warm-worktree in the ``_iact-*`` band.

        Creates a fresh worktree at ``worktree_base/<iact_prefix><slug>`` on
        branch ``<branch_prefix><slug>``, based on *start_ref* (or the local
        ``main_branch`` tip, rev-parsed deterministically — no remote fetch),
        then CoW-seeds its ``target/`` by reusing :meth:`_seed_warm_lane`.

        **Isolation invariant I1**: this method NEVER references
        ``self.warm_lane_pool`` / ``self.spec_warm_lane_pool`` — the
        ``_iact-*`` band this method creates is structurally disjoint from
        the ``_lane-*`` dispatch pool and the ``_spec-*`` merge-speculation
        pool.

        **Branch namespace** (NOT disjoint): the branch is
        ``f'{branch_prefix}{slug}'`` — the SAME namespace shared with
        dispatch task branches and every other interactive slug. Only the
        on-disk ``_iact-*`` directory band is dedicated; the branch
        namespace is not. A leftover ``branch_prefix``-namespaced branch for
        this slug (a live dispatch task reusing the id, or a prior
        interactive session whose worktree directory was removed without
        deleting its branch) is handled exactly like :meth:`create_worktree`
        handles it: deleted when provably safe (no commits beyond main, no
        dirty tree — see :meth:`_cleanup_leftover_branch`), otherwise the
        create is refused with a ``RuntimeError`` rather than risk
        destroying work.

        **Concurrency**: cap-count + create-once are serialized by a
        per-instance lock (``_interactive_wt_lock``), so two concurrent
        calls on the SAME GitOps instance cannot both slip past the cap
        (TOCTOU-safe in-process; not cross-process).

        Unlike :meth:`acquire_warm_lane`, a seed failure is FAIL-SOFT: the
        worktree is retained (never removed) and ``warm=False`` is returned
        rather than raising — an interactive session should get a usable
        cold worktree rather than no worktree at all.

        Args:
            slug: caller-chosen claim identity; becomes both the branch
                suffix and the ``.task/interactive.json`` owner. Must match
                ``^[A-Za-z0-9][A-Za-z0-9._-]*$`` and must not contain
                ``'..'`` — it is interpolated directly into a filesystem
                path segment and a git branch name, so anything else raises
                ``ValueError`` immediately rather than risking an escaped
                path or an opaque git failure.
            start_ref: optional ref/SHA to pin as the base; defaults to the
                current local ``main_branch`` tip.

        Returns:
            InteractiveWorktreeInfo(path, branch, warm, base_ref).

        Raises:
            ValueError: slug fails the safe-charset validation above.
                Raised FIRST, before any state is inspected.
            InteractiveWorktreeLimitError: the on-disk ``_iact-*`` count under
                ``worktree_base`` is already at ``config.max_interactive_worktrees``.
                Raised before any git operation (REJECT policy).
            RuntimeError: start_ref/main_branch fails to resolve; a leftover
                branch for this slug provably carries work that would be
                destroyed by reuse (see :meth:`_cleanup_leftover_branch`); or
                ``git worktree add`` fails for another reason.
        """
        # ── Slug validation, FIRST — a caller bug independent of any state ──
        # slug is interpolated directly into a filesystem path segment and a
        # git branch name (see _INTERACTIVE_SLUG_RE).  '..' passes the
        # charset but is invalid in a git ref component, so it is rejected
        # separately here instead.
        if not _INTERACTIVE_SLUG_RE.match(slug) or '..' in slug:
            raise ValueError(
                f'create_interactive_worktree: invalid slug {slug!r} — must '
                f"match {_INTERACTIVE_SLUG_RE.pattern!r} and must not contain "
                f"'..' (it becomes both a path segment under "
                f'{self.worktree_base} and a git branch suffix).'
            )

        # ── Cap enforcement (REJECT) + create-once, serialized ────────────
        # _interactive_wt_lock guards count-through-`git worktree add` so two
        # concurrent callers on this instance can't both observe count < cap
        # and both create, overrunning the REJECT cap (TOCTOU) — mirrors
        # _spec_wt_create_lock's create-once serialization. In-process only.
        async with self._interactive_wt_lock:
            # Strictly filtered by iact_prefix so this never counts _lane-*/
            # _spec-*/_merge-verify/_offline-deep (isolation invariant I1).
            # Raw on-disk directory names, NOT cross-checked against `git
            # worktree list` — see InteractiveWorktreeLimitError's docstring.
            if self.worktree_base.exists():
                existing = sum(
                    1 for child in self.worktree_base.iterdir()
                    if child.is_dir() and child.name.startswith(self.config.iact_prefix)
                )
            else:
                existing = 0
            if existing >= self.config.max_interactive_worktrees:
                raise InteractiveWorktreeLimitError(
                    f'create_interactive_worktree({slug!r}): at cap — '
                    f'{existing}/{self.config.max_interactive_worktrees} '
                    f'{self.config.iact_prefix}* worktrees already exist under '
                    f'{self.worktree_base}. Free a slot (release one, or wait for '
                    f'the δ reaper) and retry.'
                )

            path = self.worktree_base / f'{self.config.iact_prefix}{slug}'
            full_branch = f'{self.config.branch_prefix}{slug}'

            ref_rc, ref_out, ref_err = await _run(
                ['git', 'rev-parse', start_ref or self.config.main_branch],
                cwd=self.project_root,
            )
            if ref_rc != 0:
                raise RuntimeError(
                    f'create_interactive_worktree: failed to resolve start ref '
                    f'{start_ref or self.config.main_branch!r}: {ref_err.strip()!r}'
                )
            base_ref = ref_out.strip()

            path.parent.mkdir(parents=True, exist_ok=True)

            # Self-heal a stale unregistered directory (mirrors acquire_warm_lane's
            # create-once branch) so `git worktree add` doesn't refuse a non-empty dir.
            if path.exists() and not await self._is_registered_worktree(path):
                if self._refuse_foreign_band(
                    path, frozenset({self.config.iact_prefix}),
                    'create_interactive_worktree-self-heal',
                ):
                    # Refused: the WARNING has already been emitted by the
                    # helper. Real candidates here are always this site's
                    # own iact band, so this branch is unreachable in real
                    # usage — pure defense-in-depth. Leave the directory in
                    # place rather than delete a foreign band.
                    pass
                else:
                    logger.warning(
                        'create_interactive_worktree: %s exists but is not registered; '
                        'removing stale directory (self-heal)', path,
                    )
                    await remove_tree(path)

            # Branch-namespace self-heal: full_branch shares config.branch_prefix
            # with dispatch task branches and other interactive slugs (see the
            # docstring's "Branch namespace" note), so a leftover ref for this
            # slug would otherwise collide with `git worktree add -b` below.
            # Mirror create_worktree's leftover-branch handling: clean it up
            # ONLY when _cleanup_leftover_branch proves it non-destructive (no
            # commits beyond main, no dirty tree); it raises RuntimeError
            # rather than delete anything it cannot prove safe.
            branch_exists_rc, _, _ = await _run(
                ['git', 'rev-parse', '--verify', full_branch], cwd=self.project_root,
            )
            if branch_exists_rc == 0:
                await self._cleanup_leftover_branch(full_branch, slug)

            add_rc, _, add_err = await _run(
                ['git', 'worktree', 'add', '-b', full_branch, str(path), base_ref],
                cwd=self.project_root,
            )
            if add_rc != 0:
                raise RuntimeError(
                    f'create_interactive_worktree: git worktree add failed for '
                    f'{path} (branch {full_branch!r}, base {base_ref!r}): '
                    f'{add_err.strip()!r}'
                )

        # .task-meta/<name>/interactive.json stamp for the δ reaper
        # (owner/created_at let the reaper age out worktrees with no activity
        # past the TTL). Written to the NEW .task-meta location ONLY (W11
        # gamma relocation; PRD `.task-meta` path-derivation contract: writes
        # new-path-only) — a worktree_base sibling of the worktree, so
        # `git add -A` in the lane can never stage it.
        stamp = {
            'owner': slug,
            'created_at': datetime.now(UTC).isoformat(),
            'branch': full_branch,
            'slug': slug,
        }
        meta_root = TaskArtifacts.meta_root_for(self.worktree_base, path.name)
        meta_root.mkdir(parents=True, exist_ok=True)
        (meta_root / 'interactive.json').write_text(json.dumps(stamp))

        # FAIL-SOFT (the key deviation from acquire_warm_lane): a seed fault
        # never removes the worktree and never raises — the worktree + stamp
        # above are retained either way, so the caller always gets a usable
        # worktree (warm or cold).  This is deliberately the opposite of
        # acquire_warm_lane, which removes the lane and returns FAULT/
        # DISK_PRESSURE on seed failure — that policy fits a pooled dispatch
        # lane (release the slot, let a future acquire retry); an interactive
        # session has no such retry path, so the worktree must survive.
        seed_rc = await self._seed_warm_lane(path, '--fresh-checkout')
        warm = seed_rc == 0
        if not warm:
            if seed_rc == 127:
                logger.warning(
                    'create_interactive_worktree: seed script absent for %s '
                    '(rc=127) — worktree retained but cold (warm=False)',
                    path,
                )
            else:
                logger.warning(
                    'create_interactive_worktree: seed failed (rc=%d) for %s '
                    '— worktree retained but cold (warm=False); fail-soft, '
                    'never removed on seed fault',
                    seed_rc, path,
                )

        return InteractiveWorktreeInfo(
            path=path, branch=full_branch, warm=warm, base_ref=base_ref,
        )

    def _scrub_seeded_lane_target(self, lane_dir: Path) -> None:
        """Delete configured glob-matched subtrees under a seeded lane's
        build-artifact dir so they regenerate fresh, per-lane (task 2315, BUG 3).

        The warm-lane CoW seed base's build-artifact dir (``target/`` by
        default) can contain generated artifacts that embed an ABSOLUTE
        path pointing back at the shared ``_merge-verify/target`` OUT_DIR
        they were originally generated under (e.g. tauri permission autogen
        files). ``cp -a --reflink``-seeding that base into a lane
        (:meth:`_seed_warm_lane`) copies those baked-in paths verbatim into
        every lane. Rather than rewriting the baked paths in place (fragile
        across TOML/binary formats), this deletes the configured subtrees
        so they regenerate fresh on first use.

        Args:
            lane_dir: The seeded lane's worktree root (build-artifact dir
                is resolved as ``lane_dir / reap_build_artifact_dirs[0]``,
                defaulting to ``lane_dir / 'target'``).

        No-op when :attr:`GitConfig.warm_lane_seed_scrub_globs` is empty
        (the default — opt-in, byte-identical). Best-effort: a glob
        matching nothing is a silent no-op, and any ``OSError`` during
        deletion is logged at WARNING and swallowed — never raises.
        """
        globs = self.config.warm_lane_seed_scrub_globs
        if not globs:
            return
        artifact_dir_name = (
            self.config.reap_build_artifact_dirs[0]
            if self.config.reap_build_artifact_dirs
            else 'target'
        )
        artifact_dir = lane_dir / artifact_dir_name
        try:
            for pattern in globs:
                for match in artifact_dir.glob(pattern):
                    if match.is_dir() and not match.is_symlink():
                        shutil.rmtree(match, ignore_errors=True)
                    else:
                        match.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                '_scrub_seeded_lane_target: failed to scrub %s under %s',
                globs, artifact_dir, exc_info=True,
            )

    async def _seed_warm_lane(
        self, lane_dir: Path, mode: str, *,
        lane_lock: SeedLaneLock = SeedLaneLock.TAKE,
    ) -> int:
        """Run seed-warm-lane.sh to CoW-seed the lane's target/ from the warm base.

        Invokes ``<lane_dir>/scripts/seed-warm-lane.sh <base_target> <lane_dir> <mode>``
        where *base_target* is the resolved base path and *mode* is ``'--fresh-checkout'``
        (``'--reset-in-place'`` refuses a non-empty ``target/``: any lane seeded before).

        **D8 gen-dir symlink resolution (reify activation-seam R1)**:
        When :attr:`warm_lane_base_target_path` is a symlink (e.g. ``target`` →
        ``.gen.N`` as created by ``ln -sfn .gen.N target`` in reify), the CONCRETE
        gen dir is resolved via ``base.parent / base.readlink()`` (relative-sibling
        join, NOT ``Path.resolve()``, to avoid tmp-prefix canonicalization drift).
        The resolved path is what gets passed to the script so ``cp -a --reflink``
        copies the gen dir contents rather than the symlink itself.

        For a plain directory or nonexistent path the raw path is passed unchanged
        (back-compat: default config where base == _merge-verify/target plain dir).

        The script lives in the LANE's own scripts dir (the lane's checked-out
        tree provides it, consistent with the debug-port script pattern).

        **Takes ``<lane_dir>.lock`` exclusively (task 2599)**: the seed
        subprocess is wrapped in an OUTER blocking exclusive
        ``flock -x <lane_dir>.lock`` spanning its full duration — nesting
        outside the INNER *shared* per-gen-dir lock above in the symlink
        branch (outer exclusive lane lock, inner shared gen lock; both held
        for the script's whole lifetime and auto-released on exit, including
        on holder crash). ``flock`` consumes its own leading args, so the
        script itself still only ever sees ``base_target lane_dir mode`` as
        its argv. This gives :meth:`thin_warm_lane`'s non-blocking T3
        ``flock -n`` a real counterparty: a concurrent release-thin and a
        re-acquire's seed can no longer both proceed against the same
        ``target/`` at once — see that method's "Lane-lock coupling gap"
        docstring note for the full race analysis (now closed).

        **``lane_lock``**: who holds ``<lane_dir>.lock`` during the seed —
        see :class:`SeedLaneLock`.  Only ``TAKE`` (the default:
        ``create_interactive_worktree``, ``prewarm_pool``,
        ``_ready_spec_lane``) builds the OUTER wrapper above; the INNER per-gen-dir
        ``flock -s <gen>.lock`` (symlink branch only; a different path) is
        taken in every mode.

        **Bounded wait, not unbounded (task 2599 amendment)**: seeding runs
        on the latency-sensitive warm-lane acquisition hot path, so the
        outer lock is acquired with ``-w _SEED_WARM_LANE_LOCK_WAIT_SECS``
        and ``-E _SEED_WARM_LANE_LOCK_TIMEOUT_RC`` rather than a plain
        unbounded ``flock -x`` — ``flock`` only auto-releases a lock on
        holder *death*, never on a stuck-but-live process, so an unbounded
        wait could stall lane acquisition (and therefore task dispatch)
        indefinitely against a live-but-wedged holder (thin's ``rm -rf``, GC
        reclaim, or another seed). ``-E`` gives the timeout its own exit
        code, mirroring ``timeout(1)``'s well-known 124 "command timed out"
        convention, so it is logged as a distinct, diagnosable condition
        rather than folded into the generic non-zero-fault warning below.
        This is deliberately fail-CLOSED, not fail-open: unlike
        :meth:`merge_verify_lease`'s contended-flock fallback (that flock is
        a secondary/observational lease over a primary enforced elsewhere,
        so proceeding without it is safe), ``<lane_dir>.lock`` IS the
        primary mutual-exclusion mechanism this task establishes —
        proceeding without it on timeout would silently reopen the exact
        race this task closes. No retry is added either: every existing
        caller already treats any non-zero rc as a fault (cold fallback /
        release-and-retry / escalate — see the callsites below), so a
        timeout is handled identically to any other seed fault, and
        stacking an in-method retry on top of the bounded wait would only
        extend the hot-path stall this timeout exists to bound.

        Returns:
            0   — script ran and exited 0 (seed succeeded, lane is warm).
            75  — script exited 75 (EX_TEMPFAIL, disk-pressure discriminant).
                  On a lane script that lacks the flag below this ALSO covers a
                  lane-lock refusal — see 77.
            77  — script exited 77: a lane-lock REFUSAL, i.e. another live
                  consumer holds <lane_dir>.lock.  Reached only when
                  _SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG was passed (decided per
                  lane, fails CLOSED).
            124 — outer <lane_dir>.lock wait timed out after
                  _SEED_WARM_LANE_LOCK_WAIT_SECS — a live-but-wedged lock
                  holder; the script itself never ran (task 2599 amendment).
            1..N — script exited with any other non-zero code (generic fault).
            127 — script absent (command-not-found sentinel).
            127 — any unexpected exception (non-zero sentinel, never raises).

        Callers must use ``rc == 0`` for success and may inspect the exact
        code to discriminate disk-pressure (75), a lane-lock refusal by the
        script (77), or a lock-wait timeout on OUR outer lock (124, see
        ``_SEED_WARM_LANE_LOCK_TIMEOUT_RC``) from a generic fault (any other
        non-zero).  77 and 124 are both contention on ``<lane_dir>.lock`` but
        from opposite sides: 77 is the SCRIPT refusing, 124 is THIS method
        timing out waiting.

        An rc-0 seed's ``[warn]``/``[error]`` stderr lines are logged at
        WARNING, since each one is a fail-open degradation the seed survived.
        """
        try:
            script = lane_dir / 'scripts' / 'seed-warm-lane.sh'
            if not script.exists():
                logger.debug('_seed_warm_lane: seed script absent at %s', script)
                return 127  # command-not-found sentinel
            # task 2599: outer exclusive lane lock spans the ENTIRE seed
            # subprocess below (both branches), giving thin_warm_lane's
            # T3 flock -n a real counterparty — see the "Takes <lane_dir>.lock
            # exclusively" docstring note above. Bounded via -w/-E (task 2599
            # amendment) — see the "Bounded wait, not unbounded" docstring
            # note — so a live-but-wedged holder fails closed with a
            # distinct, diagnosable rc instead of stalling this hot path
            # forever.
            lane_lock_file = lane_lock_path(lane_dir)
            lane_lock_flock = (
                [
                    'flock', '-x',
                    '-w', str(_SEED_WARM_LANE_LOCK_WAIT_SECS),
                    '-E', str(_SEED_WARM_LANE_LOCK_TIMEOUT_RC),
                    str(lane_lock_file),
                ]
                if lane_lock is SeedLaneLock.TAKE
                else []
            )
            # reify 5556: whenever the lane lock is already held — by the outer
            # wrapper above (TAKE) or by our caller (HELD_BY_CALLER) — seed
            # must NOT re-open+flock the same file. reify's seed-warm-lane.sh
            # acquires ${LANE_DIR}.lock by DEFAULT under --fresh-checkout as of
            # reify 7b20d010c6 (task 5354) — previously opt-in via --lane-lock
            # — and flock is not re-entrant across a process tree, so the
            # script's own flock -n self-refuses against the held lock and
            # exits 75. That 75 WAS indistinguishable from genuine disk
            # pressure at _seed_rc_to_unavailable, so every dispatch requeued as
            # WarmLaneDiskPressure with agent_invocations=0, released the lane,
            # and re-picked the same lowest-index free lane: a fleet-wide
            # dispatch livelock (349 requeues / 4 completions per day).
            # (A lane whose script supports the flag appended just below
            # reports that refusal as 77 instead — legible, but still a
            # refusal.)  --assume-lane-lock-held is the sanctioned opt-out for
            # exactly this caller shape.
            #
            # Capability-probed rather than passed blind: `script` is the LANE's
            # own checked-out copy, so a lane sitting on a pre-5354 base would
            # reject the unknown flag as a usage error (exit 2) and turn a
            # working seed into a hard fault. Probe absent → omit the flag and
            # keep the pre-5354 behaviour, where the script never self-locks.
            seed_flags: list[str] = []
            if (
                lane_lock is not SeedLaneLock.LEFT_TO_SCRIPT
                and _seed_script_supports_assume_lane_lock_held(script)
            ):
                seed_flags.append(_SEED_ASSUME_LANE_LOCK_HELD_FLAG)
            # Opt in to the distinct lane-lock refusal code so a refusal
            # arrives as 77 instead of 75 (see
            # _SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG).  Capability-probed for the
            # same per-lane-vintage reason as the flag above, failing CLOSED to
            # today's rc-75 behaviour.
            #
            # Deliberately NOT gated on lane_lock, unlike the flag above: the
            # refusal arms it names are reachable whenever the SCRIPT
            # self-locks (LEFT_TO_SCRIPT, or a script that cannot be told the
            # lock is held), so gating it would make it inert in the cases it
            # exists for; passing it always is safe because the script accepts
            # it as inert wherever no refusal is reachable, never as a usage error.
            if _seed_script_supports_distinct_lock_refusal_rc(script):
                seed_flags.append(_SEED_DISTINCT_LOCK_REFUSAL_RC_FLAG)
            base_path = self.warm_lane_base_target_path
            if base_path.is_symlink():
                # D8: resolve relative-sibling symlink (target -> .gen.N) to the
                # concrete gen dir so the cp receives the directory, not the symlink.
                gen_dir = base_path.parent / base_path.readlink()
                base_target = str(gen_dir)
                # D8 reader-refcount GC: hold a shared lock (flock -s) on the per-gen
                # lock file for exactly the cp lifetime.  A concurrent reify GC rewrite
                # (flock -n -x) is deferred while the shared lock is held, preventing a
                # torn read (ENOENT mid-walk).  Lock auto-released on script exit.
                lock_path = gen_dir.with_name(gen_dir.name + '.lock')
                if not lock_path.exists():
                    # The lock file should be pre-created by reify alongside the gen dir.
                    # flock(1) creates it if absent, but the resulting inode is unshared
                    # with reify's exclusive locker — the GC protocol is desynced.
                    # Log at debug so a missing lock file surfaces rather than degrading
                    # silently to an ineffective lock.
                    logger.debug(
                        '_seed_warm_lane: lock file %s does not pre-exist — '
                        'flock will create a new inode unshared with reify GC; '
                        'this indicates a reify/DF gen-dir protocol mismatch',
                        lock_path,
                    )
                cmd = [
                    *lane_lock_flock,
                    'flock', '-s', str(lock_path),
                    str(script), base_target, str(lane_dir), mode, *seed_flags,
                ]
            else:
                base_target = str(base_path)
                cmd = [
                    *lane_lock_flock,
                    str(script), base_target, str(lane_dir), mode, *seed_flags,
                ]
            rc, _, err = await _run(cmd, cwd=lane_dir)
            if rc == _SEED_WARM_LANE_LOCK_TIMEOUT_RC:
                logger.warning(
                    '_seed_warm_lane: timed out after %.0fs waiting for '
                    '%s — a concurrent holder (thin rm -rf / GC reclaim / '
                    'another seed) is still live; failing closed rather '
                    'than risk a torn target/ (rc=%d)',
                    _SEED_WARM_LANE_LOCK_WAIT_SECS, lane_lock_file, rc,
                )
            elif rc == 77:
                # Its own branch, beside the 124 outer-lock-timeout branch
                # above, so the journal names the condition and the contended
                # path.  CONSTRAINT: this line must never carry the words "disk
                # pressure", not even to negate them — operators triage the
                # conflated signal by grepping that phrase, and a line carrying
                # it would come back as a hit despite being the NOT-disk case.
                logger.warning(
                    '_seed_warm_lane: seed refused for %s — lane lock %s is '
                    'held by another live consumer (rc=77, lane-lock '
                    'contention); requeue (stderr=%r)',
                    lane_dir, lane_lock_path(lane_dir), err,
                )
            elif rc != 0:
                logger.warning(
                    '_seed_warm_lane: script exited %d for %s (stderr=%r)',
                    rc, lane_dir, err,
                )
            else:
                # task 2099: rc == 0 proves the cp --reflink from the on-mount
                # base target succeeded, i.e. the pool storage is present and
                # writable — the ONE chokepoint where the .pool-root sentinel
                # is safe to (re-)write. See mark_pool_storage_present().
                self.mark_pool_storage_present()
                # task 2315 (BUG 3): rc == 0 also means the lane's target/ was
                # just CoW-seeded from the shared base, which may carry
                # forward stale baked-in absolute OUT_DIR paths. Scrub the
                # configured subtrees so they regenerate per-lane. Order vs.
                # mark_pool_storage_present() is irrelevant — scrub is
                # idempotent/best-effort and never raises. Covers every seed
                # site (create-once, reset-in-place, recycle) uniformly.
                await asyncio.to_thread(self._scrub_seeded_lane_target, lane_dir)
                log_warnings_despite_success(
                    logger, f'_seed_warm_lane: seed for {lane_dir}', err,
                )
            return rc
        except Exception:
            logger.warning(
                '_seed_warm_lane: unexpected error for %s', lane_dir, exc_info=True,
            )
            return 127  # exception sentinel (non-zero, non-75 → generic fault)

    async def promote_warm_base_if_due(
        self, lane: Path, built_commit: str | None,
    ) -> PromoteDecision | None:
        """Offer *lane*'s own verified build of *built_commit* to the warm base.

        None when there is nothing to offer: no own build, the warm-lane pool
        off, or *lane* not the persistent merge-verify lane. The pin and the
        promote-by-need policy are
        ``orchestrator/src/orchestrator/warm_base_promote.py::promote_if_due``'s.
        """
        if built_commit is None or self.warm_lane_pool is None or not self.is_persistent_merge_lane(lane):
            return None
        return await promote_if_due(
            self.project_root,
            base_target=self.warm_lane_base_target_path,
            built_commit=built_commit,
            main_ref=f'refs/heads/{self.config.main_branch}',
            policy=PromotePolicy(
                max_landings_behind=self.config.warm_base_promote_max_landings_behind,
                on_change_paths=tuple(self.config.warm_base_promote_on_change_paths),
            ),
            refresh=self.refresh_warm_base,
        )

    async def refresh_warm_base(self, landed_commit: str | None = None) -> bool:
        """Advance the rolling warm base by running the refresh script.

        Invokes ``<_merge-verify>/scripts/refresh-warm-base.sh <advancing> <base>
        [--landed-commit <sha>]`` where:
        - *advancing* = ``persistent_merge_worktree_path / reap_build_artifact_dirs[0]``
          (the _merge-verify lane's target)
        - *base* = ``warm_lane_base_target_path`` (the configured rolling base)
        - ``--landed-commit <sha>`` (D10) — appended when *landed_commit* is truthy.

        **D10 --landed-commit derivation**: when *landed_commit* is ``None`` (the
        default), it is derived from ``git rev-parse HEAD`` in the _merge-verify
        worktree (fail-soft: if rev-parse fails the flag is omitted).  That HEAD
        is the landed commit, which reify's inv.9 HEAD-match guard expects.  The
        commit the target was BUILT at can differ (a rebased landing moves HEAD
        without a build); it is the
        ``orchestrator/src/orchestrator/warm_base_promote.py::MERGE_VERIFY_BUILT_AT_REF``
        pin, which the project script reads as the base's stamp.  Callers reach
        this through :meth:`promote_warm_base_if_due`, which writes that pin.
        The optional *landed_commit* parameter allows deterministic test
        injection.

        **inv.9 promote-provenance** is enforced STRUCTURALLY: the advancing dir
        is hardcoded to the _merge-verify target and no caller-supplied advancing
        parameter is exposed, so DF can never source a task lane (un-landed WIP).
        The reify B12 guard inside refresh-warm-base.sh is defense-in-depth.

        Self-guards (all return False, never raise):
        - ``warm_lane_pool is None`` — pool knob off; refresh has no meaning.
        - ``advancing == base`` — no separate rolling base configured; degenerate
          self-copy skipped (default config has ``warm_lane_base_target_dir=None``
          so base == ``_merge-verify/target`` == advancing).
        - Script absent or non-zero exit — fail-soft.

        Returns:
            True  — script ran and exited 0 (base refreshed).
            False — any guard triggered or the script absent/failed (fail-soft;
                    never raises — a base-refresh hiccup cannot block merges).
        """
        if self.warm_lane_pool is None:
            return False

        try:
            advancing = self._merge_verify_artifact_path
            base = self.warm_lane_base_target_path

            if advancing.resolve() == base.resolve():
                logger.debug(
                    'refresh_warm_base: advancing == base (%s) — no separate rolling '
                    'base configured, skipping degenerate self-copy', advancing,
                )
                return False

            script = self.persistent_merge_worktree_path / 'scripts' / 'refresh-warm-base.sh'
            if not script.exists():
                logger.debug(
                    'refresh_warm_base: script absent at %s — no-op', script,
                )
                return False

            # D10: derive --landed-commit from HEAD of the _merge-verify worktree
            # (fail-soft: rev-parse failure omits the flag rather than blocking).
            if landed_commit is None:
                rc_h, head_out, _ = await _run(
                    ['git', 'rev-parse', 'HEAD'],
                    cwd=self.persistent_merge_worktree_path,
                )
                if rc_h == 0 and head_out.strip():
                    landed_commit = head_out.strip()
                else:
                    logger.debug(
                        'refresh_warm_base: could not derive HEAD from %s (rc=%d) — '
                        'omitting --landed-commit flag',
                        self.persistent_merge_worktree_path, rc_h,
                    )

            argv = [str(script), str(advancing), str(base)]
            if landed_commit:
                argv += ['--landed-commit', landed_commit]

            rc, _, err = await _run(argv, cwd=self.persistent_merge_worktree_path,
            )
            if rc != 0:
                logger.warning(
                    'refresh_warm_base: script exited %d (stderr=%r)', rc, err,
                )
                return False
            return True
        except Exception:
            logger.warning('refresh_warm_base: unexpected error', exc_info=True)
            return False

    # warm-lane script resolution (task 3072, PRD leaf α) ----------------------

    def _warm_lane_script_candidates(
        self, name: str,
    ) -> tuple[tuple[Path, str], ...]:
        """Every candidate location for ``name``, in search order.

        The SINGLE source of truth for both halves of resolution:
        :meth:`_resolve_warm_lane_script` takes the first entry that exists,
        and the not-found WARNING in
        :meth:`_resolve_warm_lane_script_logged` names every entry.  Built once
        rather than re-derived per consumer so the order an operator reads can
        never disagree with the order actually searched, and so adding a third
        location (or a subdirectory layout) is one edit instead of two that
        must be kept in lockstep.

        The order is project first, unless ``name`` is listed in
        ``git.warm_lane_df_preferred_scripts`` (PRD D3 as amended by task
        7864), which puts dark-factory's copy first. The list is read on every
        call, so a config reload applies from the next one. A listed name
        whose dark-factory copy is absent still falls through to the project
        copy.

        Args:
            name: Bare script filename, e.g. ``'warm-lane-gc.sh'``.

        Returns:
            ``((path, origin), ...)`` in preference order.
        """
        project = (self.project_root / 'scripts' / name, 'project')
        dark_factory = (_df_warm_lane_script_dir() / name, 'dark-factory')
        if name in self.config.warm_lane_df_preferred_scripts:
            return (dark_factory, project)
        return (project, dark_factory)

    def _resolve_warm_lane_script(self, name: str) -> tuple[Path, str] | None:
        """Locate warm-lane script ``name`` in :meth:`_warm_lane_script_candidates` order.

        Walks :meth:`_warm_lane_script_candidates` and returns the first entry
        that exists.  Resolution order (PRD
        ``warm-lane-infra-repatriation-prd.md`` design decision D3):

        1. ``<project_root>/scripts/<name>`` — the PROJECT OVERRIDE, unless
           ``name`` is listed in ``git.warm_lane_df_preferred_scripts``, which
           swaps steps 1 and 2. A project that has invested in its own
           warm-lane tooling keeps it; dark-factory's copy is the floor, not
           the ceiling. This is also what makes leaf α a behavioural no-op for
           reify, whose own copies win wherever it lists nothing.
        2. :func:`_df_warm_lane_script_dir` ``/ <name>`` — dark-factory's own
           relocated copy under ``orchestrator/scripts/warm-lane/``.
        3. Neither → ``None``, so the caller emits a WARNING naming BOTH tried
           paths and returns its existing fail-soft sentinel.

        Keys on **existence, not the execute bit** — byte-identical to the
        ``script.exists()`` predicate every call site used pre-relocation. A
        present-but-broken project override therefore still reaches the
        subprocess spawn and fails there, keeping the failure attributable to
        the project rather than silently masked by substituting dark-factory's
        copy.

        Args:
            name: Bare script filename, e.g. ``'warm-lane-gc.sh'``.

        Returns:
            ``(resolved_path, origin)`` where origin is ``'project'`` or
            ``'dark-factory'``, or ``None`` when neither location has it.
        """
        for path, origin in self._warm_lane_script_candidates(name):
            if path.exists():
                return (path, origin)
        return None

    def _resolve_warm_lane_script_logged(
        self, name: WarmLaneWrapperScript, method: str,
    ) -> tuple[Path, str] | None:
        """:meth:`_resolve_warm_lane_script`, plus the operator-facing log line.

        Shared by all six warm-lane wrappers so the message shape is identical
        across them and one ``grep`` matches every site. Both outcomes are
        logged from here rather than open-coded per wrapper precisely so the
        two messages cannot drift apart into six dialects.

        On SUCCESS emits an INFO naming the resolved path and its origin,
        immediately before the caller spawns it. **Unconditional per
        invocation** — no memo, no once-per-process guard: PRD leaf ζ's
        go/no-go reads this line off a live reclaim pass, which may be the
        hundredth of the process, so suppressing repeats would make that read
        silently empty. Pinned by
        ``test_warm_lane_script_resolution.py::TestResolvedPathIsLoggedAtInfo::
        test_info_line_is_emitted_on_every_invocation``.

        On FAILURE emits a WARNING naming BOTH tried paths. WARNING, not the
        pre-relocation DEBUG: after leaf α dark-factory always ships its own
        copy, so "neither location" can only mean a genuinely broken
        deployment — rare in production, never routine noise — and a DEBUG
        line naming only one of two searched locations is actively misleading
        to an operator asking why GC stopped.

        Callers keep their own ``return <sentinel>`` on ``None`` because the
        six sentinels differ (127 / None / False), and keep their
        pre-resolution guards (merge-verify lease, pool storage) ahead of this
        call so a skip stays attributable to the real cause.

        Args:
            name: Bare script filename, e.g. ``'warm-lane-gc.sh'``. Typed
                as the vocabulary ``git.warm_lane_df_preferred_scripts``
                accepts, so a renamed or added wrapper cannot fall out
                of the set an operator's yaml can name.
            method: Calling method name, prefixed onto both log lines.

        Returns:
            ``(resolved_path, origin)``, or ``None`` when neither location
            has the script (already logged).
        """
        resolved = self._resolve_warm_lane_script(name)
        if resolved is None:
            tried = ' and '.join(
                str(path)
                for path, _origin in self._warm_lane_script_candidates(name)
            )
            logger.warning(
                '%s: no warm-lane script implementation found at either '
                'location — tried %s',
                method, tried,
            )
            return None
        path, origin = resolved
        logger.info('%s: resolved %s -> %s (%s)', method, name, path, origin)
        return resolved

    # ε: warm-lane disk-guard admission helpers --------------------------------

    async def _run_warm_lane_disk_guard(self) -> int:
        """Invoke ``warm-lane-disk-guard.sh check``.

        Located via :meth:`_resolve_warm_lane_script`, searching
        ``<project_root>/scripts/warm-lane-disk-guard.sh`` and dark-factory's
        own copy under ``orchestrator/scripts/warm-lane/`` in
        :meth:`_warm_lane_script_candidates` order (PRD
        ``warm-lane-infra-repatriation-prd.md`` D3).

        Mirrors the ``_seed_warm_lane``/``refresh_warm_base`` fail-soft helper
        pattern: no implementation at either location → 127 sentinel; any
        unexpected exception → 127; never raises.

        Returns:
            0   — healthy (disk pressure below threshold).
            75  — disk pressure (EX_TEMPFAIL, admission should block).
            127 — no implementation at either location, or exception
                  (fail-open sentinel).
            other non-zero — script error (treated as fail-open by caller).
        """
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'warm-lane-disk-guard.sh', '_run_warm_lane_disk_guard',
            )
            if resolved is None:
                return 127
            script, _origin = resolved
            # NOTE: worktree_base may not exist yet on a fresh host where no lane
            # has been created.  In that case the real γ script will likely stat a
            # non-existent path and return a non-(0,75) exit code, which the caller
            # treats as fail-open (guard is an inert no-op until worktree_base first
            # appears).  This is deliberate: the guard cannot measure a volume that
            # does not yet exist, and the script-level fail-closed convention (df
            # failure → 75) only applies to volume access errors, not missing mount
            # points.  Seed the first lane to create worktree_base, then the guard
            # becomes active.
            cmd = [
                str(script), 'check',
                '--mount', str(self.worktree_base),
                '--min-free-gib', str(self.config.warm_lane_min_free_gib),
                '--min-free-inodes', str(self.config.warm_lane_min_free_inodes),
            ]
            rc, _, err = await _run(cmd, cwd=self.project_root)
            if rc not in (0, 75):
                logger.warning(
                    '_run_warm_lane_disk_guard: script exited %d (stderr=%r)', rc, err,
                )
            return rc
        except Exception:
            logger.warning(
                '_run_warm_lane_disk_guard: unexpected error', exc_info=True,
            )
            return 127

    # θ: warm-lane PROACTIVE soft-floor throttle helpers (task 2443) --------

    async def _run_warm_lane_soft_guard(self) -> int:
        """Invoke ``warm-lane-disk-guard.sh check --soft``.

        Located via :meth:`_resolve_warm_lane_script` in
        :meth:`_warm_lane_script_candidates` order (PRD D3); see
        :meth:`_run_warm_lane_disk_guard`.

        θ (task 2443, §9.5): the proactive soft-floor counterpart to
        :meth:`_run_warm_lane_disk_guard`, run BEFORE it's too late — a soft
        floor ABOVE the hard floor lets the caller throttle new allocations
        before the hard floor's exit-75 backstop is ever reached. Mirrors
        the ``_run_warm_lane_disk_guard`` fail-soft helper pattern exactly:
        absent script → 127 sentinel; any unexpected exception → 127; never
        raises.

        Returns:
            0   — healthy (both hard and soft floors clear).
            3   — soft pressure (above hard floor, below soft floor;
                  stdout carries the ``@@REIFY_WARM_LANE_SOFT_PRESSURE@@``
                  sentinel per the reify contract — not parsed here).
            75  — hard disk pressure (EX_TEMPFAIL); takes precedence over
                  soft per the reify script's own contract.
                  :meth:`_warm_lane_soft_pressure_defer` treats this rc as a
                  defer signal unconditionally (rc==75 is never healthy), so
                  a below-hard-floor condition that slips past ε's upstream
                  check (the narrow TOCTOU window) — or a soft-only
                  configuration with ε disabled — still backpressures rather
                  than failing open. See that method's docstring (amendment,
                  reviewer_comprehensive robustness).
            127 — no implementation at either location, or exception
                  (fail-open sentinel).
            other non-zero — script error (treated as fail-open by caller).
        """
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'warm-lane-disk-guard.sh', '_run_warm_lane_soft_guard',
            )
            if resolved is None:
                return 127
            script, _origin = resolved
            cmd = [
                str(script), 'check',
                '--mount', str(self.worktree_base),
                '--min-free-gib', str(self.config.warm_lane_min_free_gib),
                '--min-free-inodes', str(self.config.warm_lane_min_free_inodes),
                '--soft',
                '--soft-free-gib', str(self.config.warm_lane_soft_free_gib),
                '--soft-free-inodes', str(self.config.warm_lane_soft_free_inodes),
            ]
            rc, _, err = await _run(cmd, cwd=self.project_root)
            if rc not in (0, 3, 75):
                logger.warning(
                    '_run_warm_lane_soft_guard: script exited %d (stderr=%r)', rc, err,
                )
            return rc
        except Exception:
            logger.warning(
                '_run_warm_lane_soft_guard: unexpected error', exc_info=True,
            )
            return 127

    async def _run_warm_lane_audit(self) -> str | None:
        """Invoke ``warm-lane-audit.sh --mount <worktree_base>``.

        Located via :meth:`_resolve_warm_lane_script` in
        :meth:`_warm_lane_script_candidates` order (PRD D3); see
        :meth:`_run_warm_lane_disk_guard`.

        α (task 2443, §9.5 inv.12): OBSERVABILITY-ONLY. This wrapper never
        gates an admission decision — it exists solely to enrich the θ
        soft-floor defer journal line
        (:meth:`_warm_lane_soft_pressure_defer`) with pool headroom context.
        Mirrors the :meth:`warm_lane_ref_is_degenerate`/
        :meth:`thin_warm_lane` fail-soft wrapper pattern: no
        implementation at either location, non-zero exit, or any exception
        all degrade to ``None``; never raises.

        **Read-only (A1)**: invoked with ONLY ``--mount`` — no reset/reclaim
        subcommand or flag. reify's ``warm-lane-audit.sh`` is read-only by
        its own contract (never mutates a lane); this wrapper does not add
        any mutating flag on top of that.

        Returns:
            The trailing ``HEADROOM ...`` summary line from the script's
            default table-format stdout, or ``None`` if no implementation
            exists at either location, the script exits non-zero, its stdout
            carries no line beginning ``HEADROOM``, or an unexpected
            exception occurred.
        """
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'warm-lane-audit.sh', '_run_warm_lane_audit',
            )
            if resolved is None:
                return None
            script, _origin = resolved
            cmd = [str(script), '--mount', str(self.worktree_base)]
            rc, out, err = await _run(cmd, cwd=self.project_root)
            if rc != 0:
                logger.debug(
                    '_run_warm_lane_audit: script exited %d (stderr=%r) — no headroom',
                    rc, err,
                )
                return None
            for line in out.splitlines():
                if line.startswith('HEADROOM'):
                    return line
            logger.debug(
                '_run_warm_lane_audit: no HEADROOM line in stdout (stdout=%r)', out,
            )
            return None
        except Exception:
            logger.warning(
                '_run_warm_lane_audit: unexpected error', exc_info=True,
            )
            return None

    async def _warm_lane_audit_cached(self) -> str | None:
        """Short-window memo over :meth:`_run_warm_lane_audit` (α, inv.12).

        The θ soft-floor defer path (:meth:`_warm_lane_soft_pressure_defer`)
        enriches its WARNING with the α HEADROOM summary. Under SUSTAINED
        soft pressure a fresh allocation requeues indefinitely (documented,
        inv.11), so without a memo each dispatch/requeue cycle re-forks the
        ``warm-lane-audit.sh`` subprocess even though nothing has changed
        (amendment, reviewer_comprehensive performance-efficiency). This
        memoizes the last HEADROOM for :data:`_WARM_LANE_AUDIT_CACHE_TTL_SECS`
        so repeated defers within that window reuse it instead of re-forking.

        α is OBSERVABILITY-ONLY (inv.12): a slightly-stale cached HEADROOM in
        a log line is acceptable, and this NEVER gates the defer decision —
        the per-defer WARNING itself is retained (it is the intended B10
        backpressure signal); only the audit *subprocess* is rate-limited.
        Fail-soft like the underlying wrapper: never raises (any error from
        :meth:`_run_warm_lane_audit` already degrades to ``None``).

        A TTL of ``0.0`` (e.g. monkeypatched in tests) disables the memo —
        the deadline never lies strictly in the future — so every call
        re-forks.

        **Interaction with the resolved-path INFO line (task 3072).** That
        line is emitted per *invocation of the wrapper*, and this memo
        suppresses the wrapper itself on a cache hit — so a hit produces no
        resolved-path line either. That is unchanged pre-existing behaviour,
        not a rate-limit on the log: the memo has always suppressed the whole
        subprocess, and α is observability-only. The line's
        "every invocation" guarantee is about
        :meth:`_run_warm_lane_audit` and the other five wrappers never
        memoising it themselves; an operator reading resolution off a live
        pass should use the reclaim path (:meth:`_run_warm_lane_gc_reclaim`),
        which has no memo.
        """
        now = time.monotonic()
        cache = self._warm_lane_audit_cache
        if cache is not None and now < cache[0]:
            return cache[1]
        headroom = await self._run_warm_lane_audit()
        self._warm_lane_audit_cache = (
            now + _WARM_LANE_AUDIT_CACHE_TTL_SECS, headroom,
        )
        return headroom

    async def _run_warm_lane_gc_reclaim(self) -> int:
        """Invoke ``warm-lane-gc.sh reclaim``.

        Located via :meth:`_resolve_warm_lane_script` in
        :meth:`_warm_lane_script_candidates` order (PRD D3); see
        :meth:`_run_warm_lane_disk_guard`.

        **Seed-primitive passthrough (task 3072).** Passes ``--seed-script
        <project_root>/scripts/seed-warm-lane.sh`` when that file exists.
        ``warm-lane-gc.sh`` otherwise defaults ``SEED_SCRIPT`` to its own
        sibling ``$SCRIPT_DIR/seed-warm-lane.sh`` and invokes it
        UNCONDITIONALLY on the Pass-1 lane-reset path — but PRD §5 keeps
        ``seed-warm-lane.sh`` with the project as one of the two genuinely
        toolchain-bound primitives, so it does not travel with the relocated
        policy script.  Once dark-factory's copy is the one running (leaf
        ζ/κ), that sibling default would point at a file that is not there and
        fail EVERY lane reset — a silently-stopped GC accreting the pool to
        ENOSPC.  Naming the project's primitive explicitly is resolution
        wiring, not a policy change; ``gc.sh`` already exposes the flag.

        Strictly no-op today: for a reify-shaped ``project_root`` the passed
        path is byte-identical to the one gc.sh's own default computes, and a
        project with no seed script gets no flag, so argv is unchanged.
        Patching the relocated script's default instead would make
        dark-factory guess at a project-owned path, violating PRD invariant
        C-1.

        **The degraded mode is announced, not inferred.**  A project that
        carries no warm-lane tooling at all — the very case dark-factory ships
        these copies for — has no ``seed-warm-lane.sh`` to name, so the flag is
        omitted and the relocated script falls back to a sibling default that
        PRD §5 guarantees will never exist beside it.  Every non-disk-pressure
        Pass-1 lane reset then fails inside gc.sh, is warned about there, and
        counts toward ``preserved`` while reclaiming nothing: the same
        accrete-to-ENOSPC class this wrapper guards against, reached from the
        opposite branch.  So when the resolved origin is ``'dark-factory'`` and
        the project has no seed script, this logs a WARNING naming the missing
        path and what stops working, making the degradation attributable from
        dark-factory's own logs instead of only from gc.sh's stderr.  Not
        raised and not a sentinel: orphan removal and disk-pressure target
        removal still work, so reclaim is degraded rather than dead.

        Fail-soft: absent script → 127 sentinel; any unexpected exception → 127;
        never raises.  The run's outcome (the rc!=0 WARNING, or on rc=0 the
        per-pass record) is logged by
        ``orchestrator/src/orchestrator/warm_lane_gc_summary.py::log_reclaim_outcome``;
        a non-zero exit is treated as 'nothing reclaimed' by the caller
        (``_warm_lane_disk_admission_blocked``).

        **Merge-verify lease guard (task 2315, BUG 1)**: defers (127) while
        any PERSISTENT-LANE merge-verify lease is held — INCLUDING our own.
        The reclaim script operates over the whole pool mount (which CONTAINS
        ``_merge-verify``), so an in-process local verify must be deferred
        to just as much as a foreign one; unlike
        :meth:`reset_persistent_merge_worktree`'s lease guard, self is NOT
        excluded here.  Checked BEFORE the pool-storage guard below so the
        skip is attributable to the lease even when the sentinel is fine.

        An EPHEMERAL ``_merge-<hash>`` speculation-lane lease no longer
        records the holder-pgid rendezvous this predicate reads (task 4189),
        so it no longer defers the reclaim: such a lane is not one the
        reclaim resets, and an hours-long cold-shadow verify
        (``merge_shadow.py``) previously blocked the whole pool's reclaim for
        its entire window.  What keeps that ephemeral lane itself safe is the
        script's own BAND protection, not this predicate: ``_merge-`` is a
        :data:`PROTECTED_PREFIXES` key, so it is rendered into
        ``warm-lane-gc.sh``'s ``PROTECT_GLOB`` (``lane_protect_glob _lane-
        _spec-``, which subtracts only the pool bands that sweep OWNS) and the
        entry is counted ``preserved`` and skipped in the enumeration loop
        BEFORE either pass looks at it — the script never opens that lane's
        lock at all.  Should ``_merge-`` ever leave that registry, the backstop
        is Pass 1's and Pass 2's own non-blocking ``flock -n`` on the lane
        lock, which is exactly the lock this lease holds for the whole verify
        body.  Naming the flock as the PRIMARY gate would be drift: it is the
        second line, and a later reader could use the misattribution to
        license removing the first.

        **Pool-storage guard (task 2099, self-heal task 2315)**: routes
        through :meth:`_reconcile_pool_storage_before_sweep`, which refuses
        to spawn the script when a pool is configured
        (:meth:`pool_in_use`) but :meth:`pool_storage_present` is False AND
        that absence is not provably a first-seed bootstrap — an unmounted
        mountpoint must never let the GC script reclaim/reset lanes it can
        only see as missing.  A HEALTHY mount that merely lost its sentinel
        (:meth:`_pool_storage_bootstrap_ok` True) self-heals: the sentinel
        is recreated and the reclaim proceeds.  Skipped entirely when no
        pool is in use: ``pool_storage_present()`` is permanently False on
        a pool-less host (its only writer never runs without a pool), so
        that alone must never be treated as a mount-down incident.
        Returns the same 127 fail-soft sentinel used for an absent script,
        so callers treat it identically to 'nothing reclaimed'.

        Returns:
            0   — reclaim succeeded.
            127 — no implementation at either location, pool storage absent,
                merge-verify lease held, or exception (fail-soft sentinel).
            other non-zero — reclaim script error (caller still re-checks).
        """
        if self._merge_verify_lease_active():
            logger.info(
                '_run_warm_lane_gc_reclaim: merge-verify in flight (lease '
                'held) — deferring reclaim',
            )
            return 127
        if not self._reconcile_pool_storage_before_sweep('_run_warm_lane_gc_reclaim'):
            return 127
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'warm-lane-gc.sh', '_run_warm_lane_gc_reclaim',
            )
            if resolved is None:
                return 127
            script, origin = resolved
            cmd = [
                str(script), 'reclaim',
                '--mount', str(self.worktree_base),
            ]
            seed = self.project_root / 'scripts' / 'seed-warm-lane.sh'
            if seed.exists():
                cmd += ['--seed-script', str(seed)]
            elif origin == 'dark-factory':
                logger.warning(
                    '_run_warm_lane_gc_reclaim: no project seed script at %s, '
                    'and none ships beside %s (PRD §5 keeps seed-warm-lane.sh '
                    'project-owned) — lane RESETS will fail inside the script '
                    '(each logs "reset failed … (seed-script error)" and '
                    'counts as preserved); reclaim degrades to orphan removal '
                    'plus disk-pressure target rm',
                    seed, script,
                )
            started = time.monotonic()
            rc, out, err = await _run(cmd, cwd=self.project_root)
            log_reclaim_outcome(
                context='_run_warm_lane_gc_reclaim', rc=rc, stdout=out, stderr=err,
                script=script, origin=origin, duration_secs=time.monotonic() - started,
            )
            return rc
        except Exception:
            logger.warning(
                '_run_warm_lane_gc_reclaim: unexpected error', exc_info=True,
            )
            return 127

    async def warm_lane_ref_is_degenerate(self, task_id: str) -> bool:
        """Invoke ``warm-lane-degenerate-ref-check.sh`` for one task's ref.

        Located via :meth:`_resolve_warm_lane_script` in
        :meth:`_warm_lane_script_candidates` order (PRD D3); see
        :meth:`_run_warm_lane_disk_guard`.

        Task 2112: wraps reify's read-only classifier primitive (contract in
        reify ``docs/design/warm-lane-degenerate-ref-seam.md``, reify task
        5006) so callers can ask "is task <task_id>'s branch ref degenerate
        (zero commits over main AND the tip does not cite this task)?"
        without duplicating the git plumbing. Mirrors the
        ``_run_warm_lane_disk_guard`` / ``_run_warm_lane_gc_reclaim``
        invocation pattern.

        Single-ref exit-code taxonomy (per the reify contract):
            0 — degenerate (count==0 over main AND tip does NOT cite
                task_id) — skip/prune-safe.
            1 — live.
            2 — usage error.
            3 — structural error.
            4 — landed (count==0 over main AND tip DOES cite task_id).
            5 — absent (ref does not exist).

        **FAIL-SOFT contract**: returns True ONLY on exit 0. No
        implementation at either location, any other exit code
        (1/2/3/4/5/other), or any exception all return False — so on any
        doubt this is a no-op and existing behaviour is preserved.
        Read-only; never mutates refs. Never raises.
        """
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'warm-lane-degenerate-ref-check.sh', 'warm_lane_ref_is_degenerate',
            )
            if resolved is None:
                return False
            script, _origin = resolved
            cmd = [
                str(script),
                '--task', str(task_id),
                '--main-ref', self.config.main_branch,
                '--branch-prefix', self.config.branch_prefix,
                '--repo', str(self.project_root),
            ]
            rc, _, err = await _run(cmd, cwd=self.project_root)
            if rc != 0:
                logger.debug(
                    'warm_lane_ref_is_degenerate: script exited %d for task %s '
                    '(stderr=%r) — treating as not-degenerate',
                    rc, task_id, err,
                )
            return rc == 0
        except Exception:
            logger.warning(
                'warm_lane_ref_is_degenerate: unexpected error for task %s',
                task_id, exc_info=True,
            )
            return False

    async def thin_warm_lane(self, lane_dir: Path) -> int:
        """Invoke ``thin-warm-lane.sh <lane_dir>``.

        Located via :meth:`_resolve_warm_lane_script` in
        :meth:`_warm_lane_script_candidates` order (PRD D3); see
        :meth:`_run_warm_lane_disk_guard`.

        Task 2442 (§9.5 η): fail-soft, never-raise wrapper around reify δ's
        free-first target-reclaim primitive, modeled on
        :meth:`_run_warm_lane_gc_reclaim`. Invoked WITHOUT ``--reseed`` (D3) —
        the next :meth:`acquire_warm_lane` always re-seeds ``target/`` from
        the current base regardless (D10), so leaving ``target/`` empty here
        does not change net warmth; only the idle-hold between release and a
        re-acquire that may never come is eliminated.

        **Pool-storage guard (task 2099)**: refuses to spawn the script when
        a pool is configured (:meth:`pool_in_use`) but
        :meth:`pool_storage_present` is False — an unmounted mountpoint must
        never let this script operate against a lane it can only see as
        missing. This is the RAW refuse-only check (``pool_in_use() and not
        pool_storage_present()``) — it does NOT route through
        :meth:`_reconcile_pool_storage_before_sweep`, the self-healing
        variant :meth:`_run_warm_lane_gc_reclaim` uses, which recreates a
        merely-lost ``.pool-root`` sentinel on a provably-healthy mount
        instead of refusing forever. The raw check is sufficient here:
        release-thin is a purely optional, fail-open reclaim that nothing
        else depends on for forward progress, and this method never writes
        the sentinel itself (:meth:`_seed_warm_lane`'s ``rc == 0`` is the
        only writer) — so there is nothing for it to self-heal. A spurious
        refusal here just idle-holds ``target/`` for one more cycle until
        the sentinel is recreated elsewhere, never the chicken-and-egg
        deadlock :meth:`_reconcile_pool_storage_before_sweep` exists to
        break (see that method's docstring).

        **Flock contract (pinned — this wrapper holds no lock of its own)**:
        safety against a concurrent re-acquire racing this call rests
        entirely on the script side, never on the caller. reify's ``scripts/thin-warm-lane.sh``
        acquires ``<lane_dir>.lock`` (a sibling lock file, non-blocking
        ``flock -n``) BEFORE touching ``target/`` and exits 75 if it cannot
        — see that script's "T3" block and PRD
        ``docs/prds/warm-lane-pool-sizing-lifecycle.md`` §9.3 invariant T3 /
        §9.5 inv.10 (reify repo). This wrapper only spawns the script and
        interprets its exit code; if the script's flock behavior ever
        regresses, this wrapper provides no independent defense. See
        ``TestThinWarmLaneFlockContention`` in ``test_git_ops.py`` for a
        unit test that exercises this against a real held flock (not just a
        scripted exit code).  The script also refuses, with the same 75, a
        lane a live process references; see
        ``orchestrator/scripts/warm-lane/README.md`` "Delta 17".

        **Lane-lock coupling gap (task 2442 review — CLOSED by task 2599)**:
        the mutual exclusion above additionally requires the OTHER party in
        a concurrent re-acquire — reify's
        ``<lane_dir>/scripts/seed-warm-lane.sh``, invoked by
        :meth:`_seed_warm_lane` — to ALSO take ``<lane_dir>.lock`` before
        writing into ``target/``. It now does: :meth:`_seed_warm_lane` wraps
        that script in an outer blocking exclusive ``flock -x
        <lane_dir>.lock`` spanning its full subprocess duration (task 2599),
        bounded rather than unbounded (task 2599 amendment — see that
        method's "Bounded wait, not unbounded" docstring note), nested
        outside its own gen-dir flock (mirrored on the DF side,
        above). So a genuine concurrent re-acquire's seed DOES contend with
        this method's ``rm -rf`` on the same lock file — the rc=75
        benign-skip path below is now reachable on a real re-acquire race,
        not only when something ELSE (another thin or GC invocation) holds
        the lock. DF's own :class:`WarmLanePool` still does not itself
        provide this — its ASSIGNED/FREE bookkeeping is purely in-memory,
        guarded by a single ``asyncio.Lock`` (see its class docstring) that
        serializes the fast state-dict flip only, NOT the slow subprocess
        calls either side makes — but that no longer matters: the
        ``<lane_dir>.lock`` file itself is now the shared mutual-exclusion
        primitive between this method's ``rm -rf`` and
        :meth:`_seed_warm_lane`'s ``cp --reflink``, both real OS subprocesses
        that would otherwise be free to genuinely overlap in wall-clock time
        across an ``await``. ``TestSeedWarmLaneTakesLaneLock`` in
        ``test_git_ops.py`` pins :meth:`_seed_warm_lane`'s new blocking
        behavior against an externally-held lock, and
        ``TestSeedAndThinMutualExclusion`` pins the end-to-end mutual
        exclusion between this method and :meth:`_seed_warm_lane` racing
        each other on the SAME lock file.

        Exit-code taxonomy (per the reify δ contract).  Every code the script
        itself returns is logged with its stderr:
            0   — thinned (``target/`` removed), logged at INFO.  A degraded
                  ``/proc`` fails the T4 gate open, and its only trace is
                  ``lib_live_refs.sh``'s ``live-ref scan DEGRADED`` line there.
            1   — guard refusal (logged at WARNING).
            2   — usage/wiring error, incl. a missing sibling
                  ``lib_live_refs.sh`` (logged at WARNING).
            75  — lane busy: its flock is held (re-acquired concurrently) OR
                  a live process references it (thin's T4 gate, task 5307) —
                  both a BENIGN skip, never logged at WARNING (§9.5 inv.11:
                  release-thin is not an escalation/fault), logged at DEBUG;
                  the stderr token names the cause.
            127 — no implementation at either location, pool storage absent,
                  or unexpected exception (fail-soft sentinel).

        Never raises.
        """
        if self.pool_in_use() and not self.pool_storage_present():
            logger.warning(
                'thin_warm_lane: pool storage absent/unmounted at %s — '
                'refusing to spawn thin-warm-lane.sh for %s',
                self.worktree_base, lane_dir,
            )
            self._note_pool_storage_absent()
            return 127
        try:
            resolved = self._resolve_warm_lane_script_logged(
                'thin-warm-lane.sh', 'thin_warm_lane',
            )
            if resolved is None:
                return 127
            script, _origin = resolved
            cmd = [str(script), str(lane_dir)]
            rc, _, err = await _run(cmd, cwd=self.project_root)
            if rc == 0:
                logger.info(
                    'thin_warm_lane: thinned %s (stderr=%r)', lane_dir, err,
                )
            elif rc == 75:
                logger.debug(
                    'thin_warm_lane: lane %s busy (rc=75, EX_TEMPFAIL) '
                    '— benign skip (stderr=%r)',
                    lane_dir, err,
                )
            else:
                logger.warning(
                    'thin_warm_lane: script exited %d for %s (stderr=%r)',
                    rc, lane_dir, err,
                )
            return rc
        except Exception:
            logger.warning(
                'thin_warm_lane: unexpected error for %s', lane_dir, exc_info=True,
            )
            return 127

    async def _warm_lane_disk_admission_blocked(self) -> bool:
        """Run the ε disk-pressure admission check: check → reclaim → recheck.

        Mirrors ``merge_queue._ensure_verify_disk_space`` (check → prune → recheck →
        block) for the warm-lane acquire side.

        Logic:
            1. Run γ ``warm-lane-disk-guard.sh check``.
            2. Exit 0 or 127 or any non-(0,75) → admit (return False, fail-open).
            3. Exit 75 (disk pressure) → log WARNING, run δ ``warm-lane-gc.sh reclaim``
               (fail-soft; reclaim failure is logged but never blocks admission),
               re-run γ check.
            4. Re-check exit 75 → still pressured → block (return True).
               Re-check exit 0/other → recovered → admit (return False).

        Never raises.
        """
        rc = await self._run_warm_lane_disk_guard()
        if rc != 75:
            # 0 = healthy; 127 = absent (fail-open); other = script error (fail-open)
            return False
        # Disk pressure detected — attempt GC reclaim
        logger.warning(
            '_warm_lane_disk_admission_blocked: disk pressure detected (rc=75); '
            'invoking warm-lane-gc.sh reclaim before re-check',
        )
        await self._run_warm_lane_gc_reclaim()
        rc2 = await self._run_warm_lane_disk_guard()
        if rc2 == 75:
            logger.warning(
                '_warm_lane_disk_admission_blocked: disk pressure persists after '
                'reclaim (rc=75); blocking warm-lane admission',
            )
            return True
        return False

    async def _warm_lane_soft_pressure_defer(self, branch_name: str) -> bool:
        """θ proactive soft-floor throttle decision (task 2443, §9.5 inv.11).

        Mirrors :meth:`_warm_lane_disk_admission_blocked`'s shape, one floor
        earlier: runs :meth:`_run_warm_lane_soft_guard` and defers (True) on
        rc==3 (soft pressure — above the hard floor, below the soft one).

        rc==75 (hard pressure) ALSO defers, unconditionally — independent of
        the ε (``warm_lane_disk_guard``) knob (amendment,
        reviewer_comprehensive robustness). The soft guard runs the same
        reify script with both the hard AND soft flags, so it reports rc==75
        whenever free space/inodes are actually below the hard floor ("75
        takes precedence over soft" per the reify contract); rc==75 is never
        healthy, so deferring is strictly safer than failing open. In the
        common ε-enabled case a genuine below-hard-floor condition is caught
        UPSTREAM by :meth:`_warm_lane_disk_admission_blocked` in
        ``_acquire_warm_lane_impl`` (ε short-circuits to DISK_PRESSURE before
        this method runs), so this rc==75 arm only fires in the narrow TOCTOU
        window where free space fell below the hard floor BETWEEN ε's check
        and this one — deferring there (rather than failing open into a fresh
        below-hard-floor allocation) closes that window. It also covers the
        soft-only configuration (``warm_lane_soft_floor=True``,
        ``warm_lane_disk_guard=False``), where nothing else observes the
        hard-floor signal for a FRESH allocation. Either way the defer is
        pure backpressure (inv.11: routes through the same
        WarmLaneSoftPressure REQUEUE, never an escalation or ε's
        exit-75/WarmLaneDiskPressure fault path) and never touches ε's
        byte-identical hard path.

        Every other outcome fails open (False): 0 (healthy), 127 (script
        absent), 2 (usage error), or any other unrecognized code.

        On a defer, emits a structured WARNING journal line naming
        *branch_name* — the user-observable B10 signal that a fresh
        allocation was throttled as backpressure (inv.11: never an
        escalation or fault). The journal line is enriched with α's HEADROOM
        summary (:meth:`_warm_lane_audit_cached`, a short-window memo over
        :meth:`_run_warm_lane_audit` so a sustained soft-pressure condition
        does not re-fork the audit subprocess on every requeue cycle) for
        operator context — OBSERVABILITY ONLY (inv.12): a ``None`` headroom
        (α absent/errored) degrades the log line gracefully and never affects
        the ``True`` return value below; α is never consulted in the decision
        itself, only after it has already been made. The WARNING itself is
        emitted on every defer (it is the intended backpressure signal); only
        the audit subprocess is rate-limited.

        Never raises.
        """
        rc = await self._run_warm_lane_soft_guard()
        # Defer on soft pressure (rc==3) OR hard pressure (rc==75). rc==75 is
        # never healthy — the soft guard runs the same reify script with both
        # the hard and soft thresholds, so it reports 75 whenever free space
        # is actually below the hard floor ("75 takes precedence over soft").
        # Deferring is strictly safer than failing open, so we do it
        # unconditionally, independent of the ε (warm_lane_disk_guard) knob
        # (amendment, reviewer_comprehensive robustness). See docstring.
        if rc not in (3, 75):
            return False
        # α (inv.12, observability-only) — memoized for a short window so a
        # sustained soft-pressure condition that requeues the same fresh
        # allocation across many dispatch cycles does not re-fork the audit
        # subprocess on every cycle (amendment, reviewer_comprehensive
        # performance-efficiency).  Never affects the return value below.
        headroom = await self._warm_lane_audit_cached()
        reason = (
            'soft disk pressure'
            if rc == 3
            else 'hard disk pressure (rc=75 — free fell below the hard floor)'
        )
        logger.warning(
            'θ soft-floor throttle: %s (rc=%d) for branch %r — deferring '
            'dispatch (backpressure, inv.11); audit_headroom=%s',
            reason, rc, branch_name, headroom,
        )
        return True

    async def acquire_spec_lane(
        self,
        merge_commit: str,
    ) -> tuple[Path, bool]:
        """Acquire a warm ``_spec-`` lane for a speculative merge verify (inv.8).

        **Create-once path** (lane not yet a registered worktree):
            ``git worktree add --detach <lane> <merge_commit>``, then seed via
            :meth:`_seed_warm_lane(lane, '--fresh-checkout')`.

        **Reset-in-place path** (lane already registered):
            ``git reset --hard <merge_commit>`` + ONE ``git clean -xfd -e <dir>``
            invocation (one -e per :attr:`~GitConfig.reap_build_artifact_dirs`
            entry) mirroring :meth:`reset_persistent_merge_worktree`'s pattern,
            then always re-seeded via :meth:`_seed_warm_lane(lane, '--fresh-checkout')`.

        **inv.8 always-re-seed-at-acquire**: every acquire re-seeds with
        ``--fresh-checkout`` (reify PRD D10), which replaces the retained target/
        and delta-touches sources against the base commit, so freshness never
        depends on lane history.

        **Cold-fallback path** (inv.6: a fault never blocks the scheduler):
            Knob off or pool exhausted returns a cold worktree with warm=False.
            Knob off is the configured state: deliberate, logged at DEBUG and
            never reported.  An exhausted pool, and a fault while holding a
            lane (through :meth:`_spec_lane_cold_fallback`), degrade a verify
            that was meant to be warm, so both report a ``spec_lane`` cold
            fallback (``cold_fallback.py``, Leo's ruling 2026-11-23).

        **Vanished lane directory**: a lane still registered whose directory
        is gone has its registration removed and takes the create-once path,
        so a pool that hands out its first FREE lane does not re-draw a
        broken one forever.

        **Cancellation and errors**: any other exit between ``try_acquire``
        and the warm return, such as a caller's deadline or shutdown cancel,
        or a :class:`WorktreeMissing` from a lane whose directory vanished
        mid-reset, gives the lane back and then propagates.  A seed killed
        that way leaves ``target/`` half-cloned; the next acquire's
        ``--fresh-checkout`` re-seed replaces it.

        Args:
            merge_commit: The merge commit SHA to check out in the spec lane.

        Returns:
            ``(lane_path, True)`` when the warm spec lane is ready;
            ``(cold_path, False)`` on knob-off, pool exhaustion or a detected
            fault (inv.6).  Exceptions propagate after the lane is released
            (see Cancellation and errors).
        """
        pool = self.spec_warm_lane_pool
        if pool is None:
            # Knob off or size=0 — always cold (byte-identical to default).
            logger.debug(
                'acquire_spec_lane: spec pool absent (knob off) — cold fallback '
                'for %s', merge_commit[:8],
            )
            wt = await self.create_ephemeral_verify_worktree(merge_commit)
            return wt, False

        lane = await pool.try_acquire()
        if lane is None:
            # Pool exhausted — inv.6: cold ephemeral fallback, never block.
            self._cold_fallbacks.report(
                ColdFallbackSite.SPEC_LANE,
                WarmShortfall(ShortfallReason.POOL_EXHAUSTED, f'pool exhausted: no FREE {SPEC_LANE_PREFIX} lane'),
                commit=merge_commit, wanted_lane=SPEC_LANE_PREFIX,
                pool_census=pool.census(None),
            )
            wt = await self.create_ephemeral_verify_worktree(merge_commit)
            return wt, False

        try:
            shortfall = await self._ready_spec_lane(lane, merge_commit)
        except BaseException:
            await complete_despite_cancellation(pool.release(lane))
            raise
        if shortfall is not None:
            return await self._spec_lane_cold_fallback(pool, lane, merge_commit, shortfall)
        return lane, True

    async def _ready_spec_lane(self, lane: Path, merge_commit: str) -> WarmShortfall | None:
        """Check the acquired *lane* out at *merge_commit* and re-seed it.

        The create-once or reset-in-place and the inv.8 re-seed that
        :meth:`acquire_spec_lane` describes.  Returns None when the lane is
        warm and ready, else the shortfall for
        :meth:`_spec_lane_cold_fallback`.  The lane stays ASSIGNED either way;
        giving it back is the caller's.
        """
        # ── Create-once or reset-in-place ────────────────────────────────────
        if not await self._spec_lane_registered(lane):
            fault = await self._create_spec_lane(lane, merge_commit)
            if fault is not None:
                return fault
        else:
            # Reset-in-place: mirror reset_persistent_merge_worktree's exact sequence
            # (git reset --hard + ONE git clean with all -e flags in a single pass).
            rc, _, err = await _run(
                ['git', 'reset', '--hard', merge_commit],
                cwd=lane,
            )
            if rc != 0:
                return WarmShortfall(
                    ShortfallReason.RESET_FAILED, f'reset --hard failed (rc={rc}, err={err!r})',
                )
            ok, err = await self._clean_lane_retaining_artifacts(
                lane, caller='acquire_spec_lane',
            )
            if not ok:
                return WarmShortfall(ShortfallReason.CLEAN_FAILED, f'git clean failed (err={err!r})')
            logger.info(
                'acquire_spec_lane: reset %s to HEAD=%s', lane, merge_commit[:8],
            )

        # ── inv.8: ALWAYS re-seed target/ from the current warm base ─────────
        rc = await self._seed_warm_lane(lane, '--fresh-checkout')
        if rc != 0:
            return WarmShortfall(ShortfallReason.SEED_FAILED, f'seed failed (rc={rc})')
        return None

    async def _spec_lane_registered(self, lane: Path) -> bool:
        """Whether *lane* is a registered worktree whose directory is in place.

        A registration whose directory vanished is removed (scoped to *lane*,
        never a repo-wide prune) so :meth:`_create_spec_lane` can add it
        afresh; if that removal fails, the create's ``git worktree add``
        fails too and the acquire falls back cold.
        """
        if not await self._is_registered_worktree(lane):
            return False
        if lane.is_dir():
            return True
        rc, _, err = await _run(
            ['git', 'worktree', 'remove', '--force', str(lane)],
            cwd=self.project_root,
        )
        logger.warning(
            'acquire_spec_lane: %s is registered but its directory is gone — '
            'removing the registration to re-create it (git worktree remove '
            'rc=%d, err=%r)',
            lane, rc, err,
        )
        return False

    async def _create_spec_lane(self, lane: Path, merge_commit: str) -> WarmShortfall | None:
        """Create-once: register *lane* at *merge_commit*; None, or the shortfall."""
        # Create-once: serialized via _spec_wt_create_lock so that the K>1
        # initial warm-up burst does not issue concurrent `git worktree add`
        # calls against the same repo-level git lock (which would cause
        # transient failures and a burst of cold fallbacks at warm-up time).
        # Reset-in-place acquires (_ready_spec_lane's already-registered path)
        # are per-lane and don't contend, so no lock is needed there.
        async with self._spec_wt_create_lock:
            # Pool ownership is per-lane exclusive (try_acquire assigns a
            # unique lane to exactly one caller), so no double-check is needed
            # here — we're the only caller that can be creating this lane.
            # The lock purely serializes the repo-level git worktree add
            # against other lanes' concurrent first-time creates.
            # Pool-storage-absent discriminator (task 2099). This is the
            # PRIMARY guard for the spec pool — unlike acquire_warm_lane,
            # acquire_spec_lane has no task-2061 base-health pre-gate, and
            # without this check `git worktree add --detach` below would
            # create a shadow lane on the rootfs skeleton during a
            # mount-down window. Same missing-vs-empty distinction as
            # acquire_warm_lane's create-once discriminator: base MISSING
            # => genuinely fresh host => allow create; base EXISTS but
            # `.pool-root` absent => suspected unmounted mountpoint =>
            # refuse (release lane, cold fallback).
            if self.worktree_base.exists() and not self.pool_storage_present():
                if self._pool_storage_bootstrap_ok():
                    # First-seed bootstrap (task 2099 review-fix): the CoW
                    # seed base is present & non-empty INSIDE worktree_base,
                    # proving the mount is up — a missing sentinel here is a
                    # fresh host, not an unmounted mountpoint. Mark it now so
                    # subsequent acquisitions see storage present, then fall
                    # through to the normal create (the seed re-marks it).
                    logger.info(
                        'acquire_spec_lane: create-once — .pool-root absent '
                        'but warm base present under %s; first-seed bootstrap '
                        '(marking sentinel, proceeding)', self.worktree_base,
                    )
                    self.mark_pool_storage_present()
                else:
                    self._note_pool_storage_absent()
                    return WarmShortfall(
                        ShortfallReason.POOL_STORAGE_ABSENT,
                        'create-once refused: pool storage absent/unmounted '
                        f'at {self.worktree_base}',
                    )
            # Self-heal a stale unregistered directory first
            # (mirrors reset_persistent_merge_worktree's self-heal pattern).
            if lane.exists():
                await remove_tree(lane)
            lane.parent.mkdir(parents=True, exist_ok=True)
            rc, _, err = await _run(
                ['git', 'worktree', 'add', '--detach', str(lane), merge_commit],
                cwd=self.project_root,
            )
            if rc != 0:
                return WarmShortfall(
                    ShortfallReason.WORKTREE_ADD_FAILED,
                    f'worktree add failed (rc={rc}, err={err!r})',
                )
            logger.info(
                'acquire_spec_lane: created %s (HEAD=%s)', lane, merge_commit[:8],
            )
        return None

    async def _spec_lane_cold_fallback(
        self, pool: WarmLanePool, lane: Path, merge_commit: str, shortfall: WarmShortfall,
    ) -> tuple[Path, bool]:
        """Give an acquired ``_spec-`` lane back, report it, and verify cold instead (inv.6)."""
        logger.warning(
            'acquire_spec_lane: %s for %s — releasing lane; speculative verify '
            'of %s runs COLD', shortfall.detail, lane, merge_commit[:8],
        )
        census = pool.census(None)
        await complete_despite_cancellation(pool.release(lane))
        self._cold_fallbacks.report(
            ColdFallbackSite.SPEC_LANE, shortfall,
            commit=merge_commit, wanted_lane=lane.name, pool_census=census,
        )
        return await self.create_ephemeral_verify_worktree(merge_commit), False

    async def release_spec_lane(self, lane: Path, *, warm: bool) -> None:
        """Release a ``_spec-`` lane after a speculative merge verify.

        **Warm path** (``warm=True`` — pool lane):
            ``await self.spec_warm_lane_pool.release(lane)`` — flips
            ASSIGNED→FREE, never removing the worktree; its retained ``target/``
            is harmless, since the next acquire's ``--fresh-checkout`` replaces it.

        **Cold path** (``warm=False`` — ephemeral fallback worktree):
            ``await self.cleanup_merge_worktree(lane)`` — removes the
            throwaway ``_merge-<uuid>`` worktree created by
            :meth:`create_ephemeral_verify_worktree`.

        **Idempotent**: releasing a FREE lane, an already-cleaned path, or an
        unknown path is a no-op (never raises).  Mirrors the
        ``release_warm_lane`` best-effort / never-raise contract so a hiccup
        cannot strand the scheduler.

        Args:
            lane: Path returned by :meth:`acquire_spec_lane`.
            warm: True when *lane* is a warm ``_spec-`` pool lane; False when
                it is a cold ephemeral fallback worktree.
        """
        try:
            if warm and self.spec_warm_lane_pool is not None:
                await self.spec_warm_lane_pool.release(lane)
                logger.debug('release_spec_lane: released warm lane %s', lane)
            else:
                await self.cleanup_merge_worktree(lane)
                logger.debug('release_spec_lane: cleaned up cold lane %s', lane)
        except Exception:
            logger.warning(
                'release_spec_lane: error releasing %s (warm=%s)',
                lane, warm, exc_info=True,
            )

    async def _try_reclaim_lane_for(
        self,
        branch_name: str,
        *,
        title: str | None = None,
        branch: str | None = None,
        exclude: Collection[Path] | None = None,
    ) -> Path | None:
        """Attempt to steal a non-dispatched non-terminal lane for *branch_name*.

        Called from :meth:`acquire_warm_lane` when :meth:`acquire_for` returns
        None (pool exhausted).  Returns the reclaimed lane Path on success, or
        None if either callback is not wired, the candidate set is empty, or
        no eligible victim exists.

        *title*/*branch* are threaded into :meth:`WarmLanePool.reclaim_victim`'s
        durable write-through (task 2986, single writer) so the re-keyed
        ASSIGNED record keeps the thief's task_id/title/branch.

        Victim eligibility (checked by :meth:`WarmLanePool.reclaim_victim`):
        - ``victim != branch_name`` — never steal from self.
        - ``victim in candidates`` — non-terminal, per the async provider.
        - ``not is_dispatched(victim)`` — re-checked atomically under the pool
          lock (TOCTOU guard; see design note in task 1933).
        - ``lane state == ASSIGNED`` — only steal a live assignment.
        - ``lane not in exclude`` — filtered HERE, by this method (task 4930).

        *exclude* is the set of lanes the calling acquire has ALREADY
        stole-and-failed on, and it is load-bearing rather than cosmetic: a
        failed steal unwinds through :meth:`_abort_lane_acquisition`, whose
        final act is ``pool.release(lane)`` — returning the hostile lane to
        FREE, where it is the lowest-index candidate ``acquire_for`` would hand
        straight back.  Without this filter (and its paired veto-and-release in
        :meth:`_acquire_warm_lane_impl`, which is what forces control back onto
        this method at all) the steal-path retry loop would be a silent no-op.
        The filter runs BEFORE the async candidate provider and
        :meth:`WarmLanePool.reclaim_victim` are consulted, so an excluded lane
        is never re-keyed and then discarded — a victim whose only eligible
        lane is excluded is left entirely undisturbed.

        Comparison is by lane ``Path`` — what the caller actually knows —
        never by victim branch name, which changes between attempts (the
        previous attempt's steal re-keyed that lane to the thief, and the
        subsequent release dropped the entry altogether).

        ``exclude=None`` (the default) skips the filter entirely, keeping all
        existing call shapes byte-identical.

        Before routing the stolen lane into the reset, commits any uncommitted
        *tracked* WIP onto the victim's still-checked-out branch so 1912
        branch-retention preserves it via the retained branch ref for future
        ``reattach`` recovery.  ``.task/plan.json`` is intentionally excluded
        (task metadata lives outside the worktree for the orchestrator hot
        path; any leftover ``.task/`` is covered by this repo's root
        ``.gitignore`` ``.task/`` entry) and is **not** preserved across the
        reclaim; the resumed victim takes the orphan-commits reattach path,
        not disk-backstop reuse.

        Emits a WARNING on every steal as an ops signal that pool pressure
        required the safety valve.
        """
        if (
            self.warm_lane_reclaim_candidate_provider is None
            or self.warm_lane_dispatched_predicate is None
            or self.warm_lane_pool is None
        ):
            return None

        pool = self.warm_lane_pool
        assignments = pool.assignments_snapshot()
        candidates = list(assignments.keys())
        if exclude:
            # Task 4930: drop every victim whose lane this acquire already
            # stole-and-failed on, BEFORE the async provider or reclaim_victim
            # are consulted — see the docstring's exclusion rationale.
            excluded = set(exclude)
            candidates = [
                victim for victim, lane in assignments.items()
                if lane not in excluded
            ]
        if not candidates:
            return None

        eligible = await self.warm_lane_reclaim_candidate_provider(candidates)
        if not eligible:
            return None

        victim_result = await pool.reclaim_victim(
            branch_name, eligible, self.warm_lane_dispatched_predicate,
            title=title, branch=branch,
        )
        if victim_result is None:
            return None

        victim_branch, lane = victim_result
        # Best-effort: commit any uncommitted WIP onto the victim's branch
        # (which is still checked out at this lane) before resetting it.
        # 1912 branch-retention preserves the committed WIP so the resumed
        # victim recovers it via the reattach path.
        try:
            await self.commit(
                lane,
                f'chore: save WIP before warm-lane reclaim [lane {victim_branch}]',
            )
        except Exception:
            logger.warning(
                'acquire_warm_lane: reclaim WIP commit failed for lane %s '
                '(victim=%r) — proceeding with reset; uncommitted WIP may be lost',
                lane, victim_branch,
            )

        logger.warning(
            'acquire_warm_lane: reclaim-on-exhaustion — stole lane %s from '
            'non-dispatched task %r for %r (pool pressure)',
            lane, victim_branch, branch_name,
        )
        return lane

    def _assemble_warm_lane_census(self) -> WarmLanePoolCensus:
        """Assemble the typed warm-lane pool census (PRD α / W2a).

        The SINGLE census assembler (INV-5 / PRD dec.7): reads
        ``self.warm_lane_pool`` + ``self.warm_lane_dispatched_predicate`` and
        counts durable QUARANTINED records via
        ``self._lane_lifecycle.all_records()``, then delegates the pure
        classification to :meth:`WarmLanePool.census`.  Both α consumers — the
        WARNING at the EXHAUSTED return and the ``WarmLanePoolExhausted``
        message at the raise site — call this; PRD β (MCP tool) and ε
        (structural-exhaustion L2) will too, so the four consumers cannot drift
        in how the counts are derived.

        Never raises: this is a diagnostic on the error path and must not mask
        the EXHAUSTED signal.
        - Pool disabled (``warm_lane_pool is None``): returns an all-zero
          census (defensive; the α call sites only reach here with the pool
          enabled, but the assembler stays total for β/ε reuse).
        - Durable-record scan I/O error (``OSError``): logs a WARNING and
          counts ``n_quarantined`` as 0 rather than letting a disk hiccup
          crash the census (loud-over-silent, but never mis-loud).
        """
        if self.warm_lane_pool is None:
            return WarmLanePoolCensus(
                size=0,
                n_free=0,
                n_assigned_dispatched=0,
                n_pinned_non_dispatched=0,
                n_unknown_dispatch=0,
                n_quarantined=0,
            )
        try:
            n_quarantined = sum(
                1
                for record in self._lane_lifecycle.all_records().values()
                if record.state is LaneState.QUARANTINED
            )
        except OSError:
            logger.warning(
                'acquire_warm_lane: census could not scan durable lane '
                'records for QUARANTINED count — reporting n_quarantined=0',
                exc_info=True,
            )
            n_quarantined = 0
        return self.warm_lane_pool.census(
            is_dispatched=self.warm_lane_dispatched_predicate,
            n_quarantined=n_quarantined,
        )

    def warn_on_warm_lane_pool_shrink(self) -> WarmLanePoolShrink | None:
        """Log ONE WARNING naming every over-cap lane that may still hold an assignment.

        A startup diagnostic for a restart with a smaller pool: each over-cap
        lane whose durable record is ASSIGNED/IN_USE, or missing, is named
        with its state and task, i.e. the assignments recovery is about to
        adopt.  Lanes that already drained keep their directories, so they
        are named at INFO only and the warning clears once the shrink's lanes
        drain.  Returns the full report, or None when the pool is disabled or
        the pool directory / durable records cannot be read.  Never raises.
        """
        pool = self.warm_lane_pool
        if pool is None:
            return None
        try:
            resident = [entry for entry in self.worktree_base.iterdir() if entry.is_dir()]
            records = self._lane_lifecycle.all_records()
        except OSError:
            logger.warning(
                'warm-lane pool shrink check could not read %s — skipped',
                self.worktree_base, exc_info=True,
            )
            return None
        report = pool.over_cap_report(resident, records)
        undrained, drained = report.undrained(), report.drained()
        if undrained.lanes:
            logger.warning(
                'warm-lane pool SHRINK: %d lane(s) resident beyond capacity %d '
                'may still hold an assignment — live assignments on them are '
                'adopted as over-cap lanes that drain on release; any left '
                'assigned-but-unadopted after startup stays stranded until '
                'released: %s',
                len(undrained.lanes), report.capacity, undrained.render(),
            )
        if drained.lanes:
            logger.info(
                'warm-lane pool: %d drained over-cap lane(s) kept on disk beyond '
                'capacity %d: %s',
                len(drained.lanes), report.capacity, drained.render(),
            )
        return report

    def _note_structural_exhaustion(self, census: 'WarmLanePoolCensus') -> None:
        """Count consecutive pool EXHAUSTED; fire the loudness callback at
        threshold (task 2988, PRD ε pole-2 — the silent-infinite-requeue pole).

        Increments the pool-GLOBAL ``_consecutive_exhausted`` counter (reset to 0
        on any successful FRESH allocation or safety-valve reclaim in
        :meth:`_acquire_warm_lane_impl`).  Once the counter reaches
        ``config.warm_lane_structural_exhaustion_l2_threshold`` and a
        ``_on_structural_exhaustion`` callback is installed (by the Harness when
        a pool exists), fires it with ``(count, census)`` so the Harness files
        ONE deduped born-at-L2 — the sole loud signal that the pool is stuck
        handing out EXHAUSTED forever.

        RATE-LIMITED (review amendment — efficiency): fires on the EXACT
        threshold crossing and then only every
        ``_STRUCTURAL_EXHAUSTION_L2_REFIRE_EVERY``-th subsequent consecutive
        EXHAUSTED — NOT on every trip.  Unlike the :class:`WarmLanePool`
        drift-counter (which resets on every successful round, so its per-trip
        fire is naturally bounded), this counter never resets while the pool
        stays stuck, so firing on every trip would run the harness filer's
        O(pending-escalations) dedup scan (``find_pending_l2_by_root_cause``) on
        the acquire chokepoint for every attempt.  The periodic re-fire still
        re-files the born-at-L2 if an operator resolves it while the pool remains
        structurally exhausted; dedup keeps at most one pending L2 regardless of
        trip count.  Callback exceptions are swallowed+logged (I3 fail-open) —
        escalation-filing must never break the acquire path.  Increment + fire
        run synchronously (no ``await``), so they are atomic under the single
        asyncio loop despite concurrent acquires — the same property the pool
        drift-counter relies on.
        """
        self._consecutive_exhausted += 1
        count = self._consecutive_exhausted
        threshold = self.config.warm_lane_structural_exhaustion_l2_threshold
        # Fire on the crossing (count == threshold → (count - threshold) == 0)
        # and every _STRUCTURAL_EXHAUSTION_L2_REFIRE_EVERY-th trip after it —
        # never on every acquire (see the constant's rationale).
        if (
            count >= threshold
            and (count - threshold) % _STRUCTURAL_EXHAUSTION_L2_REFIRE_EVERY == 0
            and self._on_structural_exhaustion is not None
        ):
            try:
                self._on_structural_exhaustion(count, census)
            except Exception:
                logger.warning(
                    'acquire_warm_lane: _on_structural_exhaustion callback raised '
                    '(consecutive_exhausted=%d) — swallowed (fail-open, I3)',
                    count, exc_info=True,
                )

    async def acquire_warm_lane(
        self,
        branch_name: str,
        start_ref: str,
        *,
        expected_title: str | None = None,
        recut_ruling: RecutRuling | None = None,
        stack_on: StackTarget | None = None,
    ) -> 'WorktreeInfo | WarmLaneUnavailable':
        """Bounded steal-path retry driver over :meth:`_acquire_warm_lane_impl`.

        Delegates to :meth:`_acquire_warm_lane_impl` for the full acquire
        logic (see that method's docstring for the complete contract). The
        durable ASSIGNED lifecycle edge is recorded INSIDE the impl, at each
        named route's success return, via :meth:`_note_assigned_via_route`
        (PRD W11 eta Mechanism 3) — so this wrapper needs no post-hoc
        chokepoint. Fault paths return WarmLaneUnavailable (never
        WorktreeInfo), so they never write ASSIGNED — consistent with
        :meth:`_abort_lane_acquisition` teardown.

        **The retry (task 4930).**  The reclaim-on-exhaustion safety valve
        (:meth:`_try_reclaim_lane_for`) is the ONE acquisition route that hands
        out a lane without validating its state: it takes whatever
        :meth:`WarmLanePool.reclaim_victim` re-keys — conflicted index, branch
        already checked out at another worktree, a ``<lane>.lock`` held by a
        concurrent GC reseed — and routes it into the same provisioning body as
        a recycled FREE lane.  Roughly 2% of the measured ~65 steals/day land
        on such a lane, and before this driver every one of them stranded a
        task at BLOCKED + L1 with ``agent_invocations=0``.

        Retries ONLY when BOTH hold:

        1. the failed attempt actually STOLE a lane (``on_steal`` fired) — a
           FREE-lane failure is not evidence that a different lane is
           healthier, so its disposition is unchanged byte-for-byte; and
        2. the sentinel is in :data:`_STEAL_RETRYABLE` (``FAULT`` /
           ``LANE_LOCK_TIMEOUT`` / ``LANE_LOCK_CONTENDED``) — every host-scoped
           or already-requeuing sentinel passes straight through.

        Each failed lane joins a call-LOCAL exclusion set threaded back into
        the next attempt, which is what forces the loop onto a genuinely
        DIFFERENT lane (see :meth:`_try_reclaim_lane_for`'s docstring for why
        the released lane would otherwise be re-handed immediately).  After
        :data:`_WARM_LANE_STEAL_MAX_ATTEMPTS` the driver returns
        ``STEAL_FAILED`` — a requeue class, not a block.

        **The cost of a retry is paid by OTHER tasks, not by this one.**  Every
        attempt past the first is itself a steal: it evicts another
        non-dispatched task from its lane (commits its WIP, resets the lane,
        forces it to re-acquire).  So a failing acquire displaces up to
        ``_WARM_LANE_STEAL_MAX_ATTEMPTS`` innocent tasks instead of one, and the
        cap bounds that per-acquire, NOT fleet-wide: under a HOST-scoped
        condition that surfaces as generic ``FAULT`` (a repo-wide
        ``git worktree add`` failure, a corrupt base seeding rc=1, an unexpected
        provisioning exception) every dispatch evicts three victims that then
        requeue and steal again.  A future retune of that constant must price in
        the victim evictions, not just this acquire's added latency.

        Short-circuiting the loop when two DIFFERENT lanes fail with the SAME
        sentinel would look like a cheap host-scope detector and is deliberately
        NOT done: all three measured lane-scoped hostility modes (conflicted
        index, branch checked out elsewhere, unexpected provisioning exception)
        collapse into that same ``FAULT``, so the heuristic cannot separate them
        from a host-wide fault and would instead cut the retry — the whole point
        of this driver — down to one for the incident's own signature.

        Everything the retry needs lives on THIS call's stack (``excluded``,
        ``stolen``), never on the instance: ``acquire_warm_lane`` runs
        concurrently for different tasks on one shared GitOps, the same
        constraint the impl's call-LOCAL ``route`` classifier documents.
        :class:`BranchResetError` still propagates untouched.

        ``recut_ruling`` — a pending re-cut ruling: raise
        :class:`RecutRulingViolation` before any route is entered while a
        prior incarnation of the branch survives.

        A task branch already checked out in another worktree is settled the
        same way, before any route: :meth:`_settle_branch_checkout` reuses or
        detaches the lane holding it, or raises
        :class:`BranchCheckedOutElsewhere` with no lane touched.  That is also
        why an "already used by worktree" checkout can no longer reach the
        steal-retry loop, whose FAULT retry would only livelock on it.
        """
        await self._refuse_prior_incarnation(branch_name, recut_ruling)
        await self._settle_branch_checkout(branch_name)
        excluded: set[Path] = set()
        attempted: list[tuple[Path, WarmLaneUnavailable]] = []
        for attempt in range(1, _WARM_LANE_STEAL_MAX_ATTEMPTS + 1):
            # Call-LOCAL steal record: appended by the impl the instant a steal
            # succeeds, so an empty list after the call means this attempt did
            # NOT take the steal route.
            stolen: list[Path] = []
            result = await self._acquire_warm_lane_impl(
                branch_name, start_ref, expected_title=expected_title,
                steal_excluded=frozenset(excluded),
                on_steal=stolen.append,
                stack_on=stack_on,
            )
            if isinstance(result, WorktreeInfo):
                return result
            if not stolen:
                # Not a steal-path outcome (FREE-lane failure, a pre-acquire
                # gate, or the valve found no victim at all) — unchanged
                # disposition.
                return result
            if result not in _STEAL_RETRYABLE:
                # Host-scoped or already-requeuing sentinel — another lane
                # cannot help.  Pass through byte-identically.
                return result
            failed_lane = stolen[-1]
            excluded.add(failed_lane)
            attempted.append((failed_lane, result))
            if attempt < _WARM_LANE_STEAL_MAX_ATTEMPTS:
                logger.warning(
                    'acquire_warm_lane: steal-retry — stolen lane %s failed to '
                    'provision for %r (sentinel=%s, attempt %d/%d); excluding '
                    'it and stealing a different lane',
                    failed_lane, branch_name, result.value,
                    attempt, _WARM_LANE_STEAL_MAX_ATTEMPTS,
                )

        # Every attempt stole a lane and every one of them failed to provision.
        # This is the operator-facing signal that the pool is handing out
        # hostile lanes — name each lane AND the sentinel it produced, so one
        # journal line distinguishes a single recurring bad lane from a
        # host-wide condition.
        logger.warning(
            'acquire_warm_lane: steal-retry EXHAUSTED for %r after %d attempts '
            '— every stolen lane failed to provision: %s',
            branch_name, _WARM_LANE_STEAL_MAX_ATTEMPTS,
            ', '.join(f'{lane}={sentinel.value}' for lane, sentinel in attempted),
        )
        return WarmLaneUnavailable.STEAL_FAILED

    async def _settle_branch_checkout(self, branch_name: str) -> None:
        """Settle the worktree that already holds ``task/<branch_name>``, if any.

        git checks a branch out in at most one worktree, so landing it on any
        other lane fails "already used by worktree".  The decision is
        :func:`orchestrator.lane_branch_holder.decide_branch_holder`: a lane
        the task still durably owns is re-pinned so the REUSE route takes it;
        an ownerless, unquarantined lane is detached and released, pinned to
        this task meanwhile so no concurrent acquire can take it mid-detach
        (on a refused detach the pin stays, keeping its WIP away from other
        tasks); anything else raises :class:`BranchCheckedOutElsewhere`.  An
        unreadable worktree listing fails open.
        """
        pool = self.warm_lane_pool
        if pool is None or pool.assignment_for(branch_name) is not None:
            return
        full_branch = f'{self.config.branch_prefix}{branch_name}'
        holder = await self._worktree_holding_branch(full_branch)
        if holder is None:
            return
        lane = pool.canonical_lane(holder)
        action = decide_branch_holder(
            task_id=branch_name,
            lane=lane,
            lane_held=lane is not None and pool.is_assigned(lane),
            record=self._lane_lifecycle.read(lane) if lane is not None else None,
        )
        if lane is not None and action is BranchHolderAction.REUSE_OWN_LANE:
            pool.restore_assignment(branch_name, lane)
            logger.info(
                'acquire_warm_lane: %s is checked out in its own lane %s — '
                're-pinned for reuse', full_branch, lane,
            )
            return
        if lane is not None and action is BranchHolderAction.DETACH_OWNERLESS_LANE:
            pool.restore_assignment(branch_name, lane)
            if await self.detach_lane_checkout(lane, branch_name):
                await pool.release(lane)
                return
        raise BranchCheckedOutElsewhere(full_branch, holder, action)

    async def prewarm_pool(self, start_ref: str) -> PoolPrewarmResult:
        """Eagerly materialize every pool lane to its at-rest idle state (task 2879).

        ROOT CAUSE this addresses: the warm-lane pool is provisioned LAZILY —
        ``WarmLanePool`` builds ``effective_N`` FREE lanes in memory, but the
        on-disk ``git worktree add`` for each ``_lane-k`` happens only inside
        the acquire create-once branch, the first time that specific lane is
        acquired.  Since acquire hands out the lowest-numbered FREE lane first,
        a high-numbered lane materializes on disk only when that many lanes are
        simultaneously ASSIGNED — so on a host peaking below ``effective_N``
        the spare lanes are never demanded, never created, and the intended
        headroom is a phantom (present in the in-memory state machine, absent
        on disk).

        ``prewarm_pool`` closes that gap: for each lane not already registered
        it runs ``git worktree add --detach <lane> <start_ref>`` then
        :meth:`_seed_warm_lane` ``--fresh-checkout``, leaving the pool slot
        FREE.  A prewarmed lane is byte-identical to a RELEASED idle lane (a
        registered worktree on a DETACHED HEAD — no ``task/...`` branch — with
        a seeded ``target/``), so the EXISTING reset-in-place acquire path
        adopts it unchanged: a brand-new task id has no orphan commits, so
        ``_reset_warm_lane`` does ``checkout -f -B task/<id> start_ref`` from
        the detached HEAD.

        Contract:
        - **No-op when the pool is disabled** (``warm_lane_pool is None``) —
          returns ``PoolPrewarmResult(target=0)``.  Callers still gate on
          ``warm_lane_pool is not None``; this keeps the method safe to call
          unconditionally.
        - **ABSENT-base short-circuit** — mirrors acquire's pre-acquire gate:
          when :meth:`_warm_lane_base_resolvable` is
          :attr:`WarmBaseHealth.ABSENT` (a provably missing/empty CoW seed
          base — a HOST-SCOPED condition, one base serves every lane), logs a
          WARNING and returns without touching any lane
          (``materialized == 0``).
        - **SEQUENTIAL** — ``git worktree add`` serializes on a repo-level
          administrative lock and concurrent adds from the same
          ``project_root`` transiently fail during a warm-up burst (the
          codebase already guards this for ``_spec-`` lanes via
          ``_spec_wt_create_lock``).  Startup is not latency-critical, and
          sequential creation also bounds the transient disk pressure of a
          create+seed burst.
        - **Idempotent** — a lane already registered on disk is counted
          ``already_resident`` and left completely untouched (no worktree add,
          no reseed), so prewarm is safely re-entrant across restarts and
          after the startup reconcile sweeps have restored existing lanes.
        - **Leaves every slot FREE** — prewarm materializes, it does NOT
          assign; it never calls ``acquire_for``/``note_assignment``.

        Returns a :class:`PoolPrewarmResult` (target / already_resident /
        materialized / failed / failures).

        Fail-open by contract — this method never raises.  A per-lane
        worktree-add or seed failure is logged, the half-created worktree
        torn down (:meth:`_teardown_prewarm_lane`), recorded in ``failures``,
        counted, and the loop continues to the next lane.  After the loop, a
        shortfall (``already_resident + materialized < target``) emits ONE
        summary WARNING — the VISIBLE SIGNAL that the pool could not reach
        ``effective_N``.
        """
        pool = self.warm_lane_pool
        if pool is None:
            return PoolPrewarmResult(target=0)

        lanes = pool.lane_paths()
        result = PoolPrewarmResult(target=len(lanes))

        # ABSENT-base gate — mirror acquire's pre-acquire short-circuit; touch
        # no lane when the CoW seed base is provably absent/empty.
        if self._warm_lane_base_resolvable() is WarmBaseHealth.ABSENT:
            logger.warning(
                'prewarm_pool: warm-lane CoW seed base %s is absent/empty — '
                'skipping prewarm of %d lane(s) (host-scoped pool condition); '
                'run reify/scripts/ensure-warm-base.sh to rebuild it',
                self.warm_lane_base_target_path, result.target,
            )
            return result

        for lane in lanes:
            # Idempotent resident-skip: leave an already-registered lane
            # completely untouched (no `git worktree add`, no `_seed_warm_lane`)
            # and count it `already_resident`. This is the sole re-entrancy
            # guard — it makes prewarm safe to call on every boot after the
            # startup reconcile sweeps have already restored existing lanes,
            # and makes a second prewarm on a fully-resident pool a pure no-op.
            if await self._is_registered_worktree(lane):
                result.already_resident += 1
                logger.debug(
                    'prewarm_pool: lane %s already resident — skipping '
                    '(no worktree add, no reseed)', lane,
                )
                continue
            # Wrap each lane's materialization so one bad lane never aborts the
            # loop or wedges startup — a per-lane failure is logged, the
            # half-created worktree torn down, counted, and the loop continues.
            try:
                # Create-once NEUTRAL: --detach (NOT -b task/...) so the lane
                # carries no task branch — byte-identical to a released idle
                # lane. Then CoW-seed target/ so the resident spare is a genuine
                # warm lane. Leave the pool slot FREE (never acquire_for/
                # note_assignment).
                add_rc, _, add_err = await _run(
                    ['git', 'worktree', 'add', '--detach', str(lane), start_ref],
                    cwd=self.project_root,
                )
                if add_rc != 0:
                    # The add itself failed — no worktree was created, so there
                    # is nothing to tear down.
                    logger.warning(
                        'prewarm_pool: git worktree add --detach failed (rc=%d) '
                        'for lane %s: %s', add_rc, lane, add_err.strip(),
                    )
                    result.failures.append((lane, add_rc))
                    result.failed += 1
                    continue

                seed_rc = await self._seed_warm_lane(lane, '--fresh-checkout')
                if seed_rc != 0:
                    # The add succeeded but the seed failed — tear the
                    # half-created worktree back down so a cold shell is never
                    # left registered-but-unseeded (a failed lane must not
                    # masquerade as a materialized warm lane, and would
                    # otherwise be adopted by acquire as if it were warm).
                    # rc sentinels mirror acquire's seed messages: 127 =
                    # seed-warm-lane.sh absent (deploy error); 75 = EX_TEMPFAIL
                    # disk pressure; any other non-zero = generic fault.
                    if seed_rc == 127:
                        logger.warning(
                            'prewarm_pool: seed script absent (rc=127) for lane '
                            '%s — check seed-warm-lane.sh deployment; tearing '
                            'down the half-created worktree', lane,
                        )
                    elif seed_rc == 75:
                        logger.warning(
                            'prewarm_pool: seed reported disk pressure (rc=75) '
                            'for lane %s — tearing down the half-created '
                            'worktree', lane,
                        )
                    else:
                        logger.warning(
                            'prewarm_pool: seed failed (rc=%d) for lane %s — '
                            'tearing down the half-created worktree',
                            seed_rc, lane,
                        )
                    await self._teardown_prewarm_lane(lane)
                    result.failures.append((lane, seed_rc))
                    result.failed += 1
                    continue

                result.materialized += 1
            except Exception as e:
                # Unexpected fault (e.g. a git subprocess raising) — never
                # propagate out of prewarm. Best-effort teardown of any
                # half-created worktree, count it failed, and continue so the
                # remaining lanes still get their chance. rc=-1 marks an
                # unexpected exception (distinct from any real git/seed rc).
                logger.warning(
                    'prewarm_pool: unexpected error materializing lane %s: %s '
                    '— counting as failed and continuing', lane, e, exc_info=True,
                )
                with contextlib.suppress(Exception):
                    await self._teardown_prewarm_lane(lane)
                result.failures.append((lane, -1))
                result.failed += 1
                continue

        # VISIBLE SIGNAL (task requirement): a disk/floor shortfall must never
        # silently cap the pool below effective_N. When fewer lanes are
        # resident than targeted, emit ONE loud structured-facts WARNING naming
        # the shortfall and the failing lanes, so an under-provisioned pool is
        # observable at startup rather than only surfacing later as downstream
        # acquire exhaustion.
        reached = result.already_resident + result.materialized
        if reached < result.target:
            logger.warning(
                'prewarm_pool: SHORTFALL — only %d/%d warm lane(s) resident '
                'after prewarm (already_resident=%d, materialized=%d, '
                'failed=%d); pool is below effective_N. Failing lanes: %s',
                reached, result.target, result.already_resident,
                result.materialized, result.failed,
                ', '.join(
                    f'{lane.name}(rc={rc})' for lane, rc in result.failures
                ) or '(none)',
            )
        else:
            logger.info(
                'prewarm_pool: pool fully materialized — %d/%d warm lane(s) '
                'resident (already_resident=%d, materialized=%d)',
                reached, result.target, result.already_resident,
                result.materialized,
            )

        return result

    async def _teardown_prewarm_lane(self, lane: Path) -> None:
        """Best-effort teardown of a half-created prewarm lane (task 2879).

        Used when ``git worktree add --detach`` succeeded but the subsequent
        seed failed: ``git worktree remove --force <lane>`` drops the worktree
        and its checkout, then a registration-global
        :meth:`_prune_registrations` clears any stale ``.git/worktrees`` admin
        entry left behind, so the failed lane is NOT left registered-but-cold
        (which acquire would otherwise adopt as if it were a warm lane).

        Never raises — teardown is best-effort by contract; a removal failure
        is logged and the prewarm loop still continues to the next lane. A
        prewarmed lane carries a DETACHED HEAD (no ``task/...`` branch), so
        there is never a branch ref to preserve/delete here — unlike acquire's
        ``_abort_lane_acquisition``, which must gate branch deletion.
        """
        try:
            rc, _, err = await _run(
                ['git', 'worktree', 'remove', '--force', str(lane)],
                cwd=self.project_root,
            )
            if rc != 0:
                logger.warning(
                    'prewarm_pool: worktree remove --force failed (rc=%d) for '
                    'lane %s: %s', rc, lane, err.strip(),
                )
        except Exception as e:
            logger.warning(
                'prewarm_pool: worktree remove --force raised for lane %s: %s',
                lane, e,
            )
        # Registration-global prune clears any stale admin entry (routed
        # through the guarded chokepoint so the pool-storage guard applies).
        await self._prune_registrations(context='prewarm_pool-teardown')

    async def _acquire_warm_lane_impl(
        self,
        branch_name: str,
        start_ref: str,
        *,
        expected_title: str | None = None,
        steal_excluded: frozenset[Path] = frozenset(),
        on_steal: 'Callable[[Path], None] | None' = None,
        stack_on: StackTarget | None = None,
    ) -> 'WorktreeInfo | WarmLaneUnavailable':
        """Allocate a FREE warm lane, seed/reset it, and return a WorktreeInfo.

        **Create-once path** (lane not yet a registered worktree):
            ``git worktree add -b task/<branch_name> <lane> <start_ref>``,
            then seed via :meth:`_seed_warm_lane(lane, '--fresh-checkout')`.

        **Reset-in-place path** (lane already registered — added in step-10):
            Handled by :meth:`_reset_warm_lane` then always re-seeded from the
            current base via ``_seed_warm_lane(lane, '--fresh-checkout')`` (D10
            always-re-seed-at-acquire).  The lane is the ``§9.5`` within-assignment
            reset_lane primitive; the re-seed layers on top to deliver at-head
            warmth for the NEW task.

        **Identity guard** (``expected_title``, step-26):
            When *expected_title* is supplied, any reuse candidate (in-memory
            map hit *or* on-disk metadata.json match) has its stored title checked
            via :func:`identities_match`.  On mismatch the stale assignment is
            dropped from the pool and the lane is reset in-place (fresh path) —
            so a recycled-id task never inherits the prior task's ``.task/``
            state.  ``expected_title=None`` (default) disables the guard and
            all existing callers/tests are unaffected.

        **Prior occupant's interrupted operation** (task 10991):
            Before routing, every acquire moves any rebase, merge, cherry-pick
            or revert state left in the lane aside into a common-dir specimen
            (``orchestrator/src/orchestrator/rebase_recovery.py::quarantine_interrupted_operation``),
            never aborting it.  No ref, HEAD or tree moves, and it never raises.

        **One consumer per lane** (cow-seeding §9.5 inv.2, task 12581):
            Once a lane is selected, every route contends on ``<lane>.lock``
            before it touches the lane, holding it through the seed until the
            route returns (:meth:`_route_acquired_lane`).  If another consumer,
            such as a warm-lane-gc.sh reset, still holds it after
            ``_ACQUIRE_WARM_LANE_LOCK_WAIT_SECS``, the acquire returns
            ``LANE_LOCK_CONTENDED`` with the lane untouched
            (:meth:`_refuse_contended_lane`).

        **Pre-acquire base-health gate** (task 2061, runs FIRST — before the ε
        disk-guard and before :func:`acquire_for`):
            Calls :meth:`_warm_lane_base_resolvable`.  A definite
            ``WarmBaseHealth.ABSENT`` short-circuits with
            ``WarmLaneUnavailable.BASE_ABSENT`` — no lane is touched (no
            worktree-add, no seed invocation, disk-guard scripts never run).
            This is a HOST-SCOPED pool condition (one base serves every
            lane), so :meth:`create_worktree` raises
            :class:`WarmLanePoolHardDown` for it, and the workflow requeues
            (fail-open, inv.6) instead of escalating a per-task blocked+L1.
            ``WarmBaseHealth.INDETERMINATE`` (a transient stat/readlink
            hiccup) falls through to the normal acquire path — it must never
            masquerade as a genuine outage.

        **ε pre-acquire disk-guard** (``config.warm_lane_disk_guard``, task-1860):
            When the knob is True, runs γ ``warm-lane-disk-guard.sh check`` →
            on exit 75 (EX_TEMPFAIL/disk pressure) invokes δ ``warm-lane-gc.sh
            reclaim`` to free stale capacity → re-checks.  If STILL pressured,
            returns ``WarmLaneUnavailable.DISK_PRESSURE`` so
            :meth:`create_worktree` raises :class:`WarmLaneDiskPressure` →
            workflow requeues (exit-75) instead of proceeding into an ENOSPC
            build.  Runs BEFORE :func:`acquire_for` so all idle lanes remain
            FREE for δ's reclaim.  Fail-open on absent scripts (rc 127): no
            guard / nothing reclaimed — byte-identical to today until reify
            γ/δ are deployed.

        **θ proactive soft-floor throttle** (``config.warm_lane_soft_floor``,
        task 2443, §9.5): runs immediately AFTER the ε hard-floor check above
        and BEFORE :func:`acquire_for`, and ONLY for a FRESH allocation (no
        lane already mapped to *branch_name* — a reuse/live-requeue is never
        throttled).  When the knob is True, runs ε's ``warm-lane-disk-guard.sh
        check --soft`` (a soft floor ABOVE the hard floor).  On soft pressure
        (rc=3), returns ``WarmLaneUnavailable.SOFT_PRESSURE`` so
        :meth:`create_worktree` raises :class:`WarmLaneSoftPressure` →
        workflow requeues as backpressure (inv.11: never an escalation/fault;
        the hard-floor exit-75 path above is unchanged).  Independent of
        ``warm_lane_disk_guard``; fail-open on absent script (rc 127) —
        byte-identical to today until reify ships ``check --soft``.

        Returns:
            WorktreeInfo  — success; lane is ASSIGNED and seeded.
            WarmLaneUnavailable.EXHAUSTED — all pool lanes are ASSIGNED
                (backpressure; caller should requeue).
            WarmLaneUnavailable.FAULT — seed/worktree-add failure, absent
                seed script, or a ``<lane>.lock`` that cannot be opened, in
                which case no route ran (infra fault; caller should escalate
                blocked+L1).
            WarmLaneUnavailable.DISK_PRESSURE — pre-acquire ε disk-guard
                detected persistent pressure (rc=75 after reclaim), OR seed
                exited 75 (EX_TEMPFAIL); transient disk pressure (caller should
                requeue with annotation).
            WarmLaneUnavailable.SOFT_PRESSURE — θ proactive soft-floor
                throttle detected soft pressure (rc=3) for a FRESH allocation
                (caller should requeue as backpressure; never an escalation —
                distinct from DISK_PRESSURE's exit-75 hard floor).
            WarmLaneUnavailable.BASE_ABSENT — pre-acquire base-health gate
                found the warm-lane CoW seed base provably absent/empty
                (:meth:`_warm_lane_base_resolvable` returned
                ``WarmBaseHealth.ABSENT``).  HOST-SCOPED pool condition;
                caller should requeue (fail-open), never escalate blocked+L1.
            WarmLaneUnavailable.LANE_LOCK_CONTENDED — another consumer held
                ``<lane>.lock`` for the whole bounded wait; no route ran
                (caller should requeue).
            WarmLaneUnavailable.DISABLED — pool knob is off; this is a
                programming error (callers MUST guard with
                ``if self.warm_lane_pool is not None`` before calling).
                Returned rather than raising so the function contract
                "never raises internally" holds; callers that receive
                DISABLED must NOT requeue — they should fall back to the
                cold path or raise immediately.

            Never raises internally; the lane is always released before
            returning any WarmLaneUnavailable value, except that a REUSE hit
            refused before any route ran keeps its assignment: its lane lock
            was contended (``LANE_LOCK_CONTENDED``) or could not be opened
            (``FAULT``).
        """
        if self.warm_lane_pool is None:
            # Programming error: callers must guard with
            # `if self.warm_lane_pool is not None` before invoking.
            # A disabled pool is NOT 'backpressure' — returning EXHAUSTED
            # here would silently requeue a task forever if a future caller
            # skips the guard.  DISABLED is a distinct sentinel so callers
            # that don't handle it hit an explicit error path rather than
            # infinite requeue.
            return WarmLaneUnavailable.DISABLED

        # Task 2061: pre-acquire base-health gate.  Runs FIRST (before the ε
        # disk-guard and before acquire_for) so a definite ABSENT short-circuits
        # without running the disk-guard scripts or touching/assigning any lane.
        # A base-absent CoW seed base is a HOST-SCOPED pool condition (one base
        # serves every lane) — create_worktree maps BASE_ABSENT to
        # WarmLanePoolHardDown so the workflow requeues (fail-open, inv.6)
        # instead of every dispatched task independently faulting into a
        # per-task blocked+L1 escalation.  INDETERMINATE (a transient
        # stat/readlink hiccup) deliberately falls through to the normal
        # acquire path below — it must never masquerade as a genuine outage.
        if self._warm_lane_base_resolvable() is WarmBaseHealth.ABSENT:
            logger.warning(
                'acquire_warm_lane: warm-lane CoW seed base %s is absent/empty '
                '— refusing to allocate a lane (host-scoped pool condition); '
                'run reify/scripts/ensure-warm-base.sh to rebuild it',
                self.warm_lane_base_target_path,
            )
            return WarmLaneUnavailable.BASE_ABSENT

        # ε: pre-acquire disk-guard (check → reclaim → recheck → DISK_PRESSURE/exit-75).
        # Running BEFORE acquire_for keeps all idle lanes FREE so δ's reclaim can reset
        # them.  On still-pressured (rc=75 after reclaim), return DISK_PRESSURE so
        # create_worktree raises WarmLaneDiskPressure → workflow requeues as transient
        # infra (exit-75) instead of proceeding into an ENOSPC build that SIGBUSes the
        # linker.  Fail-open (absent script rc=127) → byte-identical to today.
        #
        # Concurrency note: the guard + δ reclaim run WITHOUT holding warm_lane_pool
        # _lock.  This is intentional — serializing on the pool lock would prevent
        # concurrent acquires from even attempting during a reclaim.  The safety
        # invariant is delegated to the γ/δ scripts: warm-lane-gc.sh MUST only reset
        # lanes that have been idle beyond a configurable safety threshold (e.g. no
        # active acquire_for in flight for those lanes).  Because acquire_for itself
        # holds the pool lock for the registration step, a lane that is mid-acquire
        # will be ASSIGNED in pool state and δ must skip ASSIGNED lanes.  Until reify
        # δ (task-4717) ships with that guarantee documented, the guard is fail-open
        # (rc 127) and the window is a no-op; document it here so the δ author knows
        # the expected contract.
        if self.config.warm_lane_disk_guard and await self._warm_lane_disk_admission_blocked():
            return WarmLaneUnavailable.DISK_PRESSURE

        # θ: proactive soft-floor throttle (task 2443, §9.5 inv.11/inv.12) —
        # runs AFTER the ε hard-floor check above (so a hard-pressure result
        # always wins/short-circuits first, byte-identical ε precedence) and
        # BEFORE acquire_for (so a defer touches no lane; it stays FREE, same
        # as ε).  Gated on BOTH the independent master knob AND a FRESH
        # allocation: an already-mapped branch (assignment_for is not None)
        # is a reuse/live-requeue, not new resident-divergent growth, so it
        # is never throttled — only a fresh lane allocation defers.
        #
        # Amendment (reviewer_comprehensive robustness): _warm_lane_soft_pressure_defer
        # treats the soft-guard's own rc==75 (hard pressure) as a defer signal
        # unconditionally — closing the narrow TOCTOU window where free space
        # falls below the hard floor between ε's check above and the soft
        # guard, and covering the soft-only config (ε off, θ on alone). Either
        # way a fresh lane is never allocated straight past the hard floor.
        # See that method's docstring for detail.
        if (
            self.config.warm_lane_soft_floor
            and self.warm_lane_pool.assignment_for(branch_name) is None
            and await self._warm_lane_soft_pressure_defer(branch_name)
        ):
            return WarmLaneUnavailable.SOFT_PRESSURE

        # Computed BEFORE acquire_for so it can be threaded into the pool's
        # durable write-through (task 2986, single writer): the pool writes the
        # ASSIGNED record with task_id/title/branch at the moment it flips the
        # in-memory slot, so GitOps must supply the branch (and title) up front.
        full_branch = f'{self.config.branch_prefix}{branch_name}'

        acq = await self.warm_lane_pool.acquire_for(
            branch_name, title=expected_title, branch=full_branch,
        )
        # Task 4930: veto a lane this acquire already stole-and-failed on.
        # Counterpart to _try_reclaim_lane_for(exclude=...) and the half that
        # makes the steal-path retry non-trivial: the failed attempt unwound
        # through _abort_lane_acquisition, whose final pool.release(lane)
        # returned the hostile lane to FREE — where it is the LOWEST-INDEX FREE
        # lane and therefore exactly what acquire_for just handed back. Only a
        # FRESH allocation is vetoed: a `reused` hit means the branch is already
        # mapped to that lane, which is a live-requeue, not this retry loop
        # re-picking it.
        #
        # The veto PROBES rather than giving up on free capacity. acquire_for
        # only ever returns the lowest-index FREE lane, so a healthy lane that a
        # concurrent task released during the previous (multi-second)
        # provisioning attempt is invisible behind the excluded one. Vetoing
        # straight to the steal path would then evict a live non-dispatched
        # victim — or, with no eligible victim left, return STEAL_FAILED and
        # burn the task's requeue cap — while a usable FREE lane sat idle.
        # So each declined lane is HELD (kept ASSIGNED, with only its branch key
        # dropped, so the next acquire_for is a fresh allocation that must look
        # PAST it rather than taking the reuse fast path) until acquire_for
        # either yields a non-excluded lane or reports exhaustion; the held
        # lanes are then handed straight back. Bounded by |steal_excluded| + 1
        # iterations (< _WARM_LANE_STEAL_MAX_ATTEMPTS), each consuming one FREE
        # lane, so it always terminates. The pool itself stays a pure FREE/
        # ASSIGNED state machine with no notion of per-acquire retry history —
        # exclusion remains entirely in git_ops (design decision 3); an
        # `exclude=` parameter on acquire_for would do this atomically and is
        # the cleaner long-term shape, but lives in warm_lane_pool.py.
        if acq is not None and not acq[1] and acq[0] in steal_excluded:
            held: list[Path] = []
            try:
                while acq is not None and not acq[1] and acq[0] in steal_excluded:
                    logger.info(
                        'acquire_warm_lane: steal-retry — declining re-handed '
                        'lane %s for %r (already failed this acquire); probing '
                        'for another FREE lane',
                        acq[0], branch_name,
                    )
                    held.append(acq[0])
                    self.warm_lane_pool.drop_assignment(branch_name)
                    acq = await self.warm_lane_pool.acquire_for(
                        branch_name, title=expected_title, branch=full_branch,
                    )
            finally:
                # Always give the held lanes back — they were only ever held to
                # see past them, never used. Released AFTER the probe so the
                # loop cannot be re-handed one it just declined. release() also
                # drops every _assignments entry pointing at the lane, and the
                # lane finally chosen is never among the held ones (a held lane
                # is ASSIGNED and acquire_for only allocates a FREE one), so the
                # winning branch → lane mapping survives intact.
                for held_lane in held:
                    await self.warm_lane_pool.release(held_lane)
        if acq is None:
            # Pool exhausted — try to reclaim a non-dispatched non-terminal lane
            # before falling back to EXHAUSTED (task 1933 safety valve).
            reclaimed = await self._try_reclaim_lane_for(
                branch_name, title=expected_title, branch=full_branch,
                exclude=steal_excluded,
            )
            if reclaimed is None and steal_excluded:
                # Task 4930: this is a RETRY attempt within a single acquire
                # (steal_excluded is non-empty exactly when this call has
                # already stolen and failed at least once), and the valve found
                # no further eligible victim.  Deliberately skips the census +
                # _note_structural_exhaustion below: routing a retry through
                # that counter would let the new loop bump it up to
                # _WARM_LANE_STEAL_MAX_ATTEMPTS times per acquire, driving it
                # toward warm_lane_structural_exhaustion_l2_threshold and
                # manufacturing spurious deduped born-at-L2
                # structural-exhaustion escalations for what is a SINGLE
                # hostile-lane event.  The first-attempt path below keeps that
                # behaviour byte-identically.
                logger.warning(
                    'acquire_warm_lane: steal-retry — no further eligible '
                    'victim for %r after %d excluded lane(s); returning '
                    'STEAL_FAILED (requeue, not structural exhaustion)',
                    branch_name, len(steal_excluded),
                )
                return WarmLaneUnavailable.STEAL_FAILED
            if reclaimed is None:
                # Task 2984 (PRD α): carry the typed census on the exhaustion
                # path so an operator sees WHY the pool is full (free / held by
                # a dispatched task / pinned by a non-dispatched task / unknown
                # / quarantined).  Assembled fresh here (cheap on the rare
                # exhaustion path, race-free) rather than threaded through the
                # shared WarmLaneUnavailable sentinel.
                census = self._assemble_warm_lane_census()
                logger.warning(
                    'acquire_warm_lane: warm-lane pool EXHAUSTED for branch %r — %s',
                    branch_name, census.render(),
                )
                # Pole-2 (task 2988, PRD ε): count consecutive structural
                # exhaustion and, at threshold, fire the harness-installed
                # born-at-L2 loudness callback — reusing the SAME census just
                # assembled for the WARNING so the L2 carries identical counts
                # (INV-5, single assembler).  Best-effort / fail-open: never
                # breaks the acquire path.
                self._note_structural_exhaustion(census)
                return WarmLaneUnavailable.EXHAUSTED  # Pool exhausted → backpressure
            # Stolen lane: registered worktree, reused=False.  Falls through past
            # `if reused:` (False) and `elif not _is_registered_worktree(lane)`
            # (False — it IS registered) into the `else:` already-registered fresh-
            # reset path (_reset_and_seed_recycled_lane + shared tail), reusing all
            # existing reset/reseed/provision logic with zero new git plumbing.
            lane, reused = reclaimed, False
            # Task 4930: tell the retry driver this attempt took the STEAL
            # route, so it can distinguish a steal-path failure (retryable on a
            # different lane) from a FREE-lane one (not retryable). A callback
            # rather than instance state or a widened return type: acquire runs
            # concurrently for different tasks on one shared GitOps, the same
            # constraint the call-LOCAL `route` classifier below documents.
            if on_steal is not None:
                on_steal(reclaimed)
            # Pole-2 (task 2988): a successful safety-valve reclaim proves the
            # pool served a NEW lane — reset the consecutive-EXHAUSTED counter.
            self._consecutive_exhausted = 0
        else:
            lane, reused = acq
            if not reused:
                # A genuinely FRESH allocation (not a live-requeue reuse) proves
                # free capacity — reset the consecutive-EXHAUSTED counter.  A
                # reuse does NOT reset: it is not evidence of a free lane, only
                # of the same branch being re-handed its existing mapping.
                self._consecutive_exhausted = 0

        lock_path = lane_lock_path(lane)
        try:
            fd = await self._acquire_lane_flock_off_thread(
                lock_path, _ACQUIRE_WARM_LANE_LOCK_WAIT_SECS,
            )
        except OSError:
            # The lock file could not even be opened (acquire_merge_verify_flock
            # raises rather than report contention), so nothing touched the lane.
            # A REUSE hit keeps its assignment, as on contention below.
            logger.warning(
                'acquire_warm_lane: cannot open lane lock %s for %r; returning '
                'lane %s untouched', lock_path, branch_name, lane, exc_info=True,
            )
            if not reused:
                await self.warm_lane_pool.release(lane)
            return WarmLaneUnavailable.FAULT
        if fd is None:
            return await self._refuse_contended_lane(
                lane, branch_name, reused=reused, lock_path=lock_path,
            )
        try:
            return await self._route_acquired_lane(
                lane, reused, branch_name, full_branch, start_ref,
                expected_title=expected_title, stack_on=stack_on,
            )
        finally:
            self._release_lane_flock(fd)

    async def _refuse_contended_lane(
        self, lane: Path, branch_name: str, *, reused: bool, lock_path: Path,
    ) -> WarmLaneUnavailable:
        """Refuse *lane* for *branch_name* because another consumer holds its lock.

        No route has touched the lane, so nothing is unwound: no
        :meth:`_abort_lane_acquisition`, whose commit, detach and branch delete
        would race the live holder.  Only the pool slot returns to its pre-call
        state.  A fresh or stolen allocation is released; a REUSE hit keeps its
        assignment, so the requeued task comes back to its own lane and its
        uncommitted WIP never meets another task's recycle reset.
        """
        assert self.warm_lane_pool is not None
        logger.warning(
            'acquire_warm_lane: lane lock %s held by another consumer for %.1fs '
            '— refusing %s for %r before any route touched it (requeue); %s',
            lock_path, _ACQUIRE_WARM_LANE_LOCK_WAIT_SECS, lane, branch_name,
            _lane_lock_holder_facts(lock_path),
        )
        if not reused:
            await self.warm_lane_pool.release(lane)
        return WarmLaneUnavailable.LANE_LOCK_CONTENDED

    async def _route_acquired_lane(
        self,
        lane: Path,
        reused: bool,
        branch_name: str,
        full_branch: str,
        start_ref: str,
        *,
        expected_title: str | None,
        stack_on: StackTarget | None,
    ) -> 'WorktreeInfo | WarmLaneUnavailable':
        """Route and provision *lane*, already selected for *branch_name*.

        The caller, :meth:`_acquire_warm_lane_impl`, holds ``<lane>.lock`` for
        the whole call, so every seed made here runs
        ``SeedLaneLock.HELD_BY_CALLER``.
        """
        # Called only after the pool handed us a lane, so it cannot be None.
        assert self.warm_lane_pool is not None
        # Call-LOCAL route classifier (W11 eta, PRD Mechanism 3) — NOT
        # instance state: acquire_warm_lane runs concurrently for different
        # tasks/lanes, so shared state would race. Set at each branch's
        # routing decision below and consumed by _note_assigned_via_route at
        # every success return (never on a path that faults).
        route: AcquireRoute | None = None

        try:
            # ── Orphaned-lane reuse guard (task 2097) ───────────────────────
            # The reuse path (_reuse_warm_lane -> commit()) and the identity-
            # MISMATCH _reset_warm_lane call both assume a mapped lane is a
            # valid registered worktree. A lane whose dir + .git pointer
            # survive but whose .git/worktrees/<name> admin dir was pruned
            # (mount-down startup window) or corrupted (stale gitdir pointer)
            # is NOT registered and hard-faults ('not a git repository').
            # Try the cheapest recovery first — an in-place `git worktree
            # repair` — and only demote to the create-once self-heal/reattach
            # path (which recovers the committed work via alpha-retention,
            # task 1912) when repair cannot restore the registration. Never
            # FAULT a healable orphan.
            #
            # Perf note (review, task 2097): this puts one `git worktree list
            # --porcelain` fork on every warm-lane REUSE, including the
            # healthy common case. A cheap local stat-only pre-check was
            # considered and rejected: the step-3 repairable-registration
            # fixture leaves the admin dir itself present with only its
            # internal back-pointer corrupted, so a mere existence check on
            # the admin dir cannot distinguish "healthy" from "repairable"
            # without re-deriving `git worktree repair`'s own validation
            # rules — fragile to hand-roll without dedicated tests. Caching
            # the result is also out of scope for this task: it would live
            # in warm_lane_pool.py, which is not a locked module here.
            # Accepting the extra fork; revisit only if profiling shows it
            # matters against real reuse volume.
            #
            # `_orphan_confirmed_unregistered` is set True only when we reach
            # the demote below, at which point `_repair_orphaned_reuse_lane`
            # has ALREADY re-checked registration itself, freshly, as the
            # very last step of its own attempt — regardless of the repair
            # subprocess's exit code (see its docstring: exit code alone is
            # not authoritative). Basing the flag on that post-attempt check,
            # not on the pre-repair check a few lines up, matters: it means
            # the `elif` below can skip a third, redundant
            # `_is_registered_worktree` probe using the FRESHEST available
            # answer rather than a snapshot that predates the repair attempt
            # — if repair's side effects registered the lane despite a
            # nonzero exit, `_repair_orphaned_reuse_lane` already returned
            # True above and this demote never runs at all.
            _orphan_confirmed_unregistered = False
            # route=REUSE_REPAIR (W11 eta): distinguishes the repaired-in-
            # place route from plain REUSE below — set only when the lane
            # WAS unregistered and `_repair_orphaned_reuse_lane` restored its
            # registration in place (as opposed to already being registered,
            # which needs no repair and stays plain REUSE).
            if reused and not await self._is_registered_worktree(lane):
                if await self._repair_orphaned_reuse_lane(lane, branch_name):
                    route = AcquireRoute.REUSE_REPAIR
                else:
                    self.warm_lane_pool.drop_assignment(branch_name)
                    reused = False
                    _orphan_confirmed_unregistered = True
            # else: not reused, already registered, or repair restored the
            # registration in place — proceed (possibly still reused) below.

            # A prior occupant's interrupted rebase/merge rides along with the
            # lane: a checkout does not remove rebase-merge/, and aborting it
            # later resets THAT occupant's branch (reify _lane-20, task 10991).
            # Moved aside on every route, before any of them touches the lane.
            await asyncio.to_thread(rebase_recovery.quarantine_interrupted_operation, lane)

            if reused:
                # ── Reuse path: live requeue of same task on same lane ────
                # Identity guard: if expected_title is set, verify the stored
                # title matches before reusing .task/plan.json + WIP.
                # Fail-open: identities_match returns True when either side is
                # empty, so a title-less lane always reuses as before.
                _ident_ok = (
                    expected_title is None
                    or identities_match(read_worktree_title(lane), expected_title)
                )
                if _ident_ok:
                    # .task/plan.json is preserved; WIP is committed + rebased.
                    if route is None:
                        route = AcquireRoute.REUSE
                    # Dispatch-activity stamp for the GC record gate; see WarmLanePool.refresh_assignment.
                    self.warm_lane_pool.refresh_assignment(branch_name, lane)
                    info = await self._reuse_warm_lane(lane, full_branch, stack_on=stack_on)
                    self._note_assigned_via_route(
                        info.path, route, branch_name, expected_title, full_branch,
                    )
                    return info
                # Mismatch: stale assignment from a recycled id — drop it and
                # reset in-place so the new task starts clean.
                logger.warning(
                    'acquire_warm_lane: in-memory reuse identity MISMATCH for '
                    '%s — expected %r; running fresh reset',
                    lane, expected_title,
                )
                route = AcquireRoute.RECYCLE
                self.warm_lane_pool.drop_assignment(branch_name)
                await self._reset_warm_lane(lane, full_branch, start_ref)
                # β: THIN re-seed — rm target/ before seeding so the re-seed is a
                # fresh CoW copy rather than an in-place overlay on stale blobs.
                # Defensive rmtree is robust even if reify α's replace-capable seed
                # is not yet landed (an emptied target/ seeds cleanly either way).
                await remove_tree(lane / 'target', ignore_errors=True)
                rc = await self._seed_warm_lane(
                    lane, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
                )
                if rc != 0:
                    if rc == 127:
                        logger.warning(
                            'acquire_warm_lane: recycle re-seed — seed script absent '
                            'for lane %s (rc=127) — check seed-warm-lane.sh '
                            'deployment; EVERY task on this host will fault while '
                            'pool is enabled and the script is missing',
                            lane,
                        )
                    else:
                        logger.warning(
                            'acquire_warm_lane: recycle re-seed failed (rc=%d) for '
                            '%s; releasing lane',
                            rc, lane,
                        )
                    # _abort_lane_acquisition (task 2199) — detaches HEAD
                    # first so the branch _reset_warm_lane just checked out
                    # here doesn't leak a "already used by worktree"
                    # collision for the next acquire (task 2062 mid-run leak).
                    await self._abort_lane_acquisition(
                        lane, branch_name, remove_worktree=False,
                    )
                    return _seed_rc_to_unavailable(rc)
                # Falls through to shared tail

            # `_orphan_confirmed_unregistered` (set above) short-circuits this
            # probe when the guard already confirmed the lane unregistered
            # and repair failed — avoids a third `git worktree list
            # --porcelain` fork for the same lane (review, task 2097) and
            # makes the routing decisive: once the guard commits to
            # demote-and-reattach we do not re-probe and risk flipping into
            # the already-registered/reset branch below on a (theoretical,
            # unlikely per review) registration flip-flop between the
            # guard's check and here.
            elif _orphan_confirmed_unregistered or not await self._is_registered_worktree(lane):
                # ── Create-once branch ────────────────────────────────────
                # Pool-storage-absent discriminator (task 2099). This is a
                # BACKSTOP behind the task-2061 base-health gate above
                # (_warm_lane_base_resolvable), which already short-circuits
                # the common BASE_ABSENT case before any lane is touched —
                # this catches its INDETERMINATE fall-through and off-mount-
                # base configs. worktree_base MISSING => an fstab mountpoint
                # dir must exist for the mount to attach, so a missing dir
                # cannot be an unmounted configured mount => genuinely fresh
                # host => safe to build the skeleton below. worktree_base
                # EXISTS but `.pool-root` is absent => suspected unmounted
                # mountpoint => refuse to create a NEW lane on the underlying
                # root fs.
                if self.worktree_base.exists() and not self.pool_storage_present():
                    if self._pool_storage_bootstrap_ok():
                        # First-seed bootstrap (task 2099 review-fix): the CoW
                        # seed base is present & non-empty INSIDE worktree_base,
                        # proving the mount is up — a missing sentinel here is a
                        # fresh host, not an unmounted mountpoint. Without this
                        # escape the very first warm lane on a fresh host would
                        # be refused forever (the sentinel's only writer,
                        # _seed_warm_lane, lives past this gate). Mark it now,
                        # then fall through to the normal create (the seed
                        # re-marks it idempotently).
                        logger.info(
                            'acquire_warm_lane: create-once — .pool-root absent '
                            'but warm base present under %s; first-seed bootstrap '
                            '(marking sentinel, proceeding)', self.worktree_base,
                        )
                        self.mark_pool_storage_present()
                    else:
                        logger.warning(
                            'acquire_warm_lane: create-once — pool storage '
                            'absent/unmounted at %s — refusing to create lane '
                            '%s on the underlying filesystem',
                            self.worktree_base, lane,
                        )
                        self._note_pool_storage_absent()
                        await self._abort_lane_acquisition(
                            lane, branch_name, remove_worktree=False,
                        )
                        return WarmLaneUnavailable.BASE_ABSENT
                # Self-heal: remove a stale unregistered directory so
                # git worktree add doesn't refuse a non-empty dir.
                if lane.exists():
                    logger.warning(
                        'acquire_warm_lane: lane %s exists but is not registered; '
                        'removing stale directory (self-heal)', lane,
                    )
                    await remove_tree(lane)
                lane.parent.mkdir(parents=True, exist_ok=True)

                # Clear the sibling .task-meta/<name> before (re)building the
                # worktree (W11 ε1). This create-once branch is reached only
                # for an UNREGISTERED lane, whose worktree is always rebuilt
                # fresh below (self-heal rmtree above, or `git worktree add`
                # into an absent dir). In the legacy `.task/` world the
                # metadata lived INSIDE the worktree, so that rebuild always
                # destroyed the prior occupant's plan.json/already_done.json/
                # false_premise.json. The relocated .task-meta/<name> lives
                # OUTSIDE the worktree and survives the rebuild unscathed, so
                # a DIFFERENT-task acquisition through this branch (orphan
                # window: registration lost but sibling meta survived, guard
                # at ~2846) would otherwise hand the incoming task the prior
                # occupant's metadata — a data-integrity regression relative
                # to the legacy cleanup (reviewer_comprehensive blocker,
                # create-once route). Cleared unconditionally so it covers
                # BOTH the FRESH (`add -b`) and REATTACH (`_reuse_warm_lane`)
                # sub-routes below AND the lane-dir-already-gone case where
                # the self-heal rmtree never ran. init()/_reuse_warm_lane
                # re-provision this task's own metadata afterward.
                await self._clear_foreign_meta_root(lane)

                # ── γ reattach guard (create-once site) ──────────────────────
                # If the leftover task/<id> branch still carries commits beyond
                # main, attach the worktree to it (no -b) rather than letting
                # the -b create collide ('branch already exists').  Route through
                # _reuse_warm_lane after seeding — the REUSE tail (commit-WIP →
                # rebase_onto_main → re-provision), NOT the shared create tail
                # (gitignore/scrub/merge-base below).  Matches the disk-backstop
                # reuse path so orphan commits are rebased onto current main.
                #
                # _orphan_has_commits wraps the rev-parse --verify existence gate
                # + _branch_has_commits_beyond_main (fail-safe True on git error).
                if await self._orphan_has_commits(full_branch):
                    logger.info(
                        'acquire_warm_lane: reattach (create-once site) — '
                        'orphan %s has commits; attaching lane %s without -b',
                        full_branch, lane,
                    )
                    route = AcquireRoute.CREATE_ONCE_REATTACH
                    _co_add_rc, _, _co_err = await _run(
                        ['git', 'worktree', 'add', str(lane), full_branch],
                        cwd=self.project_root,
                    )
                    if _co_add_rc != 0:
                        # Cannot re-attach (e.g. branch is checked out in another
                        # live worktree).  Raise rather than falling through to any
                        # destructive op — mirrors _cleanup_leftover_branch's
                        # raise-not-destroy contract (inv.10 fail-safe-retain).
                        # acquire_warm_lane's top-level except Exception converts
                        # this to WarmLaneUnavailable.FAULT (lane released, caller
                        # escalates blocked+L1) while leaving full_branch intact.
                        raise RuntimeError(
                            f'acquire_warm_lane: refusing to reset {full_branch!r} '
                            f'— it carries commits beyond {self.config.main_branch} '
                            f'and cannot be safely re-attached to lane {lane} '
                            f'(git worktree add failed: {_co_err.strip()!r}). '
                            f'This would destroy work. Inspect the branch and, '
                            f'once any wanted work is preserved, remove the other '
                            f'worktree and retry: '
                            f'`git branch -D {full_branch}` only after preserving work.'
                        )
                    # Seed as in the normal create-once path; the post-seed tail
                    # is _reuse_warm_lane (commit-WIP → rebase → re-provision),
                    # NOT the shared create tail at the bottom of this method.
                    _co_seed_rc = await self._seed_warm_lane(
                        lane, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
                    )
                    if _co_seed_rc != 0:
                        _co_unavail = _seed_rc_to_unavailable(_co_seed_rc)
                        _co_contended = (
                            _co_unavail is WarmLaneUnavailable.LANE_LOCK_CONTENDED
                        )
                        if _co_seed_rc == 127:
                            logger.warning(
                                'acquire_warm_lane: create-once reattach seed script '
                                'absent for lane %s (rc=127)', lane,
                            )
                        elif _co_contended:
                            logger.warning(
                                'acquire_warm_lane: create-once reattach seed refused '
                                'for lane %s (rc=%d, lane-lock contention) — '
                                'RETAINING the worktree; removing it would race the '
                                'live lock holder',
                                lane, _co_seed_rc,
                            )
                        else:
                            logger.warning(
                                'acquire_warm_lane: create-once reattach seed failed '
                                '(rc=%d) for %s; removing worktree',
                                _co_seed_rc, lane,
                            )
                        await self._abort_lane_acquisition(
                            lane, branch_name, remove_worktree=not _co_contended,
                        )
                        return _co_unavail
                    info = await self._reuse_warm_lane(lane, full_branch, stack_on=stack_on)
                    self._note_assigned_via_route(
                        info.path, route, branch_name, expected_title, full_branch,
                    )
                    return info

                git_add_rc, _, err = await _run(
                    ['git', 'worktree', 'add', '-b', full_branch, str(lane), start_ref],
                    cwd=self.project_root,
                )
                if git_add_rc != 0:
                    logger.warning(
                        'acquire_warm_lane: git worktree add failed for %s: %s', lane, err,
                    )
                    await self._abort_lane_acquisition(
                        lane, branch_name, remove_worktree=True,
                    )
                    return WarmLaneUnavailable.FAULT

                seed_rc = await self._seed_warm_lane(
                    lane, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
                )
                if seed_rc != 0:
                    # Seed failed — remove the just-created worktree and release.
                    # rc=127 specifically means seed-warm-lane.sh is absent from
                    # the lane's scripts/ dir — a deploy/config error that will
                    # affect EVERY task on this host while the pool is enabled,
                    # producing one BLOCKED+L1 escalation per dispatched task.
                    # Operators should check that seed-warm-lane.sh is present
                    # and executable in the lane's checked-out scripts/ directory.
                    #
                    # ONE exception to "remove the worktree": on a lane-lock
                    # refusal (rc 77) the removal would race the live lock
                    # holder, and is unnecessary anyway because seed refused
                    # BEFORE touching the lane.  Retaining it leaves the lane in
                    # EXACTLY the state the recycle and reset-in-place abort
                    # routes already leave (both pass remove_worktree=False), so
                    # the next acquire takes the reset-in-place path.  Every
                    # other rc keeps today's teardown unchanged.
                    _seed_unavail = _seed_rc_to_unavailable(seed_rc)
                    _seed_contended = (
                        _seed_unavail is WarmLaneUnavailable.LANE_LOCK_CONTENDED
                    )
                    if seed_rc == 127:
                        logger.warning(
                            'acquire_warm_lane: seed script absent for lane %s '
                            '(rc=127) — check seed-warm-lane.sh deployment; '
                            'EVERY task on this host will fault while pool is '
                            'enabled and the script is missing',
                            lane,
                        )
                    elif _seed_contended:
                        logger.warning(
                            'acquire_warm_lane: seed refused for lane %s '
                            '(rc=%d, lane-lock contention) — RETAINING the '
                            'worktree and releasing the lane; removing it '
                            'would race the live holder of the lane lock',
                            lane, seed_rc,
                        )
                    else:
                        logger.warning(
                            'acquire_warm_lane: seed failed (rc=%d) for %s; '
                            'removing worktree',
                            seed_rc, lane,
                        )
                    # _abort_lane_acquisition (task 2199) now absorbs the
                    # former Task-2112/angle-A-2 degenerate-branch-delete
                    # logic that used to live here inline: `git worktree add
                    # -b full_branch <lane> start_ref` (above) already
                    # created full_branch — often at a foreign 'Merge
                    # task/<other> into main' commit — and merely removing
                    # the worktree would leave that zero-commit branch ref
                    # parked. The primitive gates deletion on
                    # warm_lane_ref_is_degenerate (passed `branch_name`, the
                    # BARE task id — e.g. '321', NOT the prefixed
                    # 'task/321' — exactly as before) then
                    # _delete_branch_if_on_main, so a commit-bearing branch
                    # is never destroyed.
                    await self._abort_lane_acquisition(
                        lane, branch_name, remove_worktree=not _seed_contended,
                    )
                    return _seed_unavail
                route = AcquireRoute.CREATE_ONCE_FRESH
            else:
                # ── Already-registered lane — check on-disk backstop first ─
                # If the lane's .task-meta/<name>/metadata.json still names THIS
                # task (e.g. after a process restart that cleared the in-memory
                # _assignments map), treat it as a REUSE: restore the assignment
                # and route to _reuse_warm_lane so the meta root + WIP are
                # preserved. metadata.json is written on every dispatch, so a
                # same-lane re-dispatch whose architect never wrote a plan
                # reaches DISK_BACKSTOP_REUSE too. Identity guard: if
                # expected_title is set and the stored title does not match,
                # treat as fresh (recycled-id guard).
                disk_reuse = False
                lane_task_id = TaskArtifacts.read_lane_task_id(
                    TaskArtifacts.meta_root_for(self.worktree_base, lane.name),
                )
                try:
                    if lane_task_id == branch_name:
                        _disk_ident_ok = (
                            expected_title is None
                            or identities_match(
                                read_worktree_title(lane), expected_title,
                            )
                        )
                        if _disk_ident_ok:
                            # Thread title/branch so the pool's durable
                            # write-through (task 2986, single writer) keeps the
                            # record's task_id/title/branch on this path.
                            self.warm_lane_pool.note_assignment(
                                branch_name, lane,
                                title=expected_title, branch=full_branch,
                            )
                            disk_reuse = True
                        else:
                            logger.warning(
                                'acquire_warm_lane: disk backstop identity '
                                'MISMATCH for %s — expected %r; fresh reset',
                                lane, expected_title,
                            )
                except Exception:
                    # Fail safe toward the fresh reset path if the title read
                    # or the assignment write-through raises.
                    pass

                if disk_reuse:
                    route = AcquireRoute.DISK_BACKSTOP_REUSE
                    info = await self._reuse_warm_lane(lane, full_branch, stack_on=stack_on)
                    self._note_assigned_via_route(
                        info.path, route, branch_name, expected_title, full_branch,
                    )
                    return info

                # ── γ reattach guard (reset-in-place site) ───────────────────
                # If the orphaned task/<id> branch still carries commits beyond
                # main, reattach to it (checkout -f <branch>, no -B) rather than
                # destroying those commits with a reset.  Route through
                # _reuse_warm_lane (commit-WIP → rebase_onto_main → re-provision)
                # — the same tail as the disk-backstop reuse path above.
                #
                # _orphan_has_commits wraps the rev-parse --verify existence gate
                # + _branch_has_commits_beyond_main (fail-safe True on git error),
                # ensuring brand-new task ids (no branch yet) reach the byte-
                # identical reset-in-place path below, not an erroneous reattach.
                if await self._orphan_has_commits(full_branch):
                    logger.info(
                        'acquire_warm_lane: reattach (reset-in-place site) — '
                        'lane %s has orphan %s with commits; reattaching',
                        lane, full_branch,
                    )
                    route = AcquireRoute.RESET_IN_PLACE_REATTACH
                    _co_rc, _, _co_err = await _run(
                        ['git', 'checkout', '-f', full_branch], cwd=lane,
                    )
                    if _co_rc != 0:
                        # Cannot re-attach (e.g. branch is checked out in another
                        # live worktree after a process restart).  Raise rather than
                        # proceeding: _reuse_warm_lane would commit WIP onto the
                        # wrong (previous-occupant) branch and corrupt state.
                        # Mirrors the create-once site (~1809-1826) and
                        # _cleanup_leftover_branch's raise-not-destroy contract
                        # (inv.10 fail-safe-retain).
                        # acquire_warm_lane's top-level except Exception converts
                        # this to WarmLaneUnavailable.FAULT (lane released, caller
                        # escalates blocked+L1) while leaving full_branch intact.
                        raise RuntimeError(
                            f'acquire_warm_lane: refusing to reuse lane {lane} '
                            f'— orphan {full_branch!r} carries commits beyond '
                            f'{self.config.main_branch} but lane checkout failed '
                            f'(git checkout -f rc={_co_rc}: {_co_err.strip()!r}). '
                            f'Proceeding would commit WIP onto the wrong branch '
                            f'and corrupt state. The branch is left intact. '
                            f'Inspect the branch and, once wanted work is preserved, '
                            f'remove the other worktree and retry.'
                        )
                    # See orchestrator/src/orchestrator/lane_task_dir.py::evict_previous_occupant.
                    await evict_previous_occupant(
                        lane / '.task', keep_task_id=branch_name,
                        archive_root=archive_root_for(self.transcript_archive, self.project_root),
                    )
                    # The sibling .task-meta/<name> (W11 ε1) belongs to the same
                    # previous occupant but, unlike .task/, lives OUTSIDE the
                    # worktree — checkout -f cannot touch it, so it must be
                    # cleared explicitly too (same rationale as immediately
                    # above; reviewer_comprehensive robustness/data-integrity
                    # blocker at workflow.py:1736).
                    await self._clear_foreign_meta_root(lane)
                    info = await self._reuse_warm_lane(lane, full_branch, stack_on=stack_on)
                    self._note_assigned_via_route(
                        info.path, route, branch_name, expected_title, full_branch,
                    )
                    return info

                # ── Fresh reset-in-place (new task on a recycled FREE lane) ─
                # R4: one-shot in-process retry on a transient _reset_warm_lane
                # exception (task 1932; relates-to 1859 / 1931).
                recycle_result = await self._reset_and_seed_recycled_lane(
                    lane, full_branch, start_ref,
                )
                if recycle_result is not None:
                    return recycle_result
                route = AcquireRoute.RECYCLE

            # ── Reseed-consistency post-condition (task 2854) ──────────────
            # The two FRESH-reseed routes (RECYCLE / CREATE_ONCE_FRESH) reset
            # or create full_branch at start_ref and are the ONLY routes that
            # reach this shared tail; unlike every REUSE/REATTACH/DISK_BACKSTOP
            # route (which returns early through _reuse_warm_lane and is already
            # protected by the rebase-collapse BranchResetError guard that
            # caught the incident downstream), they have NO post-condition
            # check today. Verify the reseed actually landed clean — HEAD on
            # full_branch, zero commits beyond start_ref — BEFORE handing the
            # lane out for dispatch. A lane still serving a PRIOR occupant's
            # tree (reify incident 2026-07-20: _lane-12 acquired for task 5279
            # while task/5279 sat at task 5264's commits) is faulted here and
            # requeued onto a DIFFERENT lane rather than dispatched onto stale
            # content — closing the gap "before it hits a case the [collapse]
            # guard misses". _reseed_verified_clean is fail-closed, so an
            # unprovable-clean lane is treated as contaminated
            # (loud-over-silent-degradation); never returning a WorktreeInfo
            # here guarantees the lane is left FREE, never ASSIGNED.
            if route in (
                AcquireRoute.RECYCLE, AcquireRoute.CREATE_ONCE_FRESH,
            ) and not await self._reseed_verified_clean(lane, full_branch, start_ref):
                _, offending_head, _ = await _run(
                    ['git', 'rev-parse', 'HEAD'], cwd=lane,
                )
                logger.warning(
                    'acquire_warm_lane: reseed contamination detected — lane %s '
                    'branch %s HEAD %s carries retained prior-occupant commits '
                    'beyond base %s (data-integrity / reseed-consistency defect, '
                    'task 2854); faulting to re-acquire a different lane',
                    lane, full_branch, offending_head.strip() or '?',
                    start_ref[:12] if start_ref else '?',
                )
                await self._abort_lane_acquisition(
                    lane, branch_name, remove_worktree=False,
                )
                return WarmLaneUnavailable.RESEED_CONTAMINATED

            # ── Shared tail: base, debug-port ──────────────────────────────
            _, mb_out, _ = await _run(
                ['git', 'merge-base', start_ref, 'HEAD'],
                cwd=lane,
            )
            _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
            base_commit = mb_out.strip() or head_sha.strip()

            port = await self._provision_reify_debug_port(lane)
            logger.info(
                'acquire_warm_lane: acquired %s on branch %s (base=%s, port=%s)',
                lane, full_branch, base_commit[:8] if base_commit else '?', port,
            )
            self._note_assigned_via_route(
                lane, route, branch_name, expected_title, full_branch,
            )
            return WorktreeInfo(path=lane, base_commit=base_commit, reify_debug_port=port)

        except (BranchResetError, branch_stack.RestackFailed):
            # A RestackFailed keeps its type the same way, so a re-stack
            # conflict requeues and a stopped re-stack blocks, on the
            # retained lane (task 10473).
            #
            # task 2403 (reviewer_comprehensive error_handling finding): a
            # BranchResetError raised by _reuse_warm_lane's guarded rebase
            # (rebase_preserving_task_commits, reached via the disk-backstop
            # reuse route @3975 or the orphan-reattach reuse route @4039)
            # must escape to _drive's targeted branch_reset escalation
            # (workflow.py's isinstance(e, BranchResetError) branch) — NOT
            # be flattened by the broad `except Exception` below into
            # WarmLaneUnavailable.FAULT, which create_worktree maps to a
            # generic RuntimeError that branch_reset routing can never
            # match, mislabeling a wipe as an ordinary warm-lane fault.
            # The guard already attempted (best-effort; see
            # BranchResetError.restore_ok — a failed restore is called out
            # explicitly in str(e), not silently assumed safe) to restore
            # the pre-rebase HEAD before raising, so this is a lost-
            # escalation-SIGNAL fix, not a data-loss fix. Deliberately do
            # NOT call _abort_lane_acquisition here — that would
            # release/reset the lane and discard whatever the guard's
            # restore left in place; fail-safe-retain the (possibly
            # restored) work on the ASSIGNED lane for human recovery,
            # mirroring the raise-not-destroy contract of the
            # orphan-checkout RuntimeError guards above (~4013). Scoped to
            # BranchResetError only — every other exception (seed/
            # worktree-add failure, absent seed script, a WorktreeConflict-
            # Error from commit(), etc.) still flows through the broad
            # handler below unchanged.
            raise
        except Exception:
            logger.warning(
                'acquire_warm_lane: unexpected error for %s; releasing', lane, exc_info=True,
            )
            await self._abort_lane_acquisition(lane, branch_name, remove_worktree=False)
            return WarmLaneUnavailable.FAULT

    def _note_assigned_via_route(
        self, lane: Path, route: AcquireRoute, task_id: str, title: str | None, branch: str,
    ) -> None:
        """Route-classification INFO log for :meth:`_acquire_warm_lane_impl`.

        The durable ASSIGNED record is now written by the :class:`WarmLanePool`
        SINGLE writer (task 2986, PRD warm-lane-exhaustion-hardening W2b I2) at
        the moment the in-memory state flips — ``acquire_for`` (fresh alloc),
        ``reclaim_victim`` (steal) and ``note_assignment`` (disk-backstop) each
        thread ``task_id``/``title``/``branch`` into the pool's durable
        write-through. This method NO LONGER writes or normalizes the durable
        record; it retains ONLY the route-classification INFO log line (PRD W11
        eta Mechanism 3 observability), naming which acquire route the lane took
        and the route's canonical durable edge (read from
        ``ACQUIRE_ROUTE_TRANSITIONS[route]``, keeping the route table
        load-bearing for observability).

        ``task_id``/``title``/``branch`` are retained on the signature (the 5
        call sites pass them) to keep the log line and future observability
        self-describing; they no longer drive any durable write.

        Best-effort / never-raise (mirrors :meth:`mark_pool_storage_present`):
        any exception is logged and swallowed so a logging hiccup never
        regresses ``acquire_warm_lane`` itself.
        """
        try:
            src, dst = ACQUIRE_ROUTE_TRANSITIONS[route]
            logger.info(
                'acquire_warm_lane: route=%s edge=%s->%s lane=%s task=%s',
                route.value,
                src.value if src is not None else 'none',
                dst.value, lane, task_id,
            )
        except Exception:
            logger.warning(
                '_note_assigned_via_route: route-classification log failed for '
                'lane %s (task %s, route %s)',
                lane, task_id, getattr(route, 'value', route), exc_info=True,
            )

    async def _reuse_warm_lane(
        self, lane_dir: Path, full_branch: str, *,
        keep_stack: bool = False, stack_on: StackTarget | None = None,
    ) -> 'WorktreeInfo':
        """Resume a requeued task's existing branch in the worktree *lane_dir*.

        Serves every resume of a surviving branch, warm lane or cold:
        :meth:`acquire_warm_lane`'s reuse and reattach routes and
        :meth:`_reattach_cold_worktree`.  Mirrors :meth:`create_worktree`'s
        cold-requeue reuse block:
        1. Attach the lane onto *full_branch* without moving the branch
           backward or sideways — :meth:`_attach_lane_to_branch` — then
           restore the entry tip and raise :class:`BranchResetError` if the
           attach lost it (:meth:`_restore_if_attach_dropped_commits`).  The
           rebase guard in step 3 measures from after the attach.
        2. Commit any uncommitted WIP onto the branch so it is preserved
           across the rebase.
        3. Un-stack, then rebase onto main (best-effort; log failure and
           continue on old base) — :meth:`_rebase_requeued_onto_main`.
        4. Recompute ``base_commit`` as ``merge-base main HEAD``.
        5. Arm the stash-guard hooks: no ``--fresh-checkout`` seed ran on
           this path to arm them (:func:`arm_worktree_hooks`).
        6. Re-provision the debug port (inv.7).

        *keep_stack* skips step 3's un-stack, for a train successor.  Only
        the cold reattach can pass it: :meth:`acquire_warm_lane` never serves
        a train successor.  *stack_on* replaces step 3 with the re-stack of
        the branch's own delta onto it (:meth:`_restack_reused_branch`, which
        raises when that stops), and step 4's base is then its commit.

        ``.task/plan.json`` is NOT committed by ``commit()`` (task metadata
        lives outside the worktree for the orchestrator hot path; any
        leftover ``.task/`` is covered by this repo's root ``.gitignore``
        ``.task/`` entry) and survives the rebase intact because git rebase
        only touches tracked files.

        Returns:
            WorktreeInfo for the reused lane.  Never raises — exceptions
            propagate to the caller's try/except-release wrapper.
        """
        # 1. Attach the lane, which release_warm_lane may have detached or a
        #    foreign checkout may have left elsewhere, BEFORE the WIP commit
        #    (so a foreign branch never receives it, task 10991) and before
        #    the un-stack and the rebase (task-1923 residual), so both move
        #    refs/heads/<full_branch> itself and the un-stack finds the lane
        #    as the worktree holding the branch.  A failed rebind leaves the
        #    lane detached, holding no branch, so step 3 leaves the branch on
        #    its old base; a refused foreign check-out raises.  The attach is
        #    guarded here, before the un-stack drops base commits by design;
        #    the rebase guard in step 3 measures from after it.
        entry_tip = await branch_tip(_run, lane_dir, full_branch)
        await self._attach_lane_to_branch(lane_dir, full_branch)
        await self._restore_if_attach_dropped_commits(lane_dir, full_branch, entry_tip)

        # 2. Commit WIP (returns None if nothing to commit — that's fine)
        await self.commit(lane_dir, 'chore: save WIP before requeue rebase')

        # 3. Un-stack, then rebase onto main (best-effort; failure leaves the
        #    branch on its old base), or re-stack onto *stack_on*.  A
        #    BranchResetError (task 2403) or RestackFailed propagates to the
        #    caller's try/except-release wrapper and on to _drive()'s
        #    exception handler.
        if stack_on is not None:
            await self._restack_reused_branch(lane_dir, full_branch, stack_on)
            base_commit = stack_on.commit
        else:
            rebased = await self._rebase_requeued_onto_main(
                lane_dir, full_branch, keep_stack=keep_stack,
            )
            if not rebased:
                logger.info(
                    '_reuse_warm_lane: %s not rebased onto main; continuing on old base',
                    lane_dir,
                )

            # 4. Recompute base: merge-base between main_branch and HEAD
            _, mb_out, _ = await _run(
                ['git', 'merge-base', self.config.main_branch, 'HEAD'],
                cwd=lane_dir,
            )
            _, head_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane_dir)
            base_commit = mb_out.strip() or head_sha.strip()

        # 5. Arm the stash-guard hooks (no --fresh-checkout seed ran here)
        await arm_worktree_hooks(lane_dir)

        # 6. Re-provision debug port (inv.7)
        port = await self._provision_reify_debug_port(lane_dir)

        logger.info(
            '_reuse_warm_lane: reused %s on branch %s (base=%s, port=%s)',
            lane_dir, full_branch, base_commit[:8] if base_commit else '?', port,
        )
        return WorktreeInfo(path=lane_dir, base_commit=base_commit, reify_debug_port=port)

    async def _attach_lane_to_branch(self, lane_dir: Path, full_branch: str) -> None:
        """Put *lane_dir* on *full_branch* without moving it backward or sideways.

        A HEAD on the branch, or at or past its tip, is rebound in place by
        :meth:`rebind_branch_to_head`, best-effort as before.  Any other HEAD
        is a foreign commit: the branch is checked out over it unmoved, or
        ``RuntimeError`` is raised when that would discard tracked changes
        (``orchestrator/src/orchestrator/lane_attach.py::check_out_branch_over_foreign_head``).
        HEAD is classified once, and the rebind acts on that classification.
        """
        relation = await head_relation(_run, lane_dir, full_branch)
        if relation is HeadRelation.FOREIGN:
            await check_out_branch_over_foreign_head(_run, lane_dir, full_branch)
            return
        await self.rebind_branch_to_head(lane_dir, full_branch, relation=relation)

    async def _restore_if_attach_dropped_commits(
        self, lane_dir: Path, full_branch: str, entry_tip: str | None,
    ) -> None:
        """Restore *entry_tip* and raise if the attach left HEAD without it.

        The task-2403 rebase guard measures from its own entry, after the
        attach, so it cannot see commits the attach itself dropped (reify
        task/10089, task 10991).  Containment of the branch's entry tip in
        HEAD spans exactly the attach.  An unreadable answer counts as
        dropped, failing toward restore as 2403 does for an unmeasurable
        count.  The WIP commit runs after this, so the restore must keep
        uncommitted work and move only *full_branch*
        (``orchestrator/src/orchestrator/lane_attach.py::restore_branch_tip``).
        """
        if entry_tip is None:
            return
        _, head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane_dir)
        if head.strip() and await self.is_ancestor(entry_tip, head.strip()):
            return
        rc, count, _ = await _run(
            ['git', 'rev-list', '--count', f'{self.config.main_branch}..{entry_tip}'],
            cwd=lane_dir,
        )
        n_carried = int(count.strip()) if rc == 0 and count.strip().isdigit() else 0
        restored = await restore_branch_tip(_run, lane_dir, full_branch, entry_tip)
        raise BranchResetError(
            lane_dir, None, entry_tip, n_carried,
            restore_ok=restored, step=GuardedStep.RESUME_ATTACH,
        )

    async def _rebase_requeued_onto_main(
        self, worktree: Path, full_branch: str, *, keep_stack: bool,
    ) -> bool:
        """Rebase a requeued branch onto main from its own delta.

        A branch stacked on a base that never landed
        (``orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger``)
        is un-stacked first.  When the un-stack stops, the branch stays on its
        old base and keeps its record: a plain rebase would replay the base's
        commits under its own and hand them to the agent and the reviewer
        (task 6219).  *keep_stack* skips the un-stack, for a train successor
        stacked on its predecessor on purpose.  Returns whether the branch
        now sits on main.
        """
        if keep_stack:
            return await self.rebase_preserving_task_commits(worktree)
        held_back = await self._unstack_for_requeue(worktree, full_branch)
        if held_back:
            logger.warning(
                '_rebase_requeued_onto_main: %s stays on its old base: %s',
                full_branch, held_back,
            )
            return False
        return await self.rebase_preserving_task_commits(worktree)

    async def _unstack_for_requeue(self, worktree: Path, full_branch: str) -> str:
        """Un-stack the requeued *full_branch* from an unlanded base, in
        *worktree*: rewrites the branch and drops its stack-base record.

        Returns why the branch must stay on its old base, or '' once it
        carries no unlanded stack base.  The un-stack works from the one
        record :meth:`_reused_branch_record` read.
        """
        record = await self._reused_branch_record(worktree, full_branch)
        if isinstance(record, str):
            return record
        unstack = await self._unstack_from(full_branch, record.base)
        return unstack.merge_block_reason() if unstack.stops_merge else ''

    async def _reused_branch_record(
        self, worktree: Path, full_branch: str,
    ) -> StackBaseRead | str:
        """The readable stack-base record of the reused *full_branch*, or why
        it must not be moved from *worktree*.  Reads only.

        A reused branch is moved only from the worktree that holds it, and
        only from a readable record: one that cannot be read may hide a stack.
        """
        holder = await self._worktree_holding_branch(full_branch)
        if holder is None or holder.resolve() != worktree.resolve():
            return f'{full_branch} is held by {holder}, not by {worktree}'
        record = await self.stack_base_read(full_branch)
        if record.state is StackRecordState.UNREADABLE:
            return f'its stack-base record is unreadable: {record.detail}'
        return record

    async def _restack_reused_branch(
        self, worktree: Path, full_branch: str, target: StackTarget,
    ) -> None:
        """Re-stack the reused *full_branch*'s own delta onto *target* in
        *worktree*, in place of a rebase onto main.  Its own commits are cut
        by the merge queue's rule (:meth:`own_delta_cut`'s foreign-commit
        cut).  Raises ``branch_stack.restack_failure`` of any outcome but
        RESTACKED."""
        result = await self._restack_in(worktree, full_branch, target)
        if result.outcome is not RestackOutcome.RESTACKED:
            raise branch_stack.restack_failure(result)
        logger.info(
            '_restack_reused_branch: %s re-stacked onto %s of %s (tip %s -> %s)',
            full_branch, target.commit, target.branch, result.old_tip, result.new_tip,
        )

    async def _restack_in(
        self, worktree: Path, full_branch: str, target: StackTarget,
    ) -> RestackResult:
        """The re-stack's verdict, from ONE ledger read: the cut and the
        replay both use it, so a read that fails in between cannot turn
        "cannot read" into "no record" and replay main..HEAD instead."""
        stopped = branch_stack.RestackVerdict(full_branch, worktree, target.commit)
        old_tip = await self.resolve_branch_sha(full_branch)
        record = await self._reused_branch_record(worktree, full_branch)
        if isinstance(record, str):
            return stopped.refused(old_tip, None, record)
        main_sha = await self.get_main_sha()
        if not main_sha:
            return stopped.refused(
                old_tip, record.base, f'{self.config.main_branch} does not resolve',
            )
        try:
            cut = None if record.base is None else await self._foreign_cut(
                full_branch, record.base, main_sha,
            )
        except branch_stack.StackInspectionError as exc:
            return stopped.refused(
                old_tip, record.base, f'its own commits cannot be told apart: {exc}',
            )
        return await branch_stack.restack_own_delta(
            _run, worktree, ledger=self._stack_ledger(), branch=full_branch,
            onto=target.commit, record=record, upstream=cut or main_sha,
        )

    async def rebind_branch_to_head(
        self, worktree: Path, full_branch: str, *, relation: HeadRelation | None = None,
    ) -> bool:
        """Rebind *full_branch* to *worktree*'s HEAD, only forward or in place.

        Acts only when HEAD is already on *full_branch*, or detached at its tip
        or a descendant of it, or *full_branch* does not exist yet
        (``orchestrator/src/orchestrator/lane_attach.py::head_relation``).
        Then it runs ``git checkout -B <full_branch>`` with no start point,
        which moves the ref to HEAD and attaches the lane, keeping the working
        tree.  Any other HEAD is refused with a WARNING and False, because
        adopting it resets the branch to a commit that is not its own: reify
        task/10089 lost its work that way (task 10991).  *relation* is HEAD's
        classification when the caller has just made it; it is probed here
        otherwise.

        **Best-effort / never-raise** (task-1923 live-requeue residual fix):
        ``git checkout -B`` bypasses git's linked-worktree single-checkout
        guard: if *full_branch* is currently checked out in another live
        worktree, the command still succeeds (rc=0), force-resets the ref to
        the current HEAD, and leaves both worktrees tracking the same branch —
        a duplicate-dispatch hazard, NOT a safe fail-safe.  A non-zero rc
        (e.g. an invalid branch name) is logged at WARNING and answered False.
        It never converts a reuse into a FAULT.

        Returns:
            True when the branch was rebound; False when refused or git failed.
        """
        if relation is None:
            relation = await head_relation(_run, worktree, full_branch)
        if relation is HeadRelation.FOREIGN:
            logger.warning(
                'rebind_branch_to_head: refusing to rebind %s (tip %s) to HEAD '
                '%s of %s: HEAD is neither on the branch nor at or past its tip',
                full_branch, await branch_tip(_run, worktree, full_branch),
                await describe_head(_run, worktree), worktree,
            )
            return False
        rc, _, err = await _run(
            ['git', 'checkout', '-B', full_branch],
            cwd=worktree,
        )
        if rc != 0:
            logger.warning(
                'rebind_branch_to_head: checkout -B %s failed for %s (rc=%d): %s',
                full_branch, worktree, rc, err.strip(),
            )
            return False
        logger.debug(
            'rebind_branch_to_head: rebound %s to HEAD of %s', full_branch, worktree,
        )
        return True

    async def clean_retaining_build_artifacts(
        self, worktree: Path, *, caller: str,
    ) -> tuple[bool, str]:
        """:meth:`_clean_lane_retaining_artifacts` for task_verify_lane.py's task-verify lanes."""
        return await self._clean_lane_retaining_artifacts(worktree, caller=caller)

    async def _clean_lane_retaining_artifacts(
        self, cwd: Path, *, caller: str = 'git_ops', also_retain: tuple[str, ...] = (),
    ) -> tuple[bool, str]:
        """Run a single ``git clean -xfd`` preserving artifact dirs and reseed-trash siblings.

        Builds one invocation excluding ALL configured artifact dirs (via
        ``self.config.reap_build_artifact_dirs``) and their
        ``<dir>.reseed-trash.*`` siblings — single-pass so >1 artifact dir all
        survive (per-dir-loop step-19 regression) — plus the caller's own
        *also_retain* exclude patterns.  A benign ENOENT race (R3:
        concurrent detached ``rm -rf`` already removed the path before git clean
        reached it) is treated as success and logged at WARNING level.

        This is the single-source implementation shared by :meth:`_reset_warm_lane`,
        :meth:`acquire_spec_lane`, and :meth:`reset_persistent_merge_worktree`.
        Each call site only differs in how it handles the ``(False, err)`` case
        (raise vs. cold fallback).

        Returns:
            ``(True, '')`` if git clean exited 0.
            ``(True, err)`` if the failure was a benign ENOENT race (logged at WARNING).
            ``(False, err)`` on a genuine clean failure.
        """
        clean_cmd = [
            'git', 'clean', '-xfd',
            *(arg for pattern in also_retain for arg in ('-e', pattern)),
        ]
        for artifact_dir in self.config.reap_build_artifact_dirs:
            clean_cmd += ['-e', artifact_dir, '-e', f'{artifact_dir}.reseed-trash.*']
        rc, _, err = await _run(clean_cmd, cwd=cwd)
        if rc == 0:
            return True, ''
        if _git_clean_failure_is_benign(err):
            logger.warning(
                '%s: git clean exited %d for %s but only benign ENOENT '
                '"failed to remove" warnings detected (concurrent deleter raced '
                'the clean walk; working tree left clean); treating as success: %s',
                caller, rc, cwd, err,
            )
            return True, err
        return False, err

    async def _clear_foreign_meta_root(self, lane: Path) -> None:
        """Remove the sibling ``.task-meta/<name>`` dir for *lane* (W11 ε1).

        ``.task-meta/<name>`` lives OUTSIDE the worktree, so none of
        ``checkout -f -B``, ``git clean``, ``checkout -f``, or the create-once
        worktree rebuild (self-heal ``rmtree`` + ``git worktree add``) touch
        it — a DIFFERENT-task acquisition (RECYCLE / RESET_IN_PLACE_REATTACH /
        CREATE_ONCE_FRESH / CREATE_ONCE_REATTACH) would otherwise hand the
        incoming task the PRIOR occupant's
        plan.json/metadata.json/blocking_dependency.json. Mirrors the
        already-landed interactive-reap cleanup (``reap_interactive_worktrees``).
        Best-effort (``ignore_errors=True``); never raises. Must NOT be called
        on same-task reuse routes (REUSE / DISK_BACKSTOP_REUSE) — those
        legitimately preserve the lane's own artifacts.
        """
        await remove_tree(
            TaskArtifacts.meta_root_for(self.worktree_base, lane.name), ignore_errors=True,
        )
        logger.debug(
            '_clear_foreign_meta_root: cleared .task-meta/%s for a different-task '
            'acquisition',
            lane.name,
        )

    async def _relocate_foreign_meta_root(self, lane: Path, dest: Path) -> None:
        """Move the sibling ``.task-meta/<lane.name>`` dir alongside *dest*.

        Used by the two "nothing is destroyed" quarantine guards —
        ``create_worktree``'s REUSE-path and ``_reattach_cold_worktree``'s
        cold-path ``expected_title`` mismatch checks — where *dest* is the
        :meth:`quarantine_worktree` outcome's ``.dest``
        (``quarantine_base/<branch>-<ts>``). Unlike
        :meth:`_clear_foreign_meta_root` (used by the warm-lane
        DIFFERENT-task ACQUISITION routes, where the sidecar is genuinely
        superseded by the new occupant's own artifacts), a quarantine must
        not destroy anything: the sidecar
        (plan.json/metadata.json/blocking_dependency.json/…) is the only
        record tying the quarantined branch back to its original task, so
        an operator inspecting ``quarantine_base/<branch>-<ts>`` later must
        still be able to tell what task it was.

        Moves ``TaskArtifacts.meta_root_for(self.worktree_base, lane.name)``
        to ``TaskArtifacts.meta_root_for(self.quarantine_base, dest.name)``.
        Best-effort and never raises: a no-op if the source root does not
        exist, and falls back to :meth:`_clear_foreign_meta_root` (delete)
        if the move itself fails, so a quarantine-time fault here can never
        strand the caller.
        """
        src = TaskArtifacts.meta_root_for(self.worktree_base, lane.name)
        if not src.exists():
            return
        dst = TaskArtifacts.meta_root_for(self.quarantine_base, dest.name)
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            logger.debug(
                '_relocate_foreign_meta_root: relocated .task-meta/%s -> %s',
                lane.name, dst,
            )
        except Exception as e:
            logger.warning(
                '_relocate_foreign_meta_root: failed to relocate %s -> %s '
                '(%s) — falling back to clearing it in place',
                src, dst, e,
            )
            await self._clear_foreign_meta_root(lane)

    async def _reset_warm_lane(
        self, lane_dir: Path, full_branch: str, target_commit: str,
    ) -> None:
        """Reset an already-registered lane to *target_commit* on *full_branch*.

        Implements reset-determinism (inv.1) + warmth retention:
        ``git checkout -B <full_branch> <target_commit>`` establishes the new
        task branch and updates the tracked tree; then a SINGLE
        ``git clean -xfd -e <dir>`` (one -e per reap_build_artifact_dirs)
        removes stray untracked files while retaining all artifact dirs —
        mirroring reset_persistent_merge_worktree's single-pass clean so
        >1 artifact dir all survive (per-dir-loop bug from κ, step-19).

        Only ever reached for a DIFFERENT-task acquisition (RECYCLE) — same-
        task reuse routes through ``_reuse_warm_lane`` instead — so once the
        in-worktree reset succeeds, the sibling ``.task-meta/<name>`` (which
        the reset above cannot touch) is cleared too (W11 ε1).

        The previous occupant's ``.task/`` is evicted, transcripts archived
        first, by orchestrator/src/orchestrator/lane_task_dir.py::evict_previous_occupant,
        and the clean then skips ``.task/``: the eviction owns it, and a
        transcript the archive refused is held there for the next boot's
        orchestrator/src/orchestrator/harness.py::Harness._sweep_orphaned_transcripts
        rather than deleted unarchived.
        """
        # -f (force) discards local modifications to tracked files before the
        # branch switch — required when the lane is being reused from a prior
        # task that left uncommitted work.  -B creates or resets the branch.
        rc, _, err = await _run(
            ['git', 'checkout', '-f', '-B', full_branch, target_commit],
            cwd=lane_dir,
        )
        if rc != 0:
            raise RuntimeError(
                f'_reset_warm_lane: checkout -f -B {full_branch} {target_commit} '
                f'failed for {lane_dir}: {err}'
            )
        task_dir = lane_dir / '.task'
        await evict_previous_occupant(
            task_dir, keep_task_id=None,
            archive_root=archive_root_for(self.transcript_archive, self.project_root),
        )
        ok, err = await self._clean_lane_retaining_artifacts(
            lane_dir, caller='_reset_warm_lane', also_retain=(f'/{task_dir.name}/',),
        )
        if not ok:
            raise RuntimeError(
                f'_reset_warm_lane: git clean failed for {lane_dir}: {err}'
            )
        await self._clear_foreign_meta_root(lane_dir)

    async def _reset_and_seed_recycled_lane(
        self,
        lane: Path,
        full_branch: str,
        start_ref: str,
    ) -> 'WarmLaneUnavailable | None':
        """Reset and re-seed a recycled FREE lane with one-shot retry on transient faults.

        R4 defense-in-depth (task 1932; relates-to 1859, 1931).

        R3/1931 already absorbs the one KNOWN transient (benign-ENOENT git-clean
        race vs reify's reseed-trash rm) INSIDE ``_reset_warm_lane``, returning
        success so it never raises.  R4 is the DURABLE SAFETY NET for any OTHER
        failure that still makes ``_reset_warm_lane`` RAISE — e.g. the
        ``checkout -f -B`` failure in ``_reset_warm_lane``, or a
        genuine/empty-stderr git-clean failure in ``_reset_warm_lane``.
        A single immediate retry self-heals transient
        lane-disk-state races; a genuine fault recurs on retry and still
        surfaces as FAULT (preserving 1859's no-silent-degrade contract).

        Only exceptions from ``_reset_warm_lane`` are retried.  Seed rc-failures
        (rc=127/75/other) are genuine/disk discriminants and are never retried
        (``_seed_warm_lane`` never raises; its rc sentinels are already
        discriminated below).

        Its caller, :meth:`_route_acquired_lane`, holds ``<lane>.lock``.

        Returns:
            ``None``
                Reset+seed succeeded; caller falls through to the shared tail.
            ``WarmLaneUnavailable.FAULT`` / ``.DISK_PRESSURE``
                Seed rc-failure or persistent reset fault; lane already released;
                caller must return the sentinel without touching the lane further.
        """
        # Called only after the pool handed us a lane, so it cannot be None.
        assert self.warm_lane_pool is not None
        # One-shot retry on _reset_warm_lane exception.
        # attempt == 1: first try; attempt == 2: retry (scrub target/ first).
        for attempt in (1, 2):
            try:
                await self._reset_warm_lane(lane, full_branch, start_ref)
                break  # reset succeeded — proceed to seed below
            except Exception:
                if attempt == 1:
                    logger.warning(
                        '_reset_and_seed_recycled_lane: transient reset fault '
                        'for %s; scrubbing target/ and retrying reset once (R4)',
                        lane, exc_info=True,
                    )
                    # Pre-retry scrub: defensively remove any partial target/
                    # state that may have contributed to the transient fault.
                    # _reset_warm_lane's checkout -f -B + git clean do not
                    # require target/ to be absent, but this best-effort removal
                    # eliminates stale disk state before the retry, maximising
                    # the chance the retry self-heals.  The unconditional scrub
                    # at the seed site below is redundant on this path but
                    # intentional — it normalises lane state regardless of which
                    # attempt succeeded.
                    await remove_tree(lane / 'target', ignore_errors=True)
                    continue  # retry
                # attempt == 2: fault persisted — genuine fault, escalate per 1859
                logger.warning(
                    '_reset_and_seed_recycled_lane: reset fault persisted after '
                    'retry for %s -> FAULT (escalate per 1859)',
                    lane, exc_info=True,
                )
                # _abort_lane_acquisition (task 2199) — detaches HEAD first
                # so a branch left checked out by a partially-applied
                # _reset_warm_lane doesn't leak a collision for the next
                # acquire (task 2062 mid-run leak).
                await self._abort_lane_acquisition(
                    lane, full_branch[len(self.config.branch_prefix):],
                    remove_worktree=False,
                )
                return WarmLaneUnavailable.FAULT

        # Reset succeeded (attempt 1 or 2).  Run the thin re-seed unchanged.
        # β: rm target/ before seeding (no retained bloat).
        await remove_tree(lane / 'target', ignore_errors=True)
        rc = await self._seed_warm_lane(
            lane, '--fresh-checkout', lane_lock=SeedLaneLock.HELD_BY_CALLER,
        )
        if rc != 0:
            if rc == 127:
                logger.warning(
                    'acquire_warm_lane: reset-in-place re-seed — seed script '
                    'absent for lane %s (rc=127) — check seed-warm-lane.sh '
                    'deployment; EVERY task on this host will fault while '
                    'pool is enabled and the script is missing',
                    lane,
                )
            else:
                logger.warning(
                    'acquire_warm_lane: recycle re-seed failed (rc=%d) for '
                    '%s; releasing lane',
                    rc, lane,
                )
            # _abort_lane_acquisition (task 2199) — detaches HEAD first so
            # the branch _reset_warm_lane just checked out here doesn't leak
            # a collision for the next acquire (task 2062 mid-run leak).
            await self._abort_lane_acquisition(
                lane, full_branch[len(self.config.branch_prefix):],
                remove_worktree=False,
            )
            return _seed_rc_to_unavailable(rc)

        return None  # success — caller falls through to shared tail

    async def release_warm_lane(self, lane_dir: Path, branch_name: str) -> None:
        """Release a warm lane back to the FREE pool.

        Steps:
        1. ``git -C <lane> checkout --detach`` — detach HEAD so the just-used
           branch is deletable while the lane directory stays in place.
        2. ``git branch -D task/<branch_name>`` — **on-main only**: deleted
           only when the branch carries no commits beyond main (i.e. is at the
           main tip).  When it carries commits, the branch is RETAINED and a
           log line is emitted; the pool release still proceeds.
        3. ``await self.warm_lane_pool.release(lane_dir)`` — flip ASSIGNED→FREE.
        4. **§9.5 η (task 2442)**: when ``self.config.warm_lane_release_thin``
           is True, invoke :meth:`thin_warm_lane` — an eager free-first
           reclaim of the lane's ``target/`` via reify δ's
           ``scripts/thin-warm-lane.sh``, run strictly AFTER the ASSIGNED→FREE
           flip.  The script holds the lane's own flock (T3), and (task 2599)
           :meth:`_seed_warm_lane` now holds that SAME ``<lane_dir>.lock``
           exclusively for its own subprocess duration, so a concurrent
           re-acquire of this just-freed lane genuinely contends and makes
           this call exit 75 (benign skip) — never thinned while ASSIGNED,
           by construction (inv.10) and now actually enforced DF-side rather
           than delegated to an un-honored cross-repo contract.  Only
           ``target/`` is ever removed (T1); invoked WITHOUT ``--reseed`` — the
           next :meth:`acquire_warm_lane` always re-seeds from the current
           base regardless (D10), so net warmth is unchanged and only the
           idle-hold of a divergent ``target/`` is eliminated.  Best-effort /
           never-raise (:meth:`thin_warm_lane` never raises), so a thin
           hiccup can never strand the pool release or the scheduler
           (inv.11: release-thin is not an escalation/fault).  On a live
           process reference the thin is SKIPPED, not deferred: no retry is
           scheduled, and the preserved ``target/`` is reclaimed by the next
           acquire's re-seed (D10) or the next gc pass, whose Pass-1 per-lane
           live-reference gate covers it
           (``orchestrator/scripts/warm-lane/README.md`` "Delta 17").

        Absent the knob (default False), ``target/`` is left in place
        incidentally (CoW-cheap, harmless) — the *next*
        :meth:`acquire_warm_lane` always re-seeds from the current base (D10),
        so a released lane's target/ drift is irrelevant either way.

        Fully best-effort / never-raise (mirrors ``cleanup_merge_worktree``
        contract) so a hiccup cannot strand the scheduler.
        """
        if self.warm_lane_pool is None:
            return

        full_branch = f'{self.config.branch_prefix}{branch_name}'
        try:
            # Detach HEAD so the task branch can be deleted while the lane
            # remains checked out warm (target/ survives).
            rc, _, err = await _run(
                ['git', 'checkout', '--detach'],
                cwd=lane_dir,
            )
            if rc != 0:
                logger.warning(
                    'release_warm_lane: checkout --detach failed for %s: %s', lane_dir, err,
                )
        except Exception:
            logger.warning(
                'release_warm_lane: checkout --detach error for %s', lane_dir, exc_info=True,
            )

        await self._delete_branch_if_on_main(full_branch, context='release_warm_lane')

        # The pool's release() writes the durable RELEASED record (task 2986,
        # single writer): _note_released_durable transitions an ASSIGNED/IN_USE
        # lane -> RELEASED at the moment the in-memory slot flips to FREE, so
        # GitOps no longer issues a separate durable RELEASED write here.
        await self.warm_lane_pool.release(lane_dir)
        logger.info('release_warm_lane: released %s (branch %s)', lane_dir, full_branch)

        # §9.5 η (task 2442): eager free-first release-thin — LAST step, so a
        # thin hiccup can never strand the pool release above (inv.11).
        if self.config.warm_lane_release_thin:
            await self.thin_warm_lane(lane_dir)

    async def detach_lane_checkout(self, lane: Path, bare_id: str) -> bool:
        """Commit WIP then detach *lane*'s HEAD, preserving branch and worktree.

        Used by :meth:`Harness._reconcile_lane_checkouts` to free git's
        single-checkout lock on a stale ``task/<bare_id>`` branch without
        losing uncommitted work: :meth:`commit` snapshots WIP onto the
        currently-checked-out branch first (mirrors the reclaim/
        ``_reuse_warm_lane`` commit-before-mutate contract), THEN ``git
        checkout --detach`` frees the branch for a future ``git worktree
        add`` elsewhere.

        Does NOT remove the worktree (would dangle the pool's registered
        lane path) and does NOT delete the branch — the branch is exactly
        the WIP-recovery handle the next acquire's ``_orphan_has_commits`` →
        reattach → ``_reuse_warm_lane`` path depends on.

        Returns:
            True on success.  False (and logs at ERROR) if ``git checkout
            --detach`` fails, or if the WIP snapshot is refused — an
            unmerged index (:class:`WorktreeConflictError`) or a failed
            ``git commit``, which may leave the WIP staged.  Either way the
            checkout stays attached with its working tree preserved.  On
            False the caller must NOT treat the branch as freed.
        """
        # commit() returns None when the tree is already clean — fine.
        try:
            await self.commit(lane, 'chore: save WIP before lane-checkout reconcile detach')
        except RuntimeError as exc:
            logger.error(
                'detach_lane_checkout: WIP snapshot refused for %s (task %s) '
                '— leaving the checkout attached: %s',
                lane, bare_id, exc,
            )
            return False

        rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=lane)
        if rc != 0:
            logger.error(
                'detach_lane_checkout: checkout --detach failed for %s (task %s): %s',
                lane, bare_id, err,
            )
            return False
        logger.info(
            'detach_lane_checkout: detached %s (task %s) — branch and worktree retained',
            lane, bare_id,
        )
        return True

    async def _abort_lane_acquisition(
        self, lane: Path, bare_id: str, *, remove_worktree: bool,
    ) -> None:
        """Never-raise teardown for any :meth:`acquire_warm_lane` fault exit.

        Task 2199 (task-2062 residual): every fault-exit path in
        ``acquire_warm_lane`` and its recycle/reset helpers routes through
        this single primitive so a partially-acquired lane is always left in
        a consistent state before its pool slot is freed — in particular,
        HEAD must be detached before the lane is released, or a requeue can
        collide with "already used by worktree".

        Never raises. ``self.warm_lane_pool.release(lane)`` is always the
        LAST action, so the slot is never marked FREE while lane git state
        is still being mutated.
        """
        if self.warm_lane_pool is None:
            return

        full_branch = f'{self.config.branch_prefix}{bare_id}'

        # (a) Best-effort WIP snapshot BEFORE any ref movement — mirrors
        # detach_lane_checkout's commit-before-detach contract (never
        # discard uncommitted WIP). Guarded on HEAD actually being on
        # full_branch: a reattach-guard raise (γ, create-once and
        # reset-in-place sites) can leave the lane still checked out on a
        # STALE PREVIOUS OCCUPANT's branch when the reattach itself failed —
        # committing unconditionally would contaminate that foreign branch
        # with WIP that was never its own. Skip (fail toward not touching
        # foreign state) unless HEAD affirmatively resolves to full_branch.
        # Best-effort: the very fault that triggered this abort may itself
        # be a commit() failure (e.g. the _reuse_warm_lane commit()
        # RuntimeError) — never re-raise.
        try:
            _rc_head, _cur_branch, _ = await _run(
                ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
            )
            if _rc_head == 0 and _cur_branch.strip() == full_branch:
                # Gate the commit on real changes existing OUTSIDE target/
                # (review-fix, task 2199). target/ is the reify build/seed
                # output dir and is NOT gitignored inside a lane checkout
                # (the root .gitignore's `.worktrees/` entry does not reach
                # into a lane's own working tree). The create-once and
                # recycle re-seed fault routes reach this step right after a
                # FAILED seed script, which can leave a partially-written
                # target/ behind. There is by definition no genuine user WIP
                # under target/ on those routes, so unconditionally
                # committing here would turn a would-be-degenerate 0-commit
                # ref into a RETAINED, commit-bearing branch full of seed
                # garbage — defeating the degenerate-gated retention below.
                # Fail toward committing (never-discard-WIP) if the status
                # probe itself errors.
                _rc_status, _status_out, _ = await _run(
                    ['git', 'status', '--porcelain', '--', '.', ':!target'],
                    cwd=lane,
                )
                if _rc_status != 0 or _status_out.strip():
                    await self.commit(lane, 'chore: save WIP before lane-acquire abort')
                else:
                    logger.debug(
                        '_abort_lane_acquisition: lane %s has no changes '
                        'outside target/ — skipping WIP commit (avoids '
                        'committing seed residue as a retained garbage '
                        'branch)', lane,
                    )
            else:
                logger.debug(
                    '_abort_lane_acquisition: lane %s HEAD is not on %s '
                    '(got %r) — skipping WIP commit to avoid contaminating '
                    'a foreign branch', lane, full_branch,
                    _cur_branch.strip() if _rc_head == 0 else None,
                )
        except Exception:
            logger.warning(
                '_abort_lane_acquisition: commit error for %s (task %s)',
                lane, bare_id, exc_info=True,
            )

        # (b) Detach HEAD — frees git's single-checkout lock (the task-2062
        # fix: a lane must never be released FREE while task/<bare_id> is
        # still checked out).
        try:
            rc, _, err = await _run(['git', 'checkout', '--detach'], cwd=lane)
            if rc != 0:
                logger.warning(
                    '_abort_lane_acquisition: checkout --detach failed for '
                    '%s (task %s): %s', lane, bare_id, err,
                )
        except Exception:
            logger.warning(
                '_abort_lane_acquisition: checkout --detach error for %s '
                '(task %s)', lane, bare_id, exc_info=True,
            )

        # (c) Degenerate-gated retention — upgrades the task-2112 classifier
        # from create-once-only to every fault route. Both guards are
        # retention-biased (fail-soft False → retain; commit-bearing →
        # retain), so this can never destroy an orphan commit.
        try:
            if await self.warm_lane_ref_is_degenerate(bare_id):
                await self._delete_branch_if_on_main(
                    full_branch, context='acquire_warm_lane abort',
                )
        except Exception:
            logger.warning(
                '_abort_lane_acquisition: degenerate-check/delete error for '
                '%s (task %s)', full_branch, bare_id, exc_info=True,
            )

        if remove_worktree:
            try:
                rc, _, err = await _run(
                    ['git', 'worktree', 'remove', '--force', str(lane)],
                    cwd=self.project_root,
                )
                if rc != 0:
                    logger.warning(
                        '_abort_lane_acquisition: worktree remove --force '
                        'failed for %s (task %s): %s', lane, bare_id, err,
                    )
            except Exception:
                logger.warning(
                    '_abort_lane_acquisition: worktree remove error for %s '
                    '(task %s)', lane, bare_id, exc_info=True,
                )

        await self.warm_lane_pool.release(lane)

    async def release_lane_for_terminal_task(
        self,
        task_id_or_branch: str,
        *,
        allow_disk_backstop: bool = False,
    ) -> bool:
        """Idempotent, never-raise primitive — release the warm lane assigned to a terminal task.

        Shared by all terminal-exit paths (B1/B2/B3 event wiring + A periodic
        reconciler) so that B+A double-fire is a harmless no-op.

        Resolution order:
        1. Strip ``config.branch_prefix`` to get the bare task id.
        2. In-memory: ``pool.assignment_for(bare_id)`` — O(1), covers the
           common live-process path.  This is the ONLY resolution used when
           ``allow_disk_backstop=False`` (the default).  When the in-memory
           lookup returns None the primitive returns ``False`` immediately —
           a true no-op (no disk scan, no redundant ``cleanup_worktree`` /
           ``git branch -D`` retry).
        3. On-disk backstop: ``_find_lane_by_plan_task_id(bare_id)`` — scans
           ``worktree_base/.task-meta/_lane-*/metadata.json``; used ONLY when
           ``allow_disk_backstop=True`` (reserved for the lost-map /
           post-restart path: :meth:`_mark_in_progress_done`).  A theft guard
           checks whether the resolved lane has since been re-acquired by a
           different live task; if so, the release is refused (returns False)
           to prevent stealing a live task's lane via a stale metadata.json.

        If neither resolves (or the theft guard refuses), returns ``False``
        (no lane to free — already free or not assigned to this task).
        Otherwise routes through :meth:`cleanup_worktree` (pool-aware: calls
        :meth:`release_warm_lane` for warm lanes) and returns ``True``.

        All exceptions are caught and logged; never raises.

        Args:
            task_id_or_branch: Task id or full branch name (prefix stripped).
            allow_disk_backstop: When True, fall back to scanning lane
                ``metadata.json`` files on disk if the in-memory assignment
                map has no entry.
                Defaults to False — callers on B1/B2/B3/A paths must NOT
                pass this; it is reserved for ``_mark_in_progress_done``
                (T9 lost-map / post-restart path).

        Returns:
            ``True`` if a lane was found and freed, ``False`` otherwise.
        """
        if self.warm_lane_pool is None:
            return False

        # Strip the branch prefix so we work with the bare task id throughout
        prefix = self.config.branch_prefix  # e.g. 'task/'
        bare_id = (
            task_id_or_branch[len(prefix):]
            if task_id_or_branch.startswith(prefix)
            else task_id_or_branch
        )

        # Resolve lane via in-memory assignment first
        lane = self.warm_lane_pool.assignment_for(bare_id)

        # Optionally fall back to the on-disk metadata.json backstop (opt-in only)
        if lane is None and allow_disk_backstop:
            disk_lane = self._find_lane_by_plan_task_id(bare_id)
            if disk_lane is not None:
                # Theft guard: check if the disk-resolved lane has since been
                # re-acquired by a DIFFERENT live task (stale metadata.json window).
                # Use assignments_snapshot() — no lock needed (single event loop).
                snap = self.warm_lane_pool.assignments_snapshot()
                holder = next(
                    (br for br, ln in snap.items() if ln == disk_lane), None
                )
                if holder is not None and holder != bare_id:
                    logger.warning(
                        'release_lane_for_terminal_task: theft guard refused — '
                        'disk-resolved lane %s for task %r is now held by %r',
                        disk_lane, bare_id, holder,
                    )
                    disk_lane = None
            lane = disk_lane

        if lane is None:
            logger.debug(
                'release_lane_for_terminal_task: no lane found for %r — already free or unknown',
                bare_id,
            )
            return False

        try:
            await self.cleanup_worktree(lane, bare_id)
            logger.info(
                'release_lane_for_terminal_task: released lane %s for task %r',
                lane, bare_id,
            )
            return True
        except Exception:
            logger.warning(
                'release_lane_for_terminal_task: cleanup error for %s task %r',
                lane, bare_id, exc_info=True,
            )
            return False

    def _find_lane_by_plan_task_id(self, task_id: str) -> Path | None:
        """The pool lane whose ``.task-meta/<lane>/metadata.json`` names
        *task_id*, else ``None``.

        On-disk backstop for :meth:`release_lane_for_terminal_task` when the
        in-memory assignment map has lost the task. Never raises:
        ``TaskArtifacts.read_lane_task_id`` is fail-safe, so a bad entry is
        skipped. Lanes are visited in sorted name order, so the winner is
        reproducible. The name still says "plan" because a by-name
        capability-manifest binding and a test monkeypatch depend on it.
        """
        pool = self.warm_lane_pool
        if pool is None:
            return None
        base = self.worktree_base
        try:
            if not base.exists():
                return None
            entries = sorted(base.iterdir())
        except OSError:
            return None
        for entry in entries:
            if not entry.is_dir() or not pool.is_lane(entry):
                continue
            meta_root = TaskArtifacts.meta_root_for(base, entry.name)
            if TaskArtifacts.read_lane_task_id(meta_root) == task_id:
                return entry
        return None

    async def _provision_reify_debug_port(self, worktree_path: Path) -> int | None:
        """Run setup-worktree-debug-port.sh in the worktree and return the allocated port.

        Best-effort and fail-open: returns None on any miss or failure so
        worktree creation is never blocked by a debug-port hiccup.

        **Idempotency contract**: This helper is invoked on *both* the
        fresh-create and reuse/requeue return paths of ``create_worktree``.
        On reuse the script is re-run to re-acquire a free port and re-patch
        ``<worktree>/.mcp.json``.  The script (``scripts/setup-worktree-
        debug-port.sh`` in the provisioned worktree) is therefore expected to
        be idempotent with respect to the worktree directory — successive calls
        for the same worktree must return the same port rather than allocating
        a new one each time.  If the script is not idempotent it may churn
        (leak) ports across requeues; the existence guard and ``try/except``
        wrapper below ensure this function itself is always safe to call, but
        port stability is the script's responsibility.
        """
        try:
            script = worktree_path / 'scripts' / 'setup-worktree-debug-port.sh'
            if not script.exists():
                return None
            rc, out, err = await _run([str(script), str(worktree_path)], cwd=worktree_path)
            if rc != 0:
                logger.warning(
                    '_provision_reify_debug_port: script exited %d for %s (stderr=%r)',
                    rc, worktree_path, err,
                )
                return None
            lines = [line for line in out.splitlines() if line.strip()]
            return int(lines[-1])
        except (ValueError, IndexError):
            logger.warning(
                '_provision_reify_debug_port: could not parse port from stdout for %s',
                worktree_path,
            )
            return None
        except Exception:
            logger.warning(
                '_provision_reify_debug_port: unexpected error for %s',
                worktree_path, exc_info=True,
            )
            return None

    async def _worktree_holding_branch(self, full_branch: str) -> Path | None:
        """Path of the registered worktree that has *full_branch* checked out.

        Returns ``None`` when no worktree holds it (a dangling ref) or when
        ``git worktree list`` errors.  Callers treat ``None`` conservatively —
        a dangling ref has no working tree to be dirty, so only commits-beyond-
        main can carry work, and that is checked separately and fail-safe.
        """
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'], cwd=self.project_root,
        )
        if rc != 0:
            return None
        target = f'refs/heads/{full_branch}'
        current: Path | None = None
        for line in out.splitlines():
            if line.startswith('worktree '):
                current = Path(line[len('worktree '):].strip())
            elif line.startswith('branch ') and line[len('branch '):].strip() == target:
                return current
        return None

    async def lane_branch_checkouts(self) -> dict[str, Path] | None:
        """Map every pool-lane branch checkout to its bare task id.

        Generalises :meth:`_worktree_holding_branch`'s porcelain parse:
        instead of resolving one target branch, it walks every ``worktree``/
        ``branch`` pair in ``git worktree list --porcelain`` and keeps those
        whose branch is namespaced under ``config.branch_prefix`` AND whose
        worktree path names a :class:`WarmLanePool` lane (via
        :meth:`WarmLanePool.canonical_lane`, so over-cap lanes a pool shrink
        left behind are included).  Non-task branches, detached entries, and
        non-pool worktrees are filtered out.

        Returns:
            ``{bare_id: canonical_lane}`` (bare_id has ``branch_prefix``
            stripped; canonical_lane is the pool's registered lane Path, not
            necessarily identical to the porcelain path e.g. under symlinks).
            ``None`` when the warm-lane pool is disabled, or when ``git
            worktree list`` errors — callers must treat both as a no-op and
            never mass-mutate on an unreliable read.
        """
        pool = self.warm_lane_pool
        if pool is None:
            return None

        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'], cwd=self.project_root,
        )
        if rc != 0:
            return None

        head_prefix = f'refs/heads/{self.config.branch_prefix}'
        result: dict[str, Path] = {}
        current: Path | None = None
        for line in out.splitlines():
            if line.startswith('worktree '):
                current = Path(line[len('worktree '):].strip())
                continue
            if not line.startswith('branch ') or current is None:
                continue
            name = line[len('branch '):].strip()
            if not name.startswith(head_prefix):
                continue
            matched = pool.canonical_lane(current)
            if matched is not None:
                result[name[len(head_prefix):]] = matched
        return result

    async def commits_beyond_main(self, full_branch: str) -> int | None:
        """How many commits *full_branch* carries beyond main; None on any git error or unparseable output."""
        rc, out, _ = await _run(
            ['git', 'rev-list', '--count',
             f'{self.config.main_branch}..{full_branch}'],
            cwd=self.project_root,
        )
        if rc != 0:
            return None
        try:
            return int(out.strip())
        except ValueError:
            return None

    async def _branch_has_commits_beyond_main(self, full_branch: str) -> bool:
        """Whether *full_branch* carries commits beyond main.

        **Fail-safe ``True``** on any git error or unparseable output — never
        report a branch as empty (safe to delete) when we cannot prove it.
        """
        count = await self.commits_beyond_main(full_branch)
        return count is None or count > 0

    async def branch_tip_if_no_commits_beyond(
        self, full_branch: str, base_ref: str,
    ) -> str | None:
        """Return the tip of ``refs/heads/<full_branch>`` iff it has no commit outside *base_ref*.

        The tip is an ancestor of *base_ref* (so
        ``git rev-list --count <base_ref>..<tip>`` is 0): the branch holds no
        work of its own. The REF
        is measured, not a worktree's HEAD, because the ref is what
        ``merge_lane/landing_evidence.py::branch_is_degenerate`` reads; a HEAD
        left detached by a failed rebase says nothing about it.

        **Fail-safe ``None``** on any git error (:meth:`is_ancestor` answers
        False), the same direction as :meth:`_branch_has_commits_beyond_main`'s
        ``True``: a caller may only treat a branch as empty when git proved it.
        """
        tip = await self.resolve_branch_sha(full_branch)
        return tip if tip and await self.is_ancestor(tip, base_ref) else None

    async def _orphan_has_commits(self, full_branch: str) -> bool:
        """Whether *full_branch* exists AND carries commits beyond main.

        Combines an explicit ``git rev-parse --verify`` existence gate with
        :meth:`_branch_has_commits_beyond_main`.  The existence gate is required
        because ``_branch_has_commits_beyond_main`` fail-safe-returns ``True``
        for a nonexistent branch (its ``rev-list`` errors, rc != 0 → True);
        using the probe alone would wrongly fire the reattach guard for brand-new
        task ids.

        Returns ``False`` when the branch does not exist — the fresh-create or
        reset-in-place path is correct.  Returns ``True`` when the branch exists
        AND the commits probe confirms work beyond main (including fail-safe
        ``True`` on git error — retain direction).

        Used by all three γ reattach sites — :meth:`create_worktree`'s cold
        path and both sites in :meth:`acquire_warm_lane` — to avoid
        duplicating the two-step existence-then-probe gate.
        """
        rp_rc, _, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', full_branch],
            cwd=self.project_root,
        )
        if rp_rc != 0:
            return False  # branch does not exist — take the fresh path
        return await self._branch_has_commits_beyond_main(full_branch)

    async def _reseed_verified_clean(
        self, lane: Path, full_branch: str, base_ref: str,
    ) -> bool:
        """Whether a fresh reseed of *lane* landed clean (task 2854).

        The reseed-consistency contract for the fresh-reseed acquire routes
        (:attr:`AcquireRoute.RECYCLE` / :attr:`AcquireRoute.CREATE_ONCE_FRESH`)
        is: the lane's checked-out branch is *full_branch*, reset to
        *base_ref*, carrying NO retained prior-occupant commits. This
        predicate asserts exactly that post-condition — the symmetric
        counterpart to the rebase-collapse :class:`BranchResetError` guard
        that already protects the reuse/reattach routes — so a lane still
        serving a PRIOR task's tree (reify incident 2026-07-20: ``_lane-12``
        acquired for task 5279 while its ``task/5279`` branch sat at task
        5264's commits) is faulted BEFORE dispatch, rather than relied on the
        downstream collapse guard to catch it late.

        Returns ``True`` iff BOTH hold, measured in the lane against its live
        HEAD (what actually gets dispatched):

        1. ``git rev-parse --abbrev-ref HEAD`` == *full_branch* — the reseed
           actually switched the checkout to the incoming task's branch (a
           detached or foreign-branch HEAD is not a verified clean reseed).
        2. ``git rev-list --count <base_ref>..HEAD`` parses to ``0`` — HEAD
           carries zero commits beyond the base the lane was reset to.

        **Fail-closed** (the opposite direction to
        :meth:`_branch_has_commits_beyond_main`'s fail-safe ``True``): any
        non-zero git rc, a detached/other-branch HEAD, or unparseable output
        returns ``False`` — if we cannot PROVE the lane is a clean reseed we
        must not dispatch a task onto it (a false "contaminated" costs one
        cheap requeue onto a different lane; a false "clean" reopens the
        data-integrity defect this closes). Checks against *base_ref* (the
        base the lane was reset to), not a hardcoded main, so it stays
        contract-accurate even if *base_ref* ever differs from the main ref.
        """
        # (1) HEAD must be on full_branch — the reseed must have switched the
        # checkout, not left a detached or foreign (prior-occupant) branch.
        rc, cur_branch, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=lane,
        )
        if rc != 0 or cur_branch.strip() != full_branch:
            return False
        # (2) HEAD must carry zero commits beyond base_ref (reusing the
        # rev-list --count idiom from _branch_has_commits_beyond_main, but
        # base-parameterized on start_ref and run in the lane against HEAD,
        # fail-closed instead of fail-safe-True).
        rc, out, _ = await _run(
            ['git', 'rev-list', '--count', f'{base_ref}..HEAD'], cwd=lane,
        )
        if rc != 0:
            return False
        try:
            return int(out.strip()) == 0
        except ValueError:
            return False

    async def _delete_branch_if_on_main(
        self, full_branch: str, *, context: str,
    ) -> None:
        """Delete *full_branch* only when it carries no commits beyond main.

        Guard: calls :meth:`_branch_has_commits_beyond_main`; if it returns
        ``True`` (branch has WIP) or raises (fail-safe ``True``), the branch
        is *retained* and a retain message is logged at INFO.  The delete is
        attempted only when the branch is provably at the main tip (0 commits
        beyond main).

        Best-effort / never-raise: all git errors are logged at WARNING and
        the method returns normally regardless.

        Args:
            full_branch: Fully-qualified branch name (e.g. ``task/123``).
            context: Short identifier used in log messages (e.g.
                ``"release_warm_lane"`` or ``"cleanup_worktree"``).
        """
        try:
            if await self._branch_has_commits_beyond_main(full_branch):
                logger.info(
                    '%s: retaining branch %s — carries commits beyond %s',
                    context, full_branch, self.config.main_branch,
                )
            else:
                rc, _, err = await _run(
                    ['git', 'branch', '-D', full_branch],
                    cwd=self.project_root,
                )
                if rc != 0:
                    logger.warning(
                        '%s: branch -D %s failed: %s', context, full_branch, err,
                    )
        except Exception:
            logger.warning(
                '%s: branch -D error for %s', context, full_branch, exc_info=True,
            )

    async def _cleanup_leftover_branch(
        self, full_branch: str, branch_name: str,
    ) -> None:
        """Remove a leftover branch ref ONLY when provably non-destructive.

        Called by ``create_worktree`` when ``full_branch`` already exists.
        Raises :class:`RuntimeError` (→ the task blocks with an L1, now
        non-stranding via Harness Fix #1a) rather than deleting anything when
        the leftover carries commits beyond main, has a dirty working tree, or
        its state cannot be verified.  Hard rule: never destroy WIP / orphan
        commits — escalate when not deterministically certain.
        """
        holding = await self._worktree_holding_branch(full_branch)
        if holding is not None and holding.exists():
            # Branch is checked out in a live tree — full check (commits beyond
            # main OR dirty working tree, fail-safe True on any error).
            unsafe = await self.worktree_has_unsaved_work(holding, branch_name)
        else:
            # Dangling ref, or a worktree admin entry whose directory is gone
            # (e.g. rmtree'd above but still tracked by git — the 3576 shape):
            # no live working tree to be dirty, so only commits-beyond-main
            # can carry work.
            unsafe = await self._branch_has_commits_beyond_main(full_branch)

        if unsafe:
            raise RuntimeError(
                f'create_worktree: refusing to delete leftover branch '
                f'{full_branch!r} — it carries commits beyond '
                f'{self.config.main_branch}, has uncommitted changes, or its '
                f'state could not be verified (fail-safe). This would destroy '
                f'work. Inspect it and, once any wanted work is preserved, '
                f'remove it manually: '
                f'`git worktree remove --force <path>` (if checked out) then '
                f'`git branch -D {full_branch}`.'
            )

        # Provably empty AND clean → safe to remove.  Clear any worktree (and
        # its admin entry) holding the branch first, else `git branch -D` fails
        # with "branch is checked out" (the silent-failure that caused 3576).
        if holding is not None:
            rc_rm, _, err_rm = await _run(
                ['git', 'worktree', 'remove', '--force', str(holding)],
                cwd=self.project_root,
            )
            if rc_rm != 0:
                logger.warning(
                    'create_worktree: `git worktree remove` for leftover %s '
                    'failed (rc=%d): %s — pruning admin entries and retrying '
                    'branch delete', holding, rc_rm, err_rm.strip(),
                )
            await self._prune_registrations(context='create_worktree-leftover')

        rc_del, _, err_del = await _run(
            ['git', 'branch', '-D', full_branch], cwd=self.project_root,
        )
        if rc_del != 0:
            raise RuntimeError(
                f'create_worktree: failed to delete provably-empty leftover '
                f'branch {full_branch!r} (rc={rc_del}): {err_del.strip()}. It '
                f'may still be checked out in a worktree; remove that worktree '
                f'first (`git worktree list` to find it).'
            )

        # Re-verify the ref is actually gone before `git worktree add` collides.
        rc_chk, _, _ = await _run(
            ['git', 'rev-parse', '--verify', full_branch], cwd=self.project_root,
        )
        if rc_chk == 0:
            raise RuntimeError(
                f'create_worktree: leftover branch {full_branch!r} still '
                f'present after `git branch -D`; aborting rather than colliding '
                f'on `git worktree add`.'
            )
        logger.info(
            'create_worktree: removed provably-empty leftover branch %s '
            '(no commits beyond main, clean/no working tree)', full_branch,
        )

    async def commit(self, worktree: Path, message: str) -> str | None:
        """Stage all changes and commit. Returns sha or None if nothing to commit.

        .task/ execution metadata now lives outside the worktree entirely
        for the orchestrator hot path (see module docstring /
        TaskArtifacts.meta_root_for), so no pathspec exclusion or
        post-staging unstage is needed here for that path: `git add -A`
        has nothing under .task/ to stage. A few callers still construct
        TaskArtifacts with meta_root=None (e.g. cli.py's eval flow) and do
        write under <worktree>/.task; that residual directory is covered
        by this repo's root .gitignore `.task/` entry, so `git add -A`
        never stages anything under it either way.

        Pre-staging conflict guard (esc-2128-8): if *worktree* has any
        unresolved (unmerged-index) paths — e.g. a stash-pop that conflicted
        just before this call — raise :class:`WorktreeConflictError` instead
        of staging/committing.  This is checked BEFORE `git add -A` so a
        conflicted tree (which may contain literal conflict markers) is
        never snapshotted.  All WIP-save call sites funnel through this
        method, so this single guard covers every one of them.

        Embedded git repositories stay out of the commit: ``--ignore-errors``
        stops a commit-less one aborting the whole ``git add``, and
        ``orchestrator/src/orchestrator/staged_gitlinks.py::unstage_new_gitlinks``
        unstages the gitlink of any other.
        """
        conflicted = await self._detect_unmerged_paths(worktree)
        if conflicted:
            raise WorktreeConflictError(worktree, conflicted)

        await _run(
            ['git', 'add', '-A', '--ignore-errors', '--', '.', ':!.claude'], cwd=worktree,
        )
        await unstage_new_gitlinks(worktree, _run)

        # Check for changes
        rc, _, _ = await _run(['git', 'diff', '--cached', '--quiet'], cwd=worktree)
        if rc == 0:
            return None  # nothing staged

        rc, out, err = await _run(['git', 'commit', '-m', message], cwd=worktree)
        if rc != 0:
            raise RuntimeError(f'Commit failed: {err}')

        # Get sha
        _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=worktree)
        return sha

    async def get_diff_from_base(self, worktree: Path, base_commit: str) -> str:
        """The diff ``<base_commit>...HEAD`` in *worktree*.

        Review and judge callers resolve *base_commit* with
        ``orchestrator/src/orchestrator/branch_base.py::own_work_base``.
        """
        _, diff, _ = await _run(
            ['git', 'diff', f'{base_commit}...HEAD'],
            cwd=worktree,
        )
        return diff

    async def get_changed_line_ranges(
        self, ref: str,
    ) -> dict[str, list[tuple[int, int]]]:
        """Return old-side (BASE/main) changed line ranges for *ref* vs main.

        Runs ``git diff {main}...{ref} --unified=0 --no-color`` in
        ``self.project_root`` and delegates parsing to
        :func:`parse_diff_line_ranges`.  Using ``--unified=0`` gives exact
        hunk boundaries with no context padding, so the old-side ranges are
        the minimal set of lines actually modified.  The ``main...{ref}``
        three-dot syntax diffs *ref* against the merge-base of main and ref,
        so both tasks diffed against the same main share BASE coordinates that
        are directly comparable for stackability.

        *ref* may be a bare task id or an already-prefixed branch name; it is
        canonicalised through
        ``shared/src/shared/branch_names.py::canonical_queued_branch_name`` so a
        bare id can never be resolved by git as an abbreviated commit SHA.

        Returns an empty dict when the diff is empty (no changes vs main).

        Raises:
            GitQueryFailed: the diff could not be computed (for example a
                missing ref), naming the command (and so the ref), the exit code and
                stderr.
        """
        branch = canonical_queued_branch_name(ref, self.config.branch_prefix)
        diff = await _git_query(
            ['git', 'diff', f'{self.config.main_branch}...{branch}',
             '--unified=0', '--no-color'],
            cwd=self.project_root,
        )
        return parse_diff_line_ranges(diff)

    async def get_new_side_changed_line_ranges(
        self, worktree: Path, from_sha: str, to_sha: str = 'HEAD',
    ) -> dict[str, list[tuple[int, int]]]:
        """Return new-side (HEAD) changed line ranges for ``{from_sha}..{to_sha}``.

        New-side counterpart of :meth:`get_changed_line_ranges`.  Runs
        ``git diff {from_sha}..{to_sha} --unified=0 --no-color`` in *worktree*
        (NOT ``self.project_root`` — the amendment SHA and HEAD live in the
        task worktree) and delegates parsing to
        :func:`parse_diff_added_line_ranges`.  ``--unified=0`` gives exact hunk
        boundaries with no context padding, so the new-side ranges are the
        minimal set of lines the amendment actually touched.

        Used to scope a post-amendment review to the amendment delta: reviewer
        ``location`` line numbers are new-side (HEAD-relative), so they are
        directly comparable to these ranges.

        Returns an empty dict when the diff is empty (no changes in the range).
        """
        _, diff, _ = await _run(
            ['git', 'diff', f'{from_sha}..{to_sha}',
             '--unified=0', '--no-color'],
            cwd=worktree,
        )
        return parse_diff_added_line_ranges(diff)

    async def get_current_branch(self, worktree: Path) -> str:
        """Get the current branch name in a worktree."""
        _, branch, _ = await _run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=worktree,
        )
        return branch

    async def get_main_sha(self) -> str:
        """Return current main branch SHA."""
        _, sha, _ = await _run(
            ['git', 'rev-parse', self.config.main_branch],
            cwd=self.project_root,
        )
        return sha.strip()

    async def get_head_tree_hash(self, worktree: Path) -> str | None:
        """Return HEAD's committed tree hash in *worktree*, or ``None``.

        Fail-safe (mirrors ``get_main_sha``'s shape but NEVER raises): the
        committed tree hash keys the review verdict cache, an optimization/
        churn guard that must degrade to always-review rather than crash the
        workflow loop.  Returns the stripped ``git rev-parse HEAD^{tree}``
        output on success; on any non-zero exit code, empty output, or
        subprocess error (e.g. a vanished/non-git worktree), logs a warning
        and returns ``None``.
        """
        try:
            rc, stdout, stderr = await _run(
                ['git', 'rev-parse', 'HEAD^{tree}'],
                cwd=worktree,
            )
        except Exception as exc:
            logger.warning(
                'get_head_tree_hash: git failed in %s: %s', worktree, exc
            )
            return None
        tree_hash = stdout.strip()
        if rc == 0 and tree_hash:
            return tree_hash
        logger.warning(
            'get_head_tree_hash: unexpected rc=%s in %s: %s',
            rc, worktree, stderr.strip(),
        )
        return None

    async def resolve_branch_sha(self, branch_name: str) -> str | None:
        """Resolve a branch name to its 40-char commit SHA via ``git rev-parse --verify``.

        Uses ``refs/heads/{branch_name}`` to constrain resolution to local
        branches, preventing ambiguous resolution against tags or remote refs
        that happen to share the same name.

        Returns the SHA on success, or None when the ref does not exist or
        cannot be resolved (e.g. branch deleted post-merge, malformed name).
        """
        rc, sha, _ = await _run(
            ['git', 'rev-parse', '--verify', f'refs/heads/{branch_name}'],
            cwd=self.project_root,
        )
        return sha if rc == 0 else None

    async def list_local_branches(self) -> frozenset[str] | None:
        """Return every local branch name, exactly as ``resolve_branch_sha`` takes it.

        ``None`` means the enumeration failed and the answer is unknown,
        never that there are no branches.
        """
        try:
            rc, stdout, stderr = await _run(
                ['git', 'for-each-ref', '--format=%(refname:lstrip=2)', 'refs/heads/'],
                cwd=self.project_root,
            )
        except Exception as exc:
            logger.warning(
                'list_local_branches: git failed in %s: %s', self.project_root, exc
            )
            return None
        if rc != 0:
            logger.warning(
                'list_local_branches: unexpected rc=%s in %s: %s',
                rc, self.project_root, stderr.strip(),
            )
            return None
        return frozenset(
            name for name in (line.strip() for line in stdout.splitlines()) if name
        )

    async def resolve_queued_branch_ref(self, branch: str) -> str | None:
        """Resolve a caller-submitted *branch* to its canonical full ref, or None.

        Accepts three input shapes and resolves them deterministically:

        1. **Bare task id** (e.g. ``'4778'``) — the common case.  The prefixed
           form ``{branch_prefix}{branch}`` (``'task/4778'``) is tried first;
           if it resolves, it is returned.  This preserves the bare-id contract
           and wins the tie-break when both forms happen to exist.

        2. **Already-prefixed** (e.g. ``'task/4778'``) — submitted by automated
           callers (auto-unblock, steward) that supply the full branch name.
           Rule 1 tries ``'task/task/4778'`` (absent), then rule 2 tries
           ``'task/4778'`` directly and returns it.

        3. **Full non-task name** (e.g. ``'cost-min-prd'``, ``'feature/x'``) —
           rule 1 tries ``'task/cost-min-prd'`` (absent), rule 2 tries
           ``'cost-min-prd'`` and returns it.

        4. **Neither form resolves** → returns ``None`` (genuine misroute;
           caller emits ``unknown_branch``).

        **Tie-break**: when both ``{branch_prefix}{branch}`` and ``branch`` exist
        as live refs, rule 1 wins and the prefixed form is returned.  The
        orchestrator-owned ``task/*`` namespace is authoritative.

        Built on :meth:`resolve_branch_sha` which constrains resolution to
        ``refs/heads/*``, preventing ambiguity against tags or remote refs.
        """
        prefixed = f'{self.config.branch_prefix}{branch}'
        if await self.resolve_branch_sha(prefixed) is not None:
            return prefixed
        if await self.resolve_branch_sha(branch) is not None:
            return branch
        return None

    async def find_merge_marker(
        self, branch: str, *, gate_on_existing_ref: bool = True,
    ) -> str | None:
        """Search main's history for a merge commit whose subject is *branch*'s landing.

        This is the companion check to ``is_ancestor`` for the case where the
        branch ref has already been deleted (e.g., ``cleanup_worktree`` ran
        after ``advance_main`` but before ``set_task_status('done')``).

        **Branch-existence gate**: by default calls ``resolve_branch_sha(branch)``
        first.  If it returns non-None the branch still exists, so this method
        returns None immediately — the caller should rely on ``is_ancestor``
        instead.  This prevents finding a stale merge marker from a *previous*
        run of a re-opened task that shared the same branch name.

        **gate_on_existing_ref=False**: skip that gate and grep main
        unconditionally.  Used by ``classify_and_merge``'s already-merged
        false-positive guard (task 5026), where the branch ref legitimately
        still exists (its tip may have diverged post-merge, the task-1917
        ``honors_snapshot_tip`` shape) yet a positive merge-subject marker on
        main is exactly the evidence that the work landed.  This branch-keyed
        marker is robust when ``task_id != branch`` (the merge subject is keyed
        off the branch, not the task id).

        **Marker rule**: a marker is a commit on main whose git subject
        (``%s``) EQUALS
        ``shared/src/shared/merge_subject.py::format_merge_subject(branch,
        self.config.main_branch)``.  The body is never read, so prose quoting
        a marker is not a landing (task 5765).  The parent count is not
        checked, because a real landing can be single-parent.
        ``merge_to_main`` and ``advance_main``'s retry path write that same
        subject, so writer and reader cannot drift apart, and substring safety
        (``task/1`` vs ``task/10``) follows from equality.

        **Lookup is indexed, not re-scanned.** The search half delegates to
        :meth:`_lookup_merge_marker`, which builds one branch→sha map per main
        sha (:meth:`_build_merge_marker_index`) and answers from it.  The
        per-call ``git log`` this replaces cost ~2.0s against 62,942 commits
        and ran once per candidate on every scheduler dispatch tick;
        :meth:`_scan_merge_marker` is the fallback for when an index cannot be
        built.  Verdicts are unchanged by construction — both paths share
        :func:`_merge_markers_by_branch`.

        Args:
            branch: Full prefixed branch name, e.g. ``'task/123'``.
                    Same convention as ``is_ancestor`` and ``resolve_branch_sha``.

        Returns:
            The 40-char merge commit SHA on success, or None when the branch
            still exists, the branch never existed, or no matching marker was
            found on main.
        """
        # Gate: if the branch ref still exists, caller should use is_ancestor
        # (unless the caller opted out — see gate_on_existing_ref).
        if gate_on_existing_ref and await self.resolve_branch_sha(branch) is not None:
            return None

        # Branch is gone — resolve the marker from the shared index, which
        # falls back to the direct scan whenever it cannot build one.
        return await self._lookup_merge_marker(branch)

    async def _scan_merge_marker(self, branch: str) -> str | None:
        """Direct, uncached scan for *branch*'s merge marker.

        The fallback whenever :meth:`_lookup_merge_marker` cannot build its
        index (a git failure, or main refusing to resolve), and the equivalence
        tests' oracle.  It parses through the index's own
        :func:`_merge_markers_by_branch`, so the two agree by construction.

        ``--grep`` is only a coarse, uncapped pre-filter on the bare branch
        name.  A branch name has no whitespace, so it survives git's
        line-by-line matching even when ``%s`` joins a wrapped first paragraph;
        the full subject would not.  A capped walk would let a newer
        body-quoting commit hide the real marker — the same accepted tradeoff
        as :meth:`find_task_citation_commit`.
        """
        return await _none_if_query_failed(self.find_merge_marker_checked(branch))

    async def find_merge_marker_checked(self, branch: str) -> str | None:
        """:meth:`_scan_merge_marker`, but a git failure raises :class:`GitQueryFailed`.

        For a caller that must tell "main has no marker for *branch*" from
        "main's history could not be read", e.g. one that writes on a miss.
        Always scans (never the index) and never gates on the branch ref.
        """
        rc, out, err = await _run(
            [
                'git', 'log', self.config.main_branch,
                '--fixed-strings', f'--grep={branch}',
                *_MERGE_MARKER_LOG_FORMAT,
            ],
            cwd=self.project_root,
        )
        if rc != 0:
            raise GitQueryFailed(f'merge-marker scan for {branch} failed (rc={rc}): {err.strip()}')
        return _merge_markers_by_branch(out, self.config.main_branch).get(branch)

    async def _build_merge_marker_index(self) -> dict[str, str] | None:
        """Scan main once and map every merged branch to its merge-commit sha.

        Returns ``None`` on a git failure so the caller can fall back to
        :meth:`_scan_merge_marker` rather than cache an empty index — the same
        never-memoize-a-subprocess-failure rule as
        :data:`_EFFECT_PROBE_TRANSIENT_FAILURES`, and for the same reason: a
        cached empty index would pin a spurious marker-absent verdict for the
        life of the current HEAD.
        """
        rc, out, _ = await _run(
            ['git', 'log', self.config.main_branch, *_MERGE_MARKER_LOG_FORMAT],
            cwd=self.project_root,
        )
        if rc != 0:
            return None
        return _merge_markers_by_branch(out, self.config.main_branch)

    async def _lookup_merge_marker(self, branch: str) -> str | None:
        """Resolve *branch*'s merge marker from the per-main-sha index.

        Rebuilds the index when main has advanced, but checks for that at most
        once per :data:`_MERGE_MARKER_INDEX_RECHECK_SECS` — see that constant
        for why a briefly stale index is safe (append-only history means it can
        only miss markers, never invent them) and why the naive
        rev-parse-per-candidate would cost more than the scan it replaces.

        Falls back to :meth:`_scan_merge_marker` on any failure to resolve main
        or build the index, so a git hiccup degrades to the previous behaviour
        instead of failing the lookup.
        """
        now = time.monotonic()
        checked_at = self._merge_marker_index_checked_at
        recheck_due = (
            self._merge_marker_index is None
            or checked_at is None
            or (now - checked_at) >= _MERGE_MARKER_INDEX_RECHECK_SECS
        )
        if recheck_due:
            main_sha = await self.get_main_sha()
            self._merge_marker_index_checked_at = now
            if not main_sha:
                # No HEAD to key an index on — do not cache, just scan.
                return await self._scan_merge_marker(branch)
            if main_sha != self._merge_marker_index_sha or self._merge_marker_index is None:
                index = await self._build_merge_marker_index()
                if index is None:
                    return await self._scan_merge_marker(branch)
                self._merge_marker_index = index
                self._merge_marker_index_sha = main_sha
        if self._merge_marker_index is None:
            return await self._scan_merge_marker(branch)
        return self._merge_marker_index.get(branch)

    async def find_task_citation_commit(
        self, tid: str, *, pattern_template: str | None = None,
    ) -> str | None:
        """Search main's history for a commit whose SUBJECT cites *tid*.

        The fail-safe face of :meth:`find_task_citation_commit_checked`: a git
        failure, an uncompilable override or a *tid* no branch can name reads
        as no citation.

        Used by the reconciler to gate the ``is_ancestor==True`` fast-path:
        ``is_ancestor`` returns True trivially for zero-commit branches
        whose tip equals the main HEAD at branch-create time, which
        false-positives blocked/escalated tasks.  Requiring a positive
        citation on main rejects that degenerate case.

        Matching is constrained to each candidate commit's SUBJECT line
        only (task 2675 FIX 2): git's ``--grep`` applies ``^``/``$`` per
        LINE across the whole commit message, so a BODY line that merely
        happens to start with a conventional-commit token, or that is a
        landing subject, would otherwise false-cite.  ``--grep``
        is used only as a coarse, uncapped full-message PRE-filter (a
        sound superset — any subject match is necessarily a message
        match); each candidate's subject is then re-tested against the
        same pattern, compiled as a Python ``re`` (see
        ``DEFAULT_COMMIT_CITATION_PATTERN``'s doc comment). Candidates are
        walked in git-log order (most-recent-first) and the first whose
        SUBJECT matches wins, so a body-only false match on a newer
        commit can never shadow an older genuine subject citation.

        **Accepted tradeoff — uncapped walk**: dropping ``--max-count=1``
        means git enumerates every commit the coarse ``--grep``
        pre-filter matches (subject OR body), not just the most recent
        one — a task referenced in many commit bodies makes git emit and
        this method re-test all of them.  This is bounded by how many
        commits actually mention the pattern (never the full history) and
        is required for correctness (see above), so it is accepted as-is;
        a caller on a hot path with a very chatty history could additionally
        cap the walk (e.g. an extra ``--max-count=N`` under the assumption
        a genuine subject citation appears within the N most recent
        message-matches), but no such cap is applied here.

        Args:
            tid: Bare task id (no branch prefix); the configured prefix is
                added by the ``{merge_subject}`` slot.
            pattern_template: Optional override for the citation pattern,
                rendered by :func:`render_citation_pattern`.
                Defaults to ``DEFAULT_COMMIT_CITATION_PATTERN``.  Empty
                string disables the check by returning None immediately
                (caller opt-out for projects without citation
                conventions).  Must be valid as both a git
                ``--extended-regexp`` pattern and a Python ``re`` pattern
                — an override that does not render to one is treated as
                fail-safe no-citation (logs a warning and returns None), mirroring
                the prior git-error-means-None behavior.

        Returns:
            The 40-char commit SHA of the most recent commit on main
            whose SUBJECT cites *tid*, or None when no commit's subject
            cites the task, the pattern is disabled, or an override
            pattern does not render to a valid Python ``re``.
        """
        try:
            return await _none_if_query_failed(
                self.find_task_citation_commit_checked(tid, pattern_template=pattern_template),
            )
        except CitationPatternInvalid as exc:
            logger.warning(
                'find_task_citation_commit: pattern_template does not '
                'render for tid=%r or is not a valid Python re pattern; '
                'treating as no-citation (fail-safe): %r',
                tid, exc.pattern,
            )
            return None

    async def find_task_citation_commit_checked(
        self, tid: str, *, pattern_template: str | None = None,
    ) -> str | None:
        """:meth:`find_task_citation_commit`, but a failed lookup raises :class:`GitQueryFailed`.

        Raises :class:`GitQueryFailed` on a git failure and
        :class:`CitationPatternInvalid` on an override that is not a valid
        Python ``re`` or a *tid* no branch can name (empty, or holding
        whitespace); a disabled pattern (``''``) still answers None. For a caller
        that writes on a miss and so must not read "could not look" as "no
        citation".
        """
        pattern_str = task_citation_pattern(
            tid, pattern_template,
            branch_prefix=self.config.branch_prefix, main_branch=self.config.main_branch,
        )
        if pattern_str is None:
            return None
        compiled = re.compile(pattern_str)
        rc, out, err = await _run(
            [
                'git', 'log', self.config.main_branch,
                '--extended-regexp',
                f'--grep={pattern_str}',
                '-z',
                '--format=%H%x1f%s',
            ],
            cwd=self.project_root,
        )
        if rc != 0:
            raise GitQueryFailed(f'citation walk for {tid} failed (rc={rc}): {err.strip()}')
        records = (record.partition('\x1f') for record in filter(None, out.split('\0')))
        cited = filter(lambda record: compiled.search(record[2]), records)
        return next((sha.strip() for sha, _, _ in cited), None)

    async def rebase_onto_main(self, worktree: Path, onto: str | None = None) -> bool:
        """Rebase the task branch in *worktree* onto *onto* (default: main).

        When *onto* is None (the default), rebases onto the configured
        ``main_branch`` — identical to the original behaviour, keeping all
        existing callers byte-compatible.

        When *onto* is provided (e.g. a sibling branch like ``task/123``),
        rebases the branch in *worktree* onto that ref instead.  This is used
        by ``stack_train_branches`` to chain members into a linear stack.

        Returns True on success.  On failure, ATTEMPTS a guarded abort and
        returns False — which does NOT imply a clean worktree: aborts fail.

        It never aborts a rebase it did not start (task 10991).  Rebase state
        already in *worktree* is classified first by
        ``orchestrator/src/orchestrator/rebase_recovery.py::quarantine_stale_rebase``:
        stale state is moved aside and the rebase proceeds, while a rebase
        that may still be live is refused with False and left untouched.

        A commit the rebase drops because the target already carries its
        change is logged and recorded
        (``orchestrator/src/orchestrator/rebase_drops.py::RebaseDropLedger``).

        Caller must NOT hold ``_merge_lock`` — this is designed to run
        outside the lock so multiple tasks can rebase concurrently in
        their own worktrees.
        """
        prior = await asyncio.to_thread(
            rebase_recovery.quarantine_stale_rebase, worktree,
        )
        if prior is rebase_recovery.PriorRebase.IN_PROGRESS:
            return False
        target = onto if onto is not None else self.config.main_branch
        rebased = await run_rebase_reporting_drops(_run, worktree, onto=target)
        if not rebased.ok:
            await rebase_recovery.guarded_abort('rebase', worktree, _run)
            logger.info(f'Pre-merge rebase failed in {worktree}: {rebased.stderr}')
            return False
        return True

    async def rebase_preserving_task_commits(
        self, worktree: Path, onto: str | None = None,
    ) -> bool:
        """Rebase *worktree* via :meth:`rebase_onto_main`, guarding against a
        silent branch-reset (RCA: task 2403).

        Wraps the plain ``rebase_onto_main`` primitive with a
        mechanism-independent POST-CONDITION check: capture how many commits
        the branch carries beyond a *baseline* ref BEFORE the rebase
        (*n_before*, via ``rev-list --count <baseline>..HEAD``) and again
        AFTER (*n_after*). If the rebase reports success but the branch had
        committed work that vanished (``n_before > 0`` and ``n_after == 0``)
        and that isn't just a patch-id dedup of work already applied at the
        baseline (see below), something collapsed the branch onto the
        baseline's (or an unrelated) tip and silently destroyed that work —
        restore the pre-rebase HEAD and raise :class:`BranchResetError`
        instead of returning success.

        The baseline is ``onto`` when the caller passes one — resolved to a
        concrete sha *before* the rebase runs, so a moving ref can't skew
        the pre/post comparison — else ``main``. This matters for stacked
        train members (``onto=<predecessor sha>``): measuring against main
        unconditionally would under-count there, since the predecessor's own
        commits are already ahead of main *before* this branch's commits are
        added — a wipe of just this branch's own delta would still leave
        ``n_after`` (over main) > 0 and the guard would never fire.

        This is the difference from :meth:`rebase_onto_main`:
        * A real conflict (``rebase_onto_main`` returns ``False``) is
          returned unchanged — the caller's existing conflict handling is
          untouched.
        * ``n_before == 0`` (an empty task branch, or a legitimate
          fast-forward) is a no-op — the guard only ever fires on a TOTAL
          wipe of existing work, never on an empty branch.
        * A partial drop (``n_after > 0`` but less than *n_before*) does NOT
          fire — only the total wipe does.
        * A total wipe (``n_after == 0``) is still not automatically treated
          as a reset: if every one of the branch's pre-rebase commits is
          patch-id-equivalent to a commit already applied at the baseline
          (per ``git cherry``) — e.g. a re-dispatched task whose work
          previously landed, or cherry-picked content — ``git rebase``
          legitimately skipped replaying them; that's a dedup, not a wipe,
          and the guard returns ``True`` without touching HEAD. Any
          uncertainty in that determination (the ``git cherry`` call itself
          failing, or producing no output) fails toward treating it as a
          wipe rather than silently trusting it.
        * Both commit counts fail-safe to ``0`` on a git error or unparseable
          output (mirroring the ``rev-list --count`` + int-parse idiom used
          by ``get_rebase_distance``/``_branch_has_commits_beyond_main``): an
          unmeasurable *n_before* means there's no basis to claim a wipe
          happened (guard no-ops, same as a genuinely empty branch), while an
          unmeasurable *n_after* is treated the same as a confirmed wipe
          (fail toward restoring + escalating rather than silently trusting
          an unreadable post-state).
        * If ``git rev-parse HEAD`` itself fails (an unreadable pre-rebase
          HEAD, ``pre_rebase_head == ''``), there is no usable restore
          target for a recovery ``git reset --hard`` — *n_before* is forced
          to ``0`` so the guard no-ops the same way a genuinely unmeasurable
          *n_before* does, rather than proceed toward a wipe check it could
          not actually recover from.
        * The recovery ``git reset --hard`` back to the pre-rebase HEAD is
          itself best-effort: if it fails too, :class:`BranchResetError` is
          still raised, but with ``restore_ok=False`` so the resulting
          escalation says so explicitly rather than asserting the work is
          safe.

        Callers: the three WIP-save requeue/inter-iteration rebase sites
        (``TaskWorkflow._inter_iteration_rebase``, ``GitOps.create_worktree``'s
        cold-requeue reuse block, and ``GitOps._reuse_warm_lane`` — see
        ``WIP_SAFETY_COMMIT_PREFIXES``). Train/merge callers of
        ``rebase_onto_main`` (``stack_train_branches``, the train tip-rebase,
        the suffix_graph frozen-tip rebase) intentionally keep calling the
        unguarded primitive directly — see this task's design decisions for
        why an unconditional guard on the primitive itself would be wrong.

        The resume's own re-attach runs before this guard's baseline, so it
        is guarded by ``_reuse_warm_lane``'s post-attach containment check
        (:meth:`_restore_if_attach_dropped_commits`, task 10991), not here.
        """
        baseline_ref = onto if onto is not None else self.config.main_branch
        rc, baseline_out, _ = await _run(
            ['git', 'rev-parse', baseline_ref], cwd=worktree,
        )
        baseline_sha = baseline_out.strip() if rc == 0 else baseline_ref

        rc, head_out, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=worktree)
        pre_rebase_head = head_out.strip() if rc == 0 else ''

        rc, before_out, _ = await _run(
            ['git', 'rev-list', '--count', f'{baseline_sha}..HEAD'],
            cwd=worktree,
        )
        try:
            n_before = int(before_out.strip()) if rc == 0 else 0
        except ValueError:
            n_before = 0

        if not pre_rebase_head:
            # HEAD itself was unreadable — there is no usable restore target
            # if a wipe were later detected (`git reset --hard ''` would
            # fail with "ambiguous argument"). Treat the pre-state as
            # unmeasurable and no-op the guard, mirroring the existing
            # fail-safe treatment of an unreadable n_before.
            n_before = 0

        ok = await self.rebase_onto_main(worktree, onto=onto)
        if not ok:
            return False

        if n_before > 0:
            rc, after_out, _ = await _run(
                ['git', 'rev-list', '--count', f'{baseline_sha}..HEAD'],
                cwd=worktree,
            )
            try:
                n_after = int(after_out.strip()) if rc == 0 else 0
            except ValueError:
                n_after = 0
            if n_after == 0:
                # Candidate wipe — but a rebase that legitimately dedups
                # against patch-equivalent commits already applied at the
                # baseline also collapses commits-over-baseline to zero.
                # `git cherry` marks each pre-rebase commit '-' (already
                # applied at baseline_sha) or '+' (genuinely unique); only
                # a confirmed all-'-' result exempts this from being
                # treated as a wipe.
                rc, cherry_out, _ = await _run(
                    ['git', 'cherry', baseline_sha, pre_rebase_head], cwd=worktree,
                )
                cherry_lines = cherry_out.strip().splitlines() if rc == 0 else []
                already_landed = bool(cherry_lines) and all(
                    line.startswith('-') for line in cherry_lines
                )
                if already_landed:
                    logger.info(
                        'rebase_preserving_task_commits: %s collapsed to 0 '
                        'commits over baseline %s but all %d pre-rebase '
                        "commit(s) are patch-id dedups already applied "
                        'there — treating as a legitimate rebase, not a '
                        'wipe',
                        worktree, baseline_sha, n_before,
                    )
                    return True

                reset_rc, _, reset_err = await _run(
                    ['git', 'reset', '--hard', pre_rebase_head], cwd=worktree,
                )
                if reset_rc != 0:
                    logger.error(
                        'rebase_preserving_task_commits: failed to restore '
                        'pre-rebase HEAD %s in %s after detecting a wipe '
                        '(git reset --hard rc=%s: %s) — the task\'s work may '
                        'be unrecoverable from the worktree; check git reflog',
                        pre_rebase_head, worktree, reset_rc, reset_err,
                    )
                raise BranchResetError(
                    worktree, onto, pre_rebase_head, n_before,
                    restore_ok=reset_rc == 0,
                )

        return True

    async def merge_tree_conflicts(
        self,
        base_tip: str,
        branch_head: str,
    ) -> ConflictProbe:
        """Probe whether *branch_head* would merge cleanly onto *base_tip*.

        Uses ``git merge-tree --write-tree --name-only -z`` to perform an
        object-store-only 3-way merge (git auto-computes the merge-base).

        **Object-store-only contract** — MUST NOT touch worktree_base or any
        warm-lane path.  This primitive runs at ``self.project_root`` (the
        in-repo object store) and writes only loose tree/blob objects.
        Consumers δ (conflict-graph), η (bounce), and ι (drift metric) all
        depend on this ref-stable, disk-free, idempotent contract.

        **Performance note** — each call forks a git subprocess (fork/exec).
        Consumer δ (conflict-graph) probes O(n²) branch pairs by design;
        it MUST cache results or batch probes rather than calling this method
        naively for every pair on every scheduler tick.

        Returns
        -------
        ConflictProbe(clean=True, conflicted_paths=[])
            when branch_head merges cleanly onto base_tip.
        ConflictProbe(clean=False, conflicted_paths=[...])
            when at least one conflict is detected.  Paths are relative to
            the repo root; ``-z`` (NUL-delimited) + ``-c core.quotePath=false``
            together make paths byte-faithful for any filename, including those
            containing newlines or non-ASCII characters.

        Raises
        ------
        RuntimeError
            when git exits with a code other than 0 or 1 (e.g. 128 for an
            unknown / bad object name), OR when git exits 1 with no stdout
            (error rather than a genuine conflict).  Silently returning
            clean=True would admit a broken branch into the verify frontier;
            returning clean=False would falsely bounce a mergeable branch.
            Loud failure for a caller bug is the correct contract for a
            foundation primitive.
        """
        # Run at self.project_root (in-repo object store) — NEVER at a
        # worktree/lane path.  git merge-tree --write-tree performs a real
        # 3-way merge writing ONLY loose tree/blob objects to the object store;
        # it does not create worktrees, mutate the index, perform a checkout,
        # or write any refs.  Consumers δ/η/ι depend on this invariant.
        rc, out, err = await _run(
            [
                'git', '-c', 'core.quotePath=false',
                'merge-tree', '--write-tree', '--name-only', '-z',
                base_tip, branch_head,
            ],
            cwd=self.project_root,
        )
        if rc == 0:
            return ConflictProbe(clean=True, conflicted_paths=[])
        if rc == 1:
            # Distinguish a genuine conflict from a git error (e.g. bad/unknown
            # ref).  A genuine conflict always has a merged-tree OID as the
            # first NUL-terminated field; a git error (e.g. "not something we
            # can merge") also exits 1 but writes nothing to stdout.
            #
            # stdout layout for a genuine conflict (git 2.43.0, --name-only -z):
            #   field 0: merged tree OID (NUL-terminated)
            #   fields 1..k: conflicted file paths (one per NUL-terminated field)
            #   empty field (\0\0 boundary): section separator
            #   remaining fields: stage/informational data (suppressed by -z
            #                     in some versions; may still appear — stop at
            #                     the first empty field regardless)
            #
            # NUL is not Python whitespace, so _run's .strip() preserves it;
            # splitting on '\0' handles filenames that contain newlines.
            fields = out.split('\0')
            oid_field = fields[0] if fields else ''
            if not oid_field:
                # stdout is empty → git reported an error (e.g. bad ref).
                raise RuntimeError(
                    f'git merge-tree failed (rc={rc}) '
                    f'merging {branch_head} onto {base_tip}: {err}'
                )
            paths: list[str] = []
            for field in fields[1:]:  # skip the tree OID at field 0
                if field == '':  # empty field = \0\0 section boundary
                    break
                paths.append(field)
            return ConflictProbe(clean=False, conflicted_paths=paths)
        raise RuntimeError(
            f'git merge-tree failed (rc={rc}) '
            f'merging {branch_head} onto {base_tip}: {err}'
        )

    async def stack_train_branches(self, member_ids: list[str]) -> TrainStackResult:
        """Materialize a linear branch stack for a merge-train formation.

        The anchor (``member_ids[0]``) is first un-stacked from any earlier
        unlanded base, like every member.  If it cannot be, formation is
        abandoned: survivors is empty, ejected is ``[anchor]`` and no member
        is rebased.  Otherwise it is the stack base and is NOT rebased onto
        anything (the _do_train_merge tip-rebase at merge time handles the
        anchor→main rebase).

        Each successor member's worktree (``self.worktree_base / member_id``)
        is rebased onto the last-surviving member's branch
        (``self.config.branch_prefix + last_good_id``) via
        ``rebase_onto_main(wt, onto=...)``.

        On a clean rebase the member is appended to *survivors* and becomes
        the new last-good predecessor for the next member, and the base it
        was stacked onto is recorded (see
        ``orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger``).
        Records are only ever written here, so this is also where the
        records of branches that no longer exist are pruned.
        A member is always stacked from its own delta: before the rebase it
        is un-stacked from any earlier unlanded base, and a member that
        cannot be un-stacked is ejected.  Its tips from before and after the
        rebase are its restore point (``pre_stack_tips``); a member whose tip
        cannot be read is ejected, so no member is stacked without one.

        On a rebase conflict the member is added to *ejected*; the last-good
        predecessor is NOT advanced, so the next member re-links onto the last
        survivor (re-link invariant).  rebase_onto_main ATTEMPTS a guarded
        abort on the conflicting branch; a clean tree is not guaranteed.

        A missing worktree directory is treated as an eject (defensive;
        logged at WARNING level).

        Args:
            member_ids: Ordered list of member task ids, anchor first.

        Returns:
            TrainStackResult(survivors, ejected, pre_stack_tips).
        """
        if not member_ids:
            return TrainStackResult(survivors=[], ejected=[])
        await self._stack_ledger().prune_orphans()

        anchor_id = member_ids[0]
        if not await self._shed_unlanded_base(f'{self.config.branch_prefix}{anchor_id}'):
            logger.warning(
                'stack_train_branches: abandoning formation — anchor %s is still '
                'stacked on an unlanded base, so every member merges solo',
                anchor_id,
            )
            return TrainStackResult(survivors=[], ejected=[anchor_id])
        survivors: list[str] = [anchor_id]
        ejected: list[str] = []
        pre_stack_tips: list[PreStackTip] = []
        last_good_id = anchor_id

        for member_id in member_ids[1:]:
            wt_path = self.worktree_base / member_id
            if not wt_path.is_dir():
                logger.warning(
                    'stack_train_branches: worktree %s not found for member %s — ejecting',
                    wt_path, member_id,
                )
                ejected.append(member_id)
                # Do not advance last_good_id — next member re-links onto last survivor.
                continue

            onto_branch = f'{self.config.branch_prefix}{last_good_id}'
            tip = await self._stack_member(wt_path, member_id, onto_branch)
            if tip is not None:
                survivors.append(member_id)
                pre_stack_tips.append(tip)
                last_good_id = member_id
            else:
                ejected.append(member_id)
                # Do not advance last_good_id.

        return TrainStackResult(
            survivors=survivors, ejected=ejected, pre_stack_tips=tuple(pre_stack_tips),
        )

    async def _stack_member(
        self, wt_path: Path, member_id: str, onto_branch: str,
    ) -> PreStackTip | None:
        """Stack *member_id*'s branch onto *onto_branch* from its own delta.

        Returns its restore point, or None when the member must be ejected:
        it could not be un-stacked from an earlier unlanded base, its tip
        could not be read before or after the rebase, or the rebase
        conflicted.  A member ejected after its rebase keeps its stack-base
        record, so its solo merge un-stacks it.
        """
        member_branch = f'{self.config.branch_prefix}{member_id}'
        if not await self._shed_unlanded_base(member_branch):
            return None
        pre_stack_sha = await self.resolve_branch_sha(member_branch)
        if pre_stack_sha is None:
            logger.warning(
                'stack_train_branches: ejecting %s — its tip did not resolve, '
                'so it would have no restore point',
                member_branch,
            )
            return None
        if not await self.rebase_onto_main(wt_path, onto=onto_branch):
            return None
        await self._record_stack_base(member_branch, onto_branch)
        stacked_sha = await self.resolve_branch_sha(member_branch)
        if stacked_sha is None:
            logger.warning(
                'stack_train_branches: ejecting %s — its tip did not resolve '
                'after stacking, so a restore could not tell its train\'s '
                'commits from later ones',
                member_branch,
            )
            return None
        return PreStackTip(member_id=member_id, sha=pre_stack_sha, stacked_sha=stacked_sha)

    async def _shed_unlanded_base(self, branch: str) -> bool:
        """Un-stack *branch* from any unlanded base; False (logged) when it still carries one."""
        earlier = await self.unstack_from_unlanded_base(branch)
        if earlier.stops_merge:
            logger.warning(
                'stack_train_branches: cannot un-stack %s — %s',
                branch, earlier.merge_block_reason(),
            )
            return False
        return True

    async def _record_stack_base(self, member_branch: str, onto_branch: str) -> None:
        base_sha = await self.resolve_branch_sha(onto_branch)
        if base_sha is None:
            logger.warning(
                'stack_train_branches: %s did not resolve after stacking %s '
                'onto it; no stack base recorded',
                onto_branch, member_branch,
            )
            return
        await self._stack_ledger().record(member_branch, base_sha)

    def _stack_ledger(self) -> StackBaseLedger:
        return StackBaseLedger(self.project_root, _run)

    async def stack_base_read(self, full_branch: str) -> StackBaseRead:
        """What the stack-base ledger says of *full_branch*: no record, its
        recorded base, or a failed read, which may hide a record."""
        return await self._stack_ledger().read(full_branch)

    async def restack_trial(self, full_branch: str, target: StackTarget) -> RestackTrial:
        """Would re-stacking *full_branch* from its recorded base onto
        *target* conflict?  Moves nothing.  UNKNOWN without a readable record
        or a resolvable tip."""
        record = await self.stack_base_read(full_branch)
        tip = await self.resolve_branch_sha(full_branch)
        if record.base is None or tip is None:
            return RestackTrial(
                RestackTrialOutcome.UNKNOWN,
                detail=f'{full_branch}: record {record.state} {record.detail}, tip {tip}',
            )
        return await branch_stack.restack_trial(
            _run, self.project_root, base=record.base, onto=target.commit, tip=tip,
        )

    async def forget_stack_bases(self, task_ids: Iterable[str]) -> None:
        """Drop the stack-base records of *task_ids*' branches, e.g. once
        their train has landed.  A failed delete is logged, not raised."""
        ledger = self._stack_ledger()
        for task_id in task_ids:
            await ledger.forget(f'{self.config.branch_prefix}{task_id}')

    async def unstack_from_unlanded_base(self, full_branch: str) -> UnstackResult:
        """Strip the commits of a never-landed stack base from *full_branch*.

        Reads the base recorded when the branch was stacked
        (``orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger``).
        No record, a base already on main, a vanished branch, or no foreign
        commits left: the record is cleared and the result is NOT_STACKED.
        Otherwise the branch's own delta is replayed onto main with
        ``git rebase --onto <main> <cut>`` inside the worktree that holds the
        branch, and only when that tree is clean.

        Never raises.  A failed git read, a dirty tree, no holding worktree or
        a rebase that fails without a conflicted path (a contended lock, say)
        is BLOCKED; a conflict in the branch's OWN delta is CONFLICT.  Both
        keep the record, and their ``merge_block_reason()`` attributes the
        stop to the base.
        """
        return await self._unstack_from(
            full_branch, await self._stack_ledger().base_of(full_branch),
        )

    async def _unstack_from(self, full_branch: str, base: str | None) -> UnstackResult:
        """:meth:`unstack_from_unlanded_base` from a record already read:
        *base* is the recorded base, None for no record."""
        if base is None:
            return UnstackResult(
                outcome=UnstackOutcome.NOT_STACKED,
                branch=full_branch,
                main_branch=self.config.main_branch,
            )
        ledger = self._stack_ledger()
        try:
            return await self._unstack_recorded(ledger, full_branch, base)
        except (branch_stack.StackInspectionError, WorktreeMissing) as exc:
            return UnstackResult(
                outcome=UnstackOutcome.BLOCKED,
                branch=full_branch,
                main_branch=self.config.main_branch,
                base=base,
                detail=str(exc),
            )

    async def unlanded_stack_base(self, full_branch: str) -> str | None:
        """The recorded stack base of *full_branch* when it is not on main, else None.

        A read-only check: it neither rewrites the branch nor clears the
        record, so a caller that must stay pure
        (orchestrator/src/orchestrator/merge_lane/worker.py::build_chain) can
        refuse a stacked branch instead of un-stacking it.  It is the
        conservative half of :meth:`unstack_from_unlanded_base`'s test: a git
        error counts as unlanded, and a stale record (the branch was already
        rebased off its base) still answers the base, so a stale record costs
        chain depth, never correctness.
        """
        base = await self._stack_ledger().base_of(full_branch)
        if base is None:
            return None
        landed = await self.is_ancestor_checked(base, self.config.main_branch)
        return None if landed is True else base

    async def own_delta_upstream(self, full_branch: str) -> str | None:
        """The ``<upstream>`` of a ``git rebase --onto <main> <upstream>`` that
        replays only *full_branch*'s own commits.

        Main, unless the branch still carries commits of an unlanded stack base
        (``orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger``);
        then the newest of those.  Read-only, unlike
        :meth:`unstack_from_unlanded_base`, so a successor stacked on the
        branch still finds its own commits above it.  None when the foreign
        prefix cannot be inspected; an unreadable record or tip answers main.
        """
        main = self.config.main_branch
        try:
            cut = await self.own_delta_cut(full_branch)
        except branch_stack.StackInspectionError as exc:
            logger.warning(
                'Cannot tell where %s\'s own delta starts above its stack base: %s',
                full_branch, exc,
            )
            return None
        if cut is None:
            return main
        logger.warning(
            '%s still carries commits of an unlanded stack base; '
            'its own delta starts above %s',
            full_branch, cut,
        )
        return cut

    async def own_delta_cut(self, full_branch: str) -> str | None:
        """The newest commit of an unlanded stack base that *full_branch*
        still carries below its own commits; None when it carries none (no
        record, a landed base, or no foreign prefix).  Read-only.  Raises
        ``branch_stack.StackInspectionError`` when that cannot be told."""
        base = await self._stack_ledger().base_of(full_branch)
        if base is None:
            return None
        return await self._foreign_cut(full_branch, base, await self.get_main_sha())

    async def restore_pre_stack_tip(self, tip: PreStackTip) -> TipRestore:
        """Put a stacked member's branch back on the tip it had before stacking.

        A compare-and-swap on the tip observed here: ``git update-ref`` moves
        the branch only if nothing moved it since, then the worktree holding
        it, if any, is reset to it, and the branch's stack-base record is
        forgotten, since it no longer carries that base.  Moves nothing when
        the branch is gone (MISSING), already there (UNCHANGED), on main
        (LANDED), or checked out with uncommitted changes (DIRTY); nor when it
        carries a commit its train did not stack, was moved by someone else
        or lost its worktree while this looked (MOVED).  A worktree that
        cannot be reset puts the branch back on the tip it was found on
        (RESET_FAILED).  Never raises.
        """
        branch = f'{self.config.branch_prefix}{tip.member_id}'
        try:
            return await self._swap_back_to(branch, tip)
        except WorktreeMissing as exc:
            return TipRestore(
                outcome=TipRestoreOutcome.MOVED, branch=branch,
                pre_stack_sha=tip.sha, found_sha=None, detail=str(exc),
            )

    async def _swap_back_to(self, branch: str, tip: PreStackTip) -> TipRestore:
        found = await self.resolve_branch_sha(branch)
        if found is None:
            outcome, wt, detail = TipRestoreOutcome.MISSING, None, ''
        elif found == tip.sha:
            outcome, wt, detail = TipRestoreOutcome.UNCHANGED, None, ''
        elif await self.is_ancestor(found, self.config.main_branch):
            outcome, wt, detail = TipRestoreOutcome.LANDED, None, ''
        else:
            outcome, wt, detail = await self._swap_unlanded_back(branch, tip, found)
        return TipRestore(
            outcome=outcome, branch=branch, pre_stack_sha=tip.sha,
            found_sha=found, worktree=wt, detail=detail,
        )

    async def _swap_unlanded_back(
        self, branch: str, tip: PreStackTip, found: str,
    ) -> tuple[TipRestoreOutcome, Path | None, str]:
        wt = await self._worktree_holding_branch(branch)
        refusal = await self._commits_its_train_did_not_stack(tip, found)
        if refusal:
            return TipRestoreOutcome.MOVED, wt, refusal
        if wt is not None and await self.has_uncommitted_work(wt):
            return TipRestoreOutcome.DIRTY, wt, f'worktree {wt} has uncommitted changes'
        ref = f'refs/heads/{branch}'
        rc, _, err = await _run(
            ['git', 'update-ref', ref, tip.sha, found], cwd=self.project_root,
        )
        if rc != 0:
            return TipRestoreOutcome.MOVED, wt, ' '.join(err.split())
        reset_error = await self._reset_worktree(wt) if wt is not None else ''
        if reset_error:
            return TipRestoreOutcome.RESET_FAILED, wt, await self._swap_ref_forward(
                ref, tip.sha, found, f'resetting worktree {wt} failed: {reset_error}',
            )
        await self._stack_ledger().forget(branch)
        return TipRestoreOutcome.RESTORED, wt, ''

    async def _commits_its_train_did_not_stack(self, tip: PreStackTip, found: str) -> str:
        """Why *found* may carry work its train did not stack, or ''.

        Neither main's commits nor rebased copies of the stacked ones count:
        the lane rebases a train's tip onto main in place.  A copy whose patch
        changed in that rebase counts as foreign, which only refuses.
        """
        if found == tip.stacked_sha:
            return ''
        rc, out, err = await _run(
            ['git', 'rev-list', '--right-only', '--cherry-pick',
             f'{tip.stacked_sha}...{found}', '--not', self.config.main_branch, '--'],
            cwd=self.project_root,
        )
        if rc != 0:
            return f'its commits since stacking could not be listed: {" ".join(err.split())}'
        if out.split():
            return f'carries commits its train did not stack: {", ".join(out.split())}'
        return ''

    async def _reset_worktree(self, wt: Path) -> str:
        """Bring *wt*'s index and files to its HEAD; the failure, or ''.
        A worktree deleted meanwhile needs no reset."""
        try:
            rc, _, err = await _run(['git', 'reset', '--hard'], cwd=wt)
        except WorktreeMissing:
            return ''
        return '' if rc == 0 else (' '.join(err.split()) or f'exit {rc}')

    async def _swap_ref_forward(self, ref: str, pre: str, found: str, why: str) -> str:
        """Put *ref* back from *pre* on *found*, where its worktree still is."""
        rc, _, err = await _run(['git', 'update-ref', ref, found, pre], cwd=self.project_root)
        if rc != 0:
            return f'{why}; putting {ref} back on {found} failed too: {" ".join(err.split())}'
        return f'{why}; {ref} is back on {found}'

    async def _foreign_cut(self, full_branch: str, base: str, main_sha: str) -> str | None:
        """Newest commit unlanded *base* put under *full_branch*'s own, or None."""
        tip = await self.resolve_branch_sha(full_branch)
        if tip is None or await self.is_ancestor(base, main_sha):
            return None
        return await foreign_commit_cut(
            _run, self.project_root, tip=tip, main_ref=main_sha, base=base,
        )

    async def _unstack_recorded(
        self, ledger: StackBaseLedger, full_branch: str, base: str,
    ) -> UnstackResult:
        main_sha = await self.get_main_sha()
        cut = await self._foreign_cut(full_branch, base, main_sha)
        if cut is None:
            await ledger.forget(full_branch)
            return UnstackResult(
                outcome=UnstackOutcome.NOT_STACKED,
                branch=full_branch,
                main_branch=self.config.main_branch,
            )
        return await self._rebase_off_base(
            ledger, full_branch, base=base, cut=cut, main_sha=main_sha,
        )

    async def _rebase_off_base(
        self,
        ledger: StackBaseLedger,
        full_branch: str,
        *,
        base: str,
        cut: str,
        main_sha: str,
    ) -> UnstackResult:
        verdict = functools.partial(
            UnstackResult,
            branch=full_branch,
            main_branch=self.config.main_branch,
            base=base,
            cut=cut,
            base_owners=await base_owners(_run, self.project_root, base),
        )
        wt = await self._worktree_holding_branch(full_branch)
        if wt is None:
            return verdict(
                outcome=UnstackOutcome.BLOCKED,
                detail=f'no worktree has {full_branch} checked out',
            )
        if await self.has_uncommitted_work(wt):
            return verdict(
                outcome=UnstackOutcome.BLOCKED,
                detail=f'worktree {wt} has uncommitted changes',
            )
        foreign_count = await self.get_rebase_distance(main_sha, cut)
        rebased = await rebase_own_delta(_run, wt, onto=main_sha, cut=cut)
        if rebased.conflicted_paths:
            return verdict(
                outcome=UnstackOutcome.CONFLICT,
                conflicted_paths=rebased.conflicted_paths,
                detail=rebased.stderr,
            )
        if not rebased.ok:
            return verdict(
                outcome=UnstackOutcome.BLOCKED,
                detail='git rebase --onto failed without a conflict: '
                + ' '.join(rebased.stderr.split()),
            )
        await ledger.forget(full_branch)
        result = verdict(outcome=UnstackOutcome.UNSTACKED)
        logger.warning(
            'Un-stacked %s from unlanded base %s (owners: %s): dropped %d '
            'foreign commit(s), own delta replayed onto %s',
            full_branch, base, ', '.join(result.base_owners) or 'none',
            foreign_count, self.config.main_branch,
        )
        return result

    async def materialize_member_solo(
        self,
        member_id: str,
        predecessor_ref: str,
        *,
        solo_prefix: str = '_solo-',
    ) -> WorktreeInfo | None:
        """Un-stack a train member's own delta onto current main.

        Creates an isolated ``<solo_prefix><member_id>`` branch starting at the
        member's current branch tip (``branch_prefix + member_id``) and checks
        it out in a new worktree at ``worktree_base / <solo_prefix><member_id>``.
        Then runs::

            git rebase --onto <main_branch> <predecessor_ref>

        inside that worktree, replaying only the commits between
        ``predecessor_ref`` and the member branch tip onto the current main
        HEAD.  This is the opposite of the cumulative stacking performed by
        ``stack_train_branches``: it extracts the member's *own* delta.

        On success returns a :class:`WorktreeInfo` whose *path* is the solo
        worktree directory and *base_commit* is the rebased tip SHA.  The
        caller is responsible for cleaning up the worktree via
        :meth:`cleanup_merge_worktree` when done.

        On rebase conflict (non-zero rc): aborts the rebase, removes the
        worktree and its temporary branch, and returns ``None``.  No dangling
        ``_solo-*`` worktrees or branches are left behind.

        Does NOT hold ``_merge_lock`` — runs outside the lock like
        ``rebase_onto_main`` and ``stack_train_branches``.

        Args:
            member_id: The member's task id (used to locate its branch/worktree).
            predecessor_ref: The ref that forms the base of the member's own
                commits — ``task/<predecessor_id>`` for non-anchors, or,
                for the anchor, :meth:`own_delta_upstream` of its branch.
            solo_prefix: Prefix for the temporary branch/worktree name.
                Defaults to ``'_solo-'``.

        Returns:
            WorktreeInfo on success, None on conflict.
        """
        member_branch = f'{self.config.branch_prefix}{member_id}'
        solo_name = f'{solo_prefix}{member_id}'
        solo_wt = self.worktree_base / solo_name
        solo_wt.parent.mkdir(parents=True, exist_ok=True)

        # Defensively pre-clean any stale solo artifacts for this member from a
        # prior crashed or un-torn-down attribution run.  A leaked _solo-<id>
        # branch/worktree from the previous attempt would make `git worktree add
        # -b _solo-<id>` fail (rc!=0) → materialize returns None → member is
        # mis-classified as 'unstackable'.  All three commands are best-effort
        # (we ignore their rc) — if there is nothing stale they are no-ops.
        await _run(['git', 'worktree', 'remove', str(solo_wt), '--force'],
                   cwd=self.project_root)
        await self._prune_registrations(context='materialize_member_solo')
        await _run(['git', 'branch', '-D', solo_name], cwd=self.project_root)

        # Create a temporary branch _solo-<member_id> starting at the member's
        # current tip and check it out in an isolated worktree.  Using -b with
        # the member branch as start-point avoids modifying the original branch.
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '-b', solo_name, str(solo_wt), member_branch],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                'materialize_member_solo: failed to create worktree %s for member %s: %s',
                solo_wt, member_id, err,
            )
            return None

        # Rebase the temporary branch's commits (predecessor_ref..HEAD) onto main.
        rc, _, err = await _run(
            ['git', 'rebase', '--onto', self.config.main_branch, predecessor_ref],
            cwd=solo_wt,
        )
        if rc != 0:
            await rebase_recovery.guarded_abort('rebase', solo_wt, _run)
            logger.info(
                'materialize_member_solo: rebase conflict for member %s '
                '(predecessor=%s): %s — cleaning up',
                member_id, predecessor_ref, err,
            )
            # Remove the worktree first, then delete the branch.
            rm_rc, _, rm_err = await _run(
                ['git', 'worktree', 'remove', str(solo_wt), '--force'],
                cwd=self.project_root,
            )
            if rm_rc != 0:
                logger.warning(
                    'materialize_member_solo: failed to remove worktree %s: %s',
                    solo_wt, rm_err,
                )
            del_rc, _, del_err = await _run(
                ['git', 'branch', '-D', solo_name],
                cwd=self.project_root,
            )
            if del_rc != 0:
                logger.warning(
                    'materialize_member_solo: failed to delete branch %s: %s',
                    solo_name, del_err,
                )
            return None

        # Resolve the rebased tip SHA.
        _, tip_sha_raw, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=solo_wt)
        tip_sha = tip_sha_raw.strip()

        logger.info(
            'materialize_member_solo: member %s un-stacked onto main, '
            'solo branch %s tip=%s worktree=%s',
            member_id, solo_name, tip_sha, solo_wt,
        )
        return WorktreeInfo(path=solo_wt, base_commit=tip_sha)

    async def delete_solo_branch(self, solo_branch: str) -> None:
        """Delete a bare ``_solo-<id>`` branch and prune any stale worktree entry.

        Companion to :meth:`materialize_member_solo`.  Called by
        ``_attribute_train_failure`` (and its tests) to tear down the temporary
        solo branch after a passer has been landed (or when the all-pass
        interaction case land-nothing branch is taken).

        Unlike :meth:`cleanup_worktree`, this method operates on the BARE
        branch name (e.g. ``_solo-b2``) — **NOT** prefixed with
        ``config.branch_prefix`` — because the solo branch is created without
        the prefix by :meth:`materialize_member_solo`.

        Best-effort / never-raises: non-zero rc from either git command is
        logged as a warning and ignored, mirroring the
        :meth:`cleanup_merge_worktree` never-raise contract.

        Args:
            solo_branch: Bare solo branch name (e.g. ``'_solo-b2'``).
        """
        # Prune first so that a removed (but not yet pruned) worktree entry
        # does not keep git from deleting the branch. Failure/refusal is
        # logged by the chokepoint itself (context-tagged 'delete_solo_branch').
        await self._prune_registrations(context='delete_solo_branch')

        del_rc, _, del_err = await _run(
            ['git', 'branch', '-D', solo_branch], cwd=self.project_root,
        )
        if del_rc != 0:
            logger.warning(
                'delete_solo_branch: failed to delete branch %s: %s',
                solo_branch, del_err,
            )
        else:
            logger.debug('delete_solo_branch: deleted %s', solo_branch)

    async def is_ancestor_checked(
        self, ancestor: str, descendant: str,
    ) -> bool | None:
        """True if *ancestor* is an ancestor of *descendant*, False if not, None on a git error."""
        rc, _, _ = await _run(
            ['git', 'merge-base', '--is-ancestor', ancestor, descendant],
            cwd=self.project_root,
        )
        if rc == 0:
            return True
        if rc == 1:
            return False
        return None

    async def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Return True if *ancestor* is an ancestor of *descendant*."""
        return (await self.is_ancestor_checked(ancestor, descendant)) is True

    async def merge_base_with_main(self, ref: str) -> str | None:
        """Return *ref*'s FORK POINT from ``config.main_branch``, or None.

        "Where did this branch leave main?" while *ref* is still outside
        main's history.  For a ref already on main the answer is *ref* itself.

        None on any git failure or an unresolvable ref — callers must treat it
        as "no baseline available" and degrade, never substitute a guess.
        """
        rc, out, _ = await _run(
            ['git', 'merge-base', self.config.main_branch, ref],
            cwd=self.project_root,
        )
        if rc != 0 or not out.strip():
            return None
        return out.strip()

    async def branch_content_in_main(self, branch: str) -> bool:
        """Return True iff every file *branch* touched is byte-identical on main.

        Companion check to :meth:`is_ancestor` for landings that are NOT
        ancestors of main — squashed, rebased, or manually-applied commits
        whose content nonetheless matches what *branch* set out to change.
        Computes ``changed = git diff --name-only <merge-base> <branch>``
        (the branch's own changed files vs its base) and returns whether
        ``git diff --quiet <main> <branch> -- <changed...>`` reports no
        difference — i.e. main already carries identical content for every
        one of those paths.

        Returns False (never raises) when:
        - the merge-base cannot be resolved (git error);
        - *branch* has zero commits beyond its base (``changed`` is empty —
          the degenerate/no-work guard; an empty pathspec diff would
          trivially report "no difference" and false-positive); or
        - any changed file differs between main and *branch*.

        Fail-safe by construction: only an rc==0 ``git diff --quiet`` counts
        as "content already landed" — any other git error also falls through
        to False, so this primitive never claims a landing on doubt.

        **Path-quoting caveat**: like :meth:`commit_effect_present_in_main`,
        the ``--name-only`` diff above is read without ``-z``/``-c
        core.quotePath=false``, so a changed path containing non-ASCII (or
        otherwise "unusual") bytes comes back quoted and then fails to
        match itself as a ``--`` pathspec on the follow-up ``diff --quiet``
        call — an empty/mismatched pathspec makes that call report "no
        difference" (rc == 0) rather than erroring, i.e. a FALSE POSITIVE
        for "content already landed" rather than the intended fail-safe
        False. Not hardened here; :meth:`commit_effect_present_in_main`
        carries the ``-z``/``core.quotePath=false`` fix (task 2500
        amendment) and empirically confirms this exact failure mode.

        **Accepted risk — coincidental match on incomplete work**: this
        primitive only compares the files *branch* has touched so far
        against its own merge-base, not the task's full intended scope.  A
        branch that is genuinely mid-task (e.g. it has only gotten around to
        one of several files it will eventually touch) can still return True
        here if that one file happens to already match main's independent
        content — main receiving the same change for unrelated reasons, or
        the branch itself having reverted the file back to match main.  This
        is a deliberate tradeoff so this primitive can catch real
        squash/rebase/manually-applied landings that are NOT ancestors of
        main; callers that need stronger evidence before treating a landing
        as authoritative should additionally require a task-citing commit on
        main (see ``Harness._already_landed_dispatch_gate``, which anchors on
        such a citation when one is present).
        """
        rc, merge_base, _ = await _run(
            ['git', 'merge-base', self.config.main_branch, branch],
            cwd=self.project_root,
        )
        if rc != 0 or not merge_base:
            return False
        rc, changed_out, _ = await _run(
            ['git', 'diff', '--name-only', merge_base, branch],
            cwd=self.project_root,
        )
        if rc != 0:
            return False
        changed = [f for f in changed_out.strip().splitlines() if f.strip()]
        if not changed:
            return False
        rc, _, _ = await _run(
            ['git', 'diff', '--quiet', self.config.main_branch, branch, '--', *changed],
            cwd=self.project_root,
        )
        return rc == 0

    async def net_diff_is_empty(
        self, upstream: str, head: str, *, probe: dict[str, Any] | None = None,
    ) -> bool | None:
        """Does *head* contribute any NET change relative to its fork from *upstream*?

        Answers the "no-op landing" question (task 4647, PRD
        landed-not-done-recovery, Open question 2): a branch whose commits are
        all real work but whose combined effect is nothing — added then
        removed, or reverted within the branch — produces a genuine merge
        marker on main while delivering no deliverable.  That is the task-1175
        shape, and stamping it ``done`` records a task as delivered when
        nothing shipped.

        The computation is ``merge-base(upstream, head)..head``.  The PRD
        Contract states the formula as ``merge-base(first_parent, tip)..tip``;
        that is the SPECIAL CASE ``upstream = first_parent(head)``, which a
        caller asking about a merge commit's own contribution passes directly.
        The general ``(upstream, head)`` form is the one implemented because a
        task branch's no-op question is about the BRANCH's net contribution to
        main, not about its last commit's.

        **TRI-STATE, deliberately, and never collapsed to a bool.** ``None``
        means "could not be determined" — an unresolvable ref, an unreadable
        commit, or two histories with no common ancestor.  A bool return would
        force every git failure into one of the two answers about the TASK:
        ``False`` would read as "the branch has real content" and ``True`` as
        "the task delivered nothing", both of them a broken detector silently
        re-decided as a fact.  ``branch_work_landed`` maps ``None`` to
        ``LandingReason.git_error`` for exactly this reason.

        ``git diff --quiet`` is used rather than ``--name-only``: the answer is
        a yes/no, so no file list — and in a large landing no ~300-path set —
        is ever materialised.  That also sidesteps the path-quoting hazard
        :meth:`branch_content_in_main` documents below (it is NOT hardened with
        ``-z`` / ``core.quotePath=false``, so a non-ASCII path can be
        misparsed); a predicate that never builds a path list cannot have the
        bug at all.

        Contrast :meth:`branch_content_in_main` (the byte-identity containment
        predicate, whose final ``git diff --quiet`` leg asks "are the touched
        paths identical between branch and main *right now*"): that question
        DECAYS — any later commit touching those paths flips it — whereas this
        one asks only about the branch's own two endpoints and is unaffected by
        anything that happens on main afterwards.

        Args:
            upstream: The ref the branch forked from (a branch name or a sha).
            head: The branch tip (or any commit-ish) whose net contribution is
                in question.
            probe: Optional out-parameter.  When given, structured facts are
                written into it for the caller's escalation body —
                ``net_diff_head_parents`` (the head commit's parent shas, so a
                reader can see whether the tip is a merge without re-running
                git) and ``net_diff_merge_base``.  Optional so a caller that
                only wants the answer need not construct a dict.

        Returns:
            ``True`` when the net diff is empty, ``False`` when it is not, and
            ``None`` when it could not be determined.
        """
        # Head's parents, via the same inline `rev-list --parents -n 1` idiom
        # _probe_commit_effect uses (there is no named get_commit_parents
        # helper).  Its combined rc/empty-output guard is kept verbatim; where
        # the original maps it to failure='unresolvable_commit', this maps it
        # to the tri-state None.  This also doubles as head's resolvability
        # check, so an unresolvable head never reaches merge-base.
        rc, parents_out, _ = await _run(
            ['git', 'rev-list', '--parents', '-n', '1', head],
            cwd=self.project_root,
        )
        if rc != 0 or not parents_out:
            return None
        parents = parents_out.split()[1:]
        if probe is not None:
            probe['net_diff_head_parents'] = parents

        rc, merge_base, _ = await _run(
            ['git', 'merge-base', upstream, head],
            cwd=self.project_root,
        )
        merge_base = merge_base.strip()
        if rc != 0 or not merge_base:
            # An unresolvable upstream and two disconnected root histories are
            # both indeterminate, not "not a no-op".
            return None
        if probe is not None:
            probe['net_diff_merge_base'] = merge_base

        rc, _, _ = await _run(
            ['git', 'diff', '--quiet', merge_base, head],
            cwd=self.project_root,
        )
        if rc == 0:
            return True
        if rc == 1:
            return False
        # git reserves rc 0/1 for "no differences" / "differences"; anything
        # else is an error, and an error is not an answer.
        return None

    async def landing_merge_for(self, head: str, upstream: str) -> str | None:
        """The MERGE COMMIT on *upstream* that brought *head* in, or None.

        The oldest merge commit on the ANCESTRY PATH from *head* to
        *upstream* — i.e. the first merge that has *head* as an ancestor.
        Exists for one caller: :func:`~orchestrator.merge_lane.landing_evidence.
        branch_work_landed`'s no-op guard, in the case where *head* is ALREADY
        an ancestor of *upstream*.

        **Why that case needs a different question.** The no-op guard asks
        "does this branch contribute any net change relative to where it
        forked?", and its natural baseline is ``merge-base(upstream, head)``.
        Once the branch has merged, that formula DEGENERATES: *head* is an
        ancestor of *upstream*, so the merge base IS *head* and the diff is
        empty for EVERY landed branch — a landed task would be reported as a
        no-op landing and re-dispatched forever, which is the precise defect
        the landed-not-done PRD exists to fix.  Given this merge, the guard can
        instead ask the PRD Contract's LITERAL form,
        ``merge-base(first_parent, tip)..tip`` — "did this merge change
        anything relative to main as it stood immediately before it?" — which
        is well-defined after the fact and answers the same question.

        ``--ancestry-path`` keeps only descendants of *head* that are ancestors
        of *upstream*, excluding an unrelated merge landed in the same window.
        ``--topo-order`` makes "oldest" TOPOLOGICAL: rev-list's default order
        is COMMIT DATE, which ``--reverse`` merely flips, so a skewed or tied
        date can put a later merge first (``orchestrator/tests/test_group_merge_candidate_ordering.py``).

        Returns ``None`` when there is no such merge — a fast-forward or
        rebase landing leaves none — and also on any git failure.  The two are
        deliberately NOT distinguished here because the sole caller treats
        both identically (it declines to answer the no-op question rather than
        guessing), and it re-probes repo health itself before deciding whether
        a refusal is ``not_landed`` or ``git_error``.
        """
        rc, out, _ = await _run(
            ['git', 'rev-list', '--topo-order', '--ancestry-path', '--merges',
             '--reverse', f'{head}..{upstream}'],
            cwd=self.project_root,
        )
        if rc != 0 or not out.strip():
            return None
        return out.split()[0]

    async def describe_commit_effect_in_main(
        self, commit_sha: str,
    ) -> CommitEffectProbe:
        """Return a :class:`CommitEffectProbe` for *commit_sha* vs main HEAD.

        The single implementation of the FIX 1′ effect check (task 2500 /
        2675 / 3116).  :meth:`commit_effect_present_in_main` is a one-line
        wrapper returning this probe's ``present``, so the boolean verdict
        and the diagnostics that explain it cannot drift apart.

        Companion check to :meth:`is_ancestor` for the found_on_main
        post-hoc-revert blind spot (task 2500): a cited commit can remain
        an ancestor of main forever — ancestry is immutable history — even
        after a LATER commit on main changes exactly the paths it touched.
        ``is_ancestor`` alone cannot see that the commit's own effect is
        gone from current HEAD.

        Resolves *commit_sha*'s parents via ``git rev-list --parents -n 1
        <commit_sha>`` and branches on parent count:

        - **Merge commit** (2+ parents; task 2675 FIX 1′) — the old plain
          ``diff-tree`` touched-set is empty by git's own default
          behavior for merge commits, which used to make this primitive
          return True *unconditionally* for every merge.  Task 1175's
          ``Merge task/1175 into main`` marker was read that way, but it
          was not a revert: its branch had an empty net diff, so nothing
          was ever on main to remove, and the old code still said True.
          This probe catches that shape through its empty-touched-set
          fail-safe, the ``'empty_branch_merge'`` failure on
          :class:`CommitEffectProbe`.
          ``docs/prds/landed-not-done-recovery.md`` §"The revert
          measurement" has the measurement, and
          ``plans/found-on-main-provenance-integrity-prd.md`` calls the
          event a re-derivation clobber.  Instead this
          diffs EVERY non-first parent's (each merged branch's) content
          against current main, requiring ALL of them to still be present
          (task 2675 amendment — octopus-merge safety, so a later revert
          of a third-or-later parent's deliverable cannot silently read
          as effect-present): for each ``other_parent`` in
          ``parents[1:]``, ``merge_base = git merge-base <parents[0]>
          <other_parent>`` (that parent's FORK POINT — stable regardless
          of later main history; **CRITICAL**: this must be
          ``merge-base(first_parent, other_parent)``, NOT
          ``merge-base(main, other_parent)`` — because the merge commit
          is itself an ancestor of main in the found_on_main scenario,
          ``merge-base(main, other_parent)`` collapses to
          ``other_parent`` and yields an empty, useless diff), then
          ``touched = git -c core.quotePath=false diff --name-only -z
          <merge_base> <other_parent>`` (the paths that parent introduced
          since its fork point), and finally which of those paths still
          differ between ``<other_parent>`` and main.  For an ordinary
          two-parent merge this is exactly one iteration.

        - **Non-merge commit** (root or single-parent) — UNCHANGED from
          prior behavior (task 2500): ``touched = git -c
          core.quotePath=false diff-tree --no-commit-id --name-only -r
          -z <commit_sha>`` (the commit's own diff against its sole
          parent) and, when non-empty, which of those paths still differ
          from main.

        ``anchor_sha`` records WHICH commit the comparison ran against —
        *commit_sha* itself on the non-merge branch, and on the merge
        branch the non-first parent under examination: the FAILING parent
        when one fails (the per-parent check short-circuits on the first
        failure, so an octopus merge requires EVERY parent to pass), and
        the LAST parent checked on success.  A merge citation's effect is
        judged against a parent rather than against the sha the caller
        passed, and an escalation naming paths from the wrong commit is
        worse than one naming none.

        The terminal comparison is ``git -c core.quotePath=false diff
        --name-only -z <anchor> <main> -- <touched...>`` rather than the
        ``diff --quiet`` this check used before task 3116.  That is a
        strict fidelity improvement, not just plumbing: ``--quiet``'s
        ``rc != 0`` folded rc==1 (paths genuinely differ) and rc>1 (git
        errored) into one indistinguishable False even though the
        docstring claimed to separate them.  ``'paths_diverged'`` vs
        ``'diff_failed'`` makes that claim true, and the same call yields
        the diverged path list for free.

        ``-z`` + ``core.quotePath=false`` together make every path list
        byte-faithful for any filename, including non-ASCII or
        newline-containing ones — see the path-quoting caveat on
        :meth:`branch_content_in_main`, which shares this primitive's
        underlying merge-base/diff pattern but not yet this hardening.
        The hardening applies to the OUTPUT parsing as well as the
        touched-set stage: a git-quoted path rendered into an escalation
        is a diagnostic that misleads.

        Returns ``present=True`` (path-based revert detection
        inapplicable) when the commit is non-merge and its own touched-set
        is empty — a genuinely empty ordinary commit.  This deliberately
        preserves prior mark-done behavior for that case (task 2500).

        Every other non-present outcome carries a ``failure`` code; see
        :class:`CommitEffectProbe` for the exhaustive vocabulary and for
        which codes populate ``diverged_paths``.  The direction is
        fail-safe throughout — never claim an effect is present on doubt.

        **Memoized on (commit_sha, main_sha)** (task 3116 b5).  Cost is a
        first-class constraint on the part-(b) semantics, not an
        afterthought: byte-identity was ONE ``git diff --quiet``, whereas
        line survival needs a blob read plus a set comparison PER TOUCHED
        PATH.  The cheap check cannot be kept as a fast path either — the
        full corpus measured 94.9% of merges failing byte-identity while
        their deliverables sit intact at main — so the expensive path is
        now the COMMON path, re-run for every landing candidate on every
        ``idle_poll_secs`` (15s) dispatch tick.

        The KEY is the correctness core.  main HEAD is what a probe is
        measured AGAINST, so an advance is exactly the event that can
        change the answer; a ``commit_sha``-only key would freeze a stale
        verdict across it, which is strictly worse than no memo at all.
        Keying on the pair makes a HEAD advance invalidate every entry by
        construction.  main's sha is resolved ONCE at entry and used both
        as the key component and as the comparison target passed down the
        whole check, so there is no window in which the value cached and
        the HEAD it is filed under disagree — a same-process advance
        mid-probe simply produces a value filed under the sha it was
        actually measured against.

        A warm hit still costs one ``git rev-parse`` — the memo cannot
        know whether HEAD moved without asking — against the cold path's
        (1 + paths × 2) or so invocations.

        Failures that report a SUBPROCESS problem rather than a repository
        fact (:data:`_EFFECT_PROBE_TRANSIENT_FAILURES`) are NEVER cached;
        see that constant for why caching one is a guaranteed spurious
        dispatch rather than a stale read.  The memo is per-instance —
        never a module global, which would outlive a config change and
        answer for a repository it never measured — and bounded by
        :data:`_EFFECT_PROBE_MEMO_MAX_ENTRIES`.
        """
        main_sha = await self.get_main_sha()
        if not main_sha:
            # No HEAD to compare against, and no key to file a result under.
            return CommitEffectProbe(present=False, failure='main_sha_unresolved')
        memo = self._effect_probe_memo
        # Every live entry shares one main sha (this rule is what keeps that
        # true), so a single sample decides whether the whole memo is stale.
        sample = next(iter(memo), None)
        if sample is not None and sample[1] != main_sha:
            memo.clear()
        cached = memo.get((commit_sha, main_sha))
        if cached is not None:
            return cached
        probe = await self._probe_commit_effect(commit_sha, main_sha)
        if probe.failure not in _EFFECT_PROBE_TRANSIENT_FAILURES:
            if len(memo) >= _EFFECT_PROBE_MEMO_MAX_ENTRIES:
                # Insertion-ordered: drop the oldest entry at this HEAD.
                del memo[next(iter(memo))]
            memo[commit_sha, main_sha] = probe
        return probe

    async def _probe_commit_effect(
        self, commit_sha: str, main_sha: str,
    ) -> CommitEffectProbe:
        """Uncached body of :meth:`describe_commit_effect_in_main`.

        See there for the semantics, the failure vocabulary and the memo
        this sits behind.  Split out so that every one of the early returns
        below is filed in the memo by one piece of code rather than each
        having to remember to — and so the memo layer reads as one page.

        *main_sha* is the RESOLVED sha of the main branch, not the branch
        name: it is the memo key's second component, so the comparison must
        run against exactly that commit for the cached value to mean what
        its key says.
        """
        rc, parents_out, _ = await _run(
            ['git', 'rev-list', '--parents', '-n', '1', commit_sha],
            cwd=self.project_root,
        )
        if rc != 0 or not parents_out:
            return CommitEffectProbe(present=False, failure='unresolvable_commit')
        parents = parents_out.split()[1:]

        if len(parents) >= 2:
            # Merge commit (task 2675 FIX 1′): check EVERY non-first
            # parent's (each merged branch's) content — the paths it
            # touched since its fork point — against current main HEAD.
            # For an ordinary two-parent merge this is exactly one
            # iteration (byte-identical to the original second-parent-only
            # check); for an octopus merge (3+ parents) ALL parents must
            # pass, else a later revert of a third-or-later parent's
            # deliverable would silently read as effect-present (task 2675
            # amendment — the octopus blind spot).  Touched paths MUST
            # derive from merge-base(first_parent, other_parent), NOT
            # merge-base(main, other_parent) — see the docstring above.
            first_parent = parents[0]
            last_probe = CommitEffectProbe(present=True, anchor_sha=parents[-1])
            for other_parent in parents[1:]:
                rc, merge_base, _ = await _run(
                    ['git', 'merge-base', first_parent, other_parent],
                    cwd=self.project_root,
                )
                if rc != 0 or not merge_base:
                    return CommitEffectProbe(
                        present=False,
                        anchor_sha=other_parent,
                        failure='merge_base_unresolved',
                    )
                rc, touched_out, _ = await _run(
                    [
                        'git', '-c', 'core.quotePath=false',
                        'diff', '--name-only', '-z', merge_base, other_parent,
                    ],
                    cwd=self.project_root,
                )
                if rc != 0:
                    return CommitEffectProbe(
                        present=False,
                        anchor_sha=other_parent,
                        failure='touched_enumeration_failed',
                    )
                touched = [f for f in touched_out.split('\0') if f]
                if not touched:
                    # Empty branch merge — no deliverable to confirm; fail-safe.
                    return CommitEffectProbe(
                        present=False,
                        anchor_sha=other_parent,
                        failure='empty_branch_merge',
                    )
                probe = await self._compare_touched_paths_to_main(
                    other_parent, touched, merge_base, main_sha,
                )
                if not probe.present:
                    return probe
                last_probe = probe
            # Return the LAST parent's probe rather than a freshly minted
            # present=True, so the survival facts that JUSTIFY the verdict
            # travel with it — a bare True would strand the escalation
            # formatter with nothing to render and silently re-create the
            # says-THAT-but-not-WHY defect this task exists to fix.  For an
            # ordinary two-parent merge (effectively all of them) the loop
            # runs exactly once, so these facts are exact; for an octopus
            # merge they describe the last parent checked, which is also what
            # ``anchor_sha`` names.  Every parent passed either way.
            return last_probe

        # Non-merge (root or single-parent) commit: unchanged existing logic.
        rc, touched_out, _ = await _run(
            [
                'git', '-c', 'core.quotePath=false',
                'diff-tree', '--no-commit-id', '--name-only', '-r', '-z', commit_sha,
            ],
            cwd=self.project_root,
        )
        if rc != 0:
            return CommitEffectProbe(
                present=False,
                anchor_sha=commit_sha,
                failure='touched_enumeration_failed',
            )
        touched = [f for f in touched_out.split('\0') if f]
        if not touched:
            return CommitEffectProbe(present=True, anchor_sha=commit_sha)
        # Root commits have an empty touched set and returned above, so the
        # empty-tree base is a defensive fallback rather than a live path.
        return await self._compare_touched_paths_to_main(
            commit_sha, touched, parents[0] if parents else _EMPTY_TREE_SHA, main_sha,
        )

    async def _anchor_diff_lines(
        self, base_sha: str, anchor_sha: str, path: str,
    ) -> tuple[list[str], list[str]] | None:
        """Return (added, removed) non-blank lines for *path* between base and anchor.

        Both directions come from ONE diff invocation: the survival path needs
        the added lines and the vacuous arm (task 3116 b3) needs the removed
        ones, and computing them separately would double the subprocess cost
        of the check's hottest stage for no benefit.

        Run once per touched path rather than once per branch with the file
        headers parsed out of a combined diff.  That is deliberate: *path*
        goes through as its own argv element, so a filename containing a
        newline (or anything else that would wreck ``+++ b/<path>`` header
        parsing) cannot desynchronise the attribution of lines to files.  The
        touched list this iterates already came from a ``-z`` enumeration and
        is authoritative; nothing here re-parses a path out of git's output.

        Lines are classified by HUNK STATE — header until the first ``@@``,
        content after it — and never by raw ``+++``/``---`` prefix.  Under
        ``--unified=0`` a content line carries exactly one prefix column, so
        text of its own beginning with ``++`` or ``--`` is indistinguishable
        from a file header by prefix alone; see the inline note at the loop
        for the false-accept that cost.

        Lines are returned STRIPPED, and blank ones dropped.  Two reasons,
        both load-bearing.  (1) :func:`_run` applies ``.strip()`` to the whole
        captured stdout, so exact-text matching would silently mangle the
        leading whitespace of a file's first line and the trailing whitespace
        of its last — comparing stripped text sidesteps that artifact instead
        of quietly mis-measuring at file edges.  (2) Survival should be
        insensitive to pure RE-INDENTATION: wrapping a block in an ``if`` or a
        ``try`` preserves the deliverable completely, and a rule that called
        that a revert would re-introduce the false-positive class this task
        exists to remove.  The effect is monotone — stripping can only ever
        RAISE a survival ratio — so every acceptance anchor that passed under
        the recorded measurement still passes.

        Returns None when git itself errored OR when its output was not
        UTF-8 decodable, which callers must treat as fail-safe (never as
        "nothing was added").
        """
        try:
            rc, out, _ = await _run(
                [
                    'git', '-c', 'core.quotePath=false',
                    'diff', '--unified=0', base_sha, anchor_sha, '--', path,
                ],
                cwd=self.project_root,
            )
        except UnicodeDecodeError:
            # A file with no NUL bytes but non-UTF-8 content (a latin-1 text
            # fixture, say) is TEXT to git, so `git diff` emits its raw bytes
            # and :func:`_run`'s strict ``.decode()`` raises.  Fail-safe like
            # every other git failure here — None routes to `diff_failed` and
            # present=False.  Without this the exception escapes through
            # commit_effect_present_in_main and validate_landing_evidence
            # into the dispatch gate.  :meth:`_main_line_counts` guards the
            # identical call for the identical reason.
            return None
        if rc != 0:
            return None
        added: list[str] = []
        removed: list[str] = []
        # Classify by HUNK STATE, never by raw prefix.  Under `--unified=0`
        # every content line carries exactly ONE '+'/'-' column, so a line
        # whose own text begins with '++' renders as '+++...' and one
        # beginning with '--' renders as '---...' — indistinguishable from
        # the '+++ b/<path>' / '--- a/<path>' file headers by prefix alone.
        # Discarding those as headers silently dropped real content: C/C++
        # `++i;`, SQL/Lua/Haskell `--` comments, TOML `+++` front matter and
        # .patch fixtures all hit it.  Worse, the loss was ASYMMETRIC — a
        # revert of exactly those lines went unseen, so a half-reverted
        # deliverable measured 1.0 survival and read as a clean landing.
        # That is a false ACCEPT on the post-hoc revert class this check
        # exists to catch, the one direction it must never take.
        #
        # Everything before the first '@@' is header; after it, a leading
        # '+'/'-' at column 0 is always content.  A binary path yields
        # "Binary files ... differ" with no hunk at all and so contributes
        # NEITHER, routing it to the vacuous arm exactly as before.
        in_hunk = False
        for line in out.split('\n'):
            if line.startswith('diff --git '):
                # Rename detection can emit a second file block even under a
                # single pathspec; re-arm so its headers are not read as body.
                in_hunk = False
                continue
            if line.startswith('@@'):
                in_hunk = True
                continue
            if not in_hunk or not line:
                continue
            if line.startswith('+'):
                body = line[1:].strip()
                if body:
                    added.append(body)
            elif line.startswith('-'):
                body = line[1:].strip()
                if body:
                    removed.append(body)
        return added, removed

    async def _batch_added_line_counts(
        self, base_sha: str, anchor_sha: str, paths: list[str],
    ) -> dict[str, int] | None:
        """Added-line counts for *paths* in TWO subprocesses instead of N.

        Only ever called for the paths that did NOT diverge from main
        (amendment pass, review finding).  Those paths need nothing but their
        added-line COUNT: their survival ratio is 1.0 by construction, and the
        vacuous arm cannot fail for them either — ``diff --name-only <anchor>
        <main>`` reporting nothing means the trees agree at that path, so
        either it is absent on both sides (the anchor's deletion still holds)
        or the blob oids match, and :meth:`_vacuous_path_survives` returns
        True on both of those branches without consulting a line at all.
        Issuing the per-path ``git diff`` for them anyway cost ~5 subprocesses
        each (1 diff, plus 4 existence/oid reads for a vacuous one) on what
        the docstrings above correctly call the COMMON path, re-run for every
        landing candidate on every 15s dispatch tick.  A clean landing that
        touches 200 files with 3 diverged paid ~985 of them for nothing.

        NOT ``--numstat``, which would be one call rather than two: numstat
        counts BLANK added lines, which :meth:`_anchor_diff_lines` drops.  A
        fully-surviving path contributes ``(n, n)`` to the aggregate, so
        inflating ``n`` pulls the ratio toward 1.0 — a calibration shift in
        the false-ACCEPT direction, against thresholds measured under the
        non-blank rule.  This reads the same ``--unified=0`` patch the
        per-path path reads, with the same hunk-state classifier, so the
        counts are IDENTICAL by construction rather than approximately equal.

        Attribution is by ORDER, never by name: file blocks come back in the
        same order as ``--name-only -z``'s authoritative path list, so no
        pathname is ever parsed out of patch text — the desync hazard
        :meth:`_anchor_diff_lines` avoids by scoping one diff per path is
        avoided here by not reading names at all.

        Returns None — meaning "fall back to the per-path reads" — on any git
        failure, on a non-UTF-8 patch, on a block/path count mismatch, or when
        the returned path set differs from the requested one.  That last guard
        matters: restricting the pathspec to the whole clean set can let git
        pair a rename it could not see per-path, collapsing two requested
        paths into one block.  Every one of these is a fall-back to the slower
        but definitive path, never a fabricated count.
        """
        rc, order_out, _ = await _run(
            [
                'git', '-c', 'core.quotePath=false',
                'diff', '--name-only', '-z', base_sha, anchor_sha, '--', *paths,
            ],
            cwd=self.project_root,
        )
        if rc != 0:
            return None
        ordered = [f for f in order_out.split('\0') if f]
        if set(ordered) != set(paths) or len(ordered) != len(paths):
            return None
        try:
            rc, patch_out, _ = await _run(
                [
                    'git', '-c', 'core.quotePath=false',
                    'diff', '--unified=0', base_sha, anchor_sha, '--', *paths,
                ],
                cwd=self.project_root,
            )
        except UnicodeDecodeError:
            return None
        if rc != 0:
            return None
        counts: list[int] = []
        added = 0
        in_hunk = False
        started = False
        for line in patch_out.split('\n'):
            if line.startswith('diff --git '):
                # A new file block: bank the previous one and re-arm.  Under
                # `--unified=0` every in-hunk content line carries a '+'/'-'
                # column, so this prefix at column 0 is unambiguously a header.
                if started:
                    counts.append(added)
                started, added, in_hunk = True, 0, False
                continue
            if not started:
                continue
            if line.startswith('@@'):
                in_hunk = True
                continue
            if not in_hunk or not line:
                continue
            if line.startswith('+') and line[1:].strip():
                added += 1
        if started:
            counts.append(added)
        if len(counts) != len(ordered):
            return None
        return dict(zip(ordered, counts, strict=True))

    async def _path_exists_at(self, rev: str, path: str) -> bool:
        """True iff *path* resolves to a blob at *rev*."""
        rc, _, _ = await _run(
            ['git', 'cat-file', '-e', f'{rev}:{path}'], cwd=self.project_root,
        )
        return rc == 0

    async def _blob_oid_at(self, rev: str, path: str) -> str | None:
        """Return *path*'s blob oid at *rev*, or None if it does not resolve."""
        rc, out, _ = await _run(
            ['git', 'rev-parse', f'{rev}:{path}'], cwd=self.project_root,
        )
        return out.strip() if rc == 0 and out.strip() else None

    async def _vacuous_path_survives(
        self, anchor_sha: str, path: str, removed: list[str], main_sha: str,
    ) -> bool:
        """Decide a ZERO-ADDED-LINES path's survival (task 3116 b3).

        An added-lines-survive test is trivially true for these paths, so
        without this arm the whole class — pure line deletions, file removals,
        renames, binaries, mode changes — is a silent no-op, which is the
        task-1175 clobber this gate exists to prevent.  Corpus rate: 0.53%.

        Each shape is decided by the mechanism that actually applies to it,
        because the wrong mechanism gives a WRONG answer rather than no
        answer.  A content-preserving rename is the sharp example: the lines
        are identical on both sides of the move, so a line-set test still
        reports "survived" after the rename has been undone.  Only presence
        and blob identity can see that.

        - **Path deleted by the anchor** — survives iff still absent at main.
          Resurrecting a file the deliverable removed is a genuine revert.
        - **Path present at anchor and main with the SAME blob oid** —
          survives, byte for byte.  One mechanism covers renames, binaries,
          content-identical moves and pure mode changes.
        - **Blob differs, and the anchor removed lines here** — survives iff
          those removed lines are still absent from main's line-set.

        Removed-line absence is used HERE AND ONLY HERE, never as a global
        conjunct on the survival path (b4): corpus-wide only 73.0% of removed
        lines are still absent, and merge 3640 has 18 of its 45 removed lines
        present again at main by short-common-line coincidence, so a global
        conjunct would reject a motivating case.

        Anything else — the blob differs with nothing measurable to check, as
        for a clobbered binary — is fail-safe False.  Never a fabricated True.
        """
        at_anchor = await self._path_exists_at(anchor_sha, path)
        at_main = await self._path_exists_at(main_sha, path)
        if not at_anchor:
            # The anchor DELETED this path; the effect is the absence.
            return not at_main
        if not at_main:
            return False
        anchor_oid = await self._blob_oid_at(anchor_sha, path)
        main_oid = await self._blob_oid_at(main_sha, path)
        if anchor_oid is not None and anchor_oid == main_oid:
            return True
        if removed:
            main_lines = await self._main_line_counts(path, main_sha)
            if main_lines is None:
                return False
            return not any(line in main_lines for line in removed)
        # Content differs with nothing measurable (e.g. a clobbered binary).
        return False

    async def _main_line_counts(
        self, path: str, main_sha: str,
    ) -> Counter[str] | None:
        """Return the MULTISET of stripped, non-blank lines of *path* at *main_sha*.

        A ``Counter``, not a ``set``, and the difference runs in the
        false-ACCEPT direction — the one direction this check must never take
        (amendment pass, review finding).  Survival is counted as a multiset
        intersection (``min(added_count, main_count)`` per distinct line), so
        a line the anchor added N times can contribute at most as many
        survivors as main actually still carries.  Under set membership a
        deliverable that adds a repeated boilerplate line — a manifest entry,
        a duplicated import block, N copies of ``return None`` — scored ALL N
        of them as surviving whenever main retained even ONE, and could clear
        the 0.98 aggregate while genuinely reverted.  The same coincidence
        hazard is already documented on the removed-line side in
        :meth:`_vacuous_path_survives` ("18 of its 45 removed lines present
        again at main by short-common-line coincidence"); this is its
        added-line twin.

        Residual (accepted, and monotone in the SAFE direction): a line can
        still be counted as surviving when main's copies of it live somewhere
        unrelated in the same file rather than where the anchor put them.
        Closing that needs positional matching, which re-introduces the
        re-indentation false positive :meth:`_anchor_diff_lines` deliberately
        removed.  Multiset counting can only ever LOWER a ratio relative to
        set membership, so every acceptance anchor that passed the recorded
        measurement still passes.

        None means the blob could not be read as text — the path is absent at
        main, or its content is not decodable (a binary blob would raise
        ``UnicodeDecodeError`` inside :func:`_run`'s ``.decode()``).  Callers
        treat None as "nothing survives here", which is the fail-safe
        direction: never claim an effect is present on doubt.

        KNOWN GAP — a rename performed by MAIN after the landing.  This reads
        *path* at ``main_sha`` under its ORIGINAL name, so if a later commit
        on main simply MOVED the deliverable, ``git show`` fails, None comes
        back, and every one of that path's added lines counts as lost even
        though all of them sit at main under the new name.  That is a
        false-POSITIVE (a spurious reject), i.e. the fail-safe direction, and
        it is pinned by
        ``test_main_renaming_the_deliverable_after_landing_reads_as_absent``.
        Closing it would mean resolving the path through
        ``git diff --name-status -M`` before the read, which loosens the
        predicate and so needs its own corpus re-measurement.
        """
        try:
            rc, content, _ = await _run(
                ['git', 'show', f'{main_sha}:{path}'],
                cwd=self.project_root,
            )
        except UnicodeDecodeError:
            return None
        if rc != 0:
            return None
        return Counter(
            stripped for line in content.split('\n') if (stripped := line.strip())
        )

    async def _compare_touched_paths_to_main(
        self, anchor_sha: str, touched: list[str], base_sha: str, main_sha: str,
    ) -> CommitEffectProbe:
        """Decide whether *anchor_sha*'s effect SURVIVES at main HEAD.

        The terminal stage of :meth:`describe_commit_effect_in_main`, shared by
        its merge and non-merge branches so both decide identically.  Since
        task 3116 part (b) the question asked here is line SURVIVAL, not byte
        identity — see the module-level ``_EFFECT_SURVIVAL_*`` constants for
        the full-corpus measurement that set the thresholds.

        Three stages:

        1. **Byte-level divergence** — which touched paths differ between the
           anchor and main.  Retained as a DIAGNOSTIC (it is the single most
           legible line in an escalation: it names the co-touched hot file in
           both reported instances) but it no longer decides anything, so
           ``diverged_paths`` is now populated on ``present=True`` verdicts
           too.  It also does real work here: a path that did NOT diverge is
           byte-identical at main, so its survival is exactly 1.0, it cannot
           fail the vacuous arm either, and the whole clean set is costed in
           ONE batched read (:meth:`_batch_added_line_counts`) rather than ~5
           subprocesses per path.

        2. **Per-path added lines and their survival** — for each DIVERGED
           path the lines the anchor added since *base_sha*, and how many of
           them main's copy of that path still carries.  Counted as a MULTISET
           intersection (:meth:`_main_line_counts`), so N copies of a repeated
           boilerplate line cannot all score as surviving because main kept
           one.

        3. **The verdict** — aggregate survival at or above
           ``_EFFECT_SURVIVAL_AGGREGATE_THRESHOLD``, AND every path carrying
           at least ``_EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES`` added lines
           at or above ``_EFFECT_SURVIVAL_PER_FILE_THRESHOLD``.  The per-file
           guard closes b2's objection that a bare aggregate hides a reverted
           20-line deliverable behind a 2000-line test file; the floor stops a
           small, frequently-edited prose file from vetoing a clean landing.

        ZERO-ADDED-LINES (vacuous) paths — pure deletions, pure renames,
        binaries, mode changes — contribute nothing to either ratio, because
        an added-lines-survive test is trivially true for them.  They are
        decided instead by :meth:`_vacuous_path_survives`, each by the
        mechanism that actually applies to its shape, and a failing one
        short-circuits the whole check with ``'vacuous_effect_absent'``.  When
        EVERY touched path is vacuous, ``aggregate_survival`` stays None —
        UNDEFINED rather than 0.0 or 1.0, both of which would assert a
        measurement that was never taken.  The corpus puts this class at 0.53%
        of merges; it is handled anyway because a silent always-True for a
        deletion-shaped deliverable is precisely the task-1175 clobber this
        gate exists to prevent (b3).

        *main_sha* is the RESOLVED sha of main, threaded down from the memo
        key in :meth:`describe_commit_effect_in_main` rather than re-read from
        ``config.main_branch`` here, so every comparison in this stage runs
        against exactly the HEAD the cached verdict is filed under.

        Fail-safe throughout: any git error yields ``present=False``, never a
        fabricated True.
        """
        rc, diff_out, _ = await _run(
            [
                'git', '-c', 'core.quotePath=false',
                'diff', '--name-only', '-z', anchor_sha,
                main_sha, '--', *touched,
            ],
            cwd=self.project_root,
        )
        if rc != 0:
            return CommitEffectProbe(
                present=False, anchor_sha=anchor_sha, failure='diff_failed',
            )
        diverged = tuple(f for f in diff_out.split('\0') if f)
        diverged_set = set(diverged)

        thresholds = {
            'aggregate_threshold': _EFFECT_SURVIVAL_AGGREGATE_THRESHOLD,
            'per_file_threshold': _EFFECT_SURVIVAL_PER_FILE_THRESHOLD,
            'per_file_min_added_lines': _EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES,
        }

        total_added = 0
        total_survived = 0
        worst_guarded_path: str | None = None
        worst_guarded_survival: float | None = None
        guard_failed = False

        # Paths that did NOT diverge need only their added-line count, so they
        # are read in ONE batch rather than ~5 subprocesses each; None means
        # the batch could not be trusted and every path falls back below.
        clean_paths = [p for p in touched if p not in diverged_set]
        clean_counts: dict[str, int] = {}
        if clean_paths:
            clean_counts = await self._batch_added_line_counts(
                base_sha, anchor_sha, clean_paths,
            ) or {}

        vacuous_seen: list[str] = []
        for path in touched:
            fast_added = clean_counts.get(path)
            if fast_added is not None:
                # Byte-identical at main (or absent on both sides): survival is
                # 1.0 by construction and the vacuous arm cannot fail — see
                # :meth:`_batch_added_line_counts` for the proof — so this path
                # needs no blob read and no existence probe at all.
                if fast_added == 0:
                    vacuous_seen.append(path)
                    continue
                added_count = survived = fast_added
            else:
                diff_lines = await self._anchor_diff_lines(base_sha, anchor_sha, path)
                if diff_lines is None:
                    return CommitEffectProbe(
                        present=False,
                        diverged_paths=diverged,
                        anchor_sha=anchor_sha,
                        failure='diff_failed',
                        **thresholds,
                    )
                added, removed = diff_lines
                if not added:
                    # Zero added lines: an added-lines test is trivially true
                    # here, so this path is decided by its own shape's arm (b3).
                    vacuous_seen.append(path)
                    if not await self._vacuous_path_survives(
                        anchor_sha, path, removed, main_sha,
                    ):
                        # Short-circuit naming the OFFENDER.  This runs before
                        # the aggregate is known on purpose, but it can only
                        # ever add a rejection: a failed vacuous path is
                        # decisive on its own, and the text arm below cannot
                        # rescue it.
                        return CommitEffectProbe(
                            present=False,
                            diverged_paths=diverged,
                            anchor_sha=anchor_sha,
                            failure='vacuous_effect_absent',
                            vacuous_paths=(path,),
                            **thresholds,
                        )
                    continue
                added_count = len(added)
                if path in diverged_set:
                    main_counts = await self._main_line_counts(path, main_sha)
                    if main_counts is None:
                        survived = 0
                    else:
                        # MULTISET intersection, not set membership: a line the
                        # anchor added N times may contribute at most as many
                        # survivors as main actually still carries.
                        added_counts = Counter(added)
                        survived = sum(
                            min(n, main_counts[line])
                            for line, n in added_counts.items()
                        )
                else:
                    # Byte-identical at main: every added line is still there.
                    survived = added_count
            total_added += added_count
            total_survived += survived
            ratio = survived / added_count
            if added_count >= _EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES:
                if worst_guarded_survival is None or ratio < worst_guarded_survival:
                    worst_guarded_survival = ratio
                    worst_guarded_path = path
                if ratio < _EFFECT_SURVIVAL_PER_FILE_THRESHOLD:
                    guard_failed = True

        if total_added == 0:
            # Every touched path was vacuous and every one passed its arm.
            # aggregate_survival stays None — UNDEFINED, deliberately neither
            # 0.0 nor 1.0, because both would be assertions the code cannot
            # support and this probe is rendered verbatim into an escalation.
            return CommitEffectProbe(
                present=True,
                diverged_paths=diverged,
                anchor_sha=anchor_sha,
                vacuous_paths=tuple(vacuous_seen),
                **thresholds,
            )

        aggregate = total_survived / total_added
        present = (
            aggregate >= _EFFECT_SURVIVAL_AGGREGATE_THRESHOLD and not guard_failed
        )
        return CommitEffectProbe(
            present=present,
            diverged_paths=diverged,
            anchor_sha=anchor_sha,
            failure=None if present else 'effect_not_survived',
            aggregate_survival=aggregate,
            added_lines_total=total_added,
            worst_guarded_path=worst_guarded_path,
            worst_guarded_survival=worst_guarded_survival,
            vacuous_paths=tuple(vacuous_seen),
            **thresholds,
        )

    async def commit_effect_present_in_main(self, commit_sha: str) -> bool:
        """Return True iff *commit_sha*'s own effect is still present at main HEAD.

        Companion check to :meth:`is_ancestor` for the found_on_main
        post-hoc-revert blind spot (task 2500): a cited commit can remain
        an ancestor of main forever — ancestry is immutable history — even
        after a LATER commit on main changes exactly the paths it
        touched.  ``is_ancestor`` alone cannot see that the commit's own
        effect is gone from current HEAD.

        Resolves *commit_sha*'s parents via ``git rev-list --parents -n 1
        <commit_sha>`` and branches on parent count:

        - **Merge commit** (2+ parents; task 2675 FIX 1′) — the old plain
          ``diff-tree`` touched-set is empty by git's own default
          behavior for merge commits, which used to make this primitive
          return True *unconditionally* for every merge.  Task 1175's
          ``Merge task/1175 into main`` marker was read that way, but it
          was not a revert: its branch had an empty net diff, so nothing
          was ever on main to remove, and the old code still said True.
          This probe catches that shape through its empty-touched-set
          fail-safe, the ``'empty_branch_merge'`` failure on
          :class:`CommitEffectProbe`.
          ``docs/prds/landed-not-done-recovery.md`` §"The revert
          measurement" has the measurement, and
          ``plans/found-on-main-provenance-integrity-prd.md`` calls the
          event a re-derivation clobber.  Instead this
          diffs EVERY non-first parent's (each merged branch's) content
          against current main, requiring ALL of them to still be present
          (task 2675 amendment — octopus-merge safety, so a later revert
          of a third-or-later parent's deliverable cannot silently read
          as effect-present): for each ``other_parent`` in
          ``parents[1:]``, ``merge_base = git merge-base <parents[0]>
          <other_parent>`` (that parent's FORK POINT — stable regardless
          of later main history; **CRITICAL**: this must be
          ``merge-base(first_parent, other_parent)``, NOT
          ``merge-base(main, other_parent)`` — because the merge commit
          is itself an ancestor of main in the found_on_main scenario,
          ``merge-base(main, other_parent)`` collapses to
          ``other_parent`` and yields an empty, useless diff), then
          ``touched = git -c core.quotePath=false diff --name-only -z
          <merge_base> <other_parent>`` (the paths that parent introduced
          since its fork point), and finally whether the lines that
          parent ADDED across those paths still SURVIVE at main HEAD.
          Until task 3116 part b that terminal test was a byte-identity
          ``git diff --quiet <other_parent> <main> -- <touched...>``; it
          is now the survival predicate described on
          :meth:`describe_commit_effect_in_main`, which owns the
          thresholds and the full-corpus measurement behind them.  For an
          ordinary two-parent merge this is exactly one iteration,
          equivalent to checking the second parent alone.

        - **Non-merge commit** (root or single-parent) — UNCHANGED from
          prior behavior (task 2500): ``touched = git -c
          core.quotePath=false diff-tree --no-commit-id --name-only -r
          -z <commit_sha>`` (the commit's own diff against its sole
          parent) and, when non-empty, whether the lines that commit
          ADDED across those paths still SURVIVE at main HEAD — the same
          survival test as the merge branch above.

        ``-z`` + ``core.quotePath=false`` together make every path list
        byte-faithful for any filename, including non-ASCII or
        newline-containing ones — see the path-quoting caveat on
        :meth:`branch_content_in_main`, which shares this primitive's
        underlying merge-base/diff anchor pattern (though it still ends
        in the byte-identity ``diff --quiet`` this one retired) but not
        yet this hardening.

        Returns True (path-based revert detection inapplicable) when:
        - the commit is non-merge and its own touched-set is empty — a
          genuinely empty ordinary commit.  This deliberately preserves
          prior mark-done behavior for that case (task 2500).

        Returns False (fail-safe — never claim an effect is present on
        doubt) when:
        - ``rev-list --parents`` errors or returns nothing (rc != 0, or
          *commit_sha* is unresolvable);
        - for a merge commit, the ``merge-base`` call errors/is empty for
          ANY non-first parent, that parent's ``diff --name-only`` call
          errors, or its touched-set is empty — an empty branch merge has
          no deliverable to confirm on main, so this is fail-safe False
          (unlike the non-merge empty-touched case above, which stays
          True); the per-parent check short-circuits on the first
          failing parent, so an octopus merge (3+ parents) requires
          EVERY parent to pass;
        - for a non-merge commit, the ``diff-tree`` call errors (rc !=
          0);
        - a diff or blob read the survival test needs errors, leaving
          the probe unable to reach a verdict; or
        - the lines ADDED by the relevant commit (*commit_sha* for
          non-merge, any non-first parent for merge) do not survive at
          main HEAD — aggregate survival below
          ``_EFFECT_SURVIVAL_AGGREGATE_THRESHOLD``, or some path carrying
          at least ``_EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES`` added
          lines below ``_EFFECT_SURVIVAL_PER_FILE_THRESHOLD``.  A
          post-hoc revert of those paths lands here.  Ordinary ADDITIVE
          later evolution of the same paths (another already-landed
          task's follow-up edit, or this task's own later commit
          overlapping the same files) does NOT — that was byte-identity's
          false positive and task 3116 part b is what removed it; see the
          narrowed-residual-risk note below for the tail that remains.

        **Narrowed residual risk — a heavy rewrite can still read as a
        revert** (task 3116 part b).  This note previously read "later
        evolution reads the same as a revert" and priced a false False at
        "an idempotent re-check".  BOTH halves were wrong, and together
        they are why the defect survived as long as it did.

        Ordinary ADDITIVE evolution no longer reads as a revert.  The
        predicate no longer demands byte-identity against a moving HEAD;
        it asks whether the anchor's ADDED LINES still survive at main
        (see :meth:`describe_commit_effect_in_main` for the thresholds
        and the full-corpus measurement behind them).  A later commit
        that appends to, extends, or re-indents the same paths leaves
        every added line in place and reads as PRESENT.

        What remains is a genuinely narrower tail: a heavy REWRITE that
        replaces most of the branch's added lines, a revert paired with
        unrelated additions in the same files, or a later commit on main
        that RENAMES the deliverable's file (survival is read per path
        under the anchor's own name, so a pure move reads as a total
        loss — see :meth:`_main_line_counts`'s KNOWN GAP and
        ``test_main_renaming_the_deliverable_after_landing_reads_as_absent``)
        can still land inside
        the residual band the threshold cannot separate from a real
        revert.  The full corpus puts that tail at roughly 60% of
        currently-rejected merges still rejected — much smaller than
        before, and no longer dominated by the additive-evolution class.

        And the COST of a false False is not a re-check.  It is a FULL
        DISPATCH: plan, verify and review all re-run, a spurious
        task_failure escalation is filed, and the task sits blocked for
        days (measured at about 5.80 USD of post-landing spend across
        tasks 3653, 3640 and 3717, before the L2 triage their secondary
        escalations consumed).  Worse, the condition is ABSORBING — once
        the deliverable is judged gone it is never judged back — so
        "re-evaluated on the next dispatch tick" describes a guaranteed
        repeat, not a recovery.  The fail-safe direction is still correct
        (a false True would wrongly cement a completion that never
        happened, which is strictly worse), but it is a real cost to be
        minimised, not a free one.

        Callers with a same-branch multi-commit shape should anchor this
        check on the branch's own tip rather than a possibly-stale
        intermediate commit — see
        ``Harness._already_landed_dispatch_gate``'s citation-lineage
        handling (task 2500).

        **Accepted risk — conflict-resolved merges**: the merge-commit
        branch above compares each non-first parent's OWN pre-merge
        content against main, not the merge commit's own
        conflict-resolution snapshot.  A merge that needed manual
        conflict resolution can therefore read as effect-absent (False)
        here even though the merge landed cleanly on main, because the
        resolved content on main no longer matches that parent's
        unresolved pre-merge blob for the conflicting paths.  Since task
        3116 this is much less likely to bite — a conflict resolution
        that KEEPS the parent's added lines (the common shape) now reads
        as present, because survival is measured on those lines rather
        than on byte-identity — but a resolution that rewrote them can
        still read as absent.  Same fail-safe direction as above, at the
        real (not free) cost documented there.

        **Task 3116 — callers needing WHICH paths diverged** should use
        :meth:`describe_commit_effect_in_main`, which is the single
        implementation this method wraps.  It returns the same verdict as
        ``present`` plus the diverged path list, the anchor commit the
        comparison ran against, and a structured failure code.  This bool
        remains the contract of record for the gate DECISION; the probe is
        for explaining it.
        """
        return (await self.describe_commit_effect_in_main(commit_sha)).present

    async def worktree_head_beyond_main(self, worktree: Path) -> str | None:
        """Return the HEAD SHA when *worktree* carries commits beyond main, else None.

        Resolves ``HEAD`` in *worktree* via ``git rev-parse HEAD`` and returns
        the stripped SHA only when it is **not** an ancestor of main (i.e. the
        worktree holds unmerged commits).  Returns ``None`` when:

        * the worktree directory cannot be read (``git rev-parse`` rc≠0), or
        * the HEAD commit is already an ancestor of (or equal to) main.

        This is the single source of truth for the absent-ref fallback shared
        by :meth:`merge_to_main` (merge-source selection) and
        :func:`_classify_branch_presence` (proceed-vs-misroute decision).
        Extracting it here keeps both callers in lockstep: a future change to
        the "beyond main" definition only needs to be made in one place.

        .. note::
            This method does **not** check which branch the worktree is
            attached to.  The ``_classify_branch_presence`` function runs the
            symbolic-ref misroute guard before calling this helper, so the
            branch-identity vetting is handled there.  Callers invoking
            :meth:`merge_to_main` directly are responsible for ensuring the
            worktree belongs to the intended task before relying on this
            fallback.
        """
        rc_head, head_sha_raw, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=worktree,
        )
        if rc_head != 0:
            return None
        head_sha = head_sha_raw.strip()
        main_sha = await self.get_main_sha()
        if not await self.is_ancestor(head_sha, main_sha):
            return head_sha
        return None

    async def has_uncommitted_work(self, worktree: Path) -> bool:
        """Return True if worktree has staged or unstaged changes.

        A leftover ``.task/`` (if any) is covered by this repo's root
        ``.gitignore`` (a tracked ``.task/`` entry every worktree inherits),
        so it never surfaces in ``git status`` output — no pathspec
        exclusion is needed here.
        """
        rc, output, _ = await _run(
            ['git', 'status', '--porcelain', '--', '.'],
            cwd=worktree,
        )
        return rc == 0 and bool(output.strip())

    async def get_commit_subjects(
        self, worktree: Path, base_sha: str,
    ) -> list[tuple[str, str]]:
        """Return HEAD-first (sha, subject) pairs for ``base_sha..HEAD``.

        Uses the ``\\x1f`` unit separator (rather than a space or colon) to
        split each log line, since commit subjects may themselves contain
        colons or arbitrary punctuation.  Returns ``[]`` on any git error or
        an empty range (``base_sha == HEAD``) — never raises.

        Used by ``TaskWorkflow._detect_tip_wip_commits`` to scan for
        WIP safety-commits sitting at branch HEAD.
        """
        rc, out, _ = await _run(
            ['git', 'log', '--format=%H\x1f%s', f'{base_sha}..HEAD'],
            cwd=worktree,
        )
        if rc != 0 or not out.strip():
            return []
        pairs = []
        for line in out.splitlines():
            if not line.strip():
                continue
            sha, _, subject = line.partition('\x1f')
            pairs.append((sha, subject))
        return pairs

    async def find_equivalent_commit(
        self, worktree: Path, base_sha: str, target_sha: str,
        *, patch_id_only: bool = False,
    ) -> str | None:
        """Recover the sha a rebase replayed *target_sha* onto, via ``git patch-id``.

        When a requeue / inter-iteration rebase rewrites a task branch, an
        already-recorded done-step commit (*target_sha*) can be orphaned — no
        longer reachable from HEAD — even though its content was replayed
        byte-for-byte onto the new base as a fresh commit. This locates that
        replayed commit so :meth:`TaskWorkflow._reconcile_done_step_commits`
        can re-point the plan step to it instead of escalating.

        The search over ``base_sha..HEAD`` is :meth:`_find_replay`'s two
        tiers (patch-id, then unique exact subject), unnarrowed.
        *patch_id_only* drops the subject tier's hit, for a caller whose
        anchor must carry *target_sha*'s diff (task 4862).

        Fully fail-safe: any git error, an unresolvable/GC'd *target_sha*, or
        empty patch-id output yields ``None``, letting the caller fall through
        to its existing escalation path. No persisted state — the mapping is
        re-derived from live git on every call, so it behaves identically
        across orchestrator restarts, and a false negative simply reverts to
        the pre-fix baseline rather than sinking the caller. Same best-effort
        posture as :meth:`get_commit_subjects` / :meth:`get_commit_changed_files`.
        """
        try:
            match = await self._find_replay(worktree, target_sha, f'{base_sha}..HEAD')
            if match is None or (patch_id_only and match[1] != 'patch-id'):
                return None
            return match[0]
        except Exception:
            # Fully fail-safe: any git error / unresolvable target yields None so
            # the caller falls through to its existing escalation path. Log at
            # WARN so a persistent failure is diagnosable rather than silent.
            logger.warning(
                'find_equivalent_commit failed for target_sha=%s base_sha=%s '
                'in %s; returning None (caller will fall through to escalation)',
                target_sha, base_sha, worktree, exc_info=True,
            )
            return None

    async def _find_replay(
        self,
        cwd: Path,
        target_sha: str,
        rev_range: str,
        *,
        paths: Sequence[str] | None = None,
    ) -> tuple[str, ReplayMatch] | None:
        """The commit in *rev_range* that *target_sha* was replayed onto, and how it matched.

        Two tiers, tried in order:

        1. **patch-id** (exact): compute *target_sha*'s patch-id
           (``git log -p -1 --no-color`` piped to ``git patch-id --stable``)
           and look it up in a ``{patch-id: sha}`` map built the same way over
           *rev_range*. ``git patch-id --stable`` hashes the normalized
           diff hunks, so a clean replay reproduces byte-identical hunks and an
           identical patch-id — the canonical, whitespace/line-number-robust
           equivalence the ``git cherry`` dedup in
           :meth:`rebase_preserving_task_commits` also relies on. Using the
           identical diff-emitting command (``git log -p``) for both the single
           target and the range guarantees both sides are normalized by the
           same code path. The ``<patch-id> <sha>`` line the range form emits
           maps the shared patch-id to the REPLAYED (range-side) sha, which is
           exactly the remap target. If TWO commits in *rev_range* share
           a patch-id (a diff reverted then re-applied, or genuinely identical
           hunks), that patch-id is ambiguous — we cannot tell which sha the
           orphan replayed onto — so it is skipped rather than resolved to an
           arbitrary one of them, the same 'never guess' posture tier 2 applies
           to an ambiguous subject.
        2. **unique exact-subject** (fallback): when the patch-id lookup
           misses — e.g. a rebase that resolved a conflict altered the diff
           but preserved the commit message — recover the replayed sha only if
           EXACTLY ONE commit in *rev_range* shares *target_sha*'s
           subject (the ``%H\\x1f%s`` idiom from :meth:`get_commit_subjects`,
           ``\\x1f``-split because subjects may contain colons/punctuation). An
           ambiguous subject (two or more matches) or no match returns
           ``None`` — the method fails toward the caller, never toward a wrong
           match.

        *paths*, when given, narrows tier 1's candidates to commits touching
        those paths (``--full-diff`` keeps each candidate's whole patch so its
        patch-id stays comparable; ``--full-history`` stops history
        simplification pruning a merged side's commit; ``--no-merges`` drops
        merges, which emit no diff anyway). The narrowing is exact: a patch-id
        twin, or any commit colliding with it, touches exactly the target's
        paths. An EMPTY *paths* means no tier-1 candidates, never an
        unrestricted scan. Tier 2 always scans the whole range.

        Raises GitQueryFailed when a git query fails; each caller owns its
        fail-safe posture.
        """
        # Tier 1: patch-id equivalence. Compute the target's patch-id from its
        # own diff.
        target_diff = await _git_query(
            ['git', 'log', '-p', '-1', '--no-color', target_sha], cwd=cwd,
        )
        if not target_diff.strip():
            return None
        target_pid_out = await _git_query(
            ['git', 'patch-id', '--stable'], cwd=cwd, input_text=target_diff,
        )
        target_pid = target_pid_out.split()[0] if target_pid_out.strip() else None

        twins = await self._unambiguous_patch_ids(cwd, rev_range, paths)
        if target_pid and target_pid in twins:
            return twins[target_pid], 'patch-id'

        # Tier 2: unique exact-subject fallback. Only fires when the patch-id
        # lookup missed; recovers the replayed sha only when exactly ONE commit
        # in rev_range shares the target's subject, so we never mis-point at a
        # commit whose subject two replayed commits happen to share (e.g. a
        # generic "feat: GREEN — implementation").
        target_subject = await _git_query(
            ['git', 'log', '-1', '--format=%s', target_sha], cwd=cwd,
        )
        if not target_subject.strip():
            return None
        subj_out = await _git_query(
            ['git', 'log', '--format=%H\x1f%s', rev_range], cwd=cwd,
        )
        if not subj_out.strip():
            return None
        subject_matches: list[str] = []
        for line in subj_out.splitlines():
            if not line.strip():
                continue
            sha, _, subject = line.partition('\x1f')
            if subject == target_subject:
                subject_matches.append(sha)
        if len(subject_matches) == 1:
            return subject_matches[0], 'subject'
        return None

    async def _unambiguous_patch_ids(
        self, cwd: Path, rev_range: str, paths: Sequence[str] | None,
    ) -> dict[str, str]:
        """``{patch-id: sha}`` over *rev_range* (narrowed to *paths* when given),
        omitting every patch-id two commits share."""
        if paths is None:
            range_log = ['git', 'log', '-p', '--no-color', rev_range]
        elif paths:
            range_log = [
                'git', 'log', '-p', '--no-color', '--full-diff', '--full-history',
                '--no-merges', rev_range, '--', *paths,
            ]
        else:
            return {}
        range_diff = await _git_query(range_log, cwd=cwd)
        if not range_diff.strip():
            return {}
        range_pid_out = await _git_query(
            ['git', 'patch-id', '--stable'], cwd=cwd, input_text=range_diff,
        )
        pid_to_sha: dict[str, str] = {}
        ambiguous_pids: set[str] = set()
        for line in range_pid_out.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                pid = parts[0]
                if pid in pid_to_sha:
                    # Two commits in rev_range share a patch-id (a diff
                    # reverted then re-applied, or genuinely identical hunks).
                    # We cannot know which one the target replayed onto, so the
                    # patch-id is ambiguous and dropped — the same 'never
                    # guess' posture tier 2 applies to an ambiguous subject.
                    ambiguous_pids.add(pid)
                pid_to_sha[pid] = parts[1]
        return {pid: sha for pid, sha in pid_to_sha.items() if pid not in ambiguous_pids}

    async def commits_named(self, tokens: Sequence[str]) -> dict[str, str]:
        """{token: full commit sha} for each of *tokens* that names a commit
        (``<token>^{commit}`` resolves). A token that is missing, ambiguous or
        a non-commit object is omitted. One ``git cat-file --batch-check`` at
        project_root whatever the token count. Raises GitQueryFailed when git
        could not answer."""
        out = await _git_query(
            ['git', 'cat-file', '--batch-check=%(objectname)'],
            cwd=self.project_root,
            input_text=''.join(f'{t}^{{commit}}\n' for t in tokens),
        )
        lines = out.splitlines()
        if len(lines) != len(tokens):
            raise GitQueryFailed(
                f'git cat-file --batch-check answered {len(lines)} lines '
                f'for {len(tokens)} tokens',
            )
        named: dict[str, str] = {}
        for token, line in zip(tokens, lines, strict=True):
            if _FULL_OID.fullmatch(line):
                named[token] = line
            elif line not in (f'{token}^{{commit}} missing', f'{token}^{{commit}} ambiguous'):
                raise GitQueryFailed(
                    f'git cat-file --batch-check answered {line!r} for {token!r}',
                )
        return named

    async def resolve_rebased_citation(self, sha: str) -> RebasedCitation | None:
        """The commit on main that a cited, since-rebased *sha* landed as, or None.

        For a SHA quoted by an archived record (an escalation's detail, an
        evidence line) after its branch was rebased and landed: the fork point
        is ``merge-base(main, sha)`` and the search is :meth:`_find_replay`'s
        two tiers over ``<fork point>..main``, patch-id first, then a unique
        exact subject, never a guess on an ambiguous one. Tier 1 is narrowed
        to commits touching *sha*'s own paths, which is exact because a
        patch-id twin touches exactly those paths, and keeps the scan to
        seconds over a month of main.

        *sha* may be abbreviated. None when it is not a commit, is already an
        ancestor of main (it needs no resolution, and searching ``sha..main``
        could pair it with a LATER same-subject commit), or has no twin.

        Read-only: runs git queries at ``project_root`` and never rewrites a
        ref, a record or anything else. None means only one of the three
        facts above: when git could not answer, this raises GitQueryFailed
        (or WorktreeMissing for a vanished root), so a fault is never
        reported as one of those facts.
        """
        main = self.config.main_branch
        cited = (await self.commits_named([sha])).get(sha)
        if cited is None:
            return None
        on_main = await self.is_ancestor_checked(cited, main)
        if on_main is None:
            raise GitQueryFailed(f'git could not tell whether {cited} is an ancestor of {main}')
        if on_main:
            return None
        base = await self.merge_base_with_main(cited)
        if base is None:
            raise GitQueryFailed(f'git found no fork point of {cited} from {main}')
        paths = await self._commit_paths(cited)
        match = await self._find_replay(
            self.project_root, cited, f'{base}..{main}', paths=paths,
        )
        if match is None:
            return None
        landed, method = match
        subject = await _git_query(
            ['git', 'log', '-1', '--format=%s', landed], cwd=self.project_root,
        )
        return RebasedCitation(landed=landed, subject=subject.strip(), method=method)

    async def get_changed_files(self, from_sha: str, to_sha: str) -> list[str]:
        """Return list of files changed between two commits.

        Fails open: a git error (e.g. an unresolvable SHA) returns ``[]`` and
        is logged at WARNING rather than raised.  An empty list is therefore
        ambiguous between "no changes" and "git failed"; a caller that must
        tell them apart uses :meth:`get_merge_diff_files`' ``(files, error)``
        contract instead.
        """
        rc, output, stderr = await _run(
            ['git', 'diff', '--name-only', from_sha, to_sha],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                'get_changed_files: git diff %s..%s failed (rc=%s): %s',
                from_sha, to_sha, rc, (stderr or '').strip()[:200],
            )
            return []
        return [f for f in output.strip().splitlines() if f.strip()]

    async def get_commit_changed_files(self, sha: str) -> list[str]:
        """Return the files *sha* itself changed relative to its parent.

        Uses ``git diff-tree --no-commit-id --name-only -r --root <sha>`` —
        ``--root`` makes a ROOT commit (no parent) diff against the empty
        tree instead of showing nothing, which plain ``diff-tree``/the
        ``{sha}^..{sha}`` idiom used by :meth:`get_changed_files` cannot
        express for a parentless commit.

        Returns ``[]`` (never raises) on any git error — e.g. *sha* is a
        garbage/nonexistent or GC'd object — so an unresolvable commit
        yields an empty changed-file set rather than propagating a failure.

        Used by ``TaskWorkflow._reconcile_done_step_commits`` (task 2386) to
        match, by filename set only (not byte content), an orphaned
        done-step commit against the tip WIP safety-commit run's
        changed-file set.
        """
        try:
            return await self._commit_paths(sha)
        except GitQueryFailed:
            return []

    async def _commit_paths(self, sha: str) -> list[str]:
        """The files *sha* itself changed; raises GitQueryFailed on a git error."""
        output = await _git_query(
            ['git', 'diff-tree', '--no-commit-id', '--name-only', '-r', '--root', sha],
            cwd=self.project_root,
        )
        return [f for f in output.strip().splitlines() if f.strip()]

    async def get_rebase_distance(self, old_base: str, new_base: str) -> int:
        """Count commits in ``old_base..new_base`` (i.e. how far main advanced).

        Returns the exact git rev-list count, or ``-1`` on any git error or
        unparseable output.  -1 is a distinct sentinel so an unmeasurable
        distance is never mistaken for a 0-commit (no-op) rebase.

        Modelled on the ``rev-list --count`` + int-parse + fail-safe pattern
        used in ``_freshen_main`` (line ~561) and
        ``_branch_has_commits_beyond_main`` (line ~1508).
        """
        rc, out, _ = await _run(
            ['git', 'rev-list', '--count', f'{old_base}..{new_base}'],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(
                'get_rebase_distance: rev-list failed (rc=%d) for %s..%s',
                rc, old_base, new_base,
            )
            return -1
        try:
            return int(out.strip())
        except ValueError:
            logger.warning(
                'get_rebase_distance: unexpected output %r for %s..%s',
                out, old_base, new_base,
            )
            return -1

    async def get_merge_diff_files(
        self, base_sha: str, head_sha: str,
    ) -> tuple[list[str], Exception | None]:
        """Files changed by the merge ``base_sha..head_sha``, excluding ``.task/``.

        Returns a ``(files, error)`` tuple — **total, never raises**:

        * ``(files, None)`` on success.  An empty ``files`` list is a
          legitimate outcome (revert merges, ``.task/``-only merges).
        * ``([], exception)`` on any error: ``rc != 0`` from ``git diff``
          (returns :class:`subprocess.CalledProcessError`) or an unexpected
          raise from the subprocess helper (e.g. ``WorktreeMissing``,
          ``FileNotFoundError``).

        Callers should branch on ``err is not None`` (not ``resolver_failed``),
        because an empty diff is a valid non-error outcome for this function.

        Used by ``TaskWorkflow._reconcile_metadata_files_for_done`` to write
        the actually-changed paths into ``metadata.files`` instead of the
        architect's ``plan.files`` (which the merge may have squashed or
        refactored away).  Uses ``--no-renames`` so a rename surfaces as
        both add+delete; downstream consumers can decide whether to keep
        or drop the deleted path.
        """
        cmd = [
            'git', 'diff', '--name-only', '--no-renames',
            base_sha, head_sha, '--', ':!.task/',
        ]
        try:
            rc, output, stderr = await _run(cmd, cwd=self.project_root)
        except Exception as exc:
            return [], exc
        if rc != 0:
            logger.warning(
                'get_merge_diff_files: git diff %s..%s failed (rc=%s): %s',
                base_sha, head_sha, rc, (stderr or '').strip()[:200],
            )
            return [], subprocess.CalledProcessError(rc, cmd, output=output, stderr=stderr)
        return [f for f in output.strip().splitlines() if f.strip()], None

    async def get_merge_commit_diff_files(
        self, merge_sha: str,
    ) -> tuple[list[str], Exception | None]:
        """Files this merge introduced relative to its OWN first parent.

        Returns ``get_merge_diff_files(f'{merge_sha}^1', merge_sha)`` —
        inheriting ``--no-renames``, the ``:!.task/`` exclusion, and the
        total never-raises ``(files, err)`` contract unchanged.

        This is the contamination-free anchor for done-time
        ``metadata.files`` capture.  ``merge_to_main`` always merges with
        ``git merge --no-ff``, so *merge_sha* is a two-parent merge commit:
        ``merge_sha^1`` is main's tip immediately BEFORE this merge, and
        ``merge_sha^2`` is the task branch tip that was merged in — the
        same invariant ``advance_main`` already relies on when it derives
        the verified branch tip from ``merge_sha^2`` ("--no-ff guarantees
        M^2 is the branch commit", see ``advance_main`` docstring).

        By symmetry, ``merge_sha^1`` is captured atomically at merge time
        and diffing against it yields EXACTLY this task's own branch
        changes — sibling files present in both trees cancel out.

        Contrast the stale-base two-dot diff a caller might otherwise use
        (a task's own ``_base_commit`` captured once at worktree creation,
        never refreshed after a rebase, against the final ``merge_sha``):
        that diff unions in every sibling task that merged into main during
        the window between this task's branch point and its own merge —
        the reported cross-task ``metadata.files`` contamination.
        """
        return await self.get_merge_diff_files(f'{merge_sha}^1', merge_sha)

    async def get_files_touched_in_branch(
        self, base_sha: str, branch_head: str,
    ) -> tuple[list[str], Exception | None]:
        """Files touched by any commit in ``base_sha..branch_head``.

        Union of file paths that appeared in any commit on the branch
        (history-based, not just the diff).  Used by the pre-merge
        Decision-1 check: an architect-declared plan target is "touched"
        if it appears in this set.

        A merge commit counts by its combined diff
        (``--diff-merges=dense-combined``): only paths whose merged content
        differs from EVERY parent, i.e. the merge's own conflict-resolution
        or evil hunks.  A path a back-merge merely brought in from main is
        not counted; a per-parent diff (``-m``, first-parent) would count
        everything main brought in.

        Excludes ``.task/`` and uses ``--no-renames`` so a rename
        surfaces both old and new paths (the old path is "touched" too).

        Returns a ``(files, error)`` tuple, total and never raising, like
        :meth:`get_merge_diff_files`: ``(sorted unique paths, None)`` on
        success, ``([], exception)`` when the history could not be read.
        An error is returned, never hidden as an empty touched set.
        """
        cmd = [
            'git', 'log', '--name-only', '--no-renames',
            '--diff-merges=dense-combined',
            '--pretty=format:', f'{base_sha}..{branch_head}',
            '--', ':!.task/',
        ]
        try:
            rc, output, stderr = await _run(cmd, cwd=self.project_root)
        except Exception as exc:
            return [], exc
        if rc != 0:
            logger.warning(
                'get_files_touched_in_branch: git log %s..%s failed (rc=%s): %s',
                base_sha, branch_head, rc, (stderr or '').strip()[:200],
            )
            return [], subprocess.CalledProcessError(rc, cmd, output=output, stderr=stderr)
        return sorted({ln.strip() for ln in output.splitlines() if ln.strip()}), None

    async def get_branch_changed_files(
        self, ref: str,
    ) -> tuple[list[str], Exception | None]:
        """Files *ref* changed relative to ``main_branch``, excluding ``.task/``.

        Three-dot diff (``main_branch...ref``) — the files touched by *ref*
        since it diverged from ``main_branch``, not a naive two-dot diff
        against main's current (possibly since-advanced) tip.  Returns a
        ``(files, error)`` tuple — **total, never raises** — mirroring
        :meth:`get_merge_diff_files`'s contract and ``.task/`` exclusion:

        * ``(files, None)`` on success.  An empty ``files`` list is a
          legitimate outcome (a branch with no net changes vs main).
        * ``([], exception)`` on any error: ``rc != 0`` from ``git diff``
          (e.g. *ref* does not resolve — returns
          :class:`subprocess.CalledProcessError`) or an unexpected raise
          from the subprocess helper.

        Used by the merge-skew pipeline-landing tripwire
        (:mod:`orchestrator.merge_lane.skew_tripwire`) to compute each in-flight
        task's own changed-file set for overlap against a landing's
        changed files.
        """
        cmd = [
            'git', 'diff', '--name-only',
            f'{self.config.main_branch}...{ref}', '--', ':!.task/',
        ]
        try:
            rc, output, stderr = await _run(cmd, cwd=self.project_root)
        except Exception as exc:
            return [], exc
        if rc != 0:
            stderr_text = (stderr or '').strip()
            if _git_stderr_is_unresolved_ref(stderr or ''):
                # Expected for the merge-skew tripwire's active-task scan: a
                # not-yet-dispatched (pending) task has no task/<id> branch
                # yet, so git cannot resolve the ref.  A quiet DEBUG skip, not
                # a WARNING — a project with many pending tasks would otherwise
                # burst one WARNING per branchless task on every load-bearing
                # landing, burying genuine diff failures (which still WARN
                # below).  Return contract is unchanged: still ([], error).
                logger.debug(
                    'get_branch_changed_files: ref %s does not resolve vs %s '
                    '(rc=%s): %s',
                    ref, self.config.main_branch, rc, stderr_text[:200],
                )
            else:
                logger.warning(
                    'get_branch_changed_files: git diff %s...%s failed (rc=%s): %s',
                    self.config.main_branch, ref, rc, stderr_text[:200],
                )
            return [], subprocess.CalledProcessError(rc, cmd, output=output, stderr=stderr)
        return [f for f in output.strip().splitlines() if f.strip()], None

    async def _resolve_merge_branch_names(self, branch: str) -> tuple[str | None, str]:
        """Resolve a queued task branch to ``(resolved_ref, full_branch)``.

        Shared by :meth:`merge_to_main` and :meth:`merge_branch_into_worktree`
        so the two merge primitives derive the merge-SOURCE candidate and the
        canonical prefixed name identically.  *full_branch* is what
        ``shared/src/shared/merge_subject.py::format_merge_subject`` renders
        into the commit message, so a drift
        between the two callers would break ``find_merge_marker``
        already_merged idempotency for one of them only.

        The callers' handling of a ``None`` *resolved_ref* deliberately
        DIVERGES (``merge_to_main`` falls back to the task worktree's HEAD;
        ``merge_branch_into_worktree`` does not — see divergence 4 there), so
        that decision stays in the callers rather than being folded in here.
        """
        resolved = await self.resolve_queued_branch_ref(branch)
        return resolved, resolved or f'{self.config.branch_prefix}{branch}'

    async def _run_no_ff_merge(
        self,
        worktree: Path,
        merge_source: str,
        full_branch: str,
    ) -> tuple[int, str, str, bool]:
        """Run the shared ``git merge --no-ff`` invocation in *worktree*.

        The single definition of HOW this repo merges a queued branch: the
        argv, the ``-m`` subject
        (``shared/src/shared/merge_subject.py::format_merge_subject`` over *full_branch*,
        load-bearing for ``find_merge_marker`` idempotency), and the textual
        conflict detection.  Both :meth:`merge_to_main` and
        :meth:`merge_branch_into_worktree` call it so the chain builder can
        never silently diverge from the sequential path it mirrors.

        *merge_source* is what git is asked to merge (a resolved ref, or a
        caller-chosen fallback); *full_branch* is the canonical prefixed name
        used ONLY for the subject line — they differ on the absent-ref path.

        Everything else — worktree provisioning, abort-vs-retain, sha
        stripping, the absent-ref fallback, already-up-to-date detection —
        stays in the callers, which is where the two primitives are meant to
        differ.

        Returns:
            ``(rc, stdout, stderr, conflicts)``, where ``conflicts`` is the
            textual-conflict verdict and is only meaningful when ``rc != 0``.
        """
        rc, out, err = await _run(
            ['git', 'merge', '--no-ff', merge_source,
             '-m', format_merge_subject(full_branch, self.config.main_branch)],
            cwd=worktree,
        )
        return rc, out, err, ('CONFLICT' in out or 'CONFLICT' in err)

    async def merge_to_main(
        self,
        worktree: Path,
        branch: str,
        base_sha: str | None = None,
    ) -> MergeResult:
        """Merge a task branch into main using a temporary merge worktree.

        Creates a disposable worktree, performs the merge there, and returns
        the result.  The caller is responsible for calling :meth:`advance_main`
        after verification and :meth:`cleanup_merge_worktree` when done.

        When *base_sha* is provided the merge worktree is created at that
        commit rather than current main HEAD.  This supports speculative
        merges where N+1 is merged against N's merge commit SHA.

        Never touches ``project_root``'s working tree or index.
        Called by the MergeWorker (serialized via the merge queue).

        **Absent-ref fallback**: when ``resolve_queued_branch_ref(branch)``
        returns None (the named ``task/<id>`` ref was deleted while the work
        still sat in the worktree), the merge SOURCE is derived from the
        worktree HEAD via :meth:`worktree_head_beyond_main`.  The merge-commit
        subject remains the canonical ``Merge task/<id> into main`` form so
        that ``find_merge_marker`` keeps already_merged idempotency on
        re-dispatch.  If the worktree HEAD cannot be resolved or is already an
        ancestor of main, the prior ``full_branch`` fallback is preserved so a
        genuine misroute still fails loudly.

        **Misroute note**: this method does not replicate the symbolic-ref
        branch-name guard that :func:`_classify_branch_presence` performs.  In
        the normal MergeWorker flow ``_classify_branch_presence`` runs first
        and rejects attached-HEAD misroutes before this method is reached.
        Callers invoking ``merge_to_main`` directly are responsible for
        ensuring the worktree belongs to the intended task.
        """
        resolved, full_branch = await self._resolve_merge_branch_names(branch)

        # Derive the merge source: prefer the named ref; when absent, fall back
        # to the worktree HEAD SHA via the shared helper so the proceed-decision
        # in _classify_branch_presence and the source-selection here stay in
        # lockstep (both call worktree_head_beyond_main).
        # Derive the merge source: prefer the named ref; when absent, fall back
        # to the worktree HEAD SHA via the shared helper so the proceed-decision
        # in _classify_branch_presence and the source-selection here stay in
        # lockstep (both call worktree_head_beyond_main).
        # If the helper returns None (HEAD on/behind main, or unreadable worktree)
        # we fall back to full_branch so git fails loudly with "not something we
        # can merge" — preserving the genuine-misroute signal.
        _head_sha = None if resolved is not None else await self.worktree_head_beyond_main(worktree)
        merge_source: str = resolved or _head_sha or full_branch

        merge_wt: Path | None = None

        try:
            merge_wt, pre_merge_sha = await self._create_merge_worktree(base_sha)

            # Pre-merge cleanup: remove .task/ from filesystem if inherited
            # from a contaminated main.  Belt-and-braces only — .task/
            # execution metadata now lives outside the worktree entirely
            # (see module docstring), so nothing repopulates this directory
            # from the branch being merged.
            task_dir = merge_wt / '.task'
            if task_dir.exists():
                await remove_tree(task_dir)

            # Merge with no-ff.
            # merge_source is the named branch ref when present, or the worktree
            # HEAD SHA as an absent-ref fallback.  full_branch is always the
            # canonical prefixed name for format_merge_subject so the commit
            # message stays the landing subject find_merge_marker reads.
            rc, out, err, conflicts = await self._run_no_ff_merge(
                merge_wt, merge_source, full_branch,
            )

            if rc != 0:
                if conflicts:
                    conflicted_paths = await self._conflicted_paths_or_none(merge_wt)
                    return MergeResult(
                        success=False, conflicts=True,
                        details=await self.get_conflict_details(merge_wt, conflicted_paths),
                        pre_merge_sha=pre_merge_sha,
                        merge_worktree=merge_wt,
                        conflicted_paths=conflicted_paths,
                    )
                # Non-conflict failure — clean up immediately
                await self.cleanup_merge_worktree(merge_wt)
                return MergeResult(
                    success=False, details=f'{out}\n{err}',
                    pre_merge_sha=pre_merge_sha,
                )

            _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=merge_wt)
            return MergeResult(
                success=True, merge_commit=sha,
                pre_merge_sha=pre_merge_sha,
                merge_worktree=merge_wt,
            )

        except BaseException:
            if merge_wt:
                await self.cleanup_merge_worktree(merge_wt)
            raise

    async def merge_branch_into_worktree(
        self,
        worktree: Path,
        branch: str,
    ) -> MergeResult:
        """Merge a task branch into a CALLER-SUPPLIED worktree (task 3184, PRD β).

        The chain-builder twin of :meth:`merge_to_main`.  Same merge semantics
        — same ``git merge --no-ff``, same merge subject (so
        ``find_merge_marker`` idempotency is preserved), same
        :meth:`resolve_queued_branch_ref` source resolution, same
        :class:`MergeResult` return type — but the worktree comes from the
        caller.  Used by :func:`orchestrator.merge_lane.worker.build_chain` to merge
        k queued items sequentially into ONE scratch lane.

        The shared core — branch-name resolution
        (:meth:`_resolve_merge_branch_names`) and the ``git merge --no-ff``
        invocation plus conflict detection (:meth:`_run_no_ff_merge`) — is
        single-sourced with ``merge_to_main`` so the chain builder cannot
        silently drift from the sequential path it mirrors.

        Six deliberate divergences from :meth:`merge_to_main`:

        1. **Never provisions or removes a worktree.**  No
           :meth:`_create_merge_worktree`, no :meth:`cleanup_merge_worktree` —
           the caller owns the worktree's whole lifecycle.  ``merge_to_main``
           calls ``_create_merge_worktree`` on EVERY invocation, so a
           ``for req in chain: merge_to_main(...)`` loop would provision k
           worktrees; taking the worktree from the caller is what makes the
           "exactly one worktree per chain" invariant achievable.
        2. **Always aborts on failure** (:meth:`abort_merge`), unlike
           ``merge_to_main`` which RETAINS a conflicted worktree.  The chain
           builder must leave the worktree at the last clean tip so that tip
           stays verifiable; a residual conflicted index would poison it.
           :meth:`get_conflict_details` is captured BEFORE the abort — the
           abort clears the unmerged paths, so a capture after it returns
           nothing, silently losing the conflicted-path list that
           ``truncated_reason='conflict'`` diagnostics depend on.
        3. **``merge_commit`` is ``.strip()``ed.**  ``merge_to_main`` returns
           the raw ``_run`` stdout (with trailing newline) and several callers
           strip defensively (e.g. ``_newest_frozen_commit``).  Stripping at
           the source keeps ``ChainResult.links`` shas clean.
        4. **No absent-ref fallback** (closes the *self-HEAD* route
           specifically).  ``merge_to_main`` derives a merge
           source from :meth:`worktree_head_beyond_main` when the named
           ``task/<id>`` ref is missing — but there *worktree* is the TASK
           worktree, a legitimate source holding the task's commits, and the
           merge DESTINATION is a separate freshly-created ``_merge-<hex8>``.
           Here the two collapse into one argument: *worktree* is the
           destination lane.  Mid-chain that lane's HEAD is beyond main, so
           the same fallback would resolve the merge source to the lane's own
           HEAD, ``git merge --no-ff <own HEAD>`` would report "Already up to
           date" with rc 0, and the caller would record a duplicate-sha link
           claiming the item landed when none of its work is present — a
           silent wrong result.  An unresolvable ref therefore falls straight
           through to *full_branch* and fails loudly, which ``build_chain``
           reports as ``truncated_reason='merge_error'``.  A queued item whose
           ref is genuinely absent simply caps the chain at that position and
           still lands normally through the sequential path, which keeps its
           own fallback.
        5. **Already-up-to-date is a FAILURE, not a success**
           (``success=False, conflicts=False, already_up_to_date=True``).
           ``git merge --no-ff <ref-already-an-ancestor-of-HEAD>`` prints
           "Already up to date.", exits **rc 0**, and creates **no commit**.
           ``merge_to_main`` can return an un-created merge sha because its
           destination is a fresh ``_merge-<hex8>`` at main HEAD where the case
           cannot arise; here the destination is a REUSED lane whose HEAD
           advances with every chain item, so any queued branch already
           contained in the lane base — or merged earlier in this same chain —
           hits it.  Reporting success would hand back ``pre_merge_sha`` as
           this item's merge commit, and ``build_chain`` would record a
           duplicate-sha link claiming the item landed when no merge commit
           for it exists; δ would then CAS-advance to a sha already on main.
           Returning not-success is what keeps ``merge_commit``'s documented
           "the stripped 40-char merge sha" contract (below) true on every
           success return.  ``build_chain`` maps it to
           ``truncated_reason='already_merged'`` — benign, and deliberately
           distinct from the ``'merge_error'`` fault bucket.  The real verdict
           for such an item is rendered by the sequential path's
           ``merge_queue._is_genuinely_merged`` guard, which this method must
           not pre-empt.
        6. **Both ``git rev-parse HEAD`` reads are rc-checked.**
           ``merge_to_main`` discards the return code of its single read;
           :func:`_run` reports a non-zero exit as a VALUE rather than
           raising, so a failed read there yields an empty ``merge_commit``.
           That is harmless for ``merge_to_main`` (its result does not feed a
           CAS-advance chain) but not here: ``''`` is not equal to
           *pre_merge_sha*, so it would fall through to the success arm, and
           ``build_chain``'s ``merge_commit is None`` guard does not catch an
           empty STRING — the phantom sha would be appended to
           ``ChainResult.links`` and become the chain ``tip``.  Both reads
           therefore require ``rc == 0`` and a 40-char sha, and a failure
           returns the ``merge_error`` fault bucket (``success=False``,
           ``conflicts=False``, ``already_up_to_date=False``).  This is what
           makes ``merge_commit``'s "stripped 40-char merge sha" contract
           below true on EVERY success return.

        ``merge_worktree`` is populated on EVERY return path (including the
        non-conflict failure arm, where ``merge_to_main`` omits it because it
        has already cleaned its worktree up) so callers always know which
        worktree to release.

        Does NOT remove ``.task/``: the ``merge_to_main`` ``remove_tree`` is
        worktree-CREATION hygiene, and the spec lane's own ``git clean`` in
        :meth:`acquire_spec_lane` already covers this path.

        Not for train/group merges — ``GroupMergeRequest`` landing is owned by
        ``merge_queue._do_train_merge``, which carries the member bookkeeping.
        ``build_chain`` truncates at a train rather than merging it here.

        Args:
            worktree: An existing worktree, checked out at the base to merge
                onto.  Created, reset, and removed entirely by the caller.
            branch: The BARE branch id (e.g. ``'4778'``); the configured
                ``branch_prefix`` is applied internally.

        Returns:
            :class:`MergeResult` with ``merge_worktree`` always set to
            *worktree*.  On success ``merge_commit`` is the stripped 40-char
            merge sha; on failure the merge has been aborted and the worktree
            is back at ``pre_merge_sha`` with no unmerged paths.
        """
        resolved, full_branch = await self._resolve_merge_branch_names(branch)

        # NO absent-ref fallback here — see divergence 4 in the docstring.
        # An unresolvable ref falls through to full_branch so git fails
        # loudly with "not something we can merge", which build_chain
        # classifies as truncated_reason='merge_error'.
        merge_source: str = resolved or full_branch

        # Both rev-parse reads are rc-CHECKED (divergence 6).  `_run` reports a
        # non-zero exit as a VALUE rather than raising, so an unchecked read
        # yields '' — and '' would sail through both the sha-equality
        # already-up-to-date check below and build_chain's
        # `merge_commit is None` guard, landing an empty-string "sha" in
        # ChainResult.links and .tip.  That is the same phantom-sha class
        # divergence 5 exists to prevent, reached by a different route, so both
        # reads fail loudly instead.
        rc_pre, pre, pre_err = await _run(['git', 'rev-parse', 'HEAD'], cwd=worktree)
        pre_merge_sha = pre.strip()
        if rc_pre != 0 or len(pre_merge_sha) != 40:
            # Fail BEFORE merging: without a trustworthy base sha the
            # already-up-to-date equality check below is unreliable, and the
            # caller could not tell what the lane was reset back to.
            return MergeResult(
                success=False,
                conflicts=False,
                details=(
                    f'pre-merge rev-parse failed in {worktree}: '
                    f'rc={rc_pre} out={pre_merge_sha!r} err={pre_err.strip()!r}'
                ),
                pre_merge_sha=pre_merge_sha or None,
                merge_worktree=worktree,
            )

        rc, out, err, conflicts = await self._run_no_ff_merge(
            worktree, merge_source, full_branch,
        )

        if rc != 0:
            # Capture BEFORE the abort — abort_merge clears the unmerged index.
            details = (
                await self.get_conflict_details(
                    worktree, await self._conflicted_paths_or_none(worktree),
                ) if conflicts
                else f'{out}\n{err}'
            )
            # Abort on ANY rc != 0, not just the conflict arm: a failed
            # `git merge` can still leave MERGE_HEAD set (e.g. a merge stopped
            # by a hook), and the chain builder must hand back a worktree that
            # is clean at the last good tip.  Unconditional is safe because
            # abort_merge discards _run's return value and _run reports a
            # non-zero exit as a value rather than raising — so the
            # "fatal: There is no merge to abort" case is a silent no-op and
            # needs no MERGE_HEAD pre-check.
            await self.abort_merge(worktree)
            return MergeResult(
                success=False,
                conflicts=conflicts,
                details=details,
                pre_merge_sha=pre_merge_sha,
                merge_worktree=worktree,
            )

        rc_post, sha, post_err = await _run(['git', 'rev-parse', 'HEAD'], cwd=worktree)
        post_merge_sha = sha.strip()
        if rc_post != 0 or len(post_merge_sha) != 40:
            # The merge itself succeeded (rc 0) but its commit cannot be NAMED,
            # so there is no sha to report.  Reporting success with
            # merge_commit='' would put a phantom link in ChainResult.links and
            # make it the chain tip; build_chain must see the merge_error fault
            # bucket instead.  Best-effort reset back to the last known-good
            # tip so the lane stays consistent with the tip build_chain returns
            # (it truncates here, keeping `tip` == this item's pre_merge_sha)
            # and stays reusable; rc is discarded because the worktree is
            # already in a state we could not read, and a failed reset must not
            # mask the diagnosis below.
            await _run(['git', 'reset', '--hard', pre_merge_sha], cwd=worktree)
            return MergeResult(
                success=False,
                conflicts=False,
                details=(
                    f'post-merge rev-parse failed in {worktree}: '
                    f'rc={rc_post} out={post_merge_sha!r} err={post_err.strip()!r}'
                ),
                pre_merge_sha=pre_merge_sha,
                merge_worktree=worktree,
            )
        if post_merge_sha == pre_merge_sha:
            # rc==0 but NO commit: `merge_source` is already an ancestor of the
            # lane HEAD, so `git merge --no-ff` was a no-op ("Already up to
            # date.").  Returning success here would hand back `pre_merge_sha`
            # as if it were this item's merge commit — see divergence 5.
            # Nothing was started, so there is nothing to abort: the index is
            # clean, HEAD is untouched, and the worktree stays immediately
            # reusable for the next chain item.
            #
            # Detected by sha equality rather than by scraping git's "Already
            # up to date." stdout, which keeps the check locale- and
            # version-independent.  It cannot misfire on a genuine merge:
            # `--no-ff` of a non-ancestor ALWAYS creates a commit.
            return MergeResult(
                success=False,
                conflicts=False,
                already_up_to_date=True,
                details=f'already up to date: {merge_source}',
                pre_merge_sha=pre_merge_sha,
                merge_worktree=worktree,
            )
        return MergeResult(
            success=True,
            merge_commit=post_merge_sha,
            pre_merge_sha=pre_merge_sha,
            merge_worktree=worktree,
        )

    async def _create_merge_worktree(
        self, base_sha: str | None = None,
    ) -> tuple[Path, str]:
        """Create a temporary detached worktree at *base_sha* (or main HEAD).

        When *base_sha* is None the worktree is created at current main HEAD
        (normal case).  When *base_sha* is provided the worktree is created
        at that exact commit, supporting speculative merges where N+1 is
        merged against N's merge commit.

        The ``git worktree add --detach`` is retried on a TRANSIENT failure
        and fails IMMEDIATELY on a non-retryable one (ENOSPC), via
        git_ops.py::GitOps._worktree_add_with_retry.  The retry is grounded,
        not defensive: five archived occurrences under ``data/verify-logs``
        (tasks 3692, 3420, 3869, 4215, 4545) blocked a merge outright on a
        single non-zero rc here.

        An add interrupted by a cancel or an exception is torn down through
        :meth:`cleanup_merge_worktree` before propagating, since no caller
        can clean a path this call never returned.
        """
        import uuid
        merge_id = uuid.uuid4().hex[:8]
        merge_wt = self.worktree_base / f'_merge-{merge_id}'
        merge_wt.parent.mkdir(parents=True, exist_ok=True)

        if base_sha is None:
            # Fetch latest (best-effort — no remote in tests)
            await _run(
                ['git', 'fetch', self.config.remote, self.config.main_branch],
                cwd=self.project_root,
            )
            # Capture current main SHA
            _, pre_merge_sha, _ = await _run(
                ['git', 'rev-parse', self.config.main_branch],
                cwd=self.project_root,
            )
            checkout_ref = self.config.main_branch
        else:
            pre_merge_sha = base_sha
            checkout_ref = base_sha.strip()

        # Detached worktree avoids "branch already checked out" error
        try:
            rc, out, err, attempts = await self._worktree_add_with_retry(
                merge_wt, checkout_ref, label='_create_merge_worktree',
            )
        except BaseException:
            await complete_despite_cancellation(self.cleanup_merge_worktree(merge_wt))
            raise
        if rc != 0:
            # The `Failed to create merge worktree: ` PREFIX is load-bearing
            # beyond this module: other test modules construct it verbatim to
            # simulate this failure and docs/legibility/confusion-codebook.yaml
            # keys two entries on it. Only the suffix is free to change.
            #
            # `!r` on both streams so an EMPTY stream renders as a visible ''
            # rather than collapsing into whitespace — distinguishing "git said
            # nothing" from "we never captured it", the ambiguity the archived
            # occurrences left unresolved.
            #
            # git created the target directory before failing, `_merge-` is a
            # PROTECTED_PREFIXES band the reaper never reclaims, and no caller
            # can clear a path this call never returned — so without this
            # rmtree every failure here accretes one permanent directory under
            # worktree_base, feeding the disk pressure ENOSPC reports.
            await remove_tree(merge_wt, ignore_errors=True)
            raise RuntimeError(
                f'Failed to create merge worktree: git worktree add --detach '
                f'{merge_wt} {checkout_ref} failed after {attempts} attempt(s) '
                f'(rc={rc}); stderr={err!r}; stdout={out!r}'
            )

        logger.info(f'Created merge worktree at {merge_wt} (HEAD={pre_merge_sha[:8]})')
        return merge_wt, pre_merge_sha.strip()

    async def remove_merge_worktree_guarded(
        self, path: Path, *, reason: str,
    ) -> RemovalOutcome:
        """Remove a merge worktree, gated by its merge-verify flock (C1).

        PRD: docs/prds/merge-worktree-lifecycle-integrity.md, task alpha.

        Acquire-then-remove, never check-then-remove: non-blocking try-
        acquires *path*'s per-lane merge-verify flock
        (:func:`~orchestrator.verify_cancel.lane_lock_path`, the SAME inode
        a verify holds via :meth:`merge_verify_lease`) and HOLDS it across
        the ``git worktree remove`` — so no verify can start in the window
        between a liveness check and the delete (the incident's 23s
        TOCTOU). A live holder makes the non-blocking acquire fail
        immediately, in which case removal is skipped
        (``'skipped_lease_held'``, logged as a single WARNING naming the
        holder) rather than deferred or retried; a dead or stale
        holder's flock is auto-released by the kernel, so the acquire
        simply succeeds and removal proceeds (fail-open, intrinsic to
        flock — this method never consults holder liveness directly). The
        holder-pgid rendezvous file is read ONLY to name the holder in
        that WARNING — a best-effort, fail-open diagnostic hint, never a
        removal gate.

        That WARNING carries TWO attributions, and ``rendezvous pgid=None``
        in it is EXPECTED, not a defect: this method only reaches the refusal
        on an EPHEMERAL lane (persistent ones return ``'skipped_persistent'``
        above), and as of task 4189 an ephemeral :meth:`merge_verify_lease`
        deliberately does not write the global rendezvous — so the cold-shadow
        verify / drift check / DF-2822 cross-check that most often holds the
        lane against this reaper is invisible to it. The kernel clause
        (:func:`_lane_lock_holder_facts` over ``/proc/locks``) is what actually
        names such a holder, and is fail-open in the same way: an unreadable
        ``/proc`` degrades the clause, never the outcome.

        **Persistent-worktree exemption**: if *path* resolves to
        :attr:`persistent_merge_worktree_path` OR
        :attr:`persistent_offline_deep_worktree_path`, this method returns
        ``'skipped_persistent'`` WITHOUT touching any flock — both
        persistent worktrees survive across attempts and across verify
        failures regardless of lease state, so there is nothing to
        serialize against.

        On the tree-gone outcomes (``'removed'`` / ``'not_present'``) the
        sibling ``<path>.lock`` flock file is unlinked while the flock is
        still held (mirroring :meth:`ephemeral_worktree`), so an ephemeral
        merge-worktree removal leaves no orphan ``_merge-<uuid>.lock`` behind.
        The lock is NEVER unlinked on ``'skipped_lease_held'`` (this call did
        not acquire it — a live holder's lock is left untouched), on
        ``'skipped_lock_error'`` (likewise not acquired), or on ``'failed'``
        (the tree, and thus its lane, survives). This differs from
        :meth:`merge_verify_lease`, whose persistent-lane lock is
        deliberately retained across attempts.

        **Unopenable lock**: :func:`~orchestrator.verify_cancel.
        acquire_merge_verify_flock` prepares the lock file (``mkdir`` +
        ``os.open``) BEFORE its bounded-wait loop, so ENOSPC, EACCES, EMFILE
        or EROFS raises out of it rather than returning the ``None`` that
        means "contended". This method catches that ``OSError``, logs a
        single WARNING, and returns ``'skipped_lock_error'`` — it never
        propagates, because :meth:`cleanup_merge_worktree` documents a
        never-raises contract on top of it. The outcome is deliberately
        distinct from ``'failed'``: a failed open confirms NOTHING about
        live holders (a verify can hold the flock on an existing lock inode
        while our own open fails), so the tree is left intact for the merge
        reaper — exactly as for ``'skipped_lease_held'`` — and must never
        reach cleanup's force-rmtree fallback.

        **Unrunnable git removal**: :func:`_run` likewise raises before the
        child ever executes — :class:`WorktreeMissing` (a
        ``FileNotFoundError``, hence an ``OSError``) when ``project_root``
        has vanished, or a bare ``OSError`` from
        ``asyncio.create_subprocess_exec`` under EMFILE/ENOMEM. That is the
        SAME fd/memory exhaustion that can fail the lock open, so both
        escapes co-occur; this method catches it too, logs a single WARNING
        and returns ``'failed'``. ``'failed'`` — not a second skip literal —
        because by then the flock IS held: the lease acquire has already
        proved no live holder, which is precisely what licenses cleanup's
        force-rmtree, and "git's removal did not succeed, the tree survives"
        is exactly what ``'failed'`` already means. Both catches are narrow
        (``OSError`` only) so ``CancelledError`` and programmer errors stay
        loud. Together they make this method total with respect to
        ``OSError``: every other call in its body — :func:`lane_lock_path`
        (pure path math), :meth:`Path.exists`/:meth:`Path.resolve` and
        :meth:`is_persistent_merge_lane` (which swallow ``OSError`` by
        contract), :func:`_register_held_lane_lock`,
        :func:`read_lock_holder_pgid`, :func:`_lane_lock_holder_facts` and
        :func:`_release_and_forget_held_lane_lock` — already suppresses its
        own.

        *reason* is a short caller-supplied label (e.g. the calling
        function's name) recorded in logs for diagnostics.
        """
        if self.is_persistent_merge_lane(path):
            logger.debug('remove_merge_worktree_guarded: persistent merge worktree retained: %s', path)
            return 'skipped_persistent'
        if path.resolve() == self.persistent_offline_deep_worktree_path.resolve():
            logger.debug('remove_merge_worktree_guarded: persistent offline-deep worktree retained: %s', path)
            return 'skipped_persistent'

        lock_path = lane_lock_path(path)
        # acquire_merge_verify_flock's `path.parent.mkdir(...)` + `os.open(...)`
        # run BEFORE its own bounded-wait try, so a lock file that cannot be
        # prepared at all (ENOSPC/EACCES/EMFILE/EROFS) raises rather than
        # returning the None that means "contended". Degrade to a distinct skip
        # instead of propagating: this method backs cleanup_merge_worktree's
        # "Never raises" contract. OSError ONLY — never bare Exception —
        # so CancelledError keeps propagating and a non-OSError programmer
        # error stays loud (loud-over-silent-degradation). The return sits
        # BEFORE the try/finally below so `unlink_lock` stays False (we never
        # unlink a lock we did not acquire) and the release never sees no fd.
        try:
            fd = acquire_merge_verify_flock(lock_path, 0.0)
        except OSError as exc:
            logger.warning(
                'remove_merge_worktree_guarded: cannot open lane lock %s (%s); '
                'skipping removal of %s (reason=%s) -- lease unconfirmed, leaving '
                'for the merge reaper',
                lock_path, exc, path, reason,
            )
            return 'skipped_lock_error'
        if fd is not None:
            # Registered like every other in-process lane-lock hold (task 3081):
            # this acquire is sub-millisecond and ephemeral-lane-only, but
            # merge_verify_lease(lane_dir=...) can be handed an ephemeral lane
            # (the DF 2822 per-land cross-check), so the inodes CAN coincide.
            # Layer (2) of the leak predicate is only sound if the registry is
            # COMPLETE, and a leak report is a loud human escalation that must
            # never be reachable from a legitimate hold.
            _register_held_lane_lock(fd, lock_path)
        if fd is None:
            # TWO attributions, because neither alone covers the holder set.
            #
            # The global holder-pgid rendezvous names a PERSISTENT-lane verify
            # (and the host verify-merge CLI span, which writes the same fixed
            # key) — but as of task 4189 an EPHEMERAL `_merge-<hash>` lease
            # deliberately never writes it, and this method only ever reaches
            # here on an ephemeral lane (persistent ones returned
            # 'skipped_persistent' above). So `pgid=None` is now EXPECTED in
            # exactly the case 4189 makes routine: a cold-shadow verify, a
            # drift check, or the DF-2822 cross-check holding its own throwaway
            # lane while the reaper tries to remove it. Before 4189 this log
            # named the right pgid only ACCIDENTALLY, because the ephemeral
            # lease wrote the global key it had no business writing.
            #
            # Kernel attribution replaces that accident with the real thing:
            # /proc/locks names whoever actually holds THIS lane's flock — the
            # gate that just refused us — for the persistent and ephemeral
            # holder alike. This is the reaper's ONLY attribution for a refused
            # removal, so it must not go blank on the common path.
            #
            # Both remain fail-open diagnostics and neither is a removal gate:
            # read_lock_holder_pgid returns None on any read error, and
            # lane_lock_holder_pids returns [] on an unreadable /proc, so
            # _lane_lock_holder_facts degrades its clause rather than raising
            # inside a method that backs cleanup_merge_worktree's never-raises
            # contract. Unlike the two acquire-timeout sites, no settled
            # snapshot is threaded in here: nothing downstream branches on the
            # holder set, so a rare empty read costs a clause, not a decision.
            holder = read_lock_holder_pgid(self.worktree_base)
            logger.warning(
                'remove_merge_worktree_guarded: merge-verify lease held by live '
                'holder (rendezvous pgid=%s; %s); skipping removal of %s '
                '(reason=%s) -- leaving for the merge reaper',
                holder, _lane_lock_holder_facts(lock_path), path, reason,
            )
            return 'skipped_lease_held'
        # Only unlink the sibling ``.lock`` file when THIS call both acquired
        # the flock and drove the tree gone (removed/not_present) — never on
        # 'failed' (the tree, and thus its lane, survives) and never on
        # 'skipped_lease_held' (we did not acquire the lock, so we must never
        # yank a live holder's lock file). See the unlink_lock finally below.
        unlink_lock = False
        try:
            if not path.exists():
                unlink_lock = True
                return 'not_present'
            try:
                rc, _, err = await _run(
                    _merge_worktree_remove_argv(path), cwd=self.project_root,
                )
            except OSError as exc:
                # The SECOND escape from cleanup_merge_worktree's never-raises
                # contract: _run can raise before the child ever executes --
                # WorktreeMissing (a FileNotFoundError, so an OSError) when
                # project_root has vanished, or a bare OSError out of
                # asyncio.create_subprocess_exec under EMFILE/ENOMEM. EMFILE is
                # the pointed case: fd exhaustion fails the lock open above AND
                # this spawn from one root cause, so guarding only the former
                # would leave the contract false under exactly the condition
                # that motivated it.
                #
                # Degrade to 'failed', NOT to 'skipped_lock_error': we HOLD the
                # flock here, so the lease acquire already proved there is no
                # live holder -- the exact premise that licenses cleanup's
                # force-rmtree fallback. 'failed' is also the honest reading of
                # this state ("git's removal did not succeed, the tree
                # survives"), so it needs no new outcome literal. OSError ONLY,
                # never bare Exception: CancelledError must keep propagating,
                # and degrading a programmer error to 'failed' would be worse
                # than raising, since 'failed' routes to a destructive fallback.
                logger.warning(
                    'remove_merge_worktree_guarded: git worktree remove could not '
                    'run for %s (reason=%s): %s -- treating as failed; the lease '
                    'was held, so the tree is unleased and the caller may reclaim it',
                    path, reason, exc,
                )
                return 'failed'
            if rc == 0:
                logger.info(
                    'remove_merge_worktree_guarded: removed %s (reason=%s)', path, reason,
                )
                unlink_lock = True
                return 'removed'
            logger.warning(
                'remove_merge_worktree_guarded: failed to remove %s (reason=%s): %s',
                path, reason, err,
            )
            return 'failed'
        finally:
            # Unlink the lock file BEFORE releasing/closing the flock, mirroring
            # ephemeral_worktree (git_ops.py ~1797): a contender that opens the
            # path after our unlink necessarily creates a fresh inode, so it can
            # never observe the lock we are about to drop. Unlinking on the
            # tree-gone outcomes keeps the merge-worktree lane from leaving an
            # orphan ``_merge-<uuid>.lock`` behind — the ephemeral lane no longer
            # exists to serialize against, unlike merge_verify_lease's persistent
            # lane whose lock is deliberately retained across attempts.
            if unlink_lock:
                with contextlib.suppress(Exception):
                    os.unlink(lock_path)
            # Kernel release + registry pop, atomically (task 3081).  The
            # registration above captured the fd's INODE, so the unlink just
            # performed cannot re-point it at whatever a contender may since
            # have created at this path.
            _release_and_forget_held_lane_lock(fd)

    async def cleanup_merge_worktree(self, merge_wt: Path) -> None:
        """Remove a temporary merge worktree, crash-safely (task 2922).

        Routes through the C1 guarded primitive,
        :meth:`remove_merge_worktree_guarded` — lease-held trees are
        *skipped* (leaving them for the merge reaper) rather than
        force-removed out from under a live verify, and the persistent
        worktrees are exempted. This method inspects the primitive's
        returned outcome and, ONLY on ``'failed'``, applies a crash-safe
        filesystem fallback for the task-2922 shape-1 leak.

        Shape-1 is the canonical trigger: an interrupted teardown
        (SIGTERM/restart mid-merge) leaves a full ``_merge-<uuid>`` checkout
        on disk while its ``.git/worktrees/<name>`` admin dir is already
        gone, so ``git worktree remove --force`` errors ('not a working
        tree') and the primitive returns ``'failed'`` and LEAVES the tree
        (its pinned contract — see task 2924's
        ``test_non_worktree_directory_returns_failed``). But ``'failed'`` is
        NOT proof of shape-1 specifically: it is simply *any* non-zero git
        worktree removal — a transient filesystem/I/O error yields it too.
        The fallback deliberately does NOT try to distinguish the cause; it
        force-removes any unleased ``_merge-`` tree git could not remove,
        whatever the reason. That is
        safe here because merge worktrees are throwaway/ephemeral by
        construction AND ``'failed'`` already means the primitive's lease
        acquire confirmed NO live holder (a live holder yields
        ``'skipped_lease_held'``), so the tree is unleased and safe to
        remove from the filesystem. That premise is exactly why a lock-file
        ``OSError`` deliberately does NOT reach this fallback: the primitive
        degrades it to ``'skipped_lock_error'``, not ``'failed'``, because a
        lock it could not even open confirmed nothing about live holders —
        force-removing on it would reintroduce the 23s TOCTOU C1 exists to
        close, in silence.

        On ``'failed'`` the fallback: (1) band-guards via
        :meth:`_refuse_foreign_band` (defense-in-depth — the outcome check
        is the primary safety gate, but this can never let a
        non-``_merge-`` path be rmtree'd); (2)
        ``remove_tree(..., ignore_errors=True)`` the on-disk tree git can
        no longer remove; (3) unlinks the sibling :func:`lane_lock_path`
        ``.lock`` (the primitive RETAINS it on ``'failed'``, so we clear the
        now-orphaned lane lock, honouring the no-leak convention); (4)
        :meth:`_prune_registrations` clears any dangling admin entry. The
        order — remove-tree-then-prune — leaves at most the inverse shape
        (admin entry without a tree), which :meth:`_prune_registrations`
        reclaims even when git has it locked, so an interrupted teardown is
        always completable by a later sweep.

        Every other outcome (``'removed'`` / ``'not_present'`` / the three
        ``'skipped_*'``, including ``'skipped_lock_error'``) returns
        immediately, so a live-leased tree, a tree whose lease could not be
        established, and the warm persistent lanes are NEVER force-removed.

        **Observability caveat**: this method returns ``None``, so the
        primitive's outcome is DISCARDED here and a ``'skipped_lock_error'``
        reached through this path is visible only as the primitive's single
        WARNING — there is no event or escalation keyed on it. A durable
        EACCES/EROFS/ENOSPC on the lane therefore accumulates ``_merge-``
        trees quietly, backstopped only by the age-keyed worktree ledger.
        Callers that need it structurally should use
        :meth:`remove_merge_worktree_guarded` directly and emit the outcome
        themselves, as merge_queue's cancel-retire arms already do.
        Never raises. The primitive absorbs BOTH ``OSError`` escapes on the
        way here — preparing the lane lock file (→ ``'skipped_lock_error'``,
        tree retained) and a ``git worktree remove`` that cannot spawn at
        all, i.e. :class:`WorktreeMissing` or EMFILE/ENOMEM out of
        ``create_subprocess_exec`` (→ ``'failed'``, lease already confirmed,
        so the fallback below is licensed). The two matter together because
        fd exhaustion fails both from one root cause. Downstream of the
        primitive nothing else can raise either: ``remove_tree`` runs with
        ``ignore_errors=True``, the ``.lock`` unlink is wrapped in
        :func:`contextlib.suppress`, and both
        :meth:`_refuse_foreign_band` and :meth:`_prune_registrations` carry
        their own documented never-raise guarantees. Only a
        ``BaseException`` deliberately let through — notably
        ``CancelledError``, and a programmer error escaping the narrow
        ``except OSError`` guards — still propagates, which is the intended
        loud-over-silent behaviour and is pinned by
        ``test_non_oserror_from_git_removal_propagates``.

        Idempotent — a re-call sees the tree already gone → primitive
        ``'not_present'`` → early return.
        """
        outcome = await self.remove_merge_worktree_guarded(
            merge_wt, reason='cleanup_merge_worktree',
        )
        if outcome != 'failed':
            return

        # Crash-safe fallback (task 2922): the guarded git removal returned
        # 'failed' — i.e. ANY non-zero git worktree removal. Most commonly the
        # shape-1 case (the .git/worktrees/<name> admin dir was already removed
        # by an interrupted teardown), but a transient FS/I/O error too. We
        # intentionally do NOT distinguish the cause: the
        # primitive's lease acquire already confirmed no live holder, so we
        # force-remove this unleased throwaway _merge- tree git could no longer
        # remove, whatever the reason. The band guard is defense-in-depth over
        # the outcome check; it can never fire for a genuine _merge- path.
        if self._refuse_foreign_band(
            merge_wt, frozenset({'_merge-'}), 'cleanup_merge_worktree',
        ):
            return
        logger.warning(
            'cleanup_merge_worktree: git worktree remove failed for %s — '
            'commonly the admin dir was already removed by an interrupted '
            'teardown; applying crash-safe rmtree fallback (task 2922 shape-1)',
            merge_wt,
        )
        await remove_tree(merge_wt, ignore_errors=True)
        # The primitive retains the sibling .lock on 'failed'; unlink it now
        # that the lane is gone (mirrors the primitive's 'removed'-path unlink).
        with contextlib.suppress(Exception):
            os.unlink(lane_lock_path(merge_wt))
        await self._prune_registrations(context='cleanup_merge_worktree')

    async def create_ephemeral_verify_worktree(self, sha: str) -> Path:
        """Create a detached ``_merge-<uuid>`` worktree at *sha* for one cold verify run.

        Thin public wrapper over :meth:`_create_merge_worktree`.  Its callers
        are the merge lane's drift check, shadow compare and warm-pool cold
        fallbacks, and ``orchestrator verify-task``.  The returned worktree is:

        * Checked out at *sha* (detached HEAD).
        * Named ``_merge-<uuid>`` — NEVER the fixed ``_merge-verify`` path.
        * Intended for a single cold verify run; callers must remove it via
          :meth:`cleanup_merge_worktree` (in a ``finally`` block) after use.

        Unlike the warm :meth:`reset_persistent_merge_worktree` path, this
        worktree has no retained ``target/`` warmth — it is a true from-scratch
        cold verify worktree.

        Args:
            sha: The commit to check out in the new worktree.

        Returns:
            Path to the freshly created ephemeral worktree directory.
        """
        wt, _ = await self._create_merge_worktree(base_sha=sha)
        return wt

    @property
    def persistent_merge_worktree_path(self) -> Path:
        """Fixed path for the persistent warm merge-verify worktree.

        Always ``<worktree_base>/_merge-verify``.  The path is independent of
        the ``git.persistent_merge_worktree`` knob — the property always
        returns the canonical location so callers can compare against it even
        when the feature is off.
        """
        return self.worktree_base / PERSISTENT_MERGE_WORKTREE_NAME

    def is_persistent_merge_lane(self, path: Path) -> bool:
        """Does *path* name the singleton PERSISTENT merge-verify lane?

        The ONE spelling of the "is this the persistent merge lane?"
        comparison (task 4189). Several call sites answered it with
        hand-copied ``.resolve()`` pairs whose AGREEMENT is load-bearing:
        :meth:`merge_verify_lease` gates the global holder-pgid rendezvous on
        it (an ephemeral lane must never write or remove that single fixed-key
        file), and :meth:`remove_merge_worktree_guarded` gates its
        ``'skipped_persistent'`` exemption on it (the persistent lane survives
        across attempts and is never removed). A site that drifted — to a bare
        ``==``, or to "was a *lane_dir* argument passed at all" — would
        misclassify the persistent lane as ephemeral and silently stop
        recording the rendezvous for a genuine persistent-lane verify,
        re-opening the warm-lane clobber the lease exists to prevent.

        ``.resolve()`` on BOTH sides, so a symlinked ``.worktrees`` pool mount
        or a caller-supplied relative/``..``-bearing path still compares equal
        to the canonical location. Non-strict :meth:`Path.resolve` swallows
        ``OSError`` by contract, which is what lets
        :meth:`remove_merge_worktree_guarded` keep its
        total-with-respect-to-``OSError`` contract while calling this.

        The merge lane's LOCAL-dispatch gate ("should I take a lease at
        all?", ``merge_lane/worker.py``) calls this too (task 4575).

        :attr:`persistent_offline_deep_worktree_path` is deliberately NOT
        covered here — it is a different lane with a different owner, and only
        :meth:`remove_merge_worktree_guarded` cares about it (as a separate,
        separately-logged exemption).
        """
        return path.resolve() == self.persistent_merge_worktree_path.resolve()

    @property
    def persistent_offline_deep_worktree_path(self) -> Path:
        """Fixed path for the second persistent warm worktree (offline-deep lane).

        Always ``<worktree_base>/_offline-deep``.  Dedicated to the β2
        offline-deep lane worker (task 1952, PRD δ / §5 C5) — reset in place,
        retaining its own ``target/``, and NEVER sharing or overlaying the
        merge lane's ``target/`` (see :attr:`persistent_merge_worktree_path`).
        The path is independent of the ``git.persistent_offline_deep_worktree``
        knob — the property always returns the canonical location so callers
        can compare against it even when the feature is off.
        """
        return self.worktree_base / PERSISTENT_OFFLINE_DEEP_WORKTREE_NAME

    @property
    def _merge_verify_artifact_path(self) -> Path:
        """Path of the build-artifact directory inside the persistent _merge-verify worktree.

        ``persistent_merge_worktree_path / reap_build_artifact_dirs[0]``
        (``<worktree_base>/_merge-verify/target`` by default when
        ``reap_build_artifact_dirs`` is empty).

        This is the single canonical spelling used as the *advancing* side in
        :meth:`refresh_warm_base` and as the derived default in
        :attr:`warm_lane_base_target_path`, so both stay in sync automatically.
        """
        artifact_dir = (
            self.config.reap_build_artifact_dirs[0]
            if self.config.reap_build_artifact_dirs
            else 'target'
        )
        return self.persistent_merge_worktree_path / artifact_dir

    @property
    def warm_lane_base_target_path(self) -> Path:
        """Absolute path of the warm BASE target/ to CoW-seed lane target/ from.

        Resolution order:
        1. ``config.warm_lane_base_target_dir`` when explicitly set (override).
        2. :attr:`_merge_verify_artifact_path`
           (derived default: ``<worktree_base>/_merge-verify/target``).
        """
        if self.config.warm_lane_base_target_dir is not None:
            return Path(self.config.warm_lane_base_target_dir)
        return self._merge_verify_artifact_path

    def _warm_lane_base_resolvable(self) -> WarmBaseHealth:
        """Tri-state health check of the warm-lane CoW seed base (task 2061).

        Resolves :attr:`warm_lane_base_target_path` with the SAME D8 rule as
        :meth:`_seed_warm_lane` (``base.parent / base.readlink()`` for a
        symlink base, NOT ``Path.resolve()`` — avoids tmp-prefix
        canonicalization drift) so this check's verdict matches what a real
        seed invocation would experience, then checks the concrete gen dir
        exists and is non-empty.

        Pure filesystem check (is_symlink/readlink/exists/one iterdir-next) —
        synchronous, no subprocess, no await.  Called directly from the
        pre-acquire gate in :meth:`acquire_warm_lane` and, via the Harness's
        injected async probe, once per scheduler tick (see
        ``Scheduler._apply_warm_base_hard_down_watchdog``).

        The natural clear for a host-scoped hard-down latch built on this
        probe is :meth:`refresh_warm_base` (git_ops.py ~1659) successfully
        rebuilding/advancing the base — once it does, this method observes
        the newly-populated concrete gen dir and returns ``OK`` again.

        Returns:
            WarmBaseHealth.OK — concrete gen dir exists and is non-empty.
            WarmBaseHealth.ABSENT — concrete gen dir is missing or empty.
            WarmBaseHealth.INDETERMINATE — a stat/readlink error occurred
                (e.g. non-directory base, torn read racing a concurrent
                rewrite).  Fail-safe: never treated as ABSENT by callers.

        Deliberately NOT memoized/cached (reviewer_comprehensive performance,
        task 2061 amendment pass): every call is a small, bounded number of
        syscalls (a stat/readlink, then at most one ``next(iterdir())`` that
        stops after its first entry — never a full directory scan or
        recursive walk), regardless of how large the base directory is. This
        keeps the check cheap enough to call unconditionally from the
        per-tick probe (``Scheduler._apply_warm_base_hard_down_watchdog``,
        once per scheduler tick) and from the pre-acquire gate in
        :meth:`acquire_warm_lane` (once per lane-acquire attempt) without
        throttling. Caching would also delay observing a genuine recovery by
        up to one cache TTL, undermining the "auto-clears within seconds"
        behaviour documented on the scheduler watchdog above.
        """
        try:
            base_path = self.warm_lane_base_target_path
            if base_path.is_symlink():
                # D8: resolve relative-sibling symlink (target -> .gen.N) to
                # the concrete gen dir — same join _seed_warm_lane uses.
                gen_dir = base_path.parent / base_path.readlink()
            else:
                gen_dir = base_path
            if not gen_dir.exists():
                return WarmBaseHealth.ABSENT
            try:
                next(gen_dir.iterdir())
            except StopIteration:
                return WarmBaseHealth.ABSENT
            return WarmBaseHealth.OK
        except OSError:
            logger.debug(
                '_warm_lane_base_resolvable: stat/readlink error resolving '
                'warm base — treating as INDETERMINATE (fail-safe)',
                exc_info=True,
            )
            return WarmBaseHealth.INDETERMINATE

    #: Name of the counter file used to persist the verify attempt count across
    #: stateless CLI invocations.  Scope is **per-project-worktree** — the file
    #: lives under ``worktree_base`` (``project_root / config.worktree_dir``), so
    #: a single laptop host running ``verify-merge`` for multiple projects keeps
    #: independent counters per project.  The file is never inside a registered
    #: worktree, so it is never pruned or git-cleaned.
    _VERIFY_ATTEMPT_COUNTER_FILENAME: str = '.merge_verify_host_attempts'

    def _bump_host_verify_attempt_count(self) -> int:
        """Read, increment, and persist the per-project-worktree verify attempt counter.

        The counter is stored as a plain integer in
        ``<worktree_base>/.merge_verify_host_attempts`` so that it survives
        across the stateless ``orchestrator verify-merge`` CLI invocations
        (each invocation is a fresh process; an in-memory counter cannot
        persist on the laptop host).  The counter is **per-project-worktree**:
        a single host running verify-merge for multiple projects has one
        independent counter file per project under that project's
        ``worktree_base``.

        A missing or corrupt counter file is treated as count 0 so the next
        call returns 1 — fail-safe, no exception raised.

        The non-atomic read / modify / write is safe because the per-host
        serial invariant enforced by
        :func:`~orchestrator.merge_lane.worker.enforce_persistent_worktree_serial_lane`
        guarantees that at most one ``verify-merge`` process runs at a time on
        this host for this project.

        Returns:
            The new 1-based attempt count after the increment.
        """
        counter_file = self.worktree_base / self._VERIFY_ATTEMPT_COUNTER_FILENAME
        # Read existing count; treat missing/corrupt file as 0 (fail-safe)
        try:
            current = int(counter_file.read_text().strip())
        except (FileNotFoundError, ValueError, OSError):
            current = 0
        new_count = current + 1
        # Ensure worktree_base exists before writing
        self.worktree_base.mkdir(parents=True, exist_ok=True)
        counter_file.write_text(str(new_count))
        return new_count

    async def acquire_host_verify_worktree(self, merge_sha: str) -> Path:
        """Acquire a verify worktree for the laptop (host-side) verify-merge CLI.

        Mirrors :func:`~orchestrator.merge_lane.worker._acquire_warm_verify_worktree`
        for the off-host CLI path (PRD §8 η / §A invariant 4).  Picks between
        the warm fixed-path worktree and a fresh ephemeral worktree based on
        the ``git.persistent_merge_worktree`` knob and the per-host safety
        valve (PRD §10 invariant 6).

        **Warm path** (knob ON, safety valve not due):
            Calls :meth:`reset_persistent_merge_worktree` which creates or
            resets-in-place the fixed ``_merge-verify`` worktree retaining
            build-artifact dirs (invariants 1+4).  Returns the fixed path.

        **Ephemeral path** (knob OFF or safety valve due):
            Calls :meth:`_create_merge_worktree` for a fresh ``_merge-<uuid>``
            worktree.  The valve fires on ``attempt % every_n == 0`` (1-based,
            every_n > 0), mirroring :func:`~orchestrator.merge_lane.worker._safety_valve_due`
            but inlined to avoid a git_ops→merge_queue import cycle.  Returns
            the ephemeral path; ``cleanup_merge_worktree`` will remove it in
            the caller's finally block (invariant 6: cold verify, target NOT
            retained).

        Args:
            merge_sha: The merge commit SHA to check out (passed to
                :meth:`reset_persistent_merge_worktree` or
                :meth:`_create_merge_worktree` as appropriate).

        Returns:
            The worktree path to use for verification.
        """
        if not self.config.persistent_merge_worktree:
            # Knob off — ephemeral path (byte-identical to today's behavior)
            wt, _ = await self._create_merge_worktree(base_sha=merge_sha)
            return wt

        # Bump the disk-persistent counter; check the valve predicate inline
        attempt = self._bump_host_verify_attempt_count()
        every_n = self.config.persistent_merge_worktree_safety_valve_every_n
        # Inlined from merge_queue._safety_valve_due to avoid an import cycle
        # (merge_queue already imports git_ops).
        due = every_n > 0 and attempt > 0 and attempt % every_n == 0

        if due:
            # Safety-valve fired: use a fresh ephemeral worktree so that a
            # true cold verify runs without a retained target/ (invariant 6).
            wt, _ = await self._create_merge_worktree(base_sha=merge_sha)
            return wt

        # Warm path: reset the fixed worktree in place (invariants 1+4).
        return await self.reset_persistent_merge_worktree(merge_sha)

    async def reap_merge_verify_survivors(self, *, grace_secs: float = 5.0) -> bool:
        """One-time STARTUP SURVIVOR BARRIER for the warm ``_merge-verify`` lane
        (task 2828, limb 1 — the restart-collateral clobber).

        On orchestrator restart the merge_verify flock dies with the process
        and the holder-pgid lease goes stale (its pgid is dead →
        :meth:`_merge_verify_lease_active` is fail-OPEN → False).  But the
        PREVIOUS run's verify subtree (bash → cargo → rustc, ``setsid``'d /
        reparented to init) can still be ALIVE under
        :attr:`persistent_merge_worktree_path`.  The merge worker's first
        :meth:`reset_persistent_merge_worktree` then ``git reset --hard`` +
        ``git clean -xfd``s that tree, clobbering the live build out from
        under itself — BOTH existing guards are blind to such a survivor (the
        flock holder and the lease pgid both died with the parent).

        This barrier scans /proc for process groups whose cwd / an open fd /
        an mmap'd path falls at-or-under the ``_merge-verify`` subtree and
        reaps them (SIGTERM → bounded wait → SIGKILL) BEFORE the worker loop
        starts, hence before that first reset can run.  The Harness invokes it
        once from :meth:`Harness._launch_merge_worker_loop`, immediately before
        creating the merge-worker task.

        Scope + fail-open: confined to the LOCAL in-process lane
        (``git.persistent_merge_worktree`` on); best-effort reap of same-user
        orphans (SIGKILL essentially always succeeds).  Our OWN process group
        is excluded (``exclude_pgids``) so the barrier never signals itself.
        On the rare non-clearable residual it returns ``False`` and logs a
        loud ERROR (surfacing, not silencing, the hazard) rather than crashing
        startup — the caller treats the barrier as best-effort.  The blocking
        /proc scan + reap runs off the event loop via :func:`asyncio.to_thread`
        so it never stalls other coroutines.

        Returns:
            ``True`` when the lane is clear (knob off, nothing found, or every
            survivor reaped); ``False`` when a residual group is still alive
            after the reap.
        """
        if not self.config.persistent_merge_worktree:
            # Knob off — no fixed warm lane to protect (nothing to scan/reap).
            return True

        root = str(self.persistent_merge_worktree_path)
        own_pgid = os.getpgrp()

        def _scan_reap_rescan() -> tuple[
            set[int], dict[int, str], dict[int, str], set[int]
        ]:
            found = scan_process_groups_under_path(
                root, exclude_pgids=frozenset({own_pgid}),
            )
            if not found:
                return set(), {}, {}, set()
            # task 2828 amend (reviewer_comprehensive, robustness): snapshot each
            # group's member processes (pid / comm / cmdline) WHILE THEY ARE
            # STILL ALIVE — before the reap below — so the WARNING identifies
            # exactly what was killed.  The reap targets any same-user group by
            # PATH signal (cwd / fd / mmap under the lane), NOT by toolchain
            # comm, so it can also catch an operator's interactive shell or
            # debugger cwd'd under the lane mid-incident; logging the cmdline
            # lets them tell after the fact that their own session was the
            # casualty (snapshot_process_group never raises).
            snapshots = {pgid: snapshot_process_group(pgid) for pgid in found}
            outcomes = reap_process_groups(found, grace_secs=grace_secs)
            remaining = scan_process_groups_under_path(
                root, exclude_pgids=frozenset({own_pgid}),
            )
            return found, snapshots, outcomes, remaining

        found, snapshots, outcomes, remaining = await asyncio.to_thread(
            _scan_reap_rescan
        )

        if not found:
            return True

        logger.warning(
            'reap_merge_verify_survivors: found %d orphaned process group(s) '
            '%s under the warm merge-verify lane %s (a previous-run verify '
            'subtree survived restart); reap outcomes=%s. Reaped process '
            'group details (pid/comm/cmdline captured pre-reap, so an operator '
            'can identify a same-user session caught by the path-based reap):'
            '\n%s',
            len(found), sorted(found), root, outcomes,
            '\n'.join(snapshots[pgid] for pgid in sorted(snapshots)),
        )

        if remaining:
            logger.error(
                'reap_merge_verify_survivors: %d process group(s) %s STILL '
                'alive under %s after reap — the first '
                'reset_persistent_merge_worktree may clobber a live tree '
                '(fail-open: this barrier is best-effort)',
                len(remaining), sorted(remaining), root,
            )
            return False

        return True

    async def reset_persistent_merge_worktree(self, merge_commit: str) -> Path:
        """Create or reset-in-place the persistent warm merge-verify worktree.

        **Create-once path** (worktree not yet registered):
            ``git worktree add --detach <fixed_path> <merge_commit>``

        **Reset-in-place path** (worktree already registered):
            ``git reset --hard <merge_commit>`` followed by
            ``git clean -xfd -e <dir>`` for each dir in
            ``config.reap_build_artifact_dirs`` — so the source tree is
            bit-identical to a fresh checkout of *merge_commit* while
            build-artifact dirs (e.g. ``target/``) are retained (PRD §10
            invariant 1: source bit-identical to fresh checkout; build-cache
            dirs retained for warmth).

        Returns the fixed path (:attr:`persistent_merge_worktree_path`).
        Raises :exc:`RuntimeError` on git failure (mirrors
        :meth:`_create_merge_worktree`).
        Raises :exc:`MergeVerifyLeaseContended` (task 3003) on a bounded-wait
        timeout acquiring the lane lock below (fail-CLOSED — a live reify/DF
        holder must block the mutation, never be silently ignored).  The
        typed class is load-bearing, not decoration: the tree is untouched,
        so the caller is expected to DEFER the whole dispatch (requeue and
        retry later), NOT to classify it as a merge/verify failure.  A bare
        ``RuntimeError`` here used to be mapped to a deterministic-reason
        ``MergeOutcome('blocked')`` by the merge worker's generic handler,
        whose identical signature on every attempt tripped
        ``consecutive_merge_thrash`` into a false-positive human escalation.
        The raise is deliberately SITE-LOCAL to the acquire — the git
        failures inside the body below stay plain ``RuntimeError`` so a
        genuine git fault still classifies as blocked.
        Raises :exc:`LaneLockSelfOwnedLeak` (task 3081, D8/B13) — a SUBCLASS
        of the above, so every caller keeps working unchanged — when that
        same timeout is caused by a lane lock the kernel attributes to THIS
        process with no registered in-process hold and no live verify.  That
        is a leaked fd, not contention: nothing will release it before process
        exit, so deferring will never succeed.  The two were previously
        indistinguishable, which is why reify ``esc-5548-5`` took roughly
        three hours and manual ``/proc/locks`` forensics to attribute.  The
        tree is left untouched either way — this changes the DIAGNOSIS, not
        the refusal.
        Raises :exc:`MergeVerifyLeaseHeld` (task 2315, BUG 1) BEFORE
        touching the tree at all when a DIFFERENT live process holds the
        merge-verify lease — self pgid is excluded so the normal
        reset-then-verify flow (this orchestrator resetting the worktree
        it is about to verify) is unaffected.

        Holds the shared ``<lane_dir>.lock``
        (:func:`~orchestrator.verify_cancel.lane_lock_path` of *warm_path*)
        across the tree-mutating body below (task 2685, step-4) — the SAME
        lock reify's ``seed-warm-lane.sh`` / ``thin-warm-lane.sh`` /
        ``warm-lane-gc.sh``, DF's own :meth:`_seed_warm_lane`, and
        :meth:`merge_verify_lease` all take. This closes the residual
        window between a reset returning and the caller's later
        :meth:`merge_verify_lease` acquiring its own (separate,
        sequential) hold on the same lock — reset and verify now each
        serialize against reify/DF actors on the one lock, eliminating the
        gap a reseed could previously race through. The bounded-wait
        acquire runs off the event loop (:func:`asyncio.to_thread`) so a
        contended wait never stalls other in-process coroutines.

        Cancellation (task 3081, D8/B12): the acquire goes through the SHARED
        cancellation-guarded seam :meth:`_acquire_lane_flock_off_thread`, so a
        cancelled reset can never orphan the lane lock. The worker thread is
        uninterruptible by design — cancelling this coroutine does not stop the
        acquire — but ownership of any late-won fd transfers to that seam's
        orphan-release callback instead of being discarded. This method
        previously hand-rolled its own :func:`asyncio.to_thread` acquire and so
        opted out of the guarantee: a cancellation racing the acquire left the
        lane locked until process exit, which is reify ``esc-5548-5``.
        """
        warm_path = self.persistent_merge_worktree_path

        holder_pgid = read_lock_holder_pgid(self.worktree_base)
        if self._merge_verify_lease_active() and holder_pgid != os.getpgrp():
            raise MergeVerifyLeaseHeld(warm_path, holder_pgid)

        lock_path = lane_lock_path(warm_path)
        # The ONE cancellation-guarded acquire seam, shared with both leases
        # (task 3081): a fd won after this await is cancelled is released by the
        # seam's orphan callback rather than leaked until process exit.
        fd = await self._acquire_lane_flock_off_thread(
            lock_path, _RESET_WARM_LANE_LOCK_WAIT_SECS,
        )
        if fd is None:
            # ONE SETTLED kernel snapshot for both the decision and the
            # message (tasks 3081, 3783) — see merge_verify_lease's identical
            # read.  Settled = re-read, bounded, only when the snapshot comes
            # back EMPTY, which at this site contradicts the acquire timeout
            # that just produced it (we waited the full wait and did not get
            # the lock).  A lossy empty here used to cost both consumers at
            # once: the message degraded to "no FLOCK holder" and layer (1) of
            # the leak predicate below silently failed OPEN.
            #
            # Safe to await here, and only here: the acquire has already
            # returned None, so NO fd is in flight and a cancellation landing
            # inside the poll cannot orphan the lane (the B12 guarantee is
            # untouched).  The snapshot is therefore taken up to the settle
            # bound LATER than the timeout — a safe asymmetry, because layer
            # (1) can only GAIN a kernel attribution that is TRUE OF THE
            # KERNEL, while layers (2) (_lane_lock_held_in_process) and (3)
            # (_merge_verify_lease_active) are read afterwards and can only
            # VETO, per this module's register-when-in-doubt asymmetry.  That
            # holds only while layer (2) cannot LAG the kernel: an in-process
            # sibling may win this lane during the poll, so the won fd is
            # registered on the acquire's own worker thread rather than after
            # an event-loop hop (_acquire_lane_flock_off_thread, REGISTRATION
            # ORDERING) — otherwise a healthy sibling hold would read here as
            # our own leak.
            holder_pids = await _settled_lane_lock_holder_pids(lock_path)
            # Is this OUR OWN leaked lock rather than a live foreign hold?
            # Asked FIRST (task 3081): the incident's symptom was exactly this
            # timeout, and the leak is invisible unless something asks.  It
            # only ever REPORTS — the fail-CLOSED refusal below is unchanged
            # either way, so the tree is untouched in both cases.
            leak = self._lane_lock_self_owned_leak(
                lock_path,
                _RESET_WARM_LANE_LOCK_WAIT_SECS,
                holder_pids=holder_pids,
                operation='the warm merge-worktree reset',
                protected_path=warm_path,
            )
            if leak is not None:
                raise leak
            # SITE-LOCAL raise (task 3003): scoped to the lock ACQUIRE alone.
            # A live reify/DF actor still holds the lane lock, so the tree is
            # left completely untouched (fail-CLOSED) and the caller must
            # DEFER — this is a transient "come back later," not a merge
            # failure.  The git faults inside the try body below deliberately
            # keep raising plain RuntimeError so a genuine git fault still
            # classifies as 'blocked' rather than looping on a defer.
            raise MergeVerifyLeaseContended(
                lock_path,
                _RESET_WARM_LANE_LOCK_WAIT_SECS,
                operation='the warm merge-worktree reset',
                # Restores the one piece of context the replaced bare
                # RuntimeError carried ('refusing to mutate {warm_path}
                # unprotected'): WHICH tree this refusal is protecting.
                protected_path=warm_path,
                holder_facts=_lane_lock_holder_facts(lock_path, holder_pids),
            )
        try:
            if not await unpin_built_commit(self.project_root):
                logger.warning(
                    'reset_persistent_merge_worktree: could not delete the built-at pin; '
                    'resetting %s anyway', warm_path,
                )
            await self._create_or_reset_persistent_worktree(
                warm_path, merge_commit,
                label='persistent merge worktree', caller='reset_persistent_merge_worktree',
            )
        finally:
            # Paired with the guarded acquire above (task 3081) so the
            # in-process held-fd registry stays symmetric — a hold this method
            # forgot to deregister would look like a leaked lane lock forever
            # after, and a leak report is a loud, human-escalating event.
            self._release_lane_flock(fd)

        return warm_path

    async def reset_persistent_offline_deep_worktree(self, merge_commit: str) -> Path:
        """Create or reset-in-place the second persistent warm worktree (offline-deep lane).

        Dedicated to the offline-deep lane worker (β2, task 1952, PRD δ /
        §5 C5) — modeled on :meth:`reset_persistent_merge_worktree` but at
        its own fixed path (:attr:`persistent_offline_deep_worktree_path`)
        with its own retained ``target/``, NEVER sharing or overlaying the
        merge lane's ``target/`` (C5).

        **Create-once path** (worktree not yet registered):
            ``git worktree add --detach <fixed_path> <merge_commit>``

        **Reset-in-place path** (worktree already registered):
            ``git reset --hard <merge_commit>`` followed by
            ``git clean -xfd -e <dir>`` for each dir in
            ``config.reap_build_artifact_dirs`` — so the source tree is
            bit-identical to a fresh checkout of *merge_commit* while
            build-artifact dirs (e.g. ``target/``) are retained — this
            worktree's OWN warmth, self-warming across resets.

        Returns the fixed path (:attr:`persistent_offline_deep_worktree_path`).
        Raises :exc:`RuntimeError` on git failure (mirrors
        :meth:`reset_persistent_merge_worktree`).
        """
        warm_path = self.persistent_offline_deep_worktree_path
        # The reset retains this worktree's OWN target/, never touching or
        # seeding from the merge lane's target/ (C5).
        await self._create_or_reset_persistent_worktree(
            warm_path, merge_commit,
            label='persistent offline-deep worktree',
            caller='reset_persistent_offline_deep_worktree',
        )
        return warm_path

    @contextlib.asynccontextmanager
    async def screen_lane(
        self, lane: ScreenLane, sha: str, *, lock_wait_secs: float = SCREEN_LANE_LOCK_WAIT_SECS,
    ) -> AsyncIterator[Path]:
        """Yield merge screen *lane* checked out at *sha*, holding its flock for the whole body.

        The flock is the lane's ``<lane>.lock``
        (:func:`~orchestrator.verify_cancel.lane_lock_path`), the one
        warm-lane-gc and the seed scripts take, held across the body and not
        just the reset, so nothing mutates the tree under test. The lane is
        created once or reset in place to *sha*, keeping
        :data:`SCREEN_LANE_RETAINED` warm across screens.

        Raises :exc:`ScreenLaneUnavailable`, with the lane untouched, when the
        flock is not won within *lock_wait_secs*: the caller falls back to
        :meth:`ephemeral_worktree` with ``WorktreeKind.MERGE_SCREEN``. Raises
        :exc:`RuntimeError` on a git failure.
        """
        path = self.worktree_base / lane.value
        lock_path = lane_lock_path(path)
        fd = await self._acquire_lane_flock_off_thread(lock_path, lock_wait_secs)
        if fd is None:
            raise ScreenLaneUnavailable(lane, lock_path, lock_wait_secs)
        try:
            await self._create_or_reset_persistent_worktree(
                path, sha, label=f'merge screen lane {lane.value}', caller='screen_lane',
                also_retain=SCREEN_LANE_RETAINED,
            )
            yield path
        finally:
            self._release_lane_flock(fd)

    async def _create_or_reset_persistent_worktree(
        self, path: Path, sha: str, *, label: str, caller: str, also_retain: tuple[str, ...] = (),
    ) -> None:
        """Create the persistent worktree at *path* once, or reset it in place, at *sha*.

        Create-once: ``git worktree add --detach``. Reset-in-place:
        ``git reset --hard`` then :meth:`_clean_lane_retaining_artifacts`
        (its *caller* and *also_retain*), so the source is bit-identical to a
        fresh checkout of *sha* while the artifact dirs stay warm (PRD §10
        invariant 1). *label* names the worktree in log and error text.
        Raises :exc:`RuntimeError` on a git failure. Callers own any locking.
        """
        if await self._is_registered_worktree(path):
            await self._reset_persistent_worktree(
                path, sha, label=label, caller=caller, also_retain=also_retain,
            )
        else:
            await self._create_persistent_worktree(path, sha, label=label)

    async def _create_persistent_worktree(self, path: Path, sha: str, *, label: str) -> None:
        # Self-heal a stale unregistered directory first: a previous run may have
        # left it on disk without a git worktree registration (e.g. worktree
        # metadata pruned after a crash), and `git worktree add` refuses a
        # non-empty directory, wedging the path until manual cleanup. Mirrors
        # the stale-directory removal in create_worktree.
        if path.exists():
            logger.warning(
                '%s path %s exists on disk but is not a registered git worktree; '
                'removing stale directory to allow fresh creation (self-heal)',
                label.capitalize(), path,
            )
            await remove_tree(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rc, _, err = await _run(
            ['git', 'worktree', 'add', '--detach', str(path), sha], cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(f'Failed to create {label} at {path}: {err}')
        logger.info('Created %s at %s (HEAD=%s)', label, path, sha[:8])

    async def _reset_persistent_worktree(
        self, path: Path, sha: str, *, label: str, caller: str, also_retain: tuple[str, ...],
    ) -> None:
        rc, _, err = await _run(['git', 'reset', '--hard', sha], cwd=path)
        if rc != 0:
            raise RuntimeError(f'Failed to reset {label} {path} to {sha}: {err}')
        ok, err = await self._clean_lane_retaining_artifacts(
            path, caller=caller, also_retain=also_retain,
        )
        if not ok:
            raise RuntimeError(f'Failed to clean {label} {path}: {err}')
        logger.info('Reset %s %s to HEAD=%s', label, path, sha[:8])

    async def _iter_merge_worktrees(self):
        """Yield ``(wt_path, wt_resolved)`` pairs for registered ``_merge-*`` worktrees.

        Private async-generator helper shared by :meth:`prune_stale_merge_worktrees`
        and :meth:`find_inflight_merge_worktree`.  Enumerates via
        ``git worktree list --porcelain``, filtering to direct children of
        ``worktree_base`` whose name starts with ``_merge-``.  Yields nothing
        on git error (fail-closed).

        *wt_path* is the raw path from porcelain output (used for git commands).
        *wt_resolved* is the resolved path (used for identity comparisons such
        as the ``keep`` exclusion in :meth:`prune_stale_merge_worktrees`).

        **Persistent-worktree exemption**: the fixed
        :data:`PERSISTENT_MERGE_WORKTREE_NAME` (``_merge-verify``) is always
        skipped so that both :meth:`prune_stale_merge_worktrees` (PRD §10
        invariant 4) and :meth:`find_inflight_merge_worktree` never touch or
        return the warm worktree.
        """
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=self.project_root,
        )
        if rc != 0:
            return

        for line in out.splitlines():
            if not line.startswith('worktree '):
                continue
            wt_path = Path(line[len('worktree '):].strip())
            try:
                wt_resolved = wt_path.resolve()
            except OSError:
                wt_resolved = wt_path
            if wt_resolved.parent != self.worktree_base:
                continue
            if not wt_resolved.name.startswith('_merge-'):
                continue
            # Exempt the persistent warm merge-verify worktree — prune and
            # find_inflight must never touch it (invariant 4).
            if wt_resolved.name == PERSISTENT_MERGE_WORKTREE_NAME:
                continue
            yield wt_path, wt_resolved

    async def prune_stale_merge_worktrees(
        self, keep: Path | Collection[Path] | None = None,
    ) -> list[str]:
        """Force-remove leftover ``_merge-*`` worktrees; return paths removed.

        Disk-pressure recovery helper.  A crashed or abandoned merge can leave
        ``_merge-<id>`` worktrees behind under ``worktree_base``, each holding
        a full checkout — dead weight that contributes to ENOSPC.  This
        force-removes every such *registered* worktree EXCEPT *keep* (the merge
        worktree currently in use), then runs ``git worktree prune`` to clear
        stale admin entries.

        *keep* may be a single :class:`~pathlib.Path`, a collection (set, list,
        …) of paths, or ``None`` (remove all).  Every path in the keep-set is
        resolved before comparison so symlinks and relative paths are handled
        correctly.

        NEVER touches task worktrees (``worktree_base/<task_id>``) — those hold
        live builds.  Only paths that are direct children of ``worktree_base``
        AND whose name starts with ``_merge-`` are eligible, so a task whose id
        happens to start with ``_merge`` cannot be caught (task ids are not
        prefixed that way).  Enumerates via :meth:`_iter_merge_worktrees`
        (``git worktree list --porcelain``), so a half-created directory git
        doesn't track is never removed.

        The persistent warm merge-verify worktree
        (:data:`PERSISTENT_MERGE_WORKTREE_NAME`) is always exempted via
        :meth:`_iter_merge_worktrees` — it is never removed by prune
        (PRD §10 invariant 4).
        """
        removed: list[str] = []
        if isinstance(keep, (str, bytes)):
            raise TypeError(
                f'prune_stale_merge_worktrees: keep must be a Path, '
                f'Collection[Path], or None — got {type(keep).__name__!r}; '
                f'wrap in Path(...) if a string path was intended'
            )
        if keep is None:
            keep_resolved: set[Path] = set()
        elif isinstance(keep, Path):
            keep_resolved = {keep.resolve()}
        else:
            keep_resolved = {p.resolve() for p in keep}

        async for wt_path, wt_resolved in self._iter_merge_worktrees():
            if wt_resolved in keep_resolved:
                continue
            if self._refuse_foreign_band(
                wt_path, frozenset({'_merge-'}), 'prune_stale_merge_worktrees',
            ):
                continue
            rc_rm, _, err = await _run(
                _merge_worktree_remove_argv(wt_path), cwd=self.project_root,
            )
            if rc_rm == 0:
                removed.append(str(wt_path))
            else:
                logger.warning(
                    'prune_stale_merge_worktrees: failed to remove %s: %s',
                    wt_path, err.strip(),
                )

        if removed:
            await self._prune_registrations(context='prune_stale_merge_worktrees')
            logger.info(
                'prune_stale_merge_worktrees: removed %d stale merge '
                'worktree(s)', len(removed),
            )
        return removed

    async def find_inflight_merge_worktree(self, branch: str) -> Path | None:
        """Find an on-disk ``_merge-*`` worktree whose HEAD matches *branch*.

        Uses :meth:`_iter_merge_worktrees` to enumerate candidates (direct
        children of ``worktree_base`` whose name starts with ``_merge-``).
        For each candidate, reads its HEAD commit subject with
        ``git log -1 --format=%s`` and compares it by **literal equality** to
        ``shared/src/shared/merge_subject.py::format_merge_subject``
        over ``f'{branch_prefix}{branch}'`` and ``main_branch``.

        Returns the first matching :class:`~pathlib.Path`, or ``None`` if no
        match is found.

        Fail-closed on git errors: a candidate whose ``git log`` fails, or
        whose directory is absent though git still lists it
        (:class:`WorktreeMissing`), is skipped (logged at WARNING level)
        rather than raising — avoids crashing the coalesce dispatch on a
        partially-written or half-torn-down worktree.

        Crash-safety / cross-restart source of truth: even if the in-memory
        ``InFlightMergeRegistry`` was cleared by a process restart, an
        in-progress merger's ``_merge-*`` worktree persists on disk and is
        correctly detected here.
        """
        full_branch = (
            await self.resolve_queued_branch_ref(branch)
            or f'{self.config.branch_prefix}{branch}'
        )
        target_subject = format_merge_subject(full_branch, self.config.main_branch)

        async for wt_path, _ in self._iter_merge_worktrees():
            # Read HEAD commit subject of this candidate
            try:
                rc_log, subject, err_log = await _run(
                    ['git', 'log', '-1', '--format=%s'],
                    cwd=wt_path,
                )
            except WorktreeMissing:
                logger.warning(
                    'find_inflight_merge_worktree: registered %s is absent on '
                    'disk — skipping',
                    wt_path,
                )
                continue
            if rc_log != 0:
                logger.warning(
                    'find_inflight_merge_worktree: git log failed for %s: %s',
                    wt_path, err_log.strip(),
                )
                continue
            if subject.strip() == target_subject:
                return wt_path

        return None

    # ── δ: interactive-worktree (_iact-*) crash-safety reaper — task 2012 ──
    #
    # WarmLanePool._recover_crashed_tasks covers _lane-* only; the _iact-*
    # band task α (2010) mints via create_interactive_worktree is
    # structurally disjoint from that pool (isolation invariant I1) and had
    # no crash-cleanup path.  reap_interactive_worktrees supplies it: a
    # crashed/idle/landed interactive worktree is force-removed the same way
    # prune_stale_merge_worktrees reclaims _merge-* worktrees.

    async def _iter_interactive_worktrees(self):
        """Yield ``(wt_path, wt_resolved)`` pairs for registered ``_iact-*`` worktrees.

        Mirrors :meth:`_iter_merge_worktrees` (same porcelain-enumeration and
        direct-child-of-``worktree_base`` filter) but matches
        ``config.iact_prefix`` instead of the hardcoded ``'_merge-'`` prefix,
        and has no persistent-worktree exemption — there is no ``_iact-*``
        equivalent of the always-on ``_merge-verify`` worktree.  Yields
        nothing on git error (fail-closed, matching ``_iter_merge_worktrees``).
        """
        rc, out, _ = await _run(
            ['git', 'worktree', 'list', '--porcelain'],
            cwd=self.project_root,
        )
        if rc != 0:
            return

        for line in out.splitlines():
            if not line.startswith('worktree '):
                continue
            wt_path = Path(line[len('worktree '):].strip())
            try:
                wt_resolved = wt_path.resolve()
            except OSError:
                wt_resolved = wt_path
            if wt_resolved.parent != self.worktree_base:
                continue
            if not wt_resolved.name.startswith(self.config.iact_prefix):
                continue
            yield wt_path, wt_resolved

    async def _interactive_worktree_landed(self, full_branch: str) -> bool:
        """True if a ``Merge {full_branch} into {main_branch}`` marker exists on main.

        Shares :meth:`_lookup_merge_marker` with :meth:`find_merge_marker` —
        the same marker lookup, and deliberately WITHOUT the branch-existence
        gate that :meth:`find_merge_marker` applies before delegating to it.
        That gate returns ``None`` immediately whenever the branch ref still
        resolves, on the assumption that a live branch means ``is_ancestor`` is
        the right check — but an ``_iact-*`` branch is *always* still checked
        out in its own worktree at reap time, so it would short-circuit to
        ``False`` here every single time.  Calling the ungated lookup directly
        is what preserves that distinction now that the grep core is no longer
        duplicated here.

        Deliberately NOT ``is_ancestor(HEAD, main)``: a freshly-created
        ``_iact-*`` worktree has zero commits of its own, so its HEAD trivially
        *is* an ancestor of (equal to) main at creation time — using
        ``is_ancestor`` here would misclassify every brand-new interactive
        session as "landed" and reap it immediately. The merge-marker grep
        only matches a REAL merge commit, so it cannot false-positive on that
        shape (see :meth:`worktree_head_beyond_main`'s docstring and
        ``find_task_citation_commit`` for the same is_ancestor pitfall
        elsewhere in this module).
        """
        return await self._lookup_merge_marker(full_branch) is not None

    async def _worktree_dirty(self, worktree: Path) -> bool:
        """True if *worktree* has uncommitted changes (``git status --porcelain``).

        Used by :meth:`reap_interactive_worktrees` to avoid reaping a worktree
        out from under an actively-editing user in two situations: a landed
        (merged-to-main) worktree the user resumed working in without
        committing yet, and a live (unmerged-commits) worktree whose newest
        commit is old but whose working tree shows fresh, uncommitted edits.

        **Fail-safe True** on any git error (unreadable worktree, etc.) —
        callers treat "dirty" as "leave it alone this sweep", so an I/O
        hiccup defers a reap decision rather than risking one on a false
        "clean" reading. This mirrors :meth:`_branch_has_commits_beyond_main`'s
        fail-safe-toward-retention convention.
        """
        rc, out, _ = await _run(['git', 'status', '--porcelain'], cwd=worktree)
        if rc != 0:
            return True
        return bool(out.strip())

    async def _worktree_head_readable(self, worktree: Path) -> bool:
        """True if ``git rev-parse HEAD`` succeeds in *worktree*.

        :meth:`worktree_head_beyond_main` returns ``None`` both when a
        worktree genuinely has no commits beyond main AND when its internal
        ``git rev-parse HEAD`` call fails (rc != 0) — a transient git error
        collapses to the exact same signal as "safe, no unmerged work".
        :meth:`reap_interactive_worktrees` uses this helper to tell those two
        cases apart *before* trusting a ``None`` result: a worktree that
        actually carries unmerged commits must never be force-removed just
        because HEAD happened to be unreadable for one sweep.
        """
        rc, _, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=worktree)
        return rc == 0

    async def reap_interactive_worktrees(
        self, *, now: datetime | None = None,
    ) -> list[ReapedInteractiveWorktree]:
        """Crash-safety sweep over the ``_iact-*`` interactive-worktree band (task δ/2012).

        Enumerates registered ``_iact-*`` worktrees exactly like
        :meth:`_iter_interactive_worktrees` (direct children of
        ``worktree_base`` matching ``config.iact_prefix``, per ``git worktree
        list --porcelain``).  For each candidate, ``slug``/``branch`` are
        derived from the directory name by the same convention
        :meth:`create_interactive_worktree` used to create it
        (``worktree_base/{iact_prefix}{slug}`` on branch
        ``{branch_prefix}{slug}``) — both are always derivable this way, so
        this does not depend on the ``interactive.json`` stamp being intact.

        Per-worktree reap predicate:

        * :meth:`worktree_head_beyond_main` returns ``None`` both when a
          worktree genuinely has no commits beyond main AND when its
          internal ``git rev-parse HEAD`` call fails (transient git error) —
          the two cases are indistinguishable from that return value alone.
          Before trusting a ``None`` result as "no unmerged work",
          :meth:`_worktree_head_readable` independently re-confirms HEAD is
          actually readable; if it is not, this candidate is skipped for the
          sweep (retention) instead of risking a false "safe to reap"
          classification that could force-remove genuinely unmerged commits.
        * :meth:`worktree_head_beyond_main` is ``None`` (no commits beyond
          main) AND :meth:`_interactive_worktree_landed` finds a ``Merge
          <branch> into <main_branch>`` marker on main AND the working tree
          is clean (:meth:`_worktree_dirty` is ``False``) → reaped
          immediately as ``'landed'``, regardless of age (the work is
          already safe on main and nothing remains uncommitted). A landed
          worktree that still carries commits beyond main, or uncommitted
          edits, is NOT reaped immediately — it falls through to the
          idle/TTL handling below instead, so a session the user resumed
          *after* the merge (committed or not) isn't reclaimed out from
          under them.
        * Otherwise, when :meth:`worktree_head_beyond_main` is ``None`` (no
          commits beyond main) → age is measured from the
          ``interactive.json`` stamp's ``created_at``, resolved new-then-old
          (the ``.task-meta/<name>/interactive.json`` path first, falling
          back to the legacy ``<wt>/.task/interactive.json`` path — W11
          gamma relocation).  Reaped (``'ttl_idle'``) when that age exceeds
          ``config.interactive_worktree_ttl``; otherwise, when
          ``_run_warm_lane_disk_guard()`` reports disk pressure (rc==75),
          reaped anyway (``'disk_pressure'``) regardless of age — safe
          because there is no unmerged work to lose.  The disk-guard check
          is deferred until the first candidate that actually reaches this
          branch (idle, within TTL, not landed) and its result is reused for
          the rest of the sweep — so it still runs at most once per sweep,
          but a sweep with no such candidate never invokes it at all.
        * Otherwise (the worktree carries unmerged commits) → a dirty
          working tree (:meth:`_worktree_dirty`) is treated as recent
          activity and preserves the worktree outright, since an in-progress
          session can be actively editing for hours between commits.
          Otherwise, age is measured from the newest commit's time (``git
          show -s --format=%ct HEAD``), NOT the stamp — an in-progress
          session that keeps committing must never be reaped merely because
          it is old.  Reaped (``'ttl_idle'``) when that age exceeds the same
          TTL. Note this means uncommitted edits made *after* the TTL window
          has already lapsed on a stale worktree are not specially
          protected — only edits present at sweep time are. A worktree with
          unmerged commits is NEVER reaped for disk pressure alone — only
          the TTL (or landed) rule can reclaim it.

        Removal uses ``git worktree remove --force`` per reaped candidate,
        followed by a single ``git worktree prune`` if at least one was
        removed — mirrors :meth:`prune_stale_merge_worktrees`.

        Args:
            now: reference time for TTL comparisons; defaults to
                ``datetime.now(UTC)``. Injectable so callers/tests get
                deterministic TTL boundaries.

        Returns:
            One :class:`ReapedInteractiveWorktree` per worktree actually
            removed. Never raises.
        """
        if now is None:
            now = datetime.now(UTC)
        ttl = self.config.interactive_worktree_ttl

        reaped: list[ReapedInteractiveWorktree] = []
        # `None` = not checked yet this sweep. Computed lazily on first
        # actual need (see the disk-pressure branch below) and reused for
        # every remaining candidate, so it still runs at most once per
        # sweep — but a sweep with zero _iact-* worktrees, or none that are
        # idle-and-within-TTL, never pays for the subprocess call at all.
        disk_pressure: bool | None = None
        try:
            async for wt_path, wt_resolved in self._iter_interactive_worktrees():
                slug = wt_resolved.name[len(self.config.iact_prefix):]
                full_branch = f'{self.config.branch_prefix}{slug}'

                reason: str | None = None
                beyond = await self.worktree_head_beyond_main(wt_path)
                # worktree_head_beyond_main returns None both when there are
                # genuinely no commits beyond main AND when its internal
                # `git rev-parse HEAD` failed (transient git error) — those
                # two cases are indistinguishable from the return value
                # alone. Independently confirm HEAD is actually readable
                # before trusting None as "no unmerged work"; a rev-parse
                # failure defers this candidate (retention) rather than
                # risking a false "safe to reap" classification that could
                # force-remove genuinely unmerged commits.
                if beyond is None and not await self._worktree_head_readable(wt_path):
                    logger.warning(
                        'reap_interactive_worktrees: could not read HEAD '
                        'for %s this sweep — deferring reap decision',
                        wt_path,
                    )
                    continue
                # Only a worktree with no commits beyond main can possibly be
                # "landed" (a real merge marker); short-circuiting here also
                # skips the merge-marker grep entirely once beyond is known
                # not-None, since that case always falls to the live-commit
                # branch below regardless of landed status.
                landed = beyond is None and await self._interactive_worktree_landed(
                    full_branch,
                )
                if landed and not await self._worktree_dirty(wt_path):
                    # Landed on main and the working tree is clean — safe to
                    # reap regardless of age (the PROMPT-safe case: the work
                    # already lives on main and nothing remains uncommitted).
                    reason = 'landed'
                elif beyond is None:
                    # Either not landed, or landed-but-dirty (resumed
                    # post-merge editing with no new commit yet) — either way
                    # there are no commits beyond main, so age on the stamp
                    # exactly like any other idle candidate.
                    stamp_path = TaskArtifacts.meta_root_for(
                        self.worktree_base, wt_resolved.name,
                    ) / 'interactive.json'
                    if not stamp_path.exists():
                        stamp_path = wt_path / '.task' / 'interactive.json'
                    try:
                        stamp = json.loads(stamp_path.read_text())
                        created_at = datetime.fromisoformat(stamp['created_at'])
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        # Missing/corrupt stamp and no unmerged work to
                        # lose — fail-soft towards reaping (I2: never an
                        # indefinite leak) rather than preserving forever.
                        # A worktree WITH unmerged commits never reaches
                        # this branch at all (beyond is not None below),
                        # so a corrupt stamp can never silently drop work.
                        logger.warning(
                            'reap_interactive_worktrees: unreadable stamp '
                            'for %s (%s: %s) — reaping as stale (no '
                            'unmerged work to lose)',
                            wt_path, type(exc).__name__, exc,
                        )
                        reason = 'stale_no_stamp'
                    else:
                        if (now - created_at).total_seconds() > ttl:
                            reason = 'ttl_idle'
                        else:
                            if disk_pressure is None:
                                disk_pressure = (
                                    await self._run_warm_lane_disk_guard()
                                ) == 75
                            if disk_pressure:
                                # No unmerged work to lose — safe to evict
                                # under pressure even though still within
                                # TTL.
                                reason = 'disk_pressure'
                elif not await self._worktree_dirty(wt_path):
                    # Unmerged commits and a clean tree — age on the
                    # newest commit. A dirty tree here (the `if` this
                    # `elif` pairs with) is treated as recent activity
                    # and preserves the worktree outright, since a
                    # session can be actively editing for hours between
                    # commits.
                    rc_ct, ct_out, _ = await _run(
                        ['git', 'show', '-s', '--format=%ct', 'HEAD'],
                        cwd=wt_path,
                    )
                    if rc_ct == 0 and ct_out.strip():
                        commit_time = datetime.fromtimestamp(
                            int(ct_out.strip()), tz=UTC,
                        )
                        if (now - commit_time).total_seconds() > ttl:
                            reason = 'ttl_idle'

                if reason is None:
                    continue

                if self._refuse_foreign_band(
                    wt_path, frozenset({self.config.iact_prefix}),
                    'reap_interactive_worktrees',
                ):
                    continue

                rc_rm, _, err = await _run(
                    ['git', 'worktree', 'remove', '--force', str(wt_path)],
                    cwd=self.project_root,
                )
                if rc_rm == 0:
                    # The interactive.json stamp now lives in the .task-meta
                    # sibling dir (S10), OUTSIDE the worktree, so `git
                    # worktree remove` above no longer cleans it up
                    # incidentally the way it did when the stamp lived inside
                    # the worktree. Remove it here, best-effort, so a reaped
                    # worktree never leaves an orphaned .task-meta/<name> dir
                    # behind (I2: never an indefinite leak).
                    await remove_tree(
                        TaskArtifacts.meta_root_for(self.worktree_base, wt_resolved.name),
                        ignore_errors=True,
                    )
                    reaped.append(ReapedInteractiveWorktree(
                        path=wt_path, branch=full_branch, slug=slug, reason=reason,
                    ))
                else:
                    logger.warning(
                        'reap_interactive_worktrees: failed to remove %s: %s',
                        wt_path, err.strip(),
                    )

            if reaped:
                await self._prune_registrations(context='reap_interactive_worktrees')
        except Exception:
            logger.warning(
                'reap_interactive_worktrees: unexpected error during sweep '
                '(returning %d worktree(s) reaped before the fault)',
                len(reaped), exc_info=True,
            )

        return reaped

    # ── PHASE 4: Speculative merge-verify pipeline ────────────────────
    #
    # Once the merge queue (task 292) is stable and we have metrics on
    # queue depth and cycle time, consider a 2-step speculative pipeline:
    #
    #   Worker A (merger):   dequeue → merge_wt → git merge → scrub
    #   Worker B (verifier): verify → CAS update-ref → notify
    #
    # While B verifies merge N, A speculatively merges N+1 against N's
    # merge SHA (not current main).  If N succeeds, N+1 is already a
    # descendant — CAS works immediately.  If N fails, discard N+1 and
    # re-merge against actual main.  Cap speculation depth at 1.
    #
    # Expected throughput gain: ~2-3x when queue depth >3, because
    # verification (~15-25s) dominates cycle time and is fully overlapped.
    #
    # Key risk: verification validity.  N+1 is verified against a tree
    # that includes N's changes.  If N is later rejected, N+1 passed
    # verification against a state that never existed on main.  Mitigated
    # by scoped verification (task_files only) and depth-1 cap.
    #
    # Unblock condition: merge queue metrics showing sustained queue
    # depth >3 and merge cycle time dominating task throughput.
    # See blocked task that depends on task 292.
    # ─────────────────────────────────────────────────────────────────

    @_one_advance_at_a_time
    async def advance_main(
        self,
        merge_sha: str,
        merge_worktree: Path | None = None,
        branch: str | None = None,
        max_attempts: int = 3,
        expected_main: str | None = None,
        reverify_on_rebase: bool = False,
    ) -> AdvanceOutcome:
        """Advance main branch ref to *merge_sha* atomically.

        Uses ``update-ref`` to advance the ref, then syncs the working tree
        via ``read-tree`` when project_root has main checked out.  Uncommitted
        changes are stashed before the advance and popped after, so user work
        survives and merge conflicts become visible markers rather than silent
        reverts (see incident ``0ea23cb5c``).

        Returns an :class:`AdvanceOutcome` value object whose ``result`` field
        is an :data:`AdvanceResult` literal:

        * ``'advanced'`` — success.
        * ``'cas_failed'`` — CAS ``update-ref`` failed (transient; caller
          can re-enqueue).
        * ``'not_descendant'`` — merge commit couldn't become a descendant
          of main after *max_attempts* (permanent; stop retrying).
        * ``'contaminated'`` — retained in :data:`AdvanceResult` /
          :class:`AdvanceOutcome` for typing and merge_queue.py
          compatibility only; this method no longer produces it. The
          ``.task/`` contamination gate (``_assert_no_task_dir``) that used
          to return this outcome was retired in W11 ι: contamination
          prevention now rests entirely on structural relocation of task
          metadata to ``.task-meta`` (for the orchestrator hot path) plus
          this repo's root ``.gitignore`` ``.task/`` entry — an intentional
          defense-in-depth trade-off, not an oversight (see module
          docstring).
        * ``'conflict_markers'`` — the merge tree contains tracked file(s)
          with unresolved (column-0) conflict markers (permanent; stop
          retrying).  esc-2128-8 Layer-2 backstop — see
          :func:`_assert_no_conflict_markers`.
        * ``'stash_failed'`` — parking pre-advance WIP onto the private
          ``MERGE_PARK_REF`` failed before the advance, either because the
          ``git stash create`` / ``update-ref`` infra sequence itself failed
          (:class:`MergeParkError`) or because ``MERGE_PARK_REF`` already
          existed — a stale or contended ref that is never overwritten
          (:class:`MergeParkContentionError`).  Permanent; halt merge to
          prevent code loss.  See :meth:`GitOps._park_wip_on_private_ref`.
        * ``'park_lock_contended'`` — a FOREIGN git process holds
          project_root's ``<git-dir>/index.lock``, so this advance stood off
          and touched NOTHING (no ref move, no tree write, no park, and the
          foreign lock left strictly alone).  TRANSIENT and retryable —
          explicitly CONTRASTED with ``'stash_failed'``: that code reports a
          shared-hygiene fault needing a human, while this one reports a
          self-clearing condition whose dominant cause is a concurrent
          ``git commit --only`` holding the index lock across its pre-commit
          hook.  Accordingly it is DELIBERATELY absent from
          ``merge_queue._HALT_ADVANCE_RESULTS`` and maps to a per-task
          ``MergeOutcome('blocked')``, never a queue halt.  The stand-off
          budget is ``git.merge_park_lock_grace_seconds`` (default 300s,
          matching the documented pre-commit budget).
        * ``'pop_conflict_no_advance'`` — CAS ``update-ref`` failed AND the
          subsequent stash pop conflicted.  The merge did NOT land.  WIP is
          preserved on a ``wip/recovery-*`` branch; routes to a human-level
          escalation.
        * ``'unmerged_state'`` — ``project_root`` already has unresolved merge
          conflicts in its index (UU/AA/DD paths detected via
          ``git status --porcelain``).  Halts immediately; manual cleanup of
          the conflict markers is required before retrying.  Routes to a
          human-level escalation, not the steward corrective loop.

        When *branch* is provided and a rebase fails, the method will abort
        the rebase, reset to current main, and re-merge *branch* before
        retrying.  Up to *max_attempts* rounds are attempted.

        When *expected_main* is provided, the final ``update-ref`` uses a
        compare-and-swap: ``git update-ref refs/heads/main <new> <old>``.
        If main has moved (external actor), update-ref fails atomically
        and this method returns an outcome with ``result == 'cas_failed'``.

        IMPORTANT: This method is the LAST checkpoint before code reaches
        main.  update-ref bypasses most git hooks (including pre-commit),
        so the conflict-marker gate here is the final defense.
        Exception: git's ``reference-transaction`` hook (git>=2.28) DOES
        fire on update-ref — advance_main's main_gate mark (task 1678)
        sanctions that hook by writing a sentinel immediately before the
        CAS so reify-style projects record the move as SANCTIONED rather
        than UNSANCTIONED.  See also task 7 for the same stale assumption.

        On a successful ``'advanced'`` outcome, ``outcome.advanced_sha`` holds
        the SHA actually placed on main.  When CAS retry rebases the merge
        commit, the post-rebase SHA is captured here — callers must read
        this field for done_provenance instead of the pre-rebase
        ``MergeResult.merge_commit`` (which is stale after a rebase).  On a
        ``'rebased_pending_reverify'`` outcome, ``outcome.rebased_from`` and
        ``outcome.rebased_onto`` are also populated (original base / moved
        main respectively).
        """
        full_branch = (
            (await self.resolve_queued_branch_ref(branch) or f'{self.config.branch_prefix}{branch}')
            if branch else None
        )
        rebased = False  # Track whether any rebase/re-merge occurred this call

        # Derive the verified branch tip from M^2 — the exact branch commit
        # that merge_to_main incorporated (--no-ff guarantees M^2 is the
        # branch commit verify ran against).  Captured ONCE here, before the
        # CAS loop, so the re-merge fallback can pin to this SHA rather than
        # re-resolving the moving full_branch ref.
        verified_branch_tip: str | None = None
        _vbt_rc, _vbt_sha, _ = await _run(
            ['git', 'rev-parse', f'{merge_sha}^2'],
            cwd=self.project_root,
        )
        if _vbt_rc == 0 and _vbt_sha.strip():
            verified_branch_tip = _vbt_sha.strip()

        for attempt in range(max_attempts):
            # ── conflict-marker gate (FINAL DEFENSE, esc-2128-8 Layer-2) ──
            try:
                await _assert_no_conflict_markers(
                    merge_sha, self.project_root,
                    f'advance_main(attempt={attempt + 1})',
                )
            except RuntimeError as e:
                logger.error(str(e))
                return AdvanceOutcome('conflict_markers')

            rc, _, _ = await _run(
                ['git', 'merge-base', '--is-ancestor',
                 self.config.main_branch, merge_sha],
                cwd=self.project_root,
            )
            if rc == 0:
                break  # merge_sha is a descendant of main — safe to advance

            if merge_worktree is None:
                logger.warning(
                    f'Cannot fast-forward: {merge_sha[:8]} is not a descendant '
                    f'of {self.config.main_branch} (no merge worktree for retry)'
                )
                return AdvanceOutcome('not_descendant')

            logger.info(
                f'advance_main attempt {attempt + 1}/{max_attempts}: '
                f'main advanced past {merge_sha[:8]}'
            )

            # Try rebasing the merge commit onto current main
            rebase_rc, _, rebase_err = await _run(
                ['git', 'rebase', self.config.main_branch],
                cwd=merge_worktree,
            )
            if rebase_rc == 0:
                _, new_sha, _ = await _run(
                    ['git', 'rev-parse', 'HEAD'], cwd=merge_worktree,
                )
                merge_sha = new_sha.strip()
                rebased = True
                continue  # re-check is_ancestor at top of loop

            # Rebase failed — abort and try a fresh re-merge if we have
            # the branch name
            logger.warning(
                f'Rebase failed (attempt {attempt + 1}): {rebase_err}'
            )
            await rebase_recovery.guarded_abort('rebase', merge_worktree, _run)

            if full_branch is None:
                # No branch to re-merge from — cannot recover
                continue

            # Reset merge worktree to current main and re-merge.
            # Pin to the verified branch tip (M^2) so that post-verify
            # commits pushed to the task branch cannot silently land on main.
            # Fall back to full_branch only if M^2 was unresolvable (defensive).
            _remerge_target = verified_branch_tip if verified_branch_tip else full_branch

            # Divergence canary: if the live branch ref has advanced past
            # verified M^2, emit a structured WARNING so any future stale-tip
            # mismatch is self-evident in logs.  Fail-open: a rev-parse error
            # must not block the advance.
            if verified_branch_tip and full_branch:
                _live_rc, _live_sha, _ = await _run(
                    ['git', 'rev-parse', full_branch],
                    cwd=self.project_root,
                )
                if _live_rc == 0:
                    _live_tip = _live_sha.strip()
                    if _live_tip != verified_branch_tip:
                        logger.warning(
                            'advance_main: branch ref diverged from verified M^2 '
                            'during re-merge fallback — pinning to verified tip. '
                            'branch=%s verified_tip=%s live_ref_tip=%s',
                            branch or full_branch,
                            verified_branch_tip[:8],
                            _live_tip[:8],
                        )

            await _run(
                ['git', 'reset', '--hard', self.config.main_branch],
                cwd=merge_worktree,
            )
            merge_rc, merge_out, merge_err = await _run(
                ['git', 'merge', '--no-ff', _remerge_target,
                 '-m', format_merge_subject(full_branch, self.config.main_branch)],
                cwd=merge_worktree,
            )
            if merge_rc != 0:
                # True conflict with current main — stop retrying
                logger.warning(
                    f'Re-merge failed (true conflict): {merge_out}\n{merge_err}'
                )
                return AdvanceOutcome('not_descendant')

            _, new_sha, _ = await _run(
                ['git', 'rev-parse', 'HEAD'], cwd=merge_worktree,
            )
            merge_sha = new_sha.strip()
            rebased = True
            continue  # re-check is_ancestor at top of loop
        else:
            # Exhausted all attempts
            logger.warning(
                f'Cannot fast-forward after {max_attempts} attempts: '
                f'{merge_sha[:8]} is not a descendant of '
                f'{self.config.main_branch}'
            )
            return AdvanceOutcome('not_descendant')

        # ── Reverify-on-rebase gate ──────────────────────────────────
        # When reverify_on_rebase is set and a rebase (or re-merge) occurred,
        # park merge_worktree at the rebased SHA and hand control back to the
        # caller WITHOUT advancing main.  The caller must intersect the
        # intervening delta with the branch-touched file set; if overlapping it
        # must re-verify the rebased tree before calling advance_main again.
        if reverify_on_rebase and rebased:
            _, onto_sha, _ = await _run(
                ['git', 'rev-parse', self.config.main_branch],
                cwd=self.project_root,
            )
            rebased_onto = onto_sha.strip()
            logger.info(
                'advance_main: reverify_on_rebase — rebased tree parked at '
                '%s; returning rebased_pending_reverify (no update-ref)',
                merge_sha[:8],
            )
            return AdvanceOutcome(
                'rebased_pending_reverify',
                advanced_sha=merge_sha,
                rebased_from=expected_main,
                rebased_onto=rebased_onto,
            )

        # ── Pre-advance unmerged state guard ────────────────────────
        # Belt-and-braces: reject immediately if project_root already has
        # unresolved merge conflicts in the index.  Any git-stash-create-based
        # park (see _park_wip_on_private_ref) in this state would fail too
        # ("needs merge" / "Cannot save the current index state"), producing
        # 'stash_failed' and hiding the real problem.  Detecting here
        # produces a distinct 'unmerged_state' code that routes to a
        # human-escalation path instead of the steward corrective loop.
        _unmerged_entry_paths = await self._detect_unmerged_paths(self.project_root)
        if _unmerged_entry_paths:
            logger.critical(
                'CRITICAL: project_root has %d pre-existing unresolved merge '
                'conflict(s) (%s) — halting advance_main to prevent data loss. '
                'Manual cleanup required before retrying.',
                len(_unmerged_entry_paths),
                ', '.join(_unmerged_entry_paths[:10]),
            )
            return AdvanceOutcome('unmerged_state')

        # ── Working-tree protection ──────────────────────────────────
        # When project_root has main checked out, update-ref will desync
        # the working tree from HEAD.  Park any uncommitted work first, sync
        # after, then restore.  Parking uses `git stash create` (writes a
        # stash commit WITHOUT touching refs/stash) plus `git update-ref` to
        # record it on the private MERGE_PARK_REF the merge worker
        # exclusively owns — never the shared refs/stash stack, which a
        # human or other session in project_root can race (incident
        # 13674d3c68).  This prevents silent reverts (see 0ea23cb5c).  See
        # MERGE_PARK_REF's module-level docstring and
        # GitOps._park_wip_on_private_ref.
        is_on_main = False
        did_park = False

        rc, current_branch, _ = await _run(
            ['git', 'symbolic-ref', '--short', 'HEAD'],
            cwd=self.project_root,
        )
        if rc == 0 and current_branch.strip() == self.config.main_branch:
            is_on_main = True

            # ── Foreign index-lock stand-off (task 3060) ─────────────────
            # A concurrent `git commit --only <path>` in project_root holds
            # <git-dir>/index.lock for the ENTIRE pre-commit hook run (this
            # repo's hook runs pyright; CLAUDE.md instructs callers to pass
            # `timeout: 300000`).  Under that lock `git stash create` exits
            # rc=1 with EMPTY stdout AND stderr (verified, git 2.43.0), so
            # the park below would fail and return the queue-HALTING
            # 'stash_failed'.  Never park through a foreign lock:
            # _park_wip_on_private_ref ends with `read-tree -u --reset HEAD`,
            # which would clobber the in-flight commit's staged/working
            # state.  When another process owns the index the only safe
            # action is to touch nothing and come back later.
            #
            # This gate is deliberately placed HERE — keyed on `is_on_main`,
            # BEFORE the dirty-file snapshot below — not inside the
            # `if dirty_tracked:` park block, for two reasons:
            #
            #  (i) It covers the CLEAN-tree path's post-advance
            #      `read-tree -u --reset HEAD` sync as well as the park.  That
            #      sync's failure is only LOGGED while the outcome still
            #      reports 'advanced', so on a CLEAN tree (where no park is
            #      attempted at all) a foreign lock would silently land main
            #      with a stale project_root tree — and the NEXT advance
            #      would then read the whole old-main→new-main delta as
            #      "dirty" WIP, cascading into wip_overlap/park damage.
            #      NOTE this gate is a PROBE, so it narrows but cannot close
            #      that window: a lock taken AFTER it still reaches the sync.
            #      The dirty path re-probes mid-park (see the
            #      `except MergeParkLockContentionError` handler below); the
            #      sync closes its own residual window with a bounded
            #      stand-off + retry at the read-tree site itself, because by
            #      then main has already landed and 'park_lock_contended'
            #      would be a lie.
            #  (ii) The dirty-file snapshot is now taken AFTER the lock
            #      clears, so it can never record the half-written state of
            #      an in-flight `git commit --only`.  A stale snapshot would
            #      mis-drive both the wip_overlap check and the park.
            #
            # It is deliberately NOT hoisted above the pre-existing
            # unmerged-state gate: that gate's `git status --porcelain` read
            # succeeds under a held lock (verified rc=0) and cannot
            # false-positive from a concurrent `commit --only` (which never
            # creates unmerged entries), so its precedence is preserved.
            #
            # The grace is re-read PER ADVANCE (never captured at startup)
            # so a green-tier reload of git.merge_park_lock_grace_seconds
            # takes effect on the very next advance.  On the clean happy
            # path this costs exactly one stat().
            grace_s = float(self.config.merge_park_lock_grace_seconds)
            standoff = await self._await_index_lock_clear(
                timeout_s=grace_s,
                context=f'advance_main for {branch or merge_sha[:8]}',
            )
            if not standoff.cleared:
                lock_path = await self._index_lock_path()
                _, lock_age = await self._index_lock_state()
                logger.warning(
                    'Foreign git index lock still held in project_root after '
                    '%.1fs — standing off; the merge did NOT land and nothing '
                    'in project_root was modified. lock=%s age=%.1fs',
                    standoff.waited_s, lock_path, lock_age,
                )
                # Mirrors the _last_overlap_files / _last_stash_dirty_files
                # side channels so _map_advance_failure can name the lock in
                # the per-task blocked reason.  'dirty_files' is empty on
                # this path by construction — the snapshot below has not been
                # taken yet, so no WIP is known to be at risk — and the mapper
                # renders its "WIP at risk" clause only when the list is
                # non-empty (the TOCTOU path below, which DOES know the
                # files).  The key is kept PRESENT so the mapper needs no
                # shape branching.  _last_stash_dirty_files is left untouched,
                # so the stash_failed escalation text is unaffected.
                #
                # 'age_seconds' and 'initial_age_seconds' differ BY DESIGN and
                # are not interchangeable.  The former is re-probed here, so
                # it necessarily includes the stand-off (initial + waited +
                # epsilon) — a true, useful fact for the operator-facing
                # reason, but useless as a staleness signal because it exceeds
                # the grace for a 2-second-old live commit exactly as it does
                # for an hour-old crashed leftover.  The latter predates the
                # wait and is the only one a staleness verdict may key on.
                # 'grace_seconds' travels alongside so the downstream mapper
                # stays a pure function of this dict.  'holder_scan' is the
                # stand-off's own: the scan a skipped wait was decided on, so
                # the reason's verdict is the stand-off's, or one taken at a
                # full wait's deadline, naming whoever holds the lock then.
                self._last_park_lock_info = {
                    'lock_path': str(lock_path),
                    'age_seconds': lock_age,
                    'waited_seconds': standoff.waited_s,
                    'initial_age_seconds': standoff.initial_age_s,
                    'grace_seconds': grace_s,
                    'dirty_files': [],
                    'holder_scan': standoff.holder_scan,
                }
                return AdvanceOutcome('park_lock_contended')

            # Check for uncommitted changes (staged or unstaged)
            _, porcelain, _ = await _run(
                ['git', 'status', '--porcelain'],
                cwd=self.project_root,
            )
            if porcelain.strip():
                # ── WIP overlap check ────────────────────────────────
                # Before stashing, check if dirty tracked files overlap
                # with the merge diff.  If they do, abort the advance
                # to prevent stash-pop conflicts that destroy WIP.
                #
                # Use git diff to get tracked dirty filenames reliably.
                # Porcelain parsing is fragile because _run strips stdout,
                # which eats the leading space from " M filename" status.
                # Exclude the worktree dir (managed by git); any leftover
                # .task/ is covered by this repo's root .gitignore .task/
                # entry.
                wt_dir = self.config.worktree_dir
                _, unstaged_files, _ = await _run(
                    ['git', 'diff', '--name-only', '--',
                     '.', f':!{wt_dir}'],
                    cwd=self.project_root,
                )
                _, staged_files, _ = await _run(
                    ['git', 'diff', '--name-only', '--cached', '--',
                     '.', f':!{wt_dir}'],
                    cwd=self.project_root,
                )
                dirty_tracked = {
                    f.strip() for f in
                    (unstaged_files + '\n' + staged_files).splitlines()
                    if f.strip()
                }
                if dirty_tracked:
                    _, merge_diff_files, _ = await _run(
                        ['git', 'diff', '--name-only',
                         await self.get_main_sha(), merge_sha],
                        cwd=self.project_root,
                    )
                    merge_files = {
                        f.strip() for f in merge_diff_files.splitlines() if f.strip()
                    }
                    overlap = dirty_tracked & merge_files
                    if overlap:
                        self._last_overlap_files = sorted(overlap)
                        logger.warning(
                            'WIP overlap detected: %d file(s) overlap merge diff '
                            'for %s — aborting advance to prevent stash-pop '
                            'conflict. Overlapping: %s',
                            len(overlap), branch or merge_sha[:8],
                            ', '.join(sorted(overlap)[:10]),
                        )
                        return AdvanceOutcome('wip_overlap')

                # Only park if there are tracked dirty files.  Untracked-only
                # (??) entries survive read-tree without conflict — parking
                # them risks spurious apply failures (e.g. .worktrees/).
                if dirty_tracked:
                    try:
                        await self._park_wip_on_private_ref(branch or merge_sha[:8])
                    except MergeParkLockContentionError as e:
                        # SUBCLASS FIRST — the MergeParkError handler below
                        # would otherwise swallow this and reinstate the
                        # queue halt.  A foreign git process grabbed the
                        # index inside the TOCTOU window between the gate
                        # above and `git stash create`; transient, so
                        # dispose of it exactly as the gate does.
                        lock_path = await self._index_lock_path()
                        _, lock_age = await self._index_lock_state()
                        logger.warning(
                            'Foreign git index lock appeared mid-park — '
                            'standing off; the merge did NOT land. lock=%s '
                            'age=%.1fs error=%s',
                            lock_path, lock_age, e,
                        )
                        # A lock that appeared DURING the park is by
                        # definition live, not a crashed leftover — the gate
                        # above probed it absent moments ago.  Reporting the
                        # freshly observed age as 'initial_age_seconds' (no
                        # stand-off ran, so it is already a pre-wait value)
                        # therefore yields a NOT-stale verdict downstream,
                        # which is the correct answer for this shape: no
                        # destructive `rm -f` advice for a lock we watched
                        # appear.  The holder scan names its owner.
                        self._last_park_lock_info = {
                            'lock_path': str(lock_path),
                            'age_seconds': lock_age,
                            'waited_seconds': 0.0,
                            'initial_age_seconds': lock_age,
                            'grace_seconds': float(
                                self.config.merge_park_lock_grace_seconds,
                            ),
                            'dirty_files': sorted(dirty_tracked),
                            'holder_scan': await self._scan_index_lock_holders(),
                        }
                        return AdvanceOutcome('park_lock_contended')
                    except MergeParkContentionError as e:
                        # The merge worker is serialized, so a resolvable
                        # MERGE_PARK_REF here is either an invariant
                        # violation or a crash-leftover holding real,
                        # unrecovered WIP — never overwritten (see
                        # GitOps._park_wip_on_private_ref).  Halt loudly so
                        # a human can recover the ref rather than silently
                        # destroying the preserved work.
                        logger.critical(
                            'CRITICAL: stale %s present — refusing to '
                            'overwrite; halting to preserve WIP. error=%s',
                            MERGE_PARK_REF, e,
                        )
                        # Surface the dirty tracked files that could not be
                        # parked so _map_advance_failure can name them in the
                        # halt escalation (task 2758) — mirrors the
                        # _last_overlap_files side channel set above.
                        self._last_stash_dirty_files = sorted(dirty_tracked)
                        return AdvanceOutcome('stash_failed')
                    except MergeParkError as e:
                        # git stash create / update-ref infra failure (not a
                        # contention condition — see above).
                        logger.error(
                            'CRITICAL: park failed before advance_main '
                            '— halting merge to prevent code loss. error=%s',
                            e,
                        )
                        # Surface the dirty tracked files that could not be
                        # parked so _map_advance_failure can name them in the
                        # halt escalation (task 2758) — mirrors the
                        # _last_overlap_files side channel set above.
                        self._last_stash_dirty_files = sorted(dirty_tracked)
                        return AdvanceOutcome('stash_failed')
                    did_park = True
                    logger.info('Parked uncommitted changes before advance_main')

        # ── Main-gate mark (best-effort) ─────────────────────────────────
        # Run the project-configurable sentinel command immediately before
        # the update-ref so that reify's reference-transaction hook
        # (git>=2.28, which DOES fire on update-ref) sees the one-shot
        # marker and records this advance as SANCTIONED.  Skipped when the
        # field is unset (feature off — other projects unaffected).
        # Non-zero return is logged as WARNING but never aborts the advance:
        # the task's whole purpose is to prevent queue bricking; under
        # reify ENFORCE a failed mark simply lets update-ref abort →
        # existing 'cas_failed' handling.  Re-runs on every invocation
        # that reaches this point so the one-shot sentinel is refreshed on
        # caller-level CAS retries.
        #
        # SUCCESS PATH: the project's reference-transaction hook is
        # responsible for consuming the sentinel after the successful
        # update-ref.  A missing or non-consuming hook (absent hook, or
        # git < 2.28) leaves the mark stale; the exposure is bounded to
        # at most ONE intervening non-orchestrator move before the next
        # advance_main invocation re-marks + consumes it.
        if self.config.main_gate_mark_command:
            mark_rc, _, mark_err = await _run(
                ['sh', '-c', self.config.main_gate_mark_command],
                cwd=self.project_root,
            )
            if mark_rc != 0:
                logger.warning(
                    'main_gate_mark_command returned non-zero rc=%d: %s',
                    mark_rc, mark_err,
                )

        # All checks passed — advance the ref (CAS when expected_main provided)
        update_cmd = [
            'git', 'update-ref',
            f'refs/heads/{self.config.main_branch}', merge_sha,
        ]
        if expected_main is not None:
            update_cmd.append(expected_main)
        rc, _, err = await _run(update_cmd, cwd=self.project_root)
        if rc != 0:
            # ── Main-gate unmark (best-effort cleanup) ────────────────────
            # A mark written immediately before this failed/aborted update-ref
            # may not have been consumed by the aborted reference-transaction;
            # clear it now so it cannot falsely sanction a later non-
            # orchestrator move.  Runs at the TOP of rc!=0 so it covers both
            # the 'cas_failed' and 'pop_conflict_no_advance' return paths.
            #
            # When main_gate_unmark_command is unset the residual exposure is
            # bounded: a lingering mark sanctions at most ONE intervening move
            # before the next advance_main invocation re-marks+consumes it.
            # This is documented and accepted ("prefer explicit cleanup").
            if self.config.main_gate_unmark_command:
                unmark_rc, _, unmark_err = await _run(
                    ['sh', '-c', self.config.main_gate_unmark_command],
                    cwd=self.project_root,
                )
                if unmark_rc != 0:
                    logger.warning(
                        'main_gate_unmark_command returned non-zero rc=%d: %s',
                        unmark_rc, unmark_err,
                    )

            # Restore parked WIP before returning — ref didn't move.
            # Use _safe_restore_park_with_recovery so that an apply conflict
            # here does NOT leave UU markers in project_root and is
            # escalated to humans rather than silently cascading to
            # 'stash_failed' on the next cycle.
            if did_park:
                restore_ok, recovery = await self._safe_restore_park_with_recovery(
                    branch or merge_sha[:8],
                )
                if not restore_ok:
                    self._last_recovery_branch = recovery
                    logger.critical(
                        'CRITICAL: stash pop conflicted during CAS-failure recovery '
                        '(task %s). WIP preserved on recovery branch: %s. '
                        'Halting — manual intervention required.',
                        branch or merge_sha[:8], recovery,
                    )
                    return AdvanceOutcome('pop_conflict_no_advance')
            if expected_main is not None:
                logger.warning(
                    f'CAS update-ref failed (expected {expected_main[:8]}): {err}'
                )
            else:
                logger.error(f'update-ref failed: {err}')
            return AdvanceOutcome('cas_failed')

        logger.info(f'Advanced {self.config.main_branch} to {merge_sha[:8]}')

        # ── Sync working tree to new HEAD ────────────────────────────
        # update-ref moved the ref but left the working tree stale.
        # read-tree syncs the index and working tree to the new HEAD.
        # Then pop the stash to restore any in-progress user work.
        if is_on_main:
            sync_rc, _, sync_err = await _run(
                ['git', 'read-tree', '-u', '--reset', 'HEAD'],
                cwd=self.project_root,
            )
            if sync_rc != 0:
                # ── Residual TOCTOU window at the sync ───────────────
                # advance_main's pre-snapshot gate is a PROBE, so a foreign
                # `git commit --only` can still grab the index between it and
                # this sync — and on the CLEAN-tree path there is no park,
                # hence no mid-park re-probe to catch it.  Left alone, that is
                # exactly the silent failure the gate exists to prevent: main
                # LANDS while project_root's tree stays stale, and the NEXT
                # advance reads the whole old-main→new-main delta as "dirty"
                # WIP, cascading into wip_overlap/park damage.
                #
                # Returning 'park_lock_contended' here would be a LIE —
                # update-ref has already run, main HAS moved.  So the recovery
                # is to retry IN PLACE: stand off for the same bounded grace,
                # then re-run the sync.  Re-probed first so a genuine
                # (lock-free) read-tree fault is not silently delayed by a
                # pointless retry; `_await_index_lock_clear` also skips the
                # wait for a proven crashed leftover, so the worst case is one
                # grace, not an unbounded stall.
                held, held_age = await self._index_lock_state()
                if held:
                    logger.warning(
                        'read-tree after advancing main failed while a '
                        'foreign git index lock is held (age=%.1fs) — '
                        'standing off and retrying the sync rather than '
                        'leaving project_root stale. error=%s',
                        held_age, sync_err,
                    )
                    standoff = await self._await_index_lock_clear(
                        timeout_s=float(
                            self.config.merge_park_lock_grace_seconds,
                        ),
                        context=(
                            'post-advance tree sync for '
                            f'{branch or merge_sha[:8]}'
                        ),
                    )
                    if standoff.cleared:
                        sync_rc, _, sync_err = await _run(
                            ['git', 'read-tree', '-u', '--reset', 'HEAD'],
                            cwd=self.project_root,
                        )
                        if sync_rc == 0:
                            logger.info(
                                'read-tree retry succeeded after waiting '
                                '%.1fs for the foreign index lock to clear — '
                                'project_root is in sync with the new HEAD.',
                                standoff.waited_s,
                            )
            if sync_rc != 0:
                logger.error(
                    'read-tree failed after advancing main — working tree '
                    'is stale. error=%s', sync_err,
                )

            if did_park:
                restore_ok, recovery = await self._safe_restore_park_with_recovery(
                    branch or merge_sha[:8],
                )
                if not restore_ok:
                    self._last_recovery_branch = recovery
                    logger.warning(
                        'Stash pop conflicted after merge advance (task %s). '
                        'WIP preserved on recovery branch: %s',
                        branch or merge_sha[:8], recovery,
                    )
                    # Main was advanced before the stash pop ran — the
                    # returned AdvanceOutcome.advanced_sha lets callers
                    # handling done_wip_recovery record correct
                    # done_provenance.
                    return AdvanceOutcome('pop_conflict', advanced_sha=merge_sha)

        # Main was advanced — the returned AdvanceOutcome.advanced_sha lets
        # callers record done_provenance against the SHA actually on main,
        # not the stale pre-rebase SHA from MergeResult.merge_commit.
        return AdvanceOutcome('advanced', advanced_sha=merge_sha)

    async def recover_red_main(
        self,
        target_sha: str,
        expected_main: str,
    ) -> RecoverResult:
        """Move refs/heads/main BACKWARD to *target_sha* atomically, break-glass past reify's gate.

        This is the enforce-safe break-glass recovery operation: a SINGLE CAS
        update-ref that drops a bad merge in one move (no rewind-then-readvance).
        Because the move is BACKWARD (history-rewriting), a project with an
        always-on non-fast-forward main-gate guard (reify) rejects it even when
        sanctioned, so — when configured — this engages a DURABLE bypass
        (main_gate_bypass_command) immediately before the update-ref and clears
        it (main_gate_bypass_clear_command) on every path afterward.  The bypass
        SUPERSEDES the sanction mark (they are mutually exclusive; see the
        engage block below).  Projects with only a sanction gate leave the
        bypass unset and fall back to advance_main's mark → update-ref →
        unmark-on-failure sequence unchanged.

        Args:
            target_sha:    The good SHA to restore main to (the pre-bad-merge state).
            expected_main: The current (bad) value of refs/heads/main; used as the
                           CAS old-value so a concurrent ref-move aborts cleanly.

        Returns:
            ``'rewound'``    — update-ref succeeded; main now points at target_sha.
            ``'cas_failed'`` — another writer moved the ref first; no change made.
            ``'error'``      — a SHA failed pre-validation; fix the SHA and retry.

        Note:
            The caller (skill) must ensure project_root is clean before invoking
            this method.  recover_red_main does NOT stash/pop uncommitted WIP —
            that dance is out of scope for a break-glass operation.
        """
        # ── Check working tree ────────────────────────────────────────────
        is_on_main = False
        rc, branch_out, _ = await _run(
            ['git', 'symbolic-ref', '--short', 'HEAD'],
            cwd=self.project_root,
        )
        if rc == 0 and branch_out.strip() == self.config.main_branch:
            is_on_main = True

        # ── Pre-validate SHAs (distinguish bad-input from CAS mismatch) ─────
        # A non-existent or non-commit SHA would make update-ref fail with a
        # repo-level error indistinguishable from a CAS mismatch.  Fail early
        # with 'error' so the runbook routes to "fix the SHA" rather than the
        # retry loop intended for genuine CAS races.
        for _sha_label, _sha_val in (
            ('target_sha', target_sha),
            ('expected_main', expected_main),
        ):
            _v_rc, _, _v_err = await _run(
                ['git', 'rev-parse', '--verify', f'{_sha_val}^{{commit}}'],
                cwd=self.project_root,
            )
            if _v_rc != 0:
                logger.error(
                    'recover_red_main: %s %r does not resolve to a commit; '
                    'fix the SHA before retrying. detail=%s',
                    _sha_label, (_sha_val or '')[:8], _v_err.strip(),
                )
                return 'error'

        # ── Main-gate engage + CAS move (bypass SUPERSEDES mark) ──────────
        # reify's reference-transaction hook (git>=2.28) runs an ALWAYS-ON
        # non-fast-forward guard whose ordering is: (1) if the durable bypass
        # is engaged -> `continue` (skip the ref, never reach the non-ff
        # check); (2) else reject any backward/history-rewriting ref move
        # UNCONDITIONALLY (not gated by ENFORCE, not opted out by the
        # sanction); (3) only if the non-ff guard passes is the SANCTION
        # sentinel consulted.  recover_red_main moves main BACKWARD
        # (expected_main is NOT an ancestor of target_sha), so the non-ff
        # guard (step 2) rejects the move BEFORE the sanction (step 3) is
        # reached — the mark alone is useless here.  So engage the DURABLE
        # bypass immediately before the CAS update-ref.
        #
        # Bypass is MUTUALLY EXCLUSIVE with the mark: reify's real config sets
        # BOTH (advance_main's forward ff moves need the sanction; recover's
        # backward move needs the bypass).  If we ran the mark alongside an
        # engaged bypass, the hook `continue`s on the bypass BEFORE it would
        # consume the one-shot sanction sentinel -> the sentinel lingers and
        # falsely sanctions the NEXT unrelated ref move (a real leak).  So when
        # the bypass command is configured we engage it and SKIP the mark.
        # Projects with a sanction-only gate (no non-ff guard) leave the bypass
        # unset and keep the existing mark path byte-for-byte unchanged.
        #
        # The engage step AND the CAS update-ref share ONE try/finally so the
        # DURABLE bypass is cleared on EVERY exit path — success, CAS failure,
        # an exception from the update-ref subprocess, AND an exception raised
        # mid-engage (e.g. a transport/output-capture error rather than a
        # non-zero rc).  bypass_engaged is therefore set True IMMEDIATELY
        # BEFORE the engage await, not after it: a bypass that partially
        # applies its durable state and then raises must still be cleared by
        # the finally.  (A bypassed txn consumes nothing — unlike the one-shot
        # mark sentinel reify's hook consumes on a successful SANCTIONED txn —
        # so recover_red_main is solely responsible for clearing the bypass;
        # leaving it engaged would disable the project's non-ff guard for all
        # subsequent ref moves.)
        bypass_engaged = False
        try:
            if self.config.main_gate_bypass_command:
                # Set engaged BEFORE the await (see the try/finally note above):
                # a partially-applied bypass whose _run then raises is still
                # cleared by the finally.
                bypass_engaged = True
                bypass_rc, _, bypass_err = await _run(
                    ['sh', '-c', self.config.main_gate_bypass_command],
                    cwd=self.project_root,
                )
                if bypass_rc != 0:
                    logger.warning(
                        'main_gate_bypass_command returned non-zero rc=%d: %s',
                        bypass_rc, bypass_err,
                    )
            elif self.config.main_gate_mark_command:
                mark_rc, _, mark_err = await _run(
                    ['sh', '-c', self.config.main_gate_mark_command],
                    cwd=self.project_root,
                )
                if mark_rc != 0:
                    logger.warning(
                        'main_gate_mark_command returned non-zero rc=%d: %s',
                        mark_rc, mark_err,
                    )

            # ── CAS move of refs/heads/main ───────────────────────────────
            rc, _, err = await _run(
                ['git', 'update-ref',
                 f'refs/heads/{self.config.main_branch}',
                 target_sha, expected_main],
                cwd=self.project_root,
            )
        finally:
            if bypass_engaged:
                if self.config.main_gate_bypass_clear_command:
                    clear_rc, _, clear_err = await _run(
                        ['sh', '-c', self.config.main_gate_bypass_clear_command],
                        cwd=self.project_root,
                    )
                    if clear_rc != 0:
                        logger.warning(
                            'main_gate_bypass_clear_command returned non-zero '
                            'rc=%d: %s',
                            clear_rc, clear_err,
                        )
                else:
                    # Defense-in-depth: GitConfig._reject_bypass_command_without_clear
                    # rejects bypass-without-clear at config load, so this branch
                    # should be UNREACHABLE.  If it is ever reached (a
                    # post-construction config mutation, or a future removal of
                    # that validator), fail LOUD rather than silently leave the
                    # durable bypass — and thus the project's non-fast-forward
                    # main-gate guard — DISABLED for every later ref move.
                    logger.error(
                        'recover_red_main: durable main-gate bypass was engaged '
                        'but main_gate_bypass_clear_command is unset — the '
                        'non-fast-forward main-gate guard has been left DISABLED. '
                        'This should be unreachable (the GitConfig validator '
                        'rejects it at load); investigate the config.'
                    )
        if rc != 0:
            # ── Main-gate unmark (best-effort cleanup) ────────────────────
            # Only on the mark path: when the bypass was engaged the mark was
            # never written (bypass supersedes mark), so there is nothing to
            # unmark — and the durable bypass has already been cleared in the
            # finally above.
            if not bypass_engaged and self.config.main_gate_unmark_command:
                unmark_rc, _, unmark_err = await _run(
                    ['sh', '-c', self.config.main_gate_unmark_command],
                    cwd=self.project_root,
                )
                if unmark_rc != 0:
                    logger.warning(
                        'main_gate_unmark_command returned non-zero rc=%d: %s',
                        unmark_rc, unmark_err,
                    )
            logger.warning(
                'recover_red_main: CAS update-ref failed (expected %s): %s',
                expected_main[:8], err,
            )
            return 'cas_failed'

        logger.info(
            'recover_red_main: rewound %s to %s',
            self.config.main_branch, target_sha[:8],
        )

        # ── Sync working tree to new HEAD ─────────────────────────────────
        if is_on_main:
            # Warn if the tree is dirty — read-tree will silently discard
            # uncommitted tracked changes.  The caller/runbook is expected to
            # clean up first; this is a last-resort advisory so an operator
            # under stress isn't silently burned.
            _st_rc, _st_out, _ = await _run(
                ['git', 'status', '--porcelain'],
                cwd=self.project_root,
            )
            if _st_rc == 0 and _st_out.strip():
                logger.warning(
                    'recover_red_main: working tree has uncommitted changes '
                    '(git status --porcelain non-empty); '
                    'git read-tree will silently discard tracked WIP. '
                    'Ensure project_root is clean before break-glass recovery.',
                )
            sync_rc, _, sync_err = await _run(
                ['git', 'read-tree', '-u', '--reset', 'HEAD'],
                cwd=self.project_root,
            )
            if sync_rc != 0:
                logger.error(
                    'read-tree failed after recover_red_main — working tree '
                    'is stale. error=%s', sync_err,
                )

        return 'rewound'

    async def push_main(self) -> PushResult:
        """Push local main to ``<remote>/<main_branch>`` as a fast-forward.

        Best-effort mirror step for ``advance_main``: keeps origin in sync
        without ever blocking the merge worker. Local main is the source of
        truth; this is a one-way replication. Never raises and never uses
        ``--force``.

        Returns:
            ``'pushed'``   — push succeeded.
            ``'noop'``     — disabled via ``config.push_after_advance``.
            ``'rejected'`` — non-fast-forward (origin diverged); logged at ERROR.
            ``'error'``    — network / auth / other transient failure;
                             logged at WARNING.
        """
        if not self.config.push_after_advance:
            return 'noop'

        refspec = f'{self.config.main_branch}:{self.config.main_branch}'
        rc, _, err = await _run(
            ['git', 'push', self.config.remote, refspec],
            cwd=self.project_root,
        )
        if rc == 0:
            logger.info(
                'Pushed %s to %s', self.config.main_branch, self.config.remote,
            )
            return 'pushed'

        # Classify the failure. git push surfaces non-ff in stderr with one of
        # several phrasings depending on version/locale.
        err_lower = err.lower()
        if any(s in err_lower for s in ('non-fast-forward', 'fetch first', '! [rejected]')):
            logger.error(
                'Push of %s to %s rejected (non-fast-forward) — origin has '
                'diverged. NOT force-pushing. stderr=%s',
                self.config.main_branch, self.config.remote, err,
            )
            return 'rejected'

        logger.warning(
            'Push of %s to %s failed (rc=%d) — leaving origin behind; '
            'next successful push will catch up. stderr=%s',
            self.config.main_branch, self.config.remote, rc, err,
        )
        return 'error'

    async def _index_lock_path(self) -> Path:
        """Resolve project_root's ``<git-dir>/index.lock`` path, memoised.

        Fast path: when ``<project_root>/.git`` is a real DIRECTORY (the
        ordinary layout) the answer is ``<project_root>/.git/index.lock``
        with no subprocess at all — this sits on advance_main's hot path and
        must not cost a fork on the clean happy path.  Fallback: for the
        ``.git``-FILE layout (a linked worktree / submodule) ask git itself
        via ``rev-parse --absolute-git-dir``.

        Memoised on the instance because a repository's git-dir does not move
        under a live GitOps.
        """
        cached = getattr(self, '_index_lock_path_cache', None)
        if cached is not None:
            return cached

        dot_git = self.project_root / '.git'
        if dot_git.is_dir():
            resolved = dot_git / 'index.lock'
        else:
            rc, git_dir, _ = await _run(
                ['git', 'rev-parse', '--absolute-git-dir'],
                cwd=self.project_root,
            )
            if rc == 0 and git_dir.strip():
                resolved = Path(git_dir.strip()) / 'index.lock'
            else:
                # Last resort: assume the ordinary layout rather than
                # raising.  A wrong path degrades to "no lock detected",
                # i.e. exactly today's behaviour — never worse.
                resolved = dot_git / 'index.lock'

        self._index_lock_path_cache: Path = resolved
        return resolved

    async def _index_lock_state(self) -> tuple[bool, float]:
        """Return ``(present, age_seconds)`` for project_root's index lock.

        ``age_seconds`` is derived from the lock file's mtime; it is the age
        half of the crashed-leftover verdict, whose other half is the holder
        scan (:meth:`_scan_index_lock_holders`).  Returns ``(False, 0.0)`` when absent; a ``stat`` race (the
        lock vanishing between ``exists`` and ``stat``) is treated as absent,
        which is the truth a moment later anyway.
        """
        lock_path = await self._index_lock_path()
        try:
            mtime = lock_path.stat().st_mtime
        except (FileNotFoundError, NotADirectoryError):
            return (False, 0.0)
        except OSError:
            # Unreadable for some other reason — do not invent contention.
            return (False, 0.0)
        return (True, max(0.0, time.time() - mtime))

    async def _scan_index_lock_holders(self) -> GitProcessScan:
        """The live git processes in project_root's work tree that could have
        written its index lock, scanned off the event loop."""
        return await asyncio.to_thread(
            self.holder_scanner, await self._index_lock_path(), self.project_root,
            proc_root=self.proc_root,
        )

    async def _await_index_lock_clear(
        self, *, timeout_s: float, context: str,
    ) -> IndexLockStandOff:
        """Wait (bounded by *timeout_s*) for project_root's index lock to clear.

        A lock still held at the end returns with the holder scan its reason
        must be rendered from (see :class:`IndexLockStandOff`).

        ``initial_age_s`` is the lock's age measured BEFORE the
        stand-off begins (0.0 when no lock was held).  It is the ONLY age that
        distinguishes a crashed-git leftover from a live commit, because any
        age read after the wait necessarily includes the wait: a lock created
        2s before a 300s stand-off reports 302s afterwards, exactly like an
        hour-old leftover reports 3900s.  Callers making a staleness judgement
        must use this value, never the post-wait age.

        The happy path — no lock — costs exactly one ``stat``: no subprocess,
        no sleep, no await of anything real, so a clean repo behaves
        byte-identically to before this gate existed.

        ``timeout_s == 0`` still PROBES (probe-only fail-fast): the off-switch
        disables the WAIT, never the classification, because parking through a
        foreign process's index lock would clobber the in-flight commit's
        staged/working state.  A long stand-off is loud rather than silent —
        a WARNING naming the lock path, its current age and *context* is
        emitted at most every ~30s while waiting.

        Uses a MONOTONIC clock for the deadline so a wall-clock adjustment
        mid-wait cannot extend or truncate the budget.

        A PROVEN crashed-git leftover (a complete holder scan finding no live
        git process that could have written the lock, and a pre-wait age past
        ``max(timeout_s, _INDEX_LOCK_STALE_FLOOR_S)``) short-circuits the wait
        entirely — see the inline rationale below.  A held lock costs one
        holder scan off the event loop, and a second at a timed-out deadline.
        """
        held, age = await self._index_lock_state()
        if not held:
            return IndexLockStandOff(
                cleared=True, waited_s=0.0, initial_age_s=0.0, holder_scan=None,
            )

        # Bind the pre-wait observation to a local the poll loop cannot
        # clobber — the loop rebinds `age` on every probe, which is exactly
        # how this (the only staleness-bearing) measurement used to be lost.
        initial_age = age
        lock_path = await self._index_lock_path()

        # ── Proven-leftover short-circuit ────────────────────────────
        # Waiting cannot clear a lock nobody holds; it only costs the
        # SERIALIZED merge worker the full grace for EVERY queued task until an
        # operator clears the file.  This very scan is returned, and
        # `merge_gates._map_advance_failure` renders its `rm -f` advice from it
        # through the same diagnose_index_lock and floor, so the wait is
        # skipped only when the reason then says why.  Every other verdict gets
        # the full stand-off: a live holder, however old its lock (the reify
        # commit that looked an hour stale finished minutes after a 0s
        # deferral), an unconfirmed scan, and a young lock.
        scan = await self._scan_index_lock_holders()
        diagnosis = diagnose_index_lock(
            initial_age_s=initial_age,
            grace_s=max(0.0, timeout_s),
            stale_floor_s=_INDEX_LOCK_STALE_FLOOR_S,
            scan=scan,
        )
        if diagnosis.verdict is IndexLockVerdict.CRASHED_LEFTOVER:
            logger.warning(
                'Foreign git index lock in project_root is ALREADY %.0fs old '
                '(past the %.0fs staleness floor) and no live git process holds '
                'it — skipping the stand-off, a crashed-git leftover will not '
                'clear by waiting. lock=%s context=%s',
                initial_age, diagnosis.stale_after_s, lock_path, context,
            )
            return IndexLockStandOff(
                cleared=False, waited_s=0.0, initial_age_s=initial_age, holder_scan=scan,
            )

        started = time.monotonic()
        deadline = started + max(0.0, timeout_s)
        # Cap the poll interval so a sub-second timeout_s still yields at
        # least one further probe rather than sleeping past its own deadline.
        interval = min(_INDEX_LOCK_POLL_INTERVAL_S, max(0.0, timeout_s)) or \
            _INDEX_LOCK_POLL_INTERVAL_S
        last_warned = started

        logger.warning(
            'Foreign git index lock held in project_root — standing off for '
            'up to %.0fs before giving up. lock=%s age=%.1fs verdict=%s '
            'holders=[%s] context=%s',
            max(0.0, timeout_s), lock_path, age, diagnosis.verdict,
            describe_holders(diagnosis.holders), context,
        )

        while time.monotonic() < deadline:
            await asyncio.sleep(min(interval, max(0.0, deadline - time.monotonic())))
            held, age = await self._index_lock_state()
            waited = time.monotonic() - started
            if not held:
                logger.info(
                    'Foreign git index lock cleared after %.1fs — proceeding '
                    'with advance. lock=%s context=%s',
                    waited, lock_path, context,
                )
                return IndexLockStandOff(
                    cleared=True, waited_s=waited, initial_age_s=initial_age,
                    holder_scan=None,
                )
            now = time.monotonic()
            if now - last_warned >= _INDEX_LOCK_WARN_INTERVAL_S:
                last_warned = now
                logger.warning(
                    'Still waiting on a foreign git index lock in '
                    'project_root after %.1fs (of %.0fs). lock=%s age=%.1fs '
                    'context=%s',
                    waited, max(0.0, timeout_s), lock_path, age, context,
                )

        # Final probe so a lock that cleared inside the last poll interval
        # is not misreported as still held at the deadline.
        held, _age = await self._index_lock_state()
        waited = time.monotonic() - started
        if not held:
            logger.info(
                'Foreign git index lock cleared after %.1fs — proceeding '
                'with advance. lock=%s context=%s',
                waited, lock_path, context,
            )
            return IndexLockStandOff(
                cleared=True, waited_s=waited, initial_age_s=initial_age,
                holder_scan=None,
            )
        return IndexLockStandOff(
            cleared=False, waited_s=waited, initial_age_s=initial_age,
            holder_scan=await self._scan_index_lock_holders(),
        )

    async def _park_wip_on_private_ref(self, label: str) -> None:
        """Park uncommitted WIP in project_root onto MERGE_PARK_REF.

        Uses ``git stash create`` (writes a stash commit WITHOUT touching
        the shared ``refs/stash`` stack) plus ``git update-ref`` to record
        it on a private ref the merge worker exclusively owns, then
        ``git read-tree -u --reset HEAD`` to clean the working tree —
        mirroring what ``git stash push`` used to do.  See MERGE_PARK_REF's
        module-level docstring for why the shared stash stack is unsafe here
        (incident 13674d3c68).

        Raises :class:`MergeParkError` if ``git stash create`` fails or
        produces no commit, or if the final ``git read-tree -u --reset HEAD``
        (which cleans the working tree after the WIP is captured on the ref)
        fails — the WIP is already safe on MERGE_PARK_REF at that point, but
        the caller must still halt rather than proceed with a dirty tree.
        Raises :class:`MergeParkContentionError` if MERGE_PARK_REF already
        exists — the merge worker is serialized, so a resolvable ref here is
        either an invariant violation or a crash-leftover holding real,
        unrecovered WIP; it is never overwritten.
        Raises :class:`MergeParkLockContentionError` (a ``MergeParkError``
        SUBCLASS, so it must be caught FIRST) instead of the generic
        ``MergeParkError`` when the ``git stash create`` failure happens
        while a FOREIGN git process holds ``<git-dir>/index.lock`` —
        transient contention rather than a park infra fault.  That re-probe
        closes the TOCTOU window advance_main's pre-park gate cannot cover.

        The transient classification is DELIBERATELY confined to the
        stash-create site, which is the only failure that leaves NOTHING
        behind: no ref, no tree write.  A ``read-tree`` failure happens
        AFTER ``update-ref`` has already created MERGE_PARK_REF, so
        classifying it transient would return a per-task
        ``'park_lock_contended'`` (no cleanup, no apply) while leaving the
        ref dangling — and the NEXT advance's single-flight guard would then
        raise :class:`MergeParkContentionError` and halt the whole queue.
        That converts a transient race into a guaranteed later halt, so the
        read-tree site keeps the loud generic ``MergeParkError``
        (``'stash_failed'``) with the WIP safe on the ref.  It also keeps
        the ``'park_lock_contended'`` operator message's "NOTHING in
        project_root was modified" claim (merge_gates) factually true.
        """
        # Single-flight guard: explicit pre-check so a stale/contended ref
        # fails loudly with a clear message rather than via the terser
        # update-ref rc=128 below (which is a belt-and-braces backstop for
        # the TOCTOU window, not the primary signal).
        guard_rc, guard_sha, _ = await _run(
            ['git', 'rev-parse', '--verify', '--quiet', MERGE_PARK_REF],
            cwd=self.project_root,
        )
        if guard_rc == 0:
            raise MergeParkContentionError(
                f'{MERGE_PARK_REF} already exists at {guard_sha.strip()!r} — '
                'refusing to overwrite (stale or contended park).'
            )

        stash_rc, stash_sha, stash_err = await _run(
            ['git', 'stash', 'create', f'merge-queue: pre-advance for {label}'],
            cwd=self.project_root,
        )
        stash_sha = stash_sha.strip()
        if stash_rc != 0 or not stash_sha:
            # Re-probe the index lock: advance_main's gate cannot cover the
            # TOCTOU window where a concurrent `git commit --only` grabs the
            # index right after the probe.  Under a held lock this failure is
            # rc=1 with EMPTY stdout AND stderr (git 2.43), so the message
            # interpolated below carries no diagnostic signal at all —
            # positive lock detection is the only available classifier.
            lock_held, lock_age = await self._index_lock_state()
            if lock_held:
                raise MergeParkLockContentionError(
                    f'git stash create failed because a foreign git process '
                    f'holds {await self._index_lock_path()} '
                    f'(age={lock_age:.1f}s) — transient contention, not a '
                    f'park infra failure (rc={stash_rc})'
                )
            raise MergeParkError(
                f'git stash create failed or produced no commit (rc={stash_rc}, '
                f'stdout={stash_sha!r}, stderr={stash_err!r})'
            )

        # Atomic create-only update-ref: the all-zeros old-value makes this
        # fail (rc=128) if the ref already exists — a belt-and-braces
        # backstop closing the TOCTOU window between the guard check above
        # and this update-ref (the merge worker's serialization precludes
        # this in practice, but the atomic form costs nothing).
        update_rc, _, update_err = await _run(
            ['git', 'update-ref', MERGE_PARK_REF, stash_sha, '0' * 40],
            cwd=self.project_root,
        )
        if update_rc != 0:
            raise MergeParkContentionError(
                f'update-ref {MERGE_PARK_REF} refused (rc={update_rc}) — ref '
                f'appeared concurrently: {update_err!r}'
            )

        reset_rc, _, reset_err = await _run(
            ['git', 'read-tree', '-u', '--reset', 'HEAD'],
            cwd=self.project_root,
        )
        if reset_rc != 0:
            # NO lock re-probe here, deliberately — unlike the stash-create
            # site above, this failure happens AFTER update-ref created
            # MERGE_PARK_REF.  Raising the transient subclass would make
            # advance_main return 'park_lock_contended', which neither
            # deletes the ref nor sets did_park, so nothing ever applies or
            # cleans it up; the next advance's single-flight guard would
            # then hit MergeParkContentionError -> 'stash_failed' and halt
            # the entire queue.  Keeping the loud generic MergeParkError
            # here trades a same-cycle halt (WIP safe on the ref, one
            # recovery) for a guaranteed later one, and keeps
            # 'park_lock_contended' honestly meaning "nothing was modified".
            raise MergeParkError(
                f'read-tree -u --reset HEAD failed after parking WIP on '
                f'{MERGE_PARK_REF} (rc={reset_rc}, stderr={reset_err!r}) — '
                'WIP is safe on the ref, but the working tree may still be '
                'dirty; halting rather than proceeding out of sync.'
            )

    async def _create_recovery_branch_from_park_ref(self, label: str) -> str:
        """Create a branch from MERGE_PARK_REF to preserve WIP, then clean up.

        1. Create a deterministic branch name.
        2. ``git branch <name> MERGE_PARK_REF`` — makes the parked commit
           reachable from a plain branch.
        3. ``git update-ref -d MERGE_PARK_REF`` — safe now (WIP reachable
           via the branch); frees the private ref for the next park.
        4. ``git read-tree -u --reset HEAD`` — clean working tree (removes
           conflict markers and UU state).

        Returns the recovery branch name.
        """
        from datetime import UTC, datetime

        iso = datetime.now(UTC).strftime('%Y%m%dT%H%M%S')
        name = f'wip/recovery-{label}-{iso}'

        # Create branch pointing at the parked commit
        await _run(
            ['git', 'branch', name, MERGE_PARK_REF],
            cwd=self.project_root,
        )
        # Delete the private ref (WIP is now reachable via the branch).  A
        # failed delete leaks the ref rather than losing WIP (the branch
        # already anchors it), but the leak would surface as a confusing
        # MergeParkContentionError halt on the *next* park — log loudly now
        # so the real cause is diagnosable.
        del_rc, _, del_err = await _run(
            ['git', 'update-ref', '-d', MERGE_PARK_REF], cwd=self.project_root,
        )
        if del_rc != 0:
            logger.critical(
                'CRITICAL: failed to delete %s after branching WIP to %s '
                '(rc=%d, err=%s) — the ref may leak and cause a spurious '
                'contention halt on the next park.',
                MERGE_PARK_REF, name, del_rc, del_err,
            )
        # Reset working tree to HEAD (removes conflict markers / UU state)
        await _run(
            ['git', 'read-tree', '-u', '--reset', 'HEAD'],
            cwd=self.project_root,
        )
        return name

    async def _safe_restore_park_with_recovery(
        self, label: str,
    ) -> tuple[bool, str | None]:
        """Apply MERGE_PARK_REF and preserve WIP on a recovery branch if it conflicts.

        1. Run ``git stash apply MERGE_PARK_REF`` — restores WIP from the
           private ref the merge worker exclusively owns, never the shared
           stash stack.
        2. Check return code AND ``_detect_unmerged_paths`` — either signal
           is sufficient to declare failure (belt-and-braces).
        3. On failure: call ``_create_recovery_branch_from_park_ref(label)``
           which branches off MERGE_PARK_REF, deletes the ref, and resets
           the working tree to HEAD.
        4. On success: delete MERGE_PARK_REF (WIP is now applied to the
           working tree).
        5. Return ``(True, None)`` on clean apply, or
           ``(False, recovery_branch_name)`` on conflict.
        """
        apply_rc, _, apply_err = await _run(
            ['git', 'stash', 'apply', MERGE_PARK_REF], cwd=self.project_root,
        )
        unmerged = await self._detect_unmerged_paths(self.project_root)

        if apply_rc != 0 or unmerged:
            logger.warning(
                'Park ref apply failed (rc=%d, unmerged=%s, err=%s) for label %r — '
                'creating recovery branch to preserve WIP.',
                apply_rc, unmerged or [], apply_err, label,
            )
            recovery = await self._create_recovery_branch_from_park_ref(label)
            return (False, recovery)

        # Delete the private ref (WIP is now applied to the working tree).
        # A failed delete leaks the ref — it doesn't lose WIP (already
        # applied), but the leak surfaces as a confusing spurious
        # MergeParkContentionError halt on the *next* park; log loudly now
        # so the real cause is diagnosable.
        del_rc, _, del_err = await _run(
            ['git', 'update-ref', '-d', MERGE_PARK_REF], cwd=self.project_root,
        )
        if del_rc != 0:
            logger.critical(
                'CRITICAL: failed to delete %s after a clean apply for label '
                '%r (rc=%d, err=%s) — the ref may leak and cause a spurious '
                'contention halt on the next park.',
                MERGE_PARK_REF, label, del_rc, del_err,
            )
        return (True, None)

    async def has_dirty_working_tree(self) -> str:
        """Return names of tracked dirty files, or empty string if clean.

        Excludes untracked files.  The leftover ``.task/`` (if any) is
        covered by this repo's root ``.gitignore`` ``.task/`` entry, so it
        never appears here without a pathspec exclusion.
        """
        _, unstaged, _ = await _run(
            ['git', 'diff', '--name-only', '--', '.'],
            cwd=self.project_root,
        )
        _, staged, _ = await _run(
            ['git', 'diff', '--name-only', '--cached', '--', '.'],
            cwd=self.project_root,
        )
        files = {f.strip() for f in (unstaged + '\n' + staged).splitlines() if f.strip()}
        return '\n'.join(sorted(files))

    async def _detect_unmerged_paths(self, cwd: Path) -> list[str]:
        """Return sorted list of file paths that are in an unmerged state.

        Uses ``git status --porcelain`` XY parsing — a path is unmerged if
        either the index (X) or working-tree (Y) column is ``U``, OR if both
        columns are the same add/delete marker (``AA`` or ``DD``).

        Returns an empty list when the tree is clean or fully merged.
        """
        _, porcelain, _ = await _run(
            ['git', 'status', '--porcelain'],
            cwd=cwd,
        )
        unmerged: list[str] = []
        for line in porcelain.splitlines():
            if len(line) < 4:
                continue
            xy = line[:2]
            path = line[3:]
            if 'U' in xy or xy in ('AA', 'DD'):
                unmerged.append(path.strip())
        return sorted(unmerged)

    async def unmerged_paths(self, cwd: Path) -> tuple[str, ...]:
        """The paths left unmerged in *cwd*'s index by a conflicted merge.

        ``-z`` with ``-c core.quotePath=false`` keeps every path byte-faithful,
        as in :meth:`merge_tree_conflicts`. Raises ``RuntimeError`` when git
        cannot list them.
        """
        rc, out, err = await _run(
            [
                'git', '-c', 'core.quotePath=false',
                'diff', '--name-only', '--diff-filter=U', '-z',
            ],
            cwd=cwd,
        )
        if rc != 0:
            raise RuntimeError(f'git diff --diff-filter=U failed in {cwd} (rc={rc}): {err}')
        return tuple(dict.fromkeys(path for path in out.split('\0') if path))

    async def _conflicted_paths_or_none(self, cwd: Path) -> tuple[str, ...] | None:
        """The unmerged paths a conflicted merge left in *cwd*; ``None`` when git names none.

        The conflict verdict is textual (:meth:`_run_no_ff_merge`), so an empty
        listing is as unknown as a failed one: recording ``()`` would claim the
        conflict touched no path. The paths are a record only, so failing to
        list them never turns the conflict into an exception.
        """
        try:
            paths = await self.unmerged_paths(cwd)
        except RuntimeError:
            logger.warning('Could not list the unmerged paths in %s', cwd, exc_info=True)
            return None
        if not paths:
            logger.warning('git reported a merge conflict in %s but no unmerged path', cwd)
            return None
        return paths

    async def get_conflict_details(
        self, cwd: Path, conflicted_paths: tuple[str, ...] | None,
    ) -> str:
        """Describe *conflicted_paths*, each with its conflicted diff in *cwd*."""
        if not conflicted_paths:
            return 'Conflicting files could not be listed'

        details = ['Conflicting files:\n' + '\n'.join(conflicted_paths) + '\n']
        for filepath in conflicted_paths:
            _, diff, _ = await _run(['git', 'diff', '--', filepath], cwd=cwd)
            details.append(f'--- {filepath} ---\n{diff[:2000]}')

        return '\n'.join(details)

    async def abort_merge(self, cwd: Path) -> None:
        """Abort an in-progress merge."""
        await rebase_recovery.guarded_abort('merge', cwd, _run)
        logger.info('Merge aborted')

    async def rename_worktree(
        self,
        old_path: Path,
        new_path: Path,
        old_branch: str,
        new_branch: str,
    ) -> None:
        """Rename a registered worktree and its branch atomically.

        Used by the auto-eval hook to preserve the original
        attempt's branch + worktree (suffixed ``-skip-attempt``) so the
        full-architect redo can use the original branch name without
        clobbering the artefacts of the optimistic-path attempt.

        Args:
            old_path: Current worktree path (registered with git).
            new_path: Destination worktree path (must not exist).
            old_branch: Branch name without the ``branch_prefix``.
            new_branch: Destination branch name without the ``branch_prefix``.

        Raises:
            RuntimeError: if ``git worktree move`` or ``git branch -m``
                returns a non-zero exit code. The caller is expected to
                surface this as an auto-eval failure and fall back to the
                normal block path.
        """
        full_old = f'{self.config.branch_prefix}{old_branch}'
        full_new = f'{self.config.branch_prefix}{new_branch}'

        await self._move_registered_worktree(old_path, new_path)

        rc, _, err = await _run(
            ['git', 'branch', '-m', full_old, full_new],
            cwd=self.project_root,
        )
        if rc != 0:
            # Best-effort rollback of the worktree move so the caller can
            # retry. The directory rename is the half that actually
            # surfaces conflicts; the branch rename rarely fails alone.
            await _run(
                ['git', 'worktree', 'move', str(new_path), str(old_path)],
                cwd=self.project_root,
            )
            raise RuntimeError(
                f'rename_worktree: git branch -m {full_old} -> {full_new} '
                f'failed (rc={rc}): {err}'
            )
        await self._carry_branch_records(full_old, full_new)

        logger.info(
            'Renamed worktree %s -> %s and branch %s -> %s',
            old_path, new_path, full_old, full_new,
        )

    async def cleanup_worktree(self, worktree: Path, branch: str) -> None:
        """Remove worktree and delete branch.

        **Pool-aware**: if *worktree* is a warm lane, routes to
        :meth:`release_warm_lane` (retain worktree + ``target/``, flip FREE)
        instead of removing.  Mirrors :meth:`cleanup_merge_worktree`'s
        persistent-path no-op pattern.  Covers the workflow done-gate and all
        harness reconcile call sites without touching each individually.
        """
        if self.warm_lane_pool is not None and self.warm_lane_pool.is_lane(worktree):
            await self.release_warm_lane(worktree, branch)
            return

        # Symmetric for the merge-speculation pool: a '_spec-' lane must be
        # RELEASED back to its pool (retain worktree + target/, flip FREE),
        # never removed.  Without this, a spec lane routed here (e.g. by the
        # crash-recovery sweep) would be git-worktree-removed and lose its
        # pool slot.  warm=True selects the pool-retain path in
        # release_spec_lane.
        if (
            self.spec_warm_lane_pool is not None
            and self.spec_warm_lane_pool.is_lane(worktree)
        ):
            await self.release_spec_lane(worktree, warm=True)
            return

        # ── Teardown-archival guard (task 2786 β; task 3619 leaf 2)  ────────
        # Before the worktree — and the per-task Claude config dir INSIDE it —
        # is destroyed, make every still-un-archived agent transcript durable
        # in the archive root OUTSIDE the worktree. This closes the
        # abandoned-in-flight tail the producer hook (workflow.py _invoke)
        # cannot: a role in flight when the orchestrator died, whose task is
        # reaped without a completed resume.
        #
        # SYNCHRONOUS, and that is the point. This used to be
        # `await asyncio.to_thread(archive_task_transcripts, ...)` with an
        # `except asyncio.CancelledError: raise` clause below it, offloaded so
        # a blocking file copy could not stall the shared event loop. Task 3618
        # dropped the compression and task 3619 turned the copy into a rename,
        # so what remains is a glob plus O(1) metadata syscalls — and the
        # offload had become strictly harmful: an `await` is a cancellation
        # point, the SIGTERM that triggers teardown is what delivers the
        # cancellation, and `git worktree remove --force` below is NOT
        # cancellable. The archival was therefore the one part of teardown a
        # shutdown could skip, immediately before the step that destroys what
        # it skipped. There is no longer an await here to cancel.
        #
        # Reached only on COLD removals: warm/spec lanes returned above (they
        # are retained, not removed), and branch == task_id at every cold call
        # site, so it is the task_id the config-dir path and archive layout
        # key on. Idempotent with the producer — same archive_root + task_id,
        # so the already-current skip fires and the normal case is a cheap
        # corroboration.
        if self.transcript_archive is not None and self.transcript_archive.enabled:
            config_dir = worktree / '.task' / f'claude-config-{branch}'
            # Fast-skip when the config dir is already gone (external
            # worktrees, already-cleaned dirs): a cheap no-op rather than a
            # glob of an absent projects/ tree.
            if config_dir.exists():
                archive_root = self.project_root / self.transcript_archive.root
                try:
                    outcome = archive_before_delete(
                        config_dir,
                        branch,
                        archive_root=archive_root,
                    )
                except Exception:
                    # Best-effort: teardown must never be blocked by a broken
                    # or contract-regressed archiver. archive_before_delete is
                    # total by contract, but its top-level glob / Path /
                    # archive_root construction is not individually guarded —
                    # swallow any escaped error here so `git worktree remove`
                    # still runs. Loud, not silent: logged as a structured fact.
                    logger.warning(
                        'Transcript archival backstop failed for task %s '
                        '(worktree %s)',
                        branch,
                        worktree,
                        exc_info=True,
                        extra={'task_id': branch, 'worktree': str(worktree)},
                    )
                else:
                    if outcome.held:
                        # A hold at THIS site is a genuine loss, and taking it
                        # is still the right call. Everywhere else a held
                        # transcript survives until the next boot's sweeper
                        # re-archives it; here `git worktree remove --force`
                        # destroys it moments from now. The guard's promise is
                        # that IT never deletes an un-archived transcript, not
                        # that it can save one from the removal it is a
                        # precondition of. Blocking the removal instead would
                        # trade a bounded, counted, escalated transcript loss
                        # for an unbounded hold on a worktree and the lane slot
                        # it occupies — the worse failure. So: name it, then
                        # proceed.
                        logger.warning(
                            'Transcript archival backstop: %d transcript(s) '
                            'could not be archived for task %s and are about '
                            'to be destroyed with worktree %s: %s',
                            len(outcome.held),
                            branch,
                            worktree,
                            ', '.join(str(q) for q in outcome.held),
                            extra={
                                'task_id': branch,
                                'worktree': str(worktree),
                                'held': [str(q) for q in outcome.held],
                            },
                        )

        full_branch = f'{self.config.branch_prefix}{branch}'

        # Remove worktree
        rc, _, err = await _run(
            ['git', 'worktree', 'remove', str(worktree), '--force'],
            cwd=self.project_root,
        )
        if rc != 0:
            logger.warning(f'Failed to remove worktree {worktree}: {err}')

        # Delete branch — on-main only: skip if the branch carries commits
        # beyond main (i.e. still holds unmerged WIP).
        await self._delete_branch_if_on_main(full_branch, context='cleanup_worktree')

        logger.info(f'Cleaned up worktree {worktree} and branch {full_branch}')

    async def reclaim_worktree_build_artifacts(
        self,
        worktree: Path,
        dir_names: list[str] | None = None,
    ) -> list[Path]:
        """Remove regenerable build-artifact directories from a done worktree.

        Drops only the named build-output subdirectories (e.g. ``target/``)
        and never touches git refs, the worktree admin entry, or any other
        content.  This is appropriate when the task's merge commit is
        confirmed on main but the branch tip is a pre-rebase duplicate —
        the forensic history is preserved while the large regenerable cache
        is reclaimed.

        *dir_names* overrides which subdirectory names to reap.  When
        ``None``, falls back to ``self.config.reap_build_artifact_dirs``
        (default ``['target']``).

        Best-effort: each removal is wrapped in try/except; failures are
        logged as warnings but never propagated.  Mirrors the
        never-raise contract of ``cleanup_merge_worktree`` and
        ``prune_worktrees``.

        Returns the list of directory paths that were successfully removed.
        Returns ``[]`` when nothing was reaped (dirs absent or worktree
        path does not exist).
        """
        names = dir_names if dir_names is not None else self.config.reap_build_artifact_dirs
        removed: list[Path] = []

        for name in names:
            candidate = worktree / name
            if not candidate.is_dir():
                continue
            try:
                await remove_tree(candidate)
                removed.append(candidate)
            except Exception:
                logger.warning(
                    'reclaim_worktree_build_artifacts: failed to remove %s',
                    candidate, exc_info=True,
                )

        if removed:
            logger.info(
                'reclaim_worktree_build_artifacts: removed %d dir(s) from %s: %s',
                len(removed), worktree, [str(p) for p in removed],
            )
        return removed

    # ── Orphan-worktree hygiene (Fix B/C) ─────────────────────────────

    @property
    def quarantine_base(self) -> Path:
        """Sibling base for quarantined worktrees — OUTSIDE ``worktree_base``.

        A direct sibling (``<worktree_dir>-orphaned``) rather than a child, so
        a quarantined worktree is never re-scanned by crash-recovery or the
        orphan reaper (both iterate ``worktree_base`` only).
        """
        return self.worktree_base.parent / f'{self.worktree_base.name}-orphaned'

    async def worktree_has_unsaved_work(self, worktree: Path, branch: str) -> bool:
        """Whether a worktree holds work that must be preserved before removal.

        ``True`` if EITHER the branch carries commits beyond main
        (``rev-list --count main..task/<branch> > 0``) OR the working tree is
        dirty (``git status --porcelain`` non-empty).  **Fail-safe ``True``**
        on any git error (including a missing branch) — never report a worktree
        as safe-to-reap when we cannot prove it is empty and clean.
        """
        full_branch = f'{self.config.branch_prefix}{branch}'
        try:
            # Commits beyond main.  A missing branch makes rev-list fail → True.
            rc, out, _ = await _run(
                ['git', 'rev-list', '--count',
                 f'{self.config.main_branch}..{full_branch}'],
                cwd=self.project_root,
            )
            if rc != 0:
                return True
            if int(out.strip()) > 0:
                return True
            # No commits beyond main — check for uncommitted WIP in the tree.
            rc, status_out, _ = await _run(
                ['git', 'status', '--porcelain'],
                cwd=worktree,
            )
            if rc != 0:
                return True
            return bool(status_out.strip())
        except (WorktreeMissing, ValueError, OSError) as e:
            logger.warning(
                'worktree_has_unsaved_work: error inspecting %s (%s) — '
                'treating as unsaved (fail-safe)', worktree, e,
            )
            return True

    async def quarantine_worktree(
        self, worktree: Path, branch: str, reason: str, *, stored_title: str | None = None,
    ) -> QuarantineOutcome:
        """Relocate a worktree (and its branch) into the quarantine base.

        *branch* may be a bare id (``42``) or a full ref (``task/42``): it is
        normalized here, once, through
        ``shared/src/shared/branch_names.py::bare_queued_branch_id``. The
        worktree moves to ``quarantine_base/<bare>-<UTC-ts>``. The branch
        ``<prefix><bare>`` is renamed to ``<prefix><bare>-<ts>`` unless ANOTHER
        registered worktree holds it; the rule is the same whether the moved
        worktree holds it, is detached, is on another branch, or is no longer
        registered. ``outcome.branch`` is None only when no branch was parked.
        WIP is committed only when the moved worktree holds the branch being
        parked; any other checkout moves with its WIP intact. A dir git no
        longer lists as a worktree is moved with a plain rename.

        A relocation is recorded before this returns
        (``orchestrator/src/orchestrator/quarantine_provenance.py::record_quarantine_provenance``):
        the task's artifacts are copied into the parking, and the live task
        plan gains a ``_quarantined_from`` entry, carrying *stored_title* (the
        title an identity-mismatch caller read from the worktree) as evidence.
        It reads the PRE-move *worktree* path, so it runs ahead of any caller
        relocating a ``.task-meta`` root.

        Logs a WARNING and returns the parking as a :class:`QuarantineOutcome`,
        or ``NOT_RELOCATED`` if the relocation could not complete; a failed
        move whose branch could not be renamed back returns a None ``dest``
        naming the stranded ``branch``. **Never raises** — callers treat a
        ``None`` ``dest`` as "left in place".
        """
        bare = bare_queued_branch_id(branch, self.config.branch_prefix)
        parked = f'{bare}-{_utc_stamp()}'
        dest_path = self.quarantine_base / parked
        try:
            parked_branch = await self._relocate_into_quarantine(
                worktree, dest_path, bare, parked, reason=reason,
            )
        except Exception as e:
            logger.warning(
                'quarantine_worktree: failed to relocate %s (reason=%s): %s',
                worktree, reason, e,
            )
            return await self._parked_outcome(None, _stranded_branch(e))
        outcome = await self._parked_outcome(dest_path, parked_branch)
        logger.warning(
            'QUARANTINED worktree %s -> %s (reason=%s, parked branch=%s, '
            'commits beyond main=%s)',
            worktree, dest_path, reason, outcome.branch, outcome.unique_commit_count,
        )
        record_quarantine_provenance(worktree, bare, outcome, reason, stored_title=stored_title)
        return outcome

    async def _relocate_into_quarantine(
        self, worktree: Path, dest: Path, bare: str, parked: str, *, reason: str,
    ) -> str | None:
        """Move *worktree* to *dest*, renaming branch ``<prefix><bare>`` to ``<prefix><parked>`` unless ANOTHER registered worktree holds it.

        The rule is the same whether *worktree* holds the branch, is detached,
        is on another branch, or is unregistered; WIP is committed only when
        it holds the branch. Returns the parked full ref, or None when there
        was no branch to park.
        """
        checkouts = await self._worktree_checkouts()
        held = f'refs/heads/{self.config.branch_prefix}{bare}'
        here = worktree.resolve()
        held_elsewhere = any(
            ref == held for path, ref in checkouts.items() if path != here
        )
        if checkouts.get(here) == held:
            try:
                await self.commit(worktree, f'chore: quarantine WIP ({reason})')
            except Exception as e:
                logger.warning(
                    'quarantine_worktree: WIP commit failed for %s (%s) — '
                    'continuing with relocation: %s', worktree, reason, e,
                )
        return await self._move_with_branch_parked(
            bare, parked, rename_branch=not held_elsewhere,
            move=(lambda: self._move_registered_worktree(worktree, dest)) if here in checkouts
            else (lambda: self._rename_unregistered(worktree, dest, parked)),
        )

    async def _worktree_checkouts(self) -> dict[Path, str | None]:
        """Every registered worktree's resolved path, mapped to its checked-out ref (None when detached); raises when git cannot list them."""
        rc, out, err = await _run(
            ['git', 'worktree', 'list', '--porcelain'], cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(f'git worktree list failed (rc={rc}): {err}')
        checkouts: dict[Path, str | None] = {}
        current: Path | None = None
        for line in out.splitlines():
            if line.startswith('worktree '):
                current = Path(line[len('worktree '):].strip()).resolve()
                checkouts[current] = None
            elif line.startswith('branch ') and current is not None:
                checkouts[current] = line[len('branch '):].strip()
        return checkouts

    async def _move_registered_worktree(self, old_path: Path, new_path: Path) -> None:
        new_path.parent.mkdir(parents=True, exist_ok=True)
        rc, _, err = await _run(
            ['git', 'worktree', 'move', str(old_path), str(new_path)],
            cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(
                f'git worktree move {old_path} -> {new_path} failed (rc={rc}): {err}'
            )

    async def _move_with_branch_parked(
        self, bare: str, parked: str, *, rename_branch: bool,
        move: Callable[[], Awaitable[None]],
    ) -> str | None:
        """Run *move*, renaming branch ``<prefix><bare>`` to ``<prefix><parked>`` first when *rename_branch* and it exists.

        A failed *move* renames the branch back, so the two stay together. A
        failed rename-back is logged naming the stranded parked ref, and
        raises :class:`_ParkedBranchStranded` carrying it. Returns the parked
        full ref, or None when no branch was renamed.
        """
        prefix = self.config.branch_prefix
        full_old, full_new = f'{prefix}{bare}', f'{prefix}{parked}'
        if not rename_branch or await self.resolve_branch_sha(full_old) is None:
            await move()
            return None
        rc, _, err = await _run(['git', 'branch', '-m', full_old, full_new], cwd=self.project_root)
        if rc != 0:
            raise RuntimeError(f'git branch -m {full_old} -> {full_new} failed (rc={rc}): {err}')
        try:
            await move()
        except BaseException as move_error:
            if not await self._rename_branch_back(full_new, full_old) and isinstance(move_error, Exception):
                raise _ParkedBranchStranded(full_new, move_error) from move_error
            raise
        await self._carry_branch_records(full_old, full_new)
        return full_new

    async def _rename_branch_back(self, parked: str, original: str) -> bool:
        """Rename *parked* back to *original*; False, logging the work as STRANDED on *parked*, when git refuses."""
        rc, _, err = await _run(['git', 'branch', '-m', parked, original], cwd=self.project_root)
        if rc != 0:
            logger.error(
                'quarantine_worktree: move failed and the branch rename-back '
                '%s -> %s failed too (rc=%s): %s — the work is STRANDED on %s',
                parked, original, rc, err, parked,
            )
        return rc == 0

    async def _rename_unregistered(self, worktree: Path, dest: Path, parked: str) -> None:
        """Rename a dir ``git worktree move`` refuses (its admin entry is gone) to *dest*.

        ``os.rename`` never copies: a cross-device *dest* fails rather than
        duplicating a warm lane's build tree. The dir's gitfile is repointed
        first (:meth:`_sever_parked_gitfile`) and restored if the move fails.
        """
        if dest.exists():
            raise FileExistsError(f'quarantine destination {dest} already exists')
        original_gitfile = await self._sever_parked_gitfile(worktree, parked)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.rename(worktree, dest)
        except OSError:
            if original_gitfile is not None:
                try:
                    (worktree / '.git').write_text(original_gitfile)
                except OSError as restore_error:
                    logger.error(
                        'quarantine_worktree: could not restore the gitfile of %s: %s',
                        worktree, restore_error,
                    )
            raise

    async def _sever_parked_gitfile(self, worktree: Path, parked: str) -> str | None:
        """Repoint *worktree*'s ``.git`` gitfile at ``<common-dir>/worktrees/<parked>``, an admin entry git never creates.

        An unregistered dir's gitfile still names its ORIGINAL admin entry,
        which the next ``git worktree add`` at the same slot recreates; git in
        the parking would then report and commit onto that live task's
        checkout. Pointed at a parking-unique, absent entry, git there fails
        closed (``not a git repository``). Returns the original gitfile text,
        or None when there is no gitfile to repoint.
        """
        gitfile = worktree / '.git'
        if not gitfile.is_file():
            return None
        rc, common_dir, err = await _run(
            ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
            cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(f'git rev-parse --git-common-dir failed (rc={rc}): {err}')
        original = gitfile.read_text()
        gitfile.write_text(f'gitdir: {Path(common_dir.strip()) / "worktrees" / parked}\n')
        return original

    async def _parked_outcome(self, dest: Path | None, parked_branch: str | None) -> QuarantineOutcome:
        """Describe where a quarantine left the work; never raises, so a moved lane is never reported as unmoved."""
        if parked_branch is None:
            return QuarantineOutcome(dest=dest)
        try:
            return QuarantineOutcome(
                dest=dest,
                branch=parked_branch,
                tip_sha=await self.resolve_branch_sha(parked_branch),
                unique_commit_count=await self.commits_beyond_main(parked_branch),
            )
        except Exception as e:
            logger.warning(
                'quarantine_worktree: could not measure parked branch %s: %s', parked_branch, e,
            )
            return QuarantineOutcome(dest=dest, branch=parked_branch)

    async def park_prior_incarnation(
        self, branch_name: str, *, reason: str,
    ) -> ParkedIncarnation | None:
        """Rename everything ``task/<branch_name>`` left behind aside, never
        resetting or deleting; ``None`` when nothing existed.

        Raises on any step it cannot prove. The why lives in
        ``orchestrator/src/orchestrator/recut_ruling.py``.
        """
        prefix = self.config.branch_prefix
        had_branch = await self.resolve_branch_sha(f'{prefix}{branch_name}') is not None
        pool = self.warm_lane_pool
        assigned = pool.assignment_for(branch_name) if pool is not None else None
        quarantined = await self._quarantine_cold_incarnation(branch_name, reason)
        parked_name = (
            quarantined.dest.name if quarantined.dest is not None else f'{branch_name}-{_utc_stamp()}'
        )
        parked_branch = quarantined.branch
        if had_branch and parked_branch is None:
            await self._rename_branch_aside(branch_name, parked_name)
            parked_branch = f'{prefix}{parked_name}'
        if assigned is not None:
            await self.release_warm_lane(assigned, branch_name)
        relocated = self._park_meta_roots(branch_name, parked_name)
        if not had_branch and assigned is None and not relocated:
            return None
        parked = ParkedIncarnation(
            parked_branch=parked_branch,
            parked_tip=await self.resolve_branch_sha(parked_branch) if parked_branch else None,
            quarantined_worktree=str(quarantined.dest) if quarantined.dest is not None else None,
            relocated_meta_roots=tuple(relocated),
        )
        logger.warning(
            'PARKED prior incarnation of %s%s (reason=%s): %s',
            prefix, branch_name, reason, parked,
        )
        return parked

    async def _quarantine_cold_incarnation(
        self, branch_name: str, reason: str,
    ) -> QuarantineOutcome:
        """Quarantine the registered cold worktree for *branch_name*; its ``dest`` is None only when none is registered."""
        cold = self.worktree_base / branch_name
        if not await self._is_registered_worktree(cold):
            return NOT_RELOCATED
        outcome = await self.quarantine_worktree(cold, branch_name, reason)
        if outcome.dest is None:
            raise RuntimeError(f'park_prior_incarnation: could not quarantine {cold}')
        return outcome

    async def _rename_branch_aside(self, branch_name: str, parked_name: str) -> None:
        """Free any lane checkout of ``task/<branch_name>``, then rename it."""
        await self._free_lane_checkout(branch_name)
        prefix = self.config.branch_prefix
        rc, _, err = await _run(
            ['git', 'branch', '-m', f'{prefix}{branch_name}', f'{prefix}{parked_name}'],
            cwd=self.project_root,
        )
        if rc != 0:
            raise RuntimeError(
                f'park_prior_incarnation: git branch -m {prefix}{branch_name} '
                f'{prefix}{parked_name} failed (rc={rc}): {err}'
            )
        await self._carry_branch_records(f'{prefix}{branch_name}', f'{prefix}{parked_name}')

    async def _carry_branch_records(self, full_old: str, full_new: str) -> None:
        """Re-key *full_old*'s stack-base and rebase-drop records to *full_new*,
        its new name, so a branch re-cut under the old name starts with none."""
        await self._stack_ledger().move_branch(full_old, full_new)
        await RebaseDropLedger(self.project_root, _run).move_branch(full_old, full_new)

    async def _free_lane_checkout(self, branch_name: str) -> None:
        """Commit WIP on and detach the lane holding ``task/<branch_name>``.

        An unreadable checkout listing raises: it is not "no holder".
        """
        if self.warm_lane_pool is None:
            return
        checkouts = await self.lane_branch_checkouts()
        if checkouts is None:
            raise RuntimeError(
                f'park_prior_incarnation: cannot list lane checkouts, so whether '
                f'a lane holds task/{branch_name} is unprovable'
            )
        lane = checkouts.get(branch_name)
        if lane is not None and not await self.detach_lane_checkout(lane, branch_name):
            raise RuntimeError(
                f'park_prior_incarnation: could not detach {lane} from task/{branch_name}'
            )

    def _meta_roots_naming(self, task_id: str) -> list[Path]:
        """Every ``.task-meta`` root of *task_id*: a lane root named for it or
        whose metadata.json names it, and its task root
        (``TaskArtifacts.task_root_for``)."""
        meta_dir = self.worktree_base / TASK_META_DIRNAME
        try:
            roots = sorted(entry for entry in meta_dir.iterdir() if entry.is_dir())
        except FileNotFoundError:
            return []
        try:
            task_root = TaskArtifacts.task_root_for(self.worktree_base, task_id)
        except ValueError:
            task_root = None
        return [
            root for root in roots
            if root == task_root
            or root.name == task_id
            or TaskArtifacts.read_lane_task_id(root) == task_id
        ]

    def _park_meta_roots(self, task_id: str, parked_name: str) -> list[str]:
        """Move every root belonging to *task_id* under the quarantine base.

        Never deletes: a failed move raises.
        """
        moved: list[str] = []
        for root in self._meta_roots_naming(task_id):
            name = parked_name if root.name == task_id else f'{parked_name}.{root.name}'
            dest = TaskArtifacts.meta_root_for(self.quarantine_base, name)
            if dest.exists():
                raise FileExistsError(f'park_prior_incarnation: {dest} already exists')
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root), str(dest))
            moved.append(str(dest))
        return moved

    async def prior_incarnation_evidence(self, branch_name: str) -> tuple[str, ...]:
        """One readable item per surviving trace of ``task/<branch_name>``."""
        full_branch = f'{self.config.branch_prefix}{branch_name}'
        evidence: list[str] = []
        tip = await self.resolve_branch_sha(full_branch)
        if tip is not None:
            evidence.append(f'branch {full_branch} exists at {tip[:12]}')
        cold = self.worktree_base / branch_name
        if await self._is_registered_worktree(cold):
            evidence.append(f'registered worktree {cold}')
        pool = self.warm_lane_pool
        lane = pool.assignment_for(branch_name) if pool is not None else None
        if lane is not None:
            evidence.append(f'lane {lane} is assigned to {branch_name}')
        evidence.extend(
            f'.task-meta root {root} belongs to task {branch_name}'
            for root in self._meta_roots_naming(branch_name)
        )
        return tuple(evidence)

    async def _refuse_prior_incarnation(
        self, branch_name: str, ruling: RecutRuling | None,
    ) -> None:
        """Raise :class:`RecutRulingViolation` while *ruling* is pending and a
        prior incarnation survives. Only asserts: the harness gate executes."""
        if ruling is None:
            return
        evidence = await self.prior_incarnation_evidence(branch_name)
        if evidence:
            raise RecutRulingViolation(ruling, evidence)

    async def _prune_registrations(self, context: str) -> None:
        """Best-effort ``git worktree prune`` — clears stale admin entries.

        Single chokepoint for every raw ``['git', 'worktree', 'prune']``
        call site in this module (gitops-chokepoints PRD, task α). Clears
        the ``.git/worktrees`` administrative records left behind by
        worktrees removed off-band (manual ``rm -rf``, quarantine, reap).
        Never raises.

        Args:
            context: Short identifier for the calling sweep (e.g.
                ``'prune_worktrees'``, ``'create_worktree-leftover'``),
                threaded into every log line so operators can attribute
                which caller asked for the prune.

        **Pool-storage guard (task 2099, self-heal task 2315)**: routes
        through :meth:`_reconcile_pool_storage_before_sweep`, which refuses
        to run when a pool is configured (:meth:`pool_in_use`) but
        :meth:`pool_storage_present` is False AND that absence is not
        provably a first-seed bootstrap.  An unmounted mountpoint dir makes
        every mount-resident worktree APPEAR removed off-band, so an
        unguarded prune would wipe every registered lane + ``_merge-verify``
        admin entry the instant the mount comes back — exactly the Jul-3
        incident this guards against.  Skipped entirely when no pool is in
        use: ``pool_storage_present()`` is permanently False on a pool-less
        host (its only writer never runs without a pool), so that alone
        must never disable ``git worktree prune`` on every default host.

        **Pre-first-seed bootstrap / self-heal (task 2099 + 2315)**: a
        freshly-provisioned pool-configured host that has created
        ``worktree_base`` (e.g. pool warmup ``mkdir``) but has not yet run a
        successful seed — or a previously-healthy host that simply lost its
        ``.pool-root`` sentinel — also has no sentinel, indistinguishable
        from an unmounted mount by the sentinel alone.  When
        :meth:`_pool_storage_bootstrap_ok` confirms this is the benign case
        (the CoW seed base already resolves under ``worktree_base``), the
        shared helper RECREATES the sentinel and the prune PROCEEDS
        normally (task 2315: previously this only skipped without
        recreating the sentinel, a chicken-and-egg that suppressed
        self-heal forever); the escalation callback is suppressed either
        way so a legitimate cold start/self-heal does not file operator
        noise.

        **Escalation debounce**: the refusal branch (routed through
        :meth:`_reconcile_pool_storage_before_sweep`) calls
        :meth:`_note_pool_storage_absent` unconditionally on every TRUE
        refusal — see that method's docstring for why repeated calls from
        hot sweep sites (e.g. ``create_worktree``, ``reap_interactive_worktrees``)
        do not multiply operator-visible escalations.

        **Locked entries (task 4828)**: prune skips a locked entry forever,
        so :func:`~orchestrator.worktree_admin_entries.unlock_dangling_locked_entries`
        first unlocks those whose ``worktree_base`` tree is gone. It runs
        inside the pool-storage gate above, because an unmounted
        ``worktree_base`` makes every lane look gone.
        """
        if not self._reconcile_pool_storage_before_sweep(context):
            return
        unlock_dangling_locked_entries(
            self.project_root / '.git', self.worktree_base, context,
        )
        try:
            rc, _, err = await _run(
                ['git', 'worktree', 'prune'], cwd=self.project_root,
            )
            if rc != 0:
                logger.warning('%s: git worktree prune failed: %s', context, err)
        except Exception as e:
            logger.warning('%s: git worktree prune raised: %s', context, e)

    async def prune_worktrees(self, context: str = 'prune_worktrees') -> None:
        """Best-effort ``git worktree prune`` — thin public delegate.

        See :meth:`_prune_registrations` for the full guard/skip/escalate
        semantics. Kept as a separate public method so existing harness
        callers (:meth:`orchestrator.harness.Harness`, the orphan reaper)
        are unaffected.
        """
        await self._prune_registrations(context=context)
