"""The lexical grammar for recon-authored prose: count snapshots, temporal, batch-plan
and proposed-resolution framing, the task-reference grammar, clause boundaries, and the
status-claim detectors built on them.

It imports only the standard library and ``shared.task_statuses``.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from shared.task_statuses import ACTIVE as ACTIVE_TASK_STATUSES

# --------------------------------------------------------------------------- #
# Count-snapshot detection
# --------------------------------------------------------------------------- #

# Matches lines containing >=2 occurrences of `\d+ <status>` on a single line,
# separated by at least one ',' or '/' delimiter.
# Non-DOTALL so the two tokens cannot span a newline.
# The delimiter requirement distinguishes count-snapshot lines (e.g. '1505 done / 148 cancelled',
# '3355 done, 290 cancelled') from incidental two-token sentences that lack delimiters
# (e.g. '2 review comments and 3 pending follow-ups').
COUNT_SNAPSHOT_RE: re.Pattern[str] = re.compile(
    r'\b\d+\s+(?:done|cancell?ed|pending|in[-_ ]?progress|blocked|deferred|review|total|merge[-_ ]?deferred)\b'
    r'[^,/\n]*[,/][^,/\n]*'
    r'\b\d+\s+(?:done|cancell?ed|pending|in[-_ ]?progress|blocked|deferred|review|total|merge[-_ ]?deferred)\b',
    re.IGNORECASE,
)


def is_count_snapshot(text: str) -> bool:
    """Return True when text contains a count-snapshot pattern (>=2 digit+status tokens)."""
    return bool(COUNT_SNAPSHOT_RE.search(text))


def strip_snapshot_lines(text: str) -> tuple[str, int]:
    """Remove count-snapshot lines from text.

    Splits on newline, drops lines where is_count_snapshot is True, rejoins,
    and returns (filtered_text, num_dropped).
    """
    lines = text.split('\n')
    kept = [line for line in lines if not is_count_snapshot(line)]
    dropped = len(lines) - len(kept)
    return '\n'.join(kept), dropped


# --------------------------------------------------------------------------- #
# Mixed temporal-framing detection (task 1950)
# --------------------------------------------------------------------------- #

# Recon-stage temporal_facts writes must describe resulting state only. A
# single write that mixes PRIOR/superseded-state framing ("was X", "previously
# used Y") with RESULTING/current-state framing ("now overlays Z") causes
# Graphiti's extraction pipeline to atomize the content into multiple
# co-current edges — one for the stale fragment, one for the accurate
# fragment — which are then self-contradictory (incident: episode 8e2cec60,
# edges 8fb94dc2 stale + 5d080132 accurate).
#
# Detection is deterministic lexical matching (word-boundary alternation over
# a fixed marker list), mirroring is_count_snapshot above and
# detect_task_dump_contamination below rather than semantic/LLM
# classification: no fragile thresholds, fully unit-testable. This may
# occasionally false-positive on prose that combines both marker classes
# without describing an actual state transition; the impact is bounded — a
# rejected recon write is simply rephrased and retried, the same tolerance
# documented for the sibling detectors in this module.
#
# Requiring BOTH marker classes to co-occur keeps well-formed resulting-
# state-only writes (no prior marker) and single-marker facts (only 'now' or
# only 'was', with no paired transition) passing — i.e. the detector fails
# open on under-firing by design.
PRIOR_STATE_RE: re.Pattern[str] = re.compile(
    r'\b(?:was|were|previously|formerly|originally|used to|no longer|had been|'
    r'prior to|deprecated|stale)\b',
    re.IGNORECASE,
)

RESULTING_STATE_RE: re.Pattern[str] = re.compile(
    r'\b(?:now|currently|after the fix|updated to|changed to|switched to|'
    r'migrated to|resulting)\b',
    re.IGNORECASE,
)


def is_mixed_temporal_framing(text: str) -> bool:
    """Return True when text co-mentions a PRIOR/superseded-state marker AND a
    RESULTING/current-state marker — the "was X, now Y" transition-prose shape
    that causes Graphiti extraction to emit self-contradictory co-current edges.
    """
    return bool(PRIOR_STATE_RE.search(text)) and bool(RESULTING_STATE_RE.search(text))


# --------------------------------------------------------------------------- #
# Batch-plan framing detection (task 2022)
# --------------------------------------------------------------------------- #
#
# A batch-queue / decompose-and-queue plan episode (e.g. "Merge-queue
# modularization and invariant-enforcement batch were queued together as df
# 1985-2002", incident episode 128442e1) describes multiple tasks as queued
# together as a unit. When such an episode is ingested via add_episode
# without temporal_context='planning', Graphiti extracts its many completion
# edges as ordinary factual edges — polluting default search even though most
# of the batch is still undone. This detector is the ingest-time signal used
# to auto-upgrade temporal_context to 'planning' for exactly this shape.
#
# Detection is deterministic lexical matching (word-boundary alternation over
# a fixed marker list plus a numeric range/enumeration check), mirroring
# is_count_snapshot and is_mixed_temporal_framing above rather than
# semantic/LLM classification: no fragile thresholds, fully unit-testable.
# This may occasionally false-positive on prose that combines a batch/queue
# marker with an unrelated multi-task enumeration; the impact is bounded — a
# mis-tagged episode is merely hidden from default search (recoverable via
# include_planned=True, and promoted to factual once a related task is marked
# done), the same tolerance documented for the sibling detectors in this
# module.
#
# Requiring BOTH marker classes to co-occur keeps ordinary single-task facts
# (no enumeration) and prose that merely contains a number range (no batch/
# queue marker) passing — i.e. the detector fails open on under-firing by
# design, matching the sibling detectors' philosophy.
BATCH_PLAN_ACTION_RE: re.Pattern[str] = re.compile(
    r'\b(?:queued|queue|queueing|decomposed|decompose|batch|batched)\b',
    re.IGNORECASE,
)

# Two-number range like '1985-2002' or '1985 to 2002'. Requires each side to
# have >=2 digits so short incidental numbers (e.g. '1-2 days') don't count.
TASK_ID_RANGE_RE: re.Pattern[str] = re.compile(
    r'\b\d{2,}\s*(?:[-–—]|\bto\b)\s*\d{2,}\b',
    re.IGNORECASE,
)

# Individual multi-digit id tokens, used to detect an enumeration of >=3
# distinct task-id-shaped numbers (e.g. 'tasks 1985, 1986, 1987').
TASK_ID_TOKEN_RE: re.Pattern[str] = re.compile(r'\b\d{2,}\b')


def is_batch_plan_framing(text: str) -> bool:
    """Return True when text co-mentions a batch-queue/decompose marker AND a
    multi-task enumeration — a task-id range like '1985-2002' OR an
    enumeration of >=3 task-id tokens — the batch-queue / decompose-and-queue
    plan-episode shape that must be auto-tagged temporal_context='planning'
    at ingest (see is_batch_plan_framing module docstring above).
    """
    if not BATCH_PLAN_ACTION_RE.search(text):
        return False
    if TASK_ID_RANGE_RE.search(text):
        return True
    return len(TASK_ID_TOKEN_RE.findall(text)) >= 3


# Degenerate-input guard for extract_batch_plan_task_ids: a mis-detected or
# malformed range (e.g. '10000000-99999999') would otherwise materialize a
# multi-million-element set on the reconciliation promotion hot path (task
# 2033). Real task-id batches span tens of ids, so this cap is comfortably
# above any legitimate batch; a range wider than the cap contributes only its
# two endpoints instead of the full inclusive span.
_MAX_BATCH_RANGE_SPAN = 1000


def extract_batch_plan_task_ids(text: str) -> set[int]:
    """Extract the concrete set of enumerated task ids from batch-plan text.

    Reuses the same TASK_ID_RANGE_RE / TASK_ID_TOKEN_RE regexes that
    is_batch_plan_framing uses to detect the batch-plan shape, so extraction
    and detection stay in lockstep. Intended to be called only after
    is_batch_plan_framing(text) has already returned True for the same text
    (task 2033's promotion-time gate: a batch-plan episode is withheld from
    promotion while any id in this set is still active).

    For each task-id range match (e.g. '1985-2002' or '1985 to 2002'), the
    two endpoints are expanded to the full inclusive set of ids — UNLESS the
    span exceeds _MAX_BATCH_RANGE_SPAN, in which case only the two endpoints
    are added (see _MAX_BATCH_RANGE_SPAN docstring above). Every standalone
    multi-digit token in the text (including ones inside a matched range) is
    also added. Returns the union of both passes.

    Pure: no I/O, no side effects.
    """
    ids: set[int] = set()

    for match in TASK_ID_RANGE_RE.finditer(text):
        lo_str, hi_str = TASK_ID_TOKEN_RE.findall(match.group(0))[:2]
        lo, hi = int(lo_str), int(hi_str)
        if lo > hi:
            lo, hi = hi, lo
        if hi - lo <= _MAX_BATCH_RANGE_SPAN:
            ids.update(range(lo, hi + 1))
        else:
            ids.update({lo, hi})

    for token in TASK_ID_TOKEN_RE.findall(text):
        ids.add(int(token))

    return ids


# --------------------------------------------------------------------------- #
# Conflicting task-status framing detection (task 2276)
# --------------------------------------------------------------------------- #
#
# Reify Stage-2 finding 40aec136 found a single source episode (valid_at
# 2026-06-28T21:23:41Z) that produced TWO co-current edges on reify's
# 'orchestrator' entity naming the SAME task_id 4802: a stale non-terminal
# fragment (edge e1fb68cc, "...still-pending Task 4802 stale.") and an
# accurate terminal fragment (edge 10ceb4b9, "Task 4802 had already landed as
# merge commit eb7f5d6437."). Before/after narration in ONE write is atomized
# by Graphiti extraction into two self-contradictory edges, and nothing
# reconciles them at write time.
#
# This is distinct from is_mixed_temporal_framing (task 1950) above: that
# detector checks whole-text co-occurrence of two generic prose-transition
# markers with NO task_id anchoring, so it cannot distinguish a same-task
# contradiction from the extremely common, legitimate shape of two DIFFERENT
# tasks with different statuses ("Task 100 is done. Task 200 is still
# pending."). Anchoring on the SAME explicit task reference ('task N'/'df
# N'/'#N'/'task/N', not bare digits — avoids false ids from dates/commit
# hashes/ports)
# appearing with both a non-terminal and a terminal marker is what makes this
# detector precise enough to safely reject rather than merely warn.
#
# Detection is deterministic lexical matching (word-boundary alternation over
# fixed marker lists, clause-scoped), mirroring is_count_snapshot and
# is_mixed_temporal_framing above rather than semantic/LLM classification: no
# fragile thresholds, fully unit-testable. This may occasionally false-positive
# on prose that coincidentally pairs both marker classes with the same id
# without an actual contradiction; the impact is bounded — a rejected recon
# write is simply rephrased and retried, the same tolerance documented for the
# sibling detectors in this module.
#
# NOTE (amendment, reviewer_comprehensive precision finding): a few candidate
# markers are generic enough on their own to co-occur with a task id and the
# OTHER marker class in the same clause without describing that task's status
# at all, e.g. "Task 4802 landed and the tests still pass." (bare 'still' has
# nothing to do with task 4802's status). 'still' and 'actively' are tightened
# below to require a following status-bearing word so they only fire on actual
# status phrases ("still pending", "actively being worked"). Bare
# 'closed'/'resolved'/'finished' are dropped from TERMINAL_OUTCOME_RE entirely
# rather than tightened — they describe non-task things just as often (an
# office closed, a disagreement resolved, a meeting finished) and there is no
# cheap phrase-level qualifier that reliably disambiguates; the resulting
# recall loss is acceptable under the fail-open-on-under-firing philosophy
# documented above.
#
# REFERENCE GRAMMAR (task 3403). The separator between the anchor and the digits
# is '\s*[#/]?\s*', so the grammar admits 'task 94', 'df 94', '#94', 'task #94',
# 'task # 94' AND the slash form 'task/94' — the orchestrator's own branch-name
# convention, the spelling that appears in every merge commit subject ('Merge
# task/3698 into main') and throughout recon prose about branches and worktrees.
# Until the slash was admitted that entire spelling was invisible to every
# consumer of this regex; it was the second half of the task-3403 defect (probe
# memory 80d3f4c9-c334-490e-ab14-443b8aebb5c1). Prior art for the same reference
# form, with the same anchoring discipline, is audit_found_on_main_provenance.py.
#
# '[#/]' is deliberately a CHARACTER CLASS, not a second alternation arm with a
# group of its own: TASK_REF_RE.groups must stay 1. Both detectors below call
# int(m) over TASK_REF_RE.findall(clause) — a second group makes findall return
# tuples, and that raises — and stale_priority_override_edge_sweep reads
# .group(1).
#
# The anchors stay '\btask\b' / '\bdf\b' — NOT 'task\w*', and the '/' is not
# folded into the anchor. That is what keeps 'get_task', 'task_knowledge_sync'
# and the PLURAL path segment in '.worktrees/tasks/94/plan.json' from reading as
# references; audit_duplicate_memories' untasked-snapshot accounting depends on
# it. The trailing '\b' on the digit group is what stops 'task/339' being read
# out of 'task/3399'.
#
# The bare '#' arm refuses a '#' preceded by a foreign-number cue word ('PR
# #4521', 'issue #123', 'MR #7') and a '#' attached to a word or path
# ('PR#4521', 'owner/repo#12', 'dark_factory#2748'), task 4853. A PR, issue or
# GitHub number is never a task id, and 'project#N' belongs to consumers that
# know the project registry. Python lookbehinds must be fixed-width, so one is
# generated per cue in _FOREIGN_NUMBER_CUES and per cue-to-'#' gap in
# _FOREIGN_CUE_GAPS ('PR #1', 'PR  #1', 'issue:#1', 'issue: #1'); the leading
# (?=#) keeps them from running at positions that hold no '#'. Residuals: a
# wider gap ('PR   #1', 'PRs:  #1', 'PR (#1)'), and in a coordinated list ('PRs
# #1 and #2') only the first number is excluded.
_FOREIGN_NUMBER_CUES: tuple[str, ...] = (
    'pr', 'prs', 'pull', 'request', 'issue', 'issues', 'gh', 'mr',
)
_FOREIGN_CUE_GAPS: tuple[str, ...] = (r'\s', r'\s\s', ':', r':\s')
TASK_REF_RE: re.Pattern[str] = re.compile(
    r'(?:\btask\b|\bdf\b|(?=#)(?<![\w/])'
    + ''.join(
        rf'(?<!\b{cue}{gap})'
        for cue in _FOREIGN_NUMBER_CUES
        for gap in _FOREIGN_CUE_GAPS
    )
    + r'#)\s*[#/]?\s*(\d+)\b',
    re.IGNORECASE,
)

NON_TERMINAL_STATUS_RE: re.Pattern[str] = re.compile(
    r'\b(?:pending|in[-\s]progress|'
    r'still\s+(?:pending|open|outstanding|unresolved|active|ongoing)|'
    r'actively\s+(?:being\s+worked|working|in[-\s]progress)|'
    r'(?:still|remains?|left)\s+outstanding|'
    r'being\s+worked|awaiting|not\s+yet|unmerged|wip)\b',
    re.IGNORECASE,
)

# Out-of-module importer: reconciliation/stale_gate_citation_guard.py
# (retrospective cue after a gate-citation id list).
TERMINAL_OUTCOME_RE: re.Pattern[str] = re.compile(
    r'\b(?:merged|landed|merge\s+commit|done|cancell?ed|completed|shipped)\b',
    re.IGNORECASE,
)

# Negation guard: a negated terminal outcome ("not yet merged", "hasn't landed")
# is a consistent NON-terminal statement, not a contradiction. Spans matching
# this are stripped from a clause before running TERMINAL_OUTCOME_RE against it,
# so a task described only as "not yet merged" isn't mis-tagged terminal.
# The second alternative is a terminal verb whose object is 'nothing' ("has
# landed nothing"), the same denial with the negation after the verb.
NEGATED_TERMINAL_RE: re.Pattern[str] = re.compile(
    r"\b(?:not|never|hasn't|has\s+not|yet\s+to\s+be)\s+(?:yet\s+|been\s+)*"
    r'(?:merged|landed|done|cancell?ed|completed|shipped)\b'
    r'|\b(?:merged|landed|done|cancell?ed|completed|shipped)\s+nothing\b',
    re.IGNORECASE,
)

# Sentence-ish clause boundary: ';', newline, '!', '?', and a '.' that is NOT
# followed by a word character.
#
# The dot's guard was added by task 3403. The original form was a bare
# character class, [.;\n!?], so EVERY dot ended a clause — including the dots
# inside the technical tokens recon-authored prose is made of
# (dark-factory-orchestrator.yaml, .envrc, CLAUDE.md:95, v1.2.3, 1.5s, dotted
# Python identifiers like task_filter.TASK_REF_RE). Each such token shattered
# the sentence containing it, and when the shatter fell BETWEEN a task
# reference and the status marker in that same sentence, the clause-scoped
# association below returned the EMPTY SET: both detectors were silently inert
# on exactly the corpus they were written for (probe memory
# 80d3f4c9-c334-490e-ab14-443b8aebb5c1).
#
# The guard is RIGHT-SIDE ONLY, deliberately. A left-side lookbehind
# ((?<!\w)\.) or a whitespace-on-both-sides rule would also stop splitting
# 'done. Task', and that split is the precision guarantee separating these
# detectors from is_mixed_temporal_framing — it is what keeps 'Task 100 is
# done. Task 200 is still pending.' from firing. No capture group, either:
# re.split on a capturing pattern interleaves the separators into the clause
# list, and the loops below would then read bare '.'/';' fragments as clauses.
#
# Three residuals, accepted:
#   (i)   Clauses are now longer, so the clause-granularity caveat documented at
#         the PRESENT_TENSE_COMPLETION_RE block below (a clause naming several
#         ids tags ALL of them) fires more often — one sentence coordinating two
#         tasks with different statuses now tags both. This moves these two
#         detectors off the module's fail-open-on-under-firing default toward
#         over-firing. Pinned by
#         TestConflictingTaskStatusFraming.test_widened_clause_tags_both_coordinated_ids
#         so the trade-off stays visible.
#
#         What bounds that over-fire is the CONSUMER SET, not any property of
#         the detectors — this constant is for ALLOWLISTED consumers only. Its
#         in-module consumers are:
#           - find_conflicting_task_status_ids       -> server/tools.py,
#             conflicting_task_status_framing_write_blocked
#           - find_present_tense_completion_claim_task_ids -> server/tools.py,
#             premature_completion_claim_write_blocked
#         Both are early-return SOFT-BLOCK write gates: a hit costs the author
#         a rephrase-and-retry. No exception, no write, no data corruption.
#
#         A consumer on a destructive or corpus-tagging path may import this
#         only when its attribution does not scale with clause length;
#         otherwise it takes STRICT_CLAUSE_BOUNDARY_RE below — the original
#         alphabet, exported once so the divergence needs neither a second copy
#         of the pattern nor a second copy of the argument.
#         services/completion_claim_gate qualifies: it binds each completion
#         marker to its one nearest ref (task 4853), so a longer clause adds
#         candidate refs without adding claims. (The task 3403 review had found
#         it importing this constant with clause-wide attribution, which made
#         the bounded-blast-radius claim false.) Every out-of-module importer
#         must show its fail-safe direction, and is held to the AST allowlist
#         in TestClauseSplitRe.test_clause_split_re_has_no_out_of_module_consumers.
#   (ii)  'e.g.' / 'i.e.' still split at their SECOND dot (the right-side-only
#         rule). Harmless — that is a genuine phrase boundary, not a break
#         between a ref and its status.
#   (iii) A missing-space sentence boundary ('done.Task') no longer splits;
#         rare in LLM prose, and the direction is the same over-firing as (i).
WIDE_CLAUSE_BOUNDARY_RE: re.Pattern[str] = re.compile(r'\.(?!\w)|[;\n!?]')

# The ORIGINAL, pre-task-3403 clause alphabet: the fail-safe-STRICT variant,
# for the consumers that must NOT track WIDE_CLAUSE_BOUNDARY_RE's widening.
# This is the canonical home of that divergence rationale — importers
# carry a one-line pointer here plus their own path-specific consequence, and
# nothing else. (Hoisted here by the task 3403 review, which found the same
# ~20-line argument written out twice, next to two byte-identical copies of
# this pattern: free to drift apart, and needing every future fix applied
# twice.)
#
# WHY A SECOND CONSTANT RATHER THAN JUST WIDE_CLAUSE_BOUNDARY_RE:
#
#   WIDE_CLAUSE_BOUNDARY_RE (above) scopes a task-ref-to-status association
#   read by find_conflicting_task_status_ids /
#   find_present_tense_completion_claim_task_ids, both of which feed early-return SOFT-BLOCK write gates in
#   server/tools.py. A LONGER clause there costs the author a
#   rephrase-and-retry and nothing else, so trading a little precision for the
#   recall win of not shattering dotted technical tokens is the right trade.
#
#   A consumer on a DESTRUCTIVE or DURABLE-TAGGING path inverts that
#   arithmetic: a longer clause absorbs more incidental material into a
#   decision that does NOT self-heal on the next cycle — a retired Graphiti
#   edge, an episode permanently tagged as contradicted, an operator
#   escalation already sitting in the human queue. For those the original
#   narrow alphabet is the fail-safe choice, even though it re-imports the
#   dotted-token shatter as an accepted recall loss.
#
# Two consumers meet that test today; each states its own consequence at its
# point of use rather than repeating the argument above:
#   - reconciliation/status_snapshot_extraction.py::_list_segment — closes a
#     segment from which BARE DIGITS are harvested as task ids, ending in
#     memory_service.update_edge(invalid_at=...)
#   - middleware/dependency_direction_check.extract_dependency_assertions —
#     scopes a dependency-direction assertion that can end in a retired edge
#
# A THIRD importer must first show the same fail-safe direction. Wanting the
# WIDENING instead means joining WIDE_CLAUSE_BOUNDARY_RE's allowlist (residual
# (i) above) — that is a design conversation, not an import.
STRICT_CLAUSE_BOUNDARY_RE: re.Pattern[str] = re.compile(r'[.;\n!?]')


def find_conflicting_task_status_ids(text: str) -> set[int]:
    """Return task ids that are framed as BOTH non-terminal and terminal in `text`.

    Splits text into clauses on sentence terminators — ';', newline, '!', '?',
    and a '.' NOT followed by a word character, so dotted technical tokens
    ('config.yaml', 'CLAUDE.md:95', 'v1.2.3') do not shatter a sentence
    (task 3403). Within each
    clause, extracts explicit task references via TASK_REF_RE ('task N'/'df
    N'/'#N'/'task/N', not bare digits) and tags each referenced id as
    non-terminal when
    the clause matches NON_TERMINAL_STATUS_RE and/or terminal when a
    negation-stripped copy of the clause matches TERMINAL_OUTCOME_RE. Returns
    the set of ids tagged both ways across the whole text (not necessarily in
    the same clause — the incident shape spans two sentences).

    Pure: no I/O, no side effects.
    """
    non_terminal_ids: set[int] = set()
    terminal_ids: set[int] = set()

    for clause in WIDE_CLAUSE_BOUNDARY_RE.split(text):
        if not clause:
            continue
        ids_in_clause = {int(m) for m in TASK_REF_RE.findall(clause)}
        if not ids_in_clause:
            continue

        if NON_TERMINAL_STATUS_RE.search(clause):
            non_terminal_ids.update(ids_in_clause)

        de_negated_clause = NEGATED_TERMINAL_RE.sub('', clause)
        if TERMINAL_OUTCOME_RE.search(de_negated_clause):
            terminal_ids.update(ids_in_clause)

    return non_terminal_ids & terminal_ids


def is_conflicting_task_status_framing(text: str) -> bool:
    """Return True when `text` frames the same task_id as both non-terminal and
    terminal — see find_conflicting_task_status_ids for the full algorithm.
    """
    return bool(find_conflicting_task_status_ids(text))


# --------------------------------------------------------------------------- #
# Live task-status current-fact framing detection (task 2628)
# --------------------------------------------------------------------------- #
#
# Stage-1 reify finding 82c8a42a flagged a recurring anti-pattern: recon-stage
# writes (decisions_and_rationale / observations_and_summaries, and their
# entities_and_relations / temporal_facts siblings) frame a point-in-time
# snapshot of LIVE task-table fields (status=, claimant_run_id=, heartbeat_at=,
# pid=) — or a clear paraphrase ("is actively driven by", "confirmed
# LIVE/in-progress") — as a STANDING/current fact rather than a timestamped
# point-in-time check. These go stale within hours (2026-07-14 instances:
# task 5207 / Graphiti episode 2df7dda7, edges 3b56747d + 124a6d36 since
# invalidated; task 5208 / mem0 memory bc2126d4-bf07-47aa-9ea0-f8a3bf706222).
# This repeats an already-established memory-only norm ("never record
# task/PRD/deployment STATUS in memories") that a prompt-only reminder failed
# to hold durably — this detector is the code-enforced backstop.
#
# Detection is deterministic lexical matching (word-boundary alternation over
# fixed marker lists), mirroring is_count_snapshot, is_mixed_temporal_framing,
# and find_conflicting_task_status_ids above rather than semantic/LLM
# classification: no fragile thresholds, fully unit-testable. This may
# occasionally false-positive on prose that coincidentally uses one of the
# paraphrase markers without describing task liveness at all; the impact is
# bounded — a rejected recon write is simply rephrased and retried, the same
# tolerance documented for the sibling detectors in this module.
#
# The task's own prescribed durable form ("a liveness/status check was
# performed at <timestamp> and reported <value>") necessarily still mentions
# the live field/value, so a naive field-token match would wrongly block the
# correct form. POINT_IN_TIME_CHECK_RE is the exemption: it recognizes the
# timestamped point-in-time-check framing — a "liveness/status/live check"
# noun phrase co-occurring anywhere in the text with a check
# verb/"as of" (order-independent, via lookahead), or a check verb or "as
# of" immediately followed by a digit (a date/timestamp token, e.g.
# "at 2026-07-14..." or "as of 2026-07-14..."). The digit lookahead is
# required on these two bare/standalone alternatives so a vague "as of the
# latest run" or "checked at some point" cannot exempt genuine current-fact
# framing merely by containing the words "as of" / "<verb> at" with no
# actual timestamp attached — that would make the guard trivially
# bypassable. Requiring LIVE_TASK_STATUS_RE to match AND
# POINT_IN_TIME_CHECK_RE to NOT match
# mirrors is_mixed_temporal_framing's two-marker requirement and
# find_conflicting_task_status_ids's NEGATED_TERMINAL_RE exemption — and the
# exemption is intentionally generous (a broad exemption only widens
# under-firing of the outer gate, the accepted failure mode documented above;
# a narrow exemption would instead over-fire and block the very durable form
# the task prescribes).
LIVE_TASK_STATUS_RE: re.Pattern[str] = re.compile(
    r'\b(?:status|claimant_run_id|heartbeat_at|pid)\s*=|'
    r'\bactively\s+driven\s+by\b|'
    r'\bconfirmed\s+(?:live|in[-\s]?progress)\b|'
    r'\bcurrently\s+(?:live|in[-\s]?progress|claimed|running)\b',
    re.IGNORECASE,
)

POINT_IN_TIME_CHECK_RE: re.Pattern[str] = re.compile(
    r'(?=.*\b(?:liveness|status|live)\s+check\b)'
    r'(?=.*\b(?:performed|ran|checked|verified|observed|reported|recorded|sampled|as\s+of)\b)|'
    r'\b(?:performed|checked|verified|observed|reported|recorded|sampled)\s+at\s+(?=\d)|'
    r'\bas\s+of\s+(?=\d)',
    re.IGNORECASE | re.DOTALL,
)


def frames_live_task_status_as_current_fact(text: str) -> bool:
    """Return True when `text` frames a LIVE task-table field/value (status=,
    claimant_run_id=, heartbeat_at=, pid=, or a paraphrase like "actively
    driven by" / "confirmed LIVE") as a standing/current fact rather than a
    timestamped point-in-time check.

    Fails open on under-firing: only fires on a clear live-status marker with
    no point-in-time-check exemption present — see module comment above.
    """
    return bool(LIVE_TASK_STATUS_RE.search(text)) and not POINT_IN_TIME_CHECK_RE.search(text)


# --------------------------------------------------------------------------- #
# Present-tense completion-claim detection (task 2824)
# --------------------------------------------------------------------------- #
#
# Closes the gap left by the live-status detector (task 2628) above and the
# Stage-2 self-check (task 2624): those lint live-status *fields* and Stage-2's
# own *task* writes respectively, but neither cross-checks a present/past-tense
# *completion-claim phrasing* ("task N has landed", "df N is done", "task N now
# enforces X") against the named task's LIVE status. A recon-stage write that
# frames a specific task as COMPLETE while that task is still non-terminal
# (pending/in-progress/...) records a claim that is false at write time and
# goes stale immediately.
#
# find_present_tense_completion_claim_task_ids is the cheap, pure, textual
# first half: it extracts the task ids a clause frames as complete. The live
# cross-check is layered on top by nonterminal_completion_claim_task_ids below
# (which takes an injected status probe), so the expensive status read only
# runs on the rare write that actually contains a completion claim.
#
# Detection mirrors find_conflicting_task_status_ids exactly: clause-split on
# WIDE_CLAUSE_BOUNDARY_RE, extract explicit task refs per clause via TASK_REF_RE
# ('task N'/'df N'/'#N'/'task/N', NOT bare digits), and tag a clause's ids when
# PRESENT_TENSE_COMPLETION_RE matches a copy of the clause with the
# NEGATED_TERMINAL_RE and FUTURE_ASPIRATIONAL_RE spans stripped out. Requiring
# the explicit task-ref anchor is what lets copula-framed completion words
# ("task N is resolved", "task N has completed") match without firing on
# generic prose ("the meeting resolved nothing").
#
# Transitive-verb caveat (task 2824 review). The anchor alone does NOT
# disambiguate "task N resolved <object>" (a transitive verb whose object is
# the task-ref's sibling, not a completion of the task) from "task N is
# resolved". So the most commonly transitive-capable completion words —
# "resolved" and "completed" — are matched ONLY in copula form (the second arm
# of PRESENT_TENSE_COMPLETION_RE), never as bare verbs; a bare "task N resolved
# the ambiguity" therefore does not false-fire. The bare-verb arm keeps only
# words that read as a completion of the anchored task even without a copula
# ("task N landed/merged/shipped"). This trades a little under-firing (bare
# intransitive "task N resolved") for many fewer false positives, matching the
# module's fail-open-on-under-firing philosophy.
#
# Clause-granularity caveat (task 2824 review). When ONE clause names several
# task ids and still contains a completion phrase after the negated/aspirational
# spans are stripped, ALL of that clause's ids are tagged — the detector does
# not associate the completion phrase with the nearest ref. So "task A is done
# and task B will land" tags BOTH A and B (the aspirational "will land" for B is
# stripped, leaving "is done" to fire clause-wide). This over-broad tagging is
# inherited from find_conflicting_task_status_ids; because a hit only soft-
# blocks a recon-stage write with a rephrase hint (never corrupts data), the
# fail-toward-blocking direction is acceptable for the rare multi-task-in-one-
# clause completion write. Deterministic lexical matching, no thresholds, fully
# unit-testable; fails open on under-firing like every sibling detector.
PRESENT_TENSE_COMPLETION_RE: re.Pattern[str] = re.compile(
    r'\b(?:'
    # bare past-tense/participle completion words that read as a completion of
    # the anchored task even without a copula ("task N landed"). The most
    # commonly transitive-capable words ("resolved"/"completed") are deliberately
    # NOT here — they match only in copula form below, so "task N resolved <obj>"
    # does not false-fire (task 2824 review; see the module comment above).
    # The (?<!-) keeps a hyphenated compound ("a merge-landed fix") out.
    r'(?<!-)(?:landed|merged|shipped)|'
    # copula/auxiliary + (been/already/now/fully)* + completion word
    r'(?:is|are|was|were|has|have|had|been)\s+(?:been\s+|already\s+|now\s+|fully\s+)*'
    r'(?:done|complete|completed|resolved|merged|fixed|landed|shipped|closed)|'
    # "now <verb>s" — a task described as currently, actively enforcing behaviour
    r'now\s+(?:enforces|blocks|rejects|requires|prevents|guards|handles|'
    r'validates|checks|gates|catches|covers|supports)'
    r')\b',
    re.IGNORECASE,
)

# Future/aspirational framing exemption: a completion word governed by a
# forward-looking modal ("will land", "planned to resolve", "intended to
# enforce", "going to be merged") describes work that has NOT completed. The
# span deliberately extends THROUGH the governed completion verb so stripping
# it removes the completion evidence — mirroring how NEGATED_TERMINAL_RE
# swallows its own terminal verb. The intervening run is a bounded ({0,3})
# CLOSED filler vocabulary (not arbitrary \w+) so the modal->verb bridge can't
# run away and over-strip a genuine completion clause elsewhere in the text.
FUTURE_ASPIRATIONAL_RE: re.Pattern[str] = re.compile(
    r'\b(?:will|going\s+to|plans?\s+to|planned\s+to|intends?\s+to|intended\s+to|'
    r'aims?\s+to|meant\s+to|hopes?\s+to|expects?\s+to|scheduled\s+to|slated\s+to|'
    r'supposed\s+to|needs?\s+to|to\s+be|should|would|shall)\b'
    r'(?:\s+(?:be|been|get|soon|also|now|already|just|then|finally|'
    r'eventually|not|yet|still)){0,3}'
    r'\s+(?:land(?:ed|s|ing)?|merg(?:ed|es?|ing)|resolv(?:ed|es?|ing)|'
    r'complet(?:ed|es?|ing)|fix(?:ed|es|ing)?|ship(?:ped|s|ping)?|'
    r'enforc(?:ed|es?|ing)|done|close[ds]?|closing)\b',
    re.IGNORECASE,
)


def find_present_tense_completion_claim_task_ids(text: str) -> set[int]:
    """Return task ids that `text` frames as COMPLETE in present/past-completion
    tense while naming them via an explicit task reference in the same clause.

    Splits text into clauses on sentence terminators — ';', newline, '!', '?',
    and a '.' NOT followed by a word character, so dotted technical tokens
    ('config.yaml', 'CLAUDE.md:95', 'v1.2.3') do not shatter a sentence
    (task 3403). Within each
    clause, extracts explicit task references via TASK_REF_RE ('task N'/'df
    N'/'#N'/'task/N', not bare digits) and tags each referenced id as a
    completion claim
    when PRESENT_TENSE_COMPLETION_RE matches a copy of the clause with the
    NEGATED_TERMINAL_RE and FUTURE_ASPIRATIONAL_RE spans removed — so a negated
    ("has not yet landed") or aspirational ("will land", "planned to resolve")
    statement is NOT flagged. Returns the union across all clauses.

    Purely textual — no live-status lookup (that cross-check is layered on by
    nonterminal_completion_claim_task_ids). Pure: no I/O, no side effects.
    Fails open on under-firing, matching every sibling detector in this module.

    See the module comment above for two deliberate limitations: transitive-
    capable verbs ("resolved"/"completed") match only in copula form (so
    "task N resolved <object>" does not false-fire), and a single clause naming
    several ids tags ALL of them when any completion phrase survives stripping.
    """
    result: set[int] = set()

    for clause in WIDE_CLAUSE_BOUNDARY_RE.split(text):
        if not clause:
            continue
        ids_in_clause = {int(m) for m in TASK_REF_RE.findall(clause)}
        if not ids_in_clause:
            continue

        de_exempted = NEGATED_TERMINAL_RE.sub(' ', clause)
        de_exempted = FUTURE_ASPIRATIONAL_RE.sub(' ', de_exempted)
        if PRESENT_TENSE_COMPLETION_RE.search(de_exempted):
            result.update(ids_in_clause)

    return result


def nonterminal_completion_claim_task_ids(
    text: str,
    status_probe: Callable[[int], str | None],
) -> set[int]:
    """Return the task ids that `text` frames as complete (via
    find_present_tense_completion_claim_task_ids) whose LIVE status — resolved
    through the injected `status_probe` — is present AND non-terminal (not
    done/cancelled).

    The probe is the composition seam (mirroring
    recon_claim_verification_guard.verify_attributed_claims's injected probe): a
    Callable[[int], str | None] returning a task's current status, or None when
    it cannot be resolved. Fails OPEN — an id is blocked only when its probed
    status is an explicit live/active member of the closed vocabulary
    (`ACTIVE_TASK_STATUSES`). A probe returning None (unknown/absent) OR the
    literal 'unknown' sentinel (which a NULL/absent DB status maps to) is
    excluded, so an unresolvable status never blocks the write. Short-circuits:
    when the text carries no completion claim the probe is never called, keeping
    the common path a pure in-process regex with no live-status read.

    Pure and sync: no I/O of its own — every liveness lookup goes through the
    injected probe. This makes the acceptance criterion (in-progress rejected /
    done passes) unit-testable without the server harness.
    """
    named = find_present_tense_completion_claim_task_ids(text)
    if not named:
        return set()
    # Positive allowlist (task 2824 review): block only on a status that is
    # explicitly a live/active member of the closed vocabulary. Using
    # `in ACTIVE_TASK_STATUSES` rather than `not in TERMINAL_STATUSES` means an
    # id whose probe returns None (unknown/absent) OR the literal 'unknown'
    # sentinel (a NULL/absent DB status maps to it) falls through as
    # unresolvable and fails OPEN, instead of being mistaken for a non-terminal
    # (blocking) status.
    return {tid for tid in named if status_probe(tid) in ACTIVE_TASK_STATUSES}


# --------------------------------------------------------------------------- #
# Proposed/conditional resolution-option framing detection (task 2447)
# --------------------------------------------------------------------------- #
#
# A task description's "RESOLUTION OPTIONS (architect call — pick one, land
# as a RED/GREEN pair): (a) ..." section describes proposed/imperative fix
# prose, not verified current-state behavior. When such a description is
# ingested via add_episode without temporal_context='planning' (episode
# 7882dcdc, causation_id 3427792c-4ab5-4893-b52e-82bbbe576a1d, sourced from
# task 2444's description), Graphiti's extraction pipeline atomizes an
# unchosen proposed option into an unqualified present-tense edge (e.g.
# "entry.verify_task is awaited before the registry transition to FINALIZING
# occurs") that contradicts verified current code. This detector is the
# ingest-time signal used to auto-upgrade temporal_context to 'planning' for
# exactly this shape (sibling to is_batch_plan_framing above, task 2022).
#
# Detection is deterministic lexical matching (word-boundary alternation over
# a fixed set of STRUCTURALLY SPECIFIC, multi-word anchor phrases), mirroring
# is_batch_plan_framing and the other detectors in this module rather than
# semantic/LLM classification: no fragile thresholds, fully unit-testable.
# This may occasionally false-positive on prose that coincidentally contains
# one of the anchor phrases without actually proposing a resolution; the
# impact is bounded — a mis-tagged episode is merely hidden from default
# search (recoverable via include_planned=True), the same tolerance
# documented for the sibling detectors in this module.
#
# Deliberately does NOT fire on bare modal verbs (should/would/could/propose)
# in isolation — those are ubiquitous in legitimate current-state facts
# ("X should fire after the await" can describe verified behavior) and a
# bare-modal detector would massively over-fire, hiding large amounts of real
# fact. This mirrors task 2276's documented decision to drop generic markers
# ('closed'/'resolved') that "describe non-task things just as often." The
# real incident text matches on "resolution options" AND "architect call".
#
# NOTE (amendment, reviewer_comprehensive precision finding, task 2447): a
# bare "resolution options" was the weakest anchor here — add_episode applies
# this detector to ALL ingested content, not just task descriptions, so the
# unqualified substring would also auto-tag unrelated current-state prose
# like "We evaluated the display resolution options" or "the merge-conflict
# resolution options were reviewed" as planning. Every real task-description
# incident shape pairs "resolution options" with an "architect call" / "pick
# one" structural cue in the same text (see the incident text and fixtures
# below), so the bare substring is replaced with a whole-text lookahead
# conjunction requiring that co-occurrence (same technique POINT_IN_TIME_CHECK_RE
# above already uses) instead of firing on the substring alone. "architect
# call" and "pick one" remain load-bearing anchors and continue to fire on
# their own. As with every detector in this module, a residual false
# positive is bounded and recoverable via include_planned=True.
#
# The "architect call" anchor's apostrophe is a character class (['’])
# rather than a bare ASCII "'" so it matches both the straight apostrophe and
# the Unicode right single quote (U+2019) LLM-generated prose commonly emits
# for possessives ("architect's call" / "architect’s call").
PROPOSED_RESOLUTION_ANCHOR_RE: re.Pattern[str] = re.compile(
    r"(?=.*\bresolution\s+options?\b)(?=.*(?:\barchitect(?:['’]s)?\s+call\b|\bpick\s+one\b))|"
    r"architect(?:['’]s)?\s+call|"
    r'proposed\s+(?:fix|resolution|approach|change|option|design)|'
    r'candidate\s+(?:fix|resolution|approach)(?:es)?|'
    r'not[-\s]yet[-\s]implemented',
    re.IGNORECASE,
)


def is_proposed_resolution_framing(text: str) -> bool:
    """Return True when text frames a proposed/conditional resolution option
    (e.g. "RESOLUTION OPTIONS (architect call ...)", "Proposed fix: ...",
    "candidate fixes") rather than verified current-state fact — the
    ingest-time shape that must be auto-tagged temporal_context='planning'
    (see module comment above).
    """
    return bool(PROPOSED_RESOLUTION_ANCHOR_RE.search(text))
