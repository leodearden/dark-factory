"""Completion-claim verification gate for episode ingestion (task 3142).

Reify escalation ``esc-5603-1`` recorded the motivating incident: an agent
wrote an episode asserting that a fix "has been applied" for a task that was
still in-progress, and Graphiti's extraction pipeline fanned that single
sentence out into FIVE false edges asserting completed work. ``esc-3085-1``
extended the scope — the same failure shape occurs for *filing/dispatch*
claims ("re-filed ... as ticket ``tkt_...``") naming a ticket that does not
exist, and it occurs ACROSS projects (a reify-authored claim about a
dark_factory ticket).

This module is the code-level enforcement of the "Terminal-State Pre-Check
Discipline" that until now existed only as prompt text for reconciliation
agents (:mod:`fused_memory.reconciliation.prompts.stage1`) — prose an agent
can simply not follow. It is PRD leaf pi / contract C4 of
``docs/prds/memory-write-path-convergence.md``.

Shape
-----
Detection is DETERMINISTIC lexical matching (word-boundary alternation over
closed vocabularies), never fuzzy or LLM classification — same discipline as
every sibling detector in :mod:`fused_memory.reconciliation.recon_prose_grammar`,
whose regex vocabulary this module IMPORTS rather than re-derives. Re-deriving
the negation/aspirational strippers would leave a second, drifting copy of the
one thing that keeps "has not yet landed" and "will land" from false-firing.

A claim is only a claim when a completion marker is bound to its nearest
concrete NAMED REF (task id / commit sha / ``tkt_`` id) in the same clause,
and each marker binds to at most one ref. Bare "the fix was applied" yields
nothing: the task scopes detection to claims "that name a task or commit",
and requiring the ref is also the volume control — an unanchored detector
would tag a large fraction of ordinary agent narration, and a tag that fires
constantly stops being read.

A claim must also be ASSERTED (task 6677). A marker inside a quotation,
governed by a modal or a bare base-form 'be' (task 11770), inside a
conditional/interrogative, present-tense temporal or imperative scope, in
attributive position, or heading a describe verb's as-complement (task 12261),
is not a claim. Nor is
a bare participle after a temporal cue ('until merged') a claim about an earlier
ref (task 7811). A marker predicated of a ref that a contingency, necessity or
simulation head governs ('depends on task N having landed', 'needs task N merged
first', 'a mock of task N's edits merged') is not a claim either; nor is one after
the determiner 'no' or a catch-up 'merged up to' (task 6824), or a merge into a
pronoun ('merged into it', task 8600). See
tests/test_completion_claim_mood.py and
docs/completion-claim-mood-filter-2026-10/measurement.md.

Verification is split from detection behind INJECTED probes (mirroring
:func:`middleware.recon_claim_verification_guard.verify_attributed_claims`),
so the acceptance criterion is unit-testable with no Taskmaster, no ticket DB
and no git.

This module imports nothing from :mod:`fused_memory.server` — ``server/tools``
imports IT, and a cycle would be fatal.
"""

from __future__ import annotations

import functools
import logging
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from shared.project_id import fold_project_token
from shared.task_statuses import TERMINAL as TERMINAL_TASK_STATUSES

from fused_memory.middleware._folded_escalation import file_folded_escalation
from fused_memory.middleware.recon_claim_verification_guard import (
    _GIT_PROBE_TIMEOUT_SECS,
    _resolve_git_toplevel,
)
from fused_memory.reconciliation.recon_prose_grammar import (
    FUTURE_ASPIRATIONAL_RE,
    NEGATED_TERMINAL_RE,
    TASK_REF_RE,
    WIDE_CLAUSE_BOUNDARY_RE,
)

logger = logging.getLogger(__name__)

__all__ = [
    'APPLIED_WORK_RE',
    'COMMIT_REF_RE',
    'DISPOSITION_RE',
    'FILING_DISPATCH_RE',
    'TICKET_REF_RE',
    'UNRESOLVABLE',
    'UNVERIFIED_CLAIM_TAG',
    'ClaimVerdict',
    'CompletionClaim',
    'build_unverified_flag',
    'emit_unverified_claim_escalation',
    'make_commit_probe',
    'make_registry_commit_probe',
    'extract_completion_claims',
    'verify_claims',
]

ClaimKind = Literal['applied_work', 'filing_dispatch', 'disposition']
ClaimSubject = Literal['task', 'commit', 'ticket']
VerdictStatus = Literal['verified', 'mismatch', 'unverifiable']

#: The tag stamped onto an episode carrying at least one non-verified claim.
#: It rides the same channel ``temporal_context`` does — a plain
#: ``add_episode`` parameter, then a durable-queue payload key, then a
#: ``source_description`` prefix on the Graphiti episodic node and a
#: ``metadata`` key on every derived Mem0 fact. ``add_episode`` deliberately
#: never persists its ``metadata`` argument, so a metadata key could not carry
#: it; and the harm in the motivating incident was the DERIVED edges, not the
#: tool response, so a response-only tag would have labelled none of it.
#: ``add_memory`` carries it too (task 4715): the same payload key on its
#: Graphiti leg, and this key in the Mem0 record's own metadata.
UNVERIFIED_CLAIM_TAG: str = 'unverified_claim'


class _Unresolvable:
    """Sentinel type: the authority could not be consulted at all."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return 'UNRESOLVABLE'


#: Distinguishes "the registry says no such ticket" (a MISMATCH — the claim is
#: false) from "the registry could not be reached" (UNVERIFIABLE — the claim is
#: merely unchecked). Both end up tagged, but only the first is evidence that
#: the writer was wrong, and the flag must not conflate them (INV-2).
UNRESOLVABLE: _Unresolvable = _Unresolvable()


# --------------------------------------------------------------------------- #
# Phrasing vocabularies
# --------------------------------------------------------------------------- #
#
# APPLIED_WORK_RE is written in the same COPULA-GUARDED shape as
# recon_prose_grammar.PRESENT_TENSE_COMPLETION_RE, and for the same reason (task 2824
# review): a transitive-capable verb placed in the bare arm false-fires on an
# ordinary object-taking sentence. "task N applied the patch to the wrong
# branch" and "task N patched over the symptom" are NOT completion claims about
# task N's own work, so `applied`/`patched` match only after a copula
# ("has been applied"). `landed`/`merged`/`shipped` are intransitive in this
# register and are safe bare, exactly as recon_prose_grammar has them.
#
# Every BARE marker in the three families carries a (?<!-) guard: a hyphenated
# compound ('merge-landed', 'auto-filed', 'never-filed') is an adjective, not a
# completion (sightings esc-unverified-claim-6118-3, -5850-1, -6169-3, -5869-1).
#
# THREE verbs here (`applied`/`patched`/`deployed`) are NOT in recon_prose_grammar's
# completion vocabulary, so the imported NEGATED_TERMINAL_RE and
# FUTURE_ASPIRATIONAL_RE strippers have no arm for them — and an unstripped
# verb reopens exactly the negation hole those strippers exist to close ("the
# fix has not been applied" would extract as a completion claim). The two
# supplementary strippers below cover precisely that delta. INVARIANT: every
# marker verb in the three families (APPLIED_WORK_RE, FILING_DISPATCH_RE,
# DISPOSITION_RE) that recon_prose_grammar's vocabulary lacks must also be reachable
# from _EXTENSION_ANY_FORM, the strippers' (deliberately broader) vocabulary.
_APPLIED_PARTICIPLES: str = r'applied|patched|deployed'
_APPLIED_ANY_FORM: str = (
    r'appl(?:y|ied|ies|ying)|patch(?:ed|es|ing)?|deploy(?:ed|s|ing)?'
)

# The esc-3085-1 scope extension: a claim that work was FILED/DISPATCHED
# somewhere ("re-filed into dark_factory's tree as ticket tkt_...") is the same
# failure shape as a claim that it landed — it asserts a durable artefact
# exists, and the incident's artefact did not.
#
# Unlike the applied family these verbs match BARE, with no copula guard.
# Instance (2)'s own wording forces it: "...and re-filed into ..." has no
# copula before the verb. The looser guard is affordable here because a filing
# claim still needs a concrete ref in the same clause to become a claim at all,
# and "task N filed <ticket>" is a filing claim about that ticket either way —
# the transitive reading that motivates recon_prose_grammar's copula guard for
# applied/resolved does not produce a WRONG subject here.
_FILING_ANY_FORM: str = (
    r're[-\s]?fil(?:e|ed|es|ing)|fil(?:e|ed|es|ing)|submit(?:ted|s|ting)?|'
    r'queu(?:e|ed|es|ing)|dispatch(?:ed|es|ing)?|cancel(?:l?ed|s|l?ing)?|'
    r'clos(?:e|ed|es|ing)'
)

FILING_DISPATCH_RE: re.Pattern[str] = re.compile(
    r'\b(?<!-)(?:re[-\s]?filed|filed|submitted|queued|dispatched)\b',
    re.IGNORECASE,
)

# A terminal DISPOSITION ("cancelled", "closed as duplicate") asserts more than
# existence: it is true only of a terminal task, so it is its own kind rather
# than a filing claim (task 4853).
DISPOSITION_RE: re.Pattern[str] = re.compile(
    r'\b(?<!-)(?:'
    r'cancell?ed|'
    # "closed as <state>" only — a bare "closed" describes non-task things far
    # too often (recon_prose_grammar drops it from TERMINAL_OUTCOME_RE for exactly this
    # reason), and the "as" is what marks a dispatch outcome.
    r'closed\s+as'
    r')\b',
    re.IGNORECASE,
)

# `tkt_` + the 26-char Crockford-base32 body minted by
# ticket_store._new_ticket_id. The bounded body length is load-bearing: it is
# what makes a bare "filed as ticket tkt_" (no id) produce no claim rather than
# a claim about an empty ref that no authority could ever resolve.
TICKET_REF_RE: re.Pattern[str] = re.compile(r'(\btkt_[0-9A-Za-z]{20,32}\b)')

# A commit sha is 7-40 hex chars — a shape that ordinary English words hit by
# accident ("deadbeef", "added", "facade"). An explicit commit/sha cue is
# therefore REQUIRED, so a hex-looking word is never mistaken for a sha and
# sent to a git probe.
COMMIT_REF_RE: re.Pattern[str] = re.compile(
    r'\b(?:commit|sha|merge[-\s]commit)\b\s*[:=]?\s*[`\'"]?([0-9a-f]{7,40})\b',
    re.IGNORECASE,
)

# A project qualifier sitting immediately before a ref — "dark_factory task
# 3142", "dark-factory's task 3142". Anchored to the end of the preceding text,
# and (crucially) only HONOURED when the captured word names a registered
# project through _registered_project's shared fold, so case, '-' vs '_' and
# the 'df' alias do not matter but registry membership does: without it "the
# merge task 3142" would read 'merge' as a project name, and every unqualified
# ref in ordinary prose would acquire a bogus owner.
_PROJECT_QUALIFIER_RE: re.Pattern[str] = re.compile(
    r"([A-Za-z][A-Za-z0-9_-]*)(?:'s)?\s+$"
)

# The `<project_id>:<task_id>` external-dependency spelling used throughout
# task metadata, and its GitHub-style `<project_id>#<task_id>` sibling
# ('dark_factory#2748'). TASK_REF_RE cannot see either (it refuses a
# word-attached '#'), and both are only ever accepted for a REGISTERED project,
# which is what keeps them from firing on an unrelated "label:1234", a
# "host:8080" or an "owner/repo#12".
_EXTERNAL_TASK_REF_RE: re.Pattern[str] = re.compile(
    r'\b([A-Za-z][A-Za-z0-9_-]*)[:#](\d+)\b'
)

# A premise note names a dependency by number ('dependency 327 merged at a106cd8'), and
# without this family the marker binds back to the branch task the note is written on
# (solar esc-unverified-claim-432-2). A bare number only: 'dependency #N' is TASK_REF_RE's,
# and 'dependency 2.0' is a version. Pinned by
# tests/test_completion_claim_mood.py::TestPremiseNotesClaimTheirDependency.
_DEPENDENCY_REF_RE: re.Pattern[str] = re.compile(
    r'\bdependency\s+(\d+)\b(?!\.\d)', re.IGNORECASE,
)

_COMPLETION_FILLER: str = r'been|already|now|fully'

APPLIED_WORK_RE: re.Pattern[str] = re.compile(
    r'\b(?:'
    # bare past-tense/participle completion words that read as a completion of
    # the anchored work even without a copula ("task N landed").
    r'(?<!-)(?:landed|merged|shipped)|'
    # copula/auxiliary + filler run + completion word
    r'(?:is|are|was|were|has|have|had|been)\s+(?:(?:' + _COMPLETION_FILLER + r')\s+)*'
    r'(?:landed|merged|shipped|' + _APPLIED_PARTICIPLES + r')'
    r')\b',
    re.IGNORECASE,
)

_MARKER_FAMILIES: tuple[tuple[re.Pattern[str], ClaimKind], ...] = (
    (APPLIED_WORK_RE, 'applied_work'),
    (DISPOSITION_RE, 'disposition'),
    (FILING_DISPATCH_RE, 'filing_dispatch'),
)

# Supplementary strippers: the delta vocabulary above (BOTH families), in the
# SAME shape as the recon_prose_grammar originals (each swallows the verb it governs, so
# removing the span removes the completion evidence).
_EXTENSION_ANY_FORM: str = _APPLIED_ANY_FORM + r'|' + _FILING_ANY_FORM

_NEGATED_EXTENSION_RE: re.Pattern[str] = re.compile(
    r"\b(?:not|never|hasn't|has\s+not|yet\s+to\s+be)\s+(?:yet\s+|been\s+)*"
    r'(?:' + _EXTENSION_ANY_FORM + r')\b'
    r'|\b(?:' + _EXTENSION_ANY_FORM + r')\s+nothing\b',
    re.IGNORECASE,
)

# The gate's ONE modal vocabulary: every contracted form in either apostrophe,
# optionally with "'ve", and the closed filler run that may separate a governor
# from the verb it governs. recon_prose_grammar.FUTURE_ASPIRATIONAL_RE keeps its own
# narrower copy for its soft-block detectors; the gate strips with both, so
# this wider list is the one in force here.
_MODAL: str = (
    r"(?:will|would|shall|should|must|may|might|can|could|cannot|"
    r"won['’]t|shan['’]t|can['’]t|(?:would|should|must|might|could)n['’]t)"
    r"(?:['’]ve)?"
)
_FILLER_RUN: str = (
    r'(?:\s+(?:not|never|have|be|been|being|get|got|also|already|now|just|then|'
    r'still|yet|soon|finally|eventually|first|only|fully|successfully))*'
)

_NON_VERIDICAL_CUE: str = r'(?<![-\w])(?:if|whether|unless|in\s+case)'
_TEMPORAL_CUE: str = (
    r'(?<![-\w])(?:when(?:ever)?|once|after|before|until|till|as\s+soon\s+as|the\s+day)'
)
_PRESENT_AUXILIARY_RE: re.Pattern[str] = re.compile(
    r'\b(?:has|have|is|are)\b', re.IGNORECASE,
)
_DESCRIPTION_CUE: str = r'(?<![-\w])describ(?:e|es|ed|ing)'
# An 'as' complement whose head is a completion marker, composed from _MARKER_FAMILIES so
# the gate and the claims it blanks share one vocabulary. Composing by pattern text drops
# a family's own flags, so every family must be IGNORECASE-only, as the gate is. The
# closing 'as' of the temporal cue 'as soon as' heads no complement.
_AS_MARKER_COMPLEMENT_RE: re.Pattern[str] = re.compile(
    r'(?<!\bsoon\s)\bas\s+(?:(?:having|being|' + _COMPLETION_FILLER + r')\s+)*(?:'
    + r'|'.join(family.pattern for family, _kind in _MARKER_FAMILIES)
    + r')',
    re.IGNORECASE,
)
# The (cue, scope gate) rows of _MOOD_SCOPES whose cue can open a scope mid-clause. A
# governed-verb tail must not swallow one of these cues (_MOOD_CUE), or the scope is lost.
_MID_CLAUSE_MOOD_CUES: tuple[tuple[str, re.Pattern[str] | None], ...] = (
    (_NON_VERIDICAL_CUE, None),
    (_TEMPORAL_CUE, _PRESENT_AUXILIARY_RE),
    (_DESCRIPTION_CUE, _AS_MARKER_COMPLEMENT_RE),
)
_MOOD_CUE: str = r'(?:' + r'|'.join(cue for cue, _gate in _MID_CLAUSE_MOOD_CUES) + r')(?![-\w])'

# A modal or intention phrase, the filler run, then the verb it governs: "must
# have landed", "won’t be merged", "is supposed to be filed as tkt_X next week".
# The intention phrases are FUTURE_ASPIRATIONAL_RE's. The governed verb is one
# word, or a two-word extension form swallowed whole ("re filed").
# A bare 'be' governs too, since a base-form 'be' never asserts: an infinitive ('to be merged'), a
# mandative subjunctive ('asked that task N be cancelled', esc-unverified-claim-9007-1, task 11770)
# or a 'let' complement. Upper-case 'BE' is the acronym ("task N's BE landed"), so it does not
# govern. The tail stops short of a mood cue: 'it'll be when task N has landed' keeps its
# 'when' scope.
# Pinned by tests/test_completion_claim_mood.py::TestModalFormsAreNotClaims.
_GOVERNED_VERB_RE: re.Pattern[str] = re.compile(
    r'\b(?:going\s+to|plans?\s+to|planned\s+to|intends?\s+to|intended\s+to|'
    r'aims?\s+to|meant\s+to|hopes?\s+to|expects?\s+to|scheduled\s+to|slated\s+to|'
    r'supposed\s+to|needs?\s+to|(?-i:[Bb]e)|' + _MODAL + r')\b'
    + _FILLER_RUN
    + r'\s+(?!' + _MOOD_CUE + r')(?:(?:' + _EXTENSION_ANY_FORM + r')\b|[\w-]+)',
    re.IGNORECASE,
)


# The clause boundary is recon_prose_grammar.WIDE_CLAUSE_BOUNDARY_RE, the widened
# alphabet in which a dot followed by a word character ('orchestrator.yaml',
# 'CLAUDE.md:95') does not end a clause. It is safe here because attribution is
# per-marker: each completion marker binds to ONE nearest ref (_bind_marker), so
# a longer clause adds candidate refs without adding claims. The canonical
# rationale lives at docs/recon-prose-grammar.md §"WIDE_CLAUSE_BOUNDARY_RE". Pinned by
# tests/test_completion_claim_gate.py::TestClauseBoundaryIsolation.
# The accepted cost is recall on a coordinated subject: 'task 1985 and task
# 1986 landed' claims only 1986, the ref nearest the marker (pinned by
# TestProximityBinding::test_coordinated_subject_claims_only_the_nearest_ref).
def _iter_clauses(text: str):
    """Yield ``(clause, start_offset)`` for each clause of *text*.

    Offset-preserving, unlike a plain ``split``: a claim's span has to point
    back into the ORIGINAL text so the flag can quote what was claimed
    (INV-2). Empty clauses are skipped, matching the sibling detectors.
    """
    pos = 0
    for match in WIDE_CLAUSE_BOUNDARY_RE.finditer(text):
        if match.start() > pos:
            yield text[pos:match.start()], pos
        pos = match.end()
    if pos < len(text):
        yield text[pos:], pos


# 'merged up to X' brings a branch up to date with X, a merge INTO the branch, so it
# does not land the branch's task (solar esc-unverified-claim-195-2). Pinned by
# tests/test_completion_claim_mood.py::TestNonAssertiveScopes.
_CATCH_UP_MERGE_RE: re.Pattern[str] = re.compile(
    r'\bmerged\s+up\s+(?:to|with)\b', re.IGNORECASE,
)

# 'X was merged into it' makes the pronoun's antecedent the merge's destination, so the merge
# does not land it (dark_factory esc-unverified-claim-6670-1). Blanking the verb also drops
# whatever ref the marker would bind instead, a subject or a following commit: accepted
# residuals, pinned with the rule by tests/test_completion_claim_mood.py::TestNonAssertiveScopes.
_MERGE_INTO_ANTECEDENT_RE: re.Pattern[str] = re.compile(
    r'\bmerged\s+into\s+(?:it|them)\b', re.IGNORECASE,
)

_EXEMPTION_STRIPPERS: tuple[re.Pattern[str], ...] = (
    NEGATED_TERMINAL_RE,
    _NEGATED_EXTENSION_RE,
    FUTURE_ASPIRATIONAL_RE,
    _GOVERNED_VERB_RE,
    _CATCH_UP_MERGE_RE,
    _MERGE_INTO_ANTECEDENT_RE,
)


def _blank(match: re.Match[str]) -> str:
    return ' ' * len(match.group(0))


# A double-quoted span is a MENTION of someone's words, not the writer's own
# assertion. Pairing is sequential within one line, and two kinds of pair still
# assert: a key/value literal, opened after '=' or ':' (spaces allowed, so
# 'status: "task 3016 merged"' and JSON both count), and a pair that crosses a
# hard clause boundary (';' or a sentence end). The second is far likelier a
# stray quote (an inch mark, an unclosed quote) pairing with a later one, and
# blanking it would silently drop every claim between them. An ellipsis is not
# a boundary: the esc-unverified-claim-5471-4 quote straddles one. Pinned by
# tests/test_completion_claim_mood.py::TestQuotationsAreMentions.
_QUOTATION_RE: re.Pattern[str] = re.compile(
    r'(?P<key_value_lead>[=:][ \t]*)?(?P<quotation>"[^"\n]*"|“[^”\n]*”)'
)
_HARD_CLAUSE_BOUNDARY_RE: re.Pattern[str] = re.compile(r';|(?<!\.)[.!?](?=\s)')


def _blank_quotations(text: str) -> str:
    """*text* with every quotation span blanked, offsets preserved.

    Text level, not per clause: a quotation can straddle a clause boundary
    (the '...' inside the esc-unverified-claim-5471-4 quote), leaving the
    clause that holds the marker with no closing quote of its own.
    """

    def blank_a_mention(match: re.Match[str]) -> str:
        asserted = (
            match['key_value_lead'] is not None
            or _HARD_CLAUSE_BOUNDARY_RE.search(match['quotation']) is not None
        )
        return match.group(0) if asserted else _blank(match)

    return _QUOTATION_RE.sub(blank_a_mention, text)


_IMPERATIVE_HEAD_RE: re.Pattern[str] = re.compile(
    r'(?:^|(?<=\()|(?<=:\s)|(?<=[—–]\s))\s*'
    r'(?:[-*•]\s+|\(?\d+[.)]\s+)?(?:please\s+)?'
    r'(?:check|verify|confirm|ensure|make\s+sure|determine|find\s+out|ask|wait|'
    r're-?check|double-check|look\s+up)(?![-\w])',
    re.IGNORECASE,
)

# A mood scope opens at a cue and runs to the next binding barrier (or clause
# end); a marker inside it is not asserted. Four cue classes: non-veridical
# (if/whether/unless/in case) and imperative heads (check/verify/confirm...)
# always blank; a temporal cue blanks only a PRESENT-tense scope, because
# present tense in a temporal clause is future reference ('once #N has
# landed') while simple past is narrative and presupposes the event ('after
# task 5 landed'); a 'describe' scope blanks only when it holds an 'as' complement
# headed by a completion marker, because 'describes task N as landed' reports another
# source's characterisation while 'describes how task N merged' presupposes it, and a
# bare 'as' ('merged as planned', 'filed as #2228') heads no such complement (pinned by
# tests/test_completion_claim_mood.py::TestReportedDescriptionsAreNotClaims).
# Each row is (cue, scope gate): evidence the scope must contain before it is
# blanked, where None means always blank. A firing gate blanks the WHOLE scope, cue
# to barrier, not just the evidence it matched: a describe gate also blanks any
# predicate of the writer's own that sits between the cue and the 'as'.
# The imperative head is clause-initial, so it is the one row outside
# _MID_CLAUSE_MOOD_CUES. A verbless temporal clause ('holds once merged') has no
# tense to read; binding handles it instead (_FORWARD_ONLY_LEAD_RE).
# Pinned by tests/test_completion_claim_mood.py::TestNonAssertiveScopes.
_MOOD_SCOPES: tuple[tuple[re.Pattern[str], re.Pattern[str] | None], ...] = (
    *(
        (re.compile(cue + r'(?![-\w])', re.IGNORECASE), scope_gate)
        for cue, scope_gate in _MID_CLAUSE_MOOD_CUES
    ),
    (_IMPERATIVE_HEAD_RE, None),
)


def _blank_mood_scopes(stripped: str, clause: str) -> str:
    """*stripped* with every non-assertive mood scope blanked, offsets preserved.

    A scope's cue and gate are read from *stripped*, but the barrier ending it
    from the unstripped *clause*: a governed-verb tail can swallow the barrier
    word itself ('if we let it be and task N was merged'), and a scope that ran
    past it would blank the asserted claim beyond.
    """
    chars = list(stripped)
    for cue_re, scope_gate in _MOOD_SCOPES:
        for cue in cue_re.finditer(stripped):
            barrier = _BINDING_BARRIER_RE.search(clause, cue.end())
            scope_end = barrier.start() if barrier else len(clause)
            if scope_gate is None or scope_gate.search(stripped, cue.end(), scope_end):
                chars[cue.start():scope_end] = ' ' * (scope_end - cue.start())
    return ''.join(chars)


def _strip_exemptions(clause: str) -> str:
    """Blank out every span of *clause* that does not assert completion.

    Every stripper regex deliberately swallows the completion verb it governs,
    so blanking its span removes the completion EVIDENCE — that is what makes
    "has not yet landed", "will land" and "must have landed" produce no claim.
    Mood scopes (:func:`_blank_mood_scopes`) go last. Each span becomes the
    same number of spaces, so an offset in the result is an offset in
    *clause*, which is what lets a marker found here bind to a ref found there.
    """
    stripped = clause
    for stripper in _EXEMPTION_STRIPPERS:
        stripped = stripper.sub(_blank, stripped)
    return _blank_mood_scopes(stripped, clause)


@dataclass(frozen=True, slots=True)
class CompletionClaim:
    """One extracted claim that some concrete, named thing is complete.

    Attributes:
        kind: What the claim asserts, which fixes its truth standard.
            ``'applied_work'``: the work itself landed (true of a terminal
            task). ``'filing_dispatch'``: the work was filed, submitted, queued
            or dispatched somewhere, the esc-3085-1 scope extension (true of
            any task that exists). ``'disposition'``: the work was cancelled
            or closed as something (true of a terminal task).
        subject: Which authority adjudicates it — ``'task'``, ``'commit'`` or
            ``'ticket'``.
        ref: The named reference, as written: a task id, a commit sha, or a
            ``tkt_`` id.
        project_id: The project whose registry answers a ``task`` claim.
            ``None`` for a ``ticket`` claim, which resolves by globally unique
            primary key and therefore needs no project at all.
        span: ``(start, end)`` offsets of the claiming clause in the original
            text.
    """

    kind: ClaimKind
    subject: ClaimSubject
    ref: str
    project_id: str | None
    span: tuple[int, int]


def extract_completion_claims(
    text: str,
    *,
    default_project_id: str,
    known_project_ids: frozenset[str] | set[str],
) -> list[CompletionClaim]:
    """Extract every completion claim in *text* that names a concrete ref.

    Each completion marker that survives negation/aspirational stripping binds
    to at most one named ref in its clause (see :func:`_bind_marker`), and the
    claim takes its kind from the marker and its subject from the ref. Claims
    are returned in text order, deduplicated on
    ``(kind, subject, ref, project_id)`` so a repeated assertion costs one
    authority read rather than several.

    Args:
        text: The episode content being ingested.
        default_project_id: The WRITING agent's project — the fallback owner of
            an unqualified task ref.
        known_project_ids: The server's project registry. A project word
            written next to a ref is honoured only when it names a member here
            through the shared fold (:func:`_registered_project`), which is
            what stops an arbitrary preceding word from being mistaken for a
            project name.

    Pure: no I/O, no side effects. Never raises on empty/odd input.
    """
    if not text:
        return []

    claims: list[CompletionClaim] = []
    seen: set[tuple[str, str, str, str | None]] = set()
    assertive = _blank_quotations(text)
    registry = _fold_index(frozenset(known_project_ids))

    for clause, offset in _iter_clauses(text):
        mentions = _ref_mentions(
            clause,
            default_project_id=default_project_id,
            registry=registry,
        )
        if not mentions:
            continue
        span = (offset, offset + len(clause))
        assertive_clause = assertive[span[0]:span[1]]
        for marker in _marker_spans(_strip_exemptions(assertive_clause)):
            bound = _bind_marker(clause, marker, mentions)
            if bound is None:
                continue
            key = (marker.kind, bound.subject, bound.ref, bound.project_id)
            if key in seen:
                continue
            seen.add(key)
            claims.append(
                CompletionClaim(
                    kind=marker.kind,
                    subject=bound.subject,
                    ref=bound.ref,
                    project_id=bound.project_id,
                    span=span,
                )
            )

    return claims


@functools.lru_cache(maxsize=8)
def _fold_index(known_project_ids: frozenset[str]) -> Mapping[str, str]:
    """Each registered id's :func:`fold_project_token`, mapped to the id itself.

    Two registered ids that share a fold (say 'df' beside 'dark_factory') make
    that token ambiguous. The alphabetically first id keeps it, so the choice
    never depends on set order, and a WARNING names both ids. The cache makes
    that warning once per registry rather than once per write.
    """
    index: dict[str, str] = {}
    for pid in sorted(known_project_ids):
        token = fold_project_token(pid)
        kept = index.setdefault(token, pid)
        if kept != pid:
            logger.warning(
                'completion_claim_gate: registered projects %r and %r both fold to %r; '
                'a ref qualified by that word is adjudicated in %r',
                kept, pid, token, kept,
            )
    return MappingProxyType(index)


def _registered_project(word: str, registry: Mapping[str, str]) -> str | None:
    """The registry's own key for the project *word* names, else None.

    The ONLY place a written project word becomes a project id. *registry* is
    a :func:`_fold_index`.
    """
    return registry.get(fold_project_token(word))


# The word that opens a TASK_REF_RE match ('task', 'df'); a '#'-anchored match
# has none.
_TASK_REF_ANCHOR_RE: re.Pattern[str] = re.compile(r'[A-Za-z]+')


def _anchor_project(match: re.Match[str], registry: Mapping[str, str]) -> str | None:
    """The registered project a task ref's own anchor word names ('df 94'), else None."""
    anchor = _TASK_REF_ANCHOR_RE.match(match.group(0))
    return None if anchor is None else _registered_project(anchor.group(0), registry)


def _qualifier(
    clause: str, start: int, registry: Mapping[str, str]
) -> tuple[int, str] | None:
    """``(phrase_start, project)`` of the registered qualifier before *start*, else None."""
    match = _PROJECT_QUALIFIER_RE.search(clause[:start])
    if match is None:
        return None
    project = _registered_project(match.group(1), registry)
    return None if project is None else (match.start(), project)


@dataclass(frozen=True, slots=True)
class _RefMention:
    """One named ref in a clause, with the project whose authority answers it.

    ``phrase_start`` is where the ref's written phrase begins: the start of
    its recognised project qualifier, else ``start``.

    ``project_id`` is ``None`` for a ticket, which resolves by globally unique
    primary key in one shared tickets.db — that is what let esc-3085-1
    instance (2), a reify writer claiming a dark_factory ticket, be
    adjudicated correctly.
    """

    phrase_start: int
    start: int
    end: int
    subject: ClaimSubject
    ref: str
    project_id: str | None


def _ref_mentions(
    clause: str,
    *,
    default_project_id: str,
    registry: Mapping[str, str],
) -> list[_RefMention]:
    """Every ticket, commit and task ref named in *clause*, in text order."""

    def owned(
        match: re.Match[str], subject: ClaimSubject, named: str | None
    ) -> _RefMention:
        """Owned by the project the ref *named* itself, else its qualifier's, else the writer's."""
        if named is not None:
            phrase_start, project = match.start(), named
        else:
            phrase_start, project = _qualifier(clause, match.start(), registry) or (
                match.start(), default_project_id,
            )
        return _RefMention(
            phrase_start=phrase_start, start=match.start(), end=match.end(),
            subject=subject, ref=match.group(1), project_id=project,
        )

    mentions = [
        _RefMention(
            phrase_start=m.start(), start=m.start(), end=m.end(),
            subject='ticket', ref=m.group(1), project_id=None,
        )
        for m in TICKET_REF_RE.finditer(clause)
    ]
    mentions += [owned(m, 'commit', None) for m in COMMIT_REF_RE.finditer(clause)]
    mentions += [
        owned(m, 'task', _anchor_project(m, registry)) for m in TASK_REF_RE.finditer(clause)
    ]
    mentions += [owned(m, 'task', None) for m in _DEPENDENCY_REF_RE.finditer(clause)]
    mentions += [
        _RefMention(
            phrase_start=m.start(), start=m.start(), end=m.end(),
            subject='task', ref=m.group(2), project_id=project,
        )
        for m in _EXTERNAL_TASK_REF_RE.finditer(clause)
        if (project := _registered_project(m.group(1), registry)) is not None
    ]
    return sorted(mentions, key=lambda mention: mention.start)


@dataclass(frozen=True, slots=True)
class _Marker:
    """One completion marker, positioned, carrying its own family's kind."""

    start: int
    end: int
    kind: ClaimKind


def _marker_spans(stripped_clause: str) -> list[_Marker]:
    """Every completion marker in *stripped_clause*, in text order."""
    markers = [
        _Marker(m.start(), m.end(), kind)
        for pattern, kind in _MARKER_FAMILIES
        for m in pattern.finditer(stripped_clause)
    ]
    return sorted(markers, key=lambda marker: marker.start)


# What separates a marker from a ref it must not bind to: a comma or colon
# followed by a space, a spaced dash, or a conjunction that opens a new
# predicate. "#5467, the seven landed rows" and "task #6077 rather than filed"
# are two subjects, not one.
_BINDING_BARRIER_RE: re.Pattern[str] = re.compile(
    r',(?=\s)|:(?=\s)|\s[—–-]\s|'
    r'\b(?:and|but|while|whereas|although|though|because|rather\s+than|instead\s+of)\b',
    re.IGNORECASE,
)

# The only lead through which a marker reaches FORWARD to a task ref: the task
# is its direct object ("filed task 4746") or its 'as'-complement ("refiled as
# task 4263"). The lead runs up to the ref's written phrase, so a registered
# qualifier is part of the ref ("filed as dark-factory task 4213"), while an
# unregistered word is not. 'filed by task N' and 'had landed (task N)' do not
# fit, so they do not bind forward.
_TASK_COMPLEMENT_LEAD_RE: re.Pattern[str] = re.compile(r'\s+(?:as\s+)?', re.IGNORECASE)

# An auxiliary right before 'once' makes it the adverb 'formerly' ('was once merged'),
# so that 'once' is not a temporal lead. Every other cue after an auxiliary still is
# ('is until merged'). Python lookbehind is fixed-width, hence one per width.
_NOT_ADVERBIAL_ONCE: str = (
    r'(?:(?!once\b)|(?<!\bis\s)(?<!\b(?:was|are|has|had)\s)(?<!\b(?:were|have|been)\s))'
)

_HYPHENATED_COMPOUND: str = r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+'

# A marker with no subject of its own binds forward only. After a determiner it is
# attributive ('the shipped examples'), and after 'no' it is negated besides ('gets no
# landed-outbox hit'); after a temporal cue it heads a verbless clause
# ('holds once merged') with no auxiliary for the _MOOD_SCOPES tense gate to read.
# After a compound modifier opening a parenthetical gloss it is attributive too
# ('Task N (early-start landed question)'): the parenthesis opens the noun phrase as
# a determiner does.
# Pinned by tests/test_completion_claim_mood.py::TestNonAssertiveScopes (temporal
# cue) and ::TestAttributiveMarkersBindForwardOnly (determiner, parenthesised compound).
_FORWARD_ONLY_LEAD_RE: re.Pattern[str] = re.compile(
    r'(?:(?:\b(?:the|a|an|no|its|their|our|your|his|her|my)|'
    + _NOT_ADVERBIAL_ONCE + _TEMPORAL_CUE + r')'
    r'\s+(?:(?:\w+ly|already|just|now)\s+)?'
    r'|\(\s*' + _HYPHENATED_COMPOUND + r'\s+)$',
    re.IGNORECASE,
)

_CONTINGENCY_HEADS: str = (
    r'conditional\s+(?:on|upon)|contingent\s+(?:on|upon)|dependent\s+(?:on|upon)|'
    r'depend(?:s|ed|ing)?\s+(?:on|upon)|gated\s+on|blocked\s+on|subject\s+to|'
    r'provid(?:ed|ing)(?:\s+that)?|assuming(?:\s+that)?|assum(?:e|es|ed)\s+that'
)
# After a determiner a necessity participle is attributive ('the required task N has
# landed') and governs nothing.
_NECESSITY_VERBS: str = (
    r'(?<!\bthe\s)(?<!\ban\s)(?<!\ba\s)'
    r'(?:need(?:s|ed)?|requir(?:e|es|ed|ing)|want(?:s|ed)?)'
)
_SIMULATION_HEADS: str = r'(?:mock|dry[-\s]run|trial\s+merge)s?\s+of'
_NON_ASSERTING_HEADS: tuple[str, ...] = (
    _CONTINGENCY_HEADS, _NECESSITY_VERBS, _SIMULATION_HEADS,
)

# A ref that is the object of a head which does not assert its complement ('depends
# on task N having landed') takes no backward-bound marker; a necessity verb's object
# complement ('needs task N merged first') is a precondition, not a report, and a ref
# inside a simulation of its work ('a mock of task N's planned edits merged') names a
# stand-in, not the task's landing. Forward binding is untouched, so 'depends on
# cancelled task N' still claims N. 'pending' is excluded by measurement, and only
# the simulation heads a specimen evidences are listed (task 6824).
# Pinned by tests/test_completion_claim_mood.py::TestNonAssertiveScopes.
_NON_ASSERTING_GOVERNOR_RE: re.Pattern[str] = re.compile(
    r'(?<![-\w])(?:' + '|'.join(_NON_ASSERTING_HEADS) + r')\s+(?:(?:the|a|an)\s+)?$',
    re.IGNORECASE,
)

# A relative clause after a governed ref is a predication of the ref's own, which the
# head does not reach ('blocked on task N which merged yesterday' claims N).
_RELATIVE_PRONOUN_RE: re.Pattern[str] = re.compile(r'\b(?:which|that|who)\b', re.IGNORECASE)


def _bind_marker(
    clause: str,
    marker: _Marker,
    mentions: list[_RefMention],
) -> _RefMention | None:
    """The ONE ref *marker* asserts something about, or None.

    FORWARD first, because the complement is what the claim asserts into
    existence ('task N was merged as commit X' is a claim about X): the first
    ref after the marker, when :func:`_binds_forward` admits the gap. Otherwise
    BACKWARD: the nearest ref before the marker, when :func:`_binds_backward`
    admits it, which a barrier between them or a non-asserting head governing
    the ref (:data:`_NON_ASSERTING_GOVERNOR_RE`) refuses.
    A marker led by a determiner, a temporal cue or a parenthesised compound
    modifier (:data:`_FORWARD_ONLY_LEAD_RE`) binds forward only.
    """
    following = next((m for m in mentions if m.start >= marker.end), None)
    if following is not None and _binds_forward(clause, marker, following):
        return following
    if _FORWARD_ONLY_LEAD_RE.search(clause, 0, marker.start):
        return None
    preceding = next((m for m in reversed(mentions) if m.end <= marker.start), None)
    if preceding is not None and _binds_backward(clause, marker, preceding):
        return preceding
    return None


def _binds_backward(clause: str, marker: _Marker, mention: _RefMention) -> bool:
    """Whether *marker* reaches back to the *mention* before it.

    Not across a binding barrier, and not to a ref a non-asserting head governs
    unless a relative pronoun between them opens a predication of the ref's own
    (:data:`_RELATIVE_PRONOUN_RE`). The head is read up to the ref's written
    phrase, so a registered qualifier is part of the ref ('depends on dark_factory
    task 5707 having landed').
    """
    gap = clause[mention.end:marker.start]
    if _BINDING_BARRIER_RE.search(gap):
        return False
    if _RELATIVE_PRONOUN_RE.search(gap):
        return True
    return _NON_ASSERTING_GOVERNOR_RE.search(clause, 0, mention.phrase_start) is None


def _binds_forward(clause: str, marker: _Marker, mention: _RefMention) -> bool:
    """Whether *marker* reaches forward to the *mention* after it.

    A ticket or commit binds across any barrier-free gap; a task only as the
    marker's direct object or 'as'-complement (:data:`_TASK_COMPLEMENT_LEAD_RE`).
    """
    if _BINDING_BARRIER_RE.search(clause[marker.end:mention.start]):
        return False
    if mention.subject != 'task':
        return True
    return _TASK_COMPLEMENT_LEAD_RE.fullmatch(clause[marker.end:mention.phrase_start]) is not None


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """One claim adjudicated against its authority.

    Attributes:
        claim: The claim that was checked.
        status: ``'verified'`` (the authority agrees), ``'mismatch'`` (the
            authority CONTRADICTS the claim) or ``'unverifiable'`` (the
            authority could not be consulted).
        observed: What was actually seen — a live status string, an absent-id
            report, a registry row summary. Recorded verbatim so a reader can
            re-check the verdict rather than take it on trust (INV-2).
    """

    claim: CompletionClaim
    status: VerdictStatus
    observed: str


def verify_claims(
    claims: list[CompletionClaim],
    *,
    task_status_probe: Callable[[str, str | None], str | None],
    ticket_probe: Callable[[str], dict[str, Any] | None | _Unresolvable],
    commit_probe: Callable[[str, str | None], bool | None],
) -> list[ClaimVerdict]:
    """Adjudicate each claim against its authority. Pure, sync, never raises
    on probe RESULTS (a probe that itself raises is the caller's to contain).

    Probe contract — TRI-STATE in every case:

    * ``task_status_probe(ref, project_id) -> str | None``: the task's live
      status, or ``None`` when it cannot be resolved. The literal ``'unknown'``
      sentinel a NULL/absent DB status maps to counts as unresolvable too.
      For ``applied_work`` and ``disposition`` claims a terminal status
      (done/cancelled) verifies and any other real status is a mismatch; for
      a ``filing_dispatch`` claim, which asserts only that the task exists,
      any real status verifies.
    * ``ticket_probe(ref) -> dict | None | UNRESOLVABLE``: the registry row,
      ``None`` when the registry says NO SUCH TICKET (a mismatch — this is
      esc-3085-1 instance (2)), or :data:`UNRESOLVABLE` when the registry could
      not be consulted.
    * ``commit_probe(ref, project_id) -> bool | None``: ``True`` present in
      some registered repository, ``False`` absent from every one of them
      (the claimed project's included), ``None`` unresolvable. See
      :func:`make_registry_commit_probe`.

    THE FAIL DIRECTION IS DELIBERATELY INVERTED relative to this module's two
    closest siblings, and copying theirs would silently reproduce the hole this
    gate exists to close:

    * ``tools._premature_completion_block`` REJECTS a write, and
      ``recon_claim_verification_guard.make_source_and_history_probe`` DROPS a
      candidate. Both must fail OPEN, because an infra hiccup bouncing a
      legitimate write is worse than the stale claim it would have caught.
    * This gate only LABELS. Its worst case on a false positive is an extra
      source_description prefix and one metadata key on a kept episode; its
      worst case on a false NEGATIVE is another batch of false Graphiti edges
      like the five in reify esc-5603-1. So an unresolvable authority lands on
      ``'unverifiable'`` and gets TAGGED, never quietly passed.

    Short-circuits on an empty claim list, so the common write path never
    touches an authority at all.
    """
    if not claims:
        return []

    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        if claim.subject == 'ticket':
            verdicts.append(_verify_ticket(claim, ticket_probe))
        elif claim.subject == 'commit':
            verdicts.append(_verify_commit(claim, commit_probe))
        else:
            verdicts.append(_verify_task(claim, task_status_probe))
    return verdicts


#: The kinds whose claim is true of any task that EXISTS, whatever its status.
#: Filing is a historical event, so a later cancellation does not falsify it.
#: Every other kind needs a terminal status.
_EXISTENCE_STANDARD_KINDS: frozenset[ClaimKind] = frozenset({'filing_dispatch'})


def _verify_task(
    claim: CompletionClaim,
    probe: Callable[[str, str | None], str | None],
) -> ClaimVerdict:
    status = probe(claim.ref, claim.project_id)
    if status is None:
        return ClaimVerdict(
            claim, 'unverifiable',
            f'live status for task {claim.ref} could not be resolved '
            f'(project={claim.project_id!r})',
        )
    if status == 'unknown':
        # get_statuses' documented sentinel for a NULL/absent status. It is NOT
        # a live status, so it cannot contradict the claim — but it cannot
        # confirm it either.
        return ClaimVerdict(
            claim, 'unverifiable',
            f'task {claim.ref} reports status "unknown" '
            f'(project={claim.project_id!r})',
        )
    if claim.kind in _EXISTENCE_STANDARD_KINDS or status in TERMINAL_TASK_STATUSES:
        return ClaimVerdict(claim, 'verified', status)
    return ClaimVerdict(claim, 'mismatch', status)


def _verify_ticket(
    claim: CompletionClaim,
    probe: Callable[[str], dict[str, Any] | None | _Unresolvable],
) -> ClaimVerdict:
    row = probe(claim.ref)
    if isinstance(row, _Unresolvable):
        return ClaimVerdict(
            claim, 'unverifiable',
            f'ticket registry could not be consulted for {claim.ref}',
        )
    if row is None:
        return ClaimVerdict(
            claim, 'mismatch', f'no ticket {claim.ref} exists in the registry',
        )
    return ClaimVerdict(
        claim, 'verified',
        f'ticket {claim.ref} exists (project_id={row.get("project_id")!r}, '
        f'status={row.get("status")!r})',
    )


def _verify_commit(
    claim: CompletionClaim,
    probe: Callable[[str, str | None], bool | None],
) -> ClaimVerdict:
    present = probe(claim.ref, claim.project_id)
    if present is None:
        return ClaimVerdict(
            claim, 'unverifiable',
            f'commit {claim.ref} could not be checked in every registered '
            f'repository (claimed project {claim.project_id!r})',
        )
    if present:
        return ClaimVerdict(
            claim, 'verified',
            f'commit {claim.ref} exists in a registered repository '
            f'(claimed project {claim.project_id!r})',
        )
    return ClaimVerdict(
        claim, 'mismatch',
        f'no commit {claim.ref} in any registered repository '
        f'(claimed project {claim.project_id!r})',
    )


def build_unverified_flag(
    verdicts: list[ClaimVerdict],
    *,
    text: str,
) -> dict[str, Any] | None:
    """Build the structured flag for the non-verified verdicts, or None.

    Returns ``None`` when every verdict verified (or there are none) — the
    caller uses that to keep the clean path exactly inert: no tag, no response
    key, no log line.

    Each entry records the claim's own words (sliced from *text* by its span)
    alongside the OBSERVED authority state, so the flag is self-contained: a
    reader can see what was claimed, what was checked, and what was actually
    there, without re-running anything (INV-2).
    """
    entries = [
        {
            'kind': verdict.claim.kind,
            'subject': verdict.claim.subject,
            'ref': verdict.claim.ref,
            'project_id': verdict.claim.project_id,
            'span': [verdict.claim.span[0], verdict.claim.span[1]],
            'text': text[verdict.claim.span[0]:verdict.claim.span[1]].strip(),
            'status': verdict.status,
            'observed': verdict.observed,
        }
        for verdict in verdicts
        if verdict.status != 'verified'
    ]
    if not entries:
        return None
    return {'tag': UNVERIFIED_CLAIM_TAG, 'claims': entries}


# --------------------------------------------------------------------------- #
# Git-backed commit probe (the module's only impure export)
# --------------------------------------------------------------------------- #

#: Matches git's clean "no such object" report. `git cat-file -e` exits 128 for
#: BOTH a missing object and a missing repository, so the exit code alone
#: cannot tell "the writer named a commit that does not exist" from "git was
#: unusable here" — and reporting the second as the first would put a false
#: accusation in an escalation. The stderr text is the only discriminator git
#: offers, so it is the one used, and anything it does not match degrades to
#: UNRESOLVABLE rather than to a clean miss.
_NOT_A_VALID_OBJECT_RE: re.Pattern[str] = re.compile(
    r'not a valid object name', re.IGNORECASE,
)


def make_commit_probe(repo_root: Path | str) -> Callable[[str], bool | None]:
    """Build a ``probe(sha) -> bool | None`` backed by *repo_root*'s git objects.

    ``True`` the sha resolves to a commit, ``False`` git says no such object,
    ``None`` git could not answer (not a repository, binary missing, timeout,
    any other non-zero exit). NEVER raises.

    Rooted at *repo_root*'s resolved git top level via the sibling guard's
    :func:`~middleware.recon_claim_verification_guard._resolve_git_toplevel`, so
    a package subdirectory probes the whole repository rather than nothing.

    ``cat-file -e <sha>^{commit}`` (not ``rev-parse``) is the check: the
    ``^{commit}`` peel means a sha that names a blob or a tree — or an
    abbreviation that is ambiguous — is a miss rather than a spurious hit, and
    ``-e`` keeps the output empty on success.

    NOTE the return type differs from
    :func:`~middleware.recon_claim_verification_guard.make_source_and_history_probe`,
    which fails OPEN to ``True`` on a git error. That probe DROPS a candidate on
    a False, so a hiccup must not manufacture a fabrication flag. This one only
    labels, so its errors resolve to ``None`` -> ``'unverifiable'`` -> tagged.
    """
    resolved_root = _resolve_git_toplevel(Path(repo_root))

    def probe(sha: str) -> bool | None:
        try:
            result = subprocess.run(
                ['git', 'cat-file', '-e', f'{sha}^{{commit}}'],
                cwd=resolved_root,
                timeout=_GIT_PROBE_TIMEOUT_SECS,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning(
                'completion_claim_gate: git cat-file failed for sha=%r under %s '
                '— commit existence is UNRESOLVABLE: %s',
                sha, resolved_root, exc,
            )
            return None

        if result.returncode == 0:
            return True

        stderr = (result.stderr or '').strip()
        if _NOT_A_VALID_OBJECT_RE.search(stderr):
            return False

        logger.warning(
            'completion_claim_gate: git cat-file errored (exit=%d) for sha=%r '
            'under %s — commit existence is UNRESOLVABLE: %s',
            result.returncode, sha, resolved_root, stderr,
        )
        return None

    return probe


def make_registry_commit_probe(
    project_roots: Mapping[str, str],
) -> Callable[[str, str | None], bool | None]:
    """Build a ``probe(sha, claimed_project) -> bool | None`` over every registered repo.

    A sha is a near-globally-unique id, like a ``tkt_`` id, so the claimed
    project's repository is only the first place to look; the rest of the
    registry follows in order. ``True`` when any registered repository has the
    commit. ``False`` only when the claimed project is registered AND every
    registered repository answered "no such object". ``None`` otherwise: an
    unregistered claimed project, or any repository that could not answer.
    Never raises. Why: docs/unverified-completion-claim-sweep-2026-08-11/
    investigation.md, Class C.
    """
    probes: dict[str, Callable[[str], bool | None]] = {}

    def _repo_probe(project: str) -> Callable[[str], bool | None]:
        if project not in probes:
            probes[project] = make_commit_probe(project_roots[project])
        return probes[project]

    def probe(sha: str, claimed_project: str | None) -> bool | None:
        claimed_is_registered = claimed_project in project_roots
        # A stable sort: the claimed project first, then registry order.
        search_order = sorted(project_roots, key=lambda p: p != claimed_project)
        every_repo_answered_absent = True
        for project in search_order:
            answer = _repo_probe(project)(sha)
            if answer is True:
                return True
            if answer is None:
                every_repo_answered_absent = False
        if claimed_is_registered and every_repo_answered_absent:
            return False
        return None

    return probe


# --------------------------------------------------------------------------- #
# Operator-facing escalation
# --------------------------------------------------------------------------- #
#
# Filed through ``middleware/_folded_escalation`` into the project's own queue.
# The recon_report filer is NOT usable here: it silently DROPS findings when no
# Stage-2 run is active, and an episode arrives at arbitrary times, so a gate
# that filed through it would go quiet exactly when nothing else is watching.
# Anchors must be unique across filers — see that module's docstring.
_ANCHOR_PREFIX: str = 'unverified-claim'
_AGENT_ROLE: str = 'fused-memory/completion-claim-gate'
_CATEGORY: str = 'unverified_completion_claim'


def emit_unverified_claim_escalation(
    project_root: str | None,
    flag: dict[str, Any],
) -> str | None:
    """File an ``unverified_completion_claim`` escalation for *flag* (INV-4).

    Returns the escalation id — freshly filed, or the id of an already-open
    escalation for this ``(project_root, ref)`` (dedup) — or ``None`` when
    filing is impossible or fails.

    Call it only once the service has accepted the write, as
    ``server/tools.py::create_mcp_server``'s ``_report_unverified_claims``
    does: the record it files tells the operator the write was ingested.

    NEVER raises. The write is already ingested and tagged by the time this
    runs, so escalation is purely ADDITIVE: every failure mode degrades to
    ``None`` plus a log line rather than changing the write's outcome.

    The tag alone is not enough. It labels the corpus, but nothing routinely
    reads the corpus hunting for tags — without a queued record the finding
    lives only in a WARNING line, which is how the motivating incident went
    unnoticed long enough to matter in the first place.

    The anchor is per-REF rather than per-project (the markup sibling's choice):
    two different false claims are two different findings and each deserves its
    own record, while a writer repeating the SAME claim collapses onto the one
    open escalation instead of minting a new one per write.
    """
    entries = (flag or {}).get('claims') or []
    if not entries:
        return None
    ref = str(entries[0].get('ref') or '').strip()
    if not ref:
        return None
    anchor = f'{_ANCHOR_PREFIX}-{ref}'

    detail = '\n'.join(
        [f'project_root={project_root!r}', '']
        + [
            line
            for entry in entries
            for line in (
                f'- subject={entry.get("subject")!r} ref={entry.get("ref")!r} '
                f'kind={entry.get("kind")!r} project_id={entry.get("project_id")!r}',
                f'  verdict={entry.get("status")!r} observed={entry.get("observed")!r}',
                f'  claimed: {entry.get("text")!r}',
            )
        ]
        + [
            '',
            'A write was ingested carrying a completion claim that the live '
            'authority CONTRADICTS (verdict=mismatch) or could not confirm '
            '(verdict=unverifiable). It was TAGGED, not rejected: its Graphiti '
            "episode's source_description is prefixed '[unverified_claim] ' and "
            'its Mem0 record (or, for add_episode, every derived Mem0 fact) '
            "carries metadata['unverified_claim']=True, so what it stored is "
            'labelled at the point of harm.',
            '',
            'Check the claim against the authority named above. If it is false, '
            'the derived facts need correcting at the source — a tag marks them, '
            'it does not retract them. If it is true, the authority was stale or '
            'unreachable and the tag is the false positive; that is the cheap '
            'direction and needs no corpus repair.',
            '',
            'Task 3142 / PRD leaf pi owns this gate '
            '(fused_memory.services.completion_claim_gate); grep the server logs '
            "for 'completion_claim_gate.unverified' for the full set.",
        ]
    )

    return file_folded_escalation(
        project_root,
        anchor_task_id=anchor,
        agent_role=_AGENT_ROLE,
        category=_CATEGORY,
        # 'info', not 'blocking': nothing is stuck. The write landed, the
        # tag is on it, and this record exists so the claim gets checked —
        # filing it as blocking would put routine write-path noise in front
        # of work that genuinely cannot proceed.
        severity='info',
        summary=(
            f'unverified completion claim about {entries[0].get("subject")} '
            f'{ref} ({entries[0].get("status")}: '
            f'{entries[0].get("observed")!r})'
        ),
        detail=detail,
        suggested_action=(
            'check the claim against the named authority; if it is false, '
            'correct the derived facts at the source'
        ),
        logger=logger,
        log_label='completion_claim_gate',
        context=f'unverified claim about {ref!r}',
        # L0, not the house L1, for the reason pinned by
        # fused-memory/tests/test_completion_claim_gate.py::TestEmitUnverifiedClaimEscalation::test_the_filed_record_is_one_the_info_l0_router_converts_into_a_curator_task
        level=0,
    )
