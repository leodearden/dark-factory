"""Citation integrity for Stage-1 reconciliation (tasks 2978, 3108, 4818).

This module owns one invariant for the run in flight: **a cited memory id must
resolve.** It covers all three halves of that invariant *within the current
run* — structured recon-report citations, task-metadata citations, and (task
4818) the free-text PROSE citations that neither of those reaches — so there is
one owner rather than several mechanisms that can drift. The closed-run half
lives next door — see "Where this module stops" below.

Half 1 — recon-report citations (task 2978, hoisted in 2979).
``verify_cited_memories`` walks each finding's ``cited_memories`` list and
re-resolves every cited Mem0 id against the live store, so a finding's claim can
never be silently backed by an id that does not (or no longer) exist. Its stats
carry a caller-supplied ``stageN_`` prefix (``STAGE_STAT_PREFIX``, defaulting to
``stage1``) because ``BaseStage.run()`` merges them into the running stage's own
flat ``report.stats`` — for all three stages, not just Stage 1.

Half 2 — task-metadata citations (task 3108). ``find_citation_occurrences`` /
``find_live_citation_occurrences`` / ``repoint_metadata`` /
``repoint_tombstone_chain`` / ``repoint_task_citations`` find and rewrite live
pointers to a memory id that is about to be deleted, so a consolidation delete
repoints citations BEFORE the irreversible destruction rather than leaving
dangling pointers behind it. These run from the ``delete_memory`` MCP tool
handler's citation-repoint gate, NOT from ``MemoryConsolidator.run()``: the
consolidator never deletes from Python, so a sweep inside ``run()`` would
execute AFTER the delete and could only report damage. Their stats therefore
ride back on the ``delete_memory`` response under ``citation_repoint``: they
are tool-response stats, never merged into any stage report. The ``stage1_``
prefix on their scalar counters is that response's key spelling, kept for
compatibility with its consumers.

Half 3 — PROSE citations (task 4818), and the one half that only WARNS.
Halves 1 and 2 act on STRUCTURED citations: a finding's ``cited_memories``
list, or a task's metadata pointers. A finding's ``description`` and
``suggested_action`` are free text, and until 4818 a fabricated memory UUID
embedded *there* was resolved by nothing — the hoist 2979 performed widened the
structured guard to Stages 2 and 3, it did not widen it to prose. That gap was
real and had already cost: a fabricated id escaped recon Stage-2 run
``ab330f59`` into gate task 4423's description and needed a hand-written
hygiene note so a reader would not chase it.

``scan_prose_citations`` closes it. It scans exactly the two fields named by
``PROSE_CITATION_FIELDS``, locating candidates with ``_PROSE_UUID_RE`` and
confirming each through the ONE shape gate ``is_full_uuid``, then splits every
distinct id FOUR ways onto ``<stageN>_prose_*`` counters — resolves ->
``_prose_citations_verified``; absent WITH a deletion tombstone ->
``_prose_citations_tombstoned``; absent with NO tombstone ->
``_prose_phantom_citations``, the FABRICATED branch and the only one that logs
a warning; the point read or the tombstone probe faulting ->
``_prose_citation_verification_errors``. The tombstone branch is what carries
4818's near-miss specimen pair (fabricated and real ids differing only
mid-string) and the requirement that a warning fire only on the fabricated
branch of the three-way contract: a two-way found/not-found test would report
every deliberately-tombstoned memory as a phantom. The tombstone is evidence,
not a proof obligation: a probe that is missing, raising or ledger-less
degrades to the inconclusive counter rather than to a phantom, but an expired
(30-day TTL) or never-written tombstone still reads as absent, so the phantom
counter is a lower-confidence signal — see ``scan_prose_citations``' docstring
for the exact bound. It runs from ``BaseStage.run()`` on the same
``STAGE_STAT_PREFIX`` machinery as Half 1, so all three stages get it.

**It is WARN-ONLY, and that is load-bearing rather than merely cautious.** It
drops nothing, mutates no finding, and appends no ``citation_failures`` marker.
The reason is a false-positive class no regex can close: recon prose
legitimately names run_ids (4818's own charter cites Stage-2 run ``ab330f59``),
Graphiti edge and entity uuids, episode uuids, session ids and task uuids —
none of them Mem0 point ids, and every one of them answered ``None`` by
``get_memory_by_id``, which is Mem0/Qdrant-only. Half 1 can safely DROP a
phantom because ``cited_memories`` entries are by construction meant to be Mem0
ids; prose carries no such guarantee. So a false positive here costs one log
line and one counter, never a dropped claim and never a durable marker that
would make a legitimate finding read as unbacked in the journal.

**Where this module stops** (task 3065). All three halves above act on state
that is still in flight: ``verify_cited_memories`` drops phantom citations from
the CURRENT run's in-progress report, ``scan_prose_citations`` warns about that
same in-progress report's free text, and the repoint helpers rewrite live task
metadata at the moment of deletion. None of them can reach a finding whose
owning run already completed — that run's recon-report state is TTL-evicted (300s) and its
shadow rows are GC'd at quiescence, so within minutes the only surviving copy is
the journal's durable ``runs.stage_reports`` blob.

Repairing a citation *there* is ``reconciliation/citation_repair.py``. The
boundary is the run's lifetime, not the kind of defect: while a run is live this
module owns the invariant and ``citation_repair`` refuses (``run_still_live``);
once the run is closed, ``citation_repair.repair_memory_citation`` is the only
thing that can reach the finding, and it rewrites the journal blob. It reuses
this module's lookup primitive and its three-way found/absent/raised verdict on
purpose, so the two owners cannot disagree about what a backend timeout means.

**A tombstone is provenance, never a live pointer.** This is the one rationale
the rest of the module refers back to rather than restating.
``X_CITATION_TOMBSTONE_KEY`` records exist precisely to name a dead id (that is
what ``superseded_memory_id`` is *for*), so counting one as a citation would
make every already-repointed task an outstanding citer forever — and a retry
would rewrite ``superseded_memory_id`` to the survivor (destroying the
forwarding provenance), append a further record whose ``paths`` names ledger
internals rather than any real citation, and inflate the repoint count,
unbounded on every further pass. So the ledger is excluded both from detection
(``find_live_citation_occurrences``) and from the rewrite, which is what makes
a retried sweep idempotent instead of self-amplifying; only a *stale
destination* (``replacement_memory_id``) is carried forward, by
``repoint_tombstone_chain``.

These are small, single-purpose helpers in the ``reconciliation/`` convention
(cf. ``flag_dedup``/``task_filter``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, NamedTuple

from fused_memory.middleware.task_interceptor import interceptor_write_succeeded
from fused_memory.models.reconciliation import StageId
from fused_memory.reconciliation.task_filter import INACTIVE_TASK_STATUSES
from fused_memory.utils.validation import is_full_uuid

logger = logging.getLogger(__name__)

# Which ``stageN_`` prefix each stage's citation counters carry when
# ``BaseStage.run()`` merges them into that stage's flat ``report.stats``
# (task 2979). The verifier owns its own stat vocabulary, so the map lives
# beside the function that emits the names rather than in ``stages/base.py``.
STAGE_STAT_PREFIX: dict[StageId, str] = {
    StageId.memory_consolidator: 'stage1',
    StageId.task_knowledge_sync: 'stage2',
    StageId.integrity_check: 'stage3',
}

# The recon-stage caller identity the repoint writes are attributed to.
# Matches the `recon-stage-` prefix that recon_write_policy scopes on — see
# `task_interceptor.update_task`'s `is_recon_stage_write` predicate. (Symbol
# names, not file:line refs, on purpose: line numbers rot within a release.)
REPOINT_AGENT_ID = 'recon-stage-memory_consolidator'

# Tier-C (``x_``) metadata key holding the old->new forwarding records. The
# ``x_`` namespace is silently admitted by ``shared.task_metadata.parse_metadata``
# with no registration and no SchemaWarning, and
# ``recon_write_policy.is_terminal_annotation_add`` already blesses ``x_``
# annotation adds, so no blessed-key change is needed.
X_CITATION_TOMBSTONE_KEY = 'x_memory_citation_tombstones'

# The finding fields that count as PROSE (task 4818): free text a human reader
# will actually chase an id out of. Named once, module-level and public, so the
# scanner, its docstrings and the tests all agree on what "prose" means rather
# than each re-spelling the pair.
PROSE_CITATION_FIELDS: tuple[str, ...] = ('description', 'suggested_action')

# FINDER, not a gate (task 4818). The distinction matters for INV-5: a GATE
# answers "is this value a well-formed id?" and stays single-sourced at
# ``utils.validation.is_full_uuid`` (task 3132); a FINDER answers "where in this
# free text is something id-shaped?", takes a haystack rather than a candidate,
# and has no other implementation in the repo. ``is_full_uuid`` structurally
# cannot do this job — it is anchored on the WHOLE value and rejects even
# surrounding whitespace by design — so this pattern adds a locating capability
# without forking the shape authority: every candidate it extracts is confirmed
# through ``is_full_uuid`` before being admitted.
#
# The hex LOOKAROUNDS (not ``\b``) are load-bearing. ``\b`` sits between a word
# and a non-word character, so it fires happily inside a longer hex run and
# would extract a 36-char window out of the middle of a 40-hex-digit blob.
# ``(?<![0-9a-fA-F])`` / ``(?![0-9a-fA-F])`` reject exactly that, while still
# admitting an id preceded by a dash (``run-<uuid>``) or followed by a period.
_PROSE_UUID_RE = re.compile(
    r'(?<![0-9a-fA-F])'
    r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
    r'(?![0-9a-fA-F])'
)

# Ceiling on how many DISTINCT prose ids ONE call of ``scan_prose_citations``
# will resolve (reviewer finding, task 4818 amendment pass). The structured
# pass's fan-out is bounded by the model-emitted ``cited_memories`` list; the
# prose pass's is not — it is driven by arbitrary LLM free text, so a
# description naming 200 distinct uuid-shaped substrings would cost 200 serial
# point reads (plus up to 200 tombstone reads) on report assembly's critical
# path, for a WARN-ONLY diagnostic. The budget is per SCAN, not per run:
# ``stages/base.py::BaseStage.run`` makes one scan per stage, so a three-stage
# reconciliation run can resolve up to three times this many. That is intended,
# because what a pathological description stalls is ONE report's assembly. Ids
# past the ceiling are counted INCONCLUSIVE rather than silently dropped — "we
# did not establish anything about this id" is exactly what that counter
# already means — and the ceiling is logged ONCE per scan, so a pathological
# report is visible rather than merely slow.
MAX_PROSE_IDS_PER_SCAN: int = 200


def find_prose_uuids(finding: Any) -> dict[str, list[str]]:
    """Locate every distinct UUID-shaped substring in *finding*'s prose.

    Returns an insertion-ordered ``{lowercase_uuid: [field_name, ...]}`` map:
    one key per DISTINCT id, whose value lists the ``PROSE_CITATION_FIELDS``
    it appeared in, in field order, without duplicates. An id repeated three
    times inside one description is one key with one field name — the caller
    counts CLAIMS, not occurrences.

    **Why field-scoped rather than a whole-finding walk.** Only ``description``
    and ``suggested_action`` are the free text a human reader chases an id out
    of. ``cited_memories`` is the STRUCTURED half's territory
    (``verify_cited_memories``), and re-scanning it here would double-report
    the same claim through two different mechanisms with two different
    remedies. The identity fields (``finding_id``, ``task_id``) are uuid-shaped
    by construction and are not citations at all, so scanning them would
    manufacture a phantom out of every finding's own name.

    **Why the id is lowercased.** Casing is a rendering choice, not a different
    identifier — the rationale ``is_full_uuid``'s docstring already gives.
    Mem0 point ids are ``uuid4()``-rendered lowercase, so normalising an
    uppercase rendering can only AVOID a false phantom (an id that would
    otherwise resolve to nothing purely because of its spelling), never create
    one.

    Pure and total: never mutates *finding*, and never raises. A non-dict, a
    finding missing both keys, and a field holding ``None``/an int/a list all
    yield ``{}`` — a malformed entry degrades rather than aborting a scan
    mid-report.
    """
    if not isinstance(finding, dict):
        return {}
    found: dict[str, list[str]] = {}
    for field_name in PROSE_CITATION_FIELDS:
        value = finding.get(field_name)
        if not isinstance(value, str):
            continue
        for match in _PROSE_UUID_RE.finditer(value):
            memory_id = match.group(0).lower()
            # Belt-and-braces, and the reason the ONE shape authority stays on
            # this path: the finder locates, ``is_full_uuid`` decides.
            if not is_full_uuid(memory_id):
                continue
            fields = found.setdefault(memory_id, [])
            if field_name not in fields:
                fields.append(field_name)
    return found


def _known_non_mem0_ids(finding: Any, run_id: str | None = None) -> set[str]:
    """Lowercased ids this finding has ALREADY declared are not Mem0 point ids.

    The prose scan resolves through ``get_memory_by_id``, which is
    Mem0/Qdrant-only, so any id that is known by CONSTRUCTION not to be a Mem0
    point id resolves to ``None``, finds no Mem0 tombstone, and would be
    reported as a fabrication. Three such classes are knowable for free, from
    the finding itself and the caller's own ``run_id``:

    - **a non-mem0 STRUCTURED citation.** :func:`verify_cited_memories`
      deliberately skips ``store != 'mem0'`` entries because resolving a
      graphiti edge uuid through a Mem0 point read "would return not-found for
      EVERY graphiti citation and false-flag legitimate graph evidence as a
      phantom". Recon findings routinely name the same graphiti edge/entity
      uuid in BOTH ``cited_memories`` and the prose, so without this the two
      halves would disagree about the same id on the same finding — one
      deliberately declining to judge it, the other calling it fabricated. The
      counter-evidence is sitting in the finding; use it.
    - **the finding's own identity** (``finding_id``, ``task_id``), which is
      uuid-shaped by construction and is not a citation at all.
      :func:`find_prose_uuids` already refuses to SCAN those fields, but a
      description that quotes its own finding id in prose reaches here anyway.
    - **the run in flight** (``run_id``), for the same reason — 4818's own
      charter cites Stage-2 run ``ab330f59`` in prose.

    Deliberately NOT a counter, mirroring the structured half: that pass skips
    a non-mem0 entry silently too, counting it neither verified nor dropped nor
    errored. A skip here is an exclusion, not a fault — nothing was attempted,
    so there is nothing to report.

    This is a BOUNDED reduction of the acknowledged false-positive class, not
    an attempt to close it by regex. Episode uuids, session ids and every other
    non-Mem0 uuid a description can name remain unbounded and unknowable from
    the finding, which is why the pass stays warn-only.

    Pure and total: a non-dict finding, a malformed ``cited_memories``, and a
    non-str id all yield no entry rather than raising.
    """
    excluded: set[str] = set()
    if isinstance(run_id, str) and run_id:
        excluded.add(run_id.lower())
    if not isinstance(finding, dict):
        return excluded
    for identity_field in ('finding_id', 'task_id'):
        value = finding.get(identity_field)
        if isinstance(value, str) and value:
            excluded.add(value.lower())
    # Guard the ITERATION, not just the truthiness: ``or []`` rescues a falsy
    # value (None, [], 0) but hands a truthy NON-ITERABLE (e.g.
    # ``{'cited_memories': 5}``) straight to ``for``, raising TypeError out of
    # this helper — and out of ``scan_prose_citations`` and ``BaseStage.run``
    # above it — which contradicts the "pure and total" contract this
    # docstring states (reviewer finding, task 4818 amendment pass). A ``str``
    # is iterable and so never raised here, but it is not a citation list
    # either; admitting only list/tuple makes the accepted shape explicit
    # instead of relying on every rejected shape happening to be iterable.
    cited = finding.get('cited_memories')
    for entry in cited if isinstance(cited, (list, tuple)) else ():
        if not isinstance(entry, dict) or entry.get('store') == 'mem0':
            # A mem0-store citation is the STRUCTURED half's business and must
            # NOT be excluded here: a phantom just dropped from
            # ``cited_memories`` that is still named in the prose is a real,
            # separate fact (see ``BaseStage.run()``'s ordering comment).
            continue
        memory_id = entry.get('memory_id')
        if isinstance(memory_id, str) and memory_id:
            excluded.add(memory_id.lower())
    return excluded


def _tombstone_wiring_gap(memory_service: Any) -> str | None:
    """Why *memory_service* cannot answer the tombstone probe, or ``None``.

    Returns ``'reader_unavailable'`` when it has no
    ``get_mem0_deletion_tombstone`` at all, ``'ledger_unavailable'`` when the
    reader exists but no ``recon_ledger`` is wired, and ``None`` when the probe
    is usable. Both gaps are WIRING conditions rather than data conditions, so
    they hold for every id a scan meets, and neither may collapse the four-way
    split into a two-way one — see the asymmetry comment on
    :func:`scan_prose_citations`' miss branch.

    It checks USABILITY, not merely PRESENCE (reviewer finding, task 4818
    amendment pass). ``MemoryService.get_mem0_deletion_tombstone`` is
    documented and implemented as "fail-safe throughout": it returns ``None``
    — never raises — on a raising ledger read, an undecodable payload, AND
    when no ledger is wired at all. So on a ``recon_ledger_enabled=False``
    deployment (a SUPPORTED production config, not a misconfiguration) the
    reader would answer ``None`` for every id on earth, INDISTINGUISHABLE by
    return value from "no tombstone exists", and a presence-only check would
    manufacture a phantom out of every miss. Mirroring the reader's OWN guard
    — ``getattr(self, 'recon_ledger', None)`` — is what makes the degradation
    land on the inconclusive counter instead.
    """
    if getattr(memory_service, 'get_mem0_deletion_tombstone', None) is None:
        return 'reader_unavailable'
    if getattr(memory_service, 'recon_ledger', None) is None:
        return 'ledger_unavailable'
    return None


class MemoryLiveness(StrEnum):
    """What one ``get_memory_by_id`` point read says about a memory id."""

    LIVE = 'live'
    ABSENT = 'absent'
    INCONCLUSIVE = 'inconclusive'


class LivenessVerdict(NamedTuple):
    outcome: MemoryLiveness
    error_type: str | None


async def resolve_memory_liveness(
    memory_service: Any,
    project_id: str,
    memory_id: Any,
) -> LivenessVerdict:
    """Resolve one Mem0 id to LIVE / ABSENT / INCONCLUSIVE. Never raises.

    The single home of the verdict over ``MemoryService.get_memory_by_id``'s
    three documented outcomes: a truthy record is LIVE, ``None`` is ABSENT, and
    a RAISED lookup is INCONCLUSIVE carrying the exception's type name. A raised
    backend error is 'unknown', not 'absent' — reading it as absence would drop
    a live citation on a sick store, which is itself the silent-fail every
    caller exists to prevent. Every caller asking "does this cited memory id
    still resolve?" goes through here, so none can disagree about a timeout.
    """
    try:
        record = await memory_service.get_memory_by_id(project_id, memory_id)
    except Exception as exc:  # unknown is a verdict, not a crash
        return LivenessVerdict(MemoryLiveness.INCONCLUSIVE, type(exc).__name__)
    if record:
        return LivenessVerdict(MemoryLiveness.LIVE, None)
    return LivenessVerdict(MemoryLiveness.ABSENT, None)


def _memo_key(memory_id: Any) -> Any:
    """Lowercase for an ``is_full_uuid`` id, *memory_id* verbatim otherwise."""
    return memory_id.lower() if is_full_uuid(memory_id) else memory_id


def make_memory_resolver(
    memory_service: Any,
    project_id: str,
) -> Callable[[Any], Awaitable[LivenessVerdict]]:
    """Build a per-RUN memoised three-way resolver for a Mem0 point id.

    Returns an async callable answering a :class:`LivenessVerdict` for a
    ``memory_id`` — LIVE / ABSENT / INCONCLUSIVE, read through
    :func:`resolve_memory_liveness`, the single home of that verdict over
    ``memory_service.get_memory_by_id(project_id, memory_id)`` (the
    no-silent-fail raw Qdrant point read). This factory adds only the memo.

    **Why a shared factory rather than a closure per caller.**
    ``citation_repair.py``'s header already states it reuses this module's
    found/``None``/raised branching "so the two halves cannot disagree about
    what a backend timeout means"; a THIRD in-module copy — one inside
    ``verify_cited_memories`` and one inside ``scan_prose_citations`` — would
    reintroduce exactly that drift, in the one place where the two halves are
    most expected to agree.

    **PUBLIC because the sharing is cross-module.** Both passes take an
    optional ``resolve=``, and ``BaseStage.run()`` builds ONE resolver and
    hands it to both, so the memo spans the whole report rather than one pass
    (reviewer finding, task 4818 amendment pass). Sharing the factory but not
    the INSTANCE left the drift only half-closed: two independent memos meant
    an id that is both structurally cited and named in the prose of the same
    report cost two point reads per stage run, on the critical path, for all
    three stages — and the two reads could straddle a concurrent delete and
    yield contradictory verdicts for the same id in the same report. One
    instance makes the two passes agree by construction rather than by
    coincidence of timing.

    Each distinct id is resolved AT MOST ONCE per resolver: an id cited by N
    findings — in either pass — costs one point read, not N.
    ``get_memory_by_id`` is a network round trip on the stage's critical path
    and task 2979 put the structured pass on ALL THREE stages, so the
    repeat-citation case is three times as common as it was.

    The memo is keyed on the lowercase rendering of an ``is_full_uuid`` id, so
    a mixed-case id cited structurally and named in prose (which
    :func:`find_prose_uuids` lowercases) is read once and cannot get two
    verdicts. That is sound because Qdrant resolves a canonical UUID point id
    case-insensitively, pinned live by
    ``tests/test_mem0_qdrant_integration.py::TestUuidPointIdCasing``. Every
    other value is keyed verbatim, because that equivalence is established only
    for the canonical shape. The backend always receives the caller's own
    spelling.

    The memo is scoped to the RUN, never module-level: a longer-lived cache
    would reintroduce exactly the stale-read TOCTOU these passes exist to
    close. Caching the INCONCLUSIVE verdict too is deliberate — a backend that
    just failed for this id will almost certainly fail again within the same
    assembly, and re-raising it per citation only hammers a sick store while
    producing the identical marker.
    """
    resolution_cache: dict[Any, LivenessVerdict] = {}

    async def _resolve(memory_id: Any) -> LivenessVerdict:
        key = _memo_key(memory_id)
        cached = resolution_cache.get(key)
        if cached is not None:
            return cached
        verdict = await resolve_memory_liveness(memory_service, project_id, memory_id)
        resolution_cache[key] = verdict
        return verdict

    return _resolve


async def verify_cited_memories(
    findings: list[dict[str, Any]],
    memory_service: Any,
    project_id: str,
    *,
    stat_prefix: str = 'stage1',
    resolve: Callable[[Any], Awaitable[tuple[str, str | None]]] | None = None,
) -> dict[str, int]:
    """Verify each finding's cited Mem0 memories still resolve; drop phantoms.

    For every ``cited_memories`` entry, resolve its ``memory_id`` via
    ``memory_service.get_memory_by_id(project_id, memory_id)`` (the
    no-silent-fail raw Qdrant point read):

    - resolves (truthy record) -> KEEP the citation and count it verified;
    - genuine not-found (``None``) -> DROP it from ``cited_memories`` and append
      a ``{memory_id, store, reason: 'memory_not_found'}`` marker to the
      finding's ``citation_failures`` list, so the phantom claim is surfaced
      rather than silently retained.

    Only ``store == 'mem0'`` entries carrying a truthy ``memory_id`` are
    resolved. ``store == 'graphiti'`` citations (and any malformed/id-less
    entries) are left UNTOUCHED and never looked up: ``get_memory_by_id`` is a
    Mem0/Qdrant-only point read, so graphiti-store verification is intentionally
    out of scope (it would need a different graph primitive and would otherwise
    false-flag every graphiti citation as a phantom).

    Mirrors ``standing_decision_writer.resolve_evidence_refs``'s found/None
    branching.

    Returns three counters for the calling stage's ``report.stats``, named
    ``<stat_prefix>_phantom_citations_dropped`` / ``_citations_verified`` /
    ``_citation_verification_errors``. ``stat_prefix`` is caller-supplied
    because ``BaseStage.run()`` runs this pass for EVERY stage and merges the
    result into that stage's own flat stats block, where an unprefixed (or
    wrongly-prefixed) name would collide across stages — pass
    ``STAGE_STAT_PREFIX[stage_id]``. It defaults to ``'stage1'`` so the
    Stage-1 key names, and every consumer and assertion pinned to them, stay
    byte-identical to the task-2978 shape.

    All three keys are ALWAYS present in the dict THIS function returns, on
    every path, so a caller merging it into ``report.stats`` never needs a
    ``.get(..., 0)`` fallback. Scoped deliberately to this return value rather
    than to "every ``StageReport``": whether a given report carries the triple
    is ``BaseStage.run()``'s contract, not this function's — see the
    zeroed-triple stamp on its ``start_report_failed`` early return, which is
    what makes the report-level claim hold on the one path that never calls
    this function at all.

    Each distinct ``memory_id`` is resolved AT MOST ONCE: outcomes are memoised
    in the resolver's cache, so an id cited by N findings costs one point read,
    not N. The counters are unaffected — they count CITATIONS, not lookups, so
    a memoised hit increments exactly as a fresh one does.

    ``resolve`` lets the caller supply that memoised resolver instead of this
    function building its own, so ONE memo can span both halves of the
    invariant — ``BaseStage.run()`` shares a single
    :func:`make_memory_resolver` instance with :func:`scan_prose_citations`, so
    an id that is both structurally cited and named in the prose of the same
    report costs one point read rather than two, and the two passes cannot
    reach contradictory verdicts by straddling a concurrent delete. It defaults
    to ``None`` (build a private one) so every standalone caller keeps the
    task-2978 behaviour unchanged.
    """
    # Why re-verify at all, at report-assembly time? Two root causes this pass
    # closes that a cite-time check cannot:
    #   (1) The LLM stage hallucinating/typo-ing an id: the structured-output
    #       JSON fallback (BaseStage.run builds items_flagged straight from the
    #       model's flagged_items) bypasses recon_report.cite_memory's existence
    #       check entirely, so a fabricated id reaches cited_memories unchecked.
    #   (2) Citing an id whose queued add_memory write later FAILED: a TOCTOU
    #       the cite-time-only check structurally cannot catch (it validates at
    #       cite-time, not at report-assembly-time). This run()-time
    #       re-verification is the only check that closes it.
    # Bind the three prefixed key names once, so the increment sites below stay
    # as readable as the hard-coded literals they replace.
    dropped_key = f'{stat_prefix}_phantom_citations_dropped'
    verified_key = f'{stat_prefix}_citations_verified'
    errors_key = f'{stat_prefix}_citation_verification_errors'
    stats = {dropped_key: 0, verified_key: 0, errors_key: 0}

    _resolve = resolve or make_memory_resolver(memory_service, project_id)

    for finding in findings:
        cited = finding.get('cited_memories') or []
        if not cited:
            # Nothing to verify — leave the finding ENTIRELY untouched. In
            # particular, do NOT add an empty ``cited_memories`` key to a finding
            # that never carried one: this pass runs over every flagged finding,
            # and mutating citation-less findings would surprise unrelated
            # consumers (and their tests).
            continue
        kept: list[Any] = []
        for entry in cited:
            # Skip anything we cannot — or must not — resolve, preserving it
            # verbatim and never counting it verified/dropped/errored:
            #   * a non-dict entry (malformed);
            #   * a dict with no truthy memory_id (nothing to look up);
            #   * a non-mem0-store citation. get_memory_by_id is Mem0/Qdrant-only
            #     (a raw point-id read), so resolving a graphiti edge uuid through
            #     it would return not-found for EVERY graphiti citation and
            #     false-flag legitimate graph evidence as a phantom.
            if (
                not isinstance(entry, dict)
                or entry.get('store') != 'mem0'
                or not entry.get('memory_id')
            ):
                kept.append(entry)
                continue
            memory_id = entry.get('memory_id')
            store = entry.get('store')
            outcome, error_type = await _resolve(memory_id)
            if outcome is MemoryLiveness.INCONCLUSIVE:
                # Unknown is not absent (resolve_memory_liveness): KEEP the
                # citation and surface the uncertainty via a marker.
                kept.append(entry)
                finding.setdefault('citation_failures', []).append(
                    {
                        'memory_id': memory_id,
                        'store': store,
                        'reason': 'verification_error',
                        'error_type': error_type,
                    },
                )
                stats[errors_key] += 1
                continue
            if outcome is MemoryLiveness.LIVE:
                kept.append(entry)
                stats[verified_key] += 1
            else:
                finding.setdefault('citation_failures', []).append(
                    {'memory_id': memory_id, 'store': store, 'reason': 'memory_not_found'},
                )
                stats[dropped_key] += 1
        finding['cited_memories'] = kept
    return stats


async def scan_prose_citations(
    findings: list[dict[str, Any]],
    memory_service: Any,
    project_id: str,
    *,
    stat_prefix: str = 'stage1',
    run_id: str | None = None,
    resolve: Callable[[Any], Awaitable[tuple[str, str | None]]] | None = None,
    log: logging.Logger | None = None,
) -> dict[str, int]:
    """WARN-ONLY prose half of the citation invariant (task 4818).

    Scans each finding's free text (``PROSE_CITATION_FIELDS``) for
    UUID-shaped substrings via :func:`find_prose_uuids` and resolves each
    DISTINCT id, splitting the outcome FOUR ways:

    - resolves -> ``<stat_prefix>_prose_citations_verified``;
    - absent WITH a deletion tombstone -> ``<stat_prefix>_prose_citations_tombstoned``
      (a deliberate reap is provenance, not a fabrication — benign, no warning);
    - absent with NO tombstone -> ``<stat_prefix>_prose_phantom_citations``,
      the FABRICATED branch, and the only one that logs a WARNING;
    - the point read raised, OR the tombstone probe was unavailable/raised ->
      ``<stat_prefix>_prose_citation_verification_errors`` (a backend error is
      "unknown", not "absent" — inconclusive, and warned as inconclusive rather
      than as fabrication).

    That last branch swallows a broken tombstone probe DELIBERATELY, and is the
    opposite of ``server/tools.py::get_memory_by_id``, which degrades a failed
    probe to "no tombstone". There the probe can only ADD information to an
    answer that is already correct; here it is the ONLY discriminator between
    the benign and fabricated branches, so degrading it would manufacture a
    false phantom out of every deliberately-reaped memory.

    **How strong that discriminator actually is** — stated precisely, because
    the honest bound is narrower than "no false phantoms" and an operator
    reading the counter needs to know which (reviewer finding, task 4818
    amendment pass). Three probe-side conditions are caught and degrade to
    INCONCLUSIVE: a reader that is missing, a reader that raises, and a reader
    whose ledger is not wired (``recon_ledger is None``, i.e. the supported
    ``recon_ledger_enabled=False`` deployment). That last check exists because
    ``MemoryService.get_mem0_deletion_tombstone`` is "fail-safe throughout" and
    NEVER raises — it returns ``None`` on a locked/corrupt ledger, on an
    undecodable payload and on no ledger at all — so a presence-only check
    would read those ``None``s as "no tombstone" and collapse the split anyway.
    The two wiring conditions (a missing reader, an unwired ledger) are
    per-scan facts warned ONCE per scan, and a raising reader is a per-read
    fault warned per id; either way every affected pair still lands on
    ``_prose_citation_verification_errors``.

    Two blind spots remain, and NEITHER is closable from here, because both are
    a readable ledger truthfully reporting no row:

    - a delete on a path that writes no tombstone leaves no row at all
      (``reconciliation/mem0_tombstone.py``'s module docstring lists which
      paths tombstone); and
    - a tombstoned delete older than
      :data:`~fused_memory.reconciliation.mem0_tombstone.MEM0_TOMBSTONE_TTL_DAYS`
      (30 days) has had its tombstone expire —
      ``get_mem0_deletion_tombstone``'s own docstring already says "a tombstone
      proves deliberate deletion; its absence does not prove the converse".

    So ``_prose_phantom_citations`` is a LOWER-CONFIDENCE signal, not a proof
    of fabrication, and it is a lower-confidence one on every deployment rather
    than only a degraded one. Which is precisely why the pass is warn-only: the
    remedy for a residual false positive is one log line a reader dismisses,
    not a dropped claim.

    **Why WARN-ONLY, and why it never mutates a finding.** The structured half
    (:func:`verify_cited_memories`) can safely DROP a phantom because
    ``cited_memories`` is a machine-readable claim whose entries are, by
    construction, meant to be Mem0 point ids. Prose is not. A recon finding's
    description legitimately names run_ids, Graphiti edge and entity uuids,
    episode uuids, session ids and task uuids — none of them Mem0 point ids,
    and every one of them answered ``None`` by ``get_memory_by_id``, which is
    Mem0/Qdrant-only. That false-positive class is unbounded and NO regex can
    close it, which is what makes warn-only mandatory rather than merely
    cautious: a false positive here costs one log line and one counter, never
    a dropped claim and never a durable ``citation_failures`` marker that
    would make a legitimate finding read as unbacked in the journal.
    ``citation_failures`` (task 2979) and ``citation_repairs`` (task 3065) are
    both left untouched, so the two halves stay separate.

    Counters count DISTINCT ``(finding, memory_id)`` pairs, never occurrences:
    a phantom named three times in one description is ONE phantom and ONE
    warning. They count CLAIMS, not lookups — the same distinction
    :func:`verify_cited_memories`' docstring already draws — so a memoised
    resolution increments exactly as a fresh one does.

    Ids the finding has ALREADY declared are not Mem0 point ids are skipped
    before the read and counted nowhere — see :func:`_known_non_mem0_ids` for
    the three classes and why a skip is an exclusion rather than a fault.

    ``resolve`` lets the caller supply the memoised resolver rather than this
    function building its own; ``BaseStage.run()`` shares ONE
    :func:`make_memory_resolver` instance with :func:`verify_cited_memories`,
    so an id both structurally cited and named in the prose of the same report
    costs one point read rather than two and cannot get two contradictory
    verdicts. It defaults to ``None`` (build a private one), so a standalone
    caller needs nothing new.

    At most :data:`MAX_PROSE_IDS_PER_SCAN` DISTINCT ids are resolved per call.
    Unlike the structured pass — whose fan-out is bounded by the model-emitted
    citation list — this one is driven by arbitrary free text, so the ceiling
    is what stops a pathological description stalling report assembly for a
    warn-only diagnostic. Ids past it land on the inconclusive counter (we
    declined to look, which establishes nothing) and the ceiling is logged
    ONCE per scan.

    All FOUR keys are ALWAYS present, on every path, so a caller merging them
    into ``report.stats`` never needs a ``.get(..., 0)`` fallback (the
    convention inherited verbatim from :func:`verify_cited_memories`' triple).
    A bare ``prose_phantom_citations: 0`` would be ambiguous between "we
    scanned and everything is clean" and "nothing was scannable"; reporting
    all four makes the zero self-explaining, and they sum to the number of
    distinct pairs CONSIDERED after exclusion (an over-ceiling pair counts
    inconclusive), so no separate denominator key is needed.

    ``stat_prefix`` is caller-supplied for the same reason the structured pass
    takes one: ``BaseStage.run()`` runs this for EVERY stage and merges the
    result into that stage's flat stats block, where an unprefixed name would
    collide across stages — pass ``STAGE_STAT_PREFIX[stage_id]``.

    Never raises: a malformed ``findings`` entry is skipped, and every backend
    fault is folded into the inconclusive counter.
    """
    log = log or logger

    # Bind the four prefixed key names once, mirroring verify_cited_memories'
    # dropped_key/verified_key/errors_key style, so the increment sites below
    # stay as readable as the hard-coded literals they replace.
    verified_key = f'{stat_prefix}_prose_citations_verified'
    tombstoned_key = f'{stat_prefix}_prose_citations_tombstoned'
    phantom_key = f'{stat_prefix}_prose_phantom_citations'
    errors_key = f'{stat_prefix}_prose_citation_verification_errors'
    stats = {verified_key: 0, tombstoned_key: 0, phantom_key: 0, errors_key: 0}

    _resolve = resolve or make_memory_resolver(memory_service, project_id)

    # Ceiling state for MAX_PROSE_IDS_PER_SCAN — see the constant for why the
    # prose pass needs one and the structured pass does not. Distinct ids, not
    # pairs: the memo means a repeat costs nothing, so the ceiling belongs on
    # the thing that actually issues reads.
    scanned_ids: set[str] = set()
    cap_logged = False

    tombstone_wiring_gap = _tombstone_wiring_gap(memory_service)
    wiring_gap_logged = False

    # Per-call memo of the tombstone probe, alongside the resolver's own memo
    # and keyed by the same ``_memo_key``, so a missing id named by N findings
    # costs ONE tombstone read as well as ONE point read. Keeping BOTH memoised
    # is what makes the per-finding counters and warnings independent of
    # lookup count.
    # Values: ('tombstoned', None) | ('absent', None) | ('inconclusive', <ExcTypeName>).
    tombstone_cache: dict[Any, tuple[str, str | None]] = {}

    async def _probe_tombstone(memory_id: Any) -> tuple[str, str | None]:
        key = _memo_key(memory_id)
        cached = tombstone_cache.get(key)
        if cached is not None:
            return cached
        try:
            tombstone = await memory_service.get_mem0_deletion_tombstone(
                project_id, memory_id,
            )
        except Exception as exc:
            outcome: tuple[str, str | None] = ('inconclusive', type(exc).__name__)
        else:
            outcome = ('tombstoned', None) if tombstone else ('absent', None)
        tombstone_cache[key] = outcome
        return outcome

    for finding in findings:
        # Skip a malformed entry rather than raising mid-scan, matching
        # ``repoint_task_citations``' ``if not isinstance(task, dict): continue``.
        # ``find_prose_uuids`` is already total, so this is belt-and-braces for
        # the ``finding.get('finding_id')`` read on the warn branch below.
        if not isinstance(finding, dict):
            continue
        _finding_id = finding.get('finding_id')
        _excluded = _known_non_mem0_ids(finding, run_id)
        for memory_id, fields in find_prose_uuids(finding).items():
            if memory_id in _excluded:
                # Known non-Mem0 by construction — see ``_known_non_mem0_ids``.
                # Skipped silently and counted nowhere, exactly as
                # ``verify_cited_memories`` skips a non-mem0 STRUCTURED
                # citation: nothing was attempted, so there is nothing to
                # report, and reporting it would put the two halves in
                # contradiction about the same id on the same finding.
                continue
            if memory_id not in scanned_ids:
                if len(scanned_ids) >= MAX_PROSE_IDS_PER_SCAN:
                    # Over the ceiling. Counted INCONCLUSIVE, never phantom: we
                    # declined to look, which establishes nothing either way.
                    stats[errors_key] += 1
                    if not cap_logged:
                        cap_logged = True
                        log.warning(
                            'reconciliation.prose_citation_scan_capped: the %s prose '
                            'scan of run_id=%s met more than %d distinct uuid-shaped '
                            'substrings in finding prose; the remainder are counted '
                            'INCONCLUSIVE and NOT resolved (first over-cap id=%s in '
                            'finding=%s)',
                            stat_prefix, run_id, MAX_PROSE_IDS_PER_SCAN, memory_id,
                            _finding_id,
                            extra={
                                'run_id': run_id,
                                'stat_prefix': stat_prefix,
                                'finding_id': _finding_id,
                                'memory_id': memory_id,
                                'cap': MAX_PROSE_IDS_PER_SCAN,
                            },
                        )
                    continue
                scanned_ids.add(memory_id)
            outcome, _error_type = await _resolve(memory_id)
            if outcome is MemoryLiveness.INCONCLUSIVE:
                # "Unknown", not "absent". Reporting this as a fabrication
                # would be a silent-fail in the loud direction: it asserts
                # something the read never established.
                #
                # It is logged for the same reason the inconclusive branch
                # below is, and the symmetry is the point (reviewer finding,
                # task 4818 amendment pass): this is the one branch where the
                # BACKEND is actually sick, so leaving it as an anonymous
                # counter — while its sibling logs loudly — would bury the only
                # case with an operational remedy. ``verify_cited_memories``
                # surfaces the same fault as a ``verification_error`` marker
                # carrying ``error_type``; warn-only cannot append a marker, so
                # the log line is where ``error_type`` has to survive.
                stats[errors_key] += 1
                log.warning(
                    'reconciliation.prose_citation_read_failed: could not resolve '
                    'memory_id=%s named in finding=%s field(s)=%s — the point read '
                    'FAILED (error_type=%s, run_id=%s); counted INCONCLUSIVE, NOT '
                    'reported as fabricated',
                    memory_id, _finding_id, ','.join(fields), _error_type, run_id,
                    extra={
                        'run_id': run_id,
                        'stat_prefix': stat_prefix,
                        'finding_id': _finding_id,
                        'fields': list(fields),
                        'memory_id': memory_id,
                        'error_type': _error_type,
                    },
                )
                continue
            if outcome is MemoryLiveness.LIVE:
                stats[verified_key] += 1
                continue

            # MISS. The tombstone is the sole discriminator between a
            # deliberate reap (benign) and a fabrication (worth warning), so
            # the probe runs ONLY here — guarded to the miss branch exactly as
            # ``server/tools.py::get_memory_by_id`` guards it, where it "never
            # runs on the hit branch".
            if tombstone_wiring_gap is not None:
                stats[errors_key] += 1
                # Warned lazily on the first affected miss, not before the
                # loop: a scan that never misses has no gap worth reporting.
                if not wiring_gap_logged:
                    wiring_gap_logged = True
                    log.warning(
                        'reconciliation.prose_citation_tombstone_unwired: the %s '
                        'prose scan of run_id=%s cannot read deletion tombstones '
                        '(reason=%s); every prose miss in this scan is counted '
                        'INCONCLUSIVE, NOT reported as fabricated (first affected '
                        'memory_id=%s in finding=%s)',
                        stat_prefix, run_id, tombstone_wiring_gap, memory_id,
                        _finding_id,
                        extra={
                            'run_id': run_id,
                            'stat_prefix': stat_prefix,
                            'reason': tombstone_wiring_gap,
                            'finding_id': _finding_id,
                            'memory_id': memory_id,
                        },
                    )
                continue
            probe, probe_reason = await _probe_tombstone(memory_id)
            if probe == 'tombstoned':
                stats[tombstoned_key] += 1
                continue
            if probe == 'inconclusive':
                # DELIBERATE ASYMMETRY with ``server/tools.py::get_memory_by_id``,
                # whose belt-and-braces handler degrades a failed probe to "no
                # tombstone". THERE the probe can only ADD information to an
                # answer that is already correct, so degrading loses detail but
                # tells no untruth ("a tombstone failure must never turn a
                # correct found:False into an {'error'}"). HERE the tombstone is
                # the ONLY thing separating a benign deliberate deletion from a
                # fabrication, so the same degradation would manufacture a false
                # phantom out of every GC'd memory — the exact two-way collapse
                # getting this split right is the whole point of avoiding. So it
                # degrades to INCONCLUSIVE instead, and does so loudly rather
                # than silently, per the repo's loud-over-silent norm.
                stats[errors_key] += 1
                log.warning(
                    'reconciliation.prose_citation_tombstone_inconclusive: could not '
                    'determine whether memory_id=%s named in finding=%s field(s)=%s was '
                    'deliberately deleted (reason=%s, run_id=%s); counted INCONCLUSIVE, '
                    'NOT reported as fabricated',
                    memory_id, _finding_id, ','.join(fields), probe_reason, run_id,
                    extra={
                        'run_id': run_id,
                        'stat_prefix': stat_prefix,
                        'finding_id': _finding_id,
                        'fields': list(fields),
                        'memory_id': memory_id,
                        'reason': probe_reason,
                    },
                )
                continue

            stats[phantom_key] += 1
            log.warning(
                'reconciliation.prose_phantom_citation: memory_id=%s named in '
                'finding=%s field(s)=%s resolves to nothing and has no deletion '
                'tombstone (run_id=%s); the citation is left UNTOUCHED (warn-only)',
                memory_id, _finding_id, ','.join(fields), run_id,
                extra={
                    'run_id': run_id,
                    'stat_prefix': stat_prefix,
                    'finding_id': _finding_id,
                    'fields': list(fields),
                    'memory_id': memory_id,
                },
            )
    return stats


# --------------------------------------------------------------------------- #
# Task-metadata citation scanning (task 3108)
# --------------------------------------------------------------------------- #


def find_citation_occurrences(metadata: Any, memory_id: str) -> list[str]:
    """Return a dotted/indexed path for EVERY occurrence of ``memory_id``.

    A pure, side-effect-free recursive walk over ``metadata``:

    - **dicts** are descended by key (``memory_hints`` -> ``memory_hints.x``);
    - **lists/tuples** are descended by index (``queries`` -> ``queries[0]``);
    - **strings** match on SUBSTRING containment, so an id embedded in free
      prose (``'see canonical entry <uuid> for ...'``) is found, not just a
      scalar whose whole value is the id;
    - **dict KEYS** are matched too, reported as ``<path>#key``. A uuid-keyed
      map (``{'x_cluster': {'<uuid>': 'note'}}``) is a plausible shape for the
      open Tier-C namespace, and a key-position citation dangles after a delete
      exactly as a value-position one does.

    Never mutates its input, and never raises on malformed input: a ``None``,
    a bare string, an int or a top-level list all return ``[]``.

    **Why this is a mechanical all-keys scan and not a known-field lookup.**
    Incident failure mode (1) was exactly a known-field/known-task
    enumeration: a hand-written pass found 3 of 8 citing tasks, and the 5 it
    missed included the pending/dispatchable ones — i.e. the ones that
    mattered, because they were still going to be dispatched against a dead
    pointer. The reflex fix ("just list the citation-bearing keys") is worse
    than it looks here: the known citation key names from that incident
    (``mem0_canonical_entry``, ``mem0_cluster_entries``,
    ``x_memory_write_caution``) are *reify-project* task-DB keys with ZERO
    occurrences in this repo, so an allowlist built from them would be
    empty-by-construction and would silently pass every delete. Metadata is
    ``extra='allow'`` with a wide-open Tier-C ``x_`` namespace, so the set of
    keys — or key POSITIONS — that may carry a citation is not knowable in
    advance. Scan everything instead.

    ``memory_id`` is matched in full. A truncated 8-char prefix therefore
    matches nothing, which is deliberate: two distinct UUIDs can share a
    prefix (the hazard the Stage-1 prompt warns about), and a prefix match
    would repoint an unrelated entry.
    """
    if not memory_id or not isinstance(memory_id, str):
        return []
    if not isinstance(metadata, dict):
        # A non-dict blob carries no addressable top-level keys. Returning []
        # (rather than raising) keeps the scan callable on whatever the task
        # backend hands back, including a missing/NULL metadata column.
        return []

    paths: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, str):
            if memory_id in node:
                paths.append(path)
            return
        if isinstance(node, dict):
            for key, value in node.items():
                child = f'{path}.{key}' if path else str(key)
                # A citation can sit in KEY position as easily as in value
                # position, and a `#key` suffix keeps the two distinguishable
                # (a uuid-keyed entry whose value also mentions the id yields
                # both `x.<uuid>#key` and `x.<uuid>`).
                if memory_id in str(key):
                    paths.append(f'{child}#key')
                _walk(value, child)
            return
        if isinstance(node, (list, tuple)):
            for index, value in enumerate(node):
                _walk(value, f'{path}[{index}]')
            return
        # Any other scalar (int/float/bool/None) cannot contain a uuid.

    _walk(metadata, '')
    return paths


def find_live_citation_occurrences(metadata: Any, memory_id: str) -> list[str]:
    """Like :func:`find_citation_occurrences`, minus the tombstone ledger.

    Applies the module header's "a tombstone is provenance, never a live
    pointer" rule: ``X_CITATION_TOMBSTONE_KEY`` is dropped before scanning.

    The exclusion lives HERE, in a caller-facing wrapper, rather than inside
    :func:`find_citation_occurrences`: that function is a deliberately generic
    mechanical scanner, and its "the dead id survives ONLY in the labelled
    provenance slot" assertion is how the tombstone contract is proven. This
    wrapper is what "cites" means for the sweep and the gate — both must agree
    on it, or the gate demands a repoint the sweep then reports zero work for.
    """
    if not isinstance(metadata, dict):
        return find_citation_occurrences(metadata, memory_id)
    return find_citation_occurrences(
        {k: v for k, v in metadata.items() if k != X_CITATION_TOMBSTONE_KEY},
        memory_id,
    )


def repoint_tombstone_chain(
    tombstones: Any,
    old_id: str,
    new_id: str,
) -> list[dict[str, Any]]:
    """Forward each existing record's stale DESTINATION, and nothing else.

    A prior record forwarding ``A -> old_id`` would, left verbatim, park a
    dangling pointer in a field literally named ``replacement_memory_id`` — the
    exact harm this module prevents, merely relocated. So that slot is
    transitively repointed to ``new_id`` and the chain stays resolvable.

    Every other field is copied byte-identical, per the module header's
    provenance rule: ``superseded_memory_id`` MUST keep naming a dead id, so a
    wholesale :func:`repoint_metadata` pass over the ledger is exactly wrong —
    it would turn an ``old_id -> new_id`` record into a self-referential
    ``new_id -> new_id`` one.

    Pure: neither the list nor its records are mutated. Non-list input yields
    ``[]``, so a malformed/absent ledger degrades to "no prior records" rather
    than raising mid-sweep.
    """
    if not isinstance(tombstones, list):
        return []
    out: list[dict[str, Any]] = []
    for record in tombstones:
        if not isinstance(record, dict):
            # Preserve whatever is there rather than dropping it — this ledger
            # is provenance, and silently discarding an unrecognised record
            # would be the silent-fail this module exists to prevent.
            out.append(record)
            continue
        if record.get('replacement_memory_id') == old_id:
            forwarded = dict(record)
            forwarded['replacement_memory_id'] = new_id
            out.append(forwarded)
        else:
            out.append(dict(record))
    return out


def _deep_copy(node: Any) -> Any:
    """Structural deep copy over the same node kinds :func:`repoint_metadata`
    traverses, with no dependence on any id.

    Kept as its own walker rather than ``copy.deepcopy`` so the degenerate-input
    path shares the rewrite path's traversal shape exactly and cannot raise on
    an exotic leaf (leaves are returned as-is, never copied).
    """
    if isinstance(node, dict):
        return {key: _deep_copy(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_deep_copy(value) for value in node]
    if isinstance(node, tuple):
        return tuple(_deep_copy(value) for value in node)
    return node


def repoint_metadata(
    metadata: Any,
    old_id: str,
    new_id: str,
) -> tuple[Any, int]:
    """Rewrite every occurrence of ``old_id`` to ``new_id``; return ``(blob, count)``.

    Pure: the input is deep-copied, never mutated, so a caller whose
    subsequent write fails is left holding its original object rather than a
    half-rewritten one.

    Rewrite rules mirror :func:`find_citation_occurrences`'s match rules
    exactly, and the count is computed on the SAME traversal, so the two
    functions cannot drift apart:

    - a string equal to ``old_id`` becomes ``new_id``;
    - any other string gets ``str.replace(old_id, new_id)``, so an id embedded
      in free prose is repointed with the surrounding text preserved verbatim;
    - a dict KEY containing ``old_id`` is rewritten too, the dict rebuilt
      around it — UNLESS the rewritten key already exists in that same dict.
      A collision is left verbatim rather than collapsed: overwriting would
      silently drop one of two distinct entries, and leaving the doomed id in
      place instead keeps :func:`repoint_task_citations`' post-rewrite residual
      check able to see it and refuse the delete;
    - dicts and lists are descended; every other scalar is returned as-is.

    A string containing ``old_id`` more than once counts as ONE occurrence, to
    stay path-for-path consistent with the scanner (which reports one path per
    string, not one per byte offset). A rewritten key counts as one more.
    ``count`` is therefore rewrites-performed, not occurrences-present: a
    skipped collision is deliberately NOT counted, so it cannot read as done.

    Degenerate input is returned unchanged (deep-copied) with ``count == 0``,
    never raised on and never rewritten — matching
    :func:`find_citation_occurrences`, which returns ``[]`` rather than raising
    on a malformed id. In particular an empty ``old_id`` must NOT reach the
    rewrite path: ``''.replace('', x)`` inserts ``x`` between every character,
    which would silently corrupt every string in the blob.
    """
    if not isinstance(old_id, str) or not old_id or not isinstance(metadata, dict):
        # Nothing addressable to rewrite. Still deep-copy dict input so the
        # return value is never an alias of the caller's object.
        return (_deep_copy(metadata) if isinstance(metadata, dict) else metadata), 0

    count = 0

    def _rewrite(node: Any) -> Any:
        nonlocal count
        if isinstance(node, str):
            if old_id in node:
                count += 1
                return node.replace(old_id, new_id)
            return node
        if isinstance(node, dict):
            rebuilt: dict[Any, Any] = {}
            for key, value in node.items():
                target = key
                if isinstance(key, str) and old_id in key:
                    candidate = key.replace(old_id, new_id)
                    # Never collapse two entries into one. If the destination
                    # key already exists (here or already emitted), keep the
                    # original key verbatim: both values survive, the doomed id
                    # stays visible, and the caller's residual check refuses the
                    # delete rather than silently permitting a half-repoint.
                    if candidate not in node and candidate not in rebuilt:
                        target = candidate
                        count += 1
                rebuilt[target] = _rewrite(value)
            return rebuilt
        if isinstance(node, list):
            return [_rewrite(value) for value in node]
        if isinstance(node, tuple):
            return tuple(_rewrite(value) for value in node)
        return node

    return _rewrite(metadata), count


def is_concrete_memory_id(value: Any) -> bool:
    """Return True only for a well-formed canonical 36-char memory UUID.

    This is the mechanical guard against **incident failure mode (2)**. During
    the incident Stage 2 wrote a "correction" instructing dispatch to re-derive
    the canonical entry via ``search(query=...)``. Running that query live
    returned only superseded cluster members, routing dispatch straight back
    into the contradictory advice that consolidation existed to collapse. A
    forwarding pointer is only a pointer if it is a concrete id; prose that
    describes how to *find* an id is not one.

    Making UUID-shape a hard precondition — of both
    :func:`build_citation_tombstone` and the delete-side guard — turns "never
    emit a re-derive-via-search instruction" from a prose rule into a checkable
    one. The full-36-char requirement also aligns with the truncated-UUID
    hazard the Stage-1 prompt already warns about: an 8-char prefix is not a
    valid delete id and is not a valid forwarding pointer either.
    """
    # Shape comes from the ONE shared predicate (task 3132, INV-5); the
    # isinstance check folds in, since is_full_uuid already rejects non-str.
    # It also rejects a value that merely mentions a uuid in prose, and — unlike
    # the anchored regex this replaced — one with a trailing newline.
    return is_full_uuid(value)


def build_citation_tombstone(
    superseded_id: str,
    replacement_id: str,
    paths: list[str],
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build the old->new forwarding record for ``X_CITATION_TOMBSTONE_KEY``.

    Written in the SAME ``update_task`` call as the repoint itself, so a task
    can never end up rewritten-but-unlabelled. It preserves the provenance the
    repoint would otherwise destroy — which id used to be cited, which id
    replaced it, exactly where, and in which run — while confining every
    remaining occurrence of the dead id to one explicitly-labelled field.

    Raises ``ValueError`` when ``replacement_id`` is not concrete
    (see :func:`is_concrete_memory_id`). This refusal is the point: a tombstone
    whose replacement is a search instruction would preserve the dangling
    pointer under a new name rather than close it.
    """
    if not is_concrete_memory_id(replacement_id):
        raise ValueError(
            'replacement_memory_id must be a concrete 36-char UUID, got '
            f'{replacement_id!r}. A search instruction (e.g. '
            "'re-derive ... via search(query=...)') is never an acceptable "
            'forwarding pointer — it re-derives to the superseded entries the '
            'consolidation was collapsing.'
        )
    return {
        'superseded_memory_id': superseded_id,
        'replacement_memory_id': replacement_id,
        'paths': list(paths),
        'run_id': run_id,
    }


async def repoint_task_citations(
    task_interceptor: Any,
    project_root: str,
    *,
    memory_id: str,
    replacement_id: str,
    run_id: str | None = None,
    tasks: list[Any] | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Repoint every LIVE task-metadata citation of ``memory_id``, before a delete.

    One task-tree snapshot yields both worklists, partitioned in Python by
    ``INACTIVE_TASK_STATUSES`` (``task_filter``'s ``{'done', 'cancelled'}``):

    - **non-terminal** citers are REPOINTED: their metadata is rewritten to
      ``replacement_id`` and a :func:`build_citation_tombstone` record is
      appended, in ONE ``update_task(..., metadata_mode='merge')`` write, so a
      task can never end up rewritten-but-unlabelled;
    - **terminal** citers are REPORTED into ``terminal_citations`` and never
      written. Rewriting a done task's record would falsify history, and
      ``recon_write_policy`` Gate 1 refuses recon-stage writes to terminal
      tasks anyway. Surfacing them keeps a terminal dangler visible instead of
      silent.

    ``tasks`` is that snapshot. A caller that has ALREADY read the task tree —
    the ``delete_memory`` citation gate, which must scan before it can decide a
    repoint is needed — passes its list in, so the gate and this sweep provably
    operate on one snapshot rather than two reads that can diverge between the
    "who cites this?" decision and the rewrite. When omitted, one unfiltered
    ``get_tasks(project_root)`` read is performed here. Either way it is a
    SINGLE unfiltered read rather than two status-filtered ones, so both
    worklists come from the same snapshot and pending tasks are guaranteed
    covered — the tasks the incident's manual pass missed were pending, i.e.
    still dispatchable, i.e. the ones that mattered.

    Per the module header's provenance rule, "cites" is
    :func:`find_live_citation_occurrences` (tombstone ledger excluded), and the
    rewrite runs over the same tombstone-free view — which is what makes a
    retry after a partial failure genuinely idempotent: an already-repointed
    task is not a citer, so it issues NO write, so the ledger cannot grow.
    Existing records are carried forward by :func:`repoint_tombstone_chain`,
    which forwards only a stale ``replacement_memory_id`` destination.

    Every rewrite is verified BEFORE its write: the blob the shallow merge will
    actually produce is re-scanned, and any surviving live occurrence of
    ``memory_id`` (a colliding uuid KEY, a top-level uuid key a merge cannot
    remove, any shape the rewriter does not handle) is recorded as a repoint
    FAILURE and the write is skipped. So "repointed" means checked, not
    assumed, and a blob that cannot be fully repointed is never half-written.

    Deliberate residual: a task carrying ONLY a stale tombstone destination
    (``replacement_memory_id == memory_id``) and no live citation is not a
    citer, so this sweep does not repair it. That is a provenance-chain
    degradation, not a live dispatch pointer — nothing reads it to decide what
    to do — and widening the citer definition to cover it would put a write
    back on the no-live-citer path and destroy the idempotency above.

    **Merge is shallow last-write-wins** (see ``update_task``'s
    ``metadata_mode`` contract): supplied keys overwrite wholesale and omitted
    keys are preserved. So the payload carries WHOLE top-level key values —
    repointing ``memory_hints.queries[0]`` resends the entire ``memory_hints``
    value, never a nested fragment, or the write would wipe its siblings. An
    explicit ``metadata_mode`` is mandatory rather than stylistic: a bare
    ``append=False`` metadata write is rejected by the backend
    (``_resolve_metadata_mode``) after the task-2180 metadata-wipe incident.

    Write success is read via ``interceptor_write_succeeded``, NOT try/except:
    interceptor gates REFUSE BY RETURNING ``{'success': False, 'error_type':
    ...}`` (e.g. ``recon_write_policy``'s ``ReconTerminalWriteRejected``) and
    never raise, so a truthy-dict check would mistake a rejection for a success
    and let the delete proceed.

    Error posture, deliberately asymmetric:

    - a **per-task** write failure (returned rejection, raised error, or a
      failed residual check) is tallied into ``unrepointed`` and the sweep
      continues, per the prevailing best-effort sweep convention
      (``stale_status_snapshot_edge_sweep``);
    - the **bulk** ``get_tasks`` read failure PROPAGATES. It means "unknown",
      and unknown must not be read as "no citations" when the caller is about
      to perform an irreversible delete — the caller fails closed on it.

    Known limitation: ``get_tasks`` defaults to a single tag, so a multi-tag
    project would need ``list_tags()`` aggregation. Out of scope here.

    Returns a stats dict whose keys are ALWAYS present, on every path. Scalar
    counters carry a HARD-CODED ``stage1_*`` prefix: that is the key spelling
    of the ``citation_repoint`` tool-response payload, kept for compatibility
    (``server/tools.py::_citation_repoint_gate`` reads
    ``stage1_citation_repoint_failures``). These stats are never merged into
    any stage's ``report.stats``. Unlike :func:`verify_cited_memories`, which
    takes a ``stat_prefix`` because ``BaseStage.run()`` merges its stats per
    stage, this sweep runs only from the ``delete_memory`` citation-repoint
    gate, so its prefix is fixed rather than parameterised. The detail LISTS
    (``terminal_citations``, ``unrepointed``) are consumed structurally by the
    delete gate and stay unprefixed.
    """
    log = log or logger
    stats: dict[str, Any] = {
        'stage1_citation_tasks_scanned': 0,
        'stage1_citations_repointed': 0,
        'stage1_citation_tasks_repointed': 0,
        'stage1_citation_repoint_failures': 0,
        'stage1_terminal_citations_reported': 0,
        'terminal_citations': [],
        'unrepointed': [],
    }

    if tasks is None:
        # Deliberately NOT wrapped: a failed bulk read must reach the caller so
        # it can refuse the delete rather than treat 'unknown' as 'nothing to do'.
        tasks_data = await task_interceptor.get_tasks(project_root)
        tasks = (tasks_data or {}).get('tasks') or []
    if not isinstance(tasks, list):
        return stats

    for task in tasks:
        if not isinstance(task, dict):
            continue
        stats['stage1_citation_tasks_scanned'] += 1
        metadata = task.get('metadata')
        # LIVE occurrences only: the tombstone ledger names dead ids by design,
        # so scanning it would make an already-repointed task a citer forever.
        paths = find_live_citation_occurrences(metadata, memory_id)
        if not paths or not isinstance(metadata, dict):
            # find_live_citation_occurrences only reports paths for a dict blob,
            # so the isinstance is redundant at runtime — it is the narrowing the
            # rewrite below needs to be provably safe rather than incidentally so.
            continue

        task_id = str(task.get('id'))
        status = task.get('status')

        if status in INACTIVE_TASK_STATUSES:
            stats['terminal_citations'].append(
                {'task_id': task_id, 'status': status, 'paths': paths},
            )
            stats['stage1_terminal_citations_reported'] += 1
            continue

        try:
            # Rewrite the LIVE half of the blob only (module header: a
            # tombstone is provenance, never a live pointer).
            live_view = {
                key: value
                for key, value in metadata.items()
                if key != X_CITATION_TOMBSTONE_KEY
            }
            repointed, count = repoint_metadata(live_view, memory_id, replacement_id)
            tombstone = build_citation_tombstone(
                superseded_id=memory_id,
                replacement_id=replacement_id,
                paths=paths,
                run_id=run_id,
            )
            # Existing tombstones must be resent: merge overwrites the key
            # wholesale, so omitting them would drop prior provenance. Each is
            # forwarded through repoint_tombstone_chain, which repoints ONLY a
            # stale replacement_memory_id destination — a prior record
            # forwarding to the id being deleted would otherwise park a
            # dangling pointer in a field literally named
            # replacement_memory_id, the exact harm this sweep prevents merely
            # relocated. superseded_memory_id, paths and run_id are preserved
            # byte-identical, so the appended record below is the only place
            # the collapsed hop is recorded and the ledger cannot grow on a
            # retry (a fully-repointed task is not a citer at all, so it never
            # reaches this branch).
            tombstones = repoint_tombstone_chain(
                metadata.get(X_CITATION_TOMBSTONE_KEY), memory_id, replacement_id,
            )
            tombstones.append(tombstone)

            # Send ONLY the top-level keys that actually changed, each as a
            # WHOLE value (shallow merge), so untouched keys are preserved by
            # omission rather than by round-tripping them through JSON.
            changed_top_level = {
                key: value
                for key, value in repointed.items()
                if value != metadata.get(key)
            }
            changed_top_level[X_CITATION_TOMBSTONE_KEY] = tombstones

            # VERIFY BEFORE WRITING, on the blob the shallow merge will
            # actually produce. Anything the rewriter could not reach — a uuid
            # KEY whose destination already exists, a TOP-LEVEL uuid key (merge
            # adds the new key but cannot delete the old one), any future shape
            # — still names the doomed id here. That is a repoint FAILURE, not
            # a success: report it and skip the write, so the gate refuses the
            # delete instead of landing it over a half-repointed blob.
            residual = find_live_citation_occurrences(
                {**metadata, **changed_top_level}, memory_id,
            )
            if residual:
                log.warning(
                    'citation repoint incomplete for task %s (%s -> %s): '
                    '%d occurrence(s) survive the rewrite at %s',
                    task_id, memory_id, replacement_id, len(residual), residual,
                )
                stats['stage1_citation_repoint_failures'] += 1
                stats['unrepointed'].append({
                    'task_id': task_id,
                    'status': status,
                    'paths': paths,
                    'error': (
                        f'{len(residual)} occurrence(s) of {memory_id} survive '
                        f'the rewrite at {residual}; no write was issued'
                    ),
                    'error_type': 'CitationResidualAfterRewrite',
                    'residual_paths': residual,
                })
                continue

            resp = await task_interceptor.update_task(
                task_id=task_id,
                project_root=project_root,
                metadata=json.dumps(changed_top_level),
                metadata_mode='merge',
                agent_id=REPOINT_AGENT_ID,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # best-effort per-task sweep
            log.warning(
                'citation repoint failed for task %s (%s -> %s): %s',
                task_id, memory_id, replacement_id, exc,
            )
            stats['stage1_citation_repoint_failures'] += 1
            stats['unrepointed'].append({
                'task_id': task_id,
                'status': status,
                'paths': paths,
                'error': str(exc),
                'error_type': type(exc).__name__,
            })
            continue

        if interceptor_write_succeeded(resp):
            stats['stage1_citation_tasks_repointed'] += 1
            stats['stage1_citations_repointed'] += count
        else:
            # A REFUSAL, not an exception — see the docstring.
            log.warning(
                'citation repoint rejected for task %s (%s -> %s): %s',
                task_id, memory_id, replacement_id, resp,
            )
            stats['stage1_citation_repoint_failures'] += 1
            stats['unrepointed'].append({
                'task_id': task_id,
                'status': status,
                'paths': paths,
                'error': (resp or {}).get('error') if isinstance(resp, dict) else None,
                'error_type': (
                    (resp or {}).get('error_type') if isinstance(resp, dict) else None
                ),
            })

    return stats
