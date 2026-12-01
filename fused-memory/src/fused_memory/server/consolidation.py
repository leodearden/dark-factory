"""Pure helpers for the ``consolidate_memories`` tool (task 3133).

Single home for the op's argument shape and (later leaves) its response
envelope construction.  Follows the :mod:`fused_memory.server.mem0_update_authz`
/ :mod:`fused_memory.server.markup_tripwire` precedent: ``server/tools.py``
registers its tools inside a closure, so a body written there would be
neither importable nor unit-testable, and these checks must be callable
without a running server, a service or an event loop.

Imports stay stdlib + :mod:`fused_memory.memory_metadata` /
:mod:`fused_memory.topic_slug` / :mod:`fused_memory.utils.validation` /
:mod:`fused_memory.models.enums` for exactly that reason; the config model is
imported for type checking only.

THE ONE VALIDATOR, TWO ARMS
---------------------------
:func:`validate_consolidate_args` serves both callers of this shape (PRD D6 —
one fact, one home).  ``limits=None`` selects the OP arm, taken by
``server/tools.py::consolidate_memories``.  Passing a :class:`ProposalLimits`
selects the PROPOSAL arm, which callers reach through
:func:`validate_proposal_args`: ``server/tools.py::propose_consolidation`` at
the emit boundary — so the LLM that wrote a mis-shaped claim fixes it in-turn
— and task delta's executor when it re-checks an aged ledger row whose limits
have since moved (PRD B7).  The id, topic and arm rules are therefore checked
once, in one place, rather than re-typed per caller.  That executor
(``reconciliation/consolidation_auto_executor.py``) reads the refusal through
:func:`proposal_shape_codes`, which names it as structured codes built from
the same rule helpers rather than by parsing the error string.

``reconciliation/consolidation_auto.py::evaluate_auto_predicate`` deliberately
calls NONE of this: PRD C2 makes the benign codes the emit boundary's business,
and the predicate re-derives none of them.

WHY VALIDATION IS A SEPARATE, PRE-WRITE STEP (2)
------------------------------------------------
``consolidate_memories`` is irreversible by construction: it writes a
canonical, patches retained peers and DELETES its supersedes.  Argument
validation runs as step (2): immediately after the fail-closed
authorization gate, which deliberately precedes it, and before anything
reads or writes the corpus.  It is the last point where everything
decidable from the arguments alone can be refused for free — before the
canonical exists, before a single victim is touched.

Two properties follow from that position and are not incidental:

1. **No short-circuit.**  Every offender is collected and named in one
   error, the same bar :func:`fused_memory.memory_metadata.validate_memory_metadata`
   holds.  Returning the first problem would make a caller fix one id,
   re-run a DESTRUCTIVE operation, and learn a second fact the first call
   already knew.
2. **The delete arm requires ``run_id``.**  It becomes the tombstone's
   ``deleting_run_id`` — the field naming the run that KILLED a record,
   deliberately distinct from the victim's own ``metadata.run_id`` naming
   the run that WROTE it.  There is no ambient run id at the MCP boundary,
   and both fallbacks are worse than refusing: ``''`` mints tombstones that
   answer "who deleted this?" with silence, and reusing a session or
   causation id puts a non-run identifier in a field auditors read as a run
   id.  Enforcing it HERE rather than at the delete site is what keeps an
   unattributable delete from stranding a freshly-written canonical over
   supersedes that were never folded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fused_memory.memory_metadata import is_canonical, normalize_supersedes
from fused_memory.models.enums import MemoryCategory
from fused_memory.topic_slug import TOPIC_SLUG_MAX_LEN, is_valid_topic_slug

# `_safe_repr` is module-private in `utils.validation` and this is its first
# cross-module import. Taken deliberately over a local copy: it is the repo's
# ONE repr-with-cap helper, and every sibling validator's rejection messages
# already render offending values through it. A second implementation here
# would be the duplication INV-5 forbids AND would let this tool's errors
# truncate differently from every other validator's.
from fused_memory.utils.validation import _safe_repr, is_full_uuid

if TYPE_CHECKING:
    from fused_memory.config.schema import ConsolidationAutoConfig

__all__ = [
    'ProposalLimits',
    'ProposalShapeCode',
    'build_consolidation_result',
    'claim_problems',
    'proposal_shape_codes',
    'validate_consolidate_args',
    'validate_proposal_args',
]

#: Pointer to the ONE topic-slug namespace (PRD D4), quoted at the wire so a
#: caller can find the rule rather than re-derive a regex that already has a
#: single home shared with ``ProceduralTopicCluster.topic_id``.
_TOPIC_HINT = (
    'A topic is lowercase alphanumeric segments joined by single hyphens '
    f'(max {TOPIC_SLUG_MAX_LEN} chars) — see `fused_memory.topic_slug`, the one '
    'namespace shared with ProceduralTopicCluster.topic_id. snake_case and '
    'Capitalised values are the common misses.'
)

#: Same guidance ``validate_full_uuid`` gives, restated here because this
#: validator reports MANY offending ids in one error and cannot return that
#: helper's per-value dict verbatim.
_UUID_HINT = (
    'Resolve each full 36-character UUID first — call search or get_memory_by_id '
    'and pass that result\'s `id` field verbatim. An 8-character hex prefix read '
    'out of a search-result snippet is not a valid id.'
)

#: The recovery procedure for a ``'partial'`` result, stated where the caller
#: that needs it is actually looking. There is deliberately NO resume arm —
#: this op takes no existing canonical id — so the ONE unsafe recovery is the
#: obvious one: re-running it writes a SECOND canonical for the same
#: ``(project, topic)``, which uniqueness only WARNS about under the shipped
#: ``enforce=False`` default and therefore admits. That is the +1-per-pass
#: ratchet the whole op exists to end, so the hint names the by-hand path
#: instead, per primitive, in the order a caller must apply them.
_PARTIAL_RECOVERY_HINT = (
    'PARTIAL IS NOT A RETRY SIGNAL. Do NOT re-run consolidate_memories for '
    'this topic: the canonical in `canonical_id` already exists, and a second '
    'call would write a SECOND canonical for the same (project, topic) — '
    'admitted rather than refused wherever canonical uniqueness is still in '
    'warn mode, which is the +1-per-pass ratchet this op exists to end. '
    'Finish the named ids by hand instead: read `failed_deletes` / '
    '`reparent_failures` / `retain_failures` for what did not happen and why, '
    'fix the cause, then call delete_memory per still-listed id (it runs the '
    'same citation gate and child guard this op does) and update_memory to '
    'tag any peer that was not retained. Ids in `survivors` are still in the '
    'corpus; ids in `survivor_check_failed` were proven neither gone nor '
    'alive — re-read those with get_memory_by_id before acting on them.'
)

_RUN_ID_HINT = (
    'Pass the reconciliation run performing this consolidation. It is stamped as '
    'the tombstone\'s `deleting_run_id` (the run that KILLED the record) and is '
    'deliberately NOT the victims\' own `metadata.run_id` (the run that WROTE '
    'them) — conflating the two is what makes a deletion audit unreadable.'
)


def _bad_id_members(values: list[Any], field: str) -> list[str]:
    """Name every member of *values* that is not a canonical full UUID.

    Reports by INDEX as well as value: two members can render identically
    under ``_safe_repr`` (``'873889a1'`` supplied twice), and a caller
    editing a list needs to know which slot to fix.
    """
    return [
        f'{field}[{i}] is not a full 36-character UUID: {_safe_repr(v)}'
        for i, v in enumerate(values)
        if not is_full_uuid(v)
    ]


def _repeated_id_members(values: list[Any], field: str) -> list[str]:
    """Name every member of *values* that repeats an earlier member.

    Reports BOTH slots by index, for the reason :func:`_bad_id_members`
    reports one: the two members render identically under ``_safe_repr``, so
    naming the value alone would not tell a caller which slot to delete.

    Hashable members only. An unhashable malformed member is already named by
    :func:`_bad_id_members`, and comparing it here would raise inside the one
    step whose entire job is to refuse without raising.
    """
    # Keyed on (TYPE, value), not value alone. `True == 1` and
    # `hash(True) == hash(1)` in Python, as do `1` and `1.0`, so a bare dict
    # would report `[1, True]` as a repeat — naming two members that render
    # DIFFERENTLY under `_safe_repr` and so contradicting this function's own
    # reason for reporting by index. Harmless in practice (neither member is a
    # str, so `_bad_id_members` already refuses the call) but the line would
    # be untrue, and an untrue problem line is exactly what a caller cannot
    # act on.
    first_seen: dict[tuple[type, Any], int] = {}
    problems: list[str] = []
    for i, value in enumerate(values):
        if not isinstance(value, (str, bytes, int, float)):
            continue
        key = (type(value), value)
        if key in first_seen:
            problems.append(
                f'{field}[{i}] repeats {field}[{first_seen[key]}]: '
                f'{_safe_repr(value)}'
            )
        else:
            first_seen[key] = i
    return problems


@dataclass(frozen=True)
class ProposalLimits:
    """The three proposal-shape bounds, passed in rather than defaulted here.

    NO defaults, deliberately. Every number has exactly one home —
    ``ConsolidationAutoConfig`` — and callers build this from it, so a default
    here would be a second home for the same fact (SPOT) and would be the copy
    that goes stale when the config leaf is retuned. Passing this object is
    also what SELECTS the proposal arm of :func:`validate_consolidate_args`.
    """

    claim_max_chars: int
    member_min: int
    member_max: int

    @classmethod
    def from_config(cls, config: ConsolidationAutoConfig) -> ProposalLimits:
        """The ONE config-to-limits mapping, shared by the tool and the executor."""
        return cls(
            claim_max_chars=config.claim_max_chars,
            member_min=config.member_min,
            member_max=config.member_max,
        )


#: Stopwords stripped before asking whether a claim says anything the topic
#: slug did not already say.
#:
#: Inline, and that is the DECIDED answer rather than an oversight (PRD §12
#: Q4): :mod:`fused_memory.topic_slug` exposes only ``TOPIC_SLUG_RE``,
#: ``TOPIC_SLUG_MAX_LEN`` and ``is_valid_topic_slug`` — it has no tokenizer, so
#: there is nothing to reuse and importing it would not save a list.
_CLAIM_STOPWORDS: frozenset[str] = frozenset({
    'the', 'a', 'an', 'and', 'or', 'of', 'for', 'to', 'in', 'on', 'at',
    'is', 'are', 'was', 'were', 'be', 'been', 'this', 'that', 'these',
    'those', 'it', 'its', 'as', 'by', 'with', 'from', 'into', 'over',
    'under', 'not', 'no', 'all', 'any', 'one',
})

#: A claim must not open with a LABEL. Case-sensitive and ``\b``-terminated on
#: purpose: the rule refuses the heading ``INDEX —``, not every sentence that
#: happens to begin ``Indexing`` or ``Canonicalisation``.
_CLAIM_LABEL_RE = re.compile(r'^(INDEX|CANONICAL)\b')

#: Fewest whitespace-separated words a claim may carry. Below this it is a
#: fragment, and a fragment in the canonical's first paragraph is the position
#: PRD §2 measured the retrieval property out of.
_CLAIM_MIN_WORDS = 8

_CLAIM_HINT = (
    'A `claim` is ONE assertion on ONE line, in ordinary prose: what is true '
    'of this cluster that the topic slug does not already say. Not a heading '
    f'(`INDEX ...`, `CANONICAL: ...`), not a bracketed banner, at least '
    f'{_CLAIM_MIN_WORDS} words, and short enough to lead the canonical — it '
    'becomes the canonical\'s first paragraph verbatim.'
)

_PROPOSAL_TEXT_HINT = (
    'A proposal carries no canonical text: the canonical is rendered from '
    '`claim` by `reconciliation/consolidation_auto.py::build_auto_canonical`, '
    'its one home. Put the assertion in `claim` instead.'
)

_CATEGORY_VALUES: frozenset[str] = frozenset(c.value for c in MemoryCategory)

_CATEGORY_HINT = (
    'A proposal\'s `category` is the memory category its canonical is written '
    'under — one of: ' + ', '.join(c.value for c in MemoryCategory) + '.'
)

_PROPOSAL_RUN_ID_HINT = (
    'Pass the reconciliation run emitting this proposal. `run_id` is part of '
    'the proposal row\'s ledger identity — one row per (project, topic, run), '
    'and a re-call for the same pair overwrites it.'
)

#: Caps on the two reviewer-facing proposal fields. Unlike `claim` they never
#: reach a canonical, so they are not operator-tunable; they exist so a
#: runaway stage cannot grow the shared recon ledger without bound.
_RATIONALE_MAX_CHARS = 2000
_SEEDED_FROM_MAX_CHARS = 500

_REVIEWER_TEXT_HINT = (
    '`rationale` and `seeded_from` are the reviewer\'s evidence and never reach '
    'the canonical. `rationale` is required: why these records are one cluster, '
    f'at most {_RATIONALE_MAX_CHARS} characters. `seeded_from` is optional: what '
    f'surfaced the cluster, at most {_SEEDED_FROM_MAX_CHARS} characters — omit it '
    'rather than passing a blank.'
)


@dataclass(frozen=True)
class _ArmLabels:
    """The caller-facing names an error speaks for one arm."""

    tool: str
    member_arm: str


#: The proposal's caller passed `member_ids` to `propose_consolidation`;
#: naming `retain` or `consolidate_memories` to it would describe an
#: interface it never saw.
_OP_LABELS = _ArmLabels(tool='consolidate_memories', member_arm='retain')
_PROPOSAL_LABELS = _ArmLabels(tool='propose_consolidation', member_arm='member_ids')


def _claim_problems(claim: str, topic: str | None, *, max_chars: int) -> list[str]:
    """The ONE home of the five claim-shape rules. Collects, never short-circuits.

    A claim becomes the auto-consolidated canonical's first paragraph verbatim
    (``reconciliation/consolidation_auto.py::build_auto_canonical``), so every
    rule here is about that position: one line, bounded length, not a banner,
    not a heading, long enough to be an assertion, and saying something the
    topic slug did not already say.
    """
    problems: list[str] = []

    if '\n' in claim or '\r' in claim:
        problems.append(
            '`claim` must be a single line — it becomes the canonical\'s first '
            f'paragraph verbatim, got {_safe_repr(claim)}'
        )

    if len(claim) > max_chars:
        problems.append(
            f'`claim` is {len(claim)} characters, over the {max_chars} limit'
        )

    if claim.strip().startswith('['):
        problems.append(
            '`claim` must not open with a bracketed stamp: a `[CORRECTION ...]` '
            'banner lifted from a record body would carry that banner into the '
            f'canonical, got {_safe_repr(claim)}'
        )

    if _CLAIM_LABEL_RE.match(claim):
        problems.append(
            '`claim` must be an assertion, not an INDEX/CANONICAL label, got '
            f'{_safe_repr(claim)}'
        )

    words = claim.split()
    if len(words) < _CLAIM_MIN_WORDS:
        problems.append(
            f'`claim` has {len(words)} words, under the {_CLAIM_MIN_WORDS}-word '
            'minimum'
        )

    # The slug is already lowercase alphanumeric segments joined by single
    # hyphens (TOPIC_SLUG_RE), so splitting it on '-' yields the comparable
    # token set without a second regex.
    slug_tokens = set(topic.split('-')) if isinstance(topic, str) else set()
    claim_tokens = set(re.findall(r'[a-z0-9]+', claim.lower()))
    if not (claim_tokens - slug_tokens - _CLAIM_STOPWORDS):
        problems.append(
            '`claim` says nothing the `topic` slug does not already say: every '
            f'word is drawn from {_safe_repr(topic)} or is a stopword'
        )

    return problems


def claim_problems(claim: str, topic: str | None, limits: ProposalLimits) -> list[str]:
    """The claim arm under *limits*: every problem with *claim*, empty when it passes.

    Bound with ``functools.partial(limits=...)`` it is the adjudicator's
    ``ClaimCheck`` (``reconciliation/consolidation_adjudicator.py::ClaimCheck``).
    """
    return _claim_problems(claim, topic, max_chars=limits.claim_max_chars)


def _member_count_problems(
    member_ids: list[Any], limits: ProposalLimits, member_label: str
) -> list[str]:
    """Range-check the proposal's member arm, naming the count AND the bound."""
    count = len(member_ids)
    if limits.member_min <= count <= limits.member_max:
        return []
    return [
        f'a proposal names {count} members in `{member_label}`, outside the '
        f'[{limits.member_min}, {limits.member_max}] range'
    ]


def _op_arm_problems(
    canonical_content: Any, proposal_only_fields: dict[str, tuple[Any, str]]
) -> tuple[list[str], list[str]]:
    """The op shape's own rules: ``(problems, hints)``.

    *proposal_only_fields* maps each proposal-only parameter's name to its
    ``(value, hint)``. One passed without limits is refused rather than
    dropped: dropping it would silently skip every rule that applies to it.
    """
    problems: list[str] = []
    hints: list[str] = []
    if not isinstance(canonical_content, str) or not canonical_content.strip():
        problems.append(
            '`canonical_content` must be a non-empty string, got '
            f'{_safe_repr(canonical_content)}'
        )
        hints.append(
            'canonical_content is the consolidated record\'s TEXT — the single '
            'claim the surviving canonical will state.'
        )
    for name, (value, hint) in proposal_only_fields.items():
        if value is not None:
            problems.append(
                f'`{name}` was passed without `limits`, so no {name} rule could '
                'be applied; pass ProposalLimits built from '
                'ConsolidationAutoConfig to select the proposal shape'
            )
            hints.append(hint)
    return problems, hints


def _reviewer_text_problems(rationale: Any, seeded_from: Any) -> list[str]:
    """Bound the proposal's two reviewer-facing fields; *rationale* is required."""
    problems: list[str] = []
    if not isinstance(rationale, str) or not rationale.strip():
        problems.append(
            '`rationale` must be a non-empty string in a proposal, got '
            f'{_safe_repr(rationale)}'
        )
    elif len(rationale) > _RATIONALE_MAX_CHARS:
        problems.append(
            f'`rationale` is {len(rationale)} characters, over the '
            f'{_RATIONALE_MAX_CHARS} limit'
        )
    if seeded_from is None:
        return problems
    if not isinstance(seeded_from, str) or not seeded_from.strip():
        problems.append(
            '`seeded_from` must be omitted or a non-empty string, got '
            f'{_safe_repr(seeded_from)}'
        )
    elif len(seeded_from) > _SEEDED_FROM_MAX_CHARS:
        problems.append(
            f'`seeded_from` is {len(seeded_from)} characters, over the '
            f'{_SEEDED_FROM_MAX_CHARS} limit'
        )
    return problems


def _proposal_arm_problems(
    *,
    canonical_content: Any,
    claim: Any,
    topic: Any,
    category: Any,
    run_id: Any,
    rationale: Any,
    seeded_from: Any,
    member_ids: list[Any],
    limits: ProposalLimits,
) -> tuple[list[str], list[str]]:
    """The proposal shape's own rules: ``(problems, hints)``.

    A proposal has no canonical text yet, by construction, so a
    ``canonical_content`` is refused rather than dropped. ``run_id`` is
    required because it is a component of the proposal row's ledger identity.
    """
    problems: list[str] = []
    hints: list[str] = []
    if canonical_content is not None:
        problems.append(
            '`canonical_content` was passed with `limits`, so the proposal '
            'shape was selected and the text would be dropped; omit it, or '
            'pass `limits=None` to select the op shape'
        )
        hints.append(_PROPOSAL_TEXT_HINT)

    if not isinstance(claim, str) or not claim.strip():
        claim_problems = [
            f'`claim` must be a non-empty string in a proposal, got {_safe_repr(claim)}'
        ]
    else:
        claim_problems = _claim_problems(claim, topic, max_chars=limits.claim_max_chars)
    if claim_problems:
        problems.extend(claim_problems)
        hints.append(_CLAIM_HINT)

    if not isinstance(category, str) or category not in _CATEGORY_VALUES:
        problems.append(
            '`category` must be one of the six memory categories, got '
            f'{_safe_repr(category)}'
        )
        hints.append(_CATEGORY_HINT)

    if not isinstance(run_id, str) or not run_id.strip():
        problems.append(
            f'a proposal requires `run_id`, got {_safe_repr(run_id)}'
        )
        hints.append(_PROPOSAL_RUN_ID_HINT)

    reviewer_text_problems = _reviewer_text_problems(rationale, seeded_from)
    if reviewer_text_problems:
        problems.extend(reviewer_text_problems)
        hints.append(_REVIEWER_TEXT_HINT)

    member_arm = _PROPOSAL_LABELS.member_arm
    count_problems = _member_count_problems(member_ids, limits, member_arm)
    if count_problems:
        problems.extend(count_problems)
        hints.append(
            'A proposal names the cluster it wants consolidated in '
            f'`{member_arm}`. Below the minimum there is no duplication '
            'to fold; above the maximum a human sitting reads the cluster better '
            'than an automatic write does.'
        )
    return problems, hints


def validate_consolidate_args(
    *,
    canonical_content: Any,
    topic: Any,
    supersedes: Any,
    retain: Any,
    run_id: Any,
    claim: Any = None,
    category: Any = None,
    rationale: Any = None,
    seeded_from: Any = None,
    limits: ProposalLimits | None = None,
) -> tuple[dict[str, str] | None, list[Any], list[Any]]:
    """Check a ``consolidate_memories`` call and normalize its two id arms.

    TWO ARMS, selected by *limits* — this is THE one validator for both (PRD
    D6), so the id, topic and arm rules below have a single home rather than a
    re-typed copy per caller:

    * ``limits is None`` — the OP shape. A non-``None`` *claim*, *category*,
      *rationale* or *seeded_from* is itself collected as a problem, so a
      mis-wired caller that passes one without limits fails CLOSED instead of
      having it (and therefore every rule on it) silently dropped.
      ``server/tools.py::consolidate_memories`` takes this arm by omission.
    * ``limits is not None`` — the PROPOSAL shape. A proposal has no canonical
      text yet, by construction, so a non-``None`` ``canonical_content`` is
      REFUSED rather than dropped. *claim*, a *category* naming one of the six
      memory categories, a non-blank *run_id* (the proposal row's ledger
      identity) and a bounded *rationale* are required, an optional
      *seeded_from* is bounded, and the member arm — passed as *retain* — must
      hold ``[member_min, member_max]`` ids. Errors speak the proposal's own
      vocabulary: ``propose_consolidation`` and ``member_ids``. Proposal
      callers reach this arm through :func:`validate_proposal_args`, which
      speaks those names on the way in too.

    ``evaluate_auto_predicate`` deliberately calls NONE of this. PRD C2 makes
    the benign codes the emit boundary's business, and the predicate re-derives
    none of them.

    Returns ``(error_or_None, normalized_supersedes, normalized_retain)``.
    The error is the flat ``{'error', 'error_type': 'ValidationError',
    'hint'}`` dict the MCP tool boundary RETURNS (never raises): a raised
    exception is flattened by ``@mcp_tool_errors`` to ``{'error',
    'error_type'}`` and the hint — the part that tells the caller what to do
    — would be lost.

    Both arms go through :func:`normalize_supersedes`, which supplies the
    legacy-scalar tolerance (PRD D2: 81 live records carry a scalar) for
    free and, critically, **never drops a malformed member** — so a short
    hex or a non-string survives normalization and can be rejected BY NAME
    below instead of being silently discarded along with the supersession
    edge it encoded.

    The normalized lists are returned even alongside an error so a caller
    that wants to log what it parsed can, but a non-``None`` error means
    nothing may be executed.
    """
    problems: list[str] = []
    hints: list[str] = []

    def _add_hint(hint: str) -> None:
        if hint not in hints:
            hints.append(hint)

    # Normalize FIRST: every check below reasons about the list shape, and
    # `[]` vs None vs a legacy scalar must not be three different questions.
    supersedes_ids = normalize_supersedes(supersedes)
    retain_ids = normalize_supersedes(retain)

    labels = _OP_LABELS if limits is None else _PROPOSAL_LABELS
    member_label = labels.member_arm
    if limits is None:
        arm_problems, arm_hints = _op_arm_problems(
            canonical_content,
            {
                'claim': (claim, _CLAIM_HINT),
                'category': (category, _CATEGORY_HINT),
                'rationale': (rationale, _REVIEWER_TEXT_HINT),
                'seeded_from': (seeded_from, _REVIEWER_TEXT_HINT),
            },
        )
    else:
        arm_problems, arm_hints = _proposal_arm_problems(
            canonical_content=canonical_content,
            claim=claim,
            topic=topic,
            category=category,
            run_id=run_id,
            rationale=rationale,
            seeded_from=seeded_from,
            member_ids=retain_ids,
            limits=limits,
        )
    problems.extend(arm_problems)
    for hint in arm_hints:
        _add_hint(hint)

    if not is_valid_topic_slug(topic):
        problems.append(f'`topic` is not a valid topic slug: {_safe_repr(topic)}')
        _add_hint(_TOPIC_HINT)

    bad_ids = _bad_id_members(supersedes_ids, 'supersedes') + _bad_id_members(
        retain_ids, member_label
    )
    if bad_ids:
        problems.extend(bad_ids)
        _add_hint(_UUID_HINT)

    # An empty arm is an ABSENT arm — same rule as
    # `_update_memory_arm_presence_error`. Without this, a caller whose
    # supersedes list computed to `[]` gets a success envelope for a
    # consolidation that folded nothing. Op arm only: the proposal arm's
    # member-count range already names an empty member list.
    if limits is None and not supersedes_ids and not retain_ids:
        problems.append(
            'consolidate_memories requires at least one arm: `supersedes` (fold '
            'and delete) or `retain` (tag in place). An empty list counts as no arm'
        )
        _add_hint(
            'A canonical with neither arm is just add_memory — call that instead.'
        )

    # Delete-and-retain is not a resolvable instruction, and silently
    # picking an arm would make the op's own report wrong about what it did
    # to that record. Compared on hashable members only: an unhashable
    # malformed member is already reported above.
    overlap = [
        i
        for i in supersedes_ids
        if isinstance(i, (str, bytes, int, float)) and i in retain_ids
    ]
    if overlap:
        seen: list[Any] = []
        for i in overlap:
            if i not in seen:
                seen.append(i)
        problems.append(
            f'these ids appear in BOTH `supersedes` and `{member_label}`: '
            + ', '.join(str(i) for i in seen)
        )
        _add_hint(
            'An id can be folded-and-deleted or retained-and-tagged, not both. '
            'Drop it from whichever arm you did not mean.'
        )

    # A repeated id is an ordinary authoring slip — a caller assembling one
    # cluster from two pages of search results is exactly who trips it — with
    # three durable consequences, and this is the only point at which all
    # three still cost nothing to avoid:
    #
    #   the delete arm awaits `delete_memory` TWICE for one record, emitting a
    #       second `memory_deleted` event and a second WriteJournal row for a
    #       record that is already gone;
    #   the canonical's durable `metadata.supersedes` KEEPS the repeat, because
    #       the step (7b) narrowing compares SETS and so never fires on a list
    #       that differs from the confirmed-gone set only by duplication;
    #   `tombstones_written` and `tombstones_expected` BOTH count the repeat
    #       while `ReconLedgerStore.upsert_many` collapses the two identical
    #       five-part identities to ONE row (last-write-wins, per its own
    #       docstring), so the pair the envelope advertises as its audit-trail
    #       proof overstates the ledger by one;
    #   and the ONE row that does survive is DEGRADED. `victims_by_id` is
    #       keyed by id and reassigned each pass, so the repeat's pre-delete
    #       capture — which runs AFTER the first pass already deleted the
    #       record — misses, overwriting the good capture with
    #       `metadata=None, created_at=None`. Both rows are then built from
    #       that empty capture, and last-write-wins keeps one of them. The
    #       surviving tombstone is stripped of the victim's identifying
    #       metadata and `created_at`: precisely the fields that make a dead
    #       id answerable, in the op that exists to make it answerable.
    #
    # The last two are why this is refused rather than tolerated: an INFERRED
    # count, and a silently gutted audit row, in the op whose whole deliverable
    # is corroborated facts (INV-2 structured-facts, INV-3
    # corroborate-before-acting).
    #
    # REFUSED, not silently de-duplicated, for the reason the overlap check
    # above refuses rather than picking an arm, and the reason
    # `normalize_supersedes` never drops a member: rewriting the caller's set
    # would make the op's own report describe a request nobody made.
    repeats = _repeated_id_members(supersedes_ids, 'supersedes')
    repeats += _repeated_id_members(retain_ids, member_label)
    if repeats:
        problems.extend(repeats)
        _add_hint(
            'List each id ONCE per arm. A repeat would be deleted twice, '
            'claimed twice by the canonical, and counted twice against a '
            'ledger that stores it once.'
        )

    # See the module docstring: refused HERE so an unattributable delete
    # costs zero writes rather than stranding a canonical over unfolded
    # supersedes. Retain-only calls are exempt — they never delete, so
    # nothing becomes unattributable.
    if supersedes_ids and (not isinstance(run_id, str) or not run_id.strip()):
        problems.append(
            'the delete arm requires `run_id`: a supersede cannot be deleted '
            'without an auditable `deleting_run_id` for its tombstone, got '
            f'{_safe_repr(run_id)}'
        )
        _add_hint(_RUN_ID_HINT)

    if not problems:
        return None, supersedes_ids, retain_ids

    return (
        {
            'error': f'{labels.tool}: ' + '; '.join(problems),
            'error_type': 'ValidationError',
            'hint': ' '.join(hints),
        },
        supersedes_ids,
        retain_ids,
    )


def validate_proposal_args(
    *,
    topic: Any,
    member_ids: Any,
    run_id: Any,
    claim: Any,
    category: Any,
    rationale: Any,
    seeded_from: Any = None,
    limits: ProposalLimits,
) -> tuple[dict[str, str] | None, list[Any]]:
    """Check a ``propose_consolidation`` call; return ``(error_or_None, normalized_member_ids)``.

    The proposal arm of :func:`validate_consolidate_args`, spoken in the
    proposal's own names. The rules live there; this only maps the names.
    """
    err, _, members = validate_consolidate_args(
        canonical_content=None,
        topic=topic,
        supersedes=None,
        retain=member_ids,
        run_id=run_id,
        claim=claim,
        category=category,
        rationale=rationale,
        seeded_from=seeded_from,
        limits=limits,
    )
    return err, members


class ProposalShapeCode(StrEnum):
    """Why :func:`validate_proposal_args` refused a proposal, as a structured code."""

    MEMBER_COUNT_OUT_OF_RANGE = 'member_count_out_of_range'
    INVALID_SLUG = 'invalid_slug'
    CLAIM_NOT_INDEX_SHAPED = 'claim_not_index_shaped'
    PROPOSAL_SHAPE_INVALID = 'proposal_shape_invalid'


def proposal_shape_codes(
    *,
    topic: Any,
    member_ids: Any,
    run_id: Any,
    claim: Any,
    category: Any,
    rationale: Any,
    seeded_from: Any = None,
    limits: ProposalLimits,
) -> tuple[ProposalShapeCode, ...]:
    """The codes for every rule :func:`validate_proposal_args` refuses, in enum order.

    Empty exactly when the validator accepts. Each code is named by the same
    rule helper the validator calls; a refusal none of them names is
    ``PROPOSAL_SHAPE_INVALID``.
    """
    err, normalized_ids = validate_proposal_args(
        topic=topic,
        member_ids=member_ids,
        run_id=run_id,
        claim=claim,
        category=category,
        rationale=rationale,
        seeded_from=seeded_from,
        limits=limits,
    )
    if err is None:
        return ()
    fired = {
        ProposalShapeCode.MEMBER_COUNT_OUT_OF_RANGE: bool(
            _member_count_problems(normalized_ids, limits, _PROPOSAL_LABELS.member_arm)
        ),
        ProposalShapeCode.INVALID_SLUG: not is_valid_topic_slug(topic),
        ProposalShapeCode.CLAIM_NOT_INDEX_SHAPED: (
            not isinstance(claim, str)
            or not claim.strip()
            or bool(_claim_problems(claim, topic, max_chars=limits.claim_max_chars))
        ),
    }
    codes = tuple(code for code in ProposalShapeCode if fired.get(code))
    return codes or (ProposalShapeCode.PROPOSAL_SHAPE_INVALID,)


def _closure_member_ref(row: Any) -> dict[str, Any]:
    if not isinstance(row, dict):
        return {'id': None, 'canonical': False}
    return {'id': row.get('id'), 'canonical': is_canonical(row.get('metadata'))}


def build_consolidation_result(
    *,
    canonical_id: str,
    topic: str,
    canonical_supersedes: list[str] | None = None,
    supersedes_correction: dict[str, Any] | None = None,
    deleted: list[str],
    failed_deletes: list[dict[str, Any]],
    survivors: list[str],
    survivor_check_failed: list[dict[str, Any]] | None = None,
    retained: list[str] | None = None,
    retain_failures: list[dict[str, Any]] | None = None,
    reparented: list[dict[str, Any]] | None = None,
    reparent_failures: list[dict[str, Any]] | None = None,
    topic_members: list[Any] | None = None,
    topic_members_total: int | None = None,
    topic_members_truncated: bool = False,
    topic_members_available: bool = True,
    citation_repoint: dict[str, Any] | None = None,
    tombstones_written: int = 0,
    tombstones_expected: int = 0,
    topic_cluster_seed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The op's response envelope, and the ONE home of its status rule.

    Pure and importable so the rule can be reasoned about without a server,
    a service or an event loop — the same reason the validator above lives
    here.

    THE STATUS RULE.  ``'partial'`` whenever any disposition list is
    non-empty: a failed delete, a failed retain tag, a failed reparent, a
    SURVIVOR, or an id whose closure could not be CHECKED
    (``survivor_check_failed``).  The last two are the load-bearing cases
    and the reason the rule cannot key on failures alone — an id whose
    delete reported success but which still resolves produced no failure to
    count, and it is exactly the silent-fail-soft this op exists to
    surface.  ``'partial'`` is not a softer success: it says this cluster is
    still open, and the lists say which ids keep it open.

    ``survivor_check_failed`` is a THIRD outcome, not a variant of the other
    two: the id was neither observed alive (so it is not a survivor) nor
    proven gone (so it is not closed), because the corroborating read did
    not answer.  Folding it into either list would assert something no read
    supports, and it counts as open business for the plainest possible
    reason — corroborated closure IS this op's deliverable, so an id whose
    closure is unknown means the op did not deliver it.  That is the exact
    CONTRAST with the tombstone shortfall below: there the work completed
    and only its audit trail did not land; here the work's own proof is
    missing.

    WHAT THE STATUS RULE DELIBERATELY IGNORES: a tombstone shortfall
    (``tombstones_written < tombstones_expected``) and the topic-guard seed
    outcome (``topic_cluster_seed``).  In both the memory operation genuinely
    completed — the cluster is folded and closed — and only a side effect did
    not land: the AUDIT TRAIL, e.g. on a deployment running
    ``recon_ledger_enabled=False`` where the fail-safe writer returns 0, or
    the derived topic cluster that teaches the write-time guard (task 3135).
    Reporting them satisfies structured-facts and no-silent-fail-soft without
    conflating either with a consolidation failure, which matters because
    ``'partial'`` is an invitation to RETRY: a caller that re-ran a COMPLETED
    consolidation would re-write a canonical whose supersedes are already
    gone, which is precisely the net-+1 ratchet this op exists to end.  Such
    a gap is fixed by looking at the logs, never by repeating the op.

    WHAT ``'partial'`` IS NOT: a retry signal.  The lists say which ids keep
    the cluster open, and they are there to be FINISHED BY HAND — never by
    re-running this op.  A second call for the same ``(project, topic)``
    writes a SECOND canonical: uniqueness ships in warn mode
    (``enforce=False``), so the duplicate is censused and ADMITTED, which is
    the "+1 entry per failed pass, until the cluster contains the
    consolidator's own prior canonicals" ratchet this whole op exists to end.
    That recovery procedure is stated in the envelope itself, under ``hint``,
    because a caller reading a partial result is exactly the reader about to
    make that mistake and the docstring is not where it will look.

    ``canonical_supersedes`` is what the canonical DURABLY CLAIMS to have
    replaced once the call is done, which on a partial run is narrower than
    what was requested: the tool patches the field down to the
    corroborated-gone set rather than leaving a live record listed as
    superseded.  ``supersedes_correction`` reports that narrowing when it was
    needed — including when it FAILED, in which case ``canonical_supersedes``
    still shows the wider set the record is really carrying.

    Every disposition key is ALWAYS present, empty lists included, so a
    caller can read ``result['survivors']`` without a membership test and a
    later arm cannot quietly stop reporting by omitting its key.  Four keys
    are deliberate exceptions, each present only when the thing it describes
    actually happened: ``citation_repoint`` (an empty map would read as "the
    gate ran and found nothing" on a call where the gate never ran at all),
    ``supersedes_correction`` (absent means the canonical's claim was right
    as written, not that a correction ran and changed nothing),
    ``topic_cluster_seed`` (absent means no topic-cluster store is wired, so
    no seed was attempted) and ``hint`` (recovery guidance on a clean run
    would be noise).

    ``topic_members`` rows are projected to ``{'id', 'canonical'}``.  This
    envelope is the ONLY record of an irreversible multi-delete, and a
    dumping-ground topic's raw rows could push it past the MCP transport
    limit, where it is rejected wholesale and ``deleted``, ``survivors`` and
    ``failed_deletes`` are lost for records that are already gone.  A
    closure proof needs only the id and the canonical flag, and the
    projection never raises, for the same reason.
    """
    failed_deletes = list(failed_deletes)
    survivors = list(survivors)
    survivor_check_failed = list(survivor_check_failed or [])
    retain_failures = list(retain_failures or [])
    reparent_failures = list(reparent_failures or [])
    open_business = (
        failed_deletes
        or retain_failures
        or reparent_failures
        or survivors
        or survivor_check_failed
    )
    members = [_closure_member_ref(row) for row in (topic_members or [])]
    result: dict[str, Any] = {
        'status': 'partial' if open_business else 'consolidated',
        'canonical_id': canonical_id,
        'topic': topic,
        # What the canonical's `metadata.supersedes` actually says now — a
        # claim about the corpus, distinct from `deleted` (what this call
        # did) and from the requested set (what it was asked to do).
        'canonical_supersedes': list(canonical_supersedes or []),
        'deleted': list(deleted),
        'failed_deletes': failed_deletes,
        'retained': list(retained or []),
        'retain_failures': retain_failures,
        'reparented': list(reparented or []),
        'reparent_failures': reparent_failures,
        'survivors': survivors,
        'survivor_check_failed': survivor_check_failed,
        'topic_members': members,
        # Disclosed unconditionally, next to the listing it qualifies: a
        # capped scroll that reported only its rows would read as the whole
        # closure, which is the overclaim this op exists to eliminate.
        'topic_members_total': (
            len(members) if topic_members_total is None else topic_members_total
        ),
        'topic_members_truncated': bool(topic_members_truncated),
        # The same disclosure one step further out: an empty listing from a
        # scroll that never ANSWERED is indistinguishable, in the payload
        # alone, from a topic that genuinely has no members. This flag is
        # what separates them, so `[]` is never read as a finding.
        'topic_members_available': bool(topic_members_available),
        # Reported as a PAIR, always. A bare "written" count says nothing
        # about whether it was enough, and the shortfall is only legible
        # against what was owed.
        'tombstones_written': int(tombstones_written),
        'tombstones_expected': int(tombstones_expected),
    }
    if citation_repoint:
        result['citation_repoint'] = citation_repoint
    if supersedes_correction:
        result['supersedes_correction'] = supersedes_correction
    if topic_cluster_seed is not None:
        result['topic_cluster_seed'] = topic_cluster_seed
    if open_business:
        # Carried IN the envelope, not just in the docstring: the caller
        # holding a partial result is the one about to re-run the op, and a
        # re-run is the ratchet. See THE STATUS RULE above.
        result['hint'] = _PARTIAL_RECOVERY_HINT
    return result
