"""The executor's side of the adjudicator call (``plans/consolidation-adjudicator-prd.md`` K3, K4, K6).

What the executor needs around :func:`consolidation_adjudicator.adjudicate`:
the wiring it calls through, the request it builds from a code ruling (with
the new reads K3 names: each excluded member's topic canonical, and a
tag-only proposal's incumbent), the memo's context key, the waivers a
``proceed`` implies, and the record a ledger row keeps. Imports no executor
code.

Excluded members are shown with the FIRST PARAGRAPH of their topic's
canonical (PRD §12 Q4): the text before its first blank line, which for an
auto-consolidated canonical is its claim.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_memory.reconciliation.consolidation_adjudicator import (
    INPUT_TEMPLATE,
    AdjudicationRequest,
    AdjudicatorSettings,
    CallMeta,
    Decision,
    ExcludedMember,
    Hazard,
    MemberInput,
    Verdict,
    VerdictReasonCode,
    adjudicator_identity,
    openai_model_call,
)
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    EVAL_SET_PATH,
    RETRY_DELAY_S,
    WALL_TIME_LIMIT_S,
)
from fused_memory.reconciliation.consolidation_auto import AutoReasonCode, is_incumbent
from fused_memory.reconciliation.consolidation_proposal import (
    AdjudicationRecord,
    ShownMember,
    content_sha256,
)

if TYPE_CHECKING:
    from fused_memory.config.schema import FusedMemoryConfig
    from fused_memory.llm.openai_responses import ResponsesCall
    from fused_memory.reconciliation.consolidation_auto_code_ruling import CodeRuling

__all__ = [
    'NO_INCUMBENT_SHA256',
    'NO_INDEX_NOTE',
    'AdjudicatorWiring',
    'ReadFailed',
    'adjudication_record',
    'build_request',
    'context_key',
    'derive_waivers',
    'request_context_key',
    'verdict_from_record',
]

#: What an excluded member's topic shows when that topic has no canonical.
NO_INDEX_NOTE = '(that topic has no index note)'
#: The context key's incumbent hash when the request shows no incumbent.
NO_INCUMBENT_SHA256 = 'none'

_BLANK_LINE_RE = re.compile(r'\n[ \t]*\n')

Waiver = tuple[AutoReasonCode, str]


@dataclass(frozen=True)
class AdjudicatorWiring:
    """What the executor calls the adjudicator and its calibration through."""

    settings: AdjudicatorSettings
    model_call: ResponsesCall
    eval_set_path: Path = EVAL_SET_PATH
    calibration_wall_time_s: float = WALL_TIME_LIMIT_S
    calibration_retry_delay_s: float = RETRY_DELAY_S

    @property
    def identity(self) -> str:
        return adjudicator_identity(self.settings)

    @classmethod
    def from_config(cls, config: FusedMemoryConfig) -> AdjudicatorWiring:
        """The production wiring: the K7 leaves and the OpenAI endpoint *config* names."""
        return cls(settings=AdjudicatorSettings.from_config(config), model_call=openai_model_call(config))


class ReadKind(StrEnum):
    excluded_canonical = 'excluded_canonical'
    incumbent = 'incumbent'


@dataclass(frozen=True)
class ReadFailed:
    """A read the request needs did not answer: the retry class (K3)."""

    kind: ReadKind
    topic: str
    detail: str


def context_key(
    identity: str, members_key: str, excluded_ids: Sequence[str], incumbent_sha256: str,
) -> str:
    """K4's adjudicator memo key: the same judgement on the same inputs, by the same adjudicator."""
    material = [identity, members_key, sorted(excluded_ids), incumbent_sha256]
    return hashlib.sha256(json.dumps(material, separators=(',', ':')).encode('utf-8')).hexdigest()


def request_context_key(identity: str, members_key: str, request: AdjudicationRequest) -> str:
    """:func:`context_key` of *request*: its excluded ids and its incumbent's content hash."""
    incumbent = (
        NO_INCUMBENT_SHA256
        if request.incumbent_text is None
        else content_sha256({'content': request.incumbent_text})
    )
    return context_key(identity, members_key, [e.id for e in request.excluded], incumbent)


def derive_waivers(hazards: Sequence[Hazard], verdict: Verdict) -> tuple[Waiver, ...]:
    """K2: on a ``proceed``, every hazard shown whose subject the adjudicator kept."""
    if verdict.decision is not Decision.proceed:
        return ()
    kept = set(verdict.keep_member_ids)
    return tuple((hazard.code, hazard.subject_id) for hazard in hazards if hazard.subject_id in kept)


async def build_request(
    memory_service: Any,
    project_id: str,
    *,
    topic: str,
    claim: str,
    ruling: CodeRuling,
    members: Mapping[str, Any],
    canonical_count: int | None,
) -> AdjudicationRequest | ReadFailed:
    """The adjudicator's view of an ADJUDICATE *ruling*, reading what the facts do not hold."""
    excluded: list[ExcludedMember] = []
    paragraphs: dict[str, str] = {}
    for member_id, member_topic in ruling.excluded:
        if member_topic not in paragraphs:
            read = await _canonical_text(memory_service, project_id, member_topic)
            if isinstance(read, ReadFailed):
                return read
            paragraphs[member_topic] = NO_INDEX_NOTE if read is None else _first_paragraph(read)
        excluded.append(ExcludedMember(member_id, member_topic, paragraphs[member_topic]))
    incumbent_text = None
    if canonical_count == 1:
        incumbent = await _incumbent_text(memory_service, project_id, topic, members)
        if isinstance(incumbent, ReadFailed):
            return incumbent
        incumbent_text = incumbent
    return AdjudicationRequest(
        topic=topic,
        claim=claim,
        category=ruling.category,
        members=tuple(
            _member_input(member_id, members.get(member_id), ruling.category)
            for member_id in ruling.shown_ids
        ),
        excluded=tuple(excluded),
        incumbent_text=incumbent_text,
        hazards=ruling.hazards,
    )


def _member_input(member_id: str, record: Any, category: str) -> MemberInput:
    metadata = record.get('metadata') if isinstance(record, Mapping) else None
    own = metadata.get('category') if isinstance(metadata, Mapping) else None
    return MemberInput(id=member_id, category=own if isinstance(own, str) else category, text=_text(record))


def _text(record: Any) -> str:
    content = record.get('content') if isinstance(record, Mapping) else None
    return content if isinstance(content, str) else ''


def _first_paragraph(text: str) -> str:
    return _BLANK_LINE_RE.split(text.strip(), maxsplit=1)[0].strip()


async def _canonical_text(
    memory_service: Any, project_id: str, topic: str, *, kind: ReadKind = ReadKind.excluded_canonical,
) -> str | None | ReadFailed:
    """The content of *topic*'s canonical; ``None`` when it has none."""
    try:
        rows = await memory_service.get_memories_by_metadata(
            project_id=project_id, filters={'topic': topic, 'canonical': True}, limit=1,
        )
        if not rows:
            return None
        record = await memory_service.get_memory_by_id(project_id=project_id, memory_id=rows[0]['id'])
    except Exception as exc:
        return ReadFailed(kind=kind, topic=topic, detail=f'{type(exc).__name__}: {exc}')
    return None if record is None else _text(record)


async def _incumbent_text(
    memory_service: Any, project_id: str, topic: str, members: Mapping[str, Any],
) -> str | ReadFailed:
    """The text of the topic's one canonical: the named incumbent's, else read."""
    for record in members.values():
        if is_incumbent(record, topic):
            return _text(record)
    read = await _canonical_text(memory_service, project_id, topic, kind=ReadKind.incumbent)
    if read is None:
        return ReadFailed(
            kind=ReadKind.incumbent, topic=topic,
            detail='the topic counts one canonical but none could be read',
        )
    return read


def adjudication_record(
    request: AdjudicationRequest,
    verdict: Verdict,
    meta: CallMeta,
    *,
    members: Mapping[str, Any],
    waivers: Sequence[Waiver],
    context_key: str,
    field_chars: int,
) -> AdjudicationRecord:
    """K6's ``adjudication``: what was shown, as rendered, and what was decided."""
    return AdjudicationRecord(
        decision=verdict.decision.value,
        reason_code=verdict.reason_code.value,
        reason=verdict.reason,
        waivers=tuple((code.value, subject) for code, subject in waivers),
        claim_suggestion=verdict.claim,
        identity=meta.identity,
        context_key=context_key,
        resolved_model=meta.resolved_model,
        input_tokens=meta.input_tokens,
        output_tokens=meta.output_tokens,
        cost_usd=meta.cost_usd,
        latency_s=meta.latency_s,
        shown=tuple(
            ShownMember.cut(
                member.id,
                content_sha256(members.get(member.id)),
                _as_rendered(member.text, field_chars),
            )
            for member in request.members
        ),
    )


def _as_rendered(text: str, field_chars: int) -> str:
    """A member's text as ``consolidation_adjudicator.py::render_request`` cuts it."""
    return text if len(text) <= field_chars else text[:field_chars] + INPUT_TEMPLATE.cut_marker


def verdict_from_record(record: AdjudicationRecord, kept_ids: Sequence[str]) -> Verdict | None:
    """The verdict a memo hit reuses; ``None`` when its decision or reason code no longer parses."""
    try:
        decision = Decision(record.decision)
        return Verdict(
            decision=decision,
            keep_member_ids=tuple(kept_ids) if decision is Decision.proceed else (),
            claim=record.claim_suggestion if decision is Decision.proceed else None,
            reason_code=VerdictReasonCode(record.reason_code),
            reason=record.reason,
        )
    except ValueError:
        return None
