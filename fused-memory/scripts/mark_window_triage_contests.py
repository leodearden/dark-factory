#!/usr/bin/env python3
"""Mark the judge-written contests of the pre-marker window with ``x_contested_by_triage``.

Task 6533 made write triage stamp ``x_contested_by_triage`` beside the
``x_contested`` it writes on a contested attach, so link-heal can adjudicate a
judge-written contest while still protecting a hand-declared one
(plans/write-triage-link-healing-prd.md H1, row 2 and its amendments). Every
contest triage wrote between the write-triage flip and that marker's deploy
carries no marker, and row 2 protects it as if a caller had declared it.

The provenance rule: a child is marked only when the server's own
``add_memory`` ack for that child, archived in a Claude session transcript,
says triage routed the write as ``contested`` onto the child's live parent,
and the call that wrote it declared no attach key. Triage never runs on a
write that declares one (``write_triage.declares_attach_keys`` force-stores
it), and the ack carries ``routed`` only when triage ran, so such an ack is a
direct statement that the judge wrote the contest. Every other child is
reported and never marked.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from fused_memory.maintenance.link_heal import LinkImage
from fused_memory.maintenance.link_heal_store import LiveRecord
from fused_memory.server.write_triage import (
    CANONICAL_ID_KEY,
    OUTCOME_CONTESTED,
    ROUTED_KEY,
    declares_attach_keys,
)

#: An ``add_memory`` call through any MCP server name the session gave fused-memory.
ADD_MEMORY_TOOL_NAME = re.compile(r'^mcp__.+__add_memory$')

#: Only a line holding one of these can hold an ``add_memory`` call or its reply.
_LINE_MARKERS = ('add_memory', 'tool_result')


@dataclass(frozen=True)
class AckSource:
    """Where an ack was archived: the transcript, the call, and when the reply came."""

    path: Path
    tool_use_id: str
    timestamp: str | None


@dataclass(frozen=True)
class AddMemoryAck:
    """One archived ``add_memory`` reply naming exactly one memory.

    ``routed`` and ``canonical_id`` are ``None`` when the reply did not carry
    them; ``caller_declares_attach`` is whether the call's own metadata set a
    key a triage attach owns.
    """

    project_id: str
    memory_id: str
    routed: str | None
    canonical_id: str | None
    caller_declares_attach: bool
    source: AckSource


AckIndex = Mapping[tuple[str, str], tuple[AddMemoryAck, ...]]


@dataclass(frozen=True)
class _PendingCall:
    project_id: str
    caller_declares_attach: bool


def index_add_memory_acks(roots: Iterable[Path], *, modified_since: datetime) -> AckIndex:
    """Every archived ``add_memory`` ack under *roots*, keyed by (project, memory id).

    A transcript last written before *modified_since* cannot hold an ack from
    after it, so it is not read.
    """
    found: dict[tuple[str, str], list[AddMemoryAck]] = {}
    for path in _transcripts(roots, modified_since):
        for one in _file_acks(path):
            found.setdefault((one.project_id, one.memory_id), []).append(one)
    return MappingProxyType({key: tuple(acks) for key, acks in found.items()})


def _transcripts(roots: Iterable[Path], modified_since: datetime) -> Iterator[Path]:
    cutoff = modified_since.timestamp()
    for root in roots:
        for path in sorted(root.rglob('*.jsonl')):
            if path.is_file() and path.stat().st_mtime >= cutoff:
                yield path


def _file_acks(path: Path) -> Iterator[AddMemoryAck]:
    """The acks one transcript holds, each paired to the call it answers."""
    pending: dict[str, _PendingCall] = {}
    with path.open(encoding='utf-8', errors='replace') as lines:
        for line in lines:
            entry = _json_or_none(line) if any(m in line for m in _LINE_MARKERS) else None
            if not isinstance(entry, dict):
                continue
            for block in _content_blocks(entry):
                if block.get('type') == 'tool_use':
                    _remember_call(block, pending)
                elif block.get('type') == 'tool_result':
                    call = pending.pop(str(block.get('tool_use_id')), None)
                    if call is not None:
                        yield from _ack_for(
                            block, call, path, _str_or_none(entry.get('timestamp')),
                        )


def _content_blocks(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = entry.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _remember_call(block: Mapping[str, Any], pending: dict[str, _PendingCall]) -> None:
    name, call_input = block.get('name'), block.get('input')
    if not isinstance(name, str) or not ADD_MEMORY_TOOL_NAME.match(name):
        return
    if not isinstance(call_input, dict) or not isinstance(call_input.get('project_id'), str):
        return
    metadata = call_input.get('metadata')
    if isinstance(metadata, str):
        metadata = _json_or_none(metadata)
    pending[str(block.get('id'))] = _PendingCall(
        project_id=call_input['project_id'],
        caller_declares_attach=declares_attach_keys(metadata),
    )


def _ack_for(
    block: Mapping[str, Any], call: _PendingCall, path: Path, timestamp: str | None,
) -> Iterator[AddMemoryAck]:
    reply = _json_or_none(_result_text(block.get('content')))
    if not isinstance(reply, dict) or reply.get('error_type'):
        return
    memory_ids = reply.get('memory_ids')
    if not isinstance(memory_ids, list) or len(memory_ids) != 1:
        return
    (memory_id,) = memory_ids
    if not isinstance(memory_id, str):
        return
    yield AddMemoryAck(
        project_id=call.project_id,
        memory_id=memory_id,
        routed=_str_or_none(reply.get(ROUTED_KEY)),
        canonical_id=_str_or_none(reply.get(CANONICAL_ID_KEY)),
        caller_declares_attach=call.caller_declares_attach,
        source=AckSource(path=path, tool_use_id=str(block.get('tool_use_id')), timestamp=timestamp),
    )


def _result_text(content: Any) -> str:
    """A tool_result's content as one string: as given, or its text blocks joined."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ''
    return ''.join(
        str(part.get('text', ''))
        for part in content
        if isinstance(part, dict) and part.get('type') == 'text'
    )


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


class Provenance(StrEnum):
    """Where a window child's contest came from. JUDGE_PROVEN is the only class
    that permits a write; every other one is reported and never marked."""

    JUDGE_PROVEN = 'judge_proven'
    HAND_DECLARED = 'hand_declared'
    EVIDENCE_CONFLICT = 'evidence_conflict'
    UNPROVEN = 'unproven'
    ALREADY_MARKED = 'already_marked'
    NOT_CONTESTED = 'not_contested'


def classify_window_contest(record: LiveRecord, acks: Sequence[AddMemoryAck]) -> Provenance:
    """What *acks*, every archived ack for *record*, prove about its contest."""
    link = LinkImage.from_metadata(record.metadata)
    if not link.contested:
        return Provenance.NOT_CONTESTED
    if link.contested_by_triage is True:
        return Provenance.ALREADY_MARKED
    if link.contested_by_triage is not None:
        return Provenance.EVIDENCE_CONFLICT
    if not acks:
        return Provenance.UNPROVEN
    if any(one.caller_declares_attach for one in acks):
        return Provenance.HAND_DECLARED
    if all(_routes_contest_onto(one, link.parent_id) for one in acks):
        return Provenance.JUDGE_PROVEN
    return Provenance.EVIDENCE_CONFLICT


def _routes_contest_onto(one: AddMemoryAck, parent_id: str | None) -> bool:
    return one.routed == OUTCOME_CONTESTED and parent_id is not None and one.canonical_id == parent_id
