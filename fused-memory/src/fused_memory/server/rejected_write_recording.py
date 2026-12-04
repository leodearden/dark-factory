"""Record add_memory's soft-blocked writes in the write journal's ``rejected_writes`` table."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware

from fused_memory.services.rejected_writes import RejectingGate, SubmittedWrite

if TYPE_CHECKING:
    from shared.mcp_markup_middleware import MarkupGuardMiddleware

    from fused_memory.services.write_journal import WriteJournal

_RECORDED_TOOL = 'add_memory'


async def record_rejected_write(
    journal: WriteJournal | None,
    submitted: SubmittedWrite,
    gate: RejectingGate,
    refusal: dict[str, Any],
    *,
    matched_memory_id: str | None = None,
    similarity: float | None = None,
) -> dict[str, Any]:
    """Record *submitted* as refused by *gate* when a journal is wired; return *refusal*, the same object.

    Never raises: ``WriteJournal.log_rejected_write`` owns that contract.
    """
    if journal is not None:
        await journal.log_rejected_write(submitted.rejected(
            gate, refusal, matched_memory_id=matched_memory_id, similarity=similarity,
        ))
    return refusal


class RecordingMarkupGuard(Middleware):
    """The boundary markup guard, recording each add_memory call it refuses itself.

    A refusal is the guard raising ``ToolError`` before it forwarded; a
    ``ToolError`` raised further in, after forwarding, is not the guard's and is
    re-raised unrecorded. Every other tool passes straight to the guard.
    """

    def __init__(self, guard: MarkupGuardMiddleware, journal: WriteJournal) -> None:
        self._guard = guard
        self._journal = journal

    @property
    def guard(self) -> MarkupGuardMiddleware:
        return self._guard

    async def on_call_tool(self, context, call_next):
        if context.message.name != _RECORDED_TOOL:
            return await self._guard.on_call_tool(context, call_next)
        submitted = _submitted_from_arguments(dict(context.message.arguments or {}))
        forwarded = False

        async def forward(forwarded_context):
            nonlocal forwarded
            forwarded = True
            return await call_next(forwarded_context)

        try:
            return await self._guard.on_call_tool(context, forward)
        except ToolError as exc:
            if not forwarded:
                await record_rejected_write(
                    self._journal, submitted, RejectingGate.MCP_MARKUP, _refusal_payload(exc),
                )
            raise


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _submitted_from_arguments(arguments: Mapping[str, Any]) -> SubmittedWrite:
    content = arguments.get('content')
    metadata = arguments.get('metadata')
    return SubmittedWrite(
        content=content if isinstance(content, str) else json.dumps(content, default=repr),
        category=_str_or_none(arguments.get('category')),
        metadata=metadata if isinstance(metadata, dict) else None,
        project_id=_str_or_none(arguments.get('project_id')),
        agent_id=_str_or_none(arguments.get('agent_id')),
        session_id=_str_or_none(arguments.get('session_id')),
    )


def _refusal_payload(exc: ToolError) -> dict[str, Any]:
    """The guard's JSON refusal as raised, for storage; a non-JSON message is kept as ``error``."""
    try:
        decoded = json.loads(str(exc))
    except ValueError:
        decoded = None
    return decoded if isinstance(decoded, dict) else {'error': str(exc)}
