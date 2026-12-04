"""Record add_memory's soft-blocked writes in the write journal's ``rejected_writes`` table."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware

from fused_memory.services.rejected_writes import RejectingGate, SubmittedWrite
from fused_memory.utils.validation import PathShapedProjectIdError, canonicalize_project_id

if TYPE_CHECKING:
    from shared.mcp_markup_middleware import MarkupGuardMiddleware

    from fused_memory.services.write_journal import WriteJournal

logger = logging.getLogger(__name__)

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

    Never raises, so a recording failure can never replace the refusal.
    """
    if journal is None:
        return refusal
    try:
        await journal.log_rejected_write(submitted.rejected(
            gate, refusal, matched_memory_id=matched_memory_id, similarity=similarity,
        ))
    except Exception:
        logger.exception('rejected_write recording failed for gate %s; refusal unaffected', gate.value)
    return refusal


class RecordingMarkupGuard(Middleware):
    """The boundary markup guard, recording each add_memory call it refuses itself.

    A refusal is the guard raising ``ToolError`` before it forwarded; a
    ``ToolError`` raised further in, after forwarding, is not the guard's and is
    re-raised unrecorded. Every other tool passes straight to the guard. A field
    the leak swallowed is filled from the refusal's ``repaired_call``, and
    ``content`` is always the raw submission.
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
        raw_arguments = dict(context.message.arguments or {})
        forwarded = False

        async def forward(context):
            nonlocal forwarded
            forwarded = True
            return await call_next(context)

        try:
            return await self._guard.on_call_tool(context, forward)
        except ToolError as exc:
            if not forwarded:
                await self._record_refusal(raw_arguments, exc)
            raise

    async def _record_refusal(self, raw_arguments: Mapping[str, Any], exc: ToolError) -> None:
        """Never raises: an escape here would replace the refusal, and the bridge fails open on it."""
        try:
            refusal = _refusal_payload(exc)
            submitted = _submitted_write(raw_arguments, refusal.get('repaired_call'))
            await record_rejected_write(self._journal, submitted, RejectingGate.MCP_MARKUP, refusal)
        except Exception:
            logger.exception('rejected_write recording failed for add_memory; refusal unaffected')


def _first_str(*candidates: object) -> str | None:
    return next((value for value in candidates if isinstance(value, str)), None)


def _first_dict(*candidates: object) -> dict[str, Any] | None:
    return next((value for value in candidates if isinstance(value, dict)), None)


def _canonical_project_id(project_id: str | None) -> str | None:
    """*project_id* as the tool-body gates record it, so one project groups under one key; a path-shaped one as sent."""
    if project_id is None:
        return None
    try:
        return canonicalize_project_id(project_id)
    except PathShapedProjectIdError:
        return project_id


def _submitted_write(arguments: Mapping[str, Any], repaired_call: object) -> SubmittedWrite:
    repaired: Mapping[str, Any] = repaired_call if isinstance(repaired_call, Mapping) else {}

    def attribution(name: str) -> str | None:
        return _first_str(arguments.get(name), repaired.get(name))

    content = arguments.get('content')
    return SubmittedWrite(
        content=content if isinstance(content, str) else json.dumps(content, default=repr),
        category=attribution('category'),
        metadata=_first_dict(arguments.get('metadata'), repaired.get('metadata')),
        project_id=_canonical_project_id(attribution('project_id')),
        agent_id=attribution('agent_id'),
        session_id=attribution('session_id'),
    )


def _refusal_payload(exc: ToolError) -> dict[str, Any]:
    """The guard's JSON refusal as raised, for storage; a non-JSON message is kept as ``error``."""
    try:
        decoded = json.loads(str(exc))
    except ValueError:
        decoded = None
    return decoded if isinstance(decoded, dict) else {'error': str(exc)}
