"""Deletion tombstones for the MCP ``delete_memory`` tool (task 4861).

Every LLM-issued Mem0 delete goes through that tool. Without a tombstone, a
deliberate delete answers ``get_memory_by_id`` with a bare ``{'found': False}``,
indistinguishable from silent data loss (the recon-gate-165 audit dead-end).

The tool calls two functions here, one on each side of the service delete:

- :func:`read_delete_victim`, BEFORE the delete, because there is no read path
  to a deleted point id.
- :func:`tombstone_confirmed_delete`, AFTER it, which writes one batch of
  tombstones for the target and every cascaded child, but only when the service
  confirmed the delete.

Both are fail-safe: a tombstone describes a delete and never vetoes or alters
one. ``consolidate_memories`` makes its own pre-delete read through
:func:`read_record_before_delete`, the policy beneath
:func:`read_delete_victim`, because it also needs the record's content. The
coverage map of which delete paths tombstone lives in
``reconciliation/mem0_tombstone.py``'s module docstring.
"""

from __future__ import annotations

import logging
from typing import Any

from fused_memory.models.enums import SourceStore
from fused_memory.reconciliation.citation_verifier import is_concrete_memory_id
from fused_memory.reconciliation.mem0_tombstone import (
    record_mem0_deletion_tombstones,
    victim_from_record,
)

logger = logging.getLogger(__name__)

MCP_DELETE_MEMORY_DELETER = 'mcp_delete_memory'


async def read_record_before_delete(
    memory_service, project_id: str, memory_id: str, *, deleting_tool: str
) -> dict | None:
    """*memory_id*'s record, read while it still exists, or None.

    A failed read answers None with one WARNING naming *deleting_tool*: the
    read is tombstone enrichment, and an enrichment miss must never veto the
    delete.
    """
    try:
        return await memory_service.get_memory_by_id(
            project_id=project_id, memory_id=memory_id
        )
    except Exception:
        logger.warning(
            '%s: could not read %s before deleting it; its tombstone will carry '
            'the id alone, without metadata or created_at',
            deleting_tool,
            memory_id,
            exc_info=True,
            extra={'project_id': project_id, 'memory_id': memory_id},
        )
        return None


async def read_delete_victim(memory_service, project_id: str, memory_id: str) -> dict:
    """The tombstone victim for *memory_id*; id-only when the read misses or fails."""
    record = await read_record_before_delete(
        memory_service, project_id, memory_id, deleting_tool='delete_memory'
    )
    return victim_from_record(memory_id, record)


async def _verified_survivor(
    memory_service, project_id: str, replacement_memory_id: str | None
) -> str | None:
    """*replacement_memory_id* when it is a concrete id that still resolves, else None.

    Probed AFTER the delete, which also rejects a replacement this same call
    destroyed. The citation gate cannot be relied on here: it reads the
    replacement only when live task citers exist.
    """
    if replacement_memory_id is None or not is_concrete_memory_id(replacement_memory_id):
        return None
    try:
        exists = await memory_service.memory_exists(
            replacement_memory_id, store=SourceStore.mem0, project_id=project_id
        )
    except Exception:
        logger.warning(
            'delete_memory: could not verify replacement %s after the delete; '
            'its tombstones will not name it as the absorber',
            replacement_memory_id,
            exc_info=True,
            extra={'project_id': project_id, 'memory_id': replacement_memory_id},
        )
        return None
    return replacement_memory_id if exists is True else None


async def tombstone_confirmed_delete(
    memory_service,
    project_id: str,
    victim: dict,
    result: Any,
    *,
    agent_id: str | None,
    causation_id: str,
    replacement_memory_id: str | None,
) -> dict[str, Any]:
    """Tombstone every record a confirmed delete destroyed; return envelope keys.

    Returns ``{}`` unless *result* reports ``status == 'deleted'``. Otherwise
    the victims are the service's ``cascaded_child_ids`` (id-only: their
    records were never read) plus *victim*, written in ONE batch, and the
    returned ``tombstones_written`` / ``tombstones_expected`` pair tells the
    caller whether the audit trail landed. The writer is fail-safe, so its 0 is
    not proof of success, and an MCP caller cannot read the server log.

    *replacement_memory_id* becomes every row's ``absorbed_by`` only once
    :func:`_verified_survivor` confirms it. A supplied replacement that is not
    stamped is reported back as ``tombstone_replacement_unverified`` rather
    than dropped in silence.
    """
    if not isinstance(result, dict) or result.get('status') != 'deleted':
        return {}
    victims = [
        victim_from_record(child_id, None)
        for child_id in result.get('cascaded_child_ids') or []
    ] + [victim]
    absorbed_by = await _verified_survivor(memory_service, project_id, replacement_memory_id)
    written = 0
    try:
        written = await record_mem0_deletion_tombstones(
            memory_service,
            project_id,
            victims,
            deleter=MCP_DELETE_MEMORY_DELETER,
            deleting_run_id=causation_id,
            deleting_agent_id=agent_id,
            absorbed_by=absorbed_by,
        )
    except Exception:
        logger.warning(
            'delete_memory: tombstone write raised for %d deleted record(s); '
            'the deletes themselves stand and remain journaled',
            len(victims),
            exc_info=True,
            extra={'project_id': project_id, 'run_id': causation_id},
        )
    if written < len(victims):
        logger.warning(
            'delete_memory: %d of %d deleted record(s) tombstoned; the rest are '
            'gone without an audit row',
            written,
            len(victims),
            extra={'project_id': project_id, 'run_id': causation_id},
        )
    envelope: dict[str, Any] = {
        'tombstones_written': written,
        'tombstones_expected': len(victims),
    }
    if replacement_memory_id is not None and absorbed_by is None:
        envelope['tombstone_replacement_unverified'] = replacement_memory_id
    return envelope
