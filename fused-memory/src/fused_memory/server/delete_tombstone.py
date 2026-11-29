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
one. The coverage map of which delete paths tombstone lives in
``reconciliation/mem0_tombstone.py``'s module docstring.
"""

from __future__ import annotations

import logging
from typing import Any

from fused_memory.reconciliation.mem0_tombstone import (
    record_mem0_deletion_tombstones,
    victim_from_record,
)

logger = logging.getLogger(__name__)

MCP_DELETE_MEMORY_DELETER = 'mcp_delete_memory'


async def read_delete_victim(memory_service, project_id: str, memory_id: str) -> dict:
    """The tombstone victim for *memory_id*, read while the record still exists.

    A failed read degrades to an id-only victim with one WARNING: the read is
    tombstone enrichment, and an enrichment miss must never veto the delete.
    """
    try:
        record = await memory_service.get_memory_by_id(project_id, memory_id)
    except Exception:
        logger.warning(
            'delete_memory: could not read %s before deleting it; its tombstone '
            'will carry the id alone, without metadata or created_at',
            memory_id,
            exc_info=True,
            extra={'project_id': project_id, 'memory_id': memory_id},
        )
        record = None
    return victim_from_record(memory_id, record)


async def tombstone_confirmed_delete(
    memory_service,
    project_id: str,
    victim: dict,
    result: Any,
    *,
    agent_id: str | None,
    causation_id: str,
) -> dict[str, Any]:
    """Tombstone every record a confirmed delete destroyed; return envelope keys.

    Returns ``{}`` unless *result* reports ``status == 'deleted'``. Otherwise
    the victims are the service's ``cascaded_child_ids`` (id-only: their
    records were never read) plus *victim*, written in ONE batch, and the
    returned ``tombstones_written`` / ``tombstones_expected`` pair tells the
    caller whether the audit trail landed. The writer is fail-safe, so its 0 is
    not proof of success, and an MCP caller cannot read the server log.
    """
    if not isinstance(result, dict) or result.get('status') != 'deleted':
        return {}
    victims = [
        victim_from_record(child_id, None)
        for child_id in result.get('cascaded_child_ids') or []
    ] + [victim]
    written = 0
    try:
        written = await record_mem0_deletion_tombstones(
            memory_service,
            project_id,
            victims,
            deleter=MCP_DELETE_MEMORY_DELETER,
            deleting_run_id=causation_id,
            deleting_agent_id=agent_id,
            absorbed_by=None,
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
    return {'tombstones_written': written, 'tombstones_expected': len(victims)}
