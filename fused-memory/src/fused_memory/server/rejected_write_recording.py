"""Record add_memory's soft-blocked writes in the write journal's ``rejected_writes`` table."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_memory.services.rejected_writes import RejectingGate, SubmittedWrite

if TYPE_CHECKING:
    from fused_memory.services.write_journal import WriteJournal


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
