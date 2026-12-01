"""Layer-1 journaling: exactly one ``write_ops`` row per operation, written on exit.

Every Layer-1 producer journals through :func:`journaled_op`. An exception or
cancellation escaping the body journals a failure naming the exception's class;
:meth:`JournaledOp.fail` records a value failure with its reason verbatim; a
clean exit journals success.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fused_memory.services.write_journal import WriteJournal


class JournaledOp:
    """One Layer-1 operation in flight."""

    def __init__(self, write_op_id: str) -> None:
        self._write_op_id = write_op_id
        self._failure: str | None = None
        self.result_summary: dict | str | None = None

    @property
    def write_op_id(self) -> str:
        return self._write_op_id

    @property
    def failure(self) -> str | None:
        return self._failure

    def fail(self, reason: str) -> None:
        """Record that the operation ran and failed without raising."""
        self._failure = reason


@asynccontextmanager
async def journaled_op(
    journal: WriteJournal,
    operation: str,
    params: Mapping[str, Any],
    *,
    source: str,
    kind: str = 'write',
    provenance: str | None = None,
    project_id: str | None,
    agent_id: str | None = None,
    session_id: str | None = None,
    causation_id: str | None = None,
    write_op_id: str | None = None,
) -> AsyncIterator[JournaledOp]:
    op = JournaledOp(write_op_id or str(uuid.uuid4()))
    params_at_entry = dict(params)
    provenance_kwarg = {} if provenance is None else {'provenance': provenance}

    async def journal_exit(
        *, success: bool, error: str | None, result_summary: dict | str | None
    ) -> None:
        await journal.log_write_op(
            write_op_id=op.write_op_id,
            causation_id=causation_id,
            source=source,
            operation=operation,
            project_id=project_id,
            agent_id=agent_id,
            session_id=session_id,
            kind=kind,
            params=params_at_entry,
            result_summary=result_summary,
            success=success,
            error=error,
            **provenance_kwarg,
        )

    try:
        yield op
    except BaseException as exc:
        await journal_exit(
            success=False, error=f'{type(exc).__name__}: {exc}', result_summary=None
        )
        raise
    await journal_exit(
        success=op.failure is None, error=op.failure, result_summary=op.result_summary
    )
