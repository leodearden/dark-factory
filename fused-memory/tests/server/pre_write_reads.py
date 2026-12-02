"""The task-store reads a write tool makes before its store write.

A write tool's completion-claim gate reads task facts before the service
write; its reply's ``task_facts`` echo reads after it. A test pinning the
gate's own read takes the reads made before the first write.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import DEFAULT, AsyncMock


def reads_before(service_call: AsyncMock, get_task_facts: AsyncMock) -> list[dict[str, Any]]:
    """The kwargs of every *get_task_facts* await made before *service_call*'s first await.

    The list fills when the tool awaits *service_call*, which keeps returning
    its configured ``return_value``. It stays empty when the tool never writes.
    """
    reads: list[dict[str, Any]] = []
    first_write = True

    def capture_on_first_write(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal first_write
        if first_write:
            reads[:] = [dict(call.kwargs) for call in get_task_facts.await_args_list]
            first_write = False
        return DEFAULT

    service_call.side_effect = capture_on_first_write
    return reads
