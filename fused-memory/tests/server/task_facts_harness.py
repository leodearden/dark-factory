"""Shared pieces for the tests of the ``task_facts`` reply field (plans/live-task-facts-at-recall-prd.md C3)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest_asyncio
from _task_facts_store import TaskFactsStore, open_task_facts_store
from mcp.server.fastmcp import FastMCP

from fused_memory.middleware.task_facts import NO_TASK_STORE
from fused_memory.server.tools import create_mcp_server

NO_STORE = {'unavailable': NO_TASK_STORE}


def task_facts_store_fixture(project_id: str) -> Callable[..., Any]:
    """A fixture yielding a real task store that files *project_id*'s tasks, open for one test.

    Tests take it by the module-level name it is bound to:
    ``store = task_facts_store_fixture(PROJECT)``.
    """

    @pytest_asyncio.fixture
    async def store(tmp_path: Path) -> AsyncIterator[TaskFactsStore]:
        async with open_task_facts_store(tmp_path, project_id) as opened:
            yield opened

    return store


def served(store: TaskFactsStore, service: Any) -> tuple[FastMCP, AsyncMock]:
    """An MCP server over *service* whose task interceptor reads *store*, and that interceptor.

    Its ``get_task_facts`` is an AsyncMock over the store's read, so a test can
    count its awaits or replace its ``side_effect`` with a failure.
    """
    interceptor = AsyncMock()
    interceptor.get_task_facts = AsyncMock(side_effect=store.backend.get_task_facts)
    server = create_mcp_server(service, task_interceptor=interceptor, known_projects=store.known_projects)
    return server, interceptor


def without_read_at(field: Mapping[str, Any] | None) -> dict[str, Any]:
    """*field* less its ``read_at``, which must be an ISO-8601 timestamp."""
    assert field is not None
    datetime.fromisoformat(field['read_at'])
    return {key: value for key, value in field.items() if key != 'read_at'}
