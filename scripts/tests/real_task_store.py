"""A real task store served by the real fused-memory tool functions, for tests.

A plain module rather than a conftest fixture, the same convention as
``committed_git_repo``: conftest appends this directory to ``sys.path``, so
consumers import it by bare name. The store is ``SqliteTaskBackend`` behind
``TaskInterceptor`` and ``create_mcp_server``'s tools, so a test exercises the
write path an MCP client reaches, not a fake of it.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import threading
from collections.abc import Coroutine, Mapping
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import AsyncMock

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.tools import create_mcp_server

_LOOP_TIMEOUT_SECS = 60

_T = TypeVar('_T')


def _git_root(path: Path) -> str:
    path.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(path)], check=True, capture_output=True)
    return str(path.resolve())


class FixtureStore:
    """A real task store served by the real MCP tool functions, driven synchronously.

    SqliteTaskBackend is aiosqlite-backed, so every coroutine runs on one loop,
    owned by a daemon thread; ``call_tool`` is safe from any thread. ``root`` is
    a ``git init``ed project directory under *tmp_path*.
    """

    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path
        self.root = _git_root(tmp_path / 'project')
        self._seeded = 0
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._backend, self._event_buffer, self._interceptor, self._server = self._run(self._build())

    def _run(self, coro: Coroutine[Any, Any, _T]) -> _T:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=_LOOP_TIMEOUT_SECS)

    async def _build(self):
        backend = SqliteTaskBackend(TaskmasterConfig(project_root=self.root))
        await backend.start()
        event_buffer = EventBuffer(db_path=None)
        await event_buffer.initialize()
        interceptor = TaskInterceptor(backend, None, event_buffer)
        return backend, event_buffer, interceptor, create_mcp_server(AsyncMock(), task_interceptor=interceptor)

    def seed(
        self,
        *,
        title: str | None = None,
        description: str | None = None,
        details: str | None = None,
        priority: str | None = None,
        status: str = 'pending',
        metadata: Mapping[str, Any] | None = None,
        root: str | None = None,
    ) -> int:
        """Add one task straight to the backend and return its id."""
        self._seeded += 1
        added = self._run(self._backend.add_task(
            project_root=root or self.root,
            title=title if title is not None else f'fixture task {self._seeded}',
            description=(
                description if description is not None
                else f'seeded completion fixture task {self._seeded}'
            ),
            details=details,
            priority=priority,
            status=status,
            metadata=json.dumps(dict(metadata)) if metadata is not None else None,
        ))
        return int(added['id'])

    def another_root(self, name: str) -> str:
        """A second project served by the same backend and tools, as one fused-memory serves many."""
        return _git_root(self._tmp_path / name)

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """The tool's reply. Called through the tool manager, which passes no request
        context: a tool taking ``ctx`` (``update_task``) cannot read one outside a request."""
        answer = self._run(self._server._tool_manager.call_tool(name, dict(arguments)))
        assert isinstance(answer, dict)
        return answer

    async def _shutdown(self) -> None:
        await self._interceptor.close()
        await self._event_buffer.close()
        await self._backend.close()

    def close(self) -> None:
        try:
            self._run(self._shutdown())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=_LOOP_TIMEOUT_SECS)
            self._loop.close()
