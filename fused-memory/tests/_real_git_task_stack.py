"""A real fused-memory task stack over a git-init'd project root, for MCP tool-boundary tests.

SqliteTaskBackend + a TaskInterceptor with no event store
(``EventBuffer(db_path=None)``), served by ``create_mcp_server``. Unlike
``_hermetic_task_stack.hermetic_task_stack``, nothing is patched: the project
root is a fresh ``git init`` repository, so a tool's project-root validation
runs the real resolver, as it does in production. Import it as
``from _real_git_task_stack import real_git_task_stack``.
"""

from __future__ import annotations

import contextlib
import itertools
import subprocess
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from _fastmcp_tool_result import tool_result_dict

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.tools import create_mcp_server


def git_init_root(path: Path) -> str:
    """Create *path* as an empty git repository and return its resolved path."""
    path.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(path)], check=True, capture_output=True)
    return str(path.resolve())


@dataclass(frozen=True)
class RealGitTaskStack:
    """The stack's project root and the backend, interceptor and MCP server serving it."""

    root: str
    backend: SqliteTaskBackend
    interceptor: TaskInterceptor
    server: Any
    _seed_numbers: itertools.count[int] = field(default_factory=lambda: itertools.count(1), repr=False)

    async def seed(self, status: str = 'pending', **fields: Any) -> int:
        """Add a task in *status* through the backend and return its id.

        Each task gets a title of its own, since the store refuses a second
        task with the same title. *fields* go on to ``SqliteTaskBackend.add_task``.
        """
        n = next(self._seed_numbers)
        added = await self.backend.add_task(
            project_root=self.root,
            title=f'task {n}',
            description=f'seeded fixture task {n}',
            status=status,
            **fields,
        )
        return int(added['id'])

    async def call(self, tool: str, **args: Any) -> dict[str, Any]:
        """Call the MCP tool *tool* for this stack's root and return the dict it answered.

        A ``project_root`` in *args* replaces the stack's own.
        """
        return tool_result_dict(
            await self.server._tool_manager.call_tool(
                tool, {'project_root': self.root, **args},
            ),
        )


@contextlib.asynccontextmanager
async def real_git_task_stack(tmp_path: Path) -> AsyncIterator[RealGitTaskStack]:
    """Yield a ``RealGitTaskStack`` over a fresh store in a git repository under *tmp_path*."""
    root = git_init_root(tmp_path / 'project')
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=root))
    await backend.start()
    interceptor = TaskInterceptor(backend, None, EventBuffer(db_path=None))
    try:
        yield RealGitTaskStack(
            root, backend, interceptor,
            create_mcp_server(AsyncMock(), task_interceptor=interceptor),
        )
    finally:
        await interceptor.close()
        await backend.close()
