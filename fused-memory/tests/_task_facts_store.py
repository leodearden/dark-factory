"""A real SqliteTaskBackend seeded for live-task-facts tests (plans/live-task-facts-at-recall-prd.md)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from _out_of_band_task_writes import write_task_out_of_band

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig


@dataclass(frozen=True)
class TaskFactsStore:
    """The tasks one project files under *root* in a real store.

    ``dataclasses.replace(store, project_id=..., root=...)`` gives another
    project's view onto the same backend.
    """

    backend: SqliteTaskBackend
    project_id: str
    root: str

    @property
    def known_projects(self) -> dict[str, str]:
        return {self.project_id: self.root}

    async def add(self, title: str, *, status: str | None = None) -> str:
        task_id = (await self.backend.add_task(project_root=self.root, title=title))['id']
        if status is not None:
            write_task_out_of_band(self.root, task_id, status=status)
        return task_id

    def merge(self, task_id: str, commit: str) -> None:
        write_task_out_of_band(
            self.root, task_id, status='done',
            metadata=json.dumps({'done_provenance': {'kind': 'merged', 'commit': commit}}),
        )


@asynccontextmanager
async def open_task_facts_store(tmp_path: Path, project_id: str) -> AsyncIterator[TaskFactsStore]:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    try:
        yield TaskFactsStore(backend, project_id, str(tmp_path / 'proj'))
    finally:
        await backend.close()
