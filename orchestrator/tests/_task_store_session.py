"""A stateful in-process fused-memory double: it applies writes and can refuse a done write.

``TaskStoreMcpSession`` answers reads from a full task table but leaves writes
unapplied. ``AppliedWritesTaskStoreSession`` applies ``set_task_status`` and a
merge or replace ``update_task`` to that table, so a real ``Scheduler`` sees on
its next tick what the previous one wrote. A ``done`` write for a task named in
``refuse_done_for`` is answered with fused-memory's phantom-done refusal, the
payload ``scheduler.extract_structured_rejection`` parses into a
``DoneGateRejection``; the row is left unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from _scheduler_pass_scenario import TaskStoreMcpSession


class AppliedWritesTaskStoreSession(TaskStoreMcpSession):
    def __init__(
        self,
        tasks: list[dict],
        *,
        refuse_done_for: Iterable[str] = (),
        external_statuses: dict[str, str] | None = None,
    ) -> None:
        super().__init__(tasks, external_statuses or {})
        self._refuse_done_for = frozenset(refuse_done_for)

    def row(self, task_id: str) -> dict:
        return self._table[task_id]

    async def call_tool(self, name: str, arguments: dict, timeout: float = 30) -> dict:
        reply = await super().call_tool(name, arguments, timeout)
        if name in self.failing:
            return reply
        if name == 'set_task_status':
            return self._apply_status(arguments, reply)
        if name == 'update_task':
            self._apply_metadata(arguments)
        return reply

    def _apply_status(self, arguments: dict, reply: dict) -> dict:
        task_id = str(arguments['id'])
        status = arguments['status']
        if status == 'done' and task_id in self._refuse_done_for:
            return self._envelope(json.dumps(self._phantom_done_refusal(task_id)))
        self.set_status(task_id, status)
        return reply

    def _phantom_done_refusal(self, task_id: str) -> dict:
        declared = list(self._table[task_id].get('metadata', {}).get('files', []))
        return {
            'success': False,
            'error': 'done_gate_missing_files',
            'task_id': task_id,
            'missing_files': declared,
            'files_checked': declared,
            'hint': 'Cannot mark task done: files listed in metadata.files do not exist.',
        }

    def _apply_metadata(self, arguments: dict) -> None:
        task_id = str(arguments['id'])
        incoming = arguments['metadata']
        patch = json.loads(incoming) if isinstance(incoming, str) else dict(incoming)
        mode = arguments.get('metadata_mode', 'merge')
        current = self._table[task_id].get('metadata') or {}
        if mode == 'merge':
            merged = {**current, **patch}
        elif mode == 'replace':
            merged = patch
        else:
            raise NotImplementedError(f'AppliedWritesTaskStoreSession: metadata_mode {mode!r}')
        self._table[task_id] = {**self._table[task_id], 'metadata': merged}
