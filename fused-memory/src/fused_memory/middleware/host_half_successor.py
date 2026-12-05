"""File the pure gate for the host half a found_on_main close leaves unexecuted (task 4615).

A found_on_main close bypasses the architect planning where docs/task-authoring.md
§5 "Filing the host half" asks for host-state mutation to be split out. When such
a close lands on a non-deterministic task whose ``metadata.files`` names
host-install artifacts (rule: ``shared.host_half``), this module files that split
at close time: one deterministic pure gate depending on the closed task, unless a
deterministic task already depends on it or names it in ``spawned_from``. A
filing failure, or a cancelled filing, is logged once and filed to the
project's folded ``host_half_successor_failed`` escalation
(``host_half_successor_escalation.py``), and never fails the status write that
triggered it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any

from shared.host_half import found_on_main_host_half, is_host_half_successor
from shared.pure_gate_provenance import PureGateTrigger, pure_gate_stamped
from shared.task_statuses import TaskStatus

from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
from fused_memory.middleware.deterministic_task_guard import deterministic_task_error
from fused_memory.middleware.host_half_successor_escalation import file_host_half_successor_failure
from fused_memory.middleware.metadata_dict import raw_metadata_dict

__all__ = [
    'HOST_HALF_SUCCESSOR_SOURCE',
    'HostHalfOutcome',
    'HostHalfOutcomeKind',
    'file_host_half_successor',
    'unexecuted_host_half',
]

logger = logging.getLogger(__name__)

HOST_HALF_SUCCESSOR_SOURCE = 'host-half-successor'
_SUCCESSOR_SCAN_FIELDS = ('dependencies', 'metadata.task_kind', 'metadata.spawned_from')


class HostHalfOutcomeKind(StrEnum):
    FILED = 'filed'
    SKIPPED_EXISTING_SUCCESSOR = 'skipped_existing_successor'
    FAILED = 'failed'


@dataclass(frozen=True)
class HostHalfOutcome:
    kind: HostHalfOutcomeKind
    successor_id: str | None = None
    detail: str | None = None


def unexecuted_host_half(before: object, provenance: object) -> tuple[str, ...]:
    """The host-install paths a done-write stamping *provenance* leaves unexecuted on the task read as *before*."""
    task: Mapping[str, Any] = before if isinstance(before, Mapping) else {}
    metadata = raw_metadata_dict(task.get('metadata'), source='host_half_successor.unexecuted_host_half')
    kind = provenance.get('kind') if isinstance(provenance, Mapping) else None
    return found_on_main_host_half(metadata, kind)


def _successor_title(parent_id: str, host_paths: Sequence[str]) -> str:
    names = ', '.join(PurePosixPath(path).name for path in host_paths)
    return f'Install the host half of task {parent_id} on the host: {names}'


def _runbook(parent: Mapping[str, Any], parent_id: str, project_root: str, host_paths: Sequence[str]) -> str:
    provenance = raw_metadata_dict(
        parent.get('metadata'), source='host_half_successor.runbook',
    ).get('done_provenance')
    commit = provenance.get('commit') if isinstance(provenance, Mapping) else None
    listed = '\n'.join(f'- {path}' for path in host_paths)
    return (
        f'Task {parent_id} ("{parent.get("title") or ""}") was closed found_on_main at commit '
        f'{commit or "(not recorded)"}. Its metadata.files names host-install artifacts, which take '
        f'effect only once installed onto the host:\n{listed}\n\n'
        f'Run the installer(s) from the project root ({project_root}) and confirm the unit is listed '
        '(systemctl --user list-unit-files, systemctl --user list-timers).\n'
        'If the host half was already executed or is not needed, resolve this gate recording that.\n'
        "If a repeatable deploy is wanted, file a task_kind='deterministic' before_done deploy naming "
        'the installer (docs/task-authoring.md §5 "Filing the host half").'
    )


def _successor_metadata(parent_id: str, host_paths: Sequence[str]) -> dict[str, object]:
    return pure_gate_stamped(
        {
            'execution_class': 'operational',
            'spawned_from': parent_id,
            'source': HOST_HALF_SUCCESSOR_SOURCE,
            'files': list(host_paths),
        },
        PureGateTrigger.EXECUTION_CLASS_OPERATIONAL,
    )


def _failed(parent_id: str, reason: str, *, exc_info: bool = False) -> HostHalfOutcome:
    logger.error('host_half_successor_failed: parent=%s reason=%s', parent_id, reason, exc_info=exc_info)
    return HostHalfOutcome(HostHalfOutcomeKind.FAILED, detail=reason)


async def _existing_successor_id(
    tm: TaskBackendProtocol, project_root: str, tag: str | None, parent_id: str,
) -> str | None:
    rows = await tm.get_tasks(project_root, tag, fields=list(_SUCCESSOR_SCAN_FIELDS))
    for row in rows['tasks']:
        if is_host_half_successor(row, parent_id):
            return str(row['id'])
    return None


async def _file(
    tm: TaskBackendProtocol,
    *,
    parent_id: str,
    project_root: str,
    tag: str | None,
    host_paths: Sequence[str],
) -> HostHalfOutcome:
    existing_id = await _existing_successor_id(tm, project_root, tag, parent_id)
    if existing_id is not None:
        logger.info('host_half_successor_skipped: parent=%s existing=%s', parent_id, existing_id)
        return HostHalfOutcome(HostHalfOutcomeKind.SKIPPED_EXISTING_SUCCESSOR, detail=existing_id)
    parent = await tm.get_task(parent_id, project_root, tag)
    metadata = _successor_metadata(parent_id, host_paths)
    # The direct backend insert bypasses the submit-time guards, so the
    # deterministic contract is checked here; it may stat files, so off-loop.
    contract_error = await asyncio.to_thread(
        deterministic_task_error, 'deterministic', dict(metadata), project_root,
    )
    if contract_error is not None:
        return _failed(parent_id, str(contract_error.get('error')))
    added = await tm.add_task(
        project_root=project_root,
        title=_successor_title(parent_id, host_paths),
        description=_runbook(parent, parent_id, project_root, host_paths),
        dependencies=parent_id,
        priority=parent.get('priority'),
        metadata=json.dumps(metadata),
        tag=tag,
        status=TaskStatus.PENDING,
    )
    return HostHalfOutcome(HostHalfOutcomeKind.FILED, successor_id=str(added['id']))


async def file_host_half_successor(
    tm: TaskBackendProtocol,
    *,
    write_lock: asyncio.Lock,
    parent_id: str,
    project_root: str,
    tag: str | None,
    host_paths: Sequence[str],
) -> HostHalfOutcome:
    """File the pure gate carrying *parent_id*'s unexecuted *host_paths*; never fails the caller.

    Under *write_lock* (the project's interceptor write lock), so the
    existing-successor scan and the insert are atomic with respect to other
    interceptor writers. Any failure is returned as ``FAILED`` after one
    ``host_half_successor_failed:`` ERROR line; cancellation logs that same
    line and is re-raised. Either way, once the lock is released, the failure
    is filed to the project's folded ``host_half_successor_failed`` escalation.
    """
    try:
        async with write_lock:
            outcome = await _file(
                tm, parent_id=parent_id, project_root=project_root, tag=tag, host_paths=host_paths,
            )
    except asyncio.CancelledError:
        _failed(parent_id, 'cancelled')
        await _escalate(
            project_root=project_root, tag=tag, parent_id=parent_id, host_paths=host_paths, reason='cancelled',
        )
        raise
    except Exception as exc:
        outcome = _failed(parent_id, f'{type(exc).__name__}: {exc}', exc_info=True)
    if outcome.kind is HostHalfOutcomeKind.FAILED:
        await _escalate(
            project_root=project_root, tag=tag, parent_id=parent_id, host_paths=host_paths,
            reason=str(outcome.detail),
        )
    return outcome


async def _escalate(
    *, project_root: str, tag: str | None, parent_id: str, host_paths: Sequence[str], reason: str,
) -> None:
    await asyncio.to_thread(
        file_host_half_successor_failure,
        project_root, parent_id=parent_id, tag=tag, host_paths=tuple(host_paths), reason=reason,
    )
