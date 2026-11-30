"""A follow-up filed while its spawned_from parent is unfinished is born depending on it (docs/task-authoring.md §3.5)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from shared.filing_origin import filed_from_project
from shared.task_statuses import ACTIVE

from fused_memory.backends.task_backend_errors import TaskNotFoundError
from fused_memory.middleware.add_task_dependencies import with_dependency_edge
from fused_memory.middleware.curator_types import spawned_from_of
from fused_memory.middleware.followup_hold import filed_as_followup, is_holder
from fused_memory.middleware.metadata_dict import raw_metadata_dict
from fused_memory.models.scope import resolve_project_id

if TYPE_CHECKING:
    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol

__all__ = ['with_unfinished_parent_edge']

_METADATA_SOURCE: Final = 'followup_parent'


async def with_unfinished_parent_edge(
    tm: TaskBackendProtocol, project_root: str, kwargs: Mapping[str, object], metadata: object,
) -> dict[str, Any]:
    """The ``add_task`` arguments of a birth, with an edge on its parent when the birth is a follow-up of an unfinished, dispatchable task.

    Any other birth comes back unchanged. A backend error other than a missing parent propagates.
    """
    parent_id = _named_parent(metadata, project_root)
    if parent_id is None or not await _waits_on(tm, project_root, parent_id):
        return dict(kwargs)
    return {**kwargs, 'dependencies': with_dependency_edge(kwargs.get('dependencies'), parent_id)}


def _named_parent(metadata: object, project_root: str) -> str | None:
    """The task id of the filing's own project that a follow-up filing's spawned_from names, or None for any other filing."""
    fields = raw_metadata_dict(metadata, source=_METADATA_SOURCE)
    if not filed_as_followup(fields) or filed_from_project(fields) not in (None, resolve_project_id(project_root)):
        return None
    parent_id = spawned_from_of(fields)
    return parent_id if parent_id is not None and parent_id.isdecimal() else None


async def _waits_on(tm: TaskBackendProtocol, project_root: str, parent_id: str) -> bool:
    """Whether the parent exists, is unfinished, and is not the follow-up holder, which never dispatches."""
    try:
        parent = await tm.get_task(parent_id, project_root)
    except TaskNotFoundError:
        return False
    return parent.get('status') in ACTIVE and not is_holder(parent)
