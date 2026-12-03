"""The entity types fused-memory hands graphiti for one episode.

graphiti decides whether an extracted node is an existing one in its dedupe
prompt, and ``entity_types`` is the only ``add_episode`` lever that reaches that
prompt: each type's docstring is shown there as the node's type description.
The Task type below tells the deciding LLM that a task's number is its
identity. The measurement behind this is in
docs/wrong-binding-edge-sweep-2026-08-27/investigation.md, §5 item 3.
"""

from __future__ import annotations

from pydantic import BaseModel

from fused_memory.utils.canonical_labels import KIND_LABELS
from fused_memory.utils.referent_resolution import ReferentSet


class TaskEntity(BaseModel):
    """A work item identified by its number, written as 'Task 6164' or 'task #6164', or by a
    project-qualified number such as 'reify:605'. The number, together with its project
    qualifier when there is one, is the whole identity of a Task entity. Two Task entities
    are the same entity only when both the number and the qualifier match exactly: 'Task 6164'
    and 'Task 6165' are different entities however similar the surrounding text is, and
    'reify:605' is not 'Task 605'. When no existing entity has the same number and qualifier,
    this is a new entity."""


def entity_types_for(referents: ReferentSet) -> dict[str, type[BaseModel]] | None:
    """The ``entity_types`` for an episode whose write names *referents*; None when it names none."""
    if not referents:
        return None
    return {KIND_LABELS['task']: TaskEntity}
