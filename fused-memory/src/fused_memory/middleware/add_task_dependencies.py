"""The ``dependencies`` argument of ``add_task``: a comma-separated string of task ids.

The birth rules that give a created task an edge (the follow-up holder, the unfinished parent) build
that argument here, so its wire shape has one home. Stdlib only: followup_hold.py imports it.
"""

from __future__ import annotations

__all__ = ['with_dependency_edge']


def with_dependency_edge(dependencies: object, task_id: int | str) -> str:
    """The comma-separated ``add_task`` dependencies with *task_id* appended once."""
    if dependencies is not None and not isinstance(dependencies, str):
        raise TypeError(
            f'add_task dependencies must be a comma-separated id string, got {type(dependencies).__name__}'
        )
    named = [part.strip() for part in (dependencies or '').split(',') if part.strip()]
    if str(task_id) not in named:
        named.append(str(task_id))
    return ','.join(named)
