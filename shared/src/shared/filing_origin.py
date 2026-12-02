"""The project a task filing was filed from; the follow-up parent edge reads it (docs/task-authoring.md §3.5)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from shared.project_id import normalize_project_id

__all__ = ['FILED_FROM_PROJECT_KEY', 'filed_from_project']

FILED_FROM_PROJECT_KEY: Final = 'filed_from_project'


def filed_from_project(metadata: Mapping[str, object]) -> str | None:
    """The normalised project id the filing names as its origin; None when it names none."""
    value = metadata.get(FILED_FROM_PROJECT_KEY)
    if not isinstance(value, str) or not value.strip():
        return None
    return normalize_project_id(value.strip())
