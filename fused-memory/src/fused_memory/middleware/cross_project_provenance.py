"""Stamps a submit_task filing whose origin project differs from the project it goes into (docs/task-authoring.md §1 "Filing into another project")."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from shared.filing_origin import FILED_FROM_PROJECT_KEY, filed_from_project
from shared.project_id import normalize_project_id

from fused_memory.middleware.metadata_dict import raw_metadata_dict
from fused_memory.models.scope import resolve_project_id

__all__ = [
    'RunProjectLookup',
    'StampedFiling',
    'cross_project_line',
    'no_reconciliation_runs',
    'render_cross_project_filing_guidance',
    'with_cross_project_provenance',
]

logger = logging.getLogger(__name__)

RunProjectLookup = Callable[[str], str | None]


def no_reconciliation_runs(run_id: str) -> None:
    """The run lookup of a server running no reconciliation: no run is ever in flight."""
    return None


@dataclass(frozen=True)
class StampedFiling:
    description: str | None
    metadata: dict[str, Any]


def cross_project_line(origin: str, target: str) -> str:
    """The sentence a cross-project filing's description opens with."""
    return f'Cross-project filing: routed from {origin} into {target}.'


def render_cross_project_filing_guidance() -> str:
    """The Stage 2 prompt's rules for filing new work into another project, as unindented bullets."""
    return (
        "- Write the description in the target project's terms. Do not open it with a "
        "sentence that frames the task as this project's own filing, such as "
        '"Filed by <this project> reconciliation Stage 2 (run ...)".\n'
        f"- Set `metadata.{FILED_FROM_PROJECT_KEY}` to this cycle's project_id, beside "
        "the `_causation_id`.\n"
        "- The submit_task boundary prepends one cross-project provenance sentence naming "
        "both projects, so do not write your own."
    )


def with_cross_project_provenance(
    description: str | None,
    metadata: str | dict[str, Any] | None,
    *,
    project_root: str,
    known_projects: Mapping[str, str],
    run_project: RunProjectLookup,
) -> StampedFiling:
    """The filing as it should be stored: stamped when its origin is known and is not its target."""
    resolved = raw_metadata_dict(metadata, source='cross_project_provenance')
    origin = _origin(resolved, run_project)
    target = _target(project_root, known_projects)
    if origin is None or origin == target:
        return StampedFiling(description, dict(resolved))
    logger.info(
        'cross-project filing from %s into %s (project_root=%s) stamped',
        origin, target, project_root,
    )
    return StampedFiling(
        _prefixed(description, cross_project_line(origin, target)),
        {**resolved, FILED_FROM_PROJECT_KEY: origin},
    )


def _origin(metadata: Mapping[str, Any], run_project: RunProjectLookup) -> str | None:
    causation_id = metadata.get('_causation_id')
    run_origin = run_project(causation_id) if isinstance(causation_id, str) else None
    if run_origin is not None:
        return normalize_project_id(run_origin)
    return filed_from_project(metadata)


def _target(project_root: str, known_projects: Mapping[str, str]) -> str:
    roots = {root: project_id for project_id, root in known_projects.items()}
    return normalize_project_id(resolve_project_id(project_root, roots))


def _prefixed(description: str | None, line: str) -> str | None:
    if not description or description.startswith(line):
        return description
    return f'{line}\n\n{description}'
