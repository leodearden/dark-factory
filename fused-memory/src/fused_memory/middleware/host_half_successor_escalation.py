"""One folded escalation per project for a found_on_main host-half gate that could not be filed (task 12750).

Task 4615's step 5c files the pure gate carrying a found_on_main close's host half. The close has
already committed when that filing runs, so a failure cannot fail it, and nothing retries the
filing; this alarm is what keeps it from being silent. Filing is blocking queue I/O, so a caller
on the event loop runs it in a thread. It never raises.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from fused_memory.middleware._folded_escalation import file_folded_escalation

logger = logging.getLogger(__name__)

ANCHOR_TASK_ID = 'host-half-successor-failure'
_AGENT_ROLE = 'fused-memory/host-half-successor'
_CATEGORY = 'host_half_successor_failed'
_LOG_LABEL = 'host_half_successor_escalation'

_SUGGESTED_ACTION = (
    'The found_on_main close stands, but the deterministic pure gate carrying its host half (run '
    'the installer, enable the unit) was not filed, and nothing retries it. Run '
    'fused-memory/scripts/audit_found_on_main_host_half.py --project-root <main checkout>: it lists '
    'every close still missing its host half. Later failures fold into this record, so it names '
    'only the first. File each missing gate by hand per docs/task-authoring.md §5 "Filing the host '
    'half", or resolve this record if the host half was already executed.'
)


def file_host_half_successor_failure(
    project_root: str | None,
    *,
    parent_id: str,
    tag: str | None,
    host_paths: Sequence[str],
    reason: str,
) -> str | None:
    """File, or fold into the pending one, the project's host-half filing-failure escalation.

    *parent_id* is the found_on_main task whose host-half gate was not filed, and *reason* why.
    Returns the escalation id, or None when nothing could be filed.
    """
    detail = '\n'.join((
        f'project_root={project_root!r}',
        f'parent_task_id={parent_id}',
        f'tag={tag}',
        f'host_paths={", ".join(host_paths)}',
        f'reason={reason}',
    ))
    return file_folded_escalation(
        project_root,
        anchor_task_id=ANCHOR_TASK_ID,
        agent_role=_AGENT_ROLE,
        category=_CATEGORY,
        severity='blocking',
        summary=f'Host half of found_on_main task {parent_id} was not filed as a pure gate',
        detail=detail,
        suggested_action=_SUGGESTED_ACTION,
        logger=logger,
        log_label=_LOG_LABEL,
        context=f'parent={parent_id} project_root={project_root!r}',
        level=1,
    )
