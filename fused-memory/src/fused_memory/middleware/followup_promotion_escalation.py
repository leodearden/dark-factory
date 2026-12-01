"""One folded escalation per project for a follow-up promotion that failed (task 11541).

A trigger's write has committed by the time its promotion runs (plans/follow-up-filing-shape-prd.md
§3 decision 14), so the call cannot fail; a held task the promotion missed would otherwise wait
behind its holder with nothing saying so. The repromote sweep, which re-drives those promotions,
files here too when one of its steps fails. Filing is blocking queue I/O, so a caller on the
event loop runs it in a thread. It never raises.
"""

from __future__ import annotations

import logging

from fused_memory.middleware._folded_escalation import file_folded_escalation
from fused_memory.middleware.followup_hold import PromotionStage

logger = logging.getLogger(__name__)

ANCHOR_TASK_ID = 'followup-promotion-failure'
_AGENT_ROLE = 'fused-memory/followup-hold'
_CATEGORY = 'followup_promotion_failed'
_LOG_LABEL = 'followup_promotion_failed'
_NO_SINGLE_TASK = 'none: no single task, a store the repromote sweep could not read'

_SUGGESTED_ACTION = (
    'A dependent or citation promotion needs nothing: the repromote sweep re-drives it from the '
    'store within followup_hold.repromote_interval_seconds. A holder release is finished by '
    'repeating set_task_status(holder, <status>, release_holder=True). A combine is finished by a '
    'human remove_dependency(task, holder). A failure that recurs is a task-backend fault for a '
    'human. See docs/task-authoring.md §3.4.'
)


def file_followup_promotion_failure(
    project_root: str | None, *, stage: PromotionStage, task_id: str | None, error: BaseException,
) -> str | None:
    """File, or fold into the pending one, the project's promotion-failure escalation.

    *stage* names the promotion that failed. *task_id* is the task whose trigger it served, or the
    sweep's seed; None for a sweep read. Returns the escalation id, or None when nothing could be
    filed.
    """
    subject = _NO_SINGLE_TASK if task_id is None else task_id
    detail = '\n'.join((
        f'project_root={project_root!r}',
        f'stage={stage}',
        f'task_id={subject}',
        f'error_type={type(error).__name__}',
        f'error={error}',
    ))
    return file_folded_escalation(
        project_root,
        anchor_task_id=ANCHOR_TASK_ID,
        agent_role=_AGENT_ROLE,
        category=_CATEGORY,
        severity='blocking',
        summary=_summary(project_root, stage, task_id),
        detail=detail,
        suggested_action=_SUGGESTED_ACTION,
        logger=logger,
        log_label=_LOG_LABEL,
        context=f'stage={stage} task_id={subject} project_root={project_root!r}',
        level=1,
    )


def _summary(project_root: str | None, stage: PromotionStage, task_id: str | None) -> str:
    if stage == PromotionStage.REPROMOTE_SWEEP:
        named = '' if task_id is None else f' at task {task_id}'
        return f'Follow-up repromote sweep failed in {project_root}{named}'
    return f'Follow-up promotion {stage} failed after its trigger landed (task {task_id})'
