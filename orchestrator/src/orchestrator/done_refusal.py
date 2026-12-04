"""What a human reads when fused-memory refuses a deterministic task's done write.

The summary is the escalation's dedup and reblock-guard signature, so it names
only the refusal's error code; everything an operator needs to clear the
refusal goes in the detail.
"""

from __future__ import annotations

from dataclasses import dataclass

from orchestrator.scheduler import DoneGateRejection, SetTaskStatusRejected

_RESUME = "then resolve this escalation with resolution_action='resume'"


@dataclass(frozen=True)
class RefusedDone:
    summary: str
    detail: str


def describe_refused_done(exc: SetTaskStatusRejected, *, description: str) -> RefusedDone:
    if isinstance(exc, DoneGateRejection):
        cause = [
            f'Declared files missing at the project root: {", ".join(exc.missing_files)}',
            f'Remedy: correct metadata.files with update_task, or restore the files, {_RESUME}.',
        ]
    else:
        cause = [f'Remedy: fix the cause {exc.error_code} names, {_RESUME}.']
    detail = '\n'.join([
        description,
        f'fused-memory refused the done write: {exc.error_code}',
        f'Refusal: {exc.raw}',
        *cause,
        'The task was set blocked, not pending, so it is not re-dispatched '
        'while this escalation is open.',
    ])
    return RefusedDone(summary=f'Done write refused: {exc.error_code}', detail=detail)
