"""One TaskWorkflow._invoke's agent-session sidecar exists iff a session that has started is in flight (I1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from orchestrator.artifacts import TaskArtifacts

logger = logging.getLogger(__name__)


@dataclass
class InvocationSidecar:
    artifacts: TaskArtifacts | None
    task_id: str
    role: str
    planned_session_id: str
    planned_resume_count: int
    started_session_id: str | None = None

    @classmethod
    def open(
        cls,
        artifacts: TaskArtifacts | None,
        *,
        task_id: str,
        role: str,
        planned_session_id: str,
        planned_resume_count: int,
        resuming: bool,
    ) -> InvocationSidecar:
        """Settle the sidecar at the resume/fresh decision point.

        A resumed session has already run, so it is in flight from here on.
        A fresh one has not, so any leftover sidecar is cleared until an
        attempt starts.
        """
        sidecar = cls(
            artifacts=artifacts,
            task_id=task_id,
            role=role,
            planned_session_id=planned_session_id,
            planned_resume_count=planned_resume_count,
        )
        if resuming:
            sidecar.record_start(planned_session_id)
        elif artifacts is not None:
            artifacts.clear_agent_session()
        return sidecar

    def record_start(self, session_id: str) -> int:
        """Mark *session_id* in flight and return its resume count.

        The planned count belongs only to the planned session: any other
        session an attempt runs is new, so it starts at 0.
        """
        resume_count = self.planned_resume_count if session_id == self.planned_session_id else 0
        if self.artifacts is not None:
            self.artifacts.write_agent_session(
                session_id,
                self.role,
                datetime.now(UTC).isoformat(),
                task_id=self.task_id,
                resume_count=resume_count,
            )
        self.started_session_id = session_id
        return resume_count

    def close(self, *, cancelled: bool) -> None:
        """Settle the sidecar as the invocation exits, and log what a cancel left.

        Cancellation is a suspension, not completion: a cancelled invocation
        whose session started keeps its sidecar for a crash-recovery resume.
        One cancelled before any session started has nothing on disk to keep.
        Every other exit, success or failure, clears the sidecar.
        """
        if self.artifacts is None:
            return
        if not cancelled:
            self.artifacts.clear_agent_session()
        elif self.started_session_id is not None:
            logger.info(
                'Task %s [%s]: agent_session_preserved — keeping sidecar '
                'for crash-recovery resume of session %s',
                self.task_id, self.role, self.started_session_id,
                extra={
                    'event': 'agent_session_preserved',
                    'task_id': self.task_id,
                    'session_id': self.started_session_id,
                    'role': self.role,
                },
            )
        else:
            logger.info(
                'Task %s [%s]: agent_cancelled_before_start — no session '
                'had started, so there is no sidecar to keep',
                self.task_id, self.role,
                extra={
                    'event': 'agent_cancelled_before_start',
                    'task_id': self.task_id,
                    'role': self.role,
                },
            )
