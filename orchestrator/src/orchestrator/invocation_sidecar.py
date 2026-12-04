"""One TaskWorkflow._invoke's agent-session sidecar exists iff a session that has started is in flight (I1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from orchestrator.artifacts import TaskArtifacts


@dataclass
class InvocationSidecar:
    artifacts: TaskArtifacts | None
    task_id: str
    role: str
    planned_session_id: str
    planned_resume_count: int
    in_flight_session_id: str | None = None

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
        self.in_flight_session_id = session_id
        return resume_count
