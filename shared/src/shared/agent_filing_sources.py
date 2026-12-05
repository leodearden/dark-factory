"""The ``metadata.source`` each prompt-rendered ``submit_task`` filing site stamps.

Rendered at ``orchestrator/src/orchestrator/agents/roles.py::submit_only_instructions``;
read by ``fused-memory/src/fused_memory/middleware/agent_filing_routing_guard.py::route_agent_filing``.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ['AgentFilingSource']


class AgentFilingSource(StrEnum):
    """An agent filer: the architect/implementer follow-up, steward and reviewer sites."""

    AGENT_FOLLOWUP = 'agent-followup'
    STEWARD_TRIAGE = 'steward-triage'
    STEWARD_SWEEPUP = 'steward-sweepup'
    REVIEW_CYCLE = 'review-cycle'
