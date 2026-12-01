"""The provider-5xx failure shape: an agent run the provider's server error ended.

Such a failure is not the task's fault, and dispatching anything else into the
same degraded API (a steward, the architect after a simple_task) only adds
load. Callers re-pend it onto the scheduler's transient requeue lane instead
(plans/server-side-api-error-handling-prd.md contract C2).

Attribution goes through ``classify_agent_failure``, so this predicate inherits
its deferrals: a productive kill, a turn or budget ceiling, or a ModelNotFound
marker that rode along with a 5xx status is not provider-attributed.
"""

from __future__ import annotations

from shared.cli_invoke import (
    AgentFailureKind,
    AgentResult,
    classify_agent_failure,
    is_server_error_status,
)


def is_server_error_failure(result: AgentResult) -> bool:
    """Return True when the classifier attributes failed *result* to a provider 5xx."""
    return (
        classify_agent_failure(result).kind is AgentFailureKind.API_ERROR
        and is_server_error_status(result.api_error_status)
    )
