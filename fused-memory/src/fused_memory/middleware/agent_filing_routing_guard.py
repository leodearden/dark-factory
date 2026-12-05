"""Agent filings no commit can deliver become human pure gates (task 4842).

A ``task_kind='normal'`` task is delivered only as a commit. An agent filer
(``metadata.source`` in :class:`shared.agent_filing_sources.AgentFilingSource`)
sometimes files one an agent cannot deliver:

- every declared file is gitignored (the task-3611 finding), or
- it carries ``human_curator_gate``, which declares a human curation
  deliverable (the human-only rule, task 5547 / esc-4811-3).

Such a filing is rewritten into a deterministic pure gate by the one shared
coercion, :func:`shared.pure_gate_provenance.pure_gate_stamped`, and the
gitignored finding is consumed, so it is neither warned about nor rejected.
Every other filing passes through unchanged, its finding intact.

Placement: one call in ``fused_memory/server/tools.py::submit_task``, after
the gitignored finding is computed and before the normal-task text lints
(routing intent, operational suggestion), which read the routed task_kind, so
a converted filing is not linted as the normal task it no longer is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shared.agent_filing_sources import AgentFilingSource
from shared.human_curator_gate import is_human_curator_gate
from shared.pure_gate_provenance import PureGateTrigger, pure_gate_stamped

from fused_memory.middleware.gitignored_deliverable_guard import GitignoredDeliverableFinding
from fused_memory.middleware.metadata_dict import raw_metadata_dict

__all__ = ['AgentFilingRouting', 'route_agent_filing']

_AGENT_FILING_SOURCES: frozenset[str] = frozenset(s.value for s in AgentFilingSource)


@dataclass(frozen=True)
class AgentFilingRouting:
    """A filing's metadata after routing, the gitignored finding still left to lint, and what converted it, if anything."""

    metadata: Any
    lint_finding: GitignoredDeliverableFinding | None
    converted_by: PureGateTrigger | None


def route_agent_filing(
    metadata: Any, gitignored_finding: GitignoredDeliverableFinding | None,
) -> AgentFilingRouting:
    """Convert an undeliverable agent filing into a pure gate; pass anything else through."""
    parsed = raw_metadata_dict(metadata, source='agent_filing_routing_guard')
    trigger = _conversion_trigger(parsed, gitignored_finding)
    if trigger is None:
        return AgentFilingRouting(metadata, gitignored_finding, None)
    return AgentFilingRouting(pure_gate_stamped(parsed, trigger), None, trigger)


def _conversion_trigger(
    parsed: dict[str, Any], gitignored_finding: GitignoredDeliverableFinding | None,
) -> PureGateTrigger | None:
    source = parsed.get('source')
    if not isinstance(source, str) or source not in _AGENT_FILING_SOURCES:
        return None
    if parsed.get('task_kind') != 'normal':
        return None
    if is_human_curator_gate(parsed):
        return PureGateTrigger.HUMAN_CURATOR_GATE
    if gitignored_finding is not None:
        return PureGateTrigger.GITIGNORED_DELIVERABLE
    return None
