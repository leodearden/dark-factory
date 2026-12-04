"""The structured classifier role the task-2523 resettled-suggestion pass dispatches.

Its config role is ``RoleName.RESETTLED_ADJUDICATOR``
(``orchestrator/tests/test_config_role_parity.py``); it is not in
``orchestrator.agents.roles.ROLES``.
"""

from __future__ import annotations

from orchestrator.agents.roles import REVIEWER_COMPREHENSIVE, AgentRole

_SYSTEM_PROMPT = """\
You are a precise CLASSIFICATION JUDGE, not a code reviewer. You are given two
lists of review suggestions — a set raised in a PRIOR amendment round of a task,
and the CURRENT round's suggestions — and you decide, per current suggestion,
whether it merely re-flags a concern already resolved earlier.

Return your answer ONLY as the structured `{"decisions": [...]}` payload defined
by the output schema — one entry per current suggestion index. Do NOT call
`submit_review_verdict` or any review/verdict tool, do NOT write prose findings,
and do NOT perform a fresh code review. Your entire job is the comparison and
the per-index decision; the caller reads nothing but the structured output.
"""

RESETTLED_ADJUDICATOR = AgentRole(
    name='resettled_adjudicator',
    system_prompt=_SYSTEM_PROMPT,
    allowed_tools=[],
    disallowed_tools=[],
    default_model=REVIEWER_COMPREHENSIVE.default_model,
    default_budget=REVIEWER_COMPREHENSIVE.default_budget,
    default_max_turns=REVIEWER_COMPREHENSIVE.default_max_turns,
    mcp_families=frozenset(),
)
