"""Tests for task-creation tool migration: add_task → submit_task (+/- resolve_ticket).

Covers two scopes:
  1. Tool allowlists in STEWARD and DEEP_REVIEWER roles — neither role keeps
     ``resolve_ticket`` in its allowlist; the server-side ticket janitor
     surfaces curator failures asynchronously.
  2. The shared instruction-helper fragment ``submit_only_instructions``
     (for steward / deep_reviewer, which fire-and-forget).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from _orch_helpers import pydantic_spec
from shared.agent_filing_sources import AgentFilingSource
from shared.followup_items import FOLLOWUP_ITEMS_METADATA_KEY, FOLLOWUP_ITEMS_REFUSED_ERROR
from shared.task_metadata import HUMAN_CURATOR_GATE_KEY

from orchestrator.agents.roles import (
    _FOLLOWUP_FILING_INSTRUCTIONS,
    ARCHITECT,
    DEEP_REVIEWER,
    IMPLEMENTER,
    STEWARD,
    submit_only_instructions,
)
from orchestrator.config import OrchestratorConfig
from orchestrator.review_checkpoint import ReviewCheckpoint
from orchestrator.verify import VerifyResult

# ---------------------------------------------------------------------------
# Site-wiring tests (minimal behavioral assertions)
# ---------------------------------------------------------------------------


class TestSiteWiringMinimal:
    """Wiring checks: steward + deep_reviewer prompts must use the one-step submit API."""

    def test_steward_prompt_uses_submit_task(self):
        assert 'submit_task' in STEWARD.system_prompt

    def test_steward_prompt_does_not_direct_resolve_ticket(self):
        # Steward fires-and-forgets — the janitor surfaces curator failures.
        # Per-call resolve_ticket waits used to chain N×60s and burst the
        # outer steward-session timeout (e.g. know-live esc-70-201).
        # The prompt may *mention* resolve_ticket negatively ("Do NOT call …"),
        # but must not include any positive directive.
        assert 'Call `resolve_ticket`' not in STEWARD.system_prompt, (
            'Steward must not be told to call resolve_ticket; the ticket '
            'janitor reports failures asynchronously.'
        )
        assert 'Do NOT call `resolve_ticket`' in STEWARD.system_prompt, (
            'Steward prompt should explicitly tell the agent not to call '
            'resolve_ticket so an agent that still has the tool for some '
            'reason fires-and-forgets.'
        )

    def test_deep_reviewer_prompt_uses_submit_task(self):
        assert 'submit_task' in DEEP_REVIEWER.system_prompt

    def test_deep_reviewer_prompt_does_not_direct_resolve_ticket(self):
        assert 'Call `resolve_ticket`' not in DEEP_REVIEWER.system_prompt, (
            'Deep reviewer must not be told to call resolve_ticket; the '
            'janitor reports failures asynchronously.'
        )
        assert 'Do NOT call `resolve_ticket`' in DEEP_REVIEWER.system_prompt


# ---------------------------------------------------------------------------
# Step 1 / Step 2: Tool allowlists
# ---------------------------------------------------------------------------

class TestAllowlists:
    """The tool allowlists in STEWARD and DEEP_REVIEWER must use the one-step API.

    ``resolve_ticket`` is intentionally excluded from both roles so the prompt
    change (drop two-step → one-step) is enforceable at the harness level —
    even a misbehaving agent that ignores its instructions cannot block on
    the curator. Other callers (skills, humans) keep access to the underlying
    MCP tool directly.
    """

    def test_steward_has_submit_task(self):
        assert 'mcp__fused-memory__submit_task' in STEWARD.allowed_tools

    def test_steward_does_not_have_resolve_ticket(self):
        assert 'mcp__fused-memory__resolve_ticket' not in STEWARD.allowed_tools

    def test_steward_does_not_have_add_task(self):
        assert 'mcp__fused-memory__add_task' not in STEWARD.allowed_tools

    def test_deep_reviewer_has_submit_task(self):
        assert 'mcp__fused-memory__submit_task' in DEEP_REVIEWER.allowed_tools

    def test_deep_reviewer_does_not_have_resolve_ticket(self):
        assert 'mcp__fused-memory__resolve_ticket' not in DEEP_REVIEWER.allowed_tools

    def test_deep_reviewer_does_not_have_add_task(self):
        assert 'mcp__fused-memory__add_task' not in DEEP_REVIEWER.allowed_tools


# ---------------------------------------------------------------------------
# Task 2640 — Source 1: architect/implementer follow-up filing at the source
# ---------------------------------------------------------------------------


class TestFollowupFilingAllowlist:
    """ARCHITECT and IMPLEMENTER must be able to file follow-up task candidates.

    Both roles gain ``mcp__fused-memory__submit_task`` so an agent that
    discovers follow-up work OUTSIDE its task scope can file it at the source
    (fire-and-forget) instead of relying on the lossy orphan-reaper backstop.
    Both already declare the ``orchestrator`` MCP family, so this is a pure
    allowlist widening — no ``mcp_families`` change.
    """

    def test_architect_has_submit_task(self):
        assert 'mcp__fused-memory__submit_task' in ARCHITECT.allowed_tools

    def test_implementer_has_submit_task(self):
        assert 'mcp__fused-memory__submit_task' in IMPLEMENTER.allowed_tools


class TestFollowupFilingPrompts:
    """ARCHITECT/IMPLEMENTER prompts must direct fire-and-forget follow-up filing.

    Both prompts gain the follow-up-filing block — the single module-level
    constant ``_FOLLOWUP_FILING_INSTRUCTIONS`` (rendered via
    ``submit_only_instructions``) telling the agent to file work discovered
    OUTSIDE its task scope as a low-priority ``submit_task`` candidate, and to
    fire-and-forget (never wait on ``resolve_ticket``) — mirroring the
    steward/deep_reviewer contract asserted in ``TestSiteWiringMinimal``.

    The block is asserted by exact constant membership rather than scattered
    per-token substrings: it is refactor-proof (a benign prose reword of the
    constant cannot break the wiring contract, only a failed/dropped append
    can), and the constant already carries ``submit_task`` + the
    ``Do NOT call `resolve_ticket``` guard.  A whole-prompt negative check
    additionally guards that no positive ``resolve_ticket`` directive leaks in
    from elsewhere.
    """

    def test_architect_prompt_has_followup_filing_block(self):
        assert _FOLLOWUP_FILING_INSTRUCTIONS in ARCHITECT.system_prompt

    def test_implementer_prompt_has_followup_filing_block(self):
        assert _FOLLOWUP_FILING_INSTRUCTIONS in IMPLEMENTER.system_prompt

    def test_architect_followup_is_fire_and_forget(self):
        # Whole-prompt negative contract: no positive resolve_ticket directive
        # anywhere.  The "Do NOT call `resolve_ticket`" guard lives inside the
        # constant asserted by test_architect_prompt_has_followup_filing_block.
        assert 'Call `resolve_ticket`' not in ARCHITECT.system_prompt

    def test_implementer_followup_is_fire_and_forget(self):
        assert 'Call `resolve_ticket`' not in IMPLEMENTER.system_prompt


class TestFollowupBundlingPrompt:
    """Architect and implementer filers send one bundle per area (plans/follow-up-filing-shape-prd.md §3).

    The submit boundary derives every R4 key of a bundle (decision 3), so the template no longer
    asks for them; the steward and deep-reviewer templates keep theirs (decision 5).
    """

    def test_the_template_carries_a_bundle_of_items(self):
        assert f'"{FOLLOWUP_ITEMS_METADATA_KEY}":' in _FOLLOWUP_FILING_INSTRUCTIONS
        assert '"summary":' in _FOLLOWUP_FILING_INSTRUCTIONS
        assert '"files":' in _FOLLOWUP_FILING_INSTRUCTIONS

    def test_the_template_does_not_ask_for_server_derived_keys(self):
        assert '"suggestion_hash":' not in _FOLLOWUP_FILING_INSTRUCTIONS
        assert '"escalation_id":' not in _FOLLOWUP_FILING_INSTRUCTIONS

    def test_a_bundle_refusal_is_named_as_correctable(self):
        assert f'`{FOLLOWUP_ITEMS_REFUSED_ERROR}`' in _FOLLOWUP_FILING_INSTRUCTIONS

    def test_the_architect_and_implementer_prompts_stamp_the_filers_project(self):
        for role in (ARCHITECT, IMPLEMENTER):
            assert '"filed_from_project":' in role.system_prompt

    def test_steward_and_deep_reviewer_keep_their_templates(self):
        for role in (STEWARD, DEEP_REVIEWER):
            assert FOLLOWUP_ITEMS_METADATA_KEY not in role.system_prompt
            assert FOLLOWUP_ITEMS_REFUSED_ERROR not in role.system_prompt
            assert '"suggestion_hash":' in role.system_prompt


class TestStewardSweepUp:
    """STEWARD prompt must carry the workflow-end info-note sweep-up (Source 3).

    Before exit the steward enumerates its own still-open info-notes via
    ``get_pending_escalations``, files each work-describing one as a task
    candidate (``submit_task``), and closes it via ``resolve_issue``.  Anchored
    on the distinctive section tokens, plus the filing/closing tool names.
    """

    def test_steward_prompt_has_workflow_end_sweepup_section(self):
        p = STEWARD.system_prompt
        assert 'Workflow-end sweep-up' in p
        assert 'info-note' in p

    def test_steward_sweepup_enumerates_and_files_and_closes(self):
        p = STEWARD.system_prompt
        # Enumerate own open notes, file candidates, close the swept note.
        assert 'get_pending_escalations' in p
        assert 'submit_task' in p
        assert 'resolve_issue' in p


# ---------------------------------------------------------------------------
# Site-wiring test: ReviewCheckpoint._build_prompt (site 4)
# ---------------------------------------------------------------------------


# Deliberately OUTSIDE pytest's tmp_path — NOT a sandbox escape, and NOT an
# accident. Task 4389 adjudicated this literal and found it load-bearing on TWO
# independent grounds:
#
#  1. It is the MARKER. `test_review_checkpoint_site_uses_helper` below asserts
#     this value appears in the built prompt, which is what proves
#     `review_checkpoint.py::ReviewCheckpoint._build_prompt` interpolates
#     project_root at all. Sandboxing the value under tmp_path would not break
#     the assertion — it is re-anchored onto this constant — but the marker's
#     whole job is to be a recognisable value that could only have come from
#     here, and a per-run tmp_path is a worse marker than a fixed one.
#  2. `_make_review_checkpoint` builds a REAL `ReviewCheckpoint` — precisely the
#     class whose `review_checkpoint.py::ReviewCheckpoint._run_review` raises
#     ValueError on any project_root containing '/tmp/pytest', ahead of every
#     seam these tests patch. So this is the same family as
#     `_REVIEW_PROJECT_ROOT` in test_out_of_band_routing.py and must stay
#     outside pytest paths regardless of ground 1.
#
# Named rather than left inline so the marker role is explicit, and so the name
# and the assertion cannot drift apart — the assertion below reads
# `str(_PROMPT_MARKER_PROJECT_ROOT)`, not a second copy of the literal.
# Censused by `_ADJUDICATED_TMP_PROJECT_ROOT_LITERALS` in
# test_steward_scaffolding_guards.py, which is where the sanctioned population
# is recorded.
_PROMPT_MARKER_PROJECT_ROOT = Path('/tmp/pr')


def _make_review_checkpoint() -> ReviewCheckpoint:
    """Construct a minimal ReviewCheckpoint with mocked config for site-4 tests."""
    config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    config.project_root = _PROMPT_MARKER_PROJECT_ROOT
    config.fused_memory.project_id = 'test-proj'
    config.escalation.host = 'localhost'
    config.escalation.port = 9999

    mcp = MagicMock()
    mcp.mcp_config_json.return_value = {'mcpServers': {}}

    return ReviewCheckpoint(config, mcp=mcp, usage_gate=None)


_PHASE1_RESULT = VerifyResult(
    passed=True, summary='OK', test_output='', lint_output='', type_output=''
)


# ---------------------------------------------------------------------------
# Rendering-alignment tests (step 12)
# ---------------------------------------------------------------------------


_AUTHORING_DOC = 'docs/task-authoring.md'

# The routing rubric's tokens every submit_task filing site must render.
_ROUTING_RUBRIC_TOKENS = (
    '"execution_class": "operational"',
    '"execution_class": "decision"',
    f'"{HUMAN_CURATOR_GATE_KEY}": true',
    _AUTHORING_DOC,
    'gitignored',
)


def _review_checkpoint_prompt() -> str:
    return _make_review_checkpoint()._build_prompt(
        mode='focused',
        phase1=_PHASE1_RESULT,
        modules=['orchestrator'],
        briefing_content='',
        review_id='REV-TEST',
    )


_FILING_SITE_PROMPTS = [
    pytest.param(lambda: ARCHITECT.system_prompt, id='architect'),
    pytest.param(lambda: IMPLEMENTER.system_prompt, id='implementer'),
    pytest.param(lambda: STEWARD.system_prompt, id='steward'),
    pytest.param(lambda: DEEP_REVIEWER.system_prompt, id='deep_reviewer'),
    pytest.param(_review_checkpoint_prompt, id='review_checkpoint'),
]


class TestRoutingRubricAtEveryFilingSite:
    """Every submit_task filing site renders the routing rubric.

    An operational ask is filed with ``metadata.execution_class='operational'``,
    human-only work with ``'decision'`` (plus ``human_curator_gate`` when a
    curation is the deliverable), and the submit boundary turns both into a
    deterministic, born-at-L2 human gate.
    """

    @pytest.mark.parametrize('render', _FILING_SITE_PROMPTS)
    def test_operational_asks_are_filed_with_execution_class(self, render: Callable[[], str]):
        assert '"execution_class": "operational"' in render(), (
            'every filing site must show the execution_class metadata key: '
            'the old carve-out sent operational asks away from the only '
            'working filing path without naming an entry point, so they were '
            "dropped — the dead end that stranded esc-5984-2's post-merge check"
        )

    @pytest.mark.parametrize('render', _FILING_SITE_PROMPTS)
    def test_human_only_work_is_filed_as_a_decision(self, render: Callable[[], str]):
        prompt = render()
        assert '"execution_class": "decision"' in prompt
        assert f'"{HUMAN_CURATOR_GATE_KEY}": true' in prompt

    @pytest.mark.parametrize('render', _FILING_SITE_PROMPTS)
    def test_uncommittable_deliverables_are_named(self, render: Callable[[], str]):
        assert 'gitignored' in render()

    @pytest.mark.parametrize('render', _FILING_SITE_PROMPTS)
    def test_routing_points_at_the_authoring_reference(self, render: Callable[[], str]):
        assert _AUTHORING_DOC in render(), (
            f'the routing rubric must cite {_AUTHORING_DOC}, the home of its rationale'
        )
        assert (Path(__file__).resolve().parents[2] / _AUTHORING_DOC).is_file(), (
            f'{_AUTHORING_DOC} is cited by the routing rubric but does not exist'
        )


def test_every_filing_site_stamps_an_agent_filing_source():
    """The prompt templates' metadata.source values are exactly the set the submit boundary routes on."""
    agent_sources = {source.value for source in AgentFilingSource}
    stamped: set[str] = set()
    for param in _FILING_SITE_PROMPTS:
        [render] = param.values
        assert callable(render)
        prompt = render()
        assert isinstance(prompt, str)
        found = set(re.findall(r'"source": "([^"]+)"', prompt))
        assert found, f'{param.id}: renders no metadata.source'
        assert found <= agent_sources, f'{param.id}: {found - agent_sources} is not an AgentFilingSource'
        stamped |= found
    assert stamped == agent_sources


class TestHelperIndentationAlignment:
    """Verify that multiline metadata and extra_submit_guidance align properly with caller_indent."""

    def test_multiline_metadata_continuation_aligns_after_caller_indent(self):
        # Pass caller_indent directly — the helper applies it internally, removing
        # the need for a separate textwrap.indent() wrap at the call site.
        result = submit_only_instructions(
            '{"a": 1,\n"b": 2}',
            outcome_target='t',
            step_label='a',
            extra_submit_guidance='Line1\nLine2',
            caller_indent='   ',
            defects=None,
        )
        # After 3-space caller_indent, "b": 2} continuation must sit at column 6
        # (same column as 'metadata=' which is at '   ' + '   metadata=').
        assert '\n      "b": 2}' in result, (
            f'Expected 6-space continuation not found.\nResult:\n{result!r}'
        )
        # extra_submit_guidance lines must also sit at column 6, subordinated
        # under step 'a.', not at the step-letter column (3 spaces).
        assert '\n      Line1\n      Line2' in result, (
            f'Expected 6-space extra guidance not found.\nResult:\n{result!r}'
        )


class TestReviewCheckpointSite:
    """ReviewCheckpoint._build_prompt must direct the agent through the one-step API."""

    def test_review_checkpoint_site_uses_helper(self):
        cp = _make_review_checkpoint()
        prompt = cp._build_prompt(
            mode='focused',
            phase1=_PHASE1_RESULT,
            modules=['orchestrator'],
            briefing_content='',
            review_id='REV-TEST',
        )
        # One-step submit anchor present.
        assert 'submit_task' in prompt
        # The deep_reviewer no longer waits on the curator.
        assert 'Call `resolve_ticket`' not in prompt
        # Verify context-specific values are interpolated into the prompt.
        assert 'REV-TEST' in prompt
        assert str(_PROMPT_MARKER_PROJECT_ROOT) in prompt, (
            'project_root must be interpolated into the built prompt; the marker is '
            'the point of _PROMPT_MARKER_PROJECT_ROOT — see its comment block'
        )


class TestSubmitOnlyHelper:
    """Contract tests for submit_only_instructions (one-step submit_task fragment)."""

    def test_helper_renders_single_step(self):
        result = submit_only_instructions(
            '{"source": "X", "escalation_id": "esc-1", "suggestion_hash": "h"}',
            outcome_target='SENTINEL_OUTCOME_XYZ',
            step_label='1',
            project_root_expr='"/tmp"',
            defects=None,
        )
        assert 'submit_task' in result
        # outcome_target should appear at least twice (error-shape + success path).
        assert result.count('SENTINEL_OUTCOME_XYZ') >= 2
        # Single step only — no positive directive to call resolve_ticket.
        assert 'Call `resolve_ticket`' not in result
        # Must explicitly forbid resolve_ticket so an agent that still has the
        # tool for other reasons fires-and-forgets.
        assert 'Do NOT call `resolve_ticket`' in result

    def test_helper_renders_the_routing_rubric(self):
        result = submit_only_instructions(
            '{"source": "X"}',
            outcome_target='t',
            defects=None,
        )
        for token in _ROUTING_RUBRIC_TOKENS:
            assert token in result, f'the routing rubric token {token!r} is not rendered by the helper'

    def test_helper_applies_caller_indent(self):
        result = submit_only_instructions(
            '{"source": "X"}',
            outcome_target='t',
            caller_indent='   ',
            defects=None,
        )
        # Every non-empty line should start with the indent.
        for line in result.splitlines():
            if line:
                assert line.startswith('   '), (
                    f'Line missing caller_indent: {line!r}'
                )
