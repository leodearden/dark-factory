"""How a submit_task filing site asks its agent to declare defects (plans/defect-tests-prd.md θ1).

Every assertion is a containment check against a live constant of shared.defects
or shared.followup_items, never a regex over prose, following
``orchestrator/tests/test_roles_defect_test_rule.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from _orch_helpers import pydantic_spec
from shared.defects import (
    DEFECTS_METADATA_KEY,
    DefectDeclaration,
    DefectOrigin,
    DefectStatus,
    IssueKind,
    ref_components,
    ref_shape,
)
from shared.followup_items import BUNDLE_MINTED_DEFECT_ORIGIN

from orchestrator.agents.defect_filing import DefectFiling, render_defect_filing
from orchestrator.agents.roles import (
    DEEP_REVIEW_DEFECT_FILING,
    FOLLOWUP_DEFECT_FILING,
    ROLES,
    STEWARD_DEFECT_FILING,
    submit_only_instructions,
)
from orchestrator.config import OrchestratorConfig
from orchestrator.review_checkpoint import ReviewCheckpoint
from orchestrator.verify import VerifyResult

_EXPLORE_SOURCES = {'run': 'the review_id you send', 'n': "the finding's 1-based number"}
_FRESH_ENTRY_FIELDS = ('origin', 'summary', 'declared_at', 'declared_by', 'status')


def _explore_filing() -> DefectFiling:
    return DefectFiling.filer_minted(DefectOrigin.EXPLORATORY, **_EXPLORE_SOURCES)


class TestConstruction:
    def test_a_filer_minted_filing_names_every_component(self) -> None:
        filing = _explore_filing()
        assert filing.origin is DefectOrigin.EXPLORATORY
        assert not filing.boundary_mints_ref

    def test_the_sources_follow_grammar_order_whatever_the_call_order(self) -> None:
        filing = DefectFiling.filer_minted(
            DefectOrigin.EXPLORATORY, n=_EXPLORE_SOURCES['n'], run=_EXPLORE_SOURCES['run']
        )
        assert filing == _explore_filing()

    @pytest.mark.parametrize(
        'sources',
        [
            pytest.param({}, id='none'),
            pytest.param({'run': 'r'}, id='missing'),
            pytest.param({**_EXPLORE_SOURCES, 'extra': 'x'}, id='extra'),
            pytest.param({'spawned_from': 's', 'n': 'n'}, id='misnamed'),
        ],
    )
    def test_a_component_mismatch_names_expected_and_given(self, sources: dict[str, str]) -> None:
        with pytest.raises(ValueError) as caught:
            DefectFiling.filer_minted(DefectOrigin.EXPLORATORY, **sources)
        message = str(caught.value)
        for component in ref_components(DefectOrigin.EXPLORATORY):
            assert repr(component.name) in message
        for name in sources:
            assert repr(name) in message

    def test_a_blank_source_is_refused(self) -> None:
        with pytest.raises(ValueError) as caught:
            DefectFiling.filer_minted(DefectOrigin.EXPLORATORY, run='  ', n='x')
        assert repr('run') in str(caught.value)

    def test_a_filer_minted_bundle_filing_still_needs_its_sources(self) -> None:
        """No sources reads as a boundary mint to __post_init__, so filer_minted must refuse it."""
        with pytest.raises(ValueError) as caught:
            DefectFiling.filer_minted(BUNDLE_MINTED_DEFECT_ORIGIN)
        for component in ref_components(BUNDLE_MINTED_DEFECT_ORIGIN):
            assert repr(component.name) in str(caught.value)

    def test_the_bundle_origin_may_be_boundary_minted(self) -> None:
        filing = DefectFiling.boundary_minted(DefectOrigin.AGENT_FOLLOWUP)
        assert filing.boundary_mints_ref

    @pytest.mark.parametrize(
        'origin', [o for o in DefectOrigin if o is not BUNDLE_MINTED_DEFECT_ORIGIN], ids=str
    )
    def test_no_other_origin_may_be_boundary_minted(self, origin: DefectOrigin) -> None:
        with pytest.raises(ValueError) as caught:
            DefectFiling.boundary_minted(origin)
        assert 'BUNDLE_MINTED_DEFECT_ORIGIN' in str(caught.value)
        assert origin.value in str(caught.value)


def _all_filings() -> list[DefectFiling]:
    return [_explore_filing(), DefectFiling.boundary_minted(DefectOrigin.AGENT_FOLLOWUP)]


class TestRendering:
    @pytest.mark.parametrize('filing', _all_filings(), ids=lambda f: f.origin.value)
    def test_it_names_the_key_origin_and_open_status(self, filing: DefectFiling) -> None:
        text = render_defect_filing(filing)
        assert DEFECTS_METADATA_KEY in text
        assert f'"{filing.origin.value}"' in text
        assert f'"{DefectStatus.OPEN.value}"' in text

    @pytest.mark.parametrize('filing', _all_filings(), ids=lambda f: f.origin.value)
    def test_it_names_every_field_a_fresh_entry_needs(self, filing: DefectFiling) -> None:
        text = render_defect_filing(filing)
        for field in _FRESH_ENTRY_FIELDS:
            assert field in DefectDeclaration.model_fields
            assert f'"{field}"' in text

    @pytest.mark.parametrize('filing', _all_filings(), ids=lambda f: f.origin.value)
    def test_it_scopes_declarations_to_correctness_defects(self, filing: DefectFiling) -> None:
        text = render_defect_filing(filing)
        for kind in IssueKind:
            if kind is not IssueKind.DEFECT:
                assert kind.value in text

    def test_a_filer_minted_filing_renders_the_ref_form_and_its_sources(self) -> None:
        filing = _explore_filing()
        text = render_defect_filing(filing)
        assert '"ref"' in text
        assert ref_shape(filing.origin) in text
        for component in ref_components(filing.origin):
            assert _EXPLORE_SOURCES[component.name] in text
            assert component.description in text

    def test_a_boundary_minted_filing_omits_the_ref_and_names_its_form(self) -> None:
        filing = DefectFiling.boundary_minted(DefectOrigin.AGENT_FOLLOWUP)
        text = render_defect_filing(filing)
        assert '"ref"' not in text
        assert ref_shape(DefectOrigin.AGENT_FOLLOWUP) in text

    @pytest.mark.parametrize('filing', _all_filings(), ids=lambda f: f.origin.value)
    def test_a_defects_refusal_is_correctable(self, filing: DefectFiling) -> None:
        text = render_defect_filing(filing)
        assert f'metadata.{DEFECTS_METADATA_KEY}' in text
        assert '`detail`' in text


# --- The filing sites --------------------------------------------------------------


def _stripped_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _occurrences(prompt: str, filing: DefectFiling) -> int:
    haystack, needle = _stripped_lines(prompt), _stripped_lines(render_defect_filing(filing))
    return sum(
        haystack[start:start + len(needle)] == needle
        for start in range(len(haystack) - len(needle) + 1)
    )


_CALLER_INDENT = '  '
_STEP_INDENT = '   '


class TestSubmitOnlyInstructions:
    def _block(self, defects: DefectFiling | None) -> str:
        return submit_only_instructions(
            '{"source": "X"}',
            outcome_target='t',
            extra_submit_guidance='EXTRA-GUIDANCE-SENTINEL',
            caller_indent=_CALLER_INDENT,
            defects=defects,
        )

    def test_the_rendering_lands_indented_after_the_guidance_and_before_resolve_ticket(self) -> None:
        filing = _explore_filing()
        lines = self._block(filing).splitlines()
        rendered = [
            f'{_CALLER_INDENT}{_STEP_INDENT}{line}'
            for line in render_defect_filing(filing).splitlines()
            if line.strip()
        ]
        positions = [lines.index(line) for line in rendered]
        guidance = next(i for i, line in enumerate(lines) if 'EXTRA-GUIDANCE-SENTINEL' in line)
        resolve = next(i for i, line in enumerate(lines) if 'Do NOT call `resolve_ticket`' in line)
        assert positions == sorted(positions)
        assert guidance < positions[0]
        assert positions[-1] < resolve

    def test_no_filing_renders_no_defect_text(self) -> None:
        assert DEFECTS_METADATA_KEY not in self._block(None)


class TestSiteFilings:
    def test_the_follow_up_fragment_is_boundary_minted(self) -> None:
        assert FOLLOWUP_DEFECT_FILING.origin is BUNDLE_MINTED_DEFECT_ORIGIN
        assert FOLLOWUP_DEFECT_FILING.boundary_mints_ref

    def test_the_steward_mints_from_its_template_keys(self) -> None:
        assert STEWARD_DEFECT_FILING.origin is DefectOrigin.AGENT_FOLLOWUP
        sources = dict(STEWARD_DEFECT_FILING.ref_sources)
        assert '`spawned_from`' in sources['spawned_from']
        assert '`suggestion_hash`' in sources['suggestion_hash']

    def test_the_deep_reviewer_mints_an_exploratory_ref_from_its_review(self) -> None:
        assert DEEP_REVIEW_DEFECT_FILING.origin is DefectOrigin.EXPLORATORY
        sources = dict(DEEP_REVIEW_DEFECT_FILING.ref_sources)
        assert '`review_id`' in sources['run']

    @pytest.mark.parametrize(
        ('role', 'filing', 'count'),
        [
            pytest.param('architect', FOLLOWUP_DEFECT_FILING, 1, id='architect-followup'),
            pytest.param('implementer', FOLLOWUP_DEFECT_FILING, 1, id='implementer-followup'),
            pytest.param('steward', STEWARD_DEFECT_FILING, 3, id='steward'),
            pytest.param('deep_reviewer', DEEP_REVIEW_DEFECT_FILING, 1, id='deep-reviewer'),
        ],
    )
    def test_each_role_prompt_carries_its_filing(
        self, role: str, filing: DefectFiling, count: int,
    ) -> None:
        assert _occurrences(ROLES[role].system_prompt, filing) == count

    def test_the_implementer_follow_up_declares_agent_followup(self) -> None:
        prompt = ROLES['implementer'].system_prompt
        assert f'"origin": "{DefectOrigin.AGENT_FOLLOWUP.value}"' in prompt

    def test_the_review_checkpoint_prompt_carries_the_deep_review_filing(self, tmp_path) -> None:
        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        config.project_root = tmp_path
        config.fused_memory.project_id = 'defect-filing-proj'
        checkpoint = ReviewCheckpoint(config, mcp=MagicMock(), usage_gate=None)

        prompt = checkpoint._build_prompt(
            mode='focused',
            phase1=VerifyResult(
                passed=True, summary='OK', test_output='', lint_output='', type_output=''
            ),
            modules=['orchestrator'],
            briefing_content='',
            review_id='20261128T093000',
        )

        assert _occurrences(prompt, DEEP_REVIEW_DEFECT_FILING) == 1
