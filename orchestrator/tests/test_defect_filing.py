"""How a submit_task filing site asks its agent to declare defects (plans/defect-tests-prd.md θ1).

Every assertion is a containment check against a live constant of shared.defects
or shared.followup_items, never a regex over prose, following
``orchestrator/tests/test_roles_defect_test_rule.py``.
"""

from __future__ import annotations

import pytest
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
