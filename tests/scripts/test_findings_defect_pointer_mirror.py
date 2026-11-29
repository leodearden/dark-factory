"""Mirror contract: the findings contract and the three filing skills carry one defect pointer.

Task 7056 (PRD ``plans/defect-tests-prd.md`` task θ2). ``docs/quality-findings-contract.md``
§8 states, in one sentence between ``findings-defect-pointer`` markers, that a filed
correctness finding declares ``metadata.defects`` with ``ref = finding:<fk-key>``. The
filing templates of ``/review``, ``/hotspot-survey`` and ``/review-all`` each carry the same
sentence, and this guard holds every copy equal to the contract's. The sentence's ref form
is also held to the grammar in ``shared/src/shared/defects.py``.

It asserts equality of the marked spans only; the rest of the four files is unpinned.
"""
from __future__ import annotations

import pathlib

import pytest
import verify_command_invariants as vci
from shared.defects import DefectOrigin, mint_finding_ref, parse_ref, ref_shape

REPO_ROOT = pathlib.Path(__file__).parents[2]

MIRROR_SLUG = "findings-defect-pointer"

CONTRACT = "docs/quality-findings-contract.md"

FILING_SKILLS = (
    "skills/review/references/phase3-triage.md",
    "skills/hotspot-survey/SKILL.md",
    "skills/review-all/SKILL.md",
)


def _pointer(rel: str) -> str:
    text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    return vci.marked_body(
        text,
        slug=MIRROR_SLUG,
        source=rel,
        label="the defect pointer sentence of the findings contract",
        task="7056",
    ).strip()


@pytest.mark.parametrize("rel", FILING_SKILLS)
def test_the_skill_template_carries_the_contract_pointer_verbatim(rel):
    assert _pointer(rel) == _pointer(CONTRACT), (
        f"{rel}'s {MIRROR_SLUG!r} span differs from {CONTRACT} §8. Copy the "
        "contract's sentence verbatim; never paraphrase it."
    )


def test_the_pointer_names_the_review_instrument_ref_form():
    pointer = _pointer(CONTRACT)
    prefix = ref_shape(DefectOrigin.REVIEW_INSTRUMENT).split("<")[0]

    assert f"`ref = {prefix}<fk-" in pointer
    assert f"`origin = {DefectOrigin.REVIEW_INSTRUMENT}`" in pointer


def test_the_ref_form_the_pointer_names_is_one_the_grammar_accepts():
    ref = mint_finding_ref("fk-0123456789ab")

    assert parse_ref(ref).origin is DefectOrigin.REVIEW_INSTRUMENT
