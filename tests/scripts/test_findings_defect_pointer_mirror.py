"""Mirror contract: the findings contract and the three filing skills carry one defect pointer.

Task 7056 (PRD ``plans/defect-tests-prd.md`` task θ2). ``docs/quality-findings-contract.md``
§8 states, in one sentence between ``findings-defect-pointer`` markers, that a filed
correctness finding declares ``metadata.defects`` with ``ref = finding:<fk-key>``. The
filing templates of ``/review``, ``/hotspot-survey`` and ``/review-all`` each carry the same
sentence, and this guard holds every copy equal to the contract's.

It asserts equality of the marked spans only. The sentence's wording and every other line
of the four files are unpinned; this guard must not be extended to them.
"""
from __future__ import annotations

import pathlib

import pytest
import verify_command_invariants as vci
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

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
