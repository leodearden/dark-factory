"""The prompt digest a routing_decision carries (plans/quality-dashboard-prd.md decision 10)."""

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest
from _workflow_architect_dispatch import architect_briefing_builders

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.agents.prompt_digest import (
    ROLE_BRIEFINGS,
    digest_for_role,
    digest_for_role_or_none,
    prompt_digest,
)
from orchestrator.agents.roles import ARCHITECT
from orchestrator.escalation_rulings import Ruling, RulingAudience, render_rulings_section

_HEX64 = re.compile(r'^[0-9a-f]{64}$')

_SECTION_LEAD = 'Read the plan first.'
_SECTION_LEAD_CHANGED = 'Read the plan twice.'


async def _brief_a(task: dict) -> str:
    return f'# Action\n\nDo {task["title"]} carefully.\n'


async def _brief_b(task: dict) -> str:
    return f'# Action\n\nDo {task["title"]} quickly.\n'


async def _brief_a_doc(task: dict) -> str:
    """A docstring is not template text."""
    return f'# Action\n\nDo {task["title"]} carefully.\n'


def _section_x() -> str:
    return '## Rules\n\nCommit each step.\n'


def _section_y() -> str:
    return '## Rules\n\nCommit every step.\n'


async def _brief_c(task: dict) -> str:
    return f'# {task["title"]}\n' + _section_x()


async def _brief_d(task: dict) -> str:
    return f'# {task["title"]}\n' + _section_y()


async def _brief_e(task: dict) -> str:
    return f'# {task["title"]}\n{_SECTION_LEAD}\n'


async def _brief_f(task: dict) -> str:
    return f'# {task["title"]}\n{_SECTION_LEAD_CHANGED}\n'


async def _brief_bare(rulings: Sequence[Ruling], audience: RulingAudience) -> str:
    return '# Action\n'


async def _brief_with_rulings(rulings: Sequence[Ruling], audience: RulingAudience) -> str:
    return render_rulings_section(rulings, audience) + '# Action\n'


def test_a_role_digest_is_stable_64_hex():
    first = digest_for_role('architect', ARCHITECT.system_prompt)

    assert _HEX64.match(first)
    assert digest_for_role('architect', ARCHITECT.system_prompt) == first


@pytest.mark.parametrize('role_name', sorted(ROLE_BRIEFINGS))
def test_every_mapped_role_digests(role_name: str):
    assert _HEX64.match(digest_for_role(role_name, 'S'))


def test_a_digest_that_cannot_be_computed_is_none():
    unencodable = 'S\ud800'

    assert digest_for_role_or_none('architect', unencodable) is None
    assert digest_for_role_or_none('architect', 'S') == digest_for_role('architect', 'S')


def test_a_changed_system_prompt_changes_the_digest():
    assert digest_for_role('architect', ARCHITECT.system_prompt + '\nextra rule') != (
        digest_for_role('architect', ARCHITECT.system_prompt)
    )


def test_each_role_digests_its_own_briefing_templates():
    architect = digest_for_role('architect', 'S')
    implementer = digest_for_role('implementer', 'S')

    assert architect != implementer
    assert prompt_digest('S', ()) not in {architect, implementer}


def test_template_text_is_read_from_the_compiled_builder():
    assert prompt_digest('S', (_brief_a,)) != prompt_digest('S', (_brief_b,))
    assert prompt_digest('S', (_brief_a,)) == prompt_digest('S', (_brief_a_doc,))


def test_a_named_helper_is_followed():
    assert prompt_digest('S', (_brief_c,)) != prompt_digest('S', (_brief_d,))


def test_a_named_module_constant_is_followed():
    assert prompt_digest('S', (_brief_e,)) != prompt_digest('S', (_brief_f,))


def test_a_first_party_helper_outside_orchestrator_agents_is_followed():
    assert prompt_digest('S', (_brief_with_rulings,)) != prompt_digest('S', (_brief_bare,))


def test_an_unmapped_role_digests_its_system_prompt_alone():
    for role_name in ('deep_reviewer', 'unblock_auto'):
        assert digest_for_role(role_name, 'S') == prompt_digest('S', ())


def test_the_resettled_adjudicator_digests_its_briefing_builder():
    assert digest_for_role('resettled_adjudicator', 'S') != prompt_digest('S', ())


def test_every_briefing_builder_is_mapped_to_a_role():
    mapped = {builder for builders in ROLE_BRIEFINGS.values() for builder in builders}
    builders = {
        getattr(BriefingAssembler, name) for name in vars(BriefingAssembler)
        if name.startswith('build_') and name.endswith('_prompt')
    }

    assert builders
    assert builders <= mapped, sorted(b.__name__ for b in builders - mapped)


def test_the_architect_briefings_are_the_builders_workflow_dispatches_to_the_architect():
    mapped = {builder.__name__ for builder in ROLE_BRIEFINGS['architect']}

    assert mapped == architect_briefing_builders()
