"""The prompt digest a routing_decision carries (plans/quality-dashboard-prd.md decision 10)."""

from __future__ import annotations

import re

from orchestrator.agents.prompt_digest import ROLE_BRIEFINGS, digest_for_role, prompt_digest

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.agents.roles import ARCHITECT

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


def test_a_role_digest_is_stable_64_hex():
    first = digest_for_role('architect', ARCHITECT.system_prompt)

    assert _HEX64.match(first)
    assert digest_for_role('architect', ARCHITECT.system_prompt) == first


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


def test_an_unmapped_role_digests_its_system_prompt_alone():
    for role_name in ('deep_reviewer', 'unblock_auto', 'resettled_adjudicator'):
        assert digest_for_role(role_name, 'S') == prompt_digest('S', ())


def test_every_briefing_builder_is_mapped_to_a_role():
    mapped = {builder for builders in ROLE_BRIEFINGS.values() for builder in builders}
    builders = {
        getattr(BriefingAssembler, name) for name in vars(BriefingAssembler)
        if name.startswith('build_') and name.endswith('_prompt')
    }

    assert builders
    assert builders <= mapped, sorted(b.__name__ for b in builders - mapped)
