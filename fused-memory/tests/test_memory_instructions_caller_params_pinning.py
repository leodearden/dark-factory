"""Drift pin: `MEMORY_READ_INSTRUCTIONS` must name the read tools' parameters.

The prose in `orchestrator/agents/roles.py::MEMORY_READ_INSTRUCTIONS` (the
read-side block spliced into `_MEMORY_INSTRUCTIONS`) is hand-transcribed and
must agree with the input schemas the server publishes for `search` and
`get_entity`, which are what it validates a call against; nothing
mechanically enforces that, and the survey's "prompt text drifted twice in one
file" shape is exactly this (INV-5).

SCOPE DISCIPLINE — this file pins SCHEMA-DERIVED NAMES ONLY.  No bullet or
em-dash shape, no verbatim prose substrings, no wording pins, no splice-order
`endswith` check.  So a rewording of the instructions never produces a false
failure, while a RENAMED parameter still produces a true one.

This file pins the read-side block's schema-derived names: the `search`
tool's caller_* params, and every parameter both `search` and `get_entity`
require (task 12666).  The write-side `entities` teaching in
`_MEMORY_INSTRUCTIONS` is certified by executing it, in
`test_referent_declaration_examples.py`.

It lives in the fused-memory suite because `fused-memory/pyproject.toml` sets
``pythonpath = ["src", "../orchestrator/src"]``, making both packages hard
imports here.  The orchestrator suite cannot import `fused_memory` at all, so
the same assertion there would degrade to a `pytest.importorskip` — a drift
guard that silently evaporates, the worst possible shape for one.

Task 3202's `test_metadata_vocabulary_prompt_pinning.py` is an unmerged SIBLING
covering the metadata-vocabulary registry.  If both land, reconcile them into
one file rather than duplicating the harness.
"""

from __future__ import annotations

from _fused_memory_tool_surface import FUSED_MEMORY_TOOL_PREFIX, registered_fused_memory_tools
from orchestrator.agents.roles import MEMORY_READ_INSTRUCTIONS, ROLES


def _input_schema(name: str) -> dict:
    """Return the input schema the server publishes, and validates calls against, for a tool."""
    tool = registered_fused_memory_tools().get(f'{FUSED_MEMORY_TOOL_PREFIX}{name}')
    assert tool is not None, f'the {name} tool is not registered on the MCP server'
    return tool.inputSchema


def _required_params(name: str) -> set[str]:
    return set(_input_schema(name).get('required', []))


def _caller_param_names() -> list[str]:
    """Read the caller_* parameter names off the LIVE search tool schema."""
    return [n for n in _input_schema('search')['properties'] if n.startswith('caller_')]


def test_read_instructions_name_every_caller_param():
    names = _caller_param_names()

    assert names, (
        'The search tool declares NO caller_* parameter, so this pin would pass '
        'vacuously — which is the one way a drift guard can be worse than absent. '
        'RED: task 3212 item (2) has not landed.'
    )
    missing = [n for n in names if n not in MEMORY_READ_INSTRUCTIONS]
    assert not missing, (
        f'MEMORY_READ_INSTRUCTIONS does not name {missing} — an agent cannot pass a '
        'parameter the instructions never mention, so the journal stays '
        'unattributed while the tool looks instrumented. RED: prose not updated.'
    )


def test_read_instructions_name_every_param_both_read_tools_require():
    shared = _required_params('search') & _required_params('get_entity')

    assert shared, (
        'search and get_entity share NO required parameter, so this pin would pass '
        'vacuously — which is the one way a drift guard can be worse than absent.'
    )
    missing = sorted(n for n in shared if n not in MEMORY_READ_INSTRUCTIONS)
    assert not missing, (
        f'MEMORY_READ_INSTRUCTIONS does not name {missing}, which both search and '
        'get_entity require — an agent following the read-side Parameters list '
        'omits a required argument and the server rejects the call with a '
        'schema-validation error (task 12666). RED: prose not updated.'
    )


def test_read_instructions_are_spliced_into_at_least_one_role():
    spliced = sorted(n for n, r in ROLES.items() if MEMORY_READ_INSTRUCTIONS in r.system_prompt)

    assert spliced, (
        'No role splices MEMORY_READ_INSTRUCTIONS into its system_prompt, so the '
        'block above is pinned against prose no agent ever reads. RED: splice lost.'
    )
