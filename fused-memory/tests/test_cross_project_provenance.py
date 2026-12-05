"""The cross-project provenance stamp a submit_task filing gets (task 4868).

A filing whose origin project differs from the project it goes into carries
``metadata.filed_from_project`` and opens with a line naming both projects, so
nobody reading it later mistakes another project's reconciliation filing for
this project's own (the task-3057 defect).
"""
from __future__ import annotations

import json
import textwrap

import pytest
from shared.filing_origin import FILED_FROM_PROJECT_KEY

from fused_memory.middleware.cross_project_provenance import (
    StampedFiling,
    cross_project_line,
    no_reconciliation_runs,
    render_cross_project_filing_guidance,
    with_cross_project_provenance,
)
from fused_memory.reconciliation.prompts.stage2 import STAGE2_SYSTEM_PROMPT

KNOWN = {'dark_factory': '/srv/dark-factory', 'reify': '/srv/reify'}
RUNS = {'run-reify': 'reify', 'run-df': 'dark_factory'}
DF_ROOT = KNOWN['dark_factory']
REIFY_PROSE = 'Filed by reify reconciliation Stage 2 (run run-reify) from Stage 1 finding f-1'


def _stamp(description, metadata, *, project_root=DF_ROOT, run_project=RUNS.get, known_projects=KNOWN):
    return with_cross_project_provenance(
        description, metadata,
        project_root=project_root, known_projects=known_projects, run_project=run_project,
    )


def test_a_reconciliation_run_filing_into_another_project_is_stamped():
    stamped = _stamp(REIFY_PROSE, {'_causation_id': 'run-reify'})

    assert stamped.metadata[FILED_FROM_PROJECT_KEY] == 'reify'
    assert stamped.description == cross_project_line('reify', 'dark_factory') + '\n\n' + REIFY_PROSE
    line = cross_project_line('reify', 'dark_factory')
    assert 'reify' in line
    assert 'dark_factory' in line
    assert '/' not in line, 'the prose path-scope guard must not read the line as a foreign path'


def test_a_run_filing_into_its_own_project_is_unchanged():
    metadata = {'_causation_id': 'run-df'}

    stamped = _stamp('Own work', metadata)

    assert stamped == StampedFiling('Own work', metadata)
    assert FILED_FROM_PROJECT_KEY not in stamped.metadata


def test_a_declared_origin_is_stamped_normalised_when_no_run_matches():
    stamped = _stamp('Work', {FILED_FROM_PROJECT_KEY: 'Reify'})

    assert stamped.metadata[FILED_FROM_PROJECT_KEY] == 'reify'
    assert stamped.description == cross_project_line('reify', 'dark_factory') + '\n\nWork'


def test_json_string_metadata_is_read_as_the_dict_it_denotes():
    stamped = _stamp('Work', json.dumps({FILED_FROM_PROJECT_KEY: 'reify'}))

    assert stamped.metadata == {FILED_FROM_PROJECT_KEY: 'reify'}
    assert stamped.description == cross_project_line('reify', 'dark_factory') + '\n\nWork'


def test_the_run_lookup_wins_over_a_conflicting_declared_origin():
    stamped = _stamp('Work', {'_causation_id': 'run-reify', FILED_FROM_PROJECT_KEY: 'autotrade'})

    assert stamped.metadata[FILED_FROM_PROJECT_KEY] == 'reify'
    assert stamped.description == cross_project_line('reify', 'dark_factory') + '\n\nWork'


@pytest.mark.parametrize('metadata', [
    {'_causation_id': 'run-unknown'},
    {},
    {'_causation_id': 42},
])
def test_a_filing_naming_no_origin_is_unchanged(metadata):
    stamped = _stamp('Work', metadata)

    assert stamped == StampedFiling('Work', metadata)


def test_a_root_outside_known_projects_resolves_its_target_by_basename():
    stamped = _stamp('Work', {'_causation_id': 'run-reify'}, project_root='/x/Some-Proj')

    assert stamped.metadata[FILED_FROM_PROJECT_KEY] == 'reify'
    assert stamped.description == cross_project_line('reify', 'some_proj') + '\n\nWork'
    assert 'some_proj' in cross_project_line('reify', 'some_proj')


def test_a_known_root_resolves_its_target_to_its_declared_id_not_its_basename():
    declared = {'df': DF_ROOT, 'reify': KNOWN['reify']}
    runs = {'run-df': 'df', 'run-reify': 'reify'}

    own = _stamp('Own work', {'_causation_id': 'run-df'}, run_project=runs.get, known_projects=declared)
    foreign = _stamp('Work', {'_causation_id': 'run-reify'}, run_project=runs.get, known_projects=declared)

    assert own == StampedFiling('Own work', {'_causation_id': 'run-df'})
    assert foreign.description == cross_project_line('reify', 'df') + '\n\nWork'


@pytest.mark.parametrize('description', [None, ''])
def test_a_filing_with_no_description_text_gets_the_metadata_stamp_only(description):
    stamped = _stamp(description, {'_causation_id': 'run-reify'})

    assert stamped.metadata[FILED_FROM_PROJECT_KEY] == 'reify'
    assert stamped.description == description


def test_stamping_a_stamped_filing_again_changes_nothing():
    once = _stamp(REIFY_PROSE, {'_causation_id': 'run-reify'})

    twice = _stamp(once.description, once.metadata)

    assert twice == once


def test_the_callers_metadata_is_not_mutated():
    metadata = {'_causation_id': 'run-reify'}

    stamped = _stamp(REIFY_PROSE, metadata)

    assert metadata == {'_causation_id': 'run-reify'}
    assert stamped.metadata is not metadata


def test_a_server_without_reconciliation_knows_no_runs():
    assert no_reconciliation_runs('anything') is None


def test_the_stage2_prompt_nests_the_guidance_under_its_create_new_work_bullet():
    guidance = render_cross_project_filing_guidance()
    create_new_work = STAGE2_SYSTEM_PROMPT.index('\n  - To create new work there:')
    nested = textwrap.indent(guidance, '    ')

    assert FILED_FROM_PROJECT_KEY in guidance
    assert all(line.startswith('- ') for line in guidance.splitlines())
    assert STAGE2_SYSTEM_PROMPT.find(nested, create_new_work) > create_new_work
