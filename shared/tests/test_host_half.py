"""The host half of a task: repo paths that only take effect once installed onto the host."""

import pytest

from shared.host_half import (
    found_on_main_host_half,
    host_install_paths,
    is_host_half_successor,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

#: Task 2901's real metadata.files: a normal task closed found_on_main whose
#: units and installer landed on main but were never installed on the host.
TASK_2901_FILES = [
    'scripts/legibility-transcript-check@.service',
    'scripts/legibility-transcript-check@.timer',
    'scripts/legibility/install-transcript-check-timer.sh',
    'scripts/legibility/check_transcript_check_liveness.sh',
    'scripts/tests/test_install_transcript_check_timer.py',
    'scripts/tests/test_check_transcript_check_liveness.py',
]

TASK_2901_HOST_HALF = (
    'scripts/legibility-transcript-check@.service',
    'scripts/legibility-transcript-check@.timer',
    'scripts/legibility/install-transcript-check-timer.sh',
)

#: Task 4543's real shape: the host half filed for task 4510.
TASK_4543 = {
    'id': 4543,
    'dependencies': [4510],
    'metadata': {'task_kind': 'deterministic', 'spawned_from': '4510'},
}


@pytest.mark.parametrize(
    'path',
    [
        'scripts/legibility-transcript-check@.service',
        'scripts/legibility-transcript-check@.timer',
        'scripts/fused-memory.socket.template',
        'scripts/lms-arm@.service.d/override.conf',
        'scripts/legibility/install-transcript-check-timer.sh',
        'scripts/deploy/install_laptop_battery_guard.sh',
    ],
)
def test_host_install_artifact_is_flagged(path):
    assert host_install_paths([path]) == (path,)


@pytest.mark.parametrize(
    'path',
    [
        'scripts/legibility/check_transcript_check_liveness.sh',
        'scripts/tests/test_install_transcript_check_timer.py',
        'docs/foo.service.md',
        'orchestrator/src/orchestrator/harness.py',
        'scripts/reinstall.sh',
    ],
)
def test_repo_only_path_is_not_flagged(path):
    assert host_install_paths([path]) == ()


def test_result_is_a_tuple_deduped_in_first_seen_order():
    paths = [
        'scripts/b.timer',
        'scripts/install-a.sh',
        'scripts/b.timer',
        'scripts/a.service',
        'scripts/install-a.sh',
    ]

    assert host_install_paths(paths) == (
        'scripts/b.timer',
        'scripts/install-a.sh',
        'scripts/a.service',
    )


def test_non_str_entries_are_ignored():
    paths = [None, 7, 'scripts/a.service', {'path': 'scripts/b.timer'}, ['scripts/c.socket']]

    assert host_install_paths(paths) == ('scripts/a.service',)


@pytest.mark.parametrize(
    'metadata',
    [
        {'files': TASK_2901_FILES},
        {'task_kind': 'normal', 'files': TASK_2901_FILES},
    ],
)
def test_found_on_main_normal_task_names_its_unexecuted_host_half(metadata):
    assert found_on_main_host_half(metadata, 'found_on_main') == TASK_2901_HOST_HALF


@pytest.mark.parametrize('provenance_kind', ['merged', None])
def test_other_provenance_kinds_have_no_host_half_here(provenance_kind):
    assert found_on_main_host_half({'files': TASK_2901_FILES}, provenance_kind) == ()


def test_deterministic_task_is_itself_the_host_half():
    metadata = {'task_kind': 'deterministic', 'files': TASK_2901_FILES}

    assert found_on_main_host_half(metadata, 'found_on_main') == ()


@pytest.mark.parametrize(
    'metadata',
    [
        {},
        {'files': None},
        {'files': 'scripts/a.service'},
        {'files': {'scripts/a.service': True}},
        {'files': ['scripts/legibility/check_transcript_check_liveness.sh', 'docs/foo.md']},
    ],
)
def test_no_host_install_path_in_files_means_no_host_half(metadata):
    assert found_on_main_host_half(metadata, 'found_on_main') == ()


def test_4543_is_the_host_half_successor_of_4510():
    assert is_host_half_successor(TASK_4543, 4510)
    assert is_host_half_successor(TASK_4543, '4510')


@pytest.mark.parametrize('dependency', [4510, '4510'])
@pytest.mark.parametrize('parent_id', [4510, '4510'])
def test_deterministic_dependent_is_a_successor(dependency, parent_id):
    task = {'dependencies': [12, dependency], 'metadata': {'task_kind': 'deterministic'}}

    assert is_host_half_successor(task, parent_id)


@pytest.mark.parametrize('spawned_from', [4510, '4510'])
@pytest.mark.parametrize('parent_id', [4510, '4510'])
def test_deterministic_spawned_from_is_a_successor_without_a_dependency(spawned_from, parent_id):
    task = {
        'dependencies': [],
        'metadata': {'task_kind': 'deterministic', 'spawned_from': spawned_from},
    }

    assert is_host_half_successor(task, parent_id)


def test_padded_spawned_from_names_its_parent():
    task = {'dependencies': [], 'metadata': {'task_kind': 'deterministic', 'spawned_from': ' 4510 '}}

    assert is_host_half_successor(task, 4510)


@pytest.mark.parametrize('spawned_from', [True, {'id': 4510}, ['4510'], '', None])
def test_spawned_from_naming_no_task_is_no_link(spawned_from):
    task = {'dependencies': [], 'metadata': {'task_kind': 'deterministic', 'spawned_from': spawned_from}}

    assert not is_host_half_successor(task, 4510)


def test_normal_dependent_is_not_a_successor():
    task = {'dependencies': [4510], 'metadata': {'task_kind': 'normal', 'spawned_from': '4510'}}

    assert not is_host_half_successor(task, 4510)


def test_deterministic_task_with_neither_link_is_not_a_successor():
    task = {
        'dependencies': [4511],
        'metadata': {'task_kind': 'deterministic', 'spawned_from': '4511'},
    }

    assert not is_host_half_successor(task, 4510)


@pytest.mark.parametrize(
    'task',
    [
        {'dependencies': [4510]},
        {'dependencies': [4510], 'metadata': None},
        {'dependencies': [4510], 'metadata': {}},
    ],
)
def test_task_with_no_metadata_is_not_a_successor(task):
    assert not is_host_half_successor(task, 4510)
