"""plan-tools flags a plan entry naming a host configuration path (task 4573).

add_plan_step, add_prerequisite, replace_plan_step and confirm_plan attach
``host_config_paths`` to their response when an entry's description names a
``~/.config`` or ``/etc`` path, which no lane of a normal task can write. The
flag is advisory: the entry is still stored and the plan is still confirmed.
A sibling of ``test_plan_tools_foreign_task_meta.py``, run on a REAL dual-root
linked worktree.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _git_checkouts import main_checkout_with_lane

from orchestrator.artifacts import TaskArtifacts
from orchestrator.mcp.foreign_task_meta import FOREIGN_TASK_META_KEY
from orchestrator.mcp.host_config_paths import HOST_CONFIG_PATHS_KEY, HOST_CONFIG_PATHS_NOTE
from orchestrator.mcp.plan_tools import (
    _add_plan_step,
    _add_prerequisite,
    _confirm_plan,
    _create_plan,
    _replace_plan_step,
)

pytestmark = pytest.mark.medium

_UNIT = '~/.config/systemd/user/x.service'
_DIRTY = f'install -m 0644 scripts/x.service {_UNIT}'


@pytest.fixture
def wt(tmp_path: Path) -> Path:
    return main_checkout_with_lane(tmp_path)[1]


@pytest.fixture
def artifacts(wt: Path) -> TaskArtifacts:
    a = TaskArtifacts.for_task(wt, '4573')
    a.init('4573', 'T', 'D')
    _create_plan(a, '4573', 'T', 'A', ['mod/a.py'])
    return a


def _via_add_plan_step(a: TaskArtifacts, description: str) -> tuple[dict[str, Any], str, str]:
    return _add_plan_step(a, 'step-1', 'impl', description), 'step-1', 'steps'


def _via_add_prerequisite(a: TaskArtifacts, description: str) -> tuple[dict[str, Any], str, str]:
    return _add_prerequisite(a, 'pre-1', description), 'pre-1', 'prerequisites'


def _via_replace_plan_step(a: TaskArtifacts, description: str) -> tuple[dict[str, Any], str, str]:
    _add_plan_step(a, 'step-1', 'impl', 'clean')
    return _replace_plan_step(a, 'step-1', 'impl', description), 'step-1', 'steps'


def _via_replace_prerequisite(a: TaskArtifacts, description: str) -> tuple[dict[str, Any], str, str]:
    _add_prerequisite(a, 'pre-1', 'clean')
    return _replace_plan_step(a, 'pre-1', 'impl', description), 'pre-1', 'prerequisites'


_Writer = Callable[[TaskArtifacts, str], tuple[dict[str, Any], str, str]]
_WRITERS = pytest.mark.parametrize(
    'write',
    [_via_add_plan_step, _via_add_prerequisite, _via_replace_plan_step, _via_replace_prerequisite],
    ids=['add_plan_step', 'add_prerequisite', 'replace_plan_step', 'replace_prerequisite'],
)


@_WRITERS
def test_a_host_dirty_entry_is_stored_and_flagged(artifacts: TaskArtifacts, write: _Writer):
    response, entry_id, collection = write(artifacts, _DIRTY)

    assert response['status'] == 'ok'
    stored = next(e for e in artifacts.read_plan()[collection] if e['id'] == entry_id)
    assert stored['description'] == _DIRTY
    assert response[HOST_CONFIG_PATHS_KEY] == {
        'paths': {entry_id: [_UNIT]},
        'note': HOST_CONFIG_PATHS_NOTE,
    }


@_WRITERS
def test_a_clean_entry_carries_no_host_flag(artifacts: TaskArtifacts, write: _Writer):
    response, _, _ = write(artifacts, 'edit mod/a.py')

    assert response['status'] == 'ok'
    assert HOST_CONFIG_PATHS_KEY not in response


def test_confirm_plan_flags_the_host_dirty_step_and_still_confirms(artifacts: TaskArtifacts):
    _add_prerequisite(artifacts, 'pre-1', 'clean')
    _add_plan_step(artifacts, 'step-1', 'impl', _DIRTY)
    _add_plan_step(artifacts, 'step-2', 'test', 'clean')

    response = _confirm_plan(artifacts)

    assert response['status'] == 'ok'
    assert response['finalized'] is True
    assert response[HOST_CONFIG_PATHS_KEY]['paths'] == {'step-1': [_UNIT]}
    assert '_finalized_at' in artifacts.read_plan()


def test_a_refused_confirm_plan_still_carries_the_host_flag(wt: Path):
    a = TaskArtifacts.for_task(wt, '4573')
    a.init('4573', 'T', 'D')
    _create_plan(a, '4573', 'T', 'A', [])
    _add_plan_step(a, 'step-1', 'impl', _DIRTY)

    response = _confirm_plan(a)

    assert response['status'] == 'error'
    assert 'no files' in response['message']
    assert response[HOST_CONFIG_PATHS_KEY]['paths'] == {'step-1': [_UNIT]}


def test_an_entry_naming_both_foreign_meta_and_host_config_carries_both_flags(
    artifacts: TaskArtifacts, wt: Path,
):
    foreign = str(wt.parent / '.task-meta' / '4762' / 'plan.json')

    response = _add_plan_step(artifacts, 'step-1', 'impl', f'cp {foreign} {_UNIT}')

    assert response['status'] == 'ok'
    assert response[FOREIGN_TASK_META_KEY]['paths'] == {'step-1': [foreign]}
    assert response[HOST_CONFIG_PATHS_KEY]['paths'] == {'step-1': [_UNIT]}


def test_a_legacy_worktree_with_no_linked_git_still_gets_the_host_flag(tmp_path: Path):
    legacy = TaskArtifacts(tmp_path)
    legacy.init('4573', 'T', 'D')
    _create_plan(legacy, '4573', 'T', 'A', ['mod/a.py'])

    response = _add_plan_step(legacy, 'step-1', 'impl', _DIRTY)

    assert response['status'] == 'ok'
    assert response[HOST_CONFIG_PATHS_KEY]['paths'] == {'step-1': [_UNIT]}
