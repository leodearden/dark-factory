"""``offline_lane_runs.py::command_cwd``: a lane command runs inside the offline-deep worktree."""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.config import LaneCommand
from orchestrator.offline_lane_runs import command_cwd

_ESCAPES = 'outside the offline-deep worktree'


def test_command_cwd_refuses_a_cwd_resolving_outside_the_worktree(tmp_path: Path):
    worktree, outside = tmp_path / 'wt', tmp_path / 'outside'
    worktree.mkdir()
    outside.mkdir()
    (worktree / 'escape').symlink_to(outside)

    with pytest.raises(ValueError, match=_ESCAPES) as excinfo:
        command_cwd(worktree, LaneCommand(name='q', command='true', cwd='escape'))

    message = str(excinfo.value)
    assert 'offline-lane: q:' in message
    assert "'escape'" in message
    assert str(outside.resolve()) in message
    assert str(worktree.resolve()) in message


def test_command_cwd_refuses_an_escaping_cwd_that_skipped_load_validation(tmp_path: Path):
    worktree = tmp_path / 'wt'
    worktree.mkdir()
    unvalidated = LaneCommand(name='q', command='true').model_copy(update={'cwd': '..'})

    with pytest.raises(ValueError, match=_ESCAPES):
        command_cwd(worktree, unvalidated)


def test_command_cwd_keeps_an_in_tree_cwd(tmp_path: Path):
    worktree = tmp_path / 'wt'
    (worktree / 'sub').mkdir(parents=True)
    (worktree / 'link').symlink_to(worktree / 'sub')

    assert command_cwd(worktree, LaneCommand(name='q', command='true', cwd='sub')) == worktree / 'sub'
    assert command_cwd(worktree, LaneCommand(name='q', command='true', cwd='link')) == worktree / 'link'


def test_command_cwd_accepts_a_worktree_reached_through_a_symlink(tmp_path: Path):
    real = tmp_path / 'wt'
    (real / 'sub').mkdir(parents=True)
    worktree = tmp_path / 'wt-link'
    worktree.symlink_to(real)

    assert command_cwd(worktree, LaneCommand(name='q', command='true')) == worktree
    assert command_cwd(worktree, LaneCommand(name='q', command='true', cwd='sub')) == worktree / 'sub'
