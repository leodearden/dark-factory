"""cli_stage_runner.py::newest_transcript_write (task 3767).

The cycle-progress alarm counts a write to the executing stage CLI's session
transcript as progress. This reader names exactly the per-run config dir
``BaseStage.run`` writes to and returns the newest ``projects/**/*.jsonl``
mtime there, creating nothing.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

from fused_memory.reconciliation.cli_stage_runner import (
    newest_transcript_write,
    run_config_dir_path,
)

RUN_ID = 'run-transcript'
T1 = datetime(2026, 11, 24, 6, 0, tzinfo=UTC)
T2 = T1 + timedelta(minutes=5)
T3 = T2 + timedelta(minutes=5)


def _write_at(path, at):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}\n')
    os.utime(path, (at.timestamp(), at.timestamp()))


def test_none_when_run_dir_absent_and_nothing_is_created(tmp_path):
    run_dir = run_config_dir_path(tmp_path, RUN_ID)
    assert newest_transcript_write(tmp_path, RUN_ID) is None
    assert not run_dir.exists()


def test_none_when_dir_has_no_projects_subtree(tmp_path):
    run_config_dir_path(tmp_path, RUN_ID).mkdir(parents=True)
    assert newest_transcript_write(tmp_path, RUN_ID) is None


def test_none_when_projects_subtree_has_no_jsonl(tmp_path):
    _write_at(run_config_dir_path(tmp_path, RUN_ID) / 'projects' / 'enc' / 'notes.txt', T1)
    assert newest_transcript_write(tmp_path, RUN_ID) is None


def test_newest_jsonl_mtime_including_subagent_transcripts(tmp_path):
    projects = run_config_dir_path(tmp_path, RUN_ID) / 'projects' / 'enc'
    _write_at(projects / 'a.jsonl', T1)
    _write_at(projects / 'a' / 'subagents' / 'agent-x.jsonl', T2)

    newest = newest_transcript_write(tmp_path, RUN_ID)

    assert newest == T2
    assert newest is not None and newest.utcoffset() == timedelta(0)


def test_newer_non_transcript_files_are_ignored(tmp_path):
    run_dir = run_config_dir_path(tmp_path, RUN_ID)
    _write_at(run_dir / 'projects' / 'enc' / 'a.jsonl', T2)
    _write_at(run_dir / '.credentials.json', T3)
    _write_at(run_dir / 'settings.json', T3)
    assert newest_transcript_write(tmp_path, RUN_ID) == T2


def test_another_runs_transcript_does_not_count(tmp_path):
    _write_at(run_config_dir_path(tmp_path, 'other-run') / 'projects' / 'enc' / 'b.jsonl', T3)
    assert newest_transcript_write(tmp_path, RUN_ID) is None
    _write_at(run_config_dir_path(tmp_path, RUN_ID) / 'projects' / 'enc' / 'a.jsonl', T1)
    assert newest_transcript_write(tmp_path, RUN_ID) == T1
