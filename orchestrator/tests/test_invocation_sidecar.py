"""InvocationSidecar: one _invoke's agent-session sidecar exists iff a started
session is in flight (task 4802).

Driven over a REAL on-disk TaskArtifacts, read back through
read_agent_session, so the assertions are about what the next boot's
harness will find.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from orchestrator.artifacts import AGENT_SESSION_SCHEMA_VERSION, TaskArtifacts
from orchestrator.invocation_sidecar import InvocationSidecar


@pytest.fixture
def artifacts(tmp_path: Path) -> TaskArtifacts:
    artifacts = TaskArtifacts(tmp_path)
    artifacts.init('42', 'X', 'Y')
    return artifacts


def _open(
    artifacts: TaskArtifacts | None,
    *,
    resuming: bool,
    planned_session_id: str,
    planned_resume_count: int = 0,
) -> InvocationSidecar:
    return InvocationSidecar.open(
        artifacts,
        task_id='42',
        role='implementer',
        planned_session_id=planned_session_id,
        planned_resume_count=planned_resume_count,
        resuming=resuming,
    )


def test_a_fresh_open_clears_a_leftover_sidecar(artifacts: TaskArtifacts):
    artifacts.write_agent_session('stale-sid', 'implementer', '2026-01-01T00:00:00+00:00')

    sidecar = _open(artifacts, resuming=False, planned_session_id='s1')

    assert artifacts.read_agent_session() is None
    assert sidecar.started_session_id is None


def test_a_resuming_open_names_the_resumed_session_at_once(artifacts: TaskArtifacts):
    artifacts.write_agent_session('other', 'implementer', '2026-01-01T00:00:00+00:00')

    sidecar = _open(artifacts, resuming=True, planned_session_id='r1', planned_resume_count=3)

    session = artifacts.read_agent_session()
    assert session is not None
    assert session.session_id == 'r1'
    assert session.resume_count == 3
    assert session.task_id == '42'
    assert session.role == 'implementer'
    assert session.schema_version == AGENT_SESSION_SCHEMA_VERSION == 2
    assert sidecar.started_session_id == 'r1'


def test_record_start_of_the_planned_fresh_session(artifacts: TaskArtifacts):
    sidecar = _open(artifacts, resuming=False, planned_session_id='s1')

    count = sidecar.record_start('s1')

    session = artifacts.read_agent_session()
    assert session is not None
    assert (session.session_id, session.resume_count, session.task_id) == ('s1', 0, '42')
    assert count == 0
    assert sidecar.started_session_id == 's1'


def test_the_planned_resume_count_belongs_only_to_the_planned_session(
    artifacts: TaskArtifacts,
):
    sidecar = _open(artifacts, resuming=True, planned_session_id='r1', planned_resume_count=3)

    count = sidecar.record_start('f2')

    session = artifacts.read_agent_session()
    assert session is not None
    assert (session.session_id, session.resume_count) == ('f2', 0)
    assert count == 0
    assert sidecar.started_session_id == 'f2'


def test_a_cap_hit_rearm_of_the_planned_session_keeps_its_count(artifacts: TaskArtifacts):
    sidecar = _open(artifacts, resuming=True, planned_session_id='r1', planned_resume_count=3)

    count = sidecar.record_start('r1')

    session = artifacts.read_agent_session()
    assert session is not None
    assert (session.session_id, session.resume_count) == ('r1', 3)
    assert count == 3


def test_without_artifacts_nothing_is_written_but_the_session_is_tracked(caplog):
    caplog.set_level(logging.INFO)
    fresh = _open(None, resuming=False, planned_session_id='s1')
    assert fresh.started_session_id is None
    assert fresh.record_start('s1') == 0
    assert fresh.started_session_id == 's1'
    fresh.close(cancelled=True)

    resumed = _open(None, resuming=True, planned_session_id='r1', planned_resume_count=2)
    assert resumed.started_session_id == 'r1'
    assert resumed.record_start('f2') == 0
    assert resumed.started_session_id == 'f2'
    resumed.close(cancelled=False)

    assert _exit_facts(caplog) == []


def _exit_facts(caplog) -> list[logging.LogRecord]:
    """The structured facts close() logs; they live in ``extra`` (INV-2)."""
    return [
        r for r in caplog.records
        if getattr(r, 'event', None) in {'agent_session_preserved', 'agent_cancelled_before_start'}
    ]


def test_close_after_completion_clears_the_sidecar(artifacts: TaskArtifacts, caplog):
    caplog.set_level(logging.INFO)
    sidecar = _open(artifacts, resuming=False, planned_session_id='s1')
    sidecar.record_start('s1')

    sidecar.close(cancelled=False)

    assert artifacts.read_agent_session() is None
    assert _exit_facts(caplog) == []


def test_a_cancelled_started_session_keeps_its_sidecar(artifacts: TaskArtifacts, caplog):
    caplog.set_level(logging.INFO)
    sidecar = _open(artifacts, resuming=True, planned_session_id='r1', planned_resume_count=3)

    sidecar.close(cancelled=True)

    session = artifacts.read_agent_session()
    assert session is not None
    assert (session.session_id, session.resume_count) == ('r1', 3)
    [fact] = _exit_facts(caplog)
    assert getattr(fact, 'event', None) == 'agent_session_preserved'
    assert getattr(fact, 'session_id', None) == 'r1'
    assert getattr(fact, 'task_id', None) == '42'
    assert getattr(fact, 'role', None) == 'implementer'


def test_a_cancel_before_any_start_leaves_nothing_and_says_so(
    artifacts: TaskArtifacts, caplog,
):
    caplog.set_level(logging.INFO)
    sidecar = _open(artifacts, resuming=False, planned_session_id='s1')

    sidecar.close(cancelled=True)

    assert artifacts.read_agent_session() is None
    [fact] = _exit_facts(caplog)
    assert getattr(fact, 'event', None) == 'agent_cancelled_before_start'
    assert getattr(fact, 'task_id', None) == '42'
    assert getattr(fact, 'role', None) == 'implementer'
