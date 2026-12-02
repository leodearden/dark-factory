"""Shared helpers for the lane scenes that trace the post-landing type-check (task 10998).

A module built by ``traced_type_module`` appends its label to ``<trace>/checks``
each time its type check runs, so ``traced_checks`` reads which landings ran
the post-landing check, in run order. ``landing_decision`` reads what a task's
done ``merge_attempt`` row recorded about it. ``scene_git`` runs one git command
in a scene repository, waiting out the index lock a live lane may hold.

It imports no merge-lane module, so it is not one of the merge-lane ratchet's
lane-importing test files. Imported by bare module name, like
``_merge_lane_fakes`` -- ``orchestrator/tests/`` has no ``__init__.py``.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from _poll_responsive import poll_responsive

from orchestrator.config import ModuleConfig
from orchestrator.event_store import EventStore, EventType


def traced_type_module(trace: Path, label: str = 'ran') -> ModuleConfig:
    """Module ``pkg``, whose type check appends *label* to the trace on each run."""
    return ModuleConfig(
        prefix='pkg', test_command=None, lint_command=None,
        type_check_command=f'echo {shlex.quote(label)} >> {shlex.quote(str(trace / "checks"))}',
    )


def traced_checks(trace: Path) -> list[str]:
    """The labels of the traced type checks that ran, in run order."""
    path = trace / 'checks'
    return path.read_text().split() if path.exists() else []


def runs_store(directory: Path) -> EventStore:
    """A scene's own runs.db in *directory*."""
    return EventStore(directory / 'runs.db', 'run-10998')


def merge_attempts(store: EventStore, task_id: str) -> list[dict[str, Any]]:
    """The payloads of *task_id*'s ``merge_attempt`` rows."""
    return [
        row['data'] for row in store.fetch_events_by_type(EventType.merge_attempt)
        if row['task_id'] == task_id
    ]


def landing_decision(store: EventStore, task_id: str) -> str:
    """The ``post_landing_typecheck`` that *task_id*'s one done row recorded."""
    [row] = [row for row in merge_attempts(store, task_id) if row['outcome'] == 'done']
    return row['post_landing_typecheck']


def _git_attempt(repo: Path, argv: tuple[str, ...]) -> tuple[str] | None:
    """One git command in *repo*: its stdout, or None while a live lane holds the index lock."""
    done = subprocess.run(['git', *argv], cwd=repo, capture_output=True, text=True)
    if done.returncode == 0:
        return (done.stdout.strip(),)
    assert 'index.lock' in done.stderr, done.stderr
    return None


async def scene_git(repo: Path, *argv: str) -> str:
    """Run one git command in *repo*, retrying while a live lane holds its index lock."""
    attempt = await poll_responsive(
        lambda: _git_attempt(repo, argv), label=f'git {argv[0]} in the scene repo',
    )
    assert attempt is not None
    return attempt[0]
