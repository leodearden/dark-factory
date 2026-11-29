"""Shared helpers for the cycle-progress alarm tests (task 3767).

``FakeClock`` drives ``ActiveRunRegistry(clock=...)`` and the alarm on one
settable UTC instant; ``touch_transcript`` writes a stage-CLI session
transcript into a run's per-run config dir with a chosen mtime, the artefact
the alarm counts as progress.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fused_memory.reconciliation.cli_stage_runner import run_config_dir_path

DEFAULT_START = datetime(2026, 11, 24, 6, 0, tzinfo=UTC)


class FakeClock:
    """A callable clock returning a settable tz-aware UTC instant."""

    def __init__(self, start: datetime = DEFAULT_START) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


def touch_transcript(
    data_dir: Path, run_id: str, at: datetime, *, name: str = 's.jsonl',
) -> Path:
    """Create ``<run config dir>/projects/enc/<name>`` with mtime *at*."""
    path = run_config_dir_path(data_dir, run_id) / 'projects' / 'enc' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}\n')
    stamp = at.timestamp()
    os.utime(path, (stamp, stamp))
    return path
