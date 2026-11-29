"""The markup fact journal never appends through a planted symlink (task 12150 review).

Task 12150 granted sandboxed roles write access to the main checkout's
markup-guard journal directory, which unsandboxed servers (architect
plan-tools, reviewer verdict-tools) also append to. A sandboxed agent can
therefore replace ``plan-tools.jsonl`` with a symlink to a file the sandbox
keeps read-only, and the next unsandboxed fact would land there. The journal
refuses to follow it: the append fails, is logged, and the outcome stands.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shared.mcp_markup_middleware import FACT_MARKUP_DETECTED

from orchestrator.mcp import markup_journal

VICTIM_TEXT = '[core]\n\tbare = false\n'


@pytest.mark.asyncio
async def test_a_symlinked_journal_is_not_followed(tmp_path: Path):
    victim = tmp_path / 'victim-config'
    victim.write_text(VICTIM_TEXT, encoding='utf-8')
    journal = markup_journal.journal_path(tmp_path, 'plan-tools')
    journal.parent.mkdir(parents=True)
    journal.symlink_to(victim)
    sink = markup_journal.make_fact_journal(
        worktree=tmp_path / 'lane',
        server_label='plan-tools',
        subject_task_id=lambda: '12150',
        resolve_root=lambda _worktree: tmp_path,
    )

    located = await sink({
        'fact': FACT_MARKUP_DETECTED,
        'tool': 'record_step_deviation',
        'param': 'observed',
        'outcome': 'rejected',
    })

    assert located is None
    assert journal.is_symlink()
    assert victim.read_text(encoding='utf-8') == VICTIM_TEXT
