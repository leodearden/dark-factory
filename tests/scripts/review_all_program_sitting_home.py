"""A review-all run home seeded with two authored wave-1 streams and their open questions, for the sitting suites.

A non-test helper (importable through ``tests/scripts/conftest.py``'s ``sys.path``
insert). The home carries the fixture ``program.json``, a ``stream_status
authored`` ledger line for S1 (from ``S1.author.amend.json``) and S3 (from
``S3.author.sitting.json``), and one ``question`` line per open question of those
returns. Its store URL is unreachable, so a script that succeeds over it read the
home alone; ``with_store`` points it at a store for the one suite that needs one.
Every sitting path comes from ``state.Home``. Fixture files are copied, never edited.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from review_all_program_cli import FIXTURE_RETURNS, ProgramEnv, load_program_module
from review_all_program_fixture import FIXTURE_DIR

state = load_program_module('state')
questions = load_program_module('questions')

SITTING_FIXTURE = FIXTURE_DIR / 'sitting'
UNREACHABLE_STORE = 'http://127.0.0.1:9/mcp'
SEEDED_AT = '2026-11-28T12:00:00Z'
SEEDED_BY = 'lead'
SEEDED_RETURNS: Mapping[str, str] = {'S1': 'S1.author.amend.json', 'S3': 'S3.author.sitting.json'}
"""Each seeded stream, and the fixture author return its ledger lines come from."""
WAVE, ROUND = 1, 1


def _open_question(raw: Mapping[str, Any]) -> Any:
    return state.OpenQuestion(
        id=raw['id'], question=raw['question'], options=tuple(raw['options']),
        recommendation=raw['recommendation'], needs_human=raw['needs_human'],
        source=state.QuestionSource(raw['source']), lead_rulable=raw.get('lead_rulable', False),
    )


def _seed_lines(home: Any) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for stream, fixture_name in SEEDED_RETURNS.items():
        data = json.loads((FIXTURE_RETURNS / fixture_name).read_text())
        return_name = str(home.returns_file(stream, state.Pass.AUTHOR).relative_to(home.root))
        entries = [
            (state.LedgerOp.STREAM_STATUS, {
                'stream': stream, 'status': str(state.StreamStatus.AUTHORED),
                'prd_path': data['prd_path'], 'return': return_name,
            }),
            *((state.LedgerOp.QUESTION, questions.question_entry(stream, _open_question(raw), return_name))
              for raw in data['open_questions']),
        ]
        for op, fields in entries:
            lines.append({'seq': len(lines) + 1, 'at': SEEDED_AT, 'by': SEEDED_BY, 'op': str(op), **fields})
    return lines


@dataclass(frozen=True)
class SittingHome:
    """One test's seeded run home, the env its scripts run in, and a scratch directory outside the home."""

    env: ProgramEnv
    scratch: Path

    @property
    def home(self) -> Any:
        """The run's ``state.Home``."""
        return state.Home(self.env.home)

    @property
    def sitting(self) -> Any:
        """The ``state.SittingFiles`` of wave 1, round 1."""
        return self.home.sitting(WAVE, ROUND)

    def put(self, name: str) -> Path:
        """Copy ``fixture/sitting/<name>`` (``sections/<S>.json`` or ``carried.json``) to its sitting path."""
        source = SITTING_FIXTURE / name
        if name == 'carried.json':
            target = self.sitting.carried
        else:
            directory, _, file_name = name.partition('/')
            assert directory == 'sections', f'{name} is no sitting file the home holds'
            target = self.sitting.section(Path(file_name).stem)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return target

    def amend_question(self, ref: str, **fields: Any) -> None:
        """Append one ``question`` line re-recording *ref* with *fields* changed, as ``apply_return --amend`` does."""
        ledger = state.read_ledger(self.home)
        recorded = questions.recorded_questions(ledger)[state.ItemRef.parse(ref)]
        amended = dataclasses.replace(state.OpenQuestion(
            id=recorded.ref.question, question=recorded.question, options=recorded.options,
            recommendation=recorded.recommendation, needs_human=recorded.needs_human,
            source=recorded.source, lead_rulable=recorded.lead_rulable,
        ), **fields)
        entry = questions.question_entry(recorded.ref.stream, amended, recorded.return_name)
        state.append_ledger(self.home, [{
            'seq': state.next_seq(ledger), 'at': SEEDED_AT, 'by': SEEDED_BY,
            'op': str(state.LedgerOp.QUESTION), **entry,
        }])

    def put_triage_draft(self) -> Path:
        """A scratch copy of the fixture triage draft, outside the home."""
        target = self.scratch / 'triage-draft.json'
        shutil.copyfile(SITTING_FIXTURE / 'triage.json', target)
        return target

    def run(self, script: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
        return self.env.run(script, *args)

    def with_store(self, store_url: str) -> SittingHome:
        return dataclasses.replace(self, env=dataclasses.replace(self.env, store_url=store_url))


def sitting_home(tmp_path: Path) -> SittingHome:
    """The seeded home under *tmp_path*, its scripts pointed at an unreachable store."""
    env = ProgramEnv.under(tmp_path / 'run', UNREACHABLE_STORE)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    home = state.Home(env.home)
    home.root.mkdir(parents=True)
    shutil.copyfile(FIXTURE_DIR / 'program.json', home.program_json)
    state.append_ledger(home, _seed_lines(home))
    return SittingHome(env, scratch)

