"""Tests for scripts/report_auto_consolidations.py (task 5242).

The ledger the script reads is written by the production writers, never by
hand: proposals through ``consolidation_proposal.py::record_proposal``, their
outcomes by one REAL ``run_auto_consolidation`` cycle over the executor
suite's stateful Mem0 fake and a scripted adjudicator, and the calibration row
through ``CalibrationRecord.to_ledger_record``. The fused-memory test helpers
are loaded by path: fused-memory/tests is not on this suite's sys.path.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import report_auto_consolidations as mod
from escalation.queue import EscalationQueue
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator import Decision
from fused_memory.reconciliation.consolidation_auto_executor import run_auto_consolidation
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    SHOWN_TEXT_CHARS,
    ProposalOutcome,
    outcome_from_record,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

_FUSED_MEMORY_TESTS = Path(__file__).resolve().parents[2] / 'fused-memory' / 'tests'


def _load_helper(name: str) -> ModuleType:
    """Load one fused-memory test helper by path, registered under its bare name."""
    spec = importlib.util.spec_from_file_location(name, _FUSED_MEMORY_TESTS / f'{name}.py')
    assert spec is not None and spec.loader is not None, name
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fakes = _load_helper('_auto_consolidation_fakes')
doubles = _load_helper('_adjudicator_doubles')
wiring = _load_helper('_auto_consolidation_wiring')
historical = _load_helper('_pre_adjudicator_outcome')

PROJECT_ID: str = fakes.PROJECT_ID
NOW = fakes.NOW
SINCE = (NOW - timedelta(days=1)).isoformat()
PROPOSAL_RUN = 'run-1'
EXEC_RUN = 'exec-1'
LATE_PROPOSAL_RUN = 'run-2'
DRY_RUN_EXEC = 'exec-2'
LONG_CONTENT = 'The retry budget is per task and never per attempt. ' * 40

TOPICS = {
    'EXEC': 'retry-budget-rule',
    'TAG': 'merge-lane-lock',
    'DROP': 'scheduler-eviction-order',
    'UNRES': 'worktree-cleanup-timing',
    'MIXED': 'quota-window-reset',
    'DRY': 'escalation-ladder-depth',
}


class FakeMemoryService(fakes.FakeMemoryService):
    """The executor suite's stateful Mem0, plus the ledger wiring the script's --revert calls."""

    def set_recon_ledger(self, store: Any) -> None:
        self.recon_ledger = store


@dataclass(frozen=True)
class World:
    db: Path
    svc: FakeMemoryService
    members: Mapping[str, Sequence[str]]
    calibration_identity: str

    def topic(self, name: str) -> str:
        return TOPICS[name]

    def key(self, name: str, run_id: str = PROPOSAL_RUN) -> str:
        return f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{TOPICS[name]}/{run_id}'


@pytest.fixture(autouse=True)
def writable_mem0_dir(tmp_path, monkeypatch):
    mem0_dir = tmp_path / 'mem0'
    mem0_dir.mkdir()
    monkeypatch.setenv('MEM0_DIR', str(mem0_dir))
    return mem0_dir


def _answer(drop_ids: set[str], unresolved_ids: set[str]):
    def answer(request: Mapping[str, Any]):
        shown = set(wiring.shown_member_ids(request))
        if shown & drop_ids:
            return doubles.verdict_reply(Decision.drop)
        if shown & unresolved_ids:
            return doubles.verdict_reply(Decision.unresolved)
        return wiring.keep_shown_reply(request)

    return answer


async def _cycle(svc, ledger, queue, *, run_id, config, answer, now) -> None:
    await run_auto_consolidation(
        svc,
        fakes.FakeTaskBackend(),
        queue,
        project_id=PROJECT_ID,
        project_root='/tmp/project-root',
        run_id=run_id,
        config=config,
        active_tasks=[],
        report=StageReport(stage=StageId.memory_consolidator, started_at=now, completed_at=now),
        now=now,
        adjudicator=wiring.scripted_wiring(answer, config=config),
    )


async def _write_executor_ledger(tmp_path: Path) -> World:
    db = tmp_path / 'main' / 'data' / 'reconciliation' / 'reconciliation.db'
    db.parent.mkdir(parents=True)
    ledger = ReconLedgerStore(db)
    await ledger.initialize()
    try:
        config = fakes.enabled_config()
        svc = FakeMemoryService(ledger, consolidation_auto=config)
        calibration = await wiring.seed_passed_calibration(
            ledger, wiring.settings_for(config), now=NOW - timedelta(hours=2),
        )
        incumbent = svc.seed(topic=TOPICS['TAG'], canonical=True, content='The merge lane lock note.')
        members = {
            'EXEC': [svc.seed(content=LONG_CONTENT), *svc.seed_many(2)],
            'TAG': [*svc.seed_many(2, topic=TOPICS['TAG']), *svc.seed_many(2), incumbent],
            'DROP': svc.seed_many(2),
            'UNRES': svc.seed_many(2),
            'MIXED': [*svc.seed_many(2), svc.seed(category='observations_and_summaries')],
            'DRY': svc.seed_many(2),
        }
        for name in ('EXEC', 'TAG', 'DROP', 'UNRES', 'MIXED'):
            await fakes.propose(ledger, topic=TOPICS[name], member_ids=members[name], run_id=PROPOSAL_RUN)
        queue = EscalationQueue(tmp_path / 'esc')
        answer = _answer(set(members['DROP']), set(members['UNRES']))
        await _cycle(svc, ledger, queue, run_id=EXEC_RUN, config=config, answer=answer, now=NOW)

        late = NOW + timedelta(minutes=30)
        await fakes.propose(
            ledger, topic=TOPICS['DRY'], member_ids=members['DRY'], run_id=LATE_PROPOSAL_RUN, now=late,
        )
        dry = fakes.enabled_config(enabled=False)
        await _cycle(
            svc, ledger, queue, run_id=DRY_RUN_EXEC, config=dry, answer=answer, now=late + timedelta(minutes=30),
        )
    finally:
        await ledger.close()
    return World(db=db, svc=svc, members=members, calibration_identity=calibration.identity)


@pytest.fixture
def executor_ledger(tmp_path) -> World:
    return asyncio.run(_write_executor_ledger(tmp_path))


def _main(capsys, argv: Sequence[str]) -> tuple[int, str, str]:
    code = mod.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _listing_args(world: World, *extra: str) -> list[str]:
    return ['--db', str(world.db), '--project-id', PROJECT_ID, '--since', SINCE, *extra]


def _stored_outcome(world: World, name: str, run_id: str = PROPOSAL_RUN) -> ProposalOutcome:
    async def read():
        store = ReconLedgerStore(world.db)
        await store.initialize()
        try:
            return await store.get_by_identity(
                PROJECT_ID, RECORD_KIND_CONSOLIDATION_PROPOSAL, '', TOPICS[name], run_id,
            )
        finally:
            await store.close()

    row = asyncio.run(read())
    assert row is not None
    outcome = outcome_from_record(row)
    assert outcome is not None
    return outcome


def _section(text: str, name: str) -> str:
    """The lines under the ``-- <name> (N) --`` heading, up to the next heading."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f'-- {name} ('))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith(('-- ', '== '))),
        len(lines),
    )
    return '\n'.join(lines[start + 1:end])


def _row_block(text: str, ledger_key: str) -> str:
    """The row line naming *ledger_key* and its more-indented detail lines."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(ledger_key))
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines) and len(lines[end]) - len(lines[end].lstrip()) > indent:
        end += 1
    return '\n'.join(lines[start:end])


def _rows_by_key(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {row['ledger_key']: row for row in payload['proposals']['rows']}


class TestListing:
    def test_text_names_every_row_under_its_state_section(self, executor_ledger, capsys):
        world = executor_ledger
        code, out, _ = _main(capsys, _listing_args(world))

        assert code == 0
        execution = _stored_outcome(world, 'EXEC')
        assert execution.canonical_minted and execution.canonical_id is not None
        assert world.key('EXEC') in _section(out, 'execution')
        assert execution.canonical_id in _row_block(out, world.key('EXEC'))
        assert world.key('TAG') in _section(out, 'tag_only')
        assert world.key('DROP') in _section(out, 'dropped')
        assert world.key('UNRES') in _section(out, 'unresolved')
        assert world.key('MIXED') in _section(out, 'refused')
        assert 'mixed_category' in _row_block(out, world.key('MIXED'))
        assert world.key('DRY', LATE_PROPOSAL_RUN) in _section(out, 'dry_run')

    @pytest.mark.parametrize(
        ('name', 'run_id'),
        [('EXEC', PROPOSAL_RUN), ('TAG', PROPOSAL_RUN), ('DROP', PROPOSAL_RUN),
         ('UNRES', PROPOSAL_RUN), ('DRY', LATE_PROPOSAL_RUN)],
    )
    def test_text_shows_each_adjudication(self, executor_ledger, capsys, name, run_id):
        world = executor_ledger
        _, out, _ = _main(capsys, _listing_args(world))

        adjudication = _stored_outcome(world, name, run_id).adjudication
        assert adjudication is not None
        block = _row_block(out, world.key(name, run_id))
        assert f'decision={adjudication.decision}' in block
        assert f'reason_code={adjudication.reason_code}' in block
        assert f'identity={adjudication.identity[:mod.IDENTITY_PREFIX_CHARS]}' in block
        assert f'cost_usd={mod.or_dash(adjudication.cost_usd)}' in block

    def test_text_shows_the_calibration_record(self, executor_ledger, capsys):
        world = executor_ledger
        _, out, _ = _main(capsys, _listing_args(world))

        calibrations = out[out.index('== calibrations'):]
        assert world.calibration_identity in calibrations
        assert 'state=pass' in _row_block(calibrations, world.calibration_identity)

    def test_json_carries_what_the_adjudicator_was_shown(self, executor_ledger, capsys):
        world = executor_ledger
        code, out, _ = _main(capsys, _listing_args(world, '--json'))

        assert code == 0
        payload = json.loads(out)
        rows = _rows_by_key(payload)
        shown = rows[world.key('EXEC')]['outcome']['adjudication']['shown']
        assert {entry['id'] for entry in shown} == set(world.members['EXEC'])
        for entry in shown:
            assert set(entry) == {'id', 'content_sha256', 'text'}
            content = world.svc.records[entry['id']]['content']
            assert entry['text'] == content[:SHOWN_TEXT_CHARS]
        long_entry = next(e for e in shown if e['id'] == world.members['EXEC'][0])
        assert len(long_entry['text']) == SHOWN_TEXT_CHARS

    def test_json_lists_the_calibration_identity(self, executor_ledger, capsys):
        world = executor_ledger
        _, out, _ = _main(capsys, _listing_args(world, '--json'))

        (calibration,) = json.loads(out)['calibrations']['records']
        assert calibration['identity'] == world.calibration_identity
        assert calibration['state'] == 'pass'

    def test_json_rows_carry_the_executor_ledger_key(self, executor_ledger, capsys):
        world = executor_ledger
        _, out, _ = _main(capsys, _listing_args(world, '--json'))

        rows = json.loads(out)['proposals']['rows']
        assert {row['ledger_key'] for row in rows} == {
            *(world.key(name) for name in ('EXEC', 'TAG', 'DROP', 'UNRES', 'MIXED')),
            world.key('DRY', LATE_PROPOSAL_RUN),
        }
        for row in rows:
            assert row['ledger_key'] == f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{row["topic"]}/{row["run_id"]}'


def _empty_ledger(tmp_path: Path) -> Path:
    db = tmp_path / 'empty' / 'reconciliation.db'
    db.parent.mkdir(parents=True)

    async def create():
        store = ReconLedgerStore(db)
        await store.initialize()
        await store.close()

    asyncio.run(create())
    return db


def _add_pending(world: World, topic: str, *, at) -> str:
    async def write():
        store = ReconLedgerStore(world.db)
        await store.initialize()
        try:
            await fakes.propose(store, topic=topic, member_ids=world.svc.seed_many(2), run_id='run-3', now=at)
        finally:
            await store.close()

    asyncio.run(write())
    return f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{topic}/run-3'


class TestProducerState:
    def test_an_empty_ledger_says_no_producer_has_written(self, tmp_path, capsys):
        db = _empty_ledger(tmp_path)
        argv = ['--db', str(db), '--project-id', PROJECT_ID, '--since', SINCE]

        code, out, _ = _main(capsys, argv)

        assert code == 2
        proposals = out[out.index('== proposals'):out.index('== calibrations')]
        calibrations = out[out.index('== calibrations'):]
        assert 'no producer has written here' in proposals
        assert 'no producer has written here' in calibrations
        code, out, _ = _main(capsys, [*argv, '--json'])
        payload = json.loads(out)
        assert code == 2
        assert payload['proposals']['producer_state'] == 'no_producer'
        assert payload['calibrations']['producer_state'] == 'no_producer'

    def test_an_empty_window_is_not_a_missing_producer(self, executor_ledger, capsys):
        world = executor_ledger
        later = (NOW + timedelta(days=3)).isoformat()
        argv = ['--db', str(world.db), '--project-id', PROJECT_ID, '--since', later]

        code, out, _ = _main(capsys, argv)

        assert code == 2
        assert 'nothing happened' in out
        assert 'no producer has written here' not in out
        code, out, _ = _main(capsys, [*argv, '--json'])
        payload = json.loads(out)
        assert code == 2
        assert payload['proposals']['rows'] == []
        assert payload['proposals']['producer_state'] == 'written'
        assert payload['calibrations']['producer_state'] == 'written'
        assert [r['identity'] for r in payload['calibrations']['records']] == [world.calibration_identity]


class TestSelection:
    def _keys(self, capsys, world: World, *selector: str) -> set[str]:
        code, out, _ = _main(capsys, ['--db', str(world.db), '--project-id', PROJECT_ID, '--json', *selector])
        assert code == 0
        return set(_rows_by_key(json.loads(out)))

    def test_a_run_id_lists_the_rows_it_proposed(self, executor_ledger, capsys):
        world = executor_ledger
        assert self._keys(capsys, world, '--run-id', PROPOSAL_RUN) == {
            world.key(name) for name in ('EXEC', 'TAG', 'DROP', 'UNRES', 'MIXED')
        }

    def test_a_run_id_lists_the_rows_it_acted_on(self, executor_ledger, capsys):
        world = executor_ledger
        assert self._keys(capsys, world, '--run-id', DRY_RUN_EXEC) == {world.key('DRY', LATE_PROPOSAL_RUN)}

    @pytest.mark.parametrize('window_flag', ['--since', '--until'])
    def test_a_run_id_is_refused_beside_a_window(self, executor_ledger, capsys, window_flag):
        world = executor_ledger
        code, out, err = _main(capsys, [
            '--db', str(world.db), '--project-id', PROJECT_ID, '--run-id', PROPOSAL_RUN, window_flag, SINCE,
        ])
        assert code == 2
        assert out == ''
        assert '--run-id' in err

    def test_a_naive_timestamp_is_refused(self, executor_ledger, capsys):
        world = executor_ledger
        with pytest.raises(SystemExit) as exc:
            mod.main(['--db', str(world.db), '--since', '2026-07-01T00:00:00'])
        assert exc.value.code == 2
        assert capsys.readouterr().out == ''

    def test_the_window_matches_the_time_of_action(self, executor_ledger, capsys):
        world = executor_ledger
        acted_late = _stored_outcome(world, 'DRY', LATE_PROPOSAL_RUN).acted_at
        start, end = NOW + timedelta(minutes=45), NOW + timedelta(minutes=75)
        assert start.isoformat() < acted_late < end.isoformat()

        assert self._keys(capsys, world, '--since', start.isoformat(), '--until', end.isoformat()) == {
            world.key('DRY', LATE_PROPOSAL_RUN),
        }

    def test_a_proposal_created_in_the_window_but_acted_after_it_is_not_listed(self, executor_ledger, capsys):
        world = executor_ledger
        code, _, _ = _main(capsys, [
            '--db', str(world.db), '--project-id', PROJECT_ID,
            '--since', (NOW + timedelta(minutes=15)).isoformat(),
            '--until', (NOW + timedelta(minutes=40)).isoformat(),
        ])
        assert code == 2

    def test_a_pending_row_is_matched_by_its_creation(self, executor_ledger, capsys):
        world = executor_ledger
        created = NOW + timedelta(days=2)
        key = _add_pending(world, 'pending-cache-flush', at=created)
        window = ('--since', (created - timedelta(minutes=1)).isoformat(),
                  '--until', (created + timedelta(minutes=1)).isoformat())

        assert self._keys(capsys, world, *window) == {key}
        _, out, _ = _main(capsys, ['--db', str(world.db), '--project-id', PROJECT_ID, *window])
        assert key in _section(out, 'pending')


class TestUnreadableLedger:
    def test_a_missing_file_exits_3_and_is_not_created(self, tmp_path, capsys):
        missing = tmp_path / 'nowhere' / 'reconciliation.db'

        code, out, err = _main(capsys, ['--db', str(missing), '--project-id', PROJECT_ID])

        assert code == 3
        assert out == ''
        assert str(missing) in err
        assert not missing.exists()
        assert not missing.parent.exists()

    def test_a_file_without_the_ledger_table_exits_3_naming_it(self, tmp_path, capsys):
        other = tmp_path / 'other.db'
        with closing(sqlite3.connect(other)) as conn:
            conn.execute('CREATE TABLE something_else (x)')
            conn.commit()

        code, out, err = _main(capsys, ['--db', str(other), '--project-id', PROJECT_ID])

        assert code == 3
        assert out == ''
        assert str(other) in err
        assert 'recon_ledger' in err
