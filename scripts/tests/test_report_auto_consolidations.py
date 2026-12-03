"""Tests for scripts/report_auto_consolidations.py (task 5242).

The ledger the script reads is written by the production writers, never by
hand: proposals through ``consolidation_proposal.py::record_proposal``, their
outcomes by one REAL ``run_auto_consolidation`` cycle over the executor
suite's stateful Mem0 fake and a scripted adjudicator, and the calibration row
through ``CalibrationRecord.to_ledger_record``. The fused-memory test helpers
are loaded by path (``fused_memory_test_helpers.py``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sqlite3
import subprocess
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import report_auto_consolidations as mod
from escalation.queue import EscalationQueue
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator import Decision
from fused_memory.reconciliation.consolidation_adjudicator_calibration import CalibrationRecord
from fused_memory.reconciliation.consolidation_auto_executor import run_auto_consolidation
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    SHOWN_TEXT_CHARS,
    ConsolidationProposal,
    ProposalOutcome,
    outcome_from_record,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore
from fused_memory_test_helpers import load_fused_memory_test_helper
from shared.project_layout import reconciliation_ledger_db
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

fakes = load_fused_memory_test_helper('_auto_consolidation_fakes')
doubles = load_fused_memory_test_helper('_adjudicator_doubles')
wiring = load_fused_memory_test_helper('_auto_consolidation_wiring')
historical = load_fused_memory_test_helper('_pre_adjudicator_outcome')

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
    """The executor suite's stateful Mem0, opened by --revert as ``maintenance_service(recon_ledger=)`` opens the live one."""

    @asynccontextmanager
    async def open_over(self, recon_ledger: Any) -> AsyncIterator[FakeMemoryService]:
        self.recon_ledger = recon_ledger
        yield self


@dataclass(frozen=True)
class World:
    db: Path
    svc: FakeMemoryService
    members: Mapping[str, Sequence[str]]
    calibration: CalibrationRecord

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
    return World(db=db, svc=svc, members=members, calibration=calibration)


@pytest.fixture
def executor_ledger(tmp_path) -> World:
    return asyncio.run(_write_executor_ledger(tmp_path))


def _main(capsys, argv: Sequence[str]) -> tuple[int, str, str]:
    code = mod.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run(argv: Sequence[str], *, now: datetime = NOW, memory: FakeMemoryService | None = None) -> int:
    """The script's run() at a fixed *now*, with *memory* standing in for the live service --revert opens."""
    args = mod.build_parser().parse_args(list(argv))
    if memory is None:
        return asyncio.run(mod.run(args, now=now))
    return asyncio.run(mod.run(args, now=now, open_service=memory.open_over))


def _listing_args(world: World, *extra: str) -> list[str]:
    return ['--db', str(world.db), '--project-id', PROJECT_ID, '--since', SINCE, *extra]


def _stored_row(world: World, name: str, run_id: str = PROPOSAL_RUN) -> ReconLedgerRecord:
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
    return row


def _stored_outcome(world: World, name: str, run_id: str = PROPOSAL_RUN) -> ProposalOutcome:
    outcome = outcome_from_record(_stored_row(world, name, run_id))
    assert outcome is not None
    return outcome


def _upsert(db: Path, *rows: ReconLedgerRecord) -> None:
    async def write():
        store = ReconLedgerStore(db)
        await store.initialize()
        try:
            for row in rows:
                await store.upsert(row)
        finally:
            await store.close()

    asyncio.run(write())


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
        assert world.calibration.identity in calibrations
        assert 'state=pass' in _row_block(calibrations, world.calibration.identity)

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
        assert calibration['identity'] == world.calibration.identity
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
        assert [r['identity'] for r in payload['calibrations']['records']] == [world.calibration.identity]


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

    @pytest.mark.parametrize(('now', 'listed'), [
        (NOW + timedelta(days=7) - timedelta(minutes=1), ('EXEC', 'TAG', 'DROP', 'UNRES', 'MIXED', 'DRY')),
        (NOW + timedelta(days=7) + timedelta(minutes=45), ('DRY',)),
    ], ids=['seven-days-reach-back-to-the-first-cycle', 'not-further'])
    def test_with_no_window_the_last_seven_days_are_listed(self, executor_ledger, capsys, now, listed):
        world = executor_ledger
        assert _stored_outcome(world, 'EXEC').acted_at == NOW.isoformat()
        assert _stored_outcome(world, 'DRY', LATE_PROPOSAL_RUN).acted_at == (NOW + timedelta(hours=1)).isoformat()

        code = _run(['--db', str(world.db), '--project-id', PROJECT_ID, '--json'], now=now)

        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload['selection'] == {
            'since': (now - timedelta(days=7)).isoformat(), 'until': now.isoformat(),
        }
        assert set(_rows_by_key(payload)) == {
            world.key(name, LATE_PROPOSAL_RUN if name == 'DRY' else PROPOSAL_RUN) for name in listed
        }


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


def _historical_row(topic: str, outcome: dict[str, Any], *, state: str) -> ReconLedgerRecord:
    """A proposal row as written before the adjudicator: the proposal payload plus a 13-key outcome."""
    proposal = ConsolidationProposal(
        project_id=PROJECT_ID, run_id=PROPOSAL_RUN, topic=topic, member_ids=('m-1', 'm-2'),
        category=fakes.CATEGORY, claim=fakes.VALID_CLAIM, rationale='Two records state one rule.',
    )
    record = proposal.to_ledger_record(now=fakes.PROPOSED_AT, ttl_hours=168)
    payload = {**json.loads(record.payload_json), 'outcome': outcome}
    return dataclasses.replace(record, state=state, payload_json=json.dumps(payload))


@pytest.fixture
def historical_ledger(tmp_path) -> Path:
    """Rows written before the adjudicator fields existed (adjudicator PRD §5 A20, clause 2)."""
    db = tmp_path / 'historical' / 'reconciliation.db'
    db.parent.mkdir(parents=True)
    acted = NOW.isoformat()
    rows = [
        _historical_row('legacy-executed-topic', historical.pre_adjudicator_outcome(
            state='addressed', acted_run_id=EXEC_RUN, acted_at=acted, verdict='pass',
            canonical_minted=True, canonical_id='canon-1', tagged_ids=['m-1', 'm-2'],
        ), state='addressed'),
        _historical_row('legacy-refused-topic', historical.pre_adjudicator_outcome(
            state='refused', acted_run_id=EXEC_RUN, acted_at=acted, reason_codes=['mixed_category'],
        ), state='refused'),
    ]
    _upsert(db, *rows)
    return db


_LEGACY_KEYS = {
    f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{topic}/{PROPOSAL_RUN}'
    for topic in ('legacy-executed-topic', 'legacy-refused-topic')
}


class TestPreAdjudicatorRows:
    def _argv(self, db: Path, *extra: str) -> list[str]:
        return ['--db', str(db), '--project-id', PROJECT_ID, '--since', SINCE, *extra]

    def test_text_lists_them_with_the_adjudication_absent(self, historical_ledger, capsys):
        code, out, err = _main(capsys, self._argv(historical_ledger))

        assert code == 0
        assert 'Traceback' not in err
        for key in _LEGACY_KEYS:
            assert 'adjudication: absent' in _row_block(out, key)
        assert f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/legacy-executed-topic/{PROPOSAL_RUN}' in _section(
            out, 'execution',
        )

    def test_json_shows_the_new_fields_at_their_defaults(self, historical_ledger, capsys):
        code, out, _ = _main(capsys, self._argv(historical_ledger, '--json'))

        assert code == 0
        rows = _rows_by_key(json.loads(out))
        assert set(rows) == _LEGACY_KEYS
        assert rows[f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/legacy-executed-topic/{PROPOSAL_RUN}'][
            'section'
        ] == 'execution'
        for row in rows.values():
            outcome = row['outcome']
            assert outcome['members_key'] is None
            assert outcome['kept_ids'] == []
            assert outcome['repaired'] == {}
            assert outcome['effective_claim'] is None
            assert outcome['effective_category'] is None
            assert outcome['reused_from'] is None
            assert outcome['adjudication_reused_from'] is None
            assert outcome['adjudication'] is None

    def test_an_undecodable_row_is_listed_beside_the_others(self, historical_ledger, capsys):
        malformed = historical.pre_adjudicator_outcome(
            state='addressed', acted_run_id=EXEC_RUN, acted_at=NOW.isoformat(), canonical_minted='yes',
        )
        bad = _historical_row('legacy-malformed-topic', malformed, state='addressed')
        _upsert(historical_ledger, bad)
        bad_key = f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/legacy-malformed-topic/{PROPOSAL_RUN}'
        with pytest.raises(ValueError) as decoder:
            outcome_from_record(bad)

        code, out, err = _main(capsys, self._argv(historical_ledger))

        assert code == 0
        assert 'Traceback' not in err
        assert bad_key in _section(out, 'undecodable')
        assert str(decoder.value) in _row_block(out, bad_key)
        for key in _LEGACY_KEYS:
            assert key in out

        code, out, _ = _main(capsys, self._argv(historical_ledger, '--json'))
        rows = _rows_by_key(json.loads(out))
        assert code == 0
        assert set(rows) == {*_LEGACY_KEYS, bad_key}
        assert rows[bad_key]['section'] == 'undecodable'
        assert rows[bad_key]['decode_error'] == str(decoder.value)
        assert rows[bad_key]['payload_json'] == bad.payload_json


class TestUndecodableCalibration:
    BAD_IDENTITY = 'malformed-calibration-identity'

    def _write_bad(self, world: World) -> ReconLedgerRecord:
        good = world.calibration.to_ledger_record(now=NOW)
        bad = dataclasses.replace(good, flag_type=self.BAD_IDENTITY, payload_json=json.dumps({'attempt': 1}))
        _upsert(world.db, bad)
        return bad

    def test_text_lists_it_beside_the_decodable_one(self, executor_ledger, capsys):
        world = executor_ledger
        bad = self._write_bad(world)
        with pytest.raises(ValueError) as decoder:
            CalibrationRecord.from_ledger_record(bad)

        code, out, err = _main(capsys, _listing_args(world))

        assert code == 0
        assert 'Traceback' not in err
        calibrations = out[out.index('== calibrations'):]
        assert calibrations.startswith('== calibrations (2) ==')
        assert 'state=pass' in _row_block(calibrations, world.calibration.identity)
        assert str(decoder.value) in _row_block(calibrations, self.BAD_IDENTITY)

    def test_json_carries_the_reason_and_the_raw_payload(self, executor_ledger, capsys):
        world = executor_ledger
        bad = self._write_bad(world)
        with pytest.raises(ValueError) as decoder:
            CalibrationRecord.from_ledger_record(bad)

        code, out, _ = _main(capsys, _listing_args(world, '--json'))

        assert code == 0
        records = {record['identity']: record for record in json.loads(out)['calibrations']['records']}
        assert set(records) == {world.calibration.identity, self.BAD_IDENTITY}
        assert records[world.calibration.identity]['decode_error'] is None
        assert records[world.calibration.identity]['state'] == 'pass'
        assert records[self.BAD_IDENTITY]['decode_error'] == str(decoder.value)
        assert records[self.BAD_IDENTITY]['payload_json'] == bad.payload_json


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def linked_worktree(tmp_path) -> tuple[Path, Path]:
    """A temp main repository and a linked worktree of it, returned as (main, worktree)."""
    main = tmp_path / 'main-repo'
    main.mkdir()
    _git(main, 'init', '-q', '-b', 'main')
    for key, value in (('user.name', 'Test'), ('user.email', 'test@example.invalid'), ('commit.gpgsign', 'false')):
        _git(main, 'config', key, value)
    _git(main, 'commit', '-q', '--allow-empty', '-m', 'root')
    worktree = main / '.worktrees' / 'task-1'
    _git(main, 'worktree', 'add', '-q', '-b', 'task-1', str(worktree))
    return main, worktree


class TestLedgerResolution:
    def test_a_worktree_project_root_reads_the_main_checkouts_ledger(self, linked_worktree, capsys):
        main, worktree = linked_worktree
        db = reconciliation_ledger_db(main)
        db.parent.mkdir(parents=True)

        async def write():
            store = ReconLedgerStore(db)
            await store.initialize()
            try:
                await fakes.propose(store, topic='resolved-from-main', member_ids=['m-1', 'm-2'], run_id='run-9')
            finally:
                await store.close()

        asyncio.run(write())
        inside = worktree / 'some' / 'subdir'
        inside.mkdir(parents=True)

        code, out, _ = _main(capsys, [
            '--project-root', str(inside), '--project-id', PROJECT_ID, '--since', SINCE, '--json',
        ])

        assert code == 0
        assert set(_rows_by_key(json.loads(out))) == {
            f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/resolved-from-main/run-9',
        }
        assert not (worktree / 'data').exists()

    def test_db_and_project_root_are_mutually_exclusive(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            mod.main(['--db', str(tmp_path / 'x.db'), '--project-root', str(tmp_path)])
        assert exc.value.code == 2
        assert capsys.readouterr().out == ''


def _revert(world: World, *extra: str) -> int:
    return _run(['--db', str(world.db), '--project-id', PROJECT_ID, *extra], memory=world.svc)


def _ledger_rows(db: Path) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute('SELECT * FROM recon_ledger ORDER BY record_kind, flag_type, run_id').fetchall()


class TestRevert:
    def test_an_execution_is_undone_and_the_row_moves_to_reverted(self, executor_ledger, capsys):
        world = executor_ledger
        execution = _stored_outcome(world, 'EXEC')
        assert execution.canonical_id in world.svc.records

        code = _revert(world, '--revert', world.key('EXEC'))

        assert code == 0
        assert execution.canonical_id not in world.svc.records
        assert execution.tagged_ids
        for member in execution.tagged_ids:
            metadata = world.svc.metadata_of(member)
            assert 'topic' not in metadata
            assert 'x_auto_consolidated_run' not in metadata
        row = _stored_row(world, 'EXEC')
        assert row.state == 'reverted'
        retention = timedelta(days=world.svc.config.consolidation_auto.outcome_retention_days)
        assert row.expires_at == (datetime.fromisoformat(execution.acted_at) + retention).isoformat()
        capsys.readouterr()
        _, out, _ = _main(capsys, _listing_args(world))
        assert world.key('EXEC') in _section(out, 'reverted')

    def test_a_second_revert_writes_nothing(self, executor_ledger, capsys):
        world = executor_ledger
        assert _revert(world, '--revert', world.key('EXEC')) == 0
        writes, rows = world.svc.write_awaits(), _ledger_rows(world.db)

        assert _revert(world, '--revert', world.key('EXEC')) == 4

        assert world.svc.write_awaits() == writes
        assert _ledger_rows(world.db) == rows

    @pytest.mark.parametrize('key', [
        f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{TOPICS["DROP"]}/{PROPOSAL_RUN}',
        f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/no-such-topic/{PROPOSAL_RUN}',
        f'cycle_summary/{TOPICS["EXEC"]}/{PROPOSAL_RUN}',
        f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{TOPICS["EXEC"]}',
        f'{RECORD_KIND_CONSOLIDATION_PROPOSAL}/{TOPICS["EXEC"]}/{PROPOSAL_RUN}/extra',
    ], ids=['not-an-execution', 'unknown', 'wrong-kind', 'too-few-parts', 'too-many-parts'])
    def test_a_key_naming_no_execution_writes_nothing(self, executor_ledger, capsys, key):
        world = executor_ledger
        records, rows = {k: dict(v) for k, v in world.svc.records.items()}, _ledger_rows(world.db)
        writes = world.svc.write_awaits()

        assert _revert(world, '--revert', key) == 4

        assert world.svc.records == records
        assert world.svc.write_awaits() == writes
        assert _ledger_rows(world.db) == rows
        assert capsys.readouterr().err

    def test_a_refused_store_mutation_writes_nothing(self, executor_ledger, capsys, tmp_path, monkeypatch):
        world = executor_ledger
        monkeypatch.setenv('MEM0_DIR', str(tmp_path / 'no-such-mem0-dir'))
        rows, writes = _ledger_rows(world.db), world.svc.write_awaits()

        assert _revert(world, '--revert', world.key('EXEC')) == 4

        assert "Refusing to begin 'report_auto_consolidations --revert'" in capsys.readouterr().err
        assert world.svc.write_awaits() == writes
        assert _ledger_rows(world.db) == rows

    def test_a_failed_step_exits_4_and_leaves_the_row_unmoved(self, executor_ledger, capsys):
        world = executor_ledger
        execution = _stored_outcome(world, 'EXEC')
        assert execution.canonical_id is not None
        world.svc.delete_errors[execution.canonical_id] = RuntimeError('mem0 delete unavailable')
        row = _stored_row(world, 'EXEC')

        assert _revert(world, '--revert', world.key('EXEC')) == 4

        captured = capsys.readouterr()
        assert f'NOT fully reverted: {world.key("EXEC")}' in captured.out
        assert f'untagged: {", ".join(execution.tagged_ids)}' in captured.out
        (failed,) = [line for line in captured.out.splitlines() if line.strip().startswith('failed:')]
        assert execution.canonical_id in failed
        assert 'mem0 delete unavailable' in failed
        assert world.key('EXEC') in captured.err
        assert execution.canonical_id in world.svc.records
        assert _stored_row(world, 'EXEC') == row

    def test_a_missing_ledger_exits_3_and_is_not_created(self, executor_ledger, tmp_path, capsys):
        world = executor_ledger
        missing = tmp_path / 'nowhere' / 'reconciliation.db'
        writes = world.svc.write_awaits()

        code = _run(
            ['--db', str(missing), '--project-id', PROJECT_ID, '--revert', world.key('EXEC')], memory=world.svc,
        )

        assert code == 3
        assert str(missing) in capsys.readouterr().err
        assert not missing.exists()
        assert not missing.parent.exists()
        assert world.svc.write_awaits() == writes

    def test_a_file_without_the_ledger_table_exits_3_and_gains_none(self, executor_ledger, tmp_path, capsys):
        world = executor_ledger
        other = tmp_path / 'other.db'
        with closing(sqlite3.connect(other)) as conn:
            conn.execute('CREATE TABLE something_else (x)')
            conn.commit()
        writes = world.svc.write_awaits()

        code = _run(
            ['--db', str(other), '--project-id', PROJECT_ID, '--revert', world.key('EXEC')], memory=world.svc,
        )

        assert code == 3
        assert 'recon_ledger' in capsys.readouterr().err
        with closing(sqlite3.connect(other)) as conn:
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {'something_else'}
        assert world.svc.write_awaits() == writes

    def test_json_prints_the_revert_result(self, executor_ledger, capsys):
        world = executor_ledger
        execution = _stored_outcome(world, 'EXEC')

        assert _revert(world, '--revert', world.key('EXEC'), '--json') == 0

        result = json.loads(capsys.readouterr().out)
        assert result['ledger_key'] == world.key('EXEC')
        assert result['canonical_deleted'] == execution.canonical_id
        assert sorted(result['untagged']) == sorted(execution.tagged_ids)
        assert result['failures'] == []
        assert result['reverted'] is True

    @pytest.mark.parametrize('selector', [('--since', SINCE), ('--until', SINCE), ('--run-id', PROPOSAL_RUN)])
    def test_revert_is_refused_beside_a_listing_selector(self, executor_ledger, capsys, selector):
        world = executor_ledger
        rows, writes = _ledger_rows(world.db), world.svc.write_awaits()

        assert _revert(world, '--revert', world.key('EXEC'), *selector) == 2

        assert world.svc.write_awaits() == writes
        assert _ledger_rows(world.db) == rows
        assert capsys.readouterr().out == ''
