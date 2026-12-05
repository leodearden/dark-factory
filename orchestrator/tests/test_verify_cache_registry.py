"""The verify-cache registry: recorded greens, consumptions and the policy row (task 5652)."""

from __future__ import annotations

import dataclasses
import re
import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from orchestrator.verify_cache import keys, registry
from orchestrator.verify_evidence import UnitTier

_NOW = datetime(2026, 11, 10, 12, 0, tzinfo=UTC)


def _key(unit_id: str = 'module:alpha:test', tier: UnitTier = UnitTier.MODULE, tree: str = 'a') -> keys.UnitKey:
    return keys.UnitKey.of(unit_id, tier, 'spec-1', (('spec', 'spec-1'), ('tree:alpha', tree * 40)))


def _registry(path: Path) -> registry.Registry:
    return registry.Registry(path, clock=lambda: _NOW)


def _ticking_registry(path: Path) -> registry.Registry:
    """A registry whose every write is a minute after the last, so recency is ordered."""
    ticks = iter(range(10_000))
    return registry.Registry(path, clock=lambda: _NOW + timedelta(minutes=next(ticks)))


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / 'verify_cache.db'


@pytest.fixture
def store(db_path: Path) -> registry.Registry:
    return _registry(db_path)


class TestEntries:
    @pytest.mark.asyncio
    async def test_a_recorded_green_round_trips(self, store):
        key = _key()

        entry = await store.record_green(key, evidence_event_id=7, run_id='r1', sha='abc')
        view = await store.view([key, _key(tree='b')])

        assert (entry.unit_id, entry.key, entry.tier, entry.spec_hash, entry.inputs) == (
            key.unit_id, key.key, key.tier, key.spec_hash, key.inputs,
        )
        assert (entry.evidence_event_id, entry.run_id, entry.sha, entry.recorded_at) == (7, 'r1', 'abc', _NOW)
        assert view.entries == {(key.unit_id, key.key): entry}

    @pytest.mark.asyncio
    async def test_recording_the_same_unit_and_key_refreshes_one_entry(self, store):
        first = await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')

        second = await store.record_green(_key(), evidence_event_id=9, run_id='r2', sha='def')

        assert second.entry_id == first.entry_id
        assert (second.evidence_event_id, second.run_id, second.sha) == (9, 'r2', 'def')
        assert (await store.summary()).entries_by_tier[UnitTier.MODULE] == 1

    @pytest.mark.asyncio
    async def test_the_same_unit_under_another_key_is_another_entry(self, store):
        first = await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='r1', sha='abc')

        second = await store.record_green(_key(tree='b'), evidence_event_id=8, run_id='r1', sha='abc')

        assert second.entry_id != first.entry_id
        assert (await store.summary()).entries_by_tier[UnitTier.MODULE] == 2

    @pytest.mark.asyncio
    async def test_evicting_a_key_removes_its_entries_idempotently(self, store):
        key = _key()
        await store.record_green(key, evidence_event_id=7, run_id='r1', sha='abc')

        assert await store.evict_key(key.key, 'audit leak') == 1
        assert await store.evict_key(key.key, 'audit leak') == 0
        assert await store.evict_key('f' * 64, 'unknown') == 0
        assert (await store.view([key])).entries == {}

    @pytest.mark.asyncio
    async def test_an_evicted_entrys_id_is_never_reused(self, store):
        evicted = await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='r1', sha='abc')
        await store.evict_key(evicted.key, 'audit leak')

        recorded = await store.record_green(_key(tree='b'), evidence_event_id=8, run_id='r2', sha='def')

        assert recorded.entry_id != evicted.entry_id


def _test_key(n: int) -> keys.UnitKey:
    return _key(f'test:alpha/tests/test_a.py::test_t{n}', UnitTier.TEST)


class TestBatchedGreens:
    @pytest.mark.asyncio
    async def test_a_batch_records_one_entry_per_key_in_input_order(self, store):
        batch = [_test_key(n) for n in range(300)]

        recorded = await store.record_greens(batch, evidence_event_id=7, run_id='r1', sha='abc')
        view = await store.view(batch)

        assert [(entry.unit_id, entry.key) for entry in recorded] == [(key.unit_id, key.key) for key in batch]
        assert {(entry.evidence_event_id, entry.run_id, entry.sha) for entry in recorded} == {(7, 'r1', 'abc')}
        assert view.entries == {(entry.unit_id, entry.key): entry for entry in recorded}

    @pytest.mark.asyncio
    async def test_a_batch_is_stamped_with_one_recorded_at(self, db_path):
        store = _ticking_registry(db_path)

        first = await store.record_greens(
            [_test_key(n) for n in range(3)], evidence_event_id=7, run_id='r1', sha='abc',
        )
        second = await store.record_greens(
            [_test_key(n) for n in range(3, 6)], evidence_event_id=8, run_id='r2', sha='def',
        )

        assert {entry.recorded_at for entry in first} == {_NOW}
        assert {entry.recorded_at for entry in second} == {_NOW + timedelta(minutes=1)}

    @pytest.mark.asyncio
    async def test_a_batch_is_one_transaction(self, store, db_path):
        batch = [_test_key(n) for n in range(1, 4)]
        await store.policy_state()
        _write_raw(
            db_path,
            f"CREATE TRIGGER refuse_t3 BEFORE INSERT ON entries WHEN NEW.unit_id = '{batch[2].unit_id}' "
            "BEGIN SELECT RAISE(ABORT, 'refused'); END",
            (),
        )

        with pytest.raises(registry.RegistryError, match='refused'):
            await store.record_greens(batch, evidence_event_id=7, run_id='r1', sha='abc')

        assert (await store.view(batch[:2])).entries == {}

    @pytest.mark.asyncio
    async def test_an_empty_batch_records_nothing_and_opens_no_store(self, store, db_path):
        assert await store.record_greens([], evidence_event_id=7, run_id='r1', sha='abc') == ()
        assert not db_path.exists()


class TestCandidates:
    @pytest.mark.asyncio
    async def test_each_asked_unit_yields_its_most_recent_greens_first(self, db_path):
        store = _ticking_registry(db_path)
        alpha = [
            await store.record_green(_key(tree=t), evidence_event_id=n, run_id='r1', sha='abc')
            for n, t in enumerate('abc', start=1)
        ]
        beta = await store.record_green(
            _key('module:beta:test', tree='a'), evidence_event_id=9, run_id='r1', sha='abc',
        )

        candidates = await store.candidates(['module:alpha:test', 'module:beta:test'], per_unit=2)

        assert candidates == (alpha[2].candidate, alpha[1].candidate, beta.candidate)
        assert candidates[0] == registry.Candidate(
            unit_id='module:alpha:test', key=alpha[2].key, entry_id=alpha[2].entry_id, evidence_event_id=3,
        )

    @pytest.mark.asyncio
    async def test_unasked_and_unrecorded_units_contribute_nothing(self, db_path):
        store = _ticking_registry(db_path)
        await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')
        await store.record_green(_key('module:beta:test'), evidence_event_id=8, run_id='r1', sha='abc')

        candidates = await store.candidates(['module:beta:test', 'module:gamma:test'], per_unit=16)

        assert [candidate.unit_id for candidate in candidates] == ['module:beta:test']

    @pytest.mark.asyncio
    async def test_no_unit_ids_reads_nothing(self, db_path):
        db_path.write_bytes(b'not a sqlite database, just bytes' * 64)

        assert await _registry(db_path).candidates([], per_unit=16) == ()

    @pytest.mark.asyncio
    async def test_greens_from_any_host_are_eligible(self, db_path):
        store = _ticking_registry(db_path)
        local = await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='local-run', sha='abc')
        remote = await store.record_green(_key(tree='b'), evidence_event_id=8, run_id='laptop-run', sha='def')

        candidates = await store.candidates(['module:alpha:test'], per_unit=16)

        assert set(candidates) == {local.candidate, remote.candidate}


class TestViewOf:
    @pytest.mark.asyncio
    async def test_it_holds_the_live_entry_of_each_present_pair(self, store):
        present = await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='r1', sha='abc')
        absent = _key(tree='b')

        view = await store.view_of([(present.unit_id, present.key), (absent.unit_id, absent.key)])

        assert view.entries == {(present.unit_id, present.key): present}

    @pytest.mark.asyncio
    async def test_view_is_view_of_over_the_keys_pairs(self, store):
        await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='r1', sha='abc')
        wanted = [_key(tree='a'), _key(tree='b')]

        assert await store.view(wanted) == await store.view_of([(key.unit_id, key.key) for key in wanted])


class TestKillSwitch:
    @pytest.mark.parametrize('disabled_until', [None, _NOW + timedelta(days=14)])
    def test_a_policy_states_kill_switch_carries_its_window(self, disabled_until):
        state = registry.PolicyState(
            disabled_until=disabled_until, reason='2 leaks' if disabled_until else None,
            streak=2, leaks=('l1', 'l2'),
        )

        switch = state.kill_switch

        assert switch == registry.KillSwitch(disabled_until=state.disabled_until, reason=state.reason)
        for now in (_NOW, _NOW + timedelta(days=15)):
            assert switch.is_disabled(now) is state.is_disabled(now)

    def test_a_disable_without_a_reason_is_rejected_naming_the_field(self):
        with pytest.raises(ValueError, match='disabled_until'):
            registry.KillSwitch(disabled_until=_NOW, reason=None)

    def test_a_naive_window_is_rejected(self):
        with pytest.raises(ValueError, match='2026-11-10'):
            registry.KillSwitch(disabled_until=datetime(2026, 11, 10), reason='2 leaks')


class TestPrune:
    @pytest.mark.asyncio
    async def test_prune_drops_only_greens_and_consumptions_older_than_their_cutoffs(self, db_path):
        clock = [_NOW - timedelta(days=30)]
        store = registry.Registry(db_path, clock=lambda: clock[0])
        old = await store.record_green(_key(tree='a'), evidence_event_id=7, run_id='r1', sha='abc')
        await store.consume('land-old', [old])
        clock[0] = _NOW
        fresh = await store.record_green(_key(tree='b'), evidence_event_id=8, run_id='r2', sha='def')
        await store.consume('land-fresh', [fresh])

        pruned = await store.prune(
            entries_recorded_before=_NOW - timedelta(days=7), consumed_before=_NOW - timedelta(days=7),
        )

        assert pruned == registry.Pruned(entries=1, consumed=1)
        assert (await store.view([_key(tree='a'), _key(tree='b')])).entries == {(fresh.unit_id, fresh.key): fresh}
        assert await store.consumed_for('land-old') == ()
        assert await store.consumed_for('land-fresh') == (fresh,)

    @pytest.mark.asyncio
    async def test_prune_compares_instants_not_offsets(self, store):
        await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')
        an_hour_later_elsewhere = (_NOW + timedelta(hours=1)).astimezone(timezone(timedelta(hours=-5)))

        pruned = await store.prune(
            entries_recorded_before=an_hour_later_elsewhere, consumed_before=an_hour_later_elsewhere,
        )

        assert pruned.entries == 1

    @pytest.mark.asyncio
    async def test_prune_needs_timezone_aware_cutoffs(self, store):
        with pytest.raises(ValueError, match='entries_recorded_before'):
            await store.prune(entries_recorded_before=datetime(2026, 11, 10), consumed_before=_NOW)


class TestConsumption:
    @pytest.mark.asyncio
    async def test_a_landing_records_the_entries_it_consumed_once(self, store):
        entry = await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')

        await store.consume('land1', [entry])
        await store.consume('land1', [entry])

        assert await store.consumed_for('land1') == (entry,)
        assert await store.consumed_for('land2') == ()

    @pytest.mark.asyncio
    async def test_a_consumption_survives_the_eviction_of_its_entry(self, store):
        entry = await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')
        await store.consume('land1', [entry])

        await store.evict_key(entry.key, 'audit leak')

        assert await store.consumed_for('land1') == (entry,)


class TestPolicyState:
    @pytest.mark.asyncio
    async def test_a_fresh_registry_is_enabled(self, store):
        state = await store.policy_state()

        assert (state.disabled_until, state.streak, state.leaks) == (None, 0, ())
        assert not state.is_disabled(_NOW)

    @pytest.mark.asyncio
    async def test_a_written_state_round_trips(self, store):
        state = registry.PolicyState(
            disabled_until=_NOW + timedelta(days=14), reason='2 leaks', streak=2, leaks=('l1', 'l2'),
        )

        await store.write_policy_state(state)

        assert await store.policy_state() == state

    def test_a_disable_is_in_force_until_its_end(self):
        state = registry.PolicyState(
            disabled_until=_NOW + timedelta(days=14), reason='2 leaks', streak=2, leaks=('l1', 'l2'),
        )

        assert state.is_disabled(_NOW)
        assert not state.is_disabled(_NOW + timedelta(days=15))

    @pytest.mark.parametrize(('fields', 'named'), [
        ({'disabled_until': _NOW, 'reason': '', 'leaks': ('l1', 'l2')}, 'reason'),
        ({'disabled_until': _NOW, 'reason': 'x', 'leaks': ('l1',)}, "'l1'"),
        ({'disabled_until': None, 'reason': None, 'streak': -1}, '-1'),
        ({'disabled_until': datetime(2026, 11, 10), 'reason': 'x', 'leaks': ('l1', 'l2')}, '2026-11-10'),
    ])
    def test_a_state_outside_i5_is_rejected_naming_the_value(self, fields, named):
        with pytest.raises(ValueError, match=named):
            registry.PolicyState(**fields)


class TestStoreFile:
    def test_the_registry_lives_in_the_orchestrator_data_dir(self, tmp_path):
        assert registry.registry_db_path(tmp_path) == tmp_path / 'data' / 'orchestrator' / 'verify_cache.db'

    @pytest.mark.asyncio
    async def test_a_missing_store_is_a_cold_start(self, tmp_path):
        path = tmp_path / 'absent' / 'dir' / 'verify_cache.db'

        view = await _registry(path).view([_key()])

        assert view.entries == {}
        assert path.exists()

    @pytest.mark.asyncio
    async def test_a_summary_of_a_missing_store_creates_nothing(self, db_path):
        summary = await _registry(db_path).summary()

        assert summary.exists is False
        assert summary.entries_by_tier == dict.fromkeys(UnitTier, 0)
        assert summary.consumed == 0
        assert not db_path.exists()

    @pytest.mark.asyncio
    async def test_a_summary_counts_entries_per_tier(self, store):
        await store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc')
        tree_key = keys.UnitKey.of('tree', UnitTier.TREE, 'plan-1', (('spec', 'plan-1'), ('tree', 't' * 40)))
        await store.record_green(tree_key, evidence_event_id=8, run_id='r1', sha='abc')

        summary = await store.summary()

        assert summary.exists is True
        assert summary.entries_by_tier == {UnitTier.TREE: 1, UnitTier.MODULE: 1, UnitTier.TEST: 0}

    @pytest.mark.asyncio
    @pytest.mark.parametrize('operation', ['view', 'record_green', 'record_greens', 'summary', 'candidates'])
    @pytest.mark.parametrize('damage', ['garbage', 'directory'])
    async def test_a_damaged_store_is_a_registry_error_naming_it(self, db_path, operation, damage):
        if damage == 'garbage':
            db_path.write_bytes(b'not a sqlite database, just bytes' * 64)
        else:
            db_path.mkdir()
        store = _registry(db_path)
        calls = {
            'view': lambda: store.view([_key()]),
            'record_green': lambda: store.record_green(_key(), evidence_event_id=7, run_id='r1', sha='abc'),
            'record_greens': lambda: store.record_greens([_key()], evidence_event_id=7, run_id='r1', sha='abc'),
            'summary': store.summary,
            'candidates': lambda: store.candidates(['module:alpha:test'], per_unit=16),
        }

        with pytest.raises(registry.RegistryError, match=re.escape(str(db_path))):
            await calls[operation]()


def _write_raw(db_path: Path, sql: str, params: tuple) -> None:
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


class TestCorruptRows:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('operation', ['policy_state', 'summary'])
    @pytest.mark.parametrize(('streak', 'leaks', 'named'), [
        (-1, '[]', 'policy_state.streak must be >= 0, got -1'),
        (0, '5', 'int'),
        ('x', '[]', 'str'),
    ])
    async def test_a_policy_row_breaking_its_invariants_is_a_registry_error_naming_why(
        self, store, db_path, operation, streak, leaks, named,
    ):
        await store.policy_state()
        _write_raw(
            db_path, 'INSERT INTO policy_state (id, streak, leaks) VALUES (1, ?, ?)', (streak, leaks),
        )

        with pytest.raises(registry.RegistryError, match=named):
            await getattr(store, operation)()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('column', 'value', 'named'), [
        ('spec_hash', 'other', "spec_hash 'other'"),
        ('inputs', '5', 'int'),
        ('tier', 'galaxy', 'galaxy'),
    ])
    async def test_an_entry_row_breaking_its_invariants_is_a_registry_error_naming_why(
        self, store, db_path, column, value, named,
    ):
        key = _key()
        await store.record_green(key, evidence_event_id=7, run_id='r1', sha='abc')
        _write_raw(db_path, f'UPDATE entries SET {column} = ?', (value,))

        with pytest.raises(registry.RegistryError, match=named):
            await store.view([key])


def _recording(
    module: str = 'alpha', name: str = 'test_a', *, reads: tuple[str, ...] = ('alpha/src/a.py',),
    import_time: tuple[str, ...] = (), recorded_at: datetime = _NOW,
) -> registry.TestRecording:
    test_file = f'{module}/tests/test_{module}.py'
    return registry.TestRecording(
        module=module,
        nodeid=f'{test_file}::{name}',
        inputs=keys.RecordedInputs(
            test_file=(test_file, 'f' * 40),
            conftest_chain=(('conftest.py', 'c' * 40), (f'{module}/tests/conftest.py', 'd' * 40)),
            reads=reads,
            import_time=import_time,
        ),
        interpreter='/usr/bin/python3.13',
        uv_lock_blob='l' * 40,
        sha='s' * 40,
        recorded_at=recorded_at,
    )


class TestTestRecordings:
    @pytest.mark.asyncio
    async def test_a_replaced_module_set_round_trips(self, store):
        first, second = _recording(name='test_a'), _recording(name='test_b', reads=())

        written = await store.replace_module_recordings('alpha', [first, second])
        read = await store.test_recordings('alpha')

        assert written == 2
        assert read == {first.nodeid: first, second.nodeid: second}

    @pytest.mark.asyncio
    async def test_a_second_replace_leaves_only_its_rows_and_other_modules_alone(self, store):
        await store.replace_module_recordings('alpha', [_recording(name='test_a'), _recording(name='test_b')])
        beta = _recording('beta')
        await store.replace_module_recordings('beta', [beta])
        refreshed = _recording(name='test_a', reads=('alpha/src/a.py', 'alpha/src/b.py'))

        await store.replace_module_recordings('alpha', [refreshed])

        assert await store.test_recordings('alpha') == {refreshed.nodeid: refreshed}
        assert await store.test_recordings('beta') == {beta.nodeid: beta}

    @pytest.mark.asyncio
    async def test_a_recordings_import_time_round_trips(self, store):
        recorded = _recording(import_time=('pkg/a.py', 'pkg/b.py'))

        await store.replace_module_recordings('alpha', [recorded])
        read = await store.test_recordings('alpha')

        assert read[recorded.nodeid].inputs.import_time == ('pkg/a.py', 'pkg/b.py')

    @pytest.mark.asyncio
    async def test_recordings_sharing_an_import_set_and_one_with_another_all_round_trip(self, store):
        shared = ('pkg/a.py', 'pkg/b.py')
        rows = [
            _recording(name='test_a', import_time=shared),
            _recording(name='test_b', import_time=shared),
            _recording(name='test_c', import_time=('pkg/c.py',)),
        ]

        await store.replace_module_recordings('alpha', rows)

        assert await store.test_recordings('alpha') == {row.nodeid: row for row in rows}

    @pytest.mark.asyncio
    async def test_a_second_replace_with_a_new_import_set_returns_only_the_new_set(self, store):
        await store.replace_module_recordings('alpha', [_recording(import_time=('pkg/old.py',))])
        refreshed = _recording(import_time=('pkg/new.py',))

        await store.replace_module_recordings('alpha', [refreshed])

        assert await store.test_recordings('alpha') == {refreshed.nodeid: refreshed}

    @pytest.mark.asyncio
    async def test_recordings_can_be_read_for_named_nodeids_only(self, store):
        first, second = _recording(name='test_a'), _recording(name='test_b')
        await store.replace_module_recordings('alpha', [first, second])

        read = await store.test_recordings('alpha', nodeids=[second.nodeid, 'alpha/tests/test_alpha.py::gone'])

        assert read == {second.nodeid: second}

    @pytest.mark.asyncio
    async def test_a_replace_refuses_a_recording_of_another_module(self, store):
        with pytest.raises(ValueError, match="'beta'"):
            await store.replace_module_recordings('alpha', [_recording('beta')])

    @pytest.mark.asyncio
    async def test_a_summary_counts_recordings_per_module(self, store):
        await store.replace_module_recordings('alpha', [_recording()])
        await store.replace_module_recordings('beta', [_recording('beta')])

        summary = await store.summary()

        assert summary.recordings_by_module == {'alpha': 1, 'beta': 1}

    @pytest.mark.asyncio
    async def test_a_summary_of_a_missing_store_has_no_recordings_and_creates_nothing(self, db_path):
        summary = await _registry(db_path).summary()

        assert summary.recordings_by_module == {}
        assert not db_path.exists()

    @pytest.mark.asyncio
    async def test_a_summary_of_a_store_older_than_the_table_has_no_recordings_and_adds_none(self, db_path):
        _write_raw(db_path, 'CREATE TABLE entries (entry_id INTEGER PRIMARY KEY, tier TEXT)', ())

        summary = await _registry(db_path).summary()

        assert summary.recordings_by_module == {}
        conn = sqlite3.connect(db_path)
        try:
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            conn.close()
        assert 'recordings' not in tables

    @pytest.mark.parametrize(('changed', 'named'), [
        ({'recorded_at': datetime(2026, 11, 10, 12, 0)}, 'recorded_at'),
        ({'module': ''}, 'module'),
        ({'nodeid': 'alpha/tests/test_alpha.py'}, 'nodeid'),
    ])
    def test_a_recording_breaking_its_invariants_is_refused_naming_the_field(self, changed, named):
        with pytest.raises(ValueError, match=named):
            dataclasses.replace(_recording(), **changed)

    def test_a_recording_is_the_test_unit_of_its_nodeid(self):
        recording = _recording()

        assert recording.unit_id == f'test:{recording.nodeid}'

    @pytest.mark.asyncio
    async def test_a_large_module_set_is_written_in_one_call_with_one_recorded_at(self, db_path):
        store = _ticking_registry(db_path)
        recordings = [_recording(name=f'test_{n:03d}') for n in range(200)]

        await store.replace_module_recordings('alpha', recordings)
        read = await store.test_recordings('alpha')

        assert len(read) == 200
        assert {recording.recorded_at for recording in read.values()} == {_NOW}
