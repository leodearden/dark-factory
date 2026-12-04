"""scripts/remap_declared_files_after_move.py end to end: a real git landing, the real task store."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from git_move_fixture import GitMoveRepo
from real_task_store import FixtureStore
from remap_declared_files_after_move import RunMode, ledger_path, remap_landings
from shared.project_layout import scheduler_state_json
from shared.scheduler_state import SchedulerStateSnapshot
from shared.task_text_fingerprint import task_text_fingerprint
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)


def _defs(*names: str) -> str:
    return ''.join(f'def {name}():\n    return {name!r}\n\n\n' for name in names)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[FixtureStore]:
    fixture = FixtureStore(tmp_path)
    try:
        yield fixture
    finally:
        fixture.close()


def publish_lock_state(root: str, *holders: int) -> None:
    snapshot = SchedulerStateSnapshot(
        held_by_task={str(task_id): ('scripts',) for task_id in holders},
        snapshot_at=datetime.now(UTC),
    )
    path = scheduler_state_json(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot.to_json()), encoding='utf-8')


def get_task(store: FixtureStore, task_id: int) -> Mapping[str, Any]:
    return store.call_tool('get_task', {'id': str(task_id), 'project_root': store.root})


def files_of(store: FixtureStore, task_id: int) -> list[str]:
    return get_task(store, task_id)['metadata']['files']


def ledger(root: str) -> list[dict[str, Any]]:
    path = ledger_path(root)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def of_kind(records: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [record for record in records if record['kind'] == kind]


def moved(old: str, symbol: str, new: str) -> dict[str, str]:
    return {'old_path': old, 'symbol': symbol, 'new_path': new}


@dataclass(frozen=True)
class MoveLanding:
    repo: GitMoveRepo
    sha: str


@pytest.fixture
def f_and_g_moved(store: FixtureStore) -> MoveLanding:
    repo = GitMoveRepo(store.root)
    repo.write('a.py', _defs('f', 'g', 'h'))
    repo.write('z.py', _defs('zed'))
    repo.commit('one')
    repo.write('a.py', _defs('h'))
    repo.write('b.py', _defs('f', 'g'))
    return MoveLanding(repo, repo.commit('move f and g to b.py'))


@dataclass(frozen=True)
class Seeded:
    t1: int
    t2: int
    t3: int
    t4: int
    t5: int
    t6: int


T1_DESCRIPTION = 'Change `a.py::f` to stream.'
T1_DETAILS = 'Keep the signature.'


@pytest.fixture
def seeded(store: FixtureStore) -> Seeded:
    def declarer(description: str, *, status: str = 'pending', **metadata: Any) -> int:
        return store.seed(description=description, status=status, metadata={'files': ['a.py'], **metadata})

    seeded = Seeded(
        t1=store.seed(
            title='Stream f', description=T1_DESCRIPTION, details=T1_DETAILS,
            metadata={
                'files': ['a.py'],
                'plan_text_fp': task_text_fingerprint(T1_DESCRIPTION, T1_DETAILS),
                'x_unrelated': 'kept',
            },
        ),
        t2=declarer('Change `a.py::f` and `a.py::h`.'),
        t3=declarer('Tidy `z.py::zed`.'),
        t4=declarer('Change `a.py::f`.', status='done'),
        t5=declarer('Change `a.py::g`.'),
        t6=declarer('Change `a.py::f`.', status='in-progress'),
    )
    publish_lock_state(store.root, seeded.t5)
    return seeded


def test_one_run_remaps_the_open_declarers_and_records_every_outcome(store, f_and_g_moved, seeded):
    t1_before = get_task(store, seeded.t1)

    remap_landings(store.root, [f_and_g_moved.sha], store.call_tool, mode=RunMode.RANGE)

    assert files_of(store, seeded.t1) == ['b.py']
    assert files_of(store, seeded.t2) == ['a.py', 'b.py']
    for untouched in (seeded.t3, seeded.t4, seeded.t5, seeded.t6):
        assert files_of(store, untouched) == ['a.py']

    t1_after = get_task(store, seeded.t1)
    assert t1_after['task_text_fp'] == t1_before['task_text_fp'] == t1_after['metadata']['plan_text_fp']
    assert {key: t1_after[key] for key in ('title', 'description', 'details')} == {
        key: t1_before[key] for key in ('title', 'description', 'details')
    }
    assert t1_after['metadata']['x_unrelated'] == 'kept'

    records = ledger(store.root)
    remapped = {record['task_id']: record for record in of_kind(records, 'remapped')}
    assert set(remapped) == {str(seeded.t1), str(seeded.t2)}
    assert remapped[str(seeded.t1)]['old_files'] == ['a.py']
    assert remapped[str(seeded.t1)]['new_files'] == ['b.py']
    assert remapped[str(seeded.t1)]['moved'] == [moved('a.py', 'f', 'b.py')]
    assert remapped[str(seeded.t2)]['new_files'] == ['a.py', 'b.py']
    assert {record['mode'] for record in records} == {'range'}

    skipped = {record['task_id']: record['reason'] for record in of_kind(records, 'skipped')}
    assert skipped == {str(seeded.t5): 'holds_locks', str(seeded.t6): 'running'}

    [processed] = of_kind(records, 'landing_processed')
    assert processed['landing'] == f_and_g_moved.sha
    assert processed['moved'] == [moved('a.py', 'f', 'b.py'), moved('a.py', 'g', 'b.py')]


def test_a_second_run_over_the_same_landing_changes_no_task(store, f_and_g_moved, seeded):
    remap_landings(store.root, [f_and_g_moved.sha], store.call_tool, mode=RunMode.RANGE)
    first = {task_id: files_of(store, task_id) for task_id in (seeded.t1, seeded.t2)}
    remapped_before = len(of_kind(ledger(store.root), 'remapped'))

    remap_landings(store.root, [f_and_g_moved.sha], store.call_tool, mode=RunMode.RANGE)

    assert {task_id: files_of(store, task_id) for task_id in (seeded.t1, seeded.t2)} == first
    assert len(of_kind(ledger(store.root), 'remapped')) == remapped_before


def test_a_whole_file_rename_moves_every_open_declarer_to_the_new_path(store, f_and_g_moved):
    citing = store.seed(description='Change `b.py::f`.', metadata={'files': ['b.py']})
    silent = store.seed(description='Nothing in particular.', metadata={'files': ['x.md', 'b.py']})
    publish_lock_state(store.root)
    f_and_g_moved.repo.rename('b.py', 'c.py')
    renamed = f_and_g_moved.repo.commit('rename b.py to c.py')

    remap_landings(store.root, [renamed], store.call_tool, mode=RunMode.RANGE)

    assert files_of(store, citing) == ['c.py']
    assert files_of(store, silent) == ['x.md', 'c.py']
