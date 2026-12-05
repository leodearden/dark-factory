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
from git_move_fixture import function_defs as _defs
from real_task_store import FixtureStore
from remap_declared_files_after_move import RunMode, ToolCall, ledger_path, main, remap_landings
from shared.mcp_session import McpCallError, McpFailureKind
from shared.project_layout import scheduler_state_json
from shared.scheduler_state import SchedulerStateSnapshot
from shared.task_text_fingerprint import task_text_fingerprint
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]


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


# ── The command line: lock state, the follow cursor, dry runs and failures ──

SCRIPT_PATH = 'scripts/remap_declared_files_after_move.py'


def run_main(store: FixtureStore, *args: str, tool_call: ToolCall | None = None) -> int:
    return main(['--project-root', store.root, *args], tool_call=tool_call or store.call_tool)


def just(landing: str) -> str:
    return f'{landing}~1..{landing}'


def processed(root: str) -> list[tuple[str, str]]:
    return [(record['landing'], record['mode']) for record in of_kind(ledger(root), 'landing_processed')]


@pytest.fixture
def script_then_move(store: FixtureStore) -> MoveLanding:
    """A history where this script lands, then a landing moves f out of a.py."""
    repo = GitMoveRepo(store.root)
    repo.write('a.py', _defs('f', 'g', 'h'))
    repo.commit('one')
    repo.write(SCRIPT_PATH, '# the remap script\n')
    repo.commit('land the remap script')
    repo.write('a.py', _defs('g', 'h'))
    repo.write('b.py', _defs('f'))
    publish_lock_state(store.root)
    return MoveLanding(repo, repo.commit('move f'))


def test_unknown_lock_state_writes_nothing_and_leaves_the_landing_unprocessed(store, f_and_g_moved, seeded):
    scheduler_state_json(store.root).unlink()

    assert run_main(store, '--range', just(f_and_g_moved.sha)) == 2

    assert files_of(store, seeded.t1) == ['a.py']
    assert files_of(store, seeded.t2) == ['a.py']
    records = ledger(store.root)
    assert {record['task_id']: record['reason'] for record in of_kind(records, 'skipped')} == {
        str(seeded.t1): 'lock_state_unknown',
        str(seeded.t2): 'lock_state_unknown',
        str(seeded.t5): 'lock_state_unknown',
        str(seeded.t6): 'running',
    }
    assert of_kind(records, 'landing_processed') == []


def test_follow_processes_landings_after_this_script_landed_then_resumes_from_its_cursor(store, script_then_move):
    assert run_main(store, '--follow') == 0
    repo = script_then_move.repo
    repo.write('a.py', _defs('h'))
    repo.write('c.py', _defs('g'))
    second = repo.commit('move g')

    assert run_main(store, '--follow') == 0

    assert processed(store.root) == [(script_then_move.sha, 'follow'), (second, 'follow')]


def test_follow_with_no_cursor_and_no_landing_of_this_script_starts_at_main(store, f_and_g_moved, seeded):
    assert run_main(store, '--follow') == 0

    records = ledger(store.root)
    assert [(record['kind'], record['landing'], record['mode']) for record in records] == [
        ('cursor_initialized', f_and_g_moved.sha, 'follow'),
    ]
    assert files_of(store, seeded.t1) == ['a.py']

    f_and_g_moved.repo.write('a.py', '')
    f_and_g_moved.repo.write('c.py', _defs('h'))
    later = f_and_g_moved.repo.commit('move h')
    assert run_main(store, '--follow') == 0
    assert processed(store.root) == [(later, 'follow')]


def test_a_range_run_is_recorded_as_range_and_leaves_the_follow_cursor(store, script_then_move):
    assert run_main(store, '--range', just(script_then_move.sha)) == 0
    assert run_main(store, '--follow') == 0

    assert processed(store.root) == [(script_then_move.sha, 'range'), (script_then_move.sha, 'follow')]


def test_a_dry_run_writes_nothing_and_prints_the_would_be_records(store, f_and_g_moved, seeded, capsys):
    assert run_main(store, '--range', just(f_and_g_moved.sha), '--dry-run') == 0

    assert not ledger_path(store.root).exists()
    assert files_of(store, seeded.t1) == ['a.py']
    assert files_of(store, seeded.t2) == ['a.py']
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {record['task_id'] for record in printed if record.get('kind') == 'remapped'} == {
        str(seeded.t1), str(seeded.t2),
    }


def test_a_failing_tool_call_fails_the_run_and_leaves_the_landing_unprocessed(store, f_and_g_moved, seeded):
    def failing_writes(name: str, arguments: dict[str, object]) -> Mapping[str, object]:
        if name == 'update_task':
            raise McpCallError(McpFailureKind.TRANSPORT, 'connection refused')
        return store.call_tool(name, arguments)

    assert run_main(store, '--range', just(f_and_g_moved.sha), tool_call=failing_writes) == 2

    assert of_kind(ledger(store.root), 'landing_processed') == []


def answering_error_to(store: FixtureStore, tool: str, reply: Mapping[str, object]) -> ToolCall:
    def tool_call(name: str, arguments: dict[str, object]) -> Mapping[str, object]:
        return reply if name == tool else store.call_tool(name, arguments)
    return tool_call


def skips(root: str) -> dict[str, dict[str, Any]]:
    return {record['task_id']: record for record in of_kind(ledger(root), 'skipped')}


def test_a_failed_write_holds_the_landing_and_the_next_run_writes_it(store, f_and_g_moved, seeded):
    failing = answering_error_to(store, 'update_task', {'error': 'database is locked', 'error_type': 'OperationalError'})

    assert run_main(store, '--range', just(f_and_g_moved.sha), tool_call=failing) == 2

    assert files_of(store, seeded.t1) == ['a.py']
    failed = skips(store.root)[str(seeded.t1)]
    assert (failed['reason'], failed['error'], failed['error_type']) == (
        'write_failed', 'database is locked', 'OperationalError',
    )
    assert of_kind(ledger(store.root), 'landing_processed') == []

    assert run_main(store, '--range', just(f_and_g_moved.sha)) == 0

    assert files_of(store, seeded.t1) == ['b.py']
    assert files_of(store, seeded.t2) == ['a.py', 'b.py']
    assert processed(store.root) == [(f_and_g_moved.sha, 'range')]


def test_a_deliberately_refused_write_is_skipped_for_good_and_the_landing_proceeds(store, f_and_g_moved):
    with_directory = store.seed(description='Change `a.py::f`.', metadata={'files': ['a.py', 'scripts/']})
    publish_lock_state(store.root)

    assert run_main(store, '--range', just(f_and_g_moved.sha)) == 0

    assert files_of(store, with_directory) == ['a.py', 'scripts/']
    refused = skips(store.root)[str(with_directory)]
    assert (refused['reason'], refused['error_type']) == ('write_refused', 'LockCharterViolation')
    assert processed(store.root) == [(f_and_g_moved.sha, 'range')]


def test_a_pending_task_with_a_live_claimant_is_skipped_as_running(store, f_and_g_moved):
    claimed = store.seed(description='Change `a.py::f`.', metadata={'files': ['a.py']})
    store.call_tool('set_task_claimant', {
        'id': str(claimed), 'project_root': store.root,
        'claimant_run_id': 'run-1', 'heartbeat_at': datetime.now(UTC).isoformat(),
    })
    publish_lock_state(store.root)

    assert run_main(store, '--range', just(f_and_g_moved.sha)) == 0

    assert files_of(store, claimed) == ['a.py']
    assert skips(store.root)[str(claimed)]['reason'] == 'running'


def test_a_landing_that_moved_nothing_is_still_processed_so_the_cursor_passes_it(store, f_and_g_moved, seeded):
    f_and_g_moved.repo.write('notes.md', 'no python here\n')
    moveless = f_and_g_moved.repo.commit('notes only')

    assert run_main(store, '--range', just(moveless)) == 0

    [record] = of_kind(ledger(store.root), 'landing_processed')
    assert (record['landing'], record['moved']) == (moveless, [])
    assert files_of(store, seeded.t1) == ['a.py']


def test_unknown_lock_state_with_no_task_to_write_processes_the_landing(store, f_and_g_moved):
    store.seed(description='Tidy `z.py::zed`.', metadata={'files': ['a.py']})

    assert run_main(store, '--range', just(f_and_g_moved.sha)) == 0

    assert processed(store.root) == [(f_and_g_moved.sha, 'range')]
    assert of_kind(ledger(store.root), 'skipped') == []


@pytest.mark.parametrize('tool', ['get_tasks', 'get_task'])
def test_a_read_answering_an_error_fails_the_run(store, f_and_g_moved, seeded, tool):
    failing = answering_error_to(store, tool, {'error': 'backend restarting', 'error_type': 'RuntimeError'})

    assert run_main(store, '--range', just(f_and_g_moved.sha), tool_call=failing) == 2

    assert files_of(store, seeded.t1) == ['a.py']
    assert of_kind(ledger(store.root), 'landing_processed') == []


def test_only_a_task_whose_files_would_change_is_read_again(store, f_and_g_moved, seeded):
    read_again: list[str] = []

    def recording(name: str, arguments: dict[str, object]) -> Mapping[str, object]:
        if name == 'get_task':
            read_again.append(str(arguments['id']))
        return store.call_tool(name, arguments)

    remap_landings(store.root, [f_and_g_moved.sha], recording, mode=RunMode.RANGE)

    assert sorted(read_again) == sorted(str(task_id) for task_id in (seeded.t1, seeded.t2, seeded.t5, seeded.t6))
