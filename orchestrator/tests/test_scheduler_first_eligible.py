"""The first-eligible stamp through the real Scheduler (plans/priority-at-later-gates-prd.md §6.2).

Observed only at the lookup, ``Scheduler.task_priority(...).age_anchor``, and at
the task-store seams: the awaited ``get_statuses`` reads and the MCP tools the
session saw.  The wall clock is injected and drives every stamp.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _orch_helpers import HermeticMcpSession

from orchestrator.config import OrchestratorConfig, PsiAdmissionConfig, StarvationWatchdogConfig
from orchestrator.eligibility_clock import EligibilityClock, EligibilityClockStore
from orchestrator.event_store import EventStore, EventType
from orchestrator.overrides import OverrideStore
from orchestrator.scheduler import Scheduler
from orchestrator.strict_event_reads import EventReadError

T0 = datetime(2026, 10, 1, tzinfo=UTC)
HOUR = 3600.0
READ_TOOLS = frozenset({'get_tasks', 'get_statuses', 'get_task', 'get_external_statuses'})

pytestmark = pytest.mark.usefixtures('forbid_live_mcp')


def _task(
    tid: str, priority: str, *files: str, deps: tuple[str, ...] = (), **metadata: Any,
) -> dict[str, Any]:
    return {
        'id': tid, 'title': f'task {tid}', 'status': 'pending', 'priority': priority,
        'dependencies': list(deps), 'metadata': {'files': list(files), **metadata},
    }


class _RecordingSession(HermeticMcpSession):
    """The hermetic session, remembering the name of every tool it was called with."""

    def __init__(self) -> None:
        super().__init__()
        self.tool_names: list[str] = []

    async def call_tool(self, name: str, arguments: dict, timeout: float = 30) -> dict:
        self.tool_names.append(name)
        return await super().call_tool(name, arguments, timeout)


@dataclass
class _Rig:
    scheduler: Scheduler
    tasks: list[dict[str, Any]]
    wall: list[datetime]
    mono: list[float]
    session: _RecordingSession
    get_tasks: AsyncMock
    get_statuses: AsyncMock
    status_faults: list[Exception]
    # Ids get_tasks leaves out while get_statuses still answers them.
    hidden: set[str]
    # How many coming task reads fail (get_tasks answers None).
    failing_task_reads: list[int]

    def at(self, hours: float) -> datetime:
        self.wall[0] = T0 + timedelta(hours=hours)
        self.mono[0] = hours * HOUR
        return self.wall[0]

    def anchor(self, task_id: str) -> datetime | None:
        return self.scheduler.task_priority(task_id).age_anchor

    def set_status(self, task_id: str, status: str) -> None:
        self.find(task_id)['status'] = status

    def find(self, task_id: str) -> dict[str, Any]:
        return next(t for t in self.tasks if str(t['id']) == task_id)

    async def tick(self) -> str | None:
        """One tick; a dispatched task is claimed ``in-progress`` as its workflow would."""
        assignment = await self.scheduler.acquire_next()
        if assignment is None:
            return None
        self.set_status(assignment.task_id, 'in-progress')
        return assignment.task_id

    def finish(self, task_id: str, status: str = 'done') -> None:
        self.scheduler.release(task_id)
        self.set_status(task_id, status)

    def status_reads(self) -> list[list[str]]:
        """The ids of every awaited ``get_statuses`` read since the last ``forget_reads``."""
        return [
            list(call.args[0] if call.args else call.kwargs['ids'])
            for call in self.get_statuses.await_args_list
        ]

    def forget_reads(self) -> None:
        self.get_statuses.reset_mock()
        self.session.tool_names.clear()

    def write_tools(self) -> set[str]:
        return set(self.session.tool_names) - READ_TOOLS


def _rig(
    tmp_path: Path,
    *,
    tasks: list[dict[str, Any]] | None = None,
    wall: list[datetime] | None = None,
    run_id: str = 'run-first-eligible',
    events_db: str | None = 'runs.db',
) -> _Rig:
    config = OrchestratorConfig(
        project_root=tmp_path,
        max_per_module=1,
        psi_admission=PsiAdmissionConfig(enabled=False),
        starvation_watchdog=StarvationWatchdogConfig(enabled=False),
    )
    config.fairness.skip_threshold = 9999
    wall = wall if wall is not None else [T0]
    mono = [0.0]
    session = _RecordingSession()
    task_list: list[dict[str, Any]] = tasks if tasks is not None else []
    status_faults: list[Exception] = []
    hidden: set[str] = set()
    failing_task_reads = [0]
    scheduler = Scheduler(
        config,
        event_store=None if events_db is None else EventStore(tmp_path / events_db, run_id=run_id),
        time_source=lambda: mono[0],
        wall_time_source=lambda: wall[0],
        override_store=OverrideStore(tmp_path / 'scheduler_overrides.db'),
        eligibility_clock_store=EligibilityClockStore(tmp_path / 'scheduler_eligibility.db'),
        mcp_session=session,
    )

    async def get_tasks(*, statuses: Any = None, **_: Any) -> list[dict[str, Any]] | None:
        if failing_task_reads[0]:
            failing_task_reads[0] -= 1
            return None
        wanted = None if statuses is None else set(statuses)
        return [
            dict(t) for t in task_list
            if str(t['id']) not in hidden and (wanted is None or t['status'] in wanted)
        ]

    async def get_statuses(
        ids: list[str] | None = None,
    ) -> tuple[dict[str, str], Exception | None]:
        if status_faults:
            return {}, status_faults.pop(0)
        return {
            str(t['id']): t['status'] for t in task_list if ids is None or str(t['id']) in ids
        }, None

    get_tasks_mock = AsyncMock(side_effect=get_tasks)
    get_statuses_mock = AsyncMock(side_effect=get_statuses)
    scheduler.get_tasks = get_tasks_mock
    scheduler.get_statuses = get_statuses_mock
    scheduler.finish_startup()
    return _Rig(
        scheduler, task_list, wall, mono, session, get_tasks_mock, get_statuses_mock,
        status_faults, hidden, failing_task_reads,
    )


# ---------------------------------------------------------------------------
# A1: the lookup answers the first-eligible stamp, and nothing moves it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_repend_metadata_and_restart_leave_the_anchor(tmp_path: Path) -> None:
    wall = [T0]
    tasks = [
        _task('0', 'critical', 'hot/a.py'),
        _task('T', 'medium', 'hot/a.py', pending_since=T0.isoformat(), note='first'),
    ]
    rig = _rig(tmp_path, tasks=tasks, wall=wall)
    assert await rig.tick() == '0'
    assert rig.anchor('T') == T0

    rig.at(1)
    assert await rig.tick() is None
    rig.at(2)
    rig.finish('0')
    assert await rig.tick() == 'T'
    assert rig.anchor('T') == T0

    rig.at(3)
    rig.scheduler.release('T', requeued=True)
    rig.set_status('T', 'pending')
    await rig.tick()
    assert rig.anchor('T') == T0

    rig.at(4)
    rig.set_status('T', 'pending')
    rig.find('T')['metadata'] = {'files': ['hot/a.py'], 'note': 'rewritten'}
    await rig.tick()
    assert rig.anchor('T') == T0

    rig.at(5)
    rig.set_status('T', 'pending')
    restarted = _rig(tmp_path, tasks=tasks, wall=wall, run_id='run-restarted')
    assert restarted.anchor('T') == T0
    await restarted.tick()
    anchor = restarted.anchor('T')
    assert anchor == T0
    assert anchor is not None and anchor.tzinfo is not None


@pytest.mark.asyncio
async def test_time_behind_an_unfinished_dependency_does_not_count(tmp_path: Path) -> None:
    rig = _rig(tmp_path, tasks=[
        _task('D', 'high', 'free/d.py'),
        _task('P', 'medium', 'free/p.py', deps=('D',)),
        _task('Q', 'medium', 'hot/q.py'),
        _task('H', 'critical', 'hot/q.py'),
    ])
    assert await rig.tick() == 'H'
    assert rig.anchor('Q') == T0
    assert rig.anchor('P') is None

    rig.at(1)
    assert await rig.tick() == 'D'
    assert rig.anchor('P') is None

    rig.at(2)
    assert await rig.tick() is None
    assert rig.anchor('P') is None

    stamped_at = rig.at(3)
    rig.finish('D')
    await rig.tick()

    assert rig.anchor('P') == stamped_at
    assert rig.anchor('Q') == T0


@pytest.mark.asyncio
async def test_a_task_no_tick_ranked_has_no_anchor(tmp_path: Path) -> None:
    rig = _rig(tmp_path, tasks=[_task('A', 'medium', 'free/a.py')])
    await rig.tick()

    assert rig.anchor('A') == T0
    assert rig.anchor('ghost') is None


# ---------------------------------------------------------------------------
# Row 10 and A2: a stamp is dropped only on a live done/cancelled answer
# ---------------------------------------------------------------------------


def _keeper() -> dict[str, Any]:
    """Keeps the active fetch non-empty, so every tick runs its phases; never a candidate."""
    task = _task('K', 'low', 'free/k.py')
    task['status'] = 'deferred'
    return task


async def _stamped_and_running(tmp_path: Path, wall: list[datetime] | None = None) -> _Rig:
    rig = _rig(tmp_path, tasks=[_keeper(), _task('T', 'medium', 'free/t.py')], wall=wall)
    assert await rig.tick() == 'T'
    assert rig.anchor('T') == T0
    return rig


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['done', 'cancelled'])
async def test_a_finished_task_loses_its_stamp_after_one_status_read(
    tmp_path: Path, status: str,
) -> None:
    wall = [T0]
    rig = await _stamped_and_running(tmp_path, wall)
    rig.finish('T', status)
    rig.forget_reads()

    rig.at(1)
    await rig.tick()

    assert rig.status_reads() == [['T']]
    assert rig.anchor('T') is None
    assert _rig(tmp_path, tasks=rig.tasks, wall=wall).anchor('T') is None

    rig.forget_reads()
    rig.at(2)
    await rig.tick()
    assert rig.status_reads() == []


@pytest.mark.asyncio
async def test_a_failed_status_read_keeps_the_stamp_and_the_next_tick_retries(
    tmp_path: Path,
) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.finish('T')
    rig.status_faults.append(RuntimeError('fused-memory unreachable'))
    rig.forget_reads()

    rig.at(1)
    await rig.tick()
    assert rig.status_reads() == [['T']]
    assert rig.anchor('T') == T0

    rig.at(2)
    await rig.tick()
    assert rig.status_reads() == [['T'], ['T']]
    assert rig.anchor('T') is None


@pytest.mark.asyncio
async def test_an_id_the_store_no_longer_knows_keeps_its_stamp(tmp_path: Path) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.scheduler.release('T')
    rig.tasks.remove(rig.find('T'))
    rig.forget_reads()

    rig.at(1)
    await rig.tick()

    assert rig.status_reads() == [['T']]
    assert rig.anchor('T') == T0


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['deferred', 'infra-hold'])
async def test_a_live_non_terminal_answer_keeps_the_stamp(tmp_path: Path, status: str) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.finish('T', status)
    rig.hidden.add('T')
    rig.forget_reads()

    rig.at(1)
    await rig.tick()

    assert rig.status_reads() == [['T']]
    assert rig.anchor('T') == T0


@pytest.mark.asyncio
async def test_a_task_back_in_the_fetch_keeps_its_original_stamp(tmp_path: Path) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.finish('T', 'pending')
    rig.hidden.add('T')

    rig.at(1)
    await rig.tick()
    assert rig.anchor('T') == T0

    rig.hidden.discard('T')
    rig.at(2)
    await rig.tick()
    assert rig.anchor('T') == T0


@pytest.mark.asyncio
async def test_no_status_read_while_every_stamped_task_is_in_the_fetch(tmp_path: Path) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.forget_reads()

    for hours in (1, 2):
        rig.at(hours)
        await rig.tick()

    assert rig.status_reads() == []
    assert rig.anchor('T') == T0


@pytest.mark.asyncio
async def test_a_task_returned_after_a_tick_saw_it_cancelled_ages_from_its_next_candidacy(
    tmp_path: Path,
) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.finish('T', 'cancelled')
    rig.at(1)
    await rig.tick()

    returned_at = rig.at(2)
    rig.set_status('T', 'pending')
    await rig.tick()

    assert rig.anchor('T') == returned_at


@pytest.mark.asyncio
async def test_a_task_cancelled_and_returned_between_ticks_keeps_its_stamp(
    tmp_path: Path,
) -> None:
    rig = await _stamped_and_running(tmp_path)
    rig.finish('T', 'cancelled')
    rig.set_status('T', 'pending')

    rig.at(2)
    await rig.tick()

    assert rig.anchor('T') == T0


@pytest.mark.asyncio
async def test_a_stamping_tick_writes_nothing_to_the_task_store(tmp_path: Path) -> None:
    rig = _rig(tmp_path, tasks=[_task('0', 'critical', 'hot/a.py'), _task('X', 'low', 'hot/a.py')])
    assert await rig.tick() == '0'
    rig.tasks.extend([_task('N1', 'medium', 'hot/a.py'), _task('N2', 'low', 'hot/a.py')])
    rig.forget_reads()

    stamped_at = rig.at(1)
    assert await rig.tick() is None

    assert (rig.anchor('N1'), rig.anchor('N2')) == (stamped_at, stamped_at)
    assert rig.write_tools() == set()
    assert rig.status_reads() == []

    rig.set_status('X', 'done')
    rig.tasks.append(_task('N3', 'low', 'hot/a.py'))
    rig.forget_reads()

    stamped_at = rig.at(2)
    assert await rig.tick() is None

    assert rig.anchor('N3') == stamped_at
    assert rig.status_reads() == [['X']]
    assert rig.anchor('X') is None
    assert rig.write_tools() == set()


# ---------------------------------------------------------------------------
# The one-time seed, before the first tick
# ---------------------------------------------------------------------------

T_ANCHOR = T0 - timedelta(hours=5)
T_UPDATED = T0 - timedelta(hours=7)
T_BLOCKED = T0 - timedelta(hours=9)


def _seed_scene(tmp_path: Path) -> list[dict[str, Any]]:
    """A previous process's anchor for C and dispatch events for D1; the task list."""
    previous = EligibilityClock(
        EligibilityClockStore(tmp_path / 'scheduler_eligibility.db'), str(tmp_path),
    )
    previous.observe({'C'}, now=T_ANCHOR)
    # A deploy predating the first-eligible table left the watchdog anchor alone.
    previous.drop_first_eligible({'C'})
    earlier_run = EventStore(tmp_path / 'runs.db', run_id='run-before-the-deploy')
    earlier_run.emit(EventType.task_started, task_id='D1')
    earlier_run.emit(EventType.lock_acquired, task_id='D1')

    def with_status(task: dict[str, Any], status: str, **extra: Any) -> dict[str, Any]:
        return {**task, 'status': status, **extra}

    return [
        _task('C', 'medium', 'free/c.py'),
        with_status(_task('D1', 'medium', 'free/d1.py'), 'in-progress',
                    updatedAt=T0.isoformat()),
        with_status(_task('D2', 'medium', 'free/d2.py'), 'in-progress',
                    updatedAt=T_UPDATED.isoformat()),
        with_status(_task('B', 'medium', 'free/b.py'), 'blocked',
                    updatedAt=T_BLOCKED.isoformat()),
        with_status(_task('F', 'medium', 'free/f.py'), 'deferred',
                    updatedAt=T_BLOCKED.isoformat()),
        _task('P', 'medium', 'free/p.py'),
    ]


def _d1_task_started(tmp_path: Path) -> datetime:
    store = EventStore(tmp_path / 'runs.db', run_id='run-reader')
    [row] = store.fetch_events_by_type_all_runs(EventType.task_started, task_id='D1')
    return datetime.fromisoformat(row['timestamp'])


def _seeded(rig: _Rig) -> dict[str, datetime | None]:
    return {tid: rig.anchor(tid) for tid in ('C', 'D1', 'D2', 'B', 'F', 'P')}


def _expected_seed(tmp_path: Path) -> dict[str, datetime | None]:
    return {
        'C': T_ANCHOR, 'D1': _d1_task_started(tmp_path), 'D2': T_UPDATED,
        'B': None, 'F': None, 'P': None,
    }


@pytest.mark.asyncio
async def test_the_seed_stamps_candidates_and_dispatched_tasks_from_their_evidence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    rig = _rig(tmp_path, tasks=_seed_scene(tmp_path))

    with caplog.at_level(logging.INFO, logger='orchestrator.scheduler'):
        await rig.scheduler.seed_first_eligible()

    assert _seeded(rig) == _expected_seed(tmp_path)
    [line] = [
        r.getMessage() for r in caplog.records
        if r.name == 'orchestrator.scheduler' and 'first_eligible seed' in r.getMessage()
    ]
    for count in ('eligibility_anchor=1', 'dispatch_event=1', 'updated_at=1'):
        assert count in line


@pytest.mark.asyncio
async def test_the_first_tick_after_the_seed_moves_no_seeded_stamp(tmp_path: Path) -> None:
    rig = _rig(tmp_path, tasks=_seed_scene(tmp_path))
    await rig.scheduler.seed_first_eligible()

    await rig.tick()

    seeded = _seeded(rig)
    expected = _expected_seed(tmp_path)
    assert {tid: seeded[tid] for tid in ('C', 'D1', 'D2', 'B')} == {
        tid: expected[tid] for tid in ('C', 'D1', 'D2', 'B')
    }


@pytest.mark.asyncio
async def test_the_seed_runs_once_per_project(tmp_path: Path) -> None:
    wall = [T0]
    rig = _rig(tmp_path, tasks=_seed_scene(tmp_path), wall=wall)
    await rig.scheduler.seed_first_eligible()
    rig.get_tasks.reset_mock()
    rig.tasks.append({**_task('LATE', 'medium', 'free/late.py'), 'status': 'in-progress',
                      'updatedAt': T0.isoformat()})

    await rig.scheduler.seed_first_eligible()
    restarted = _rig(tmp_path, tasks=rig.tasks, wall=wall, run_id='run-restarted')
    await restarted.scheduler.seed_first_eligible()

    assert rig.get_tasks.await_count == 0
    assert restarted.get_tasks.await_count == 0
    assert _seeded(restarted) == _expected_seed(tmp_path)
    assert restarted.anchor('LATE') is None


@pytest.mark.asyncio
async def test_a_failed_task_read_seeds_nothing_and_a_later_start_seeds(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path, tasks=_seed_scene(tmp_path))
    rig.failing_task_reads[0] = 1

    with pytest.raises(RuntimeError, match='task read failed'):
        await rig.scheduler.seed_first_eligible()

    assert _seeded(rig) == dict.fromkeys(('C', 'D1', 'D2', 'B', 'F', 'P'))
    await rig.scheduler.seed_first_eligible()
    assert _seeded(rig) == _expected_seed(tmp_path)


@pytest.mark.asyncio
async def test_without_an_event_store_the_seed_raises_and_a_later_start_seeds(
    tmp_path: Path,
) -> None:
    tasks = _seed_scene(tmp_path)
    rig = _rig(tmp_path, tasks=tasks, events_db=None)

    with pytest.raises(RuntimeError, match='no event store'):
        await rig.scheduler.seed_first_eligible()

    assert _seeded(rig) == dict.fromkeys(('C', 'D1', 'D2', 'B', 'F', 'P'))
    restarted = _rig(tmp_path, tasks=tasks, run_id='run-restarted')
    await restarted.scheduler.seed_first_eligible()
    assert _seeded(restarted) == _expected_seed(tmp_path)


@pytest.mark.asyncio
async def test_an_unreadable_dispatch_history_seeds_nothing_and_a_later_start_seeds(
    tmp_path: Path,
) -> None:
    tasks = _seed_scene(tmp_path)
    (tmp_path / 'not-a-db').mkdir()
    rig = _rig(tmp_path, tasks=tasks, events_db='not-a-db')

    with pytest.raises(EventReadError, match='dispatch history'):
        await rig.scheduler.seed_first_eligible()

    assert _seeded(rig) == dict.fromkeys(('C', 'D1', 'D2', 'B', 'F', 'P'))
    restarted = _rig(tmp_path, tasks=tasks, run_id='run-restarted')
    await restarted.scheduler.seed_first_eligible()
    assert _seeded(restarted) == _expected_seed(tmp_path)


async def _unseeded_run(tmp_path: Path) -> tuple[_Rig, list[datetime], datetime]:
    """A run whose seed failed: start-up 2d re-pends D1, and the first tick dispatches C."""
    tasks = _seed_scene(tmp_path)
    next(t for t in tasks if t['id'] == 'C')['priority'] = 'high'
    d1_started = _d1_task_started(tmp_path)
    wall = [d1_started + timedelta(hours=1)]
    rig = _rig(tmp_path, tasks=tasks, wall=wall)
    rig.failing_task_reads[0] = 1
    with pytest.raises(RuntimeError):
        await rig.scheduler.seed_first_eligible()
    rig.set_status('D1', 'pending')
    assert await rig.tick() == 'C'
    return rig, wall, d1_started


@pytest.mark.asyncio
async def test_a_candidate_dispatched_while_unseeded_keeps_its_anchor_through_the_next_seed(
    tmp_path: Path,
) -> None:
    rig, wall, _ = await _unseeded_run(tmp_path)
    assert rig.anchor('C') == T_ANCHOR

    rebuilt = _rig(tmp_path, tasks=rig.tasks, wall=wall, run_id='run-next-start')
    await rebuilt.scheduler.seed_first_eligible()

    assert rebuilt.anchor('C') == T_ANCHOR
    assert rebuilt.anchor('D2') == T_UPDATED
    assert rebuilt.anchor('B') is None


@pytest.mark.asyncio
async def test_a_task_repended_at_start_while_unseeded_ages_from_its_first_dispatch_after_the_next_seed(
    tmp_path: Path,
) -> None:
    rig, wall, d1_started = await _unseeded_run(tmp_path)

    rebuilt = _rig(tmp_path, tasks=rig.tasks, wall=wall, run_id='run-next-start')
    await rebuilt.scheduler.seed_first_eligible()

    assert rebuilt.anchor('D1') == d1_started
    restarted = _rig(tmp_path, tasks=rig.tasks, wall=wall, run_id='run-after-the-seed')
    assert restarted.anchor('D1') == d1_started
