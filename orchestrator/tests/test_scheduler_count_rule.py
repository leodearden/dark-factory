"""The Scheduler's answers under the one count rule (start on queued work, PRD section 5.1).

``plans/start-on-queued-work-prd.md`` section 8 rows 1-8, 12, 24 and 38 at the
scheduler boundary: the attempt register the Scheduler owns says who is sealed,
the lock table counts writers, sealed holders refuse a start that is not built
on them, a dependent does not count against its dependency (answered from the
tick's task records), and the lock event and blocker payloads name what a task
is built on and who is sealed.  Attempts are created and sealed through
``Scheduler.attempts`` and edges are named through the lock table, because the
claim that computes them is a later task's.

The Scheduler runs on the code defaults: pydantic-settings would otherwise merge
the operational yaml's own ``module_overrides`` into the test's holder limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from _orch_helpers import HermeticMcpSession
from _park_test_helpers import event_data_for, make_task, park_world
from shared.scheduler_state import BuiltOnRecord, HolderRoles

from orchestrator.attempt_register import AttemptOrigin
from orchestrator.config import EarlyStartConfig, OrchestratorConfig
from orchestrator.dependency_verdict import DepKind, DepsVerdict, deps_verdict
from orchestrator.event_store import EventStore, EventType
from orchestrator.lock_table import Edge, EdgeKind
from orchestrator.pin_reservation import Blocker, BlockerKind, PinOrder
from orchestrator.scheduler import Scheduler

pytestmark = [pytest.mark.usefixtures('code_default_config'), pytest.mark.asyncio]

FIXED_DT = datetime(2026, 12, 4, 0, 0, 0, tzinfo=UTC)
LOCK, DEPENDENCY = EdgeKind.LOCK, EdgeKind.DEPENDENCY
HELD, SEALED, PARKED = BlockerKind.HELD, BlockerKind.SEALED, BlockerKind.PARKED


@dataclass(frozen=True)
class _Rig:
    scheduler: Scheduler
    store: EventStore

    def claim(self, task_id: str, origin: AttemptOrigin = AttemptOrigin.CLAIM) -> None:
        self.scheduler.attempts.create(task_id, origin)

    def seal(self, task_id: str) -> None:
        attempt = self.scheduler.attempts.current(task_id)
        assert attempt is not None, task_id
        self.scheduler.attempts.seal(attempt)

    def end(self, task_id: str) -> None:
        attempt = self.scheduler.attempts.current(task_id)
        assert attempt is not None, task_id
        self.scheduler.attempts.end(attempt)

    def edges(self, task_id: str, *built_on: str, kind: EdgeKind = LOCK) -> tuple[Edge, ...]:
        attempts = self.scheduler.attempts
        found = []
        for other in built_on:
            attempt, other_attempt = attempts.current(task_id), attempts.current(other)
            assert attempt is not None and other_attempt is not None, (task_id, other)
            found.append(Edge(attempt, other_attempt, kind))
        return tuple(found)

    def writer(self, task_id: str, *keys: str) -> None:
        self.claim(task_id)
        assert self.scheduler.lock_table.try_acquire(task_id, list(keys))

    def sealed(self, task_id: str, *keys: str) -> None:
        self.writer(task_id, *keys)
        self.seal(task_id)

    def built_on(self, task_id: str, *keys: str, on: tuple[str, ...], kind: EdgeKind = LOCK) -> bool:
        self.claim(task_id)
        return self.scheduler.lock_table.try_acquire(
            task_id, list(keys), edges=self.edges(task_id, *on, kind=kind),
        )


def _rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, switch: bool = True) -> _Rig:
    config = OrchestratorConfig(
        max_per_module=1,
        lock_depth=12,
        max_concurrent_tasks=36,
        module_overrides={'two.py': 2},
        early_start=EarlyStartConfig(enabled=switch),
    )
    store = EventStore(tmp_path / 'runs.db', 'run-1')
    scheduler = Scheduler(
        config,
        mcp_session=HermeticMcpSession(),
        wall_time_source=lambda: FIXED_DT,
        event_store=store,
    )
    scheduler.finish_startup()
    monkeypatch.setattr(scheduler, 'set_task_status', AsyncMock())
    return _Rig(scheduler=scheduler, store=store)


def _offer(scheduler: Scheduler, *tasks: dict) -> None:
    scheduler.get_tasks = AsyncMock(return_value=list(tasks))


def _running(task_id: str, *files: str, dependencies: tuple[str, ...] = ()) -> dict:
    task = make_task(task_id, 'medium', list(files), status='in-progress')
    task['dependencies'] = list(dependencies)
    return task


def _pending(task_id: str, *files: str, priority: str = 'high') -> dict:
    return make_task(task_id, priority, list(files))


def _acquired_rows(store: EventStore, task_id: str) -> list[dict]:
    return [
        event['data']
        for event in store.fetch_events_by_type(EventType.lock_acquired)
        if event['task_id'] == task_id
    ]


def _released_rows(store: EventStore, task_id: str) -> list[dict]:
    return [
        event['data']
        for event in store.fetch_events_by_type(EventType.lock_released)
        if event['task_id'] == task_id
    ]


async def _dispatch(rig: _Rig, task: dict, *beside: dict) -> None:
    _offer(rig.scheduler, task, *beside)
    assignment = await rig.scheduler.acquire_next()
    assert assignment is not None and assignment.task_id == task['id']


class TestRow2AWriterRefuses:
    async def test_a_dispatched_working_holder_refuses_a_start(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        await _dispatch(rig, _pending('W', 'a.py'))
        rig.claim('W')
        _offer(rig.scheduler, _running('W', 'a.py'), _pending('N', 'a.py'))

        assert await rig.scheduler.acquire_next() is None
        assert rig.scheduler.lock_table.blockers('N', ['a.py']) == [Blocker('a.py', 'W', HELD)]


class TestRow5AWorkingTaskBuiltOnASealedOne:
    async def test_a_third_task_waits_and_then_builds_on_both(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'a.py')
        assert rig.built_on('N', 'a.py', on=('S',))
        _offer(rig.scheduler, _running('S', 'a.py'), _running('N', 'a.py'), _pending('M', 'a.py'))

        assert await rig.scheduler.acquire_next() is None
        assert rig.scheduler.lock_table.blockers('M', ['a.py']) == [
            Blocker('a.py', 'N', HELD), Blocker('a.py', 'S', SEALED),
        ]

        rig.seal('N')
        assert rig.built_on('M', 'a.py', on=('N', 'S'))
        m_attempt, n_attempt = rig.scheduler.attempts.current('M'), rig.scheduler.attempts.current('N')
        assert m_attempt is not None and n_attempt is not None
        assert m_attempt > n_attempt


class TestRow8EveryUnfinishedDependencyMustBeSealed:
    async def test_one_sealed_dependency_and_one_working_does_not_start(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('P1', 'p1.py')
        rig.writer('P2', 'p2.py')
        dependent = _pending('D', 'd.py')
        dependent['dependencies'] = ['P1', 'P2']
        records = [_running('P1', 'p1.py'), _running('P2', 'p2.py'), dependent]
        _offer(rig.scheduler, *records)

        assert await rig.scheduler.acquire_next() is None
        assert not rig.scheduler.lock_table.is_held('D')
        verdict = deps_verdict(
            dependent,
            {str(r['id']): r['status'] for r in records},
            {str(r['id']): r for r in records},
            sealed_dependencies={'P1'},
        )
        assert verdict == DepsVerdict.unsatisfied(DepKind.LOCAL)
        assert verdict.sealed_dependencies == frozenset()


class TestRow24ADependentDoesNotCountAgainstItsDependency:
    def _reopened(self, rig: _Rig, *, with_edge: bool) -> None:
        """P's first attempt was sealed; D, which depends on P, took a.py; P was reopened and is pending."""
        rig.claim('P')
        rig.seal('P')
        if with_edge:
            assert rig.built_on('D', 'a.py', on=('P',), kind=DEPENDENCY)
        else:
            rig.writer('D', 'a.py')
        rig.end('P')
        _offer(rig.scheduler, _running('D', 'a.py', dependencies=('P',)), _pending('P', 'a.py'))

    @pytest.mark.parametrize('with_edge', [True, False], ids=['dependency-edge', 'no-edge'])
    async def test_the_reopened_dependency_starts_beside_its_dependent(
        self, tmp_path, monkeypatch, with_edge,
    ):
        rig = _rig(tmp_path, monkeypatch)
        self._reopened(rig, with_edge=with_edge)

        assignment = await rig.scheduler.acquire_next()

        assert assignment is not None and assignment.task_id == 'P'
        assert rig.scheduler.lock_table.built_on_of('P') == ()
        assert all('built_on' not in row for row in _acquired_rows(rig.store, 'P'))

    async def test_row_38_with_the_switch_off_the_dependent_counts(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch, switch=False)
        self._reopened(rig, with_edge=False)

        assert await rig.scheduler.acquire_next() is None
        assert rig.scheduler.lock_table.blockers('P', ['a.py']) == [Blocker('a.py', 'D', HELD)]


def _reserved_two_holder_key(rig: _Rig) -> None:
    """S is sealed on two.py and P reserves two.py at a pin rank."""
    rig.sealed('S', 'two.py')
    rig.claim('P')
    rig.scheduler.lock_table.install_parks('P', ['two.py'], PinOrder(0))


class TestRow12ASealedHolderUnderAReservation:
    async def test_a_third_task_is_refused_by_the_sealed_holder(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        _reserved_two_holder_key(rig)
        _offer(
            rig.scheduler,
            _running('S', 'two.py'),
            _pending('P', 'two.py', priority='medium'),
            _pending('T', 'two.py'),
        )

        assert await rig.scheduler.acquire_next() is None
        assert not rig.scheduler.lock_table.is_held('T')
        assert rig.scheduler.lock_table.blockers('T', ['two.py']) == [Blocker('two.py', 'S', SEALED)]

    async def test_the_reservation_owner_builds_on_the_sealed_holder(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        _reserved_two_holder_key(rig)

        assert rig.scheduler.lock_table.try_acquire('P', ['two.py'], edges=rig.edges('P', 'S'))


class TestRow38TheSwitchOff:
    async def test_a_sealed_holder_counts_as_a_writer(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch, switch=False)
        rig.sealed('S', 'a.py')
        _offer(rig.scheduler, _running('S', 'a.py'), _pending('N', 'a.py'))

        assert await rig.scheduler.acquire_next() is None
        assert rig.scheduler.lock_table.blockers('N', ['a.py']) == [Blocker('a.py', 'S', HELD)]

    async def test_the_reservation_counts_the_sealed_holder(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch, switch=False)
        _reserved_two_holder_key(rig)

        assert rig.scheduler.lock_table.blockers('T', ['two.py']) == [Blocker('two.py', 'P', PARKED)]

    async def test_no_edge_can_be_named(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch, switch=False)
        rig.sealed('S', 'a.py')
        rig.claim('N')

        with pytest.raises(ValueError, match='early_start'):
            rig.scheduler.lock_table.try_acquire('N', ['a.py'], edges=rig.edges('N', 'S'))
        assert not rig.scheduler.lock_table.is_held('N')


class TestAcquireHalves:
    async def test_row_1_built_on_one_sealed_holder(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'a.py')

        assert rig.built_on('N', 'a.py', on=('S',))
        assert rig.scheduler.lock_table.snapshot_held_by_task() == {'S': ('a.py',), 'N': ('a.py',)}

    async def test_row_3_built_on_two_sealed_holders(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S1', 'a.py')
        rig.sealed('S2', 'b.py')

        assert rig.built_on('N', 'a.py', 'b.py', on=('S1', 'S2'))
        edges = rig.scheduler.lock_table.built_on_of('N')
        assert [(edge.built_on.task_id, edge.kind) for edge in edges] == [('S1', LOCK), ('S2', LOCK)]
        assert all(edge.built_on < edge.attempt for edge in edges)

    async def test_row_4_room_on_a_two_holder_key_still_needs_the_edge(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'two.py')
        rig.claim('N')

        assert not rig.scheduler.lock_table.try_acquire('N', ['two.py'])
        assert rig.scheduler.lock_table.try_acquire('N', ['two.py'], edges=rig.edges('N', 'S'))

    async def test_row_6_a_dependency_edge(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('P', 'p.py')

        assert rig.built_on('D', 'p.py', on=('P',), kind=DEPENDENCY)
        assert [edge.kind for edge in rig.scheduler.lock_table.built_on_of('D')] == [DEPENDENCY]

    async def test_row_7_a_dependency_edge_and_a_lock_edge(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('P', 'p.py')
        rig.sealed('S', 's.py')
        rig.claim('D')
        edges = rig.edges('D', 'P', kind=DEPENDENCY) + rig.edges('D', 'S', kind=LOCK)

        assert rig.scheduler.lock_table.try_acquire('D', ['p.py', 's.py'], edges=edges)
        assert rig.scheduler.lock_table.built_on_of('D') == edges


class TestBuiltOnOnTheLockEvent:
    async def test_a_widening_of_a_task_built_on_others_names_them(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'a.py')
        assert rig.built_on('N', 'a.py', on=('S',))

        result = await rig.scheduler.handle_blast_radius_expansion(
            'N', ['a.py'], ['a.py', 'e.py'], persist_files=['a.py', 'e.py'],
        )

        assert result.applied
        assert _acquired_rows(rig.store, 'N')[-1] == {
            'modules': ['e.py'],
            'reason': 'plan_refinement',
            'built_on': [{'task_id': 'S', 'kind': 'lock'}],
        }

    async def test_ordinary_acquires_carry_no_built_on(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        await _dispatch(rig, _pending('X', 'x.py'))

        rows = _acquired_rows(rig.store, 'X')
        assert rows and all('built_on' not in row for row in rows)


class TestRelease:
    async def test_release_drops_the_edges(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'a.py')
        assert rig.built_on('N', 'a.py', 'b.py', on=('S',))

        rig.scheduler.release('N')

        assert rig.scheduler.lock_table.built_on_of('N') == ()
        assert _released_rows(rig.store, 'N') == [{'modules': ['a.py', 'b.py']}]
        assert rig.scheduler.lock_table.blockers('N', ['a.py']) == [Blocker('a.py', 'S', SEALED)]


async def test_pin_blocked_names_a_sealed_holder(tmp_path):
    world = park_world(tmp_path, pinned=('P1',), early_start=EarlyStartConfig(enabled=True))
    attempts = world.scheduler.attempts
    attempts.create('H', AttemptOrigin.CLAIM)
    assert world.scheduler.lock_table.try_acquire('H', ['a.py'])
    holder = attempts.current('H')
    assert holder is not None
    attempts.seal(holder)
    world.scheduler.get_tasks = AsyncMock(return_value=[
        make_task('P1', 'medium', ['a.py']),
        make_task('H', 'low', ['a.py'], status='in-progress'),
    ])

    assert await world.scheduler.acquire_next() is None

    assert [data['blockers'] for data in event_data_for(world.store, 'pin_blocked', 'P1')] == [
        [{'module': 'a.py', 'owner': 'H', 'kind': 'sealed'}],
    ]


class TestStateSnapshot:
    """The snapshot lists each held key's writers and sealed holders, split as the count splits them."""

    def _built(self, tmp_path, monkeypatch) -> _Rig:
        """S is sealed on a.py, N is built on S and holds a.py, W writes b.py."""
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('S', 'a.py')
        assert rig.built_on('N', 'a.py', on=('S',))
        rig.writer('W', 'b.py')
        return rig

    async def test_writers_sealed_holders_and_edges(self, tmp_path, monkeypatch):
        snapshot = self._built(tmp_path, monkeypatch).scheduler.get_state_snapshot()

        assert snapshot.holder_roles == {
            'a.py': HolderRoles(writers=('N',), sealed=('S',)),
            'b.py': HolderRoles(writers=('W',), sealed=()),
        }
        assert snapshot.built_on == {'N': (BuiltOnRecord(task_id='S', kind='lock'),)}
        assert snapshot.successor_of == {}

    async def test_successor_of_names_a_single_dependency_edge(self, tmp_path, monkeypatch):
        rig = _rig(tmp_path, monkeypatch)
        rig.sealed('P', 'p.py')
        rig.sealed('Q', 'q.py')
        assert rig.built_on('D', 'd.py', on=('P',), kind=DEPENDENCY)
        assert rig.built_on('E', 'e.py', on=('P', 'Q'), kind=DEPENDENCY)

        snapshot = rig.scheduler.get_state_snapshot()

        assert snapshot.successor_of == {'D': 'P'}
        assert snapshot.built_on == {
            'D': (BuiltOnRecord(task_id='P', kind='dependency'),),
            'E': (
                BuiltOnRecord(task_id='P', kind='dependency'),
                BuiltOnRecord(task_id='Q', kind='dependency'),
            ),
        }

    async def test_with_the_switch_off_a_sealed_holder_is_listed_as_a_writer(
        self, tmp_path, monkeypatch,
    ):
        rig = self._built(tmp_path, monkeypatch)
        rig.scheduler.config.early_start.enabled = False

        assert rig.scheduler.get_state_snapshot().holder_roles['a.py'] == HolderRoles(
            writers=('N', 'S'), sealed=(),
        )

    async def test_a_release_drops_the_task_from_both(self, tmp_path, monkeypatch):
        rig = self._built(tmp_path, monkeypatch)

        rig.scheduler.release('N')

        snapshot = rig.scheduler.get_state_snapshot()
        assert snapshot.built_on == {}
        assert snapshot.holder_roles['a.py'] == HolderRoles(writers=(), sealed=('S',))
