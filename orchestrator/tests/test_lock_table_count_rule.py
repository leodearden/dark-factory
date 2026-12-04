"""The one count rule of ModuleLockTable, and the edges it reads (start on queued work, PRD section 5.1).

``plans/start-on-queued-work-prd.md`` sections 5.1 and 5.3: a key's holder
limit counts writers.  A sealed holder the requester is built on does not
count; one it is not built on refuses the key, unless the key can never
refuse anyone.  A holder that depends on the requester, or one built on the
requester's earlier attempt, does not count.  A sealed requester counts
writers only.  With ``early_start.enabled`` off no attempt is reported
sealed, the dependent row is not applied and no edge can be named, so a table
without edges counts as it always did.

W is a writer, S a sealed holder, N a task built on S, D a dependent of P, X
a fresh requester.  Every test drives the table's public API only, on the
code defaults: pydantic-settings would otherwise merge the operational yaml's
own ``module_overrides`` into each table's holder limits.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import pytest

from orchestrator.attempt_register import AttemptId, AttemptOrigin, AttemptRegister
from orchestrator.config import EarlyStartConfig, OrchestratorConfig
from orchestrator.lock_table import Edge, EdgeKind, ModuleLockTable, UncontestedAcquisition
from orchestrator.pin_reservation import Blocker, BlockerKind, PinOrder

pytestmark = pytest.mark.usefixtures('code_default_config')

LOCK, DEPENDENCY = EdgeKind.LOCK, EdgeKind.DEPENDENCY
HELD, SEALED, PARKED = BlockerKind.HELD, BlockerKind.SEALED, BlockerKind.PARKED
PIN = PinOrder(0)


def _config(*, switch: bool, config_type: type[OrchestratorConfig] = OrchestratorConfig) -> OrchestratorConfig:
    return config_type(
        max_per_module=1,
        lock_depth=12,
        max_concurrent_tasks=36,
        module_overrides={'two.py': 2, 'doc.md': 99, 'lib': 99, 'lib/k.py': 2},
        early_start=EarlyStartConfig(enabled=switch),
    )


class _Rig:
    """A table over a real attempt register and a set of (dependent, dependency) pairs."""

    def __init__(
        self,
        *,
        switch: bool = True,
        depends: Iterable[tuple[str, str]] = (),
        config_type: type[OrchestratorConfig] = OrchestratorConfig,
        config: OrchestratorConfig | None = None,
    ) -> None:
        self.config = _config(switch=switch, config_type=config_type) if config is None else config
        self.attempts = AttemptRegister()
        self.depends = set(depends)
        self.table = ModuleLockTable(
            self.config,
            attempts=self.attempts,
            depends_on=lambda dependent, dependency: (dependent, dependency) in self.depends,
        )

    def claim(self, task_id: str, origin: AttemptOrigin = AttemptOrigin.CLAIM) -> AttemptId:
        return self.attempts.create(task_id, origin)

    def current(self, task_id: str) -> AttemptId:
        attempt = self.attempts.current(task_id)
        assert attempt is not None, task_id
        return attempt

    def edges(self, task_id: str, *built_on: str, kind: EdgeKind = LOCK) -> tuple[Edge, ...]:
        return tuple(Edge(self.current(task_id), self.current(other), kind) for other in built_on)

    def writer(self, task_id: str, *keys: str) -> None:
        self.claim(task_id)
        assert self.table.try_acquire(task_id, list(keys))

    def sealed(self, task_id: str, *keys: str, built_on: tuple[str, ...] = ()) -> None:
        self.claim(task_id)
        assert self.table.try_acquire(task_id, list(keys), edges=self.edges(task_id, *built_on))
        self.attempts.seal(self.current(task_id))

    def built_on(self, task_id: str, *keys: str, on: tuple[str, ...], kind: EdgeKind = LOCK) -> bool:
        self.claim(task_id)
        return self.table.try_acquire(task_id, list(keys), edges=self.edges(task_id, *on, kind=kind))


def _blocker(module: str, owner: str, kind: BlockerKind) -> list[Blocker]:
    return [Blocker(module, owner, kind)]


class TestEdgeValue:
    def test_an_edge_joins_two_different_tasks(self):
        register = AttemptRegister()
        first = register.create('T', AttemptOrigin.CLAIM)
        register.end(first)
        second = register.create('T', AttemptOrigin.CLAIM)

        with pytest.raises(ValueError, match="'T'"):
            Edge(second, first, LOCK)

    def test_an_edge_points_from_a_later_attempt_to_an_earlier_one(self):
        register = AttemptRegister()
        earlier = register.create('N', AttemptOrigin.CLAIM)
        later = register.create('S', AttemptOrigin.CLAIM)

        with pytest.raises(ValueError) as raised:
            Edge(earlier, later, LOCK)
        assert repr(earlier) in str(raised.value)
        assert repr(later) in str(raised.value)


class TestAcquireNamingEdges:
    def test_edges_to_sealed_holders_take_every_key_and_are_recorded(self):
        rig = _Rig()
        rig.sealed('S1', 'a.py')
        rig.sealed('S2', 'b.py')

        assert rig.built_on('N', 'a.py', 'b.py', on=('S1', 'S2'))

        assert rig.table.held_modules('N') == {'a.py', 'b.py'}
        assert rig.table.built_on_of('N') == rig.edges('N', 'S1', 'S2')

    def test_a_refused_key_takes_nothing_and_records_no_edge(self):
        rig = _Rig()
        rig.sealed('S1', 'a.py')
        rig.sealed('S2', 'b.py')

        assert not rig.built_on('M', 'a.py', 'b.py', on=('S1',))

        assert not rig.table.is_held('M')
        assert rig.table.built_on_of('M') == ()

    def test_an_error_in_the_count_takes_nothing_and_records_no_edge(self):
        rig = _Rig(config_type=_LimitReadFails)
        rig.sealed('S', 'a.py')
        rig.claim('N')

        with pytest.raises(RuntimeError, match='module config read failed'):
            rig.table.try_acquire('N', ['a.py', 'broken.py'], edges=rig.edges('N', 'S'))

        assert not rig.table.is_held('N')
        assert rig.table.built_on_of('N') == ()

    def _assert_refused(self, rig: _Rig, task_id: str, edges: tuple[Edge, ...], *named: str) -> None:
        with pytest.raises(ValueError) as raised:
            rig.table.try_acquire(task_id, ['a.py'], edges=edges)
        for value in named:
            assert value in str(raised.value)
        assert rig.table.built_on_of(task_id) == ()

    def test_no_edge_is_named_with_the_switch_off(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')
        rig.claim('N')
        rig.config.early_start.enabled = False

        self._assert_refused(rig, 'N', rig.edges('N', 'S'), 'early_start')
        assert not rig.table.is_held('N')

    def test_an_edge_from_an_attempt_that_is_not_the_requesters_current_one(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')
        old = rig.claim('N')
        rig.attempts.end(old)
        rig.claim('N')

        self._assert_refused(rig, 'N', (Edge(old, rig.current('S'), LOCK),), repr(old))
        assert not rig.table.is_held('N')

    def test_an_edge_to_an_attempt_that_is_not_sealed(self):
        rig = _Rig()
        rig.writer('W', 'a.py')
        rig.claim('N')

        self._assert_refused(rig, 'N', rig.edges('N', 'W'), repr(rig.current('W')), 'working')
        assert not rig.table.is_held('N')

    def test_an_edge_to_an_attempt_whose_edges_lead_back_to_the_requesters_task(self):
        rig = _Rig()
        rig.sealed('R', 'r.py')
        rig.sealed('S', 'a.py', built_on=('R',))
        rig.table.release('R')
        rig.attempts.end(rig.current('R'))
        rig.claim('R')

        self._assert_refused(rig, 'R', rig.edges('R', 'S'), repr(rig.current('S')), "'R'")
        assert not rig.table.is_held('R')

    def test_the_same_attempt_named_twice(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')
        rig.claim('N')

        self._assert_refused(rig, 'N', rig.edges('N', 'S', 'S'), repr(rig.current('S')))

    def test_a_requester_that_already_holds_keys(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')
        rig.writer('N', 'n.py')

        self._assert_refused(rig, 'N', rig.edges('N', 'S'), "'N'", 'n.py')
        assert rig.table.held_modules('N') == {'n.py'}


class TestStartColumn:
    def test_row_2_a_writer_refuses(self):
        rig = _Rig()
        rig.writer('W', 'a.py')

        assert not rig.table.try_acquire('X', ['a.py'])
        assert rig.table.blockers('X', ['a.py']) == _blocker('a.py', 'W', HELD)

    def test_row_1_a_sealed_holder_the_requester_is_built_on_does_not_count(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')

        assert rig.built_on('N', 'a.py', on=('S',))
        assert rig.table.snapshot_held_by_task() == {'S': ('a.py',), 'N': ('a.py',)}

    def test_a_sealed_holder_the_requester_is_not_built_on_refuses(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')

        assert not rig.table.try_acquire('X', ['a.py'])
        assert rig.table.blockers('X', ['a.py']) == _blocker('a.py', 'S', SEALED)
        assert rig.table.blocking_holders(['a.py'], exclude_task='X') == {'a.py': ['S']}

    def test_row_4_room_on_a_two_holder_key_does_not_let_a_requester_in_beside_a_sealed_holder(self):
        rig = _Rig()
        rig.sealed('S', 'two.py')

        assert not rig.table.try_acquire('X', ['two.py'])
        assert rig.table.blockers('X', ['two.py']) == _blocker('two.py', 'S', SEALED)
        assert rig.built_on('N', 'two.py', on=('S',))

    def test_row_3_built_on_both_sealed_holders(self):
        rig = _Rig()
        rig.sealed('S1', 'a.py')
        rig.sealed('S2', 'b.py')

        assert rig.built_on('N', 'a.py', 'b.py', on=('S1', 'S2'))
        assert [edge.kind for edge in rig.table.built_on_of('N')] == [LOCK, LOCK]
        assert not rig.built_on('M', 'a.py', 'b.py', on=('S1',))
        assert rig.table.built_on_of('M') == ()

    def test_a_sealed_holder_of_a_key_that_never_refuses_neither_counts_nor_refuses(self):
        rig = _Rig()
        rig.sealed('S', 'doc.md')

        assert rig.table.blockers('X', ['doc.md']) == []
        assert rig.table.try_acquire('X', ['doc.md'])
        assert rig.table.built_on_of('X') == ()

    def test_built_on_is_transitive(self):
        rig = _Rig()
        rig.sealed('S', 'a.py', 's.py')
        rig.sealed('N', 'a.py', built_on=('S',))

        assert rig.built_on('R', 'a.py', on=('N',))
        assert rig.table.blockers('R', ['s.py']) == []
        assert rig.table.try_acquire_additional('R', ['s.py'])

    def test_row_24_a_dependent_does_not_count_against_its_dependency(self):
        rig = _Rig(depends={('D', 'P')})
        rig.writer('D', 'a.py')

        assert rig.table.blockers('P', ['a.py']) == []
        assert rig.table.try_acquire('P', ['a.py'])
        assert rig.table.built_on_of('P') == ()

    def test_row_38_with_the_switch_off_the_dependent_counts(self):
        rig = _Rig(switch=False, depends={('D', 'P')})
        rig.writer('D', 'a.py')

        assert not rig.table.try_acquire('P', ['a.py'])
        assert rig.table.blockers('P', ['a.py']) == _blocker('a.py', 'D', HELD)

    def _reopened_beside(self, *, holder_sealed: bool, depends=()) -> _Rig:
        """P's first attempt was sealed and N built on it; P was reopened, and N is now WORKING or SEALED."""
        rig = _Rig(depends=depends)
        rig.sealed('P', 'p.py')
        assert rig.built_on('N', 'a.py', on=('P',))
        if holder_sealed:
            rig.attempts.seal(rig.current('N'))
        rig.table.release('P')
        rig.attempts.end(rig.current('P'))
        rig.claim('P')
        return rig

    def test_a_working_holder_built_on_the_requesters_earlier_attempt_does_not_count(self):
        rig = self._reopened_beside(holder_sealed=False)

        assert rig.table.blockers('P', ['a.py']) == []
        assert rig.table.try_acquire('P', ['a.py'])

    def test_row_25_a_sealed_holder_built_on_the_requesters_earlier_attempt_refuses(self):
        rig = self._reopened_beside(holder_sealed=True)

        assert not rig.table.try_acquire('P', ['a.py'])
        assert rig.table.blockers('P', ['a.py']) == _blocker('a.py', 'N', SEALED)

    def test_row_25_unless_it_depends_on_the_requester(self):
        rig = self._reopened_beside(holder_sealed=True, depends={('N', 'P')})

        assert rig.table.try_acquire('P', ['a.py'])

    def test_rows_6_and_7_a_dependency_edge_and_a_lock_edge(self):
        rig = _Rig()
        rig.sealed('P', 'p.py')
        rig.sealed('S', 's.py')
        rig.claim('D')
        edges = rig.edges('D', 'P', kind=DEPENDENCY) + rig.edges('D', 'S', kind=LOCK)

        assert rig.table.try_acquire('D', ['p.py', 's.py'], edges=edges)
        assert rig.table.held_modules('D') == {'p.py', 's.py'}
        assert rig.table.built_on_of('D') == edges


class TestSealedRequesterColumn:
    def _restoring(self, *, switch: bool) -> _Rig:
        rig = _Rig(switch=switch)
        rig.sealed('S', 'a.py')
        rig.writer('W', 'b.py')
        rig.claim('R', AttemptOrigin.RECOVERED_REQUEST)
        return rig

    def test_a_sealed_requester_widens_beside_an_unlinked_sealed_holder(self):
        rig = self._restoring(switch=True)

        assert rig.table.blockers('R', ['a.py']) == []
        assert rig.table.try_acquire_additional('R', ['a.py'])

    def test_the_restore_takes_the_key_beside_a_sealed_holder_and_names_the_writer(self):
        rig = self._restoring(switch=True)

        result = rig.table.acquire_uncontested('R', ['a.py', 'b.py'])

        assert result == UncontestedAcquisition(
            acquired=('a.py',), contested=(Blocker('b.py', 'W', HELD),),
        )

    def test_a_writer_still_refuses_a_sealed_requester(self):
        rig = self._restoring(switch=True)

        assert not rig.table.try_acquire_additional('R', ['b.py'])

    def test_row_38_with_the_switch_off_the_sealed_holder_counts_against_the_restore(self):
        rig = self._restoring(switch=False)

        assert not rig.table.try_acquire_additional('R', ['a.py'])
        assert rig.table.blockers('R', ['a.py']) == _blocker('a.py', 'S', HELD)


class TestWidening:
    def test_a_widening_counts_with_the_recorded_edges_and_adds_none(self):
        rig = _Rig()
        rig.sealed('S', 'a.py')
        rig.sealed('T', 't.py')
        assert rig.built_on('N', 'n.py', on=('S',))
        recorded = rig.table.built_on_of('N')

        assert rig.table.try_acquire_additional('N', ['a.py'])
        assert not rig.table.try_acquire_additional('N', ['t.py'])
        assert rig.table.blockers('N', ['t.py']) == _blocker('t.py', 'T', SEALED)
        assert rig.table.built_on_of('N') == recorded


class TestEdgeLifecycle:
    def _built(self) -> _Rig:
        rig = _Rig()
        rig.sealed('S', 'a.py')
        assert rig.built_on('N', 'a.py', 'b.py', on=('S',))
        return rig

    def test_release_drops_the_tasks_edges(self):
        rig = self._built()

        assert rig.table.release('N') == ['a.py', 'b.py']

        assert rig.table.built_on_of('N') == ()
        assert not rig.table.try_acquire('N', ['a.py'])
        assert rig.table.blockers('N', ['a.py']) == _blocker('a.py', 'S', SEALED)

    def test_withdrawing_an_acquire_drops_the_tasks_edges(self):
        rig = self._built()

        assert rig.table.withdraw_acquire('N') == ['a.py', 'b.py']

        assert rig.table.built_on_of('N') == ()

    def test_narrowing_keeps_the_edges(self):
        rig = self._built()
        recorded = rig.table.built_on_of('N')

        assert rig.table.release_subset('N', ['a.py']) == ['a.py']

        assert rig.table.built_on_of('N') == recorded
        assert rig.table.try_acquire_additional('N', ['a.py'])


class TestReservationColumn:
    """The reservation gate counts writers where the limit is above 1 (PRD 5.1); P's pin reservation is on the key."""

    def _parked(self, *, switch: bool, holder: str, key: str = 'two.py', depends=()) -> _Rig:
        """*holder* holds *key*: S sealed, W or D a writer, or nobody ('none'); then P reserves *key* at a pin rank."""
        rig = _Rig(switch=True, depends=depends)
        if holder == 'sealed':
            rig.sealed('S', key)
        elif holder == 'writer':
            rig.writer('W', key)
        elif holder == 'dependent':
            rig.writer('D', key)
        rig.table.install_parks('P', [key], PIN)
        rig.config.early_start.enabled = switch
        return rig

    def test_row_38_with_the_switch_off_the_reservation_counts_the_sealed_holder(self):
        rig = self._parked(switch=False, holder='sealed')

        assert rig.table.park_owners_blocking('T', ['two.py']) == ['P']
        assert rig.table.blockers('T', ['two.py']) == _blocker('two.py', 'P', PARKED)
        assert not rig.table.try_acquire('T', ['two.py'])

    def test_row_12_the_reservation_does_not_count_a_sealed_holder(self):
        rig = self._parked(switch=True, holder='sealed')

        assert rig.table.park_owners_blocking('T', ['two.py']) == []
        assert not rig.table.try_acquire('T', ['two.py'])
        assert rig.table.blockers('T', ['two.py']) == _blocker('two.py', 'S', SEALED)

    def test_row_12_the_owner_takes_the_key_built_on_the_sealed_holder(self):
        rig = self._parked(switch=True, holder='sealed')

        assert rig.built_on('P', 'two.py', on=('S',))
        assert rig.table.held_modules('P') == {'two.py'}

    @pytest.mark.parametrize('switch', [True, False], ids=['switch-on', 'switch-off'])
    def test_a_writer_still_counts_in_the_reservation(self, switch):
        rig = self._parked(switch=switch, holder='writer')

        assert rig.table.park_owners_blocking('T', ['two.py']) == ['P']
        assert rig.table.blockers('T', ['two.py']) == _blocker('two.py', 'P', PARKED)
        assert not rig.table.try_acquire('T', ['two.py'])

    @pytest.mark.parametrize('holder', ['sealed', 'none'])
    @pytest.mark.parametrize('switch', [True, False], ids=['switch-on', 'switch-off'])
    def test_a_one_holder_reservation_admits_no_new_occupant(self, switch, holder):
        rig = self._parked(switch=switch, holder=holder, key='a.py')

        assert rig.table.park_owners_blocking('T', ['a.py']) == ['P']
        assert not rig.table.try_acquire('T', ['a.py'])

    def test_a_sealed_holder_leaves_the_owner_its_slot(self):
        """T takes the wide parent lib, whose own limit leaves room: only the owner's-slot term on lib/k.py can fire."""
        rig = self._parked(switch=True, holder='sealed', key='lib/k.py')

        assert rig.table.park_owners_blocking('T', ['lib']) == []
        assert rig.table.try_acquire('T', ['lib'])

    def test_a_writer_takes_the_owners_slot(self):
        rig = self._parked(switch=True, holder='writer', key='lib/k.py')

        assert rig.table.park_owners_blocking('T', ['lib']) == ['P']
        assert not rig.table.try_acquire('T', ['lib'])

    def test_a_holder_that_depends_on_the_owner_leaves_the_owner_its_slot(self):
        rig = self._parked(switch=True, holder='dependent', key='lib/k.py', depends={('D', 'P')})

        assert rig.table.park_owners_blocking('T', ['lib']) == []
        assert rig.table.try_acquire('T', ['lib'])

    def test_with_the_switch_off_the_dependent_takes_the_owners_slot(self):
        rig = self._parked(switch=False, holder='dependent', key='lib/k.py', depends={('D', 'P')})

        assert rig.table.park_owners_blocking('T', ['lib']) == ['P']

    def test_the_park_gate_counts_a_start_with_the_edges_it_names(self):
        """N is built on W, now WORKING again on two.py and a dependent of the park owner Q; R names N.

        The held gate and the park's hold term both leave W out for R, as one
        built_on; the owner's-slot term leaves Q its slot, since W depends on Q.
        """
        rig = _Rig(depends={('W', 'Q')})
        rig.sealed('W', 'w.py')
        rig.sealed('N', 'n.py', built_on=('W',))
        rig.attempts.work(rig.current('W'))
        assert rig.table.try_acquire_additional('W', ['two.py'])
        rig.table.install_parks('Q', ['two.py'], PIN)

        assert rig.table.blockers('R', ['two.py']) == _blocker('two.py', 'Q', PARKED)
        assert rig.built_on('R', 'two.py', on=('N',))
        assert rig.table.held_modules('R') == {'two.py'}


class _LimitReadFails(OrchestratorConfig):
    """Fails the holder-limit read for ``broken.py``, as a malformed module config would."""

    def for_module(self, module_path):
        if module_path == 'broken.py':
            raise RuntimeError('module config read failed')
        return super().for_module(module_path)


def _grid_key_sets(keys: tuple[str, ...]) -> list[list[str]]:
    return [
        list(chosen)
        for size in range(1, len(keys) + 1)
        for chosen in itertools.combinations(keys, size)
    ]


def _answers(table: ModuleLockTable, requester: str, keys: list[str], *, widening: bool):
    named = table.blockers(requester, keys)
    if widening:
        acquired = table.try_acquire_additional(requester, keys)
    else:
        acquired = table.try_acquire(requester, keys)
    return named, acquired


TODAY_KEYS: tuple[str, ...] = ('a.py', 'c.py', 'two.py', 'b.py', 'u.py')


def _todays_table(config: OrchestratorConfig, *, every_holder_sealed: bool) -> ModuleLockTable:
    """P holds a.py and two.py, D c.py and two.py, U u.py; *config* has the switch off."""
    if not every_holder_sealed:
        table = ModuleLockTable(config)
        for task_id, keys in (('P', ['a.py', 'two.py']), ('D', ['c.py', 'two.py']), ('U', ['u.py'])):
            assert table.try_acquire(task_id, keys)
        return table
    rig = _Rig(config=config)
    for task_id, keys in (('P', ('a.py', 'two.py')), ('D', ('c.py', 'two.py')), ('U', ('u.py',))):
        rig.sealed(task_id, *keys)
    return rig.table


@pytest.mark.parametrize(('requester', 'widening'), [('P', True), ('X', False)])
def test_with_the_switch_off_sealed_holders_count_as_today(requester, widening):
    """Invariant 12: switch off and no edges is today's count, whatever the register says."""
    config = _config(switch=False)
    differences = []
    for keys in _grid_key_sets(TODAY_KEYS):
        sealed = _answers(
            _todays_table(config, every_holder_sealed=True), requester, keys, widening=widening,
        )
        today = _answers(
            _todays_table(config, every_holder_sealed=False), requester, keys, widening=widening,
        )
        if sealed != today:
            differences.append((keys, sealed, today))

    assert differences == []


GRID_KEYS: tuple[str, ...] = ('a.py', 's.py', 'w.py', 'two.py', 'd.py', 'doc.md', 'free.py')

#: requester -> whether its request is a widening of keys it already holds.
GRID_REQUESTERS = {'X': False, 'N': True, 'P': False}


def _grid_table(config: OrchestratorConfig, *, switch: bool) -> ModuleLockTable:
    """W writes w.py and two.py; S is sealed on a.py, s.py and doc.md; N is built on S and
    holds a.py; D, which depends on P, writes d.py and two.py; P and X hold nothing.

    Built with the switch on, since only then can N name its edge; then set to *switch*.
    """
    config.early_start.enabled = True
    rig = _Rig(depends={('D', 'P')}, config=config)
    rig.writer('W', 'w.py', 'two.py')
    rig.sealed('S', 'a.py', 's.py', 'doc.md')
    assert rig.built_on('N', 'a.py', on=('S',))
    rig.writer('D', 'd.py', 'two.py')
    rig.claim('P')
    rig.config.early_start.enabled = switch
    return rig.table


@pytest.mark.parametrize('switch', [True, False], ids=['switch-on', 'switch-off'])
@pytest.mark.parametrize('requester', list(GRID_REQUESTERS))
def test_the_acquires_and_the_blocker_views_agree(requester, switch):
    """INV-5: a request names no blocker exactly when its acquire succeeds."""
    config = _config(switch=switch)
    disagreements = []
    for keys in _grid_key_sets(GRID_KEYS):
        named, acquired = _answers(
            _grid_table(config, switch=switch), requester, keys, widening=GRID_REQUESTERS[requester],
        )
        if acquired != (named == []):
            disagreements.append((keys, acquired, named))

    assert disagreements == []


@pytest.mark.parametrize('switch', [True, False], ids=['switch-on', 'switch-off'])
def test_the_grid_reaches_both_answers_for_every_requester(switch):
    """Guards the agreement test above against a grid that only ever says yes or no."""
    config = _config(switch=switch)
    for requester in GRID_REQUESTERS:
        answers = {
            _grid_table(config, switch=switch).blockers(requester, keys) == []
            for keys in _grid_key_sets(GRID_KEYS)
        }
        assert answers == {True, False}, requester
