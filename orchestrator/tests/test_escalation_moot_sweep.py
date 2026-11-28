"""The moot sweep gathers evidence and applies the judge's verdicts (task 3587).

Driven over a real EscalationQueue and EventStore. The evidence ports are a
small in-file fake that records which lookups the sweep asked for.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.escalation_moot_sweep import (
    RESOLUTION_CLASS,
    SWEEP_ROLE,
    MootSweep,
)
from orchestrator.event_store import EventStore, EventType

pytestmark = pytest.mark.asyncio

ALLOWLIST = frozenset({'task_failure', 'stranded_blocked', 'milestone_gate'})


class FakePorts:
    def __init__(
        self,
        statuses: dict[str, str] | None = None,
        *,
        rows: dict[str, dict] | None = None,
        markers: dict[str, str] | None = None,
        live: frozenset[str] = frozenset(),
        successors: frozenset[str] = frozenset(),
        statuses_error: Exception | None = None,
    ) -> None:
        self._statuses = statuses or {}
        self._rows = rows or {}
        self._markers = markers or {}
        self._live = live
        self._successors = successors
        self._statuses_error = statuses_error
        self.calls: dict[str, list[Any]] = {
            'get_statuses': [], 'get_task': [], 'merge_marker': [],
            'workflow_live': [], 'successor_escalation_ids': [],
        }

    async def get_statuses(self, ids: list[str]) -> tuple[dict[str, str], Exception | None]:
        self.calls['get_statuses'].append(sorted(ids))
        if self._statuses_error is not None:
            return {}, self._statuses_error
        return {tid: s for tid, s in self._statuses.items() if tid in ids}, None

    async def get_task(self, task_id: str) -> dict | None:
        self.calls['get_task'].append(task_id)
        return self._rows.get(task_id)

    async def merge_marker(self, task_id: str) -> str | None:
        self.calls['merge_marker'].append(task_id)
        return self._markers.get(task_id)

    def workflow_live(self, task_id: str) -> bool:
        self.calls['workflow_live'].append(task_id)
        return task_id in self._live

    async def successor_escalation_ids(self, ids: Iterable[str]) -> frozenset[str]:
        requested = frozenset(ids)
        self.calls['successor_escalation_ids'].append(requested)
        return self._successors & requested


@pytest.fixture
def queue(tmp_path: Path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'esc')


@pytest.fixture
def event_store(tmp_path: Path) -> EventStore:
    return EventStore(tmp_path / 'runs.db', 'run-test')


def _submit(queue: EscalationQueue, esc_id: str, task_id: str, **overrides: Any) -> Escalation:
    fields: dict[str, Any] = {
        'id': esc_id,
        'task_id': task_id,
        'agent_role': 'orchestrator',
        'severity': 'blocking',
        'category': 'task_failure',
        'summary': f'record {esc_id}',
        'level': 1,
        **overrides,
    }
    record = Escalation(**fields)
    queue.submit(record)
    return record


async def _run(
    queue: EscalationQueue, ports: FakePorts, event_store: EventStore,
    *, excluding: frozenset[str] = frozenset(),
):
    """One pass over the pending queue, less *excluding* (the harness filters
    out records on tasks it recovered this pass)."""
    sweep = MootSweep(
        queue=queue, ports=ports, allowlist=ALLOWLIST, event_store=event_store,
    )
    return await sweep.run([r for r in queue.get_pending() if r.id not in excluding])


def _resolved_events(event_store: EventStore) -> list[dict]:
    return event_store.fetch_events_by_type(EventType.escalation_resolved)


async def test_an_allowlisted_l1_on_a_done_subject_is_closed(queue, event_store):
    _submit(queue, 'esc-100-1', '100')

    result = await _run(queue, FakePorts({'100': 'done'}), event_store)

    assert result.closed == frozenset({'esc-100-1'})
    closed = queue.get('esc-100-1')
    assert closed is not None
    assert closed.status == 'dismissed'
    assert closed.resolved_by == SWEEP_ROLE == 'harness-escalation-revalidation-sweep'
    assert closed.resolution_class == RESOLUTION_CLASS == 'moot-terminal-subject'
    (event,) = _resolved_events(event_store)
    assert event['data'] == {
        'escalation_id': 'esc-100-1',
        'subject_status': 'done',
        'reason': 'terminal-subject',
        'category': 'task_failure',
        'resolution_class': 'moot-terminal-subject',
        'level': 1,
    }


async def test_an_uncovered_l2_on_a_done_subject_is_flagged_once(queue, event_store):
    _submit(queue, 'esc-100-1', '100', level=2, category='design_concern')
    ports = FakePorts({'100': 'done'})

    first = await _run(queue, ports, event_store)
    after_first = queue.get('esc-100-1')
    second = await _run(queue, ports, event_store)
    after_second = queue.get('esc-100-1')

    assert first.flagged == frozenset({'esc-100-1'})
    assert first.closed == frozenset()
    assert after_first is not None and after_second is not None
    assert after_first.status == 'pending'
    assert [a['agent_role'] for a in after_first.amendments] == [SWEEP_ROLE]
    assert after_second.amendments == after_first.amendments
    assert after_second.updated_at == after_first.updated_at
    assert second.closed == frozenset()
    assert _resolved_events(event_store) == []


async def test_a_record_on_a_live_subject_is_untouched(queue, event_store):
    before = _submit(queue, 'esc-100-1', '100', category='design_concern')

    result = await _run(queue, FakePorts({'100': 'in-progress'}), event_store)

    after = queue.get('esc-100-1')
    assert after is not None
    assert (after.status, after.amendments, after.updated_at) == (
        'pending', [], before.updated_at,
    )
    assert (result.closed, result.flagged) == (frozenset(), frozenset())


async def test_a_member_whose_parent_is_filtered_from_the_pass_still_defers(
    queue, event_store,
):
    _submit(queue, 'esc-T-1', 'T')
    _submit(
        queue, 'esc-R-1', 'R', level=2, members=['esc-T-1'], root_cause='one cause',
    )

    result = await _run(
        queue, FakePorts({'T': 'done', 'R': 'in-progress'}), event_store,
        excluding=frozenset({'esc-R-1'}),
    )

    assert (result.closed, result.flagged) == (frozenset(), frozenset())
    assert {r.id for r in queue.get_pending()} == {'esc-T-1', 'esc-R-1'}


async def test_a_record_another_closer_got_first_is_not_claimed(queue, event_store):
    _submit(queue, 'esc-100-1', '100')
    snapshot = queue.get_pending()
    queue.resolve('esc-100-1', 'a human closed it', resolved_by='interactive')
    sweep = MootSweep(
        queue=queue, ports=FakePorts({'100': 'done'}), allowlist=ALLOWLIST,
        event_store=event_store,
    )

    result = await sweep.run(snapshot)

    assert result.closed == frozenset()
    assert _resolved_events(event_store) == []
    closed = queue.get('esc-100-1')
    assert closed is not None
    assert (closed.status, closed.resolved_by) == ('resolved', 'interactive')


async def test_a_failed_status_read_closes_and_flags_nothing(queue, event_store):
    _submit(queue, 'esc-100-1', '100')
    _submit(queue, 'esc-101-1', '101', level=2, category='design_concern')
    ports = FakePorts({'100': 'done', '101': 'done'}, statuses_error=RuntimeError('down'))

    result = await _run(queue, ports, event_store)

    assert (result.closed, result.flagged) == (frozenset(), frozenset())
    assert {r.id for r in queue.get_pending()} == {'esc-100-1', 'esc-101-1'}
    assert all(not r.amendments for r in queue.get_pending())


WATCHER_ROLE = 'escalation-watcher-auto'


def _sweep_details(record: Escalation | None) -> list[str]:
    assert record is not None
    return [a['detail'] for a in record.amendments if a['agent_role'] == SWEEP_ROLE]


class TestFlagIdempotency:
    """The sweep re-states its flag every pass; only a changed flag is recorded."""

    async def test_an_interleaved_writer_does_not_make_the_flag_repeat(
        self, queue, event_store,
    ):
        _submit(queue, 'esc-100-1', '100', level=2, category='design_concern')
        ports = FakePorts({'100': 'done'})

        def watcher_amends() -> None:
            queue.amend(
                'esc-100-1', summary='watcher framing', detail='unchanged',
                agent_role=WATCHER_ROLE,
            )

        results = [await _run(queue, ports, event_store)]
        watcher_amends()
        after_watcher = queue.get('esc-100-1')
        results.append(await _run(queue, ports, event_store))
        watcher_amends()
        results.append(await _run(queue, ports, event_store))

        final = queue.get('esc-100-1')
        assert final is not None and after_watcher is not None
        assert [a['agent_role'] for a in final.amendments] == [SWEEP_ROLE, WATCHER_ROLE]
        assert final.updated_at == after_watcher.updated_at
        assert all(r.flagged == frozenset({'esc-100-1'}) for r in results), (
            'a suppressed write is still a FLAG verdict'
        )

    async def test_a_changed_flag_is_recorded_against_the_sweeps_own_latest(
        self, queue, event_store,
    ):
        for task_id in ('T1', 'T2', 'T3'):
            _submit(queue, f'esc-{task_id}-1', task_id)
        _submit(
            queue, 'esc-T1-2', 'T1', level=2,
            members=['esc-T1-1', 'esc-T2-1', 'esc-T3-1'], root_cause='one cause',
        )
        both_running = {'T1': 'done', 'T2': 'in-progress', 'T3': 'in-progress'}

        def watcher_amends() -> None:
            queue.amend(
                'esc-T1-2', summary='watcher framing', detail='unchanged',
                agent_role=WATCHER_ROLE,
            )

        await _run(queue, FakePorts(both_running), event_store)
        watcher_amends()
        await _run(
            queue, FakePorts({**both_running, 'T2': 'done'}), event_store,
        )
        watcher_amends()
        await _run(queue, FakePorts(both_running), event_store)

        first, second, third = _sweep_details(queue.get('esc-T1-2'))
        assert 'esc-T2-1' in first and 'esc-T3-1' in first
        assert 'esc-T3-1' in second and 'esc-T2-1' not in second
        assert third == first, (
            "X -> Y -> X is new against the sweep's own latest statement, Y"
        )


class TestLandedEvidence:
    async def test_a_landed_branch_with_no_live_workflow_closes(self, queue, event_store):
        _submit(queue, 'esc-100-1', '100')
        ports = FakePorts({'100': 'in-progress'}, markers={'100': 'abc123'})

        result = await _run(queue, ports, event_store)

        assert result.closed == frozenset({'esc-100-1'})
        (event,) = _resolved_events(event_store)
        assert event['data']['subject_status'] == 'landed'

    async def test_a_live_workflow_keeps_its_landed_record(self, queue, event_store):
        _submit(queue, 'esc-100-1', '100')
        ports = FakePorts(
            {'100': 'in-progress'}, markers={'100': 'abc123'}, live=frozenset({'100'}),
        )

        result = await _run(queue, ports, event_store)

        assert result.closed == frozenset()
        assert ports.calls['merge_marker'] == []
        assert [r.id for r in queue.get_pending()] == ['esc-100-1']

    async def test_the_marker_is_read_only_for_running_subjects(self, queue, event_store):
        statuses = {'100': 'done', '101': 'pending', '102': 'cancelled', '103': 'blocked'}
        for task_id in statuses:
            _submit(queue, f'esc-{task_id}-1', task_id, category='design_concern')
        ports = FakePorts(statuses)

        await _run(queue, ports, event_store)

        assert ports.calls['merge_marker'] == ['103']


class TestInfoSuccessors:
    async def test_a_successor_owned_info_l1_on_a_done_subject_closes(
        self, queue, event_store,
    ):
        _submit(queue, 'esc-100-1', '100', severity='info', category='design_concern')
        ports = FakePorts({'100': 'done'}, successors=frozenset({'esc-100-1'}))

        result = await _run(queue, ports, event_store)

        assert result.closed == frozenset({'esc-100-1'})

    async def test_the_successor_lookup_is_only_for_info_on_terminal_subjects(
        self, queue, event_store,
    ):
        _submit(queue, 'esc-100-1', '100', severity='info', category='design_concern')
        _submit(queue, 'esc-101-1', '101', severity='info', category='design_concern')
        _submit(queue, 'esc-102-1', '102', category='design_concern')
        ports = FakePorts({'100': 'cancelled', '101': 'in-progress', '102': 'done'})

        await _run(queue, ports, event_store)

        assert ports.calls['successor_escalation_ids'] == [frozenset({'esc-100-1'})]

    @pytest.mark.parametrize(
        'excluding', [frozenset(), frozenset({'esc-101-1'})],
        ids=['member-in-the-pass', 'member-filtered-from-the-pass'],
    )
    async def test_an_allowlisted_cluster_with_a_successor_owned_info_member_closes(
        self, queue, event_store, excluding,
    ):
        _submit(queue, 'esc-101-1', '101', severity='info', category='design_concern')
        _submit(
            queue, 'esc-100-2', '100', level=2, members=['esc-101-1'],
            root_cause='one cause',
        )
        ports = FakePorts(
            {'100': 'done', '101': 'done'}, successors=frozenset({'esc-101-1'}),
        )

        result = await _run(queue, ports, event_store, excluding=excluding)

        assert result.closed == frozenset({'esc-100-2'})
        closed = queue.get('esc-100-2')
        assert closed is not None and closed.status == 'dismissed'
        assert any('esc-101-1' in ids for ids in ports.calls['successor_escalation_ids'])


async def test_a_co_parent_orphan_is_closed_naming_its_sibling(queue, event_store):
    _submit(queue, 'esc-3713-9', '3713', category='design_concern')
    _submit(
        queue, 'esc-3713-10', '3713', level=2, category='design_concern',
        members=['esc-3713-9'], root_cause='cause one',
    )
    _submit(
        queue, 'esc-3713-12', '3713', level=2, category='design_concern',
        members=['esc-3713-9'], root_cause='cause two',
    )
    queue.resolve('esc-3713-10', 'fixed', dismiss=True, resolution_class='benign')

    result = await _run(queue, FakePorts({'3713': 'in-progress'}), event_store)

    assert result.closed == frozenset({'esc-3713-12'})
    orphan = queue.get('esc-3713-12')
    assert orphan is not None
    assert orphan.status == 'dismissed'
    assert orphan.resolution is not None and 'esc-3713-10' in orphan.resolution
    (event,) = _resolved_events(event_store)
    assert event['data']['reason'] == 'coparent-orphan'
    assert event['data']['level'] == 2


async def test_a_cluster_with_a_member_on_a_live_task_stays_open(queue, event_store):
    _submit(queue, 'esc-T1-1', 'T1')
    _submit(queue, 'esc-T2-1', 'T2')
    _submit(
        queue, 'esc-T1-2', 'T1', level=2, members=['esc-T1-1', 'esc-T2-1'],
        root_cause='one cause',
    )

    result = await _run(queue, FakePorts({'T1': 'done', 'T2': 'in-progress'}), event_store)

    assert result.closed == frozenset()
    assert result.flagged == frozenset({'esc-T1-2'})
    assert {r.id for r in queue.get_pending()} == {'esc-T1-1', 'esc-T2-1', 'esc-T1-2'}
    flagged = queue.get('esc-T1-2')
    assert flagged is not None
    (amendment,) = flagged.amendments
    assert 'esc-T2-1' in amendment['detail']
