"""The one task snapshot unit — ``dashboard.data.task_snapshot``.

Every test here drives the unit through its PUBLIC seam: the canned
fused-memory substrate (``tests/_canned_mcp.py``) is patched at
``dashboard.data.tasks.mcp_tool_call`` (a public name), so the real
``fetch_tasks`` / ``fetch_statuses`` / cache / fan-out path runs underneath
and no private name is reached into.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections import Counter
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
import pytest
from _canned_mcp import CannedMCP, _raw_row, is_metadata_projection
from shared.process_identity import Liveness, ProcessIdentity, capture
from shared.task_deferral import (
    CarriedByDeferral,
    HeldBySessionDeferral,
    PlanningDeferral,
    record_to_json,
)

NOW = datetime(2026, 9, 20, 12, 0, 0, tzinfo=UTC)
"""The one injected instant every test stamps against.

Resolved by the caller and threaded in, never read from a clock here: the
whole point of the envelope is that ``as_of`` names the instant a payload was
measured, and a test that cannot say what that instant is cannot check it.
"""


# ---------------------------------------------------------------------------
# TestCannedMCP — the shared substrate's fidelity (task 5587 pre-1)
# ---------------------------------------------------------------------------


class TestCannedMCP:
    """The emulation's own fidelity, since every test above it rests on it."""

    async def test_paged_statuses_carry_the_five_key_envelope(self):
        canned = CannedMCP(status_map={i: 'done' for i in range(1, 6)},
                           status_page_size=2)
        page = await canned(None, 'u', 'get_statuses',
                            {'project_root': '/p', 'page_size': 2, 'offset': 0})

        assert page['pagination'] == {
            'total': 5, 'offset': 0, 'page_size': 2, 'returned': 2, 'has_more': True,
        }
        assert page['statuses'] == {'1': 'done', '2': 'done'}

    async def test_returned_reports_what_was_served_and_page_size_what_was_asked(self):
        """The case that separates advancing by SERVED from advancing by requested.

        ``returned`` carries the served count and ``page_size`` echoes the
        request, because that is what ``_pagination_meta`` emits. A fake that
        put the served count in ``page_size`` would model the load-bearing
        field backwards, and a walker keyed on it would pass here and skip
        entries against the real server.
        """
        canned = CannedMCP(status_map={i: 'done' for i in range(1, 6)},
                           status_page_size=4, short_page_by=1)
        page = await canned(None, 'u', 'get_statuses',
                            {'project_root': '/p', 'page_size': 4, 'offset': 0})

        assert page['pagination']['returned'] == 3, 'served'
        assert page['pagination']['page_size'] == 4, 'requested, echoed verbatim'
        assert len(page['statuses']) == 3
        assert page['pagination']['has_more'] is True

    async def test_no_page_size_configured_means_no_pagination_key(self):
        """The absence of the key is the substrate's spelling of COMPLETE."""
        canned = CannedMCP(status_map={1: 'done', 2: 'pending'})
        page = await canned(None, 'u', 'get_statuses', {'project_root': '/p'})

        assert 'pagination' not in page
        assert page['statuses'] == {'1': 'done', '2': 'pending'}

    async def test_an_injected_failure_raises_read_timeout(self):
        canned = CannedMCP(status_map={1: 'done'})
        canned.fail_when = lambda call: call['tool'] == 'get_statuses'

        with pytest.raises(httpx.ReadTimeout):
            await canned(None, 'u', 'get_statuses', {'project_root': '/p'})

    async def test_get_tasks_filters_then_slices_by_ascending_id(self):
        canned = CannedMCP(rows=[_raw_row(i, 'done' if i % 2 else 'pending')
                                 for i in range(1, 8)])
        page = await canned(None, 'u', 'get_tasks',
                            {'project_root': '/p', 'statuses': ['done'],
                             'page_size': 2, 'offset': 1})

        assert [row['id'] for row in page['tasks']] == ['3', '5']

    def test_a_metadata_projection_names_only_id_status_and_metadata_keys(self):
        assert is_metadata_projection({'fields': ['id', 'metadata.prd_path']})
        assert is_metadata_projection({'fields': ['metadata.prd_path']})
        assert is_metadata_projection({'fields': ['id', 'status', 'metadata.prd_path']})
        assert not is_metadata_projection({'fields': ['id', 'title', 'metadata.files']})
        assert not is_metadata_projection(
            {'fields': ['id', 'status', 'title', 'metadata.files']},
        )
        assert not is_metadata_projection({'project_root': '/p'})
        assert not is_metadata_projection({'fields': None})

    async def test_a_lineage_projection_carries_each_rows_status(self):
        canned = CannedMCP(rows=[
            _raw_row(1, 'pending', metadata={'prd_path': 'plans/a.md', 'files': ['x']}),
            _raw_row(2, 'done'),
        ])
        answer = await canned(None, 'u', 'get_tasks', {
            'project_root': '/p', 'fields': ['id', 'status', 'metadata.prd_path'],
        })

        assert answer['tasks'] == [
            {'id': '1', 'status': 'pending', 'metadata': {'prd_path': 'plans/a.md'}},
            {'id': '2', 'status': 'done', 'metadata': {}},
        ]

    async def test_status_counts_tally_the_status_map_as_fused_memory_does(self):
        """``tools.py::get_status_counts``: a status nobody is in is absent."""
        canned = CannedMCP(status_map={1: 'done', 2: 'done', 3: 'pending', 4: 'unknown'})
        answer = await canned(None, 'u', 'get_status_counts', {'project_root': '/p'})

        assert answer == {'counts': {'done': 2, 'pending': 1, 'unknown': 1}, 'total': 4}

    async def test_an_injected_failure_can_target_the_count_read(self):
        canned = CannedMCP(status_map={1: 'done'})
        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'

        with pytest.raises(httpx.ReadTimeout):
            await canned(None, 'u', 'get_status_counts', {'project_root': '/p'})
        assert (await canned(None, 'u', 'get_statuses', {'project_root': '/p'}))['statuses']

    async def test_statuses_by_ids_serve_only_named_ids_it_holds(self):
        canned = CannedMCP(status_map={1: 'done', 2: 'pending', 3: 'review'})
        answer = await canned(None, 'u', 'get_statuses',
                              {'project_root': '/p', 'ids': ['3', '1', '99']})

        assert answer == {'statuses': {'1': 'done', '3': 'review'}}

    async def test_statuses_by_ids_page_the_filtered_map(self):
        canned = CannedMCP(status_map={i: 'done' for i in range(1, 11)},
                           status_page_size=2)
        args = {'project_root': '/p', 'ids': ['2', '4', '6', '99'], 'page_size': 2}
        first = await canned(None, 'u', 'get_statuses', {**args, 'offset': 0})
        second = await canned(None, 'u', 'get_statuses', {**args, 'offset': 2})

        assert first['statuses'] == {'2': 'done', '4': 'done'}
        assert first['pagination'] == {
            'total': 3, 'offset': 0, 'page_size': 2, 'returned': 2, 'has_more': True,
        }
        assert second['statuses'] == {'6': 'done'}
        assert second['pagination']['has_more'] is False

    async def test_the_metadata_projection_delay_spares_a_row_projection(self):
        canned = CannedMCP(rows=[_raw_row(1, 'pending')], metadata_projection_delay=10.0)
        assert canned.metadata_projection_delay == 10.0

        rows = await asyncio.wait_for(
            canned(None, 'u', 'get_tasks', {'project_root': '/p', 'fields': ['id', 'title']}),
            0.5,
        )
        assert rows['tasks'] == [{'id': '1', 'title': 'task 1'}]

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                canned(None, 'u', 'get_tasks',
                       {'project_root': '/p', 'fields': ['id', 'metadata.prd_path']}),
                0.5,
            )

    @staticmethod
    def _audited_row():
        return _raw_row(1, 'pending', description='prose',
                        metadata={'files': ['a.py'], 'routing': {'model': 'm'}})

    async def test_the_audit_records_reads_of_keys_the_projection_omitted(self):
        canned = CannedMCP(rows=[self._audited_row(), _raw_row(2, 'done')])
        canned.audit_projection = True

        answer = await canned(None, 'u', 'get_tasks',
                              {'project_root': '/p', 'statuses': ['pending'],
                               'fields': ['id', 'metadata.files']})
        [row] = answer['tasks']
        assert row['metadata']['routing'] == {'model': 'm'}, 'served unprojected'
        canned.unprojected_reads.clear()

        row.get('id')
        _ = row['metadata']['files']
        assert canned.unprojected_reads == set(), 'projected keys are not recorded'

        row.get('title')
        _ = row['description']
        _ = 'title' in row
        row['metadata'].get('routing')
        assert canned.unprojected_reads == {'title', 'description', 'metadata.routing'}

    async def test_the_audit_ignores_the_substrates_own_filtering(self):
        canned = CannedMCP(rows=[self._audited_row(), _raw_row(2, 'done')])
        canned.audit_projection = True

        await canned(None, 'u', 'get_tasks',
                     {'project_root': '/p', 'statuses': ['pending'], 'page_size': 5,
                      'offset': 0, 'fields': ['id']})

        assert canned.unprojected_reads == set()

    async def test_the_audit_records_nothing_on_an_unprojected_read(self):
        canned = CannedMCP(rows=[self._audited_row()])
        canned.audit_projection = True

        [row] = (await canned(None, 'u', 'get_tasks', {'project_root': '/p'}))['tasks']
        row.get('title')
        _ = row['description']
        row['metadata'].get('routing')

        assert canned.unprojected_reads == set()

    async def test_without_the_audit_a_projected_read_is_plainly_projected(self):
        canned = CannedMCP(rows=[self._audited_row()])
        assert canned.audit_projection is False

        [row] = (await canned(None, 'u', 'get_tasks',
                              {'project_root': '/p', 'fields': ['id', 'metadata.files']}))['tasks']

        assert row == {'id': '1', 'metadata': {'files': ['a.py']}}
        assert type(row) is dict

    @pytest.mark.parametrize('audit', [False, True])
    @pytest.mark.parametrize('refused', [
        'complexity', 'metadata.delivered-checks', 'metadata.', 'metadata.a.b', 7,
    ])
    async def test_a_field_the_server_refuses_fails_the_whole_read(self, refused, audit):
        canned = CannedMCP(rows=[_raw_row(1, 'pending')])
        canned.audit_projection = audit

        answer = await canned(None, 'u', 'get_tasks',
                              {'project_root': '/p', 'fields': ['id', 'title', refused]})

        assert 'tasks' not in answer
        assert answer['error_type'] == 'ValidationError'
        assert answer['field'] == refused
        assert 'metadata.<key>' in answer['allowed']

    async def test_fields_that_are_not_a_list_are_refused_whole(self):
        canned = CannedMCP(rows=[_raw_row(1, 'pending')])

        answer = await canned(None, 'u', 'get_tasks', {'project_root': '/p', 'fields': 'title'})

        assert answer['error_type'] == 'ValidationError'
        assert answer['field'] == 'title'

    async def test_every_row_key_and_a_well_formed_metadata_key_are_accepted(self):
        canned = CannedMCP(rows=[_raw_row(1, 'pending')])
        row_keys = ['id', 'title', 'description', 'details', 'testStrategy', 'status',
                    'dependencies', 'priority', 'subtasks', 'updatedAt', 'metadata',
                    'claimant_run_id', 'heartbeat_at', 'candidate_key',
                    'created_at', 'created_at_source']

        answer = await canned(None, 'u', 'get_tasks',
                              {'project_root': '/p', 'fields': [*row_keys, 'metadata.x_Key_2']})

        assert [row['id'] for row in answer['tasks']] == ['1']


# ---------------------------------------------------------------------------
# TestAcquireSnapshotHappyPath — one unit, two halves, one TTL (step-3)
# ---------------------------------------------------------------------------


ALL_NINE = (
    (1, 'in-progress'), (2, 'blocked'), (3, 'merge-deferred'), (4, 'review'),
    (5, 'infra-hold'), (6, 'pending'), (7, 'deferred'), (8, 'done'),
    (9, 'cancelled'),
)
"""One id per ``TaskStatus`` member, so every census bucket is exercised."""


def _tree(pairs=ALL_NINE, overrides=None):
    """A ``(rows, status_map)`` pair agreeing with each other by construction.

    *overrides* maps a task id to extra raw-row fields, for the claimant
    columns the strand split reads.
    """
    extra = overrides or {}
    rows = [_raw_row(tid, status, **extra.get(tid, {})) for tid, status in pairs]
    return rows, {tid: status for tid, status in pairs}


@pytest.fixture()
def project_root(tmp_path):
    root = tmp_path / 'dark-factory'
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture(autouse=True)
def _isolate_caches():
    """The unit cache may not cross a test."""
    import dashboard.data.task_snapshot as snapshot_mod

    snapshot_mod.clear_snapshot_cache()
    yield
    snapshot_mod.clear_snapshot_cache()


class TestAcquireSnapshotHappyPath:
    """The unit measures both halves, stamps them, and tells you how they relate.

    Driven end to end through ``mcp_tool_call``, so the real ``fetch_tasks`` /
    ``fetch_statuses`` / fan-out path runs underneath every assertion.
    """

    @staticmethod
    async def _acquire(canned, client, config, root, *, now):
        from dashboard.data.task_snapshot import acquire_snapshot

        with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
            return await acquire_snapshot(client, config, root, now=now)

    async def test_the_census_is_a_fresh_datum_stamped_with_the_injected_now(
        self, project_root, dashboard_config, dummy_client
    ):
        """(a) A ``Datum[TaskCensus]``, tz-aware, at the caller's own instant."""
        from dashboard.data.census import TaskView, census_from_counts
        from dashboard.data.datum import DatumState

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        census = snapshot.census
        assert census.state is DatumState.FRESH
        assert census.as_of == NOW and NOW.utcoffset() is not None
        tally = census.value
        assert tally == census_from_counts(Counter(status_map.values()))
        assert tally is not None
        assert len(tally.counts) == 9, 'every bucket present, none absent'
        assert sum(tally.counts.values()) == tally.total
        assert sum(tally.views.values()) == tally.total
        assert tally.sub_views[TaskView.RUNNING] <= tally.views[TaskView.IN_FLIGHT]
        assert tally.views[TaskView.IN_FLIGHT] == 5, (
            'review and infra-hold belong to in_flight, which the retired '
            f'five-member _ACTIVE_STATUSES omitted: {tally.views}'
        )

    async def test_the_row_read_asks_for_every_active_status(
        self, project_root, dashboard_config, dummy_client
    ):
        """(b) All seven of ``shared.task_statuses.ACTIVE``, review and infra-hold included."""
        from shared.task_statuses import ACTIVE

        from dashboard.data.datum import DatumState

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        requested = [call['args'].get('statuses')
                     for call in canned.calls_to('get_tasks')]
        assert requested == [sorted(ACTIVE)], (
            f'the row read must ask for exactly the active vocabulary, got {requested}'
        )
        assert len(sorted(ACTIVE)) == 7
        assert snapshot.rows.state is DatumState.FRESH
        assert snapshot.rows.value is not None
        assert {row['id'] for row in snapshot.rows.value} == {1, 2, 3, 4, 5, 6, 7}

    async def test_the_live_stranded_split_counts_the_rows_not_the_census(
        self, project_root, dashboard_config, dummy_client
    ):
        """(c) Partitioned by ``tasks.task_is_stranded``, over the ROWS.

        The census counts a POPULATION; the split needs the claimant columns,
        which only the rows carry. Deriving it from the census would have to
        invent them.
        """
        from dashboard.data.census import TaskView

        beating = NOW.isoformat()
        stale = (NOW - timedelta(hours=2)).isoformat()
        rows, status_map = _tree(
            pairs=((1, 'in-progress'), (2, 'in-progress'), (6, 'pending')),
            overrides={
                1: {'claimant_run_id': 'run-1/sess-1/pid=42', 'heartbeat_at': beating},
                2: {'claimant_run_id': 'run-2/sess-2/pid=43', 'heartbeat_at': stale},
            },
        )
        # A THIRD in-progress id the map knows about and the rows do not, so
        # the split cannot pass by coincidentally agreeing with the census.
        status_map[99] = 'in-progress'
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config,
                                       project_root, now=NOW)

        assert snapshot.in_progress_live == 1, 'the beating heartbeat'
        assert snapshot.in_progress_stranded == 1, 'the two-hour-old one'
        assert snapshot.rows.value is not None
        assert len([r for r in snapshot.rows.value
                    if r['status'] == 'in-progress']) == 2
        assert snapshot.census.value is not None
        assert snapshot.census.value.sub_views[TaskView.RUNNING] == 3, (
            'the census counts a population the rows do not carry, which is '
            'why the split may not be derived from it'
        )

    async def test_skew_is_the_measured_gap_between_the_two_halves(
        self, project_root, dashboard_config, dummy_client
    ):
        """(d) A non-negative int, or None when a half was never measured."""
        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        census_at, rows_at = snapshot.census.as_of, snapshot.rows.as_of
        assert census_at is not None and rows_at is not None
        assert snapshot.skew_seconds == int(
            abs((census_at - rows_at).total_seconds())
        ) == 0, 'both halves share the one injected instant'

        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'
        import dashboard.data.task_snapshot as snapshot_mod
        snapshot_mod.clear_snapshot_cache()
        degraded = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        assert degraded.census.as_of is None
        assert degraded.skew_seconds is None, (
            'a gap between one measured instant and no instant is not zero'
        )

    async def test_both_halves_validate_against_a_served_at_inside_the_bound(
        self, project_root, dashboard_config, dummy_client
    ):
        """(e) Fresh up to the declared bound, and a contract error past it.

        The bound is twice the unit's own refresh TTL, because a unit served
        from that cache at age 14.9 s is legitimately fresh by its producer's
        contract — a tighter bound would make the access layer raise on its
        own correct output.
        """
        from dashboard.data.datum import DatumContractError, DatumInvariant, validate_datum
        from dashboard.data.task_snapshot import FRESHNESS_BOUND_SECONDS, SNAPSHOT_TTL_SECONDS

        assert FRESHNESS_BOUND_SECONDS == 2 * SNAPSHOT_TTL_SECONDS

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        at_the_bound = NOW + timedelta(seconds=FRESHNESS_BOUND_SECONDS)
        validate_datum(snapshot.census, at_the_bound)
        validate_datum(snapshot.rows, at_the_bound)

        with pytest.raises(DatumContractError) as raised:
            validate_datum(snapshot.census, at_the_bound + timedelta(seconds=1))
        assert raised.value.invariant is DatumInvariant.FRESHNESS_BOUND

    async def test_a_unit_served_past_its_bound_is_stale_not_a_contract_break(
        self, project_root, dashboard_config, dummy_client
    ):
        """``as_served`` ages a cached unit at the instant a payload serves it.

        A unit shared through the cache can be served later than its bound: it
        sits in the cache for up to the TTL and then waits out the reading
        render's own fan-out. That is a stale value, the same one at the same
        ``as_of``, and it must reach the validator saying so.
        """
        from dashboard.data.datum import DatumState, validate_datum
        from dashboard.data.task_snapshot import (
            FRESHNESS_BOUND_SECONDS,
            SnapshotHealth,
            as_served,
            classify,
        )

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        within = NOW + timedelta(seconds=FRESHNESS_BOUND_SECONDS)
        assert as_served(snapshot, within) == snapshot

        late = within + timedelta(seconds=5)
        served = as_served(snapshot, late)
        for half in (served.census, served.rows):
            validate_datum(half, late)
            assert half.state is DatumState.STALE
            assert half.as_of == NOW
            assert f'{FRESHNESS_BOUND_SECONDS}s freshness bound' in (half.reason or '')
        assert served.census.value == snapshot.census.value
        assert served.rows.value == snapshot.rows.value
        assert classify(served) is SnapshotHealth.COUNT_STALE, (
            'a measured census with an age is count-stale whatever the rows '
            'show, and the count-stale copy makes no claim about the rows'
        )

    async def test_to_wire_emits_the_contract_keys_and_not_the_raw_map(
        self, project_root, dashboard_config, dummy_client
    ):
        """(f) The referenced statuses are the unit's raw material, not part of its wire shape.

        ``_resolve_deps`` needs them in-process as its only bounded source for
        a dependency outside the fetched rows, so they live on the record and
        stop at the wire.
        """
        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        wire = snapshot.to_wire()
        assert set(wire) == {
            'census', 'rows', 'in_progress_live', 'in_progress_stranded',
            'skew_seconds',
        }
        assert snapshot.referenced_statuses == {}, 'measured, and reachable in-process'
        assert not {'status_map', 'referenced_statuses'} & set(wire)

        census_wire = wire['census']
        assert isinstance(census_wire, dict)
        rendered = census_wire['value']
        assert isinstance(rendered, dict)
        assert set(rendered) == {'counts', 'total', 'views', 'sub_views'}
        assert rendered['counts']['infra-hold'] == 1, (
            f'plain-string keys, not enum members: {rendered["counts"]}'
        )
        rows_wire = wire['rows']
        assert isinstance(rows_wire, dict)
        assert isinstance(rows_wire['value'], list)

    async def test_the_unit_holds_the_raw_rows_the_shaper_reads(
        self, project_root, dashboard_config, dummy_client
    ):
        """(f2) The unit's ``rows.value`` is raw material, not the wire's ``TaskRow`` list.

        The unit is what the 15 s cache holds, and each render shapes its rows
        again, so it keeps the raw integer ids, ``dependencies`` and
        ``metadata`` that shaping reads. The wire gets the shaped rows because
        ``collect_tasks_with_counts`` swaps them into the copy it returns. It
        never shapes the cached unit itself.
        """
        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        assert snapshot.rows.value is not None
        for row in snapshot.rows.value:
            assert isinstance(row['id'], int), row
            assert {'dependencies', 'metadata'} <= set(row), sorted(row)

    async def test_one_unit_one_ttl_and_an_uncached_row_read(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(g) The unit owns the only TTL on this path.

        Inside it, nothing is read at all. Past it, BOTH halves are re-read
        live, so neither can be older than the ``as_of`` this unit is about to
        stamp on it.
        """
        import dashboard.data.task_snapshot as snapshot_mod

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)

        first = await self._acquire(canned, dummy_client, dashboard_config, project_root, now=NOW)
        calls_after_first = len(canned.calls)
        second = await self._acquire(canned, dummy_client, dashboard_config, project_root, now=NOW)

        assert second is first, 'the second acquisition must be the same unit'
        assert len(canned.calls) == calls_after_first, (
            f'a warm unit issues no MCP call, got {canned.calls[calls_after_first:]}'
        )

        # Past the unit TTL.
        monkeypatch.setattr(snapshot_mod, 'SNAPSHOT_TTL_SECONDS', 0.0)
        later = NOW + timedelta(seconds=16)
        third = await self._acquire(canned, dummy_client, dashboard_config, project_root, now=later)

        assert third is not first
        assert third.rows.as_of == later and third.census.as_of == later
        assert len(canned.calls_to('get_tasks')) == 2, (
            'the row read must be uncached, so the unit never stamps an as_of '
            'newer than the rows it stamps'
        )
        assert len(canned.calls_to('get_status_counts')) == 2

    async def test_a_vocabulary_drift_degrades_the_census_and_spares_the_rows(
        self, project_root, dashboard_config, dummy_client
    ):
        """(h) The census carries the error verbatim; the rows stay measured.

        ``build_census`` refuses an off-vocabulary value rather than dropping
        the row, and this layer is where that refusal becomes visible instead
        of fatal.
        """
        from dashboard.data.census import CensusVocabularyError, census_from_counts
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotHealth, classify

        rows, status_map = _tree()
        status_map[6] = 'not-a-status'
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        assert snapshot.census.state is not DatumState.FRESH
        with pytest.raises(CensusVocabularyError) as raised:
            census_from_counts(Counter(status_map.values()))
        assert snapshot.census.reason == str(raised.value), (
            'the producer\'s message must cross verbatim, not be reworded: '
            f'{snapshot.census.reason!r}'
        )
        assert snapshot.rows.state is DatumState.FRESH
        assert classify(snapshot) is SnapshotHealth.COUNT_UNKNOWN, (
            'a first read has no last good census to serve, so its count is unknown'
        )


# ---------------------------------------------------------------------------
# TestSnapshotDegradation — last-good, stale, unknown (step-5, sketch #13)
# ---------------------------------------------------------------------------


class TestSnapshotDegradation:
    """A failed refresh serves the PREVIOUS value, aged and explained.

    The fabricated zero is the failure this envelope exists to remove, so the
    three outcomes are kept distinct at every step: a value measured now
    (``fresh``), a value measured earlier and known to be old (``stale``), and
    no value at all (``unknown``). None of them is ever a zero.
    """

    @staticmethod
    async def _acquire(canned, client, config, root, *, now):
        from dashboard.data.task_snapshot import acquire_snapshot

        with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
            return await acquire_snapshot(client, config, root, now=now)

    @staticmethod
    def _expire_unit(monkeypatch):
        """Retire the cached unit without touching the last-good store."""
        import dashboard.data.task_snapshot as snapshot_mod

        monkeypatch.setattr(snapshot_mod, 'SNAPSHOT_TTL_SECONDS', 0.0)

    async def test_a_cold_failure_is_unknown_and_never_a_zero_census(
        self, project_root, dashboard_config, dummy_client
    ):
        """(a) Nothing was ever measured, so nothing is reported as measured."""
        from dashboard.data.datum import DatumState

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: True

        snapshot = await self._acquire(canned, dummy_client, dashboard_config,
                                       project_root, now=NOW)

        for half in (snapshot.census, snapshot.rows):
            assert half.state is DatumState.UNKNOWN
            assert half.value is None and half.as_of is None
            assert (half.reason or '').strip(), 'an unknown datum must say why'
        assert snapshot.skew_seconds is None
        assert snapshot.in_progress_live is None
        assert snapshot.in_progress_stranded is None

    async def test_a_failed_count_read_serves_the_previous_census_as_stale(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(b) The badge ages, the rows do not, and the reason is verbatim."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotHealth, classify

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        good = await self._acquire(canned, dummy_client, dashboard_config,
                                   project_root, now=NOW)

        self._expire_unit(monkeypatch)
        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'
        later = NOW + timedelta(seconds=20)
        degraded = await self._acquire(canned, dummy_client, dashboard_config,
                                       project_root, now=later)

        assert degraded.census.state is DatumState.STALE
        assert degraded.census.value == good.census.value, 'the PREVIOUS census'
        assert degraded.census.as_of == NOW, (
            'a stale datum keeps the instant it was measured, so its badge ages'
        )
        assert 'ReadTimeout: canned get_status_counts' in (degraded.census.reason or ''), (
            'the fan-out\'s own marker text must cross verbatim, not a reworded '
            f'copy: {degraded.census.reason!r}'
        )
        assert degraded.rows.state is DatumState.FRESH
        assert degraded.rows.as_of == later
        assert degraded.skew_seconds == 20, 'the real gap, now that there is one'
        assert classify(degraded) is SnapshotHealth.COUNT_STALE, (
            'a census serving its last good value is not an unknown count'
        )

    async def test_recovery_returns_the_census_to_fresh(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(c) A stale badge is not a latch."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotHealth, classify

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        await self._acquire(canned, dummy_client, dashboard_config,
                            project_root, now=NOW)

        self._expire_unit(monkeypatch)
        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'
        await self._acquire(canned, dummy_client, dashboard_config,
                            project_root, now=NOW + timedelta(seconds=20))

        canned.fail_when = lambda call: False
        recovered_at = NOW + timedelta(seconds=40)
        recovered = await self._acquire(canned, dummy_client, dashboard_config,
                                        project_root, now=recovered_at)

        assert recovered.census.state is DatumState.FRESH
        assert recovered.census.as_of == recovered_at
        assert recovered.census.reason is None
        assert recovered.skew_seconds == 0
        assert classify(recovered) is SnapshotHealth.OK

    async def test_failed_rows_keep_their_split_judged_at_their_own_instant(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(d) The mirror case — and the split ages with the rows, not the clock.

        A heartbeat beating at the instant the rows were measured was LIVE at
        that instant. Re-judging it against a later clock would manufacture a
        strand that never happened; the rows' own ``as_of`` is what discloses
        how old the claim is.
        """
        from dashboard.data.datum import DatumState

        rows, status_map = _tree(
            pairs=((1, 'in-progress'), (6, 'pending')),
            overrides={1: {'claimant_run_id': 'run-1/sess-1/pid=42',
                           'heartbeat_at': NOW.isoformat()}},
        )
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        good = await self._acquire(canned, dummy_client, dashboard_config,
                                   project_root, now=NOW)
        assert (good.in_progress_live, good.in_progress_stranded) == (1, 0)

        self._expire_unit(monkeypatch)
        canned.fail_when = lambda call: call['tool'] == 'get_tasks'
        much_later = NOW + timedelta(hours=1)
        degraded = await self._acquire(canned, dummy_client, dashboard_config,
                                       project_root, now=much_later)

        assert degraded.rows.state is DatumState.STALE
        assert degraded.rows.value == good.rows.value
        assert degraded.rows.as_of == NOW
        assert degraded.census.state is DatumState.FRESH
        assert (degraded.in_progress_live, degraded.in_progress_stranded) == (1, 0), (
            'the split reports what the stale rows measured, never a zero and '
            'never a strand invented by the passage of time'
        )

    async def test_the_last_good_store_does_not_rescue_another_root(
        self, project_root, dashboard_config, dummy_client, tmp_path
    ):
        """(e) Both halves fail with no prior value FOR THIS ROOT."""
        from dashboard.config import DashboardConfig
        from dashboard.data.datum import DatumState

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        await self._acquire(canned, dummy_client, dashboard_config,
                            project_root, now=NOW)

        other = tmp_path / 'other-project'
        other.mkdir(parents=True, exist_ok=True)
        canned.fail_when = lambda call: call['args'].get('project_root') == str(other)
        starved = await self._acquire(
            canned, dummy_client, DashboardConfig(project_root=other), other, now=NOW,
        )

        for half in (starved.census, starved.rows):
            assert half.state is DatumState.UNKNOWN, (
                "one root's last good must never be served for another"
            )
            assert (half.reason or '').strip()

    async def test_a_last_good_past_retention_degrades_to_unknown(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(f) Staleness is bounded: past the bound it is no longer evidence."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import (
            _RETENTION_BOUND_SECONDS,
            SnapshotHealth,
            classify,
        )

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        await self._acquire(canned, dummy_client, dashboard_config,
                            project_root, now=NOW)

        self._expire_unit(monkeypatch)
        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'
        past_retention = NOW + timedelta(seconds=_RETENTION_BOUND_SECONDS + 1)
        expired = await self._acquire(canned, dummy_client, dashboard_config,
                                      project_root, now=past_retention)

        assert expired.census.state is DatumState.UNKNOWN
        assert expired.census.value is None and expired.census.as_of is None
        assert str(_RETENTION_BOUND_SECONDS) in (expired.census.reason or ''), (
            'the reason must name the bound that disqualified the last good: '
            f'{expired.census.reason!r}'
        )
        assert expired.rows.state is DatumState.FRESH
        assert classify(expired) is SnapshotHealth.COUNT_UNKNOWN, (
            'with no last good left to serve, the count has no value: unknown, not stale'
        )

    async def test_a_budget_expiry_and_a_read_failure_are_different_kinds(
        self, project_root, dashboard_config, dummy_client, monkeypatch
    ):
        """(g) Structured, so the banner routing never parses a message.

        Offline means a read demonstrably failed; degraded means this process
        ran out of budget and the server may be perfectly healthy. Rendering
        them identically is what made the 2026-07-30 event get misdiagnosed.
        """
        import dashboard.data.task_snapshot as snapshot_mod
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotFailure

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: call['tool'] == 'get_tasks'
        unreachable = await self._acquire(canned, dummy_client, dashboard_config,
                                          project_root, now=NOW)

        assert unreachable.failure is SnapshotFailure.UNREACHABLE
        assert unreachable.rows.state is not DatumState.FRESH

        snapshot_mod.clear_snapshot_cache()
        monkeypatch.setattr(snapshot_mod, 'PER_CALL_TIMEOUT', 0.01)
        slow = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)

        async def _slow_rows(client, url, tool, args, **kwargs):
            if tool == 'get_tasks':
                await asyncio.sleep(0.5)
            return await slow(client, url, tool, args, **kwargs)

        starved = await self._acquire(_slow_rows, dummy_client, dashboard_config,
                                      project_root, now=NOW)

        assert starved.failure is SnapshotFailure.BUDGET
        assert starved.rows.state is not DatumState.FRESH
        assert starved.failure is not unreachable.failure

    async def test_a_failed_unit_is_itself_held_for_the_ttl(
        self, project_root, dashboard_config, dummy_client
    ):
        """(h) Retry suppression, replacing the negative cache this path lost.

        A wedged root costs one attempt per TTL rather than one per 3 s poll.
        The price is up to a TTL of recovery latency, which is deliberate.
        """
        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: True

        first = await self._acquire(canned, dummy_client, dashboard_config,
                                    project_root, now=NOW)
        attempts = len(canned.calls)
        second = await self._acquire(canned, dummy_client, dashboard_config,
                                     project_root, now=NOW + timedelta(seconds=1))

        assert second is first
        assert len(canned.calls) == attempts, (
            f'a failed unit must be held for the TTL, got '
            f'{canned.calls[attempts:]}'
        )

    async def test_an_unmeasured_unit_ages_its_census_but_holds_no_rows(
        self, project_root, dashboard_config, dummy_client
    ):
        """(i) A root the caller never reached keeps its last census, aged, and no rows.

        The census is a count, so the last good one is still evidence about
        this root. The rows are different. The caller pairs every unit with the
        rows IT shaped this render, and it shaped none for a root it never
        reached. So a last-good row list here can only reach the wire unshaped,
        or be swapped for an empty list that claims a measured zero at the last
        good's instant.
        """
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotFailure, unmeasured_snapshot

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        good = await self._acquire(canned, dummy_client, dashboard_config,
                                   project_root, now=NOW)
        assert good.rows.value, 'the root must have a last good row list to refuse'

        reason = 'exceeded its share of the Tasks budget'
        unit = unmeasured_snapshot(
            project_root, now=NOW + timedelta(seconds=20), reason=reason,
            failure=SnapshotFailure.BUDGET,
        )

        assert unit.census.state is DatumState.STALE
        assert unit.census.value == good.census.value
        assert unit.census.as_of == NOW
        assert unit.rows.state is DatumState.UNKNOWN
        assert unit.rows.value is None and unit.rows.as_of is None
        assert unit.rows.reason == reason
        assert (unit.in_progress_live, unit.in_progress_stranded) == (None, None)
        assert unit.skew_seconds is None
        assert unit.failure is SnapshotFailure.BUDGET

    async def test_a_last_good_newer_than_this_render_is_served_stale(
        self, project_root, dashboard_config, dummy_client
    ):
        """(j) A sibling render refreshed this root at a LATER instant than this one's.

        The unit cache and the last-good store are shared across renders. A
        render whose share of the budget ran out while a render with a later
        instant refreshed the root finds a last good stamped after its own
        ``now``. That value is seconds old, so it is served stale at its own
        instant with the caller's reason verbatim. It used to be discarded as
        "past the retention bound", with a negative age in the reason.
        """
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import (
            SnapshotFailure,
            SnapshotHealth,
            classify,
            unmeasured_snapshot,
        )

        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        sibling_at = NOW + timedelta(seconds=5)
        good = await self._acquire(canned, dummy_client, dashboard_config,
                                   project_root, now=sibling_at)

        reason = 'exceeded its share of the Tasks budget'
        unit = unmeasured_snapshot(
            project_root, now=NOW, reason=reason, failure=SnapshotFailure.BUDGET,
        )

        assert unit.census.state is DatumState.STALE, unit.census
        assert unit.census.value == good.census.value
        assert unit.census.as_of == sibling_at
        assert unit.census.reason == reason
        assert classify(unit) is SnapshotHealth.DEGRADED


# ---------------------------------------------------------------------------
# TestHoldReads — what a deferred hold's referents read as, once per unit (task 6527)
# ---------------------------------------------------------------------------

HELD_ROW = 71
STRAY_HELD_ROW = 72
PLANNING_ROW = 73


def _held_by_session(holder: ProcessIdentity) -> dict:
    return {'deferral': record_to_json(HeldBySessionDeferral(
        holder=holder, deferred_at=NOW, stamped_at=NOW,
    ))}


class TestHoldReads:
    """Holder liveness is read from /proc once per unit and off the event loop.

    The referenced statuses are offered as carrier statuses only when they were measured.
    """

    @staticmethod
    async def _acquire(canned, client, config, root, *, now):
        from dashboard.data.task_snapshot import acquire_snapshot

        with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
            return await acquire_snapshot(client, config, root, now=now)

    @pytest.fixture()
    def live_holder(self) -> ProcessIdentity:
        holder = capture(os.getpid())
        assert holder is not None, 'the test process must be able to identify itself'
        return holder

    @pytest.fixture()
    def liveness_reads(self, monkeypatch) -> list[threading.Thread]:
        """Wrap the unit's ``read_liveness``, recording the thread each call ran on."""
        import dashboard.data.task_snapshot as snapshot_mod

        real = snapshot_mod.read_liveness
        threads: list[threading.Thread] = []

        def recording(holders, **kwargs):
            threads.append(threading.current_thread())
            return real(holders, **kwargs)

        monkeypatch.setattr(snapshot_mod, 'read_liveness', recording)
        return threads

    async def test_a_deferred_session_holder_is_read_into_the_unit(
        self, project_root, dashboard_config, dummy_client, live_holder, liveness_reads
    ):
        canned = CannedMCP(
            rows=[
                _raw_row(HELD_ROW, 'deferred', metadata=_held_by_session(live_holder)),
                _raw_row(STRAY_HELD_ROW, 'pending', metadata=_held_by_session(live_holder)),
            ],
            status_map={HELD_ROW: 'deferred', STRAY_HELD_ROW: 'pending'},
        )
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        assert snapshot.holder_liveness == {HELD_ROW: Liveness.ALIVE}, (
            'only the DEFERRED row names a holder; a stray record names none'
        )

    async def test_proc_is_read_once_per_unit_and_off_the_event_loop(
        self, project_root, dashboard_config, dummy_client, live_holder, liveness_reads
    ):
        canned = CannedMCP(
            rows=[_raw_row(HELD_ROW, 'deferred', metadata=_held_by_session(live_holder))],
            status_map={HELD_ROW: 'deferred'},
        )
        for now in (NOW, NOW + timedelta(seconds=1)):
            await self._acquire(canned, dummy_client, dashboard_config, project_root, now=now)

        assert len(liveness_reads) == 1, 'a unit served from the cache must not re-read /proc'
        assert liveness_reads[0] is not threading.main_thread(), (
            '/proc must be read on a worker thread, never on the event loop'
        )

    async def test_a_unit_with_no_session_hold_reads_no_proc(
        self, project_root, dashboard_config, dummy_client, live_holder, liveness_reads
    ):
        planning = record_to_json(PlanningDeferral(deferred_at=NOW, stamped_at=NOW))
        canned = CannedMCP(
            rows=[
                _raw_row(STRAY_HELD_ROW, 'pending', metadata=_held_by_session(live_holder)),
                _raw_row(PLANNING_ROW, 'deferred', metadata={'deferral': planning}),
            ],
            status_map={STRAY_HELD_ROW: 'pending', PLANNING_ROW: 'deferred'},
        )
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root,
                                       now=NOW)

        assert liveness_reads == []
        assert snapshot.holder_liveness == {}


# ---------------------------------------------------------------------------
# known_statuses — the statuses the unit itself measured (task 9310)
# ---------------------------------------------------------------------------


class TestKnownStatuses:
    async def test_a_measured_unit_knows_its_rows_statuses(
        self, project_root, dashboard_config, dummy_client,
    ):
        from dashboard.data.task_snapshot import acquire_snapshot, known_statuses

        rows, status_map = _tree(((4, 'pending'), (9, 'in-progress'), (12, 'blocked')))
        canned = CannedMCP(rows=rows, status_map=status_map)
        with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
            snapshot = await acquire_snapshot(
                dummy_client, dashboard_config, project_root, now=NOW,
            )

        known = known_statuses(snapshot)
        assert known is not None
        assert dict(known) == {4: 'pending', 9: 'in-progress', 12: 'blocked'}

    def test_a_unit_whose_rows_were_never_measured_knows_nothing(self, project_root):
        from dashboard.data.task_snapshot import (
            SnapshotFailure,
            known_statuses,
            unmeasured_snapshot,
        )

        snapshot = unmeasured_snapshot(
            project_root, now=NOW, reason='budget', failure=SnapshotFailure.BUDGET,
        )
        assert known_statuses(snapshot) is None


# ---------------------------------------------------------------------------
# TestCountAndReferencedReads — the census from one count read, the bounded
# statuses from one ids-filtered read, and no full walk (task 9310)
# ---------------------------------------------------------------------------

DEP_DONE = 20
DEP_CANCELLED = 21
CARRIER_DONE = 30
NOT_A_CARRIER = 31
"""Tasks outside the active rows that the referencing tree's rows name.

:data:`NOT_A_CARRIER` is named by a carried_by record on a row that is not
deferred, so the unit must not ask about it.
"""


def _carried_by(carrier: int) -> dict:
    return {'deferral': record_to_json(CarriedByDeferral(
        carrier_task_id=carrier, deferred_at=NOW, stamped_at=NOW,
    ))}


def _referencing_tree() -> tuple[list[dict], dict[int, str]]:
    """Active rows naming outside dependencies and a carrier, beside rows naming only each other.

    The outside tasks are terminal, so the active read never returns them and
    only the status map holds them.
    """
    rows = [
        _raw_row(1, 'pending', dependencies=[DEP_DONE, 6]),
        _raw_row(2, 'blocked', dependencies=[DEP_CANCELLED]),
        _raw_row(6, 'pending'),
        _raw_row(7, 'deferred', metadata=_carried_by(CARRIER_DONE)),
        _raw_row(8, 'deferred', metadata=_carried_by(6)),
        _raw_row(9, 'pending', metadata=_carried_by(NOT_A_CARRIER)),
        _raw_row(DEP_DONE, 'done'),
        _raw_row(DEP_CANCELLED, 'cancelled'),
        _raw_row(CARRIER_DONE, 'done'),
        _raw_row(NOT_A_CARRIER, 'done'),
    ]
    return rows, {int(row['id']): row['status'] for row in rows}


def _ids_reads(canned: CannedMCP) -> list[dict]:
    return [call for call in canned.calls_to('get_statuses') if 'ids' in call['args']]


def _asked_ids(call: dict) -> list[int]:
    return sorted(int(task_id) for task_id in call['args']['ids'])


class TestCountAndReferencedReads:
    """The unit reads rows and counts together, then the statuses its rows reference.

    No read walks the whole population: the census tallies one
    ``get_status_counts`` answer, and the only ``get_statuses`` names its ids.
    """

    @staticmethod
    async def _acquire(canned, client, config, root, *, now=NOW):
        from dashboard.data.task_snapshot import acquire_snapshot

        with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
            return await acquire_snapshot(client, config, root, now=now)

    async def test_the_census_is_one_count_read_and_no_status_walk(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(a) Rows and counts are read; nothing walks the population."""
        from dashboard.data.census import census_from_counts

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        assert len(canned.calls_to('get_tasks')) == 1
        assert len(canned.calls_to('get_status_counts')) == 1
        assert [call for call in canned.calls_to('get_statuses') if 'ids' not in call['args']] == []
        assert snapshot.census.value == census_from_counts(Counter(status_map.values()))

    async def test_a_cold_count_failure_is_an_unknown_census_naming_the_count_read(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(b) The fan-out's marker crosses verbatim and names the count read; the rows stand."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotHealth, classify

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: call['tool'] == 'get_status_counts'
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        assert snapshot.census.state is DatumState.UNKNOWN
        assert 'canned get_status_counts read timeout' in (snapshot.census.reason or '')
        assert snapshot.rows.state is DatumState.FRESH
        assert classify(snapshot) is SnapshotHealth.COUNT_UNKNOWN

    async def test_a_count_read_past_its_budget_is_worded_as_the_budget(
        self, project_root, dashboard_config, dummy_client, monkeypatch,
    ):
        """(b) A timeout names the count read and its budget, and the last good is served stale."""
        import dashboard.data.task_snapshot as snapshot_mod
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import SnapshotHealth, classify

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        good = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        monkeypatch.setattr(snapshot_mod, 'SNAPSHOT_TTL_SECONDS', 0.0)
        monkeypatch.setattr(snapshot_mod, 'PER_CALL_TIMEOUT', 0.05)

        async def _slow_counts(client, url, tool, args, **kwargs):
            if tool == 'get_status_counts':
                await asyncio.Event().wait()
            return await canned(client, url, tool, args, **kwargs)

        later = NOW + timedelta(seconds=20)
        degraded = await self._acquire(_slow_counts, dummy_client, dashboard_config,
                                       project_root, now=later)

        assert degraded.census.state is DatumState.STALE
        assert degraded.census.value == good.census.value
        assert degraded.census.as_of == NOW
        assert degraded.census.reason == 'status counts read exceeded its 0.05s budget'
        assert degraded.rows.state is DatumState.FRESH
        assert classify(degraded) is SnapshotHealth.COUNT_STALE

    async def test_one_referenced_read_names_the_outside_ids_the_rows_reference(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(d) Dependencies plus deferred rows' carriers, less the rows' own ids, after the rows."""
        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        await self._acquire(canned, dummy_client, dashboard_config, project_root)

        [referenced] = _ids_reads(canned)
        assert _asked_ids(referenced) == [DEP_DONE, DEP_CANCELLED, CARRIER_DONE]
        tools = [call['tool'] for call in canned.calls]
        assert tools.index('get_tasks') < tools.index('get_statuses')

    async def test_rows_referencing_nothing_outside_issue_no_referenced_read(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(e) An empty id set is answered without a call."""
        rows, status_map = _tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        assert canned.calls_to('get_statuses') == []
        assert snapshot.referenced_statuses == {}

    async def test_known_statuses_overlay_the_rows_on_the_referenced_answer(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(f) The rows' own statuses, plus the outside tasks they name."""
        from dashboard.data.task_snapshot import known_statuses, measured_statuses

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        expected = {
            1: 'pending', 2: 'blocked', 6: 'pending', 7: 'deferred', 8: 'deferred',
            9: 'pending', DEP_DONE: 'done', DEP_CANCELLED: 'cancelled', CARRIER_DONE: 'done',
        }
        known = known_statuses(snapshot)
        assert known is not None and dict(known) == expected
        measured = measured_statuses(snapshot)
        assert measured is not None and dict(measured) == expected

    async def test_a_failed_referenced_read_is_unmeasured_and_spares_both_halves(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(f, g) Its failure offers no statuses, so no carrier reads as missing."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import known_statuses, measured_statuses

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: call['tool'] == 'get_statuses'
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        assert len(_ids_reads(canned)) == 1
        assert snapshot.referenced_statuses is None
        assert measured_statuses(snapshot) is None, (
            'an unread map must not offer an empty one, or every carrier reads as missing'
        )
        known = known_statuses(snapshot)
        assert known is not None and DEP_DONE not in known and known[1] == 'pending'
        assert snapshot.rows.state is DatumState.FRESH
        assert snapshot.census.state is DatumState.FRESH

    async def test_unmeasured_rows_issue_no_referenced_read(
        self, project_root, dashboard_config, dummy_client,
    ):
        """(h) With no rows there is nothing to reference."""
        from dashboard.data.datum import DatumState
        from dashboard.data.task_snapshot import measured_statuses

        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        canned.fail_when = lambda call: call['tool'] == 'get_tasks'
        snapshot = await self._acquire(canned, dummy_client, dashboard_config, project_root)

        assert snapshot.rows.state is DatumState.UNKNOWN
        assert canned.calls_to('get_statuses') == []
        assert snapshot.referenced_statuses is None
        assert measured_statuses(snapshot) is None

    async def test_last_good_rows_after_a_failed_rows_read_issue_no_referenced_read(
        self, project_root, dashboard_config, dummy_client, monkeypatch,
    ):
        """(h) A refresh whose rows read failed does not ask the same store about its last good."""
        import dashboard.data.task_snapshot as snapshot_mod
        from dashboard.data.datum import DatumState

        monkeypatch.setattr(snapshot_mod, 'SNAPSHOT_TTL_SECONDS', 0.0)
        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)
        await self._acquire(canned, dummy_client, dashboard_config, project_root)
        canned.fail_when = lambda call: call['tool'] == 'get_tasks'
        snapshot = await self._acquire(
            canned, dummy_client, dashboard_config, project_root, now=NOW + timedelta(seconds=20),
        )

        assert snapshot.rows.state is DatumState.STALE
        assert len(_ids_reads(canned)) == 1, 'only the first, measured refresh read its references'
        assert snapshot.referenced_statuses is None

    async def test_a_run_of_failed_referenced_reads_warns_once(
        self, project_root, dashboard_config, dummy_client, monkeypatch, caplog,
    ):
        """(g) WARNING when a root's run of failures opens, DEBUG while it lasts, re-armed by a success."""
        import dashboard.data.task_snapshot as snapshot_mod

        monkeypatch.setattr(snapshot_mod, 'SNAPSHOT_TTL_SECONDS', 0.0)
        rows, status_map = _referencing_tree()
        canned = CannedMCP(rows=rows, status_map=status_map, status_page_size=2000)

        def warnings() -> int:
            return sum(
                1 for record in caplog.records
                if record.name == snapshot_mod.__name__ and record.levelno == logging.WARNING
                and 'referenced status read' in record.getMessage()
            )

        async def refresh(fails: bool) -> None:
            canned.fail_when = lambda call: fails and call['tool'] == 'get_statuses'
            await self._acquire(canned, dummy_client, dashboard_config, project_root)

        with caplog.at_level(logging.DEBUG, logger=snapshot_mod.__name__):
            for _ in range(3):
                await refresh(fails=True)
            assert warnings() == 1
            await refresh(fails=False)
            await refresh(fails=True)
            assert warnings() == 2


def test_the_stage_roster_runs_the_referenced_read_after_rows_and_counts():
    """(i) Operations within a stage run together; stages run one after another."""
    from dashboard.data.task_snapshot import PER_PROJECT_MCP_STAGES, UNIT_MCP_STAGES

    assert UNIT_MCP_STAGES == (('get_tasks[active]', 'get_status_counts'), ('get_statuses[referenced]',))
    assert (*UNIT_MCP_STAGES, ('get_tasks[terminal]',)) == PER_PROJECT_MCP_STAGES
