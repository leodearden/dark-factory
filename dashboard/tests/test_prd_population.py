"""The PRD view's task population — ``dashboard.data.prd_population``.

Every task's status, composed from three sources of different age: the
lineage read (whole population, up to its TTL old), the snapshot unit (the
active rows, seconds old) and one confirmation read for the ids lineage
recorded as still open that the unit does not carry. Ruling esc-9310-2 makes
this composition the one source the PRD view and the contention line read.
"""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from unittest.mock import patch

import pytest
from _canned_mcp import CannedMCP
from _task_units import measured_unit

from dashboard.data import prd_population
from dashboard.data.datum import Datum, DatumState, unknown_datum
from dashboard.data.prd_population import (
    acquire_population,
    compose_population,
    ids_to_confirm,
)
from dashboard.data.task_lineage import LINEAGE_FRESHNESS_BOUND_SECONDS, TaskLineage
from dashboard.data.task_snapshot import (
    FRESHNESS_BOUND_SECONDS,
    SnapshotFailure,
    unmeasured_snapshot,
)

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
ROOT = '/proj/population'

LINEAGE_STATUSES = {
    1: 'done',
    2: 'cancelled',
    3: 'pending',
    4: 'in-progress',
    5: 'unknown',
    6: 'review',
}
"""What the lineage read recorded, minutes ago."""

KNOWN = {4: 'review', 7: 'pending'}
"""What the snapshot unit measured seconds ago: 4 moved on, 7 was filed since."""


# ---------------------------------------------------------------------------
# The pure composition
# ---------------------------------------------------------------------------


class TestIdsToConfirm:
    def test_open_lineage_ids_the_unit_does_not_carry(self):
        """Terminal ids cannot move back; ids the unit carries are already fresh."""
        assert ids_to_confirm(LINEAGE_STATUSES, KNOWN) == frozenset({3, 5, 6})

    def test_an_unknown_lineage_status_counts_as_open(self):
        assert 5 in ids_to_confirm({5: 'unknown'}, {})

    def test_nothing_open_means_nothing_to_confirm(self):
        assert ids_to_confirm({1: 'done', 2: 'cancelled'}, {}) == frozenset()


class TestComposePopulation:
    def test_confirmed_statuses_override_lineage_and_known_overrides_both(self):
        population = compose_population(
            LINEAGE_STATUSES, KNOWN, asked=frozenset({3, 5, 6}),
            confirmed={3: 'done', 5: 'pending', 6: 'review'},
        )
        assert dict(population) == {
            1: 'done', 2: 'cancelled', 3: 'done', 4: 'review', 5: 'pending',
            6: 'review', 7: 'pending',
        }

    def test_an_asked_id_the_answer_omits_was_deleted_and_is_dropped(self):
        population = compose_population(
            LINEAGE_STATUSES, KNOWN, asked=frozenset({3, 5, 6}), confirmed={3: 'done'},
        )
        assert 5 not in population and 6 not in population
        assert population[3] == 'done'

    def test_a_known_task_absent_from_lineage_is_added(self):
        population = compose_population({}, {7: 'pending'}, asked=frozenset(), confirmed={})
        assert dict(population) == {7: 'pending'}

    def test_a_failed_confirmation_leaves_asked_ids_at_their_lineage_status(self):
        population = compose_population(
            LINEAGE_STATUSES, KNOWN, asked=frozenset({3, 5, 6}), confirmed=None,
        )
        assert population[3] == 'pending'
        assert population[5] == 'unknown'
        assert population[4] == 'review'

    def test_the_population_is_read_only(self):
        population = compose_population({1: 'done'}, {}, asked=frozenset(), confirmed={})
        assert isinstance(population, MappingProxyType)


# ---------------------------------------------------------------------------
# acquire_population — the bounded confirmation read and the provenance rule
# ---------------------------------------------------------------------------


def _lineage(
    statuses=LINEAGE_STATUSES, *, as_of=NOW - timedelta(seconds=120),
    state=DatumState.FRESH, reason=None,
) -> Datum[TaskLineage]:
    value = TaskLineage(
        entries=MappingProxyType({}), statuses=MappingProxyType(dict(statuses)),
    )
    return Datum(value, as_of, state, reason, LINEAGE_FRESHNESS_BOUND_SECONDS)


def _snapshot(known=KNOWN, *, as_of=NOW - timedelta(seconds=5)):
    return measured_unit(
        [{'id': task_id, 'status': status} for task_id, status in known.items()],
        as_of=as_of,
    )


def _substrate() -> CannedMCP:
    return CannedMCP(
        status_map={1: 'done', 2: 'cancelled', 3: 'done', 4: 'review', 6: 'review', 7: 'pending'},
    )


async def _acquire(canned, dummy_client, dummy_config, *, lineage=None, snapshot=None):
    with patch('dashboard.data.tasks.mcp_tool_call', new=canned):
        return await acquire_population(
            dummy_client, dummy_config, ROOT,
            lineage=lineage if lineage is not None else _lineage(),
            snapshot=snapshot if snapshot is not None else _snapshot(),
            now=NOW,
        )


class TestAcquirePopulation:
    async def test_one_confirmation_read_names_exactly_the_ids_to_confirm(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        await _acquire(canned, dummy_client, dummy_config)

        [call] = canned.calls_to('get_statuses')
        assert call['args']['ids'] == ['3', '5', '6']
        assert call['args']['project_root'] == ROOT
        assert canned.calls == [call]

    async def test_requests_over_the_same_unit_and_lineage_share_one_confirmation(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        lineage, snapshot = _lineage(), _snapshot()
        first = await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=snapshot)
        second = await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=snapshot)

        assert len(canned.calls_to('get_statuses')) == 1
        assert second.value is first.value

    async def test_a_replaced_unit_is_confirmed_again(self, dummy_client, dummy_config):
        canned = _substrate()
        lineage = _lineage()
        await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=_snapshot())
        await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=_snapshot())

        assert len(canned.calls_to('get_statuses')) == 2

    async def test_a_failed_confirmation_is_not_retried_until_an_input_is_replaced(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        canned.fail_when = lambda call: call['tool'] == 'get_statuses'
        lineage, snapshot = _lineage(), _snapshot()
        await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=snapshot)
        canned.fail_when = lambda call: False
        datum = await _acquire(canned, dummy_client, dummy_config, lineage=lineage, snapshot=snapshot)

        assert datum.state is DatumState.STALE
        assert len(canned.calls_to('get_statuses')) == 1

    async def test_nothing_to_confirm_issues_no_read(self, dummy_client, dummy_config):
        canned = _substrate()
        await _acquire(
            canned, dummy_client, dummy_config,
            lineage=_lineage({1: 'done', 4: 'pending'}),
        )
        assert canned.calls == []

    async def test_the_value_is_the_composition(self, dummy_client, dummy_config):
        datum = await _acquire(_substrate(), dummy_client, dummy_config)

        assert datum.value is not None
        assert dict(datum.value) == {
            1: 'done', 2: 'cancelled', 3: 'done', 4: 'review', 6: 'review', 7: 'pending',
        }

    async def test_a_fresh_composition_takes_the_older_inputs_instant_and_bound(
        self, dummy_client, dummy_config,
    ):
        lineage = _lineage(as_of=NOW - timedelta(seconds=120))
        datum = await _acquire(_substrate(), dummy_client, dummy_config, lineage=lineage)

        assert datum.state is DatumState.FRESH
        assert datum.reason is None
        assert datum.as_of == lineage.as_of
        assert datum.freshness_bound_seconds == LINEAGE_FRESHNESS_BOUND_SECONDS

    async def test_older_rows_lend_the_composition_their_instant_and_bound(
        self, dummy_client, dummy_config,
    ):
        snapshot = _snapshot(as_of=NOW - timedelta(seconds=20))
        lineage = _lineage(as_of=NOW - timedelta(seconds=10))
        datum = await _acquire(
            _substrate(), dummy_client, dummy_config, lineage=lineage, snapshot=snapshot,
        )

        assert datum.as_of == snapshot.rows.as_of
        assert datum.freshness_bound_seconds == FRESHNESS_BOUND_SECONDS

    async def test_every_stale_input_is_named_verbatim(self, dummy_client, dummy_config):
        lineage = _lineage(state=DatumState.STALE, reason='lineage read exceeded its 20.0s budget')
        snapshot = _snapshot()
        snapshot = dataclasses.replace(snapshot, rows=dataclasses.replace(
            snapshot.rows, state=DatumState.STALE, reason='active rows read raised OSError: x',
        ))
        datum = await _acquire(
            _substrate(), dummy_client, dummy_config, lineage=lineage, snapshot=snapshot,
        )

        assert datum.state is DatumState.STALE
        assert datum.reason is not None
        assert 'lineage read exceeded its 20.0s budget' in datum.reason
        assert 'active rows read raised OSError: x' in datum.reason

    @pytest.mark.timing(reason="the confirmation read's budget expiry is the behaviour under test")
    async def test_a_confirmation_read_that_times_out_serves_the_unconfirmed_composition_stale(
        self, dummy_client, dummy_config, monkeypatch,
    ):
        monkeypatch.setattr(prd_population, 'CONFIRMATION_READ_TIMEOUT', 0.05)
        canned = _substrate()

        async def _hanging(client, url, tool, args, **kwargs):
            await canned(client, url, tool, args, **kwargs)
            await asyncio.Event().wait()

        with patch('dashboard.data.tasks.mcp_tool_call', new=_hanging):
            datum = await acquire_population(
                dummy_client, dummy_config, ROOT,
                lineage=_lineage(), snapshot=_snapshot(), now=NOW,
            )

        assert datum.state is DatumState.STALE
        assert datum.reason is not None
        assert 'population confirmation read exceeded its 0.05s budget' in datum.reason
        assert datum.value is not None
        assert datum.value[3] == 'pending'
        assert datum.value[5] == 'unknown'
        assert datum.value[4] == 'review'

    async def test_an_offline_confirmation_read_carries_the_fanout_text(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        canned.fail_when = lambda call: call['tool'] == 'get_statuses'
        datum = await _acquire(canned, dummy_client, dummy_config)

        assert datum.state is DatumState.STALE
        assert datum.reason is not None
        assert 'canned get_statuses read timeout' in datum.reason
        assert datum.value is not None and datum.value[3] == 'pending'

    async def test_a_confirmation_read_that_raises_is_named(
        self, dummy_client, dummy_config, monkeypatch,
    ):
        async def _raises(*args, **kwargs):
            raise RuntimeError('boom')

        monkeypatch.setattr(prd_population, 'fetch_statuses', _raises)
        datum = await _acquire(_substrate(), dummy_client, dummy_config)

        assert datum.state is DatumState.STALE
        assert datum.reason is not None
        assert 'raised RuntimeError: boom' in datum.reason

    async def test_lineage_without_a_value_is_unknown_and_reads_nothing(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        lineage = unknown_datum('lineage read raised OSError: down', LINEAGE_FRESHNESS_BOUND_SECONDS)
        datum = await _acquire(canned, dummy_client, dummy_config, lineage=lineage)

        assert datum.state is DatumState.UNKNOWN
        assert datum.value is None
        assert datum.reason is not None
        assert 'lineage read raised OSError: down' in datum.reason
        assert canned.calls == []

    async def test_rows_without_a_value_are_unknown_and_read_nothing(
        self, dummy_client, dummy_config,
    ):
        canned = _substrate()
        snapshot = unmeasured_snapshot(
            ROOT, now=NOW, reason='active rows read exceeded its 4.4s budget',
            failure=SnapshotFailure.BUDGET,
        )
        datum = await _acquire(canned, dummy_client, dummy_config, snapshot=snapshot)

        assert datum.state is DatumState.UNKNOWN
        assert datum.reason is not None
        assert 'active rows read exceeded its 4.4s budget' in datum.reason
        assert canned.calls == []
