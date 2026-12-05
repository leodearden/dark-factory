"""fused-memory/scripts/falkordb_soak_shapes.py: defect shapes for the 6.2.1-redis soak (task 12459).

The unit tests drive the AOF-shape seeder over a client that records every
statement and GRAPH.DELETE it is sent, and the default index settle over a
catalog double that turns OPERATIONAL after a few reads. The one live test
runs the task-7548 string-range probe against the scratch server on a
throwaway graph.
"""

import contextlib
from pathlib import Path

import pytest
from _falkor_index_doubles import LIVE_HEADER, rows_for
from _fm_falkor_live import (
    FALKOR_HOST,
    FALKOR_PORT,
    await_index_operational,
    falkor_skipif,
    unique_graph_name,
)
from _fm_helpers import load_script_module
from falkordb.asyncio import FalkorDB
from redis.exceptions import ResponseError

from fused_memory.backends.falkor_indices import (
    INDEX_CATALOG_QUERY,
    expected_index_set,
    plan_index_statements,
)

pytestmark = pytest.mark.medium

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'falkordb_soak_shapes.py'
_mod = load_script_module(SCRIPT_PATH, mod_name='falkordb_soak_shapes')

INDEX_STATEMENTS = [statement for statement, _ in plan_index_statements(expected_index_set())]
DELETE = 'GRAPH.DELETE'


class RecordingGraph:
    def __init__(self, name: str, log: list, refuse: str | None = None) -> None:
        self.name = name
        self.log = log
        self.refuse = refuse

    async def query(self, query: str, params=None):
        if self.refuse is not None and self.refuse in query:
            raise ResponseError(f"Received 4 arguments to procedure '{self.refuse}', expected at most 1")
        self.log.append((self.name, query, params))

    async def delete(self) -> None:
        self.log.append((self.name, DELETE, None))


class RecordingClient:
    def __init__(self, existing: tuple[str, ...] = (), refuse: str | None = None) -> None:
        self.existing = list(existing)
        self.refuse = refuse
        self.log: list = []

    async def list_graphs(self) -> list[str]:
        return self.existing

    def select_graph(self, name: str) -> RecordingGraph:
        return RecordingGraph(name, self.log, self.refuse)


def _index_blocks(log: list) -> list[tuple[str, list[str]]]:
    """Consecutive runs of index statements, as (graph, statements)."""
    blocks: list[tuple[str, list[str]]] = []
    for graph, query, _ in log:
        if query not in INDEX_STATEMENTS:
            continue
        if blocks and blocks[-1][0] == graph and len(blocks[-1][1]) < len(INDEX_STATEMENTS):
            blocks[-1][1].append(query)
        else:
            blocks.append((graph, [query]))
    return blocks


class TestEndpointGuard:
    @pytest.mark.parametrize('command', [['seed-aof-shape', '--cycles', '5'], ['string-range']])
    def test_production_is_refused_before_connecting(self, command: list[str], tmp_path: Path) -> None:
        connected = []

        rc = _mod.main([command[0], '--host', 'localhost', '--port', '6379', *command[1:],
                        '--out', str(tmp_path / 'r.json')], connect=lambda endpoint: connected.append(endpoint))

        assert rc != 0
        assert connected == []
        assert not (tmp_path / 'r.json').exists()


class TestSeedAofShape:
    @pytest.mark.asyncio
    async def test_each_cycle_issues_production_index_statements_on_a_shape_graph(self) -> None:
        client = RecordingClient()

        await _mod.seed_aof_shape(client, 5)

        blocks = _index_blocks(client.log)
        assert len(blocks) == 5
        for graph, statements in blocks:
            assert graph.startswith('soak_shape_')
            assert statements == INDEX_STATEMENTS

    @pytest.mark.asyncio
    async def test_each_cycle_writes_entities_and_edges_with_indexed_properties(self) -> None:
        client = RecordingClient()

        await _mod.seed_aof_shape(client, 4)

        writes = [(graph, query, params) for graph, query, params in client.log
                  if query not in INDEX_STATEMENTS and query != DELETE]
        assert len(writes) >= 4
        for _, query, params in writes:
            assert ':Entity' in query and ':RELATES_TO' in query
            for prop in ('name', 'group_id', 'uuid', 'valid_at'):
                assert f'{prop}:' in query, prop
            assert params

    @pytest.mark.asyncio
    async def test_alternate_cycles_delete_a_name_is_recreated_and_one_graph_survives(self) -> None:
        client = RecordingClient()

        result = await _mod.seed_aof_shape(client, 5)

        deletes = [graph for graph, query, _ in client.log if query == DELETE]
        assert len(deletes) in (2, 3)
        recreated = [
            graph for index, (graph, query, _) in enumerate(client.log)
            if query == INDEX_STATEMENTS[0] and (graph, DELETE, None) in client.log[:index]
        ]
        assert recreated
        last_event = {graph: query for graph, query, _ in client.log}
        alive = sorted(graph for graph, query in last_event.items() if query != DELETE)
        assert alive
        assert result.index_statements == 5 * len(INDEX_STATEMENTS)
        assert result.deletes == len(deletes)
        assert result.surviving_graphs == tuple(alive)

    @pytest.mark.asyncio
    async def test_a_statement_the_server_refuses_is_recorded_and_the_shape_goes_on(self) -> None:
        refused_procedure = 'db.idx.fulltext.createNodeIndex'
        refused = [statement for statement in INDEX_STATEMENTS if refused_procedure in statement]
        client = RecordingClient(refuse=refused_procedure)

        result = await _mod.seed_aof_shape(client, 4)

        assert refused
        assert result.index_statements == 4 * (len(INDEX_STATEMENTS) - len(refused))
        assert result.refused_statements == 4 * len(refused)
        assert len(result.refusals) == 1 and refused_procedure in result.refusals[0]
        assert result.deletes == 2
        assert [graph for graph, query, _ in client.log if query == DELETE]
        assert len([query for _, query, _ in client.log if ':RELATES_TO' in query and 'CREATE (' in query]) == 4

    @pytest.mark.asyncio
    async def test_fewer_than_two_cycles_is_refused(self) -> None:
        with pytest.raises(ValueError, match='cycles'):
            await _mod.seed_aof_shape(RecordingClient(), 1)

    @pytest.mark.asyncio
    async def test_existing_shape_graphs_are_refused_before_any_write(self) -> None:
        client = RecordingClient(existing=('dark_factory', 'soak_shape_0'))

        with pytest.raises(_mod.ShapeGraphExists, match='soak_shape_0'):
            await _mod.seed_aof_shape(client, 4)
        assert client.log == []


UNDER_CONSTRUCTION = '[Indexing] 1/2: UNDER CONSTRUCTION'
STATUS_COLUMN = [name for _, name in LIVE_HEADER].index('status')


class SettlingCatalogGraph:
    """A graph whose ``CALL db.indexes()`` reports one index under construction until read ``settled_on``."""

    def __init__(self, settled_on: int) -> None:
        self.name = 'soak_7548_window_settling'
        self.settled_on = settled_on
        self.reads = 0

    async def ro_query(self, query: str, params=None, timeout=None):
        assert query == INDEX_CATALOG_QUERY, query
        self.reads += 1
        rows = rows_for({spec for spec in expected_index_set() if spec[3] == 'RANGE'})
        if self.reads < self.settled_on:
            rows[0][STATUS_COLUMN] = UNDER_CONSTRUCTION
        return CatalogResult(LIVE_HEADER, rows)


class CatalogResult:
    def __init__(self, header: list, rows: list) -> None:
        self.header = header
        self.result_set = rows


class TestSettleIndexes:
    @pytest.mark.asyncio
    async def test_waits_until_the_catalog_reads_operational(self) -> None:
        graph = SettlingCatalogGraph(settled_on=3)

        await _mod.settle_indexes(graph)

        assert graph.reads == 3


class TestStringRangeVerdict:
    def test_a_superset_raw_read_with_an_exact_workaround(self) -> None:
        truth = {'a', 'b'}

        verdict = _mod.string_range_verdict({'a', 'b', 'c'}, {'a', 'b'}, truth)

        assert (verdict.raw, verdict.exact, verdict.truth) == (3, 2, 2)
        assert verdict.exact_matches_truth is True
        assert verdict.raw_is_superset is True
        assert verdict.raw_matches_truth is False

    def test_an_exact_raw_read_is_not_a_superset(self) -> None:
        verdict = _mod.string_range_verdict({'a', 'b'}, {'a', 'b'}, {'a', 'b'})

        assert verdict.raw_is_superset is False
        assert verdict.raw_matches_truth is True

    def test_a_raw_read_missing_rows_is_neither(self) -> None:
        verdict = _mod.string_range_verdict({'a', 'z'}, {'a'}, {'a', 'b'})

        assert (verdict.raw_is_superset, verdict.raw_matches_truth, verdict.exact_matches_truth) == (
            False, False, False)


@falkor_skipif()
@pytest.mark.timeout(60)
@pytest.mark.integration
class TestStringRangeProbeLive:
    @pytest.mark.asyncio
    async def test_the_window_probe_reports_an_exact_workaround_and_cleans_up(self) -> None:
        name = unique_graph_name('12459_string_range')
        client = FalkorDB(host=FALKOR_HOST, port=FALKOR_PORT)
        try:
            probe = await _mod.probe_string_range(
                client, graph_name=name, settle=lambda graph: await_index_operational(graph, timeout_s=30.0),
            )

            assert probe.verdict.truth == 9
            assert probe.verdict.exact == probe.verdict.truth
            assert probe.verdict.exact_matches_truth is True
            assert probe.seeded_edges == 33
            assert probe.raw_plan and probe.exact_plan
            assert name not in await client.list_graphs()
        finally:
            with contextlib.suppress(Exception):
                await client.select_graph(name).delete()
            await client.aclose()
