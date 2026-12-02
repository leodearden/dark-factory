"""fused-memory/scripts/falkordb_soak_census.py: a read-only census of one FalkorDB server (task 12459).

FakeClient answers the census's reads in the reply shapes measured on empty
private 4.18.0 and 6.2.1-redis containers on 2026-12-02: ``GRAPH.CONFIG GET *``
as [name, value] pairs, ``module_list()`` as dicts, ``labels(n)`` as a list
per row. Its graphs have only ``ro_query``, so any write would raise.
"""

import json
from pathlib import Path

import pytest
from _falkor_index_doubles import LIVE_HEADER, rows_for
from _fm_helpers import load_script_module

from fused_memory.backends.falkor_indices import expected_index_set
from fused_memory.config.falkordb_endpoints import ProductionFalkorDBTarget

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'falkordb_soak_census.py'
_mod = load_script_module(SCRIPT_PATH, mod_name='falkordb_soak_census')

EXPECTED_TIMEOUT_MS = 30000
GRAPH_CONFIG_621 = {
    'TIMEOUT': 30000, 'TIMEOUT_DEFAULT': 0, 'TIMEOUT_MAX': 0, 'RESULTSET_SIZE': 10000,
    'MAX_QUEUED_QUERIES': 25, 'INDEX_WORKER_THREADS': 0,
}
UNDER_CONSTRUCTION = '[Indexing] 1/2: UNDER CONSTRUCTION'


class FakeResult:
    def __init__(self, header: list, rows: list) -> None:
        self.header = header
        self.result_set = rows


class FakeGraph:
    def __init__(self, *, labels: list, types: list, catalog_rows: list, catalog_header: list | None = None) -> None:
        self.labels = labels
        self.types = types
        self.catalog_rows = catalog_rows
        self.catalog_header = LIVE_HEADER if catalog_header is None else catalog_header
        self.queries: list[str] = []

    async def ro_query(self, query: str, params=None, timeout=None) -> FakeResult:
        self.queries.append(query)
        if 'labels(n)' in query:
            return FakeResult([[1, 'labels(n)'], [1, 'count(n)']], self.labels)
        if 'type(e)' in query:
            return FakeResult([[1, 'type(e)'], [1, 'count(e)']], self.types)
        if 'db.indexes' in query:
            return FakeResult(self.catalog_header, self.catalog_rows)
        raise AssertionError(f'unexpected read {query!r}')


class FakeConnection:
    def __init__(self, *, graph_config: dict, appendonly: str, redis_version: str, module_version: int) -> None:
        self.graph_config = graph_config
        self.appendonly = appendonly
        self.redis_version = redis_version
        self.module_version = module_version

    async def execute_command(self, *args):
        assert args == ('GRAPH.CONFIG', 'GET', '*'), args
        return [[name, value] for name, value in self.graph_config.items()]

    async def config_get(self, name: str) -> dict:
        assert name == 'appendonly'
        return {'appendonly': self.appendonly}

    async def info(self, section: str) -> dict:
        assert section == 'server'
        return {'redis_version': self.redis_version, 'run_id': 'bcda7998822c', 'uptime_in_seconds': 10}

    async def module_list(self) -> list[dict]:
        return [
            {'name': 'graph', 'ver': self.module_version, 'path': '/var/lib/falkordb/bin/falkordb.so', 'args': []},
            {'name': 'vectorset', 'ver': 1, 'path': '', 'args': []},
        ]


class FakeClient:
    def __init__(self, graphs: dict[str, FakeGraph], *, graph_config: dict | None = None, appendonly: str = 'yes',
                 redis_version: str = '8.10.2', module_version: int = 60201) -> None:
        self.graphs = graphs
        self.graph_config = dict(GRAPH_CONFIG_621 if graph_config is None else graph_config)
        self.connection = FakeConnection(graph_config=self.graph_config, appendonly=appendonly,
                                         redis_version=redis_version, module_version=module_version)

    async def list_graphs(self) -> list[str]:
        return list(self.graphs)

    def select_graph(self, name: str) -> FakeGraph:
        return self.graphs[name]

    async def config_get(self, name: str):
        return self.graph_config[name]


def _graph(entity: int = 10, relates_to: int = 7, specs=None, **overrides) -> FakeGraph:
    rows = rows_for(expected_index_set() if specs is None else specs)
    fields = {
        'labels': [[['Entity'], entity], [['Episodic'], 4], [['Entity', 'Extra'], 1]],
        'types': [['RELATES_TO', relates_to], ['MENTIONS', 9]],
        'catalog_rows': rows,
    }
    return FakeGraph(**{**fields, **overrides})


async def _census(client: FakeClient):
    return await _mod.read_census(client, expected_graph_timeout_ms=EXPECTED_TIMEOUT_MS)


class TestEndpointGuard:
    @pytest.mark.parametrize('host', ['localhost', '127.0.0.1', '::1'])
    def test_production_is_refused_before_connecting(self, host: str, tmp_path: Path) -> None:
        connected = []

        rc = _mod.main(['read', '--host', host, '--port', '6379', '--out', str(tmp_path / 'c.json')],
                       connect=lambda endpoint: connected.append(endpoint))

        assert rc != 0
        assert connected == []
        assert not (tmp_path / 'c.json').exists()

    def test_the_guard_raises_the_shared_production_error(self) -> None:
        with pytest.raises(ProductionFalkorDBTarget):
            _mod.require_soak_endpoint('localhost', 6379)

    def test_a_private_loopback_port_is_accepted(self) -> None:
        endpoint = _mod.require_soak_endpoint('127.0.0.1', 32771)

        assert (endpoint.host, endpoint.port) == ('127.0.0.1', 32771)


class TestReadCensus:
    @pytest.mark.asyncio
    async def test_server_facts_and_settings_verdict(self) -> None:
        census = await _census(FakeClient({'dark_factory': _graph()}))

        assert census.server.redis_version == '8.10.2'
        assert census.server.graph_module_version == 60201
        assert census.server.run_id == 'bcda7998822c'
        assert census.server.graph_config == GRAPH_CONFIG_621
        assert census.server.appendonly == 'yes'
        assert census.settings['ok'] is True
        assert census.settings['shortfalls'] == []
        assert census.settings['read_errors'] == []

    @pytest.mark.asyncio
    async def test_a_short_timeout_is_a_settings_shortfall(self) -> None:
        census = await _census(FakeClient({'dark_factory': _graph()}, graph_config={**GRAPH_CONFIG_621,
                                                                                       'TIMEOUT': 1000}))

        assert census.settings['ok'] is False
        assert census.settings['graph_timeout_ms'] == 1000
        assert len(census.settings['shortfalls']) == 1

    @pytest.mark.asyncio
    async def test_per_graph_counts_and_index_catalog(self) -> None:
        census = await _census(FakeClient({'dark_factory': _graph(), 'reify': _graph(entity=3, relates_to=2)}))

        assert sorted(census.graphs) == ['dark_factory', 'reify']
        graph = census.graphs['dark_factory']
        assert graph.label_counts == {'Entity': 10, 'Episodic': 4, 'Entity:Extra': 1}
        assert graph.type_counts == {'RELATES_TO': 7, 'MENTIONS': 9}
        assert graph.index_specs == tuple(sorted(expected_index_set()))
        assert graph.missing_expected_indexes == ()
        assert graph.unsettled_indexes == ()
        assert graph.read_errors == ()
        assert census.graphs['reify'].label_counts['Entity'] == 3

    @pytest.mark.asyncio
    async def test_missing_and_unsettled_indexes_are_reported(self) -> None:
        missing = ('Entity', 'NODE', 'name', 'RANGE')
        rows = rows_for(expected_index_set() - {missing})
        rows[0][7] = UNDER_CONSTRUCTION

        census = await _census(FakeClient({'dark_factory': _graph(catalog_rows=rows)}))

        graph = census.graphs['dark_factory']
        assert graph.missing_expected_indexes == (missing,)
        assert graph.unsettled_indexes == ((rows[0][0], UNDER_CONSTRUCTION),)

    @pytest.mark.asyncio
    async def test_reads_go_through_the_read_only_path(self) -> None:
        graph = _graph()

        await _census(FakeClient({'dark_factory': graph}))

        assert len(graph.queries) == 3


class TestCatalogShapeErrors:
    @pytest.mark.asyncio
    async def test_a_header_shape_error_is_recorded_and_the_census_goes_on(self) -> None:
        broken = _graph(catalog_header=LIVE_HEADER[:7])

        census = await _census(FakeClient({'broken': broken, 'dark_factory': _graph()}))

        [error] = census.graphs['broken'].read_errors
        assert error[0] == 'IndexHeaderShapeError'
        assert 'status' in error[1]
        assert census.graphs['broken'].label_counts['Entity'] == 10
        assert census.graphs['dark_factory'].read_errors == ()
        assert census.graphs['dark_factory'].index_specs == tuple(sorted(expected_index_set()))

    @pytest.mark.asyncio
    async def test_a_record_shape_error_is_recorded_and_the_census_goes_on(self) -> None:
        rows = rows_for(expected_index_set())
        rows[0][6] = 'EDGE'

        census = await _census(FakeClient({'odd': _graph(catalog_rows=rows), 'dark_factory': _graph()}))

        [error] = census.graphs['odd'].read_errors
        assert error[0] == 'IndexRecordShapeError'
        assert census.graphs['dark_factory'].read_errors == ()


class TestDiffCensus:
    @pytest.mark.asyncio
    async def test_identical_censuses_have_no_differences(self) -> None:
        left = await _census(FakeClient({'dark_factory': _graph()}, redis_version='8.6.2', module_version=41800))
        right = await _census(FakeClient({'dark_factory': _graph()}))

        assert _mod.diff_census(left, right) == []

    @pytest.mark.asyncio
    async def test_a_graph_on_one_side_only(self) -> None:
        left = await _census(FakeClient({'dark_factory': _graph(), 'reify': _graph()}))
        right = await _census(FakeClient({'dark_factory': _graph()}))

        assert _mod.diff_census(left, right) == [_mod.Difference('graphs', 'reify', True, False)]

    @pytest.mark.asyncio
    async def test_label_and_type_counts_that_differ(self) -> None:
        left = await _census(FakeClient({'dark_factory': _graph(entity=10, relates_to=7)}))
        right = await _census(FakeClient({'dark_factory': _graph(entity=11, relates_to=6)}))

        assert _mod.diff_census(left, right) == [
            _mod.Difference('graph dark_factory', 'label_counts.Entity', 10, 11),
            _mod.Difference('graph dark_factory', 'type_counts.RELATES_TO', 7, 6),
        ]

    @pytest.mark.asyncio
    async def test_an_index_spec_on_one_side_only(self) -> None:
        spec = ('RELATES_TO', 'RELATIONSHIP', 'valid_at', 'RANGE')
        left = await _census(FakeClient({'dark_factory': _graph()}))
        right = await _census(FakeClient({'dark_factory': _graph(specs=expected_index_set() - {spec})}))

        assert _mod.diff_census(left, right) == [
            _mod.Difference('graph dark_factory', 'index_specs', spec, None),
            _mod.Difference('graph dark_factory', 'missing_expected_indexes', (), (spec,)),
        ]

    @pytest.mark.asyncio
    async def test_graph_config_keys_added_removed_and_changed(self) -> None:
        left_config = {'TIMEOUT': 30000, 'TIMEOUT_DEFAULT': 0, 'CACHE_SIZE': 25}
        right_config = {'TIMEOUT': 30000, 'TIMEOUT_DEFAULT': 30000, 'INDEX_WORKER_THREADS': 0}
        left = await _census(FakeClient({'dark_factory': _graph()}, graph_config=left_config))
        right = await _census(FakeClient({'dark_factory': _graph()}, graph_config=right_config))

        assert _mod.diff_census(left, right) == [
            _mod.Difference('server', 'graph_config.CACHE_SIZE', 25, None),
            _mod.Difference('server', 'graph_config.INDEX_WORKER_THREADS', None, 0),
            _mod.Difference('server', 'graph_config.TIMEOUT_DEFAULT', 0, 30000),
        ]

    @pytest.mark.asyncio
    async def test_a_settings_verdict_change(self) -> None:
        left = await _census(FakeClient({'dark_factory': _graph()}))
        right = await _census(FakeClient({'dark_factory': _graph()}, appendonly='no'))

        differences = _mod.diff_census(left, right)

        settings = {d.field: (d.left, d.right) for d in differences if d.scope == 'settings'}
        assert settings['ok'] == (True, False)
        assert settings['appendonly'] == ('yes', 'no')
        assert settings['shortfalls'][0] == ()


class TestJsonRoundTrip:
    @pytest.mark.asyncio
    async def test_census_and_differences_round_trip_through_json(self) -> None:
        rows = rows_for(expected_index_set())
        rows[0][7] = UNDER_CONSTRUCTION
        census = await _census(FakeClient({
            'dark_factory': _graph(catalog_rows=rows), 'broken': _graph(catalog_header=LIVE_HEADER[:7])}))

        assert _mod.Census.from_json(json.loads(json.dumps(census.to_json()))) == census
        right = await _census(FakeClient({'dark_factory': _graph()}))
        differences = _mod.diff_census(census, right)
        assert json.loads(json.dumps([d.to_json() for d in differences]))
