"""fused-memory/scripts/falkordb_soak_workload.py: the deterministic soak workload's decision logic (task 12459).

Unit tests only. The workload's timing loop runs over a fake clock that each
fake op advances itself, so a sample's latency is fixed by the op, not by how
often the loop reads the clock. The sample, the embedder double, the write
batches and the concurrent phase's seeded draw are checked for the determinism
that lets two servers receive identical inputs. Fake ops note their Cypher on
the recorder the way RecordingGraph does, and graph doubles answer the
sample's paged reads and EXPLAIN.
"""

import asyncio
import json
import random
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module
from falkordb.execution_plan import ExecutionPlan
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.nodes import EntityNode, EpisodicNode
from redis.exceptions import ResponseError

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'falkordb_soak_workload.py'
_mod = load_script_module(SCRIPT_PATH, mod_name='falkordb_soak_workload')

GRAPH = 'soak_graph'


def _vector(seed: int) -> tuple[float, ...]:
    return tuple(float(seed * 10 + k) for k in range(4))


def _sample(entities: int = 4, edges: int = 4) -> Any:
    return _mod.Sample(
        graph=GRAPH,
        seed=7,
        entities=tuple(
            _mod.SampledEntity(uuid=f'ent-{n}', name=f'entity name {n}', name_embedding=_vector(n))
            for n in range(entities)
        ),
        edges=tuple(
            _mod.SampledEdge(uuid=f'edge-{n}', fact=f'fact number {n}', fact_embedding=_vector(100 + n),
                             source_uuid=f'ent-{n}', target_uuid=f'ent-{(n + 1) % entities}')
            for n in range(edges)
        ),
    )


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class TestLatencySummary:
    def test_nearest_rank_percentiles_and_max(self) -> None:
        summary = _mod.latency_summary([5.0, 1.0, 4.0, 2.0, 3.0], op='search_edges')

        assert (summary.n, summary.p50_ms, summary.p95_ms, summary.max_ms) == (5, 3.0, 5.0, 5.0)

    def test_p95_of_twenty_samples_is_the_nineteenth(self) -> None:
        samples = [float(v) for v in random.Random(3).sample(range(1, 21), 20)]

        summary = _mod.latency_summary(samples, op='edge_bfs_d2')

        assert (summary.n, summary.p50_ms, summary.p95_ms, summary.max_ms) == (20, 10.0, 19.0, 20.0)

    def test_an_empty_sample_list_is_refused_naming_the_op(self) -> None:
        with pytest.raises(ValueError, match='connected_entities'):
            _mod.latency_summary([], op='connected_entities')


class TestRunOpIterations:
    @pytest.mark.asyncio
    async def test_one_latency_per_success_and_errors_counted_by_type_with_the_first_message(self) -> None:
        clock = FakeClock()
        calls: list[int] = []

        async def call(i: int) -> None:
            calls.append(i)
            clock.now += 0.001 * (i + 1)
            if i == 1:
                raise ResponseError("'node' not defined")
            if i == 3:
                raise ResponseError('Query timed out')
            if i == 5:
                raise KeyError('gone')

        run = await _mod.run_op_iterations(_mod.Op('flaky', _mod.OpKind.READ, call), 6, clock)

        assert calls == [0, 1, 2, 3, 4, 5]
        assert run.samples_ms == pytest.approx((1.0, 3.0, 5.0))
        assert run.errors == {
            'ResponseError': {'count': 2, 'first_message': "'node' not defined"},
            'KeyError': {'count': 1, 'first_message': "'gone'"},
        }

    @pytest.mark.asyncio
    async def test_a_clean_op_has_no_errors(self) -> None:
        clock = FakeClock()

        async def call(i: int) -> None:
            clock.now += 0.002

        run = await _mod.run_op_iterations(_mod.Op('steady', _mod.OpKind.TRAVERSAL, call), 3, clock)

        assert run.samples_ms == pytest.approx((2.0, 2.0, 2.0))
        assert run.errors == {}


class TestSelectSample:
    ENTITIES = [{'uuid': f'e{n:03d}'} for n in range(40)]
    EDGES = [{'uuid': f'r{n:03d}'} for n in range(60)]

    def test_the_same_seed_selects_the_same_rows(self) -> None:
        first = _mod.select_sample(self.ENTITIES, self.EDGES, seed=12459, size=5)
        second = _mod.select_sample(self.ENTITIES, self.EDGES, seed=12459, size=5)

        assert first == second
        assert len(first.entities) == 5 and len(first.edges) == 5

    def test_row_order_does_not_change_the_selection(self) -> None:
        shuffled_entities = list(self.ENTITIES)
        shuffled_edges = list(self.EDGES)
        random.Random(1).shuffle(shuffled_entities)
        random.Random(2).shuffle(shuffled_edges)

        assert _mod.select_sample(shuffled_entities, shuffled_edges, seed=12459, size=5) == \
            _mod.select_sample(self.ENTITIES, self.EDGES, seed=12459, size=5)

    def test_a_different_seed_selects_different_rows(self) -> None:
        assert _mod.select_sample(self.ENTITIES, self.EDGES, seed=1, size=5) != \
            _mod.select_sample(self.ENTITIES, self.EDGES, seed=2, size=5)

    def test_a_population_smaller_than_size_is_taken_whole(self) -> None:
        choice = _mod.select_sample(self.ENTITIES[:3], self.EDGES[:2], seed=1, size=5)

        assert sorted(row['uuid'] for row in choice.entities) == ['e000', 'e001', 'e002']
        assert sorted(row['uuid'] for row in choice.edges) == ['r000', 'r001']


class TestRefusingDoubles:
    @pytest.mark.asyncio
    async def test_the_embedder_returns_the_sampled_vector_for_a_sampled_text(self) -> None:
        embedder = _mod.SampledVectorEmbedder(_sample())

        assert await embedder.create('fact number 2') == list(_vector(102))
        assert await embedder.create(['entity name 1']) == list(_vector(1))
        assert await embedder.create_batch(['entity name 0', 'fact number 3']) == [
            list(_vector(0)), list(_vector(103))]

    @pytest.mark.asyncio
    async def test_the_embedder_refuses_an_unsampled_text_naming_it(self) -> None:
        embedder = _mod.SampledVectorEmbedder(_sample())

        with pytest.raises(_mod.UnsampledText, match='an invented query'):
            await embedder.create('an invented query')

    @pytest.mark.asyncio
    async def test_the_llm_double_refuses_every_generate_call(self) -> None:
        from graphiti_core.prompts.models import Message

        llm = _mod.RefusingLLMClient()

        with pytest.raises(_mod.LLMCallRefused):
            await llm.generate_response([Message(role='user', content='extract entities')])

    @pytest.mark.asyncio
    async def test_the_cross_encoder_double_refuses_ranking(self) -> None:
        with pytest.raises(_mod.LLMCallRefused):
            await _mod.RefusingCrossEncoder().rank('query', ['passage'])


class TestEpisodeWriteBatch:
    def test_the_batch_has_one_episode_three_entities_two_edges_and_their_mentions(self) -> None:
        batch = _mod.episode_write_batch(_sample(), 1, 0)

        assert isinstance(batch.episode, EpisodicNode)
        assert len(batch.entities) == 3 and all(isinstance(n, EntityNode) for n in batch.entities)
        assert len(batch.entity_edges) == 2 and all(isinstance(e, EntityEdge) for e in batch.entity_edges)
        assert all(isinstance(m, EpisodicEdge) for m in batch.mentions)
        assert {(m.source_node_uuid, m.target_node_uuid) for m in batch.mentions} == {
            (batch.episode.uuid, node.uuid) for node in batch.entities}
        entity_uuids = {node.uuid for node in batch.entities}
        for edge in batch.entity_edges:
            assert {edge.source_node_uuid, edge.target_node_uuid} <= entity_uuids
            assert edge.episodes == [batch.episode.uuid]
        groups = {batch.episode.group_id, *(n.group_id for n in batch.entities),
                  *(e.group_id for e in batch.entity_edges), *(m.group_id for m in batch.mentions)}
        assert groups == {GRAPH}

    def test_every_node_and_edge_carries_a_sampled_embedding(self) -> None:
        sample = _sample()
        sampled_names = {entity.name_embedding for entity in sample.entities}
        sampled_facts = {edge.fact_embedding for edge in sample.edges}

        batch = _mod.episode_write_batch(sample, 2, 5)

        assert all(tuple(node.name_embedding) in sampled_names for node in batch.entities)
        assert all(tuple(edge.fact_embedding) in sampled_facts for edge in batch.entity_edges)

    def test_the_same_round_and_iteration_give_identical_writes(self) -> None:
        def dumped(batch: Any) -> list[dict]:
            return [model.model_dump() for model in (batch.episode, *batch.entities, *batch.entity_edges,
                                                     *batch.mentions)]

        assert dumped(_mod.episode_write_batch(_sample(), 3, 4)) == dumped(_mod.episode_write_batch(_sample(), 3, 4))

    def test_ids_are_uuid5_and_differ_across_rounds_and_iterations(self) -> None:
        def ids(batch: Any) -> set[str]:
            return {batch.episode.uuid, *(n.uuid for n in batch.entities), *(e.uuid for e in batch.entity_edges),
                    *(m.uuid for m in batch.mentions)}

        base = ids(_mod.episode_write_batch(_sample(), 1, 0))

        assert all(uuid.UUID(value).version == 5 for value in base)
        assert len(base) == 1 + 3 + 2 + 3
        assert base.isdisjoint(ids(_mod.episode_write_batch(_sample(), 2, 0)))
        assert base.isdisjoint(ids(_mod.episode_write_batch(_sample(), 1, 1)))


def _recording_op(name: str, recorder: Any, clock: FakeClock, calls: list[tuple[str, int]],
                  kind: Any = None) -> Any:
    """An op that notes one Cypher per call on *recorder*, as RecordingGraph does, and yields once."""

    async def call(i: int) -> None:
        recorder.note(f'MATCH ({name}) RETURN {i}', {'i': i, 'routing_': 'r'})
        calls.append((name, i))
        clock.now += 0.001
        await asyncio.sleep(0)

    return _mod.Op(name, kind or _mod.OpKind.READ, call)


SHAPE = _mod.WorkloadShape(read_iterations=4, write_iterations=2, concurrency=3, concurrent_ops=40)


class TestRunSequential:
    @pytest.mark.asyncio
    async def test_cypher_is_captured_from_the_warm_up_call_only(self) -> None:
        recorder, clock, calls = _mod.CypherRecorder(), FakeClock(), []
        ops = [_recording_op('a', recorder, clock, calls), _recording_op('w', recorder, clock, calls, _mod.OpKind.WRITE)]

        record = await _mod.run_sequential(ops, SHAPE, recorder, clock)

        assert [(op, cypher) for op, cypher, _ in recorder.captured] == [
            ('a', 'MATCH (a) RETURN 0'), ('w', 'MATCH (w) RETURN 0')]
        assert calls == [('a', i) for i in range(5)] + [('w', i) for i in range(3)]
        assert (record['a']['summary']['n'], record['w']['summary']['n']) == (4, 2)
        assert recorder.op is None

    @pytest.mark.asyncio
    async def test_a_clean_warm_up_that_records_no_cypher_fails_the_run(self) -> None:
        recorder, clock = _mod.CypherRecorder(), FakeClock()

        async def unrecorded(i: int) -> None:
            clock.now += 0.001

        with pytest.raises(_mod.CypherNotCaptured, match='edges_by_node'):
            await _mod.run_sequential([_mod.Op('edges_by_node', _mod.OpKind.TRAVERSAL, unrecorded)], SHAPE,
                                      recorder, clock)

    @pytest.mark.asyncio
    async def test_a_warm_up_that_fails_before_any_query_is_recorded_not_raised(self) -> None:
        recorder, clock = _mod.CypherRecorder(), FakeClock()

        async def refused(i: int) -> None:
            raise _mod.UnsampledText('no sampled vector for text')

        record = await _mod.run_sequential([_mod.Op('search_nodes', _mod.OpKind.READ, refused)], SHAPE,
                                           recorder, clock)

        assert record['search_nodes']['warm_up_errors'] == {
            'UnsampledText': {'count': 1, 'first_message': 'no sampled vector for text'}}
        assert record['search_nodes']['summary'] is None


class TestRunConcurrent:
    @staticmethod
    def _ops(calls: list[tuple[str, int]], recorder: Any = None) -> list[Any]:
        recorder, clock = recorder or _mod.CypherRecorder(), FakeClock()
        return [_recording_op(name, recorder, clock, calls) for name in ('a', 'b', 'c')] + [
            _recording_op('w', recorder, clock, calls, _mod.OpKind.WRITE)]

    @pytest.mark.asyncio
    async def test_the_same_seed_draws_the_same_ops_at_the_same_indices(self) -> None:
        first: list[tuple[str, int]] = []
        second: list[tuple[str, int]] = []
        other: list[tuple[str, int]] = []

        await _mod.run_concurrent(self._ops(first), SHAPE, '7:1', FakeClock())
        await _mod.run_concurrent(self._ops(second), SHAPE, '7:1', FakeClock())
        await _mod.run_concurrent(self._ops(other), SHAPE, '7:2', FakeClock())

        assert len(first) == SHAPE.concurrent_ops
        assert Counter(first) == Counter(second)
        assert Counter(first) != Counter(other)

    @pytest.mark.asyncio
    async def test_concurrent_indices_never_reuse_a_sequential_index(self) -> None:
        calls: list[tuple[str, int]] = []
        recorder = _mod.CypherRecorder()
        ops = self._ops(calls, recorder)

        await _mod.run_sequential(ops, SHAPE, recorder, FakeClock())
        sequential = len(calls)
        await _mod.run_concurrent(ops, SHAPE, '7:1', FakeClock())

        concurrent_indices = [i for _, i in calls[sequential:]]
        assert min(concurrent_indices) > max(i for _, i in calls[:sequential])
        assert len(set(concurrent_indices)) == SHAPE.concurrent_ops
        write_indices = [i for name, i in calls if name == 'w']
        assert len(write_indices) == len(set(write_indices))


class ExplainingGraph:
    def __init__(self, refused: set[str]) -> None:
        self.refused = refused
        self.explained: list[tuple[str, dict]] = []

    async def explain(self, cypher: str, params: dict | None = None) -> ExecutionPlan:
        self.explained.append((cypher, dict(params or {})))
        if cypher in self.refused:
            raise ResponseError("'node' not defined")
        return ExecutionPlan(['Results', '    Project'])


class GraphClient:
    def __init__(self, graph: Any) -> None:
        self.graph = graph

    def select_graph(self, name: str) -> Any:
        assert name == GRAPH
        return self.graph


class TestExplainCaptured:
    @pytest.mark.asyncio
    async def test_each_cypher_is_explained_once_without_the_routing_param_naming_every_op(self) -> None:
        graph = ExplainingGraph(refused={'Q2'})
        captured = [
            ('search_edges', 'Q1', {'q': 1, 'routing_': 'r'}),
            ('search_centered', 'Q1', {'q': 2, 'routing_': 'r'}),
            ('search_edges', 'Q1', {'q': 3, 'routing_': 'r'}),
            ('edge_bfs_d1', 'Q2', {'x': 1, 'routing_': 'r'}),
        ]

        plans = await _mod.explain_captured(GraphClient(graph), GRAPH, captured)

        assert graph.explained == [('Q1', {'q': 1}), ('Q2', {'x': 1})]
        assert plans == [
            {'ops': ['search_edges', 'search_centered'], 'cypher': 'Q1', 'operators': ['Results', 'Project']},
            {'ops': ['edge_bfs_d1'], 'cypher': 'Q2', 'explain_error': "ResponseError: 'node' not defined"},
        ]


class ReadResult:
    def __init__(self, rows: list) -> None:
        self.result_set = rows


class SampleSourceGraph:
    """Answers read_sample's census, paged population and detail reads; ``unseen_entities`` are counted but
    never paged, as on a server whose row cap truncated the read."""

    PAGE_BOUNDS = re.compile(r'SKIP (\d+) LIMIT (\d+)')

    def __init__(self, entities: list[list], edge_rows: list[list], *, unseen_entities: int = 0) -> None:
        self.entities = sorted(entities)
        self.edge_rows = sorted(edge_rows, key=lambda row: (row[0], row[3], row[4]))
        self.unseen_entities = unseen_entities

    async def ro_query(self, query: str, params: dict | None = None, timeout: int | None = None) -> ReadResult:
        edge_uuids = sorted({row[0] for row in self.edge_rows})
        if query == _mod.ENTITY_CENSUS:
            return ReadResult([[len(self.entities) + self.unseen_entities]])
        if query == _mod.EDGE_CENSUS:
            return ReadResult([[len(edge_uuids)]])
        if query.startswith(_mod.ENTITY_POPULATION.partition('{skip}')[0]):
            return ReadResult(self._page(query, [[row[0]] for row in self.entities]))
        if query.startswith(_mod.EDGE_POPULATION.partition('{skip}')[0]):
            return ReadResult(self._page(query, [[uuid_] for uuid_ in edge_uuids]))
        assert params is not None
        if query == _mod.ENTITY_DETAILS:
            return ReadResult([row for row in self.entities if row[0] in params['uuids']])
        if query == _mod.EDGE_DETAILS:
            return ReadResult([row for row in self.edge_rows if row[0] in params['uuids']])
        raise AssertionError(f'unexpected read {query!r}')

    def _page(self, query: str, rows: list) -> list:
        bounds = self.PAGE_BOUNDS.search(query)
        assert bounds is not None, query
        skip, limit = int(bounds.group(1)), int(bounds.group(2))
        return rows[skip:skip + limit]


ENTITY_ROWS = [[f'e{n}', f'entity name {n}', list(_vector(n))] for n in range(3)]
EDGE_ROWS = [
    ['r0', 'fact number 0', list(_vector(100)), 'e0', 'e1'],
    ['r1', 'fact number 1', list(_vector(101)), 'e1', 'e2'],
    ['r1', 'fact number 1', list(_vector(101)), 'e2', 'e0'],
]


class TestReadSample:
    @pytest.mark.asyncio
    async def test_a_duplicated_edge_uuid_is_sampled_once_from_its_first_row(self) -> None:
        sample, populations = await _mod.read_sample(GraphClient(SampleSourceGraph(ENTITY_ROWS, EDGE_ROWS)), GRAPH,
                                                     seed=7, size=10)

        assert populations == {'entities': 3, 'edges': 2}
        assert [entity.uuid for entity in sample.entities] == ['e0', 'e1', 'e2']
        assert [(edge.uuid, edge.source_uuid, edge.target_uuid) for edge in sample.edges] == [
            ('r0', 'e0', 'e1'), ('r1', 'e1', 'e2')]
        assert sample.edges[0].fact_embedding == _vector(100)

    @pytest.mark.asyncio
    async def test_a_population_short_of_its_census_is_refused(self) -> None:
        graph = SampleSourceGraph(ENTITY_ROWS, EDGE_ROWS, unseen_entities=2)

        with pytest.raises(_mod.IncompleteSample, match='entities'):
            await _mod.read_sample(GraphClient(graph), GRAPH, seed=7, size=10)


class Reached(Exception):
    pass


def _reach(endpoint: Any, recorder: Any) -> Any:
    raise Reached(endpoint)


class TestEndpointGuard:
    @pytest.fixture
    def commands(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
        monkeypatch.setenv('GRAPHITI_TELEMETRY_ENABLED', 'false')
        sample_file = tmp_path / 'sample.json'
        sample_file.write_text(json.dumps(_sample().to_json()))
        return {
            'sample': ['sample', '--graph', GRAPH, '--seed', '1', '--size', '5'],
            'run': ['run', '--graph', GRAPH, '--sample', str(sample_file), '--round', '1', '--label', 'v418-r1',
                    '--read-iterations', '2', '--write-iterations', '1', '--concurrency', '2',
                    '--concurrent-ops', '4'],
        }

    @pytest.mark.parametrize('command', ['sample', 'run'])
    def test_production_is_refused_before_connecting(self, command: str, commands: dict[str, list[str]],
                                                     tmp_path: Path) -> None:
        connected = []
        argv = commands[command]

        rc = _mod.main([argv[0], '--host', '127.0.0.1', '--port', '6379', *argv[1:], '--out',
                        str(tmp_path / 'r.json')], connect=lambda endpoint, recorder: connected.append(endpoint))

        assert rc != 0
        assert connected == []
        assert not (tmp_path / 'r.json').exists()

    @pytest.mark.parametrize('command', ['sample', 'run'])
    def test_a_private_port_connects_through_the_injected_factory(self, command: str,
                                                                  commands: dict[str, list[str]],
                                                                  tmp_path: Path) -> None:
        argv = commands[command]

        with pytest.raises(Reached) as reached:
            _mod.main([argv[0], '--host', '127.0.0.1', '--port', '32801', *argv[1:], '--out',
                       str(tmp_path / 'r.json')], connect=_reach)

        assert reached.value.args[0].port == 32801
