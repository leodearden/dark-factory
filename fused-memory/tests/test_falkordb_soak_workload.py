"""fused-memory/scripts/falkordb_soak_workload.py: the deterministic soak workload's decision logic (task 12459).

Unit tests only. The workload's timing loop runs over a fake clock that each
fake op advances itself, so a sample's latency is fixed by the op, not by how
often the loop reads the clock. The sample, the embedder double and the write
batches are checked for the determinism that lets two servers receive
identical inputs.
"""

import random
import uuid
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module
from falkordb.execution_plan import ExecutionPlan
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.nodes import EntityNode, EpisodicNode

from fused_memory.config.falkordb_endpoints import ProductionFalkorDBTarget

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
    async def test_one_latency_per_success_and_errors_counted_by_type(self) -> None:
        clock = FakeClock()
        calls: list[int] = []

        async def call(i: int) -> None:
            calls.append(i)
            clock.now += 0.001 * (i + 1)
            if i == 1:
                raise TimeoutError('slow')
            if i == 3:
                raise KeyError('gone')

        run = await _mod.run_op_iterations(_mod.Op('flaky', _mod.OpKind.READ, call), 5, clock)

        assert calls == [0, 1, 2, 3, 4]
        assert run.samples_ms == pytest.approx((1.0, 3.0, 5.0))
        assert run.errors == {'TimeoutError': 1, 'KeyError': 1}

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


class TestPlanOperators:
    def test_operators_are_listed_depth_first_with_their_arguments(self) -> None:
        plan = ExecutionPlan([
            'Results',
            '    Project',
            '        Apply',
            '            Node By Index Scan | (n:Entity)',
            '            Conditional Traverse | (n)-[e:RELATES_TO]->(m)',
            '                Argument',
        ])

        assert _mod.plan_operators(plan) == (
            'Results',
            'Project',
            'Apply',
            'Node By Index Scan | (n:Entity)',
            'Conditional Traverse | (n)-[e:RELATES_TO]->(m)',
            'Argument',
        )


class TestEndpointGuard:
    def test_the_guard_raises_the_shared_production_error(self) -> None:
        with pytest.raises(ProductionFalkorDBTarget):
            _mod.require_soak_endpoint('localhost', 6379)

    def test_a_private_loopback_port_is_accepted(self) -> None:
        assert _mod.require_soak_endpoint('127.0.0.1', 32801).port == 32801

    @pytest.mark.parametrize('command', [
        ['sample', '--graph', GRAPH, '--seed', '1', '--size', '5'],
        ['run', '--graph', GRAPH, '--sample', 'sample.json', '--round', '1', '--label', 'v418-r1',
         '--read-iterations', '2', '--write-iterations', '1', '--concurrency', '2', '--concurrent-ops', '4'],
    ])
    def test_production_is_refused_before_connecting(self, command: list[str], tmp_path: Path) -> None:
        connected = []

        rc = _mod.main([command[0], '--host', '127.0.0.1', '--port', '6379', *command[1:],
                        '--out', str(tmp_path / 'r.json')], connect=lambda endpoint: connected.append(endpoint))

        assert rc != 0
        assert connected == []
        assert not (tmp_path / 'r.json').exists()
