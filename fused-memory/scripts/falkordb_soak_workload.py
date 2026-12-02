"""Time a deterministic graphiti workload against one private soak FalkorDB server (task 12459).

``sample`` reads, read-only, a seeded sample of a loaded graph: Entity names
with their name embeddings and active RELATES_TO facts with their fact
embeddings and endpoints. ``run`` replays one round of a fixed op mix over
that sample through production's own driver class
(graphiti_client._MultiTenantFalkorDriver, with its FalkorEdgeSearch and
FalkorGraphOperations overrides) and GraphitiBackend: searches, entity reads,
RELATES_TO traversals and add_episode's database half (graphiti_core 0.28.2's
dedup reads from resolve_extracted_nodes/resolve_extracted_edges, then
add_nodes_and_edges_bulk). Each op runs one warm-up call with its Cypher
captured, then timed iterations, then a concurrent phase draws a seeded op
mix. Every distinct captured Cypher is EXPLAINed. Each error type an op raises
is counted with its first message.

No LLM is reached: queries embed through the sample's own vectors, and the
LLM and cross-encoder are doubles that refuse every call. Write ids are uuid5
of (round, iteration), so two servers given the same round end up holding
identical graphs.

Production is refused before any connection is made, by both subcommands,
and both connect through the one injectable client factory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from falkordb.asyncio import FalkorDB
from falkordb.asyncio.graph import AsyncGraph
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search import search as graphiti_search
from graphiti_core.search.search_config_recipes import (
    EDGE_HYBRID_SEARCH_RRF,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import edge_bfs_search
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.safe_io import atomic_write_text

from fused_memory.backends.falkor_server_identity import read_falkor_server_identity
from fused_memory.backends.graphiti_client import GraphitiBackend, _MultiTenantFalkorDriver
from fused_memory.backends.paged_read import paged_ro_query
from fused_memory.backends.relates_to_schema import ACTIVE_EDGE_PREDICATE, active_edge_filter
from fused_memory.config.falkordb_endpoints import FalkorEndpoint, ProductionFalkorDBTarget
from fused_memory.config.schema import FusedMemoryConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _falkordb_soak_common import (
    EXIT_REFUSED,
    plan_operators,
    read_server_versions,
    require_soak_endpoint,
)

EXIT_INCOMPLETE_SAMPLE = 3
ROUTING_PARAM = 'routing_'
SEARCH_RESULTS = 10
EPISODE_WINDOW = 10
BFS_DEPTHS = (1, 2, 3)
ENTITIES_PER_WRITE = 3
EDGES_PER_WRITE = ENTITIES_PER_WRITE - 1
WRITE_NAMESPACE = uuid.UUID('6c1b4f0e-12c4-5e59-9a62-0f6a1b2c3d4e')
WRITE_EPOCH = datetime(2026, 12, 2, tzinfo=UTC)
WRITE_EDGE_NAME = 'SOAK_RELATES'
DROPPED_OPS = {
    'add_episode extraction': 'LLM entity/edge extraction, dedup prompts and summaries are excluded by design: '
                              'their latency is the LLM, the same on both versions, and nondeterministic',
}

ENTITY_POPULATION = (
    'MATCH (n:Entity) WHERE n.name_embedding IS NOT NULL '
    'RETURN n.uuid ORDER BY n.uuid SKIP {skip} LIMIT {limit}'
)
ENTITY_CENSUS = 'MATCH (n:Entity) WHERE n.name_embedding IS NOT NULL RETURN count(n)'
EDGE_POPULATION = (
    f'MATCH (:Entity)-[e:RELATES_TO]->(:Entity) WHERE {ACTIVE_EDGE_PREDICATE} AND e.fact_embedding IS NOT NULL '
    'RETURN e.uuid ORDER BY e.uuid SKIP {skip} LIMIT {limit}'
)
EDGE_CENSUS = (
    f'MATCH (:Entity)-[e:RELATES_TO]->(:Entity) WHERE {ACTIVE_EDGE_PREDICATE} AND e.fact_embedding IS NOT NULL '
    'RETURN count(e)'
)
ENTITY_DETAILS = (
    'MATCH (n:Entity) WHERE n.uuid IN $uuids '
    'RETURN n.uuid, n.name, n.name_embedding ORDER BY n.uuid'
)
EDGE_DETAILS = (
    'MATCH (s:Entity)-[e:RELATES_TO]->(t:Entity) WHERE e.uuid IN $uuids '
    'RETURN e.uuid, e.fact, e.fact_embedding, s.uuid, t.uuid ORDER BY e.uuid, s.uuid, t.uuid'
)


@dataclass(frozen=True)
class LatencySummary:
    n: int
    p50_ms: float
    p95_ms: float
    max_ms: float


def latency_summary(samples_ms: Sequence[float], *, op: str) -> LatencySummary:
    if not samples_ms:
        raise ValueError(f'op {op!r} has no latency samples to summarise')
    ordered = sorted(samples_ms)

    def nearest_rank(percent: int) -> float:
        return ordered[-(-percent * len(ordered) // 100) - 1]

    return LatencySummary(len(ordered), nearest_rank(50), nearest_rank(95), ordered[-1])


class OpKind(StrEnum):
    READ = 'read'
    TRAVERSAL = 'traversal'
    WRITE = 'write'


@dataclass(frozen=True)
class Op:
    """One workload operation; ``call(i)`` runs it on the i-th sample item (items cycle)."""

    name: str
    kind: OpKind
    call: Callable[[int], Awaitable[object]]


@dataclass(frozen=True)
class Failure:
    error_type: str
    message: str


def error_tally(failures: Iterable[Failure]) -> dict[str, dict[str, Any]]:
    """Per error type, how many calls raised it and the first of their messages."""
    tally: dict[str, dict[str, Any]] = {}
    for failure in failures:
        entry = tally.setdefault(failure.error_type, {'count': 0, 'first_message': failure.message})
        entry['count'] += 1
    return tally


@dataclass(frozen=True)
class OpRun:
    samples_ms: tuple[float, ...]
    failures: tuple[Failure, ...]

    @property
    def errors(self) -> dict[str, dict[str, Any]]:
        return error_tally(self.failures)


async def run_op_iterations(op: Op, n: int, clock: Callable[[], float], *, start: int = 0) -> OpRun:
    samples: list[float] = []
    failures: list[Failure] = []
    for i in range(start, start + n):
        began = clock()
        try:
            await op.call(i)
        except Exception as exc:
            failures.append(Failure(type(exc).__name__, str(exc)))
            continue
        samples.append((clock() - began) * 1000.0)
    return OpRun(tuple(samples), tuple(failures))


@dataclass(frozen=True)
class SampleChoice:
    entities: tuple[Mapping[str, Any], ...]
    edges: tuple[Mapping[str, Any], ...]


def select_sample(entity_rows: Iterable[Mapping[str, Any]], edge_rows: Iterable[Mapping[str, Any]],
                  seed: int, size: int) -> SampleChoice:
    rng = random.Random(seed)

    def draw(rows: Iterable[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
        ordered = sorted(rows, key=lambda row: row['uuid'])
        return tuple(rng.sample(ordered, min(size, len(ordered))))

    return SampleChoice(draw(entity_rows), draw(edge_rows))


@dataclass(frozen=True)
class SampledEntity:
    uuid: str
    name: str
    name_embedding: tuple[float, ...]


@dataclass(frozen=True)
class SampledEdge:
    uuid: str
    fact: str
    fact_embedding: tuple[float, ...]
    source_uuid: str
    target_uuid: str


@dataclass(frozen=True)
class Sample:
    graph: str
    seed: int
    entities: tuple[SampledEntity, ...]
    edges: tuple[SampledEdge, ...]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Sample:
        return cls(
            graph=data['graph'],
            seed=data['seed'],
            entities=tuple(SampledEntity(e['uuid'], e['name'], tuple(e['name_embedding']))
                           for e in data['entities']),
            edges=tuple(SampledEdge(e['uuid'], e['fact'], tuple(e['fact_embedding']), e['source_uuid'],
                                    e['target_uuid']) for e in data['edges']),
        )


class UnsampledText(LookupError):
    pass


class SampledVectorEmbedder(EmbedderClient):
    """Embeds exactly the sample's entity names and edge facts, to the vectors stored with them."""

    def __init__(self, sample: Sample) -> None:
        self._vectors: dict[str, tuple[float, ...]] = {}
        for text, vector in [*((e.name, e.name_embedding) for e in sample.entities),
                             *((e.fact, e.fact_embedding) for e in sample.edges)]:
            self._vectors.setdefault(self._key(text), vector)

    @staticmethod
    def _key(text: str) -> str:
        return text.replace('\n', ' ')

    def _vector(self, text: str) -> list[float]:
        vector = self._vectors.get(self._key(text))
        if vector is None:
            raise UnsampledText(f'no sampled vector for text {text!r}; the soak embeds only sampled texts')
        return list(vector)

    async def create(self, input_data: Any) -> list[float]:
        if isinstance(input_data, str):
            return self._vector(input_data)
        texts = list(input_data)
        if len(texts) != 1 or not isinstance(texts[0], str):
            raise UnsampledText(f'the soak embedder takes one text, got {texts!r}')
        return self._vector(texts[0])

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in input_data_list]


class LLMCallRefused(RuntimeError):
    pass


class RefusingLLMClient(LLMClient):
    def __init__(self) -> None:
        super().__init__(None)

    async def _generate_response(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise LLMCallRefused('the soak workload reaches no LLM')

    async def generate_response(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise LLMCallRefused('the soak workload reaches no LLM')


class RefusingCrossEncoder(CrossEncoderClient):
    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        raise LLMCallRefused('the soak workload reaches no cross-encoder')


@dataclass(frozen=True)
class WriteBatch:
    episode: EpisodicNode
    entities: tuple[EntityNode, ...]
    entity_edges: tuple[EntityEdge, ...]
    mentions: tuple[EpisodicEdge, ...]


def episode_write_batch(sample: Sample, round_no: int, i: int) -> WriteBatch:
    """An episode re-mentioning sampled entities and restating sampled facts, under fresh uuid5 ids."""
    graph = sample.graph

    def mint(part: str) -> str:
        return str(uuid.uuid5(WRITE_NAMESPACE, f'{graph}/round-{round_no}/iteration-{i}/{part}'))

    at = WRITE_EPOCH + timedelta(hours=round_no, seconds=i)
    tag = f'r{round_no} i{i}'
    named = [sample.entities[(ENTITIES_PER_WRITE * i + k) % len(sample.entities)] for k in range(ENTITIES_PER_WRITE)]
    stated = [sample.edges[(EDGES_PER_WRITE * i + k) % len(sample.edges)] for k in range(EDGES_PER_WRITE)]
    entities = tuple(
        EntityNode(uuid=mint(f'entity-{k}'), name=entity.name, group_id=graph, created_at=at,
                   name_embedding=list(entity.name_embedding))
        for k, entity in enumerate(named)
    )
    episode_uuid = mint('episode')
    edges = tuple(
        EntityEdge(uuid=mint(f'edge-{k}'), group_id=graph, source_node_uuid=entities[k].uuid,
                   target_node_uuid=entities[k + 1].uuid, name=WRITE_EDGE_NAME, fact=edge.fact,
                   episodes=[episode_uuid], created_at=at, valid_at=at, fact_embedding=list(edge.fact_embedding))
        for k, edge in enumerate(stated)
    )
    episode = EpisodicNode(uuid=episode_uuid, name=f'soak episode {tag}', group_id=graph, source=EpisodeType.text,
                           source_description='falkordb 6.2.1 soak workload', content=f'soak episode {tag}',
                           valid_at=at, created_at=at, entity_edges=[edge.uuid for edge in edges])
    mentions = tuple(
        EpisodicEdge(uuid=mint(f'mention-{k}'), group_id=graph, source_node_uuid=episode_uuid,
                     target_node_uuid=node.uuid, created_at=at)
        for k, node in enumerate(entities)
    )
    return WriteBatch(episode, entities, edges, mentions)


@dataclass
class CypherRecorder:
    """Captures (op, cypher, params) for every query issued while an op name is set."""

    op: str | None = None
    captured: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)

    def note(self, cypher: str, params: Mapping[str, Any] | None) -> None:
        if self.op is not None:
            self.captured.append((self.op, cypher, dict(params or {})))

    def captured_for(self, op: str) -> int:
        return sum(captured_op == op for captured_op, _, _ in self.captured)


class RecordingGraph(AsyncGraph):
    def __init__(self, client: Any, name: str, recorder: CypherRecorder) -> None:
        super().__init__(client, name)
        self._recorder = recorder

    async def _query(self, q: str, params: dict[str, object] | None = None, timeout: int | None = None,
                     read_only: bool = False) -> Any:
        self._recorder.note(q, params)
        return await super()._query(q, params=params, timeout=timeout, read_only=read_only)


class RecordingFalkorDB(FalkorDB):
    def __init__(self, *, host: str, port: int, recorder: CypherRecorder) -> None:
        super().__init__(host=host, port=port)
        self.recorder = recorder

    def select_graph(self, graph_id: str) -> AsyncGraph:
        return RecordingGraph(self, graph_id, self.recorder)


ClientFactory = Callable[[FalkorEndpoint, CypherRecorder], Any]


def recording_client(endpoint: FalkorEndpoint, recorder: CypherRecorder) -> RecordingFalkorDB:
    return RecordingFalkorDB(host=endpoint.host, port=endpoint.port, recorder=recorder)


class CypherNotCaptured(RuntimeError):
    """A warm-up call succeeded but no Cypher was recorded, so its plans would be silently missing."""


class IncompleteSample(RuntimeError):
    pass


async def read_sample(client: Any, graph_name: str, *, seed: int, size: int) -> tuple[Sample, dict[str, int]]:
    graph = client.select_graph(graph_name)
    populations = {}
    for key, page, census in (('entities', ENTITY_POPULATION, ENTITY_CENSUS), ('edges', EDGE_POPULATION, EDGE_CENSUS)):
        read = await paged_ro_query(graph, page, census)
        if not read.complete:
            raise IncompleteSample(f'{key} population read was incomplete: {read.reason}')
        populations[key] = [{'uuid': row[0]} for row in read.rows]
    choice = select_sample(populations['entities'], populations['edges'], seed=seed, size=size)
    entities = await graph.ro_query(ENTITY_DETAILS, {'uuids': [row['uuid'] for row in choice.entities]})
    edges = await graph.ro_query(EDGE_DETAILS, {'uuids': [row['uuid'] for row in choice.edges]})
    sample = Sample(
        graph=graph_name,
        seed=seed,
        entities=tuple(SampledEntity(u, n, tuple(v)) for u, n, v in _first_per_uuid(entities.result_set)),
        edges=tuple(SampledEdge(u, f, tuple(v), s, t) for u, f, v, s, t in _first_per_uuid(edges.result_set)),
    )
    return sample, {key: len(rows) for key, rows in populations.items()}


def _first_per_uuid(rows: Iterable[Sequence[Any]]) -> list[Sequence[Any]]:
    seen: dict[str, Sequence[Any]] = {}
    for row in rows:
        seen.setdefault(row[0], row)
    return [seen[key] for key in sorted(seen)]


def build_ops(backend: GraphitiBackend, graphiti: Graphiti, sample: Sample, round_no: int) -> tuple[Op, ...]:
    graph = sample.graph
    groups = [graph]
    driver = graphiti.driver
    clients = graphiti.clients
    edges = sample.edges
    entities = sample.entities

    def edge(i: int) -> SampledEdge:
        return edges[i % len(edges)]

    def entity(i: int) -> SampledEntity:
        return entities[i % len(entities)]

    def edge_search(fact: str, search_filter: SearchFilters) -> Awaitable[object]:
        return graphiti_search(clients, fact, groups, EDGE_HYBRID_SEARCH_RRF, search_filter)

    async def episode_write(i: int) -> None:
        """graphiti_core 0.28.2 add_episode's reads and writes, in its order, with every LLM step left out."""
        batch = episode_write_batch(sample, round_no, i)
        await asyncio.gather(*(graphiti_search(clients, node.name, groups, NODE_HYBRID_SEARCH_RRF, SearchFilters())
                               for node in batch.entities))
        between = await asyncio.gather(*(EntityEdge.get_between_nodes(driver, e.source_node_uuid, e.target_node_uuid)
                                         for e in batch.entity_edges))
        await asyncio.gather(*(edge_search(e.fact, SearchFilters(edge_uuids=[x.uuid for x in found]))
                               for e, found in zip(batch.entity_edges, between, strict=True)))
        await asyncio.gather(*(edge_search(e.fact, SearchFilters()) for e in batch.entity_edges))
        await add_nodes_and_edges_bulk(driver, [batch.episode], list(batch.mentions), list(batch.entities),
                                       list(batch.entity_edges), clients.embedder)

    def bfs(depth: int) -> Op:
        return Op(f'edge_bfs_d{depth}', OpKind.TRAVERSAL,
                  lambda i: edge_bfs_search(driver, [edge(i).source_uuid], depth, active_edge_filter(), groups))

    return (
        Op('search_edges', OpKind.READ,
           lambda i: backend.search(edge(i).fact, group_ids=groups, num_results=SEARCH_RESULTS)),
        Op('search_nodes', OpKind.READ,
           lambda i: backend.search_nodes(entity(i).name, group_ids=groups, max_nodes=SEARCH_RESULTS)),
        Op('search_centered', OpKind.TRAVERSAL,
           lambda i: backend.search(edge(i).fact, group_ids=groups, num_results=SEARCH_RESULTS,
                                    center_node_uuid=edge(i).source_uuid)),
        Op('retrieve_episodes', OpKind.READ, lambda i: backend.retrieve_episodes(groups, last_n=EPISODE_WINDOW)),
        Op('entity_by_uuid', OpKind.READ, lambda i: EntityNode.get_by_uuid(driver, entity(i).uuid)),
        Op('valid_edges_for_node', OpKind.TRAVERSAL,
           lambda i: backend.get_valid_edges_for_node(edge(i).source_uuid, group_id=graph)),
        Op('connected_entities', OpKind.TRAVERSAL,
           lambda i: backend.get_connected_entity_uuids(edge(i).source_uuid, group_id=graph)),
        Op('edges_by_node', OpKind.TRAVERSAL, lambda i: EntityEdge.get_by_node_uuid(driver, edge(i).source_uuid)),
        *(bfs(depth) for depth in BFS_DEPTHS),
        Op('episode_write', OpKind.WRITE, episode_write),
    )


@dataclass(frozen=True)
class WorkloadShape:
    read_iterations: int
    write_iterations: int
    concurrency: int
    concurrent_ops: int

    def iterations(self, op: Op) -> int:
        return self.write_iterations if op.kind is OpKind.WRITE else self.read_iterations


def _summary_record(run: OpRun, op: str) -> dict[str, Any]:
    return {'summary': asdict(latency_summary(run.samples_ms, op=op)) if run.samples_ms else None,
            'errors': run.errors}


async def run_sequential(ops: Sequence[Op], shape: WorkloadShape, recorder: CypherRecorder,
                         clock: Callable[[], float]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for op in ops:
        recorder.op = op.name
        try:
            warm_up = await run_op_iterations(op, 1, clock)
        finally:
            recorder.op = None
        if not warm_up.failures and not recorder.captured_for(op.name):
            raise CypherNotCaptured(f'op {op.name!r} ran its warm-up call cleanly but no Cypher was recorded: '
                                    'RecordingGraph no longer sees the queries the client issues')
        timed = await run_op_iterations(op, shape.iterations(op), clock, start=1)
        record[op.name] = {'kind': str(op.kind), 'warm_up_errors': warm_up.errors, **_summary_record(timed, op.name)}
    return record


async def run_concurrent(ops: Sequence[Op], shape: WorkloadShape, seed: str,
                         clock: Callable[[], float]) -> dict[str, Any]:
    rng = random.Random(seed)
    first_index = max(shape.read_iterations, shape.write_iterations) + 1
    queue: asyncio.Queue[tuple[Op, int]] = asyncio.Queue()
    for position in range(shape.concurrent_ops):
        queue.put_nowait((rng.choice(ops), first_index + position))
    samples: dict[str, list[float]] = {op.name: [] for op in ops}
    failures: dict[str, list[Failure]] = {op.name: [] for op in ops}

    async def worker() -> None:
        while not queue.empty():
            op, i = queue.get_nowait()
            run = await run_op_iterations(op, 1, clock, start=i)
            samples[op.name].extend(run.samples_ms)
            failures[op.name].extend(run.failures)

    began = clock()
    await asyncio.gather(*(worker() for _ in range(shape.concurrency)))
    wall_s = clock() - began
    return {
        'wall_s': wall_s,
        'ops_per_s': shape.concurrent_ops / wall_s if wall_s > 0 else None,
        'ops': {name: _summary_record(OpRun(tuple(samples[name]), tuple(failures[name])), name) for name in samples},
    }


async def explain_captured(client: Any, graph_name: str, captured: Sequence[tuple[str, str, dict[str, Any]]]
                           ) -> list[dict[str, Any]]:
    by_cypher: dict[str, tuple[list[str], dict[str, Any]]] = {}
    for op, cypher, params in captured:
        ops, _ = by_cypher.setdefault(cypher, ([], {k: v for k, v in params.items() if k != ROUTING_PARAM}))
        if op not in ops:
            ops.append(op)
    graph = client.select_graph(graph_name)
    plans = []
    for cypher, (ops, params) in by_cypher.items():
        entry: dict[str, Any] = {'ops': ops, 'cypher': cypher}
        try:
            entry['operators'] = list(plan_operators(await graph.explain(cypher, params)))
        except Exception as exc:
            entry['explain_error'] = f'{type(exc).__name__}: {exc}'
        plans.append(entry)
    return plans


async def read_server(client: Any) -> dict[str, Any]:
    versions = await read_server_versions(client)
    identity = await read_falkor_server_identity(client)
    return {**asdict(versions), 'run_id': identity.run_id}


def _loadavg() -> tuple[float, float, float]:
    return os.getloadavg()


async def run_workload(endpoint: FalkorEndpoint, sample: Sample, *, round_no: int, label: str,
                       shape: WorkloadShape, connect: ClientFactory = recording_client,
                       clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    recorder = CypherRecorder()
    client = connect(endpoint, recorder)
    driver = _MultiTenantFalkorDriver(falkor_db=client, database=sample.graph)
    embedder = SampledVectorEmbedder(sample)
    llm, cross_encoder = RefusingLLMClient(), RefusingCrossEncoder()
    backend = GraphitiBackend.with_driver(FusedMemoryConfig(), driver, registered_graph_ids=(sample.graph,),
                                          llm_client=llm, embedder=embedder, cross_encoder=cross_encoder)
    graphiti = Graphiti(graph_driver=driver, llm_client=llm, embedder=embedder, cross_encoder=cross_encoder)
    backend.client = graphiti
    record: dict[str, Any] = {'label': label, 'round': round_no, 'graph': sample.graph, 'seed': sample.seed,
                              'shape': asdict(shape), 'dropped_ops': DROPPED_OPS}
    try:
        record['server'] = await read_server(client)
        record['loadavg_start'] = _loadavg()
        record['started_at'] = datetime.now(UTC).isoformat(timespec='seconds')
        ops = build_ops(backend, graphiti, sample, round_no)
        record['sequential'] = await run_sequential(ops, shape, recorder, clock)
        record['concurrent'] = await run_concurrent(ops, shape, f'{sample.seed}:{round_no}', clock)
        record['finished_at'] = datetime.now(UTC).isoformat(timespec='seconds')
        record['loadavg_end'] = _loadavg()
        record['plans'] = await explain_captured(client, sample.graph, recorder.captured)
    finally:
        await backend.close()
    return record


async def _sample_and_close(client: Any, args: argparse.Namespace) -> dict[str, Any]:
    try:
        sample, populations = await read_sample(client, args.graph, seed=args.seed, size=args.size)
    finally:
        await client.aclose()
    return {**sample.to_json(), 'populations': populations,
            'read_at': datetime.now(UTC).isoformat(timespec='seconds')}


def _build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(description='Time a deterministic graphiti workload on a private soak FalkorDB.')
    common = LoudArgumentParser(add_help=False)
    common.add_argument('--host', required=True)
    common.add_argument('--port', type=int, required=True)
    common.add_argument('--graph', required=True)
    common.add_argument('--out', type=Path, required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    sample = commands.add_parser('sample', parents=[common], help='read a seeded sample, read-only')
    sample.add_argument('--seed', type=int, required=True)
    sample.add_argument('--size', type=int, required=True)
    run = commands.add_parser('run', parents=[common], help='time one workload round')
    run.add_argument('--sample', type=Path, required=True)
    run.add_argument('--round', type=int, required=True)
    run.add_argument('--label', required=True)
    run.add_argument('--read-iterations', type=int, required=True)
    run.add_argument('--write-iterations', type=int, required=True)
    run.add_argument('--concurrency', type=int, required=True)
    run.add_argument('--concurrent-ops', type=int, required=True)
    return parser


def main(argv: list[str] | None = None, *, connect: ClientFactory = recording_client) -> int:
    args = _build_parser().parse_args(argv)
    try:
        endpoint = require_soak_endpoint(args.host, args.port)
    except ProductionFalkorDBTarget as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    if args.command == 'sample':
        try:
            idle_recorder = CypherRecorder()
            record = asyncio.run(_sample_and_close(connect(endpoint, idle_recorder), args))
        except IncompleteSample as exc:
            print(f'INCOMPLETE: {exc}', file=sys.stderr)
            return EXIT_INCOMPLETE_SAMPLE
    else:
        sample = Sample.from_json(json.loads(args.sample.read_text()))
        if sample.graph != args.graph:
            print(f'REFUSED: sample is of graph {sample.graph!r}, not {args.graph!r}', file=sys.stderr)
            return EXIT_REFUSED
        os.environ.setdefault('GRAPHITI_TELEMETRY_ENABLED', 'false')
        shape = WorkloadShape(args.read_iterations, args.write_iterations, args.concurrency, args.concurrent_ops)
        record = asyncio.run(run_workload(endpoint, sample, round_no=args.round, label=args.label, shape=shape,
                                          connect=connect))
        record['endpoint'] = endpoint.uri
    atomic_write_text(args.out, json.dumps(record, indent=2) + '\n', mkdir=True)
    print(f'{args.command} on {endpoint.uri}: written to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(run_cli(main))
