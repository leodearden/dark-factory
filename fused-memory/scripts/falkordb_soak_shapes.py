"""Seed FalkorDB defect shapes on a private soak server and probe the task-7548 string range (task 12459).

``seed-aof-shape`` writes the shape behind FalkorDB #3483 into a server's AOF:
on ``soak_shape_<n>`` graphs, production's own index-creation statements
(falkor_indices.plan_index_statements: per-property RANGE, verbatim FULLTEXT),
a few Entity/RELATES_TO writes carrying the indexed properties, and a
GRAPH.DELETE on alternate cycles, so a deleted name is re-created and at least
one indexed graph survives. The restart soak then reloads that AOF. A statement
the server refuses is recorded and the shape goes on, as production's index
provisioning does.

``string-range`` repeats task 7543's measurement on a throwaway graph carrying
production's RANGE index set: 33 RELATES_TO edges, one per day from 2026-09-30
to 2026-11-01, read over the 2026-10-01..10 window with a raw ``<=`` and with
falkor_string_bounds.exact_string_upper_bound, against a client-side truth.
On FalkorDB 4.18 the raw read returned 19 rows where 9 are true
(plans/falkordb-resultset-cap-audit.md). ``--real-graph`` adds read-only raw
and exact counts on a loaded graph.

Production is refused before any connection is made.

It does not call the store-mutation preflight. That preflight guards the
shared mem0/Qdrant store, and this script touches neither: it constructs no
MemoryService and no Qdrant client. It writes FalkorDB only on a
non-production server (``require_soak_endpoint``), and each of its two
deletes removes a graph this run created, because both commands refuse to
start on a graph name the server already holds (``_refuse_existing``). That
reasoning dies if the script gains a MemoryService, a Qdrant client, a target
that can be production, or a delete of a graph it did not create.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from falkordb.asyncio import FalkorDB
from redis.exceptions import ResponseError
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.safe_io import atomic_write_text

from fused_memory.backends.falkor_indices import (
    await_index_catalog_settled,
    expected_index_set,
    plan_index_statements,
    range_create_statement,
    read_index_records,
)
from fused_memory.backends.falkor_string_bounds import exact_string_upper_bound
from fused_memory.config.falkordb_endpoints import (
    FalkorEndpoint,
    ProductionFalkorDBTarget,
    is_production_falkordb,
)

SHAPE_GRAPH_PREFIX = 'soak_shape_'
SHAPE_EDGES_PER_CYCLE = 3
SHAPE_WRITE = (
    'UNWIND range(1, $count) AS i '
    "CREATE (:Entity {uuid: $tag + '-a-' + toString(i), name: 'soak entity a ' + toString(i), "
    'group_id: $group_id, created_at: $at})'
    "-[:RELATES_TO {uuid: $tag + '-e-' + toString(i), name: 'SOAK_RELATES', fact: 'soak fact ' + toString(i), "
    'group_id: $group_id, valid_at: $at, created_at: $at}]->'
    "(:Entity {uuid: $tag + '-b-' + toString(i), name: 'soak entity b ' + toString(i), "
    'group_id: $group_id, created_at: $at})'
)
SHAPE_TIMESTAMP = '2026-12-02T00:00:00+00:00'

WINDOW_START = '2026-10-01T00:00:00Z'
WINDOW_END = '2026-10-10T00:00:00Z'
WINDOW_VALID_ATS = (
    '2026-09-30T12:00:00+00:00',
    *(f'2026-10-{day:02d}T12:00:00+00:00' for day in range(1, 32)),
    '2026-11-01T12:00:00+00:00',
)
SEED_WINDOW_EDGE = (
    'CREATE (:Entity {uuid: $a})'
    "-[:RELATES_TO {uuid: $u, valid_at: $v, fact: 'f', name: 'n'}]->"
    '(:Entity {uuid: $b})'
)
RAW_WINDOW = 'MATCH ()-[e:RELATES_TO]->() WHERE e.valid_at >= $start AND e.valid_at <= $end RETURN '
EXACT_WINDOW = (
    'MATCH ()-[e:RELATES_TO]->() WHERE e.valid_at >= $start AND '
    + exact_string_upper_bound('e.valid_at', 'end', inclusive=True) + ' RETURN '
)
REAL_UUID_UPPER = '80000000'
RAW_UUID = 'MATCH (n:Entity) WHERE n.uuid < $upper RETURN count(n)'
EXACT_UUID = (
    'MATCH (n:Entity) WHERE ' + exact_string_upper_bound('n.uuid', 'upper', inclusive=False)
    + ' RETURN count(n)'
)
COUNT_READ_TIMEOUT_MS = 300_000
INDEX_SETTLE_TIMEOUT_S = 60.0
EXIT_REFUSED = 2


def require_soak_endpoint(host: str, port: int) -> FalkorEndpoint:
    endpoint = FalkorEndpoint(host, port)
    if is_production_falkordb(endpoint):
        raise ProductionFalkorDBTarget(
            f'{endpoint.uri} is the production FalkorDB; the soak shapes write only to private soak containers'
        )
    return endpoint


class ShapeGraphExists(RuntimeError):
    pass


@dataclass(frozen=True)
class ShapeSeedResult:
    cycles: int
    index_statements: int
    refused_statements: int
    refusals: tuple[str, ...]
    deletes: int
    surviving_graphs: tuple[str, ...]


async def seed_aof_shape(client: Any, cycles: int, *, prefix: str = SHAPE_GRAPH_PREFIX) -> ShapeSeedResult:
    if cycles < 2:
        raise ValueError(f'cycles must be at least 2 so that a deleted name is re-created and one graph '
                         f'survives; got {cycles}')
    names = [f'{prefix}{cycle // 2}' for cycle in range(cycles)]
    await _refuse_existing(client, set(names))
    statements = [statement for statement, _ in plan_index_statements(expected_index_set())]
    issued = refused = deletes = 0
    refusals: set[str] = set()
    alive: set[str] = set()
    for cycle, name in enumerate(names):
        graph = client.select_graph(name)
        for statement in statements:
            try:
                await graph.query(statement)
            except ResponseError as exc:
                refused += 1
                refusals.add(str(exc))
                continue
            issued += 1
        await graph.query(SHAPE_WRITE, {'count': SHAPE_EDGES_PER_CYCLE, 'tag': f'{name}-c{cycle}',
                                        'group_id': name, 'at': SHAPE_TIMESTAMP})
        alive.add(name)
        if cycle % 2 == 0:
            await graph.delete()
            deletes += 1
            alive.discard(name)
    return ShapeSeedResult(cycles, issued, refused, tuple(sorted(refusals)), deletes, tuple(sorted(alive)))


async def _refuse_existing(client: Any, names: set[str]) -> None:
    clash = sorted(names & {str(graph) for graph in await client.list_graphs()})
    if clash:
        raise ShapeGraphExists(f'graph(s) {clash} already exist on this server; the shape must start from '
                               'absent graphs, so nothing was written')


@dataclass(frozen=True)
class StringRangeVerdict:
    raw: int
    exact: int
    truth: int
    exact_matches_truth: bool
    raw_is_superset: bool
    raw_matches_truth: bool


def string_range_verdict(raw_uuids: set[str], exact_uuids: set[str], truth_uuids: set[str]) -> StringRangeVerdict:
    return StringRangeVerdict(
        raw=len(raw_uuids),
        exact=len(exact_uuids),
        truth=len(truth_uuids),
        exact_matches_truth=exact_uuids == truth_uuids,
        raw_is_superset=raw_uuids > truth_uuids,
        raw_matches_truth=raw_uuids == truth_uuids,
    )


@dataclass(frozen=True)
class StringRangeProbe:
    graph_name: str
    window_start: str
    window_end: str
    seeded_edges: int
    range_indexes: int
    verdict: StringRangeVerdict
    raw_plan: tuple[str, ...]
    exact_plan: tuple[str, ...]


async def settle_indexes(graph: Any) -> None:
    """Wait until every index on *graph* is OPERATIONAL: a read during construction is not an index read."""
    await await_index_catalog_settled(partial(read_index_records, graph), graph_name=graph.name,
                                      timeout_s=INDEX_SETTLE_TIMEOUT_S)


async def probe_string_range(client: Any, *, graph_name: str,
                             settle: Callable[[Any], Awaitable[None]] = settle_indexes) -> StringRangeProbe:
    await _refuse_existing(client, {graph_name})
    graph = client.select_graph(graph_name)
    params = {'start': WINDOW_START, 'end': WINDOW_END}
    try:
        range_specs = sorted(spec for spec in expected_index_set() if spec[3] == 'RANGE')
        for spec in range_specs:
            await graph.query(range_create_statement(spec))
        seeded: dict[str, str] = {}
        for valid_at in WINDOW_VALID_ATS:
            edge_uuid = str(uuid.uuid4())
            await graph.query(SEED_WINDOW_EDGE, {'a': str(uuid.uuid4()), 'b': str(uuid.uuid4()),
                                                 'u': edge_uuid, 'v': valid_at})
            seeded[edge_uuid] = valid_at
        await settle(graph)
        raw = await graph.ro_query(RAW_WINDOW + 'e.uuid', params)
        exact = await graph.ro_query(EXACT_WINDOW + 'e.uuid', params)
        truth = {edge for edge, valid_at in seeded.items() if WINDOW_START <= valid_at <= WINDOW_END}
        return StringRangeProbe(
            graph_name=graph_name,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            seeded_edges=len(seeded),
            range_indexes=len(range_specs),
            verdict=string_range_verdict({row[0] for row in raw.result_set},
                                         {row[0] for row in exact.result_set}, truth),
            raw_plan=operator_names(await graph.explain(RAW_WINDOW + 'e.uuid', params)),
            exact_plan=operator_names(await graph.explain(EXACT_WINDOW + 'e.uuid', params)),
        )
    finally:
        if graph_name in {str(name) for name in await client.list_graphs()}:
            await graph.delete()


async def real_graph_string_ranges(client: Any, graph_name: str) -> dict[str, Any]:
    """Raw and exact upper-bound counts on a loaded graph; every call is a read (GRAPH.RO_QUERY or GRAPH.EXPLAIN)."""
    graph = client.select_graph(graph_name)
    window = {'start': WINDOW_START, 'end': WINDOW_END}
    upper = {'upper': REAL_UUID_UPPER}
    reads = {
        'window_raw': (RAW_WINDOW + 'count(e)', window),
        'window_exact': (EXACT_WINDOW + 'count(e)', window),
        'uuid_raw': (RAW_UUID, upper),
        'uuid_exact': (EXACT_UUID, upper),
    }
    record: dict[str, Any] = {'graph': graph_name, 'window_start': WINDOW_START, 'window_end': WINDOW_END,
                              'uuid_upper': REAL_UUID_UPPER}
    for key, (query, params) in reads.items():
        result = await graph.ro_query(query, params, timeout=COUNT_READ_TIMEOUT_MS)
        record[key] = int(result.result_set[0][0])
        record[f'{key}_plan'] = list(operator_names(await graph.explain(query, params)))
    return record


def operator_names(plan: Any) -> tuple[str, ...]:
    """The plan's operators, depth first, each as ``name`` or ``name | args`` as FalkorDB printed it."""
    names: list[str] = []
    pending = [plan.structured_plan]
    while pending:
        operation = pending.pop()
        names.append(operation.name if not operation.args else f'{operation.name} | {operation.args}')
        pending.extend(reversed(operation.children))
    return tuple(names)


def _connect(endpoint: FalkorEndpoint) -> FalkorDB:
    return FalkorDB(host=endpoint.host, port=endpoint.port)


async def _run(args: argparse.Namespace, client: Any) -> dict[str, Any]:
    try:
        if args.command == 'seed-aof-shape':
            return asdict(await seed_aof_shape(client, args.cycles, prefix=args.graph_prefix))
        probe_graph = args.probe_graph or f'soak_7548_window_{uuid.uuid4().hex[:8]}'
        record: dict[str, Any] = {'probe': asdict(await probe_string_range(client, graph_name=probe_graph))}
        if args.real_graph:
            record['real_graph'] = await real_graph_string_ranges(client, args.real_graph)
        return record
    finally:
        await client.aclose()


def _build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(description='Seed FalkorDB defect shapes on a private soak server.')
    endpoint = LoudArgumentParser(add_help=False)
    endpoint.add_argument('--host', required=True)
    endpoint.add_argument('--port', type=int, required=True)
    endpoint.add_argument('--out', type=Path, required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    seed = commands.add_parser('seed-aof-shape', parents=[endpoint], help='write the #3483 AOF shape')
    seed.add_argument('--cycles', type=int, required=True)
    seed.add_argument('--graph-prefix', default=SHAPE_GRAPH_PREFIX)
    probe = commands.add_parser('string-range', parents=[endpoint], help='the task-7548 string-range probe')
    probe.add_argument('--real-graph', default=None, help='a loaded graph to count raw vs exact on, read-only')
    probe.add_argument('--probe-graph', default=None, help='throwaway graph name; default soak_7548_window_<hex>')
    return parser


def main(argv: list[str] | None = None, *, connect: Callable[[FalkorEndpoint], Any] = _connect) -> int:
    args = _build_parser().parse_args(argv)
    try:
        endpoint = require_soak_endpoint(args.host, args.port)
    except ProductionFalkorDBTarget as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    started_at = datetime.now(UTC).isoformat(timespec='seconds')
    try:
        result = asyncio.run(_run(args, connect(endpoint)))
    except ShapeGraphExists as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    record = {'endpoint': endpoint.uri, 'command': args.command, 'started_at': started_at, 'result': result}
    atomic_write_text(args.out, json.dumps(record, indent=2) + '\n', mkdir=True)
    print(f'{args.command} on {endpoint.uri}: written to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(run_cli(main))
