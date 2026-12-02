"""Read-only census of one FalkorDB server, and the diff of two censuses (task 12459).

The 6.2.1-redis soak loads one copy of production's data into a private 4.18.0
control and a private 6.2.1-redis server, then compares them through this
census: server identity and ``GRAPH.CONFIG GET *``, fused-memory's own startup
settings check (fused_memory/backends/falkor_server_settings.py) and identity
read, and per graph its label and relationship-type counts and its index
catalog normalized the way fused-memory's index health reads it
(fused_memory/backends/falkor_indices.py). A catalog the normal form cannot
parse is recorded against its graph, and the census goes on.

Every graph read goes through ``GRAPH.RO_QUERY``; the module issues no write.
Production is refused before any connection is made.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from falkordb.asyncio import FalkorDB
from redis.exceptions import ResponseError
from shared.cli_boundary import LoudArgumentParser, run_cli
from shared.safe_io import atomic_write_text

from fused_memory.backends.falkor_indices import (
    IndexHeaderShapeError,
    IndexRecordShapeError,
    IndexSpec,
    expected_index_set,
    normalize_index_records,
    read_index_records,
    unsettled_index_statuses,
)
from fused_memory.backends.falkor_server_identity import read_falkor_server_identity
from fused_memory.backends.falkor_server_settings import read_falkor_server_settings
from fused_memory.config.falkordb_endpoints import (
    FalkorEndpoint,
    ProductionFalkorDBTarget,
    is_production_falkordb,
)
from fused_memory.config.schema import FusedMemoryConfig

LABEL_COUNTS_QUERY = 'MATCH (n) RETURN labels(n), count(n)'
TYPE_COUNTS_QUERY = 'MATCH ()-[e]->() RETURN type(e), count(e)'
COUNT_READ_TIMEOUT_MS = 300_000
GRAPH_MODULE_NAME = 'graph'
LABEL_JOINER = ':'
RECORDED_READ_ERRORS = (IndexHeaderShapeError, IndexRecordShapeError, ResponseError)
EXIT_REFUSED = 2


def require_soak_endpoint(host: str, port: int) -> FalkorEndpoint:
    endpoint = FalkorEndpoint(host, port)
    if is_production_falkordb(endpoint):
        raise ProductionFalkorDBTarget(
            f'{endpoint.uri} is the production FalkorDB; the soak census reads only private soak containers'
        )
    return endpoint


@dataclass(frozen=True)
class ServerFacts:
    redis_version: str
    graph_module_version: int | None
    run_id: str
    uptime_seconds: int
    graph_config: Mapping[str, Any]
    appendonly: str | None


@dataclass(frozen=True)
class GraphCensus:
    label_counts: Mapping[str, int]
    type_counts: Mapping[str, int]
    index_specs: tuple[IndexSpec, ...]
    missing_expected_indexes: tuple[IndexSpec, ...]
    unsettled_indexes: tuple[tuple[Any, Any], ...]
    read_errors: tuple[tuple[str, str], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            'label_counts': dict(self.label_counts),
            'type_counts': dict(self.type_counts),
            'index_specs': [list(spec) for spec in self.index_specs],
            'missing_expected_indexes': [list(spec) for spec in self.missing_expected_indexes],
            'unsettled_indexes': [list(pair) for pair in self.unsettled_indexes],
            'read_errors': [{'type': kind, 'message': message} for kind, message in self.read_errors],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> GraphCensus:
        return cls(
            label_counts=dict(data['label_counts']),
            type_counts=dict(data['type_counts']),
            index_specs=_specs(data['index_specs']),
            missing_expected_indexes=_specs(data['missing_expected_indexes']),
            unsettled_indexes=tuple((label, status) for label, status in data['unsettled_indexes']),
            read_errors=tuple((error['type'], error['message']) for error in data['read_errors']),
        )


def _specs(rows: Sequence[Sequence[str]]) -> tuple[IndexSpec, ...]:
    return tuple((label, entity_type, field, index_type) for label, entity_type, field, index_type in rows)


@dataclass(frozen=True)
class Census:
    server: ServerFacts
    settings: Mapping[str, Any]
    graphs: Mapping[str, GraphCensus]

    def to_json(self) -> dict[str, Any]:
        return {
            'server': {**asdict(self.server), 'graph_config': dict(self.server.graph_config)},
            'settings': dict(self.settings),
            'graphs': {name: graph.to_json() for name, graph in sorted(self.graphs.items())},
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Census:
        return cls(
            server=ServerFacts(**data['server']),
            settings=dict(data['settings']),
            graphs={name: GraphCensus.from_json(graph) for name, graph in data['graphs'].items()},
        )


async def read_census(client: Any, *, expected_graph_timeout_ms: int) -> Census:
    settings = await read_falkor_server_settings(client, expected_graph_timeout_ms=expected_graph_timeout_ms)
    identity = await read_falkor_server_identity(client)
    info = await client.connection.info('server')
    modules = await client.connection.module_list()
    graph_module = next((module for module in modules if _text(module['name']) == GRAPH_MODULE_NAME), None)
    pairs = await client.connection.execute_command('GRAPH.CONFIG', 'GET', '*')
    server = ServerFacts(
        redis_version=_text(info['redis_version']),
        graph_module_version=int(graph_module['ver']) if graph_module is not None else None,
        run_id=identity.run_id,
        uptime_seconds=identity.uptime_seconds,
        graph_config={_text(name): _plain(value) for name, value in pairs},
        appendonly=settings.appendonly,
    )
    expected = expected_index_set()
    graphs = {}
    for name in sorted(_text(graph) for graph in await client.list_graphs()):
        graphs[name] = await read_graph_census(client.select_graph(name), expected)
    return Census(server, settings.to_status(), graphs)


async def read_graph_census(graph: Any, expected: set[IndexSpec]) -> GraphCensus:
    errors: list[tuple[str, str]] = []

    async def attempt(read: Callable[[], Awaitable[Any]], default: Any) -> Any:
        try:
            return await read()
        except RECORDED_READ_ERRORS as exc:
            errors.append((type(exc).__name__, str(exc)))
            return default

    label_counts = await attempt(lambda: _counts(graph, LABEL_COUNTS_QUERY, LABEL_JOINER.join), {})
    type_counts = await attempt(lambda: _counts(graph, TYPE_COUNTS_QUERY, str), {})
    catalog = await attempt(lambda: _catalog(graph), None)
    specs, unsettled = catalog if catalog is not None else (set(), [])
    return GraphCensus(
        label_counts=label_counts,
        type_counts=type_counts,
        index_specs=tuple(sorted(specs)),
        missing_expected_indexes=tuple(sorted(expected - specs)) if catalog is not None else (),
        unsettled_indexes=tuple(unsettled),
        read_errors=tuple(errors),
    )


async def _counts(graph: Any, query: str, key: Callable[[Any], str]) -> dict[str, int]:
    result = await graph.ro_query(query, timeout=COUNT_READ_TIMEOUT_MS)
    counts: dict[str, int] = {}
    for group, count in result.result_set:
        counts[key(group)] = counts.get(key(group), 0) + int(count)
    return counts


async def _catalog(graph: Any) -> tuple[set[IndexSpec], list[tuple[object, object]]]:
    records = await read_index_records(graph)
    return normalize_index_records(records), unsettled_index_statuses(records)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _plain(value: Any) -> Any:
    return value.decode() if isinstance(value, bytes) else value


@dataclass(frozen=True)
class Difference:
    scope: str
    field: str
    left: Any
    right: Any

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def diff_census(left: Census, right: Census) -> list[Difference]:
    differences = [
        Difference('graphs', name, name in left.graphs, name in right.graphs)
        for name in sorted(set(left.graphs) ^ set(right.graphs))
    ]
    differences += _diff_mapping('server', 'graph_config', left.server.graph_config, right.server.graph_config)
    differences += [
        Difference('settings', key, _frozen(left.settings.get(key)), _frozen(right.settings.get(key)))
        for key in sorted(set(left.settings) | set(right.settings))
        if left.settings.get(key) != right.settings.get(key)
    ]
    for name in sorted(set(left.graphs) & set(right.graphs)):
        differences += _diff_graph(f'graph {name}', left.graphs[name], right.graphs[name])
    return differences


def _diff_mapping(scope: str, field: str, left: Mapping[str, Any], right: Mapping[str, Any]) -> list[Difference]:
    return [
        Difference(scope, f'{field}.{key}', left.get(key), right.get(key))
        for key in sorted(set(left) | set(right))
        if left.get(key) != right.get(key)
    ]


def _diff_graph(scope: str, left: GraphCensus, right: GraphCensus) -> list[Difference]:
    differences = _diff_mapping(scope, 'label_counts', left.label_counts, right.label_counts)
    differences += _diff_mapping(scope, 'type_counts', left.type_counts, right.type_counts)
    differences += [
        Difference(scope, 'index_specs', spec if spec in left.index_specs else None,
                    spec if spec in right.index_specs else None)
        for spec in sorted(set(left.index_specs) ^ set(right.index_specs))
    ]
    for field in ('missing_expected_indexes', 'unsettled_indexes', 'read_errors'):
        if getattr(left, field) != getattr(right, field):
            differences.append(Difference(scope, field, getattr(left, field), getattr(right, field)))
    return differences


def _frozen(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _connect(endpoint: FalkorEndpoint) -> FalkorDB:
    return FalkorDB(host=endpoint.host, port=endpoint.port)


async def _census_and_close(client: Any, expected_graph_timeout_ms: int) -> Census:
    try:
        return await read_census(client, expected_graph_timeout_ms=expected_graph_timeout_ms)
    finally:
        await client.aclose()


def _expected_graph_timeout_ms(args: argparse.Namespace) -> int:
    if args.expected_graph_timeout_ms is not None:
        return int(args.expected_graph_timeout_ms)
    return FusedMemoryConfig().graphiti.falkordb.expected_graph_timeout_ms


def _build_parser() -> argparse.ArgumentParser:
    parser = LoudArgumentParser(description='Read-only census of one FalkorDB server, or diff two censuses.')
    commands = parser.add_subparsers(dest='command', required=True)
    read = commands.add_parser('read', help='census one private soak server')
    read.add_argument('--host', required=True)
    read.add_argument('--port', type=int, required=True)
    read.add_argument('--expected-graph-timeout-ms', type=int, default=None,
                      help="default: the loaded config's graphiti.falkordb.expected_graph_timeout_ms")
    read.add_argument('--out', type=Path, required=True)
    diff = commands.add_parser('diff', help='structured differences between two census files')
    diff.add_argument('left', type=Path)
    diff.add_argument('right', type=Path)
    diff.add_argument('--out', type=Path, required=True)
    return parser


def _write_json(path: Path, record: Any) -> None:
    atomic_write_text(path, json.dumps(record, indent=2, default=list) + '\n', mkdir=True)


def main(argv: list[str] | None = None, *, connect: Callable[[FalkorEndpoint], Any] = _connect) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == 'diff':
        left = Census.from_json(json.loads(args.left.read_text())['census'])
        right = Census.from_json(json.loads(args.right.read_text())['census'])
        differences = diff_census(left, right)
        _write_json(args.out, {'left': str(args.left), 'right': str(args.right),
                               'differences': [difference.to_json() for difference in differences]})
        print(f'{len(differences)} difference(s) written to {args.out}')
        return 0
    try:
        endpoint = require_soak_endpoint(args.host, args.port)
    except ProductionFalkorDBTarget as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    read_at = datetime.now(UTC).isoformat(timespec='seconds')
    census = asyncio.run(_census_and_close(connect(endpoint), _expected_graph_timeout_ms(args)))
    _write_json(args.out, {'endpoint': endpoint.uri, 'read_at': read_at, 'census': census.to_json()})
    print(f'census of {endpoint.uri}: {len(census.graphs)} graph(s), settings ok={census.settings["ok"]}')
    return 0


if __name__ == '__main__':
    sys.exit(run_cli(main))
