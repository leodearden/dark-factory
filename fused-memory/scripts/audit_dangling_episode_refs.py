#!/usr/bin/env python3
"""Which live RELATES_TO edges cite, in ``r.episodes``, an Episodic node that no longer exists?

Read-only by construction: every read goes over GRAPH.RO_QUERY through
fused_memory/backends/falkor_read_only.py::ReadOnlyGraphReader, and the script
has no mutation path. Remediation is human-gated (task 4876, #4779).

The generator this measures: fused_memory/backends/graphiti_client.py::
GraphitiBackend.remove_episode DETACH DELETEs only the Episodic node, so every
edge extracted from that episode keeps citing its uuid. A second candidate,
fused_memory/maintenance/cross_graph_move.py::delete_source_episode, removes an
episode from its source graph after moving it; such a uuid is reported as
``relocated`` when the destination graph is swept too.

Reader warning: an episode lookup that returns nothing means the episode is
ABSENT, not that the query was malformed.

Usage::

    python scripts/audit_dangling_episode_refs.py --graph dark_factory --graph reify \\
        [--json] [--out-dir DIR] [--limit-listing N] [--fail-on-finding]

Exit codes: 0 ran; 1 a graph was unavailable or a read was incomplete, and
nothing was emitted; 2 ``--fail-on-finding`` and findings exist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fused_memory.backends.falkor_read_only import PagedQuery, ReadOnlyGraphReader
from fused_memory.backends.paged_read import PagedRead

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _graph_script_cli import (
    GRAPH_UNAVAILABLE,
    ReaderFactory,
    add_graph_arguments,
    live_reader_factory,
    write_files_atomically,
)

logger = logging.getLogger('audit_dangling_episode_refs')

DEFAULT_GRAPH = 'dark_factory'

EDGE_READ = PagedQuery(
    match='MATCH ()-[r:RELATES_TO]->() WHERE r.invalid_at IS NULL AND r.expired_at IS NULL',
    row='r',
    returns=('r.uuid', 'r.episodes', 'r.fact'),
)
EPISODE_READ = PagedQuery(match='MATCH (e:Episodic)', row='e', returns=('e.uuid',))
EPISODE_LOOKUP_CYPHER = 'MATCH (e:Episodic {uuid: $uuid}) RETURN count(e)'
"""A property-map point lookup: OPERATIONS.md forbids IN-lists on an indexed Episodic property."""

CAVEATS = (
    'The population is LIVE RELATES_TO edges only (invalid_at and expired_at both null).',
    '`absent` proves an episode is gone from every SWEPT graph now, not which path removed it.',
    '`relocated` is limited to the graphs named by --graph.',
)

EdgeRow = tuple[str, Sequence[str] | None, str]
"""One live edge as read: (edge uuid, its ``r.episodes``, its fact)."""

Location = Literal['relocated', 'absent']


@dataclass(frozen=True)
class DanglingEdge:
    """A live edge citing at least one episode its graph no longer holds."""

    graph: str
    edge_uuid: str
    fact: str
    missing: tuple[str, ...]
    surviving: tuple[str, ...]

    @property
    def fully_dangling(self) -> bool:
        """No cited episode survives, so the edge cannot be adjudicated from the graph."""
        return not self.surviving


@dataclass(frozen=True)
class GraphScan:
    """One graph's live edges classified against the episodes it holds."""

    graph: str
    findings: tuple[DanglingEdge, ...]
    cited: frozenset[str]
    edges_without_provenance: int


@dataclass(frozen=True)
class DanglingUuid:
    """One missing episode uuid, where else it exists, and how many live edges cite it."""

    graph: str
    uuid: str
    location: Location
    found_in: tuple[str, ...]
    citing_edges: int


@dataclass(frozen=True)
class GraphTally:
    graph: str
    distinct_cited_uuids: int
    distinct_dangling_uuids: int
    relocated_uuids: int
    absent_uuids: int
    fully_dangling_edges: int
    partially_dangling_edges: int
    edges_without_provenance: int


def find_dangling_edges(graph: str, edges: Iterable[EdgeRow], existing: frozenset[str]) -> GraphScan:
    findings: list[DanglingEdge] = []
    cited: set[str] = set()
    edges_without_provenance = 0
    for edge_uuid, episodes, fact in edges:
        distinct = frozenset(episodes or ())
        if not distinct:
            edges_without_provenance += 1
            continue
        cited |= distinct
        if missing := distinct - existing:
            findings.append(DanglingEdge(
                graph=graph, edge_uuid=edge_uuid, fact=fact,
                missing=tuple(sorted(missing)), surviving=tuple(sorted(distinct & existing)),
            ))
    return GraphScan(
        graph=graph, findings=tuple(findings), cited=frozenset(cited),
        edges_without_provenance=edges_without_provenance,
    )


def locate_dangling_uuids(
    scans: Iterable[GraphScan], existing_by_graph: Mapping[str, frozenset[str]],
) -> tuple[DanglingUuid, ...]:
    """Each graph's missing uuids, ``relocated`` to any other swept graph holding them, else ``absent``."""
    records: list[DanglingUuid] = []
    for scan in sorted(scans, key=lambda each: each.graph):
        citing = Counter(uuid for finding in scan.findings for uuid in finding.missing)
        for uuid in sorted(citing):
            found_in = tuple(sorted(
                other for other, existing in existing_by_graph.items()
                if other != scan.graph and uuid in existing
            ))
            records.append(DanglingUuid(
                graph=scan.graph, uuid=uuid, location='relocated' if found_in else 'absent',
                found_in=found_in, citing_edges=citing[uuid],
            ))
    return tuple(records)


def tally_graph(scan: GraphScan, located: Iterable[DanglingUuid]) -> GraphTally:
    own = [record for record in located if record.graph == scan.graph]
    fully = sum(finding.fully_dangling for finding in scan.findings)
    return GraphTally(
        graph=scan.graph,
        distinct_cited_uuids=len(scan.cited),
        distinct_dangling_uuids=len(own),
        relocated_uuids=sum(record.location == 'relocated' for record in own),
        absent_uuids=sum(record.location == 'absent' for record in own),
        fully_dangling_edges=fully,
        partially_dangling_edges=len(scan.findings) - fully,
        edges_without_provenance=scan.edges_without_provenance,
    )


class IncompleteRead(Exception):
    """A paged read that could not prove it saw every row; a missed episode would look deleted."""


@dataclass(frozen=True)
class GraphSweep:
    """One graph's confirmed scan, the episodes it holds, and what its reads saw."""

    scan: GraphScan
    existing: frozenset[str]
    edges_read: PagedRead
    episodes_read: PagedRead
    raced: tuple[str, ...]


async def _read_complete(graph: str, reader: ReadOnlyGraphReader, query: PagedQuery) -> PagedRead:
    read = await reader.read_paged(query)
    if not read.complete:
        raise IncompleteRead(f'{graph}: {query.row} read incomplete ({read.incomplete_kind}): {read.reason}')
    return read


async def _episode_exists(reader: ReadOnlyGraphReader, uuid: str) -> bool:
    rows = await reader.read_unpaged(EPISODE_LOOKUP_CYPHER, {'uuid': uuid})
    return bool(rows and rows[0] and rows[0][0])


def _edge_row(row: Sequence[Any]) -> EdgeRow:
    edge_uuid, episodes, fact = row
    return str(edge_uuid), [str(uuid) for uuid in episodes or ()], str(fact or '')


async def sweep_graph(graph: str, reader: ReadOnlyGraphReader) -> GraphSweep:
    """Edges first, then episodes: an edge seen first cites an episode the later read still holds."""
    edges_read = await _read_complete(graph, reader, EDGE_READ)
    episodes_read = await _read_complete(graph, reader, EPISODE_READ)
    edges = [_edge_row(row) for row in edges_read.rows]
    existing = frozenset(str(row[0]) for row in episodes_read.rows)
    candidates = find_dangling_edges(graph, edges, existing)
    candidate_uuids = sorted({uuid for finding in candidates.findings for uuid in finding.missing})
    raced = tuple([uuid for uuid in candidate_uuids if await _episode_exists(reader, uuid)])
    if not raced:
        return GraphSweep(candidates, existing, edges_read, episodes_read, raced)
    confirmed_existing = existing | frozenset(raced)
    scan = find_dangling_edges(graph, edges, confirmed_existing)
    return GraphSweep(scan, confirmed_existing, edges_read, episodes_read, raced)


def _population(read: PagedRead) -> dict[str, Any]:
    return {'rows_seen': read.rows_seen, 'complete': read.complete}


def build_report(
    *, swept_at: str, sweeps: Sequence[GraphSweep], located: Sequence[DanglingUuid], limit_listing: int | None,
) -> dict[str, Any]:
    findings = [finding for sweep in sweeps for finding in sweep.scan.findings]
    listing = findings if limit_listing is None else findings[:limit_listing]
    return {
        'swept_at': swept_at,
        'graphs': [sweep.scan.graph for sweep in sweeps],
        'read_population': {
            sweep.scan.graph: {'edges': _population(sweep.edges_read), 'episodes': _population(sweep.episodes_read)}
            for sweep in sweeps
        },
        'summary': {
            sweep.scan.graph: {**asdict(tally_graph(sweep.scan, located)), 'raced_uuids': len(sweep.raced)}
            for sweep in sweeps
        },
        'caveats': list(CAVEATS),
        'dangling_uuids': [asdict(record) for record in located],
        'findings': [{**asdict(finding), 'fully_dangling': finding.fully_dangling} for finding in listing],
        'findings_total': len(findings),
    }


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f'must be 0 or more, not {value}')
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graph', action='append', default=None,
                        help=f'Graph to sweep; repeatable. Default: {DEFAULT_GRAPH}.')
    add_graph_arguments(parser)
    parser.add_argument('--json', action='store_true', help='Print the report as JSON.')
    parser.add_argument('--out-dir', default=None, help='Directory to write report.json into.')
    parser.add_argument('--limit-listing', type=_non_negative_int, default=None,
                        help='Cap the findings listing; counts are never capped.')
    parser.add_argument('--fail-on-finding', action='store_true', help='Exit 2 when any finding exists.')
    return parser


def _print_summary(report: Mapping[str, Any]) -> None:
    for graph, tally in report['summary'].items():
        print(
            f"{graph}: {tally['distinct_dangling_uuids']}/{tally['distinct_cited_uuids']} cited uuids dangling "
            f"({tally['absent_uuids']} absent, {tally['relocated_uuids']} relocated); "
            f"edges {tally['fully_dangling_edges']} fully, {tally['partially_dangling_edges']} partially dangling"
        )


async def _sweep_all(graphs: Sequence[str], reader_factory: ReaderFactory) -> list[GraphSweep]:
    async with AsyncExitStack() as readers:
        sweeps = []
        for graph in graphs:
            reader = reader_factory(graph)
            readers.push_async_callback(reader.aclose)
            sweeps.append(await sweep_graph(graph, reader))
        return sweeps


async def run(args: argparse.Namespace, reader_factory: ReaderFactory) -> int:
    graphs = list(dict.fromkeys(args.graph or [DEFAULT_GRAPH]))
    swept_at = datetime.now(UTC).isoformat()
    try:
        sweeps = await _sweep_all(graphs, reader_factory)
    except GRAPH_UNAVAILABLE as exc:
        logger.error('graph unavailable; nothing emitted: %s', exc)
        return 1
    except IncompleteRead as exc:
        logger.error('incomplete read; nothing emitted: %s', exc)
        return 1
    located = locate_dangling_uuids(
        [sweep.scan for sweep in sweeps], {sweep.scan.graph: sweep.existing for sweep in sweeps},
    )
    report = build_report(swept_at=swept_at, sweeps=sweeps, located=located, limit_listing=args.limit_listing)
    text = json.dumps(report, indent=2) + '\n'
    if args.out_dir:
        write_files_atomically({Path(args.out_dir) / 'report.json': text})
    if args.json:
        sys.stdout.write(text)
    else:
        _print_summary(report)
    if args.fail_on_finding and report['findings_total']:
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format='%(levelname)s %(name)s: %(message)s')
    args = build_parser().parse_args(argv)
    return asyncio.run(run(args, live_reader_factory(args)))


if __name__ == '__main__':
    sys.exit(main())
