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

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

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
