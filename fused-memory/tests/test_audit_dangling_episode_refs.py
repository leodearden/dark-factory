"""Tests for scripts/audit_dangling_episode_refs.py (task 4876, #4779).

The census answers one question: which live RELATES_TO edges cite, in
``r.episodes``, an Episodic uuid that no longer exists in their graph?
The pure classification core is pinned first, on small literal fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _fm_helpers import load_script_module

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'audit_dangling_episode_refs.py'

_mod = load_script_module(SCRIPT_PATH, mod_name='audit_dangling_episode_refs')
find_dangling_edges = _mod.find_dangling_edges
locate_dangling_uuids = _mod.locate_dangling_uuids
tally_graph = _mod.tally_graph
DanglingEdge = _mod.DanglingEdge
DanglingUuid = _mod.DanglingUuid
GraphTally = _mod.GraphTally

GRAPH = 'dark_factory'


class TestFindDanglingEdges:
    def test_an_edge_whose_cited_episodes_all_exist_is_not_a_finding(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['a', 'b'], 'fact')], frozenset({'a', 'b'}))
        assert scan.findings == ()

    def test_an_edge_citing_a_missing_episode_is_a_finding(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['b', 'x', 'a'], 'the fact')], frozenset({'a', 'b'}))
        assert scan.findings == (
            DanglingEdge(graph=GRAPH, edge_uuid='e1', fact='the fact', missing=('x',), surviving=('a', 'b')),
        )

    def test_missing_and_surviving_are_sorted(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['z', 'c', 'y', 'b'], 'f')], frozenset({'c', 'b'}))
        (finding,) = scan.findings
        assert finding.missing == ('y', 'z')
        assert finding.surviving == ('b', 'c')

    def test_a_finding_is_frozen(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['x'], 'f')], frozenset())
        with pytest.raises(AttributeError):
            scan.findings[0].fact = 'changed'

    def test_a_finding_with_no_surviving_episode_is_fully_dangling(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['x', 'y'], 'f')], frozenset({'a'}))
        assert scan.findings[0].fully_dangling is True

    def test_a_finding_with_a_surviving_episode_is_partially_dangling(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['x', 'a'], 'f')], frozenset({'a'}))
        assert scan.findings[0].fully_dangling is False

    @pytest.mark.parametrize('episodes', [None, []])
    def test_an_edge_with_no_provenance_is_counted_not_found(self, episodes):
        scan = find_dangling_edges(GRAPH, [('e1', episodes, 'f'), ('e2', ['a'], 'f')], frozenset({'a'}))
        assert scan.findings == ()
        assert scan.edges_without_provenance == 1

    def test_a_uuid_repeated_within_one_edge_counts_once(self):
        scan = find_dangling_edges(GRAPH, [('e1', ['x', 'x', 'a', 'a'], 'f')], frozenset({'a'}))
        (finding,) = scan.findings
        assert finding.missing == ('x',)
        assert finding.surviving == ('a',)

    def test_the_scan_knows_every_distinct_cited_uuid(self):
        scan = find_dangling_edges(
            GRAPH, [('e1', ['a', 'x'], 'f'), ('e2', ['a', 'b'], 'f'), ('e3', None, 'f')], frozenset({'a', 'b'}),
        )
        assert scan.cited == frozenset({'a', 'b', 'x'})


class TestLocateDanglingUuids:
    def test_a_uuid_present_in_another_swept_graph_is_relocated_there(self):
        scans = [find_dangling_edges('reify', [('e1', ['x'], 'f')], frozenset())]
        existing = {'reify': frozenset(), 'dark_factory': frozenset({'x'}), 'autotrade': frozenset({'x'})}
        assert locate_dangling_uuids(scans, existing) == (
            DanglingUuid(
                graph='reify', uuid='x', location='relocated',
                found_in=('autotrade', 'dark_factory'), citing_edges=1,
            ),
        )

    def test_a_uuid_present_in_no_swept_graph_is_absent(self):
        scans = [find_dangling_edges('reify', [('e1', ['x'], 'f')], frozenset())]
        existing = {'reify': frozenset(), 'dark_factory': frozenset({'a'})}
        (record,) = locate_dangling_uuids(scans, existing)
        assert record.location == 'absent'
        assert record.found_in == ()

    def test_each_record_counts_the_live_edges_citing_it(self):
        scans = [find_dangling_edges(
            GRAPH, [('e1', ['x', 'y'], 'f'), ('e2', ['x', 'a'], 'f'), ('e3', ['x'], 'f')], frozenset({'a'}),
        )]
        records = {record.uuid: record for record in locate_dangling_uuids(scans, {GRAPH: frozenset({'a'})})}
        assert records['x'].citing_edges == 3
        assert records['y'].citing_edges == 1

    def test_records_cover_every_graph_in_graph_then_uuid_order(self):
        scans = [
            find_dangling_edges('reify', [('e1', ['q'], 'f')], frozenset()),
            find_dangling_edges('dark_factory', [('e2', ['p'], 'f'), ('e3', ['o'], 'f')], frozenset()),
        ]
        existing = {'reify': frozenset(), 'dark_factory': frozenset()}
        assert [(r.graph, r.uuid) for r in locate_dangling_uuids(scans, existing)] == [
            ('dark_factory', 'o'), ('dark_factory', 'p'), ('reify', 'q'),
        ]


class TestTallyGraph:
    def test_the_summary_counts_one_graph(self):
        scan = find_dangling_edges(
            GRAPH,
            [
                ('e1', ['a', 'x'], 'partial'),
                ('e2', ['x', 'y'], 'full'),
                ('e3', ['a'], 'clean'),
                ('e4', None, 'no provenance'),
            ],
            frozenset({'a'}),
        )
        located = locate_dangling_uuids([scan], {GRAPH: frozenset({'a'}), 'reify': frozenset({'y'})})

        assert tally_graph(scan, located) == GraphTally(
            graph=GRAPH,
            distinct_cited_uuids=3,
            distinct_dangling_uuids=2,
            relocated_uuids=1,
            absent_uuids=1,
            fully_dangling_edges=1,
            partially_dangling_edges=1,
            edges_without_provenance=1,
        )

    def test_records_of_other_graphs_are_not_counted(self):
        own = find_dangling_edges(GRAPH, [('e1', ['a'], 'f')], frozenset({'a'}))
        other = find_dangling_edges('reify', [('e2', ['x'], 'f')], frozenset())
        located = locate_dangling_uuids([own, other], {GRAPH: frozenset({'a'}), 'reify': frozenset()})

        tally = tally_graph(own, located)
        assert (tally.distinct_dangling_uuids, tally.absent_uuids, tally.relocated_uuids) == (0, 0, 0)
