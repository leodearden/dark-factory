"""Tests for scripts/audit_dangling_episode_refs.py (task 4876, #4779).

The census answers one question: which live RELATES_TO edges cite, in
``r.episodes``, an Episodic uuid that no longer exists in their graph?
The pure classification core is pinned first, on small literal fixtures.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module

from fused_memory.backends.falkor_read_only import PagedQuery
from fused_memory.backends.paged_read import INCOMPLETE_SHORT_READ, PagedRead

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'audit_dangling_episode_refs.py'

_mod = load_script_module(SCRIPT_PATH, mod_name='audit_dangling_episode_refs')
find_dangling_edges = _mod.find_dangling_edges
locate_dangling_uuids = _mod.locate_dangling_uuids
tally_graph = _mod.tally_graph
DanglingEdge = _mod.DanglingEdge
DanglingUuid = _mod.DanglingUuid
GraphTally = _mod.GraphTally
EDGE_READ = _mod.EDGE_READ
EPISODE_READ = _mod.EPISODE_READ
EPISODE_LOOKUP_CYPHER = _mod.EPISODE_LOOKUP_CYPHER
build_parser = _mod.build_parser
run = _mod.run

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


def _paged(rows: list[list], *, complete: bool = True) -> PagedRead:
    if complete:
        return PagedRead(rows=rows, complete=True, rows_seen=len(rows), expected_rows=len(rows), reason=None)
    return PagedRead(
        rows=rows, complete=False, rows_seen=len(rows), expected_rows=len(rows) + 1,
        reason='test double: short read', incomplete_kind=INCOMPLETE_SHORT_READ,
    )


class _FakeReader:
    """Stands in for ReadOnlyGraphReader; every call lands in the shared *log* in order."""

    def __init__(
        self, graph: str, log: list, *, edges: Sequence[list] = (), episodes: Sequence[str] = (),
        present_on_lookup: frozenset[str] = frozenset(), incomplete: frozenset[str] = frozenset(),
        unavailable: bool = False, close_error: Exception | None = None,
    ) -> None:
        self.graph_name = graph
        self.log = log
        self.edges = list(edges)
        self.episodes = list(episodes)
        self.present_on_lookup = present_on_lookup
        self.incomplete = incomplete
        self.unavailable = unavailable
        self.close_error = close_error
        self.closed = False

    async def read_paged(self, query: PagedQuery, *, params: dict | None = None) -> PagedRead:
        which = 'edges' if query == EDGE_READ else 'episodes' if query == EPISODE_READ else 'unknown'
        self.log.append((self.graph_name, which))
        if self.unavailable:
            raise OSError('connection refused')
        rows = self.edges if which == 'edges' else [[uuid] for uuid in self.episodes]
        return _paged(rows, complete=which not in self.incomplete)

    async def read_unpaged(self, cypher: str, params: dict | None = None) -> list[list]:
        self.log.append((self.graph_name, 'lookup', cypher, dict(params or {})))
        return [[int((params or {}).get('uuid') in self.present_on_lookup)]]

    async def aclose(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def _args(**over: Any) -> Any:
    args = build_parser().parse_args([])
    for key, value in over.items():
        setattr(args, key, value)
    return args


async def _run_json(capsys, readers: dict[str, _FakeReader], **over: Any) -> tuple[int, Any]:
    code = await run(_args(json=True, **over), lambda graph: readers[graph])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


class TestReads:
    def test_the_edge_read_projects_live_relates_to_edges(self):
        assert EDGE_READ.row == 'r'
        assert 'RELATES_TO' in EDGE_READ.match
        assert 'r.invalid_at IS NULL AND r.expired_at IS NULL' in EDGE_READ.match
        assert EDGE_READ.returns == ('r.uuid', 'r.episodes', 'r.fact')

    def test_the_episode_read_projects_episodic_uuids(self):
        assert EPISODE_READ.row == 'e'
        assert ':Episodic' in EPISODE_READ.match
        assert EPISODE_READ.returns == ('e.uuid',)

    @pytest.mark.asyncio
    async def test_each_graph_reads_edges_before_episodes(self, capsys):
        log: list = []
        readers = {graph: _FakeReader(graph, log) for graph in ('reify', 'dark_factory')}
        await _run_json(capsys, readers, graph=['reify', 'dark_factory'])
        for graph in readers:
            reads = [entry[1] for entry in log if entry[0] == graph]
            assert reads == ['edges', 'episodes']

    @pytest.mark.asyncio
    async def test_each_candidate_uuid_is_rechecked_by_one_property_map_lookup(self, capsys):
        log: list = []
        reader = _FakeReader('dark_factory', log, edges=[['e1', ['x', 'a'], 'f'], ['e2', ['x', 'y'], 'f']], episodes=['a'])
        await _run_json(capsys, {'dark_factory': reader}, graph=['dark_factory'])
        lookups = [entry for entry in log if entry[1] == 'lookup']
        assert sorted(entry[3]['uuid'] for entry in lookups) == ['x', 'y']
        assert all(entry[2] == EPISODE_LOOKUP_CYPHER for entry in lookups)
        assert '{uuid: $uuid}' in EPISODE_LOOKUP_CYPHER

    @pytest.mark.asyncio
    async def test_a_candidate_the_lookup_finds_is_dropped_and_counted_as_raced(self, capsys):
        reader = _FakeReader(
            'dark_factory', [], edges=[['e1', ['x'], 'f'], ['e2', ['y'], 'f']], episodes=[],
            present_on_lookup=frozenset({'x'}),
        )
        _code, report = await _run_json(capsys, {'dark_factory': reader}, graph=['dark_factory'])
        assert [finding['edge_uuid'] for finding in report['findings']] == ['e2']
        assert report['summary']['dark_factory']['raced_uuids'] == 1
        assert report['summary']['dark_factory']['distinct_dangling_uuids'] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize('which', ['edges', 'episodes'])
    async def test_an_incomplete_read_on_any_graph_returns_1_and_emits_nothing(self, capsys, tmp_path, which):
        readers = {
            'reify': _FakeReader('reify', [], edges=[['e1', ['x'], 'f']]),
            'dark_factory': _FakeReader('dark_factory', [], incomplete=frozenset({which})),
        }
        code, report = await _run_json(capsys, readers, graph=['reify', 'dark_factory'], out_dir=str(tmp_path))
        assert code == 1
        assert report is None
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_an_unavailable_graph_returns_1_and_emits_nothing(self, capsys, tmp_path):
        readers = {'dark_factory': _FakeReader('dark_factory', [], unavailable=True)}
        code, report = await _run_json(capsys, readers, graph=['dark_factory'], out_dir=str(tmp_path))
        assert code == 1
        assert report is None
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_every_reader_is_closed_even_when_a_read_fails(self, capsys):
        readers = {
            'reify': _FakeReader('reify', []),
            'dark_factory': _FakeReader('dark_factory', [], unavailable=True),
        }
        await _run_json(capsys, readers, graph=['reify', 'dark_factory'])
        assert all(reader.closed for reader in readers.values())

    @pytest.mark.asyncio
    @pytest.mark.parametrize('failing', ['reify', 'dark_factory'])
    async def test_every_reader_is_closed_even_when_a_close_fails(self, capsys, failing):
        readers = {
            graph: _FakeReader(graph, [], close_error=OSError('close failed') if graph == failing else None)
            for graph in ('reify', 'dark_factory')
        }
        await _run_json(capsys, readers, graph=['reify', 'dark_factory'])
        assert all(reader.closed for reader in readers.values())


class TestRunAndReport:
    def test_graph_is_repeatable(self):
        assert build_parser().parse_args(['--graph', 'a', '--graph', 'b']).graph == ['a', 'b']

    @pytest.mark.asyncio
    async def test_a_repeated_graph_is_swept_once_in_first_seen_order(self, capsys):
        log: list = []
        readers = {
            'reify': _FakeReader('reify', log, edges=[['e1', ['x'], 'f']]),
            'dark_factory': _FakeReader('dark_factory', log),
        }
        _code, report = await _run_json(capsys, readers, graph=['reify', 'dark_factory', 'reify'])
        assert report['graphs'] == ['reify', 'dark_factory']
        assert [entry[0] for entry in log if entry[1] == 'edges'] == ['reify', 'dark_factory']
        assert report['findings_total'] == 1
        assert len(report['dangling_uuids']) == 1

    @pytest.mark.parametrize('value', ['0', '3'])
    def test_limit_listing_accepts_a_non_negative_count(self, value):
        assert build_parser().parse_args(['--limit-listing', value]).limit_listing == int(value)

    def test_limit_listing_rejects_a_negative_count(self, capsys):
        with pytest.raises(SystemExit) as raised:
            build_parser().parse_args(['--limit-listing', '-1'])
        assert raised.value.code == 2
        assert '--limit-listing' in capsys.readouterr().err

    @pytest.mark.asyncio
    async def test_the_graph_defaults_to_dark_factory(self, capsys):
        reader = _FakeReader('dark_factory', [])
        code, report = await _run_json(capsys, {'dark_factory': reader})
        assert code == 0
        assert report['graphs'] == ['dark_factory']

    @pytest.mark.asyncio
    async def test_out_dir_writes_the_same_report_that_json_prints(self, capsys, tmp_path):
        reader = _FakeReader('dark_factory', [], edges=[['e1', ['x'], 'f']])
        _code, printed = await _run_json(capsys, {'dark_factory': reader}, out_dir=str(tmp_path))
        assert json.loads((tmp_path / 'report.json').read_text()) == printed

    @pytest.mark.asyncio
    async def test_the_report_carries_its_sections(self, capsys):
        reader = _FakeReader(
            'dark_factory', [], edges=[['e1', ['x', 'a'], 'partial'], ['e2', None, 'none']], episodes=['a', 'b'],
        )
        _code, report = await _run_json(capsys, {'dark_factory': reader})
        assert report['swept_at']
        assert report['read_population'] == {'dark_factory': {
            'edges': {'rows_seen': 2, 'complete': True},
            'episodes': {'rows_seen': 2, 'complete': True},
        }}
        assert report['summary']['dark_factory'] == {
            'graph': 'dark_factory', 'distinct_cited_uuids': 2, 'distinct_dangling_uuids': 1,
            'relocated_uuids': 0, 'absent_uuids': 1, 'fully_dangling_edges': 0,
            'partially_dangling_edges': 1, 'edges_without_provenance': 1, 'raced_uuids': 0,
        }
        assert report['caveats']
        assert report['dangling_uuids'] == [{
            'graph': 'dark_factory', 'uuid': 'x', 'location': 'absent', 'found_in': [], 'citing_edges': 1,
        }]
        assert report['findings'] == [{
            'graph': 'dark_factory', 'edge_uuid': 'e1', 'fact': 'partial',
            'missing': ['x'], 'surviving': ['a'], 'fully_dangling': False,
        }]
        assert report['findings_total'] == 1

    @pytest.mark.asyncio
    async def test_a_uuid_held_by_another_swept_graph_is_reported_relocated(self, capsys):
        readers = {
            'reify': _FakeReader('reify', [], edges=[['e1', ['x'], 'f']]),
            'dark_factory': _FakeReader('dark_factory', [], episodes=['x']),
        }
        _code, report = await _run_json(capsys, readers, graph=['reify', 'dark_factory'])
        (record,) = report['dangling_uuids']
        assert (record['graph'], record['location'], record['found_in']) == ('reify', 'relocated', ['dark_factory'])

    @pytest.mark.asyncio
    async def test_limit_listing_caps_the_listing_and_never_the_counts(self, capsys):
        edges = [[f'e{i}', [f'x{i}'], 'f'] for i in range(5)]
        reader = _FakeReader('dark_factory', [], edges=edges)
        _code, report = await _run_json(capsys, {'dark_factory': reader}, limit_listing=2)
        assert len(report['findings']) == 2
        assert report['findings_total'] == 5
        assert report['summary']['dark_factory']['fully_dangling_edges'] == 5
        assert report['summary']['dark_factory']['distinct_dangling_uuids'] == 5

    @pytest.mark.asyncio
    async def test_a_clean_run_exits_0(self, capsys):
        reader = _FakeReader('dark_factory', [], edges=[['e1', ['a'], 'f']], episodes=['a'])
        code, _ = await _run_json(capsys, {'dark_factory': reader}, fail_on_finding=True)
        assert code == 0

    @pytest.mark.asyncio
    async def test_fail_on_finding_exits_2_when_there_are_findings(self, capsys):
        reader = _FakeReader('dark_factory', [], edges=[['e1', ['x'], 'f']])
        code, report = await _run_json(capsys, {'dark_factory': reader}, fail_on_finding=True)
        assert code == 2
        assert report['findings_total'] == 1

    @pytest.mark.asyncio
    async def test_findings_without_the_gate_still_exit_0(self, capsys):
        reader = _FakeReader('dark_factory', [], edges=[['e1', ['x'], 'f']])
        code, _ = await _run_json(capsys, {'dark_factory': reader})
        assert code == 0

    def test_main_builds_its_reader_factory_from_the_shared_cli(self, monkeypatch, capsys):
        seen: list = []

        def _factory_from(args):
            seen.append(args)
            return lambda graph: _FakeReader(graph, [])

        monkeypatch.setattr(_mod, 'live_reader_factory', _factory_from, raising=True)
        assert _mod.main(['--graph', 'reify', '--json']) == 0
        assert [args.graph for args in seen] == [['reify']]
        assert json.loads(capsys.readouterr().out)['graphs'] == ['reify']


def _query_strings() -> list[str]:
    return [
        value for name, value in vars(_mod).items() if name.endswith('_CYPHER') and isinstance(value, str)
    ] + [
        text for value in vars(_mod).values() if isinstance(value, PagedQuery)
        for text in (value.page_template, value.census_cypher)
    ]


def _called_names() -> list[tuple[str | None, int]]:
    return [
        (getattr(node.func, 'attr', None) or getattr(node.func, 'id', None), node.lineno)
        for node in ast.walk(ast.parse(SCRIPT_PATH.read_text()))
        if isinstance(node, ast.Call)
    ]


class TestReadOnlyByConstruction:
    """The script has no mutation path, and the absence is asserted, not promised."""

    FORBIDDEN = (
        'apply', 'invalidate', 'delete', 'repair', 'fix', 'write', 'mutate', 'reassign', 'merge', 'prune',
    )

    #: Store mutators, including the primitives a later editor would reach for
    #: on a dangling reference: removing the episode or the edges citing it.
    FORBIDDEN_CALLS = frozenset({
        'query', 'update_edge', 'remove_edge', 'bulk_remove_edges', 'reassign_edge', 'merge_entities',
        'delete_entity', 'delete_entity_node', 'remove_episode', 'delete_episode', 'add_episode', 'add_memory',
    })

    def test_parser_exposes_no_mutation_option(self):
        offenders = [
            name
            for action in build_parser()._actions
            for name in [str(action.dest or ''), *map(str, action.option_strings)]
            if any(word in name.lower() for word in self.FORBIDDEN)
        ]
        assert offenders == []

    def test_no_mutation_call_in_the_source(self):
        offenders = [f'{name} (line {line})' for name, line in _called_names() if name in self.FORBIDDEN_CALLS]
        assert offenders == []

    def test_no_cypher_write_keyword_in_any_query(self):
        write_keyword = re.compile(r'\b(?:CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP)\b', re.IGNORECASE)
        queries = _query_strings()
        assert len(queries) >= 5
        assert [query for query in queries if write_keyword.search(query)] == []

    def test_no_query_uses_an_in_list(self):
        """OPERATIONS.md: an IN-list on an indexed Episodic or Entity property can crash production FalkorDB."""
        assert [query for query in _query_strings() if re.search(r'\bIN\b', query, re.IGNORECASE)] == []

    def test_no_graphiti_driver_is_constructed(self):
        assert [line for name, line in _called_names() if name == 'FalkorDriver'] == []
