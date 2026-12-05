"""Tests for cross-graph move + foreign-duplicate-merge primitives (task 2271).

Covers ``fused_memory.maintenance.cross_graph_move``:
- ``parse_compact_vector_reply`` / ``format_vecf32_literal`` (pure byte-exact
  vecf32 passthrough functions)
- ``move_entity_across_graphs`` (S5): node + RELATES_TO edges + Episodic
  MENTIONS reattachment, create-before-delete ordering, idempotency,
  ``rewrite_group_id``
- ``merge_foreign_duplicate`` (S6): unique-edge classification, recreate +
  delete, edge-count invariant

Mock-only per project convention (MagicMock graphs; no live-FalkorDB
fixture). Byte-fidelity against a REAL FalkorDB is NOT asserted here -- see
the module docstring and ``plans/cross-graph-entity-leak-prd.md`` decision 5.
"""
from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from _fm_helpers import extract_cypher, extract_params, identity_lock_held_by_another_task
from _graph_access_fake import FakeGraphAccess, HangingRawGraph, with_backend_budgets
from _relates_to_doubles import EdgeFixture, answer_edge_read, written_edge_properties
from shared.testing_virtual_clock import virtual_clock_test

from fused_memory.backends.graph_access import GraphHandle
from fused_memory.backends.graphiti_client import (
    IdentityLockBusy,
    IdentityLockReentry,
    NodeNotFoundError,
)
from fused_memory.maintenance import cross_graph_move
from fused_memory.maintenance.cross_graph_move import (
    CreateResult,
    EpisodeCreateResult,
    ForeignDuplicateSuspectedError,
    MergeResult,
    MoveResult,
    SubgraphEdgeResult,
    classify_unique_wrong_edges,
    create_moved_episode,
    create_moved_node,
    delete_source_episode,
    delete_source_node,
    format_vecf32_literal,
    merge_foreign_duplicate,
    move_entity_across_graphs,
    parse_compact_vector_reply,
    recreate_subgraph_relationships,
)

# ---------------------------------------------------------------------------
# Recorded/representative `GRAPH.RO_QUERY ... --compact` vector-reply fixture.
#
# Real FalkorDB (per the RCA) transmits vecf32 components as exact float32
# decimal strings on the wire when queried with --compact; this fixture
# stands in for that reply (mock-only suite; no live FalkorDB -- see module
# docstring). The second and third tokens are the FULL terminating decimal
# expansion of an IEEE-754 float32 value (e.g. 0.10000000149011611938 is the
# exact value nearest to 0.1 as a 32-bit float) -- far more digits than
# either a naive `f'{float(tok):.6f}'` truncation or a `str(float(tok))`
# shortest-round-trip re-encoding would preserve. A lossy implementation
# (one that ever calls `float()` on a token) alters these strings; a byte-
# exact passthrough implementation does not. This makes the RED tests below
# genuinely fail against a lossy impl and pass only for a string-passthrough
# impl -- an exactness claim satisfied by construction, not numeric guessing.
# ---------------------------------------------------------------------------
COMPACT_VECTOR_REPLY_FIXTURE = (
    '[0.5, 0.10000000149011611938, -0.987654321098765432]'
)
EXPECTED_VECF32_LITERAL_FIXTURE = (
    'vecf32([0.5, 0.10000000149011611938, -0.987654321098765432])'
)


# ---------------------------------------------------------------------------
# step-1: parse_compact_vector_reply
# ---------------------------------------------------------------------------

class TestParseCompactVectorReply:
    """parse_compact_vector_reply(reply) -> list[str], never coercing via float()."""

    def test_parses_recorded_fixture_into_exact_tokens(self):
        """Splits the bracketed --compact reply into its exact string tokens."""
        tokens = parse_compact_vector_reply(COMPACT_VECTOR_REPLY_FIXTURE)
        assert tokens == ['0.5', '0.10000000149011611938', '-0.987654321098765432']

    def test_high_precision_token_survives_byte_for_byte(self):
        """The 20-decimal-digit token is preserved verbatim, not float()-truncated.

        A lossy implementation that round-trips through float() (or formats
        with a fixed 6-decimal precision) would alter this token; asserting
        exact string equality against the full-precision fixture value is
        what makes this test genuinely RED against such an implementation.
        """
        tokens = parse_compact_vector_reply(COMPACT_VECTOR_REPLY_FIXTURE)
        assert tokens[1] == '0.10000000149011611938'
        # Sanity-check the fixture itself is a genuine precision trap: a lossy
        # %.6f-style truncation of this token collapses to a value that does
        # not string-match the original -- so the byte-exact assertion above
        # is the thing actually distinguishing a correct impl from a lossy one.
        assert f'{float(tokens[1]):.6f}' != tokens[1]

    def test_empty_vector_reply_returns_empty_list(self):
        """An empty '--compact' vector reply parses to an empty token list."""
        assert parse_compact_vector_reply('[]') == []


# ---------------------------------------------------------------------------
# step-3: format_vecf32_literal
# ---------------------------------------------------------------------------

class TestFormatVecf32Literal:
    """format_vecf32_literal(tokens) -> 'vecf32([...])', tokens embedded verbatim."""

    def test_formats_tokens_into_vecf32_literal(self):
        """Renders a simple token list as a vecf32([...]) Cypher literal."""
        assert format_vecf32_literal(['0.5', '1.0']) == 'vecf32([0.5, 1.0])'

    def test_empty_tokens_render_empty_vecf32_literal(self):
        """An empty token list renders as vecf32([])."""
        assert format_vecf32_literal([]) == 'vecf32([])'

    def test_round_trip_matches_expected_fixture_byte_for_byte(self):
        """format_vecf32_literal(parse_compact_vector_reply(fixture)) is lossless.

        Chaining the two pure functions over the recorded --compact fixture
        must reproduce the recorded expected vecf32([...]) literal exactly,
        including the full-precision (non-float()-roundtrippable) tokens --
        proving the read->literal passthrough never touches the numeric
        value.
        """
        tokens = parse_compact_vector_reply(COMPACT_VECTOR_REPLY_FIXTURE)
        assert format_vecf32_literal(tokens) == EXPECTED_VECF32_LITERAL_FIXTURE


# ---------------------------------------------------------------------------
# step-3/4: _embedding_set_clause -- the seam that makes the embedding
# property optional (null-tolerant) at every recreate site.
# ---------------------------------------------------------------------------

class TestEmbeddingSetClause:
    """_embedding_set_clause(assignment_target, reply) -> '' or a SET fragment.

    The single seam every CREATE's embedding assignment routes through: a
    ``None`` reply (null/absent source embedding) renders no clause at all,
    so the recreated node/edge omits that property entirely; a real reply
    renders a comma-prefixed assignment naming *assignment_target*, reusing
    the UNCHANGED byte-exact ``format_vecf32_literal(parse_compact_vector_
    reply(...))`` passthrough.
    """

    def test_none_reply_returns_empty_string(self):
        """A null/absent embedding renders no clause at all -- the CREATE
        must omit the embedding property entirely rather than setting it to
        an empty/placeholder vector."""
        assert cross_graph_move._embedding_set_clause('r.fact_embedding', None) == ''

    def test_real_reply_returns_comma_prefixed_assignment_with_byte_exact_literal(self):
        """A real reply renders a comma-separated SET fragment naming the
        given assignment target, embedding the byte-exact vecf32 literal
        verbatim (no float() coercion) -- proving the non-null branch reuses
        the unchanged format_vecf32_literal(parse_compact_vector_reply(...))
        passthrough rather than re-deriving it.
        """
        clause = cross_graph_move._embedding_set_clause(
            'r.fact_embedding', COMPACT_VECTOR_REPLY_FIXTURE,
        )
        assert clause.startswith(',')
        assert 'r.fact_embedding' in clause
        assert EXPECTED_VECF32_LITERAL_FIXTURE in clause


# ---------------------------------------------------------------------------
# _read_compact_vector: the ONE non-pure, byte-exactness-critical read path.
#
# Every OTHER test in this module monkeypatches _read_compact_vector away, so
# this class is the module's only coverage of its raw `--compact` reply
# parsing: the reply[1][0]/cell indexing, the int(cell[0]) scalar-type
# extraction, the non-VECTORF32 ValueError path (which is ALSO how a
# null/absent embedding surfaces), and the bytes-token materialization. A
# regression in any of these (reply-shape change, wrong scalar-type constant)
# would otherwise ship green. It feeds a recorded/representative raw reply
# structure through the REAL function.
#
# Compact reply shape (per falkordb's own parse_scalar convention, mirrored in
# _read_compact_vector's docstring): reply == [header, rows, stats]; rows[0] is
# the first row; row[0] is the first cell == [scalar_type, value]; scalar_type
# 12 == VALUE_VECTORF32 and value is the list of exact float32 token bytes.
# ---------------------------------------------------------------------------

_VALUE_VECTORF32_TAG = 12  # falkordb ResultSetScalarTypes.VALUE_VECTORF32
_VALUE_NULL_TAG = 1        # falkordb ResultSetScalarTypes.VALUE_NULL


def _compact_reply(cell) -> list:
    """Wrap a single result *cell* in the [header, rows, stats] compact shape."""
    return ['header', [[cell]], 'stats']


class TestReadCompactVectorTransport:
    """_read_compact_vector(graph, *, cypher, op) raw-reply parsing."""

    def _raw_returning(self, reply) -> MagicMock:
        raw = MagicMock()
        raw.execute_command = AsyncMock(return_value=reply)
        return raw

    def _graph_over(self, raw: MagicMock, group_id: str) -> GraphHandle:
        return FakeGraphAccess({group_id: raw}).graph(group_id)

    @pytest.mark.asyncio
    async def test_returns_exact_bracketed_token_string(self):
        """A VECTORF32 cell's byte-exact tokens materialize to the bracketed reply string.

        Uses the full-precision recorded fixture tokens, so a regression that
        (say) round-tripped a token through float() would alter the returned
        string and fail here. Also asserts the raw `--compact` command is
        issued verbatim against the given graph/cypher.
        """
        cypher = 'MATCH (n:Entity {uuid: \'x\'}) RETURN n.name_embedding'
        reply = _compact_reply([
            _VALUE_VECTORF32_TAG,
            [b'0.5', b'0.10000000149011611938', b'-0.987654321098765432'],
        ])
        raw = self._raw_returning(reply)

        out = await cross_graph_move._read_compact_vector(
            self._graph_over(raw, SOURCE_GRAPH_FIXTURE), cypher=cypher, op='test',
        )

        # (a) exact bracketed token string, byte-for-byte the --compact fixture.
        assert out == COMPACT_VECTOR_REPLY_FIXTURE
        # ...and it flows losslessly into the vecf32 literal via the pure funcs.
        assert (
            format_vecf32_literal(parse_compact_vector_reply(out))
            == EXPECTED_VECF32_LITERAL_FIXTURE
        )
        # It issued the raw GRAPH.RO_QUERY ... --compact command as given.
        raw.execute_command.assert_awaited_once_with(
            'GRAPH.RO_QUERY', SOURCE_GRAPH_FIXTURE, cypher, '--compact',
        )

    @pytest.mark.asyncio
    async def test_str_tokens_are_materialized_without_float_coercion(self):
        """Non-bytes (str) tokens pass through via str(v), never float()-coerced."""
        reply = _compact_reply([_VALUE_VECTORF32_TAG, ['0.5', '0.10000000149011611938']])
        raw = self._raw_returning(reply)

        out = await cross_graph_move._read_compact_vector(
            self._graph_over(raw, SOURCE_GRAPH_FIXTURE), cypher='RETURN n.name_embedding', op='test',
        )

        assert out == '[0.5, 0.10000000149011611938]'

    @pytest.mark.asyncio
    async def test_non_vectorf32_scalar_type_raises_naming_group_id_and_cypher(self):
        """A non-VECTORF32 scalar-type tag raises ValueError citing the graph + cypher.

        Guards the scalar-type constant (_VALUE_VECTORF32): a wrong tag, or a
        genuinely wrong-typed column, must fail loudly with a diagnostic
        naming both the graph and the cypher rather than mis-parsing.
        """
        cypher = 'RETURN e.fact_embedding'
        # scalar_type 10 (e.g. VALUE_ARRAY) != VECTORF32 -> type check fires.
        reply = _compact_reply([10, [b'not', b'a', b'vector']])
        raw = self._raw_returning(reply)

        with pytest.raises(ValueError) as excinfo:
            await cross_graph_move._read_compact_vector(
                self._graph_over(raw, 'know_live'), cypher=cypher, op='test',
            )

        msg = str(excinfo.value)
        assert 'know_live' in msg
        assert cypher in msg
        assert '10' in msg  # the offending scalar_type is reported

    @pytest.mark.asyncio
    async def test_null_absent_embedding_returns_none_sentinel(self):
        """A NULL/absent embedding returns None rather than raising.

        FalkorDB reports a missing property as a non-VECTORF32 (VALUE_NULL)
        scalar_type with a null value; this is now recognized as valid real
        data (some source rows were persisted without an embedding) rather
        than corruption -- the type check special-cases exactly this tag and
        returns None instead of raising, so callers can recreate the node/
        edge embedding-less instead of aborting the whole batch over one
        missing vector.
        """
        reply = _compact_reply([_VALUE_NULL_TAG, None])
        raw = self._raw_returning(reply)

        out = await cross_graph_move._read_compact_vector(
            self._graph_over(raw, SOURCE_GRAPH_FIXTURE), cypher='RETURN n.name_embedding', op='test',
        )

        assert out is None

    @pytest.mark.asyncio
    async def test_empty_rows_raises_naming_group_id_and_cypher(self):
        """amend (reviewer_comprehensive robustness): zero rows raises a
        descriptive ValueError, not a bare IndexError.

        A transient race (the source row deleted between an earlier
        existence check and this read) or an unexpected reply shape must
        surface as a hard, diagnosable failure naming the graph/cypher --
        consistent with the non-VECTORF32 path just above -- rather than an
        undiagnosable IndexError from indexing an empty rows list.
        """
        cypher = 'RETURN n.name_embedding'
        reply = ['header', [], 'stats']  # zero rows
        raw = self._raw_returning(reply)

        with pytest.raises(ValueError) as excinfo:
            await cross_graph_move._read_compact_vector(
                self._graph_over(raw, SOURCE_GRAPH_FIXTURE), cypher=cypher, op='test',
            )

        msg = str(excinfo.value)
        assert SOURCE_GRAPH_FIXTURE in msg
        assert cypher in msg


# ---------------------------------------------------------------------------
# move_entity_across_graphs (S5) fixtures + shared test helper
# ---------------------------------------------------------------------------

NODE_UUID_FIXTURE = 'node-aaaa-1111'
SOURCE_GRAPH_FIXTURE = 'dark_factory'
TARGET_GRAPH_FIXTURE = 'know_live'

# (uuid, name, group_id, summary, created_at) -- the scalar Entity props
# returned by the plain (non-lossy) ro_query read.
NODE_ROW_FIXTURE = [
    NODE_UUID_FIXTURE, 'Alice', SOURCE_GRAPH_FIXTURE, 'Alice is a person.', '2026-01-01T00:00:00+00:00',
]


def _route_graphs(mapping: dict) -> MagicMock:
    """MagicMock side_effect routing backend._driver._get_graph(name) -> mapping[name]."""
    return MagicMock(side_effect=lambda name: mapping[name])


def _s5_source_reads(*edges: EdgeFixture, mentions: list | None = None) -> AsyncMock:
    """Source ``ro_query`` for move_entity_across_graphs, answering its node,
    incident-edge and MENTIONS reads by Cypher shape (node -> NODE_ROW_FIXTURE).
    """
    async def _ro_query(cypher, params=None):
        if 'RELATES_TO' in cypher:
            return answer_edge_read(cypher, *edges)
        if 'MENTIONS' in cypher:
            return MagicMock(result_set=list(mentions or []))
        return MagicMock(result_set=[NODE_ROW_FIXTURE])

    return AsyncMock(side_effect=_ro_query)


# ---------------------------------------------------------------------------
# step-5: move_entity_across_graphs -- node core
# ---------------------------------------------------------------------------

class TestMoveEntityAcrossGraphsNodeCore:
    """S5 node-move core: read node props + exact name_embedding, CREATE in target."""

    @pytest.mark.asyncio
    async def test_creates_node_in_target_with_byte_exact_name_embedding(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Reads the node from source (props via ro_query, embedding via the raw
        transport) and CREATEs it in target with a byte-exact vecf32 literal.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        # ro_query is called three times: (1) node scalar props, (2) this
        # node's RELATES_TO edges (step-7/8), (3) its Episodic MENTIONS links
        # (step-9/10) -- both empty here, so no edge/mention is recreated and
        # the CREATE/embedding-read assertions below are unaffected.
        source_mock.ro_query = _s5_source_reads()
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # (a) reads node props from source via ro_query, and the exact
        # name_embedding from source via the raw transport.
        assert source_mock.ro_query.await_count == 3
        read_params = extract_params(source_mock.ro_query.call_args_list[0])
        assert read_params.get('uuid') == NODE_UUID_FIXTURE
        fake_read_compact.assert_awaited_once()
        assert fake_read_compact.call_args.args[0].name == SOURCE_GRAPH_FIXTURE

        # (b) issues a CREATE against target_graph carrying the byte-exact
        # vecf32 literal plus the node's uuid/name/group_id params.
        target_mock.query.assert_awaited_once()
        cypher = extract_cypher(target_mock.query.call_args)
        params = extract_params(target_mock.query.call_args)
        assert 'CREATE' in cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in cypher
        assert params.get('uuid') == NODE_UUID_FIXTURE
        assert params.get('name') == 'Alice'
        assert params.get('group_id') == SOURCE_GRAPH_FIXTURE

        # source's mutating .query is used solely for the final DETACH
        # DELETE (step-11/12); ordering vs. the target CREATE is covered in
        # TestMoveEntityAcrossGraphsOrdering.
        source_mock.query.assert_awaited_once()
        delete_cypher = extract_cypher(source_mock.query.call_args)
        delete_params = extract_params(source_mock.query.call_args)
        assert 'DETACH DELETE' in delete_cypher
        assert delete_params.get('uuid') == NODE_UUID_FIXTURE

        assert isinstance(result, MoveResult)
        assert result.uuid == NODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE


# ---------------------------------------------------------------------------
# step-7: move_entity_across_graphs -- RELATES_TO edge reattachment
# ---------------------------------------------------------------------------

OTHER_NODE_UUID_FIXTURE = 'node-bbbb-2222'
EDGE_UUID_FIXTURE = 'edge-cccc-3333'

EDGE_FIXTURE = EdgeFixture(
    src_uuid=NODE_UUID_FIXTURE,
    dst_uuid=OTHER_NODE_UUID_FIXTURE,
    properties={
        'uuid': EDGE_UUID_FIXTURE,
        'name': 'is_related_to',
        'fact': 'Alice is related to Bob.',
        'valid_at': '2026-01-01T00:00:00+00:00',
        'invalid_at': None,
        'created_at': '2026-01-01T00:00:00+00:00',
        'group_id': SOURCE_GRAPH_FIXTURE,
        'episodes': ['episode-uuid-1'],
    },
)


class TestMoveEntityAcrossGraphsEdges:
    """S5 edge reattachment: recreate the moved node's RELATES_TO edges in target."""

    @pytest.mark.asyncio
    async def test_recreates_relates_to_edge_with_byte_exact_fact_embedding(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE)
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # edges are read from source via a second ro_query call
        assert source_mock.ro_query.await_count == 3
        edges_read_cypher = extract_cypher(source_mock.ro_query.call_args_list[1])
        assert 'RELATES_TO' in edges_read_cypher
        assert 'DISTINCT' in edges_read_cypher

        # fact_embedding is read via the raw transport for the node AND the edge
        assert fake_read_compact.await_count == 2
        edge_embed_call = fake_read_compact.call_args_list[1]
        assert edge_embed_call.args[0].name == SOURCE_GRAPH_FIXTURE
        assert EDGE_UUID_FIXTURE in edge_embed_call.kwargs.get('cypher', '')

        # target.query is called twice: (1) node CREATE, (2) edge CREATE
        assert target_mock.query.await_count == 2
        edge_create_call = target_mock.query.call_args_list[1]
        cypher = extract_cypher(edge_create_call)
        params = extract_params(edge_create_call)
        written = written_edge_properties(cypher, params)
        assert 'CREATE' in cypher
        assert 'RELATES_TO' in cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in cypher
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert written['uuid'] == EDGE_UUID_FIXTURE
        assert written['name'] == 'is_related_to'
        assert written['fact'] == 'Alice is related to Bob.'
        assert written['group_id'] == SOURCE_GRAPH_FIXTURE
        assert written['episodes'] == ['episode-uuid-1']

        assert result.edges_moved == 1

    @pytest.mark.asyncio
    async def test_edge_silently_matched_nothing_is_not_counted_as_moved(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """amend (reviewer_comprehensive correctness): the edge CREATE is a
        `MATCH (a),(b) CREATE (a)-[r]->(b)` that silently produces nothing
        when the other endpoint is absent from target_graph. When FalkorDB's
        own relationships_created stat reports 0 for that CREATE, the edge
        must NOT be counted in edges_moved -- and the drop must be visible
        via edges_skipped, from the return value alone.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE)
        target_mock = make_graph_mock()
        # node CREATE succeeds (unchecked by the code -- not MATCH-gated);
        # the edge CREATE's MATCH finds no endpoint -- the documented
        # silent-skip -- so relationships_created reports 0.
        target_mock.query = AsyncMock(side_effect=[
            MagicMock(),
            MagicMock(relationships_created=0),
        ])
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        assert result.edges_moved == 0
        assert result.edges_skipped == 1

    @pytest.mark.asyncio
    async def test_null_fact_embedding_recreates_edge_without_embedding_property(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A null/absent fact_embedding on the RELATES_TO edge is valid real
        data, not corruption: the edge CREATE still issues, omitting the
        fact_embedding property entirely (no vecf32 literal) while every
        other property/param is preserved, edges_moved still counts it, and
        the call does NOT raise.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE)
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        # NODE name_embedding read returns a real reply; EDGE fact_embedding
        # read returns None (null/absent).
        fake_read_compact = AsyncMock(side_effect=[COMPACT_VECTOR_REPLY_FIXTURE, None])
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        assert target_mock.query.await_count == 2
        edge_create_call = target_mock.query.call_args_list[1]
        cypher = extract_cypher(edge_create_call)
        params = extract_params(edge_create_call)
        assert 'CREATE' in cypher
        assert 'RELATES_TO' in cypher
        assert 'fact_embedding' not in cypher
        assert 'vecf32' not in cypher
        written = written_edge_properties(cypher, params)
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert written['uuid'] == EDGE_UUID_FIXTURE
        assert written['name'] == 'is_related_to'
        assert written['fact'] == 'Alice is related to Bob.'
        assert written['group_id'] == SOURCE_GRAPH_FIXTURE
        assert written['episodes'] == ['episode-uuid-1']

        assert result.edges_moved == 1
        assert result.edges_skipped == 0


# ---------------------------------------------------------------------------
# step-9: move_entity_across_graphs -- Episodic MENTIONS reattachment
# ---------------------------------------------------------------------------

EPISODE_UUID_FIXTURE = 'episode-dddd-4444'
MENTION_UUID_FIXTURE = 'mention-eeee-5555'

# (e.uuid, e.group_id, e.created_at, ep.uuid) -- a MENTIONS link from an
# Episodic node onto the moved Entity node.
MENTION_ROW_FIXTURE = [
    MENTION_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, '2026-01-01T00:00:00+00:00', EPISODE_UUID_FIXTURE,
]


class TestMoveEntityAcrossGraphsMentions:
    """S5 mentions reattachment: recreate the moved node's Episodic MENTIONS links."""

    @pytest.mark.asyncio
    async def test_recreates_mentions_link_for_episode(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(mentions=[MENTION_ROW_FIXTURE])
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # MENTIONS links are read from source via a third ro_query call
        assert source_mock.ro_query.await_count == 3
        mentions_read_cypher = extract_cypher(source_mock.ro_query.call_args_list[2])
        assert 'MENTIONS' in mentions_read_cypher
        assert 'Episodic' in mentions_read_cypher

        # target.query: (1) node CREATE, (2) mentions CREATE (no edges here)
        assert target_mock.query.await_count == 2
        mention_create_call = target_mock.query.call_args_list[1]
        cypher = extract_cypher(mention_create_call)
        params = extract_params(mention_create_call)
        assert 'MENTIONS' in cypher
        assert 'Episodic' in cypher
        assert params.get('episode_uuid') == EPISODE_UUID_FIXTURE
        assert params.get('entity_uuid') == NODE_UUID_FIXTURE
        assert params.get('edge_uuid') == MENTION_UUID_FIXTURE
        assert params.get('group_id') == SOURCE_GRAPH_FIXTURE

        assert result.mentions_moved == 1

    @pytest.mark.asyncio
    async def test_mention_silently_matched_nothing_is_not_counted_as_moved(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """amend (reviewer_comprehensive correctness): same silent-skip class
        as RELATES_TO edges -- when the MENTIONS CREATE's MATCH finds no
        Episodic node in target_graph, relationships_created reports 0.
        mentions_moved must not count it, and mentions_skipped must expose
        the drop.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(mentions=[MENTION_ROW_FIXTURE])
        target_mock = make_graph_mock()
        # node CREATE succeeds; the mention CREATE's MATCH finds no episode
        # node -- the documented silent-skip -- so relationships_created
        # reports 0.
        target_mock.query = AsyncMock(side_effect=[
            MagicMock(),
            MagicMock(relationships_created=0),
        ])
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        assert result.mentions_moved == 0
        assert result.mentions_skipped == 1


# ---------------------------------------------------------------------------
# step-11: move_entity_across_graphs -- CREATE-BEFORE-DELETE ordering
# ---------------------------------------------------------------------------

class TestMoveEntityAcrossGraphsOrdering:
    """S5 ordering: the source DETACH DELETE runs strictly after every target CREATE."""

    @pytest.mark.asyncio
    async def test_source_detach_delete_runs_after_all_target_creates(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Records mutating .query() call order across BOTH graphs into one
        shared list (each graph's .query is wrapped to append (role, cypher,
        params)), so the true cross-graph ordering of the target CREATEs vs.
        the source DETACH DELETE can be asserted directly -- not just each
        mock's own internal call order, which wouldn't distinguish "source
        deleted before target finished creating" from the reverse.
        """
        backend = make_backend(mock_config)
        call_order: list[tuple[str, str, dict]] = []

        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE, mentions=[MENTION_ROW_FIXTURE])

        async def _record_source_query(cypher, params=None):
            call_order.append(('source', cypher, params or {}))
            return MagicMock()

        source_mock.query = AsyncMock(side_effect=_record_source_query)

        target_mock = make_graph_mock()

        async def _record_target_query(cypher, params=None):
            call_order.append(('target', cypher, params or {}))
            return MagicMock()

        target_mock.query = AsyncMock(side_effect=_record_target_query)

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # node CREATE, edge CREATE, mention CREATE (all target) THEN the
        # source DETACH DELETE -- exactly 4 mutating calls, in this order.
        assert len(call_order) == 4
        roles = [role for role, _, _ in call_order]
        assert roles == ['target', 'target', 'target', 'source']
        for _role, cypher, _params in call_order[:3]:
            assert 'CREATE' in cypher

        # the delete is the final mutating call, targets source_graph only
        # (never target_graph), and is scoped to the moved node's uuid.
        final_role, final_cypher, final_params = call_order[-1]
        assert final_role == 'source'
        assert 'DETACH DELETE' in final_cypher
        assert final_params.get('uuid') == NODE_UUID_FIXTURE


# ---------------------------------------------------------------------------
# step-13: move_entity_across_graphs -- idempotency short-circuit
# ---------------------------------------------------------------------------

class TestMoveEntityAcrossGraphsIdempotency:
    """S5 idempotency: already-moved (present in target, absent in source) is a no-op."""

    @pytest.mark.asyncio
    async def test_already_moved_short_circuits_before_any_write(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """When the uuid is already present in target_graph and absent from
        source_graph, the call performs NO CREATE and NO DETACH DELETE, never
        touches the raw --compact embedding transport, and returns a
        MoveResult flagged already-moved. The already-moved probe (reading
        target) must run before any write -- there must be zero mutating
        calls on either graph.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))

        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[NODE_UUID_FIXTURE]])
        )

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # the probe reads target for presence ...
        target_mock.ro_query.assert_awaited_once()
        probe_params = extract_params(target_mock.ro_query.call_args)
        assert probe_params.get('uuid') == NODE_UUID_FIXTURE

        # ... and short-circuits before any mutation or embedding read.
        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

        assert isinstance(result, MoveResult)
        assert result.uuid == NODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE
        assert result.already_moved is True


# ---------------------------------------------------------------------------
# amend (reviewer_comprehensive correctness): move_entity_across_graphs --
# foreign-duplicate guard on the target-presence probe
# ---------------------------------------------------------------------------

class TestMoveEntityAcrossGraphsForeignDuplicateGuard:
    """S5 resume-vs-duplicate: a uuid present in BOTH graphs is only treated
    as a partially-completed move (resume) when target's name/created_at
    match source's; a divergence raises instead of silently overwriting the
    target's topology and deleting the source copy.
    """

    @pytest.mark.asyncio
    async def test_diverging_target_copy_raises_instead_of_silent_resume(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """uuid present in both graphs, but the target copy's name/created_at
        diverge from source's -- a genuine foreign duplicate (the scenario
        merge_foreign_duplicate exists to handle), not a resumed move. Must
        raise ForeignDuplicateSuspectedError before any read of edges/
        mentions or any mutation on either graph.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[NODE_ROW_FIXTURE]))

        target_mock = make_graph_mock()
        # Present in target, but with a DIFFERENT name/created_at than the
        # source copy -- a divergent, genuine duplicate rather than a
        # partial-move remnant of the SAME node.
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(
                result_set=[[NODE_UUID_FIXTURE, 'Bob', '2020-06-01T00:00:00+00:00']]
            )
        )

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        with pytest.raises(ForeignDuplicateSuspectedError):
            await move_entity_across_graphs(
                backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            )

        # No mutation on either graph, and the RELATES_TO/MENTIONS reads and
        # the embedding transport are never reached -- the guard fires
        # before any of that.
        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()
        assert source_mock.ro_query.await_count == 1

    @pytest.mark.asyncio
    async def test_matching_target_copy_proceeds_as_genuine_resume(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """uuid present in both graphs, target copy's name/created_at MATCH
        source's -- a genuine resume (the earlier attempt crashed strictly
        between the node CREATE and the source DETACH DELETE). Proceeds
        without raising: the node CREATE is skipped (already there), and
        the source DETACH DELETE still runs.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads()

        target_mock = make_graph_mock()
        # Same uuid/name/created_at as NODE_ROW_FIXTURE -- a genuine resume.
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(
                result_set=[[NODE_UUID_FIXTURE, 'Alice', '2026-01-01T00:00:00+00:00']]
            )
        )

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # node CREATE is skipped (already present) -- target.query is never
        # awaited (no edges/mentions in this scenario either) -- but the
        # source DETACH DELETE still runs.
        target_mock.query.assert_not_awaited()
        source_mock.query.assert_awaited_once()
        delete_cypher = extract_cypher(source_mock.query.call_args)
        assert 'DETACH DELETE' in delete_cypher

        assert isinstance(result, MoveResult)
        assert result.already_moved is False


# ---------------------------------------------------------------------------
# step-15: move_entity_across_graphs -- rewrite_group_id
# ---------------------------------------------------------------------------

class TestMoveEntityAcrossGraphsRewriteGroupId:
    """S5 rewrite_group_id: rewrites (or preserves) group_id on node/edge/mention."""

    @pytest.mark.asyncio
    async def test_rewrite_group_id_applies_to_node_edge_and_mention(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """When rewrite_group_id is given, the recreated node's CREATE sets
        group_id to the rewritten value, and the recreated edge/mention
        (both of which store a group_id) carry the SAME rewritten value --
        never the source's original group_id.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE, mentions=[MENTION_ROW_FIXTURE])
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        rewritten_group_id = 'know_live'
        await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            rewrite_group_id=rewritten_group_id,
        )

        assert target_mock.query.await_count == 3
        node_params = extract_params(target_mock.query.call_args_list[0])
        edge_call = target_mock.query.call_args_list[1]
        edge_written = written_edge_properties(extract_cypher(edge_call), extract_params(edge_call))
        mention_params = extract_params(target_mock.query.call_args_list[2])

        assert node_params.get('group_id') == rewritten_group_id
        assert edge_written['group_id'] == rewritten_group_id
        assert mention_params.get('group_id') == rewritten_group_id
        # never the source's original group_id
        assert SOURCE_GRAPH_FIXTURE not in (
            node_params.get('group_id'), edge_written['group_id'], mention_params.get('group_id'),
        )

    @pytest.mark.asyncio
    async def test_no_rewrite_preserves_original_group_id(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """When rewrite_group_id is None (the Phase-1 default), the node's
        original group_id property is preserved unchanged on the recreated
        node/edge/mention.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = _s5_source_reads(EDGE_FIXTURE, mentions=[MENTION_ROW_FIXTURE])
        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        await move_entity_across_graphs(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        assert target_mock.query.await_count == 3
        node_params = extract_params(target_mock.query.call_args_list[0])
        edge_call = target_mock.query.call_args_list[1]
        edge_written = written_edge_properties(extract_cypher(edge_call), extract_params(edge_call))
        mention_params = extract_params(target_mock.query.call_args_list[2])

        assert node_params.get('group_id') == SOURCE_GRAPH_FIXTURE
        assert edge_written['group_id'] == SOURCE_GRAPH_FIXTURE
        assert mention_params.get('group_id') == SOURCE_GRAPH_FIXTURE


# ---------------------------------------------------------------------------
# step-17: merge_foreign_duplicate -- unique-edge classification (pure)
# ---------------------------------------------------------------------------

class TestClassifyUniqueWrongEdges:
    """classify_unique_wrong_edges(home, wrong) -> wrong-only edge uuids (set-diff)."""

    def test_returns_edges_unique_to_wrong_copy(self):
        """Given home={a,b} and wrong={b,c,d}, unique(wrong) == {c,d}."""
        home_edge_uuids = {'a', 'b'}
        wrong_edge_uuids = {'b', 'c', 'd'}
        assert classify_unique_wrong_edges(home_edge_uuids, wrong_edge_uuids) == {'c', 'd'}

    def test_empty_when_wrong_copy_has_no_edges(self):
        """An empty wrong-copy edge set classifies as no unique edges."""
        assert classify_unique_wrong_edges({'a', 'b'}, set()) == set()

    def test_empty_when_all_wrong_edges_already_on_home(self):
        """Every wrong-copy edge already present on home classifies as empty."""
        assert classify_unique_wrong_edges({'a', 'b', 'c'}, {'a', 'b'}) == set()


# ---------------------------------------------------------------------------
# step-19: merge_foreign_duplicate -- recreate-then-delete, no edge lost
# ---------------------------------------------------------------------------

HOME_GRAPH_FIXTURE = SOURCE_GRAPH_FIXTURE
WRONG_GRAPH_FIXTURE = TARGET_GRAPH_FIXTURE

SHARED_EDGE_UUID_FIXTURE = 'edge-shared-9999'
HOME_ONLY_EDGE_UUID_FIXTURE = 'edge-home-only-8888'
UNIQUE_WRONG_EDGE_UUID_FIXTURE = 'edge-unique-wrong-7777'

# The edge shared by both copies (already accounted for on home) -- must NOT
# be recreated.
SHARED_EDGE_FIXTURE = EdgeFixture(
    src_uuid=NODE_UUID_FIXTURE,
    dst_uuid=OTHER_NODE_UUID_FIXTURE,
    properties={
        'uuid': SHARED_EDGE_UUID_FIXTURE,
        'name': 'is_related_to',
        'fact': 'Alice is related to Bob.',
        'valid_at': '2026-01-01T00:00:00+00:00',
        'invalid_at': None,
        'created_at': '2026-01-01T00:00:00+00:00',
        'group_id': WRONG_GRAPH_FIXTURE,
        'episodes': ['episode-uuid-1'],
    },
)
# The wrong-copy's edge that's UNIQUE to it (absent from home) -- must be
# recreated on home with a byte-exact fact_embedding.
UNIQUE_WRONG_EDGE_FIXTURE = EdgeFixture(
    src_uuid=NODE_UUID_FIXTURE,
    dst_uuid=OTHER_NODE_UUID_FIXTURE,
    properties={
        'uuid': UNIQUE_WRONG_EDGE_UUID_FIXTURE,
        'name': 'is_related_to',
        'fact': 'Alice is related to Carol.',
        'valid_at': '2026-01-02T00:00:00+00:00',
        'invalid_at': None,
        'created_at': '2026-01-02T00:00:00+00:00',
        'group_id': WRONG_GRAPH_FIXTURE,
        'episodes': ['episode-uuid-2'],
    },
)


class TestMergeForeignDuplicate:
    """S6 merge: recreate the wrong-copy's unique edges on home, then delete wrong."""

    @pytest.mark.asyncio
    async def test_recreates_unique_edges_then_deletes_wrong_copy_no_edge_lost(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """home has 2 edges (one shared with wrong, one home-only); wrong has
        2 edges (the shared one + one unique to it). Only the unique edge
        should be recreated on home -- with a byte-exact fact_embedding --
        and the wrong-graph-copy DETACH DELETE must run strictly after that
        recreate. Post: home_edge_count_after == home_edge_count_before + 1,
        matching len(unique(wrong)); the shared edge is counted once, not
        duplicated.
        """
        backend = make_backend(mock_config)
        call_order: list[tuple[str, str, dict]] = []

        wrong_mock = make_graph_mock()
        wrong_mock.ro_query = AsyncMock(
            side_effect=lambda cypher, params=None: answer_edge_read(
                cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE,
            )
        )

        async def _record_wrong_query(cypher, params=None):
            call_order.append(('wrong', cypher, params or {}))
            return MagicMock()

        wrong_mock.query = AsyncMock(side_effect=_record_wrong_query)

        home_mock = make_graph_mock()
        # Independent before/after re-reads (not a single static
        # return_value): before-read == 2 edges (shared + home-only);
        # after-read == 3 edges, reflecting the landed unique-edge recreate.
        # home_edge_count_after must come from the after-read, not from
        # arithmetic on home_edge_count_before + edges_recreated.
        home_mock.ro_query = AsyncMock(
            side_effect=[
                MagicMock(
                    result_set=[[SHARED_EDGE_UUID_FIXTURE], [HOME_ONLY_EDGE_UUID_FIXTURE]]
                ),
                MagicMock(
                    result_set=[
                        [SHARED_EDGE_UUID_FIXTURE],
                        [HOME_ONLY_EDGE_UUID_FIXTURE],
                        [UNIQUE_WRONG_EDGE_UUID_FIXTURE],
                    ]
                ),
            ]
        )

        async def _record_home_query(cypher, params=None):
            call_order.append(('home', cypher, params or {}))
            return MagicMock()

        home_mock.query = AsyncMock(side_effect=_record_home_query)

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await merge_foreign_duplicate(
            backend, NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE,
        )

        # (a) exactly one mutating home call (the unique edge's CREATE) and
        # one mutating wrong call (the DETACH DELETE) -- the shared edge is
        # NOT recreated.
        assert len(call_order) == 2
        create_role, create_cypher, create_params = call_order[0]
        assert create_role == 'home'
        assert 'CREATE' in create_cypher
        assert 'RELATES_TO' in create_cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in create_cypher
        create_written = written_edge_properties(create_cypher, create_params)
        assert create_written['uuid'] == UNIQUE_WRONG_EDGE_UUID_FIXTURE
        assert create_params.get('src_uuid') == NODE_UUID_FIXTURE
        assert create_params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert create_written['fact'] == 'Alice is related to Carol.'

        fake_read_compact.assert_awaited_once()
        assert fake_read_compact.call_args.args[0].name == WRONG_GRAPH_FIXTURE
        assert UNIQUE_WRONG_EDGE_UUID_FIXTURE in fake_read_compact.call_args.kwargs.get('cypher', '')

        # (b) the wrong-graph-copy DETACH DELETE runs strictly AFTER the
        # recreate, and is scoped to wrong_graph (never home_graph).
        delete_role, delete_cypher, delete_params = call_order[1]
        assert delete_role == 'wrong'
        assert 'DETACH DELETE' in delete_cypher
        assert delete_params.get('uuid') == NODE_UUID_FIXTURE

        # (c) no edge lost, none double-counted -- home_edge_count_after is
        # sourced from the independent after-read (3), not the arithmetic
        # home_edge_count_before + edges_recreated (which would also be 3
        # here, but for the wrong reason -- see the dedicated mismatch test
        # below that tells the two apart).
        assert isinstance(result, MergeResult)
        assert result.home_edge_count_before == 2
        assert result.edges_recreated == 1
        assert result.home_edge_count_after == 3
        assert result.unique_wrong_edge_uuids == {UNIQUE_WRONG_EDGE_UUID_FIXTURE}

    @pytest.mark.asyncio
    async def test_null_fact_embedding_recreates_edge_without_embedding_property(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A null/absent fact_embedding on the wrong copy's unique edge is
        valid real data, not corruption: it is still recreated on the home
        copy, omitting the fact_embedding property entirely (no vecf32
        literal) while every other property/param is preserved, the wrong
        copy is still DETACH-DELETEd LAST (create-before-delete preserved),
        and the call does NOT raise.
        """
        backend = make_backend(mock_config)
        call_order: list[tuple[str, str, dict]] = []

        wrong_mock = make_graph_mock()
        wrong_mock.ro_query = AsyncMock(
            side_effect=lambda cypher, params=None: answer_edge_read(
                cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE,
            )
        )

        async def _record_wrong_query(cypher, params=None):
            call_order.append(('wrong', cypher, params or {}))
            return MagicMock()

        wrong_mock.query = AsyncMock(side_effect=_record_wrong_query)

        home_mock = make_graph_mock()
        home_mock.ro_query = AsyncMock(
            side_effect=[
                MagicMock(
                    result_set=[[SHARED_EDGE_UUID_FIXTURE], [HOME_ONLY_EDGE_UUID_FIXTURE]]
                ),
                MagicMock(
                    result_set=[
                        [SHARED_EDGE_UUID_FIXTURE],
                        [HOME_ONLY_EDGE_UUID_FIXTURE],
                        [UNIQUE_WRONG_EDGE_UUID_FIXTURE],
                    ]
                ),
            ]
        )

        async def _record_home_query(cypher, params=None):
            call_order.append(('home', cypher, params or {}))
            return MagicMock()

        home_mock.query = AsyncMock(side_effect=_record_home_query)

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        # the unique wrong-copy edge's fact_embedding reads None (null/absent).
        fake_read_compact = AsyncMock(return_value=None)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await merge_foreign_duplicate(
            backend, NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE,
        )

        assert len(call_order) == 2
        create_role, create_cypher, create_params = call_order[0]
        assert create_role == 'home'
        assert 'CREATE' in create_cypher
        assert 'RELATES_TO' in create_cypher
        assert 'fact_embedding' not in create_cypher
        assert 'vecf32' not in create_cypher
        create_written = written_edge_properties(create_cypher, create_params)
        assert create_written['uuid'] == UNIQUE_WRONG_EDGE_UUID_FIXTURE
        assert create_params.get('src_uuid') == NODE_UUID_FIXTURE
        assert create_params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert create_written['fact'] == 'Alice is related to Carol.'

        # the wrong-graph-copy DETACH DELETE still runs strictly AFTER the
        # recreate -- create-before-delete preserved for a null-embedding edge.
        delete_role, delete_cypher, delete_params = call_order[1]
        assert delete_role == 'wrong'
        assert 'DETACH DELETE' in delete_cypher
        assert delete_params.get('uuid') == NODE_UUID_FIXTURE

        assert result.edges_recreated == 1
        assert result.home_edge_count_before == 2
        assert result.home_edge_count_after == 3

    @pytest.mark.asyncio
    async def test_home_edge_count_after_is_independent_reread_not_arithmetic(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """home_edge_count_after must be an INDEPENDENT re-read of home's
        edge set taken after the recreate loop, not the arithmetic
        ``home_edge_count_before + edges_recreated``.

        Here the unique edge's CREATE silently matches no endpoint (the
        documented silent-skip when the other endpoint is absent from
        home), so a re-read of home after the recreate loop still shows
        the original 2 edges. A re-read impl reports
        ``home_edge_count_after == 2``; the arithmetic tautology
        (2 + 1 == 3) would mask the loss instead of surfacing it. This
        assertion fails against the current arithmetic impl (which yields
        3) and passes only for a genuine re-read impl.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()
        wrong_mock.ro_query = AsyncMock(
            side_effect=lambda cypher, params=None: answer_edge_read(
                cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE,
            )
        )
        wrong_mock.query = AsyncMock(return_value=MagicMock())

        home_mock = make_graph_mock()
        # before-read == 2 edges; after-read STILL == 2 edges -- the unique
        # edge's CREATE matched no endpoint, so home is unchanged.
        unchanged_result_set = [
            [SHARED_EDGE_UUID_FIXTURE], [HOME_ONLY_EDGE_UUID_FIXTURE],
        ]
        home_mock.ro_query = AsyncMock(
            side_effect=[
                MagicMock(result_set=list(unchanged_result_set)),
                MagicMock(result_set=list(unchanged_result_set)),
            ]
        )
        home_mock.query = AsyncMock(return_value=MagicMock())

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await merge_foreign_duplicate(
            backend, NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE,
        )

        assert result.home_edge_count_before == 2
        assert result.edges_recreated == 1
        assert result.home_edge_count_after == 2
        assert result.home_edge_count_after != (
            result.home_edge_count_before + result.edges_recreated
        )


# ---------------------------------------------------------------------------
# task 2415 (CGL-η follow-up): three-phase barrier-ordered apply primitives.
#
# move_entity_across_graphs' single-call recreate-then-DETACH-DELETE loses a
# co-moving neighbour's shared edge: the first-processed endpoint's target
# CREATE silently skips the edge (the other endpoint isn't in target yet),
# then the source node is unconditionally DETACH DELETEd, destroying the
# edge before the second endpoint is ever processed. The fix restructures
# --apply into three barrier-ordered batch passes -- create every target
# node (Phase A, this section), THEN recreate every edge/mention (Phase B),
# THEN delete every source node (Phase C) -- so both endpoints of a
# co-moving edge are always present in target before any edge is recreated,
# and no source is deleted until every edge is recreated.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# step-1: create_moved_node (Phase A) -- node-only create, no edges/mentions/delete
# ---------------------------------------------------------------------------

class TestCreateMovedNode:
    """create_moved_node(graphiti, uuid, source_graph, target_graph, *, rewrite_group_id=None).

    Phase A of the three-phase apply: CREATEs the Entity node in
    target_graph -- and ONLY the node. No RELATES_TO/MENTIONS recreate and
    no source DETACH DELETE happen here (those are recreate_subgraph_
    relationships / delete_source_node, Phase B / Phase C respectively) --
    this is what lets every target node exist BEFORE any edge is recreated.
    """

    @pytest.mark.asyncio
    async def test_creates_node_in_target_with_byte_exact_embedding_and_rewritten_group_id(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Reads node scalar props via ro_query + the exact name_embedding via
        the raw --compact transport (group_id=source_graph), then CREATEs the
        node in target with the byte-exact vecf32 literal and rewrite_group_id
        applied to n.group_id.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[NODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        # unconditional target-presence probe: node absent from target.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        rewritten_group_id = 'dark_factory_rewritten'
        result = await create_moved_node(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            rewrite_group_id=rewritten_group_id,
        )

        # reads node props from source, and the exact name_embedding via the
        # raw transport (group_id=source_graph).
        read_params = extract_params(source_mock.ro_query.call_args_list[0])
        assert read_params.get('uuid') == NODE_UUID_FIXTURE
        fake_read_compact.assert_awaited_once()
        assert fake_read_compact.call_args.args[0].name == SOURCE_GRAPH_FIXTURE

        # CREATEs the node in target with the byte-exact vecf32 literal and
        # the rewritten group_id -- never the source's original group_id.
        target_mock.query.assert_awaited_once()
        cypher = extract_cypher(target_mock.query.call_args)
        params = extract_params(target_mock.query.call_args)
        assert 'CREATE' in cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in cypher
        assert params.get('uuid') == NODE_UUID_FIXTURE
        assert params.get('name') == 'Alice'
        assert params.get('group_id') == rewritten_group_id

        assert isinstance(result, CreateResult)
        assert result.uuid == NODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE
        assert result.already_created is False

    @pytest.mark.asyncio
    async def test_null_name_embedding_creates_node_without_embedding_property(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A null/absent name_embedding (_read_compact_vector returns None)
        is valid real data, not corruption: the node CREATE still issues,
        omitting the name_embedding property entirely (no vecf32 literal)
        while every other property/param is preserved, and the call does
        NOT raise.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[NODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=None)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await create_moved_node(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        target_mock.query.assert_awaited_once()
        cypher = extract_cypher(target_mock.query.call_args)
        params = extract_params(target_mock.query.call_args)
        assert 'CREATE' in cypher
        assert 'name_embedding' not in cypher
        assert 'vecf32' not in cypher
        assert params.get('uuid') == NODE_UUID_FIXTURE
        assert params.get('name') == 'Alice'
        assert params.get('group_id') == SOURCE_GRAPH_FIXTURE
        assert params.get('summary') == 'Alice is a person.'
        assert params.get('created_at') == '2026-01-01T00:00:00+00:00'

        assert isinstance(result, CreateResult)
        assert result.already_created is False

    @pytest.mark.asyncio
    async def test_issues_no_edge_or_mention_recreate_and_no_source_delete(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Phase A is node-create ONLY: no RELATES_TO/MENTIONS reads or
        recreate, and source.query is never awaited at all -- no DETACH
        DELETE happens here (that's Phase C's delete_source_node).
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[NODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        await create_moved_node(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # exactly one ro_query on source (node scalar props) -- no
        # RELATES_TO/MENTIONS reads.
        assert source_mock.ro_query.await_count == 1
        # exactly one mutating call: the node CREATE on target.
        assert target_mock.query.await_count == 1
        # source is NEVER mutated -- no DETACH DELETE (that's Phase C).
        source_mock.query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_already_present_in_target_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Node already present in target, absent from source (the
        unconditional target-presence probe backs this, run regardless of
        source presence) -- a no-op returning already_created=True; no
        mutation on either graph, and the raw embedding transport is never
        reached.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(
                result_set=[[NODE_UUID_FIXTURE, 'Alice', '2026-01-01T00:00:00+00:00']]
            )
        )
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await create_moved_node(
            backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

        assert isinstance(result, CreateResult)
        assert result.uuid == NODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE
        assert result.already_created is True

    @pytest.mark.asyncio
    async def test_divergent_duplicate_raises_foreign_duplicate_suspected(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Present in BOTH graphs, but target's name/created_at diverge from
        source's -- a genuine foreign duplicate (merge_foreign_duplicate's
        territory), not a partially-completed move. Raises
        ForeignDuplicateSuspectedError before any mutation on either graph.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[NODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(
                result_set=[[NODE_UUID_FIXTURE, 'Bob', '2020-06-01T00:00:00+00:00']]
            )
        )
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        with pytest.raises(ForeignDuplicateSuspectedError):
            await create_moved_node(
                backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            )

        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_absent_from_both_graphs_raises_node_not_found(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Absent from BOTH source and target -- genuinely not found, raises
        NodeNotFoundError.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        with pytest.raises(NodeNotFoundError):
            await create_moved_node(
                backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            )

        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()


# ---------------------------------------------------------------------------
# step-3: delete_source_node (Phase C) -- DETACH DELETE only, no CREATE
# ---------------------------------------------------------------------------

class TestDeleteSourceNode:
    """delete_source_node(graphiti, uuid, source_graph) -- Phase C of the
    three-phase apply. Issued only after Phase A (create_moved_node) and
    Phase B (recreate_subgraph_relationships) have both completed for the
    WHOLE batch, so every edge is guaranteed recreated before any source is
    deleted -- this is what closes the co-moving-edge-loss bug.
    """

    @pytest.mark.asyncio
    async def test_issues_single_detach_delete_against_source_only(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """Issues exactly one DETACH DELETE against _graph_for(source_graph)
        with the uuid param, and touches NO other graph. Only source_graph is
        registered in the routing map, so a call resolving any other graph
        (e.g. target_graph) raises KeyError instead of silently succeeding.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({SOURCE_GRAPH_FIXTURE: source_mock})

        await delete_source_node(backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE)

        assert source_mock.query.await_count == 1
        cypher = extract_cypher(source_mock.query.call_args)
        params = extract_params(source_mock.query.call_args)
        assert 'DETACH DELETE' in cypher
        assert 'CREATE' not in cypher
        assert params.get('uuid') == NODE_UUID_FIXTURE

    @pytest.mark.asyncio
    async def test_missing_source_node_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """A source node already gone (e.g. a re-run after a completed
        apply) is a safe no-op -- deleting a non-existent uuid does not
        raise, even when the underlying MATCH...DETACH DELETE matches
        nothing (simulated here via a zero-nodes-deleted stat).
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.query = AsyncMock(return_value=MagicMock(nodes_deleted=0))
        backend._driver._get_graph = _route_graphs({SOURCE_GRAPH_FIXTURE: source_mock})

        # Must not raise.
        await delete_source_node(backend, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE)

        assert source_mock.query.await_count == 1
        cypher = extract_cypher(source_mock.query.call_args)
        assert 'DETACH DELETE' in cypher


# ---------------------------------------------------------------------------
# step-1/2 (task 2502): create_moved_episode (Phase A, Episodic-scoped,
# embedding-free episode relocation)
# ---------------------------------------------------------------------------

MOVED_EPISODE_UUID_FIXTURE = 'episode-aaaa-2222'

# (uuid, name, group_id, source_description, source, content, entity_edges,
# created_at, valid_at) -- the full Episodic property set (graphiti_core's
# own EPISODIC_NODE_RETURN / get_episode_node_save_query, models/nodes/
# node_db_queries.py) -- NO embedding property exists on an Episodic node.
EPISODE_ROW_FIXTURE = [
    MOVED_EPISODE_UUID_FIXTURE, 'Episode 1', SOURCE_GRAPH_FIXTURE, 'test source',
    'message', 'Alice said hello.', ['edge-uuid-1', 'edge-uuid-2'],
    '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
]


class TestCreateMovedEpisode:
    """create_moved_episode(graphiti, uuid, source_graph, target_graph, *, rewrite_group_id=None).

    Phase A of the three-phase apply, Episodic-scoped (task 2502): CREATEs
    the Episodic node in target_graph -- and ONLY the node. Episodes carry
    no embedding (graphiti_core's own episode save query never sets one),
    so this is a plain verbatim property copy -- no raw --compact transport
    read, no vecf32 literal, unlike create_moved_node's name_embedding.
    """

    @pytest.mark.asyncio
    async def test_creates_episode_in_target_with_verbatim_props_and_rewritten_group_id(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Reads the episode's scalar props via ro_query, then CREATEs the
        episode in target with every property copied verbatim (entity_edges
        included) except group_id, which is rewritten.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[EPISODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        # unconditional target-presence probe: episode absent from target.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock()
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        rewritten_group_id = 'dark_factory_rewritten'
        result = await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            rewrite_group_id=rewritten_group_id,
        )

        read_params = extract_params(source_mock.ro_query.call_args_list[0])
        assert read_params.get('uuid') == MOVED_EPISODE_UUID_FIXTURE

        target_mock.query.assert_awaited_once()
        cypher = extract_cypher(target_mock.query.call_args)
        params = extract_params(target_mock.query.call_args)
        assert 'CREATE' in cypher
        assert ':Episodic' in cypher
        assert params.get('uuid') == MOVED_EPISODE_UUID_FIXTURE
        assert params.get('name') == 'Episode 1'
        assert params.get('group_id') == rewritten_group_id
        assert params.get('source_description') == 'test source'
        assert params.get('source') == 'message'
        assert params.get('content') == 'Alice said hello.'
        assert params.get('entity_edges') == ['edge-uuid-1', 'edge-uuid-2']
        assert params.get('created_at') == '2026-01-01T00:00:00+00:00'
        assert params.get('valid_at') == '2026-01-01T00:00:00+00:00'

        fake_read_compact.assert_not_awaited()

        assert isinstance(result, EpisodeCreateResult)
        assert result.uuid == MOVED_EPISODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE
        assert result.already_created is False

    @pytest.mark.asyncio
    async def test_no_rewrite_group_id_carries_source_group_id(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """rewrite_group_id=None (default) carries the source episode's own
        group_id unchanged."""
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[EPISODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        params = extract_params(target_mock.query.call_args)
        assert params.get('group_id') == SOURCE_GRAPH_FIXTURE

    @pytest.mark.asyncio
    async def test_no_embedding_transport_used(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Episodes carry no embedding: _read_compact_vector is never
        called, and the CREATE Cypher never mentions name_embedding/vecf32.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[EPISODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock()
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        fake_read_compact.assert_not_awaited()
        cypher = extract_cypher(target_mock.query.call_args)
        assert 'name_embedding' not in cypher
        assert 'vecf32' not in cypher

    @pytest.mark.asyncio
    async def test_create_targets_episodic_label_not_entity(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """The CREATE Cypher targets :Episodic, never :Entity."""
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[EPISODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        cypher = extract_cypher(target_mock.query.call_args)
        assert ':Episodic' in cypher
        assert ':Entity' not in cypher

    @pytest.mark.asyncio
    async def test_already_present_in_target_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Episode already present in target, absent from source (the
        unconditional target-presence probe backs this, run regardless of
        source presence) -- a no-op returning already_created=True; no
        mutation on either graph, and the raw embedding transport is never
        reached.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[MOVED_EPISODE_UUID_FIXTURE]])
        )
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock()
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        result = await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

        assert isinstance(result, EpisodeCreateResult)
        assert result.uuid == MOVED_EPISODE_UUID_FIXTURE
        assert result.source_graph == SOURCE_GRAPH_FIXTURE
        assert result.target_graph == TARGET_GRAPH_FIXTURE
        assert result.already_created is True

    @pytest.mark.asyncio
    async def test_absent_from_both_graphs_raises_node_not_found(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """Absent from BOTH source and target -- genuinely not found, raises
        NodeNotFoundError.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        with pytest.raises(NodeNotFoundError):
            await create_moved_episode(
                backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
            )

        target_mock.query.assert_not_awaited()
        source_mock.query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_issues_no_edge_or_mention_recreate_and_no_source_delete(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """Phase A is episode-create ONLY: no RELATES_TO/MENTIONS reads or
        recreate, and source.query is never awaited at all -- no DETACH
        DELETE happens here (that's Phase C's delete_source_episode).
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[EPISODE_ROW_FIXTURE]))
        target_mock = make_graph_mock()
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        await create_moved_episode(
            backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        )

        # exactly one ro_query on source (episode scalar props) -- no
        # RELATES_TO/MENTIONS reads.
        assert source_mock.ro_query.await_count == 1
        # exactly one mutating call: the episode CREATE on target.
        assert target_mock.query.await_count == 1
        # source is NEVER mutated -- no DETACH DELETE (that's Phase C).
        source_mock.query.assert_not_awaited()


# ---------------------------------------------------------------------------
# step-3/4 (task 2502): delete_source_episode (Phase C) -- DETACH DELETE
# only, no CREATE
# ---------------------------------------------------------------------------

class TestDeleteSourceEpisode:
    """delete_source_episode(graphiti, uuid, source_graph) -- Phase C of the
    three-phase apply, Episodic-scoped (task 2502). Issued only after Phase
    A (create_moved_episode) and Phase B (recreate_subgraph_relationships,
    unchanged) have both completed for the WHOLE batch, so every MENTIONS
    link is guaranteed recreated before any source episode is deleted.
    """

    @pytest.mark.asyncio
    async def test_issues_single_detach_delete_against_source_only(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """Issues exactly one DETACH DELETE against _graph_for(source_graph)
        with the uuid param, and touches NO other graph. Only source_graph is
        registered in the routing map, so a call resolving any other graph
        (e.g. target_graph) raises KeyError instead of silently succeeding.
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({SOURCE_GRAPH_FIXTURE: source_mock})

        await delete_source_episode(backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE)

        assert source_mock.query.await_count == 1
        cypher = extract_cypher(source_mock.query.call_args)
        params = extract_params(source_mock.query.call_args)
        assert 'DETACH DELETE' in cypher
        assert ':Episodic' in cypher
        assert 'CREATE' not in cypher
        assert params.get('uuid') == MOVED_EPISODE_UUID_FIXTURE

    @pytest.mark.asyncio
    async def test_missing_source_episode_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock,
    ):
        """A source episode already gone (e.g. a re-run after a completed
        apply) is a safe no-op -- deleting a non-existent uuid does not
        raise, even when the underlying MATCH...DETACH DELETE matches
        nothing (simulated here via a zero-nodes-deleted stat).
        """
        backend = make_backend(mock_config)
        source_mock = make_graph_mock()
        source_mock.query = AsyncMock(return_value=MagicMock(nodes_deleted=0))
        backend._driver._get_graph = _route_graphs({SOURCE_GRAPH_FIXTURE: source_mock})

        # Must not raise.
        await delete_source_episode(backend, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE)

        assert source_mock.query.await_count == 1
        cypher = extract_cypher(source_mock.query.call_args)
        assert 'DETACH DELETE' in cypher


# ---------------------------------------------------------------------------
# step-5: recreate_subgraph_relationships (Phase B core) -- co-moving pair
# ---------------------------------------------------------------------------

def _move_spec(uuid: str, source_graph: str, target_graph: str) -> dict:
    """A minimal MOVE-dispositioned manifest-node-shaped spec for Phase B tests.

    recreate_subgraph_relationships consumes manifest node records (uuid,
    disposition, source_graph, target_graph) directly -- the same shape
    run()'s apply loop partitions into move_specs/merge_specs (task 2415
    step-12) -- so tests build specs with this same shape rather than a
    bespoke test-only type.
    """
    return {
        'uuid': uuid, 'disposition': 'MOVE',
        'source_graph': source_graph, 'target_graph': target_graph,
    }


def _merge_spec(uuid: str, wrong_graph: str, home_graph: str) -> dict:
    """A minimal MERGE-dispositioned manifest-node-shaped spec for Phase B tests."""
    return {
        'uuid': uuid, 'disposition': 'MERGE',
        'source_graph': wrong_graph, 'target_graph': home_graph,
    }


# A third graph, distinct from SOURCE_GRAPH_FIXTURE/TARGET_GRAPH_FIXTURE, used
# only by the cross-target scenarios below (two migrating specs resolving to
# two DIFFERENT destination graphs).
SECOND_TARGET_GRAPH_FIXTURE = 'reify'


class TestRecreateSubgraphRelationships:
    """recreate_subgraph_relationships(graphiti, specs) -- Phase B core.

    Given a batch of MOVE/MERGE specs (manifest-node-shaped dicts: uuid,
    disposition, source_graph, target_graph), recreates every RELATES_TO
    edge and Episodic MENTIONS link incident to the batch -- deduped by
    uuid across the WHOLE batch, so a co-moving neighbour's shared edge
    (silently skipped then destroyed by the old single-call move_entity_
    across_graphs loop) survives. Issues NO DETACH DELETE -- that is
    delete_source_node's job (Phase C), called only after this phase
    completes for the WHOLE batch.
    """

    @pytest.mark.asyncio
    async def test_co_moving_pair_shared_edge_recreated_exactly_once(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Two MOVE specs (A, B), both -> the SAME target T, whose shared
        source graph holds ONE RELATES_TO edge between them. Reading each
        spec's incident edges returns that SAME edge row twice (once as A's
        neighbour, once as B's) -- recreate_subgraph_relationships must
        dedupe by edge uuid and recreate it EXACTLY ONCE in T, never
        duplicating it -- proving the co-moving-edge-loss bug is closed by
        the barrier (both A and B already exist in T by the time this runs,
        via create_moved_node in Phase A). Also recreates the incident
        MENTIONS link, and issues NO DETACH DELETE anywhere.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            params = params or {}
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, EDGE_FIXTURE)
            if 'MENTIONS' in cypher:
                if params.get('uuid') == NODE_UUID_FIXTURE:
                    return MagicMock(result_set=[MENTION_ROW_FIXTURE])
                return MagicMock(result_set=[])
            return MagicMock(result_set=[])

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()
        # Presence probes against T (the edge-already-recreated idempotency
        # check) report "not yet present" -- a first-time apply.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [
            _move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
            _move_spec(OTHER_NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
        ]

        result = await recreate_subgraph_relationships(backend, specs)

        # the shared edge is recreated EXACTLY ONCE in T, deduped by edge
        # uuid -- not once per incident spec (which would double-create it).
        edge_create_calls = [
            call for call in target_mock.query.call_args_list
            if 'RELATES_TO' in extract_cypher(call)
        ]
        assert len(edge_create_calls) == 1
        cypher = extract_cypher(edge_create_calls[0])
        params = extract_params(edge_create_calls[0])
        assert 'CREATE' in cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in cypher
        written = written_edge_properties(cypher, params)
        assert written['uuid'] == EDGE_UUID_FIXTURE
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert written['fact'] == 'Alice is related to Bob.'
        assert written['group_id'] == TARGET_GRAPH_FIXTURE

        # the fact_embedding is read via the raw transport, from the shared
        # SOURCE graph (never from either endpoint's target).
        embed_calls = [
            c for c in fake_read_compact.call_args_list
            if EDGE_UUID_FIXTURE in c.kwargs.get('cypher', '')
        ]
        assert len(embed_calls) == 1
        assert embed_calls[0].args[0].name == SOURCE_GRAPH_FIXTURE

        # the incident MENTIONS link is also recreated.
        mention_create_calls = [
            call for call in target_mock.query.call_args_list
            if 'MENTIONS' in extract_cypher(call)
        ]
        assert len(mention_create_calls) == 1
        mention_params = extract_params(mention_create_calls[0])
        assert mention_params.get('entity_uuid') == NODE_UUID_FIXTURE
        assert mention_params.get('episode_uuid') == EPISODE_UUID_FIXTURE

        # NO DETACH DELETE anywhere -- that's delete_source_node's job
        # (Phase C), run only after this phase completes for the batch.
        for call in target_mock.query.call_args_list + source_mock.query.call_args_list:
            assert 'DETACH DELETE' not in extract_cypher(call)
        source_mock.query.assert_not_awaited()

        assert isinstance(result, SubgraphEdgeResult)
        assert result.edges_recreated == 1
        assert result.edges_skipped == 0
        assert result.dropped_cross_target == []
        assert result.embedding_omitted == 0

    @pytest.mark.asyncio
    async def test_edge_between_two_different_targets_is_dropped_not_created_in_either(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Two MOVE specs sharing an edge but resolving to DIFFERENT target
        graphs (A -> T1, B -> T2): FalkorDB RELATES_TO edges are single-graph,
        so the edge cannot be recreated in EITHER T1 or T2. It must be
        reported in dropped_cross_target (edge uuid, both endpoint uuids,
        both resolved targets, a reason) -- never silently lost, and no
        CREATE is issued against either graph.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, EDGE_FIXTURE)
            return MagicMock(result_set=[])  # no MENTIONS in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        t1_mock = make_graph_mock()
        t2_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: t1_mock,
            SECOND_TARGET_GRAPH_FIXTURE: t2_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [
            _move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
            _move_spec(OTHER_NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, SECOND_TARGET_GRAPH_FIXTURE),
        ]

        result = await recreate_subgraph_relationships(backend, specs)

        # no CREATE issued on EITHER graph for this edge.
        t1_mock.query.assert_not_awaited()
        t2_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

        assert result.edges_recreated == 0
        assert result.edges_skipped == 0
        assert len(result.dropped_cross_target) == 1
        dropped = result.dropped_cross_target[0]
        assert dropped['edge_uuid'] == EDGE_UUID_FIXTURE
        assert dropped['src_uuid'] == NODE_UUID_FIXTURE
        assert dropped['dst_uuid'] == OTHER_NODE_UUID_FIXTURE
        assert dropped['src_target'] == TARGET_GRAPH_FIXTURE
        assert dropped['dst_target'] == SECOND_TARGET_GRAPH_FIXTURE
        reason = dropped['reason'].lower()
        assert 'cross-graph' in reason or 'cross graph' in reason
        assert 'manual review' in reason or 'review' in reason

    @pytest.mark.asyncio
    async def test_non_migrating_endpoint_absent_from_target_is_dropped_not_lost(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """One MOVE spec (A -> T) has an edge to a node NOT in this batch at
        all (a non-migrating home-resident, B) -- deliverability is decided
        by whether B is already present in T. Here it is NOT present (an
        undeliverable mixed case), so the edge must be dropped (recorded in
        dropped_cross_target) rather than silently skipped-and-lost the way
        the old move_entity_across_graphs' edges_skipped would have (visible
        only as a count, with no record of WHY).
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, EDGE_FIXTURE)
            return MagicMock(result_set=[])  # no MENTIONS in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()
        # presence-probe fallback for the non-migrating endpoint (B): absent
        # from T.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        # Only A is in this batch -- B (OTHER_NODE_UUID_FIXTURE) is a
        # non-migrating home-resident absent from T.
        specs = [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        target_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()

        assert result.edges_recreated == 0
        assert result.edges_skipped == 0
        assert len(result.dropped_cross_target) == 1
        dropped = result.dropped_cross_target[0]
        assert dropped['edge_uuid'] == EDGE_UUID_FIXTURE
        assert dropped['src_uuid'] == NODE_UUID_FIXTURE
        assert dropped['dst_uuid'] == OTHER_NODE_UUID_FIXTURE
        assert dropped['src_target'] == TARGET_GRAPH_FIXTURE
        assert dropped['dst_target'] is None

    @pytest.mark.asyncio
    async def test_null_fact_embedding_recreates_move_edge_without_embedding_property(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A null/absent fact_embedding on a MOVE-pass RELATES_TO edge is
        valid real data, not corruption (the live f0fc1aba-in-reify scenario
        that used to abort the WHOLE batch): the edge is still recreated in
        the target, omitting the fact_embedding property entirely (no vecf32
        literal) while every other property/param is preserved, edges_
        recreated still counts it, and the call does NOT raise.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, EDGE_FIXTURE)
            return MagicMock(result_set=[])  # no MENTIONS in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()

        async def _target_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                # edge-already-in-target idempotency probe: not yet present
                # -- a first-time apply.
                return MagicMock(result_set=[])
            # entity-presence probe for the non-migrating endpoint (B):
            # already present in target.
            return MagicMock(result_set=[[OTHER_NODE_UUID_FIXTURE]])

        target_mock.ro_query = AsyncMock(side_effect=_target_ro_query)
        target_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        # the edge's fact_embedding reads None (null/absent).
        fake_read_compact = AsyncMock(return_value=None)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        # Only A is in this batch -- B (OTHER_NODE_UUID_FIXTURE) is a
        # non-migrating home-resident already present in T.
        specs = [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        target_mock.query.assert_awaited_once()
        cypher = extract_cypher(target_mock.query.call_args)
        params = extract_params(target_mock.query.call_args)
        assert 'CREATE' in cypher
        assert 'RELATES_TO' in cypher
        assert 'fact_embedding' not in cypher
        assert 'vecf32' not in cypher
        written = written_edge_properties(cypher, params)
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert written['uuid'] == EDGE_UUID_FIXTURE
        assert written['group_id'] == TARGET_GRAPH_FIXTURE

        assert result.edges_recreated == 1
        assert result.edges_skipped == 0
        assert result.dropped_cross_target == []
        assert result.embedding_omitted == 1

    @pytest.mark.asyncio
    async def test_merge_fold_recreates_only_wrong_copys_unique_edge(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A MERGE spec (uuid present as a wrong-copy in source_graph=
        wrong_graph, home copy already in target_graph=home_graph): only the
        wrong-copy's edge that is UNIQUE to it (absent from the home copy)
        is folded into the home copy -- the edge already shared with home
        (SHARED_EDGE_FIXTURE) is left untouched, never recreated a
        second time (classify_unique_wrong_edges' dedup). No DETACH DELETE
        of the wrong copy happens in this phase -- that's delete_source_node
        (Phase C), run only after Phase B completes for the whole batch.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()

        # Cypher-discriminating: the wrong copy holds the two RELATES_TO
        # edges and NO incoming MENTIONS, so the task-4183 dropped-MENTIONS
        # census correctly reads zero here instead of being answered with
        # edge rows by a blanket return_value.
        async def _wrong_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE)
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        # home's CURRENT incident edge-uuid set: only the shared edge -- the
        # unique-wrong edge is NOT yet there.
        home_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[SHARED_EDGE_UUID_FIXTURE]])
        )
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        # only the unique wrong edge is recreated on home -- exactly one
        # mutating call, not two.
        assert home_mock.query.await_count == 1
        cypher = extract_cypher(home_mock.query.call_args)
        params = extract_params(home_mock.query.call_args)
        assert 'CREATE' in cypher
        assert EXPECTED_VECF32_LITERAL_FIXTURE in cypher
        written = written_edge_properties(cypher, params)
        assert written['uuid'] == UNIQUE_WRONG_EDGE_UUID_FIXTURE
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        assert written['fact'] == 'Alice is related to Carol.'
        # preserves the wrong-copy's OWN group_id -- MERGE has no
        # rewrite_group_id analogue (mirrors merge_foreign_duplicate).
        assert written['group_id'] == WRONG_GRAPH_FIXTURE

        fake_read_compact.assert_awaited_once()
        assert fake_read_compact.call_args.args[0].name == WRONG_GRAPH_FIXTURE
        assert UNIQUE_WRONG_EDGE_UUID_FIXTURE in fake_read_compact.call_args.kwargs.get('cypher', '')

        # no DETACH DELETE of the wrong copy in this phase.
        wrong_mock.query.assert_not_awaited()

        assert result.edges_recreated == 1
        assert result.edges_skipped == 0
        assert result.embedding_omitted == 0

    @pytest.mark.asyncio
    async def test_merge_fold_null_fact_embedding_recreates_edge_without_embedding_property(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A null/absent fact_embedding on the MERGE fold's unique-wrong-copy
        edge is valid real data, not corruption: it is still folded onto the
        home copy, omitting the fact_embedding property entirely (no vecf32
        literal), counted in edges_recreated, and the call does NOT raise.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()

        # Cypher-discriminating for the same reason as the test above: no
        # incoming MENTIONS on the wrong copy, so the task-4183 census reads
        # zero rather than mis-parsing the RELATES_TO rows.
        async def _wrong_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE)
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        # home's CURRENT incident edge-uuid set: only the shared edge -- the
        # unique-wrong edge is NOT yet there.
        home_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[SHARED_EDGE_UUID_FIXTURE]])
        )
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        # the unique wrong-copy edge's fact_embedding reads None (null/absent).
        fake_read_compact = AsyncMock(return_value=None)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        assert home_mock.query.await_count == 1
        cypher = extract_cypher(home_mock.query.call_args)
        params = extract_params(home_mock.query.call_args)
        assert 'CREATE' in cypher
        assert 'fact_embedding' not in cypher
        assert 'vecf32' not in cypher
        written = written_edge_properties(cypher, params)
        assert written['uuid'] == UNIQUE_WRONG_EDGE_UUID_FIXTURE
        assert params.get('src_uuid') == NODE_UUID_FIXTURE
        assert params.get('dst_uuid') == OTHER_NODE_UUID_FIXTURE
        # preserves the wrong-copy's OWN group_id -- MERGE has no
        # rewrite_group_id analogue (mirrors merge_foreign_duplicate).
        assert written['group_id'] == WRONG_GRAPH_FIXTURE

        # no DETACH DELETE of the wrong copy in this phase.
        wrong_mock.query.assert_not_awaited()

        assert result.edges_recreated == 1
        assert result.edges_skipped == 0
        assert result.embedding_omitted == 1

    @pytest.mark.asyncio
    async def test_merge_fold_censuses_dropped_mentions_on_wrong_copy(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A MERGE spec whose wrong copy carries incoming Episodic MENTIONS
        links: the fold recreates RELATES_TO only, so Phase C's DETACH DELETE
        of the wrong copy will destroy those links. They must be CENSUSED --
        counted and uuid-listed on the result -- rather than silently lost
        (task 4183, operator ruling 2026-08-12: visibility only, no
        MENTIONS-recreation pass and no behaviour change to the fold).

        The count counts LINKS; the uuid list holds the DISTINCT mentioning
        Episodic uuids in first-seen order, so two links from two different
        episodes read as 2 / two uuids.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()

        async def _wrong_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE)
            if 'MENTIONS' in cypher:
                # TWO incoming links, from two DISTINCT episodes.
                return MagicMock(result_set=[
                    [MENTION_UUID_FIXTURE, EPISODE_UUID_FIXTURE],
                    ['mention-ffff-6666', 'episode-gggg-7777'],
                ])
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        # home's CURRENT incident edge-uuid set: only the shared edge.
        home_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[SHARED_EDGE_UUID_FIXTURE]])
        )
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        assert result.merge_mentions_dropped == 2
        # an EXACT ordered list, not a set -- the first-seen ordering contract
        # is what keeps two runs over identical data diffable.
        assert result.merge_mentions_dropped_uuids == [
            EPISODE_UUID_FIXTURE, 'episode-gggg-7777',
        ]

        # The census is READ-ONLY: nothing is mutated on the wrong copy in
        # this phase (no DETACH DELETE -- that is Phase C's job) ...
        wrong_mock.query.assert_not_awaited()
        # ... and NO MENTIONS CREATE is issued anywhere: the fold stays
        # RELATES_TO-only, so the sole home mutation is the unique wrong edge.
        assert home_mock.query.await_count == 1
        assert not [
            call for call in home_mock.query.call_args_list
            if 'MENTIONS' in extract_cypher(call)
        ]

        # the pre-existing fold tallies are unchanged by the census.
        assert result.edges_recreated == 1
        assert result.edges_skipped == 0
        assert result.mentions_recreated == 0
        assert result.mentions_skipped == 0
        assert result.blocked == []
        assert result.dropped_cross_target == []

    @pytest.mark.asyncio
    async def test_merge_fold_with_no_wrong_copy_mentions_reports_zero(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A MERGE spec whose wrong copy carries NO incoming MENTIONS: the
        census reports a clean zero -- 0 and an empty list, never an omitted
        key -- while the edge fold still recreates the unique wrong edge.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()

        async def _wrong_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE)
            if 'MENTIONS' in cypher:
                return MagicMock(result_set=[])
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        home_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[SHARED_EDGE_UUID_FIXTURE]])
        )
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        assert result.merge_mentions_dropped == 0
        assert result.merge_mentions_dropped_uuids == []
        assert result.edges_recreated == 1

    @pytest.mark.asyncio
    async def test_merge_fold_census_dedupes_episodes_across_the_whole_batch(
        self, mock_config, make_backend, make_graph_mock, monkeypatch, caplog,
    ):
        """TWO MERGE specs, with ONE episode mentioning BOTH wrong copies:
        the census's load-bearing contract is that the count counts LINKS
        while the uuid list holds episodes deduped across the WHOLE batch in
        first-seen order -- so 4 links from 3 distinct episodes must read as
        4 / a 3-element list, i.e. merge_mentions_dropped >
        len(merge_mentions_dropped_uuids). A dedup that reset per spec (or a
        swap to a bare set) is exactly what this pins.

        Also pins the per-spec logger.warning, which the SubgraphEdgeResult
        docstring names as the SOLE carrier of the entity<->episode
        association the flat uuid list cannot express: exactly one warning
        per spec, each naming only its OWN spec's entity and episodes.
        """
        backend = make_backend(mock_config)

        second_node_uuid = 'node-merge-second-2222'
        shared_episode = 'episode-mentions-both-1111'
        first_only_episode = 'episode-first-only-2222'
        second_only_episode = 'episode-second-only-3333'

        wrong_mock = make_graph_mock()

        async def _wrong_ro_query(cypher, params=None):
            params = params or {}
            # No RELATES_TO edges to fold in this scenario -- the census is
            # what is under test, and an empty edge set keeps the fold from
            # issuing any CREATE that could mask a census-side mutation.
            if 'RELATES_TO' in cypher:
                return MagicMock(result_set=[])
            if 'MENTIONS' in cypher:
                # TWO links per spec. The shared episode mentions BOTH wrong
                # copies, so it is seen first under spec one and must NOT be
                # appended a second time under spec two.
                if params['uuid'] == NODE_UUID_FIXTURE:
                    return MagicMock(result_set=[
                        ['mention-first-a', shared_episode],
                        ['mention-first-b', first_only_episode],
                    ])
                return MagicMock(result_set=[
                    ['mention-second-a', shared_episode],
                    ['mention-second-b', second_only_episode],
                ])
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        home_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [
            _merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE),
            _merge_spec(second_node_uuid, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE),
        ]

        with caplog.at_level(
            logging.WARNING, logger='fused_memory.maintenance.cross_graph_move',
        ):
            result = await recreate_subgraph_relationships(backend, specs)

        # 4 LINKS censused ...
        assert result.merge_mentions_dropped == 4
        # ... from 3 DISTINCT episodes, first-seen order, deduped across the
        # batch (an exact list -- the shared episode appears exactly once,
        # under the spec that saw it first).
        assert result.merge_mentions_dropped_uuids == [
            shared_episode, first_only_episode, second_only_episode,
        ]
        # The documented count >= len(uuids) relation, exercised strictly.
        assert result.merge_mentions_dropped > len(result.merge_mentions_dropped_uuids)

        # Still read-only across a multi-spec batch: no mutation anywhere.
        wrong_mock.query.assert_not_awaited()
        home_mock.query.assert_not_awaited()

        # EXACTLY one census warning per spec, each scoped to its own spec.
        census_warnings = [
            record.getMessage() for record in caplog.records
            if 'MERGE fold' in record.getMessage()
        ]
        assert len(census_warnings) == 2

        first_warning, second_warning = census_warnings
        assert NODE_UUID_FIXTURE in first_warning
        assert shared_episode in first_warning
        assert first_only_episode in first_warning
        assert second_only_episode not in first_warning

        assert second_node_uuid in second_warning
        assert shared_episode in second_warning
        assert second_only_episode in second_warning
        assert first_only_episode not in second_warning

    @pytest.mark.asyncio
    async def test_merge_fold_census_tolerates_a_null_episode_uuid(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A damaged graph can return a NULL ep.uuid (FalkorDB yields null for
        a missing property, and these maintenance scripts exist to repair
        exactly such graphs). The census must degrade it to a visible
        placeholder, NOT raise: it runs outside any per-item try/except, so a
        formatting TypeError from a read-only, informational census would
        abort the whole Phase-B batch MID-MUTATION and block every spec's
        Phase C.
        """
        backend = make_backend(mock_config)

        wrong_mock = make_graph_mock()

        async def _wrong_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, SHARED_EDGE_FIXTURE, UNIQUE_WRONG_EDGE_FIXTURE)
            if 'MENTIONS' in cypher:
                return MagicMock(result_set=[
                    [MENTION_UUID_FIXTURE, EPISODE_UUID_FIXTURE],
                    ['mention-null-ep', None],
                ])
            return MagicMock(result_set=[])

        wrong_mock.ro_query = AsyncMock(side_effect=_wrong_ro_query)

        home_mock = make_graph_mock()
        home_mock.ro_query = AsyncMock(
            return_value=MagicMock(result_set=[[SHARED_EDGE_UUID_FIXTURE]])
        )
        home_mock.query = AsyncMock(return_value=MagicMock(relationships_created=1))

        backend._driver._get_graph = _route_graphs({
            WRONG_GRAPH_FIXTURE: wrong_mock,
            HOME_GRAPH_FIXTURE: home_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_merge_spec(NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        # Both links counted -- a null uuid loses the episode's identity, not
        # the fact that a link is at risk.
        assert result.merge_mentions_dropped == 2
        assert result.merge_mentions_dropped_uuids == [EPISODE_UUID_FIXTURE, '<unknown>']
        # ... and the fold itself completed: the census did NOT abort Phase B.
        assert result.edges_recreated == 1
        assert result.blocked == []

    @pytest.mark.asyncio
    async def test_edge_already_present_in_target_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Re-running Phase B after a prior run already recreated an edge in
        T must NOT duplicate it: FalkorDB enforces no uniqueness constraint
        on a relationship's uuid (see _relates_to_edge_already_in_target's
        docstring), so this presence probe is what makes a re-run converge
        instead of double-creating the edge. No CREATE is issued and the raw
        --compact embedding transport is never even read for this edge, and
        the skip is a genuine no-op -- NOT counted as a loss in either
        edges_recreated or edges_skipped (task 2415 step-19/20)."""
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                return answer_edge_read(cypher, EDGE_FIXTURE)
            return MagicMock(result_set=[])  # no MENTIONS in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()
        # The presence probe (_relates_to_edge_already_in_target) reports the
        # edge is ALREADY there -- a re-run after a prior completed/partial
        # Phase B.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[[EDGE_UUID_FIXTURE]]))

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [
            _move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
            _move_spec(OTHER_NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
        ]

        result = await recreate_subgraph_relationships(backend, specs)

        # no CREATE issued for the edge -- it's already there.
        target_mock.query.assert_not_awaited()
        # the embedding is never read for a skipped edge either.
        fake_read_compact.assert_not_awaited()

        # a genuine idempotent no-op is NOT a loss: neither counter moves.
        assert result.edges_recreated == 0
        assert result.edges_skipped == 0
        assert result.dropped_cross_target == []
        assert result.dropped_cross_target == []

    @pytest.mark.asyncio
    async def test_mention_already_present_in_target_is_idempotent_noop(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """Re-running Phase B after a prior run already recreated a MENTIONS
        link in T must NOT duplicate it: FalkorDB enforces no uniqueness
        constraint on a MENTIONS relationship's uuid either -- the exact same
        hazard already guarded for RELATES_TO by
        _relates_to_edge_already_in_target. Without a matching presence
        guard, a crash between Phase-B's MENTIONS-create and Phase-C's
        DETACH DELETE would let an --apply re-run re-read the still-present
        source node's MENTIONS and re-CREATE it, duplicating the link. No
        CREATE is issued and the skip is a genuine no-op -- NOT counted as a
        loss in either mentions_recreated or mentions_skipped (task 2415
        step-25/26)."""
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'MENTIONS' in cypher:
                return MagicMock(result_set=[MENTION_ROW_FIXTURE])
            return MagicMock(result_set=[])  # no RELATES_TO in this scenario -- keep the edge path inert

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()

        async def _target_ro_query(cypher, params=None):
            if 'MENTIONS' in cypher:
                # The new MENTIONS presence probe reports the link is
                # ALREADY there -- a re-run after a prior completed/partial
                # Phase B.
                return MagicMock(result_set=[[MENTION_UUID_FIXTURE]])
            return MagicMock(result_set=[])  # every other probe: not present

        target_mock.ro_query = AsyncMock(side_effect=_target_ro_query)

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        # no CREATE issued for the mention -- it's already there. There are
        # no edges in this scenario (RELATES_TO kept inert), so target.query
        # is never awaited at all.
        target_mock.query.assert_not_awaited()

        # a genuine idempotent no-op is NOT a loss: neither counter moves --
        # exactly like the RELATES_TO already-present skip above.
        assert result.mentions_recreated == 0
        assert result.mentions_skipped == 0
        assert result.edges_recreated == 0
        assert result.edges_skipped == 0
        assert result.dropped_cross_target == []

    @pytest.mark.asyncio
    async def test_move_edge_create_failure_is_isolated_not_batch_aborting(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A single bad edge's CREATE (e.g. a transient FalkorDB error) in
        the MOVE-edge pass must cost only that ONE edge, not the whole
        batch: recreate_subgraph_relationships must RETURN (not raise),
        still recreate every OTHER, independent edge normally, and record
        the failing edge on result.blocked (kind='edge', its own uuid, a
        reason naming the error, and its incident node uuid(s) -- so a
        caller can withhold Phase C source-deletion for those nodes, per
        this module's create-before-delete invariant). This generalizes the
        live f0fc1aba-style failure from a null-embedding read (now
        tolerated, see TestEmbeddingSetClause / the null-fact_embedding
        tests above) to ANY per-edge CREATE failure -- the old whole-batch
        abort (task 2415) is now reserved for systemic/gather failures only
        (see test_gather_read_failure_still_propagates_with_partial_result
        below).
        """
        backend = make_backend(mock_config)

        # A second, fully INDEPENDENT MOVE spec/edge -- not a co-moving
        # shared edge -- so the first edge's failure is unrelated to the
        # second edge's success.
        second_uuid = 'node-cccc-6666'
        second_edge_uuid = 'edge-ffff-8888'
        second_edge_other_uuid = 'node-dddd-7777'
        second_edge = EdgeFixture(
            src_uuid=second_uuid,
            dst_uuid=second_edge_other_uuid,
            properties={
                'uuid': second_edge_uuid,
                'name': 'is_related_to',
                'fact': 'Carol is related to Dave.',
                'valid_at': '2026-01-01T00:00:00+00:00',
                'invalid_at': None,
                'created_at': '2026-01-01T00:00:00+00:00',
                'group_id': SOURCE_GRAPH_FIXTURE,
                'episodes': ['episode-uuid-2'],
            },
        )

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            params = params or {}
            if 'RELATES_TO' in cypher:
                if params.get('uuid') == NODE_UUID_FIXTURE:
                    return answer_edge_read(cypher, EDGE_FIXTURE)
                if params.get('uuid') == second_uuid:
                    return answer_edge_read(cypher, second_edge)
            return MagicMock(result_set=[])  # no MENTIONS in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()

        async def _target_ro_query(cypher, params=None):
            if 'RELATES_TO' in cypher:
                # edge-already-in-target idempotency probes: neither edge is
                # yet present -- a first-time apply for both.
                return MagicMock(result_set=[])
            # entity-presence probes for both edges' non-migrating endpoints
            # (OTHER_NODE_UUID_FIXTURE, second_edge_other_uuid): both already
            # present in target.
            return MagicMock(result_set=[['present']])

        target_mock.ro_query = AsyncMock(side_effect=_target_ro_query)

        async def _target_query(cypher, params=None):
            params = params or {}
            if 'RELATES_TO' in cypher and (
                written_edge_properties(cypher, params).get('uuid') == EDGE_UUID_FIXTURE
            ):
                raise RuntimeError('simulated transient FalkorDB error')
            return MagicMock(relationships_created=1)

        target_mock.query = AsyncMock(side_effect=_target_query)

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [
            _move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
            _move_spec(second_uuid, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
        ]

        result = await recreate_subgraph_relationships(backend, specs)

        # the good, independent edge still landed -- one bad item costs one
        # item, not the census.
        assert result.edges_recreated == 1
        assert result.edges_skipped == 0

        assert len(result.blocked) == 1
        blocked = result.blocked[0]
        assert blocked['kind'] == 'edge'
        assert blocked['uuid'] == EDGE_UUID_FIXTURE
        assert 'simulated transient FalkorDB error' in blocked['reason']
        # both incident (migrating-or-not) endpoints are carried, so a
        # caller can withhold Phase C deletion for whichever of them is
        # actually a migrating spec in this batch.
        assert set(blocked['node_uuids']) == {NODE_UUID_FIXTURE, OTHER_NODE_UUID_FIXTURE}
        # only a MENTIONS link involves an episode -- a blocked RELATES_TO
        # edge item must not carry an episode_uuid key at all.
        assert 'episode_uuid' not in blocked

    @pytest.mark.asyncio
    async def test_mentions_create_failure_is_isolated_not_batch_aborting(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """The same per-item isolation applies to the MENTIONS pass: a bad
        MENTIONS create is recorded on result.blocked (kind='mention', the
        mention's own uuid, a reason naming the error, and the incident
        entity's uuid) and the batch still returns normally instead of
        raising.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()

        async def _source_ro_query(cypher, params=None):
            if 'MENTIONS' in cypher:
                return MagicMock(result_set=[MENTION_ROW_FIXTURE])
            return MagicMock(result_set=[])  # no RELATES_TO in this scenario

        source_mock.ro_query = AsyncMock(side_effect=_source_ro_query)

        target_mock = make_graph_mock()
        # MENTIONS-already-in-target probe: not yet present -- a first-time
        # apply, so the CREATE (which then raises) is attempted.
        target_mock.ro_query = AsyncMock(return_value=MagicMock(result_set=[]))
        target_mock.query = AsyncMock(
            side_effect=RuntimeError('simulated transient FalkorDB mentions error'),
        )

        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)]

        result = await recreate_subgraph_relationships(backend, specs)

        assert result.mentions_recreated == 0
        assert result.mentions_skipped == 0

        assert len(result.blocked) == 1
        blocked = result.blocked[0]
        assert blocked['kind'] == 'mention'
        assert blocked['uuid'] == MENTION_UUID_FIXTURE
        assert 'simulated transient FalkorDB mentions error' in blocked['reason']
        assert blocked['node_uuids'] == [NODE_UUID_FIXTURE]
        # the source-resident Episodic node whose MENTIONS recreate raised --
        # a caller MUST withhold ITS Phase-C deletion too, not just the
        # entity's (see SubgraphEdgeResult.blocked's docstring).
        assert blocked['episode_uuid'] == EPISODE_UUID_FIXTURE

    @pytest.mark.asyncio
    async def test_gather_read_failure_still_propagates_with_partial_result(
        self, mock_config, make_backend, make_graph_mock, monkeypatch,
    ):
        """A per-spec gather ro_query (the edge/mentions READ that runs
        BEFORE any of the three per-item recreate loops) raising is a
        systemic/batch-level failure, not a single bad item -- it is
        deliberately left OUTSIDE the new per-item isolation and still
        propagates, carrying exc.partial_result (a SubgraphEdgeResult)
        exactly like the retained task-2415 mechanism, so a caller can
        still tell a total-outage batch apart from a batch with only a
        handful of per-item blocks.
        """
        backend = make_backend(mock_config)

        source_mock = make_graph_mock()
        source_mock.ro_query = AsyncMock(
            side_effect=RuntimeError('simulated gather read failure'),
        )

        target_mock = make_graph_mock()
        backend._driver._get_graph = _route_graphs({
            SOURCE_GRAPH_FIXTURE: source_mock,
            TARGET_GRAPH_FIXTURE: target_mock,
        })

        fake_read_compact = AsyncMock(return_value=COMPACT_VECTOR_REPLY_FIXTURE)
        monkeypatch.setattr(cross_graph_move, '_read_compact_vector', fake_read_compact)

        specs = [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)]

        with pytest.raises(RuntimeError, match='simulated gather read failure') as exc_info:
            await recreate_subgraph_relationships(backend, specs)

        partial = getattr(exc_info.value, 'partial_result', None)
        assert partial is not None
        assert isinstance(partial, SubgraphEdgeResult)
        # nothing was mutated -- the raise happened during the gather phase,
        # before any of the three per-item recreate loops ever started.
        assert partial.edges_recreated == 0
        assert partial.mentions_recreated == 0
        assert partial.blocked == []

        target_mock.query.assert_not_awaited()
        fake_read_compact.assert_not_awaited()


# ---------------------------------------------------------------------------
# Every public function's raw Cypher runs under the backend's named budgets.
# ---------------------------------------------------------------------------

_READ_S = 0.05
_WRITE_S = 0.08


class TestCrossGraphMoveIsBudgeted:
    """Over graphs that never answer, each public function's first call fails on its own named budget."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('call', 'op', 'budget'),
        [
            pytest.param(
                lambda g: move_entity_across_graphs(
                    g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
                ),
                'move_entity_across_graphs', _READ_S, id='move_entity_across_graphs',
            ),
            pytest.param(
                lambda g: create_moved_node(
                    g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
                ),
                'create_moved_node', _READ_S, id='create_moved_node',
            ),
            pytest.param(
                lambda g: create_moved_episode(
                    g, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
                ),
                'create_moved_episode', _READ_S, id='create_moved_episode',
            ),
            pytest.param(
                lambda g: delete_source_node(g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE),
                'delete_source_node', _WRITE_S, id='delete_source_node',
            ),
            pytest.param(
                lambda g: delete_source_episode(
                    g, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE,
                ),
                'delete_source_episode', _WRITE_S, id='delete_source_episode',
            ),
            pytest.param(
                lambda g: merge_foreign_duplicate(
                    g, NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE,
                ),
                'merge_foreign_duplicate', _READ_S, id='merge_foreign_duplicate',
            ),
            pytest.param(
                lambda g: recreate_subgraph_relationships(
                    g, [_move_spec(NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE)],
                ),
                'recreate_subgraph_relationships', _READ_S, id='recreate_subgraph_relationships',
            ),
        ],
    )
    async def test_a_hanging_graph_fails_on_the_functions_budget(
        self, mock_config, make_backend, make_graph_driver, call, op, budget,
    ):
        config = with_backend_budgets(mock_config, read_s=_READ_S, write_s=_WRITE_S)
        backend = make_backend(config, driver=make_graph_driver({
            SOURCE_GRAPH_FIXTURE: HangingRawGraph(),
            TARGET_GRAPH_FIXTURE: HangingRawGraph(),
        }))

        with pytest.raises(TimeoutError) as raised:
            await asyncio.wait_for(call(backend), timeout=5.0)

        assert str(raised.value) == f'Graphiti {op} timed out after {budget}s'


# ---------------------------------------------------------------------------
# task 9194: every public mutator holds the identity lock of each graph it touches
# ---------------------------------------------------------------------------

_HANG_GUARD_S = 5

_THREE_GRAPH_SPECS = [
    _move_spec('n1', 'g_a', 'g_b'),
    _merge_spec('n2', 'g_b', 'g_a'),
    _move_spec('n3', 'g_a', 'g_c'),
]

_PATH_SHAPED_GRAPH = '-home-leo-src-dark-factory'

_LOCKED_MUTATORS = [
    pytest.param(
        lambda g: create_moved_node(g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE),
        (SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE), id='create_moved_node',
    ),
    pytest.param(
        lambda g: move_entity_across_graphs(
            g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        ),
        (SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE), id='move_entity_across_graphs',
    ),
    pytest.param(
        lambda g: create_moved_episode(
            g, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE,
        ),
        (SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE), id='create_moved_episode',
    ),
    pytest.param(
        lambda g: merge_foreign_duplicate(g, NODE_UUID_FIXTURE, WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE),
        (WRONG_GRAPH_FIXTURE, HOME_GRAPH_FIXTURE), id='merge_foreign_duplicate',
    ),
    pytest.param(
        lambda g: delete_source_node(g, NODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE),
        (SOURCE_GRAPH_FIXTURE,), id='delete_source_node',
    ),
    pytest.param(
        lambda g: delete_source_episode(g, MOVED_EPISODE_UUID_FIXTURE, SOURCE_GRAPH_FIXTURE),
        (SOURCE_GRAPH_FIXTURE,), id='delete_source_episode',
    ),
    pytest.param(
        lambda g: recreate_subgraph_relationships(g, _THREE_GRAPH_SPECS),
        ('g_a', 'g_b', 'g_c'), id='recreate_subgraph_relationships',
    ),
]


def _untouched_graph() -> MagicMock:
    raw = MagicMock()
    raw.query = AsyncMock()
    raw.ro_query = AsyncMock()
    raw.execute_command = AsyncMock()
    return raw


def _backend_over(make_backend, config, graphs: dict):
    return make_backend(config, graph_access=FakeGraphAccess(graphs))


def _every_lock_test_graph() -> dict:
    names = (SOURCE_GRAPH_FIXTURE, TARGET_GRAPH_FIXTURE, 'g_a', 'g_b', 'g_c')
    return {name: _untouched_graph() for name in names}


_PATH_SHAPED_SOURCE_MUTATORS = [
    pytest.param(
        lambda g: create_moved_node(g, NODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH, 'dark_factory'),
        id='create_moved_node',
    ),
    pytest.param(
        lambda g: move_entity_across_graphs(g, NODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH, 'dark_factory'),
        id='move_entity_across_graphs',
    ),
    pytest.param(
        lambda g: create_moved_episode(
            g, MOVED_EPISODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH, 'dark_factory',
        ),
        id='create_moved_episode',
    ),
    pytest.param(
        lambda g: merge_foreign_duplicate(g, NODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH, 'dark_factory'),
        id='merge_foreign_duplicate',
    ),
    pytest.param(
        lambda g: recreate_subgraph_relationships(g, [
            _move_spec('n1', 'g_a', 'dark_factory'),
            _move_spec('n2', _PATH_SHAPED_GRAPH, 'dark_factory'),
        ]),
        id='recreate_subgraph_relationships',
    ),
]

_PATH_SHAPED_SOURCE_DELETES = [
    pytest.param(
        lambda g: delete_source_node(g, NODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH),
        id='delete_source_node',
    ),
    pytest.param(
        lambda g: delete_source_episode(g, MOVED_EPISODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH),
        id='delete_source_episode',
    ),
]


class TestEveryCrossGraphMutatorHoldsItsGraphsIdentityLocks:
    """C6 / row 14: each public mutator holds GraphitiBackend.identity_locks over
    every graph it touches, bounded by identity_lock.acquire_timeout_seconds.

    Runs on the virtual clock, so a bounded wait never expires under host load.
    """

    @virtual_clock_test
    @pytest.mark.parametrize(('call', 'touched'), _LOCKED_MUTATORS)
    async def test_a_busy_graph_refuses_before_any_graph_is_touched(
        self, mock_config, make_backend, call, touched,
    ):
        graphs = _every_lock_test_graph()
        backend = _backend_over(make_backend, mock_config, graphs)
        backend.config.identity_lock.acquire_timeout_seconds = 0.01
        last = sorted(touched)[-1]

        async with asyncio.timeout(_HANG_GUARD_S):
            async with identity_lock_held_by_another_task(backend, last):
                with pytest.raises(IdentityLockBusy) as exc_info:
                    await call(backend)

        assert exc_info.value.group_id == last
        for raw in graphs.values():
            raw.query.assert_not_awaited()
            raw.ro_query.assert_not_awaited()

    @virtual_clock_test
    @pytest.mark.parametrize(('call', 'touched'), _LOCKED_MUTATORS)
    async def test_re_entry_under_a_touched_graphs_hold_raises(
        self, mock_config, make_backend, call, touched,
    ):
        backend = _backend_over(make_backend, mock_config, _every_lock_test_graph())

        async with asyncio.timeout(_HANG_GUARD_S):
            async with backend.identity_lock(touched[0], timeout=None):
                with pytest.raises(IdentityLockReentry):
                    await call(backend)

    @virtual_clock_test
    async def test_two_spellings_of_one_graph_take_its_lock_once(self, mock_config, make_backend):
        held_during_reads: list[bool] = []

        async def empty_read(*_args):
            held_during_reads.append(backend.identity_lock_held('know_live'))
            return MagicMock(result_set=[])

        graphs = {'know-live': _untouched_graph(), 'know_live': _untouched_graph()}
        for raw in graphs.values():
            raw.ro_query = AsyncMock(side_effect=empty_read)
        backend = _backend_over(make_backend, mock_config, graphs)

        async with asyncio.timeout(_HANG_GUARD_S):
            with pytest.raises(NodeNotFoundError):
                await create_moved_node(backend, NODE_UUID_FIXTURE, 'know-live', 'know_live')

        assert held_during_reads and all(held_during_reads)

    @virtual_clock_test
    async def test_opposite_order_moves_serialize_without_interleaving(
        self, mock_config, make_backend,
    ):
        reaches: list[str] = []

        async def already_moved(cypher, *_params):
            task = asyncio.current_task()
            reaches.append(task.get_name() if task else '?')
            await asyncio.sleep(0)
            if 'n.summary' in cypher:
                return MagicMock(result_set=[])
            return MagicMock(result_set=[[NODE_UUID_FIXTURE, 'Alice', '2026-01-01T00:00:00+00:00']])

        graphs = {'g_a': _untouched_graph(), 'g_b': _untouched_graph()}
        for raw in graphs.values():
            raw.ro_query = AsyncMock(side_effect=already_moved)
        backend = _backend_over(make_backend, mock_config, graphs)
        backend.config.identity_lock.acquire_timeout_seconds = 30

        async with asyncio.timeout(_HANG_GUARD_S):
            async with identity_lock_held_by_another_task(backend, 'g_a'):
                p = asyncio.create_task(
                    create_moved_node(backend, NODE_UUID_FIXTURE, 'g_a', 'g_b'), name='P',
                )
                q = asyncio.create_task(
                    create_moved_node(backend, NODE_UUID_FIXTURE, 'g_b', 'g_a'), name='Q',
                )
                for _ in range(5):
                    await asyncio.sleep(0)
                assert reaches == []
                async with backend.identity_lock('g_b', timeout=0.01):
                    pass
            results = await asyncio.gather(p, q)

        assert all(isinstance(r, CreateResult) for r in results)
        assert reaches == ['P', 'P', 'Q', 'Q']

    @virtual_clock_test
    @pytest.mark.parametrize('call', _PATH_SHAPED_SOURCE_MUTATORS)
    async def test_a_path_shaped_graph_leaves_the_canonical_graphs_lock_in_force(
        self, mock_config, make_backend, call,
    ):
        graphs = {name: _untouched_graph() for name in (_PATH_SHAPED_GRAPH, 'dark_factory', 'g_a')}
        backend = _backend_over(make_backend, mock_config, graphs)
        backend.config.identity_lock.acquire_timeout_seconds = 0.01

        async with asyncio.timeout(_HANG_GUARD_S):
            async with identity_lock_held_by_another_task(backend, 'dark_factory'):
                with pytest.raises(IdentityLockBusy) as exc_info:
                    await call(backend)

        assert exc_info.value.group_id == 'dark_factory'
        for raw in graphs.values():
            raw.query.assert_not_awaited()
            raw.ro_query.assert_not_awaited()

    @virtual_clock_test
    async def test_a_move_out_of_a_path_shaped_graph_holds_its_canonical_target(
        self, mock_config, make_backend,
    ):
        held_during_reads: list[bool] = []

        async def already_moved(cypher, *_params):
            held_during_reads.append(backend.identity_lock_held('dark_factory'))
            if 'n.summary' in cypher:
                return MagicMock(result_set=[])
            return MagicMock(result_set=[[NODE_UUID_FIXTURE, 'Alice', '2026-01-01T00:00:00+00:00']])

        graphs = {_PATH_SHAPED_GRAPH: _untouched_graph(), 'dark_factory': _untouched_graph()}
        for raw in graphs.values():
            raw.ro_query = AsyncMock(side_effect=already_moved)
        backend = _backend_over(make_backend, mock_config, graphs)

        async with asyncio.timeout(_HANG_GUARD_S):
            result = await create_moved_node(
                backend, NODE_UUID_FIXTURE, _PATH_SHAPED_GRAPH, 'dark_factory',
            )

        assert isinstance(result, CreateResult)
        assert held_during_reads and all(held_during_reads)

    @virtual_clock_test
    @pytest.mark.parametrize('call', _PATH_SHAPED_SOURCE_DELETES)
    async def test_a_delete_from_a_path_shaped_graph_completes(
        self, mock_config, make_backend, call,
    ):
        source = _untouched_graph()
        backend = _backend_over(make_backend, mock_config, {_PATH_SHAPED_GRAPH: source})

        async with asyncio.timeout(_HANG_GUARD_S):
            await call(backend)

        source.query.assert_awaited_once()
        assert 'DETACH DELETE' in extract_cypher(source.query.call_args)
