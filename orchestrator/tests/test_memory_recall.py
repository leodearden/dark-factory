"""Pure tests for ``orchestrator.agents.memory_recall``.

The data layer parses one ``search`` reply once into a typed result, drops
cross-project facts from it, and renders what survives; the composition layer
turns one dispatch's tally of sections, notices and outcomes into the
``# Context`` block. Every test here drives those functions directly; the
end-to-end behaviour, through the public prompt builders, lives in
``test_briefing_project_scope.py``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
from datetime import date, timedelta
from pathlib import Path

import pytest
from _briefing_helpers import (
    AMENDMENT_BODY_FIXTURES,
    AMENDMENT_BULLET,
    SUPERSEDED_CHILD_FIXTURES,
    WORST_CASE_AMENDMENT_LIST_CHARS,
    _edge,
    _found_task,
    _grouped_block,
    _grouped_parent,
    _node,
    _result,
    _task_facts,
    amendment_list_chars,
    recorded_search_text,
)
from shared.elision import elision_marker
from shared.memory_supersession import SUPERSEDED_BY_METADATA_KEY

from orchestrator.agents.live_task_status import FactsUnavailable, parse_task_facts
from orchestrator.agents.memory_recall import (
    ENTITY_BLOCK_MAX_EDGES,
    ENTITY_EDGES_OMITTED_NOTICE,
    FOREIGN_PROJECT_TAG_KEYS,
    MEMORY_CONTEXT_CAVEAT,
    MEMORY_EMPTY_NOTICE,
    MEMORY_OUTAGE_NOTICE,
    FilteredResults,
    MemoryFailure,
    MemoryQueryOutcome,
    RecallTally,
    SearchReply,
    UnparsedReply,
    filter_foreign_project_results,
    parse_search_reply,
    render_context_block,
    render_entity_block,
    render_memory_results,
)

PROJECT = 'dark_factory'


def _filter(results: list) -> FilteredResults:
    return filter_foreign_project_results(results, PROJECT)


def _ids(kept: tuple) -> list:
    return [entry['id'] for entry in kept]


def _all_text(kept: tuple) -> str:
    """Everything the kept results carry, for asserting a body is gone at any depth."""
    return json.dumps(list(kept), ensure_ascii=False)


class TestMemoryFailure:
    def test_the_notices_can_render_exactly_three_reason_classes(self):
        assert {failure.value for failure in MemoryFailure} == {
            'timeout', 'transport', 'malformed',
        }


class TestParseSearchReply:
    """One ``json.loads`` per reply, into one of three genuinely different outcomes."""

    def test_a_results_list_is_a_search_reply(self):
        r1 = _result('1', 'First.')
        r2 = _result('2', 'Second.')

        reply = parse_search_reply(json.dumps({'results': [r1, r2]}))

        assert isinstance(reply, SearchReply)
        assert reply.results == (r1, r2)
        assert reply.failed_stores == ()

    def test_a_degraded_reply_names_its_failed_string_stores(self):
        reply = parse_search_reply(json.dumps({
            'results': [], 'degraded': True, 'failed_stores': ['graphiti', 3, ''],
        }))

        assert isinstance(reply, SearchReply)
        assert reply.failed_stores == ('graphiti',)

    @pytest.mark.parametrize('degraded', [None, False])
    def test_failed_stores_without_degraded_report_nothing(self, degraded):
        payload: dict = {'results': [], 'failed_stores': ['graphiti']}
        if degraded is not None:
            payload['degraded'] = degraded

        reply = parse_search_reply(json.dumps(payload))

        assert isinstance(reply, SearchReply)
        assert reply.failed_stores == ()

    def test_a_non_list_failed_stores_reports_nothing(self):
        reply = parse_search_reply(json.dumps({
            'results': [], 'degraded': True, 'failed_stores': 'graphiti',
        }))

        assert isinstance(reply, SearchReply)
        assert reply.failed_stores == ()

    def test_the_reported_stores_survive_a_filter_that_keeps_nothing(self):
        """A partial store outage is owed to the reader even when every
        result was foreign, so it is read from the reply, not the survivors."""
        reply = parse_search_reply(json.dumps({
            'results': [_result('1', 'Foreign.', metadata={'project_id': 'reify'})],
            'degraded': True,
            'failed_stores': ['mem0'],
        }))

        assert isinstance(reply, SearchReply)
        assert _filter(list(reply.results)).kept == ()
        assert reply.failed_stores == ('mem0',)

    @pytest.mark.parametrize(
        'text',
        [
            '[1, 2, 3]',
            json.dumps({'degraded': True}),
            json.dumps({'results': 'oops'}),
            json.dumps({'error': "Invalid project_id 'foo-bar'", 'error_type': 'ValidationError'}),
        ],
        ids=['json-array', 'no-results-key', 'non-list-results', 'server-rejection'],
    )
    def test_json_that_is_no_results_list_is_malformed(self, text):
        assert parse_search_reply(text) is MemoryFailure.MALFORMED

    @pytest.mark.parametrize(
        'text',
        [
            'not json at all',
            json.dumps({'results': [_result('1', 'Foreign fact.')]})
            + '\n'
            + json.dumps({'results': [_result('2', 'Own fact.')]}),
        ],
        ids=['plain-text', 'two-joined-text-blocks'],
    )
    def test_text_that_is_not_json_fails_open_unchanged(self, text):
        assert parse_search_reply(text) == UnparsedReply(text)

    def test_a_task_facts_field_is_parsed_into_the_reply(self):
        field = _task_facts(_found_task('dark_factory:3651'))

        reply = parse_search_reply(json.dumps({'results': [], 'task_facts': field}))

        assert isinstance(reply, SearchReply)
        assert reply.task_facts == parse_task_facts(field)

    def test_a_reply_from_a_server_without_task_facts_has_none(self):
        reply = parse_search_reply(json.dumps({'results': []}))

        assert isinstance(reply, SearchReply)
        assert reply.task_facts is None

    def test_an_unavailable_task_facts_field_is_facts_unavailable(self):
        reply = parse_search_reply(json.dumps({
            'results': [], 'task_facts': {'unavailable': 'no task store configured'},
        }))

        assert isinstance(reply, SearchReply)
        assert reply.task_facts == FactsUnavailable('no task store configured')


class TestFilterForeignProjectResults:
    """Unit coverage for the pure metadata-tag filter."""

    def test_foreign_tagged_result_is_dropped(self):
        filtered = _filter([
            _result('1', 'Foreign fact about reify.', metadata={'project_id': 'reify'}),
        ])

        assert filtered.kept == ()
        assert filtered.dropped == 1

    def test_own_project_tagged_result_is_kept(self):
        filtered = _filter([_result('1', 'Own project fact.', metadata={'project_id': PROJECT})])

        assert _ids(filtered.kept) == ['1']
        assert filtered.dropped == 0

    def test_untagged_result_is_kept_and_not_counted(self):
        filtered = _filter([_result('1', 'Untagged fact.', metadata={})])

        assert _ids(filtered.kept) == ['1']
        assert filtered.dropped == 0

    def test_all_foreign_keeps_nothing_and_counts_every_drop(self):
        filtered = _filter([
            _result('1', 'Foreign one.', metadata={'project_id': 'reify'}),
            _result('2', 'Foreign two.', metadata={'project_id': 'other_proj'}),
        ])

        assert filtered == FilteredResults(kept=(), dropped=2, nested_dropped=0)

    def test_kept_results_keep_their_original_order(self):
        filtered = _filter([
            _result('1', 'First own fact.', metadata={'project_id': PROJECT}),
            _result('2', 'Foreign fact.', metadata={'project_id': 'reify'}),
            _result('3', 'Second own fact.', metadata={}),
        ])

        assert _ids(filtered.kept) == ['1', '3']
        assert filtered.dropped == 1

    def test_nothing_dropped_keeps_every_entry_as_received(self):
        results = [_result('1', 'Own — café fact.', metadata={'project_id': PROJECT})]

        filtered = _filter(results)

        assert filtered == FilteredResults(kept=tuple(results), dropped=0, nested_dropped=0)

    def test_dropped_entry_is_logged_at_debug_with_id_key_and_value(self, caplog):
        """A false-positive drop must be diagnosable from an existing run's logs."""
        with caplog.at_level(logging.DEBUG):
            _filter([_result('42', 'Foreign fact.', metadata={'project_id': 'reify'})])

        debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
        assert any(
            '42' in r.getMessage() and 'project_id' in r.getMessage() and 'reify' in r.getMessage()
            for r in debug_records
        )

    def test_non_dict_entry_is_kept_without_raising(self):
        filtered = _filter(['stray', _result('1', 'Own fact.', metadata={'project_id': PROJECT})])

        assert 'stray' in filtered.kept
        assert filtered.dropped == 0

    def test_non_dict_metadata_is_kept_without_raising(self):
        entry_none_meta = _result('1', 'Fact with null metadata.')
        entry_none_meta['metadata'] = None
        entry_list_meta = _result('2', 'Fact with list metadata.')
        entry_list_meta['metadata'] = ['oops']

        filtered = _filter([entry_none_meta, entry_list_meta])

        assert _ids(filtered.kept) == ['1', '2']
        assert filtered.dropped == 0


class TestForeignTagKeysAndSpelling:
    """Tag extraction must recognise more than the bare ``project_id`` key,
    prefer ``src_project`` for CGL-eta rehomed entries, and canonicalise
    divergent spellings so ``dark-factory`` isn't mistaken for a foreign
    project.
    """

    def test_group_id_tag_is_dropped(self):
        filtered = _filter([_result('1', 'Fact.', metadata={'group_id': 'reify'})])

        assert (filtered.kept, filtered.dropped) == ((), 1)

    def test_project_tag_is_dropped(self):
        filtered = _filter([_result('1', 'Fact.', metadata={'project': 'reify'})])

        assert (filtered.kept, filtered.dropped) == ((), 1)

    def test_cgl_eta_rehome_production_case_is_dropped(self):
        """The one foreign-tag channel demonstrably present in production data.

        Task-2273 CGL-eta rehomed entries physically live in dst_project's
        Mem0 collection but reference src_project's task numbers — src_project
        is the authoritative origin.
        """
        filtered = _filter([_result(
            '1',
            "A park on 'crates/reify-compiler/src' blocks acquire of 'crates/reify-compiler'.",
            metadata={
                'kind': 'cgl_eta_cross_target_rehome',
                'src_project': 'reify',
                'dst_project': PROJECT,
                'src_entity': 'Task 2310',
            },
        )])

        assert 'crates/reify-compiler' not in _all_text(filtered.kept)
        assert filtered.dropped == 1

    def test_src_project_wins_over_same_entry_project_id(self):
        filtered = _filter([_result(
            '1', 'Fact.', metadata={'src_project': 'reify', 'project_id': PROJECT},
        )])

        assert (filtered.kept, filtered.dropped) == ((), 1)

    def test_dst_project_alone_is_never_consulted_and_is_kept(self):
        filtered = _filter([_result('1', 'Fact.', metadata={'dst_project': PROJECT})])

        assert (_ids(filtered.kept), filtered.dropped) == (['1'], 0)

    def test_first_present_key_precedence(self):
        filtered = _filter([_result(
            '1', 'Fact.', metadata={'project_id': PROJECT, 'group_id': 'reify'},
        )])

        assert (_ids(filtered.kept), filtered.dropped) == (['1'], 0)

    def test_canonicalisation_of_divergent_spellings(self):
        for spelling in ('dark-factory', 'Dark_Factory', '  dark_factory  '):
            filtered = _filter([_result('1', 'Fact.', metadata={'project_id': spelling})])

            assert _ids(filtered.kept) == ['1'], (
                f'spelling {spelling!r} should be treated as own-project'
            )
            assert filtered.dropped == 0

        filtered = _filter([_result('1', 'Fact.', metadata={'project_id': 'reify'})])
        assert (filtered.kept, filtered.dropped) == ((), 1)

    @pytest.mark.parametrize(('raw', 'own'), [
        ('Know-Live', False),
        ('know_live', False),
        ('dark--factory', False),
        ('Dark_Factory', True),
        ('  dark_factory  ', True),
        ('df', False),
        ('reify', False),
    ])
    def test_own_project_is_fused_memorys_project_id_rule(self, raw, own):
        filtered = filter_foreign_project_results(
            [_result('1', 'Fact.', metadata={'project_id': raw})], 'dark-factory',
        )

        assert _ids(filtered.kept) == (['1'] if own else [])

    def test_non_string_tag_is_treated_as_untagged(self):
        filtered = _filter([_result('1', 'Fact.', metadata={'project_id': 123})])

        assert (_ids(filtered.kept), filtered.dropped) == (['1'], 0)


class TestOriginTagKeyDriftGuard:
    """The two hand-copied tag tuples must stay identical, key for key.

    ``fused_memory.server.grouped_read.ORIGIN_PROJECT_TAG_KEYS`` is what
    STAMPS an origin tag onto a nested child; :data:`FOREIGN_PROJECT_TAG_KEYS`
    is what READS it back here. Neither side can import the other — the
    orchestrator declares no runtime dependency on fused-memory — so the
    coupling is by COPY.

    Drift is SILENT and one-directional: a key the reader expects that the
    stamper never writes (or a key dropped from the stamper) makes the nested
    safeguard stop firing on it, and a safeguard that never fires returns
    ``nested_dropped == 0`` — indistinguishable from "nothing foreign was
    found".

    The stamper is loaded BY PATH from this worktree, not through the normal
    import machinery, so the assertion compares THIS branch's stamper against
    THIS branch's reader. Resolving ``fused_memory`` by import name instead
    picks up whichever editable install the active virtualenv points at,
    which on a task worktree can be the MAIN checkout — making the guard's
    verdict a property of the environment rather than of the two constants.
    """

    def test_grouped_read_mirrors_the_reader_tag_keys(self):
        # Load the IN-TREE stamper by file location. parents[2] of
        # ``orchestrator/tests/<this file>`` is the worktree root, mirroring
        # ``tests/conftest.py``'s documented "local src takes precedence"
        # intent, which front-loads orchestrator/shared/escalation src but
        # deliberately not fused-memory/src. Kept inside the test body rather
        # than at module scope: grouped_read's absolute ``fused_memory.*``
        # imports drag in graphiti_core, and every xdist worker would pay that
        # cost merely to COLLECT the other tests in this file.
        fm_grouped_read = (
            Path(__file__).resolve().parents[2]
            / 'fused-memory'
            / 'src'
            / 'fused_memory'
            / 'server'
            / 'grouped_read.py'
        )
        if not fm_grouped_read.exists():
            pytest.skip(f'fused-memory sibling package not present at {fm_grouped_read}')

        spec = importlib.util.spec_from_file_location('_fm_grouped_read', fm_grouped_read)
        assert spec is not None and spec.loader is not None
        grouped_read = importlib.util.module_from_spec(spec)
        try:
            # ImportError ONLY. That covers the legitimate gap this guard is
            # allowed to skip on — fused-memory's own dependencies absent in an
            # orchestrator-only environment. It must NOT cover AttributeError
            # on the constant itself: a missing stamper key IS the drift this
            # test exists to catch, and skipping on it would rebuild the
            # original defect in a quieter form. The module is never inserted
            # into ``sys.modules``, so the rest of the session is unaffected.
            spec.loader.exec_module(grouped_read)
        except ImportError as exc:
            pytest.skip(f'fused-memory not importable in this environment: {exc}')

        # Provenance: pins that the tuple just read really is this worktree's.
        # Without it, an editable install rooted at the MAIN checkout silently
        # shadows the branch's source — the exact way this test first went red.
        # Bound to a local first: ``ModuleType.__file__`` is typed
        # ``str | None`` (a namespace/builtin module has none), so feeding it
        # straight to ``Path()`` is a type error even though
        # ``spec_from_file_location`` always populates it. Asserting rather
        # than defaulting keeps an unpopulated ``__file__`` a FAILURE of the
        # provenance check, never a silent pass.
        loaded_file = grouped_read.__file__
        assert loaded_file is not None, (
            'the loaded module has no __file__, so its provenance cannot be '
            'established and the branch-against-branch comparison below would '
            'be unverifiable.'
        )
        assert Path(loaded_file).resolve() == fm_grouped_read.resolve(), (
            'the stamper was loaded from outside this worktree, so the '
            'comparison below would not be branch-against-branch. '
            f'loaded={loaded_file!r} expected={str(fm_grouped_read)!r}'
        )

        assert grouped_read.ORIGIN_PROJECT_TAG_KEYS == FOREIGN_PROJECT_TAG_KEYS, (
            'grouped_read.ORIGIN_PROJECT_TAG_KEYS (the STAMPER) and '
            'memory_recall.FOREIGN_PROJECT_TAG_KEYS (the READER) are hand-copies '
            'of one another and have drifted. Tuple equality is asserted, not set '
            'equality, so PRECEDENCE order is pinned too: src_project must stay '
            'first, or a CGL-eta rehomed record whose co-present project_id '
            'names the local project would be certified as native. Add the new '
            f'key to BOTH sides. stamper={grouped_read.ORIGIN_PROJECT_TAG_KEYS!r} '
            f'reader={FOREIGN_PROJECT_TAG_KEYS!r}'
        )


class TestGroupedChildrenAreFiltered:
    """A foreign child nested under a NATIVE canonical must not survive (task 4008).

    ``group_search_results`` nests child data inside a KEPT parent entry and
    every child renders into the ``# Context`` block, so reading only the
    TOP-LEVEL tag would let a foreign amendment entry or pinned body through.

    SCOPE: ``src_project`` is the task-2273 CGL-eta rehome shape — a record
    physically in this project's collection naming a different ORIGIN
    project. That is the only reachable leak shape here, because the server
    already scopes every child read by ``project_id``.
    """

    def test_foreign_nested_children_are_dropped_from_a_kept_parent(self):
        filtered = _filter([_grouped_parent()])
        text = _all_text(filtered.kept)

        # (a) THE SUBSTANTIVE PIN: neither foreign body survives.
        assert 'FOREIGN AMENDMENT BODY' not in text
        assert 'FOREIGN SIGHTING BODY' not in text
        # (b) The correctly-tagged parent is NOT collateral damage.
        assert _ids(filtered.kept) == ['p1']
        # (c)+(d) A native child survives, and so does an untagged one: nested
        # entries inherit the top-level KEEP-UNTAGGED policy.
        grouped = filtered.kept[0]['grouped']
        assert [c['id'] for c in grouped['amendments']] == ['a2', 'a3']
        # (e) Exactly the foreign children are gone.
        assert grouped['matched_children'] == []
        # (f) Nested drops are COUNTED in their own counter, so they reach the
        # drop note as nested records rather than as vacated result slots.
        assert filtered.nested_dropped == 2
        assert filtered.dropped == 0

    def test_a_nested_only_drop_is_still_reported(self):
        """Every top-level entry is native or untagged; only a CHILD is foreign."""
        filtered = _filter([_result('u1', 'Untagged graphiti fact.'), _grouped_parent()])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 2)
        assert 'FOREIGN AMENDMENT BODY' not in _all_text(filtered.kept)
        assert 'FOREIGN SIGHTING BODY' not in _all_text(filtered.kept)
        assert _ids(filtered.kept) == ['u1', 'p1']

    def test_a_single_nested_drop_is_reported(self):
        """The minimal nested-only case: exactly ONE foreign child, nothing else."""
        filtered = _filter([_grouped_parent(grouped={
            'amendments': [
                {'id': 'a1', 'content': 'FOREIGN AMENDMENT BODY', 'created_at': None,
                 'kind': 'amendment', 'metadata': {'src_project': 'reify'}},
            ],
            'amendment_count': 1,
            'sighting_count': 0,
        })])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 1)
        assert filtered.kept[0]['grouped']['amendments'] == []

    def test_the_callers_entry_is_never_mutated(self):
        """The reply is parsed once and shared, so the filter must not edit it."""
        parent = _grouped_parent()

        filtered = _filter([parent])

        assert filtered.nested_dropped == 2
        assert [c['id'] for c in parent['grouped']['amendments']] == ['a1', 'a2', 'a3']
        assert len(parent['grouped']['matched_children']) == 1
        assert filtered.kept[0] is not parent
        assert filtered.kept[0]['grouped'] is not parent['grouped']

    def test_nested_children_canonicalise_divergent_spellings(self):
        """The descent must canonicalise, not compare raw strings.

        fused-memory explicitly permits divergent project-id spellings, so a
        raw compare would FALSE-POSITIVE DROP a native child tagged
        ``dark-factory`` — silent context loss, which is strictly worse than
        the leak the descent exists to close.
        """
        for spelling in ('dark-factory', 'Dark_Factory', '  dark_factory  '):
            filtered = _filter([_grouped_parent(grouped={
                'amendments': [
                    {'id': 'a1', 'content': 'NATIVE AMENDMENT BODY', 'created_at': None,
                     'kind': 'amendment', 'metadata': {'project_id': spelling}},
                ],
                'amendment_count': 1,
                'sighting_count': 0,
            })])

            assert (filtered.dropped, filtered.nested_dropped) == (0, 0), (
                f'nested spelling {spelling!r} must be treated as own-project'
            )
            assert [c['id'] for c in filtered.kept[0]['grouped']['amendments']] == ['a1']

    def test_a_foreign_nested_child_is_dropped_whatever_its_casing(self):
        """The same canonicalisation must not let a FOREIGN child through either."""
        filtered = _filter([_grouped_parent(grouped={
            'amendments': [
                {'id': 'a1', 'content': 'FOREIGN AMENDMENT BODY', 'created_at': None,
                 'kind': 'amendment', 'metadata': {'src_project': '  REIFY  '}},
            ],
            'amendment_count': 1,
            'sighting_count': 0,
        })])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 1)
        assert 'FOREIGN AMENDMENT BODY' not in _all_text(filtered.kept)

    def test_a_dropped_parent_is_counted_once_not_once_per_child(self):
        """A foreign parent takes its whole subtree with it — for exactly 1 drop.

        ``dropped`` renders into the operator-visible drop note, so descending
        into a dropped parent would show a human a wrong number.
        """
        entry = _result('f1', 'FOREIGN CANONICAL.', metadata={'src_project': 'reify'},
                        source_store='mem0')
        entry['grouped'] = {
            'amendments': [
                {'id': 'a1', 'content': 'FOREIGN CHILD ONE', 'kind': 'amendment',
                 'metadata': {'src_project': 'reify'}},
                {'id': 'a2', 'content': 'FOREIGN CHILD TWO', 'kind': 'amendment',
                 'metadata': {'src_project': 'reify'}},
            ],
            'matched_children': [
                {'id': 's1', 'content': 'FOREIGN CHILD THREE', 'kind': 'sighting',
                 'matched': True, 'metadata': {'src_project': 'reify'}},
            ],
            'amendment_count': 2,
            'sighting_count': 1,
        }

        filtered = _filter([entry, _result('n1', 'Native fact.')])

        assert filtered.dropped == 1
        assert filtered.nested_dropped == 0
        assert _ids(filtered.kept) == ['n1']
        text = _all_text(filtered.kept)
        for body in ('FOREIGN CANONICAL.', 'FOREIGN CHILD ONE',
                     'FOREIGN CHILD TWO', 'FOREIGN CHILD THREE'):
            assert body not in text, f'{body!r} must go with its parent'


class TestGroupedDescentIsSurgicalAndFailsOpen:
    """The descent rewrites the child LISTS and nothing else, and never raises.

    Surgical: the server's ``grouped`` block carries EXACT counts; recomputing
    them after a drop would fabricate a number the store never returned.

    Fails open: a shape surprise must never blank the ``# Context`` block.
    """

    def test_the_server_counts_are_never_rewritten(self):
        filtered = _filter([_grouped_parent()])

        grouped = filtered.kept[0]['grouped']
        assert filtered.nested_dropped == 2
        assert len(grouped['amendments']) == 2, 'PRECONDITION: the list really did shrink'
        assert grouped['amendment_count'] == 3
        assert grouped['sighting_count'] == 1

    def test_sibling_grouped_keys_survive_verbatim(self):
        block = _grouped_block()
        block['truncated'] = True
        block['children_unavailable'] = True
        block['error_type'] = 'TimeoutError'

        filtered = _filter([_grouped_parent(grouped=block)])

        grouped = filtered.kept[0]['grouped']
        assert filtered.nested_dropped == 2
        assert grouped['truncated'] is True
        assert grouped['children_unavailable'] is True
        assert grouped['error_type'] == 'TimeoutError'

    def test_the_parents_own_fields_are_untouched(self):
        filtered = _filter([_grouped_parent()])

        parent = filtered.kept[0]
        assert parent['id'] == 'p1'
        assert parent['content'] == 'Native canonical.'
        assert parent['metadata'] == {'project_id': PROJECT}
        assert parent['relevance_score'] == 0.9

    def test_an_entry_with_no_grouped_key_is_a_no_op(self):
        entry = _result('n1', 'Native fact.', metadata={'project_id': PROJECT})

        filtered = _filter([entry])

        assert filtered == FilteredResults(kept=(entry,), dropped=0, nested_dropped=0)

    def test_a_non_dict_grouped_value_fails_open(self, caplog):
        entry = _result('p1', 'Native canonical.', metadata={'project_id': PROJECT})
        entry['grouped'] = 'not a dict at all'

        with caplog.at_level(logging.WARNING):
            filtered = _filter([entry])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 0)
        assert _ids(filtered.kept) == ['p1']
        assert filtered.kept[0]['grouped'] == 'not a dict at all'
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_a_non_list_child_collection_fails_open(self, caplog):
        entry = _result('p1', 'Native canonical.', metadata={'project_id': PROJECT})
        entry['grouped'] = {'amendments': 'not a list', 'amendment_count': 1}

        with caplog.at_level(logging.WARNING):
            filtered = _filter([entry])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 0)
        assert filtered.kept[0]['grouped']['amendments'] == 'not a list', (
            'A child collection of the wrong type is left EXACTLY as received'
        )
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_a_non_dict_nested_entry_is_kept_not_dropped(self):
        entry = _result('p1', 'Native canonical.', metadata={'project_id': PROJECT})
        entry['grouped'] = {
            'amendments': [
                None,
                'a bare string',
                {'id': 'a1', 'content': 'FOREIGN AMENDMENT BODY', 'kind': 'amendment',
                 'metadata': {'src_project': 'reify'}},
                {'id': 'a2', 'content': 'NATIVE AMENDMENT BODY', 'kind': 'amendment'},
            ],
            'amendment_count': 4,
        }

        filtered = _filter([entry])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 1)
        amendments = filtered.kept[0]['grouped']['amendments']
        assert amendments[:2] == [None, 'a bare string']
        assert [a['id'] for a in amendments[2:]] == ['a2']

    def test_a_non_dict_nested_metadata_is_kept(self):
        entry = _result('p1', 'Native canonical.', metadata={'project_id': PROJECT})
        entry['grouped'] = {
            'amendments': [
                {'id': 'a1', 'content': 'ODDLY SHAPED BODY', 'kind': 'amendment',
                 'metadata': 'not a dict'},
            ],
            'amendment_count': 1,
        }

        filtered = _filter([entry])

        assert (filtered.dropped, filtered.nested_dropped) == (0, 0)
        assert [a['id'] for a in filtered.kept[0]['grouped']['amendments']] == ['a1']


class TestRenderMemoryResults:
    def test_a_result_renders_as_a_tagged_bullet(self):
        entry = _result('1', 'Never run git stash.', source_store='mem0')
        entry['category'] = 'preferences_and_norms'
        entry['created_at'] = '2026-08-15T22:22:49+00:00'

        assert render_memory_results((entry,)) == (
            '- [preferences_and_norms · 2026-08-15 · mem0] Never run git stash.'
        )

    def test_grouped_children_render_indented_under_their_parents_store(self):
        assert render_memory_results((_grouped_parent(),)).splitlines() == [
            '- [uncategorized · undated · mem0] Native canonical.',
            '  - [amendment · undated · mem0] FOREIGN AMENDMENT BODY',
            '  - [amendment · undated · mem0] NATIVE AMENDMENT BODY',
            '  - [amendment · undated · mem0] UNTAGGED AMENDMENT BODY',
            '  - [sighting · undated · mem0] FOREIGN SIGHTING BODY',
        ]

    def test_entries_with_nothing_to_read_render_nothing(self):
        silent = _result('1', '   ', source_store='mem0')

        assert render_memory_results(()) == ''
        assert render_memory_results(('stray', silent)) == ''


_NEW_ID = '0f6c2a4e-8b1d-4c3e-9a7f-5d2e1b0c9a8f'


def _dated(entry: dict) -> dict:
    entry['category'] = 'preferences_and_norms'
    entry['created_at'] = '2026-08-15T22:22:49+00:00'
    return entry


class TestSupersededRender:
    """A superseded entry is tagged in place: never dropped, never reordered."""

    def test_a_superseded_result_names_what_superseded_it(self):
        entry = _dated(_result(
            '1', 'Old text.', metadata={SUPERSEDED_BY_METADATA_KEY: _NEW_ID}, source_store='mem0',
        ))

        assert render_memory_results((entry,)) == (
            f'- [superseded by {_NEW_ID} · preferences_and_norms · 2026-08-15 · mem0] Old text.'
        )

    def test_a_superseded_result_keeps_its_place_beside_the_current_one(self):
        superseded = _dated(_result(
            '1', 'Old text.', metadata={SUPERSEDED_BY_METADATA_KEY: _NEW_ID}, source_store='mem0',
        ))
        current = _dated(_result(_NEW_ID, 'New text.', source_store='mem0'))

        lines = render_memory_results((superseded, current)).splitlines()

        assert [line.rsplit('] ', 1)[1] for line in lines] == ['Old text.', 'New text.']
        assert 'superseded by' in lines[0]
        assert 'superseded by' not in lines[1]

    def test_superseded_grouped_children_are_tagged_in_their_nested_bullets(self):
        """Read from a reply the real ``search`` tool produced; see that fixture's PROVENANCE.md."""
        reply = parse_search_reply(
            recorded_search_text('superseded-children', fixtures=SUPERSEDED_CHILD_FIXTURES),
        )
        assert isinstance(reply, SearchReply), reply

        lines = render_memory_results(reply.results).splitlines()

        assert len(lines) == 3, lines
        parent, amendment, sighting = lines
        assert parent.startswith('- [') and 'superseded by' not in parent, lines
        assert amendment.startswith(f'  - [superseded by {_NEW_ID} · amendment · '), lines
        assert sighting.startswith(f'  - [superseded by {_NEW_ID} · sighting · '), lines

    @pytest.mark.parametrize('mark', ['', 123], ids=['empty', 'not-a-str'])
    def test_an_unreadable_mark_renders_the_plain_tag(self, mark):
        entry = _dated(_result(
            '1', 'Old text.', metadata={SUPERSEDED_BY_METADATA_KEY: mark}, source_store='mem0',
        ))

        assert render_memory_results((entry,)) == (
            '- [preferences_and_norms · 2026-08-15 · mem0] Old text.'
        )


def _recorded_results(name: str) -> tuple:
    reply = parse_search_reply(recorded_search_text(name))
    assert isinstance(reply, SearchReply), reply
    return reply.results


def _grouped_parent_of(results: tuple) -> dict:
    return next(entry for entry in results if 'grouped' in entry)


def _amendment(parent: dict, *, contested: bool) -> dict:
    return next(
        child for child in parent['grouped']['amendments']
        if (child.get('contested') is True) is contested
    )


def _top_level(results: tuple, entry_id: str) -> dict:
    return next(entry for entry in results if entry['id'] == entry_id)


_CONTESTING_BULLET = '  - [contests its parent · '


def _line_index(lines: list[str], predicate) -> int:
    index = next((index for index, line in enumerate(lines) if predicate(line)), None)
    assert index is not None, lines
    return index


_COUNTED_CUT = re.compile(r'…\[\+\d+ chars elided\]$')

#: Where the digest that grouped reads carried before task 7518 cut every amendment.
_PRE_7518_DIGEST_CHARS = 240


def _amendment_body_parent() -> dict:
    reply = parse_search_reply(
        recorded_search_text('ten-amendments-over-the-cap', fixtures=AMENDMENT_BODY_FIXTURES),
    )
    assert isinstance(reply, SearchReply), reply
    [parent] = reply.results
    return parent


class TestAmendmentBodyRender:
    """A parent's amendments render as their text up to the cap, and their bullets are bounded.

    The input is a reply recorded from the real fused-memory ``search`` tool
    (``fixtures/grouped_search_amendment_bodies/PROVENANCE.md``): one parent
    with the ten amendments a grouped document lists at most, each longer than
    the amendment text cap.
    """

    def test_each_amendment_shows_its_late_detail_and_a_counted_cut(self):
        lines = render_memory_results((_amendment_body_parent(),)).splitlines()

        bullets = [line for line in lines if line.startswith(AMENDMENT_BULLET)]
        assert len(bullets) == 10, lines
        for index, bullet in enumerate(bullets):
            text = bullet.split('] ', 1)[1]
            assert text.index(f'DETAIL-{index:02d}') > _PRE_7518_DIGEST_CHARS, text
            assert _COUNTED_CUT.search(text), text[-60:]

    def test_a_full_amendment_list_renders_within_its_ceiling(self):
        parent = _amendment_body_parent()
        amendments = parent['grouped']['amendments']

        listed = amendment_list_chars(render_memory_results((parent,)))

        assert len(amendments) == 10
        assert listed >= sum(len(child['content']) for child in amendments)
        assert listed <= WORST_CASE_AMENDMENT_LIST_CHARS, listed


class TestThePre7518DigestFallback:
    """A pre-7518 fused-memory sends an amendment's text as ``digest``, not ``content``.

    ``memory_recall._entry_text`` reads it so a briefing still renders while
    fused-memory and the orchestrator fleet are redeployed at different times.
    Ticket tkt_0RWT7YKEWFG8K4RCHPT6ZAQTGK deletes the fallback and this class
    once both run past task 7518.
    """

    def test_an_amendment_carrying_only_a_digest_renders_it(self):
        parent = _grouped_parent(grouped={
            'amendments': [
                {'id': 'a1', 'digest': 'PRE-7518 DIGEST BODY', 'created_at': None,
                 'kind': 'amendment', 'metadata': {'project_id': 'dark_factory'}},
            ],
            'amendment_count': 1,
        })

        rendered = render_memory_results((parent,))

        assert '  - [amendment · undated · mem0] PRE-7518 DIGEST BODY' in rendered, rendered


class TestContestingChildRender:
    """A child that contests its parent renders in full, first, and once.

    Every input is a reply recorded from the real fused-memory ``search``
    tool (``fixtures/grouped_search_contesting_child/PROVENANCE.md``), so the
    render is tested against the shape the producer actually emits.
    """

    def test_a_contesting_child_renders_in_full_marked_as_contesting(self):
        results = _recorded_results('child-also-matched')
        parent = _grouped_parent_of(results)
        contesting = _amendment(parent, contested=True)
        full_body = _top_level(results, contesting['id'])['content']

        rendered = render_memory_results(results)

        contests = [
            line for line in rendered.splitlines()
            if line.startswith(_CONTESTING_BULLET)
        ]
        assert len(contests) == 1, rendered
        assert contests[0].endswith(f'] {full_body}')

    def test_it_renders_ahead_of_the_parents_other_amendments(self):
        results = _recorded_results('child-also-matched')
        parent = _grouped_parent_of(results)
        amendments = parent['grouped']['amendments']
        plain = _amendment(parent, contested=False)
        assert amendments.index(plain) < amendments.index(_amendment(parent, contested=True))

        lines = render_memory_results(results).splitlines()

        parent_at = _line_index(lines, lambda line: line.endswith(f'] {parent["content"]}'))
        contests_at = _line_index(lines, lambda line: line.startswith(_CONTESTING_BULLET))
        plain_at = _line_index(lines, lambda line: line.endswith(f'] {plain["content"]}'))
        assert parent_at < contests_at < plain_at, lines

    def test_the_contesting_child_is_rendered_once(self):
        results = _recorded_results('child-also-matched')
        contesting = _amendment(_grouped_parent_of(results), contested=True)
        full_body = _top_level(results, contesting['id'])['content']

        assert render_memory_results(results).count(full_body) == 1

    def test_a_parent_only_contesting_child_renders_in_full_and_first(self):
        results = _recorded_results('only-parent-matched')
        parent = _grouped_parent_of(results)
        contesting = _amendment(parent, contested=True)
        plain = _amendment(parent, contested=False)
        full_body = _top_level(_recorded_results('child-also-matched'), contesting['id'])['content']

        rendered = render_memory_results(results)

        lines = rendered.splitlines()
        contests_at = _line_index(lines, lambda line: line.startswith(_CONTESTING_BULLET))
        plain_at = _line_index(lines, lambda line: line.endswith(f'] {plain["content"]}'))
        assert contests_at < plain_at, lines
        assert lines[contests_at].endswith(f'] {full_body}'), lines
        assert rendered.count(full_body) == 1, rendered

    def test_the_childs_own_hit_outranks_the_capped_grouped_text(self):
        results = _recorded_results('child-also-matched')
        parent = _grouped_parent_of(results)
        contesting = _amendment(parent, contested=True)
        full_body = _top_level(results, contesting['id'])['content']
        capped = {**contesting, 'content': full_body[:50] + elision_marker(len(full_body) - 50)}
        grouped = {
            **parent['grouped'],
            'amendments': [
                capped if child is contesting else child
                for child in parent['grouped']['amendments']
            ],
        }
        recapped = tuple(
            {**entry, 'grouped': grouped} if entry is parent else entry for entry in results
        )

        rendered = render_memory_results(recapped)

        lines = rendered.splitlines()
        contests_at = _line_index(lines, lambda line: line.startswith(_CONTESTING_BULLET))
        assert lines[contests_at].endswith(f'] {full_body}'), lines
        assert 'chars elided]' not in rendered

    @pytest.mark.parametrize('name', ['child-also-matched', 'only-parent-matched'])
    def test_an_uncontested_amendment_renders_its_text(self, name):
        lines = render_memory_results(_recorded_results(name)).splitlines()

        assert (
            '  - [amendment · 2026-08-10 · mem0] Applies to coalesce-train verifies as well.'
        ) in lines

    def test_contested_is_read_from_the_grouped_marker_only(self):
        results = _recorded_results('child-also-matched')
        contesting = _amendment(_grouped_parent_of(results), contested=True)
        child_hit = _top_level(results, contesting['id'])

        rendered = render_memory_results((child_hit,))

        assert rendered.startswith('- [')
        assert rendered.endswith(f'] {child_hit["content"]}')
        assert 'contests' not in rendered

    def test_a_contesting_child_under_an_unrenderable_parent_is_not_lost(self):
        results = _recorded_results('child-also-matched')
        parent = _grouped_parent_of(results)
        contesting = _amendment(parent, contested=True)
        full_body = _top_level(results, contesting['id'])['content']
        blanked = tuple({**entry, 'content': ''} if entry is parent else entry for entry in results)

        lines = render_memory_results(blanked).splitlines()

        assert any(
            line.startswith('- [') and line.endswith(f'] {full_body}') for line in lines
        ), lines

    def test_a_contesting_hit_renders_under_its_own_store(self):
        results = _recorded_results('child-also-matched')
        contesting = _amendment(_grouped_parent_of(results), contested=True)
        moved = tuple(
            {**entry, 'source_store': 'graphiti'} if entry['id'] == contesting['id'] else entry
            for entry in results
        )

        lines = render_memory_results(moved).splitlines()

        contests_at = _line_index(lines, lambda line: line.startswith(_CONTESTING_BULLET))
        assert ' · graphiti] ' in lines[contests_at], lines

    def test_a_parent_only_contesting_child_renders_under_its_parents_store(self):
        results = _recorded_results('only-parent-matched')
        parent = _grouped_parent_of(results)
        moved = tuple(
            {**entry, 'source_store': 'graphiti'} if entry is parent else entry
            for entry in results
        )

        lines = render_memory_results(moved).splitlines()

        contests_at = _line_index(lines, lambda line: line.startswith(_CONTESTING_BULLET))
        assert ' · graphiti] ' in lines[contests_at], lines


def _numbered_facts(count: int) -> list[str]:
    """Distinct facts, zero-padded so that none is a substring of another."""
    return [f'Task 3609 fact {i:02d}.' for i in range(count)]


def _bullet_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith('- ')]


class TestRenderEntityBlock:
    """Only an exactly-named node is admitted: the server's fuzzy fallback
    answers a miss with a neighbouring task, whose facts would read as ours."""

    def test_an_exactly_named_node_renders_its_summary_and_dated_edges(self):
        payload = {
            'nodes': [_node('Task 3609', 'Project-scopes the briefing context block.')],
            'edges': [
                _edge('Task 3609 landed as commit abc123.',
                      valid_at='2026-09-14T07:58:01.179808+00:00'),
                _edge('Task 3609 is related to task 3212.'),
            ],
        }

        assert render_entity_block(payload, 'Task 3609').splitlines() == [
            '**Task 3609** — Project-scopes the briefing context block.',
            '- Task 3609 landed as commit abc123. (2026-09-14)',
            '- Task 3609 is related to task 3212.',
        ]

    def test_a_summary_equal_to_the_joined_facts_renders_each_fact_once(self):
        facts = [
            'Task 3609 project-scopes the briefing context block.',
            'Task 3609 landed as commit abc123.',
            'Task 3609 is related to task 3212.',
        ]
        summary = '\n'.join(facts)
        payload = {
            'nodes': [_node('Task 3609', summary)],
            'edges': [_edge(fact) for fact in facts] + [_edge(facts[1])],
        }

        rendered = render_entity_block(payload, 'Task 3609')

        assert [rendered.count(fact) for fact in facts] == [1, 1, 1], rendered
        assert not _bullet_lines(rendered.splitlines())
        assert rendered == '**Task 3609** — ' + summary

    def test_a_fact_the_summary_states_mid_line_is_not_repeated(self):
        fact = 'Task 3609 is related to task 3212.'
        payload = {
            'nodes': [_node('Task 3609', f'Task 3609 landed as commit abc123. {fact}')],
            'edges': [_edge(fact)],
        }

        assert not _bullet_lines(render_entity_block(payload, 'Task 3609').splitlines())

    def test_a_fact_that_only_prefixes_a_longer_summary_sentence_still_renders(self):
        payload = {
            'nodes': [_node('Task 1', 'Task 1 blocks task 20.')],
            'edges': [_edge('Task 1 blocks task 2')],
        }

        assert _bullet_lines(render_entity_block(payload, 'Task 1').splitlines()) == [
            '- Task 1 blocks task 2',
        ]

    def test_an_edge_the_summary_does_not_contain_still_renders(self):
        held = 'Task 3609 landed as commit abc123.'
        payload = {
            'nodes': [_node('Task 3609', held)],
            'edges': [_edge(held), _edge('Task 3609 is related to task 3212.')],
        }

        assert render_entity_block(payload, 'Task 3609').splitlines() == [
            f'**Task 3609** — {held}',
            '- Task 3609 is related to task 3212.',
        ]

    def test_a_fact_carried_by_two_edges_renders_once(self):
        fact = 'Task 3609 is related to task 3212.'
        payload = {
            'nodes': [_node('Task 3609')],
            'edges': [_edge(fact), _edge(fact, valid_at='2026-09-14T07:58:01+00:00')],
        }

        lines = render_entity_block(payload, 'Task 3609').splitlines()

        assert _bullet_lines(lines) == [f'- {fact} (2026-09-14)']

    def test_an_n_edge_node_renders_the_cap_and_names_the_rest(self):
        facts = _numbered_facts(ENTITY_BLOCK_MAX_EDGES + 3)
        payload = {'nodes': [_node('Task 3609')], 'edges': [_edge(fact) for fact in facts]}

        lines = render_entity_block(payload, 'Task 3609').splitlines()

        assert _bullet_lines(lines) == [f'- {fact}' for fact in facts[:ENTITY_BLOCK_MAX_EDGES]]
        assert lines[-1] == ENTITY_EDGES_OMITTED_NOTICE.format(count=3, name='Task 3609')

    def test_a_node_at_the_cap_has_no_omission_line(self):
        facts = _numbered_facts(ENTITY_BLOCK_MAX_EDGES)
        payload = {'nodes': [_node('Task 3609')], 'edges': [_edge(fact) for fact in facts]}

        lines = render_entity_block(payload, 'Task 3609').splitlines()

        assert len(_bullet_lines(lines)) == ENTITY_BLOCK_MAX_EDGES
        assert lines[-1].startswith('- '), lines

    def test_the_newest_dated_edges_win_the_cap(self):
        facts = _numbered_facts(ENTITY_BLOCK_MAX_EDGES + 2)
        dated = [
            (fact, f'{date(2026, 9, 1) + timedelta(days=i)}T00:00:00+00:00')
            for i, fact in enumerate(facts[:ENTITY_BLOCK_MAX_EDGES])
        ]
        undated = facts[ENTITY_BLOCK_MAX_EDGES:]
        payload = {
            'nodes': [_node('Task 3609')],
            'edges': [_edge(fact, valid_at=at) for fact, at in dated]
            + [_edge(fact) for fact in undated],
        }

        lines = render_entity_block(payload, 'Task 3609').splitlines()

        assert _bullet_lines(lines) == [f'- {fact} ({at[:10]})' for fact, at in reversed(dated)]
        assert not [line for line in lines if any(fact in line for fact in undated)]
        assert lines[-1] == ENTITY_EDGES_OMITTED_NOTICE.format(count=2, name='Task 3609')

    def test_a_fact_the_summary_holds_does_not_spend_a_cap_slot(self):
        held = 'Task 3609 held fact.'
        others = _numbered_facts(ENTITY_BLOCK_MAX_EDGES)
        payload = {
            'nodes': [_node('Task 3609', held)],
            'edges': [_edge(held)] + [_edge(fact) for fact in others],
        }

        assert render_entity_block(payload, 'Task 3609').splitlines() == [
            f'**Task 3609** — {held}',
            *(f'- {fact}' for fact in others),
        ]

    def test_a_fuzzy_neighbour_renders_nothing(self):
        payload = {
            'nodes': [_node('Task 3212', 'A DIFFERENT TASK ENTIRELY.')],
            'edges': [_edge('Task 3212 threads caller identity through search.')],
        }

        assert render_entity_block(payload, 'Task 3609') == ''

    def test_an_empty_node_list_renders_nothing(self):
        assert render_entity_block({'nodes': [], 'edges': []}, 'Task 3609') == ''

    @pytest.mark.parametrize(
        ('degraded', 'level'),
        [(True, logging.WARNING), (False, logging.DEBUG)],
    )
    def test_a_missing_node_is_logged_louder_when_the_reply_is_degraded(
        self, caplog, degraded, level,
    ):
        payload = {'nodes': [], 'edges': [], 'degraded': degraded}

        with caplog.at_level(logging.DEBUG):
            render_entity_block(payload, 'Task 3609')

        missing = [r for r in caplog.records if 'Task 3609' in r.getMessage()]
        assert [r.levelno for r in missing] == [level]


_SECTION = '## Conventions & Gotchas\n\n- [uncategorized · undated · mem0] A recalled fact.'
_TIMEOUT = MemoryQueryOutcome(failure=MemoryFailure.TIMEOUT)
_TRANSPORT = MemoryQueryOutcome(failure=MemoryFailure.TRANSPORT)
_HEALTHY = MemoryQueryOutcome(rendered='- a fact')


class TestRecallTally:
    """One dispatch's recall, frozen so the outage verdict is a pure function of it."""

    @pytest.mark.parametrize(
        ('tally', 'outage'),
        [
            (RecallTally(searches=(_TIMEOUT, _TRANSPORT)), True),
            (RecallTally(searches=(_TIMEOUT, MemoryQueryOutcome())), False),
            (RecallTally(searches=(), loop_failure=MemoryFailure.TRANSPORT), True),
            (
                RecallTally(
                    sections=(_SECTION,),
                    searches=(_HEALTHY,),
                    loop_failure=MemoryFailure.TRANSPORT,
                ),
                False,
            ),
            (RecallTally(searches=(MemoryQueryOutcome(), MemoryQueryOutcome())), False),
        ],
        ids=[
            'every-search-failed',
            'one-of-two-failed',
            'loop-broke-before-anything',
            'loop-broke-after-a-recalled-section',
            'nothing-failed-nothing-recalled',
        ],
    )
    def test_an_outage_means_nothing_worked(self, tally, outage):
        assert tally.is_outage is outage

    def test_reasons_are_deduplicated_in_order_then_the_loop_failure(self):
        tally = RecallTally(
            searches=(
                _TIMEOUT,
                MemoryQueryOutcome(failure=MemoryFailure.MALFORMED),
                _TIMEOUT,
                _HEALTHY,
            ),
            loop_failure=MemoryFailure.TRANSPORT,
        )

        assert tally.reasons == (
            MemoryFailure.TIMEOUT, MemoryFailure.MALFORMED, MemoryFailure.TRANSPORT,
        )

    @pytest.mark.parametrize(
        ('searches', 'note'),
        [
            (
                (MemoryQueryOutcome(dropped=2), MemoryQueryOutcome()),
                '2 memory result slot(s) across 2 queries were tagged to another '
                'project and filtered out',
            ),
            (
                (MemoryQueryOutcome(nested_dropped=4),),
                '4 nested memory record(s) across 1 query were tagged to another '
                'project and filtered out',
            ),
            (
                (
                    MemoryQueryOutcome(dropped=1, nested_dropped=2),
                    MemoryQueryOutcome(dropped=1, nested_dropped=2),
                ),
                '2 memory result slot(s) and 4 nested memory record(s) across 2 '
                'queries were tagged to another project and filtered out',
            ),
            ((MemoryQueryOutcome(), MemoryQueryOutcome()), ''),
        ],
        ids=['top-level-only', 'nested-only-one-query', 'both-named-apart', 'no-drops'],
    )
    def test_the_drop_note_names_each_quantity_apart(self, searches, note):
        assert RecallTally(searches=searches).drop_note == note


class TestRenderContextBlock:
    """The three shapes of the ``# Context`` block."""

    def test_nothing_recalled_and_no_outage_reads_as_an_empty_corpus(self):
        tally = RecallTally(
            notices=('_notice one_', '_notice two_'),
            searches=(MemoryQueryOutcome(dropped=1), MemoryQueryOutcome()),
        )

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n'
            + MEMORY_EMPTY_NOTICE
            + '\n\n_notice one_\n\n_notice two_'
            + f'\n\n_Note: {tally.drop_note}._'
        )

    def test_an_outage_leads_with_its_reasons_then_the_section_notices(self):
        tally = RecallTally(
            notices=('_section notice_',),
            searches=(_TIMEOUT, _TRANSPORT),
        )

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n'
            + MEMORY_OUTAGE_NOTICE.format(reasons='timeout, transport')
            + '\n\n_section notice_'
        )

    def test_recalled_sections_carry_the_caveat_and_the_loop_failure_line(self):
        tally = RecallTally(
            sections=(_SECTION, '## Task Context\n\n- another fact'),
            notices=('_section notice_',),
            searches=(MemoryQueryOutcome(dropped=1), _HEALTHY),
            loop_failure=MemoryFailure.TRANSPORT,
        )

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n'
            + MEMORY_CONTEXT_CAVEAT.format(project_id=PROJECT)
            + f'\n\n_In total, {tally.drop_note}._'
            + '\n\n'
            + _SECTION
            + '\n\n---\n\n## Task Context\n\n- another fact'
            + '\n\n---\n\n_section notice_\n'
            + '_Memory unavailable for the remaining queries — proceed with '
            'codebase exploration for anything not covered above._'
        )

    def test_recalled_sections_without_notices_or_drops_are_just_the_caveat_and_sections(self):
        tally = RecallTally(sections=(_SECTION,), searches=(_HEALTHY,))

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n' + MEMORY_CONTEXT_CAVEAT.format(project_id=PROJECT) + '\n\n' + _SECTION
        )


_LIVE_FIELD = parse_task_facts(_task_facts(
    _found_task('dark_factory:3651', title='Short title'),
    _found_task('dark_factory:3127', binding='mentioned'),
))
_LIVE_HEADER = (
    '**Live task status** (read from the task store at 15:04Z; '
    'status words inside the memory text below are history)'
)
_LIVE_DONE = '- done: 3651 "Short title"'
_LIVE_MENTIONED = '- mentioned in the text only, check the title: 3127 "T" (done)'


class TestRenderContextBlockLiveTaskStatus:
    """The live task status block sits between the provenance caveat and the sections."""

    def test_the_live_block_follows_the_caveat_and_precedes_the_sections(self):
        tally = RecallTally(sections=(_SECTION,), searches=(_HEALTHY,), task_facts=(_LIVE_FIELD,))

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n'
            + MEMORY_CONTEXT_CAVEAT.format(project_id=PROJECT)
            + f'\n\n{_LIVE_HEADER}\n{_LIVE_DONE}\n{_LIVE_MENTIONED}'
            + '\n\n'
            + _SECTION
        )

    def test_the_live_block_follows_the_drop_note(self):
        tally = RecallTally(
            sections=(_SECTION,), searches=(MemoryQueryOutcome(dropped=1),), task_facts=(_LIVE_FIELD,),
        )

        assert render_context_block(tally, PROJECT) == (
            '# Context\n\n'
            + MEMORY_CONTEXT_CAVEAT.format(project_id=PROJECT)
            + f'\n\n_In total, {tally.drop_note}._'
            + f'\n\n{_LIVE_HEADER}\n{_LIVE_DONE}\n{_LIVE_MENTIONED}'
            + '\n\n'
            + _SECTION
        )

    def test_the_dispatched_task_is_left_out(self):
        tally = RecallTally(sections=(_SECTION,), searches=(_HEALTHY,), task_facts=(_LIVE_FIELD,))

        rendered = render_context_block(tally, PROJECT, own_task_id='3651')

        assert f'{_LIVE_HEADER}\n{_LIVE_MENTIONED}\n\n{_SECTION}' in rendered
        assert '3651' not in rendered

    def test_the_fields_of_every_reply_combine_into_one_block(self):
        tally = RecallTally(
            sections=(_SECTION,),
            searches=(_HEALTHY, _HEALTHY),
            task_facts=(_LIVE_FIELD, FactsUnavailable('no task store configured')),
        )

        rendered = render_context_block(tally, PROJECT)

        assert rendered.count('**Live task status**') == 1
        assert (
            f'{_LIVE_HEADER}\n{_LIVE_DONE}\n{_LIVE_MENTIONED}\n'
            '- could not be read for part of the recalled memory: no task store configured\n\n'
        ) in rendered

    @pytest.mark.parametrize(
        'searches',
        [(MemoryQueryOutcome(),), (_TIMEOUT,)],
        ids=['empty-corpus', 'outage'],
    )
    def test_nothing_recalled_renders_no_live_block(self, searches):
        with_facts = RecallTally(searches=searches, task_facts=(_LIVE_FIELD,))

        assert render_context_block(with_facts, PROJECT) == render_context_block(
            RecallTally(searches=searches), PROJECT,
        )
        assert 'Live task status' not in render_context_block(with_facts, PROJECT)
