"""Tests for the fetch-replay cache in bake_off_storage_shape.py (task 4004).

`fetch_arm` is the only part of the E2 bake-off that costs an embedder call
and a live Qdrant collection; everything downstream of it (`read_path`,
`measure_arm`, `rescore`, `build_report`, `render_markdown`) is already pure.
Dumping its return value and replaying it makes every read-side variant free
and — the point of this module — makes the metric code unit-testable against
REAL rankings rather than only hand-built ones.

The script is loaded via ``fused-memory/tests/_fm_helpers.py``
``::load_script_module`` so it can be tested without sys.path pollution: that
helper reuses an already-loaded module for the same file instead of
re-executing it under the same key.  It is invoked lazily (via ``_mod()``)
rather than bound at import time.

LANE DISCIPLINE — READ BEFORE ADDING A TEST
-------------------------------------------
Every test in this file must be free of network, Qdrant and OPENAI_API_KEY
**except a live end-to-end test**, which carries its markers PER-TEST::

    @pytest.mark.integration
    @pytest.mark.timeout(600)
    @qdrant_skipif()
    @pytest.mark.skipif(not os.environ.get('OPENAI_API_KEY'), ...)

Never via a module-level ``pytestmark``.  ``fused-memory/pyproject.toml``
sets ``addopts = "-n auto --dist loadgroup -m 'not integration'"``, so a
module-level integration marker would deselect every pure test in this file
from the merge lane too — see the same warning at
``test_bake_off_storage_shape.py:9-24``.

This file does NOT extend ``test_bake_off_storage_shape.py``: task 3560 is
in-progress and claims that module.
"""
from __future__ import annotations

import dataclasses
import functools
import os
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from _fm_helpers import lease_isolated_monkeypatch, load_script_module
from _fm_qdrant_live import QDRANT_URL, qdrant_skipif

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'bake_off_storage_shape.py'

FIXTURES_DIR = Path(__file__).parent / 'fixtures'

#: MEASUREMENT ANCHOR — recorded BEFORE a line of task-4004 code was written,
#: so a later reader can tell "the cache replays a different corpus" from "the
#: cache is truncated" without re-deriving either.
#:
#: Anchor commit: ff303320c7c3d90b093076965992dac246db062a
#: Live-run environment confirmed available at that commit:
#:   - Qdrant  http://localhost:6333/collections -> HTTP 200
#:   - OPENAI_API_KEY set
#: If either is unavailable when the measurement run happens, the run
#: ESCALATES (category='infra_issue').  No number is ever estimated, fabricated
#: or hand-edited into the report artifacts: every measured cell comes from a
#: real run, or renders as the no-measurement em dash.
#:
#: sha256 of the byte-pinned E2 fixtures (`digest_pinned_fixtures`) at the
#: anchor commit, so a fetch cache dumped against them is replayable exactly
#: as long as they hash to these values.  The topic registry is not here: it
#: is anchored by the per-shape corpus fingerprint instead, in
#: `TestMeasurementAnchor::test_the_committed_fixtures_still_materialize_the_cached_corpus`.
#: Asserted here rather than only inside the cache so a fixture edit that
#: silently invalidates the committed cache fails a PURE test in the merge
#: lane, not a live run nobody reruns.
ANCHOR_COMMIT = 'ff303320c7c3d90b093076965992dac246db062a'

COMMITTED_FETCH_CACHE = FIXTURES_DIR / 'e2_fetch_cache.json'

ANCHOR_FIXTURE_SHA256: dict[str, str] = {
    'write_triage_calibration.jsonl':
        'fa5958f3634ace98b846ac398cdfe28f2e105a746f0348fe48fb5ed08cd03fe3',
    'e2_arm_claims.jsonl':
        '0b09c7de1c30c38570543f1705f01c5b4ac5970618f64545facb486e6991c257',
    'e2_query_set.jsonl':
        'c0c4872d2bb76e5e28a3e6660cf80d4b838712fdbf938624d02a0217e12c26d0',
    'e2_distractor_slab.jsonl':
        '8663a11024d14fb7201591a191f33a628d26f44d2449298db9182fef66b57e57',
}


def _load_module() -> types.ModuleType:
    """Load bake_off_storage_shape.py from its file path.

    The module is registered in sys.modules under its bare name so that
    @dataclass and other reflection-based decorators work correctly (they
    call sys.modules.get(cls.__module__)).  That key is SHARED with
    ``test_bake_off_storage_shape.py`` and with
    ``read_transform_selection.bake_off()``, which is what makes reuse —
    rather than an unconditional re-exec — the correct behaviour here.

    A named seam rather than a direct call at each use site, so the
    load-once property has something uncached to assert against.
    """
    return load_script_module(SCRIPT_PATH, mod_name='bake_off_storage_shape')


@functools.cache
def _mod() -> types.ModuleType:
    return _load_module()


# ===========================================================================
# pre-2 — the measurement anchor, asserted rather than merely commented
# ===========================================================================

import hashlib  # noqa: E402

import pytest  # noqa: E402

pytestmark = pytest.mark.medium

# Lease-dir isolation (task 4775), autouse for every test in this module:
# see _fm_helpers.py::lease_dir_fixture.
from _fm_helpers import lease_dir_fixture  # noqa: E402,F401


class TestTheScriptIsLoadedOnceNotReExecuted:
    """The loader seam must REUSE the script, not re-execute it.

    An unconditional re-exec mints a SECOND module object under the same
    ``sys.modules`` key, and whichever loader ran last wins.  The concrete
    hazard: ``read_transform_selection.bake_off()`` loads that key through
    ``fused-memory/src/fused_memory/utils/script_loader.py::load_script``, so
    it serves whichever object a test module last registered under
    ``'bake_off_storage_shape'``.  Three test modules register that key, and
    ``fused-memory/pyproject.toml`` sets ``addopts = "-n auto --dist
    loadgroup"``, so collection order is not stable.

    The UNCACHED seam is what this calls: ``_mod()`` is ``functools.cache``d
    and would pass vacuously.
    """

    def test_the_script_is_loaded_once_not_re_executed(self):
        import sys

        first = _load_module()
        second = _load_module()
        assert first is second
        assert sys.modules['bake_off_storage_shape'] is first


class TestMeasurementAnchor:
    """The committed fetch cache is only replayable against THESE fixtures.

    The fetch cache stores `(shape, query_id) -> [(record_id, score)]` keyed
    on the uuid5 `record_id` the committed fixtures derive.  Edit a fixture
    and the cache still LOADS — it just describes a corpus or a query set
    that no longer exists, and the replayed report would publish a stale
    ranking as a fresh measurement.

    This is the cheap, pure, merge-lane half of that guard: it fails the
    moment a fixture moves, in a test that actually runs, instead of only
    inside a live run nobody reruns.  `ANCHOR_FIXTURE_SHA256` pins the
    byte-pinned fixtures; the topic registry is pinned by recomputing every
    shape's corpus fingerprint against the one the committed cache carries.
    """

    @pytest.mark.parametrize('name', sorted(ANCHOR_FIXTURE_SHA256))
    def test_fixture_still_hashes_to_the_anchor(self, name: str) -> None:
        path = FIXTURES_DIR / name
        assert path.exists(), f'{name} vanished since {ANCHOR_COMMIT}'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == ANCHOR_FIXTURE_SHA256[name], (
            f'{name} changed since the task-4004 measurement anchor '
            f'{ANCHOR_COMMIT}. The committed fetch cache '
            f'(tests/fixtures/e2_fetch_cache.json) was dumped against the old '
            f'bytes, so replaying it now would measure a corpus that no longer '
            f'exists. Re-run the seeding pass with --dump-fetches and update '
            f'this anchor in the same commit — do NOT just edit the expected '
            f'digest.'
        )

    def test_anchor_covers_every_fixture_the_bake_off_defaults_to(self) -> None:
        """No fixture may drift out of the anchor's coverage unnoticed.

        The registry is the one default fixture the corpus-fingerprint anchor
        covers instead, so excluding a second one is a visible decision.
        """
        mod = _mod()
        pinned = {Path(p).name for p in mod.digest_pinned_fixtures()}
        defaults = {
            Path(p).name for p in (
                mod.DEFAULT_ALPHA_FIXTURE_PATH,
                mod.DEFAULT_REGISTRY_PATH,
                mod.DEFAULT_ARM_CLAIMS_PATH,
                mod.DEFAULT_QUERY_SET_PATH,
                mod.DEFAULT_DISTRACTOR_SLAB_PATH,
            )
        }
        assert pinned == set(ANCHOR_FIXTURE_SHA256)
        assert defaults - pinned == {mod.DEFAULT_REGISTRY_PATH.name}

    def test_the_committed_fixtures_still_materialize_the_cached_corpus(
        self,
    ) -> None:
        mod = _mod()
        corpus = _committed_corpus_inputs()
        mod.cross_validate_fixtures(
            clusters=corpus.clusters, topics=corpus.topics,
            claims=corpus.claims, queries=mod.load_query_set(),
        )
        cached = json.loads(COMMITTED_FETCH_CACHE.read_text(encoding='utf-8'))[
            'provenance']['corpus_fingerprints']

        drifted = []
        for shape in mod.ARM_SHAPES:
            local = mod.corpus_fingerprint(mod.materialize_arm(
                shape, corpus.clusters, corpus.claims, corpus.topics,
                corpus.distractors,
            ))
            if local != cached[shape]:
                drifted.append(
                    f'{shape}: cached {cached[shape][:16]}, local {local[:16]}',
                )
        assert not drifted, (
            f'the committed fixtures no longer materialize the corpus '
            f'{COMMITTED_FETCH_CACHE.name} was dumped against '
            f'({"; ".join(drifted)}). Re-run the seeding pass with '
            f'--dump-fetches — do NOT edit the cached fingerprint.'
        )

    def test_the_committed_cache_pins_exactly_the_digest_pinned_fixtures(
        self,
    ) -> None:
        mod = _mod()
        committed = json.loads(COMMITTED_FETCH_CACHE.read_text(encoding='utf-8'))
        assert {
            row['path']: row['sha256']
            for row in committed['provenance']['fixtures']
        } == {
            row['path']: row['sha256']
            for row in mod.fixture_digests(mod.digest_pinned_fixtures())
        }


# ===========================================================================
# step-1 — the round-trip contract
# ===========================================================================
#
# Every hit list here is HAND-BUILT with exactly-known answers, so each
# assertion is exact and tolerance-free — the same discipline the rest of the
# bake-off's pure tests keep.

import json  # noqa: E402

#: Fake mem0 point ids.  Mem0 mints these fresh on EVERY seeding run
#: (`Mem0Backend.add` pins `infer=False`, which routes to the uuid4
#: `_create_memory` path), and `_search` joins its results back through
#: `seeded.by_stored_id[item['id']]`.  A cache keyed on them is therefore
#: structurally unreplayable — which is what `test_dump_never_contains_a_mem0_point_id`
#: exists to prevent.
_POINT_IDS = ('mem0-point-aaaa', 'mem0-point-bbbb', 'mem0-point-cccc')


def _record(record_id: str, *, content: str = 'body', topic: str = 't',
            claim_ids: tuple[str, ...] = ()) -> Any:
    """One arm record, in the shape `materialize_arm` would emit it.

    `Any`, not `object`: the class comes from a module loaded by path, so it
    has no static identity here, and tests legitimately read `.record_id` off
    what this returns.
    """
    return _mod().ArmRecord(
        record_id=record_id,
        content=content,
        metadata={'category': 'procedural_knowledge', 'topic': topic},
        cluster_id='c1',
        claim_ids=list(claim_ids),
        role='peer',
    )


def _seeded(shape: str, records: list) -> Any:
    """A `SeededArm` with `by_stored_id` populated the way `seed_arm` would.

    The fake point ids are deliberately UNRELATED to the record ids: that is
    the real relationship (mem0 mints its own uuid), and a test whose point
    ids happened to equal its record ids could not tell the two apart.
    """
    seeded = _mod()._index_arm(shape, f'proj_{shape}', f'coll_{shape}', records, [])
    for point_id, record in zip(_POINT_IDS, records, strict=False):
        seeded.by_stored_id[point_id] = record
    return seeded


def _fetched(queries: dict, probes: dict) -> dict:
    """A `fetch_arm` return value, built from (record, score) pairs."""
    hit = _mod().ScoredHit
    return {
        'queries': {
            qid: [hit(record=r, relevance_score=s) for r, s in pairs]
            for qid, pairs in queries.items()
        },
        'probes': {
            cid: [hit(record=r, relevance_score=s) for r, s in pairs]
            for cid, pairs in probes.items()
        },
    }


def _provenance(mod, records_by_shape: dict, *, search_limit: int = 10,
                guard_threshold: float = 0.85,
                embedder_model: str = 'text-embedding-3-small') -> dict:
    """A provenance block for hand-built arms, as the live driver would build.

    Required on every dump: a cache with no per-shape corpus fingerprint can
    never be loaded, so `dump_fetches` refuses to produce one rather than
    letting a full seeding run be spent on an unusable file.  Its contents are
    pinned by `TestFetchCacheProvenance` below.
    """
    return mod.fetch_cache_provenance(
        records_by_shape=records_by_shape,
        fixtures=[FIXTURES_DIR / name for name in sorted(ANCHOR_FIXTURE_SHA256)],
        search_limit=search_limit,
        guard_threshold=guard_threshold,
        embedder_model=embedder_model,
    )


class TestFetchCacheRoundTrip:
    """`dump_fetches`/`load_fetches` preserve a `fetch_arm` result exactly.

    The cache exists so every read-side variant costs zero dollars and
    seconds rather than a reseed, forever, and so the metric code is
    unit-testable against REAL rankings.  Both properties require the
    round trip to be lossless in the ways the metrics actually read:
    membership, RANK ORDER, and the float score the threshold replay
    consumes.
    """

    def test_round_trips_queries_and_probes_to_scored_hits(self, tmp_path):
        mod = _mod()
        r1, r2, r3 = _record('rec-1'), _record('rec-2'), _record('rec-3')
        seeded = _seeded('c_peers', [r1, r2, r3])
        fetched = _fetched(
            queries={'q1': [(r1, 0.9), (r2, 0.5)], 'q2': [(r3, 0.25)]},
            probes={'cl1': [(r2, 0.7), (r3, 0.1)]},
        )

        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'c_peers': fetched},
            provenance=_provenance(mod, {'c_peers': [r1, r2, r3]}),
        )
        loaded = mod.load_fetches(path, {'c_peers': seeded})

        assert set(loaded) == {'c_peers'}
        arm = loaded['c_peers']
        assert set(arm) == {'queries', 'probes'}
        assert set(arm['queries']) == {'q1', 'q2'}
        assert set(arm['probes']) == {'cl1'}
        for hit in arm['queries']['q1']:
            assert isinstance(hit, mod.ScoredHit)
        # Rehydrated through `records_by_id`, so the records are the ARM's own
        # objects — not reconstructions that would compare equal but carry a
        # different metadata dict for a transform to mutate.
        assert arm['queries']['q1'][0].record is r1
        assert arm['probes']['cl1'][1].record is r3

    def test_rank_order_is_preserved_exactly(self, tmp_path):
        """Every metric in this experiment is rank-based; order IS the data."""
        mod = _mod()
        records = [_record(f'rec-{i}') for i in range(6)]
        seeded = _seeded('b_grouped', records)
        # Deliberately NOT sorted by id, and NOT monotonic in score order of
        # id: a dump that round-tripped through a dict-of-id would silently
        # re-sort this and every rank assertion downstream would still "pass".
        ranked = [(records[4], 0.9), (records[0], 0.8), (records[3], 0.7),
                  (records[1], 0.6), (records[5], 0.5), (records[2], 0.4)]
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'b_grouped': _fetched({'q1': ranked}, {})},
            provenance=_provenance(mod, {'b_grouped': records}),
        )

        loaded = mod.load_fetches(path, {'b_grouped': seeded})
        assert [h.record.record_id for h in loaded['b_grouped']['queries']['q1']] == \
            [r.record_id for r, _ in ranked]

    def test_scores_survive_as_floats_bit_for_bit(self, tmp_path):
        """The guard-threshold replay is the one sanctioned absolute-score
        metric (`ScoredHit`'s docstring), so a rounded score would move a
        column that reads as a shape finding."""
        mod = _mod()
        awkward = [0.1 + 0.2, 1 / 3, 0.30000000000000004, 1e-17, 0.9999999999999999]
        records = [_record(f'rec-{i}') for i in range(len(awkward))]
        seeded = _seeded('status_quo', records)
        pairs = list(zip(records, awkward, strict=True))
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'status_quo': _fetched({'q1': pairs}, {})},
            provenance=_provenance(mod, {'status_quo': records}),
        )

        loaded = mod.load_fetches(path, {'status_quo': seeded})
        scores = [h.relevance_score for h in loaded['status_quo']['queries']['q1']]
        assert scores == awkward
        assert all(isinstance(s, float) for s in scores)

    def test_dump_never_contains_a_mem0_point_id(self, tmp_path):
        """THE cache landmine.

        `_search` (bake_off_storage_shape.py:2699) joins hits via
        `seeded.by_stored_id[item['id']]`, and `Mem0Backend.add` pins
        `infer=False` — which routes to mem0's fresh-uuid `_create_memory`
        path.  So `item['id']` is newly minted on every seeding run and a
        cache keyed on it rehydrates to nothing on the next run, silently.
        Only the deterministic uuid5 `record_id` (`_derive_record_id`) may
        appear.
        """
        mod = _mod()
        r1, r2 = _record('rec-1'), _record('rec-2')
        seeded = _seeded('c_peers', [r1, r2])
        # The premise, made explicit: these records really ARE reachable in
        # this run under mem0 point ids, which is the join `_search` uses.
        assert set(seeded.by_stored_id) == set(_POINT_IDS[:2])

        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'c_peers': _fetched({'q1': [(r1, 0.9)]}, {'cl1': [(r2, 0.5)]})},
            provenance=_provenance(mod, {'c_peers': [r1, r2]}),
        )

        raw = path.read_text(encoding='utf-8')
        for point_id in _POINT_IDS:
            assert point_id not in raw, (
                f'{point_id!r} leaked into the fetch cache. mem0 mints a fresh '
                f'point id on every seeding run, so this cache is replayable '
                f'exactly once — and would then rehydrate to an empty ranking '
                f'that measures as a zero.'
            )
        assert 'rec-1' in raw and 'rec-2' in raw

    def test_the_serialized_ranking_is_record_id_and_score_only(self, tmp_path):
        """A ranking map, not a corpus copy.

        Record CONTENT is deliberately absent: it is fully reconstructible
        from the committed fixtures via `materialize_arm`, so storing it would
        make the cache both large and capable of DISAGREEING with the fixtures
        it claims to describe.
        """
        mod = _mod()
        r1 = _record('rec-1', content='SOME DISTINCTIVE BODY')
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'c_peers': _fetched({'q1': [(r1, 0.875)]}, {})},
            provenance=_provenance(mod, {'c_peers': [r1]}),
        )

        doc = json.loads(path.read_text(encoding='utf-8'))
        assert doc['arms']['c_peers']['queries']['q1'] == [['rec-1', 0.875]]
        assert 'SOME DISTINCTIVE BODY' not in path.read_text(encoding='utf-8')

    def test_probe_lists_round_trip_post_self_filter(self, tmp_path):
        """`fetch_arm` stores probes AFTER dropping the probing write's own
        records (:2795-2797), so the cache holds the filtered list and replay
        must not re-filter — that would drop a second round of records."""
        mod = _mod()
        r1, r2 = _record('rec-1'), _record('rec-2')
        seeded = _seeded('c_peers', [r1, r2])
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path,
            {'c_peers': _fetched({'q1': [(r1, 0.9)]},
                                 {'cl1': [(r2, 0.4)], 'cl2': []})},
            provenance=_provenance(mod, {'c_peers': [r1, r2]}),
        )

        loaded = mod.load_fetches(path, {'c_peers': seeded})
        probes = loaded['c_peers']['probes']
        assert [h.record.record_id for h in probes['cl1']] == ['rec-2']
        # An EMPTY probe list is a real outcome (every hit was the probe's own
        # record) and must survive as an empty list, not vanish as a missing
        # key — `guard_adequacy` scores "the guard never fired" from it.
        assert probes['cl2'] == []

    def test_dumping_the_same_fetch_twice_is_byte_identical(self, tmp_path):
        """The cache is a COMMITTED artifact; a re-dump must diff cleanly."""
        mod = _mod()
        records = [_record(f'rec-{i}') for i in range(3)]
        # Insertion order deliberately reversed between the two dumps: JSON
        # object key order follows insertion order, so only a sorted dump is
        # stable here.
        forward = _fetched(
            {'q2': [(records[1], 0.4)], 'q1': [(records[0], 0.9)]},
            {'clB': [(records[2], 0.2)], 'clA': [(records[0], 0.3)]},
        )
        backward = _fetched(
            {'q1': [(records[0], 0.9)], 'q2': [(records[1], 0.4)]},
            {'clA': [(records[0], 0.3)], 'clB': [(records[2], 0.2)]},
        )
        first, second = tmp_path / 'a.json', tmp_path / 'b.json'
        prov = _provenance(mod, {'c_peers': records, 'status_quo': records})
        mod.dump_fetches(
            first, {'c_peers': forward, 'status_quo': forward}, provenance=prov,
        )
        mod.dump_fetches(
            second, {'status_quo': backward, 'c_peers': backward}, provenance=prov,
        )

        assert first.read_text(encoding='utf-8') == second.read_text(encoding='utf-8')

    def test_dump_is_pure_over_its_input(self, tmp_path):
        """Dumping must not mutate the live fetch result the caller still
        measures from — `run_arm` calls `measure_arm` twice off one fetch."""
        mod = _mod()
        r1, r2 = _record('rec-1'), _record('rec-2')
        fetched = _fetched({'q1': [(r1, 0.9), (r2, 0.5)]}, {'cl1': [(r2, 0.5)]})
        before = {
            'queries': {k: list(v) for k, v in fetched['queries'].items()},
            'probes': {k: list(v) for k, v in fetched['probes'].items()},
        }

        mod.dump_fetches(
            tmp_path / 'cache.json', {'c_peers': fetched},
            provenance=_provenance(mod, {'c_peers': [r1, r2]}),
        )

        assert fetched['queries']['q1'] == before['queries']['q1']
        assert fetched['probes']['cl1'] == before['probes']['cl1']
        assert fetched['queries']['q1'][0].record is r1

    def test_a_cached_record_id_the_arm_never_seeded_is_refused(self, tmp_path):
        """Mirrors `_search`'s own refusal (:2701): dropping an unjoinable hit
        would silently shrink the measured ranking."""
        mod = _mod()
        r1 = _record('rec-1')
        seeded = _seeded('c_peers', [r1])
        path = tmp_path / 'cache.json'
        doc = json.loads(
            (mod.dump_fetches(
                path, {'c_peers': _fetched({'q1': [(r1, 0.9)]}, {})},
                provenance=_provenance(mod, {'c_peers': [r1]}),
             )
             ).read_text(encoding='utf-8'),
        )
        doc['arms']['c_peers']['queries']['q1'].append(['rec-nope', 0.1])
        path.write_text(json.dumps(doc), encoding='utf-8')

        with pytest.raises(Exception) as excinfo:  # typed in step-3
            mod.load_fetches(path, {'c_peers': seeded})
        assert 'rec-nope' in str(excinfo.value)


def _count_cache_reads(monkeypatch, mod) -> list:
    """Install a counting proxy over `_read_fetch_cache` and return the log.

    Delegates to the real function — the point is to count decodes of a
    32k-line JSON document, not to stub the read out and change what the
    guards see.
    """
    real = mod._read_fetch_cache
    reads: list = []

    def counting(path):
        reads.append(str(path))
        return real(path)

    monkeypatch.setattr(mod, '_read_fetch_cache', counting)
    return reads


class TestTheCacheDocumentIsReadOnce:
    """One decode of the cache document, threaded — not re-parsed per guard.

    The committed E2 fixture is a 32k-line JSON document, and the replay path
    reads it once per consumer that needs a piece of it.
    """

    def test_load_fetches_accepts_an_already_read_cache_without_re_reading(
        self, tmp_path, monkeypatch,
    ):
        """The threading seam itself, pinned by a fast pure test.

        Without this, only the CLI-level count below would catch a refactor
        that reverted to re-reading — and that one is slow and indirect.
        """
        mod = _mod()
        records = [_record('rec-1'), _record('rec-2')]
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path,
            {'c_peers': _fetched(
                {'q1': [(records[0], 0.9)], 'q2': [(records[1], 0.4)]},
                {'cl1': [(records[0], 0.8)]},
            )},
            provenance=_provenance(mod, {'c_peers': records}),
        )

        from_path = mod.load_fetches(path, {'c_peers': _seeded('c_peers', records)})

        cache = mod.read_fetch_cache(path)
        reads = _count_cache_reads(monkeypatch, mod)
        from_cache = mod.load_fetches(cache, {'c_peers': _seeded('c_peers', records)})

        assert reads == []
        # Equal rankings, so the seam is a pure threading change and not a
        # different join that merely happens to avoid a read.
        assert from_cache.keys() == from_path.keys()
        for kind in ('queries', 'probes'):
            assert sorted(from_cache['c_peers'][kind]) == \
                sorted(from_path['c_peers'][kind])
            for key, hits in from_cache['c_peers'][kind].items():
                assert [(h.record.record_id, h.relevance_score) for h in hits] == [
                    (h.record.record_id, h.relevance_score)
                    for h in from_path['c_peers'][kind][key]
                ]


# ===========================================================================
# step-3 — the cache must refuse to silently measure a stale corpus
# ===========================================================================
#
# A replayed report is INDISTINGUISHABLE from a live one in the artifact.
# That is the whole value of the cache and also its whole danger: a cache
# replayed against drifted fixtures publishes a stale ranking as a fresh
# measurement, and nobody reading `plans/read-transform-selection-report.md`
# can tell.  So every way the cache can be wrong is loud at LOAD time.
#
# This is the same posture `_search` already takes at :2688 — "an empty
# ranking must never be published as a measured zero" — extended to the
# replay path, and the repo's no-silent-fail-soft norm requires it.


class TestCorpusFingerprint:
    """`corpus_fingerprint` answers: is this the corpus the cache describes?"""

    def test_is_stable_for_the_same_records(self):
        mod = _mod()
        records = [_record('rec-1', content='a'), _record('rec-2', content='b')]
        again = [_record('rec-1', content='a'), _record('rec-2', content='b')]
        assert mod.corpus_fingerprint(records) == mod.corpus_fingerprint(again)

    @pytest.mark.parametrize(
        ('field', 'mutated'),
        [
            ('content', lambda: [_record('rec-1', content='CHANGED')]),
            ('record_id', lambda: [_record('rec-CHANGED', content='a')]),
            ('metadata', lambda: [_record('rec-1', content='a', topic='CHANGED')]),
        ],
    )
    def test_changes_when_any_measured_field_changes(self, field, mutated):
        """Content, id and metadata all feed retrieval, so all three count."""
        mod = _mod()
        baseline = mod.corpus_fingerprint([_record('rec-1', content='a')])
        assert mod.corpus_fingerprint(mutated()) != baseline, field

    def test_changes_when_a_record_is_added_or_dropped(self):
        mod = _mod()
        one = mod.corpus_fingerprint([_record('rec-1')])
        two = mod.corpus_fingerprint([_record('rec-1'), _record('rec-2')])
        assert one != two

    def test_is_order_independent(self):
        """PINNED CHOICE, not an accident.

        `materialize_arm` is already deterministically ordered, so this is
        never exercised by the real pipeline.  The fingerprint sorts anyway
        because its question is "does the cache describe THIS corpus" — a set
        question — and answering it set-wise means a reordering cannot produce
        a scary false alarm while every content/id/metadata change still does.
        """
        mod = _mod()
        a, b = _record('rec-1', content='a'), _record('rec-2', content='b')
        assert mod.corpus_fingerprint([a, b]) == mod.corpus_fingerprint([b, a])


class TestFetchCacheProvenance:
    """The dump carries everything a replayed report cannot reconstruct."""

    def test_carries_a_per_shape_corpus_fingerprint(self, tmp_path):
        mod = _mod()
        peers = [_record('rec-1'), _record('rec-2')]
        quo = [_record('rec-3')]
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path,
            {'c_peers': _fetched({'q1': [(peers[0], 0.9)]}, {}),
             'status_quo': _fetched({'q1': [(quo[0], 0.9)]}, {})},
            provenance=_provenance(
                mod, {'c_peers': peers, 'status_quo': quo},
            ),
        )

        doc = json.loads(path.read_text(encoding='utf-8'))
        prints = doc['provenance']['corpus_fingerprints']
        assert set(prints) == {'c_peers', 'status_quo'}
        assert prints['c_peers'] == mod.corpus_fingerprint(peers)
        assert prints['status_quo'] == mod.corpus_fingerprint(quo)
        # Per SHAPE, not one global digest: the three arms materialize
        # different corpora from the same fixtures, and a single digest could
        # not say WHICH arm drifted.
        assert prints['c_peers'] != prints['status_quo']

    def test_carries_a_sha256_for_each_given_fixture(self, tmp_path):
        """`fixture_provenance` stamps the last-touching COMMIT, which does not
        change when a fixture is edited in the working tree. The cache needs a
        content hash, so it carries both semantics rather than conflating them."""
        mod = _mod()
        path = tmp_path / 'cache.json'
        records = [_record('rec-1')]
        mod.dump_fetches(
            path, {'c_peers': _fetched({'q1': [(records[0], 0.9)]}, {})},
            provenance=_provenance(mod, {'c_peers': records}),
        )

        doc = json.loads(path.read_text(encoding='utf-8'))
        digests = {row['path']: row['sha256'] for row in doc['provenance']['fixtures']}
        assert len(digests) == len(ANCHOR_FIXTURE_SHA256)
        for name, expected in ANCHOR_FIXTURE_SHA256.items():
            key = next(p for p in digests if p.endswith(name))
            assert digests[key] == expected
            # Repo-relative, never an absolute home-directory path — the same
            # rule `fixture_provenance` documents at :1852.
            assert not key.startswith('/')

    def test_dumping_without_provenance_is_refused_at_dump_time(self, tmp_path):
        """Fail BEFORE the run is spent, not after.

        A cache with no per-shape fingerprint can never be loaded
        (`_check_corpus_fingerprint` refuses it), so allowing the dump would
        only move the failure to load time — i.e. to after a full live seeding
        run had already produced an unusable file.
        """
        mod = _mod()
        with pytest.raises(mod.FetchCacheError, match='provenance'):
            mod.dump_fetches(
                tmp_path / 'cache.json',
                {'c_peers': _fetched({'q1': [(_record('rec-1'), 0.9)]}, {})},
                provenance={},
            )
        assert not (tmp_path / 'cache.json').exists()

    def test_carries_the_live_only_values_a_replay_cannot_reconstruct(self, tmp_path):
        """`resolve_guard_threshold(memory)` (:3264) navigates a live
        MemoryService and `config.embedder.model` (:3297) comes off the live
        config. Both reach the report's protocol block, so without them a
        replayed report is unbuildable — not merely less detailed."""
        mod = _mod()
        records = [_record('rec-1')]
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'c_peers': _fetched({'q1': [(records[0], 0.9)]}, {})},
            provenance=_provenance(
                mod, {'c_peers': records},
                search_limit=7, guard_threshold=0.83,
                embedder_model='text-embedding-3-large',
            ),
        )

        prov = mod.load_fetch_provenance(path)
        assert prov['search_limit'] == 7
        assert prov['guard_threshold'] == 0.83
        assert prov['embedder_model'] == 'text-embedding-3-large'


class TestFetchCacheRefusesAStaleCorpus:
    """Four named refusals, so an operator can tell them apart WITHOUT
    reading code: the fixtures moved, the QUERIES half is truncated, the
    PROBES half is truncated, or the cache is too shallow for the requested
    depth.

    The two truncations are separate refusals rather than one because they
    are separately repairable and separately consequential: a missing query
    scores an arm over a subset of the query set, a missing probe cluster
    scores the neighbourhood metrics over a subset of the clusters.  Naming
    which half is short is the whole reason these are named refusals rather
    than bare raises.
    """

    def _dump(self, mod, tmp_path, records, *, queries, probes=None,
              search_limit=10):
        """A one-shape cache to truncate.

        *probes* defaults to ``None`` — i.e. an empty probes half — so the
        refusals that only care about the QUERIES half read exactly as they
        did before it was a parameter.
        """
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path, {'c_peers': _fetched(queries, probes or {})},
            provenance=_provenance(
                mod, {'c_peers': records}, search_limit=search_limit,
            ),
        )
        return path

    def test_a_drifted_corpus_fingerprint_is_refused(self, tmp_path):
        mod = _mod()
        records = [_record('rec-1', content='AS DUMPED')]
        path = self._dump(
            mod, tmp_path, records, queries={'q1': [(records[0], 0.9)]},
        )
        # The fixtures moved: the same record id now materializes to different
        # content, so the cached ranking describes a corpus that is gone.
        drifted = _seeded('c_peers', [_record('rec-1', content='AFTER A FIXTURE EDIT')])

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(path, {'c_peers': drifted})
        message = str(excinfo.value)
        assert 'c_peers' in message
        # BOTH fingerprints, so the operator can tell "the fixtures moved"
        # from "the cache is truncated" without reading code.
        assert mod.corpus_fingerprint(records)[:16] in message
        assert mod.corpus_fingerprint(drifted.records)[:16] in message

    def test_an_unfingerprinted_cache_is_refused(self, tmp_path):
        """A cache with no fingerprint cannot be checked, so it cannot be
        trusted — accepting it would reintroduce exactly the silent staleness
        the fingerprint exists to catch."""
        mod = _mod()
        records = [_record('rec-1')]
        path = self._dump(
            mod, tmp_path, records, queries={'q1': [(records[0], 0.9)]},
        )
        doc = json.loads(path.read_text(encoding='utf-8'))
        del doc['provenance']['corpus_fingerprints']['c_peers']
        path.write_text(json.dumps(doc), encoding='utf-8')

        with pytest.raises(mod.FetchCacheError, match='c_peers'):
            mod.load_fetches(path, {'c_peers': _seeded('c_peers', records)})

    def test_a_query_id_absent_from_the_cache_is_refused(self, tmp_path):
        """A PARTIAL cache measured as complete is the "empty ranking published
        as a measured zero" failure, one layer up."""
        mod = _mod()
        records = [_record('rec-1')]
        path = self._dump(
            mod, tmp_path, records, queries={'q1': [(records[0], 0.9)]},
        )

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(
                path, {'c_peers': _seeded('c_peers', records)},
                expect_query_ids=['q1', 'q2-never-cached'],
            )
        message = str(excinfo.value)
        assert 'q2-never-cached' in message
        assert 'c_peers' in message
        # The other half of the class docstring's promise, symmetric with the
        # probes refusal below.  `_check_kind_coverage` is parameterised by
        # *kind*, so a mislabelled call site here — passing 'probes' for the
        # queries block — still raises, and every other assertion in this
        # suite still passes.  The label is the only thing that tells the two
        # truncations apart, so it is the thing to assert.
        assert 'queries' in message

    def test_the_full_requested_query_set_loads(self, tmp_path):
        """The converse, so the refusal above is not vacuously always-on."""
        mod = _mod()
        records = [_record('rec-1'), _record('rec-2')]
        path = self._dump(
            mod, tmp_path, records,
            queries={'q1': [(records[0], 0.9)], 'q2': [(records[1], 0.4)]},
        )
        loaded = mod.load_fetches(
            path, {'c_peers': _seeded('c_peers', records)},
            expect_query_ids=['q1', 'q2'],
        )
        assert set(loaded['c_peers']['queries']) == {'q1', 'q2'}

    def test_a_probe_cluster_absent_from_the_cache_is_refused(self, tmp_path):
        """The PROBES half of the same failure, and the reason it is a NAMED
        refusal: `measure_arm` indexes `fetched['probes'][cluster_id]` bare,
        so a truncated probes half that is not refused here surfaces as an
        unnamed `KeyError` from inside the metric code — naming neither the
        cache nor how to re-dump it, and escaping the documented
        FetchCacheError -> exit-3 contract entirely.
        """
        mod = _mod()
        records = [_record('rec-1')]
        path = self._dump(
            mod, tmp_path, records,
            queries={'q1': [(records[0], 0.9)]},
            probes={'cl1': [(records[0], 0.8)]},
        )

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(
                path, {'c_peers': _seeded('c_peers', records)},
                expect_probe_ids=['cl1', 'cl2-never-cached'],
            )
        message = str(excinfo.value)
        assert 'cl2-never-cached' in message
        assert 'c_peers' in message
        # The point of the test: an operator must be able to tell a truncated
        # PROBES half from a truncated QUERIES half without reading code.
        assert 'probes' in message

    def test_the_full_requested_probe_set_loads(self, tmp_path):
        """The converse, so the refusal above is not vacuously always-on."""
        mod = _mod()
        records = [_record('rec-1'), _record('rec-2')]
        path = self._dump(
            mod, tmp_path, records,
            queries={'q1': [(records[0], 0.9)]},
            probes={'cl1': [(records[0], 0.8)], 'cl2': [(records[1], 0.3)]},
        )
        loaded = mod.load_fetches(
            path, {'c_peers': _seeded('c_peers', records)},
            expect_probe_ids=['cl1', 'cl2'],
        )
        assert set(loaded['c_peers']['probes']) == {'cl1', 'cl2'}

    def test_a_cache_shallower_than_the_requested_limit_is_refused(self, tmp_path):
        """A limit-5 cache replayed at --limit 10 measures every arm over a
        5-deep window while the report claims 10 — a silently different
        experiment, not a smaller one."""
        mod = _mod()
        records = [_record('rec-1')]
        path = self._dump(
            mod, tmp_path, records, queries={'q1': [(records[0], 0.9)]},
            search_limit=5,
        )

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(
                path, {'c_peers': _seeded('c_peers', records)}, expect_limit=10,
            )
        message = str(excinfo.value)
        assert '5' in message and '10' in message

    @pytest.mark.parametrize('requested', [5, 3])
    def test_a_cache_at_or_deeper_than_the_requested_limit_is_accepted(
        self, tmp_path, requested,
    ):
        """Over-fetching is fine — `read_path` truncates to the reader's budget
        anyway — so only UNDER-fetching is a refusal."""
        mod = _mod()
        records = [_record('rec-1')]
        path = self._dump(
            mod, tmp_path, records, queries={'q1': [(records[0], 0.9)]},
            search_limit=5,
        )
        loaded = mod.load_fetches(
            path, {'c_peers': _seeded('c_peers', records)}, expect_limit=requested,
        )
        assert list(loaded['c_peers']['queries']) == ['q1']


# ===========================================================================
# step-31 — the fixture digests are WRITTEN but never VERIFIED
# ===========================================================================
#
# `fetch_cache_provenance` stores `fixture_digests(...)`, and `fixture_digests`
# exists — in its own docstring — to catch "the drift that silently
# invalidates a dumped cache".  But every read of the provenance dict is
# `corpus_fingerprints`, `search_limit`, or the two live-only protocol values.
# Nothing compared `fixtures`, so the digests were an unread receipt.
#
# The corpus fingerprint does not cover the hole: `materialize_arm` takes no
# queries, so `corpus_fingerprint` is STRUCTURALLY blind to the query set.
# Edit a query's `text` while keeping its `query_id` and the cached rankings —
# fetched against the OLD text — load clean, and `_replay_bake_off` stamps
# `replayed_from` and publishes them as a fresh measurement of a question
# nobody asked.
#
# Partial pre-existing mitigation, stated here so it is not mistaken for
# coverage: `cross_validate_fixtures` catches an `expects_claim_ids` edit that
# points at a nonexistent or foreign claim.  An edit to `text`, `topic`,
# `held_out`, or a retarget to another VALID in-cluster claim id passes it
# silently.


def _fixture_copy(tmp_path, name: str) -> Path:
    """A writable copy of a committed fixture.

    Copied rather than edited in place because these are the real committed
    fixtures the anchor above pins — a test that mutated one would fail every
    other test in this file, and would leave the tree dirty besides.
    """
    target = tmp_path / name
    target.write_bytes((FIXTURES_DIR / name).read_bytes())
    return target


def _retext_one_query(path: Path) -> str:
    """Edit one query's `text`, KEEPING its `query_id`.

    Precisely the drift nothing else in the module can see: the record corpus
    is untouched (so the fingerprint matches), the claim ids are untouched (so
    `cross_validate_fixtures` passes), and the cached rankings were fetched
    against the old text.
    """
    rows = [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines() if line.strip()
    ]
    rows[0]['text'] = rows[0]['text'] + ' and something else entirely'
    path.write_text(
        '\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8',
    )
    return rows[0]['query_id']


class TestTheFixtureDigestsAreVerifiedNotMerelyRecorded:
    """The guard that makes the recorded digests load-bearing."""

    def _dump_over(self, mod, tmp_path, fixtures):
        records = [_record('rec-1'), _record('rec-2')]
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path,
            {'c_peers': _fetched(
                {'q1': [(records[0], 0.9), (records[1], 0.4)]}, {},
            )},
            provenance=mod.fetch_cache_provenance(
                records_by_shape={'c_peers': records},
                fixtures=list(fixtures),
                search_limit=10,
                guard_threshold=0.85,
                embedder_model='text-embedding-3-small',
            ),
        )
        return path, _seeded('c_peers', records)

    def test_an_edited_query_text_is_refused(self, tmp_path):
        """The concrete scenario, with today's behaviour asserted beside it."""
        mod = _mod()
        fixture = _fixture_copy(tmp_path, 'e2_query_set.jsonl')
        path, seeded = self._dump_over(mod, tmp_path, [fixture])
        cached_sha = json.loads(path.read_text(encoding='utf-8'))[
            'provenance']['fixtures'][0]['sha256']
        query_id = _retext_one_query(fixture)
        local_sha = hashlib.sha256(fixture.read_bytes()).hexdigest()

        # The premise: the query really did keep its id, the corpus really is
        # unchanged, and the stale cache therefore loads CLEAN without the
        # guard.  That is the bug, asserted rather than described.
        assert query_id
        assert mod.load_fetches(path, {'c_peers': seeded})

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(path, {'c_peers': seeded}, expect_fixtures=[fixture])
        message = str(excinfo.value)
        assert 'e2_query_set.jsonl' in message
        # BOTH digests, so "the fixtures moved" is distinguishable from "the
        # cache is truncated" without reading code — the rule the corpus
        # fingerprint refusal already follows.
        assert cached_sha[:16] in message
        assert local_sha[:16] in message

    def test_a_cache_with_no_fixture_digests_is_its_own_refusal(self, tmp_path):
        """A cache written before the guard must not pass by omission.

        The same missing-key/mismatch split `_check_corpus_fingerprint` makes:
        "never recorded" and "moved" are different operator actions.
        """
        mod = _mod()
        fixture = _fixture_copy(tmp_path, 'e2_query_set.jsonl')
        path, seeded = self._dump_over(mod, tmp_path, [fixture])
        doc = json.loads(path.read_text(encoding='utf-8'))
        del doc['provenance']['fixtures']
        path.write_text(json.dumps(doc), encoding='utf-8')

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(path, {'c_peers': seeded}, expect_fixtures=[fixture])
        message = str(excinfo.value)
        assert 'fixture' in message.lower()
        # Not a digest disagreement: there is no cached digest to disagree
        # with, and claiming one would send the operator hunting a drift that
        # did not happen.
        assert hashlib.sha256(fixture.read_bytes()).hexdigest()[:16] not in message

    def test_a_fixture_the_cache_never_carried_is_refused(self, tmp_path):
        """The same drift seen from the other side: the cache was dumped over
        a DIFFERENT fixture set, so it cannot answer for this one."""
        mod = _mod()
        fixtures = [_fixture_copy(tmp_path, 'e2_query_set.jsonl')]
        path, seeded = self._dump_over(mod, tmp_path, fixtures)
        extra = _fixture_copy(tmp_path, 'e2_arm_claims.jsonl')

        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(
                path, {'c_peers': seeded}, expect_fixtures=[*fixtures, extra],
            )
        assert 'e2_arm_claims.jsonl' in str(excinfo.value)

    def test_an_unmutated_fixture_set_loads(self, tmp_path):
        """The converse, so the refusals above are not vacuously always-on."""
        mod = _mod()
        fixtures = [
            _fixture_copy(tmp_path, name) for name in sorted(ANCHOR_FIXTURE_SHA256)
        ]
        path, seeded = self._dump_over(mod, tmp_path, fixtures)

        loaded = mod.load_fetches(
            path, {'c_peers': seeded}, expect_fixtures=fixtures,
        )

        assert list(loaded['c_peers']['queries']) == ['q1']

    def test_reordering_the_fixture_list_is_not_a_false_alarm(self, tmp_path):
        """`fixture_digests` emits in the CALLER's argument order, not sorted,
        so a positional comparison would fire on a caller that merely
        reordered its list — a refusal naming a drift that did not happen."""
        mod = _mod()
        fixtures = [
            _fixture_copy(tmp_path, name) for name in sorted(ANCHOR_FIXTURE_SHA256)
        ]
        path, seeded = self._dump_over(mod, tmp_path, fixtures)

        loaded = mod.load_fetches(
            path, {'c_peers': seeded}, expect_fixtures=list(reversed(fixtures)),
        )

        assert list(loaded['c_peers']['queries']) == ['q1']

    def test_the_guard_defaults_to_off(self, tmp_path):
        """Opt-in for the reason `load_fetches`' docstring already gives for
        its two other guards: the pure round-trip tests exercise the join
        without a fixture set at all, and must keep passing untouched."""
        mod = _mod()
        fixture = _fixture_copy(tmp_path, 'e2_query_set.jsonl')
        path, seeded = self._dump_over(mod, tmp_path, [fixture])
        fixture.unlink()  # gone entirely: recomputing a digest would raise

        assert mod.load_fetches(path, {'c_peers': seeded})


class _CorpusInputs(NamedTuple):
    clusters: Mapping[str, Any]
    topics: Mapping[str, Any]
    claims: tuple[Any, ...]
    distractors: tuple[Any, ...]


@functools.cache
def _committed_corpus_inputs() -> _CorpusInputs:
    """The committed default fixtures `materialize_arm` reads, loaded once.

    Through the public loaders, so a corpus anchored here is exactly the one
    a default run materializes.  Frozen because it is cached: a test that
    tried to edit it would otherwise change what every later test reads.
    """
    mod = _mod()
    return _CorpusInputs(
        clusters=types.MappingProxyType(mod.load_calibration_clusters()),
        topics=types.MappingProxyType(mod.load_registry_topics()),
        claims=tuple(mod.load_arm_claims()),
        distractors=tuple(mod.load_distractor_slab()),
    )


def _write_registry(path: Path, registry: dict) -> None:
    """Write *registry* back in the committed file's own format, so the bytes
    move only where an edit moved them."""
    path.write_text(
        json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )


class TestTheRegistryIsPinnedByTheCorpusNotItsBytes:
    """The topic registry leaves the byte-pinned set, so prove that is not a
    hole: a curator_gate edit E2 actually reads still refuses replay."""

    def test_a_curator_gate_topic_edit_still_refuses_replay(self, tmp_path):
        mod = _mod()
        corpus = _committed_corpus_inputs()
        records = mod.materialize_arm(
            'c_peers', corpus.clusters, corpus.claims, corpus.topics,
            corpus.distractors,
        )
        path = tmp_path / 'cache.json'
        mod.dump_fetches(
            path,
            {'c_peers': _fetched(
                {'q1': [(records[0], 0.9), (records[1], 0.4)]}, {},
            )},
            provenance=_provenance(mod, {'c_peers': records}),
        )

        registry = _fixture_copy(tmp_path, mod.DEFAULT_REGISTRY_PATH.name)
        doc = json.loads(registry.read_text(encoding='utf-8'))
        claimed_clusters = {claim.cluster_id for claim in corpus.claims}
        entry = next(
            e for e in doc['entries']
            if e.get('derived_from') == 'curator_gate'
            and e['provenance']['cluster_id'] in claimed_clusters
        )
        entry['topic'] = f'{entry["topic"]}-renamed'
        _write_registry(registry, doc)
        edited = mod.materialize_arm(
            'c_peers', corpus.clusters, corpus.claims,
            mod.load_registry_topics(registry), corpus.distractors,
        )

        # The premise: no record id moved, so the cached rankings still join
        # and the corpus fingerprint is the only thing standing.
        assert {r.record_id for r in edited} == {r.record_id for r in records}
        with pytest.raises(mod.FetchCacheError) as excinfo:
            mod.load_fetches(path, {'c_peers': _seeded('c_peers', edited)})
        assert 'c_peers' in str(excinfo.value)


# ===========================================================================
# step-5 — the CLI wiring, exercised WITHOUT a network
# ===========================================================================
#
# The driver is the only part of this script that touches Qdrant or an
# embedder, so it is the only part the pure tests cannot reach directly.
# What CAN be reached — and is what actually goes wrong — is its WIRING:
# whether `--dump-fetches` writes after fetching without perturbing the
# report, and whether `--replay-fetches` really performs ZERO backend calls
# rather than merely fewer.
#
# The doubles below are a deliberately SLIMMER sibling of the pair in
# `test_bake_off_storage_shape.py:3261-3460`.  They are duplicated rather
# than imported because that module is claimed by in-progress task 3560 and
# `_fm_helpers` is outside this task's file scope; only the surface these
# assertions actually touch is reproduced.

import asyncio  # noqa: E402
import copy  # noqa: E402
import types as _types  # noqa: E402


class _FakeConfig(_types.SimpleNamespace):
    """A config with the leaves the driver reads, plus ``model_copy``."""

    def model_copy(self, *, deep: bool = False) -> _FakeConfig:
        return copy.deepcopy(self) if deep else copy.copy(self)


def _driver_config(recon_dir: Path) -> _FakeConfig:
    return _FakeConfig(
        reconciliation=_types.SimpleNamespace(data_dir=str(recon_dir)),
        taskmaster=None,
        mem0=_types.SimpleNamespace(
            collection_prefix='fused', qdrant_url='http://localhost:6333',
        ),
        embedder=_types.SimpleNamespace(
            model='text-embedding-3-small',
            providers=_types.SimpleNamespace(
                openai=_types.SimpleNamespace(api_key='sk-fake-must-be-cleared'),
            ),
        ),
        queue=_types.SimpleNamespace(data_dir='./data/queue'),
    )


class _FakeMem0:
    """Records every backend call, which is the whole point on the replay path."""

    def __init__(self):
        self.added: list[tuple[str, str]] = []
        self.searches: list[tuple[str, str, int]] = []
        self._stored: dict[str, list[dict]] = {}

    async def add(self, content, scope, metadata=None):
        await asyncio.sleep(0)
        bucket = self._stored.setdefault(scope.project_id, [])
        stored_id = f'{scope.project_id}-{len(bucket):04d}'
        bucket.append({'id': stored_id, 'memory': content,
                       'metadata': dict(metadata or {})})
        self.added.append((scope.project_id, content))
        return {'results': [{'id': stored_id, 'memory': content, 'event': 'ADD'}]}

    async def search(self, query, scope, limit=10, categories=None):
        self.searches.append((scope.project_id, query, limit))
        await asyncio.sleep(0)
        bucket = self._stored.get(scope.project_id, [])
        return {'results': [
            {'id': item['id'], 'memory': item['memory'],
             'metadata': item['metadata'], 'score': round(0.99 - 0.01 * rank, 4)}
            for rank, item in enumerate(bucket[:limit])
        ]}


class _FakeMemoryService:
    instances: list = []

    def __init__(self, config, *, write_journal, **_collaborators):
        self.config = config
        self.write_journal = write_journal
        self.mem0 = _FakeMem0()
        self.initialized = False
        self.closed = False
        type(self).instances.append(self)

    async def initialize(self):
        self.initialized = True

    async def close(self):
        self.closed = True
        await self.write_journal.close()


class _DropRecorder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, names, **kwargs):
        self.calls.append(list(names))

    @property
    def dropped(self) -> set[str]:
        return {name for call in self.calls for name in call}


def _install_driver_doubles(monkeypatch, tmp_path):
    """Patch the three seams the driver reaches through, at their source.

    The driver imports ``FusedMemoryConfig`` and ``MemoryService``
    function-locally, so patching the DEFINING module (never a name already
    bound into this script) is what actually intercepts them.
    ``drop_collections`` is patched on the script itself because it is the
    script's own qdrant seam.
    """
    import fused_memory.config.schema as schema_mod
    import fused_memory.services.memory_service as service_mod

    _FakeMemoryService.instances = []
    monkeypatch.setattr(schema_mod, 'FusedMemoryConfig', lambda: _driver_config(tmp_path / 'recon'))
    monkeypatch.setattr(service_mod, 'MemoryService', _FakeMemoryService)
    drops = _DropRecorder()
    monkeypatch.setattr(_mod(), 'drop_collections', drops)
    return drops


def _argv(tmp_path, name: str, *extra: str) -> list[str]:
    """A small run, with BOTH artifacts pointed at throwaway paths.

    `--json-out`/`--md-out` default to `plans/e2-storage-shape-bakeoff-report.*`
    — the committed artifact that in-progress task 3560 owns.  A test that let
    them default would rewrite it on every run.
    """
    return [
        '--clusters', '2', '--distractors', '12',
        '--project-suffix', f'utest_{name}',
        '--json-out', str(tmp_path / f'{name}.json'),
        '--md-out', str(tmp_path / f'{name}.md'),
        *extra,
    ]


#: Every class that reads `cli_legs` carries this group AND
#: `@pytest.mark.timeout(540)`.  The group puts them on one xdist worker, so
#: the three legs, and the warm-up the process's first `main()` pays, are paid
#: once rather than once per worker `--dist loadgroup` scatters them to.  The
#: timeout covers whichever reader requests `cli_legs` first on that worker,
#: which records all three legs: the first in collection order in a full-file
#: run, but any of them under `-k` or a node-id selection; and
#: `test_a_replay_survives_a_registry_edit_e2_does_not_read` runs two legs of
#: its own under it.  It overrides verify's --timeout=300, sized per
#: plans/pytest-per-test-timeout-measurement-2026-09-17.md.
_ON_THE_RECORDING_WORKER = pytest.mark.xdist_group('bake_off_fetch_cache_recorded_legs')


@dataclasses.dataclass(frozen=True)
class _CliLegs:
    """Three doubled `main()` legs over one cache: plain, live (dumping), replay."""

    plain_report: str
    live_report: str
    replay_report: str
    cache_text: str
    cache_path: Path
    replay_services_constructed: int
    replay_drop_calls: tuple[tuple[str, ...], ...]
    replay_cache_reads: tuple[str, ...]
    lease_dirs: tuple[Path, ...]


def _record_cli_legs(directory: Path) -> _CliLegs:
    mod = _mod()
    cache = directory / 'cache.json'
    reaper = mod.load_cleanup_script()
    with lease_isolated_monkeypatch(reaper, directory / 'leases') as (mp, lease_dirs):
        _install_driver_doubles(mp, directory)
        assert mod.main(_argv(directory, 'plain')) == 0

        _install_driver_doubles(mp, directory)
        assert mod.main(_argv(directory, 'live', '--dump-fetches', str(cache))) == 0

        # The counter goes in AFTER the live leg: only the REPLAY's parses
        # are being measured.
        drops = _install_driver_doubles(mp, directory)
        reads = _count_cache_reads(mp, mod)
        assert mod.main(_argv(directory, 'replay', '--replay-fetches', str(cache))) == 0
        replay_services_constructed = len(_FakeMemoryService.instances)
        replay_drop_calls = tuple(tuple(call) for call in drops.calls)

    def report(name: str) -> str:
        return (directory / f'{name}.json').read_text(encoding='utf-8')

    return _CliLegs(
        plain_report=report('plain'),
        live_report=report('live'),
        replay_report=report('replay'),
        cache_text=cache.read_text(encoding='utf-8'),
        cache_path=cache,
        replay_services_constructed=replay_services_constructed,
        replay_drop_calls=replay_drop_calls,
        replay_cache_reads=tuple(reads),
        lease_dirs=tuple(lease_dirs),
    )


@pytest.fixture(scope='module')
def cli_legs(tmp_path_factory) -> _CliLegs:
    """The three legs, recorded once per module; every field is immutable."""
    return _record_cli_legs(tmp_path_factory.mktemp('cli-legs'))


@pytest.mark.timeout(540)
@_ON_THE_RECORDING_WORKER
class TestTheRecordedLegs:
    """The recorded legs the CLI tests read are safe to share."""

    def test_they_held_their_leases_in_a_private_directory_never_the_machine_global_one(
        self, cli_legs, tmp_path_factory,
    ):
        """`cli_legs` is set up BEFORE the autouse, function-scoped `lease_dir`
        fixture, so a recording that did not isolate its own leases would hold
        them in the directory the live 6-hourly cron reads."""
        reaper = _mod().load_cleanup_script()
        basetemp = tmp_path_factory.getbasetemp()

        assert cli_legs.lease_dirs, 'the recording took no lease to locate'
        for lease_dir in cli_legs.lease_dirs:
            assert lease_dir != reaper.DEFAULT_LEASE_DIR
            assert lease_dir.is_relative_to(basetemp), lease_dir


class TestFetchCacheCliDefaults:
    """Both flags default to None, so `TestBuildParser` in the E2 module —
    which asserts defaults BY ATTRIBUTE, not flag-set exhaustiveness — keeps
    passing untouched, and an unflagged run behaves exactly as before."""

    def test_both_flags_default_to_none(self):
        args = _mod().build_parser().parse_args([])
        assert args.dump_fetches is None
        assert args.replay_fetches is None

    def test_dump_and_replay_together_is_rejected_by_name(self, tmp_path, capsys):
        """Silently preferring one would make the run's provenance a coin
        flip: the operator cannot tell from the artifact whether the numbers
        were measured or replayed."""
        mod = _mod()
        cache = tmp_path / 'cache.json'
        code = mod.main(_argv(
            tmp_path, 'both',
            '--dump-fetches', str(cache), '--replay-fetches', str(cache),
        ))
        assert code != 0
        combined = capsys.readouterr()
        message = combined.err + combined.out
        assert '--dump-fetches' in message
        assert '--replay-fetches' in message


@pytest.mark.timeout(540)
@_ON_THE_RECORDING_WORKER
class TestDumpFetchesFlag:
    """`--dump-fetches` is additive: it writes the cache and changes nothing."""

    def test_a_dumping_run_writes_the_cache_and_the_identical_report(self, cli_legs):
        plain = json.loads(cli_legs.plain_report)
        dumped = json.loads(cli_legs.live_report)

        assert cli_legs.cache_path.exists()
        # The measurement is untouched by the act of recording it.
        assert dumped['arms'] == plain['arms']
        assert dumped['audit_recall'] == plain['audit_recall']

    def test_the_dump_covers_every_shape_and_carries_its_fingerprint(self, cli_legs):
        mod = _mod()

        doc = json.loads(cli_legs.cache_text)
        # A default run is probe-ON, so the dump covers the three read arms
        # PLUS one pass per regrowth mode -- each seeded over its own injected
        # corpus, so each needs its own fingerprint or a replay could silently
        # serve one mode's fetches for the other.
        expected = set(mod.ARM_SHAPES) | {
            mod.regrowth_pass_key(mode) for mode in mod.REGROWTH_MODES}
        assert set(doc['arms']) == expected
        assert set(doc['provenance']['corpus_fingerprints']) == expected
        # The live-only values, taken from the run rather than defaulted.
        assert doc['provenance']['embedder_model'] == 'text-embedding-3-small'
        assert doc['provenance']['search_limit'] == mod.DEFAULT_SEARCH_LIMIT
        assert isinstance(doc['provenance']['guard_threshold'], float)


def _reword_an_e1_only_entry(registry: dict) -> None:
    """The task-4856 shape of edit: an entry E2 never loads."""
    entry = next(
        e for e in registry['entries'] if e.get('derived_from') != 'curator_gate'
    )
    entry['phrasings'][0]['text'] += ' (reworded)'


def _rekey_a_curator_gate_canonical(registry: dict) -> None:
    """The task-6094 shape of edit: a curator_gate entry's canonical moves,
    its topic and cluster id do not."""
    entry = next(
        e for e in registry['entries'] if e.get('derived_from') == 'curator_gate'
    )
    new_hash = '0123456789abcdef'
    assert entry['canonical']['content_hash'] != new_hash
    entry['canonical']['content_hash'] = new_hash
    entry['canonical']['last_known_id'] = '00000000-0000-4000-8000-000000006092'
    for pair in entry['supersedes_pairs']:
        pair['successor_hash'] = new_hash


def _recorded_cache_in(tmp_path: Path, cli_legs: _CliLegs) -> Path:
    """A private copy of the recorded live leg's cache, for a test to mutate."""
    cache = tmp_path / 'cache.json'
    cache.write_text(cli_legs.cache_text, encoding='utf-8')
    return cache


@pytest.mark.timeout(540)
@_ON_THE_RECORDING_WORKER
class TestReplayFetchesFlag:
    """`--replay-fetches` must touch NOTHING. Not fewer calls — none."""

    def test_a_replayed_run_makes_zero_backend_calls(self, cli_legs):
        # No MemoryService was even CONSTRUCTED — so no durable write queue
        # was recovered, no config was deep-copied and repointed, and no
        # embedder was resolved.
        assert cli_legs.replay_services_constructed == 0
        # And no collection was created or dropped: a replay that reaped
        # collections could destroy a concurrent live run's arms.
        assert cli_legs.replay_drop_calls == ()

    def test_the_replayed_measurement_is_identical_to_the_live_one(self, cli_legs):
        live = json.loads(cli_legs.live_report)
        replayed = json.loads(cli_legs.replay_report)

        assert replayed['arms'] == live['arms']
        assert replayed['audit_recall'] == live['audit_recall']
        for key in ('token_estimator', 'guard_threshold', 'embedder_model',
                    'search_limit', 'distractor_slab_size', 'clusters_measured',
                    'queries_measured', 'guard_probes_measured', 'fixtures'):
            assert replayed['protocol'][key] == live['protocol'][key], key

    def test_the_replayed_regrowth_block_and_its_descriptor_agree_with_live(
        self, cli_legs,
    ):
        """`_replay_bake_off` claims the block "must come out byte-identical
        to the live one" — asserted here rather than left as a docstring.

        The DESCRIPTOR travels with it.  The two paths once decided
        `regrowth_probed` from different values (the live one from the
        `regrowth` flag, the replay from whether a block was built), so a run
        whose cluster subset retained no injected topic published `true` live
        and `false` on a replay of its own cache — a contradiction about
        probe coverage, which is the ONE thing this descriptor exists to
        state outright.
        """
        live = json.loads(cli_legs.live_report)
        replayed = json.loads(cli_legs.replay_report)

        assert live['regrowth'] is not None
        assert replayed['regrowth'] == live['regrowth']
        for key in ('regrowth_probed', 'regrowth_injections_measured'):
            assert replayed['protocol'][key] == live['protocol'][key], key

    def test_the_replayed_report_discloses_that_it_was_replayed(self, cli_legs):
        """The ONE way a replayed report must differ from a live one.

        Every measured cell is identical — that is the point of the cache —
        so nothing in the arms can tell a reader which they are holding. The
        protocol block therefore says so outright, and `collections` is empty
        because a replay created none: reporting the names it *would* have
        used would be exactly the kind of unmeasured number this task forbids.
        """
        live = json.loads(cli_legs.live_report)
        replayed = json.loads(cli_legs.replay_report)

        assert live['protocol']['replayed_from'] is None
        assert live['protocol']['collections']

        assert replayed['protocol']['replayed_from'] == str(cli_legs.cache_path)
        assert replayed['protocol']['collections'] == []

    def test_a_replay_against_drifted_fixtures_exits_nonzero(
        self, tmp_path, monkeypatch, cli_legs,
    ):
        """The refusal has to survive the CLI, not just the loader: a stale
        cache that exits 0 has published a stale ranking as a measurement."""
        mod = _mod()
        cache = _recorded_cache_in(tmp_path, cli_legs)

        doc = json.loads(cache.read_text(encoding='utf-8'))
        doc['provenance']['corpus_fingerprints']['c_peers'] = 'deadbeef' * 8
        cache.write_text(json.dumps(doc), encoding='utf-8')

        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'replay', '--replay-fetches', str(cache),
        )) != 0
        # And NO artifact was written from the refused run.
        assert not (tmp_path / 'replay.json').exists()

    def test_a_replay_against_an_edited_query_set_exits_nonzero(
        self, tmp_path, monkeypatch, cli_legs,
    ):
        """The digest guard, wired rather than merely available.

        The corpus fingerprint cannot catch this one: `materialize_arm` takes
        no queries, so a query-set edit leaves every fingerprint intact and
        the replay would publish rankings fetched against text that is no
        longer in the tree.
        """
        mod = _mod()
        cache = _recorded_cache_in(tmp_path, cli_legs)

        doc = json.loads(cache.read_text(encoding='utf-8'))
        row = next(
            r for r in doc['provenance']['fixtures']
            if r['path'].endswith('e2_query_set.jsonl')
        )
        row['sha256'] = 'deadbeef' * 8
        cache.write_text(json.dumps(doc), encoding='utf-8')

        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'replay', '--replay-fetches', str(cache),
        )) != 0
        assert not (tmp_path / 'replay.json').exists()

    @pytest.mark.parametrize(
        'edit', [_reword_an_e1_only_entry, _rekey_a_curator_gate_canonical],
        ids=lambda edit: edit.__name__,
    )
    def test_a_replay_survives_a_registry_edit_e2_does_not_read(
        self, tmp_path, monkeypatch, edit,
    ):
        """E1 owns the registry, so its edits must not invalidate E2's cache
        unless they move what E2 materializes (pinned by the converse in
        `TestTheRegistryIsPinnedByTheCorpusNotItsBytes`)."""
        mod = _mod()
        cache = tmp_path / 'cache.json'
        registry = _fixture_copy(tmp_path, mod.DEFAULT_REGISTRY_PATH.name)
        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'live', '--registry', str(registry),
            '--dump-fetches', str(cache),
        )) == 0
        live = json.loads((tmp_path / 'live.json').read_text(encoding='utf-8'))
        dumped = json.loads(cache.read_text(encoding='utf-8'))
        assert [
            row for row in dumped['provenance']['fixtures']
            if row['path'].endswith(registry.name)
        ] == []

        sha_before = hashlib.sha256(registry.read_bytes()).hexdigest()
        topics_before = {
            cid: t.topic for cid, t in mod.load_registry_topics(registry).items()
        }
        doc = json.loads(registry.read_text(encoding='utf-8'))
        edit(doc)
        _write_registry(registry, doc)
        # The premise: the bytes moved, the slugs E2 reads did not.
        assert hashlib.sha256(registry.read_bytes()).hexdigest() != sha_before
        assert {
            cid: t.topic for cid, t in mod.load_registry_topics(registry).items()
        } == topics_before

        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'replay', '--registry', str(registry),
            '--replay-fetches', str(cache),
        )) == 0
        replayed = json.loads((tmp_path / 'replay.json').read_text(encoding='utf-8'))
        assert replayed['arms'] == live['arms']

    @staticmethod
    def _delete_probe_cluster(cache, shape_keys) -> str:
        """Drop one probe cluster from every named arm, and say which.

        Uniformly across *shape_keys* rather than from one arm, so the
        refusal cannot be attributed to a per-shape fingerprint mismatch —
        the corpus is untouched, only the cached probes half is short.
        """
        doc = json.loads(cache.read_text(encoding='utf-8'))
        cluster_id = next(iter(doc['arms'][shape_keys[0]]['probes']))
        for key in shape_keys:
            del doc['arms'][key]['probes'][cluster_id]
        cache.write_text(json.dumps(doc), encoding='utf-8')
        return cluster_id

    def test_a_replay_against_a_cache_missing_a_probe_cluster_exits_three(
        self, tmp_path, monkeypatch, capsys, cli_legs,
    ):
        """Exactly 3, and NAMED — not merely "something raised".

        `measure_arm` indexes `fetched['probes'][cluster_id]` bare, so an
        unguarded truncation of the probes half leaves `main` on a `KeyError`
        raised from inside the metric code: not the documented
        `FetchCacheError` -> exit-3 contract, and a message naming neither
        the cache nor how to re-dump it.
        """
        mod = _mod()
        cache = _recorded_cache_in(tmp_path, cli_legs)

        cluster_id = self._delete_probe_cluster(cache, list(mod.ARM_SHAPES))

        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'replay', '--replay-fetches', str(cache),
        )) == 3
        message = capsys.readouterr().err
        assert 'fetch cache error:' in message
        assert cluster_id in message
        # And NO artifact was written from the refused run.
        assert not (tmp_path / 'replay.json').exists()

    def test_a_replay_whose_regrowth_pass_is_missing_a_probe_cluster_exits_three(
        self, tmp_path, monkeypatch, capsys, cli_legs,
    ):
        """The regrowth pass needs its OWN coverage.

        `measure_regrowth_arms` forwards the same `probes` list into
        `measure_arm`, so the second `load_fetches` call site has the
        identical bare-index failure.  Truncating only the regrowth pass keys
        — leaving every `ARM_SHAPES` block intact — is what makes a fix that
        wires only the first call site fail here instead of looking complete.
        """
        mod = _mod()
        cache = _recorded_cache_in(tmp_path, cli_legs)

        cluster_id = self._delete_probe_cluster(
            cache, [mod.regrowth_pass_key(mode) for mode in mod.REGROWTH_MODES],
        )

        _install_driver_doubles(monkeypatch, tmp_path)
        assert mod.main(_argv(
            tmp_path, 'replay', '--replay-fetches', str(cache),
        )) == 3
        message = capsys.readouterr().err
        assert 'fetch cache error:' in message
        assert cluster_id in message
        assert not (tmp_path / 'replay.json').exists()

    def test_a_replay_reads_the_cache_document_exactly_once(self, cli_legs):
        """EXACTLY once, not "fewer than before".

        A `<= 2` assertion would still pass a fix that removed only one of
        the redundant reads, and the point of the item is that the 32k-line
        document is decoded once and threaded.
        """
        reads = cli_legs.replay_cache_reads
        assert len(reads) == 1, reads


# ===========================================================================
# step-21 — the ONE live end-to-end pass
# ===========================================================================
#
# Everything above is pure: the doubles prove the WIRING is right, but they
# cannot prove the cache replays a ranking a real embedder and a real Qdrant
# produced.  That is what this one test does, on a 2-cluster subset — the
# same shape as the E2 module's single live test
# (test_bake_off_storage_shape.py:5666).
#
# Markers PER-TEST, never a module `pytestmark`: `addopts = -m 'not
# integration'` would otherwise deselect every pure test in this file from
# the merge lane along with this one.


class _RefusesToBeConstructed:
    """A tripwire, not a double.

    On the replay path a ``MemoryService`` must never come into existence:
    constructing one recovers a durable write queue and resolves an embedder,
    both of which a "pure computation over a committed file" does not do.  A
    recording double would let that pass and be caught only if some later
    assertion happened to look at its call list.
    """

    def __init__(self, *args, **kwargs):
        raise AssertionError(
            'the replay path constructed a MemoryService — a replay must '
            'touch no backend at all, not merely make fewer calls'
        )


@pytest.mark.integration
@pytest.mark.timeout(600)
@qdrant_skipif()
@pytest.mark.skipif(
    not os.environ.get('OPENAI_API_KEY'),
    reason='the seeding half of this round trip needs a real embedder',
)
def test_a_live_dump_replays_offline_and_agrees_cell_for_cell(
    tmp_path, monkeypatch, worker_id,
):
    """Seed for real, dump, then replay with every backend seam booby-trapped.

    The two reports must agree on every measured cell — that agreement is the
    entire warrant for item (0): if a replayed table can differ from the live
    one it was dumped from, then every read-side arm scored off the cache is
    scored against a fiction.

    Deliberately NOT asserting any metric VALUE (G6): what is pinned is that
    live and replayed agree, and that the replay acquired nothing.
    """
    from qdrant_client import QdrantClient

    mod = _mod()
    cache = tmp_path / 'live_cache.json'
    suffix = f'fetchcache_{worker_id}'
    collections = set(mod.ephemeral_collections(suffix=suffix).values())

    live_argv = [
        '--clusters', '2', '--distractors', '12',
        '--project-suffix', suffix,
        '--json-out', str(tmp_path / 'live.json'),
        '--md-out', str(tmp_path / 'live.md'),
        '--dump-fetches', str(cache),
    ]
    assert mod.main(live_argv) == 0
    live = json.loads((tmp_path / 'live.json').read_text(encoding='utf-8'))
    assert cache.exists()

    # The teardown half: a live run that leaves collections behind would make
    # the replay below read a corpus the next run also sees.
    client = QdrantClient(url=QDRANT_URL, timeout=10)
    try:
        surviving = {col.name for col in client.get_collections().collections}
    finally:
        client.close()
    assert surviving.isdisjoint(collections)

    # Now booby-trap every seam the live path reached through, and replay.
    import fused_memory.services.memory_service as service_mod

    monkeypatch.setattr(service_mod, 'MemoryService', _RefusesToBeConstructed)
    dropped = _DropRecorder()
    monkeypatch.setattr(mod, 'drop_collections', dropped)

    replay_argv = [
        '--clusters', '2', '--distractors', '12',
        '--project-suffix', suffix,
        '--json-out', str(tmp_path / 'replay.json'),
        '--md-out', str(tmp_path / 'replay.md'),
        '--replay-fetches', str(cache),
    ]
    assert mod.main(replay_argv) == 0
    replayed = json.loads((tmp_path / 'replay.json').read_text(encoding='utf-8'))

    # Nothing was created, and — the one that could damage a concurrent live
    # run — nothing was dropped.
    assert dropped.calls == []

    assert replayed['arms'] == live['arms']
    assert replayed['audit_recall'] == live['audit_recall']
    for key in ('token_estimator', 'guard_threshold', 'embedder_model',
                'search_limit', 'distractor_slab_size', 'clusters_measured',
                'queries_measured', 'guard_probes_measured', 'fixtures'):
        assert replayed['protocol'][key] == live['protocol'][key], key

    # The one honest difference, live vs. replayed.
    assert live['protocol']['replayed_from'] is None
    assert replayed['protocol']['replayed_from'] == str(cache)
