"""Per-test recordings: shards read at the boundary, a green module's tests
recorded into the registry, and when a recording is still live (task 5656)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import df_verify_cache_plugin as plugin
import pytest
from _git_fixtures import RepoSeed, seed_repo
from _orch_helpers import git_env_with_ceiling
from _verify_cache_plugin_fixture import (
    RECORD_FIXTURE_FILES,
    RECORD_FIXTURE_TEST_FILE,
    SESSION_FIXTURE_FILES,
    PluginRepo,
    record_env,
)

from orchestrator.verify_cache import keys, recording, registry, toolchain, tree_objects
from orchestrator.verify_cmd import parse_config_command
from orchestrator.verify_plan import PlannedRun, ScopeKind

pytestmark = pytest.mark.medium

_NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
_SHA = 's' * 40
_TOOLCHAIN = toolchain.ToolchainFingerprint(
    role='merge',
    interpreter='CPython 3.13.9',
    uv_lock_blob='l' * 40,
    tool_versions=(),
    verify_env=(('DF_VERIFY_ROLE', 'merge'),),
    preprovision_command='uv sync --all-packages',
    orchestrator_code='c' * 40,
)

_TEST_FILE = 'alpha/tests/test_alpha.py'
_CONFTESTS = ('alpha/tests/conftest.py', 'conftest.py')
_CODE = 'alpha/src/alpha/a.py'
_DATA = 'plans/x.yaml'
_SEED = RepoSeed(
    files=(
        ('conftest.py', '\n'),
        ('alpha/tests/conftest.py', '\n'),
        (_TEST_FILE, 'def test_a():\n    pass\n'),
        (_CODE, 'A = 1\n'),
        (_DATA, 'x: 1\n'),
    ),
    message='recording fixture',
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', *args], cwd=repo, env=git_env_with_ceiling(repo),
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _registry(path: Path) -> registry.Registry:
    return registry.Registry(path, clock=lambda: _NOW)


@pytest.fixture
def store(tmp_path: Path) -> registry.Registry:
    return _registry(tmp_path / 'verify_cache.db')


def _shard_test(name: str = 't1', **changed: Any) -> dict[str, Any]:
    """One test of a shard, in the shape df_verify_cache_plugin.py::shard_document writes."""
    return {
        'nodeid': f'tests/test_x.py::{name}',
        'test_file': 'tests/test_x.py',
        'conftests': ['conftest.py', 'tests/conftest.py'],
        'covered': ['pkg/a.py', 'tests/test_x.py'],
        'reads': ['plans/x.yaml'],
        'unkeyable': [],
        'repo_state': False,
        'outcome': 'passed',
        **changed,
    }


#: A top-level shard field _write_shard leaves out.
_ABSENT_FIELD = object()


def _write_shard(
    record_dir: Path, name: str, tests: list[dict[str, Any]], *,
    session_reads: tuple[str, ...] = (), import_time: tuple[str, ...] = (), session_unkeyable: tuple[str, ...] = (),
    shard_format: object = plugin.SHARD_FORMAT, top: Mapping[str, object] | None = None,
) -> Path:
    """A shard in the shape df_verify_cache_plugin.py::shard_document writes; *top*
    overrides top-level fields, and _ABSENT_FIELD leaves one out."""
    document = {
        'format': shard_format,
        'session_reads': list(session_reads),
        'import_time': list(import_time),
        'session_unkeyable': list(session_unkeyable),
        'tests': tests,
        **(top or {}),
    }
    record_dir.mkdir(parents=True, exist_ok=True)
    path = record_dir / f'shard-{name}.json'
    path.write_text(json.dumps({key: value for key, value in document.items() if value is not _ABSENT_FIELD}))
    return path


class TestReadShards:
    def test_every_shard_merges_into_typed_observations(self, tmp_path):
        _write_shard(tmp_path, 'gw0-1', [_shard_test('t2', outcome='skipped')])
        _write_shard(tmp_path, 'gw1-2', [_shard_test('t1', unkeyable=['subprocess /r: git'], repo_state=True)])

        observed = recording.read_shards(tmp_path)

        assert observed == (
            recording.TestObservation(
                nodeid='tests/test_x.py::t1',
                test_file='tests/test_x.py',
                conftests=('conftest.py', 'tests/conftest.py'),
                covered=('pkg/a.py', 'tests/test_x.py'),
                reads=('plans/x.yaml',),
                unkeyable=('subprocess /r: git',),
                repo_state=True,
                outcome='passed',
                import_time=(),
            ),
            recording.TestObservation(
                nodeid='tests/test_x.py::t2',
                test_file='tests/test_x.py',
                conftests=('conftest.py', 'tests/conftest.py'),
                covered=('pkg/a.py', 'tests/test_x.py'),
                reads=('plans/x.yaml',),
                unkeyable=(),
                repo_state=False,
                outcome='skipped',
                import_time=(),
            ),
        )

    def test_a_shards_session_reads_join_each_of_its_tests_reads(self, tmp_path):
        _write_shard(tmp_path, 'main-1', [_shard_test()], session_reads=('pytest.ini', 'df_verify_cache_plugin.py'))

        (observed,) = recording.read_shards(tmp_path)

        assert observed.reads == ('df_verify_cache_plugin.py', 'plans/x.yaml', 'pytest.ini')

    def test_a_shards_import_time_lands_sorted_and_unique_on_each_of_its_tests(self, tmp_path):
        _write_shard(
            tmp_path, 'main-1', [_shard_test('t1'), _shard_test('t2')],
            import_time=('pkg/b.py', 'pkg/a.py', 'pkg/b.py'),
        )

        observed = recording.read_shards(tmp_path)

        assert [observation.import_time for observation in observed] == [('pkg/a.py', 'pkg/b.py')] * 2

    def test_a_shards_session_unkeyable_joins_each_of_its_tests_unkeyable(self, tmp_path):
        _write_shard(
            tmp_path, 'main-1', [_shard_test('t1', unkeyable=['subprocess /r: git']), _shard_test('t2')],
            session_unkeyable=('import of untracked repository file pkg/u.py',),
        )

        observed = recording.read_shards(tmp_path)

        assert [observation.unkeyable for observation in observed] == [
            ('import of untracked repository file pkg/u.py', 'subprocess /r: git'),
            ('import of untracked repository file pkg/u.py',),
        ]

    def test_a_format_1_shard_is_refused_naming_the_format(self, tmp_path):
        path = _write_shard(tmp_path, 'main-1', [_shard_test()], shard_format=1)

        with pytest.raises(recording.RecordingError) as raised:
            recording.read_shards(tmp_path)

        assert path.name in str(raised.value)
        assert 'format is 1' in str(raised.value)

    def test_an_empty_record_dir_has_no_observations(self, tmp_path):
        assert recording.read_shards(tmp_path) == ()

    def test_a_file_that_is_not_a_shard_is_ignored(self, tmp_path):
        (tmp_path / '.shard-main-1.json.x.tmp').write_text('{')

        assert recording.read_shards(tmp_path) == ()

    @pytest.mark.parametrize(('shard', 'named'), [
        ({'shard_format': plugin.SHARD_FORMAT + 1}, 'format'),
        ({'tests': [{k: v for k, v in _shard_test().items() if k != 'outcome'}]}, 'outcome'),
        ({'tests': [_shard_test(repo_state='yes')]}, 'repo_state'),
        ({'tests': [_shard_test(covered=['pkg/a.py', 3])]}, 'covered'),
        ({'tests': [_shard_test(outcome='xpassed')]}, 'outcome'),
        ({'tests': [_shard_test(nodeid='tests/test_x.py')]}, 'nodeid'),
        ({'tests': {'nodeid': 'tests/test_x.py::t1'}}, 'tests'),
        ({'top': {'import_time': _ABSENT_FIELD}}, 'import_time'),
        ({'top': {'import_time': 'pkg/a.py'}}, 'import_time'),
        ({'top': {'session_unkeyable': _ABSENT_FIELD}}, 'session_unkeyable'),
        ({'top': {'session_unkeyable': [3]}}, 'session_unkeyable'),
    ])
    def test_a_malformed_shard_is_refused_naming_its_file_and_field(self, tmp_path, shard, named):
        options = {'shard_format': shard.get('shard_format', plugin.SHARD_FORMAT), 'top': shard.get('top')}
        path = _write_shard(tmp_path, 'main-1', shard.get('tests', [_shard_test()]), **options)

        with pytest.raises(recording.RecordingError) as raised:
            recording.read_shards(tmp_path)

        assert path.name in str(raised.value)
        assert named in str(raised.value)

    def test_a_shard_that_is_not_json_is_refused_naming_its_file(self, tmp_path):
        (tmp_path / 'shard-main-1.json').write_text('{"format": 1,')

        with pytest.raises(recording.RecordingError, match='shard-main-1.json'):
            recording.read_shards(tmp_path)

    def test_a_nodeid_in_two_shards_is_refused_naming_it_and_both_files(self, tmp_path):
        _write_shard(tmp_path, 'gw0-1', [_shard_test('t1')])
        _write_shard(tmp_path, 'gw1-2', [_shard_test('t1')])

        with pytest.raises(recording.RecordingError) as raised:
            recording.read_shards(tmp_path)

        message = str(raised.value)
        assert 'tests/test_x.py::t1' in message
        assert 'shard-gw0-1.json' in message and 'shard-gw1-2.json' in message


def _observation(name: str = 'test_a', **changed: Any) -> recording.TestObservation:
    base: dict[str, Any] = {
        'nodeid': f'{_TEST_FILE}::{name}',
        'test_file': _TEST_FILE,
        'conftests': _CONFTESTS,
        'covered': (_CODE, _TEST_FILE),
        'reads': (_DATA,),
        'unkeyable': (),
        'repo_state': False,
        'outcome': 'passed',
        'import_time': (),
    }
    return recording.TestObservation(**{**base, **changed})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return seed_repo(tmp_path / 'repo', _SEED)


@pytest.fixture
def tree(repo: Path) -> str:
    return _git(repo, 'rev-parse', 'HEAD^{tree}')


async def _record(
    store: registry.Registry, repo: Path, tree: str, *observations: recording.TestObservation,
) -> recording.RecordOutcome:
    return await recording.record_module(
        store, repo, tree, 'alpha', observations, environment=_TOOLCHAIN, sha=_SHA,
    )


class TestRecordModule:
    @pytest.mark.asyncio
    async def test_a_recordable_test_pins_its_file_and_conftests_by_their_blob_oids(self, store, repo, tree):
        outcome = await _record(store, repo, tree, _observation())

        recorded = (await store.test_recordings('alpha'))[f'{_TEST_FILE}::test_a']
        assert outcome.recorded == 1
        assert recorded.inputs.test_file == (_TEST_FILE, _git(repo, 'rev-parse', f'{tree}:{_TEST_FILE}'))
        assert recorded.inputs.conftest_chain == tuple(
            (path, _git(repo, 'rev-parse', f'{tree}:{path}')) for path in _CONFTESTS
        )

    @pytest.mark.asyncio
    async def test_its_reads_are_the_covered_files_and_observed_reads_less_the_pinned_files(self, store, repo, tree):
        await _record(store, repo, tree, _observation(covered=(_CODE, _TEST_FILE, 'conftest.py')))

        recorded = (await store.test_recordings('alpha'))[f'{_TEST_FILE}::test_a']
        assert recorded.inputs.reads == (_CODE, _DATA)

    @pytest.mark.asyncio
    async def test_its_import_time_is_the_import_set_less_its_covered_read_and_pinned_files(self, store, repo, tree):
        imported = tuple(sorted({_CODE, 'alpha/src/alpha/b.py', 'conftest.py', _TEST_FILE, _DATA}))

        await _record(store, repo, tree, _observation(import_time=imported))

        recorded = (await store.test_recordings('alpha'))[f'{_TEST_FILE}::test_a']
        assert recorded.inputs.import_time == ('alpha/src/alpha/b.py',)

    @pytest.mark.asyncio
    async def test_a_test_of_a_shard_with_a_session_unkeyable_entry_is_refused_unkeyable(self, store, repo, tree, tmp_path):
        reason = 'import of untracked repository file pkg/u.py'
        _write_shard(tmp_path / 'record', 'main-1', [_shard_test()], session_unkeyable=(reason,))

        outcome = await _record(store, repo, tree, *recording.read_shards(tmp_path / 'record'))

        (refused,) = outcome.refused
        assert refused.kind is recording.RefusalKind.UNKEYABLE
        assert reason in refused.reason

    @pytest.mark.asyncio
    async def test_it_carries_the_interpreter_and_uv_lock_it_ran_under(self, store, repo, tree):
        await _record(store, repo, tree, _observation())

        recorded = (await store.test_recordings('alpha'))[f'{_TEST_FILE}::test_a']
        assert (recorded.interpreter, recorded.uv_lock_blob, recorded.sha) == (
            _TOOLCHAIN.interpreter, _TOOLCHAIN.uv_lock_blob, _SHA,
        )

    @pytest.mark.asyncio
    async def test_an_observed_read_the_tree_does_not_hold_is_recorded_as_a_read(self, store, repo, tree):
        await _record(store, repo, tree, _observation(reads=('plans/absent.yaml',)))

        recorded = (await store.test_recordings('alpha'))[f'{_TEST_FILE}::test_a']
        assert 'plans/absent.yaml' in recorded.inputs.reads

    @pytest.mark.parametrize(('changed', 'kind', 'named'), [
        ({'outcome': 'failed'}, recording.RefusalKind.FAILED, 'failed'),
        ({'outcome': 'skipped'}, recording.RefusalKind.SKIPPED, 'skipped'),
        ({'repo_state': True}, recording.RefusalKind.REPO_STATE, 'repo_state'),
        ({'unkeyable': ('subprocess /r: git rev-parse',)}, recording.RefusalKind.UNKEYABLE, 'subprocess /r: git rev-parse'),
        ({'test_file': 'alpha/tests/test_gone.py'}, recording.RefusalKind.ABSENT, 'alpha/tests/test_gone.py'),
        ({'conftests': ('alpha/tests/gone/conftest.py', 'conftest.py')}, recording.RefusalKind.ABSENT, 'alpha/tests/gone/conftest.py'),
        ({'covered': ('alpha/src/alpha/generated.py',)}, recording.RefusalKind.ABSENT, 'alpha/src/alpha/generated.py'),
    ])
    @pytest.mark.asyncio
    async def test_an_unrecordable_test_is_refused_with_its_reason(self, store, repo, tree, changed, kind, named):
        observed = _observation(**changed)

        outcome = await _record(store, repo, tree, observed)

        assert outcome.recorded == 0
        (refused,) = outcome.refused
        assert (refused.nodeid, refused.kind) == (observed.nodeid, kind)
        assert named in refused.reason
        assert await store.test_recordings('alpha') == {}

    @pytest.mark.asyncio
    async def test_the_outcome_counts_refusals_by_reason_and_lists_the_unkeyable_tests(self, store, repo, tree):
        outcome = await _record(
            store, repo, tree,
            _observation('test_a'),
            _observation('test_b', outcome='skipped'),
            _observation('test_c', outcome='skipped'),
            _observation('test_d', unkeyable=('connect 10.0.0.1:80',)),
        )

        assert outcome.recorded == 1
        assert outcome.by_reason == {recording.RefusalKind.SKIPPED: 2, recording.RefusalKind.UNKEYABLE: 1}
        assert [(refused.nodeid, refused.reason) for refused in outcome.unkeyable] == [
            (f'{_TEST_FILE}::test_d', 'unkeyable input: connect 10.0.0.1:80'),
        ]

    @pytest.mark.asyncio
    async def test_a_second_call_replaces_the_modules_earlier_recordings(self, store, repo, tree):
        await _record(store, repo, tree, _observation('test_a'), _observation('test_b'))

        await _record(store, repo, tree, _observation('test_b'), _observation('test_a', repo_state=True))

        assert set(await store.test_recordings('alpha')) == {f'{_TEST_FILE}::test_b'}

    def test_an_observation_with_an_unknown_outcome_or_no_test_in_its_nodeid_is_refused(self):
        with pytest.raises(ValueError, match='outcome'):
            _observation(outcome='xpassed')
        with pytest.raises(ValueError, match='nodeid'):
            _observation(nodeid=_TEST_FILE)


def _stored(recorded_at: datetime, **changed: Any) -> registry.TestRecording:
    base: dict[str, Any] = {
        'module': 'alpha',
        'nodeid': f'{_TEST_FILE}::test_a',
        'inputs': keys.RecordedInputs((_TEST_FILE, 'f' * 40), (('conftest.py', 'c' * 40),), (_CODE,), ()),
        'interpreter': _TOOLCHAIN.interpreter,
        'uv_lock_blob': _TOOLCHAIN.uv_lock_blob,
        'sha': _SHA,
        'recorded_at': recorded_at,
    }
    return registry.TestRecording(**{**base, **changed})


class TestLiveness:
    def test_a_recording_29_days_old_under_the_same_toolchain_is_live(self):
        stored = _stored(_NOW - timedelta(days=29))

        live = recording.liveness(stored, _TOOLCHAIN, _NOW)

        assert live == recording.RecordingLiveness(stored.inputs, None)

    def test_a_recording_31_days_old_is_dead_naming_its_age_and_the_limit(self):
        live = recording.liveness(_stored(_NOW - timedelta(days=31)), _TOOLCHAIN, _NOW)

        assert live.inputs is None
        assert live.reason is not None
        assert '31 days' in live.reason and 'RECORDING_MAX_AGE' in live.reason

    @pytest.mark.parametrize('field', ['interpreter', 'uv_lock_blob'])
    def test_a_recording_under_another_toolchain_is_dead_naming_the_field(self, field):
        stored = _stored(_NOW - timedelta(days=1), **{field: 'other'})

        live = recording.liveness(stored, _TOOLCHAIN, _NOW)

        assert live.inputs is None
        assert live.reason is not None and field in live.reason

    @pytest.mark.parametrize(('inputs', 'reason'), [(None, None), (_stored(_NOW).inputs, 'stale')])
    def test_liveness_is_inputs_or_a_reason_never_both_or_neither(self, inputs, reason):
        with pytest.raises(ValueError, match='inputs'):
            recording.RecordingLiveness(inputs, reason)


_T = f'{RECORD_FIXTURE_TEST_FILE}::test_t'
_RUN = PlannedRun('tests', parse_config_command('pytest tests -q'), ScopeKind.FULL_SUITE, 'pytest: full suite')


@dataclass(frozen=True)
class _RoundTrip:
    """One record-mode session of a plugin fixture repository's tests, and the
    tree of its base commit and of each later edit, by name."""

    repo: Path
    observations: tuple[recording.TestObservation, ...]
    trees: Mapping[str, str]


def _round_trip(root: Path, files: Mapping[str, str], edits: Mapping[str, Mapping[str, str]]) -> _RoundTrip:
    """Record ``pytest tests`` over *files*, then commit each of *edits* in turn."""
    repo = PluginRepo.create(root / 'repo', files)
    record_dir = root / 'record'
    done = repo.run({**record_env(repo, record_dir), 'PYTHONDONTWRITEBYTECODE': '1'}, 'tests')
    assert done.returncode == 0, done.stdout + done.stderr
    trees = {'base': _git(repo.root, 'rev-parse', 'HEAD^{tree}')}
    for name, edit in edits.items():
        trees[name] = repo.commit(edit)
    return _RoundTrip(repo.root, recording.read_shards(record_dir), trees)


@pytest.fixture(scope='class')
def round_trip(tmp_path_factory: pytest.TempPathFactory) -> _RoundTrip:
    return _round_trip(tmp_path_factory.mktemp('round-trip'), RECORD_FIXTURE_FILES, {
        'code': {'pkg/a.py': 'def f():\n    return 1  # edited\n'},
        'data': {'plans/x.yaml': 'x: 2\n'},
        'source': {'pkg/src.py': RECORD_FIXTURE_FILES['pkg/src.py'].replace('return 3', 'return 3  # edited')},
        'test': {RECORD_FIXTURE_TEST_FILE: RECORD_FIXTURE_FILES[RECORD_FIXTURE_TEST_FILE] + '\n# edited\n'},
    })


async def _keys_at(round_trip: _RoundTrip, store: registry.Registry, tree_name: str) -> dict[str, str | None]:
    """Record the session against the base tree, then key each recorded test in *tree_name*."""
    await recording.record_module(
        store, round_trip.repo, round_trip.trees['base'], 'fixture', round_trip.observations,
        environment=_TOOLCHAIN, sha=_SHA,
    )
    keyed: dict[str, str | None] = {}
    for nodeid, stored in (await store.test_recordings('fixture')).items():
        live = recording.liveness(stored, _TOOLCHAIN, _NOW + timedelta(days=1))
        assert live.inputs is not None, live.reason
        tree = round_trip.trees[tree_name]
        oids = await tree_objects.keyed_ids(round_trip.repo, tree, live.inputs.paths)
        prints = await keys.read_import_prints(round_trip.repo, tree, live.inputs.import_paths)
        unit = keys.test_unit_key(nodeid, live.inputs, oids, prints, _RUN, _TOOLCHAIN)
        keyed[nodeid] = None if unit is None else unit.key
    return keyed


class TestRoundTrip:
    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_the_green_unmarked_keyable_tests_key_at_their_recorded_tree(self, round_trip, store):
        keyed = await _keys_at(round_trip, store, 'base')

        assert set(keyed) == {f'{_T}1', f'{_T}2', f'{_T}6'}
        assert None not in keyed.values()

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_unkeyable_a_marked_and_a_skipped_test_have_no_recording(self, round_trip, store):
        await _keys_at(round_trip, store, 'base')

        recorded = await store.test_recordings('fixture', nodeids=[f'{_T}3', f'{_T}4', f'{_T}5'])

        assert recorded == {}

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_a_branch_edit_to_the_test_file_ignores_the_recording(self, round_trip, store):
        assert (await _keys_at(round_trip, store, 'test'))[f'{_T}1'] is None

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_code_one_test_ran_moves_only_that_tests_key(self, round_trip, store):
        before = await _keys_at(round_trip, store, 'base')
        after = await _keys_at(round_trip, store, 'code')

        assert after[f'{_T}1'] != before[f'{_T}1']
        assert after[f'{_T}2'] == before[f'{_T}2']

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_file_one_test_read_moves_its_key(self, round_trip, store):
        before = await _keys_at(round_trip, store, 'code')
        after = await _keys_at(round_trip, store, 'data')

        assert after[f'{_T}2'] != before[f'{_T}2']
        assert after[f'{_T}1'] == before[f'{_T}1']

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_body_one_test_read_the_source_of_moves_its_key(self, round_trip, store):
        before = await _keys_at(round_trip, store, 'data')
        after = await _keys_at(round_trip, store, 'source')

        assert after[f'{_T}6'] != before[f'{_T}6']
        assert after[f'{_T}1'] == before[f'{_T}1']


_LIMIT = 'tests/test_limit.py::test_limit'
_D = 'tests/test_limit.py::test_d'
_A = 'tests/test_c.py::test_a'
_B = 'tests/test_c.py::test_b'
_C_BODY_EDITED = SESSION_FIXTURE_FILES['pkg/c.py'].replace('return 1', 'return 0 + 1')


@pytest.fixture(scope='class')
def import_round_trip(tmp_path_factory: pytest.TempPathFactory) -> _RoundTrip:
    return _round_trip(tmp_path_factory.mktemp('import-round-trip'), SESSION_FIXTURE_FILES, {
        'cbody': {'pkg/c.py': _C_BODY_EDITED},
        'limit': {'pkg/c.py': _C_BODY_EDITED.replace('LIMIT = 3', 'LIMIT = 4')},
        'dbody': {'pkg/d.py': 'def build():\n    return 2 + 3\n'},
        'yaml': {'plans/y.yaml': 'y: 2\n'},
        'zyaml': {'plans/z.yaml': 'z: 2\n'},
    })


async def _moved(round_trip: _RoundTrip, store: registry.Registry, before: str, after: str) -> dict[str, bool]:
    """Whether each test keyed in both trees has a different key in *after*."""
    keyed_before = await _keys_at(round_trip, store, before)
    keyed_after = await _keys_at(round_trip, store, after)
    assert None not in (*keyed_before.values(), *keyed_after.values()), (keyed_before, keyed_after)
    return {nodeid: keyed_after[nodeid] != keyed_before[nodeid] for nodeid in keyed_before}


class TestImportTimeRoundTrip:
    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_a_body_only_edit_to_a_function_no_test_ran_moves_no_key(self, import_round_trip, store):
        moved = await _moved(import_round_trip, store, 'base', 'cbody')

        assert (moved[_LIMIT], moved[_D]) == (False, False)

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_a_body_only_edit_to_a_function_a_shared_fixture_ran_moves_the_keys_of_the_tests_seeing_it(
        self, import_round_trip, store,
    ):
        moved = await _moved(import_round_trip, store, 'base', 'cbody')

        assert (moved[_A], moved[_B], moved[_LIMIT]) == (True, True, False)

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_file_a_shared_fixture_read_moves_only_the_keys_of_the_tests_seeing_it(
        self, import_round_trip, store,
    ):
        moved = await _moved(import_round_trip, store, 'yaml', 'zyaml')

        assert (moved[_A], moved[_LIMIT]) == (True, False)

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_the_tests_of_an_unkeyable_shared_fixture_have_no_recording(self, import_round_trip, store):
        await _keys_at(import_round_trip, store, 'base')

        nodeids = ['tests/test_shared_git.py::test_g1', 'tests/test_shared_git.py::test_g2']
        assert await store.test_recordings('fixture', nodeids=nodeids) == {}

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_module_level_line_moves_the_key_of_a_test_whose_session_imported_it(
        self, import_round_trip, store,
    ):
        assert (await _moved(import_round_trip, store, 'cbody', 'limit'))[_LIMIT]

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_function_body_that_ran_at_import_moves_every_key(self, import_round_trip, store):
        moved = await _moved(import_round_trip, store, 'limit', 'dbody')

        assert (moved[_LIMIT], moved[_D]) == (True, True)

    @pytest.mark.large
    @pytest.mark.asyncio
    async def test_an_edit_to_a_file_read_at_collection_moves_every_key(self, import_round_trip, store):
        moved = await _moved(import_round_trip, store, 'dbody', 'yaml')

        assert (moved[_LIMIT], moved[_D]) == (True, True)


_RC_PROBE = '''\
import json, runpy, sys
import coverage
runpy.run_path(sys.argv[1])
measured = coverage.Coverage.current()
print(json.dumps(None if measured is None else {
    'core': measured.get_option('run:core'), 'include': measured.get_option('run:include'),
}))
'''


class TestCoverageRc:
    def test_an_interpreter_started_under_the_rc_measures_the_tree_on_ctrace_into_the_data_dir(self, tmp_path):
        tree, data_dir, cwd = tmp_path / 'tree', tmp_path / 'data', tmp_path / 'cwd'
        for directory in (tree, cwd):
            directory.mkdir()
        (tree / 'mod.py').write_text('X = 1\n')
        rc_path = tmp_path / 'coverage.rc'
        rc_path.write_text(recording.coverage_rc(tree, data_dir))
        env = {name: value for name, value in os.environ.items() if not name.startswith(('COVERAGE_', 'COV_CORE_'))}

        done = subprocess.run(
            [sys.executable, '-c', _RC_PROBE, str(tree / 'mod.py')], cwd=cwd,
            env={**env, recording.COVERAGE_ENV: str(rc_path)}, capture_output=True, text=True, check=False,
        )

        assert done.returncode == 0, done.stderr
        measured = json.loads(done.stdout.splitlines()[-1])
        assert measured is not None, done.stdout + done.stderr
        assert measured['core'] == 'ctrace'
        assert any(pattern.startswith(str(tree)) for pattern in measured['include']), measured
        assert list(data_dir.glob('.coverage*')), sorted(tmp_path.rglob('*'))
        assert not list(cwd.glob('.coverage*'))


class TestContract:
    @pytest.mark.parametrize('name', ['RECORD_ENV', 'RECORD_DIR_ENV', 'SHARD_FORMAT', 'COVERAGE_ENV'])
    def test_the_recording_module_and_the_plugin_agree(self, name):
        assert getattr(recording, name) == getattr(plugin, name)
