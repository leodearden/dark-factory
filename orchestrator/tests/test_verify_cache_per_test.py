"""The per-test tier: deciding a module's recorded tests, the replay wire to the
plugin, and settling what the plugin reported (task 5657)."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import df_verify_cache_plugin as plugin
import pytest
import pytest_asyncio
from _git_fixtures import RepoSeed, build_repo
from _verify_cache_fixtures import (
    LOG_MODES,
    MARKERS_ENV,
    ON_MODES,
    TEST_CODE,
    WORKSPACE_SEED,
    cache_config,
    cache_module,
    clear_markers,
    commit_edit,
    head_of,
    merge_gate,
    merge_pool,
    ran_legs,
    record_run,
    task_verify,
    units_by_id,
    use_real_legs,
)
from _verify_cache_plugin_fixture import plugin_seed_files
from _verify_cache_units import (
    clean_leg,
    merge_replay,
    ran_unit,
    record_entry,
    recorded_entries,
    unit_decision,
    unit_key,
)

from orchestrator.config import VerifyCacheConfig
from orchestrator.event_store import EventStore
from orchestrator.verify import VerifyResult, is_no_verdict_summary, run_scoped_verification
from orchestrator.verify_cache import per_test, policy, recording, registry, toolchain, tree_objects
from orchestrator.verify_cache.decisions import UnitDecision
from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.policy import Decision
from orchestrator.verify_cache.recorder import (
    LegRun,
    PerTestVerdict,
    ReplayedTest,
    VerifyEvidenceRef,
    record_greens,
)
from orchestrator.verify_cache.recording import Outcome
from orchestrator.verify_cache.registry import (
    Candidate,
    Entry,
    KillSwitch,
    PolicyState,
    Registry,
    RegistryView,
)
from orchestrator.verify_cache.replay import CacheAccess
from orchestrator.verify_cmd import parse_config_command
from orchestrator.verify_evidence import (
    Leg,
    PerTestHit,
    PerTestTally,
    UnitOutcome,
    UnitTier,
    VerifySite,
    workflow_verify_event_data,
)
from orchestrator.verify_plan import PlannedRun, ScopeKind
from orchestrator.verify_runner import VerifyRunnerPool, build_merge_verify_spec

pytestmark = pytest.mark.medium

_A ='alpha/tests/test_a.py::test_t'
_TEST_RUN = PlannedRun('alpha', parse_config_command('pytest alpha/tests -q'), ScopeKind.FULL_SUITE, 'pytest: full suite')


def _key(n: int, token: str = 'a') -> UnitKey:
    return unit_key(f'test:{_A}{n}', tier=UnitTier.TEST, token=token)


def _decided(decision: Decision, n: int, evidence: int | None = None) -> UnitDecision:
    key = _key(n)
    entry = None if evidence is None else Candidate(key.unit_id, key.key, n, evidence)
    return unit_decision(decision, entry, key=key)


def _decisions() -> per_test.PerTestDecisions:
    """t1 HIT (evidence 11), t2 WOULD_HIT (evidence 12), t3 MISS, and one unkeyed recording."""
    return per_test.PerTestDecisions(
        module='alpha',
        decided=MappingProxyType({
            f'{_A}1': _decided(Decision.HIT, 1, 11),
            f'{_A}2': _decided(Decision.WOULD_HIT, 2, 12),
            f'{_A}3': _decided(Decision.MISS, 3),
        }),
        reason='keyed 3 of 4 recorded tests',
    )


def _write_verdict(scratch: Path, name: str, document: object) -> Path:
    path = scratch / f'verdict-{name}.json'
    path.write_text(json.dumps(document) if not isinstance(document, str) else document)
    return path


def _plugin_verdict(
    replayed: dict[str, tuple[str, int]], outcomes: dict[str, str], ran_unlisted: int = 0,
) -> dict[str, object]:
    """A verdict in the shape df_verify_cache_plugin.py::_ReplayPlugin writes."""
    return {
        'format': plugin.VERDICT_FORMAT,
        'replayed': [
            {'nodeid': nodeid, 'key': key, 'evidence_event_id': evidence} for nodeid, (key, evidence) in replayed.items()
        ],
        'outcomes': outcomes,
        'ran_unlisted': ran_unlisted,
    }


def _verdict(
    replayed: dict[str, tuple[str, int]], outcomes: dict[str, Outcome], ran_unlisted: int = 0,
) -> PerTestVerdict:
    return PerTestVerdict(
        replayed=tuple(ReplayedTest(nodeid, key, evidence) for nodeid, (key, evidence) in replayed.items()),
        outcomes=MappingProxyType(outcomes),
        ran_unlisted=ran_unlisted,
    )


class TestContract:
    @pytest.mark.parametrize('name', ['REPLAY_ENV', 'REPLAY_MANIFEST_FORMAT', 'VERDICT_FORMAT'])
    def test_the_per_test_module_and_the_plugin_agree(self, name):
        assert getattr(per_test, name) == getattr(plugin, name)

    def test_the_plugin_reads_the_manifest_per_test_writes(self, tmp_path):
        overlay = _decisions().write_manifest(tmp_path)

        manifest = plugin.read_replay_manifest(Path(overlay[per_test.REPLAY_ENV]))

        assert {nodeid: entry.decision for nodeid, entry in manifest.tests.items()} == {
            f'{_A}1': plugin.ReplayDecision.HIT,
            f'{_A}2': plugin.ReplayDecision.WOULD_HIT,
            f'{_A}3': plugin.ReplayDecision.MISS,
        }
        assert manifest.verdict_dir == tmp_path


class TestWire:
    def test_the_manifest_lists_each_keyed_decision_with_its_key_and_evidence(self, tmp_path):
        overlay = _decisions().write_manifest(tmp_path)

        assert set(overlay) == {per_test.REPLAY_ENV}
        manifest_path = Path(overlay[per_test.REPLAY_ENV])
        assert manifest_path.parent == tmp_path
        manifest = json.loads(manifest_path.read_text())
        assert manifest['format'] == per_test.REPLAY_MANIFEST_FORMAT
        assert manifest['tests'] == {
            f'{_A}1': {'decision': 'hit', 'key': _key(1).key, 'evidence_event_id': 11},
            f'{_A}2': {'decision': 'would_hit', 'key': _key(2).key, 'evidence_event_id': 12},
            f'{_A}3': {'decision': 'miss', 'key': _key(3).key, 'evidence_event_id': None},
        }

    def test_no_verdict_file_reads_as_none(self, tmp_path):
        assert per_test.read_verdict(tmp_path) is None

    def test_a_plugin_verdict_reads_as_its_replays_and_outcomes(self, tmp_path):
        _write_verdict(tmp_path, '1', _plugin_verdict(
            {f'{_A}1': ('k1', 11)}, {f'{_A}2': 'passed', f'{_A}3': 'failed', f'{_A}4': 'skipped'},
        ))

        verdict = per_test.read_verdict(tmp_path)

        assert verdict == _verdict(
            {f'{_A}1': ('k1', 11)}, {f'{_A}2': 'passed', f'{_A}3': 'failed', f'{_A}4': 'skipped'},
        )

    def test_the_verdicts_of_a_chained_leg_are_read_as_one(self, tmp_path):
        _write_verdict(tmp_path, '1', _plugin_verdict({f'{_A}1': ('k1', 11)}, {f'{_A}2': 'passed'}, ran_unlisted=2))
        _write_verdict(tmp_path, '2', _plugin_verdict({f'{_A}5': ('k5', 15)}, {f'{_A}3': 'failed'}, ran_unlisted=1))

        verdict = per_test.read_verdict(tmp_path)

        assert isinstance(verdict, PerTestVerdict)
        assert verdict.replayed == (ReplayedTest(f'{_A}1', 'k1', 11), ReplayedTest(f'{_A}5', 'k5', 15))
        assert dict(verdict.outcomes) == {f'{_A}2': 'passed', f'{_A}3': 'failed'}
        assert verdict.ran_unlisted == 3

    @pytest.mark.parametrize(('document', 'named'), [
        ('{not json', 'verdict-bad.json'),
        ({**_plugin_verdict({}, {}), 'format': plugin.VERDICT_FORMAT + 1}, 'format'),
        (_plugin_verdict({}, {f'{_A}2': 'errored'}), 'outcomes'),
        ({**_plugin_verdict({}, {}), 'replayed': [{'nodeid': f'{_A}1', 'key': 'k1'}]}, 'replayed'),
        (_plugin_verdict({}, {}, ran_unlisted=-1), 'ran_unlisted'),
    ])
    def test_a_malformed_verdict_is_unreadable_naming_the_file_and_field(self, tmp_path, document, named):
        _write_verdict(tmp_path, 'bad', document)

        verdict = per_test.read_verdict(tmp_path)

        assert isinstance(verdict, per_test.Unreadable)
        assert 'verdict-bad.json' in verdict.reason
        assert named in verdict.reason


class TestCheck:
    def test_a_verdict_replaying_only_hits_with_their_key_and_evidence_is_consistent(self):
        verdict = _verdict({f'{_A}1': (_key(1).key, 11)}, {f'{_A}2': 'passed', f'{_A}3': 'failed'})

        assert per_test.check(_decisions(), verdict) is None

    @pytest.mark.parametrize(('replayed', 'why'), [
        ({f'{_A}2': (_key(2).key, 12)}, 'would_hit'),
        ({f'{_A}1': ('another-key', 11)}, 'key'),
        ({f'{_A}1': (_key(1).key, 99)}, 'evidence'),
        ({f'{_A}9': ('k9', 19)}, 'not decided'),
    ])
    def test_a_replay_the_decisions_do_not_back_names_the_test(self, replayed, why):
        reason = per_test.check(_decisions(), _verdict(replayed, {}))

        assert reason is not None
        assert next(iter(replayed)) in reason
        assert why in reason

    def test_a_test_both_replayed_and_run_names_the_test(self):
        verdict = _verdict({f'{_A}1': (_key(1).key, 11)}, {f'{_A}1': 'passed'})

        reason = per_test.check(_decisions(), verdict)

        assert reason is not None
        assert f'{_A}1' in reason

    def test_an_outcome_for_a_test_the_manifest_did_not_decide_names_the_test(self):
        verdict = _verdict({}, {f'{_A}2': 'passed', f'{_A}9': 'passed'})

        reason = per_test.check(_decisions(), verdict)

        assert reason is not None
        assert 'did not decide' in reason
        assert f'{_A}9' in reason
        assert f'{_A}2' not in reason


_TEST_FILE = 'alpha/tests/test_a.py'
_A_SOURCE = 'alpha/src/alpha/a.py'
_B_SOURCE = 'alpha/src/alpha/b.py'
_PLANS = 'plans/x.yaml'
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
_KEYING_SEED = RepoSeed(
    files=(
        (_TEST_FILE, 'def test_t1():\n    pass\n'),
        ('alpha/src/alpha/__init__.py', ''),
        (_A_SOURCE, 'def f():\n    return 1\n'),
        (_B_SOURCE, 'def g():\n    return 2\n'),
        (_PLANS, 'x: 1\n'),
    ),
    message='per-test keying fixture',
)


def _observation(n: int, *, covered: tuple[str, ...] = (), reads: tuple[str, ...] = ()) -> recording.TestObservation:
    return recording.TestObservation(
        nodeid=f'{_A}{n}', test_file=_TEST_FILE, conftests=(), covered=covered, reads=reads,
        unkeyable=(), repo_state=False, outcome='passed', import_time=(),
    )


#: t1 covers a.py, t2 covers b.py, t3 reads plans/x.yaml.
_OBSERVATIONS = (
    _observation(1, covered=(_A_SOURCE,)),
    _observation(2, covered=(_B_SOURCE,)),
    _observation(3, reads=(_PLANS,)),
)
_RECORDED = (f'{_A}1', f'{_A}2', f'{_A}3')


class KeyingRepo:
    """A repository whose module alpha has t1-t3 recorded at its first commit."""

    def __init__(self, root: Path) -> None:
        self.repo = build_repo(root / 'repo', _KEYING_SEED)
        self.registry = Registry(root / 'registry.db')

    async def record(self) -> None:
        tree = await tree_objects.tree_of(self.repo, 'HEAD')
        outcome = await recording.record_module(
            self.registry, self.repo, tree, 'alpha', _OBSERVATIONS, environment=_TOOLCHAIN, sha=_SHA,
        )
        assert outcome.recorded == len(_OBSERVATIONS), outcome

    async def key(
        self,
        *,
        fingerprint: toolchain.ToolchainFingerprint = _TOOLCHAIN,
        now: datetime,
        registry: Registry | None = None,
        worktree: Path | None = None,
    ) -> per_test.ModuleTestKeys:
        """Key alpha's recorded tests at HEAD."""
        tree = await tree_objects.tree_of(self.repo, 'HEAD')
        return await per_test.key_module_tests(
            registry or self.registry, worktree or self.repo, tree, 'alpha', _TEST_RUN, fingerprint, now,
        )

    async def decide(
        self,
        *,
        modes: VerifyCacheConfig = ON_MODES,
        fingerprint: toolchain.ToolchainFingerprint = _TOOLCHAIN,
        now: datetime | None = None,
        registry: Registry | None = None,
        worktree: Path | None = None,
    ) -> per_test.PerTestDecisions:
        """Key alpha's recorded tests at HEAD, then decide them against one view, as replay.py does."""
        now = now or datetime.now(UTC)
        keyed = await self.key(fingerprint=fingerprint, now=now, registry=registry, worktree=worktree)
        view = await policy.consult(registry or self.registry, list(keyed.keys.values()))
        return per_test.decide_module_tests(keyed, modes, 'merge', view, now)

    async def record_greens(self) -> dict[str, Entry]:
        """A green for every recorded test at its key at HEAD, by nodeid."""
        decided = await self.decide()
        return {nodeid: await record_entry(self.registry, key, evidence=20) for nodeid, key, _ in decided.keyed()}


@pytest_asyncio.fixture
async def keying(tmp_path: Path) -> KeyingRepo:
    repo = KeyingRepo(tmp_path)
    await repo.record()
    return repo


def _decisions_of(decided: per_test.PerTestDecisions) -> dict[str, Decision]:
    return {nodeid: decision.decision for nodeid, _key, decision in decided.keyed()}


def _keys_of(decided: per_test.PerTestDecisions) -> dict[str, str]:
    return {nodeid: key.key for nodeid, key, _decision in decided.keyed()}


class TestDecideModuleTests:
    @pytest.mark.asyncio
    async def test_every_recorded_test_with_a_green_at_its_key_hits_carrying_its_entry(self, keying):
        greens = await keying.record_greens()

        decided = await keying.decide()

        assert _decisions_of(decided) == dict.fromkeys(_RECORDED, Decision.HIT)
        assert {nodeid: decided.decided[nodeid].decision.entry for nodeid in _RECORDED} == greens
        assert decided.reason == 'keyed 3 of 3 recorded tests of module alpha'

    @pytest.mark.asyncio
    async def test_editing_code_one_test_ran_misses_only_that_test(self, keying):
        await keying.record_greens()
        commit_edit(keying.repo, _B_SOURCE, 'def g():\n    return 3\n')

        decided = await keying.decide()

        assert _decisions_of(decided) == {f'{_A}1': Decision.HIT, f'{_A}2': Decision.MISS, f'{_A}3': Decision.HIT}

    @pytest.mark.asyncio
    async def test_editing_a_file_one_test_read_moves_only_that_tests_key(self, keying):
        before = _keys_of(await keying.decide())
        commit_edit(keying.repo, _PLANS, 'x: 2\n')

        after = _keys_of(await keying.decide())

        assert [nodeid for nodeid in _RECORDED if before[nodeid] != after[nodeid]] == [f'{_A}3']

    @pytest.mark.asyncio
    async def test_editing_the_test_file_leaves_its_tests_unkeyed(self, keying):
        await keying.record_greens()
        commit_edit(keying.repo, _TEST_FILE, 'def test_t1():\n    assert True\n')

        keyed = await keying.key(now=datetime.now(UTC))

        assert dict(keyed.keys) == {}
        assert set(keyed.unkeyed) == set(_RECORDED)
        assert {why.startswith('its test file or a conftest changed') for why in keyed.unkeyed.values()} == {True}
        assert keyed.reason.startswith(f'keyed 0 of 3 recorded tests of module alpha; 3 unkeyed, first {_A}1: ')

    @pytest.mark.asyncio
    @pytest.mark.parametrize('dead', ['old', 'interpreter'])
    async def test_a_dead_recording_is_unkeyed(self, keying, dead):
        await keying.record_greens()
        if dead == 'old':
            keyed = await keying.key(now=datetime.now(UTC) + timedelta(days=31))
        else:
            keyed = await keying.key(
                now=datetime.now(UTC), fingerprint=dataclasses.replace(_TOOLCHAIN, interpreter='CPython 3.14.0'),
            )

        assert dict(keyed.keys) == {}
        assert set(keyed.unkeyed) == set(_RECORDED)

    @pytest.mark.asyncio
    async def test_log_mode_decides_would_hit(self, keying):
        greens = await keying.record_greens()

        decided = await keying.decide(modes=LOG_MODES)

        assert _decisions_of(decided) == dict.fromkeys(_RECORDED, Decision.WOULD_HIT)
        assert decided.decided[f'{_A}1'].decision.entry == greens[f'{_A}1']

    @pytest.mark.asyncio
    async def test_the_kill_switch_decides_every_test_disabled(self, keying):
        await keying.record_greens()
        now = datetime.now(UTC)
        await keying.registry.write_policy_state(PolicyState(
            disabled_until=now + timedelta(days=1), reason='two attributable leaks', streak=2,
            leaks=('leak-1', 'leak-2'), updated_at=now,
        ))

        decided = await keying.decide(now=now)

        assert _decisions_of(decided) == dict.fromkeys(_RECORDED, Decision.DISABLED)

    @pytest.mark.asyncio
    async def test_an_unreadable_registry_keys_nothing_and_says_why(self, keying, tmp_path):
        unreadable = tmp_path / 'registry-is-a-directory'
        unreadable.mkdir()

        decided = await keying.decide(registry=Registry(unreadable))

        assert dict(decided.decided) == {}
        assert 'per-test keying of module alpha failed' in decided.reason

    @pytest.mark.asyncio
    async def test_a_worktree_git_cannot_read_keys_nothing_and_says_why(self, keying, tmp_path):
        not_a_repo = tmp_path / 'not-a-repo'
        not_a_repo.mkdir()

        decided = await keying.decide(worktree=not_a_repo)

        assert dict(decided.decided) == {}
        assert 'per-test keying of module alpha failed' in decided.reason
        assert 'TreeReadError' in decided.reason


_MODULE_TEST = 'module:alpha:test'


def _settle_decisions(*, keying: str = 'keyed every recorded test', **decided: UnitDecision) -> per_test.PerTestDecisions:
    """Per-test decisions of module alpha, by test number (``t1=...``), whose keying fared as *keying* says."""
    return per_test.PerTestDecisions(
        module='alpha',
        decided=MappingProxyType({f'{_A}{name.removeprefix("t")}': d for name, d in decided.items()}),
        reason=keying,
    )


#: How _settled's module test unit, decided MISS, reads before its per-test tier is named.
_MIXED_MODULE_REASON = unit_decision(Decision.MISS).decision.reason

#: t1 HIT (evidence 11), t2 MISS, t3 WOULD_HIT (evidence 13).
_MIXED = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.MISS, 2), 't3': _decided(Decision.WOULD_HIT, 3, 13)}


def _settled(
    decided: dict[str, UnitDecision],
    verdict: PerTestVerdict | None,
    *,
    rc: int = 0,
    keying: str = 'keyed every recorded test',
    **leg: int | None,
):
    """Settle module alpha's test leg, run with exit status *rc* and *leg*'s junit counts, against *decided*."""
    replay = merge_replay(
        {_MODULE_TEST: unit_decision(Decision.MISS, key=unit_key(_MODULE_TEST))},
        tests={'alpha': _settle_decisions(keying=keying, **decided)},
    )
    leg_run = LegRun(_MODULE_TEST, clean_leg(Leg.TEST, rc=rc, **leg), tests=verdict)
    return replay.settle((ran_unit(_MODULE_TEST, rc),), (leg_run,))


def _record_units(record) -> dict:
    return {recorded.unit.unit: recorded for recorded in record.units}


_REPLAYED_T1 = {f'{_A}1': (_key(1).key, 11)}


class TestSettle:
    def test_a_partly_replayed_module_ran_and_tallies_each_test(self):
        units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'}))

        module = {unit.unit: unit for unit in units}[_MODULE_TEST]
        assert module.outcome is UnitOutcome.RAN_GREEN
        assert module.tests == PerTestTally(
            cache_hit=1, would_hit=1, ran_green=1, ran_red=0, hits=(PerTestHit(f'{_A}1', 11),), leaks=(),
        )
        assert all(unit.tier is not UnitTier.TEST for unit in units)

    def test_each_reported_test_is_a_record_unit(self):
        _units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'}))

        recorded = _record_units(record)
        t1, t2, t3 = (recorded[f'test:{_A}{n}'] for n in (1, 2, 3))
        assert (t1.unit.outcome, t1.unit.evidence_event_id, t1.entry) == (
            UnitOutcome.CACHE_HIT, 11, _MIXED['t1'].decision.entry,
        )
        assert (t2.unit.outcome, t2.unit.key, t2.key) == (UnitOutcome.RAN_GREEN, _key(2).key, _key(2))
        assert (t3.unit.outcome, t3.unit.evidence_event_id) == (UnitOutcome.WOULD_HIT, 13)

    def test_a_module_with_a_replayed_test_refuses_its_own_green(self):
        _units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'}))

        admission = _record_units(record)[_MODULE_TEST].admission
        assert admission is not None
        assert not admission.admitted
        assert 'replay' in admission.reason

    def test_a_module_whose_every_test_replayed_and_none_ran_is_a_cache_hit(self):
        every = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.HIT, 2, 12)}
        verdict = _verdict({f'{_A}1': (_key(1).key, 11), f'{_A}2': (_key(2).key, 12)}, {})

        units, _record = _settled(every, verdict, junit_tests=0, collected=None)

        module = {unit.unit: unit for unit in units}[_MODULE_TEST]
        assert module.outcome is UnitOutcome.CACHE_HIT
        assert module.tests is not None
        assert module.tests.hits == (PerTestHit(f'{_A}1', 11), PerTestHit(f'{_A}2', 12))
        assert module.replayed_through_tests

    @pytest.mark.parametrize('junit_tests', [0, None])
    def test_a_module_whose_every_listed_test_replayed_but_an_unlisted_one_ran_is_no_cache_hit(self, junit_tests):
        every = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.HIT, 2, 12)}
        verdict = _verdict({f'{_A}1': (_key(1).key, 11), f'{_A}2': (_key(2).key, 12)}, {}, ran_unlisted=1)

        units, _record = _settled(every, verdict, junit_tests=junit_tests, collected=None)

        assert {unit.unit: unit for unit in units}[_MODULE_TEST].outcome is UnitOutcome.RAN_GREEN

    def test_a_wholly_replayed_module_whose_leg_wrote_no_junit_is_a_cache_hit(self):
        every = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.HIT, 2, 12)}
        verdict = _verdict({f'{_A}1': (_key(1).key, 11), f'{_A}2': (_key(2).key, 12)}, {})

        units, _record = _settled(every, verdict, junit_tests=None, collected=None)

        assert {unit.unit: unit for unit in units}[_MODULE_TEST].outcome is UnitOutcome.CACHE_HIT

    def test_a_would_hit_test_that_failed_is_a_leak(self):
        units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'failed'}), rc=1)

        t3 = _record_units(record)[f'test:{_A}3'].unit
        assert (t3.outcome, t3.evidence_event_id, t3.would_have_leaked) == (UnitOutcome.RAN_RED, 13, True)
        module = {unit.unit: unit for unit in units}[_MODULE_TEST]
        assert module.outcome is UnitOutcome.RAN_RED
        assert module.tests is not None
        assert module.tests.leaks == (PerTestHit(f'{_A}3', 13),)

    def test_a_skipped_test_is_no_record_unit(self):
        _units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'skipped', f'{_A}3': 'passed'}))

        assert f'test:{_A}2' not in _record_units(record)

    def test_a_leg_without_a_verdict_settles_as_the_module_tier_does(self):
        units, record = _settled(_MIXED, None)

        assert [unit.tests for unit in units] == [None, None]
        assert [recorded.unit.unit for recorded in record.units] == [_MODULE_TEST]

    @pytest.mark.parametrize('verdict', [None, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'})])
    def test_the_module_unit_names_how_keying_its_recorded_tests_fared(self, verdict):
        failed = 'per-test keying of module alpha failed: RegistryError: recordings row is corrupt'

        units, _record = _settled(_MIXED, verdict, keying=failed)

        module = {unit.unit: unit for unit in units}[_MODULE_TEST]
        assert module.reason == f'{_MIXED_MODULE_REASON}; per-test tier: {failed}'

    def test_a_wholly_replayed_module_names_its_keying_after_its_replay(self):
        every = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.HIT, 2, 12)}
        verdict = _verdict({f'{_A}1': (_key(1).key, 11), f'{_A}2': (_key(2).key, 12)}, {})

        units, _record = _settled(every, verdict, junit_tests=0, collected=None, keying='keyed 2 of 2')

        reason = {unit.unit: unit for unit in units}[_MODULE_TEST].reason
        assert reason is not None
        assert reason.startswith('replayed through its tests: ')
        assert reason.endswith('; per-test tier: keyed 2 of 2')


_EVIDENCE = VerifyEvidenceRef(41, 'r', 'sha-first', True)


class _CountedWrites(Registry):
    """A registry counting its batched and its single green writes."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.batches: list[list[str]] = []
        self.singles = 0

    async def record_greens(
        self, keys: Iterable[UnitKey], *, evidence_event_id: int, run_id: str, sha: str,
    ) -> tuple[Entry, ...]:
        batch = tuple(keys)
        self.batches.append([key.unit_id for key in batch])
        return await super().record_greens(batch, evidence_event_id=evidence_event_id, run_id=run_id, sha=sha)

    async def record_green(self, key: UnitKey, *, evidence_event_id: int, run_id: str, sha: str) -> Entry:
        self.singles += 1
        return await super().record_green(key, evidence_event_id=evidence_event_id, run_id=run_id, sha=sha)


class TestRecordPerTestGreens:
    @pytest.mark.asyncio
    async def test_a_module_s_per_test_greens_are_recorded_in_one_registry_write(self, tmp_path):
        tests = range(1, 301)
        _units, record = _settled(
            {f't{n}': _decided(Decision.MISS, n) for n in tests},
            _verdict({}, {f'{_A}{n}': 'passed' for n in tests}),
            junit_tests=300, collected=300,
        )
        registry = _CountedWrites(tmp_path / 'r.db')

        outcome = await record_greens(registry, record, flake_suppressed=False, evidence=_EVIDENCE)

        wanted = {f'test:{_A}{n}' for n in tests}
        assert len(registry.batches) == 1
        assert wanted <= set(registry.batches[0])
        assert registry.singles == 0
        assert wanted <= {entry.unit_id for entry in outcome.recorded}
        assert set(await recorded_entries(registry, *(_key(n) for n in tests))) == wanted

    @pytest.mark.asyncio
    async def test_a_ran_green_test_is_recorded_and_the_replays_and_their_module_are_not(self, tmp_path):
        _units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'}))

        outcome = await record_greens(Registry(tmp_path / 'r.db'), record, flake_suppressed=False, evidence=_EVIDENCE)

        recorded = {entry.unit_id for entry in outcome.recorded}
        assert f'test:{_A}2' in recorded
        assert {f'test:{_A}1', _MODULE_TEST}.isdisjoint(recorded)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('leg', [{'junit_tests': 1, 'collected': 2}, {'rc': 1}])
    async def test_a_truncated_or_red_module_leg_records_no_test(self, tmp_path, leg):
        _units, record = _settled(_MIXED, _verdict(_REPLAYED_T1, {f'{_A}2': 'passed', f'{_A}3': 'passed'}), **leg)

        outcome = await record_greens(Registry(tmp_path / 'r.db'), record, flake_suppressed=False, evidence=_EVIDENCE)

        assert [entry.unit_id for entry in outcome.recorded if entry.unit_id.startswith('test:')] == []


_SEAM_A = 'alpha/src/alpha/a.py'
_SEAM_B = 'alpha/src/alpha/b.py'
_SEAM_C = 'alpha/src/alpha/c.py'
_SEAM_UNUSED = 'alpha/src/alpha/unused.py'
_SEAM_TASK_FILES = [_SEAM_C]
_SEAM_EVIDENCE = 41


def _seam_tests(*, t1_reads_c: bool = False) -> str:
    """alpha's tests: each leaves ``alpha:t<n>`` in the markers file when it runs;
    t1 calls a.f (and c.h when *t1_reads_c*), t2 calls b.g, t3 reads plans/x.yaml."""
    reads_c = '\n    assert alpha.c.h() == 3' if t1_reads_c else ''
    return (
        'import os\nimport sys\nfrom pathlib import Path\n\n'
        "ROOT = Path(__file__).resolve().parents[2]\nsys.path.insert(0, str(ROOT / 'alpha' / 'src'))\n\n"
        'import alpha.a\nimport alpha.b\nimport alpha.c\n\n\n'
        f"def _ran(name):\n    with open(os.environ['{MARKERS_ENV}'], 'a') as markers:\n"
        "        markers.write(f'alpha:{name}\\n')\n\n\n"
        f"def test_t1():\n    _ran('t1')\n    assert alpha.a.f() == 1{reads_c}\n\n\n"
        "def test_t2():\n    _ran('t2')\n    assert alpha.b.g() == 2\n\n\n"
        "def test_t3():\n    _ran('t3')\n    assert (ROOT / 'plans' / 'x.yaml').read_text()\n\n\n"
        "def test_t5():\n    _ran('t5')\n"
    )


_SEAM_SEED = RepoSeed(
    files=(
        *((path, text) for path, text in WORKSPACE_SEED.files if path != 'alpha/tests/test_alpha.py'),
        (_SEAM_A, 'def f():\n    return 1\n'),
        (_SEAM_B, 'def g():\n    return 2\n'),
        (_SEAM_C, 'def h():\n    return 3\n'),
        (_TEST_FILE, _seam_tests()),
        (_PLANS, 'x: 1\n'),
        *plugin_seed_files().items(),
    ),
    message='per-test replay seam fixture',
)

_SEAM_TESTS = frozenset({'t1', 't2', 't3', 't5'})

#: What each recorded test read when it ran green: t1 a.py, t2 b.py, t3 plans/x.yaml, t5 nothing else.
_SEAM_OBSERVATIONS = {
    1: _observation(1, covered=(_SEAM_A,)),
    2: _observation(2, covered=(_SEAM_B,)),
    3: _observation(3, reads=(_PLANS,)),
    5: _observation(5),
}


class SeamRepo:
    """A plugin-armed alpha/beta workspace verified through run_scoped_verification
    with real legs, against a registry holding alpha's per-test recordings."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.repo = build_repo(root / 'repo', _SEAM_SEED)
        self.markers = root / 'markers.txt'
        self.registry = Registry(root / 'verify_cache.db')
        self.access = CacheAccess(registry=self.registry, orchestrator_code=TEST_CODE)
        self.modules = [cache_module('alpha', self.markers), cache_module('beta', self.markers)]
        self.store = EventStore(root / 'runs.db', run_id='r')
        use_real_legs(root, monkeypatch, self.markers)

    async def record(self, *tests: int) -> None:
        """Record alpha's *tests* at HEAD under the toolchain the verify reads."""
        tree = await tree_objects.tree_of(self.repo, 'HEAD')
        environment = await toolchain.read_toolchain(
            self.repo, self.repo, tree, role='merge', verify_env={}, preprovision_command='',
            orchestrator_code=TEST_CODE,
        )
        outcome = await recording.record_module(
            self.registry, self.repo, tree, 'alpha', [_SEAM_OBSERVATIONS[n] for n in tests],
            environment=environment, sha=_SHA,
        )
        assert outcome.recorded == len(tests), outcome

    async def gate(self, modes: VerifyCacheConfig = ON_MODES) -> VerifyResult:
        clear_markers(self.markers)
        return await merge_gate(self.repo, cache_config(self.repo, modes), self.modules, self.access)

    async def task(self, modes: VerifyCacheConfig = ON_MODES) -> VerifyResult:
        """An implement-phase task verify, whose junit cost report admits its test leg."""
        (self.repo / '.task').mkdir(exist_ok=True)
        clear_markers(self.markers)
        return await task_verify(
            self.repo, cache_config(self.repo, modes), self.modules, self.access, list(_SEAM_TASK_FILES),
        )

    def garble_verdicts(self) -> None:
        """Commit an alpha conftest that leaves an unparseable verdict beside every replay manifest."""
        commit_edit(self.repo, 'alpha/tests/conftest.py', (
            'import os\nfrom pathlib import Path\n\n\n'
            'def pytest_sessionfinish(session):\n'
            f"    manifest = os.environ.get('{per_test.REPLAY_ENV}')\n"
            "    if manifest:\n"
            "        Path(manifest).with_name('verdict-garbled.json').write_text('{')\n"
        ))

    def corrupt_recordings(self, module: str) -> None:
        """Make every recordings row of *module* unreadable: its reads stop being JSON."""
        with closing(sqlite3.connect(self.registry.path)) as conn, conn:
            conn.execute("UPDATE recordings SET reads = '{' WHERE module = ?", (module,))

    async def gate_as_runner(self) -> VerifyResult:
        """A merge gate run as a remote runner runs it: no registry, deciding against
        the module and test greens its dispatcher shipped."""
        unit_ids = [
            *(f'module:{prefix}:{leg}' for prefix in ('alpha', 'beta') for leg in Leg),
            *(f'test:{_A}{n}' for n in sorted(_SEAM_OBSERVATIONS)),
        ]
        candidates = await self.registry.candidates(unit_ids, per_unit=4)
        assert any(candidate.unit_id.startswith('test:') for candidate in candidates), candidates
        shipped = RegistryView(MappingProxyType({(c.unit_id, c.key): c for c in candidates}), KillSwitch())
        clear_markers(self.markers)
        runner = CacheAccess(registry=None, orchestrator_code=TEST_CODE, shipped=shipped)
        return await merge_gate(self.repo, cache_config(self.repo), self.modules, runner)

    async def recorded_gate(self, modes: VerifyCacheConfig = ON_MODES) -> dict[str, Entry]:
        return await record_run(self.registry, await self.gate(modes), event_id=_SEAM_EVIDENCE)

    def ran(self) -> set[str]:
        """Which of alpha's tests ran since the markers were last cleared."""
        return {name for marker in ran_legs(self.markers) if (name := marker.removeprefix('alpha:')) in _SEAM_TESTS}

    def pool(self) -> VerifyRunnerPool:
        return merge_pool(self.repo, cache_config(self.repo), self.modules, self.registry, self.store)


class _CountedRecordingReads(Registry):
    """A registry naming each module whose test recordings it was asked for."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.read_modules: list[str] = []

    async def test_recordings(self, module: str, nodeids: Iterable[str] | None = None) -> Mapping[str, registry.TestRecording]:
        self.read_modules.append(module)
        return await super().test_recordings(module, nodeids)


@pytest.fixture
def seam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SeamRepo:
    return SeamRepo(tmp_path, monkeypatch)


def _alpha_test(result: VerifyResult):
    return units_by_id(result)[_MODULE_TEST]


def _hits(result: VerifyResult) -> dict[str, int]:
    """The evidence each replayed test of alpha cites, by test name (``t<n>``); empty with no tally."""
    tally = _alpha_test(result).tests
    return {} if tally is None else {hit.nodeid.removeprefix(_A[:-1]): hit.evidence_event_id for hit in tally.hits}


def _test_entries(recorded: dict[str, Entry]) -> set[str]:
    return {unit_id.removeprefix(f'test:{_A[:-1]}') for unit_id in recorded if unit_id.startswith('test:')}


class TestReplayAtTheVerifySeam:
    @pytest.mark.asyncio
    async def test_row_15_an_edit_one_test_ran_replays_the_others_and_runs_it(self, seam):
        await seam.record(1, 2, 3)
        first = await seam.recorded_gate()
        assert seam.ran() == _SEAM_TESTS
        assert _test_entries(first) == {'t1', 't2', 't3'}
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == {'t2', 't5'}
        assert _hits(result) == {'t1': _SEAM_EVIDENCE, 't3': _SEAM_EVIDENCE}
        assert _alpha_test(result).outcome is UnitOutcome.RAN_GREEN

    @pytest.mark.asyncio
    async def test_row_16_editing_a_file_one_test_read_reruns_only_that_test(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')
        await seam.recorded_gate()
        commit_edit(seam.repo, _PLANS, 'x: 2\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == {'t3', 't5'}
        assert set(_hits(result)) == {'t1', 't2'}

    @pytest.mark.asyncio
    async def test_row_18_an_unrecorded_test_always_runs_and_is_never_recorded(self, seam):
        await seam.record(1, 2, 3)
        recorded = await seam.recorded_gate()
        assert 't5' in seam.ran()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')

        again = await record_run(seam.registry, await seam.gate(), event_id=_SEAM_EVIDENCE + 1)

        assert 't5' in seam.ran()
        assert 't5' not in _test_entries(recorded) | _test_entries(again)

    @pytest.mark.asyncio
    async def test_row_19_the_kill_switch_runs_every_test_at_both_roles(self, seam):
        await seam.record(1, 2, 3)
        await record_run(seam.registry, await seam.task(), event_id=_SEAM_EVIDENCE)
        await seam.recorded_gate()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')
        now = datetime.now(UTC)
        await seam.registry.write_policy_state(PolicyState(
            disabled_until=now + timedelta(days=1), reason='two attributable leaks', streak=2,
            leaks=('leak-1', 'leak-2'), updated_at=now,
        ))

        task = await seam.task()
        task_ran = seam.ran()
        merge = await seam.gate()

        assert task.passed and merge.passed, (task.summary, merge.summary)
        assert task_ran == seam.ran() == _SEAM_TESTS
        assert _hits(task) == _hits(merge) == {}

    @pytest.mark.asyncio
    async def test_row_20_a_test_whose_file_moved_runs_at_both_roles(self, seam):
        await seam.record(1, 2, 3)
        await record_run(seam.registry, await seam.task(), event_id=_SEAM_EVIDENCE)
        await seam.recorded_gate()
        commit_edit(seam.repo, _TEST_FILE, _seam_tests(t1_reads_c=True))
        commit_edit(seam.repo, _SEAM_C, 'def h():\n    return 3  # edited\n')

        task = await seam.task()
        task_ran = seam.ran()
        merge = await seam.gate()

        assert task.passed and merge.passed, (task.summary, merge.summary)
        assert 't1' in task_ran
        assert 't1' in seam.ran()

    @pytest.mark.asyncio
    async def test_a_failing_test_makes_the_module_red_though_another_replayed(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 3\n')

        result = await seam.gate()

        assert not result.passed
        assert 't1' not in seam.ran()
        assert 't1' in _hits(result)
        assert _alpha_test(result).outcome is UnitOutcome.RAN_RED

    @pytest.mark.asyncio
    async def test_a_module_whose_every_test_replayed_is_a_cache_hit_naming_each(self, seam):
        await seam.record(1, 2, 3, 5)
        await seam.recorded_gate()
        commit_edit(seam.repo, _SEAM_UNUSED, 'U = 1\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == set()
        assert _alpha_test(result).outcome is UnitOutcome.CACHE_HIT
        assert _hits(result) == dict.fromkeys(_SEAM_TESTS, _SEAM_EVIDENCE)
        assert f'replayed 4 tests of {_MODULE_TEST} from recorded greens' in result.cause_hint

    @pytest.mark.asyncio
    async def test_log_mode_runs_every_test_and_tallies_would_hit(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate(LOG_MODES)

        result = await seam.gate(LOG_MODES)

        assert result.passed, result.summary
        assert seam.ran() == _SEAM_TESTS
        tally = _alpha_test(result).tests
        assert tally is not None
        assert (tally.would_hit, tally.cache_hit, tally.hits) == (3, 0, ())

    @pytest.mark.asyncio
    async def test_the_pre_merge_reverify_replays_every_recorded_test(self, seam):
        await seam.record(1, 2, 3, 5)
        implement = await seam.task()
        assert _test_entries(await record_run(seam.registry, implement, event_id=_SEAM_EVIDENCE)) == {
            't1', 't2', 't3', 't5',
        }
        commit_edit(seam.repo, _SEAM_UNUSED, 'U = 1\n')
        clear_markers(seam.markers)

        result = await run_scoped_verification(
            seam.repo, cache_config(seam.repo), seam.modules, task_files=list(_SEAM_TASK_FILES),
            role='task', verify_cache=seam.access,
        )

        assert result.passed, result.summary
        assert seam.ran() == set()
        data = workflow_verify_event_data(
            result.passed, tip_sha=head_of(seam.repo), base_sha=None, branch='task/5657',
            result=result, site=VerifySite.PRE_MERGE, runner='local',
        )
        unit = {row['unit']: row for row in data['units']}[_MODULE_TEST]
        assert unit['outcome'] == 'cache_hit'
        assert {hit['nodeid'] for hit in unit['tests']['hits']} == {f'{_A}{n}' for n in (1, 2, 3, 5)}

    @pytest.mark.asyncio
    async def test_a_merge_consumes_each_replayed_test_entry(self, seam):
        await seam.record(1, 2, 3)
        pool = seam.pool()
        spec = build_merge_verify_spec(cache_config(seam.repo), list(seam.modules), None)
        await pool.dispatch(head_of(seam.repo), spec)
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')
        landing = head_of(seam.repo)

        result = await pool.dispatch(landing, spec)

        assert result.passed, result.summary
        assert not is_no_verdict_summary(result.summary)
        consumed = await seam.registry.consumed_for(landing)
        assert {entry.unit_id for entry in consumed if entry.unit_id.startswith('test:')} == {
            f'test:{_A}1', f'test:{_A}3',
        }

    @pytest.mark.asyncio
    async def test_a_never_cache_module_runs_every_recorded_test(self, seam):
        await seam.record(1, 2, 3)
        assert _test_entries(await seam.recorded_gate()) == {'t1', 't2', 't3'}
        seam.modules[0] = cache_module('alpha', seam.markers, verify_cache='never')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == _SEAM_TESTS
        alpha = _alpha_test(result)
        assert alpha.tests is None
        assert 'per-test tier' not in (alpha.reason or '')

    @pytest.mark.asyncio
    async def test_a_runner_has_no_per_test_tier_and_runs_every_test(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')

        result = await seam.gate_as_runner()

        assert result.passed, result.summary
        assert seam.ran() == _SEAM_TESTS
        assert _alpha_test(result).tests is None

    @pytest.mark.asyncio
    async def test_a_module_whose_test_unit_replays_keys_none_of_its_recorded_tests(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        counted = _CountedRecordingReads(seam.registry.path)
        seam.access = CacheAccess(registry=counted, orchestrator_code=TEST_CODE)
        commit_edit(seam.repo, 'beta/src/beta/__init__.py', 'B = 2\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert _alpha_test(result).outcome is UnitOutcome.CACHE_HIT
        assert counted.read_modules == ['beta']

    @pytest.mark.asyncio
    async def test_the_kill_switch_keys_no_recorded_test(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        counted = _CountedRecordingReads(seam.registry.path)
        seam.access = CacheAccess(registry=counted, orchestrator_code=TEST_CODE)
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')
        now = datetime.now(UTC)
        await counted.write_policy_state(PolicyState(
            disabled_until=now + timedelta(days=1), reason='two attributable leaks', streak=2,
            leaks=('leak-1', 'leak-2'), updated_at=now,
        ))

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == _SEAM_TESTS
        assert counted.read_modules == []

    @pytest.mark.asyncio
    async def test_a_corrupt_recording_turns_off_only_its_module_s_per_test_tier_and_says_why(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        seam.corrupt_recordings('alpha')
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 2  # edited\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == _SEAM_TESTS
        alpha = _alpha_test(result)
        assert alpha.tests is None
        assert alpha.reason is not None
        assert 'per-test tier: per-test keying of module alpha failed' in alpha.reason

    @pytest.mark.asyncio
    async def test_a_corrupt_recording_leaves_the_module_tier_s_replays_standing(self, seam):
        await seam.record(1, 2, 3)
        await seam.recorded_gate()
        seam.corrupt_recordings('alpha')
        commit_edit(seam.repo, 'beta/src/beta/__init__.py', 'B = 2\n')

        result = await seam.gate()

        assert result.passed, result.summary
        assert seam.ran() == set()
        alpha = {unit_id: unit.outcome for unit_id, unit in units_by_id(result).items() if unit_id.startswith('module:alpha:')}
        assert alpha == dict.fromkeys(('module:alpha:lint', 'module:alpha:test', 'module:alpha:type'), UnitOutcome.CACHE_HIT)

    @pytest.mark.asyncio
    async def test_a_green_whose_verdict_cannot_be_read_is_no_verdict_and_records_no_module_green(self, seam):
        seam.garble_verdicts()
        await seam.record(1, 2, 3)

        result = await seam.gate()

        assert not result.passed
        assert is_no_verdict_summary(result.summary), result.summary
        assert 'verdict-garbled.json' in result.cause_hint
        assert result.cache_record is not None
        assert _record_units(result.cache_record)[_MODULE_TEST].leg is None
        recorded = await record_greens(
            seam.registry, result.cache_record, flake_suppressed=False,
            evidence=VerifyEvidenceRef(_SEAM_EVIDENCE, 'r', head_of(seam.repo), False),
        )
        assert _MODULE_TEST not in {entry.unit_id for entry in recorded.recorded}, recorded.reason

    @pytest.mark.asyncio
    async def test_a_red_whose_verdict_cannot_be_read_keeps_its_failure_and_records_no_module_green(self, seam):
        seam.garble_verdicts()
        commit_edit(seam.repo, _SEAM_B, 'def g():\n    return 3\n')
        await seam.record(1, 2, 3)

        result = await seam.gate()

        assert not result.passed
        assert not is_no_verdict_summary(result.summary), result.summary
        assert (result.summary, result.category) == ('Failures: tests failed', 'test_failure')
        assert 'test_t2' in result.test_output
        assert result.cache_record is not None
        assert _record_units(result.cache_record)[_MODULE_TEST].leg is None
