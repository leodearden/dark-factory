"""The per-test tier: deciding a module's recorded tests, the replay wire to the
plugin, and settling what the plugin reported (task 5657)."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import df_verify_cache_plugin as plugin
import pytest
import pytest_asyncio
from _git_fixtures import RepoSeed, build_repo
from _verify_cache_fixtures import LOG_MODES, ON_MODES, commit_edit
from _verify_cache_units import (
    clean_leg,
    merge_replay,
    ran_unit,
    record_entry,
    unit_decision,
    unit_key,
)

from orchestrator.config import VerifyCacheConfig
from orchestrator.verify_cache import per_test, policy, recording, toolchain, tree_objects
from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.per_test import UnitDecision
from orchestrator.verify_cache.policy import Decision
from orchestrator.verify_cache.recorder import (
    LegRun,
    PerTestVerdict,
    ReplayedTest,
    VerifyEvidenceRef,
    record_greens,
)
from orchestrator.verify_cache.recording import Outcome
from orchestrator.verify_cache.registry import Candidate, Entry, PolicyState, Registry
from orchestrator.verify_cmd import parse_config_command
from orchestrator.verify_evidence import Leg, PerTestHit, PerTestTally, UnitOutcome, UnitTier
from orchestrator.verify_plan import PlannedRun, ScopeKind

_A = 'alpha/tests/test_a.py::test_t'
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
        module='alpha', run=_TEST_RUN,
        decided=MappingProxyType({
            f'{_A}1': _decided(Decision.HIT, 1, 11),
            f'{_A}2': _decided(Decision.WOULD_HIT, 2, 12),
            f'{_A}3': _decided(Decision.MISS, 3),
        }),
        unkeyed=1, reason='keyed 3 of 4 recorded tests',
    )


def _write_verdict(scratch: Path, name: str, document: object) -> Path:
    path = scratch / f'verdict-{name}.json'
    path.write_text(json.dumps(document) if not isinstance(document, str) else document)
    return path


def _plugin_verdict(replayed: dict[str, tuple[str, int]], outcomes: dict[str, str]) -> dict[str, object]:
    """A verdict in the shape df_verify_cache_plugin.py::_ReplayPlugin writes."""
    return {
        'format': plugin.VERDICT_FORMAT,
        'replayed': [
            {'nodeid': nodeid, 'key': key, 'evidence_event_id': evidence} for nodeid, (key, evidence) in replayed.items()
        ],
        'outcomes': outcomes,
    }


def _verdict(replayed: dict[str, tuple[str, int]], outcomes: dict[str, Outcome]) -> PerTestVerdict:
    return PerTestVerdict(
        replayed=tuple(ReplayedTest(nodeid, key, evidence) for nodeid, (key, evidence) in replayed.items()),
        outcomes=MappingProxyType(outcomes),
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
        _write_verdict(tmp_path, '1', _plugin_verdict({f'{_A}1': ('k1', 11)}, {f'{_A}2': 'passed'}))
        _write_verdict(tmp_path, '2', _plugin_verdict({f'{_A}5': ('k5', 15)}, {f'{_A}3': 'failed'}))

        verdict = per_test.read_verdict(tmp_path)

        assert isinstance(verdict, PerTestVerdict)
        assert verdict.replayed == (ReplayedTest(f'{_A}1', 'k1', 11), ReplayedTest(f'{_A}5', 'k5', 15))
        assert dict(verdict.outcomes) == {f'{_A}2': 'passed', f'{_A}3': 'failed'}

    @pytest.mark.parametrize(('document', 'named'), [
        ('{not json', 'verdict-bad.json'),
        ({**_plugin_verdict({}, {}), 'format': plugin.VERDICT_FORMAT + 1}, 'format'),
        (_plugin_verdict({}, {f'{_A}2': 'errored'}), 'outcomes'),
        ({**_plugin_verdict({}, {}), 'replayed': [{'nodeid': f'{_A}1', 'key': 'k1'}]}, 'replayed'),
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
        tree = await tree_objects.tree_of(self.repo, 'HEAD')
        keyed = await per_test.key_module_tests(
            registry or self.registry, worktree or self.repo, tree, 'alpha', _TEST_RUN, fingerprint, now,
        )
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
        assert decided.unkeyed == 0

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

        decided = await keying.decide()

        assert dict(decided.decided) == {}
        assert decided.unkeyed == len(_RECORDED)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('dead', ['old', 'interpreter'])
    async def test_a_dead_recording_is_unkeyed(self, keying, dead):
        await keying.record_greens()
        if dead == 'old':
            decided = await keying.decide(now=datetime.now(UTC) + timedelta(days=31))
        else:
            decided = await keying.decide(fingerprint=dataclasses.replace(_TOOLCHAIN, interpreter='CPython 3.14.0'))

        assert dict(decided.decided) == {}
        assert decided.unkeyed == len(_RECORDED)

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


def _settle_decisions(**decided: UnitDecision) -> per_test.PerTestDecisions:
    """Per-test decisions of module alpha, by test number (``t1=...``)."""
    return per_test.PerTestDecisions(
        module='alpha', run=_TEST_RUN,
        decided=MappingProxyType({f'{_A}{name.removeprefix("t")}': d for name, d in decided.items()}),
        unkeyed=0, reason='keyed every recorded test',
    )


#: t1 HIT (evidence 11), t2 MISS, t3 WOULD_HIT (evidence 13).
_MIXED = {'t1': _decided(Decision.HIT, 1, 11), 't2': _decided(Decision.MISS, 2), 't3': _decided(Decision.WOULD_HIT, 3, 13)}


def _settled(
    decided: dict[str, UnitDecision], verdict: PerTestVerdict | None, *, rc: int = 0, **leg: int | None,
):
    """Settle module alpha's test leg, run with exit status *rc* and *leg*'s junit counts, against *decided*."""
    replay = merge_replay(
        {_MODULE_TEST: unit_decision(Decision.MISS, key=unit_key(_MODULE_TEST))},
        tests={'alpha': _settle_decisions(**decided)},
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


_EVIDENCE = VerifyEvidenceRef(41, 'r', 'sha-first', True)


class TestRecordPerTestGreens:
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
