"""The per-test tier: deciding a module's recorded tests, the replay wire to the
plugin, and settling what the plugin reported (task 5657)."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import df_verify_cache_plugin as plugin
import pytest
from _verify_cache_units import unit_decision, unit_key

from orchestrator.verify_cache import per_test
from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.per_test import UnitDecision
from orchestrator.verify_cache.policy import Decision
from orchestrator.verify_cache.recorder import PerTestVerdict, ReplayedTest
from orchestrator.verify_cache.recording import Outcome
from orchestrator.verify_cache.registry import Candidate
from orchestrator.verify_cmd import parse_config_command
from orchestrator.verify_evidence import UnitTier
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
