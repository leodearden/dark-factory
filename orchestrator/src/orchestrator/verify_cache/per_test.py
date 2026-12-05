"""The per-test tier: which recorded tests of a module replay, and what the plugin reported of them.

The dispatcher decides each recorded test of a module (plans/verify-result-cache-prd.md
§ Per-test tier → Replay) and hands its decisions to the root plugin
``df_verify_cache_plugin.py`` as a replay manifest. The plugin deselects the tests
decided HIT and writes a verdict naming what it replayed and how every other
manifest test ran.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.policy import CacheDecision, Decision
from orchestrator.verify_cache.recorder import PerTestVerdict, ReplayedTest
from orchestrator.verify_cache.recording import OUTCOMES, Outcome
from orchestrator.verify_cache.wire import typed_field, wire_fields
from orchestrator.verify_plan import PlannedRun

#: Mirrors of df_verify_cache_plugin.py's replay names, which cannot import this
#: package; test_verify_cache_per_test.py::TestContract pins their equality.
REPLAY_ENV = 'DF_VERIFY_CACHE_REPLAY'
REPLAY_MANIFEST_FORMAT = 1
VERDICT_FORMAT = 1

_MANIFEST_NAME = 'manifest.json'
_VERDICT_GLOB = 'verdict-*.json'
_VERDICT_FIELDS = frozenset({'format', 'replayed', 'outcomes'})
_REPLAYED_FIELDS = frozenset({'nodeid', 'key', 'evidence_event_id'})
#: The plugin deselects a HIT and runs every other test, so any decision but these reads as a miss.
_PLUGIN_DECISION: Mapping[Decision, str] = MappingProxyType({Decision.HIT: 'hit', Decision.WOULD_HIT: 'would_hit'})
#: When chained sessions report one test twice, the worse outcome stands.
_OUTCOME_RANK: Mapping[Outcome, int] = MappingProxyType({'skipped': 0, 'passed': 1, 'failed': 2})


@dataclass(frozen=True)
class UnitDecision:
    """One unit's key (None when it has none) and its decision."""

    key: UnitKey | None
    decision: CacheDecision


@dataclass(frozen=True)
class PerTestDecisions:
    """The decision of each keyed recorded test of *module*'s test *run*, by repo
    nodeid; *unkeyed* recordings could not be keyed, and *reason* says why."""

    module: str
    run: PlannedRun
    decided: Mapping[str, UnitDecision]
    unkeyed: int
    reason: str

    def __post_init__(self) -> None:
        unkeyed = sorted(nodeid for nodeid, decided in self.decided.items() if decided.key is None)
        if unkeyed:
            raise ValueError(f'module {self.module} per-test decisions name tests without a key: {unkeyed}')

    def keyed(self) -> Iterator[tuple[str, UnitKey, CacheDecision]]:
        """Each decided test's nodeid, key and decision."""
        for nodeid, decided in self.decided.items():
            if decided.key is not None:
                yield nodeid, decided.key, decided.decision

    def write_manifest(self, scratch: Path) -> Mapping[str, str]:
        """Write the plugin's replay manifest into *scratch*, where its verdicts
        will land too; the environment that names it to the plugin."""
        path = scratch / _MANIFEST_NAME
        manifest = {
            'format': REPLAY_MANIFEST_FORMAT,
            'verdict_dir': str(scratch),
            'tests': {nodeid: _manifest_entry(key, decision) for nodeid, key, decision in self.keyed()},
        }
        path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
        return MappingProxyType({REPLAY_ENV: str(path)})


def _manifest_entry(key: UnitKey, decision: CacheDecision) -> dict[str, object]:
    return {
        'decision': _PLUGIN_DECISION.get(decision.decision, 'miss'),
        'key': key.key,
        'evidence_event_id': None if decision.entry is None else decision.entry.evidence_event_id,
    }


@dataclass(frozen=True)
class Unreadable:
    """Why the plugin's verdict files could not be read."""

    reason: str


def read_verdict(scratch: Path) -> PerTestVerdict | Unreadable | None:
    """The plugin's verdict files in *scratch* read as one, since a chained test leg
    runs one pytest session per command; None when no session wrote one."""
    paths = sorted(scratch.glob(_VERDICT_GLOB))
    if not paths:
        return None
    replayed: dict[str, ReplayedTest] = {}
    outcomes: dict[str, Outcome] = {}
    for path in paths:
        try:
            verdict = _verdict(json.loads(path.read_text(encoding='utf-8')), path.name)
        except (OSError, ValueError, TypeError) as exc:
            return Unreadable(f'{path.name}: {type(exc).__name__}: {exc}')
        replayed.update((test.nodeid, test) for test in verdict.replayed)
        for nodeid, outcome in verdict.outcomes.items():
            earlier = outcomes.get(nodeid, outcome)
            outcomes[nodeid] = max(earlier, outcome, key=_OUTCOME_RANK.__getitem__)
    return PerTestVerdict(
        replayed=tuple(test for _nodeid, test in sorted(replayed.items())),
        outcomes=MappingProxyType(dict(sorted(outcomes.items()))),
    )


def _verdict(raw: object, where: str) -> PerTestVerdict:
    fields = wire_fields(raw, _VERDICT_FIELDS, where)
    verdict_format = typed_field(fields, 'format', int, where)
    if verdict_format != VERDICT_FORMAT:
        raise ValueError(f'{where}.format is {verdict_format}, expected {VERDICT_FORMAT}')
    replayed = typed_field(fields, 'replayed', list, where)
    outcomes = typed_field(fields, 'outcomes', dict, where)
    return PerTestVerdict(
        replayed=tuple(_replayed(item, f'{where}.replayed[{index}]') for index, item in enumerate(replayed)),
        outcomes=MappingProxyType({
            str(nodeid): _outcome(outcome, f'{where}.outcomes[{nodeid}]') for nodeid, outcome in outcomes.items()
        }),
    )


def _replayed(raw: object, where: str) -> ReplayedTest:
    fields = wire_fields(raw, _REPLAYED_FIELDS, where)
    return ReplayedTest(
        nodeid=typed_field(fields, 'nodeid', str, where),
        key=typed_field(fields, 'key', str, where),
        evidence_event_id=typed_field(fields, 'evidence_event_id', int, where),
    )


def _outcome(raw: object, where: str) -> Outcome:
    for outcome in OUTCOMES:
        if raw == outcome:
            return outcome
    raise ValueError(f'{where} is {raw!r}, not one of {OUTCOMES}')


def check(decisions: PerTestDecisions, verdict: PerTestVerdict) -> str | None:
    """Why *verdict* disagrees with *decisions*; None when each replayed test was
    decided HIT at the key and evidence it cites, and each reported outcome is of
    a decided test that did not replay."""
    for test in verdict.replayed:
        disagreement = _replay_disagreement(decisions.decided.get(test.nodeid), test)
        if disagreement is not None:
            return disagreement
    both = sorted(set(verdict.outcomes) & {test.nodeid for test in verdict.replayed})
    if both:
        return f'replayed and also ran: {", ".join(both)}'
    undecided = sorted(set(verdict.outcomes) - set(decisions.decided))
    if undecided:
        return f'reported outcomes for tests the manifest did not decide: {", ".join(undecided)}'
    return None


def _replay_disagreement(decided: UnitDecision | None, test: ReplayedTest) -> str | None:
    if decided is None or decided.key is None:
        return f'{test.nodeid} was replayed but not decided'
    decision = decided.decision
    if decision.decision is not Decision.HIT:
        return f'{test.nodeid} was replayed but decided {decision.decision}'
    if decided.key.key != test.key:
        return f'{test.nodeid} was replayed at key {test.key} but decided at key {decided.key.key}'
    evidence = None if decision.entry is None else decision.entry.evidence_event_id
    if evidence != test.evidence_event_id:
        return f'{test.nodeid} was replayed citing evidence {test.evidence_event_id} but decided citing {evidence}'
    return None
