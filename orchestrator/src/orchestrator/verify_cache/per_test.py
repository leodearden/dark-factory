"""The per-test tier: which recorded tests of a module replay, and what the plugin reported of them.

The dispatcher decides each recorded test of a module (plans/verify-result-cache-prd.md
§ Per-test tier → Replay) and hands its decisions to the root plugin
``df_verify_cache_plugin.py`` as a replay manifest. The plugin deselects the tests
decided HIT and writes a verdict naming what it replayed and how every other
manifest test ran.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

from orchestrator.config import VerifyCacheConfig
from orchestrator.verify_cache import keys, policy, recording, tree_objects
from orchestrator.verify_cache.decisions import UnitDecision, settled_outcome
from orchestrator.verify_cache.keys import RecordedInputs, UnitKey
from orchestrator.verify_cache.modes import VerifyRole
from orchestrator.verify_cache.policy import Admission, CacheDecision, Decision, Unavailable
from orchestrator.verify_cache.recorder import PerTestVerdict, RecordedUnit, ReplayedTest
from orchestrator.verify_cache.recording import OUTCOMES, Outcome
from orchestrator.verify_cache.registry import Registry, RegistryView
from orchestrator.verify_cache.toolchain import ToolchainFingerprint
from orchestrator.verify_cache.wire import typed_field, wire_fields
from orchestrator.verify_evidence import (
    GREEN_OUTCOMES,
    PerTestHit,
    PerTestTally,
    UnitOutcome,
    UnitTier,
    VerifyUnit,
)
from orchestrator.verify_plan import PlannedRun

logger = logging.getLogger(__name__)

#: Mirrors of df_verify_cache_plugin.py's replay names, which cannot import this
#: package; test_verify_cache_per_test.py::TestContract pins their equality.
REPLAY_ENV = 'DF_VERIFY_CACHE_REPLAY'
REPLAY_MANIFEST_FORMAT = 1
VERDICT_FORMAT = 1

_MANIFEST_NAME = 'manifest.json'
_VERDICT_GLOB = 'verdict-*.json'
_VERDICT_FIELDS = frozenset({'format', 'replayed', 'outcomes', 'ran_unlisted'})
_REPLAYED_FIELDS = frozenset({'nodeid', 'key', 'evidence_event_id'})
#: The plugin deselects a HIT and runs every other test, so any decision but these reads as a miss.
_PLUGIN_DECISION: Mapping[Decision, str] = MappingProxyType({Decision.HIT: 'hit', Decision.WOULD_HIT: 'would_hit'})
_OUTCOME_OF: Mapping[str, Outcome] = MappingProxyType({outcome: outcome for outcome in OUTCOMES})
#: When chained sessions report one test twice, the worse outcome stands.
_OUTCOME_RANK: Mapping[Outcome, int] = MappingProxyType({'skipped': 0, 'passed': 1, 'failed': 2})


@dataclass(frozen=True)
class PerTestDecisions:
    """The decision of each keyed recorded test of *module*, by repo nodeid; *reason*
    says how keying its recordings fared, and the module's test unit carries it."""

    module: str
    decided: Mapping[str, UnitDecision]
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


@dataclass(frozen=True)
class ModuleTestKeys:
    """The key of each live recorded test of *module* in one tree, by repo nodeid;
    why each other recording keys nothing; and how the keying fared."""

    module: str
    keys: Mapping[str, UnitKey]
    unkeyed: Mapping[str, str]
    reason: str


async def key_module_tests(
    registry: Registry,
    worktree: Path,
    tree: str,
    module: str,
    run: PlannedRun,
    toolchain: ToolchainFingerprint,
    now: datetime,
) -> ModuleTestKeys:
    """Key *module*'s recorded tests in tree oid *tree* of *worktree*, under the
    module's own *toolchain*, reading every path in one batch. Never raises (I2):
    a failure keys no test, and its reason says why."""
    try:
        keyed, unkeyed = await _keyed_tests(registry, worktree, tree, module, run, toolchain, now)
    except Exception as exc:
        logger.warning('verify_cache.per_test: keying module %s failed: %s: %s', module, type(exc).__name__, exc)
        failed = f'per-test keying of module {module} failed: {type(exc).__name__}: {exc}'
        return ModuleTestKeys(module, MappingProxyType({}), MappingProxyType({}), failed)
    return ModuleTestKeys(module, MappingProxyType(keyed), MappingProxyType(unkeyed), _keyed_of(module, keyed, unkeyed))


def _keyed_of(module: str, keyed: Mapping[str, UnitKey], unkeyed: Mapping[str, str]) -> str:
    """How many of *module*'s recordings were keyed, and, when some were not, why the first of those was not."""
    counted = f'keyed {len(keyed)} of {len(keyed) + len(unkeyed)} recorded tests of module {module}'
    if not unkeyed:
        return counted
    nodeid = min(unkeyed)
    return f'{counted}; {len(unkeyed)} unkeyed, first {nodeid}: {unkeyed[nodeid]}'


async def _keyed_tests(
    registry: Registry,
    worktree: Path,
    tree: str,
    module: str,
    run: PlannedRun,
    toolchain: ToolchainFingerprint,
    now: datetime,
) -> tuple[dict[str, UnitKey], dict[str, str]]:
    live: dict[str, RecordedInputs] = {}
    unkeyed: dict[str, str] = {}
    for nodeid, stored in (await registry.test_recordings(module)).items():
        alive = recording.liveness(stored, toolchain, now)
        if alive.inputs is None:
            unkeyed[nodeid] = alive.reason or 'not live'
        else:
            live[nodeid] = alive.inputs
    if not live:
        return {}, unkeyed
    oids = await tree_objects.keyed_ids(worktree, tree, sorted({path for inputs in live.values() for path in inputs.paths}))
    prints = await _import_prints(
        worktree, tree, sorted({path for inputs in live.values() for path in inputs.import_paths}),
    )
    keyed: dict[str, UnitKey] = {}
    for nodeid, inputs in live.items():
        key = keys.test_unit_key(nodeid, inputs, oids, prints, run, toolchain)
        if key is None:
            unkeyed[nodeid] = 'its test file or a conftest changed since it was recorded (A4: re-record, never key)'
        else:
            keyed[nodeid] = key
    return keyed, unkeyed


async def _import_prints(worktree: Path, tree: str, paths: Iterable[str]) -> dict[str, str | None]:
    """keys.py::read_import_prints, with the AST work off the event loop (INV-8)."""
    contents = await tree_objects.blob_bytes(worktree, tree, paths)
    return await asyncio.to_thread(_prints_of, contents)


def _prints_of(contents: Mapping[str, bytes | None]) -> dict[str, str | None]:
    return {path: None if source is None else keys.import_print(source) for path, source in contents.items()}


def decide_module_tests(
    keyed: ModuleTestKeys,
    modes: VerifyCacheConfig,
    role: VerifyRole,
    view: RegistryView | Unavailable,
    now: datetime,
) -> PerTestDecisions:
    """Each keyed test of *keyed* decided against *view*, the verify's one consulted
    view. A never-cache module is never keyed, so no test here is never-cache."""
    decided = {
        nodeid: UnitDecision(key, policy.decide(modes, role, key, view, never_cache=False, now=now))
        for nodeid, key in keyed.keys.items()
    }
    return PerTestDecisions(keyed.module, MappingProxyType(decided), keyed.reason)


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
    ran_unlisted = 0
    for path in paths:
        try:
            verdict = _verdict(json.loads(path.read_text(encoding='utf-8')), path.name)
        except (OSError, ValueError, TypeError) as exc:
            return Unreadable(f'{path.name}: {type(exc).__name__}: {exc}')
        replayed.update((test.nodeid, test) for test in verdict.replayed)
        for nodeid, outcome in verdict.outcomes.items():
            earlier = outcomes.get(nodeid, outcome)
            outcomes[nodeid] = max(earlier, outcome, key=_OUTCOME_RANK.__getitem__)
        ran_unlisted += verdict.ran_unlisted
    return PerTestVerdict(
        replayed=tuple(test for _nodeid, test in sorted(replayed.items())),
        outcomes=MappingProxyType(dict(sorted(outcomes.items()))),
        ran_unlisted=ran_unlisted,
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
        ran_unlisted=typed_field(fields, 'ran_unlisted', int, where),
    )


def _replayed(raw: object, where: str) -> ReplayedTest:
    fields = wire_fields(raw, _REPLAYED_FIELDS, where)
    return ReplayedTest(
        nodeid=typed_field(fields, 'nodeid', str, where),
        key=typed_field(fields, 'key', str, where),
        evidence_event_id=typed_field(fields, 'evidence_event_id', int, where),
    )


def _outcome(raw: object, where: str) -> Outcome:
    outcome = _OUTCOME_OF.get(raw) if isinstance(raw, str) else None
    if outcome is None:
        raise ValueError(f'{where} is {raw!r}, not one of {OUTCOMES}')
    return outcome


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


_RAN: Mapping[Outcome, UnitOutcome] = MappingProxyType({'passed': UnitOutcome.RAN_GREEN, 'failed': UnitOutcome.RAN_RED})


def settle_module_tests(
    decisions: PerTestDecisions, verdict: PerTestVerdict | None, module: RecordedUnit,
) -> tuple[RecordedUnit, tuple[RecordedUnit, ...]]:
    """*module*, the module test unit as the module tier settled it, refined by what
    the plugin reported of its tests (*verdict*, None when it reported nothing); and
    a TEST-tier unit for each decided test that replayed or ran. The module unit's
    reason ends by saying how keying its recorded tests fared."""
    settled, tests = (module, ()) if verdict is None else _settled_by_verdict(decisions, verdict, module)
    unit = settled.unit
    reason = '; '.join(part for part in (unit.reason, f'per-test tier: {decisions.reason}') if part)
    return dataclasses.replace(settled, unit=dataclasses.replace(unit, reason=reason)), tests


def _settled_by_verdict(
    decisions: PerTestDecisions, verdict: PerTestVerdict, module: RecordedUnit,
) -> tuple[RecordedUnit, tuple[RecordedUnit, ...]]:
    """A skip is not a pass, so a skipped test is no unit. Each test unit carries
    the module leg, so a test green is admitted exactly when the module leg is
    clean. Once any test replayed, the module's own green is refused: a replay is
    not new evidence."""
    keyed = {nodeid: (key, decision) for nodeid, key, decision in decisions.keyed()}
    replays = [
        (test.nodeid, _test_unit(*keyed[test.nodeid], None, module)) for test in verdict.replayed if test.nodeid in keyed
    ]
    ran = [
        (nodeid, _test_unit(*keyed[nodeid], _RAN[outcome], module))
        for nodeid, outcome in verdict.outcomes.items() if outcome in _RAN and nodeid in keyed
    ]
    tally = _tally(replays, ran)
    unit = dataclasses.replace(module.unit, tests=tally)
    tests = tuple(test for _nodeid, test in (*replays, *ran))
    if not replays:
        return dataclasses.replace(module, unit=unit), tests
    if _wholly_replayed(module, verdict):
        unit = dataclasses.replace(
            unit, outcome=UnitOutcome.CACHE_HIT, evidence_event_id=None,
            reason=f'replayed through its tests: each of the {len(replays)} it collected replayed a recorded green',
        )
    refused = Admission(False, f'{len(replays)} of its tests replayed recorded greens: a replay is not new evidence')
    return dataclasses.replace(module, unit=unit, admission=refused), tests


def _test_unit(key: UnitKey, decision: CacheDecision, ran: UnitOutcome | None, module: RecordedUnit) -> RecordedUnit:
    outcome, evidence = settled_outcome(decision, ran)
    unit = VerifyUnit(key.unit_id, UnitTier.TEST, key.key, outcome, evidence, decision.reason)
    return RecordedUnit(unit, key, module.leg, decision.entry)


def _tally(replays: list[tuple[str, RecordedUnit]], ran: list[tuple[str, RecordedUnit]]) -> PerTestTally:
    counts = Counter(test.unit.outcome for _nodeid, test in (*replays, *ran))
    return PerTestTally(
        cache_hit=counts[UnitOutcome.CACHE_HIT],
        would_hit=counts[UnitOutcome.WOULD_HIT],
        ran_green=counts[UnitOutcome.RAN_GREEN] + counts[UnitOutcome.UNAVAILABLE],
        ran_red=counts[UnitOutcome.RAN_RED],
        hits=tuple(_hit(nodeid, test) for nodeid, test in replays),
        leaks=tuple(_hit(nodeid, test) for nodeid, test in ran if test.unit.would_have_leaked),
    )


def _hit(nodeid: str, test: RecordedUnit) -> PerTestHit:
    evidence = test.unit.evidence_event_id
    if evidence is None:
        raise ValueError(f'{test.unit.unit} cites no evidence event')
    return PerTestHit(nodeid, evidence)


def _wholly_replayed(module: RecordedUnit, verdict: PerTestVerdict) -> bool:
    """Whether the module leg ran green with every test it collected replayed: the
    plugin reported no test running, listed or not, and junit, when the leg wrote
    one, counted none."""
    leg = module.leg
    return (
        module.unit.outcome in GREEN_OUTCOMES and not verdict.outcomes and verdict.ran_unlisted == 0
        and leg is not None and leg.junit_tests in (None, 0)
    )
