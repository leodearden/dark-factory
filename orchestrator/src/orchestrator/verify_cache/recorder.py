"""What a verify result leaves for the verify-result cache, and writing it."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypeVar

from orchestrator.config import VerifyCacheConfig
from orchestrator.verify_cache import policy
from orchestrator.verify_cache.keys import UnitKey
from orchestrator.verify_cache.modes import CacheMode, VerifyRole
from orchestrator.verify_cache.policy import Admission, LegResult
from orchestrator.verify_cache.recording import Outcome
from orchestrator.verify_cache.registry import Candidate, Entry, Registry
from orchestrator.verify_cache.wire import typed_field, wire_fields
from orchestrator.verify_evidence import UnitOutcome, UnitTier, VerifyUnit, per_test_unit_id

logger = logging.getLogger(__name__)

_T = TypeVar('_T')


@dataclass(frozen=True)
class ReplayedTest:
    """A test the plugin deselected because its manifest decided it HIT, with the key and green it cited."""

    nodeid: str
    key: str
    evidence_event_id: int


@dataclass(frozen=True)
class PerTestVerdict:
    """What the plugin reported of a module's test leg: the tests it replayed, the
    outcome of each other test the manifest decided, by repo nodeid, and how many
    tests the manifest does not list ran."""

    replayed: tuple[ReplayedTest, ...]
    outcomes: Mapping[str, Outcome]
    ran_unlisted: int

    def __post_init__(self) -> None:
        if self.ran_unlisted < 0:
            raise ValueError(f'a verdict counts ran_unlisted={self.ran_unlisted} tests: a count is never negative')


@dataclass(frozen=True)
class LegRun:
    """One leg that ran, under the unit id it verifies; *tests* is what the plugin
    reported of a test leg whose tests were decided one by one."""

    unit_id: str
    leg: LegResult
    tests: PerTestVerdict | None = None


@dataclass(frozen=True)
class RecordedUnit:
    """A settled unit, its key, the leg that ran it, and the entry it replayed or would have.
    *admission* is a verdict reached before the recorder runs, either where the leg ran (A5)
    or the dispatcher's never-cache refusal."""

    unit: VerifyUnit
    key: UnitKey | None
    leg: LegResult | None
    entry: Entry | Candidate | None
    admission: Admission | None = None


@dataclass(frozen=True)
class ReportedUnit:
    """What a runner reports of one settled unit: its key, its admission, and the green it cites."""

    unit: VerifyUnit
    key: UnitKey | None
    admission: Admission | None
    entry: Candidate | None

    def recorded(self, admission: Admission | None) -> RecordedUnit:
        return RecordedUnit(self.unit, self.key, None, self.entry, admission)


@dataclass(frozen=True)
class CacheReport:
    """A remote verify's settled units, for the dispatcher's recorder (the dispatcher is the only writer, I8)."""

    units: tuple[ReportedUnit, ...]
    tree: ReportedUnit | None

    def record(self, role: VerifyRole, modes: VerifyCacheConfig, *, never_cache: frozenset[str]) -> CacheRecord:
        """This report as a settled record of *role* under *modes*; no leg ran on this host.
        Each unit of *never_cache* is refused whatever the runner admitted, and any of them
        in the verify refuses the tree."""
        never = Admission(False, policy.NEVER_CACHE_REFUSAL)
        tree_refusal = Admission(False, 'a never-cache module was in the verify') if never_cache else None
        return CacheRecord(
            role=role, modes=modes, legs=(),
            units=tuple(unit.recorded(never if unit.unit.unit in never_cache else unit.admission) for unit in self.units),
            tree=None if self.tree is None else self.tree.recorded(tree_refusal),
        )


@dataclass(frozen=True)
class CacheRecord:
    """Everything a verify leaves for recording its greens: the legs that ran, and once settled, its units."""

    role: VerifyRole
    modes: VerifyCacheConfig
    legs: tuple[LegRun, ...]
    units: tuple[RecordedUnit, ...] = ()
    tree: RecordedUnit | None = None

    @classmethod
    def concat(cls, records: Iterable[CacheRecord | None]) -> CacheRecord | None:
        """The legs of *records* as one record; None when any is None, or there are none."""
        collected = list(records)
        if not collected or any(record is None for record in collected):
            return None
        present = [record for record in collected if record is not None]
        first = present[0]
        return cls(
            role=first.role,
            modes=first.modes,
            legs=tuple(leg for record in present for leg in record.legs),
            units=tuple(unit for record in present for unit in record.units),
        )


@dataclass(frozen=True)
class VerifyEvidenceRef:
    """The verify event a recorded green cites: its row id and the facts that row records."""

    event_id: int
    run_id: str
    sha: str
    passed: bool


@dataclass(frozen=True)
class RecordOutcome:
    """The greens recorded, why, and the verdict on recording the tree's."""

    recorded: tuple[Entry, ...]
    reason: str
    tree: Admission


class CitedReplay(NamedTuple):
    """A replayed unit, and the ``(unit_id, key)`` of the entry it cites; None when it cites none."""

    unit_id: str
    cited: tuple[str, str] | None

    def described(self) -> str:
        if self.cited is None:
            return f'{self.unit_id} (cited no entry)'
        return f'{self.unit_id} (cited {self.cited[0]} key {self.cited[1]})'


@dataclass(frozen=True)
class ConsumeOutcome:
    """The entries consumed for a landing, the replayed units no live entry backs, and any registry error."""

    consumed: tuple[Entry, ...]
    unbacked: tuple[CitedReplay, ...]
    error: str | None
    reason: str

    @classmethod
    def refused(cls, unbacked: Sequence[CitedReplay], why: str) -> ConsumeOutcome:
        """Nothing consumed, because *why* holds for each of *unbacked*."""
        return cls((), tuple(unbacked), None, f'{why}: {_listed(unbacked, CitedReplay.described, ", ")}')

    @property
    def backs_every_hit(self) -> bool:
        return self.error is None and not self.unbacked


def report_of(record: CacheRecord, *, flake_suppressed: bool) -> CacheReport:
    """What a runner reports of *record*: each unit's admission is evaluated here, where
    its leg ran (A5); the tree's waits for the dispatcher's own verdict."""
    return CacheReport(
        units=tuple(
            _reported(unit, _admission(record, unit, flake_suppressed=flake_suppressed)) for unit in record.units
        ),
        tree=None if record.tree is None else _reported(record.tree, None),
    )


def cache_report_from_wire(raw: object) -> CacheReport | None:
    """The report *raw* encodes; None, logged, when it is malformed, so a bad report
    costs only its replays' backing, never the verdict (the flake_suppression_from_wire rule)."""
    try:
        fields = wire_fields(raw, _REPORT_FIELDS, 'CacheReport')
        tree = fields['tree']
        return CacheReport(
            units=tuple(
                _reported_from_wire(item, f'CacheReport.units[{index}]')
                for index, item in enumerate(typed_field(fields, 'units', list, 'CacheReport'))
            ),
            tree=None if tree is None else _reported_from_wire(tree, 'CacheReport.tree'),
        )
    except Exception as exc:
        logger.warning('verify_cache: dropped a malformed cache_report from the wire: %s: %s', type(exc).__name__, exc)
        return None


async def record_greens(
    registry: Registry, record: CacheRecord, *, flake_suppressed: bool, evidence: VerifyEvidenceRef | None,
) -> RecordOutcome:
    """Record every admitted green of *record* in one registry write, citing *evidence*; never raises."""
    if evidence is None:
        uncited = 'no verify evidence event id: the store returned no row for a green to cite'
        return RecordOutcome((), uncited, Admission(False, uncited))
    admissions = [(unit, _admission(record, unit, flake_suppressed=flake_suppressed)) for unit in record.units]
    keys = [unit.key for unit, admission in admissions if admission.admitted and unit.key is not None]
    tree = _tree_admission(record, admissions, evidence)
    if tree.admitted and record.tree is not None and record.tree.key is not None:
        keys.append(record.tree.key)
    try:
        recorded = await registry.record_greens(
            keys, evidence_event_id=evidence.event_id, run_id=evidence.run_id, sha=evidence.sha,
        )
    except Exception as exc:
        logger.warning('verify_cache.record_greens failed: %s: %s', type(exc).__name__, exc)
        return RecordOutcome((), f'registry unwritable: {type(exc).__name__}: {exc}', tree)
    refused = _listed(
        [(unit, admission) for unit, admission in admissions if not admission.admitted],
        lambda refusal: f'{refusal[0].unit.unit}: {refusal[1].reason}', '; ',
    )
    return RecordOutcome(recorded, f'recorded {len(recorded)}; refused [{refused}]; tree: {tree.reason}', tree)


async def consume_replayed(registry: Registry, record: CacheRecord, *, landing_sha: str | None) -> ConsumeOutcome:
    """Check that a live entry backs every replayed unit of *record*, naming the evidence event
    the unit names, and write those entries as consumed for *landing_sha* (I6); with no
    landing, only check. Never raises."""
    replayed = [unit for unit in (*record.units, *_tree_of(record)) if unit.unit.outcome is UnitOutcome.CACHE_HIT]
    if not replayed:
        return ConsumeOutcome((), (), None, 'no replayed unit to consume')
    through_tests = [unit for unit in replayed if unit.unit.replayed_through_tests]
    lacking = [_replay_of(unit) for unit in through_tests if not _carries_its_tests(record, unit)]
    if lacking:
        return ConsumeOutcome.refused(lacking, 'the record lacks a replayed test of')
    hits = [unit for unit in replayed if not unit.unit.replayed_through_tests]
    cited = dict.fromkeys(pair for unit in hits if (pair := _cited(unit)) is not None)
    try:
        live = {
            pair: entry for pair, entry in (await registry.view_of(cited)).entries.items() if isinstance(entry, Entry)
        }
        unbacked = [_replay_of(unit) for unit in hits if _cited(unit) not in live]
        if unbacked:
            return ConsumeOutcome.refused(unbacked, 'no live entry backs the replay of')
        elsewhere = [
            _replay_of(unit) for unit in hits
            if (pair := _cited(unit)) is not None and live[pair].evidence_event_id != unit.unit.evidence_event_id
        ]
        if elsewhere:
            return ConsumeOutcome.refused(elsewhere, 'the live entry cites another evidence event than the replay of')
        backing = tuple(live[pair] for pair in cited)
        if landing_sha is None:
            return ConsumeOutcome((), (), None, f'{len(backing)} live entries back every replay; no landing consumes them')
        await registry.consume(landing_sha, backing)
    except Exception as exc:
        logger.warning('verify_cache.consume_replayed failed: %s: %s', type(exc).__name__, exc)
        error = f'{type(exc).__name__}: {exc}'
        return ConsumeOutcome((), (), error, f'registry unreadable: {error}')
    return ConsumeOutcome(backing, (), None, f'consumed {len(backing)} entries for {landing_sha}')


#: How many items a reason names before it only counts the rest: a verify can settle thousands of test units.
_NAMED_IN_REASON = 10


def _listed(items: Sequence[_T], describe: Callable[[_T], str], separator: str) -> str:
    """The first _NAMED_IN_REASON of *items* described and joined by *separator*, then a count of the rest."""
    named = separator.join(describe(item) for item in items[:_NAMED_IN_REASON])
    rest = len(items) - _NAMED_IN_REASON
    return f'{named} … and {rest} more' if rest > 0 else named


def _carries_its_tests(record: CacheRecord, module: RecordedUnit) -> bool:
    """Whether *record* holds a replayed TEST unit, citing the same evidence, for
    each test *module* was replayed through; those units back its replay."""
    replayed_tests = {
        (unit.unit.unit, unit.unit.evidence_event_id) for unit in record.units
        if unit.unit.tier is UnitTier.TEST and unit.unit.outcome is UnitOutcome.CACHE_HIT
    }
    tally = module.unit.tests
    return tally is not None and all(
        (per_test_unit_id(hit.nodeid), hit.evidence_event_id) in replayed_tests for hit in tally.hits
    )


def _cited(unit: RecordedUnit) -> tuple[str, str] | None:
    return None if unit.entry is None else (unit.entry.unit_id, unit.entry.key)


def _replay_of(unit: RecordedUnit) -> CitedReplay:
    return CitedReplay(unit.unit.unit, _cited(unit))


def _admission(record: CacheRecord, unit: RecordedUnit, *, flake_suppressed: bool) -> Admission:
    if unit.admission is not None:
        return unit.admission
    if unit.unit.outcome is UnitOutcome.CACHE_HIT:
        return Admission(False, 'a replay is not new evidence')
    if unit.leg is None:
        return Admission(False, 'no leg ran for this unit')
    return policy.admissible(record.modes, record.role, dataclasses.replace(unit.leg, flake_suppressed=flake_suppressed))


def _tree_admission(
    record: CacheRecord, admissions: list[tuple[RecordedUnit, Admission]], evidence: VerifyEvidenceRef,
) -> Admission:
    blocking = [
        unit.unit.unit for unit, admission in admissions
        if not admission.admitted and unit.unit.outcome is not UnitOutcome.CACHE_HIT
    ]
    if record.modes.mode_for(record.role) is CacheMode.OFF:
        return Admission(False, f'verify cache is off for the {record.role} role')
    if record.tree is not None and record.tree.admission is not None and not record.tree.admission.admitted:
        return record.tree.admission
    if record.tree is None or record.tree.key is None:
        return Admission(False, 'the tree unit has no key')
    if record.tree.unit.outcome is UnitOutcome.CACHE_HIT:
        return Admission(False, 'the tree green was replayed')
    if not evidence.passed:
        return Admission(False, 'the verify verdict did not pass')
    if not admissions:
        return Admission(False, 'no unit ran')
    if blocking:
        return Admission(False, f'units neither admitted nor replayed: {", ".join(blocking)}')
    return Admission(True, 'a passing verdict whose every unit was admitted or replayed')


def _tree_of(record: CacheRecord) -> tuple[RecordedUnit, ...]:
    return () if record.tree is None else (record.tree,)


def _reported(unit: RecordedUnit, admission: Admission | None) -> ReportedUnit:
    entry = unit.entry.candidate if isinstance(unit.entry, Entry) else unit.entry
    return ReportedUnit(unit.unit, unit.key, admission, entry)


# A report is encoded field by field (``dataclasses.asdict``), so its keys are its fields.
_REPORT_FIELDS = frozenset(f.name for f in dataclasses.fields(CacheReport))
_REPORTED_FIELDS = frozenset(f.name for f in dataclasses.fields(ReportedUnit))
_KEY_FIELDS = frozenset(f.name for f in dataclasses.fields(UnitKey))


def _reported_from_wire(raw: object, where: str) -> ReportedUnit:
    fields = wire_fields(raw, _REPORTED_FIELDS, where)
    key, admission, entry = fields['key'], fields['admission'], fields['entry']
    return ReportedUnit(
        unit=VerifyUnit.from_dict(typed_field(fields, 'unit', dict, where)),
        key=None if key is None else _key_from_wire(key, f'{where}.key'),
        admission=None if admission is None else Admission.from_wire(admission, where=f'{where}.admission'),
        entry=None if entry is None else Candidate.from_wire(entry, where=f'{where}.entry'),
    )


def _key_from_wire(raw: object, where: str) -> UnitKey:
    fields = wire_fields(raw, _KEY_FIELDS, where)
    inputs = typed_field(fields, 'inputs', list, where)
    return UnitKey(
        unit_id=typed_field(fields, 'unit_id', str, where),
        tier=UnitTier(typed_field(fields, 'tier', str, where)),
        key=typed_field(fields, 'key', str, where),
        spec_hash=typed_field(fields, 'spec_hash', str, where),
        inputs=tuple((str(name), str(value)) for name, value in inputs),
    )
