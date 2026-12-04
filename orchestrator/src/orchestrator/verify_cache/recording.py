"""Per-test recordings: a green module run's per-test observations become the
registry's recordings, and this module decides when a recording is still live.

The observations come from the root plugin ``df_verify_cache_plugin.py`` in
record mode, one JSON shard per test process; a recording is what
``keys.test_unit_key`` keys a test by (plans/verify-result-cache-prd.md ζ1, A4).
What a recording keys a test by, and its known residuals: OPERATIONS.md §
"Per-test recordings".
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal, NamedTuple, TypeGuard, get_args

from orchestrator.verify_cache import tree_objects
from orchestrator.verify_cache.keys import RecordedInputs
from orchestrator.verify_cache.registry import Registry, TestRecording
from orchestrator.verify_cache.toolchain import ToolchainFingerprint
from orchestrator.verify_cache.wire import typed_field, wire_fields

#: Mirrors of df_verify_cache_plugin.py's names, which cannot import this
#: package; test_verify_cache_recording.py::TestContract pins their equality.
RECORD_ENV = 'DF_VERIFY_CACHE_RECORD'
RECORD_DIR_ENV = 'DF_VERIFY_CACHE_RECORD_DIR'
COVERAGE_ENV = 'COVERAGE_PROCESS_START'
SHARD_FORMAT = 2

#: A recording older than this is re-earned, never keyed.
RECORDING_MAX_AGE = timedelta(days=30)

Outcome = Literal['passed', 'failed', 'skipped']
OUTCOMES: tuple[Outcome, ...] = get_args(Outcome)

_SHARD_GLOB = 'shard-*.json'
_SHARD_FIELDS = frozenset({'format', 'session_reads', 'import_time', 'session_unkeyable', 'tests'})
_TEST_FIELDS = frozenset({
    'nodeid', 'test_file', 'conftests', 'covered', 'reads', 'unkeyable', 'repo_state', 'outcome',
})


class RecordingError(RuntimeError):
    """A record dir's shards cannot be read as observations."""


@dataclass(frozen=True)
class TestObservation:
    """What the plugin saw one test do: its file and conftest chain, the
    repository files it covered and read (its shard's session reads among
    them), its unkeyable accesses (its shard's among them), its repo_state
    marker, its outcome, and the repository modules its session imported."""

    nodeid: str
    test_file: str
    conftests: tuple[str, ...]
    covered: tuple[str, ...]
    reads: tuple[str, ...]
    unkeyable: tuple[str, ...]
    repo_state: bool
    outcome: Outcome
    import_time: tuple[str, ...]

    def __post_init__(self) -> None:
        if '::' not in self.nodeid:
            raise ValueError(f"observation nodeid {self.nodeid!r} names no test ('::')")
        if not _is_outcome(self.outcome):
            raise ValueError(f'observation {self.nodeid!r}: outcome {self.outcome!r} is not one of {OUTCOMES}')

    @property
    def pinned(self) -> tuple[str, ...]:
        """The paths a recording pins by oid: the test file, then each conftest."""
        return (self.test_file, *self.conftests)


class RefusalKind(StrEnum):
    FAILED = 'failed'
    SKIPPED = 'skipped'
    REPO_STATE = 'repo_state'
    UNKEYABLE = 'unkeyable'
    ABSENT = 'absent'


class Refused(NamedTuple):
    """One test record_module did not record, and why."""

    nodeid: str
    kind: RefusalKind
    reason: str


@dataclass(frozen=True)
class RecordOutcome:
    """How many of a module's tests were recorded, and each one refused."""

    recorded: int
    refused: tuple[Refused, ...]

    @property
    def unkeyable(self) -> tuple[Refused, ...]:
        return tuple(refused for refused in self.refused if refused.kind is RefusalKind.UNKEYABLE)

    @property
    def by_reason(self) -> Mapping[RefusalKind, int]:
        counts = Counter(refused.kind for refused in self.refused)
        return {kind: counts[kind] for kind in RefusalKind if counts[kind]}


@dataclass(frozen=True)
class RecordingLiveness:
    """A live recording's inputs, or why the recording may no longer key its test."""

    inputs: RecordedInputs | None
    reason: str | None

    def __post_init__(self) -> None:
        if (self.inputs is None) == (self.reason is None):
            raise ValueError('a recording liveness holds exactly one of inputs and a reason')


def read_shards(record_dir: Path) -> tuple[TestObservation, ...]:
    """Every shard in *record_dir* as observations sorted by nodeid. A shard
    that does not parse, or a nodeid two shards both hold, raises
    RecordingError naming the shard file and the field or nodeid."""
    found: dict[str, Path] = {}
    observations = []
    for path in sorted(record_dir.glob(_SHARD_GLOB)):
        for observation in _read_shard(path):
            if observation.nodeid in found:
                raise RecordingError(
                    f'test {observation.nodeid!r} is in two shards: {found[observation.nodeid]} and {path}',
                )
            found[observation.nodeid] = path
            observations.append(observation)
    return tuple(sorted(observations, key=lambda observation: observation.nodeid))


async def record_module(
    registry: Registry,
    repo: Path,
    tree_oid: str,
    module: str,
    observations: Iterable[TestObservation],
    *,
    environment: ToolchainFingerprint,
    sha: str,
) -> RecordOutcome:
    """Replace *module*'s recordings with one per recordable test of
    *observations*, pinned to tree *tree_oid* and recorded under
    *environment*; every other test is refused with its reason."""
    observed = tuple(observations)
    oids = await tree_objects.object_ids(
        repo, tree_oid, sorted({path for observation in observed for path in _tree_held(observation)}),
    )
    present = {path: oid for path, oid in oids.items() if oid is not None}
    recorded_at = datetime.now(UTC)
    recordings, refusals = [], []
    for observation in observed:
        refused = _refusal(observation, present)
        if refused is None:
            recordings.append(_recording(module, observation, present, environment, sha, recorded_at))
        else:
            refusals.append(refused)
    written = await registry.replace_module_recordings(module, recordings)
    return RecordOutcome(written, tuple(refusals))


def coverage_rc(tree: Path, data_dir: Path) -> str:
    """The coverage rc a recorded session runs under: named by COVERAGE_ENV, it
    makes coverage's installed ``a1_coverage.pth`` start ctrace coverage of
    *tree* at interpreter startup in every Python process of the session,
    each writing its own data file under *data_dir*."""
    return '\n'.join((
        '[run]',
        'core = ctrace',
        f'include = {tree}/*',
        f'omit = {tree}/.venv/*',
        f'data_file = {data_dir}/.coverage',
        'parallel = true',
        '',
    ))


def liveness(recording: TestRecording, toolchain: ToolchainFingerprint, now: datetime) -> RecordingLiveness:
    """*recording*'s inputs while it is at most RECORDING_MAX_AGE old and was
    recorded under *toolchain*'s interpreter and uv.lock blob."""
    reason = _dead_reason(recording, toolchain, now)
    return RecordingLiveness(recording.inputs if reason is None else None, reason)


def _read_shard(path: Path) -> tuple[TestObservation, ...]:
    try:
        return _shard_observations(json.loads(path.read_text(encoding='utf-8')), path.name)
    except (OSError, ValueError, TypeError) as exc:
        raise RecordingError(f'verify-cache shard {path}: {exc}') from exc


def _shard_observations(raw: object, where: str) -> tuple[TestObservation, ...]:
    shard_format = raw.get('format') if isinstance(raw, dict) else None
    if type(shard_format) is not int or shard_format != SHARD_FORMAT:
        raise ValueError(f'{where}.format is {shard_format!r}; this reader reads format {SHARD_FORMAT}')
    fields = wire_fields(raw, _SHARD_FIELDS, where)
    session = _SessionFields(
        reads=_strings(fields, 'session_reads', where),
        import_time=tuple(sorted(set(_strings(fields, 'import_time', where)))),
        unkeyable=_strings(fields, 'session_unkeyable', where),
    )
    tests = typed_field(fields, 'tests', list, where)
    return tuple(_observation(test, session, f'{where}.tests[{index}]') for index, test in enumerate(tests))


class _SessionFields(NamedTuple):
    """What a shard says of its whole session, shared by each of its tests."""

    reads: tuple[str, ...]
    import_time: tuple[str, ...]
    unkeyable: tuple[str, ...]


def _observation(raw: object, session: _SessionFields, where: str) -> TestObservation:
    fields = wire_fields(raw, _TEST_FIELDS, where)
    outcome = typed_field(fields, 'outcome', str, where)
    if not _is_outcome(outcome):
        raise ValueError(f'{where}.outcome {outcome!r} is not one of {OUTCOMES}')
    return TestObservation(
        nodeid=typed_field(fields, 'nodeid', str, where),
        test_file=typed_field(fields, 'test_file', str, where),
        conftests=_strings(fields, 'conftests', where),
        covered=_strings(fields, 'covered', where),
        reads=tuple(sorted({*_strings(fields, 'reads', where), *session.reads})),
        unkeyable=tuple(sorted({*_strings(fields, 'unkeyable', where), *session.unkeyable})),
        repo_state=typed_field(fields, 'repo_state', bool, where),
        outcome=outcome,
        import_time=session.import_time,
    )


def _strings(fields: Mapping[str, object], name: str, where: str) -> tuple[str, ...]:
    values = typed_field(fields, name, list, where)
    for index, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f'{where}.{name}[{index}] must be str, got {type(value).__name__} {value!r}')
    return tuple(values)


def _is_outcome(value: str) -> TypeGuard[Outcome]:
    return value in OUTCOMES


def _tree_held(observation: TestObservation) -> tuple[str, ...]:
    """The paths a recordable test needs in the tree: those it pins, and the code it ran."""
    return (*observation.pinned, *observation.covered)


_OUTCOME_REFUSALS: Mapping[str, RefusalKind] = {'failed': RefusalKind.FAILED, 'skipped': RefusalKind.SKIPPED}


def _refusal(observation: TestObservation, present: Mapping[str, str]) -> Refused | None:
    """Why *observation* may not be recorded in a tree holding *present*, or None when it may."""
    nodeid = observation.nodeid
    if observation.outcome in _OUTCOME_REFUSALS:
        return Refused(nodeid, _OUTCOME_REFUSALS[observation.outcome], f'outcome {observation.outcome}')
    if observation.repo_state:
        return Refused(nodeid, RefusalKind.REPO_STATE, 'marked repo_state: it reads repository state')
    if observation.unkeyable:
        return Refused(nodeid, RefusalKind.UNKEYABLE, f'unkeyable input: {"; ".join(observation.unkeyable)}')
    absent = [path for path in _tree_held(observation) if path not in present]
    if absent:
        return Refused(nodeid, RefusalKind.ABSENT, f'not in the recorded tree: {", ".join(absent)}')
    return None


def _recording(
    module: str,
    observation: TestObservation,
    present: Mapping[str, str],
    environment: ToolchainFingerprint,
    sha: str,
    recorded_at: datetime,
) -> TestRecording:
    pinned = observation.pinned
    keyed_by_oid = {*pinned, *observation.covered, *observation.reads}
    return TestRecording(
        module=module,
        nodeid=observation.nodeid,
        inputs=RecordedInputs(
            test_file=(observation.test_file, present[observation.test_file]),
            conftest_chain=tuple((path, present[path]) for path in observation.conftests),
            reads=tuple(sorted({*observation.covered, *observation.reads}.difference(pinned))),
            import_time=tuple(sorted(set(observation.import_time) - keyed_by_oid)),
        ),
        interpreter=environment.interpreter,
        uv_lock_blob=environment.uv_lock_blob,
        sha=sha,
        recorded_at=recorded_at,
    )


def _dead_reason(recording: TestRecording, toolchain: ToolchainFingerprint, now: datetime) -> str | None:
    age = now - recording.recorded_at
    if age > RECORDING_MAX_AGE:
        return f'recorded {age.days} days ago, older than RECORDING_MAX_AGE ({RECORDING_MAX_AGE.days} days)'
    for field, recorded, current in (
        ('interpreter', recording.interpreter, toolchain.interpreter),
        ('uv_lock_blob', recording.uv_lock_blob, toolchain.uv_lock_blob),
    ):
        if recorded != current:
            return f'recorded under {field} {recorded!r}, now {current!r}'
    return None
