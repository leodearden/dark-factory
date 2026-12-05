"""The verify-result cache's per-test observer: what each test read, as keyable
repository inputs or as an unkeyable access, recorded for the offline lane and
enforced on the task role (plans/verify-result-cache-prd.md § Per-test tier);
and its replayer, which deselects the tests a dispatcher's manifest decided to
replay and reports what the session replayed and ran.

Why recording rides coverage started at interpreter startup, what a
recording keys a test by (session inputs and shared-fixture setups among
them), and its known residuals: OPERATIONS.md § "Per-test recordings".
"""
from __future__ import annotations

import ast
import asyncio
import builtins
import functools
import glob
import importlib.util
import inspect
import io
import ipaddress
import json
import linecache
import os
import pathlib
import re
import shlex
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from functools import cached_property
from pathlib import Path
from types import FrameType, MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import coverage

RECORD_ENV = 'DF_VERIFY_CACHE_RECORD'
RECORD_DIR_ENV = 'DF_VERIFY_CACHE_RECORD_DIR'
ENFORCE_ENV = 'DF_VERIFY_CACHE_ENFORCE_REPO_STATE'
ROLE_ENV = 'DF_VERIFY_ROLE'
COVERAGE_ENV = 'COVERAGE_PROCESS_START'
REPLAY_ENV = 'DF_VERIFY_CACHE_REPLAY'
REPLAY_MANIFEST_FORMAT = 1
VERDICT_FORMAT = 1
REPO_STATE_MARKER = 'repo_state'
SHARD_FORMAT = 2
REPO_ROOT = Path(__file__).resolve().parent

#: The plugin's own environment contract, hidden from every test so its child
#: processes neither record, enforce nor replay; DF_VERIFY_ROLE is verify's, not ours.
_SESSION_ONLY_ENV = (RECORD_ENV, RECORD_DIR_ENV, ENFORCE_ENV, COVERAGE_ENV, REPLAY_ENV)

PLUGIN_NAME = 'df-verify-cache'
REPLAY_PLUGIN_NAME = 'df-verify-cache-replay'
#: The config.workeroutput key an xdist worker hands its replayed nodeids to the controller under.
_WORKER_REPLAYED = 'df_verify_cache_replayed'
_MARKER_LINE = (
    f'{REPO_STATE_MARKER}: the test reads state outside the tracked tree (home, data/, the network, '
    'a subprocess in the repo); the verify-result cache never records or replays it'
)
_KERNEL_ROOTS = (Path('/proc'), Path('/sys'), Path('/dev'))
_PYTHON_LAUNCHER = re.compile(r'(python[0-9.]*|uv|uvx)')
_GIT_LOCATION_ENV = ('GIT_DIR', 'GIT_WORK_TREE')
_SWITCH_VALUES = ('0', '1')
_INFRASTRUCTURE_PACKAGES = (
    '_pytest', 'pytest', 'pluggy', 'xdist', 'execnet', 'coverage', 'pytest_cov', 'pytest_timeout',
)
_INFRASTRUCTURE_ROOT_FILES = ('df_verify_cache_plugin.py',)
_TRANSPARENT_ROOT_FILES = ('df_pytest_isolation.py', 'df_pytest_child_env.py')
_ENFORCEMENT_ADVICE = (
    'A test that reads outside the tracked tree, runs a subprocess in the repository or opens a network '
    f'connection must declare it with @pytest.mark.{REPO_STATE_MARKER} '
    '(plans/verify-result-cache-prd.md § Per-test tier).'
)


class ReadClass(StrEnum):
    """What one access is to the per-test key: ignored, keyed, or unkeyable."""

    SCRATCH = 'scratch'
    ENVIRONMENT = 'environment'
    KERNEL = 'kernel'
    REPO = 'repo'
    UNKEYABLE = 'unkeyable'


class AccessKind(StrEnum):
    READ = 'read'
    SUBPROCESS = 'subprocess'
    CONNECT = 'connect'


@dataclass(frozen=True)
class ObservationScope:
    """Where one session's accesses can land: its repository and the files git
    tracks there, its scratch dirs, and the interpreter's install roots."""

    repo_root: Path
    test_tmp: Path
    system_tmp: Path
    environment_roots: tuple[Path, ...]
    tracked: frozenset[str]

    @cached_property
    def tracked_directories(self) -> frozenset[str]:
        """Every directory holding a tracked path, below the repository root."""
        return frozenset(
            parent.as_posix() for path in self.tracked for parent in pathlib.PurePosixPath(path).parents
            if parent.as_posix() != '.'
        )


@dataclass(frozen=True)
class Spawn:
    """What a subprocess was asked to run: its argv strings, the paths its
    environment points git at, and whether its executable runs Python, which
    imports repository code through the editable install."""

    argv: tuple[str, ...] = ()
    git_locations: tuple[str, ...] = ()
    runs_python: bool = False


_NO_SPAWN_DETAIL = Spawn()

@dataclass(frozen=True)
class Access:
    """One classified access; *repo_path* is set exactly for a REPO read."""

    kind: AccessKind
    target: str
    read_class: ReadClass
    reason: str
    repo_path: str | None = None

    def __post_init__(self) -> None:
        if (self.read_class is ReadClass.REPO) != (self.repo_path is not None):
            raise ValueError(f'{self.kind} {self.target}: repo_path {self.repo_path!r} for class {self.read_class}')
        if not self.reason:
            raise ValueError(f'{self.kind} {self.target}: a classification needs a reason')

    def describe(self) -> str:
        return f'{self.kind} {self.target}: {self.reason}'


@dataclass(frozen=True)
class Modes:
    """What the environment asks of this session: record into *record_dir*,
    enforce, replay the manifest at *replay*, or none of these."""

    record_dir: Path | None
    enforce: bool
    replay: Path | None

    @property
    def observes(self) -> bool:
        return self.record_dir is not None or self.enforce

    @property
    def inert(self) -> bool:
        return not self.observes and self.replay is None


class _Place(Enum):
    TEST_TMP = 'the session basetemp'
    ENVIRONMENT = 'an interpreter install root'
    KERNEL = 'a kernel pseudo-filesystem'
    REPO = 'the repository'
    SYSTEM_TMP = 'the system tmp'
    ELSEWHERE = 'outside the repository and the scratch dirs'


def classify_read(path: str | os.PathLike[str], scope: ObservationScope, *, existed: bool, cwd: Path) -> Access:
    """A read of *path* (relative to *cwd*) that did or did not exist when opened."""
    return _classify_absolute_read(_absolute(path, cwd), scope, existed=existed)


def _classify_absolute_read(target: str, scope: ObservationScope, *, existed: bool) -> Access:
    place = _place(target, scope)
    if place is _Place.REPO:
        return _repo_read(target, scope, existed=existed)
    read_class = {
        _Place.TEST_TMP: ReadClass.SCRATCH,
        _Place.ENVIRONMENT: ReadClass.ENVIRONMENT,
        _Place.KERNEL: ReadClass.KERNEL,
        _Place.SYSTEM_TMP: ReadClass.SCRATCH,
        _Place.ELSEWHERE: ReadClass.UNKEYABLE,
    }[place]
    return Access(AccessKind.READ, target, read_class, f'{target} lies in {place.value}')


def classify_listing(path: str | os.PathLike[str], scope: ObservationScope, *, existed: bool, cwd: Path) -> Access:
    """A listing of the directory *path* (relative to *cwd*). A tracked
    repository directory is keyed by its tree, so a file added there moves the
    key; a repository directory git tracks nothing in is unkeyable."""
    return _classify_absolute_listing(_absolute(path, cwd), scope, existed=existed)


def _classify_absolute_listing(target: str, scope: ObservationScope, *, existed: bool) -> Access:
    if _place(target, scope) is not _Place.REPO:
        return _classify_absolute_read(target, scope, existed=existed)
    repo_path = target[len(os.fspath(scope.repo_root)) + 1:] or '.'
    if repo_path in scope.tracked_directories:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'listing of tracked directory {repo_path!r}', repo_path)
    if not existed:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'untracked path {repo_path!r} was absent', repo_path)
    return Access(
        AccessKind.READ, target, ReadClass.UNKEYABLE,
        f'listing of repository directory {repo_path!r}, which is not a tracked directory',
    )


def classify_subprocess(
    cwd: str | os.PathLike[str] | None, scope: ObservationScope, *, process_cwd: Path, spawn: Spawn = _NO_SPAWN_DETAIL,
) -> Access:
    """A subprocess started in *cwd*, or in *process_cwd* when it names none. One
    in the repository can read anything there, as can one running Python (it
    imports repository code) or one whose argv or git environment names a
    repository path, wherever it runs: each is unkeyable. Otherwise it is the
    host's or the test's own."""
    target = _absolute(process_cwd if cwd is None else cwd, process_cwd)
    place = _place(target, scope)
    if place is _Place.REPO:
        return Access(AccessKind.SUBPROCESS, target, ReadClass.UNKEYABLE, f'subprocess runs in the repository at {target}')
    if spawn.runs_python:
        return Access(
            AccessKind.SUBPROCESS, target, ReadClass.UNKEYABLE,
            f'subprocess at {target} runs Python ({spawn.argv[0] if spawn.argv else "?"}), which imports repository code',
        )
    for named in (*_argument_paths(spawn.argv), *spawn.git_locations):
        if _place(_absolute(named, target), scope) is _Place.REPO:
            return Access(
                AccessKind.SUBPROCESS, target, ReadClass.UNKEYABLE,
                f'subprocess at {target} names the repository path {_absolute(named, target)}',
            )
    read_class = ReadClass.SCRATCH if place in (_Place.TEST_TMP, _Place.SYSTEM_TMP) else ReadClass.ENVIRONMENT
    return Access(AccessKind.SUBPROCESS, target, read_class, f'subprocess runs in {place.value} at {target}')


def classify_connect(family: int, address: object, scope: ObservationScope, *, bound: Collection[int]) -> Access:
    """A connection to *address*: keyless only to a loopback port this process
    bound, or to a unix socket under the session basetemp."""
    if family == socket.AF_UNIX and isinstance(address, str | bytes):
        target = os.fsdecode(address)
        if target.startswith('/') and _under(os.path.normpath(target), scope.test_tmp):
            return Access(AccessKind.CONNECT, target, ReadClass.SCRATCH, f'unix socket {target} under the session basetemp')
        return Access(AccessKind.CONNECT, target, ReadClass.UNKEYABLE, f'connection to unix socket {target}')
    if family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and len(address) >= 2:
        host, port = str(address[0]), address[1]
        target = f'{host}:{port}'
        if _is_loopback(host) and port in bound:
            return Access(AccessKind.CONNECT, target, ReadClass.SCRATCH, f'connection to {target}, a port this process bound')
        return Access(
            AccessKind.CONNECT, target, ReadClass.UNKEYABLE,
            f'connection to {target}, not a loopback port this process bound',
        )
    return Access(AccessKind.CONNECT, repr(address), ReadClass.UNKEYABLE, f'connection on family {family} to {address!r}')


def modes_from_environ(environ: Mapping[str, str]) -> Modes:
    """The session's modes; a malformed variable is a usage error naming it."""
    record = _switch(environ, RECORD_ENV)
    enforce = _switch(environ, ENFORCE_ENV) and environ.get(ROLE_ENV) == 'task'
    return Modes(_record_dir(environ) if record else None, enforce, _replay_manifest_path(environ))


def arm_verify_cache_plugin(config: pytest.Config) -> None:
    """Register the ``repo_state`` marker, the observer when the environment asks
    to record or enforce, and the replayer when it names a replay manifest, from
    every test root's ``pytest_configure``."""
    if config.pluginmanager.has_plugin(PLUGIN_NAME) or _MARKER_LINE in config.getini('markers'):
        return
    config.addinivalue_line('markers', _MARKER_LINE)
    modes = modes_from_environ(os.environ)
    if modes.observes:
        config.pluginmanager.register(_VerifyCachePlugin(modes), PLUGIN_NAME)
    if modes.replay is not None:
        config.pluginmanager.register(_ReplayPlugin(read_replay_manifest(modes.replay), config), REPLAY_PLUGIN_NAME)


Classify = Callable[[ObservationScope], Access]


@dataclass
class _ItemObservation:
    """One item's accesses, held unclassified until a phase ends with the scope known."""

    pending: list[Classify] = field(default_factory=list)
    classified: int = 0
    accesses: dict[str, tuple[Access, ...]] = field(default_factory=dict)
    outcomes: dict[str, str] = field(default_factory=dict)

    def close_phase(self, when: str, scope: ObservationScope) -> tuple[Access, ...]:
        new = self.pending[self.classified:]
        self.classified += len(new)
        self.accesses[when] = tuple(dict.fromkeys(classify(scope) for classify in new))
        return self.accesses[when]


class _VerifyCachePlugin:
    """Observes each item's reads, spawns and connections, and fails a passing
    phase with an unkeyable one when enforcing."""

    def __init__(self, modes: Modes) -> None:
        self._modes = modes
        self._environment_roots = _environment_roots()
        self._origins = _OriginIndex(self._environment_roots)
        self._bound: set[int] = set()
        self._tracked: frozenset[str] = frozenset()
        self._scope: ObservationScope | None = None
        self._observation: _ItemObservation | None = None
        self._collection = _ItemObservation()
        self._recorder = None if modes.record_dir is None else _Recorder(modes.record_dir, self._environment_roots)

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        """Read the tracked paths before any test, so a git failure ends the
        session as a usage error rather than erroring every test's setup."""
        self._tracked = _tracked_paths(REPO_ROOT)

    @pytest.fixture(scope='session', autouse=True)
    def _df_verify_cache_scope(self, tmp_path_factory: pytest.TempPathFactory) -> ObservationScope:
        self._scope = ObservationScope(
            repo_root=REPO_ROOT,
            test_tmp=tmp_path_factory.getbasetemp(),
            system_tmp=Path(tempfile.gettempdir()),
            environment_roots=self._environment_roots,
            tracked=self._tracked,
        )
        return self._scope

    @pytest.hookimpl(wrapper=True)
    def pytest_collection(self, session: pytest.Session) -> Generator[None, object, object]:
        """In record mode, observe collection: what test modules and conftests
        read or spawn at import belongs to the session, never to one test, so it
        is recorded and never enforced."""
        if self._recorder is None:
            return (yield)
        self._observation = self._collection
        saved = _install_patches(self)
        try:
            return (yield)
        finally:
            _restore_patches(saved)
            self._observation = None

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        if self._recorder is not None:
            self._recorder.note_collected(session.items)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(
        self, item: pytest.Item, nextitem: pytest.Item | None,
    ) -> Generator[None, object, object]:
        observation = self._observation = _ItemObservation()
        if self._recorder is not None:
            self._recorder.enter(item)
        hidden = _hide_session_env()
        saved = _install_patches(self)
        try:
            return (yield)
        finally:
            _restore_patches(saved)
            os.environ.update(hidden)
            self._observation = None
            if self._recorder is not None:
                self._recorder.leave(item, observation)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(
        self, fixturedef: pytest.FixtureDef[Any], request: pytest.FixtureRequest,
    ) -> Generator[None, object, object]:
        """In record mode, run each setup of a fixture scoped wider than a test
        in its shared bucket, which counts for every test that can see it."""
        recorder = self._recorder
        if recorder is None or fixturedef.scope == 'function':
            return (yield)
        recorder.push_bucket(_repo_node_path(request.config, fixturedef.baseid), fixturedef.argname)
        try:
            return (yield)
        finally:
            recorder.pop_bucket()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item, call: pytest.CallInfo[None],
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        observation, scope = self._observation, self._scope
        if observation is None:
            return report
        unkeyable = [] if scope is None else [
            access for access in observation.close_phase(call.when, scope)
            if access.read_class is ReadClass.UNKEYABLE
        ]
        if self._enforced(item, report) and unkeyable:
            report.outcome = 'failed'
            report.longrepr = _enforcement_message(item.nodeid, unkeyable)
        observation.outcomes[call.when] = report.outcome
        return report

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        if self._recorder is not None:
            self._recorder.finish(session.config, self._scope, self._collection)

    def note_read(self, frame: FrameType | None, path: Any, *, base: str | None = None) -> None:
        if self._watching(frame):
            self._note_read(path, base)

    def note_direct_read(self, frame: FrameType, path: Any, *, base: str | None = None) -> None:
        """A read counted only when *frame*, its immediate caller, is the test's own code."""
        if self._observation is not None and self._origins.own(frame):
            self._note_read(path, base)

    def _note_read(self, path: Any, base: str | None) -> None:
        try:
            target = _anchored(path, base)
            resolved = os.path.realpath(target)
        except _BOOKKEEPING_FAILURES as exc:
            self._pend(functools.partial(_unplaced, AccessKind.READ, repr(path), _failure(exc)))
            return
        self._pend_through(
            functools.partial(_classify_absolute_read, existed=os.path.exists(target)), target, resolved,
        )

    def note_spawn(self, frame: FrameType | None, arguments: Mapping[str, Any]) -> None:
        if not self._watching(frame):
            return
        cwd = arguments.get('cwd')
        try:
            child_cwd = os.getcwd() if cwd is None else _anchored(cwd, None)
            spawn = _spawn(arguments, child_cwd)
        except _BOOKKEEPING_FAILURES as exc:
            self._pend(functools.partial(_unplaced, AccessKind.SUBPROCESS, repr(cwd), _failure(exc)))
            return
        self._pend(functools.partial(classify_subprocess, child_cwd, process_cwd=Path(child_cwd), spawn=spawn))

    def note_listing(self, frame: FrameType | None, path: Any) -> None:
        if not self._watching(frame):
            return
        try:
            target = _anchored(path, None)
            resolved = os.path.realpath(target)
        except _BOOKKEEPING_FAILURES as exc:
            self._pend(functools.partial(_unplaced, AccessKind.READ, repr(path), _failure(exc)))
            return
        self._pend_through(
            functools.partial(_classify_absolute_listing, existed=os.path.isdir(target)), target, resolved,
        )

    def note_connect(self, frame: FrameType | None, family: int, address: object) -> None:
        if self._watching(frame):
            self._pend(functools.partial(classify_connect, family, address, bound=self._bound))

    def note_bind(self, sock: socket.socket) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            self._bound.add(sock.getsockname()[1])

    def _watching(self, frame: FrameType | None) -> bool:
        return self._observation is not None and self._origins.attributed(frame)

    def _pend_through(self, classify: Callable[[str, ObservationScope], Access], target: str, resolved: str) -> None:
        """Pend *classify* of *target*, and of where it leads when a symlink
        on its way makes *resolved* differ."""
        self._pend(functools.partial(classify, target))
        if resolved != target:
            self._pend(functools.partial(_through_link, classify, target, resolved))

    def _pend(self, classify: Classify) -> None:
        observation = self._observation
        if observation is not None:
            observation.pending.append(classify)
            if self._recorder is not None:
                self._recorder.pend(classify)

    def _enforced(self, item: pytest.Item, report: pytest.TestReport) -> bool:
        return self._modes.enforce and report.passed and item.get_closest_marker(REPO_STATE_MARKER) is None


@dataclass(frozen=True)
class _ItemRecord:
    """What one item showed the observer: its files, reads, unkeyable accesses
    and outcome. *covered* is known only once coverage stops, when finish
    composes it in."""

    nodeid: str
    test_file: str
    conftests: tuple[str, ...]
    reads: tuple[str, ...]
    unkeyable: tuple[str, ...]
    repo_state: bool
    outcome: str
    covered: tuple[str, ...] = ()

    def composed(self, covered: Collection[str], shared: Sequence[_SharedInputs]) -> _ItemRecord:
        """This record with the files it covered and the inputs of each shared fixture visible from it."""
        visible = [inputs for inputs in shared if inputs.visible_from(self.nodeid)]
        return replace(
            self,
            covered=tuple(sorted({*covered, *(path for inputs in visible for path in inputs.covered)})),
            reads=tuple(sorted({*self.reads, *(path for inputs in visible for path in inputs.reads)})),
            unkeyable=tuple(sorted({*self.unkeyable, *(entry for inputs in visible for entry in inputs.unkeyable)})),
        )


@dataclass(frozen=True)
class _SharedInputs:
    """What the setups of one fixture scoped wider than a test covered, read
    and could not key, for every test under its *base* node path."""

    base: str
    covered: frozenset[str]
    reads: frozenset[str]
    unkeyable: frozenset[str]

    def visible_from(self, nodeid: str) -> bool:
        base = self.base
        return not base or nodeid == base or nodeid.startswith((f'{base}/', f'{base}::'))


@dataclass
class _FixtureBucket:
    """One fixture scoped wider than a test: the coverage context its setups
    run under, which never contains '::' and so is never a node id, and the
    accesses they made, held unclassified until the scope is known."""

    base: str
    context: str
    pending: list[Classify] = field(default_factory=list)

    def inputs(self, split: _CoverageSplit, scope: ObservationScope) -> _SharedInputs:
        accesses = {classify(scope) for classify in self.pending}
        return _SharedInputs(
            base=self.base,
            covered=split.by_context.get(self.context, frozenset()),
            reads=frozenset(access.repo_path for access in accesses if access.repo_path is not None),
            unkeyable=frozenset(access.describe() for access in accesses if access.read_class is ReadClass.UNKEYABLE),
        )


class _Recorder:
    """Per-test coverage contexts and item records, written as this process's
    shard when the session ends. Coverage runs from interpreter startup
    (COVERAGE_ENV), so whatever ran outside every test (conftest loading,
    configure hooks, collection) is the empty context: the session's inputs. An
    xdist controller adopts its own coverage but runs no item, so it writes
    nothing."""

    def __init__(self, record_dir: Path, environment_roots: tuple[Path, ...]) -> None:
        self._record_dir = record_dir
        self._environment_roots = environment_roots
        self._coverage = _startup_coverage()
        self._conftests: tuple[tuple[str, str], ...] | None = None
        self._records: list[_ItemRecord] = []
        self._collected: frozenset[str] = frozenset()
        self._buckets: dict[tuple[str, str], _FixtureBucket] = {}
        self._active: list[_FixtureBucket] = []
        self._item_context = ''

    def note_collected(self, items: Sequence[pytest.Item]) -> None:
        """Remember the collected test modules, which recordings pin by oid."""
        self._collected = frozenset(
            relpath for item in items if (relpath := _repo_relative(os.path.realpath(item.path))) is not None
        )

    def enter(self, item: pytest.Item) -> None:
        self._item_context = repo_nodeid(item)
        self._coverage.switch_context(self._item_context)

    def leave(self, item: pytest.Item, observation: _ItemObservation) -> None:
        self._item_context = ''
        self._coverage.switch_context('')
        test_file = _repo_relative(os.path.realpath(item.path))
        if test_file is not None:
            self._records.append(_item_record(item, test_file, self._conftest_chain(item), observation))

    def push_bucket(self, base: str, argname: str) -> None:
        """Enter the shared bucket of fixture *argname* defined at node path *base*."""
        bucket = self._buckets.get((base, argname))
        if bucket is None:
            bucket = self._buckets[base, argname] = _FixtureBucket(base, f'fixture {len(self._buckets)}')
        self._active.append(bucket)
        self._coverage.switch_context(bucket.context)

    def pop_bucket(self) -> None:
        """Leave the innermost bucket, back to the enclosing bucket's or item's context."""
        self._active.pop()
        self._coverage.switch_context(self._active[-1].context if self._active else self._item_context)

    def pend(self, classify: Classify) -> None:
        """Count an access for the innermost active bucket too, if any."""
        if self._active:
            self._active[-1].pending.append(classify)

    def finish(self, config: pytest.Config, scope: ObservationScope | None, collection: _ItemObservation) -> None:
        self._coverage.stop()
        if not self._records:
            return
        split = _coverage_split(self._coverage, self._environment_roots)
        if scope is None:
            session = _SessionInputs(_root_session_reads(config), (), (_UNSCOPED_SESSION,))
            shared: tuple[_SharedInputs, ...] = ()
        else:
            session = _session_inputs(config, scope, split, collection.close_phase('collection', scope), self._collected)
            shared = tuple(bucket.inputs(split, scope) for bucket in self._buckets.values())
        records = [
            record.composed(split.by_context.get(record.nodeid, frozenset()), shared) for record in self._records
        ]
        document = shard_document(records, session)
        worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
        _write_atomically(self._record_dir / f'shard-{worker}-{os.getpid()}.json', document)

    def _conftest_chain(self, item: pytest.Item) -> tuple[str, ...]:
        if self._conftests is None:
            self._conftests = _loaded_conftests(item.config)
        item_path = os.path.realpath(item.path)
        return tuple(sorted(relpath for directory, relpath in self._conftests if _under_root(item_path, directory)))


class ReplayDecision(StrEnum):
    """A test's decision in a replay manifest; only HIT is deselected."""

    HIT = 'hit'
    WOULD_HIT = 'would_hit'
    MISS = 'miss'


@dataclass(frozen=True)
class ReplayEntry:
    """One manifest test: its decision, its key, and the recorded green a HIT
    replays or a WOULD_HIT would have replayed."""

    decision: ReplayDecision
    key: str
    evidence_event_id: int | None

    def __post_init__(self) -> None:
        if (self.evidence_event_id is None) != (self.decision is ReplayDecision.MISS):
            raise ValueError(f'a {self.decision} test cannot carry evidence_event_id {self.evidence_event_id!r}')


@dataclass(frozen=True)
class ReplayManifest:
    """The dispatcher's decisions for one session's tests by repo nodeid, and
    the directory its verdict goes to."""

    verdict_dir: Path
    tests: Mapping[str, ReplayEntry]


def read_replay_manifest(path: Path) -> ReplayManifest:
    """The manifest at *path*; a usage error naming REPLAY_ENV and *path* when it cannot be read."""
    try:
        return _parse_manifest(json.loads(path.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise pytest.UsageError(f'{REPLAY_ENV}={path}: unreadable replay manifest: {type(exc).__name__}: {exc}') from exc


def _parse_manifest(document: Any) -> ReplayManifest:
    if not isinstance(document, dict):
        raise TypeError(f'a replay manifest is a JSON object, got {type(document).__name__}')
    if document.get('format') != REPLAY_MANIFEST_FORMAT:
        raise ValueError(f'replay manifest format {document.get("format")!r}, expected {REPLAY_MANIFEST_FORMAT}')
    verdict_dir, tests = document['verdict_dir'], document['tests']
    if not isinstance(verdict_dir, str) or not os.path.isabs(verdict_dir):
        raise ValueError(f'verdict_dir must be an absolute path, got {verdict_dir!r}')
    if not isinstance(tests, dict):
        raise TypeError(f'tests must map nodeids to decisions, got {type(tests).__name__}')
    return ReplayManifest(
        Path(verdict_dir), MappingProxyType({nodeid: _replay_entry(nodeid, raw) for nodeid, raw in tests.items()}),
    )


def _replay_entry(nodeid: str, raw: Any) -> ReplayEntry:
    if not isinstance(raw, dict):
        raise TypeError(f'{nodeid}: a test decision is a JSON object, got {type(raw).__name__}')
    key, evidence = raw['key'], raw['evidence_event_id']
    if not isinstance(key, str) or not (evidence is None or (isinstance(evidence, int) and not isinstance(evidence, bool))):
        raise TypeError(f'{nodeid}: key is a string and evidence_event_id an integer or null, got {key!r}, {evidence!r}')
    return ReplayEntry(ReplayDecision(raw['decision']), key, evidence)


class _ReplayPlugin:
    """Deselects the tests the manifest decided HIT, and has the reporting
    process (the only process, or the xdist controller) write the session's
    replays, each other manifest test's outcome and how many tests outside the
    manifest ran as one verdict file.

    xdist workers collect but never report, so each hands its replays to the
    controller through config.workeroutput. The controller collects nothing,
    so it learns outcomes from the reports workers forward. A session whose
    every collected test replayed exits OK: pytest alone would call it empty."""

    def __init__(self, manifest: ReplayManifest, config: pytest.Config) -> None:
        self._manifest = manifest
        self._config = config
        self._workeroutput: dict[str, Any] | None = getattr(config, 'workeroutput', None)
        self._replayed: dict[str, ReplayEntry] = {}
        self._outcomes: dict[str, set[str]] = {}
        self._ran_unlisted: set[str] = set()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session: pytest.Session, config: pytest.Config, items: list[pytest.Item]) -> None:
        kept: list[pytest.Item] = []
        replayed: list[pytest.Item] = []
        for item in items:
            nodeid = repo_nodeid(item)
            entry = self._manifest.tests.get(nodeid)
            if entry is not None and entry.decision is ReplayDecision.HIT:
                self._replayed[nodeid] = entry
                replayed.append(item)
            else:
                kept.append(item)
        if replayed:
            config.hook.pytest_deselected(items=replayed)
            items[:] = kept

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None) -> Generator[None, object, object]:
        hidden = _hide_session_env()
        try:
            return (yield)
        finally:
            os.environ.update(hidden)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if self._workeroutput is not None:
            return
        nodeid = _repo_node_path(self._config, report.nodeid)
        if nodeid not in self._manifest.tests:
            self._ran_unlisted.add(nodeid)
            return
        phases = self._outcomes.setdefault(nodeid, set())
        if report.failed or report.outcome == 'rerun':
            phases.add('failed')
        elif report.when == 'call' and report.passed:
            phases.add('passed')

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any, error: object) -> None:
        for nodeid in getattr(node, 'workeroutput', {}).get(_WORKER_REPLAYED, ()):
            entry = self._manifest.tests.get(nodeid)
            if entry is not None and entry.decision is ReplayDecision.HIT:
                self._replayed[nodeid] = entry

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        if self._workeroutput is not None:
            self._workeroutput[_WORKER_REPLAYED] = sorted(self._replayed)
            return
        _write_atomically(self._manifest.verdict_dir / f'verdict-{os.getpid()}.json', self._verdict())
        if session.exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and self._replayed:
            session.exitstatus = pytest.ExitCode.OK

    def _verdict(self) -> dict[str, Any]:
        return {
            'format': VERDICT_FORMAT,
            'replayed': [
                {'nodeid': nodeid, 'key': entry.key, 'evidence_event_id': entry.evidence_event_id}
                for nodeid, entry in sorted(self._replayed.items())
            ],
            'outcomes': {nodeid: _folded_outcome(phases) for nodeid, phases in sorted(self._outcomes.items())},
            'ran_unlisted': len(self._ran_unlisted),
        }


def _folded_outcome(phases: Collection[str]) -> str:
    """'failed' if any phase failed or was rerun, else 'passed' if the call passed, else 'skipped'."""
    if 'failed' in phases:
        return 'failed'
    return 'passed' if 'passed' in phases else 'skipped'


def repo_nodeid(item: pytest.Item) -> str:
    """*item*'s node id as a path from the repository root, whatever pytest's rootdir."""
    return _repo_node_path(item.config, item.nodeid)


def _repo_node_path(config: pytest.Config, node_path: str) -> str:
    """*node_path*, a node id or fixture baseid relative to pytest's rootdir,
    as a path from the repository root; '' stays the root it names."""
    rootpath = _repo_relative(os.path.realpath(config.rootpath))
    if rootpath in (None, '.'):
        return node_path
    return f'{rootpath}/{node_path}' if node_path else rootpath


@dataclass(frozen=True)
class _SessionInputs:
    """What every test of a shard depends on: files keyed by oid (reads),
    modules keyed by import print (import_time), and unkeyable accesses no
    single test owns."""

    reads: tuple[str, ...]
    import_time: tuple[str, ...]
    unkeyable: tuple[str, ...]


_UNSCOPED_SESSION = 'no test of this session reached its fixtures, so its session inputs were never classified'


def shard_document(records: Sequence[_ItemRecord], session: _SessionInputs) -> dict[str, Any]:
    """The one shape of a shard; verify_cache/recording.py::read_shards parses it."""
    return {
        'format': SHARD_FORMAT,
        'session_reads': list(session.reads),
        'import_time': list(session.import_time),
        'session_unkeyable': list(session.unkeyable),
        'tests': [
            {
                'nodeid': record.nodeid,
                'test_file': record.test_file,
                'conftests': list(record.conftests),
                'covered': list(record.covered),
                'reads': list(record.reads),
                'unkeyable': list(record.unkeyable),
                'repo_state': record.repo_state,
                'outcome': record.outcome,
            }
            for record in records
        ],
    }


def _item_record(
    item: pytest.Item, test_file: str, conftests: tuple[str, ...], observation: _ItemObservation,
) -> _ItemRecord:
    accesses = [access for phase in observation.accesses.values() for access in phase]
    return _ItemRecord(
        nodeid=repo_nodeid(item),
        test_file=test_file,
        conftests=conftests,
        reads=tuple(sorted({access.repo_path for access in accesses if access.repo_path is not None})),
        unkeyable=tuple(sorted({
            access.describe() for access in accesses if access.read_class is ReadClass.UNKEYABLE
        })),
        repo_state=item.get_closest_marker(REPO_STATE_MARKER) is not None,
        outcome=_outcome(observation.outcomes),
    )


def _outcome(outcomes: Mapping[str, str]) -> str:
    """'failed' if any phase failed or none reported, else 'skipped' if any skipped, else 'passed'."""
    if not outcomes or 'failed' in outcomes.values():
        return 'failed'
    return 'skipped' if 'skipped' in outcomes.values() else 'passed'


def _startup_coverage() -> coverage.Coverage:
    """The coverage COVERAGE_ENV started at interpreter startup, on the C tracer,
    which supports per-test dynamic contexts; a usage error otherwise."""
    try:
        import coverage
    except ImportError:
        measured = None
    else:
        measured = coverage.Coverage.current()
    if measured is None:
        raise pytest.UsageError(
            f'{RECORD_ENV}=1 needs coverage running from interpreter startup: set {COVERAGE_ENV} to the rc '
            'orchestrator/src/orchestrator/verify_cache/recording.py::coverage_rc writes',
        )
    core = measured.get_option('run:core')
    if core != 'ctrace':
        raise pytest.UsageError(f'{COVERAGE_ENV} runs coverage on core {core!r}; per-test contexts need ctrace')
    return measured


@dataclass(frozen=True)
class _CoverageSplit:
    """The repository files each non-empty context ran a line of, and the lines
    each repository file ran under the empty context, outside every test."""

    by_context: Mapping[str, frozenset[str]]
    session_lines: Mapping[str, frozenset[int]]


def _coverage_split(measured: coverage.Coverage, environment_roots: tuple[Path, ...]) -> _CoverageSplit:
    """*measured*'s line data split by context, over repository files outside
    every environment root (redundant with the rc's .venv omit)."""
    data = measured.get_data()
    by_context: dict[str, set[str]] = {}
    session_lines: dict[str, set[int]] = {}
    for filename in data.measured_files():
        path = os.path.normpath(filename)
        relpath = _repo_relative(path)
        if relpath is None or any(_under(path, root) for root in environment_roots):
            continue
        for lineno, contexts in data.contexts_by_lineno(filename).items():
            for context in contexts:
                if context:
                    by_context.setdefault(context, set()).add(relpath)
                else:
                    session_lines.setdefault(relpath, set()).add(lineno)
    return _CoverageSplit(
        {context: frozenset(files) for context, files in by_context.items()},
        {relpath: frozenset(lines) for relpath, lines in session_lines.items()},
    )


def _session_inputs(
    config: pytest.Config,
    scope: ObservationScope,
    split: _CoverageSplit,
    collection: Sequence[Access],
    collected: frozenset[str],
) -> _SessionInputs:
    """The session's inputs. Read: the root modules and ini file, collection's
    repository reads, and each file a function body of which may have run
    outside every test. Imported: each repository file that ran a line outside every test or
    backs a module in sys.modules (the redundant check, for import routes
    coverage gives a test), less the collected test modules; a tracked one is
    keyed by import print, an untracked one is unkeyable, as is each unkeyable
    access at collection."""
    imported = (set(split.session_lines) | _imported_repo_files(scope.environment_roots)) - collected
    bodies_ran = {
        relpath for relpath, lines in split.session_lines.items()
        if _may_have_run_a_function_body(scope.repo_root / relpath, lines)
    }
    collection_reads = {access.repo_path for access in collection if access.repo_path is not None}
    unkeyable = {access.describe() for access in collection if access.read_class is ReadClass.UNKEYABLE}
    unkeyable.update(f'import of untracked repository file {relpath}' for relpath in imported - scope.tracked)
    return _SessionInputs(
        reads=tuple(sorted({*_root_session_reads(config), *collection_reads, *bodies_ran})),
        import_time=tuple(sorted(imported & scope.tracked)),
        unkeyable=tuple(sorted(unkeyable)),
    )


def _may_have_run_a_function_body(path: Path, lines: frozenset[int]) -> bool:
    """Whether *lines* of *path* meet a function body; any line counts when *path*
    does not parse. A one-line def's body shares its def line, which runs when
    the def is executed, so line data cannot tell defining it from calling it:
    defining one counts."""
    body_lines = _function_body_lines(path)
    return body_lines is None or not body_lines.isdisjoint(lines)


def _function_body_lines(path: Path) -> frozenset[int] | None:
    """Every line from the first to the last statement of each function in the
    Python source at *path*; None when it does not read or parse."""
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return None
    return frozenset(
        line
        for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        for line in range(node.body[0].lineno, (node.body[-1].end_lineno or node.body[-1].lineno) + 1)
    )


def _loaded_conftests(config: pytest.Config) -> tuple[tuple[str, str], ...]:
    """Each loaded repository conftest as (its directory, its repo-relative path)."""
    found = []
    for plugin in config.pluginmanager.get_plugins():
        filename = getattr(plugin, '__file__', None) if isinstance(plugin, ModuleType) else None
        if not filename or os.path.basename(filename) != 'conftest.py':
            continue
        path = os.path.realpath(filename)
        relpath = _repo_relative(path)
        if relpath is not None:
            found.append((os.path.dirname(path), relpath))
    return tuple(found)


def _root_session_reads(config: pytest.Config) -> tuple[str, ...]:
    """The modules loaded straight from the repository root (root plugins, the
    root conftest) and the ini file."""
    root = os.fspath(REPO_ROOT)
    reads = {path for path in _module_files() if os.path.dirname(path) == root}
    if config.inipath is not None:
        reads.add(os.path.realpath(config.inipath))
    return tuple(sorted(relpath for path in reads if (relpath := _repo_relative(path)) is not None))


def _imported_repo_files(environment_roots: tuple[Path, ...]) -> frozenset[str]:
    """The repository ``.py`` files backing a module in sys.modules, outside every environment root."""
    return frozenset(
        relpath for path in _module_files()
        if path.endswith('.py') and (relpath := _repo_relative(path)) is not None
        and not any(_under(path, root) for root in environment_roots)
    )


def _module_files() -> frozenset[str]:
    """The real path of the file behind each module in sys.modules that has one."""
    return frozenset(
        os.path.realpath(filename)
        for module in list(sys.modules.values())
        if isinstance(module, ModuleType) and isinstance(filename := getattr(module, '__file__', None), str)
    )


def _write_atomically(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    with os.fdopen(handle, 'w', encoding='utf-8') as stream:
        json.dump(document, stream, indent=1, sort_keys=True)
    os.replace(temporary, path)


def _repo_relative(path: str) -> str | None:
    """*path* (absolute, normalized) relative to the repository root, or None outside it."""
    root = os.fspath(REPO_ROOT)
    if path == root:
        return '.'
    return path[len(root) + 1:] if _under_root(path, root) else None


class _Origin(Enum):
    INFRASTRUCTURE = 'infrastructure'
    LIBRARY = 'library'
    TEST = 'test'


class _OriginIndex:
    """Whose code a frame runs: the test harness's, a library's, or the test's
    own; one classification per file. The root test helpers are walked through
    like a library, so a spawn a test makes through one is the test's, while a
    guard fixture of theirs is still reached from the harness."""

    def __init__(self, environment_roots: tuple[Path, ...]) -> None:
        self._infrastructure = _infrastructure_roots()
        self._libraries = (
            *(os.fspath(root) for root in environment_roots),
            *(os.fspath(REPO_ROOT / name) for name in _TRANSPARENT_ROOT_FILES),
        )
        self._origins: dict[str, _Origin] = {}

    def attributed(self, frame: FrameType | None) -> bool:
        """Whether the first non-library frame outward from *frame* is the test's
        own. An event-loop callback, and the bottom of a thread's stack, are
        each met only by work the item handed to the loop or a thread, so
        either one reached before any non-library frame attributes too."""
        while frame is not None:
            if frame.f_code is _LOOP_CALLBACK:
                return True
            origin = self._origin(frame.f_code.co_filename)
            if origin is not _Origin.LIBRARY:
                return origin is _Origin.TEST
            frame = frame.f_back
        return True

    def own(self, frame: FrameType) -> bool:
        """Whether *frame* itself runs the test's own code."""
        return self._origin(frame.f_code.co_filename) is _Origin.TEST

    def _origin(self, filename: str) -> _Origin:
        origin = self._origins.get(filename)
        if origin is None:
            origin = self._origins[filename] = self._classify(filename)
        return origin

    def _classify(self, filename: str) -> _Origin:
        if any(_under_root(filename, root) for root in self._infrastructure):
            return _Origin.INFRASTRUCTURE
        if filename.startswith('<') or any(_under_root(filename, root) for root in self._libraries):
            return _Origin.LIBRARY
        return _Origin.TEST


def _observed_open(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_open(file: Any, mode: Any = 'r', *args: Any, **kwargs: Any) -> Any:
        if _mode_reads(mode) and not isinstance(file, int):
            plugin.note_read(sys._getframe(1), file)
        return original(file, mode, *args, **kwargs)
    return observed_open


def _observed_path_open(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_path_open(self: pathlib.Path, mode: Any = 'r', *args: Any, **kwargs: Any) -> Any:
        if _mode_reads(mode):
            plugin.note_read(sys._getframe(1), self)
        return original(self, mode, *args, **kwargs)
    return observed_path_open


def _observed_os_open(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_os_open(path: Any, flags: int, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> Any:
        if _flags_read(flags) and not isinstance(path, int):
            plugin.note_read(sys._getframe(1), path, base=_dir_fd_path(dir_fd))
        return original(path, flags, *args, dir_fd=dir_fd, **kwargs)
    return observed_os_open


def _observed_getlines(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    """linecache reads source through tokenize's own captured ``open``, or from
    its cache with no open at all, so ``inspect.getsource`` of a body the test
    never calls is seen here, where every source read lands."""
    @functools.wraps(original)
    def observed_getlines(filename: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(filename, str) and os.path.isabs(filename) and os.path.exists(filename):
            plugin.note_read(sys._getframe(1), filename)
        return original(filename, *args, **kwargs)
    return observed_getlines


def _observed_popen_init(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def observed_popen_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
        try:
            arguments = signature.bind(self, *args, **kwargs).arguments
        except TypeError:
            return original(self, *args, **kwargs)
        plugin.note_spawn(sys._getframe(1), arguments)
        return original(self, *args, **kwargs)
    return observed_popen_init


def _observed_listing(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_listing(path: Any = None, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(path, int):
            plugin.note_listing(sys._getframe(1), '.' if path is None else path)
        return original(*(() if path is None else (path,)), *args, **kwargs)
    return observed_listing


def _observed_bound_listing(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> staticmethod[..., Any]:
    """Python 3.13's glob._StringGlobber binds os.scandir at class definition,
    so pathlib's glob and rglob list through that attribute, not os's."""
    return staticmethod(_observed_listing(original, plugin))


def _observed_probe(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    """An existence probe is a read of the path: its oid, or its absence, keys it."""
    @functools.wraps(original)
    def observed_probe(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, str | bytes | os.PathLike):
            plugin.note_read(sys._getframe(1), path)
        return original(path, *args, **kwargs)
    return observed_probe


def _observed_stat(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    """A stat-class probe of a path, as an existence probe; *dir_fd* anchors a relative one."""
    @functools.wraps(original)
    def observed_stat(path: Any, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> Any:
        if isinstance(path, str | bytes | os.PathLike):
            plugin.note_read(sys._getframe(1), path, base=_dir_fd_path(dir_fd))
        return original(path, *args, dir_fd=dir_fd, **kwargs)
    return observed_stat


def _observed_direct_stat(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    """``os.stat``/``os.lstat`` are what the standard library itself stats with
    (``realpath`` lstats every ancestor of the path it resolves), so only a
    call the test's own code makes is a probe; the library's probing helpers
    each carry their own patch."""
    @functools.wraps(original)
    def observed_direct_stat(path: Any, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> Any:
        if isinstance(path, str | bytes | os.PathLike):
            plugin.note_direct_read(sys._getframe(1), path, base=_dir_fd_path(dir_fd))
        return original(path, *args, dir_fd=dir_fd, **kwargs)
    return observed_direct_stat


def _observed_connect(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_connect(sock: socket.socket, address: Any) -> Any:
        plugin.note_connect(sys._getframe(1), sock.family, address)
        return original(sock, address)
    return observed_connect


def _observed_bind(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    @functools.wraps(original)
    def observed_bind(sock: socket.socket, address: Any) -> None:
        original(sock, address)
        plugin.note_bind(sock)
    return observed_bind


_GLOBBER: type = getattr(glob, '_StringGlobber', object)

#: The frame every event-loop callback, a Task's step included, runs under.
_LOOP_CALLBACK = asyncio.events.Handle._run.__code__

#: The os capability sets a caller may test a function's identity against.
_OS_CAPABILITY_SETS: tuple[set[Callable[..., Any]], ...] = (
    os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks, os.supports_effective_ids,
)

#: Every patch the observer installs for one item: owner, attribute, wrapper factory.
#: asyncio's Unix subprocess transport spawns through subprocess.Popen, so the
#: Popen patch covers it; asyncio.create_subprocess_* stay unpatched because
#: orchestrator/tests/_spawn_seam_guard.py fails a test whose seam identity moves.
_PATCHES: tuple[tuple[object, str, Callable[[Any, _VerifyCachePlugin], Callable[..., Any]]], ...] = (
    (builtins, 'open', _observed_open),
    (io, 'open', _observed_open),
    (pathlib.Path, 'open', _observed_path_open),
    (os, 'open', _observed_os_open),
    (linecache, 'getlines', _observed_getlines),
    (os, 'scandir', _observed_listing),
    (os, 'listdir', _observed_listing),
    (os.path, 'exists', _observed_probe),
    (os.path, 'isfile', _observed_probe),
    (os.path, 'isdir', _observed_probe),
    (pathlib.Path, 'exists', _observed_probe),
    (pathlib.Path, 'is_file', _observed_probe),
    (pathlib.Path, 'is_dir', _observed_probe),
    (pathlib.Path, 'stat', _observed_probe),
    (os.path, 'lexists', _observed_probe),
    (os.path, 'islink', _observed_probe),
    (os.path, 'getsize', _observed_probe),
    (os.path, 'getmtime', _observed_probe),
    (os.path, 'getatime', _observed_probe),
    (os.path, 'getctime', _observed_probe),
    (os, 'access', _observed_stat),
    (os, 'stat', _observed_direct_stat),
    (os, 'lstat', _observed_direct_stat),
    (subprocess.Popen, '__init__', _observed_popen_init),
    (socket.socket, 'connect', _observed_connect),
    (socket.socket, 'connect_ex', _observed_connect),
    (socket.socket, 'bind', _observed_bind),
    *(
        ((_GLOBBER, 'scandir', _observed_bound_listing),)
        if isinstance(vars(_GLOBBER).get('scandir'), staticmethod) else ()
    ),
)
_MISSING = object()

#: What the observer's own bookkeeping can raise (a removed cwd, a path the
#: call itself will refuse); it is recorded, never raised into the test.
_BOOKKEEPING_FAILURES = (OSError, ValueError, TypeError)


def _install_patches(plugin: _VerifyCachePlugin) -> tuple[tuple[object, str, object], ...]:
    """Install every patch; a wrapper joins each os capability set its original
    is in, so ``os.stat in os.supports_follow_symlinks`` still answers True."""
    saved = tuple((owner, attribute, vars(owner).get(attribute, _MISSING)) for owner, attribute, _wrap in _PATCHES)
    for owner, attribute, wrap in _PATCHES:
        original = getattr(owner, attribute)
        wrapper = wrap(original, plugin)
        for capabilities in _OS_CAPABILITY_SETS:
            if original in capabilities and owner is not _GLOBBER:
                capabilities.add(wrapper)
        setattr(owner, attribute, wrapper)
    return saved


def _restore_patches(saved: tuple[tuple[object, str, object], ...]) -> None:
    for owner, attribute, original in saved:
        wrapper = vars(owner)[attribute]
        for capabilities in _OS_CAPABILITY_SETS:
            capabilities.discard(wrapper)
        if original is _MISSING:
            delattr(owner, attribute)
        else:
            setattr(owner, attribute, original)


def _hide_session_env() -> dict[str, str]:
    """Pop _SESSION_ONLY_ENV from os.environ, returning exactly what was set.
    Modes were read at configure and xdist workers spawn before any item runs,
    so nothing of the plugin reads these afterwards."""
    return {name: os.environ.pop(name) for name in _SESSION_ONLY_ENV if name in os.environ}


def _spawn(arguments: Mapping[str, Any], child_cwd: str) -> Spawn:
    """What a Popen with bound *arguments*, run in *child_cwd*, was asked to run."""
    argv = _argv_strings(arguments.get('args', ()))
    env = arguments.get('env')
    environ = os.environ if env is None else env
    executable = arguments.get('executable')
    program = os.fsdecode(executable) if isinstance(executable, str | bytes | os.PathLike) else (argv[0] if argv else '')
    return Spawn(
        argv=argv,
        git_locations=tuple(
            os.fsdecode(value) for name in _GIT_LOCATION_ENV
            if isinstance(value := environ.get(name), str | bytes) and value
        ),
        runs_python=_runs_python(program, child_cwd, environ.get('PATH')),
    )


def _argv_strings(args: object) -> tuple[str, ...]:
    if isinstance(args, str | bytes | os.PathLike):
        line = os.fsdecode(args)
        try:
            return tuple(shlex.split(line))
        except ValueError:
            return tuple(line.split())
    if isinstance(args, Sequence):
        return tuple(os.fsdecode(arg) for arg in args if isinstance(arg, str | bytes | os.PathLike))
    return ()


def _argument_paths(argv: Sequence[str]) -> tuple[str, ...]:
    """Each argument as a path, and the value of each ``--option=value`` one."""
    return tuple(
        candidate for arg in argv for candidate in (arg, arg.partition('=')[2]) if candidate
    )


def _runs_python(program: str, child_cwd: str, search_path: object) -> bool:
    """Whether *program* is a Python interpreter or launcher, or a script whose
    shebang names one (a console script of an environment)."""
    if not program:
        return False
    if _PYTHON_LAUNCHER.fullmatch(os.path.basename(program)):
        return True
    located = (
        _absolute(program, child_cwd) if '/' in program
        else shutil.which(program, path=search_path if isinstance(search_path, str) else None)
    )
    if located is None:
        return False
    if os.path.realpath(located) == os.path.realpath(sys.executable):
        return True
    try:
        with io.open_code(located) as stream:
            first_line = stream.readline(256)
    except OSError:
        return False
    return first_line.startswith(b'#!') and b'python' in first_line


def _mode_reads(mode: object) -> bool:
    return isinstance(mode, str) and ('r' in mode or '+' in mode)


def _flags_read(flags: int) -> bool:
    if flags & os.O_ACCMODE == os.O_WRONLY:
        return False
    return not flags & (os.O_TRUNC | getattr(os, 'O_DIRECTORY', 0))


def _dir_fd_path(dir_fd: int | None) -> str | None:
    if dir_fd is None:
        return None
    try:
        return os.readlink(f'/proc/self/fd/{dir_fd}')
    except OSError:
        return None


def _enforcement_message(nodeid: str, unkeyable: list[Access]) -> str:
    listed = '; '.join(access.describe() for access in unkeyable)
    return f'{nodeid}: unkeyable input — {listed}. {_ENFORCEMENT_ADVICE}'


def _environment_roots() -> tuple[Path, ...]:
    paths = sysconfig.get_paths()
    candidates = (
        sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
        paths['purelib'], paths['platlib'], paths['stdlib'], paths['platstdlib'], '/usr',
    )
    return tuple(dict.fromkeys(Path(os.path.normpath(candidate)) for candidate in candidates))


def _infrastructure_roots() -> tuple[str, ...]:
    roots = [os.fspath(REPO_ROOT / name) for name in _INFRASTRUCTURE_ROOT_FILES]
    roots.append(os.path.abspath(__file__))
    for name in _INFRASTRUCTURE_PACKAGES:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            roots.extend(spec.submodule_search_locations)
        elif spec is not None and spec.origin:
            roots.append(spec.origin)
    return tuple(dict.fromkeys(roots))


def _tracked_paths(repo_root: Path) -> frozenset[str]:
    """The paths git tracks in *repo_root*, read once per session with no GIT_* redirection."""
    command = ['git', '-C', os.fspath(repo_root), 'ls-files', '-z']
    env = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
    done = subprocess.run(command, env=env, capture_output=True, check=False)
    if done.returncode != 0:
        stderr = done.stderr.decode(errors='replace').strip()
        raise pytest.UsageError(f'{" ".join(command)} exited {done.returncode}: {stderr}')
    return frozenset(path for path in os.fsdecode(done.stdout).split('\0') if path)


def _place(target: str, scope: ObservationScope) -> _Place:
    """Where *target* lies. The repository is checked before the system tmp, so
    a fixture repository under the system tmp keeps its classes."""
    if _under(target, scope.test_tmp):
        return _Place.TEST_TMP
    if any(_under(target, root) for root in scope.environment_roots):
        return _Place.ENVIRONMENT
    if any(_under(target, root) for root in _KERNEL_ROOTS):
        return _Place.KERNEL
    if _under(target, scope.repo_root):
        return _Place.REPO
    if _under(target, scope.system_tmp):
        return _Place.SYSTEM_TMP
    return _Place.ELSEWHERE


def _repo_read(target: str, scope: ObservationScope, *, existed: bool) -> Access:
    repo_path = target[len(os.fspath(scope.repo_root)) + 1:] or '.'
    if repo_path in scope.tracked or repo_path in scope.tracked_directories:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'tracked path {repo_path!r}', repo_path)
    if not existed:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'untracked path {repo_path!r} was absent', repo_path)
    return Access(
        AccessKind.READ, target, ReadClass.UNKEYABLE,
        f'read of untracked repository path {repo_path!r}, which existed when opened',
    )


def _absolute(path: str | os.PathLike[str], cwd: str | os.PathLike[str]) -> str:
    return os.path.normpath(os.path.join(os.fspath(cwd), os.fspath(path)))


def _anchored(path: Any, base: str | None) -> str:
    """*path* made absolute; only a relative one with no *base* consults the
    process cwd, which a test may have removed."""
    raw = os.fsdecode(path)
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    return _absolute(raw, base or os.getcwd())


def _through_link(
    classify: Callable[[str, ObservationScope], Access], target: str, resolved: str, scope: ObservationScope,
) -> Access:
    """What an access to *target* reaches at *resolved*, through a symlink:
    *classify* of *resolved* whenever either end lies in the repository (a
    tracked file or tree keyed by its id, a place outside the repository and
    the scratch dirs unkeyable); otherwise of *target* again, adding nothing."""
    reached = resolved if _Place.REPO in (_place(target, scope), _place(resolved, scope)) else target
    return classify(reached, scope)


def _unplaced(kind: AccessKind, described: str, failure: str, scope: ObservationScope) -> Access:
    """An access the observer could not place: unkeyable, while the call it
    observed runs exactly as unpatched."""
    return Access(kind, described, ReadClass.UNKEYABLE, f'the observer could not place it: {failure}')


def _failure(exc: Exception) -> str:
    return f'{type(exc).__name__}: {exc}'


def _under(target: str, root: Path) -> bool:
    return _under_root(target, os.fspath(root))


def _under_root(target: str, root: str) -> bool:
    return target == root or target.startswith(root.rstrip('/') + '/')


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _switch(environ: Mapping[str, str], name: str) -> bool:
    value = environ.get(name, '0')
    if value not in _SWITCH_VALUES:
        raise pytest.UsageError(f'{name} must be 0 or 1, got {value!r}')
    return value == '1'


def _record_dir(environ: Mapping[str, str]) -> Path:
    raw = environ.get(RECORD_DIR_ENV, '')
    if not os.path.isabs(raw):
        raise pytest.UsageError(f'{RECORD_ENV}=1 needs {RECORD_DIR_ENV} set to an absolute directory, got {raw!r}')
    return Path(raw)


def _replay_manifest_path(environ: Mapping[str, str]) -> Path | None:
    raw = environ.get(REPLAY_ENV)
    if raw is None:
        return None
    if not os.path.isabs(raw):
        raise pytest.UsageError(f'{REPLAY_ENV} names a replay manifest by absolute path, got {raw!r}')
    return Path(raw)
