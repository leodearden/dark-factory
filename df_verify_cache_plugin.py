"""The verify-result cache's per-test observer: what each test read, as keyable
repository inputs or as an unkeyable access, recorded for the offline lane and
enforced on the task role (plans/verify-result-cache-prd.md § Per-test tier).
"""
from __future__ import annotations

import builtins
import functools
import importlib.util
import inspect
import io
import ipaddress
import os
import pathlib
import socket
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

RECORD_ENV = 'DF_VERIFY_CACHE_RECORD'
RECORD_DIR_ENV = 'DF_VERIFY_CACHE_RECORD_DIR'
ENFORCE_ENV = 'DF_VERIFY_CACHE_ENFORCE_REPO_STATE'
ROLE_ENV = 'DF_VERIFY_ROLE'
REPO_STATE_MARKER = 'repo_state'
SHARD_FORMAT = 1
REPO_ROOT = Path(__file__).resolve().parent

PLUGIN_NAME = 'df-verify-cache'
_MARKER_LINE = (
    f'{REPO_STATE_MARKER}: the test reads state outside the tracked tree (home, data/, the network, '
    'a subprocess in the repo); the verify-result cache never records or replays it'
)
_KERNEL_ROOTS = (Path('/proc'), Path('/sys'), Path('/dev'))
_SWITCH_VALUES = ('0', '1')
_INFRASTRUCTURE_PACKAGES = (
    '_pytest', 'pytest', 'pluggy', 'xdist', 'execnet', 'coverage', 'pytest_cov', 'pytest_timeout',
)
_INFRASTRUCTURE_ROOT_FILES = ('df_pytest_isolation.py', 'df_pytest_child_env.py', 'df_verify_cache_plugin.py')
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
    """What the environment asks of this session: record into *record_dir*, enforce, or neither."""

    record_dir: Path | None
    enforce: bool

    @property
    def inert(self) -> bool:
        return self.record_dir is None and not self.enforce


class _Place(Enum):
    TEST_TMP = 'the session basetemp'
    ENVIRONMENT = 'an interpreter install root'
    KERNEL = 'a kernel pseudo-filesystem'
    REPO = 'the repository'
    SYSTEM_TMP = 'the system tmp'
    ELSEWHERE = 'outside the repository and the scratch dirs'


def classify_read(path: str | os.PathLike[str], scope: ObservationScope, *, existed: bool, cwd: Path) -> Access:
    """A read of *path* (relative to *cwd*) that did or did not exist when opened."""
    target = _absolute(path, cwd)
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


def classify_subprocess(
    cwd: str | os.PathLike[str] | None, scope: ObservationScope, *, process_cwd: Path,
) -> Access:
    """A subprocess started in *cwd*, or in *process_cwd* when it names none. One
    in the repository can read anything there, so it is unkeyable; elsewhere it
    is the host's or the test's own."""
    target = _absolute(process_cwd if cwd is None else cwd, process_cwd)
    place = _place(target, scope)
    if place is _Place.REPO:
        return Access(AccessKind.SUBPROCESS, target, ReadClass.UNKEYABLE, f'subprocess runs in the repository at {target}')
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
    return Modes(_record_dir(environ) if record else None, enforce)


def arm_verify_cache_plugin(config: pytest.Config) -> None:
    """Register the ``repo_state`` marker, and the observer when the environment
    asks to record or enforce, from every test root's ``pytest_configure``."""
    if config.pluginmanager.has_plugin(PLUGIN_NAME) or _MARKER_LINE in config.getini('markers'):
        return
    config.addinivalue_line('markers', _MARKER_LINE)
    modes = modes_from_environ(os.environ)
    if not modes.inert:
        config.pluginmanager.register(_VerifyCachePlugin(modes), PLUGIN_NAME)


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
        self._scope: ObservationScope | None = None
        self._observation: _ItemObservation | None = None

    @pytest.fixture(scope='session', autouse=True)
    def _df_verify_cache_scope(self, tmp_path_factory: pytest.TempPathFactory) -> ObservationScope:
        self._scope = ObservationScope(
            repo_root=REPO_ROOT,
            test_tmp=tmp_path_factory.getbasetemp(),
            system_tmp=Path(tempfile.gettempdir()),
            environment_roots=self._environment_roots,
            tracked=_tracked_paths(REPO_ROOT),
        )
        return self._scope

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(
        self, item: pytest.Item, nextitem: pytest.Item | None,
    ) -> Generator[None, object, object]:
        self._observation = _ItemObservation()
        saved = _install_patches(self)
        try:
            return (yield)
        finally:
            _restore_patches(saved)
            self._observation = None

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item, call: pytest.CallInfo[None],
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        observation, scope = self._observation, self._scope
        if observation is None or scope is None:
            return report
        unkeyable = [
            access for access in observation.close_phase(call.when, scope)
            if access.read_class is ReadClass.UNKEYABLE
        ]
        if self._enforced(item, report) and unkeyable:
            report.outcome = 'failed'
            report.longrepr = _enforcement_message(item.nodeid, unkeyable)
        observation.outcomes[call.when] = report.outcome
        return report

    def note_read(self, frame: FrameType | None, path: Any, *, base: str | None = None) -> None:
        if not self._watching(frame):
            return
        cwd = base or os.getcwd()
        target = _absolute(os.fsdecode(path), cwd)
        self._pend(functools.partial(classify_read, target, existed=os.path.exists(target), cwd=Path(cwd)))

    def note_spawn(self, frame: FrameType | None, cwd: Any) -> None:
        if self._watching(frame):
            explicit = None if cwd is None else os.fsdecode(cwd)
            self._pend(functools.partial(classify_subprocess, explicit, process_cwd=Path(os.getcwd())))

    def note_connect(self, frame: FrameType | None, family: int, address: object) -> None:
        if self._watching(frame):
            self._pend(functools.partial(classify_connect, family, address, bound=self._bound))

    def note_bind(self, sock: socket.socket) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            self._bound.add(sock.getsockname()[1])

    def _watching(self, frame: FrameType | None) -> bool:
        return self._observation is not None and self._origins.attributed(frame)

    def _pend(self, classify: Classify) -> None:
        observation = self._observation
        if observation is not None:
            observation.pending.append(classify)

    def _enforced(self, item: pytest.Item, report: pytest.TestReport) -> bool:
        return self._modes.enforce and report.passed and item.get_closest_marker(REPO_STATE_MARKER) is None


class _Origin(Enum):
    INFRASTRUCTURE = 'infrastructure'
    LIBRARY = 'library'
    TEST = 'test'


class _OriginIndex:
    """Whose code a frame runs: the test harness's, a library's, or the test's
    own; one classification per file."""

    def __init__(self, environment_roots: tuple[Path, ...]) -> None:
        self._infrastructure = _infrastructure_roots()
        self._libraries = tuple(os.fspath(root) for root in environment_roots)
        self._origins: dict[str, _Origin] = {}

    def attributed(self, frame: FrameType | None) -> bool:
        """Whether the first non-library frame outward from *frame* is the test's own."""
        while frame is not None:
            origin = self._origin(frame.f_code.co_filename)
            if origin is not _Origin.LIBRARY:
                return origin is _Origin.TEST
            frame = frame.f_back
        return False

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


def _observed_popen_init(original: Callable[..., Any], plugin: _VerifyCachePlugin) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def observed_popen_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
        try:
            cwd = signature.bind(self, *args, **kwargs).arguments.get('cwd')
        except TypeError:
            return original(self, *args, **kwargs)
        plugin.note_spawn(sys._getframe(1), cwd)
        return original(self, *args, **kwargs)
    return observed_popen_init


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


#: Every patch the observer installs for one item: owner, attribute, wrapper factory.
#: asyncio's Unix subprocess transport spawns through subprocess.Popen, so the
#: Popen patch covers it; asyncio.create_subprocess_* stay unpatched because
#: orchestrator/tests/_spawn_seam_guard.py fails a test whose seam identity moves.
_PATCHES: tuple[tuple[object, str, Callable[[Any, _VerifyCachePlugin], Callable[..., Any]]], ...] = (
    (builtins, 'open', _observed_open),
    (io, 'open', _observed_open),
    (pathlib.Path, 'open', _observed_path_open),
    (os, 'open', _observed_os_open),
    (subprocess.Popen, '__init__', _observed_popen_init),
    (socket.socket, 'connect', _observed_connect),
    (socket.socket, 'connect_ex', _observed_connect),
    (socket.socket, 'bind', _observed_bind),
)
_MISSING = object()


def _install_patches(plugin: _VerifyCachePlugin) -> tuple[tuple[object, str, object], ...]:
    saved = tuple((owner, attribute, vars(owner).get(attribute, _MISSING)) for owner, attribute, _wrap in _PATCHES)
    for owner, attribute, wrap in _PATCHES:
        setattr(owner, attribute, wrap(getattr(owner, attribute), plugin))
    return saved


def _restore_patches(saved: tuple[tuple[object, str, object], ...]) -> None:
    for owner, attribute, original in saved:
        if original is _MISSING:
            delattr(owner, attribute)
        else:
            setattr(owner, attribute, original)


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
    if repo_path in scope.tracked:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'tracked path {repo_path!r}', repo_path)
    if not existed:
        return Access(AccessKind.READ, target, ReadClass.REPO, f'untracked path {repo_path!r} was absent', repo_path)
    return Access(
        AccessKind.READ, target, ReadClass.UNKEYABLE,
        f'read of untracked repository path {repo_path!r}, which existed when opened',
    )


def _absolute(path: str | os.PathLike[str], cwd: str | os.PathLike[str]) -> str:
    return os.path.normpath(os.path.join(os.fspath(cwd), os.fspath(path)))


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
