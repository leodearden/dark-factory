"""The verify-result cache's per-test observer: what each test read, as keyable
repository inputs or as an unkeyable access, recorded for the offline lane and
enforced on the task role (plans/verify-result-cache-prd.md § Per-test tier).
"""
from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path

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
    """Register the ``repo_state`` marker, from every test root's ``pytest_configure``."""
    if config.pluginmanager.has_plugin(PLUGIN_NAME) or _MARKER_LINE in config.getini('markers'):
        return
    config.addinivalue_line('markers', _MARKER_LINE)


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
    prefix = os.fspath(root)
    return target == prefix or target.startswith(prefix.rstrip('/') + '/')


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
