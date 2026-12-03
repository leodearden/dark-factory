"""What a test may cost: the cost-class vocabulary, its classifiers and its enforcement.

Every test belongs to one ordered class: small (no mark), medium, large or
host. A call that needs a higher class than the test declares is a violation.
The full definition, budgets and lanes live in ``docs/test-cost-classes.md``.

STDLIB + PYTEST ONLY, like ``df_pytest_isolation.py``: every test-root conftest
imports this module, and escalation's conftest stubs ``shared``.
"""
from __future__ import annotations

import asyncio
import contextlib
import enum
import functools
import glob
import inspect
import ipaddress
import itertools
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent


class CostClass(enum.IntEnum):
    SMALL = 0
    MEDIUM = 1
    LARGE = 2
    HOST = 3

    @property
    def label(self) -> str:
        return self.name.lower()

    @property
    def marker(self) -> str | None:
        return None if self is CostClass.SMALL else self.label

    @property
    def lane(self) -> str:
        return _LANES[self]


_LANES = MappingProxyType({
    CostClass.SMALL: 'every verify (task, merge and the offline lane)',
    CostClass.MEDIUM: 'every verify (task, merge and the offline lane)',
    CostClass.LARGE: (
        'the offline lane (task role only when the diff touches its file; '
        'merge once per tree-hash through the verify-result cache once that exists)'
    ),
    CostClass.HOST: 'the main-tip sweep or the offline lane, never in a gate',
})

COST_CLASS_MARKERS = MappingProxyType({c.marker: c for c in CostClass if c.marker is not None})

IMPLIED_COST_CLASSES = MappingProxyType({
    'integration': CostClass.HOST,
    'smoke': CostClass.HOST,
    'warm_lane_bash': CostClass.LARGE,
})


_CLASS_BY_MARKER = MappingProxyType({**IMPLIED_COST_CLASSES, **COST_CLASS_MARKERS})


def declared_cost_class(marker_names: Iterable[str]) -> CostClass:
    """The MAX class over the cost marks and the off-gate buckets in *marker_names*."""
    return max(
        (_CLASS_BY_MARKER.get(name, CostClass.SMALL) for name in marker_names),
        default=CostClass.SMALL,
    )


LARGE_EXECUTABLES = frozenset({
    'uv', 'uvx', 'pyright', 'basedpyright', 'npx', 'npm', 'node', 'bwrap',
    'cargo', 'docker', 'podman', 'playwright', 'chromium', 'pytest',
})
LARGE_PYTHON_MODULES = frozenset({'pytest', 'pyright'})
HOST_EXECUTABLES = frozenset({
    'systemctl', 'journalctl', 'loginctl', 'crontab', 'systemd-run', 'busctl',
})
SLEEP_THRESHOLD_SECS = 0.05


def _is_under(path: Path, root: Path) -> bool:
    return path.is_relative_to(root.resolve())


def _python_module(argv: Sequence[str]) -> str | None:
    if not os.path.basename(argv[0]).startswith('python'):
        return None
    for flag, value in zip(argv[1:], argv[2:], strict=False):
        if flag == '-m':
            return value
    return None


def classify_spawn(
    argv: Sequence[str], *, path_env: str, repo_root: Path, temp_root: Path,
) -> CostClass:
    """The class a spawn of *argv* requires; *path_env* resolves a bare executable name."""
    name = os.path.basename(argv[0])
    if name in LARGE_EXECUTABLES or _python_module(argv) in LARGE_PYTHON_MODULES:
        return CostClass.LARGE
    if name in HOST_EXECUTABLES:
        found = shutil.which(argv[0], path=path_env)
        if found is not None:
            resolved = Path(found).resolve()
            if not (_is_under(resolved, temp_root) or _is_under(resolved, repo_root)):
                return CostClass.HOST
    return CostClass.MEDIUM


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(address, 'ipv4_mapped', None)
    return address.is_loopback or (mapped is not None and mapped.is_loopback)


def classify_connect(family: int, address: object) -> CostClass:
    """The class a connect to *address* in *family* requires: local is medium, the rest host."""
    if family == socket.AF_UNIX:
        return CostClass.MEDIUM
    if family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and address:
        host = address[0]
        if isinstance(host, bytes):
            host = host.decode('ascii', 'replace')
        if isinstance(host, str) and _is_loopback(host):
            return CostClass.MEDIUM
    return CostClass.HOST


def classify_sleep(seconds: float) -> CostClass | None:
    return CostClass.MEDIUM if seconds >= SLEEP_THRESHOLD_SECS else None


def classify_walk(
    root: str | bytes | os.PathLike[str], *,
    repo_root: Path, temp_root: Path, prefixes: Iterable[Path], cwd: Path,
) -> CostClass | None:
    """The class a tree walk from *root* requires; a relative *root* resolves against *cwd*."""
    resolved = (cwd / os.fsdecode(root)).resolve()
    if _is_under(resolved, temp_root) or any(_is_under(resolved, prefix) for prefix in prefixes):
        return None
    return CostClass.MEDIUM if _is_under(resolved, repo_root) else CostClass.HOST


class Mode(enum.Enum):
    OFF = 'off'
    WARN = 'warn'
    RAISE = 'raise'


MODE_ENV = 'DF_COST_CLASS_MODE'
CENSUS_ENV = 'DF_COST_CLASS_CENSUS'
VERIFY_ROLE_ENV = 'DF_VERIFY_ROLE'
GATE_ROLES = frozenset({'task', 'merge'})
DEFAULT_MODE = Mode.WARN


def resolve_mode(environ: Mapping[str, str]) -> Mode:
    value = environ.get(MODE_ENV)
    if value is None:
        return DEFAULT_MODE
    try:
        return Mode(value)
    except ValueError:
        allowed = ', '.join(repr(mode.value) for mode in Mode)
        raise pytest.UsageError(f'{MODE_ENV}={value!r} is not one of {allowed}') from None


class CallKind(enum.Enum):
    SPAWN = 'spawn'
    CONNECT = 'connect'
    SLEEP = 'sleep'
    WALK = 'walk'


@dataclass(frozen=True)
class CostfulCall:
    """One intercepted call: what it was (*detail*) and the class it *required*."""

    kind: CallKind
    detail: str
    required: CostClass


class CostClassViolation(Exception):
    """A call needed a higher cost class than its test declares (mode RAISE)."""


class CostClassWarning(UserWarning):
    """The same violation in mode WARN; a fresh UserWarning so no ``error:`` filter escalates it."""


_REMEDIES = MappingProxyType({
    CallKind.SPAWN: 'call the entry point in-process',
    CallKind.CONNECT: 'use an in-process fake',
    CallKind.SLEEP: 'inject the clock',
    CallKind.WALK: 'build the tree under tmp_path',
})


def violation_message(label: str, declared: CostClass, call: CostfulCall) -> str:
    return (
        f'{label} is {declared.label} but {call.kind.value} `{call.detail}` requires '
        f'{call.required.label}: mark it {call.required.label} or {_REMEDIES[call.kind]}. '
        'See docs/test-cost-classes.md'
    )


Observer = Callable[[CostfulCall], None]


@dataclass
class Enforcement:
    """The observer that holds a scope to its *declared* class, as *mode* says."""

    declared: CostClass
    mode: Mode
    label: str
    violations: list[CostfulCall] = field(default_factory=list)

    def __call__(self, call: CostfulCall) -> None:
        if call.required <= self.declared:
            return
        self.violations.append(call)
        if self.mode is Mode.OFF:
            return
        message = violation_message(self.label, self.declared, call)
        if self.mode is Mode.RAISE:
            raise CostClassViolation(message)
        warnings.warn(CostClassWarning(message), stacklevel=4)


class _Scope:
    def __init__(self, observers: tuple[Observer, ...]) -> None:
        self.observers = observers


_thread_state = threading.local()


def _scope_stack() -> list[_Scope]:
    stack: list[_Scope] | None = getattr(_thread_state, 'stack', None)
    if stack is None:
        stack = _thread_state.stack = []
    return stack


@contextlib.contextmanager
def observing(*observers: Observer) -> Iterator[None]:
    """Send this thread's costful calls to *observers* only, until exit; none discards them."""
    scope = _Scope(observers)
    stack = _scope_stack()
    stack.append(scope)
    try:
        yield
    finally:
        stack.remove(scope)


@contextlib.contextmanager
def cost_class_scope(
    *, declared: CostClass, mode: Mode, label: str, observers: Iterable[Observer] = (),
) -> Iterator[Enforcement]:
    """Hold this thread's calls to *declared* until exit, feeding *observers* first.

    Enforcement observes last, so a raise never hides a call from the others.
    """
    install_interception()
    enforcement = Enforcement(declared, mode, label)
    with observing(*observers, enforcement):
        yield enforcement


def session_amortised() -> contextlib.AbstractContextManager[None]:
    """Charge nothing for the wrapped code: a lazy SESSION cache built once for every test.

    Never valid for per-test work, which would then cost nothing it is charged for.
    """
    return observing()


def _charging_scope() -> _Scope | None:
    stack = _scope_stack()
    return stack[-1] if stack and stack[-1].observers else None


def _charge(scope: _Scope, call: CostfulCall | None) -> None:
    if call is not None:
        for observer in scope.observers:
            observer(call)


CallOf = Callable[..., CostfulCall | None]


def _intercepting(original: Callable[..., Any], call_of: CallOf) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(original):
        @functools.wraps(original)
        async def intercepted_coroutine(*args: Any, **kwargs: Any) -> Any:
            scope = _charging_scope()
            if scope is not None:
                _charge(scope, call_of(*args, **kwargs))
            return await original(*args, **kwargs)
        return intercepted_coroutine

    @functools.wraps(original)
    def intercepted(*args: Any, **kwargs: Any) -> Any:
        scope = _charging_scope()
        if scope is None:
            return original(*args, **kwargs)
        _charge(scope, call_of(*args, **kwargs))
        with observing():
            return original(*args, **kwargs)
    return intercepted


def _temp_root() -> Path:
    return Path(tempfile.gettempdir())


def _spawn_call(
    argv: Sequence[str], *, executable: str | bytes | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> CostfulCall:
    classified = [os.fsdecode(executable) if executable is not None else argv[0], *argv[1:]]
    path_env = os.pathsep.join(os.get_exec_path(env))
    required = classify_spawn(classified, path_env=path_env, repo_root=REPO_ROOT, temp_root=_temp_root())
    return CostfulCall(CallKind.SPAWN, shlex.join(argv), required)


def _popen_call(self: subprocess.Popen[Any], *args: Any) -> CostfulCall:
    bound = _EXECUTE_CHILD_SIGNATURE.bind(self, *args).arguments
    given = bound['args']
    argv = [os.fsdecode(given)] if isinstance(given, (str, bytes, os.PathLike)) else [os.fsdecode(a) for a in given]
    if bound['shell']:
        argv = ['/bin/sh', '-c', *argv]
    return _spawn_call(argv, executable=bound['executable'], env=bound['env'])


_EXECUTE_CHILD_SIGNATURE = inspect.signature(subprocess.Popen._execute_child)  # pyright: ignore[reportAttributeAccessIssue]


def _system_call(command: str | bytes) -> CostfulCall:
    return _spawn_call(['/bin/sh', '-c', os.fsdecode(command)])


def _posix_spawn_call(path: Any, argv: Sequence[Any], env: Mapping[str, str], *_: Any, **__: Any) -> CostfulCall:
    decoded = [os.fsdecode(a) for a in argv] or [os.fsdecode(path)]
    return _spawn_call(decoded, executable=path, env=env)


def _fork_call() -> CostfulCall:
    return CostfulCall(CallKind.SPAWN, 'os.fork()', CostClass.MEDIUM)


def _connect_call(self: socket.socket, address: Any) -> CostfulCall:
    detail = f'{address[0]}:{address[1]}' if isinstance(address, tuple) else os.fsdecode(address)
    return CostfulCall(CallKind.CONNECT, detail, classify_connect(self.family, address))


def _sleep_call(seconds: float, *_: Any, **__: Any) -> CostfulCall | None:
    required = classify_sleep(seconds)
    return None if required is None else CostfulCall(CallKind.SLEEP, repr(seconds), required)


_PREFIXES = tuple(Path(p) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix})


def _walk_call_at(root: str) -> CostfulCall | None:
    required = classify_walk(
        root, repo_root=REPO_ROOT, temp_root=_temp_root(), prefixes=_PREFIXES, cwd=Path.cwd(),
    )
    return None if required is None else CostfulCall(CallKind.WALK, root, required)


def _literal_root(pattern: str | bytes | os.PathLike[str]) -> str:
    """The directory a glob *pattern* searches: its components before the first wildcard."""
    components = os.fsdecode(pattern).split(os.sep)[:-1]
    literal = itertools.takewhile(lambda component: not glob.has_magic(component), components)
    return os.sep.join(literal) or os.curdir


def _os_walk_call(top: Any, *_: Any, **__: Any) -> CostfulCall | None:
    return _walk_call_at(os.fsdecode(top))


def _path_walk_call(self: Path, *_: Any, **__: Any) -> CostfulCall | None:
    return _walk_call_at(str(self))


def _path_glob_call(self: Path, pattern: Any, *_: Any, **__: Any) -> CostfulCall | None:
    return _walk_call_at(os.path.join(self, _literal_root(pattern)))


def _glob_call(pathname: Any, *_: Any, root_dir: Any = None, **__: Any) -> CostfulCall | None:
    base = os.fsdecode(root_dir) if root_dir is not None else os.getcwd()
    return _walk_call_at(os.path.join(base, _literal_root(pathname)))


def _interception_points() -> tuple[tuple[object, str, CallOf], ...]:
    return (
        (subprocess.Popen, '_execute_child', _popen_call),
        (os, 'system', _system_call),
        (os, 'posix_spawn', _posix_spawn_call),
        (os, 'posix_spawnp', _posix_spawn_call),
        (os, 'fork', _fork_call),
        (socket.socket, 'connect', _connect_call),
        (socket.socket, 'connect_ex', _connect_call),
        (time, 'sleep', _sleep_call),
        (asyncio, 'sleep', _sleep_call),
        (asyncio.tasks, 'sleep', _sleep_call),
        (os, 'walk', _os_walk_call),
        (Path, 'walk', _path_walk_call),
        (Path, 'glob', _path_glob_call),
        (Path, 'rglob', _path_glob_call),
        (glob, 'glob', _glob_call),
        (glob, 'iglob', _glob_call),
    )


@functools.cache
def install_interception() -> None:
    """Route every interception point through this thread's innermost scope, once per process.

    Never uninstalled: with no scope active each call passes straight through.
    """
    for owner, name, call_of in _interception_points():
        original = getattr(owner, name, None)
        if original is not None:
            setattr(owner, name, _intercepting(original, call_of))
