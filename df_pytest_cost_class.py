"""What a test may cost: the cost-class vocabulary, its classifiers and its enforcement.

Every test belongs to one ordered class: small (no mark), medium, large or
host. A call that needs a higher class than the test declares is a violation.
The full definition, budgets and lanes live in ``docs/test-cost-classes.md``.

STDLIB + PYTEST ONLY, like ``df_pytest_isolation.py``: every test-root conftest
imports this module, and escalation's conftest stubs ``shared``.
"""
from __future__ import annotations

import enum
import ipaddress
import os
import shutil
import socket
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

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
