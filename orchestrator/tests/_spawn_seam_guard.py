"""A test must leave each spawn seam as it found it (task 12094).

A stub left installed on a process-global spawn seam does not fail the test
that leaked it: it fails some later, innocent test on the same xdist worker,
whose real spawn now silently returns the stub's canned answer. The guard
compares each seam with a per-test snapshot by identity, puts back any value
the test left behind, and fails that test, so the leaker is red and the rest
of the worker runs against the real seam.

It is a ``pytest_runtest_setup`` / ``pytest_runtest_teardown`` hook-wrapper
pair, not an autouse fixture, because in this suite an autouse fixture's
teardown runs BEFORE ``monkeypatch`` is undone (``df_pytest_isolation``'s
``_df_*`` autouse fixtures set ``monkeypatch`` up first), so a fixture would
report every legitimate ``monkeypatch.setattr`` of a seam as a leak. The
teardown wrapper checks after every function-scoped fixture has been torn
down.

``conftest.py::pytest_configure`` registers this module as a plugin, so, like
``_orch_suite_fixtures``, its hooks are session-global. The snapshot is taken
per test, so a seam patched by a module-, class- or session-scoped fixture
trips the guard by design.
"""

from __future__ import annotations

import importlib
from collections.abc import Generator, Iterable
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class SpawnSeam:
    module: str
    attribute: str

    @property
    def qualname(self) -> str:
        return f'{self.module}.{self.attribute}'


# 'orchestrator.verify.asyncio.…' and 'shared.cli_invoke.asyncio.…' patch
# targets mutate this same asyncio module object, so these entries cover them.
VERIFY_SPAWN_SEAMS: tuple[SpawnSeam, ...] = (
    SpawnSeam('orchestrator.verify', '_run_cmd'),
    SpawnSeam('asyncio', 'create_subprocess_exec'),
    SpawnSeam('asyncio', 'create_subprocess_shell'),
)


@dataclass(frozen=True)
class SpawnSeamSnapshot:
    captured: tuple[tuple[SpawnSeam, object], ...]


_INVARIANT = (
    'a test must leave each spawn seam as it found it; '
    'seams are patched only at function scope'
)
_REMEDY = (
    'Patch once around a concurrent fan-out (asyncio.gather / create_task), never '
    'inside each concurrent coroutine: nested patches of one global unwind in '
    'completion order, so all but a LIFO exit leave a stub behind. Never patch a '
    'spawn seam from a module-, class- or session-scoped fixture. The captured '
    'value has been put back.'
)


def _resolve(seam: SpawnSeam) -> object:
    return getattr(importlib.import_module(seam.module), seam.attribute)


def snapshot_spawn_seams(seams: Iterable[SpawnSeam] = VERIFY_SPAWN_SEAMS) -> SpawnSeamSnapshot:
    """Capture the value each of *seams* holds right now."""
    return SpawnSeamSnapshot(tuple((seam, _resolve(seam)) for seam in seams))


def _leaked_seams(snapshot: SpawnSeamSnapshot) -> list[tuple[SpawnSeam, object, object]]:
    """Each seam whose current value is not the captured one: (seam, captured, leftover)."""
    leaked = []
    for seam, captured in snapshot.captured:
        leftover = _resolve(seam)
        if leftover is not captured:
            leaked.append((seam, captured, leftover))
    return leaked


def restore_spawn_seams(snapshot: SpawnSeamSnapshot) -> list[tuple[SpawnSeam, object, object]]:
    """Put back every seam left replaced since *snapshot*: (seam, captured, leftover) each."""
    leaked = _leaked_seams(snapshot)
    for seam, captured, _ in leaked:
        setattr(importlib.import_module(seam.module), seam.attribute, captured)
    return leaked


def enforce_spawn_seams_restored(snapshot: SpawnSeamSnapshot) -> None:
    """Put back every seam left replaced since *snapshot*, then fail naming them."""
    leaked = restore_spawn_seams(snapshot)
    if not leaked:
        return
    offenders = '; '.join(
        f'{seam.qualname} was {captured!r}, left as {leftover!r}'
        for seam, captured, leftover in leaked
    )
    pytest.fail(f'Spawn seam leak: {_INVARIANT}. {offenders}. {_REMEDY}')


_SNAPSHOT = pytest.StashKey[SpawnSeamSnapshot]()

_SESSION_INTERRUPTS = (KeyboardInterrupt, pytest.exit.Exception)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    item.stash[_SNAPSHOT] = snapshot_spawn_seams()
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(
    item: pytest.Item, nextitem: pytest.Item | None,
) -> Generator[None, object, object]:
    """Check after every function-scoped fixture of *item* has been torn down.

    An interrupt of the teardown only has the seams put back, which leaves the
    ``finally`` nothing to fail on: pytest stops a session only for
    ``KeyboardInterrupt`` and ``pytest.exit``, so a failure raised in place of
    one would carry the session on.
    """
    snapshot = item.stash[_SNAPSHOT]
    try:
        return (yield)
    except _SESSION_INTERRUPTS:
        restore_spawn_seams(snapshot)
        raise
    finally:
        enforce_spawn_seams_restored(snapshot)
