"""A test must leave each spawn seam as it found it (task 12094).

A stub left installed on a process-global spawn seam does not fail the test
that leaked it: it fails some later, innocent test on the same xdist worker,
whose real spawn now silently returns the stub's canned answer. The guard
compares each seam with a per-test snapshot by identity, puts back any value
the test left behind, and fails that test, so the leaker is red and the rest
of the worker runs against the real seam.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable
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


def enforce_spawn_seams_restored(snapshot: SpawnSeamSnapshot) -> None:
    """Put back every seam left replaced since *snapshot*, then fail naming them."""
    leaked = _leaked_seams(snapshot)
    if not leaked:
        return
    for seam, captured, _ in leaked:
        setattr(importlib.import_module(seam.module), seam.attribute, captured)
    offenders = '; '.join(
        f'{seam.qualname} was {captured!r}, left as {leftover!r}'
        for seam, captured, leftover in leaked
    )
    pytest.fail(f'Spawn seam leak: {_INVARIANT}. {offenders}. {_REMEDY}')
