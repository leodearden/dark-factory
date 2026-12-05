"""In-process registry of reconciliation full cycles currently in flight.

Source of the machine-readable ``recon_busy`` signal on the fused-memory
``/health`` endpoint (task 2703 δ). ``ReconciliationHarness.run_full_cycle``
wraps its stage-execution block in::

    with self._active_runs.track(run_id, project_id, started_at) as active:
        for stage in stages:
            active.stage(stage.stage_id.value)
            ...

so a full cycle in flight is a structured entry, and — because the entry is
cleared in the context manager's ``finally`` — it is cleared on EVERY exit
path: a normal return, an ``Exception``, or the ``asyncio.CancelledError``
that a timeout/shutdown raises mid-stage (survey E1). That last case is why
this is a context manager and not a pair of add/remove calls: a restart
cancelled mid-cycle must not leak a phantom-busy entry.

Each entry also carries a progress stamp (``progressed_at``, moved on entry
and on every stage transition) and the ``stage_run_id`` whose stage CLI is
executing; ``progress_snapshot()`` exposes them for the cycle-progress alarm
(``cycle_progress_alarm.py``, task 3767) to age.

Pure and stdlib-only: no I/O, no awaits. The harness runs a single-threaded
asyncio loop, so ``snapshot()`` reads are atomic with respect to the
``track``/``stage``/exit mutations (there is no ``await`` between them), and
``snapshot()`` never raises.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class CycleProgress:
    """An immutable view of one in-flight cycle's progress."""

    project_id: str
    run_id: str
    started_at: str
    stage: str | None
    stage_run_id: str
    progressed_at: datetime


class _RunHandle:
    """Handle yielded by ``ActiveRunRegistry.track``; ``stage(name)`` moves
    this run's entry to stage *name* through ``ActiveRunRegistry.enter_stage``.
    """

    def __init__(self, registry: ActiveRunRegistry, run_id: str) -> None:
        self._registry = registry
        self._run_id = run_id

    def stage(self, name: str | None) -> None:
        """Set the current stage name for this run's entry."""
        self._registry.enter_stage(self._run_id, name, stage_run_id=self._run_id)


class ActiveRunRegistry:
    """Tracks reconciliation full cycles currently in flight, keyed by run_id."""

    def __init__(self, clock: Callable[[], datetime] = _utc_now) -> None:
        self._clock = clock
        # run_id -> entry. Insertion order is preserved by dict, so
        # snapshot() reports runs in the order they started.
        self._runs: dict[str, CycleProgress] = {}

    @property
    def clock(self) -> Callable[[], datetime]:
        """The single clock progress is stamped on (and aged on)."""
        return self._clock

    @contextmanager
    def track(
        self, run_id: str, project_id: str, started_at: str
    ) -> Iterator[_RunHandle]:
        """Mark *run_id* active for the duration of the ``with`` block.

        The entry is registered on entry and cleared in the ``finally`` — so
        it clears on a normal return, on an ``Exception``, and on a
        ``BaseException`` such as the ``asyncio.CancelledError`` raised when a
        cycle is cancelled mid-stage. Yields a :class:`_RunHandle` whose
        ``stage(name)`` updates the entry's current stage.
        """
        self._runs[run_id] = CycleProgress(
            project_id=project_id,
            run_id=run_id,
            started_at=started_at,
            stage=None,
            stage_run_id=run_id,
            progressed_at=self._clock(),
        )
        try:
            yield _RunHandle(self, run_id)
        finally:
            self._runs.pop(run_id, None)

    def enter_stage(
        self, run_id: str, stage: str | None, *, stage_run_id: str
    ) -> None:
        """Move *run_id*'s entry to *stage*, executed by *stage_run_id*.

        Stamps progress. A no-op for a run that is not tracked.
        """
        entry = self._runs.get(run_id)
        if entry is None:
            return
        self._runs[run_id] = replace(
            entry, stage=stage, stage_run_id=stage_run_id, progressed_at=self._clock(),
        )

    def snapshot(self) -> list[dict]:
        """Return the in-flight runs as independent, JSON-serializable dicts
        in insertion order. Never raises; the returned dicts are shallow
        copies, so mutating them does not alter registry state."""
        return [
            {
                "project_id": entry.project_id,
                "run_id": entry.run_id,
                "stage": entry.stage,
                "started_at": entry.started_at,
            }
            for entry in self._runs.values()
        ]

    def progress_snapshot(self) -> tuple[CycleProgress, ...]:
        """Return each in-flight run's progress, in insertion order."""
        return tuple(self._runs.values())

    def project_of(self, run_id: str) -> str | None:
        """Return the project of the in-flight cycle whose run id, or whose
        executing stage's run id, is *run_id*; None when no cycle carries it."""
        for entry in self._runs.values():
            if run_id in (entry.run_id, entry.stage_run_id):
                return entry.project_id
        return None
