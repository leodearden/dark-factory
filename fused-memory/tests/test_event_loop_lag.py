"""Tests for the on-loop event-loop-lag heartbeat in ``server/background_loops.py`` (task 3778).

The defect this heartbeat exists to name: the reconciliation payload renderer
fanned ~500 synchronous ``git`` probes out on the event loop thread, wedging it
for 15-43 s at a stretch.  Every component looked individually healthy for days
— the systemd watchdog kept pinging (``_watchdog_thread_loop`` deliberately runs
OFF the loop on its own OS thread), the process was alive, and nothing logged.
The only symptom was ``/health`` timing out.

This heartbeat is that off-loop watchdog's ON-loop complement: it schedules a
callback for T, measures how late it actually ran, and — the point — FIRES a
WARNING when the overshoot crosses a ``ServerConfig``-sourced threshold.  A
queryable field alone is explicitly not what is wanted (INV-4 loud-over-silent);
the whole failure mode was "nobody was told".

Covers:
  * ``_loop_lag_iteration(overshoot_ms, threshold_ms)`` — the pure log-level
    decision, extracted for exactly the reason ``_thread_monitor_iteration``'s
    docstring gives (unit-testable without mocking ``asyncio.sleep``)
  * ``_loop_lag_monitor(threshold_ms, interval=None)`` — the sampling coroutine
  * ``start_loop_lag_monitor(config)`` — the retained-handle spawn helper
  * ``ServerConfig.loop_lag_warn_ms`` — the operator-tunable threshold

Pattern mirrors tests/test_thread_monitor.py (call the extracted pure iteration
function directly; ``caplog.at_level(..., logger='fused_memory.server.background_loops')``;
assert on rendered substrings).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib.util
import inspect
import logging
import pathlib
import time

import pytest
from _ast_guard import calls_named, parse_python_module
from pydantic import ValidationError
from shared.testing_virtual_clock import virtual_clock_test

from fused_memory.config.schema import ServerConfig
from fused_memory.server import background_loops


def _lag_records(caplog) -> list[logging.LogRecord]:
    """Every record this heartbeat emitted, in order."""
    return [r for r in caplog.records if 'loop_lag' in r.getMessage()]


async def _await_samples(recorded: list, count: int, *, bound_secs: float = 5.0) -> None:
    """Wait until *recorded* holds *count* samples — CAUSALLY, not by wall clock.

    "Sleep N intervals, then assert N samples landed" is a bet that the loop
    gets N turns inside that window.  It does not on an oversubscribed host:
    the whole process is descheduled, the monitor's timer and the test's own
    timer both expire inside one freeze, and the test resumes having seen
    fewer samples than it slept for — with the monitor entirely healthy.

    Measured on this branch (injected loop-thread block, monitor alive
    throughout, against ``sleep(interval * 15)`` at a 10 ms interval):
    0 ms block -> 14 samples, 100 ms -> 4, 120 ms -> 2, 130 ms -> 1, 145 ms ->
    0.  The verify leg that went red recorded exactly one sample at 37.7 ms of
    lag, on a box at load average 92-154 across 32 cores running 8 xdist
    workers — the same regime commit c8bdd6e89e measured 0.7 s of loop
    starvation in, and the same de-flake that commit applied there.

    Callers keep their existing sleep and add this gate before asserting, so a
    healthy run is unchanged (the gate returns immediately) and only a starved
    one waits.  *bound_secs* keeps a genuine regression — a monitor that really
    did die — failing loudly on the caller's own assertion instead of hanging;
    it sits far under the 60 s ``timeout`` in pyproject.toml, whose thread
    method would kill the whole xdist worker.
    """
    deadline = time.monotonic() + bound_secs
    while len(recorded) < count and time.monotonic() < deadline:
        await asyncio.sleep(0.005)


class _StubConfig:
    """Minimal stand-in for FusedMemoryConfig carrying only ``.server``."""

    def __init__(self, server: ServerConfig) -> None:
        self.server = server


# ---------------------------------------------------------------------------
# (a) the pure iteration function: INFO below threshold, WARNING at/above,
#     and the message NAMES the measured lag in ms.
# ---------------------------------------------------------------------------


class TestLoopLagIteration:
    """_loop_lag_iteration(overshoot_ms, threshold_ms) decides the log level."""

    def test_below_threshold_emits_info(self, caplog):
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            background_loops._loop_lag_iteration(12.5, 1000.0)
        records = _lag_records(caplog)
        assert len(records) == 1
        assert records[0].levelno == logging.INFO

    def test_at_threshold_emits_warning(self, caplog):
        """At/above, not merely above — a lag exactly at the operator's bar is a hit."""
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            background_loops._loop_lag_iteration(1000.0, 1000.0)
        records = _lag_records(caplog)
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING

    def test_above_threshold_emits_warning(self, caplog):
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            background_loops._loop_lag_iteration(29_200.0, 1000.0)
        records = _lag_records(caplog)
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING

    def test_message_names_the_measured_lag_in_ms(self, caplog):
        """The number must be IN the message — a queryable field alone is not the ask.

        29_200 ms is the measured render stall from the root-cause report; an
        operator grepping the journal must be able to read the magnitude off
        the line itself.
        """
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            background_loops._loop_lag_iteration(29_200.0, 1000.0)
        message = _lag_records(caplog)[0].getMessage()
        assert '29200' in message.replace(',', '').replace('_', ''), message
        assert 'ms' in message

    def test_warning_message_names_the_threshold_that_was_crossed(self, caplog):
        """Without the threshold the reader cannot tell how far over the bar it is."""
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            background_loops._loop_lag_iteration(4321.0, 1500.0)
        message = _lag_records(caplog)[0].getMessage()
        assert '1500' in message.replace(',', '').replace('_', ''), message

    def test_is_not_a_coroutine_function(self):
        """Pure and synchronous, so tests need not mock asyncio.sleep."""
        assert not inspect.iscoroutinefunction(background_loops._loop_lag_iteration)


# ---------------------------------------------------------------------------
# (b)/(c) the measuring coroutine reports a REAL overshoot, and is quiet when
#         the loop is healthy.
# ---------------------------------------------------------------------------


class TestLoopLagMonitorMeasurement:
    """_loop_lag_monitor measures actual scheduling delay, not a constant."""

    @pytest.mark.asyncio
    async def test_reports_real_overshoot_when_the_loop_is_blocked(self, monkeypatch):
        """THE test that would have named the 15-43 s defect, in seconds.

        Blocks the loop with a synchronous ``time.sleep`` — exactly what ~500
        inline ``subprocess.run`` git probes did — and asserts the heartbeat
        reports a lag of at least that magnitude.  An implementation that
        reported a constant, or that measured wall clock rather than scheduling
        delay, reads RED here.
        """
        blocked_secs = 0.40
        interval = 0.01
        recorded: list[tuple[float, float]] = []
        monkeypatch.setattr(
            background_loops, '_loop_lag_iteration',
            lambda overshoot_ms, threshold_ms: recorded.append((overshoot_ms, threshold_ms)),
        )

        task = asyncio.create_task(
            background_loops._loop_lag_monitor(threshold_ms=1.0, interval=interval),
        )
        try:
            await asyncio.sleep(0)  # let the monitor take its first timestamp
            time.sleep(blocked_secs)  # <-- the loop is now wedged, on purpose
            await asyncio.sleep(interval * 3)  # let the late timer callback run
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert recorded, 'heartbeat never reported — a blocked loop must be observable'
        worst_ms = max(overshoot for overshoot, _ in recorded)
        floor_ms = (blocked_secs - interval) * 1000 * 0.8
        assert worst_ms >= floor_ms, (
            f'reported lag {worst_ms:.1f}ms is below the {floor_ms:.1f}ms floor implied '
            f'by a {blocked_secs * 1000:.0f}ms block — the probe is not measuring '
            f'scheduling delay'
        )

    @pytest.mark.asyncio
    async def test_idle_loop_reports_near_zero_lag_and_never_warns(self, monkeypatch, caplog):
        """No false alarm in the steady state.

        An idle loop overshoots a timer by microseconds-to-milliseconds.  With
        the shipped threshold (three orders of magnitude above that) the
        heartbeat must stay at INFO — a heartbeat that cries wolf gets muted,
        and then the next 29 s stall goes unreported again.
        """
        interval = 0.01
        recorded: list[tuple[float, float]] = []
        real_iteration = background_loops._loop_lag_iteration

        def _spy(overshoot_ms: float, threshold_ms: float) -> None:
            recorded.append((overshoot_ms, threshold_ms))
            real_iteration(overshoot_ms, threshold_ms)

        monkeypatch.setattr(background_loops, '_loop_lag_iteration', _spy)
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 1)

        threshold_ms = float(ServerConfig().loop_lag_warn_ms)
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            task = asyncio.create_task(
                background_loops._loop_lag_monitor(threshold_ms=threshold_ms, interval=interval),
            )
            try:
                await asyncio.sleep(interval * 8)
                # Gate to ONE sample, not to the ~8 the sleep expects: the
                # assertion below is on the MAXIMUM overshoot, so every extra
                # sample can only raise it. One is what 'must still beat' needs.
                await _await_samples(recorded, 1)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        assert recorded, 'an idle heartbeat must still beat'
        worst_ms = max(overshoot for overshoot, _ in recorded)
        assert worst_ms < threshold_ms, f'idle overshoot {worst_ms:.1f}ms crossed the bar'
        warnings = [r for r in _lag_records(caplog) if r.levelno >= logging.WARNING]
        assert warnings == [], f'idle loop must not warn; got {[r.getMessage() for r in warnings]}'

    @virtual_clock_test
    async def test_overshoot_excludes_the_intended_sleep(self, monkeypatch):
        """The reported number is OVERSHOOT, not elapsed time.

        On the virtual clock every timer resumes exactly when due, so a correct
        monitor reports ~0 on every sample, while one that counted the sleep
        would report ~interval on every sample. Host load can move neither.
        """
        interval = 0.1
        whole_intervals = 5
        recorded: list[float] = []
        monkeypatch.setattr(
            background_loops, '_loop_lag_iteration',
            lambda overshoot_ms, threshold_ms: recorded.append(overshoot_ms),
        )
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 1)

        task = asyncio.create_task(
            background_loops._loop_lag_monitor(threshold_ms=10_000.0, interval=interval),
        )
        try:
            await asyncio.sleep(interval * (whole_intervals + 0.5))
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert len(recorded) == whole_intervals, (
            f'expected one sample per whole interval; got {recorded}'
        )
        assert recorded == pytest.approx([0.0] * whole_intervals, abs=1e-6), (
            f'on-time timers reported non-zero overshoot {recorded} (ms); '
            f'~{interval * 1000:.0f} on each means the sleep is being counted'
        )

    @pytest.mark.asyncio
    async def test_a_raising_iteration_does_not_kill_the_heartbeat(self, monkeypatch):
        """A logging hiccup must not silently end the monitor.

        Same reasoning as _watchdog_thread_loop's guard (task 1731): a dead
        heartbeat is indistinguishable from a healthy one, which is the exact
        failure class this whole task is about.
        """
        interval = 0.01
        calls: list[float] = []

        def _boom(overshoot_ms: float, threshold_ms: float) -> None:
            calls.append(overshoot_ms)
            raise RuntimeError('logging backend exploded')

        monkeypatch.setattr(background_loops, '_loop_lag_iteration', _boom)
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 1)

        task = asyncio.create_task(
            background_loops._loop_lag_monitor(threshold_ms=1.0, interval=interval),
        )
        try:
            # ~15 samples' worth of wall clock; two are enough to prove the
            # loop survived the first raise. The gate, not the sleep, is what
            # makes "two happened" true on a starved box (see _await_samples).
            await asyncio.sleep(interval * 15)
            await _await_samples(calls, 2)
            assert len(calls) >= 2, 'monitor stopped after the first raise'
            assert not task.done(), 'monitor task died on a logging error'
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


# ---------------------------------------------------------------------------
# (d) retained handle + clean cancellation (the checkpoint_task pattern, NOT
#     thread_monitor_loop's fire-and-forget spawn).
# ---------------------------------------------------------------------------


class TestLoopLagMonitorLifecycle:
    """The monitor is spawned with a retained handle and cancels cleanly."""

    @pytest.mark.asyncio
    async def test_start_returns_a_named_task_handle(self):
        """Returning the handle is the structural difference from fire-and-forget.

        ``server/main.py::run_server`` spawns ``thread_monitor_loop`` with a
        bare ``asyncio.create_task`` that keeps no reference: the task can be
        GC'd mid-flight and emits a 'Task was destroyed but it is pending' line
        on shutdown.  That is a pre-existing wart, not a pattern to copy —
        ``run_server``'s retained ``checkpoint_task`` is the correct precedent.
        """
        config = _StubConfig(ServerConfig())
        task = background_loops.start_loop_lag_monitor(config)
        try:
            assert isinstance(task, asyncio.Task)
            assert task.get_name(), 'task must be named so it is identifiable in a task dump'
            assert 'loop_lag' in task.get_name()
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    @pytest.mark.asyncio
    async def test_cancellation_is_clean(self, monkeypatch):
        """cancel() + await must settle as cancelled, raising nothing else."""
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INTERVAL', 0.01)
        config = _StubConfig(ServerConfig())
        task = background_loops.start_loop_lag_monitor(config)
        await asyncio.sleep(0.02)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    def test_run_server_cancels_the_monitor_from_a_finally_block(self):
        """Structural check over run_server's PARSED body, not its text.

        No behavioural equivalent exists: ``run_server`` binds two uvicorn
        ports and constructs every store in the process, so it cannot be driven
        from a unit test.  What can still be asserted is the shape, and the
        shape is what breaks: a cancel that drifts out of the ``finally`` (or
        below an early ``return``) leaks the task and reintroduces the
        "Task was destroyed but it is pending" wart this helper exists to
        avoid, while the spawn disappearing entirely would leave the heartbeat
        never running in production with every other test still green.

        Asserted over the AST, and the task's own name is DERIVED from the
        spawn's assignment target rather than spelled out, so renaming the
        local is not a failure — the earlier version of this test matched the
        literal strings ``'loop_lag_task.cancel()'`` and
        ``'await loop_lag_task'``, which pinned a local variable's spelling
        while passing happily if the cancel moved out of the ``finally``.  Same
        move as the `inspect.getsource` tripwires already retired elsewhere in
        this suite.
        """
        spec = importlib.util.find_spec('fused_memory.server.main')
        assert spec is not None and spec.origin is not None
        tree = parse_python_module(pathlib.Path(spec.origin).resolve())
        run_server = next(
            (
                node for node in ast.walk(tree)
                if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)
                and node.name == 'run_server'
            ),
            None,
        )
        assert run_server is not None, 'run_server not found in server/main.py'

        # `ast.AnnAssign` as well as `ast.Assign`: the spawn is annotated
        # (`loop_lag_task: asyncio.Task[None] = ...`) and dropping the
        # annotation must not read as "the spawn is gone".
        spawns = [
            node for node in ast.walk(run_server)
            if isinstance(node, ast.Assign | ast.AnnAssign)
            and node.value is not None
            and calls_named(node.value, 'start_loop_lag_monitor')
        ]
        assert len(spawns) == 1, (
            'run_server must spawn the loop-lag heartbeat exactly once and keep '
            f'the handle; found {len(spawns)} assignments from it'
        )
        spawn = spawns[0]
        bound = spawn.targets if isinstance(spawn, ast.Assign) else [spawn.target]
        targets = [t for t in bound if isinstance(t, ast.Name)]
        assert targets, 'the spawned task must be bound to a name, not discarded'
        handle = targets[0].id

        def _cancels_and_awaits(body) -> bool:
            cancelled = any(
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == handle
                for stmt in body
                for call in calls_named(stmt, 'cancel')
            )
            awaited = any(
                isinstance(node, ast.Await)
                and isinstance(node.value, ast.Name)
                and node.value.id == handle
                for stmt in body
                for node in ast.walk(stmt)
            )
            return cancelled and awaited

        assert any(
            _cancels_and_awaits(node.finalbody)
            for node in ast.walk(run_server)
            if isinstance(node, ast.Try)
        ), (
            f'teardown must cancel AND await `{handle}` from a `finally` block '
            '(the checkpoint_task pattern) so it settles on every exit path, '
            'not only the happy one'
        )


# ---------------------------------------------------------------------------
# (e) the threshold is operator-tunable via ServerConfig, never a literal.
# ---------------------------------------------------------------------------


class TestLoopLagThresholdIsConfigSourced:
    """ServerConfig.loop_lag_warn_ms drives the heartbeat, not a hardcoded number."""

    def test_default_is_well_clear_of_idle_noise_and_below_the_observed_stall(self):
        """Between the ~12-35 ms idle baseline and the 15-43 s observed stalls."""
        default = ServerConfig().loop_lag_warn_ms
        assert default > 100, 'a threshold near the idle baseline would cry wolf'
        assert default <= 5_000, 'a threshold above ~5s would have missed the 15s /health failures'

    def test_override_round_trips(self):
        assert ServerConfig(loop_lag_warn_ms=250).loop_lag_warn_ms == 250

    def test_rejects_non_int(self):
        with pytest.raises(ValidationError):
            ServerConfig(loop_lag_warn_ms='not-an-int')  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_threshold_moves_when_the_config_value_moves(self, monkeypatch):
        """The value the monitor compares against IS the configured one.

        Asserted by observing the threshold the monitor forwards to the pure
        iteration function for a deliberately non-default config value — a
        module literal would keep reporting 1000 here.
        """
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INTERVAL', 0.01)
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 1)
        seen: list[float] = []
        monkeypatch.setattr(
            background_loops, '_loop_lag_iteration',
            lambda overshoot_ms, threshold_ms: seen.append(threshold_ms),
        )

        config = _StubConfig(ServerConfig(loop_lag_warn_ms=137))
        task = background_loops.start_loop_lag_monitor(config)
        try:
            await asyncio.sleep(0.05)
            await _await_samples(seen, 1)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert seen, 'monitor never reported'
        assert set(seen) == {137.0}, f'threshold did not follow the config: {sorted(set(seen))}'

    @pytest.mark.asyncio
    async def test_a_low_configured_threshold_makes_a_small_lag_warn(self, monkeypatch, caplog):
        """End-to-end: config -> monitor -> WARNING, on a real measured overshoot.

        The same 150 ms block is INFO-level noise under the shipped 1000 ms
        default and a WARNING under a 25 ms operator override, which is what
        "tunable" has to mean.
        """
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INTERVAL', 0.01)
        config = _StubConfig(ServerConfig(loop_lag_warn_ms=25))

        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            task = background_loops.start_loop_lag_monitor(config)
            try:
                await asyncio.sleep(0)
                time.sleep(0.15)
                await asyncio.sleep(0.05)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        warnings = [r for r in _lag_records(caplog) if r.levelno >= logging.WARNING]
        assert warnings, (
            'a 150ms block against a 25ms configured threshold must WARN; '
            f'records={[r.getMessage() for r in _lag_records(caplog)]}'
        )


# ---------------------------------------------------------------------------
# Log-volume discipline: every crossing is loud, the routine heartbeat is not.
# ---------------------------------------------------------------------------


class TestLoopLagReportingCadence:
    """Above-threshold samples always report; below-threshold ones are throttled."""

    @pytest.mark.asyncio
    async def test_below_threshold_samples_are_throttled_to_the_info_cadence(
        self, monkeypatch,
    ):
        """Sampling is frequent (so a stall is actually caught) but INFO is not.

        Sampling every _LOOP_LAG_INTERVAL is what makes a 15-43 s stall
        overlap a deadline and be measured at near-full magnitude; reporting
        every one of those samples at INFO would be thousands of lines a day.
        """
        interval = 0.01
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 5)
        reported: list[float] = []
        monkeypatch.setattr(
            background_loops, '_loop_lag_iteration',
            lambda overshoot_ms, threshold_ms: reported.append(overshoot_ms),
        )

        task = asyncio.create_task(
            background_loops._loop_lag_monitor(threshold_ms=10_000.0, interval=interval),
        )
        try:
            await asyncio.sleep(interval * 20)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # ~20 samples' worth of wall clock; at one report per 5 samples that is
        # ~4, while an unthrottled implementation reports every sample. The bar
        # sits between the two so a loaded box (fewer samples) cannot fail it.
        assert len(reported) <= 8, f'INFO cadence not throttled: {len(reported)} reports'

    @pytest.mark.asyncio
    async def test_above_threshold_samples_are_never_throttled(self, monkeypatch):
        """A crossing is reported on the sample it happens — never deferred."""
        interval = 0.01
        monkeypatch.setattr(background_loops, '_LOOP_LAG_INFO_EVERY', 1_000_000)
        reported: list[float] = []
        monkeypatch.setattr(
            background_loops, '_loop_lag_iteration',
            lambda overshoot_ms, threshold_ms: reported.append(overshoot_ms),
        )

        task = asyncio.create_task(
            background_loops._loop_lag_monitor(threshold_ms=0.0, interval=interval),
        )
        try:
            # ~15 samples' worth of wall clock. Only two reports are required:
            # under the throttle constant patched above, a throttled
            # implementation emits at most one in any realistic window. The
            # gate makes the sample count causal rather than a wall-clock bet
            # (see _await_samples); a throttled implementation still reports
            # at most one, so it waits out the bound and fails below.
            await asyncio.sleep(interval * 15)
            await _await_samples(reported, 2)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert len(reported) >= 2, (
            'threshold crossings must bypass the INFO throttle; '
            f'got {len(reported)} reports'
        )
