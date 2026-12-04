"""Tests for the thread monitor in ``server/background_loops.py``.

Covers:
  * ``_snapshot_threads()`` — categorises live threads by name prefix
  * ``_thread_monitor_iteration(prev, threshold) -> int`` — decides log level
    and calls _snapshot_threads when above threshold
  * ``thread_monitor_loop(threshold, interval)`` — feeds each iteration's
    result into the next, starting from zero, and outlives a raising sample

Pattern mirrors tests/test_periodic_checkpoint.py (caplog-based logging tests).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading

import pytest
from _fm_polling import poll_until

from fused_memory.server import background_loops


class TestSnapshotThreads:
    """_snapshot_threads() returns a categorised count dict."""

    def test_returns_total_key_matching_enumerate(self):
        """_total must equal len(threading.enumerate())."""
        snapshot = background_loops._snapshot_threads()
        assert '_total' in snapshot
        # Allow ±1 for thread churn between enumerate() calls
        assert abs(snapshot['_total'] - len(threading.enumerate())) <= 1

    def test_bucket_counts_sum_to_total(self):
        """Sum of all non-_total buckets must equal _total."""
        snapshot = background_loops._snapshot_threads()
        total = snapshot['_total']
        bucket_sum = sum(v for k, v in snapshot.items() if k != '_total')
        assert bucket_sum == total

    def test_main_thread_bucketed_under_main(self):
        """MainThread must land in the 'main' bucket."""
        snapshot = background_loops._snapshot_threads()
        assert snapshot.get('main', 0) >= 1

    def test_named_asyncio_thread_bucketed(self):
        """A thread named 'asyncio_test_X' must be counted in asyncio_pool.

        Counts the uniquely-named test thread via threading.enumerate() rather
        than diffing the aggregate asyncio_pool bucket against a baseline.  The
        baseline-diff approach was a flake vector: another asyncio_*-prefixed
        thread terminating between the two _snapshot_threads() calls could net
        the bucket delta to zero even though the test thread was correctly
        bucketed.  By proving exactly one live thread named
        'asyncio_test_snapshot_X' exists, the ``asyncio_pool >= 1`` assertion
        is itself non-flaky (no baseline diff) yet still exercises the bucketing
        logic directly.
        """
        barrier = threading.Barrier(2)
        stop_event = threading.Event()

        def worker():
            barrier.wait()
            stop_event.wait()

        t = threading.Thread(target=worker, name='asyncio_test_snapshot_X', daemon=True)
        t.start()
        barrier.wait()  # ensure the thread is alive before snapshotting
        try:
            snapshot = background_loops._snapshot_threads()
            named = [th for th in threading.enumerate() if th.name == 'asyncio_test_snapshot_X']
            assert len(named) == 1, (
                f"Expected exactly one live thread named 'asyncio_test_snapshot_X'; "
                f"found {len(named)}: {sorted(th.name for th in threading.enumerate())}"
            )
            assert snapshot.get('asyncio_pool', 0) >= 1, (
                f"Expected asyncio_pool >= 1; snapshot={snapshot}"
            )
        finally:
            stop_event.set()
            t.join(timeout=2)

    def test_threadpoolexecutor_thread_bucketed_as_executor(self):
        """A thread named 'ThreadPoolExecutor-0_0' must land in executor, not asyncio_pool."""
        barrier = threading.Barrier(2)
        stop_event = threading.Event()

        def worker():
            barrier.wait()
            stop_event.wait()

        baseline = background_loops._snapshot_threads()
        t = threading.Thread(target=worker, name='ThreadPoolExecutor-0_0', daemon=True)
        t.start()
        barrier.wait()
        try:
            snapshot = background_loops._snapshot_threads()
            # executor bucket must grow by at least 1
            assert snapshot.get('executor', 0) >= baseline.get('executor', 0) + 1, (
                f"Expected executor to grow; baseline={baseline}, snapshot={snapshot}"
            )
            # asyncio_pool must not have grown from this thread
            assert snapshot.get('asyncio_pool', 0) == baseline.get('asyncio_pool', 0), (
                f"ThreadPoolExecutor thread must not count in asyncio_pool; "
                f"baseline={baseline}, snapshot={snapshot}"
            )
        finally:
            stop_event.set()
            t.join(timeout=2)


class TestThreadMonitorIteration:
    """_thread_monitor_iteration(prev, threshold) -> int decides log level."""

    def test_no_change_below_threshold_no_log(self, monkeypatch, caplog):
        """count==prev and count<=threshold → no log records emitted."""
        monkeypatch.setattr(threading, 'active_count', lambda: 10)
        with caplog.at_level(logging.DEBUG, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=10, threshold=60)
        assert result == 10
        monitor_records = [r for r in caplog.records if 'thread_monitor' in r.getMessage()]
        assert len(monitor_records) == 0

    def test_change_below_threshold_emits_info(self, monkeypatch, caplog):
        """count!=prev and count<=threshold → exactly one INFO record."""
        monkeypatch.setattr(threading, 'active_count', lambda: 15)
        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=10, threshold=60)
        assert result == 15
        monitor_records = [r for r in caplog.records if 'thread_monitor' in r.getMessage()]
        assert len(monitor_records) == 1
        assert monitor_records[0].levelno == logging.INFO
        assert 'threads=15' in monitor_records[0].getMessage()
        assert 'delta=+5' in monitor_records[0].getMessage()

    def test_above_threshold_emits_warning_with_snapshot(self, monkeypatch, caplog):
        """count>threshold (delta=0) → WARNING with snapshot breakdown.

        Both threading.active_count and _snapshot_threads are patched so that
        the WARNING line (threads=N) and the breakdown line (_total=N) derive
        from the same controlled value — confirming the "snapshot first" logic
        keeps them consistent.
        """
        fake_snapshot = {
            '_total': 70, 'main': 1, 'asyncio_pool': 62, 'executor': 3,
            'aiosqlite': 3, 'timer': 0, 'other': 1,
        }
        monkeypatch.setattr(threading, 'active_count', lambda: 70)
        monkeypatch.setattr(background_loops, '_snapshot_threads', lambda: fake_snapshot)
        with caplog.at_level(logging.WARNING, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=70, threshold=60)
        assert result == 70
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and 'thread_monitor' in r.getMessage()
        ]
        assert len(warning_records) >= 1
        # The primary WARNING must contain the count
        assert any('threads=70' in r.getMessage() for r in warning_records)
        # A snapshot breakdown record must be emitted (contains _total=)
        all_records = [r for r in caplog.records if 'thread_monitor' in r.getMessage()]
        assert any('_total=' in r.getMessage() for r in all_records), (
            f"Expected snapshot breakdown in records: {[r.getMessage() for r in all_records]}"
        )

    def test_transient_spike_emits_info_with_marker(self, monkeypatch, caplog):
        """active_count>threshold but snapshot._total settles ≤ threshold, delta==0 → INFO with transient=true."""
        fake_snapshot = {
            '_total': 55, 'main': 1, 'asyncio_pool': 50, 'executor': 2,
            'aiosqlite': 2, 'timer': 0, 'other': 0,
        }
        monkeypatch.setattr(threading, 'active_count', lambda: 70)
        monkeypatch.setattr(background_loops, '_snapshot_threads', lambda: fake_snapshot)
        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=55, threshold=60)
        assert result == 55
        monitor_records = [r for r in caplog.records if 'thread_monitor' in r.getMessage()]
        transient_records = [r for r in monitor_records if 'transient=true' in r.getMessage()]
        assert len(transient_records) == 1, (
            f"Expected exactly one transient=true record; got {[r.getMessage() for r in monitor_records]}"
        )
        assert transient_records[0].levelno == logging.INFO
        assert 'threads=55' in transient_records[0].getMessage()
        # No breakdown line — the spike already passed
        assert not any('_total=' in r.getMessage() for r in monitor_records), (
            f"Unexpected breakdown in transient spike: {[r.getMessage() for r in monitor_records]}"
        )

    def test_transient_spike_nonzero_delta_emits_plain_info(self, monkeypatch, caplog):
        """active_count>threshold but snapshot._total settles ≤ threshold, delta != 0 → plain INFO (no transient marker, no breakdown).

        Pins the sibling branch documented in main.py:875-878: when the spike
        resolves (snapshot._total ≤ threshold) but the count changed relative to
        *prev* (delta != 0), the first ``if delta != 0 or count > threshold``
        branch is taken, emitting an ordinary INFO line.  The ``elif`` transient
        branch (``transient=true`` marker) is only reached when delta == 0 — as
        tested by ``test_transient_spike_emits_info_with_marker``.

        This is a characterisation/coverage test: the production code already
        implements and documents this branch correctly; the test pins it so
        future changes cannot silently break the observable output.
        """
        fake_snapshot = {
            '_total': 55, 'main': 1, 'asyncio_pool': 50, 'executor': 2,
            'aiosqlite': 2, 'timer': 0, 'other': 0,
        }
        monkeypatch.setattr(threading, 'active_count', lambda: 70)
        monkeypatch.setattr(background_loops, '_snapshot_threads', lambda: fake_snapshot)
        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=50, threshold=60)
        assert result == 55
        monitor_records = [r for r in caplog.records if 'thread_monitor' in r.getMessage()]
        assert len(monitor_records) == 1, (
            f"Expected exactly one thread_monitor record; "
            f"got {[r.getMessage() for r in monitor_records]}"
        )
        assert monitor_records[0].levelno == logging.INFO
        assert 'threads=55 delta=+5' in monitor_records[0].getMessage()
        assert 'transient=true' not in monitor_records[0].getMessage()
        assert not any('_total=' in r.getMessage() for r in monitor_records), (
            f"Unexpected breakdown in plain-INFO branch: {[r.getMessage() for r in monitor_records]}"
        )

    def test_above_threshold_and_delta_uses_warning_not_info(self, monkeypatch, caplog):
        """count>threshold AND delta!=0 → WARNING (not INFO)."""
        fake_snapshot = {
            '_total': 80, 'main': 1, 'asyncio_pool': 72, 'executor': 3,
            'aiosqlite': 3, 'timer': 0, 'other': 1,
        }
        monkeypatch.setattr(threading, 'active_count', lambda: 80)
        monkeypatch.setattr(background_loops, '_snapshot_threads', lambda: fake_snapshot)
        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            result = background_loops._thread_monitor_iteration(prev=70, threshold=60)
        assert result == 80
        primary_records = [
            r for r in caplog.records
            if 'thread_monitor' in r.getMessage() and 'threads=80' in r.getMessage()
        ]
        assert len(primary_records) >= 1
        assert primary_records[0].levelno == logging.WARNING


class TestThreadMonitorLoop:
    """thread_monitor_loop(threshold, interval) runs the iteration forever."""

    @pytest.mark.asyncio
    async def test_feeds_each_iteration_result_into_the_next(self, monkeypatch, caplog):
        """The loop starts from prev=0 and carries each returned count forward."""
        counts = iter([5, 5])
        monkeypatch.setattr(threading, 'active_count', lambda: next(counts, 9))

        def monitor_messages() -> list[str]:
            return [
                r.getMessage() for r in caplog.records
                if 'thread_monitor:' in r.getMessage()
            ]

        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            task = asyncio.create_task(background_loops.thread_monitor_loop(60, interval=0.0))
            try:
                await poll_until(lambda: len(monitor_messages()) >= 2)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        first, second = monitor_messages()[:2]
        assert 'threads=5 delta=+5' in first
        assert 'threads=9 delta=+4' in second

    @pytest.mark.asyncio
    async def test_a_raising_sample_does_not_kill_the_monitor(self, monkeypatch, caplog):
        """A failed sample is logged, keeps the previous count, and the loop goes on."""
        def samples():
            yield 5
            yield RuntimeError('active_count exploded')
            while True:
                yield 9

        source = samples()

        def active_count() -> int:
            value = next(source)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(threading, 'active_count', active_count)

        def monitor_records() -> list[logging.LogRecord]:
            return [r for r in caplog.records if 'thread_monitor:' in r.getMessage()]

        with caplog.at_level(logging.INFO, logger='fused_memory.server.background_loops'):
            task = asyncio.create_task(background_loops.thread_monitor_loop(60, interval=0.0))
            try:
                await poll_until(lambda: len(monitor_records()) >= 3)
                assert not task.done(), 'thread monitor died on a raising sample'
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        first, failure, recovered = monitor_records()[:3]
        assert 'threads=5 delta=+5' in first.getMessage()
        assert failure.levelno == logging.ERROR
        assert failure.exc_info is not None
        assert 'threads=9 delta=+4' in recovered.getMessage()
