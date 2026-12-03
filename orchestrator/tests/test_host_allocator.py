"""Tests for HostAllocator + HostLease (β: per-host slots, prefer-local-when-free, cancel-aware release).

Steps covered in this file:
  step-1  RED  — construction + introspection
  step-3  RED  — prefer-local, remote overflow, ≤1/host, release
  step-5  RED  — quarantine_and_release
  step-7  RED  — cancel_and_release happy path
  step-9  RED  — cancel_and_release cancel-FAIL + PARK + probe
  1795/step-1  RED  — clear_quarantine + quarantined_remote_runners
  2369/step-1  RED  — cancel_and_release idempotency (double-release, null-lease)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest

# ---------------------------------------------------------------------------
# Fake runners (no real I/O, no real subprocess)
# ---------------------------------------------------------------------------


class _FakeRemoteRunner:
    """Minimal RemoteRunner-like for HostAllocator tests — no real I/O."""

    is_local: bool = False

    def __init__(self, name: str) -> None:
        self.name = name


class _FakeLocalRunner:
    """Minimal LocalRunner-like returned by the fake local_factory."""

    is_local: bool = True
    name: str = 'local'


# ---------------------------------------------------------------------------
# step-1 RED: HostLease + HostAllocator construction & introspection
# ---------------------------------------------------------------------------


class TestHostAllocatorConstructionSync:
    """HostAllocator construction and sync introspection."""

    def _make_allocator(self, *, quarantine=None):
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = quarantine if quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def test_host_names_includes_local_then_remotes(self):
        """host_names == ['local', 'remoteA', 'remoteB'] (local first)."""
        alloc = self._make_allocator()
        assert alloc.host_names == ['local', 'remoteA', 'remoteB']

    def test_free_host_count_is_three_after_construction(self):
        """All three slots are free at construction → free_host_count() == 3."""
        alloc = self._make_allocator()
        assert alloc.free_host_count() == 3

    def test_is_busy_false_for_all_hosts(self):
        """is_busy(name) returns False for all hosts at construction."""
        alloc = self._make_allocator()
        for name in ['local', 'remoteA', 'remoteB']:
            assert alloc.is_busy(name) is False

    def test_host_lease_is_frozen_dataclass(self):
        """HostLease is a frozen dataclass — mutation raises FrozenInstanceError."""
        import dataclasses

        from orchestrator.verify_runner import HostLease

        lease = HostLease(name='local', runner=_FakeLocalRunner(), is_local=True)
        with pytest.raises(dataclasses.FrozenInstanceError):
            lease.name = 'other'  # type: ignore[misc]

    def test_host_names_empty_remotes(self):
        """HostAllocator with no remotes: host_names == ['local']."""
        from orchestrator.verify_runner import HostAllocator
        alloc = HostAllocator([], quarantine=set())
        assert alloc.host_names == ['local']
        assert alloc.free_host_count() == 1


@pytest.mark.asyncio
class TestHostAllocatorConstructionAsync:
    """HostAllocator async acquire at construction time."""

    def _make_allocator(self, *, quarantine=None):
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = quarantine if quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_acquire_when_all_free_returns_local_lease(self):
        """acquire(local_factory) with all slots free returns a local HostLease."""
        from orchestrator.verify_runner import HostLease
        alloc = self._make_allocator()
        lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert lease is not None
        assert isinstance(lease, HostLease)
        assert lease.is_local is True
        assert lease.name == 'local'

    async def test_acquired_local_lease_runner_from_factory(self):
        """The lease.runner is the object returned by local_factory."""
        sentinel = _FakeLocalRunner()

        def factory():
            return sentinel

        alloc = self._make_allocator()
        lease = await alloc.acquire(factory, policy='prefer_local')
        assert lease is not None
        assert lease.runner is sentinel

    async def test_local_busy_after_acquire(self):
        """After acquire, the local slot is marked busy."""
        alloc = self._make_allocator()
        await alloc.acquire(self._local_factory, policy='prefer_local')
        assert alloc.is_busy('local') is True
        assert alloc.free_host_count() == 2


# ---------------------------------------------------------------------------
# step-3 RED: prefer-local + remote overflow + ≤1/host + release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorAcquireRelease:
    """Slot state machine: prefer-local → remote overflow → ≤1/host → release."""

    def _make_allocator(self):
        from orchestrator.verify_runner import HostAllocator
        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        return HostAllocator([remote_a, remote_b], quarantine=set())

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_second_acquire_returns_remote_when_local_busy(self):
        """With local busy, acquire() returns the first remote lease."""
        from orchestrator.verify_runner import HostLease
        alloc = self._make_allocator()
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None and local_lease.is_local

        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert remote_lease is not None
        assert isinstance(remote_lease, HostLease)
        assert remote_lease.is_local is False
        assert remote_lease.name == 'remoteA'

    async def test_third_acquire_returns_second_remote(self):
        """local busy + remoteA busy → third acquire returns remoteB."""
        alloc = self._make_allocator()
        await alloc.acquire(self._local_factory, policy='prefer_local')           # local
        await alloc.acquire(self._local_factory, policy='prefer_local')           # remoteA
        third = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert third is not None
        assert third.name == 'remoteB'

    async def test_fourth_acquire_returns_none_all_busy(self):
        """All slots busy → acquire returns None (≤1 in-flight per host)."""
        alloc = self._make_allocator()
        await alloc.acquire(self._local_factory, policy='prefer_local')           # local
        await alloc.acquire(self._local_factory, policy='prefer_local')           # remoteA
        await alloc.acquire(self._local_factory, policy='prefer_local')           # remoteB
        fourth = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert fourth is None

    async def test_free_host_count_tracks_busy_slots(self):
        """free_host_count decrements as slots are acquired."""
        alloc = self._make_allocator()
        assert alloc.free_host_count() == 3
        l1 = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert l1 is not None
        assert alloc.free_host_count() == 2
        await alloc.acquire(self._local_factory, policy='prefer_local')
        assert alloc.free_host_count() == 1
        await alloc.acquire(self._local_factory, policy='prefer_local')
        assert alloc.free_host_count() == 0

        # release local → local slot freed → prefer-local again
        await alloc.release(l1)
        assert alloc.free_host_count() == 1

    async def test_release_local_then_acquire_returns_local(self):
        """After releasing the local slot, the next acquire again returns local."""
        alloc = self._make_allocator()
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None
        await alloc.acquire(self._local_factory, policy='prefer_local')
        await alloc.release(local_lease)

        # Local slot freed — next acquire should prefer local
        new_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert new_lease is not None
        assert new_lease.is_local is True
        assert new_lease.name == 'local'

    async def test_release_is_idempotent(self):
        """Double-release is a no-op — no error, slot stays FREE."""
        alloc = self._make_allocator()
        lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert lease is not None
        await alloc.release(lease)
        await alloc.release(lease)  # idempotent
        assert alloc.free_host_count() == 3


# ---------------------------------------------------------------------------
# step-5 RED: quarantine_and_release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorQuarantine:
    """quarantine_and_release adds the host to the shared set + frees the slot."""

    def _make_allocator(self, *, shared_quarantine=None):
        from orchestrator.verify_runner import HostAllocator
        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = shared_quarantine if shared_quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_quarantine_adds_to_shared_set(self):
        """quarantine_and_release(remoteA_lease) adds 'remoteA' to the shared quarantine set."""
        shared_q: set[str] = set()
        alloc = self._make_allocator(shared_quarantine=shared_q)
        # Acquire local first so we can get remoteA
        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert remote_lease is not None and remote_lease.name == 'remoteA'

        await alloc.quarantine_and_release(remote_lease)
        assert 'remoteA' in shared_q

    async def test_quarantine_frees_the_slot(self):
        """After quarantine_and_release the remote slot is freed, but a
        quarantined slot is not acquirable, so free_host_count() does not rise.
        """
        alloc = self._make_allocator()
        await alloc.acquire(self._local_factory, policy='prefer_local')           # local
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None
        before = alloc.free_host_count()
        await alloc.quarantine_and_release(remote_lease)
        assert alloc.is_busy('remoteA') is False
        assert alloc.free_host_count() == before

    async def test_quarantined_host_not_acquired(self):
        """A quarantined remote is skipped by acquire_remote()."""
        shared_q: set[str] = set()
        alloc = self._make_allocator(shared_quarantine=shared_q)
        await alloc.acquire(self._local_factory, policy='prefer_local')           # local
        remote_a_lease = await alloc.acquire(self._local_factory, policy='prefer_local')  # remoteA
        assert remote_a_lease is not None
        await alloc.quarantine_and_release(remote_a_lease)  # quarantine remoteA

        # Next acquire (local still busy) should return remoteB, not remoteA
        next_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert next_lease is not None
        assert next_lease.name == 'remoteB'

    async def test_all_remotes_quarantined_local_busy_returns_none(self):
        """With all remotes quarantined and local busy, acquire returns None."""
        shared_q: set[str] = {'remoteA', 'remoteB'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        await alloc.acquire(self._local_factory, policy='prefer_local')           # local BUSY
        result = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert result is None

    async def test_quarantine_local_lease_does_not_add_to_set(self):
        """quarantine_and_release on a LOCAL lease only frees the slot — 'local' NOT added to set."""
        shared_q: set[str] = set()
        alloc = self._make_allocator(shared_quarantine=shared_q)
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None
        await alloc.quarantine_and_release(local_lease)

        assert 'local' not in shared_q
        assert alloc.free_host_count() == 3   # all slots freed

    async def test_preseeded_quarantine_name_not_acquirable(self):
        """A name pre-seeded in the shared quarantine set cannot be acquired."""
        shared_q: set[str] = {'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        # local slot is free; remoteA quarantined; remoteB free
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None and local_lease.is_local

        # With local busy, remoteA quarantined → next should be remoteB
        next_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert next_lease is not None
        assert next_lease.name == 'remoteB'


# ---------------------------------------------------------------------------
# step-7 RED: cancel_and_release happy path
# ---------------------------------------------------------------------------


class _FakeRemoteRunnerCancellable(_FakeRemoteRunner):
    """Fake remote with async cancel_verify() + probe_clean() support."""

    def __init__(self, name: str, *, cancel_rc: int = 0, probe_sequence=None) -> None:
        super().__init__(name)
        self._cancel_rc = cancel_rc
        self._probe_sequence = list(probe_sequence) if probe_sequence else []
        self._probe_index = 0
        self.cancel_verify_called = 0
        self.probe_clean_called = 0

    async def cancel_verify(self) -> int:
        self.cancel_verify_called += 1
        return self._cancel_rc

    async def probe_clean(self) -> bool:
        self.probe_clean_called += 1
        if self._probe_index < len(self._probe_sequence):
            result = self._probe_sequence[self._probe_index]
            self._probe_index += 1
            return result
        return True   # default: clean


@pytest.mark.asyncio
class TestHostAllocatorCancelRelease:
    """cancel_and_release: happy path — cancel confirms, slot freed, host stays eligible."""

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_cancel_success_frees_slot(self):
        """cancel_verify() returns 0 → slot freed, returns True."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=0)
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')     # local busy
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None

        result = await alloc.cancel_and_release(remote_lease)
        assert result is True
        # Slot freed — remoteA acquirable again
        assert alloc.is_busy('remoteA') is False

    async def test_cancel_success_host_stays_eligible(self):
        """After cancel+release, the remote host is still acquirable (not quarantined)."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=0)
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')    # local
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None
        await alloc.cancel_and_release(remote_lease)

        # Still local-busy; remoteA should be acquirable
        new_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert new_lease is not None
        assert new_lease.name == 'remoteA'

    async def test_cancel_local_lease_frees_slot(self):
        """cancel_and_release on a LOCAL lease frees the slot without calling ssh."""
        from orchestrator.verify_runner import HostAllocator

        # No cancel_verify on this runner — if called, AttributeError would surface
        alloc = HostAllocator([], quarantine=set())
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None and local_lease.is_local

        result = await alloc.cancel_and_release(local_lease)
        assert result is True
        assert alloc.is_busy('local') is False


# ---------------------------------------------------------------------------
# step-9 RED: cancel_and_release cancel-FAIL → PARK → probe until clean
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorCancelFail:
    """cancel_and_release cancel-FAIL path: PARK slot, poll pgrep probe, un-park when clean."""

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_cancel_fail_returns_false(self):
        """cancel_verify() returns 1 → cancel_and_release returns False."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=1, probe_sequence=[True])
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert remote_lease is not None

        async def noop_sleep(_: float) -> None:
            pass

        result = await alloc.cancel_and_release(remote_lease, sleep=noop_sleep)
        assert result is False

    async def test_cancel_fail_slot_parked_during_probe(self):
        """While parked (probe not yet clean), the slot is non-acquirable."""
        from orchestrator.verify_runner import HostAllocator

        # probe_sequence=[False, True]: first poll not clean, second clean
        probe_calls: list[bool] = []

        class _ProbeTracker(_FakeRemoteRunnerCancellable):
            async def probe_clean(self) -> bool:
                call_count = len(probe_calls)
                result = [False, True][min(call_count, 1)]
                probe_calls.append(result)
                return result

        remote_a = _ProbeTracker('remoteA', cancel_rc=1)
        remote_b = _FakeRemoteRunner('remoteB')
        alloc = HostAllocator([remote_a, remote_b], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')  # remoteA
        assert remote_lease is not None

        # We'll run cancel_and_release in a task so we can probe mid-flight
        # Use a sleep that lets us observe the parked state
        acquired_while_parked: list[str | None] = []

        async def checking_sleep(secs: float) -> None:
            # After first probe(False), the slot should be PARKED (not acquirable)
            lease = await alloc.acquire(self._local_factory, policy='prefer_local')
            if lease is None:
                acquired_while_parked.append(None)
            else:
                acquired_while_parked.append(lease.name)
                await alloc.release(lease)

        result = await alloc.cancel_and_release(remote_lease, sleep=checking_sleep)
        assert result is False
        # While parked, remoteA was not acquirable → should have gotten remoteB or None
        assert all(n != 'remoteA' for n in acquired_while_parked)

    async def test_cancel_fail_slot_freed_after_probe_clean(self):
        """After probe returns True, the slot is un-parked and freed (acquirable again)."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=1, probe_sequence=[False, True])
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert remote_lease is not None

        async def noop_sleep(_: float) -> None:
            pass

        await alloc.cancel_and_release(remote_lease, sleep=noop_sleep)

        # After probe_clean returns True: un-parked + freed
        assert alloc.is_busy('remoteA') is False
        # And it should be acquirable
        new_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert new_lease is not None
        assert new_lease.name == 'remoteA'

    async def test_cancel_fail_bounded_max_attempts_stays_parked(self):
        """probe_clean always False with bounded max_attempts → slot stays PARKED."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=1, probe_sequence=[False] * 20)
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert remote_lease is not None

        async def noop_sleep(_: float) -> None:
            pass

        result = await alloc.cancel_and_release(remote_lease, sleep=noop_sleep, max_attempts=2)
        assert result is False
        # Slot still held (PARKED) — not freed
        assert alloc.is_busy('remoteA') is True


# ---------------------------------------------------------------------------
# 1795/step-1 RED: clear_quarantine + quarantined_remote_runners
# ---------------------------------------------------------------------------


class TestHostAllocatorClearQuarantine:
    """HostAllocator.clear_quarantine and quarantined_remote_runners sync tests (task 1795)."""

    def _make_allocator(self, *, shared_quarantine=None):
        from orchestrator.verify_runner import HostAllocator
        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = shared_quarantine if shared_quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    # --- clear_quarantine ---

    def test_clear_quarantine_removes_name_from_shared_set(self):
        """clear_quarantine(name) discards the name from the shared quarantine set."""
        shared_q: set[str] = {'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        alloc.clear_quarantine('remoteA')
        assert 'remoteA' not in shared_q

    def test_clear_quarantine_is_idempotent_absent_name(self):
        """clear_quarantine on a name not in quarantine is a no-op (no error)."""
        shared_q: set[str] = set()
        alloc = self._make_allocator(shared_quarantine=shared_q)
        # Should not raise
        alloc.clear_quarantine('remoteA')
        alloc.clear_quarantine('remoteA')  # second call — still no error
        assert shared_q == set()

    def test_clear_quarantine_is_idempotent_after_clearing(self):
        """clear_quarantine twice on the same name is safe."""
        shared_q: set[str] = {'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        alloc.clear_quarantine('remoteA')
        alloc.clear_quarantine('remoteA')  # second call — idempotent
        assert 'remoteA' not in shared_q

    # --- quarantined_remote_runners ---

    def test_quarantined_remote_runners_empty_when_none_quarantined(self):
        """quarantined_remote_runners() returns [] when nothing is quarantined."""
        alloc = self._make_allocator()
        result = alloc.quarantined_remote_runners()
        assert result == []

    def test_quarantined_remote_runners_returns_quarantined_remotes(self):
        """quarantined_remote_runners() returns (name, runner) for each quarantined remote."""
        shared_q: set[str] = {'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        result = alloc.quarantined_remote_runners()
        assert len(result) == 1
        name, runner = result[0]
        assert name == 'remoteA'
        assert runner.name == 'remoteA'  # the actual runner object

    def test_quarantined_remote_runners_excludes_non_quarantined(self):
        """quarantined_remote_runners() does not include non-quarantined remotes."""
        shared_q: set[str] = {'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        result = alloc.quarantined_remote_runners()
        names = [n for n, _ in result]
        assert 'remoteB' not in names

    def test_quarantined_remote_runners_excludes_local(self):
        """quarantined_remote_runners() never includes the local host even if named in the set."""
        # The local host is not in _remote_runners so it should never appear
        shared_q: set[str] = {'local', 'remoteA'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        result = alloc.quarantined_remote_runners()
        names = [n for n, _ in result]
        assert 'local' not in names
        assert 'remoteA' in names

    def test_quarantined_remote_runners_returns_all_quarantined_when_multiple(self):
        """All quarantined remotes appear in the result when multiple are quarantined."""
        shared_q: set[str] = {'remoteA', 'remoteB'}
        alloc = self._make_allocator(shared_quarantine=shared_q)
        result = alloc.quarantined_remote_runners()
        names = sorted(n for n, _ in result)
        assert names == ['remoteA', 'remoteB']


@pytest.mark.asyncio
class TestHostAllocatorClearQuarantineAsync:
    """HostAllocator.clear_quarantine async tests (task 1795)."""

    def _make_allocator(self, *, shared_quarantine=None):
        from orchestrator.verify_runner import HostAllocator
        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = shared_quarantine if shared_quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_clear_quarantine_re_enables_host_for_acquire_remote(self):
        """After quarantine_and_release then clear_quarantine, acquire_remote returns the host."""
        shared_q: set[str] = set()
        alloc = self._make_allocator(shared_quarantine=shared_q)
        # Fill local so overflow goes to remote
        await alloc.acquire(self._local_factory, policy='prefer_local')       # local busy
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None and remote_lease.name == 'remoteA'

        await alloc.quarantine_and_release(remote_lease)
        assert 'remoteA' in shared_q
        # remoteA is quarantined — slot is FREE but blocked
        assert alloc.is_busy('remoteA') is False

        alloc.clear_quarantine('remoteA')
        assert 'remoteA' not in shared_q

        # acquire_remote should now return remoteA (its slot is FREE + not quarantined)
        re_acquired = alloc.acquire_remote()
        assert re_acquired is not None
        assert re_acquired.name == 'remoteA'


# ---------------------------------------------------------------------------
# 2369/step-1 RED: cancel_and_release idempotency — already-released (FREE) slot guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorCancelReleaseIdempotent:
    """cancel_and_release must be idempotent: a repeat call on an already-FREE slot
    is a no-op that does NOT re-issue the remote cancel RPC (task 2369).
    """

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_double_release_does_not_reissue_cancel_rpc(self):
        """A second cancel_and_release on an already-released remote lease must not
        re-issue cancel_verify() — the slot is already FREE, so there is nothing to cancel.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=0)
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')                  # local busy (force overflow)
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None

        first = await alloc.cancel_and_release(remote_lease)
        assert first is True
        assert remote_a.cancel_verify_called == 1
        assert alloc.is_busy('remoteA') is False

        # Second call on the same (now-stale) lease — slot is already FREE.
        second = await alloc.cancel_and_release(remote_lease)
        assert second is True
        assert remote_a.cancel_verify_called == 1   # RPC NOT re-issued
        assert alloc.is_busy('remoteA') is False

    async def test_double_release_nonzero_recancel_does_not_park(self):
        """Even if a re-issued cancel would fail (rc != 0), the already-FREE guard
        must prevent the re-issue entirely so a healthy, released slot is never PARKed.
        """
        from orchestrator.verify_runner import HostAllocator

        class _FirstCancelCleanThenFailing(_FakeRemoteRunnerCancellable):
            """cancel_verify() returns 0 on the first call, 1 on every call thereafter."""

            async def cancel_verify(self) -> int:
                self.cancel_verify_called += 1
                return 0 if self.cancel_verify_called == 1 else 1

        remote_a = _FirstCancelCleanThenFailing('remoteA', probe_sequence=[False] * 20)
        alloc = HostAllocator([remote_a], quarantine=set())

        await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_lease = await alloc.acquire(self._local_factory, policy='prefer_local')   # remoteA
        assert remote_lease is not None

        async def noop_sleep(_: float) -> None:
            pass

        first = await alloc.cancel_and_release(remote_lease, sleep=noop_sleep)
        assert first is True
        assert alloc.is_busy('remoteA') is False

        # A real re-issue here would return rc=1 and PARK the slot. The guard must
        # short-circuit before the RPC, so the slot stays FREE and probe_clean is
        # never invoked.
        second = await alloc.cancel_and_release(remote_lease, sleep=noop_sleep)
        assert second is True
        assert alloc.is_busy('remoteA') is False
        assert remote_a.probe_clean_called == 0

    async def test_cancel_and_release_none_lease_is_noop(self):
        """cancel_and_release(None) is a defensive no-op: returns True, raises
        nothing, and never touches the RPC path.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=0)
        alloc = HostAllocator([remote_a], quarantine=set())

        result = await alloc.cancel_and_release(None)
        assert result is True
        assert remote_a.cancel_verify_called == 0

    async def test_double_release_local_lease_is_noop(self):
        """A second cancel_and_release on an already-released LOCAL lease is
        also a no-op: the FREE-slot guard sits above the is_local branch, so
        a repeat call on a FREE local slot returns True without raising.
        """
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([], quarantine=set())
        local_lease = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local_lease is not None and local_lease.is_local

        first = await alloc.cancel_and_release(local_lease)
        assert first is True
        assert alloc.is_busy('local') is False

        # Second call on the same (now-stale) local lease — slot already FREE.
        second = await alloc.cancel_and_release(local_lease)
        assert second is True
        assert alloc.is_busy('local') is False


# ---------------------------------------------------------------------------
# 3275/step-1 RED: host_states() + is_quarantined() read-only state accessors
# ---------------------------------------------------------------------------


_STATE_KEYS = {'name', 'is_local', 'slot_state', 'quarantined'}


@pytest.mark.asyncio
class TestHostAllocatorStateAccessors:
    """host_states() / is_quarantined(): the sanctioned read path for snapshot().

    Task 3275: SpeculativeMergeWorker.snapshot() must be able to report per-host
    slot state and quarantine membership WITHOUT reaching into the allocator's
    private ``_slots`` / ``_quarantine``.  Both accessors are pure reads.

    RED until 3275/step-2 adds the two methods (AttributeError before that).
    """

    def _make_allocator(self, *, quarantine=None):
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = quarantine if quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    def _by_name(self, alloc) -> dict:
        return {h['name']: h for h in alloc.host_states()}

    # -- shape / order / schema ------------------------------------------------

    async def test_host_states_order_matches_host_names(self):
        """One dict per managed host, local first then remotes in declaration order."""
        alloc = self._make_allocator()
        states = alloc.host_states()
        assert [h['name'] for h in states] == ['local', 'remoteA', 'remoteB']
        # Same ordering contract as the pre-existing host_names property.
        assert [h['name'] for h in states] == alloc.host_names

    async def test_host_states_uniform_schema(self):
        """Every entry carries exactly {name, is_local, slot_state, quarantined}."""
        alloc = self._make_allocator()
        for entry in alloc.host_states():
            assert set(entry) == _STATE_KEYS, (
                f'Unexpected key set for {entry.get("name")!r}: {sorted(entry)}'
            )

    async def test_host_states_fresh_all_free_unquarantined(self):
        """Fresh allocator: every slot free, nothing quarantined."""
        alloc = self._make_allocator()
        for entry in alloc.host_states():
            assert entry['slot_state'] == 'free', entry
            assert entry['quarantined'] is False, entry

    async def test_host_states_is_local_only_for_local(self):
        """is_local is True for 'local' and False for every remote."""
        states = self._by_name(self._make_allocator())
        assert states['local']['is_local'] is True
        assert states['remoteA']['is_local'] is False
        assert states['remoteB']['is_local'] is False

    async def test_host_states_empty_remotes_single_local_entry(self):
        """An allocator with no remotes reports exactly one 'local' entry."""
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([], quarantine=set())
        states = alloc.host_states()
        assert len(states) == 1
        assert states[0]['name'] == 'local'
        assert states[0]['is_local'] is True
        assert states[0]['slot_state'] == 'free'

    # -- slot_state transitions ------------------------------------------------

    async def test_slot_state_busy_after_acquire_remote(self):
        """acquire_remote() flips that host's slot_state to 'busy' (others stay free)."""
        alloc = self._make_allocator()
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

        states = self._by_name(alloc)
        assert states['remoteA']['slot_state'] == 'busy'
        assert states['local']['slot_state'] == 'free'
        assert states['remoteB']['slot_state'] == 'free'

    async def test_slot_state_free_again_after_release(self):
        """release(lease) returns the slot to 'free'."""
        alloc = self._make_allocator()
        lease = alloc.acquire_remote()
        assert lease is not None
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'busy'

        await alloc.release(lease)
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'free'

    async def test_slot_state_busy_after_acquire_local(self):
        """acquire_local(factory) flips 'local' to 'busy'."""
        alloc = self._make_allocator()
        lease = alloc.acquire_local(lambda: _FakeLocalRunner())
        assert lease is not None and lease.is_local

        assert self._by_name(alloc)['local']['slot_state'] == 'busy'

    async def test_slot_state_parked_after_cancel_fail(self):
        """A cancel-FAIL that never probes clean leaves the slot 'parked'.

        Drives the same path as TestHostAllocatorCancelFail's bounded-attempts
        case: cancel_verify() returns 1 and probe_clean() never returns True,
        so with max_attempts=2 the slot stays PARKED (held, non-acquirable).
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable(
            'remoteA', cancel_rc=1, probe_sequence=[False] * 20,
        )
        alloc = HostAllocator([remote_a], quarantine=set())

        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

        async def noop_sleep(_: float) -> None:
            pass

        result = await alloc.cancel_and_release(lease, sleep=noop_sleep, max_attempts=2)
        assert result is False
        # Pre-existing introspection agrees the slot is still held...
        assert alloc.is_busy('remoteA') is True
        # ...and host_states() distinguishes PARKED from plain BUSY.
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'parked'

    async def test_slot_state_uses_lowercase_wire_vocabulary(self):
        """slot_state is the lowercase wire spelling, never the _SLOT_* constants."""
        alloc = self._make_allocator()
        alloc.acquire_remote()
        values = {h['slot_state'] for h in alloc.host_states()}
        assert values <= {'free', 'busy', 'parked'}, values
        # Explicitly NOT the internal uppercase constants.
        assert not any(v.isupper() for v in values), values

    # -- is_quarantined --------------------------------------------------------

    async def test_is_quarantined_false_on_fresh_allocator(self):
        """Nothing is quarantined at construction."""
        alloc = self._make_allocator()
        for name in ['local', 'remoteA', 'remoteB']:
            assert alloc.is_quarantined(name) is False

    async def test_is_quarantined_true_after_quarantine_and_release(self):
        """quarantine_and_release(remote_lease) flips is_quarantined + host_states."""
        alloc = self._make_allocator()
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

        await alloc.quarantine_and_release(lease)

        assert alloc.is_quarantined('remoteA') is True
        assert self._by_name(alloc)['remoteA']['quarantined'] is True
        # The slot itself was freed by the same call.
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'free'
        # Untouched hosts are unaffected.
        assert alloc.is_quarantined('remoteB') is False

    async def test_shared_quarantine_set_is_honoured_by_reference(self):
        """Mutating the CALLER's set flips both accessors — no allocator call needed.

        This is the DriftDetector / land-time-cross-check path: those writers add
        to the worker's ``_runner_quarantine`` directly, never through the
        allocator, so both read paths must see it.
        """
        q: set[str] = set()
        alloc = self._make_allocator(quarantine=q)
        assert alloc.is_quarantined('remoteB') is False

        q.add('remoteB')

        assert alloc.is_quarantined('remoteB') is True
        assert self._by_name(alloc)['remoteB']['quarantined'] is True
        assert self._by_name(alloc)['remoteA']['quarantined'] is False

    async def test_clear_quarantine_flips_back_to_false(self):
        """clear_quarantine(name) returns is_quarantined/host_states to False."""
        q: set[str] = {'remoteA'}
        alloc = self._make_allocator(quarantine=q)
        assert alloc.is_quarantined('remoteA') is True

        alloc.clear_quarantine('remoteA')

        assert alloc.is_quarantined('remoteA') is False
        assert self._by_name(alloc)['remoteA']['quarantined'] is False

    async def test_is_quarantined_unmanaged_name_returns_false(self):
        """An unmanaged host name returns False rather than raising."""
        alloc = self._make_allocator()
        assert alloc.is_quarantined('no-such-host') is False


# ---------------------------------------------------------------------------
# 3043/step-1 RED: is_parked() + remote_runner() strand-introspection accessors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorStrandAccessors:
    """is_parked() / remote_runner(): the primitives strand detection needs.

    Task 3043.  Two states the existing accessors structurally cannot answer:

    - A ``cancel_and_release`` against an unreachable host leaves the slot
      PARKED and non-acquirable, yet does NOT add the host to ``_quarantine``
      — so ``quarantined_remote_runners()`` never yields it and the auto-reprobe
      path cannot even consider it.  ``is_parked`` is the cheap per-host
      predicate the merge_queue strand check needs on the release hot path.
    - Reprobe candidacy becomes TRACKER-driven, so it must resolve a runner
      object for a host that is tracked but NOT quarantined —
      ``quarantined_remote_runners()`` structurally cannot supply that.

    RED until 3043/step-2 adds the two methods (AttributeError before that).
    """

    def _make_allocator(self, *, quarantine=None):
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        remote_b = _FakeRemoteRunner('remoteB')
        q = quarantine if quarantine is not None else set()
        return HostAllocator([remote_a, remote_b], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    def _by_name(self, alloc) -> dict:
        return {h['name']: h for h in alloc.host_states()}

    async def _make_parked_allocator(self):
        """Return (alloc, remote_a) with remoteA's slot left PARKED.

        Same construction as ``test_cancel_fail_bounded_max_attempts_stays_parked``
        (test_host_allocator.py:485): cancel_verify() returns rc != 0 and
        probe_clean() never returns True, so with bounded max_attempts the slot
        stays PARKED — held, non-acquirable, and NOT in the quarantine set.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable(
            'remoteA', cancel_rc=1, probe_sequence=[False] * 20,
        )
        remote_b = _FakeRemoteRunner('remoteB')
        alloc = HostAllocator([remote_a, remote_b], quarantine=set())

        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

        async def noop_sleep(_: float) -> None:
            pass

        result = await alloc.cancel_and_release(lease, sleep=noop_sleep, max_attempts=2)
        assert result is False
        return alloc, remote_a

    # -- is_parked -------------------------------------------------------------

    async def test_is_parked_true_for_cancel_fail_parked_slot(self):
        """A slot left PARKED by the bounded cancel-fail path reports is_parked True."""
        alloc, _remote_a = await self._make_parked_allocator()
        assert alloc.is_parked('remoteA') is True

    async def test_is_parked_false_for_free_slot(self):
        """A fresh FREE slot is not parked."""
        alloc = self._make_allocator()
        assert alloc.is_parked('remoteA') is False
        assert alloc.is_parked('remoteB') is False

    async def test_is_parked_false_for_busy_slot(self):
        """A BUSY slot (acquired, still verifying) is not parked."""
        alloc = self._make_allocator()
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'
        assert alloc.is_parked('remoteA') is False

    async def test_is_parked_false_for_local_host(self):
        """The local slot is never parked — local is the trust anchor."""
        alloc = self._make_allocator()
        assert alloc.is_parked('local') is False
        alloc.acquire_local(self._local_factory)
        assert alloc.is_parked('local') is False

    async def test_is_parked_unknown_name_returns_false_not_keyerror(self):
        """An unmanaged host name returns False rather than raising KeyError."""
        alloc = self._make_allocator()
        assert alloc.is_parked('no-such-host') is False

    async def test_is_parked_agrees_with_host_states_slot_state(self):
        """is_parked(n) can never drift from host_states()'s 'parked' wire spelling.

        Checked over BOTH fixtures — one with a PARKED slot and one with none —
        so the two readers of ``_slots`` are pinned to agree for every host.
        """
        parked_alloc, _ = await self._make_parked_allocator()
        plain_alloc = self._make_allocator()
        plain_alloc.acquire_remote()                       # remoteA busy
        plain_alloc.acquire_local(self._local_factory)     # local busy

        # Fixture preconditions, asserted ONCE against the fixture each applies
        # to — so the agreement loop below is the test's only real content.
        assert parked_alloc.is_parked('remoteA') is True
        assert 'parked' not in {
            h['slot_state'] for h in self._by_name(plain_alloc).values()
        }

        for alloc in (parked_alloc, plain_alloc):
            states = self._by_name(alloc)
            for name, entry in states.items():
                assert alloc.is_parked(name) is (entry['slot_state'] == 'parked'), (
                    f'{name}: is_parked={alloc.is_parked(name)} vs '
                    f'slot_state={entry["slot_state"]!r}'
                )

    async def test_parked_host_is_not_quarantined(self):
        """The strand shape: PARKED yet absent from the quarantine set.

        This is why ``quarantined_remote_runners()`` cannot see a stranded host
        and why ``is_parked`` is needed at all.
        """
        alloc, _ = await self._make_parked_allocator()
        assert alloc.is_parked('remoteA') is True
        assert alloc.is_quarantined('remoteA') is False
        assert alloc.quarantined_remote_runners() == []

    # -- remote_runner ---------------------------------------------------------

    async def test_remote_runner_returns_identical_object_when_free(self):
        """A declared, FREE, unquarantined remote resolves to the same runner object.

        This is the case ``quarantined_remote_runners()`` structurally cannot
        answer — and precisely what a tracker-driven reprobe needs.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        alloc = HostAllocator([remote_a], quarantine=set())
        assert alloc.is_quarantined('remoteA') is False
        assert alloc.remote_runner('remoteA') is remote_a

    async def test_remote_runner_returns_identical_object_when_busy(self):
        """Slot state does not affect resolution — BUSY still resolves."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        alloc = HostAllocator([remote_a], quarantine=set())
        lease = alloc.acquire_remote()
        assert lease is not None
        assert alloc.remote_runner('remoteA') is remote_a

    async def test_remote_runner_returns_identical_object_when_parked(self):
        """A PARKED (stranded) host still resolves to its runner — the recovery handle."""
        alloc, remote_a = await self._make_parked_allocator()
        assert alloc.is_parked('remoteA') is True
        assert alloc.remote_runner('remoteA') is remote_a

    async def test_remote_runner_returns_identical_object_when_quarantined(self):
        """Quarantine membership does not affect resolution either."""
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunner('remoteA')
        alloc = HostAllocator([remote_a], quarantine={'remoteA'})
        assert alloc.is_quarantined('remoteA') is True
        assert alloc.remote_runner('remoteA') is remote_a

    async def test_remote_runner_returns_none_for_local(self):
        """Local is not a remote — _remote_runners holds only remotes."""
        alloc = self._make_allocator()
        assert alloc.remote_runner('local') is None

    async def test_remote_runner_returns_none_for_unknown_name(self):
        """An unmanaged host name returns None rather than raising."""
        alloc = self._make_allocator()
        assert alloc.remote_runner('no-such-host') is None

    # -- local_name (task 3043 amend) -----------------------------------------

    async def test_local_name_defaults_to_local(self):
        """The O(1) read that replaces scanning host_states() for is_local."""
        alloc = self._make_allocator()
        assert alloc.local_name == 'local'

    async def test_local_name_honours_a_custom_local_name(self):
        """Not hard-coded: it reports whatever the allocator was built with."""
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator(
            [_FakeRemoteRunner('remoteA')], quarantine=set(), local_name='anchor-01',
        )
        assert alloc.local_name == 'anchor-01'

    async def test_local_name_agrees_with_host_states_is_local(self):
        """local_name can never drift from host_states()'s is_local flag.

        The two readers of ``_local_name`` are pinned to agree, over a custom
        name so a hard-coded ``'local'`` on either side would be caught.
        """
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator(
            [_FakeRemoteRunner('remoteA')], quarantine=set(), local_name='anchor-01',
        )
        flagged = [h['name'] for h in alloc.host_states() if h['is_local']]
        assert flagged == [alloc.local_name]

    async def test_local_name_is_read_only(self):
        """A property, not a settable attribute — callers cannot retarget the anchor."""
        alloc = self._make_allocator()
        with pytest.raises(AttributeError):
            alloc.local_name = 'somewhere-else'  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 3043/step-3 RED: readmit() — the full re-engagement primitive
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorReadmit:
    """readmit(name): clear quarantine AND un-PARK, so a recovered host is usable.

    Task 3043.  ``clear_quarantine`` only does ``_quarantine.discard(name)``, but
    ``acquire_remote`` additionally requires ``_SLOT_FREE`` — so the auto-reprobe
    recovery path can resolve the L1, pop the tracker and clear the quarantine
    while the slot stays PARKED, leaving a host that is unquarantined, untracked
    AND unusable: invisible to every recovery mechanism until a restart.

    RED until 3043/step-4 adds the method (AttributeError before that).
    """

    def _local_factory(self):
        return _FakeLocalRunner()

    def _by_name(self, alloc) -> dict:
        return {h['name']: h for h in alloc.host_states()}

    async def _make_parked_allocator(self, *, also_quarantine=False, extra_remote=False):
        """Return (alloc, quarantine_set) with remoteA's slot left PARKED.

        Same construction as ``TestHostAllocatorCancelFail`` /
        ``test_cancel_fail_bounded_max_attempts_stays_parked``: cancel rc != 0
        and probe_clean() never clean with bounded max_attempts.

        ``also_quarantine`` adds remoteA to the shared set AFTER parking — the
        host must be acquirable to reach the cancel path in the first place, so
        seeding the quarantine up front would make acquire_remote() refuse it.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable(
            'remoteA', cancel_rc=1, probe_sequence=[False] * 20,
        )
        remotes = [remote_a] + ([_FakeRemoteRunner('remoteB')] if extra_remote else [])
        q: set[str] = set()
        alloc = HostAllocator(remotes, quarantine=q)

        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

        async def noop_sleep(_: float) -> None:
            pass

        assert await alloc.cancel_and_release(lease, sleep=noop_sleep, max_attempts=2) is False
        assert alloc.is_parked('remoteA') is True
        if also_quarantine:
            q.add('remoteA')
        return alloc, q

    # -- (a) discards from the shared set --------------------------------------

    async def test_readmit_removes_name_from_shared_set(self):
        """readmit discards from the set passed BY REFERENCE at construction.

        Same assertion shape as test_clear_quarantine_removes_name_from_shared_set:
        the caller's own set must see the removal, since that is the worker's
        ``_runner_quarantine`` and is what makes re-engagement restart-free.
        """
        from orchestrator.verify_runner import HostAllocator

        shared_q: set[str] = {'remoteA'}
        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=shared_q)

        alloc.readmit('remoteA')

        assert 'remoteA' not in shared_q
        assert alloc.is_quarantined('remoteA') is False

    # -- (b) un-PARKs so the host is acquirable again ---------------------------

    async def test_readmit_unparks_slot_and_host_becomes_acquirable(self):
        """A PARKED slot is reset to FREE, so acquire_remote() hands the host out."""
        alloc, _q = await self._make_parked_allocator()

        alloc.readmit('remoteA')

        assert alloc.is_parked('remoteA') is False
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'free'
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

    async def test_readmit_clears_quarantine_and_unparks_together(self):
        """Both halves in one call — the state a recovered host actually needs."""
        alloc, shared_q = await self._make_parked_allocator(also_quarantine=True)
        assert alloc.is_parked('remoteA') is True
        assert alloc.is_quarantined('remoteA') is True

        alloc.readmit('remoteA')

        assert 'remoteA' not in shared_q
        assert alloc.is_parked('remoteA') is False
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

    # -- (c) never steals a live verify ----------------------------------------

    async def test_readmit_leaves_busy_slot_busy(self):
        """A BUSY slot is never stolen — only the quarantine is cleared."""
        from orchestrator.verify_runner import HostAllocator

        shared_q: set[str] = set()
        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=shared_q)
        lease = alloc.acquire_remote()          # remoteA BUSY (verify in flight)
        assert lease is not None and lease.name == 'remoteA'
        # A drift-detector-style writer adds to the shared set directly while
        # the verify is still running — BUSY + quarantined is a reachable state.
        shared_q.add('remoteA')

        alloc.readmit('remoteA')

        assert 'remoteA' not in shared_q
        assert self._by_name(alloc)['remoteA']['slot_state'] == 'busy'
        assert alloc.acquire_remote() is None

    # -- (d) idempotent and safe ------------------------------------------------

    async def test_readmit_is_idempotent_on_already_free_host(self):
        """A second readmit on an already-FREE, unquarantined host is a no-op."""
        alloc, _q = await self._make_parked_allocator()
        alloc.readmit('remoteA')
        alloc.readmit('remoteA')

        assert alloc.is_parked('remoteA') is False
        assert alloc.is_quarantined('remoteA') is False
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

    async def test_readmit_local_host_is_safe_noop(self):
        """readmit('local') does not raise and does not disturb the local slot."""
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=set())
        local_lease = alloc.acquire_local(self._local_factory)
        assert local_lease is not None

        alloc.readmit('local')

        # BUSY local is not stolen; a second acquire_local still refuses.
        assert self._by_name(alloc)['local']['slot_state'] == 'busy'
        assert alloc.acquire_local(self._local_factory) is None

    async def test_readmit_unknown_name_does_not_create_a_slot(self):
        """An unmanaged name is a no-op — no raise, and no slot is fabricated."""
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=set())
        before = [h['name'] for h in alloc.host_states()]

        alloc.readmit('no-such-host')

        assert [h['name'] for h in alloc.host_states()] == before
        assert 'no-such-host' not in {h['name'] for h in alloc.host_states()}

    async def test_readmit_refuses_a_park_episode_newer_than_the_probe(self):
        """A probe vouches for one park episode; a re-PARK across its await is not re-admitted."""
        from orchestrator.verify_runner import HostAllocator

        shared_q: set[str] = set()
        runner = _ReachabilityRunner('remoteA', reachable=False)
        alloc = HostAllocator([runner], quarantine=shared_q)
        first = alloc.acquire_remote()
        assert first is not None
        await alloc.cancel_and_release(first, sleep=_noop_sleep, max_attempts=1)
        probed_epoch = alloc.park_epoch('remoteA')

        assert alloc.unpark('remoteA') is True
        second = alloc.acquire_remote()
        assert second is not None
        await alloc.cancel_and_release(second, sleep=_noop_sleep, max_attempts=1)
        shared_q.add('remoteA')

        assert alloc.readmit('remoteA', expect_epoch=probed_epoch) is False
        assert alloc.is_parked('remoteA') is True
        assert alloc.is_quarantined('remoteA') is True
        assert alloc.readmit('remoteA', expect_epoch=alloc.park_epoch('remoteA')) is True
        assert alloc.is_parked('remoteA') is False
        assert alloc.is_quarantined('remoteA') is False

    # -- (e) REGRESSION PIN: why clear_quarantine alone is not enough -----------

    async def test_clear_quarantine_alone_leaves_parked_host_unusable(self):
        """The strand this task fixes, stated executably.

        After the identical PARKED setup, clear_quarantine(name) ONLY leaves the
        host non-acquirable: unquarantined, (once the tracker entry is popped)
        untracked, AND unusable — invisible to every recovery mechanism.  This
        is precisely why the reprobe recovery path must call readmit instead.
        """
        alloc, shared_q = await self._make_parked_allocator(
            also_quarantine=True, extra_remote=True,
        )

        alloc.clear_quarantine('remoteA')

        assert 'remoteA' not in shared_q
        assert alloc.is_parked('remoteA') is True
        entry = self._by_name(alloc)['remoteA']
        assert entry['slot_state'] == 'parked'
        assert entry['quarantined'] is False
        # Still non-acquirable: acquire_remote skips it and falls through to remoteB.
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteB'

        # readmit, by contrast, actually re-engages the host.
        alloc.readmit('remoteA')
        recovered = alloc.acquire_remote()
        assert recovered is not None and recovered.name == 'remoteA'


# ---------------------------------------------------------------------------
# 5097/step-5 RED: acquire(policy=...) selection matrix + prefer_remote fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestHostAllocatorAcquirePolicy:
    """acquire() takes the host-selection policy as a REQUIRED keyword-only
    argument and honours it per call.

    'prefer_local' is today's order, now stated explicitly rather than assumed;
    'prefer_remote' inverts it so a free remote absorbs verify load instead of
    idling while the lane serialises on local.  Eligibility is unchanged in both
    directions — acquire_remote() already demands FREE, non-quarantined and
    non-PARKED — so every ineligible-remote shape falls through to local on its
    own, with no second eligibility check to drift out of step.
    """

    def _make_allocator(self, *, remotes=('remoteA', 'remoteB'), quarantine=None):
        from orchestrator.verify_runner import HostAllocator

        q = quarantine if quarantine is not None else set()
        return HostAllocator([_FakeRemoteRunner(n) for n in remotes], quarantine=q)

    def _local_factory(self):
        return _FakeLocalRunner()

    # -- (a) the two orders ---------------------------------------------------

    async def test_prefer_local_takes_local_first(self):
        """'prefer_local' is today's behaviour, byte-for-byte."""
        alloc = self._make_allocator()

        lease = await alloc.acquire(self._local_factory, policy='prefer_local')

        assert lease is not None
        assert lease.name == 'local'
        assert lease.is_local is True

    async def test_prefer_remote_takes_first_remote_first(self):
        """The user-observable signal of this task: with a free remote,
        'prefer_remote' dispatches there and local stays untouched.
        """
        alloc = self._make_allocator()

        lease = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert lease is not None
        assert lease.name == 'remoteA'
        assert lease.is_local is False
        assert alloc.is_busy('local') is False

    async def test_prefer_remote_exhausts_remotes_before_falling_back(self):
        """Remote exhaustion PRECEDES the local fallback: the second
        prefer_remote acquire takes remoteB, not local.
        """
        alloc = self._make_allocator()

        first = await alloc.acquire(self._local_factory, policy='prefer_remote')
        second = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert first is not None and first.name == 'remoteA'
        assert second is not None and second.name == 'remoteB'
        assert alloc.is_busy('local') is False

        third = await alloc.acquire(self._local_factory, policy='prefer_remote')
        assert third is not None and third.name == 'local'

    # -- (b) every ineligible-remote shape falls through to local -------------

    async def test_prefer_remote_falls_back_to_local_when_remotes_busy(self):
        alloc = self._make_allocator()
        assert alloc.acquire_remote() is not None   # remoteA busy
        assert alloc.acquire_remote() is not None   # remoteB busy

        lease = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert lease is not None
        assert lease.name == 'local'
        assert lease.is_local is True

    async def test_prefer_remote_never_selects_a_quarantined_host(self):
        shared_q = {'remoteA'}
        alloc = self._make_allocator(remotes=('remoteA',), quarantine=shared_q)

        lease = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert lease is not None
        assert lease.name == 'local'
        # The quarantine is untouched by the fallback — the host stays out of
        # the pool until a real recovery path readmits it.
        assert 'remoteA' in shared_q
        assert alloc.is_busy('remoteA') is False

    async def test_prefer_remote_never_selects_a_parked_host(self):
        """PARKED is reached through the REAL cancel-fail path, not by hand-
        mutating a slot, so the fallback is exercised against production state.
        """
        from orchestrator.verify_runner import HostAllocator

        remote_a = _FakeRemoteRunnerCancellable(
            'remoteA', cancel_rc=1, probe_sequence=[False] * 20,
        )
        alloc = HostAllocator([remote_a], quarantine=set())
        remote_lease = alloc.acquire_remote()
        assert remote_lease is not None

        async def noop_sleep(_: float) -> None:
            pass

        parked = await alloc.cancel_and_release(
            remote_lease, sleep=noop_sleep, max_attempts=2,
        )
        assert parked is False
        assert alloc.is_parked('remoteA') is True

        lease = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert lease is not None
        assert lease.name == 'local'
        assert alloc.is_parked('remoteA') is True

    async def test_prefer_remote_returns_none_when_nothing_is_eligible(self):
        """Local busy AND every remote ineligible → None, exactly as
        'prefer_local' returns None in the same situation.  The caller puts the
        item back; it is not a stall.
        """
        shared_q = {'remoteA'}
        alloc = self._make_allocator(remotes=('remoteA',), quarantine=shared_q)
        assert alloc.acquire_local(self._local_factory) is not None

        lease = await alloc.acquire(self._local_factory, policy='prefer_remote')

        assert lease is None

    # -- (c) the policy is read PER CALL, never captured ----------------------

    async def test_policy_is_read_per_call_not_captured(self):
        """ONE allocator, alternating policies: the selection order changes on
        every call.

        This is what keeps the RELOADABLE_FIELDS registration honest.
        _ensure_host_allocator caches the allocator for the worker's whole
        lifetime, so a constructor-captured policy would not change until a
        process restart — "reloadable in name only".  Reading it per call is
        what makes a green-tier flip land on the next dispatch.
        """
        alloc = self._make_allocator()

        for expected in ['local', 'remoteA', 'local', 'remoteA']:
            policy = 'prefer_local' if expected == 'local' else 'prefer_remote'
            lease = await alloc.acquire(self._local_factory, policy=policy)
            assert lease is not None
            assert lease.name == expected, (
                f'policy={policy!r} selected {lease.name!r}, expected '
                f'{expected!r} — the policy must not be captured on the allocator'
            )
            await alloc.release(lease)


@pytest.mark.asyncio
class TestHostAllocatorPreferRemoteFallbackBoundary:
    """INV-10 boundary: the prefer_remote → local fallback is EXECUTED, not
    merely asserted about.

    Amendment R11 item 2: pinning the policy string is not enough.  Between two
    real acquires this calls quarantine_and_release, the allocator primitive
    that merge_queue.py::SpeculativeMergeWorker._finalize_inflight invokes on
    RunnerUnavailable, so the allocator half of the fallback is executed: a
    remote that failed mid-dispatch under prefer_remote hands the re-dispatch to
    local instead of stalling the queue.  The merge-lane half (a real
    RunnerUnavailable reaching _finalize_inflight) is not driven here; the
    public seam that would let a test do so without private access is task 5453.
    """

    def _local_factory(self):
        return _FakeLocalRunner()

    async def test_runner_unavailable_under_prefer_remote_redispatches_local(self):
        from orchestrator.verify_runner import HostAllocator

        shared_q: set[str] = set()
        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=shared_q)

        first = await alloc.acquire(self._local_factory, policy='prefer_remote')
        assert first is not None
        assert first.name == 'remoteA'
        assert first.is_local is False

        # What _finalize_inflight does with a lease whose runner raised
        # RunnerUnavailable.
        await alloc.quarantine_and_release(first)

        assert 'remoteA' in shared_q
        # The slot was freed, not leaked, but a quarantined remote is not
        # acquirable, so only local counts.
        assert alloc.is_busy('remoteA') is False
        assert alloc.free_host_count() == 1

        second = await alloc.acquire(self._local_factory, policy='prefer_remote')

        # The re-dispatch lands — the queue drains rather than stalling on a
        # sick remote, even though the policy still says prefer_remote.
        assert second is not None
        assert second.name == 'local'
        assert second.is_local is True
        assert 'remoteA' in shared_q


@pytest.mark.asyncio
class TestHostAllocatorFreeHostCountMatchesAcquire:
    """free_host_count() counts exactly the slots acquire() could hand out
    (task 5303, absorbing 4929 defect 2).

    The merge lane's dispatch fast path trusts this count before paying for a
    main-SHA read and a re-merge; counting a FREE-but-quarantined remote sent
    it past the guard into an acquire() that returned None.
    """

    def _local_factory(self):
        return _FakeLocalRunner()

    def _make_allocator(self, quarantine: set[str]):
        from orchestrator.verify_runner import HostAllocator

        return HostAllocator(
            [_FakeRemoteRunner('remoteA'), _FakeRemoteRunner('remoteB')],
            quarantine=quarantine,
        )

    async def _drain(self, alloc, policy) -> list[str]:
        names = []
        while (lease := await alloc.acquire(self._local_factory, policy=policy)) is not None:
            names.append(lease.name)
        return names

    async def test_free_but_quarantined_remote_is_not_counted(self):
        alloc = self._make_allocator({'remoteA'})
        local = await alloc.acquire(self._local_factory, policy='prefer_local')
        remote_b = await alloc.acquire(self._local_factory, policy='prefer_local')
        assert local is not None and remote_b is not None
        assert alloc.is_busy('remoteA') is False, 'precondition: remoteA is FREE'

        assert alloc.free_host_count() == 0
        assert await alloc.acquire(self._local_factory, policy='prefer_local') is None

    async def test_quarantined_local_name_is_still_counted(self):
        """Local is the trust anchor: a stray 'local' in the shared set does not
        stop acquire_local, so it must not stop the count either."""
        alloc = self._make_allocator({'local', 'remoteA', 'remoteB'})

        assert alloc.free_host_count() == 1
        assert await self._drain(alloc, 'prefer_local') == ['local']

    @pytest.mark.parametrize('policy', ['prefer_local', 'prefer_remote'])
    @pytest.mark.parametrize(
        'quarantine', [set(), {'remoteA'}, {'remoteB'}, {'remoteA', 'remoteB'}],
    )
    async def test_count_equals_what_acquire_yields(self, policy, quarantine):
        alloc = self._make_allocator(set(quarantine))
        counted = alloc.free_host_count()

        acquired = await self._drain(alloc, policy)

        assert counted == len(acquired), (
            f'free_host_count()={counted} but acquire() handed out {acquired} '
            f'under {policy} with quarantine={sorted(quarantine)}'
        )

    async def test_cleared_quarantine_is_counted_again(self):
        alloc = self._make_allocator({'remoteA'})
        assert alloc.free_host_count() == 2

        alloc.clear_quarantine('remoteA')

        assert alloc.free_host_count() == 3

    async def test_readmitted_parked_remote_is_counted_again(self):
        alloc = self._make_allocator(set())
        remote = await alloc.acquire(self._local_factory, policy='prefer_remote')
        assert remote is not None
        await alloc.quarantine_and_release(remote)
        assert alloc.free_host_count() == 2

        alloc.readmit(remote.name)

        assert alloc.free_host_count() == 3


# ---------------------------------------------------------------------------
# 3310: park identity (park_epoch / unpark) and the inline-probe ABA
# ---------------------------------------------------------------------------


async def _noop_sleep(_: float) -> None:
    pass


class _ConcurrentWriterRunner(_FakeRemoteRunnerCancellable):
    """A remote whose cancel always fails and whose FIRST probe_clean() runs
    ``during_first_probe`` — a concurrent writer acting inside the inline
    probe loop's await window — before answering ``first_probe_clean``.
    Every later probe (including any the writer itself triggers) answers
    ``later_probes_clean``."""

    def __init__(
        self, name: str, *, first_probe_clean: bool = True, later_probes_clean: bool = False,
    ) -> None:
        super().__init__(name, cancel_rc=1)
        self._first_probe_clean = first_probe_clean
        self._later_probes_clean = later_probes_clean
        self.during_first_probe: Callable[[], Awaitable[None]] | None = None

    async def probe_clean(self) -> bool:
        self.probe_clean_called += 1
        if self.probe_clean_called > 1:
            return self._later_probes_clean
        assert self.during_first_probe is not None
        await self.during_first_probe()
        return self._first_probe_clean


@pytest.mark.asyncio
class TestHostAllocatorParkIdentity:
    """park_epoch(name) / unpark(name, expect_epoch=) — the park episode as an
    identity, so a PARKED→FREE write that crosses an await can tell whether the
    PARK it was clearing is still the current one."""

    async def _parked(self):
        """(alloc, quarantine_set, lease) with remoteA's slot left PARKED."""
        from orchestrator.verify_runner import HostAllocator

        runner = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=1, probe_sequence=[False] * 20)
        q: set[str] = set()
        alloc = HostAllocator([runner], quarantine=q)
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'
        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=2) is False
        assert alloc.is_parked('remoteA') is True
        return alloc, q, lease

    async def _repark_after_unpark(self, alloc) -> None:
        """Free the PARKED slot, re-acquire it and park it again: a new episode."""
        assert alloc.unpark('remoteA') is True
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'
        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=2) is False
        assert alloc.is_parked('remoteA') is True

    # -- (a) ---------------------------------------------------------------------

    async def test_unpark_frees_a_parked_slot_for_acquisition(self):
        alloc, _q, _lease = await self._parked()

        assert alloc.unpark('remoteA') is True

        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

    # -- (b) ---------------------------------------------------------------------

    async def test_unpark_refuses_free_slot_without_mutating(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=set())
        before = alloc.host_states()

        assert alloc.unpark('remoteA') is False
        assert alloc.host_states() == before

    async def test_unpark_refuses_busy_slot_without_mutating(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=set())
        assert alloc.acquire_remote() is not None
        before = alloc.host_states()

        assert alloc.unpark('remoteA') is False
        assert alloc.host_states() == before
        assert alloc.acquire_remote() is None

    @pytest.mark.parametrize('local_busy', [False, True])
    async def test_unpark_refuses_local_without_mutating(self, local_busy):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('remoteA')], quarantine=set())
        if local_busy:
            assert alloc.acquire_local(_FakeLocalRunner) is not None
        before = alloc.host_states()

        assert alloc.unpark('local') is False
        assert alloc.host_states() == before

    async def test_unpark_unknown_name_fabricates_no_slot(self):
        alloc, _q, _lease = await self._parked()
        before = alloc.host_states()

        assert alloc.unpark('no-such-host') is False
        assert alloc.host_states() == before
        assert alloc.park_epoch('no-such-host') is None

    # -- (c) ---------------------------------------------------------------------

    async def test_unpark_never_touches_the_quarantine(self):
        """Invariant 5: a divergence quarantine is operator-only, so un-PARKing a
        quarantined host frees the slot but leaves the host refused."""
        alloc, q, _lease = await self._parked()
        q.add('remoteA')

        assert alloc.unpark('remoteA') is True

        assert 'remoteA' in q
        row = {h['name']: h for h in alloc.host_states()}['remoteA']
        assert row['slot_state'] == 'free'
        assert row['quarantined'] is True
        assert alloc.acquire_remote() is None

    # -- (d) ---------------------------------------------------------------------

    async def test_park_epoch_is_none_unless_parked(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator(
            [_FakeRemoteRunner('remoteA'), _FakeRemoteRunner('remoteB')], quarantine=set(),
        )
        assert alloc.acquire_remote() is not None   # remoteA BUSY, remoteB FREE

        assert alloc.park_epoch('remoteA') is None
        assert alloc.park_epoch('remoteB') is None
        assert alloc.park_epoch('local') is None
        assert alloc.park_epoch('no-such-host') is None

        parked, _q, _lease = await self._parked()
        assert isinstance(parked.park_epoch('remoteA'), int)

    async def test_reentrant_cancel_retry_keeps_the_same_episode(self):
        alloc, _q, lease = await self._parked()
        episode = alloc.park_epoch('remoteA')

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=2) is False

        assert alloc.is_parked('remoteA') is True
        assert alloc.park_epoch('remoteA') == episode

    async def test_a_fresh_park_is_a_new_episode(self):
        alloc, _q, _lease = await self._parked()
        first = alloc.park_epoch('remoteA')

        await self._repark_after_unpark(alloc)

        assert alloc.park_epoch('remoteA') != first

    # -- (e) ---------------------------------------------------------------------

    async def test_unpark_with_a_stale_epoch_is_refused(self):
        alloc, _q, _lease = await self._parked()
        stale = alloc.park_epoch('remoteA')
        await self._repark_after_unpark(alloc)

        assert alloc.unpark('remoteA', expect_epoch=stale) is False
        assert alloc.is_parked('remoteA') is True

        assert alloc.unpark('remoteA', expect_epoch=alloc.park_epoch('remoteA')) is True
        assert alloc.is_parked('remoteA') is False

    # -- (f) inline-loop ABA, BUSY variant ----------------------------------------

    async def test_inline_loop_never_steals_a_slot_reacquired_during_its_probe(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ConcurrentWriterRunner('remoteA', first_probe_clean=True)
        alloc = HostAllocator([runner], quarantine=set())

        async def free_and_reacquire() -> None:
            assert alloc.unpark('remoteA') is True
            assert alloc.acquire_remote() is not None

        runner.during_first_probe = free_and_reacquire
        lease = alloc.acquire_remote()

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=3) is False

        assert {h['name']: h for h in alloc.host_states()}['remoteA']['slot_state'] == 'busy'
        assert alloc.acquire_remote() is None
        assert runner.probe_clean_called == 1

    async def test_inline_loop_stops_polling_once_its_episode_is_gone(self):
        """A dirty first probe would normally poll again; once the episode has
        been freed and re-acquired the loop must stop rather than keep probing
        (and later free) a slot it no longer owns."""
        from orchestrator.verify_runner import HostAllocator

        runner = _ConcurrentWriterRunner(
            'remoteA', first_probe_clean=False, later_probes_clean=True,
        )
        alloc = HostAllocator([runner], quarantine=set())

        async def free_and_reacquire() -> None:
            assert alloc.unpark('remoteA') is True
            assert alloc.acquire_remote() is not None

        runner.during_first_probe = free_and_reacquire
        lease = alloc.acquire_remote()

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=3) is False

        assert {h['name']: h for h in alloc.host_states()}['remoteA']['slot_state'] == 'busy'
        assert runner.probe_clean_called == 1

    # -- (g) inline-loop ABA, re-park variant -------------------------------------

    async def test_inline_loop_never_unparks_a_newer_park_episode(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ConcurrentWriterRunner('remoteA', first_probe_clean=True)
        alloc = HostAllocator([runner], quarantine=set())
        new_episode: list[int | None] = []

        async def free_reacquire_and_repark() -> None:
            assert alloc.unpark('remoteA') is True
            relet = alloc.acquire_remote()
            assert relet is not None
            assert await alloc.cancel_and_release(relet, sleep=_noop_sleep, max_attempts=1) is False
            new_episode.append(alloc.park_epoch('remoteA'))

        runner.during_first_probe = free_reacquire_and_repark
        lease = alloc.acquire_remote()
        assert lease is not None

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=3) is False

        assert alloc.is_parked('remoteA') is True
        assert new_episode and new_episode[0] is not None
        assert alloc.park_epoch('remoteA') == new_episode[0]


# ---------------------------------------------------------------------------
# 3310: PARK / un-PARK transition logging
# ---------------------------------------------------------------------------

_ALLOCATOR_LOGGER = 'orchestrator.verify_runner'


class _ReachabilityRunner(_FakeRemoteRunner):
    """A remote whose cancel and probe both answer from one ``reachable`` flag:
    cancel_verify() is 0 when reachable else 255 (ssh's own failure rc), and
    probe_clean() is ``reachable``.  Counts its probes."""

    def __init__(self, name: str, *, reachable: bool = False) -> None:
        super().__init__(name)
        self.reachable = reachable
        self.probe_clean_called = 0

    async def cancel_verify(self) -> int:
        return 0 if self.reachable else 255

    async def probe_clean(self) -> bool:
        self.probe_clean_called += 1
        return self.reachable


def _allocator_records(caplog, level: int) -> list:
    return [r for r in caplog.records if r.name == _ALLOCATOR_LOGGER and r.levelno == level]


@pytest.mark.asyncio
class TestHostAllocatorParkTransitionLog:
    """A genuine PARK logs a WARNING (verify capacity lost); every PARKED→FREE
    logs an INFO carrying its source, so the two balance for a log reader."""

    async def _park_unreachable(self, caplog):
        """(alloc, runner, lease) with remoteA PARKED while unreachable."""
        import logging

        from orchestrator.verify_runner import HostAllocator

        caplog.set_level(logging.INFO, logger=_ALLOCATOR_LOGGER)
        runner = _ReachabilityRunner('remoteA', reachable=False)
        alloc = HostAllocator([runner], quarantine=set())
        lease = alloc.acquire_remote()
        assert lease is not None
        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=1) is False
        assert alloc.is_parked('remoteA') is True
        return alloc, runner, lease

    def _assert_one_unpark_info(self, caplog, source: str) -> None:
        import logging

        infos = [r.getMessage() for r in _allocator_records(caplog, logging.INFO)]
        assert len(infos) == 1, infos
        assert 'remoteA' in infos[0]
        assert f'source={source}' in infos[0]

    # -- (a) / (b) ---------------------------------------------------------------

    async def test_a_genuine_park_logs_one_warning_naming_host_and_rc(self, caplog):
        import logging

        await self._park_unreachable(caplog)

        warnings = [r.getMessage() for r in _allocator_records(caplog, logging.WARNING)]
        assert len(warnings) == 1, warnings
        assert 'remoteA' in warnings[0]
        assert '255' in warnings[0]

    async def test_a_reentrant_cancel_retry_logs_no_further_park(self, caplog):
        import logging

        alloc, _runner, lease = await self._park_unreachable(caplog)

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=1) is False

        assert alloc.is_parked('remoteA') is True
        assert len(_allocator_records(caplog, logging.WARNING)) == 1

    # -- (c) ---------------------------------------------------------------------

    async def test_inline_probe_unpark_logs_its_source(self, caplog):
        import logging

        from orchestrator.verify_runner import HostAllocator

        caplog.set_level(logging.INFO, logger=_ALLOCATOR_LOGGER)
        runner = _FakeRemoteRunnerCancellable('remoteA', cancel_rc=1, probe_sequence=[True])
        alloc = HostAllocator([runner], quarantine=set())
        lease = alloc.acquire_remote()

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep) is False

        assert alloc.is_parked('remoteA') is False
        self._assert_one_unpark_info(caplog, 'inline_probe')

    async def test_public_unpark_logs_its_source(self, caplog):
        alloc, _runner, _lease = await self._park_unreachable(caplog)
        caplog.clear()

        assert alloc.unpark('remoteA') is True

        self._assert_one_unpark_info(caplog, 'unpark')

    async def test_readmit_unpark_logs_its_source(self, caplog):
        alloc, _runner, _lease = await self._park_unreachable(caplog)
        caplog.clear()

        alloc.readmit('remoteA')

        assert alloc.is_parked('remoteA') is False
        self._assert_one_unpark_info(caplog, 'readmit')

    async def test_release_of_a_parked_slot_logs_its_source(self, caplog):
        alloc, runner, lease = await self._park_unreachable(caplog)
        caplog.clear()
        runner.reachable = True

        assert await alloc.cancel_and_release(lease, sleep=_noop_sleep) is True

        assert alloc.is_parked('remoteA') is False
        self._assert_one_unpark_info(caplog, 'release')

    # -- (d) ---------------------------------------------------------------------

    async def test_paths_that_never_park_log_nothing(self, caplog):
        import logging

        from orchestrator.verify_runner import HostAllocator

        caplog.set_level(logging.INFO, logger=_ALLOCATOR_LOGGER)
        runner = _ReachabilityRunner('remoteA', reachable=True)
        alloc = HostAllocator([runner], quarantine=set())

        busy = alloc.acquire_remote()
        assert busy is not None
        await alloc.release(busy)                                    # BUSY→FREE
        cancelled = alloc.acquire_remote()
        assert await alloc.cancel_and_release(cancelled) is True     # clean cancel
        assert await alloc.cancel_and_release(cancelled) is True     # FREE short-circuit
        local = alloc.acquire_local(_FakeLocalRunner)
        assert await alloc.cancel_and_release(local) is True         # local lease

        assert [
            r.getMessage() for r in caplog.records
            if r.name == _ALLOCATOR_LOGGER and r.levelno >= logging.INFO
        ] == []

    # -- (e) ---------------------------------------------------------------------

    async def test_an_epoch_refusal_logs_that_the_episode_changed(self, caplog):
        import logging

        alloc, _runner, _lease = await self._park_unreachable(caplog)
        stale = alloc.park_epoch('remoteA')
        assert alloc.unpark('remoteA') is True
        relet = alloc.acquire_remote()
        assert await alloc.cancel_and_release(relet, sleep=_noop_sleep, max_attempts=1) is False
        caplog.clear()

        assert alloc.unpark('remoteA', expect_epoch=stale) is False

        infos = [r.getMessage() for r in _allocator_records(caplog, logging.INFO)]
        assert len(infos) == 1, infos
        assert 'remoteA' in infos[0]
        assert 'episode' in infos[0]
        assert 'source=' not in infos[0]


# ---------------------------------------------------------------------------
# 3310: reprobe_parked_slots — the _slots-driven backstop sweep
# ---------------------------------------------------------------------------


class _ConcurrentSweepWriterRunner(_ReachabilityRunner):
    """A _ReachabilityRunner whose next probe, once ``during_next_probe`` is
    set, runs it (a concurrent writer acting inside the sweep's await window)
    and then answers clean.  The hook fires once."""

    def __init__(self, name: str) -> None:
        super().__init__(name, reachable=False)
        self.during_next_probe: Callable[[], Awaitable[None]] | None = None

    async def probe_clean(self) -> bool:
        hook, self.during_next_probe = self.during_next_probe, None
        if hook is None:
            return await super().probe_clean()
        self.probe_clean_called += 1
        await hook()
        return True


@pytest.mark.asyncio
class TestHostAllocatorReprobeParkedSlots:
    """reprobe_parked_slots(exclude=) frees every PARKED remote that now probes
    clean — the recovery for a PARK no caller is tracking, with no restart."""

    async def _park_every_remote(self, alloc) -> None:
        """Acquire each remote and fail its cancel, so every remote ends PARKED."""
        leases = []
        while (lease := alloc.acquire_remote()) is not None:
            leases.append(lease)
        for lease in leases:
            assert await alloc.cancel_and_release(lease, sleep=_noop_sleep, max_attempts=1) is False
            assert alloc.is_parked(lease.name) is True

    def _states(self, alloc) -> dict[str, str]:
        return {h['name']: h['slot_state'] for h in alloc.host_states()}

    # -- (a) ---------------------------------------------------------------------

    async def test_a_parked_host_recovers_once_it_probes_clean(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ReachabilityRunner('remoteA', reachable=False)
        alloc = HostAllocator([runner], quarantine=set())
        await self._park_every_remote(alloc)

        assert await alloc.reprobe_parked_slots() == []
        assert alloc.is_parked('remoteA') is True

        runner.reachable = True
        assert await alloc.reprobe_parked_slots() == ['remoteA']

        assert self._states(alloc)['remoteA'] == 'free'
        lease = alloc.acquire_remote()
        assert lease is not None and lease.name == 'remoteA'

    # -- (b) ---------------------------------------------------------------------

    async def test_an_excluded_host_is_neither_probed_nor_freed(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ReachabilityRunner('remoteA', reachable=False)
        alloc = HostAllocator([runner], quarantine=set())
        await self._park_every_remote(alloc)
        runner.reachable = True
        probes_before = runner.probe_clean_called

        assert await alloc.reprobe_parked_slots(exclude=frozenset({'remoteA'})) == []

        assert runner.probe_clean_called == probes_before
        assert alloc.is_parked('remoteA') is True

    # -- (c) ---------------------------------------------------------------------

    async def test_a_quarantined_host_is_freed_but_stays_quarantined(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ReachabilityRunner('remoteA', reachable=False)
        q: set[str] = set()
        alloc = HostAllocator([runner], quarantine=q)
        await self._park_every_remote(alloc)
        q.add('remoteA')
        runner.reachable = True

        assert await alloc.reprobe_parked_slots() == ['remoteA']

        assert self._states(alloc)['remoteA'] == 'free'
        assert 'remoteA' in q
        assert alloc.acquire_remote() is None

    # -- (d) ---------------------------------------------------------------------

    async def test_slots_that_are_not_parked_are_never_probed(self):
        from orchestrator.verify_runner import HostAllocator

        busy_runner = _ReachabilityRunner('remoteA', reachable=True)
        free_runner = _ReachabilityRunner('remoteB', reachable=True)
        alloc = HostAllocator([busy_runner, free_runner], quarantine=set())
        busy = alloc.acquire_remote()
        assert busy is not None and busy.name == 'remoteA'
        assert alloc.acquire_local(_FakeLocalRunner) is not None
        before = alloc.host_states()

        assert await alloc.reprobe_parked_slots() == []

        assert busy_runner.probe_clean_called == 0
        assert free_runner.probe_clean_called == 0
        assert alloc.host_states() == before

    # -- (e) ---------------------------------------------------------------------

    async def test_a_newer_park_episode_opened_during_the_probe_is_not_freed(self):
        from orchestrator.verify_runner import HostAllocator

        runner = _ConcurrentSweepWriterRunner('remoteA')
        alloc = HostAllocator([runner], quarantine=set())
        await self._park_every_remote(alloc)
        new_episode: list[int | None] = []

        async def free_reacquire_and_repark() -> None:
            assert alloc.unpark('remoteA') is True
            relet = alloc.acquire_remote()
            assert relet is not None
            assert await alloc.cancel_and_release(relet, sleep=_noop_sleep, max_attempts=1) is False
            new_episode.append(alloc.park_epoch('remoteA'))

        runner.during_next_probe = free_reacquire_and_repark

        assert await alloc.reprobe_parked_slots() == []

        assert alloc.is_parked('remoteA') is True
        assert new_episode and new_episode[0] is not None
        assert alloc.park_epoch('remoteA') == new_episode[0]

    # -- (f) ---------------------------------------------------------------------

    async def test_one_failing_probe_does_not_stop_the_sweep(self, caplog):
        import logging

        from orchestrator.verify_runner import HostAllocator

        runner_a = _ReachabilityRunner('remoteA', reachable=False)
        runner_b = _ReachabilityRunner('remoteB', reachable=False)
        alloc = HostAllocator([runner_a, runner_b], quarantine=set())
        await self._park_every_remote(alloc)

        async def exploding_probe() -> bool:
            raise RuntimeError('ssh exploded')

        runner_a.probe_clean = exploding_probe
        runner_b.reachable = True
        caplog.set_level(logging.INFO, logger=_ALLOCATOR_LOGGER)
        caplog.clear()

        assert await alloc.reprobe_parked_slots() == ['remoteB']

        assert alloc.is_parked('remoteA') is True
        assert self._states(alloc)['remoteB'] == 'free'
        warnings = [r.getMessage() for r in _allocator_records(caplog, logging.WARNING)]
        assert len(warnings) == 1, warnings
        assert 'remoteA' in warnings[0]

    # -- (g) ---------------------------------------------------------------------

    async def test_a_freed_host_logs_the_sweep_as_its_source(self, caplog):
        import logging

        from orchestrator.verify_runner import HostAllocator

        runner = _ReachabilityRunner('remoteA', reachable=False)
        alloc = HostAllocator([runner], quarantine=set())
        await self._park_every_remote(alloc)
        runner.reachable = True
        caplog.set_level(logging.INFO, logger=_ALLOCATOR_LOGGER)
        caplog.clear()

        assert await alloc.reprobe_parked_slots() == ['remoteA']

        infos = [r.getMessage() for r in _allocator_records(caplog, logging.INFO)]
        assert len(infos) == 1, infos
        assert 'remoteA' in infos[0]
        assert 'source=reprobe_sweep' in infos[0]


# ---------------------------------------------------------------------------
# 8523: the lease records WHY acquire() granted its host (runner_reason)
# ---------------------------------------------------------------------------


def _local_factory() -> _FakeLocalRunner:
    return _FakeLocalRunner()


@pytest.mark.asyncio
class TestAcquireStampsRunnerReason:
    """``acquire`` stamps ``HostLease.reason`` with the allocation decision.

    The PARKED case reaches PARKED through the public cancel-fail path
    (``cancel_and_release`` whose cancel and every probe fail).
    """

    async def test_prefer_remote_takes_a_free_remote(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.name == 'laptop'
        assert lease.reason is RunnerReason.PREFER_REMOTE_FREE

    async def test_prefer_remote_falls_to_local_when_the_remote_is_held(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        held = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert held is not None and held.name == 'laptop'
        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.REMOTE_BUSY

    async def test_prefer_remote_falls_to_local_when_the_remote_is_quarantined(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')], quarantine={'laptop'})
        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.REMOTE_QUARANTINED

    async def test_prefer_remote_falls_to_local_when_the_remote_is_parked(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        remote = _FakeRemoteRunnerCancellable(
            'laptop', cancel_rc=1, probe_sequence=[False] * 20,
        )
        alloc = HostAllocator([remote], quarantine=set())
        held = alloc.acquire_remote()
        assert held is not None
        assert await alloc.cancel_and_release(
            held, sleep=_noop_sleep, max_attempts=2,
        ) is False
        assert alloc.is_parked('laptop')

        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.REMOTE_QUARANTINED

    async def test_a_busy_remote_outranks_a_quarantined_one(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator(
            [_FakeRemoteRunner('busy'), _FakeRemoteRunner('benched')],
            quarantine={'benched'},
        )
        held = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert held is not None and held.name == 'busy'
        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.REMOTE_BUSY

    async def test_prefer_remote_with_no_remotes_is_local_by_rule(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        lease = await alloc.acquire(_local_factory, policy='prefer_remote')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.LOCAL_ONLY_RULE

    async def test_prefer_local_takes_free_local(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        lease = await alloc.acquire(_local_factory, policy='prefer_local')
        assert lease is not None and lease.is_local
        assert lease.reason is RunnerReason.PREFER_LOCAL_FREE

    async def test_prefer_local_overflows_to_a_remote_when_local_is_held(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        held = await alloc.acquire(_local_factory, policy='prefer_local')
        assert held is not None and held.is_local
        lease = await alloc.acquire(_local_factory, policy='prefer_local')
        assert lease is not None and lease.name == 'laptop'
        assert lease.reason is RunnerReason.LOCAL_BUSY

    async def test_nothing_eligible_is_still_none(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        assert await alloc.acquire(_local_factory, policy='prefer_remote') is not None
        assert await alloc.acquire(_local_factory, policy='prefer_remote') is None
        assert await alloc.acquire(_local_factory, policy='prefer_local') is None

    async def test_direct_slot_acquisition_carries_no_reason(self):
        from orchestrator.verify_runner import HostAllocator, HostLease

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        local = alloc.acquire_local(_local_factory)
        remote = alloc.acquire_remote()
        assert local is not None and local.reason is None
        assert remote is not None and remote.reason is None
        bare = HostLease(name='local', runner=_FakeLocalRunner(), is_local=True)
        assert bare.reason is None


# ---------------------------------------------------------------------------
# 10996: acquire_next_free hands a released slot straight to a waiting claimant
# ---------------------------------------------------------------------------


async def _parked(alloc, *, policy: str = 'prefer_local'):
    """Start an acquire_next_free claimant and run the loop until it waits."""
    import asyncio

    claimant = asyncio.create_task(alloc.acquire_next_free(_local_factory, policy=policy))
    for _ in range(3):
        await asyncio.sleep(0)
    assert not claimant.done(), 'the claimant took a slot while every slot was busy'
    return claimant


@pytest.mark.asyncio
class TestAcquireNextFree:
    """A claimant waiting on ``acquire_next_free`` gets the next released slot first."""

    async def test_a_free_slot_is_leased_at_once_by_the_policy(self):
        from orchestrator.merge_verify_facts import RunnerReason
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])

        lease = await alloc.acquire_next_free(_local_factory, policy='prefer_remote')

        assert lease.name == 'laptop'
        assert lease.reason is RunnerReason.PREFER_REMOTE_FREE

    async def test_a_released_slot_goes_to_the_waiter_and_never_reads_free(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')])
        local = alloc.acquire_local(_local_factory)
        remote = alloc.acquire_remote()
        assert local is not None and remote is not None
        claimant = await _parked(alloc)

        await alloc.release(remote)

        assert alloc.free_host_count() == 0
        assert await alloc.acquire(_local_factory, policy='prefer_remote') is None
        lease = await claimant
        assert (lease.name, lease.is_local) == ('laptop', False)
        assert alloc.is_busy('laptop')

    async def test_a_released_local_slot_is_built_by_the_waiter_s_factory(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        held = alloc.acquire_local(_local_factory)
        assert held is not None
        claimant = await _parked(alloc)

        await alloc.release(held)

        lease = await claimant
        assert lease.is_local and isinstance(lease.runner, _FakeLocalRunner)
        assert alloc.free_host_count() == 0

    async def test_a_cancelled_waiter_leaves_and_the_slot_frees_normally(self):
        import asyncio

        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        held = alloc.acquire_local(_local_factory)
        assert held is not None
        claimant = await _parked(alloc)

        claimant.cancel()
        with pytest.raises(asyncio.CancelledError):
            await claimant
        await alloc.release(held)

        assert alloc.free_host_count() == 1

    async def test_a_waiter_cancelled_after_the_handover_gives_the_slot_back(self):
        import asyncio

        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        held = alloc.acquire_local(_local_factory)
        assert held is not None
        claimant = await _parked(alloc)

        await alloc.release(held)
        claimant.cancel()
        with pytest.raises(asyncio.CancelledError):
            await claimant

        assert alloc.free_host_count() == 1

    async def test_two_waiters_are_served_in_arrival_order(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([])
        held = alloc.acquire_local(_local_factory)
        assert held is not None
        first = await _parked(alloc)
        second = await _parked(alloc)

        await alloc.release(held)
        first_lease = await first
        assert not second.done()
        await alloc.release(first_lease)

        assert (await second).is_local
        assert alloc.free_host_count() == 0

    async def test_a_quarantined_remote_is_not_handed_to_the_waiter(self):
        from orchestrator.verify_runner import HostAllocator

        alloc = HostAllocator([_FakeRemoteRunner('laptop')], quarantine=set())
        local = alloc.acquire_local(_local_factory)
        remote = alloc.acquire_remote()
        assert local is not None and remote is not None
        claimant = await _parked(alloc)

        await alloc.quarantine_and_release(remote)

        assert not claimant.done()
        assert alloc.is_quarantined('laptop') and not alloc.is_busy('laptop')
        await alloc.release(local)
        assert (await claimant).is_local

    async def test_a_repeated_release_of_the_previous_lease_leaves_the_claimant_s_slot_held(self):
        from orchestrator.verify_runner import HostAllocator

        laptop = _FakeRemoteRunnerCancellable('laptop', cancel_rc=0)
        alloc = HostAllocator([laptop])
        local = alloc.acquire_local(_local_factory)
        previous = alloc.acquire_remote()
        assert local is not None and previous is not None
        claimant = await _parked(alloc)
        await alloc.release(previous)
        handed = await claimant

        await alloc.release(previous)
        assert await alloc.cancel_and_release(previous) is True

        assert alloc.is_busy('laptop') and alloc.free_host_count() == 0
        assert laptop.cancel_verify_called == 0, "a superseded lease cancelled the claimant's verify"
        await alloc.release(handed)
        assert alloc.free_host_count() == 1
