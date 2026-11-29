"""Tests for the spawn-seam restore guard (task 12094): ``_spawn_seam_guard.py``."""

from __future__ import annotations

import asyncio
import sys
import types
from unittest.mock import patch

import _spawn_seam_guard
import pytest
from _spawn_seam_guard import (
    SpawnSeam,
    enforce_spawn_seams_restored,
    snapshot_spawn_seams,
)

import orchestrator.verify

_THROWAWAY_MODULE = '_spawn_seam_guard_throwaway'


class _Sentinel:
    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return f'<sentinel {self._name}>'


@pytest.fixture
def throwaway_seam(monkeypatch: pytest.MonkeyPatch) -> tuple[SpawnSeam, _Sentinel]:
    """A seam on a module that exists only for this test, and its original value."""
    seam = SpawnSeam(_THROWAWAY_MODULE, 'spawn')
    original = _Sentinel('original spawn')
    module = types.ModuleType(_THROWAWAY_MODULE)
    setattr(module, seam.attribute, original)
    monkeypatch.setitem(sys.modules, _THROWAWAY_MODULE, module)
    return seam, original


def _current(seam: SpawnSeam) -> object:
    return getattr(sys.modules[seam.module], seam.attribute)


class TestSpawnSeam:
    def test_qualname_joins_module_and_attribute(self):
        assert SpawnSeam('orchestrator.verify', '_run_cmd').qualname == (
            'orchestrator.verify._run_cmd'
        )


class TestEnforceSpawnSeamsRestored:
    def test_an_untouched_seam_passes(self, throwaway_seam):
        seam, _ = throwaway_seam

        enforce_spawn_seams_restored(snapshot_spawn_seams((seam,)))

    def test_a_seam_left_replaced_fails_and_is_put_back_first(self, throwaway_seam):
        seam, original = throwaway_seam
        snapshot = snapshot_spawn_seams((seam,))
        leftover = _Sentinel('leftover stub')
        setattr(sys.modules[seam.module], seam.attribute, leftover)

        with pytest.raises(pytest.fail.Exception) as failure:
            enforce_spawn_seams_restored(snapshot)

        assert seam.qualname in str(failure.value)
        assert repr(leftover) in str(failure.value)
        assert _current(seam) is original

    @pytest.mark.asyncio
    async def test_nested_patches_unwound_out_of_order_leak_and_are_caught(
        self, throwaway_seam,
    ):
        seam, original = throwaway_seam
        snapshot = snapshot_spawn_seams((seam,))
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()
        first_exited = asyncio.Event()

        async def first_leg() -> None:
            with patch(seam.qualname, new=_Sentinel('first leg stub')):
                first_entered.set()
                await second_entered.wait()
            first_exited.set()

        async def second_leg() -> None:
            await first_entered.wait()
            with patch(seam.qualname, new=_Sentinel('second leg stub')):
                second_entered.set()
                await first_exited.wait()

        await asyncio.gather(first_leg(), second_leg())

        with pytest.raises(pytest.fail.Exception) as failure:
            enforce_spawn_seams_restored(snapshot)

        assert seam.qualname in str(failure.value)
        assert _current(seam) is original

    @pytest.mark.asyncio
    async def test_one_patch_around_the_concurrent_batch_passes(self, throwaway_seam):
        seam, original = throwaway_seam
        snapshot = snapshot_spawn_seams((seam,))
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()

        async def first_leg() -> None:
            first_entered.set()
            await second_entered.wait()

        async def second_leg() -> None:
            await first_entered.wait()
            second_entered.set()

        with patch(seam.qualname, new=_Sentinel('batch stub')):
            await asyncio.gather(first_leg(), second_leg())

        enforce_spawn_seams_restored(snapshot)
        assert _current(seam) is original

    def test_the_default_seams_cover_the_verify_run_cmd(self):
        real_run_cmd = orchestrator.verify._run_cmd
        snapshot = snapshot_spawn_seams()
        leaked = patch('orchestrator.verify._run_cmd', new=_Sentinel('leaked run_cmd'))
        leaked.start()
        try:
            with pytest.raises(pytest.fail.Exception) as failure:
                enforce_spawn_seams_restored(snapshot)

            assert 'orchestrator.verify._run_cmd' in str(failure.value)
            assert orchestrator.verify._run_cmd is real_run_cmd
        finally:
            leaked.stop()


class TestSuiteWiring:
    def test_the_guard_is_registered_as_a_plugin(self, request):
        assert request.config.pluginmanager.is_registered(_spawn_seam_guard)

    def test_a_monkeypatched_seam_is_undone_before_the_check(self, monkeypatch):
        """Pins the hook placement; why a fixture would fail here: ``_spawn_seam_guard.py``."""
        monkeypatch.setattr('orchestrator.verify._run_cmd', _Sentinel('monkeypatched run_cmd'))
        monkeypatch.setattr('asyncio.create_subprocess_exec', _Sentinel('monkeypatched exec'))
