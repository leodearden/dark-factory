"""Tests for the spawn-seam restore guard (task 12094): ``_spawn_seam_guard.py``."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import types
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import _spawn_seam_guard
import pytest
from _orch_helpers import sanitized_probe_env
from _spawn_seam_guard import (
    SpawnSeam,
    enforce_spawn_seams_restored,
    restore_spawn_seams,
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
        first_stub = _Sentinel('first leg stub')
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()
        first_exited = asyncio.Event()

        async def first_leg() -> None:
            with patch(seam.qualname, new=first_stub):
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
        assert repr(first_stub) in str(failure.value)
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


class TestRestoreSpawnSeams:
    def test_a_seam_left_replaced_is_put_back_without_failing(self, throwaway_seam):
        seam, original = throwaway_seam
        snapshot = snapshot_spawn_seams((seam,))
        setattr(sys.modules[seam.module], seam.attribute, _Sentinel('leftover stub'))

        restored = restore_spawn_seams(snapshot)

        assert [restored_seam for restored_seam, _, _ in restored] == [seam]
        assert _current(seam) is original


class TestSuiteWiring:
    def test_the_guard_is_registered_as_a_plugin(self, request):
        assert request.config.pluginmanager.is_registered(_spawn_seam_guard)

    def test_a_monkeypatched_seam_is_undone_before_the_check(self, monkeypatch):
        """Pins the hook placement; why a fixture would fail here: ``_spawn_seam_guard.py``."""
        monkeypatch.setattr('orchestrator.verify._run_cmd', _Sentinel('monkeypatched run_cmd'))
        monkeypatch.setattr('asyncio.create_subprocess_exec', _Sentinel('monkeypatched exec'))


_LEAK_THEN_VICTIM = '''\
from unittest.mock import patch

import orchestrator.verify

REAL_RUN_CMD = orchestrator.verify._run_cmd


def test_leaker():
    patch('orchestrator.verify._run_cmd', new=object()).start()


def test_victim():
    assert orchestrator.verify._run_cmd is REAL_RUN_CMD
'''

_INTERRUPTED_LEAKER = '''\
from unittest.mock import patch

import pytest


@pytest.fixture
def interrupted_teardown():
    yield
    {interrupt}


def test_interrupted_leaker(interrupted_teardown):
    patch('orchestrator.verify._run_cmd', new=object()).start()


def test_after_the_interrupt():
    pass
'''


@dataclass(frozen=True)
class _Verdict:
    outcome: str
    message: str


@dataclass(frozen=True)
class _GuardedSession:
    exit_code: int
    verdicts: dict[str, _Verdict]


def _junit_verdicts(junit: Path) -> dict[str, _Verdict]:
    verdicts = {}
    for case in ElementTree.parse(junit).getroot().iter('testcase'):
        outcomes = [child for child in case if child.tag in {'error', 'failure', 'skipped'}]
        verdicts[case.get('name', '')] = (
            _Verdict(outcomes[0].tag, outcomes[0].get('message', ''))
            if outcomes else _Verdict('passed', '')
        )
    return verdicts


def _run_guarded_session(tmp_path: Path, probe_source: str) -> _GuardedSession:
    """Run *probe_source* as the only test file of a child pytest with just this guard."""
    probe = tmp_path / 'test_probe.py'
    probe.write_text(probe_source)
    inifile = tmp_path / 'pytest.ini'
    inifile.write_text('[pytest]\naddopts =\n')
    junit = tmp_path / 'junit.xml'
    completed = subprocess.run(
        [
            sys.executable, '-m', 'pytest', probe.name,
            '-c', inifile.name,
            '-p', '_spawn_seam_guard',
            '-p', 'no:cacheprovider',
            '--confcutdir', str(tmp_path),
            '--junitxml', str(junit),
            '-q',
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=sanitized_probe_env(
            extra={'PYTHONPATH': str(Path(_spawn_seam_guard.__file__).parent)},
        ),
    )
    assert junit.exists(), completed.stdout + completed.stderr
    return _GuardedSession(completed.returncode, _junit_verdicts(junit))


class TestTheHookPairInAPytestSession:
    @pytest.mark.large
    def test_a_leaker_errors_at_its_own_teardown_and_the_next_test_sees_the_real_seam(
        self, tmp_path,
    ):
        session = _run_guarded_session(tmp_path, _LEAK_THEN_VICTIM)

        assert session.exit_code == pytest.ExitCode.TESTS_FAILED
        assert session.verdicts.keys() == {'test_leaker', 'test_victim'}
        leaker = session.verdicts['test_leaker']
        assert leaker.outcome == 'error'
        assert leaker.message.startswith('failed on teardown')
        assert 'Spawn seam leak' in leaker.message
        assert 'orchestrator.verify._run_cmd' in leaker.message
        assert session.verdicts['test_victim'] == _Verdict('passed', '')

    @pytest.mark.large
    @pytest.mark.parametrize(
        'interrupt',
        ['raise KeyboardInterrupt', "pytest.exit('stop the session')"],
        ids=['keyboard-interrupt', 'pytest-exit'],
    )
    def test_an_interrupted_teardown_still_stops_the_session(self, tmp_path, interrupt):
        session = _run_guarded_session(
            tmp_path, _INTERRUPTED_LEAKER.format(interrupt=interrupt),
        )

        assert session.exit_code == pytest.ExitCode.INTERRUPTED
        assert 'test_after_the_interrupt' not in session.verdicts
