"""Tests for cockpit.backends.t3 — T3Backend, focus by T3's OS deep link.

T3Backend is exercised headlessly through an injected recording runner
(RecordingRunner below), so no xdg-open or T3 desktop app is involved.
Only run_detached's own tests start real processes, and those are short
stdlib interpreters or a missing binary. Every test imports cockpit.backends.t3
inline, the test_backends_wm.py convention.
"""

from __future__ import annotations

import logging
import sys
import threading

import pytest

pytestmark = pytest.mark.medium

_ENVIRONMENT_ID = '4e5dd3a5-0b1c-4f7e-9d2a-6c8b7e1f3a90'

#: An opener that exits 0 only once its gate file (argv[1]) exists, and 3 if that never happens.
_WAIT_FOR_GATE = (
    'import os, sys, time\n'
    'deadline = time.monotonic() + 30\n'
    'while not os.path.exists(sys.argv[1]):\n'
    '    if time.monotonic() > deadline:\n'
    '        sys.exit(3)\n'
    '    time.sleep(0.05)\n'
)


class RecordingRunner:
    """A fake CommandRunner: logs every argv and answers each with one scripted result."""

    def __init__(self, returncode=0, stderr=''):
        self.calls: list[list[str]] = []
        self._returncode = returncode
        self._stderr = stderr

    def __call__(self, argv):
        from cockpit.backends.base import CommandResult

        self.calls.append(list(argv))
        return CommandResult(returncode=self._returncode, stderr=self._stderr)


def _no_local_environment():
    return None


class TestT3BackendFocus:
    def test_focus_opens_the_thread_deep_link(self):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner()
        backend = T3Backend(run=runner, local_environment_id=_no_local_environment)

        result = backend.focus(DisplayTarget(kind='t3', t3_thread_id='th-1', t3_environment_id='env-1'))

        assert result.ok is True
        assert runner.calls == [['xdg-open', 't3code://threads/env-1/th-1']]

    def test_a_target_without_an_environment_uses_the_local_one(self):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner()
        backend = T3Backend(run=runner, local_environment_id=lambda: 'env-local')

        result = backend.focus(DisplayTarget(kind='t3', t3_thread_id='th-1'))

        assert result.ok is True
        assert runner.calls == [['xdg-open', 't3code://threads/env-local/th-1']]

    def test_no_environment_anywhere_runs_nothing_and_warns(self, caplog):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner()
        backend = T3Backend(run=runner, local_environment_id=_no_local_environment)

        with caplog.at_level(logging.WARNING, logger='cockpit.backends.t3'):
            result = backend.focus(DisplayTarget(kind='t3', t3_thread_id='th-1'))

        assert result.ok is False
        assert result.note
        assert runner.calls == []
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_a_target_without_a_thread_runs_nothing(self, caplog):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner()
        backend = T3Backend(run=runner, local_environment_id=lambda: 'env-local')

        with caplog.at_level(logging.WARNING, logger='cockpit.backends.t3'):
            result = backend.focus(DisplayTarget(kind='t3', wm_title='t', t3_environment_id='env-1'))

        assert result.ok is False
        assert runner.calls == []
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_a_failing_opener_reports_not_ok_with_a_note(self, caplog):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner(returncode=4, stderr='no handler for t3code')
        backend = T3Backend(run=runner, local_environment_id=_no_local_environment)

        with caplog.at_level(logging.WARNING, logger='cockpit.backends.t3'):
            result = backend.focus(DisplayTarget(kind='t3', t3_thread_id='th-1', t3_environment_id='env-1'))

        assert result.ok is False
        assert result.note
        assert any(r.levelno == logging.WARNING for r in caplog.records)


class TestThreadLink:
    def test_colons_in_a_thread_id_pass_through(self):
        from cockpit.backends.t3 import thread_link

        assert thread_link('env-1', 'mcp:launch:abc') == 't3code://threads/env-1/mcp:launch:abc'

    def test_a_slash_inside_an_id_is_percent_encoded(self):
        from cockpit.backends.t3 import thread_link

        assert thread_link('env-1', 'a/b').endswith('/a%2Fb')
        assert thread_link('e/1', 'th-1') == 't3code://threads/e%2F1/th-1'


class TestT3BackendArrangeOps:
    def test_set_urgency_reorder_and_tile_run_nothing(self):
        from cockpit.backends.base import DisplayTarget, Zone
        from cockpit.backends.t3 import T3Backend

        runner = RecordingRunner()
        backend = T3Backend(run=runner, local_environment_id=lambda: 'env-local')
        target = DisplayTarget(kind='t3', t3_thread_id='th-1')

        backend.set_urgency(target, True)
        backend.set_urgency(target, False)
        backend.reorder([target])
        backend.tile([target], Zone(x=0, y=0, width=100, height=100))

        assert runner.calls == []

    def test_is_alive_follows_whether_the_target_names_a_thread(self):
        from cockpit.backends.base import DisplayTarget
        from cockpit.backends.t3 import T3Backend

        backend = T3Backend(run=RecordingRunner(), local_environment_id=_no_local_environment)

        assert backend.is_alive(DisplayTarget(kind='t3', t3_thread_id='th-1')) is True
        assert backend.is_alive(DisplayTarget(kind='t3')) is False


class TestReadLocalEnvironmentId:
    def test_reads_the_stripped_environment_id(self, tmp_path):
        from cockpit.backends.t3 import read_local_environment_id

        userdata = tmp_path / 'userdata'
        userdata.mkdir()
        (userdata / 'environment-id').write_text(f'{_ENVIRONMENT_ID}\n')

        assert read_local_environment_id({'T3CODE_HOME': str(tmp_path)}) == _ENVIRONMENT_ID

    def test_a_missing_file_reads_none(self, tmp_path):
        from cockpit.backends.t3 import read_local_environment_id

        assert read_local_environment_id({'T3CODE_HOME': str(tmp_path)}) is None

    def test_a_blank_file_reads_none(self, tmp_path):
        from cockpit.backends.t3 import read_local_environment_id

        userdata = tmp_path / 'userdata'
        userdata.mkdir()
        (userdata / 'environment-id').write_text('  \n')

        assert read_local_environment_id({'T3CODE_HOME': str(tmp_path)}) is None


class ExitRecorder:
    """An on_exit listener: records each exit code and signals the first."""

    def __init__(self):
        self.codes: list[int] = []
        self.exited = threading.Event()

    def __call__(self, returncode):
        self.codes.append(returncode)
        self.exited.set()


class TestRunDetached:
    def test_returns_while_the_opener_still_runs_and_reaps_it_later(self, tmp_path):
        from cockpit.backends.t3 import run_detached

        gate = tmp_path / 'gate'
        recorder = ExitRecorder()
        result = run_detached([sys.executable, '-c', _WAIT_FOR_GATE, str(gate)], on_exit=recorder)
        codes_before_the_gate = list(recorder.codes)
        gate.touch()

        assert result.returncode == 0
        assert codes_before_the_gate == []
        assert recorder.exited.wait(30)
        assert recorder.codes == [0]

    def test_an_opener_failing_after_the_handoff_reaches_the_listener(self):
        from cockpit.backends.t3 import run_detached

        recorder = ExitRecorder()
        result = run_detached(['false'], on_exit=recorder)

        assert result.returncode == 0
        assert recorder.exited.wait(30)
        assert recorder.codes == [1]

    def test_a_missing_binary_reports_127_without_raising(self):
        from cockpit.backends.t3 import run_detached

        result = run_detached(['/nonexistent/df-no-such-binary'])

        assert result.returncode == 127
        assert result.stderr
