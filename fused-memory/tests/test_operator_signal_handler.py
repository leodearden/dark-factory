"""Tests for the _install_operator_stop_handler helper and main() exit-code logic
in fused_memory.server.main.

Fix B: differentiate operator-stop (clean exit 0, systemd does not restart)
from cascade-shutdown (exit 1, Restart=on-failure fires) via a module-level
flag set by the SIGTERM/SIGINT handler.
"""

import asyncio
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from starlette.applications import Starlette

import fused_memory.server.main as main_mod
from fused_memory.server.embedded_uvicorn import EmbeddedUvicornServer, embedded_uvicorn_config
from fused_memory.server.main import _install_operator_stop_handler, _make_operator_stop_callback

pytestmark = pytest.mark.medium


@pytest.fixture(autouse=True)
def _reset_operator_flag():
    """Each test starts with _operator_stop_received=False and the SIGTERM/SIGINT
    handlers restored on exit so we don't pollute later tests."""
    main_mod._operator_stop_received = False
    prior_term = signal.getsignal(signal.SIGTERM)
    prior_int = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        main_mod._operator_stop_received = False
        signal.signal(signal.SIGTERM, prior_term)
        signal.signal(signal.SIGINT, prior_int)


class TestInstallOperatorStopHandlerHappyPath:
    def test_install_uses_add_signal_handler_for_sigterm_and_sigint(self):
        """Helper calls loop.add_signal_handler for both SIGTERM and SIGINT."""
        cb = MagicMock()
        mock_loop = MagicMock()

        with patch('asyncio.get_running_loop', return_value=mock_loop):
            _install_operator_stop_handler(cb)

        installed_signals = {
            call.args[0] for call in mock_loop.add_signal_handler.call_args_list
        }
        assert installed_signals == {signal.SIGTERM, signal.SIGINT}

    def test_handler_invocation_sets_flag_and_invokes_callback(self):
        """The captured handler sets _operator_stop_received and invokes the callback."""
        cb = MagicMock()
        mock_loop = MagicMock()

        with patch('asyncio.get_running_loop', return_value=mock_loop):
            _install_operator_stop_handler(cb)

        # Pull the captured handler — it's the same callable for SIGTERM/SIGINT.
        handler = mock_loop.add_signal_handler.call_args_list[0].args[1]
        handler('SIGTERM')

        assert main_mod._operator_stop_received is True
        cb.assert_called_once()


class TestInstallOperatorStopHandlerNoLoop:
    def test_no_running_loop_logs_warning_and_installs_nothing(self):
        cb = MagicMock()
        with patch(
            'asyncio.get_running_loop',
            side_effect=RuntimeError('no running event loop'),
        ), patch(
            'fused_memory.server.main.signal.signal'
        ) as mock_signal, patch(
            'fused_memory.server.main.logger'
        ) as mock_logger:
            _install_operator_stop_handler(cb)

        mock_signal.assert_not_called()
        cb.assert_not_called()
        assert main_mod._operator_stop_received is False
        mock_logger.warning.assert_called_once()


class TestInstallOperatorStopHandlerFallback:
    def test_falls_back_to_signal_signal_on_not_implemented(self):
        """add_signal_handler NotImplementedError (Windows) → use signal.signal."""
        cb = MagicMock()
        mock_loop = MagicMock()
        mock_loop.add_signal_handler.side_effect = NotImplementedError

        with patch('asyncio.get_running_loop', return_value=mock_loop), \
                patch('fused_memory.server.main.signal.signal') as mock_signal:
            _install_operator_stop_handler(cb)

        # Both signals must be installed via signal.signal as fallback.
        installed = {call.args[0] for call in mock_signal.call_args_list}
        assert installed == {signal.SIGTERM, signal.SIGINT}


@pytest.mark.skipif(
    sys.platform == 'win32',
    reason='os.kill SIGTERM/SIGINT semantics differ on Windows',
)
class TestInstallOperatorStopHandlerIntegration:
    """End-to-end: a real SIGTERM/SIGINT delivered via os.kill flips the flag."""

    def test_real_sigterm_sets_operator_flag(self):
        cb_invoked = []

        async def _run() -> None:
            received = asyncio.Event()

            def _cb() -> None:
                cb_invoked.append(True)
                received.set()

            _install_operator_stop_handler(_cb)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(received.wait(), timeout=2.0)

        with asyncio.Runner() as runner:
            runner.run(_run())

        assert main_mod._operator_stop_received is True
        assert cb_invoked == [True]

    def test_real_sigint_sets_operator_flag(self):
        cb_invoked = []

        async def _run() -> None:
            received = asyncio.Event()

            def _cb() -> None:
                cb_invoked.append(True)
                received.set()

            _install_operator_stop_handler(_cb)
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.wait_for(received.wait(), timeout=2.0)

        with asyncio.Runner() as runner:
            runner.run(_run())

        assert main_mod._operator_stop_received is True
        assert cb_invoked == [True]

    def test_two_sigterms_within_milliseconds_do_not_force_exit(self):
        s1 = SimpleNamespace(should_exit=False, force_exit=False)
        s2 = SimpleNamespace(should_exit=False, force_exit=False)
        stop = _make_operator_stop_callback(s1, s2)
        invocations = []

        async def _run() -> None:
            second_received = asyncio.Event()

            def _counting_stop() -> None:
                stop()
                invocations.append(True)
                if len(invocations) == 2:
                    second_received.set()

            _install_operator_stop_handler(_counting_stop)
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
            # noqa: wall-clock-deadline — hang guard on self-delivered signals  # debt: ticket tkt_0RWXHMRTEJ3RQZ46X2R1VMP7HS
            await asyncio.wait_for(second_received.wait(), timeout=2.0)

        with asyncio.Runner() as runner:
            runner.run(_run())

        assert main_mod._operator_stop_received is True
        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is False
        assert s2.force_exit is False


@pytest.mark.skipif(
    sys.platform == 'win32',
    reason='os.kill SIGTERM semantics differ on Windows',
)
class TestOneStopSignalStopsBothServersCleanly:
    """Task 10067: one SIGTERM to a process serving two uvicorn servers is delivered
    to the operator-stop handler once, and each server's shutdown is logged once,
    through main.py's own logging. The real signal goes to a child process, never to
    the pytest worker; the driver serves and tears down through run_server's own
    _serve_primary_and_recon.
    """

    _DRIVER = Path(__file__).with_name('_two_server_operator_stop.py')

    def test_one_sigterm_one_delivery_and_two_logged_shutdowns(self, tmp_path):
        child = subprocess.run(
            [sys.executable, '-I', str(self._DRIVER)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        lines = child.stderr.splitlines()

        assert child.returncode == 0, child.stderr
        assert sum('Received SIGTERM — initiating operator shutdown' in line for line in lines) == 1, child.stderr
        assert not [
            line for line in lines if 'Repeat stop signal' in line or 'Second stop signal' in line
        ], child.stderr
        for shutdown_line in ('Shutting down', 'Application shutdown complete.'):
            assert sum(line.endswith(f' - uvicorn.error - INFO - {shutdown_line}') for line in lines) == 2, (
                child.stderr
            )


class _ScriptedServer(EmbeddedUvicornServer):
    """A server whose serve() runs *serve_behaviour* instead of uvicorn, and which counts its shutdown() calls."""

    def __init__(self, serve_behaviour: Callable[[], Awaitable[None]]) -> None:
        super().__init__(embedded_uvicorn_config(Starlette()))
        self._serve_behaviour = serve_behaviour
        self.shutdown_calls = 0

    async def serve(self, sockets: list[socket.socket] | None = None) -> None:
        await self._serve_behaviour()

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self.shutdown_calls += 1


async def _returns() -> None:
    return None


async def _serves_until_cancelled() -> None:
    await asyncio.get_running_loop().create_future()


async def _fails_to_bind() -> None:
    raise OSError('address already in use')


class TestServePrimaryAndRecon:
    """main.py::_serve_primary_and_recon shuts down only a server whose serve() did not return (task 10067)."""

    @pytest.mark.asyncio
    async def test_a_server_whose_serve_returned_is_not_shut_down_again(self):
        primary, recon = _ScriptedServer(_returns), _ScriptedServer(_returns)

        await main_mod._serve_primary_and_recon(primary, recon, primary_sockets=None)

        assert (primary.shutdown_calls, recon.shutdown_calls) == (0, 0)

    @pytest.mark.asyncio
    async def test_a_failed_serve_cancels_the_other_and_both_are_shut_down(self):
        primary, recon = _ScriptedServer(_fails_to_bind), _ScriptedServer(_serves_until_cancelled)

        with pytest.raises(OSError, match='address already in use'):
            await main_mod._serve_primary_and_recon(primary, recon, primary_sockets=None)

        assert (primary.shutdown_calls, recon.shutdown_calls) == (1, 1)
        assert primary.should_exit and recon.should_exit


class TestMainExitCode:
    """main() must exit 0 when the operator-stop flag is set, exit 1 otherwise.

    Tests use ``patch.object(os, '_exit')`` to capture the exit code without
    actually killing the test process.
    """

    def test_main_exits_0_when_operator_stop_received(self):
        async def _fake_run_server():
            main_mod._operator_stop_received = True

        with patch.object(main_mod, 'run_server', _fake_run_server), \
                patch.object(main_mod, '_acquire_singleton_lock'), \
                patch.object(main_mod, '_cancel_force_exit'), \
                patch.object(main_mod.os, '_exit') as mock_exit:
            main_mod.main()

        mock_exit.assert_called_once_with(0)

    def test_main_exits_1_on_cascade_cancellederror(self):
        async def _fake_run_server():
            raise asyncio.CancelledError

        with patch.object(main_mod, 'run_server', _fake_run_server), \
                patch.object(main_mod, '_acquire_singleton_lock'), \
                patch.object(main_mod, '_cancel_force_exit'), \
                patch.object(main_mod.os, '_exit') as mock_exit:
            main_mod.main()

        mock_exit.assert_called_once_with(1)

    def test_main_exits_1_on_unexpected_exception(self):
        async def _fake_run_server():
            raise RuntimeError('boom')

        with patch.object(main_mod, 'run_server', _fake_run_server), \
                patch.object(main_mod, '_acquire_singleton_lock'), \
                patch.object(main_mod, '_cancel_force_exit'), \
                patch.object(main_mod.os, '_exit') as mock_exit:
            main_mod.main()

        mock_exit.assert_called_once_with(1)

    def test_main_exits_0_on_keyboardinterrupt_pre_handler(self):
        """KeyboardInterrupt before the asyncio signal handler installs counts
        as an operator stop (Ctrl-C in the foreground is operator intent)."""
        async def _fake_run_server():
            raise KeyboardInterrupt

        with patch.object(main_mod, 'run_server', _fake_run_server), \
                patch.object(main_mod, '_acquire_singleton_lock'), \
                patch.object(main_mod, '_cancel_force_exit'), \
                patch.object(main_mod.os, '_exit') as mock_exit:
            main_mod.main()

        mock_exit.assert_called_once_with(0)

    def test_main_exits_1_when_run_server_returns_with_no_signal(self):
        """If run_server returns normally without the operator-stop handler firing
        (shouldn't happen in practice, but defends against a future regression),
        exit 1 — leave systemd to handle restart."""
        async def _fake_run_server():
            return None

        with patch.object(main_mod, 'run_server', _fake_run_server), \
                patch.object(main_mod, '_acquire_singleton_lock'), \
                patch.object(main_mod, '_cancel_force_exit'), \
                patch.object(main_mod.os, '_exit') as mock_exit:
            main_mod.main()

        mock_exit.assert_called_once_with(1)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TestOperatorStopCallbackForceExit:
    """The first stop signal drains; a repeat inside the window is the same stop
    delivered twice (task 9493); a later second signal still forces exit, which
    is uvicorn's deliberate-second-Ctrl-C escape hatch, lost otherwise because
    EmbeddedUvicornServer disables uvicorn's signal capture.

    The policy tests pass an explicit window, so they pin the behaviour rather
    than the production value; the ``default`` tests pin that value.
    """

    _WINDOW = 1.0

    def _make_fake_server(self) -> SimpleNamespace:
        return SimpleNamespace(should_exit=False, force_exit=False)

    def _stop_callback(self, *servers: SimpleNamespace, clock: _FakeClock):
        return _make_operator_stop_callback(
            *servers, clock=clock, repeat_window_secs=self._WINDOW,
        )

    def _signal_at(self, clock: _FakeClock, cb, *times: float) -> None:
        for t in times:
            clock.now = t
            cb()

    def test_first_call_sets_should_exit_but_not_force_exit(self):
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = self._stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0)

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is False
        assert s2.force_exit is False

    @pytest.mark.parametrize('repeat_at', [0.005, 0.999])
    def test_repeat_inside_the_window_still_drains(self, repeat_at):
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = self._stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0, repeat_at)

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is False
        assert s2.force_exit is False

    def test_later_second_signal_forces_exit(self):
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = self._stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0, 1.5)

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is True
        assert s2.force_exit is True

    def test_window_is_measured_from_the_first_signal(self):
        """Repeats must not postpone force-exit indefinitely."""
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = self._stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0, 0.6)
        assert s1.force_exit is False
        assert s2.force_exit is False

        self._signal_at(clock, cb, 1.2)
        assert s1.force_exit is True
        assert s2.force_exit is True

    def test_signal_after_forcing_keeps_force_exit(self):
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = self._stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0, 1.5, 2.0)

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is True
        assert s2.force_exit is True

    def test_default_window_absorbs_the_latest_measured_repeat(self):
        """The measurement is in fused-memory/tests/test_server_shutdown.py's
        module docstring."""
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        clock = _FakeClock()
        cb = _make_operator_stop_callback(s1, s2, clock=clock)

        self._signal_at(clock, cb, 0.0, 1.542)

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is False
        assert s2.force_exit is False

    def test_default_clock_and_window_do_not_force_on_back_to_back_calls(self):
        s1, s2 = self._make_fake_server(), self._make_fake_server()
        cb = _make_operator_stop_callback(s1, s2)

        cb()
        cb()

        assert s1.should_exit is True
        assert s2.should_exit is True
        assert s1.force_exit is False
        assert s2.force_exit is False
