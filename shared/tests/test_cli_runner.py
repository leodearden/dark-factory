"""The public CLI runner contract: ``shared.cli_invoke.run_cli_subprocess``.

Every spawning test drives a REAL child written into ``tmp_path``. The
group-kill tests use a fake that Popen-s a ``sleep 30`` grandchild into its
own process group, so "the group is gone" cannot pass with a leader-only
signal. Each test passes its env explicitly, so no ambient ``DF_AGENT_CPU_*``
prefix applies.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import re
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from shared.cli_invoke import (
    SubprocessResult,
    TranscriptWatch,
    invoke_claude_agent,
    run_cli_subprocess,
)
from shared.proc_group import pid_running, process_group_terminated
from shared.testing_cli_runner import (
    CANNED_CLAUDE_OUTPUT,
    CANNED_CLAUDE_SESSION,
    RecordingRunner,
    canned_claude_result,
    pin_claude_binary,
)
from shared.testing_fake_claude import install_fake_claude_cli

pytestmark = pytest.mark.medium

_STATE_WAIT_SECS = 10.0
_GROUP_GONE_SECS = 10.0
_POLL_STEP_SECS = 0.05
_MAX_YIELDS_TO_SPAWN = 100


def _bare_env(**extra: str) -> dict[str, str]:
    return {'PATH': os.environ['PATH'], **extra}


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(f'#!{sys.executable} -I\n{body}')
    path.chmod(0o755)
    return path


def _echo_fake(tmp_path: Path) -> Path:
    return _write_executable(tmp_path / 'echo-fake', (
        'import sys\n'
        'data = sys.stdin.buffer.read()\n'
        "sys.stdout.write(f'stdout:{len(data)}')\n"
        "sys.stderr.write('stderr-text')\n"
        'sys.exit(3)\n'
    ))


def _grandchild_fake(tmp_path: Path, state_file: Path) -> Path:
    return _write_executable(tmp_path / 'grandchild-fake', (
        'import json, os, subprocess, time\n'
        "child = subprocess.Popen(['sleep', '30'])\n"
        f'state = {str(state_file)!r}\n'
        "tmp = state + '.tmp'\n"
        "with open(tmp, 'w') as f:\n"
        "    json.dump({'pid': os.getpid(), 'grandchild': child.pid}, f)\n"
        'os.replace(tmp, state)\n'
        'time.sleep(30)\n'
    ))


async def _wait_for_state(state_file: Path) -> dict[str, int]:
    deadline = asyncio.get_running_loop().time() + _STATE_WAIT_SECS
    # noqa: wall-clock-deadline — shared/tests cannot import poll_responsive; a generous bound on a real subprocess, not a race  # debt: ticket tkt_0RVCE77JGW0CZGWPSFFZ00REB5
    while not state_file.exists():
        assert asyncio.get_running_loop().time() < deadline, (
            f'the fake never wrote {state_file} within {_STATE_WAIT_SECS}s'
        )
        await asyncio.sleep(_POLL_STEP_SECS)
    return json.loads(state_file.read_text())


def _block_until_state(state_file: Path) -> dict[str, int]:
    """``_wait_for_state`` without yielding.

    It holds the loop thread, so a spawn in flight cannot connect its pipes
    while the fake starts: what load does to the loop by accident.
    """
    deadline = time.monotonic() + _STATE_WAIT_SECS
    while not state_file.exists():
        assert time.monotonic() < deadline, (
            f'the fake never wrote {state_file} within {_STATE_WAIT_SECS}s'
        )
        time.sleep(_POLL_STEP_SECS)
    return json.loads(state_file.read_text())


async def _group_terminated_within(pgid: int) -> bool:
    deadline = asyncio.get_running_loop().time() + _GROUP_GONE_SECS
    # noqa: wall-clock-deadline — shared/tests cannot import poll_responsive; a generous bound on a real subprocess, not a race  # debt: ticket tkt_0RVCE77JGW0CZGWPSFFZ00REB5
    while asyncio.get_running_loop().time() < deadline:
        if process_group_terminated(pgid):
            return True
        await asyncio.sleep(_POLL_STEP_SECS)
    return process_group_terminated(pgid)


def _kill_leftover_group(state_file: Path) -> None:
    if not state_file.exists():
        return
    pgid = json.loads(state_file.read_text())['pid']
    if not process_group_terminated(pgid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)


class TestWrapArgv:
    async def test_wrap_is_applied_once_before_spawn(self, tmp_path: Path) -> None:
        fake = install_fake_claude_cli(tmp_path, ['out'])

        result = await run_cli_subprocess(
            ['inner', 'x'], tmp_path, _bare_env(),
            backend='claude', model='m', timeout_seconds=30.0,
            wrap_argv=lambda argv: [str(fake.executable), 'WRAPPED', *argv],
        )

        assert fake.recorded_argv() == [['WRAPPED', 'inner', 'x']]
        assert result.stdout == 'out'

    async def test_a_raising_wrap_propagates_and_spawns_nothing(self, tmp_path: Path) -> None:
        fake = install_fake_claude_cli(tmp_path, ['out'])

        def refuse(argv: list[str]) -> list[str]:
            raise RuntimeError('wrap refused')

        with pytest.raises(RuntimeError, match='wrap refused'):
            await run_cli_subprocess(
                [str(fake.executable)], tmp_path, _bare_env(),
                backend='claude', model='m', stdin_data=b'payload', wrap_argv=refuse,
            )

        assert fake.recorded_argv() == []


class TestNegativeBounds:
    """A negative watchdog bound fails before anything is spawned.

    Enforced only at the kill site, it would raise after the watchdog had
    cancelled its reader but before it terminated the group, leaving an
    orphaned CLI behind.
    """

    @pytest.mark.parametrize(
        'build, bound',
        [
            pytest.param(
                lambda: TranscriptWatch(startup_grace_secs=-450.0), 'startup_grace_secs',
                id='startup_grace_secs',
            ),
            pytest.param(
                lambda: TranscriptWatch(working_idle_secs=-450.0), 'working_idle_secs',
                id='working_idle_secs',
            ),
            pytest.param(
                lambda: TranscriptWatch(absolute_cap_secs=-450.0), 'absolute_cap_secs',
                id='absolute_cap_secs',
            ),
        ],
    )
    def test_transcript_watch_rejects_a_negative_bound(
        self, build: Callable[[], TranscriptWatch], bound: str,
    ) -> None:
        with pytest.raises(ValueError, match=rf'{bound}.*-450\.0'):
            build()

    async def test_a_negative_timeout_raises_and_spawns_nothing(self, tmp_path: Path) -> None:
        fake = install_fake_claude_cli(tmp_path, ['out'])

        with pytest.raises(ValueError, match=r'timeout_seconds.*-1\.0'):
            await run_cli_subprocess(
                [str(fake.executable)], tmp_path, _bare_env(),
                backend='claude', model='m', timeout_seconds=-1.0,
                transcript=TranscriptWatch(),
            )

        assert fake.recorded_argv() == []


class TestFlatArm:
    @pytest.mark.timeout(30)
    async def test_normal_exit_result_carries_only_the_process_fields(
        self, tmp_path: Path,
    ) -> None:
        env = _bare_env(DF_AGENT_CPU_NICE='5')

        result = await run_cli_subprocess(
            [str(_echo_fake(tmp_path))], tmp_path, env,
            backend='codex', model='m', timeout_seconds=30.0, stdin_data=b'hello',
        )

        assert result == SubprocessResult(
            stdout='stdout:5', stderr='stderr-text', returncode=3,
            duration_ms=result.duration_ms,
        )
        assert env['DF_AGENT_CPU_NICE'] == '5'

    @pytest.mark.timeout(30)
    async def test_timeout_kills_the_whole_group_with_the_flat_result(
        self, tmp_path: Path,
    ) -> None:
        state_file = tmp_path / 'state.json'
        try:
            result = await run_cli_subprocess(
                [str(_grandchild_fake(tmp_path, state_file))], tmp_path, _bare_env(),
                backend='pi', model='m', timeout_seconds=2.0,
            )
            state = json.loads(state_file.read_text())

            assert result == SubprocessResult(
                stdout='',
                stderr=result.stderr,
                returncode=1,
                duration_ms=result.duration_ms,
                timed_out=True,
            )
            assert re.fullmatch(
                r'Process killed after \d+\.\ds: role_ceiling timeout \(bound=2\.0s\) \(SIGTERM\+SIGKILL\)',
                result.stderr,
            ), result.stderr
            assert await _group_terminated_within(state['pid'])
            assert not pid_running(state['grandchild'])
        finally:
            _kill_leftover_group(state_file)


class TestCancellation:
    @pytest.mark.timeout(30)
    async def test_cancel_reaps_the_whole_group(self, tmp_path: Path) -> None:
        state_file = tmp_path / 'state.json'
        try:
            task = asyncio.ensure_future(run_cli_subprocess(
                [str(_grandchild_fake(tmp_path, state_file))], tmp_path, _bare_env(),
                backend='codex', model='m', timeout_seconds=30.0,
            ))
            state = await _wait_for_state(state_file)

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert await _group_terminated_within(state['pid'])
            assert not pid_running(state['grandchild'])
        finally:
            _kill_leftover_group(state_file)

    @pytest.mark.timeout(30)
    async def test_cancel_mid_spawn_reaps_the_whole_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A cancel landing after the fork but before create_subprocess_exec
        returns still kills the whole group, promptly.

        The group is judged while the call is still in flight: a surviving
        member holds the call's pipes open, so awaiting first would hang
        rather than fail.
        """
        real_spawn = asyncio.create_subprocess_exec
        entered: list[tuple[Any, ...]] = []
        spawned: list[asyncio.subprocess.Process] = []

        async def recording_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            entered.append(args)
            spawned.append(await real_spawn(*args, **kwargs))
            return spawned[-1]

        monkeypatch.setattr(asyncio, 'create_subprocess_exec', recording_spawn)
        state_file = tmp_path / 'state.json'
        task = asyncio.ensure_future(run_cli_subprocess(
            [str(_grandchild_fake(tmp_path, state_file))], tmp_path, _bare_env(),
            backend='codex', model='m', timeout_seconds=30.0,
        ))
        try:
            for _ in range(_MAX_YIELDS_TO_SPAWN):
                if entered:
                    break
                await asyncio.sleep(0)
            if not entered:
                pytest.fail(
                    f'run_cli_subprocess never reached create_subprocess_exec within '
                    f'{_MAX_YIELDS_TO_SPAWN} loop yields; the harness is broken, which '
                    'says nothing either way about process-group containment.',
                    pytrace=False,
                )
            state = _block_until_state(state_file)
            assert not spawned, (
                'create_subprocess_exec returned before the cancel: asyncio connected '
                "the child's pipes ahead of this poll, so the test no longer reaches "
                'the mid-spawn window'
            )
            task.cancel()

            assert await _group_terminated_within(state['pid']), (
                f"process group {state['pid']} survived a run_cli_subprocess "
                'cancelled mid-spawn'
            )
            assert not pid_running(state['grandchild'])
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            _kill_leftover_group(state_file)
            task.cancel()

    async def test_cancel_during_timeout_kill_still_reaps_group(self, tmp_path: Path) -> None:
        """A cancel landing inside the flat timeout's group kill retries the kill.

        Fully mocked: the fake terminate_process_group hangs on its first call,
        so the test synchronises on "the task is suspended inside the kill"
        without guessing at a sleep duration.
        """
        proc = MagicMock()
        proc.pid = 12345
        proc.communicate = AsyncMock(side_effect=TimeoutError)
        proc.wait = AsyncMock()
        proc.returncode = None

        async def fake_exec(*args: Any, **kwargs: Any) -> MagicMock:
            return proc

        calls: list[tuple[tuple, dict]] = []
        entered = asyncio.Event()
        hang_forever = asyncio.Event()

        async def fake_terminate_process_group(*args: Any, **kwargs: Any) -> None:
            calls.append((args, kwargs))
            if len(calls) == 1:
                entered.set()
                await hang_forever.wait()

        with (
            patch('shared.cli_invoke.asyncio.create_subprocess_exec', side_effect=fake_exec),
            patch(
                'shared.cli_invoke.terminate_process_group',
                side_effect=fake_terminate_process_group,
            ),
        ):
            task = asyncio.ensure_future(run_cli_subprocess(
                ['fake'], tmp_path, {}, backend='codex', model='m', timeout_seconds=0.01,
            ))
            # noqa: wall-clock-deadline — shared/tests cannot import wait_responsive; a hang guard on a patched in-process barrier  # debt: ticket tkt_0RVCE77JGW0CZGWPSFFZ00REB5
            await asyncio.wait_for(entered.wait(), timeout=5)

            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert len(calls) == 2, calls
        second_args, second_kwargs = calls[1]
        assert second_args[1] == 12345, calls[1]
        assert second_kwargs.get('grace_secs') == 5.0, calls[1]


def test_subprocess_result_is_frozen() -> None:
    result = SubprocessResult(stdout='', stderr='', returncode=0, duration_ms=0)

    with pytest.raises(dataclasses.FrozenInstanceError):
        mutable: Any = result
        mutable.returncode = 1


@pytest.fixture
def pinned_claude(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    return pin_claude_binary(monkeypatch, tmp_path)


class TestInvokeClaudeAgentRunnerSeam:
    async def _invoke(
        self, tmp_path: Path, runner: RecordingRunner, **overrides: Any,
    ):
        kwargs: dict[str, Any] = {
            'prompt': 'p',
            'system_prompt': 's',
            'cwd': tmp_path,
            'session_id': 's1',
            'config_dir': tmp_path,
            'startup_grace_secs': 7.0,
            'working_idle_secs': 60.0,
            'absolute_cap_secs': 600.0,
            'timeout_seconds': 30.0,
            'runner': runner,
        }
        kwargs.update(overrides)
        return await invoke_claude_agent(**kwargs)

    async def test_the_runner_receives_the_unwrapped_argv_and_the_spawn_contract(
        self, tmp_path: Path, pinned_claude: str,
    ) -> None:
        runner = RecordingRunner(canned_claude_result())

        def wrap(argv: list[str]) -> list[str]:
            return ['SANDBOX', *argv]

        result = await self._invoke(tmp_path, runner, sandbox_wrap=wrap)

        [spawn] = runner.calls
        kw = spawn.kw
        assert spawn.cmd[0] == pinned_claude
        assert kw['wrap_argv'] is wrap
        assert kw['backend'] == 'claude'
        assert kw['stdin_data'] == b'p'
        assert kw['timeout_seconds'] == 30.0
        assert kw['transcript'] == TranscriptWatch(
            session_id='s1', config_dir=tmp_path, startup_grace_secs=7.0,
            working_idle_secs=60.0, absolute_cap_secs=600.0,
        )
        assert result.output == CANNED_CLAUDE_OUTPUT
        assert result.session_id == CANNED_CLAUDE_SESSION

    async def test_resume_session_id_is_the_watched_transcript(
        self, tmp_path: Path, pinned_claude: str,
    ) -> None:
        runner = RecordingRunner(canned_claude_result())

        await self._invoke(tmp_path, runner, resume_session_id='r1')

        [spawn] = runner.calls
        assert spawn.kw['transcript'].session_id == 'r1'
        assert spawn.kw['wrap_argv'] is None

    async def test_a_timed_out_runner_result_reaches_the_agent_result(
        self, tmp_path: Path, pinned_claude: str,
    ) -> None:
        runner = RecordingRunner(dataclasses.replace(canned_claude_result(), timed_out=True))

        result = await self._invoke(tmp_path, runner)

        assert result.timed_out is True
