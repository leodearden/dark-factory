"""``invoke_with_cap_retry``'s ``on_session_start`` callback (task 4802).

The callback tells the caller that an attempt is about to start, and which
session it runs. A caller that records "an invocation is in flight" (the
orchestrator's agent-session sidecar) can then do so only once an attempt
holds a slot, so a call parked in the usage gate leaves nothing behind.

The session an attempt runs is ``resume_session_id or session_id`` at dispatch
time, the same precedence ``build_claude_argv`` gives ``--resume`` over
``--session-id``. Fresh retries regenerate ``session_id`` and cap hits re-arm
``resume_session_id``, so the id is read per attempt.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from shared.cli_invoke import (
    AgentResult,
    SubprocessResult,
    invoke_with_cap_retry,
    parse_claude_output,
)
from shared.config_dir import TaskConfigDir
from shared.invocation_outcome import CLI_INPUT_REQUIRED_MARKERS
from shared.testing import make_gate_mock
from shared.testing_parking_gate import make_parking_gate_mock
from shared.testing_resume_rejection import measured_resume_rejection

_SLEEP_PATCH = 'shared.cli_invoke.asyncio.sleep'

_PROMPT = 'the original prompt'


def _ok() -> AgentResult:
    return AgentResult(success=True, output='done', cost_usd=0.5, turns=3, duration_ms=9_000)


def _capped(session_id: str) -> AgentResult:
    return AgentResult(success=False, output='usage limit', cost_usd=0.5, session_id=session_id)


def _cli_input_rejected() -> AgentResult:
    """A pre-turn CLI rejection: the one retry the gate-less fast path makes."""
    return parse_claude_output(SubprocessResult(
        stdout='',
        stderr=f'Error: {CLI_INPUT_REQUIRED_MARKERS[0]}\n',
        returncode=1,
        duration_ms=2_100,
    ))


def _write_progressed_transcript(base: Path, session_id: str) -> None:
    records = [
        {'type': 'user', 'content': 'hi'},
        {
            'type': 'assistant',
            'message': {
                'role': 'assistant',
                'content': [
                    {'type': 'tool_use', 'name': 'Read', 'input': {'file_path': '/tmp/x.py'}},
                ],
            },
        },
    ]
    slug_dir = base / 'projects' / 'myproject'
    slug_dir.mkdir(parents=True, exist_ok=True)
    (slug_dir / f'{session_id}.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in records) + '\n',
    )


class _Recorder:
    """One ordered log of ('start', sid) callbacks and ('invoke', kwargs) dispatches."""

    def __init__(self, *results: AgentResult) -> None:
        self.events: list[tuple[str, Any]] = []
        self._results = list(results)
        self.invoke_fn = AsyncMock(side_effect=self._invoke)

    def on_session_start(self, session_id: str) -> None:
        self.events.append(('start', session_id))

    async def _invoke(self, **kwargs: Any) -> AgentResult:
        self.events.append(('invoke', dict(kwargs)))
        return self._results.pop(0)

    @property
    def starts(self) -> list[str]:
        return [sid for kind, sid in self.events if kind == 'start']

    @property
    def invokes(self) -> list[dict]:
        return [kw for kind, kw in self.events if kind == 'invoke']


def _assert_each_dispatch_announced_its_session(events: list[tuple[str, Any]]) -> None:
    for i, (kind, kwargs) in enumerate(events):
        if kind != 'invoke':
            continue
        assert i > 0, 'a dispatch was not preceded by an on_session_start call'
        prev_kind, prev_sid = events[i - 1]
        assert prev_kind == 'start', events
        assert prev_sid == (kwargs.get('resume_session_id') or kwargs.get('session_id'))


@pytest.mark.asyncio
class TestOnSessionStart:
    async def test_fresh_call_announces_its_session_before_the_dispatch(self):
        rec = _Recorder(_ok())

        await invoke_with_cap_retry(
            make_gate_mock(), 'lbl-fresh', invoke_fn=rec.invoke_fn,
            on_session_start=rec.on_session_start, prompt=_PROMPT, session_id='s1',
        )

        assert rec.starts == ['s1']
        assert [kind for kind, _ in rec.events] == ['start', 'invoke']

    async def test_a_call_parked_in_the_gate_never_announces_a_session(self):
        rec = _Recorder(_ok())
        gate, parked = make_parking_gate_mock()

        call = asyncio.create_task(invoke_with_cap_retry(
            gate, 'lbl-parked', invoke_fn=rec.invoke_fn,
            on_session_start=rec.on_session_start, prompt=_PROMPT, session_id='s1',
        ))
        await parked.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

        assert rec.events == []
        rec.invoke_fn.assert_not_awaited()

    async def test_a_fresh_retry_announces_the_regenerated_session(self):
        rec = _Recorder(measured_resume_rejection('r1'), _ok())

        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            await invoke_with_cap_retry(
                make_gate_mock(), 'lbl-rejected', invoke_fn=rec.invoke_fn,
                on_session_start=rec.on_session_start, prompt=_PROMPT,
                resume_session_id='r1', session_id='s1',
            )

        first, retry = rec.invokes
        assert rec.starts == ['r1', retry['session_id']]
        assert retry['session_id'] != 's1'
        assert not retry.get('resume_session_id')
        _assert_each_dispatch_announced_its_session(rec.events)

    async def test_a_cap_hit_resume_announces_the_resumed_session(self, tmp_path):
        config_dir = TaskConfigDir('session-start', base_dir=tmp_path)
        _write_progressed_transcript(config_dir.path, 'capped-sess')
        rec = _Recorder(_capped('capped-sess'), _ok())
        gate = make_gate_mock(
            account_count=2,
            before_invoke=AsyncMock(side_effect=['tok-0', 'tok-1']),
            detect_cap_hit=MagicMock(side_effect=[True, False]),
        )

        with patch(_SLEEP_PATCH, new_callable=AsyncMock):
            await invoke_with_cap_retry(
                gate, 'lbl-cap', config_dir=config_dir, invoke_fn=rec.invoke_fn,
                on_session_start=rec.on_session_start, prompt=_PROMPT, session_id='s1',
            )

        _, resumed = rec.invokes
        assert resumed['resume_session_id'] == 'capped-sess'
        assert rec.starts == ['s1', 'capped-sess']
        _assert_each_dispatch_announced_its_session(rec.events)

    async def test_the_gateless_fast_path_announces_every_attempt(self):
        rec = _Recorder(_cli_input_rejected(), _ok())

        await invoke_with_cap_retry(
            None, 'lbl-fast-path', invoke_fn=rec.invoke_fn,
            on_session_start=rec.on_session_start, prompt=_PROMPT, session_id='s1',
        )

        first, retry = rec.invokes
        assert rec.starts == ['s1', retry['session_id']]
        assert retry['session_id'] != 's1'
        _assert_each_dispatch_announced_its_session(rec.events)

    async def test_an_attempt_with_no_session_id_is_not_announced(self):
        rec = _Recorder(_ok())

        result = await invoke_with_cap_retry(
            make_gate_mock(), 'lbl-no-session', invoke_fn=rec.invoke_fn,
            on_session_start=rec.on_session_start, prompt=_PROMPT,
        )

        assert result.success is True
        assert rec.starts == []
        rec.invoke_fn.assert_awaited_once()
        assert 'on_session_start' not in rec.invokes[0]

    async def test_a_raising_callback_fails_the_call_before_its_dispatch(self):
        rec = _Recorder(_ok())
        gate = make_gate_mock()

        def _refuse(_session_id: str) -> None:
            raise OSError('sidecar write failed')

        with pytest.raises(OSError, match='sidecar write failed'):
            await invoke_with_cap_retry(
                gate, 'lbl-raises', invoke_fn=rec.invoke_fn,
                on_session_start=_refuse, prompt=_PROMPT, session_id='s1',
            )

        rec.invoke_fn.assert_not_awaited()
        gate.release_probe_slot.assert_called_once_with('tok')
