"""The un-chained mark survives an orchestrator restart (task 11047).

A red deep-chain tip marks its owner and every link, so each verifies alone
before it can be batched again. The mark is persisted under the project's data
directory, so a worker built after a restart over the same data directory and
event journal still dispatches every marked request without members. The row
runs a first lane until the red tip has been followed by a solo verify, ends
it, then runs a second lane over the same scene and resubmits the same tasks.
Their solo verdicts end the marks on disk too, so a third lane chains a
resubmission again.

The first process ends either killed or gracefully stopped. A graceful stop
resolves every live request with the shutdown outcome, which is no verdict, so
it leaves the marks exactly as a kill does.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from _merge_lane_fakes import TreeKeyedVerifier, healthy_verify_clock, make_lane
from _orch_helpers import MERGE_RESULT_TIMEOUT
from test_merge_queue_deep_reservation import (
    _deep,
    _requests,
    _running,
    _Scene,
    _scene,
    _until,
)
from test_merge_queue_deep_unchained_mark import (
    _chain_items,
    _high,
    _outcome,
    _resubmission,
    _verdict,
)

from orchestrator.merge_lane import MergeLane, MergeRequest
from orchestrator.verify import VerifyResult

pytestmark = [pytest.mark.asyncio, pytest.mark.medium]

_MARKED = ('S', 'F1', 'F2', 'F3')

ProcessEnd = Callable[[MergeLane, asyncio.Task[None]], Awaitable[None]]


async def _killed(lane: MergeLane, run: asyncio.Task[None]) -> None:
    """The process dies: run() is cancelled and nothing is resolved."""
    run.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await run


async def _stopped(lane: MergeLane, run: asyncio.Task[None]) -> None:
    """The process restarts gracefully: stop() resolves every live request."""
    await lane.stop()
    await asyncio.wait_for(run, MERGE_RESULT_TIMEOUT)


class _SoloVerifiesHang(TreeKeyedVerifier):
    """A red tip verifies; a verify of one member alone never returns."""

    def __init__(self) -> None:
        super().__init__(_verdict)
        self.solo_entered = asyncio.Event()

    async def run_scoped(
        self, worktree: Path, config: Any, module_configs: list[Any],
        task_files: list[str] | None = None, **options: Any,
    ) -> VerifyResult:
        files = frozenset(p.name for p in Path(worktree).glob('*.txt'))
        if len(files) == 1:
            self.solo_entered.set()
            await asyncio.Event().wait()
        return await super().run_scoped(worktree, config, module_configs, task_files, **options)


class TestMarksSurviveARestart:
    @pytest.mark.parametrize('end', [
        pytest.param(_killed, id='killed'),
        pytest.param(_stopped, id='stopped'),
    ])
    async def test_marked_requests_dispatch_alone_after_a_restart_until_their_verdict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: ProcessEnd,
    ) -> None:
        """S, F1, F2 and F3 ride a red four-item tip, so all four are marked;
        the first process ends, killed or gracefully stopped, while the solo
        verifies are under way. A lane built afterwards, over the same data
        directory and event journal, is handed the same four tasks with G1-G3
        chainable behind them. Each marked task still dispatches alone. S's
        solo verdict ends its mark, so a third lane chains S's resubmission
        with H1."""
        scene = _scene(tmp_path, monkeypatch, merge_deep=_deep(6))
        first = {
            'S': await _high(scene, 'S'), 'F1': await _high(scene, 'F1'),
            **await _requests(scene, 'F2', 'F3'),
        }
        before = _SoloVerifiesHang()
        await _first_process_ends_while_verifying_alone(
            scene, before, [first[name] for name in _MARKED], end,
        )
        assert _chain_items(scene, 'S')[0] == 4, 'the red tip carried all four members'

        verified_before = {name: len(_chain_items(scene, name)) for name in _MARKED}
        await _run_process(scene, {
            **{name: _resubmission(scene, first[name]) for name in _MARKED},
            **await _requests(scene, 'G1', 'G2', 'G3'),
        })
        for name in _MARKED:
            after = _chain_items(scene, name)[verified_before[name]:]
            assert after and set(after) == {1}, (
                f'{name} was batched again after the restart: {after}'
            )

        s_verified = len(_chain_items(scene, 'S'))
        await _run_process(scene, {
            'S': _resubmission(scene, first['S']), **await _requests(scene, 'H1'),
        })
        assert _chain_items(scene, 'S')[s_verified] == 2, (
            "S's applied verdict ended its mark on disk, so a later start chains H1"
        )


async def _first_process_ends_while_verifying_alone(
    scene: _Scene, verifier: _SoloVerifiesHang, requests: list[MergeRequest],
    end: ProcessEnd,
) -> None:
    """Run a lane until a marked member verifies alone, then *end* it."""
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        scene.git_ops, queue, verifier=verifier, clock=healthy_verify_clock(),
        speculation_depth=2, remote_runners=[], event_store=scene.events,
    )
    run = asyncio.create_task(lane.run())
    for request in requests:
        queue.put_nowait(request)
    try:
        await _until(verifier.solo_entered.is_set, label='a marked member verifying alone')
    finally:
        await end(lane, run)


async def _run_process(scene: _Scene, requests: dict[str, MergeRequest]) -> None:
    """Put *requests* in order on a fresh lane over *scene*; wait until each resolves."""
    async with _running(
        scene, verifier=TreeKeyedVerifier(_verdict), remotes=[], speculation_depth=2,
    ) as run:
        run.put(*requests.values())
        for name, request in requests.items():
            await _outcome(request, name)
