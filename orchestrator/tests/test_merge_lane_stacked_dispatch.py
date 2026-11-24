"""What a verify dispatched beside another in-flight verify is built on (task 11002).

Live merger and verifier loops over a real tmp git repo, two hosts: head A
verifies on the remote 'head-host', held there, while the request under test
verifies on 'local'. Containment is read by git ancestry in the worktree the
local verify was handed, independently of the lane's own containment
predicate. Every other observation is public: request futures,
``snapshot()``, the recorded events and escalations.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import seed_repo
from _merge_lane_fakes import (
    FakeRemoteRunner,
    FakeVerifier,
    RecordingEscalations,
    VerifyScript,
    branch_merge_request,
    delegates_to,
    fails,
    hangs_until,
    healthy_verify_clock,
    lane_scene_config,
    lane_state,
    make_lane,
    passes,
    raises,
    running_lane,
    slot_states,
)
from _merge_worker_drive import make_merge_request
from _orch_helpers import MERGE_GATE_BARRIER_TIMEOUT, wait_responsive

from orchestrator.config import GitConfig, MergeDeepConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps, MergeResult, MergeVerifyLeaseHeld
from orchestrator.merge_lane import MergeLane, MergeRequest
from orchestrator.merge_lane.verify_base_detector import VERIFY_BASE_DIVERGENCE_SENTINEL
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.asyncio

_GIT = GitConfig(
    main_branch='main', branch_prefix='task/', worktree_dir='.worktrees',
    push_after_advance=False,
)
_HEAD_HOST = 'head-host'
_GREEN = passes().result
_BUILT_AWAITING_A_HOST = frozenset({'awaiting_verify', 'awaiting_host'})


class _RecordingEvents(EventStore):
    """An event store that also keeps every row it writes, in order."""

    def __init__(self, db_path: Path, run_id: str) -> None:
        super().__init__(db_path, run_id)
        self.rows: list[tuple[EventType, dict[str, Any]]] = []

    def emit(self, event_type: EventType, **fields: Any) -> int | None:
        self.rows.append((event_type, fields))
        return super().emit(event_type, **fields)

    def of(self, event_type: EventType, task_id: str) -> list[dict[str, Any]]:
        return [
            fields for kind, fields in self.rows
            if kind is event_type and fields.get('task_id') == task_id
        ]


class _ScriptsPerTask(FakeVerifier):
    """A local verifier that plays each task's scripts in order, then passes."""

    def __init__(self, per_task: Mapping[str, Iterable[VerifyScript]]) -> None:
        super().__init__()
        self.per_task = {task: collections.deque(scripts) for task, scripts in per_task.items()}

    def next_script(self, task_id: str | None) -> VerifyScript:
        queued = self.per_task.get(task_id or '')
        if queued:
            return queued.popleft()
        return super().next_script(task_id)

    def worktree_of(self, task_id: str) -> Path:
        """The worktree *task_id*'s latest local verify was handed."""
        return [call.worktree for call in self.verify_calls if call.task_id == task_id][-1]


class _ScriptedHeadHost(FakeRemoteRunner):
    """The remote 'head-host': each verify plays the next of *scripts*, and
    once they run out a verify holds until *release* and passes, as
    FakeRemoteRunner's does."""

    def __init__(
        self, release: asyncio.Event, entered: asyncio.Event, scripts: Iterable[VerifyScript],
    ) -> None:
        super().__init__(_HEAD_HOST, release=release, entered=entered)
        self.scripts = collections.deque(scripts)

    async def run_merge_verify(self, merge_sha: str, spec: Any) -> VerifyResult:
        if not self.scripts:
            return await super().run_merge_verify(merge_sha, spec)
        script = self.scripts.popleft()
        self.calls.append(merge_sha)
        self.live = True
        try:
            if script.entered is not None:
                script.entered.set()
            if script.release is not None:
                await script.release.wait()
            return script.result
        finally:
            self.live = False


class _MergeCountingGitOps(GitOps):
    """A real GitOps that counts the lane's merges per branch."""

    def __init__(self, config: GitConfig, project_root: Path) -> None:
        super().__init__(config, project_root)
        self.merges: collections.Counter[str] = collections.Counter()

    async def merge_to_main(
        self, worktree: Path, branch: str, base_sha: str | None = None,
    ) -> MergeResult:
        self.merges[branch] += 1
        return await super().merge_to_main(worktree, branch, base_sha)

    def merges_since(self, before: Mapping[str, int]) -> dict[str, int]:
        return {
            branch: count - before.get(branch, 0)
            for branch, count in self.merges.items() if count > before.get(branch, 0)
        }


@dataclasses.dataclass(frozen=True)
class _Scene:
    git_ops: _MergeCountingGitOps
    config: OrchestratorConfig
    events: _RecordingEvents
    escalations: RecordingEscalations

    @property
    def repo(self) -> Path:
        return self.git_ops.project_root

    async def request(self, task_id: str, *, filename: str | None = None) -> MergeRequest:
        return await branch_merge_request(
            self.git_ops, self.config, task_id, filename=filename or f'{task_id}.txt',
        )

    async def empty_request(self, task_id: str) -> MergeRequest:
        """A request whose branch carries no work, so it is found already merged."""
        worktree = (await self.git_ops.create_worktree(task_id)).path
        return make_merge_request(
            task_id, f'{self.config.git.branch_prefix}{task_id}', worktree, self.config,
        )


def _scene(tmp_path: Path) -> _Scene:
    repo = seed_repo(tmp_path / 'repo')
    config = lane_scene_config(
        repo, _GIT, verify_host_policy='prefer_remote', verify_cross_check_remote_green=False,
        merge_deep=MergeDeepConfig(chain_cap=0), verify_cold_preprovision_command='',
    )
    assert config.merge_deep.chain_cap == 0, (
        f'the operational yaml switched deep chains on in the scene: {config.merge_deep!r}'
    )
    return _Scene(
        git_ops=_MergeCountingGitOps(_GIT, repo),
        config=config,
        events=_RecordingEvents(tmp_path / 'events.db', 'stacked-dispatch'),
        escalations=RecordingEscalations(),
    )


async def _git(cwd: Path, *args: str) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        'git', *args, cwd=cwd,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await proc.communicate()
    assert proc.returncode is not None
    return proc.returncode, stdout.decode().strip()


async def _rev(cwd: Path, rev: str) -> str:
    rc, sha = await _git(cwd, 'rev-parse', rev)
    assert rc == 0, f'git rev-parse {rev} exited {rc} in {cwd}'
    return sha


async def _contains(git_ops: GitOps, worktree: Path, commit: str) -> bool:
    """Whether *worktree*'s HEAD has *commit* in its ancestry."""
    answer = await git_ops.is_ancestor_checked(commit, await _rev(worktree, 'HEAD'))
    assert answer is not None, f'git could not relate {commit[:8]} to HEAD in {worktree}'
    return answer


def _records_head(heads: dict[str, str], task_id: str, verdict: VerifyScript) -> VerifyScript:
    """A local verify that records its worktree's HEAD, then ends as *verdict*."""
    async def verify(worktree: Path, *args: Any, **options: Any) -> VerifyResult:
        heads[task_id] = await _rev(worktree, 'HEAD')
        return verdict.result
    return delegates_to(verify)


async def _entered(event: asyncio.Event, label: str) -> None:
    await wait_responsive(event.wait(), timeout=MERGE_GATE_BARRIER_TIMEOUT, label=label)


async def _until(holds: Callable[[], bool], label: str) -> None:
    """Wait until *holds* reads true of public lane state, re-reading it on
    every turn of the event loop rather than after a real-time sleep."""
    async def poll() -> None:
        while not holds():
            await asyncio.sleep(0)
    await wait_responsive(poll(), timeout=MERGE_GATE_BARRIER_TIMEOUT, label=label)


@dataclasses.dataclass
class _Run:
    """A running two-host lane; the remote holds each verify until ``release_a``."""

    scene: _Scene
    lane: MergeLane
    queue: asyncio.Queue[Any]
    local: _ScriptsPerTask
    remote: _ScriptedHeadHost
    release_a: asyncio.Event
    a_entered: asyncio.Event

    def put(self, req: MergeRequest) -> None:
        self.queue.put_nowait(req)

    async def head_verifying(self, head: MergeRequest) -> str:
        """Submit *head*, wait until the remote verifies it, and return its merge commit."""
        self.put(head)
        await _entered(self.a_entered, f'{head.task_id} verifying on the remote')
        return self.remote.calls[0]

    def divergence_alarms(self) -> list[Any]:
        return [
            esc for esc in self.scene.escalations.filed
            if esc.task_id == VERIFY_BASE_DIVERGENCE_SENTINEL
        ]

    def assert_accounting_clean(self) -> None:
        """Sampled while the lane runs: both audits answer [] once it has stopped."""
        assert self.lane.speculation_accounting_violations() == []
        assert self.lane.worktree_ledger_violations() == []

    async def anchor_reason(self, task_id: str, release: asyncio.Event) -> object:
        """Release *task_id*'s held verify; the base decision its merge_verify row names."""
        release.set()
        await _until(
            lambda: bool(self.scene.events.of(EventType.merge_verify, task_id)),
            f"{task_id}'s merge_verify row",
        )
        return self.scene.events.of(EventType.merge_verify, task_id)[-1]['data'].get('anchor_reason')


@contextlib.asynccontextmanager
async def _running(
    scene: _Scene, local: _ScriptsPerTask, *gates: asyncio.Event,
    head_verdict: VerifyResult = _GREEN,
    remote_after_head: Sequence[VerifyScript] = (),
) -> AsyncIterator[_Run]:
    """A running lane at speculation depth 3; every one of *gates* is
    released before the lane stops, whatever the body did.

    The remote's first verify, the head's, ends as *head_verdict* once
    ``release_a`` is set; its next ones play *remote_after_head*.
    """
    release_a, a_entered = asyncio.Event(), asyncio.Event()
    remote = _ScriptedHeadHost(release_a, a_entered, [
        VerifyScript(result=head_verdict, release=release_a, entered=a_entered),
        *remote_after_head,
    ])
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        scene.git_ops, queue, verifier=local, clock=healthy_verify_clock(),
        speculation_depth=3, remote_runners=[remote],
        event_store=scene.events, escalation_queue=scene.escalations,
    )
    async with running_lane(lane):
        try:
            yield _Run(scene, lane, queue, local, remote, release_a, a_entered)
        finally:
            for gate in (release_a, *gates):
                gate.set()


class TestAFollowerVoidedAtDispatchRestacksOnTheLiveHead:
    """Task test 1, producer 1: a follower built on a requeued neighbour's
    commit is voided at its dispatch and re-merged onto the head still
    verifying, not onto main."""

    async def test_the_replacement_holds_the_head_and_names_the_live_tip(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        a, b, c = [await scene.request(name) for name in 'ABC']
        b_entered, release_b = asyncio.Event(), asyncio.Event()
        c_entered, release_c = asyncio.Event(), asyncio.Event()
        lane_held = raises(MergeVerifyLeaseHeld(scene.repo / '_merge-verify', 4242))
        local = _ScriptsPerTask({
            'B': [dataclasses.replace(lane_held, release=release_b, entered=b_entered)],
            'C': [hangs_until(release_c, entered=c_entered)],
        })
        async with _running(scene, local, release_b, release_c) as run:
            a_commit = await run.head_verifying(a)
            run.put(b)
            await _entered(b_entered, 'B verifying on local behind A')
            run.put(c)
            await _until(
                lambda: lane_state(run.lane, c.request_id) in _BUILT_AWAITING_A_HOST,
                "C built on B's commit and waiting for a host",
            )

            release_b.set()
            await _entered(c_entered, "C's replacement verifying on local")

            assert await _contains(scene.git_ops, local.worktree_of('C'), a_commit), (
                "C's replacement was not built on A's live commit"
            )
            voids = [row['data'] for row in scene.events.of(EventType.verdict_voided, 'C')]
            assert [void['point'] for void in voids] == ['dispatch'], voids
            assert voids[0]['anchor_reason'] == 'live_tip', voids
            assert run.divergence_alarms() == []
            run.assert_accounting_clean()


class TestAHeadFailureCascadeRestacksItsFollowersInOrder:
    """Task test 2: when the head fails, the cascade parks its dead-chained
    followers with their permits, so each re-anchors at its own dispatch, in
    order. F1 lands on main, and F2 stacks on F1's replacement instead of
    being re-merged onto main in the cascade and again at its dispatch."""

    async def test_the_second_follower_holds_the_first_followers_replacement(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        a, f1, f2 = [await scene.request(name) for name in ('A', 'F1', 'F2')]
        main_before = await _rev(scene.repo, 'main')
        f2_entered, release_f2 = asyncio.Event(), asyncio.Event()
        f2_again, release_f2_again = asyncio.Event(), asyncio.Event()
        f1_again, release_f1_again = asyncio.Event(), asyncio.Event()
        local = _ScriptsPerTask({'F2': [
            hangs_until(release_f2, entered=f2_entered),
            hangs_until(release_f2_again, entered=f2_again),
        ]})
        async with _running(
            scene, local, release_f2, release_f2_again, release_f1_again,
            head_verdict=fails(category='test_failure', summary='A red').result,
            remote_after_head=[hangs_until(release_f1_again, entered=f1_again)],
        ) as run:
            await run.head_verifying(a)
            run.put(f1)
            await _until(
                lambda: bool(scene.events.of(EventType.merge_verify, 'F1')),
                "F1's green verdict recorded behind A",
            )
            run.put(f2)
            await _entered(f2_entered, 'F2 verifying on local, stacked on F1')
            merged_before = dict(scene.git_ops.merges)

            run.release_a.set()
            await _entered(f1_again, "F1's replacement verifying on the remote")
            await _entered(f2_again, "F2's replacement verifying on local")

            f1_replacement = run.remote.calls[1]
            assert await _rev(scene.repo, f'{f1_replacement}^1') == main_before, (
                "F1's replacement was not built on main"
            )
            assert await _contains(scene.git_ops, local.worktree_of('F2'), f1_replacement), (
                "F2's replacement was not built on F1's replacement"
            )
            assert scene.git_ops.merges_since(merged_before) == {'task/F1': 1, 'task/F2': 1}
            voids = {
                task: [
                    (row['data']['point'], row['data']['anchor_reason'])
                    for row in scene.events.of(EventType.verdict_voided, task)
                ]
                for task in ('F1', 'F2')
            }
            assert voids == {'F1': [('dispatch', 'no_tip')], 'F2': [('dispatch', 'live_tip')]}
            run.assert_accounting_clean()


class TestAFreshRequestAfterADivertedConflictStacksOnTheLiveHead:
    """Task test 4: a request that conflicts with the head is diverted, and
    the next fresh request still stacks on the head.

    A request conflicting with the frozen tip never reaches the merger: the
    η suffix bounce (orchestrator/suffix_graph.py::SuffixConflictTracker.
    bounce_conflicting_suffix_items) diverts it first. The fresh dequeue
    after it is offered the live tip by task 10851's fresh_dequeue_offer, so
    this scene is a lane pin and forces no dispatch-time re-merge.
    """

    async def test_the_fresh_request_holds_the_head(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        a = await scene.request('A', filename='shared.txt')
        c = await scene.request('C', filename='shared.txt')
        n = await scene.request('N')
        n_entered, release_n = asyncio.Event(), asyncio.Event()
        local = _ScriptsPerTask({'N': [hangs_until(release_n, entered=n_entered)]})
        async with _running(scene, local, release_n) as run:
            a_commit = await run.head_verifying(a)
            run.put(c)
            c_outcome = await wait_responsive(c.result, label='C diverted')
            assert c_outcome.status != 'done', c_outcome

            run.put(n)
            await _entered(n_entered, 'N verifying on local')

            assert await _contains(scene.git_ops, local.worktree_of('N'), a_commit), (
                "N was not built on A's live commit"
            )
            assert run.divergence_alarms() == []
            run.assert_accounting_clean()
            assert await run.anchor_reason('N', release_n) == 'live_tip'


class TestAFreshRequestWalksBackPastARedNeighbour:
    """Requirement (c): with the newest frontier entry red but not yet
    finalized, a fresh request stacks on the older live head, and the
    verify-base detector accepts that base.

    The merger still holds B's commit as its pending base after merging B,
    and the next dequeue attaches to it while B's request is unresolved
    (merge_lane/speculation_controller.py::SpeculationController.on_dequeue).
    Y, a branch with no work of its own, consumes that pending base and
    builds nothing, so N's base is the base policy's own choice.
    """

    async def test_the_fresh_request_holds_the_head_and_not_the_red_entry(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        a, b, n = [await scene.request(name) for name in 'ABN']
        y = await scene.empty_request('Y')
        heads: dict[str, str] = {}
        n_entered, release_n = asyncio.Event(), asyncio.Event()
        local = _ScriptsPerTask({
            'B': [_records_head(heads, 'B', fails(category='test_failure', summary='B red'))],
            'N': [hangs_until(release_n, entered=n_entered)],
        })
        async with _running(scene, local, release_n) as run:
            a_commit = await run.head_verifying(a)
            run.put(b)
            await _until(
                lambda: 'B' in heads and slot_states(run.lane).get('local') == 'free',
                "B's red verdict recorded and the local host freed",
            )
            run.put(y)
            await _until(
                lambda: bool(scene.events.of(EventType.merge_dequeued, 'Y')),
                "Y dequeued onto the merger's pending base",
            )

            run.put(n)
            await _entered(n_entered, 'N verifying on local')

            n_tree = local.worktree_of('N')
            assert await _contains(scene.git_ops, n_tree, a_commit), "N was not built on A's live commit"
            assert not await _contains(scene.git_ops, n_tree, heads['B']), "N was built on B's red commit"
            assert run.divergence_alarms() == []
            run.assert_accounting_clean()
            assert await run.anchor_reason('N', release_n) == 'live_tip'


class TestAMergeWithNothingInFlightIsBuiltOnMain:
    """Task test 7: with no verify in flight there is no tip to stack on."""

    async def test_it_is_built_on_main_and_never_discarded(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        x = await scene.request('X')
        main_before = await _rev(scene.repo, 'main')
        async with _running(scene, _ScriptsPerTask({})) as run:
            x_commit = await run.head_verifying(x)

            assert await _rev(scene.repo, f'{x_commit}^1') == main_before
            assert scene.events.of(EventType.speculative_discard, 'X') == []
            run.assert_accounting_clean()
            run.release_a.set()
            landed = await wait_responsive(x.result, timeout=MERGE_GATE_BARRIER_TIMEOUT, label='X landed')
            assert landed.status == 'done', landed
            assert await run.anchor_reason('X', run.release_a) == 'no_tip'
