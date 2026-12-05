"""How a docs-lane request lands: verified alone on the main tip, landed through its own CAS (task 10996).

``docs_landing.land_docs_request`` is driven through a recording ``DocsLandingPorts``
whose merge is a real merge worktree on a seeded repo, so the gate decision reads
real git. The last classes drive the same landing through a real running lane with
two verify hosts, submitting through the intake chokepoint.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merge_lane_fakes import FakeRemoteRunner, FakeVerifier, VerifyScript, delegates_to, passes
from _merge_worker_drive import HEAVY_BARRIER_TEST_TIMEOUT
from _narrow_gate_fixtures import (
    REGISTERED_MODULE,
    SOURCE,
    NarrowGateRecorder,
    scene_config_with_registry,
)
from _orch_helpers import wait_responsive
from _poll_responsive import poll_responsive
from _recording_event_store import _RecordingEventStore
from _reverify_gate_fixtures import GIT_CONFIG, git, merge_request

from orchestrator.config import MergeDeepConfig, OrchestratorConfig, VerifyHostPolicy
from orchestrator.event_store import EventType
from orchestrator.git_ops import AdvanceOutcome, GitOps
from orchestrator.merge_lane import MergeLane, MergeOutcome, intake
from orchestrator.merge_lane.docs_landing import (
    DocsAbandoned,
    DocsHeld,
    DocsMerge,
    DocsReturned,
    DocsSettled,
    land_docs_request,
)
from orchestrator.merge_lane.reverify_gate_decision import DecidedGate
from orchestrator.merge_lane.types import Decided, MergeRequest
from orchestrator.narrow_gate_class import MergeGateResolution, MissReason
from orchestrator.narrow_gate_config import NarrowMergeGateConfig
from orchestrator.verify_runner import HostLease

pytestmark = [pytest.mark.asyncio, pytest.mark.medium]

TASK_ID = 'docs-10996'
_SEED = RepoSeed(
    files=(('README.md', '# Test\n'), ('docs/a.md', 'a\n'), *REGISTERED_MODULE.items()),
    message='Initial commit',
)
_DOCS_PATHS = ['docs/**', '*.md']
_DOCS_CHANGE = {'docs/a.md': 'reworded\n'}
_LEASE = HostLease(name='local', runner=object(), is_local=True)

Advance = Callable[[DocsMerge, str], Awaitable[AdvanceOutcome]]


def _commit(root: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    git(root, 'add', '--', *files)
    git(root, 'commit', '-m', message)
    return git(root, 'rev-parse', 'HEAD')


def _advanced(merge: DocsMerge, _expected_main: str) -> Awaitable[AdvanceOutcome]:
    async def answer() -> AdvanceOutcome:
        return AdvanceOutcome('advanced', advanced_sha=merge.merge_sha)
    return answer()


@dataclasses.dataclass
class _Ports:
    """A recording ``DocsLandingPorts``: a real merge on *repo*, every other port scripted."""

    repo: Path
    git_ops: GitOps
    branch_change: dict[str, str] = dataclasses.field(default_factory=lambda: dict(_DOCS_CHANGE))
    verdicts: list[MergeOutcome | None] = dataclasses.field(default_factory=list)
    advances: list[Advance] = dataclasses.field(default_factory=list)
    decided: Decided | None = None
    abandon: bool = False
    stall_verify: bool = False
    halt_after: str | None = None
    halt_after_nth: int = 1
    calls: list[tuple[Any, ...]] = dataclasses.field(default_factory=list)
    merges: list[DocsMerge] = dataclasses.field(default_factory=list)

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]

    async def lease_local_host(self) -> HostLease:
        self.calls.append(('lease_local_host',))
        return _LEASE

    async def release_host(self, lease: HostLease) -> None:
        self.calls.append(('release_host', lease))

    async def main_sha(self) -> str:
        sha = git(self.repo, 'rev-parse', 'main')
        self.calls.append(('main_sha', sha))
        return sha

    async def merge_onto(self, req: MergeRequest, main_sha: str) -> DocsMerge | Decided:
        self.calls.append(('merge_onto', main_sha))
        if self.decided is not None:
            return self.decided
        branch_wt = (await self.git_ops.create_worktree(req.task_id)).path
        _commit(branch_wt, self.branch_change, 'branch change')
        merged = await self.git_ops.merge_to_main(branch_wt, req.task_id)
        assert merged.success and merged.merge_worktree is not None, merged
        merge = DocsMerge(
            merge_wt=merged.merge_worktree, merge_sha=git(merged.merge_worktree, 'rev-parse', 'HEAD'),
            base_sha=main_sha,
        )
        self.merges.append(merge)
        return merge

    async def verify(
        self, req: MergeRequest, merge: DocsMerge, lease: HostLease, gate: DecidedGate,
    ) -> MergeOutcome | None:
        self.calls.append(('verify', merge.merge_sha, gate, lease))
        if self.stall_verify:
            await asyncio.Event().wait()
        return self.verdicts.pop(0) if self.verdicts else None

    async def advance(self, req: MergeRequest, merge: DocsMerge, expected_main: str) -> AdvanceOutcome:
        self.calls.append(('advance', merge.merge_sha, expected_main))
        step = self.advances.pop(0) if self.advances else _advanced
        return await step(merge, expected_main)

    async def settle(self, req: MergeRequest, merge: DocsMerge, advance: AdvanceOutcome) -> MergeOutcome:
        self.calls.append(('settle', merge.merge_sha, advance.result))
        return MergeOutcome('done', merge_sha=advance.advanced_sha)

    async def discard(self, merge: DocsMerge) -> None:
        self.calls.append(('discard', merge.merge_sha))
        if merge.merge_wt.exists():
            await self.git_ops.cleanup_merge_worktree(merge.merge_wt)

    def abandoned(self, req: MergeRequest) -> bool:
        return self.abandon

    def halted(self) -> bool:
        return self.halt_after is not None and self.names().count(self.halt_after) >= self.halt_after_nth

    def rebase_after_main_moves(self, drift: dict[str, str]) -> Advance:
        """An advance that finds main moved by *drift* and parks the merge rebased onto it."""
        async def rebased(merge: DocsMerge, expected_main: str) -> AdvanceOutcome:
            moved = _commit(self.repo, drift, 'main moves')
            git(merge.merge_wt, 'rebase', moved)
            return AdvanceOutcome(
                'rebased_pending_reverify', advanced_sha=git(merge.merge_wt, 'rev-parse', 'HEAD'),
                rebased_from=expected_main, rebased_onto=moved,
            )
        return rebased

    def rebase_gaining(self, drift: dict[str, str], extra: dict[str, str]) -> Advance:
        """An advance that rebases the merge onto main moved by *drift*, whose rebased tree also gains *extra*."""
        async def rebased(merge: DocsMerge, expected_main: str) -> AdvanceOutcome:
            moved = _commit(self.repo, drift, 'main moves')
            git(merge.merge_wt, 'rebase', moved)
            return AdvanceOutcome(
                'rebased_pending_reverify', advanced_sha=_commit(merge.merge_wt, extra, 'rebase gains'),
                rebased_from=expected_main, rebased_onto=moved,
            )
        return rebased

    def lost_cas(self) -> Advance:
        async def lost(_merge: DocsMerge, _expected_main: str) -> AdvanceOutcome:
            return AdvanceOutcome('cas_failed')
        return lost


@dataclasses.dataclass
class _Scene:
    tmp_path: Path
    repo: Path
    git_ops: GitOps

    def config(self, *, enabled: bool = True, **fields: Any) -> OrchestratorConfig:
        gate = NarrowMergeGateConfig(enabled=enabled, reverify_docs_delta=True, docs_paths=_DOCS_PATHS)
        config = scene_config_with_registry(
            self.tmp_path / 'dark-factory-orchestrator.yaml', self.repo, GIT_CONFIG, narrow_merge_gate=gate,
            **fields,
        )
        assert config.narrow_merge_gate == gate
        assert all(getattr(config, key) == value for key, value in fields.items())
        return config

    def request(self, *, enabled: bool = True) -> MergeRequest:
        return merge_request(self.config(enabled=enabled), TASK_ID, self.repo)

    def ports(self, **fields: Any) -> _Ports:
        return _Ports(repo=self.repo, git_ops=self.git_ops, **fields)


@pytest.fixture
def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Scene:
    repo = seed_repo(tmp_path / 'repo', _SEED)
    monkeypatch.setenv('ORCH_PROJECT_ROOT', str(repo))
    return _Scene(tmp_path=tmp_path, repo=repo, git_ops=GitOps(GIT_CONFIG, repo))


def _verified_gates(ports: _Ports) -> list[DecidedGate]:
    return [call[2] for call in ports.calls if call[0] == 'verify']


class TestADocsOnlyRequestLandsOnTheMainTip:

    async def test_it_is_verified_with_the_docs_gate_and_advanced_once(self, scene: _Scene) -> None:
        ports = scene.ports()
        main = git(scene.repo, 'rev-parse', 'main')

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        assert result == DocsSettled(MergeOutcome('done', merge_sha=merge.merge_sha))
        assert ports.names() == [
            'lease_local_host', 'main_sha', 'merge_onto', 'verify', 'advance', 'settle', 'release_host',
        ]
        assert ports.calls[2] == ('merge_onto', main)
        [gate] = _verified_gates(ports)
        assert gate.decision.resolution is MergeGateResolution.DOCS
        assert (gate.base_sha, gate.decided_by) == (main, 'docs_lane')
        assert ports.calls[4] == ('advance', merge.merge_sha, main)
        assert ports.calls[-1] == ('release_host', _LEASE)

    async def test_a_merge_the_queue_decides_settles_as_decided_with_no_verify(self, scene: _Scene) -> None:
        ports = scene.ports(decided=Decided(MergeOutcome('already_merged')))

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsSettled(MergeOutcome('already_merged'))
        assert ports.names() == ['lease_local_host', 'main_sha', 'merge_onto', 'release_host']

    async def test_a_red_docs_verify_settles_red_with_no_advance(self, scene: _Scene) -> None:
        red = MergeOutcome('blocked', reason='docs checks failed')
        ports = scene.ports(verdicts=[red])

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsSettled(red)
        assert 'advance' not in ports.names()
        assert ports.names()[-1] == 'release_host'


class TestItFailsClosedToTheNormalLane:

    async def test_a_merge_whose_real_delta_carries_code_is_returned(self, scene: _Scene) -> None:
        ports = scene.ports(branch_change={**_DOCS_CHANGE, SOURCE: '"""Module."""\nx = 2\n'})

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert isinstance(result, DocsReturned)
        assert result.miss.reason in {MissReason.NOT_ALLOWLISTED, MissReason.CODE_CHANGED}
        assert {'verify', 'advance'}.isdisjoint(ports.names())
        assert 'discard' in ports.names() and ports.names()[-1] == 'release_host'
        assert not ports.merges[0].merge_wt.exists()

    async def test_a_comments_only_merge_is_returned(self, scene: _Scene) -> None:
        ports = scene.ports(branch_change={SOURCE: '"""Module."""\nx = 1  # why\n'})

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert isinstance(result, DocsReturned)
        assert (result.miss.reason, result.miss.path) == (MissReason.NOT_ALLOWLISTED, SOURCE)
        assert 'verify' not in ports.names()

    async def test_a_gate_switched_off_since_intake_returns_it_as_disabled(self, scene: _Scene) -> None:
        ports = scene.ports()

        result = await land_docs_request(ports, scene.request(enabled=False), max_cas_retries=3)

        assert isinstance(result, DocsReturned) and result.miss.reason is MissReason.DISABLED
        assert {'verify', 'advance'}.isdisjoint(ports.names())


class TestItsOwnCasLoop:

    async def test_a_main_moved_by_docs_re_decides_and_re_verifies_the_rebased_tree(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.rebase_after_main_moves({'docs/n.md': 'n\n'})]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        first, second = [call for call in ports.calls if call[0] == 'advance']
        rebased_sha, rebased_onto = second[1], second[2]
        assert rebased_sha != merge.merge_sha and rebased_onto == git(scene.repo, 'rev-parse', 'main')
        verified = [call[1] for call in ports.calls if call[0] == 'verify']
        assert verified == [merge.merge_sha, rebased_sha]
        assert all(gate.decision.resolution is MergeGateResolution.DOCS for gate in _verified_gates(ports))
        assert result == DocsSettled(MergeOutcome('done', merge_sha=rebased_sha))
        assert first == ('advance', merge.merge_sha, merge.base_sha)
        assert _verified_gates(ports)[1].base_sha == rebased_onto

    async def test_a_main_moved_by_code_re_decides_against_the_new_tip_and_lands(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.rebase_after_main_moves({'pkg/src/pkg/other.py': 'y = 1\n'})]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        rebased_onto = git(scene.repo, 'rev-parse', 'main')
        first, second = [call for call in ports.calls if call[0] == 'advance']
        rebased_sha = second[1]
        assert result == DocsSettled(MergeOutcome('done', merge_sha=rebased_sha))
        assert [call[1] for call in ports.calls if call[0] == 'verify'] == [merge.merge_sha, rebased_sha]
        gates = _verified_gates(ports)
        assert [(gate.decision.resolution, gate.decided_by) for gate in gates] == [
            (MergeGateResolution.DOCS, 'docs_lane'), (MergeGateResolution.DOCS, 'docs_lane'),
        ]
        assert gates[1].base_sha == rebased_onto
        assert (first[2], second[2]) == (merge.base_sha, rebased_onto)

    async def test_a_rebased_tree_whose_own_change_is_not_docs_only_is_returned(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.rebase_gaining({'docs/n.md': 'n\n'}, {'pkg/src/pkg/extra.py': 'z = 1\n'})]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert isinstance(result, DocsReturned)
        assert result.miss.reason in {MissReason.NOT_ALLOWLISTED, MissReason.CODE_CHANGED}
        assert ports.names().count('verify') == 1
        assert 'settle' not in ports.names()
        assert 'discard' in ports.names() and ports.names()[-1] == 'release_host'

    async def test_a_lost_cas_retries_the_same_candidate_then_blocks(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.lost_cas() for _ in range(3)]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=2)

        [merge] = ports.merges
        advances = [call for call in ports.calls if call[0] == 'advance']
        assert [call[1] for call in advances] == [merge.merge_sha] * 3
        assert ports.names().count('main_sha') == 3
        assert isinstance(result, DocsSettled) and result.outcome.status == 'blocked'
        assert 'cas_failed' in (result.outcome.reason or '')
        assert 'settle' not in ports.names()

    async def test_a_lost_cas_then_a_won_one_lands(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.lost_cas()]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=2)

        assert isinstance(result, DocsSettled) and result.outcome.status == 'done'
        assert ports.names().count('advance') == 2

    async def test_an_abandoned_request_is_discarded_before_the_advance(self, scene: _Scene) -> None:
        ports = scene.ports(abandon=True)

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsAbandoned()
        assert 'advance' not in ports.names()
        assert 'discard' in ports.names() and ports.names()[-1] == 'release_host'


class TestALandingThatRaisesDiscardsItsMerge:

    async def test_an_advance_that_raises_discards_the_merge_and_releases_the_host(self, scene: _Scene) -> None:
        async def raises(_merge: DocsMerge, _expected_main: str) -> AdvanceOutcome:
            raise RuntimeError('advance raised')
        ports = scene.ports()
        ports.advances = [ports.rebase_after_main_moves({'docs/n.md': 'n\n'}), raises]

        with pytest.raises(RuntimeError, match='advance raised'):
            await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        assert ports.names()[-2:] == ['discard', 'release_host']
        assert not merge.merge_wt.exists()

    async def test_a_landing_cancelled_during_its_verify_discards_the_merge(self, scene: _Scene) -> None:
        ports = scene.ports(stall_verify=True)
        landing = asyncio.ensure_future(land_docs_request(ports, scene.request(), max_cas_retries=3))
        await poll_responsive(lambda: 'verify' in ports.names(), timeout=_SETTLE_SECS, label='the verify to start')

        landing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await landing

        [merge] = ports.merges
        assert ports.names()[-2:] == ['discard', 'release_host']
        assert not merge.merge_wt.exists()


class TestAHaltHoldsTheLanding:

    async def test_a_halt_once_the_host_is_granted_holds_it_before_any_git_work(self, scene: _Scene) -> None:
        ports = scene.ports(halt_after='lease_local_host')

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsHeld()
        assert ports.names() == ['lease_local_host', 'release_host']

    async def test_a_halt_after_the_merge_holds_it_before_the_verify(self, scene: _Scene) -> None:
        ports = scene.ports(halt_after='merge_onto')

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        assert result == DocsHeld()
        assert 'verify' not in ports.names()
        assert ('discard', merge.merge_sha) in ports.calls and ports.names()[-1] == 'release_host'
        assert not merge.merge_wt.exists()

    async def test_a_halt_during_the_verify_holds_it_before_the_advance(self, scene: _Scene) -> None:
        ports = scene.ports(halt_after='verify')

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsHeld()
        assert 'advance' not in ports.names()
        assert 'discard' in ports.names() and ports.names()[-1] == 'release_host'

    async def test_a_halt_during_the_rebased_verify_holds_it_before_the_second_advance(self, scene: _Scene) -> None:
        ports = scene.ports(halt_after='verify', halt_after_nth=2)
        ports.advances = [ports.rebase_after_main_moves({'docs/n.md': 'n\n'})]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        [merge] = ports.merges
        rebased_sha = [call[1] for call in ports.calls if call[0] == 'verify'][1]
        assert result == DocsHeld()
        assert ports.names().count('advance') == 1
        assert ('discard', rebased_sha) in ports.calls and ports.names()[-1] == 'release_host'
        assert not merge.merge_wt.exists()

    async def test_an_abandon_wins_over_a_halt(self, scene: _Scene) -> None:
        ports = scene.ports(abandon=True, halt_after='verify')

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsAbandoned()
        assert 'advance' not in ports.names()


# ── through the real worker ─────────────────────────────────────────────────

_SETTLE_SECS = 30.0
_CODE_CHANGE = {'pkg/src/pkg/added.py': 'added = 1\n'}


@dataclasses.dataclass
class _Lane:
    """A running lane on the scene's repo: local plus one remote host held until *remote_release*, every request submitted through the intake."""

    lane: MergeLane
    queue: asyncio.Queue[MergeRequest]
    repo: Path
    git_ops: GitOps
    config: OrchestratorConfig
    store: _RecordingEventStore
    recorder: NarrowGateRecorder
    remote_release: asyncio.Event

    async def submit(self, task_id: str, files: dict[str, str]) -> MergeRequest:
        worktree = (await self.git_ops.create_worktree(task_id)).path
        _commit(worktree, files, f'task {task_id}')
        req = merge_request(self.config, task_id, worktree)
        await intake.enqueue_merge_request(self.queue, req, self.store)
        return req

    def rows(self, kind: EventType, req: MergeRequest) -> list[dict[str, Any]]:
        return [
            record['data'] for name, record in self.store.events
            if name == str(kind) and record['task_id'] == req.task_id
        ]

    def state_of(self, req: MergeRequest) -> str | None:
        states = [e['state'] for e in self.lane.snapshot()['entries'] if e['request_id'] == req.request_id]
        return states[0] if states else None

    def chained_ids(self) -> list[str]:
        return [req.request_id for req in self.lane.chain_snapshot()]

    async def outcome(self, req: MergeRequest) -> MergeOutcome:
        return await wait_responsive(req.result, timeout=_SETTLE_SECS, label=f'{req.task_id} outcome')

    async def docs_waiting_for_a_host(self) -> tuple[MergeRequest, MergeRequest, MergeRequest]:
        """Code requests A (local) and B (remote) verifying, held, and docs-only D waiting for the local host."""
        req_a = await self.submit('dl-a', _CODE_CHANGE)
        await poll_responsive(lambda: self.state_of(req_a) == 'verifying', timeout=_SETTLE_SECS, label='A to verify')
        req_b = await self.submit('dl-b', {'pkg/src/pkg/second.py': 'second = 1\n'})
        await poll_responsive(lambda: self.state_of(req_b) == 'verifying', timeout=_SETTLE_SECS, label='B to verify')
        req_d = await self.submit('dl-d', _DOCS_CHANGE)
        assert req_d.lane == 'docs'
        await poll_responsive(
            lambda: self.state_of(req_d) == 'awaiting_host', timeout=_SETTLE_SECS, label='D to wait for a host',
        )
        return req_a, req_b, req_d

    async def held_back(self, req: MergeRequest) -> None:
        """Wait until *req*'s landing ends: requeued, or (wrongly) settled."""
        await poll_responsive(
            lambda: req.result.done() or self.state_of(req) in {'queued', 'lane_buffered'},
            timeout=_SETTLE_SECS, label=f'{req.task_id} held back',
        )

    def docs_lane_gates(self, req: MergeRequest) -> list[dict[str, Any]]:
        return [row for row in self.rows(EventType.merge_gate_resolution, req) if row['decided_by'] == 'docs_lane']


@contextlib.asynccontextmanager
async def _running_lane(
    scene: _Scene, *, enabled: bool = True, held: dict[str, asyncio.Event] | None = None,
    verify_host_policy: VerifyHostPolicy = 'prefer_local', **lane_options: Any,
) -> AsyncIterator[_Lane]:
    """The lane running over *scene*'s repo; each task in *held* verifies locally only once its event is set.

    *lane_options* go to the ``MergeLane`` constructor.
    """
    recorder = NarrowGateRecorder()
    held = held or {}
    verifier = FakeVerifier(delegates_to(recorder), scripts={
        task_id: VerifyScript(result=passes().result, release=release, delegate=recorder)
        for task_id, release in held.items()
    })
    remote_release = asyncio.Event()
    remote = FakeRemoteRunner('remote-docs-lane', release=remote_release)
    store = _RecordingEventStore()
    queue: asyncio.Queue[MergeRequest] = asyncio.Queue()
    lane = MergeLane(
        scene.git_ops, queue, verifier=verifier, event_store=store, remote_runners=[remote], **lane_options,
    )
    config = scene.config(
        enabled=enabled, merge_deep=MergeDeepConfig(chain_cap=0), merge_verify_breadth='full',
    ).model_copy(update={'verify_host_policy': verify_host_policy})
    running = asyncio.ensure_future(lane.run())
    try:
        yield _Lane(lane, queue, scene.repo, scene.git_ops, config, store, recorder, remote_release)
    finally:
        remote_release.set()
        for release in held.values():
            release.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(lane.stop(), timeout=_SETTLE_SECS)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestADocsLaneRequestLandsPastAVerifyingCodeRequest:

    async def test_it_lands_first_and_the_code_request_clears_the_docs_delta_gate(self, scene: _Scene) -> None:
        async with _running_lane(scene, verify_host_policy='prefer_remote') as run:
            req_a = await run.submit('dl-a', _CODE_CHANGE)
            await poll_responsive(lambda: run.state_of(req_a) == 'verifying', timeout=_SETTLE_SECS, label='A to verify')
            req_d = await run.submit('dl-d', _DOCS_CHANGE)
            assert req_d.lane == 'docs'

            outcome_d = await run.outcome(req_d)

            assert outcome_d.status == 'done', outcome_d
            assert not req_a.result.done()
            assert git(run.repo, 'rev-parse', 'main') == outcome_d.merge_sha
            [gate] = run.rows(EventType.merge_gate_resolution, req_d)
            assert (gate['resolution'], gate['decided'], gate['decided_by']) == ('docs_gate', 'docs_gate', 'docs_lane')

            run.remote_release.set()
            outcome_a = await run.outcome(req_a)

        assert outcome_a.status == 'done', outcome_a
        [a_gate] = run.rows(EventType.merge_reverify_gate, req_a)
        assert (a_gate['reason'], a_gate['full_gate']) == ('docs_delta', False), a_gate
        assert [row['lane'] for row in run.rows(EventType.merge_dequeued, req_d)] == ['docs']


@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestADocsLaneRequestWhoseMergeIsNotDocsOnlyIsReturned:

    async def test_it_goes_back_to_the_normal_lane_at_its_age_and_lands_there(self, scene: _Scene) -> None:
        async with _running_lane(scene) as run:
            run.lane.halt_admission('hold the docs request until its branch gains code')
            req_d = await run.submit('dl-d', _DOCS_CHANGE)
            assert req_d.lane == 'docs'
            first_enqueued_at = req_d.first_enqueued_at
            _commit(req_d.worktree, {SOURCE: '"""Module."""\nx = 2\n'}, 'code after intake')
            run.lane.resume_admission()

            outcome = await run.outcome(req_d)

        assert outcome.status == 'done', outcome
        [returned] = run.rows(EventType.merge_docs_lane_returned, req_d)
        assert returned['request_id'] == req_d.request_id
        assert returned['reason'] in {str(MissReason.NOT_ALLOWLISTED), str(MissReason.CODE_CHANGED)}
        assert [row['lane'] for row in run.rows(EventType.merge_dequeued, req_d)] == ['docs', 'normal']
        assert len(run.rows(EventType.merge_queued, req_d)) == 1
        assert (req_d.lane, req_d.first_enqueued_at) == ('normal', first_enqueued_at)
        assert 'docs_lane' not in [row['decided_by'] for row in run.rows(EventType.merge_gate_resolution, req_d)]


@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestADocsLaneRequestIsNeverAChainLink:

    async def test_it_is_never_chained_nor_stacked_on(self, scene: _Scene) -> None:
        async with _running_lane(scene) as run:
            run.lane.halt_admission('buffer both requests')
            req_d = await run.submit('dl-d', _DOCS_CHANGE)
            req_b = await run.submit('dl-b', _CODE_CHANGE)
            await poll_responsive(lambda: req_b.request_id in run.chained_ids(), timeout=_SETTLE_SECS, label='B to be buffered')
            await poll_responsive(lambda: run.state_of(req_d) is not None, timeout=_SETTLE_SECS, label='D to be buffered')

            chained = run.chained_ids()
            run.lane.resume_admission()
            outcome_d = await run.outcome(req_d)
            outcome_b = await run.outcome(req_b)

        assert req_d.request_id not in chained
        assert (outcome_d.status, outcome_b.status) == ('done', 'done')
        stacked_on = [row['base_sha'] for row in run.rows(EventType.speculative_merge, req_b)]
        assert outcome_d.merge_sha not in stacked_on


@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestWithTheNarrowGateOffThereIsNoDocsLane:

    async def test_a_docs_only_request_takes_the_normal_path(self, scene: _Scene) -> None:
        async with _running_lane(scene, enabled=False) as run:
            req_a = await run.submit('dl-a', _CODE_CHANGE)
            req_d = await run.submit('dl-d', _DOCS_CHANGE)
            assert req_d.lane == 'normal'
            outcomes = [await run.outcome(req_a), await run.outcome(req_d)]

        assert [outcome.status for outcome in outcomes] == ['done', 'done']
        assert [row['lane'] for row in run.rows(EventType.merge_dequeued, req_d)] == ['normal']
        assert run.rows(EventType.merge_docs_lane_returned, req_d) == []
        assert run.rows(EventType.merge_gate_resolution, req_d) == []


_RELEASES = ('dl-a', 'dl-b')
#: Two speculation permits, so the merger still picks D while A verifies and B verifies stacked on it.
_TWO_IN_FLIGHT = 2


@pytest.mark.timeout(HEAVY_BARRIER_TEST_TIMEOUT)
class TestAHaltHoldsADocsLandingWaitingForAHost:

    async def test_an_operator_halt_sends_it_back_to_the_docs_lane_with_main_unmoved(self, scene: _Scene) -> None:
        held = {task_id: asyncio.Event() for task_id in _RELEASES}
        async with _running_lane(scene, held=held, speculation_depth=_TWO_IN_FLIGHT) as run:
            seed = git(run.repo, 'rev-parse', 'main')
            _req_a, _req_b, req_d = await run.docs_waiting_for_a_host()

            run.lane.operator_halt('main broke')
            await run.held_back(req_d)

            assert not req_d.result.done()
            assert req_d.lane == 'docs'
            assert git(run.repo, 'rev-parse', 'main') == seed
            assert run.docs_lane_gates(req_d) == []

            run.lane.unhalt_all_lanes('main fixed')
            for release in (*held.values(), run.remote_release):
                release.set()
            outcome_d = await run.outcome(req_d)

        assert outcome_d.status == 'done', outcome_d

    async def test_an_admission_halt_sends_it_back_while_the_code_verify_lands(self, scene: _Scene) -> None:
        held = {task_id: asyncio.Event() for task_id in _RELEASES}
        async with _running_lane(scene, held=held, speculation_depth=_TWO_IN_FLIGHT) as run:
            req_a, _req_b, req_d = await run.docs_waiting_for_a_host()

            run.lane.halt_admission('restart drain')
            held['dl-a'].set()
            outcome_a = await run.outcome(req_a)
            await run.held_back(req_d)

            assert outcome_a.status == 'done', outcome_a
            assert not req_d.result.done()
            assert req_d.lane == 'docs'
            assert git(run.repo, 'rev-parse', 'main') == outcome_a.merge_sha
            assert run.docs_lane_gates(req_d) == []

            run.lane.resume_admission()
            outcome_d = await run.outcome(req_d)

        assert outcome_d.status == 'done', outcome_d
