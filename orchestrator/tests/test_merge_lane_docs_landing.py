"""How a docs-lane request lands: verified alone on the main tip, landed through its own CAS (task 10996).

``docs_landing.land_docs_request`` is driven through a recording ``DocsLandingPorts``
whose merge is a real merge worktree on a seeded repo, so the gate decision reads
real git.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _narrow_gate_fixtures import REGISTERED_MODULE, SOURCE, scene_config_with_registry
from _reverify_gate_fixtures import GIT_CONFIG, git, merge_request
from orchestrator.merge_lane.docs_landing import (
    DocsAbandoned,
    DocsLanded,
    DocsMerge,
    DocsReturned,
    land_docs_request,
)

from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import AdvanceOutcome, GitOps
from orchestrator.merge_lane import MergeOutcome
from orchestrator.merge_lane.reverify_gate_decision import DecidedGate
from orchestrator.merge_lane.types import Decided, MergeRequest
from orchestrator.narrow_gate_class import MergeGateResolution, MissReason
from orchestrator.narrow_gate_config import NarrowMergeGateConfig
from orchestrator.verify_runner import HostLease

pytestmark = pytest.mark.asyncio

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
    calls: list[tuple[Any, ...]] = dataclasses.field(default_factory=list)
    merges: list[DocsMerge] = dataclasses.field(default_factory=list)

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]

    async def lease_next_host(self) -> HostLease:
        self.calls.append(('lease_next_host',))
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

    def lost_cas(self) -> Advance:
        async def lost(_merge: DocsMerge, _expected_main: str) -> AdvanceOutcome:
            return AdvanceOutcome('cas_failed')
        return lost


@dataclasses.dataclass
class _Scene:
    tmp_path: Path
    repo: Path
    git_ops: GitOps

    def config(self, *, enabled: bool = True) -> OrchestratorConfig:
        gate = NarrowMergeGateConfig(enabled=enabled, reverify_docs_delta=True, docs_paths=_DOCS_PATHS)
        config = scene_config_with_registry(
            self.tmp_path / 'dark-factory-orchestrator.yaml', self.repo, GIT_CONFIG, narrow_merge_gate=gate,
        )
        assert config.narrow_merge_gate == gate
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
        assert result == DocsLanded(MergeOutcome('done', merge_sha=merge.merge_sha))
        assert ports.names() == [
            'lease_next_host', 'main_sha', 'merge_onto', 'verify', 'advance', 'settle', 'release_host',
        ]
        assert ports.calls[2] == ('merge_onto', main)
        [gate] = _verified_gates(ports)
        assert gate.decision.resolution is MergeGateResolution.DOCS
        assert (gate.base_sha, gate.decided_by) == (main, 'docs_lane')
        assert ports.calls[4] == ('advance', merge.merge_sha, main)
        assert ports.calls[-1] == ('release_host', _LEASE)

    async def test_a_merge_the_queue_decides_lands_as_decided_with_no_verify(self, scene: _Scene) -> None:
        ports = scene.ports(decided=Decided(MergeOutcome('already_merged')))

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsLanded(MergeOutcome('already_merged'))
        assert ports.names() == ['lease_next_host', 'main_sha', 'merge_onto', 'release_host']

    async def test_a_red_docs_verify_lands_as_that_outcome_with_no_advance(self, scene: _Scene) -> None:
        red = MergeOutcome('blocked', reason='docs checks failed')
        ports = scene.ports(verdicts=[red])

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsLanded(red)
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
        assert result == DocsLanded(MergeOutcome('done', merge_sha=rebased_sha))
        assert first == ('advance', merge.merge_sha, merge.base_sha)

    async def test_a_main_moved_by_code_returns_it(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.rebase_after_main_moves({'pkg/src/pkg/other.py': 'y = 1\n'})]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert isinstance(result, DocsReturned)
        assert [call[0] for call in ports.calls].count('verify') == 1
        assert 'settle' not in ports.names() and ports.names()[-1] == 'release_host'

    async def test_a_lost_cas_retries_the_same_candidate_then_blocks(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.lost_cas() for _ in range(3)]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=2)

        [merge] = ports.merges
        advances = [call for call in ports.calls if call[0] == 'advance']
        assert [call[1] for call in advances] == [merge.merge_sha] * 3
        assert ports.names().count('main_sha') == 3
        assert isinstance(result, DocsLanded) and result.outcome.status == 'blocked'
        assert 'cas_failed' in (result.outcome.reason or '')
        assert 'settle' not in ports.names()

    async def test_a_lost_cas_then_a_won_one_lands(self, scene: _Scene) -> None:
        ports = scene.ports()
        ports.advances = [ports.lost_cas()]

        result = await land_docs_request(ports, scene.request(), max_cas_retries=2)

        assert isinstance(result, DocsLanded) and result.outcome.status == 'done'
        assert ports.names().count('advance') == 2

    async def test_an_abandoned_request_is_discarded_before_the_advance(self, scene: _Scene) -> None:
        ports = scene.ports(abandon=True)

        result = await land_docs_request(ports, scene.request(), max_cas_retries=3)

        assert result == DocsAbandoned()
        assert 'advance' not in ports.names()
        assert 'discard' in ports.names() and ports.names()[-1] == 'release_host'
