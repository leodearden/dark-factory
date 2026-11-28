"""The re-verify gate's docs-class arm (task 6661).

``gates.py::_reverify_rebased_tree`` meets a verified merge rebased onto a
main that moved by a docs-only delta. Where the gate would otherwise run the
full re-verify (an overlap, or untrusted disjointness), it runs task 5411's
docs checks on the rebased tree instead, inline, and clears as
``GateClearance.docs_delta``. Every other delta keeps the full re-verify, and
the gate row says why the docs arm missed.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merge_lane_fakes import FakeVerifier, delegates_to
from _narrow_gate_fixtures import (
    REGISTERED_MODULE,
    SOURCE,
    NarrowGateRecorder,
    scene_config_with_registry,
)
from _orch_helpers import git_env_with_ceiling
from df_pytest_isolation import git_redirect_env

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeOutcome, MergeRequest, QueuedBranch
from orchestrator.merge_lane.gates import _reverify_rebased_tree, note_queue_verified_main_tip
from orchestrator.merge_lane.post_merge_verify import run_post_merge_verify
from orchestrator.merge_lane.reverify_gate_decision import GateClearance, ReverifyDispatch
from orchestrator.narrow_gate_class import MergeGateResolution, MissReason
from orchestrator.narrow_gate_config import NarrowMergeGateConfig
from orchestrator.narrow_gate_plan import NarrowGateDecision, planned_commands

TASK_ID = 'docs-6661'
_DOCS_LINES = 20
_SEED = RepoSeed(
    files=(
        ('README.md', '# Test\n'),
        ('docs/a.md', ''.join(f'a line {n}\n' for n in range(1, _DOCS_LINES + 1))),
        *REGISTERED_MODULE.items(),
    ),
    message='Initial commit',
)
_GIT = GitConfig(
    main_branch='main', branch_prefix='task/', worktree_dir='.worktrees',
    push_after_advance=False,
)
_DOCS_PATHS = ['docs/**', '*.md']
_DOCS_MOVE = {'docs/n.md': 'n\n'}

Gated = MergeOutcome | GateClearance | ReverifyDispatch


def _git(cwd: Path, *args: str) -> str:
    env = git_env_with_ceiling(cwd)
    for key in git_redirect_env(env):
        del env[key]
    completed = subprocess.run(
        ['git', *args], cwd=cwd, env=env, check=True, capture_output=True, text=True,
    )
    return completed.stdout.strip()


def _commit(root: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _git(root, 'add', '--', *files)
    _git(root, 'commit', '-m', message)
    return _git(root, 'rev-parse', 'HEAD')


def _with_docs_line(line_no: int, text: str) -> dict[str, str]:
    lines = [f'a line {n}\n' for n in range(1, _DOCS_LINES + 1)]
    lines[line_no - 1] = f'{text}\n'
    return {'docs/a.md': ''.join(lines)}


@dataclasses.dataclass(frozen=True)
class _Rebased:
    """A verified merge commit, rebased onto a main that moved under its verify."""

    request: MergeRequest
    merge_wt: Path
    verified: str
    rebased_from: str
    rebased_onto: str
    rebased_sha: str


@dataclasses.dataclass
class _Scene:
    tmp_path: Path
    repo: Path
    git_ops: GitOps
    store: EventStore
    recorder: NarrowGateRecorder = dataclasses.field(default_factory=NarrowGateRecorder)

    def config(self, *, reverify_docs_delta: bool = True, merge_verify_breadth: str = 'full') -> OrchestratorConfig:
        gate = NarrowMergeGateConfig(enabled=True, reverify_docs_delta=reverify_docs_delta, docs_paths=_DOCS_PATHS)
        config = scene_config_with_registry(
            self.tmp_path / 'dark-factory-orchestrator.yaml', self.repo, _GIT,
            merge_verify_breadth=merge_verify_breadth, narrow_merge_gate=gate,
        )
        # The autouse isolation pins DF's own yaml; this scene's gate must be the one it set.
        assert (config.merge_verify_breadth, config.narrow_merge_gate) == (merge_verify_breadth, gate)
        assert list(config.module_configs_or_empty) == ['pkg']
        return config

    @contextlib.asynccontextmanager
    async def rebased(
        self, config: OrchestratorConfig, drift: dict[str, str], *,
        branch: dict[str, str] | None = None, queue_landed: bool = False,
    ) -> AsyncIterator[_Rebased]:
        """*branch* merged and verified, then main moves by *drift* and the merge worktree rebases onto it."""
        branch_wt = (await self.git_ops.create_worktree(TASK_ID)).path
        _commit(branch_wt, branch or {'b.txt': 'b\n'}, 'branch change')
        merged = await self.git_ops.merge_to_main(branch_wt, TASK_ID)
        assert merged.success and merged.merge_worktree is not None, merged
        merge_wt = merged.merge_worktree
        try:
            rebased_from = _git(self.repo, 'rev-parse', 'main')
            verified = _git(merge_wt, 'rev-parse', 'HEAD')
            rebased_onto = _commit(self.repo, drift, 'main moves')
            if queue_landed:
                note_queue_verified_main_tip(self.repo, rebased_onto)
            _git(merge_wt, 'rebase', rebased_onto)
            yield _Rebased(
                request=_request(config, branch_wt),
                merge_wt=merge_wt, verified=verified,
                rebased_from=rebased_from, rebased_onto=rebased_onto,
                rebased_sha=_git(merge_wt, 'rev-parse', 'HEAD'),
            )
        finally:
            if merge_wt.exists():
                await self.git_ops.cleanup_merge_worktree(merge_wt)

    async def gate(
        self, rebased: _Rebased, *, dispatch_reverify: bool = True, merge_sha: str | None = None,
    ) -> Gated:
        verify = functools.partial(
            run_post_merge_verify, verifier=FakeVerifier(delegates_to(self.recorder)), event_store=self.store,
        )
        return await _reverify_rebased_tree(
            self.git_ops, rebased.request, rebased.merge_wt,
            verified_merge_sha=rebased.verified,
            rebased_from=rebased.rebased_from, rebased_onto=rebased.rebased_onto,
            timeouts={}, enospc_retries={}, max_timeouts=3, max_enospc=1,
            merge_sha=rebased.rebased_sha if merge_sha is None else merge_sha,
            run_post_merge_verify=verify, event_store=self.store,
            dispatch_reverify=dispatch_reverify,
        )

    def rows(self, event_type: EventType) -> list[dict[str, Any]]:
        return [row['data'] for row in self.store.fetch_events_by_type(event_type)]

    def gate_row(self) -> dict[str, Any]:
        [row] = self.rows(EventType.merge_reverify_gate)
        return row


def _request(config: OrchestratorConfig, worktree: Path) -> MergeRequest:
    return MergeRequest(
        task_id=TASK_ID,
        branch=QueuedBranch.parse(TASK_ID, _GIT.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
    )


@pytest.fixture
def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Scene:
    repo = seed_repo(tmp_path / 'repo', _SEED)
    # The autouse config isolation pins ORCH_PROJECT_ROOT to tmp_path, which outranks the yaml's
    # project_root; module discovery must walk the repo.
    monkeypatch.setenv('ORCH_PROJECT_ROOT', str(repo))
    return _Scene(
        tmp_path=tmp_path, repo=repo, git_ops=GitOps(_GIT, repo),
        store=EventStore(tmp_path / 'runs.db', 'run-6661'),
    )


def _the_docs_check(scene: _Scene) -> NarrowGateDecision:
    [decision] = scene.recorder.decisions
    assert decision is not None and decision.resolution is MergeGateResolution.DOCS, decision
    return decision


def _docs_miss(scene: _Scene) -> tuple[str, str | None]:
    miss = scene.gate_row()['docs_miss']
    return miss['reason'], miss['path']


@pytest.mark.asyncio
class TestTheDocsClassArmRunsTheDocsChecksInline:

    async def test_a_docs_move_under_untrusted_disjointness_clears_on_the_docs_checks(self, scene: _Scene) -> None:
        async with scene.rebased(scene.config(), _DOCS_MOVE) as rebased:
            cleared = await scene.gate(rebased, dispatch_reverify=True)

        assert cleared is GateClearance.docs_delta, cleared
        decision = _the_docs_check(scene)
        assert decision.changed_paths == ('docs/n.md',) and decision.plan is not None
        row = scene.gate_row()
        assert {key: row[key] for key in (
            'reason', 'reverify', 'full_gate', 'docs_paths', 'docs_commands', 'docs_miss', 'docs_replaced',
        )} == {
            'reason': 'docs_delta', 'reverify': True, 'full_gate': False, 'docs_paths': ['docs/n.md'],
            'docs_commands': list(planned_commands(decision.plan)), 'docs_miss': None,
            'docs_replaced': 'disjoint_untrusted',
        }
        assert row['blockers'], row
        [resolution] = scene.rows(EventType.merge_gate_resolution)
        assert {key: resolution[key] for key in ('decided', 'merge_sha', 'base_sha', 'decided_by')} == {
            'decided': 'docs_gate', 'merge_sha': rebased.rebased_sha, 'base_sha': rebased.verified,
            'decided_by': 'reverify_gate',
        }
        assert isinstance(resolution['duration_ms'], int) and resolution['duration_ms'] >= 0

    async def test_a_train_shaped_gate_clears_on_the_docs_checks_too(self, scene: _Scene) -> None:
        async with scene.rebased(scene.config(), _DOCS_MOVE) as rebased:
            cleared = await scene.gate(rebased, dispatch_reverify=False)

        assert cleared is GateClearance.docs_delta, cleared
        assert _the_docs_check(scene).changed_paths == ('docs/n.md',)

    async def test_a_red_docs_check_blocks_and_cleans_the_merge_worktree(self, scene: _Scene) -> None:
        scene.recorder = NarrowGateRecorder(passed=False, summary='docs check red')
        async with scene.rebased(scene.config(), _DOCS_MOVE) as rebased:
            outcome = await scene.gate(rebased)

            assert isinstance(outcome, MergeOutcome) and outcome.status == 'blocked', outcome
            assert not rebased.merge_wt.exists()
        _the_docs_check(scene)

    async def test_a_docs_move_overlapping_the_branchs_docs_file_clears_on_the_docs_checks(
        self, scene: _Scene,
    ) -> None:
        config = scene.config()
        async with scene.rebased(
            config, _with_docs_line(18, 'a line 18, edited on main'),
            branch=_with_docs_line(2, 'a line 2, edited by the branch'),
        ) as rebased:
            cleared = await scene.gate(rebased)

        assert cleared is GateClearance.docs_delta, cleared
        row = scene.gate_row()
        assert (row['reason'], row['docs_replaced'], row['overlap']) == ('docs_delta', 'overlap', ['docs/a.md'])
        assert _the_docs_check(scene).changed_paths == ('docs/a.md',)


@pytest.mark.asyncio
class TestEveryOtherDeltaKeepsTheFullReverify:

    async def test_a_move_with_a_code_path_dispatches_the_full_gate(self, scene: _Scene) -> None:
        drift = {**_DOCS_MOVE, SOURCE: '"""Module."""\nx = 2\n'}
        async with scene.rebased(scene.config(), drift) as rebased:
            gated = await scene.gate(rebased)

        assert isinstance(gated, ReverifyDispatch), gated
        row = scene.gate_row()
        assert (row['reason'], row['full_gate']) == ('disjoint_untrusted', True)
        assert _docs_miss(scene) == (MissReason.NOT_ALLOWLISTED, SOURCE)
        assert scene.recorder.decisions == []

    async def test_a_comments_only_move_dispatches_the_full_gate(self, scene: _Scene) -> None:
        async with scene.rebased(scene.config(), {SOURCE: '"""Reworded."""\nx = 1  # why\n'}) as rebased:
            gated = await scene.gate(rebased)

        assert isinstance(gated, ReverifyDispatch), gated
        assert _docs_miss(scene) == (MissReason.NOT_ALLOWLISTED, SOURCE)

    async def test_with_the_flag_off_the_full_gate_is_dispatched_and_says_why(self, scene: _Scene) -> None:
        async with scene.rebased(scene.config(reverify_docs_delta=False), _DOCS_MOVE) as rebased:
            gated = await scene.gate(rebased)

        assert isinstance(gated, ReverifyDispatch), gated
        assert _docs_miss(scene) == (MissReason.DISABLED, None)
        assert scene.recorder.decisions == []

    async def test_a_trusted_disjoint_skip_keeps_precedence_over_any_docs_check(self, scene: _Scene) -> None:
        config = scene.config(merge_verify_breadth='scoped')
        async with scene.rebased(config, _DOCS_MOVE, queue_landed=True) as rebased:
            cleared = await scene.gate(rebased)

        assert cleared is GateClearance.disjoint, cleared
        assert (scene.gate_row()['reason'], scene.gate_row()['docs_miss']) == ('disjoint', None)
        assert scene.recorder.decisions == []

    async def test_a_merge_worktree_not_at_the_rebased_tree_dispatches_the_full_gate(self, scene: _Scene) -> None:
        async with scene.rebased(scene.config(), _DOCS_MOVE) as rebased:
            gated = await scene.gate(rebased, merge_sha=rebased.verified)

        assert isinstance(gated, ReverifyDispatch), gated
        assert _docs_miss(scene) == (MissReason.EVIDENCE_ABSENT, None)
        assert scene.recorder.decisions == []
