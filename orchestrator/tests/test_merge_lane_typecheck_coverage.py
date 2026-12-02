"""Whether a landing re-runs the post-landing type-check (task 10998).

``orchestrator.merge_lane.typecheck_coverage`` holds the coverage fact a passed
merge verify hands its landing, and the one pure decision over it. The lane
section drives deep chains and an adopted head through the ``MergeLane``
facade over real git, each traced request's type check leaving its name in a
trace file whenever the post-landing check runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import shlex
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import seed_repo
from _merge_lane_fakes import (
    FakeRemoteRunner,
    FakeVerifier,
    TreeReportingVerifier,
    hangs_until,
    lane_scene_config,
    make_lane,
    running_lane,
)
from _orch_helpers import wait_responsive

from orchestrator.config import (
    DepthRow,
    GitConfig,
    MergeDeepConfig,
    ModuleConfig,
    OrchestratorConfig,
)
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane.gates import _finalize_advanced_merge
from orchestrator.merge_lane.typecheck_coverage import (
    PostLandingTypecheck,
    TypecheckCoverage,
    post_landing_typecheck,
)
from orchestrator.merge_lane.types import MergeOutcome, MergeRequest, QueuedBranch

_GATE = TypecheckCoverage(gate_commit='c-gate', gate_tree='t1')


class TestPostLandingTypecheck:
    def test_no_coverage_runs_the_check_even_when_every_other_fact_would_vouch(self) -> None:
        assert (
            post_landing_typecheck(
                None, landed_tree='t1', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.ran
        )

    def test_a_landed_tree_equal_to_the_gate_tree_is_tree_verified(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t1', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.skipped_tree_verified
        )

    def test_tree_verified_needs_neither_ancestry_nor_the_gate_commit_tree(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t1', gate_commit_tree=None, landed_below_gate=False
            )
            is PostLandingTypecheck.skipped_tree_verified
        )

    def test_a_landing_below_the_gated_commit_with_the_gate_tree_is_vouched(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t2', gate_commit_tree='t1', landed_below_gate=True
            )
            is PostLandingTypecheck.skipped_vouched
        )

    def test_a_landing_outside_the_gated_commit_runs_the_check(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree='t2', gate_commit_tree='t1', landed_below_gate=False
            )
            is PostLandingTypecheck.ran
        )

    @pytest.mark.parametrize('gate_commit_tree', ['t9', None])
    def test_a_gated_commit_whose_tree_is_not_the_checked_tree_runs_the_check(
        self, gate_commit_tree: str | None
    ) -> None:
        assert (
            post_landing_typecheck(
                _GATE,
                landed_tree='t2',
                gate_commit_tree=gate_commit_tree,
                landed_below_gate=True,
            )
            is PostLandingTypecheck.ran
        )

    def test_an_unknown_landed_tree_outside_the_gated_commit_runs_the_check(self) -> None:
        assert (
            post_landing_typecheck(
                _GATE, landed_tree=None, gate_commit_tree='t1', landed_below_gate=False
            )
            is PostLandingTypecheck.ran
        )


class TestTypecheckCoverage:
    @pytest.mark.parametrize('gate_tree', [None, ''])
    def test_reported_without_a_tree_is_no_coverage(self, gate_tree: str | None) -> None:
        assert TypecheckCoverage.reported(gate_commit='c', gate_tree=gate_tree) is None

    def test_reported_with_a_tree_reads_back(self) -> None:
        coverage = TypecheckCoverage.reported(gate_commit='c', gate_tree='t')
        assert coverage == TypecheckCoverage(gate_commit='c', gate_tree='t')
        assert coverage is not None
        assert (coverage.gate_commit, coverage.gate_tree) == ('c', 't')

    @pytest.mark.parametrize(
        ('gate_commit', 'gate_tree'), [('', 't'), ('c', ''), ('', '')]
    )
    def test_an_empty_field_is_refused_naming_the_invariant_and_the_values(
        self, gate_commit: str, gate_tree: str
    ) -> None:
        with pytest.raises(ValueError) as caught:
            TypecheckCoverage(gate_commit=gate_commit, gate_tree=gate_tree)
        message = str(caught.value)
        assert 'non-empty' in message
        assert f'gate_commit={gate_commit!r}' in message
        assert f'gate_tree={gate_tree!r}' in message


def test_the_decision_vocabulary_is_the_runs_db_payload_vocabulary() -> None:
    assert [member.value for member in PostLandingTypecheck] == [
        'ran',
        'skipped_tree_verified',
        'skipped_vouched',
    ]


# ─── Lane scenes ────────────────────────────────────────────────────────────

_GIT = GitConfig(
    main_branch='main', branch_prefix='task/', remote='origin',
    worktree_dir='.worktrees', push_after_advance=False,
)
_LINKS = ('F1', 'F2', 'F3')


@dataclasses.dataclass(frozen=True)
class _Scene:
    git_ops: GitOps
    config: OrchestratorConfig
    store: EventStore
    trace: Path

    def checks(self) -> list[str]:
        """The traced requests whose post-landing check ran, in run order."""
        path = self.trace / 'checks'
        return path.read_text().split() if path.exists() else []

    def decision(self, task_id: str) -> str:
        [row] = [
            row['data'] for row in self.store.fetch_events_by_type(EventType.merge_attempt)
            if row['task_id'] == task_id and row['data']['outcome'] == 'done'
        ]
        return row['post_landing_typecheck']

    async def git(self, *argv: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            'git', *argv, cwd=self.git_ops.project_root,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        assert proc.returncode == 0, err.decode()
        return out.decode().strip()


def _scene(tmp_path: Path) -> _Scene:
    """A chain of at most four items: the dispatching request and three links."""
    repo = seed_repo(tmp_path / 'repo')
    deep = MergeDeepConfig(
        chain_cap=4, chain_build_timeout_secs=300.0,
        chain_reservation_timeout_secs=1e9, depth_table=[DepthRow(0.0, 4)],
    )
    config = lane_scene_config(
        repo, _GIT, verify_cold_preprovision_command='', verify_host_policy='prefer_remote',
        verify_cross_check_remote_green=False, merge_deep=deep,
    )
    assert config.merge_deep.model_dump() == deep.model_dump()
    trace = tmp_path / 'trace'
    trace.mkdir()
    return _Scene(GitOps(_GIT, repo), config, EventStore(tmp_path / 'runs.db', 'run-10998'), trace)


async def _request(scene: _Scene, name: str, *, traced: bool) -> MergeRequest:
    worktree = (await scene.git_ops.create_worktree(name)).path
    (worktree / f'{name}.txt').write_text(f'{name}\n')
    await scene.git_ops.commit(worktree, f'{name}: own work')
    command = f'echo {name} >> {shlex.quote(str(scene.trace / "checks"))}'
    modules = [ModuleConfig(
        prefix='pkg', test_command=None, lint_command=None, type_check_command=command,
    )] if traced else []
    return MergeRequest(
        task_id=name,
        branch=QueuedBranch.parse(name, _GIT.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=modules,
        config=scene.config,
        result=asyncio.get_running_loop().create_future(),
        lane='normal',
    )


@dataclasses.dataclass(frozen=True)
class _Round:
    """H verifies on 'head-host', P on 'p-host', and S's tip verify on 'local'
    over the chain S, F1, F2, F3 it built from the buffered followers."""

    reqs: dict[str, MergeRequest]
    release: dict[str, asyncio.Event]

    async def land(self, name: str) -> MergeOutcome:
        self.release[name].set()
        return await self.outcome(name)

    async def outcome(self, name: str) -> MergeOutcome:
        outcome = await wait_responsive(self.reqs[name].result, label=f'{name} outcome')
        assert outcome.status == 'done', (name, outcome)
        return outcome


@contextlib.asynccontextmanager
async def _deep_round(
    scene: _Scene, verifier_type: type[FakeVerifier], *, traced: frozenset[str],
) -> AsyncIterator[_Round]:
    names = ('H', 'P', 'S', *_LINKS)
    reqs = {name: await _request(scene, name, traced=name in traced) for name in names}
    release = {name: asyncio.Event() for name in ('H', 'P', 'S')}
    entered = {name: asyncio.Event() for name in ('H', 'P', 'S')}
    remotes = [
        FakeRemoteRunner('head-host', release=release['H'], entered=entered['H']),
        FakeRemoteRunner('p-host', release=release['P'], entered=entered['P']),
    ]
    verifier = verifier_type(scripts={'S': hangs_until(release['S'], entered=entered['S'])})
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        scene.git_ops, queue, verifier=verifier, speculation_depth=2,
        remote_runners=remotes, event_store=scene.store,
    )
    async with running_lane(lane):
        queue.put_nowait(reqs['H'])
        await wait_responsive(entered['H'].wait(), label='H verify under way on head-host')
        queue.put_nowait(reqs['P'])
        await wait_responsive(entered['P'].wait(), label='P verify under way on p-host')
        for name in ('S', *_LINKS):
            queue.put_nowait(reqs[name])
        await wait_responsive(entered['S'].wait(), label="S's tip verify under way")
        yield _Round(reqs, release)


async def _land_the_chain(scene: _Scene, rnd: _Round) -> dict[str, MergeOutcome]:
    await rnd.land('H')
    await rnd.land('P')
    rnd.release['S'].set()
    return {name: await rnd.outcome(name) for name in ('S', *_LINKS)}


@pytest.mark.asyncio
async def test_a_chain_under_a_tree_reporting_tip_runs_no_post_landing_check(
    tmp_path: Path,
) -> None:
    scene = _scene(tmp_path)
    async with _deep_round(
        scene, TreeReportingVerifier, traced=frozenset({'S', *_LINKS}),
    ) as rnd:
        outcomes = await _land_the_chain(scene, rnd)

    assert [outcomes[name].landed_via_chain for name in ('S', *_LINKS)] == [1, 1, 1, 1]
    assert scene.checks() == []
    assert [scene.decision(name) for name in ('S', *_LINKS)] == [
        'skipped_vouched', 'skipped_vouched', 'skipped_vouched', 'skipped_tree_verified',
    ]
    tip_vouch = outcomes['F3'].vouched_by
    assert tip_vouch is not None and tip_vouch.request_id == rnd.reqs['S'].request_id
    assert tip_vouch.merge_sha == await scene.git('rev-parse', 'main')
    assert [outcomes[name].vouched_by for name in _LINKS] == [tip_vouch] * 3
    assert outcomes['S'].vouched_by is None


@pytest.mark.asyncio
async def test_a_chain_under_a_tip_that_reports_no_tree_runs_every_check(
    tmp_path: Path,
) -> None:
    scene = _scene(tmp_path)
    async with _deep_round(scene, FakeVerifier, traced=frozenset({'S', *_LINKS})) as rnd:
        outcomes = await _land_the_chain(scene, rnd)

    assert [outcomes[name].landed_via_chain for name in ('S', *_LINKS)] == [1, 1, 1, 1]
    assert scene.checks() == ['S', *_LINKS]
    assert [scene.decision(name) for name in ('S', *_LINKS)] == ['ran'] * 4


@pytest.mark.asyncio
async def test_a_head_adopted_on_a_containing_tip_is_vouched(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    async with _deep_round(
        scene, TreeReportingVerifier, traced=frozenset({'P', 'S', *_LINKS}),
    ) as rnd:
        await rnd.land('H')
        rnd.release['S'].set()
        head = await rnd.outcome('P')
        outcomes = {name: await rnd.outcome(name) for name in ('S', *_LINKS)}

    assert head.vouched_by is not None
    assert head.vouched_by.request_id == rnd.reqs['S'].request_id
    assert not rnd.release['P'].is_set(), "P's own verify never finished"
    assert scene.decision('P') == 'skipped_vouched'
    assert scene.checks() == []
    assert all(outcome.landed_via_chain == 1 for outcome in outcomes.values())


# ─── Containment, on the finalize seam ──────────────────────────────────────


@pytest.mark.parametrize(
    ('gated', 'expected'),
    [
        ('sibling', 'ran'),
        ('descendant', 'skipped_vouched'),
        ('descendant_with_another_tree', 'ran'),
    ],
)
@pytest.mark.asyncio
async def test_a_landing_is_vouched_only_by_a_gated_commit_that_contains_it(
    tmp_path: Path, gated: str, expected: str,
) -> None:
    scene = _scene(tmp_path)
    base = await scene.git('rev-parse', 'main')
    landed_req = await _request(scene, 'landed', traced=True)
    sibling = (await _request(scene, 'sibling', traced=False)).branch
    await scene.git('merge', '--no-ff', '-m', 'Merge task/landed', 'task/landed')
    landed = await scene.git('rev-parse', 'main')
    descendant = (await _request(scene, 'descendant', traced=False)).branch
    commits = {
        'sibling': await scene.git('rev-parse', sibling.full_name),
        'descendant': await scene.git('rev-parse', descendant.full_name),
    }
    gate_commit = commits['sibling' if gated == 'sibling' else 'descendant']
    tree_of = commits['sibling' if gated != 'descendant' else 'descendant']
    coverage = TypecheckCoverage(
        gate_commit=gate_commit, gate_tree=await scene.git('rev-parse', f'{tree_of}^{{tree}}'),
    )

    outcome = await _finalize_advanced_merge(
        scene.git_ops, landed_req, scene.store,
        merge_commit_fallback=landed, base_sha=base, started_monotonic=None,
        cas_retries={}, timeouts={}, enospc_retries={},
        advanced_sha=landed, typecheck_coverage=coverage,
    )

    assert outcome.status == 'done', outcome
    assert scene.decision('landed') == expected
    assert scene.checks() == ([] if expected == 'skipped_vouched' else ['landed'])
