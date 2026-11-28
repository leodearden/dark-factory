"""The post-rebase re-verify gate records every decision it makes (task 5064).

``gates.py::_reverify_rebased_tree`` decides whether a rebased tree may
advance without a fresh verify. Each decision, skip or fire, is a
``merge_reverify_gate`` row, and a fire's re-verify writes its own
``merge_verify`` row beside it.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merge_lane_fakes import (
    FakeVerifier,
    delegates_to,
    fails,
    lane_scene_config,
    make_lane,
    merge_through_lane,
    passes,
)
from _orch_helpers import git_env_with_ceiling
from df_pytest_isolation import git_redirect_env

from orchestrator.config import GitConfig, ModuleConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import MergeOutcome, MergeRequest, QueuedBranch
from orchestrator.merge_lane.disposition import MergeFailureDisposition
from orchestrator.merge_lane.gates import _reverify_rebased_tree, note_queue_verified_main_tip
from orchestrator.merge_lane.main_health_probe import MAIN_HEALTH_RED_REASON_PREFIX
from orchestrator.merge_lane.post_merge_verify import run_post_merge_verify
from orchestrator.merge_lane.reverify_gate_decision import (
    MAX_RECORDED_OVERLAP_PATHS,
    GateClearance,
    ReverifyDispatch,
    ReverifyGateDecision,
    ReverifyGateReason,
    emit_reverify_gate_decision,
)
from orchestrator.merge_lane.verify_failure_outcome import TRANSIENT_INFRA_REASON_PREFIX
from orchestrator.narrow_gate_class import (
    GateClassification,
    GateMiss,
    MergeGateResolution,
    MissReason,
)
from orchestrator.narrow_gate_config import NarrowMergeGateConfig
from orchestrator.narrow_gate_plan import NarrowGateDecision, planned_commands
from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import FailureCategory
from orchestrator.verify_cmd import parse_config_command
from orchestrator.verify_plan import PlannedRun, ScopeKind, VerifyPlan

_SHAS = {
    'merge_sha': 'a' * 40,
    'verified_merge_sha': 'b' * 40,
    'rebased_from': 'c' * 40,
    'rebased_onto': 'd' * 40,
}


_LEG = 'pytest tests/ -m reads_git_history'
_DOCS_MISS = GateMiss(MissReason.NOT_ALLOWLISTED, 'x.py')
_DOCS_PLAN = VerifyPlan(runs=(
    PlannedRun(
        'pkg', parse_config_command('pytest pkg/tests/test_guard.py'), ScopeKind.FILE_SCOPED,
        'pytest: whole-tree guard family', ('pkg/tests/test_guard.py',),
    ),
))


def _docs_gate(changed_paths: tuple[str, ...] = ('docs/n.md',)) -> NarrowGateDecision:
    return NarrowGateDecision(GateClassification(MergeGateResolution.DOCS), _DOCS_PLAN, changed_paths)


def _decision(
    reason: ReverifyGateReason,
    *,
    overlap: tuple[str, ...] = (),
    blockers: tuple[str, ...] = (),
    history_leg_command: str | None = None,
    docs_gate: NarrowGateDecision | None = None,
    docs_miss: GateMiss | None = None,
    docs_replaced: ReverifyGateReason | None = None,
    task_id: str = 't-5064',
) -> ReverifyGateDecision:
    return ReverifyGateDecision(
        task_id=task_id, reason=reason,
        merge_sha=_SHAS['merge_sha'],
        verified_merge_sha=_SHAS['verified_merge_sha'],
        rebased_from=_SHAS['rebased_from'],
        rebased_onto=_SHAS['rebased_onto'],
        overlap=overlap, blockers=blockers, history_leg_command=history_leg_command,
        docs_gate=docs_gate, docs_miss=docs_miss, docs_replaced=docs_replaced,
    )


_BLOCKERS = ('whole-tree merge gate (merge_verify_breadth=full)',)


def _replacing_disjoint_untrusted(reason: ReverifyGateReason) -> dict[str, Any]:
    """The replaced-arm facts a docs_delta *reason* needs to be consistent, else none."""
    if reason is not ReverifyGateReason.docs_delta:
        return {}
    return {'docs_replaced': ReverifyGateReason.disjoint_untrusted, 'blockers': _BLOCKERS}


_CONSISTENT_DECISIONS = {
    ReverifyGateReason.same_tree: _decision(ReverifyGateReason.same_tree),
    ReverifyGateReason.disjoint: _decision(ReverifyGateReason.disjoint),
    ReverifyGateReason.disjoint_untrusted: _decision(
        ReverifyGateReason.disjoint_untrusted, blockers=_BLOCKERS, docs_miss=_DOCS_MISS,
    ),
    ReverifyGateReason.overlap: _decision(
        ReverifyGateReason.overlap, overlap=('x.txt',), docs_miss=_DOCS_MISS,
    ),
    ReverifyGateReason.overlap_unknown: _decision(ReverifyGateReason.overlap_unknown),
    ReverifyGateReason.same_tree_history_leg: _decision(
        ReverifyGateReason.same_tree_history_leg, history_leg_command=_LEG,
    ),
    ReverifyGateReason.docs_delta: _decision(
        ReverifyGateReason.docs_delta, docs_gate=_docs_gate(),
        docs_replaced=ReverifyGateReason.overlap, overlap=('docs/n.md',),
    ),
}

_SKIPS = {ReverifyGateReason.same_tree, ReverifyGateReason.disjoint}
_DISPATCHES = {
    ReverifyGateReason.overlap,
    ReverifyGateReason.overlap_unknown,
    ReverifyGateReason.disjoint_untrusted,
}
_DOCS_FALLBACKS = {ReverifyGateReason.overlap, ReverifyGateReason.disjoint_untrusted}


def _docs_gate_label(docs_gate: NarrowGateDecision | None) -> str | None:
    return None if docs_gate is None else docs_gate.resolution.value


class TestReverifyGateDecisionRecord:
    def test_every_reason_has_a_consistent_decision_under_test(self) -> None:
        assert set(_CONSISTENT_DECISIONS) == set(ReverifyGateReason)

    @pytest.mark.parametrize('reason', list(ReverifyGateReason), ids=str)
    def test_event_data_carries_the_decision(self, reason: ReverifyGateReason) -> None:
        decision = _CONSISTENT_DECISIONS[reason]

        docs_delta = reason is ReverifyGateReason.docs_delta

        assert decision.event_data() == {
            'reason': str(reason),
            'reverify': reason not in _SKIPS,
            'full_gate': reason in _DISPATCHES,
            **_SHAS,
            'overlap': list(decision.overlap),
            'overlap_total': len(decision.overlap),
            'blockers': list(decision.blockers),
            'docs_paths': ['docs/n.md'] if docs_delta else [],
            'docs_paths_total': 1 if docs_delta else 0,
            'docs_commands': list(planned_commands(_DOCS_PLAN)) if docs_delta else None,
            'docs_miss': (
                {'reason': str(MissReason.NOT_ALLOWLISTED), 'path': 'x.py'}
                if reason in _DOCS_FALLBACKS else None
            ),
            'docs_replaced': 'overlap' if docs_delta else None,
        }

    def test_recorded_docs_paths_are_bounded_and_say_so(self) -> None:
        paths = tuple(f'docs/f{n:02d}.md' for n in range(MAX_RECORDED_OVERLAP_PATHS + 2))
        decision = _decision(
            ReverifyGateReason.docs_delta, docs_gate=_docs_gate(paths),
            **_replacing_disjoint_untrusted(ReverifyGateReason.docs_delta),
        )

        data = decision.event_data()

        assert data['docs_paths'] == list(paths[:MAX_RECORDED_OVERLAP_PATHS])
        assert data['docs_paths_total'] == len(paths)

    def test_recorded_overlap_is_bounded_and_says_so(self) -> None:
        paths = tuple(f'f{n:02d}.py' for n in range(MAX_RECORDED_OVERLAP_PATHS + 2))
        decision = _decision(ReverifyGateReason.overlap, overlap=paths)

        data = decision.event_data()

        assert data['overlap'] == list(paths[:MAX_RECORDED_OVERLAP_PATHS])
        assert data['overlap_total'] == len(paths)

    @pytest.mark.parametrize(
        ('reason', 'overlap', 'blockers'),
        [
            pytest.param(ReverifyGateReason.overlap, (), (), id='overlap-without-paths'),
            pytest.param(ReverifyGateReason.disjoint, ('x.txt',), (), id='disjoint-with-paths'),
            pytest.param(
                ReverifyGateReason.disjoint_untrusted, (), (), id='untrusted-without-blockers',
            ),
            pytest.param(
                ReverifyGateReason.overlap, ('x.txt',), ('unverified drift',),
                id='overlap-with-blockers',
            ),
        ],
    )
    def test_an_inconsistent_decision_is_refused_by_name(
        self, reason: ReverifyGateReason, overlap: tuple[str, ...], blockers: tuple[str, ...],
    ) -> None:
        with pytest.raises(ValueError) as refused:
            _decision(reason, overlap=overlap, blockers=blockers, task_id='t-refused')

        message = str(refused.value)
        for fact in ('t-refused', str(reason), repr(overlap), repr(blockers)):
            assert fact in message, message

    @pytest.mark.parametrize(
        ('reason', 'history_leg_command'),
        [
            pytest.param(
                ReverifyGateReason.same_tree_history_leg, None, id='history-leg-without-a-command',
            ),
            pytest.param(
                ReverifyGateReason.same_tree_history_leg, '  ', id='history-leg-with-a-blank-command',
            ),
            pytest.param(ReverifyGateReason.same_tree, _LEG, id='same-tree-skip-with-a-command'),
            pytest.param(ReverifyGateReason.overlap_unknown, _LEG, id='re-verify-with-a-command'),
        ],
    )
    def test_only_a_history_leg_decision_carries_the_leg_it_runs(
        self, reason: ReverifyGateReason, history_leg_command: str | None,
    ) -> None:
        with pytest.raises(ValueError) as refused:
            _decision(reason, history_leg_command=history_leg_command, task_id='t-refused')

        message = str(refused.value)
        for fact in ('t-refused', str(reason), repr(history_leg_command)):
            assert fact in message, message

    @pytest.mark.parametrize(
        ('reason', 'docs_gate', 'docs_miss'),
        [
            pytest.param(
                ReverifyGateReason.overlap_unknown, _docs_gate(), None, id='docs-gate-on-a-full-gate-reason',
            ),
            pytest.param(ReverifyGateReason.docs_delta, None, None, id='docs-delta-without-a-docs-gate'),
            pytest.param(
                ReverifyGateReason.docs_delta, NarrowGateDecision.full(_DOCS_MISS), None,
                id='docs-delta-with-a-full-gate',
            ),
            pytest.param(ReverifyGateReason.same_tree, None, _DOCS_MISS, id='docs-miss-on-a-skip'),
            pytest.param(
                ReverifyGateReason.overlap_unknown, None, _DOCS_MISS, id='docs-miss-on-an-unknown-overlap',
            ),
            pytest.param(
                ReverifyGateReason.docs_delta, _docs_gate(), _DOCS_MISS, id='docs-miss-on-a-docs-delta',
            ),
        ],
    )
    def test_only_a_docs_delta_carries_a_docs_gate_and_only_a_full_fallback_a_docs_miss(
        self, reason: ReverifyGateReason, docs_gate: NarrowGateDecision | None, docs_miss: GateMiss | None,
    ) -> None:
        with pytest.raises(ValueError) as refused:
            _decision(
                reason, docs_gate=docs_gate, docs_miss=docs_miss, task_id='t-refused',
                **_replacing_disjoint_untrusted(reason),
            )

        message = str(refused.value)
        for fact in (
            't-refused', str(reason), f'docs_gate={_docs_gate_label(docs_gate)!r}', f'docs_miss={docs_miss!r}',
        ):
            assert fact in message, message

    @pytest.mark.parametrize(
        ('docs_replaced', 'overlap', 'blockers'),
        [
            pytest.param(None, (), (), id='nothing-replaced'),
            pytest.param(ReverifyGateReason.overlap_unknown, (), (), id='an-unknown-overlap-replaced'),
            pytest.param(ReverifyGateReason.same_tree, (), (), id='a-skip-replaced'),
            pytest.param(ReverifyGateReason.overlap, (), (), id='an-overlap-without-its-paths'),
            pytest.param(ReverifyGateReason.disjoint_untrusted, (), (), id='untrusted-without-its-blockers'),
            pytest.param(
                ReverifyGateReason.disjoint_untrusted, ('docs/n.md',), _BLOCKERS,
                id='untrusted-with-overlap-paths',
            ),
        ],
    )
    def test_a_docs_delta_names_the_full_gate_arm_it_replaced_with_that_arms_facts(
        self, docs_replaced: ReverifyGateReason | None, overlap: tuple[str, ...], blockers: tuple[str, ...],
    ) -> None:
        with pytest.raises(ValueError) as refused:
            _decision(
                ReverifyGateReason.docs_delta, docs_gate=_docs_gate(), docs_replaced=docs_replaced,
                overlap=overlap, blockers=blockers, task_id='t-refused',
            )

        message = str(refused.value)
        replaced = None if docs_replaced is None else str(docs_replaced)
        for fact in ('t-refused', f'docs_replaced={replaced!r}', repr(overlap), repr(blockers)):
            assert fact in message, message

    @pytest.mark.parametrize('reason', sorted(set(ReverifyGateReason) - {ReverifyGateReason.docs_delta}), ids=str)
    def test_only_a_docs_delta_names_a_replaced_arm(self, reason: ReverifyGateReason) -> None:
        consistent = _CONSISTENT_DECISIONS[reason]

        with pytest.raises(ValueError, match="docs_replaced='overlap'"):
            dataclasses.replace(consistent, docs_replaced=ReverifyGateReason.overlap)

    def test_a_docs_delta_that_replaced_untrusted_disjointness_records_its_blockers(self) -> None:
        decision = _decision(
            ReverifyGateReason.docs_delta, docs_gate=_docs_gate(),
            **_replacing_disjoint_untrusted(ReverifyGateReason.docs_delta),
        )

        data = decision.event_data()

        assert (data['docs_replaced'], data['blockers'], data['overlap']) == (
            'disjoint_untrusted', list(_BLOCKERS), [],
        )

    @pytest.mark.parametrize('reason', sorted(set(ReverifyGateReason) - _SKIPS), ids=str)
    def test_a_passing_verify_clears_as_its_reason_names(self, reason: ReverifyGateReason) -> None:
        expected = {
            ReverifyGateReason.docs_delta: GateClearance.docs_delta,
            ReverifyGateReason.same_tree_history_leg: GateClearance.history_leg,
        }.get(reason, GateClearance.reverified)

        assert reason.verified_clearance is expected

    @pytest.mark.parametrize('reason', sorted(_SKIPS), ids=str)
    def test_a_skip_runs_no_verify_so_has_no_verified_clearance(self, reason: ReverifyGateReason) -> None:
        with pytest.raises(ValueError, match=str(reason)):
            _ = reason.verified_clearance

    @pytest.mark.parametrize('reason', list(ReverifyGateReason), ids=str)
    def test_only_a_skip_yields_a_clearance(self, reason: ReverifyGateReason) -> None:
        expected = {
            ReverifyGateReason.same_tree: GateClearance.same_tree,
            ReverifyGateReason.disjoint: GateClearance.disjoint,
        }.get(reason)

        assert reason.skip_clearance is expected
        assert reason.reverifies is (expected is None)
        assert _CONSISTENT_DECISIONS[reason].reverifies is reason.reverifies

    @pytest.mark.parametrize('reason', list(ReverifyGateReason), ids=str)
    def test_a_decision_dispatches_exactly_when_its_reason_runs_the_full_gate(
        self, reason: ReverifyGateReason,
    ) -> None:
        decision = _CONSISTENT_DECISIONS[reason]

        assert decision.dispatches is (reason in _DISPATCHES)
        assert decision.dispatches is reason.runs_full_gate

    @pytest.mark.parametrize('reason', sorted(set(ReverifyGateReason) - _DISPATCHES), ids=str)
    def test_a_dispatch_refuses_a_decision_that_does_not_dispatch_by_name(
        self, reason: ReverifyGateReason,
    ) -> None:
        with pytest.raises(ValueError) as refused:
            ReverifyDispatch(_CONSISTENT_DECISIONS[reason])

        message = str(refused.value)
        for fact in (_CONSISTENT_DECISIONS[reason].task_id, str(reason)):
            assert fact in message, message

    @pytest.mark.parametrize('reason', sorted(_DISPATCHES), ids=str)
    def test_a_dispatch_carries_the_decision_it_was_made_on(
        self, reason: ReverifyGateReason,
    ) -> None:
        decision = _CONSISTENT_DECISIONS[reason]

        assert ReverifyDispatch(decision).decision is decision

    def test_the_history_leg_clearance_is_earned_by_running_the_leg_never_by_a_skip(
        self,
    ) -> None:
        assert GateClearance.history_leg.value == 'history_leg'
        assert all(
            reason.skip_clearance is not GateClearance.history_leg
            for reason in ReverifyGateReason
        )

    def test_emit_writes_one_runs_db_row(self, tmp_path: Path) -> None:
        store = EventStore(tmp_path / 'runs.db', 'run-5064')
        decision = _CONSISTENT_DECISIONS[ReverifyGateReason.overlap]

        emit_reverify_gate_decision(store, decision)

        [row] = store.fetch_events_by_type(EventType.merge_reverify_gate)
        assert row['task_id'] == decision.task_id
        assert row['phase'] == 'merge'
        assert row['data'] == decision.event_data()

    def test_emit_without_a_store_is_a_no_op(self) -> None:
        emit_reverify_gate_decision(None, _CONSISTENT_DECISIONS[ReverifyGateReason.disjoint])


# ─── The gate itself, over a real repo ──────────────────────────────────────

_SHARED_LINES = 20
_SEED = RepoSeed(
    files=(
        ('README.md', '# Test\n'),
        ('shared.txt', ''.join(f'shared line {n}\n' for n in range(1, _SHARED_LINES + 1))),
    ),
    message='Initial commit',
)
_GIT = GitConfig(
    main_branch='main', branch_prefix='task/', worktree_dir='.worktrees',
    push_after_advance=False,
)
_GATE_LOGGER = 'orchestrator.merge_lane'

Drift = Callable[[Path], str]


def _git(cwd: Path, *args: str) -> str:
    env = git_env_with_ceiling(cwd)
    for key in git_redirect_env(env):
        del env[key]
    completed = subprocess.run(
        ['git', *args], cwd=cwd, env=env, check=True, capture_output=True, text=True,
    )
    return completed.stdout.strip()


def _edit_shared_line(root: Path, line_no: int, text: str) -> str:
    path = root / 'shared.txt'
    lines = path.read_text().splitlines(keepends=True)
    lines[line_no - 1] = f'{text}\n'
    path.write_text(''.join(lines))
    _git(root, 'add', '--', 'shared.txt')
    _git(root, 'commit', '-m', f'edit shared line {line_no}')
    return _git(root, 'rev-parse', 'HEAD')


def _drift_on_the_branchs_file(repo: Path) -> str:
    return _edit_shared_line(repo, 18, 'shared line 18, edited on main')


def _drift_elsewhere(repo: Path) -> str:
    (repo / 'unrelated.txt').write_text('drift\n')
    _git(repo, 'add', '--', 'unrelated.txt')
    _git(repo, 'commit', '-m', 'drift: unrelated direct commit')
    return _git(repo, 'rev-parse', 'HEAD')


_MAIN_SOURCE_FILE = 'app.py'


def _drift_adding_a_source_file(repo: Path) -> str:
    (repo / _MAIN_SOURCE_FILE).write_text('VALUE = 1\n')
    _git(repo, 'add', '--', _MAIN_SOURCE_FILE)
    _git(repo, 'commit', '-m', 'drift: a source file lands on main')
    return _git(repo, 'rev-parse', 'HEAD')


def _queue_landed(drift: Drift) -> Drift:
    def landed(repo: Path) -> str:
        sha = drift(repo)
        note_queue_verified_main_tip(repo, sha)
        return sha
    return landed


@dataclasses.dataclass(frozen=True)
class _Scene:
    repo: Path
    git_ops: GitOps
    store: EventStore

    def config(self, **overrides: Any) -> OrchestratorConfig:
        return lane_scene_config(self.repo, _GIT, **overrides)

    def gate_rows(self) -> list[dict[str, Any]]:
        return [
            {'task_id': row['task_id'], **row['data']}
            for row in self.store.fetch_events_by_type(EventType.merge_reverify_gate)
        ]

    def verify_rows(self, merge_sha: str) -> list[dict[str, Any]]:
        return [
            row['data'] for row in self.store.fetch_events_by_type(EventType.merge_verify)
            if row['data'].get('merge_sha') == merge_sha
        ]


def _scene(tmp_path: Path) -> _Scene:
    repo = seed_repo(tmp_path / 'repo', _SEED)
    return _Scene(
        repo=repo, git_ops=GitOps(_GIT, repo),
        store=EventStore(tmp_path / 'runs.db', 'run-5064'),
    )


def _request(config: OrchestratorConfig, task_id: str, worktree: Path) -> MergeRequest:
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(task_id, _GIT.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
    )


@dataclasses.dataclass(frozen=True)
class _Rebased:
    """A verified merge commit, rebased onto a main that moved under its verify."""

    request: MergeRequest
    merge_wt: Path
    verified: str
    rebased_from: str
    rebased_onto: str
    rebased_sha: str


@contextlib.asynccontextmanager
async def _rebased_merge(
    scene: _Scene, config: OrchestratorConfig, drift: Drift,
) -> AsyncIterator[_Rebased]:
    task_id = 'gate-5064'
    branch_wt = (await scene.git_ops.create_worktree(task_id)).path
    _edit_shared_line(branch_wt, 2, 'shared line 2, edited by the branch')
    merged = await scene.git_ops.merge_to_main(branch_wt, task_id)
    assert merged.success and merged.merge_worktree is not None, merged
    merge_wt = merged.merge_worktree
    try:
        rebased_from = _git(scene.repo, 'rev-parse', 'main')
        verified = _git(merge_wt, 'rev-parse', 'HEAD')
        rebased_onto = drift(scene.repo)
        _git(merge_wt, 'rebase', rebased_onto)
        yield _Rebased(
            request=_request(config, task_id, branch_wt),
            merge_wt=merge_wt,
            verified=verified,
            rebased_from=rebased_from,
            rebased_onto=rebased_onto,
            rebased_sha=_git(merge_wt, 'rev-parse', 'HEAD'),
        )
    finally:
        if merge_wt.exists():
            await scene.git_ops.cleanup_merge_worktree(merge_wt)


@dataclasses.dataclass
class _CountedVerify:
    """``run_post_merge_verify`` on *verifier* and the scene's store, noting each call's leg."""

    store: EventStore
    verifier: FakeVerifier
    history_legs: list[str | None] = dataclasses.field(default_factory=list)

    async def __call__(self, *args: Any, **kwargs: Any) -> MergeOutcome | None:
        self.history_legs.append(kwargs.get('history_leg_command'))
        return await run_post_merge_verify(
            *args, verifier=self.verifier, event_store=self.store, **kwargs,
        )


async def _gate_result(
    scene: _Scene,
    rebased: _Rebased,
    run_post_merge_verify: Callable[..., Awaitable[MergeOutcome | None]],
    *,
    merge_sha: str | None = None,
    rebased_from: str | None = None,
    timeouts: dict[str, int] | None = None,
    max_enospc: int = 1,
    dispatch_reverify: bool = False,
) -> MergeOutcome | GateClearance | ReverifyDispatch:
    """Run the gate; *dispatch_reverify* False leaves the keyword out entirely."""
    gate = functools.partial(
        _reverify_rebased_tree,
        scene.git_ops, rebased.request, rebased.merge_wt,
        verified_merge_sha=rebased.verified,
        rebased_from=rebased.rebased_from if rebased_from is None else rebased_from,
        rebased_onto=rebased.rebased_onto,
        timeouts={} if timeouts is None else timeouts,
        enospc_retries={},
        max_timeouts=3,
        max_enospc=max_enospc,
        merge_sha=rebased.rebased_sha if merge_sha is None else merge_sha,
        run_post_merge_verify=run_post_merge_verify,
        event_store=scene.store,
    )
    if dispatch_reverify:
        return await gate(dispatch_reverify=True)
    return await gate()


async def _gate(
    scene: _Scene,
    rebased: _Rebased,
    verifier: FakeVerifier,
    *,
    merge_sha: str | None = None,
    rebased_from: str | None = None,
    timeouts: dict[str, int] | None = None,
    max_enospc: int = 1,
) -> MergeOutcome | GateClearance:
    result = await _gate_result(
        scene, rebased, _CountedVerify(scene.store, verifier),
        merge_sha=merge_sha, rebased_from=rebased_from,
        timeouts=timeouts, max_enospc=max_enospc,
    )
    assert not isinstance(result, ReverifyDispatch), result
    return result


def _check_out_the_verified_tree(scene: _Scene, rebased: _Rebased) -> str:
    """Put *rebased*'s merge worktree on a new commit over the drift carrying the verified tree."""
    same_tree_sha = _git(
        scene.repo, 'commit-tree', f'{rebased.verified}^{{tree}}',
        '-p', rebased.rebased_onto, '-m', 'same tree',
    )
    _git(rebased.merge_wt, 'reset', '--hard', same_tree_sha)
    return same_tree_sha


def _history_leg_config(
    scene: _Scene, command: str, *, history_pure: bool = True, **overrides: Any,
) -> OrchestratorConfig:
    return scene.config(
        merge_verify_breadth='full', merge_gate_history_pure=history_pure,
        merge_gate_history_test_command=command, **overrides,
    )


def _scoped_to(rebased: _Rebased, module: ModuleConfig, task_files: list[str]) -> _Rebased:
    """*rebased* with its request scoped to *module* and *task_files*."""
    request = dataclasses.replace(
        rebased.request, module_configs=[module], task_files=task_files,
    )
    return dataclasses.replace(rebased, request=request)


@pytest.mark.asyncio
class TestReverifyGateRecordsItsDecision:
    async def test_an_overlap_fire_records_its_decision_and_one_verify(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        # The narrow gate pinned off, whatever DF's yaml says, so the row's docs_miss is fixed.
        config = scene.config(merge_verify_breadth='scoped', narrow_merge_gate=NarrowMergeGateConfig())
        async with _rebased_merge(scene, config, _drift_on_the_branchs_file) as rebased:
            clearance = await _gate(scene, rebased, verifier)

        assert clearance is GateClearance.reverified, clearance
        assert verifier.entered_count == 1
        assert scene.gate_rows() == [{
            'task_id': rebased.request.task_id,
            'reason': 'overlap',
            'reverify': True,
            'full_gate': True,
            'merge_sha': rebased.rebased_sha,
            'verified_merge_sha': rebased.verified,
            'rebased_from': rebased.rebased_from,
            'rebased_onto': rebased.rebased_onto,
            'overlap': ['shared.txt'],
            'overlap_total': 1,
            'blockers': [],
            'docs_paths': [],
            'docs_paths_total': 0,
            'docs_commands': None,
            'docs_miss': {'reason': str(MissReason.DISABLED), 'path': None},
            'docs_replaced': None,
        }]
        [verify] = scene.verify_rows(rebased.rebased_sha)
        assert verify['passed'] is True

    async def test_a_trusted_disjoint_skip_is_recorded_at_info_with_no_verify(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        async with _rebased_merge(
            scene, scene.config(merge_verify_breadth='scoped'), _queue_landed(_drift_elsewhere),
        ) as rebased:
            with caplog.at_level(logging.INFO, logger=_GATE_LOGGER):
                clearance = await _gate(scene, rebased, verifier)

        assert clearance is GateClearance.disjoint, clearance
        assert verifier.entered_count == 0
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify'], row['overlap'], row['blockers']) == (
            'disjoint', False, [], [],
        )
        assert scene.verify_rows(rebased.rebased_sha) == []
        assert any(
            record.levelno == logging.INFO
            and rebased.request.task_id in record.getMessage()
            and 'disjoint' in record.getMessage()
            for record in caplog.records
        ), [record.getMessage() for record in caplog.records]

    async def test_an_untrusted_disjoint_fire_records_the_failed_premise(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        async with _rebased_merge(
            scene, scene.config(merge_verify_breadth='scoped'), _drift_elsewhere,
        ) as rebased:
            clearance = await _gate(scene, rebased, FakeVerifier())

        assert clearance is GateClearance.reverified, clearance
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify'], row['overlap']) == (
            'disjoint_untrusted', True, [],
        )
        [blocker] = row['blockers']
        assert 'unverified drift' in blocker
        assert len(scene.verify_rows(rebased.rebased_sha)) == 1

    async def test_a_tip_another_repositorys_queue_landed_does_not_vouch_for_this_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for clock in ('GIT_AUTHOR_DATE', 'GIT_COMMITTER_DATE'):
            monkeypatch.setenv(clock, '1700000000 +0000')
        landed = _scene(tmp_path / 'landed')
        async with _rebased_merge(
            landed, landed.config(merge_verify_breadth='scoped'), _queue_landed(_drift_elsewhere),
        ) as landed_rebased:
            assert await _gate(landed, landed_rebased, FakeVerifier()) is GateClearance.disjoint

        fresh = _scene(tmp_path / 'fresh')
        async with _rebased_merge(
            fresh, fresh.config(merge_verify_breadth='scoped'), _drift_elsewhere,
        ) as fresh_rebased:
            assert fresh_rebased.rebased_onto == landed_rebased.rebased_onto, (
                'vacuous without the collision: both repositories must hold one '
                'byte-identical drift commit'
            )
            clearance = await _gate(fresh, fresh_rebased, FakeVerifier())

        assert clearance is GateClearance.reverified, clearance
        [row] = fresh.gate_rows()
        assert row['reason'] == 'disjoint_untrusted'
        [blocker] = row['blockers']
        assert 'unverified drift' in blocker
        assert len(fresh.verify_rows(fresh_rebased.rebased_sha)) == 1

    async def test_a_failed_overlap_probe_fires_with_no_paths_recorded(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        async with _rebased_merge(
            scene, scene.config(merge_verify_breadth='scoped'), _drift_on_the_branchs_file,
        ) as rebased:
            clearance = await _gate(scene, rebased, FakeVerifier(), rebased_from='')

        assert clearance is GateClearance.reverified, clearance
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify'], row['overlap'], row['overlap_total']) == (
            'overlap_unknown', True, [], 0,
        )
        assert len(scene.verify_rows(rebased.rebased_sha)) == 1

    async def test_a_red_fire_records_its_decision_and_its_failing_verify(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        async with _rebased_merge(
            scene, scene.config(merge_verify_breadth='scoped'), _drift_on_the_branchs_file,
        ) as rebased:
            outcome = await _gate(
                scene, rebased, FakeVerifier(default=fails(category='pytest', summary='red')),
            )

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.status == 'blocked', outcome
        [row] = scene.gate_rows()
        assert row['reason'] == 'overlap'
        verifies = scene.verify_rows(rebased.rebased_sha)
        assert verifies and all(verify['passed'] is False for verify in verifies), verifies

    async def test_a_same_tree_skip_is_recorded_with_no_verify(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        async with _rebased_merge(
            scene,
            scene.config(
                merge_verify_breadth='full', merge_gate_history_pure=True,
                merge_gate_history_test_command=None,
            ),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _git(
                scene.repo, 'commit-tree', f'{rebased.verified}^{{tree}}',
                '-p', rebased.rebased_onto, '-m', 'same tree',
            )
            clearance = await _gate(scene, rebased, verifier, merge_sha=same_tree_sha)

        assert clearance is GateClearance.same_tree, clearance
        assert verifier.entered_count == 0
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify'], row['merge_sha'], row['verified_merge_sha']) == (
            'same_tree', False, same_tree_sha, rebased.verified,
        )
        assert scene.verify_rows(same_tree_sha) == []

    async def test_a_same_tree_is_not_a_skip_when_the_gate_reads_history(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        async with _rebased_merge(
            scene,
            scene.config(merge_verify_breadth='full', merge_gate_history_pure=False),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _git(
                scene.repo, 'commit-tree', f'{rebased.verified}^{{tree}}',
                '-p', rebased.rebased_onto, '-m', 'same tree',
            )
            clearance = await _gate(scene, rebased, FakeVerifier(), merge_sha=same_tree_sha)

        assert clearance is GateClearance.reverified, clearance
        [row] = scene.gate_rows()
        assert row['reason'] == 'disjoint_untrusted', row
        assert len(scene.verify_rows(same_tree_sha)) == 1

    async def test_a_same_tree_under_a_declared_history_leg_runs_only_the_leg(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        leg_head = tmp_path / 'leg-head'
        async with _rebased_merge(
            scene, _history_leg_config(scene, f'git rev-parse HEAD > {leg_head}'),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            clearance = await _gate(scene, rebased, verifier, merge_sha=same_tree_sha)

        assert clearance is GateClearance.history_leg, clearance
        assert verifier.entered_count == 0
        assert leg_head.read_text().strip() == same_tree_sha
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify'], row['merge_sha'], row['verified_merge_sha']) == (
            'same_tree_history_leg', True, same_tree_sha, rebased.verified,
        )
        [verify_row] = scene.verify_rows(same_tree_sha)
        assert (verify_row['passed'], verify_row['runner']) == (True, 'history-leg'), verify_row

    async def test_a_red_history_leg_blocks_and_cleans_up_the_merge_worktree(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        async with _rebased_merge(
            scene, _history_leg_config(scene, 'exit 3'), _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            outcome = await _gate(scene, rebased, verifier, merge_sha=same_tree_sha)
            merge_wt_survived = rebased.merge_wt.exists()

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.status == 'blocked', outcome
        assert outcome.reason.startswith('Post-merge verification failed'), outcome.reason
        assert 'history leg' in outcome.reason, outcome.reason
        assert not merge_wt_survived
        assert verifier.entered_count == 0

    async def test_the_disk_guard_runs_before_a_history_leg(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        disk_reason = f'{TRANSIENT_INFRA_REASON_PREFIX}: pre-verify disk guard (test)'
        leg_head = tmp_path / 'leg-head'
        async with _rebased_merge(
            scene, _history_leg_config(scene, f'git rev-parse HEAD > {leg_head}'),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            outcome = await _gate(
                scene, rebased, FakeVerifier(disk_reason=disk_reason), merge_sha=same_tree_sha,
            )
            merge_wt_survived = rebased.merge_wt.exists()

        assert not isinstance(outcome, GateClearance), outcome
        assert (outcome.status, outcome.reason, outcome.verify_skipped) == (
            'blocked', disk_reason, True,
        )
        assert not leg_head.exists()
        assert not merge_wt_survived

    async def test_a_persistent_enospc_history_leg_is_retried_once_then_held_as_infra(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        runs = tmp_path / 'runs'
        leg = (
            f"echo run >> {runs}; "
            f"echo 'OSError: [Errno 28] No space left on device' >&2; exit 1"
        )
        async with _rebased_merge(
            scene, _history_leg_config(scene, leg), _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            outcome = await _gate(
                scene, rebased, FakeVerifier(), merge_sha=same_tree_sha, max_enospc=1,
            )
            merge_wt_survived = rebased.merge_wt.exists()

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.reason.startswith(TRANSIENT_INFRA_REASON_PREFIX), outcome.reason
        assert runs.read_text().splitlines() == ['run', 'run']
        assert not merge_wt_survived

    async def test_a_persistent_infra_transient_history_leg_is_retried_then_held(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        runs = tmp_path / 'runs'
        leg = f"echo run >> {runs}; echo 'INTERNALERROR> boom'; exit 3"
        async with _rebased_merge(
            scene, _history_leg_config(scene, leg), _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            outcome = await _gate(
                scene, rebased, FakeVerifier(), merge_sha=same_tree_sha, max_enospc=1,
            )

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.reason.startswith(TRANSIENT_INFRA_REASON_PREFIX), outcome.reason
        assert FailureCategory.PYTEST_INTERNALERROR.value in outcome.reason, outcome.reason
        assert runs.read_text().splitlines() == ['run', 'run']

    async def test_a_timed_out_history_leg_feeds_the_timeout_loop_breaker(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        timeouts: dict[str, int] = {}
        async with _rebased_merge(
            scene,
            _history_leg_config(scene, 'sleep 60', merge_verify_cold_command_timeout_secs=2),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            outcome = await _gate(
                scene, rebased, FakeVerifier(), merge_sha=same_tree_sha, timeouts=timeouts,
            )

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.status == 'blocked', outcome
        assert '[category: ' in outcome.reason, outcome.reason
        assert timeouts == {rebased.request.task_id: 1}

    async def test_a_red_history_leg_is_main_red_when_the_tasks_own_commands_reproduce_it(
        self, tmp_path: Path,
    ) -> None:
        """The probe re-runs the task's scoped module_configs on main, not the leg; here they agree."""
        scene = _scene(tmp_path)
        red_on_main = 'echo red-on-main; exit 3'
        config = _history_leg_config(scene, red_on_main).model_copy(
            update={'escalate_preexisting_main_break': True},
        )
        async with _rebased_merge(scene, config, _drift_adding_a_source_file) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            scoped = _scoped_to(
                rebased, ModuleConfig(prefix='', test_command=red_on_main), [_MAIN_SOURCE_FILE],
            )
            outcome = await _gate(scene, scoped, FakeVerifier(), merge_sha=same_tree_sha)

        assert not isinstance(outcome, GateClearance), outcome
        assert outcome.reason.startswith(MAIN_HEALTH_RED_REASON_PREFIX), outcome.reason
        assert outcome.disposition is MergeFailureDisposition.MAIN_RED, outcome

    async def test_a_declared_history_leg_does_not_run_when_the_tree_moved(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        leg_head = tmp_path / 'leg-head'
        async with _rebased_merge(
            scene, _history_leg_config(scene, f'git rev-parse HEAD > {leg_head}'),
            _drift_elsewhere,
        ) as rebased:
            clearance = await _gate(scene, rebased, verifier)

        assert clearance is GateClearance.reverified, clearance
        assert verifier.entered_count == 1
        assert not leg_head.exists()

    async def test_a_declared_history_leg_does_not_run_unless_the_gate_is_history_pure(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        leg_head = tmp_path / 'leg-head'
        async with _rebased_merge(
            scene,
            _history_leg_config(scene, f'git rev-parse HEAD > {leg_head}', history_pure=False),
            _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            clearance = await _gate(scene, rebased, FakeVerifier(), merge_sha=same_tree_sha)

        assert clearance is GateClearance.reverified, clearance
        [row] = scene.gate_rows()
        assert row['reason'] == 'disjoint_untrusted', row
        assert not leg_head.exists()


_SCOPED = {'merge_verify_breadth': 'scoped'}


@pytest.mark.asyncio
class TestTheReverifyArmCanBeHandedBackAsADispatch:
    """``dispatch_reverify=True`` returns a full re-verify as data and runs only skips and legs."""

    @pytest.mark.parametrize(
        ('drift', 'rebased_from_override', 'reason'),
        [
            pytest.param(
                _drift_on_the_branchs_file, None, ReverifyGateReason.overlap, id='overlap',
            ),
            pytest.param(
                _drift_on_the_branchs_file, '', ReverifyGateReason.overlap_unknown,
                id='overlap-unknown',
            ),
            pytest.param(
                _drift_elsewhere, None, ReverifyGateReason.disjoint_untrusted,
                id='disjoint-untrusted',
            ),
        ],
    )
    async def test_a_full_reverify_is_returned_as_a_dispatch_with_no_verify_run(
        self,
        tmp_path: Path,
        drift: Drift,
        rebased_from_override: str | None,
        reason: ReverifyGateReason,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        async with _rebased_merge(scene, scene.config(**_SCOPED), drift) as rebased:
            result = await _gate_result(
                scene, rebased, verify,
                rebased_from=rebased_from_override, dispatch_reverify=True,
            )

        assert isinstance(result, ReverifyDispatch), result
        decision = result.decision
        assert decision.reason is reason
        assert (
            decision.task_id, decision.merge_sha, decision.verified_merge_sha,
            decision.rebased_from, decision.rebased_onto,
        ) == (
            rebased.request.task_id, rebased.rebased_sha, rebased.verified,
            rebased.rebased_from if rebased_from_override is None else rebased_from_override,
            rebased.rebased_onto,
        )
        [row] = scene.gate_rows()
        assert row == {'task_id': decision.task_id, **decision.event_data()}
        assert row['reverify'] is True
        assert verify.history_legs == []
        assert verifier.entered_count == 0
        assert scene.verify_rows(rebased.rebased_sha) == []

    async def test_a_same_tree_skip_still_clears_with_no_verify(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        config = scene.config(
            merge_verify_breadth='full', merge_gate_history_pure=True,
            merge_gate_history_test_command=None,
        )
        async with _rebased_merge(scene, config, _drift_elsewhere) as rebased:
            same_tree_sha = _git(
                scene.repo, 'commit-tree', f'{rebased.verified}^{{tree}}',
                '-p', rebased.rebased_onto, '-m', 'same tree',
            )
            result = await _gate_result(
                scene, rebased, verify, merge_sha=same_tree_sha, dispatch_reverify=True,
            )

        assert result is GateClearance.same_tree, result
        assert (verify.history_legs, verifier.entered_count) == ([], 0)
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify']) == ('same_tree', False)

    async def test_a_trusted_disjoint_skip_still_clears_with_no_verify(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        async with _rebased_merge(
            scene, scene.config(**_SCOPED), _queue_landed(_drift_elsewhere),
        ) as rebased:
            result = await _gate_result(scene, rebased, verify, dispatch_reverify=True)

        assert result is GateClearance.disjoint, result
        assert (verify.history_legs, verifier.entered_count) == ([], 0)
        [row] = scene.gate_rows()
        assert (row['reason'], row['reverify']) == ('disjoint', False)

    async def test_a_history_leg_still_runs_only_the_leg_and_clears_on_it(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        leg_head = tmp_path / 'leg-head'
        leg = f'git rev-parse HEAD > {leg_head}'
        async with _rebased_merge(
            scene, _history_leg_config(scene, leg), _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            result = await _gate_result(
                scene, rebased, verify, merge_sha=same_tree_sha, dispatch_reverify=True,
            )

        assert result is GateClearance.history_leg, result
        assert verify.history_legs == [leg]
        assert verifier.entered_count == 0
        assert leg_head.read_text().strip() == same_tree_sha

    async def test_a_red_history_leg_still_ends_the_attempt(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        async with _rebased_merge(
            scene, _history_leg_config(scene, 'exit 3'), _drift_elsewhere,
        ) as rebased:
            same_tree_sha = _check_out_the_verified_tree(scene, rebased)
            result = await _gate_result(
                scene, rebased, verify, merge_sha=same_tree_sha, dispatch_reverify=True,
            )

        assert isinstance(result, MergeOutcome), result
        assert result.status == 'blocked', result
        assert verify.history_legs == ['exit 3']
        assert verifier.entered_count == 0

    async def test_without_the_opt_in_an_overlap_fire_still_reverifies_inline(
        self, tmp_path: Path,
    ) -> None:
        """The train contract: ``worker.py::_advance_train`` never passes the keyword."""
        scene = _scene(tmp_path)
        verifier = FakeVerifier()
        verify = _CountedVerify(scene.store, verifier)
        async with _rebased_merge(
            scene, scene.config(**_SCOPED), _drift_on_the_branchs_file,
        ) as rebased:
            result = await _gate_result(scene, rebased, verify)

        assert result is GateClearance.reverified, result
        assert verify.history_legs == [None]
        assert verifier.entered_count == 1
        [verify_row] = scene.verify_rows(rebased.rebased_sha)
        assert verify_row['passed'] is True


# ─── Both production call sites hand the worker's store to the gate ─────────


async def _through_the_lane(
    scene: _Scene, request: MergeRequest, drift: Drift,
) -> MergeOutcome:
    """Merge *request* through the lane; every verify passes, the first moving main by *drift*."""

    async def moves_main_then_passes(*args: Any, **kwargs: Any) -> VerifyResult:
        drift(scene.repo)
        return passes().result

    queue: asyncio.Queue[Any] = asyncio.Queue()
    verifier = FakeVerifier(sequence=[delegates_to(moves_main_then_passes)])
    lane = make_lane(scene.git_ops, queue, verifier=verifier, event_store=scene.store)
    return await merge_through_lane(lane, queue, request)


@pytest.mark.asyncio
class TestSingleBranchGateIsRecorded:
    async def test_an_overlap_fire_through_the_lane_writes_its_decision_and_its_verify(
        self, tmp_path: Path,
    ) -> None:
        scene = _scene(tmp_path)
        config = scene.config(merge_verify_breadth='scoped', merge_verify_min_free_disk_bytes=0)
        branch_wt = (await scene.git_ops.create_worktree('lane-5064')).path
        _edit_shared_line(branch_wt, 2, 'shared line 2, edited by the branch')
        outcome = await _through_the_lane(
            scene, _request(config, 'lane-5064', branch_wt), _drift_on_the_branchs_file,
        )

        assert outcome.status == 'done', outcome
        landed = _git(scene.repo, 'rev-parse', 'main')
        [row] = scene.gate_rows()
        assert (row['task_id'], row['reason'], row['reverify'], row['overlap']) == (
            'lane-5064', 'overlap', True, ['shared.txt'],
        )
        assert row['merge_sha'] == landed
        [reverify] = scene.verify_rows(landed)
        assert reverify['passed'] is True

    async def test_a_same_tree_skip_through_the_lane_is_recorded(self, tmp_path: Path) -> None:
        scene = _scene(tmp_path)
        config = scene.config(
            merge_verify_breadth='full', merge_gate_history_pure=True,
            merge_gate_history_test_command=None,
        )
        head_wt = (await scene.git_ops.create_worktree('head')).path
        head_commit = _edit_shared_line(head_wt, 2, 'shared line 2, edited by the head')
        follower_wt = (await scene.git_ops.create_worktree('follower')).path
        _git(follower_wt, 'merge', '--ff-only', head_commit)
        _edit_shared_line(follower_wt, 10, 'shared line 10, edited by the follower')

        def lands_the_heads_patch(repo: Path) -> str:
            _git(repo, 'cherry-pick', '-x', head_commit)
            return _git(repo, 'rev-parse', 'HEAD')

        outcome = await _through_the_lane(
            scene, _request(config, 'follower', follower_wt), lands_the_heads_patch,
        )

        assert outcome.status == 'done', outcome
        [row] = scene.gate_rows()
        assert (row['task_id'], row['reason'], row['reverify']) == ('follower', 'same_tree', False)
        assert row['merge_sha'] == _git(scene.repo, 'rev-parse', 'main')
