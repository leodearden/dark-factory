"""The merge lane's type-check gates, driven through the lane's production
``VerifyPort`` and the ``MergeLane`` facade, over real commands that leave a
trace."""
from __future__ import annotations

import asyncio
import logging
import shlex
import subprocess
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
    merge_through_lane,
    running_lane,
)
from _orch_helpers import wait_responsive
from _poll_responsive import poll_responsive

from orchestrator.config import GitConfig, MergeDeepConfig, ModuleConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import (
    POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX,
    MergeOutcome,
    MergeRequest,
    QueuedBranch,
)
from orchestrator.merge_lane.gates import PostMergePyrightResult, note_queue_verified_main_tip
from orchestrator.merge_lane.worker import PRODUCTION_VERIFIER
from orchestrator.verify import VerifyResult
from orchestrator.verify_evidence import Leg, UnitOutcome, UnitTier, VerifyUnit, module_leg_name
from orchestrator.verify_plan import derive_verify_plan

GIT_CONFIG = GitConfig(
    main_branch='main',
    branch_prefix='task/',
    remote='origin',
    worktree_dir='.worktrees',
    push_after_advance=False,
)

_HANG = 'sleep 60'
_IMPATIENT_SECS = 5.0
"""Cuts ``_HANG`` off, yet gives a loaded host time to spawn a shell."""


def _config(root: Path, **overrides: Any) -> OrchestratorConfig:
    """A lane-scene config that never runs the operational cold preprovision.

    The autouse ``_isolate_orch_config`` loads the operational yaml, whose
    ``verify_cold_preprovision_command`` would run on every merge verify.
    """
    return lane_scene_config(
        root, GIT_CONFIG, verify_cold_preprovision_command='', **overrides,
    )


def _impatient(root: Path, **extra: Any) -> OrchestratorConfig:
    """``_config`` with every per-command verify budget at ``_IMPATIENT_SECS``."""
    return _config(
        root,
        verify_command_timeout_secs=_IMPATIENT_SECS,
        verify_cold_command_timeout_secs=_IMPATIENT_SECS,
        merge_verify_cold_command_timeout_secs=_IMPATIENT_SECS,
        **extra,
    )


def _module(
    prefix: str,
    *,
    type_cmd: str,
    test_cmd: str | None = None,
    lint_cmd: str | None = None,
) -> ModuleConfig:
    return ModuleConfig(
        prefix=prefix,
        test_command=test_cmd,
        lint_command=lint_cmd,
        type_check_command=type_cmd,
    )


def _at(trace: Path, name: str) -> str:
    return shlex.quote(str(trace / name))


async def _typecheck(
    worktree: Path,
    config: OrchestratorConfig,
    modules: list[ModuleConfig],
    *,
    block_on_timeout: bool,
) -> PostMergePyrightResult:
    return await PRODUCTION_VERIFIER.run_unscoped_typechecks(
        worktree, config, modules, block_on_timeout=block_on_timeout,
    )


@pytest.fixture
def trace(tmp_path: Path) -> Path:
    """Where the commands leave their marks, outside the worktree."""
    path = tmp_path / 'trace'
    path.mkdir()
    return path


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    path = tmp_path / 'wt'
    path.mkdir()
    return path


@pytest.mark.asyncio
async def test_only_the_type_check_leg_runs(
    tmp_path: Path, trace: Path, worktree: Path,
) -> None:
    module = _module(
        'pkg',
        type_cmd=f'touch {_at(trace, "type")}',
        test_cmd=f'touch {_at(trace, "test")}',
        lint_cmd=f'touch {_at(trace, "lint")}',
    )

    result = await _typecheck(
        worktree, _config(tmp_path), [module], block_on_timeout=True,
    )

    assert sorted(p.name for p in trace.iterdir()) == ['type']
    assert result.failing_subprojects == []
    assert result.timed_out_subprojects == []


@pytest.mark.asyncio
async def test_the_type_check_runs_in_the_merge_role(
    tmp_path: Path, trace: Path, worktree: Path,
) -> None:
    module = _module(
        'pkg', type_cmd=f'printf %s "$DF_VERIFY_ROLE" > {_at(trace, "role")}',
    )

    await _typecheck(worktree, _config(tmp_path), [module], block_on_timeout=True)

    assert (trace / 'role').read_text() == 'merge'


@pytest.mark.asyncio
async def test_the_type_check_gets_the_merge_verify_budget(
    tmp_path: Path, worktree: Path,
) -> None:
    config = _config(
        tmp_path,
        verify_command_timeout_secs=1.0,
        verify_cold_command_timeout_secs=1.0,
        merge_verify_cold_command_timeout_secs=60.0,
    )

    result = await _typecheck(
        worktree, config, [_module('pkg', type_cmd='sleep 3')], block_on_timeout=True,
    )

    assert result.timed_out_subprojects == []
    assert result.failing_subprojects == []


@pytest.mark.asyncio
async def test_a_timed_out_type_check_is_not_retried(
    tmp_path: Path, trace: Path, worktree: Path,
) -> None:
    module = _module('pkg', type_cmd=f'echo run >> {_at(trace, "runs")}; {_HANG}')

    result = await _typecheck(
        worktree, _impatient(tmp_path, verify_timeout_retries=2), [module],
        block_on_timeout=False,
    )

    assert (trace / 'runs').read_text().splitlines() == ['run']
    assert result.timed_out_subprojects == ['pkg']


@pytest.mark.asyncio
async def test_a_timed_out_subproject_does_not_hide_a_later_failure(
    tmp_path: Path, worktree: Path,
) -> None:
    modules = [_module('slow', type_cmd=_HANG), _module('red', type_cmd='exit 1')]

    result = await _typecheck(
        worktree, _impatient(tmp_path), modules, block_on_timeout=False,
    )

    assert result.timed_out_subprojects == ['slow']
    assert result.failing_subprojects == ['red']


@pytest.mark.asyncio
async def test_a_silent_failing_type_check_still_carries_a_detail(
    tmp_path: Path, worktree: Path,
) -> None:
    result = await _typecheck(
        worktree, _config(tmp_path), [_module('pkg', type_cmd='exit 3')],
        block_on_timeout=True,
    )

    assert result.failing_subprojects == ['pkg']
    assert result.detail.strip() != ''


BROKEN_CMD = 'test ! -e .BROKEN_UNION'
"""A type check that fails exactly when the landed tree carries the marker."""


@pytest.fixture
def git_ops(tmp_path: Path) -> GitOps:
    return GitOps(GIT_CONFIG, seed_repo(tmp_path / 'repo'))


def _request(
    task_id: str,
    worktree: Path,
    config: OrchestratorConfig,
    modules: list[ModuleConfig],
) -> MergeRequest:
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(task_id, config.git.branch_prefix),
        worktree=worktree,
        pre_rebased=False,
        task_files=None,
        module_configs=modules,
        config=config,
        result=asyncio.get_running_loop().create_future(),
    )


async def _branch_with(git_ops: GitOps, task_id: str, filename: str) -> Path:
    """A task worktree whose branch commits one file named *filename*."""
    worktree = (await git_ops.create_worktree(task_id)).path
    (worktree / filename).write_text(f'{filename}\n')
    await git_ops.commit(worktree, f'Add {filename}')
    return worktree


async def _merge(git_ops: GitOps, request: MergeRequest) -> MergeOutcome:
    """Merge *request* through a lane whose scoped verify passes.

    The post-advance type check is not a port call, so it still runs the
    request's real commands against the landed tree.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(git_ops, queue, verifier=FakeVerifier())
    return await merge_through_lane(lane, queue, request, timeout=60)


@pytest.mark.asyncio
async def test_the_blocked_reason_names_every_failing_subproject_and_the_landed_sha(
    git_ops: GitOps,
) -> None:
    task_id = 'tc6414-broken'
    worktree = await _branch_with(git_ops, task_id, '.BROKEN_UNION')
    config = _config(git_ops.project_root)
    modules = [
        _module('pkg-a', type_cmd=BROKEN_CMD),
        _module('pkg-b', type_cmd=BROKEN_CMD),
    ]

    outcome = await _merge(git_ops, _request(task_id, worktree, config, modules))
    landed = await git_ops.get_main_sha()

    assert outcome.status == 'blocked'
    assert outcome.reason.startswith(POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX)
    assert f'failed for pkg-a, pkg-b on {landed[:12]}. ' in outcome.reason


@pytest.mark.asyncio
async def test_a_timed_out_post_advance_check_lands_and_names_the_sha_and_task(
    git_ops: GitOps, caplog: pytest.LogCaptureFixture,
) -> None:
    task_id = 'tc6414-hang'
    worktree = await _branch_with(git_ops, task_id, 'mod.txt')
    config = _impatient(git_ops.project_root)
    request = _request(task_id, worktree, config, [_module('pkg', type_cmd=_HANG)])

    with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
        outcome = await _merge(git_ops, request)
    landed = await git_ops.get_main_sha()

    messages = [r.getMessage() for r in caplog.records if r.name == 'orchestrator.merge_lane']
    assert outcome.status == 'done'
    assert any(
        'failing open' in m and f'on {landed[:12]}' in m and f'task_id={task_id}' in m
        for m in messages
    ), messages


def _head_tree(worktree: Path) -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD^{tree}'],
        cwd=worktree, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _type_checked_green_by_the_scoped_leg(
    module: ModuleConfig, config: OrchestratorConfig,
) -> VerifyResult:
    """A passing scoped verify whose FULL_SUITE pyright of *module* ran green."""
    plan = derive_verify_plan(
        [f'{module.prefix}/mod.py'], [module], config, lambda _path: None, 'merge',
    )
    green = VerifyUnit(
        unit=module_leg_name(module.prefix, Leg.TYPE), tier=UnitTier.MODULE,
        key=None, outcome=UnitOutcome.RAN_GREEN,
    )
    return VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='ok',
        plan=plan.to_dict(), units=(green,),
    )


@pytest.mark.asyncio
async def test_a_passing_gate_reports_the_tree_it_checked(
    git_ops: GitOps, trace: Path,
) -> None:
    worktree = await _branch_with(git_ops, 'tc10998-tree', 'mod.txt')
    module = _module('pkg', type_cmd=f'echo ran >> {_at(trace, "runs")}')

    result = await _typecheck(
        worktree, _config(git_ops.project_root), [module], block_on_timeout=True,
    )

    assert (trace / 'runs').read_text().splitlines() == ['ran']
    assert not result.broken
    assert result.checked_tree == _head_tree(worktree)


@pytest.mark.asyncio
async def test_a_gate_with_no_type_command_still_reports_the_tree(git_ops: GitOps) -> None:
    worktree = await _branch_with(git_ops, 'tc10998-untyped', 'mod.txt')
    untyped = ModuleConfig(
        prefix='pkg', test_command=None, lint_command=None, type_check_command=None,
    )

    result = await _typecheck(
        worktree, _config(git_ops.project_root), [untyped], block_on_timeout=True,
    )

    assert result == PostMergePyrightResult(checked_tree=_head_tree(worktree))


@pytest.mark.asyncio
async def test_a_gate_the_scoped_leg_already_covered_still_reports_the_tree(
    git_ops: GitOps, trace: Path,
) -> None:
    worktree = await _branch_with(git_ops, 'tc10998-covered', 'mod.txt')
    config = _config(git_ops.project_root, merge_verify_breadth='full')
    module = _module('pkg', type_cmd=f'echo ran >> {_at(trace, "runs")}')

    result = await PRODUCTION_VERIFIER.run_unscoped_typechecks(
        worktree, config, [module], block_on_timeout=True,
        executed=_type_checked_green_by_the_scoped_leg(module, config),
    )

    assert not (trace / 'runs').exists()
    assert not result.broken
    assert result.checked_tree == _head_tree(worktree)


@pytest.mark.asyncio
async def test_a_gate_outside_a_git_worktree_reports_no_tree_and_says_why(
    tmp_path: Path, worktree: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(tmp_path)

    with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
        passing = await _typecheck(
            worktree, config, [_module('pkg', type_cmd='true')], block_on_timeout=True,
        )
        failing = await _typecheck(
            worktree, config, [_module('pkg', type_cmd='exit 1')], block_on_timeout=True,
        )

    assert (passing.checked_tree, passing.failing_subprojects) == (None, [])
    assert (failing.checked_tree, failing.failing_subprojects) == (None, ['pkg'])
    unreadable = [
        r.getMessage() for r in caplog.records
        if r.name == 'orchestrator.merge_lane' and 'no type-gate coverage' in r.getMessage()
    ]
    assert len(unreadable) == 2, unreadable
    assert all(f'HEAD in {worktree}' in m and 'rc=' in m for m in unreadable), unreadable


# ─── Whether a landing re-runs the check (task 10998) ───────────────────────


@pytest.fixture
def store(tmp_path: Path) -> EventStore:
    return EventStore(tmp_path / 'runs.db', 'run-10998')


def _traced(trace: Path) -> ModuleConfig:
    """A module whose type check leaves one line per run in the trace."""
    return _module('pkg', type_cmd=f'echo ran >> {_at(trace, "checks")}')


def _check_runs(trace: Path) -> int:
    path = trace / 'checks'
    return len(path.read_text().splitlines()) if path.exists() else 0


def _attempts(store: EventStore, task_id: str) -> list[dict[str, Any]]:
    return [
        row['data'] for row in store.fetch_events_by_type(EventType.merge_attempt)
        if row['task_id'] == task_id
    ]


def _done_row(store: EventStore, task_id: str) -> dict[str, Any]:
    [row] = [row for row in _attempts(store, task_id) if row['outcome'] == 'done']
    return row


async def _land(
    git_ops: GitOps,
    request: MergeRequest,
    store: EventStore,
    *,
    verifier: FakeVerifier,
    remote: FakeRemoteRunner | None = None,
) -> MergeOutcome:
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(
        git_ops, queue, verifier=verifier, event_store=store,
        remote_runners=None if remote is None else [remote],
    )
    return await merge_through_lane(lane, queue, request)


def _git_attempt(repo: Path, argv: tuple[str, ...]) -> tuple[str] | None:
    """One git command in *repo*: its stdout, or None while a live lane holds the index lock."""
    done = subprocess.run(['git', *argv], cwd=repo, capture_output=True, text=True)
    if done.returncode == 0:
        return (done.stdout.strip(),)
    assert 'index.lock' in done.stderr, done.stderr
    return None


async def _git(repo: Path, *argv: str) -> str:
    """Run one git command in *repo*, retrying while a live lane holds its index lock."""
    attempt = await poll_responsive(
        lambda: _git_attempt(repo, argv), label=f'git {argv[0]} in the scene repo',
    )
    assert attempt is not None
    return attempt[0]


@pytest.mark.asyncio
async def test_a_front_request_verified_on_the_laptop_skips_the_check(
    git_ops: GitOps, trace: Path, store: EventStore,
) -> None:
    task_id = 'tc10998-laptop'
    worktree = await _branch_with(git_ops, task_id, 'mod.txt')
    config = _config(git_ops.project_root, verify_host_policy='prefer_remote')
    remote = FakeRemoteRunner('laptop', gate_tree_repo=git_ops.project_root)

    outcome = await _land(
        git_ops, _request(task_id, worktree, config, [_traced(trace)]), store,
        verifier=FakeVerifier(), remote=remote,
    )

    assert outcome.status == 'done', outcome
    assert remote.calls == [await git_ops.get_main_sha()]
    assert _check_runs(trace) == 0
    assert _done_row(store, task_id)['post_landing_typecheck'] == 'skipped_tree_verified'


@pytest.mark.asyncio
async def test_a_front_request_verified_on_the_workstation_skips_the_check(
    git_ops: GitOps, trace: Path, store: EventStore,
) -> None:
    task_id = 'tc10998-workstation'
    worktree = await _branch_with(git_ops, task_id, 'mod.txt')
    config = _config(git_ops.project_root, verify_host_policy='prefer_local')
    verifier = TreeReportingVerifier()

    outcome = await _land(
        git_ops, _request(task_id, worktree, config, [_traced(trace)]), store,
        verifier=verifier,
    )

    assert outcome.status == 'done', outcome
    assert verifier.verified == [task_id]
    assert _check_runs(trace) == 0
    assert _done_row(store, task_id)['post_landing_typecheck'] == 'skipped_tree_verified'


@pytest.mark.asyncio
async def test_a_verify_that_reports_no_tree_leaves_the_check_running(
    git_ops: GitOps, trace: Path, store: EventStore,
) -> None:
    task_id = 'tc10998-no-tree'
    worktree = await _branch_with(git_ops, task_id, 'mod.txt')
    config = _config(git_ops.project_root, verify_host_policy='prefer_remote')
    remote = FakeRemoteRunner('laptop')

    outcome = await _land(
        git_ops, _request(task_id, worktree, config, [_traced(trace)]), store,
        verifier=FakeVerifier(), remote=remote,
    )

    assert outcome.status == 'done', outcome
    assert len(remote.calls) == 1
    assert _check_runs(trace) == 1
    assert _done_row(store, task_id)['post_landing_typecheck'] == 'ran'


@pytest.mark.asyncio
async def test_a_check_that_runs_and_fails_records_its_row_as_before(
    git_ops: GitOps, store: EventStore,
) -> None:
    task_id = 'tc10998-broken'
    worktree = await _branch_with(git_ops, task_id, '.BROKEN_UNION')
    config = _config(git_ops.project_root)
    request = _request(task_id, worktree, config, [_module('pkg', type_cmd=BROKEN_CMD)])

    outcome = await _land(git_ops, request, store, verifier=FakeVerifier())

    assert outcome.status == 'blocked', outcome
    assert outcome.push_status is None
    assert _attempts(store, task_id) == [{'outcome': 'post_merge_pyright_broken'}]


@pytest.mark.asyncio
async def test_a_front_rebased_and_cleared_without_a_verify_runs_the_check(
    git_ops: GitOps, trace: Path, store: EventStore,
) -> None:
    task_id = 'tc10998-rebased'
    repo = git_ops.project_root
    worktree = await _branch_with(git_ops, task_id, 'mod.txt')
    config = _config(
        repo, merge_verify_breadth='scoped', merge_deep=MergeDeepConfig(chain_cap=0),
        verify_host_policy='prefer_local',
    )
    request = _request(task_id, worktree, config, [_traced(trace)])
    release, entered = asyncio.Event(), asyncio.Event()
    verifier = TreeReportingVerifier(scripts={task_id: hangs_until(release, entered=entered)})
    queue: asyncio.Queue[Any] = asyncio.Queue()
    lane = make_lane(git_ops, queue, verifier=verifier, event_store=store)

    async with running_lane(lane) as run:
        await queue.put(request)
        await wait_responsive(entered.wait(), label='the front verify under way')
        (repo / 'foreign.txt').write_text('landed elsewhere\n')
        await _git(repo, 'add', 'foreign.txt')
        await _git(repo, 'commit', '-m', 'Foreign landing')
        note_queue_verified_main_tip(repo, await _git(repo, 'rev-parse', 'HEAD'))
        release.set()
        outcome = await run.outcome(request)

    assert outcome.status == 'done', outcome
    assert verifier.verified == [task_id]
    assert [row.get('gate_clearance') for row in _attempts(store, task_id)
            if row['outcome'] == 'gate_retry'] == ['disjoint']
    assert _check_runs(trace) == 1
    assert _done_row(store, task_id)['post_landing_typecheck'] == 'ran'
