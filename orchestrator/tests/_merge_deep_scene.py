"""Shared scene layer for the deep merge-ahead test modules.

ONE home for the repo fixtures, builders, git helpers, verify doubles, spies,
permit census and durable-tier readers that the deep integration gate, deep
landing, deep dispatch (γ) and build-chain (β) modules used to carry as clones:
test_merge_queue_deep_integration_gate.py, test_merge_queue_deep_landing.py,
test_merge_queue_deep_dispatch.py and test_merge_queue_build_chain.py.
Membership is decided by comparing their ASTs, docstrings stripped and the
worker-module alias normalised: a helper lives here when its consumers' copies
were one body, or had drifted apart only by accident.
test_merge_deep_scene_dedup.py guards the single-sourcing.  Greek letters
(β, γ, δ, η1) and "PRD decision #N" refer to plans/deep-merge-ahead-prd.md.

Deduplicate a BODY, never a NAME.  Some helpers share a name across consumers
but not a body, so they stay local to each consumer: ``_make_worker`` (each
builds a differently-defaulted lane), ``_assert_quiescent`` and
``_finalized_rows`` (different surfaces and readers), and the single-consumer
``_lane_of``.  The invariant gate's ``git_repo`` and ``_make_req`` collide by
name only (a README-only repo with no recording seed, a positional ``lane``),
so that module imports nothing from here.

This module follows the flat-helper convention ``_merge_queue_harness.py``
documents: conftest.py puts the tests dir on ``sys.path``, so consumers import
it by bare module name, and the leading underscore keeps pytest from collecting
it.

CRITICAL: every ``merge_queue`` MODULE-LEVEL function is reached as
``_mq.<name>``, resolved on the live module at call time, never through a
from-import.  Consumers patch ``'orchestrator.merge_lane.worker.<name>'``, and a
from-import would bind a reference here that such a patch cannot reach.
Classes constructed by value (``MergeRequest``, ``SpeculativeMergeWorker`` and
the rest) are never patched, so they stay ordinary from-imports.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merge_lane_fakes import lane_scene_config
from _merge_queue_harness import finalize_through_gate

from orchestrator.config import DepthRow, GitConfig, MergeDeepConfig, OrchestratorConfig
from orchestrator.event_store import EventStore, EventType
from orchestrator.git_ops import GitOps, _run
from orchestrator.merge_lane import worker as _mq
from orchestrator.merge_lane.intake import enqueue_merge_request
from orchestrator.merge_lane.tested_tree import TestedTree, TreeMember, resolve_tested_tree
from orchestrator.merge_lane.types import (
    CapPermit,
    ChainResult,
    DeepPlacement,
    InflightEntry,
    InflightEntrySlot,
    ItemLifecycleState,
    MergeResult,
    QueuedBranch,
    RealMergeItem,
    SpecPermit,
    VerifyWorktreeHandle,
)
from orchestrator.merge_lane.verify_cancellation import VerifyCancelCause
from orchestrator.merge_lane.worker import MergeRequest, SpeculativeMergeWorker
from orchestrator.merge_verify_facts import ChainDepthReason, MergeVerifyDispatchFacts
from orchestrator.verify import VerifyResult

# ── repo fixtures ────────────────────────────────────────────────────────────


_SHARED_TXT_LINES = tuple(f'line{i}\n' for i in range(1, 21))

#: ``shared.txt`` gets 20 numbered lines rather than 3: git's 3-line diff
#: context window makes near-line edits in a tiny file conflict even when they
#: touch different lines (gotcha documented in
#: test_merge_queue_conflict_graph.py).  20 lines make a line-1 vs line-15 edit
#: pair genuinely non-conflicting, so one seed backs both conflicting and
#: non-conflicting chain fixtures.
DEEP_SCENE_SEED = RepoSeed(
    files=(
        ('README.md', '# Test\n'),
        ('shared.txt', ''.join(_SHARED_TXT_LINES)),
        ('disjoint.txt', 'aaa\nbbb\nccc\n'),
    ),
    message='Initial commit',
)


async def _commit_seed_script(repo: Path, body: str, message: str) -> None:
    """Commit an executable ``scripts/seed-warm-lane.sh`` running *body* at HEAD."""
    script = repo / 'scripts' / 'seed-warm-lane.sh'
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text('#!/usr/bin/env bash\n' + body)
    script.chmod(0o755)
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', message], cwd=repo)


async def _add_recording_seed_to_repo(repo: Path) -> None:
    """Commit a recording ``scripts/seed-warm-lane.sh`` into the repo at HEAD.

    Without a COMMITTED seed script, ``acquire_spec_lane`` soft-degrades to a
    cold ephemeral worktree (``warm=False``), silently making every "warm
    ``_spec-`` lane" assertion vacuous.  conftest's autouse
    ``_isolate_warm_lane_script_dir`` pins ``ORCH_WARM_LANE_SCRIPT_DIR`` at an
    absent dir, but a repo-local ``scripts/seed-warm-lane.sh`` still resolves
    first — which is why committing it here works.
    """
    await _commit_seed_script(
        repo,
        '# argv: <base_target> <lane_dir> <mode>\n'
        'ARGV_FILE="$2/scripts/seed-warm-lane.sh.argv"\n'
        'echo "$@" >> "$ARGV_FILE"\n',
        'add recording seed-warm-lane.sh',
    )


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = seed_repo(tmp_path / 'repo', DEEP_SCENE_SEED)
    asyncio.run(_add_recording_seed_to_repo(repo))
    return repo


# ── config / GitOps helpers ──────────────────────────────────────────────────


def _make_spec_git_config(*, on: bool = True, **extra) -> GitConfig:
    """Build a GitConfig with ``merge_spec_warm_lane_pool=on``."""
    return GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
        push_after_advance=False,
        merge_spec_warm_lane_pool=on,
        **extra,
    )


def _make_git_ops(repo: Path, *, pool: bool = True, size: int = 1) -> GitOps:
    """Build a GitOps over *repo* with (or without) a ``_spec-`` warm lane pool.

    ``merge_spec_warm_lane_pool_size`` is a **GitOps constructor kwarg**, not a
    GitConfig field.  The pool is only constructed when ``size > 0 AND
    config.merge_spec_warm_lane_pool``.
    """
    return GitOps(
        _make_spec_git_config(on=pool), repo, merge_spec_warm_lane_pool_size=size,
    )


def _make_config(
    repo: Path,
    git_config: GitConfig | None = None,
    *,
    chain_cap: int = 0,
) -> OrchestratorConfig:
    """Build an OrchestratorConfig whose ``merge_deep.chain_cap`` is *chain_cap*.

    ``chain_cap`` defaults to 0 — α's shipped kill switch — so a test that wants
    the deep path must opt in explicitly, exactly as an operator would.  The cap
    is only the switch; a *chain_cap* of 2 or more also pins the one-row depth
    table ``[(0.0, chain_cap)]``, which bounds every chain at *chain_cap* items.
    """
    return lane_scene_config(
        repo,
        git_config or _make_spec_git_config(),
        merge_deep=_deep_config(chain_cap),
    )


def _deep_config(chain_cap: int) -> MergeDeepConfig:
    if chain_cap < 2:
        return MergeDeepConfig(chain_cap=chain_cap)
    return MergeDeepConfig(chain_cap=chain_cap, depth_table=[DepthRow(0.0, chain_cap)])


# ── MergeRequest / item helpers ──────────────────────────────────────────────


def _make_req(
    task_id: str,
    branch: str,
    config: OrchestratorConfig,
    git_repo: Path,
    *,
    lane: Literal['normal', 'high'] = 'normal',
) -> MergeRequest:
    """Build a minimal MergeRequest with a fresh event-loop future.

    CAUTION: builds its future via ``asyncio.get_running_loop()``, so this can
    ONLY be called from inside an async test — never at module/fixture scope.
    *branch* is the BARE suffix (``'101'``), not the prefixed name.
    """
    return MergeRequest(
        task_id=task_id,
        branch=QueuedBranch.parse(branch, config.git.branch_prefix),
        worktree=git_repo,
        pre_rebased=False,
        task_files=None,
        module_configs=[],
        config=config,
        result=asyncio.get_running_loop().create_future(),
        lane=lane,
    )


def _make_item(
    req: MergeRequest,
    merge_commit: str,
    merge_wt: Path,
    *,
    speculative: bool = True,
    base_sha: str = 'dead' * 10,
) -> RealMergeItem:
    """Build a RealMergeItem around *req* sitting at *merge_commit*.

    ``speculative=True`` is SLOT 2 (the merge-ahead item, stacked on the
    predecessor's merge commit), which ``_deep_chain_placement`` chains at any
    verify frontier; ``speculative=False`` is SLOT 1, the head trust-anchor
    verify against real main, which chains only when alone in the verify
    frontier (``plans/merge-lane-policy-prd.md`` D5) and which δ otherwise
    CANCELS and lands on a slot-2 tip's authority (PRD decision #3).
    """
    return RealMergeItem(
        request=req,
        merge_result=MergeResult(
            success=True, merge_commit=merge_commit, merge_worktree=merge_wt,
        ),
        merge_wt=merge_wt,
        base_sha=base_sha,
        speculative=speculative,
    )


def _ephemeral_merge_wt(git_ops: GitOps, tag: str) -> Path:
    """Create (and return) a stand-in ephemeral ``_merge-<tag>`` worktree dir.

    Real dispatch hands ``RealMergeItem.merge_wt`` an ephemeral ``_merge-<uuid>``
    minted by ``merge_to_main``.  Tests that reach code which DISPOSES of that
    worktree must not pass the repo root in its place: the chain arm calls
    ``_cleanup_owned_merge_worktree(item.merge_wt)``, whose rmtree fallback
    would then delete the fixture repo out from under the test — a destructive
    pass, not a real one.

    Deliberately NOT created on disk: materialising ``worktree_base`` by hand
    makes ``acquire_spec_lane``'s create-once pool-storage check see a
    directory it did not provision and cold-fall-back, silently turning every
    warm ``_spec-`` lane assertion in the scene vacuous.  A bare path is
    enough — disposal of a missing worktree is a no-op either way.
    """
    return git_ops.worktree_base / f'_merge-{tag}'


# ── event capture ────────────────────────────────────────────────────────────


class _CapturingEventStore(EventStore):
    """Capturing EventStore — records emit() calls without touching sqlite.

    Mirrors ``_LateArrivalFakeEventStore`` (test_merge_speculation.py) /
    ``_FakeEventStore`` (test_merge_queue_concurrent_verify.py).
    """

    def __init__(self) -> None:
        object.__init__(self)
        self.emitted: list[dict] = []

    def emit(  # type: ignore[override]
        self, event_type, *, task_id=None, phase=None, role=None,
        data=None, cost_usd=None, duration_ms=None,
    ) -> None:
        self.emitted.append({'event_type': event_type, 'data': data or {}})

    def events_of(self, event_type: EventType) -> list[dict]:
        return [e for e in self.emitted if e['event_type'] == event_type]


# ── git helpers ──────────────────────────────────────────────────────────────


async def _create_branch_editing(
    repo: Path,
    branch_name: str,
    filename: str,
    content: str,
    base_branch: str = 'main',
) -> str:
    """Create a branch that edits *filename* with *content*; return its SHA.

    Callers pass the FULL prefixed branch name (``'task/101'``), while
    ``_make_req`` takes the bare suffix (``'101'``).
    """
    await _run(['git', 'checkout', '-b', branch_name], cwd=repo)
    (repo / filename).write_text(content)
    await _run(['git', 'add', filename], cwd=repo)
    await _run(['git', 'commit', '-m', f'Edit {filename} in {branch_name}'], cwd=repo)
    _, sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    await _run(['git', 'checkout', base_branch], cwd=repo)
    return sha.strip()


async def _rev_parse(cwd: Path, rev: str = 'HEAD') -> str:
    """Return the stripped SHA of *rev* resolved inside *cwd*."""
    _, sha, _ = await _run(['git', 'rev-parse', rev], cwd=cwd)
    return sha.strip()


async def _worktree_names(git_ops: GitOps) -> set[str]:
    """Return the set of registered worktree directory names."""
    _, out, _ = await _run(
        ['git', 'worktree', 'list', '--porcelain'],
        cwd=git_ops.project_root,
    )
    names: set[str] = set()
    for line in out.splitlines():
        if line.startswith('worktree '):
            wt_path = Path(line[len('worktree '):].strip())
            names.add(wt_path.name)
    return names


def _shared_txt_with(line_no: int, text: str) -> str:
    """Return :data:`DEEP_SCENE_SEED`'s shared.txt with line *line_no* replaced by *text*."""
    lines = list(_SHARED_TXT_LINES)
    lines[line_no - 1] = f'{text}\n'
    return ''.join(lines)


async def _merge_commit_off_main(repo: Path, branch: str, label: str) -> str:
    """Return a REAL merge commit of *branch* into main, WITHOUT advancing main.

    Stands in for the dispatching item's ``merge_result.merge_commit``.  It must
    not be reachable from ``main``, or every "landed on main" assertion a
    caller makes would hold vacuously before the walk ever ran.
    """
    await _run(['git', 'checkout', '-b', f'_tmp-{label}', 'main'], cwd=repo)
    await _run(['git', 'merge', '--no-ff', '-m', f'merge {branch}', branch], cwd=repo)
    sha = await _rev_parse(repo)
    await _run(['git', 'checkout', 'main'], cwd=repo)
    return sha


async def _merge_commit_onto(
    repo: Path, branch: str, base_sha: str, label: str,
) -> str:
    """A REAL ``--no-ff`` merge commit of *branch* onto *base_sha*.

    The speculative-stacking twin of :func:`_merge_commit_off_main`: slot 2's
    item is merged onto the HEAD's merge commit, not onto main, which is
    exactly what makes the head's tree a SUBSET of the chain tip's — and
    therefore what makes landing the head on the tip's authority sound rather
    than merely convenient.
    """
    await _run(['git', 'checkout', '-b', f'_tmp-{label}', base_sha], cwd=repo)
    await _run(['git', 'merge', '--no-ff', '-m', f'merge {branch}', branch], cwd=repo)
    sha = await _rev_parse(repo)
    await _run(['git', 'checkout', 'main'], cwd=repo)
    return sha


async def _external_main_bump(repo: Path) -> str:
    """Land an unrelated commit directly on main; return its SHA.

    Written with ``commit-tree`` + ``update-ref`` rather than a checkout and a
    ``git commit`` so the bump does NOT disturb the working tree — by the time
    a scenario calls this, ``advance_main`` has already moved ``refs/heads/main``
    out from under the checkout, and a plumbing bump is the only way to model
    "another writer got there first" without also rewriting that state.

    The new commit carries main's CURRENT tree, so the bump is a pure ref move:
    the resulting abort is attributable to the moved ref alone, never to a
    content conflict the next link would have hit anyway.
    """
    cur = await _rev_parse(repo, 'main')
    tree = await _rev_parse(repo, 'main^{tree}')
    _, new, _ = await _run(
        ['git', 'commit-tree', tree, '-p', cur, '-m', 'external writer'], cwd=repo,
    )
    new = new.strip()
    await _run(['git', 'update-ref', 'refs/heads/main', new, cur], cwd=repo)
    return new


async def _land_outside_the_stack(repo: Path) -> None:
    """Fast-forward main onto a commit no in-flight tree holds.

    Unlike :func:`_external_main_bump` it changes main's tree, so a rebased
    head's gate re-verifies the rebased commit as a dispatch rather than
    taking the same-tree history leg, whose command is the operational yaml's.
    """
    await _create_branch_editing(repo, 'task/199', 'z.txt', 'edit-199\n')
    await _merge_commit_off_main(repo, 'task/199', '199')
    await _run(['git', 'merge', '--ff-only', 'task/199'], cwd=repo)


def _abort_hook_at(call_no: int, *, outcome=None, raises=None, bump_repo=None):
    """Build an :func:`_spy_advance_main` hook that disrupts call *call_no*.

    Exactly one of *outcome* (return a synthetic
    :class:`~orchestrator.git_ops.AdvanceOutcome` instead of advancing),
    *raises*, or *bump_repo* (move main for REAL via
    :func:`_external_main_bump`, then fall through to the real
    ``advance_main``, which then refuses at its descendant check).

    Prefer *bump_repo* when a scene runs past the abort: a synthetic
    ``AdvanceOutcome`` states only the abort's CLASS, while a real ref move also
    leaves the repository in the state the NEXT round has to rebuild against.

    The ordinal is CUMULATIVE across the whole scene, because
    :func:`_spy_advance_main`'s ledger is: a hook armed at call 3 fires inside
    the first round's walk and never again, so a later round runs clean without
    the caller having to disarm anything.
    """
    async def _hook(n: int):
        if n != call_no:
            return None
        if bump_repo is not None:
            await _external_main_bump(bump_repo)
            return None
        if raises is not None:
            raise raises
        return outcome

    return _hook


# ── verify-lease / runner helpers ────────────────────────────────────────────


@dataclass(frozen=True)
class BuiltPlacement:
    """A deep placement as the dispatch's verify task leaves it: the chain it
    built, if any, and the depth reason the policy placed it with."""

    chain: ChainResult | None
    depth_reason: ChainDepthReason | None


async def place_and_build(
    worker: SpeculativeMergeWorker, item: RealMergeItem, *,
    frontier_depth: int | None = None, verify_is_local: bool = True,
) -> BuiltPlacement:
    """Plan *item*'s chain as its dispatch does, then build the plan as its
    verify task does (task 7824)."""
    placement = worker._deep_chain_placement(
        item, frontier_depth=frontier_depth, verify_is_local=verify_is_local,
    )
    plan = placement.plan
    chain = None if plan is None else await worker._build_planned_chain(item, plan)
    return BuiltPlacement(chain=chain, depth_reason=placement.depth_reason)


def _chain_verified(kwargs: dict) -> object:
    """The chain a recorded verify ran on: the prebuilt chain it was handed,
    else the one its verify task built and published on its entry (task 7824).
    A call takes one or the other, never both."""
    chain = kwargs.get('chain')
    if chain is not None:
        return chain
    slot = kwargs.get('entry_slot')
    return None if slot is None or slot.entry is None else slot.entry.chain


def _record_inflight_verifies(
    worker: SpeculativeMergeWorker, monkeypatch: pytest.MonkeyPatch, calls: list[dict],
) -> None:
    """Record each ``run_inflight_verify`` call into *calls*: its keywords, its
    lease's locality and name, its result and the chain it verified.

    Install it ONCE per worker: re-wrapping it per round would capture the
    previous round's recorder as ``real_verify`` and nest one wrapper deeper
    each round.
    """
    real_verify = worker.verify_dispatch.run_inflight_verify

    async def _recording(item: RealMergeItem, lease: Any, **kwargs: Any) -> Any:
        rec = dict(kwargs)
        rec['lease_is_local'] = lease.is_local
        rec['lease_name'] = lease.name
        rec['chain'] = kwargs.get('chain')
        calls.append(rec)
        try:
            rec['result'] = await real_verify(item, lease, **kwargs)
        finally:
            rec['chain'] = _chain_verified(kwargs)
        return rec['result']

    monkeypatch.setattr(worker.verify_dispatch, 'run_inflight_verify', _recording)


def _placed_facts(placement: DeepPlacement | BuiltPlacement) -> MergeVerifyDispatchFacts:
    """The dispatch facts a real dispatch hands ``_run_inflight_verify``
    beside *placement*'s chain: the depth reason the policy placed it with."""
    return MergeVerifyDispatchFacts().with_chain_depth_reason(placement.depth_reason)


def _verify_row(passed: bool, *, merge_sha: str, basis: str | None = 'no_estimate',
                attempt: int = 0, chain_items: int = 1) -> dict:
    """``merge_verify`` row data as the verify runner writes it."""
    reason = None if basis is None else {
        'basis': basis, 'pass_estimate': None, 'row': None, 'queue_depth': 1,
    }
    return {
        'passed': passed, 'merge_sha': merge_sha, 'attempt': attempt,
        'chain_items': chain_items, 'chain_depth_reason': reason,
    }


def _local_lease():
    """A LOCAL :class:`HostLease` whose runner is never actually driven.

    LOCAL deliberately, not remote: ``lease.is_local`` is precisely what selects
    the warm-swap block the chain arm SKIPS, and it is also the axis δ's
    head-cancel cleanliness argument splits on — a LOCAL head verify frees BOTH
    lease axes by construction when its task is cancelled (GitOps
    ``merge_verify_lease``'s finally), while a REMOTE one SIGKILLs and leaks the
    fixed-key holder-pgid rendezvous file unless ``cli.py cancel_verify``
    clears it.
    """
    from unittest.mock import MagicMock

    from orchestrator.verify_runner import HostLease

    runner = MagicMock()
    runner.name = 'local'
    runner.is_local = True
    return HostLease(name='local', runner=runner, is_local=True)


def _fake_pass_runner(name: str = 'fake-runner'):
    """A RemoteRunner-shaped fake whose ``run_merge_verify`` always passes."""
    from unittest.mock import AsyncMock, MagicMock

    from orchestrator.verify import VerifyResult

    fake = MagicMock()
    fake.name = name
    fake.is_local = False
    fake.run_merge_verify = AsyncMock(return_value=VerifyResult(
        passed=True, test_output='ok', lint_output='', type_output='',
        summary='ok', category='',
    ))
    fake.cancel_verify = AsyncMock(return_value=0)
    fake.probe_clean = AsyncMock(return_value=True)
    return fake


def _fail_verify_result():
    """A failing :class:`VerifyResult` — a RED tip verdict."""
    from orchestrator.verify import VerifyResult

    return VerifyResult(
        passed=False, test_output='tip is red', lint_output='', type_output='',
        summary='fail', category='',
    )


class _StubRemoteAllocator:
    """Minimal HostAllocator stand-in handing out ONE remote lease at a time.

    REMOTE deliberately: a remote lease makes ``run_post_merge_verify`` build
    its pool from the injected runner instead of a real ``LocalRunner``, so
    ``VerifyRunnerPool.dispatch`` — the single ``merge_verify`` emission site —
    genuinely runs and genuinely emits.  Replacing ``run_post_merge_verify``
    wholesale (:func:`_spy_post_merge_verify`) emits no event at all, which
    would make every ``chain_items`` telemetry assertion vacuous.
    """

    def __init__(self, lease) -> None:
        self._lease = lease
        self._held = False

    def free_host_count(self) -> int:
        return 0 if self._held else 1

    async def acquire(self, _local_factory, *, policy):
        if self._held:
            return None
        self._held = True
        return self._lease

    async def release(self, _lease) -> None:
        self._held = False

    async def cancel_and_release(self, _lease) -> bool:
        self._held = False
        return True

    # -- the read side `snapshot()` goes through --------------------------------
    # Minimal, but not optional: `SpeculativeMergeWorker.snapshot()` reads
    # `host_names` UNCONDITIONALLY for `occupancy.hosts_total`
    # (orchestrator/src/orchestrator/merge_lane/worker.py::
    # SpeculativeMergeWorker.snapshot), so without it the worker's own public
    # observation surface, and every placement reader built on it, fails with an
    # AttributeError from inside snapshot() instead of with a failed claim.
    #
    # `host_states()` is deliberately NOT provided: the `hosts` block is built
    # by `_host_states_block`, whose first statement is
    # `if not isinstance(self._host_allocator, HostAllocator): return []`.
    # That gate is a TYPE check by design, so for THIS duck-typed stub the block
    # is `[]` whatever the stub offers -- and an assertion written against
    # `hosts` here would be permanently vacuous.

    @property
    def host_names(self) -> list[str]:
        return [self._lease.name]


# ── dispatch-scene spies ─────────────────────────────────────────────────────


#: The whole-tree green a real pass reports through ``on_result``.
_WHOLE_TREE_PASS = VerifyResult(
    passed=True, test_output='', lint_output='', type_output='', summary='green',
)


def _spy_post_merge_verify(monkeypatch, outcome=None, *, raises=None) -> list[dict]:
    """Replace ``run_post_merge_verify`` with a recorder returning *outcome*.

    Returns the recorded call list — each entry carries the positional
    ``merge_wt`` plus every keyword argument the worker passed (``merge_sha``,
    ``chain_items`` and the rest).  ``outcome=None`` is a PASS in this
    function's vocabulary; a :class:`VerifyResult` is a FAIL.  *raises* makes
    the verify blow up instead, which is the third exit the lane release must
    survive.
    """
    calls: list[dict] = []

    async def _recording(git_ops, req, merge_wt, **kwargs):
        calls.append({'merge_wt': merge_wt, **kwargs})
        if raises is not None:
            raise raises
        if outcome is None and kwargs.get('on_result') is not None:
            kwargs['on_result'](_WHOLE_TREE_PASS)
        return outcome

    monkeypatch.setattr(
        'orchestrator.merge_lane.verify_dispatch.run_post_merge_verify', _recording,
    )
    return calls


def _count_spec_lane_acquires(git_ops: GitOps, monkeypatch) -> list[str]:
    """Record every ``git_ops.acquire_spec_lane`` call; return the record list.

    Passthrough and INSTANCE-level: the real acquire still runs, so lane state
    stays real while the call count — including the zero a cap=0 kill switch
    must cost — stays observable.
    """
    calls: list[str] = []
    original = git_ops.acquire_spec_lane

    async def _recording(merge_commit: str):
        calls.append(merge_commit)
        return await original(merge_commit)

    monkeypatch.setattr(git_ops, 'acquire_spec_lane', _recording)
    return calls


def _spy_chain_lane_release(monkeypatch) -> list[tuple]:
    """Record ``release_chain_build_lane`` calls WITHOUT suppressing them.

    Passthrough, not a stub: the lane must genuinely go back to FREE, so the
    pool-state assertions stay real while the call count stays observable.
    The ChainResult "Lane ownership" contract is EXACTLY-once.
    """
    calls: list[tuple] = []
    real = _mq.release_chain_build_lane

    async def _recording(git_ops, lane, *, warm):
        calls.append((lane, warm))
        return await real(git_ops, lane, warm=warm)

    monkeypatch.setattr(
        'orchestrator.merge_lane.worker.release_chain_build_lane', _recording,
    )
    monkeypatch.setattr(
        'orchestrator.merge_lane.inflight_verify.release_chain_build_lane', _recording,
    )
    return calls


def _spy_advance_main(
    git_ops: GitOps, monkeypatch, *, hook=None, after=None,
) -> list[tuple]:
    """Record every ``advance_main`` call as ``(merge_sha, expected_main, wt)``.

    Spied on the GitOps INSTANCE (not a merge_queue module reach-back, which
    test_merge_queue_reachback_patch_guard.py freezes) and PASSTHROUGH, so main
    really moves and the recorded ``expected_main`` chain can be checked against
    real history.

    *hook*, when given, is awaited with the 1-based call ordinal BEFORE the
    passthrough.  Returning ``None`` falls through to the real ``advance_main``;
    returning an :class:`~orchestrator.git_ops.AdvanceOutcome` (or raising)
    SHORT-CIRCUITS that one call, which is how a scenario injects the mid-walk
    failure it is about.

    *after*, when given, is awaited with the ordinal and the real
    :class:`~orchestrator.git_ops.AdvanceOutcome` AFTER the passthrough, so main
    has already moved.  A raise propagates to the caller, which is how a
    scenario lands a SIGTERM between the advance and the finalize.
    """
    calls: list[tuple] = []
    real = git_ops.advance_main

    async def _recording(merge_sha, merge_worktree=None, **kwargs):
        calls.append((merge_sha, kwargs.get('expected_main'), merge_worktree))
        if hook is not None:
            injected = await hook(len(calls))
            if injected is not None:
                return injected
        outcome = await real(merge_sha, merge_worktree, **kwargs)
        if after is not None:
            await after(len(calls), outcome)
        return outcome

    monkeypatch.setattr(git_ops, 'advance_main', _recording)
    return calls


# ── stacked frontier (task 10995) ────────────────────────────────────────────


async def picked_request(
    worker: SpeculativeMergeWorker,
    queue: asyncio.Queue[Any],
    store: EventStore,
    task_id: str,
    config: OrchestratorConfig,
    repo: Path,
    *,
    behind: Sequence[str] = (),
) -> MergeRequest:
    """A request through the real enqueue chokepoint, picked by the merger, so
    the lane tracks it at MERGING as it does a request it is about to merge.
    The *behind* requests are enqueued after it and stay buffered, as the
    candidates a chain build reserves."""
    req = _make_req(task_id, task_id, config, repo)
    for queued in (req, *(_make_req(tid, tid, config, repo) for tid in behind)):
        await enqueue_merge_request(queue, queued, store)
    worker._drain_queue_into_lanes()
    assert worker._intake.pop_next_pickable() is req
    return req


def _tree_members(item: RealMergeItem, chain: ChainResult | None) -> tuple[TreeMember, ...]:
    owner = TreeMember(
        request_id=item.request.request_id,
        task_id=item.request.task_id,
        merge_commit=(item.merge_result.merge_commit or '').strip(),
        tip=item.merged_branch_tip,
        own=True,
    )
    if chain is None:
        return (owner,)
    links = tuple(
        TreeMember(request_id=rid, task_id=task_id, merge_commit=commit, tip=tip, own=True)
        for rid, (task_id, commit), tip in zip(
            chain.link_request_ids, chain.links, chain.link_tips, strict=True,
        )
    )
    return (owner, *links)


class StackedFrontier:
    """Entries put on a lane's in-flight deque in land order, each carrying the
    tested tree its dispatch publishes (task 10995).

    Each base resolves by commit through ``resolve_tested_tree`` over the
    trees already stacked, as ``VerifyDispatcher`` resolves it, so a tree
    contains an entry ahead exactly when production's would.
    """

    def __init__(self, worker: SpeculativeMergeWorker, main_sha: str) -> None:
        self.worker = worker
        self.main_sha = main_sha
        self.trees: list[TestedTree] = []

    def append(
        self,
        item: RealMergeItem,
        *,
        verify_task: asyncio.Task[Any] | None = None,
        lease: Any = None,
        chain: ChainResult | None = None,
    ) -> InflightEntrySlot:
        """Put *item* on the deque at VERIFYING and publish its tree; the slot
        is what its verify is handed."""
        entry = InflightEntry(
            item=item, lease=lease, verify_task=verify_task,
            merge_wt=item.merge_wt, was_speculative=item.speculative, chain=chain,
            verify_wt=VerifyWorktreeHandle(merge_wt=item.merge_wt),
        )
        self.worker._note_transition(
            item.request.request_id, ItemLifecycleState.MERGING,
            ItemLifecycleState.DISPATCHING, live_obj=item,
        )
        self.worker._inflight_append(entry)
        tree = resolve_tested_tree(
            base_commit=item.base_sha,
            base_on_main=item.base_sha == self.main_sha,
            live_trees=self.trees,
            own_members=_tree_members(item, chain),
        )
        slot = InflightEntrySlot(entry)
        slot.publish_tree(tree)
        self.trees.append(tree)
        return slot

    def pop_head(self) -> InflightEntry:
        """Take the deque head off for its finalize, as FINALIZE-HEAD does."""
        return self.worker._inflight_popleft()

    async def finalize(self, entry: InflightEntry) -> bool:
        """Finalize a popped *entry* through any gate a rebased head parks on;
        whether it advanced main."""
        return await finalize_through_gate(self.worker, entry)

    async def finalize_in_order(self, *, heads: int | None = None) -> list[bool]:
        """Pop and finalize the deque head first, and on a head that does not
        land tear every entry behind it down, as the head-failure cascade
        does; returns whether each finalized head advanced main.  *heads*
        stops after that many, leaving the rest on the deque."""
        worker = self.worker
        advanced: list[bool] = []
        while worker._inflight and all(advanced) and len(advanced) != heads:
            advanced.append(await self.finalize(self.pop_head()))
        while worker._inflight and not all(advanced):
            await worker._tear_down_inflight_entry(self.pop_head(), VerifyCancelCause.CASCADE)
        return advanced


# ── permit census / residue drain ────────────────────────────────────────────


class _PermitCensus(TypedDict):
    """The shape :func:`_permit_census` returns — declared, not inferred.

    A bare ``dict[str, object]`` return erases every value type, so the
    conservation identity ``slot_available + len(live) == depth`` stops
    type-checking at the assertion sites that read it (``object`` supports
    neither ``+``/``>=`` nor ``len()``).  Spelling the six keys out keeps the
    counts ``int`` and the token views ``frozenset`` for the checker as well
    as for the reader.
    """

    spec_live: frozenset[SpecPermit]
    spec_available: int
    spec_depth: int
    cap_live: frozenset[CapPermit]
    cap_available: int
    cap_depth: int


def _permit_census(worker: SpeculativeMergeWorker) -> _PermitCensus:
    """Snapshot BOTH permit ledgers' conservation state in one comparable dict.

    ``live`` is captured as the frozenset of actual TOKENS, not merely a count:
    the hazard is not "how many permits" but "whose".  A walk that released a
    link's token would raise ``AssertionError`` (the token was never issued),
    while a walk that released the DISPATCHING item's token early would keep
    every count plausible and break only ownership — invisible to a size
    comparison, obvious to a set one.

    ``slot_available``/``depth`` come along so a reader can check the structural
    identity ``slot_available + len(live) == depth`` directly at any point,
    rather than only through ``speculation_accounting_violations``'s
    ``_running``-gated wrapper.
    """
    spec, cap = worker._speculation_ledger, worker._merge_ahead_ledger
    return {
        'spec_live': spec.live,
        'spec_available': spec.slot_available,
        'spec_depth': spec.depth,
        'cap_live': cap.live,
        'cap_available': cap.slot_available,
        'cap_depth': cap.depth,
    }


def _drain_residue(worker: SpeculativeMergeWorker) -> set[str]:
    """Retire whatever a round deliberately LEFT queued; return its task ids.

    The δ contract is "the walk touches the prefix and NOTHING else": the
    truncator, and every link past an abort, stay buffered with unresolved
    futures for their ordinary sequential path on a later round.  A scene that
    stops after a finalize therefore rests with real, INTENDED residue — so the
    whole-registry surfaces of a consumer's quiescence oracle (every future
    resolved, nothing non-terminal) cannot hold until that residue is taken off
    the pipeline the way a later round would take it.

    The RETURNED SET is what makes this safe rather than a whitewash — every
    caller asserts it equals the residue the run promised BEFORE trusting the
    quiescence that follows, so a landed link that wrongly stayed buffered (the
    double-land hazard) shows up as a residue-set mismatch instead of being
    quietly drained away.
    """
    drained: set[str] = set()
    for req in worker._intake.drain_lanes_for_shutdown():
        drained.add(req.task_id)
        if not req.result.done():
            req.result.cancel()
        worker._retire_item(req.request_id)
    return drained


# ── durable-tier readers ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class EventRow:
    """One row of the durable event tier, its ``data`` parsed back from JSON."""

    task_id: str | None
    event_type: str
    data: dict


def _event_log(db_path: Path) -> list[EventRow]:
    """Every event row in *db_path*, in order.

    Read through real sqlite rather than a capturing fake: a field only
    reaches a reader if it survives ``json.dumps`` into the ``data`` column.
    """
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute('SELECT task_id, event_type, data FROM events ORDER BY rowid').fetchall()
    finally:
        conn.close()
    return [
        EventRow(task_id, event_type, json.loads(data or '{}'))
        for task_id, event_type, data in rows
    ]


def _event_rows(db_path: Path, event_type: str) -> list[EventRow]:
    """Every *event_type* row, in order."""
    return [row for row in _event_log(db_path) if row.event_type == event_type]


def _events_for_task(db_path: Path, task_id: str) -> list[str]:
    """Return every ``event_type`` recorded against *task_id*, in order."""
    return [row.event_type for row in _event_log(db_path) if row.task_id == task_id]


def _vouching(row: dict) -> tuple[object, object, object]:
    """A ``merge_finalized`` row's adopting verdict: request id, merge sha, host."""
    return row['vouching_request_id'], row['vouching_merge_sha'], row['vouching_host']


# ── the SHIPPED canary arithmetic, transcribed ───────────────────────────────


def _canary_predicate_items_per(
    merge_verify_data: list[dict], merge_finalized_data: list[dict],
) -> float | None:
    """η1's ``items_per`` statistic, transcribed from the SHIPPED predicate.

    Transcribed from ``scripts/merge-deep-canary-predicate.sh`` — already
    COMMITTED CODE on main — rather than restated in the assertion's own words,
    following test_merge_queue_deep_dispatch.py::_canary_says_deep's precedent.
    This is what PINS
    ``landed_via_chain``'s numeric encoding: the shipped comment calls the
    result "items landed per deep verify run", and that arithmetic is only
    correct if the per-walk contributions SUM to the number of items the walk
    landed.  Emitting the chain size k on every one of k items would yield
    k²/n_deep; emitting 1-indexed positions would yield k(k+1)/2.
    """
    # A "deep" verify is one whose verified tree carried >= 2 chained items.
    deep = [
        d for d in merge_verify_data
        if isinstance(d.get('chain_items'), int) and d['chain_items'] >= 2
    ]
    n_deep = len(deep)

    landed = [
        d['landed_via_chain'] for d in merge_finalized_data
        if isinstance(d.get('landed_via_chain'), int) and d['landed_via_chain'] >= 1
    ]
    return (sum(landed) / n_deep) if n_deep else None  # items landed per deep verify run
