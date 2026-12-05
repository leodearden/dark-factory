"""Warm-lane session-resume INTEGRATION GATE (ω, task 2775).

The G2 user-observable, two-way integration gate for the warm-lane
session-resume feature (plans/warm-lane-session-resume-prd.md §8 boundary
matrix B1–B11). Its dependencies are all landed on this worktree:

  α (2771) sidecar v2 + preserve-on-cancel,
  β (2772) recovery adopts sessions,
  γ (2774) guarded injection + config + events + prompt note.

Where the α/β/γ UNIT tests in test_crash_recovery.py each assert ONE side of a
seam, ω proves the COMPOSED, two-way chain: it drives the REAL
``_recover_crashed_tasks`` to populate ``_recovered_sessions`` /
``_recovered_session_config_dirs`` / ``_recovered_plans`` (β's output), then
feeds that SAME recovered state through the REAL ``_run_slot`` γ guard (and,
for B1/B2/B11, the REAL ``_invoke`` α path) — proving β's output is exactly
γ's input, and that the resumed invocation carries the same session id, the
architect is skipped, and the WIP commit survives.

Fakes live ONLY at the true CLI boundary (``build_workflow``,
``invoke_with_cap_retry``); ω never runs a full ``TaskWorkflow.run()`` (that
would invoke real Claude agents and merge machinery). "Architect skipped" is
proven at the ``_run_slot``→``build_workflow`` seam via the injected
``initial_plan`` (the ratified complete-plan-skips-architect invariant), not by
observing zero live architect invocations.

Fixtures/helpers are module-local (no shared conftest) per the established
convention; only the repo-wide ``mock_orch_config`` conftest fixture and the
``_workflow_helpers`` fakes are reused. The autouse
``_derive_meta_root_like_production`` fixture is deliberately NOT imported so
the invoke-driver's ``TaskArtifacts(cwd)`` uses the legacy ``.task`` root that
``_config_dir`` and the sidecar read/write target.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import errno
import json
import logging
import re
import shutil
import uuid
from collections import namedtuple
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _code_default_hatch import require_code_default_config
from _git_fixtures import LIB_FUNCTION_SEED, RepoSeed, seed_repo
from _orch_helpers import wait_responsive
from _workflow_helpers import (
    FakeBriefing,
    FakeMcp,
    FakeScheduler,
    fixed_prompt,
    parking_usage_gate,
    start_session,
)
from shared.account_reserve import resolve_work_class
from shared.cli_invoke import transcript_exists
from shared.config_dir import CONFIG_DIR_PREFIX, TaskConfigDir
from shared.project_id import project_id_for_root

from orchestrator.agents.invoke import AgentResult
from orchestrator.agents.roles import IMPLEMENTER
from orchestrator.artifacts import TaskArtifacts
from orchestrator.config import (
    GitConfig,
    OrchestratorConfig,
    SessionResumeConfig,
    TranscriptArchiveConfig,
)
from orchestrator.event_store import EventType
from orchestrator.git_ops import GitOps, _run
from orchestrator.harness import Harness
from orchestrator.lane_lifecycle import LaneLifecycle
from orchestrator.lane_lifecycle import LaneState as DurableLaneState
from orchestrator.quarantine_provenance import NOT_RELOCATED
from orchestrator.scheduler import TaskAssignment
from orchestrator.slot_lease import SlotLease
from orchestrator.warm_lane_pool import WarmLanePool
from orchestrator.workflow import TaskWorkflow

pytestmark = pytest.mark.medium


@pytest.fixture
def harness(tmp_path: Path, mock_orch_config):
    """A Harness with mocked internals for driving REAL recovery + dispatch.

    Adapted verbatim from test_crash_recovery.py's ``harness`` fixture: heavy
    constructors (McpLifecycle/Scheduler/BriefingAssembler) are patched out,
    ``git_ops`` keeps a REAL worktree_base under ``tmp/.worktrees`` (so
    ``_recover_crashed_tasks`` and ``_run_slot`` run for real), and the
    scheduler/event_store are mocks. ``_lane_lifecycle`` is rebound onto the
    reassigned worktree_base so the record-driven recovery path and the
    ``_seed_lane_record`` helper target the same ``.lane-state`` dir.
    """
    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        h = Harness(mock_orch_config)

    h.scheduler = MagicMock()
    h.scheduler.get_tasks = AsyncMock(return_value=[])
    h.scheduler.set_task_status = AsyncMock()
    # Title-less dict → non-None (no defer) + identities_match fails open (adopt).
    h.scheduler.get_task = AsyncMock(return_value={})
    # None status → transient/None → fall through to restore (never terminal-release).
    h.scheduler.get_status = AsyncMock(return_value=None)
    # These tests model a task still in-progress at crash time, which the
    # sidecar reaper must keep (plans/session-resume-eligibility-seam-prd.md D7's second conjunct).
    h.scheduler.get_statuses = AsyncMock(
        side_effect=lambda ids=None: ({i: 'in-progress' for i in (ids or [])}, None),
    )
    h.scheduler._dispatched = set()
    # is_deterministic is a sync @staticmethod predicate at the top of _run_slot.
    h.scheduler.is_deterministic = MagicMock(return_value=False)

    h.git_ops.worktree_base = (tmp_path / '.worktrees').resolve()
    # Mount-presence guard: mark storage present so recovery does not defer.
    h.git_ops.mark_pool_storage_present()
    h.git_ops.cleanup_worktree = AsyncMock()
    h.git_ops.quarantine_worktree = AsyncMock(return_value=NOT_RELOCATED)
    # Rebind lane lifecycle onto the reassigned worktree_base (W11 delta).
    h.git_ops._lane_lifecycle = LaneLifecycle(
        h.git_ops.worktree_base, quarantine_worktree=h.git_ops.quarantine_worktree,
    )
    # Default "still registered" so fabricated lanes take the restore path.
    h.git_ops._is_registered_worktree = AsyncMock(return_value=True)
    # Exercise the best-effort event emits without a real store.
    h.event_store = MagicMock()

    return h


def _make_plan(
    steps_done: int,
    steps_total: int,
    task_id: str = 'test',
    *,
    session_id: str | None = None,
) -> dict:
    """Build a plan dict with the given step-completion counts.

    Mirrors test_crash_recovery.py's ``_make_plan``: when ``session_id`` is
    given the plan is provenance-stamped (signals the recovery path that the
    architect already produced this plan). Recovery keys a plan into
    ``_recovered_plans`` when it has ≥1 ``done`` step.
    """
    steps = []
    for i in range(steps_total):
        steps.append({
            'id': f'step-{i + 1}',
            'description': f'Step {i + 1}',
            'status': 'done' if i < steps_done else 'pending',
            'commit': f'abc{i}' if i < steps_done else None,
        })
    plan: dict = {
        'task_id': task_id,
        'title': 'Test Task',
        'steps': steps,
    }
    if session_id is not None:
        plan['_session_id'] = session_id
    return plan


# ── Composition scaffolding (recover → dispatch seam) ────────────────────────
_DispatchCapture = namedtuple(
    '_DispatchCapture', ['resume_session_id', 'initial_plan', 'emits'],
)

#: What β adopted for one task: the ADOPT half of the two-way seam, as a value.
#: Each field is None when β adopted nothing for that task, so "was it
#: adopted?" is an ``is None`` check rather than a membership test against a
#: harness dict.
_Recovered = namedtuple('_Recovered', ['session', 'plan', 'config_dir'])


def _attach_pool(harness: Harness, size: int = 2) -> WarmLanePool:
    """Attach a WarmLanePool on the harness's (reassigned) worktree_base so
    ``pool.is_lane('_lane-k')`` recognises a fabricated lane as a lane."""
    base = harness.git_ops.worktree_base
    base.mkdir(parents=True, exist_ok=True)
    pool = WarmLanePool(worktree_base=base, size=size)
    harness.git_ops.warm_lane_pool = pool
    return pool


def _make_transcript(base: Path, session_id: str, *, task_id: str) -> Path:
    """Create ``<base>/<CONFIG_DIR_PREFIX><task_id>/projects/<slug>/<sid>.jsonl``
    and return the config dir.

    The dir stem and the transcript filename are DIFFERENT IDENTITIES and must
    not be conflated: the dir is named after the TASK, the ``.jsonl`` inside it
    after the SESSION. That is what production creates —
    ``shared/src/shared/config_dir.py::TaskConfigDir.__init__`` builds
    ``base / f'{CONFIG_DIR_PREFIX}{task_id}'``, reached from
    ``orchestrator/src/orchestrator/workflow.py::TaskWorkflow`` as
    ``TaskConfigDir(self.task_id, base_dir=self.worktree / '.task')``.

    Recovery resolves that dir by DERIVING it from the adopted task id, and
    ``transcript_exists`` re-globs ``<cfg>/projects/*/<sid>.jsonl`` at dispatch
    — so placing the transcript under the lane's ``.task/`` with the
    production dir name satisfies BOTH the boot resolution and the dispatch
    re-glob, and a composed recover→dispatch reaches the EMPTY reason set
    (task 3728 replaced the predicate's ``(True, 'eligible')`` tuple with a
    composite ``frozenset``; ``not reasons`` is now the eligibility predicate
    itself).

    ``CONFIG_DIR_PREFIX`` is imported rather than restated so the creator and
    this fixture provably share one string (INV-5).

    NOTE WHAT THIS SHAPE IS AND IS NOT (task 3730). It is a LIVE config dir,
    which production DELETES on every crash-recovery path —
    ``TaskWorkflow._on_terminal_cleanups``'s ``cleanup_config_dir`` entry runs
    on every terminal exit of ``TaskWorkflow.run``, while ``session_preserved``
    keeps the sidecar. So a row built on this
    helper exercises corroboration by the live transcript, not the state the
    fleet actually presents; the ``delta_`` rows below deliberately do NOT call
    it, and corroborate from the durable archive instead.
    """
    cfg = base / f'{CONFIG_DIR_PREFIX}{task_id}'
    proj = cfg / 'projects' / 'some-slug'
    proj.mkdir(parents=True, exist_ok=True)
    (proj / f'{session_id}.jsonl').write_text('{"type": "summary"}\n')
    return cfg


def _sidecar(
    session_id: str, role: str, *, task_id: str, fresh: bool,
    sidecar_version: int, resume_count: int, age_secs: float | None = None,
) -> dict:
    """Build a v1 or v2 ``agent_session.json`` payload.

    ``fresh=False`` back-dates ``started_at`` to 2× the freshness window so the
    γ guard rejects it as 'stale'. A v1 sidecar carries only the legacy keys
    (no ``task_id`` / ``resume_count`` / ``schema_version``) — the pre-deploy
    shape (B11).

    ``age_secs`` (task 3730) back-dates by an EXACT age and overrides ``fresh``.
    δ needs a third position on the age axis — past ``absolute_resume_age_secs``
    — that ``fresh``'s two-valued vocabulary cannot express, and callers pass a
    multiple of a config field rather than a literal so a re-derived bound
    re-tunes the row. ``fresh`` is kept rather than reworked into
    ``age_secs=0``: every B1–B11 row above reads as "fresh or stale", and
    restating them in seconds would obscure which threshold each is about.
    """
    if age_secs is not None:
        started_at = (datetime.now(UTC) - timedelta(seconds=age_secs)).isoformat()
    elif fresh:
        started_at = datetime.now(UTC).isoformat()
    else:
        window = SessionResumeConfig().freshness_window_secs
        started_at = (datetime.now(UTC) - timedelta(seconds=2 * window)).isoformat()
    payload: dict = {
        'session_id': session_id,
        'role': role,
        'started_at': started_at,
        'owner_pid': 4242,
    }
    if sidecar_version >= 2:
        payload['task_id'] = task_id
        payload['resume_count'] = resume_count
        payload['schema_version'] = 2
    return payload


def _setup_warm_lane_session(
    harness: Harness,
    task_id: str,
    session_id: str,
    *,
    role: str = 'implementer',
    steps_done: int = 3,
    steps_total: int = 5,
    fresh: bool = True,
    with_transcript: bool = True,
    with_plan: bool = True,
    with_sidecar: bool = True,
    sidecar_version: int = 2,
    resume_count: int = 0,
    lane: bool = True,
    age_secs: float | None = None,
) -> Path:
    """Lay down an on-disk warm lane (or cold worktree) mid-invocation.

    Writes what a dispatch of *task_id* into the dir leaves: the lane root's
    ``metadata.json`` naming the task, and ``plan.json`` in the task root
    (stamped w/ the real task_id + partial progress, when ``with_plan``). Also
    a v1/v2 ``<dir>/.task/agent_session.json`` sidecar (when ``with_sidecar``),
    and — when ``with_transcript`` — the corroborating transcript under
    ``<dir>/.task/claude-config-<sid>/...``. Returns the lane/worktree dir.

    ``with_sidecar=False`` models the POST-COMPLETION on-disk state (B10): the
    plan survives but α's ``_invoke`` ``finally`` already cleared the sidecar,
    so recovery finds a plan to recover but NO session to adopt.

    ``with_transcript=False`` is what the δ rows use to model the CRASH-RECOVERY
    state (task 3730): production's ``cleanup_config_dir`` teardown deletes the
    live config dir on every such path, so no ``claude-config-*`` tree exists
    for the boot glob to find and the guard is handed ``config_dir=None``. No
    separate flag was added for it — this one already expresses exactly that,
    and a second spelling of the same suppression would be a helper to keep in
    sync for no gain. ``age_secs`` passes an exact sidecar age through to
    :func:`_sidecar` (see there for why ``fresh`` was not reworked).

    For a warm lane (``lane=True``) a pool is attached and the dir is named
    ``_lane-0`` (≠ the real task_id, by pool-slot design); for a cold worktree
    (``lane=False``, B9) the dir is named after the task_id and no pool is
    attached.
    """
    base = harness.git_ops.worktree_base
    if lane:
        _attach_pool(harness)
        wt = base / '_lane-0'
    else:
        wt = base / task_id
    task_dir = wt / '.task'
    task_dir.mkdir(parents=True, exist_ok=True)
    dispatch = TaskArtifacts.for_task(wt, task_id)
    dispatch.lane_root.mkdir(parents=True, exist_ok=True)
    dispatch.artifact_path('metadata.json').write_text(json.dumps({'task_id': task_id}))
    if with_plan:
        dispatch.task_root.mkdir(parents=True, exist_ok=True)
        dispatch.artifact_path('plan.json').write_text(
            json.dumps(_make_plan(steps_done, steps_total, task_id))
        )
    if with_sidecar:
        (task_dir / 'agent_session.json').write_text(json.dumps(_sidecar(
            session_id, role, task_id=task_id, fresh=fresh,
            sidecar_version=sidecar_version, resume_count=resume_count,
            age_secs=age_secs,
        )))
    if with_transcript:
        _make_transcript(task_dir, session_id, task_id=task_id)
    return wt


def _session_resume_emits(harness: Harness) -> list[tuple]:
    """Return ``[(event_type, kwargs), ...]`` for every session_resume* emit.

    EventType members are referenced here at CALL time (never module scope) —
    matching the test_crash_recovery.py convention.
    """
    wanted = {
        EventType.session_resume,
        EventType.session_resume_fallback,
        EventType.session_resume_capped,
    }
    out: list[tuple] = []
    for call in harness.event_store.emit.call_args_list:  # type: ignore[attr-defined]
        if call.args and call.args[0] in wanted:
            out.append((call.args[0], call.kwargs))
    return out


async def _recover(harness: Harness, task_id: str) -> _Recovered:
    """Drive REAL crash recovery and return what β adopted for *task_id*.

    The ADOPT half of every two-way row here, bundled: recovery deposits its
    result across three harness dicts, and a row that reads all three names the
    same internals four or five times over. Reading them once, here, keeps the
    seam's coupling to those names in one place — and hands the row a value it
    can assert against by identity, which is what the two-way rows are actually
    about.
    """
    await harness._recover_crashed_tasks()
    return _Recovered(
        session=harness._recovered_sessions.get(task_id),
        plan=harness._recovered_plans.get(task_id),
        config_dir=harness._recovered_session_config_dirs.get(task_id),
    )


async def _dispatch_capture(
    harness: Harness, task_id: str, *, task: dict | None = None,
) -> _DispatchCapture:
    """Drive REAL ``_run_slot`` with ``build_workflow`` patched; capture the
    ``resume_session_id`` / ``initial_plan`` kwargs it built + the
    session_resume* emits.

    The assignment's task dict deliberately carries no ``metadata`` key so the
    D4 substrate gate is skipped (its predicate is key-presence).
    """
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = task if task is not None else {'title': f'task {task_id}'}
    sem = MagicMock()
    sem.release = MagicMock()
    with patch('orchestrator.harness.build_workflow') as MockWorkflow:
        mock_wf = AsyncMock()
        mock_wf.artifacts = None
        mock_wf.run.return_value = MagicMock(value='done')
        mock_wf.metrics = MagicMock(
            total_cost_usd=0.0, total_duration_ms=0, agent_invocations=0,
        )
        MockWorkflow.return_value = mock_wf
        await harness._run_slot(assignment, SlotLease(assignment.task_id, harness.scheduler, sem))
        kwargs = MockWorkflow.call_args.kwargs
    return _DispatchCapture(
        resume_session_id=kwargs['resume_session_id'],
        initial_plan=kwargs['initial_plan'],
        emits=_session_resume_emits(harness),
    )


def _adopt_side(harness: Harness, task_id: str) -> tuple[dict, str | None]:
    """The ADOPT-side (β) state a B-family test reads back after recovery.

    Asserts the session and its plan were recovered, and returns
    ``(recovered_plan, stashed_config_dir)`` — the stash being ``None`` when
    boot corroborated no transcript for *task_id*. One named seam for the three
    internal maps the family reads, so a new member of the family restates none
    of them and a change to that state has one place to follow.
    """
    plans = harness._recovered_plans
    assert task_id in harness._recovered_sessions
    assert task_id in plans
    return plans[task_id], harness._recovered_session_config_dirs.get(task_id)


def _seed_lane_record(
    lifecycle: LaneLifecycle, lane: Path, *, task_id: str, branch: str | None = None,
) -> None:
    """Bring *lane*'s durable record to ASSIGNED:*task_id* via the legal
    seed-up ladder (None → SEED → REGISTERED → ASSIGNED).

    Cloned from test_crash_recovery.py:711-725 — mirrors
    ``GitOps._note_assigned_via_route``'s climb. ``branch=None`` seeds a
    branchless record, which trivially satisfies the record-driven recovery
    path's ``rec.branch is None or …`` branch-match check regardless of what
    ``lane_branch_checkouts()`` reports, so a real ``git worktree list`` read
    is never load-bearing here.
    """
    lifecycle.transition(lane, DurableLaneState.SEED, seeded_from_sha='abc')
    lifecycle.transition(lane, DurableLaneState.REGISTERED, branch=branch)
    lifecycle.transition(
        lane, DurableLaneState.ASSIGNED, task_id=task_id, branch=branch,
    )


_WIP_LANE_BASE_SEED = RepoSeed(
    files=(('work.py', 'def f():\n    return 0\n'),), message='Initial commit',
)


async def _make_real_git_lane(
    harness: Harness,
    task_id: str,
    session_id: str,
    *,
    role: str = 'implementer',
    steps_done: int = 3,
    steps_total: int = 5,
) -> tuple[Path, str]:
    """Build a REAL git-initialised warm lane mid-implementer; return
    ``(lane_dir, wip_sha)``.

    Unlike ``_setup_warm_lane_session`` (which fabricates a lane via a bare
    ``mkdir`` and so takes recovery's HEURISTIC plan path), this seeds a
    durable ASSIGNED lane record so recovery takes the RECORD-DRIVEN adopt
    path, AND the lane is a real git repo carrying a committed WIP so a
    post-recovery ``git rev-parse HEAD`` proves the exact WIP sha survives the
    recovery pass — not merely that ``cleanup_worktree`` was skipped.

    Layout: an initial commit from ``seed_repo`` with ``_WIP_LANE_BASE_SEED``,
    followed by a WIP commit. The WIP sha is captured BEFORE the on-disk ``.task`` artifacts are
    laid down, so ``HEAD`` is the WIP commit and the (untracked) ``.task`` dir
    is merely present on disk for recovery to read. The stamped
    ``.task/plan.json`` (partial progress — ≥1 done step, so recovery
    pre-loads it into ``_recovered_plans``), the v2 sidecar, and the
    corroborating transcript mirror ``_setup_warm_lane_session``. The durable
    record is seeded branchless so the record-driven branch-match check is
    trivially satisfied.
    """
    _attach_pool(harness)
    # Real git repo: an initial commit, then a WIP commit whose sha survives.
    lane = seed_repo(harness.git_ops.worktree_base / '_lane-0', _WIP_LANE_BASE_SEED)
    (lane / 'work.py').write_text('def f():\n    return 1  # WIP mid-implementer\n')
    await _run(['git', 'add', '-A'], cwd=lane)
    await _run(['git', 'commit', '-m', 'WIP: mid-implementer'], cwd=lane)
    rc, wip_sha, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
    assert rc == 0
    wip_sha = wip_sha.strip()
    # On-disk .task artifacts (untracked — HEAD stays at the WIP commit).
    task_dir = lane / '.task'
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / 'plan.json').write_text(
        json.dumps(_make_plan(steps_done, steps_total, task_id))
    )
    (task_dir / 'agent_session.json').write_text(json.dumps(_sidecar(
        session_id, role, task_id=task_id, fresh=True,
        sidecar_version=2, resume_count=0,
    )))
    _make_transcript(task_dir, session_id, task_id=task_id)
    # Durable ASSIGNED record → record-driven adopt path (branchless).
    _seed_lane_record(
        harness.git_ops._lane_lifecycle, lane, task_id=task_id, branch=None,
    )
    # Hermetic, deterministic branch-checkout read: the record is branchless so
    # the value is irrelevant to branch_ok, but pinning it avoids depending on
    # the host's real `git worktree list` (mirrors the record-driven recovery
    # tests in test_crash_recovery.py, which all stub this).
    harness.git_ops.lane_branch_checkouts = AsyncMock(return_value={})
    return lane, wip_sha


def _storm_queue() -> MagicMock:
    """A stand-in escalation queue for the B8 fallback-storm test.

    Mirrors test_crash_recovery.py's ``TestSessionResumeStorm._queue``:
    ``has_open_l1`` → False (no existing L1 to dedupe against), ``make_id`` →
    a fixed id, and a default-MagicMock ``submit`` whose ``call_count`` /
    ``call_args`` the storm assertion inspects.
    """
    q = MagicMock()
    q.has_open_l1 = MagicMock(return_value=False)
    q.make_id = MagicMock(return_value='sr-storm')
    return q


def _arm_storm_queue(harness: Harness) -> MagicMock:
    """Install the stand-in escalation queue on *harness* and return it.

    One of three seams through which this suite touches the harness's storm
    state — the `_reasons_for` convention test_crash_recovery.py applies to the
    same fields. Naming each private attribute ONCE keeps a rename to one edit
    and keeps the coupling a reader has to hold in their head to one line.
    """
    queue = _storm_queue()
    harness._escalation_queue = queue
    return queue


def _filed(harness: Harness) -> list:
    """Every escalation submitted to the harness's queue so far, in order.

    Reads the stand-in queue ``_arm_storm_queue`` installed, so the declared
    ``EscalationQueue | None`` type carries neither the armed-ness nor the
    MagicMock recording attributes — the same suppression this suite already
    uses for ``harness.event_store.emit.call_args_list``.
    """
    submitted = harness._escalation_queue.submit.call_args_list  # type: ignore[attr-defined]
    return [call.args[0] for call in submitted]


def _streak(harness: Harness) -> int:
    """The current run of genuine session-resume failures."""
    return harness._session_resume_fallback_streak


# ── B1: clean SIGTERM mid-implementer, warm lane ─────────────────────────────
@pytest.mark.asyncio
async def test_b1_warm_lane_adopts_then_injects_same_session(harness: Harness):
    """B1 — the flagship two-way seam: REAL recovery adopts the session/plan,
    then that SAME recovered state flows through REAL ``_run_slot`` as
    ``resume_session_id`` + ``initial_plan`` with one ``session_resume`` event.

    Chains β's output (``_recovered_sessions`` / ``_recovered_session_config_dirs``
    / ``_recovered_plans``) straight into γ's input, proving they are the same
    dict (``is`` identity) — not merely equal — across the boot→dispatch seam.
    """
    task_id, session_id = '42', 'uuid-b1-implementer'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()

    rec = await _recover(harness, task_id)

    # ── ADOPT side (β) ──
    assert rec.session is not None
    assert rec.session['session_id'] == session_id
    assert rec.config_dir is not None
    assert rec.plan is not None
    harness.git_ops.cleanup_worktree.assert_not_called()  # type: ignore[attr-defined]

    # ── INJECT side (γ) ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is rec.session
    assert cap.resume_session_id['session_id'] == session_id
    assert cap.initial_plan is rec.plan
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


# ── Invocation-level driver (γ → invocation seam; α sidecar rewrite) ─────────
# Cloned from test_workflow_agent_session_preserve.py: a REAL-git TaskWorkflow
# over a real worktree + real on-disk TaskArtifacts, driving the REAL _invoke
# with only invoke_with_cap_retry patched. Used by B1 (journal proof), B10
# (completion clears the sidecar) and B11 (v1→v2 rewrite on next write).
_InvokeCapture = namedtuple(
    '_InvokeCapture', ['kwargs', 'workflow', 'cwd', 'sidecar_midflight'],
)


# The ``projects/<encoded-cwd>/`` component the CLI writes its session JSONL
# under.  Its VALUE is deliberately arbitrary here: CLI 2.1.236 was measured
# (task 3578 hard gate) to scan every ``projects/*/`` subdir by session id and
# to ignore both this directory's name and the ``cwd`` recorded inside the
# records, which is exactly why the restore mirrors the archive's own encoded
# component verbatim instead of re-deriving one for the new lane.
_RESUME_ENC = '-home-leo-src-dark-factory--worktrees-lane-a'
_TRANSCRIPT_BYTES = b'{"type":"user","message":{"role":"user","content":"p"}}\n'


def _seed_live_transcript(
    config_dir: Path, sid: str, data: bytes = _TRANSCRIPT_BYTES,
) -> Path:
    """Lay a transcript where ``transcript_exists`` (and the CLI) finds it:
    ``<config_dir>/projects/<ENC>/<sid>.jsonl``.

    Shape copied from test_transcript_archival_boundary_gate.py:_write_transcript
    so the two suites cannot drift on the layout the producer writes.
    """
    p = Path(config_dir) / 'projects' / _RESUME_ENC / f'{sid}.jsonl'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _seed_archived_transcript(
    repo: Path, task_id: str, sid: str, data: bytes = _TRANSCRIPT_BYTES,
) -> Path:
    """Lay a DURABLE archive entry where ``durable_archive_path`` finds it:
    ``<project_root>/data/orchestrator/agent-transcripts/<task_id>/<ENC>/<sid>.jsonl``.

    ``_config(repo)`` sets ``project_root=repo``, so the archive root the
    dispatch path composes (``project_root / transcript_archive.root``) lands
    under the repo tmpdir — OUTSIDE the worktree, exactly as in production.
    """
    p = (
        Path(repo) / 'data' / 'orchestrator' / 'agent-transcripts'
        / str(task_id) / _RESUME_ENC / f'{sid}.jsonl'
    )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _config(git_repo: Path, **overrides) -> OrchestratorConfig:
    """A hermetic OrchestratorConfig rooted at *git_repo* (transcript-archive
    disabled so _invoke's finally hook is a no-op)."""
    kwargs: dict = dict(
        project_root=git_repo,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees',
        ),
        transcript_archive={'enabled': False},
    )
    kwargs.update(overrides)
    return OrchestratorConfig(**kwargs)


def _resume_assignment(task_id: str) -> TaskAssignment:
    return TaskAssignment(
        task_id=task_id,
        task={
            'id': task_id, 'title': 'X', 'description': 'Y', 'status': 'pending',
            'metadata': {'files': ['lib']}, 'dependencies': [],
        },
        modules=['lib'],
    )


async def _make_resumed_workflow(
    config: OrchestratorConfig, git_ops: GitOps, task_assignment: TaskAssignment,
    resume_session_id, resume_outcome_sink=None,
) -> tuple[TaskWorkflow, Path]:
    """Build a probe TaskWorkflow with a REAL on-disk TaskArtifacts + config_dir.

    Mirrors test_workflow_agent_session_preserve.py:_make_workflow — direct
    _invoke skips run()'s setup, so _config_dir is set MANUALLY at the legacy
    ``.task`` root (the autouse meta-root fixture is deliberately un-imported).
    """
    wt_info = await git_ops.create_worktree(task_assignment.task_id)
    cwd = wt_info.path
    workflow = TaskWorkflow(
        assignment=task_assignment,
        config=config,
        git_ops=git_ops,
        scheduler=FakeScheduler(),  # type: ignore[arg-type]
        briefing=FakeBriefing(),  # type: ignore[arg-type]
        mcp=FakeMcp(),  # type: ignore[arg-type]
        resume_session_id=resume_session_id,
        resume_outcome_sink=resume_outcome_sink,
    )
    artifacts = TaskArtifacts(cwd)
    artifacts.init(task_assignment.task_id, 'X', 'Y')
    workflow.artifacts = artifacts
    workflow._config_dir = TaskConfigDir(task_assignment.task_id, base_dir=cwd / '.task')
    return workflow, cwd


async def _invoke(workflow: TaskWorkflow, role, cwd: Path) -> AgentResult:
    """The one place this file drives the private ``TaskWorkflow._invoke``."""
    return await workflow._invoke(role, fixed_prompt('p'), cwd)


async def _drive_resumed_invoke(
    tmp_path: Path, recovered_session, role, caplog, *, task_id: str = '42',
    seed_transcript: bool = False,
    seed_archive: bool = False,
    config_overrides: dict | None = None,
    event_store=None,
    slug: str = '',
    result_kwargs: dict | None = None,
    drop_config_dir: bool = False,
    resume_outcome_sink=None,
    restore_fault: OSError | None = None,
) -> _InvokeCapture:
    """Feed *recovered_session* as ``resume_session_id`` into a REAL
    ``TaskWorkflow`` and drive ``_invoke(role, 'p', cwd)`` with
    ``invoke_with_cap_retry`` patched. Snapshots the sidecar MID-invocation
    (the finally clears it on completion) and captures the iwcr kwargs.

    ``seed_transcript`` lays the recovered session's JSONL into the workflow's
    OWN ``_config_dir`` before the drive — the state a same-lane resume starts
    from, and the premise every pre-3578 caller left implicit.
    ``seed_archive`` instead lays it only into the durable archive under
    ``project_root``, the pooled-warm-lane state this task exists to rehydrate.
    ``result_kwargs`` overrides fields on the ``AgentResult`` the patched
    ``invoke_with_cap_retry`` returns — used to hand back the
    ``resume_fallbacks`` count the CLI-stage instrumentation reads.
    ``resume_outcome_sink`` wires ε's reporting seam; it defaults to None, so
    every pre-existing caller drives the un-instrumented path unchanged.
    ``drop_config_dir`` clears ``workflow._config_dir`` after construction,
    driving the arm site's third scoping arm: with no concrete directory there
    is nowhere correct to glob, so the corroboration must NOT veto.
    ``restore_fault`` is raised from ``shutil.copyfile`` during the ``_invoke``
    drive only. That puts it inside ``restore_archived_transcript`` past every
    early return, and never in this helper's own ``seed_repo``, which copies its
    template through ``shutil``.
    """
    require_code_default_config()
    caplog.set_level(logging.INFO)
    sid = (recovered_session or {}).get('session_id', 'x')
    repo = seed_repo(tmp_path / f'resume-repo-{slug or sid}', LIB_FUNCTION_SEED)
    git_ops = GitOps(
        GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees',
        ),
        repo,
    )
    config = _config(repo, **(config_overrides or {}))
    assignment = _resume_assignment(task_id)
    workflow, cwd = await _make_resumed_workflow(
        config, git_ops, assignment, recovered_session,
        resume_outcome_sink=resume_outcome_sink,
    )
    workflow.event_store = event_store
    if seed_transcript:
        assert workflow._config_dir is not None
        _seed_live_transcript(workflow._config_dir.path, sid)
    if seed_archive:
        _seed_archived_transcript(repo, task_id, sid)
    if drop_config_dir:
        workflow._config_dir = None
    snapshot: dict = {}

    def _side_effect(**kwargs):
        start_session(kwargs)
        assert workflow.artifacts is not None
        snapshot['sidecar'] = workflow.artifacts.read_agent_session()
        return AgentResult(success=True, output='', **(result_kwargs or {}))

    fault = contextlib.nullcontext() if restore_fault is None else patch(
        'shared.transcript_archive.shutil.copyfile', side_effect=restore_fault,
    )
    with fault, patch(
        'orchestrator.workflow.invoke_with_cap_retry',
        new_callable=AsyncMock, side_effect=_side_effect,
    ) as mock_iwcr:
        await _invoke(workflow, role, cwd)

    return _InvokeCapture(
        kwargs=mock_iwcr.call_args.kwargs,
        workflow=workflow,
        cwd=cwd,
        sidecar_midflight=snapshot.get('sidecar'),
    )


# ── B1: invocation-level journal proof (γ → invocation seam) ─────────────────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1_resumed_invocation_journals_prior_session(
    harness: Harness, tmp_path: Path, caplog,
):
    """B1 (γ→invocation): the adopted session dict, fed as ``resume_session_id``
    into a REAL ``TaskWorkflow``, drives a REAL ``_invoke`` that passes the SAME
    session id to ``invoke_with_cap_retry`` and journals ``resuming prior
    session <sid>``.

    Chains β's adopted dict straight into α's resumed invocation — the strongest
    "the resumed invocation actually used the session" proof ω can make without
    a live agent.
    """
    task_id, session_id = '77', 'uuid-b1-journal'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]

    # seed_transcript makes this row's previously-IMPLICIT premise explicit
    # (task 3578): the session id reaches invoke_with_cap_retry only once the
    # arm site corroborates the transcript against the config dir it exports.
    # The B1v rows below own the provably-absent case.
    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, seed_transcript=True,
    )

    assert cap.kwargs['resume_session_id'] == session_id
    assert f'resuming prior session {session_id}' in caplog.text


# ── B1v: the arm-site VETO — corroborate against the config dir we will USE ──
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1v_invoke_vetoes_resume_when_transcript_provably_absent(
    harness: Harness, tmp_path: Path, caplog,
):
    """The core defect (task 3578): ``_invoke`` armed ``--resume`` from the
    recovered sidecar with ZERO corroboration against ``self._config_dir`` —
    the directory it is about to export as ``CLAUDE_CONFIG_DIR``.

    The harness guard corroborated a BOOT-TIME snapshot path; under a pooled
    warm lane ``self._config_dir`` is constructed fresh from whatever lane was
    acquired AFTERWARDS, so the two can disagree.  When they do, the CLI exits
    ``No conversation found with session ID`` having emitted no runs.db event at
    all — the measured, invisible failure population.

    Here the config dir is real but EMPTY and no archive exists, so the resume
    is provably unreachable: ``_invoke`` must fall through to a FRESH session
    rather than arm a doomed one.  The pending fields must also be consumed, so
    a permanently-unreachable sid cannot be re-attempted every iteration.
    """
    task_id, session_id = '78', 'uuid-b1v-veto'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]

    cap = await _drive_resumed_invoke(tmp_path, recovered, IMPLEMENTER, caplog)

    # Armed nothing, and allocated a genuinely fresh id — not the doomed one.
    assert cap.kwargs['resume_session_id'] is None
    fresh = cap.kwargs['session_id']
    assert fresh != session_id
    uuid.UUID(fresh)  # a real uuid4, not a recycled or empty string
    # Consumed-on-first-use: a sid we just proved unreachable must not be
    # retried on the next invocation of this role.
    assert cap.workflow._pending_resume_session_id is None
    assert cap.workflow._pending_resume_role is None
    # Loud, and greppable by BOTH coordinates of the disagreement.
    assert session_id in caplog.text
    assert str(cap.workflow._config_dir.path) in caplog.text
    assert any(
        r.levelname == 'WARNING' and session_id in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1v_invoke_arms_resume_when_transcript_present_in_config_dir(
    harness: Harness, tmp_path: Path, caplog,
):
    """The veto's mirror image: it is scoped to PROVABLE ABSENCE, not blanket.

    Same recovered session, same real config dir — but the transcript is
    actually sitting in it, so the corroboration succeeds and ``--resume`` is
    armed exactly as before.  Scoping copied verbatim from the precedent at
    ``cli_invoke.py`` ("we have a directory and the transcript is provably not
    in it"), whose own comment says it mirrors the orchestrator's guard.
    """
    task_id, session_id = '79', 'uuid-b1v-present'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, seed_transcript=True,
    )

    assert cap.kwargs['resume_session_id'] == session_id
    assert cap.kwargs['session_id'] == session_id
    assert f'resuming prior session {session_id}' in caplog.text


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1v_no_config_dir_arms_the_resume_unchanged(
    harness: Harness, tmp_path: Path, caplog,
):
    """The veto's THIRD arm, and the one a future tightening would silently
    break: ``self._config_dir is None`` → corroborated, arm as before.

    The scoping is deliberate and copied from ``cli_invoke.py``'s precedent —
    without a concrete directory there is no correct place to glob (the process
    default ``~/.claude`` would be wrong for any caller under an isolated
    ``CLAUDE_CONFIG_DIR``), so the veto is scoped to "we HAVE a directory and
    the transcript is provably not in it".  Rewriting the check as
    ``self._config_dir is not None and transcript_exists(...)`` would veto every
    config-dir-less dispatch — and every other row in this file would still
    pass, because they all set one.  This row is the only thing standing there.
    """
    task_id, session_id = '88', 'uuid-b1v-no-config-dir'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
        drop_config_dir=True, event_store=store,
    )

    assert cap.workflow._config_dir is None  # the premise actually held
    assert cap.kwargs['resume_session_id'] == session_id
    assert cap.kwargs['session_id'] == session_id
    assert f'resuming prior session {session_id}' in caplog.text
    # Not a loss: nothing was vetoed, so nothing is counted.
    assert store.of_type(EventType.session_resume_failed) == []


# ── B1r: the RESTORE — rehydrate from the durable archive at the arm site ────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1r_invoke_rehydrates_transcript_from_durable_archive(
    harness: Harness, tmp_path: Path, caplog,
):
    """This task's headline behaviour: under a pooled warm lane the config dir
    the workflow is about to export has NEVER seen the recovered session's
    JSONL — the dir that held it was destroyed at lane teardown — but the
    durable archive under ``project_root`` still has it.

    ``_invoke`` must rehydrate it BEFORE corroborating, so the veto is
    satisfied by a genuinely restored transcript and the resume becomes real
    instead of a silent fresh start.

    Note ``_config`` sets ``transcript_archive={'enabled': False}``: the restore
    deliberately does not consult that flag (archival switched off today still
    leaves restorable archives from yesterday), so this row also pins that.
    """
    task_id, session_id = '80', 'uuid-b1r-restore'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, seed_archive=True,
    )

    # (a) the veto did NOT fire — the restore satisfied it.
    assert cap.kwargs['resume_session_id'] == session_id
    assert cap.kwargs['session_id'] == session_id
    # (b) the transcript is PHYSICALLY there now, at the layout the CLI globs.
    cfg = cap.workflow._config_dir.path
    assert transcript_exists(cfg, session_id)
    restored = list(cfg.glob(f'projects/*/{session_id}.jsonl'))
    assert len(restored) == 1
    assert restored[0].read_bytes() == _TRANSCRIPT_BYTES
    # The archive's own encoded-cwd component is mirrored VERBATIM (measured:
    # CLI 2.1.236 ignores this directory's name, so re-encoding it would buy a
    # second implementation obliged to track a private encoding forever).
    assert restored[0].parent.name == _RESUME_ENC
    # (c) the win is greppable in the journal.
    assert any(
        r.levelname == 'INFO'
        and 'archive' in r.getMessage()
        and session_id in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1r_restore_from_archive_false_leaves_the_veto_to_fire(
    harness: Harness, tmp_path: Path, caplog,
):
    """The narrow kill switch: with ``session_resume.restore_from_archive`` off
    and the SAME archive present, no rehydration happens and the step-12 veto
    fires instead.

    Distinct from ``enabled``, which kills the whole feature at the harness
    guard: an operator can disable restoration alone without going blind on the
    resume population — which is why the veto (and its WARNING) must still run.
    """
    task_id, session_id = '81', 'uuid-b1r-killswitch'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, seed_archive=True,
        event_store=store,
        config_overrides={
            'session_resume': SessionResumeConfig(restore_from_archive=False),
        },
    )

    assert cap.kwargs['resume_session_id'] is None
    assert cap.kwargs['session_id'] != session_id
    # Nothing was written into the config dir — a disabled restore leaves NO
    # trace, exactly as a miss does.
    assert not transcript_exists(cap.workflow._config_dir.path, session_id)
    assert not (cap.workflow._config_dir.path / 'projects').exists()
    # …and the veto still ran, so the population stays observable.
    assert any(
        r.levelname == 'WARNING' and session_id in r.getMessage()
        for r in caplog.records
    )
    # The event says WHY nothing was restored: 'disabled', not the 'miss' an
    # absent archive produces.  Collapsing the two would make an operator read
    # a deliberately-pulled kill switch as an archive-coverage failure.
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data']['restore'] == 'disabled'


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1r_restore_fault_degrades_to_a_fresh_dispatch(
    harness: Harness, tmp_path: Path, caplog,
):
    """A broken restore costs CONTEXT, never a DISPATCH — the entire reason the
    ``try/except`` around the archive-root composition exists.

    ``resolve_archive_root`` is deliberately not total: under a config
    regression either operand can be a type ``Path.__truediv__`` refuses (a
    ``None`` ``project_root``, a non-PathLike ``root`` from malformed YAML) and
    it raises ``TypeError`` — here, on the production dispatch path.  Unguarded,
    a mere config regression would escalate into a dispatch fault.  Injected
    here as the exception itself, so the row pins the DEGRADATION (fresh
    dispatch + WARNING + a countable event), not one particular bad config.
    """
    task_id, session_id = '89', 'uuid-b1r-fault'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    with patch(
        'orchestrator.workflow.resolve_archive_root',
        side_effect=TypeError("unsupported operand type(s) for /: 'NoneType' and 'str'"),
    ):
        cap = await _drive_resumed_invoke(
            tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
            seed_archive=True, event_store=store,
        )

    # (a) the dispatch still HAPPENED, fresh — _invoke did not raise.
    assert cap.kwargs['resume_session_id'] is None
    fresh = cap.kwargs['session_id']
    assert fresh != session_id
    uuid.UUID(fresh)
    assert cap.workflow._pending_resume_session_id is None
    assert cap.workflow._pending_resume_role is None
    # (b) loud, and greppable by the structured event name.
    assert any(
        r.levelname == 'WARNING'
        and getattr(r, 'event', '') == 'session_resume_restore_fault'
        and session_id in r.getMessage()
        for r in caplog.records
    )
    # (c) countable, and distinguishable from an archive MISS — the whole point
    # of an outcome string: here the archive was seeded and present, so a bool
    # would have reported the same False as a genuinely missing archive and
    # sent the operator to check coverage that is in fact fine.
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data']['stage'] == 'pre_flight'
    assert failed[0]['data']['restore'] == 'fault'


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1r_an_internal_restore_fault_is_a_fault_not_a_miss(
    harness: Harness, tmp_path: Path, caplog,
):
    """The MAJORITY of real restore faults must land in ``fault``, not ``miss``.

    The row above injects the only fault the arm site could originally see: a
    ``TypeError`` out of ``resolve_archive_root``.  Every OTHER real fault —
    an unreadable archive, ENOSPC part-way, a corrupt gzip member, a config
    dir whose parent is a regular file — happens INSIDE
    ``restore_archived_transcript``, which is total by default and answers all
    of them with the same ``None`` a plain miss returns.  The arm site's
    ``else`` arm then stamps ``'miss'``, telling an operator to go work archive
    COVERAGE while the restore path itself is the broken thing — the exact
    misdiagnosis the outcome-string split exists to prevent, applied to almost
    the whole fault population.

    The fault is injected at ``shutil.copyfile`` — inside the helper, past
    every early-return — so this row pins the classification of a fault the
    caller cannot see unaided, rather than re-pinning the one it already could.
    """
    task_id, session_id = '90', 'uuid-b1r-internal-fault'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
        seed_archive=True, event_store=store,
        restore_fault=OSError(errno.ENOSPC, 'No space left on device'),
    )

    # (a) still a FRESH dispatch: a broken restore costs context, never a
    # dispatch, and the doomed session id is consumed so it cannot be retried
    # forever.
    assert cap.kwargs['resume_session_id'] is None
    fresh = cap.kwargs['session_id']
    assert fresh != session_id
    uuid.UUID(fresh)
    assert cap.workflow._pending_resume_session_id is None
    assert cap.workflow._pending_resume_role is None
    # (b) classified as what it IS.  The archive was seeded and present, so
    # 'miss' here would be a lie about coverage, not merely a coarse label.
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data']['stage'] == 'pre_flight'
    assert failed[0]['data']['restore'] == 'fault'
    # (c) and greppable at the dispatch layer, same as the composition fault.
    assert any(
        r.levelname == 'WARNING'
        and getattr(r, 'event', '') == 'session_resume_restore_fault'
        and session_id in r.getMessage()
        for r in caplog.records
    )


class _RecordingEventStore:
    """Minimal EventStore stand-in capturing ``(event_type, kwargs)`` emits.

    A real ``EventStore`` would be a SQLite round-trip per row for no added
    proof; ``emit`` is the whole surface ``_invoke`` uses.
    """

    def __init__(self) -> None:
        self.emits: list[tuple] = []

    def emit(self, event_type, **kwargs) -> None:
        self.emits.append((event_type, kwargs))

    def of_type(self, event_type) -> list[dict]:
        return [kw for et, kw in self.emits if et is event_type]


# The three PER-DISPATCH session-resume types emitted by the _run_slot guard.
# The ratio recipe documented on EventType divides by their sum, so this path
# must never add a fourth term to that denominator.
_PER_DISPATCH_RESUME_EVENTS = (
    EventType.session_resume,
    EventType.session_resume_fallback,
    EventType.session_resume_capped,
)


# ── B1e: the pre-flight instrumentation event ───────────────────────────────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_veto_emits_session_resume_failed_pre_flight(
    harness: Harness, tmp_path: Path, caplog,
):
    """The second half of this task's user-observable signal: the veto is now
    measurable in runs.db, not merely journalled.

    Before this, a resume armed against a transcript the CLI could not find
    produced NO runs.db row anywhere — the invisible population the task
    measured at 28 occurrences.  ``data.stage`` splits the two populations:
    ``pre_flight`` here (we vetoed before invoking), ``cli`` when the CLI itself
    rejected a resume we did arm.
    """
    task_id, session_id = '82', 'uuid-b1e-preflight'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, event_store=store,
    )

    assert cap.kwargs['resume_session_id'] is None
    uuid.UUID(cap.kwargs['session_id'])
    assert cap.workflow._pending_resume_session_id is None
    assert cap.workflow._pending_resume_role is None
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data'] == {
        'stage': 'pre_flight',
        'session_id': session_id,
        'role': IMPLEMENTER.name,
        # An OUTCOME, not a bool: this row has restoration ENABLED and no
        # archive entry, which is the archive-coverage case operators are told
        # to read as "archives are missing" — distinguishable only because
        # 'miss' is not the same value as 'disabled' or 'fault'.
        'restore': 'miss',
    }
    # The per-dispatch denominator is untouched by this per-INVOCATION path.
    for et in _PER_DISPATCH_RESUME_EVENTS:
        assert store.of_type(et) == []


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_no_pre_flight_event_when_the_resume_succeeds(
    harness: Harness, tmp_path: Path, caplog,
):
    """Both success paths — transcript already live, and transcript restored
    from the durable archive — are silent.

    A failure event that also fires on success is not an instrument; the
    ``pre_flight`` population must count exactly the resumes that were lost.
    """
    harness.config.session_resume = SessionResumeConfig()

    for idx, (task_id, session_id, mode) in enumerate((
        ('83', 'uuid-b1e-live', 'live'),
        ('84', 'uuid-b1e-restored', 'restored'),
    )):
        _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
        await harness._recover_crashed_tasks()
        recovered = harness._recovered_sessions[task_id]
        store = _RecordingEventStore()

        cap = await _drive_resumed_invoke(
            tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
            event_store=store, slug=f'b1e-{idx}',
            seed_transcript=mode == 'live', seed_archive=mode == 'restored',
        )

        assert cap.kwargs['resume_session_id'] == session_id, mode
        assert store.of_type(EventType.session_resume_failed) == [], mode
        for et in _PER_DISPATCH_RESUME_EVENTS:
            assert store.of_type(et) == [], mode


# ── B1e: the CLI-stage instrumentation event ────────────────────────────────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_cli_stage_event_when_the_cli_rejected_an_armed_resume(
    harness: Harness, tmp_path: Path, caplog,
):
    """The OTHER uninstrumented population: the resume was armed, the CLI
    rejected it, ``invoke_with_cap_retry`` silently retried fresh and returned
    a SUCCESS.

    Nothing anywhere records that loss today — the invocation looks perfect
    from runs.db, because the fresh retry worked.  ``shared`` has no event
    store, so the count rides out on ``AgentResult.resume_fallbacks`` and the
    orchestrator turns it into the ``stage='cli'`` half of
    ``session_resume_failed``.

    Seeded LIVE, so the pre-flight veto provably did not fire: this row isolates
    the CLI-stage emit rather than re-testing step-12.
    """
    task_id, session_id = '85', 'uuid-b1e-cli'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True, event_store=store,
        result_kwargs={
            'resume_fallbacks': 1,
            'resume_fallback_session_ids': (session_id,),
        },
    )

    # The resume WAS armed — this is not the vetoed population.
    assert cap.kwargs['resume_session_id'] == session_id
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data'] == {
        'stage': 'cli',
        'session_id': session_id,
        'session_ids': [session_id],
        'role': IMPLEMENTER.name,
        'fallbacks': 1,
    }
    # Per-INVOCATION, so the per-dispatch ratio denominator is untouched.
    for et in _PER_DISPATCH_RESUME_EVENTS:
        assert store.of_type(et) == []


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_cli_stage_event_reports_the_fallback_count(
    harness: Harness, tmp_path: Path, caplog,
):
    """``data.fallbacks`` carries the count, not a bare boolean.

    ``invoke_with_cap_retry`` can arm and lose a resume more than once inside a
    single invocation (a caller resume fails, the fresh retry hits a cap that
    carries a session id, that re-armed resume fails too).  Collapsing the
    count to a flag would under-report the loss on exactly the pathological
    invocations worth finding.
    """
    task_id, session_id = '86', 'uuid-b1e-cli-2'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True, event_store=store,
        result_kwargs={
            'resume_fallbacks': 2,
            # The realistic pair: the resume WE adopted, then the one
            # invoke_with_cap_retry re-armed itself off the capped attempt.
            'resume_fallback_session_ids': (session_id, 'sess-capped-rearm'),
        },
    )

    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data']['stage'] == 'cli'
    assert failed[0]['data']['fallbacks'] == 2
    # Both lost sessions are NAMED, oldest first, and the scalar session_id is
    # the resume this orchestrator adopted — not the pre-allocated id, which a
    # fresh retry inside cli_invoke has already regenerated by then.
    assert failed[0]['data']['session_ids'] == [session_id, 'sess-capped-rearm']
    assert failed[0]['data']['session_id'] == session_id


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_no_cli_stage_event_when_the_resume_held(
    harness: Harness, tmp_path: Path, caplog,
):
    """``resume_fallbacks == 0`` emits nothing — the overwhelmingly common case.

    A failure event that also fires on success is not an instrument.  This is
    also the row that keeps the emit cheap for every ordinary invocation.
    """
    task_id, session_id = '87', 'uuid-b1e-cli-ok'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    await harness._recover_crashed_tasks()
    recovered = harness._recovered_sessions[task_id]
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, recovered, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True, event_store=store,
    )

    assert cap.kwargs['resume_session_id'] == session_id
    assert store.of_type(EventType.session_resume_failed) == []


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b1e_no_cli_stage_event_when_we_never_adopted_a_resume(
    tmp_path: Path, caplog,
):
    """The counter is NOT the predicate: a non-zero ``resume_fallbacks`` on a
    dispatch this orchestrator never resumed emits nothing.

    ``cli_invoke`` increments the counter for any resumed attempt that failed
    non-cap and was retried fresh — including one its OWN cap-retry loop
    re-armed (``invoke_kwargs['resume_session_id'] = result.session_id``, pinned
    by ``shared/tests/test_cli_invoke.py::test_two_resume_fallbacks_counted``).
    A plain FRESH dispatch that hits a cap therefore comes back with a
    non-zero count while no resume was ever adopted here.  Counting those
    inflates precisely the ratio OPERATIONS.md tells operators to read against
    ``session_resume`` — "of the resumes we DECIDED to make, how many did not
    survive?" — and can push it above 1, which is why the emit gates on our own
    armed session id rather than on the counter.
    """
    store = _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, None, IMPLEMENTER, caplog, task_id='90', event_store=store,
        slug='b1e-never-adopted',
        result_kwargs={
            'resume_fallbacks': 1,
            'resume_fallback_session_ids': ('sess-capped-rearm',),
        },
    )

    # Fresh dispatch: nothing was recovered, so nothing was armed.
    assert cap.kwargs['resume_session_id'] is None
    assert store.of_type(EventType.session_resume_failed) == []


# ── B1: WIP commit preserved across recovery + architect skipped ─────────────
@pytest.mark.asyncio
async def test_b1_recovery_preserves_wip_commit_and_skips_architect(
    harness: Harness,
):
    """B1 (WIP-preserve + architect-skip): a REAL git lane carrying a committed
    WIP is record-adopted at recovery — its WIP commit stays reachable and the
    lane is NEVER cleaned up — and the recovered plan flows through REAL
    ``_run_slot`` as ``initial_plan`` (the ratified complete-plan invariant
    skips the architect).

    Preserving committed WIP is the precondition for DISK_BACKSTOP_REUSE at
    re-acquire: recovery adopts the lane in place rather than resetting or
    removing it, so the next dispatch resumes atop the surviving commit. The
    lane is a REAL git repo so ``git rev-parse HEAD`` proves the exact WIP sha
    survives the recovery pass (not merely that ``cleanup_worktree`` was
    skipped).
    """
    task_id, session_id = '55', 'uuid-b1-wip'
    lane, wip_sha = await _make_real_git_lane(harness, task_id, session_id)
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): the real git lane is record-adopted, not cleaned ──
    assert task_id in harness._recovered_plans
    assert task_id in harness._recovered_sessions
    assert harness._recovered_sessions[task_id]['session_id'] == session_id
    harness.git_ops.cleanup_worktree.assert_not_called()  # type: ignore[attr-defined]

    # ── WIP commit survives: still the exact sha, reachable via git ──
    rc, head, _ = await _run(['git', 'rev-parse', 'HEAD'], cwd=lane)
    assert rc == 0
    assert head.strip() == wip_sha

    # ── INJECT side (γ): architect skipped — recovered plan is initial_plan ──
    recovered_plan = harness._recovered_plans[task_id]
    cap = await _dispatch_capture(harness, task_id)
    assert cap.initial_plan is recovered_plan


# ── B2: SIGKILL crash mid-implementer, warm lane — uniform-scope proof ───────
@pytest.mark.asyncio
async def test_b2_sigkill_warm_lane_identical_to_b1(harness: Harness):
    """B2 — a SIGKILL crash mid-implementer yields the SAME adopt+inject
    outcome as B1's clean SIGTERM.

    The mechanism keys on sidecar PRESENCE, not on how the process died: a
    SIGKILL (the ``_invoke`` ``finally`` that clears the sidecar NEVER ran) and
    a clean SIGTERM (α's ``agent_session_preserved`` re-writes it on the
    CancelledError path) both leave an IDENTICAL on-disk v2 sidecar, and the
    shutdown mode is simply not observable at recovery time — it is α's
    concern, covered by test_workflow_agent_session_preserve.py::
    TestPreserveOnCancellation. ω therefore proves B2 ≡ B1: session adopted,
    config_dir stashed, plan recovered, ``resume_session_id`` is the same
    session, and exactly one ``session_resume`` event.
    """
    task_id, session_id = '43', 'uuid-b2-sigkill'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β) — identical to B1 ──
    assert task_id in harness._recovered_sessions
    assert harness._recovered_sessions[task_id]['session_id'] == session_id
    assert task_id in harness._recovered_session_config_dirs
    assert task_id in harness._recovered_plans
    harness.git_ops.cleanup_worktree.assert_not_called()  # type: ignore[attr-defined]

    adopted = harness._recovered_sessions[task_id]
    recovered_plan = harness._recovered_plans[task_id]

    # ── INJECT side (γ) — identical to B1 ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is adopted
    assert cap.resume_session_id['session_id'] == session_id
    assert cap.initial_plan is recovered_plan
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


# ── B3: restart mid-architect, warm lane, no plan yet ────────────────────────
@pytest.mark.asyncio
async def test_b3_mid_architect_no_plan_adopts_session_lane_preserved(
    harness: Harness,
):
    """B3 — a restart MID-ARCHITECT (before any plan.json was written) still
    adopts the architect session, and at dispatch resumes it WITHOUT skipping
    the architect (no recovered plan → ``initial_plan is None``).

    Two-way: β adopts the architect session (keyed by the v2 sidecar's own
    ``task_id``, the only identity source on a no-plan lane) with NO recovered
    plan, and γ injects that SAME session as ``resume_session_id`` while leaving
    ``initial_plan`` None — so the resumed invocation re-enters the architect
    (the complete-plan-skips-architect invariant does NOT fire without a plan).

    LANDED-BEHAVIOR NOTE (mirrors ω design_decision #3 for B6): the PRD-prose
    framing "lane preserved / cleanup not called" describes the COLD-worktree
    no-plan branch (harness.py ~2899: ``_preserved_worktrees.add`` + no
    cleanup). A WARM LANE with no plan takes a DIFFERENT landed branch
    (harness.py ~2877-2897): it RELEASES the lane back to the pool
    (``cleanup_worktree`` IS called — a release, not a destroy) and never
    touches ``_preserved_worktrees``. Crucially, session adoption is keyed by
    the REAL task_id (the v2 sidecar's own ``task_id``), NOT the lane dir name,
    so the resume survives the lane going back to the pool — the adoption and
    the lane's pool membership are independent. ω asserts this landed seam
    behavior (GREEN-on-write against merged β), not the RED-doomed cold-path
    prose.
    """
    task_id, session_id = '49', 'uuid-b3-architect'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='architect', with_plan=False,
    )
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): architect session adopted; NO plan; lane released ──
    assert task_id in harness._recovered_sessions
    assert harness._recovered_sessions[task_id]['role'] == 'architect'
    assert harness._recovered_sessions[task_id]['session_id'] == session_id
    assert task_id in harness._recovered_session_config_dirs
    assert task_id not in harness._recovered_plans  # mid-architect: no plan yet
    # Landed warm-lane no-plan disposition: released to the pool, NOT preserved.
    assert task_id not in harness._preserved_worktrees
    harness.git_ops.cleanup_worktree.assert_called_once()  # type: ignore[attr-defined]

    adopted = harness._recovered_sessions[task_id]

    # ── INJECT side (γ): same session resumed; architect NOT skipped ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is adopted
    assert cap.resume_session_id['session_id'] == session_id
    assert cap.initial_plan is None  # no plan → architect re-runs, not skipped
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


# ── B4: foreign task acquires the lane first → corroboration fails ───────────
@pytest.mark.asyncio
async def test_b4_foreign_acquire_falls_back_no_transcript(harness: Harness):
    """B4 — a foreign task reseeds the lane between crash and re-dispatch,
    destroying A's transcript: the session is STILL adopted at boot (plan +
    sidecar survive) but the dispatch-time transcript re-glob finds nothing, so
    the γ guard corroborates-and-rejects → fresh dispatch WITH the recovered
    plan + one ``session_resume_fallback`` carrying ``reason='no_transcript'``.

    Two-way: adoption genuinely happened (the recovered plan flows through as
    ``initial_plan``) AND the guard independently rejected the resume — proving
    β's output reached γ and γ's corroboration is load-bearing, not a rubber
    stamp. The wiped transcript is modelled with ``with_transcript=False`` so
    ``_adopt_recovered_session`` stashes no config-dir.
    """
    task_id, session_id = '44', 'uuid-b4-noxscript'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', with_transcript=False,
    )
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): session + plan recovered; NO config-dir corroboration ──
    recovered_plan, stashed = _adopt_side(harness, task_id)
    assert stashed is None

    # ── INJECT side (γ): corroboration fails → fallback, plan kept ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is recovered_plan
    assert len(cap.emits) == 1
    et, kwargs = cap.emits[0]
    assert et == EventType.session_resume_fallback
    assert kwargs['data']['reasons'] == ['no_transcript']


# ── B4': the lane was reseeded → EXPECTED fallback, no escalation ────────────
@pytest.mark.asyncio
async def test_b4b_reseeded_lane_is_expected_fallback_no_escalation(harness: Harness):
    """B4' — the reseeded-lane case is an EXPECTED fallback, not an escalation
    (task 3256).

    Unlike B4 (where the transcript never existed, so boot recovery stashed no
    config dir at all), here the transcript DOES corroborate at boot — the
    config dir is genuinely stashed — and the whole ``<lane>/.task/`` tree is
    then wiped between adoption and re-dispatch, exactly as warm-lane acquire's
    always-reseed-from-base invariant does (``git clean -xfd`` on RECYCLE,
    ``rmtree(lane/'.task')`` on RESET_IN_PLACE_REATTACH).

    Two-way: β genuinely stashed the config dir AND γ independently reclassified
    the vanished store as ``reason='reseeded'`` — emitting the measurement event
    but filing NO L1, even with ``fallback_storm_threshold=1`` where any genuine
    fallback would fire immediately. The recovered plan still flows through as
    ``initial_plan`` (I3 — the wipe costs the resume, never the plan).
    """
    task_id, session_id = '444', 'uuid-b4b-reseeded'
    lane = _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', with_transcript=True,
    )
    harness.config.session_resume = SessionResumeConfig(fallback_storm_threshold=1)
    _arm_storm_queue(harness)

    # No archive: since δ 'reseeded' is the no-archive arm — see B5's control note.
    harness.config.transcript_archive = TranscriptArchiveConfig(enabled=False)
    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): the transcript corroborated, so a config dir IS stashed ──
    recovered_plan, stashed = _adopt_side(harness, task_id)
    assert stashed is not None

    # The next acquire re-seeds the lane from base, wiping .task/ wholesale —
    # the stashed config dir now points at a path that no longer exists.
    shutil.rmtree(lane / '.task')
    assert not Path(stashed).exists()

    # ── INJECT side (γ): expected fallback — event yes, escalation no ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is recovered_plan
    assert len(cap.emits) == 1
    et, kwargs = cap.emits[0]
    assert et == EventType.session_resume_fallback
    assert kwargs['data']['reasons'] == ['reseeded']
    assert _filed(harness) == []


# ── B4'': a FOREIGN config dir is the only candidate → accounted-for loss ────
@pytest.mark.asyncio
async def test_b4c_foreign_config_dir_is_signalled_not_silently_stashed(
    harness: Harness,
):
    """B4'' — the lane holds a config dir that is NOT this session's, and the
    loss is now ACCOUNTED FOR instead of silent (task 3620).

    The third member of the B4 family, and the one that used to be invisible.
    B4 has NO candidate (nothing stashed, quiet by design); B4' has the RIGHT
    candidate, later wiped (`reseeded`, quiet by design). Here exactly one
    candidate exists and it belongs to someone else —
    ``claude-config-<task_id>-unblock``, the real name produced by
    ``orchestrator/src/orchestrator/dry_run_unblock.py::dry_run_unblock``. That
    is the ``.worktrees/3464`` shape, reproduced as a fixture because the live
    dir has since been reaped (measured 2026-09-03).

    Before task 3620 the resolver globbed ``claude-config-*``, found exactly
    one, and stashed it — no ``> 1`` warning fired, the dispatch-time re-glob
    found nothing, and the session degraded to ``no_transcript`` with ZERO
    operator signal.

    The ``-unblock`` dir deliberately CONTAINS a real transcript for this very
    session id. That is what makes the gate non-vacuous: it proves the resolver
    refuses on the NAME, not merely because no transcript existed anywhere. A
    resolver that always returned "not found" would pass the assertions below
    without it.

    Two-way, across the real boot→dispatch seam: adoption genuinely happened
    (the session and plan are recovered and the plan flows through as
    ``initial_plan``), the boot side refused to stash and SAID SO — one
    structured event plus one L1 under its own sentinel — and the dispatch side
    independently degraded to ``no_transcript``. D7 is pinned end-to-end: the
    fallback-storm streak is untouched and nothing was filed under the storm
    sentinel, because the ambiguity is detected at BOOT while the streak is only
    touched at DISPATCH.
    """
    task_id, session_id = '3464', 'uuid-b4c-foreign-dir'
    lane = _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', with_transcript=False,
    )
    # A dir that HOLDS a real transcript for this session, under a name that is
    # not this session's — built via the real creator, so the refusal is proven
    # against a genuine non-owner rather than a hand-spelled string.
    unblock = TaskConfigDir(f'{task_id}-unblock', base_dir=lane / '.task')
    proj = unblock.path / 'projects' / 'some-slug'
    proj.mkdir(parents=True, exist_ok=True)
    (proj / f'{session_id}.jsonl').write_text('{"type": "summary"}\n')
    assert transcript_exists(unblock.path, session_id)
    expected_dir = lane / '.task' / f'{CONFIG_DIR_PREFIX}{task_id}'
    assert not expected_dir.exists()

    harness.config.session_resume = SessionResumeConfig()
    queue = harness._escalation_queue = _storm_queue()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): session adopted, but NOTHING stashed ──
    recovered_plan, stashed = _adopt_side(harness, task_id)
    assert stashed is None

    # ── The signal that used to be missing ──
    # Read off event_store directly: `_session_resume_emits` filters to the
    # three dispatch-guard members, so the ambiguity event never appears in
    # `cap.emits` and this module's existing `len(cap.emits) == 1` assertions
    # are unaffected.
    ambiguous = [
        call.kwargs for call in harness.event_store.emit.call_args_list  # type: ignore[attr-defined]
        if call.args and call.args[0] == EventType.session_config_dir_ambiguous
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0]['data']['expected'] == str(expected_dir)
    assert ambiguous[0]['data']['found'] == [str(unblock.path)]
    assert queue.submit.call_count == 1
    filed = queue.submit.call_args.args[0]
    assert filed.task_id == Harness._CONFIG_DIR_AMBIGUOUS_SENTINEL

    # ── INJECT side (γ): the degradation still happens, now accounted for ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is recovered_plan
    assert len(cap.emits) == 1
    et, kwargs = cap.emits[0]
    assert et == EventType.session_resume_fallback
    assert 'no_transcript' in kwargs['data']['reasons']

    # ── D7 end-to-end: the boot-time signal never feeds the dispatch streak ──
    assert harness._session_resume_fallback_streak == 0
    filed_under = [
        c.args[0].task_id for c in queue.submit.call_args_list
    ]
    assert Harness._SESSION_RESUME_STORM_SENTINEL not in filed_under


# ── B5: stale sidecar beyond the freshness window ────────────────────────────
@pytest.mark.asyncio
async def test_b5_stale_sidecar_falls_back(harness: Harness):
    """B5 — a sidecar whose ``started_at`` is older than the freshness window
    is adopted at boot but rejected at dispatch as ``stale`` → fresh dispatch
    WITH the recovered plan + one ``session_resume_fallback`` (reason
    ``stale``).

    The transcript is present here (so ``no_transcript`` is NOT the
    disqualifier), isolating STALENESS as the sole rejection cause: the γ guard
    checks freshness BEFORE transcript corroboration, so an old-but-corroborated
    session still degrades to a fresh dispatch rather than resuming a
    long-dead agent.
    """
    task_id, session_id = '45', 'uuid-b5-stale'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', fresh=False,
    )
    harness.config.session_resume = SessionResumeConfig()

    # The NO-ARCHIVE control (test_delta_b8 names this row as exactly that).
    # Since δ (task 3730) 'stale' is the old-AND-unreachable arm, and with the
    # production dir name (task 3620) the boot sweep would otherwise archive
    # this live transcript under the task key and redeem the session.
    harness.config.transcript_archive = TranscriptArchiveConfig(enabled=False)

    rec = await _recover(harness, task_id)

    # ── ADOPT side (β): session + plan + config-dir all recovered ──
    assert rec.session is not None
    assert rec.plan is not None
    assert rec.config_dir is not None

    # ── INJECT side (γ): stale → fallback, plan kept, no --resume ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is rec.plan
    assert len(cap.emits) == 1
    et, kwargs = cap.emits[0]
    assert et == EventType.session_resume_fallback
    assert kwargs['data']['reasons'] == ['stale']


# ── δ (task 3730): the durable archive is a source of REACHABILITY ───────────
# The three rows below are the δ boundary set — this task's own B8/B9 plus the
# production-shape headline — driven through the SAME composed
# recover→dispatch chain as B1–B11 above. They are NOT this file's pre-existing
# B8/B9 (2775's matrix: "stale dispatches emit but file no L1" and "cold
# worktree adopts"), which are unrelated and unchanged; the names below carry a
# `delta_` prefix so the two numbering schemes cannot be confused.
@pytest.mark.asyncio
async def test_delta_archive_backed_crash_shape_adopts_and_injects(harness: Harness):
    """δ HEADLINE — the shape production ACTUALLY reaches on crash recovery,
    which this file's pre-δ fixture was structurally incapable of producing.

    Config dir DELETED (no ``_make_transcript`` call at all, so
    ``_adopt_recovered_session``'s ``(entry/'.task').glob('claude-config-*')``
    finds nothing and the guard is handed ``config_dir=None``), sidecar
    PRESERVED, durable archive PRESENT. That combination now reaches ELIGIBLE
    and injects the resume.

    WHY THIS IS THE CASE THAT MATTERS. ``TaskWorkflow.run`` runs the
    ``cleanup_config_dir`` teardown entry registered by
    ``TaskWorkflow._on_terminal_cleanups`` on EVERY terminal exit, while
    ``session_preserved`` keeps the sidecar, so on every crash-recovery path
    the live config dir is
    gone and only the sidecar survives. The eligible-path rows above
    (``test_b1_warm_lane_adopts_then_injects_same_session`` and friends) all
    seed a ``claude-config-<sid>/`` tree via ``_make_transcript`` — a shape
    production deletes — so the gate's green eligible path was green against a
    state the fleet never presents. That is why ~91% of post-3578 fallbacks
    (92 of 101, measured 2026-09-04) carried a recoverable archive: the
    predicate had no way to consult it.

    Two-way, like B1: β genuinely adopted the session with NO config dir
    stashed, and γ independently accepted it on the strength of the archive
    alone — so the archive is demonstrably what changed the answer, and the
    recovered plan still flows through as ``initial_plan``.
    """
    task_id, session_id = '3730a', 'uuid-delta-crash-shape'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', with_transcript=False,
    )
    harness.config.session_resume = SessionResumeConfig()
    harness.config.transcript_archive = TranscriptArchiveConfig()
    _seed_archived_transcript(harness.config.project_root, task_id, session_id)

    rec = await _recover(harness, task_id)

    # ── ADOPT side (β): session + plan recovered, NO config dir stashed ──
    assert rec.session is not None
    assert rec.plan is not None
    assert rec.config_dir is None  # the crash shape this row exists to pin

    # ── INJECT side (γ+δ): the archive corroborates → resume injected ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is rec.session
    assert cap.resume_session_id['session_id'] == session_id
    assert cap.initial_plan is rec.plan
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


@pytest.mark.asyncio
async def test_delta_b8_aged_past_freshness_with_archive_still_resumes(
    harness: Harness,
):
    """δ B8 — the SAME shape as B5 (aged past ``freshness_window_secs``) but
    with a durable archive: eligible, where B5 falls back as 'stale'.

    Reachability outranks freshness (D2): an archived transcript does not decay
    with wall-clock, so "how old is it" is the wrong question about a session
    that is still reachable. B5 above is the control — byte-identical setup
    minus the archive — so the pair shows the archive is the only variable.
    """
    task_id, session_id = '3730b', 'uuid-delta-aged-ok'
    cfg = SessionResumeConfig()
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer',
        fresh=False,  # 2× the freshness window, exactly as B5
        with_transcript=False,
    )
    harness.config.session_resume = cfg
    harness.config.transcript_archive = TranscriptArchiveConfig()
    _seed_archived_transcript(harness.config.project_root, task_id, session_id)
    assert 2 * cfg.freshness_window_secs < cfg.absolute_resume_age_secs, (
        'this row must sit BETWEEN the two thresholds, or it is measuring the '
        'backstop rather than the freshness demotion'
    )

    rec = await _recover(harness, task_id)

    cap = await _dispatch_capture(harness, task_id)

    assert cap.resume_session_id is rec.session
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


@pytest.mark.asyncio
async def test_delta_b9_aged_past_absolute_bound_falls_back_aged_out(
    harness: Harness,
):
    """δ B9 — past ``absolute_resume_age_secs`` the archive stops helping: the
    dispatch falls back with 'aged_out', and the recovered plan is still kept.

    Reachability outranks FRESHNESS, not the BACKSTOP (D3). Without this row
    the one above would read as "an archive exempts a session from age
    entirely", and a sidecar surviving an arbitrarily long outage would resume
    into a world that had moved on.

    The age is taken off the CONFIG FIELD, never a literal, so a re-derived
    bound (``orchestrator/resume_age_bound.py`` re-derives it against runs.db
    on every verify) re-tunes this row with it.
    """
    task_id, session_id = '3730c', 'uuid-delta-aged-out'
    cfg = SessionResumeConfig()
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer',
        age_secs=2 * cfg.absolute_resume_age_secs,
        with_transcript=False,
    )
    harness.config.session_resume = cfg
    harness.config.transcript_archive = TranscriptArchiveConfig()
    _seed_archived_transcript(harness.config.project_root, task_id, session_id)

    rec = await _recover(harness, task_id)

    cap = await _dispatch_capture(harness, task_id)

    assert cap.resume_session_id is None
    assert cap.initial_plan is rec.plan  # I3: the age costs the resume, not the plan
    assert len(cap.emits) == 1
    et, kwargs = cap.emits[0]
    assert et == EventType.session_resume_fallback
    # 'stale' is suppressed by the archive and corroboration is satisfied by
    # it, so the backstop is the ONLY reason left — which is the whole point of
    # giving it its own token rather than reusing 'stale'.
    assert kwargs['data']['reasons'] == ['aged_out']
    assert kwargs['data']['archive_available'] is True


# ── B6: kill switch (session_resume.enabled = false) ─────────────────────────
@pytest.mark.asyncio
async def test_b6_kill_switch_fresh_dispatch_no_event(harness: Harness):
    """B6 — with the kill switch off, an otherwise-eligible session is STILL
    adopted at boot but degrades SILENTLY at dispatch: ``resume_session_id`` is
    None, the recovered plan is kept, and NO session_resume* event of any kind
    is emitted.

    ω asserts the LANDED inject-time-only semantics (ω design_decision #3):
    ``_adopt_recovered_session`` has no ``enabled`` gate, so recovery populates
    ``_recovered_sessions`` regardless; only ``_session_resume_reasons``
    returns ``frozenset({'disabled'})`` and ``_run_slot`` degrades without an
    event or a storm-streak bump. This deliberately does NOT assert the PRD §8
    prose "no adoption at boot" — that would be a RED-doomed false premise
    against merged γ.
    """
    task_id, session_id = '46', 'uuid-b6-killswitch'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig(enabled=False)

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): the kill switch does NOT gate boot-time adoption ──
    assert task_id in harness._recovered_sessions
    assert task_id in harness._recovered_plans
    recovered_plan = harness._recovered_plans[task_id]

    # ── INJECT side (γ): disabled → silent fresh dispatch, plan kept, NO event ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is recovered_plan
    assert cap.emits == []
    assert _session_resume_emits(harness) == []


# ── B7: resume cap (resume_count == max_resumes_per_task) ────────────────────
@pytest.mark.asyncio
async def test_b7_resume_cap_emits_capped(harness: Harness):
    """B7 — a session that has already been resumed ``max_resumes_per_task``
    times is adopted at boot but throttled at dispatch: ``resume_session_id``
    is None, the recovered plan is kept, and exactly one
    ``session_resume_capped`` event (a DISTINCT by-design-throttling signal,
    not a corroboration ``fallback``) is emitted.

    The sidecar is fresh with a present transcript so freshness and
    corroboration both PASS — the per-task cap is the sole disqualifier,
    isolating the ``capped`` arm (which, unlike ``stale``/``no_transcript``,
    does NOT feed the fallback-storm streak).
    """
    task_id, session_id = '47', 'uuid-b7-capped'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', resume_count=3,
    )
    harness.config.session_resume = SessionResumeConfig(max_resumes_per_task=3)

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): session (resume_count=3) + plan recovered ──
    assert task_id in harness._recovered_sessions
    assert harness._recovered_sessions[task_id]['resume_count'] == 3
    assert task_id in harness._recovered_plans
    recovered_plan = harness._recovered_plans[task_id]

    # ── INJECT side (γ): capped → throttled, plan kept, capped event ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is None
    assert cap.initial_plan is recovered_plan
    assert [et for et, _ in cap.emits] == [EventType.session_resume_capped]


# ── B8: stale dispatches are by-design — telemetry yes, escalation no ────────
@pytest.mark.asyncio
async def test_b8_stale_dispatches_emit_but_file_no_l1(harness: Harness):
    """B8 — ``fallback_storm_threshold`` CONSECUTIVE stale dispatches in one
    boot now file ZERO level-1 escalations while still emitting one
    ``session_resume_fallback`` each (task 3728 D4).

    This assertion is INVERTED from the one this row landed with, and the
    inversion is the task's user-observable signal. A sidecar older than
    freshness_window_secs is an EXPECTED outcome of the 8h restart cadence, so
    a run of them was never evidence of systematic breakage — yet it filed an
    L1 whose detail told the operator to check host clock skew (NTP) first.
    Every by-design outcome is now excluded from the streak by construction,
    so the escape can only fire on a reason outside that vocabulary; PRD leaf
    ε (task 3733) installs the first such feeder.

    Noise suppression of the ESCALATION, never of the telemetry: all three
    dispatches still emit, so the stale rate stays measurable in runs.db.

    The FIRST stale dispatch flows through REAL ``_recover_crashed_tasks`` (so
    this stays a composition, not a hand-populated unit test); the remaining
    two seed the recovered dicts directly — the streak is a harness-level
    counter, so it accumulates identically either way. Reuses ``_storm_queue``.
    """
    harness.config.session_resume = SessionResumeConfig(fallback_storm_threshold=3)
    _arm_storm_queue(harness)

    # No archive: since δ 'stale' is the no-archive arm — see B5's control note.
    harness.config.transcript_archive = TranscriptArchiveConfig(enabled=False)
    # 1st stale dispatch — REAL recovery → adopt → stale fallback.
    _setup_warm_lane_session(harness, 'st0', 'uuid-st0', fresh=False)
    await harness._recover_crashed_tasks()
    assert 'st0' in harness._recovered_sessions  # β genuinely adopted it
    cap0 = await _dispatch_capture(harness, 'st0')
    assert cap0.resume_session_id is None
    # The transcript corroborates, so staleness is the SOLE reason here.
    # NOTE ``_DispatchCapture.emits`` is CUMULATIVE across dispatches (it reads
    # the harness's whole emit log), so each dispatch is checked at [-1] and by
    # the growing length rather than by a whole-list equality.
    assert len(cap0.emits) == 1
    et, kwargs = cap0.emits[-1]
    assert et == EventType.session_resume_fallback
    assert kwargs['data']['reasons'] == ['stale']

    # 2nd + 3rd stale dispatches — leaner hand-populated recovered state. No
    # config dir is stashed for these, so they are additionally uncorroborated
    # — which the composite reasons now REPORT rather than hiding behind the
    # first match, and both reasons are by-design.
    for i in (1, 2):
        tid = f'st{i}'
        harness._recovered_sessions[tid] = _sidecar(
            f'uuid-{tid}', 'implementer', task_id=tid, fresh=False,
            sidecar_version=2, resume_count=0,
        )
        harness._recovered_plans[tid] = _make_plan(3, 5, tid)
        cap = await _dispatch_capture(harness, tid)
        assert cap.resume_session_id is None
        assert len(cap.emits) == i + 1
        et, kwargs = cap.emits[-1]
        assert et == EventType.session_resume_fallback
        assert kwargs['data']['reasons'] == ['no_transcript', 'stale']

    # Three fallbacks, a streak that never moved, and NO escalation.
    assert len(_session_resume_emits(harness)) == 3
    assert _streak(harness) == 0
    assert _filed(harness) == []


# ── B9: cold worktree, plan present — β widens the cold path too ─────────────
@pytest.mark.asyncio
async def test_b9_cold_worktree_plan_present_adopts_and_injects(harness: Harness):
    """B9 — a COLD worktree (``<base>/<task_id>``, NOT a pool lane) with a plan
    + v2 sidecar + transcript is adopted-and-injected exactly like the warm
    lane: β widened both paths, so the cold worktree also resumes.

    The dir is named after the real task_id (cold path: ``recovery_id ==
    entry.name``) and no pool is attached, so ``is_lane`` is False and recovery
    takes the heuristic cold branch — yet the two-way outcome is identical to
    B1: session adopted, plan recovered, and at dispatch ``resume_session_id``
    is the same session with the recovered plan and one ``session_resume``
    event.
    """
    task_id, session_id = '48', 'uuid-b9-cold'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', lane=False,
    )
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    # ── ADOPT side (β): cold worktree adopted + plan recovered ──
    assert task_id in harness._recovered_sessions
    assert harness._recovered_sessions[task_id]['session_id'] == session_id
    assert task_id in harness._recovered_plans
    adopted = harness._recovered_sessions[task_id]
    recovered_plan = harness._recovered_plans[task_id]

    # ── INJECT side (γ): same session + plan + one resume event ──
    cap = await _dispatch_capture(harness, task_id)
    assert cap.resume_session_id is adopted
    assert cap.resume_session_id['session_id'] == session_id
    assert cap.initial_plan is recovered_plan
    assert [et for et, _ in cap.emits] == [EventType.session_resume]


# ── B10: completion still clears → no adoption on next boot ──────────────────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b10_completion_clears_sidecar_no_adoption_next_boot(
    harness: Harness, tmp_path: Path, caplog,
):
    """B10 — a COMPLETED invocation clears its sidecar (α), so the next boot
    finds a plan to recover but NO session to adopt: a clean finish never
    leaves a resumable session behind.

    Two-way (producer + consumer):
      PRODUCER (α): a REAL ``_invoke`` driven to COMPLETION (patched
        ``invoke_with_cap_retry`` returns success — no CancelledError) writes
        the sidecar in-flight, then its ``finally`` CLEARS it (``session_pre-
        served`` stays False) — so ``read_agent_session()`` is None afterwards.
      CONSUMER (β/γ): the post-completion on-disk state (``plan.json`` present,
        ``agent_session.json`` absent) is recovered as a plan-only task —
        ``_recovered_plans`` populated, ``_recovered_sessions`` NOT — and at
        dispatch degrades to a plain fresh dispatch WITH the recovered plan and
        NO session_resume* event of any kind (there is simply nothing to
        resume, distinct from an ineligible fallback).
    """
    # ── PRODUCER (α): a COMPLETING invoke clears the sidecar it wrote ──
    cap = await _drive_resumed_invoke(tmp_path, None, IMPLEMENTER, caplog)
    assert cap.sidecar_midflight is not None            # written in-flight
    assert cap.workflow.artifacts is not None
    assert cap.workflow.artifacts.read_agent_session() is None  # cleared on done

    # ── CONSUMER (β/γ): plan-but-no-sidecar → plan recovered, no session ──
    task_id, session_id = '50', 'uuid-b10-cleared'
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', with_sidecar=False,
    )
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    assert task_id in harness._recovered_plans
    assert task_id not in harness._recovered_sessions  # completion cleared it
    recovered_plan = harness._recovered_plans[task_id]

    cap2 = await _dispatch_capture(harness, task_id)
    assert cap2.resume_session_id is None
    assert cap2.initial_plan is recovered_plan
    assert cap2.emits == []
    assert _session_resume_emits(harness) == []


# ── B12: a cap-parked SIGTERM leaves nothing to resume (task 4802) ───────────
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b12_cap_parked_sigterm_leaves_no_sidecar_and_no_fallback_next_boot(
    harness: Harness, tmp_path: Path,
):
    """B12 — a FRESH invocation cancelled while parked in the usage gate never
    started a session, so it leaves no sidecar, and the next boot has nothing
    to adopt and nothing to report as a ``no_transcript`` fallback.

    Two-way over ONE lane: the producer's ``TaskArtifacts`` is the warm lane
    the harness then recovers, so the consumer boots over exactly what the
    producer left.
      PRODUCER: a REAL ``_invoke`` over the REAL ``invoke_with_cap_retry``,
        parked in the gate's slot entry and then cancelled (a SIGTERM
        shutdown). The lane starts with a prior invocation's sidecar and no
        transcript, the shape that boots into a ``no_transcript`` fallback.
      CONSUMER: the lane boots as plan-only: no adopted session, and no
        ``session_resume*`` event of any reason at dispatch.
    """
    task_id, prior_session_id = '51', 'uuid-b12-prior'
    lane = _setup_warm_lane_session(
        harness, task_id, prior_session_id, role='implementer',
        with_sidecar=False, with_transcript=False,
    )
    lane_artifacts = TaskArtifacts.for_task(lane, task_id)
    lane_artifacts.write_agent_session(
        prior_session_id, IMPLEMENTER.name, datetime.now(UTC).isoformat(), task_id=task_id,
    )

    # ── PRODUCER: parked in the cap wait, then SIGTERM ──
    require_code_default_config()
    repo = seed_repo(tmp_path / 'resume-repo-b12', LIB_FUNCTION_SEED)
    git_ops = GitOps(
        GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees',
        ),
        repo,
    )
    workflow, cwd = await _make_resumed_workflow(
        _config(repo), git_ops, _resume_assignment(task_id), None,
    )
    workflow.artifacts = lane_artifacts
    workflow.usage_gate, parked = parking_usage_gate()

    with patch('orchestrator.workflow.invoke_agent', new_callable=AsyncMock) as spawn:
        invocation = asyncio.create_task(_invoke(workflow, IMPLEMENTER, cwd))
        await wait_responsive(parked.wait(), label='fresh invoke parks in the usage gate')
        invocation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await invocation

    spawn.assert_not_awaited()

    # ── CONSUMER: the same lane boots with nothing adopted, no fallback ──
    harness.config.session_resume = SessionResumeConfig()

    rec = await _recover(harness, task_id)

    assert rec.plan is not None
    assert rec.session is None
    cap = await _dispatch_capture(harness, task_id)
    assert cap.emits == []
    assert _session_resume_emits(harness) == []


# ── B11: v1 sidecar compat — adopt via plan.json, rewrite v2 on next write ───
@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_b11_v1_sidecar_adopts_via_plan_and_rewrites_v2(
    harness: Harness, tmp_path: Path, caplog,
):
    """B11 — a PRE-DEPLOY v1 sidecar (no ``task_id`` / ``schema_version``) on a
    plan-bearing lane is still adopted (keyed via the lane metadata's task id), and the
    resumed invocation REWRITES it as v2 while preserving the prior session_id.

    Two-way (consumer + producer):
      CONSUMER (β): the v1 sidecar carries no ``task_id`` of its own, so β keys
        the adoption off the lane metadata's task id — the stored recovered dict is the
        RAW v1 payload (session_id preserved, still NO ``task_id`` key).
      PRODUCER (α): feeding that adopted v1 dict back in as ``resume_session_id``
        drives a REAL ``_invoke`` that resumes the SAME session_id (not a fresh
        uuid) and, on its next ``write_agent_session``, stamps the durable v2
        shape — ``schema_version == 2`` and ``task_id == str(task_id)`` — so a
        pre-deploy sidecar self-upgrades on first resume. The rewritten sidecar
        is captured MID-FLIGHT (α's ``finally`` clears it on completion).
    """
    task_id, session_id = '51', 'uuid-b11-v1compat'

    # ── CONSUMER (β): v1 sidecar adopted, keyed via the lane metadata's task id ──
    _setup_warm_lane_session(
        harness, task_id, session_id, role='implementer', sidecar_version=1,
    )
    harness.config.session_resume = SessionResumeConfig()

    await harness._recover_crashed_tasks()

    assert task_id in harness._recovered_sessions
    adopted_v1 = harness._recovered_sessions[task_id]
    assert adopted_v1['session_id'] == session_id
    assert 'task_id' not in adopted_v1        # v1 payload carries no task_id
    assert 'schema_version' not in adopted_v1  # …nor a version discriminator

    # ── PRODUCER (α): resume the v1 dict → next write is v2, id preserved ──
    # seed_transcript makes this row's previously-IMPLICIT premise explicit: it
    # asserts the v1→v2 REWRITE, which presupposes a resume was armed, which
    # (since task 3578) presupposes the transcript is corroborated in the config
    # dir _invoke is about to export.  The B1v rows own the absent case.
    cap = await _drive_resumed_invoke(
        tmp_path, adopted_v1, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True,
    )
    # Resumed against the PRIOR id (not a fresh uuid).
    assert cap.kwargs['resume_session_id'] == session_id
    assert f'resuming prior session {session_id}' in caplog.text
    # The next sidecar write self-upgrades v1 → v2, preserving the session id.
    rewritten = cap.sidecar_midflight
    assert rewritten is not None
    assert rewritten.schema_version == 2
    assert rewritten.task_id == str(task_id)
    assert rewritten.session_id == session_id


# ── ε (task 3733): eligible-but-FAILED feeds the storm streak ────────────────
# Deliberately NOT a B-number: B8/B9 are already double-booked between 2775's
# matrix and δ's rows (see the numbering-trap note above), so a third scheme
# keyed on the leaf letter cannot collide with either.
#
# The seam these rows pin is ``TaskWorkflow._invoke``'s ARM SITE — the single
# place BOTH resume producers converge (the harness crash-recovery arm and the
# in-workflow progress-timeout re-arm) and the only place the archive restore
# actually happens. The harness eligibility predicate runs a whole
# process-phase earlier and takes ``archive_available`` as a bool precisely so
# it acquires no filesystem dependency, so it cannot report that a restore
# failed.
#
# Measurement says the same thing from the other side. Measured 2026-09-16:
# all 10 live ``session_resume_failed`` rows (2026-08-24..09-15) are
# stage='cli', and not one of their session ids appears among the 8
# ``session_resume`` rows the harness guard has ever emitted — whose nearest
# neighbours in time, 2026-08-20 and 2026-09-16, fall outside the failure span
# entirely. So the dense population is the in-workflow producer's, and a
# predicate-keyed feeder would have run at ~0.1/day.


class _RecordingSink:
    """Minimal ``ResumeOutcomeSink`` stand-in capturing what ``_invoke`` reports.

    Modelled on ``_RecordingEventStore`` above: the two methods are the whole
    surface, and a real ``Harness`` would drag its streak, config and
    escalation queue into rows that are about the REPORTING half of the seam.
    The composed end-to-end rows bind a real harness instead.
    """

    def __init__(self) -> None:
        self.failures: list = []
        self.successes: int = 0

    def note_resume_failed(self, report) -> None:
        self.failures.append(report)

    def note_resume_succeeded(self) -> None:
        self.successes += 1

    def only_failure(self):
        assert len(self.failures) == 1, (
            f'expected exactly one reported failure, saw {self.failures}'
        )
        return self.failures[0]


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_internal_restore_fault_is_reported_with_its_archive(
    harness: Harness, tmp_path: Path, caplog,
):
    """arm (a) of the task, end to end: a fault injected INSIDE the restore
    path is reported to the sink, naming the archive it was reading.

    ENOSPC at ``shutil.copyfile`` is the B1r idiom — past every early return in
    ``restore_archived_transcript``, so this is the fault class that is the
    majority of what really happens and that the caller cannot see unaided.

    The report must carry the archive ROOT and the archive PATH, because that
    is the whole operator-facing point: an L1 that says "a restore failed" and
    an L1 that says "the restore of /srv/…/<sid>.jsonl out of /srv/… failed
    with ENOSPC" are different escalations. The path is obtained through
    ``durable_archive_path`` — the sanctioned sole session-id-keyed locator
    (PRD §8 contract I-E) — not by globbing a second one.
    """
    task_id, session_id = '3733-a', 'uuid-eps-enospc'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)
    sink, store = _RecordingSink(), _RecordingEventStore()

    cap = await _drive_resumed_invoke(
        tmp_path, rec.session, IMPLEMENTER, caplog, task_id=task_id,
        seed_archive=True, event_store=store, resume_outcome_sink=sink,
        restore_fault=OSError(errno.ENOSPC, 'No space left on device'),
    )

    # Still a FRESH dispatch — instrumentation costs no dispatch.
    assert cap.kwargs['resume_session_id'] is None
    assert sink.successes == 0
    report = sink.only_failure()
    assert report.stage == 'pre_flight'
    assert report.restore == 'fault'
    assert report.task_id == task_id
    assert report.session_id == session_id
    assert report.role == IMPLEMENTER.name
    assert report.archive_root is not None
    assert report.archive_path is not None
    assert session_id in report.archive_path
    assert 'No space left on device' in (report.detail or '')
    # The sink and the runs.db row are built from the SAME payload, so the
    # census an operator queries and the escalation they are paged by cannot
    # disagree.
    failed = store.of_type(EventType.session_resume_failed)
    assert len(failed) == 1
    assert failed[0]['data']['restore'] == report.restore
    assert failed[0]['data']['stage'] == report.stage


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_archive_root_fault_reports_no_path_and_never_raises(
    harness: Harness, tmp_path: Path, caplog,
):
    """A fault in the archive-root COMPOSITION leaves both lookups empty — and
    the best-effort path lookup must neither raise nor invent one.

    ``resolve_archive_root`` is not total (a ``None`` project_root, a
    non-PathLike root from malformed YAML), and when it raises, ``archive_root``
    is never bound at all. The report therefore carries ``None`` for both
    fields, which the L1 renders as "none located" — materially different from
    an archive that WAS located and held nothing, and the tell for a config
    regression rather than a disk fault.
    """
    task_id, session_id = '3733-b', 'uuid-eps-rootfault'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)
    sink = _RecordingSink()

    with patch(
        'orchestrator.workflow.resolve_archive_root',
        side_effect=TypeError("unsupported operand type(s) for /: 'NoneType' and 'str'"),
    ):
        cap = await _drive_resumed_invoke(
            tmp_path, rec.session, IMPLEMENTER, caplog, task_id=task_id,
            seed_archive=True, resume_outcome_sink=sink,
        )

    assert cap.kwargs['resume_session_id'] is None
    report = sink.only_failure()
    assert report.stage == 'pre_flight'
    assert report.restore == 'fault'
    assert report.archive_root is None
    assert report.archive_path is None
    assert 'unsupported operand type' in (report.detail or '')


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_a_genuine_archive_miss_is_reported_as_a_miss(
    harness: Harness, tmp_path: Path, caplog,
):
    """An archive that genuinely holds nothing reports ``'miss'``, which the
    harness carves OUT of the streak.

    This is the archive-COVERAGE signal, and task 3728's handoff note assigns
    it to a future RATE watch — "a step change in the rate, not a run of them".
    Putting it on the consecutive-run streak would answer a different question
    with the wrong instrument, so the classification has to arrive at the
    harness intact rather than being collapsed into "a restore failed".
    """
    task_id, session_id = '3733-c', 'uuid-eps-miss'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)
    sink = _RecordingSink()

    cap = await _drive_resumed_invoke(
        tmp_path, rec.session, IMPLEMENTER, caplog, task_id=task_id,
        resume_outcome_sink=sink,
    )

    assert cap.kwargs['resume_session_id'] is None
    report = sink.only_failure()
    assert report.stage == 'pre_flight'
    assert report.restore == 'miss'


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_cli_rejection_of_an_armed_resume_is_reported(
    harness: Harness, tmp_path: Path, caplog,
):
    """The CLI-stage half: we corroborated, armed ``--resume``, and the CLI
    rejected the session anyway.

    Genuine by construction — the restore ran a phase earlier and is not what
    failed here, so the report carries no restore outcome. It must name the
    session actually LOST, which ``session_id_val`` often is not: ``cli_invoke``
    regenerates the pre-allocated id on a fresh retry, so the carrier's first
    dropped id is the resume we adopted.
    """
    task_id, session_id = '3733-d', 'uuid-eps-cli'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)
    sink = _RecordingSink()

    cap = await _drive_resumed_invoke(
        tmp_path, rec.session, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True, resume_outcome_sink=sink,
        result_kwargs={
            'resume_fallbacks': 1,
            'resume_fallback_session_ids': (session_id,),
        },
    )

    assert cap.kwargs['resume_session_id'] == session_id
    assert sink.successes == 0
    report = sink.only_failure()
    assert report.stage == 'cli'
    assert report.restore is None
    assert report.session_id == session_id
    assert report.task_id == task_id
    assert report.role == IMPLEMENTER.name


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_a_surviving_resume_is_reported_as_a_success(
    harness: Harness, tmp_path: Path, caplog,
):
    """A resume that was adopted AND survived reports exactly one success and
    no failure — the reset half of the circuit breaker.

    Without this the streak would be a rolling burst count: the escape is meant
    to fire on a RUN of failures with nothing working in between, so one
    working resume is proof the systematic cause is not present.
    """
    task_id, session_id = '3733-e', 'uuid-eps-ok'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)
    sink = _RecordingSink()

    cap = await _drive_resumed_invoke(
        tmp_path, rec.session, IMPLEMENTER, caplog, task_id=task_id,
        seed_transcript=True, resume_outcome_sink=sink,
        result_kwargs={'resume_fallbacks': 0},
    )

    assert cap.kwargs['resume_session_id'] == session_id
    assert sink.failures == []
    assert sink.successes == 1


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_no_sink_leaves_the_dispatch_byte_identical(
    harness: Harness, tmp_path: Path, caplog,
):
    """With NO sink wired, ``_invoke`` does exactly what it did before ε.

    That is what keeps eval dispatch un-drifted (``evals/runner.py`` passes no
    sink and stays unedited) and what keeps every pre-existing row in this file
    — the two B1r fault injections among them — passing unchanged, since
    ``_drive_resumed_invoke`` wires no sink by default.

    Asserted as a DIFFERENCE, not as a restatement of today's values: the same
    fault is driven twice, once with a sink and once without, and the iwcr
    kwargs and the emitted events must match. A row that re-listed the expected
    kwargs would pass just as happily if both paths drifted together.
    """
    task_id, session_id = '3733-f', 'uuid-eps-nosink'
    _setup_warm_lane_session(harness, task_id, session_id, role='implementer')
    harness.config.session_resume = SessionResumeConfig()
    rec = await _recover(harness, task_id)

    def _stable(cap, repo: Path) -> dict:
        """The iwcr kwargs with the per-drive values neutralised.

        Each drive builds its OWN tmp repo and mints its OWN fresh session
        id, so a handful of values differ by construction: the two paths, the
        project id the config derives from the repo's basename, the
        config-dir handle, the prompt builder, the session-start callback and
        the reserve's work-class function (objects with no value equality) and
        everything derived from the session id, the spawn parent slug included.
        Neutralised rather than dropped, so every key stays in the comparison
        and a real drift in any of them still shows up.
        """
        out = dict(cap.kwargs)
        out['cwd'] = Path(out['cwd']).relative_to(repo)
        out['config_dir'] = Path(out['config_dir'].path).relative_to(repo)
        out['mcp_config'] = json.loads(
            json.dumps(out['mcp_config']).replace(str(repo), '<repo>')
        )
        spawn = dict(out['spawn_env'])
        spawn['CLAUDE_SPAWN_PROJECT'] = spawn['CLAUDE_SPAWN_PROJECT'].replace(
            project_id_for_root(repo), '<project>'
        )
        # The spawn parent id is <task_id>-<slug of the session id>; only the
        # slug is per-drive, so the task-id half stays in the comparison.
        parent = spawn['CLAUDE_SPAWN_PARENT_ID']
        spawn['CLAUDE_SPAWN_PARENT_ID'] = f'{parent.rsplit("-", 1)[0]}-<slug>'
        out['spawn_env'] = spawn
        out['session_id'] = '<sid>'
        out['rebuild_prompt'] = callable(out['rebuild_prompt'])
        out['on_session_start'] = callable(out['on_session_start'])
        out['work_class'] = dataclasses.replace(
            resolve_work_class(out['work_class']), project_id='<project>',
        )
        return out

    stable, emits = [], []
    for label, sink in (('with', _RecordingSink()), ('without', None)):
        store = _RecordingEventStore()
        cap = await _drive_resumed_invoke(
            tmp_path, dict(rec.session or {}), IMPLEMENTER, caplog,
            task_id=task_id, seed_archive=True, event_store=store,
            resume_outcome_sink=sink, slug=f'nosink-{label}',
            restore_fault=OSError(errno.ENOSPC, 'No space left on device'),
        )
        stable.append(_stable(cap, tmp_path / f'resume-repo-nosink-{label}'))
        emits.append(store.emits)

    assert stable[0] == stable[1]
    assert [et for et, _ in emits[0]] == [et for et, _ in emits[1]]
    # Every event's TYPE and order is compared above; the payloads are
    # compared for the resume population only, since the routing_decision row
    # riding alongside carries a wall-clock `decided_at` that differs per drive
    # by construction and has nothing to do with this seam.
    assert [
        kw['data'] for et, kw in emits[0] if et is EventType.session_resume_failed
    ] == [
        kw['data'] for et, kw in emits[1] if et is EventType.session_resume_failed
    ]


# ── ε composed: the harness→workflow seam, end to end ───────────────────────
# The rows above pin what the workflow REPORTS. These bind a REAL Harness as
# the sink and assert the user-observable signal the task is actually for: a
# run of genuine restore failures pages an operator exactly once, a boot of
# purely by-design outcomes never does however long it runs, and one working
# resume in the middle retires the run.


async def _recover_cold_sessions(
    harness: Harness, specs: list[tuple[str, str]], **setup,
) -> dict[str, dict]:
    """Lay down one cold worktree per (task_id, session_id) and recover them all.

    ``lane=False`` because each spec needs its OWN directory: the warm-lane
    shape always writes ``_lane-0`` (a pool slot, by design), so several lanes
    in one boot would collide. Recovery runs ONCE over the whole set, which is
    also the production shape — a boot recovers everything it finds.
    """
    for task_id, session_id in specs:
        _setup_warm_lane_session(
            harness, task_id, session_id, role='implementer', lane=False, **setup,
        )
    await harness._recover_crashed_tasks()
    return {tid: harness._recovered_sessions[tid] for tid, _ in specs}


async def _drive_failing_restore(
    harness: Harness, tmp_path: Path, caplog, task_id: str, session: dict,
):
    """One dispatch whose archive restore faults, reported to *harness*.

    The fault is an UNREADABLE archive — injected at ``shutil.copyfile`` inside
    ``restore_archived_transcript``, past every early return — which is the
    task's own stated arm (a) and the fault class that is the majority of what
    really happens.
    """
    return await _drive_resumed_invoke(
        tmp_path, session, IMPLEMENTER, caplog, task_id=task_id,
        seed_archive=True, resume_outcome_sink=harness,
        slug=f'eps-e2e-{task_id}',
        restore_fault=OSError(errno.EACCES, 'Permission denied'),
    )


def _assert_by_design_emit(
    emits: list[tuple], seen: int, expected, label: str,
) -> int:
    """Assert the guard emitted exactly what this by-design case must produce.

    ``_session_resume_emits`` reads the harness's whole emit history, so *seen*
    is how many were already there; only the tail is inspected. *expected* is
    ``None`` for the silent kill switch, the string ``'capped-event'`` for the
    throttle's own event type, or the sorted reason list carried on a
    ``session_resume_fallback``. A row that only checked "nothing escalated"
    would pass just as happily against a guard that never ran.
    """
    fresh = emits[seen:]
    if expected is None:
        assert fresh == [], f'{label}: the kill switch must stay silent'
    elif expected == 'capped-event':
        assert [et for et, _ in fresh] == [EventType.session_resume_capped], label
    else:
        assert [et for et, _ in fresh] == [EventType.session_resume_fallback], label
        assert fresh[0][1]['data']['reasons'] == expected, label
    return len(emits)


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_end_to_end_a_run_of_restore_faults_pages_once(
    harness: Harness, tmp_path: Path, caplog,
):
    """POSITIVE — at the SHIPPED defaults, a run of unreadable-archive faults
    files exactly ONE L1 that names the restores that failed.

    This is the task's user-observable signal, composed: REAL recovery adopts
    the sessions, the REAL ``_run_slot`` guard judges them eligible, the REAL
    ``_invoke`` arm site attempts and fails the restore, the REAL Harness
    classifies and counts, and the REAL filer escalates. No step of that chain
    is a stand-in except the CLI itself.

    THE GUARD IS PART OF THE CHAIN, not scenery. Production evaluates
    eligibility one process-phase BEFORE the restore, in the dispatch that then
    performs it, so a row that skips it is not the composition it claims to be:
    while the guard retired the storm run the moment it judged a session
    eligible, every failure below was preceded by its own reset and this could
    never reach the threshold — and this row passed anyway, because it dispatched
    nothing.

    The detail must name the failures. The escalation this replaces told the
    operator to run a SQL census and guess which reason drove the run, and
    before that to check NTP — for a population that provably did not
    contribute.
    """
    harness.config.session_resume = SessionResumeConfig()
    threshold = harness.config.session_resume.fallback_storm_threshold
    _arm_storm_queue(harness)

    specs = [(f'eps-{i}', f'uuid-eps-run-{i}') for i in range(threshold)]
    sessions = await _recover_cold_sessions(harness, specs)

    for task_id, _ in specs:
        # Eligible (a live transcript corroborates it), then the restore that
        # fails — production's order, in one interleaved run.
        capture = await _dispatch_capture(harness, task_id)
        assert capture.resume_session_id is sessions[task_id]
        await _drive_failing_restore(
            harness, tmp_path, caplog, task_id, sessions[task_id],
        )

    assert _streak(harness) == threshold
    assert len(_filed(harness)) == 1
    esc = _filed(harness)[-1]
    assert esc.level == 1
    for task_id, session_id in specs:
        assert task_id in esc.detail
        assert session_id in esc.detail
    assert 'Permission denied' in esc.detail
    assert not re.search(
        'clock skew|NTP', f'{esc.detail}\n{esc.suggested_action}', re.IGNORECASE,
    )


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_end_to_end_a_by_design_boot_never_pages(
    harness: Harness, tmp_path: Path, caplog,
):
    """NEGATIVE — a boot of purely BY-DESIGN outcomes files nothing, however
    many dispatches it runs.

    Both seams are exercised, because both have their own carve-out and either
    could leak. At the HARNESS guard: every reason
    ``_BY_DESIGN_SESSION_RESUME_REASONS`` carves out, ``aged_out`` (task 3730's
    addition) included — leaving it unclassified would page an operator for a
    batch of week-old sidecars after a long outage. At the ARM SITE: an archive
    that genuinely holds nothing ('miss', the coverage signal that belongs on a
    rate watch) and the restore kill switch ('disabled').

    ``fallback_storm_threshold=1`` makes the very first GENUINE outcome fire,
    so a zero submit count across the whole boot proves none of these feeds the
    streak at all — and the streak is asserted INSIDE the loop, so it can never
    transiently rise either.
    """
    base = SessionResumeConfig(fallback_storm_threshold=1)
    _arm_storm_queue(harness)
    # No archive, for BOTH loops: 'stale'/'reseeded' are δ's no-archive arms and
    # the arm site's 'miss' needs an archive that genuinely holds nothing — see
    # B5's control note.
    harness.config.transcript_archive = TranscriptArchiveConfig(enabled=False)

    # ── the HARNESS guard: one cold worktree per by-design reason ──
    day = 86400

    def _drop_transcripts(worktree: Path) -> None:
        """The config dir SURVIVES but holds no transcript for this session."""
        for jsonl in worktree.rglob('*.jsonl'):
            jsonl.unlink()

    def _wipe_config_dir(worktree: Path) -> None:
        """The stashed config dir is PROVABLY gone — a warm-lane reseed."""
        for cfg in (worktree / '.task').glob('claude-config-*'):
            shutil.rmtree(cfg)

    # (reason, session_resume config, setup kwargs, post-recovery mutation,
    #  the emit the guard must produce). The expected emits are NOT uniform,
    #  and that is the point: 'capped' has its own event type, 'disabled' is
    #  silent by design (B6), and 'aged_out' co-occurs with 'stale' because the
    #  predicate ACCUMULATES rather than returning a first match (task 3728).
    guard_cases = [
        ('stale', base, {'age_secs': 2 * day}, None, ['stale']),
        ('no_transcript', base, {}, _drop_transcripts, ['no_transcript']),
        ('reseeded', base, {}, _wipe_config_dir, ['reseeded']),
        ('capped', base.model_copy(update={'max_resumes_per_task': 1}),
         {'resume_count': 1}, None, 'capped-event'),
        ('disabled', base.model_copy(update={'enabled': False}), {}, None, None),
        ('aged_out', base, {'age_secs': 6 * day}, None, ['aged_out', 'stale']),
    ]
    seen = 0
    for reason, config, setup, mutate, expected in guard_cases:
        harness.config.session_resume = config
        task_id, session_id = f'bd-{reason}', f'uuid-bd-{reason}'
        await _recover_cold_sessions(harness, [(task_id, session_id)], **setup)
        if mutate is not None:
            mutate(harness.git_ops.worktree_base / task_id)
        cap = await _dispatch_capture(harness, task_id)
        # NON-VACUOUS: the guard has to have actually rejected this session for
        # the reason claimed. Without these the row would pass just as happily
        # if recovery had adopted nothing at all and the guard never ran.
        assert cap.resume_session_id is None, reason
        seen = _assert_by_design_emit(cap.emits, seen, expected, reason)
        assert _streak(harness) == 0, reason
        assert _filed(harness) == [], reason

    # ── the ARM SITE: 'miss' (no archive seeded) and 'disabled' (kill switch) ──
    arm_cases = [
        ('miss', {}),
        ('disabled', {'session_resume': SessionResumeConfig(
            restore_from_archive=False,
        )}),
    ]
    for outcome, overrides in arm_cases:
        task_id, session_id = f'arm-{outcome}', f'uuid-arm-{outcome}'
        sessions = await _recover_cold_sessions(harness, [(task_id, session_id)])
        store = _RecordingEventStore()
        await _drive_resumed_invoke(
            tmp_path, sessions[task_id], IMPLEMENTER, caplog, task_id=task_id,
            resume_outcome_sink=harness, slug=f'eps-bd-{outcome}',
            config_overrides=overrides, event_store=store,
        )
        # NON-VACUOUS again: the arm site has to have PRODUCED this outcome,
        # not merely failed to report anything.
        failed = store.of_type(EventType.session_resume_failed)
        assert [row['data']['restore'] for row in failed] == [outcome]
        assert _streak(harness) == 0, outcome
        assert _filed(harness) == [], outcome


@pytest.mark.usefixtures("code_default_config")
@pytest.mark.asyncio
async def test_epsilon_end_to_end_a_surviving_resume_retires_the_run(
    harness: Harness, tmp_path: Path, caplog,
):
    """RESET — one working resume in the middle of a run keeps the streak below
    the threshold, so nothing is filed.

    This is what makes the escape a CIRCUIT BREAKER rather than a rolling burst
    count: it fires on a run of failures with nothing working in between, so a
    resume that survives is proof the systematic cause is not present. Without
    it, a fleet with a steady low failure rate would eventually page an
    operator for no systematic reason at all.
    """
    harness.config.session_resume = SessionResumeConfig()
    threshold = harness.config.session_resume.fallback_storm_threshold
    _arm_storm_queue(harness)

    fails = [(f'rst-f{i}', f'uuid-rst-f{i}') for i in range(2 * (threshold - 1))]
    ok = [('rst-ok', 'uuid-rst-ok')]
    sessions = await _recover_cold_sessions(harness, fails + ok)

    half = threshold - 1
    for task_id, _ in fails[:half]:
        await _drive_failing_restore(
            harness, tmp_path, caplog, task_id, sessions[task_id],
        )
    assert _streak(harness) == half

    # A resume that is corroborated and survives: zero resume_fallbacks.
    await _drive_resumed_invoke(
        tmp_path, sessions['rst-ok'], IMPLEMENTER, caplog, task_id='rst-ok',
        seed_transcript=True, resume_outcome_sink=harness, slug='eps-rst-ok',
        result_kwargs={'resume_fallbacks': 0},
    )
    assert _streak(harness) == 0

    for task_id, _ in fails[half:]:
        await _drive_failing_restore(
            harness, tmp_path, caplog, task_id, sessions[task_id],
        )

    assert _streak(harness) == half
    assert _filed(harness) == []
