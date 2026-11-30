"""Tests for the deferred main-health probe's guard/dedup semantics (task 2564).

``spawn_main_health_probe`` (added task 2564 step-4) unconditionally spawns
a detached background task whenever handles are supplied — the three cheap
guards (config flag / timed_out / skip-category) and the in-flight dedup
that ``classify_main_health_red`` already enforces for the SYNCHRONOUS path
are not yet mirrored inside ``spawn_main_health_probe`` for the DEFERRED
path (added task 2564 step-6). This file pins the RED bar for that gap
(step-5), plus a regression check that
``main_health_probe_handles=None`` (every existing caller) still spawns
nothing through the full ``run_post_merge_verify`` chokepoint.

Reuses test_merge_queue_main_health.py's fixtures/config-builders
(_make_config/_make_git_ops/_make_req, COMPILE_ERROR_RESULT) per that
module's established cross-test-file reuse convention (see
test_merge_queue_dry_run_unblock.py, which does the same).
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _merge_lane_fakes import FakeVerifier, VerifyScript
from escalation.pins import classify_pins
from escalation.queue import EscalationQueue
from shared.task_metadata import RetryLedger
from test_merge_queue_main_health import (
    COMPILE_ERROR_RESULT,
    MAIN_SHA,
    _make_config,
    _make_git_ops,
    _make_req,
)

from orchestrator import flake_recorder
from orchestrator.event_store import EventStore
from orchestrator.flake_ledger import (
    FlakeCallSite,
    FlakeSuppression,
    FlakeVerdict,
    ledger_db_path,
    read_occurrences,
)
from orchestrator.main_health_actions import MainHealthNextAction
from orchestrator.main_probe_turns import MainProbeTurns
from orchestrator.merge_lane.main_health_probe import (
    MAIN_HEALTH_RED_REASON_PREFIX,
    MainHealthProbeHandles,
    _build_main_health_outcome,
    _main_health_fingerprint,
    _run_deferred_main_health_probe,
    classify_main_health_red,
    spawn_main_health_probe,
)
from orchestrator.merge_lane.post_merge_verify import run_post_merge_verify
from orchestrator.merge_lane.worker import (
    PRODUCTION_VERIFIER,
    OutcomeKind,
    RealMergeItem,
    SpeculativeMergeWorker,
    _emit_merge_attempt,
)
from orchestrator.verify import _PROBE_CACHE, VerifyResult
from orchestrator.verify_runner import HostLease


@pytest.fixture(autouse=True)
def reset_probe_cache():
    """Clear the process-wide _PROBE_CACHE between tests.

    Mirrors test_merge_queue_main_health.py's autouse fixture of the same
    name — a separate test module gets a separate pytest collection, so the
    cache must be reset here too for the later (real-probe-driving) steps
    added to this file.
    """
    _PROBE_CACHE.clear()
    yield
    _PROBE_CACHE.clear()


# A timed_out=True result whose category ('compile_error') is NOT itself a
# skip-category, so this isolates the timed_out guard from the category guard.
TIMED_OUT_RESULT = VerifyResult(
    passed=False,
    test_output='',
    lint_output='',
    type_output='',
    summary='verify timed out',
    category='compile_error',
    timed_out=True,
)

# A category in PREEXISTING_BREAK_SKIP_CATEGORIES with timed_out=False, so
# this isolates the category guard from the timed_out guard.
SKIP_CATEGORY_RESULT = VerifyResult(
    passed=False,
    test_output='',
    lint_output='',
    type_output='',
    summary='infra timeout category',
    category='infra_timeout',
    timed_out=False,
)

# A category NOT in AUTO_HEAL_MECHANICAL_CATEGORIES (is_auto_heal_eligible
# returns False) — isolates the non-mechanical auto-heal guard (step-19/20)
# from the mechanical-but-capped / mechanical-but-already-halted guards,
# which reuse COMPILE_ERROR_RESULT.
TEST_FAILURE_RESULT = VerifyResult(
    passed=False,
    test_output='FAILED test_foo',
    lint_output='',
    type_output='',
    summary='pytest failed',
    cause_hint='TestFoo.test_bar',
    category='test_failure',
)


# (live_claimant, live_claimant_id): nobody live, live with no resolvable id,
# and live with a composed id.
PIN_LIVENESS_STATES: tuple[tuple[bool, str | None], ...] = (
    (False, None),
    (True, None),
    (True, 'run-live/sess-live/pid=1'),
)


def _assert_pins_only_as_queue_handoff(
    escalation_queue: EscalationQueue, task_id: str,
) -> None:
    """A worker main-health record has no filing incarnation, so its pin must
    not depend on one. A level-0 filing would read dead_l0 with no live
    claimant (escalation.pins Link 4), which this rejects."""
    records = escalation_queue.get_by_task(task_id, status='pending')
    assert records, f'Expected open escalations for task {task_id!r}; got none'
    record_ids = tuple(r.id for r in records)
    levels = [r.level for r in records]
    for live_claimant, live_claimant_id in PIN_LIVENESS_STATES:
        report = classify_pins(
            task_id, records,
            live_claimant=live_claimant, live_claimant_id=live_claimant_id,
        )
        assert report.queue_handoff == record_ids and report.dead_l0 == (), (
            f'At live_claimant={live_claimant}, '
            f'live_claimant_id={live_claimant_id!r}, records at levels '
            f'{levels} must all be queue_handoff; got '
            f'queue_handoff={report.queue_handoff}, dead_l0={report.dead_l0}, '
            f'non_pinning={report.non_pinning}'
        )


# ---------------------------------------------------------------------------
# Step-5 (RED): spawn_main_health_probe guard parity with
# classify_main_health_red — none of the three cheap guards are mirrored
# inside spawn_main_health_probe yet, so each of these currently spawns a
# task (asserts fail) until step-6 adds the guards.
# ---------------------------------------------------------------------------


class TestSpawnGuards:
    """spawn_main_health_probe must apply the same three cheap guards
    classify_main_health_red applies before probing — none of them should
    ever result in a background task being registered."""

    @pytest.mark.parametrize('verify_result,escalate_preexisting,label', [
        (COMPILE_ERROR_RESULT, False, 'config_flag_off'),
        (TIMED_OUT_RESULT, True, 'timed_out'),
        (SKIP_CATEGORY_RESULT, True, 'skip_category'),
    ])
    def test_guard_skips_spawn(
        self,
        tmp_path: Path,
        verify_result: VerifyResult,
        escalate_preexisting: bool,
        label: str,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=escalate_preexisting)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('42', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        async def _run() -> set[asyncio.Task]:
            handles = MainHealthProbeHandles(background_tasks=set())
            # No intervening await between the spawn call and the snapshot
            # below — a newly created task cannot have started (let alone
            # finished) running yet, so this snapshot is authoritative for
            # "was a task registered", independent of the stub probe's
            # runtime.
            spawn_main_health_probe(handles, git_ops, req, verify_result)
            snapshot = set(handles.background_tasks)
            for t in snapshot:
                t.cancel()
            return snapshot

        spawned = asyncio.run(_run())
        assert spawned == set(), (
            f'[{label}] Expected no main-health probe task to be spawned; '
            f'got {spawned}'
        )


# ---------------------------------------------------------------------------
# Step-5 (RED): in-flight dedup — a second spawn for the same task_id while
# the first is not-done must not add a duplicate.
# ---------------------------------------------------------------------------


class TestSpawnDedup:
    def test_second_spawn_while_first_not_done_is_deduped(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('42', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        async def _run() -> set[asyncio.Task]:
            handles = MainHealthProbeHandles(background_tasks=set())
            spawn_main_health_probe(handles, git_ops, req, COMPILE_ERROR_RESULT)
            # No await yet, so the first spawned task is registered but
            # definitely not-done — exactly the in-flight state the dedup
            # guard must detect before adding a second task for the same
            # task_id.
            spawn_main_health_probe(handles, git_ops, req, COMPILE_ERROR_RESULT)
            snapshot = set(handles.background_tasks)
            for t in snapshot:
                t.cancel()
            return snapshot

        spawned = asyncio.run(_run())
        assert len(spawned) == 1, (
            f'Expected exactly one in-flight main-health-probe task '
            f'(duplicate spawn while not-done must be deduped); got {spawned}'
        )


# ---------------------------------------------------------------------------
# Task 2565 step-7 (RED): run_post_merge_verify must derive origin_is_local
# from the `runner` it receives and forward it into spawn_main_health_probe
# on the DEFERRED path — a REMOTE runner (is_local=False) means
# origin_is_local=False; runner=None (local) means origin_is_local=True.
# Fails today: the call site passes no origin_is_local kwarg.
# ---------------------------------------------------------------------------


class TestRunPostMergeVerifyDerivesOriginIsLocal:
    """run_post_merge_verify must derive origin_is_local from `runner` and
    forward it into spawn_main_health_probe on the DEFERRED path (task 2565)."""

    def test_remote_runner_derives_origin_is_local_false(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        merge_wt = tmp_path / 'merge-wt'
        merge_wt.mkdir()
        req = _make_req('42', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        # MagicMock(is_local=False) is a REMOTE runner double.  `.name` is
        # set post-construction (not via the `name=` constructor kwarg,
        # which Mock reserves for its own repr) so VerifyRunnerPool's
        # eligible_remote() quarantine-membership check works.
        remote_runner = MagicMock(is_local=False)
        remote_runner.name = 'laptop'
        remote_runner.run_merge_verify = AsyncMock(return_value=COMPILE_ERROR_RESULT)

        spy = MagicMock(return_value=False)

        async def _run() -> None:
            handles = MainHealthProbeHandles(background_tasks=set())
            with patch('orchestrator.merge_lane.verify_failure_outcome.spawn_main_health_probe', new=spy):
                await run_post_merge_verify(
                    git_ops, req, merge_wt,
                    timeouts={},
                    enospc_retries={},
                    max_timeouts=3,
                    max_enospc=1,
                    main_health_probe_handles=handles,
                    runner=remote_runner,
                    verifier=PRODUCTION_VERIFIER,
                )

        asyncio.run(_run())

        assert spy.call_count == 1
        kwargs = spy.call_args.kwargs
        assert kwargs.get('origin_is_local') is False, f'kwargs={kwargs}'

    def test_none_runner_derives_origin_is_local_true(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        merge_wt = tmp_path / 'merge-wt'
        merge_wt.mkdir()
        req = _make_req('42', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        spy = MagicMock(return_value=False)

        async def _run() -> None:
            handles = MainHealthProbeHandles(background_tasks=set())
            with patch(
                'orchestrator.merge_lane.verify_failure_outcome.spawn_main_health_probe', new=spy,
            ):
                await run_post_merge_verify(
                    git_ops, req, merge_wt,
                    timeouts={},
                    enospc_retries={},
                    max_timeouts=3,
                    max_enospc=1,
                    main_health_probe_handles=handles,
                    runner=None,
                    verifier=FakeVerifier(
                        default=VerifyScript(result=COMPILE_ERROR_RESULT),
                    ),
                )

        asyncio.run(_run())

        assert spy.call_count == 1
        kwargs = spy.call_args.kwargs
        assert kwargs.get('origin_is_local') is True, f'kwargs={kwargs}'


# ---------------------------------------------------------------------------
# Task 2565: the spawn -> probe HOP.  spawn_main_health_probe must forward
# its origin_is_local kwarg (and its `= True` default) into the coroutine it
# spawns.  Observed on the emitted signal rather than on a patched
# _run_deferred_main_health_probe, so the hop is closed without re-acquiring
# that lane-private patch leaf.
# ---------------------------------------------------------------------------


class TestSpawnForwardsOriginIsLocal:
    """The spawned probe records the origin the SPAWN was told about.

    TestRunPostMergeVerifyDerivesOriginIsLocal pins the kwarg ARRIVING at
    spawn_main_health_probe (it patches the spawn out entirely), and
    TestDeferredProbeOriginHostTelemetry pins what
    _run_deferred_main_health_probe does with one handed to it DIRECTLY.
    Neither crosses the spawn boundary, so without this class a regression that
    drops the kwarg from the _run_deferred_main_health_probe(...) call inside
    spawn_main_health_probe records origin_host='local' for every
    remote-origin post-merge failure with the suite green.
    """

    @staticmethod
    def _red_signals(tmp_path: Path, **spawn_kwargs: bool) -> list[dict]:
        """Drive the real spawn to completion; return its main_health_red data.

        The probe verdict is forced positive so the signal is emitted at all;
        origin_host is the field under test and the probe path never reads it.
        """
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('42', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        event_store = MagicMock(spec=EventStore)

        async def _run() -> None:
            handles = MainHealthProbeHandles(background_tasks=set())
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                spawned = spawn_main_health_probe(
                    handles, git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=EscalationQueue(tmp_path / 'escalations'),
                    event_store=event_store,
                    **spawn_kwargs,
                )
                assert spawned is True, 'no guard may skip this spawn'
                for task in set(handles.background_tasks):
                    await task

        asyncio.run(_run())
        return [
            call.kwargs['data']
            for call in event_store.emit.call_args_list
            if call.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]

    def test_explicit_remote_origin_reaches_the_signal(
        self, tmp_path: Path,
    ) -> None:
        red = self._red_signals(tmp_path, origin_is_local=False)
        assert len(red) == 1, f'Expected one main_health_red event; got {red}'
        assert red[0].get('origin_host') == 'remote', f'data={red[0]}'
        assert red[0].get('probe_host') == 'local', f'data={red[0]}'

    def test_omitted_origin_takes_the_local_default(
        self, tmp_path: Path,
    ) -> None:
        red = self._red_signals(tmp_path)
        assert len(red) == 1, f'Expected one main_health_red event; got {red}'
        assert red[0].get('origin_host') == 'local', f'data={red[0]}'


# ---------------------------------------------------------------------------
# Step-9 (RED): _run_deferred_main_health_probe happy path — files a dedup'd
# preexisting_main_break escalation and emits the main_health_red signal for
# a confirmed pre-existing break; a negative or raising probe files nothing.
# ---------------------------------------------------------------------------


class TestDeferredProbeHappyPath:
    def test_confirmed_break_files_escalation_and_emits_signal(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                )

        asyncio.run(_run())

        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected exactly one pending escalation; got {pending}'
        )
        esc = pending[0]
        assert esc.category == 'preexisting_main_break', (
            f'Expected category=preexisting_main_break; got {esc.category!r}'
        )
        expected_fp = _main_health_fingerprint(
            'compile_error', COMPILE_ERROR_RESULT.cause_hint, MAIN_SHA,
        )
        assert esc.dedupe_fingerprint == expected_fp, (
            f'Expected dedupe_fingerprint={expected_fp!r}; '
            f'got {esc.dedupe_fingerprint!r}'
        )
        assert esc.summary.startswith(MAIN_HEALTH_RED_REASON_PREFIX), (
            f'Expected summary derived from the main-red reason; '
            f'got {esc.summary!r}'
        )
        assert esc.detail.startswith(MAIN_HEALTH_RED_REASON_PREFIX), (
            f'Expected detail derived from the main-red reason; '
            f'got {esc.detail!r}'
        )
        _assert_pins_only_as_queue_handoff(escalation_queue, req.task_id)
        assert esc.level == 1, (
            f'A main-health escalation is for the auto-watcher, never a '
            f'steward: expected level 1; got {esc.level}'
        )
        assert esc.suggested_action == MainHealthNextAction.NO_FIX_OWNER, (
            f'The escalation-only fallback has no fix owner; got '
            f'{esc.suggested_action!r}'
        )

        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert len(main_health_calls) >= 1, (
            f'Expected at least one main_health_red event; '
            f'event_store.emit calls: {calls}'
        )

    def test_negative_probe_files_no_escalation(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(False, '')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())
        assert escalation_queue.get_pending() == [], (
            'A negative (non-preexisting) probe must file no escalation'
        )

    def test_raising_probe_files_no_escalation(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(side_effect=RuntimeError('boom')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())  # must not raise
        assert escalation_queue.get_pending() == [], (
            'A raising probe must file no escalation'
        )


# ---------------------------------------------------------------------------
# Step-11 (RED): stale-check — a probe verdict against a main SHA that has
# since moved (or whose re-resolution fails/empties) must file NO escalation
# (fail safe). Step-10 files unconditionally on any (True, probe_sha)
# verdict without re-resolving git_ops.get_main_sha() at all, so each of
# these currently fails until step-12 adds the re-resolve + equality check.
# ---------------------------------------------------------------------------

# Deliberately distinct from MAIN_SHA (test_merge_queue_main_health's
# default _make_git_ops().get_main_sha() return value) so a probe verdict
# carrying this sha simulates main having advanced since the probe ran.
STALE_PROBE_SHA = 'deadbeef00001111222233334444555566667777'


class TestDeferredProbeStaleCheck:
    def test_moved_main_files_no_escalation(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, STALE_PROBE_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())
        assert escalation_queue.get_pending() == [], (
            'A probe verdict against a main SHA that has since moved '
            '(git_ops.get_main_sha() != probe_sha) must file no escalation'
        )

    def test_get_main_sha_raising_files_no_escalation(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        git_ops.get_main_sha = AsyncMock(side_effect=RuntimeError('boom'))
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())  # must not raise
        assert escalation_queue.get_pending() == [], (
            'A raising get_main_sha() re-resolve must file no escalation '
            '(fail safe)'
        )

    def test_get_main_sha_empty_files_no_escalation(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        git_ops.get_main_sha = AsyncMock(return_value='')
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())
        assert escalation_queue.get_pending() == [], (
            'An empty get_main_sha() re-resolve must file no escalation '
            '(fail safe)'
        )


# ---------------------------------------------------------------------------
# Step-13 (RED): dedup-fold — a probe outcome whose fingerprint matches an
# ALREADY-PENDING preexisting_main_break escalation must fold into that
# parent (submit_or_dedupe's real attach_dedupe_child path) rather than
# create a second top-level parent. Pins that file_main_health_escalation
# routes through submit_or_dedupe (not a plain queue.submit).
# ---------------------------------------------------------------------------


class TestDeferredProbeDedupeFold:
    def test_matching_fingerprint_folds_into_existing_parent(
        self, tmp_path: Path,
    ) -> None:
        from escalation.models import Escalation

        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        # Pre-seed a pending parent whose fingerprint equals what THIS probe's
        # outcome will compute (same category/cause_hint/probe_sha) — as if a
        # sibling task's probe already surfaced this exact main-red signature.
        fp = _main_health_fingerprint(
            COMPILE_ERROR_RESULT.category or '', COMPILE_ERROR_RESULT.cause_hint, MAIN_SHA,
        )
        parent = Escalation(
            id=escalation_queue.make_id('other-task'),
            task_id='other-task',
            agent_role='orchestrator',
            severity='blocking',
            category='preexisting_main_break',
            summary='Pre-existing main-red (sibling probe)',
            dedupe_fingerprint=fp,
            level=1,
        )
        escalation_queue.submit(parent)

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue,
                )

        asyncio.run(_run())

        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected the new escalation to FOLD into the pre-seeded parent '
            f'(exactly one pending top-level escalation, not a second '
            f'parent); got {pending}'
        )
        assert pending[0].id == parent.id, (
            f'Expected the surviving pending escalation to be the pre-seeded '
            f'parent {parent.id!r}; got {pending[0].id!r}'
        )
        assert pending[0].dedupe_count == 1, (
            f'Expected the parent dedupe_count to increment for the folded '
            f'child; got {pending[0].dedupe_count}'
        )
        assert len(pending[0].dedupe_children) == 1, (
            f'Expected exactly one dedupe child attached to the parent; '
            f'got {pending[0].dedupe_children}'
        )


# ---------------------------------------------------------------------------
# Step-15 (RED): the worker's EXISTING _background_tasks shutdown drain
# already cancels a task named main-health-probe-<id> — no new drain code
# needed once the _run_inflight_verify call site is wired (step-16).  That
# call site's own threading of a live main_health_probe_handles, bound to
# self._background_tasks, is pinned below by
# TestRunInflightVerifyPassesAutoHealCallback.
# ---------------------------------------------------------------------------


class TestShutdownDrainsMainHealthProbeTask:
    """A task named main-health-probe-<id> registered in
    worker._background_tasks must be cancelled by the worker's existing
    shutdown drain (SpeculativeMergeWorker.stop()'s generic
    _background_tasks drain, added for the dry-run investigation, task η) —
    no new drain code needed once step-16 wires the probe's task set to
    worker._background_tasks.
    """

    def test_stop_cancels_pending_main_health_probe_task(
        self, tmp_path: Path,
    ) -> None:
        git_ops = _make_git_ops(tmp_path)
        worker = SpeculativeMergeWorker(git_ops, asyncio.Queue())

        async def _never_done() -> None:
            await asyncio.Event().wait()

        async def _run() -> asyncio.Task:
            background = worker._background_tasks
            task = asyncio.create_task(_never_done(), name='main-health-probe-42')
            background.add(task)
            task.add_done_callback(background.discard)
            await worker.stop()
            return task

        task = asyncio.run(_run())
        assert task.cancelled(), (
            'A main-health-probe-<id> task registered in '
            'worker._background_tasks must be cancelled by the worker '
            'shutdown drain'
        )

    def test_stop_starts_no_queued_main_health_probe(self, tmp_path: Path) -> None:
        """The drain cancels every probe before awaiting any, so a queued
        probe is never handed the turn a cancelled holder gives up (task 5139)."""
        git_ops = _make_git_ops(tmp_path)
        worker = SpeculativeMergeWorker(git_ops, asyncio.Queue())
        turns = MainProbeTurns()
        entered: list[str] = []

        def _parked_probe(task_id: str):
            async def probe() -> None:
                entered.append(task_id)
                await asyncio.Event().wait()
            return probe

        async def _run() -> list[asyncio.Task]:
            background = worker._background_tasks
            tasks = []
            for task_id in ('holder', 'queued-1', 'queued-2', 'queued-3'):
                task = asyncio.create_task(
                    turns.run(_parked_probe(task_id), limit=lambda: 1, label=task_id),
                    name=f'main-health-probe-{task_id}',
                )
                background.add(task)
                task.add_done_callback(background.discard)
                tasks.append(task)
            for _ in range(10):
                await asyncio.sleep(0)
            assert entered == ['holder']
            await worker.stop()
            return tasks

        tasks = asyncio.run(_run())
        assert entered == ['holder'], 'stop() must start no queued probe'
        assert all(task.cancelled() for task in tasks)


# ---------------------------------------------------------------------------
# Step-23 (RED): production auto_heal wiring — next to step-15's wiring
# tests above. The _run_inflight_verify call site currently builds
# MainHealthProbeHandles WITHOUT an auto_heal callback (it defaults to
# None), so the deferred probe (test_merge_queue_main_health_deferred.py's
# TestDeferredProbeRoutesToAutoHeal, step-21/22) has no way to reach
# SpeculativeMergeWorker._auto_heal_main_health_deferred (step-17/18/19/20)
# in production. This pins the call-site wiring step-24 must add.
# ---------------------------------------------------------------------------


def _inflight_item(tmp_path: Path, config, task_id: str) -> RealMergeItem:
    task_wt = tmp_path / f'task-wt-{task_id}'
    task_wt.mkdir()
    merge_wt = tmp_path / f'merge-wt-{task_id}'
    merge_wt.mkdir()
    merge_result = MagicMock()
    merge_result.merge_commit = 'abc123def456789abc1'
    return RealMergeItem(
        request=_make_req(task_id, task_wt, config),
        merge_result=merge_result,
        merge_wt=merge_wt,
        base_sha='base123',
        speculative=False,
    )


class TestRunInflightVerifyPassesAutoHealCallback:
    """_run_inflight_verify must thread
    worker._auto_heal_main_health_deferred (bound-method identity) as the
    auto_heal callback on main_health_probe_handles, alongside the existing
    background_tasks=worker._background_tasks wiring (step-16), which this
    test pins too. Every handles the worker builds carries the worker's one
    MainProbeTurns, so its deferred probes share one turn bound (task 5139).
    """

    def test_run_inflight_verify_passes_auto_heal_callback(
        self, tmp_path: Path,
    ) -> None:
        git_ops = _make_git_ops(tmp_path)
        config = _make_config(tmp_path)
        worker = SpeculativeMergeWorker(git_ops, asyncio.Queue())
        items = [_inflight_item(tmp_path, config, task_id) for task_id in ('99', '100')]

        # REMOTE lease — bypasses the local warm-swap path, keeping this
        # test focused on the main_health_probe_handles kwarg (mirrors
        # test_merge_queue_dry_run_unblock.py's REMOTE-lease builder).
        fake_runner = MagicMock()
        fake_runner.name = 'leo-laptop'
        fake_runner.is_local = False
        lease = HostLease(name='leo-laptop', runner=fake_runner, is_local=False)

        spy = AsyncMock(return_value=None)

        async def _run() -> None:
            with patch('orchestrator.merge_lane.verify_dispatch.run_post_merge_verify', new=spy):
                for item in items:
                    await worker.verify_dispatch.run_inflight_verify(item, lease)

        asyncio.run(_run())

        handles, second_handles = (
            call.kwargs.get('main_health_probe_handles') for call in spy.await_args_list
        )
        assert handles is not None, (
            '_run_inflight_verify must pass a live main_health_probe_handles '
            'into run_post_merge_verify'
        )
        assert handles.auto_heal == worker._auto_heal_main_health_deferred, (
            'Expected main_health_probe_handles.auto_heal to be '
            "worker._auto_heal_main_health_deferred (bound-method identity); "
            f'got {handles.auto_heal!r}'
        )
        assert handles.background_tasks is worker._background_tasks, (
            'Expected main_health_probe_handles.background_tasks to remain '
            'bound to the SAME set instance as worker._background_tasks'
        )
        assert second_handles is not None
        assert isinstance(handles.probe_turns, MainProbeTurns)
        assert second_handles.probe_turns is handles.probe_turns, (
            'every handles the worker builds must carry its ONE MainProbeTurns'
        )


# ---------------------------------------------------------------------------
# Step-17 (RED): worker-side auto-heal HAPPY PATH.
#
# SpeculativeMergeWorker._auto_heal_main_health_deferred does not exist yet.
# Mirrors test_merge_queue_auto_heal.py:444-507's happy-path shape (signal a:
# confirmed red halts the 'normal' lane, registers the halt owner, records
# the attempt, and spawns a HIGH-lane fix task) but drives a REAL
# SpeculativeMergeWorker directly rather than a TaskWorkflow with a mocked
# merge_worker — this is the worker-side mirror the deferred probe path
# (which has no TaskWorkflow instance available) must call into.
# ---------------------------------------------------------------------------


class TestAutoHealMainHealthDeferredHappyPath:
    """Signal a (worker-side mirror): confirmed red halts the 'normal' lane,
    registers the halt owner, records the attempt, and spawns a HIGH-lane fix
    task — driven directly against a real SpeculativeMergeWorker."""

    def test_happy_path_halts_lane_registers_owner_and_spawns_fix(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        worker = SpeculativeMergeWorker(
            git_ops, asyncio.Queue(),
            escalation_queue=escalation_queue, mcp=MagicMock(),
        )

        spawned_args: list[list[dict]] = []

        async def _fake_post_submit(arguments_list: list[dict]) -> None:
            spawned_args.append(arguments_list)

        worker._post_submit_tasks = _fake_post_submit  # type: ignore[method-assign]

        outcome = _build_main_health_outcome(COMPILE_ERROR_RESULT, MAIN_SHA)

        assert worker.is_lane_halted('normal') is False, (
            "Precondition: the 'normal' lane must start un-halted"
        )

        asyncio.run(worker._auto_heal_main_health_deferred(outcome, req))

        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected exactly one pending preexisting_main_break escalation; '
            f'got {pending}'
        )
        esc = pending[0]
        assert esc.category == 'preexisting_main_break', (
            f'Expected category=preexisting_main_break; got {esc.category!r}'
        )
        assert esc.dedupe_fingerprint == outcome.dedupe_fingerprint, (
            f'Expected the filed escalation dedupe_fingerprint to match the '
            f'outcome; got {esc.dedupe_fingerprint!r} vs '
            f'{outcome.dedupe_fingerprint!r}'
        )
        _assert_pins_only_as_queue_handoff(escalation_queue, req.task_id)
        assert esc.level == 1, (
            f'The halt-owner escalation must be L1; got {esc.level}'
        )
        assert esc.suggested_action == MainHealthNextAction.AUTO_HEAL_IN_FLIGHT, (
            f'The halt owner names the in-flight auto-heal; got '
            f'{esc.suggested_action!r}'
        )
        esc_id = esc.id

        sig = RetryLedger.compute_merge_outcome_signature(
            'compile_error', outcome.failure_cause_hint, outcome.reason,
        )

        assert worker.is_lane_halted('normal') is True, (
            "Expected the 'normal' lane to be halted after the happy-path "
            "auto-heal"
        )
        assert worker.lane_owned_by(esc_id) == 'normal', (
            f"Expected lane 'normal' to be owned by {esc_id!r}; got "
            f'{worker.lane_owned_by(esc_id)!r}'
        )
        assert worker.auto_heal_registry.attempts(sig) == 1, (
            f'Expected attempts(sig)==1 after the happy path; got '
            f'{worker.auto_heal_registry.attempts(sig)}'
        )

        assert spawned_args, (
            'Expected _post_submit_tasks to be called with fix task args'
        )
        fix_task_args = spawned_args[0][0]
        assert fix_task_args.get('title', '').startswith('fix main:'), (
            f'Fix task title must start with "fix main:"; got '
            f'{fix_task_args.get("title")!r}'
        )
        assert fix_task_args.get('priority') == 'high', (
            f'Fix task must have priority=high; got '
            f'{fix_task_args.get("priority")!r}'
        )
        metadata = fix_task_args.get('metadata', {})
        assert metadata.get('merge_lane') == 'high', (
            f'Fix task must be tagged merge_lane=high; got {metadata!r}'
        )
        assert metadata.get('spawn_context') == 'main_health_auto_heal', (
            f'Fix task must have spawn_context=main_health_auto_heal; got '
            f'{metadata!r}'
        )
        assert metadata.get('main_health_signature') == sig, (
            f'Fix task must carry main_health_signature=={sig!r}; got '
            f'{metadata!r}'
        )
        assert metadata.get('main_health_escalation_id') == esc_id, (
            f'Fix task must carry main_health_escalation_id=={esc_id!r}; got '
            f'{metadata!r}'
        )


# ---------------------------------------------------------------------------
# Step-19 (RED): worker-side auto-heal GUARD BRANCHES.
#
# The step-18 happy-path-only _auto_heal_main_health_deferred unconditionally
# records an attempt, halts the 'normal' lane, and spawns a fix task for
# EVERY outcome — it does not yet mirror TaskWorkflow._auto_heal_main_health's
# (d) non-mechanical, (e) attempt-cap, and (idempotency) already-halted guard
# branches.  Each sub-test below pins one guard's RED bar until step-20 adds
# it; _spawn_main_health_fix_task is replaced with an AsyncMock so a
# regression that still spawns is caught even if the fire-and-forget task
# would otherwise race the assertions.
# ---------------------------------------------------------------------------


class TestAutoHealMainHealthDeferredGuards:
    """Mirrors test_merge_queue_auto_heal.py's non-mechanical / attempt-cap /
    idempotency branch tests, driven against a real SpeculativeMergeWorker."""

    def _make_worker(
        self, tmp_path: Path, *, escalation_queue: EscalationQueue | None,
    ) -> SpeculativeMergeWorker:
        git_ops = _make_git_ops(tmp_path)
        return SpeculativeMergeWorker(
            git_ops, asyncio.Queue(),
            escalation_queue=escalation_queue, mcp=MagicMock(),
        )

    def test_non_mechanical_escalates_without_halt_or_spawn(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        worker = self._make_worker(tmp_path, escalation_queue=escalation_queue)
        worker._spawn_main_health_fix_task = AsyncMock()  # type: ignore[method-assign]

        outcome = _build_main_health_outcome(TEST_FAILURE_RESULT, MAIN_SHA)

        asyncio.run(worker._auto_heal_main_health_deferred(outcome, req))

        assert worker.is_lane_halted('normal') is False, (
            'Non-mechanical failure must NOT halt the normal lane'
        )
        worker._spawn_main_health_fix_task.assert_not_awaited()
        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected exactly one preexisting_main_break escalation to be '
            f'filed; got {pending}'
        )
        assert pending[0].category == 'preexisting_main_break', (
            f'Expected category=preexisting_main_break; got '
            f'{pending[0].category!r}'
        )
        _assert_pins_only_as_queue_handoff(escalation_queue, req.task_id)
        assert pending[0].level == 1, (
            f'Expected level 1; got {pending[0].level}'
        )
        assert pending[0].suggested_action == MainHealthNextAction.NO_FIX_OWNER, (
            f'A non-mechanical break has no fix owner; got '
            f'{pending[0].suggested_action!r}'
        )

    def test_attempt_cap_hard_escalates_without_halt_or_spawn(
        self, tmp_path: Path,
    ) -> None:
        from orchestrator.merge_lane.worker import MAIN_HEALTH_AUTO_HEAL_MAX_ATTEMPTS

        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        worker = self._make_worker(tmp_path, escalation_queue=escalation_queue)
        worker._spawn_main_health_fix_task = AsyncMock()  # type: ignore[method-assign]

        outcome = _build_main_health_outcome(COMPILE_ERROR_RESULT, MAIN_SHA)
        sig = RetryLedger.compute_merge_outcome_signature(
            'compile_error', outcome.failure_cause_hint, outcome.reason,
        )
        for _ in range(MAIN_HEALTH_AUTO_HEAL_MAX_ATTEMPTS):
            worker.auto_heal_registry.record_attempt(sig)
        assert worker.is_lane_halted('normal') is False, (
            'Precondition: the lane must be un-halted for the attempt-cap '
            'branch to apply (an already-halted lane is the idempotency '
            'branch, tested separately below)'
        )

        asyncio.run(worker._auto_heal_main_health_deferred(outcome, req))

        assert worker.is_lane_halted('normal') is False, (
            'Attempt-cap (genuine re-break) must NOT halt the normal lane'
        )
        worker._spawn_main_health_fix_task.assert_not_awaited()
        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected exactly one preexisting_main_break escalation to be '
            f'filed; got {pending}'
        )
        _assert_pins_only_as_queue_handoff(escalation_queue, req.task_id)
        assert pending[0].level == 1, (
            f'Expected level 1; got {pending[0].level}'
        )
        assert pending[0].suggested_action == MainHealthNextAction.AUTO_HEAL_EXHAUSTED, (
            f'An attempt-capped re-break has exhausted the auto-heal; got '
            f'{pending[0].suggested_action!r}'
        )

    def test_already_halted_no_second_attempt_or_spawn(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        worker = self._make_worker(tmp_path, escalation_queue=escalation_queue)
        worker._spawn_main_health_fix_task = AsyncMock()  # type: ignore[method-assign]

        outcome = _build_main_health_outcome(COMPILE_ERROR_RESULT, MAIN_SHA)
        sig = RetryLedger.compute_merge_outcome_signature(
            'compile_error', outcome.failure_cause_hint, outcome.reason,
        )

        # Simulates THIS signature's auto-heal already in flight — its
        # attempt recorded and the lane halted directly (not via a prior
        # _auto_heal_main_health_deferred call).  A lane halted by anything
        # else is task 5471's foreign-halt branch, not this one.
        worker.auto_heal_registry.record_attempt(sig)
        worker.halt_lane('normal', 'x')

        asyncio.run(worker._auto_heal_main_health_deferred(outcome, req))

        worker._spawn_main_health_fix_task.assert_not_awaited()
        assert worker.auto_heal_registry.attempts(sig) == 1, (
            f'The idempotency branch must NOT record a second attempt; got '
            f'{worker.auto_heal_registry.attempts(sig)}'
        )
        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected the idempotency branch to still file/fold exactly one '
            f'pending escalation; got {pending}'
        )
        _assert_pins_only_as_queue_handoff(escalation_queue, req.task_id)
        assert pending[0].level == 1, (
            f'Expected level 1; got {pending[0].level}'
        )
        assert pending[0].suggested_action == MainHealthNextAction.AUTO_HEAL_IN_FLIGHT, (
            f'The idempotency branch files the halt owner; got '
            f'{pending[0].suggested_action!r}'
        )

    def test_no_escalation_queue_escalates_only_without_raising_or_halting(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        worker = self._make_worker(tmp_path, escalation_queue=None)
        worker._spawn_main_health_fix_task = AsyncMock()  # type: ignore[method-assign]

        outcome = _build_main_health_outcome(COMPILE_ERROR_RESULT, MAIN_SHA)

        # Must not raise despite escalation_queue=None.
        asyncio.run(worker._auto_heal_main_health_deferred(outcome, req))

        assert worker.is_lane_halted('normal') is False, (
            'escalation_queue=None must route to escalate-only and never halt'
        )
        worker._spawn_main_health_fix_task.assert_not_awaited()


# ---------------------------------------------------------------------------
# Step-21 (RED): probe -> auto_heal routing.
#
# _run_deferred_main_health_probe has no `auto_heal` param yet — on a
# confirmed still-fresh break it unconditionally calls
# file_main_health_escalation (the steps 9-14 escalation-only behaviour).
# This pins the routing contract step-22 must add: when an `auto_heal`
# callback is supplied, a confirmed break is routed to it
# (``await auto_heal(outcome, req)``) INSTEAD of the escalation-only
# fallback; the main_health_red signal is still emitted either way; and
# auto_heal is invoked ONLY for a confirmed, still-fresh break — never for a
# negative/raising/stale probe. Every assertion below currently fails with a
# TypeError (unexpected keyword argument 'auto_heal') until step-22 adds the
# param and the routing branch.
# ---------------------------------------------------------------------------


class TestDeferredProbeRoutesToAutoHeal:
    def test_confirmed_break_routes_to_auto_heal_and_still_emits_signal(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        auto_heal = AsyncMock()

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    auto_heal=auto_heal,
                )

        asyncio.run(_run())

        auto_heal.assert_awaited_once()
        call = auto_heal.await_args
        assert call is not None, 'auto_heal was not awaited'
        outcome_arg, req_arg = call.args
        assert outcome_arg.reason.startswith(MAIN_HEALTH_RED_REASON_PREFIX), (
            f'Expected the routed outcome reason to start with '
            f'{MAIN_HEALTH_RED_REASON_PREFIX!r}; got {outcome_arg.reason!r}'
        )
        expected_fp = _main_health_fingerprint(
            COMPILE_ERROR_RESULT.category or '', COMPILE_ERROR_RESULT.cause_hint, MAIN_SHA,
        )
        assert outcome_arg.dedupe_fingerprint == expected_fp, (
            f'Expected the routed outcome dedupe_fingerprint={expected_fp!r}; '
            f'got {outcome_arg.dedupe_fingerprint!r}'
        )
        assert req_arg is req, (
            f'Expected auto_heal to be awaited with the SAME req instance; '
            f'got {req_arg!r}'
        )

        # The probe must not ALSO file the escalation-only fallback when
        # routing to auto_heal — that becomes auto_heal's responsibility.
        assert escalation_queue.get_pending() == [], (
            'Routing to auto_heal must not ALSO file the escalation-only '
            'fallback'
        )

        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert len(main_health_calls) >= 1, (
            f'Expected the main_health_red signal to still be emitted when '
            f'routing to auto_heal; event_store.emit calls: {calls}'
        )

    def test_auto_heal_none_still_files_escalation_only(
        self, tmp_path: Path,
    ) -> None:
        """Regression guard for steps 9-14: auto_heal=None (the default,
        every bare/test caller) must keep filing exactly one escalation via
        the pre-existing escalation-only fallback."""
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, auto_heal=None,
                )

        asyncio.run(_run())

        pending = escalation_queue.get_pending()
        assert len(pending) == 1, (
            f'Expected auto_heal=None to keep filing exactly one escalation '
            f'(escalation-only fallback); got {pending}'
        )
        assert pending[0].category == 'preexisting_main_break', (
            f'Expected category=preexisting_main_break; got '
            f'{pending[0].category!r}'
        )

    def test_negative_probe_does_not_invoke_auto_heal(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        auto_heal = AsyncMock()

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(False, '')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, auto_heal=auto_heal,
                )

        asyncio.run(_run())
        auto_heal.assert_not_awaited()
        assert escalation_queue.get_pending() == [], (
            'A negative (non-preexisting) probe must file no escalation, '
            'even when auto_heal is supplied'
        )

    def test_raising_probe_does_not_invoke_auto_heal(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        auto_heal = AsyncMock()

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(side_effect=RuntimeError('boom')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, auto_heal=auto_heal,
                )

        asyncio.run(_run())  # must not raise
        auto_heal.assert_not_awaited()
        assert escalation_queue.get_pending() == [], (
            'A raising probe must file no escalation, even when auto_heal '
            'is supplied'
        )

    def test_stale_main_does_not_invoke_auto_heal(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')
        auto_heal = AsyncMock()

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, STALE_PROBE_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, auto_heal=auto_heal,
                )

        asyncio.run(_run())
        auto_heal.assert_not_awaited()
        assert escalation_queue.get_pending() == [], (
            'A stale-main probe verdict must file no escalation and must '
            'not invoke auto_heal'
        )


# ---------------------------------------------------------------------------
# Task 2565 step-1 (RED): _emit_merge_attempt origin_host/probe_host —
# direct-emit unit test, mirroring test_merge_attempt_disposition.py's
# independent proof of the `disposition` opt-in payload key. Proves the
# HOST-AFFINITY placement decision (task 2565) is RECORDED in the
# main_health_red merge-attempt telemetry as its own unit, independent of
# the probe-chain threading proven by the steps below. Fails today with an
# unexpected-keyword-argument TypeError — origin_host/probe_host are not
# yet params of _emit_merge_attempt.
# ---------------------------------------------------------------------------


class TestEmitMergeAttemptOriginProbeHost:
    """Unit tests for the optional origin_host/probe_host kwargs of
    _emit_merge_attempt (task 2565)."""

    def test_origin_and_probe_host_persisted_when_provided(self) -> None:
        store = MagicMock(spec=EventStore)

        _emit_merge_attempt(
            store, 'T1', OutcomeKind.main_health_red,
            origin_host='remote', probe_host='local',
        )

        assert store.emit.call_count == 1
        data = store.emit.call_args.kwargs['data']
        assert data['origin_host'] == 'remote', f'data={data}'
        assert data['probe_host'] == 'local', f'data={data}'
        assert data['outcome'] == OutcomeKind.main_health_red, f'data={data}'

    def test_origin_and_probe_host_absent_when_not_supplied(self) -> None:
        store = MagicMock(spec=EventStore)

        _emit_merge_attempt(store, 'T2', OutcomeKind.main_health_red)

        assert store.emit.call_count == 1
        data = store.emit.call_args.kwargs['data']
        assert 'origin_host' not in data, f'data={data}'
        assert 'probe_host' not in data, f'data={data}'


# ---------------------------------------------------------------------------
# Task 2565 step-3 (RED): origin_is_local threading through
# _run_deferred_main_health_probe. On a confirmed still-fresh break, the
# HOST-AFFINITY placement decision must be RECORDED (origin_host/probe_host)
# in the main_health_red signal; negative/stale/raising probes must still
# emit no main_health_red event at all, regardless of origin_is_local.
# Fails today: origin_is_local is an unknown kwarg of
# _run_deferred_main_health_probe (TypeError) for every case below.
# ---------------------------------------------------------------------------


class TestDeferredProbeOriginHostTelemetry:
    """origin_is_local must be recorded as origin_host/probe_host on the
    main_health_red signal (task 2565) — proven independently of
    TestEmitMergeAttemptOriginProbeHost's direct-emit unit, this time
    through the real probe-chain threading."""

    def test_confirmed_break_remote_origin_records_remote_local(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    origin_is_local=False,
                )

        asyncio.run(_run())

        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert len(main_health_calls) == 1, (
            f'Expected exactly one main_health_red event; got {calls}'
        )
        data = main_health_calls[0].kwargs['data']
        assert data.get('origin_host') == 'remote', f'data={data}'
        assert data.get('probe_host') == 'local', f'data={data}'

    def test_confirmed_break_local_origin_records_local_local(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()

        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, MAIN_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    origin_is_local=True,
                )

        asyncio.run(_run())

        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert len(main_health_calls) == 1, (
            f'Expected exactly one main_health_red event; got {calls}'
        )
        data = main_health_calls[0].kwargs['data']
        assert data.get('origin_host') == 'local', f'data={data}'
        assert data.get('probe_host') == 'local', f'data={data}'

    @pytest.mark.parametrize('origin_is_local', [True, False])
    def test_negative_probe_emits_no_main_health_event(
        self, tmp_path: Path, origin_is_local: bool,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(False, '')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    origin_is_local=origin_is_local,
                )

        asyncio.run(_run())
        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert main_health_calls == [], (
            f'A negative probe must emit no main_health_red event; got {calls}'
        )

    def test_raising_probe_emits_no_main_health_event(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(side_effect=RuntimeError('boom')),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    origin_is_local=False,
                )

        asyncio.run(_run())  # must not raise
        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert main_health_calls == [], (
            f'A raising probe must emit no main_health_red event; got {calls}'
        )

    def test_stale_main_emits_no_main_health_event(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        git_ops = _make_git_ops(tmp_path)  # get_main_sha AsyncMock -> MAIN_SHA
        req = _make_req('99', tmp_path / 'task-wt', config)
        (tmp_path / 'task-wt').mkdir()
        event_store = MagicMock(spec=EventStore)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _run() -> None:
            with patch(
                'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
                new=AsyncMock(return_value=(True, STALE_PROBE_SHA)),
            ):
                await _run_deferred_main_health_probe(
                    git_ops, req, COMPILE_ERROR_RESULT,
                    escalation_queue=escalation_queue, event_store=event_store,
                    origin_is_local=False,
                )

        asyncio.run(_run())
        calls = event_store.emit.call_args_list
        main_health_calls = [
            c for c in calls
            if c.kwargs.get('data', {}).get('outcome') == 'main_health_red'
        ]
        assert main_health_calls == [], (
            f'A stale-main probe verdict must emit no main_health_red event; '
            f'got {calls}'
        )


# ---------------------------------------------------------------------------
# Task 3788: the classifier's task-mu fork hands a flake it suppressed to a
# sink both probe sites bind to the flake recorder.
# ---------------------------------------------------------------------------

_PROBED_MAIN_SHA = 'c3' * 20


def _classifier_that_suppresses() -> AsyncMock:
    """A classifier double that does what the mu fork does on an isolated pass:
    hand the observation to the sink, then answer task-own."""
    calls = iter(range(1_000))

    async def classify(*args, flake_sink, **kwargs):
        await flake_sink(
            FlakeSuppression(
                verdict=FlakeVerdict.passes_in_isolation,
                test_ids=(f'orchestrator/tests/test_x.py::test_{next(calls)}',),
                observed_at=datetime.now(UTC).isoformat(),
                call_site=FlakeCallSite.main_probe,
                runner='local',
                psi_cpu_some10=None,
                unconfirmable_reason=None,
            ),
            _PROBED_MAIN_SHA,
        )
        return False, ''

    return AsyncMock(side_effect=classify)


class TestTheMuForkFlakeSinkIsWired:
    @pytest.fixture(autouse=True)
    def _fresh_storm_streak(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(flake_recorder, '_merge_flake_suppression_streak', 0)

    def test_the_deferred_probe_records_the_suppression_against_the_probed_sha(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        with patch(
            'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
            new=_classifier_that_suppresses(),
        ):
            asyncio.run(_run_deferred_main_health_probe(
                _make_git_ops(tmp_path), req, TEST_FAILURE_RESULT,
                escalation_queue=escalation_queue,
            ))

        [row] = read_occurrences(ledger_db_path(config.project_root))
        assert (row.call_site, row.merge_sha, row.task_id) == ('main_probe', _PROBED_MAIN_SHA, '99')
        assert escalation_queue.get_pending() == []

    def test_the_sync_probe_reaches_the_storm_escalation_through_its_queue(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _five_suppressions() -> list[object]:
            return [
                await classify_main_health_red(
                    _make_git_ops(tmp_path), req, TEST_FAILURE_RESULT, None,
                    escalation_queue=escalation_queue,
                )
                for _ in range(5)
            ]

        with patch(
            'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
            new=_classifier_that_suppresses(),
        ):
            outcomes = asyncio.run(_five_suppressions())

        assert outcomes == [None] * 5
        assert len(read_occurrences(ledger_db_path(config.project_root))) == 5
        [storm] = escalation_queue.get_pending()
        assert storm.task_id == 'merge-flake-suppression-storm'

    def test_the_post_merge_verify_threads_its_queue_to_the_sync_probe(
        self, tmp_path: Path,
    ) -> None:
        config = _make_config(tmp_path, escalate_preexisting=True)
        req = _make_req('99', tmp_path / 'task-wt', config)
        merge_wt = tmp_path / 'merge-wt'
        merge_wt.mkdir()
        escalation_queue = EscalationQueue(tmp_path / 'escalations')

        async def _five_red_merges() -> None:
            for _ in range(5):
                await run_post_merge_verify(
                    _make_git_ops(tmp_path), req, merge_wt,
                    timeouts={}, enospc_retries={}, max_timeouts=3, max_enospc=1,
                    escalation_queue=escalation_queue,
                    verifier=FakeVerifier(default=VerifyScript(result=TEST_FAILURE_RESULT)),
                )

        with patch(
            'orchestrator.merge_lane.main_health_probe.verify_failure_is_preexisting_on_main',
            new=_classifier_that_suppresses(),
        ):
            asyncio.run(_five_red_merges())

        rows = read_occurrences(ledger_db_path(config.project_root))
        assert sum(row.call_site == 'main_probe' for row in rows) == 5
        assert [e.task_id for e in escalation_queue.get_pending()] == [
            'merge-flake-suppression-storm',
        ]
