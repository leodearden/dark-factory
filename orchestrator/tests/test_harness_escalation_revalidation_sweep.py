"""Tests for the generalized escalation-revalidation sweep — task 2114.

Background: task 2074 built escalation-revalidation machinery scoped to the
blocked-deterministic subset only (Source A/B inside
``_run_deterministic_recon_sweep``).  Motivating evidence (2026-07-06): six L2
escalations were manually ``close_only``'d that a general sweep would have
auto-closed — five because their SUBJECT task became terminal (done or
cancelled), one because the cited defect landed on main (a main-tip-sweep
integrity gate whose fix commits are now ancestors of main).

This file generalizes the revalidation sweep to auto-close stale open
escalations using only POSITIVE, fail-safe evidence, split across two homes:

  Source C — moot-subject closure (criterion a): hosted inside the EXISTING
  ``_run_deterministic_recon_sweep`` pass.  Which pending L1/L2 records are
  moot is decided by ``orchestrator/src/orchestrator/escalation_moot.py::judge``
  and applied by ``orchestrator/src/orchestrator/escalation_moot_sweep.py::MootSweep``
  (task 3587).

  Main-tip-sweep self-heal (criterion b, the main-tip integrity cluster):
  hosted inside ``_run_main_tip_sweep``'s ``vr.passed`` branch.  Closes any
  pending ``orchestrator-main-sweep`` escalation whose swept SHA is a strict
  ancestor of the just-verified clean tip.

This file covers:
  step-1: test_config_defaults_escalation_revalidation
  task 3587: TestReconSweepClosesMootEscalations, TestReconSweepSourceCWiring
  step-7: TestCloseSupersededMainSweepEscalations
  step-9: TestMainTipSweepSelfHealWiring
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import _init_harness_state_for_test
from escalation.models import Escalation
from escalation.queue import EscalationQueue

from orchestrator.config import RELOADABLE_FIELDS, OrchestratorConfig, diff_config
from orchestrator.event_store import EventStore
from orchestrator.harness import EventType, Harness
from orchestrator.main_tip_sweep_cadence import MainSweepColdControl, SweepSeedMode
from orchestrator.verify import VerifyResult

# ---------------------------------------------------------------------------
# step-1: Config field presence and default
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("code_default_config")
def test_config_defaults_escalation_revalidation() -> None:
    """OrchestratorConfig exposes escalation_revalidation_enabled (True) —
    the single operator kill-switch for both new auto-closure paths."""
    config = OrchestratorConfig()
    assert config.escalation_revalidation_enabled is True


@pytest.mark.usefixtures("code_default_config")
def test_config_defaults_escalation_revalidation_allowlist() -> None:
    """OrchestratorConfig exposes escalation_revalidation_allowlist (task 2724),
    a frozenset defaulting to the categories where a terminal subject task
    truly moots the escalation: task_failure, stranded_blocked and (task 3587)
    milestone_gate, whose carrier's completion or cancellation moots its gate.
    infra_issue is deliberately excluded (its real work can outlive the task
    record)."""
    config = OrchestratorConfig()
    assert config.escalation_revalidation_allowlist == frozenset(
        {'task_failure', 'stranded_blocked', 'milestone_gate'},
    )
    assert isinstance(config.escalation_revalidation_allowlist, frozenset)


def test_escalation_revalidation_allowlist_is_green_tier_reloadable() -> None:
    """escalation_revalidation_allowlist is green-tier hot-reloadable (task 2724):
    its leaf is on RELOADABLE_FIELDS, and diff_config buckets a differing value
    into applied_candidates (green-tier), NOT restart_required."""
    # (a) the leaf is on the reload allowlist
    assert 'escalation_revalidation_allowlist' in RELOADABLE_FIELDS

    # (b) two configs differing ONLY in the allowlist -> applied_candidates
    live = OrchestratorConfig()
    fresh = live.model_copy(
        update={
            'escalation_revalidation_allowlist': frozenset(
                {'task_failure', 'stranded_blocked', 'infra_issue'}
            )
        }
    )
    diff = diff_config(live, fresh)
    assert 'escalation_revalidation_allowlist' in diff.applied_candidates, (
        f"Expected the differing allowlist leaf in applied_candidates (green-tier); "
        f"got applied={list(diff.applied_candidates)}, restart={list(diff.restart_required)}"
    )
    assert 'escalation_revalidation_allowlist' not in diff.restart_required


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_harness() -> Harness:
    """Build a minimal bare Harness for escalation-revalidation-sweep tests."""
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    # pin: these tests are about the sweep, not the flag's default; the
    # kill-switch tests flip it back off
    h.config = OrchestratorConfig(escalation_revalidation_enabled=True)
    h.scheduler = MagicMock()
    h._escalation_queue = MagicMock()
    h._escalation_queue.make_id = MagicMock(return_value='esc-revalidation-1')
    h.event_store = MagicMock()
    h.git_ops = MagicMock()
    return h


def _make_esc(
    *,
    level: int = 2,
    # Default to an ALLOWLISTED category (task 2724) so close-path fixtures keep
    # exercising the terminal-subject close branch; no-close tests below return
    # before the allowlist gate, so the default is inert for them. Tests that
    # need a non-allowlisted category pass it explicitly.
    category: str = 'task_failure',
    agent_role: str = 'orchestrator-scheduler',
    esc_id: str = 'esc-tid-1',
    task_id: str = 'tid',
    status: str = 'pending',
) -> Escalation:
    return Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role=agent_role,
        severity='critical',
        category=category,
        summary='test escalation',
        level=level,
        status=status,
    )


# ---------------------------------------------------------------------------
# Source C: Harness._close_moot_escalations, driven through the real
# _run_deterministic_recon_sweep over a real EscalationQueue (task 3587).
# The single-record judge rules live in test_escalation_moot.py and the
# sweep's evidence gathering in test_escalation_moot_sweep.py.
# ---------------------------------------------------------------------------


def _real_queue_harness(
    tmp_path: Path,
    *,
    statuses: dict[str, str] | None = None,
    rows: dict[str, dict] | None = None,
    marker: str | None = None,
    config: OrchestratorConfig | None = None,
) -> Harness:
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    h.config = config or OrchestratorConfig(escalation_revalidation_enabled=True)
    known = statuses or {}
    task_rows = rows or {}
    h.scheduler = MagicMock()
    h.scheduler.get_tasks = AsyncMock(return_value=[])
    h.scheduler.get_statuses = AsyncMock(
        side_effect=lambda ids: ({t: s for t, s in known.items() if t in ids}, None),
    )
    h.scheduler.get_task = AsyncMock(side_effect=lambda tid: task_rows.get(tid))
    h.scheduler.is_actively_held = MagicMock(return_value=False)
    h._workflow_cancel_events = {}
    h.git_ops = MagicMock()
    h.git_ops.find_merge_marker = AsyncMock(return_value=marker)
    h._escalation_queue = EscalationQueue(tmp_path / 'esc')
    h.event_store = EventStore(tmp_path / 'runs.db', 'run-test')
    h._recon_unit_inspector = None
    h._recover_stranded_deterministic_task = AsyncMock()  # type: ignore[method-assign]
    h._revalidate_open_deterministic_escalation = AsyncMock()  # type: ignore[method-assign]
    return h


def _file(h: Harness, esc_id: str, task_id: str, **overrides: Any) -> Escalation:
    fields: dict[str, Any] = {
        'id': esc_id, 'task_id': task_id, 'agent_role': 'orchestrator',
        'severity': 'blocking', 'category': 'task_failure',
        'summary': f'record {esc_id}', 'level': 1, **overrides,
    }
    record = Escalation(**fields)
    assert h._escalation_queue is not None
    h._escalation_queue.submit(record)
    return record


def _async_mock(attr: object) -> AsyncMock:
    assert isinstance(attr, AsyncMock)
    return attr


def _status_of(h: Harness, esc_id: str) -> str:
    assert h._escalation_queue is not None
    record = h._escalation_queue.get(esc_id)
    assert record is not None
    return record.status


@pytest.mark.asyncio
class TestReconSweepClosesMootEscalations:
    async def test_an_l1_task_failure_on_a_done_subject_is_dismissed(self, tmp_path):
        h = _real_queue_harness(tmp_path, statuses={'100': 'done'})
        _file(h, 'esc-100-1', '100')

        await h._run_deterministic_recon_sweep()

        assert h._escalation_queue is not None
        closed = h._escalation_queue.get('esc-100-1')
        assert closed is not None
        assert closed.status == 'dismissed'
        assert closed.resolution_class == 'moot-terminal-subject'

    @pytest.mark.usefixtures('code_default_config')
    async def test_a_milestone_gate_on_a_cancelled_carrier_closes_by_default(
        self, tmp_path,
    ):
        h = _real_queue_harness(
            tmp_path, statuses={'200': 'cancelled'}, config=OrchestratorConfig(),
        )
        _file(
            h, 'esc-200-1', '200', level=2, category='milestone_gate',
            agent_role='orchestrator-deterministic',
        )

        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-200-1') == 'dismissed'

    async def test_the_esc_3713_co_parent_orphan_is_closed(self, tmp_path):
        h = _real_queue_harness(tmp_path, statuses={'3713': 'in-progress'})
        _file(h, 'esc-3713-9', '3713', category='design_concern')
        for esc_id, cause in [('esc-3713-10', 'cause one'), ('esc-3713-12', 'cause two')]:
            _file(
                h, esc_id, '3713', level=2, category='design_concern',
                members=['esc-3713-9'], root_cause=cause,
            )
        assert h._escalation_queue is not None
        h._escalation_queue.resolve(
            'esc-3713-10', 'fixed', dismiss=True, resolution_class='benign',
        )

        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-3713-12') == 'dismissed'

    async def test_an_l2_on_a_landed_branch_with_no_workflow_closes(self, tmp_path):
        h = _real_queue_harness(
            tmp_path, statuses={'300': 'in-progress'}, marker='abc123',
        )
        _file(h, 'esc-300-1', '300', level=2)

        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-300-1') == 'dismissed'
        _async_mock(h.git_ops.find_merge_marker).assert_awaited_once_with(
            f'{h.config.git.branch_prefix}300',
        )

    async def test_a_cluster_with_a_member_on_a_live_task_keeps_every_hold(
        self, tmp_path,
    ):
        h = _real_queue_harness(tmp_path, statuses={'T1': 'done', 'T2': 'in-progress'})
        _file(h, 'esc-T1-1', 'T1')
        _file(h, 'esc-T2-1', 'T2')
        _file(
            h, 'esc-T1-2', 'T1', level=2, members=['esc-T1-1', 'esc-T2-1'],
            root_cause='one cause',
        )

        await h._run_deterministic_recon_sweep()

        assert [_status_of(h, i) for i in ('esc-T1-2', 'esc-T1-1', 'esc-T2-1')] == [
            'pending', 'pending', 'pending',
        ]
        assert h._escalation_queue is not None
        flagged = h._escalation_queue.get('esc-T1-2')
        assert flagged is not None
        assert [a['agent_role'] for a in flagged.amendments] == [
            'harness-escalation-revalidation-sweep',
        ]


@pytest.mark.asyncio
class TestReconSweepSourceCWiring:
    async def test_source_b_skips_a_closed_record_and_sees_an_open_one(self, tmp_path):
        rows = {
            'tid-done': {'id': 'tid-done', 'status': 'done', 'metadata': {}},
            'tid-live': {'id': 'tid-live', 'status': 'in-progress', 'metadata': {}},
        }
        h = _real_queue_harness(
            tmp_path, statuses={'tid-done': 'done', 'tid-live': 'in-progress'}, rows=rows,
        )
        _file(h, 'esc-tid-done-1', 'tid-done')
        _file(h, 'esc-tid-live-1', 'tid-live', category='infra_issue')

        await h._run_deterministic_recon_sweep()

        spy = _async_mock(h._revalidate_open_deterministic_escalation)
        assert [call.args[0].id for call in spy.await_args_list] == ['esc-tid-live-1']

    async def test_an_allowlist_reload_takes_effect_on_the_next_pass(self, tmp_path):
        h = _real_queue_harness(
            tmp_path, statuses={'100': 'done'},
            config=OrchestratorConfig(
                escalation_revalidation_enabled=True,
                escalation_revalidation_allowlist=frozenset({'task_failure'}),
            ),
        )
        _file(h, 'esc-100-1', '100', category='design_concern')

        await h._run_deterministic_recon_sweep()
        assert _status_of(h, 'esc-100-1') == 'pending'

        h.config = h.config.model_copy(update={
            'escalation_revalidation_allowlist': frozenset({'task_failure', 'design_concern'}),
        })
        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-100-1') == 'dismissed'

    async def test_the_kill_switch_closes_nothing_and_reads_no_statuses(self, tmp_path):
        h = _real_queue_harness(
            tmp_path, statuses={'100': 'done'},
            rows={'100': {'id': '100', 'status': 'done', 'metadata': {}}},
            config=OrchestratorConfig(escalation_revalidation_enabled=False),
        )
        _file(h, 'esc-100-1', '100')

        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-100-1') == 'pending'
        _async_mock(h.scheduler.get_statuses).assert_not_awaited()
        _async_mock(h._revalidate_open_deterministic_escalation).assert_awaited_once()

    async def test_a_raising_sweep_does_not_abort_the_pass(self, tmp_path):
        h = _real_queue_harness(
            tmp_path, rows={'100': {'id': '100', 'status': 'in-progress', 'metadata': {}}},
        )
        h.scheduler.get_statuses = AsyncMock(side_effect=RuntimeError('scheduler down'))
        _file(h, 'esc-100-1', '100', category='infra_issue')

        await h._run_deterministic_recon_sweep()

        assert _status_of(h, 'esc-100-1') == 'pending'
        _async_mock(h._revalidate_open_deterministic_escalation).assert_awaited_once()


# ---------------------------------------------------------------------------
# step-7: Harness._close_superseded_main_sweep_escalations
# ---------------------------------------------------------------------------


class TestCloseSupersededMainSweepEscalations:
    """step-7: main-tip-sweep self-heal — closes a pending
    ``orchestrator-main-sweep`` escalation once a later clean full-verify
    PASS supersedes its (now-fixed) swept SHA."""

    @pytest.mark.asyncio
    async def test_closes_l1_when_swept_sha_is_strict_ancestor_of_clean_tip(self) -> None:
        h = _make_harness()
        h.git_ops.is_ancestor = AsyncMock(return_value=True)  # type: ignore[attr-defined]
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-main-sweep-1',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]
        clean_sha = 'f' * 40

        await h._close_superseded_main_sweep_escalations(clean_sha)

        h.git_ops.is_ancestor.assert_awaited_once_with('deadbeef1234', clean_sha)  # type: ignore[attr-defined]
        h._escalation_queue.resolve.assert_called_once()  # type: ignore[union-attr, attr-defined]
        args, kwargs = h._escalation_queue.resolve.call_args  # type: ignore[union-attr, attr-defined]
        assert args[0] == esc.id
        resolution = args[1] if len(args) > 1 else kwargs.get('resolution')
        assert resolution and isinstance(resolution, str)
        assert kwargs.get('dismiss') is True
        assert kwargs.get('resolved_by') == 'harness-main-tip-sweep-selfheal'
        assert kwargs.get('resolution_class') == 'benign'
        h.event_store.emit.assert_called_once()  # type: ignore[attr-defined]
        emit_args, _emit_kwargs = h.event_store.emit.call_args  # type: ignore[attr-defined]
        assert emit_args[0] == EventType.escalation_resolved

    @pytest.mark.asyncio
    async def test_closes_l2_main_sweep_escalation_too(self) -> None:
        """level-agnostic: an L2 main-sweep escalation closes the same way —
        a main-sweep escalation may have been promoted to L2 by the
        auto-watcher, and the self-heal must still reach it."""
        h = _make_harness()
        h.git_ops.is_ancestor = AsyncMock(return_value=True)  # type: ignore[attr-defined]
        esc = _make_esc(
            level=2, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-main-sweep-l2',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]

        await h._close_superseded_main_sweep_escalations('f' * 40)

        h._escalation_queue.resolve.assert_called_once()  # type: ignore[union-attr, attr-defined]
        _args, kwargs = h._escalation_queue.resolve.call_args  # type: ignore[union-attr, attr-defined]
        assert kwargs.get('dismiss') is True
        assert kwargs.get('resolved_by') == 'harness-main-tip-sweep-selfheal'
        assert kwargs.get('resolution_class') == 'benign'

    @pytest.mark.asyncio
    async def test_not_yet_superseded_leaves_open(self) -> None:
        h = _make_harness()
        h.git_ops.is_ancestor = AsyncMock(return_value=False)  # type: ignore[attr-defined]
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-main-sweep-2',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]

        await h._close_superseded_main_sweep_escalations('f' * 40)

        h._escalation_queue.resolve.assert_not_called()  # type: ignore[union-attr, attr-defined]

    @pytest.mark.asyncio
    async def test_non_main_sweep_role_skipped(self) -> None:
        h = _make_harness()
        h.git_ops.is_ancestor = AsyncMock(return_value=True)  # type: ignore[attr-defined]
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-deterministic',
            task_id='main-sweep-deadbeef1234', esc_id='esc-not-main-sweep',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]

        await h._close_superseded_main_sweep_escalations('f' * 40)

        h.git_ops.is_ancestor.assert_not_awaited()  # type: ignore[attr-defined]
        h._escalation_queue.resolve.assert_not_called()  # type: ignore[union-attr, attr-defined]

    @pytest.mark.asyncio
    async def test_equal_sha_guard_skips(self) -> None:
        """The escalation's swept SHA is the SAME sha as the clean tip —
        is_ancestor(X, X) is trivially True (git merge-base --is-ancestor is
        reflexive), so this must be guarded rather than treated as a real
        strict-descendant fix (a still-broken main re-verified at the exact
        same commit must NOT auto-close)."""
        h = _make_harness()
        h.git_ops.is_ancestor = AsyncMock(return_value=True)  # type: ignore[attr-defined]
        clean_sha = 'deadbeef1234' + '0' * 28
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-same-sha',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]

        await h._close_superseded_main_sweep_escalations(clean_sha)

        h.git_ops.is_ancestor.assert_not_awaited()  # type: ignore[attr-defined]
        h._escalation_queue.resolve.assert_not_called()  # type: ignore[union-attr, attr-defined]

    @pytest.mark.asyncio
    async def test_fail_soft_one_bad_esc_does_not_abort_pass(self) -> None:
        h = _make_harness()

        async def _is_ancestor(ancestor: str, _descendant: str) -> bool:
            if ancestor == 'baaaaaaaaaa1':
                raise RuntimeError('boom')
            return True

        h.git_ops.is_ancestor = AsyncMock(side_effect=_is_ancestor)  # type: ignore[attr-defined]
        bad_esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-baaaaaaaaaa1', esc_id='esc-bad',
        )
        good_esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-good',
        )
        h._escalation_queue.get_pending = MagicMock(  # type: ignore[union-attr]
            return_value=[bad_esc, good_esc]
        )

        await h._close_superseded_main_sweep_escalations('f' * 40)  # must not raise

        h._escalation_queue.resolve.assert_called_once()  # type: ignore[union-attr, attr-defined]
        args, _kwargs = h._escalation_queue.resolve.call_args  # type: ignore[union-attr, attr-defined]
        assert args[0] == good_esc.id

    @pytest.mark.asyncio
    async def test_disabled_by_config_kill_switch(self) -> None:
        h = _make_harness()
        h.config = h.config.model_copy(update={'escalation_revalidation_enabled': False})
        h.git_ops.is_ancestor = AsyncMock(return_value=True)  # type: ignore[attr-defined]
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-disabled',
        )
        h._escalation_queue.get_pending = MagicMock(return_value=[esc])  # type: ignore[union-attr]

        await h._close_superseded_main_sweep_escalations('f' * 40)

        h._escalation_queue.resolve.assert_not_called()  # type: ignore[union-attr, attr-defined]

    @pytest.mark.asyncio
    async def test_no_escalation_queue_does_not_raise(self) -> None:
        h = _make_harness()
        h._escalation_queue = None

        await h._close_superseded_main_sweep_escalations('f' * 40)  # must not raise


# ---------------------------------------------------------------------------
# step-9: _run_main_tip_sweep — self-heal wiring (PASS branch only)
# ---------------------------------------------------------------------------


def _make_main_tip_harness(
    *,
    main_sha: str,
    config: OrchestratorConfig | None = None,
    git_ops: MagicMock | None = None,
    queue: MagicMock | None = None,
    cold_control: MainSweepColdControl | None = None,
) -> Harness:
    """Build a minimal bare Harness for main-tip-sweep self-heal wiring tests.

    A *git_ops* or *queue* passed in replaces the default mock whole, so it
    must answer every call the exercised path makes (``get_main_sha`` included).
    """
    h = Harness.__new__(Harness)
    _init_harness_state_for_test(h)
    h.config = config if config is not None else OrchestratorConfig()
    if git_ops is None:
        git_ops = MagicMock()
        git_ops.get_main_sha = AsyncMock(return_value=main_sha)
    h.git_ops = git_ops
    if queue is None:
        queue = MagicMock()
        queue.make_id = MagicMock(return_value='esc-sweep-1')
        queue.has_open_l1 = MagicMock(return_value=False)
    h._escalation_queue = queue
    # Distinct from main_sha so the SHA-dedup gate does not short-circuit
    # before verify.run_main_tip_sweep is even called.
    h._last_swept_main_sha = 'stale-' + main_sha[:6]
    h._run_store = None
    h._main_sweep_cold_control = cold_control
    h.event_store = None
    return h


_FROZEN_NOW = datetime(2026, 10, 9, tzinfo=UTC)


def _cold_control_choosing(mode: SweepSeedMode) -> MainSweepColdControl:
    """A ledger-less cold control, its clock frozen at ``_FROZEN_NOW``, whose
    next ``seed_mode()`` is *mode*: a cold verdict recorded at that instant
    keeps it WARM, no history makes it COLD."""
    control = MainSweepColdControl(None, 'dark_factory', clock=lambda: _FROZEN_NOW)
    if mode is SweepSeedMode.WARM:
        control.record_verdict(SweepSeedMode.COLD, 'a' * 40)
    return control


class TestMainTipSweepSelfHealWiring:
    """step-9: _run_main_tip_sweep invokes the self-heal ONLY on a real PASS,
    of either seed mode: a warm (CoW-seeded) pass is accepted close evidence
    (Leo ruling 2026-10-09, esc-5812-4 option C; task 6574)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'mode', [SweepSeedMode.WARM, SweepSeedMode.COLD], ids=['warm', 'cold'],
    )
    async def test_pass_closes_superseded_escalation_in_either_seed_mode(
        self, mode: SweepSeedMode,
    ) -> None:
        from orchestrator import verify as verify_module

        clean_sha = 'c' * 40
        # The PASS path reads only get_main_sha and is_ancestor from git_ops,
        # and only get_pending and resolve from the queue.
        git_ops = MagicMock()
        git_ops.get_main_sha = AsyncMock(return_value=clean_sha)
        git_ops.is_ancestor = AsyncMock(return_value=True)
        esc = _make_esc(
            level=1, category='infra_issue', agent_role='orchestrator-main-sweep',
            task_id='main-sweep-deadbeef1234', esc_id='esc-main-sweep-superseded',
        )
        queue = MagicMock()
        queue.get_pending.return_value = [esc]
        h = _make_main_tip_harness(
            main_sha=clean_sha,
            # kwargs pin (task 4481): both fields decide whether the close
            # runs and which seed mode the control picks
            config=OrchestratorConfig(
                escalation_revalidation_enabled=True,
                main_tip_sweep_cold_interval_secs=86400.0,
            ),
            git_ops=git_ops,
            queue=queue,
            cold_control=_cold_control_choosing(mode),
        )
        passing = VerifyResult(
            passed=True, test_output='', lint_output='', type_output='',
            summary='all checks passed',
        )
        sweep = AsyncMock(return_value=(clean_sha, passing))

        with patch.object(verify_module, 'run_main_tip_sweep', new=sweep):
            await h._run_main_tip_sweep()

        assert sweep.call_args.kwargs['seed_mode'] is mode
        git_ops.is_ancestor.assert_awaited_once_with('deadbeef1234', clean_sha)
        queue.resolve.assert_called_once()
        args, kwargs = queue.resolve.call_args
        assert args[0] == esc.id
        assert kwargs.get('dismiss') is True
        assert kwargs.get('resolved_by') == 'harness-main-tip-sweep-selfheal'
        assert kwargs.get('resolution_class') == 'benign'
        queue.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_fail_does_not_invoke_self_heal(self) -> None:
        from orchestrator import verify as verify_module

        main_sha = 'd' * 40
        h = _make_main_tip_harness(main_sha=main_sha)
        h._close_superseded_main_sweep_escalations = AsyncMock()  # type: ignore[method-assign]
        failing = VerifyResult(
            passed=False, test_output='FAILED test_x', lint_output='', type_output='',
            summary='test_failure', cause_hint='FAILED test_x', category='test_failure',
        )

        with patch.object(
            verify_module, 'run_main_tip_sweep',
            new=AsyncMock(return_value=(main_sha, failing)),
        ):
            await h._run_main_tip_sweep()

        h._close_superseded_main_sweep_escalations.assert_not_awaited()  # type: ignore[attr-defined]
        h._escalation_queue.submit.assert_called_once()  # type: ignore[union-attr, attr-defined]
