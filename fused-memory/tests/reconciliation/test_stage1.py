"""Tests for Stage 1 Memory Consolidator payload behaviour and cross-stage prompt contracts.

Covers:
- project_root threading through assemble_payload / _format_assembled_payload
  (TestStage1PayloadThreadsProjectRootLegacy, TestStage1PayloadThreadsProjectRootAssembled)
  (the former "project_root omitted when empty" cases were removed in task 2146:
  ProjectScope now rejects an empty project_root at construction)
- STAGE2_SYSTEM_PROMPT uniqueness_token mechanism exists (task 1473): minimal existence
  check via build_stage2_system_prompt to guard against the section being dropped
  (TestStage2PromptMandatesUniquenessToken)
- Task 2229 (W5-λ): deterministic Python cycle-summary write to the recon ledger
  (PRD plans/recon-reliability-prd.md §10, boundary test D1) — supersedes the
  former task-1574/1590 CSPRNG summary_nonce injection mechanism
  (TestMemoryConsolidatorDeterministicCycleSummaryWrite)
- A7b: harness._escalate fingerprint stamping and dedup routing
  (TestReconEscalationDedup)
- Step-11: MemoryConsolidator.run() wiring — deletion guard (filter_false_absence_flags)
  and census inconsistency detection (detect_census_inconsistency)
  (TestMemoryConsolidatorRunWiring)
- Step-16: end-to-end fidelity — genuinely-absent task's flag survives run() when
  get_task RAISES the not-found TaskmasterError (real backend behavior)
  (TestMemoryConsolidatorRunWiring.test_genuine_absence_flag_survives_run)

Payload builder/section PARITY is NOT covered here — it lives in
tests/reconciliation/test_stage1_payload_section_parity.py (task 4708), which
derives the payload-builder set by AST introspection and checks it against the
declared ``MemoryConsolidator.REQUIRED_SECTIONS`` registry. The per-builder
classes below are deliberately KEPT: they pin end-to-end RENDERING through real
fixtures and the real detector monkeypatch, which a structural guard cannot.
Parity is structural and belongs in the guard; rendering is behavioural and
belongs here. A NEW inference-bearing section needs a REQUIRED_SECTIONS edit,
not another class here — see the pointer comments below.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from _fm_helpers import complete_paged_read, incomplete_paged_read
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.backends.graphiti_client import INCOMPLETE_SHORT_READ
from fused_memory.backends.task_backend_errors import TaskmasterError
from fused_memory.config.schema import ReconciliationConfig
from fused_memory.models.reconciliation import (
    AssembledPayload,
    ContextFetchFailure,
    EventSource,
    EventType,
    ReconciliationEvent,
    StageId,
    StageReport,
    Watermark,
)
from fused_memory.reconciliation import live_workflow_section as section_module
from fused_memory.reconciliation.curator_gate_resolution_sweep import (
    GATE_RESOLUTION_FLAG_TYPE,
)
from fused_memory.reconciliation.gate_owned_finding_phrasing import (
    CANONICAL_HUMAN_GATE_ACTION,
)
from fused_memory.reconciliation.stage1_payload_format import (
    CONTEXT_FETCH_FAILED_HEADING,
    format_context_fetch_failures,
)
from fused_memory.reconciliation.stages.base import BaseStage
from fused_memory.reconciliation.stages.memory_consolidator import MemoryConsolidator
from fused_memory.reconciliation.stale_priority_override_edge_sweep import (
    PRIORITY_OVERRIDE_ENUMERATION_COMPLETE_STAT_KEY,
    PRIORITY_OVERRIDE_ENUMERATION_INCOMPLETE_KIND_STAT_KEY,
)
from fused_memory.reconciliation.stale_status_snapshot_edge_sweep import (
    STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY,
    STATUS_SNAPSHOT_ENUMERATION_INCOMPLETE_KIND_STAT_KEY,
)
from fused_memory.reconciliation.task_filter import FilteredTaskTree, TaskTreeUnavailableReason
from fused_memory.services.landed_on_main import LandingVerdict
from fused_memory.services.live_workflow_detector import WorkflowLiveness

# make_consolidator/make_scope used to be defined here as _make_consolidator/
# _scope. They moved to a shared non-test module (task 4708) once the
# payload-section parity guard needed the same factory: importing it from THIS
# module pulled a ~2700-line test file and its whole import graph in to get one
# callable, and bound the guard to a private name this file was free to rename.
# Add a new shared consolidator fixture there, not here.
from reconciliation.consolidator_fixtures import make_consolidator, make_scope
from reconciliation.harness_fixtures import make_harness, make_harness_config

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# ---------------------------------------------------------------------------
# project_root in legacy (time-windowed) assemble_payload
# ---------------------------------------------------------------------------


class TestStage1PayloadThreadsProjectRootLegacy:
    """assemble_payload includes project_root directive when project_root is set."""

    @pytest.mark.asyncio
    async def test_assemble_payload_includes_project_root(self):
        """Legacy assemble_payload emits 'Use project_root=...' when project_root is set."""
        stage = make_consolidator(project_root='/home/leo/src/test_proj')
        watermark = Watermark(project_id='test_project')

        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert 'Use project_root="/home/leo/src/test_proj"' in result, (
            'assemble_payload should emit project_root directive when project_root is set'
        )
        assert result.rstrip().endswith(
            'Use project_root="/home/leo/src/test_proj" for tasks scoped to this project.'
        ), 'project_root directive should be the last line of the payload'
        assert result.count('Use project_root=') == 1, (
            'project_root directive should appear exactly once in the payload'
        )


# ---------------------------------------------------------------------------
# project_root in assembled-payload branch (_format_assembled_payload)
# ---------------------------------------------------------------------------


class TestStage1PayloadThreadsProjectRootAssembled:
    """_format_assembled_payload includes project_root directive when project_root is set."""

    @pytest.mark.asyncio
    async def test_format_assembled_payload_includes_project_root(self):
        """Assembled-payload branch emits 'Use project_root=...' when project_root is set."""
        stage = make_consolidator(project_root='/home/leo/src/test_proj')

        # Set assembled_payload to trigger the ContextAssembler branch
        stage.assembled_payload = AssembledPayload(
            events=[],
            context_items={},
        )

        watermark = Watermark(project_id='test_project')
        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert 'Use project_root="/home/leo/src/test_proj"' in result, (
            '_format_assembled_payload should emit project_root directive when project_root is set'
        )
        assert result.rstrip().endswith(
            'Use project_root="/home/leo/src/test_proj" for tasks scoped to this project.'
        ), 'project_root directive should be the last line of the payload'
        assert result.count('Use project_root=') == 1, (
            'project_root directive should appear exactly once in the payload'
        )


# ---------------------------------------------------------------------------
# Task 2552: pin that _assemble_remediation_payload includes the project_root
# directive — it was the third Stage-1 payload builder, missed when task 2150
# hardened the other two. The legacy time-windowed assemble_payload branch and
# the assembled-path _format_assembled_payload branch already have dedicated
# coverage above (TestStage1PayloadThreadsProjectRootLegacy /
# ...Assembled) — no need to duplicate those here (reviewer finding, amendment
# pass round 1).
#
# POINTER (task 4708): this is a per-builder RENDERING pin, kept on purpose. Do
# NOT clone it for a new section — add the section to
# MemoryConsolidator.REQUIRED_SECTIONS, which covers every payload builder at
# once and is enforced by tests/reconciliation/test_stage1_payload_section_parity.py.
# (The project_root directive itself is deliberately NOT in that registry: it
# carries no absence-inference in any prompt, so this class remains its coverage.)
# ---------------------------------------------------------------------------


class TestStage1RemediationPayloadIncludesProjectRootDirective:
    """_assemble_remediation_payload includes the project_root directive
    emitted by ``_build_project_root_directive``.

    Covers only the remediation payload (``_assemble_remediation_payload``,
    reached via ``assemble_payload`` when ``remediation_findings`` is set) —
    the gap task 2150 missed. The other two Stage-1 payload builders (legacy
    ``assemble_payload`` and ``_format_assembled_payload``) are already
    covered by ``TestStage1PayloadThreadsProjectRootLegacy`` and
    ``TestStage1PayloadThreadsProjectRootAssembled`` above — task 2552.
    """

    _EXPECTED_ROOT = '/home/leo/src/test_proj'
    _DIRECTIVE = f'Use project_root="{_EXPECTED_ROOT}" for tasks scoped to this project.'

    @pytest.mark.asyncio
    async def test_remediation_payload_includes_directive(self):
        stage = make_consolidator(project_root=self._EXPECTED_ROOT)
        stage.remediation_findings = []
        watermark = Watermark(project_id='test_project')

        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert self._DIRECTIVE in result, (
            '_assemble_remediation_payload must include the project_root directive '
            '(task 2552 regression: it was the third builder missed by task 2150)'
        )
        assert result.rstrip().endswith(self._DIRECTIVE), (
            'project_root directive should be the last line of the remediation payload'
        )
        assert result.count('Use project_root=') == 1, (
            'project_root directive should appear exactly once in the remediation payload'
        )


# ---------------------------------------------------------------------------
# project_root omitted when empty — REMOVED (task 2146 / recon-project-scope PRD).
#
# The former class TestStage1PayloadOmitsProjectRootWhenUnset pinned a scenario
# (a stage constructed with project_root='') that ProjectScope (task α, task
# 2144) now makes unconstructable: __post_init__ calls require_project_root(''),
# which raises InputValidationError. Task β deleted the BaseStage '' defaults, so
# no legitimate construction can yield a falsy self.project_root anywhere. The
# defensive `if not self.project_root:` guard in memory_consolidator's
# _build_project_root_directive (and the parallel guard in
# reconciliation/live_workflow_section.py::render_live_workflow_section) is now
# dead code; task γ (task 2147) owns any
# cleanup of those branches. These tests exercised an impossible state and are
# deleted rather than migrated.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Task 2229 (W5-λ): deterministic Python cycle-summary write to the recon
# ledger (PRD plans/recon-reliability-prd.md §10, boundary test D1).
#
# Supersedes the former task-1574/1590 CSPRNG summary_nonce injection tests
# (TestStage1PayloadSummaryNonce, deleted here): MemoryConsolidator.run() now
# calls write_cycle_summary in place of the old pretrim_summary_pool call
# plus the verify_cycle_summary_written / reconstruct_cycle_summary_stub
# self-heal chain, and assemble_payload() / _format_assembled_payload() no
# longer inject a nonce section for the LLM to prepend.
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorDeterministicCycleSummaryWrite:
    """MemoryConsolidator.run() writes the authoritative per-cycle
    ``cycle_summary`` directly via the deterministic ``write_cycle_summary``
    helper (task 2229 W5-λ, PRD plans/recon-reliability-prd.md §10, boundary
    test D1) — no LLM turn, no nonce, no verify/reconstruct self-heal.

    RED until step-08 rewires ``run()`` to call ``write_cycle_summary`` in
    place of the ``pretrim_summary_pool`` call plus the
    ``verify_cycle_summary_written`` / ``reconstruct_cycle_summary_stub``
    self-heal chain, and strips the nonce injection from
    ``assemble_payload()`` / ``_format_assembled_payload()`` and the Stage 1
    system prompt.
    """

    @pytest_asyncio.fixture
    async def ledger_store(self, tmp_path):
        from fused_memory.reconciliation.recon_ledger import ReconLedgerStore

        s = ReconLedgerStore(tmp_path / 'reconciliation.db')
        await s.initialize()
        yield s
        await s.close()

    def _base_report(self) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime(2026, 7, 10, 11, 0, 0, tzinfo=UTC),
            completed_at=datetime(2026, 7, 10, 11, 5, 0, tzinfo=UTC),
            items_flagged=[],
            stats={},
            llm_calls=2,
            tokens_used=500,
        )

    async def _run_stage(
        self, ledger_store, run_id: str, *, remediation: bool = False,
    ) -> StageReport:
        stage = make_consolidator(project_root='/tmp/reify')
        stage.memory.recon_ledger = ledger_store
        if remediation:
            stage.remediation_findings = [{'description': 'fix this'}]

        watermark = Watermark(project_id='test_project')
        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=self._base_report())):
            return await stage.run(
                events=[], watermark=watermark, prior_reports=[], run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_run_writes_one_authoritative_ledger_row(self, ledger_store):
        """Exactly one cycle_summary ledger row exists for (stage=
        'memory_consolidator', run_id) after run(), written from the report
        Python derives — not an LLM-authored Mem0 write."""
        run_id = 'run-d1-stage1'

        await self._run_stage(ledger_store, run_id)

        record = await ledger_store.get_by_identity(
            'test_project', 'cycle_summary', flag_type='memory_consolidator', run_id=run_id,
        )
        assert record is not None
        assert record.record_kind == 'cycle_summary'
        assert record.task_id == ''
        assert record.flag_type == 'memory_consolidator'
        assert record.run_id == run_id
        assert record.state == 'active'

    @pytest.mark.asyncio
    async def test_run_sets_cycle_summary_ledger_written_stat(self, ledger_store):
        report = await self._run_stage(ledger_store, 'run-d1-stat')

        # Renamed from 'stage1_cycle_summary_written' (reviewer finding
        # observability, task 2229 amendment pass round 2) — the key now
        # makes explicit that it tracks the authoritative ledger write only,
        # not the best-effort Mem0 mirror (see write_cycle_summary's
        # docstring "Returns" section).
        assert report.stats.get('stage1_cycle_summary_ledger_written') == 1

    @pytest.mark.asyncio
    async def test_retired_verify_reconstruct_stats_absent(self, ledger_store):
        report = await self._run_stage(ledger_store, 'run-d1-retired-stats')

        for retired_key in (
            'stage1_cycle_summary_verified_count',
            'stage1_cycle_summary_reconstructed',
            'stage1_cycle_summary_pool_trimmed',
        ):
            assert retired_key not in report.stats, (
                f'{retired_key!r} is retired LLM self-heal telemetry (task 2229 '
                'W5-λ) and must no longer be set by run().'
            )

    @pytest.mark.asyncio
    async def test_remediation_run_writes_no_cycle_summary_row(self, ledger_store):
        """Remediation passes never asked for a cycle_summary before this
        task, and must continue not writing one — self-healing there would
        fabricate a spurious cycle_summary every remediation pass (the
        remediation payload never asks the LLM for one either)."""
        run_id = 'run-d1-remediation'

        await self._run_stage(ledger_store, run_id, remediation=True)

        record = await ledger_store.get_by_identity(
            'test_project', 'cycle_summary', flag_type='memory_consolidator', run_id=run_id,
        )
        assert record is None, (
            'Remediation-pass run() must not write a cycle_summary ledger row.'
        )

    @pytest.mark.asyncio
    async def test_payload_has_no_nonce_text(self):
        """assemble_payload() no longer injects the '### Per-Cycle Summary
        Nonce' section or a 'summary_nonce'/'retry_nonce' line — Python owns
        the per-cycle summary write now, so there is nothing for the LLM to
        prepend a dedup-defeating nonce to."""
        stage = make_consolidator(project_root='/tmp/reify')
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload([], watermark, [])

        for forbidden in ('### Per-Cycle Summary Nonce', 'summary_nonce', 'retry_nonce'):
            assert forbidden not in payload, (
                f'assemble_payload() must not contain {forbidden!r} (task 2229 W5-λ).'
            )

    def test_system_prompt_uniqueness_directive_removed(self):
        """The Stage 1 system prompt no longer instructs the LLM to write a
        nonce'd per-cycle summary — the directive block is fully deleted, not
        merely made optional."""
        from fused_memory.reconciliation.prompts.stage1 import STAGE1_SYSTEM_PROMPT

        assert '**Per-Cycle Summary Uniqueness**' not in STAGE1_SYSTEM_PROMPT, (
            "The 'Per-Cycle Summary Uniqueness' directive must be deleted "
            '(task 2229 W5-λ) — Python writes the per-cycle summary '
            'deterministically now.'
        )
        assert '### Per-Cycle Summary Nonce' not in STAGE1_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Task 2440: module-level `write_stage1_cycle_summary` helper — extracted
# from the inline write_cycle_summary(...) call in MemoryConsolidator.run()
# (task 2229 W5-λ) so the Stage-1 pool constants (recon_pool, cap,
# trim_source, stage) bind in exactly one place, shared by both the in-stage
# fast-path write and the harness-level raise-path backstop (task 2440).
#
# RED — the helper does not exist yet.
# ---------------------------------------------------------------------------


class TestWriteStage1CycleSummaryHelper:
    """`write_stage1_cycle_summary` writes the authoritative ledger row and
    binds the Stage-1 recon_pool/cap/trim_source/stage constants — parity
    with TestMemoryConsolidatorDeterministicCycleSummaryWrite's in-stage
    coverage above, but exercising the extracted helper directly."""

    @pytest_asyncio.fixture
    async def ledger_store(self, tmp_path):
        from fused_memory.reconciliation.recon_ledger import ReconLedgerStore

        s = ReconLedgerStore(tmp_path / 'reconciliation.db')
        await s.initialize()
        yield s
        await s.close()

    def _report(self) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime(2026, 7, 11, 11, 0, 0, tzinfo=UTC),
            completed_at=datetime(2026, 7, 11, 11, 5, 0, tzinfo=UTC),
            items_flagged=[],
            stats={},
            llm_calls=2,
            tokens_used=500,
        )

    @pytest.mark.asyncio
    async def test_writes_one_ledger_row_and_binds_stage1_pool(self, ledger_store):
        from fused_memory.reconciliation.stages.memory_consolidator import (
            write_stage1_cycle_summary,
        )

        memory_service = AsyncMock()
        memory_service.recon_ledger = ledger_store
        memory_service.get_memories_by_metadata = AsyncMock(return_value=[])

        run_id = 'run-helper-stage1'
        report = self._report()

        written = await write_stage1_cycle_summary(
            memory_service, 'test_project', report, run_id,
        )

        assert written is True

        record = await ledger_store.get_by_identity(
            'test_project', 'cycle_summary', flag_type='memory_consolidator', run_id=run_id,
        )
        assert record is not None
        assert record.record_kind == 'cycle_summary'
        assert record.flag_type == 'memory_consolidator'
        assert record.task_id == ''
        assert record.run_id == run_id

        # Binds the Stage-1 pool constants: the best-effort Mem0 mirror write
        # tags metadata.stage with Stage 1's own stage identifier.
        memory_service.add_system_record.assert_awaited_once()
        assert memory_service.add_system_record.call_args.kwargs['metadata']['stage'] == (
            'memory_consolidator'
        )


# ---------------------------------------------------------------------------
# A7b: harness._escalate fingerprint stamping + dedup routing
# ---------------------------------------------------------------------------


def _make_dedup_harness(tmp_path: Path, queue_subdir: str = 'recon_esc'):
    """Build a minimal ReconciliationHarness wired to a real EscalationQueue.

    Uses mocked memory/journal/event_buffer so _escalate can be exercised
    without any I/O other than the queue filesystem writes under tmp_path.
    """
    from escalation.queue import EscalationQueue

    queue_dir = tmp_path / queue_subdir
    harness = make_harness(
        journal=MagicMock(),
        event_buffer=MagicMock(),
        memory_service=AsyncMock(),
        taskmaster=None,
        # No Judge: it would need a real journal to initialise.
        config=make_harness_config(judge_enabled=False),
        known_projects={},
        escalation_queue=EscalationQueue(queue_dir),
    )
    return harness, queue_dir


class TestReconEscalationDedup:
    """A7b: harness._escalate stamps dedupe_fingerprint and routes through submit_or_dedupe."""

    # ── Step 1: fingerprint stamping ────────────────────────────────────

    def test_escalate_stamps_finding_fingerprint(self, tmp_path):
        """_escalate with finding= kwarg stamps dedupe_fingerprint on the Escalation.

        RED before impl: _escalate has no finding param and never sets dedupe_fingerprint.
        """
        from escalation.dedupe import compute_content_fingerprint

        harness, queue_dir = _make_dedup_harness(tmp_path)

        finding = {
            'category': 'missing_knowledge',
            'affected_ids': ['452'],
            'description': 'Task 452 lacks completion summary',
            'actionable': False,
            'severity': 'minor',
        }

        harness._escalate(
            'recon_integrity_issue',
            run_id='abcd1234',
            summary='Non-actionable integrity finding: missing knowledge for task 452',
            detail='...',
            finding=finding,
        )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1, f'Expected 1 pending file, got {len(files)}'

        data = json.loads(files[0].read_text())
        expected_fp = compute_content_fingerprint(
            'recon_integrity_issue',
            'missing_knowledge',
            ['452'],
            'Task 452 lacks completion summary',
        )
        assert data['dedupe_fingerprint'] == expected_fp, (
            f"dedupe_fingerprint mismatch: got {data.get('dedupe_fingerprint')!r}, "
            f"expected {expected_fp!r}"
        )

    # ── Step 3: dedup folding on recurrence ─────────────────────────────

    def test_recurring_finding_folds_into_one_parent(self, tmp_path):
        """Calling _escalate 3x with the same finding produces 1 file with dedupe_count==2.

        RED before impl: queue.submit() does not fold duplicates, so 3 files are created.
        """
        harness, queue_dir = _make_dedup_harness(tmp_path)

        finding = {
            'category': 'missing_knowledge',
            'affected_ids': ['452'],
            'description': 'Task 452 lacks completion summary',
        }

        for _ in range(3):
            harness._escalate(
                'recon_integrity_issue',
                run_id='aaaa0001',
                summary='Non-actionable integrity finding: missing knowledge for task 452',
                finding=finding,
            )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1, (
            f'Expected 1 pending file (deduped), got {len(files)}'
        )

        data = json.loads(files[0].read_text())
        assert data['dedupe_count'] == 2, (
            f"Expected dedupe_count==2 (2 children folded), got {data['dedupe_count']}"
        )

    def test_distinct_findings_stay_distinct(self, tmp_path):
        """Two calls with DIFFERENT affected_ids produce 2 separate files (not folded).

        Remains GREEN after impl: distinct fingerprints → no dedup parent → 2 submits.
        """
        harness, queue_dir = _make_dedup_harness(tmp_path)

        harness._escalate(
            'recon_integrity_issue',
            run_id='bbbb0001',
            summary='Non-actionable integrity finding: missing knowledge for task 452',
            finding={
                'category': 'missing_knowledge',
                'affected_ids': ['452'],
                'description': 'Task 452 lacks completion summary',
            },
        )
        harness._escalate(
            'recon_integrity_issue',
            run_id='bbbb0002',
            summary='Non-actionable integrity finding: missing knowledge for task 361',
            finding={
                'category': 'missing_knowledge',
                'affected_ids': ['361'],
                'description': 'Task 361 lacks completion summary',
            },
        )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 2, (
            f'Expected 2 distinct pending files, got {len(files)}'
        )

    # ── Step 5: non-finding categories fold on summary ──────────────────

    @pytest.mark.parametrize('category', [
        # Three non-finding-only categories plus recon_integrity_issue (which has
        # finding-aware paths but also except-arm paths called WITHOUT a finding,
        # e.g. "Remediation orchestration failed" and "Remediation pass failed").
        # All four must fold on summary when finding=None.
        'recon_failure',
        'recon_stale_run',
        'recon_backlog_overflow',
        'recon_integrity_issue',
    ])
    def test_non_finding_categories_dedup_on_summary(self, tmp_path, category):
        """Non-finding recon categories fold identical summaries and keep distinct ones.

        Two calls with the same summary → 1 file with dedupe_count==1.
        One more call with a different summary → 2 files total.

        Verifies that _RECON_DEDUP_CONFIG covers all four recon categories and
        the summary-fallback branch in _escalate is wired correctly.
        """
        harness, queue_dir = _make_dedup_harness(tmp_path)

        repeated_summary = 'Stage memory_consolidator failed: timeout'

        # Two identical summary calls → should fold to 1 parent
        harness._escalate(category, run_id='aaaa1111', summary=repeated_summary, detail='')
        harness._escalate(category, run_id='aaaa1112', summary=repeated_summary, detail='')

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1, (
            f'[{category}] Expected 1 pending file after 2 identical-summary calls, '
            f'got {len(files)}'
        )
        data = json.loads(files[0].read_text())
        assert data['dedupe_count'] == 1, (
            f'[{category}] Expected dedupe_count==1, got {data["dedupe_count"]}'
        )

        # A third call with a DIFFERENT summary → should stay distinct (2 files)
        harness._escalate(
            category, run_id='aaaa1113',
            summary='Stage task_knowledge_sync failed: timeout',
            detail='',
        )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 2, (
            f'[{category}] Expected 2 pending files after distinct-summary call, '
            f'got {len(files)}'
        )

    # ── Step 7: call-site threading in _maybe_remediate / _run_remediation_pass ─

    @pytest.mark.asyncio
    async def test_maybe_remediate_passes_finding_to_escalate(self, tmp_path):
        """Non-actionable findings in _maybe_remediate are logged, NOT escalated.

        Per Task 1512 / plans/afk-A7-recon-closure.md: non-actionable findings
        are forward-fed into the next cycle and emitted as structured log records.
        They must NOT be placed in the escalation queue — escalating them is a
        category error since the only human action ('accept as known') is achieved
        by not filing.
        """
        from datetime import UTC, datetime

        from fused_memory.models.reconciliation import (
            ReconciliationRun,
            RunStatus,
            RunType,
        )
        from fused_memory.reconciliation.harness import TierConfig

        harness, queue_dir = _make_dedup_harness(tmp_path)

        finding = {
            'category': 'memory_stale',
            'affected_ids': ['m1'],
            'description': 'd1',
            'actionable': False,
            'severity': 'minor',
        }
        parent_run = ReconciliationRun(
            id='parent-run-id',
            project_id='test_project',
            run_type=RunType.full,
            trigger_reason='buffer',
            started_at=datetime.now(UTC),
            events_processed=0,
            status=RunStatus.running,
            stage_reports={'integrity_check': {'items_flagged': [finding]}},
        )

        await harness._maybe_remediate(
            'test_project', 'parent-run-id', parent_run,
            TierConfig(), scope=make_scope('test_project', '/tmp/x'),
        )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 0, (
            f'Non-actionable findings must NOT be escalated (Task 1512 design: '
            f'they are logged/forward-fed instead); got {len(files)} file(s)'
        )

    # ── Step 9: regression guard — harness never resolves its own escalations ──

    def test_harness_never_resolves_its_own_escalations(self, tmp_path):
        """Harness must never call EscalationQueue.resolve() — watcher is sole closer.

        Pins the watcher-is-sole-closer contract from plans/afk-A7-recon-closure.md.
        Already-passing behaviourally; exists as a regression guard so any future
        accidental resolve() call in _escalate is caught immediately.
        """
        from unittest.mock import patch

        from escalation.queue import EscalationQueue

        harness, queue_dir = _make_dedup_harness(tmp_path)

        sentinel_called = []

        def _never_resolve(*args, **kwargs):
            sentinel_called.append(('resolve', args, kwargs))
            raise AssertionError(
                'ReconciliationHarness must never call EscalationQueue.resolve() — '
                'the escalation-watcher session is the sole closer '
                '(plans/afk-A7-recon-closure.md)'
            )

        with patch.object(EscalationQueue, 'resolve', side_effect=_never_resolve):
            # Simulate all four _escalate categories used by the harness:
            # (a) recon_stale_run — _recover_stale_runs path
            harness._escalate('recon_stale_run', 'run1111', 'Run stale (>300s), recovered')
            # (b) recon_failure — run_full_cycle except arm
            harness._escalate('recon_failure', 'run2222', 'Stage s1 failed: timeout')
            # (c) recon_integrity_issue with finding — _maybe_remediate non-actionable loop
            harness._escalate(
                'recon_integrity_issue', 'run3333',
                'Non-actionable integrity finding: task 452 stale',
                finding={'category': 'knowledge_stale', 'affected_ids': ['452'], 'description': 'x'},
            )
            # (d) recon_integrity_issue without finding — _maybe_remediate except arm
            harness._escalate('recon_integrity_issue', 'run4444', 'Remediation orchestration failed: err')
            # (e) recon_backlog_overflow — BacklogIterator except arm
            harness._escalate('recon_backlog_overflow', 'run5555', 'Backlog chunk 1 failed: oom')

        # resolve must never have been invoked
        assert sentinel_called == [], (
            f'EscalationQueue.resolve() was unexpectedly called: {sentinel_called}'
        )

        # All submitted escalations must still be pending (not resolved/archived)
        files = list(queue_dir.glob('esc-*.json'))
        assert files, 'Expected at least one pending escalation after all _escalate calls'
        for f in files:
            data = json.loads(f.read_text())
            assert data['status'] == 'pending', (
                f'{f.name}: expected status=pending, got {data["status"]!r}'
            )

    # ── Amendment 3: severity promotion on fold ─────────────────────────

    def test_severity_promoted_to_max_on_fold(self, tmp_path):
        """Folding a 'blocking' child into an 'info' parent promotes parent severity.

        Documents the attach_dedupe_child / _max_severity contract so that any
        future refactor that breaks severity promotion is caught immediately.
        The watcher (port 8103) reads parent.severity for triage — a blocking
        recurrence must remain visible even if the parent was filed at 'info'.

        Note: _escalate maps recon_integrity_issue → 'info' and recon_failure →
        'blocking' consistently, so different severities for the same fingerprint
        cannot arise via _escalate alone (same category ⇒ same fingerprint ⇒
        same severity slot).  This test exercises the promotion path directly via
        submit_or_dedupe so the _max_severity contract is pinned regardless of
        how _escalate's severity mapping may evolve.
        """
        from escalation.dedupe import (
            DedupeConfig,
            compute_content_fingerprint,
            content_fingerprint_key,
            submit_or_dedupe,
        )
        from escalation.models import Escalation
        from escalation.queue import EscalationQueue

        queue_dir = tmp_path / 'sev_test'
        queue = EscalationQueue(queue_dir)
        cfg = DedupeConfig(
            infra_dedupe_enabled=True,
            infra_dedupe_window_secs=float('inf'),
            infra_dedupe_categories=('recon_integrity_issue',),
            key_fn=content_fingerprint_key,
        )
        fp = compute_content_fingerprint('recon_integrity_issue', 'stale_k', ['t1'], '')

        # First submission: 'info' severity → becomes the parent.
        esc1 = Escalation(
            id=queue.make_id('sev-parent'),
            task_id='sev-parent',
            agent_role='test',
            severity='info',
            category='recon_integrity_issue',
            summary='stale_k for t1',
            dedupe_fingerprint=fp,
        )
        submit_or_dedupe(queue, esc1, cfg)

        # Second submission: 'blocking' severity → folds into parent, promoting severity.
        esc2 = Escalation(
            id=queue.make_id('sev-child'),
            task_id='sev-child',
            agent_role='test',
            severity='blocking',
            category='recon_integrity_issue',
            summary='stale_k for t1',
            dedupe_fingerprint=fp,
        )
        submit_or_dedupe(queue, esc2, cfg)

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1, f'Expected 1 file (folded), got {len(files)}'
        data = json.loads(files[0].read_text())
        assert data['severity'] == 'blocking', (
            f'Expected severity promoted to "blocking", got {data["severity"]!r}. '
            'attach_dedupe_child must call _max_severity() so the parent always '
            'reflects the highest-urgency signal across all folded occurrences.'
        )
        assert data['dedupe_count'] == 1, (
            f'Expected dedupe_count==1 (one child folded), got {data["dedupe_count"]}'
        )

    # ── Amendment 4: producer/consumer contract for fingerprint key ──────

    def test_content_fingerprint_key_matches_dedupe_fingerprint(self, tmp_path):
        """content_fingerprint_key(esc) == esc.dedupe_fingerprint — producer/consumer contract.

        Guards against future divergence where the watcher re-hashes independently
        and starts treating the same finding as distinct (causing dedupe_count to
        rise while separate files reopen for the same finding).

        The watcher uses content_fingerprint_key to find the dedup parent.
        The harness stamps esc.dedupe_fingerprint via compute_content_fingerprint.
        Both must agree on identity — this test pins that invariant end-to-end
        by reading a real escalation off disk and asserting the key function
        returns its stored fingerprint.
        """
        from escalation.dedupe import (
            compute_content_fingerprint,
            content_fingerprint_key,
        )
        from escalation.models import Escalation

        harness, queue_dir = _make_dedup_harness(tmp_path)

        harness._escalate(
            'recon_integrity_issue',
            run_id='contract-run',
            summary='Contract test finding',
            finding={
                'category': 'contract_cat',
                'affected_ids': ['id1'],
                'description': 'desc contract',
            },
        )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1
        esc = Escalation.from_json(files[0].read_text())

        # The key the watcher uses must equal the producer-stamped fingerprint.
        assert content_fingerprint_key(esc) == esc.dedupe_fingerprint, (
            'content_fingerprint_key(esc) diverges from esc.dedupe_fingerprint — '
            'producer (harness._escalate) and consumer (watcher find_dedupe_parent) '
            'use different identity paths, which would cause dedup to silently break.'
        )
        expected_fp = compute_content_fingerprint(
            'recon_integrity_issue', 'contract_cat', ['id1'], 'desc contract',
        )
        assert esc.dedupe_fingerprint == expected_fp, (
            f'Fingerprint mismatch: stored {esc.dedupe_fingerprint!r}, '
            f'expected {expected_fp!r}'
        )

    @pytest.mark.asyncio
    async def test_remediation_residue_passes_finding_to_escalate(self, tmp_path):
        """_run_remediation_pass residue loop uses finding-based fingerprint.

        When an actionable residue finding persists after remediation (persistence
        count >= threshold), _escalate is called with finding= so the fingerprint
        is keyed on finding identity rather than a summary hash.
        """
        from datetime import UTC, datetime
        from unittest.mock import AsyncMock as AM

        from escalation.dedupe import compute_content_fingerprint

        from fused_memory.models.reconciliation import StageId, StageReport
        from fused_memory.reconciliation.harness import TierConfig

        harness, queue_dir = _make_dedup_harness(tmp_path)
        # Override journal with AsyncMock so start_run/complete_run/etc. are awaitable
        harness.journal = AM()
        harness.journal.get_watermark = AM(return_value=None)
        harness.journal.write_journal = AM()
        # Make instance_id a plain string (ReconciliationRun expects str | None)
        harness.buffer.instance_id = 'test-instance'

        residue_finding = {
            'category': 'knowledge_stale',
            'affected_ids': ['t99'],
            'description': 'Task 99 stale after remediation',
            'actionable': True,  # must be actionable to reach the escalation path
        }
        now = datetime.now(UTC)

        # Use real stage instances (to pass isinstance checks in _run_remediation_pass)
        # with their run() methods patched to return quickly.
        stages = harness._make_stages(make_scope('test_project', '/tmp/x'))
        stages[0].run = AM(return_value=StageReport(
            stage=StageId.memory_consolidator, started_at=now, completed_at=now,
        ))
        stages[1].run = AM(return_value=StageReport(
            stage=StageId.task_knowledge_sync, started_at=now, completed_at=now,
        ))
        stages[2].run = AM(return_value=StageReport(
            stage=StageId.integrity_check, started_at=now, completed_at=now,
            items_flagged=[residue_finding],
        ))
        harness._make_stages = lambda scope: stages

        # Mock _finding_persistence_count to return the threshold value (4) so
        # the escalation gate fires without needing a real journal history.
        with patch.object(
            harness, '_finding_persistence_count', new=AM(return_value=4),
        ):
            await harness._run_remediation_pass(
                'test_project', 'parent-run-id',
                findings=[{
                    'category': 'missing_knowledge', 'affected_ids': ['t1'],
                    'description': 'trigger finding', 'actionable': True,
                }],
                tier=TierConfig(),
                scope=make_scope('test_project', '/tmp/x'),
                filtered_task_tree=MagicMock(),  # pre-supply to skip _fetch_filtered_task_tree
            )

        files = list(queue_dir.glob('esc-*.json'))
        assert len(files) == 1, f'Expected 1 residue escalation, got {len(files)}'

        data = json.loads(files[0].read_text())
        expected_fp = compute_content_fingerprint(
            'recon_integrity_issue', 'knowledge_stale', ['t99'],
            'Task 99 stale after remediation',
        )
        assert data['dedupe_fingerprint'] == expected_fp, (
            f'Expected finding-based fingerprint {expected_fp!r}, '
            f'got {data.get("dedupe_fingerprint")!r} (likely summary-based before impl)'
        )


# ---------------------------------------------------------------------------
# Step-11: MemoryConsolidator.run() wiring — deletion guard + census check
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorRunWiring:
    """MemoryConsolidator.run() must:

    (a) pipe items_flagged through filter_false_absence_flags after dedup_flags,
        dropping absence-type flags whose tasks are confirmed PRESENT (fail-closed
        guard against phantom-task false positives), and
    (b) detect census inconsistency from this cycle's events and set
        report.stats['task_tree_census_inconsistent'] when events reference task IDs
        that exceed the census max from filtered_task_tree.

    RED until step-12 wires filter_false_absence_flags and detect_census_inconsistency
    into MemoryConsolidator.run().
    """

    @pytest.mark.asyncio
    async def test_false_absence_flag_dropped_for_present_task(self):
        """Absence-type flag for a PRESENT task must be dropped from items_flagged.

        Simulates the main fix: a 'task_absent' flag emitted by Stage 1 for task 3438,
        but get_task returns a real record -> filter_false_absence_flags drops the flag.
        A non-absence flag for the same task must survive unchanged.

        RED before step-12: filter_false_absence_flags is not called, so the
        absence flag remains in items_flagged.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        # get_task returns a present record — task is real, not absent
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_task.return_value = {'id': '3438', 'title': 'real task 3438'}  # type: ignore[union-attr]

        absence_flag = {
            'task_id': '3438',
            'flag_type': 'task_absent',
            'description': 'Task 3438 not found in task tree — may be phantom',
        }
        normal_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }
        all_flags = [absence_flag, normal_flag]

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(all_flags),
            stats={},
        )
        # dedup_flags passes all flags through unchanged
        dedup_mock = AsyncMock(return_value=list(all_flags))

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-a',
            )

        flag_types = [f.get('flag_type') for f in report.items_flagged]
        assert 'task_absent' not in flag_types, (
            "filter_false_absence_flags must drop 'task_absent' flags for tasks that "
            "are PRESENT (get_task returns a real record); "
            f"got items_flagged={report.items_flagged!r}. "
            "RED: filter_false_absence_flags is not yet wired into run()."
        )
        assert 'missing_deliverable' in flag_types, (
            "Non-absence flag 'missing_deliverable' must survive filter_false_absence_flags; "
            f"got items_flagged={report.items_flagged!r}"
        )

    @pytest.mark.asyncio
    async def test_census_inconsistency_detected_from_events(self):
        """Census inconsistency: events referencing task IDs > census max must set stats.

        Sets filtered_task_tree.max_task_id=1515 and passes an event with task_id=3438
        (> 1515). After run(), report.stats['task_tree_census_inconsistent'] must be
        set and contain 3438 (or its count).

        RED before step-12: detect_census_inconsistency is not called, so the stat
        is not set.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(max_task_id=1515, total_count=1515)

        # Event with task_id exceeding the census max
        event_high_id = ReconciliationEvent(
            id='evt-3438',
            type=EventType.task_status_changed,
            source=EventSource.agent,
            project_id='test_project',
            timestamp=datetime.now(UTC),
            payload={'task_id': 3438},
        )
        # Event with task_id within census max — must NOT appear in stat
        event_low_id = ReconciliationEvent(
            id='evt-0012',
            type=EventType.task_created,
            source=EventSource.agent,
            project_id='test_project',
            timestamp=datetime.now(UTC),
            payload={'task_id': 12},
        )

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[event_high_id, event_low_id],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-b',
            )

        assert 'task_tree_census_inconsistent' in report.stats, (
            "run() must set report.stats['task_tree_census_inconsistent'] when events "
            "reference task IDs exceeding the census max (1515 < 3438); "
            f"got stats={report.stats!r}. "
            "RED: detect_census_inconsistency is not yet wired into run()."
        )
        val = report.stats['task_tree_census_inconsistent']
        assert val, (
            f"task_tree_census_inconsistent must be truthy (non-empty); got {val!r}"
        )
        # The offending ID 3438 must be represented; the in-range ID 12 must not
        if isinstance(val, list):
            assert 3438 in val, f"Expected 3438 in census inconsistency list {val!r}"
            assert 12 not in val, f"In-range task 12 must not appear in {val!r}"

    @pytest.mark.asyncio
    async def test_remediation_run_skips_absence_filter(self):
        """Remediation runs (remediation_findings set) skip dedup AND the absence filter.

        The early-return for remediation_findings must fire before filter_false_absence_flags
        is applied, so absence flags are passed through unchanged.

        This test remains GREEN after step-12 as long as the early-return is preserved.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'fix this'}]  # remediation mode
        # get_task must NOT be called at all for remediation runs
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_task.side_effect = AssertionError(  # type: ignore[union-attr]
            'get_task must NOT be called during a remediation run'
        )

        absence_flag = {
            'task_id': '3438',
            'flag_type': 'task_absent',
            'description': 'phantom task',
        }
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[absence_flag],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[absence_flag])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-c',
            )

        # Remediation early-return fires before filter_false_absence_flags —
        # get_task must never be called, and the flag must survive unchanged.
        assert report is not None
        assert report.items_flagged == [absence_flag], (
            "Remediation run must return items_flagged unchanged (early return before "
            f"filter_false_absence_flags); got {report.items_flagged!r}"
        )

    @pytest.mark.asyncio
    async def test_genuine_absence_flag_survives_run(self):
        """Step-16 end-to-end: a genuinely-absent task's flag SURVIVES run().

        Mirrors real sqlite backend behavior: self.taskmaster.get_task RAISES
        TaskmasterError('TASKMASTER_TOOL_ERROR', 'No tasks found for ID(s): 3438')
        on absence (sqlite_task_backend.py:497-499).  The interceptor re-raises
        (middleware/task_interceptor.py:3361-3363).

        After step-17's fix, filter_false_absence_flags normalizes the raised
        exception to {error: str(exc), error_type: typename} and passes it to
        confirm_task_absent, which recognises the not-found phrase and returns
        True → the flag is KEPT (task positively absent).

        RED against current impl: the `except Exception` handler unconditionally
        drops every raise as inconclusive, so the flag is removed from items_flagged
        even though the task is genuinely absent.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        # Simulate real sqlite backend: RAISES not-found on absence
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_task.side_effect = TaskmasterError(  # type: ignore[union-attr]
            'TASKMASTER_TOOL_ERROR', 'No tasks found for ID(s): 3438'
        )

        absence_flag = {
            'task_id': '3438',
            'flag_type': 'task_absent',
            'description': 'Task 3438 not found — genuinely absent',
        }
        all_flags = [absence_flag]

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(all_flags),
            stats={},
        )
        dedup_mock = AsyncMock(return_value=list(all_flags))

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step16',
            )

        flag_types = [f.get('flag_type') for f in report.items_flagged]
        assert 'task_absent' in flag_types, (
            "filter_false_absence_flags must KEEP 'task_absent' flags when get_task "
            "RAISES the not-found TaskmasterError (real sqlite backend behavior for "
            "genuinely absent tasks). "
            f"got items_flagged={report.items_flagged!r}. "
            "RED: current impl's except handler drops ALL raises as inconclusive."
        )

    @pytest.mark.asyncio
    async def test_completion_markers_self_deleted_stat_present_when_zero(self):
        """report.stats['stage1_completion_markers_self_deleted'] is ALWAYS present,
        even when items_flagged contains no completion-marker-annotated flags (== 0).

        RED before step-6: run() does not set this stat at all (task-2312 step-5).
        """
        # project_id='test_project' is already set via the scope passed into
        # make_consolidator (task 2146) — project_id is now a read-only
        # property, so the old post-construction assignment is deleted.
        stage = make_consolidator(project_root='/tmp/reify')

        plain_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[plain_flag],
            stats={},
        )
        # dedup_flags passes the flag through unannotated (no completion marker).
        dedup_mock = AsyncMock(return_value=[plain_flag])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step5-a',
            )

        assert 'stage1_completion_markers_self_deleted' in report.stats, (
            "run() must ALWAYS set report.stats['stage1_completion_markers_self_deleted']; "
            f"got stats={report.stats!r}. "
            "RED: the stat is not yet wired into run()."
        )
        assert report.stats['stage1_completion_markers_self_deleted'] == 0

    @pytest.mark.asyncio
    async def test_completion_markers_self_deleted_stat_counts_annotated_flags(self):
        """report.stats['stage1_completion_markers_self_deleted'] equals the count of
        flags dedup_flags annotated completion_marker_self_deleted=True.

        RED before step-6: run() does not set this stat at all (task-2312 step-5).
        """
        # project_id='test_project' is already set via the scope passed into
        # make_consolidator (task 2146) — project_id is now a read-only
        # property, so the old post-construction assignment is deleted.
        stage = make_consolidator(project_root='/tmp/reify')

        completion_flag = {
            'task_id': '77',
            'flag_type': 'duplicate_flag_marker_cleanup',
            'description': 'cleaned up an orphaned duplicate flag marker',
            'flag_for_stage2': False,
            'completion_marker_self_deleted': True,
            'last_seen_run_id': 'run-step5-b',
        }
        plain_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[completion_flag, plain_flag],
            stats={},
        )
        # dedup_flags returns exactly the annotated flags it would produce for this
        # input — the completion flag self-deleted (annotated), the plain flag untouched.
        dedup_mock = AsyncMock(return_value=[completion_flag, plain_flag])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step5-b',
            )

        assert report.stats.get('stage1_completion_markers_self_deleted') == 1, (
            "Expected exactly 1 completion-marker self-delete counted; "
            f"got stats={report.stats!r}"
        )


# ---------------------------------------------------------------------------
# Step-11 (RED) / step-12 (GREEN): task_count_verification stat wiring
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorTaskCountVerificationWiring:
    """MemoryConsolidator.run() must surface task_count_verification in report.stats.

    step-11 (RED): task_count_verification attribute and stat-wiring don't exist yet.
    step-12 (GREEN): add class attribute + stat block in run().
    """

    @pytest.mark.asyncio
    async def test_task_count_verification_stat_set_when_inconsistent(self):
        """When task_count_verification has consistent=False, report.stats is set and WARNING logged."""
        stage = make_consolidator(project_root='/tmp/reify')

        verification_record = {
            'available': True,
            'consistent': False,
            'done_mismatch': True,
            'total_mismatch': False,
            'authoritative': {'done': 608, 'total': 635},
            'tree': {'done': 600, 'total': 635},
        }
        stage.task_count_verification = verification_record

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-tcv',
            )

        assert 'task_count_verification' in report.stats, (
            "run() must set report.stats['task_count_verification'] when "
            "stage.task_count_verification is set; "
            f"got stats={report.stats!r}"
        )
        assert report.stats['task_count_verification'] == verification_record

    @pytest.mark.asyncio
    async def test_task_count_verification_warning_when_inconsistent(self, caplog):
        """run() logs a WARNING when task_count_verification.consistent is False."""
        import logging

        stage = make_consolidator(project_root='/tmp/reify')
        stage.task_count_verification = {
            'available': True,
            'consistent': False,
            'done_mismatch': True,
            'total_mismatch': False,
            'authoritative': {'done': 608, 'total': 635},
            'tree': {'done': 600, 'total': 635},
        }

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            caplog.at_level(logging.WARNING),
        ):
            await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-tcv-warn',
            )

        assert any(
            r.levelno >= logging.WARNING for r in caplog.records
        ), 'Expected at least one WARNING when task_count_verification.consistent=False'

    @pytest.mark.asyncio
    async def test_task_count_verification_absent_when_none(self):
        """When stage.task_count_verification is None, the key must be absent from report.stats."""
        stage = make_consolidator(project_root='/tmp/reify')
        # Explicitly leave task_count_verification at the default (None)

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step11-tcv-none',
            )

        assert 'task_count_verification' not in report.stats, (
            "When stage.task_count_verification is None, the key must be absent from "
            f"report.stats; got stats={report.stats!r}"
        )


# ---------------------------------------------------------------------------
# Step-13 (RED) / step-14 (GREEN): graphiti_queue_health stat wiring
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorGraphitiQueueHealthWiring:
    """MemoryConsolidator.run() must surface graphiti_queue_health in report.stats.

    step-13 (RED): graphiti_queue_health attribute and stat-wiring don't exist yet.
    step-14 (GREEN): add class attribute + stat block in run().
    """

    @pytest.mark.asyncio
    async def test_graphiti_queue_health_stat_set_when_unhealthy(self):
        """When graphiti_queue_health.healthy=False, report.stats is set."""
        stage = make_consolidator(project_root='/tmp/reify')

        health_record = {
            'dead_count': 2,
            'pending_count': 0,
            'retry_count': 0,
            'oldest_pending_age_seconds': None,
            'healthy': False,
        }
        stage.graphiti_queue_health = health_record

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step13-gqh',
            )

        assert 'graphiti_queue_health' in report.stats, (
            "run() must set report.stats['graphiti_queue_health'] when "
            "stage.graphiti_queue_health is set; "
            f"got stats={report.stats!r}"
        )
        assert report.stats['graphiti_queue_health'] == health_record

    @pytest.mark.asyncio
    async def test_graphiti_queue_health_warning_when_unhealthy(self, caplog):
        """run() logs a WARNING when graphiti_queue_health.healthy=False."""
        import logging

        stage = make_consolidator(project_root='/tmp/reify')
        stage.graphiti_queue_health = {
            'dead_count': 2, 'pending_count': 0, 'retry_count': 0,
            'oldest_pending_age_seconds': None, 'healthy': False,
        }

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            caplog.at_level(logging.WARNING),
        ):
            await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step13-gqh-warn',
            )

        assert any(
            r.levelno >= logging.WARNING for r in caplog.records
        ), 'Expected at least one WARNING when graphiti_queue_health.healthy=False'

    @pytest.mark.asyncio
    async def test_graphiti_queue_health_absent_when_none(self):
        """When stage.graphiti_queue_health is None, the key must be absent from report.stats."""
        stage = make_consolidator(project_root='/tmp/reify')
        # Explicitly leave graphiti_queue_health at the default (None)

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step13-gqh-none',
            )

        assert 'graphiti_queue_health' not in report.stats, (
            "When stage.graphiti_queue_health is None, the key must be absent from "
            f"report.stats; got stats={report.stats!r}"
        )


# ---------------------------------------------------------------------------
# Task 3709 (PRD δ): index_health stat wiring
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorIndexHealthWiring:
    """MemoryConsolidator.run() must surface index_health in report.stats.

    The stage is a SURFACING POINT ONLY — it deliberately does not file the
    escalation (unlike the HOR/gate-backlog path). The startup sweep has no
    stage, so the filing lives in the harness detector both Q3 paths share; a
    stage-resident filer would fork δ into two divergent detectors.

    step-13 (RED): the index_health attribute and stat-wiring don't exist yet.
    step-14 (GREEN): add class attribute + stat block in run().
    """

    def _base_report(self) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

    async def _run(self, stage, run_id: str) -> StageReport:
        dedup_mock = AsyncMock(return_value=[])
        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report())
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_index_health_stat_set_when_unhealthy(self):
        """An unhealthy record is carried into report.stats verbatim."""
        stage = make_consolidator(project_root='/tmp/reify')
        health_record = {
            'healthy': False,
            'missing': [['Entity', 'NODE', 'name', 'RANGE']],
            'unexpected': [],
            'expected_total': 38,
            'actual_total': 37,
        }
        stage.index_health = health_record

        report = await self._run(stage, 'run-3709-ih-unhealthy')

        assert 'index_health' in report.stats, (
            "run() must set report.stats['index_health'] when stage.index_health "
            f'is set; got stats={report.stats!r}'
        )
        assert report.stats['index_health'] == health_record

    @pytest.mark.asyncio
    async def test_index_health_warning_when_unhealthy(self, caplog):
        """run() logs a WARNING naming the project_id, run_id and missing count."""
        import logging

        stage = make_consolidator(project_root='/tmp/reify')
        stage.index_health = {
            'healthy': False,
            'missing': [['Entity', 'NODE', 'name', 'RANGE']],
            'unexpected': [],
            'expected_total': 38,
            'actual_total': 37,
        }

        dedup_mock = AsyncMock(return_value=[])
        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report())
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            caplog.at_level(logging.WARNING),
        ):
            await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3709-ih-warn',
            )

        drift_warnings = [
            r
            for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'index_drift_stage1' in r.getMessage()
        ]
        assert drift_warnings, (
            'Expected a reconciliation.index_drift_stage1 WARNING when '
            'index_health.healthy=False'
        )
        record = drift_warnings[0]
        assert getattr(record, 'missing_count', None) == 1
        assert getattr(record, 'run_id', None) == 'run-3709-ih-warn'
        assert getattr(record, 'project_id', None) is not None

    @pytest.mark.asyncio
    async def test_healthy_record_is_still_surfaced_without_warning(self, caplog):
        """A HEALTHY record must be observable too — ζ's activation check reads it."""
        import logging

        stage = make_consolidator(project_root='/tmp/reify')
        health_record = {
            'healthy': True,
            'missing': [],
            'unexpected': [],
            'expected_total': 38,
            'actual_total': 38,
        }
        stage.index_health = health_record

        dedup_mock = AsyncMock(return_value=[])
        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report())
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            caplog.at_level(logging.WARNING),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3709-ih-healthy',
            )

        assert report.stats['index_health'] == health_record, (
            'ζ verifies activation by reading this record, so the healthy case '
            'must be observable, not just the drifted one'
        )
        assert not [
            r
            for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'index_drift_stage1' in r.getMessage()
        ], 'A healthy graph must not warn'

    @pytest.mark.asyncio
    async def test_index_health_key_absent_when_none(self):
        """None must leave the key ABSENT — never a null a consumer reads as 'fine'."""
        stage = make_consolidator(project_root='/tmp/reify')
        # Explicitly leave index_health at the default (None)

        report = await self._run(stage, 'run-3709-ih-none')

        assert 'index_health' not in report.stats, (
            'When stage.index_health is None the key must be ABSENT — a null '
            'would read as "checked and fine"; got '
            f'stats={report.stats!r}'
        )


# ---------------------------------------------------------------------------
# Tests for task 1938: MemoryConsolidator.run() status_correction_reconciliation
# surfacing
# ---------------------------------------------------------------------------


class TestMemoryConsolidatorStatusCorrectionReconciliationWiring:
    """MemoryConsolidator.run() must surface status_correction_reconciliation
    in report.stats.

    step-17 (RED): status_correction_reconciliation attribute and stat-wiring
        don't exist yet.
    step-18 (GREEN): add class attribute + stat block in run().
    """

    @pytest.mark.asyncio
    async def test_status_correction_reconciliation_stat_set_when_present(self):
        """When stage.status_correction_reconciliation is set, report.stats carries it."""
        stage = make_consolidator(project_root='/tmp/reify')

        reconciliation_record = {
            'superseded': True, 'diverged': True, 'memory_id': 'x',
        }
        stage.status_correction_reconciliation = reconciliation_record

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step17-scr',
            )

        assert 'status_correction_reconciliation' in report.stats, (
            "run() must set report.stats['status_correction_reconciliation'] when "
            "stage.status_correction_reconciliation is set; "
            f"got stats={report.stats!r}"
        )
        assert report.stats['status_correction_reconciliation'] == reconciliation_record

    @pytest.mark.asyncio
    async def test_status_correction_reconciliation_absent_when_none(self):
        """When stage.status_correction_reconciliation is None, the key is absent."""
        stage = make_consolidator(project_root='/tmp/reify')
        # Explicitly leave status_correction_reconciliation at the default (None)

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        dedup_mock = AsyncMock(return_value=[])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-step17-scr-none',
            )

        assert 'status_correction_reconciliation' not in report.stats, (
            "When stage.status_correction_reconciliation is None, the key must be "
            f"absent from report.stats; got stats={report.stats!r}"
        )


# ---------------------------------------------------------------------------
# Step-15 (RED) / step-16 (GREEN): Task Count Census payload section
# ---------------------------------------------------------------------------


class TestStage1PayloadTaskCountCensus:
    """Task Count Census section appears in both payload paths when verification is set.

    step-15 (RED): _build_task_count_census_section does not exist yet.
    step-16 (GREEN): add the helper + wire into both payload methods.
    """

    _CENSUS_HEADER = '### Task Count Census'

    def _make_stage_with_census(self) -> MemoryConsolidator:
        stage = make_consolidator(project_root='/tmp/reify')
        stage.task_count_verification = {
            'available': True,
            'consistent': False,
            'done_mismatch': True,
            'total_mismatch': False,
            'authoritative': {'done': 608, 'total': 635},
            'tree': {'done': 600, 'total': 635},
        }
        return stage

    @pytest.mark.asyncio
    async def test_census_section_in_legacy_assemble_payload(self):
        """assemble_payload (legacy time-windowed path) includes Task Count Census section."""
        stage = self._make_stage_with_census()
        watermark = Watermark(project_id='test_project')

        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert self._CENSUS_HEADER in result, (
            f"assemble_payload must include '{self._CENSUS_HEADER}' when "
            f"task_count_verification is set; got:\n{result!r}"
        )
        # Authoritative counts must appear in the section
        assert '635' in result, 'Authoritative total=635 must appear in the census section'
        assert '608' in result, 'Authoritative done=608 must appear in the census section'
        # Source attribution
        assert 'get_statuses' in result, "'get_statuses' must be named as the source"
        # Divergence note: fixture has consistent=False (tree done=600 vs authoritative done=608)
        assert 'Divergence detected' in result, (
            "Divergence note must appear when consistent=False; got:\n{result!r}"
        )
        assert '600' in result, 'Tree done=600 must appear in the divergence note'

    @pytest.mark.asyncio
    async def test_census_section_in_assembled_payload_path(self):
        """_format_assembled_payload (ContextAssembler path) includes Task Count Census section."""
        stage = self._make_stage_with_census()
        stage.assembled_payload = AssembledPayload(events=[], context_items={})
        watermark = Watermark(project_id='test_project')

        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert self._CENSUS_HEADER in result, (
            f"_format_assembled_payload must include '{self._CENSUS_HEADER}' when "
            f"task_count_verification is set; got:\n{result!r}"
        )
        assert '635' in result, 'Authoritative total=635 must appear in census section'
        assert '608' in result, 'Authoritative done=608 must appear in census section'
        assert 'get_statuses' in result, "'get_statuses' must be named as the source"
        # Divergence note: fixture has consistent=False (tree done=600 vs authoritative done=608)
        assert 'Divergence detected' in result, (
            "Divergence note must appear when consistent=False; got:\n{result!r}"
        )
        assert '600' in result, 'Tree done=600 must appear in the divergence note'

    @pytest.mark.asyncio
    async def test_census_section_absent_when_verification_is_none(self):
        """Census section must be absent when task_count_verification is None."""
        stage = make_consolidator(project_root='/tmp/reify')
        # task_count_verification defaults to None — don't set it
        watermark = Watermark(project_id='test_project')

        result = await stage.assemble_payload(
            events=[], watermark=watermark, prior_reports=[]
        )

        assert self._CENSUS_HEADER not in result, (
            f"Census section must be absent when task_count_verification is None; "
            f"got:\n{result!r}"
        )


# ---------------------------------------------------------------------------
# task-1786 step-3 (RED) / step-4 (GREEN): stale snapshot correction wiring
# ---------------------------------------------------------------------------


class TestStaleCountSnapshotCorrectionWiring:
    """MemoryConsolidator.run() must apply filter_stale_count_snapshot_corrections
    as the FIRST post-processor in items_flagged (before filter_terminal_metadata_flags
    and dedup_flags), and surface
    report.stats['stale_count_snapshot_corrections_dropped'].

    RED until step-4 wires filter_stale_count_snapshot_corrections into run()
    and sets the stat.
    """

    @pytest.mark.asyncio
    async def test_incident_finding_dropped_and_benign_survives(self):
        """The incident snapshot-correction finding is dropped; benign finding survives.

        Seeds base_report.items_flagged with:
        - incident: flag_type='count_snapshot_mismatch', description containing
          the 634/607 → 635/608 correction text (triggers the filter)
        - benign: flag_type='missing_deliverable' (must pass through unchanged)

        After stage.run():
        - incident finding must be absent from report.items_flagged
        - benign finding must be present
        - report.stats['stale_count_snapshot_corrections_dropped'] == 1

        RED: filter_stale_count_snapshot_corrections is not yet wired into
        run() and the stat is unset.
        """
        stage = make_consolidator(project_root='/tmp/reify')

        incident_flag = {
            'task_id': None,
            'flag_type': 'count_snapshot_mismatch',
            'description': (
                'Snapshot edge for autopilot_video reports 634/607 but is off by 1; '
                'should be 635/608 to match the Active Task Tree header.'
            ),
            'suggested_action': 'Correct the snapshot edge to 635/608.',
        }
        benign_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }
        all_flags = [incident_flag, benign_flag]

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(all_flags),
            stats={},
        )
        # dedup_flags passes all flags through unchanged so we can inspect
        # the stale-snapshot filter's effect directly
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-1786-step3',
            )

        flag_types = [f.get('flag_type') for f in report.items_flagged]

        assert 'count_snapshot_mismatch' not in flag_types, (
            "filter_stale_count_snapshot_corrections must drop the incident "
            "'count_snapshot_mismatch' finding (634/607→635/608, delta=1); "
            f"got items_flagged={report.items_flagged!r}. "
            "RED: filter_stale_count_snapshot_corrections is not yet wired into run()."
        )
        assert 'missing_deliverable' in flag_types, (
            "Benign 'missing_deliverable' flag must survive the stale-snapshot filter; "
            f"got items_flagged={report.items_flagged!r}"
        )
        assert report.stats.get('stale_count_snapshot_corrections_dropped') == 1, (
            "run() must set report.stats['stale_count_snapshot_corrections_dropped'] = 1 "
            "when one stale-snapshot-correction finding is dropped; "
            f"got stats={report.stats!r}. "
            "RED: stat not yet surfaced."
        )


# ---------------------------------------------------------------------------
# step-01 (RED) / step-02 (GREEN): assemble_payload fetch degraded tracking
# ---------------------------------------------------------------------------


class TestConsolidatorFetchDegradedSources:
    """assemble_payload must track fetch failures in _fetch_degraded_sources.

    Case A (episodes): when get_episodes raises, a WARNING must be emitted AND
    'episodes' must appear in stage._fetch_degraded_sources.

    Case B (mem0): when mem0.get_all raises, 'mem0' must appear in
    stage._fetch_degraded_sources.

    Case C (status): when get_status raises, a WARNING must be emitted AND
    'status' must appear in stage._fetch_degraded_sources.

    RED until step-02 wires the tracking and logging.
    """

    @pytest.mark.asyncio
    async def test_episode_fetch_failure_logs_warning_and_tracks_degraded_source(
        self, caplog
    ):
        """Case A: get_episodes raises → WARNING emitted AND 'episodes' in _fetch_degraded_sources."""
        import logging

        stage = make_consolidator()
        stage.memory.get_episodes = AsyncMock(side_effect=RuntimeError('graphiti down'))
        watermark = Watermark(project_id='test_project')

        with caplog.at_level(logging.WARNING, logger='fused_memory'):
            await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        # Must emit a WARNING for the episodes fetch failure, with the specific event key
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            'reconciliation.stage1_episodes_fetch_failed' in r.getMessage()
            for r in warnings
        ), (
            "Expected a WARNING log containing 'reconciliation.stage1_episodes_fetch_failed' "
            'when get_episodes raises, got none. '
            'RED: the episodes except is a bare `except Exception: episodes=[]` with no log.'
        )

        # Must track the degraded source
        degraded = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator. '
            'RED: attribute not yet declared.'
        )
        assert 'episodes' in degraded, (
            f"Expected 'episodes' in _fetch_degraded_sources, got: {degraded!r}. "
            "RED: episodes except does not append to _fetch_degraded_sources."
        )

    @pytest.mark.asyncio
    async def test_mem0_fetch_failure_tracks_degraded_source(self):
        """Case B: mem0.get_all raises → 'mem0' in _fetch_degraded_sources.

        NOTE: the mem0 except already emits a WARNING on main (added by a sibling task),
        so the RED driver is solely the missing _fetch_degraded_sources tracking
        (AttributeError or missing 'mem0' entry), not a missing warning.
        """
        stage = make_consolidator()
        stage.memory.mem0.get_all = AsyncMock(side_effect=RuntimeError('mem0 down'))
        watermark = Watermark(project_id='test_project')

        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        degraded = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator. '
            'RED: attribute not yet declared.'
        )
        assert 'mem0' in degraded, (
            f"Expected 'mem0' in _fetch_degraded_sources, got: {degraded!r}. "
            "RED: mem0 except does not append to _fetch_degraded_sources."
        )

    @pytest.mark.asyncio
    async def test_status_fetch_failure_logs_warning_and_tracks_degraded_source(
        self, caplog
    ):
        """Case C: get_status raises → WARNING emitted AND 'status' in _fetch_degraded_sources."""
        import logging

        stage = make_consolidator()
        stage.memory.get_status = AsyncMock(side_effect=RuntimeError('status backend down'))
        watermark = Watermark(project_id='test_project')

        with caplog.at_level(logging.WARNING, logger='fused_memory'):
            await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        # Must emit a WARNING for the status fetch failure, with the specific event key
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            'reconciliation.stage1_status_fetch_failed' in r.getMessage()
            for r in warnings
        ), (
            "Expected a WARNING log containing 'reconciliation.stage1_status_fetch_failed' "
            'when get_status raises, got none. '
            'RED: the store-stats except is a bare `except Exception: status={}` with no log.'
        )

        # Must track the degraded source
        degraded = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator. '
            'RED: attribute not yet declared.'
        )
        assert 'status' in degraded, (
            f"Expected 'status' in _fetch_degraded_sources, got: {degraded!r}. "
            "RED: store-stats except does not append to _fetch_degraded_sources."
        )

    @pytest.mark.asyncio
    async def test_clean_fetch_leaves_degraded_sources_empty(self):
        """When no fetch fails, _fetch_degraded_sources is empty (genuine empty corpus)."""
        stage = make_consolidator()
        watermark = Watermark(project_id='test_project')

        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        degraded = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator.'
        )
        assert degraded == [], (
            f"Expected empty _fetch_degraded_sources on clean fetch, got: {degraded!r}. "
            "Empty list = genuine empty corpus (distinguishable from fetch failure)."
        )

    @pytest.mark.asyncio
    async def test_assembled_path_status_fetch_failure_logs_warning_and_tracks_degraded_source(
        self, caplog
    ):
        """Case D: assembled-payload path, get_status raises → WARNING + 'status' in _fetch_degraded_sources.

        RED on base: _format_assembled_payload has a silent bare-except (no warning, no append).
        """
        import logging

        stage = make_consolidator()
        stage.assembled_payload = AssembledPayload(events=[], context_items={})
        stage.memory.get_status = AsyncMock(side_effect=RuntimeError('status backend down'))
        watermark = Watermark(project_id='test_project')

        with caplog.at_level(logging.WARNING, logger='fused_memory'):
            await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        # Must emit a WARNING for the status fetch failure, with the specific event key
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            'reconciliation.stage1_status_fetch_failed' in r.getMessage()
            for r in warnings
        ), (
            "Expected a WARNING log containing 'reconciliation.stage1_status_fetch_failed' "
            'when get_status raises on assembled path, got none. '
            'RED: _format_assembled_payload has a silent bare-except with no log.'
        )

        # Must track the degraded source
        degraded = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator.'
        )
        assert 'status' in degraded, (
            f"Expected 'status' in _fetch_degraded_sources for assembled path, got: {degraded!r}. "
            "RED: _format_assembled_payload bare-except does not append to _fetch_degraded_sources."
        )

    @pytest.mark.asyncio
    async def test_assembled_path_reset_prevents_degraded_leak_across_runs(self):
        """Reused-instance reset guard: call-1 (failure) tracks 'status'; call-2 (clean) resets to [].

        RED on base: call-1 has no append; also RED on naive-append-without-reset (call-2 leaks).
        This test pins the shared-class-mutable-default subtlety: _fetch_degraded_sources must be
        reset to a fresh instance [] at the top of _format_assembled_payload so reused instances
        never leak stale state from a prior run.
        """
        stage = make_consolidator()
        stage.assembled_payload = AssembledPayload(events=[], context_items={})
        watermark = Watermark(project_id='test_project')

        # Call 1: get_status raises → 'status' should be tracked
        stage.memory.get_status = AsyncMock(side_effect=RuntimeError('status backend down'))
        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])
        degraded_after_call1 = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded_after_call1 is not None, (
            '_fetch_degraded_sources attribute does not exist on MemoryConsolidator.'
        )
        assert 'status' in degraded_after_call1, (
            f"Call 1 (failure): expected 'status' in _fetch_degraded_sources, got: {degraded_after_call1!r}. "
            'RED: _format_assembled_payload does not append to _fetch_degraded_sources on failure.'
        )

        # Call 2: get_status succeeds → _fetch_degraded_sources must be reset to []
        stage.memory.get_status = AsyncMock(return_value={})
        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])
        degraded_after_call2 = getattr(stage, '_fetch_degraded_sources', None)
        assert degraded_after_call2 == [], (
            f"Call 2 (clean): expected _fetch_degraded_sources == [], got: {degraded_after_call2!r}. "
            'RED: _format_assembled_payload does not reset _fetch_degraded_sources before fetches, '
            'leaking stale state from a prior run (shared class-level mutable default).'
        )


# ---------------------------------------------------------------------------
# step-03 (RED) / step-04 (GREEN): run() surfacing stage1_fetch_degraded stat
# ---------------------------------------------------------------------------


class TestConsolidatorRunFetchDegradedStat:
    """MemoryConsolidator.run() must copy _fetch_degraded_sources to
    report.stats['stage1_fetch_degraded'] (empty list = clean, non-empty = failure).

    RED until step-04 adds the copy in run().
    """

    @pytest.mark.asyncio
    async def test_run_surfaces_degraded_episodes_in_stats(self):
        """When episodes fetch fails, report.stats['stage1_fetch_degraded'] == ['episodes']."""
        stage = make_consolidator(project_root='/tmp/test_run_degraded')
        stage.memory.get_episodes = AsyncMock(side_effect=RuntimeError('graphiti down'))

        # Use real assemble_payload (no BaseStage.run mock) — let MemoryConsolidator.run
        # call assemble_payload() internally, then check the stats it surfaces.
        # We need to mock BaseStage.run to capture how run() populates report.stats.
        # Strategy: let the real assemble_payload run (to populate _fetch_degraded_sources),
        # then replace BaseStage.run with a minimal mock that returns a fresh StageReport,
        # then check that MemoryConsolidator.run() copies _fetch_degraded_sources onto it.

        # Pre-populate _fetch_degraded_sources by calling assemble_payload directly first.
        # Then test the run() wiring via the BaseStage.run mock approach.
        watermark = Watermark(project_id='test_project')
        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        # Now run() should copy _fetch_degraded_sources to report.stats
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[],
                watermark=watermark,
                prior_reports=[],
                run_id='run-step03-degraded',
            )

        assert 'stage1_fetch_degraded' in report.stats, (
            "run() must set report.stats['stage1_fetch_degraded']; key is missing. "
            "RED: run() does not yet copy _fetch_degraded_sources to stats."
        )
        assert report.stats['stage1_fetch_degraded'] == ['episodes'], (
            f"Expected report.stats['stage1_fetch_degraded'] == ['episodes'], "
            f"got: {report.stats.get('stage1_fetch_degraded')!r}. "
            "RED: run() does not yet copy _fetch_degraded_sources to stats."
        )

    @pytest.mark.asyncio
    async def test_run_surfaces_empty_degraded_on_clean_fetch(self):
        """When no fetch fails, report.stats['stage1_fetch_degraded'] == []."""
        stage = make_consolidator(project_root='/tmp/test_run_clean')

        watermark = Watermark(project_id='test_project')
        # Clean fetch — no exceptions
        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[],
                watermark=watermark,
                prior_reports=[],
                run_id='run-step03-clean',
            )

        assert report.stats.get('stage1_fetch_degraded') == [], (
            f"Expected report.stats['stage1_fetch_degraded'] == [] on clean fetch, "
            f"got: {report.stats.get('stage1_fetch_degraded')!r}. "
            "RED: stat not yet surfaced by run()."
        )

    @pytest.mark.asyncio
    async def test_run_surfaces_degraded_status_for_assembled_path(self):
        """Assembled-path, get_status raises → report.stats['stage1_fetch_degraded'] == ['status'].

        RED on base: _format_assembled_payload has no append, so _fetch_degraded_sources stays []
        and report.stats['stage1_fetch_degraded'] is [] rather than ['status'].
        Mirrors test_run_surfaces_degraded_episodes_in_stats but for the assembled-payload path.
        """
        stage = make_consolidator(project_root='/tmp/test_run_degraded_assembled')
        stage.assembled_payload = AssembledPayload(events=[], context_items={})
        stage.memory.get_status = AsyncMock(side_effect=RuntimeError('status backend down'))

        watermark = Watermark(project_id='test_project')
        # Pre-populate _fetch_degraded_sources by calling assemble_payload directly.
        # This exercises _format_assembled_payload (the assembled path).
        await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        # Now run() should copy _fetch_degraded_sources to report.stats
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[],
                watermark=watermark,
                prior_reports=[],
                run_id='run-assembled-degraded-status',
            )

        assert 'stage1_fetch_degraded' in report.stats, (
            "run() must set report.stats['stage1_fetch_degraded']; key is missing."
        )
        assert report.stats['stage1_fetch_degraded'] == ['status'], (
            f"Expected report.stats['stage1_fetch_degraded'] == ['status'] for assembled path, "
            f"got: {report.stats.get('stage1_fetch_degraded')!r}. "
            "RED: _format_assembled_payload does not append 'status' to _fetch_degraded_sources."
        )


# ---------------------------------------------------------------------------
# task 5370 (S8-24): Stage 1 reads a failed context fetch as unknown, not empty
# ---------------------------------------------------------------------------


class TestAFailedContextFetchIsUnknownToStage1:
    """INV-11: an event whose context could not be fetched is not an event with none.

    The assembled payload names it, the Stage-1 text says its context is
    unknown, and the run's ``stage1_fetch_degraded`` stat names the source.
    """

    _FAILURE = ContextFetchFailure('ev1', 'task_status_changed', 'RuntimeError: taskmaster down')

    @staticmethod
    def _event() -> ReconciliationEvent:
        return ReconciliationEvent(
            id='ev1',
            type=EventType.task_status_changed,
            source=EventSource.agent,
            project_id='test_project',
            timestamp=datetime.now(UTC),
            payload={'task_id': '42'},
        )

    async def _assemble_and_run(
        self, failures: tuple[ContextFetchFailure, ...],
    ) -> tuple[str, StageReport]:
        stage = make_consolidator(project_root='/tmp/test_ctx_fetch_failed')
        stage.assembled_payload = AssembledPayload(
            events=[self._event()], context_items={}, context_fetch_failures=failures,
        )
        watermark = Watermark(project_id='test_project')
        text = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[], watermark=watermark, prior_reports=[], run_id='run-ctx-fetch',
            )
        return text, report

    @pytest.mark.asyncio
    async def test_the_payload_names_the_event_whose_context_is_unknown(self):
        text, _ = await self._assemble_and_run((self._FAILURE,))

        assert CONTEXT_FETCH_FAILED_HEADING in text
        note = text[text.index(CONTEXT_FETCH_FAILED_HEADING):]
        assert 'ev1' in note
        assert 'task_status_changed' in note
        assert 'RuntimeError' in note

    @pytest.mark.asyncio
    async def test_the_run_reports_event_context_as_degraded(self):
        _, report = await self._assemble_and_run((self._FAILURE,))

        assert 'event_context' in report.stats['stage1_fetch_degraded']

    @pytest.mark.asyncio
    async def test_no_failure_leaves_the_payload_and_stat_unchanged(self):
        text, report = await self._assemble_and_run(())

        assert CONTEXT_FETCH_FAILED_HEADING not in text
        assert 'No related context.' in text
        assert 'event_context' not in report.stats['stage1_fetch_degraded']

    def test_the_renderer_lists_each_failure_and_renders_nothing_without_one(self):
        second = ContextFetchFailure('ev2', 'memory_added', 'TimeoutError: mem0')

        note = format_context_fetch_failures([self._FAILURE, second])

        assert format_context_fetch_failures([]) == ''
        assert CONTEXT_FETCH_FAILED_HEADING in note
        assert '(2)' in note
        assert '[task_status_changed] ev1: RuntimeError: taskmaster down' in note
        assert '[memory_added] ev2: TimeoutError: mem0' in note


# ---------------------------------------------------------------------------
# Task 1977 step-1/step-3: Stage 1 payload renders '### Live-Workflow Signals'
# ---------------------------------------------------------------------------


class TestStage1PayloadLiveWorkflowSignalsSection:
    """assemble_payload() / _format_assembled_payload() render a
    '### Live-Workflow Signals' section when an active task has a live workflow
    (mirrors Stage 2's TestAssemblePayloadLiveWorkflowSignalsSection, task 1655).

    The renderer (render_live_workflow_section) is imported into
    memory_consolidator.py from reconciliation/live_workflow_section.py, so
    tests monkeypatch the detector at its home namespace
    (lws_module.detect_live_workflow) — the same namespace the renderer's
    module-level call resolves against.

    RED until step-2 wires _build_live_workflow_section() into assemble_payload
    (legacy path); the assembled-path cases (test_assembled_path_*) stay RED
    until step-4 additionally wires it into _format_assembled_payload.
    """

    def _make_tree(self, tasks: list[dict]) -> FilteredTaskTree:
        """Build a FilteredTaskTree with the given tasks as active_tasks."""
        return FilteredTaskTree(
            active_tasks=tasks,
            done_tasks=[],
            cancelled_tasks=[],
            done_count=0,
            cancelled_count=0,
            other_count=0,
            total_count=len(tasks),
            max_task_id=max((t.get('id', 0) for t in tasks), default=0),
        )

    # ── legacy (time-windowed) assemble_payload path ────────────────────

    @pytest.mark.asyncio
    async def test_legacy_path_includes_section_for_live_task(self, monkeypatch):
        """Legacy assemble_payload lists the live task id under '### Live-Workflow Signals'."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        live_task_id = '4321'
        not_live_task_id = '100'
        live_task = {'id': int(live_task_id), 'title': 'Live task', 'status': 'in-progress'}
        other_task = {'id': int(not_live_task_id), 'title': 'Other task', 'status': 'blocked'}

        async def _fake_detect(task_id, project_root, **kwargs):
            if str(task_id) == live_task_id:
                return WorkflowLiveness(
                    is_live=True,
                    worktree_registered=True,
                    recent_commit=False,
                    orchestrator_live=False,
                    branch=f'task/{live_task_id}',
                    last_commit_at=None,
                )
            return WorkflowLiveness(
                is_live=False,
                worktree_registered=False,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.filtered_task_tree = self._make_tree([live_task, other_task])
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' in payload, (
            f"Expected '### Live-Workflow Signals' section in payload; "
            f"got snippet:\n{payload[-800:]!r}"
        )
        assert live_task_id in payload, (
            f"Expected live task id {live_task_id!r} listed under Live-Workflow Signals; "
            f"got snippet:\n{payload[-800:]!r}"
        )

    @pytest.mark.asyncio
    async def test_legacy_path_omits_section_when_no_task_live(self, monkeypatch):
        """Section absent when no active task is live (keeps the payload tight)."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        async def _fake_detect(task_id, project_root, **kwargs):
            return WorkflowLiveness(
                is_live=False,
                worktree_registered=False,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.filtered_task_tree = self._make_tree(
            [{'id': 100, 'title': 'Other', 'status': 'blocked'}]
        )
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' not in payload, (
            f"Expected '### Live-Workflow Signals' absent when no task is live; "
            f"got snippet:\n{payload[-800:]!r}"
        )

    # NOTE: the former test_legacy_path_omits_section_when_project_root_empty was
    # removed (task 2146 / recon-project-scope PRD). It constructed a stage with
    # project_root='' — a state ProjectScope (task α) now rejects at construction,
    # so the "omit section when project_root empty" branch is unreachable dead
    # code (task γ owns any cleanup of the guard in render_live_workflow_section).

    @pytest.mark.asyncio
    async def test_legacy_path_omits_section_when_no_filtered_task_tree(self, monkeypatch):
        """Section absent when filtered_task_tree is None (the make_consolidator default)."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        async def _fake_detect(task_id, project_root, **kwargs):
            return WorkflowLiveness(
                is_live=True,
                worktree_registered=True,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        assert stage.filtered_task_tree is None
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' not in payload, (
            f"Expected '### Live-Workflow Signals' absent when filtered_task_tree is None; "
            f"got snippet:\n{payload[-800:]!r}"
        )

    # ── assembled (token-budget) _format_assembled_payload path ─────────

    @pytest.mark.asyncio
    async def test_assembled_path_includes_section_for_live_task(self, monkeypatch):
        """_format_assembled_payload lists the live task id under '### Live-Workflow Signals'.

        Mirrors test_format_assembled_payload_includes_tree_when_set (tests/test_stages.py)
        by calling _format_assembled_payload directly.

        RED after step-2 alone: only assemble_payload's legacy branch is wired; the
        assembled path is a separate method that must be wired independently (step-4).
        """
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        live_task_id = '4321'

        async def _fake_detect(task_id, project_root, **kwargs):
            return WorkflowLiveness(
                is_live=True,
                worktree_registered=True,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{live_task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.filtered_task_tree = self._make_tree(
            [{'id': int(live_task_id), 'title': 'Live task', 'status': 'in-progress'}]
        )
        stage.assembled_payload = AssembledPayload(events=[], context_items={})
        watermark = Watermark(project_id='test_project')

        payload = await stage._format_assembled_payload(watermark)

        assert '### Live-Workflow Signals' in payload, (
            f"Expected '### Live-Workflow Signals' section in assembled-path payload; "
            f"got snippet:\n{payload[-800:]!r}"
        )
        assert live_task_id in payload, (
            f"Expected live task id {live_task_id!r} listed under Live-Workflow Signals "
            f"in assembled-path payload; got snippet:\n{payload[-800:]!r}"
        )


# ---------------------------------------------------------------------------
# Task 3839 (gate 3833): pin that _assemble_remediation_payload includes the
# '### Live-Workflow Signals' section emitted by _build_live_workflow_section —
# it was the third Stage-1 payload builder, missed when task 1977 wired the
# section into the other two builders (assemble_payload / _format_assembled_
# payload). Direct structural sibling of task 2552's
# TestStage1RemediationPayloadIncludesProjectRootDirective above (same
# missing-builder-call shape, different section) and of
# TestStage1PayloadLiveWorkflowSignalsSection above (same section, different
# builder).
#
# POINTER (task 4708): 2552 and 3839 were the second and third hand-fixes of one
# drift mechanism; the registry now closes it. This class is kept as a RENDERING
# pin — do NOT clone it for a new section. Add the section to
# MemoryConsolidator.REQUIRED_SECTIONS instead: all three payload builders render
# it through one aggregator, and
# tests/reconciliation/test_stage1_payload_section_parity.py fails loudly if any
# builder skips it.
# ---------------------------------------------------------------------------


class TestStage1RemediationPayloadLiveWorkflowSection:
    """_assemble_remediation_payload includes the '### Live-Workflow Signals'
    section emitted by ``_build_live_workflow_section`` when the harness has
    set a ``filtered_task_tree`` with a live active task.

    Landed by task 3839, which wired the section into
    ``memory_consolidator.py::MemoryConsolidator._assemble_remediation_payload``;
    since task 4708 that builder reaches the section through
    ``_render_required_sections`` rather than calling the renderer directly.
    """

    def _make_tree(self, tasks: list[dict]) -> FilteredTaskTree:
        """Build a FilteredTaskTree with the given tasks as active_tasks."""
        return FilteredTaskTree(
            active_tasks=tasks,
            done_tasks=[],
            cancelled_tasks=[],
            done_count=0,
            cancelled_count=0,
            other_count=0,
            total_count=len(tasks),
            max_task_id=max((t.get('id', 0) for t in tasks), default=0),
        )

    @pytest.mark.asyncio
    async def test_remediation_payload_includes_section_for_live_task(self, monkeypatch):
        """Remediation payload lists the live task id under '### Live-Workflow Signals'."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        live_task_id = '4321'
        not_live_task_id = '100'
        live_task = {'id': int(live_task_id), 'title': 'Live task', 'status': 'in-progress'}
        other_task = {'id': int(not_live_task_id), 'title': 'Other task', 'status': 'blocked'}

        async def _fake_detect(task_id, project_root, **kwargs):
            if str(task_id) == live_task_id:
                return WorkflowLiveness(
                    is_live=True,
                    worktree_registered=True,
                    recent_commit=False,
                    orchestrator_live=False,
                    branch=f'task/{live_task_id}',
                    last_commit_at=None,
                )
            return WorkflowLiveness(
                is_live=False,
                worktree_registered=False,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.remediation_findings = []
        stage.filtered_task_tree = self._make_tree([live_task, other_task])
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' in payload, (
            f"Expected '### Live-Workflow Signals' section in remediation payload; "
            f"got snippet:\n{payload[-800:]!r}"
        )
        assert live_task_id in payload, (
            f"Expected live task id {live_task_id!r} listed under Live-Workflow Signals "
            f"in remediation payload; got snippet:\n{payload[-800:]!r}"
        )

    @pytest.mark.asyncio
    async def test_remediation_payload_omits_section_when_no_task_live(self, monkeypatch):
        """Section absent when no active task is live (keeps the remediation payload tight)."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        async def _fake_detect(task_id, project_root, **kwargs):
            return WorkflowLiveness(
                is_live=False,
                worktree_registered=False,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.remediation_findings = []
        stage.filtered_task_tree = self._make_tree(
            [{'id': 100, 'title': 'Other', 'status': 'blocked'}]
        )
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' not in payload, (
            f"Expected '### Live-Workflow Signals' absent when no task is live in remediation "
            f"payload; got snippet:\n{payload[-800:]!r}"
        )

    @pytest.mark.asyncio
    async def test_remediation_payload_omits_section_when_no_filtered_task_tree(
        self, monkeypatch
    ):
        """Section absent when filtered_task_tree is None (the make_consolidator default)."""
        import fused_memory.reconciliation.live_workflow_section as lws_module
        from fused_memory.services.live_workflow_detector import WorkflowLiveness

        async def _fake_detect(task_id, project_root, **kwargs):
            return WorkflowLiveness(
                is_live=True,
                worktree_registered=True,
                recent_commit=False,
                orchestrator_live=False,
                branch=f'task/{task_id}',
                last_commit_at=None,
            )

        monkeypatch.setattr(lws_module, 'detect_live_workflow', _fake_detect)

        stage = make_consolidator(project_root='/project')
        stage.remediation_findings = []
        assert stage.filtered_task_tree is None
        watermark = Watermark(project_id='test_project')

        payload = await stage.assemble_payload(events=[], watermark=watermark, prior_reports=[])

        assert '### Live-Workflow Signals' not in payload, (
            f"Expected '### Live-Workflow Signals' absent when filtered_task_tree is None in "
            f"remediation payload; got snippet:\n{payload[-800:]!r}"
        )


# ---------------------------------------------------------------------------
# task 2107 step-7 (RED) / step-8 (GREEN): degenerate task-node sweep wiring
# ---------------------------------------------------------------------------


class TestDegenerateTaskNodeSweepWiring:
    """MemoryConsolidator.run() must invoke sweep_degenerate_task_nodes with the
    terminal (done + cancelled) task ids drawn from filtered_task_tree, and
    surface its stats as report.stats['degenerate_task_nodes_swept'] /
    report.stats['degenerate_task_nodes_scanned'].

    RED until step-8 wires extract_terminal_task_ids + sweep_degenerate_task_nodes
    into run().
    """

    @pytest.mark.asyncio
    async def test_run_sweeps_terminal_task_ids_and_surfaces_stats(self):
        """run() awaits the sweep with done+cancelled ids (incl. cancelled 142 & 144)
        and surfaces its scanned/deleted stats under the degenerate_task_nodes_* keys."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(
            done_tasks=[{'id': 148}],
            cancelled_tasks=[{'id': 142}, {'id': 144}],
        )

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        # dedup_flags passes all flags through unchanged (mirrors the
        # TestStaleCountSnapshotCorrectionWiring pattern); items_flagged is
        # empty here so dedup_flags is not actually invoked, but patching it
        # keeps this test isolated from that unrelated post-processor.
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(
            return_value={'scanned': 3, 'degenerate': 2, 'deleted': 2, 'errors': 0}
        )

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_degenerate_task_nodes',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2107-step7',
            )

        sweep_mock.assert_awaited_once_with(stage.memory, 'test_project', ['148', '142', '144'])
        assert report.stats.get('degenerate_task_nodes_swept') == 2, (
            f"Expected report.stats['degenerate_task_nodes_swept'] == 2 (stats['deleted']); "
            f'got stats={report.stats!r}. '
            'RED: sweep_degenerate_task_nodes is not yet wired into run().'
        )
        assert report.stats.get('degenerate_task_nodes_scanned') == 3, (
            f"Expected report.stats['degenerate_task_nodes_scanned'] == 3 (stats['scanned']); "
            f'got stats={report.stats!r}'
        )


# ---------------------------------------------------------------------------
# task 2107 step-9 (RED) / step-10 (GREEN): degenerate task-node sweep guards
# ---------------------------------------------------------------------------


class TestDegenerateTaskNodeSweepGuards:
    """Guard/robustness behavior around the run() sweep wiring:

    (a) a remediation pass never sweeps (already true structurally — the
        sweep block sits after the remediation early-return).
    (b) a None filtered_task_tree never sweeps and sets no stats (already
        true — extract_terminal_task_ids(None) == [] short-circuits).
    (c) a sweep failure must be swallowed (best-effort) — run() still
        returns a StageReport and other post-processor stats remain intact.

    RED until step-10 wraps the sweep call in a best-effort try/except; (a)
    and (b) already pass as of step-8 (asserted here as regression locks),
    (c) is the case that actually fails before step-10.
    """

    @pytest.mark.asyncio
    async def test_remediation_pass_never_sweeps(self):
        """remediation_findings set -> run() returns before reaching the sweep block."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'some finding'}]
        stage.filtered_task_tree = FilteredTaskTree(done_tasks=[{'id': 148}])

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        sweep_mock = AsyncMock(
            return_value={'scanned': 1, 'degenerate': 1, 'deleted': 1, 'errors': 0}
        )

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_degenerate_task_nodes',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2107-step9a',
            )

        sweep_mock.assert_not_awaited()
        assert 'degenerate_task_nodes_swept' not in report.stats

    @pytest.mark.asyncio
    async def test_none_filtered_task_tree_never_sweeps(self):
        """filtered_task_tree left at its None default -> sweep not awaited, no stats set."""
        stage = make_consolidator(project_root='/tmp/reify')
        assert stage.filtered_task_tree is None

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        sweep_mock = AsyncMock(
            return_value={'scanned': 1, 'degenerate': 1, 'deleted': 1, 'errors': 0}
        )

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_degenerate_task_nodes',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2107-step9b',
            )

        sweep_mock.assert_not_awaited()
        assert 'degenerate_task_nodes_swept' not in report.stats
        assert 'degenerate_task_nodes_scanned' not in report.stats

    @pytest.mark.asyncio
    async def test_sweep_failure_is_swallowed_and_other_stats_remain_intact(self):
        """sweep_degenerate_task_nodes raising must not blow up run() or blank other stats.

        RED: the sweep call has no try/except yet, so the RuntimeError propagates
        out of stage.run() instead of being swallowed.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(done_tasks=[{'id': 148}])

        incident_flag = {
            'task_id': None,
            'flag_type': 'count_snapshot_mismatch',
            'description': (
                'Snapshot edge for autopilot_video reports 634/607 but is off by 1; '
                'should be 635/608 to match the Active Task Tree header.'
            ),
            'suggested_action': 'Correct the snapshot edge to 635/608.',
        }
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[incident_flag],
            stats={},
        )
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(side_effect=RuntimeError('graphiti backend down'))

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_degenerate_task_nodes',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2107-step9c',
            )

        assert isinstance(report, StageReport), (
            'run() must still return a StageReport when the sweep raises. '
            'RED: the sweep call is not yet wrapped in a best-effort try/except.'
        )
        assert report.stats.get('stale_count_snapshot_corrections_dropped') == 1, (
            'The stale-snapshot-correction post-processor must still have run and set '
            f'its stat even though the sweep raised; got stats={report.stats!r}'
        )
        assert 'degenerate_task_nodes_swept' not in report.stats, (
            'A raised sweep must not leave a partial/incorrect degenerate_task_nodes_swept stat'
        )


# ---------------------------------------------------------------------------
# task 2613 step-11 (RED) / step-12 (GREEN): stale status-snapshot edge sweep wiring
# ---------------------------------------------------------------------------


class TestStaleStatusSnapshotEdgeSweepWiring:
    """MemoryConsolidator.run() must invoke sweep_stale_status_snapshot_edges
    against self.memory/self.taskmaster/self.project_id/self.project_root, and
    surface its stats as report.stats['stale_status_snapshot_edges_invalidated']
    / report.stats['stale_status_snapshot_edges_scanned'].

    RED until step-12 wires sweep_stale_status_snapshot_edges into run().
    """

    @pytest.mark.asyncio
    async def test_run_invalidates_stale_edge_and_surfaces_stats(self):
        """One stale edge (references done task 142) + one healthy edge
        (references still-pending task 999). run() must invalidate only the
        stale edge (via the real sweep_stale_status_snapshot_edges orchestration,
        exercised end-to-end through the wired backend calls) and surface both
        stats keys."""
        stage = make_consolidator(project_root='/tmp/reify')

        stale_edge = {
            'uuid': 'edge-stale', 'fact': 'Task 142 is an active pending task', 'name': '',
        }
        healthy_edge = {
            'uuid': 'edge-healthy', 'fact': 'Task 999 is an active pending task', 'name': '',
        }
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=(
                {'entity-a': [stale_edge, healthy_edge]},
                complete_paged_read(rows_seen=2),
            ),
        )
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_statuses = AsyncMock(
            return_value={'142': 'done', '999': 'pending'},
        )
        stage.memory.update_edge = AsyncMock()

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2613-step11a',
            )

        stage.memory.update_edge.assert_awaited_once()
        assert stage.memory.update_edge.await_args is not None
        update_call = stage.memory.update_edge.await_args
        assert update_call.args[0] == 'edge-stale', (
            f'Expected update_edge awaited for the stale edge uuid only, got {update_call!r}'
        )

        assert report.stats.get('stale_status_snapshot_edges_invalidated') == 1, (
            f"Expected report.stats['stale_status_snapshot_edges_invalidated'] == 1; "
            f'got stats={report.stats!r}. '
            'RED: sweep_stale_status_snapshot_edges is not yet wired into run().'
        )
        assert report.stats.get('stale_status_snapshot_edges_scanned') == 2, (
            f"Expected report.stats['stale_status_snapshot_edges_scanned'] == 2; "
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('stale_status_snapshot_edges_candidates') == 1, (
            f'Expected the one stale edge surfaced as a candidate; '
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('stale_status_snapshot_edges_errors') == 0, (
            f'Expected the error counter surfaced at 0 on a clean run rather '
            f'than absent; got stats={report.stats!r}'
        )
        assert (
            report.stats.get(STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY) is True
        ), (
            'A proven-complete read must be surfaced as True — the consolidator '
            'extracts sweep stats key by key, so a key it does not name dies at '
            f'that boundary and never reaches the ledger; got stats={report.stats!r}'
        )
        assert (
            report.stats.get(STATUS_SNAPSHOT_ENUMERATION_INCOMPLETE_KIND_STAT_KEY)
            is None
        ), f'A complete read has no incompleteness kind; got stats={report.stats!r}'

    @staticmethod
    def _stale_and_healthy_consolidator():
        stage = make_consolidator(project_root='/tmp/reify')
        stale_edge = {
            'uuid': 'edge-stale', 'fact': 'Task 142 is an active pending task', 'name': '',
        }
        healthy_edge = {
            'uuid': 'edge-healthy', 'fact': 'Task 999 is an active pending task', 'name': '',
        }
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=(
                {'entity-a': [stale_edge, healthy_edge]},
                complete_paged_read(rows_seen=2),
            ),
        )
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_statuses = AsyncMock(
            return_value={'142': 'done', '999': 'pending'},
        )
        return stage

    @staticmethod
    async def _run_with_empty_base_report(stage, run_id):
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_invalidation_failure_is_visible_in_stats(self):
        """A sweep that errored on every edge must not read as healthy. (task 4851)

        With only 'invalidated' surfaced, a 0 there reads identically as
        'nothing was stale' and 'every invalidation failed' — the blind spot
        task 3079 hit. Surfacing candidates and errors beside it also pins
        the sweep's documented identity invalidated == candidates - errors
        at the stats layer.
        """
        stage = self._stale_and_healthy_consolidator()
        stage.memory.update_edge = AsyncMock(side_effect=RuntimeError('graphiti down'))

        report = await self._run_with_empty_base_report(stage, 'run-4851-invalidation-fails')

        assert report.stats.get('stale_status_snapshot_edges_invalidated') == 0
        assert report.stats.get('stale_status_snapshot_edges_candidates') == 1, (
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('stale_status_snapshot_edges_errors') == 1, (
            f'got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_enumeration_failure_inside_the_sweep_surfaces_errors_not_absence(self):
        """A read failure the sweep SWALLOWS still yields present keys. (task 4851)

        The sweep catches its own enumeration failure and returns errors=1,
        so the keys are present: errors 1, candidates 0, and an UNKNOWN
        enumeration_complete. Contrast
        test_sweep_failure_is_swallowed_and_other_stats_remain_intact, where
        the sweep itself RAISES and no key is set at all.
        """
        stage = self._stale_and_healthy_consolidator()
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            side_effect=RuntimeError('falkordb down'),
        )
        stage.memory.update_edge = AsyncMock()

        report = await self._run_with_empty_base_report(stage, 'run-4851-enumeration-fails')

        stage.memory.update_edge.assert_not_awaited()
        assert report.stats.get('stale_status_snapshot_edges_errors') == 1, (
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('stale_status_snapshot_edges_candidates') == 0, (
            f'got stats={report.stats!r}'
        )
        assert STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY in report.stats
        assert report.stats[STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY] is None

    @pytest.mark.asyncio
    async def test_run_retires_a_stale_blocked_assertion_and_supersedes_it(self):
        """The headline stat assertion for task 3037.

        One blocked-assertion edge whose task has since been unblocked to
        'pending', beside a genuinely-still-blocked control edge. run() must
        retire ONLY the unblocked one — end-to-end through the real
        sweep_stale_status_snapshot_edges orchestration and the wired backend
        calls — and surface it in
        report.stats['stale_status_snapshot_edges_invalidated'].

        This is the reading the task was filed against: the sweep reported
        invalidated=0 of 6312 scanned on a cycle where a blocked edge WAS
        retired, because the terminal-only selection rule never selected it
        and the Stage-1 agent had to retire it ad hoc via the MCP tool —
        where no sweep counter can observe it. Routing the blocked rule
        through the same counted loop is what makes the stat true.

        report.stats['stale_blocked_edges_superseded'] is asserted on the
        same run so the new deterministic step's OWN effect is observable in
        Stage-1 stats, not merely inside the sweep's return value.
        """
        stage = make_consolidator(project_root='/tmp/reify')

        unblocked_edge = {
            'uuid': 'edge-2848',
            'fact': 'Task 2848 remains blocked as of 2026-07-22',
            'name': '',
        }
        still_blocked_edge = {
            'uuid': 'edge-3001', 'fact': 'Task 3001 is blocked.', 'name': '',
        }
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=(
                {'entity-a': [unblocked_edge, still_blocked_edge]},
                complete_paged_read(rows_seen=2),
            ),
        )
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_statuses = AsyncMock(
            return_value={'2848': 'pending', '3001': 'blocked'},
        )
        stage.memory.update_edge = AsyncMock()
        stage.memory.add_memory = AsyncMock()

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3037-wiring',
            )

        stage.memory.update_edge.assert_awaited_once()
        assert stage.memory.update_edge.await_args is not None
        assert stage.memory.update_edge.await_args.args[0] == 'edge-2848', (
            'Expected update_edge awaited for the unblocked task\'s edge only — '
            'the still-blocked control edge must survive; got '
            f'{stage.memory.update_edge.await_args!r}'
        )

        assert report.stats.get('stale_status_snapshot_edges_invalidated') == 1, (
            "Expected report.stats['stale_status_snapshot_edges_invalidated'] == 1 "
            f'for the blocked->pending retirement; got stats={report.stats!r}. '
            'A 0 here is the 0-of-N reading this task was filed against.'
        )
        assert report.stats.get('stale_status_snapshot_edges_scanned') == 2

        assert report.stats.get('stale_blocked_edges_superseded') == 1, (
            "Expected report.stats['stale_blocked_edges_superseded'] == 1 so the "
            "new deterministic step's own effect is observable in Stage-1 stats; "
            f'got stats={report.stats!r}'
        )

        # The superseding write's two failure modes are surfaced beside its
        # success count, so a 0 there is readable. Without them an operator
        # cannot tell "nothing needed superseding" from "every write failed"
        # or "the per-cycle ceiling truncated them" — the log is the channel
        # this task established is insufficient. (amendment,
        # reviewer_comprehensive observability finding)
        assert report.stats.get('stale_blocked_edges_supersede_errors') == 0, (
            f'Expected the supersede-failure counter surfaced at 0 on a clean '
            f'run rather than absent; got stats={report.stats!r}'
        )
        assert report.stats.get('stale_blocked_edges_supersede_skipped') == 0, (
            f'Expected the ceiling-truncation counter surfaced at 0 on a clean '
            f'run rather than absent; got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_sweep_failure_is_swallowed_and_other_stats_remain_intact(self):
        """sweep_stale_status_snapshot_edges raising must not blow up run() or
        blank other stats — mirrors the degenerate-sweep backstop.

        RED: the sweep call has no try/except yet, so the RuntimeError propagates
        out of stage.run() instead of being swallowed.
        """
        stage = make_consolidator(project_root='/tmp/reify')

        incident_flag = {
            'task_id': None,
            'flag_type': 'count_snapshot_mismatch',
            'description': (
                'Snapshot edge for autopilot_video reports 634/607 but is off by 1; '
                'should be 635/608 to match the Active Task Tree header.'
            ),
            'suggested_action': 'Correct the snapshot edge to 635/608.',
        }
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[incident_flag],
            stats={},
        )
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(side_effect=RuntimeError('graphiti backend down'))

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.'
                'sweep_stale_status_snapshot_edges',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2613-step11b',
            )

        assert isinstance(report, StageReport), (
            'run() must still return a StageReport when the sweep raises. '
            'RED: the sweep call is not yet wrapped in a best-effort try/except.'
        )
        assert report.stats.get('stale_count_snapshot_corrections_dropped') == 1, (
            'The stale-snapshot-correction post-processor must still have run and set '
            f'its stat even though the sweep raised; got stats={report.stats!r}'
        )
        assert 'stale_status_snapshot_edges_invalidated' not in report.stats, (
            'A raised sweep must not leave a partial/incorrect '
            'stale_status_snapshot_edges_invalidated stat'
        )
        assert 'stale_status_snapshot_edges_scanned' not in report.stats
        for key in (
            'stale_status_snapshot_edges_candidates',
            'stale_status_snapshot_edges_errors',
            'stale_blocked_edges_superseded',
            'stale_blocked_edges_supersede_errors',
            'stale_blocked_edges_supersede_skipped',
        ):
            assert key not in report.stats, (
                f'The stat {key!r} follows the same convention as its '
                'siblings: a failed sweep sets NO key at all, rather than a 0 '
                'that would read as "the sweep ran and found nothing"'
            )


class TestStalePriorityOverrideEdgeSweepWiring:
    """MemoryConsolidator.run() must invoke sweep_stale_priority_override_edges
    against self.memory/self.project_id/self.project_root, and surface its
    stats as report.stats['stale_priority_override_edges_invalidated'] /
    report.stats['stale_priority_override_edges_scanned'] (task 2781).

    RED until step-14 wires sweep_stale_priority_override_edges into run().
    """

    @pytest.mark.asyncio
    async def test_run_invalidates_stale_override_edge_and_surfaces_stats(self):
        """One stale priority-override edge (boost for task 5166, absent from
        the live override map) + one healthy edge (boost for task 999, present
        in the live map). run() must invalidate only the stale edge and
        surface both stats keys."""
        stage = make_consolidator(project_root='/tmp/reify')

        stale_edge = {
            'uuid': 'edge-po-stale',
            'fact': "Set priority override for task 5166: {'boost_tier': 'high'}",
            'name': '',
        }
        healthy_edge = {
            'uuid': 'edge-po-healthy',
            'fact': "Set priority override for task 999: {'boost_tier': 'high'}",
            'name': '',
        }
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=(
                {'entity-a': [stale_edge, healthy_edge]},
                complete_paged_read(rows_seen=2),
            ),
        )
        stage.memory.update_edge = AsyncMock()

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stale_priority_override_edge_sweep.'
                'read_live_override_state',
                new=AsyncMock(return_value={'999': {'ttl_until': None}}),
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2781-step13a',
            )

        assert report.stats.get('stale_priority_override_edges_invalidated') == 1, (
            f"Expected report.stats['stale_priority_override_edges_invalidated'] == 1; "
            f'got stats={report.stats!r}. '
            'RED: sweep_stale_priority_override_edges is not yet wired into run().'
        )
        assert report.stats.get('stale_priority_override_edges_scanned') == 2, (
            f"Expected report.stats['stale_priority_override_edges_scanned'] == 2; "
            f'got stats={report.stats!r}'
        )
        assert (
            report.stats.get(PRIORITY_OVERRIDE_ENUMERATION_COMPLETE_STAT_KEY)
            is True
        ), (
            'A proven-complete read must be surfaced as True; got '
            f'stats={report.stats!r}'
        )
        assert (
            report.stats.get(
                PRIORITY_OVERRIDE_ENUMERATION_INCOMPLETE_KIND_STAT_KEY
            ) is None
        ), f'A complete read has no incompleteness kind; got stats={report.stats!r}'

    @pytest.mark.asyncio
    async def test_sweep_failure_is_swallowed_and_other_stats_remain_intact(self):
        """sweep_stale_priority_override_edges raising must not blow up run()
        or blank other stats — mirrors the 2613 / degenerate-sweep backstop.

        RED: the sweep call has no try/except yet (nor is the sweep imported
        into memory_consolidator), so the patch target does not exist.
        """
        stage = make_consolidator(project_root='/tmp/reify')

        # The task 2613 stale-status-snapshot sweep runs immediately before the
        # 2781 sweep and is NOT patched here, so it exercises the real
        # orchestration. Give it an empty valid-edge set so it succeeds (0
        # scanned) and sets its stat — that stat is the "other post-processing
        # was untouched" proof asserted below. Without this mock the 2613 sweep
        # itself fails on an unconfigured enumerate_all_valid_edges and never
        # sets it.
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=({}, complete_paged_read()),
        )

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )
        sweep_mock = AsyncMock(side_effect=RuntimeError('graphiti backend down'))

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.'
                'sweep_stale_priority_override_edges',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2781-step13b',
            )

        assert isinstance(report, StageReport), (
            'run() must still return a StageReport when the sweep raises. '
            'RED: the sweep call is not yet wrapped in a best-effort try/except.'
        )
        assert 'stale_priority_override_edges_invalidated' not in report.stats, (
            'A raised sweep must not leave a partial/incorrect '
            'stale_priority_override_edges_invalidated stat'
        )
        assert 'stale_priority_override_edges_scanned' not in report.stats
        assert (
            PRIORITY_OVERRIDE_ENUMERATION_COMPLETE_STAT_KEY not in report.stats
        ), (
            'A raised sweep sets NO stat for this cycle, and the enumeration '
            'keys are no exception: absent is honest, whereas False would claim '
            'a corpus was observed and found incomplete, which never happened. '
            f'Got stats={report.stats!r}'
        )
        assert (
            PRIORITY_OVERRIDE_ENUMERATION_INCOMPLETE_KIND_STAT_KEY
            not in report.stats
        )
        # Proof other post-processing was untouched: the task 2613 sweep (which
        # runs immediately before this one) still set its stat.
        assert 'stale_status_snapshot_edges_scanned' in report.stats, (
            'The task 2613 sweep must still have run and set its stat even '
            f'though the 2781 sweep raised; got stats={report.stats!r}'
        )


class TestSweepEnumerationCompletenessWiring:
    """The completeness signal must ESCAPE the consolidator's stat boundary.

    ``MemoryConsolidator.run()`` copies sweep stats into ``report.stats`` key
    by key, so a key the extraction block does not name dies right there and
    never reaches the ledger, the journal or the judge — which would leave the
    signal computed and thrown away. These tests pin the boundary itself.

    They also pin that the two sweeps' key sets are INDEPENDENT: a truncated
    corpus for one sweep says nothing about the other's, and marking both
    would be a false claim about a read that was in fact complete. (This file
    already asserts that shape of cross-sweep independence for ``scanned``.)
    """

    STALE_STATUS_EDGE = {
        'uuid': 'edge-stale', 'fact': 'Task 142 is an active pending task', 'name': '',
    }
    STALE_OVERRIDE_EDGE = {
        'uuid': 'edge-po-stale',
        'fact': "Set priority override for task 5166: {'boost_tier': 'high'}",
        'name': '',
    }

    @staticmethod
    def _base_report() -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

    async def _run(self, stage) -> StageReport:
        with patch.object(BaseStage, 'run', new=AsyncMock(return_value=self._base_report())):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-4386',
            )

    @pytest.mark.asyncio
    async def test_incomplete_read_surfaces_false_and_the_kind_for_both_sweeps(self):
        """An EMPIRICALLY incomplete read reaches report.stats as False + kind.

        Both sweeps read the SAME enumeration here, so both report the
        truncation. `errors` stays 0 on both — an empirical incompleteness is
        not a failure, it is a partial corpus — which is precisely why the
        counters alone could not have carried this and a dedicated key was
        needed.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=(
                {'entity-a': [self.STALE_STATUS_EDGE, self.STALE_OVERRIDE_EDGE]},
                incomplete_paged_read(INCOMPLETE_SHORT_READ, rows_seen=2, expected_rows=90),
            ),
        )
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_statuses = AsyncMock(return_value={'142': 'done'})
        stage.memory.update_edge = AsyncMock()

        report = await self._run(stage)

        for prefix in ('stale_status_snapshot_edges', 'stale_priority_override_edges'):
            assert report.stats.get(f'{prefix}_enumeration_complete') is False, (
                f'Expected {prefix} to report the partial corpus as False; '
                f'got stats={report.stats!r}'
            )
            assert (
                report.stats.get(f'{prefix}_enumeration_incomplete_kind')
                == INCOMPLETE_SHORT_READ
            ), (
                f'Expected {prefix} to carry the stable discriminator; '
                f'got stats={report.stats!r}'
            )

    @pytest.mark.asyncio
    async def test_a_truncated_read_for_one_sweep_does_not_mark_the_other(self):
        """Key sets are per-sweep, so one truncation cannot smear onto the other.

        Constructed by making the enumeration return a TRUNCATED read the
        first time (the status sweep) and a COMPLETE one the second (the
        priority sweep), which is possible because the two sweeps issue
        separate reads. Marking both would assert incompleteness about a read
        that was in fact complete — exactly the false claim the tri-state
        exists to avoid.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.memory.graphiti.enumerate_all_valid_edges = AsyncMock(
            side_effect=[
                (
                    {'entity-a': [self.STALE_STATUS_EDGE]},
                    incomplete_paged_read(
                        INCOMPLETE_SHORT_READ, rows_seen=1, expected_rows=90,
                    ),
                ),
                ({'entity-a': [self.STALE_OVERRIDE_EDGE]}, complete_paged_read(rows_seen=1)),
            ],
        )
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_statuses = AsyncMock(return_value={'142': 'done'})
        stage.memory.update_edge = AsyncMock()

        report = await self._run(stage)

        assert (
            report.stats.get(STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY) is False
        ), f'The truncated read belongs to the status sweep; got stats={report.stats!r}'
        assert (
            report.stats.get(PRIORITY_OVERRIDE_ENUMERATION_COMPLETE_STAT_KEY) is True
        ), (
            "The priority sweep's own read was complete and must not inherit the "
            f'other sweep truncation; got stats={report.stats!r}'
        )
        assert (
            report.stats.get(
                PRIORITY_OVERRIDE_ENUMERATION_INCOMPLETE_KIND_STAT_KEY
            ) is None
        ), f'A complete read has no kind to report; got stats={report.stats!r}'

    @pytest.mark.asyncio
    async def test_a_raised_status_sweep_sets_none_of_its_enumeration_keys(self):
        """A raised sweep sets NO stat for this cycle, enumeration keys included.

        ABSENT rather than ``False``: ``False`` would claim a corpus was
        observed and found incomplete, which is not what happened. This
        extends the existing "no stat set for this cycle" convention the
        try/except/else blocks enforce, rather than carving an exception into
        it for the new keys.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        sweep_mock = AsyncMock(side_effect=RuntimeError('graphiti backend down'))

        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report()),
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.'
                'sweep_stale_status_snapshot_edges',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-4386',
            )

        assert (
            STATUS_SNAPSHOT_ENUMERATION_COMPLETE_STAT_KEY not in report.stats
        ), (
            'A raised sweep must leave its enumeration keys absent, not False; '
            f'got stats={report.stats!r}'
        )
        assert (
            STATUS_SNAPSHOT_ENUMERATION_INCOMPLETE_KIND_STAT_KEY
            not in report.stats
        )
        # Proof the rest of the cycle was untouched: the priority sweep, which
        # runs immediately after, still set its own enumeration key.
        assert (
            PRIORITY_OVERRIDE_ENUMERATION_COMPLETE_STAT_KEY in report.stats
        ), (
            'The priority sweep must still have run and set its key even though '
            f'the status sweep raised; got stats={report.stats!r}'
        )


# ---------------------------------------------------------------------------
# The former class TestMemoryConsolidatorCycleSummaryFallback (task 2366)
# tested the LLM-era verify_cycle_summary_written / reconstruct_cycle_summary_stub
# self-heal chain. Task 2229 (W5-λ) retired that chain in favor of the
# deterministic write_cycle_summary helper — see
# TestMemoryConsolidatorDeterministicCycleSummaryWrite above, which covers the
# replacement behavior (including the remediation-skip case).
# ---------------------------------------------------------------------------


class TestAlreadyTrackedSystemicPatternWiring:
    """MemoryConsolidator.run() must apply filter_already_tracked_systemic_patterns
    to items_flagged (task 2416), dropping a systemic_pattern 'never tracked'
    finding when a done dark_factory task already covers the idea, and
    surfacing report.stats['systemic_pattern_already_tracked_dropped'].

    Hardens against the e61b38f9/1938 false-positive incident: a finding
    claimed the 'diff project_status_correction cache vs live get_statuses
    every cycle' idea was never tracked, despite dark_factory task 1938
    (done, merged 2026-07-01) already implementing it — spawning duplicate
    dark_factory task 2412.

    RED until step-10 wires filter_already_tracked_systemic_patterns into
    run() and sets the stat.
    """

    def _make_never_tracked_flag(self) -> dict:
        return {
            'task_id': None,
            'category': 'systemic_pattern',
            'flag_type': 'systemic_pattern',
            'description': (
                'This systemic pattern was never converted to a tracked task: diff '
                'the project_status_correction cache against live get_statuses every '
                'cycle to catch drift.'
            ),
            'suggested_action': (
                'File a task to diff the cache against live status each cycle.'
            ),
        }

    def _make_matching_done_task(self) -> dict:
        return {
            'id': '1938',
            'status': 'done',
            'title': (
                'Diff project_status_correction cache against live get_statuses '
                'every cycle'
            ),
            'description': (
                'Implemented a periodic diff of the cached project_status_correction '
                'value against a live get_statuses call each cycle to catch drift and '
                'correct stale cache entries before they propagate.'
            ),
        }

    @pytest.mark.asyncio
    async def test_already_tracked_finding_dropped_and_benign_survives(self):
        """The e61b38f9/1938 false finding is dropped; benign finding survives."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.known_projects = {'dark_factory': '/df'}
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_tasks = AsyncMock(return_value={
            'tasks': [self._make_matching_done_task()],
        })

        never_tracked_flag = self._make_never_tracked_flag()
        benign_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }
        all_flags = [never_tracked_flag, benign_flag]

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(all_flags),
            stats={},
        )
        # dedup_flags passes all flags through unchanged so we can inspect
        # the already-tracked filter's effect directly.
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2416-step9',
            )

        assert never_tracked_flag not in report.items_flagged, (
            'systemic_pattern never-tracked finding must be DROPPED when done '
            "dark_factory task 1938 already covers the idea; got "
            f'items_flagged={report.items_flagged!r}. '
            'RED: filter_already_tracked_systemic_patterns is not yet wired into run().'
        )
        assert benign_flag in report.items_flagged, (
            f'Benign missing_deliverable flag must survive; got {report.items_flagged!r}'
        )
        assert report.stats.get('systemic_pattern_already_tracked_dropped') == 1, (
            "run() must set report.stats['systemic_pattern_already_tracked_dropped'] = 1 "
            f'when one already-tracked finding is dropped; got stats={report.stats!r}. '
            'RED: stat not yet surfaced.'
        )

    @pytest.mark.asyncio
    async def test_finding_kept_when_no_known_projects_are_registered(self):
        """No-op guard: finding survives when known_projects is empty.

        Exercises the fail-open path when the harness never populates the
        cross-project routing map (e.g. a single-project test/deployment
        harness) — the filter is handed an empty known_projects (task 4381
        widened the parameter from a single resolved dark_factory_root) and
        must degrade to a pass-through rather than erroring or dropping
        anything.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.known_projects = {}  # no cross-project routing map
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_tasks = AsyncMock(return_value={
            'tasks': [self._make_matching_done_task()],
        })

        never_tracked_flag = self._make_never_tracked_flag()
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[never_tracked_flag],
            stats={},
        )
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-2416-step9-noop',
            )

        assert never_tracked_flag in report.items_flagged, (
            'Finding must be KEPT when known_projects is empty '
            f'(no-op guard); got items_flagged={report.items_flagged!r}'
        )


# ---------------------------------------------------------------------------
# ---- task 4381 step-11 ----
# RED: MemoryConsolidator must feed dedup_flags the cross-project map.
# ---------------------------------------------------------------------------


class TestDedupFlagsCrossProjectWiring:
    """MemoryConsolidator.run() must hand dedup_flags the cross-project map
    (task 4381), so its HIT-path fix-task suppression gate can run at all.

    Without ``taskmaster=`` AND ``known_projects=``, dedup_flags degrades to
    its pre-4381 behaviour by design — a silent no-op that no other assertion
    in the suite would catch.

    RED until step-12 wires both kwargs through.
    """

    def _make_flag(self) -> dict:
        return {
            'task_id': '598',
            'flag_type': 'remediation_payload_live_workflow_signals_gap',
            'description': 'the remediation payload omits live workflow signals',
            'cited_tasks': [{'project_id': 'dark_factory', 'task_id': '3839', 'title': 'Fix'}],
        }

    async def _run_with_dedup_mock(self, stage, flags, dedup_mock):
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(flags),
            stats={},
        )
        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-4381-step11',
            )

    @pytest.mark.asyncio
    async def test_run_passes_taskmaster_and_known_projects_to_dedup_flags(self):
        """run() forwards self.taskmaster and self.known_projects."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.known_projects = {'dark_factory': '/df'}
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_tasks = AsyncMock(return_value={'tasks': []})
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        await self._run_with_dedup_mock(stage, [self._make_flag()], dedup_mock)

        assert dedup_mock.await_count >= 1, 'dedup_flags must be called'
        assert dedup_mock.await_args is not None
        kwargs = dedup_mock.await_args.kwargs
        assert kwargs.get('taskmaster') is stage.taskmaster, (
            'run() must pass taskmaster= to dedup_flags or the cross-project '
            f'suppression gate can never run; got kwargs={sorted(kwargs)!r}'
        )
        assert kwargs.get('known_projects') == {'dark_factory': '/df'}, (
            'run() must pass known_projects= to dedup_flags; got '
            f'known_projects={kwargs.get("known_projects")!r}'
        )

    @pytest.mark.asyncio
    async def test_default_empty_known_projects_still_completes(self):
        """Degradation guard: a stage with the default known_projects={} still
        completes and keeps the flag, so the wiring cannot regress into a hard
        dependency on cross-project routing."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.known_projects = {}
        assert stage.taskmaster is not None
        stage.taskmaster.get_tasks = AsyncMock(return_value={'tasks': []})
        flag = self._make_flag()
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        report = await self._run_with_dedup_mock(stage, [flag], dedup_mock)

        assert flag in report.items_flagged, (
            f'the flag must survive without cross-project routing; got {report.items_flagged!r}'
        )
        assert dedup_mock.await_args is not None
        assert dedup_mock.await_args.kwargs.get('known_projects') == {}, (
            'the empty map must still be forwarded verbatim; got '
            f'{dedup_mock.await_args.kwargs.get("known_projects")!r}'
        )


# ---------------------------------------------------------------------------
# Task 4381 (amendment pass — code-review fix): integration coverage for the
# acknowledge carve-out memory_consolidator.run() documents but nothing tested.
# TestDedupFlagsCrossProjectWiring above patches dedup_flags out entirely, so a
# cross-project drop never flowed through the _pre_dedup_flags /
# _post_dedup_signatures diff.  This class runs the REAL dedup_flags against a
# REAL ReconLedgerStore instead.
# ---------------------------------------------------------------------------


class TestCrossProjectSuppressedFlagIsNotAcknowledged:
    """A flag dropped by dedup_flags' cross-project fix-task gate must NOT be
    handed to acknowledge_resolved_flags (task 4381).

    ``run()`` folds every drop made INSIDE dedup_flags into
    ``suppressed_signatures`` and subtracts that set from ``dropped_flags``, so
    the flag's ``stage1_flag_marker`` keeps its recurrence history for the day
    the cross-project fix task is cancelled or closed without landing — a FILED
    fix task is not a LANDED one.

    Exercised end-to-end: no dedup_flags patch, a real ledger-backed marker
    (the gate is HIT-only, so the signature must have been seen in a prior
    run), and a live non-cancelled FOREIGN fix task resolved through the real
    ``taskmaster.get_task``.  Fails if a future refactor moves the gate before
    the ``_pre_dedup_flags`` snapshot or moves the drop out of ``dedup_flags``:
    either way the drop stops being classified as suppression and the
    signature reaches ``acknowledge_resolved_flags``.

    A second, genuinely-moot flag (``stale_metadata`` on a done task, dropped
    by filter_terminal_metadata_flags BEFORE the snapshot) rides along as the
    positive control, so the carve-out assertion cannot pass merely because
    ``resolved_flags`` was empty.
    """

    PROJECT_ID = 'test_project'
    PROJECT_ROOT = '/tmp/reify'
    FOREIGN_PROJECT = 'dark_factory'
    FOREIGN_ROOT = '/df'
    FIX_TASK_ID = '3839'
    FIX_TASK_TITLE = 'Feed live workflow signals into the remediation payload'
    SUPPRESSED_FLAG_TYPE = 'remediation_payload_live_workflow_signals_gap'
    SUPPRESSED_TASK_ID = '598'
    MOOT_TASK_ID = '777'
    MOOT_FLAG_TYPE = 'stale_metadata'

    @pytest_asyncio.fixture
    async def ledger_store(self, tmp_path):
        from fused_memory.reconciliation.recon_ledger import ReconLedgerStore

        s = ReconLedgerStore(tmp_path / 'reconciliation.db')
        await s.initialize()
        yield s
        await s.close()

    async def _seed_prior_marker(self, ledger_store) -> None:
        """Seed the prior-cycle stage1_flag_marker the HIT-only gate needs.

        Mirrors tests/test_flag_dedup.py::_seed_marker: dedup identity is
        (project_id, 'stage1_flag_marker', task_id, flag_type, run_id='') —
        the originating run_id rides in payload_json, not the PK.  The
        identity's task component is the flag's MARKER signature, not its
        top-level task_id: compute_marker_signature unions the top-level id
        with every cited_tasks id, project-qualifying the foreign fix task.
        Derived rather than hardcoded so a future change to the union rule
        cannot silently turn this seed into a MISS (which would make the whole
        test pass vacuously — the gate is HIT-only).
        """
        from fused_memory.reconciliation.flag_identity import compute_marker_signature
        from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord

        signature = compute_marker_signature(self._suppressed_flag(), project_id=self.PROJECT_ID)
        assert signature is not None, 'the suppressed flag must have a signature'
        sig_task_id, sig_flag_type = signature

        await ledger_store.upsert(ReconLedgerRecord(
            project_id=self.PROJECT_ID,
            record_kind='stage1_flag_marker',
            payload_json=json.dumps({
                'source': 'stage1_flag_marker',
                'kind': 'stage1_flag_marker',
                'task_id': sig_task_id,
                'flag_type': sig_flag_type,
                'run_id': 'run-4381-prior',
                'last_seen_run_id': 'run-4381-prior',
            }),
            state='active',
            created_at='2026-08-01T00:00:00+00:00',
            task_id=sig_task_id,
            flag_type=sig_flag_type,
            run_id='',
            expires_at='2099-01-01T00:00:00+00:00',
        ))

    def _suppressed_flag(self) -> dict:
        """The recurring finding whose fix task was filed in a FOREIGN project.

        Cites its own subject task first — the shape the live e3527208 repro
        had — to prove the FOREIGN-ONLY skip in
        _resolve_live_cross_project_fix_task does not swallow the real
        cross-project citation behind it.
        """
        return {
            'task_id': self.SUPPRESSED_TASK_ID,
            'flag_type': self.SUPPRESSED_FLAG_TYPE,
            'description': 'the remediation payload omits live workflow signals',
            'cited_tasks': [
                {
                    'project_id': self.PROJECT_ID,
                    'task_id': self.SUPPRESSED_TASK_ID,
                    'title': 'the finding subject itself',
                },
                {
                    'project_id': self.FOREIGN_PROJECT,
                    'task_id': self.FIX_TASK_ID,
                    'title': self.FIX_TASK_TITLE,
                },
            ],
        }

    def _moot_flag(self) -> dict:
        """Positive control: dropped by filter_terminal_metadata_flags (a done
        task), i.e. genuinely moot, so its signature MUST be acknowledged."""
        return {
            'task_id': self.MOOT_TASK_ID,
            'flag_type': self.MOOT_FLAG_TYPE,
            'description': 'metadata blob references a retired field',
        }

    async def _run(self, ledger_store, *, fix_task_status: str) -> tuple[StageReport, AsyncMock]:
        """Run the full Stage-1 filter chain with the REAL dedup_flags.

        Only acknowledge_resolved_flags is patched — it is the observation
        point, and leaving it real would exercise the ledger reclaim path
        instead of the carve-out under test.
        """
        stage = make_consolidator(project_root=self.PROJECT_ROOT)
        assert stage.memory is not None  # AsyncMock() from make_consolidator
        assert stage.taskmaster is not None
        stage.memory.recon_ledger = ledger_store
        stage.known_projects = {self.FOREIGN_PROJECT: self.FOREIGN_ROOT}

        async def _get_task(task_id, project_root):
            if str(task_id) == self.FIX_TASK_ID and project_root == self.FOREIGN_ROOT:
                return {
                    'id': self.FIX_TASK_ID,
                    'title': self.FIX_TASK_TITLE,
                    'status': fix_task_status,
                }
            if str(task_id) == self.MOOT_TASK_ID and project_root == self.PROJECT_ROOT:
                return {'id': self.MOOT_TASK_ID, 'title': 'a finished task', 'status': 'done'}
            return {
                'error': f'No tasks found for ID(s): {task_id}',
                'error_type': 'TaskmasterError',
            }

        stage.taskmaster.get_task = AsyncMock(side_effect=_get_task)
        ack_mock = AsyncMock(return_value=1)
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[self._suppressed_flag(), self._moot_flag()],
            stats={},
        )
        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.'
                'acknowledge_resolved_flags',
                new=ack_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id=self.PROJECT_ID),
                prior_reports=[],
                run_id='run-4381-ack-carveout',
            )
        return report, ack_mock

    @pytest.mark.asyncio
    async def test_cross_project_drop_is_excluded_from_acknowledge(self, ledger_store):
        from fused_memory.reconciliation.flag_identity import (
            compute_flag_signature,
            compute_marker_signature,
        )

        await self._seed_prior_marker(ledger_store)

        report, ack_mock = await self._run(ledger_store, fix_task_status='pending')

        suppressed_sig = compute_flag_signature(self._suppressed_flag())
        moot_sig = compute_flag_signature(self._moot_flag())

        # Non-vacuity: the real gate actually fired this cycle.
        surviving_sigs = [compute_flag_signature(f) for f in report.items_flagged]
        assert suppressed_sig not in surviving_sigs, (
            'the cross-project fix-task gate must DROP the flag, otherwise the '
            f'carve-out below is never exercised; got {report.items_flagged!r}'
        )

        assert ack_mock.await_args is not None, 'acknowledge_resolved_flags must be awaited'
        resolved = ack_mock.await_args.kwargs['resolved_flags']
        resolved_sigs = [compute_flag_signature(f) for f in resolved]
        # Positive control: a genuinely-moot drop IS acknowledged, so the
        # assertion below cannot pass on an empty resolved_flags list.
        assert moot_sig in resolved_sigs, (
            'the terminal-metadata drop is moot and must still be acknowledged; '
            f'got {resolved!r}'
        )
        assert suppressed_sig not in resolved_sigs, (
            'a cross-project fix-task drop is a SUPPRESSION, not a resolution: '
            'its stage1_flag_marker must keep its recurrence history for the day '
            'the filed fix task is cancelled without landing. A signature reaching '
            'acknowledge_resolved_flags means the drop escaped suppressed_signatures '
            '(gate moved before the _pre_dedup_flags snapshot, or out of '
            f'dedup_flags entirely); got {resolved!r}'
        )

        # Ledger-level restatement: the marker row itself survives the cycle,
        # re-upserted active by dedup_flags BEFORE the gate ran.
        marker_sig = compute_marker_signature(
            self._suppressed_flag(), project_id=self.PROJECT_ID,
        )
        assert marker_sig is not None
        marker = await ledger_store.get_by_identity(
            self.PROJECT_ID, 'stage1_flag_marker', marker_sig[0], marker_sig[1], '',
        )
        assert marker is not None and marker.state == 'active', (
            'the suppressed flag\'s marker must survive un-reclaimed; '
            f'got {marker!r}'
        )


class TestMemoryConsolidatorCitationVerificationWiring:
    """A Stage-1 run must re-verify each flagged finding's cited Mem0 memories
    (verify_cited_memories), so a phantom (non-resolving) mem0 citation is
    stripped + marked and the stage1_* citation stats are always present on
    report.stats (task 2978).

    Driven through the remediation path: its early-return fires immediately
    after super().run() returns, isolating the verifier wiring from the
    full-path filter chain AND proving the check runs BEFORE that early-return
    (so both full and remediation passes are covered).

    Seam note (task 2979): this test used to stub ``BaseStage.run`` itself.
    Task 2979 HOISTED verify_cited_memories out of MemoryConsolidator.run()
    into BaseStage.run()'s shared items_flagged assembly, so stubbing
    BaseStage.run now stubs out the code under test and the assertions below
    could never hold. It patches ``base.run_stage_via_cli`` instead — one layer
    lower — which keeps the real assembly path executing while still
    hermetically controlling the stage's "LLM" output. Same assertions, live
    code path. Do not migrate it back.
    """

    @pytest.mark.asyncio
    async def test_phantom_citation_stripped_and_marked_via_run(self):
        from unittest.mock import patch as _patch

        from fused_memory.reconciliation.cli_stage_runner import StageResult

        stage = make_consolidator(project_root='/tmp/reify')
        # Remediation mode: run() early-returns right after super().run(),
        # before the full-path filter chain.
        stage.remediation_findings = [{'description': 'remediation'}]

        async def _get(project_id, memory_id):
            # 'good-id' resolves; 'phantom-id' is genuinely not found.
            if memory_id == 'good-id':
                return {'id': 'good-id', 'content': 'x', 'metadata': {}}
            return None

        assert stage.memory is not None  # AsyncMock() from make_consolidator
        stage.memory.get_memory_by_id = AsyncMock(side_effect=_get)  # type: ignore[union-attr]

        finding = {
            'description': 'a stage-1 finding',
            'severity': 'medium',
            'cited_memories': [
                {'memory_id': 'good-id', 'store': 'mem0'},
                {'memory_id': 'phantom-id', 'store': 'mem0'},
            ],
        }
        # recon_report_state is unset on this stage, so BaseStage.run takes the
        # structured-output JSON fallback and builds items_flagged straight from
        # this report — the path that bypasses cite_memory's existence check.
        cli_result = StageResult(
            report={'summary': '', 'stats': {}, 'flagged_items': [finding]},
            llm_calls=1,
            tokens_used=10,
            model='test-model',
            success=True,
        )

        with (
            _patch(
                'fused_memory.reconciliation.stages.base.run_stage_via_cli',
                new=AsyncMock(return_value=cli_result),
            ),
            _patch.object(stage, 'assemble_payload', new=AsyncMock(return_value='payload')),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-citation-verify',
            )

        verified_finding = report.items_flagged[0]
        # The phantom is stripped; the resolving id remains.
        assert [c['memory_id'] for c in verified_finding['cited_memories']] == ['good-id'], (
            'the Stage-1 run must strip the non-resolving mem0 citation via '
            f'verify_cited_memories; got cited_memories='
            f'{verified_finding.get("cited_memories")!r}.'
        )
        # The dropped phantom is named on the finding.
        assert verified_finding.get('citation_failures') == [
            {'memory_id': 'phantom-id', 'store': 'mem0', 'reason': 'memory_not_found'},
        ]
        # Citation stats are merged onto the returned report (present on this
        # remediation path — and, by construction, on the full path too).
        assert report.stats['stage1_phantom_citations_dropped'] == 1
        assert 'stage1_citations_verified' in report.stats
        assert 'stage1_citation_verification_errors' in report.stats

    @pytest.mark.asyncio
    async def test_stage1_citation_stats_are_not_double_counted(self):
        """Exactly ONE verification pass runs per Stage-1 run.

        Task 2979 deleted MemoryConsolidator.run()'s own call when it hoisted
        the pass into BaseStage.run(). Re-adding one there would double every
        stage1_* counter and double the get_memory_by_id load — this pins that
        it stays deleted.
        """
        from unittest.mock import patch as _patch

        from fused_memory.reconciliation.cli_stage_runner import StageResult

        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'remediation'}]

        assert stage.memory is not None
        stage.memory.get_memory_by_id = AsyncMock(return_value=None)  # type: ignore[union-attr]

        finding = {
            'description': 'a stage-1 finding',
            'severity': 'medium',
            'cited_memories': [{'memory_id': 'phantom-id', 'store': 'mem0'}],
        }
        cli_result = StageResult(
            report={'summary': '', 'stats': {}, 'flagged_items': [finding]},
            success=True,
        )

        with (
            _patch(
                'fused_memory.reconciliation.stages.base.run_stage_via_cli',
                new=AsyncMock(return_value=cli_result),
            ),
            _patch.object(stage, 'assemble_payload', new=AsyncMock(return_value='payload')),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-citation-no-double-count',
            )

        # One drop counted, one lookup awaited — not two of either.
        assert report.stats['stage1_phantom_citations_dropped'] == 1
        stage.memory.get_memory_by_id.assert_awaited_once()  # type: ignore[union-attr]
        # And exactly one failure marker on the finding, not a duplicate pair.
        assert report.items_flagged[0]['citation_failures'] == [
            {'memory_id': 'phantom-id', 'store': 'mem0', 'reason': 'memory_not_found'},
        ]


# ---------------------------------------------------------------------------
# Gate-backlog age-check wiring in MemoryConsolidator.run (task 3017)
# ---------------------------------------------------------------------------


_GATE_FIXED_NOW = datetime(2026, 7, 24, 12, 0, 0, tzinfo=UTC)


class _FrozenGateDatetime(datetime):
    """datetime subclass whose .now() returns a fixed instant (task 3017 wiring).

    Patched onto the memory_consolidator module so the gate-backlog block's
    ``datetime.now(UTC)`` is deterministic; ``gate_escalated_at`` stamps are
    built relative to ``_GATE_FIXED_NOW``.
    """

    @classmethod
    def now(cls, tz=None):
        return _GATE_FIXED_NOW


def _blocked_gate_task(tid, *, hours_ago: float) -> dict:
    """A blocked human-decision gate task aged ``hours_ago`` relative to fixed-now."""
    stamp = (_GATE_FIXED_NOW - timedelta(hours=hours_ago)).isoformat()
    return {
        'id': tid,
        'status': 'blocked',
        'title': f'Gate task {tid}',
        'metadata': {'operational_mode': 'gate', 'gate_escalated_at': stamp},
    }


class TestMemoryConsolidatorGateBacklogWiring:
    """MemoryConsolidator.run() files a level-1 reconciliation_stale_gate_backlog
    escalation for a blocked gate task whose gate_escalated_at has aged past 48h,
    and records stage1_gate_backlog_stalled / stage1_gate_backlog_escalated stats.

    Reuses the real-EscalationQueue-on-tmp_path + filtered_task_tree wiring harness
    and freezes datetime.now(UTC) in the memory_consolidator module so the age is
    deterministic.  RED until step-8 wires the gate-backlog block into run().
    """

    def _make_tree(self, tasks: list[dict]) -> FilteredTaskTree:
        return FilteredTaskTree(
            active_tasks=tasks,
            done_tasks=[],
            cancelled_tasks=[],
            done_count=0,
            cancelled_count=0,
            other_count=0,
            total_count=len(tasks),
            max_task_id=0,
        )

    def _base_report(self) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[],
            stats={},
        )

    async def _run(self, stage, monkeypatch, run_id: str) -> StageReport:
        monkeypatch.setattr(
            'fused_memory.reconciliation.stages.memory_consolidator.datetime',
            _FrozenGateDatetime,
        )
        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report())
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(return_value=[]),
            ),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_stale_gate_backlog_files_l1_and_sets_stats(self, tmp_path, monkeypatch):
        """(a) blocked gate aged 49h → one pending L1 gate-backlog + stalled=1, escalated=1."""
        from escalation.queue import EscalationQueue

        stage = make_consolidator(project_root='/tmp/reify')
        queue = EscalationQueue(tmp_path / 'gate_esc')
        stage._escalation_queue = queue
        stage.filtered_task_tree = self._make_tree([_blocked_gate_task('645', hours_ago=49)])

        report = await self._run(stage, monkeypatch, 'run-gate-a')

        pending = queue.get_by_task('645', status='pending', level=1)
        gate_backlog = [
            e for e in pending if e.category == 'reconciliation_stale_gate_backlog'
        ]
        assert len(gate_backlog) == 1, (
            'run() must file exactly one level-1 reconciliation_stale_gate_backlog '
            f'escalation for the >48h blocked gate task; got {pending!r}. '
            'RED: the gate-backlog block is not yet wired into run().'
        )
        assert gate_backlog[0].task_id == '645'
        assert report.stats['stage1_gate_backlog_stalled'] == 1
        assert report.stats['stage1_gate_backlog_escalated'] == 1

    @pytest.mark.asyncio
    async def test_two_cycles_fold_into_one_record(self, tmp_path, monkeypatch):
        """(a2) Two consecutive run() cycles over the same stale gate → ONE record.

        End-to-end proof of the signal this task exists to produce: a gate that
        stays past its threshold accumulates ``dedupe_count`` on a single pending
        escalation instead of vanishing after cycle 1 (old has_open_l1 skip) or
        minting a fresh record every cycle.  ``stage1_gate_backlog_stalled`` keeps
        reporting the gate every cycle; ``stage1_gate_backlog_escalated`` keeps its
        NEW-filings-only meaning and drops to 0 on the fold cycle.
        """
        from escalation.queue import EscalationQueue

        stage = make_consolidator(project_root='/tmp/reify')
        queue = EscalationQueue(tmp_path / 'gate_esc')
        stage._escalation_queue = queue
        stage.filtered_task_tree = self._make_tree([_blocked_gate_task('645', hours_ago=49)])

        report1 = await self._run(stage, monkeypatch, 'run-gate-cycle-1')
        pending = queue.get_pending()
        assert len(pending) == 1
        parent_id = pending[0].id
        assert report1.stats['stage1_gate_backlog_stalled'] == 1
        assert report1.stats['stage1_gate_backlog_escalated'] == 1

        report2 = await self._run(stage, monkeypatch, 'run-gate-cycle-2')

        pending = [
            e for e in queue.get_pending()
            if e.category == 'reconciliation_stale_gate_backlog'
        ]
        assert len(pending) == 1, (
            'cycle 2 must fold, not mint a second record; got '
            f'{[e.id for e in pending]}'
        )
        assert pending[0].id == parent_id, 'the fold target must be the SAME record'
        assert pending[0].dedupe_count == 1

        # The gate is still stalled and still reported as such...
        assert report2.stats['stage1_gate_backlog_stalled'] == 1
        # ...but nothing NEW was filed, so the escalated stat stays new-filings-only.
        # Counting folds here would make it identically equal to _stalled every
        # cycle, destroying the new-vs-recurring distinction for operators.
        assert report2.stats['stage1_gate_backlog_escalated'] == 0

    @pytest.mark.asyncio
    async def test_fresh_gate_no_escalation_stats_zero(self, tmp_path, monkeypatch):
        """(b) control: gate aged 1h (< 48h) → no gate-backlog L1; both stats 0."""
        from escalation.queue import EscalationQueue

        stage = make_consolidator(project_root='/tmp/reify')
        queue = EscalationQueue(tmp_path / 'gate_esc')
        stage._escalation_queue = queue
        stage.filtered_task_tree = self._make_tree([_blocked_gate_task('645', hours_ago=1)])

        report = await self._run(stage, monkeypatch, 'run-gate-b')

        assert not any(
            e.category == 'reconciliation_stale_gate_backlog' for e in queue.get_pending()
        )
        assert report.stats['stage1_gate_backlog_stalled'] == 0
        assert report.stats['stage1_gate_backlog_escalated'] == 0

    @pytest.mark.asyncio
    async def test_none_tree_noops(self, tmp_path, monkeypatch):
        """(c1) filtered_task_tree is None → block no-ops: no escalation, no raise, no stat."""
        from escalation.queue import EscalationQueue

        stage = make_consolidator(project_root='/tmp/reify')
        queue = EscalationQueue(tmp_path / 'gate_esc')
        stage._escalation_queue = queue
        stage.filtered_task_tree = None

        report = await self._run(stage, monkeypatch, 'run-gate-c1')

        assert not any(
            e.category == 'reconciliation_stale_gate_backlog' for e in queue.get_pending()
        )
        assert 'stage1_gate_backlog_stalled' not in report.stats

    @pytest.mark.asyncio
    async def test_an_unavailable_tree_claims_no_gate_backlog(self, tmp_path, monkeypatch):
        """An unknown tree publishes no gate-backlog count, exactly like an unset one."""
        from escalation.queue import EscalationQueue

        stage = make_consolidator(project_root='/tmp/reify')
        stage._escalation_queue = EscalationQueue(tmp_path / 'gate_esc')
        stage.filtered_task_tree = FilteredTaskTree(
            unavailable_reason=TaskTreeUnavailableReason.fetch_error,
        )

        report = await self._run(stage, monkeypatch, 'run-gate-unavailable')

        assert 'stage1_gate_backlog_stalled' not in report.stats, (
            'a zero gate-backlog count over an unknown tree is a false zero claim'
        )
        assert 'stage1_gate_backlog_escalated' not in report.stats

    @pytest.mark.asyncio
    async def test_none_queue_noops(self, monkeypatch):
        """(c2) _escalation_queue is None → block no-ops: no raise, no stat."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage._escalation_queue = None
        stage.filtered_task_tree = self._make_tree([_blocked_gate_task('645', hours_ago=49)])

        report = await self._run(stage, monkeypatch, 'run-gate-c2')

        assert 'stage1_gate_backlog_stalled' not in report.stats


# ---------------------------------------------------------------------------
# task 3084 step-11 (RED) / step-12 (GREEN): resolved-curator-gate sweep wiring
# ---------------------------------------------------------------------------


def _open_gate_task(tid, *, title: str | None = None) -> dict:
    """A blocked human-curator gate task (operational_mode == 'gate')."""
    return {
        'id': tid,
        'status': 'blocked',
        'title': title or f'Gate task {tid}',
        'metadata': {'operational_mode': 'gate'},
    }


class TestCuratorGateResolutionSweepWiring:
    """MemoryConsolidator.run() must sweep open curator gates and APPEND the
    resulting flags to report.items_flagged, surfacing
    report.stats['curator_gate_resolution_scanned'] /
    ['curator_gate_resolution_flags_emitted'] /
    ['curator_gate_resolution_errors'].

    Unlike the other three Stage-1 sweeps (which sit below the filter chain and
    only return int stats), this one EMITS flags — so it must run ABOVE
    dedup_flags, where the appended flags gain cross-cycle recurrence marking
    and honour suppression, and where they can fire the ``if
    report.items_flagged:`` guard on a cycle whose LLM flagged nothing.

    RED until step-12 wires the sweep into run().
    """

    def _base_report(self, items_flagged=None) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=items_flagged if items_flagged is not None else [],
            stats={},
        )

    def _gate_flag(self, tid: str) -> dict:
        return {
            'description': f'gate {tid} already ruled on',
            'severity': 'moderate',
            'actionable': True,
            'task_id': tid,
            'flag_type': 'task_completed_not_reflected',
            'category': 'task_memory_mismatch',
            'cited_memories': [{'memory_id': 'mem-a', 'store': 'mem0'}],
        }

    @pytest.mark.asyncio
    async def test_run_sweeps_gate_ids_and_appends_flag_alongside_llm_flags(self):
        """The sweep's flag joins the LLM's flags and the stats are surfaced."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[
            _open_gate_task('5561'),
            {'id': '4242', 'status': 'pending', 'metadata': {'operational_mode': 'llm'}},
        ])

        llm_flag = {
            'description': 'an unrelated LLM finding',
            'severity': 'minor',
            'task_id': '999',
            'flag_type': 'stale_metadata',
            'category': 'memory_stale',
        }
        base_report = self._base_report(items_flagged=[llm_flag])
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(return_value={
            'flags': [self._gate_flag('5561')],
            'scanned': 1,
            'resolved': 1,
            'errors': 0,
        })

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3084-step11a',
            )

        sweep_mock.assert_awaited_once_with(
            stage.memory, 'test_project', ['5561'],
            # Title-enrichment map (reviewer finding "dead-code", amendment
            # pass): the selector returns bare ids, so without this the flag
            # description can only name the gate by number.  Restricted to the
            # swept ids — the non-gate 4242 must NOT appear.
            tasks_by_id={'5561': _open_gate_task('5561')},
        )
        flag_types = [f.get('flag_type') for f in report.items_flagged]
        assert 'task_completed_not_reflected' in flag_types, (
            'the sweep flag must be appended to report.items_flagged; got '
            f'{report.items_flagged!r}. RED: the sweep is not yet wired into run().'
        )
        assert 'stale_metadata' in flag_types, (
            'the pre-existing LLM flags must survive the append, got '
            f'{report.items_flagged!r}'
        )
        assert report.stats.get('curator_gate_resolution_scanned') == 1, (
            f'expected scanned == 1; got stats={report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_flags_emitted') == 1, (
            f'expected flags_emitted == 1; got stats={report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_errors') == 0, (
            "the sweep's error tally must reach report.stats, else a cycle in "
            'which every gate failed its Qdrant read is indistinguishable from a '
            f'clean cycle that found nothing; got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_appended_flag_reaches_dedup_flags(self):
        """The append happens BEFORE the filter chain, so dedup_flags sees the flag.

        This is what gives the flag a stage1_flag_marker recurrence row and
        makes explicit suppression apply — appending below dedup_flags would
        re-emit it unmarked every cycle forever.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('5561')])

        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(return_value={
            'flags': [self._gate_flag('5561')],
            'scanned': 1,
            'resolved': 1,
            'errors': 0,
        })

        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report()),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=sweep_mock,
            ),
        ):
            await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3084-step11b',
            )

        dedup_mock.assert_awaited_once()
        assert dedup_mock.await_args is not None
        dedup_flags_arg = dedup_mock.await_args.kwargs['flags']
        assert any(
            f.get('flag_type') == 'task_completed_not_reflected'
            for f in dedup_flags_arg
        ), (
            'the swept flag must be in the list handed to dedup_flags, so it gets '
            f'recurrence marking and suppression; got {dedup_flags_arg!r}'
        )

    @pytest.mark.asyncio
    async def test_filter_chain_fires_when_llm_flagged_nothing(self):
        """An LLM cycle with zero flags still runs the chain once the sweep appends one."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('5563')])

        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])
        sweep_mock = AsyncMock(return_value={
            'flags': [self._gate_flag('5563')],
            'scanned': 1,
            'resolved': 1,
            'errors': 0,
        })

        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report(items_flagged=[])),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3084-step11c',
            )

        # Guards that the `if report.items_flagged:` chain fires on the appended
        # flag even when the LLM emitted none of its own.
        dedup_mock.assert_awaited_once()
        assert [f.get('flag_type') for f in report.items_flagged] == [
            'task_completed_not_reflected',
        ], f'got {report.items_flagged!r}'

    @pytest.mark.asyncio
    async def test_sweep_errors_reach_report_stats(self):
        """An all-gates-failed cycle must be distinguishable from a clean empty one.

        Without the errors stat both read scanned=N, flags_emitted=0 — and
        Stage 1's stats blob is fed verbatim into Stage 2's prompt by
        _format_report, so the failure would exist only in the process log
        (reviewer finding "observability", amendment pass).
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[
            _open_gate_task('5561'), _open_gate_task('5563'),
        ])
        sweep_mock = AsyncMock(return_value={
            'flags': [], 'scanned': 2, 'resolved': 0, 'errors': 2,
        })

        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report()),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=sweep_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3084-amend-errors',
            )

        assert report.stats.get('curator_gate_resolution_errors') == 2, (
            f'the sweep error tally must be surfaced; got stats={report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_scanned') == 2
        assert report.stats.get('curator_gate_resolution_flags_emitted') == 0

    @pytest.mark.asyncio
    async def test_real_sweep_runs_against_memory_service_shaped_readers(self):
        """End-to-end with the REAL sweep — only the MemoryService readers are mocked.

        Every other test in this class patches sweep_resolved_curator_gates, so
        the contract between ``self.memory`` (a real MemoryService in
        production, whose readers are
        count_memories_by_metadata(project_id, filters) /
        get_memories_by_metadata(project_id, filters, limit=1000)) and the
        sweep's keyword-only call shape would otherwise only be asserted
        against a duck-typed mock in the sweep's own test file — a signature
        drift on MemoryService would break production with both files green
        (reviewer finding "test-coverage", amendment pass).
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[
            _open_gate_task('5561', title='Gate: adopt the widget policy'),
            {'id': '4242', 'status': 'pending', 'metadata': {'operational_mode': 'llm'}},
        ])
        stage.memory.count_memories_by_metadata = AsyncMock(
            side_effect=lambda project_id, filters: (
                2 if filters == {'source': 'curator_gate_5561'} else 0
            ),
        )
        stage.memory.get_memories_by_metadata = AsyncMock(
            side_effect=lambda project_id, filters: (
                [{'id': 'mem-a'}, {'id': 'mem-b'}]
                if filters == {'source': 'curator_gate_5561'} else []
            ),
        )

        with (
            patch.object(
                BaseStage, 'run', new=AsyncMock(return_value=self._base_report()),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3084-amend-realsweep',
            )

        # The real sweep must reach the real reader signature, by keyword, with
        # the ONLY-source payload filter — and must not probe the non-gate task.
        stage.memory.count_memories_by_metadata.assert_awaited_once_with(
            project_id='test_project', filters={'source': 'curator_gate_5561'},
        )
        gate_flags = [
            f for f in report.items_flagged
            if f.get('flag_type') == 'task_completed_not_reflected'
        ]
        assert len(gate_flags) == 1, (
            f'the real sweep must produce exactly one flag; got {report.items_flagged!r}'
        )
        assert gate_flags[0]['task_id'] == '5561'
        assert gate_flags[0]['cited_memories'] == [
            {'memory_id': 'mem-a', 'store': 'mem0'},
            {'memory_id': 'mem-b', 'store': 'mem0'},
        ]
        assert 'adopt the widget policy' in gate_flags[0]['description'], (
            'the wired-through title map must reach the real flag; got '
            f'{gate_flags[0]["description"]!r}'
        )
        assert report.stats.get('curator_gate_resolution_scanned') == 1
        assert report.stats.get('curator_gate_resolution_flags_emitted') == 1
        assert report.stats.get('curator_gate_resolution_errors') == 0


# ---------------------------------------------------------------------------
# task 3084 step-13 (RED) / step-14 (GREEN): curator-gate sweep wiring guards
# ---------------------------------------------------------------------------


class TestCuratorGateResolutionSweepGuards:
    """Guard/robustness behaviour around the run() curator-gate sweep wiring:

    (a) a sweep failure is swallowed (best-effort, mirroring the three existing
        sweep call sites) — run() still returns a StageReport and
        items_flagged is left untouched.
    (b) all three stat keys are present with value 0 on a REMEDIATION pass, proving
        they are set ABOVE the early-return and never conditionally absent —
        the file's established convention (cf.
        stage1_completion_markers_self_deleted, stage1_cycle_summary_ledger_written),
        which matters because Stage 1's whole report.stats blob is serialized
        verbatim into Stage 2's prompt by _format_report.
    (c) the sweep does NOT run on a remediation pass — that pass re-emits a
        curated list and skips dedup_flags for the same reason.
    (d) filtered_task_tree is None no-ops cleanly with the stats keys at 0.

    RED until step-14 moves the stat pre-init above the early-return and wraps
    the sweep call in a best-effort try/except.
    """

    def _base_report(self, items_flagged=None) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=items_flagged if items_flagged is not None else [],
            stats={},
        )

    async def _run(self, stage, sweep_mock, run_id: str, *, base_report=None) -> StageReport:
        with (
            patch.object(
                BaseStage, 'run',
                new=AsyncMock(return_value=base_report or self._base_report()),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=sweep_mock,
            ),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_sweep_failure_is_swallowed_and_leaves_flags_untouched(self):
        """(a) a raising sweep must not abort the stage or corrupt items_flagged."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('5561')])

        llm_flag = {
            'description': 'an unrelated LLM finding',
            'severity': 'minor',
            'task_id': '999',
            'flag_type': 'stale_metadata',
            'category': 'memory_stale',
        }
        sweep_mock = AsyncMock(side_effect=RuntimeError('qdrant down'))

        report = await self._run(
            stage, sweep_mock, 'run-3084-step13a',
            base_report=self._base_report(items_flagged=[llm_flag]),
        )

        assert isinstance(report, StageReport), (
            'a sweep failure must never abort the stage. '
            'RED: the sweep call site has no try/except.'
        )
        assert [f.get('flag_type') for f in report.items_flagged] == ['stale_metadata'], (
            f'items_flagged must be unchanged by a failed sweep; got {report.items_flagged!r}'
        )

    @pytest.mark.asyncio
    async def test_remediation_pass_has_both_stat_keys_at_zero(self):
        """(b) the keys are set above the early-return, so they are never absent."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'some finding'}]
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('5561')])
        sweep_mock = AsyncMock(return_value={
            'flags': [], 'scanned': 0, 'resolved': 0, 'errors': 0,
        })

        report = await self._run(stage, sweep_mock, 'run-3084-step13b')

        assert report.stats.get('curator_gate_resolution_scanned') == 0, (
            'the stat must be present at 0 on a remediation pass — Stage 1 stats '
            f'are serialized verbatim into Stage 2s prompt; got {report.stats!r}. '
            'RED: the pre-init sits below the remediation early-return.'
        )
        assert report.stats.get('curator_gate_resolution_flags_emitted') == 0, (
            f'the flags_emitted stat must likewise be present at 0; got {report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_errors') == 0, (
            f'the errors stat must likewise be present at 0; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_remediation_pass_never_sweeps(self):
        """(c) a remediation pass re-emits a curated list — it must not sweep."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'some finding'}]
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('5561')])
        sweep_mock = AsyncMock(return_value={
            'flags': [], 'scanned': 0, 'resolved': 0, 'errors': 0,
        })

        await self._run(stage, sweep_mock, 'run-3084-step13c')

        sweep_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_none_filtered_task_tree_noops_with_stats_at_zero(self):
        """(d) no task tree -> no sweep, no raise, and both keys still present at 0."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = None
        sweep_mock = AsyncMock(return_value={
            'flags': [], 'scanned': 0, 'resolved': 0, 'errors': 0,
        })

        report = await self._run(stage, sweep_mock, 'run-3084-step13d')

        sweep_mock.assert_not_awaited()
        assert report.stats.get('curator_gate_resolution_scanned') == 0, (
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_flags_emitted') == 0, (
            f'got stats={report.stats!r}'
        )
        assert report.stats.get('curator_gate_resolution_errors') == 0, (
            f'got stats={report.stats!r}'
        )


# ---------------------------------------------------------------------------
# Stage-1 phantom-citation recurrence, end-to-end through the RRS path
# (task 2979; reproduces recon finding 171a76e1, run 2026-07-28)
# ---------------------------------------------------------------------------


class TestStage1PhantomCitationRecurrenceRegression:
    """The exact 171a76e1 shape, driven through MemoryConsolidator.run() with an
    ACTIVE ReconReportState — the RRS path, not the JSON fallback.

    Finding 171a76e1's prose named three memory ids and its cited_memories
    carried those three PLUS a fourth (b47ded9b-…) that appeared nowhere in the
    prose and did not resolve. Task 2978's verification pass was supposed to
    strip it. It did — but only from the throwaway projection
    ``get_assembled_report`` builds fresh per finding
    (``'cited_memories': list(f.cited_memories)``). The authoritative _Finding
    and its already-persisted SQLite row — written inside the CLI subprocess at
    add_finding/cite_memory/complete time, strictly BEFORE verification ran —
    kept the phantom, so the two stores permanently disagreed and a consumer
    reading recon_report state still saw b47ded9b-….

    This drives the real ordering: the (mocked) subprocess files the finding and
    its four citations into RRS and completes, THEN BaseStage.run() assembles
    and verifies. Both halves are asserted — the returned StageReport AND the
    recon_report state the harness leaves behind.
    """

    # Stand-ins for the run's real ids, named so the regression stays traceable.
    _RUN_ID = 'run-171a76e1-recurrence'
    _CITED_IN_PROSE = (
        'aaaaaaaa-1111-4111-8111-111111111111',
        'bbbbbbbb-2222-4222-8222-222222222222',
        'cccccccc-3333-4333-8333-333333333333',
    )
    # The id that appeared in cited_memories but nowhere in the prose, and that
    # get_memory_by_id cannot resolve.
    _PHANTOM = 'b47ded9b-4444-4444-8444-444444444444'

    class _CiteTimeMemoryService:
        """cite_memory's existence check passes for every id (as it did in the
        real run); the later get_memory_by_id re-resolution is what discovers
        the phantom — the TOCTOU a cite-time-only check structurally cannot
        catch."""

        async def get_memory(self, memory_id, project_id, store):
            return {'category': 'observations_and_summaries', 'agent_id': 'x', 'created_at': 'n'}

    def _make_state(self):
        from fused_memory.server.recon_report import ReconReportState

        return ReconReportState(
            ttl_seconds=300,
            clock=lambda: 0.0,
            memory_service=self._CiteTimeMemoryService(),
        )

    async def _run(self, state):
        """Drive MemoryConsolidator.run() with *state* active."""
        from unittest.mock import patch as _patch

        from fused_memory.reconciliation.cli_stage_runner import StageResult

        config = ReconciliationConfig()
        memory_mock = AsyncMock()
        memory_mock.get_episodes = AsyncMock(return_value=[])
        memory_mock.mem0 = AsyncMock()
        memory_mock.mem0.get_all = AsyncMock(return_value={'results': []})
        memory_mock.get_status = AsyncMock(return_value={})
        # Same auto-mock hazard as make_consolidator; see the note there.
        memory_mock.graphiti.enumerate_all_valid_edges = AsyncMock(
            return_value=({}, complete_paged_read()),
        )

        async def _resolve(project_id, memory_id):
            # The three prose-cited ids resolve; the phantom does not.
            if memory_id in self._CITED_IN_PROSE:
                return {'id': memory_id, 'content': 'x', 'metadata': {}}
            return None

        memory_mock.get_memory_by_id = AsyncMock(side_effect=_resolve)

        stage = MemoryConsolidator(
            StageId.memory_consolidator,
            memory_mock,
            AsyncMock(),  # taskmaster
            AsyncMock(),  # journal
            config,
            scope=make_scope('test_project', '/tmp/test'),
            recon_report_state=state,
        )
        stage.episode_limit = 5
        stage.memory_limit = 10
        # Remediation mode: run() early-returns right after super().run(),
        # isolating this from the full-path filter chain.
        stage.remediation_findings = [{'description': 'remediation'}]

        async def _fake_cli(**_kwargs):
            """Stand in for the CLI subprocess: file the finding + its four
            citations into recon_report state and complete — exactly the writes
            the real agent makes, all strictly BEFORE verification runs."""
            finding_id = state.add_finding(
                run_id=self._RUN_ID,
                severity='moderate',
                category='memory_stale',
                description=(
                    'Three canonical entries are stale: '
                    + ', '.join(self._CITED_IN_PROSE)
                ),
                suggested_action='refresh them',
                actionable=True,
                task_id='42',
                flag_type='orphaned_knowledge',
            )['finding_id']
            for memory_id in (*self._CITED_IN_PROSE, self._PHANTOM):
                await state.cite_memory(self._RUN_ID, finding_id, memory_id, 'mem0')
            state.complete(self._RUN_ID, summary='s')
            return StageResult(report={}, success=True)

        with (
            _patch(
                'fused_memory.reconciliation.stages.base.run_stage_via_cli',
                new=AsyncMock(side_effect=_fake_cli),
            ),
            _patch.object(stage, 'assemble_payload', new=AsyncMock(return_value='payload')),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=self._RUN_ID,
            )

    @pytest.mark.asyncio
    async def test_phantom_stripped_from_returned_report(self):
        """The returned StageReport carries only the three resolving ids, names
        the phantom in citation_failures, and counts 1 dropped / 3 verified."""
        state = self._make_state()
        report = await self._run(state)

        finding = report.items_flagged[0]
        assert [c['memory_id'] for c in finding['cited_memories']] == list(self._CITED_IN_PROSE)
        assert finding['citation_failures'] == [
            {'memory_id': self._PHANTOM, 'store': 'mem0', 'reason': 'memory_not_found'},
        ]
        assert report.stats['stage1_phantom_citations_dropped'] == 1
        assert report.stats['stage1_citations_verified'] == 3
        assert report.stats['stage1_citation_verification_errors'] == 0

    @pytest.mark.asyncio
    async def test_phantom_also_stripped_from_the_recon_report_state(self):
        """The SAME correction is visible in the recon_report state the harness
        leaves behind — not just in the returned StageReport.

        This is the half that was broken: verification mutated only the fresh
        projection get_assembled_report built, so the authoritative _Finding
        kept b47ded9b-… and any consumer reading recon_report state still saw
        the phantom.
        """
        state = self._make_state()
        await self._run(state)

        durable = state.get_findings_for_run(self._RUN_ID)
        assert len(durable) == 1
        assert [c['memory_id'] for c in durable[0]['cited_memories']] == list(
            self._CITED_IN_PROSE
        ), (
            'the authoritative _Finding still carries the phantom — verification '
            'corrected only the throwaway projection'
        )
        assert durable[0]['citation_failures'] == [
            {'memory_id': self._PHANTOM, 'store': 'mem0', 'reason': 'memory_not_found'},
        ]


# ---------------------------------------------------------------------------
# filter_style_only_authorship_flags wiring (task 3138)
# ---------------------------------------------------------------------------


class TestStyleOnlyAuthorshipFlagWiring:
    """MemoryConsolidator.run() must apply filter_style_only_authorship_flags to
    items_flagged (task 3138), dropping an injection/fabrication flag whose
    cited entry is provably house-authored, and surfacing
    report.stats['style_only_authorship_flags_dropped'].

    Closes reify esc-5564-1: Stage 1 flagged its OWN earlier consolidator
    output (agent_id ``recon-stage-memory_consolidator``) as "possibly
    injected/fabricated" because the imperative writing style looked foreign —
    it never checked the stored agent_id.

    RED until step-10 wires filter_style_only_authorship_flags into run() and
    sets the stat.
    """

    _HOUSE_MEMORY_ID = '11111111-2222-3333-4444-555555555555'
    _FOREIGN_MEMORY_ID = '99999999-8888-7777-6666-555555555555'

    def _make_authorship_flag(self, memory_id: str) -> dict:
        return {
            'task_id': None,
            'category': 'memory_quality',
            'flag_type': 'possible_injection',
            'description': (
                f'Entry {memory_id} is written in a terse imperative voice unlike '
                'the rest of the corpus — possibly injected or fabricated content.'
            ),
            'suggested_action': 'Review the entry and delete it if unattributable.',
            'cited_memories': [
                {'memory_id': memory_id, 'store': 'mem0', 'metadata_fingerprint': {}},
            ],
        }

    @staticmethod
    def _record(memory_id: str, agent_id: str) -> dict:
        """A get_memory_by_id record — ``metadata`` is the raw Qdrant payload,
        which still carries the top-level agent_id mem0 promotes out of
        metadata on the search/get paths."""
        return {
            'id': memory_id,
            'content': 'Always cite the memory id when flagging a consolidation gap.',
            'metadata': {'project_id': 'test_project', 'agent_id': agent_id},
        }

    @pytest.mark.asyncio
    async def test_house_authored_flag_dropped_and_foreign_survives_annotated(self):
        """esc-5564-1 end-to-end: the self-flagged finding is dropped, the
        genuinely-foreign one survives carrying its provenance annotation, and
        the filter runs BEFORE dedup_flags."""
        stage = make_consolidator(project_root='/tmp/reify')
        records = {
            self._HOUSE_MEMORY_ID: self._record(
                self._HOUSE_MEMORY_ID, 'recon-stage-memory_consolidator',
            ),
            self._FOREIGN_MEMORY_ID: self._record(
                self._FOREIGN_MEMORY_ID, 'attacker-xyz',
            ),
        }
        stage.memory.get_memory_by_id = AsyncMock(
            side_effect=lambda _project_id, memory_id: records[memory_id],
        )

        house_flag = self._make_authorship_flag(self._HOUSE_MEMORY_ID)
        foreign_flag = self._make_authorship_flag(self._FOREIGN_MEMORY_ID)

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[house_flag, foreign_flag],
            stats={},
        )
        # dedup_flags passes everything through unchanged, and records what it
        # was handed so the ordering assertion below can inspect it.
        seen_by_dedup: list[list[dict]] = []

        async def _dedup(**kw):
            seen_by_dedup.append(list(kw['flags']))
            return kw['flags']

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=_dedup),
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3138-step9',
            )

        # StageReport is a pydantic model and copies the flag dicts at
        # construction, so the pipeline never touches the locals above — match
        # survivors by cited memory_id rather than by object identity.
        survivors_by_memory_id = {
            f['cited_memories'][0]['memory_id']: f for f in report.items_flagged
        }
        assert self._HOUSE_MEMORY_ID not in survivors_by_memory_id, (
            'A possible_injection flag whose cited entry was authored by '
            "'recon-stage-memory_consolidator' must be DROPPED — Stage 1 "
            f'flagging its own output on style alone; got {report.items_flagged!r}. '
            'RED: filter_style_only_authorship_flags is not yet wired into run().'
        )
        assert self._FOREIGN_MEMORY_ID in survivors_by_memory_id, (
            'The genuinely-foreign-authored flag must SURVIVE; got '
            f'{report.items_flagged!r}'
        )
        survivor = survivors_by_memory_id[self._FOREIGN_MEMORY_ID]
        assert survivor['authorship_provenance'] == {
            'checked': [
                {
                    'memory_id': self._FOREIGN_MEMORY_ID,
                    'agent_id': 'attacker-xyz',
                    'classification': 'foreign',
                },
            ],
            'decision': 'kept_foreign_author',
        }, (
            'The surviving flag must carry the agent_id the gate actually checked '
            f'as a field (INV-2); got {survivor.get("authorship_provenance")!r}'
        )
        assert report.stats.get('style_only_authorship_flags_dropped') == 1, (
            "run() must set report.stats['style_only_authorship_flags_dropped'] = 1 "
            f'when one house-authored flag is dropped; got stats={report.stats!r}. '
            'RED: stat not yet surfaced.'
        )

        # Ordering: the filter must run BEFORE dedup_flags, so a dropped flag is
        # picked up by the marker-reclaim tail and its Stage-2 marker
        # acknowledged. If it ran after, dedup_flags would still see the flag.
        assert seen_by_dedup, 'dedup_flags was never called'
        dedup_input_memory_ids = {
            f['cited_memories'][0]['memory_id'] for f in seen_by_dedup[0]
        }
        assert self._HOUSE_MEMORY_ID not in dedup_input_memory_ids, (
            'filter_style_only_authorship_flags must run BEFORE dedup_flags — '
            'landing it after would drop the flag outside the _pre_filter_flags '
            'snapshot window and strand its Stage-2 disposition marker; got '
            f'dedup_flags input={seen_by_dedup[0]!r}'
        )

    @pytest.mark.asyncio
    async def test_stat_is_zero_when_nothing_is_dropped(self):
        """The stat is always surfaced, so a 0 is legibly 'ran, dropped nothing'
        rather than 'never ran'."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.memory.get_memory_by_id = AsyncMock(
            return_value=self._record(self._FOREIGN_MEMORY_ID, 'attacker-xyz'),
        )
        foreign_flag = self._make_authorship_flag(self._FOREIGN_MEMORY_ID)

        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[foreign_flag],
            stats={},
        )

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-3138-step9b',
            )

        assert len(report.items_flagged) == 1, (
            f'the foreign-authored flag must survive; got {report.items_flagged!r}'
        )
        assert report.stats.get('style_only_authorship_flags_dropped') == 0, (
            f'expected the stat present and 0; got stats={report.stats!r}'
        )


# ---------------------------------------------------------------------------
# ---- task 3476 step-11 ----
# RED: MemoryConsolidator.run() must apply filter_accounted_cluster_growth_flags.
# ---------------------------------------------------------------------------


class TestAccountedClusterGrowthWiring:
    """MemoryConsolidator.run() must apply filter_accounted_cluster_growth_flags
    to items_flagged (task 3476), dropping a duplicate-cluster-growth finding
    whose cited memory UUID is already written into the referenced gate task's
    description body, and surfacing
    report.stats['accounted_cluster_growth_flags_dropped'].

    Hardens against the run-df364849-21e9-4f54-b802-a126a49eba97 /
    finding-96a14765 incident, in which 2 of 3 such flags were FALSE POSITIVES:
    Stage 1 diffed the candidate UUID against a title-derived COUNT rather than
    the task's current body, and task 3417's title still reads "(3 primary + 3
    secondary entries)" while its body already lists the "new" UUID verbatim.

    RED until step-12 wires the filter into run() and sets the stat.
    """

    _UUID = '03b783d5-dc00-441a-af9d-05b0e636b668'

    def _make_growth_flag(self, memory_id: str | None = None) -> dict:
        mid = memory_id or self._UUID
        return {
            'task_id': '3417',
            'category': 'memory_duplicate',
            'flag_type': 'procedural_knowledge_cluster_growth',
            'description': (
                'Cluster has grown beyond the 3 primary + 3 secondary entries '
                f'tracked by gate task 3417: mem0 {mid} is unaccounted.'
            ),
            'cited_memories': [{'memory_id': mid, 'store': 'mem0'}],
        }

    def _make_gate_task(self) -> dict:
        return {
            'id': 3417,
            'title': (
                'Human gate: consolidate npx-pyright EACCES procedural_knowledge '
                'cluster (3 primary + 3 secondary entries)'
            ),
            'description': (
                'Primary entries:\n'
                '  1. mem0 aaaaaaaa-0000-4c01-baa0-b7851d2376cb\n'
                '  2. mem0 bbbbbbbb-0000-4c01-baa0-b7851d2376cb\n'
                f'  3. mem0 {self._UUID} (2026-08-01T00:20)\n'
            ),
            'details': '',
        }

    async def _run(self, stage, flags: list[dict], run_id: str):
        """Run the stage over *flags* with dedup_flags neutralised."""
        base_report = StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=list(flags),
            stats={},
        )
        # dedup_flags passes all flags through unchanged so the new filter's
        # effect is observable in isolation.
        dedup_mock = AsyncMock(side_effect=lambda **kw: kw['flags'])

        with (
            patch.object(BaseStage, 'run', new=AsyncMock(return_value=base_report)),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=dedup_mock,
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )
        return report, dedup_mock

    @pytest.mark.asyncio
    async def test_accounted_growth_flag_dropped_and_benign_survives(self):
        """The 3417 false positive is dropped; a benign finding survives."""
        stage = make_consolidator(project_root='/tmp/reify')
        assert stage.taskmaster is not None  # AsyncMock() from make_consolidator
        stage.taskmaster.get_task = AsyncMock(return_value=self._make_gate_task())

        growth_flag = self._make_growth_flag()
        benign_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }

        report, _ = await self._run(
            stage, [growth_flag, benign_flag], 'run-3476-step11',
        )

        assert growth_flag not in report.items_flagged, (
            'the cluster-growth finding must be DROPPED when gate task 3417\'s '
            'description body already lists the cited UUID; got '
            f'items_flagged={report.items_flagged!r}. '
            'RED: filter_accounted_cluster_growth_flags is not yet wired into run().'
        )
        assert benign_flag in report.items_flagged, (
            f'Benign missing_deliverable flag must survive; got {report.items_flagged!r}'
        )
        assert report.stats.get('accounted_cluster_growth_flags_dropped') == 1, (
            "run() must set report.stats['accounted_cluster_growth_flags_dropped'] "
            f'= 1 when one accounted finding is dropped; got stats={report.stats!r}. '
            'RED: stat not yet surfaced.'
        )

    @pytest.mark.asyncio
    async def test_stat_is_present_and_zero_when_growth_is_genuine(self):
        """The stat must never be conditionally absent (always-present convention)."""
        stage = make_consolidator(project_root='/tmp/reify')
        assert stage.taskmaster is not None
        stage.taskmaster.get_task = AsyncMock(return_value=self._make_gate_task())

        # A genuine growth flag: the cited UUID is NOT in the gate task's body.
        genuine_flag = self._make_growth_flag(
            memory_id='deadbeef-9999-4c01-baa0-b7851d2376cb',
        )

        report, _ = await self._run(stage, [genuine_flag], 'run-3476-step11-zero')

        assert genuine_flag in report.items_flagged, (
            'a genuine growth finding (cited UUID absent from the body) must '
            f'SURVIVE; got items_flagged={report.items_flagged!r}'
        )
        assert 'accounted_cluster_growth_flags_dropped' in report.stats, (
            'the stat must be present on EVERY run, not only when something is '
            f'dropped; got stats={report.stats!r}'
        )
        assert report.stats['accounted_cluster_growth_flags_dropped'] == 0, (
            f'nothing was dropped, so the stat must be 0; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_filter_runs_before_dedup_flags(self):
        """Position is load-bearing: a dropped flag must never reach dedup_flags.

        dedup_flags internally writes a stage1_flag_marker per surviving flag,
        so a flag dropped AFTER it would leave marker churn behind.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        assert stage.taskmaster is not None
        stage.taskmaster.get_task = AsyncMock(return_value=self._make_gate_task())

        growth_flag = self._make_growth_flag()
        benign_flag = {
            'task_id': '100',
            'flag_type': 'missing_deliverable',
            'description': 'Task 100 has no deliverable',
        }

        _, dedup_mock = await self._run(
            stage, [growth_flag, benign_flag], 'run-3476-step11-order',
        )

        dedup_mock.assert_awaited_once()
        assert dedup_mock.await_args is not None
        passed_flags = dedup_mock.await_args.kwargs['flags']
        assert growth_flag not in passed_flags, (
            'the dropped flag must never reach dedup_flags — dropping it after '
            'dedup would leave a stage1_flag_marker behind; got '
            f'flags={passed_flags!r}'
        )
        assert benign_flag in passed_flags, (
            f'the benign flag must reach dedup_flags; got flags={passed_flags!r}'
        )


def _always_escalates_task(tid) -> dict:
    """A blocked human gate carrying ONLY metadata.always_escalates.

    The population ``curator_gate_resolution_sweep.extract_open_gate_task_ids``
    provably misses (it filters on ``operational_mode`` alone) — produced when
    the operational-routing coercion turns a task into a pure human gate while
    leaving ``operational_mode='llm'`` in place.
    """
    return {
        'id': tid,
        'status': 'blocked',
        'title': f'Gate task {tid}',
        'metadata': {'always_escalates': True},
    }


class TestGateOwnedActionPhrasingWiring:
    """MemoryConsolidator.run() must normalize gate-owned suggested_actions
    (task 4814), prepending CANONICAL_HUMAN_GATE_ACTION to any surviving
    finding whose cited task is a human decision gate, and surfacing
    report.stats['gate_owned_suggested_actions_normalized'].

    Closes autopilot_video run 8b2d3371, Stage 1 findings 640d4ceb (task 645)
    and 66af9601 (task 652): Stage 1 phrased a gate-owned finding's
    suggested_action as "Stage 2 or operator should decide ...", and Stage 2 —
    which holds update_task/set_task_status — had to catch and correct it.
    The recurring cost is that Stage 2 must catch it EVERY cycle; the code
    gate removes that need.

    RED until step-10 wires the normalizer into run() and sets the stat.
    """

    _STAT = 'gate_owned_suggested_actions_normalized'
    _AMBIGUOUS = (
        'Stage 2 or operator should decide whether to enumerate the remaining '
        'members and extend the gate.'
    )

    def _base_report(self, items_flagged=None) -> StageReport:
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=items_flagged if items_flagged is not None else [],
            stats={},
        )

    def _citing_flag(self, tid: str) -> dict:
        """An LLM-shaped finding citing *tid* only through cited_tasks.

        The run-8b2d3371 shape: ``task_id`` is None and the gate is reachable
        only through the authoritative ``cited_tasks`` key.
        """
        return {
            'description': f'Gate {tid} has an unresolved membership question.',
            'severity': 'moderate',
            'actionable': True,
            'task_id': None,
            'flag_type': 'task_memory_divergence',
            'category': 'task_memory_mismatch',
            'cited_tasks': [
                {'project_id': 'test_project', 'task_id': tid, 'title': f'Gate {tid}'},
            ],
            'suggested_action': self._AMBIGUOUS,
        }

    async def _run(self, stage, items_flagged=None, run_id='run-4814-step9'):
        """Drive run() with dedup_flags passing everything through unchanged.

        The curator-gate sweep is stubbed to emit nothing so each test below
        asserts one thing.  Left UNSTUBBED it appends a real
        build_gate_resolution_flag for any gate task in the tree — see
        ``test_carve_out_holds_against_the_live_sweep_in_production_ordering``,
        which deliberately does not stub it.
        """
        with (
            patch.object(
                BaseStage, 'run',
                new=AsyncMock(return_value=self._base_report(items_flagged)),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
            patch(
                'fused_memory.reconciliation.stages.memory_consolidator.sweep_resolved_curator_gates',
                new=AsyncMock(return_value={
                    'flags': [], 'scanned': 0, 'resolved': 0, 'errors': 0,
                }),
            ),
        ):
            return await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id=run_id,
            )

    @pytest.mark.asyncio
    async def test_stat_present_and_zero_on_a_run_that_flagged_nothing(self):
        """The stat is ALWAYS present, so a consumer needs no .get(..., 0)."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])

        report = await self._run(stage, items_flagged=[])

        assert report.stats.get(self._STAT) == 0, (
            f'{self._STAT} must be pre-initialised to 0 on every run — the '
            'always-present stats convention (tasks 2312 / 2229 / 3084) — so a '
            f'consumer never needs a default; got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_stat_present_and_zero_on_a_remediation_pass(self):
        """A remediation pass returns early, and the pre-init must sit ABOVE that return."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.remediation_findings = [{'description': 'fix this'}]
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])

        report = await self._run(stage, items_flagged=[])

        assert report.stats.get(self._STAT) == 0, (
            f'{self._STAT} must be present and 0 on a remediation pass — the '
            'pre-init belongs above the `if self.remediation_findings is not '
            f'None: return report` early return; got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_gate_owned_finding_gets_the_canonical_sentence_prepended(self):
        """End-to-end run-8b2d3371 repair: the ambiguous action is corrected."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])

        report = await self._run(stage, items_flagged=[self._citing_flag('645')])

        assert len(report.items_flagged) == 1, (
            'the normalizer must never DROP a finding — it is a phrasing '
            f'correction, not a filter; got {report.items_flagged!r}'
        )
        action = report.items_flagged[0]['suggested_action']
        assert action.startswith(CANONICAL_HUMAN_GATE_ACTION), (
            'a finding citing an operational_mode=gate task must lead with the '
            'canonical human-gate sentence, so Stage 2 meets it before the '
            f'ambiguous text; got {action[:140]!r}. RED: '
            'normalize_gate_owned_suggested_actions is not yet wired into run().'
        )
        assert self._AMBIGUOUS in action, (
            "the model's original text must be preserved after the prefix — it "
            'is the finding evidence, and a lossy correction is unreviewable'
        )
        assert report.stats.get(self._STAT) == 1, (
            f'exactly one finding was corrected; got stats={report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_normalization_leaves_the_dedup_signature_fields_untouched(self):
        """task_id / flag_type / cited_tasks survive the pass unchanged.

        Those three ARE ``compute_flag_signature``'s key, so leaving them alone
        is what keeps cross-cycle dedup, suppression and the
        ``stage1_flag_markers_acknowledged`` diff unaffected by this task.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])
        flag = self._citing_flag('645')

        report = await self._run(stage, items_flagged=[flag])

        survivor = report.items_flagged[0]
        assert survivor['task_id'] == flag['task_id'], 'task_id must be untouched'
        assert survivor['flag_type'] == flag['flag_type'], 'flag_type must be untouched'
        assert survivor['cited_tasks'] == flag['cited_tasks'], (
            'cited_tasks must be untouched — it is the authoritative half of '
            'compute_flag_signature, and perturbing it would silently break '
            'cross-cycle dedup and the flag-marker acknowledgment diff'
        )

    @pytest.mark.asyncio
    async def test_always_escalates_only_task_is_also_normalized(self):
        """The population extract_open_gate_task_ids provably misses.

        A task carrying only ``always_escalates=True`` is just as much a human
        decision gate; reusing the mode-only sibling selector would leave this
        finding uncorrected.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(
            active_tasks=[_always_escalates_task('652')],
        )

        report = await self._run(stage, items_flagged=[self._citing_flag('652')])

        assert report.items_flagged[0]['suggested_action'].startswith(
            CANONICAL_HUMAN_GATE_ACTION,
        ), (
            'an always_escalates-only task is a human gate too — the mode-only '
            'sibling selector would miss it, which is why task 4814 has its own; '
            f'got {report.items_flagged[0]["suggested_action"][:140]!r}'
        )
        assert report.stats.get(self._STAT) == 1, (
            f'the always_escalates finding must be counted; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_none_filtered_task_tree_normalizes_nothing_and_does_not_raise(self):
        """No task tree -> no structured gate fact to read -> no correction."""
        stage = make_consolidator(project_root='/tmp/reify')
        assert stage.filtered_task_tree is None, 'guard: the factory default is None'

        report = await self._run(stage, items_flagged=[self._citing_flag('645')])

        assert report.items_flagged[0]['suggested_action'] == self._AMBIGUOUS, (
            'with no task tree there is no gate fact to key on, so the finding '
            f'must pass through unchanged; got {report.items_flagged[0]!r}'
        )
        assert report.stats.get(self._STAT) == 0, (
            f'nothing can be normalized without a task tree; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_finding_citing_a_non_gate_task_is_left_alone(self):
        """Over-selection would rewrite a finding no human owns."""
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[
            _open_gate_task('645'),
            {'id': '4242', 'status': 'pending', 'metadata': {'operational_mode': 'llm'}},
        ])

        report = await self._run(stage, items_flagged=[self._citing_flag('4242')])

        assert report.items_flagged[0]['suggested_action'] == self._AMBIGUOUS, (
            'a finding citing a NON-gate task must be returned unchanged — the '
            'selector is strict precisely so it can only under-select; got '
            f'{report.items_flagged[0]!r}'
        )
        assert report.stats.get(self._STAT) == 0, (
            f'no gate-owned finding means the stat stays 0; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_finding_citing_a_foreign_projects_task_is_left_alone(self):
        """run() must thread its own project_id into the cited-task match.

        The gate ids come from the LOCAL task tree, while a cited_tasks entry
        carries its own project_id and foreign citations are routine (see
        flag_dedup._resolve_live_cross_project_fix_task).  Task ids are small
        per-project integers, so a foreign citation colliding with a local gate
        id is a matter of time — and it would tell Stage 2 that "no
        reconciliation stage may decide this" about a foreign, non-gate,
        legitimately actionable task.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])
        flag = self._citing_flag('645')
        flag['cited_tasks'][0]['project_id'] = 'know_live'

        report = await self._run(stage, items_flagged=[flag])

        assert report.items_flagged[0]['suggested_action'] == self._AMBIGUOUS, (
            "know_live's task 645 is not test_project's gate 645, so the "
            f'finding must pass through unchanged; got {report.items_flagged[0]!r}'
        )
        assert report.stats.get(self._STAT) == 0, (
            f'a foreign citation must not be counted; got {report.stats!r}'
        )

    @pytest.mark.asyncio
    async def test_carve_out_holds_against_the_live_sweep_in_production_ordering(self):
        """The REAL curator-gate flag, appended by the REAL sweep, is not normalized.

        Deliberately does NOT stub sweep_resolved_curator_gates, so the
        GATE_RESOLUTION_FLAG_TYPE flag reaches the normalizer the way it does
        in production — appended upstream, by the sweep, for a gate task that
        is by construction in the gate id set the normalizer is keying on.

        This is what makes ground 2 of the normalizer's placement comment a
        fact rather than an argument: the carve-out is exercised on the real
        builder's output in the real chain order, not only against a fixture.
        Without it, this task would ship a rule contradicting a live sibling
        flag whose suggested_action legitimately asks Stage 2 to transcribe a
        ruling a human curator ALREADY recorded.
        """
        stage = make_consolidator(project_root='/tmp/reify')
        stage.filtered_task_tree = FilteredTaskTree(active_tasks=[_open_gate_task('645')])
        stage.memory.count_memories_by_metadata = AsyncMock(return_value=1)
        stage.memory.get_memories_by_metadata = AsyncMock(return_value=[{'id': 'mem-a'}])

        with (
            patch.object(
                BaseStage, 'run',
                new=AsyncMock(return_value=self._base_report([self._citing_flag('645')])),
            ),
            patch(
                'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
                new=AsyncMock(side_effect=lambda **kw: kw['flags']),
            ),
        ):
            report = await stage.run(
                events=[],
                watermark=Watermark(project_id='test_project'),
                prior_reports=[],
                run_id='run-4814-carveout',
            )

        by_type = {f['flag_type']: f for f in report.items_flagged}
        assert set(by_type) == {'task_memory_divergence', GATE_RESOLUTION_FLAG_TYPE}, (
            'guard on the scenario itself: this only tests the carve-out if the '
            'live sweep actually appended its flag alongside the LLM one; got '
            f'{report.items_flagged!r}'
        )

        carved = by_type[GATE_RESOLUTION_FLAG_TYPE]
        assert CANONICAL_HUMAN_GATE_ACTION not in carved['suggested_action'], (
            f'the {GATE_RESOLUTION_FLAG_TYPE} flag must be left alone — its '
            'suggested_action deliberately asks Stage 2 to set the gate task\'s '
            'status, because it is transcribing a ruling a human curator ALREADY '
            f'recorded; got {carved["suggested_action"]!r}'
        )
        assert 'gate_owned_action_normalized' not in carved, (
            'the carved-out flag must not even be marked as normalized'
        )

        assert by_type['task_memory_divergence']['suggested_action'].startswith(
            CANONICAL_HUMAN_GATE_ACTION,
        ), 'the LLM finding citing the same gate IS still corrected'
        assert report.stats.get(self._STAT) == 1, (
            'exactly one of the two flags citing gate 645 is normalized; got '
            f'stats={report.stats!r}'
        )


class TestStage1LiveStateFreshnessSection:
    """The Stage-1 live-state freshness section (task 5271) renders its benign
    deleter list as the shared recon_self_model.format_mem0_tombstone_deleters()
    list, built from the tuple the code-side sweep_deletion_guard reads, so the
    two cannot drift apart."""

    def _section(self) -> str:
        from fused_memory.reconciliation.prompts.stage1 import (
            LIVE_STATE_FRESHNESS_HEADING,
            STAGE1_SYSTEM_PROMPT,
        )

        start = STAGE1_SYSTEM_PROMPT.index(LIVE_STATE_FRESHNESS_HEADING)
        end = STAGE1_SYSTEM_PROMPT.find('\n## ', start + len(LIVE_STATE_FRESHNESS_HEADING))
        return STAGE1_SYSTEM_PROMPT[start:] if end == -1 else STAGE1_SYSTEM_PROMPT[start:end]

    def test_heading_occurs_exactly_once(self):
        from fused_memory.reconciliation.prompts.stage1 import (
            LIVE_STATE_FRESHNESS_HEADING,
            STAGE1_SYSTEM_PROMPT,
        )

        assert STAGE1_SYSTEM_PROMPT.count(LIVE_STATE_FRESHNESS_HEADING) == 1

    def test_section_renders_the_shared_deleter_list(self):
        from fused_memory.reconciliation.recon_self_model import format_mem0_tombstone_deleters

        deleters = format_mem0_tombstone_deleters()
        assert deleters in self._section(), (
            f'the section must render the shared deleter list {deleters!r}'
        )


# ---------------------------------------------------------------------------
# Task 4874 (#3935): reify run 6aa50844 deferred a disposition because "task/5891
# is live (worktree, orchestrator)" while its own payload's Live-Workflow Signals
# section listed nothing. Stage 1 annotates such a finding, never drops it.
# ---------------------------------------------------------------------------

_CITATION_INCIDENT = (
    'Live-Workflow Signals show task/5891 is live (worktree, orchestrator); '
    'deferring disposition'
)
_CITATION_STAT = 'stage1_live_workflow_citation_contradictions'
_CITATION_ANNOTATION = 'live_workflow_citation_contradictions'


def _citing_flag(description: str) -> dict:
    return {
        'task_id': '5891',
        'flag_type': 'deferred_disposition',
        'severity': 'info',
        'description': description,
    }


def _unrelated_flag() -> dict:
    return {
        'task_id': '100',
        'flag_type': 'missing_deliverable',
        'severity': 'info',
        'description': 'Task 100 has no deliverable',
    }


def _active_tree(*task_ids: int) -> FilteredTaskTree:
    return FilteredTaskTree(
        active_tasks=[{'id': task_id, 'status': 'in-progress'} for task_id in task_ids],
        total_count=len(task_ids),
        max_task_id=max(task_ids),
    )


def _stub_live_workflow_probes(
    monkeypatch: pytest.MonkeyPatch, *, worktree_live: frozenset[str] = frozenset(),
) -> None:
    """Nothing has landed; only the tasks in *worktree_live* have a live worktree."""

    async def detect(task_id, project_root, **_kwargs):
        live = task_id in worktree_live
        return WorkflowLiveness(
            is_live=live, worktree_registered=live, recent_commit=False,
            orchestrator_live=False, branch=f'task/{task_id}', last_commit_at=None,
        )

    async def probe(project_root, queries):
        return {query.task_id: LandingVerdict.not_landed() for query in queries}

    monkeypatch.setattr(section_module, 'detect_live_workflow', detect)
    monkeypatch.setattr(section_module, 'probe_landing', probe)


async def _run_assembling_payload(stage: MemoryConsolidator, flags: list[dict]) -> StageReport:
    """Run Stage 1 with BaseStage.run doing what the real one does before the LLM."""

    async def assemble_then_report(self, events, watermark, prior_reports, run_id, **_kwargs):
        await self.assemble_payload(events, watermark, prior_reports)
        return StageReport(
            stage=StageId.memory_consolidator,
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            items_flagged=[dict(flag) for flag in flags],
            stats={},
        )

    async def dedup_passthrough(*, flags, **_kwargs):
        return flags

    with (
        patch.object(BaseStage, 'run', new=assemble_then_report),
        patch(
            'fused_memory.reconciliation.stage1_flag_chain.dedup_flags',
            new=dedup_passthrough,
        ),
    ):
        return await stage.run(
            events=[],
            watermark=Watermark(project_id='test_project'),
            prior_reports=[],
            run_id='run-6aa50844',
        )


def _annotation_for(report: StageReport, task_id: str) -> list | None:
    flag = next(f for f in report.items_flagged if f.get('task_id') == task_id)
    return flag.get(_CITATION_ANNOTATION)


class TestMemoryConsolidatorLiveWorkflowCitationGuard:
    @pytest.fixture
    def stage(self, tmp_path: Path) -> MemoryConsolidator:
        return make_consolidator(project_root=str(tmp_path))

    @pytest.mark.asyncio
    async def test_the_incident_citation_is_counted_and_annotated(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch)
        stage.filtered_task_tree = _active_tree(5891, 100)

        report = await _run_assembling_payload(
            stage, [_citing_flag(_CITATION_INCIDENT), _unrelated_flag()],
        )

        assert report.stats[_CITATION_STAT] == 1
        annotation = _annotation_for(report, '5891')
        assert annotation is not None
        assert [record['task_id'] for record in annotation] == ['5891']
        assert _annotation_for(report, '100') is None

    @pytest.mark.asyncio
    async def test_annotating_drops_nothing_and_rewrites_no_description(
        self, stage, monkeypatch, tmp_path,
    ):
        _stub_live_workflow_probes(monkeypatch)
        flags = [_citing_flag(_CITATION_INCIDENT), _unrelated_flag()]
        stage.filtered_task_tree = _active_tree(5891, 100)
        guarded = await _run_assembling_payload(stage, flags)
        inert = await _run_assembling_payload(
            make_consolidator(project_root=str(tmp_path)), flags,
        )

        assert guarded.stats[_CITATION_STAT] == 1
        assert inert.stats[_CITATION_STAT] == 0
        assert len(guarded.items_flagged) == len(inert.items_flagged) == len(flags)
        assert [f['description'] for f in guarded.items_flagged] == [
            f['description'] for f in inert.items_flagged
        ]

    @pytest.mark.asyncio
    async def test_a_citation_the_section_carries_is_not_annotated(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch, worktree_live=frozenset({'5891'}))
        stage.filtered_task_tree = _active_tree(5891)

        report = await _run_assembling_payload(
            stage, [_citing_flag('Live-Workflow Signals show task/5891 is live (worktree)')],
        )

        assert report.stats[_CITATION_STAT] == 0
        assert _annotation_for(report, '5891') is None

    @pytest.mark.asyncio
    async def test_a_remediation_pass_is_guarded_too(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch)
        stage.filtered_task_tree = _active_tree(5891)
        stage.remediation_findings = [{'description': 'fix this'}]

        report = await _run_assembling_payload(stage, [_citing_flag(_CITATION_INCIDENT)])

        assert report.stats[_CITATION_STAT] == 1
        assert _annotation_for(report, '5891') is not None

    @pytest.mark.asyncio
    async def test_an_unset_task_tree_leaves_the_guard_inert(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch)

        report = await _run_assembling_payload(stage, [_citing_flag(_CITATION_INCIDENT)])

        assert report.stats[_CITATION_STAT] == 0
        assert _annotation_for(report, '5891') is None

    @pytest.mark.asyncio
    async def test_a_task_tree_with_no_active_task_arms_the_guard(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch)
        stage.filtered_task_tree = FilteredTaskTree()

        report = await _run_assembling_payload(stage, [_citing_flag(_CITATION_INCIDENT)])

        assert report.stats[_CITATION_STAT] == 1, (
            'an absent section tells Stage 1 no task is live, so citing one contradicts it'
        )
        assert _annotation_for(report, '5891') is not None

    @pytest.mark.asyncio
    async def test_an_unavailable_task_tree_leaves_the_guard_inert(self, stage, monkeypatch):
        _stub_live_workflow_probes(monkeypatch)
        stage.filtered_task_tree = FilteredTaskTree(
            unavailable_reason=TaskTreeUnavailableReason.fetch_error,
        )

        report = await _run_assembling_payload(stage, [_citing_flag(_CITATION_INCIDENT)])

        assert report.stats[_CITATION_STAT] == 0, (
            'an unknown tree is not evidence that no task is live'
        )
        assert _annotation_for(report, '5891') is None

    @pytest.mark.asyncio
    async def test_a_run_never_compares_against_a_previous_runs_section(
        self, stage, monkeypatch,
    ):
        _stub_live_workflow_probes(monkeypatch, worktree_live=frozenset({'5891'}))
        stage.filtered_task_tree = _active_tree(5891)
        await _run_assembling_payload(stage, [])
        stage.filtered_task_tree = None

        report = await _run_assembling_payload(stage, [_citing_flag(_CITATION_INCIDENT)])

        assert report.stats[_CITATION_STAT] == 0
        assert _annotation_for(report, '5891') is None
