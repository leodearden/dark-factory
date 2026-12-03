"""Tests for ReviewCheckpoint handling of AllAccountsCappedException.

Before the explicit handler is added in step-6, AllAccountsCappedException
propagates out of _run_review() through run_focused(), crashing the review
asyncio.Task with no graceful downgrade.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _orch_helpers import pydantic_spec, stamp_stock_routing_config
from _recording_event_store import _RecordingEventStore
from shared.cli_invoke import AgentResult, AllAccountsCappedException

from orchestrator.config import OrchestratorConfig
from orchestrator.review_checkpoint import ReviewCheckpoint, ReviewOutcome, ReviewReport
from orchestrator.verify import VerifyResult

pytestmark = pytest.mark.medium


def _make_checkpoint(
    *, clock: Callable[[], float] = time.monotonic
) -> ReviewCheckpoint:
    """Construct a minimal ReviewCheckpoint with mocked config."""
    config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    # Use /tmp as project_root — avoids the '/tmp/pytest-' guard in _run_review
    # without needing the directory to actually exist (since run_full_verification
    # is mocked out in these tests).
    config.project_root = Path('/tmp')
    # Ensure string-attr access used by _run_review returns sensible values
    config.models.deep_reviewer = 'opus'
    config.max_turns.deep_reviewer = 50
    config.budgets.deep_reviewer = 10.0
    config.effort.deep_reviewer = 'max'
    config.backends.deep_reviewer = 'claude'
    config.fused_memory.project_id = 'test-project'
    config.escalation.host = 'localhost'
    config.escalation.port = 9999
    # deep_reviewer now resolves its route through orchestrator.routing.
    # resolve_route (task η), which does real membership/dict ops on
    # config.routing.* — a bare-MagicMock routing child cannot satisfy them.
    stamp_stock_routing_config(config)

    mcp = MagicMock()
    mcp.mcp_config_json.return_value = {'mcpServers': {}}

    cp = ReviewCheckpoint(config, mcp=mcp, usage_gate=None, clock=clock)
    # event_store is wired post-construction in the harness (task η); a
    # recording store here lets _run_review emit its routing_decision event.
    # _RecordingEventStore is a duck-typed double, not an EventStore subclass
    # (repo-wide pattern — see test_delivered_check_gate_e2e.py).
    cp.event_store = _RecordingEventStore()  # type: ignore[assignment]
    return cp


_PHASE1_RESULT = VerifyResult(
    passed=True, summary='OK', test_output='', lint_output='', type_output=''
)


@pytest.mark.asyncio
class TestReviewCheckpointCapHandling:
    """Verify ReviewCheckpoint._run_review handles AllAccountsCappedException gracefully."""

    async def test_run_review_handles_all_accounts_capped(
        self, monkeypatch, caplog
    ):
        """run_focused must return an empty ReviewReport, not raise, on cap exhaustion.

        Before step-6 impl: AllAccountsCappedException propagates out of
        _run_review() → run_focused() → test assertion fails with exception.
        After step-6 impl: exception is caught, empty ReviewReport returned.
        """
        checkpoint = _make_checkpoint()

        cap_exc = AllAccountsCappedException(
            retries=4, elapsed_secs=300.0, label='Review checkpoint [x]'
        )

        monkeypatch.setattr(
            'orchestrator.review_checkpoint.invoke_with_cap_retry',
            AsyncMock(side_effect=cap_exc),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=_PHASE1_RESULT),
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.review_checkpoint'):
            report = await checkpoint.run_focused()

        # Must return a ReviewReport (not raise)
        assert isinstance(report, ReviewReport)
        assert report.outcome is ReviewOutcome.SKIPPED_CAPPED
        assert report.mode == 'focused'
        assert report.findings_count == 0
        assert report.tasks_created == []
        assert report.cost_usd == 0.0

        # Must emit a warning containing 'all accounts capped'
        warning_texts = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'all accounts capped' in t.lower() for t in warning_texts
        ), f'Expected warning with "all accounts capped", got: {warning_texts}'

    async def test_capped_review_duration_is_measured_on_the_injected_clock(
        self, monkeypatch
    ):
        ticks = itertools.count()
        checkpoint = _make_checkpoint(clock=lambda: 100.0 + 2.5 * next(ticks))
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.invoke_with_cap_retry',
            AsyncMock(
                side_effect=AllAccountsCappedException(
                    retries=4, elapsed_secs=300.0, label='Review checkpoint [x]'
                )
            ),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=_PHASE1_RESULT),
        )

        report = await checkpoint.run_focused()

        assert report.duration_ms > 0 and report.duration_ms % 2500 == 0


@pytest.mark.asyncio
class TestReviewCheckpointParseFailure:
    """Tests for ReviewCheckpoint._run_review parse-failure sentinel.

    RED tests for step-9: ReviewReport.parse_failed field does not yet exist,
    so accessing it raises AttributeError — confirming the test is RED.
    """

    async def test_run_review_parse_failed_warning_and_sentinel(
        self, monkeypatch, caplog
    ):
        """When reviewer returns unparseable output, parse_failed=True and WARNING fires.

        Before step-10 impl: parse_failed attribute does not exist on ReviewReport
        → AttributeError (RED).  Also no WARNING is emitted.
        After step-10 impl: attribute exists = True, WARNING captured.
        """
        checkpoint = _make_checkpoint()

        mock_result = MagicMock()
        mock_result.structured_output = None
        mock_result.output = 'this is not json at all'
        mock_result.success = True
        mock_result.cost_usd = 0.0

        monkeypatch.setattr(
            'orchestrator.review_checkpoint.invoke_with_cap_retry',
            AsyncMock(return_value=mock_result),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=_PHASE1_RESULT),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.ReviewCheckpoint._save_report',
            lambda *a, **kw: None,
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.review_checkpoint'):
            report = await checkpoint.run_focused()

        # Must have the parse_failed sentinel set
        assert report.parse_failed is True, (
            f'Expected parse_failed=True; report={report!r}'
        )
        assert report.findings_count == 0
        assert report.tasks_created == []

        # Must emit a WARNING mentioning unparseable output
        warning_texts = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'unparseable' in t.lower() for t in warning_texts
        ), f'Expected WARNING about unparseable output, got: {warning_texts}'

    async def test_run_review_wellformed_structured_output_no_parse_warning(
        self, monkeypatch, caplog
    ):
        """When reviewer returns well-formed structured_output, parse_failed=False.

        Contrast case: structured_output is a valid findings dict → parse_failed
        must be False and no unparseable-output WARNING must be emitted.

        Before step-10 impl: parse_failed attribute does not exist → AttributeError
        (RED).
        After step-10 impl: attribute exists = False, findings_count=1.
        """
        checkpoint = _make_checkpoint()

        mock_result = MagicMock()
        mock_result.structured_output = {
            'findings': [
                {
                    'severity': 'minor',
                    'category': 'stub',
                    'location': 'foo.py:1',
                    'description': 'test finding',
                    'triage': 'dismiss',
                }
            ],
            'summary': 'all good',
        }
        mock_result.output = ''
        mock_result.success = True
        mock_result.cost_usd = 0.0

        monkeypatch.setattr(
            'orchestrator.review_checkpoint.invoke_with_cap_retry',
            AsyncMock(return_value=mock_result),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=_PHASE1_RESULT),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.ReviewCheckpoint._save_report',
            lambda *a, **kw: None,
        )

        with caplog.at_level(logging.WARNING, logger='orchestrator.review_checkpoint'):
            report = await checkpoint.run_focused()

        assert report.parse_failed is False, (
            f'Expected parse_failed=False for well-formed output; report={report!r}'
        )
        assert report.findings_count == 1

        parse_warnings = [
            r.message for r in caplog.records
            if r.levelno >= logging.WARNING and 'unparseable' in r.message.lower()
        ]
        assert not parse_warnings, (
            f'No unparseable-output WARNING expected for well-formed output; '
            f'got: {parse_warnings}'
        )


_REVIEW_PAYLOAD = {'findings': [], 'summary': 'all good'}


@pytest.mark.asyncio
class TestReviewCheckpointInvocationRecord:
    """The deep_reviewer ``save_invocation`` row records the exact served
    ``model_id`` and which configured ceiling, if any, ended the run (task 4826).

    This path emits no ``invocation_end`` event, so its ``invocations`` row is
    the ONLY durable record of a reviewer cap kill.
    """

    async def _drive(
        self, monkeypatch, result: AgentResult, *, backend: str = 'claude',
        clock: Callable[[], float] = time.monotonic,
    ) -> tuple[dict, dict]:
        """Run one focused review on *backend* returning *result*; give back
        ``(save_invocation kwargs, invoke_with_cap_retry kwargs)``."""
        checkpoint = _make_checkpoint(clock=clock)
        checkpoint.config.backends.deep_reviewer = backend
        cost_store = MagicMock()
        cost_store.save_invocation = AsyncMock()
        cost_store.model_cost_in_window = AsyncMock(return_value=0.0)
        checkpoint.cost_store = cost_store
        mock_invoke = AsyncMock(return_value=result)

        monkeypatch.setattr('orchestrator.review_checkpoint.invoke_with_cap_retry', mock_invoke)
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.run_full_verification',
            AsyncMock(return_value=_PHASE1_RESULT),
        )
        monkeypatch.setattr(
            'orchestrator.review_checkpoint.ReviewCheckpoint._save_report',
            lambda *a, **kw: None,
        )

        await checkpoint.run_focused()

        cost_store.save_invocation.assert_awaited_once()
        return cost_store.save_invocation.call_args.kwargs, dict(mock_invoke.call_args.kwargs)

    async def test_exact_model_id_is_recorded_beside_the_resolved_alias(self, monkeypatch):
        save_kw, invoke_kw = await self._drive(
            monkeypatch,
            AgentResult(
                success=True, output='', subtype='success',
                structured_output=_REVIEW_PAYLOAD, model_id='claude-opus-5',
            ),
        )
        assert save_kw['model'] == invoke_kw['model'], (
            'model must stay the routing-resolved alias the reviewer was invoked with'
        )
        assert save_kw['model_id'] == 'claude-opus-5'
        assert save_kw['model'] != save_kw['model_id']

    async def test_budget_cap_kill_is_recorded(self, monkeypatch):
        save_kw, invoke_kw = await self._drive(
            monkeypatch,
            AgentResult(
                success=False, output='', subtype='error_max_budget_usd',
                cost_usd=10.04, turns=22,
            ),
        )
        assert invoke_kw['max_budget_usd'] == 10.0
        assert save_kw['capped'] is True
        assert save_kw['capped_reason'] == 'budget'

    async def test_turn_cap_kill_is_recorded(self, monkeypatch):
        save_kw, _ = await self._drive(
            monkeypatch,
            AgentResult(
                success=False, output='', subtype='error_max_turns', cost_usd=2.1, turns=50,
            ),
        )
        assert save_kw['capped'] is True
        assert save_kw['capped_reason'] == 'turns'

    async def test_resolved_budget_reaches_the_numeric_fallback(self, monkeypatch):
        """A failed reviewer run AT the resolved budget with an inconclusive
        subtype is attributed to the budget ceiling."""
        save_kw, invoke_kw = await self._drive(
            monkeypatch,
            AgentResult(
                success=False, output='', subtype='error_during_execution',
                cost_usd=10.0, turns=3,
            ),
        )
        assert invoke_kw['max_budget_usd'] == 10.0
        assert save_kw['capped_reason'] == 'budget'

    async def test_recorded_duration_is_measured_on_the_injected_clock(self, monkeypatch):
        ticks = itertools.count()
        save_kw, _ = await self._drive(
            monkeypatch,
            AgentResult(
                success=True, output='', subtype='success',
                structured_output=_REVIEW_PAYLOAD,
            ),
            clock=lambda: 100.0 + 2.5 * next(ticks),
        )
        assert save_kw['duration_ms'] > 0 and save_kw['duration_ms'] % 2500 == 0

    async def test_normal_review_is_not_capped(self, monkeypatch):
        save_kw, _ = await self._drive(
            monkeypatch,
            AgentResult(
                success=True, output='', subtype='success',
                structured_output=_REVIEW_PAYLOAD, cost_usd=3.2, turns=18,
            ),
        )
        assert save_kw['capped'] is False
        assert save_kw['capped_reason'] is None
        assert 'model_id' in save_kw
        assert save_kw['model_id'] is None

    async def test_non_claude_failed_review_past_the_budget_is_not_capped(self, monkeypatch):
        """The deep_reviewer backend reaches the classifier as well as the
        invoke: a backend that enforces no budget ceiling is never budget-capped."""
        save_kw, invoke_kw = await self._drive(
            monkeypatch,
            AgentResult(
                success=False, output='', subtype='', cost_usd=12.0, turns=3,
            ),
            backend='codex',
        )
        assert invoke_kw['backend'] == 'codex'
        assert save_kw['capped'] is False
        assert save_kw['capped_reason'] is None
