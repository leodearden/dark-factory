"""K4's switches table (plans/consolidation-adjudicator-prd.md K4 "Switches").

Public names of ``fused_memory.reconciliation.consolidation_auto_switches``
only: :func:`resolve_switches` is pure over the staging, ``enabled`` and the
cycle's :class:`CalibrationResult`; :func:`adjudicator_unreachable` is pure
over Stage 1 cycle stats, and :func:`read_previous_stage1_stats` reads them
from a real ledger.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    CalibrationFinding,
    CalibrationRecord,
    CalibrationResult,
    CalibrationState,
)
from fused_memory.reconciliation.consolidation_auto_switches import (
    OUTAGE_CYCLES,
    AutoMode,
    Switches,
    UnavailableReason,
    adjudicator_unreachable,
    read_previous_stage1_stats,
    resolve_switches,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore

NOW = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)


def _record(state: CalibrationState, **fields) -> CalibrationRecord:
    if state is CalibrationState.STALLED:
        fields.setdefault('stalled_at', NOW)
    return CalibrationRecord(
        identity='i' * 64, state=state, attempt=1, started_at=NOW - timedelta(minutes=5),
        model='gpt-6.1-sol', endpoint_host=None, **fields,
    )


def _result(state: CalibrationState | None, *, ran: bool = False, **fields) -> CalibrationResult:
    return CalibrationResult(record=None if state is None else _record(state), ran=ran, **fields)


def _staged(calibration: CalibrationResult, *, enabled: bool = True) -> Switches:
    return resolve_switches(staged=True, enabled=enabled, calibration=calibration)


class TestUnstaged:
    def test_an_unstaged_project_is_unstaged_with_no_skip_reason(self) -> None:
        switches = resolve_switches(staged=False, enabled=True, calibration=None)

        assert switches == Switches(mode=AutoMode.unstaged, skip=None)
        assert switches.adjudicates is False

    def test_a_staged_project_needs_a_calibration_result(self) -> None:
        with pytest.raises(ValueError, match='calibration'):
            resolve_switches(staged=True, enabled=True, calibration=None)


class TestUnavailable:
    @pytest.mark.parametrize(
        'reason', [UnavailableReason.ledger, UnavailableReason.adjudicator_settings],
    )
    def test_a_staged_cycle_that_cannot_calibrate_is_uncalibrated(self, reason) -> None:
        switches = Switches.unavailable(reason)

        assert switches == Switches(mode=AutoMode.uncalibrated, skip=reason)
        assert switches.adjudicates is False


class TestCalibrating:
    @pytest.mark.parametrize(
        'state',
        [
            CalibrationState.PASS,
            CalibrationState.FAIL_FIRST_RUN,
            CalibrationState.INCONCLUSIVE,
            CalibrationState.STALLED,
        ],
    )
    def test_a_run_that_ended_this_cycle_skips_it(self, state) -> None:
        switches = _staged(_result(state, ran=True))

        assert switches == Switches(
            mode=AutoMode.uncalibrated, skip=UnavailableReason.adjudicator_calibrating,
        )
        assert switches.adjudicates is False


class TestUncalibrated:
    @pytest.mark.parametrize(
        'state',
        [
            None,
            CalibrationState.RUNNING,
            CalibrationState.INCONCLUSIVE,
            CalibrationState.CRASHED,
            CalibrationState.FAIL_FIRST_RUN,
            CalibrationState.STALLED,
            CalibrationState.STALE,
        ],
    )
    def test_no_settled_identity_is_uncalibrated(self, state) -> None:
        assert _staged(_result(state)) == Switches(
            mode=AutoMode.uncalibrated, skip=UnavailableReason.adjudicator_uncalibrated,
        )

    def test_a_stall_finding_is_still_uncalibrated(self) -> None:
        stalled = _result(
            CalibrationState.STALLED, finding=CalibrationFinding.adjudicator_calibration_stalled,
        )

        assert _staged(stalled).skip is UnavailableReason.adjudicator_uncalibrated

    def test_a_pass_scored_under_other_rules_is_uncalibrated(self) -> None:
        other_rules = CalibrationResult(
            record=_record(CalibrationState.PASS, scoring_fingerprint='other-rules'), ran=False,
        )

        assert _staged(other_rules) == Switches(
            mode=AutoMode.uncalibrated, skip=UnavailableReason.adjudicator_uncalibrated,
        )


class TestRefused:
    @pytest.mark.parametrize('ran', [False, True])
    def test_a_failed_identity_names_the_failure(self, ran) -> None:
        assert _staged(_result(CalibrationState.FAIL, ran=ran)) == Switches(
            mode=AutoMode.uncalibrated, skip=UnavailableReason.adjudicator_calibration_failed,
        )

    @pytest.mark.parametrize('state', [None, CalibrationState.PASS, CalibrationState.FAIL_FIRST_RUN])
    def test_an_invalid_eval_set_names_the_eval_set(self, state) -> None:
        invalid = _result(state, finding=CalibrationFinding.adjudicator_eval_set_invalid)

        assert _staged(invalid) == Switches(
            mode=AutoMode.uncalibrated, skip=UnavailableReason.adjudicator_eval_set_invalid,
        )


class TestPassed:
    def test_a_pass_with_writes_off_is_a_dry_run(self) -> None:
        switches = _staged(_result(CalibrationState.PASS), enabled=False)

        assert switches == Switches(mode=AutoMode.dry_run, skip=None)
        assert switches.adjudicates is True

    def test_a_pass_with_writes_on_is_live(self) -> None:
        switches = _staged(_result(CalibrationState.PASS), enabled=True)

        assert switches == Switches(mode=AutoMode.live, skip=None)
        assert switches.adjudicates is True


class TestVocabulary:
    def test_the_modes_are_k6s(self) -> None:
        assert [mode.value for mode in AutoMode] == ['unstaged', 'uncalibrated', 'dry_run', 'live']

    def test_the_skip_reasons_keep_the_input_checks(self) -> None:
        assert {'ledger', 'task_tree', 'canonical_slugs', 'adjudicator_settings'} <= {
            reason.value for reason in UnavailableReason
        }


def _cycle(*, adjudications: int = 0, failures: int = 0) -> dict[str, int]:
    return {
        'auto_consolidation_adjudications': adjudications,
        'auto_consolidation_adjudicator_failures': failures,
    }


class TestAdjudicatorUnreachable:
    """K4 "Outage": three Stage 1 cycles that each tried the adjudicator and never got a verdict."""

    def test_three_cycles_of_only_failures_hold(self) -> None:
        assert OUTAGE_CYCLES == 3
        assert adjudicator_unreachable([_cycle(failures=1), _cycle(failures=2), _cycle(failures=1)])

    def test_a_cycle_with_no_attempt_breaks_it(self) -> None:
        assert not adjudicator_unreachable([_cycle(failures=1), _cycle(), _cycle(failures=1)])

    def test_a_cycle_with_one_success_breaks_it(self) -> None:
        assert not adjudicator_unreachable(
            [_cycle(failures=1), _cycle(adjudications=1, failures=2), _cycle(failures=1)],
        )

    def test_fewer_than_three_cycles_do_not_hold(self) -> None:
        assert not adjudicator_unreachable([_cycle(failures=1), _cycle(failures=1)])

    def test_an_older_summary_without_the_keys_does_not_hold(self) -> None:
        assert not adjudicator_unreachable([{}, _cycle(failures=1), _cycle(failures=1)])


PROJECT = 'dark_factory'


@pytest_asyncio.fixture
async def ledger(tmp_path):
    store = ReconLedgerStore(tmp_path / 'reconciliation.db')
    await store.initialize()
    yield store
    await store.close()


async def _summary(
    ledger, run_id: str, *, at: datetime, stage: str = 'memory_consolidator', payload=None,
):
    await ledger.upsert(ReconLedgerRecord(
        project_id=PROJECT,
        record_kind='cycle_summary',
        task_id='',
        flag_type=stage,
        run_id=run_id,
        payload_json=payload if payload is not None else json.dumps({'stats': {'run': run_id}}),
        state='active',
        created_at=at.isoformat(),
        expires_at=(at + timedelta(days=30)).isoformat(),
    ))


class TestReadPreviousStage1Stats:
    @pytest.mark.asyncio
    async def test_the_newest_stage1_summaries_oldest_first(self, ledger) -> None:
        for n in range(3):
            await _summary(ledger, f'run-{n}', at=NOW - timedelta(hours=3 - n))
        await _summary(ledger, 'run-stage2', at=NOW, stage='task_knowledge_sync')

        stats = await read_previous_stage1_stats(ledger, PROJECT, 2)

        assert stats == [{'run': 'run-1'}, {'run': 'run-2'}]

    @pytest.mark.asyncio
    async def test_an_undecodable_payload_reads_as_empty_stats(self, ledger) -> None:
        await _summary(ledger, 'run-bad', at=NOW, payload='not json')

        assert await read_previous_stage1_stats(ledger, PROJECT, 2) == [{}]
