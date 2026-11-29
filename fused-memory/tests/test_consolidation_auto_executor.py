"""The auto-consolidation executor post-step (task 5240, PRD C4).

``reconciliation/consolidation_auto_executor.py::run_auto_consolidation`` runs
once per full Stage-1 cycle: it reads the proposal rows, ranks them under the
shared flood policy, reads each selected cluster deterministically and runs
``plans/consolidation-adjudicator-prd.md`` K4's three tiers: code rules first
and refuses or retries what it can decide, the adjudicator decides the rest
(or the memo reuses an original decision), and a proceed is re-checked,
executed, and reverted when its topic is left unclosed. The stores are the
stateful fakes in ``tests/_auto_consolidation_fakes.py``; the ledger and the
escalation queue are real.
"""

from __future__ import annotations

import dataclasses
import logging
from datetime import datetime, timedelta
from typing import Final, Literal

import pytest
import pytest_asyncio
from _adjudicator_doubles import (
    EvalAnswerKey,
    connection_error,
    keep_all_reply,
    reply_json,
    verdict_reply,
)
from _auto_consolidation_fakes import (
    CATEGORY,
    NOW,
    PROJECT_ID,
    PROPOSED_AT,
    VALID_CLAIM,
    FakeMemoryService,
    FakeTaskBackend,
    enabled_config,
    new_id,
    propose,
)
from _auto_consolidation_wiring import (
    answer_eval_cases,
    keep_shown_reply,
    requests_of,
    scripted_wiring,
    seed_passed_calibration,
    settings_for,
    shown_member_ids,
)
from _code_writer_links import assert_writes_c5
from escalation.queue import EscalationQueue

from fused_memory.config.schema import Mem0UpdateConfig
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator import (
    INPUT_TEMPLATE,
    Decision,
    VerdictReasonCode,
)
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    EVAL_SET_PATH,
    load_eval_set,
)
from fused_memory.reconciliation.consolidation_auto import (
    UNREADABLE,
    AutoOutcome,
    AutoProposal,
    FlowReasonCode,
    build_auto_canonical,
    evaluate_auto_predicate,
)
from fused_memory.reconciliation.consolidation_auto_adjudication import AdjudicatorWiring
from fused_memory.reconciliation.consolidation_auto_attempts import read_attempts
from fused_memory.reconciliation.consolidation_auto_executor import (
    BACKLOG_CATEGORY,
    CANONICAL_SLUG_LIMIT,
    REFUSED_CATEGORY,
    ClusterFacts,
    RevertNotAuthorized,
    apply_auto_verdict,
    auto_consolidation_initial_stats,
    read_canonical_slugs,
    read_cluster_facts,
    revert_auto_consolidation,
    run_auto_consolidation,
)
from fused_memory.reconciliation.consolidation_gate import GATE_METADATA_KEY
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    ProposalOutcome,
    ProposalRef,
    ProposalState,
    adjudicator_calibration_key,
    content_sha256,
    members_key,
    outcome_from_record,
    record_outcome,
    refusal_streak,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore
from fused_memory.reconciliation.summary_pool import write_cycle_summary
from fused_memory.services.consolidation_ops import RetainArmApplied

TOPIC = 'auto-topic-alpha'
EXEC_RUN = 'run-exec'
#: ``run``'s default: a scripted adjudicator for the service's own config.
SCRIPTED: Final = 'scripted'


@pytest_asyncio.fixture
async def uncalibrated_ledger(tmp_path):
    store = ReconLedgerStore(tmp_path / 'reconciliation.db')
    await store.initialize()
    yield store
    await store.close()


@pytest_asyncio.fixture
async def ledger(uncalibrated_ledger):
    """The ledger with the scripted adjudicator's identity already calibrated (``pass``)."""
    await seed_passed_calibration(uncalibrated_ledger, settings_for(enabled_config()), now=NOW)
    return uncalibrated_ledger


@pytest.fixture
def queue(tmp_path):
    return EscalationQueue(tmp_path / 'esc')


@pytest.fixture
def svc(ledger):
    return FakeMemoryService(ledger)


def _report():
    return StageReport(stage=StageId.memory_consolidator, started_at=NOW, completed_at=NOW)


async def run(
    svc,
    *,
    queue=None,
    taskmaster=None,
    project_id=PROJECT_ID,
    run_id=EXEC_RUN,
    active_tasks=(),
    tmp_root='/tmp/project-root',
    adjudicator: AdjudicatorWiring | Literal['scripted'] | None = SCRIPTED,
    now=NOW,
):
    report = _report()
    taskmaster = taskmaster if taskmaster is not None else FakeTaskBackend()
    await run_auto_consolidation(
        svc,
        taskmaster,
        queue,
        project_id=project_id,
        project_root=tmp_root,
        run_id=run_id,
        config=svc.config.consolidation_auto,
        active_tasks=None if active_tasks is None else list(active_tasks),
        report=report,
        now=now,
        adjudicator=(
            scripted_wiring(config=svc.config.consolidation_auto)
            if adjudicator == SCRIPTED
            else adjudicator
        ),
    )
    taskmaster.add_task.assert_not_awaited()
    return report


async def _row(ledger, topic=TOPIC, run_id='run-p1', project_id=PROJECT_ID):
    return await ledger.get_by_identity(
        project_id=project_id,
        record_kind=RECORD_KIND_CONSOLIDATION_PROPOSAL,
        task_id='',
        flag_type=topic,
        run_id=run_id,
    )


def _outcome(row) -> ProposalOutcome:
    outcome = outcome_from_record(row)
    assert outcome is not None, 'the executor never recorded an outcome on this row'
    return outcome


def _assert_stats_complete(report):
    assert set(auto_consolidation_initial_stats()) <= set(report.stats)


class TestFreshClusterPasses:
    """PRD B1."""

    @pytest.mark.asyncio
    async def test_members_are_stamped_and_one_canonical_is_minted(self, svc, ledger, queue):
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster)

        for member in members:
            assert svc.metadata_of(member)['topic'] == TOPIC
            assert svc.metadata_of(member)['x_auto_consolidated_run'] == EXEC_RUN
        (canonical_id,) = svc.canonical_ids()
        canonical = svc.records[canonical_id]
        assert canonical['content'] == build_auto_canonical(VALID_CLAIM, TOPIC, 5, EXEC_RUN)
        assert canonical['metadata']['topic'] == TOPIC
        assert canonical['metadata']['category'] == 'procedural_knowledge'
        assert canonical['metadata']['x_auto_consolidated'] == {
            'run_id': EXEC_RUN,
            'predicate_version': '1',
            'members_count': 5,
            'at': NOW.isoformat(),
            'adjudicator_identity': scripted_wiring(config=svc.config.consolidation_auto).identity,
        }
        assert taskmaster.calls == []
        assert queue.get_pending() == []
        svc.search.assert_not_awaited()
        assert report.stats['auto_consolidations'] == 1
        assert report.stats['auto_consolidation_pointers'] == [
            {'topic': TOPIC, 'canonical_id': canonical_id, 'run_id': EXEC_RUN},
        ]
        _assert_stats_complete(report)

    @pytest.mark.asyncio
    async def test_the_system_record_nests_its_facts(self, svc, ledger, queue):
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)

        await run(svc, queue=queue)

        (record,) = svc.system_records
        # C5: a system record has no subject task, and names no task status.
        assert_writes_c5(record, project_id=PROJECT_ID, subject=None)
        meta = record['metadata']
        assert meta['record_kind'] == 'auto_consolidation'
        assert 'topic' not in meta
        assert 'run_id' not in meta
        (canonical_id,) = svc.canonical_ids()
        assert meta['x_auto_consolidation'] == {
            'topic': TOPIC,
            'canonical_id': canonical_id,
            'run_id': EXEC_RUN,
            'member_ids': members,
            'tagged_ids': members,
        }

    @pytest.mark.asyncio
    async def test_the_ledger_row_is_addressed_and_never_expires(self, svc, ledger, queue):
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)

        await run(svc, queue=queue)

        row = await _row(ledger)
        assert row.state == 'addressed'
        assert row.expires_at is None
        outcome = _outcome(row)
        (canonical_id,) = svc.canonical_ids()
        assert outcome.canonical_id == canonical_id
        assert outcome.canonical_minted is True
        assert outcome.tagged_ids == tuple(members)
        assert outcome.acted_run_id == EXEC_RUN


class TestFullyConsolidatedReEmission:
    """PRD B3."""

    @pytest.mark.asyncio
    async def test_a_second_identical_proposal_is_a_noop_with_zero_writes(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue)
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        writes_before = svc.write_awaits()

        report = await run(svc, queue=queue, run_id='run-exec-2')

        assert svc.write_awaits() == writes_before
        row = await _row(ledger, run_id='run-p2')
        assert row.state == 'addressed'
        assert _outcome(row).reason_codes == ('already_consolidated',)
        assert report.stats['auto_consolidations_noop'] == 1
        _assert_stats_complete(report)


class TestProjectScoping:
    """PRD B13."""

    @pytest.mark.asyncio
    async def test_a_project_not_enabled_is_skipped_with_no_reads(self, svc, ledger, queue):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members, project_id='reify')

        report = await run(svc, queue=queue, project_id='reify')

        assert report.stats['auto_consolidations_skipped_project'] == 1
        svc.get_memory_by_id.assert_not_awaited()
        svc.count_memories_by_metadata.assert_not_awaited()
        svc.get_memories_by_metadata.assert_not_awaited()
        assert (await _row(ledger, project_id='reify')).state == 'proposed'
        _assert_stats_complete(report)


def _blocking(queue, finding):
    return [
        e for e in queue.get_pending()
        if e.category == REFUSED_CATEGORY and e.severity == 'blocking' and finding in e.summary
    ]


class TestSwitches:
    """plans/consolidation-adjudicator-prd.md K4's switches table, A13, A14 and A21."""

    @pytest.mark.asyncio
    async def test_an_unstaged_project_publishes_the_identity_and_calls_nothing(
        self, uncalibrated_ledger, queue,
    ):
        svc = FakeMemoryService(uncalibrated_ledger)
        wiring = scripted_wiring(config=svc.config.consolidation_auto)

        report = await run(svc, queue=queue, project_id='reify', adjudicator=wiring)

        assert report.stats['auto_consolidation_adjudicator_identity'] == wiring.identity
        assert report.stats['auto_consolidation_mode'] == 'unstaged'
        assert report.stats['auto_consolidations_skipped_project'] == 1
        assert requests_of(wiring) == []
        assert await uncalibrated_ledger.get_by_identity(
            **adjudicator_calibration_key(wiring.identity),
        ) is None
        _assert_stats_complete(report)

    @pytest.mark.asyncio
    async def test_a_first_calibration_skips_its_cycle_and_the_next_is_live(
        self, uncalibrated_ledger, queue,
    ):
        svc = FakeMemoryService(uncalibrated_ledger)
        await propose(uncalibrated_ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        wiring = scripted_wiring(
            answer_eval_cases(EvalAnswerKey(load_eval_set())),
            config=svc.config.consolidation_auto,
        )

        first = await run(svc, queue=queue, adjudicator=wiring)

        assert requests_of(wiring), 'the calibration ran no case'
        assert first.stats['auto_consolidation_calibration'] == 'pass'
        assert first.stats['auto_consolidation_mode'] == 'uncalibrated'
        assert first.stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_calibrating'
        assert first.stats['auto_consolidation_adjudicator_identity'] == wiring.identity
        assert (await _row(uncalibrated_ledger)).state == 'proposed'
        assert svc.write_awaits() == (0, 0, 0, 0)
        _assert_stats_complete(first)

        second = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        assert second.stats['auto_consolidation_mode'] == 'live'
        assert second.stats['auto_consolidation_calibration'] is None
        assert second.stats['auto_consolidation_skipped_unavailable'] is None

    @pytest.mark.asyncio
    async def test_a_calibration_failing_twice_skips_naming_the_failure(
        self, uncalibrated_ledger, queue,
    ):
        svc = FakeMemoryService(uncalibrated_ledger)
        await propose(uncalibrated_ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        wiring = scripted_wiring(
            answer_eval_cases(EvalAnswerKey(load_eval_set(), answer=keep_all_reply)),
            config=svc.config.consolidation_auto,
        )

        first = await run(svc, queue=queue, adjudicator=wiring)
        second = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')
        calls = len(requests_of(wiring))
        third = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-3')

        assert first.stats['auto_consolidation_calibration'] == 'fail_first_run'
        assert first.stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_calibrating'
        assert second.stats['auto_consolidation_calibration'] == 'fail'
        for report in (second, third):
            assert report.stats['auto_consolidation_mode'] == 'uncalibrated'
            assert report.stats['auto_consolidation_skipped_unavailable'] == (
                'adjudicator_calibration_failed'
            )
        assert len(requests_of(wiring)) == calls, 'a third calibration run started'
        (record,) = _blocking(queue, 'adjudicator_calibration_failed')
        assert record.dedupe_count == 0
        assert (await _row(uncalibrated_ledger)).state == 'proposed'
        assert svc.write_awaits() == (0, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_a_tampered_eval_set_files_one_blocking_record_and_calls_nothing(
        self, uncalibrated_ledger, queue, tmp_path,
    ):
        tampered = tmp_path / 'eval.jsonl'
        tampered.write_bytes(EVAL_SET_PATH.read_bytes() + b'\n')
        svc = FakeMemoryService(uncalibrated_ledger)
        await propose(uncalibrated_ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        wiring = scripted_wiring(config=svc.config.consolidation_auto, eval_set_path=tampered)

        report = await run(svc, queue=queue, adjudicator=wiring)

        assert report.stats['auto_consolidation_skipped_unavailable'] == (
            'adjudicator_eval_set_invalid'
        )
        assert report.stats['auto_consolidation_mode'] == 'uncalibrated'
        (record,) = _blocking(queue, 'adjudicator_eval_set_invalid')
        assert record.level == 1
        assert requests_of(wiring) == []
        assert (await _row(uncalibrated_ledger)).state == 'proposed'

    @pytest.mark.asyncio
    async def test_writes_off_is_the_dry_run_mode(self, ledger, queue):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(enabled=False))

        report = await run(svc, queue=queue)

        assert report.stats['auto_consolidation_mode'] == 'dry_run'
        assert report.stats['auto_consolidation_skipped_unavailable'] is None

    @pytest.mark.asyncio
    async def test_writes_on_is_the_live_mode(self, svc, queue):
        report = await run(svc, queue=queue)

        assert report.stats['auto_consolidation_mode'] == 'live'
        assert report.stats['auto_consolidation_adjudicator_identity'] == scripted_wiring(
            config=svc.config.consolidation_auto,
        ).identity

    @pytest.mark.asyncio
    async def test_no_adjudicator_settings_skips_a_staged_cycle(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))

        report = await run(svc, queue=queue, adjudicator=None)

        assert report.stats['auto_consolidation_adjudicator_identity'] is None
        assert report.stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_settings'
        assert report.stats['auto_consolidation_mode'] == 'uncalibrated'
        assert (await _row(ledger)).state == 'proposed'
        svc.get_memory_by_id.assert_not_awaited()
        _assert_stats_complete(report)

    @pytest.mark.asyncio
    async def test_the_switches_are_resolved_before_the_task_tree_is_checked(self, svc, queue):
        report = await run(svc, queue=queue, active_tasks=None)

        assert report.stats['auto_consolidation_mode'] == 'live'
        assert report.stats['auto_consolidation_skipped_unavailable'] == 'task_tree'


class TestSupervisedDryRun:
    """PRD B8, pass side."""

    @pytest.mark.asyncio
    async def test_disabled_records_dry_run_and_writes_nothing(self, ledger, queue):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(enabled=False))
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster)

        assert svc.write_awaits() == (0, 0, 0, 0)
        assert taskmaster.calls == []
        assert (await _row(ledger)).state == 'dry_run'
        assert report.stats['auto_consolidations_dry_run'] == 1
        assert report.stats['auto_consolidations'] == 0
        _assert_stats_complete(report)


class TestFailClosedInputs:
    async def _seed(self, svc, ledger):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)

    def _assert_nothing_done(self, svc, report, name):
        assert report.stats['auto_consolidation_skipped_unavailable'] == name
        svc.get_memory_by_id.assert_not_awaited()
        assert svc.write_awaits() == (0, 0, 0, 0)
        _assert_stats_complete(report)

    @pytest.mark.asyncio
    async def test_no_ledger(self, svc, ledger, queue):
        await self._seed(svc, ledger)
        svc.recon_ledger = None

        report = await run(svc, queue=queue)

        self._assert_nothing_done(svc, report, 'ledger')
        assert report.stats['auto_consolidation_mode'] == 'uncalibrated'

    @pytest.mark.asyncio
    async def test_no_task_tree(self, svc, ledger, queue):
        await self._seed(svc, ledger)

        report = await run(svc, queue=queue, active_tasks=None)

        self._assert_nothing_done(svc, report, 'task_tree')
        assert (await _row(ledger)).state == 'proposed'

    @pytest.mark.asyncio
    async def test_canonical_slug_scroll_raising(self, svc, ledger, queue):
        await self._seed(svc, ledger)
        svc.scroll_error = TimeoutError('qdrant down')

        report = await run(svc, queue=queue)

        self._assert_nothing_done(svc, report, 'canonical_slugs')

    @pytest.mark.asyncio
    async def test_canonical_slug_scroll_returning_a_full_page(self, svc, ledger, queue):
        await self._seed(svc, ledger)
        for n in range(CANONICAL_SLUG_LIMIT):
            svc.seed(topic=f'filler-topic-{n}', canonical=True)

        report = await run(svc, queue=queue)

        self._assert_nothing_done(svc, report, 'canonical_slugs')


class TestUnreadableMember:
    @pytest.mark.asyncio
    async def test_a_member_read_error_writes_nothing(self, svc, ledger, queue):
        members = svc.seed_many(4)
        svc.read_errors[members[1]] = TimeoutError('read timed out')
        await propose(ledger, topic=TOPIC, member_ids=members)

        report = await run(svc, queue=queue)

        assert svc.write_awaits() == (0, 0, 0, 0)
        assert report.stats['auto_consolidations'] == 0
        _assert_stats_complete(report)

    @pytest.mark.asyncio
    async def test_it_is_retried_with_no_call_and_the_third_cycle_ends_unresolved(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(4)
        svc.read_errors[members[1]] = TimeoutError('read timed out')
        read = {**{m: svc.snapshot(m) for m in members}, members[1]: UNREADABLE}
        wiring = _wiring(svc)
        states = []
        for n in (1, 2, 3):
            await propose(ledger, topic=TOPIC, member_ids=members, run_id=f'run-p{n}')

            await run(svc, queue=queue, adjudicator=wiring, run_id=f'run-exec-{n}')

            attempts = await _attempts(ledger, members, read)
            assert attempts is not None
            assert (attempts.count, attempts.code) == (n, FlowReasonCode.unreadable)
            states.append((await _row(ledger, run_id=f'run-p{n}')).state)
        assert states == ['proposed', 'proposed', 'unresolved']
        assert _outcome(await _row(ledger, run_id='run-p3')).reason_codes == ('unreadable',)
        assert requests_of(wiring) == []
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert queue.get_pending() == []


GATE_TOPIC_TASK_ID = 55


def _open_gate(topic=TOPIC, task_id=GATE_TOPIC_TASK_ID):
    return {
        'id': task_id,
        'status': 'blocked',
        'metadata': {'operational_mode': 'gate', GATE_METADATA_KEY: {'topic': topic}},
    }


def _seed_consolidated(svc, topic=TOPIC, n=5, **canonical_meta):
    canonical = svc.seed(topic=topic, canonical=True, **canonical_meta)
    stamped = svc.seed_many(n, topic=topic)
    return canonical, stamped


class TestRegrowthIsTaggedOnly:
    """PRD B2."""

    @pytest.mark.asyncio
    async def test_only_the_new_members_are_stamped(self, svc, ledger, queue):
        canonical, stamped = _seed_consolidated(svc)
        fresh = svc.seed_many(3)
        before = svc.snapshot(canonical)
        await propose(ledger, topic=TOPIC, member_ids=[*stamped, *fresh, canonical])

        report = await run(svc, queue=queue)

        patched = [c.kwargs['memory_id'] for c in svc.update_memory.await_args_list]
        assert patched == fresh
        for call in svc.update_memory.await_args_list:
            assert call.kwargs['metadata_patch'] == {
                'topic': TOPIC,
                'x_auto_consolidated_run': EXEC_RUN,
            }
        assert svc.snapshot(canonical) == before
        svc.add_memory.assert_not_awaited()
        svc.delete_memory.assert_not_awaited()
        outcome = _outcome(await _row(ledger))
        assert outcome.tagged_ids == tuple(fresh)
        assert outcome.stripped_ids == (canonical,)
        assert outcome.canonical_id == canonical
        assert outcome.canonical_minted is False
        assert report.stats['auto_consolidations_tag_only'] == 1
        assert report.stats['auto_consolidations'] == 0


class TestRefuseByCode:
    """K1's refuse class: the row is refused by code, and no curator gate is filed."""

    async def _seed_hazard(self, svc, ledger):
        canonical = svc.seed(topic=TOPIC, canonical=True, superseded_by='x')
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=[*members, canonical])

    @pytest.mark.parametrize('enabled', [True, False])
    @pytest.mark.asyncio
    async def test_a_corrected_incumbent_is_refused_with_one_info_record(
        self, ledger, queue, enabled,
    ):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(enabled=enabled))
        await self._seed_hazard(svc, ledger)
        taskmaster = FakeTaskBackend()
        wiring = _wiring(svc)

        report = await run(svc, queue=queue, taskmaster=taskmaster, adjudicator=wiring)

        taskmaster.add_task.assert_not_awaited()
        assert requests_of(wiring) == []
        assert svc.write_awaits() == (0, 0, 0, 0)
        row = await _row(ledger)
        assert row.state == 'refused'
        assert 'canonical_carries_correction' in _outcome(row).reason_codes
        (esc,) = queue.get_pending()
        assert (esc.category, esc.severity) == (REFUSED_CATEGORY, 'info')
        assert report.stats['auto_consolidation_refusals']['canonical_carries_correction'] == 1

    @pytest.mark.asyncio
    async def test_two_canonicals_still_two_on_the_re_read_are_a_store_inconsistency(
        self, svc, ledger, queue,
    ):
        """A9."""
        svc.seed(topic=TOPIC, canonical=True)
        svc.seed(topic=TOPIC, canonical=True)
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        wiring = _wiring(svc)

        await run(svc, queue=queue, adjudicator=wiring)

        assert svc.count_memories_by_metadata.await_count == 2, 'the facts are re-read once'
        assert requests_of(wiring) == []
        assert svc.write_awaits() == (0, 0, 0, 0)
        row = await _row(ledger)
        assert row.state == 'refused'
        assert _outcome(row).reason_codes == ('multiple_canonicals',)
        (esc,) = queue.get_pending()
        assert (esc.category, esc.severity) == (REFUSED_CATEGORY, 'blocking')
        assert 'store_inconsistent' in esc.summary

    @pytest.mark.asyncio
    async def test_a_second_canonical_gone_by_the_re_read_goes_to_the_adjudicator(
        self, svc, ledger, queue,
    ):
        canonical, stamped = _seed_consolidated(svc, n=3)
        second = svc.seed(topic=TOPIC, canonical=True)
        await propose(ledger, topic=TOPIC, member_ids=[*stamped, *svc.seed_many(2), canonical])
        count = svc.count_memories_by_metadata.side_effect

        async def count_then_lose_the_second(**kwargs):
            counted = await count(**kwargs)
            svc.records.pop(second, None)
            return counted

        svc.count_memories_by_metadata.side_effect = count_then_lose_the_second
        wiring = _wiring(svc)

        await run(svc, queue=queue, adjudicator=wiring)

        assert len(requests_of(wiring)) == 1
        assert (await _row(ledger)).state == 'addressed'
        assert queue.get_pending() == []


class TestRefusalMemo:
    """K4 "Memo", code refusals: the same codes for the same members file nothing."""

    @pytest.mark.asyncio
    async def test_a_repeat_refusal_files_nothing_and_a_fixed_cluster_is_adjudicated(
        self, svc, ledger, queue,
    ):
        """A8."""
        members = [*svc.seed_many(2), svc.seed(category='observations_and_summaries')]
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)
        await run(svc, queue=queue, adjudicator=wiring)
        first = await _row(ledger)
        assert first.state == 'refused'
        assert _outcome(first).reason_codes == ('mixed_category',)
        (esc,) = queue.get_pending()
        assert esc.severity == 'info'

        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        second = await _row(ledger, run_id='run-p2')
        assert second.state == 'refused'
        assert _outcome(second).reason_codes == ('mixed_category',)
        assert _outcome(second).reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        (esc,) = queue.get_pending()
        assert esc.dedupe_count == 0
        topic_rows = await ledger.list_by_flag_type(
            PROJECT_ID, RECORD_KIND_CONSOLIDATION_PROPOSAL, TOPIC,
        )
        assert refusal_streak(topic_rows) == 1

        svc.metadata_of(members[2])['category'] = CATEGORY
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p3')
        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-3')

        assert len(requests_of(wiring)) == 1
        assert (await _row(ledger, run_id='run-p3')).state == 'addressed'


class TestAlreadyGated:
    """PRD B5."""

    @pytest.mark.asyncio
    async def test_an_open_gate_makes_it_a_noop_naming_the_gate(self, svc, ledger, queue):
        canonical = svc.seed(topic=TOPIC, canonical=True, superseded_by='x')
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=[*members, canonical])
        taskmaster = FakeTaskBackend()

        await run(svc, queue=queue, taskmaster=taskmaster, active_tasks=[_open_gate()])

        assert taskmaster.calls == []
        assert svc.write_awaits() == (0, 0, 0, 0)
        row = await _row(ledger)
        assert row.state == 'addressed'
        outcome = _outcome(row)
        assert outcome.reason_codes == ('already_gated',)
        assert outcome.gate_task_id == str(GATE_TOPIC_TASK_ID)


class TestExecutionBudget:
    @pytest.mark.asyncio
    async def test_one_execution_per_cycle_leaves_the_second_proposed(self, ledger, queue):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(max_auto_per_cycle=1))
        await propose(ledger, topic='auto-topic-one', member_ids=svc.seed_many(5))
        await propose(ledger, topic='auto-topic-two', member_ids=svc.seed_many(4))

        report = await run(svc, queue=queue)

        states = {
            topic: (await _row(ledger, topic=topic)).state
            for topic in ('auto-topic-one', 'auto-topic-two')
        }
        assert states == {'auto-topic-one': 'addressed', 'auto-topic-two': 'proposed'}
        assert report.stats['auto_consolidations'] == 1
        assert report.stats['auto_consolidation_unexecuted'] == 1

    @pytest.mark.asyncio
    async def test_the_ranked_slice_is_the_adjudication_cap(self, ledger, queue):
        svc = FakeMemoryService(
            ledger, consolidation_auto=enabled_config(max_adjudications_per_cycle=2),
        )
        topics = ['auto-topic-one', 'auto-topic-two', 'auto-topic-three', 'auto-topic-four']
        for topic in topics:
            await propose(ledger, topic=topic, member_ids=svc.seed_many(3))
        wiring = _wiring(svc)

        report = await run(svc, queue=queue, adjudicator=wiring)

        assert len(requests_of(wiring)) == 2
        states = sorted([(await _row(ledger, topic=topic)).state for topic in topics])
        assert states == ['addressed', 'addressed', 'proposed', 'proposed']
        assert report.stats['auto_consolidation_applied_cap'] == 2
        assert report.stats['auto_consolidation_unexecuted'] == 2


#: A banner ``consolidation_auto.py::CORRECTION_BANNER_RE`` matches.
BANNERED = '[CORRECTION 2026-11-01] The drain runs before the watchdog, not after it.'
REPLACEMENT_CLAIM = 'The watchdog revives a wedged unit only after the scheduler drains its queue'
#: A topic sharing no slug token with TOPIC, so no near collision fires.
ELSEWHERE_TOPIC = 'scheduler-watchdog-drain'


def _wiring(svc, answer=None):
    return scripted_wiring(answer, config=svc.config.consolidation_auto)


def _proceed(keep, *, claim=None):
    return reply_json({
        'decision': 'proceed', 'keep_member_ids': list(keep), 'claim': claim,
        'reason_code': 'same_lesson', 'reason': 'scripted',
    })


def _retained_until(days):
    return NOW + timedelta(days=days)


class TestAdjudicatedPass:
    """plans/consolidation-adjudicator-prd.md A1, K4 steps 3 to 7."""

    @pytest.mark.asyncio
    async def test_a_clean_pass_makes_one_call_and_records_what_was_shown(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(3)
        read = {m: svc.snapshot(m) for m in members}
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster, adjudicator=wiring)

        assert len(requests_of(wiring)) == 1
        row = await _row(ledger)
        assert row.state == 'addressed'
        outcome = _outcome(row)
        assert outcome.members_key == members_key(members, read)
        assert outcome.kept_ids == tuple(members)
        assert outcome.effective_claim == VALID_CLAIM
        assert outcome.effective_category == CATEGORY
        adjudication = outcome.adjudication
        assert adjudication is not None
        assert adjudication.decision == 'proceed'
        assert adjudication.identity == wiring.identity
        assert len(adjudication.context_key) == 64
        assert adjudication.cost_usd == pytest.approx(0.003)
        assert adjudication.latency_s is not None
        assert [(m.id, m.content_sha256, m.text) for m in adjudication.shown] == [
            (m, content_sha256(read[m]), read[m]['content']) for m in members
        ]
        (canonical_id,) = svc.canonical_ids()
        stamp = svc.metadata_of(canonical_id)['x_auto_consolidated']
        assert stamp['adjudicator_identity'] == wiring.identity
        assert taskmaster.calls == []
        assert queue.get_pending() == []
        assert report.stats['auto_consolidation_adjudications'] == 1
        assert report.stats['auto_consolidation_adjudication_cost_usd'] == pytest.approx(0.003)

    @pytest.mark.asyncio
    async def test_bannered_members_kept_execute_with_their_waivers(self, svc, ledger, queue):
        """A2."""
        bannered = [svc.seed(content=f'{BANNERED} ({n})') for n in range(2)]
        members = [*bannered, svc.seed()]
        await propose(ledger, topic=TOPIC, member_ids=members)

        await run(svc, queue=queue)

        row = await _row(ledger)
        assert row.state == 'addressed'
        adjudication = _outcome(row).adjudication
        assert adjudication is not None
        assert sorted(adjudication.waivers) == sorted(
            ('member_carries_correction_banner', member) for member in bannered
        )
        for member in members:
            assert svc.metadata_of(member)['topic'] == TOPIC

    @pytest.mark.asyncio
    async def test_a_bannered_member_left_out_is_neither_waived_nor_tagged(
        self, svc, ledger, queue,
    ):
        """A3."""
        bannered = svc.seed(content=BANNERED)
        plain = svc.seed_many(2)
        await propose(ledger, topic=TOPIC, member_ids=[bannered, *plain])

        await run(svc, queue=queue, adjudicator=_wiring(svc, verdict_reply(Decision.proceed, plain)))

        row = await _row(ledger)
        assert row.state == 'addressed'
        outcome = _outcome(row)
        assert outcome.kept_ids == tuple(plain)
        assert outcome.tagged_ids == tuple(plain)
        assert outcome.adjudication is not None
        assert outcome.adjudication.waivers == ()
        assert 'topic' not in svc.metadata_of(bannered)

    @pytest.mark.asyncio
    async def test_keeping_two_of_three_executes_over_the_two(self, svc, ledger, queue):
        """A5."""
        members = svc.seed_many(3)
        kept = members[:2]
        await propose(ledger, topic=TOPIC, member_ids=members)

        await run(svc, queue=queue, adjudicator=_wiring(svc, verdict_reply(Decision.proceed, kept)))

        row = await _row(ledger)
        assert row.state == 'addressed', 'the closure must be checked over the kept members'
        outcome = _outcome(row)
        assert outcome.tagged_ids == tuple(kept)
        assert outcome.closure_codes == ()
        (record,) = svc.system_records
        assert record['metadata']['x_auto_consolidation']['member_ids'] == kept
        assert 'topic' not in svc.metadata_of(members[2])

    @pytest.mark.asyncio
    async def test_a_subset_rescue_below_the_keep_rule_is_dropped(self, svc, ledger, queue):
        """A4."""
        members = svc.seed_many(6)
        await propose(ledger, topic=TOPIC, member_ids=members)

        report = await run(
            svc, queue=queue, adjudicator=_wiring(svc, verdict_reply(Decision.proceed, members[:3])),
        )

        row = await _row(ledger)
        assert row.state == 'dropped'
        assert _outcome(row).reason_codes == ('too_few_kept',)
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert report.stats['auto_consolidation_dropped'] == 1

    @pytest.mark.parametrize(
        ('decision', 'state', 'stat'),
        [
            (Decision.drop, 'dropped', 'auto_consolidation_dropped'),
            (Decision.unresolved, 'unresolved', 'auto_consolidation_unresolved'),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_drop_or_unresolved_writes_and_files_nothing(
        self, svc, ledger, queue, decision, state, stat,
    ):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        taskmaster = FakeTaskBackend()

        report = await run(
            svc, queue=queue, taskmaster=taskmaster, adjudicator=_wiring(svc, verdict_reply(decision)),
        )

        row = await _row(ledger)
        assert row.state == state
        assert row.expires_at is not None
        retention = svc.config.consolidation_auto.outcome_retention_days
        assert datetime.fromisoformat(row.expires_at) == _retained_until(retention)
        adjudication = _outcome(row).adjudication
        assert adjudication is not None
        assert adjudication.decision == decision.value
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert queue.get_pending() == []
        assert taskmaster.calls == []
        assert report.stats[stat] == 1
        assert report.stats['auto_consolidation_adjudications'] == 1


class TestReplacementClaim:
    """K4 step 7: a replacement claim is applied on a mint and only suggested on a tag-only."""

    @pytest.mark.asyncio
    async def test_a_mint_leads_its_canonical_with_the_replacement(self, svc, ledger, queue):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)

        await run(
            svc, queue=queue, adjudicator=_wiring(svc, _proceed(members, claim=REPLACEMENT_CLAIM)),
        )

        (canonical_id,) = svc.canonical_ids()
        assert svc.records[canonical_id]['content'] == build_auto_canonical(
            REPLACEMENT_CLAIM, TOPIC, 3, EXEC_RUN,
        )
        outcome = _outcome(await _row(ledger))
        assert outcome.effective_claim == REPLACEMENT_CLAIM
        assert outcome.adjudication is not None
        assert outcome.adjudication.claim_suggestion == REPLACEMENT_CLAIM

    @pytest.mark.asyncio
    async def test_a_tag_only_records_it_as_a_suggestion(self, svc, ledger, queue):
        canonical, stamped = _seed_consolidated(svc)
        fresh = svc.seed_many(3)
        before = svc.snapshot(canonical)
        await propose(ledger, topic=TOPIC, member_ids=[*stamped, *fresh, canonical])

        def answer(request):
            return _proceed(shown_member_ids(request), claim=REPLACEMENT_CLAIM)

        await run(svc, queue=queue, adjudicator=_wiring(svc, answer))

        row = await _row(ledger)
        assert row.state == 'addressed'
        outcome = _outcome(row)
        assert outcome.canonical_id == canonical
        assert outcome.effective_claim is None
        assert outcome.adjudication is not None
        assert outcome.adjudication.claim_suggestion == REPLACEMENT_CLAIM
        assert svc.snapshot(canonical) == before


class TestAdjudicatorRequest:
    """K3's request as the executor builds it: repairs, excluded members, the incumbent."""

    @pytest.mark.asyncio
    async def test_a_missing_member_is_repaired_and_two_are_shown(self, svc, ledger, queue):
        """A6."""
        present = svc.seed_many(2)
        missing = new_id()
        await propose(ledger, topic=TOPIC, member_ids=[*present, missing])
        wiring = _wiring(svc)

        report = await run(svc, queue=queue, adjudicator=wiring)

        (request,) = requests_of(wiring)
        assert shown_member_ids(request) == present
        row = await _row(ledger)
        assert row.state == 'addressed'
        assert dict(_outcome(row).repaired) == {'member_not_found': (missing,)}
        assert report.stats['auto_consolidation_repairs'] == {'member_not_found': 1}

    @pytest.mark.asyncio
    async def test_an_other_topic_member_is_shown_excluded_and_a_drop_mints_nothing(
        self, svc, ledger, queue,
    ):
        """A11."""
        other = svc.seed(
            topic=ELSEWHERE_TOPIC, canonical=True,
            content='The scheduler drains before the watchdog fires.\n\nLonger body.',
        )
        elsewhere = svc.seed(topic=ELSEWHERE_TOPIC)
        present = svc.seed_many(2)
        await propose(ledger, topic=TOPIC, member_ids=[*present, elsewhere])
        drop = reply_json({
            'decision': 'drop', 'keep_member_ids': [], 'claim': None,
            'reason_code': VerdictReasonCode.same_referent_as_existing_topic.value,
            'reason': 'scripted',
        })
        wiring = _wiring(svc, drop)

        await run(svc, queue=queue, adjudicator=wiring)

        (request,) = requests_of(wiring)
        assert shown_member_ids(request) == present
        assert INPUT_TEMPLATE.excluded_member.format(
            id=elsewhere, topic=ELSEWHERE_TOPIC,
            first_paragraph='The scheduler drains before the watchdog fires.',
        ) in request['user_content']
        assert (await _row(ledger)).state == 'dropped'
        assert svc.canonical_ids() == [other]

    @pytest.mark.asyncio
    async def test_a_tag_only_request_carries_the_incumbent(self, svc, ledger, queue):
        canonical = svc.seed(topic=TOPIC, canonical=True, content='The incumbent index note.')
        stamped = svc.seed_many(3, topic=TOPIC)
        fresh = svc.seed_many(2)
        await propose(ledger, topic=TOPIC, member_ids=[*stamped, *fresh, canonical])
        wiring = _wiring(svc)

        await run(svc, queue=queue, adjudicator=wiring)

        (request,) = requests_of(wiring)
        assert (
            INPUT_TEMPLATE.incumbent_header + '\nThe incumbent index note.'
        ) in request['user_content']
        assert canonical not in shown_member_ids(request)


class TestAdjudicatedBudgets:
    """A16 and A18."""

    @pytest.mark.asyncio
    async def test_a_dry_run_records_the_adjudication_and_spends_no_execution(
        self, ledger, queue,
    ):
        svc = FakeMemoryService(
            ledger, consolidation_auto=enabled_config(enabled=False, max_auto_per_cycle=1),
        )
        topics = ('auto-topic-one', 'auto-topic-two')
        for topic in topics:
            await propose(ledger, topic=topic, member_ids=svc.seed_many(3))
        wiring = _wiring(svc)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster, adjudicator=wiring)

        assert len(requests_of(wiring)) == 2
        for topic in topics:
            row = await _row(ledger, topic=topic)
            assert row.state == 'dry_run'
            assert _outcome(row).adjudication is not None
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert taskmaster.calls == []
        assert report.stats['auto_consolidations_dry_run'] == 2
        assert report.stats['auto_consolidation_unexecuted'] == 0

    @pytest.mark.asyncio
    async def test_no_call_is_made_for_a_write_past_the_execution_cap(self, ledger, queue):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(max_auto_per_cycle=3))
        topics = [f'auto-topic-{n}' for n in ('one', 'two', 'three', 'four', 'five')]
        for topic in topics:
            await propose(ledger, topic=topic, member_ids=svc.seed_many(3))
        before = {topic: await _row(ledger, topic=topic) for topic in topics}
        wiring = _wiring(svc)

        report = await run(svc, queue=queue, adjudicator=wiring)

        assert len(requests_of(wiring)) == 3
        after = {topic: await _row(ledger, topic=topic) for topic in topics}
        assert sorted(row.state for row in after.values()) == [
            'addressed', 'addressed', 'addressed', 'proposed', 'proposed',
        ]
        for topic, row in after.items():
            if row.state == 'proposed':
                assert row == before[topic]
        assert report.stats['auto_consolidations'] == 3
        assert report.stats['auto_consolidation_unexecuted'] == 2


class TestStaleFacts:
    """A19, K4 step 6."""

    @pytest.mark.asyncio
    async def test_a_kept_member_deleted_after_the_call_is_refused(self, svc, ledger, queue):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)

        def answer(request):
            svc.records.pop(members[0])
            return keep_shown_reply(request)

        await run(svc, queue=queue, adjudicator=_wiring(svc, answer))

        row = await _row(ledger)
        assert row.state == 'refused'
        assert _outcome(row).reason_codes == ('member_not_found',)
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert svc.canonical_ids() == []

#: A second wording of the same cluster, under another topic.
OTHER_TOPIC = 'auto-topic-beta'
OTHER_CLAIM = 'The same duplicate cluster keeps coming back under a fresh topic name'


async def _attempts(ledger, members, svc_records):
    return await read_attempts(ledger, PROJECT_ID, members_key(members, svc_records), now=NOW)


class TestAdjudicatorMemo:
    """K4 "Memo": an original decision is reused for the same members, not asked again."""

    @pytest.mark.asyncio
    async def test_an_unresolved_cluster_reproposed_elsewhere_reuses_the_decision(
        self, svc, ledger, queue,
    ):
        """A10."""
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc, verdict_reply(Decision.unresolved))
        await run(svc, queue=queue, adjudicator=wiring)
        await propose(
            ledger, topic=OTHER_TOPIC, member_ids=members, claim=OTHER_CLAIM, run_id='run-p2',
        )

        report = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        assert len(requests_of(wiring)) == 1
        row = await _row(ledger, topic=OTHER_TOPIC, run_id='run-p2')
        assert row.state == 'unresolved'
        assert _outcome(row).reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        assert _outcome(row).adjudication_reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        assert report.stats['auto_consolidation_memo_hits'] == 1
        assert report.stats['auto_consolidation_adjudications'] == 0
        assert report.stats['auto_consolidation_adjudication_cost_usd'] == 0.0

    @pytest.mark.asyncio
    async def test_a_dry_run_proceed_executes_once_writes_are_on_with_no_second_call(
        self, ledger, queue,
    ):
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(enabled=False))
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)
        await run(svc, queue=queue, adjudicator=wiring)
        assert (await _row(ledger)).state == 'dry_run'
        svc.config.consolidation_auto.enabled = True
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')

        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        assert len(requests_of(wiring)) == 1
        row = await _row(ledger, run_id='run-p2')
        assert row.state == 'addressed'
        assert _outcome(row).reused_from is None
        assert _outcome(row).adjudication_reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        for member in members:
            assert svc.metadata_of(member)['topic'] == TOPIC

    @pytest.mark.asyncio
    async def test_a_memo_adjudication_that_no_longer_parses_is_logged_and_asked_afresh(
        self, svc, ledger, queue, caplog,
    ):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc, verdict_reply(Decision.unresolved))
        await run(svc, queue=queue, adjudicator=wiring)
        original = await _row(ledger)
        recorded = _outcome(original)
        assert recorded.adjudication is not None
        withdrawn = dataclasses.replace(recorded.adjudication, decision='withdrawn')
        assert await record_outcome(
            ledger, original, dataclasses.replace(recorded, adjudication=withdrawn),
        )
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')

        with caplog.at_level(logging.WARNING, logger=_EXECUTOR_LOGGER):
            report = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        assert len(requests_of(wiring)) == 2
        assert report.stats['auto_consolidation_memo_hits'] == 0
        assert _outcome(await _row(ledger, run_id='run-p2')).adjudication_reused_from is None
        warnings = [
            r.getMessage() for r in caplog.records
            if r.name == _EXECUTOR_LOGGER and r.levelno == logging.WARNING
        ]
        assert any(
            'run-p1' in message and withdrawn.context_key in message for message in warnings
        ), warnings


class TestBoundedRetry:
    """K4 "Bounded retry", A12's attempt row."""

    @pytest.mark.asyncio
    async def test_three_failed_calls_end_unresolved_and_a_fourth_proposal_calls_nothing(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(3)
        read = {m: svc.snapshot(m) for m in members}
        wiring = _wiring(svc, connection_error())
        states = []
        for n in (1, 2, 3):
            await propose(ledger, topic=TOPIC, member_ids=members, run_id=f'run-p{n}')

            report = await run(svc, queue=queue, adjudicator=wiring, run_id=f'run-exec-{n}')

            attempts = await _attempts(ledger, members, read)
            assert attempts is not None
            assert attempts.count == n
            assert report.stats['auto_consolidation_adjudicator_failures'] == 1
            states.append((await _row(ledger, run_id=f'run-p{n}')).state)
        assert states == ['proposed', 'proposed', 'unresolved']
        assert _outcome(await _row(ledger, run_id='run-p3')).reason_codes == ('adjudicator_failed',)
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p4')

        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-4')

        assert len(requests_of(wiring)) == 3
        fourth = await _row(ledger, run_id='run-p4')
        assert fourth.state == 'unresolved'
        assert _outcome(fourth).reason_codes == ('adjudicator_failed',)
        assert svc.write_awaits() == (0, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_a_model_call_raising_counts_as_one_failure(self, svc, ledger, queue):
        members = svc.seed_many(3)
        read = {m: svc.snapshot(m) for m in members}
        await propose(ledger, topic=TOPIC, member_ids=members)

        report = await run(svc, queue=queue, adjudicator=_wiring(svc, RuntimeError('sdk bug')))

        assert (await _row(ledger)).state == 'proposed'
        attempts = await _attempts(ledger, members, read)
        assert attempts is not None
        assert (attempts.count, attempts.code) == (1, FlowReasonCode.adjudicator_failed)
        assert report.stats['auto_consolidation_adjudicator_failures'] == 1

    @pytest.mark.asyncio
    async def test_a_failed_incumbent_read_counts_as_unreadable(self, svc, ledger, queue):
        canonical = svc.seed(topic=TOPIC, canonical=True)
        svc.read_errors[canonical] = TimeoutError('read timed out')
        members = svc.seed_many(3)
        read = {m: svc.snapshot(m) for m in members}
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)

        await run(svc, queue=queue, adjudicator=wiring)

        assert requests_of(wiring) == []
        assert (await _row(ledger)).state == 'proposed'
        attempts = await _attempts(ledger, members, read)
        assert attempts is not None
        assert (attempts.count, attempts.code) == (1, FlowReasonCode.unreadable)

    @pytest.mark.asyncio
    async def test_a_failed_excluded_canonical_read_counts_as_unreadable(
        self, svc, ledger, queue,
    ):
        other = svc.seed(topic=ELSEWHERE_TOPIC, canonical=True)
        svc.read_errors[other] = TimeoutError('read timed out')
        members = [*svc.seed_many(2), svc.seed(topic=ELSEWHERE_TOPIC)]
        read = {m: svc.snapshot(m) for m in members}
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)

        await run(svc, queue=queue, adjudicator=wiring)

        assert requests_of(wiring) == []
        attempts = await _attempts(ledger, members, read)
        assert attempts is not None
        assert (attempts.count, attempts.code) == (1, FlowReasonCode.unreadable)

    @pytest.mark.asyncio
    async def test_a_failed_re_read_after_the_call_counts_as_unreadable(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(3)
        read = {m: svc.snapshot(m) for m in members}
        await propose(ledger, topic=TOPIC, member_ids=members)

        def answer(request):
            svc.read_errors[members[0]] = TimeoutError('read timed out')
            return keep_shown_reply(request)

        await run(svc, queue=queue, adjudicator=_wiring(svc, answer))

        assert (await _row(ledger)).state == 'proposed'
        attempts = await _attempts(ledger, members, read)
        assert attempts is not None
        assert (attempts.count, attempts.code) == (1, FlowReasonCode.unreadable)
        assert svc.write_awaits() == (0, 0, 0, 0)


class TestDrift:
    """K5 "Drift", called by the executor (flow decision 10)."""

    @pytest.mark.asyncio
    async def test_a_reply_from_another_model_marks_the_pass_stale_and_still_counts(
        self, svc, ledger, queue,
    ):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))

        def answer(request):
            return verdict_reply(
                Decision.proceed, shown_member_ids(request), resolved_model='gpt-6.1-sol-2027-01-01',
            )

        wiring = _wiring(svc, answer)

        await run(svc, queue=queue, adjudicator=wiring)

        assert (await _row(ledger)).state == 'addressed'
        calibration = await ledger.get_by_identity(**adjudicator_calibration_key(wiring.identity))
        assert calibration is not None
        assert calibration.state == 'stale'


#: What ``update_memory`` answers for a member that vanished before it could be tagged.
GONE = {'error': 'gone', 'error_type': 'MemoryNotFound'}


def _untaggable_cluster(svc, n=4):
    """*n* fresh members, the second of which cannot be tagged, so the topic cannot close."""
    members = svc.seed_many(n)
    svc.update_returns[members[1]] = GONE
    return members


def _fail_the_minted_canonicals_delete(svc):
    write_canonical = svc.add_memory.side_effect

    async def write_then_refuse_its_delete(**kwargs):
        added = await write_canonical(**kwargs)
        for memory_id in added.memory_ids:
            svc.delete_errors[memory_id] = TimeoutError('delete timed out')
        return added

    svc.add_memory.side_effect = write_then_refuse_its_delete


def _cycle_stats(*, adjudications=0, failures=0):
    return {
        **auto_consolidation_initial_stats(),
        'auto_consolidation_adjudications': adjudications,
        'auto_consolidation_adjudicator_failures': failures,
    }


async def _summarise(svc, run_id, stats, *, hours_ago, stage=StageId.memory_consolidator):
    """A persisted Stage summary row, through the writer Stage 1 itself uses."""
    at = NOW - timedelta(hours=hours_ago)
    report = StageReport(stage=stage, started_at=at, completed_at=at, stats=stats)
    assert await write_cycle_summary(
        svc, PROJECT_ID, report, run_id,
        stage=stage.value, recon_pool='test_cycle_summary', trim_source='test', cap=100, now=at,
    )


class TestOutage:
    """K4 "Outage", A12's blocking record."""

    async def _one_failing_call(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        return await run(svc, queue=queue, adjudicator=_wiring(svc, connection_error()))

    @pytest.mark.asyncio
    async def test_a_third_cycle_with_no_verdict_files_one_blocking_record(
        self, svc, ledger, queue,
    ):
        await _summarise(svc, 'run-s1', _cycle_stats(failures=1), hours_ago=2)
        await _summarise(svc, 'run-s2', _cycle_stats(failures=1), hours_ago=1)

        await self._one_failing_call(svc, ledger, queue)

        (esc,) = queue.get_pending()
        assert (esc.category, esc.severity) == (REFUSED_CATEGORY, 'blocking')
        assert 'adjudicator_unreachable' in esc.summary

    @pytest.mark.asyncio
    async def test_a_newer_stage2_summary_is_not_a_stage1_cycle(self, svc, ledger, queue):
        await _summarise(svc, 'run-s1', _cycle_stats(failures=1), hours_ago=3)
        await _summarise(svc, 'run-s2', _cycle_stats(failures=1), hours_ago=2)
        await _summarise(svc, 'run-s3', {'stage2': 1}, hours_ago=1, stage=StageId.task_knowledge_sync)

        await self._one_failing_call(svc, ledger, queue)

        (esc,) = queue.get_pending()
        assert 'adjudicator_unreachable' in esc.summary

    @pytest.mark.asyncio
    async def test_a_prior_cycle_with_a_verdict_files_nothing(self, svc, ledger, queue):
        await _summarise(svc, 'run-s1', _cycle_stats(adjudications=1), hours_ago=2)
        await _summarise(svc, 'run-s2', _cycle_stats(failures=1), hours_ago=1)

        await self._one_failing_call(svc, ledger, queue)

        assert queue.get_pending() == []

    @pytest.mark.asyncio
    async def test_a_cycle_that_tried_nothing_reads_no_summaries(
        self, svc, ledger, queue, monkeypatch,
    ):
        await _summarise(svc, 'run-s1', _cycle_stats(failures=1), hours_ago=2)
        await _summarise(svc, 'run-s2', _cycle_stats(failures=1), hours_ago=1)
        list_by_kind = ledger.list_by_kind
        kinds = []

        async def recording(project_id, record_kind, state):
            kinds.append(record_kind)
            return await list_by_kind(project_id, record_kind, state)

        monkeypatch.setattr(ledger, 'list_by_kind', recording)

        report = await run(svc, queue=queue)

        assert report.stats['auto_consolidation_adjudications'] == 0
        assert 'cycle_summary' not in kinds
        assert queue.get_pending() == []


class TestClosureFailure:
    """plans/consolidation-adjudicator-prd.md K4 step 8 and A17: an unclosed topic is reverted."""

    @pytest.mark.asyncio
    async def test_an_unclosed_topic_is_reverted_with_one_info_record(self, svc, ledger, queue):
        members = _untaggable_cluster(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster)

        assert svc.canonical_ids() == []
        for member in members:
            assert 'topic' not in svc.metadata_of(member)
            assert 'x_auto_consolidated_run' not in svc.metadata_of(member)
        row = await _row(ledger)
        assert row.state == 'reverted'
        outcome = _outcome(row)
        assert outcome.closure_codes == ('unstamped_cluster_member',)
        assert outcome.tagged_ids == (members[0], members[2], members[3])
        assert row.expires_at is not None
        assert datetime.fromisoformat(row.expires_at) == _retained_until(
            svc.config.consolidation_auto.outcome_retention_days,
        )
        (esc,) = queue.get_pending()
        assert esc.category == REFUSED_CATEGORY
        assert esc.severity == 'info'
        assert 'closure_failed_reverted' in esc.summary
        assert 'unstamped_cluster_member' in esc.detail
        assert members[1] in esc.detail
        assert taskmaster.calls == []
        assert report.stats['auto_consolidation_reverted'] == 1
        assert report.stats['auto_consolidation_closure_failures'] == 1
        assert report.stats['auto_consolidations'] == 0
        assert report.stats['auto_consolidations_tag_only'] == 0

    @pytest.mark.asyncio
    async def test_the_same_members_reproposed_are_refused_without_a_call(
        self, svc, ledger, queue,
    ):
        """A17."""
        members = _untaggable_cluster(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue)
        pending_before = [e.id for e in queue.get_pending()]
        del svc.update_returns[members[1]]
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        wiring = _wiring(svc)
        taskmaster = FakeTaskBackend()

        report = await run(
            svc, queue=queue, taskmaster=taskmaster, adjudicator=wiring, run_id='run-exec-2',
        )

        assert requests_of(wiring) == []
        row = await _row(ledger, run_id='run-p2')
        assert row.state == 'refused'
        outcome = _outcome(row)
        assert outcome.reason_codes == ('closure_failed_previously',)
        assert outcome.reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        assert svc.canonical_ids() == []
        assert [e.id for e in queue.get_pending()] == pending_before
        assert taskmaster.calls == []
        assert report.stats['auto_consolidation_reverted'] == 0

    @pytest.mark.asyncio
    async def test_a_reused_dry_run_proceed_that_reverts_is_refused_next_cycle(
        self, ledger, queue,
    ):
        """E10."""
        svc = FakeMemoryService(ledger, consolidation_auto=enabled_config(enabled=False))
        members = _untaggable_cluster(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        wiring = _wiring(svc)
        await run(svc, queue=queue, adjudicator=wiring)
        assert (await _row(ledger)).state == 'dry_run'
        svc.config.consolidation_auto.enabled = True
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')
        reverted = await _row(ledger, run_id='run-p2')
        assert reverted.state == 'reverted'
        assert _outcome(reverted).reused_from is None
        assert _outcome(reverted).adjudication_reused_from == ProposalRef(topic=TOPIC, run_id='run-p1')
        writes_before = svc.write_awaits()
        pending_before = [e.id for e in queue.get_pending()]
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p3')

        report = await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-3')

        row = await _row(ledger, run_id='run-p3')
        assert row.state == 'refused'
        outcome = _outcome(row)
        assert outcome.reason_codes == ('closure_failed_previously',)
        assert outcome.reused_from == ProposalRef(topic=TOPIC, run_id='run-p2')
        assert len(requests_of(wiring)) == 1
        assert svc.write_awaits() == writes_before
        assert [e.id for e in queue.get_pending()] == pending_before
        assert svc.canonical_ids() == []
        assert report.stats['auto_consolidation_reverted'] == 0

    @pytest.mark.asyncio
    async def test_a_revert_that_cannot_delete_the_canonical_files_one_blocking_record(
        self, svc, ledger, queue,
    ):
        members = _untaggable_cluster(svc)
        _fail_the_minted_canonicals_delete(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster)

        (canonical_id,) = svc.canonical_ids()
        (esc,) = queue.get_pending()
        assert esc.category == REFUSED_CATEGORY
        assert esc.severity == 'blocking'
        assert 'closure_failed_revert_failed' in esc.summary
        assert canonical_id in esc.detail
        assert 'TimeoutError' in esc.detail
        assert (await _row(ledger)).state == 'addressed'
        assert taskmaster.calls == []
        assert report.stats['auto_consolidation_reverted'] == 0
        assert report.stats['auto_consolidations'] == 0


class TestLostLedgerRow:
    @pytest.mark.asyncio
    async def test_a_row_moved_during_execution_is_counted_not_claimed(
        self, svc, ledger, queue,
    ):
        members = svc.seed_many(4)
        await propose(ledger, topic=TOPIC, member_ids=members)
        write_canonical = svc.add_memory.side_effect

        async def move_the_row_then_write(**kwargs):
            await record_outcome(
                ledger,
                await _row(ledger),
                ProposalOutcome(
                    state=ProposalState.SUPERSEDED, acted_run_id='other', acted_at=NOW.isoformat(),
                ),
            )
            return await write_canonical(**kwargs)

        svc.add_memory.side_effect = move_the_row_then_write

        report = await run(svc, queue=queue)

        (canonical_id,) = svc.canonical_ids()
        assert (await _row(ledger)).state == 'superseded'
        assert report.stats['auto_consolidations'] == 0
        assert report.stats['auto_consolidation_unrecorded'] == 1
        assert report.stats['auto_consolidation_pointers'] == [
            {'topic': TOPIC, 'canonical_id': canonical_id, 'run_id': EXEC_RUN},
        ]
        (record,) = svc.system_records
        assert record['metadata']['x_auto_consolidation']['tagged_ids'] == members


class TestCandidateIsolation:
    @pytest.mark.asyncio
    async def test_a_failing_proposal_is_left_proposed_and_the_next_still_runs(
        self, svc, ledger, queue, monkeypatch,
    ):
        failing_topic = 'auto-topic-failing'
        _, stamped = _seed_consolidated(svc, topic=failing_topic, n=8)
        await propose(ledger, topic=failing_topic, member_ids=stamped)
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        upsert = ledger.upsert_if_state

        async def fail_for_one_topic(record, **kwargs):
            if record.flag_type == failing_topic:
                raise RuntimeError('ledger write failed')
            return await upsert(record, **kwargs)

        monkeypatch.setattr(ledger, 'upsert_if_state', fail_for_one_topic)

        report = await run(svc, queue=queue)

        first_read = svc.get_memory_by_id.await_args_list[0].kwargs['memory_id']
        assert first_read in stamped, 'the failing topic must be evaluated first'
        assert (await _row(ledger, topic=failing_topic)).state == 'proposed'
        assert (await _row(ledger)).state == 'addressed'
        assert report.stats['auto_consolidations'] == 1


class TestExecutionRefusal:
    @pytest.mark.asyncio
    async def test_an_unauthorized_executor_writes_nothing_and_is_refused(self, ledger, queue):
        svc = FakeMemoryService(
            ledger,
            mem0_update=Mem0UpdateConfig(metadata_patch_allowed_agent_prefixes=['curator-']),
        )
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(4))

        report = await run(svc, queue=queue)

        assert svc.write_awaits() == (0, 0, 0, 0)
        row = await _row(ledger)
        assert row.state == 'refused'
        assert _outcome(row).reason_codes == ('execution_refused',)
        assert report.stats['auto_consolidation_refusals'] == {'execution_refused': 1}

    @pytest.mark.asyncio
    async def test_a_raising_canonical_write_is_refused_before_any_peer_patch(
        self, svc, ledger, queue,
    ):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(4))
        svc.add_error = TimeoutError('qdrant write timed out')

        report = await run(svc, queue=queue)

        svc.update_memory.assert_not_awaited()
        assert svc.canonical_ids() == []
        row = await _row(ledger)
        assert row.state == 'refused'
        assert _outcome(row).reason_codes == ('execution_refused',)
        assert report.stats['auto_consolidation_refusals'] == {'execution_refused': 1}
        (esc,) = _pending(queue)
        assert 'TimeoutError' in esc.detail

    @pytest.mark.asyncio
    async def test_a_repeated_execution_refusal_is_a_memo_copy(self, ledger, queue, caplog):
        svc = FakeMemoryService(ledger, mem0_update=_CURATOR_ONLY)
        members = svc.seed_many(4)
        wiring = _wiring(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue, adjudicator=wiring)
        pending_before = [e.id for e in queue.get_pending()]
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        caplog.clear()

        with caplog.at_level(logging.ERROR, logger=_EXECUTOR_LOGGER):
            await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        row = await _row(ledger, run_id='run-p2')
        assert row.state == 'refused'
        outcome = _outcome(row)
        assert outcome.reason_codes == ('execution_refused',)
        assert outcome.reused_from == ProposalRef(TOPIC, 'run-p1')
        assert outcome.adjudication_reused_from == ProposalRef(TOPIC, 'run-p1')
        assert len(requests_of(wiring)) == 1
        assert [e.id for e in queue.get_pending()] == pending_before
        assert svc.write_awaits() == (0, 0, 0, 0)
        assert [
            r for r in caplog.records if r.name == _EXECUTOR_LOGGER and r.levelno >= logging.ERROR
        ] == []

    @pytest.mark.asyncio
    async def test_a_refusal_after_a_reused_proceed_is_an_original(self, ledger, queue):
        svc = FakeMemoryService(
            ledger, consolidation_auto=enabled_config(enabled=False), mem0_update=_CURATOR_ONLY,
        )
        members = svc.seed_many(4)
        wiring = _wiring(svc)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue, adjudicator=wiring)
        assert (await _row(ledger)).state == 'dry_run'
        svc.config.consolidation_auto.enabled = True
        await propose(ledger, topic=TOPIC, member_ids=members, run_id='run-p2')
        pending_before = {e.id for e in queue.get_pending()}

        await run(svc, queue=queue, adjudicator=wiring, run_id='run-exec-2')

        row = await _row(ledger, run_id='run-p2')
        assert row.state == 'refused'
        outcome = _outcome(row)
        assert outcome.reason_codes == ('execution_refused',)
        assert outcome.reused_from is None
        assert outcome.adjudication_reused_from == ProposalRef(TOPIC, 'run-p1')
        filed = [e for e in queue.get_pending() if e.id not in pending_before]
        assert [(e.category, e.severity) for e in filed] == [(REFUSED_CATEGORY, 'info')]
        rows = await ledger.list_by_flag_type(PROJECT_ID, RECORD_KIND_CONSOLIDATION_PROPOSAL, TOPIC)
        assert refusal_streak(rows) == 1


#: An executor the mem0 metadata patch refuses: only ``curator-`` agents may patch.
_CURATOR_ONLY = Mem0UpdateConfig(metadata_patch_allowed_agent_prefixes=['curator-'])
_EXECUTOR_LOGGER = 'fused_memory.reconciliation.consolidation_auto_executor'


def _pending(queue, category=REFUSED_CATEGORY):
    return [e for e in queue.get_pending() if e.category == category]


def _new_ids(n):
    return [new_id() for _ in range(n)]


class TestBenignRefusal:
    """PRD B7."""

    @pytest.mark.asyncio
    async def test_an_aged_oversized_row_is_refused_with_one_info_record(
        self, svc, ledger, queue,
    ):
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21))

        report = await run(svc, queue=queue)

        (esc,) = _pending(queue)
        assert esc.level == 1
        assert esc.severity == 'info'
        assert esc.summary == f'{TOPIC}: member_count_out_of_range'
        assert esc.project_id == PROJECT_ID
        assert 'run-p1' in esc.detail
        assert 'member_count_out_of_range' in esc.detail
        row = await _row(ledger)
        assert row.state == 'refused'
        assert _outcome(row).reason_codes == ('member_count_out_of_range',)
        assert report.stats['auto_consolidation_refusals'] == {'member_count_out_of_range': 1}
        svc.get_memory_by_id.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_second_refusal_folds_into_the_pending_record(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21))
        await run(svc, queue=queue)
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21), run_id='run-p2')

        await run(svc, queue=queue, run_id='run-exec-2')

        (esc,) = _pending(queue)
        assert esc.dedupe_count == 1

    @pytest.mark.asyncio
    async def test_the_streak_escape_files_a_separate_blocking_record(self, ledger, queue):
        svc = FakeMemoryService(
            ledger, consolidation_auto=enabled_config(refusal_streak_threshold=2),
        )
        for n in range(3):
            await propose(ledger, topic=TOPIC, member_ids=_new_ids(21), run_id=f'run-p{n}')
            await run(svc, queue=queue, run_id=f'run-exec-{n}')

        records = _pending(queue)
        assert sorted(e.severity for e in records) == ['blocking', 'info']

    @pytest.mark.asyncio
    async def test_an_addressed_row_between_refusals_resets_the_streak(self, ledger, queue):
        svc = FakeMemoryService(
            ledger, consolidation_auto=enabled_config(refusal_streak_threshold=1),
        )
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21), run_id='run-p0')
        await run(svc, queue=queue, run_id='run-exec-0')
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(3), run_id='run-p1')
        addressed = await _row(ledger, run_id='run-p1')
        await record_outcome(
            ledger,
            addressed,
            ProposalOutcome(
                state=ProposalState.ADDRESSED, acted_run_id='x', acted_at=NOW.isoformat(),
            ),
        )
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21), run_id='run-p2')

        await run(svc, queue=queue, run_id='run-exec-2')

        assert [e.severity for e in _pending(queue)] == ['info']

    @pytest.mark.asyncio
    async def test_an_undecodable_row_is_refused(self, svc, ledger, queue):
        await ledger.upsert(
            ReconLedgerRecord(
                project_id=PROJECT_ID,
                record_kind=RECORD_KIND_CONSOLIDATION_PROPOSAL,
                flag_type=TOPIC,
                run_id='run-p1',
                payload_json='not json',
                state='proposed',
                created_at=NOW.isoformat(),
                expires_at='2099-01-01T00:00:00+00:00',
            ),
        )

        report = await run(svc, queue=queue)

        assert (await _row(ledger)).state == 'refused'
        assert report.stats['auto_consolidation_refusals'] == {'proposal_undecodable': 1}
        (esc,) = _pending(queue)
        assert esc.summary == f'{TOPIC}: proposal_undecodable'

    @pytest.mark.asyncio
    async def test_a_category_without_flood_weight_is_refused(self, svc, ledger, queue):
        await propose(
            ledger, topic=TOPIC, member_ids=svc.seed_many(3), category='temporal_facts',
        )

        report = await run(svc, queue=queue)

        assert (await _row(ledger)).state == 'refused'
        assert report.stats['auto_consolidation_refusals'] == {
            'category_not_consolidatable': 1,
        }
        svc.get_memory_by_id.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execution_refused_files_its_info_record(self, ledger, queue):
        svc = FakeMemoryService(
            ledger,
            mem0_update=Mem0UpdateConfig(metadata_patch_allowed_agent_prefixes=['curator-']),
        )
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(4))

        await run(svc, queue=queue)

        (esc,) = _pending(queue)
        assert esc.severity == 'info'
        assert esc.summary == f'{TOPIC}: execution_refused'

    @pytest.mark.asyncio
    async def test_no_queue_still_records_the_refusal(self, svc, ledger):
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(21))

        report = await run(svc, queue=None)

        assert (await _row(ledger)).state == 'refused'
        assert report.stats['auto_consolidation_refusals'] == {'member_count_out_of_range': 1}


class TestBacklog:
    """PRD B9."""

    def _svc(self, ledger):
        return FakeMemoryService(
            ledger,
            consolidation_auto=enabled_config(max_adjudications_per_cycle=1, backlog_multiplier=2),
        )

    @pytest.mark.asyncio
    async def test_a_tripped_backlog_executes_nothing_and_escalates_once(self, ledger, queue):
        svc = self._svc(ledger)
        topics = ['auto-topic-one', 'auto-topic-two', 'auto-topic-three']
        for topic in topics:
            await propose(ledger, topic=topic, member_ids=svc.seed_many(3))
        taskmaster = FakeTaskBackend()

        report = await run(svc, queue=queue, taskmaster=taskmaster)

        svc.get_memory_by_id.assert_not_awaited()
        svc.count_memories_by_metadata.assert_not_awaited()
        assert taskmaster.calls == []
        for topic in topics:
            assert (await _row(ledger, topic=topic)).state == 'proposed'
        (esc,) = _pending(queue, BACKLOG_CATEGORY)
        assert esc.severity == 'info'
        assert report.stats['auto_consolidation_backlog_tripped'] is True
        assert report.stats['auto_consolidation_unexecuted'] == 3
        assert report.stats['auto_consolidation_applied_cap'] == 1

    @pytest.mark.asyncio
    async def test_a_second_tripped_cycle_folds(self, ledger, queue):
        svc = self._svc(ledger)
        for topic in ['auto-topic-one', 'auto-topic-two', 'auto-topic-three']:
            await propose(ledger, topic=topic, member_ids=svc.seed_many(3))

        await run(svc, queue=queue)
        await run(svc, queue=queue, run_id='run-exec-2')

        (esc,) = _pending(queue, BACKLOG_CATEGORY)
        assert esc.dedupe_count == 1


class TestRowSelection:
    @pytest.mark.asyncio
    async def test_an_older_row_for_the_same_topic_is_superseded(self, svc, ledger, queue):
        await propose(
            ledger,
            topic=TOPIC,
            member_ids=svc.seed_many(3),
            run_id='run-r1',
            now=PROPOSED_AT - timedelta(hours=1),
        )
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3), run_id='run-r2')

        report = await run(svc, queue=queue)

        assert (await _row(ledger, run_id='run-r1')).state == 'superseded'
        assert (await _row(ledger, run_id='run-r2')).state == 'addressed'
        assert report.stats['auto_consolidation_proposals_superseded'] == 1

    @pytest.mark.asyncio
    async def test_an_expired_row_is_neither_evaluated_nor_rewritten(self, svc, ledger, queue):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members, ttl_hours=1)
        before = await _row(ledger)

        report = await run(svc, queue=queue)

        assert await _row(ledger) == before
        svc.get_memory_by_id.assert_not_awaited()
        assert report.stats['auto_consolidation_proposals_expired'] == 1


class TestVocabulary:
    def test_the_stats_carry_every_k6_key(self):
        k6 = {
            f'auto_consolidation_{name}'
            for name in (
                'adjudicator_identity', 'mode', 'adjudications', 'memo_hits',
                'adjudicator_failures', 'dropped', 'unresolved', 'repairs', 'reverted',
                'adjudication_cost_usd', 'calibration',
            )
        }

        assert k6 <= set(auto_consolidation_initial_stats())

    def test_no_gate_filing_is_counted(self):
        stats = auto_consolidation_initial_stats()

        assert 'auto_consolidation_gates_filed' not in stats
        assert 'auto_consolidation_unfiled' not in stats

    def test_every_filed_category_is_registered(self):
        categories = pytest.importorskip('escalation.categories')
        assert REFUSED_CATEGORY in categories.EscalationCategory
        assert BACKLOG_CATEGORY in categories.EscalationCategory


REVERT_AGENT = 'recon-stage-memory_consolidator'


class TestReversal:
    """PRD B10."""

    @pytest.mark.asyncio
    async def test_a_minted_run_reverts_to_no_orphan(self, svc, ledger, queue):
        members = svc.seed_many(5)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue)
        (canonical_id,) = svc.canonical_ids()
        row = await _row(ledger)

        result = await revert_auto_consolidation(svc, row, agent_id=REVERT_AGENT)

        assert result.reverted is True
        assert result.canonical_deleted == canonical_id
        assert result.untagged == tuple(members)
        assert result.failures == ()
        svc.delete_memory.assert_awaited_once()
        assert svc.delete_memory.await_args.args == (canonical_id, 'mem0')
        for member in members:
            assert 'topic' not in svc.metadata_of(member)
            assert 'x_auto_consolidated_run' not in svc.metadata_of(member)
        untag_calls = [
            c for c in svc.update_memory.await_args_list
            if c.kwargs.get('metadata_delete_keys')
        ]
        assert {c.kwargs['memory_id'] for c in untag_calls} == set(members)
        for call in untag_calls:
            assert call.kwargs['metadata_delete_keys'] == ['topic', 'x_auto_consolidated_run']
        assert await svc.get_memories_by_metadata(PROJECT_ID, {'topic': TOPIC}) == []
        assert (await _row(ledger)).state == 'reverted'

    @pytest.mark.asyncio
    async def test_a_tag_only_run_untags_only_its_own_members(self, svc, ledger, queue):
        canonical, stamped = _seed_consolidated(svc)
        fresh = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=[*stamped, *fresh, canonical])
        await run(svc, queue=queue)
        before = svc.snapshot(canonical)

        result = await revert_auto_consolidation(svc, await _row(ledger), agent_id=REVERT_AGENT)

        assert result.reverted is True
        assert result.canonical_deleted is None
        assert result.untagged == tuple(fresh)
        for member in fresh:
            assert 'topic' not in svc.metadata_of(member)
        for member in stamped:
            assert svc.metadata_of(member)['topic'] == TOPIC
        assert svc.snapshot(canonical) == before
        svc.delete_memory.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_members_are_untagged_before_a_failing_delete(self, svc, ledger, queue):
        members = svc.seed_many(3)
        await propose(ledger, topic=TOPIC, member_ids=members)
        await run(svc, queue=queue)
        (canonical_id,) = svc.canonical_ids()
        svc.delete_errors[canonical_id] = TimeoutError('delete timed out')

        result = await revert_auto_consolidation(svc, await _row(ledger), agent_id=REVERT_AGENT)

        for member in members:
            assert 'topic' not in svc.metadata_of(member)
        assert result.reverted is False
        assert [f['id'] for f in result.failures] == [canonical_id]
        assert canonical_id in svc.records
        assert (await _row(ledger)).state == 'addressed'

    @pytest.mark.asyncio
    async def test_a_retention_stamps_the_reverted_rows_expiry(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        await run(svc, queue=queue)

        result = await revert_auto_consolidation(
            svc, await _row(ledger), agent_id=REVERT_AGENT, retention=timedelta(days=90),
        )

        assert result.reverted is True
        row = await _row(ledger)
        assert row.state == 'reverted'
        assert row.expires_at is not None
        assert datetime.fromisoformat(row.expires_at) == _retained_until(90)

    @pytest.mark.asyncio
    async def test_without_a_retention_the_reverted_row_never_expires(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        await run(svc, queue=queue)

        await revert_auto_consolidation(svc, await _row(ledger), agent_id=REVERT_AGENT)

        row = await _row(ledger)
        assert row.state == 'reverted'
        assert row.expires_at is None

    @pytest.mark.parametrize('state', ['refused', 'dry_run', 'proposed'])
    @pytest.mark.asyncio
    async def test_a_row_with_no_execution_cannot_be_reverted(self, svc, ledger, state):
        await propose(ledger, topic=TOPIC, member_ids=_new_ids(3))
        row = await _row(ledger)
        if state != 'proposed':
            await record_outcome(
                ledger,
                row,
                ProposalOutcome(
                    state=ProposalState(state), acted_run_id='x', acted_at=NOW.isoformat(),
                ),
            )
            row = await _row(ledger)

        with pytest.raises(ValueError, match=state):
            await revert_auto_consolidation(svc, row, agent_id=REVERT_AGENT)

    @pytest.mark.asyncio
    async def test_an_unauthorized_agent_is_refused_before_any_write(self, svc, ledger, queue):
        await propose(ledger, topic=TOPIC, member_ids=svc.seed_many(3))
        await run(svc, queue=queue)
        writes_before = svc.write_awaits()

        with pytest.raises(RevertNotAuthorized):
            await revert_auto_consolidation(svc, await _row(ledger), agent_id='someone-else')

        assert svc.write_awaits() == writes_before


HELPER_RUN = 'run-m1'
HELPER_AGENT = 'curator-test'
HELPER_SOURCE = 'auto_consolidation_migration'


@pytest.fixture
def bare():
    return FakeMemoryService(None)


async def _verdict(svc, member_ids, topic=TOPIC):
    facts = await read_cluster_facts(
        svc, project_id=PROJECT_ID, topic=topic, member_ids=member_ids,
    )
    verdict = evaluate_auto_predicate(
        AutoProposal(topic=topic, member_ids=tuple(member_ids), category=CATEGORY),
        members=facts.members,
        canonical_count=facts.canonical_count,
        open_gate_id=None,
        existing_canonical_slugs=await read_canonical_slugs(svc, PROJECT_ID) or (),
        config=svc.config.consolidation_auto,
    )
    return verdict, facts


async def _apply(svc, verdict, facts, *, claim, topic=TOPIC):
    return await apply_auto_verdict(
        svc,
        project_id=PROJECT_ID,
        run_id=HELPER_RUN,
        now=NOW,
        topic=topic,
        claim=claim,
        category=CATEGORY,
        verdict=verdict,
        members=facts.members,
        agent_id=HELPER_AGENT,
        source=HELPER_SOURCE,
    )


class TestReadCanonicalSlugs:
    @pytest.mark.asyncio
    async def test_the_sorted_distinct_slugs_of_canonicals(self, bare):
        bare.seed(topic='zeta-topic-one', canonical=True)
        bare.seed(topic='alpha-topic-two', canonical=True)
        bare.seed(topic='alpha-topic-two', canonical=True)
        bare.seed(topic='beta-not-canonical')

        assert await read_canonical_slugs(bare, PROJECT_ID) == (
            'alpha-topic-two', 'zeta-topic-one',
        )

    @pytest.mark.asyncio
    async def test_a_raising_scroll_is_none(self, bare):
        bare.scroll_error = TimeoutError('qdrant down')

        assert await read_canonical_slugs(bare, PROJECT_ID) is None

    @pytest.mark.asyncio
    async def test_a_full_page_is_none(self, bare):
        for n in range(CANONICAL_SLUG_LIMIT):
            bare.seed(topic=f'filler-topic-{n}', canonical=True)

        assert await read_canonical_slugs(bare, PROJECT_ID) is None


class TestReadClusterFacts:
    @pytest.mark.asyncio
    async def test_live_missing_and_unreadable_members_are_told_apart(self, bare):
        live = bare.seed()
        unreadable = bare.seed()
        bare.read_errors[unreadable] = TimeoutError('read timed out')
        missing = new_id()
        bare.seed(topic=TOPIC, canonical=True)

        facts = await read_cluster_facts(
            bare, project_id=PROJECT_ID, topic=TOPIC, member_ids=[live, missing, unreadable],
        )

        assert isinstance(facts, ClusterFacts)
        assert facts.members[live] == bare.records[live]
        assert facts.members[missing] is None
        assert facts.members[unreadable] is UNREADABLE
        assert facts.canonical_count == 1

    @pytest.mark.asyncio
    async def test_a_count_that_raises_is_none(self, bare):
        member = bare.seed()
        bare.count_error = TimeoutError('count timed out')

        facts = await read_cluster_facts(
            bare, project_id=PROJECT_ID, topic=TOPIC, member_ids=[member],
        )

        assert facts.canonical_count is None


class TestApplyAutoVerdict:
    @pytest.mark.asyncio
    async def test_a_pass_mints_the_canonical_and_tags_only_unstamped_members(self, bare):
        fresh = bare.seed_many(3)
        stamped = bare.seed(topic=TOPIC)
        stamped_before = bare.snapshot(stamped)
        verdict, facts = await _verdict(bare, [*fresh, stamped])
        assert verdict.outcome is AutoOutcome.PASS

        arm = await _apply(bare, verdict, facts, claim=VALID_CLAIM)

        assert isinstance(arm, RetainArmApplied)
        (canonical_id,) = bare.canonical_ids()
        assert arm.canonical_id == canonical_id
        canonical = bare.records[canonical_id]
        assert canonical['content'] == build_auto_canonical(
            VALID_CLAIM, TOPIC, len(verdict.retain_ids), HELPER_RUN,
        )
        assert canonical['metadata']['topic'] == TOPIC
        assert canonical['metadata']['canonical'] is True
        assert canonical['metadata']['x_auto_consolidated'] == {
            'run_id': HELPER_RUN,
            'predicate_version': verdict.predicate_version,
            'members_count': len(verdict.retain_ids),
            'at': NOW.isoformat(),
        }
        for member in fresh:
            assert bare.metadata_of(member)['topic'] == TOPIC
            assert bare.metadata_of(member)['x_auto_consolidated_run'] == HELPER_RUN
        assert bare.snapshot(stamped) == stamped_before

    @pytest.mark.asyncio
    async def test_tag_only_with_no_claim_leaves_the_incumbent_untouched(self, bare):
        canonical, stamped = _seed_consolidated(bare)
        fresh = bare.seed_many(2)
        before = bare.snapshot(canonical)
        verdict, facts = await _verdict(bare, [*stamped, *fresh])
        assert verdict.outcome is AutoOutcome.PASS_TAG_ONLY

        arm = await _apply(bare, verdict, facts, claim=None)

        assert isinstance(arm, RetainArmApplied)
        assert arm.canonical_id == canonical
        patched = [c.kwargs['memory_id'] for c in bare.update_memory.await_args_list]
        assert patched == fresh
        for member in fresh:
            assert bare.metadata_of(member)['topic'] == TOPIC
            assert bare.metadata_of(member)['x_auto_consolidated_run'] == HELPER_RUN
        assert bare.snapshot(canonical) == before
        bare.add_memory.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_pass_with_no_claim_raises_before_any_read_or_write(self, bare):
        verdict, facts = await _verdict(bare, bare.seed_many(3))
        assert verdict.outcome is AutoOutcome.PASS
        reads_before = bare.get_memory_by_id.await_count

        with pytest.raises(ValueError, match=TOPIC):
            await _apply(bare, verdict, facts, claim=None)

        assert bare.write_awaits() == (0, 0, 0, 0)
        assert bare.get_memory_by_id.await_count == reads_before

    @pytest.mark.asyncio
    async def test_a_noop_verdict_raises(self, bare):
        _, stamped = _seed_consolidated(bare)
        verdict, facts = await _verdict(bare, stamped)
        assert verdict.outcome is AutoOutcome.NOOP

        with pytest.raises(ValueError, match='noop'):
            await _apply(bare, verdict, facts, claim=VALID_CLAIM)

        assert bare.write_awaits() == (0, 0, 0, 0)

    @pytest.mark.asyncio
    async def test_a_fail_verdict_raises(self, bare):
        members = bare.seed_many(3)
        bare.read_errors[members[0]] = TimeoutError('read timed out')
        verdict, facts = await _verdict(bare, members)
        assert verdict.outcome is AutoOutcome.FAIL

        with pytest.raises(ValueError, match='fail'):
            await _apply(bare, verdict, facts, claim=VALID_CLAIM)

        assert bare.write_awaits() == (0, 0, 0, 0)
