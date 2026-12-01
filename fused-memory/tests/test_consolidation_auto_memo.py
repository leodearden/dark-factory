"""The adjudicator flow's memo: the index of original decisions within ``memo_days`` (PRD K4)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, timedelta

import pytest
import pytest_asyncio
from _auto_consolidation_fakes import CATEGORY, NOW, PROJECT_ID, VALID_CLAIM

from fused_memory.reconciliation.consolidation_auto_memo import (
    MemoEntry,
    MemoIndex,
    load_memo_index,
)
from fused_memory.reconciliation.consolidation_proposal import (
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    AdjudicationRecord,
    ConsolidationProposal,
    ProposalOutcome,
    ProposalRef,
    ProposalState,
    record_outcome,
    record_proposal,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore

MEMO_DAYS = 30
RETENTION = timedelta(days=90)
MEMBERS_KEY = 'mk-1'
CONTEXT_KEY = 'ctx-1'


@pytest_asyncio.fixture
async def ledger(tmp_path):
    store = ReconLedgerStore(tmp_path / 'reconciliation.db')
    await store.initialize()
    yield store
    await store.close()


def _adjudication(context_key: str = CONTEXT_KEY, decision: str = 'unresolved') -> AdjudicationRecord:
    return AdjudicationRecord(
        decision=decision,
        reason_code='conflicting_claims',
        reason='The two notes disagree and neither says which is current.',
        waivers=(),
        claim_suggestion=None,
        identity='identity-1',
        context_key=context_key,
        resolved_model='model-x',
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.01,
        latency_s=0.5,
        shown=(),
    )


async def _decided(
    ledger,
    *,
    topic: str,
    state: ProposalState,
    run_id: str = 'run-p1',
    acted_at=NOW - timedelta(hours=1),
    retention: timedelta | None = RETENTION,
    ttl_hours: int = 168,
    created_at=None,
    **fields,
) -> ProposalRef:
    proposal = ConsolidationProposal(
        project_id=PROJECT_ID,
        run_id=run_id,
        topic=topic,
        member_ids=('a', 'b'),
        category=CATEGORY,
        claim=VALID_CLAIM,
        rationale='These records state the same rule in different words.',
    )
    assert await record_proposal(
        ledger, proposal, now=created_at or acted_at - timedelta(minutes=5), ttl_hours=ttl_hours,
    )
    row = await ledger.get_by_identity(**proposal.ledger_key())
    outcome = ProposalOutcome(
        state=state,
        acted_run_id='run-exec',
        acted_at=acted_at.astimezone(UTC).isoformat(),
        **fields,
    )
    assert await record_outcome(ledger, row, outcome, retention=retention)
    return ProposalRef(topic=topic, run_id=run_id)


async def _index(ledger):
    return await load_memo_index(ledger, PROJECT_ID, now=NOW, memo_days=MEMO_DAYS)


class TestAdjudications:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'state', [ProposalState.DROPPED, ProposalState.UNRESOLVED, ProposalState.DRY_RUN],
    )
    async def test_an_original_adjudication_is_found_by_its_context_key(self, ledger, state):
        ref = await _decided(
            ledger, topic='topic-a', state=state,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )

        entry = (await _index(ledger)).adjudication(CONTEXT_KEY)

        assert isinstance(entry, MemoEntry)
        assert entry.ref == ref
        assert entry.outcome.state is state
        assert entry.outcome.adjudication == _adjudication()

    @pytest.mark.asyncio
    async def test_an_unknown_context_key_finds_nothing(self, ledger):
        await _decided(
            ledger, topic='topic-a', state=ProposalState.DROPPED,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )

        assert (await _index(ledger)).adjudication('ctx-other') is None

    @pytest.mark.asyncio
    async def test_a_memo_copy_is_never_indexed(self, ledger):
        await _decided(
            ledger, topic='topic-a', state=ProposalState.UNRESOLVED,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
            reused_from=ProposalRef(topic='topic-old', run_id='run-old'),
            adjudication_reused_from=ProposalRef(topic='topic-old', run_id='run-old'),
        )

        assert (await _index(ledger)).adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_a_fresh_adjudication_on_a_refusal_copy_is_indexed(self, ledger):
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.REFUSED,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
            reason_codes=('execution_refused',),
            reused_from=ProposalRef(topic='topic-old', run_id='run-old'),
        )
        index = await _index(ledger)

        entry = index.adjudication(CONTEXT_KEY)

        assert entry is not None
        assert entry.ref == ref
        assert index.refusal(MEMBERS_KEY, ('execution_refused',)) is None

    @pytest.mark.asyncio
    async def test_a_copy_never_extends_the_memo(self, ledger):
        original = await _decided(
            ledger, topic='topic-old', state=ProposalState.DRY_RUN, run_id='run-p1',
            acted_at=NOW - timedelta(days=MEMO_DAYS + 1),
            members_key=MEMBERS_KEY, adjudication=_adjudication(decision='proceed'),
        )
        await _decided(
            ledger, topic='topic-new', state=ProposalState.DRY_RUN, run_id='run-p2',
            acted_at=NOW - timedelta(hours=1),
            members_key=MEMBERS_KEY, adjudication=_adjudication(decision='proceed'),
            adjudication_reused_from=original,
        )

        assert (await _index(ledger)).adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_a_decision_older_than_memo_days_is_not_indexed(self, ledger):
        await _decided(
            ledger, topic='topic-a', state=ProposalState.DROPPED,
            acted_at=NOW - timedelta(days=MEMO_DAYS + 1),
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )

        assert (await _index(ledger)).adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_an_expired_row_is_not_indexed(self, ledger):
        await _decided(
            ledger, topic='topic-a', state=ProposalState.DROPPED,
            created_at=NOW - timedelta(hours=3), ttl_hours=1,
            acted_at=NOW - timedelta(hours=2), retention=None,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )

        assert (await _index(ledger)).adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_a_row_without_a_members_key_is_not_indexed(self, ledger):
        await _decided(
            ledger, topic='topic-a', state=ProposalState.DROPPED, adjudication=_adjudication(),
        )

        assert (await _index(ledger)).adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_the_newer_of_two_originals_wins(self, ledger):
        await _decided(
            ledger, topic='topic-old', state=ProposalState.UNRESOLVED,
            acted_at=NOW - timedelta(days=2),
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )
        newer = await _decided(
            ledger, topic='topic-new', state=ProposalState.DROPPED,
            acted_at=NOW - timedelta(days=1),
            members_key=MEMBERS_KEY, adjudication=_adjudication(decision='drop'),
        )

        entry = (await _index(ledger)).adjudication(CONTEXT_KEY)

        assert entry is not None
        assert entry.ref == newer


class TestRefusalsAndReverts:
    @pytest.mark.asyncio
    async def test_a_refusal_is_found_under_its_members_key_and_codes(self, ledger):
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.REFUSED,
            members_key=MEMBERS_KEY, reason_codes=('mixed_category', 'slug_near_collision'),
        )
        index = await _index(ledger)

        entry = index.refusal(MEMBERS_KEY, ('slug_near_collision', 'mixed_category'))

        assert entry is not None
        assert entry.ref == ref
        assert index.refusal(MEMBERS_KEY, ('mixed_category',)) is None
        assert index.refusal('mk-other', ('mixed_category', 'slug_near_collision')) is None

    @pytest.mark.asyncio
    async def test_a_revert_is_found_by_members_key(self, ledger):
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.REVERTED,
            members_key=MEMBERS_KEY, closure_codes=('member_unstamped',),
        )
        index = await _index(ledger)

        entry = index.revert(MEMBERS_KEY)

        assert entry is not None
        assert entry.ref == ref
        assert index.revert('mk-other') is None
        assert index.refusal(MEMBERS_KEY, ()) is None

    @pytest.mark.asyncio
    async def test_a_revert_after_a_reused_verdict_is_an_original(self, ledger):
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.REVERTED,
            members_key=MEMBERS_KEY, closure_codes=('member_unstamped',),
            adjudication=_adjudication(decision='proceed'),
            adjudication_reused_from=ProposalRef(topic='topic-old', run_id='run-old'),
        )
        index = await _index(ledger)

        entry = index.revert(MEMBERS_KEY)

        assert entry is not None
        assert entry.ref == ref
        assert index.adjudication(CONTEXT_KEY) is None

    @pytest.mark.asyncio
    async def test_a_refusal_after_a_reused_verdict_is_an_original(self, ledger):
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.REFUSED,
            members_key=MEMBERS_KEY, reason_codes=('execution_refused',),
            adjudication=_adjudication(decision='proceed'),
            adjudication_reused_from=ProposalRef(topic='topic-old', run_id='run-old'),
        )

        entry = (await _index(ledger)).refusal(MEMBERS_KEY, ('execution_refused',))

        assert entry is not None
        assert entry.ref == ref

    @pytest.mark.asyncio
    async def test_a_proposed_row_is_no_decision(self, ledger):
        proposal = ConsolidationProposal(
            project_id=PROJECT_ID, run_id='run-p1', topic='topic-a', member_ids=('a', 'b'),
            category=CATEGORY, claim=VALID_CLAIM, rationale='Same rule, different words.',
        )
        assert await record_proposal(ledger, proposal, now=NOW, ttl_hours=168)

        index = await _index(ledger)

        assert index.revert(MEMBERS_KEY) is None


class TestEmpty:
    def test_the_empty_index_finds_nothing(self):
        memo = MemoIndex.empty()

        assert memo.adjudication('k') is None
        assert memo.refusal('m', ['mixed_category']) is None
        assert memo.revert('m') is None


class TestUndecodableRows:
    @pytest.mark.asyncio
    async def test_an_undecodable_outcome_is_skipped_and_named(self, ledger, caplog):
        await ledger.upsert(
            ReconLedgerRecord(
                project_id=PROJECT_ID,
                record_kind=RECORD_KIND_CONSOLIDATION_PROPOSAL,
                flag_type='topic-broken',
                run_id='run-broken',
                payload_json=json.dumps({'outcome': {'state': 'dropped'}}),
                state=ProposalState.DROPPED.value,
                created_at=NOW.isoformat(),
                expires_at=(NOW + RETENTION).isoformat(),
            ),
        )
        ref = await _decided(
            ledger, topic='topic-a', state=ProposalState.DROPPED,
            members_key=MEMBERS_KEY, adjudication=_adjudication(),
        )

        with caplog.at_level(logging.WARNING):
            index = await _index(ledger)

        entry = index.adjudication(CONTEXT_KEY)
        assert entry is not None and entry.ref == ref
        assert any(
            record.levelno == logging.WARNING and 'topic-broken' in record.getMessage()
            for record in caplog.records
        )
