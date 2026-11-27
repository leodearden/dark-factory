"""The adjudicator flow's bounded retry: one attempt row per members key (PRD K4)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, timedelta

import pytest
import pytest_asyncio
from _auto_consolidation_fakes import NOW, PROJECT_ID

from fused_memory.reconciliation.consolidation_auto import FlowReasonCode
from fused_memory.reconciliation.consolidation_auto_attempts import (
    ATTEMPT_LIMIT,
    ATTEMPT_TTL,
    Attempts,
    count_attempt,
    read_attempts,
)
from fused_memory.reconciliation.consolidation_proposal import adjudication_attempt_key
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore

MEMBERS_KEY = 'mk-1'
FAILED = FlowReasonCode.adjudicator_failed
UNREADABLE = FlowReasonCode.unreadable


@pytest_asyncio.fixture
async def ledger(tmp_path):
    store = ReconLedgerStore(tmp_path / 'reconciliation.db')
    await store.initialize()
    yield store
    await store.close()


async def _count(ledger, code=FAILED, *, now=NOW):
    return await count_attempt(ledger, PROJECT_ID, MEMBERS_KEY, code, now=now)


async def _stored(ledger):
    return await ledger.get_by_identity(**adjudication_attempt_key(PROJECT_ID, MEMBERS_KEY))


def test_the_bounds():
    assert ATTEMPT_LIMIT == 3
    assert ATTEMPT_TTL.days == 7


class TestCounting:
    @pytest.mark.asyncio
    async def test_the_first_attempt_writes_the_row(self, ledger):
        attempts = await _count(ledger)

        assert attempts == Attempts(count=1, code=FAILED, exhausted=False)
        row = await _stored(ledger)
        assert row is not None
        assert json.loads(row.payload_json) == {'count': 1, 'code': 'adjudicator_failed'}
        assert row.state == 'counting'
        assert row.expires_at == (NOW + timedelta(days=7)).astimezone(UTC).isoformat()

    @pytest.mark.asyncio
    async def test_the_third_attempt_is_exhausted_and_carries_its_code(self, ledger):
        await _count(ledger, UNREADABLE)
        await _count(ledger, UNREADABLE)

        attempts = await _count(ledger, UNREADABLE)

        assert attempts == Attempts(count=3, code=UNREADABLE, exhausted=True)
        row = await _stored(ledger)
        assert row is not None and row.state == 'exhausted'

    @pytest.mark.asyncio
    async def test_an_exhausted_row_is_returned_as_is(self, ledger):
        for _ in range(3):
            await _count(ledger)
        before = await _stored(ledger)

        attempts = await _count(ledger, UNREADABLE)

        assert attempts == Attempts(count=3, code=FAILED, exhausted=True)
        assert await _stored(ledger) == before

    @pytest.mark.asyncio
    async def test_later_increments_keep_the_first_expiry(self, ledger):
        await _count(ledger, now=NOW)

        await _count(ledger, now=NOW + timedelta(days=1))

        row = await _stored(ledger)
        assert row is not None
        assert json.loads(row.payload_json)['count'] == 2
        assert row.expires_at == (NOW + timedelta(days=7)).astimezone(UTC).isoformat()

    @pytest.mark.asyncio
    async def test_an_expired_row_starts_counting_again(self, ledger):
        for _ in range(3):
            await _count(ledger, now=NOW - timedelta(days=8))

        attempts = await _count(ledger)

        assert attempts == Attempts(count=1, code=FAILED, exhausted=False)

    @pytest.mark.asyncio
    async def test_a_lost_compare_and_set_is_not_an_increment(self, ledger, tmp_path, caplog):
        class _Racing(ReconLedgerStore):
            async def upsert_if_state(self, record, *, existing_state):
                return False

        racing = _Racing(tmp_path / 'reconciliation.db')
        await racing.initialize()
        try:
            with caplog.at_level(logging.WARNING):
                attempts = await count_attempt(racing, PROJECT_ID, MEMBERS_KEY, FAILED, now=NOW)
        finally:
            await racing.close()

        assert attempts is None
        assert await _stored(ledger) is None
        assert any(MEMBERS_KEY in record.getMessage() for record in caplog.records)


class TestReading:
    @pytest.mark.asyncio
    async def test_no_row_reads_none(self, ledger):
        assert await read_attempts(ledger, PROJECT_ID, MEMBERS_KEY, now=NOW) is None

    @pytest.mark.asyncio
    async def test_an_expired_row_reads_none(self, ledger):
        await _count(ledger, now=NOW - timedelta(days=8))

        assert await read_attempts(ledger, PROJECT_ID, MEMBERS_KEY, now=NOW) is None

    @pytest.mark.asyncio
    async def test_a_live_row_reads_its_count(self, ledger):
        await _count(ledger)
        await _count(ledger)

        attempts = await read_attempts(ledger, PROJECT_ID, MEMBERS_KEY, now=NOW)

        assert attempts == Attempts(count=2, code=FAILED, exhausted=False)
