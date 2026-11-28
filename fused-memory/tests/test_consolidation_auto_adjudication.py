"""The executor's adjudicator seam: wiring, request, context key, waivers, record (PRD K3, K4, K6)."""

from __future__ import annotations

import dataclasses

import pytest
from _auto_consolidation_fakes import CATEGORY, PROJECT_ID, VALID_CLAIM, FakeMemoryService

from fused_memory.config.schema import FusedMemoryConfig
from fused_memory.reconciliation.consolidation_adjudicator import (
    AdjudicatorSettings,
    CallMeta,
    Decision,
    ExcludedMember,
    Hazard,
    MemberInput,
    Verdict,
    VerdictReasonCode,
    adjudicator_identity,
    render_request,
)
from fused_memory.reconciliation.consolidation_auto import AutoProposal, AutoReasonCode
from fused_memory.reconciliation.consolidation_auto_adjudication import (
    NO_INDEX_NOTE,
    AdjudicatorWiring,
    ReadFailed,
    adjudication_record,
    build_request,
    context_key,
    derive_waivers,
    verdict_from_record,
)
from fused_memory.reconciliation.consolidation_auto_code_ruling import (
    CodeRuling,
    RulingKind,
    rule_by_code,
)
from fused_memory.reconciliation.consolidation_proposal import SHOWN_TEXT_CHARS, content_sha256

TOPIC = 'auto-topic-alpha'
OTHER = 'other-topic-beta'
BANNER = AutoReasonCode.member_carries_correction_banner


@pytest.fixture
def svc():
    return FakeMemoryService(None)


def _facts(svc, ids):
    return {member_id: svc.snapshot(member_id) for member_id in ids}


def _ruling(svc, ids, *, canonical_count=0) -> CodeRuling:
    ruling = rule_by_code(
        AutoProposal(topic=TOPIC, member_ids=tuple(ids), category=CATEGORY),
        members=_facts(svc, ids),
        canonical_count=canonical_count,
        open_gate_id=None,
        existing_canonical_slugs=(),
        config=FusedMemoryConfig().consolidation_auto,
        member_min=2,
        member_max=8,
    )
    assert ruling.kind is RulingKind.ADJUDICATE, ruling
    return ruling


async def _build(svc, ids, *, canonical_count=0):
    return await build_request(
        svc,
        PROJECT_ID,
        topic=TOPIC,
        claim=VALID_CLAIM,
        ruling=_ruling(svc, ids, canonical_count=canonical_count),
        members=_facts(svc, ids),
        canonical_count=canonical_count,
    )


def _proceed(*kept: str, claim: str | None = None) -> Verdict:
    return Verdict(
        decision=Decision.proceed, keep_member_ids=kept, claim=claim,
        reason_code=VerdictReasonCode.same_lesson, reason='They teach one lesson.',
    )


def _not(decision: Decision) -> Verdict:
    return Verdict(
        decision=decision, keep_member_ids=(), claim=None,
        reason_code=VerdictReasonCode.not_same_lesson, reason='They teach different things.',
    )


META = CallMeta(
    identity='identity-1', resolved_model='model-resolved', input_tokens=120,
    output_tokens=30, cost_usd=0.002, latency_s=1.25,
)


class TestWiring:
    def test_from_config_carries_the_identity_of_its_settings(self):
        config = FusedMemoryConfig()

        wiring = AdjudicatorWiring.from_config(config)

        assert wiring.identity == adjudicator_identity(AdjudicatorSettings.from_config(config))
        assert wiring.settings == AdjudicatorSettings.from_config(config)
        assert callable(wiring.model_call)


class TestContextKey:
    @staticmethod
    def _key(identity='identity-1', members='members-1', excluded=('a', 'b'), incumbent='inc-1'):
        return context_key(identity, members, excluded, incumbent)

    @pytest.mark.parametrize(
        'changed',
        [{'identity': 'identity-2'}, {'members': 'members-2'}, {'excluded': ('a',)}, {'incumbent': 'inc-2'}],
        ids=['identity', 'members', 'excluded', 'incumbent'],
    )
    def test_every_input_changes_the_key(self, changed):
        assert self._key(**changed) != self._key()

    def test_excluded_order_is_ignored(self):
        assert self._key(excluded=('b', 'a')) == self._key()


class TestWaivers:
    HAZARDS = (Hazard(BANNER, 'm1'), Hazard(BANNER, 'm2'))

    def test_a_proceed_waives_each_kept_subject(self):
        assert derive_waivers(self.HAZARDS, _proceed('m1', 'm3')) == ((BANNER, 'm1'),)

    def test_keeping_every_subject_waives_both(self):
        assert derive_waivers(self.HAZARDS, _proceed('m1', 'm2')) == ((BANNER, 'm1'), (BANNER, 'm2'))

    @pytest.mark.parametrize('decision', [Decision.drop, Decision.unresolved])
    def test_no_other_decision_waives_anything(self, decision):
        assert derive_waivers(self.HAZARDS, _not(decision)) == ()


class TestBuildRequest:
    @pytest.mark.asyncio
    async def test_a_mint_shows_each_member_with_its_text_and_category(self, svc):
        ids = [svc.seed(content=f'body of member {n}') for n in range(3)]

        request = await _build(svc, ids)

        assert not isinstance(request, ReadFailed)
        assert request.topic == TOPIC
        assert request.claim == VALID_CLAIM
        assert request.category == CATEGORY
        assert request.members == tuple(
            MemberInput(id=member_id, category=CATEGORY, text=svc.records[member_id]['content'])
            for member_id in ids
        )
        assert request.excluded == ()
        assert request.incumbent_text is None
        assert request.hazards == ()

    @pytest.mark.asyncio
    async def test_a_bannered_member_carries_its_hazard(self, svc):
        ids = svc.seed_many(2) + [svc.seed(content='[CORRECTION 2026-11-01] the old rule was wrong')]

        request = await _build(svc, ids)

        assert not isinstance(request, ReadFailed)
        assert request.hazards == (Hazard(BANNER, ids[2]),)

    @pytest.mark.asyncio
    async def test_an_excluded_member_shows_its_topics_first_paragraph(self, svc):
        ids = svc.seed_many(3)
        foreign = svc.seed(topic=OTHER)
        svc.seed(content='The other topic teaches this.\n\nAnd more detail.', topic=OTHER, canonical=True)

        request = await _build(svc, [*ids, foreign])

        assert not isinstance(request, ReadFailed)
        assert request.member_ids == tuple(ids)
        assert request.excluded == (
            ExcludedMember(id=foreign, topic=OTHER, canonical_first_paragraph='The other topic teaches this.'),
        )

    @pytest.mark.asyncio
    async def test_a_topic_with_no_index_note_says_so(self, svc):
        ids = svc.seed_many(3)
        foreign = svc.seed(topic=OTHER)

        request = await _build(svc, [*ids, foreign])

        assert not isinstance(request, ReadFailed)
        assert request.excluded == (
            ExcludedMember(id=foreign, topic=OTHER, canonical_first_paragraph=NO_INDEX_NOTE),
        )

    @pytest.mark.asyncio
    async def test_a_named_incumbent_supplies_the_incumbent_text(self, svc):
        incumbent = svc.seed(content='The incumbent index note.', topic=TOPIC, canonical=True)
        ids = svc.seed_many(3)
        svc.get_memories_by_metadata.reset_mock()

        request = await _build(svc, [incumbent, *ids], canonical_count=1)

        assert not isinstance(request, ReadFailed)
        assert request.incumbent_text == 'The incumbent index note.'
        assert request.member_ids == tuple(ids)
        svc.get_memories_by_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_unnamed_incumbent_is_read(self, svc):
        svc.seed(content='The incumbent index note.', topic=TOPIC, canonical=True)
        ids = svc.seed_many(3)

        request = await _build(svc, ids, canonical_count=1)

        assert not isinstance(request, ReadFailed)
        assert request.incumbent_text == 'The incumbent index note.'

    @pytest.mark.asyncio
    async def test_a_failed_canonical_scroll_is_a_read_failure(self, svc):
        ids = svc.seed_many(3)
        foreign = svc.seed(topic=OTHER)
        svc.scroll_error = TimeoutError('scroll timed out')

        assert isinstance(await _build(svc, [*ids, foreign]), ReadFailed)

    @pytest.mark.asyncio
    async def test_a_failed_incumbent_read_is_a_read_failure(self, svc):
        incumbent = svc.seed(content='The incumbent index note.', topic=TOPIC, canonical=True)
        ids = svc.seed_many(3)
        svc.read_errors[incumbent] = TimeoutError('read timed out')

        assert isinstance(await _build(svc, ids, canonical_count=1), ReadFailed)

    @pytest.mark.asyncio
    async def test_a_missing_incumbent_is_a_read_failure(self, svc):
        ids = svc.seed_many(3)

        assert isinstance(await _build(svc, ids, canonical_count=1), ReadFailed)


class TestRecord:
    @pytest.mark.asyncio
    async def test_the_record_carries_what_was_shown_and_decided(self, svc):
        ids = [svc.seed(content='x' * 2000), svc.seed(content='a short body of text')]
        request = await _build(svc, ids)
        assert not isinstance(request, ReadFailed)
        verdict = _proceed(*ids, claim='A replacement claim that states the shared lesson plainly.')

        record = adjudication_record(
            request, verdict, META,
            members=_facts(svc, ids), waivers=((BANNER, ids[0]),),
            context_key='ctx-1', field_chars=4000,
        )

        assert record.decision == 'proceed'
        assert record.reason_code == 'same_lesson'
        assert record.reason == verdict.reason
        assert record.claim_suggestion == verdict.claim
        assert record.waivers == (('member_carries_correction_banner', ids[0]),)
        assert record.identity == META.identity
        assert record.context_key == 'ctx-1'
        assert (record.resolved_model, record.input_tokens, record.output_tokens) == (
            'model-resolved', 120, 30,
        )
        assert (record.cost_usd, record.latency_s) == (0.002, 1.25)
        assert [m.id for m in record.shown] == ids
        assert [m.content_sha256 for m in record.shown] == [
            content_sha256(svc.records[member_id]) for member_id in ids
        ]
        assert record.shown[0].text == 'x' * SHOWN_TEXT_CHARS
        assert record.shown[1].text == 'a short body of text'

    @pytest.mark.asyncio
    async def test_the_shown_text_is_the_text_as_rendered(self, svc):
        ids = [svc.seed(content='0123456789abcdef'), svc.seed(content='short')]
        request = await _build(svc, ids)
        assert not isinstance(request, ReadFailed)

        record = adjudication_record(
            request, _proceed(*ids), META,
            members=_facts(svc, ids), waivers=(), context_key='ctx-1', field_chars=10,
        )

        rendered_lines = set(render_request(request, field_chars=10).splitlines())
        assert {member.text for member in record.shown} <= rendered_lines
        assert record.shown[0].text != '0123456789abcdef', 'the long text was not cut'
        assert record.shown[1].text == 'short'


class TestVerdictFromRecord:
    @pytest.mark.asyncio
    async def test_a_recorded_verdict_is_rebuilt(self, svc):
        ids = svc.seed_many(3)
        request = await _build(svc, ids)
        assert not isinstance(request, ReadFailed)
        verdict = _proceed(ids[0], ids[1], claim='A replacement claim that states the shared lesson.')
        record = adjudication_record(
            request, verdict, META, members=_facts(svc, ids), waivers=(),
            context_key='ctx-1', field_chars=4000,
        )

        assert verdict_from_record(record, (ids[0], ids[1])) == verdict

    @pytest.mark.asyncio
    @pytest.mark.parametrize('decision', [Decision.drop, Decision.unresolved])
    async def test_a_recorded_refusal_is_rebuilt(self, svc, decision):
        ids = svc.seed_many(2)
        request = await _build(svc, ids)
        assert not isinstance(request, ReadFailed)
        record = adjudication_record(
            request, _not(decision), META, members=_facts(svc, ids), waivers=(),
            context_key='ctx-1', field_chars=4000,
        )

        assert verdict_from_record(record, ()) == _not(decision)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('field', ['decision', 'reason_code'])
    async def test_a_value_that_no_longer_parses_rebuilds_nothing(self, svc, field):
        ids = svc.seed_many(2)
        request = await _build(svc, ids)
        assert not isinstance(request, ReadFailed)
        record = adjudication_record(
            request, _proceed(*ids), META, members=_facts(svc, ids), waivers=(),
            context_key='ctx-1', field_chars=4000,
        )

        assert verdict_from_record(dataclasses.replace(record, **{field: 'retired'}), tuple(ids)) is None
