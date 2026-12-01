"""K4 step 1 as one pure ruling: predicate, repairs, keep rule, size rule, refuse class.

``plans/consolidation-adjudicator-prd.md`` K1 and K4. Every fact is a plain
record dict, ``None`` or :data:`UNREADABLE`, as the executor reads them.
"""

from __future__ import annotations

from typing import Any

import pytest

from fused_memory.config.schema import FusedMemoryConfig
from fused_memory.reconciliation.consolidation_adjudicator import Hazard
from fused_memory.reconciliation.consolidation_auto import (
    UNREADABLE,
    AutoOutcome,
    AutoProposal,
    AutoReasonCode,
    FlowReasonCode,
)
from fused_memory.reconciliation.consolidation_auto_code_ruling import (
    CodeRuling,
    RulingKind,
    rule_by_code,
)

TOPIC = 'memory-consolidation'
CATEGORY = 'procedural_knowledge'
BODY = 'The scheduler drains its queue before the watchdog fires, so a wedged unit revives.'
BANNER_BODY = '[CORRECTION 2026-11-01] ' + BODY


def _record(
    member_id: str,
    *,
    topic: str | None = None,
    canonical: bool = False,
    category: str | None = CATEGORY,
    content: str = BODY,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if category is not None:
        metadata['category'] = category
    if topic is not None:
        metadata['topic'] = topic
    if canonical:
        metadata['canonical'] = True
    return {'id': member_id, 'content': content, 'metadata': metadata}


def _members(*records: dict[str, Any]) -> dict[str, Any]:
    return {record['id']: record for record in records}


def _plain(*ids: str) -> dict[str, Any]:
    return _members(*(_record(member_id) for member_id in ids))


def _rule(
    members: dict[str, Any],
    *,
    ids: tuple[str, ...] | None = None,
    category: str = CATEGORY,
    canonical_count: int | None = 0,
    open_gate_id: str | None = None,
    slugs: tuple[str, ...] = (),
    member_min: int = 2,
    member_max: int = 8,
) -> CodeRuling:
    return rule_by_code(
        AutoProposal(topic=TOPIC, member_ids=ids or tuple(members), category=category),
        members=members,
        canonical_count=canonical_count,
        open_gate_id=open_gate_id,
        existing_canonical_slugs=slugs,
        config=FusedMemoryConfig().consolidation_auto,
        member_min=member_min,
        member_max=member_max,
    )


class TestCleanAndNoop:
    def test_a_clean_mint_is_adjudicated_over_every_member(self):
        ruling = _rule(_plain('m1', 'm2', 'm3'))

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.verdict.outcome is AutoOutcome.PASS
        assert ruling.shown_ids == ('m1', 'm2', 'm3')
        assert ruling.hazards == ()
        assert ruling.codes == ()
        assert ruling.repaired == {}
        assert ruling.excluded == ()
        assert ruling.category == CATEGORY
        assert ruling.proposed == 3
        assert not ruling.store_inconsistent

    def test_an_already_consolidated_topic_is_a_noop(self):
        members = _members(
            _record('c', topic=TOPIC, canonical=True),
            _record('m1', topic=TOPIC),
            _record('m2', topic=TOPIC),
        )

        ruling = _rule(members, canonical_count=1)

        assert ruling.kind is RulingKind.NOOP
        assert ruling.verdict.outcome is AutoOutcome.NOOP

    def test_an_open_gate_is_a_noop(self):
        ruling = _rule(_plain('m1', 'm2'), open_gate_id='5183')

        assert ruling.kind is RulingKind.NOOP


class TestRetryDecidesNothing:
    def test_an_unreadable_member_is_retried(self):
        members = _plain('m1', 'm2', 'm3')
        members['m2'] = UNREADABLE

        ruling = _rule(members)

        assert ruling.kind is RulingKind.RETRY
        assert ruling.codes == (AutoReasonCode.member_unreadable,)
        assert ruling.repaired == {}

    def test_an_unknown_canonical_count_is_retried(self):
        ruling = _rule(_plain('m1', 'm2'), canonical_count=None)

        assert ruling.kind is RulingKind.RETRY
        assert ruling.codes == (AutoReasonCode.canonical_count_unavailable,)

    def test_nothing_is_repaired_while_a_read_is_missing(self):
        members = _plain('m1', 'm2', 'm3', 'm4')
        members['m2'] = UNREADABLE
        members['m3'] = None

        ruling = _rule(members)

        assert ruling.kind is RulingKind.RETRY
        assert ruling.codes == (AutoReasonCode.member_unreadable,)
        assert ruling.repaired == {}

    def test_two_unreadable_members_name_the_code_once(self):
        members = _plain('m1', 'm2', 'm3')
        members['m1'] = UNREADABLE
        members['m2'] = UNREADABLE

        assert _rule(members).codes == (AutoReasonCode.member_unreadable,)


class TestRepair:
    def test_a_missing_member_is_dropped_and_the_rest_adjudicated(self):
        """A6: 3 named, 1 missing; keep 2 of 3 holds."""
        members = _plain('m1', 'm2', 'm3')
        members['m3'] = None

        ruling = _rule(members)

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.repaired == {'member_not_found': ('m3',)}
        assert ruling.shown_ids == ('m1', 'm2')
        assert ruling.proposed == 3
        assert ruling.verdict.outcome is AutoOutcome.PASS

    def test_too_few_left_after_repair_is_refused(self):
        """A7: 4 named, 2 missing; keep 2 of 4 fails the integer keep rule."""
        members = _plain('m1', 'm2', 'm3', 'm4')
        members['m3'] = None
        members['m4'] = None

        ruling = _rule(members)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == ('too_few_members_after_repair',)
        assert ruling.codes == (FlowReasonCode.too_few_members_after_repair,)
        assert ruling.repaired == {'member_not_found': ('m3', 'm4')}

    def test_a_member_of_another_topic_is_excluded_with_its_topic(self):
        """A11."""
        members = _members(
            _record('m1'), _record('m2'), _record('m3'), _record('m4', topic='other-topic'),
        )

        ruling = _rule(members)

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.excluded == (('m4', 'other-topic'),)
        assert ruling.repaired == {'member_different_topic': ('m4',)}
        assert ruling.shown_ids == ('m1', 'm2', 'm3')

    def test_another_topics_canonical_is_excluded_under_that_topic(self):
        members = _members(
            _record('m1'), _record('m2'), _record('m3'),
            _record('c2', topic='other-topic', canonical=True),
        )

        ruling = _rule(members)

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.excluded == (('c2', 'other-topic'),)
        assert ruling.repaired == {'member_already_canonical': ('c2',)}
        assert 'c2' not in ruling.shown_ids

    def test_a_topicless_canonical_is_dropped_but_not_excluded(self):
        members = _members(
            _record('m1'), _record('m2'), _record('m3'), _record('c2', canonical=True),
        )

        ruling = _rule(members)

        assert ruling.repaired == {'member_already_canonical': ('c2',)}
        assert ruling.excluded == ()

    def test_the_members_shared_category_replaces_the_proposals(self):
        ruling = _rule(_plain('m1', 'm2', 'm3'), category='observations_and_summaries')

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.category == CATEGORY
        assert 'proposal_category_mismatch' in ruling.repaired
        assert ruling.codes == ()

    def test_a_repair_that_leaves_one_category_takes_it(self):
        """The dropped member carried the second category; what remains agrees."""
        members = _members(
            _record('m1'), _record('m2'), _record('m3'),
            _record('m4', topic='other-topic', category='observations_and_summaries'),
        )

        ruling = _rule(members, category='observations_and_summaries')

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.category == CATEGORY
        assert set(ruling.repaired) == {'member_different_topic', 'proposal_category_mismatch'}

    def test_a_repair_that_leaves_an_already_consolidated_topic_is_a_noop(self):
        members = _members(_record('m1', topic=TOPIC), _record('m2', topic=TOPIC), _record('m3'))
        members['m3'] = None

        ruling = _rule(members, canonical_count=1)

        assert ruling.kind is RulingKind.NOOP
        assert ruling.repaired == {'member_not_found': ('m3',)}


class TestRefuseByCode:
    def test_members_in_two_categories_are_refused(self):
        members = _members(_record('m1'), _record('m2', category='observations_and_summaries'))

        ruling = _rule(members)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (AutoReasonCode.mixed_category,)
        assert not ruling.store_inconsistent

    def test_too_many_members_to_adjudicate_is_refused(self):
        ruling = _rule(_plain(*(f'm{i}' for i in range(9))), member_max=8)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (FlowReasonCode.too_many_members_to_adjudicate,)

    def test_the_refuse_class_outranks_an_adjudicator_hazard(self):
        members = _members(_record('m1'), _record('m2', content=BANNER_BODY))

        ruling = _rule(members, slugs=('consolidation-memory',))

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (AutoReasonCode.slug_near_collision,)

    def test_two_canonicals_are_a_store_inconsistency(self):
        ruling = _rule(_plain('m1', 'm2'), canonical_count=2)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (AutoReasonCode.multiple_canonicals,)
        assert ruling.store_inconsistent

    def test_a_contradicted_count_is_a_store_inconsistency(self):
        members = _members(_record('c', topic=TOPIC, canonical=True), _record('m1'), _record('m2'))

        ruling = _rule(members, canonical_count=0)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (AutoReasonCode.canonical_count_contradicted,)
        assert ruling.store_inconsistent

    def test_an_incumbent_and_one_member_fail_the_keep_rule(self):
        members = _members(_record('c', topic=TOPIC, canonical=True), _record('m1'))

        ruling = _rule(members, canonical_count=1)

        assert ruling.kind is RulingKind.REFUSE
        assert ruling.codes == (FlowReasonCode.too_few_members_after_repair,)


class TestAdjudicatorHazards:
    def test_a_bannered_member_is_adjudicated_with_its_hazard(self):
        members = _members(_record('m1'), _record('m2', content=BANNER_BODY), _record('m3'))

        ruling = _rule(members)

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.verdict.outcome is AutoOutcome.FAIL
        assert ruling.hazards == (
            Hazard(code=AutoReasonCode.member_carries_correction_banner, subject_id='m2'),
        )
        assert ruling.shown_ids == ('m1', 'm2', 'm3')

    def test_the_named_incumbent_is_not_shown_nor_counted(self):
        members = _members(
            _record('c', topic=TOPIC, canonical=True),
            _record('m1'), _record('m2'), _record('m3'),
        )

        ruling = _rule(members, canonical_count=1)

        assert ruling.kind is RulingKind.ADJUDICATE
        assert ruling.verdict.outcome is AutoOutcome.PASS_TAG_ONLY
        assert ruling.proposed == 3
        assert ruling.shown_ids == ('m1', 'm2', 'm3')


class TestKeepRuleIsIntegerArithmetic:
    @pytest.mark.parametrize(
        ('named', 'missing', 'kind'),
        [(3, 1, RulingKind.ADJUDICATE), (4, 2, RulingKind.REFUSE), (6, 2, RulingKind.ADJUDICATE)],
    )
    def test_keep_of_named(self, named, missing, kind):
        ids = tuple(f'm{i}' for i in range(named))
        members = _plain(*ids)
        for member_id in ids[:missing]:
            members[member_id] = None

        assert _rule(members).kind is kind
