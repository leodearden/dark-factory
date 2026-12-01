"""Heals planned from the link adjudicator's verdicts (task 6184, PRD H1/H2).

Every case runs against the in-process server in ``_link_heal_harness`` with a
real ledger on ``tmp_path``. The adjudicator is a :class:`FakeAdjudicator`, so
what is under test is which links reach it, what is ledgered from its answers,
and which escapes a run records.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest
import pytest_asyncio
from _link_heal_harness import (
    ALL_LINK_HEAL_PREFIXES,
    CHILD,
    CHILD_TEXT,
    DF,
    FAKE_ADJUDICATOR_MODEL,
    FAKE_PROMPT_SHA256,
    PARENT,
    PARENT_TEXT,
    PROJECTS,
    REIFY,
    Answer,
    FakeAdjudicator,
    LinkHealHarness,
    RecordingFiler,
    assert_store_invariants,
    build_harness,
    corpus_basis,
    run_corpus_apply,
    run_corpus_plan,
)

from fused_memory.maintenance import link_heal_executor
from fused_memory.maintenance.link_adjudicator import AdjudicationFailure, LinkPair
from fused_memory.maintenance.link_heal import BasisSource, HealAction, Report, Verdict
from fused_memory.maintenance.link_heal_executor import (
    ADJUDICATOR_ANCHOR,
    CORRECTS_SHARE_ANCHOR,
    MISFILE_SHARE_ANCHOR,
    SHARE_STOP,
    Escape,
    FoldedEscapeFiler,
    RunLimits,
    RunReport,
    run_adjudicator_plan,
    run_apply,
)
from fused_memory.maintenance.link_heal_ledger import (
    ActionState,
    AdjudicationRecord,
    Disposition,
    LinkHealLedger,
    RunSource,
)
from fused_memory.maintenance.link_heal_store import text_sha256
from fused_memory.memory_metadata import TRIAGE_CONTESTED_METADATA_KEY
from fused_memory.server.grouped_read import (
    AMENDMENT_KIND,
    CONTESTED_METADATA_KEY,
    PARENT_ID_KEY,
    SIGHTING_KIND,
)

LIMITS = RunLimits(
    max_actions_per_run=25, backlog_multiplier=5, write_failure_streak=3,
    misfile_share_ceiling=0.25, corrects_share_ceiling=0.60,
)

STORM = {'count': 3, 'threshold': 3, 'labels': ['cli_failed'], 'model': 'opus'}


def _id(prefix: str, n: int = 0) -> str:
    return f'{prefix}-0000-4000-8000-{n:012d}'


@pytest_asyncio.fixture
async def harness(build_memory_service, mock_config, tmp_path):
    built = await build_harness(
        build_memory_service, mock_config, tmp_path, metadata_patch_prefixes=ALL_LINK_HEAL_PREFIXES,
    )
    yield built
    await built.journal.close()


@pytest.fixture
def ledger(tmp_path: Path):
    opened = LinkHealLedger(tmp_path / 'link_heal.db')
    yield opened
    opened.close()


def always(answer: Answer) -> FakeAdjudicator:
    return FakeAdjudicator(lambda _text: answer)


async def adjudicated_plan(
    harness: LinkHealHarness,
    ledger: LinkHealLedger,
    adjudicate: FakeAdjudicator,
    plan_path: Path,
    limits: RunLimits = LIMITS,
    *,
    max_adjudications: int | None = None,
) -> RunReport:
    return await run_adjudicator_plan(
        adjudicate=adjudicate,
        store=harness.store(),
        census=harness.mem0,
        ledger=ledger,
        limits=limits,
        projects=PROJECTS,
        plan_path_for=lambda _run_id: plan_path,
        max_adjudications=max_adjudications,
    )


def seed_sightings(harness: LinkHealHarness, count: int) -> list[str]:
    """*count* sightings of PARENT, child texts ``sighting <n>``; their ids, in order."""
    children = [_id('aaaaaaaa', n) for n in range(count)]
    for n, child in enumerate(children):
        harness.seed_link(kind=SIGHTING_KIND, child=child, child_text=f'sighting {n}')
    return children


def scripted(words: dict[int, Verdict], default: Verdict = Verdict.EXTENDS) -> FakeAdjudicator:
    """Answer ``words[n]`` for ``sighting <n>``, else *default*."""
    return FakeAdjudicator(lambda text: words.get(int(text.split()[-1]), default))


class TestAnAdjudicatedVerdictPlansAHeal:
    @pytest.mark.asyncio
    async def test_an_extends_sighting_plans_one_relabel_on_a_ledgered_adjudication(
        self, harness, ledger, tmp_path,
    ):
        harness.seed_link(kind=SIGHTING_KIND)

        report = await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')

        (row,) = ledger.run_actions(report.run_id)
        assert row.planned.action is HealAction.RELABEL
        assert row.planned.basis_source is BasisSource.ADJUDICATOR
        adjudication = ledger.adjudication_at(
            DF, CHILD, PARENT, text_sha256(CHILD_TEXT), text_sha256(PARENT_TEXT),
            model=FAKE_ADJUDICATOR_MODEL, prompt_sha256=FAKE_PROMPT_SHA256,
        )
        assert adjudication is not None
        assert row.planned.basis_key == str(adjudication.adjudication_id)
        assert adjudication.run_id == report.run_id
        assert adjudication.record.verdict is Verdict.EXTENDS
        assert adjudication.record.reason == 'scripted EXTENDS'
        assert adjudication.record.model == FAKE_ADJUDICATOR_MODEL
        assert report.counts.adjudicated == 1
        assert report.counts.planned == 1

    @pytest.mark.asyncio
    async def test_the_run_is_a_non_writing_adjudicator_run(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)

        report = await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')

        (run,) = ledger.recent_runs(1)
        assert run.run_id == report.run_id
        assert run.source is RunSource.ADJUDICATOR
        assert run.writes is False
        assert report.plan_path == tmp_path / 'p.json'
        assert report.plan_sha256 is not None
        assert run.plan_path == tmp_path / 'p.json'


SECOND_PROMPT_SHA256 = 'b' * 64


def by_child(records):
    return {record.child_id: record for record in records}


class TestTheRecordsCarryTheAdjudication:
    @pytest.mark.asyncio
    async def test_a_new_adjudication_stores_the_adjudicators_prompt_version(
        self, harness, ledger, tmp_path,
    ):
        harness.seed_link(kind=SIGHTING_KIND)

        await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')

        adjudication = ledger.adjudication_at(
            DF, CHILD, PARENT, text_sha256(CHILD_TEXT), text_sha256(PARENT_TEXT),
            model=FAKE_ADJUDICATOR_MODEL, prompt_sha256=FAKE_PROMPT_SHA256,
        )
        assert adjudication is not None
        assert adjudication.record.prompt_sha256 == FAKE_PROMPT_SHA256
        assert adjudication.record.model == FAKE_ADJUDICATOR_MODEL

    @pytest.mark.asyncio
    async def test_every_adjudicated_record_joins_its_verdict_reason_model_and_prompt(
        self, harness, ledger, tmp_path,
    ):
        children = seed_sightings(harness, 2)
        fake = scripted({0: Verdict.EXTENDS, 1: Verdict.SAME})

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        found = by_child(ledger.run_records(report.run_id))
        for child, word in zip(children, (Verdict.EXTENDS, Verdict.SAME), strict=True):
            record = found[child]
            assert record.basis_source is BasisSource.ADJUDICATOR
            assert record.verdict is word
            assert record.reason == f'scripted {word}'
            assert record.model == FAKE_ADJUDICATOR_MODEL
            assert record.prompt_sha256 == FAKE_PROMPT_SHA256
            assert record.adjudication_id == int(record.basis_key)
        assert found[children[0]].decision is HealAction.RELABEL

    @pytest.mark.asyncio
    async def test_a_reused_adjudication_shows_its_original_prompt_and_id(
        self, harness, ledger, tmp_path,
    ):
        harness.seed_link(kind=SIGHTING_KIND)
        first = await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'a.json')
        (original,) = ledger.run_records(first.run_id)
        later = FakeAdjudicator(lambda _text: Verdict.RELATED)

        second = await adjudicated_plan(harness, ledger, later, tmp_path / 'b.json')

        (reused,) = ledger.run_records(second.run_id)
        assert later.pairs == []
        assert reused.adjudication_id == original.adjudication_id
        assert reused.prompt_sha256 == FAKE_PROMPT_SHA256
        assert reused.verdict is Verdict.EXTENDS

    @pytest.mark.asyncio
    async def test_a_corpus_record_has_no_adjudication_joined(self, harness, ledger, tmp_path):
        harness.seed_link()

        report = await run_corpus_plan(
            harness, ledger, tmp_path / 'p.json', (corpus_basis('RELATED'),),
        )

        (record,) = ledger.run_records(report.run_id)
        assert (record.basis_source, record.basis_key) == (BasisSource.CORPUS, 'H001')
        assert (record.verdict, record.reason, record.model) == (None, None, None)
        assert (record.prompt_sha256, record.adjudication_id) == (None, None)

    @pytest.mark.asyncio
    async def test_the_run_names_the_invocations_run_its_adjudicator_wrote_under(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 2)
        fake = FakeAdjudicator(lambda _text: Verdict.EXTENDS, invocation_run_id='inv-plan')

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'plan.json')

        assert ledger.resolve_run(report.run_id).invocation_run_id == 'inv-plan'


class TestOnlyVerdictRowLinksAreSent:
    @pytest.mark.asyncio
    async def test_deterministic_links_never_reach_the_adjudicator(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)
        harness.seed_link(child=_id('bbbbbbbb', 1), contested=True)
        harness.seed_link(child=_id('bbbbbbbb', 2), parent=_id('dddddddd', 2), parent_text=None)
        harness.seed(DF, _id('eeeeeeee', 0), 'the root of a chain')
        harness.seed_link(
            child=_id('eeeeeeee', 1), parent=_id('eeeeeeee', 0), parent_text=None, contested=True,
        )
        harness.seed_link(child=_id('bbbbbbbb', 3), parent=_id('eeeeeeee', 1), parent_text=None)
        harness.seed(REIFY, _id('ffffffff', 0), 'a parent in another project')
        harness.seed_link(child=_id('bbbbbbbb', 4), parent=_id('ffffffff', 0), parent_text=None)
        fake = always(Verdict.EXTENDS)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert fake.pairs == [
            LinkPair(key=f'{DF}:{CHILD}', child_text=CHILD_TEXT, parent_text=PARENT_TEXT),
        ]
        assert [item.name for item in dataclasses.fields(LinkPair)] == [
            'key', 'child_text', 'parent_text',
        ]
        counts = report.counts
        assert (counts.contested_reported, counts.chain_reported, counts.cross_project_reported) == (
            2, 1, 1,
        )
        assert dict(counts.planned_by_action) == {
            HealAction.RELABEL.value: 1, HealAction.DETACH.value: 1,
        }


class TestJudgedPairsAreReused:
    @pytest.mark.asyncio
    async def test_a_pair_judged_at_its_current_hashes_is_not_sent_again(
        self, harness, ledger, tmp_path,
    ):
        harness.seed_link(kind=SIGHTING_KIND)
        await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')
        fake = always(Verdict.RELATED)

        second = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert fake.pairs == []
        assert second.counts.adjudications_reused == 1
        assert second.counts.adjudicated == 1
        assert second.counts.already_pending == 1
        assert dict(second.counts.planned_by_action) == {HealAction.RELABEL.value: 1}

    @pytest.mark.asyncio
    async def test_another_prompt_version_asks_again_and_reuses_nothing(
        self, harness, ledger, tmp_path,
    ):
        children = seed_sightings(harness, 3)
        first_fake = always(Verdict.EXTENDS)
        await adjudicated_plan(harness, ledger, first_fake, tmp_path / 'a.json')
        later = FakeAdjudicator(lambda _text: Verdict.EXTENDS, prompt_sha256=SECOND_PROMPT_SHA256)

        second = await adjudicated_plan(harness, ledger, later, tmp_path / 'b.json')

        assert sorted(pair.key for pair in later.pairs) == sorted(
            pair.key for pair in first_fake.pairs
        )
        assert second.counts.adjudications_reused == 0
        found = by_child(ledger.run_records(second.run_id))
        for n, child in enumerate(children):
            made = ledger.adjudication_at(
                DF, child, PARENT, text_sha256(f'sighting {n}'), text_sha256(PARENT_TEXT),
                model=FAKE_ADJUDICATOR_MODEL, prompt_sha256=SECOND_PROMPT_SHA256,
            )
            assert made is not None
            assert made.run_id == second.run_id
            assert made.record.prompt_sha256 == SECOND_PROMPT_SHA256
            assert found[child].basis_key == str(made.adjudication_id)
            assert found[child].prompt_sha256 == SECOND_PROMPT_SHA256

    @pytest.mark.asyncio
    async def test_a_verdict_by_another_model_is_never_reused(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)
        calibration = ledger.start_run(RunSource.CALIBRATION, writes=False)
        ledger.add_adjudications(calibration, [AdjudicationRecord(
            project_id=DF, child_id=CHILD, parent_id=PARENT,
            child_sha256=text_sha256(CHILD_TEXT), parent_sha256=text_sha256(PARENT_TEXT),
            verdict=Verdict.RELATED, reason='calibrated', model='another-model',
            prompt_sha256=FAKE_PROMPT_SHA256,
        )])
        fake = always(Verdict.EXTENDS)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert [pair.child_text for pair in fake.pairs] == [CHILD_TEXT]
        assert report.counts.adjudications_reused == 0
        assert dict(report.counts.planned_by_action) == {HealAction.RELABEL.value: 1}

    @pytest.mark.asyncio
    async def test_an_edited_child_is_adjudicated_again(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)
        await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')
        harness.mem0.payload(DF, CHILD)['data'] = 'the child note, edited'
        fake = always(Verdict.RELATED)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert [pair.child_text for pair in fake.pairs] == ['the child note, edited']
        assert report.counts.adjudications_reused == 0
        assert dict(report.counts.planned_by_action) == {HealAction.DETACH.value: 1}


class TestAFailedAdjudication:
    @pytest.mark.asyncio
    async def test_is_counted_and_never_ledgered(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)

        report = await adjudicated_plan(
            harness, ledger, always(AdjudicationFailure.PARSE_FAILURE), tmp_path / 'p.json',
        )

        assert ledger.adjudication_at(
            DF, CHILD, PARENT, text_sha256(CHILD_TEXT), text_sha256(PARENT_TEXT),
            model=FAKE_ADJUDICATOR_MODEL, prompt_sha256=FAKE_PROMPT_SHA256,
        ) is None
        assert ledger.adjudication_verdicts({report.run_id}) == []
        assert report.counts.adjudication_failed == 1
        assert report.counts.unexamined == 1
        assert report.counts.planned == 0
        assert report.counts.complete is False


def asked_keys(fake: FakeAdjudicator) -> set[str]:
    return {pair.key for pair in fake.pairs}


class TestTheAdjudicationCap:
    @pytest.mark.asyncio
    async def test_only_the_capped_number_of_pairs_is_asked_and_the_rest_are_unexamined(
        self, harness, ledger, tmp_path,
    ):
        children = seed_sightings(harness, 5)
        fake = always(Verdict.EXTENDS)

        report = await adjudicated_plan(
            harness, ledger, fake, tmp_path / 'p.json', max_adjudications=2,
        )

        assert len(fake.pairs) == 2
        assert report.counts.adjudications_asked == 2
        assert report.counts.adjudication_capped == 3
        assert report.counts.unexamined == 3
        assert report.counts.complete is False
        asked = asked_keys(fake)
        unasked = [
            record for record in ledger.run_records(report.run_id)
            if f'{DF}:{record.child_id}' not in asked
        ]
        assert sorted(record.child_id for record in unasked) == sorted(
            child for child in children if f'{DF}:{child}' not in asked
        )
        for record in unasked:
            assert record.decision is Report.UNEXAMINED
            assert record.disposition is Disposition.REPORTED
            assert record.action_id is None

    @pytest.mark.asyncio
    async def test_reused_verdicts_do_not_count_against_the_cap(self, harness, ledger, tmp_path):
        seed_sightings(harness, 5)
        first_fake, second_fake, third_fake = (always(Verdict.EXTENDS) for _ in range(3))
        await adjudicated_plan(
            harness, ledger, first_fake, tmp_path / 'a.json', max_adjudications=2,
        )

        second = await adjudicated_plan(
            harness, ledger, second_fake, tmp_path / 'b.json', max_adjudications=2,
        )
        third = await adjudicated_plan(
            harness, ledger, third_fake, tmp_path / 'c.json', max_adjudications=2,
        )

        assert second.counts.adjudications_reused == 2
        assert second.counts.adjudications_asked == 2
        assert second.counts.adjudication_capped == 1
        assert asked_keys(second_fake).isdisjoint(asked_keys(first_fake))
        assert second.counts.complete is False
        assert third.counts.adjudications_reused == 4
        assert third.counts.adjudications_asked == 1
        assert third.counts.adjudication_capped == 0
        assert asked_keys(third_fake).isdisjoint(asked_keys(first_fake) | asked_keys(second_fake))
        assert third.counts.complete is True

    @pytest.mark.asyncio
    async def test_a_failed_verdict_still_counts_as_asked(self, harness, ledger, tmp_path):
        seed_sightings(harness, 5)
        answers = iter([AdjudicationFailure.PARSE_FAILURE])
        fake = FakeAdjudicator(lambda _text: next(answers, Verdict.EXTENDS))

        report = await adjudicated_plan(
            harness, ledger, fake, tmp_path / 'p.json', max_adjudications=2,
        )

        assert report.counts.adjudications_asked == 2
        assert report.counts.adjudication_failed == 1
        assert report.counts.adjudication_capped == 3

    @pytest.mark.asyncio
    async def test_the_cap_is_shared_in_turn_by_project(self, harness, ledger, tmp_path):
        seed_sightings(harness, 5)
        for n in range(2):
            harness.seed_link(
                kind=SIGHTING_KIND, child=_id('cccccccc', n), parent=_id('dddddddd', n),
                child_text=f'reify sighting {n}', project=REIFY,
            )
        fake = always(Verdict.EXTENDS)

        report = await adjudicated_plan(
            harness, ledger, fake, tmp_path / 'p.json', max_adjudications=4,
        )

        assert len(fake.pairs) == 4
        assert report.counts.adjudication_capped == 3
        unasked = Counter(
            record.project_id for record in ledger.run_records(report.run_id)
            if record.decision is Report.UNEXAMINED
        )
        assert unasked == {DF: 3}

    @pytest.mark.asyncio
    async def test_an_uncapped_plan_asks_every_unjudged_pair(self, harness, ledger, tmp_path):
        seed_sightings(harness, 5)
        fake = always(Verdict.EXTENDS)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert len(fake.pairs) == 5
        assert report.counts.adjudications_asked == 5
        assert report.counts.adjudication_capped == 0
        assert report.counts.complete is True


class TestAPlanRunRecordsEscapesAndFilesNone:
    @pytest.mark.asyncio
    async def test_an_adjudicator_storm_would_escape(self, harness, ledger, tmp_path):
        harness.seed_link(kind=SIGHTING_KIND)
        fake = FakeAdjudicator(lambda _text: AdjudicationFailure.CLI_FAILED, storm=STORM)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert report.counts.would_escape == (ADJUDICATOR_ANCHOR,)
        assert report.counts.escaped == ()

    @pytest.mark.asyncio
    async def test_a_misfile_share_over_its_ceiling_would_escape_and_still_plans(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 30)
        fake = scripted({n: Verdict.RELATED for n in range(12)})

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert report.counts.would_escape == (MISFILE_SHARE_ANCHOR,)
        assert report.counts.escaped == ()
        assert report.counts.adjudicated == 30
        assert dict(report.counts.planned_by_action) == {
            HealAction.DETACH.value: 12, HealAction.RELABEL.value: 18,
        }
        document = json.loads((tmp_path / 'p.json').read_text(encoding='utf-8'))
        assert len(document['actions']) == 30

    @pytest.mark.asyncio
    async def test_fewer_than_twenty_adjudications_never_trip_a_share(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 19)
        fake = scripted({n: Verdict.RELATED for n in range(10)})

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert report.counts.would_escape == ()

    @pytest.mark.asyncio
    async def test_a_corrects_share_over_its_ceiling_would_escape(self, harness, ledger, tmp_path):
        seed_sightings(harness, 30)
        fake = scripted({n: Verdict.CORRECTS for n in range(19)})

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert report.counts.would_escape == (CORRECTS_SHARE_ANCHOR,)


async def adjudicated_apply(
    harness: LinkHealHarness,
    ledger: LinkHealLedger,
    filer: RecordingFiler,
    *,
    approved_plan_sha256: str | None = None,
) -> RunReport:
    return await run_apply(
        store=harness.store(),
        ledger=ledger,
        limits=LIMITS,
        filer=filer,
        source=RunSource.ADJUDICATOR,
        approved_plan_sha256=approved_plan_sha256,
    )


def assert_refused(
    harness: LinkHealHarness, ledger: LinkHealLedger, report: RunReport, pending: int,
) -> None:
    """The apply wrote nothing and left every heal pending, as planned."""
    assert harness.mem0.write_count == 0
    assert harness.journal_rows() == []
    rows = ledger.pending_actions(RunSource.ADJUDICATOR)
    assert len(rows) == pending
    assert {row.state for row in rows} == {ActionState.PLANNED}
    assert report.counts.planned == pending
    assert report.counts.not_attempted == pending
    assert report.counts.applied == 0
    assert report.counts.stopped_by == SHARE_STOP
    assert report.counts.complete is False


class TestApplyRefusesAdjudicatedHealsPastAShareCeiling:
    @pytest.mark.asyncio
    async def test_a_misfile_share_past_its_ceiling_writes_nothing_and_escalates_once(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 30)
        await adjudicated_plan(
            harness, ledger, scripted({n: Verdict.RELATED for n in range(12)}), tmp_path / 'p.json',
        )
        filer = RecordingFiler()

        report = await adjudicated_apply(harness, ledger, filer)

        assert_refused(harness, ledger, report, pending=30)
        (escape,) = filer.escapes
        assert escape.anchor == MISFILE_SHARE_ANCHOR
        assert (escape.detail['n'], escape.detail['count']) == (30, 12)
        assert report.counts.escaped == (
            {'anchor': MISFILE_SHARE_ANCHOR, 'escalation_id': 'esc-recorded-1'},
        )

    @pytest.mark.asyncio
    async def test_an_approved_plan_sha_does_not_lift_the_ceiling(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 30)
        plan = await adjudicated_plan(
            harness, ledger, scripted({n: Verdict.RELATED for n in range(12)}), tmp_path / 'p.json',
        )
        filer = RecordingFiler()

        report = await adjudicated_apply(
            harness, ledger, filer, approved_plan_sha256=plan.plan_sha256,
        )

        assert_refused(harness, ledger, report, pending=30)
        assert [escape.anchor for escape in filer.escapes] == [MISFILE_SHARE_ANCHOR]
        assert report.counts.approved_plan_sha256 == plan.plan_sha256

    @pytest.mark.asyncio
    async def test_a_corrects_share_past_its_ceiling_escalates_under_its_own_anchor(
        self, harness, ledger, tmp_path,
    ):
        seed_sightings(harness, 30)
        await adjudicated_plan(
            harness, ledger, scripted({n: Verdict.CORRECTS for n in range(19)}), tmp_path / 'p.json',
        )
        filer = RecordingFiler()

        report = await adjudicated_apply(harness, ledger, filer)

        assert_refused(harness, ledger, report, pending=30)
        assert [escape.anchor for escape in filer.escapes] == [CORRECTS_SHARE_ANCHOR]

    @pytest.mark.asyncio
    async def test_under_both_ceilings_an_adjudicated_heal_applies_and_verifies(
        self, harness, ledger, tmp_path,
    ):
        harness.seed_link(kind=SIGHTING_KIND)
        await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')
        filer = RecordingFiler()

        report = await adjudicated_apply(harness, ledger, filer)

        assert filer.escapes == []
        assert report.counts.applied == 1
        assert report.counts.complete is True
        assert harness.mem0.payload(DF, CHILD)['kind'] == 'amendment'
        (journal_row,) = harness.journal_rows()
        assert journal_row['agent_id'] == f'link-heal-{report.run_id[:8]}'

    @pytest.mark.asyncio
    async def test_a_corpus_apply_has_no_adjudications_behind_it(self, harness, ledger, tmp_path):
        children = seed_sightings(harness, 20)
        bases = tuple(
            corpus_basis(
                'RELATED' if n < 12 else 'EXTENDS',
                child=child, child_text=f'sighting {n}', key=f'H{n:03d}',
            )
            for n, child in enumerate(children)
        )
        await run_corpus_plan(harness, ledger, tmp_path / 'p.json', bases, LIMITS)
        filer = RecordingFiler()

        report = await run_corpus_apply(harness, ledger, limits=LIMITS, filer=filer)

        assert filer.escapes == []
        assert report.counts.applied == 20
        assert report.counts.stopped_by is None


async def replan_on_reused_verdicts(
    harness: LinkHealHarness, ledger: LinkHealLedger, plan_path: Path,
) -> RunReport:
    """A re-plan whose every heal rests on verdicts an earlier plan run made.

    30 sightings are judged, 12 of them misfile. Their children are relabelled to
    amendments at unchanged texts, so an apply at a raised ceiling finds every heal
    stale. The re-plan reuses all 30 verdicts and stages 12 new detaches.
    """
    children = seed_sightings(harness, 30)
    await adjudicated_plan(harness, ledger, scripted({n: Verdict.RELATED for n in range(12)}), plan_path)
    for child in children:
        harness.mem0.payload(DF, child)['kind'] = AMENDMENT_KIND
    stale = await run_apply(
        store=harness.store(), ledger=ledger,
        limits=dataclasses.replace(LIMITS, misfile_share_ceiling=1.0),
        filer=RecordingFiler(), source=RunSource.ADJUDICATOR,
    )
    assert stale.counts.skipped_stale == 30
    never_asked = always(Verdict.EXTENDS)
    report = await adjudicated_plan(harness, ledger, never_asked, plan_path)
    assert never_asked.pairs == []
    assert report.counts.adjudications_reused == 30
    assert dict(report.counts.planned_by_action) == {HealAction.DETACH.value: 12}
    return report


class TestHealsPlannedOnReusedVerdictsMeetTheSameCeilings:
    @pytest.mark.asyncio
    async def test_the_replan_forecasts_the_misfile_share_escape(self, harness, ledger, tmp_path):
        report = await replan_on_reused_verdicts(harness, ledger, tmp_path / 'p.json')

        assert report.counts.would_escape == (MISFILE_SHARE_ANCHOR,)
        assert report.counts.escaped == ()

    @pytest.mark.asyncio
    async def test_apply_refuses_its_heals_and_escalates_once(self, harness, ledger, tmp_path):
        await replan_on_reused_verdicts(harness, ledger, tmp_path / 'p.json')
        filer = RecordingFiler()

        report = await adjudicated_apply(harness, ledger, filer)

        assert_refused(harness, ledger, report, pending=12)
        (escape,) = filer.escapes
        assert escape.anchor == MISFILE_SHARE_ANCHOR
        assert (escape.detail['n'], escape.detail['count']) == (30, 12)


class TestATriageStampedContestIsAdjudicated:
    """H1 row 2 amendment (task 6533): a contest triage stamped is sent; a hand-declared one is not.

    CHILD is the triage-stamped contest; its sibling under the same parent is a
    hand-declared one. One verdict is far below
    ``link_heal_executor.SHARE_ESCAPE_MIN_PAIRS``, so no share ceiling refuses
    the apply.
    """

    HAND_DECLARED = _id('bbbbbbbb', 1)

    def _seed(self, harness: LinkHealHarness) -> None:
        harness.seed_link(contested=True, contested_by_triage=True)
        harness.seed_link(child=self.HAND_DECLARED, parent_text=None, contested=True)

    @pytest.mark.asyncio
    async def test_only_the_triage_stamped_contest_is_sent_and_it_counts_as_adjudicated(
        self, harness, ledger, tmp_path,
    ):
        self._seed(harness)
        fake = always(Verdict.RELATED)

        report = await adjudicated_plan(harness, ledger, fake, tmp_path / 'p.json')

        assert fake.pairs == [
            LinkPair(key=f'{DF}:{CHILD}', child_text=CHILD_TEXT, parent_text=PARENT_TEXT),
        ]
        counts = report.counts
        assert counts.adjudicated == 1
        assert counts.contested_reported == 1
        assert dict(counts.planned_by_action) == {HealAction.DETACH.value: 1}

    @pytest.mark.asyncio
    async def test_applying_the_detach_drops_the_contest_with_the_link_and_leaves_the_hand_declared_one(
        self, harness, ledger, tmp_path,
    ):
        self._seed(harness)
        await adjudicated_plan(harness, ledger, always(Verdict.RELATED), tmp_path / 'p.json')

        report = await adjudicated_apply(harness, ledger, RecordingFiler())

        assert report.counts.applied == 1
        detached = harness.mem0.payload(DF, CHILD)
        for key in (PARENT_ID_KEY, 'kind', CONTESTED_METADATA_KEY, TRIAGE_CONTESTED_METADATA_KEY):
            assert key not in detached, (key, detached)
        kept = harness.mem0.payload(DF, self.HAND_DECLARED)
        assert kept[PARENT_ID_KEY] == PARENT
        assert kept['kind'] == AMENDMENT_KIND
        assert kept[CONTESTED_METADATA_KEY] is True
        (journal_row,) = harness.journal_rows()
        assert journal_row['params']['metadata_delete_keys'] == [
            PARENT_ID_KEY, 'kind', CONTESTED_METADATA_KEY, TRIAGE_CONTESTED_METADATA_KEY,
        ]
        assert_store_invariants(harness)

    @pytest.mark.asyncio
    async def test_an_agreeing_verdict_on_a_triage_contest_plans_nothing(
        self, harness, ledger, tmp_path,
    ):
        self._seed(harness)

        report = await adjudicated_plan(harness, ledger, always(Verdict.EXTENDS), tmp_path / 'p.json')

        assert report.counts.adjudicated == 1
        assert report.counts.planned == 0
        assert report.counts.no_action == 1
        assert harness.mem0.write_count == 0


class TestEveryExecutorAnchorHasARoute:
    def test_the_folded_filer_routes_every_exported_anchor(self):
        anchors = {
            value
            for name, value in vars(link_heal_executor).items()
            if name.endswith('_ANCHOR') and isinstance(value, str)
        }
        assert {MISFILE_SHARE_ANCHOR, CORRECTS_SHARE_ANCHOR, ADJUDICATOR_ANCHOR} <= anchors
        filer = FoldedEscapeFiler(project_root=None)

        for anchor in sorted(anchors):
            assert filer(Escape(anchor=anchor, summary='s', detail={})) is None
