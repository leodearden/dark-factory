"""The pack ledger: plans/followup-packing-sweep-prd.md §4.3.

Every test drives :class:`PackLedger` through its public methods over a db under ``tmp_path``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError
from shared.followup_items import FollowupItem
from shared.task_statuses import TaskStatus

from fused_memory.middleware.curation_deferral import DeferReason
from fused_memory.middleware.curator_types import RewrittenTask
from fused_memory.middleware.followup_packing import PackExclusion
from fused_memory.middleware.pack_judge import VerdictDegrade, VerdictKind
from fused_memory.middleware.pack_ledger import (
    LEDGER_FILENAME,
    NOT_REJUDGED,
    LedgeredProposal,
    PackLedger,
    PackMemberImage,
    PackOutcome,
    PackProposal,
    PackRefusal,
    PackStep,
    ProposalState,
    RunTally,
    SweepStop,
    default_ledger_path,
)

PROJECT = 'proj-a'
OTHER_PROJECT = 'proj-b'
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> PackLedger:
    return PackLedger(tmp_path / 'ledger' / LEDGER_FILENAME)


def _tally(**overrides: object) -> RunTally:
    fields: dict[str, object] = {
        'held': 140,
        'candidates': 6,
        'reimaged': 1,
        'judged': 4,
        'proposed': 3,
        'rejected': 1,
        'applied': 0,
        'refused': 0,
        'exclusions': {PackExclusion.CLAIMED: 2, PackExclusion.RIDER_RESERVED: 9},
        'stopped_reason': None,
        'finished_at': T0 + timedelta(minutes=5),
    }
    fields.update(overrides)
    return RunTally.model_validate(fields)


class TestProducerProof:
    def test_a_fresh_ledger_has_written_nothing(self, ledger: PackLedger) -> None:
        assert ledger.producer_has_written() == {'runs': False, 'proposals': False, 'outcomes': False}

    def test_a_started_run_proves_the_runs_table_alone(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)

        assert ledger.producer_has_written() == {'runs': True, 'proposals': False, 'outcomes': False}


class TestRuns:
    def test_reopening_the_same_path_keeps_earlier_rows(self, tmp_path: Path) -> None:
        path = tmp_path / LEDGER_FILENAME
        run_id = PackLedger(path).start_run(PROJECT, 'observe', started_at=T0)

        reopened = PackLedger(path)

        assert [record.run_id for record in reopened.runs(PROJECT)] == [run_id]

    def test_run_ids_increase(self, ledger: PackLedger) -> None:
        first = ledger.start_run(PROJECT, 'observe', started_at=T0)
        second = ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0)
        third = ledger.start_run(PROJECT, 'enforce', started_at=T0 + timedelta(days=1))

        assert first < second < third

    def test_a_finished_run_reads_back_its_tally_and_mode(self, ledger: PackLedger) -> None:
        run_id = ledger.start_run(PROJECT, 'enforce', started_at=T0)
        tally = _tally()

        ledger.finish_run(run_id, tally)

        [record] = ledger.runs(PROJECT)
        assert (record.run_id, record.project_id, record.mode, record.started_at) == (
            run_id, PROJECT, 'enforce', T0,
        )
        assert record.tally == tally

    @pytest.mark.parametrize(
        'stopped_reason',
        [DeferReason.ALL_ACCOUNTS_CAPPED, SweepStop.JUDGE_CALL_CAP, None],
    )
    def test_the_stop_reason_round_trips_in_its_own_vocabulary(
        self, ledger: PackLedger, stopped_reason: DeferReason | SweepStop | None,
    ) -> None:
        run_id = ledger.start_run(PROJECT, 'observe', started_at=T0)

        ledger.finish_run(run_id, _tally(stopped_reason=stopped_reason))

        [record] = ledger.runs(PROJECT)
        assert record.tally is not None
        assert record.tally.stopped_reason == stopped_reason
        assert type(record.tally.stopped_reason) is type(stopped_reason)

    def test_a_run_that_never_finished_reads_back_without_a_tally(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)

        [record] = ledger.runs(PROJECT)

        assert record.tally is None

    def test_runs_reads_only_the_named_project(self, ledger: PackLedger) -> None:
        mine = ledger.start_run(PROJECT, 'observe', started_at=T0)
        ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0)

        assert [record.run_id for record in ledger.runs(PROJECT)] == [mine]

    def test_finishing_an_unknown_run_is_refused_naming_it(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='4242'):
            ledger.finish_run(4242, _tally())

    def test_a_naive_start_time_is_refused(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='timezone-aware'):
            ledger.start_run(PROJECT, 'observe', started_at=T0.replace(tzinfo=None))


class TestLastRunStartedAt:
    def test_an_empty_ledger_has_no_last_run(self, ledger: PackLedger) -> None:
        assert ledger.last_run_started_at() is None

    def test_the_latest_start_across_projects(self, ledger: PackLedger) -> None:
        ledger.start_run(PROJECT, 'observe', started_at=T0)
        ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0 + timedelta(hours=3, microseconds=5))
        ledger.start_run(PROJECT, 'observe', started_at=T0 + timedelta(hours=1))

        assert ledger.last_run_started_at() == T0 + timedelta(hours=3, microseconds=5)

    def test_a_start_in_another_offset_compares_by_instant(self, ledger: PackLedger) -> None:
        later_in_pacific = (T0 + timedelta(hours=2)).astimezone(timezone(timedelta(hours=-8)))
        ledger.start_run(PROJECT, 'observe', started_at=T0 + timedelta(hours=1))
        ledger.start_run(PROJECT, 'observe', started_at=later_in_pacific)

        assert ledger.last_run_started_at() == T0 + timedelta(hours=2)


class TestDefaultLedgerPath:
    def test_it_lives_in_the_data_dir_the_environment_names(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        monkeypatch.setenv('DARK_FACTORY_DATA_DIR', str(tmp_path / 'elsewhere'))

        assert default_ledger_path() == tmp_path / 'elsewhere' / 'pack_sweep.db'

    def test_without_the_environment_it_is_under_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('DARK_FACTORY_DATA_DIR', raising=False)

        assert default_ledger_path() == Path('data') / 'pack_sweep.db'


def _image(task_id: int, *, text_fp: str | None = None) -> PackMemberImage:
    return PackMemberImage(
        task_id=task_id,
        text_fp=text_fp or f'fp{task_id:014d}',
        dependencies=(7,),
        status=TaskStatus.PENDING,
        claimed=False,
        held=True,
        item_keys=(f'item-{task_id}',),
    )


def _item(task_id: int) -> FollowupItem:
    return FollowupItem(
        key=f'item-{task_id}',
        summary=f'observation {task_id}',
        files=(f'fused-memory/src/fused_memory/m{task_id}.py',),
        origin_task='7',
    )


def _proposal(
    run_id: int,
    member_ids: tuple[int, ...],
    *,
    verdict: VerdictKind = 'pack',
    project_id: str = PROJECT,
    pack_key: str | None = None,
    degraded: VerdictDegrade | None = None,
) -> PackProposal:
    rewrite = None if verdict != 'pack' else RewrittenTask(
        title=f'pack of {member_ids}',
        description='one coherent task',
        details='do the members as one',
        files_to_modify=sorted(f'fused-memory/src/fused_memory/m{i}.py' for i in member_ids),
        priority='low',
    )
    return PackProposal(
        run_id=run_id,
        project_id=project_id,
        pack_key=pack_key or 'k-' + '-'.join(map(str, member_ids)),
        generator='parent',
        key='7',
        survivor_id=member_ids[0],
        members=tuple(_image(i) for i in member_ids),
        union_keys=tuple(f'fused-memory/src/fused_memory/m{i}' for i in member_ids),
        rewrite=rewrite,
        items=tuple(_item(i) for i in member_ids) if verdict == 'pack' else (),
        rider_decline_hints=((member_ids[0], 'host too broad'),),
        verdict=verdict,
        justification=f'{verdict} because',
        degraded=degraded,
        raw_output=json.dumps({'verdict': verdict}),
        judge_model='claude-sonnet',
        harness_version='curator-pack-v1',
        cost_usd=0.12,
        mode_at_proposal='observe',
    )


@pytest.fixture
def run_id(ledger: PackLedger) -> int:
    return ledger.start_run(PROJECT, 'observe', started_at=T0)


def _by_id(ledger: PackLedger, project_id: str = PROJECT) -> dict[int, LedgeredProposal]:
    return {row.proposal_id: row for row in ledger.proposals(project_id)}


class TestRecordJudgement:
    def test_a_pack_is_one_proposed_row_that_round_trips(self, ledger: PackLedger, run_id: int) -> None:
        judged = _proposal(run_id, (11, 12, 13))

        (proposal_id,) = ledger.record_judgement(judged, at=T0)

        assert ledger.proposals(PROJECT) == [LedgeredProposal(
            proposal_id=proposal_id, split_from=None, state=ProposalState.PROPOSED, proposal=judged,
        )]

    def test_a_reject_is_one_rejected_row_keeping_its_degrade_and_raw_text(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        judged = _proposal(run_id, (11, 12), verdict='reject', degraded=VerdictDegrade.UNKNOWN_MEMBER)

        (proposal_id,) = ledger.record_judgement(judged, at=T0)

        [row] = ledger.proposals(PROJECT)
        assert (row.proposal_id, row.state) == (proposal_id, ProposalState.REJECTED)
        assert row.proposal.degraded is VerdictDegrade.UNKNOWN_MEMBER
        assert row.proposal.raw_output == '{"verdict": "reject"}'
        assert row.proposal.rewrite is None

    def test_a_split_lands_its_parent_and_groups_together(self, ledger: PackLedger, run_id: int) -> None:
        parent = _proposal(run_id, (11, 12, 13, 14, 15), verdict='split')
        groups = (_proposal(run_id, (11, 12)), _proposal(run_id, (13, 14)))

        parent_id, *group_ids = ledger.record_judgement(parent, groups, at=T0)

        rows = _by_id(ledger)
        assert rows[parent_id].state == ProposalState.SPLIT
        assert rows[parent_id].split_from is None
        assert [(rows[i].state, rows[i].split_from, rows[i].proposal) for i in group_ids] == [
            (ProposalState.PROPOSED, parent_id, group) for group in groups
        ]

    def test_every_recorded_proposal_has_an_outcome(self, ledger: PackLedger, run_id: int) -> None:
        recorded = [
            *ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0),
            *ledger.record_judgement(_proposal(run_id, (3, 4), verdict='reject'), at=T0),
            *ledger.record_judgement(
                _proposal(run_id, (5, 6, 7), verdict='split'), (_proposal(run_id, (5, 6)),), at=T0,
            ),
        ]

        rows = _by_id(ledger)
        assert sorted(rows) == sorted(recorded)
        assert all(isinstance(row.state, ProposalState) for row in rows.values())

    def test_a_group_that_is_not_a_pack_is_refused(self, ledger: PackLedger, run_id: int) -> None:
        parent = _proposal(run_id, (11, 12, 13, 14), verdict='split')

        with pytest.raises(ValueError, match="split group.*'pack'.*'reject'"):
            ledger.record_judgement(parent, (_proposal(run_id, (11, 12), verdict='reject'),), at=T0)
        assert ledger.proposals(PROJECT) == []

    def test_a_split_with_no_groups_is_refused(self, ledger: PackLedger, run_id: int) -> None:
        with pytest.raises(ValueError, match='split.*at least one group'):
            ledger.record_judgement(_proposal(run_id, (11, 12, 13), verdict='split'), at=T0)

    def test_groups_on_a_verdict_other_than_split_are_refused(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        with pytest.raises(ValueError, match="only a split.*'pack'"):
            ledger.record_judgement(
                _proposal(run_id, (11, 12, 13)), (_proposal(run_id, (11, 12)),), at=T0,
            )

    def test_a_group_naming_a_non_member_is_refused(self, ledger: PackLedger, run_id: int) -> None:
        parent = _proposal(run_id, (11, 12, 13), verdict='split')

        with pytest.raises(ValueError, match='99'):
            ledger.record_judgement(parent, (_proposal(run_id, (11, 99)),), at=T0)


class TestKnownPackKeys:
    def test_each_key_maps_to_its_latest_state_in_its_own_project(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        other_run = ledger.start_run(OTHER_PROJECT, 'observe', started_at=T0)
        (packed,) = ledger.record_judgement(_proposal(run_id, (1, 2), pack_key='kp'), at=T0)
        ledger.record_judgement(_proposal(run_id, (3, 4), verdict='reject', pack_key='kr'), at=T0)
        ledger.record_judgement(
            _proposal(other_run, (5, 6), pack_key='ko', project_id=OTHER_PROJECT), at=T0,
        )

        ledger.record_outcome(PackOutcome(proposal_id=packed, state=ProposalState.STALE, at=T0))

        assert ledger.known_pack_keys(PROJECT) == {
            'kp': ProposalState.STALE, 'kr': ProposalState.REJECTED,
        }

    def test_the_latest_proposal_of_a_key_wins(self, ledger: PackLedger, run_id: int) -> None:
        (first,) = ledger.record_judgement(_proposal(run_id, (1, 2), pack_key='k'), at=T0)
        ledger.record_outcome(PackOutcome(proposal_id=first, state=ProposalState.STALE, at=T0))
        ledger.record_judgement(_proposal(run_id, (1, 2), pack_key='k'), at=T0)

        assert ledger.known_pack_keys(PROJECT) == {'k': ProposalState.PROPOSED}

    def test_an_outcome_for_an_unknown_proposal_is_refused(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='4242'):
            ledger.record_outcome(PackOutcome(proposal_id=4242, state=ProposalState.STALE, at=T0))


class TestReimage:
    def test_stale_proposals_lists_only_stale_rows(self, ledger: PackLedger, run_id: int) -> None:
        (stale,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)
        ledger.record_judgement(_proposal(run_id, (3, 4)), at=T0)
        ledger.record_outcome(PackOutcome(proposal_id=stale, state=ProposalState.STALE, at=T0))

        assert [row.proposal_id for row in ledger.stale_proposals(PROJECT)] == [stale]

    def test_reimage_replaces_the_images_and_proposes_again(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        (proposal_id,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)
        ledger.record_outcome(PackOutcome(proposal_id=proposal_id, state=ProposalState.STALE, at=T0))
        fresh = tuple(image.model_copy(update={'dependencies': (7, 8)}) for image in (_image(1), _image(2)))

        ledger.reimage(proposal_id, fresh, at=T0 + timedelta(days=1))

        [row] = ledger.proposals(PROJECT)
        assert row.state == ProposalState.PROPOSED
        assert row.proposal.members == fresh

    def test_reimage_of_a_row_that_is_not_stale_is_refused(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        (proposal_id,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)

        with pytest.raises(ValueError, match=f'{proposal_id}.*proposed'):
            ledger.reimage(proposal_id, (_image(1), _image(2)), at=T0)

    def test_reimage_that_would_change_the_members_text_is_refused(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        (proposal_id,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)
        ledger.record_outcome(PackOutcome(proposal_id=proposal_id, state=ProposalState.STALE, at=T0))

        with pytest.raises(ValueError, match='pack_key'):
            ledger.reimage(proposal_id, (_image(1), _image(2, text_fp='edited00000000')), at=T0)


class TestApplicable:
    def test_proposed_packs_and_split_groups_oldest_first_up_to_the_limit(
        self, ledger: PackLedger, run_id: int,
    ) -> None:
        (first,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)
        ledger.record_judgement(_proposal(run_id, (3, 4), verdict='reject'), at=T0)
        _parent, group = ledger.record_judgement(
            _proposal(run_id, (5, 6, 7), verdict='split'), (_proposal(run_id, (5, 6)),), at=T0,
        )
        (stale,) = ledger.record_judgement(_proposal(run_id, (8, 9)), at=T0)
        (last,) = ledger.record_judgement(_proposal(run_id, (10, 11)), at=T0)
        ledger.record_outcome(PackOutcome(proposal_id=stale, state=ProposalState.STALE, at=T0))

        assert [row.proposal_id for row in ledger.applicable(PROJECT, limit=10)] == [first, group, last]
        assert [row.proposal_id for row in ledger.applicable(PROJECT, limit=2)] == [first, group]


class TestUndoTarget:
    @pytest.mark.parametrize('state', [ProposalState.APPLIED, ProposalState.PARTIAL])
    def test_an_applied_or_partial_proposal_is_its_own_undo_target(
        self, ledger: PackLedger, run_id: int, state: ProposalState,
    ) -> None:
        (proposal_id,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)
        ledger.record_outcome(PackOutcome(
            proposal_id=proposal_id,
            state=state,
            executed=(PackStep(step='rewrite', task_id=1, ok=True), PackStep(
                step='cancel', task_id=2, ok=state == ProposalState.APPLIED, error='boom',
            )),
            at=T0,
        ))

        target = ledger.undo_target(proposal_id)

        assert (target.proposal_id, target.state) == (proposal_id, state)

    def test_any_other_state_is_refused_naming_it(self, ledger: PackLedger, run_id: int) -> None:
        (proposal_id,) = ledger.record_judgement(_proposal(run_id, (1, 2)), at=T0)

        with pytest.raises(ValueError, match=f'{proposal_id}.*proposed'):
            ledger.undo_target(proposal_id)

    def test_an_unknown_proposal_is_refused_naming_it(self, ledger: PackLedger) -> None:
        with pytest.raises(ValueError, match='4242'):
            ledger.undo_target(4242)


class TestVocabulary:
    def test_pack_refusal_carries_the_prd_values(self) -> None:
        assert {refusal.value for refusal in PackRefusal} == {
            'member_changed', 'member_not_held', 'member_claimed', 'member_has_branch',
            'member_has_plan', 'member_not_pending', 'member_has_live_children',
            'dependency_mismatch', 'holder', 'dedupe_skipped', 'rider',
        }

    def test_the_states_never_rejudged(self) -> None:
        assert frozenset(ProposalState) - NOT_REJUDGED == {ProposalState.STALE, ProposalState.REFUSED}

    def test_a_refused_outcome_carries_its_reason(self) -> None:
        outcome = PackOutcome(
            proposal_id=1, state=ProposalState.REFUSED, refused_reason=PackRefusal.MEMBER_CLAIMED, at=T0,
        )

        assert outcome.refused_reason is PackRefusal.MEMBER_CLAIMED

    @pytest.mark.parametrize(
        ('state', 'reason'),
        [(ProposalState.REFUSED, None), (ProposalState.STALE, PackRefusal.MEMBER_CHANGED)],
    )
    def test_a_refused_reason_goes_with_a_refused_state_alone(
        self, state: ProposalState, reason: PackRefusal | None,
    ) -> None:
        with pytest.raises(ValidationError, match='refused_reason'):
            PackOutcome(proposal_id=1, state=state, refused_reason=reason, at=T0)
