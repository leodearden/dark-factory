"""The packing sweep's tick and loop: plans/followup-packing-sweep-prd.md §4.3 and §4.5.

Every scenario seeds a held pool in a real store, drives ``PackSweep.tick`` (or ``run_loop``) with
the judge stubbed at the LLM boundary, and reads the outcome back through the pack ledger.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import sqlite3
from collections.abc import AsyncIterator, Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from _curator_helpers import agent_result, prepared, zot_agent_result
from _pack_sweep_fixtures import (
    FIVE_PACK_DECLINE,
    LOCK_DEPTH,
    ObservePool,
    StoreDouble,
    SweepWorld,
    build_curator,
    item_record,
    judge_whole_pack,
    prompt_members,
    seed_five_member_pack,
    seed_observe_pool,
    sweep_world,
    whole_pack_answer,
)
from shared.cli_invoke import AgentResult, AllAccountsCappedException
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.followup_items import FollowupItem, merge_items, task_items
from shared.task_statuses import TaskStatus

from fused_memory.config.reload import apply_reload
from fused_memory.middleware.curation_deferral import DeferReason
from fused_memory.middleware.curator_types import RewrittenTask
from fused_memory.middleware.followup_hold import held_by
from fused_memory.middleware.followup_packing import (
    PackExclusion,
    PackMember,
    member_text_fp,
    pack_key,
    pack_lock_keys,
)
from fused_memory.middleware.pack_ledger import (
    LedgeredProposal,
    PackLedger,
    PackMemberImage,
    PackOutcome,
    ProposalState,
    RunRecord,
    RunTally,
    SweepStop,
)
from fused_memory.middleware.task_curator import TaskCurator


@pytest_asyncio.fixture
async def world(tmp_path) -> AsyncIterator[SweepWorld]:
    async with sweep_world(tmp_path) as built:
        yield built


@pytest_asyncio.fixture
async def pool(world: SweepWorld) -> ObservePool:
    return await seed_observe_pool(world)


def _by_members(rows: Sequence[LedgeredProposal]) -> dict[tuple[int, ...], LedgeredProposal]:
    return {tuple(image.task_id for image in row.proposal.members): row for row in rows}


def _tally(run: RunRecord) -> RunTally:
    assert run.tally is not None, f'run {run.run_id} never finished'
    return run.tally


def _judged_packs(world: SweepWorld) -> list[tuple[int, ...]]:
    return list(_by_members(world.ledger.proposals(world.project_id)))


def _failing_on_call(call: int, failure: BaseException | AgentResult) -> Callable[..., AgentResult]:
    """An ``invoke`` answer judging every pack whole, except call *call*, which meets *failure*."""
    calls = itertools.count(1)

    def answer(**kwargs: Any) -> AgentResult:
        if next(calls) != call:
            return judge_whole_pack(**kwargs)
        if isinstance(failure, BaseException):
            raise failure
        return failure

    return answer


def _answering(verdict_for: Callable[[list[int]], dict[str, Any]]) -> Callable[..., AgentResult]:
    """An ``invoke`` answer giving each pack the verdict *verdict_for* states for its members."""
    def answer(**kwargs: Any) -> AgentResult:
        return agent_result(verdict_for(prompt_members(kwargs['prompt'])))

    return answer


def _group(member_ids: Sequence[int]) -> dict[str, Any]:
    return {
        'member_ids': list(member_ids),
        'title': f'Group of {list(member_ids)}',
        'description': f'One task for {list(member_ids)}',
        'details': f'Do {list(member_ids)} together',
        'justification': 'one concern',
    }


def _keyed(image: PackMemberImage) -> PackMember:
    """*image*'s task as ``pack_key`` reads a member: its id and text; every other field inert."""
    return PackMember(
        task_id=image.task_id, title='', kind='followup', parent=None, lock_keys=(), item_count=1,
        item_keys=(), band=None, pending_since=None, text_fp=image.text_fp,
        status=TaskStatus.PENDING, dependencies=frozenset(), held=True, is_holder=False,
        has_live_dependents=False, claimed=False, has_branch=False, has_plan=False,
        dedupe_skipped=False, rider_of=None, rider_declines=0, rider_last_decline_reason=None,
    )


def _survivor_first(survivor: int, members: Sequence[int]) -> list[int]:
    return [survivor, *sorted(task_id for task_id in members if task_id != survivor)]


def _member_ids(row: LedgeredProposal) -> tuple[int, ...]:
    return tuple(image.task_id for image in row.proposal.members)


async def _pending_since(world: SweepWorld, task_id: int) -> datetime:
    return datetime.fromisoformat((await world.row(task_id))['metadata']['pending_since'])


async def _oldest(world: SweepWorld, members: Sequence[int]) -> int:
    ages = {task_id: await _pending_since(world, task_id) for task_id in members}
    return min(members, key=lambda task_id: (ages[task_id], task_id))


async def _union_keys(world: SweepWorld, members: Sequence[int]) -> tuple[str, ...]:
    keys: set[str] = set()
    for task_id in members:
        files = (await world.row(task_id))['metadata']['files']
        keys.update(pack_lock_keys(files, lock_depth=LOCK_DEPTH))
    return tuple(sorted(keys))


async def _items(world: SweepWorld, task_id: int) -> tuple[FollowupItem, ...]:
    row = await world.row(task_id)
    return task_items(title=row['title'], files=row['metadata']['files'], metadata=row['metadata'])


async def _image(world: SweepWorld, task_id: int) -> PackMemberImage:
    row = await world.row(task_id)
    holder = row['metadata'][FOLLOWUP_HOLD_METADATA_KEY]['holder']
    return PackMemberImage(
        task_id=task_id,
        text_fp=member_text_fp(row['title'], row['description'] or '', row['details'] or ''),
        dependencies=tuple(sorted(int(d) for d in row['dependencies'] if int(d) != int(holder))),
        status=row['status'],
        claimed=False,
        held=True,
        item_keys=tuple(item.key for item in await _items(world, task_id)),
    )


class TestObserveTick:
    @pytest.mark.asyncio
    async def test_an_observe_tick_records_one_run_and_a_proposal_per_pack_and_writes_no_task(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        before = await world.row_hash()

        await world.build_sweep().tick()

        assert await world.row_hash() == before
        [run] = world.ledger.runs(world.project_id)
        assert run.mode == 'observe'
        assert run.tally is not None
        assert (
            run.tally.held, run.tally.candidates, run.tally.judged, run.tally.proposed,
            run.tally.rejected, run.tally.stopped_reason,
        ) == (pool.held, 3, 3, 3, 0, None)
        rows = _by_members(world.ledger.proposals(world.project_id))
        assert {members: row.proposal.generator for members, row in rows.items()} == {
            pool.pack_a: 'parent', pool.pack_b: 'parent', pool.recipe: 'recipe',
        }
        assert all(row.state is ProposalState.PROPOSED for row in rows.values())
        assert all(row.proposal.mode_at_proposal == 'observe' for row in rows.values())
        for members, row in rows.items():
            assert row.proposal.survivor_id == await _oldest(world, members)

    @pytest.mark.asyncio
    async def test_a_proposal_carries_the_rewrite_items_and_images_of_its_members(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        await world.build_sweep().tick()

        proposal = _by_members(world.ledger.proposals(world.project_id))[pool.pack_a].proposal
        survivor, other = pool.pack_a
        assert proposal.survivor_id == survivor
        assert proposal.rewrite == RewrittenTask(
            title=f'Pack of {list(pool.pack_a)}',
            description=f'One task for {list(pool.pack_a)}',
            details=f'Do {list(pool.pack_a)} as one change',
            files_to_modify=['pa/k1.py', 'pa/k2.py', 'pa/k3.py', 'pa/k4.py', 'pa/shared_a.py'],
            priority='low',
        )
        assert proposal.items == merge_items(await _items(world, survivor), await _items(world, other))
        assert proposal.members == (await _image(world, survivor), await _image(world, other))

    @pytest.mark.asyncio
    async def test_excluded_members_are_never_packed_and_are_counted_by_their_exclusion(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        await world.build_sweep().tick()

        packed = {
            image.task_id
            for row in world.ledger.proposals(world.project_id)
            for image in row.proposal.members
        }
        assert packed.isdisjoint(pool.excluded.values())
        [run] = world.ledger.runs(world.project_id)
        assert run.tally is not None
        assert run.tally.exclusions == {
            PackExclusion.CLAIMED: 1,
            PackExclusion.HAS_BRANCH: 1,
            PackExclusion.DEDUPE_SKIPPED: 1,
            PackExclusion.RIDER: 1,
        }

    @pytest.mark.asyncio
    async def test_mode_off_records_no_run_and_calls_no_judge(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.config.curator.pack_sweep.mode = 'off'

        await world.build_sweep().tick()

        assert world.ledger.runs(world.project_id) == []
        world.invoke.assert_not_awaited()


class TestNoRejudge:
    @pytest.mark.asyncio
    async def test_a_second_tick_over_an_unchanged_pool_judges_nothing(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        sweep = world.build_sweep()
        await sweep.tick()
        calls, proposals = world.invoke.await_count, world.ledger.proposals(world.project_id)

        await sweep.tick()

        _, second = world.ledger.runs(world.project_id)
        assert second.tally is not None
        assert (second.tally.judged, second.tally.candidates) == (0, 3)
        assert world.invoke.await_count == calls
        assert world.ledger.proposals(world.project_id) == proposals

    @pytest.mark.asyncio
    async def test_an_edited_text_is_judged_again_and_a_metadata_stamp_is_not(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        sweep = world.build_sweep()
        await sweep.tick()
        [first_a] = [
            row for row in world.ledger.proposals(world.project_id)
            if row.proposal.survivor_id == pool.pack_a[0]
        ]
        await world.backend.update_task(
            str(pool.pack_a[1]), world.root, description='second a, reworded',
        )
        await world.backend.update_task(
            str(pool.pack_b[0]), world.root, metadata=json.dumps({'x_note': 'stamped'}),
        )
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls + 1
        assert _tally(world.ledger.runs(world.project_id)[-1]).candidates == 3
        assert held_by(await world.row(pool.pack_b[0])) is not None
        rows = world.ledger.proposals(world.project_id)
        [rejudged] = rows[3:]
        assert tuple(image.task_id for image in rejudged.proposal.members) == pool.pack_a
        assert rejudged.proposal.pack_key != first_a.proposal.pack_key
        assert world.ledger.known_pack_keys(world.project_id)[first_a.proposal.pack_key] is (
            ProposalState.PROPOSED
        )


def _metadata_only_edit(pool: ObservePool, edited: str) -> tuple[tuple[int, int], int, dict[str, Any]]:
    """The pack, the member and the metadata of one edit that leaves every member's text alone."""
    if edited == 'files':
        return pool.pack_b, pool.pack_b[1], {'files': ['pb/shared_b.py', 'pb/other.py', 'pb/third.py']}
    files = ('pa/shared_a.py', 'pa/k3.py', 'pa/k4.py')
    return pool.pack_a, pool.pack_a[1], {'followup_items': [
        item_record('a2-item', parent=501, files=files),
        item_record('a2-extra', parent=501, files=files[1:2]),
    ]}


class TestReimage:
    @pytest.mark.asyncio
    async def test_a_stale_proposal_over_unchanged_members_is_reimaged_unjudged(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        sweep = world.build_sweep()
        await sweep.tick()
        stale = _by_members(world.ledger.proposals(world.project_id))[pool.pack_b]
        world.ledger.record_outcome(PackOutcome(
            proposal_id=stale.proposal_id, state=ProposalState.STALE, at=world.sweep_now,
        ))
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls
        assert _by_members(world.ledger.proposals(world.project_id))[pool.pack_b].state is (
            ProposalState.PROPOSED
        )
        last_run = world.ledger.runs(world.project_id)[-1]
        assert last_run.tally is not None
        assert (last_run.tally.reimaged, last_run.tally.judged) == (1, 0)

    @pytest.mark.asyncio
    async def test_a_stale_proposal_whose_member_text_changed_stays_stale_and_is_judged_anew(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        sweep = world.build_sweep()
        await sweep.tick()
        stale = _by_members(world.ledger.proposals(world.project_id))[pool.pack_b]
        world.ledger.record_outcome(PackOutcome(
            proposal_id=stale.proposal_id, state=ProposalState.STALE, at=world.sweep_now,
        ))
        await world.backend.update_task(str(pool.pack_b[1]), world.root, details='now with details')
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls + 1
        rows = {row.proposal_id: row for row in world.ledger.proposals(world.project_id)}
        assert rows[stale.proposal_id].state is ProposalState.STALE
        rejudged = rows[max(rows)]
        assert tuple(image.task_id for image in rejudged.proposal.members) == pool.pack_b
        assert rejudged.proposal.pack_key != stale.proposal.pack_key
        last_run = world.ledger.runs(world.project_id)[-1]
        assert last_run.tally is not None
        assert (last_run.tally.reimaged, last_run.tally.judged) == (0, 1)

    @pytest.mark.parametrize('edited', ['files', 'followup_items'])
    @pytest.mark.asyncio
    async def test_a_stale_proposal_whose_member_metadata_changed_is_judged_anew_with_it(
        self, world: SweepWorld, pool: ObservePool, edited: str,
    ) -> None:
        pack, member, metadata = _metadata_only_edit(pool, edited)
        sweep = world.build_sweep()
        await sweep.tick()
        stale = _by_members(world.ledger.proposals(world.project_id))[pack]
        world.ledger.record_outcome(PackOutcome(
            proposal_id=stale.proposal_id, state=ProposalState.STALE, at=world.sweep_now,
        ))
        await world.backend.update_task(str(member), world.root, metadata=json.dumps(metadata))
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls + 1
        rows = {row.proposal_id: row for row in world.ledger.proposals(world.project_id)}
        assert rows[stale.proposal_id].state is ProposalState.STALE
        rejudged = rows[max(rows)]
        assert (_member_ids(rejudged), rejudged.state) == (pack, ProposalState.PROPOSED)
        assert rejudged.proposal.pack_key == stale.proposal.pack_key
        survivor, other = _survivor_first(rejudged.proposal.survivor_id, pack)
        assert rejudged.proposal.members == (await _image(world, pack[0]), await _image(world, pack[1]))
        assert rejudged.proposal.union_keys == await _union_keys(world, pack)
        assert rejudged.proposal.items == merge_items(
            await _items(world, survivor), await _items(world, other),
        )
        assert (rejudged.proposal.union_keys, rejudged.proposal.items) != (
            stale.proposal.union_keys, stale.proposal.items,
        )
        assert _tally(world.ledger.runs(world.project_id)[-1]).reimaged == 0


class TestJudgeStops:
    @pytest.mark.asyncio
    async def test_a_capped_pool_ends_the_tick_and_a_later_tick_judges_the_rest(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.invoke.side_effect = _failing_on_call(
            2, AllAccountsCappedException(retries=3, elapsed_secs=120.0, label='curator-pack'),
        )
        sweep = world.build_sweep()

        await sweep.tick()

        [run] = world.ledger.runs(world.project_id)
        assert (_tally(run).judged, _tally(run).stopped_reason) == (1, DeferReason.ALL_ACCOUNTS_CAPPED)
        assert world.invoke.await_count == 2
        assert _judged_packs(world) == [pool.pack_a]

        world.invoke.side_effect = judge_whole_pack
        await sweep.tick()

        assert world.invoke.await_count == 4
        assert set(_judged_packs(world)) == {pool.pack_a, pool.pack_b, pool.recipe}

    @pytest.mark.asyncio
    async def test_a_failed_llm_call_ends_the_tick_and_records_no_reject(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.invoke.side_effect = _failing_on_call(1, AgentResult(
            success=False, output='the judge fell over', subtype='', turns=1, cost_usd=0.01,
        ))

        await world.build_sweep().tick()

        [run] = world.ledger.runs(world.project_id)
        assert (_tally(run).judged, _tally(run).rejected) == (0, 0)
        assert _tally(run).stopped_reason == DeferReason.LLM_FAILED
        assert world.invoke.await_count == 1
        assert world.ledger.proposals(world.project_id) == []

    @pytest.mark.asyncio
    async def test_the_judge_call_cap_stops_the_tick_and_the_next_tick_judges_the_next_pack(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.config.curator.pack_sweep.max_judge_calls_per_run = 1
        sweep = world.build_sweep()

        await sweep.tick()

        [run] = world.ledger.runs(world.project_id)
        assert (_tally(run).candidates, _tally(run).judged) == (3, 1)
        assert _tally(run).stopped_reason == SweepStop.JUDGE_CALL_CAP
        assert world.invoke.await_count == 1
        assert _judged_packs(world) == [pool.pack_a]

        await sweep.tick()

        assert world.invoke.await_count == 2
        assert _judged_packs(world) == [pool.pack_a, pool.pack_b]

    @pytest.mark.defect('review:8452:7588b29b41e7')
    @pytest.mark.asyncio
    async def test_a_cancellation_during_a_judge_call_leaves_the_run_unfinished(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.invoke.side_effect = _failing_on_call(2, asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await world.build_sweep().tick()

        [run] = world.ledger.runs(world.project_id)
        assert run.tally is None
        assert _judged_packs(world) == [pool.pack_a]
        assert world.invoke.await_count == 2


class TestSkips:
    @pytest.mark.asyncio
    async def test_a_project_with_a_pending_curator_ticket_is_skipped_on_a_finished_run(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        store = StoreDouble(world.backend)

        async def pending_here() -> Collection[str]:
            return {world.project_id}

        await world.build_sweep(tasks=store, projects_with_pending_tickets=pending_here).tick()

        [run] = world.ledger.runs(world.project_id)
        assert _tally(run).stopped_reason == SweepStop.CURATOR_TICKETS_PENDING
        assert store.reads == []
        world.invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_open_zero_output_breaker_skips_the_project(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.config.curator.zero_output_breaker_threshold = 1
        invoke = AsyncMock(return_value=zot_agent_result())
        curator = build_curator(world.config, world.tmp_path / 'zot', invoke)
        [opener] = await curator.curate_prepared([prepared('Breaker opener')], world.project_id, world.root)
        assert opener.degraded_by_zot

        async def zot_curator() -> TaskCurator | None:
            return curator

        await world.build_sweep(curator=zot_curator).tick()

        [run] = world.ledger.runs(world.project_id)
        assert _tally(run).stopped_reason == DeferReason.ZERO_OUTPUT_BREAKER_OPEN
        invoke.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_curator_skips_the_project(self, world: SweepWorld, pool: ObservePool) -> None:
        async def no_curator() -> TaskCurator | None:
            return None

        await world.build_sweep(curator=no_curator).tick()

        [run] = world.ledger.runs(world.project_id)
        assert _tally(run).stopped_reason == SweepStop.CURATOR_UNAVAILABLE
        world.invoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failed_store_read_is_recorded_and_the_next_project_is_still_swept(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        broken_root = world.tmp_path / 'broken'
        broken_root.mkdir()
        store = StoreDouble(world.backend, failing_roots=frozenset({str(broken_root)}))

        await world.build_sweep(
            tasks=store,
            known_projects={'broken': str(broken_root), world.project_id: world.root},
        ).tick()

        [broken] = world.ledger.runs('broken')
        assert _tally(broken).stopped_reason == SweepStop.STEP_FAILED
        [swept] = world.ledger.runs(world.project_id)
        assert (_tally(swept).judged, _tally(swept).stopped_reason) == (3, None)
        assert world.invoke.await_count == 3

    @pytest.mark.asyncio
    async def test_a_phantom_root_is_skipped_with_a_warning_and_no_run(
        self, world: SweepWorld, pool: ObservePool, caplog: pytest.LogCaptureFixture,
    ) -> None:
        ghost_root = str(world.tmp_path / 'never-created')
        store = StoreDouble(world.backend)

        with caplog.at_level(logging.WARNING, logger='fused_memory.middleware.pack_sweep'):
            await world.build_sweep(
                tasks=store,
                known_projects={'ghost': ghost_root, world.project_id: world.root},
            ).tick()

        assert any(
            record.levelno == logging.WARNING and ghost_root in record.getMessage()
            for record in caplog.records
        )
        assert world.ledger.runs('ghost') == []
        assert ghost_root not in store.reads
        [swept] = world.ledger.runs(world.project_id)
        assert _tally(swept).judged == 3
        assert world.invoke.await_count == 3


@pytest_asyncio.fixture
async def five(world: SweepWorld) -> tuple[int, int, int, int, int]:
    return await seed_five_member_pack(world)


class TestVerdictRecording:
    @pytest.mark.asyncio
    async def test_a_split_records_its_parent_and_one_proposed_row_per_group(
        self, world: SweepWorld, five: tuple[int, int, int, int, int],
    ) -> None:
        a, b, c, d, e = five
        world.invoke.side_effect = _answering(lambda _members: {
            'verdict': 'split', 'groups': [_group((a, b)), _group((c, d))], 'justification': 'two',
        })
        sweep = world.build_sweep()

        await sweep.tick()

        parent, *groups = world.ledger.proposals(world.project_id)
        assert _member_ids(parent) == five
        assert (parent.state, parent.proposal.rewrite, parent.proposal.items) == (
            ProposalState.SPLIT, None, (),
        )
        assert [_member_ids(row) for row in groups] == [(a, b), (c, d)]
        assert all(row.split_from == parent.proposal_id for row in groups)
        assert all(row.state is ProposalState.PROPOSED for row in groups)
        for row in groups:
            members = _member_ids(row)
            survivor = await _oldest(world, members)
            images = tuple([await _image(world, task_id) for task_id in members])
            assert row.proposal.survivor_id == survivor
            assert row.proposal.members == images
            assert row.proposal.union_keys == await _union_keys(world, members)
            assert row.proposal.items == merge_items(
                *[await _items(world, task_id) for task_id in _survivor_first(survivor, members)],
            )
            assert row.proposal.pack_key == pack_key([_keyed(image) for image in images])
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls
        assert len(world.ledger.proposals(world.project_id)) == 3

    @pytest.mark.asyncio
    async def test_a_group_naming_a_non_member_is_recorded_as_a_degraded_reject(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        stray = {'verdict': 'pack', 'groups': [_group((pool.pack_a[0], 9999))], 'justification': 'x'}
        world.invoke.side_effect = _answering(
            lambda members: stray if tuple(members) == pool.pack_a else whole_pack_answer(members),
        )
        sweep = world.build_sweep()

        await sweep.tick()

        rejected = _by_members(world.ledger.proposals(world.project_id))[pool.pack_a]
        assert (rejected.state, rejected.proposal.verdict, rejected.proposal.degraded) == (
            ProposalState.REJECTED, 'reject', 'unknown-member',
        )
        assert json.loads(rejected.proposal.raw_output) == stray
        calls = world.invoke.await_count

        await sweep.tick()

        assert world.invoke.await_count == calls

    @pytest.mark.asyncio
    async def test_a_plain_reject_records_a_rejected_row_without_a_rewrite(
        self, world: SweepWorld, pool: ObservePool,
    ) -> None:
        world.invoke.side_effect = _answering(
            lambda members: {'verdict': 'reject', 'groups': [], 'justification': 'unrelated'}
            if tuple(members) == pool.pack_b else whole_pack_answer(members),
        )

        await world.build_sweep().tick()

        rows = world.ledger.proposals(world.project_id)
        rejected = _by_members(rows)[pool.pack_b]
        assert (rejected.state, rejected.proposal.rewrite, rejected.proposal.degraded) == (
            ProposalState.REJECTED, None, None,
        )
        assert all(row.split_from is None for row in rows)
        [run] = world.ledger.runs(world.project_id)
        assert (_tally(run).judged, _tally(run).proposed, _tally(run).rejected) == (3, 2, 1)

    @pytest.mark.asyncio
    async def test_a_members_last_rider_decline_reason_is_a_hint_on_its_proposal(
        self, world: SweepWorld, five: tuple[int, int, int, int, int],
    ) -> None:
        await world.build_sweep().tick()

        [row] = world.ledger.proposals(world.project_id)
        assert row.proposal.rider_decline_hints == ((five[0], FIVE_PACK_DECLINE),)


DAY = 86400.0


@dataclass
class LoopTime:
    """The loop's clock and sleep: each sleep records its delay and advances the clock by it.

    Sleep number ``cancel_after + 1`` raises ``CancelledError`` instead, after recording its delay;
    ``on_sleep`` runs at every sleep that does not, given the sleep's 1-based number.
    """

    now: datetime
    cancel_after: int
    on_sleep: Callable[[int], None] = lambda _number: None
    delays: list[float] = field(default_factory=list)

    def clock(self) -> datetime:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.delays.append(delay)
        if len(self.delays) > self.cancel_after:
            raise asyncio.CancelledError
        self.on_sleep(len(self.delays))
        self.now += timedelta(seconds=delay)


class _UnreadableOnce(Mapping[str, str]):
    """A known-project map whose first walk raises, as a registry read that failed once would."""

    def __init__(self, projects: Mapping[str, str]) -> None:
        self._projects = dict(projects)
        self._walks = 0

    def __getitem__(self, project_id: str) -> str:
        return self._projects[project_id]

    def __len__(self) -> int:
        return len(self._projects)

    def __iter__(self) -> Iterator[str]:
        self._walks += 1
        if self._walks == 1:
            raise RuntimeError('the project registry is unreadable')
        return iter(self._projects)


class _LockedLedger(PackLedger):
    """A ledger whose last-run read always meets a locked database."""

    def last_run_started_at(self) -> datetime | None:
        raise sqlite3.OperationalError('database is locked')


async def _run_until_cancelled(world: SweepWorld, time: LoopTime, **build: Any) -> None:
    with pytest.raises(asyncio.CancelledError):
        await world.build_sweep(clock=time.clock, sleep=time.sleep, **build).run_loop()


class TestRunLoop:
    @pytest.mark.asyncio
    async def test_the_interval_is_read_before_every_sleep(self, world: SweepWorld) -> None:
        world.config.curator.pack_sweep.mode = 'off'

        def shorten(number: int) -> None:
            if number == 2:
                world.config.curator.pack_sweep.interval_seconds = 3600.0

        time = LoopTime(now=world.sweep_now, cancel_after=2, on_sleep=shorten)

        await _run_until_cancelled(world, time)

        assert time.delays == [0.0, DAY, 3600.0]

    @pytest.mark.asyncio
    async def test_with_no_run_in_the_ledger_the_first_tick_is_due_now(self, world: SweepWorld) -> None:
        time = LoopTime(now=world.sweep_now, cancel_after=0)

        await _run_until_cancelled(world, time)

        assert time.delays == [0.0]

    @pytest.mark.asyncio
    async def test_a_restart_keeps_the_daily_clock_of_the_last_run(self, world: SweepWorld) -> None:
        world.ledger.start_run(
            world.project_id, 'observe', started_at=world.sweep_now - timedelta(hours=1),
        )
        time = LoopTime(now=world.sweep_now, cancel_after=0)

        await _run_until_cancelled(world, time)

        assert time.delays == [DAY - 3600.0]

    @pytest.mark.asyncio
    async def test_mode_off_waits_the_interval_between_ticks_though_it_records_no_run(
        self, world: SweepWorld,
    ) -> None:
        world.config.curator.pack_sweep.mode = 'off'
        time = LoopTime(now=world.sweep_now, cancel_after=3)

        await _run_until_cancelled(world, time)

        assert time.delays == [0.0, DAY, DAY, DAY]
        assert world.ledger.runs(world.project_id) == []

    @pytest.mark.asyncio
    async def test_a_tick_that_raises_is_logged_and_the_loop_goes_on(
        self, world: SweepWorld, caplog: pytest.LogCaptureFixture,
    ) -> None:
        time = LoopTime(now=world.sweep_now, cancel_after=2)

        with caplog.at_level(logging.ERROR, logger='fused_memory.middleware.pack_sweep'):
            await _run_until_cancelled(
                world, time, known_projects=_UnreadableOnce({world.project_id: world.root}),
            )

        assert any(record.exc_info is not None for record in caplog.records)
        assert len(time.delays) == 3
        [run] = world.ledger.runs(world.project_id)
        assert run.started_at == world.sweep_now + timedelta(seconds=DAY)

    @pytest.mark.defect('review:8452:7588b29b41e7')
    @pytest.mark.asyncio
    async def test_a_cancellation_inside_a_tick_ends_the_loop(self, world: SweepWorld) -> None:
        async def cancelled() -> Collection[str]:
            raise asyncio.CancelledError

        time = LoopTime(now=world.sweep_now, cancel_after=5)

        await _run_until_cancelled(world, time, projects_with_pending_tickets=cancelled)

        assert time.delays == [0.0]
        [run] = world.ledger.runs(world.project_id)
        assert run.tally is None

    @pytest.mark.asyncio
    async def test_a_reload_changes_the_next_tick_s_mode_and_the_next_sleep(
        self, world: SweepWorld,
    ) -> None:
        fresh = world.config.model_copy(deep=True)
        fresh.curator.pack_sweep.mode = 'enforce'
        fresh.curator.pack_sweep.interval_seconds = 3600.0
        reports: list[dict[str, Any]] = []

        def reload(number: int) -> None:
            if number == 2:
                reports.append(apply_reload(world.config, fresh))

        time = LoopTime(now=world.sweep_now, cancel_after=2, on_sleep=reload)

        await _run_until_cancelled(world, time)

        [report] = reports
        assert set(report['applied']) == {
            'curator.pack_sweep.mode', 'curator.pack_sweep.interval_seconds',
        }
        assert [run.mode for run in world.ledger.runs(world.project_id)] == ['observe', 'enforce']
        assert time.delays == [0.0, DAY, 3600.0]

    @pytest.mark.asyncio
    async def test_an_unreadable_last_run_times_the_loop_from_its_own_ticks(
        self, world: SweepWorld, caplog: pytest.LogCaptureFixture,
    ) -> None:
        world.config.curator.pack_sweep.mode = 'off'
        time = LoopTime(now=world.sweep_now, cancel_after=2)

        with caplog.at_level(logging.ERROR, logger='fused_memory.middleware.pack_sweep'):
            await _run_until_cancelled(
                world, time, ledger=_LockedLedger(world.tmp_path / 'locked' / 'pack_sweep.db'),
            )

        assert time.delays == [0.0, DAY, DAY]
        assert any('last run' in record.getMessage() for record in caplog.records)
