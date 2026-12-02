"""The packing sweep's tick and loop: plans/followup-packing-sweep-prd.md §4.3 and §4.5.

Every scenario seeds a held pool in a real store, drives ``PackSweep.tick`` (or ``run_loop``) with
the judge stubbed at the LLM boundary, and reads the outcome back through the pack ledger.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from datetime import datetime

import pytest
import pytest_asyncio
from _pack_sweep_fixtures import ObservePool, SweepWorld, seed_observe_pool, sweep_world
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY
from shared.followup_items import FollowupItem, merge_items, task_items

from fused_memory.middleware.curator_types import RewrittenTask
from fused_memory.middleware.followup_packing import PackExclusion, member_text_fp
from fused_memory.middleware.pack_ledger import (
    LedgeredProposal,
    PackMemberImage,
    PackOutcome,
    ProposalState,
)


@pytest_asyncio.fixture
async def world(tmp_path) -> AsyncIterator[SweepWorld]:
    async with sweep_world(tmp_path) as built:
        yield built


@pytest_asyncio.fixture
async def pool(world: SweepWorld) -> ObservePool:
    return await seed_observe_pool(world)


def _by_members(rows: Sequence[LedgeredProposal]) -> dict[tuple[int, ...], LedgeredProposal]:
    return {tuple(image.task_id for image in row.proposal.members): row for row in rows}


async def _pending_since(world: SweepWorld, task_id: int) -> datetime:
    return datetime.fromisoformat((await world.row(task_id))['metadata']['pending_since'])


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
            ages = {task_id: await _pending_since(world, task_id) for task_id in members}
            assert row.proposal.survivor_id == min(members, key=lambda task_id: (ages[task_id], task_id))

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

        first, second = world.ledger.runs(world.project_id)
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
        rows = world.ledger.proposals(world.project_id)
        [rejudged] = rows[3:]
        assert tuple(image.task_id for image in rejudged.proposal.members) == pool.pack_a
        assert rejudged.proposal.pack_key != first_a.proposal.pack_key
        assert world.ledger.known_pack_keys(world.project_id)[first_a.proposal.pack_key] is (
            ProposalState.PROPOSED
        )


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
        [rejudged] = [row for row in rows.values() if row.proposal_id > max(rows) - 1]
        assert tuple(image.task_id for image in rejudged.proposal.members) == pool.pack_b
        assert rejudged.proposal.pack_key != stale.proposal.pack_key
        last_run = world.ledger.runs(world.project_id)[-1]
        assert last_run.tally is not None
        assert (last_run.tally.reimaged, last_run.tally.judged) == (0, 1)
