"""The docs merge lane: a docs-only request is picked after high and before normal (task 10996).

The queue, not the submitter, places a request in the docs lane. These tests drive the
public doors: the lane vocabulary, the metadata normaliser, the intake chokepoint, the
terminal record, and a running lane's snapshot, heartbeat and halts.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import typing
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from _landing_git_scenarios import LandingRepo
from _merge_lane_fakes import FakeClock, FakeVerifier, lane_scene_config
from _poll_responsive import poll_responsive
from _recording_event_store import _RecordingEventStore

from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.event_store import EventType
from orchestrator.git_ops import GitOps
from orchestrator.merge_lane import ClockPort, MergeLane, MergeOutcome, intake, types, worker
from orchestrator.merge_lane.types import MergeRequest, QueuedBranch, TerminalOutcomeRetention
from orchestrator.narrow_gate_config import NarrowMergeGateConfig

pytestmark = pytest.mark.medium

DOCS_PATHS = ['*.md', 'docs/**']
_GIT = GitConfig(main_branch='main', branch_prefix='task/', worktree_dir='.worktrees')
_PY = 'pkg/mod.py'


class TestLaneVocabulary:
    def test_merge_lanes_are_in_pick_order_with_docs_between_high_and_normal(self):
        assert intake.MERGE_LANES == ('high', 'docs', 'normal')

    def test_submitter_lanes_are_the_lanes_a_caller_may_name(self):
        assert intake.SUBMITTER_LANES == ('high', 'normal')
        assert all(lane in intake.MERGE_LANES for lane in intake.SUBMITTER_LANES)

    def test_the_lane_type_and_the_runtime_tuple_are_one_vocabulary(self):
        assert set(typing.get_args(types.MergeLaneName)) == set(intake.MERGE_LANES)

    def test_normalize_lane_keeps_docs_and_maps_unknown_to_normal(self):
        assert intake.normalize_lane('docs') == 'docs'
        assert intake.normalize_lane('bogus') == 'normal'


class TestMetadataCannotNameTheDocsLane:
    def test_metadata_docs_is_refused_with_a_warning_and_reads_as_normal(self, caplog):
        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            lane = worker.lane_for_task_metadata({'merge_lane': 'docs'})
        assert lane == 'normal'
        assert any(
            record.levelno == logging.WARNING and 'queue assigns' in record.getMessage()
            for record in caplog.records
        )

    def test_metadata_high_is_still_honoured_without_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            lane = worker.lane_for_task_metadata({'merge_lane': 'high'})
        assert lane == 'high'
        assert not caplog.records


@pytest.fixture
def repo(tmp_path: Path) -> LandingRepo:
    root = tmp_path / 'repo'
    root.mkdir()
    repo = LandingRepo.init(root)
    repo.commit('base', {'README.md': 'hello\n', 'docs/a.md': 'a\n', _PY: '"""Module."""\nx = 1\n'})
    return repo


def _branch(repo: LandingRepo, task_id: str, files: dict[str, str]) -> str:
    repo.git('checkout', '-q', '-B', f'task/{task_id}', 'main')
    tip = repo.commit(f'task {task_id}', files)
    repo.git('checkout', '-q', 'main')
    return tip


def _config(repo: LandingRepo, *, enabled: bool = True) -> OrchestratorConfig:
    return lane_scene_config(
        repo.root, _GIT, narrow_merge_gate=NarrowMergeGateConfig(enabled=enabled, docs_paths=DOCS_PATHS),
    )


def _request(
    config: OrchestratorConfig, task_id: str, *, lane: types.MergeLaneName = 'normal', tip: str | None = None,
) -> MergeRequest:
    return MergeRequest(
        task_id=task_id, branch=QueuedBranch.parse(task_id, 'task/'), worktree=config.project_root,
        pre_rebased=False, task_files=None, module_configs=[], config=config,
        result=asyncio.get_running_loop().create_future(), lane=lane, snapshot_tip=tip,
    )


def _data_of(store: _RecordingEventStore, kind: EventType) -> list[dict]:
    return [record['data'] for name, record in store.events if name == str(kind)]


async def _enqueue(req: MergeRequest, events: _RecordingEventStore) -> tuple[MergeRequest, dict]:
    queue: asyncio.Queue = asyncio.Queue()
    await intake.enqueue_merge_request(queue, req, events)
    queued = queue.get_nowait()
    (row,) = [data for data in _data_of(events, EventType.merge_queued) if data['request_id'] == req.request_id]
    return queued, row


@pytest.mark.asyncio
class TestTheQueueAssignsTheDocsLaneAtIntake:

    async def test_a_docs_only_normal_request_is_placed_in_the_docs_lane(
        self, repo: LandingRepo,
    ) -> None:
        tip = _branch(repo, '1', {'docs/a.md': 'reworded\n'})

        queued, row = await _enqueue(_request(_config(repo), '1', tip=tip), _RecordingEventStore())

        assert queued.lane == 'docs'
        assert queued.lane_assignment is not None
        assert queued.lane_assignment.docs_only is True
        assert queued.lane_assignment.submitted == 'normal'
        assert (row['lane'], row['lane_assigned_by'], row['submitted_lane']) == ('docs', 'queue', 'normal')

    async def test_a_docs_only_high_request_stays_high(self, repo: LandingRepo) -> None:
        _branch(repo, '2', {'README.md': 'reworded\n'})

        queued, row = await _enqueue(_request(_config(repo), '2', lane='high'), _RecordingEventStore())

        assert queued.lane == 'high'
        assert (row['lane'], row['lane_assigned_by'], row['submitted_lane']) == ('high', 'submitter', 'high')

    async def test_a_comments_only_py_request_stays_normal(self, repo: LandingRepo) -> None:
        _branch(repo, '3', {_PY: '"""Module."""\nx = 1  # why\n'})

        queued, row = await _enqueue(_request(_config(repo), '3'), _RecordingEventStore())

        assert queued.lane == 'normal'
        assert queued.lane_assignment is not None
        assert queued.lane_assignment.docs_only is False
        assert row['lane_assigned_by'] == 'submitter'

    async def test_a_code_request_stays_normal(self, repo: LandingRepo) -> None:
        _branch(repo, '4', {_PY: '"""Module."""\nx = 2\n'})

        queued, _row = await _enqueue(_request(_config(repo), '4'), _RecordingEventStore())

        assert queued.lane == 'normal'

    async def test_with_the_gate_off_no_git_is_read_and_the_lane_is_unchanged(
        self, repo: LandingRepo, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _branch(repo, '5', {'docs/a.md': 'reworded\n'})

        async def no_git(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('the docs lane read git while narrow_merge_gate is off')

        monkeypatch.setattr('orchestrator.narrow_gate_delta.run_git', no_git)
        config = _config(repo, enabled=False)
        events = _RecordingEventStore()

        queued, row = await _enqueue(_request(config, '5'), events)
        restored, _ = await _enqueue(_request(config, '5', lane='docs'), events)

        assert (queued.lane, queued.lane_assignment) == ('normal', None)
        assert (row['lane_assigned_by'], row['submitted_lane']) == ('submitter', 'normal')
        assert restored.lane == 'normal'

    async def test_an_unresolvable_branch_stays_in_its_submitted_lane(
        self, repo: LandingRepo,
    ) -> None:
        queued, row = await _enqueue(_request(_config(repo), 'absent'), _RecordingEventStore())

        assert queued.lane == 'normal'
        assert row['lane'] == 'normal'

    async def test_a_resubmission_on_a_tip_that_adds_code_is_placed_normal(
        self, repo: LandingRepo,
    ) -> None:
        config = _config(repo)
        events = _RecordingEventStore()
        docs_tip = _branch(repo, '7', {'docs/a.md': 'reworded\n'})
        first, _ = await _enqueue(_request(config, '7', tip=docs_tip), events)
        repo.git('checkout', '-q', 'task/7')
        code_tip = repo.commit('add code', {'pkg/new.py': 'y = 1\n'})
        repo.git('checkout', '-q', 'main')

        again, _ = await _enqueue(_request(config, '7', tip=code_tip), events)

        assert first.lane == 'docs'
        assert again.lane == 'normal'


async def _finalized(
    req: MergeRequest, events: _RecordingEventStore, retention: TerminalOutcomeRetention,
) -> dict:
    """*req* enqueued, then resolved done: its merge_finalized row."""
    await intake.enqueue_merge_request(asyncio.Queue(), req, events, retention=retention)
    req.result.set_result(MergeOutcome('done', merge_sha='a' * 40))
    await asyncio.sleep(0)
    (row,) = [data for data in _data_of(events, EventType.merge_finalized) if data['request_id'] == req.request_id]
    return row


@pytest.mark.asyncio
class TestTheTerminalRecordCarriesTheLane:

    async def test_a_docs_lane_request_finalizes_with_lane_docs(self, repo: LandingRepo) -> None:
        tip = _branch(repo, '1', {'docs/a.md': 'reworded\n'})
        req = _request(_config(repo), '1', tip=tip)
        retention = TerminalOutcomeRetention()

        row = await _finalized(req, _RecordingEventStore(), retention)

        assert row['lane'] == 'docs'
        record = retention.get(req.request_id)
        assert record is not None and record.lane == 'docs'

    async def test_a_normal_request_finalizes_with_lane_normal(self, repo: LandingRepo) -> None:
        tip = _branch(repo, '4', {_PY: '"""Module."""\nx = 2\n'})
        req = _request(_config(repo), '4', tip=tip)
        retention = TerminalOutcomeRetention()

        row = await _finalized(req, _RecordingEventStore(), retention)

        assert row['lane'] == 'normal'
        record = retention.get(req.request_id)
        assert record is not None and record.lane == 'normal'


_SETTLE_SECS = 30.0


@contextlib.asynccontextmanager
async def _running_lane(
    repo: LandingRepo, events: _RecordingEventStore, *, clock: ClockPort = worker.PRODUCTION_CLOCK,
) -> AsyncIterator[tuple[MergeLane, asyncio.Queue]]:
    queue: asyncio.Queue = asyncio.Queue()
    lane = MergeLane(GitOps(_GIT, repo.root), queue, verifier=FakeVerifier(), event_store=events, clock=clock)
    running = asyncio.ensure_future(lane.run())
    try:
        yield lane, queue
    finally:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(lane.stop(), timeout=_SETTLE_SECS)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


def _buffered(lane: MergeLane, *reqs: MergeRequest) -> bool:
    return {req.request_id for req in reqs} <= set(lane.unfrozen_suffix())


@pytest.mark.asyncio
class TestARunningLaneShowsAndHaltsTheDocsLane:

    async def test_a_buffered_docs_request_is_listed_between_high_and_normal(
        self, repo: LandingRepo,
    ) -> None:
        config = _config(repo)
        normal_tip = _branch(repo, 'n', {_PY: '"""Module."""\nx = 2\n'})
        docs_tip = _branch(repo, 'd', {'docs/a.md': 'reworded\n'})
        high_tip = _branch(repo, 'h', {'README.md': 'reworded\n'})
        events = _RecordingEventStore()
        async with _running_lane(repo, events) as (lane, queue):
            lane.halt_admission('hold every request in its lane buffer')
            reqs = [
                _request(config, 'n', tip=normal_tip),
                _request(config, 'd', tip=docs_tip),
                _request(config, 'h', lane='high', tip=high_tip),
            ]
            for req in reqs:
                await intake.enqueue_merge_request(queue, req, events)
            await poll_responsive(lambda: _buffered(lane, *reqs), timeout=_SETTLE_SECS, label='all three requests to be buffered')

            mine = {req.request_id for req in reqs}
            listed = [(e['task_id'], e['lane']) for e in lane.snapshot()['entries'] if e['request_id'] in mine]

        assert listed == [('h', 'high'), ('d', 'docs'), ('n', 'normal')]

    async def test_the_heartbeat_names_the_head_of_lines_lane(self, repo: LandingRepo) -> None:
        tip = _branch(repo, 'd', {'docs/a.md': 'reworded\n'})
        events = _RecordingEventStore()
        async with _running_lane(repo, events, clock=FakeClock()) as (lane, queue):
            lane.halt_admission('hold the request in its lane buffer')
            req = _request(_config(repo), 'd', tip=tip)
            await intake.enqueue_merge_request(queue, req, events)
            beats = await poll_responsive(
                lambda: _data_of(events, EventType.merge_heartbeat), timeout=_SETTLE_SECS,
                label='the running lane to emit a heartbeat',
            )

        assert beats[0]['head_of_line']['lane'] == 'docs'

    async def test_the_operator_halt_holds_a_docs_request_until_unhalt(
        self, repo: LandingRepo,
    ) -> None:
        config = _config(repo)
        tip = _branch(repo, 'd', {'docs/a.md': 'reworded\n'})
        probe_tip = _branch(repo, 'p', {'docs/b.md': 'added\n'})
        events = _RecordingEventStore()
        async with _running_lane(repo, events) as (lane, queue):
            lane.operator_halt('operator holds the queue')
            req = _request(config, 'd', tip=tip)
            await intake.enqueue_merge_request(queue, req, events)
            assert req.lane == 'docs'
            await poll_responsive(lambda: _buffered(lane, req), timeout=_SETTLE_SECS, label='the docs request to be buffered')
            # The merger buffers a later arrival only after the pick that
            # followed the docs request's buffering found nothing pickable.
            probe = _request(config, 'p', tip=probe_tip)
            await intake.enqueue_merge_request(queue, probe, events)
            await poll_responsive(
                lambda: _buffered(lane, req, probe), timeout=_SETTLE_SECS,
                label='a later arrival to be buffered behind the held docs request',
            )
            held = _data_of(events, EventType.merge_dequeued)

            lane.unhalt_all_lanes('operator releases the queue')
            await poll_responsive(
                lambda: bool(_data_of(events, EventType.merge_dequeued)), timeout=_SETTLE_SECS,
                label='the docs request to be picked',
            )

        assert held == []
        first = _data_of(events, EventType.merge_dequeued)[0]
        assert (first['branch'], first['lane']) == ('d', 'docs')
