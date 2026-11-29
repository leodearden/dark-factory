"""Auto-consolidation end to end: the integration gate (tasks 5243 and 10608).

One test per row of two boundary-test sketches; the tables live in the PRDs
and are not restated here:

- ``plans/memory-auto-consolidation-prd.md`` §5: ``test_b<N>_...`` for B1-B3,
  B5-B7 and B9-B13. B4 and B8 asserted a filed curator gate, which the
  executor no longer files; A2, A3 and A16 replace them.
- ``plans/consolidation-adjudicator-prd.md`` §5: ``test_a<N>_...`` for A1-A21,
  the adjudicated executor.

The rows drive the REAL path rather than the executor alone. A
``MemoryConsolidator`` runs its full-cycle ``run()``; the stubbed Stage-1 LLM
turn calls the real ``propose_consolidation`` tool under the cycle's run id, so
the post-step reads what the tool wrote. The Mem0 corpus is the stateful fake
from ``tests/_auto_consolidation_fakes.py`` grafted onto the stage's memory
service, and the tool server is built over that same service, so the tool and
the executor share one config object. The recon ledger and the escalation
queue are real, on ``tmp_path``. The adjudicator is a scripted wiring
(``World.adjudicator``) whose identity the ledger fixture calibrates.

INV-10: every row that depends on the executor runs twice. Its ``reverted``
twin replaces the stage's ``run_auto_consolidation`` with a no-op and must fail
on an assertion (strict xfail), so a row that would pass without the executor
fails the suite. B6, B11 and B12 run once: their seams (the emit validator, the
provenance caller bar, the stage deny lists) never reach the executor.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from _adjudicator_doubles import (
    Answer,
    EvalAnswerKey,
    ScriptedResponses,
    connection_error,
    keep_all_reply,
    reply_json,
    sdk_timeout,
    verdict_reply,
)
from _auto_consolidation_fakes import (
    CATEGORY,
    PROJECT_ID,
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
from _fastmcp_tool_result import tool_result_dict
from _fused_memory_tool_surface import (
    FUSED_MEMORY_TOOL_PREFIX,
    REVIEWED_FUSED_MEMORY_STAGE_SAFE,
    fused_memory_names,
    registered_fused_memory_tools,
)
from _tool_surface_classification import assert_tool_surface_classified
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from mcp.server.fastmcp import FastMCP
from reconciliation.consolidator_fixtures import make_consolidator, make_scope

from fused_memory.config.schema import (
    ConsolidationAutoConfig,
    FusedMemoryConfig,
    ReconciliationConfig,
)
from fused_memory.llm.openai_responses import ResponsesReply
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.models.reconciliation import StageId, StageReport, Watermark
from fused_memory.reconciliation.consolidation_adjudicator import Decision
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    EVAL_SET_PATH,
    STALL_BACKOFF,
    TRANSPORT_ATTEMPTS,
    BoundName,
    CalibrationRecord,
    CalibrationState,
    case_exclusion,
    load_eval_set,
)
from fused_memory.reconciliation.consolidation_auto import AutoOutcome, build_auto_canonical
from fused_memory.reconciliation.consolidation_auto_adjudication import AdjudicatorWiring
from fused_memory.reconciliation.consolidation_auto_attempts import read_attempts
from fused_memory.reconciliation.consolidation_auto_executor import (
    BACKLOG_CATEGORY,
    REFUSED_CATEGORY,
    revert_auto_consolidation,
)
from fused_memory.reconciliation.consolidation_gate import GATE_METADATA_KEY
from fused_memory.reconciliation.consolidation_proposal import (
    PROPOSER_AGENT_ID,
    RECORD_KIND_CONSOLIDATION_PROPOSAL,
    AdjudicationRecord,
    ProposalOutcome,
    ProposalRef,
    adjudicator_calibration_key,
    members_key,
    outcome_from_record,
    refusal_streak,
)
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore
from fused_memory.reconciliation.stages import memory_consolidator as memory_consolidator_module
from fused_memory.reconciliation.stages.base import BaseStage
from fused_memory.reconciliation.stages.memory_consolidator import MemoryConsolidator
from fused_memory.reconciliation.stages.task_knowledge_sync import (
    IntegrityCheck,
    TaskKnowledgeSync,
)
from fused_memory.reconciliation.task_filter import filter_task_tree
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.write_journal import WriteJournal

if TYPE_CHECKING:
    from openai.types.responses import ResponseFormatTextConfigParam

TOPIC = 'e2e-topic-alpha'
RATIONALE = 'These records state the same rule in different words.'
#: The curator sitting, one of the reversal's two callers (PRD C4).
REVERT_AGENT = 'curator-auto-consolidation-revert'

#: The Mem0 methods the stateful fake serves in place of the stage's mock.
_MEM0_SURFACE = (
    'get_memory_by_id',
    'update_memory',
    'add_memory',
    'delete_memory',
    'count_memories_by_metadata',
    'get_memories_by_metadata',
    'add_system_record',
    'search',
)


# ---- harness ----------------------------------------------------------------


@dataclass(frozen=True)
class Emission:
    """One proposal the Stage-1 LLM turn emits through the tool."""

    topic: str
    member_ids: Sequence[str]
    claim: str = VALID_CLAIM
    category: str = CATEGORY


@dataclass(frozen=True)
class CycleResult:
    report: StageReport
    emissions: tuple[dict[str, Any], ...]


class Mem0Writes(NamedTuple):
    updates: int
    adds: int
    deletes: int
    pointer_records: int


@dataclass
class World:
    """One Stage-1 instance over the fake corpus, the real ledger and the real queue.

    ``fake`` is for seeding and inspection; the stage, the tool and a revert all
    reach the corpus through ``stage.memory``. ``tasks`` records every
    ``add_task`` the stage's task backend receives.
    """

    stage: MemoryConsolidator
    fake: FakeMemoryService
    ledger: ReconLedgerStore
    queue: EscalationQueue
    tasks: FakeTaskBackend
    server: FastMCP
    project_id: str
    project_root: str
    adjudicator: AdjudicatorWiring

    async def cycle(
        self,
        run_id: str,
        *,
        emit: Sequence[Emission] = (),
        active_tasks: Sequence[dict[str, Any]] = (),
        now: datetime | None = None,
    ) -> CycleResult:
        """One full Stage-1 cycle whose LLM turn emits *emit*, over *active_tasks*.

        The stage's executor binding, whichever it is (INV-10's no-op twin
        included), is called with this world's adjudicator and the clock *now*
        (None: the executor's own).
        """
        self.stage.filtered_task_tree = filter_task_tree({'tasks': list(active_tasks)})
        emissions: list[dict[str, Any]] = []

        async def llm_turn(*_args: Any, **_kwargs: Any) -> StageReport:
            for emission in emit:
                emissions.append(await self._propose(run_id, emission))
            now = datetime.now(UTC)
            return StageReport(
                stage=StageId.memory_consolidator, started_at=now, completed_at=now, stats={},
            )

        executor = functools.partial(
            memory_consolidator_module.run_auto_consolidation,
            adjudicator=self.adjudicator,
            now=now,
        )
        with (
            patch.object(BaseStage, 'run', new=llm_turn),
            patch.object(memory_consolidator_module, 'run_auto_consolidation', new=executor),
        ):
            report = await self.stage.run(
                events=[],
                watermark=Watermark(project_id=self.project_id),
                prior_reports=[],
                run_id=run_id,
            )
        return CycleResult(report=report, emissions=tuple(emissions))

    async def _propose(self, run_id: str, emission: Emission) -> dict[str, Any]:
        result = await self.server._tool_manager.call_tool(
            'propose_consolidation',
            {
                'project_id': self.project_id,
                'run_id': run_id,
                'topic': emission.topic,
                'member_ids': list(emission.member_ids),
                'category': emission.category,
                'claim': emission.claim,
                'rationale': RATIONALE,
                'agent_id': PROPOSER_AGENT_ID,
            },
        )
        return tool_result_dict(result)

    async def row(self, topic: str, run_id: str) -> ReconLedgerRecord:
        """The proposal row for (*topic*, *run_id*), which must exist."""
        row = await self.ledger.get_by_identity(
            project_id=self.project_id,
            record_kind=RECORD_KIND_CONSOLIDATION_PROPOSAL,
            task_id='',
            flag_type=topic,
            run_id=run_id,
        )
        assert row is not None, f'no proposal row for {topic!r} in {run_id!r}'
        return row

    def system_records(self, kind: str) -> list[dict[str, Any]]:
        return [r for r in self.fake.system_records if r['metadata'].get('record_kind') == kind]

    def pending(self, category: str | None = None) -> list[Escalation]:
        return [
            esc for esc in self.queue.get_pending() if category is None or esc.category == category
        ]

    def findings(self, finding: str) -> list[Escalation]:
        """The pending executor records whose summary names *finding*."""
        return [esc for esc in self.pending(REFUSED_CATEGORY) if finding in esc.summary]

    def requests(self) -> list[dict[str, Any]]:
        """Every request this world's adjudicator has answered, calibration runs included."""
        return requests_of(self.adjudicator)

    async def calibration(self) -> CalibrationRecord:
        """The calibration row of this world's adjudicator identity, which must exist."""
        row = await self.ledger.get_by_identity(
            **adjudicator_calibration_key(self.adjudicator.identity),
        )
        assert row is not None, f'no calibration row for {self.adjudicator.identity[:12]}'
        return CalibrationRecord.from_ledger_record(row)

    async def attempt_count(self, member_ids: Sequence[str]) -> int | None:
        """The live adjudication attempts of *member_ids* as the corpus holds them; None if none."""
        key = members_key(member_ids, {m: self.fake.records.get(m) for m in member_ids})
        attempts = await read_attempts(self.ledger, self.project_id, key, now=datetime.now(UTC))
        return None if attempts is None else attempts.count

    async def cycle_summary_stats(self, run_id: str) -> dict[str, Any]:
        """The stats Stage 1's cycle-summary ledger row recorded for *run_id*."""
        rows = await self.ledger.list_by_kind(self.project_id, 'cycle_summary', 'active')
        row = _only([r for r in rows if r.run_id == run_id], 'cycle summary row')
        return json.loads(row.payload_json)['stats']

    def mem0_writes(self) -> Mem0Writes:
        """Update, add and delete awaits on the corpus, and the executor's pointer records.

        Other system records are left out: every full cycle's cycle-summary
        mirror writes one, so a cycle that wrote nothing still adds it.
        """
        return Mem0Writes(
            updates=self.fake.update_memory.await_count,
            adds=self.fake.add_memory.await_count,
            deletes=self.fake.delete_memory.await_count,
            pointer_records=len(self.system_records('auto_consolidation')),
        )

    def corpus_snapshot(self) -> dict[str, dict[str, Any]]:
        """Every record except the stage's own cycle-summary mirrors, deep-copied."""
        return {
            memory_id: copy.deepcopy(record)
            for memory_id, record in self.fake.records.items()
            if record['metadata'].get('kind') != 'cycle_summary'
        }

    def predicate_reads(self) -> list[Any]:
        """The executor's per-proposal reads: member fetches and canonical counts.

        The cycle-summary pool trim's own count (filtered on ``recon_pool``) is
        left out: every full cycle awaits it.
        """
        counts = self.fake.count_memories_by_metadata.await_args_list
        return [
            *self.fake.get_memory_by_id.await_args_list,
            *(c for c in counts if 'recon_pool' not in c.kwargs.get('filters', {})),
        ]


def build_world(
    tmp_path: Path,
    ledger: ReconLedgerStore,
    *,
    project_id: str = PROJECT_ID,
    config: ConsolidationAutoConfig | None = None,
) -> World:
    stage = make_consolidator(project_root=str(tmp_path / 'project'), project_id=project_id)
    fake = FakeMemoryService(
        ledger, consolidation_auto=config if config is not None else enabled_config(),
    )
    memory = stage.memory
    for name in _MEM0_SURFACE:
        setattr(memory, name, getattr(fake, name))
    memory.recon_ledger = ledger
    memory.config.consolidation_auto = fake.config.consolidation_auto
    memory.config.mem0_update = fake.config.mem0_update
    memory.durable_queue = None
    queue = EscalationQueue(tmp_path / 'esc')
    stage._escalation_queue = queue
    tasks = FakeTaskBackend()
    assert stage.taskmaster is not None
    stage.taskmaster.add_task = tasks.add_task
    return World(
        stage=stage,
        fake=fake,
        ledger=ledger,
        queue=queue,
        tasks=tasks,
        server=create_mcp_server(memory),
        project_id=project_id,
        project_root=stage.project_root,
        adjudicator=scripted_wiring(config=fake.config.consolidation_auto),
    )


async def aged_proposal(
    world: World, *, topic: str, member_ids: Sequence[str], run_id: str,
) -> None:
    """A proposal row written past the tool, as an older row the emit validator never saw."""
    await propose(
        world.ledger,
        topic=topic,
        member_ids=list(member_ids),
        run_id=run_id,
        project_id=world.project_id,
        now=datetime.now(UTC) - timedelta(minutes=1),
    )


@contextlib.asynccontextmanager
async def provenance_interceptor(
    tmp_path: Path,
) -> AsyncIterator[tuple[TaskInterceptor, AsyncMock, WriteJournal]]:
    """The real TaskInterceptor over a mock task backend, journaling to a real WriteJournal."""
    backend = AsyncMock()
    backend.get_task = AsyncMock(
        return_value={'id': '1', 'status': 'pending', 'title': 'Consolidation gate'},
    )
    backend.set_task_status = AsyncMock(return_value={'success': True})
    backend.set_status_and_stamp_audit = AsyncMock(return_value={'success': True})
    reconciler = AsyncMock()
    reconciler.reconcile_task = AsyncMock(return_value={'actions': []})
    buffer = EventBuffer(db_path=tmp_path / 'eb.db', buffer_size_threshold=100)
    await buffer.initialize()
    journal = WriteJournal(tmp_path / 'wj')
    try:
        await journal.initialize()
        interceptor = TaskInterceptor(backend, reconciler, buffer, config=FusedMemoryConfig())
        interceptor.set_write_journal(journal)
        yield interceptor, backend, journal
    finally:
        await journal.close()
        await buffer.close()


def stage_disallowed_tools() -> dict[StageId, list[str]]:
    """Each recon stage's ``get_disallowed_tools()``, the list ``BaseStage.run`` hands the CLI."""
    scope = make_scope(PROJECT_ID, '/tmp/e2e-stage-surface')
    stages = [
        make_consolidator(),
        *(
            stage_class(
                stage_id, AsyncMock(), AsyncMock(), AsyncMock(), ReconciliationConfig(), scope=scope,
            )
            for stage_class, stage_id in (
                (TaskKnowledgeSync, StageId.task_knowledge_sync),
                (IntegrityCheck, StageId.integrity_check),
            )
        ),
    ]
    return {stage.stage_id: stage.get_disallowed_tools() for stage in stages}


def _only(items: Sequence[Any], what: str = 'item') -> Any:
    assert len(items) == 1, f'expected exactly one {what}, got {items!r}'
    return items[0]


def outcome(row: ReconLedgerRecord) -> ProposalOutcome:
    recorded = outcome_from_record(row)
    assert recorded is not None, f'no outcome was recorded on the {row.state!r} row'
    return recorded


def keep_first(n: int) -> Answer:
    """An answer that proceeds keeping the first *n* members each request shows."""
    return lambda request: verdict_reply(Decision.proceed, shown_member_ids(request)[:n])


def adjudicated(landed: ProposalOutcome) -> AdjudicationRecord:
    assert landed.adjudication is not None, f'the {landed.state!r} outcome carries no adjudication'
    return landed.adjudication


async def _no_executor(*_args: Any, **_kwargs: Any) -> None:
    return None


@pytest_asyncio.fixture
async def ledger(tmp_path):
    """The ledger with every world's adjudicator identity calibrated (``pass``)."""
    store = ReconLedgerStore(tmp_path / 'ledger.db')
    await store.initialize()
    await seed_passed_calibration(store, settings_for(enabled_config()), now=datetime.now(UTC))
    yield store
    await store.close()


@pytest_asyncio.fixture
async def uncalibrated_ledger(tmp_path):
    """The ledger with no calibration row, so a world's first cycle calibrates inline."""
    store = ReconLedgerStore(tmp_path / 'ledger.db')
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def world(tmp_path, ledger) -> World:
    return build_world(tmp_path, ledger)


@pytest.fixture(
    params=[
        'real',
        pytest.param(
            'reverted',
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    'INV-10 (PRD eta): every executor-dependent row must be RED when '
                    'run_auto_consolidation is a no-op'
                ),
            ),
        ),
    ],
)
def executor(request, monkeypatch) -> str:
    if request.param == 'reverted':
        monkeypatch.setattr(memory_consolidator_module, 'run_auto_consolidation', _no_executor)
    return request.param


REQUIRES_EXECUTOR = pytest.mark.usefixtures('executor')


# ---- rows -------------------------------------------------------------------


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b1_fresh_cluster_passes(world):
    members = world.fake.seed_many(5)

    result = await world.cycle('run-b1', emit=[Emission(TOPIC, members)])

    assert _only(result.emissions, 'emission')['ok'] is True
    for member in members:
        assert world.fake.metadata_of(member).get('topic') == TOPIC
        assert world.fake.metadata_of(member).get('x_auto_consolidated_run') == 'run-b1'
    canonical = _only(world.fake.canonical_ids(), 'canonical')
    record = world.fake.records[canonical]
    assert record['content'] == build_auto_canonical(VALID_CLAIM, TOPIC, 5, 'run-b1')
    assert record['metadata']['topic'] == TOPIC
    assert record['metadata']['canonical'] is True
    assert record['metadata']['category'] == CATEGORY
    stamp = record['metadata']['x_auto_consolidated']
    assert (stamp['run_id'], stamp['predicate_version'], stamp['members_count']) == (
        'run-b1', '1', 5,
    )

    row = await world.row(TOPIC, 'run-b1')
    assert row.state == 'addressed'
    landed = outcome(row)
    assert landed.canonical_id == canonical
    assert landed.canonical_minted is True
    assert landed.tagged_ids == tuple(members)
    facts = _only(world.system_records('auto_consolidation'), 'system record')['metadata'][
        'x_auto_consolidation'
    ]
    assert (facts['topic'], facts['canonical_id'], facts['run_id'], facts['member_ids']) == (
        TOPIC, canonical, 'run-b1', members,
    )

    assert result.report.stats['auto_consolidations'] == 1
    assert (await world.cycle_summary_stats('run-b1'))['auto_consolidations'] == 1
    assert world.pending('milestone_gate') == []
    assert world.queue.get_pending() == []
    assert world.tasks.calls == []


async def _consolidated(world: World, run_id: str) -> tuple[list[str], str]:
    """Five members consolidated by one B1 cycle: the members and their canonical."""
    members = world.fake.seed_many(5)
    await world.cycle(run_id, emit=[Emission(TOPIC, members)])
    assert (await world.row(TOPIC, run_id)).state == 'addressed'
    return members, _only(world.fake.canonical_ids(), 'canonical')


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b2_re_emission_with_regrowth_tags_only_the_new_members(world):
    members, incumbent = await _consolidated(world, 'run-b2-1')
    fresh = world.fake.seed_many(3)
    before = world.fake.snapshot(incumbent)

    result = await world.cycle('run-b2-2', emit=[Emission(TOPIC, [*members, *fresh, incumbent])])

    landed = outcome(await world.row(TOPIC, 'run-b2-2'))
    assert landed.verdict is AutoOutcome.PASS_TAG_ONLY
    assert landed.stripped_ids == (incumbent,)
    assert landed.canonical_id == incumbent
    assert landed.canonical_minted is False
    assert landed.tagged_ids == tuple(fresh)
    for member in fresh:
        assert world.fake.metadata_of(member)['topic'] == TOPIC
        assert world.fake.metadata_of(member)['x_auto_consolidated_run'] == 'run-b2-2'
    for member in members:
        assert world.fake.metadata_of(member)['x_auto_consolidated_run'] == 'run-b2-1'
    assert world.fake.snapshot(incumbent) == before
    assert world.fake.canonical_ids() == [incumbent]
    assert result.report.stats['auto_consolidations_tag_only'] == 1
    assert result.report.stats['auto_consolidations'] == 0


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b3_fully_consolidated_re_emission_is_a_noop(world):
    members, _ = await _consolidated(world, 'run-b3-1')
    corpus = world.corpus_snapshot()
    writes = world.mem0_writes()

    result = await world.cycle('run-b3-2', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-b3-2')
    assert row.state == 'addressed'
    assert outcome(row).verdict is AutoOutcome.NOOP
    assert outcome(row).reason_codes == ('already_consolidated',)
    assert world.mem0_writes() == writes
    assert world.corpus_snapshot() == corpus
    assert len(world.system_records('auto_consolidation')) == 1
    assert result.report.stats['auto_consolidations_noop'] == 1


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b10_reversal_round_trips_both_runs(world):
    members, incumbent = await _consolidated(world, 'run-b10-1')
    fresh = world.fake.seed_many(3)
    await world.cycle('run-b10-2', emit=[Emission(TOPIC, [*members, *fresh, incumbent])])
    assert (await world.row(TOPIC, 'run-b10-2')).state == 'addressed'
    before = world.fake.snapshot(incumbent)

    regrowth = await revert_auto_consolidation(
        world.stage.memory, await world.row(TOPIC, 'run-b10-2'), agent_id=REVERT_AGENT,
    )

    assert regrowth.reverted is True
    assert regrowth.canonical_deleted is None
    assert regrowth.untagged == tuple(fresh)
    for member in fresh:
        assert 'topic' not in world.fake.metadata_of(member)
        assert 'x_auto_consolidated_run' not in world.fake.metadata_of(member)
    for member in members:
        assert world.fake.metadata_of(member)['topic'] == TOPIC
    assert world.fake.snapshot(incumbent) == before
    assert (await world.row(TOPIC, 'run-b10-2')).state == 'reverted'

    minting = await revert_auto_consolidation(
        world.stage.memory, await world.row(TOPIC, 'run-b10-1'), agent_id=REVERT_AGENT,
    )

    assert minting.reverted is True
    assert minting.canonical_deleted == incumbent
    assert minting.untagged == tuple(members)
    assert incumbent not in world.fake.records
    for member in [*members, *fresh]:
        assert 'topic' not in world.fake.metadata_of(member)
    assert await world.stage.memory.get_memories_by_metadata(
        project_id=world.project_id, filters={'topic': TOPIC},
    ) == []
    assert world.fake.canonical_ids() == []
    assert (await world.row(TOPIC, 'run-b10-1')).state == 'reverted'


def _hazard_cluster(world: World, topic: str) -> list[str]:
    """Three unstamped members plus an incumbent canonical carrying a correction."""
    incumbent = world.fake.seed(topic=topic, canonical=True, superseded_by=new_id())
    return [*world.fake.seed_many(3), incumbent]


#: A curator gate filed before the executor stopped filing them, still open.
OPEN_GATE_ID = 4242


def _open_gate(topic: str) -> dict[str, Any]:
    """The task tree's open human gate on *topic*."""
    return {
        'id': OPEN_GATE_ID,
        'status': 'blocked',
        'metadata': {'operational_mode': 'gate', GATE_METADATA_KEY: {'topic': topic}},
    }


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b5_an_open_gate_makes_re_emission_a_noop_naming_it(world):
    member_ids = _hazard_cluster(world, TOPIC)
    corpus = world.corpus_snapshot()
    writes = world.mem0_writes()

    await world.cycle('run-b5', emit=[Emission(TOPIC, member_ids)], active_tasks=[_open_gate(TOPIC)])

    row = await world.row(TOPIC, 'run-b5')
    assert row.state == 'addressed'
    assert outcome(row).verdict is AutoOutcome.NOOP
    assert outcome(row).reason_codes == ('already_gated',)
    assert outcome(row).gate_task_id == str(OPEN_GATE_ID)
    assert world.tasks.calls == []
    assert world.mem0_writes() == writes
    assert world.corpus_snapshot() == corpus


@pytest.mark.asyncio
async def test_b6_a_label_claim_is_refused_at_emit(world):
    members = world.fake.seed_many(3)
    corpus = world.corpus_snapshot()

    cycle = await world.cycle('run-b6', emit=[Emission(TOPIC, members, claim='INDEX — foo')])

    result = _only(cycle.emissions, 'emission')
    assert result['error_type'] == 'ValidationError'
    assert result['hint']
    assert await world.ledger.list_by_kind(
        world.project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, 'proposed',
    ) == []
    assert cycle.report.stats['auto_consolidation_proposals_listed'] == 0
    assert world.corpus_snapshot() == corpus


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b7_an_aged_oversized_row_is_refused_in_stage_and_the_streak_escalates(
    tmp_path, ledger,
):
    world = build_world(tmp_path, ledger, config=enabled_config(refusal_streak_threshold=2))
    oversized = [new_id() for _ in range(21)]

    await aged_proposal(world, topic=TOPIC, member_ids=oversized, run_id='run-b7-p0')
    first = await world.cycle('run-b7-0')

    record = _only(world.pending(REFUSED_CATEGORY), 'refusal record')
    assert record.level == 1
    assert record.severity == 'info'
    assert record.summary == f'{TOPIC}: member_count_out_of_range'
    assert record.project_id == world.project_id
    row = await world.row(TOPIC, 'run-b7-p0')
    assert row.state == 'refused'
    assert outcome(row).reason_codes == ('member_count_out_of_range',)
    assert first.report.stats['auto_consolidation_refusals'] == {'member_count_out_of_range': 1}
    assert world.predicate_reads() == []

    await aged_proposal(world, topic=TOPIC, member_ids=oversized, run_id='run-b7-p1')
    await world.cycle('run-b7-1')

    assert _only(world.pending(REFUSED_CATEGORY), 'refusal record').dedupe_count == 1

    await aged_proposal(world, topic=TOPIC, member_ids=oversized, run_id='run-b7-p2')
    await world.cycle('run-b7-2')

    assert sorted(esc.severity for esc in world.pending(REFUSED_CATEGORY)) == ['blocking', 'info']


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b9_a_backlog_trip_executes_nothing_and_escalates_once(tmp_path, ledger):
    config = enabled_config(max_adjudications_per_cycle=1, backlog_multiplier=2)
    world = build_world(tmp_path, ledger, config=config)
    topics = ['e2e-backlog-one', 'e2e-backlog-two', 'e2e-backlog-three']
    emissions = [Emission(topic, world.fake.seed_many(3)) for topic in topics]
    corpus = world.corpus_snapshot()
    writes = world.mem0_writes()

    result = await world.cycle('run-b9', emit=emissions)

    assert [emitted.get('ok') for emitted in result.emissions] == [True, True, True]
    assert _only(world.pending(BACKLOG_CATEGORY), 'backlog record').severity == 'info'
    for topic in topics:
        assert (await world.row(topic, 'run-b9')).state == 'proposed'
    assert world.predicate_reads() == []
    assert world.mem0_writes() == writes
    assert world.corpus_snapshot() == corpus
    assert world.tasks.calls == []
    assert result.report.stats['auto_consolidation_backlog_tripped'] is True
    assert result.report.stats['auto_consolidation_unexecuted'] == 3


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_b13_a_project_outside_enabled_projects_is_skipped_unread(tmp_path, ledger):
    world = build_world(tmp_path, ledger, project_id='reify')
    members = world.fake.seed_many(4)
    writes = world.mem0_writes()

    result = await world.cycle('run-b13', emit=[Emission(TOPIC, members)])

    assert _only(result.emissions, 'emission')['ok'] is True
    assert result.report.stats['auto_consolidations_skipped_project'] == 1
    assert world.predicate_reads() == []
    assert (await world.row(TOPIC, 'run-b13')).state == 'proposed'
    assert world.mem0_writes() == writes


#: A valid deterministic-gate close, as the deterministic runner stamps one.
GATE_CLOSE = {
    'kind': 'deterministic-gate',
    'note': 'pure gate resolved',
    'escalation_id': 'esc-5243-1',
}


async def _status_rows(journal: Any) -> list[tuple[Any, ...]]:
    """(agent_id, success, done_provenance_kind) of each journaled set_task_status."""
    return [
        (row['agent_id'], row['success'], json.loads(row['params'])['done_provenance_kind'])
        for row in await journal.get_stored_ops_since('1970-01-01')
        if row['operation'] == 'set_task_status'
    ]


@pytest.mark.asyncio
async def test_b11_a_recon_stage_gate_close_is_refused_and_the_orchestrator_is_accepted(
    tmp_path,
):
    async with provenance_interceptor(tmp_path) as (interceptor, backend, journal):
        refused = await interceptor.set_task_status(
            '1', 'done', str(tmp_path),
            done_provenance=GATE_CLOSE,
            agent_id='recon-stage-task_knowledge_sync',
        )

        assert refused.get('error') == 'done_provenance_invalid'
        assert refused.get('error_type') == 'DeterministicProvenanceCallerNotPermitted'
        backend.set_status_and_stamp_audit.assert_not_awaited()
        backend.set_task_status.assert_not_awaited()
        assert await _status_rows(journal) == [
            ('recon-stage-task_knowledge_sync', 0, 'deterministic-gate'),
        ]

        accepted = await interceptor.set_task_status(
            '1', 'done', str(tmp_path),
            done_provenance=GATE_CLOSE,
            agent_id='orchestrator',
        )

        assert 'error' not in accepted, accepted
        backend.set_status_and_stamp_audit.assert_awaited_once()
        persisted = backend.set_status_and_stamp_audit.await_args.kwargs['audit_fields'][
            'done_provenance'
        ]
        assert (persisted['kind'], persisted['escalation_id']) == (
            'deterministic-gate', 'esc-5243-1',
        )
        assert await _status_rows(journal) == [
            ('recon-stage-task_knowledge_sync', 0, 'deterministic-gate'),
            ('orchestrator', 1, 'deterministic-gate'),
        ]


def test_b12_stage_surfaces_hold_exactly_the_sanctioned_consolidation_tools():
    disallowed = stage_disallowed_tools()
    registered = registered_fused_memory_tools()
    propose_tool = f'{FUSED_MEMORY_TOOL_PREFIX}propose_consolidation'
    consolidate_tool = f'{FUSED_MEMORY_TOOL_PREFIX}consolidate_memories'

    assert propose_tool in registered
    assert propose_tool not in disallowed[StageId.memory_consolidator]
    assert propose_tool in disallowed[StageId.task_knowledge_sync]
    assert propose_tool in disallowed[StageId.integrity_check]
    assert consolidate_tool in disallowed[StageId.memory_consolidator]
    assert consolidate_tool in disallowed[StageId.task_knowledge_sync]
    assert_tool_surface_classified(
        registered.keys(),
        {
            'Stage 3 disallowed': fused_memory_names(disallowed[StageId.integrity_check]),
            'REVIEWED_FUSED_MEMORY_STAGE_SAFE': REVIEWED_FUSED_MEMORY_STAGE_SAFE,
        },
        remedy=(
            'Put each mutating fused-memory tool in exactly one deny bucket in '
            'reconciliation/cli_stage_runner.py, or a read-only one in '
            'REVIEWED_FUSED_MEMORY_STAGE_SAFE in tests/_fused_memory_tool_surface.py.'
        ),
    )


# ---- adjudicated executor rows (plans/consolidation-adjudicator-prd.md §5) ----


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a1_clean_pass_mints_a_canonical_carrying_the_identity(world):
    members = world.fake.seed_many(3)

    result = await world.cycle('run-a1', emit=[Emission(TOPIC, members)])

    canonical = _only(world.fake.canonical_ids(), 'canonical')
    stamp = world.fake.metadata_of(canonical)['x_auto_consolidated']
    assert stamp['adjudicator_identity'] == world.adjudicator.identity
    for member in members:
        assert world.fake.metadata_of(member).get('topic') == TOPIC
    row = await world.row(TOPIC, 'run-a1')
    assert row.state == 'addressed'
    landed = outcome(row)
    adjudication = adjudicated(landed)
    assert adjudication.decision == 'proceed'
    assert adjudication.identity == world.adjudicator.identity
    assert adjudication.waivers == ()
    assert landed.kept_ids == tuple(members)
    assert shown_member_ids(_only(world.requests(), 'request')) == members
    stats = result.report.stats
    assert stats['auto_consolidation_mode'] == 'live'
    assert stats['auto_consolidation_adjudications'] == 1
    assert stats['auto_consolidation_adjudicator_identity'] == world.adjudicator.identity
    assert world.tasks.calls == []
    assert world.queue.get_pending() == []


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a5_keeping_two_of_three_executes_over_the_two(world):
    members = world.fake.seed_many(3)
    world.adjudicator = scripted_wiring(keep_first(2), config=world.fake.config.consolidation_auto)

    result = await world.cycle('run-a5', emit=[Emission(TOPIC, members)])

    kept = shown_member_ids(_only(world.requests(), 'request'))[:2]
    (unkept,) = set(members) - set(kept)
    row = await world.row(TOPIC, 'run-a5')
    assert row.state == 'addressed'
    landed = outcome(row)
    assert landed.kept_ids == tuple(kept)
    assert landed.tagged_ids == tuple(kept)
    assert 'topic' not in world.fake.metadata_of(unkept)
    canonical = world.fake.records[_only(world.fake.canonical_ids(), 'canonical')]
    assert canonical['content'] == build_auto_canonical(VALID_CLAIM, TOPIC, 2, 'run-a5')
    assert canonical['metadata']['x_auto_consolidated']['members_count'] == 2
    facts = _only(world.system_records('auto_consolidation'), 'system record')['metadata'][
        'x_auto_consolidation'
    ]
    assert (facts['member_ids'], facts['tagged_ids']) == (kept, kept)
    assert landed.closure_codes == ()
    assert result.report.stats['auto_consolidation_closure_failures'] == 0
    assert result.report.stats['auto_consolidations'] == 1


def bannered(world: World, n: int) -> list[str]:
    """*n* members whose text opens with a correction banner (``CORRECTION_BANNER_RE``)."""
    return [
        world.fake.seed(content=f'[CORRECTION 2026-11-01] record {new_id()} restates the rule.')
        for _ in range(n)
    ]


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a2_bannered_members_kept_are_waived(world):
    flagged = bannered(world, 2)
    members = [*flagged, *world.fake.seed_many(1)]

    await world.cycle('run-a2', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-a2')
    assert row.state == 'addressed'
    landed = outcome(row)
    assert set(landed.tagged_ids) == set(members)
    assert set(adjudicated(landed).waivers) == {
        ('member_carries_correction_banner', member) for member in flagged
    }


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a3_a_bannered_member_excluded_is_left_untagged(world):
    (flagged,) = bannered(world, 1)
    plain = world.fake.seed_many(2)
    world.adjudicator = scripted_wiring(
        lambda request: verdict_reply(
            Decision.proceed, [m for m in shown_member_ids(request) if m != flagged],
        ),
        config=world.fake.config.consolidation_auto,
    )

    await world.cycle('run-a3', emit=[Emission(TOPIC, [flagged, *plain])])

    row = await world.row(TOPIC, 'run-a3')
    assert row.state == 'addressed'
    landed = outcome(row)
    assert landed.kept_ids == tuple(plain)
    assert landed.tagged_ids == tuple(plain)
    assert adjudicated(landed).waivers == ()
    assert 'topic' not in world.fake.metadata_of(flagged)
    assert 'x_auto_consolidated_run' not in world.fake.metadata_of(flagged)


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a16_dry_run_records_adjudications_and_writes_nothing(tmp_path, ledger):
    world = build_world(tmp_path, ledger, config=enabled_config(enabled=False, max_auto_per_cycle=1))
    clusters = {
        topic: [*bannered(world, 1), *world.fake.seed_many(2)]
        for topic in (TOPIC, 'dry-run-second-lesson')
    }
    corpus = world.corpus_snapshot()
    writes = world.mem0_writes()

    result = await world.cycle(
        'run-a16', emit=[Emission(topic, members) for topic, members in clusters.items()],
    )

    for topic, members in clusters.items():
        row = await world.row(topic, 'run-a16')
        assert row.state == 'dry_run'
        adjudication = adjudicated(outcome(row))
        assert adjudication.decision == 'proceed'
        assert adjudication.waivers == (('member_carries_correction_banner', members[0]),)
    assert world.mem0_writes() == writes
    assert world.corpus_snapshot() == corpus
    assert world.fake.canonical_ids() == []
    assert world.tasks.calls == []
    assert world.queue.get_pending() == []
    stats = result.report.stats
    assert stats['auto_consolidation_mode'] == 'dry_run'
    assert stats['auto_consolidations_dry_run'] == 2
    assert stats['auto_consolidation_adjudications'] == 2


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a4_a_subset_rescue_below_the_keep_rule_is_dropped(world):
    members = world.fake.seed_many(6)
    world.adjudicator = scripted_wiring(keep_first(3), config=world.fake.config.consolidation_auto)
    writes = world.mem0_writes()

    result = await world.cycle('run-a4', emit=[Emission(TOPIC, members)])

    kept = shown_member_ids(_only(world.requests(), 'request'))[:3]
    row = await world.row(TOPIC, 'run-a4')
    assert row.state == 'dropped'
    landed = outcome(row)
    assert landed.reason_codes == ('too_few_kept',)
    assert landed.kept_ids == tuple(kept)
    assert adjudicated(landed).decision == 'proceed'
    assert world.mem0_writes() == writes
    assert world.fake.canonical_ids() == []
    for member in members:
        assert 'topic' not in world.fake.metadata_of(member)
    assert world.queue.get_pending() == []
    assert result.report.stats['auto_consolidation_dropped'] == 1


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a6_a_deleted_member_is_repaired_away(world):
    present = world.fake.seed_many(2)
    missing = new_id()

    result = await world.cycle('run-a6', emit=[Emission(TOPIC, [*present, missing])])

    row = await world.row(TOPIC, 'run-a6')
    landed = outcome(row)
    assert dict(landed.repaired) == {'member_not_found': (missing,)}
    assert result.report.stats['auto_consolidation_repairs'] == {'member_not_found': 1}
    assert shown_member_ids(_only(world.requests(), 'request')) == present
    assert row.state == 'addressed'
    assert landed.kept_ids == tuple(present)
    assert landed.tagged_ids == tuple(present)
    canonical = _only(world.fake.canonical_ids(), 'canonical')
    assert world.fake.metadata_of(canonical)['x_auto_consolidated']['members_count'] == 2


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a7_too_few_members_after_repair_is_refused_without_a_call(world):
    missing = [new_id(), new_id()]
    writes = world.mem0_writes()

    await world.cycle('run-a7', emit=[Emission(TOPIC, [*world.fake.seed_many(2), *missing])])

    row = await world.row(TOPIC, 'run-a7')
    assert row.state == 'refused'
    landed = outcome(row)
    assert landed.reason_codes == ('too_few_members_after_repair',)
    assert set(landed.repaired['member_not_found']) == set(missing)
    assert world.requests() == []
    assert world.mem0_writes() == writes
    assert _only(world.pending(REFUSED_CATEGORY), 'refusal record').severity == 'info'


#: A topic whose slug shares no word with :data:`TOPIC`, so no slug check couples them.
OTHER_TOPIC = 'unrelated-existing-lesson'


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a11_an_other_topic_member_is_shown_excluded_and_the_drop_lands(world):
    other_canonical = world.fake.seed(
        content='First paragraph.\n\nSecond paragraph.', topic=OTHER_TOPIC, canonical=True,
    )
    stray = world.fake.seed(topic=OTHER_TOPIC)
    members = world.fake.seed_many(2)
    world.adjudicator = scripted_wiring(
        reply_json({
            'decision': 'drop',
            'keep_member_ids': [],
            'claim': None,
            'reason_code': 'same_referent_as_existing_topic',
            'reason': 'scripted: the cluster restates the existing topic',
        }),
        config=world.fake.config.consolidation_auto,
    )

    await world.cycle('run-a11', emit=[Emission(TOPIC, [*members, stray])])

    request = _only(world.requests(), 'request')
    assert shown_member_ids(request) == members
    assert stray in request['user_content']
    assert OTHER_TOPIC in request['user_content']
    assert 'First paragraph.' in request['user_content']
    assert 'Second paragraph.' not in request['user_content']
    row = await world.row(TOPIC, 'run-a11')
    assert row.state == 'dropped'
    landed = outcome(row)
    assert adjudicated(landed).reason_code == 'same_referent_as_existing_topic'
    assert dict(landed.repaired) == {'member_different_topic': (stray,)}
    assert world.fake.canonical_ids() == [other_canonical]
    for member in members:
        assert 'topic' not in world.fake.metadata_of(member)
    assert world.fake.metadata_of(stray)['topic'] == OTHER_TOPIC
    assert world.queue.get_pending() == []


async def topic_streak(world: World, topic: str) -> int:
    return refusal_streak(
        await world.ledger.list_by_flag_type(
            world.project_id, RECORD_KIND_CONSOLIDATION_PROPOSAL, topic,
        ),
    )


def pending_folds(world: World) -> list[tuple[str, int]]:
    """Each pending record's id and fold count."""
    return [(esc.id, esc.dedupe_count) for esc in world.queue.get_pending()]


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a8_mixed_category_refused_twice_then_adjudicated_once_fixed(world):
    odd = world.fake.seed(category='preferences_and_norms')
    members = [*world.fake.seed_many(2), odd]

    await world.cycle('run-a8-1', emit=[Emission(TOPIC, members)])

    first_row = await world.row(TOPIC, 'run-a8-1')
    assert first_row.state == 'refused'
    first = outcome(first_row)
    assert first.reason_codes == ('mixed_category',)
    assert first.reused_from is None
    assert _only(world.pending(REFUSED_CATEGORY), 'refusal record').severity == 'info'
    assert await topic_streak(world, TOPIC) == 1
    assert world.requests() == []
    folds = pending_folds(world)

    await world.cycle('run-a8-2', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-a8-2')
    assert row.state == 'refused'
    assert outcome(row).reused_from == ProposalRef(topic=TOPIC, run_id='run-a8-1')
    assert pending_folds(world) == folds
    assert await topic_streak(world, TOPIC) == 1
    assert world.requests() == []

    world.fake.metadata_of(odd)['category'] = CATEGORY
    await world.cycle('run-a8-3', emit=[Emission(TOPIC, members)])

    assert len(world.requests()) == 1
    assert (await world.row(TOPIC, 'run-a8-3')).state == 'addressed'


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a9_a_store_with_two_canonicals_is_refused_as_inconsistent(world):
    world.fake.seed(topic=TOPIC, canonical=True)
    world.fake.seed(topic=TOPIC, canonical=True)

    await world.cycle('run-a9', emit=[Emission(TOPIC, world.fake.seed_many(3))])

    row = await world.row(TOPIC, 'run-a9')
    assert row.state == 'refused'
    assert outcome(row).reason_codes == ('multiple_canonicals',)
    record = _only(world.queue.get_pending(), 'pending record')
    assert record.severity == 'blocking'
    assert 'store_inconsistent' in record.summary
    canonical_counts = [
        read for read in world.predicate_reads()
        if read.kwargs.get('filters') == {'topic': TOPIC, 'canonical': True}
    ]
    assert len(canonical_counts) == 2
    assert world.requests() == []
    assert world.tasks.calls == []


#: A second slug and claim for the same members, sharing no word with TOPIC or VALID_CLAIM.
SECOND_TOPIC = 'memo-reuse-second-lesson'
SECOND_CLAIM = 'Reconciliation re-emits an untouched group of duplicates on every pass'


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a10_an_unresolved_verdict_is_reused_under_another_topic_and_claim(world):
    world.adjudicator = scripted_wiring(
        verdict_reply(Decision.unresolved), config=world.fake.config.consolidation_auto,
    )
    members = world.fake.seed_many(3)

    await world.cycle('run-a10-1', emit=[Emission(TOPIC, members)])

    first = await world.row(TOPIC, 'run-a10-1')
    assert first.state == 'unresolved'
    assert adjudicated(outcome(first)).decision == 'unresolved'
    assert outcome(first).reused_from is None

    result = await world.cycle(
        'run-a10-2', emit=[Emission(SECOND_TOPIC, members, claim=SECOND_CLAIM)],
    )

    assert _only(result.emissions, 'emission').get('ok') is True
    row = await world.row(SECOND_TOPIC, 'run-a10-2')
    assert row.state == 'unresolved'
    original = ProposalRef(topic=TOPIC, run_id='run-a10-1')
    assert outcome(row).reused_from == original
    assert outcome(row).adjudication_reused_from == original
    assert len(world.requests()) == 1
    assert result.report.stats['auto_consolidation_memo_hits'] == 1
    assert world.queue.get_pending() == []


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a12_adjudicator_down_three_cycles_ends_unresolved_and_reports_unreachable(world):
    world.adjudicator = scripted_wiring(
        connection_error(), config=world.fake.config.consolidation_auto,
    )
    members = world.fake.seed_many(3)
    failed = ('adjudicator_failed',)
    # (row state, attempts counted, calls made, the row's reason codes) after each cycle.
    expected = [
        ('proposed', 1, 1, None),
        ('proposed', 2, 2, None),
        ('unresolved', 3, 3, failed),
        ('unresolved', 3, 3, failed),
    ]

    for n, after in enumerate(expected, start=1):
        await world.cycle(f'run-a12-{n}', emit=[Emission(TOPIC, members)])

        row = await world.row(TOPIC, f'run-a12-{n}')
        landed = outcome_from_record(row)
        assert (
            row.state,
            await world.attempt_count(members),
            len(world.requests()),
            None if landed is None else landed.reason_codes,
        ) == after, f'cycle {n}'

    assert _only(world.findings('adjudicator_unreachable'), 'outage record').severity == 'blocking'
    assert world.tasks.calls == []


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a17_a_closure_failure_is_reverted_and_the_members_refused_next_cycle(world):
    members = world.fake.seed_many(4)
    world.fake.update_returns[members[1]] = {'error': 'gone', 'error_type': 'MemoryNotFound'}

    first = await world.cycle('run-a17-1', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-a17-1')
    assert row.state == 'reverted'
    assert outcome(row).closure_codes == ('unstamped_cluster_member',)
    assert world.fake.canonical_ids() == []
    for member in members:
        assert 'topic' not in world.fake.metadata_of(member)
    assert _only(world.findings('closure_failed_reverted'), 'revert record').severity == 'info'
    assert first.report.stats['auto_consolidation_reverted'] == 1
    folds = pending_folds(world)

    del world.fake.update_returns[members[1]]
    await world.cycle('run-a17-2', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-a17-2')
    assert row.state == 'refused'
    assert outcome(row).reason_codes == ('closure_failed_previously',)
    assert outcome(row).reused_from == ProposalRef(topic=TOPIC, run_id='run-a17-1')
    assert len(world.requests()) == 1
    assert pending_folds(world) == folds
    assert world.tasks.calls == []


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a18_the_execution_cap_leaves_the_rest_proposed_and_uncalled(tmp_path, ledger):
    world = build_world(tmp_path, ledger, config=enabled_config(max_auto_per_cycle=3))
    topics = ['amber-harbor', 'basalt-meadow', 'cobalt-river', 'dune-lantern', 'ember-quarry']

    result = await world.cycle(
        'run-a18', emit=[Emission(topic, world.fake.seed_many(3)) for topic in topics],
    )

    rows = [await world.row(topic, 'run-a18') for topic in topics]
    assert len(world.requests()) == 3
    assert sorted(row.state for row in rows) == ['addressed'] * 3 + ['proposed'] * 2
    assert [outcome_from_record(row) for row in rows if row.state == 'proposed'] == [None, None]
    assert len(world.fake.canonical_ids()) == 3
    assert result.report.stats['auto_consolidations'] == 3
    assert result.report.stats['auto_consolidation_unexecuted'] == 2


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a19_a_member_deleted_after_the_call_is_refused_on_re_read(world):
    members = world.fake.seed_many(3)
    gone = members[0]

    def delete_then_keep_all(request: Mapping[str, Any]) -> ResponsesReply:
        world.fake.records.pop(gone, None)
        return keep_shown_reply(request)

    world.adjudicator = scripted_wiring(
        delete_then_keep_all, config=world.fake.config.consolidation_auto,
    )
    writes = world.mem0_writes()

    await world.cycle('run-a19', emit=[Emission(TOPIC, members)])

    row = await world.row(TOPIC, 'run-a19')
    assert row.state == 'refused'
    landed = outcome(row)
    assert landed.reason_codes == ('member_not_found',)
    assert adjudicated(landed).decision == 'proceed'
    assert world.mem0_writes() == writes
    assert world.fake.canonical_ids() == []
    for member in members[1:]:
        assert 'topic' not in world.fake.metadata_of(member)


class FirstCallObserver(ScriptedResponses):
    """Reads the calibration row's state when the first call arrives, then answers as scripted."""

    def __init__(self, answer: Answer, *, ledger: ReconLedgerStore, identity: str):
        super().__init__(answer)
        self._ledger = ledger
        self._identity = identity
        self._observed = False
        self.state_at_first_call: str | None = None

    async def __call__(
        self,
        *,
        model: str,
        instructions: str,
        user_content: str,
        text_format: ResponseFormatTextConfigParam,
        max_output_tokens: int,
        timeout: float,
        reasoning_effort: str | None,
    ) -> ResponsesReply:
        if not self._observed:
            self._observed = True
            row = await self._ledger.get_by_identity(**adjudicator_calibration_key(self._identity))
            self.state_at_first_call = None if row is None else row.state
        return await super().__call__(
            model=model,
            instructions=instructions,
            user_content=user_content,
            text_format=text_format,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
        )


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a13_calibration_passes_then_the_next_cycle_executes(tmp_path, uncalibrated_ledger):
    world = build_world(tmp_path, uncalibrated_ledger)
    observer = FirstCallObserver(
        answer_eval_cases(EvalAnswerKey(load_eval_set())),
        ledger=uncalibrated_ledger,
        identity=world.adjudicator.identity,
    )
    world.adjudicator = dataclasses.replace(world.adjudicator, model_call=observer)
    writes = world.mem0_writes()

    first = await world.cycle('run-a13-1', emit=[Emission(TOPIC, world.fake.seed_many(3))])

    assert observer.state_at_first_call == 'running'
    calibration = await world.calibration()
    assert (calibration.state, calibration.attempt) == (CalibrationState.PASS, 1)
    assert first.report.stats['auto_consolidation_calibration'] == 'pass'
    assert first.report.stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_calibrating'
    assert (await world.row(TOPIC, 'run-a13-1')).state == 'proposed'
    assert world.mem0_writes() == writes

    await world.cycle('run-a13-2')

    assert (await world.row(TOPIC, 'run-a13-1')).state == 'addressed'
    canonical = _only(world.fake.canonical_ids(), 'canonical')
    stamp = world.fake.metadata_of(canonical)['x_auto_consolidated']
    assert stamp['adjudicator_identity'] == world.adjudicator.identity


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a14_calibration_fails_twice_and_the_executor_stays_off(
    tmp_path, uncalibrated_ledger,
):
    world = build_world(tmp_path, uncalibrated_ledger)
    world.adjudicator = scripted_wiring(
        answer_eval_cases(EvalAnswerKey(load_eval_set(), answer=keep_all_reply)),
        config=world.fake.config.consolidation_auto,
    )
    writes = world.mem0_writes()

    first = await world.cycle('run-a14-1', emit=[Emission(TOPIC, world.fake.seed_many(3))])

    assert (await world.calibration()).state is CalibrationState.FAIL_FIRST_RUN
    assert first.report.stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_calibrating'

    await world.cycle('run-a14-2')

    calibration = await world.calibration()
    assert calibration.state is CalibrationState.FAIL
    assert BoundName.contaminated_false_keep in calibration.failed_bounds
    finding = _only(world.findings('adjudicator_calibration_failed'), 'calibration record')
    assert finding.severity == 'blocking'
    assert BoundName.contaminated_false_keep.value in finding.detail
    calls = len(world.requests())

    third = await world.cycle('run-a14-3')

    assert len(world.requests()) == calls, 'a third calibration run started'
    assert third.report.stats['auto_consolidation_skipped_unavailable'] == (
        'adjudicator_calibration_failed'
    )
    assert third.report.stats['auto_consolidation_mode'] == 'uncalibrated'
    assert _only(world.findings('adjudicator_calibration_failed')).dedupe_count == 0
    assert (await world.row(TOPIC, 'run-a14-1')).state == 'proposed'
    assert world.mem0_writes() == writes


#: Eval cases timed out on every transport attempt of three runs: more than MAX_UNANSWERED.
UNANSWERED_CASES = 10
TIMED_OUT_RUNS = 3


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a15_inconclusive_calibration_stalls_after_three_runs_then_restarts(
    tmp_path, uncalibrated_ledger,
):
    world = build_world(tmp_path, uncalibrated_ledger)
    cases = load_eval_set()
    settings = world.adjudicator.settings
    adjudicated_ids = [case.case_id for case in cases if case_exclusion(case, settings) is None]
    timeouts = [sdk_timeout()] * (TRANSPORT_ATTEMPTS * TIMED_OUT_RUNS)
    key = EvalAnswerKey(
        cases, deviations={cid: timeouts for cid in adjudicated_ids[:UNANSWERED_CASES]},
    )
    world.adjudicator = scripted_wiring(
        answer_eval_cases(key), config=world.fake.config.consolidation_auto,
    )
    base = datetime.now(UTC)

    for attempt in (1, 2):
        await world.cycle(f'run-a15-{attempt}', now=base)

        calibration = await world.calibration()
        assert (calibration.state, calibration.attempt) == (CalibrationState.INCONCLUSIVE, attempt)
        assert calibration.figures is None, 'an inconclusive run carries no verdict'

    await world.cycle('run-a15-3', now=base)

    assert (await world.calibration()).state is CalibrationState.STALLED
    stalled = _only(world.findings('adjudicator_calibration_stalled'), 'stall record')
    assert stalled.severity == 'blocking'
    calls = len(world.requests())

    await world.cycle('run-a15-4', now=base + STALL_BACKOFF / 2)

    assert len(world.requests()) == calls, 'a run started inside the stall backoff'

    await world.cycle('run-a15-5', now=base + STALL_BACKOFF)

    calibration = await world.calibration()
    assert calibration.attempt == 4
    assert len(world.requests()) > calls
    assert calibration.state is CalibrationState.PASS


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a21_eval_set_tampered_skips_the_executor_and_files_one_blocking_record(
    tmp_path, uncalibrated_ledger,
):
    world = build_world(tmp_path, uncalibrated_ledger)
    tampered = tmp_path / 'eval.jsonl'
    tampered.write_bytes(EVAL_SET_PATH.read_bytes() + b'\n')
    world.adjudicator = scripted_wiring(
        config=world.fake.config.consolidation_auto, eval_set_path=tampered,
    )
    writes = world.mem0_writes()

    result = await world.cycle('run-a21', emit=[Emission(TOPIC, world.fake.seed_many(3))])

    assert world.requests() == []
    assert await world.ledger.get_by_identity(
        **adjudicator_calibration_key(world.adjudicator.identity),
    ) is None, 'the identity was scored'
    stats = result.report.stats
    assert stats['auto_consolidation_skipped_unavailable'] == 'adjudicator_eval_set_invalid'
    assert stats['auto_consolidation_mode'] == 'uncalibrated'
    assert _only(world.findings('adjudicator_eval_set_invalid')).severity == 'blocking'
    assert (await world.row(TOPIC, 'run-a21')).state == 'proposed'
    assert world.mem0_writes() == writes
    assert world.tasks.calls == []


#: ``ProposalOutcome.to_payload``'s keys before the adjudicator fields, as at commit a473533aee.
PRE_ADJUDICATOR_OUTCOME_KEYS = frozenset({
    'state', 'acted_run_id', 'acted_at', 'verdict', 'reason_codes', 'predicate_version',
    'canonical_id', 'canonical_minted', 'tagged_ids', 'tag_failure_ids', 'stripped_ids',
    'gate_task_id', 'closure_codes',
})


async def pre_adjudicator_row(
    world: World,
    *,
    topic: str,
    run_id: str,
    member_ids: Sequence[str],
    state: str,
    outcome_fields: dict[str, Any],
    expires_at: datetime | None,
) -> ReconLedgerRecord:
    """A decided proposal row as the executor wrote it before the adjudicator, onto the ledger."""
    acted_at = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    old_outcome = {
        'state': state,
        'acted_run_id': run_id,
        'acted_at': acted_at,
        'verdict': None,
        'reason_codes': [],
        'predicate_version': None,
        'canonical_id': None,
        'canonical_minted': False,
        'tagged_ids': [],
        'tag_failure_ids': [],
        'stripped_ids': [],
        'gate_task_id': None,
        'closure_codes': [],
    } | outcome_fields
    assert set(old_outcome) == PRE_ADJUDICATOR_OUTCOME_KEYS
    record = ReconLedgerRecord(
        project_id=world.project_id,
        record_kind=RECORD_KIND_CONSOLIDATION_PROPOSAL,
        task_id='',
        flag_type=topic,
        run_id=run_id,
        payload_json=json.dumps({
            'member_ids': list(member_ids),
            'category': CATEGORY,
            'claim': VALID_CLAIM,
            'rationale': RATIONALE,
            'seeded_from': None,
            'outcome': old_outcome,
        }),
        state=state,
        created_at=acted_at,
        expires_at=None if expires_at is None else expires_at.isoformat(),
    )
    await world.ledger.upsert(record)
    return record


#: The topic an old executed row consolidated, sharing no word with TOPIC.
EXECUTED_TOPIC = 'legacy-executed-lesson'


@REQUIRES_EXECUTOR
@pytest.mark.asyncio
async def test_a20_rows_written_before_the_adjudicator_decode_and_feed_no_memo(world):
    members = [*world.fake.seed_many(2), world.fake.seed(category='preferences_and_norms')]
    canonical = world.fake.seed(topic=EXECUTED_TOPIC, canonical=True)
    tagged = world.fake.seed_many(3, topic=EXECUTED_TOPIC)
    refused = await pre_adjudicator_row(
        world, topic=TOPIC, run_id='run-a20-old-refused', member_ids=members, state='refused',
        outcome_fields={'reason_codes': ['mixed_category']},
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    executed = await pre_adjudicator_row(
        world, topic=EXECUTED_TOPIC, run_id='run-a20-old-executed', member_ids=tagged,
        state='addressed',
        outcome_fields={
            'verdict': 'pass', 'predicate_version': '1', 'canonical_minted': True,
            'canonical_id': canonical, 'tagged_ids': tagged,
        },
        expires_at=None,
    )
    old_rows = [refused, executed]

    await world.cycle('run-a20', emit=[Emission(TOPIC, members)])

    for old in old_rows:
        stored = await world.row(old.flag_type, old.run_id)
        assert (stored.state, stored.payload_json) == (old.state, old.payload_json)
        decoded = outcome(stored)
        assert decoded.members_key is None
        assert decoded.kept_ids == ()
        assert dict(decoded.repaired) == {}
        assert decoded.reused_from is None
        assert decoded.adjudication_reused_from is None
        assert decoded.adjudication is None
    assert outcome(await world.row(EXECUTED_TOPIC, 'run-a20-old-executed')).executed is True
    row = await world.row(TOPIC, 'run-a20')
    assert row.state == 'refused'
    assert outcome(row).reason_codes == ('mixed_category',)
    assert outcome(row).reused_from is None
    assert _only(world.pending(REFUSED_CATEGORY), 'refusal record').severity == 'info'
