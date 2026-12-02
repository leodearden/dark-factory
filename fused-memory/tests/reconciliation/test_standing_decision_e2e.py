"""η's end-to-end integration gate for the entity-standing-decision batch (task 2900).

PRD ``plans/stage1-entity-standing-decision-prd.md`` row η: *"Reify
'orchestrator' entity has an active listable row; one E2E run demonstrates
suppression stat + annotation + never-drop in the same cycle."* This module is
that gate, and nothing else: every mechanism it exercises — β's gated writer,
γ's Hook-A filter, δ's Hook-B annotation, α's ledger — ALREADY LANDED and is
green on this branch.

**A leg that passes on first write is therefore the EXPECTED signal, and is
itself the gate.** Manufacturing a RED phase here would mean breaking upstream
code in order to re-fix it. Conversely, a leg that comes up RED means a real
integration gap in β/γ/δ/ζ — it must be ESCALATED, not patched inside η, since
the fix would belong to a module this task does not own.

WHAT THIS ASSERTS THAT THE PER-LEG SUITES DO NOT
------------------------------------------------
``tests/test_stages.py::TestMemoryConsolidatorEntityStandingDecision`` owns
Hook A's per-leg assertions and ``tests/server/test_recon_report_hook_b.py``
owns Hook B's. Re-deriving either here would be a second maintenance site for
the same claims (SPOT). What neither owns is the CONJUNCTION, in one cycle, off
ONE row seeded through the BACKFILL'S OWN WRITE PATH — which is precisely the
claim η certifies: *the backfilled row drives both hooks*, not *a hand-seeded
row does*.

That claim is enforced rather than asserted: this module LOADS
``scripts/backfill_entity_standing_decision.py`` and drives its ``run_backfill``
to seed the fixture. Nothing about the migration — the authorization label, the
evidence set, its citation order, the project — is transcribed here, because a
transcribed copy would let the certified claim decay to "a hand-seeded row
does" while the suite stayed green.

The Hook-A leg is also genuinely new coverage rather than a restatement: γ's
own tests drive the STRONG (stamped) match, while the motivating incident's
flag carried no stamps at all and cited the entity uuid in free text. This gate
uses that FALLBACK shape, with ``graphiti_entity_conflation_unresolved`` — a
flag_type measured live on this entity — so γ's ``'conflat'`` family stem is
validated against real data instead of a synthetic string.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from _fm_helpers import load_script_module
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.models.reconciliation import StageId, StageReport, Watermark
from fused_memory.reconciliation import cli_stage_runner
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
from fused_memory.reconciliation.stages.base import BaseStage
from fused_memory.reconciliation.standing_decision_constants import (
    GROUNDS_STRUCTURAL_SIZE_CONFLATION,
    GROUNDS_TOKEN_FAMILIES,
    STANDING_DECISION_TTL_DAYS,
    STATE_ACTIVE,
)
from fused_memory.server.recon_report import ReconReportState
from reconciliation.consolidator_fixtures import make_consolidator, make_scope

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

#: The migration under certification. ``scripts/`` is not a package, so it is
#: loaded through the shared helper — the same module object
#: ``tests/test_backfill_entity_standing_decision.py`` holds.
_mod = load_script_module(
    Path(__file__).parents[2] / 'scripts' / 'backfill_entity_standing_decision.py',
    mod_name='backfill_entity_standing_decision',
)

PROJECT_ID = _mod.PROJECT_ID
AUTHORIZED_BY = _mod.AUTHORIZED_BY

#: reify's 'orchestrator' node — the entity ``b0057f3d`` decided about. Spelled
#: HERE rather than read from the script because the script deliberately pins
#: no copy of it: it DERIVES the entity from the fetched source record. This is
#: fixture data, not a transcription.
ENTITY_UUID = 'f02a32ea-0efd-4865-94b4-97a412d8ffda'
ENTITY_NAME = 'orchestrator'

#: The one other reify record on this entity the migration demotes (measured
#: 2026-09-13), and the kind it carries — the member of the script's
#: demoted-kinds allowlist that is not the source's. The unpack doubles as the
#: assertion that the allowlist still holds exactly those two.
CORRECTION_ID = 'baf8ca57-9f36-431b-a9b9-17c82fadd22d'
(CORRECTION_KIND,) = _mod.DEMOTED_AD_HOC_KINDS - {_mod.SOURCE_KIND}

#: The entity-scoped scroll the migration plans from. Two records, because the
#: selection PREDICATE is the unit suite's subject, not this gate's.
ENTITY_SCROLL = [
    {
        'id': _mod.SOURCE_MEMORY_ID,
        'metadata': {'kind': _mod.SOURCE_KIND, 'entity_uuid': ENTITY_UUID},
    },
    {
        'id': CORRECTION_ID,
        'metadata': {'kind': CORRECTION_KIND, 'entity_uuid': ENTITY_UUID},
    },
]

#: The provenance the row cites: the source, the demoted correction, the
#: prose-cited human-authored record and the opening escalation — BUILT by the
#: script's own planner off the scroll above, never listed by hand.
EVIDENCE_REFS = _mod.build_evidence_refs(
    _mod.select_evidence_only_targets(ENTITY_SCROLL, ENTITY_UUID)
)

#: The prose-cited record whose author is ``claude-interactive`` — exactly β's
#: arm-1 human-authorship predicate. Resolvable here, so the seeded row's
#: provenance would satisfy the evidence gate on its own merits even though the
#: migration takes the operator bypass.
(HUMAN_EVIDENCE_ID,) = _mod.HUMAN_EVIDENCE_MEMORY_IDS

#: β samples this at decision time; ζ's growth sweep later compares against it.
SEEDED_EDGE_COUNT = 11

#: A flag_type measured live on this entity, and the shape the motivating
#: incident actually travelled: no ``entity_uuid`` / ``grounds`` stamps, the
#: uuid present only in free text. γ matches it through the ``'conflat'`` stem
#: of :data:`GROUNDS_TOKEN_FAMILIES`.
FALLBACK_FLAG_TYPE = 'graphiti_entity_conflation_unresolved'


async def _resolve_reify_record(_project_id: str, memory_id: str) -> dict | None:
    """Stand in for the live reify mem0 records this run reads.

    One payload set serves both readers: the migration's own source fetch,
    which validates ``kind`` and derives the entity from ``entity_uuid``, and
    β's evidence resolution, which reads ``agent_id``.
    """
    if memory_id == _mod.SOURCE_MEMORY_ID:
        return {
            'id': memory_id,
            'metadata': {
                'kind': _mod.SOURCE_KIND,
                'entity_uuid': ENTITY_UUID,
                'agent_id': 'reconciliation-stage-1',
            },
        }
    if memory_id not in {ref['id'] for ref in EVIDENCE_REFS}:
        return None
    agent_id = (
        'claude-interactive'
        if memory_id == HUMAN_EVIDENCE_ID
        else 'reconciliation-stage-1'
    )
    return {'id': memory_id, 'metadata': {'agent_id': agent_id}}


def make_memory_service(ledger) -> AsyncMock:
    """A mem0/graphiti façade with *ledger* mounted, resolving the one entity."""
    service = AsyncMock()
    service.recon_ledger = ledger
    service.graphiti.get_valid_edges_for_node = AsyncMock(
        return_value=[{'uuid': f'edge-{n}'} for n in range(SEEDED_EDGE_COUNT)]
    )
    service.get_memory_by_id = AsyncMock(side_effect=_resolve_reify_record)
    service.get_memories_by_metadata = AsyncMock(return_value=list(ENTITY_SCROLL))
    service.update_memory = AsyncMock(return_value={'status': 'updated'})
    service.get_entity = AsyncMock(
        return_value={
            'nodes': [{'uuid': ENTITY_UUID, 'name': ENTITY_NAME}],
            'edges': [],
        }
    )
    return service


async def make_ledger(tmp_path, name: str = 'reconciliation.db') -> ReconLedgerStore:
    """A REAL initialized ``ReconLedgerStore`` on a fresh tmp db."""
    store = ReconLedgerStore(tmp_path / name)
    await store.initialize()
    return store


@pytest_asyncio.fixture
async def backfilled_decision(tmp_path):
    """The migration itself, RUN once against a real ledger: ``(ledger, service)``.

    ``run_backfill(service, ledger=ledger, apply=True)`` is the script's whole
    write leg — it fetches and validates the source, derives the entity, plans,
    and writes the row through β with its own authorization label and evidence.
    Seeding this way rather than re-spelling the β call is what lets the legs
    below claim "the BACKFILLED row drives both hooks": a hand-copied call would
    go on passing after the migration's label, evidence set or ordering changed,
    certifying a row the script no longer writes.

    ``main()``'s two run-wide refusals — the store-mutation probe and the
    live-target gate — are deliberately outside this path. They gate an
    operator's ``--apply``, not the write leg, and
    ``tests/test_backfill_entity_standing_decision.py`` is their home.
    """
    ledger = await make_ledger(tmp_path)
    service = make_memory_service(ledger)
    try:
        report = await _mod.run_backfill(service, ledger=ledger, apply=True)
        assert report['ledger'] == 'written', report
        yield ledger, service
    finally:
        await ledger.close()


class TestBackfilledRowIsActiveAndListable:
    """η's first signal: "Reify 'orchestrator' entity has an active listable row."

    Read through ``list_entity_standing_decisions(project_id, state=active)`` —
    the same API an operator would use, and the same one γ's Hook-A filter
    consumes — rather than by reaching into the store.
    """

    @pytest.mark.asyncio
    async def test_exactly_one_active_row_for_the_decided_entity(
        self, backfilled_decision
    ) -> None:
        ledger, _ = backfilled_decision
        rows = await ledger.list_entity_standing_decisions(
            PROJECT_ID, state=STATE_ACTIVE
        )
        assert len(rows) == 1
        assert rows[0].entity_uuid == ENTITY_UUID

    @pytest.mark.asyncio
    async def test_the_row_records_the_decided_grounds(
        self, backfilled_decision
    ) -> None:
        """α's PK-slot mapping puts ``grounds`` in ``flag_type``."""
        ledger, _ = backfilled_decision
        rows = await ledger.list_entity_standing_decisions(
            PROJECT_ID, state=STATE_ACTIVE
        )
        assert rows[0].flag_type == GROUNDS_STRUCTURAL_SIZE_CONFLATION

    @pytest.mark.asyncio
    async def test_the_row_expires_after_the_shared_ttl(
        self, backfilled_decision
    ) -> None:
        """A standing decision is a time-BOUNDED hold, not a permanent one."""
        ledger, _ = backfilled_decision
        row = (await ledger.list_entity_standing_decisions(PROJECT_ID))[0]
        span = datetime.fromisoformat(row.expires_at) - datetime.fromisoformat(
            row.created_at
        )
        assert span == timedelta(days=STANDING_DECISION_TTL_DAYS)

    @pytest.mark.asyncio
    async def test_the_row_carries_the_sampled_edge_count_fingerprint(
        self, backfilled_decision
    ) -> None:
        ledger, _ = backfilled_decision
        row = (await ledger.list_entity_standing_decisions(PROJECT_ID))[0]
        assert json.loads(row.payload_json)['edge_count_at_decision'] == (
            SEEDED_EDGE_COUNT
        )

    @pytest.mark.asyncio
    async def test_the_row_records_who_authorized_the_migration(
        self, backfilled_decision
    ) -> None:
        """The operator bypass leaves a trace: the row says on its face that a
        migration wrote it, not an LLM mid-cycle."""
        ledger, _ = backfilled_decision
        row = (await ledger.list_entity_standing_decisions(PROJECT_ID))[0]
        evidence = json.loads(row.payload_json)['evidence']
        assert AUTHORIZED_BY in [ref.get('authorized_by') for ref in evidence]

    @pytest.mark.asyncio
    async def test_the_grounds_carry_the_token_family_the_fallback_needs(
        self,
    ) -> None:
        """The fallback flag_type this gate uses is matched by a stem READ from
        γ's map, not assumed — so the leg below tests γ's real binding."""
        stems = GROUNDS_TOKEN_FAMILIES[GROUNDS_STRUCTURAL_SIZE_CONFLATION]
        assert any(stem in FALLBACK_FLAG_TYPE for stem in stems)



# ---------------------------------------------------------------------------
# The conjunction: one row, one cycle, both hooks
# ---------------------------------------------------------------------------


def make_fallback_flag() -> dict:
    """The shape the motivating incident actually travelled.

    NO ``entity_uuid`` / ``grounds`` stamps — the entity is named only inside
    free-text prose — so γ can reach it solely through its FALLBACK arm: sole
    cited uuid + a ``flag_type`` in the grounds' token family.
    """
    return {
        'task_id': '2867',
        'flag_type': FALLBACK_FLAG_TYPE,
        'description': (
            f'the {ENTITY_NAME} entity ({ENTITY_UUID}) has accumulated facts '
            'spanning several concerns and should probably be split'
        ),
    }


def make_unrelated_flag() -> dict:
    """A flag no standing decision touches — the control."""
    return {'task_id': '99', 'flag_type': 'missing_deliverable'}


def make_base_report(items_flagged: list[dict]) -> StageReport:
    """The StageReport ``BaseStage.run`` is patched to hand back."""
    now = datetime.now(UTC)
    return StageReport(
        stage=StageId.memory_consolidator,
        started_at=now,
        completed_at=now,
        items_flagged=items_flagged,
        stats={},
        llm_calls=1,
        tokens_used=100,
    )


async def run_one_cycle(ledger, items_flagged: list[dict]) -> tuple[StageReport, list]:
    """Drive ONE REAL ``MemoryConsolidator.run()`` over *items_flagged*.

    Returns ``(report, dedup_seen)`` — the second being what the ``dedup_flags``
    spy observed, which is how the leg proves suppression happened BEFORE dedup
    rather than after it (no marker churn for a flag the decision already
    adjudicated).

    Driving the real stage rather than calling ``filter_entity_standing_decisions``
    directly is the point: the gate must observe the WIRED stat and the wired
    ordering, not the filter's return value in isolation.
    """
    stage = make_consolidator('/proj')
    stage.scope = make_scope(PROJECT_ID, '/proj')
    stage.memory.recon_ledger = ledger

    dedup_seen: list = []

    async def _dedup_spy(**kwargs):
        dedup_seen.append(list(kwargs.get('flags', [])))
        return kwargs.get('flags', [])

    module = 'fused_memory.reconciliation.stage1_flag_chain'
    with (
        patch.object(
            BaseStage, 'run', new=AsyncMock(return_value=make_base_report(items_flagged))
        ),
        patch(f'{module}.dedup_flags', new=_dedup_spy),
        patch(
            f'{module}.filter_false_absence_flags',
            new=AsyncMock(side_effect=lambda taskmaster, project_root, flags: flags),
        ),
        patch(f'{module}.acknowledge_resolved_flags', new=AsyncMock(return_value=0)),
    ):
        report = await stage.run(
            events=[],
            watermark=Watermark(project_id=PROJECT_ID),
            prior_reports=[],
            run_id='run-eta-e2e',
        )
    return report, dedup_seen


def state_with_finding(service) -> tuple[ReconReportState, str, str]:
    """One started report plus one actionable finding: ``(state, run_id, id)``."""
    state = ReconReportState(ttl_seconds=300, clock=lambda: 0.0, memory_service=service)
    run_id = 'run-eta-e2e'
    state.start_report(run_id=run_id, stage='reconciler', project_id=PROJECT_ID)
    result = state.add_finding(
        run_id=run_id,
        severity='moderate',
        category='systemic_pattern',
        description=f'{ENTITY_NAME} looks conflated',
        suggested_action='split it',
        actionable=True,
        task_id='2867',
        flag_type=FALLBACK_FLAG_TYPE,
    )
    return state, run_id, result['finding_id']


class TestOneCycleSuppressesAndAnnotates:
    """η's conjunction, off the ONE backfilled row, in one test body.

    (A) a fallback-shape flag naming the entity is SUPPRESSED at Hook A and the
    stat counts it; (B) a finding citing the same entity is ANNOTATED at Hook B
    in both projections. Neither half is meaningful alone: the PRD's claim is
    that a single row drives both, in the same cycle.
    """

    @pytest.mark.asyncio
    async def test_the_backfilled_row_drives_both_hooks_in_one_cycle(
        self, backfilled_decision
    ) -> None:
        ledger, service = backfilled_decision
        fallback, unrelated = make_fallback_flag(), make_unrelated_flag()

        # --- (A) Hook A: one real Stage-1 cycle -----------------------------
        report, dedup_seen = await run_one_cycle(ledger, [fallback, unrelated])

        assert report.stats['entity_standing_decision_suppressed'] == 1
        assert fallback not in (report.items_flagged or [])
        assert unrelated in (report.items_flagged or [])
        # Suppressed BEFORE dedup_flags — the flag never reached it, so no
        # recurrence marker churned for a complaint already adjudicated.
        assert len(dedup_seen) == 1
        assert fallback not in dedup_seen[0]
        assert unrelated in dedup_seen[0]

        # --- (B) Hook B: same ledger, same entity ---------------------------
        state, run_id, finding_id = state_with_finding(service)
        citation = await state.cite_entity(run_id, finding_id, ENTITY_NAME)

        assert citation['entity_uuid'] == ENTITY_UUID
        annotation = citation['standing_decision']
        assert set(annotation) >= {
            'standing_decision_id',
            'grounds',
            'decided_at',
            'summary',
        }
        assert annotation['grounds'] == GROUNDS_STRUCTURAL_SIZE_CONFLATION

        expected_id = f'{ENTITY_UUID}:{GROUNDS_STRUCTURAL_SIZE_CONFLATION}'
        assert annotation['standing_decision_id'] == expected_id

        # BOTH projections carry it: `get_findings_for_run` is the task-1966
        # channel Stage 2 polls, `get_assembled_report` is the primary report.
        raw = state.get_findings_for_run(run_id)
        assert [f['standing_decision_id'] for f in raw] == [expected_id]
        assembled = state.get_assembled_report(run_id, 'reconciler')
        assert assembled is not None, 'get_assembled_report returned None'
        assert [
            f['standing_decision_id'] for f in assembled['flagged_items']
        ] == [expected_id]


# ---------------------------------------------------------------------------
# Never-drop: the SAME entity, with and without an active decision
# ---------------------------------------------------------------------------


class TestNeverDropsAFinding:
    """PRD boundary row 7 — "same cycle ± active decision".

    A standing decision changes what a finding SAYS, never whether it EXISTS.
    δ's own never-drop test compares two DIFFERENT entities (one decided, one
    not); comparing the SAME entity ± an active row is the stricter reading and
    rules out a per-entity confound that the two-entity comparison cannot: here
    the entity, its name, the finding and the citation are byte-identical
    across both runs, so the annotation is the ONLY thing that can differ.
    """

    @staticmethod
    async def _cite(service) -> tuple[dict, list[dict]]:
        """Run the identical finding flow once: ``(citation, findings)``."""
        state, run_id, finding_id = state_with_finding(service)
        citation = await state.cite_entity(run_id, finding_id, ENTITY_NAME)
        return citation, state.get_findings_for_run(run_id)

    @pytest.mark.asyncio
    async def test_the_finding_survives_either_way(
        self, backfilled_decision, tmp_path
    ) -> None:
        decided_ledger, decided_service = backfilled_decision
        undecided_ledger = await make_ledger(tmp_path, name='undecided.db')
        try:
            # The two ledgers really do differ — otherwise "identical counts"
            # would be comparing a decision against itself.
            assert await undecided_ledger.list_entity_standing_decisions(
                PROJECT_ID
            ) == []
            assert len(
                await decided_ledger.list_entity_standing_decisions(PROJECT_ID)
            ) == 1

            decided_citation, decided_findings = await self._cite(decided_service)
            undecided_citation, undecided_findings = await self._cite(
                make_memory_service(undecided_ledger)
            )
        finally:
            await undecided_ledger.close()

        # NEVER-DROP: the same count of findings reaches the channel Stage 2
        # polls, whether or not the cited entity is under a standing decision.
        assert len(decided_findings) == len(undecided_findings) == 1

        # The citation contract is intact on both sides.
        assert decided_citation['entity_uuid'] == undecided_citation['entity_uuid']
        assert decided_citation['canonical_name'] == (
            undecided_citation['canonical_name']
        )

        # ...and the ANNOTATION is the only difference.
        expected_id = f'{ENTITY_UUID}:{GROUNDS_STRUCTURAL_SIZE_CONFLATION}'
        assert decided_findings[0]['standing_decision_id'] == expected_id
        assert undecided_findings[0]['standing_decision_id'] is None
        assert 'standing_decision' in decided_citation
        assert 'standing_decision' not in undecided_citation


# ---------------------------------------------------------------------------
# Tool visibility: who may author a standing decision at all
# ---------------------------------------------------------------------------


class TestOnlyStage2MayAuthorAStandingDecision:
    """PRD boundary row 14, closing η's frame.

    β's ``TestStandingDecisionDisallowList`` stays the UNIT-level home of this
    claim; the decompose-time capability manifest binds the row to η as well
    ("η asserts both disallow-list entries"), so the overlap is deliberate,
    bounded to one test over three constant lookups, and recorded here so a
    reviewer does not read it as an oversight.

    It belongs in the E2E gate because it is the frame every other leg assumes:
    a row can only reach the ledger through a stage authorized to write one.
    """

    TOOL = 'mcp__recon-report__write_entity_standing_decision'

    def test_stage_1_may_not_author_one(self) -> None:
        """Stage 1 RAISES the flags a decision suppresses — letting it write its
        own suppression would close the loop on itself."""
        assert self.TOOL in cli_stage_runner.STAGE1_DISALLOWED

    def test_stage_3_may_not_author_one(self) -> None:
        """Stage 3 is read-only."""
        assert self.TOOL in cli_stage_runner.STAGE3_DISALLOWED

    def test_stage_2_is_the_sole_authoring_stage(self) -> None:
        assert self.TOOL not in cli_stage_runner.STAGE2_DISALLOWED
