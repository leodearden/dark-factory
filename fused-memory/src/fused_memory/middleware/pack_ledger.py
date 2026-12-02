"""The packing sweep's ledger: plans/followup-packing-sweep-prd.md §4.3 and decision 10.

``pack_sweep.db`` records each sweep run per project, each judged proposal and the append-only
outcomes of every proposal. Every table keys on an AUTOINCREMENT id, so a ``sqlite_sequence`` row
proves the sweep has written here (INV-13). Every timestamp comes from the caller, so the sweep
and its tests share one clock. The sweep calls the ledger from ``asyncio.to_thread`` workers, so
each operation opens its own connection.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeInt, model_validator
from shared.followup_items import FollowupItem
from shared.sqlite_sync_base import apply_full_durability_pragmas_sync
from shared.task_statuses import TaskStatus

from fused_memory.middleware.curation_deferral import DeferReason
from fused_memory.middleware.curator_types import RewrittenTask
from fused_memory.middleware.followup_packing import PackExclusion, PackGenerator
from fused_memory.middleware.pack_judge import VerdictDegrade, VerdictKind
from fused_memory.utils.data_dir import dark_factory_data_dir

__all__ = [
    'LEDGER_FILENAME',
    'NOT_REJUDGED',
    'LedgeredProposal',
    'PackLedger',
    'PackMemberImage',
    'PackOutcome',
    'PackProposal',
    'PackRefusal',
    'PackStep',
    'PackStepKind',
    'ProposalState',
    'RunMode',
    'RunRecord',
    'RunStop',
    'RunTally',
    'SweepStop',
    'default_ledger_path',
]

LEDGER_FILENAME = 'pack_sweep.db'
_BUSY_TIMEOUT_MS = 5000
_TABLES = ('runs', 'proposals', 'outcomes')

RunMode = Literal['observe', 'enforce']


class SweepStop(StrEnum):
    """Why a run stopped early, for the stops the sweep owns; the curator pool's are DeferReason."""

    CURATOR_TICKETS_PENDING = 'curator-tickets-pending'
    CURATOR_UNAVAILABLE = 'curator-unavailable'
    JUDGE_CALL_CAP = 'judge-call-cap'
    STEP_FAILED = 'step-failed'


RunStop = DeferReason | SweepStop


def default_ledger_path() -> Path:
    return dark_factory_data_dir() / LEDGER_FILENAME


class RunTally(BaseModel):
    """What one finished run saw and did. ``exclusions`` counts held members by why they were kept out."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    held: NonNegativeInt
    candidates: NonNegativeInt
    reimaged: NonNegativeInt
    judged: NonNegativeInt
    proposed: NonNegativeInt
    rejected: NonNegativeInt
    applied: NonNegativeInt
    refused: NonNegativeInt
    exclusions: Mapping[PackExclusion, NonNegativeInt]
    stopped_reason: RunStop | None
    finished_at: AwareDatetime


class RunRecord(BaseModel):
    """One run as the ledger holds it; ``tally`` is None while the run has not finished."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: int
    project_id: str
    mode: RunMode
    started_at: AwareDatetime
    tally: RunTally | None


class ProposalState(StrEnum):
    """A proposal's state: the state of its latest outcome row."""

    PROPOSED = 'proposed'
    REJECTED = 'rejected'
    SPLIT = 'split'
    STALE = 'stale'
    REFUSED = 'refused'
    APPLIED = 'applied'
    PARTIAL = 'partial'
    UNDONE = 'undone'


#: A pack_key whose latest state is one of these is never judged again (decision 10). A stale
#: proposal the sweep cannot re-image, and a refused one, are judged afresh.
NOT_REJUDGED: Final = frozenset({
    ProposalState.PROPOSED,
    ProposalState.REJECTED,
    ProposalState.SPLIT,
    ProposalState.APPLIED,
    ProposalState.PARTIAL,
    ProposalState.UNDONE,
})
_UNDOABLE: Final = frozenset({ProposalState.APPLIED, ProposalState.PARTIAL})
_INITIAL_STATE: Final[Mapping[VerdictKind, ProposalState]] = MappingProxyType({
    'pack': ProposalState.PROPOSED,
    'reject': ProposalState.REJECTED,
    'split': ProposalState.SPLIT,
})


class PackRefusal(StrEnum):
    """Why applying a proposal was refused: the apply precondition that failed (P2 raises it)."""

    MEMBER_CHANGED = 'member_changed'
    MEMBER_NOT_HELD = 'member_not_held'
    MEMBER_CLAIMED = 'member_claimed'
    MEMBER_HAS_BRANCH = 'member_has_branch'
    MEMBER_HAS_PLAN = 'member_has_plan'
    MEMBER_NOT_PENDING = 'member_not_pending'
    MEMBER_HAS_LIVE_CHILDREN = 'member_has_live_children'
    DEPENDENCY_MISMATCH = 'dependency_mismatch'
    HOLDER = 'holder'
    DEDUPE_SKIPPED = 'dedupe_skipped'
    RIDER = 'rider'


class PackMemberImage(BaseModel):
    """A member as the proposal was judged against it: the precondition of applying it."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    task_id: int
    text_fp: str
    dependencies: tuple[int, ...]
    status: TaskStatus
    claimed: bool
    held: bool
    item_keys: tuple[str, ...]


PackStepKind = Literal['rewrite', 'cancel', 'promote']


class PackStep(BaseModel):
    """One store write an apply or undo attempted, and whether it took."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    step: PackStepKind
    task_id: int
    ok: bool
    error: str | None = None


class PackOutcome(BaseModel):
    """One append-only state change of a proposal."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    proposal_id: int
    state: ProposalState
    refused_reason: PackRefusal | None = None
    executed: tuple[PackStep, ...] = ()
    at: AwareDatetime

    @model_validator(mode='after')
    def _reason_only_when_refused(self) -> Self:
        if (self.refused_reason is None) == (self.state is ProposalState.REFUSED):
            raise ValueError(
                'refused_reason is set exactly when the state is refused; '
                f'got state {self.state.value!r} with refused_reason {self.refused_reason!r}'
            )
        return self


class PackProposal(BaseModel):
    """One judged pack, or one group of a split, as the sweep proposed it.

    ``rewrite`` and ``items`` are empty on a reject and on a split's parent row.
    ``survivor_preimage`` is written at apply.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: int
    project_id: str
    pack_key: str
    generator: PackGenerator
    key: str
    survivor_id: int
    members: tuple[PackMemberImage, ...]
    union_keys: tuple[str, ...]
    rewrite: RewrittenTask | None
    items: tuple[FollowupItem, ...]
    rider_decline_hints: tuple[tuple[int, str], ...]
    verdict: VerdictKind
    justification: str
    degraded: VerdictDegrade | None
    raw_output: str
    judge_model: str
    harness_version: str
    cost_usd: float
    survivor_preimage: Mapping[str, Any] | None = None
    mode_at_proposal: RunMode


class LedgeredProposal(BaseModel):
    """A recorded proposal with its id, the split it came from, and its latest state."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    proposal_id: int
    split_from: int | None
    state: ProposalState
    proposal: PackProposal


_SCALAR_FIELDS = (
    'run_id', 'project_id', 'pack_key', 'generator', 'key', 'survivor_id', 'verdict',
    'justification', 'degraded', 'raw_output', 'judge_model', 'harness_version', 'cost_usd',
    'mode_at_proposal',
)
_JSON_FIELDS = (
    'members', 'union_keys', 'rewrite', 'items', 'rider_decline_hints', 'survivor_preimage',
)
_PROPOSAL_COLUMNS = (*_SCALAR_FIELDS, *(f'{name}_json' for name in _JSON_FIELDS), 'split_from')
_INSERT_PROPOSAL = (
    f'INSERT INTO proposals ({", ".join(_PROPOSAL_COLUMNS)}) '
    f'VALUES ({", ".join("?" for _ in _PROPOSAL_COLUMNS)})'
)
# Every proposal joined to its latest outcome; the outcome row always exists (record_judgement).
_WITH_LATEST_OUTCOME = (
    'FROM proposals AS p JOIN outcomes AS o ON o.outcome_id = '
    '(SELECT MAX(outcome_id) FROM outcomes WHERE proposal_id = p.proposal_id)'
)
_LEDGERED_SELECT = f'SELECT p.*, o.state AS state {_WITH_LATEST_OUTCOME}'


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    held INTEGER,
    candidates INTEGER,
    reimaged INTEGER,
    judged INTEGER,
    proposed INTEGER,
    rejected INTEGER,
    applied INTEGER,
    refused INTEGER,
    exclusions_json TEXT,
    stopped_reason TEXT
);
CREATE INDEX IF NOT EXISTS runs_by_project ON runs (project_id, run_id);
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs (run_id),
    project_id TEXT NOT NULL,
    pack_key TEXT NOT NULL,
    generator TEXT NOT NULL,
    key TEXT NOT NULL,
    split_from INTEGER REFERENCES proposals (proposal_id),
    survivor_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    justification TEXT NOT NULL,
    degraded TEXT,
    judge_model TEXT NOT NULL,
    harness_version TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    mode_at_proposal TEXT NOT NULL,
    members_json TEXT NOT NULL,
    union_keys_json TEXT NOT NULL,
    rewrite_json TEXT,
    items_json TEXT NOT NULL,
    rider_decline_hints_json TEXT NOT NULL,
    survivor_preimage_json TEXT,
    raw_output TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS proposals_by_project ON proposals (project_id, proposal_id);
CREATE TABLE IF NOT EXISTS outcomes (
    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
    proposal_id INTEGER NOT NULL REFERENCES proposals (proposal_id),
    state TEXT NOT NULL,
    refused_reason TEXT,
    executed_json TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS outcomes_by_proposal ON outcomes (proposal_id, outcome_id);
"""


def _stored_time(moment: datetime) -> str:
    """*moment* as UTC ISO text of fixed width, so text order is time order."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f'a ledger timestamp must be timezone-aware; got {moment.isoformat()}')
    return moment.astimezone(UTC).isoformat(timespec='microseconds')


def _read_time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _json_or_null(value: object) -> str | None:
    return None if value is None else json.dumps(value)


def _loaded_or_none(text: str | None) -> object:
    return None if text is None else json.loads(text)


def _proposal_values(proposal: PackProposal, *, split_from: int | None) -> tuple[object, ...]:
    dumped = proposal.model_dump(mode='json')
    return (
        *(dumped[name] for name in _SCALAR_FIELDS),
        *(_json_or_null(dumped[name]) for name in _JSON_FIELDS),
        split_from,
    )


def _ledgered(row: sqlite3.Row) -> LedgeredProposal:
    fields = {
        **{name: row[name] for name in _SCALAR_FIELDS},
        **{name: _loaded_or_none(row[f'{name}_json']) for name in _JSON_FIELDS},
    }
    return LedgeredProposal(
        proposal_id=row['proposal_id'],
        split_from=row['split_from'],
        state=row['state'],
        proposal=PackProposal.model_validate(fields),
    )


def _member_ids(proposal: PackProposal) -> list[int]:
    return sorted(image.task_id for image in proposal.members)


def _require_judgement_shape(judged: PackProposal, groups: Sequence[PackProposal]) -> None:
    """A split carries its groups, nothing else does, and each group is a pack of its members."""
    if judged.verdict == 'split' and not groups:
        raise ValueError(
            f'a split carries at least one group; the split of {_member_ids(judged)} has none'
        )
    if judged.verdict != 'split' and groups:
        raise ValueError(
            f'only a split carries groups; got verdict {judged.verdict!r} with {len(groups)} group(s)'
        )
    parent_members = set(_member_ids(judged))
    for group in groups:
        if group.verdict != 'pack':
            raise ValueError(
                f"a split group's verdict is 'pack'; got {group.verdict!r} for {_member_ids(group)}"
            )
        strays = sorted(set(_member_ids(group)) - parent_members)
        if strays:
            raise ValueError(
                f'a split group holds only its parent\'s members; {strays} are not among '
                f'{sorted(parent_members)}'
            )
        if (group.run_id, group.project_id) != (judged.run_id, judged.project_id):
            raise ValueError(
                f'a split group belongs to its parent\'s run; got run {group.run_id} of '
                f'{group.project_id!r} under run {judged.run_id} of {judged.project_id!r}'
            )


def _require_same_pack_key(stored: PackProposal, images: Sequence[PackMemberImage]) -> None:
    def text_pairs(members: Sequence[PackMemberImage]) -> list[tuple[int, str]]:
        return sorted((image.task_id, image.text_fp) for image in members)

    if text_pairs(images) != text_pairs(stored.members):
        raise ValueError(
            f're-imaging keeps the pack_key {stored.pack_key}: the images must name the same '
            f'members with the same text; stored {text_pairs(stored.members)}, '
            f'given {text_pairs(images)}'
        )


def _insert_proposal(
    conn: sqlite3.Connection, proposal: PackProposal, *, split_from: int | None,
) -> int:
    return _inserted_id(conn.execute(
        _INSERT_PROPOSAL, _proposal_values(proposal, split_from=split_from),
    ))


def _insert_outcome(conn: sqlite3.Connection, outcome: PackOutcome) -> None:
    conn.execute(
        'INSERT INTO outcomes (proposal_id, state, refused_reason, executed_json, at) '
        'VALUES (?, ?, ?, ?, ?)',
        (
            outcome.proposal_id,
            outcome.state.value,
            None if outcome.refused_reason is None else outcome.refused_reason.value,
            json.dumps([step.model_dump(mode='json') for step in outcome.executed]),
            _stored_time(outcome.at),
        ),
    )


def _ledgered_by_id(conn: sqlite3.Connection, proposal_id: int) -> LedgeredProposal:
    row = conn.execute(f'{_LEDGERED_SELECT} WHERE p.proposal_id = ?', (proposal_id,)).fetchone()
    if row is None:
        raise ValueError(f'no proposal {proposal_id} in the ledger')
    return _ledgered(row)


def _run_record(row: sqlite3.Row) -> RunRecord:
    tally = None if row['finished_at'] is None else RunTally(
        held=row['held'],
        candidates=row['candidates'],
        reimaged=row['reimaged'],
        judged=row['judged'],
        proposed=row['proposed'],
        rejected=row['rejected'],
        applied=row['applied'],
        refused=row['refused'],
        exclusions=json.loads(row['exclusions_json']),
        stopped_reason=row['stopped_reason'],
        finished_at=_read_time(row['finished_at']),
    )
    return RunRecord(
        run_id=row['run_id'],
        project_id=row['project_id'],
        mode=row['mode'],
        started_at=_read_time(row['started_at']),
        tally=tally,
    )


class PackLedger:
    """The sweep's sqlite ledger at *db_path*, created with its parent directory on construction."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """One connection, one transaction: committed on success, rolled back on an exception."""
        conn = sqlite3.connect(self._db_path)
        try:
            apply_full_durability_pragmas_sync(conn, busy_timeout_ms=_BUSY_TIMEOUT_MS)
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def start_run(self, project_id: str, mode: RunMode, *, started_at: datetime) -> int:
        with self._connection() as conn:
            cursor = conn.execute(
                'INSERT INTO runs (project_id, mode, started_at) VALUES (?, ?, ?)',
                (project_id, mode, _stored_time(started_at)),
            )
        return _inserted_id(cursor)

    def finish_run(self, run_id: int, tally: RunTally) -> None:
        with self._connection() as conn:
            row = conn.execute('SELECT finished_at FROM runs WHERE run_id = ?', (run_id,)).fetchone()
            if row is None:
                raise ValueError(f'no run {run_id} to finish')
            if row['finished_at'] is not None:
                raise ValueError(f'run {run_id} already finished at {row["finished_at"]}')
            conn.execute(
                'UPDATE runs SET finished_at = ?, held = ?, candidates = ?, reimaged = ?, '
                'judged = ?, proposed = ?, rejected = ?, applied = ?, refused = ?, '
                'exclusions_json = ?, stopped_reason = ? WHERE run_id = ?',
                (
                    _stored_time(tally.finished_at),
                    tally.held,
                    tally.candidates,
                    tally.reimaged,
                    tally.judged,
                    tally.proposed,
                    tally.rejected,
                    tally.applied,
                    tally.refused,
                    json.dumps({str(reason): n for reason, n in sorted(tally.exclusions.items())}),
                    None if tally.stopped_reason is None else str(tally.stopped_reason),
                    run_id,
                ),
            )

    def runs(self, project_id: str) -> list[RunRecord]:
        """*project_id*'s runs, oldest first."""
        with self._connection() as conn:
            rows = conn.execute(
                'SELECT * FROM runs WHERE project_id = ? ORDER BY run_id', (project_id,),
            ).fetchall()
        return [_run_record(row) for row in rows]

    def last_run_started_at(self) -> datetime | None:
        """When the latest run of any project started, or None before the first run."""
        with self._connection() as conn:
            (latest,) = conn.execute('SELECT MAX(started_at) FROM runs').fetchone()
        return None if latest is None else _read_time(latest)

    def record_judgement(
        self, judged: PackProposal, groups: Sequence[PackProposal] = (), *, at: datetime,
    ) -> tuple[int, ...]:
        """Record one judged pack and, for a split, its groups, each with its initial outcome.

        One transaction: a split's parent never lands without its groups. Returns the judged
        row's id, then each group's in order.
        """
        _require_judgement_shape(judged, groups)
        with self._connection() as conn:
            parent_id = _insert_proposal(conn, judged, split_from=None)
            group_ids = tuple(
                _insert_proposal(conn, group, split_from=parent_id) for group in groups
            )
            for proposal_id, proposal in ((parent_id, judged), *zip(group_ids, groups, strict=True)):
                _insert_outcome(conn, PackOutcome(
                    proposal_id=proposal_id, state=_INITIAL_STATE[proposal.verdict], at=at,
                ))
        return (parent_id, *group_ids)

    def record_outcome(self, outcome: PackOutcome) -> None:
        with self._connection() as conn:
            _ledgered_by_id(conn, outcome.proposal_id)
            _insert_outcome(conn, outcome)

    def proposals(self, project_id: str) -> list[LedgeredProposal]:
        """*project_id*'s proposals, oldest first."""
        return self._ledgered_where('p.project_id = ?', (project_id,))

    def known_pack_keys(self, project_id: str) -> Mapping[str, ProposalState]:
        """Each pack_key of *project_id* to its latest proposal's state: the no-re-judge rule's input."""
        with self._connection() as conn:
            rows = conn.execute(
                f'SELECT p.pack_key, o.state {_WITH_LATEST_OUTCOME} '
                'WHERE p.project_id = ? ORDER BY p.proposal_id',
                (project_id,),
            ).fetchall()
        return {row['pack_key']: ProposalState(row['state']) for row in rows}

    def stale_proposals(self, project_id: str) -> list[LedgeredProposal]:
        return self._ledgered_where(
            'p.project_id = ? AND o.state = ?', (project_id, ProposalState.STALE.value),
        )

    def reimage(
        self, proposal_id: int, images: Sequence[PackMemberImage], *, at: datetime,
    ) -> None:
        """Re-propose a stale proposal against fresh *images* of the same members, unjudged."""
        with self._connection() as conn:
            stored = _ledgered_by_id(conn, proposal_id)
            if stored.state is not ProposalState.STALE:
                raise ValueError(
                    f'proposal {proposal_id} is {stored.state.value}; only a stale proposal is '
                    're-imaged'
                )
            _require_same_pack_key(stored.proposal, images)
            conn.execute(
                'UPDATE proposals SET members_json = ? WHERE proposal_id = ?',
                (json.dumps([image.model_dump(mode='json') for image in images]), proposal_id),
            )
            _insert_outcome(conn, PackOutcome(
                proposal_id=proposal_id, state=ProposalState.PROPOSED, at=at,
            ))

    def applicable(self, project_id: str, limit: int) -> list[LedgeredProposal]:
        """Proposed packs, split groups included, oldest first, at most *limit*."""
        return self._ledgered_where(
            "p.project_id = ? AND o.state = ? AND p.verdict = 'pack'",
            (project_id, ProposalState.PROPOSED.value),
            limit=limit,
        )

    def undo_target(self, proposal_id: int) -> LedgeredProposal:
        with self._connection() as conn:
            target = _ledgered_by_id(conn, proposal_id)
        if target.state not in _UNDOABLE:
            raise ValueError(
                f'proposal {proposal_id} is {target.state.value}; only an applied or partial '
                'proposal is undone'
            )
        return target

    def _ledgered_where(
        self, condition: str, params: tuple[object, ...], *, limit: int = -1,
    ) -> list[LedgeredProposal]:
        """Proposals matching *condition*, oldest first; a negative *limit* is sqlite's no limit."""
        query = f'{_LEDGERED_SELECT} WHERE {condition} ORDER BY p.proposal_id LIMIT ?'
        with self._connection() as conn:
            rows = conn.execute(query, (*params, limit)).fetchall()
        return [_ledgered(row) for row in rows]

    def producer_has_written(self) -> Mapping[str, bool]:
        """Per table, whether any row was ever inserted: ``sqlite_sequence``, never a row count."""
        with self._connection() as conn:
            written = {row['name'] for row in conn.execute('SELECT name FROM sqlite_sequence')}
        return {table: table in written for table in _TABLES}


def _inserted_id(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        raise RuntimeError('sqlite reported no rowid for an insert')
    return cursor.lastrowid
