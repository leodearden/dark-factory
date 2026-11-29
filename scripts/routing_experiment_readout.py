#!/usr/bin/env python3
"""Read a routing split experiment out of every project ledger, and check an A/A split.

Contract: plans/routing-experiment-substrate-prd.md §"The readout (β)". Strictly
read-only: every store is opened with a ``mode=ro`` URI.

Exit codes of the metric readout (and of --aa):
  0  report printed
  1  --aa: a headline metric's |observed arm difference| exceeds its null p99
  2  usage error (argparse)
  3  nothing was read: no root resolved, or no root's runs.db was readable
  4  unproven: an --expect-rule id is absent from the window, --subset has no
     plan-shape producer row, --key x_routing_exp2_arm_key finds no stamped
     task, or an --aa headline metric has too few eligible tasks in an arm

--throughput is a separate mode with its own options (``--throughput --help``):
landed-per-dollar by arm over a first-dispatch cohort, computed by
routing_throughput.py. It prints three ruled tables and ends with one JSON
line. Its exit codes:
  0  report printed
  2  usage error (argparse)
  3  COMPLIANCE FAILURE: a treated task was dispatched at the control effort
  4  unproven: no routing_decision carries --rule-prefix, so since is unknown
  5  a runs.db, its landing datum or main's git history could not be read
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from operator import itemgetter
from pathlib import Path
from statistics import NormalDist
from typing import Protocol, TypeVar

import _checkout as _checkout
from _task_db_scan import UNREADABLE_STORE_ERRORS, decode_metadata
from routing_throughput import (
    BLOCKED_OUTCOMES,
    ThroughputOptions,
    ThroughputUnavailable,
    Unavailable,
    summary_record,
    throughput_report,
)
from routing_throughput import render_text as render_throughput_text
from shared.project_layout import (
    KNOWN_PROJECT_ROOTS_ENV,
    default_project_root,
    known_project_roots,
    runs_db,
    tasks_db,
)
from shared.routing_exp2_metadata import ARM_KEY_METADATA_KEY, COMPLEXITY_HINT_METADATA_KEY
from shared.routing_split import split_bucket
from shared.sqlite_readonly import connect_readonly
from shared.tasks_db_readonly import TaskDbUnreadable, connect_ro
from split_resampling import null_cuts, permuted_arms
from systemd_unit_environment import SystemdUnanswered, UnitNotLoaded, inspect_unit

EXIT_OK = 0  # report printed
EXIT_AA_SKEWED = 1  # --aa: a headline metric's |diff| exceeds its null p99
EXIT_NOTHING_READ = 3  # no root resolved, or no runs.db readable
EXIT_UNPROVEN = 4  # a producer or eligibility precondition of the claim is unmet
EXIT_COMPLIANCE_FAILURE = 3  # --throughput: a treated task dispatched at the control effort
EXIT_UNREADABLE = 5  # --throughput: a runs.db, landing datum or git history unreadable

DEFAULT_SEED = 20261103  # seat N's prototype seed
DEFAULT_RESAMPLES = 4000  # the PRD's A/A null size

FUSED_MEMORY_UNIT = 'fused-memory.service'
_UNIT_READ_TIMEOUT_SECS = 10.0


class RootSource(Enum):
    """Which source named the roots a report was computed over."""

    CLI = '--roots'
    ENVIRONMENT = KNOWN_PROJECT_ROOTS_ENV
    UNIT = f'{FUSED_MEMORY_UNIT} Environment'
    NONE = 'no source'


@dataclass(frozen=True)
class RootSelection:
    """The roots to read; *unit_problem* says why the unit fallback was tried and not read."""

    roots: tuple[Path, ...]
    source: RootSource
    unit_problem: str | None = None


@dataclass(frozen=True)
class UnitUnread:
    """The installed fused-memory unit's Environment= could not be read; *reason* says why."""

    reason: str


UnitRead = Mapping[str, str] | UnitUnread


class KeyKind(Enum):
    """The stable key a task's arm is computed from."""

    TASK_ID = 'task_id'
    EXP2_ARM_KEY = ARM_KEY_METADATA_KEY


class Subset(Enum):
    ALL = 'all'
    EXACT_3_MODULES = 'exact-3-modules'


@dataclass(frozen=True)
class Window:
    """The half-open interval [start, end) a report reads, both bounds in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if not self.start < self.end:
            raise ValueError(
                f'window start {self.start.isoformat()} is not before its end {self.end.isoformat()}'
            )

    @classmethod
    def trailing(cls, end: datetime, days: int) -> Window:
        return cls(end - timedelta(days=days), end)

    def sql_bounds(self) -> tuple[str, str]:
        """The bounds as the ISO-8601 UTC text the ledgers store, for TEXT comparison."""
        return self.start.isoformat(), self.end.isoformat()


def _roots_listed(text: str) -> tuple[Path, ...]:
    return known_project_roots({KNOWN_PROJECT_ROOTS_ENV: text})


def _distinct(roots: Iterable[Path]) -> tuple[Path, ...]:
    """*roots* less any that resolves to an earlier one, first spelling kept: one project, one read."""
    seen: set[Path] = set()
    distinct: list[Path] = []
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            distinct.append(root)
    return tuple(distinct)


def resolve_roots(
    cli_roots: str | None,
    environ: Mapping[str, str],
    unit_environment: Callable[[], UnitRead],
) -> RootSelection:
    """The distinct roots to read: --roots, else the environment, else the installed fused-memory unit.

    There is deliberately no default-project-root fallback: reading dark-factory
    alone would certify only the null-contrast project.
    """
    if cli_roots is not None:
        return RootSelection(_distinct(_roots_listed(cli_roots)), RootSource.CLI)
    from_environment = _distinct(known_project_roots(environ))
    if from_environment:
        return RootSelection(from_environment, RootSource.ENVIRONMENT)
    unit = unit_environment()
    if isinstance(unit, UnitUnread):
        return RootSelection((), RootSource.NONE, unit_problem=unit.reason)
    from_unit = _distinct(known_project_roots(unit))
    if from_unit:
        return RootSelection(from_unit, RootSource.UNIT)
    return RootSelection((), RootSource.NONE)


def read_fused_memory_unit_environment() -> UnitRead:
    """The installed fused-memory unit's Environment= assignments, as systemd reports them over D-Bus."""
    try:
        return inspect_unit(FUSED_MEMORY_UNIT, timeout_secs=_UNIT_READ_TIMEOUT_SECS).assignments
    except SystemdUnanswered as refusal:
        return UnitUnread(f'{shlex.join(refusal.argv)}: {refusal.detail}')
    except UnitNotLoaded as refusal:
        return UnitUnread(str(refusal))


# The large-plan rule ids: orchestrator/src/orchestrator/defaults.yaml routing.rules,
# plus experiment 1's large-plan-modules-4 (plans/routing-experiment-substrate-prd.md
# §"Experiment 1"). Matched by membership, never by prefix.
LARGE_PLAN_RULE_IDS = frozenset({'large-plan-steps', 'large-plan-modules', 'large-plan-modules-4'})
LANDED_OUTCOME = 'done'
IMPLEMENTER_ROLE = 'implementer'
_MS_PER_MINUTE = 60_000

_ROUTING_DECISION = 'routing_decision'
_WORKFLOW_VERIFY = 'workflow_verify'
_MERGE_VERIFY = 'merge_verify'
_REVIEW_COMPLETED = 'review_completed'
_READ_EVENT_TYPES = (_ROUTING_DECISION, _WORKFLOW_VERIFY, _MERGE_VERIFY, _REVIEW_COMPLETED)


@dataclass(frozen=True)
class TaskRecord:
    """One task of the population: its arm and every per-task metric input."""

    project: str
    task_id: str
    key: str
    bucket: int
    implementer_models: frozenset[str]
    plan_steps: int | None
    plan_modules: int | None
    large_plan_rule_fired: bool
    complexity: str | None
    curator_complexity_hint: str | None
    exp2_arm_key: str | None
    final_outcome: str
    blocked_or_escalated: bool
    max_review_cycles: int
    max_execute_iterations: int
    cost_usd: float
    workflow_verify_minutes: float | None
    merge_verify_minutes: float | None
    reviewer_blocking_count: float | None


@dataclass(frozen=True)
class ProducerEvidence:
    """Whether the producers the metrics depend on wrote anything in the window."""

    rule_id_counts: dict[str, int] = field(default_factory=dict)
    plan_shape_decisions: int = 0
    hinted_tasks: int = 0
    arm_keyed_tasks: int = 0
    unmeasured_verify_rows: int = 0

    @classmethod
    def combined(cls, parts: Iterable[ProducerEvidence]) -> ProducerEvidence:
        parts = tuple(parts)
        rule_ids: Counter[str] = Counter()
        for part in parts:
            rule_ids.update(part.rule_id_counts)
        return cls(
            dict(sorted(rule_ids.items())),
            sum(part.plan_shape_decisions for part in parts),
            sum(part.hinted_tasks for part in parts),
            sum(part.arm_keyed_tasks for part in parts),
            sum(part.unmeasured_verify_rows for part in parts),
        )


@dataclass(frozen=True)
class RootStatus:
    """What happened to one root's stores; a problem is a human-readable reason, None when read."""

    root: Path
    project: str
    runs_db_problem: str | None = None
    tasks_db_problem: str | None = None

    @property
    def read(self) -> bool:
        return self.runs_db_problem is None


@dataclass(frozen=True)
class FleetLoad:
    records: tuple[TaskRecord, ...]
    roots: tuple[RootStatus, ...]
    evidence: ProducerEvidence
    exclusions: dict[str, int] = field(default_factory=dict)

    @classmethod
    def combined(cls, parts: Iterable[FleetLoad]) -> FleetLoad:
        parts = tuple(parts)
        exclusions: Counter[str] = Counter()
        for part in parts:
            exclusions.update(part.exclusions)
        return cls(
            tuple(record for part in parts for record in part.records),
            tuple(status for part in parts for status in part.roots),
            ProducerEvidence.combined(part.evidence for part in parts),
            dict(sorted(exclusions.items())),
        )


@dataclass(frozen=True)
class _Result:
    outcome: str
    review_cycles: int
    execute_iterations: int


@dataclass(frozen=True)
class _Invocation:
    role: str
    model: str
    cost_usd: float


@dataclass(frozen=True)
class _Event:
    event_type: str
    role: str | None
    data: dict


@dataclass(frozen=True)
class _TaskLedger:
    """One population task's in-window rows from runs.db."""

    results: tuple[_Result, ...]
    invocations: tuple[_Invocation, ...]
    events: tuple[_Event, ...]

    def payloads(self, event_type: str) -> list[dict]:
        return [event.data for event in self.events if event.event_type == event_type]

    def decisions(self) -> list[_Event]:
        return [event for event in self.events if event.event_type == _ROUTING_DECISION]


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _population(conn: sqlite3.Connection, window: Window) -> dict[str, list[_Result]]:
    population: dict[str, list[_Result]] = defaultdict(list)
    rows = conn.execute(
        'SELECT task_id, outcome, review_cycles, execute_iterations FROM task_results '
        'WHERE completed_at >= ? AND completed_at < ? ORDER BY task_id, completed_at, rowid',
        window.sql_bounds(),
    )
    for task_id, outcome, review_cycles, execute_iterations in rows:
        population[task_id].append(_Result(outcome, review_cycles or 0, execute_iterations or 0))
    return population


def _invocations(conn: sqlite3.Connection, window: Window) -> dict[str, list[_Invocation]]:
    invocations: dict[str, list[_Invocation]] = defaultdict(list)
    rows = conn.execute(
        'SELECT task_id, role, model, cost_usd FROM invocations '
        'WHERE started_at >= ? AND started_at < ? AND task_id IS NOT NULL',
        window.sql_bounds(),
    )
    for task_id, role, model, cost_usd in rows:
        invocations[task_id].append(_Invocation(role, model, cost_usd or 0.0))
    return invocations


def _events(conn: sqlite3.Connection, window: Window) -> dict[str, list[_Event]]:
    events: dict[str, list[_Event]] = defaultdict(list)
    placeholders = ', '.join('?' for _ in _READ_EVENT_TYPES)
    rows = conn.execute(
        'SELECT task_id, event_type, role, data FROM events '
        f'WHERE timestamp >= ? AND timestamp < ? AND event_type IN ({placeholders}) '
        'AND task_id IS NOT NULL ORDER BY id',
        (*window.sql_bounds(), *_READ_EVENT_TYPES),
    )
    for task_id, event_type, role, data in rows:
        events[task_id].append(_Event(event_type, role, decode_metadata(data)))
    return events


def _task_metadata(path: Path) -> dict[str, dict]:
    with closing(connect_ro(path)) as conn:
        rows = conn.execute("SELECT id, metadata FROM tasks WHERE tag = 'master'")
        return {str(task_id): decode_metadata(metadata) for task_id, metadata in rows}


def _store_problem(store: str, exc: Exception) -> str:
    if isinstance(exc, TaskDbUnreadable):
        return f'{store} {exc.reason.value}'
    return f'{store} unreadable: {exc}'


def _measured_nothing(payload: dict, name: str) -> bool:
    """Whether *payload* carries *name* as an explicit null: its producer measured nothing.

    A merge_request verified_green vouch writes ``duration_ms: None``
    (orchestrator/src/orchestrator/verify_evidence.py::workflow_verify_event_data
    writes None whenever it has no verify result).
    """
    return name in payload and payload[name] is None


def _summed_payload_field(payloads: Sequence[dict], name: str, divisor: float = 1.0) -> float | None:
    """The sum of *name* over *payloads* divided by *divisor*; 0.0 for none.

    The one field-presence rule. A payload that measured nothing adds 0. A
    payload lacking the key was written before its producer carried the field,
    and any other non-number is malformed: either makes the metric unknown for
    the task (None), rather than silently low.
    """
    numbers: list[float] = []
    for payload in payloads:
        if _measured_nothing(payload, name):
            continue
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        numbers.append(value)
    return math.fsum(numbers) / divisor


def _carries_plan_shape(decision: _Event) -> bool:
    return (
        decision.role == IMPLEMENTER_ROLE
        and _integer(decision.data.get('plan_steps')) is not None
        and _integer(decision.data.get('plan_modules')) is not None
    )


def _plan_shape(decisions: Sequence[_Event]) -> tuple[int | None, int | None]:
    """The earliest implementer decision's plan shape: the one the resolver chose its model by."""
    for decision in decisions:
        if _carries_plan_shape(decision):
            return _integer(decision.data['plan_steps']), _integer(decision.data['plan_modules'])
    return None, None


def _exp2_arm_key(metadata: Mapping[str, object]) -> str | None:
    """The create-time candidate_key the curator stamped: experiment 2's arm was drawn from it."""
    return _text(metadata.get(ARM_KEY_METADATA_KEY))


def _record(
    project: str, task_id: str, key: str, bucket: int, ledger: _TaskLedger,
    metadata: Mapping[str, object],
) -> TaskRecord:
    decisions = ledger.decisions()
    plan_steps, plan_modules = _plan_shape(decisions)
    return TaskRecord(
        project=project,
        task_id=task_id,
        key=key,
        bucket=bucket,
        implementer_models=frozenset(
            invocation.model for invocation in ledger.invocations
            if invocation.role == IMPLEMENTER_ROLE
        ),
        plan_steps=plan_steps,
        plan_modules=plan_modules,
        large_plan_rule_fired=any(
            _text(decision.data.get('rule_id')) in LARGE_PLAN_RULE_IDS for decision in decisions
        ),
        complexity=_text(metadata.get('complexity')),
        curator_complexity_hint=_text(metadata.get(COMPLEXITY_HINT_METADATA_KEY)),
        exp2_arm_key=_exp2_arm_key(metadata),
        final_outcome=ledger.results[-1].outcome,
        blocked_or_escalated=any(result.outcome in BLOCKED_OUTCOMES for result in ledger.results),
        max_review_cycles=max(result.review_cycles for result in ledger.results),
        max_execute_iterations=max(result.execute_iterations for result in ledger.results),
        cost_usd=math.fsum(invocation.cost_usd for invocation in ledger.invocations),
        workflow_verify_minutes=_summed_payload_field(
            ledger.payloads(_WORKFLOW_VERIFY), 'duration_ms', _MS_PER_MINUTE
        ),
        merge_verify_minutes=_summed_payload_field(
            ledger.payloads(_MERGE_VERIFY), 'duration_ms', _MS_PER_MINUTE
        ),
        reviewer_blocking_count=_summed_payload_field(
            ledger.payloads(_REVIEW_COMPLETED), 'blocking_count'
        ),
    )


def _evidence(
    events: Mapping[str, Sequence[_Event]], records: Sequence[TaskRecord],
) -> ProducerEvidence:
    every_event = [event for task_events in events.values() for event in task_events]
    decisions = [event for event in every_event if event.event_type == _ROUTING_DECISION]
    rule_ids = Counter(
        rule_id for decision in decisions
        if (rule_id := _text(decision.data.get('rule_id'))) is not None
    )
    return ProducerEvidence(
        rule_id_counts=dict(sorted(rule_ids.items())),
        plan_shape_decisions=sum(1 for decision in decisions if _carries_plan_shape(decision)),
        hinted_tasks=sum(1 for record in records if record.curator_complexity_hint is not None),
        arm_keyed_tasks=sum(1 for record in records if record.exp2_arm_key is not None),
        unmeasured_verify_rows=sum(
            1 for event in every_event
            if event.event_type == _WORKFLOW_VERIFY and _measured_nothing(event.data, 'duration_ms')
        ),
    )


def _read_task_metadata(root: Path) -> tuple[dict[str, dict], str | None]:
    try:
        return _task_metadata(tasks_db(root)), None
    except UNREADABLE_STORE_ERRORS as exc:
        return {}, _store_problem('tasks.db', exc)


def _read_runs_db(
    path: Path, window: Window,
) -> tuple[dict[str, _TaskLedger], dict[str, list[_Event]]]:
    """Each population task's ledger, and every in-window event by task (for producer evidence)."""
    with closing(connect_readonly(path)) as conn:
        population = _population(conn, window)
        invocations = _invocations(conn, window)
        events = _events(conn, window)
    ledgers = {
        task_id: _TaskLedger(
            tuple(results), tuple(invocations.get(task_id, ())), tuple(events.get(task_id, ()))
        )
        for task_id, results in population.items()
    }
    return ledgers, events


def _split_key(task_id: str, metadata: Mapping[str, object], kind: KeyKind) -> str | None:
    """The key *kind* names, never the live tasks.candidate_key column, which drifts.

    fused-memory/src/fused_memory/backends/sqlite_task_backend.py::SqliteTaskBackend.update_task
    recomputes that column from the current title and metadata.files on every write.
    """
    if kind is KeyKind.TASK_ID:
        return task_id
    return _exp2_arm_key(metadata)


def _keyed_records(
    project: str,
    ledgers: Mapping[str, _TaskLedger],
    task_metadata: Mapping[str, Mapping[str, object]],
    salt: str,
    buckets: int,
    kind: KeyKind,
) -> tuple[tuple[TaskRecord, ...], dict[str, int]]:
    records: list[TaskRecord] = []
    exclusions: Counter[str] = Counter()
    for task_id, ledger in ledgers.items():
        metadata = task_metadata.get(task_id, {})
        key = _split_key(task_id, metadata, kind)
        if key is None:
            exclusions[f'no {kind.value}'] += 1
            continue
        bucket = split_bucket(salt, key, buckets)
        records.append(_record(project, task_id, key, bucket, ledger, metadata))
    return tuple(records), dict(exclusions)


def _skipped(root: Path, project: str, problem: str) -> FleetLoad:
    return FleetLoad((), (RootStatus(root, project, runs_db_problem=problem),), ProducerEvidence())


def load_project(
    root: Path, project: str, window: Window, salt: str, buckets: int, key: KeyKind,
) -> FleetLoad:
    """One root's population records, read status, producer evidence and exclusions, labelled *project*."""
    runs_path = runs_db(root)
    if not runs_path.is_file():
        return _skipped(root, project, 'runs.db absent')
    try:
        ledgers, events = _read_runs_db(runs_path, window)
    except UNREADABLE_STORE_ERRORS as exc:
        return _skipped(root, project, _store_problem('runs.db', exc))
    task_metadata, tasks_db_problem = _read_task_metadata(root)
    records, exclusions = _keyed_records(project, ledgers, task_metadata, salt, buckets, key)
    return FleetLoad(
        records,
        (RootStatus(root, project, tasks_db_problem=tasks_db_problem),),
        _evidence(events, records),
        exclusions,
    )


def project_labels(roots: Sequence[Path]) -> dict[Path, str]:
    """Each root's project label: its basename, or its full path when another root shares that name."""
    names = Counter(root.name for root in roots)
    return {root: root.name if names[root.name] == 1 else str(root) for root in roots}


def load_fleet(
    roots: Sequence[Path], window: Window, salt: str, buckets: int, key: KeyKind,
) -> FleetLoad:
    labels = project_labels(roots)
    return FleetLoad.combined(
        load_project(root, labels[root], window, salt, buckets, key) for root in roots
    )


# Experiment 1's affected population: plans/routing-experiment-substrate-prd.md
# §"Experiment 1" (arm 1 plans with exactly 3 modules and fewer than 12 steps).
EXACT_3_MODULES_PLAN_MODULES = 3
EXACT_3_MODULES_MAX_STEPS_EXCLUSIVE = 12
_SUBSET_DEFINITIONS = {
    Subset.ALL: Subset.ALL.value,
    Subset.EXACT_3_MODULES: (
        f'{Subset.EXACT_3_MODULES.value} (plan_modules == {EXACT_3_MODULES_PLAN_MODULES} '
        f'and plan_steps < {EXACT_3_MODULES_MAX_STEPS_EXCLUSIVE})'
    ),
}


def _subset_exclusion(record: TaskRecord, subset: Subset) -> str | None:
    """Why *record* falls outside *subset*, or None when it is in it."""
    if subset is Subset.ALL:
        return None
    if record.plan_modules is None or record.plan_steps is None:
        return 'no plan shape'
    if record.plan_modules != EXACT_3_MODULES_PLAN_MODULES:
        return f'plan_modules != {EXACT_3_MODULES_PLAN_MODULES}'
    if record.plan_steps >= EXACT_3_MODULES_MAX_STEPS_EXCLUSIVE:
        return f'plan_steps >= {EXACT_3_MODULES_MAX_STEPS_EXCLUSIVE}'
    return None


def select_subset(load: FleetLoad, subset: Subset) -> tuple[tuple[TaskRecord, ...], dict[str, int]]:
    """The records inside *subset*, and every exclusion so far counted by reason."""
    kept: list[TaskRecord] = []
    exclusions = Counter(load.exclusions)
    for record in load.records:
        reason = _subset_exclusion(record, subset)
        if reason is None:
            kept.append(record)
        else:
            exclusions[reason] += 1
    return tuple(kept), dict(sorted(exclusions.items()))


def subset_unproven(subset: Subset, evidence: ProducerEvidence) -> bool:
    """A plan-shape subset with no plan-shape producer row cannot be formed at all."""
    return subset is not Subset.ALL and not evidence.plan_shape_decisions


def key_unproven(key: KeyKind, evidence: ProducerEvidence) -> bool:
    """Experiment 2's arm key with no task carrying its stamp has no population at all."""
    return key is KeyKind.EXP2_ARM_KEY and not evidence.arm_keyed_tasks


MIN_ELIGIBLE_PER_ARM = 20  # seat N's prototype floor: below it an arm gets no null
_MDE_Z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.80)


def _rate(flag: bool) -> float:
    return 1.0 if flag else 0.0


def _curator_hint_simple(record: TaskRecord) -> float | None:
    hint = record.curator_complexity_hint
    return None if hint is None else _rate(hint == 'simple')


def _every_task(record: TaskRecord) -> bool:
    return True


def _landed(record: TaskRecord) -> bool:
    return record.final_outcome == LANDED_OUTCOME


PER_LANDED_SUFFIX = '_per_landed'


@dataclass(frozen=True)
class Metric:
    """One per-task metric; *value* is None when the task is not eligible for it.

    An arm's figure is its eligible tasks' value total over how many of them
    *counted* holds for: their mean by default, and per landed task when it
    holds only for landed tasks.
    """

    name: str
    headline: bool
    value: Callable[[TaskRecord], float | None]
    counted: Callable[[TaskRecord], bool] = _every_task


def _per_landed(metric: Metric) -> Metric:
    """*metric*'s secondary per-landed-task form, the one the PRD's pre-registration names."""
    return Metric(metric.name + PER_LANDED_SUFFIX, False, metric.value, _landed)


_COST_USD = Metric('cost_usd', True, lambda record: record.cost_usd)
_WORKFLOW_VERIFY_MINUTES = Metric(
    'workflow_verify_minutes', True, lambda record: record.workflow_verify_minutes
)

METRICS = (
    Metric('blocked_or_escalated', True, lambda record: _rate(record.blocked_or_escalated)),
    Metric('review_cycles_ge1', True, lambda record: _rate(record.max_review_cycles >= 1)),
    _COST_USD,
    _WORKFLOW_VERIFY_MINUTES,
    _per_landed(_COST_USD),
    _per_landed(_WORKFLOW_VERIFY_MINUTES),
    Metric('max_execute_iterations', False, lambda record: float(record.max_execute_iterations)),
    Metric('max_review_cycles', False, lambda record: float(record.max_review_cycles)),
    Metric('merge_verify_minutes', False, lambda record: record.merge_verify_minutes),
    Metric('reviewer_blocking_count', False, lambda record: record.reviewer_blocking_count),
    Metric('large_plan_rule_fired', False, lambda record: _rate(record.large_plan_rule_fired)),
    Metric('declared_simple', False, lambda record: _rate(record.complexity == 'simple')),
    Metric('curator_hint_simple', False, _curator_hint_simple),
)


@dataclass(frozen=True)
class NullBand:
    """The A/A null of one difference: percentiles of its magnitude, and the MDE."""

    p95: float
    p99: float
    mde: float


@dataclass(frozen=True)
class MetricRow:
    metric: str
    headline: bool
    base_n: int
    arm_n: int
    base_mean: float | None
    arm_mean: float | None
    diff: float | None
    null: NullBand | None


    @property
    def over_p99(self) -> bool:
        return self.null is not None and self.diff is not None and abs(self.diff) > self.null.p99


@dataclass(frozen=True)
class Comparison:
    """Arm *arm* against arm 0, one row per metric."""

    arm: int
    rows: tuple[MetricRow, ...]


@dataclass(frozen=True)
class Finding:
    """One headline row of one comparison that the A/A verdict reports."""

    arm: int
    row: MetricRow


@dataclass(frozen=True)
class AAVerdict:
    """Headline rows whose |diff| exceeds null p99, and those with no null to judge against."""

    skewed: tuple[Finding, ...]
    uncertified: tuple[Finding, ...]


def aa_verdict(comparisons: Iterable[Comparison]) -> AAVerdict:
    headline = [
        Finding(comparison.arm, row)
        for comparison in comparisons for row in comparison.rows if row.headline
    ]
    return AAVerdict(
        skewed=tuple(finding for finding in headline if finding.row.over_p99),
        uncertified=tuple(finding for finding in headline if finding.row.null is None),
    )


_ArmSums = tuple[int, float]  # an arm's counted task count and its value total
_T = TypeVar("_T")


class _Picker(Protocol):
    def __call__(self, column: Sequence[_T], /) -> tuple[_T, ...]: ...


def _picker(members: Sequence[int]) -> _Picker:
    """Select *members* from a column as a tuple, whatever their count."""
    if not members:
        return lambda column: ()
    if len(members) == 1:
        (only,) = members
        return lambda column: (column[only],)
    return itemgetter(*members)


@dataclass(frozen=True)
class _Column:
    """A metric's values over every task (None read as 0.0) and whether each counts in its arm's n."""

    values: tuple[float, ...]
    counted: tuple[int, ...]
    fully_counted: bool

    @classmethod
    def of(cls, metric: Metric, records: Sequence[TaskRecord]) -> _Column:
        raw = [metric.value(record) for record in records]
        counted = [
            value is not None and metric.counted(record) for value, record in zip(raw, records, strict=True)
        ]
        return cls(
            tuple(0.0 if value is None else value for value in raw),
            tuple(int(flag) for flag in counted),
            all(counted),
        )

    def totals(self) -> _ArmSums:
        return sum(self.counted), math.fsum(self.values)

    def arm_sums(self, members: Sequence[int]) -> _ArmSums:
        pick = _picker(members)
        counted_n = len(members) if self.fully_counted else sum(pick(self.counted))
        return counted_n, math.fsum(pick(self.values))


def _difference(base: _ArmSums, arm: _ArmSums) -> float | None:
    (base_n, base_total), (arm_n, arm_total) = base, arm
    if not (base_n and arm_n):
        return None
    return arm_total / arm_n - base_total / base_n


def _resampled_arm_sums(
    column: _Column, totals: _ArmSums, drawn_arms: Sequence[Sequence[int]],
) -> list[_ArmSums]:
    """Every arm's sums, the last arm taken as the complement of the drawn ones."""
    sums = [column.arm_sums(members) for members in drawn_arms]
    last_n = totals[0] - sum(n for n, _ in sums)
    last_total = totals[1] - math.fsum(total for _, total in sums)
    return [*sums, (last_n, last_total)]


def _null_diffs(
    columns: Sequence[_Column],
    sizes: Sequence[int],
    testable: Sequence[tuple[int, int]],
    resamples: int,
    rng: random.Random,
) -> dict[tuple[int, int], list[float]]:
    """Signed differences per (arm, metric index) under random relabelling of the pooled tasks.

    Every metric reads the same split_resampling.permuted_arms draw, with the
    last arm as its complement. A resample in which an arm has no eligible task
    is skipped for that metric.
    """
    diffs: dict[tuple[int, int], list[float]] = {pair: [] for pair in testable}
    if not testable:
        return diffs
    indices = sorted({index for _, index in testable})
    totals = {index: columns[index].totals() for index in indices}
    for drawn_arms in permuted_arms(sizes, resamples, rng):
        sums = {
            index: _resampled_arm_sums(columns[index], totals[index], drawn_arms)
            for index in indices
        }
        for arm, index in testable:
            diff = _difference(sums[index][0], sums[index][arm])
            if diff is not None:
                diffs[(arm, index)].append(diff)
    return diffs


def _null_band(diffs: Sequence[float]) -> NullBand | None:
    if len(diffs) < 2:
        return None
    p95, p99 = null_cuts([abs(diff) for diff in diffs])
    return NullBand(p95=p95, p99=p99, mde=_MDE_Z * statistics.stdev(diffs))


def _metric_row(
    metric: Metric,
    base: _ArmSums,
    arm: _ArmSums,
    null_diffs: Sequence[float] | None,
) -> MetricRow:
    (base_n, base_total), (arm_n, arm_total) = base, arm
    return MetricRow(
        metric=metric.name,
        headline=metric.headline,
        base_n=base_n,
        arm_n=arm_n,
        base_mean=base_total / base_n if base_n else None,
        arm_mean=arm_total / arm_n if arm_n else None,
        diff=_difference(base, arm),
        null=None if null_diffs is None else _null_band(null_diffs),
    )


def compare_arms(
    records: Sequence[TaskRecord],
    metrics: Sequence[Metric],
    buckets: int,
    resamples: int,
    rng: random.Random,
) -> tuple[Comparison, ...]:
    """Every arm k >= 1 against arm 0, each difference beside its permutation null.

    A metric gets a null only when both arms hold at least
    MIN_ELIGIBLE_PER_ARM eligible tasks.
    """
    columns = [_Column.of(metric, records) for metric in metrics]
    members = [[i for i, record in enumerate(records) if record.bucket == arm] for arm in range(buckets)]
    observed = [[column.arm_sums(arm) for arm in members] for column in columns]
    testable = [
        (arm, index)
        for arm in range(1, buckets)
        for index in range(len(metrics))
        if min(observed[index][0][0], observed[index][arm][0]) >= MIN_ELIGIBLE_PER_ARM
    ]
    null_diffs = _null_diffs(columns, [len(arm) for arm in members], testable, resamples, rng)
    return tuple(
        Comparison(
            arm,
            tuple(
                _metric_row(metric, observed[index][0], observed[index][arm], null_diffs.get((arm, index)))
                for index, metric in enumerate(metrics)
            ),
        )
        for arm in range(1, buckets)
    )


def _bucket_count(text: str) -> int:
    count = int(text)
    try:
        split_bucket('', '', count)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return count


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f'must be >= 1, got {value}')
    return value


def _utc_instant(text: str) -> datetime:
    try:
        instant = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'{text!r} is not ISO-8601') from exc
    if instant.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f'{text!r} carries no UTC offset; write e.g. 2026-11-20T00:00:00+00:00'
        )
    return instant.astimezone(UTC)


def _choices_metavar(choices: type[Enum]) -> str:
    return '{' + ','.join(member.value for member in choices) + '}'


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--roots',
        help=f'comma-separated project roots; default {KNOWN_PROJECT_ROOTS_ENV}, '
        f'then the installed {FUSED_MEMORY_UNIT} Environment',
    )
    parser.add_argument('--salt', required=True, help="the experiment's split salt")
    parser.add_argument('--buckets', type=_bucket_count, default=2)
    window_start = parser.add_mutually_exclusive_group()
    window_start.add_argument('--days', type=_positive_int, default=30)
    window_start.add_argument(
        '--since',
        type=_utc_instant,
        default=None,
        help='window start, ISO-8601 with a UTC offset: the window is [--since, --until); '
        'not with --days',
    )
    parser.add_argument(
        '--until',
        type=_utc_instant,
        default=None,
        help='window end, ISO-8601 with a UTC offset (default: now)',
    )
    parser.add_argument(
        '--key', type=KeyKind, choices=list(KeyKind), default=KeyKind.TASK_ID,
        metavar=_choices_metavar(KeyKind),
        help=f'what the arm is computed from: {KeyKind.TASK_ID.value} = the task id '
        f'(experiment 1); {KeyKind.EXP2_ARM_KEY.value} = the create-time candidate_key the '
        'curator stamped on a declarable task (experiment 2; tasks without it are excluded)',
    )
    parser.add_argument(
        '--subset', type=Subset, choices=list(Subset), default=Subset.ALL,
        metavar=_choices_metavar(Subset),
    )
    parser.add_argument('--aa', action='store_true', help='exit 1 on a skewed split')
    parser.add_argument('--resamples', type=_positive_int, default=DEFAULT_RESAMPLES)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument(
        '--expect-rule',
        action='append',
        default=[],
        help='a routing rule id that must appear in the window (repeatable)',
    )
    parser.add_argument('--json', action='store_true')
    parser.add_argument(
        '--throughput', action='store_true',
        help='the landed-per-dollar mode, with its own options: see --throughput --help',
    )
    return parser


def _mode_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--throughput', action='store_true')
    return parser


THROUGHPUT_RESAMPLES = 10000


def _interval_level(text: str) -> float:
    level = float(text)
    if not 0 < level < 1:
        raise argparse.ArgumentTypeError(f'lies strictly between 0 and 1, got {level}')
    return level


def _names(text: str) -> tuple[str, ...]:
    return tuple(name.strip() for name in text.split(',') if name.strip())


def _root_list(text: str) -> tuple[Path, ...]:
    roots = _distinct(_roots_listed(text))
    if not roots:
        raise argparse.ArgumentTypeError(f'names no root: {text!r}')
    return roots


def _throughput_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='routing_experiment_readout.py --throughput',
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--salt', required=True, help="the experiment's split salt")
    parser.add_argument(
        '--rule-prefix', required=True,
        help='the prefix of every treated routing rule id; its first dispatch dates since',
    )
    parser.add_argument('--buckets', type=_bucket_count, default=2)
    parser.add_argument('--treated-bucket', type=int, default=1)
    parser.add_argument(
        '--roles', type=_names, default=('implementer', 'debugger'),
        help='comma-separated roles whose first dispatch admits a task (default implementer,debugger)',
    )
    parser.add_argument('--treated-effort', default='high')
    parser.add_argument('--control-effort', default='xhigh')
    parser.add_argument(
        '--since', type=_utc_instant, default=None,
        help='cohort start, ISO-8601 with a UTC offset (default: the first prefixed dispatch)',
    )
    parser.add_argument(
        '--cohort-days', type=_positive_int, default=None,
        help='cohort length in days (default: the cohort runs to --read-at)',
    )
    parser.add_argument(
        '--read-at', type=_utc_instant, default=None,
        help='nothing at or after it counts, ISO-8601 with a UTC offset (default: now)',
    )
    parser.add_argument(
        '--roots', type=_root_list, default=None,
        help='comma-separated project roots (default: the dark-factory main checkout only)',
    )
    parser.add_argument('--interval-level', type=_interval_level, default=0.90)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--resamples', type=_positive_int, default=THROUGHPUT_RESAMPLES)
    return parser


def throughput_options(argv: Sequence[str]) -> ThroughputOptions:
    """The --throughput mode's options from *argv* (without --throughput); a bad value exits 2."""
    parser = _throughput_parser()
    args = parser.parse_args(argv)
    try:
        return ThroughputOptions(
            salt=args.salt,
            buckets=args.buckets,
            treated_bucket=args.treated_bucket,
            roles=args.roles,
            rule_prefix=args.rule_prefix,
            treated_effort=args.treated_effort,
            control_effort=args.control_effort,
            since=args.since,
            cohort_days=args.cohort_days,
            read_at=args.read_at or datetime.now(UTC),
            roots=args.roots or (default_project_root(),),
            interval_level=args.interval_level,
            seed=args.seed,
            resamples=args.resamples,
        )
    except ValueError as exc:
        parser.error(str(exc))


@dataclass(frozen=True)
class Settings:
    """The command-line choices a report was computed under."""

    window: Window
    salt: str
    buckets: int
    key: KeyKind
    subset: Subset
    resamples: int
    seed: int
    aa: bool
    expect_rules: tuple[str, ...]


@dataclass(frozen=True)
class Report:
    settings: Settings
    source: RootSource
    roots: tuple[RootStatus, ...]
    evidence: ProducerEvidence
    exclusions: dict[str, int]
    tasks: tuple[TaskRecord, ...]
    comparisons: tuple[Comparison, ...]
    verdict: AAVerdict | None


def _listing(items: Sequence[str]) -> str:
    return ', '.join(items) or 'none'


def _roots_clause(source: RootSource, statuses: Sequence[RootStatus]) -> str:
    read = [status.project for status in statuses if status.read]
    skipped = [f'{status.project} ({status.runs_db_problem})' for status in statuses if not status.read]
    tasks_unread = [
        f'{status.project} ({status.tasks_db_problem})'
        for status in statuses if status.read and status.tasks_db_problem is not None
    ]
    clause = f'roots from {source.value}: read {_listing(read)}'
    if skipped:
        clause += f'; skipped {_listing(skipped)}'
    if tasks_unread:
        clause += f'; tasks.db unread {_listing(tasks_unread)}'
    return clause


def _rule_line(report: Report) -> str:
    settings = report.settings
    start, end = settings.window.sql_bounds()
    excluded = [f'{count} {reason}' for reason, count in report.exclusions.items()]
    return 'rule: ' + '; '.join([
        f'window [{start}, {end})',
        f'population = the {len(report.tasks)} tasks with a task_results row completed in the '
        'window, less those excluded',
        _roots_clause(report.source, report.roots),
        f'key {settings.key.value}',
        f'split salt {settings.salt!r} buckets {settings.buckets}',
        f'subset {_SUBSET_DEFINITIONS[settings.subset]}',
        f'excluded {_listing(excluded)}',
        f'null = {settings.resamples} permutations of the observed arm labels (seed '
        f'{settings.seed}), arm sizes kept, one permutation shared by every metric',
        'diff = mean(arm k) - mean(arm 0) in metric units over eligible tasks, except '
        f'*{PER_LANDED_SUFFIX} = total over eligible tasks / eligible tasks whose final outcome '
        f'is {LANDED_OUTCOME} (the per-landed-task guard and cost of the pre-registration; n '
        'counts those landed tasks)',
        'null p95/p99 = percentiles of |diff|',
        'mde = (z0.95 + z0.80) x sd(diff)',
        f'no null below {MIN_ELIGIBLE_PER_ARM} eligible tasks in an arm',
        '--aa fails when a headline metric has |diff| > null p99, and is unproven when a '
        'headline metric has no null',
    ])


NO_PRODUCER_ROW = 'no producer row in window'


def _produced(count: int) -> str:
    """A producer count, where zero means the producer wrote nothing, never a healthy 0."""
    return str(count) if count else NO_PRODUCER_ROW


def _producers_line(evidence: ProducerEvidence) -> str:
    rule_ids = ', '.join(f'{rule_id}={count}' for rule_id, count in evidence.rule_id_counts.items())
    return 'producers: ' + '; '.join([
        f'routing_decision rule ids: {rule_ids or NO_PRODUCER_ROW}',
        f'implementer decisions carrying plan shape: {_produced(evidence.plan_shape_decisions)}',
        f'tasks carrying {COMPLEXITY_HINT_METADATA_KEY}: {_produced(evidence.hinted_tasks)}',
        f'tasks carrying {ARM_KEY_METADATA_KEY}: {_produced(evidence.arm_keyed_tasks)}',
        'workflow_verify rows with null duration_ms (added as 0 minutes): '
        f'{evidence.unmeasured_verify_rows}',
    ])


def _arm_sizes_line(report: Report) -> str:
    sizes = Counter(record.bucket for record in report.tasks)
    return '; '.join(f'arm {arm}: {sizes[arm]} tasks' for arm in range(report.settings.buckets))


_TABLE_COLUMNS = (
    '{marker} {metric:<36}{n0:>6}{n1:>6}{mean0:>10}{mean1:>10}{diff:>10}{p95:>10}{p99:>10}'
    '{mde:>10}{over:>10}'
)


def _number(value: float | None, sign: str = '') -> str:
    return '-' if value is None else f'{value:{sign}.3f}'


def _table_row(row: MetricRow) -> str:
    null = row.null
    return _TABLE_COLUMNS.format(
        marker='*' if row.headline else '-',
        metric=row.metric,
        n0=row.base_n,
        n1=row.arm_n,
        mean0=_number(row.base_mean),
        mean1=_number(row.arm_mean),
        diff=_number(row.diff, '+'),
        p95=_number(null and null.p95),
        p99=_number(null and null.p99),
        mde=_number(null and null.mde),
        over='>p99' if row.over_p99 else '',
    ).rstrip()


def _comparison_table(comparison: Comparison) -> list[str]:
    arm = comparison.arm
    header = _TABLE_COLUMNS.format(
        marker=' ', metric='metric', n0='n0', n1=f'n{arm}', mean0='mean0', mean1=f'mean{arm}',
        diff='diff', p95='null_p95', p99='null_p99', mde='mde', over='over_p99',
    )
    return [
        '',
        f'arm {arm} vs arm 0 (* headline metric, - secondary)',
        header,
        *(_table_row(row) for row in comparison.rows),
    ]


def _finding_line(label: str, finding: Finding) -> str:
    row, arm = finding.row, finding.arm
    subject = f'{label} {row.metric} (arm {arm} vs arm 0)'
    if row.null is None or row.diff is None:
        return (
            f'{subject}: eligible n0={row.base_n} n{arm}={row.arm_n}, below '
            f'{MIN_ELIGIBLE_PER_ARM} in an arm, so no null to judge it against'
        )
    return f'{subject}: |diff| {abs(row.diff):.3f} > null p99 {row.null.p99:.3f}'


def verdict_lines(verdict: AAVerdict) -> list[str]:
    """The problems an A/A verdict found, one line each."""
    return [
        *(_finding_line('SKEWED', finding) for finding in verdict.skewed),
        *(_finding_line('UNCERTIFIED', finding) for finding in verdict.uncertified),
    ]


def _verdict_section(verdict: AAVerdict) -> list[str]:
    if verdict.skewed:
        heading = 'A/A check failed: the split is skewed on this window'
    elif verdict.uncertified:
        heading = 'A/A check unproven: a headline metric cannot be judged'
    else:
        heading = "A/A check passed: no headline metric's |diff| exceeds its null p99"
    return ['', heading, *verdict_lines(verdict)]


def render_text(report: Report) -> str:
    """The rule and producers lines, then (unless no comparison was computed) the tables."""
    lines = [_rule_line(report), _producers_line(report.evidence)]
    if report.comparisons:
        lines.append(_arm_sizes_line(report))
        lines.extend(line for comparison in report.comparisons for line in _comparison_table(comparison))
    if report.verdict is not None:
        lines.extend(_verdict_section(report.verdict))
    return '\n'.join(lines) + '\n'


def _json_value(value: object) -> object:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'{type(value).__name__} is not JSON serialisable')


def render_json(report: Report) -> str:
    return json.dumps(asdict(report), default=_json_value, indent=2) + '\n'


def _warn(message: str) -> None:
    print(f'routing_experiment_readout: {message}', file=sys.stderr)


def table_unproven(settings: Settings, evidence: ProducerEvidence) -> bool:
    """No table can be computed: the subset or the key needs a producer that wrote nothing."""
    return subset_unproven(settings.subset, evidence) or key_unproven(settings.key, evidence)


def table_unproven_reasons(settings: Settings, evidence: ProducerEvidence) -> list[str]:
    """Why no table can be computed: each producer the subset or key needs that wrote nothing."""
    reasons = []
    if subset_unproven(settings.subset, evidence):
        reasons.append(
            f'--subset {settings.subset.value} needs plan_steps/plan_modules on implementer '
            f'routing_decision events, and they have {NO_PRODUCER_ROW}; no table computed'
        )
    if key_unproven(settings.key, evidence):
        reasons.append(
            f'--key {settings.key.value} needs metadata.{ARM_KEY_METADATA_KEY}, which the '
            f'curator stamps on declarable creates, and it has {NO_PRODUCER_ROW}; '
            'no table computed'
        )
    return reasons


def build_report(settings: Settings, source: RootSource, load: FleetLoad) -> Report:
    """The report over *load*: no comparison when the subset or the key cannot be formed."""
    tasks, exclusions = select_subset(load, settings.subset)
    comparisons = () if table_unproven(settings, load.evidence) else compare_arms(
        tasks, METRICS, settings.buckets, settings.resamples, random.Random(settings.seed)
    )
    verdict = aa_verdict(comparisons) if settings.aa and comparisons else None
    return Report(
        settings, source, load.roots, load.evidence, exclusions, tasks, comparisons, verdict,
    )


def unproven_reasons(settings: Settings, evidence: ProducerEvidence) -> list[str]:
    """Each producer precondition of the report's claims that the window does not meet."""
    return [
        *(
            f'no routing_decision in the window carries rule id {rule_id!r}'
            for rule_id in settings.expect_rules if rule_id not in evidence.rule_id_counts
        ),
        *table_unproven_reasons(settings, evidence),
    ]


def _exit_status(verdict: AAVerdict | None, unproven: bool) -> int:
    """A skew is reported first; then anything unproven; otherwise ok."""
    if verdict is not None and verdict.skewed:
        return EXIT_AA_SKEWED
    if unproven or (verdict is not None and verdict.uncertified):
        return EXIT_UNPROVEN
    return EXIT_OK


def _warn_unread_stores(statuses: Iterable[RootStatus]) -> None:
    for status in statuses:
        if status.runs_db_problem is not None:
            _warn(f'skipped {status.root}: {status.runs_db_problem}')
        elif status.tasks_db_problem is not None:
            _warn(
                f'{status.root}: {status.tasks_db_problem}; complexity, curator hint and '
                f'{ARM_KEY_METADATA_KEY} read as absent'
            )


def _no_roots_message(selection: RootSelection) -> str:
    """Why no root resolved, naming the unit read's failure when that is the reason."""
    if selection.unit_problem is not None:
        unit_clause = f'the {FUSED_MEMORY_UNIT} Environment= could not be read: {selection.unit_problem}'
    else:
        unit_clause = f'the installed {FUSED_MEMORY_UNIT} Environment= does not set it'
    return (
        f'no project root resolved: no --roots, {KNOWN_PROJECT_ROOTS_ENV} names none, and '
        f'{unit_clause}; pass --roots or set {KNOWN_PROJECT_ROOTS_ENV}'
    )


def _window(args: argparse.Namespace) -> Window:
    end = args.until or datetime.now(UTC)
    if args.since is not None:
        return Window(args.since, end)
    return Window.trailing(end, args.days)


def _settings(args: argparse.Namespace) -> Settings:
    return Settings(
        window=_window(args),
        salt=args.salt,
        buckets=args.buckets,
        key=args.key,
        subset=args.subset,
        resamples=args.resamples,
        seed=args.seed,
        aa=args.aa,
        expect_rules=tuple(args.expect_rule),
    )


_UNAVAILABLE_EXIT = {
    Unavailable.NO_TREATED_DISPATCH: EXIT_UNPROVEN,
    Unavailable.STORE_UNREADABLE: EXIT_UNREADABLE,
    Unavailable.HISTORY_UNREADABLE: EXIT_UNREADABLE,
}


def _throughput_main(argv: Sequence[str]) -> int:
    options = throughput_options(argv)
    try:
        report = throughput_report(options)
    except ThroughputUnavailable as exc:
        _warn(str(exc))
        return _UNAVAILABLE_EXIT[exc.kind]
    sys.stdout.write(render_throughput_text(report))
    sys.stdout.write(json.dumps(summary_record(report)) + '\n')
    return EXIT_COMPLIANCE_FAILURE if report.compliance.failures else EXIT_OK


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] = os.environ,
    unit_environment: Callable[[], UnitRead] = read_fused_memory_unit_environment,
) -> int:
    mode, rest = _mode_parser().parse_known_args(argv)
    if mode.throughput:
        return _throughput_main(rest)
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = _settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    selection = resolve_roots(args.roots, environ, unit_environment)
    if not selection.roots:
        _warn(_no_roots_message(selection))
        return EXIT_NOTHING_READ
    load = load_fleet(selection.roots, settings.window, settings.salt, settings.buckets, settings.key)
    _warn_unread_stores(load.roots)
    if not any(status.read for status in load.roots):
        _warn(
            f'no runs.db was readable under the {len(load.roots)} root(s) from '
            f'{selection.source.value}'
        )
        return EXIT_NOTHING_READ
    report = build_report(settings, selection.source, load)
    sys.stdout.write(render_json(report) if args.json else render_text(report))
    unproven = unproven_reasons(settings, load.evidence)
    for line in [*(verdict_lines(report.verdict) if report.verdict else ()), *unproven]:
        _warn(line)
    return _exit_status(report.verdict, bool(unproven))


if __name__ == '__main__':
    sys.exit(main())
