"""The held-follow-up packing sweep: plans/followup-packing-sweep-prd.md §4.3, decisions 10, 11, 13, 16.

Once per interval, for every known project: read the held pool in two bulk reads, plan it into
candidate packs (``followup_packing``), judge each pack with the curator's model (``pack_judge``)
and record every verdict in the pack ledger. Observe mode stops there; enforce mode records the
same runs, and applying proposals is P2's step. Every config leaf is read off the shared config
at every tick, so a reload lands without a restart.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final, Protocol

from shared.declared_scope import DECLARED_SCOPE_METADATA_KEY
from shared.followup_hold_records import FOLLOWUP_HOLD_METADATA_KEY, FOLLOWUP_HOLDER_METADATA_KEY
from shared.followup_items import FollowupBundleInvalid, FollowupItem, merge_items, task_items
from shared.task_statuses import ACTIVE, TaskStatus

from fused_memory.config.schema import CuratorConfig, FusedMemoryConfig, PackSweepConfig
from fused_memory.mcp_tools.scheduler_state import effective_lock_depth
from fused_memory.middleware.curation_deferral import (
    DEDUPE_SKIPPED_KEY,
    POOL_UNAVAILABLE_ERRORS,
    DeferReason,
    pool_defer_reason,
)
from fused_memory.middleware.curator_types import (
    CuratorFailureError,
    RewrittenTask,
    declared_scope_of,
    followup_items_of,
    spawned_from_of,
)
from fused_memory.middleware.followup_hold import held_by, is_holder
from fused_memory.middleware.followup_packing import (
    CandidatePack,
    PackExclusion,
    PackMember,
    candidate_packs,
    exclusion,
    hub_keys,
    member_text_fp,
    pack_key,
    pack_lock_keys,
    survivor_of,
)
from fused_memory.middleware.metadata_dict import raw_metadata_dict
from fused_memory.middleware.pack_judge import (
    JudgeCall,
    PackGroup,
    PackVerdict,
    VerdictDegrade,
    VerdictKind,
    judge_pack,
    render_pack_member,
)
from fused_memory.middleware.pack_ledger import (
    NOT_REJUDGED,
    PackLedger,
    PackMemberImage,
    PackProposal,
    ProposalState,
    RunMode,
    RunStop,
    RunTally,
    SweepStop,
)
from fused_memory.middleware.task_curator import TaskCurator
from fused_memory.models.scope import is_phantom_project_root

logger = logging.getLogger(__name__)

__all__ = ['HeldTask', 'PackSweep', 'PoolPlan', 'TaskRows', 'plan_pool']

_METADATA_SOURCE: Final = 'pack_sweep'
_FILES_KEYS: Final = ('files', 'files_to_modify')
_REVIEW_SUGGESTIONS: Final = 'review_suggestions'
_MEMBER_METADATA_KEYS: Final = (
    FOLLOWUP_HOLD_METADATA_KEY,
    FOLLOWUP_HOLDER_METADATA_KEY,
    'source',
    'spawn_context',
    'spawned_from',
    *_FILES_KEYS,
    'followup_items',
    'suggestion_hash',
    'escalation_id',
    DECLARED_SCOPE_METADATA_KEY,
    'pending_since',
    'branch_base_sha',
    'plan_authored_at',
    DEDUPE_SKIPPED_KEY,
    'rider_of',
    'rider_ledger',
)
_MEMBER_FIELDS: Final = (
    'id', 'title', 'description', 'details', 'status', 'dependencies', 'priority', 'claimant_run_id',
    *(f'metadata.{key}' for key in _MEMBER_METADATA_KEYS),
)
_LIVE_LINK_FIELDS: Final = ('id', 'dependencies', 'metadata.spawned_from')
_PENDING_STATUSES: Final = [TaskStatus.PENDING.value]
_ACTIVE_STATUSES: Final = sorted(status.value for status in ACTIVE)


class TaskRows(Protocol):
    """The bulk task read the sweep makes: ``TaskBackendProtocol.get_tasks``."""

    async def get_tasks(
        self,
        project_root: str,
        tag: str | None = None,
        statuses: list[str] | None = None,
        fields: Sequence[str] | None = None,
    ) -> Mapping[str, Any]: ...


CuratorProvider = Callable[[], Awaitable[TaskCurator | None]]
PendingTicketProjects = Callable[[], Awaitable[Collection[str]]]


@dataclass(frozen=True)
class HeldTask:
    """One held task: the member the generator sees and what the judge and the rewrite read."""

    member: PackMember
    priority: str
    description: str
    details: str
    files: tuple[str, ...]
    items: tuple[FollowupItem, ...]


@dataclass(frozen=True)
class PoolPlan:
    """The held pool of one project, why each excluded member is out, and the candidate packs."""

    held: Mapping[int, HeldTask]
    exclusions: Mapping[PackExclusion, int]
    candidates: tuple[CandidatePack, ...]


def _text(value: object) -> str:
    return value if isinstance(value, str) else ''


def _non_blank(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ''


def _task_id(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _task_ids(values: object) -> frozenset[int]:
    if not isinstance(values, Iterable) or isinstance(values, str):
        return frozenset()
    return frozenset(task_id for value in values if (task_id := _task_id(value)) is not None)


def _files(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    """The task's files as the curator reads them: ``files``, else ``files_to_modify``."""
    for key in _FILES_KEYS:
        files = metadata.get(key)
        if isinstance(files, list) and files:
            return tuple(path for path in files if _non_blank(path))
    return ()


def _items(title: str, files: tuple[str, ...], metadata: Mapping[str, Any]) -> tuple[FollowupItem, ...]:
    try:
        return task_items(title=title, files=files, metadata=metadata)
    except FollowupBundleInvalid:
        return followup_items_of(metadata)


def _item_keys(items: tuple[FollowupItem, ...], metadata: Mapping[str, Any]) -> tuple[str, ...]:
    if items:
        return tuple(item.key for item in items)
    suggestion_hash = metadata.get('suggestion_hash')
    return (suggestion_hash,) if isinstance(suggestion_hash, str) and suggestion_hash.strip() else ()


def _pending_since(metadata: Mapping[str, Any]) -> datetime | None:
    """The aware ``pending_since``; None, read as oldest, when it is absent, naive or unparseable."""
    raw = metadata.get('pending_since')
    if not isinstance(raw, str):
        return None
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None and moment.utcoffset() is not None else None


def _rider_ledger(metadata: Mapping[str, Any]) -> tuple[int, str | None]:
    """Decision 13's read contract: ``int(declines)``, 0 when absent, and the last decline's reason."""
    ledger = metadata.get('rider_ledger')
    if not isinstance(ledger, Mapping):
        return 0, None
    try:
        declines = int(ledger.get('declines', 0))
    except (TypeError, ValueError):
        declines = 0
    reason = ledger.get('last_decline_reason')
    return declines, reason if isinstance(reason, str) else None


def _live_link_targets(active_rows: Iterable[Mapping[str, Any]]) -> frozenset[int]:
    """Every id an active task depends on or was spawned from: a member with a live dependent or child."""
    targets: set[int] = set()
    for row in active_rows:
        targets.update(_task_ids(row.get('dependencies')))
        metadata = _metadata(row)
        parent = _task_id(spawned_from_of(metadata))
        if parent is not None:
            targets.add(parent)
    return frozenset(targets)


def _metadata(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return raw_metadata_dict(row.get('metadata'), source=_METADATA_SOURCE)


def _held_task(
    row: Mapping[str, Any], *, lock_depth: int, live_targets: frozenset[int],
) -> HeldTask | None:
    """*row* as a held task, or None when it is not held behind a holder now."""
    holder = held_by(row)
    task_id = _task_id(row.get('id'))
    if holder is None or task_id is None:
        return None
    metadata = _metadata(row)
    title, description, details = (_text(row.get(key)) for key in ('title', 'description', 'details'))
    files = _files(metadata)
    items = _items(title, files, metadata)
    scope = declared_scope_of(metadata)
    declines, decline_reason = _rider_ledger(metadata)
    member = PackMember(
        task_id=task_id,
        title=title,
        kind='review_suggestion' if metadata.get('spawn_context') == _REVIEW_SUGGESTIONS else 'followup',
        parent=_task_id(spawned_from_of(metadata)),
        lock_keys=pack_lock_keys(files, lock_depth=lock_depth),
        item_count=max(1, len(items)),
        item_keys=_item_keys(items, metadata),
        band=None if scope is None else scope.band,
        pending_since=_pending_since(metadata),
        text_fp=member_text_fp(title, description, details),
        status=TaskStatus(row['status']),
        dependencies=_task_ids(row.get('dependencies')) - {holder},
        held=True,
        is_holder=is_holder(row),
        has_live_dependents=task_id in live_targets,
        claimed=_non_blank(row.get('claimant_run_id')),
        has_branch=_non_blank(metadata.get('branch_base_sha')),
        has_plan=_non_blank(metadata.get('plan_authored_at')),
        dedupe_skipped=DEDUPE_SKIPPED_KEY in metadata,
        rider_of=_task_id(metadata.get('rider_of')),
        rider_declines=declines,
        rider_last_decline_reason=decline_reason,
    )
    return HeldTask(
        member=member,
        priority=_text(row.get('priority')),
        description=description,
        details=details,
        files=files,
        items=items,
    )


def plan_pool(
    pending_rows: Iterable[Mapping[str, Any]],
    active_rows: Iterable[Mapping[str, Any]],
    *,
    lock_depth: int,
    now: datetime,
    max_items: int,
    max_union_keys: int,
) -> PoolPlan:
    """The held pool among *pending_rows* planned into candidate packs; pure, run off the loop thread."""
    live_targets = _live_link_targets(active_rows)
    held = [
        task for row in pending_rows
        if (task := _held_task(row, lock_depth=lock_depth, live_targets=live_targets)) is not None
    ]
    members = [task.member for task in held]
    excluded = Counter(
        reason for member in members if (reason := exclusion(member, now=now)) is not None
    )
    return PoolPlan(
        held={task.member.task_id: task for task in held},
        exclusions=dict(excluded),
        candidates=candidate_packs(
            members, hubs=hub_keys(members), now=now, max_items=max_items,
            max_union_keys=max_union_keys,
        ),
    )


@dataclass(frozen=True)
class _Run:
    run_id: int
    project_id: str
    mode: RunMode


def _image(task: HeldTask) -> PackMemberImage:
    member = task.member
    return PackMemberImage(
        task_id=member.task_id,
        text_fp=member.text_fp,
        dependencies=tuple(sorted(member.dependencies)),
        status=member.status,
        claimed=member.claimed,
        held=member.held,
        item_keys=member.item_keys,
    )


def _judged_as(image: PackMemberImage) -> tuple[str, tuple[int, ...], tuple[str, ...]]:
    return image.text_fp, image.dependencies, image.item_keys


def _fresh_images(
    stored: PackProposal, held: Mapping[int, HeldTask],
) -> tuple[PackMemberImage, ...] | None:
    """Fresh images of *stored*'s members, or None when re-imaging would re-propose a stale payload.

    That is when a member left the pool, when a member's text, dependencies or items moved, or
    when the members no longer give *stored* the lock keys, files and priority it carries.
    """
    fresh: list[PackMemberImage] = []
    for image in stored.members:
        task = held.get(image.task_id)
        if task is None:
            return None
        current = _image(task)
        if _judged_as(current) != _judged_as(image):
            return None
        fresh.append(current)
    return tuple(fresh) if _carries_its_members(stored, held) else None


def _carries_its_members(stored: PackProposal, held: Mapping[int, HeldTask]) -> bool:
    """Whether *stored* carries what its held members give a proposal now, the judge's words aside."""
    member_ids = [image.task_id for image in stored.members]
    tasks = [held[task_id] for task_id in _survivor_first(stored.survivor_id, member_ids)]
    if stored.union_keys != _union_keys(tasks):
        return False
    words = stored.rewrite
    return words is None or (words, stored.items) == (
        _rewrite(tasks, title=words.title, description=words.description, details=words.details),
        _merged_items(tasks),
    )


def _unjudged(
    candidates: Iterable[CandidatePack], known: Mapping[str, ProposalState],
) -> list[CandidatePack]:
    """The candidates whose pack_key the ledger has not already judged (decision 10)."""
    return [pack for pack in candidates if known.get(pack.pack_key) not in NOT_REJUDGED]


def _survivor_first(survivor: int, member_ids: Iterable[int]) -> list[int]:
    return [survivor, *sorted(task_id for task_id in member_ids if task_id != survivor)]


def _merged_items(tasks: Sequence[HeldTask]) -> tuple[FollowupItem, ...]:
    merged: tuple[FollowupItem, ...] = ()
    for task in tasks:
        merged = merge_items(merged, task.items)
    return merged


def _union_keys(tasks: Iterable[HeldTask]) -> tuple[str, ...]:
    return tuple(sorted({key for task in tasks for key in task.member.lock_keys}))


def _rewrite(
    tasks: Sequence[HeldTask], *, title: str, description: str, details: str,
) -> RewrittenTask:
    """*tasks*, survivor first, as one task in the judge's words."""
    return RewrittenTask(
        title=title,
        description=description,
        details=details,
        files_to_modify=sorted({path for task in tasks for path in task.files}),
        priority=tasks[0].priority,
    )


@dataclass(frozen=True)
class _Judged:
    """One judged pack: the pack, the call that judged it, the run it was judged in, the held pool."""

    pack: CandidatePack
    call: JudgeCall
    run: _Run
    held: Mapping[int, HeldTask]

    def row(
        self,
        member_ids: Sequence[int],
        *,
        survivor: int,
        verdict: VerdictKind,
        justification: str,
        degraded: VerdictDegrade | None,
        rewrite: RewrittenTask | None,
        items: tuple[FollowupItem, ...],
    ) -> PackProposal:
        """The ledger row over *member_ids*, keyed, imaged and bounded by those members alone."""
        tasks = [self.held[task_id] for task_id in member_ids]
        return PackProposal(
            run_id=self.run.run_id,
            project_id=self.run.project_id,
            pack_key=pack_key([task.member for task in tasks]),
            generator=self.pack.generator,
            key=self.pack.key,
            survivor_id=survivor,
            members=tuple(_image(task) for task in tasks),
            union_keys=_union_keys(tasks),
            rewrite=rewrite,
            items=items,
            rider_decline_hints=tuple(
                hint for hint in self.pack.rider_decline_hints if hint[0] in member_ids
            ),
            verdict=verdict,
            justification=justification,
            degraded=degraded,
            raw_output=self.call.raw_output,
            judge_model=self.call.model,
            harness_version=self.call.harness_version,
            cost_usd=self.call.cost_usd,
            mode_at_proposal=self.run.mode,
        )

    def unrewritten(self, verdict: PackVerdict) -> PackProposal:
        """A reject, or a split's parent: the whole pack as judged, rewritten into nothing."""
        return self.row(
            self.pack.members,
            survivor=self.pack.survivor,
            verdict=verdict.verdict,
            justification=verdict.justification,
            degraded=verdict.degraded,
            rewrite=None,
            items=(),
        )

    def rewritten(self, group: PackGroup) -> PackProposal:
        """The proposal one group of the judge's makes: its members rewritten into their survivor."""
        survivor = survivor_of([self.held[task_id].member for task_id in group.member_ids])
        tasks = [self.held[task_id] for task_id in _survivor_first(survivor, group.member_ids)]
        return self.row(
            group.member_ids,
            survivor=survivor,
            verdict='pack',
            justification=group.justification,
            degraded=None,
            rewrite=_rewrite(
                tasks, title=group.title, description=group.description, details=group.details,
            ),
            items=_merged_items(tasks),
        )


def _judgement_rows(
    pack: CandidatePack,
    verdict: PackVerdict,
    call: JudgeCall,
    held: Mapping[int, HeldTask],
    run: _Run,
) -> tuple[PackProposal, tuple[PackProposal, ...]]:
    """The ledger rows one judged pack makes: the judged row, and a split's groups."""
    judged = _Judged(pack=pack, call=call, run=run, held=held)
    match verdict.verdict:
        case 'pack':
            (group,) = verdict.groups
            return judged.rewritten(group), ()
        case 'reject':
            return judged.unrewritten(verdict), ()
        case 'split':
            return judged.unrewritten(verdict), tuple(judged.rewritten(g) for g in verdict.groups)


@dataclass
class _Counts:
    """What one run has counted so far; it becomes the run's tally when the run finishes."""

    held: int = 0
    candidates: int = 0
    reimaged: int = 0
    judged: int = 0
    proposed: int = 0
    rejected: int = 0
    exclusions: Mapping[PackExclusion, int] = field(default_factory=dict)

    def record(self, judged: PackProposal, groups: Sequence[PackProposal]) -> None:
        self.judged += 1
        self.rejected += judged.verdict == 'reject'
        self.proposed += sum(row.verdict == 'pack' for row in (judged, *groups))

    def tally(self, stopped_reason: RunStop | None, *, finished_at: datetime) -> RunTally:
        return RunTally(
            held=self.held,
            candidates=self.candidates,
            reimaged=self.reimaged,
            judged=self.judged,
            proposed=self.proposed,
            rejected=self.rejected,
            applied=0,
            refused=0,
            exclusions=self.exclusions,
            stopped_reason=stopped_reason,
            finished_at=finished_at,
        )


def _rendered(task: HeldTask, curator_config: CuratorConfig) -> str:
    return render_pack_member(
        task.member,
        priority=task.priority,
        description=task.description,
        details=task.details,
        items=task.items,
        desc_cap=curator_config.entry_description_chars,
        details_cap=curator_config.entry_details_chars,
    )


class PackSweep:
    """The periodic sweep: every known project per tick, each project's failure its own.

    It judges through the filing curator (*curator* answers it, or None when there is none), so
    the sweep shares that curator's account pool, cost ledger and zero-output breaker.
    """

    def __init__(
        self,
        config: FusedMemoryConfig,
        *,
        tasks: TaskRows,
        ledger: PackLedger,
        curator: CuratorProvider,
        projects_with_pending_tickets: PendingTicketProjects,
        known_projects: Mapping[str, str],
        clock: Callable[[], datetime],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._tasks = tasks
        self._ledger = ledger
        self._curator = curator
        self._projects_with_pending_tickets = projects_with_pending_tickets
        self._known_projects = known_projects
        self._clock = clock
        self._sleep = sleep

    async def run_loop(self) -> None:
        """Tick whenever a tick is due, forever: cancellation is the only exit.

        A tick is due an interval after the latest start of either the ledger's last run, which
        survives a restart, or this loop's last tick, which mode off records nowhere else. The
        interval is read before every sleep, so a reload lands at the next one.
        """
        last_tick: datetime | None = None
        while True:
            await self._sleep(await self._seconds_until_due(last_tick))
            last_tick = self._clock()
            try:
                await self.tick()
            except Exception:
                logger.exception('pack_sweep: tick raised; continuing')

    async def _seconds_until_due(self, last_tick: datetime | None) -> float:
        interval = self._config.curator.pack_sweep.interval_seconds
        try:
            last_run = await asyncio.to_thread(self._ledger.last_run_started_at)
        except Exception:
            logger.exception('pack_sweep: reading the last run failed; timing from this loop alone')
            last_run = None
        starts = [start for start in (last_run, last_tick) if start is not None]
        if not starts:
            return 0.0
        remaining = (max(starts) + timedelta(seconds=interval) - self._clock()).total_seconds()
        return min(interval, max(0.0, remaining))

    async def tick(self) -> None:
        for project_id, root in list(self._known_projects.items()):
            try:
                await self._sweep_project(project_id, root)
            except Exception:
                logger.exception('pack_sweep: project %s at %s failed; continuing', project_id, root)

    async def _sweep_project(self, project_id: str, root: str) -> None:
        settings = self._config.curator.pack_sweep
        mode = settings.mode
        if mode == 'off':
            return
        if await asyncio.to_thread(is_phantom_project_root, root):
            logger.warning(
                'pack_sweep: project %s root %s is not a directory; not swept', project_id, root,
            )
            return
        run_id = await asyncio.to_thread(
            self._ledger.start_run, project_id, mode, started_at=self._clock(),
        )
        run = _Run(run_id=run_id, project_id=project_id, mode=mode)
        counts = _Counts()
        stop: RunStop | None
        try:
            stop = await self._observe(run, root, settings, counts)
        except Exception:
            logger.exception('pack_sweep: project %s run %d failed a step', project_id, run_id)
            stop = SweepStop.STEP_FAILED
        await asyncio.to_thread(
            self._ledger.finish_run, run_id, counts.tally(stop, finished_at=self._clock()),
        )
        logger.info(
            'pack_sweep: project=%s run=%d mode=%s held=%d candidates=%d reimaged=%d '
            'judged=%d proposed=%d rejected=%d stopped=%s',
            project_id, run_id, mode, counts.held, counts.candidates, counts.reimaged,
            counts.judged, counts.proposed, counts.rejected, stop,
        )

    async def _observe(
        self, run: _Run, root: str, settings: PackSweepConfig, counts: _Counts,
    ) -> RunStop | None:
        curator = await self._judging_curator(run.project_id)
        if isinstance(curator, RunStop):
            return curator
        plan = await self._plan(root, settings)
        counts.held, counts.candidates = len(plan.held), len(plan.candidates)
        counts.exclusions = plan.exclusions
        counts.reimaged = await self._reimage_stale(run.project_id, plan.held)
        known = await asyncio.to_thread(self._ledger.known_pack_keys, run.project_id)
        unjudged = _unjudged(plan.candidates, known)
        cap = settings.max_judge_calls_per_run
        stop = await self._judge(curator, unjudged[:cap], plan.held, run, counts)
        if stop is None and len(unjudged) > cap:
            return SweepStop.JUDGE_CALL_CAP
        return stop

    async def _judging_curator(self, project_id: str) -> TaskCurator | RunStop:
        """The curator to judge *project_id*'s packs with, or why the project is skipped this tick."""
        if project_id in await self._projects_with_pending_tickets():
            return SweepStop.CURATOR_TICKETS_PENDING
        curator = await self._curator()
        if curator is None:
            return SweepStop.CURATOR_UNAVAILABLE
        if curator.zero_output_breaker_open():
            return DeferReason.ZERO_OUTPUT_BREAKER_OPEN
        return curator

    async def _judge(
        self,
        curator: TaskCurator,
        packs: Sequence[CandidatePack],
        held: Mapping[int, HeldTask],
        run: _Run,
        counts: _Counts,
    ) -> RunStop | None:
        """Judge and record *packs* in order; an unavailable pool or a failed call ends the tick.

        Neither records anything for the pack it met: a recorded reject is never judged again.
        """
        for pack in packs:
            rendered = [_rendered(held[task_id], self._config.curator) for task_id in pack.members]
            try:
                verdict, call = await judge_pack(curator, pack, rendered, project_id=run.project_id)
            except POOL_UNAVAILABLE_ERRORS as exc:
                return pool_defer_reason(exc)
            except CuratorFailureError as exc:
                logger.warning('pack_sweep: judging %s failed: %s', list(pack.members), exc)
                return DeferReason.LLM_FAILED
            judged, groups = _judgement_rows(pack, verdict, call, held, run)
            await asyncio.to_thread(self._ledger.record_judgement, judged, groups, at=self._clock())
            counts.record(judged, groups)
        return None

    async def _reimage_stale(self, project_id: str, held: Mapping[int, HeldTask]) -> int:
        """Re-propose each stale proposal whose members are all held and unchanged; how many."""
        stale = await asyncio.to_thread(self._ledger.stale_proposals, project_id)
        reimaged = 0
        for row in stale:
            images = _fresh_images(row.proposal, held)
            if images is not None:
                await asyncio.to_thread(self._ledger.reimage, row.proposal_id, images, at=self._clock())
                reimaged += 1
        return reimaged

    async def _plan(self, root: str, settings: PackSweepConfig) -> PoolPlan:
        pending = await self._tasks.get_tasks(root, statuses=_PENDING_STATUSES, fields=_MEMBER_FIELDS)
        active = await self._tasks.get_tasks(root, statuses=_ACTIVE_STATUSES, fields=_LIVE_LINK_FIELDS)
        lock_depth = await asyncio.to_thread(effective_lock_depth, root, self._config.curator.lock_depth)
        return await asyncio.to_thread(
            plan_pool,
            pending['tasks'],
            active['tasks'],
            lock_depth=lock_depth,
            now=self._clock(),
            max_items=settings.max_pack_items,
            max_union_keys=settings.max_union_keys,
        )
