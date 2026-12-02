"""Report a verify that wanted a warm lane and built cold.

Leo's ruling (2026-11-23, task 11488): builds should not run on cold lanes, so
the fallbacks are driven to zero. A fallback still builds cold, and it also
escalates, so its cause is root-caused. :meth:`ColdFallbackReporter.report` is
the one way a site reports one.

This docstring is the single statement of which cold builds are fallbacks.

FALLBACK, reported:

- ``git_ops.py::GitOps.acquire_spec_lane`` with the spec pool exhausted, and
  ``git_ops.py::GitOps._spec_lane_cold_fallback`` (storage absent, worktree
  add, reset, clean or seed failure): site ``spec_lane``. Both
  ``merge_lane/liveness.py::_acquire_warm_verify_worktree`` and the local arm
  of ``merge_lane/liveness.py::acquire_chain_build_lane`` reach these arms.
- ``git_ops.py::GitOps.ephemeral_worktree`` with ``warm_seed=True`` whose seed
  did not happen while ``GitOps.pool_in_use()``: site ``main_probe_seed`` for
  the MAIN_PROBE, ``main_sweep_seed`` for a WARM-mode
  ``verify.py::run_main_tip_sweep``.
- ``merge_lane/screen.py::MergeScreen._enter_tree`` falling back from its
  ``_screen-merger`` lane: site ``merge_screen_lane``.
- A remote task verify whose result carries a ``host_lane_note`` and kept
  nothing: ``cli.py::_verify_task_body`` ran in a throwaway, or a lane lost its
  kept build. The executing host has no queue, so the dispatcher reports it
  through ``task_verify_lane_alarm.py::DegradedLaneAlarm``: site
  ``task_verify_lane``, with the remote verify host as the record's host.

DELIBERATE, never reported:

- ``cli.py::_verify_task_body`` with ``task_verify_lanes == 0``, and a lane run
  with ``host_lane`` set, no note and nothing kept (a new or reset lane's
  first run).
- ``GitOps.acquire_spec_lane`` with no spec pool configured.
- The remote arm of ``merge_lane/liveness.py::acquire_chain_build_lane``.
- ``merge_lane/liveness.py::drift_check_lane`` with no pool. With a pool it
  defers the drift check and never builds cold.
- ``merge_lane/shadow.py::_run_cold_shadow_verify_suite`` and
  ``merge_lane/shadow.py::_run_cold_shadow_verify``.
- ``merge_lane/liveness.py::_acquire_warm_verify_worktree`` when the inv.6
  safety valve is due or the persistent knob is off.
- ``GitOps.ephemeral_worktree(warm_seed=True)`` with no pool in use, and the
  COLD-mode sweep and failure confirm, which pass ``warm_seed=False``.
- ``git_ops.py::GitOps.create_ephemeral_verify_worktree``, the cold primitive
  every deliberate caller above builds in. It never reports.

Not a build site: ``merge_lane/worker.py::_rebased_head_worktree`` mints the
merge worktree that dispatch swaps through ``_acquire_warm_verify_worktree``.
"""

from __future__ import annotations

import logging
import socket
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum, unique
from typing import TYPE_CHECKING

from escalation.categories import EscalationCategory
from escalation.file_or_refresh import RefreshableAlarm, file_or_refresh

from orchestrator.event_store import EventType

if TYPE_CHECKING:
    from pathlib import Path

    from escalation.queue import EscalationQueue

    from orchestrator.event_store import EventStore
    from orchestrator.warm_lane_pool import WarmLanePoolCensus

logger = logging.getLogger(__name__)

HANDLER_GUIDANCE_PATH = 'skills/_shared/cold-build-fallback-investigation.md'
COLD_FALLBACK_ROLE = 'orchestrator-cold-fallback'
COLD_FALLBACK_RULING = (
    "Leo's ruling 2026-11-23: a verify that wanted a warm lane builds cold AND escalates, "
    'so the fallbacks are driven to zero. Root-cause this cold build; if an owning task '
    'exists, link it; if unowned and clear-cut, file a fix task; if complex or ambiguous, '
    f'file a design-discussion gate. The procedure is at {HANDLER_GUIDANCE_PATH}.'
)
_SENTINEL_PREFIX = '__cold_build_fallback__'
_RECENT_LIMIT = 10


@unique
class ColdFallbackSite(StrEnum):
    SPEC_LANE = 'spec_lane'
    MAIN_PROBE_SEED = 'main_probe_seed'
    MAIN_SWEEP_SEED = 'main_sweep_seed'
    MERGE_SCREEN_LANE = 'merge_screen_lane'
    TASK_VERIFY_LANE = 'task_verify_lane'


@unique
class ShortfallReason(StrEnum):
    POOL_EXHAUSTED = 'pool_exhausted'
    POOL_STORAGE_ABSENT = 'pool_storage_absent'
    WORKTREE_ADD_FAILED = 'worktree_add_failed'
    RESET_FAILED = 'reset_failed'
    CLEAN_FAILED = 'clean_failed'
    SEED_FAILED = 'seed_failed'
    SEED_RAISED = 'seed_raised'
    WARM_BASE_ABSENT = 'warm_base_absent'
    WARM_BASE_INDETERMINATE = 'warm_base_indeterminate'
    LANE_BUSY = 'lane_busy'
    LANE_PREPARE_FAILED = 'lane_prepare_failed'
    NO_FREE_LANE = 'no_free_lane'
    LANE_ROOT_UNAVAILABLE = 'lane_root_unavailable'
    KEPT_DROPPED_LOW_DISK = 'kept_dropped_low_disk'
    LANE_RECREATED = 'lane_recreated'


@dataclass(frozen=True)
class WarmShortfall:
    """Why a wanted warm lane was not obtained."""

    reason: ShortfallReason
    detail: str = ''

    def render(self) -> str:
        return self.detail or self.reason.value


@dataclass(frozen=True)
class ColdFallback:
    """One verify that wanted a warm lane and built cold."""

    site: ColdFallbackSite
    reason: ShortfallReason
    detail: str
    project_id: str
    host: str
    commit: str
    wanted_lane: str
    pool_census: WarmLanePoolCensus | None
    occurred_at: datetime

    def event_data(self) -> dict[str, str | None]:
        return {
            'site': self.site.value,
            'reason': self.reason.value,
            'detail': self.detail,
            'project_id': self.project_id,
            'host': self.host,
            'commit': self.commit,
            'wanted_lane': self.wanted_lane,
            'pool_census': self._census_text(),
            'occurred_at': self.occurred_at.isoformat(),
        }

    def occurrence_line(self) -> str:
        census = self._census_text()
        census_part = f' census[{census}]' if census else ''
        return (
            f'{self.occurred_at.isoformat()} host={self.host} commit={self.commit} '
            f'wanted_lane={self.wanted_lane}{census_part}: {self.detail}'
        )

    def _census_text(self) -> str | None:
        return self.pool_census.render() if self.pool_census is not None else None


def cold_fallback_sentinel(site: ColdFallbackSite, reason: ShortfallReason) -> str:
    return f'{_SENTINEL_PREFIX}{site.value}__{reason.value}'


def alarm_for(site: ColdFallbackSite, reason: ShortfallReason) -> RefreshableAlarm:
    return RefreshableAlarm(
        task_id=cold_fallback_sentinel(site, reason),
        level=1,
        agent_role=COLD_FALLBACK_ROLE,
        severity='blocking',
        category=EscalationCategory.COLD_BUILD_FALLBACK,
        suggested_action=COLD_FALLBACK_RULING,
    )


@dataclass
class _OccurrenceWindow:
    """The occurrences of one (site, reason) its pending record covers, as this process saw them.

    The first, the latest few, and a count.
    """

    first: ColdFallback
    recent: deque[ColdFallback]
    count: int = field(default=0)

    def add(self, record: ColdFallback) -> None:
        self.recent.append(record)
        self.count += 1


def _render_summary(record: ColdFallback) -> str:
    return (
        f'Cold build fallback: {record.site.value}/{record.reason.value} '
        f'at {record.commit[:12]} on {record.host}'
    )


def _render_detail(latest: ColdFallback, window: _OccurrenceWindow) -> str:
    lines = [
        'A verify wanted a warm lane and built cold.',
        f'site={latest.site.value} reason={latest.reason.value} project={latest.project_id}',
        f'Occurrences of this record this orchestrator process saw: {window.count}. Every '
        f"occurrence is a '{EventType.cold_build_fallback.value}' event in the project's runs.db.",
    ]
    if window.count > len(window.recent):
        lines.append(f'First: {window.first.occurrence_line()}')
    lines.append(f'Latest {len(window.recent)}:')
    lines.extend(f'- {record.occurrence_line()}' for record in window.recent)
    return '\n'.join(lines)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def reporter_or_log_only(
    reporter: ColdFallbackReporter | None, *, project_root: Path,
) -> ColdFallbackReporter:
    """*reporter*, else one that is never bound and so only logs: the default where no harness builds the site.

    *project_root* is read only for that default, so a site handed a reporter never touches it.
    """
    return reporter if reporter is not None else ColdFallbackReporter(project_id=project_root.name)


class ColdFallbackReporter:
    """Logs, emits and escalates each cold-build fallback.

    Built before the escalation queue and event store exist, and bound to them
    once by :meth:`bind`. Until then it only logs. :meth:`report` never raises.
    """

    def __init__(
        self,
        *,
        project_id: str,
        host: str | None = None,
        clock: Callable[[], datetime] = _utc_now,
        recent_limit: int = _RECENT_LIMIT,
    ) -> None:
        self._project_id = project_id
        self._host = host if host is not None else socket.gethostname()
        self._clock = clock
        self._recent_limit = recent_limit
        self._queue: EscalationQueue | None = None
        self._event_store: EventStore | None = None
        self._filing_claimant_run_id: str | None = None
        self._windows: dict[tuple[ColdFallbackSite, ShortfallReason], _OccurrenceWindow] = {}

    def bind(
        self,
        *,
        escalation_queue: EscalationQueue,
        event_store: EventStore | None,
        filing_claimant_run_id: str | None,
    ) -> None:
        self._queue = escalation_queue
        self._event_store = event_store
        self._filing_claimant_run_id = filing_claimant_run_id

    def report(
        self,
        site: ColdFallbackSite,
        shortfall: WarmShortfall,
        *,
        commit: str,
        wanted_lane: str,
        pool_census: WarmLanePoolCensus | None = None,
        host: str | None = None,
    ) -> ColdFallback:
        record = ColdFallback(
            site=site,
            reason=shortfall.reason,
            detail=shortfall.render(),
            project_id=self._project_id,
            host=host if host is not None else self._host,
            commit=commit,
            wanted_lane=wanted_lane,
            pool_census=pool_census,
            occurred_at=self._clock(),
        )
        logger.warning(
            'cold build fallback: site=%s reason=%s commit=%s host=%s wanted_lane=%s: %s',
            site.value, record.reason.value, commit, record.host, wanted_lane, record.detail,
        )
        self._emit(record)
        self._file(record)
        return record

    def _emit(self, record: ColdFallback) -> None:
        if self._event_store is None:
            return
        try:
            self._event_store.emit(EventType.cold_build_fallback, data=record.event_data())
        except Exception as exc:
            logger.warning('cold_fallback: event emit failed: %r', exc, exc_info=True)

    def _file(self, record: ColdFallback) -> None:
        if self._queue is None:
            return
        try:
            alarm = alarm_for(record.site, record.reason)
            window = self._window_for(record, alarm, self._queue)
            file_or_refresh(
                self._queue,
                alarm,
                summary=_render_summary(record),
                detail=_render_detail(record, window),
                filing_claimant_run_id=self._filing_claimant_run_id,
            )
        except Exception as exc:
            logger.warning(
                'cold_fallback: filing the %s/%s escalation failed: %r',
                record.site.value, record.reason.value, exc, exc_info=True,
            )

    def _window_for(
        self, record: ColdFallback, alarm: RefreshableAlarm, queue: EscalationQueue,
    ) -> _OccurrenceWindow:
        """*record* added to its key's window, restarted when the key has no pending record.

        So a record filed after a close never repeats the occurrences the closed one covered.
        """
        key = (record.site, record.reason)
        window = self._windows.get(key)
        if window is None or not queue.get_by_task(alarm.task_id, status='pending', level=alarm.level):
            window = _OccurrenceWindow(first=record, recent=deque(maxlen=self._recent_limit))
            self._windows[key] = window
        window.add(record)
        return window
