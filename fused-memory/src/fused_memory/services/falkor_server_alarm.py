"""Alarm once when FalkorDB restarts, its settings fall short, or it stays unreadable while fused-memory keeps running (task 7797).

Read-only: INFO and CONFIG GET reads, never a SET. FalkorDB is shared by every
project, so each alarm files ONE record into the primary project's queue,
never one per project.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from types import MappingProxyType
from typing import Protocol, TypeVar

from fused_memory.backends.falkor_server_identity import FalkorServerIdentity
from fused_memory.backends.falkor_server_settings import FalkorServerSettings
from fused_memory.config.schema import FalkorServerAlarmConfig
from fused_memory.middleware._folded_escalation import file_folded_escalation

logger = logging.getLogger(__name__)

#: One constant: the queue's fold is role-scoped, so a varied role would never fold.
_AGENT_ROLE = 'fused-memory/falkordb-server-alarm'
_CATEGORY = 'risk_identified'
_LOG_LABEL = 'falkordb_server_alarm'
#: Absorbs INFO's whole-second uptime and small wall-clock steps.
_UPTIME_SLACK = timedelta(seconds=10)
_CRASH_GREP = "docker logs docker-falkordb-1 | grep -a 'crashed by signal'"
_RUNBOOK = 'OPERATIONS.md "FalkorDB settings and the recreate gate"'

_T = TypeVar('_T')


class FalkorServerReads(Protocol):
    async def read_server_identity(self) -> FalkorServerIdentity: ...

    async def read_server_settings(self) -> FalkorServerSettings: ...


class FalkorAlarmKind(Enum):
    RESTART = 'restart'
    SETTINGS_SHORTFALL = 'settings_shortfall'
    UNREADABLE = 'unreadable'


@dataclass(frozen=True)
class FalkorAlarm:
    kind: FalkorAlarmKind
    summary: str
    detail: str
    suggested_action: str


@dataclass(frozen=True)
class _Filing:
    anchor_task_id: str
    folds: bool


#: One anchor per condition, so an open record of one never silences another.
#: A restart never folds: each crash carries its own run_id and evidence.
_FILINGS: Mapping[FalkorAlarmKind, _Filing] = MappingProxyType({
    FalkorAlarmKind.RESTART: _Filing('falkordb-restart', folds=False),
    FalkorAlarmKind.SETTINGS_SHORTFALL: _Filing('falkordb-settings-shortfall', folds=True),
    FalkorAlarmKind.UNREADABLE: _Filing('falkordb-unreadable', folds=True),
})

ANCHOR_TASK_IDS: Mapping[FalkorAlarmKind, str] = MappingProxyType(
    {kind: filing.anchor_task_id for kind, filing in _FILINGS.items()}
)


@dataclass(frozen=True)
class _Reading:
    identity: FalkorServerIdentity | None
    settings: FalkorServerSettings | None
    read_errors: tuple[str, ...]


@dataclass(frozen=True)
class _WatchState:
    alarmed_run_id: str | None = None
    alarmed_shortfalls: tuple[str, ...] = ()
    unreadable_since: datetime | None = None
    unreadable_alarmed: bool = False


def _iso(moment: datetime) -> str:
    return f'{moment.astimezone(UTC):%Y-%m-%dT%H:%M:%SZ}'


def _render_restart(
    identity: FalkorServerIdentity, now: datetime, lifetime: timedelta,
) -> FalkorAlarm:
    started = now - timedelta(seconds=identity.uptime_seconds)
    return FalkorAlarm(
        FalkorAlarmKind.RESTART,
        summary=(
            f'FalkorDB restarted at {_iso(started)} while fused-memory kept running: '
            f'a crash or a manual restart (run_id {identity.run_id})'
        ),
        detail='\n'.join((
            f'run_id={identity.run_id}',
            f'falkordb_uptime_seconds={identity.uptime_seconds}',
            f'falkordb_started_at={_iso(started)}',
            f'fused_memory_uptime_seconds={int(lifetime.total_seconds())}',
            f'observed_at={_iso(now)}',
            'A planned recreate through scripts/falkordb_aof_gate.py runs in '
            "fused-memory's ExecStartPre, before fused-memory starts, so it never "
            'trips this alarm. This alarm read only INFO and CONFIG GET and set nothing.',
        )),
        suggested_action=(
            f'Run `{_CRASH_GREP}` to tell a crash (keep the report that follows the '
            'line) from a manual restart. Then check get_status '
            f'graphiti.server_settings; a shortfall files its own alarm ({_RUNBOOK}).'
        ),
    )


def _render_shortfall(settings: FalkorServerSettings, now: datetime) -> FalkorAlarm:
    status = settings.to_status()
    return FalkorAlarm(
        FalkorAlarmKind.SETTINGS_SHORTFALL,
        summary=(
            'FalkorDB server settings fall short of what fused-memory expects: '
            + '; '.join(settings.shortfalls)
        ),
        detail='\n'.join((
            *(
                f'{key}={status[key]}'
                for key in ('graph_timeout_ms', 'expected_graph_timeout_ms', 'appendonly', 'read_errors')
            ),
            f'observed_at={_iso(now)}',
            'fused-memory reads these and never sets them (refuse-and-report); the '
            'durable settings live in fused-memory/docker/docker-compose.yml.',
        )),
        suggested_action=(
            f'Follow {_RUNBOOK}. fused-memory never sets these settings, and a runtime '
            'CONFIG SET is only a stop-gap until the next restart.'
        ),
    )


def _render_unreadable(errors: tuple[str, ...], since: datetime, now: datetime) -> FalkorAlarm:
    waited = int((now - since).total_seconds())
    return FalkorAlarm(
        FalkorAlarmKind.UNREADABLE,
        summary=f'FalkorDB has been unreadable for {waited}s since {_iso(since)}: {errors[0]}',
        detail='\n'.join((
            f'since={_iso(since)}',
            f'observed_at={_iso(now)}',
            *(f'read_error={error}' for error in errors),
        )),
        suggested_action=(
            'Check `docker ps -a --filter name=docker-falkordb-1`. If '
            '`docker exec docker-falkordb-1 redis-cli INFO persistence` shows loading:1, '
            f'it is still loading its data: wait. Otherwise run `{_CRASH_GREP}` and '
            f'follow {_RUNBOOK}.'
        ),
    )


def _restart_transition(
    alarmed_run_id: str | None,
    identity: FalkorServerIdentity | None,
    *,
    started_at: datetime,
    now: datetime,
) -> tuple[str | None, FalkorAlarm | None]:
    """A server younger than fused-memory restarted under it; alarm once per run_id."""
    if identity is None or identity.run_id == alarmed_run_id:
        return alarmed_run_id, None
    lifetime = now - started_at
    if timedelta(seconds=identity.uptime_seconds) + _UPTIME_SLACK >= lifetime:
        return alarmed_run_id, None
    return identity.run_id, _render_restart(identity, now, lifetime)


def _shortfall_transition(
    alarmed: tuple[str, ...], settings: FalkorServerSettings | None, *, now: datetime,
) -> tuple[tuple[str, ...], FalkorAlarm | None]:
    """Alarm once per distinct shortfall text; only a fully ok read re-arms it."""
    if settings is None:
        return alarmed, None
    if settings.ok:
        return (), None
    shortfalls = settings.shortfalls
    if not shortfalls or shortfalls == alarmed:
        return alarmed, None
    return shortfalls, _render_shortfall(settings, now)


def _unreadable_transition(
    since: datetime | None,
    alarmed: bool,
    read_errors: tuple[str, ...],
    *,
    now: datetime,
    patience: timedelta,
) -> tuple[datetime | None, bool, FalkorAlarm | None]:
    """An episode of read errors alarms once it outlasts *patience*; a clean read ends it."""
    if not read_errors:
        return None, False, None
    since = since or now
    if alarmed or now - since < patience:
        return since, alarmed, None
    return since, True, _render_unreadable(read_errors, since, now)


def _advance(
    state: _WatchState,
    reading: _Reading,
    *,
    started_at: datetime,
    now: datetime,
    patience: timedelta,
) -> tuple[_WatchState, tuple[FalkorAlarm, ...]]:
    run_id, restart = _restart_transition(
        state.alarmed_run_id, reading.identity, started_at=started_at, now=now,
    )
    shortfalls, shortfall = _shortfall_transition(
        state.alarmed_shortfalls, reading.settings, now=now,
    )
    since, unreadable_alarmed, unreadable = _unreadable_transition(
        state.unreadable_since, state.unreadable_alarmed, reading.read_errors,
        now=now, patience=patience,
    )
    next_state = _WatchState(
        alarmed_run_id=run_id,
        alarmed_shortfalls=shortfalls,
        unreadable_since=since,
        unreadable_alarmed=unreadable_alarmed,
    )
    return next_state, tuple(a for a in (restart, shortfall, unreadable) if a is not None)


def file_falkor_alarm(project_root: str | None, alarm: FalkorAlarm) -> str | None:
    """File *alarm* under its kind's anchor in *project_root*'s queue. Never raises."""
    filing = _FILINGS[alarm.kind]
    return file_folded_escalation(
        project_root,
        anchor_task_id=filing.anchor_task_id,
        dedupe=filing.folds,
        agent_role=_AGENT_ROLE,
        category=_CATEGORY,
        severity='blocking',
        summary=alarm.summary,
        detail=alarm.detail,
        suggested_action=alarm.suggested_action,
        logger=logger,
        log_label=_LOG_LABEL,
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


class FalkorServerAlarm:
    """Reads the live FalkorDB server each check and files what changed for the worse.

    fused-memory's lifetime is counted from construction, which run_server does
    after GraphitiBackend.initialize() has already reached FalkorDB.
    """

    def __init__(
        self,
        reads: FalkorServerReads,
        *,
        project_root: str | None,
        config: FalkorServerAlarmConfig,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._reads = reads
        self._project_root = project_root
        self._config = config
        self._clock = clock
        self._started_at = clock()
        self._state = _WatchState()

    async def check(self) -> tuple[FalkorAlarm, ...]:
        """Read once, alarm on each newly bad condition, and file it. Never raises."""
        reading = await self._read()
        was_unreadable_alarmed = self._state.unreadable_alarmed
        self._state, alarms = _advance(
            self._state, reading, started_at=self._started_at, now=self._clock(),
            patience=timedelta(seconds=self._config.unreadable_alarm_after_seconds),
        )
        if was_unreadable_alarmed and self._state.unreadable_since is None:
            logger.info('%s: FalkorDB is readable again', _LOG_LABEL)
        for alarm in alarms:
            logger.error('%s: %s', _LOG_LABEL, alarm.summary)
            try:
                await asyncio.to_thread(file_falkor_alarm, self._project_root, alarm)
            except Exception:
                logger.exception('%s: could not file the %s alarm', _LOG_LABEL, alarm.kind.value)
        return alarms

    async def run(self, interval_seconds: float) -> None:
        """Check every *interval_seconds* until cancelled; a failed check is logged, never fatal."""
        try:
            while True:
                await asyncio.sleep(interval_seconds)
                try:
                    await self.check()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception('%s: check failed', _LOG_LABEL)
        except asyncio.CancelledError:
            return

    async def _read(self) -> _Reading:
        identity, identity_errors = await self._bounded(
            'INFO server identity', self._reads.read_server_identity,
        )
        settings, settings_errors = await self._bounded(
            'CONFIG GET settings', self._reads.read_server_settings,
        )
        reported = settings.read_errors if settings is not None else ()
        return _Reading(identity, settings, identity_errors + settings_errors + reported)

    async def _bounded(
        self, label: str, read: Callable[[], Awaitable[_T]],
    ) -> tuple[_T | None, tuple[str, ...]]:
        timeout = self._config.read_timeout_seconds
        try:
            return await asyncio.wait_for(read(), timeout), ()
        except TimeoutError:
            error = f'{label}: no answer within {timeout:g} s'
        except Exception as exc:
            error = f'{label}: {exc!r}'
        logger.warning('%s: could not read FalkorDB %s', _LOG_LABEL, error)
        return None, (error,)


def start_falkor_server_alarm(
    reads: FalkorServerReads, config: FalkorServerAlarmConfig, *, project_root: str | None,
) -> asyncio.Task[None]:
    """Start the alarm loop; fused-memory's lifetime is counted from this call."""
    alarm = FalkorServerAlarm(reads, project_root=project_root, config=config)
    logger.info(
        '%s: watching FalkorDB every %gs, alarming after %gs unreadable, filing into '
        'project_root=%r',
        _LOG_LABEL, config.check_interval_seconds, config.unreadable_alarm_after_seconds,
        project_root,
    )
    return asyncio.create_task(
        alarm.run(config.check_interval_seconds), name='falkor_server_alarm',
    )
