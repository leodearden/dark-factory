"""Entry point for the Fused Memory MCP server."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import logging
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from dotenv import load_dotenv

load_dotenv()

from functools import partial  # noqa: E402

from shared.systemd_listeners import take_systemd_listeners  # noqa: E402

from fused_memory.config.checkout_anchor import (  # noqa: E402  # debt: task 10130
    resolve_data_dir,
)
from fused_memory.config.schema import (  # noqa: E402
    DedupOutageDetectorConfig,
    FusedMemoryConfig,
)
from fused_memory.embedder.endpoint_probe import (  # noqa: E402  # debt: task 10130
    EmbedderEndpointProbe,
)
from fused_memory.maintenance.rebuild_summaries import (  # noqa: E402  # debt: ticket tkt_0RWT5KQG42DBD4GM4C51E2Y7NT
    RebuildResult,
)
from fused_memory.models.invocation_ledger import (  # noqa: E402  # debt: task 10130
    invocations_ledger_path,
)
from fused_memory.reconciliation.audit_trail_rotation import (  # noqa: E402
    memory_service_archive,
)
from fused_memory.reconciliation.consolidation_gate import (  # noqa: E402
    closure_exists_probe,
)
from fused_memory.server.boundary_guards import (  # noqa: E402  # debt: task 10130
    install_boundary_guards,
)
from fused_memory.server.markup_residue_spool import (  # noqa: E402  # debt: task 10130
    MarkupResidueSpool,
)
from fused_memory.server.tools import (  # noqa: E402
    _checkpoint_overrides_db_if_exists,
    create_mcp_server,
    per_use_prefix_resolver,
)
from fused_memory.server.wal_status import (  # noqa: E402
    CHECKPOINT_STATUS as _CHECKPOINT_STATUS,
)
from fused_memory.services.memory_service import MemoryService  # noqa: E402

if TYPE_CHECKING:
    from shared.cost_store import CostStore
    from shared.usage_gate import UsageGate
    from shared.uuid_prefix_guard import PrefixResolver

    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
    from fused_memory.middleware.pack_ledger import PackLedger
    from fused_memory.middleware.pack_sweep import PackSweep, TaskRows
    from fused_memory.middleware.task_interceptor import TaskInterceptor
    from fused_memory.middleware.ticket_janitor import TicketJanitor
    from fused_memory.middleware.ticket_store import TicketStore
    from fused_memory.reconciliation.event_queue import EventQueue
    from fused_memory.reconciliation.harness import ReconciliationHarness
    from fused_memory.reconciliation.journal import ReconciliationJournal
    from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
    from fused_memory.reconciliation.sqlite_watchdog import SqliteWatchdog
    from fused_memory.server.embedded_uvicorn import EmbeddedUvicornServer
    from fused_memory.server.topic_cluster_store import TopicClusterStore
    from fused_memory.services.consolidation_ops import MemoryUpdater
    from fused_memory.services.journal_growth_alarm import JournalGrowthAlarm
    from fused_memory.services.mem0_retry_backlog_alarm import Mem0RetryBacklogChecker
    from fused_memory.services.mem0_write_retry import Mem0RetryRunner, OnMem0Landed
    from fused_memory.services.write_journal import WriteJournal

    class _Mem0WriteDurabilityService(
        Mem0RetryRunner, Mem0RetryBacklogChecker, MemoryUpdater, Protocol
    ):
        """What startup recovery, the Mem0 retry loop and their supersession landing hook read of the memory service."""

        async def recover_mem0_intents(
            self, *, on_landed: OnMem0Landed | None = None
        ) -> object: ...

    class _FollowupHoldBackfiller(Protocol):
        """What the startup follow-up hold backfill calls on the task interceptor."""

        async def backfill_followup_holds(self, project_root: str, *, known_roots: Sequence[str]) -> int: ...

    class _FollowupRepromoter(Protocol):
        """What the follow-up repromote sweep calls on the task interceptor."""

        async def repromote_followup_holds(
            self, project_root: str, *, known_roots: Sequence[str],
        ) -> tuple[int, ...]: ...

# Logging
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    stream=sys.stderr,
)
logging.getLogger('uvicorn.access').setLevel(logging.WARNING)
logging.getLogger('mcp.server.streamable_http_manager').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# Maximum seconds to wait for harness_loop_task to honour cancellation before
# giving up and continuing with the rest of the shutdown sequence.
_HARNESS_CANCEL_TIMEOUT = 25.0

# Per-step cleanup budget inside _graceful_shutdown. Harness step uses
# _HARNESS_CANCEL_TIMEOUT instead; the memory_service.close step uses
# _MEMORY_CLOSE_STEP_TIMEOUT; all other steps are capped by this.
_CLEANUP_STEP_TIMEOUT = 5.0

# Per-step budget for the memory_service.close step specifically (task 2701).
# MemoryService.close() runs its sub-closes sequentially, each individually
# time-boxed, so this outer step budget must dominate their sum,
# services/memory_service.py::MemoryService.close_budget_secs, with margin.
# 20s does and fits inside _FORCE_EXIT_BUDGET's existing headroom (the
# worst-case step sum below rises to 70s <= 75s) while leaving
# graceful+force<systemd untouched —
# so the schema.py _MIRROR_* mirror and the systemd-template parity test stay
# valid. Guarded by TestShutdownBudgetArithmetic in tests/test_server_shutdown.py.
_MEMORY_CLOSE_STEP_TIMEOUT = 20.0

# Total wall-clock budget between _graceful_shutdown starting and a hard
# os._exit(1) firing from a background thread. Must exceed the sum of per-step
# timeouts plus headroom so clean shutdowns never trip it.
# Worst case (Fix A): drain(5)+close(5)+sqlite_watchdog(5)+event_queue(5)
# +harness_cancel(25)+memory_close(20)+journal_close(5) = 70s; +5s headroom = 75.
_FORCE_EXIT_BUDGET = 75.0

# A repeat stop signal this soon after the first is the same stop delivered
# twice; the measurement behind the value is in the module docstring of
# fused-memory/tests/test_server_shutdown.py. Must stay below the drain, or a
# deliberate second signal could not force exit during it. Enforced by
# TestShutdownBudgetArithmetic in tests/test_server_shutdown.py.
_OPERATOR_STOP_REPEAT_WINDOW_SECS = 3.0

# Mirrors TimeoutStopSec=90 in the committed systemd unit template
# (scripts/fused-memory.service.template). Invariant (survey finding D1):
# ServerConfig.graceful_shutdown_timeout + _FORCE_EXIT_BUDGET must stay under
# this value so the in-process force-exit watchdog provably fires before
# systemd SIGKILLs the cgroup — preserving exit-code control (exit 0 for
# operator stop; see _operator_stop_received). Enforced by
# TestShutdownBudgetArithmetic in tests/test_server_shutdown.py.
_SYSTEMD_TIMEOUT_STOP_SECS = 90.0

# systemd watchdog heartbeat interval. The dedicated OS thread
# (_watchdog_thread_loop, task 1731 root-cause fix) pings every
# _WATCHDOG_INTERVAL independent of asyncio loop scheduling, so a
# busy/blocked loop cannot delay the ping past WatchdogSec.
# WatchdogSec=120 in the committed unit template; this interval is
# intentionally 12× smaller to give plenty of margin.
_WATCHDOG_INTERVAL = 10.0

# Periodic WAL TRUNCATE checkpoint interval. The 2026-05-13 incident
# (see docs/task-recovery-2026-05-13/) was caused in part by SQLite's
# default auto-checkpoint stalling for ~60 hours under reader pressure,
# letting the WAL accumulate ~3 days of un-checkpointed writes. The
# periodic loop below TRUNCATEs each store's WAL on a known cadence so
# the on-disk main DB advances independent of reader-snapshot pinning.
# 5 min is short enough to bound recovery work on crash to a small
# WAL window, long enough to avoid I/O churn under steady load.
_CHECKPOINT_INTERVAL = 300.0

# Most recent per-store checkpoint result lives in
# :mod:`fused_memory.server.wal_status` (imported at top of file as
# ``_CHECKPOINT_STATUS``) so both this module (writer — periodic loop)
# and ``tools.py`` (reader — the ``get_wal_status`` MCP tool) share
# state without a circular import.

# Event-loop lag heartbeat sampling interval (task 3778). Deliberately much
# shorter than _thread_monitor's 60s: the signal is how late a timer actually
# ran, so a stall is only measured when it OVERLAPS a deadline. At 5s, a 15-43s
# wedge overlaps several deadlines and is reported at close to full magnitude;
# at 60s it would be caught roughly half the time and under-reported.
_LOOP_LAG_INTERVAL = 5.0

# How many consecutive BELOW-threshold samples pass before one routine INFO
# heartbeat is emitted (12 x 5s ≈ 60s, matching _thread_monitor's cadence).
# Frequent sampling is what makes a stall observable; logging every one of
# those samples would be ~17k INFO lines a day. Threshold CROSSINGS bypass
# this entirely and are always reported on the sample they occur (INV-4
# loud-over-silent) — the throttle only bounds routine chatter.
_LOOP_LAG_INFO_EVERY = 12


def _sd_notify(state: str) -> None:
    """Send a single message to systemd's notify socket (no-op if unset).

    Implements the sd_notify protocol directly so we don't need a
    python-systemd / cysystemd dependency. Silent on failure: systemd
    integration is advisory and must never break local-dev runs.
    """
    addr = os.environ.get('NOTIFY_SOCKET')
    if not addr:
        return
    # Abstract-namespace sockets are advertised with a leading "@".
    if addr.startswith('@'):
        addr = '\0' + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode('utf-8'), addr)
    except OSError:
        logger.exception('sd_notify failed (state=%s)', state)


_shutdown_watchdog: threading.Timer | None = None

# Set by the operator-stop signal handler (Fix B). main() reads this in its
# finally clause to choose between exit 0 (operator wanted stop — let systemd
# leave the service stopped) and exit 1 (cascade — let Restart=on-failure fire).
_operator_stop_received: bool = False


def _arm_force_exit(budget_secs: float = _FORCE_EXIT_BUDGET) -> None:
    """Start a daemon timer that hard-exits the process after `budget_secs`.

    Idempotent. Runs in a separate OS thread so it fires even if the asyncio
    loop is wedged or deadlocked. Covers the case where _graceful_shutdown
    hangs or non-daemon third-party threads (e.g. mem0 PostHog consumers)
    keep the interpreter alive after asyncio.run() returns.
    """
    global _shutdown_watchdog
    if _shutdown_watchdog is not None:
        return

    def _force_exit() -> None:
        # Write directly to stderr — logger may already be torn down.
        sys.stderr.write(
            f'[fused-memory] shutdown watchdog fired after {budget_secs}s — os._exit(1)\n'
        )
        sys.stderr.flush()
        os._exit(1)

    t = threading.Timer(budget_secs, _force_exit)
    t.daemon = True
    t.start()
    _shutdown_watchdog = t


def _cancel_force_exit() -> None:
    """Cancel the force-exit watchdog (call after clean asyncio.run exit)."""
    global _shutdown_watchdog
    if _shutdown_watchdog is not None:
        _shutdown_watchdog.cancel()
        _shutdown_watchdog = None


def _watchdog_thread_loop(stop_event: threading.Event, interval: float) -> None:
    """Drive the systemd WATCHDOG=1 heartbeat from a dedicated OS thread.

    Runs on its own thread so a busy/blocked asyncio loop cannot delay the
    heartbeat past WatchdogSec (task 1731 root-cause fix).

    Pings _sd_notify('WATCHDOG=1') immediately on entry, then uses
    Event.wait(interval) as a stoppable sleep — stop_event.set() ends the
    loop promptly during shutdown with no busy-wait and no up-to-interval
    shutdown delay.

    Any unexpected exception from _sd_notify is caught, logged, and the
    loop continues — a single failed ping is observable in logs/journal
    but does not silently kill the heartbeat thread (which would
    re-introduce the SIGABRT regression this fix targets).
    Note: _sd_notify already swallows OSError internally; this guard
    catches anything unexpected that escapes it.
    """
    while True:
        try:
            _sd_notify('WATCHDOG=1')
        except Exception:
            logger.exception(
                'Unexpected exception in watchdog heartbeat thread; '
                'heartbeat ping lost, continuing (task 1731)',
            )
        if stop_event.wait(interval):
            return


# Module-level handles for the dedicated watchdog heartbeat thread.
# Both are None when the thread is not running.
_watchdog_thread: threading.Thread | None = None
_watchdog_stop_event: threading.Event | None = None


def _start_watchdog_thread(interval: float = _WATCHDOG_INTERVAL) -> bool:
    """Start the dedicated systemd watchdog heartbeat thread.

    Returns True if a new thread was started, False if one is already running
    or if NOTIFY_SOCKET is unset (no systemd integration active).

    Idempotent: a second call while the thread is alive returns False without
    side effects.  Mirrors the _arm_force_exit idempotency pattern.

    The spawned thread is a daemon so it can never block interpreter exit even
    if join times out (consistent with _arm_force_exit's daemon Timer).
    """
    global _watchdog_thread, _watchdog_stop_event
    if _watchdog_thread is not None and _watchdog_thread.is_alive():
        return False
    if not os.environ.get('NOTIFY_SOCKET'):
        return False
    stop_event = threading.Event()
    t = threading.Thread(
        target=_watchdog_thread_loop,
        args=(stop_event, interval),
        name='fused-memory-sd-watchdog',
        daemon=True,
    )
    t.start()
    _watchdog_thread = t
    _watchdog_stop_event = stop_event
    return True


def _stop_watchdog_thread(join_timeout: float = 2.0) -> None:
    """Stop the dedicated systemd watchdog heartbeat thread.

    Sets the stop event so the thread exits at its next Event.wait() and
    joins it (bounded by join_timeout).  Clears both module refs to None so
    a subsequent _start_watchdog_thread() can start fresh (restartable).
    """
    global _watchdog_thread, _watchdog_stop_event
    if _watchdog_stop_event is not None:
        _watchdog_stop_event.set()
    if _watchdog_thread is not None:
        _watchdog_thread.join(timeout=join_timeout)
    _watchdog_thread = None
    _watchdog_stop_event = None


async def _run_shielded(
    name: str,
    coro_factory: Callable[[], Awaitable[Any]],
    timeout: float = _CLEANUP_STEP_TIMEOUT,
) -> None:
    """Run a single cleanup step with asyncio.shield + bounded timeout.

    `coro_factory` is a zero-arg callable that returns the coroutine to run.
    Shielding decouples the cleanup task from the caller's cancellation, so
    cleanup actually makes progress even when _graceful_shutdown itself is
    running inside a cancelled task.

    On caller-cancel: we keep awaiting the shielded inner task (bounded by
    the step deadline) so cleanup completes instead of being abandoned as
    an orphan that hangs ``asyncio.run()``. If the deadline expires while
    the inner is still running, we explicitly cancel it.

    The force-exit watchdog is the ultimate backstop.
    """
    loop = asyncio.get_running_loop()
    inner_task = asyncio.ensure_future(coro_factory())
    deadline = loop.time() + timeout
    try:
        await asyncio.wait_for(asyncio.shield(inner_task), timeout=timeout)
    except asyncio.CancelledError:
        # Caller was cancelled. The shielded inner task continues running.
        # Keep waiting (bounded by remaining budget) using asyncio.wait —
        # which returns instead of raising on timeout, sidestepping the
        # re-cancel-on-every-await trap.
        while not inner_task.done():
            remaining = max(0.0, deadline - loop.time())
            if remaining <= 0:
                break
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({inner_task}, timeout=remaining)
        if not inner_task.done():
            inner_task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait({inner_task}, timeout=1.0)
        logger.warning(
            '_graceful_shutdown: %s caller cancelled, finished waiting (done=%s)',
            name,
            inner_task.done(),
        )
        # Surface a non-cancelled failure of the inner task for observability.
        if inner_task.done() and not inner_task.cancelled():
            exc = inner_task.exception()
            if exc is not None and not isinstance(exc, asyncio.CancelledError):
                logger.exception(
                    '_graceful_shutdown: %s raised (after caller-cancel)',
                    name,
                    exc_info=exc,
                )
    except TimeoutError:
        # Step exceeded its budget — cancel the inner so it can't linger
        # as a detached orphan that wedges asyncio.run().
        inner_task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait({inner_task}, timeout=1.0)
        logger.warning('_graceful_shutdown: %s timed out after %.1fs', name, timeout)
    except Exception:
        logger.exception('_graceful_shutdown: %s raised', name)


def _add_json_http_error_handler(starlette_app: Any) -> None:
    """Register a JSON error handler for HTTP exceptions on *starlette_app*.

    Without this, MCP/OAuth-discovery clients crash on ``JSON.parse("Not Found")``
    when the server returns plain-text 404s from Starlette's default handler.
    Applied to **both** the primary and recon_report Starlette apps so both
    endpoints guard against the same failure mode.

    Must be called BEFORE wrapping the app in :class:`_ASGIExceptionShield`.
    """
    from starlette.exceptions import HTTPException
    from starlette.requests import Request as StarletteRequest
    from starlette.responses import JSONResponse

    async def _json_http_error(request: StarletteRequest, exc: HTTPException) -> JSONResponse:
        return JSONResponse({'error': exc.detail}, status_code=exc.status_code)

    starlette_app.add_exception_handler(HTTPException, _json_http_error)  # type: ignore[arg-type]


def _is_shutdown_initiated() -> bool:
    """Return True once operator-initiated shutdown has begun.

    Reads the existing module-level :data:`_operator_stop_received` flag,
    which is set by the SIGTERM/SIGINT handler installed in
    :func:`_install_operator_stop_handler` (and by the pre-handler
    KeyboardInterrupt path in :func:`main`) BEFORE any graceful-shutdown
    draining begins. Used by :class:`_ASGIExceptionShield` to distinguish a
    shutdown-window failure (client-disconnect/cancellation racing the
    server going down — retryable) from an unexpected server bug
    (not retryable).
    """
    return _operator_stop_received


class _ASGIExceptionShield:
    """ASGI middleware that contains BaseException escapes from the MCP app.

    Wraps mcp.streamable_http_app() so unhandled exceptions inside a request
    (including CancelledError from client disconnect, BaseExceptionGroup from
    anyio, etc.) cannot reach the StreamableHTTPSessionManager's shared task
    group. This is the direct defence against the 2026-04-23 wedge, where a
    client-disconnect CancelledError poisoned the shared task group and
    cascaded into uvicorn's main_loop.

    Trade-off: we swallow CancelledError at this boundary to break the
    cascade. That deviates from textbook asyncio semantics but is the only
    way to keep the server up when the MCP SDK's own except-Exception guard
    lets a BaseException through. KeyboardInterrupt/SystemExit are always
    re-raised so legitimate interpreter shutdown still works.

    Once operator-initiated shutdown has begun (see :func:`_is_shutdown_initiated`),
    a request failing here is very likely a client-disconnect/cancellation
    error surfaced by the shutdown itself rather than a genuine server bug —
    so we respond 503 with a Retry-After header instead of a bare 500.
    Orchestrator clients treat {502,503,504} as retryable but not 500
    (task 2705), so this turns a clean-restart race into a retryable blip
    instead of a hard client failure.
    """

    _RESPONSE_START_500 = {
        'type': 'http.response.start',
        'status': 500,
        'headers': [(b'content-type', b'application/json')],
    }
    _RESPONSE_BODY_500 = {
        'type': 'http.response.body',
        'body': b'{"error":"Internal Server Error"}',
    }

    _SHUTDOWN_RETRY_AFTER_SECONDS = b'5'
    _RESPONSE_START_503 = {
        'type': 'http.response.start',
        'status': 503,
        'headers': [
            (b'content-type', b'application/json'),
            (b'retry-after', _SHUTDOWN_RETRY_AFTER_SECONDS),
        ],
    }
    _RESPONSE_BODY_503 = {
        'type': 'http.response.body',
        'body': b'{"error":"Server is shutting down"}',
    }

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope.get('type') != 'http':
            # lifespan / websocket — pass through untouched.
            await self.app(scope, receive, send)
            return
        response_started = False

        async def _tracking_send(message: dict) -> None:
            nonlocal response_started
            if message.get('type') == 'http.response.start':
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, _tracking_send)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            shutting_down = _is_shutdown_initiated()
            logger.exception(
                'MCP request failed (%s); emitting %s and suppressing cascade',
                type(exc).__name__,
                503 if shutting_down else 500,
            )
            if not response_started:
                with contextlib.suppress(Exception):
                    if shutting_down:
                        await send(self._RESPONSE_START_503)
                        await send(self._RESPONSE_BODY_503)
                    else:
                        await send(self._RESPONSE_START_500)
                        await send(self._RESPONSE_BODY_500)
            # Deliberate: do NOT re-raise. Letting CancelledError or any
            # other BaseException escape here is exactly what wedged the
            # server overnight.
            return


def _require_http_transport_for_reconciliation(config: Any) -> None:
    """Guard: raise if reconciliation is enabled but transport is not 'http'.

    The recon-report MCP server (PRD §9 / §11 task γ) is only started under
    the http transport.  Running reconciliation with stdio or sse transport
    would inject recon-report server URLs into stage MCP configs that point at
    a non-existent server, silently producing empty StageReports every cycle.

    Call this at the very top of run_server's reconciliation-enabled path —
    BEFORE ReconciliationHarness is constructed — so the failure is raised
    before TaskInterceptor is started or any stage is built.

    Raises:
        ValueError: if config.reconciliation is set and .enabled is True and
            config.server.transport != 'http'.
    """
    if (
        config.reconciliation
        and config.reconciliation.enabled
        and config.server.transport != 'http'
    ):
        raise ValueError(
            f"reconciliation.enabled=True requires server.transport='http' "
            f"(got '{config.server.transport}'); the recon-report MCP server "
            "is only started under the http transport."
        )


async def run_server():
    """Parse args, load config, init service, run MCP transport."""
    parser = argparse.ArgumentParser(description='Fused Memory MCP Server')
    default_config = Path(__file__).resolve().parents[3] / 'config' / 'config.yaml'
    parser.add_argument(
        '--config', type=Path, default=None,
        help='Path to YAML configuration file',
    )
    parser.add_argument(
        '--transport', choices=['stdio', 'sse', 'http'],
        help='Transport override',
    )
    parser.add_argument(
        '--stateless', action='store_true', default=None,
        help='Enable stateless HTTP mode (no session tracking)',
    )
    parser.add_argument(
        '--json-response', action='store_true', default=None,
        help='Return JSON instead of SSE for HTTP transport',
    )
    args = parser.parse_args()

    # Set CONFIG_PATH for the settings source — prefer explicit --config,
    # then existing CONFIG_PATH env var, then the built-in default.
    if args.config:
        os.environ['CONFIG_PATH'] = str(args.config)
    elif 'CONFIG_PATH' not in os.environ:
        os.environ['CONFIG_PATH'] = str(default_config)

    config = FusedMemoryConfig()
    if args.transport:
        config.server.transport = args.transport
    if args.stateless is True:
        config.server.stateless_http = True
    if args.json_response is True:
        config.server.json_response = True

    logger.info('Fused Memory MCP Server starting')
    logger.info(f'  LLM: {config.llm.provider}/{config.llm.model}')
    logger.info(f'  Embedder: {config.embedder.provider}/{config.embedder.model}')
    logger.info(f'  Graphiti: {config.graphiti.provider} ({config.graphiti.falkordb.uri})')
    logger.info(f'  Mem0/Qdrant: {config.mem0.qdrant_url}')
    logger.info(f'  Transport: {config.server.transport}')
    if config.config_overlay is not None:
        logger.info(
            '  Config overlay active: %s (keys: %s)',
            config.config_overlay.path, ', '.join(config.config_overlay.merged_keys),
        )
    embedder_probe = EmbedderEndpointProbe(config.embedder)
    embedder_probe.start()
    systemd_listeners = take_systemd_listeners()

    from fused_memory.models.scope import (
        configured_known_projects_map,
        configured_primary_root,
    )
    from fused_memory.services.journal_retention import prune_every_table_at_startup
    from fused_memory.services.write_journal import WriteJournal
    from fused_memory.services.write_ops_retention import run_periodic_write_ops_prune

    # MemoryService is constructed with its collaborators, so they come first.
    write_journal = WriteJournal(resolve_data_dir(config))
    await write_journal.initialize()

    # The registry's derivation rule lives in
    # models/scope.py::configured_known_projects_map (GraphitiBackend calls it
    # too).  This SNAPSHOT is shared with MemoryService, ProjectPrefixRegistry,
    # ReconciliationHarness and TicketJanitor (task 1164).
    _known_projects_map = configured_known_projects_map(config.taskmaster)

    # Initialize task backend (SqliteTaskBackend).
    taskmaster = None
    task_interceptor = None
    if config.taskmaster:
        taskmaster = await _build_task_backend(config.taskmaster, config.task_metadata)
        try:
            # start() opens SQLite connections lazily on first project access;
            # returns once the backend is usable.
            await taskmaster.start()
            logger.info('  Task backend: %s', type(taskmaster).__name__)
        except Exception as e:
            logger.warning(
                '  Task backend: start failed (%s), will retry on next tool call', e,
            )

    recon_stores = await _open_recon_stores(config, write_journal)
    recon_journal = recon_stores.journal if recon_stores is not None else None
    recon_ledger = recon_stores.ledger if recon_stores is not None else None

    memory_service = MemoryService(
        config,
        write_journal=write_journal,
        known_projects=_known_projects_map,
        taskmaster=taskmaster,
        recon_journal=recon_journal,
        recon_ledger=recon_ledger,
    )
    await memory_service.initialize()

    # Reconcile any crash-mid-write dual-store mem0 intents (task 2710) before
    # any writer runs; the journal is wired at construction. Idempotent — no
    # pending intents ⇒ no-op — so it is safe to run on every startup; a
    # partial dual write is thus never left SILENT.
    await _recover_mem0_intents_at_startup(memory_service)

    # Must follow mem0 intent recovery, so no still-pending intent is pruned.
    _pruned = await prune_every_table_at_startup(write_journal, config.write_journal)
    if any(_pruned.values()):
        logger.info(f'write journal retention prune at startup: {_pruned}')

    # Initialize reconciliation system
    harness_loop_task = None
    reconciliation_harness = None
    # Single curator escalator shared by both TaskInterceptor construction
    # paths — lazy per-project queue handles live inside it.
    from fused_memory.middleware.curator_escalator import CuratorEscalator
    from fused_memory.middleware.project_prefix_registry import ProjectPrefixRegistry
    from fused_memory.middleware.scope_violation_escalator import (
        ScopeViolationEscalator,
    )

    curator_escalator = CuratorEscalator(
        state_path=_resolve_curator_escalator_state_path(config),
    )

    # Multi-project path-scope guard: built from the configured project +
    # DASHBOARD_KNOWN_PROJECT_ROOTS env var so the same registry covers
    # every project the dashboard already knows about.  No extra roots
    # configured falls back to the built-in single-project dark_factory
    # registry (ProjectPrefixRegistry.default(), task 2208) — the guard
    # always runs, just against a smaller registry.
    _primary_root = configured_primary_root(config.taskmaster)
    if len(_known_projects_map) > 1:
        prefix_registry: ProjectPrefixRegistry | None = (
            ProjectPrefixRegistry.from_roots(list(_known_projects_map.values()))
        )
        scope_violation_escalator: ScopeViolationEscalator | None = (
            ScopeViolationEscalator()
        )
        _multi_project_mode = True
        logger.info(
            '  Path-scope guard: multi-project mode (%d projects)',
            len(_known_projects_map),
        )
    else:
        prefix_registry = ProjectPrefixRegistry.default()
        # Amendment (task 2208 review): construct a real escalator here too,
        # not None. Since D2 made PROSE hits universally advisory (never a
        # hard reject), single-project mode needs this so a prose misroute
        # still surfaces on the operator queue instead of passing with only
        # a `possible_scope_mismatch` metadata marker. Zero-arg construction
        # — identical to the multi-project branch above — and a no-op when
        # the optional `escalation` package isn't installed (see
        # ScopeViolationEscalator's module docstring).
        scope_violation_escalator = ScopeViolationEscalator()
        _multi_project_mode = False
        logger.info(
            '  Path-scope guard: single-project mode (dark_factory default registry; '
            'scope-violation escalations still queued; '
            'set DASHBOARD_KNOWN_PROJECT_ROOTS to enable multi-project)',
        )

    # Curator UsageGate — independent instance reading the same shared
    # accounts file the orchestrator / eval runner use. Protects the curator
    # from silent outages when its default account caps.
    # The helper closes the CostStore if UsageGate construction fails, so the
    # open aiosqlite connection never leaks even though this runs before the
    # try/finally that wraps transport.serve().
    invocations_store, curator_usage_gate = await _setup_curator_usage_gate(config)

    # Stage-2 LLM adjudicator for path-scope guard (task 1822): wired only in
    # multi-project mode when config.path_scope_adjudicator.enabled is True.
    # In single-project/back-compat mode the adjudicator is None and the guard
    # behaves exactly as before (heuristic-only, not weakened).  It borrows the
    # curator's gate and ledger store; _graceful_shutdown keeps owning the store's close.
    path_scope_adjudicator = None
    if _multi_project_mode and config.path_scope_adjudicator.enabled:
        from fused_memory.middleware.path_scope_adjudicator import PathScopeAdjudicator

        path_scope_adjudicator = PathScopeAdjudicator(
            config.path_scope_adjudicator,
            usage_gate=curator_usage_gate,
            cost_store=invocations_store,
            cwd=Path(_primary_root) if _primary_root else None,
            scope_violation_escalator=scope_violation_escalator,
        )
        logger.info('  Path-scope adjudicator: enabled (model=%s)', config.path_scope_adjudicator.model)
    else:
        logger.debug('  Path-scope adjudicator: disabled')

    event_queue = None
    sqlite_watchdog = None
    backlog_policy = None
    topic_cluster_store: TopicClusterStore | None = None
    # PRD γ (task 1546): pre-initialize so the reconciliation-enabled branch can
    # populate recon_report_state before the harness is constructed, threading the
    # SAME ReconReportState object into both ReconciliationHarness and the uvicorn
    # recon-report server. The try/finally block below reads this name; removing the
    # duplicate init at the old site avoids overwriting a value set here.
    recon_report_state: Any = None
    _pre_recon_uv_config: Any = None
    # Reviewer finding race_condition: set to an asyncio.Event when reconciliation
    # is enabled; the harness awaits it before launching the first stage subprocess.
    # Initialised to None here so the finally block and the http-transport branch
    # can reference it unconditionally.
    recon_server_ready: asyncio.Event | None = None
    # PRD γ §11: fail loudly before harness construction if reconciliation is
    # enabled but the transport cannot host the recon-report MCP server.
    _require_http_transport_for_reconciliation(config)

    if recon_stores is not None:
        from fused_memory.middleware.task_interceptor import TaskInterceptor
        from fused_memory.reconciliation.backlog_policy import BacklogPolicy
        from fused_memory.reconciliation.bulk_reset_guard import BulkResetGuard
        from fused_memory.reconciliation.event_buffer import EventBuffer
        from fused_memory.reconciliation.event_queue import EventQueue
        from fused_memory.reconciliation.harness import (
            ReconciliationHarness,
            build_reconciliation_usage_gate,
        )
        from fused_memory.reconciliation.sqlite_watchdog import SqliteWatchdog
        from fused_memory.reconciliation.targeted import TargetedReconciler

        db_path = resolve_data_dir(config) / 'reconciliation.db'
        event_buffer = EventBuffer(
            db_path=db_path,
            buffer_size_threshold=config.reconciliation.buffer_size_threshold,
            max_staleness_seconds=config.reconciliation.max_staleness_seconds,
            conditional_trigger_ratio=config.reconciliation.conditional_trigger_ratio,
            burst_window_seconds=config.reconciliation.burst_window_seconds,
            burst_cooldown_seconds=config.reconciliation.burst_cooldown_seconds,
            stale_lock_seconds=config.reconciliation.stale_lock_seconds,
            queue_stats_fn=memory_service.durable_queue.get_stats,
            coalesce_task_events=config.reconciliation.coalesce_task_events,
        )
        await event_buffer.initialize()

        # WP-B: in-memory fire-and-forget queue fronts the SQLite buffer so
        # the MCP hot path never awaits aiosqlite. Drainer persists events in
        # the background with retry on OperationalError.
        event_queue = EventQueue(
            event_buffer,
            dead_letter_path=resolve_data_dir(config) / 'event_dead_letter.jsonl',
            # Durable-at-enqueue write-ahead log (task 2709): persists each event
            # synchronously at enqueue so a hard kill between enqueue and drain
            # cannot drop it; start() replays unprocessed rows. The constructor
            # default is None (off) — this is the single production enable-site.
            journal_path=resolve_data_dir(config) / 'event_journal.db',
            maxsize=config.reconciliation.event_queue_capacity,
            retry_initial_seconds=config.reconciliation.event_queue_retry_initial_seconds,
            retry_max_seconds=config.reconciliation.event_queue_retry_max_seconds,
            shutdown_flush_seconds=config.reconciliation.event_queue_shutdown_flush_seconds,
            max_bytes=config.reconciliation.event_dead_letter_max_bytes,
            keep_rotations=config.reconciliation.event_dead_letter_keep_rotations,
        )
        await event_queue.start()

        # WP-D: bounded-backlog escalation/rejection policy. Constructed
        # before the watchdog so the watchdog can call into it on wedge.
        backlog_policy = BacklogPolicy(
            event_buffer,
            event_queue,
            hard_limit=config.reconciliation.backlog_hard_limit,
            hard_limit_overrides=config.reconciliation.backlog_hard_limit_overrides,
            rate_limit_seconds=(
                config.reconciliation.backlog_escalation_rate_limit_seconds
            ),
        )

        # WP-C: watchdog over the drainer — ERROR-logs structured diagnostics
        # if the drainer stalls (no commit in N seconds with non-empty queue).
        # Surfaces the SQLite-lock condition that previously rotted silently.
        if config.reconciliation.event_queue_watchdog_enabled:
            # ``on_watchdog_wedge`` returns ``list[BacklogVerdict]`` for
            # tests/introspection, but ``WedgeCallback`` is typed as returning
            # ``Awaitable[None]`` — the watchdog discards the return value.
            # Wrap to satisfy the narrower callback type without changing
            # runtime behavior.
            async def _on_wedge(payload: dict) -> None:
                await backlog_policy.on_watchdog_wedge(payload)

            sqlite_watchdog = SqliteWatchdog(
                event_queue,
                check_interval_seconds=(
                    config.reconciliation.event_queue_watchdog_check_interval_seconds
                ),
                stall_threshold_seconds=(
                    config.reconciliation.event_queue_watchdog_stall_threshold_seconds
                ),
                rearm_after_seconds=(
                    config.reconciliation.event_queue_watchdog_rearm_after_seconds
                ),
                wedge_callback=_on_wedge,
            )
            await sqlite_watchdog.start()

        # Wire event emission into memory_service
        memory_service.set_event_buffer(event_buffer)

        # Built here because TargetedReconciler is constructed before the harness and both share it.
        recon_usage_gate = build_reconciliation_usage_gate(config.reconciliation)

        # Targeted reconciler (needs memory_service + taskmaster + journal)
        targeted = None
        if taskmaster is not None and taskmaster.connected:
            targeted = TargetedReconciler(
                memory_service, taskmaster, recon_stores.journal, config, event_buffer,
                cost_store=invocations_store,
                usage_gate=recon_usage_gate,
            )
            # Wire the planned episode registry so _on_task_done can promote planned
            # episodes when tasks complete (otherwise the promotion code is dead code).
            targeted.planned_episode_registry = memory_service.planned_episode_registry

        # Task 918: defence-in-depth bulk-reset circuit-breaker.  Constructed
        # here (inside the reconciliation branch) so it shares the same lifecycle
        # as the other reconciliation-layer guards.  When reconciliation is
        # disabled the guard is left as None in the TaskInterceptor (no guard).
        bulk_reset_guard = BulkResetGuard(
            enabled=config.reconciliation.bulk_reset_guard_enabled,
            done_threshold=config.reconciliation.bulk_reset_guard_done_to_pending_threshold,
            in_progress_threshold=config.reconciliation.bulk_reset_guard_in_progress_to_pending_threshold,
            window_seconds=config.reconciliation.bulk_reset_guard_window_seconds,
            escalation_rate_limit_seconds=(
                config.reconciliation.bulk_reset_guard_escalation_rate_limit_seconds
            ),
            write_failure_backoff_seconds=(
                config.reconciliation.bulk_reset_guard_write_failure_backoff_seconds
            ),
        )

        ticket_store = await _build_ticket_store(resolve_data_dir(config))
        task_interceptor = TaskInterceptor(
            taskmaster, targeted, event_buffer,
            config=config, escalator=curator_escalator,
            event_queue=event_queue,
            backlog_policy=backlog_policy,
            usage_gate=curator_usage_gate,
            cost_store=invocations_store,
            ticket_store=ticket_store,
            bulk_reset_guard=bulk_reset_guard,
            prefix_registry=prefix_registry,
            scope_violation_escalator=scope_violation_escalator,
            path_scope_adjudicator=path_scope_adjudicator,
        )
        await task_interceptor.start()
        # Wire interceptor back into targeted so reconciler-initiated metadata writes
        # acquire the per-project write_lock — see task 1136.
        if targeted is not None:
            targeted.task_interceptor = task_interceptor
        # Wire the write journal so task writes leave durable audit rows.
        task_interceptor.set_write_journal(write_journal)
        _wire_closure_collaborators(task_interceptor, memory_service)
        _wire_audit_trail_archive(task_interceptor, memory_service)

        # PRD γ (task 1546): Pre-build recon_report components here — before
        # ReconciliationHarness is constructed — so the SAME ReconReportState
        # object is threaded into both the harness (for direct in-process
        # start_report/get_assembled_report calls) and the uvicorn recon-report
        # server (for MCP tool access by stage subprocesses).
        #
        # Two-call invariant: reconciliation enabled → build here so harness and
        # uvicorn share the same object identity; reconciliation disabled → build
        # later (in the http transport branch) when uvicorn starts.
        # `_require_http_transport_for_reconciliation` above already guarantees
        # transport == 'http' at this point; the redundant inner check is dropped.
        recon_report_state, _, _pre_recon_uv_config = _build_recon_report_components(
            config,
            memory_service=memory_service,
            task_interceptor=task_interceptor,
            known_projects=_known_projects_map,
            # task 3065: repair_memory_citation needs the durable journal to
            # reach a CLOSED run's findings — recon-report's own in-process
            # state is TTL-evicted (300s) and GC'd at run quiescence, so it
            # cannot serve a repair of a run that completed days ago. Safe to
            # pass here: _open_recon_stores opened it before MemoryService.
            recon_journal=recon_stores.journal,
        )

        # Task 2624: wire the code-enforced before/after live-task-write
        # self-check's finding filer now that ReconReportState exists (the
        # filer needs it to resolve the active Stage-2 run_id) — this is why
        # the filer is injected via a post-construction setter rather than a
        # TaskInterceptor constructor param; see set_lifecycle_reset_filer.
        from fused_memory.server.recon_lifecycle_filer import build_lifecycle_reset_filer

        task_interceptor.set_lifecycle_reset_filer(
            build_lifecycle_reset_filer(recon_report_state)
        )
        # Task 4650: the same post-ReconReportState wiring for recon-stage
        # text writes whose readback does not show the written text.
        from fused_memory.server.recon_text_write_filer import (
            build_text_write_unconfirmed_filer,
        )

        task_interceptor.set_text_write_unconfirmed_filer(
            build_text_write_unconfirmed_filer(recon_report_state)
        )

        # Reviewer finding race_condition: encode the ordering dependency in code.
        # The harness's run_loop() awaits this event before launching any stage
        # subprocess, guaranteeing the recon-report MCP server is accepting
        # connections before any `mcp__recon-report__*` calls can fire.
        # The event is set by _watch_recon_server_ready() (spawned below, after the
        # uvicorn recon_server is built) once recon_server.started flips to True.
        recon_server_ready = asyncio.Event()  # set by watcher in the http branch below

        # Full reconciliation harness (background loop)
        reconciliation_harness = ReconciliationHarness(
            memory_service, taskmaster, recon_stores.journal, event_buffer, config,
            backlog_policy=backlog_policy,
            known_projects=_known_projects_map,
            recon_report_state=recon_report_state,
            server_ready_event=recon_server_ready,
            escalation_listener=_claim_listener(
                systemd_listeners, config.reconciliation.escalation_port,
            ),
            cost_store=invocations_store,
            usage_gate=recon_usage_gate,
        )
        harness_loop_task = asyncio.create_task(reconciliation_harness.run_loop())
        logger.info('  Reconciliation: enabled (background loop started)')

        # SIGUSR1 triggers harness drain (stop new cycles, let current ones finish)
        _register_drain_signal_handler(reconciliation_harness)
    else:
        # Always create task_interceptor for tool registration
        from fused_memory.middleware.task_interceptor import TaskInterceptor
        from fused_memory.reconciliation.event_buffer import EventBuffer

        event_buffer = EventBuffer(db_path=None)
        await event_buffer.initialize()
        ticket_store = await _build_ticket_store(resolve_data_dir(config))
        task_interceptor = TaskInterceptor(
            taskmaster, None, event_buffer,
            config=config, escalator=curator_escalator,
            usage_gate=curator_usage_gate,
            cost_store=invocations_store,
            ticket_store=ticket_store,
            prefix_registry=prefix_registry,
            scope_violation_escalator=scope_violation_escalator,
            path_scope_adjudicator=path_scope_adjudicator,
        )
        await task_interceptor.start()
        task_interceptor.set_write_journal(write_journal)
        _wire_closure_collaborators(task_interceptor, memory_service)
        _wire_audit_trail_archive(task_interceptor, memory_service)

    if taskmaster is not None:
        await backfill_followup_holds_at_startup(config, task_interceptor, _known_projects_map.values())

    # Machine-derived topic clusters (task 3135). Built in both branches above
    # and never gated on reconciliation.enabled or the autoseed leaf: both of
    # its consumers (consolidate_memories and the add_memory guard) run either
    # way, and the leaf is read live at each of them.
    topic_cluster_store = build_topic_cluster_store(resolve_data_dir(config))

    # The floor under the markup guard's residue queue (task 4809).
    markup_residue_spool = MarkupResidueSpool(resolve_data_dir(config) / 'markup_residue')

    # Create MCP server with both memory and task tools
    mcp = create_mcp_server(
        memory_service, task_interceptor, write_journal,
        reconciliation_harness=reconciliation_harness,
        backlog_policy=backlog_policy,
        event_queue=event_queue,
        curator_usage_gate=curator_usage_gate,
        known_projects=_known_projects_map,
        topic_cluster_store=topic_cluster_store,
        markup_residue_spool=markup_residue_spool,
        embedder_probe=embedder_probe,
    )

    # The ToolManager.call_tool wrappers, in the ONE order that works. The
    # ordering rationale lives on the helper, and is pinned by
    # tests/test_markup_guard_fused_memory.py::TestInstallationOrder rather
    # than by this comment.
    _install_tool_dispatch_guards(
        mcp,
        known_projects=_known_projects_map,
        prefix_resolver=per_use_prefix_resolver(memory_service),
        residue_spool=markup_residue_spool,
        write_journal=write_journal,
    )

    mcp.settings.host = config.server.host
    mcp.settings.port = config.server.port
    mcp.settings.stateless_http = config.server.stateless_http
    mcp.settings.json_response = config.server.json_response

    # Thread monitor — log count every 60s, warn if growing unexpectedly
    _warn_threshold = config.server.thread_warn_threshold

    async def _thread_monitor():
        prev = 0
        while True:
            await asyncio.sleep(60)
            prev = _thread_monitor_iteration(prev, _warn_threshold)

    asyncio.create_task(_thread_monitor())

    # Event-loop lag heartbeat (task 3778) — the ON-loop complement to the
    # off-loop _watchdog_thread_loop. That thread keeps pinging systemd even
    # when the loop is wedged, which is exactly why a 15-43s stall could run
    # for days looking healthy. This probe measures whether the loop is still
    # being scheduled and WARNs when it is not. Handle retained (unlike
    # _thread_monitor above) so teardown can cancel it — see
    # _start_loop_lag_monitor.
    loop_lag_task: asyncio.Task[None] = _start_loop_lag_monitor(config)

    # Ticket janitor — periodic sweep that surfaces failed tickets to the
    # orchestrator as info-severity ticket_failure escalations, and the curator
    # dedup-outage signature as a blocking infra_issue. Replaces the per-call
    # resolve_ticket wait the steward / deep_reviewer used to chain. It is also
    # the only retrier of tickets parked awaiting_curation.
    janitor_task: asyncio.Task[None] | None = None
    ticket_janitor = (
        _build_ticket_janitor(config, ticket_store, task_interceptor, _known_projects_map)
        if ticket_store is not None else None
    )
    if ticket_janitor is not None:
        janitor_cfg = config.curator.janitor
        dedup_outage_cfg = _dedup_outage_detector_config(config)
        janitor_task = asyncio.create_task(
            ticket_janitor.run_loop(janitor_cfg.interval_seconds),
        )
        logger.info(
            '  Ticket janitor: enabled (interval=%.0fs cooldown=%.0fs batch=%d '
            'dedup_outage=%s)',
            janitor_cfg.interval_seconds,
            janitor_cfg.cooldown_seconds,
            janitor_cfg.batch_limit,
            dedup_outage_cfg is not None and dedup_outage_cfg.enabled,
        )
    else:
        logger.info('  Ticket janitor: disabled')

    pack_sweep_task = await _start_pack_sweep(
        config,
        tasks=taskmaster,
        ticket_store=ticket_store,
        interceptor=task_interceptor,
        known_projects=_known_projects_map,
    )

    # Periodic WAL checkpoint loop — runs PRAGMA wal_checkpoint(TRUNCATE) on
    # every live SQLite store every _CHECKPOINT_INTERVAL seconds. Bounds the
    # un-flushed WAL window even if PASSIVE auto-checkpoints stall under
    # reader pressure (the failure mode of the 2026-05-13 incident).
    checkpoint_task: asyncio.Task[None] | None = None
    _checkpoint_targets: list[tuple[str, object]] = _collect_checkpoint_targets(
        taskmaster=taskmaster,
        recon_journal=recon_journal,
        event_buffer=event_buffer if 'event_buffer' in locals() else None,
        ticket_store=ticket_store if 'ticket_store' in locals() else None,
        write_journal=write_journal,
        memory_service=memory_service,
        known_projects=_known_projects_map,
        # Unlike event_buffer/ticket_store above, recon_ledger is
        # unconditionally pre-initialized to None near the top of
        # run_server(), so it's always bound here — no locals() guard needed.
        recon_ledger=recon_ledger,
        invocations_store=invocations_store,
    )
    if _checkpoint_targets:
        from fused_memory.services.journal_growth_alarm import JournalGrowthAlarm

        growth_alarm = JournalGrowthAlarm(
            write_journal,
            config.write_journal_growth_alarm,
            project_root=_primary_root or None,
        )
        checkpoint_task = asyncio.create_task(
            _periodic_checkpoint_loop(_checkpoint_targets, growth_alarm=growth_alarm),
        )
        logger.info(
            '  Checkpoint loop: enabled (interval=%.0fs, targets=%s)',
            _CHECKPOINT_INTERVAL,
            [name for name, _ in _checkpoint_targets],
        )
        logger.info(
            '  Write-journal growth alarm: max_file_bytes=%d '
            'max_rows_inserted_per_day=%d interval=%.0fs, '
            'rounded up to whole %.0fs checkpoint ticks',
            config.write_journal_growth_alarm.max_file_bytes,
            config.write_journal_growth_alarm.max_rows_inserted_per_day,
            config.write_journal_growth_alarm.check_interval_seconds,
            _CHECKPOINT_INTERVAL,
        )
    else:
        logger.info('  Checkpoint loop: no SQLite targets — skipped')

    # Periodic entity-summary rebuild loop — scheduled staleness backstop
    # (fix (b), task 1958; follow-up to task 1949's fix (a) best-effort
    # post-ingestion refresh). Disabled by default; an operator opts in by
    # setting summary_rebuild.enabled and listing summary_rebuild.projects.
    rebuild_summaries_task: asyncio.Task[None] | None = None
    if config.summary_rebuild.enabled and config.summary_rebuild.projects:
        rebuild_summaries_task = asyncio.create_task(
            _periodic_rebuild_summaries_loop(memory_service, config.summary_rebuild),
        )
        logger.info(
            '  Summary rebuild loop: enabled (interval=%.0fs projects=%s force=%s)',
            config.summary_rebuild.interval_seconds,
            config.summary_rebuild.projects,
            config.summary_rebuild.force,
        )
    else:
        logger.info('  Summary rebuild loop: disabled')

    write_ops_prune_task = asyncio.create_task(
        run_periodic_write_ops_prune(write_journal, config.write_journal),
    )
    logger.info(
        '  Write-ops prune loop: every %.0fs, each pass bounded by %.0fs / %d rows',
        config.write_journal.prune_interval_seconds,
        config.write_journal.prune_max_seconds,
        config.write_journal.prune_max_rows_per_run,
    )

    await memory_service.start()
    mem0_retry_task = _start_mem0_retry_loop(memory_service)

    from fused_memory.services.falkor_server_alarm import start_falkor_server_alarm

    falkor_alarm_task = start_falkor_server_alarm(
        memory_service.graphiti, config.graphiti.falkordb.server_alarm,
        project_root=_primary_root or None,
    )

    remint_sweep_task: asyncio.Task[None] | None = _start_remint_sweep(
        taskmaster,
        task_interceptor.remint_broken_recurrence_chains,
        _known_projects_map.values(),
    )
    followup_repromote_task: asyncio.Task[None] | None = (
        start_followup_repromote_sweep(config, task_interceptor, _known_projects_map.values())
        if taskmaster is not None else None
    )

    # Run transport
    transport = config.server.transport
    logger.info(f'Starting MCP server with transport: {transport}')

    # recon_report_state already initialized above (PRD γ, task 1546 step-12)
    try:
        if transport == 'stdio':
            await mcp.run_stdio_async()
        elif transport == 'sse':
            await mcp.run_sse_async()
        elif transport == 'http':
            from fused_memory.server.embedded_uvicorn import EmbeddedUvicornServer

            display_host = 'localhost' if config.server.host == '0.0.0.0' else config.server.host
            logger.info(f'  MCP Endpoint: http://{display_host}:{config.server.port}/mcp/')  # mcp-url-sweep: allow display string in a startup log line, never fetched
            starlette_app = mcp.streamable_http_app()

            # Return JSON (not plain-text) for 404s so that MCP SDK
            # clients attempting OAuth discovery against well-known
            # endpoints don't crash on JSON.parse("Not Found").
            _add_json_http_error_handler(starlette_app)

            # Outermost ASGI layer: catches any BaseException escaping the
            # MCP app before it can poison the SDK's shared task group.
            shielded_app = _ASGIExceptionShield(starlette_app)

            uv_config = _build_uvicorn_config(
                shielded_app,
                host=config.server.host,
                port=config.server.port,
                graceful_shutdown_timeout=config.server.graceful_shutdown_timeout,
                keepalive_timeout=config.server.keepalive_timeout,
            )
            server = EmbeddedUvicornServer(uv_config)
            primary_socket = _claim_listener(systemd_listeners, config.server.port)
            if systemd_listeners:
                logger.warning(
                    'systemd passed listening sockets for ports %s that nothing here serves',
                    sorted(systemd_listeners),
                )

            # Second uvicorn: recon_report MCP namespace on port recon_report_port.
            # Constructed BEFORE _install_operator_stop_handler so that the stop
            # callback can reference both servers — stopping only the primary would
            # leave asyncio.gather(server.serve(), recon_server.serve()) unresolved
            # and hang run_server() until SIGKILL.
            #
            # PRD γ (task 1546): For reconciliation-enabled runs, recon_report_state
            # and _pre_recon_uv_config were built above (before harness construction)
            # so the harness and the uvicorn server share the SAME ReconReportState
            # object. For reconciliation-disabled runs, build them now.
            if recon_report_state is None:
                # No recon_journal here, deliberately (task 3065): this is the
                # reconciliation-DISABLED path, where no journal was ever opened.
                # repair_memory_citation then answers journal_unavailable, which
                # is the honest result — there is no durable run history to repair.
                recon_report_state, _, _pre_recon_uv_config = _build_recon_report_components(
                    config,
                    memory_service=memory_service,
                    task_interceptor=task_interceptor,
                    known_projects=_known_projects_map,
                )
            recon_server = EmbeddedUvicornServer(_pre_recon_uv_config)

            # EmbeddedUvicornServer leaves SIGTERM/SIGINT to
            # _install_operator_stop_handler, which differentiates operator-stop
            # (clean exit 0, do not restart) from cascade-shutdown (exit 1, do
            # restart) — uvicorn's default handlers don't expose that distinction.
            _install_operator_stop_handler(
                _make_operator_stop_callback(server, recon_server),
            )

            # Systemd watchdog heartbeat: dedicated OS thread pings every
            # _WATCHDOG_INTERVAL independent of asyncio loop scheduling
            # (task 1731 root-cause fix — on-loop coroutine was silenced by
            # a busy loop, causing systemd SIGABRT ~6-8x/day). No-op when
            # NOTIFY_SOCKET unset.
            _start_watchdog_thread()

            # Open + hydrate the write-through shadow store (task 2716) BEFORE
            # the reaper starts, so a mid-stage restart resumes with prior
            # findings. No-op when persistence is disabled (store=None); a
            # store-open failure degrades to no-persistence loudly rather than
            # crashing boot (see ReconReportState.start_persistence).
            recon_report_state.start_persistence()
            await recon_report_state.start_reaper()
            logger.info(
                '  Recon Report Endpoint: http://%s:%d/mcp/',  # mcp-url-sweep: allow display string in a startup log line, never fetched
                display_host,
                config.server.recon_report_port,
            )

            _sd_notify('READY=1')

            # Signal the harness once the recon-report server is accepting connections.
            # Polls uvicorn's server.started flag (set inside serve() after startup()).
            # This is the complement of the server_ready_event passed to the harness
            # above — together they enforce that no stage subprocess fires against a
            # not-yet-listening port (reviewer finding race_condition).
            if recon_server_ready is not None:
                async def _watch_recon_server_ready() -> None:
                    while not recon_server.started:
                        await asyncio.sleep(0.05)
                    recon_server_ready.set()
                    logger.debug('recon-report server ready — harness unblocked')

                asyncio.create_task(_watch_recon_server_ready(), name='recon_server_readiness_watcher')

            await _serve_primary_and_recon(
                server,
                recon_server,
                primary_sockets=[primary_socket] if primary_socket else None,
            )
        else:
            raise ValueError(f'Unsupported transport: {transport}')
    finally:
        if recon_report_state is not None:
            with contextlib.suppress(BaseException):
                await recon_report_state.stop_reaper()
            # Close the write-through shadow store (task 2716). No-op when
            # persistence is disabled; idempotent. Suppressed like stop_reaper
            # so a close hiccup can't mask the original shutdown cause.
            with contextlib.suppress(BaseException):
                recon_report_state.stop_persistence()
        if topic_cluster_store is not None:
            with contextlib.suppress(BaseException):
                topic_cluster_store.close()
        _stop_watchdog_thread()
        if janitor_task is not None:
            janitor_task.cancel()
            with contextlib.suppress(BaseException):
                await janitor_task
        if pack_sweep_task is not None:
            pack_sweep_task.cancel()
            with contextlib.suppress(BaseException):
                await pack_sweep_task
        if checkpoint_task is not None:
            checkpoint_task.cancel()
            with contextlib.suppress(BaseException):
                await checkpoint_task
        if rebuild_summaries_task is not None:
            rebuild_summaries_task.cancel()
            with contextlib.suppress(BaseException):
                await rebuild_summaries_task
        write_ops_prune_task.cancel()
        with contextlib.suppress(BaseException):
            await write_ops_prune_task
        mem0_retry_task.cancel()
        with contextlib.suppress(BaseException):
            await mem0_retry_task
        falkor_alarm_task.cancel()
        with contextlib.suppress(BaseException):
            await falkor_alarm_task
        if remint_sweep_task is not None:
            remint_sweep_task.cancel()
            with contextlib.suppress(BaseException):
                await remint_sweep_task
        if followup_repromote_task is not None:
            followup_repromote_task.cancel()
            with contextlib.suppress(BaseException):
                await followup_repromote_task
        loop_lag_task.cancel()
        with contextlib.suppress(BaseException):
            await loop_lag_task
        await _shutdown_with_watchdog(
            memory_service=memory_service,
            task_interceptor=task_interceptor,
            harness_loop_task=harness_loop_task,
            recon_journal=recon_journal,
            event_queue=event_queue,
            sqlite_watchdog=sqlite_watchdog,
            taskmaster=taskmaster,
            invocations_store=invocations_store,
            curator_usage_gate=curator_usage_gate,
            recon_ledger=recon_ledger,
        )


def _collect_checkpoint_targets(
    *,
    taskmaster,
    recon_journal,
    event_buffer,
    ticket_store,
    write_journal,
    memory_service,
    known_projects: dict[str, str] | None = None,
    recon_ledger=None,
    invocations_store: CostStore | None = None,
) -> list[tuple[str, object]]:
    """Gather every live SQLite store that exposes a ``checkpoint`` method.

    Returns ``[(name, callable)]`` pairs. ``SqliteTaskBackend.checkpoint_all``
    returns a per-project dict; the others return ``(busy, log, checkpointed)``.
    The loop in :func:`_periodic_checkpoint_loop` normalises both.

    When *known_projects* is provided (a ``{project_id: project_root}`` map),
    one ``overrides:{project_id}`` target is appended per project.  Each target
    calls :func:`~fused_memory.server.tools._checkpoint_overrides_db_if_exists`,
    which is a no-op when the DB file is absent (preventing phantom DB creation
    for projects that have never set an override).  Passing ``None`` (the
    default) leaves existing callers unchanged.
    """
    targets: list[tuple[str, object]] = []
    if taskmaster is not None and hasattr(taskmaster, 'checkpoint_all'):
        targets.append(('task_backend', taskmaster.checkpoint_all))
    if recon_journal is not None and hasattr(recon_journal, 'checkpoint'):
        targets.append(('recon_journal', recon_journal.checkpoint))
    if event_buffer is not None and hasattr(event_buffer, 'checkpoint'):
        targets.append(('event_buffer', event_buffer.checkpoint))
    if ticket_store is not None and hasattr(ticket_store, 'checkpoint'):
        targets.append(('ticket_store', ticket_store.checkpoint))
    if recon_ledger is not None and hasattr(recon_ledger, 'checkpoint'):
        targets.append(('recon_ledger', recon_ledger.checkpoint))
    if write_journal is not None and hasattr(write_journal, 'checkpoint'):
        targets.append(('write_journal', write_journal.checkpoint))
    dq = getattr(memory_service, 'durable_queue', None)
    if dq is not None and hasattr(dq, 'checkpoint'):
        targets.append(('durable_queue', dq.checkpoint))
    pe = getattr(memory_service, 'planned_episode_registry', None)
    if pe is not None and hasattr(pe, 'checkpoint'):
        targets.append(('planned_episode_registry', pe.checkpoint))
    shadow = getattr(memory_service, 'overreach_shadow', None)
    if shadow is not None and hasattr(shadow, 'checkpoint'):
        targets.append(('overreach_shadow', shadow.checkpoint))
    if invocations_store is not None and hasattr(invocations_store, 'checkpoint'):
        targets.append(('invocations_ledger', invocations_store.checkpoint))
    if known_projects:
        for project_id, root in known_projects.items():
            targets.append((
                f'overrides:{project_id}',
                partial(_checkpoint_overrides_db_if_exists, root),
            ))
    return targets


def _snapshot_threads() -> dict[str, int]:
    """Return a categorised count of live threads plus a ``_total`` key.

    Buckets:
      - ``main``        — the MainThread
      - ``asyncio_pool`` — asyncio loop-internal workers (names start with
                           ``asyncio_``; since CPython 3.9 asyncio's default
                           :class:`~concurrent.futures.ThreadPoolExecutor` uses
                           ``thread_name_prefix='asyncio'``, so its workers are
                           counted here, not in ``executor``)
      - ``executor``    — user-created :class:`concurrent.futures.ThreadPoolExecutor`
                           workers that retain the default ``'ThreadPoolExecutor'``
                           thread name prefix (names start with ``ThreadPoolExecutor``)
      - ``aiosqlite``   — aiosqlite connection worker threads (name starts with
                           ``aiosqlite``)
      - ``timer``       — :class:`threading.Timer` instances (short-lived)
      - ``other``       — everything else

    ``_total`` equals ``len(threading.enumerate())`` at snapshot time.
    """
    threads = threading.enumerate()
    buckets: dict[str, int] = {
        'main': 0,
        'asyncio_pool': 0,
        'executor': 0,
        'aiosqlite': 0,
        'timer': 0,
        'other': 0,
    }
    for t in threads:
        name = t.name or ''
        if name == 'MainThread':
            buckets['main'] += 1
        elif name.startswith('asyncio_'):
            buckets['asyncio_pool'] += 1
        elif name.startswith('ThreadPoolExecutor'):
            buckets['executor'] += 1
        elif name.startswith('aiosqlite'):
            buckets['aiosqlite'] += 1
        elif isinstance(t, threading.Timer):
            buckets['timer'] += 1
        else:
            buckets['other'] += 1
    buckets['_total'] = len(threads)
    return buckets


def _thread_monitor_iteration(prev: int, threshold: int) -> int:
    """Single iteration of the thread-monitor loop.

    Reads ``threading.active_count()``, decides log level, and emits log
    records. Returns the new *prev* value for the next iteration.

    When above *threshold*, :func:`_snapshot_threads` is called *before*
    logging so the ``threads=N`` WARNING line and the ``breakdown=`` line
    are guaranteed to derive from the same :func:`threading.enumerate` call.

    If the snapshot's ``_total`` settles back to ≤ *threshold* and delta is
    zero (transient burst that resolved between the two reads), one INFO line
    with ``transient=true`` is emitted so operators can distinguish a resolved
    spike from a sustained one.  When the spike resolves but delta is non-zero
    (count changed relative to *prev*), the first branch emits an ordinary INFO
    line — that is intentional, as the non-zero delta already distinguishes it
    from steady-state silence.

    Extracted from the inline ``_thread_monitor`` async closure so unit tests
    can exercise the logging logic without mocking ``asyncio.sleep``.
    """
    count = threading.active_count()
    snapshot: dict[str, int] | None = None
    if count > threshold:
        # Snapshot first so the WARNING and breakdown lines are consistent.
        snapshot = _snapshot_threads()
        count = snapshot['_total']
    delta = count - prev
    if delta != 0 or count > threshold:
        level = logging.WARNING if count > threshold else logging.INFO
        logger.log(level, 'thread_monitor: threads=%d delta=%+d', count, delta)
        if count > threshold and snapshot is not None:
            breakdown = ' '.join(f'{k}={v}' for k, v in sorted(snapshot.items()))
            logger.log(level, 'thread_monitor: breakdown %s', breakdown)
    elif snapshot is not None:
        # Transient spike: active_count exceeded threshold but settled by snapshot time.
        # delta is always 0 here (the guarding `if` excludes delta != 0), so it is
        # omitted from the message to avoid a misleading constant "delta=+0" token.
        logger.info('thread_monitor: threads=%d transient=true', count)
    return count


def _loop_lag_iteration(overshoot_ms: float, threshold_ms: float) -> None:
    """Log one event-loop-lag sample: INFO below *threshold_ms*, WARNING at/above.

    *overshoot_ms* is how much LATER than requested a timer callback actually
    ran — i.e. how long the loop thread was occupied by something that did not
    yield. It is the on-loop counterpart to :func:`_watchdog_thread_loop`,
    which pings systemd from a dedicated OS thread precisely so a wedged loop
    cannot suppress the heartbeat. That off-loop design is what let task 3778's
    defect run for days: the watchdog kept pinging, the process stayed alive,
    and the only visible symptom was ``/health`` timing out for 15-43s while
    the reconciliation renderer fanned ~500 synchronous ``git`` probes out on
    the loop thread. This function is the missing half — it reports that the
    loop itself stopped being scheduled.

    The measured lag is rendered INTO the message rather than only exposed as a
    queryable field: the failure mode was that nobody was told, so the signal
    has to be loud at the moment it occurs (INV-4 loud-over-silent).

    At/above (not merely above) the threshold warns, so a lag sitting exactly
    on an operator's configured bar is not silently rounded into the quiet
    branch.

    Extracted from the :func:`_loop_lag_monitor` coroutine for the same reason
    :func:`_thread_monitor_iteration` was extracted from ``_thread_monitor`` —
    so unit tests can exercise the logging logic without mocking
    ``asyncio.sleep``.
    """
    if overshoot_ms >= threshold_ms:
        logger.warning(
            'loop_lag: lag=%.1fms threshold=%.0fms — event loop was blocked '
            '(on-loop heartbeat; see _watchdog_thread_loop for the off-loop one)',
            overshoot_ms, threshold_ms,
        )
    else:
        logger.info(
            'loop_lag: lag=%.1fms threshold=%.0fms', overshoot_ms, threshold_ms,
        )


async def _loop_lag_monitor(threshold_ms: float, interval: float | None = None) -> None:
    """Sample event-loop scheduling delay forever, reporting via _loop_lag_iteration.

    Each pass records ``loop.time()``, sleeps *interval*, and measures how far
    past the deadline the callback actually ran. A healthy loop overshoots by
    microseconds-to-milliseconds; a loop occupied by blocking work overshoots
    by however long that work took.

    *interval* defaults to the module-level :data:`_LOOP_LAG_INTERVAL` at CALL
    time (not as a bound default argument) so a test can move the constant.

    Reporting policy: every at/above-threshold sample is reported immediately —
    a crossing is never deferred or aggregated away — while below-threshold
    samples are throttled to one INFO per :data:`_LOOP_LAG_INFO_EVERY` samples
    so the routine heartbeat matches ``_thread_monitor``'s ~60s cadence instead
    of logging every sample.

    A raising :func:`_loop_lag_iteration` is caught and logged rather than
    allowed to end the loop, for the same reason :func:`_watchdog_thread_loop`
    guards its ping (task 1731): a dead heartbeat is indistinguishable from a
    healthy one, which is exactly the failure class this probe exists to close.
    """
    loop = asyncio.get_running_loop()
    quiet_samples = 0
    while True:
        sample_interval = _LOOP_LAG_INTERVAL if interval is None else interval
        started = loop.time()
        await asyncio.sleep(sample_interval)
        overshoot_ms = max(0.0, (loop.time() - started - sample_interval) * 1000)
        crossed = overshoot_ms >= threshold_ms
        quiet_samples += 1
        if crossed or quiet_samples >= _LOOP_LAG_INFO_EVERY:
            quiet_samples = 0
            try:
                _loop_lag_iteration(overshoot_ms, threshold_ms)
            except Exception:
                logger.exception(
                    'loop_lag: heartbeat report failed (lag=%.1fms); continuing',
                    overshoot_ms,
                )


def _start_loop_lag_monitor(config) -> asyncio.Task[None]:
    """Spawn the loop-lag heartbeat and RETURN its handle for teardown.

    Returning the task is the load-bearing difference from the adjacent
    ``_thread_monitor``, which is spawned with a bare unreferenced
    ``asyncio.create_task``: an un-referenced task can be garbage-collected
    mid-flight and emits a "Task was destroyed but it is pending" line on
    shutdown. ``checkpoint_task`` is the correct in-file precedent — retain the
    handle, then ``cancel()`` + ``await`` it in ``run_server``'s teardown.

    The threshold is read from :class:`ServerConfig` (``loop_lag_warn_ms``)
    rather than hardcoded, so an operator can tune it per box — across a
    RESTART, exactly like the adjacent ``thread_warn_threshold``, which is
    captured into a local the same way ``threshold_ms`` is below.

    It is deliberately NOT hot-reloadable, and saying so here is the point:
    ``server.loop_lag_warn_ms`` is absent from
    :data:`fused_memory.config.reload.RELOADABLE_FIELDS`, so ``reload_config``
    reports the leaf ``restart_required`` and leaves the running monitor
    alone. It could not simply be allowlisted either — the value is captured BY
    VALUE here and closed over by a task that runs for the process lifetime,
    which is the "captured at construction" shape ``reload.py``'s docstring
    names as the disqualifying condition. Promoting it to the green tier means
    BOTH halves: pass the config object down and re-read the leaf per sample,
    then add the allowlist entry with the live-consumer test its neighbours
    carry.
    """
    threshold_ms = float(config.server.loop_lag_warn_ms)
    return asyncio.create_task(
        _loop_lag_monitor(threshold_ms=threshold_ms),
        name='loop_lag_monitor',
    )


def _mark_supersedes_on_landing(memory_service: MemoryUpdater) -> OnMem0Landed:
    """The hook every Mem0 re-issue path runs when it lands: mark the write's journaled supersedes.

    Composed here because the service layer cannot import supersession_mark
    without pulling server modules up into it.
    """
    from fused_memory.services.supersession_mark import mark_superseded_after_retry

    return partial(mark_superseded_after_retry, memory_service)


async def _recover_mem0_intents_at_startup(memory_service: _Mem0WriteDurabilityService) -> None:
    summary = await memory_service.recover_mem0_intents(
        on_landed=_mark_supersedes_on_landing(memory_service)
    )
    logger.info(f'mem0 intent recovery at startup: {summary}')


def _start_mem0_retry_loop(memory_service: _Mem0WriteDurabilityService) -> asyncio.Task[None]:
    """Spawn the Mem0 write retry pass and its backlog check on the service's own policy; RETURN one handle for teardown.

    Each runs in its own loop, so a failing pass never skips the check.
    """
    from fused_memory.services.mem0_write_retry import run_periodic_mem0_retry

    policy = memory_service.mem0_retry_policy

    async def _run_both() -> None:
        async with asyncio.TaskGroup() as loops:
            loops.create_task(run_periodic_mem0_retry(
                partial(
                    memory_service.retry_due_mem0_intents,
                    on_landed=_mark_supersedes_on_landing(memory_service),
                ),
                interval_seconds=policy.poll_interval_seconds,
                what='retry pass',
            ))
            loops.create_task(run_periodic_mem0_retry(
                memory_service.check_mem0_retry_backlog,
                interval_seconds=policy.backlog_check_interval_seconds,
                what='retry backlog check',
            ))

    task = asyncio.create_task(_run_both(), name='mem0_write_retry')
    logger.info(
        '  Mem0 write retry loop: every %.0fs, up to %d due intents per pass; '
        'backlog age checked every %.0fs',
        policy.poll_interval_seconds,
        policy.batch_size,
        policy.backlog_check_interval_seconds,
    )
    return task


def _start_remint_sweep(
    task_backend: TaskBackendProtocol | None,
    remint: Callable[[str], Awaitable[object]],
    project_roots: Iterable[str],
) -> asyncio.Task[None] | None:
    """Spawn the recurrence re-mint sweep (task 6572) and RETURN its handle for teardown.

    The sweep repairs chains left done with no successor by a failed mint or a
    crash between the done write and the mint. Without a task backend there
    is no chain to repair, so nothing is spawned.
    """
    from fused_memory.middleware.recurrence_mint import (
        REMINT_SWEEP_INTERVAL_SECS,
        run_remint_sweep_loop,
    )

    if task_backend is None:
        logger.info('  Recurrence re-mint sweep: disabled (no task backend)')
        return None
    roots = tuple(project_roots)
    logger.info(
        '  Recurrence re-mint sweep: enabled (at startup, then every %.0fs, %d project root(s))',
        REMINT_SWEEP_INTERVAL_SECS,
        len(roots),
    )
    return asyncio.create_task(
        run_remint_sweep_loop(remint, roots), name='recurrence_remint_sweep',
    )


async def backfill_followup_holds_at_startup(
    config: FusedMemoryConfig,
    interceptor: _FollowupHoldBackfiller,
    project_roots: Iterable[str],
) -> None:
    """Hold each known project's pending follow-up stock behind its holder, before serving.

    One project's failure is logged and never blocks startup or the other
    projects (plans/follow-up-filing-shape-prd.md §3 decision 12). Every
    project's backfill reads every real root, since another project can wait
    on its follow-ups.
    """
    if not config.followup_hold.backfill_enabled:
        logger.info('  Follow-up hold backfill: disabled (followup_hold.backfill_enabled)')
        return
    real_roots = await _real_project_roots(project_roots)
    for root in real_roots:
        try:
            held = await interceptor.backfill_followup_holds(root, known_roots=real_roots)
        except Exception:
            logger.exception('  Follow-up hold backfill failed for %s', root)
            continue
        logger.info('  Follow-up hold backfill: held %d task(s) in %s', held, root)


def start_followup_repromote_sweep(
    config: FusedMemoryConfig,
    repromoter: _FollowupRepromoter,
    project_roots: Iterable[str],
) -> asyncio.Task[None] | None:
    """Spawn the sweep that re-drives lost follow-up promotions, and RETURN its handle for teardown.

    Each pass sweeps every real root, reading every real root, since a task in one project can
    wait on a held task in another (plans/follow-up-filing-shape-prd.md §3 decision 14).
    """
    if not config.followup_hold.repromote_enabled:
        logger.info('  Follow-up repromote sweep: disabled (followup_hold.repromote_enabled)')
        return None
    from fused_memory.utils.per_root_sweep import run_per_root_sweep

    interval_secs = config.followup_hold.repromote_interval_seconds
    roots = tuple(project_roots)

    async def sweep_real_roots() -> None:
        real_roots = await _real_project_roots(roots)
        logger.info(
            '  Follow-up repromote sweep: at startup, then every %.0fs, %d project root(s)',
            interval_secs,
            len(real_roots),
        )
        await run_per_root_sweep(
            partial(repromoter.repromote_followup_holds, known_roots=real_roots),
            real_roots,
            interval_secs=interval_secs,
            log=logger,
            failure_label='followup_repromote_sweep_failed',
        )

    return asyncio.create_task(sweep_real_roots(), name='followup_repromote_sweep')


async def _real_project_roots(project_roots: Iterable[str]) -> tuple[str, ...]:
    from fused_memory.models.scope import is_phantom_project_root

    real_roots: list[str] = []
    for root in project_roots:
        if await asyncio.to_thread(is_phantom_project_root, root):
            logger.warning('  Follow-up hold: skipping %s, not a directory', root)
        else:
            real_roots.append(root)
    return tuple(real_roots)


async def _run_checkpoint_cycle(targets: list[tuple[str, object]]) -> None:
    """One pass of WAL TRUNCATE checkpoints over every target.

    Updates :data:`_CHECKPOINT_STATUS` and logs WARN when busy>0. Extracted
    from :func:`_periodic_checkpoint_loop` so unit tests can exercise the
    bookkeeping without waiting for ``_CHECKPOINT_INTERVAL``.
    """
    now_iso = datetime.now(UTC).isoformat()
    for name, fn in targets:
        try:
            result = await fn()  # type: ignore[misc]
        except Exception as exc:
            logger.exception('checkpoint %s failed', name)
            _CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': -1,
                'log': -1,
                'checkpointed': -1,
                'detail': f'error: {exc}',
            }
            continue
        if isinstance(result, dict):
            # SqliteTaskBackend.checkpoint_all returns per-project dict.
            # Aggregate to a single triple for the dashboard and log
            # per-project rows for diagnosis.
            agg_busy = 0
            agg_log = 0
            agg_chk = 0
            for proj, r in result.items():
                agg_busy = max(agg_busy, int(r.get('busy', 0) or 0))
                agg_log += int(r.get('log', 0) or 0)
                agg_chk += int(r.get('checkpointed', 0) or 0)
                if int(r.get('busy', 0) or 0) > 0:
                    logger.warning(
                        'checkpoint busy: %s project=%s busy=%s log=%s checkpointed=%s',
                        name, proj, r.get('busy'), r.get('log'),
                        r.get('checkpointed'),
                    )
            _CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': agg_busy,
                'log': agg_log,
                'checkpointed': agg_chk,
                'detail': f'{len(result)} project(s)',
            }
        else:
            busy, log_n, chk = result
            _CHECKPOINT_STATUS[name] = {
                'ts': now_iso,
                'busy': busy,
                'log': log_n,
                'checkpointed': chk,
                'detail': None,
            }
            if busy > 0:
                logger.warning(
                    'checkpoint busy: %s busy=%s log=%s checkpointed=%s',
                    name, busy, log_n, chk,
                )


async def _periodic_checkpoint_loop(
    targets: list[tuple[str, object]],
    *,
    growth_alarm: JournalGrowthAlarm | None = None,
    interval: float = _CHECKPOINT_INTERVAL,
) -> None:
    """Run ``_run_checkpoint_cycle`` every *interval* s (:data:`_CHECKPOINT_INTERVAL`).

    Bounds the un-flushed WAL window so a stalled PASSIVE auto-checkpoint
    (the 2026-05-13 failure mode) can't accumulate indefinitely. The
    cycle is independent of the per-project write lock — SQLite serialises
    the checkpoint against writers internally. After each cycle the
    write-journal *growth_alarm* gets its tick; its failure is logged and
    never stops checkpointing.
    """
    while True:
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return
        await _run_checkpoint_cycle(targets)
        if growth_alarm is not None:
            try:
                await growth_alarm.maybe_check()
            except Exception:
                logger.exception('write_journal growth alarm failed; checkpointing continues')


async def _run_rebuild_summaries_cycle(memory_service, cfg) -> None:
    """One pass of the entity-summary staleness backstop (fix (b), task 1958).

    Follow-up to task 1949's fix (a) (best-effort post-ingestion refresh of
    the edge endpoints returned by a single write): that leaves residual
    drift for entities graphiti_core resolves against but that are not in
    the returned edge list. This periodic sweep of
    ``memory_service.rebuild_entity_summaries`` bounds that drift regardless
    of cause. Extracted from :func:`_periodic_rebuild_summaries_loop` so unit
    tests can exercise the fan-out without waiting for
    ``cfg.interval_seconds``.

    Each project's result (``rebuilt``/``stale_entities``/``skipped``/
    ``errors`` and the four read-completeness keys) is logged so an operator
    can see whether the sweep is actually reducing staleness — at WARNING
    when the project reported any per-entity errors OR its corpus is not
    proven complete (either verdict not ``is True``), INFO otherwise.
    """
    if not cfg.enabled or not cfg.projects:
        return
    for project_id in cfg.projects:
        try:
            raw = await memory_service.rebuild_entity_summaries(
                project_id=project_id,
                force=cfg.force,
                _source='periodic_maintenance',
            )
        except Exception:
            logger.exception('rebuild_entity_summaries failed for project %s', project_id)
            continue
        result = RebuildResult.from_service_result(raw or {})
        log_fn = (
            logger.warning
            if result.errors or not result.corpus_proven_complete
            else logger.info
        )
        log_fn(
            'summary rebuild project=%s rebuilt=%s stale=%s skipped=%s errors=%s %s',
            project_id,
            result.rebuilt,
            result.stale_entities,
            result.skipped,
            result.errors,
            result.completeness_summary,
        )


async def _periodic_rebuild_summaries_loop(memory_service, cfg) -> None:
    """Run ``_run_rebuild_summaries_cycle`` every ``cfg.interval_seconds``.

    Mirrors :func:`_periodic_checkpoint_loop`: sleeps first so a restart
    doesn't immediately re-sweep, returns cleanly on cancellation, and bounds
    entity-summary staleness (fix (b), esc-1949-18) regardless of cause.
    """
    while True:
        try:
            await asyncio.sleep(cfg.interval_seconds)
        except asyncio.CancelledError:
            return
        logger.debug(
            'summary rebuild loop: sweep starting over %d project(s)', len(cfg.projects)
        )
        await _run_rebuild_summaries_cycle(memory_service, cfg)


async def _build_task_backend(taskmaster_config, task_metadata_config):
    """Construct the configured task backend.

    The backend is :class:`SqliteTaskBackend` — the legacy Taskmaster MCP
    proxy and the dual-compare wrapper were retired after the SQLite
    cutover (commit ``a3e966861c``). ``task_metadata_config.enforce`` is
    RED-TIER / restart-only (task 2162, W3-β) — it is read once here at
    backend construction time, not re-read on config hot-reload.
    """
    from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend

    return SqliteTaskBackend(
        taskmaster_config, task_metadata_enforce=task_metadata_config.enforce,
    )


async def _build_ticket_store(data_dir: Path) -> TicketStore:
    """Construct and initialise a :class:`TicketStore` for the given data directory.

    The store is backed by ``data_dir/tickets.db`` (sibling to
    ``reconciliation.db``).  :meth:`~TicketStore.initialize` is called before
    returning so the SQLite schema and WAL pragmas are applied.

    Used by both the *reconciliation-enabled* and *disabled* startup branches in
    :func:`run_server` so the same setup is applied consistently.
    """
    from fused_memory.middleware.ticket_store import TicketStore

    store = TicketStore(data_dir / 'tickets.db')
    await store.initialize()
    return store


def build_topic_cluster_store(data_dir: Path) -> TopicClusterStore:
    """Construct and open a :class:`TopicClusterStore` at ``data_dir/'topic_clusters.db'``.

    Sibling to ``tickets.db`` and ``reconciliation.db``. Sync, because the
    store is. A :class:`~fused_memory.server.topic_cluster_store.TopicClusterStoreError`
    from a corrupt row propagates on purpose, failing startup the way an
    invalid config cluster does.

    Mirrors :func:`_build_ticket_store`.
    """
    from fused_memory.server.topic_cluster_store import TopicClusterStore

    store = TopicClusterStore(data_dir / 'topic_clusters.db')
    store.open()
    return store


@dataclasses.dataclass(frozen=True, slots=True)
class _ReconStores:
    """The reconciliation stores MemoryService is constructed with, opened together."""

    journal: ReconciliationJournal
    ledger: ReconLedgerStore | None


async def _open_recon_stores(
    config: FusedMemoryConfig, write_journal: WriteJournal,
) -> _ReconStores | None:
    """Open the reconciliation journal, and the ledger when enabled; ``None`` when reconciliation is off.

    :func:`run_server` opens these before MemoryService and branches its later
    reconciliation wiring on the returned value, not on the config flag again.
    """
    if not config.reconciliation.enabled:
        return None
    from fused_memory.reconciliation.journal import ReconciliationJournal

    journal = ReconciliationJournal(resolve_data_dir(config))
    await journal.initialize()
    journal.set_write_journal(write_journal)
    ledger = (
        await _build_recon_ledger_store(resolve_data_dir(config))
        if config.reconciliation.recon_ledger_enabled
        else None
    )
    return _ReconStores(journal=journal, ledger=ledger)


async def _build_recon_ledger_store(data_dir: Path) -> ReconLedgerStore:
    """Construct and initialise a :class:`ReconLedgerStore` for the given data directory.

    The store is backed by ``data_dir/'reconciliation.db'`` — the same file
    :class:`~fused_memory.reconciliation.journal.ReconciliationJournal` owns,
    opened via a second ``aiosqlite`` connection (WAL mode + busy timeout make
    this safe). :meth:`~ReconLedgerStore.initialize` is called before
    returning so the ``recon_ledger`` table and its indexes are created.

    Mirrors :func:`_build_ticket_store`.
    """
    from fused_memory.reconciliation.recon_ledger import ReconLedgerStore

    store = ReconLedgerStore(data_dir / 'reconciliation.db')
    await store.initialize()
    return store


def _resolve_curator_cost_store_path(config: FusedMemoryConfig) -> Path:
    """The process's one invocations ledger, under :func:`resolve_data_dir`.

    The curator family and recon (stages, judge, verify loop) write it through
    the server's store; the operator script link_heal.py writes its link
    adjudicator rows to the same file.
    """
    return invocations_ledger_path(resolve_data_dir(config))


def _resolve_curator_escalator_state_path(config: FusedMemoryConfig) -> Path:
    """Return the CuratorEscalator burst-log JSON path, under :func:`resolve_data_dir`, apart from the CostStore file."""
    return resolve_data_dir(config) / 'curator_escalator_state.json'


def _build_pack_sweep(
    config: FusedMemoryConfig,
    *,
    tasks: TaskRows,
    ticket_store: TicketStore,
    interceptor: TaskInterceptor,
    known_projects: Mapping[str, str],
    ledger: PackLedger,
) -> PackSweep:
    """The pack sweep, judging through *interceptor*'s filing curator and reading *config* live."""
    from fused_memory.middleware.pack_sweep import PackSweep

    return PackSweep(
        config,
        tasks=tasks,
        ledger=ledger,
        curator=interceptor.curator,
        projects_with_pending_tickets=ticket_store.list_projects_with_pending,
        known_projects=known_projects,
        clock=partial(datetime.now, UTC),
    )


def _pack_sweep_start_line(config: FusedMemoryConfig, ledger_path: Path) -> str:
    settings = config.curator.pack_sweep
    return (
        f'Pack sweep: mode={settings.mode} interval={settings.interval_seconds:.0f}s '
        f'max_judge_calls_per_run={settings.max_judge_calls_per_run} '
        f'max_packs_per_run={settings.max_packs_per_run} ledger={ledger_path}'
    )


async def _start_pack_sweep(
    config: FusedMemoryConfig,
    *,
    tasks: TaskRows | None,
    ticket_store: TicketStore | None,
    interceptor: TaskInterceptor | None,
    known_projects: Mapping[str, str],
) -> asyncio.Task[None] | None:
    """Start the pack sweep's loop in every mode, so ``mode: off`` stays a hot switch both ways."""
    from fused_memory.middleware.pack_ledger import PackLedger, default_ledger_path

    if tasks is None or ticket_store is None or interceptor is None:
        absent = [
            name for name, part in (
                ('task backend', tasks), ('ticket store', ticket_store), ('task interceptor', interceptor),
            ) if part is None
        ]
        logger.info('  Pack sweep: not started (no %s)', ', '.join(absent))
        return None
    ledger_path = default_ledger_path()
    try:
        ledger = await asyncio.to_thread(PackLedger, ledger_path)
    except Exception:
        logger.exception('  Pack sweep: not started (its ledger at %s did not open)', ledger_path)
        return None
    sweep = _build_pack_sweep(
        config,
        tasks=tasks,
        ticket_store=ticket_store,
        interceptor=interceptor,
        known_projects=known_projects,
        ledger=ledger,
    )
    logger.info('  %s', _pack_sweep_start_line(config, ledger_path))
    return asyncio.create_task(sweep.run_loop(), name='pack_sweep')


def _build_ticket_janitor(
    config: FusedMemoryConfig,
    ticket_store: TicketStore,
    task_interceptor: TaskInterceptor | None,
    known_projects: dict[str, str],
) -> TicketJanitor | None:
    """The ticket janitor, wired to drain parked tickets through *task_interceptor*; None when disabled."""
    from fused_memory.middleware.ticket_janitor import TicketJanitor
    from fused_memory.models.scope import configured_primary_root

    janitor_cfg = getattr(config.curator, 'janitor', None)
    if janitor_cfg is None or not janitor_cfg.enabled:
        return None
    return TicketJanitor(
        ticket_store,
        cooldown_secs=janitor_cfg.cooldown_seconds,
        batch_limit=janitor_cfg.batch_limit,
        primary_project_root=configured_primary_root(config.taskmaster),
        liveness_probe=task_interceptor.is_worker_alive if task_interceptor is not None else None,
        signal_ticket_resolved=(
            task_interceptor._signal_ticket_event if task_interceptor is not None else None
        ),
        requeue_ticket=(
            task_interceptor.requeue_awaiting_curation_ticket
            if task_interceptor is not None else None
        ),
        known_projects=known_projects,
        dedup_outage=_dedup_outage_detector_config(config),
        curation_backlog_min_attempts=janitor_cfg.curation_backlog_escalation_min_attempts,
    )


def _dedup_outage_detector_config(
    config: FusedMemoryConfig,
) -> DedupOutageDetectorConfig | None:
    """The janitor's dedup-outage detector config, or None with the curator disabled.

    A deliberately disabled curator has no dedup to lose, so there is no
    outage to detect; its creates record no fail-open mode either.
    ``curator.enabled`` is restart-only, so deciding once at wiring is exact.
    """
    if not config.curator.enabled:
        return None
    return config.curator.janitor.dedup_outage


def _mint_curator_run_id() -> str:
    """A readable per-process curator run id: a fused-memory restart is a run boundary."""
    return f'fused-memory-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{os.getpid()}'


async def _setup_curator_usage_gate(
    config: FusedMemoryConfig,
    *,
    run_id: str | None = None,
) -> tuple[CostStore | None, UsageGate | None]:
    """Open a CostStore and construct a UsageGate for the curator, with leak protection.

    If ``config.usage_cap`` is None or disabled, returns ``(None, None)``
    without allocating any resources.

    The gate is stamped with *run_id* (minted per process when omitted), the
    run key the gate's account events and the curator's invocations share.

    Otherwise the CostStore is opened first (persistent aiosqlite connection).
    The gate is built without it, stamped, and only then given the store through
    ``UsageGate.attach_cost_store``, so the ``reserve_config`` row that attaching
    records carries the run key. If ``UsageGate.__init__``, the attach or the
    success-path log subsequently raises for any reason, both the gate (if
    constructed) and the open store are cleaned up before re-raising — preventing a file-handle / WAL thread leak that would
    occur if the caller's ``finally:`` block never ran.

    **Cancellation hardening:** each cleanup await is wrapped in
    ``asyncio.shield(...)`` and guarded by ``except BaseException:`` +
    log-and-swallow:
    shielding prevents an external cancel from tearing the close mid-flush;
    catching ``BaseException`` ensures a synchronous ``CancelledError``
    originating inside the awaited coroutine cannot mask the original
    ``UsageGate.__init__`` exception.

    Extracted as a module-level helper (mirroring ``_resolve_curator_cost_store_path``)
    so the leak-guard is unit-testable without spinning up the full server.
    """
    if config.usage_cap is None or not config.usage_cap.enabled:
        return (None, None)

    from shared.cost_store import CostStore
    from shared.usage_gate import UsageGate

    db_path = _resolve_curator_cost_store_path(config)
    invocations_store = CostStore(db_path)
    await invocations_store.open()
    logger.info(f'  Invocations ledger: {db_path}')

    curator_usage_gate: UsageGate | None = None
    try:
        curator_usage_gate = UsageGate(config.usage_cap)
        curator_usage_gate.run_id = run_id or _mint_curator_run_id()
        curator_usage_gate.attach_cost_store(invocations_store)
        logger.info(
            f'  Curator usage gate: {curator_usage_gate.account_count} account(s) '
            f'from {config.usage_cap.accounts_file or "inline"}',
        )
    except BaseException:
        if curator_usage_gate is not None:
            try:
                await asyncio.shield(curator_usage_gate.shutdown())
            except BaseException:
                logger.exception('UsageGate shutdown failed during rollback')
        try:
            await asyncio.shield(invocations_store.close())
        except BaseException:
            logger.exception('CostStore close failed during UsageGate init rollback')
        raise

    return (invocations_store, curator_usage_gate)


def _install_safe_tool_wrapper(mcp: Any) -> None:
    """Wrap FastMCP's ToolManager.call_tool to contain BaseException escapes.

    FastMCP's :meth:`ToolManager.call_tool` is the central dispatch chokepoint —
    every ``@mcp.tool()`` call goes through it. Wrapping here covers all
    currently-registered tools and any added later, in one place. Wrapping
    ``add_tool`` would be too late: ``@mcp.tool()`` decorators register at
    import time, before ``create_mcp_server`` returns.

    Contract:

    - :class:`asyncio.CancelledError` is **re-raised** — required for asyncio
      cancellation semantics; swallowing it would leak tasks and break
      structured concurrency.
    - Every other :class:`BaseException` (including :class:`SystemExit`,
      :class:`KeyboardInterrupt`, :class:`BaseExceptionGroup`) is logged at
      ERROR with ``tool_name`` + traceback and a structured error dict is
      returned to the caller, matching the existing tool error-return shape
      ({'error': str, 'error_type': str}).

    Idempotent: if already wrapped (re-entry under tests), the existing
    wrapping is left in place.
    """
    tool_manager = mcp._tool_manager
    if getattr(tool_manager, '_fused_memory_safe_wrapped', False):
        return

    original_call_tool = tool_manager.call_tool

    async def _safe_call_tool(name: str, arguments: dict, *args: Any, **kwargs: Any):
        try:
            return await original_call_tool(name, arguments, *args, **kwargs)
        except asyncio.CancelledError:
            # Required: cancellation must propagate. Never swallow.
            raise
        except BaseException as exc:
            logger.exception(
                'Tool handler escaped exception (defence-in-depth wrapper caught it)',
                extra={'tool_name': name, 'exc_class': type(exc).__name__},
            )
            return {'error': str(exc), 'error_type': type(exc).__name__}

    tool_manager.call_tool = _safe_call_tool
    tool_manager._fused_memory_safe_wrapped = True


def _install_tool_dispatch_guards(
    mcp: Any,
    *,
    known_projects: Mapping[str, str] | None,
    prefix_resolver: PrefixResolver | None,
    residue_spool: MarkupResidueSpool,
    write_journal: WriteJournal,
) -> None:
    """Install the three ``ToolManager.call_tool`` wrappers, in the ONE order that works.

    Three independent concerns share this chokepoint, and the order they are
    installed in is not cosmetic — each call wraps whatever ``call_tool`` it
    finds, so the order decides which one ends up OUTSIDE, and therefore what
    the caller sees when more than one fires:

    1. :func:`~fused_memory.server.str_argument_passthrough.install_str_argument_passthrough`
       — INNERMOST. Keeps a string sent to a ``str | None`` parameter verbatim
       through FastMCP's argument pre-parse (task 7472). It rejects nothing,
       so all that matters is that it sits inside the safe wrapper.
    2. :func:`_install_safe_tool_wrapper` — defence-in-depth.
       Catches BaseException escapes (SystemExit, BaseExceptionGroup, ...) that
       would otherwise poison StreamableHTTPSessionManager's shared task group
       and cascade into uvicorn's main loop. Re-raises CancelledError, which
       asyncio cancellation semantics require.
    3. :func:`~fused_memory.server.boundary_guards.install_boundary_guards` —
       the boundary chain, OUTERMOST: markup guard, unknown-argument guard and
       uuid-prefix guard, as one wrapping. That module states the chain's own
       order and why.

    DO NOT tidy these calls into another order. The guards REJECT by raising
    :class:`fastmcp.exceptions.ToolError` — measured as the only shape that
    survives every output schema, since a returned dict is destroyed by the
    output validation of any tool annotated ``-> str``. A guard installed
    BEFORE ``_install_safe_tool_wrapper`` ends up inside ``_safe_call_tool``,
    which catches BaseException and flattens the rejection into its own
    ``{'error': str, 'error_type': 'ToolError'}`` shape: the structured payload
    survives only as text inside an opaque string.

    Nor can that be fixed by teaching ``_safe_call_tool`` to re-raise ToolError:
    the bundled ``Tool.run`` wraps EVERY tool-body exception into ToolError, so
    such an exemption would gut the containment ``tests/test_tool_safe_wrapper.py``
    pins. Order is the whole mechanism.

    *known_projects* is run_server's ``project_id -> project_root`` registry,
    which the markup guard's storm-escalation sink uses to place a burst in the
    right queue. *prefix_resolver* resolves a bare uuid prefix for the
    uuid-prefix guard, which is absent without one. The recon-report server
    hosts no write tools and gets no boundary chain; it gets the str
    passthrough, the safe wrapper and the unknown-argument guard through
    :func:`_install_recon_report_guards`.

    *residue_spool* is REQUIRED: its ``preserve`` is the floor under the
    markup guard's residue queue. ``add_memory`` declares ``content`` before
    ``project_id``, so a forward-consuming leak in ``content`` eats the routing
    key, and preservation therefore may not depend on routing (task 4809).

    *write_journal* is REQUIRED too: it records each add_memory call the
    markup guard refuses (``rejected_writes``).
    """
    from fused_memory.server.str_argument_passthrough import install_str_argument_passthrough

    install_str_argument_passthrough(mcp)
    _install_safe_tool_wrapper(mcp)
    install_boundary_guards(
        mcp,
        known_projects=known_projects,
        prefix_resolver=prefix_resolver,
        residue_floor=residue_spool.preserve,
        rejected_write_journal=write_journal,
    )


def _install_recon_report_guards(mcp: Any) -> None:
    """The recon-report server's wrappers: the str passthrough innermost, then the safe wrapper, the unknown-argument guard outside.

    Recon LLM agents call its cite_* and report tools over MCP, so a misnamed
    argument there is dropped exactly as on the primary server. Order: see
    :func:`_install_tool_dispatch_guards`.
    """
    from fused_memory.server.str_argument_passthrough import install_str_argument_passthrough
    from fused_memory.server.unknown_argument_guard import install_unknown_argument_guard

    install_str_argument_passthrough(mcp)
    _install_safe_tool_wrapper(mcp)
    install_unknown_argument_guard(mcp)


def _build_uvicorn_config(
    app: Any,
    *,
    host: str,
    port: int,
    graceful_shutdown_timeout: int,
    keepalive_timeout: int | None = None,
) -> Any:  # uvicorn.Config
    """Construct a uvicorn.Config with a bounded graceful-shutdown wait that leaves process logging alone.

    Single tested seam for both uvicorn.Config construction sites (primary
    server and recon-report server) so timeout_graceful_shutdown is always
    wired from ServerConfig.graceful_shutdown_timeout (survey finding D1).
    uvicorn's own default is None (unbounded), which lets a single stuck
    in-flight request hang server.shutdown() indefinitely and starve the
    downstream _graceful_shutdown cleanup and force-exit watchdog.

    The config is built by embedded_uvicorn_config, so uvicorn's records
    propagate to this module's logging.basicConfig handler.

    keepalive_timeout is optional: when omitted, uvicorn's own
    timeout_keep_alive default applies unchanged (matches the pre-existing
    recon-report site, which never set it).
    """
    from fused_memory.server.embedded_uvicorn import embedded_uvicorn_config

    kwargs: dict[str, Any] = {
        'host': host,
        'port': port,
        'timeout_graceful_shutdown': graceful_shutdown_timeout,
    }
    if keepalive_timeout is not None:
        kwargs['timeout_keep_alive'] = keepalive_timeout
    return embedded_uvicorn_config(app, **kwargs)


def _claim_listener(listeners: dict[int, socket.socket], port: int) -> socket.socket | None:
    """Remove and return the systemd-held listening socket for *port*, if any.

    Under ``fused-memory.socket`` the port stays bound across restarts, so
    clients queue instead of being refused. None means the caller binds the
    port itself (not socket-activated, or systemd holds no socket for it).
    """
    sock = listeners.pop(port, None)
    if sock is not None:
        logger.info('  Port %d: serving on the systemd-held socket (survives restarts)', port)
    return sock


def _build_recon_report_components(
    config: FusedMemoryConfig,
    memory_service: Any = None,
    task_interceptor: Any = None,
    known_projects: dict[str, str] | None = None,
    *,
    recon_journal: Any = None,
) -> tuple[Any, Any, Any]:  # (ReconReportState, FastMCP, uvicorn.Config)
    """Construct the recon_report state, FastMCP server, and uvicorn.Config.

    Extracted from run_server() so it can be unit-tested without starting
    any sockets.  Only run_server() starts the reaper and calls uvicorn.Server.serve().

    Optional service args (task β): when provided they are injected into the
    returned ReconReportState so cite_* tools can validate citations at call time.

    Production enforces the known-stage vocabulary here (task 4865), not as a
    ``ReconReportState`` default, because many test modules construct the state
    directly with ad-hoc stage names.

    Args:
        recon_journal: the open ReconciliationJournal (task 3065), used solely by
            ``repair_memory_citation`` to reach the durable ``runs.stage_reports``
            blob of an already-completed run.  Only the reconciliation-ENABLED
            boot path has one; the disabled path passes nothing and the tool then
            degrades to a structured ``journal_unavailable`` refusal rather than
            half-working against a store that does not exist.

    Returns:
        (ReconReportState, FastMCP, uvicorn.Config)
    """
    from fused_memory.server.recon_report import (
        KNOWN_RECON_STAGES,
        ReconReportState,
        create_recon_report_server,
    )
    from fused_memory.server.recon_report_store import ReconReportStore

    ttl = config.reconciliation.recon_report_state_ttl_seconds
    # Recon-report SQLite write-through persistence (task 2716): attach a durable
    # shadow store only when reconciliation is enabled AND persistence is opted
    # in (recon_report_persist_enabled, default True). The store is CONSTRUCTED
    # here but NOT opened — run_server()'s state.start_persistence() opens and
    # hydrates it, mirroring the reaper-not-started-at-build invariant so this
    # factory stays socket-free and test-friendly. store=None (either flag off)
    # keeps fresh in-process runs byte-identical — persistence is a total no-op.
    recon_report_store = None
    if config.reconciliation.enabled and config.reconciliation.recon_report_persist_enabled:
        recon_report_store = ReconReportStore(resolve_data_dir(config) / 'recon_report_state.db')
    state = ReconReportState(
        ttl_seconds=ttl,
        memory_service=memory_service,
        task_interceptor=task_interceptor,
        store=recon_report_store,
        journal=recon_journal,
        known_stages=KNOWN_RECON_STAGES,
    )
    if known_projects is not None:
        state.known_projects = known_projects

    mcp = create_recon_report_server(state)
    _install_recon_report_guards(mcp)

    mcp.settings.host = config.server.host
    mcp.settings.port = config.server.recon_report_port
    mcp.settings.stateless_http = config.server.stateless_http
    mcp.settings.json_response = config.server.json_response

    starlette_app = mcp.streamable_http_app()
    # Apply the same JSON-404 handler as the primary server so that
    # MCP/OAuth-discovery clients don't crash on plain-text 404s from
    # this endpoint either (reviewer design_consistency finding).
    _add_json_http_error_handler(starlette_app)
    shielded_app = _ASGIExceptionShield(starlette_app)

    uv_config = _build_uvicorn_config(
        shielded_app,
        host=config.server.host,
        port=config.server.recon_report_port,
        graceful_shutdown_timeout=config.server.graceful_shutdown_timeout,
    )
    return state, mcp, uv_config


async def _serve_primary_and_recon(
    server: EmbeddedUvicornServer,
    recon_server: EmbeddedUvicornServer,
    *,
    primary_sockets: list[socket.socket] | None,
) -> None:
    """Serve both servers until both stop; a failure in either cancels the other.

    Each serve() runs in its own task, because a bare gather leaves the
    survivor of a failure serving unmanaged. A serve() that returned has run
    uvicorn's own shutdown, and a second one would log it all again, so only a
    server whose serve() was cancelled or raised is shut down here. Contract
    pinned by fused-memory/tests/test_operator_signal_handler.py::TestServePrimaryAndRecon.
    """
    serving = [
        (server, asyncio.create_task(server.serve(sockets=primary_sockets), name='fused_memory_primary')),
        (recon_server, asyncio.create_task(recon_server.serve(), name='fused_memory_recon_report')),
    ]
    tasks = [task for _, task in serving]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)
        raise
    finally:
        for stopped_server, task in serving:
            if not (task.done() and not task.cancelled() and task.exception() is None):
                stopped_server.should_exit = True
                with contextlib.suppress(BaseException):
                    await stopped_server.shutdown()


def _make_operator_stop_callback(
    *servers: Any,
    clock: Callable[[], float] = time.monotonic,
    repeat_window_secs: float = _OPERATOR_STOP_REPEAT_WINDOW_SECS,
) -> Callable[[], None]:
    """Return the ``on_operator_stop`` callback that stops every server together.

    The first signal drains: it sets ``should_exit`` on each server. A repeat
    arriving within ``repeat_window_secs`` of the FIRST signal is the same stop
    delivered twice and is ignored. A later signal also sets ``force_exit``,
    keeping uvicorn's deliberate-second-Ctrl-C escape hatch, which is otherwise
    lost because EmbeddedUvicornServer disables uvicorn's signal capture. Contract pinned by
    fused-memory/tests/test_operator_signal_handler.py::TestOperatorStopCallbackForceExit.
    """
    first_signal_at: float | None = None

    def _stop() -> None:
        nonlocal first_signal_at
        now = clock()
        if first_signal_at is None:
            first_signal_at = now
            for s in servers:
                s.should_exit = True
            return
        since_first = now - first_signal_at
        if since_first < repeat_window_secs:
            logger.info(
                'Repeat stop signal %.3f s after the first ignored as a duplicate delivery',
                since_first,
            )
            return
        logger.warning(
            'Second stop signal %.3f s after the first: forcing exit without '
            'draining in-flight requests',
            since_first,
        )
        for s in servers:
            s.should_exit = True
            s.force_exit = True

    return _stop


def _install_operator_stop_handler(on_operator_stop: Callable[[], None]) -> None:
    """Install SIGTERM/SIGINT handlers that record operator-initiated shutdown.

    Sets the module-level :data:`_operator_stop_received` flag and invokes the
    supplied callback (typically ``lambda: setattr(server, 'should_exit', True)``).
    Mirrors :func:`_register_drain_signal_handler`'s loop / signal.signal
    fallback pattern.

    The servers must be EmbeddedUvicornServer instances, which disable
    uvicorn's signal capture: a plain ``uvicorn.Server.serve()`` replaces
    these handlers for its lifetime and re-raises each caught signal when
    it returns.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning(
            '_install_operator_stop_handler: no running event loop; '
            'SIGTERM/SIGINT handlers not installed',
        )
        return

    def _operator_stop(signame: str) -> None:
        global _operator_stop_received
        _operator_stop_received = True
        logger.info('Received %s — initiating operator shutdown', signame)
        try:
            on_operator_stop()
        except Exception:
            logger.exception('on_operator_stop callback raised')

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _operator_stop, sig.name)
        except NotImplementedError:
            # Windows: no add_signal_handler support. signal.signal hands us
            # (signum, frame); adapt to our (signame,) callback.
            signal.signal(
                sig,
                lambda signum, frame: _operator_stop(signal.Signals(signum).name),
            )


def _register_drain_signal_handler(reconciliation_harness: ReconciliationHarness) -> None:
    """Register a SIGUSR1 handler that triggers reconciliation_harness.drain().

    Uses loop.add_signal_handler (asyncio-safe) when a running event loop is
    available.  Falls back to signal.signal when add_signal_handler raises
    NotImplementedError (Windows only — no add_signal_handler support there).
    If no running event loop is found, logs a warning and installs no handler.

    RuntimeError from add_signal_handler is NOT caught: that error means we are
    not on the main OS thread, and signal.signal would itself raise ValueError in
    that scenario — attempting the fallback would trade one exception for another.
    Since this helper is only invoked from run_server() on the main asyncio thread,
    the RuntimeError path should be unreachable in production; if it is hit, loud
    propagation is preferable to a misleading crash from the fallback.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning('_register_drain_signal_handler: no running event loop; SIGUSR1 handler not installed')
        return

    def _handle_drain_signal() -> None:
        logger.info('SIGUSR1 received — triggering harness drain')
        reconciliation_harness.drain()

    try:
        loop.add_signal_handler(signal.SIGUSR1, _handle_drain_signal)
    except NotImplementedError:
        # NotImplementedError: Windows (no add_signal_handler support).
        # NOTE: RuntimeError is intentionally NOT caught here — it means we are not on
        # the main OS thread, and signal.signal would itself raise ValueError in that case.
        # Let the RuntimeError propagate for an honest failure rather than an unrecoverable fallback.
        logger.debug('loop.add_signal_handler unavailable; falling back to signal.signal for SIGUSR1')
        signal.signal(signal.SIGUSR1, lambda signum, frame: _handle_drain_signal())


async def _graceful_shutdown(
    memory_service: MemoryService,
    task_interceptor: TaskInterceptor | None,
    harness_loop_task: asyncio.Task[None] | None,
    recon_journal: ReconciliationJournal | None,
    event_queue: EventQueue | None = None,
    sqlite_watchdog: SqliteWatchdog | None = None,
    taskmaster: Any = None,
    invocations_store: CostStore | None = None,
    curator_usage_gate: UsageGate | None = None,
    recon_ledger: ReconLedgerStore | None = None,
) -> None:
    """Perform an ordered, exception-resilient server shutdown.

    Shutdown order:
    1. Drain task_interceptor (flush pending commits / targeted reconciliation).
    2. Close task_interceptor (release curator's Qdrant client).
    3. Shutdown curator_usage_gate (cancel resume-probe + drain background
       cost-event tasks, so no write lands on a closed connection).
    4. Cancel SQLite watchdog (purely observational; close before drainer so
       the wedge-detection logic doesn't trip during a legitimate shutdown drain).
    5. Close event_queue (WP-B: bounded flush to SQLite; residue → dead-letter).
       Must happen BEFORE memory_service.close(), because the drainer writes
       into the SQLite event buffer that memory_service owns.
    6. Cancel harness loop task (stops background reconciliation + escalation server).
    7. Close invocations_store (independent SQLite connection). Only safe after
       gate.shutdown() has drained all in-flight save_account_event tasks, and
       after the harness loop has stopped: the recon stages, judge and verify
       loop write their invocations rows through it.
    8. Close Taskmaster supervisor (cleanly tears down the Node child after
       harness/interceptor stop generating new requests). Done before
       memory_service.close() because MemoryService still holds a reference.
    9. Close memory_service (backends, durable queue, write journal, event buffer).
    10. Close reconciliation journal (separate SQLite connection).
    11. Close recon ledger (separate SQLite connection onto the same
        reconciliation.db file; closed after recon_journal).

    Each step runs under asyncio.shield with a bounded timeout so cleanup
    makes progress even when this coroutine itself is being cancelled, and
    one stuck step can't starve the rest.

    Note: the force-exit watchdog is NOT armed here.  It is armed by
    _shutdown_with_watchdog (the lifespan-only entry point) so that unit
    tests can call _graceful_shutdown directly without leaking a 45s
    os._exit(1) daemon timer.
    """
    _sd_notify('STOPPING=1')

    if task_interceptor is not None:
        await _run_shielded('task_interceptor.drain', task_interceptor.drain)
        await _run_shielded('task_interceptor.close', task_interceptor.close)

    if curator_usage_gate is not None:
        await _run_shielded('curator_usage_gate.shutdown', curator_usage_gate.shutdown)

    if sqlite_watchdog is not None:
        await _run_shielded('sqlite_watchdog.close', sqlite_watchdog.close)

    if event_queue is not None:
        await _run_shielded('event_queue.close', event_queue.close)

    if harness_loop_task is not None:
        harness_loop_task.cancel()

        async def _await_harness() -> None:
            with contextlib.suppress(asyncio.CancelledError):
                await harness_loop_task

        await _run_shielded(
            'harness_loop_task',
            _await_harness,
            timeout=_HARNESS_CANCEL_TIMEOUT,
        )

    if invocations_store is not None:
        await _run_shielded('invocations_store.close', invocations_store.close)

    if taskmaster is not None:
        await _run_shielded('taskmaster.close', taskmaster.close)

    await _run_shielded(
        'memory_service.close',
        memory_service.close,
        timeout=_MEMORY_CLOSE_STEP_TIMEOUT,
    )

    if recon_journal is not None:
        await _run_shielded('recon_journal.close', recon_journal.close)

    if recon_ledger is not None:
        await _run_shielded('recon_ledger.close', recon_ledger.close)


async def _shutdown_with_watchdog(**kwargs: Any) -> None:
    """Lifespan-only entry point: arm the force-exit watchdog, then run graceful shutdown.

    The watchdog is interpreter-shutdown safety — it guarantees the process dies
    even if cleanup hangs or non-daemon third-party threads keep the interpreter
    alive after asyncio.run() returns.  It is armed here (not inside
    _graceful_shutdown) so unit tests of pure cleanup orchestration don't leak a
    45s os._exit(1) timer.  The watchdog is cancelled in main() after
    asyncio.run() returns cleanly.

    All kwargs are forwarded to _graceful_shutdown unchanged.  Using **kwargs
    rather than repeating the explicit signature avoids the two functions
    diverging silently if _graceful_shutdown grows a new parameter.
    """
    _arm_force_exit()
    await _graceful_shutdown(**kwargs)


_singleton_socket = None  # Module-level ref to prevent GC


def _acquire_singleton_lock() -> None:
    """Acquire a system-wide singleton lock via a bound socket.

    Raises SystemExit if another instance is already running.
    """
    global _singleton_socket
    import socket

    _singleton_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        # Abstract socket namespace — no filesystem cleanup needed
        _singleton_socket.bind('\0fused-memory-singleton')
    except OSError:
        logger.error(
            'Another fused-memory instance is already running. '
            'Kill it first or use systemctl --user restart fused-memory'
        )
        raise SystemExit(1) from None


def _wire_closure_collaborators(task_interceptor: Any, memory_service: Any) -> None:
    """Hand the interceptor all three consolidation-gate closure collaborators.

    Task 3112 wired the deterministic metadata *scroll* (and its *count*):
    the gate is DORMANT until wired, so this call is the ONLY thing that arms
    the close-time refusal at all. Task 4808 added *exists* as the THIRD
    collaborator — it is what makes the ``unstamped_cluster_member`` refusal
    reachable in production, because without a probe an observed member that
    is live but never stamped into the topic stays invisible (and an id
    missing from the scroll cannot be told apart from one that was absorbed
    and deleted).

    All three are ``project_id``-adapting wrappers: the ``MemoryService``
    methods take that scope FIRST positionally, while the interceptor passes
    it by keyword because it resolves scope per task. *exists* is NOT built
    here — it comes from the shared
    ``consolidation_gate.py::closure_exists_probe``, the same factory
    ``scripts/check_consolidation_closure.py`` binds, so the CLI and the seam
    cannot disagree about that argument adaptation (INV-5). Its docstring
    carries the fail-closed ``TimeoutError`` contract.

    ONE wiring block, called from both ``TaskInterceptor`` construction sites
    in ``server/main.py::run_server`` (reconciliation enabled and disabled).
    "Both construction sites wire all three collaborators" therefore holds BY
    CONSTRUCTION rather than by assertion — which is why the source-text test
    that used to guard it (``'exists=' in`` an ``inspect.getsource`` fragment)
    is gone rather than replaced in kind: it could not distinguish an armed
    probe from ``exists=None``. What guards this now is
    ``tests/test_consolidation_closure_seam.py::TestClosureCollaboratorWiring``,
    which awaits each captured collaborator against a recording stub.

    The extraction also RETIRES the ``NameError`` hazard the previous comment
    recorded: the collaborator definitions used to sit in ``run_server``'s own
    scope, above the reconciliation branch, because defining them inside the
    enabled arm left the disabled arm raising ``NameError`` at startup. They
    now live in this helper's scope, so neither arm can reference an
    undefined name.

    RESIDUAL RISK, stated rather than papered over: a future construction arm
    could still forget to CALL this helper. That failure is strictly smaller
    and louder than the one the deleted test allowed — one missing call
    leaves the whole gate visibly dormant for that config, versus a silently
    half-armed gate that passed a green ``'exists=' in call`` check. It is
    not worth a second meta-test.
    """

    async def _closure_scroll(filters, *, limit, project_id):
        return await memory_service.get_memories_by_metadata(
            project_id, filters, limit=limit
        )

    async def _closure_count(filters, *, project_id):
        return await memory_service.count_memories_by_metadata(project_id, filters)

    task_interceptor.set_consolidation_scroll(
        _closure_scroll,
        count=_closure_count,
        exists=closure_exists_probe(memory_service),
    )


def _wire_audit_trail_archive(task_interceptor: Any, memory_service: Any) -> None:
    """Arm the audit-trail rotation (task 5771); it is dormant until this runs.

    Called from both ``TaskInterceptor`` construction arms, beside
    ``_wire_closure_collaborators``. The rule lives in
    ``reconciliation/audit_trail_rotation.py``.
    """
    task_interceptor.set_audit_trail_archive(memory_service_archive(memory_service))


def main():
    global _operator_stop_received
    _acquire_singleton_lock()
    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        # Pre-handler Ctrl-C only (rare race before the asyncio signal handler
        # is installed). Treat as operator-initiated stop.
        _operator_stop_received = True
        logger.info('KeyboardInterrupt before signal handler installed')
    except asyncio.CancelledError:
        # Top-level CancelledError indicates a cascade — the shutdown was not
        # operator-initiated. Let _operator_stop_received stay False so we
        # exit 1 and systemd's Restart=on-failure brings us back up.
        logger.warning('Top-level CancelledError — likely cascade shutdown')
    except Exception:
        logger.exception('Server error')
    finally:
        # asyncio.run() has returned; cleanup either succeeded or the
        # force-exit watchdog will fire. Hard-exit so non-daemon third-party
        # threads (mem0 PostHog consumer, etc.) can't keep the interpreter
        # alive with a dead event loop and a still-bound listen socket.
        _cancel_force_exit()
        sys.stderr.flush()
        # Operator stop → exit 0 (systemd does not restart).
        # Anything else (cascade, exception) → exit 1 (Restart=on-failure fires).
        os._exit(0 if _operator_stop_received else 1)


if __name__ == '__main__':
    main()
