"""Per-task steward — autonomous escalation handler.

``steward_session_mode`` decides what one escalation's session inherits from the
last.  Under the default ``fresh_per_l0`` every handling starts a new Claude
session with the full briefing plus a digest of the L0s this steward already
concluded and a count of the sessions that already ran on this L0 without
concluding it (both rendered by ``orchestrator/agents/steward_digest.py``);
under ``resume`` one session is carried across escalations via ``--resume``.
Both share the cap-hit resume within one L0.  The steward handles both blocking
escalations (code fixes) and review suggestion triage (create tasks / write
conventions / dismiss).

Lifecycle:
- Started lazily on first escalation (not at workflow start).
- Each handling starts a fresh session (``fresh_per_l0``) or resumes the carried
  one (``resume``).
- Budget-capped at $12 lifetime; auto-re-escalates to level-1 on exhaustion.
- Each escalation gets up to steward_max_attempts total attempts (default 1) before re-escalating to level-1.
- **Every give-up path dismisses its own L0 before publishing an outcome**
  (task 3170) — via ``_auto_escalate_to_human`` when it files an L1, via
  ``_give_up_with_wip`` → ``_dismiss_capped_l0`` when it deliberately does not
  (the wip-gated, task-2060 resume-plan branches).  No pending L0 survives a
  steward give-up.  That dismissal is OBSERVED, not fire-and-forget (task
  4495): ``EscalationQueue.resolve`` is an atomic check-and-set, so a
  ``resolve_issue`` still in flight from the killed agent session can win it —
  and ``_give_up_with_wip`` then publishes ``StewardResolved`` rather than
  misreporting a genuine resolution as a benign interruption.
- A capped escalation is TERMINAL for this TASK until the guard TTL elapses:
  ``_mark_capped`` records it durably and ``_handle_escalation`` becomes a
  no-op for that id, for this steward AND for any steward a later redeploy
  builds for the same task.
- Stopped by the workflow after task completion + grace period.

The give-up contract is load-bearing for BOTH workflow waiters, which is why
it lives here rather than in either consumer.  ``_mark_blocked`` →
``_await_steward_completion`` reads the published outcome off the in-process
channel, where every outcome is tagged with the escalation it is about
(``PublishedStewardOutcome``); ``run()``'s ESCALATED branch →
``_wait_for_resolution`` is escalation-queue-only and is woken ONLY by the
dismissal (``resolve`` → ``_resolve_callback`` →
``harness._on_escalation_resolved`` → ``_escalation_events[task_id].set()``).  A new early return that publishes
without dismissing is therefore invisible to the second waiter — it parks the
workflow forever while this steward re-handles the record at loop speed, which
is exactly what task 2248 shipped.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import MutableMapping, MutableSet
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from escalation.classify import closed_by_non_sweep_resolver
from shared.account_reserve import WorkClass, WorkKind
from shared.cli_invoke import (
    AllAccountsCappedException,
    invoke_with_cap_retry,
    is_timed_out_with_progress,
)
from shared.proc_group import terminate_process_group
from shared.process_cost import next_resume_prior

from orchestrator.agents.invoke import invoke_agent
from orchestrator.agents.roles import STEWARD
from orchestrator.agents.steward_digest import EarlierAttempts, HandledL0
from orchestrator.event_store import EventStore, EventType, cli_resume_failed_data
from orchestrator.guard_state import PersistentMap, PersistentSet, guard_path
from orchestrator.routing import RoleDefaults
from orchestrator.routing_dispatch import resolve_and_record_route
from orchestrator.workflow_types import (
    PublishedStewardOutcome,
    StewardBudgetExhausted,
    StewardInterrupted,
    StewardReescalatedL1,
    StewardResolved,
    WorkflowState,
    classify_failure,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from escalation.models import Escalation
    from escalation.queue import EscalationQueue
    from shared.config_dir import TaskConfigDir
    from shared.cost_store import CostStore
    from shared.usage_gate import UsageGate

    from orchestrator.agents.briefing import BriefingAssembler
    from orchestrator.config import OrchestratorConfig
    from orchestrator.mcp_lifecycle import McpLifecycle
    from orchestrator.workflow_types import StewardOutcome

logger = logging.getLogger(__name__)

# Hard cap on consecutive cap-hit retries in _invoke_with_session.  Legitimate
# retries are bounded by the failover-account count plus a few same-account
# resumes; anything past this indicates a misconfigured gate or a loop bug
# (e.g. a mock that never settles), so we raise instead of spinning.
_MAX_CAP_RETRIES = 16

# Backstop for ``_run_loop``: if the same generic ``Exception`` keeps firing
# this many times in a row (no progress), bail to L1 instead of churning.
# Catches conditions the loop cannot recover from on its own — MCP unreachable,
# system_prompt file gone, deeper invariant breakage — without requiring a
# new typed exception per case.  Independent of ``steward_max_attempts``,
# which guards a single escalation; this guards the loop itself.
_MAX_LOOP_ERRORS = 3


# How long a steward's give-up is remembered across restarts.  An upper bound
# on the subject, not a tuning dial: seven days is the realistic lifetime of one
# escalation record, and the state must not outlive it.  Past the TTL the
# record is uncapped again and its ladder is full.
_STEWARD_GUARD_TTL = timedelta(days=7)


@dataclass
class StewardMetrics:
    invocations: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: int = 0
    escalations_handled: int = 0
    escalations_reescalated: int = 0
    timeouts_recovered: int = 0
    empty_outputs_recovered: int = 0
    # Subprocess-level liveness counter (task 3170, review fix D4).  Bumped at
    # the START of every agent subprocess attempt — including each cap-hit
    # failover retry INSIDE one `invoke_with_cap_retry` call, which `invocations`
    # cannot see because that counter is bumped only after the whole retry loop
    # returns (:597).  Under an all-accounts-capped window the retry loop sleeps
    # a cooldown (<= _MAX_CAP_COOLDOWN_SECS, 300s) between attempts and can span
    # hours, so `invocations` alone reads a perfectly HEALTHY steward as silent.
    # See TaskWorkflow._steward_progress_counter, whose idle-window refresh
    # consumes this.
    subprocess_attempts: int = 0


class TaskSteward:
    """Per-task steward — handles each escalation in the session ``steward_session_mode`` selects."""

    def __init__(
        self,
        task_id: str,
        task: dict,
        worktree: Path,
        config: OrchestratorConfig,
        mcp: McpLifecycle,
        escalation_queue: EscalationQueue,
        briefing: BriefingAssembler,
        usage_gate: UsageGate | None = None,
        config_dir: TaskConfigDir | None = None,
        event_store: EventStore | None = None,
        cost_store: CostStore | None = None,
    ):
        self.task_id = task_id
        self.task = task
        self.worktree = worktree
        self.config = config
        self.mcp = mcp
        self.escalation_queue = escalation_queue
        self.briefing = briefing
        self.usage_gate = usage_gate
        self._config_dir = config_dir
        self.event_store = event_store
        self.cost_store = cost_store

        self._session_id: str | None = None
        self._session_reported_total_usd: float | None = None
        self._stopped = False
        self._task: asyncio.Task | None = None
        # The four guards below are restart-durable and TTL-bounded (task
        # 5352), keyed by (TASK, escalation id): one file per task under
        # <project_root>/data/orchestrator/guards/<guard>/<task_id>.json, so a
        # fleet redeploy no longer hands a record that already exhausted its
        # ladder a fresh full budget, and a redeployed steward for the SAME
        # task reads the same file.  A project_root that cannot be resolved
        # yields the in-memory mode — the pre-5352 behaviour — with no branch
        # at any consumption site.
        #
        # The per-task scoping is load-bearing, not tidiness.  Both places
        # that ENUMERATE rather than test membership read the whole set, so a
        # file shared by every steward in the process made
        # _log_capped_idle_once warn with a count and a list of escalations
        # belonging to OTHER tasks — falsifying task 3170's incident signal,
        # whose success condition is silence — and made
        # _watch_for_escalation's argv grow with a week of fleet-wide cap
        # history.  A task id as a filename component follows
        # orchestrator/src/orchestrator/cli.py::_write_task_file, so there is
        # no new sanitisation contract here.
        self._retry_counts: MutableMapping[str, int] = PersistentMap(
            guard_path(config.project_root, 'steward_retry_counts', f'{task_id}.json'),
            ttl=_STEWARD_GUARD_TTL,
        )
        self._timeout_counts: MutableMapping[str, int] = PersistentMap(
            guard_path(config.project_root, 'steward_timeout_counts', f'{task_id}.json'),
            ttl=_STEWARD_GUARD_TTL,
        )
        self._empty_output_counts: MutableMapping[str, int] = PersistentMap(
            guard_path(
                config.project_root, 'steward_empty_output_counts', f'{task_id}.json',
            ),
            ttl=_STEWARD_GUARD_TTL,
        )
        # Paid-for pre-triage outcome per escalation id (task 5821): every
        # re-handle of the same L0 (timeout / empty-output re-queue) would
        # otherwise pay for triage again.  Holds the fallback (original)
        # escalation too when triage ran and produced no usable verdict.
        self._pretriaged: dict[str, Escalation] = {}
        # Escalations a steward has permanently given up on — TERMINAL for this
        # TASK, never re-handled (task 3170, fix B).  Before this existed
        # nothing recorded that a cap had already fired, so ANY early return
        # from _handle_escalation left the record pending, _next_escalation
        # re-returned it from a synchronous read, and _run_loop re-handled it at
        # loop speed with no sleep and no state change (1,183,854 identical log
        # lines in 20.5h on reify 5189, each iteration also awaiting a
        # `git rev-list` subprocess via the wip probe).  Populated by
        # _mark_capped at every cap-fire early return and honoured at three
        # sites: _handle_escalation's early return, _next_escalation's filter,
        # and the watcher's --exclude-id argv.
        self._capped_escalations: MutableSet[str] = PersistentSet(
            guard_path(
                config.project_root, 'steward_capped_escalations', f'{task_id}.json',
            ),
            ttl=_STEWARD_GUARD_TTL,
        )
        # Loud-ONCE guard for the capped-only idle state (see
        # _log_capped_idle_once).  Reset whenever a non-capped escalation is
        # handled, so a later relapse into the idle state logs again.
        self._capped_idle_logged = False
        self.metrics = StewardMetrics()

        # Outcome channel (task 2248 / W9-delta): the workflow registers a
        # per-task asyncio.Queue + a wip-derivation probe via the setters
        # below (in TaskWorkflow._ensure_steward_started).  Both stay None
        # for stewards built without that wiring (most of this module's
        # unit tests, and any other caller) — _publish_outcome is a no-op
        # and the wip-gated guards below default to wip=False in that case.
        self._outcome_channel: asyncio.Queue[PublishedStewardOutcome] | None = None
        self._wip_probe: Callable[[], Awaitable[bool]] | None = None
        # The L0s this instance concluded, oldest first.
        self._handled: tuple[HandledL0, ...] = ()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the steward event loop as a background asyncio.Task."""
        self._task = asyncio.create_task(
            self._run_loop(), name=f'steward-{self.task_id}',
        )
        logger.info(f'Steward started for task {self.task_id}')

    def set_outcome_channel(
        self, channel: asyncio.Queue[PublishedStewardOutcome],
    ) -> None:
        """Register the in-process channel :meth:`_handle_escalation` publishes on.

        Every publication is a :class:`PublishedStewardOutcome` tagged with the
        escalation it is about.  Wired by
        :meth:`TaskWorkflow._ensure_steward_started`.  Left unset
        (``None``) by every caller that does not need the typed outcome —
        :meth:`_publish_outcome` is then a no-op.
        """
        self._outcome_channel = channel

    def set_wip_probe(self, probe: Callable[[], Awaitable[bool]]) -> None:
        """Register the callable used to derive ``wip_commits_present``.

        Wired by :meth:`TaskWorkflow._ensure_steward_started` to
        ``TaskWorkflow._worktree_has_wip_commits`` — the SAME implementation
        the workflow uses for its own grace-timeout case, so wip is derived
        via one shared primitive (``git_ops.worktree_has_unsaved_work``).
        """
        self._wip_probe = probe

    def _publish_outcome(self, escalation: Escalation, outcome: StewardOutcome) -> None:
        """Record *escalation*'s conclusion and put *outcome*, tagged with its id, on the channel.

        Publication reaches the instance's handled-L0 record (``_handled``, the
        digest a fresh session is briefed with) and the workflow channel.  The
        record is kept whether or not a channel is set; the channel put is a
        no-op when none is.

        Synchronous (``put_nowait``, not ``await queue.put``) so it is safe
        to call from both async call sites (``_handle_escalation``) and sync
        ones (``_auto_escalate_to_human``).  A per-task ``asyncio.Queue`` is
        unbounded by construction here, so ``put_nowait`` never raises
        ``QueueFull``.
        """
        self._handled = (
            *self._handled, HandledL0(escalation.id, escalation.category, outcome),
        )
        if self._outcome_channel is not None:
            self._outcome_channel.put_nowait(
                PublishedStewardOutcome(escalation.id, outcome),
            )

    def _carries_session_across_l0s(self) -> bool:
        """The one membership rule of the ``steward_session_mode`` axis.

        Read at use time, so a hot reload applies from the next handling.
        """
        return self.config.steward_session_mode == 'resume'

    def _briefing_digest(self) -> tuple[HandledL0, ...]:
        """The concluded L0s a full briefing carries: ``self._handled`` under ``fresh_per_l0``.

        Under ``resume`` it is ``()`` on every full briefing, including the ones
        built for a session that holds no history (the first L0, the L0 after an
        empty-output drop, a fresh retry after a rejected resume). That keeps the
        resume arm byte-identical to the pre-5819 steward, which is what makes it
        the shadow-eval comparison arm (task 5820).
        """
        return () if self._carries_session_across_l0s() else self._handled

    def _earlier_attempts(self, escalation_id: str) -> EarlierAttempts:
        """The sessions that already ran on *escalation_id* without concluding it, for a full briefing.

        Read off the per-escalation guard counters under ``fresh_per_l0``, so a
        re-handle after a timeout kill, a left-pending attempt or an empty
        output knows it is not the first.  Under ``resume`` it is always empty,
        for the same byte parity as :meth:`_briefing_digest`.
        """
        if self._carries_session_across_l0s():
            return EarlierAttempts()
        return EarlierAttempts(
            timed_out=self._timeout_counts.get(escalation_id, 0),
            left_pending=self._retry_counts.get(escalation_id, 0),
            no_output=self._empty_output_counts.get(escalation_id, 0),
        )

    async def stop(self) -> None:
        """Cancel the steward loop and cleanup."""
        self._stopped = True
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        logger.info(
            f'Steward stopped for task {self.task_id} '
            f'(invocations={self.metrics.invocations}, '
            f'cost=${self.metrics.total_cost_usd:.2f})'
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        """Watch for escalations, handle them, repeat until stopped.

        Terminal-error classification keeps a single permanent error from
        becoming a tight retry storm (the prior bug burned ~150 iterations in
        15 minutes against a deleted worktree).  The two guards are:

        - ``WorktreeMissing`` / vanished ``self.worktree``: the task's
          working directory is gone (typical: human marked the task ``done``
          and cleaned up).  No recovery possible — escalate to L1 and stop.
        - ``_loop_error_count``: an unconditional backstop on the generic
          ``except Exception`` path so any other persistent failure (MCP
          unreachable, etc.) is bounded.
        - ``_capped_escalations`` (task 3170): an escalation a steward has
          given up on is TERMINAL for the task — durably, so a redeploy does
          not re-adopt it (task 5352) — so ``_next_escalation`` filters it out
          and this loop falls into its 1s backoff instead of re-handling it
          forever.  Entry into that idle state is announced once via
          ``_log_capped_idle_once`` — the flag is cleared below whenever a
          live escalation is handled.
        """
        from orchestrator.git_ops import WorktreeMissing

        loop_error_count = 0
        while not self._stopped:
            escalation: Escalation | None = None
            try:
                escalation = await self._next_escalation()
                if self._stopped:
                    break
                if escalation is None:
                    # Transient failure (watcher crash, non-level-0 event,
                    # parse error) OR the capped-only idle state.  Brief
                    # backoff before retrying either way.
                    self._log_capped_idle_once()
                    await asyncio.sleep(1)
                    continue
                await self._handle_escalation(escalation)
                self._capped_idle_logged = False  # a live escalation ends the idle state
                loop_error_count = 0  # reset on a clean iteration
            except asyncio.CancelledError:
                raise
            except WorktreeMissing as exc:
                logger.warning(
                    f'Steward for task {self.task_id}: worktree {exc.path} '
                    f'missing — auto-escalating and stopping'
                )
                if escalation is not None:
                    self._auto_escalate_to_human(
                        escalation,
                        f'Worktree missing: {exc.path} — task abandoned',
                    )
                self._stopped = True
                return
            except Exception:
                # Treat a vanished worktree as terminal even when surfacing
                # as a generic ``Exception`` (cli_invoke's subprocess failure
                # is a plain ``FileNotFoundError``, not ``WorktreeMissing``).
                if not self.worktree.is_dir():
                    logger.warning(
                        f'Steward for task {self.task_id}: worktree '
                        f'{self.worktree} no longer exists — auto-escalating '
                        f'and stopping'
                    )
                    if escalation is not None:
                        self._auto_escalate_to_human(
                            escalation,
                            f'Worktree missing: {self.worktree} — task abandoned',
                        )
                    self._stopped = True
                    return
                loop_error_count += 1
                logger.exception(
                    f'Steward for task {self.task_id}: unhandled error in '
                    f'loop ({loop_error_count}/{_MAX_LOOP_ERRORS})'
                )
                if loop_error_count >= _MAX_LOOP_ERRORS:
                    logger.error(
                        f'Steward for task {self.task_id}: loop error budget '
                        f'exhausted ({loop_error_count}) — stopping'
                    )
                    if escalation is not None:
                        self._auto_escalate_to_human(
                            escalation,
                            f'Steward loop error budget exhausted '
                            f'({loop_error_count} consecutive failures)',
                        )
                    self._stopped = True
                    return
                await asyncio.sleep(2)

    # ------------------------------------------------------------------
    # Escalation retrieval
    # ------------------------------------------------------------------

    async def _next_escalation(self) -> Escalation | None:
        """Get the next level-0 pending escalation.

        Checks for already-pending escalations before starting the watcher
        to avoid a race between escalation submission and watcher startup.

        Escalations in ``_capped_escalations`` are filtered out of BOTH the
        synchronous read and the watcher's return (task 3170, fix B): a record
        this steward has already given up on is terminal, so re-picking it at
        ANY rate is wasted work — and, worse, a capped record sitting at the
        head of the pending list would keep blocking genuinely new escalations
        behind it.  Returning ``None`` here routes ``_run_loop`` into its
        existing 1s backoff instead.
        """
        pending = [
            e for e in self.escalation_queue.get_by_task(
                self.task_id, status='pending', level=0,
            )
            if e.id not in self._capped_escalations
        ]
        if pending:
            return pending[0]

        # Everything pending was filtered out as capped: this steward is now
        # idle holding escalations only the workflow can dispose of, and is
        # about to BLOCK on the watcher.  Announce it here rather than only on
        # `_run_loop`'s None path — in the steady state the watcher blocks on
        # inotify and never returns, so the None path is not reached.
        self._log_capped_idle_once()

        esc = await self._watch_for_escalation()
        if esc is not None and esc.level != 0:
            return None
        if esc is not None and esc.id in self._capped_escalations:
            return None
        return esc

    async def _watch_for_escalation(self) -> Escalation | None:
        """Block on the inotify watcher subprocess until an escalation arrives."""
        from escalation.models import Escalation as EscModel

        queue_dir = self.escalation_queue.queue_dir
        cmd = [
            'python', '-m', 'escalation.watcher',
            '--queue-dir', str(queue_dir),
            '--task-id', self.task_id,
            '--level', '0',
        ]
        # Load-bearing (task 3170, fix B): without this, a capped-but-still-
        # pending record turns every watcher call into "returns instantly, loop
        # re-spins" — the watcher arms inotify then runs _initial_scan, which
        # emits an already-pending match immediately and exits.  Excluding the
        # capped ids makes the watcher BLOCK on inotify (zero CPU) until
        # genuinely new work arrives, instead of respawning a subprocess per
        # loop iteration.  `--exclude-id` is repeatable and already documented
        # as excluding "from initial scan AND event loop"
        # (escalation/watcher.py:199-201), so no change is needed there.
        # Sorted for a deterministic argv.
        for capped_id in sorted(self._capped_escalations):
            cmd.extend(['--exclude-id', capped_id])

        proc = None
        pgid: int | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.config.project_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            # Capture pgid at spawn; start_new_session guarantees pgid == pid.
            pgid = proc.pid
            stdout, stderr = await proc.communicate()
        except asyncio.CancelledError:
            if proc is not None and pgid is not None and proc.returncode is None:
                await terminate_process_group(proc, pgid, grace_secs=5.0)
            raise
        except Exception as e:
            logger.warning(f'Steward watcher failed for task {self.task_id}: {e}')
            return None

        if proc.returncode != 0 or not stdout.strip():
            if stderr:
                logger.warning(
                    f'Steward watcher stderr for task {self.task_id}: '
                    f'{stderr.decode()[:200]}'
                )
            return None

        try:
            data = json.loads(stdout.decode())
            return EscModel.from_dict(data)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f'Steward watcher parse error: {e}')
            return None

    # ------------------------------------------------------------------
    # Escalation handling
    # ------------------------------------------------------------------

    async def _handle_escalation(self, escalation: Escalation) -> None:
        """Handle a single escalation: fresh session or carried one, per ``steward_session_mode``.

        **Every give-up path below dismisses its own L0 before publishing an
        outcome** (task 3170) — ``_auto_escalate_to_human`` does it as part of
        filing the L1, and the two wip-gated branches (which deliberately file
        no L1, per task-2060 resume-plan semantics) do it via
        ``_give_up_with_wip``, THE single converged body behind both of them.
        No pending L0 may survive a give-up: the
        ``run()``-ESCALATED waiter never reads the outcome channel, so a
        publish-without-dismiss is invisible to it and strands the workflow.
        Any NEW early return added here inherits that obligation.

        A capped escalation is TERMINAL for this task (task 3170, fix B;
        made durable by task 5352): once any guard below has fired,
        ``_mark_capped`` records the id and this method becomes a no-op for
        it, in this steward and in any steward a later redeploy builds.  The early return sits ABOVE the
        "handling escalation" info log deliberately — a capped record must
        produce no further log lines at all, which is the O(1)-not-O(10^6)
        signal that distinguishes a healthy idle steward from the spin this
        guard exists to prevent.
        """
        if escalation.id in self._capped_escalations:
            logger.debug(
                f'Steward for task {self.task_id}: {escalation.id} already '
                f'capped — not re-handling (terminal for this steward)'
            )
            return

        logger.info(
            f'Steward for task {self.task_id}: handling escalation '
            f'{escalation.id} [{escalation.category}] — {escalation.summary}'
        )

        # Pre-flight: a vanished worktree is terminal.  No point invoking the
        # subprocess (which would fail with FileNotFoundError on cwd) or
        # consuming retry budget.  Auto-escalate and stop the loop.
        if not self.worktree.is_dir():
            logger.warning(
                f'Steward for task {self.task_id}: worktree {self.worktree} '
                f'missing — auto-escalating and stopping'
            )
            self._auto_escalate_to_human(
                escalation,
                f'Worktree missing: {self.worktree} — task abandoned',
            )
            self._mark_capped(escalation.id)
            self._stopped = True
            return

        if self._give_up_if_lifetime_budget_spent(escalation):
            return

        # Guard: per-escalation retry limit
        retry_count = self._retry_counts.get(escalation.id, 0)
        if retry_count >= self.config.steward_max_attempts:
            wip = await self._wip_probe() if self._wip_probe else False
            outcome = StewardInterrupted(reason='attempt_cap', wip_commits_present=wip)
            if wip:
                # Task-2060 lesson: a wall-clock kill with partial WIP commits
                # must resume the plan, not be triaged as "steward failed" via
                # an L1.  Skip _auto_escalate_to_human entirely — but still
                # dismiss the L0 first, per the converged give-up contract
                # (task 3170).  _give_up_with_wip owns dismiss-THEN-publish and
                # the task-4495 race branch; it is THE single body behind both
                # wip-gated guards, so the drift this comment used to only warn
                # about is now structurally impossible.  Both downstream
                # dismissal sites (_mark_blocked's loop,
                # _await_steward_completion's override) remain as idempotent
                # backstops — EscalationQueue.resolve is a documented no-op on
                # a non-pending record.
                self._give_up_with_wip(escalation, outcome)
            else:
                self._auto_escalate_to_human(
                    escalation,
                    f'Failed after {retry_count} attempt{"s" if retry_count != 1 else ""}: {escalation.summary}',
                    outcome=outcome,
                )
            # Marked for BOTH branches: the give-up is terminal for this
            # steward regardless of whether it filed an L1.
            self._mark_capped(escalation.id)
            return

        # Guard: per-escalation timeout-kill cap
        timeout_count = self._timeout_counts.get(escalation.id, 0)
        if timeout_count >= self.config.steward_max_timeouts_per_escalation:
            wip = await self._wip_probe() if self._wip_probe else False
            outcome = StewardInterrupted(reason='timeout', wip_commits_present=wip)
            if wip:
                # Same converged give-up contract as the attempt-cap branch
                # above (task 3170), now literally the same code: both call
                # _give_up_with_wip, which reads the reason off the outcome, so
                # neither wip branch CAN drift from the other.
                self._give_up_with_wip(escalation, outcome)
            else:
                self._auto_escalate_to_human(
                    escalation,
                    f'Invocation repeatedly timed out ({timeout_count}/{self.config.steward_max_timeouts_per_escalation})',
                    outcome=outcome,
                )
            self._mark_capped(escalation.id)
            return

        # Guard: per-escalation empty-output cap
        empty_output_count = self._empty_output_counts.get(escalation.id, 0)
        if empty_output_count >= self.config.steward_max_empty_outputs_per_escalation:
            self._auto_escalate_to_human(
                escalation,
                f'Invocation repeatedly produced no output '
                f'({empty_output_count}/{self.config.steward_max_empty_outputs_per_escalation})',
            )
            self._mark_capped(escalation.id)
            return

        cwd = self.worktree

        # Pre-triage large suggestion sets before invoking the steward session
        if escalation.category == 'review_suggestions' and escalation.detail:
            try:
                suggestions = json.loads(_strip_hash_prefix(escalation.detail))
            except (json.JSONDecodeError, TypeError):
                suggestions = []
            if len(suggestions) >= self.config.suggestion_triage_threshold:
                logger.info(
                    f'Steward for task {self.task_id}: pre-triaging '
                    f'{len(suggestions)} suggestions'
                )
                escalation = await self._pre_triage_suggestions(escalation)
                # The CLI checks --max-budget-usd only between turns, so a
                # triage can overshoot the headroom its own guard left.
                if self._give_up_if_lifetime_budget_spent(escalation):
                    return

        if not self._carries_session_across_l0s():
            self._drop_session()

        # Prompt: initial (full briefing) vs continuation (just the escalation)
        is_initial = self._session_id is None
        if is_initial:
            pending_dicts = [
                e.to_dict()
                for e in self.escalation_queue.get_by_task(
                    self.task_id, status='pending',
                )
            ]
            prompt = await self.briefing.build_steward_initial_prompt(
                task=self.task,
                escalation=escalation.to_dict(),
                pending_escalations=pending_dicts,
                worktree=self.worktree,
                handled=self._briefing_digest(),
                earlier_attempts=self._earlier_attempts(escalation.id),
            )
        else:
            prompt = await self.briefing.build_steward_continuation_prompt(
                task=self.task,
                escalation=escalation.to_dict(),
            )

        # MCP config
        esc_cfg = self.config.escalation
        escalation_url = f'http://{esc_cfg.host}:{esc_cfg.port}/mcp'
        mcp_config = self.mcp.mcp_config_json(escalation_url=escalation_url)

        per_invocation = min(
            self.config.budgets.steward, self._remaining_lifetime_budget(),
        )

        # Invoke with session persistence and cap-hit recovery
        result = await self._invoke_with_session(
            prompt=prompt,
            cwd=cwd,
            mcp_config=mcp_config,
            per_invocation_budget=per_invocation,
            escalation=escalation,
        )

        # Track metrics
        self.metrics.invocations += 1
        self.metrics.total_cost_usd += result.cost_usd
        self.metrics.total_duration_ms += result.duration_ms

        logger.info(
            f'Steward for task {self.task_id}: invocation complete '
            f'(success={result.success}, cost=${result.cost_usd:.2f}, '
            f'turns={result.turns})'
        )

        is_timeout = _is_timeout_kill(result)

        if self.event_store:
            self.event_store.emit(
                EventType.invocation_end,
                task_id=self.task_id, phase=WorkflowState.ESCALATED.value, role='steward',
                cost_usd=result.cost_usd, duration_ms=result.duration_ms,
                data={
                    'turns': result.turns, 'success': result.success,
                    'escalation_id': escalation.id,
                    'category': escalation.category,
                    'retry_count': retry_count,
                    'account_name': result.account_name,
                    'timed_out': is_timeout,
                    # Sibling of the workflow._invoke emitter (task 3639): keep
                    # the two agent-invocation row shapes symmetric so one
                    # runs.db query covers both roles.  Emitted unconditionally,
                    # False included, so the false-positive rate has a
                    # denominator.
                    'ended_awaiting_background': result.ended_awaiting_background,
                    'retry_aborted': result.retry_aborted,
                    'cost_basis': result.cost_basis.value,
                    'cost_delta_clamped': result.cost_delta_clamped,
                },
            )

        # A declined retry means the escalation stopped being pending during
        # the run, so the returned attempt is no verdict on it: neither
        # recovery carve-out below applies.
        if result.retry_aborted:
            logger.info(
                f'Steward for task {self.task_id}: retry cancelled — '
                f'{escalation.id} is no longer pending'
            )
        # Timeout-kill: treat as recoverable — do NOT consume retry budget.
        # The escalation remains pending so the run loop re-queues it naturally.
        elif is_timeout:
            self.metrics.timeouts_recovered += 1
            self._timeout_counts[escalation.id] = (
                self._timeout_counts.get(escalation.id, 0) + 1
            )
            logger.warning(
                f'Steward for task {self.task_id}: invocation timed out after '
                f'{self.config.timeouts.steward:.0f}s — treating as recoverable, '
                f'retry_count NOT incremented (escalation remains pending: '
                f'{escalation.id}, timeout_count: '
                f'{self._timeout_counts[escalation.id]}/'
                f'{self.config.steward_max_timeouts_per_escalation})'
            )
            return
        elif _is_empty_output(result):
            self.metrics.empty_outputs_recovered += 1
            self._empty_output_counts[escalation.id] = (
                self._empty_output_counts.get(escalation.id, 0) + 1
            )
            # Empty stdout means the Claude subprocess exited before producing JSON.
            # The dominant cause is --resume hitting a session the per-project store
            # can't find (stale id from a prior cwd / expired session). Drop the
            # session id so the next attempt rebuilds a fresh initial prompt at the
            # current cwd instead of repeating the same instant failure.
            cleared = self._session_id is not None
            self._drop_session()
            logger.warning(
                f'Steward for task {self.task_id}: invocation produced no output '
                f'(empty stdout) — retry_count NOT incremented '
                f'(escalation remains pending: {escalation.id}, '
                f'empty_output_count: {self._empty_output_counts[escalation.id]}/'
                f'{self.config.steward_max_empty_outputs_per_escalation}, '
                f'session_cleared={cleared})'
            )
            return

        # Patch resolution metadata
        self._patch_resolution_metadata(escalation.id, result)

        # Check if escalation was actually resolved
        updated = self.escalation_queue.get(escalation.id)
        if updated and updated.status == 'pending':
            self._retry_counts[escalation.id] = retry_count + 1
            logger.warning(
                f'Steward for task {self.task_id}: escalation {escalation.id} '
                f'still pending (attempt {retry_count + 1}/'
                f'{self.config.steward_max_attempts})'
            )
        else:
            self.metrics.escalations_handled += 1
            # Clean up per-escalation counters on successful resolution so the
            # steward dict does not accumulate stale entries indefinitely.
            self._retry_counts.pop(escalation.id, None)
            self._timeout_counts.pop(escalation.id, None)
            self._empty_output_counts.pop(escalation.id, None)
            resolution_text = (
                (updated.resolution if updated else None)
                or result.output
                or escalation.summary
            )
            self._publish_outcome(
                escalation, StewardResolved(resolution_text=resolution_text),
            )

    # ------------------------------------------------------------------
    # Session-aware invocation with cap-hit recovery
    # ------------------------------------------------------------------

    async def _invoke_agent_counted(self, **kwargs):
        """``invoke_fn`` shim that records a subprocess-level liveness tick.

        Task 3170, review fix D4.  ``metrics.invocations`` is bumped only after
        :meth:`_invoke_with_session` returns (:597), i.e. after the WHOLE
        ``invoke_with_cap_retry`` loop finishes.  That loop legitimately runs up
        to ``_MAX_CAP_RETRIES`` (16) subprocess attempts behind that single
        return, sleeping an exponential cooldown (capped at 300s) between them
        while it waits for a usage-cap reset — a routine, designed-for condition
        here.  A steward parked in that wait is HEALTHY but invisible to
        ``invocations``, and
        :meth:`TaskWorkflow._wait_for_resolution`'s idle window would expire on
        it and kill the agent mid-work.

        Bumping at the START of each attempt (before awaiting the subprocess)
        is what makes the signal sound: the longest gap between two ticks is one
        cap cooldown plus one enforced invocation ceiling
        (``timeouts.steward``, or ``timeouts.triage`` for a pre-triage
        attempt), which stays inside the waiter's
        ``timeouts.steward + steward_completion_timeout`` window rather than
        exceeding it by an unbounded multiple of the cap-retry count.

        Kwargs are forwarded verbatim to :func:`invoke_agent` — including the
        ``backend`` kwarg that ``invoke_with_cap_retry`` (shared/cli_invoke.py)
        forwards into the dispatched call only when a custom ``invoke_fn`` is
        supplied — see its multi-backend reconnect block — whose disposition
        is unchanged by this shim.
        """
        self.metrics.subprocess_attempts += 1
        return await invoke_agent(**kwargs)

    async def _invoke_with_session(
        self,
        prompt: str,
        cwd: Path,
        mcp_config: dict,
        per_invocation_budget: float,
        escalation: Escalation,
    ):
        """Invoke the steward agent, resuming the carried session if there is one.

        Delegates the account-failover cap-retry loop (usage-gate slot
        management, cap-hit detection, the zero-output wedge guard, 401/403
        auth routing) to the shared ``invoke_with_cap_retry``.  This method
        does only session-id bookkeeping: it forwards ``self._session_id``
        as ``resume_session_id`` when a prior session exists, and captures
        the result's ``session_id`` for the next call.  A fresh session
        replaces ``_session_id`` only after the CLI provably rejected the
        armed resume, and that replacement is reported
        (``_note_rejected_resume``).

        Under ``fresh_per_l0`` ``_handle_escalation`` has already dropped the
        session, so nothing is carried in and the only resume left is the
        shared loop's cap-hit resume within this L0; under ``resume`` the
        session carried from the previous L0 is resumed.

        A steward resume is always a LIVE continuation, never a crash-recovery
        resume: ``prompt`` (built by ``_handle_escalation``) carries the new
        escalation's content, which the resumed session has not seen yet.
        This passes ``resume_delivers_prompt=True`` so the shared loop
        delivers that real prompt to the agent on resume, instead of its
        crash-recovery placeholder ('continue').

        Before every re-dispatch the shared loop awaits ``rebuild_prompt``
        below.  It re-reads *escalation* from the queue and declines (None)
        once that record is no longer pending, so a retry never re-runs
        finished work.  Otherwise it rebuilds the full initial prompt from
        the LIVE record and freshly-gathered pending escalations; a fresh
        retry sends it, a resumed one keeps its own continuation.  The
        handled copy's ``detail``/``summary`` are laid over the live record
        because pre-triage replaces exactly those two fields on a copy it
        never persists.
        """
        async def rebuild_prompt() -> str | None:
            live = self.escalation_queue.get(escalation.id)
            if live is None or live.status != 'pending':
                return None
            pending_dicts = [
                e.to_dict()
                for e in self.escalation_queue.get_by_task(
                    self.task_id, status='pending',
                )
            ]
            return await self.briefing.build_steward_initial_prompt(
                task=self.task,
                escalation=replace(
                    live, detail=escalation.detail, summary=escalation.summary,
                ).to_dict(),
                pending_escalations=pending_dicts,
                worktree=self.worktree,
                handled=self._briefing_digest(),
                earlier_attempts=self._earlier_attempts(escalation.id),
            )

        # Route resolution (task η): resolve model/effort/max_turns through the
        # single layered resolver + emit a routing_decision event. max_budget_usd
        # stays per_invocation_budget (a lifetime-capped cross-invocation budget
        # the resolver has no concept of — see this task's plan design_decisions)
        # and backend stays self.config.backends.steward (resolver-external).
        # Because the enforced cap (per_invocation_budget) differs in kind from
        # the resolver's advisory decision.budget_usd, pass applied_budget_usd so
        # the routing_decision event records the actually-applied cap + a
        # budget_usd_advisory flag — otherwise cost triage would read the
        # advisory resolved budget_usd as the enforced ceiling.
        system_prompt = STEWARD.system_prompt
        decision = await resolve_and_record_route(
            role_name='steward',
            system_prompt=system_prompt,
            role_defaults=RoleDefaults(
                STEWARD.default_model, 'high',
                STEWARD.default_budget, STEWARD.default_max_turns,
            ),
            config=self.config,
            task_id=self.task_id,
            task_metadata=self.task.get('metadata'),
            in_memory_task=self.task,
            event_store=self.event_store,
            cost_store=self.cost_store,
            applied_budget_usd=per_invocation_budget,
            phase=WorkflowState.ESCALATED,
        )
        kwargs: dict = dict(
            prompt=prompt,
            system_prompt=system_prompt,
            cwd=cwd,
            model=decision.model,
            max_turns=decision.max_turns,
            max_budget_usd=per_invocation_budget,
            timeout_seconds=self.config.timeouts.steward,
            allowed_tools=STEWARD.allowed_tools or None,
            mcp_config=mcp_config,
            effort=decision.effort,
        )
        if self._session_id is not None:
            kwargs['resume_session_id'] = self._session_id
            if self._session_reported_total_usd is not None:
                kwargs['resume_prior_total_cost_usd'] = self._session_reported_total_usd
        armed = kwargs.get('resume_session_id')

        # `backend` below reaches invoke_agent: invoke_with_cap_retry forwards
        # it into invoke_kwargs only when a custom invoke_fn is supplied, and
        # invoke_fn=_invoke_agent_counted below is exactly that case.
        result = await invoke_with_cap_retry(
            self.usage_gate,
            f'Steward for task {self.task_id}',
            # _invoke_agent_counted, not invoke_agent directly: the shim ticks
            # metrics.subprocess_attempts once per subprocess attempt so a
            # steward parked in this loop's cap-retry cooldowns stays visibly
            # ALIVE to the ESCALATED waiter's idle window (task 3170, fix D4).
            invoke_fn=self._invoke_agent_counted,
            config_dir=self._config_dir,
            backend=self.config.backends.steward,
            max_cap_retries=_MAX_CAP_RETRIES,
            rebuild_prompt=rebuild_prompt,
            resume_delivers_prompt=True,
            # NOTE: cost_store/run_id/task_id/project_id/role below are
            # consumed by invoke_with_cap_retry's OWN internal guarded
            # save_invocation call (cli_invoke.py, capped=unattributed_cap)
            # — unlike workflow._invoke/review_checkpoint.py, which don't
            # pass cost_store through and instead call save_invocation
            # externally afterward (capped=False). Do not add a second,
            # external save_invocation call here — that would double-count
            # this invocation's cost.
            cost_store=self.cost_store,
            run_id=self.event_store.run_id if self.event_store else '',
            task_id=self.task_id,
            project_id=self.config.fused_memory.project_id,
            role='steward',
            work_class=WorkClass(
                kind=WorkKind.ESSENTIAL, project_id=self.config.fused_memory.project_id,
                role='steward', task_id=self.task_id,
            ),
            **kwargs,
        )

        self._note_rejected_resume(armed, result)
        self._adopt_session(result)

        return result

    def _note_rejected_resume(self, armed: str | None, result) -> None:
        """Report that the CLI rejected the steward's own armed resume.

        No resume-outcome-sink call: a steward resume is a live continuation,
        never an adopted crash-recovery resume, so it must not feed the INV-4
        storm streak.
        """
        data = cli_resume_failed_data(
            armed_session_id=armed,
            role=STEWARD.name,
            fallbacks=result.resume_fallbacks,
            dropped_session_ids=result.resume_fallback_session_ids,
        )
        if data is None:
            return
        logger.warning(
            'Steward for task %s: the CLI rejected resume of session %s before '
            'any model turn — adopting fresh session %s',
            self.task_id, data['session_id'], result.session_id,
        )
        if self.event_store:
            self.event_store.emit(
                EventType.session_resume_failed, task_id=self.task_id, data=data,
            )

    def _adopt_session(self, result) -> None:
        """Resume *result*'s session next time, carrying its reported total as the prior."""
        if not result.session_id:
            return
        self._session_reported_total_usd = next_resume_prior(
            armed_session_id=self._session_id,
            armed_prior_usd=self._session_reported_total_usd,
            result_session_id=result.session_id,
            result_reported_total_usd=result.reported_total_cost_usd,
        )
        self._session_id = result.session_id

    def _drop_session(self) -> None:
        """Start the next invocation fresh: forget the session and its prior total together."""
        self._session_id = None
        self._session_reported_total_usd = None

    # ------------------------------------------------------------------
    # Pre-triage for large suggestion sets
    # ------------------------------------------------------------------

    async def _pre_triage_suggestions(
        self, escalation: Escalation,
    ) -> Escalation:
        """Run a lightweight triage agent on large suggestion sets.

        Returns the escalation with its detail field replaced by pre-triaged
        markdown.  If triage fails, returns the original escalation unchanged
        so the steward falls back to inline triage.  Also falls back (without
        invoking) when the remaining lifetime budget cannot cover the triage
        budget with headroom left for the main invocation.  The outcome of a
        triage that actually ran is cached per escalation id.
        """
        cached = self._pretriaged.get(escalation.id)
        if cached is not None:
            return cached

        from orchestrator.agents.triage import (
            TRIAGE,
            build_triage_prompt,
            extract_triage_verdict,
            format_pretriaged_detail,
        )
        from orchestrator.artifacts import TaskArtifacts
        from orchestrator.workflow import _inject_verdict_tools_mcp

        # Route resolution (task η): the inner triage invoke resolves
        # model/effort/budget/max_turns through the shared resolver + emits a
        # routing_decision event. backend stays self.config.backends.triage
        # (resolver-external).
        system_prompt = TRIAGE.system_prompt
        decision = await resolve_and_record_route(
            role_name='triage',
            system_prompt=system_prompt,
            role_defaults=RoleDefaults(
                TRIAGE.default_model,
                # Layer-4 effort base kept == EffortConfig.triage's default
                # ('medium') — the value config-layer-3 always supplies today.
                # AgentRole has no default_effort field, so effort is the one
                # RoleDefaults field not sourced from the TRIAGE role object;
                # matching the config default means a future EffortConfig field
                # removal degrades to the same effort rather than silently
                # jumping to a mismatched base.
                'medium',
                TRIAGE.default_budget, TRIAGE.default_max_turns,
            ),
            config=self.config,
            task_id=self.task_id,
            task_metadata=self.task.get('metadata'),
            in_memory_task=self.task,
            event_store=self.event_store,
            cost_store=self.cost_store,
            phase=WorkflowState.ESCALATED,
        )
        remaining = self._remaining_lifetime_budget()
        if remaining <= decision.budget_usd:
            # Strict, so a triage that stays within its cap leaves a positive
            # remainder for the main invocation's --max-budget-usd.
            logger.warning(
                'Steward for task %s: pre-triage skipped — remaining lifetime '
                'budget $%.2f does not cover triage budget $%.2f, falling '
                'back to inline triage',
                self.task_id, remaining, decision.budget_usd,
            )
            return escalation

        suggestions = json.loads(_strip_hash_prefix(escalation.detail))
        prompt = build_triage_prompt(suggestions, self.task)

        artifacts = TaskArtifacts.for_task(self.worktree, self.task_id)
        for root in (artifacts.lane_root, artifacts.task_root):
            if root.is_dir():
                continue
            # TaskWorkflow._setup normally creates both roots (via
            # artifacts.init()) for this exact dispatch before any steward is
            # ever constructed against it. If one is still missing here, the
            # verdict-tools server spawned below (same roots) would silently
            # no-op its write_verdict call, and read_verdict() further down
            # would return None indistinguishably from a genuine triage
            # failure — log distinctly and create it so a misconfigured root
            # is diagnosable instead of masquerading as an ordinary fallback.
            logger.warning(
                'Steward for task %s: pre-triage artifact root %s did not '
                'exist — creating it now. This should already have been '
                'created by workflow setup; a missing root here means '
                'pre-triage would otherwise silently and permanently '
                'degrade to inline triage.',
                self.task_id, root,
            )
            root.mkdir(parents=True, exist_ok=True)
        artifacts.clear_verdict('triage')  # I-FRESH: never consume a stale verdict

        # Base the injected config on the steward's own fused-memory wiring
        # (not a from-scratch skeleton) so the 'orchestrator' family TRIAGE
        # declares — and the get_tasks/search dedup step its system prompt
        # instructs the agent to run — is explicitly wired here, rather than
        # relying on the ambient .mcp.json merge that cli_invoke performs
        # from cwd (--mcp-config without --strict-mcp-config), which this
        # method does not control. Building from self.mcp.mcp_config_json()
        # makes the wiring match the role declaration directly. No
        # escalation_url: TRIAGE grants no escalation tools.
        mcp_config = _inject_verdict_tools_mcp(
            self.mcp.mcp_config_json(), self.worktree, TRIAGE,
            task_root=artifacts.task_root,
        )

        try:
            result = await invoke_with_cap_retry(
                self.usage_gate,
                f'Steward for task {self.task_id} [pre-triage]',
                # Counted for the same reason as _invoke_with_session's call
                # (task 3170, fix D4): pre-triage runs inside the ESCALATED
                # wait and can itself sit in cap-retry cooldowns.
                invoke_fn=self._invoke_agent_counted,
                prompt=prompt,
                system_prompt=system_prompt,
                cwd=self.worktree,
                model=decision.model,
                max_turns=decision.max_turns,
                max_budget_usd=decision.budget_usd,
                timeout_seconds=self.config.timeouts.triage,
                allowed_tools=TRIAGE.allowed_tools,
                mcp_config=mcp_config,
                effort=decision.effort,
                backend=self.config.backends.triage,
                # NOTE: same internal-save delegation as _invoke_with_session
                # above — cost_store here feeds invoke_with_cap_retry's own
                # guarded save_invocation (capped=unattributed_cap); do not
                # add a second, external save_invocation call for this
                # invocation (see the fuller note above).
                cost_store=self.cost_store,
                run_id=self.event_store.run_id if self.event_store else '',
                task_id=self.task_id,
                project_id=self.config.fused_memory.project_id,
                role='triage',
                work_class=WorkClass(
                    kind=WorkKind.ESSENTIAL, project_id=self.config.fused_memory.project_id,
                    role='triage', task_id=self.task_id,
                ),
            )
        except AllAccountsCappedException as e:
            # BD-1: the reason text is single-sourced from the SAME
            # classify_failure(e) table workflow.py/review_checkpoint.py/
            # dry_run_unblock.py all consult for an AllAccountsCappedException
            # — steward keeps its own distinct degraded control flow
            # (fall back to inline triage) unchanged.
            disp = classify_failure(e)
            logger.warning(
                'Steward for task %s: pre-triage skipped — %s '
                '(%d retries in %.1fs), falling back to inline triage',
                self.task_id, disp.reason_prefix.lower(), e.retries, e.elapsed_secs,
            )
            return escalation

        # Track cost against steward metrics (invoke_with_cap_retry handles usage_gate cleanup)
        self.metrics.invocations += 1
        self.metrics.total_cost_usd += result.cost_usd
        self.metrics.total_duration_ms += result.duration_ms

        envelope = artifacts.read_verdict('triage')
        triage_result = extract_triage_verdict(envelope)
        if triage_result is None:
            logger.warning(
                f'Steward for task {self.task_id}: pre-triage failed, '
                f'falling back to inline triage'
            )
            self._pretriaged[escalation.id] = escalation
            return escalation

        new_detail = format_pretriaged_detail(
            triage_result, suggestions, escalation_id=escalation.id,
        )

        # Return a modified copy — don't mutate the queue's version
        from escalation.models import Escalation as EscModel

        pretriaged = EscModel(
            **{
                **escalation.to_dict(),
                'detail': new_detail,
                'summary': (
                    f'{len(suggestions)} suggestions pre-triaged: '
                    f'{len(triage_result["accepted"])} accepted, '
                    f'{len(triage_result["skipped"])} skipped'
                ),
            },
        )
        self._pretriaged[escalation.id] = pretriaged
        return pretriaged

    # ------------------------------------------------------------------
    # Give-up without an L1 hand-off (task-2060 resume-plan branches)
    # ------------------------------------------------------------------

    def _log_capped_idle_once(self) -> None:
        """Announce the capped-only idle state, once per entry into it.

        Making this state EXPLICIT is the point (task 3170, fix B): the
        incident's tell was a million identical lines with no state change,
        and the fix's success signal is the opposite — silence.  Silence is
        indistinguishable from a wedged steward in journald, so the
        transition into "idle, holding capped escalations the workflow has
        not disposed of yet" is logged loudly exactly once.  ``_run_loop``
        clears the flag whenever it handles a live escalation, so a later
        relapse into this state is announced again rather than swallowed.
        """
        if not self._capped_escalations or self._capped_idle_logged:
            return
        self._capped_idle_logged = True
        logger.warning(
            f'Steward for task {self.task_id}: idle with '
            f'{len(self._capped_escalations)} capped escalation(s) awaiting '
            f'workflow disposition; not re-handling '
            f'({", ".join(sorted(self._capped_escalations))})'
        )

    def _mark_capped(self, escalation_id: str) -> None:
        """Record that this steward has permanently given up on *escalation_id*.

        Called from EVERY cap-fire early return in :meth:`_handle_escalation`
        — not just the two wip-gated branches — so the busy-loop shape is
        unreachable from any future early return added there (task 3170,
        fix B).

        ``_capped_escalations`` is PERSISTED (task 5352), reversing what this
        docstring used to claim.  "Terminal for THIS steward" meant a fresh
        steward for the same task was entitled to try again — and since the
        fleet redeploys every ~8-15h, a permanently unhandleable escalation
        was re-adopted and its ladder re-burnt on that cadence, indefinitely.
        The give-up is now terminal for the TASK, which is exactly what the
        state is keyed by: one file per task, so a redeployed steward for the
        same task reads it and a steward for any other task cannot.

        Three things bound that.  The key is (task, ESCALATION id), so a
        genuinely new record always finds a full budget and only the
        byte-identical one that already exhausted the ladder is remembered.
        The file is per-task, so the two sites that ENUMERATE this set —
        :meth:`_log_capped_idle_once` and :meth:`_watch_for_escalation`'s
        ``--exclude-id`` argv — see this task's ids and nothing else.  And the
        record expires after ``_STEWARD_GUARD_TTL``, so even that memory does
        not outlive its subject.
        """
        self._capped_escalations.add(escalation_id)

    def _dismiss_capped_l0(
        self, escalation: Escalation, reason: str,
    ) -> Escalation | None:
        """Dismiss *escalation* on a give-up that files no L1 (task 3170).

        The wip-gated cap branches deliberately skip
        :meth:`_auto_escalate_to_human` (task-2060: a resumable interruption
        must not be triaged as "steward failed").  They must still uphold the
        converged give-up contract that both workflow waiters depend on —
        **no pending L0 survives a steward give-up** — so this is the
        L1-free half of what ``_auto_escalate_to_human`` does: the same
        ``resolve(..., dismiss=True)`` call and the same three-dict counter
        cleanup, minus the level-1 submission.

        Going through ``EscalationQueue.resolve`` (never a direct file write)
        is load-bearing: it fires the queue's ``_resolve_callback``, which the
        harness wires to ``_escalation_events[task_id].set()`` — the ONLY
        signal that wakes ``TaskWorkflow._wait_for_resolution`` on the
        ``run()``-ESCALATED path.

        Returns what ``resolve()`` returned: the record AS STORED after the
        call, or ``None`` when the id is unknown.  The dismissal is therefore
        OBSERVED, not fire-and-forget (task 4495) — ``resolve()``'s status
        check is an atomic check-and-set inside ``escalation_id_lock``, so a
        ``resolve_issue`` already in flight from the killed agent session can
        win it and leave the returned record carrying the AGENT's close
        (``'resolved'``, or ``'dismissed'`` for an ``abandon``) rather than this
        steward's.  :meth:`_give_up_with_wip` is the sole caller and owns that
        branch (see :func:`_dismissal_was_overtaken`), including the give-up
        WARNING, which used to live here and moved out because it is FALSE on
        the lost-race path.
        """
        stored = self.escalation_queue.resolve(
            escalation.id,
            f'Auto-dismissed: steward interrupted ({reason}) with WIP present '
            f'— resuming plan, not escalating',
            dismiss=True,
            resolved_by='auto-dismissed',
        )

        # Same cleanup as _auto_escalate_to_human: cap-fire paths skip the
        # success-path cleanup, so the dicts would otherwise retain stale
        # entries for this escalation id.  Unconditional — the counters are
        # this steward's own bookkeeping and the give-up is terminal for it
        # regardless of which side won the race above.
        self._retry_counts.pop(escalation.id, None)
        self._timeout_counts.pop(escalation.id, None)
        self._empty_output_counts.pop(escalation.id, None)

        return stored

    def _remaining_lifetime_budget(self) -> float:
        return self.config.steward_lifetime_budget - self.metrics.total_cost_usd

    def _give_up_if_lifetime_budget_spent(self, escalation: Escalation) -> bool:
        """Re-escalate *escalation* to L1 once the lifetime budget is spent.

        Returns whether it gave up; the caller must then return at once.
        """
        if self._remaining_lifetime_budget() > 0:
            return False
        self._auto_escalate_to_human(
            escalation, 'Steward lifetime budget exhausted '
            f'(${self.metrics.total_cost_usd:.2f} / '
            f'${self.config.steward_lifetime_budget:.2f})',
            outcome=StewardBudgetExhausted(),
        )
        self._mark_capped(escalation.id)
        return True

    def _give_up_with_wip(
        self, escalation: Escalation, outcome: StewardInterrupted,
    ) -> None:
        """The wip-gated give-up, converged: dismiss, OBSERVE, then publish.

        THE single body behind both wip-gated cap branches in
        :meth:`_handle_escalation` (the attempt cap and the timeout-kill cap),
        whose comments have long warned that neither may drift from the other.
        They previously shared only a two-line call sequence, which is exactly
        how far apart two copies can drift before anything notices.  *reason*
        is read off ``outcome.reason`` rather than passed separately so the
        dismissal text and the published outcome cannot disagree about WHY the
        steward gave up.

        Dismiss-THEN-publish is preserved verbatim: the dismissal wakes the
        ``run()``-ESCALATED waiter via the resolve callback, the publish hands
        the typed outcome to the ``_mark_blocked`` waiter.

        THE RACE (task 4495, esc-3902-1).  A ``resolve_issue`` already in
        flight from the killed agent session can land between the steward's
        early return and this call — the wip probe alone is a ``git rev-list``
        subprocess, so the window is tens to hundreds of ms wide.
        ``EscalationQueue.resolve`` is already a correct atomic check-and-set,
        so exactly one side wins and the dismissal is correctly a no-op when it
        loses; what was wrong was that nothing LOOKED.  A lost race therefore
        published ``StewardInterrupted`` — telling the workflow to resume the
        plan because the steward was cut short — for a record an agent session
        had in fact just closed, and logged that it had dismissed an L0 it had
        not.

        Prevention cannot close this: the steward cannot observe a tool call
        that has left the agent process but has not yet reached the escalation
        server.  Reporting truthfully can, and does.

        WHICH side won is read off the RETURNED RECORD by
        :func:`_dismissal_was_overtaken` — any terminal record not attributed to
        an automated sweep is one this steward did not close, covering the
        winner's ``'resolved'`` and ``'dismissed'`` outcomes alike (an
        ``abandon``/``close_only`` ``resolve_issue`` wins the same check-and-set
        and would otherwise be misreported as a steward interruption, telling
        the workflow to resume a plan an agent deliberately abandoned).

        Reading the record rather than ``resolve()``'s ``ResolveOutcome``
        out-param is load-bearing for the existing suite: ``test_steward.py``
        drives a ``MagicMock`` queue whose ``resolve()`` returns a bare
        ``MagicMock``, which the predicate's status membership test rejects, so
        every one of those tests keeps today's behaviour unchanged.
        ``test_steward_dismiss_race.py`` pins that as a behaviour of this
        steward, not of ``unittest.mock``.

        ``StewardMetrics`` is deliberately untouched on the race-lost path:
        this steward did not resolve the escalation — it lost to the agent
        session it had already given up on — so counting it as a handled
        escalation would overstate what the steward did.
        """
        stored = self._dismiss_capped_l0(escalation, outcome.reason)

        if stored is not None and _dismissal_was_overtaken(stored):
            logger.warning(
                f'Steward for task {self.task_id}: gave up on {escalation.id} '
                f'({outcome.reason}) with WIP present, but an in-flight resolve '
                f'had ALREADY closed the record (status={stored.status!r}, '
                f'resolved_by={stored.resolved_by!r}) — the dismissal was an '
                f'atomic no-op; publishing that resolution instead of a '
                f'resume-plan interruption'
            )
            self._publish_outcome(
                escalation,
                StewardResolved(
                    resolution_text=stored.resolution or escalation.summary,
                ),
            )
            return

        logger.warning(
            f'Steward for task {self.task_id}: gave up on {escalation.id} '
            f'({outcome.reason}) with WIP present — dismissed the L0 and '
            f'published a resume-plan interruption (no L1 filed)'
        )
        self._publish_outcome(escalation, outcome)

    # ------------------------------------------------------------------
    # Auto-escalation to level-1 (human)
    # ------------------------------------------------------------------

    def _auto_escalate_to_human(
        self, escalation: Escalation, reason: str,
        outcome: StewardOutcome | None = None,
    ) -> None:
        """Re-escalate to level-1 and dismiss the original level-0.

        Publishes *outcome* on the outcome channel (see :meth:`_publish_outcome`)
        once the L1 has been submitted — the single choke point for every
        give-up path that routes through here. Callers with a more specific
        outcome (``StewardBudgetExhausted``, a wip-gated ``StewardInterrupted``)
        pass it explicitly; every other caller (empty-output cap,
        worktree-missing preflight, the generic run-loop give-up paths) omits
        it and gets the default ``StewardReescalatedL1(esc_id=reesc.id)``.
        """
        from escalation.models import Escalation as EscModel

        reesc = EscModel(
            id=self.escalation_queue.make_id(self.task_id),
            task_id=self.task_id,
            agent_role=STEWARD.name,
            severity=escalation.severity,
            category=escalation.category,
            summary=f'Steward re-escalation: {reason}',
            detail=(
                f'Original escalation: {escalation.summary}\n\n'
                f'{escalation.detail}\n\n'
                f'Steward reason for re-escalation: {reason}'
            ),
            suggested_action='manual_intervention',
            worktree=str(self.worktree),
            level=1,
        )
        self.escalation_queue.submit(reesc)

        self.escalation_queue.resolve(
            escalation.id,
            f'Auto-dismissed: re-escalated to level 1 — {reason}',
            dismiss=True,
            resolved_by='steward',
        )

        # Clean up per-escalation counters so the dicts do not accumulate
        # stale entries when cap-fire paths skip the success-path cleanup.
        self._retry_counts.pop(escalation.id, None)
        self._timeout_counts.pop(escalation.id, None)
        self._empty_output_counts.pop(escalation.id, None)

        self.metrics.escalations_reescalated += 1
        logger.warning(
            f'Steward for task {self.task_id}: re-escalated {escalation.id} '
            f'to level 1: {reason}'
        )
        self._publish_outcome(
            escalation,
            outcome if outcome is not None else StewardReescalatedL1(esc_id=reesc.id),
        )

    # ------------------------------------------------------------------
    # Metadata patching
    # ------------------------------------------------------------------

    def _patch_resolution_metadata(self, escalation_id: str, result) -> None:
        """Post-fill resolved_by and resolution_turns if the agent resolved the escalation
        WITHOUT attributing themselves.

        Delegates to the archive-aware queue.patch_resolution_metadata so the file is
        updated in place (root or archive) and never resurrected to the queue root.
        Preserves an existing resolved_by — only steward-fills when attribution is missing.
        """
        updated = self.escalation_queue.get(escalation_id)
        if (
            updated
            and updated.status in ('resolved', 'dismissed')
            and not updated.resolved_by
        ):
            try:
                self.escalation_queue.patch_resolution_metadata(
                    escalation_id,
                    resolved_by='steward',
                    resolution_turns=result.turns,
                )
            except Exception as e:
                logger.warning(
                    f'Failed to patch steward metadata on {escalation_id}: {e}'
                )


def _dismissal_was_overtaken(stored: Escalation) -> bool:
    """Did something OTHER than an automated dismissal close *stored* first?

    The question :meth:`TaskSteward._give_up_with_wip` has to answer about the
    record ``EscalationQueue.resolve`` handed back: did MY dismissal apply, or
    did an in-flight ``resolve_issue`` from the killed agent session win the
    atomic check-and-set?  The steward always dismisses with
    ``resolved_by='auto-dismissed'``, so a terminal record attributed to
    anything outside the ``'reaper-sweep'`` tier is one this steward did not
    close — whichever terminal state the winner produced.

    BOTH terminal states count.  A winning ``resolve_issue`` lands
    ``'resolved'`` for ``resume``/``restart`` but ``'dismissed'`` for the
    dismissing actions (``abandon`` / ``close_only``, ``server._DISMISS_ACTIONS``),
    and the steward's own call was an atomic no-op either way — reading only
    ``'resolved'`` would report a deliberate agent abandon as a steward
    interruption and tell the workflow to resume the plan for it, the same
    class of misreport task 4495 exists to fix, one door over.

    ANOTHER automated sweep winning (``harness-orphan-reaper`` et al.) is
    deliberately NOT a lost race: it closed the record the same way this
    steward was about to, carrying no agent finding to publish.

    The rule lives in ``escalation/classify.py::closed_by_non_sweep_resolver``,
    which keeps the sweep-tier membership single-sited (INV-5) and is
    MagicMock-safe for the ``test_steward.py`` cases whose mock queue returns
    a bare ``MagicMock`` from ``resolve()``.
    """
    return closed_by_non_sweep_resolver(stored)


def _strip_hash_prefix(detail: str) -> str:
    """Strip the ``#hash:<hex>#`` content-fingerprint prefix if present."""
    if detail.startswith('#hash:') and '#' in detail[6:]:
        return detail[detail.index('#', 6) + 1:]
    return detail


def _is_timeout_kill(result) -> bool:
    """Return True when *result* represents a process killed by a wall-clock timeout.

    Primary signal: the structured ``timed_out`` field on ``AgentResult`` (set by
    both subprocess helpers at the exact moment a wall-clock timeout fires).

    Note: a successful-but-timed-out result (SIGTERM grace path producing valid
    JSON + returncode 0) is intentionally NOT classified as a timeout kill —
    success short-circuits before the structured check.

    Belt-and-braces fallback: stderr marker+token check for duck-typed result
    stand-ins (e.g. hand-constructed in tests or returned by older fused-memory
    reconciliation call sites) where ``getattr(result, 'timed_out', False)``
    returns False.  The fallback requires BOTH a marker phrase AND the literal
    token 'timeout' (AND-discipline ensures a substring like 'previously Process
    killed after foo' is not incorrectly matched).

    Fallback stderr examples::

        'Process killed after 900.0s timeout (SIGTERM+SIGKILL)'
        'Process terminated after 900.0s timeout (SIGTERM); stream closed'
        'Process killed after 900.0s timeout'
    """
    if result.success:
        return False
    if getattr(result, 'timed_out', False):
        return True
    stderr = result.stderr or ''
    has_marker = (
        'Process killed after' in stderr
        or 'Process terminated after' in stderr
    )
    return has_marker and 'timeout' in stderr


# Subtypes sharing the instant-empty-stdout shape, and therefore the "no real
# work was done, so don't consume retry budget" treatment.
# error_cli_input_rejected (task 3143 / esc-3118-1) joins the generic subtype
# rather than being handled separately: the agent was never asked anything at
# all, which is a strictly STRONGER claim to the carve-out than the generic
# case has.
_EMPTY_OUTPUT_SUBTYPES = frozenset({'error_empty_output', 'error_cli_input_rejected'})


def _is_empty_output(result) -> bool:
    """Return True when *result* represents an instant-empty-stdout subprocess failure.

    Set by ``_parse_claude_output`` (shared/cli_invoke.py) when the Claude CLI
    exits without producing any JSON on stdout — the dominant cause is a
    ``--resume <session_id>`` lookup miss (cwd changed, session expired), but
    bad CLI args / instant auth rejection produce the same shape. The result
    has ``cost_usd=0, duration_ms=0, turns=0, success=False``: no real work
    was done, so this attempt should NOT consume retry budget (mirrors the
    ``_is_timeout_kill`` carve-out).

    ``error_cli_input_rejected`` (task 3143) is accepted on the same terms: the
    CLI rejected the invocation on argument validation BEFORE any model turn —
    zero cost, no work done, and the agent was never even asked the question —
    so it must not consume retry budget either.  Note ``invoke_with_cap_retry``
    has already spent its own one-shot fresh retry by the time a rejection
    reaches here, so the steward's bounded counter
    (``steward_max_empty_outputs_per_escalation``) is the outer bound, not the
    only one.

    Note: a SIGTERM/SIGKILL-killed productive run (e.g. reify-4415: 43 assistant
    turns over 1198s) can ALSO produce subtype='error_empty_output' because the
    CLI emits its JSON only at exit.  ``is_timed_out_with_progress`` (keyed on
    transcript_turns) distinguishes that case — those runs DID do real work and
    must NOT be treated as instant empty-output failures.  The carve-out applies
    to every subtype in ``_EMPTY_OUTPUT_SUBTYPES``, not just the generic one.
    """
    if result.timed_out and result.transcript_turns is None and result.subtype in _EMPTY_OUTPUT_SUBTYPES:
        logger.debug(
            '_is_empty_output: timed_out=True but transcript_turns=None '
            '(transcript could not be located for session %r) — '
            'conservative empty-output classification may misidentify a productive run',
            getattr(result, 'session_id', ''),
        )
    return result.subtype in _EMPTY_OUTPUT_SUBTYPES and not is_timed_out_with_progress(result)
