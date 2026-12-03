"""Usage cap detection, pause gate, and auto-resume for OAuth-based Claude agents.

Supports multiple Claude Max accounts for failover: when one account hits its
usage cap, the gate returns the next available account's token. Only blocks
when *all* accounts are capped.

Cap detection is reactive (stderr pattern matching). Resume is timer-based:
when an account is capped, we sleep until the parsed ``resets_at`` time, then
uncap. If the uncap is premature, the retry loop in ``invoke_with_cap_retry``
re-detects the cap on the next invocation.

Works with 1 or N accounts — there is no separate "single-account" path.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

from shared.account_reserve import (
    ActiveReserve,
    InvalidReserve,
    Reserve,
    ReserveConfig,
    ReserveEvent,
    ReserveRefusal,
    ReserveState,
    ReserveWaitEnd,
    WorkClass,
    WorkClassSource,
    config_event_details,
    first_choice,
    refusal,
    refuses_account,
    resolve_work_class,
    schedule_drift,
    served_details,
    wait_end_for_lease,
    wait_end_without_lease,
    wait_ended_details,
    wait_started_details,
)
from shared.cli_invoke import (
    BUDGET_EXHAUSTED_SUBTYPE,
    AgentResult,
    claude_binary_spec,
    parse_claude_cli_output,
)
from shared.config_dir import (
    CONFIG_DIR_PREFIX,
    TaskConfigDir,
    sweep_stale_pid_dirs,
    sweep_stale_pid_dirs_once,
)
from shared.config_models import UsageCapConfig
from shared.invocation_outcome import (
    OK,
    AuthFailed,
    CapHit,
    InvocationOutcome,
    NearCap,
    auth_failure_reason,
    classify_invocation,
)

# Aliased on import by convention, not necessity: shared.invocation_outcome is
# the sole owner of the bare _parse_resets_at name, so every other module
# imports it under an explicit alias and a reader can tell at the call site
# exactly which parser is running. Enforced by
# tests/repo_guards/test_auth_failed_parser_ownership.py::TestSingleResetsParserOwnership, which
# fails any production call to the bare name outside the owning module — the
# guard that keeps a fabricating fork from being re-introduced here.
from shared.invocation_outcome import _parse_resets_at as _parse_resets_at_strict
from shared.proc_group import terminate_process_group
from shared.secret_env import agent_subprocess_env

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from shared.cost_store import CostStore

logger = logging.getLogger(__name__)

__all__ = [
    'UsageGate',
    'InvokeSlot',
    'AccountState',
    'AccountPhase',
    'SessionBudgetExhausted',
    'IllegalTransitionError',
    'ProbeSpawnError',
]
# NOTE: AccountLease is intentionally NOT listed here even though it is part
# of this module's public surface (consumed by callers of
# before_invoke()/InvokeSlot.lease). shared/tests/test_public_api.py pins
# this module's __all__ to an exact set (and shared.__all__ to the union of
# every submodule's __all__); AccountLease is out of that pinned set's scope.
# __all__ only governs `from shared.usage_gate import *`; explicit
# `from shared.usage_gate import AccountLease` works regardless of __all__
# membership.

# The cap/near-cap/backend-pattern string tables that used to live here have
# moved to shared.invocation_outcome (task W4-beta single-source collapse);
# this module now consumes them indirectly via classify_invocation.
CREDENTIALS_PATH = Path.home() / '.claude' / '.credentials.json'

_EMPTY_POOL_FIX_HINT = (
    '— export the oauth_token_env vars named in usage_cap.accounts_file, or '
    '(interactive tooling only) set usage_cap.fallback_to_default_credential: true'
)

# Robustness bound for the scoped no-freeze wait (task 2857 amendment). The
# per-scope waiter Event is set() ONLY by the scope-uncap sweep
# (_refresh_scope_capped), so it never wakes on an ACCOUNT-level transition —
# most notably a PROBE_IN_FLIGHT account finishing its probe and going
# AVAILABLE with fresh scope headroom. Because is_paused ignores
# probe_in_flight, a scoped caller can reach that wait while the only
# otherwise-selectable account is mid-probe; without a bound it would sleep
# toward the full scope deadline (or max_probe_interval_secs, ~1800s) long
# after the probe opened headroom. When such a probe is outstanding, the
# scoped wait re-polls at most this many seconds so selection is re-checked
# promptly (self-correcting). Deliberately a small internal responsiveness
# constant, not an operator knob.
_SCOPE_WAIT_REPOLL_CEIL_SECS = 5.0

# How often a FULLY-CAPPED park re-announces itself (task 4945). The park
# below used to log once at INFO and then block on a bare `_open.wait()`
# with no further output for as long as the freeze lasted, which made a
# frozen pool indistinguishable from a hung run. It is also the longest single
# wait of an unbounded park; a caller's `max_wait_secs` can only shorten it.
# 600s matches `cli_invoke._CAP_WAIT_LOG_INTERVAL_SECS`, whose
# `cap_wait` heartbeat this one deliberately mirrors: a park is measured
# in hours, so ~10 min is frequent enough to prove liveness and rare
# enough not to bury the signal. Deliberately an internal observability
# constant, not an operator knob.
_ALL_CAPPED_PARK_LOG_INTERVAL_SECS = 600.0

# How often a caller in the scoped park re-announces itself (task 7243), at
# the fleet park's interval. It is also the longest single wait of the scoped
# park; a caller's `max_wait_secs` and `_SCOPE_WAIT_REPOLL_CEIL_SECS` can only
# shorten it. Deliberately an internal constant, not an operator knob.
_SCOPE_PARK_LOG_INTERVAL_SECS = _ALL_CAPPED_PARK_LOG_INTERVAL_SECS

# The allowance reserve's wait (plans/allowance-reserve-by-account-prd.md
# §6.3): a refused caller re-selects at least this often with no account
# event, which is what bounds a promoted caller and a reserve that capped
# under its waiters. Its heartbeat is per waiter, at the park's interval.
_RESERVE_WAIT_REPOLL_SECS = 300.0
_RESERVE_WAIT_LOG_INTERVAL_SECS = 600.0

# Consecutive spawn failures on ONE account before the gate latches
# `probe_infra_fault` (task 4512). Greater than 1 so a single transient spawn
# error cannot flap the latch; small so a real host fault — a missing binary, a
# broken self-update symlink, an unresolvable PATH — is named within a few
# probe cycles instead of hours. Counted CONSECUTIVELY rather than over a
# window (cf. shared/storm_counter.py): a spawn error immediately followed by a
# probe that RAN is genuinely transient and must clear, whereas a windowed
# counter would still latch on three errors interleaved with successes. A run
# ends either way it can end — a probe that RAN, or the account leaving the
# probing phases (see _reset_probe_spawn_failures) — so the count reaching the
# threshold really does mean that many failures back to back.
# Deliberately an internal constant, not an operator knob — it tunes how
# quickly a fault is NAMED, not whether the fault is tolerated.
_SPAWN_FAULT_THRESHOLD = 3

# Probe config-dir naming (task 3086). _PROBE_TASK_ID_PREFIX is the task_id
# stem handed to TaskConfigDir; _PROBE_DIR_PREFIX is the resulting on-disk
# prefix the sweep keys off. Both construction sites below build from the
# same constant, so the swept prefix and the created names are provably the
# same string.
_PROBE_TASK_ID_PREFIX = 'usage-gate-probe-'
_PROBE_DIR_PREFIX = CONFIG_DIR_PREFIX + _PROBE_TASK_ID_PREFIX

def _sweep_stale_probe_dirs_once() -> int:
    """Reclaim dead-PID probe config dirs left by earlier processes.

    Runs at most once per process. Returns the number of dirs removed (0 when
    already swept this process, or on failure).

    UsageGate.shutdown() already removes this process's own probe dirs on a
    clean exit, so teardown was never the missing piece. What leaks is (a)
    hard kills — the fleet SIGKILLs and restarts every unit roughly 8-hourly
    and no teardown hook survives that — and (b) constructors that never call
    shutdown() at all (orchestrator/evals/runner.py,
    fused_memory/reconciliation/harness.py). Only reclaiming other processes'
    dead-PID leftovers bounds the population, at
    (live processes x accounts).

    The once-per-process bookkeeping, the set-before-call ordering and the
    never-raise contract all live in
    ``config_dir.sweep_stale_pid_dirs_once``, whose docstring carries the
    rationale for each; this wrapper supplies only what is genuinely local —
    the prefix and this module's logging voice. Never raises, for ANY
    exception class: tmp hygiene must not be able to fail gate construction,
    and therefore orchestrator startup.
    """
    return sweep_stale_pid_dirs_once(
        _PROBE_DIR_PREFIX,
        # Passed EXPLICITLY, resolved from this module's globals at call time,
        # and deliberately not defaulted inside the helper: this name is the
        # interception point every patch site in test_usage_gate.py relies on
        # (pinned by test_the_module_level_sweep_name_is_still_the_interception_point).
        sweep=sweep_stale_pid_dirs,
        # Silent on the zero case so the steady state stays quiet; loud when
        # there is something to say, so an operator can see the /tmp population
        # draining rather than rebuilding.
        on_reclaimed=lambda reclaimed: logger.info(
            'UsageGate: reclaimed %d stale probe config dir(s) under %s '
            '(dead-PID sweep, task 3086)', reclaimed, _PROBE_DIR_PREFIX,
        ),
        # exc_info=True works here: the callback runs inside the helper's own
        # `except` block, so sys.exc_info() is live (verified, not assumed).
        on_failure=lambda _exc: logger.warning(
            'UsageGate: stale probe-dir sweep of %s failed — continuing without it '
            '(the next process start retries)', _PROBE_DIR_PREFIX, exc_info=True,
        ),
    )


def _classify_probe_result(result: AgentResult) -> InvocationOutcome:
    """Classify the probe's parsed CLI result under the DD-2 probe regime.

    ``success`` is withheld so ``classify_invocation``'s OK short-circuit
    cannot skip the cap tier: the probe runs only while an account is already
    blocked, and any cap prefix in its output means the account is still
    capped, even beside a served result. ``strict_confirm=False`` for the same
    reason: a bare prefix with no confirm keyword still counts, deliberately
    asymmetric with ``detect_cap_hit``. Served-ness is decided afterwards by
    ``_probe_hit_local_budget_cap`` and ``_probe_succeeded``. Pinned by
    ``shared/tests/test_probe_loop.py::TestRunProbe::test_probe_prefix_only_without_confirm_keyword_still_returns_false``.
    """
    return classify_invocation(replace(result, success=False), strict_confirm=False, backend='claude')


def _probe_hit_local_budget_cap(result: AgentResult) -> bool:
    """Return True iff the probe's CLI result reports that the local
    ``--max-budget-usd`` cap was hit, with no API error status.

    This indicates the Anthropic API accepted the request and consumed real
    tokens — the account is NOT capped. Distinct from account-level cap hits
    (which surface as text prefixes in stderr, not JSON subtypes).
    """
    return result.subtype == BUDGET_EXHAUSTED_SUBTYPE and result.api_error_status is None


def _probe_succeeded(returncode: int, result: AgentResult) -> bool:
    """Return True iff the probe's CLI result is POSITIVE evidence that the
    API served the request: exit 0, subtype ``success``, no ``is_error`` and
    no ``api_error_status``.

    Under subtype ``success``, ``success and not schema_salvaged`` is exactly
    ``not is_error``. The absence of recognised failure text is never enough —
    an org-disabled account answers with a ``success``-subtype result carrying
    ``is_error`` and a 403 (task 5944).
    """
    return (
        returncode == 0
        and result.subtype == 'success'
        and result.success
        and not result.schema_salvaged
        and result.api_error_status is None
    )


def _probe_result_snippet(result: AgentResult) -> str:
    """One line of the probe's result text, cut to 120 characters."""
    return ' '.join(result.output.split())[:120]


class AccountPhase(StrEnum):
    """Explicit lifecycle phase for one account (PRD §7.3, task W4-γ).

    Exactly one phase is active per account at any time — this is the single
    source of truth that replaces the old, independently-mutable
    ``capped``/``probing``/``probe_in_flight``/``auth_failed`` booleans on
    :class:`AccountState` (which could — and did — drift out of sync, e.g.
    ``capped`` and ``auth_failed`` both True simultaneously).
    """

    AVAILABLE = 'available'
    PROBING = 'probing'
    PROBE_IN_FLIGHT = 'probe_in_flight'
    CAPPED = 'capped'
    AUTH_FAILED = 'auth_failed'


class IllegalTransitionError(Exception):
    """Raised by :meth:`UsageGate._transition` on a phase edge not present in
    ``_LEGAL_TRANSITIONS``. Account state is left unchanged."""


class ProbeSpawnError(Exception):
    """The cap-resume probe could not be SPAWNED at all (task 4512).

    An INFRASTRUCTURE fault — a missing or non-executable ``claude`` binary, a
    broken self-update symlink, an unresolvable PATH — never a usage cap. The
    distinction matters because the two are indistinguishable downstream once
    collapsed: :meth:`UsageGate._run_probe` used to swallow the spawn's
    ``FileNotFoundError`` and return the same ``False`` it returns for "the
    probe ran and the account is still capped", so
    :meth:`UsageGate._account_resume_probe_loop` took the cap path, invented a
    reset time an hour out, and reported a synthetic countdown forever. A
    permanent host fault presented as a self-inflicted usage cap.

    INVARIANT: raised ONLY when the spawn itself failed. A non-zero exit, a
    probe timeout, a mid-read ``BrokenPipeError``, or a successfully parsed cap
    message all mean the probe RAN, and all keep their existing ``bool``
    verdict. Callers rely on that: a raised ProbeSpawnError is proof that
    nothing was learned about the account's capacity.

    Deliberately derives from ``Exception``, NOT from ``OSError``, even though
    it always wraps one. An ``except OSError`` arm anywhere downstream would
    otherwise reabsorb it and restore exactly the swallow it exists to remove.

    Attributes:
        binary: The command that could not be spawned (``cmd[0]``).
        cause: The originating ``OSError`` from ``create_subprocess_exec``.
    """

    def __init__(self, binary: str, cause: OSError) -> None:
        super().__init__(f'probe binary {binary!r} could not be spawned: {cause}')
        self.binary = binary
        self.cause = cause


# Legal phase edges (PRD §7.3, task W4-γ). Any edge not listed here raises
# IllegalTransitionError from _transition unless called with force=True (the
# escape hatch reserved for _on_sighup_async's operator-driven hard reset).
_LEGAL_TRANSITIONS: dict[AccountPhase, frozenset[AccountPhase]] = {
    AccountPhase.AVAILABLE: frozenset({AccountPhase.CAPPED, AccountPhase.AUTH_FAILED}),
    AccountPhase.PROBING: frozenset(
        {
            AccountPhase.AVAILABLE,
            AccountPhase.PROBE_IN_FLIGHT,
            AccountPhase.CAPPED,
            AccountPhase.AUTH_FAILED,
        }
    ),
    AccountPhase.PROBE_IN_FLIGHT: frozenset(
        {
            AccountPhase.AVAILABLE,
            AccountPhase.CAPPED,
            AccountPhase.AUTH_FAILED,
        }
    ),
    AccountPhase.CAPPED: frozenset({AccountPhase.PROBING}),
    AccountPhase.AUTH_FAILED: frozenset({AccountPhase.AVAILABLE, AccountPhase.CAPPED}),
}


def scope_for(model: str, config: UsageCapConfig) -> str | None:
    """Derive the cap scope a model belongs to.

    Returns the model string itself when ``model`` is a scoped-cap model (it
    gets its own per-account cap scope), else an explicit ``None`` — the general
    scope, i.e. today's exact paths. With ``config.scoped_cap_models`` empty (the
    kill switch) this always returns ``None``, so every model — including a
    formerly-scoped one — falls back to the general scope (boundary B6).
    """
    if model in config.scoped_cap_models:
        return model
    return None


@dataclass
class ScopeCap:
    """Per-(account, model) cap overlay — a flag+timer snapshot, NOT a phase machine.

    A lightweight mirror of the account-level cap flags/timers scoped to a single
    model (see :func:`scope_for`), lazily populated by later tasks when a scoped
    cap is actually observed. The account-level :class:`AccountPhase` machine is
    untouched — this is a pure overlay (PRD decision 1).
    """

    capped: bool = False
    resets_at: datetime | None = None
    near_cap: bool = False
    capped_at: datetime | None = None


@dataclass
class AccountState:
    """Per-account cap tracking."""

    name: str
    token: str | None  # None = default account (no override)
    phase: AccountPhase = AccountPhase.AVAILABLE
    resets_at: datetime | None = None
    pause_started_at: datetime | None = None
    resume_task: asyncio.Task | None = field(default=None, repr=False)
    probe_count: int = 0
    near_cap: bool = False
    auth_failed_at: datetime | None = None
    auth_reprobe_task: asyncio.Task | None = field(default=None, repr=False)
    # Serialises `UsageGate._reprobe_account` per account (task 5946): SIGHUP
    # probes an AUTH_FAILED account while its re-probe loop may be mid-probe,
    # and two overlapping spawn faults would count one host fault twice.
    reprobe_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    # CONSECUTIVE probe-spawn failures (task 4512), reset to 0 by any probe
    # that actually RAN — whatever its verdict — and by this account leaving
    # the CAPPED/AUTH_FAILED set, after which it spawns no probes at all and
    # so can never produce that proof itself. Deliberately NOT part of the
    # AccountPhase machine: a spawn fault says nothing about this account's
    # capacity, so it must not move the account off CAPPED/AUTH_FAILED, and
    # inventing a phase for it would need edges into and out of every existing
    # one. It is host state that happens to be observed per account.
    probe_spawn_failures: int = 0
    # Monotonic counter bumped once per successful `_transition` edge (task
    # W4-δ, PRD §7.4). Lets a capturer of an `AccountLease` (see below)
    # detect whether the account has re-transitioned since the lease was
    # taken — see `UsageGate.lease_is_current`.
    generation: int = 0
    # Releases a PROBE_IN_FLIGHT claim whose holder has reported no verdict
    # within UsageCapConfig.probe_slot_hold_secs (task 9327). Armed by
    # `UsageGate._transition` on entering PROBE_IN_FLIGHT, cancelled on
    # leaving it and by `UsageGate.shutdown`.
    probe_hold_timer: asyncio.TimerHandle | None = field(
        default=None, repr=False, compare=False,
    )

    # Per-(account, model) cap overlay (task 2855 / PRD scope substrate).
    # Lazily populated by later tasks when a scoped cap is observed; keys are a
    # subset of UsageCapConfig.scoped_cap_models. Empty by default, so today's
    # general (unscoped) paths stay byte-identical.
    scope_caps: dict[str, ScopeCap] = field(default_factory=dict)

    # --- Legacy-compat boolean shim -----------------------------------
    #
    # capped/probing/probe_in_flight/auth_failed used to be four independent
    # dataclass fields, mutated directly across ~10 sites in this module and
    # read/written by sibling test files outside this task's edit scope
    # (test_concurrency.py, test_usage_gate_exhaustive.py, test_auth_failed.py,
    # test_probe_loop.py, test_failover_integration.py, and
    # orchestrator/tests/test_usage_gate.py via its re-export shim).
    #
    # Production code (UsageGate._transition) now writes `phase` exclusively.
    # These properties keep the old boolean attribute-access surface working
    # for those out-of-scope callers: getter compares to the matching phase;
    # setter(True) enters that phase, setter(False) reverts to AVAILABLE only
    # if the flag being cleared is the account's *current* phase (clearing a
    # non-current flag is a no-op, matching legacy behavior where the other
    # flags were already False).
    @property
    def capped(self) -> bool:
        return self.phase == AccountPhase.CAPPED

    @capped.setter
    def capped(self, value: bool) -> None:
        if value:
            self.phase = AccountPhase.CAPPED
        elif self.phase == AccountPhase.CAPPED:
            self.phase = AccountPhase.AVAILABLE

    @property
    def probing(self) -> bool:
        return self.phase == AccountPhase.PROBING

    @probing.setter
    def probing(self, value: bool) -> None:
        if value:
            self.phase = AccountPhase.PROBING
        elif self.phase == AccountPhase.PROBING:
            self.phase = AccountPhase.AVAILABLE

    @property
    def probe_in_flight(self) -> bool:
        return self.phase == AccountPhase.PROBE_IN_FLIGHT

    @probe_in_flight.setter
    def probe_in_flight(self, value: bool) -> None:
        if value:
            self.phase = AccountPhase.PROBE_IN_FLIGHT
        elif self.phase == AccountPhase.PROBE_IN_FLIGHT:
            self.phase = AccountPhase.AVAILABLE

    @property
    def auth_failed(self) -> bool:
        return self.phase == AccountPhase.AUTH_FAILED

    @auth_failed.setter
    def auth_failed(self, value: bool) -> None:
        if value:
            self.phase = AccountPhase.AUTH_FAILED
        elif self.phase == AccountPhase.AUTH_FAILED:
            self.phase = AccountPhase.AVAILABLE

    @property
    def is_open(self) -> bool:
        """Neither capped, probe-in-flight nor failing authentication: selection may take it."""
        return self.phase in (AccountPhase.AVAILABLE, AccountPhase.PROBING)


@dataclass(frozen=True)
class AccountLease:
    """Frozen snapshot of the account :meth:`UsageGate.before_invoke` selected
    (task W4-δ, PRD §7.4).

    Built IN-LOCK at selection time (after any PROBING -> PROBE_IN_FLIGHT
    claim), so ``name`` and ``token`` always identify the SAME account —
    closing a skew where :class:`InvokeSlot` used to re-derive
    ``account_name`` from :attr:`UsageGate.active_account_name` independently
    of the ``token`` ``before_invoke`` returned, which could name a
    different account (finding 3 / boundary test B5).

    ``generation`` is a snapshot of :attr:`AccountState.generation` at
    capture time — compare it against the account's live value (see
    :meth:`UsageGate.lease_is_current`) to detect a lease gone stale from a
    mid-flight re-transition.
    """

    name: str
    token: str | None
    generation: int


@dataclass(frozen=True)
class _ReserveView:
    """The reserve rule as one selection pass reads it: the caller's class and the clock, read once.

    Selection and the refusal test of the same pass share it, so they cannot disagree.
    """

    rule: ReserveConfig
    caller: WorkClass
    now: datetime


@dataclass(frozen=True)
class _ParkClock:
    """One waiter's heartbeat clock, on the monotonic clock."""

    started: float
    last_logged: float | None = None


class SessionBudgetExhausted(Exception):
    """Raised when the per-run session budget is exceeded."""

    def __init__(self, cumulative_cost: float):
        self.cumulative_cost = cumulative_cost
        super().__init__(f'Session budget exhausted: ${cumulative_cost:.2f} spent')


class PoolFrozen(Exception):
    """No account became admissible within the caller's park allowance.

    Raised by :meth:`UsageGate.before_invoke` once ``max_wait_secs`` is spent,
    the allowance being zero for ``park=False`` (task 6042): every account
    capped and/or AUTH_FAILED, or (for a scoped call) the scope exhausted on
    every account. A nightly oneshot uses it to defer instead of hanging until
    a reset.

    Deliberately NOT an ``AllAccountsCappedException``: a pool that is frozen
    because every account's credentials were rejected will not clear at any
    reset, and a caller must be able to tell the two apart. The structured
    fields say which accounts are in which state, read at the moment of the
    raise; *scope* is the exhausted model scope, or ``None`` for the fleet.
    *reserved_account* and *release_at* are set when the one open account is
    the allowance reserve, refused to this caller until *release_at*
    (plans/allowance-reserve-by-account-prd.md §6.3).
    """

    def __init__(
        self,
        *,
        account_count: int,
        capped_account_names: tuple[str, ...],
        auth_failed_account_names: tuple[str, ...],
        scope: str | None = None,
        reserved_account: str | None = None,
        release_at: datetime | None = None,
    ):
        self.account_count = account_count
        self.capped_account_names = capped_account_names
        self.auth_failed_account_names = auth_failed_account_names
        self.scope = scope
        self.reserved_account = reserved_account
        self.release_at = release_at
        if reserved_account is not None:
            until = release_at.isoformat() if release_at is not None else 'its release'
            what = (
                f'Usage pool refused the reserve {reserved_account!r} until {until}: '
                f'no other account is admissible among'
            )
        elif scope:
            what = f'Usage pool frozen: model scope {scope!r} is exhausted on'
        else:
            what = 'Usage pool frozen: no account admissible among'
        super().__init__(
            f'{what} all {account_count} account(s) — '
            f'capped: {", ".join(capped_account_names) or "none"}; '
            f'auth-failed: {", ".join(auth_failed_account_names) or "none"}'
        )


def _park_deadline(park: bool, max_wait_secs: float | None) -> float | None:
    """When a caller's park allowance runs out on the monotonic clock, or
    ``None`` for an unbounded park. ``park=False`` is the zero allowance."""
    if not park:
        return time.monotonic()
    if max_wait_secs is None:
        return None
    return time.monotonic() + max(0.0, max_wait_secs)


def _park_time_left(deadline: float | None) -> float | None:
    """Seconds left before *deadline*, or ``None`` when the park is unbounded."""
    return None if deadline is None else deadline - time.monotonic()


class InvokeSlot:
    """Probe-slot guard for one iteration of a cap-retry loop.

    Guarantees that ``release_probe_slot`` is called on any exit path
    (``break``, ``continue``, ``return``, exception) unless the slot was
    explicitly settled by :meth:`detect_cap_hit` (returning True),
    :meth:`report` or :meth:`confirm`. The first of those settles the slot's
    one verdict; a later :meth:`confirm` is a no-op. That verdict is also when a
    call on the allowance reserve in its protected window is recorded as
    ``reserve_served``, with the cost only :meth:`confirm` carries.

    Use via :meth:`UsageGate.invoke_slot`::

        async with gate.invoke_slot() as slot:
            result = await run_agent(oauth_token=slot.token)
            if not result.success and slot.detect_cap_hit(result.stderr, result.output):
                continue  # probe slot released by detect_cap_hit
            slot.confirm(result.cost_usd)
            break  # probe slot released by confirm
        # any other exit: __aexit__ calls release_probe_slot
    """

    __slots__ = ('_gate', 'lease', '_settled', 'scope', 'work_class')

    def __init__(
        self,
        gate: UsageGate,
        lease: AccountLease | None,
        scope: str | None = None,
        *,
        work_class: WorkClassSource | None = None,
    ) -> None:
        self._gate = gate
        self.lease = lease
        self._settled = False
        self.work_class = work_class
        # Cap scope for this invocation (PRD task β): the invoked model when it
        # is a scoped-cap model, else None (the general scope). `report` /
        # `detect_cap_hit` forward it to the gate's cap handlers so a scoped
        # CapHit attributes to only this account's model-scope. β does NOT use
        # it for account selection — that is γ (task 2857).
        self.scope = scope

    @property
    def token(self) -> str | None:
        """OAuth token of the leased account (task W4-δ, PRD §7.4)."""
        return self.lease.token if self.lease is not None else None

    @property
    def account_name(self) -> str:
        """Name of the leased account — the SAME account ``token`` came from.

        Derived from ``lease`` rather than independently re-resolved (the
        old ``gate.active_account_name`` re-derivation omitted
        ``probe_in_flight`` from its predicate, so it could name a
        *different* account than ``token`` — finding 3 / boundary test B5).
        """
        return self.lease.name if self.lease is not None else ''

    def detect_cap_hit(
        self,
        stderr: str,
        output: str,
        backend: str = 'claude',
    ) -> bool:
        """Proxy to ``UsageGate.detect_cap_hit``; auto-settles on True.

        Forwards ``self.scope`` (PRD task β) so a scoped cap detected here
        attributes to only this account's model-scope.

        Settling suppresses ``invoke_slot()``'s ``__aexit__`` safety net, so
        settling here also releases the PROBE_IN_FLIGHT claim explicitly
        (task 4096) — see the comment below for why it is unconditional.
        """
        hit = self._gate.detect_cap_hit(
            stderr,
            output,
            backend,
            oauth_token=self.token,
            scope=self.scope,
        )
        if hit:
            # Settling below suppresses invoke_slot()'s __aexit__ safety net, so
            # the PROBE_IN_FLIGHT claim must be released here (task 4096) —
            # mirroring report()'s arms. A guarded no-op whenever the gate
            # handler already moved the account off PROBE_IN_FLIGHT (the
            # unscoped CapHit -> CAPPED case), so the general path is unchanged.
            # It is load-bearing for the two handlers that take no phase
            # transition at all: the SCOPED _handle_cap_detected branch
            # (invariant S5) and _handle_near_cap_warning in EITHER scope.
            self._gate.release_probe_slot(self.token)
            self._settle_with_verdict(None)
        return hit

    def confirm(self, cost_usd: float = 0.0) -> None:
        """Mark invocation successful; clears probe state and accumulates cost.

        A slot carries one verdict: on a slot that :meth:`report` or a positive
        :meth:`detect_cap_hit` already settled, this is a no-op that touches
        neither the account nor the session cost, so a completion arm may
        confirm unconditionally. The dropped cost is logged at DEBUG.
        """
        if self._settled:
            logger.debug(
                f'Account {self.account_name}: confirm on an already-settled '
                f'slot — one verdict per slot, dropping cost ${cost_usd:.4f}',
            )
            return
        self._gate.confirm_account_ok(self.token)
        self._gate.on_agent_complete(cost_usd)
        self._settle_with_verdict(cost_usd)

    def settle(self) -> None:
        """Mark probe state as externally handled.

        Call this after manually invoking gate methods that clear
        ``probe_in_flight`` (e.g. ``_handle_cap_detected`` in heuristic
        cap detection).
        """
        self._settle_with_verdict(None)

    def _settle_with_verdict(self, cost_usd: float | None) -> None:
        """Settle the slot's one verdict; the only writer of ``_settled = True``."""
        if self._settled:
            return
        self._settled = True
        if self.lease is not None:
            self._gate._note_reserve_served(self.lease, self.work_class, cost_usd)

    def report(self, outcome: InvocationOutcome) -> None:
        """Apply *outcome*'s gate transition and settle the slot, atomically.

        Enforces "slot settled iff gate informed" as an invariant rather than
        caller discipline (PRD §7.4, task W4-ε): ``_settled`` is set in a
        ``finally`` so every variant leaves the slot settled exactly once.
        The PROBE_IN_FLIGHT claim taken by ``before_invoke()`` is released on
        every path — OK/AuthFailed and an UNSCOPED CapHit release it as a side
        effect of their phase transition; a SCOPED CapHit (which takes no phase
        transition at all — see below), NearCap, and the no-phase-change
        variants (ZeroOutputWedge/CliLocalError/Failure) release it explicitly
        via ``release_probe_slot`` since they don't otherwise touch phase. The
        CapHit arm calls ``release_probe_slot`` unconditionally: it is a
        guarded no-op once the account is already CAPPED, so one call covers
        both scopes (task 4096).

        Dispatches to the gate's existing handlers — this method owns no
        transition logic of its own:

        - OK -> ``confirm_account_ok`` (PROBE_IN_FLIGHT -> AVAILABLE; clears
          ``near_cap``). Adds no session cost — ``OK`` carries none — and,
          like every arm, settles the slot, so a later :meth:`confirm` is a
          no-op. A caller with a cost to accumulate calls
          ``confirm(cost_usd)`` *instead of* reporting ``OK``.
        - CapHit -> ``_handle_cap_detected`` (-> CAPPED), forwarding
          ``self.scope`` (PRD task β), then ``release_probe_slot``: a scoped
          cap attributes to only this account's model-scope and takes no phase
          transition, so the probe claim is released explicitly there (a no-op
          on the unscoped path, where the CAPPED transition already released
          it) and the account is left AVAILABLE.
        - AuthFailed -> ``_handle_auth_failure`` (-> AUTH_FAILED; a no-op if
          already CAPPED — CAPPED takes precedence, per that handler's own
          guard). Scope-blind. The reason string is rendered by the
          single-sourced ``invocation_outcome.auth_failure_reason``: it carries
          the 401/403 response-body snippet when the classifier captured one
          (``HTTP 401: <snippet>``), and stays the bare ``HTTP {status}`` when
          it did not. That reason is both logged at WARNING and persisted into
          the ``auth_failed`` cost event, so the snippet is what distinguishes
          OAuth revocation from expiry from an org-policy block after the fact.
        - NearCap -> ``_handle_near_cap_warning`` (annotation only, forwarding
          ``self.scope``), then ``release_probe_slot``.
        - Anything else (ZeroOutputWedge/CliLocalError/Failure) ->
          ``release_probe_slot`` only; no phase change.

        Q4 stale-lease fail-safe: if ``lease`` no longer reflects the live
        account state (``UsageGate.lease_is_current`` is False — a
        concurrent sibling re-transitioned the same account since this
        lease was taken), logs a warning and fires a ``lease_stale`` cost
        event, then falls through and proceeds with the normal transition
        + settle anyway (log-and-proceed, never raises). Safe because the
        underlying ``_handle_*``/``confirm_account_ok`` handlers are
        already idempotent and guarded against illegal transitions on a
        raced account.
        """
        if self.lease is not None and not self._gate.lease_is_current(self.lease):
            logger.warning(
                f'Account {self.account_name}: stale lease (generation '
                f'drifted since claimed) — reporting {type(outcome).__name__} '
                f'anyway (Q4 log-and-proceed fail-safe)',
            )
            self._gate._fire_cost_event(
                self.account_name,
                'lease_stale',
                json.dumps({'outcome': type(outcome).__name__}),
            )
        token = self.token
        try:
            if isinstance(outcome, OK):
                self._gate.confirm_account_ok(token)
            elif isinstance(outcome, CapHit):
                self._gate._handle_cap_detected(
                    outcome.reason,
                    outcome.resets_at,
                    token,
                    scope=self.scope,
                )
                # Unconditional, mirroring the NearCap arm (task 4096). The
                # general (scope=None) path is unaffected: _handle_cap_detected
                # has already transitioned the account to CAPPED, and
                # release_probe_slot is guarded on `phase == PROBE_IN_FLIGHT`,
                # so this is a no-op there — the exact idempotency pinned by
                # test_usage_gate_exhaustive.py::TestReleaseProbeSlot::
                # test_noop_after_handle_cap_detected_already_cleared. The
                # SCOPED path needs it: _handle_cap_detected's `scope is not
                # None` branch deliberately bypasses _transition (invariant S5)
                # and returns before any phase write, so without this the
                # PROBE_IN_FLIGHT claim taken by before_invoke() is never
                # released, and settling in the `finally` below also suppresses
                # invoke_slot()'s __aexit__ safety net — the account is skipped
                # by before_invoke's predicate forever.
                self._gate.release_probe_slot(token)
            elif isinstance(outcome, AuthFailed):
                self._gate._handle_auth_failure(auth_failure_reason(outcome), token)
            elif isinstance(outcome, NearCap):
                self._gate._handle_near_cap_warning(outcome.reason, token, scope=self.scope)
                self._gate.release_probe_slot(token)
            else:
                self._gate.release_probe_slot(token)
        finally:
            self._settle_with_verdict(None)


class UsageGate:
    """Shared gate that pauses all agent invocations when a usage cap is hit.

    Tracks cap status per account and returns the first available account's
    token from ``before_invoke()``. Only blocks when *all* accounts are
    capped.  Works with 1 or N accounts.

    Phase precedence — CAPPED takes precedence over AUTH_FAILED: an account
    already CAPPED that then also hits an auth failure (e.g. a concurrent
    caller's 403 on a token that gets revoked while the account is capped)
    stays CAPPED rather than demoting to AUTH_FAILED — see
    ``_handle_auth_failure`` and ``_LEGAL_TRANSITIONS`` (CAPPED's only legal
    outbound edge is PROBING; CAPPED -> AUTH_FAILED is not legal). This is a
    deliberate choice, not a defect, but it does mean the two blocked
    reasons are not independently observable while an account is CAPPED.

    Recovery for a genuinely revoked token while CAPPED: if ``resets_at`` is
    known, ``_refresh_capped_accounts``/``before_invoke`` will move the
    account CAPPED -> PROBING -> PROBE_IN_FLIGHT once ``resets_at`` passes
    and hand it a real invocation, which will correctly reclassify it as
    AUTH_FAILED on a genuine 401/403 (the account is no longer CAPPED at
    that point, so the edge is legal). If ``resets_at`` is unknown (unset),
    ``_account_resume_probe_loop`` has no such deadline and will keep
    re-probing indefinitely at the ``max_probe_interval_secs`` backoff
    ceiling — recovery then requires an operator token refresh + SIGHUP
    (``_on_sighup_async`` force-resets every account except an AUTH_FAILED
    one, so every CAPPED account, to AVAILABLE). See
    PRD §7.3 (task W4-γ) for the full transition table.
    """

    # All-capped park heartbeat state (task 4945).
    #
    # INSTANCE-SCOPED, not local to `_wait_for_any_account_to_reopen`: the
    # selection loop RE-ENTERS that helper on every wakeup, so per-call state
    # would restart the clock each time — pinning elapsed_s at ~0 forever and
    # emitting one warning per wakeup, i.e. destroying both halves of the
    # signal. Shared across concurrent callers on purpose too: a frozen pool
    # should announce itself once per interval, not once per waiter. Cleared
    # in `before_invoke` when a lease is finally served — the moment the park
    # actually ends — so elapsed_s measures how long the pool has been unable
    # to serve ANYONE, and cleared again when the LAST parked caller is
    # cancelled, errors out or reaches its deadline (see
    # `_wait_for_any_account_to_reopen`), so an
    # abandoned park cannot bequeath its clock to an unrelated later one.
    # `_park_waiters` exists only to make "the last one" answerable: a
    # cancelled waiter must not reset the clock of a park its siblings are
    # still inside.
    #
    # DECLARED ON THE CLASS RATHER THAN IN `__init__`, deliberately.
    # `orchestrator/tests/_orch_helpers.py::build_usage_gate` — the canonical
    # helper behind every orchestrator gate test — constructs a UsageGate via
    # `__new__` and assigns the private attributes it knows about directly,
    # bypassing `__init__` entirely. An `__init__`-only attribute is therefore
    # missing on those instances and raises AttributeError from the park path
    # (measured: 7 failures across test_usage_gate.py and
    # test_reify_multi_account.py). A class-level default makes the attribute
    # resolvable however the instance was built, which is the more robust
    # arrangement regardless of that helper: nothing about a park heartbeat
    # should depend on which constructor a caller used. Both values are
    # immutable (`float | None`), so a shared class default cannot leak state
    # between instances the way a mutable one would.
    _park_started_at: float | None = None
    _park_last_logged_at: float | None = None
    _park_waiters: int = 0

    # The allowance reserve's clock (plans/allowance-reserve-by-account-prd.md
    # §6.2-6.3): read by reserve decisions only, never by the cap timers, which
    # keep the wall clock. Declared on the class for the same `__new__` reason
    # as the park clock above.
    _reserve_clock: Callable[[], datetime] | None = None
    # The configured reset whose drift was last recorded: PRD §6.2 inv. 5's
    # "at most once per week", without storing a calendar.
    _reserve_drift_noted_for: datetime | None = None
    # Callers in a reserve wait right now, and the Event that wakes them;
    # created on first use, so a gate without a reserve never allocates it.
    _reserve_wait_count: int = 0
    _reserve_wake: asyncio.Event | None = None
    # The reserve this process uses in place of the accounts file's, set only by
    # invalidate_reserve_if; read through _reserve().
    _reserve_override: Reserve | None = None

    def __init__(
        self,
        config: UsageCapConfig,
        *,
        cost_store: CostStore | None = None,
        reserve_clock: Callable[[], datetime] | None = None,
    ):
        self._config: UsageCapConfig = config
        self._reserve_clock = reserve_clock
        self._open = asyncio.Event()
        self._open.set()  # start open
        self._lock = asyncio.Lock()
        self._cumulative_cost: float = 0.0
        self._paused_reason: str = ''
        self._pause_started_at: datetime | None = None
        self._total_pause_secs: float = 0.0
        self._cost_store: CostStore | None = cost_store
        self._project_id: str | None = None
        self._run_id: str | None = None
        self._last_account_name: str | None = None
        # Per-scope wake Events for the S3 scope-wait (task 2857 / γ). Lazily
        # populated by _scope_waiter on scope-is-not-None paths only, so every
        # existing scope=None caller never allocates one (S1 / B6 byte-equiv).
        self._scope_waiters: dict[str, asyncio.Event] = {}
        # Per-scope last-selected-account tracker (task 2857 / γ) — independent
        # of _last_account_name so scoped failover events carry scope without
        # perturbing the general failover path (S1). Only touched on scope-is-
        # not-None paths.
        self._last_scope_account: dict[str, str] = {}
        self._background_tasks: set[asyncio.Task] = set()  # prevent GC of fire-and-forget tasks
        self._shutting_down: bool = False
        # Latched description of an infrastructure fault stopping probes from
        # running at all (task 4512). None whenever probes can spawn.
        self._probe_infra_fault: str | None = None

        self._accounts: list[AccountState] = self._init_accounts()
        # Reclaim dead-PID probe dirs left behind by earlier processes BEFORE
        # creating this process's own, so our fresh dirs are never sweep
        # candidates (task 3086).
        _sweep_stale_probe_dirs_once()
        # Per-(account, pid) probe config dirs (PRD §6 task θ, finding 5).
        # They hold no credential: each probe authenticates from its own
        # CLAUDE_CODE_OAUTH_TOKEN. The split remains so that concurrent probes
        # (across the fleet's processes, and the SIGHUP parallel all-account
        # gather within one) each keep their own CLI session state: pid
        # separates cross-process same-account probes; acct.name separates
        # same-process cross-account probes. The trailing pid is also what
        # the dead-PID sweep above reads to recognise a dead owner's dir.
        #
        # That per-(account, pid) naming made the dirs unbounded in /tmp,
        # since nothing reclaimed them once their owner died (task 3086).
        # They are now covered from both ends:
        # cleanup_at_exit handles clean exits — including the constructors
        # that never call shutdown() (orchestrator/evals/runner.py,
        # fused_memory/reconciliation/harness.py) — and the sweep above
        # reclaims whatever a SIGKILL left behind, which no hook can.
        self._probe_config_dirs: dict[str, TaskConfigDir] = {
            acct.name: TaskConfigDir(
                f'{_PROBE_TASK_ID_PREFIX}{acct.name}-{os.getpid()}',
                cleanup_at_exit=True,
            )
            for acct in self._accounts
        }
        # Back-compat alias: several sibling test suites (test_probe_loop.py,
        # test_usage_gate_exhaustive.py, orchestrator/tests/_orch_helpers.py)
        # monkeypatch/assert against a single gate._probe_config_dir. In the
        # common single-account case this is the same object as the sole
        # dict entry, so those assertions keep holding.
        self._probe_config_dir = next(
            iter(self._probe_config_dirs.values()), None
        ) or TaskConfigDir(f'{_PROBE_TASK_ID_PREFIX}{os.getpid()}', cleanup_at_exit=True)
        self._sighup_handler_installed: bool = False
        self.register_signal_handlers()

    def _config_dir_for(self, acct: AccountState) -> TaskConfigDir:
        """Return the per-account probe config dir for ``acct``.

        Falls back to the back-compat ``_probe_config_dir`` alias (mirroring
        the file's ``getattr(self, '_shutting_down', False)`` defensive-read
        idiom) so ``__new__``-built test fixtures that set only the alias
        still work.
        """
        return getattr(self, '_probe_config_dirs', {}).get(acct.name) or self._probe_config_dir

    def _init_accounts(self) -> list[AccountState]:
        """Resolve account tokens from env vars.

        If no configured account resolves a token the pool stays empty, unless
        the config opts in with ``fallback_to_default_credential=True``: then
        the default credential from ``~/.claude/.credentials.json`` is adopted
        as a single account (interactive tooling only; ruling 2026-11-01,
        task 8161).
        """
        accounts: list[AccountState] = []
        for acct_cfg in self._config.accounts:
            token = os.environ.get(acct_cfg.oauth_token_env)
            if not token:
                logger.warning(
                    f'Account {acct_cfg.name!r}: env var {acct_cfg.oauth_token_env} '
                    f'not set — skipping'
                )
                continue
            accounts.append(AccountState(name=acct_cfg.name, token=token))

        if not accounts and not self._config.fallback_to_default_credential:
            logger.warning(
                'No configured account resolved a token, and the ~/.claude '
                f'default-credential fallback is disabled, so the pool is empty {_EMPTY_POOL_FIX_HINT}'
            )
        elif not accounts:
            token = _read_oauth_token()
            if token:
                accounts.append(AccountState(name='default', token=token))
                logger.info('Single-account mode: using default credential')
            else:
                logger.warning('No accounts configured and no default credential found')

        if accounts:
            logger.info(
                f'Failover: {len(accounts)} account(s) active — '
                + ', '.join(a.name for a in accounts)
            )
        return accounts

    def _transition(
        self,
        acct: AccountState,
        new_phase: AccountPhase,
        *,
        resets_at: datetime | None = None,
        reason: str = '',
        force: bool = False,
        clear_near_cap: bool = True,
    ) -> None:
        """Sole writer of ``AccountState.phase`` (PRD §7.3, task W4-γ).

        Writes the new phase, bumps ``acct.generation`` (task W4-δ, PRD
        §7.4 — the sole increment site, so an ``AccountLease`` captured
        before this call can later be checked for staleness via
        ``lease_is_current``), then recomputes the shared ``_open`` event in
        ONE place from the current phase of every account (DD-5 invariant:
        ``_open.is_set() <=> any(a.phase in {AVAILABLE, PROBING})``) —
        replacing the ~10 scattered ``self._open.set()``/``.clear()`` call
        sites this method's callers used to own directly.

        Also owns the per-phase side effects that used to be scattered
        across callers: starting/cancelling the resume and auth-reprobe
        background tasks, firing the ``cap_hit``/``auth_failed`` cost
        events (entering CAPPED/AUTH_FAILED), arming the probe-hold timer on
        entering PROBE_IN_FLIGHT and cancelling it on leaving by any edge
        (task 9327, ``_arm_probe_hold``), stamping gate-level
        ``_pause_started_at``/``_paused_reason`` when the edge closes the
        gate for every account — and, symmetrically, consuming the elapsed
        gate-level pause into ``_total_pause_secs`` and clearing
        ``_pause_started_at`` when an edge reopens the gate — plus recovery
        bookkeeping when leaving a blocked phase (probe_count reset,
        per-account ``pause_started_at``/``auth_failed_at`` clearing).
        ``_total_pause_secs`` is a purely gate-level measure: only the
        gate-level ``_pause_started_at`` clock above feeds it, so a pause is
        counted exactly once regardless of how many accounts it affects. The
        ``resumed``/``auth_resumed`` cost events are NOT fired here — they
        stay in the async callers that carry a probe-count label.

        ``clear_near_cap`` defaults to True (the phase write always implies
        a fresh near-cap read for every caller except one): ``release_probe_slot``
        passes ``clear_near_cap=False`` because it fires on an *exception*
        path unrelated to cap status, and must leave a stale ``near_cap``
        warning exactly as ``confirm_account_ok``/``detect_cap_hit`` left it.

        Raises :class:`IllegalTransitionError` — without mutating any state
        — if ``new_phase`` is not a legal edge from ``acct.phase`` per
        ``_LEGAL_TRANSITIONS``, unless ``force=True`` (reserved for
        ``_on_sighup_async``'s operator-driven hard reset to AVAILABLE).
        """
        if not force and new_phase not in _LEGAL_TRANSITIONS.get(acct.phase, frozenset()):
            logger.error(
                'Illegal phase transition for account %r: %s -> %s (reason=%r)',
                acct.name,
                acct.phase,
                new_phase,
                reason,
            )
            raise IllegalTransitionError(
                f'Illegal phase transition for account {acct.name!r}: {acct.phase} -> {new_phase}'
            )

        old_phase = acct.phase
        acct.phase = new_phase
        # Bump the monotonic generation counter on every successful edge
        # (including force=True SIGHUP resets) — task W4-δ, PRD §7.4. This
        # is the sole increment site, mirroring _transition's role as the
        # sole writer of `phase`.
        acct.generation += 1
        if clear_near_cap:
            acct.near_cap = False

        # --- Recovery bookkeeping for the edge just taken -----------------
        # NOTE: this per-account clock does NOT feed _total_pause_secs — that
        # would double-count alongside the gate-level consumption below,
        # since the real cap-entry path stamps both clocks at the same
        # instant when this is the sole/last open account (regression fixed
        # at step-29/30). acct.pause_started_at is retained only for
        # per-account diagnostics / field hygiene (e.g. the SIGHUP field-clear
        # assertion).
        if old_phase == AccountPhase.CAPPED and new_phase != AccountPhase.CAPPED:
            acct.pause_started_at = None
        if old_phase == AccountPhase.AUTH_FAILED and new_phase != AccountPhase.AUTH_FAILED:
            acct.auth_failed_at = None
        if (old_phase == AccountPhase.CAPPED and new_phase == AccountPhase.PROBING) or (
            old_phase == AccountPhase.PROBE_IN_FLIGHT and new_phase == AccountPhase.AVAILABLE
        ):
            acct.probe_count = 0
        if old_phase == AccountPhase.PROBE_IN_FLIGHT and new_phase != AccountPhase.PROBE_IN_FLIGHT:
            self._disarm_probe_hold(acct)
        if old_phase in (AccountPhase.CAPPED, AccountPhase.AUTH_FAILED) and new_phase not in (
            AccountPhase.CAPPED,
            AccountPhase.AUTH_FAILED,
        ):
            # Task 4512 review fix. probe_spawn_failures counts CONSECUTIVE
            # failures to SPAWN a probe, and only CAPPED/AUTH_FAILED accounts
            # spawn probes (_account_resume_probe_loop and _reprobe_account
            # respectively). An account leaving that set stops producing
            # evidence, so a counter left behind here is stale forever: it
            # both pins the latch UNHEALTHY after the host is fixed and lets a
            # single later transient error trip the >1 threshold. Belongs here
            # rather than in each caller for the same reason probe_count does
            # — this method is the sole writer of `phase`, and the two paths
            # that stranded the counter (_refresh_capped_accounts' clock-driven
            # CAPPED -> PROBING, _on_sighup_async's hard reset) were missed
            # precisely because they never touch the probe machinery.
            #
            # Note the condition is "leaves the blocked SET", not "leaves
            # CAPPED": CAPPED <-> AUTH_FAILED both still probe, so evidence
            # must keep accumulating across that edge.
            self._reset_probe_spawn_failures(
                acct, reason=f'account left {old_phase.value} for {new_phase.value}'
            )

        # --- Force hard-reset cleanup (operator-driven, SIGHUP only) ------
        # force=True is reserved for _on_sighup_async's per-account hard
        # reset to AVAILABLE — cancel whichever background task was running
        # (the CAPPED/AUTH_FAILED-entry branches below only ever start the
        # OPPOSITE task, so neither would otherwise cancel a stale one here)
        # and clear the fields the two edge-specific bookkeeping blocks
        # above don't cover for a CAPPED/AVAILABLE-self-loop source.
        if force:
            if acct.resume_task is not None and not acct.resume_task.done():
                acct.resume_task.cancel()
            if acct.auth_reprobe_task is not None and not acct.auth_reprobe_task.done():
                acct.auth_reprobe_task.cancel()
            acct.probe_count = 0
            acct.resets_at = None
            # Covers the AVAILABLE -> AVAILABLE self-loop the blocked-set
            # block above cannot see (task 4512 review): SIGHUP discards the
            # cap/auth evidence of every account it resets, so it must discard
            # the spawn-fault evidence with it rather than stay latched on
            # counts it has just invalidated.
            self._reset_probe_spawn_failures(acct, reason='operator hard reset (SIGHUP)')

        # --- Centralized _open recompute (DD-5) ---------------------------
        if any(a.is_open for a in self._accounts):
            self._open.set()
            # Symmetric counterpart to the closing branch below: consume the
            # gate-level pause into _total_pause_secs and clear
            # _pause_started_at on reopen. This is the SOLE accumulation site
            # for _total_pause_secs (gate-level-only — see _transition's
            # docstring); the per-account recovery block above intentionally
            # does not also add to it, to avoid double-counting the same
            # elapsed interval. Without this branch, total_pause_secs (which
            # adds "now - _pause_started_at" whenever the latter is truthy)
            # would keep growing forever after the very first full-gate
            # pause, even while the gate sits open and accounts serve
            # traffic.
            if self._pause_started_at is not None:
                self._total_pause_secs += (
                    datetime.now(UTC) - self._pause_started_at
                ).total_seconds()
                self._pause_started_at = None
        else:
            self._open.clear()
            if self._pause_started_at is None:
                self._pause_started_at = datetime.now(UTC)
            if reason:
                self._paused_reason = reason
            # else: a reason-less closing edge (e.g. before_invoke's
            # PROBE_IN_FLIGHT probe-slot claim, reason='' by default) must
            # not clobber a real cap/auth reason already recorded here.
            # SIGHUP is the sole clearer of _paused_reason (see
            # _on_sighup_async).

        # --- Enter-phase side effects: task lifecycle + cost event --------
        if new_phase == AccountPhase.CAPPED:
            if acct.pause_started_at is None:
                acct.pause_started_at = datetime.now(UTC)
            if acct.auth_reprobe_task is not None and not acct.auth_reprobe_task.done():
                acct.auth_reprobe_task.cancel()
            self._start_account_resume_probe(acct)
            if self._cost_store:
                details: dict[str, str] = {'reason': reason}
                if resets_at is not None:
                    details['resets_at'] = resets_at.isoformat()
                self._fire_cost_event(acct.name, 'cap_hit', json.dumps(details))
        elif new_phase == AccountPhase.AUTH_FAILED:
            acct.auth_failed_at = datetime.now(UTC)
            if acct.resume_task is not None and not acct.resume_task.done():
                acct.resume_task.cancel()
            self._start_auth_reprobe(acct)
            if self._cost_store:
                details = {'reason': reason}
                if resets_at is not None:
                    details['resets_at'] = resets_at.isoformat()
                self._fire_cost_event(acct.name, 'auth_failed', json.dumps(details))
        elif new_phase == AccountPhase.PROBE_IN_FLIGHT:
            self._arm_probe_hold(acct)

        self._after_transition_for_reserve(acct, new_phase)

    def _after_transition_for_reserve(self, acct: AccountState, new_phase: AccountPhase) -> None:
        """The reserve's side of a phase edge (PRD §6.3 and §6.6).

        Reserve waiters wake when an account other than the reserve becomes
        available or probing, SIGHUP's reset included, and when the reserve
        fails authentication, which is also recorded; the reserve's other
        edges leave them be.
        """
        rule = self._active_reserve_config()
        if rule is None:
            return
        if acct.name != rule.account:
            if new_phase in (AccountPhase.AVAILABLE, AccountPhase.PROBING):
                self._reserve_wake_event().set()
        elif new_phase == AccountPhase.AUTH_FAILED:
            self._fire_reserve_event(
                acct.name, ReserveEvent.ACCOUNT_UNAVAILABLE, {'account': acct.name}
            )
            self._reserve_wake_event().set()

    async def check_at_startup(self) -> None:
        """No-op: pre-existing caps are detected reactively on first invocation.

        The usage API (claude.ai/api/oauth/usage) is no longer available.
        If an account is already capped, the first invocation attempt will
        detect it via stderr pattern matching in ``detect_cap_hit()``.
        """
        logger.info(
            'Usage gate startup: %d account(s) configured — caps will be detected reactively',
            len(self._accounts),
        )

    def try_lease(
        self,
        *,
        scope: str | None = None,
        exclude: Collection[str] | None = None,
        work_class: WorkClassSource | None = None,
    ) -> AccountLease | None:
        """Select an admissible account and return its lease, or ``None`` —
        SYNCHRONOUSLY, and WITHOUT ever blocking.

        The selection is :meth:`before_invoke`'s own walk, extracted so there
        is exactly ONE implementation of "which account serves this turn"
        (docs/code-quality.md heuristic 11). The two callers differ only in
        ADMISSION POLICY: ``before_invoke`` waits for headroom that does not
        exist yet, this returns ``None`` and lets the caller decide.

        WHY THE SYNC POLICY EXISTS (task 5488). This is ``before_invoke``'s
        selection walk, callable without an event loop. Its in-tree loop-less
        callers are tests, which use it to lease, settle or enumerate a
        named account through the public surface. Every production session,
        the scripts/ ones included, runs through
        :func:`shared.cli_invoke.invoke_with_cap_retry` on an event loop
        (tasks 6042 and 6214). The alternative to this walk for a loop-less
        caller — a hand-rolled rotation — would duplicate the skip predicate,
        the probe-slot claim and the failover event, which is precisely the
        drift this extraction prevents.

        NARROW CONTRACT, READ IT BEFORE CALLING. This method deliberately
        does NOT acquire ``self._lock``: that is an ``asyncio.Lock``, which
        synchronous code cannot hold. It is therefore safe ONLY for a
        single-threaded caller with no concurrent coroutines touching this
        gate — one process, one invocation at a time. Every ASYNC caller
        must keep using :meth:`before_invoke` / :meth:`invoke_slot`, which
        call this under the lock and keep the blocking policy.

        Mutating, not a query, despite the name's "try" framing: selecting a
        PROBING account CLAIMS its probe slot (PROBE_IN_FLIGHT) and a change
        of account emits the failover cost event, same as before_invoke.
        Settle the returned lease through :class:`InvokeSlot` so the claim is
        always released.

        *exclude* skips accounts by NAME. It is a CALLER-SIDE BOUND — a
        synchronous caller rotating through the pool saying "not this one
        again" — and it is emphatically NOT a cap rule, NOT a phase
        transition, and NOT an admissibility change: nothing about the
        excluded account is written, and the gate keeps deciding on its own
        who can serve a turn. ``near_cap`` in particular stays non-blocking
        here, exactly as ``_handle_near_cap_warning`` intends: a near-cap
        account is still selected unless the caller itself names it.

        That distinction is what makes *exclude* necessary rather than
        merely convenient. ``detect_cap_hit`` returns True for a near-cap
        banner while taking NO transition, so a rotation that re-asked for
        an account after each refusal could be handed the same one forever
        — its termination would depend on the gate's handler semantics. With
        a growing exclusion set the bound is structural: the walk never
        returns an excluded name, so the set grows by one per pass and the
        selection runs out after at most one pass per account. It is opt-in
        and ``before_invoke`` never passes it, so the blocking policy and the
        orchestrator's ordering are unchanged.

        *work_class* is the caller's class for the allowance reserve
        (plans/allowance-reserve-by-account-prd.md §6.3), a ``WorkClass`` or a
        function returning one, resolved once per call; ``None`` is background.
        With an active reserve, the reserve account is skipped for a class the
        rule refuses, and in the release window it is tried first. Without
        one, nothing is resolved and the walk is today's.
        """
        return self._select(scope=scope, exclude=exclude, view=self._reserve_view(work_class))

    def _select(
        self,
        *,
        scope: str | None,
        exclude: Collection[str] | None,
        view: _ReserveView | None,
    ) -> AccountLease | None:
        """:meth:`try_lease`'s walk under *view*, the pass's one reading of the reserve rule."""
        refused: frozenset[str] = frozenset()
        walk = self._accounts
        if view is not None:
            refused = frozenset(
                acct.name
                for acct in self._accounts
                if refuses_account(view.rule, acct.name, view.caller, view.now)
            )
            first = first_choice(view.rule, view.now)
            if first is not None:
                walk = sorted(self._accounts, key=lambda acct: acct.name != first)
        for acct in walk:
            if not acct.is_open:
                continue
            if exclude and acct.name in exclude:
                # Checked BEFORE the PROBE_IN_FLIGHT claim below: selecting a
                # PROBING account is mutating, so testing the exclusion after
                # it would burn one probe slot per excluded account — making
                # the pool less available the harder a caller bounded itself.
                # Guarded on a truthy `exclude` so the None/empty path stays
                # byte-identical for every existing caller.
                continue
            if acct.name in refused:
                # Also BEFORE the probe claim, for the same reason: a caller
                # the reserve refuses must not take a probing reserve's one
                # probe slot (PRD §6.3).
                continue
            if scope is not None and self._scope_capped_at(acct, scope, datetime.now(UTC)):
                # Scope-capped for this model (S2): skip for this scope
                # only — the account still serves general work (S1). The
                # account-level skip above already dominates (S4), and
                # this predicate is guarded on scope is not None so the
                # scope=None path stays byte-identical.
                continue
            if acct.probing:
                # First task claims the probe slot — others block
                # until confirm_account_ok() or _handle_cap_detected(),
                # or until the claim outlives
                # UsageCapConfig.probe_slot_hold_secs (task 9327).
                # _transition owns: the phase write, probe_count
                # reset, and the centralized _open recompute.
                self._transition(acct, AccountPhase.PROBE_IN_FLIGHT)
                logger.info(
                    f'Account {acct.name}: probe slot claimed — single task testing',
                )
            logger.debug(f'Using account {acct.name}')
            # Failover detection: emit event if account changed. The
            # tracker is updated FIRST to close the race window, then the
            # event fires non-blocking (fire-and-forget). scope=None uses
            # the general _last_account_name tracker (byte-identical, S1);
            # a scoped selection uses an INDEPENDENT per-scope tracker so
            # it never perturbs the general path and the event carries
            # `scope` (same 'failover' event name, matching β's cap_hit/
            # near_cap reuse).
            if scope is None:
                if (
                    self._last_account_name is not None
                    and self._last_account_name != acct.name
                ):
                    old_name = self._last_account_name
                    self._last_account_name = acct.name
                    if self._cost_store:
                        self._fire_cost_event(
                            acct.name,
                            'failover',
                            json.dumps({'from': old_name, 'to': acct.name}),
                        )
                else:
                    self._last_account_name = acct.name
            else:
                scope_last = self._scope_last_account_map()
                prev = scope_last.get(scope)
                if prev is not None and prev != acct.name:
                    scope_last[scope] = acct.name
                    if self._cost_store:
                        self._fire_cost_event(
                            acct.name,
                            'failover',
                            json.dumps({'from': prev, 'to': acct.name, 'scope': scope}),
                        )
                else:
                    scope_last[scope] = acct.name
            # The park (if any) is over the moment someone is served.
            self._park_started_at = None
            self._park_last_logged_at = None
            return AccountLease(
                name=acct.name,
                token=acct.token,
                generation=acct.generation,
            )
        return None

    async def before_invoke(
        self,
        scope: str | None = None,
        *,
        park: bool = True,
        max_wait_secs: float | None = None,
        work_class: WorkClassSource | None = None,
    ) -> AccountLease | None:
        """Block until at least one account is available. Return its lease.

        Returns an :class:`AccountLease` snapshotting the selected account's
        name/token/generation (task W4-δ, PRD §7.4) — built IN-LOCK, after
        any PROBING -> PROBE_IN_FLIGHT claim, so the returned lease always
        names the SAME account as its token. Raises :class:`RuntimeError` if
        the pool is empty (no account resolved a token).

        *scope* (PRD task γ, task 2857): when non-None (a scoped-cap model, e.g.
        ``claude-fable-5``), selection additionally skips accounts whose
        ``scope_caps[scope]`` is capped with a future uncap-deadline (S2), while
        account-level CAPPED/AUTH_FAILED still dominates for every scope (S4).
        ``scope=None`` (the general scope) is byte-identical to today (S1) —
        the scope predicate and the scope-wait fall-through are both guarded on
        ``scope is not None``.

        *max_wait_secs* bounds BOTH parks (the per-scope waiter and the
        ``_open`` freeze) by one deadline taken at entry. Once it passes, the
        next pass re-runs selection and the reset sweeps, so an account that
        reopens right at the deadline is still served, and only then raises
        :class:`PoolFrozen`. *park* ``False`` (task 6042) is the zero allowance:
        it raises before parking at all. The default, ``park=True`` with no
        ``max_wait_secs``, parks until an account reopens.

        *work_class* is the caller's class for the allowance reserve, passed to
        every selection (see :meth:`try_lease`). A caller the reserve refuses
        while it is the only open account takes the reserve wait, before the
        scope branch and whatever its scope (PRD §6.3): the pool is not frozen,
        so ``_open`` and ``paused_reason`` are left alone, and the same deadline
        raises a :class:`PoolFrozen` naming the reserve and its release time.
        """
        # Session budget check
        if (
            self._config.session_budget_usd is not None
            and self._cumulative_cost >= self._config.session_budget_usd
        ):
            raise SessionBudgetExhausted(self._cumulative_cost)

        if not self._accounts:
            raise RuntimeError(f'No OAuth accounts available {_EMPTY_POOL_FIX_HINT}')

        park_deadline = _park_deadline(park, max_wait_secs)
        scope_park_clock: _ParkClock | None = None
        # Find first non-capped account (works with 1 or N)
        while True:
            async with self._lock:
                view = self._reserve_view(work_class)
                lease = self._select(scope=scope, exclude=None, view=view)
                if lease is not None:
                    return lease

            # All capped — check if any reset times have passed before blocking.
            refreshed = await self._refresh_capped_accounts()
            if refreshed:
                continue  # re-check accounts with updated flags

            # The selection's own view: both read one class and one clock.
            if view is not None and (refused := self._refusal_in(view)) is not None:
                park_left = _park_time_left(park_deadline)
                if park_left is not None and park_left <= 0:
                    raise self._pool_frozen(None, refused)
                lease = await self._wait_while_reserve_refuses(
                    refused, view, work_class, scope, park_deadline
                )
                if lease is not None:
                    return lease
                continue

            if scope is not None:
                # Scope-aware no-freeze fall-through (task γ, S3/S6). The select
                # loop found no account with headroom for THIS scope, and the
                # account-level reset check above freed none. Clear the per-scope
                # waiter BEFORE re-checking (clear-before-check) so a concurrent
                # uncap's set() cannot be lost, then optimistically uncap expired
                # scope caps; if that frees one, re-select — this is what returns
                # the optimistically-uncapped account in ONE call (B5-return).
                evt = self._scope_waiter(scope)
                evt.clear()
                if self._refresh_scope_capped(scope):
                    continue
                if not self.is_paused:
                    park_left = _park_time_left(park_deadline)
                    if park_left is not None and park_left <= 0:
                        raise self._pool_frozen(scope)
                    scope_park_clock = await self._park_for_scope(
                        scope, evt, park_left, scope_park_clock
                    )
                    continue
                # else: self.is_paused → the fleet is genuinely frozen (every
                # account account-level capped/auth_failed). Fall through to the
                # legacy _open freeze path below — nothing is serviceable.

            # Still all capped after fresh check — wait on global gate.
            # NOTE: this clear() is NOT redundant with _transition's centralized
            # recompute, despite _transition being the sole writer of every
            # PRODUCTION phase change. Out-of-scope sibling test suites (and any
            # other caller of the retained legacy capped/probing/probe_in_flight/
            # auth_failed shims — see AccountState) mutate `phase` directly
            # through those property setters, bypassing _transition and its
            # _open recompute entirely. This clear() is derived independently:
            # the for-loop above just confirmed every account is non-AVAILABLE
            # and non-PROBING, so clearing here is always correct regardless of
            # how _open drifted. The walk withholds an open account from a caller
            # in one case only, the reserve refusing it, and the reserve wait
            # above has already diverted that case: the walk and the refusal
            # test read one view.
            park_left = _park_time_left(park_deadline)
            if park_left is not None and park_left <= 0:
                raise self._pool_frozen(None)
            logger.info('All accounts capped — waiting for any to reopen')
            self._open.clear()
            await self._wait_for_any_account_to_reopen(park_deadline)

    def _reserve_now(self) -> datetime:
        clock = self._reserve_clock
        return clock() if clock is not None else datetime.now(UTC)

    def _reserve(self) -> Reserve | None:
        """The reserve this process uses: the accounts file's, unless this process made it inert."""
        override = self._reserve_override
        return override if override is not None else self._config.reserve

    def _active_reserve_config(self) -> ReserveConfig | None:
        """The reserve rule in force, or None: the one gate-side test of "the rule applies"."""
        reserve = self._reserve()
        return reserve.config if isinstance(reserve, ActiveReserve) else None

    def invalidate_reserve_if(
        self, problem: Callable[[ReserveConfig], str | None]
    ) -> str | None:
        """Make the active reserve inert for this process when *problem* names a reason.

        PRD §6.2 invariant 3: a check the gate cannot make itself, such as the
        caller's tier vocabulary, lives with the caller; the gate only goes inert,
        exactly as for an invalid block. Returns the reason, or None when there is
        no active reserve or *problem* found nothing. Call it before
        :meth:`attach_cost_store`, so the one ``reserve_config`` row records the
        invalid state.
        """
        rule = self._active_reserve_config()
        if rule is None:
            return None
        reason = problem(rule)
        if not reason:
            return None
        self._reserve_override = InvalidReserve(reason)
        logger.warning('Allowance reserve %r is inert for this process: %s', rule.account, reason)
        return reason

    def _reserve_view(self, work_class: WorkClassSource | None) -> _ReserveView | None:
        rule = self._active_reserve_config()
        return None if rule is None else self._view_under(rule, work_class)

    def _view_under(self, rule: ReserveConfig, work_class: WorkClassSource | None) -> _ReserveView:
        return _ReserveView(rule, resolve_work_class(work_class), self._reserve_now())

    def reserve_refusal(self, work_class: WorkClassSource | None) -> ReserveRefusal | None:
        """The refusal an unscoped caller of *work_class* would meet now, or None.

        PRD §6.4: a refusal exactly when every open account (``AccountState.is_open``)
        is the reserve, and the rule refuses this class; None when nothing at all
        is open. It changes nothing and claims nothing.
        """
        view = self._reserve_view(work_class)
        return None if view is None else self._refusal_in(view)

    def _refusal_in(self, view: _ReserveView) -> ReserveRefusal | None:
        return refusal(view.rule, self._open_account_names(), view.caller, view.now)

    def _open_account_names(self) -> list[str]:
        return [acct.name for acct in self._accounts if acct.is_open]

    @property
    def reserve_state(self) -> ReserveState | None:
        """Whether the reserve this process uses (the accounts file's, unless made inert) is active or invalid; None without a block."""
        reserve = self._reserve()
        return None if reserve is None else reserve.state

    def _pool_frozen(
        self, scope: str | None, refused: ReserveRefusal | None = None
    ) -> PoolFrozen:
        """The :class:`PoolFrozen` describing this gate right now."""
        return PoolFrozen(
            account_count=self.account_count,
            capped_account_names=self.capped_account_names,
            auth_failed_account_names=self.auth_failed_account_names,
            scope=scope,
            reserved_account=refused.account if refused is not None else None,
            release_at=refused.release_at if refused is not None else None,
        )

    async def _park_for_scope(
        self,
        scope: str,
        evt: asyncio.Event,
        park_left: float | None,
        clock: _ParkClock | None,
    ) -> _ParkClock:
        """One pass of the scoped no-freeze park (task γ, S3/S6), announced as it waits.

        Reached only while the fleet is OPEN and no account is selectable for
        *scope*: *scope* is capped on every serviceable account, or the only
        account that could serve it is mid-probe. So it waits on the
        per-scope waiter *evt*, toward the soonest scope reset or, when none is
        known, ``max_probe_interval_secs``, and never touches ``_open`` or
        ``_paused_reason``: scope exhaustion can neither freeze the fleet (S3)
        nor delay a concurrent ``scope=None`` caller. A bare
        ``self._open.wait()`` would busy-spin, ``_open`` being already set. On
        return ``before_invoke`` re-runs selection and the sweeps, so it
        eventually returns an account (INV-4): the caller's
        ``slot.report(CapHit)`` then advances ``consecutive_cap_hits`` under the
        ``max_cap_retries`` bound, and the reactive re-cap installs a FUTURE
        deadline, spacing the uncaps rather than spinning.

        PROBE RE-POLL (task 2857 amendment). Only the scope-uncap sweep sets
        *evt*. An account-level transition that opens scope headroom, chiefly
        a PROBE_IN_FLIGHT account confirming and going AVAILABLE, does not,
        and ``is_paused`` ignores probe_in_flight. So while any probe is
        outstanding the wait is capped at ``_SCOPE_WAIT_REPOLL_CEIL_SECS``,
        strictly positive, so it never tight-spins. *park_left* is what remains
        of the caller's ``max_wait_secs``.

        THE HEARTBEAT (task 7243) is per waiter: *clock* is this caller's,
        handed back for its next pass, and it dies with ``before_invoke``'s
        frame, so an abandoned park has nothing to bequeath. It logs at most
        once per ``_SCOPE_PARK_LOG_INTERVAL_SECS``, however often the probe
        re-poll wakes it. The log line is purely additive: it changes neither
        what ``before_invoke`` returns nor when it unblocks.

        THE WAIT CAP. The same interval is also the longest single wait of this
        park, as ``_ALL_CAPPED_PARK_LOG_INTERVAL_SECS`` is for the fleet park, so
        a park hours from its scope reset keeps announcing itself. The cap can
        only make the park unblock earlier, never later: each wakeup re-runs
        selection and the sweeps, so an account-level reset, which sets no
        scope waiter, is served within one interval rather than at the scope
        deadline.
        """
        now = time.monotonic()
        clock = clock or _ParkClock(started=now)
        soonest = self._soonest_scope_reset(scope)
        if (
            clock.last_logged is None
            or now - clock.last_logged >= _SCOPE_PARK_LOG_INTERVAL_SECS
        ):
            logger.warning(
                self._park_heartbeat(
                    'scoped_park',
                    now - clock.started,
                    scope=scope,
                    soonest_scope_reset_at=(
                        soonest.isoformat() if soonest is not None else None
                    ),
                )
            )
            clock = replace(clock, last_logged=now)
        sleep_for = min(
            _SCOPE_PARK_LOG_INTERVAL_SECS,
            max(0.0, (soonest - datetime.now(UTC)).total_seconds())
            if soonest is not None
            else float(self._config.max_probe_interval_secs),
        )
        if any(a.probe_in_flight for a in self._accounts):
            sleep_for = min(sleep_for, _SCOPE_WAIT_REPOLL_CEIL_SECS)
        if park_left is not None:
            sleep_for = min(sleep_for, park_left)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(evt.wait(), timeout=sleep_for)
        return clock

    async def _wait_for_any_account_to_reopen(self, deadline: float | None) -> None:
        """Block until ``_open`` is set or *deadline* passes, announcing the
        park as it waits.

        *deadline* is the caller's park deadline on the monotonic clock, or
        ``None`` for an unbounded park. Returning at the deadline leaves the
        raise to ``before_invoke``, which first re-runs selection. The
        heartbeat is PURELY ADDITIVE — it alters neither what
        ``before_invoke`` returns nor when it unblocks.

        WHY THE PARK NEEDS A VOICE. Before task 4945 the caller logged one
        INFO line and then blocked here with no further output for however
        long the pool stayed frozen, so a parked campaign and a hung process
        produced identical logs. Evals now share the fleet pool rather than
        holding a private reserve (ruling 2026-08-30, tasks 4741/4945),
        which makes a fully-capped park a routine outcome rather than an
        exotic one.

        NEVER TIGHT-SPINS. Each iteration waits on the event with a strictly
        positive timeout, the lesser of the interval and the time left — the same
        ``asyncio.wait_for`` + ``contextlib.suppress(TimeoutError)`` shape
        the scoped park above uses — so a frozen pool costs one wakeup per
        interval, not a burned core.

        THE THROTTLE IS SEPARATE FROM THE WAIT PERIOD, and both are needed.
        The wait period alone would bound the log rate only while wakeups
        come from the timeout; ``_open`` can also be set while the fleet is
        still frozen (the caller's own comment above records that the
        retained legacy phase setters mutate state without going through
        ``_transition``'s ``_open`` recompute), and each such set wakes this
        wait early. Gating on ``_park_last_logged_at`` keeps the rate bounded
        by the interval however often that happens.

        THE CLOCK IS INSTANCE STATE, NOT A LOCAL, and that is what makes the
        paragraph above true rather than merely intended. An early draft kept
        both timestamps as locals here: the caller RE-ENTERS this helper on
        every wakeup, so per-call state reset them each time — one warning
        per wakeup, with ``elapsed_s`` pinned at 0.0 forever, i.e. both
        halves of the signal destroyed by the same defect. The two halves are
        pinned by two different tests in
        ``shared/tests/test_usage_gate_park_visibility.py``: the throttle by
        ``test_the_heartbeat_is_throttled_under_repeated_wakeups`` (counts),
        and the growing clock by
        ``test_the_heartbeat_repeats_rather_than_firing_once``, which asserts
        ``elapsed_s`` rises across the park. Citing only the count test here
        was itself wrong — it cannot observe ``elapsed_s`` at all, so a
        refactor that returned ``_park_started_at`` to a local while leaving
        the throttle instance-scoped would have left every assertion green
        while reporting 0.0 forever.

        AN ABANDONED PARK MUST NOT POISON THE NEXT ONE. ``before_invoke``
        clears the pair when it finally serves a lease — the moment the park
        genuinely ends — so ``elapsed_s`` measures how long the pool has been
        unable to serve ANYONE. But a parked caller is routinely CANCELLED
        instead (callers wrap this in ``asyncio.wait_for``), which reaches
        neither that clear nor any other. Left set, the timestamps make the
        next, unrelated park report an ``elapsed_s`` measured from a park
        that ended long ago, and suppress its first heartbeat for up to a
        full interval — both of them precisely the failures this helper
        exists to fix. So the clock is cleared on the way out of an abandoned
        park too, and of one that reached its deadline, guarded by
        ``_park_waiters`` so a departing waiter cannot reset a park its
        siblings are still inside. The staleness check at
        ENTRY is the backstop for the residue no local handler can see: a
        cancellation that lands at one of the caller's OTHER awaits, between
        two re-entries of this helper. Entry is also the only place it
        belongs — see the comment on the check itself.

        ``default=str`` on the dump is load-bearing, not decoration: it
        mirrors ``cli_invoke._check_cap_wait``, where a non-serialisable
        ``soonest_resets_at`` once raised ``TypeError`` out of
        ``json.dumps`` and aborted the caller
        (``test_cap_retry.py::test_cap_wait_log_survives_non_serializable_
        soonest_resets_at``). Here the blast radius would be worse — the
        raise would escape ``before_invoke`` itself, turning an
        observability line into a hard failure on the fleet's hottest path.
        """
        self._park_waiters += 1
        try:
            if (
                self._park_last_logged_at is not None
                and time.monotonic() - self._park_last_logged_at
                > 2 * _ALL_CAPPED_PARK_LOG_INTERVAL_SECS
            ):
                # Stale clock. A LIVE park logs every interval, so a gap of
                # more than two means the park that set these timestamps was
                # abandoned somewhere the handler below cannot see — a
                # cancellation at one of the caller's other awaits, between two
                # re-entries of this helper. Reset rather than inherit:
                # inheriting reports an elapsed_s measured from a park that is
                # already over.
                #
                # CHECKED ONCE, AT ENTRY, NOT ON EVERY ITERATION. Stale
                # timestamps can only ever be INHERITED, so entry is the only
                # moment the check can detect anything: once the loop below is
                # running, this coroutine is itself the proof that the park is
                # live. Re-checking per iteration added no detection power and
                # cost correctness — it compares a wall-clock gap against a
                # margin of two intervals, which one slow iteration can exceed
                # whenever the interval is small (tests shrink it to
                # milliseconds), resetting a LIVE park's clock and sending
                # elapsed_s backwards mid-park. Measured: under a loaded
                # 8-worker xdist run at a 0.02s interval, a single >0.04s
                # scheduling hiccup dropped elapsed_s from 0.2 back to 0.0.
                self._park_started_at = None
                self._park_last_logged_at = None
            while not self._open.is_set():
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    self._release_park_clock()
                    return
                if self._park_started_at is None:
                    self._park_started_at = now
                if (
                    self._park_last_logged_at is None
                    or now - self._park_last_logged_at
                    >= _ALL_CAPPED_PARK_LOG_INTERVAL_SECS
                ):
                    logger.warning(
                        self._park_heartbeat('all_capped_park', now - self._park_started_at)
                    )
                    self._park_last_logged_at = now
                wait_for = _ALL_CAPPED_PARK_LOG_INTERVAL_SECS
                if deadline is not None:
                    wait_for = min(wait_for, deadline - now)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._open.wait(), timeout=wait_for)
        except BaseException:
            # Abandoned park: cancellation (the routine case — callers wrap
            # `before_invoke` in `asyncio.wait_for`) or an error out of the
            # wait. `BaseException` because CancelledError is not an
            # Exception, and it is re-raised untouched — this handler changes
            # nothing about control flow, only the clock.
            self._release_park_clock()
            raise
        finally:
            self._park_waiters -= 1

    def _park_heartbeat(self, event: str, elapsed_s: float, **extra: object) -> str:
        """A parked caller's heartbeat line: the pool snapshot, then *extra*."""
        return json.dumps(
            {
                'event': event,
                'elapsed_s': round(elapsed_s, 1),
                'account_count': self.account_count,
                'capped_accounts': list(self.capped_account_names),
                'auth_failed_accounts': list(self.auth_failed_account_names),
                'probe_in_flight_accounts': list(self.probe_in_flight_account_names),
                'soonest_open_at': (
                    self.soonest_resets_at.isoformat() if self.soonest_resets_at else None
                ),
                **extra,
            },
            default=str,
        )

    async def _wait_while_reserve_refuses(
        self,
        refused: ReserveRefusal,
        view: _ReserveView,
        source: WorkClassSource | None,
        scope: str | None,
        deadline: float | None,
    ) -> AccountLease | None:
        """Wait while the reserve, refused to this caller, is all it could have (PRD §6.3).

        One wait however often the caller is refused again: one
        ``reserve_wait_started`` and one ``reserve_wait_ended`` row, the latter
        naming its exit. Selection re-runs at the first of the wake Event, the
        release time, ``_RESERVE_WAIT_REPOLL_SECS`` and *deadline*. Exits: a
        lease (account_opened, released or admitted); None when the caller
        cannot be served here any more (:func:`wait_end_without_lease`), for
        ``before_invoke`` to take the scope or all-capped path;
        :class:`PoolFrozen` at the deadline; cancellation. It counts nothing
        toward a cap. *refused* and *view* are the entry pass's; each pass reads
        its own, so the heartbeat, the deadline's PoolFrozen and the rows name
        the release and class the last pass read, and the caller's class
        function runs only in selection.
        """
        started = time.monotonic()
        last_logged: float | None = None
        ended_by = ReserveWaitEnd.CANCELLED
        unclassified = source is None
        self._reserve_wait_count += 1
        try:
            self._fire_reserve_event(
                refused.account,
                ReserveEvent.WAIT_STARTED,
                wait_started_details(view.caller, refused, unclassified=unclassified),
            )
            while True:
                wake = self._reserve_wake_event()
                wake.clear()
                await self._refresh_capped_accounts()
                async with self._lock:
                    view = self._view_under(view.rule, source)
                    lease = self._select(scope=scope, exclude=None, view=view)
                if lease is not None:
                    ended_by = wait_end_for_lease(view.rule, lease.name, view.now)
                    return lease
                end = wait_end_without_lease(
                    view.rule,
                    self._open_account_names(),
                    (*self.capped_account_names, *self.auth_failed_account_names),
                    view.caller,
                    view.now,
                )
                if end is not None:
                    ended_by = end
                    return None
                refused = ReserveRefusal(view.rule.account, view.rule.release_at(view.now))
                time_left = _park_time_left(deadline)
                if time_left is not None and time_left <= 0:
                    ended_by = ReserveWaitEnd.DEADLINE
                    raise self._pool_frozen(None, refused)
                now = time.monotonic()
                if last_logged is None or now - last_logged >= _RESERVE_WAIT_LOG_INTERVAL_SECS:
                    logger.warning(
                        self._park_heartbeat(
                            'reserve_wait',
                            now - started,
                            reserve_account=refused.account,
                            release_at=refused.release_at.isoformat(),
                            kind=view.caller.kind.value,
                            tier=view.caller.tier,
                            task_id=view.caller.task_id,
                        )
                    )
                    last_logged = now
                until_release = (refused.release_at - view.now).total_seconds()
                sleep_for = min(_RESERVE_WAIT_REPOLL_SECS, until_release)
                if time_left is not None:
                    sleep_for = min(sleep_for, time_left)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(wake.wait(), timeout=sleep_for)
        finally:
            self._reserve_wait_count -= 1
            self._fire_reserve_event(
                refused.account,
                ReserveEvent.WAIT_ENDED,
                wait_ended_details(
                    view.caller,
                    refused,
                    unclassified=unclassified,
                    waited_secs=time.monotonic() - started,
                    ended_by=ended_by,
                ),
            )

    def _note_reserve_served(
        self, lease: AccountLease, source: WorkClassSource | None, cost_usd: float | None
    ) -> None:
        """Record a call on the reserve settling in its protected window (PRD §6.6)."""
        rule = self._active_reserve_config()
        if self._cost_store is None or rule is None or lease.name != rule.account:
            return
        if rule.in_release_window(self._reserve_now()):
            return
        self._fire_reserve_event(
            lease.name,
            ReserveEvent.SERVED,
            served_details(resolve_work_class(source), cost_usd=cost_usd),
        )

    def _reserve_wake_event(self) -> asyncio.Event:
        if self._reserve_wake is None:
            self._reserve_wake = asyncio.Event()
        return self._reserve_wake

    @property
    def reserve_waiters(self) -> int:
        """The number of callers in a reserve wait right now (PRD §6.3)."""
        return self._reserve_wait_count

    def _release_park_clock(self) -> None:
        """Clear the shared heartbeat clock as a parked caller leaves, unless a
        sibling is still parked: a frozen pool typically has many waiters, so
        an unguarded clear would restart a live park's elapsed_s every time
        any one of them left."""
        if self._park_waiters <= 1:
            self._park_started_at = None
            self._park_last_logged_at = None

    @contextlib.asynccontextmanager
    async def invoke_slot(
        self,
        scope: str | None = None,
        *,
        park: bool = True,
        max_wait_secs: float | None = None,
        work_class: WorkClassSource | None = None,
    ):
        """Acquire an account slot, releasing the probe lock on any exit path.

        *park* and *max_wait_secs* are forwarded to :meth:`before_invoke`: a
        spent park allowance raises :class:`PoolFrozen` out of the
        ``async with``, before any account is claimed.

        *work_class*, the caller's class for the allowance reserve, is forwarded
        to :meth:`before_invoke` when given, so a refused caller takes the
        reserve wait there and a spent allowance raises a :class:`PoolFrozen`
        naming the reserve.

        Yields an :class:`InvokeSlot` whose ``token`` and ``account_name``
        are ready to use.  On exit, if neither :meth:`~InvokeSlot.detect_cap_hit`
        (returning True) nor :meth:`~InvokeSlot.confirm` was called,
        ``release_probe_slot`` runs as a safety net.

        *scope* (PRD task β) is stored on the yielded slot (``slot.scope``) and
        forwarded by ``report`` / ``detect_cap_hit`` into the cap handlers so a
        scoped cap attributes to only this account's model-scope. It is now
        ALSO threaded into ``before_invoke(scope=scope)`` for scope-aware
        account *selection* (PRD task γ, task 2857): the yielded slot leases an
        account with headroom for this scope, skipping scope-capped ones.

        Usage::

            while True:
                async with gate.invoke_slot() as slot:
                    result = await run_agent(oauth_token=slot.token)
                    if not result.success and slot.detect_cap_hit(
                        result.stderr, result.output,
                    ):
                        continue   # probe settled by cap detection
                    slot.confirm(result.cost_usd)
                    break          # probe settled by confirm
                # any other exit path (continue, exception): auto-released
        """
        reserve_kwargs = {} if work_class is None else {'work_class': work_class}
        lease = await self.before_invoke(
            scope=scope, park=park, max_wait_secs=max_wait_secs, **reserve_kwargs,
        )
        slot = InvokeSlot(self, lease, scope=scope, work_class=work_class)
        try:
            yield slot
        finally:
            if not slot._settled:
                self.release_probe_slot(lease.token if lease is not None else None)

    def detect_cap_hit(
        self,
        stderr: str,
        result_text: str,
        backend: str = 'claude',
        oauth_token: str | None = None,
        scope: str | None = None,
    ) -> bool:
        """Scan stderr and result text for cap-hit patterns.

        Delegates to ``classify_invocation`` (task W4-beta consumer-rewire):
        builds a synthetic ``AgentResult`` from *stderr*/*result_text*
        (``success=False`` so the OK short-circuit never fires; a real
        ``api_error_status``/``timed_out`` is never available here, so those
        default to None/False and AuthFailed/ZeroOutputWedge can never be
        produced by this call) and classifies it with ``strict_confirm=True``
        — the detect_cap_hit regime, which demands the CAP_CONFIRM_KEYWORDS
        guard (see DD-2 on ``classify_invocation`` for the asymmetry with the
        ``_run_probe`` regime). CliLocalError now outranks CapHit/NearCap
        uniformly here, exactly as it already did at the cli_invoke layer
        (reify-3604).

        Callers offer it only results that FAILED
        (``shared/src/shared/cli_invoke.py::invoke_with_cap_retry``): a
        successful reply that merely quotes a banner would read as a cap here.

        Returns True if a cap-hit or near-cap pattern was detected **and** an
        account was successfully resolved and mutated.  Returns False both when
        no pattern matches and when a pattern matches but ``_resolve_account``
        returned None (e.g. explicit unknown token / config drift) — in that
        case no account state changed and the retry loop should not increment
        consecutive_cap_hits or trigger a cooldown, since before_invoke() would
        return the same token on the next iteration.

        *scope* (PRD task β) is forwarded verbatim to the cap/near-cap handler:
        when non-None it attributes the hit to only that account's model-scope
        (``acct.scope_caps``), leaving the account phase machine untouched; the
        cap-like-prefix breadcrumb path and the Failure return are scope-blind.
        """
        result = AgentResult(success=False, output=result_text, stderr=stderr)
        outcome = classify_invocation(result, strict_confirm=True, backend=backend)

        if isinstance(outcome, CapHit):
            return self._handle_cap_detected(
                outcome.reason,
                outcome.resets_at,
                oauth_token,
                scope=scope,
            )
        if isinstance(outcome, NearCap):
            return self._handle_near_cap_warning(outcome.reason, oauth_token, scope=scope)

        # Not a cap/near-cap verdict (Failure, or CliLocalError overriding a
        # cap-like prefix) — if a cap-like prefix IS present, emit a debug
        # breadcrumb so silent false-negatives leave a trace (e.g. stderr
        # truncation, Claude changes its message format, or a CLI-error
        # marker happened to co-occur with cap-like text). Kept as a direct
        # prefix scan since classify_invocation has no "breadcrumb-only" outcome.
        # Local import (rather than a module-top binding): keeps these two
        # names out of this module's own namespace so single-source-ownership
        # holds (see TestSingleSourceOwnership in test_invocation_outcome.py).
        from shared.invocation_outcome import CAP_HIT_PREFIXES, NEAR_CAP_PREFIXES

        combined_lower = f'{stderr}\n{result_text}'.lower()
        for prefix in (*CAP_HIT_PREFIXES, *NEAR_CAP_PREFIXES):
            if prefix.lower() in combined_lower:
                logger.debug(
                    'Cap-like prefix %r seen but no confirm keyword; ignoring',
                    prefix,
                )
                break  # first match is sufficient; avoid log spam

        return False

    def _scope_cap_for(self, acct: AccountState, scope: str) -> ScopeCap:
        """Lazily get-or-create the per-(account, model) cap overlay for *scope*.

        The scope substrate (task 2855 / PRD scope): ``acct.scope_caps`` starts
        empty and is populated on first scoped observation, so today's general
        (unscoped) paths stay byte-identical.
        """
        sc = acct.scope_caps.get(scope)
        if sc is None:
            sc = ScopeCap()
            acct.scope_caps[scope] = sc
        return sc

    def _scope_waiter(self, scope: str) -> asyncio.Event:
        """Get-or-create the per-scope wake ``asyncio.Event`` (S3 scope-wait).

        Lazily populates ``self._scope_waiters`` through a getattr-default read
        (mirroring the ``_probe_config_dirs`` / ``_shutting_down`` idiom) so a
        ``__new__``-built test fixture that never ran ``__init__`` still works.
        Only touched on scope-is-not-None paths, so every existing scope=None
        caller never allocates a waiter (S1 / B6 byte-equivalence).
        """
        waiters = getattr(self, '_scope_waiters', None)
        if waiters is None:
            waiters = self._scope_waiters = {}
        evt = waiters.get(scope)
        if evt is None:
            evt = waiters[scope] = asyncio.Event()
        return evt

    def _scope_last_account_map(self) -> dict[str, str]:
        """Get-or-create the per-scope last-selected-account map (task 2857 / γ).

        getattr-default read (mirroring ``_scope_waiter``) so a ``__new__``-built
        test fixture that never ran ``__init__`` still works. Only touched on
        scope-is-not-None paths, so the general failover path is byte-identical.
        """
        m = getattr(self, '_last_scope_account', None)
        if m is None:
            m = self._last_scope_account = {}
        return m

    def _scope_uncap_deadline(self, sc: ScopeCap) -> datetime | None:
        """The instant a scope cap becomes optimistically uncappable (S6).

        ``resets_at`` when the classifier parsed one, else the conservative
        fixed backoff ``capped_at + max_probe_interval_secs`` — the single
        deadline both the S6 sweep and the S3 wait consult (PRD open-Q2).
        ``capped_at`` is always stamped by β's scoped ``_handle_cap_detected``,
        so the deadline is computable whenever a scope cap is set; returns None
        only for a malformed cap carrying neither field.
        """
        if sc.resets_at is not None:
            return sc.resets_at
        if sc.capped_at is not None:
            return sc.capped_at + timedelta(seconds=self._config.max_probe_interval_secs)
        return None

    def _scope_capped_at(self, acct: AccountState, scope: str, now: datetime) -> bool:
        """True iff *acct* is scope-capped for *scope* with an uncap deadline
        still in the future at *now* — the authoritative admission predicate
        shared by ``before_invoke(scope=)`` selection and
        ``scope_capacity_snapshot`` (invariant S8).

        A scope cap that is absent, already uncapped, or past its deadline is
        NOT capping (the optimistic-uncap contract): such an account is admitted
        for the scope. A capped cap with no computable deadline (malformed —
        never produced by β) fails safe as still-capped.
        """
        sc = acct.scope_caps.get(scope)
        if sc is None or not sc.capped:
            return False
        deadline = self._scope_uncap_deadline(sc)
        if deadline is None:
            return True
        return now < deadline

    def _refresh_scope_capped(self, scope: str) -> bool:
        """Optimistically clear expired *scope* caps at selection time (S6).

        SYNCHRONOUS by design (contains no ``await``): a no-await sweep is
        atomic under asyncio's cooperative scheduler, so it cannot interleave
        with a concurrent scoped ``_handle_cap_detected`` and is safe to call
        outside ``self._lock`` — matching the module's short-critical-section
        discipline (``scope_caps`` mutations are already not lock-protected).
        Mirrors ``_refresh_capped_accounts`` one dimension down (per scope, not
        per account). Wakes the per-scope waiter (S3) whenever it uncaps
        anything so a concurrent scope-wait re-checks its select condition.

        Returns True iff at least one account's scope cap was cleared.
        """
        now = datetime.now(UTC)
        any_uncapped = False
        for acct in self._accounts:
            sc = acct.scope_caps.get(scope)
            if sc is None or not sc.capped:
                continue
            deadline = self._scope_uncap_deadline(sc)
            if deadline is not None and now >= deadline:
                sc.capped = False
                logger.info(
                    f'Account {acct.name}: scope {scope!r} uncap deadline passed '
                    f'— optimistically uncapping (S6)',
                )
                any_uncapped = True
        if any_uncapped:
            self._scope_waiter(scope).set()
        return any_uncapped

    def _soonest_scope_reset(self, scope: str) -> datetime | None:
        """Earliest scope uncap-deadline across accounts capped for *scope*.

        Mirrors ``soonest_resets_at`` for the scope dimension: the min
        ``_scope_uncap_deadline`` across accounts whose ``scope_caps[scope]`` is
        capped, or None when none is capped (or every capped one has no
        computable deadline). Consulted by the S3 scope-wait to bound its sleep.
        """
        deadlines: list[datetime] = []
        for acct in self._accounts:
            sc = acct.scope_caps.get(scope)
            if sc is None or not sc.capped:
                continue
            deadline = self._scope_uncap_deadline(sc)
            if deadline is not None:
                deadlines.append(deadline)
        return min(deadlines) if deadlines else None

    def scope_capacity_snapshot(self) -> dict[str, bool]:
        """Advisory per-scoped-model headroom snapshot (task γ, invariant S8).

        For each model in ``config.scoped_cap_models``, True iff AT LEAST ONE
        account has headroom for that scope, where headroom ==
        ``(not acct.capped and not acct.auth_failed) and not
        _scope_capped_at(acct, m, now)`` — the SAME admission
        ``before_invoke(scope=m)`` applies, so the resolver's advisory snapshot
        (threaded by δ) agrees with the gate's authoritative invoke-time
        predicate; a stale snapshot degrades to a scope-wait/failover rather
        than a wrong decision. Empty when ``scoped_cap_models`` is empty (the
        kill switch); each model False when no account is configured. Pure read
        — no sweep, no mutation (a read caller is never surprised by an
        optimistic-uncap side effect).
        """
        now = datetime.now(UTC)
        return {
            m: any(
                (not acct.capped and not acct.auth_failed)
                and not self._scope_capped_at(acct, m, now)
                for acct in self._accounts
            )
            for m in self._config.scoped_cap_models
        }

    def scope_status(self) -> dict[str, dict[str, dict]]:
        """Per-(account × scope) serialized cap state (task γ) for a future
        digest/dashboard panel (rendering out of scope here).

        Emits ``acct.name -> {model: {'capped', 'resets_at', 'near_cap',
        'capped_at'}}`` for every account with a NON-EMPTY ``scope_caps``;
        accounts that have observed no scoped cap/near-cap are skipped, so the
        map reflects only genuinely-observed scope state (the lazy-population
        contract). Datetimes render as ISO strings (JSON-ready); None passes
        through as None. Pure read — no sweep, no mutation.
        """
        return {
            acct.name: {
                model: {
                    'capped': sc.capped,
                    'resets_at': sc.resets_at.isoformat() if sc.resets_at else None,
                    'near_cap': sc.near_cap,
                    'capped_at': sc.capped_at.isoformat() if sc.capped_at else None,
                }
                for model, sc in acct.scope_caps.items()
            }
            for acct in self._accounts
            if acct.scope_caps
        }

    def _handle_cap_detected(
        self,
        reason: str,
        resets_at: datetime | None,
        oauth_token: str | None,
        scope: str | None = None,
    ) -> bool:
        """Mark the matching account as capped.

        Returns True if an account was resolved and mutated; False if
        ``_resolve_account`` returned None (unknown token / all capped).

        *scope* (PRD task β, invariant S5): when non-None (a scoped-cap model,
        e.g. ``claude-fable-5``), the cap is attributed to ONLY this account's
        model-scope — ``acct.scope_caps[scope]`` is flagged capped and the
        account-level phase machine is left untouched, so the account keeps
        serving general work. Attribution is by invoked model (PRD decision 2),
        never by cap-message text. ``scope=None`` (the general scope) is
        byte-identical to today: the account transitions to CAPPED via
        ``_transition``.
        """
        acct = self._resolve_account(oauth_token)
        if acct is None:
            logger.warning(f'Cap detected but no matching account: {reason}')
            return False

        if scope is not None:
            # Scoped (per-model) cap overlay — invariant S5: cap ONLY this
            # account's model-scope, leaving the account-level phase machine
            # untouched. _transition is both the sole phase writer AND the
            # account-level cap_hit event site, so the scoped path deliberately
            # bypasses it and fires its own cap_hit event (scope detail added)
            # to preserve observability without transitioning the account.
            # Consequence (task 4096): because this branch takes NO phase
            # transition, a caller holding a PROBE_IN_FLIGHT claim owns
            # releasing it — this handler will not do it for them (see
            # InvokeSlot.report / InvokeSlot.detect_cap_hit).
            # resets_at is the value the generic classifier already parsed
            # (decision 2); an unknown (None) is stored verbatim — the
            # None-backoff policy is γ's (task 2857).
            sc = self._scope_cap_for(acct, scope)
            sc.capped = True
            sc.resets_at = resets_at
            sc.capped_at = datetime.now(UTC)
            logger.warning(f'Account {acct.name} scope {scope!r} CAPPED: {reason}')
            if self._cost_store:
                details: dict[str, str] = {'reason': reason, 'scope': scope}
                if resets_at is not None:
                    details['resets_at'] = resets_at.isoformat()
                self._fire_cost_event(acct.name, 'cap_hit', json.dumps(details))
            return True

        # resets_at is refreshed unconditionally (even on a same-phase repeat
        # detection) — it feeds the resume-probe backoff target and
        # _refresh_capped_accounts, independent of whether a phase edge fires.
        acct.resets_at = resets_at
        logger.warning(f'Account {acct.name} CAPPED: {reason}')
        self._note_reserve_drift(acct, resets_at)
        if acct.phase != AccountPhase.CAPPED:
            # _transition owns: the phase write, near_cap clear, the
            # centralized _open recompute, cancelling/starting the
            # opposite/matching background task, the cap_hit cost event, and
            # gate-level pause bookkeeping. A same-phase repeat call (already
            # CAPPED) is a pure no-op here — the old inline mutations had no
            # legality concept and would silently re-run every field write
            # and re-fire the cost event on every repeat detection.
            self._transition(acct, AccountPhase.CAPPED, resets_at=resets_at, reason=reason)
        return True

    def _note_reserve_drift(self, acct: AccountState, resets_at: datetime | None) -> None:
        """Record a reserve cap banner whose reset drifted from the configured one (PRD §6.2 inv. 5).

        Account-level caps only: a scoped banner reports its model's own limit, not the account's
        weekly reset. Recorded at most once per configured reset; the calendar never moves.
        """
        rule = self._active_reserve_config()
        if rule is None or resets_at is None or acct.name != rule.account:
            return
        drift = schedule_drift(rule, resets_at)
        if drift is None or drift.configured_reset == self._reserve_drift_noted_for:
            return
        self._reserve_drift_noted_for = drift.configured_reset
        self._fire_reserve_event(
            acct.name,
            ReserveEvent.SCHEDULE_DRIFT,
            {
                'configured_reset': drift.configured_reset.isoformat(),
                'observed_reset': drift.observed_reset.isoformat(),
            },
        )

    def _handle_near_cap_warning(
        self,
        reason: str,
        oauth_token: str | None,
        scope: str | None = None,
    ) -> bool:
        """Record a near-cap warning without blocking the account.

        Returns True if an account was resolved and mutated; False if
        ``_resolve_account`` returned None (unknown token / all capped).

        *scope* (PRD task β, invariant S5): when non-None, the warning is
        annotated on ONLY this account's model-scope (``acct.scope_caps[scope]``)
        and the account-level ``near_cap`` flag stays untouched. ``scope=None``
        is byte-identical to today (sets ``acct.near_cap``).
        """
        acct = self._resolve_account(oauth_token)
        if acct is None:
            logger.warning(f'Near-cap warning but no matching account: {reason}')
            return False

        if scope is not None:
            # Scoped near-cap overlay (invariant S5): annotate only this
            # account's model-scope; the account-level near_cap flag is left put.
            sc = self._scope_cap_for(acct, scope)
            sc.near_cap = True
            logger.warning(f'Account {acct.name} scope {scope!r} NEAR CAP: {reason}')
            if self._cost_store:
                self._fire_cost_event(
                    acct.name,
                    'near_cap',
                    json.dumps({'reason': reason, 'scope': scope}),
                )
            return True

        acct.near_cap = True
        logger.warning(f'Account {acct.name} NEAR CAP: {reason}')
        if self._cost_store:
            self._fire_cost_event(acct.name, 'near_cap', json.dumps({'reason': reason}))
        return True

    def _handle_auth_failure(
        self,
        reason: str,
        oauth_token: str | None,
    ) -> bool:
        """Mark the matching account as auth_failed.

        Returns True if an account was resolved and mutated; False if
        ``_resolve_account`` returned None (unknown token).

        Auth failure is distinct from a usage cap: it indicates the OAuth
        token is no longer accepted (403/401), typically because org access
        was revoked or the token expired. The account is skipped by
        ``before_invoke`` until an explicit re-probe succeeds — usually
        after the operator updates the token in ``.env`` and sends SIGHUP,
        or after ``auth_reprobe_secs`` elapses.

        No-ops (returns True without transitioning) when the account is
        already CAPPED — CAPPED takes precedence over AUTH_FAILED by design;
        see the "Phase precedence" note in :class:`UsageGate`'s docstring
        for the full recovery-semantics writeup and its known gap.
        """
        acct = self._resolve_account(oauth_token)
        if acct is None:
            logger.warning(f'Auth failure but no matching account: {reason}')
            return False

        logger.warning(f'Account {acct.name} AUTH-FAILED: {reason}')
        if acct.phase not in (AccountPhase.AUTH_FAILED, AccountPhase.CAPPED):
            # Serves a 401/403 whose restored response-body snippet (task 4042)
            # carries a genuine "resets ..." phrase — parse and persist it so
            # the dashboard can surface a reset ETA without re-parsing reason
            # strings downstream. Skip entirely when there's no "resets" hint at
            # all (true 401/403 token revocation).
            #
            # An UNPARSEABLE "resets" hint must persist NOTHING: whatever is
            # stored here, dashboard/src/dashboard/data/costs.py::_extract_resets_at
            # surfaces verbatim as a real recovery ETA, so a fabricated value
            # would put an invented recovery time on a revoked token. The parser
            # returns None instead (PRD 7.1.a — an unknown reset time must be
            # reported as explicitly unknown, never fabricated; the invariant is
            # stated at invocation_outcome.py's _parse_resets_at).
            #
            # (The old comment here justified the branch by "HTTP 429 ... routed
            # through _handle_auth_failure", which was stale: classify_invocation
            # narrows AuthFailed to {401, 403} and routes 429 to CapHit.)
            resets_at = _parse_resets_at_strict(reason) if 'resets' in reason.lower() else None
            # _transition owns: the phase write, near_cap clear, the
            # centralized _open recompute, cancelling/starting the
            # opposite/matching background task, the auth_failed cost event,
            # and gate-level pause bookkeeping. A same-phase repeat call
            # (already AUTH_FAILED) is a pure no-op here.
            self._transition(acct, AccountPhase.AUTH_FAILED, resets_at=resets_at, reason=reason)
        # else: already AUTH_FAILED (no-op repeat) OR already CAPPED —
        # CAPPED->AUTH_FAILED is not a legal edge (_LEGAL_TRANSITIONS[CAPPED]
        # == {PROBING}), so demoting a time-bounded cap to an operator-gated
        # auth_failed would raise IllegalTransitionError. A concurrent
        # sibling task can cap this account (via _handle_cap_detected) after
        # before_invoke already handed it out AVAILABLE; when the in-flight
        # caller's request then fails with a 403, the cap already makes the
        # account unavailable and self-recovers via resets_at/resume-probe,
        # which takes precedence over auth_failed. Return True unconditionally
        # (below) regardless of which branch ran so cli_invoke.py's
        # invoke_slot() still settles the slot and fails over.
        return True

    def _start_auth_reprobe(self, acct: AccountState) -> None:
        """Schedule a background re-probe loop for an auth_failed account,
        unless the config opts out (``auth_reprobe_enabled=False``)."""
        # getattr default: some test fixtures construct UsageGate via
        # __new__ (bypassing __init__) and predate this field.
        if getattr(self, '_shutting_down', False):
            return
        if not self._config.auth_reprobe_enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if acct.auth_reprobe_task is None or acct.auth_reprobe_task.done():
            acct.auth_reprobe_task = loop.create_task(
                self._auth_reprobe_loop(acct),
                name=f'usage-gate-auth-reprobe-{acct.name}',
            )

    async def _auth_reprobe_loop(self, acct: AccountState) -> None:
        """Periodically re-probe an auth_failed account.

        Sleeps ``auth_reprobe_secs`` between attempts; each attempt reloads
        ``.env`` and re-reads ``os.environ`` before issuing a minimal CLI
        call. On success (probe returns True), clears ``auth_failed`` and
        re-opens the gate. On failure, keeps waiting for the next cycle.
        """
        interval = max(1, self._config.auth_reprobe_secs)
        while acct.auth_failed:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                return
            if not acct.auth_failed:
                return
            try:
                await self._reprobe_account(acct)
            except Exception:
                logger.warning(
                    f'Account {acct.name}: auth re-probe raised — retrying after interval',
                    exc_info=True,
                )

    async def _reprobe_account(self, acct: AccountState) -> None:
        """Reload env, refresh the account token, and probe once.

        Three outcomes, not two:

        - probe ran and SUCCEEDED: clear ``auth_failed`` + ``auth_failed_at``
          and reopen the global gate;
        - probe ran and FAILED: leave ``auth_failed`` set; caller retries;
        - probe could not be SPAWNED (``ProbeSpawnError``, task 4512): a host
          fault, carrying no evidence about this token at all. Recorded on the
          gate's shared spawn-fault accounting and the account left
          ``AUTH_FAILED``.

        Calls for one account run one at a time (``acct.reprobe_lock``): a
        caller that arrives mid-probe waits, then probes with the env as it
        is by then.
        """
        async with acct.reprobe_lock:
            load_dotenv(override=True)
            token_env = self._token_env_for(acct)
            if token_env:
                fresh = os.environ.get(token_env)
                if fresh and fresh != acct.token:
                    logger.info(f'Account {acct.name}: env token changed — refreshing')
                    acct.token = fresh

            logger.info(f'Account {acct.name}: firing auth re-probe')
            try:
                ok = await self._run_probe(acct)
            except ProbeSpawnError as exc:
                # The probe could not be spawned — a host fault, not evidence
                # about this token. Record it and stay AUTH_FAILED: an account
                # we could not VERIFY must not be read as recovered.
                #
                # Caught HERE rather than left to _auth_reprobe_loop's broad
                # `except Exception`, which would downgrade it to a WARNING
                # ('auth re-probe raised') and re-hide the one signal that says
                # this is not an auth problem. Returning early also skips the
                # 'auth re-probe failed — staying auth_failed' line below,
                # which asserts a probe that ran.
                self._note_probe_spawn_failure(acct, exc)
                return
            self._clear_probe_spawn_failures(acct)
            if ok:
                if acct.phase == AccountPhase.AUTH_FAILED:
                    # _transition owns: the phase write, clearing
                    # auth_failed_at, and the centralized _open recompute. A
                    # phase mismatch here (e.g. SIGHUP's fan-out reprobing an
                    # account that was never auth_failed) is a pure no-op —
                    # mirrors the idempotency guards on
                    # _handle_cap_detected/_handle_auth_failure. The old
                    # unconditional field writes + event fire re-ran (and
                    # re-fired 'auth_resumed') on every successful call
                    # regardless of the account's current phase.
                    self._transition(acct, AccountPhase.AVAILABLE)
                    logger.info(f'Account {acct.name} AUTH RESUMED (probe confirmed)')
                    if self._cost_store:
                        self._fire_cost_event(
                            acct.name,
                            'auth_resumed',
                            json.dumps({}),
                        )
            else:
                logger.info(
                    f'Account {acct.name}: auth re-probe failed — staying auth_failed',
                )

    def _token_env_for(self, acct: AccountState) -> str | None:
        """Look up the env-var name that sourced *acct*'s token."""
        for cfg in self._config.accounts:
            if cfg.name == acct.name:
                return cfg.oauth_token_env
        return None

    def register_signal_handlers(self) -> None:
        """Install a SIGHUP handler that triggers a token-reload + reprobe.

        Idempotent: safe to call multiple times. Tracks installation via
        ``self._sighup_handler_installed`` so a second call is a no-op.

        Uses ``loop.add_signal_handler`` to avoid the pitfalls of
        ``signal.signal`` inside asyncio (interrupting asyncio internals at
        arbitrary bytecode). When no event loop is running (e.g. when the
        gate is constructed before ``asyncio.run()``), this returns silently
        with a debug breadcrumb; callers that need the handler must invoke
        this method again from inside the loop.
        """
        if self._sighup_handler_installed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.debug(
                'SIGHUP handler deferred: no running event loop at __init__; '
                'callers must invoke register_signal_handlers() inside the loop',
            )
            return
        try:
            loop.add_signal_handler(signal.SIGHUP, self._on_sighup)
        except (NotImplementedError, ValueError):
            # NotImplementedError: Windows. ValueError: not main thread.
            logger.debug('SIGHUP handler not installed (unsupported on this platform/thread)')
            return
        self._sighup_handler_installed = True
        logger.info('SIGHUP handler installed for usage gate token reload')

    def _on_sighup(self) -> None:
        """Signal-handler entry point — schedules the async reprobe trigger."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            self._on_sighup_async(),
            name='usage-gate-sighup-reprobe',
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _on_sighup_async(self) -> None:
        """Reload tokens + reset cap/auth state for ALL accounts, then probe.

        Treats SIGHUP as an operator-driven "refresh everything" signal:
        - reload .env (override existing env vars)
        - refresh each account's token from its env var if it changed
        - force every account except an AUTH_FAILED one to AVAILABLE; an
          AUTH_FAILED account stays blocked until its probe confirms the token
        - reopen the global gate
        - fire a probe per account in parallel
        - clear the pause reason once the pool is no longer paused

        ``cumulative_cost`` is intentionally NOT reset — it is a budget
        counter, unrelated to token state.
        """
        load_dotenv(override=True)
        for acct in self._accounts:
            token_env = self._token_env_for(acct)
            if token_env:
                fresh = os.environ.get(token_env)
                if fresh and fresh != acct.token:
                    logger.info(f'SIGHUP: account {acct.name} env token changed — refreshing')
                    acct.token = fresh
            # _transition owns: the phase write, cancelling any in-flight
            # resume/auth-reprobe task, probe_count/resets_at reset,
            # pause-time consumption, auth_failed_at clearing, and the
            # centralized _open recompute. force=True is required because
            # CAPPED/AUTH_FAILED -> AVAILABLE is not a legal edge outside
            # this operator-driven hard reset.
            #
            # An AUTH_FAILED account is left to _reprobe_account, which
            # un-blocks it only on a probe that ran and succeeded (task 5946).
            if acct.phase != AccountPhase.AUTH_FAILED:
                self._transition(acct, AccountPhase.AVAILABLE, force=True)
        logger.info(f'SIGHUP: reloaded {len(self._accounts)} account(s); firing probes')
        await asyncio.gather(
            *(self._reprobe_account(a) for a in self._accounts),
            return_exceptions=True,
        )
        if not self.is_paused:
            self._paused_reason = ''

    def _find_account_by_token(self, token: str) -> AccountState | None:
        for acct in self._accounts:
            if acct.token == token:
                return acct
        return None

    def _resolve_account(self, oauth_token: str | None) -> AccountState | None:
        """Look up an account by token, with two distinct fallback paths.

        Paths:
        1. If ``oauth_token`` is provided and ``_find_account_by_token`` returns a
           match, that account is returned.
        2. If ``oauth_token`` is provided but *no* match is found (config drift),
           log a DEBUG breadcrumb and return ``None`` — no best-guess fallback
           applies.  The caller logs a WARNING ('no matching account') which is
           the primary user-visible signal; the debug log here avoids duplicate
           WARNING noise for a single event.
        3. If ``oauth_token`` is ``None`` (no identity signal at all), fall back to
           the first uncapped account in ``_accounts``.  Return ``None`` if all
           accounts are capped.

        The distinction matters because silently attributing cap state to an
        unrelated account (old path 2) is a worse failure mode than a logged
        warning with no action.
        """
        if oauth_token:
            acct = self._find_account_by_token(oauth_token)
            if acct is None:
                logger.debug(
                    'oauth_token provided but does not match any configured account;'
                    ' possible config drift'
                )
            return acct
        # oauth_token is None: no identity — use first-available fallback
        for a in self._accounts:
            if not a.capped and not a.auth_failed:
                return a
        return None

    def _start_account_resume_probe(self, acct: AccountState) -> None:
        """Start an async resume probe for a specific account."""
        # getattr default: some test fixtures construct UsageGate via
        # __new__ (bypassing __init__) and predate this field.
        if getattr(self, '_shutting_down', False):
            return
        if not self._config.wait_for_reset:
            return
        try:
            loop = asyncio.get_running_loop()
            if acct.resume_task is None or acct.resume_task.done():
                acct.resume_task = loop.create_task(
                    self._account_resume_probe_loop(acct),
                    name=f'usage-gate-resume-{acct.name}',
                )
        except RuntimeError:
            pass

    def _arm_probe_hold(self, acct: AccountState) -> None:
        """Bound the probe claim just taken on *acct*; see
        ``UsageCapConfig.probe_slot_hold_secs``.

        A loop-less ``try_lease`` caller arms nothing: its contract is one
        invocation at a time, so no second caller can starve.
        """
        if getattr(self, '_shutting_down', False):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._disarm_probe_hold(acct)
        acct.probe_hold_timer = loop.call_later(
            self._config.probe_slot_hold_secs,
            self._expire_probe_hold,
            acct,
            acct.generation,
        )

    def _disarm_probe_hold(self, acct: AccountState) -> None:
        if acct.probe_hold_timer is not None:
            acct.probe_hold_timer.cancel()
            acct.probe_hold_timer = None

    def _expire_probe_hold(self, acct: AccountState, claim_generation: int) -> None:
        acct.probe_hold_timer = None
        # The legacy AccountState boolean setters write `phase` without
        # `_transition`, so the claim this timer was armed for may be gone.
        if acct.phase != AccountPhase.PROBE_IN_FLIGHT or acct.generation != claim_generation:
            return
        logger.info(
            f'Account {acct.name}: probe slot held '
            f'{self._config.probe_slot_hold_secs:g}s with no cap verdict — '
            f'holder is being served; opening to all tasks',
        )
        self._transition(acct, AccountPhase.AVAILABLE, clear_near_cap=False)

    async def _write_cost_event(
        self,
        account_name: str,
        event_type: str,
        details: str,
    ) -> None:
        """Write a cost event to CostStore. Silently swallows errors (telemetry only)."""
        if self._cost_store is None:
            return
        try:
            await self._cost_store.save_account_event(
                account_name=account_name,
                event_type=event_type,
                project_id=self._project_id,
                run_id=self._run_id,
                details=details,
                created_at=datetime.now(UTC).isoformat(),
            )
        except Exception as exc:
            logger.warning('CostStore write failed for %s/%s: %s', account_name, event_type, exc)

    def attach_cost_store(self, store: CostStore) -> None:
        """Give the gate its event store after construction: the one way to do so.

        With a ``reserve:`` block in the accounts file it records ``reserve_config``
        there (PRD §6.6): the account, calendar and tiers of an active reserve, or
        an invalid one's reason under account name ``''``. The row goes through the
        fire-and-forget event writer, so call this on a running event loop. A store
        passed to the constructor records no ``reserve_config`` row.
        """
        self._cost_store = store
        reserve = self._reserve()
        if reserve is None:
            return
        account_name = reserve.config.account if isinstance(reserve, ActiveReserve) else ''
        self._fire_reserve_event(
            account_name, ReserveEvent.CONFIG, config_event_details(reserve, self._reserve_now())
        )

    def _fire_reserve_event(
        self, account_name: str, event: ReserveEvent, details: dict[str, object]
    ) -> None:
        self._fire_cost_event(account_name, event.value, json.dumps(details))

    def _fire_cost_event(
        self,
        account_name: str,
        event_type: str,
        details: str,
    ) -> None:
        """Fire-and-forget wrapper for _write_cost_event (for use in sync contexts)."""
        if self._cost_store is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning('No running event loop for cost event %s/%s', event_type, account_name)
            return
        coro = self._write_cost_event(account_name, event_type, details)
        try:
            task = loop.create_task(
                coro,
                name=f'cost-event-{event_type}-{account_name}',
            )
        except RuntimeError as exc:
            coro.close()
            logger.warning('Failed to schedule cost event %s/%s: %s', event_type, account_name, exc)
            return
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    # --- Probe-spawn infrastructure faults (task 4512) -------------------
    #
    # `shared` cannot import `escalation` — the dependency runs the other way
    # (see shared/mcp_markup_middleware.py:34-42) — so this gate cannot file
    # one itself. It does what its same-layer peer `ApiHealthGate` does
    # instead: EXPOSE the condition (`probe_infra_fault`, the analogue of
    # `ApiHealthGate.is_degraded`) plus CostStore rows as forensics, and leave
    # the escalation lifecycle to a downstream consumer that may legally
    # import `escalation`.

    @property
    def probe_infra_fault(self) -> str | None:
        """Latched description of an infrastructure fault preventing probes
        from running at all, or None when probes can spawn.

        NOT a usage cap: no amount of waiting clears it — an operator must fix
        the host. That distinction is the whole point of the field, so a
        consumer reading it may treat it as an actionable, non-self-healing
        condition.
        """
        return getattr(self, '_probe_infra_fault', None)

    def _note_probe_spawn_failure(self, acct: AccountState, exc: ProbeSpawnError) -> None:
        """Record that a probe for *acct* could not be spawned.

        Loud immediately, latched only at the threshold. Every fault is an
        ERROR the moment it happens, so a transient one is never silent; the
        latch is the durable "an operator must fix this host" claim, and
        staking that on a single failure would flap.

        The COUNT, unlike the log line, is only kept for an account that is
        still in a probing phase — see the guard below.
        """
        # Task 4512 review fix: the accumulate side is narrowed to the same
        # set as the clear-side vote in `_reset_probe_spawn_failures`, and for
        # the same reason. `probe_spawn_failures` counts CONSECUTIVE spawn
        # failures, and only CAPPED/AUTH_FAILED accounts spawn probes on a
        # cadence (`_account_resume_probe_loop` / `_auth_reprobe_loop`), so
        # only they can ever produce the probe that zeroes the count again.
        #
        # `_on_sighup_async` is the path that proved it: it force-resets every
        # account except an AUTH_FAILED one to AVAILABLE (which zeroes the
        # counter via `_transition`) and only THEN fans out `_reprobe_account`
        # over all of them. On a
        # broken host that left every AVAILABLE account holding a count of 1
        # that nothing would ever clear — `_transition`'s reset fires on
        # LEAVING the blocked set, and AVAILABLE -> CAPPED is an ENTRY — so a
        # later, genuine outage latched after only _SPAWN_FAULT_THRESHOLD - 1
        # real consecutive failures. That is the stale-counter defect
        # `TestStaleSpawnFailureCounter` exists to prevent, in miniature.
        #
        # Narrowing here rather than adding an entry-side reset in
        # `_transition` keeps ONE rule ("the count is a probing-phase
        # quantity") instead of two compensating ones, and holds for a
        # non-probing account that never re-enters the blocked set at all.
        # The fault itself is still reported at ERROR either way: it is the
        # COUNT, not the fault, that is meaningless for an account with no
        # probe loop to clear it.
        if not (acct.capped or acct.auth_failed):
            logger.error(
                'Account %s: probe could not be spawned: binary %r — %s. '
                'This is an INFRASTRUCTURE FAULT, not a usage cap. NOT '
                'counted toward the fault latch: the account is %s, which '
                'runs no probe loop, so it could never produce the probe '
                'that clears the count.',
                acct.name,
                exc.binary,
                exc.cause,
                acct.phase.value,
            )
            return

        acct.probe_spawn_failures += 1
        logger.error(
            'Account %s: probe could not be spawned (%d consecutive): '
            'binary %r — %s. This is an INFRASTRUCTURE FAULT, not a usage '
            'cap: the probe never ran, so nothing is known about this '
            "account's capacity.",
            acct.name,
            acct.probe_spawn_failures,
            exc.binary,
            exc.cause,
        )

        # getattr, not a bare read: gates built via `UsageGate.__new__` (see
        # orchestrator/tests/_orch_helpers.py) assign their fields by hand and
        # never learn about ones added later. Same idiom as `_shutting_down`.
        latching = (
            acct.probe_spawn_failures >= _SPAWN_FAULT_THRESHOLD
            and getattr(self, '_probe_infra_fault', None) is None
        )
        if latching:
            self._probe_infra_fault = (
                f'probe binary {exc.binary!r} could not be spawned '
                f'({exc.cause}) — {acct.probe_spawn_failures} consecutive '
                f'failures on account {acct.name}'
            )
            logger.error(
                'UsageGate marked UNHEALTHY: probes cannot run — %s. '
                'Capped accounts cannot be verified and will not resume '
                'until this is fixed.',
                self._probe_infra_fault,
            )
            # A NEW event_type in this gate's vocabulary, joining cap_hit,
            # near_cap, auth_failed, auth_resumed, resumed, failover and
            # lease_stale. Deliberately distinct from cap_hit: a host fault
            # recorded as cap telemetry is the same "indistinguishable from a
            # real cap" defect this task removes, just at the data layer —
            # cap dashboards and cap-history queries would absorb it as load.
            # Additive for existing readers:
            # dashboard/.../cap_history.py filters event_type IN
            # ('cap_hit','resumed') and so is unaffected.
            self._fire_cost_event(
                acct.name,
                'probe_infra_fault',
                json.dumps({
                    'binary': exc.binary,
                    'cause': str(exc.cause),
                    'consecutive': acct.probe_spawn_failures,
                }),
            )

    def _clear_probe_spawn_failures(self, acct: AccountState) -> None:
        """Record that a probe for *acct* actually RAN, whatever its verdict.

        Recovery is proof-based, never time-based: a probe that returned at
        all proves the binary is resolvable again. The latch clears only once
        no account that STILL SPAWNS PROBES has a pending run of failures, so
        a fleet-wide fault that has healed on one account of six stays
        reported until the rest confirm it too.
        """
        self._reset_probe_spawn_failures(acct, reason='a probe spawned successfully')

    def _reset_probe_spawn_failures(self, acct: AccountState, *, reason: str) -> None:
        """Zero *acct*'s consecutive spawn-failure count and re-evaluate the latch.

        The shared core behind both ways a pending run of failures can END:

        - a probe for *acct* actually RAN (:meth:`_clear_probe_spawn_failures`)
          — positive proof the binary is resolvable again; or
        - *acct* LEFT the probing phases (:meth:`_transition`) — after which it
          can never produce that proof, because only CAPPED/AUTH_FAILED
          accounts spawn probes at all.

        Both must re-evaluate the latch rather than merely zero the field: a
        count the gate has just declared meaningless would otherwise keep
        reporting the gate UNHEALTHY forever (task 4512 review).

        The zeroing deliberately precedes the re-evaluation, so the account
        being reset never vetoes its own clear.
        """
        acct.probe_spawn_failures = 0
        if any(a.probe_spawn_failures for a in self._accounts if a.capped or a.auth_failed):
            # Only CAPPED/AUTH_FAILED accounts spawn probes
            # (_account_resume_probe_loop and _reprobe_account respectively),
            # so only they can still produce the evidence that would clear
            # their own counter. An account outside that set holding a
            # non-zero count is by definition stale — it will never probe
            # again to zero it — and letting it vote here is what made the
            # latch unclearable (task 4512 review). The property's contract
            # is "None whenever probes CAN spawn", and a non-probing account
            # says nothing about that.
            return
        if getattr(self, '_probe_infra_fault', None) is not None:
            logger.info(
                'UsageGate probe infrastructure fault CLEARED for account %s: %s',
                acct.name,
                reason,
            )
        self._probe_infra_fault = None

    async def _refresh_capped_accounts(self) -> bool:
        """Check reset times for all capped accounts. Return True if any uncapped."""
        now = datetime.now(UTC)
        any_uncapped = False
        for acct in self._accounts:
            if not acct.capped:
                continue
            if acct.resets_at is not None and now >= acct.resets_at:
                logger.info(f'Account {acct.name}: reset time passed — uncapping (probing)')
                # _transition owns: the phase write, near_cap clear, probe_count
                # reset, pause-time consumption into _total_pause_secs, and the
                # centralized _open recompute (gate: one task confirms before
                # opening to all — PROBING, not AVAILABLE).
                self._transition(acct, AccountPhase.PROBING)
                any_uncapped = True

        return any_uncapped

    def on_agent_complete(self, cost: float) -> None:
        """Accumulate cost for session budget tracking."""
        self._cumulative_cost += cost

    async def _account_resume_probe_loop(self, acct: AccountState) -> None:
        """Repeatedly probe an account until it uncaps.

        Uses exponential backoff: ``probe_interval_secs * 2^probe_count``,
        capped at ``max_probe_interval_secs``.  The sleep duration is also
        bounded by the time remaining until ``resets_at``.

        Fires a minimal Claude invocation (haiku, 1 turn) to verify the
        account actually has capacity.  Only uncaps the account on success.
        """
        # Set once the last probe could not be SPAWNED (task 4512). Starts
        # False because the first iteration has no evidence either way: at
        # that instant a host fault and a genuine cap are indistinguishable,
        # so it must take the cap path — the same one a real cap takes.
        spawn_faulted = False

        while acct.capped:
            base = self._config.probe_interval_secs
            ceiling = self._config.max_probe_interval_secs
            interval = min(base * (2**acct.probe_count), ceiling)

            if spawn_faulted:
                # The last probe could not be spawned at all. That is a host
                # fault, not a cap: this account's real reset time is UNKNOWN
                # and must not be invented. Retry at the plain backoff cadence
                # so recovery is noticed once the binary is resolvable again,
                # but report no countdown and write no resets_at. The account
                # stays CAPPED — we could not verify capacity, and a real
                # invocation would die at the same missing binary anyway.
                sleep_for = interval
                logger.info(
                    'Account %s: probe could not be spawned — retrying in '
                    '%.0fs (reset time unknown; NOT a usage cap)',
                    acct.name, sleep_for,
                )
            else:
                # --- unchanged cap path -------------------------------------
                target = acct.resets_at
                if target is None:
                    target = datetime.now(UTC) + timedelta(hours=1)
                    logger.warning(f'Account {acct.name}: no resets_at — defaulting to 1h')

                remaining = max(0, (target - datetime.now(UTC)).total_seconds())
                sleep_for = min(interval, remaining) if remaining > 0 else 0

                if sleep_for > 0:
                    logger.info(
                        f'Account {acct.name}: sleeping {sleep_for:.0f}s '
                        f'(probe #{acct.probe_count + 1}, resets in {remaining:.0f}s)',
                    )

            if sleep_for > 0:
                try:
                    await asyncio.sleep(sleep_for)
                except asyncio.CancelledError:
                    return

            # _refresh_capped_accounts may have already uncapped this account
            if not acct.capped:
                return

            acct.probe_count += 1
            logger.info(
                f'Account {acct.name}: firing probe #{acct.probe_count}',
            )

            try:
                ok = await self._run_probe(acct)
            except ProbeSpawnError as exc:
                # probe_count was already incremented above, deliberately: the
                # retry cadence must keep backing off toward the ceiling
                # rather than hot-spinning on a missing binary. What this
                # branch removes is only the FABRICATED reset time.
                spawn_faulted = True
                self._note_probe_spawn_failure(acct, exc)
                continue

            spawn_faulted = False
            self._clear_probe_spawn_failures(acct)

            if ok:
                # _refresh_capped_accounts runs from before_invoke OUTSIDE
                # self._lock and targets the same resets_at event, so it can win
                # the CAPPED->PROBING race while we awaited _run_probe above.
                # Only CAPPED->PROBING is a legal edge here, so a raced-away
                # phase (already PROBING/AVAILABLE/PROBE_IN_FLIGHT) makes the
                # success block a pure no-op — mirrors the auth-reprobe guard in
                # _reprobe_account. Without this guard _transition would raise
                # IllegalTransitionError inside this fire-and-forget task. The
                # confirmed probe still ends the loop either way (return below).
                if acct.phase == AccountPhase.CAPPED:
                    # Captured before _transition resets probe_count — the event
                    # label below reports the probe number that confirmed.
                    confirmed_probe_num = acct.probe_count
                    # _transition owns: the phase write (-> PROBING, gate: let one
                    # real task confirm first), near_cap clear, probe_count reset,
                    # pause-time consumption into _total_pause_secs, and the
                    # centralized _open recompute.
                    self._transition(acct, AccountPhase.PROBING)
                    logger.info(f'Account {acct.name} RESUMED (probe confirmed)')
                    if self._cost_store:
                        await self._write_cost_event(
                            acct.name,
                            'resumed',
                            json.dumps({'label': f'probe #{confirmed_probe_num} confirmed'}),
                        )
                return
            else:
                logger.info(
                    f'Account {acct.name}: probe #{acct.probe_count} failed — '
                    f'retrying after backoff',
                )

    async def _run_probe(self, acct: AccountState) -> bool:
        """Fire a minimal Claude invocation to test if *acct* has capacity.

        Returns ``True`` only when the CLI result proves the API served the
        request — a success result, or the local budget cap after real spend —
        and ``False`` otherwise.  The result is parsed once, by
        ``shared.cli_invoke.parse_claude_cli_output``, and that one parse feeds
        both the cap classification and the served check in
        ``_probe_verdict``.  Uses haiku to minimise cost (~$0.001 per probe).

        Raises:
            ProbeSpawnError: The probe could not be SPAWNED (task 4512) — the
                binary is missing, non-executable, or otherwise unstartable.
                A ``bool`` return always means the probe RAN, so ``False`` is
                real evidence the account is still blocked; the exception
                means no evidence was gathered at all. The return TYPE is
                deliberately left a ``bool`` rather than widened to a
                tri-state: ~60 call sites across three packages stub this
                method with ``AsyncMock(return_value=True/False)``, and a new
                enum member would silently compare unequal to those and be
                re-read as "still capped".
        """
        _PROBE_TIMEOUT = 30

        config_dir = self._config_dir_for(acct)
        config_dir.recreate_if_missing()

        cmd = [
            claude_binary_spec(),
            '--print',
            '--output-format',
            'json',
            '--model',
            'haiku',
            '--max-turns',
            '1',
            '--max-budget-usd',
            '0.01',
            '--permission-mode',
            'bypassPermissions',
            '--',
            'Say ok',
        ]

        env = agent_subprocess_env(os.environ)
        if acct.token is not None:
            env['CLAUDE_CODE_OAUTH_TOKEN'] = acct.token
        env['CLAUDE_CONFIG_DIR'] = str(config_dir.path)

        # The spawn is guarded SEPARATELY from the read (task 4512), and the
        # separation is structural rather than a matter of arm ordering.
        # On py3.13 `issubclass(TimeoutError, OSError)` is True and
        # `asyncio.TimeoutError is TimeoutError`, so an `except OSError` arm
        # sharing a try with `communicate()` — at ANY position ahead of the
        # existing `except TimeoutError` — would silently reclassify every
        # 30-second probe timeout as a missing-binary host fault. Keeping the
        # OSError arm on a try that cannot raise TimeoutError (no timeout is
        # applied to the spawn) means a later edit reshuffling handlers cannot
        # reintroduce that. It also gets a second case right for free: a
        # mid-read BrokenPipeError/ConnectionResetError is an OSError, but the
        # probe DID run, so it correctly keeps its `False` verdict below.
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            logger.error(
                'Account %s: probe binary %r could not be spawned: %s — '
                'INFRASTRUCTURE FAULT, not a usage cap',
                acct.name, cmd[0], exc,
            )
            raise ProbeSpawnError(cmd[0], exc) from exc
        except Exception as exc:
            # Deliberately NARROWER than the OSError arm above. Splitting the
            # try moved the spawn out from under the read's generic handler,
            # so this restores it — a non-OSError here is a caller-side bug or
            # a mocking accident, not evidence about the host, and must not
            # latch the gate unhealthy. asyncio.CancelledError is a
            # BaseException and so still propagates past this, keeping the
            # shutdown-drain contract intact.
            logger.warning(f'Account {acct.name}: probe error: {exc}')
            return False

        # Capture pgid at spawn (pgid == pid under start_new_session).
        pgid = proc.pid
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=_PROBE_TIMEOUT,
            )
        except TimeoutError:
            logger.warning(f'Account {acct.name}: probe timed out')
            if proc is not None and pgid is not None:
                await terminate_process_group(proc, pgid, grace_secs=5.0)
            return False
        except asyncio.CancelledError:
            # Shutdown path: reap the subprocess and re-raise so the probe
            # task actually terminates. Swallowing the cancel would leave
            # usage_gate.shutdown() blocked waiting for this task forever.
            if proc is not None and pgid is not None:
                await terminate_process_group(proc, pgid, grace_secs=5.0)
            raise
        except Exception as exc:
            logger.warning(f'Account {acct.name}: probe error: {exc}')
            # Symmetric with the TimeoutError/CancelledError arms above (task
            # 4512 review). We are past the split try, so the spawn SUCCEEDED
            # and `claude` is live in its own session/process group
            # (start_new_session=True). A mid-read failure — BrokenPipeError,
            # ConnectionResetError, a decode error — would otherwise orphan
            # that group with nothing left to reap it. No `is not None` guard
            # is needed on proc/pgid: unlike before the split, both are
            # unconditionally bound by the time control reaches here.
            await terminate_process_group(proc, pgid, grace_secs=5.0)
            return False

        stdout_text = stdout_bytes.decode(errors='replace') if stdout_bytes else ''
        stderr_text = stderr_bytes.decode(errors='replace') if stderr_bytes else ''
        returncode = proc.returncode if proc.returncode is not None else 1
        result = parse_claude_cli_output(
            stdout=stdout_text, stderr=stderr_text, returncode=returncode,
        )
        return self._probe_verdict(acct, returncode, result)

    def _probe_verdict(self, acct: AccountState, returncode: int, result: AgentResult) -> bool:
        """Judge one finished probe of *acct* from its parsed CLI *result*.

        A cap message keeps the account blocked (demoting AUTH_FAILED to
        CAPPED); otherwise only positive evidence the API served the call
        returns True.
        """
        outcome = _classify_probe_result(result)
        if isinstance(outcome, (CapHit, NearCap)):
            logger.info(
                f'Account {acct.name}: probe got cap message: {outcome.reason}',
            )
            # Demote auth_failed → capped on cap-prefix: an auth_failed
            # account whose reprobe shows a cap-prefix is a 429
            # misclassification we correct in-flight via the single legal
            # AUTH_FAILED -> CAPPED edge (see _LEGAL_TRANSITIONS) rather than
            # leaving it on the longer-cadence auth-reprobe loop.
            if acct.phase == AccountPhase.AUTH_FAILED:
                resets_at = outcome.resets_at if isinstance(outcome, CapHit) else None
                reason = outcome.reason
                logger.warning(
                    f'Account {acct.name}: auth-reprobe saw cap '
                    f'message — demoting auth_failed → capped'
                )
                # Cancel + clear the stale auth-reprobe task now (the
                # current call IS that task; cancel() only takes
                # effect at its next suspension point, so the field
                # is cleared explicitly here rather than left to
                # settle asynchronously).
                if acct.auth_reprobe_task is not None and not acct.auth_reprobe_task.done():
                    acct.auth_reprobe_task.cancel()
                acct.auth_reprobe_task = None
                # resets_at is persisted here (mirrors
                # _handle_cap_detected) — _transition only threads
                # resets_at into the cap_hit cost-event details, it
                # does not write acct.resets_at itself.
                acct.resets_at = resets_at
                # _transition owns: the phase write, clearing
                # auth_failed_at, starting the account-resume probe
                # loop, the cap_hit cost event, and the centralized
                # _open recompute.
                self._transition(
                    acct,
                    AccountPhase.CAPPED,
                    resets_at=resets_at,
                    reason=reason,
                )
            return False

        # The probe's own $0.01 budget exhaustion means the API accepted the
        # request and consumed real tokens — the account has capacity. Cache
        # creation on a fresh session easily pushes total_cost past $0.01, so
        # this is a routine outcome, not a cap hit.
        if _probe_hit_local_budget_cap(result):
            logger.info(
                f'Account {acct.name}: probe hit local $0.01 budget '
                f'cap (API accepted request) — treating as success',
            )
            return True
        if _probe_succeeded(returncode, result):
            logger.info(f'Account {acct.name}: probe succeeded')
            return True
        logger.warning(
            'Account %s: probe did not succeed — exit %s, subtype=%r, '
            'api_error_status=%s, outcome=%s: %s — account stays blocked',
            acct.name,
            returncode,
            result.subtype,
            result.api_error_status,
            type(outcome).__name__,
            _probe_result_snippet(result),
        )
        return False

    async def shutdown(self) -> None:
        """Cancel all resume probe tasks and drain in-flight background cost-event tasks."""
        # Arm the B10 guard FIRST — before cancelling/draining anything —
        # so a _transition racing this teardown (e.g. a probe or cost-event
        # task completing concurrently) cannot start a new resume/reprobe
        # task via _start_account_resume_probe/_start_auth_reprobe, which
        # would otherwise leak a background task past shutdown.
        self._shutting_down = True
        for acct in self._accounts:
            self._disarm_probe_hold(acct)
            if acct.resume_task and not acct.resume_task.done():
                acct.resume_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await acct.resume_task
                acct.resume_task = None
            if acct.auth_reprobe_task and not acct.auth_reprobe_task.done():
                acct.auth_reprobe_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await acct.auth_reprobe_task
                acct.auth_reprobe_task = None

        for task in list(self._background_tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # Clean up every per-account probe dir, deduped by object identity so
        # the common single-account case (where the alias IS the sole dict
        # entry) still calls cleanup() exactly once. getattr defaults keep
        # this working on __new__-built fixtures that set only the alias.
        dirs = set(getattr(self, '_probe_config_dirs', {}).values())
        alias = getattr(self, '_probe_config_dir', None)
        if alias is not None:
            dirs.add(alias)
        for d in dirs:
            d.cleanup()

    @property
    def is_paused(self) -> bool:
        if not self._accounts:
            return False
        return all(a.capped or a.auth_failed for a in self._accounts)

    async def wait_for_open(self, timeout: float | None = None) -> bool:
        """Block until at least one account is available, or *timeout* elapses.

        Returns True if the gate opened (an account is available, or its reset
        time has passed), False if the timeout elapsed while still all-capped.

        Unlike :meth:`before_invoke`, this does not claim a probe slot or
        return a token — it is intended for callers that want to defer work
        until accounts uncap (e.g. the curator worker after a batch hit
        :class:`AllAccountsCappedException`) and then re-enter their normal
        invocation path. With ``timeout=None``, blocks indefinitely.

        Honours the same reset-time refresh as ``before_invoke``: if any
        account's ``resets_at`` has passed when this is called, returns
        immediately without sleeping.
        """
        if not self._accounts:
            # No-account mode behaves like permanently-open.
            return True
        # Cheap fast-path: check current state before claiming the lock.
        if not self.is_paused:
            return True
        # Give expired-reset accounts a chance to flip before we wait.
        if await self._refresh_capped_accounts():
            return True
        try:
            if timeout is None:
                await self._open.wait()
            else:
                await asyncio.wait_for(self._open.wait(), timeout=timeout)
        except TimeoutError:
            return False
        return True

    @property
    def paused_reason(self) -> str:
        return self._paused_reason

    @property
    def cumulative_cost(self) -> float:
        return self._cumulative_cost

    @property
    def total_pause_secs(self) -> float:
        if self._pause_started_at:
            return (
                self._total_pause_secs
                + (datetime.now(UTC) - self._pause_started_at).total_seconds()
            )
        return self._total_pause_secs

    @property
    def account_count(self) -> int:
        """Number of configured accounts."""
        return len(self._accounts)

    @property
    def account_names(self) -> tuple[str, ...]:
        """Names of every resolved account, whatever its phase, in roster
        (failover) order."""
        return tuple(acct.name for acct in self._accounts)

    @property
    def active_account_name(self) -> str | None:
        """Name of the first non-capped, non-auth-failed account, or None."""
        for acct in self._accounts:
            if not acct.capped and not acct.auth_failed:
                return acct.name
        return None

    @property
    def auth_failed_account_names(self) -> tuple[str, ...]:
        """Names of the accounts currently AUTH_FAILED, in roster order."""
        return tuple(acct.name for acct in self._accounts if acct.auth_failed)

    @property
    def probe_in_flight_account_names(self) -> tuple[str, ...]:
        """Names of the accounts whose probe claim awaits its holder's
        verdict, in roster order."""
        return tuple(acct.name for acct in self._accounts if acct.probe_in_flight)

    @property
    def capped_account_names(self) -> tuple[str, ...]:
        """Names of the accounts currently capped, in roster order."""
        return tuple(acct.name for acct in self._accounts if acct.capped)

    @property
    def soonest_resets_at(self) -> datetime | None:
        """Earliest ``resets_at`` across currently-capped accounts, or None if unknown.

        Returns None when no account is capped, or when every capped account
        has ``resets_at=None`` (i.e. the reset time is not yet known).
        """
        times = [
            acct.resets_at for acct in self._accounts if acct.capped and acct.resets_at is not None
        ]
        return min(times) if times else None

    def confirm_account_ok(self, oauth_token: str | None) -> None:
        """Clear near_cap and (if applicable) the probing gate after a successful invocation.

        Called by ``invoke_with_cap_retry`` when an invocation succeeds (no cap
        detected).  Two effects:

        1. **Always** clears any stale ``near_cap`` flag on the matched account.
        2. If ``probe_in_flight`` was set (a probe cycle was in progress), clears
           that flag, resets ``probe_count``, and opens the shared ``_open`` event
           so other tasks may use this account.
        """
        acct = self._find_account_by_token(oauth_token) if oauth_token else None
        if acct is None:
            return
        # A successful invocation clears any stale near_cap flag; it will be
        # re-set on the next near-cap warning if still applicable.
        acct.near_cap = False
        if acct.phase == AccountPhase.PROBE_IN_FLIGHT:
            logger.info(f'Account {acct.name}: probe confirmed OK — opening to all tasks')
            # _transition owns: the phase write, probe_count reset, and the
            # centralized _open recompute.
            self._transition(acct, AccountPhase.AVAILABLE)

    def release_probe_slot(self, oauth_token: str | None) -> None:
        """Release a probe claim taken by before_invoke() on any path that does
        not itself transition phase.

        Three callers, none of which the account's phase machine settles on its
        own (task 4096 widened this from exception-only):

        - **Exception** — the except handler of invoke_with_cap_retry /
          _invoke_with_session, when the invoke call raises (subprocess failure,
          CancelledError, etc.) before confirm_account_ok() or detect_cap_hit()
          can run; and ``invoke_slot()``'s ``__aexit__`` safety net.
        - **Scoped cap** — ``_handle_cap_detected``'s ``scope is not None``
          branch writes ``scope_caps[scope]`` and deliberately bypasses
          ``_transition`` (invariant S5), so the account-level claim is left for
          the caller: see ``InvokeSlot.report`` / ``InvokeSlot.detect_cap_hit``.
        - **Near-cap** — ``_handle_near_cap_warning`` is annotation-only in
          EITHER scope and never transitions phase.

        An UNSCOPED cap needs no call here (``_handle_cap_detected`` already
        transitioned the account to CAPPED), but the callers above make it
        unconditionally: the ``phase == PROBE_IN_FLIGHT`` guard below makes it a
        no-op, which is cheaper than re-deriving what the handler just did.

        Effects (only when probe_in_flight is True on the matched account):
        - Clears probe_in_flight
        - Resets probe_count to 0
        - Re-opens the shared _open event so other tasks may proceed

        Is a no-op when:
        - oauth_token is None (no-op; we cannot identify the account)
        - oauth_token is unknown (account not found)
        - probe_in_flight is False on the matched account (nothing to release)

        Does NOT touch near_cap or capped — those flags track cap status, which
        is orthogonal to why the probe claim is being handed back.
        """
        if not oauth_token:
            return
        acct = self._find_account_by_token(oauth_token)
        if acct is None:
            return
        if acct.phase == AccountPhase.PROBE_IN_FLIGHT:
            logger.info(
                f'Account {acct.name}: probe slot released — opening to all tasks',
            )
            # _transition owns: the phase write, probe_count reset, and the
            # centralized _open recompute. clear_near_cap=False preserves
            # this method's documented "does NOT touch near_cap" contract —
            # releasing the claim is orthogonal to cap status on every caller
            # (exception, scoped cap, near-cap).
            self._transition(acct, AccountPhase.AVAILABLE, clear_near_cap=False)

    def lease_is_current(self, lease: AccountLease) -> bool:
        """Whether ``lease`` still reflects the live state of its account (task W4-δ).

        Resolves the account by ``lease.name`` and compares its live
        ``generation`` against the snapshot captured in the lease. A
        mismatch — or the account no longer existing (e.g. removed on
        SIGHUP reload) — means the account has transitioned (or vanished)
        since the lease was taken, so the lease is stale.

        This is a pure detectability primitive: it makes no decision about
        what to do with a stale lease. Consumer task W4-ε's
        ``InvokeSlot.report()`` uses this to implement the Q4 log-and-proceed
        fail-safe policy.
        """
        acct = next((a for a in self._accounts if a.name == lease.name), None)
        return acct is not None and acct.generation == lease.generation

    @property
    def project_id(self) -> str | None:
        """Project identifier set by the harness at run start."""
        return self._project_id

    @project_id.setter
    def project_id(self, value: str | None) -> None:
        self._project_id = value

    @property
    def run_id(self) -> str | None:
        """Run identifier set by the harness at run start."""
        return self._run_id

    @run_id.setter
    def run_id(self, value: str | None) -> None:
        self._run_id = value


# --- Helpers ---


def _read_oauth_token() -> str | None:
    """Read the OAuth access token from ~/.claude/.credentials.json."""
    try:
        data = json.loads(CREDENTIALS_PATH.read_text())
        # The credentials file may have different structures
        # Try common patterns
        if isinstance(data, dict):
            # Direct token field
            if 'accessToken' in data:
                return data['accessToken']
            if 'access_token' in data:
                return data['access_token']
            # Nested under a provider key
            for _key, val in data.items():
                if isinstance(val, dict):
                    if 'accessToken' in val:
                        return val['accessToken']
                    if 'access_token' in val:
                        return val['access_token']
        return None
    except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
        logger.debug(f'Cannot read OAuth credentials: {e}')
        return None
