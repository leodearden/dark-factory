"""Shared Claude CLI invocation with cap-retry and structured output parsing."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Protocol, TypeGuard, TypeVar

from shared.claude_endpoint import ClaudeEndpoint
from shared.claude_executable import ClaudeLaunchSurface, claude_executable, override_var
from shared.cost_store import CapReason
from shared.proc_group import (
    snapshot_process_group,
    spawn_group_leader,
    terminate_process_group,
)
from shared.process_cost import ProcessCostBasis, derive_process_cost, next_resume_prior
from shared.secret_env import (
    AGENT_CREDENTIAL_VAR,
    AGENT_ENDPOINT_VARS,
    ENDPOINT_BASE_URL_VAR,
    agent_subprocess_env,
    is_secret_env_name,
)
from shared.spawn_temp_files import MCP_CONFIG_TEMP_NAME, SYSPROMPT_TEMP_NAME
from shared.vllm_bridge_route import BridgeSettings, bridge_upstream
from shared.watchdog_bounds import (
    KillRegime,
    WatchdogKill,
    render_kill_stderr,
    require_non_negative_bound,
)

# VllmBridge depends on aiohttp, which is not installed in every consumer
# environment (e.g. dashboard's venv).  Tolerate ImportError so that callers
# that never set ANTHROPIC_BASE_URL can still import shared.cli_invoke.
try:
    from shared.vllm_bridge import VllmBridge as _VllmBridgeRuntime
except ImportError:  # pragma: no cover - exercised only when aiohttp absent
    _VllmBridgeRuntime = None

if TYPE_CHECKING:
    from shared.account_reserve import WorkClassSource
    from shared.config_dir import TaskConfigDir
    from shared.cost_store import CostStore
    from shared.usage_gate import PoolFrozen, UsageGate
    from shared.vllm_bridge import VllmBridge
else:
    # Re-expose the runtime binding under the public name so callers (and test
    # patchers) can refer to ``shared.cli_invoke.VllmBridge``.  This is the
    # Optional form: ``None`` when aiohttp isn't installed.
    VllmBridge = _VllmBridgeRuntime

logger = logging.getLogger(__name__)

_CAP_HIT_COOLDOWN_SECS = 5.0
_MAX_CAP_COOLDOWN_SECS = 300.0
# The backends that spend the leased Claude OAuth token, so only their caps and
# their auth rejections (401/403) are a Claude account's: claude via
# CLAUDE_CODE_OAUTH_TOKEN, pi via ANTHROPIC_OAUTH_TOKEN
# (orchestrator/src/orchestrator/agents/invoke.py::_invoke_pi). codex, gemini,
# zcode and mimo bill their own credentials (the ChatGPT login, a Google
# account, a Z.ai key, a MiMo key); a cap there is the backend's own window,
# waited out without touching the account pool, and a 401/403 there is
# returned terminally. The backend is necessary but not sufficient:
# _spends_leased_account is the single attribution test.
ACCOUNT_POOL_BACKENDS = frozenset({'claude', 'pi'})


def _spends_leased_account(backend: str, invoke_kwargs: Mapping[str, Any]) -> bool:
    """Whether this invocation authenticates with the leased pool account, so its caps and 401/403s are that account's.

    A claude invocation sent to an explicit endpoint (``endpoint=``, or an
    AGENT_ENDPOINT_VARS key in ``env_overrides``) presents that endpoint's
    credential, not the leased account's. pi is never route-checked: it
    presents the leased token as ANTHROPIC_OAUTH_TOKEN and is not known to
    honour the endpoint variables, so its verdicts stay the account's.
    """
    if backend != 'claude':
        return backend in ACCOUNT_POOL_BACKENDS
    return invoke_kwargs.get('endpoint') is None and AGENT_ENDPOINT_VARS.isdisjoint(
        invoke_kwargs.get('env_overrides') or {},
    )


# Bounded retry budget for a pre-turn CLI rejection (task 3143 / esc-3118-1):
# the CLI exited on argument validation before contacting the API, so nothing
# was billed and no work was lost — a free retry.  ONE is deliberate: any
# SECOND consecutive rejection is deterministic (a genuinely blank prompt, a
# broken argv, a wrapper that never pipes stdin) and must reach a human via the
# normal steward/escalation path instead of looping.
#
# NOTE (task 3147): this was originally written when a single rejection was
# thought to be MOST likely a transient race delivering the prompt to the
# child's stdin.  That race was subsequently confirmed by reproduction AND
# structurally closed on BOTH runners — the payload is now pre-materialized
# into an fd before execve (see _materialize_stdin), so a stalled event loop
# can no longer starve the child.  A rejection reaching here is therefore now
# much more likely to be the DETERMINISTIC kind.  The retry is retained as a
# backstop for those genuinely deterministic causes, which 3147 does not make
# impossible — it is no longer the race mitigation it was written to be.
_MAX_CLI_INPUT_REJECTED_RETRIES = 1
# Poll interval for the two-regime liveness watchdog in run_cli_subprocess.
# Each tick reads the on-disk transcript to check for assistant turns; the
# actual sleep per tick is min(_WATCHDOG_POLL_SECS, time_to_grace, time_to_ceiling)
# so grace and ceiling are never overshot by a full poll interval.
_WATCHDOG_POLL_SECS = 5.0
# Minimum poll duration — prevents the poll from degenerating to 0.0 when both
# time_to_grace and time_to_ceiling have already elapsed (would otherwise cause an
# asyncio.wait(timeout=0) tight-spin hammering count_transcript_turns).
# Task 3925 did NOT retire this floor — it changed the shape of the failure the
# floor prevents.  The transcript reads now run in the default executor
# (asyncio.to_thread), so a degenerate 0.0 poll no longer blocks the event loop
# inline; instead it floods that executor with queued whole-file transcript
# parses.  That is arguably worse: the pool is process-wide and shared by every
# concurrent agent, so one spinning watchdog starves every other role's offload
# (and the loop still burns a full core scheduling the hops).  Keep the floor.
_WATCHDOG_MIN_POLL_SECS = 0.01
# Coarse poll cadence for the WORKING-regime progress extension (task 2360).
# Once seen_turn latches AND working_idle_secs/absolute_cap_secs are both set,
# the watchdog keeps polling count_transcript_turns — but at this much coarser
# cadence than _WATCHDOG_POLL_SECS, since a healthy working session can run for
# 20-40 minutes and there is no need to hammer the transcript file every 5s.
# Still floored by _WATCHDOG_MIN_POLL_SECS and clamped by time-to-idle-kill /
# time-to-absolute-cap so a kill boundary is never overshot by a full poll.
_WATCHDOG_WORKING_POLL_SECS = 60.0
# The unreadable-transcript storm escape (task 4003) has no constant of its own:
# it fires on wall-clock, at the caller's `startup_grace_secs`, which is already
# defined as "how long before we may conclude something is wrong".  A poll-count
# threshold would mean two unrelated durations in the two regimes above (5s vs
# 60s per poll) and, in the startup regime, would fire ~15s after spawn — inside
# the MCP-init window a healthy stage routinely spends before the CLI writes its
# first record.  See `note_unreadable_transcript`.
# Saturation alarm for the off-loop transcript reads (task 3925).  A read that
# takes this long is not "a big transcript" — a 1.0-1.3 MB parse is ~10-30ms —
# it means the shared default ThreadPoolExecutor is backed up, which delays the
# watchdog's kill decisions by however long the pool made the read wait.
# Deliberately a FLAT threshold rather than "longer than the poll interval":
# the working-regime poll is 60s, so a poll-relative yardstick would mask a 5s
# read that already indicates a badly saturated executor.
_WATCHDOG_SLOW_READ_WARN_SECS = 1.0
_DEFAULT_CAP_WAIT_SANITY_SECS = 14 * 86400  # 14 days: outer sanity bound for patient cap waits
_CAP_WAIT_LOG_INTERVAL_SECS = 600.0  # emit at most one cap_wait log per ~10 min

CAP_HIT_RESUME_PROMPT = (
    'Your previous run was interrupted by a usage limit. '
    'Continue where you left off and complete your task.'
)
# Prompt sent to a session that the orchestrator is resuming after a crash.
# Kept separate from its siblings because the cause differs (orchestrator
# restart, not a usage-cap interrupt or a watchdog kill) and the agent message
# should stay a short crash-recovery continuation prompt rather than mentioning usage limits.
CRASH_RECOVERY_RESUME_PROMPT = (
    'You were interrupted by an orchestrator restart. '
    'Re-check your working context (plan.json if present) and current '
    'git/worktree state, then continue where you left off. '
    'Any escalation you filed before the restart may have been auto-dismissed '
    'as stale — re-raise it if it is still relevant.'
)
# Prompt sent to a session the orchestrator resumes after its own watchdog
# killed it mid-progress (the workflow's is_timed_out_with_progress path).
# Kept separate from CRASH_RECOVERY_RESUME_PROMPT because no restart happened.
PROGRESS_TIMEOUT_RESUME_PROMPT = (
    'Your previous run was stopped at an orchestrator time limit while you '
    'were still making progress: it reached the wall-clock cap for a single '
    'invocation, or went too long without a new turn (a long-running '
    'foreground command can cause this). '
    'This was not an orchestrator restart, so no escalation you filed was '
    'auto-dismissed; do not re-raise one. '
    'Your branch may have been rebased onto main since you stopped, with any '
    'uncommitted work first saved as a WIP commit, so check git status and '
    'git log, then continue where you left off.'
)

# The NON_CAP_CLI_ERROR_MARKERS table and its _is_non_cap_cli_error scanner
# that used to live here have moved to shared.invocation_outcome (task
# W4-beta single-source collapse); this module now consumes the verdict
# indirectly via classify_invocation's CliLocalError variant.

# A caller's prompt source, awaited with no arguments for the prompt to send
# NOW.  It returns None to decline: the work the prompt asks for is no longer
# needed.  See invoke_with_cap_retry's *rebuild_prompt*.
PromptBuilder = Callable[[], Awaitable[str | None]]


__all__ = [
    'BUDGET_EXHAUSTED_SUBTYPE',
    'CAP_HIT_RESUME_PROMPT',
    'CRASH_RECOVERY_RESUME_PROMPT',
    'PROGRESS_TIMEOUT_RESUME_PROMPT',
    'AgentFailureClass',
    'AgentFailureKind',
    'AgentResult',
    'AllAccountsCappedException',
    'PromptBuilder',
    'TranscriptEvidence',
    'build_failure_message',
    'classify_agent_failure',
    'classify_cap_kill',
    'claude_binary_spec',
    'count_transcript_turns',
    'detect_ended_awaiting_background',
    'detect_resumable_progress',
    'detect_transcript_model_id',
    'ended_awaiting_background_for_session',
    'invoke_claude_agent',
    'invoke_with_cap_retry',
    'is_cli_invocation_rejected',
    'is_server_error_status',
    'is_timed_out_with_progress',
    'is_zero_output_timeout',
    'note_unreadable_transcript',
    'read_transcript_records',
    'require_non_blank_prompt',
    'resolve_claude_binary',
    'resumable_progress_for_session',
    'transcript_evidence',
    'transcript_evidence_for_session',
    'transcript_exists',
    'transcript_model_id_for_session',
]


def claude_binary_spec() -> str:
    """Return the fleet's Claude CLI binary spec: the ``CLAUDE_BINARY`` override, else ``'claude'``.

    The fleet surface of ``shared/src/shared/claude_executable.py::claude_executable``
    over ``os.environ``; an empty ``CLAUDE_BINARY`` counts as unset there, so
    ``CLAUDE_BINARY=`` in a systemd unit or a shell profile degrades to the
    default instead of producing an unspawnable argv[0].

    The spec may be a bare name (resolved against PATH) or an absolute path.
    Setting it to an absolute path is the remediation for the 2026-08-13→08-18
    incident, in which the bare name ``claude`` failed to resolve off an
    unpinned inherited systemd PATH and silently degraded every curator
    decision for 80+ hours.

    Never raises.
    """
    return claude_executable(ClaudeLaunchSurface.FLEET, os.environ)


def resolve_claude_binary() -> str | None:
    """Resolve :func:`claude_binary_spec` to an absolute path, or ``None``.

    ``None`` means the spec names nothing executable on the current PATH —
    precisely the 2026-08-13→08-18 condition, where a bare ``claude`` resolved
    off an unpinned inherited systemd PATH. Returning the resolution instead of
    deferring it to ``exec`` is what lets callers report the failure by name
    (see ``build_claude_argv``'s warning and
    ``TaskCurator.startup_self_check``) rather than surfacing a bare
    ``FileNotFoundError`` from deep inside a spawn.

    Never raises: several callers only assemble an argv and never spawn, so a
    raising resolver would break them on any host without the CLI installed.
    """
    return shutil.which(claude_binary_spec())


class AllAccountsCappedException(Exception):
    """Raised when an invocation's cap patience runs out.

    Three bounds share this exception, all raised through one log-and-raise
    choke point inside ``invoke_with_cap_retry``:
    - the wall-clock ``cap_wait_sanity_secs`` deadline (default 14 days)
      reached in the cap-retry loop,
    - the same deadline spent parked in the gate on a pool with no admissible
      account, chained ``from`` the gate's ``PoolFrozen``, and
    - the count-based ``max_cap_retries`` bound, when the caller opts in.

    Attributes:
    - ``retries``: number of consecutive cap hits before giving up
    - ``elapsed_secs``: wall-clock seconds elapsed since the call started
    - ``label``: caller label from invoke_with_cap_retry (e.g. "Task 7 [impl]")
    - ``pool_frozen``: the gate's ``PoolFrozen`` when the deadline was spent
      parked, else ``None``.  It says which accounts were capped and which
      AUTH_FAILED, and the message is built from it, because a pool frozen on
      rejected credentials is not a cap and will not clear at a reset; nor is
      a caller refused the allowance reserve (``pool_frozen.reserved_account``
      set), whose message names the reserve and its release time instead.
    """

    def __init__(
        self,
        retries: int,
        elapsed_secs: float,
        label: str,
        *,
        pool_frozen: PoolFrozen | None = None,
    ) -> None:
        self.retries = retries
        self.elapsed_secs = elapsed_secs
        self.label = label
        self.pool_frozen = pool_frozen
        spent = f'after {retries} retries ({elapsed_secs:.1f}s elapsed)'
        if pool_frozen is None:
            message = f'{label}: all accounts capped {spent}'
        elif pool_frozen.reserved_account is not None:
            message = f'{label}: {pool_frozen} (patience spent waiting {spent})'
        else:
            message = f'{label}: cap-wait deadline spent parked {spent} — {pool_frozen}'
        super().__init__(message)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-classifier tool scoping: ``'*'`` + ``--json-schema`` → ``--tools ''``
# ─────────────────────────────────────────────────────────────────────────────
# ``--json-schema`` output rides on a synthetic ``StructuredOutput`` tool, which
# a ``'*'`` deny would also block (CLI 2.1.168).  So when a caller passes
# ``disallowed_tools=['*']`` WITH an ``output_schema``, ``build_claude_argv``
# drops the ``'*'`` and emits ``--tools ''`` instead.  That is the CLI's
# registry filter: it leaves only ``StructuredOutput`` in the registry
# (measured on CLI 2.1.283 from the ``system/init`` inventory).  Without a
# schema, the bare ``'*'`` deny already empties the registry and is kept as-is.
#
# Do not replace this with an enumerated deny list.  The live registry is
# account-dependent and churns, so a list cannot be complete, and ToolSearch
# will load and run any deferred tool the list misses (it ran CronList under
# the old one).
#
# SCOPE: ``--tools`` does NOT filter MCP tools.  An account-scoped claude.ai
# connector stayed reachable even at an empty neutral cwd.  A wildcard-deny
# caller must ALSO pass ``mcp_config=no_mcp_servers_config()`` with
# ``strict_mcp_config=True``.
#
# Two checks guard this.  The live inventory test is
# shared/tests/test_wildcard_deny_live_inventory.py (``-m integration``).  If a
# CLI change ever denies the schema tool itself, ``parse_claude_output``
# reports ``schema_tool_denied``.
#
# StructuredOutput survives a non-empty ``--tools`` list too, which is what a
# caller's ``available_tools`` emits (measured CLI 2.1.287, task 4344).
_SCHEMA_OUTPUT_TOOL = 'StructuredOutput'
_SCHEMA_OUTPUT_ATTACHMENT = 'structured_output'


def no_mcp_servers_config() -> dict[str, Any]:
    """Build a FRESH scoping ``mcp_config`` carrying ZERO MCP servers.

    For callers that pass ``disallowed_tools=['*']`` and must keep MCP tools
    unreachable even when an ``output_schema`` turns the wildcard into
    ``--tools ''`` (which does not filter MCP; see above).  Paired with
    ``strict_mcp_config=True`` this emits ``--mcp-config <file>
    --strict-mcp-config``, scoping the invocation to the file's server set —
    i.e. nothing — instead of ambient-merging the ``.mcp.json`` at the
    caller's ``cwd``.

    MUST STAY TRUTHY.  ``--strict-mcp-config`` is emitted only inside the
    ``if mcp_config:`` block of ``build_claude_argv``, so "simplifying" the
    return value to a bare ``{}`` would skip both flags and silently reinstate
    ambient MCP access while still reading as correct at every call site.

    A FACTORY, deliberately, not a module-level constant: a shared dict hands
    every caller the same mutable object, so a single in-place
    ``cfg['mcpServers']['some-server'] = ...`` would silently widen MCP access
    for every other consumer — under ``bypassPermissions`` — with nothing but a
    comment forbidding it and no test able to catch it.  Each call returns a
    fresh, unaliased dict, so no caller can reach shared state.
    """
    return {'mcpServers': {}}


@dataclass
class AgentResult:
    """Structured result from a CLI agent invocation.

    Fields:
    - ``success``: whether the agent completed without error
    - ``output``: the primary text response from the agent
    - ``cost_usd``: what THIS CLI process cost in USD (0.0 if not reported by
      the provider).  For a resumed Claude session it is derived by
      ``shared.process_cost.derive_process_cost`` and is never the session's
      running total; ``cost_basis`` says how it was obtained
    - ``duration_ms``: wall-clock time in milliseconds
    - ``turns``: number of agentic turns (0 if not tracked)
    - ``session_id``: provider session identifier for resumption
    - ``structured_output``: parsed JSON output if an output schema was requested
    - ``subtype``: provider-specific result subtype (e.g. ``"success"``, ``"error"``)
    - ``stderr``: captured stderr from the CLI process
    - ``account_name``: the OAuth account used for this invocation
    - ``timed_out``: True when the subprocess was killed by a wall-clock timeout
    - ``schema_salvaged``: True when the CLI reported is_error=True but a valid
      ``structured_output`` was present, so the call is treated as success. The
      salvage branch fires whenever a dict structured payload accompanies an
      is_error result — which makes a *surfaced* ``error_max_turns`` failure
      itself proof that no *dict* payload was attached (a non-dict
      ``structured_output`` is a payload that IS present yet still is not
      salvaged — see
      ``test_is_error_with_non_dict_structured_output_not_salvaged`` — whereas
      a dict payload would already have flipped the result to success before a
      caller ever saw the failure). Measured by
      ``fused-memory/scripts/probe_schema_max_turns.py``, whose docstring
      records the runs and the CLI versions they used: ``error_max_turns``
      almost never carries a completed JSON schema
      tool-use turn — the model spent its turns on prose and never invoked
      the schema tool — so at that boundary salvage is rarely a backstop and
      usually has nothing to recover. Re-run the probe to re-check this claim
      if CLI turn-budget behavior changes.
    - ``schema_tool_denied``: True when the CLI reported is_error=True with NO
      structured payload AND a ``StructuredOutput`` permission denial — i.e. the
      schema tool itself was blocked.  This is a systemic config break (the
      ``--tools ''`` substitution no longer permits the schema tool), NOT a
      flaky candidate.  ``success`` stays False (NOT salvaged); callers should
      raise a loud, un-suppressed escalation so the substitution gets fixed.
    - ``ended_awaiting_background``: True when the run ended its turn while a
      background task it started was still pending — a confirmed background
      launch (see ``detect_ended_awaiting_background`` for the contract), never
      subsequently REAPED, where a reap
      is a ``BashOutput``/``KillShell``/``KillBash`` poll-or-kill, a tool_use
      of any kind whose input references the launch's id / output-file path as
      recorded in its tool_result (task 3639), OR a delivered task-notification
      naming the launch (task 5986; see
      ``detect_ended_awaiting_background`` for the full contract).  The headless
      one-shot ``claude --print`` session exits subtype=success and silently
      abandons the pending work (Reify-5164 RCA).  ``parse_claude_output``
      downgrades ``success`` to False when this is set on an otherwise-successful
      run, so existing non-success handling retries/resumes.  Stamped by
      ``run_cli_subprocess`` on the normal-exit path from the parsed transcript
      records (via ``detect_ended_awaiting_background``; the
      ``ended_awaiting_background_for_session`` seam is the equivalent
      standalone helper).
    - ``proc_tree``: human-readable snapshot of the subprocess process group
      captured by ``snapshot_process_group(pgid)`` at the top of the
      ``TimeoutError`` handler in ``run_cli_subprocess`` — i.e. while the wedged
      children are still alive and their ``/proc`` entries are readable.
      Empty string when the invocation did not time out.  Surfaced, head-capped,
      in ``classify_agent_failure``'s ``diagnostic_detail``, and persisted by
      ``orchestrator/src/orchestrator/workflow.py::TaskWorkflow._capture_zero_output_evidence``
      to the path
      ``orchestrator/src/orchestrator/artifacts.py::TaskArtifacts.zero_output_evidence_path``
      derives, under the task's TASK root (task 1739).
    - ``resume_fallbacks``: how many times THIS invocation armed ``--resume``
      and fell back to a fresh session because the CLI REJECTED the resume
      before any model turn (``is_resume_rejected``; tasks 3578, 5579).
      Stamped by ``invoke_with_cap_retry`` at its single return point from a
      loop-local counter — the retry loop rebinds ``result`` on every pass, so
      a count stamped onto a discarded attempt would be lost by construction.
      ``shared`` has no event store, so this field is the carrier the
      orchestrator reads to emit ``session_resume_failed`` (``stage='cli'``)
      for a resume the CLI rejected.  Counts fallbacks TAKEN, not resumes
      armed — a resume that survived leaves it 0, and so does a resumed run
      that did work and then ended non-success: that run is returned, not
      retried.

      READ THE PREDICATE EXACTLY: it counts every rejected resume this loop
      made, which includes a resume **the loop itself re-armed** after a cap
      hit (the cap branch sets
      ``invoke_kwargs['resume_session_id'] = result.session_id``).  A caller
      that never passed ``resume_session_id`` can therefore still come back
      with a non-zero count, so a consumer asking "did the resume *I* adopted
      survive?" must corroborate against its OWN armed session id rather than
      treat this counter as that answer.
    - ``resume_fallback_session_ids``: the session ids those fallbacks actually
      dropped, oldest first, one per increment of ``resume_fallbacks``.  The
      count alone cannot name them: ``_reset_for_fresh_retry`` regenerates the
      pre-allocated ``session_id`` and a cap re-arm replaces the armed id with
      ``result.session_id``, so neither the caller's id nor the final
      ``result.session_id`` is reliably the session that was lost.  A tuple
      (not a list) so the default is a safe immutable dataclass default.
    - ``stop_reason``: the CLI result JSON's ``stop_reason`` (None when absent
      or not a string); ``'refusal'`` marks an API-side usage-policy refusal.
    - ``retry_aborted``: True when the caller's prompt builder declined a retry
      ``invoke_with_cap_retry`` was about to make, so this is the last
      attempt's result returned unretried.  Never a success: every attempt
      that triggers a retry was already judged unusable.
    - ``bridge_settings``: the vLLM bridge's settings when this invocation went through
      it (stamped by ``_invoke_claude``); None when the CLI reached its
      endpoint directly.
    """

    success: bool
    output: str
    cost_usd: float = 0.0
    duration_ms: int = 0
    turns: int = 0
    session_id: str = ''
    structured_output: Any = None
    subtype: str = ''
    stderr: str = ''
    account_name: str = ''
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_create_tokens: int | None = None
    timed_out: bool = False
    schema_salvaged: bool = False
    schema_tool_denied: bool = False
    ended_awaiting_background: bool = False
    api_error_status: int | None = None
    proc_tree: str = ''
    resume_fallbacks: int = 0
    resume_fallback_session_ids: tuple[str, ...] = ()
    stop_reason: str | None = None
    retry_aborted: bool = False
    transcript_turns: int | None = None
    """Number of assistant turns counted from a record of the session that
    outlives the process: the claude CLI's on-disk JSONL transcript, or a
    backend's own session store.  None when the backend keeps no such record
    or it could not be read or located, which means unknown, never zero.  On
    the claude path it is stamped on both the SIGTERM/SIGKILL timeout path
    and the normal-exit path, each time derived from that path's single
    transcript read alongside its other signals."""
    model_id: str | None = None
    """The exact model id the CLI actually served (e.g. ``claude-opus-5``),
    read from the on-disk transcript via ``detect_transcript_model_id``; None
    when the transcript could not be read or carries no real id.  Deliberately
    distinct from the caller-supplied lineage alias (``opus``/``sonnet``) that
    callers record as ``model`` — that alias names the routing choice, this
    names the version that answered."""
    cost_basis: ProcessCostBasis = ProcessCostBasis.REPORTED
    """How ``cost_usd`` was obtained: the CLI's own figure, the delta over the
    resumed session's prior total, or the priced usage block."""
    reported_total_cost_usd: float | None = None
    """The CLI's ``total_cost_usd`` verbatim, None when absent or malformed.  A
    caller passes it back as ``resume_prior_total_cost_usd`` when it next
    resumes this ``session_id``."""
    cost_delta_clamped: bool = False
    """True when a prior total was supplied for this resume and the delta over
    it was rejected as implausible, so ``cost_usd`` fell back."""
    bridge_settings: BridgeSettings | None = None


# The ``AgentResult.subtype`` the Claude CLI stamps when its own
# ``--max-budget-usd`` ceiling ends a run (note the ``_usd`` suffix).  It means
# the API accepted the request and billed real tokens.
BUDGET_EXHAUSTED_SUBTYPE = 'error_max_budget_usd'


def _resolve_transcript_path(config_dir: Path, session_id: str) -> Path | None:
    """Locate the transcript file for *session_id* under *config_dir*.

    Globs ``<config_dir>/projects/*/<session_id>.jsonl`` and returns the first
    match, or None if nothing is found or an error occurs.  Uses session_id
    (a unique UUID) as the glob anchor — version-robust per PRD decision #2.
    """
    try:
        matches = list(config_dir.glob(f'projects/*/{session_id}.jsonl'))
        return matches[0] if matches else None
    except Exception:
        logger.debug(
            f'_resolve_transcript_path: failed to glob for session {session_id} under {config_dir}'
        )
        return None


def transcript_exists(config_dir: Path, session_id: str) -> bool:
    """Return ``True`` iff a transcript for *session_id* exists under *config_dir*.

    A public, boolean existence check wrapping :func:`_resolve_transcript_path`
    (the version-robust glob-by-session-id locator).  Exported so cross-package
    callers (e.g. the orchestrator's session-resume eligibility guard) get a
    pure existence signal without importing the underscore-prefixed locator.
    Total — never raises: any glob error or absent file yields ``False``.
    """
    return _resolve_transcript_path(config_dir, session_id) is not None


def read_transcript_records(
    config_dir: Path,
    session_id: str,
) -> list[dict] | None:
    """Read and return all parsed records from the transcript for *session_id*.

    Locates ``<config_dir>/projects/*/<session_id>.jsonl`` via glob and parses
    each line as JSON, returning a list of dicts in order.  Parsing is TOLERANT:
    unparseable lines (e.g. a truncated final line left by SIGKILL) are silently
    skipped.

    Returns:
    - ``list[dict]`` — all successfully-parsed records (may be empty).
    - ``None`` — transcript file could not be located, or the whole read raised
      a catastrophic error.  Never raises; logs at debug/warning on failure.
    """
    try:
        path = _resolve_transcript_path(config_dir, session_id)
        if path is None:
            return None
        records: list[dict] = []
        with path.open(encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if isinstance(record, dict):
                        records.append(record)
                except json.JSONDecodeError:
                    logger.debug(f'read_transcript_records: skipping unparseable line in {path}')
        return records
    except Exception:
        logger.warning(
            f'read_transcript_records: failed to read transcript for session {session_id}'
        )
        return None


def _is_assistant_turn(record: object) -> bool:
    """True iff *record* is one assistant turn; every transcript turn count uses this."""
    return isinstance(record, dict) and record.get('type') == 'assistant'


def count_transcript_turns(
    config_dir: Path,
    session_id: str,
) -> int | None:
    """Count assistant turns in the on-disk JSONL transcript for *session_id*.

    Delegates to ``read_transcript_records`` and counts records with
    ``type == "assistant"``.  Inherits the same TOLERANT parsing semantics
    (truncated lines skipped, None on file-not-found or catastrophic error).

    Returns:
    - ``int`` — number of assistant records found (may be 0).
    - ``None`` — transcript file could not be located, or the whole read raised
      a catastrophic error.  Never raises; logs at debug/warning on failure.
    """
    records = read_transcript_records(config_dir, session_id)
    if records is None:
        return None
    return _assistant_turn_count(records)


def _assistant_turn_count(records: list[dict]) -> int:
    """The number of assistant turns in parsed *records*."""
    return sum(1 for r in records if _is_assistant_turn(r))


def note_unreadable_transcript(
    elapsed_secs: float,
    *,
    grace_secs: float,
    config_dir: object,
    session_id: str,
    label: str,
) -> bool:
    """Escape hatch for the silent ``count_transcript_turns() is None`` degrade.

    THIS LOGS; IT DOES NOT KILL.  The conservative degrade it observes is
    correct and stays exactly as it is — the watchdog must never kill on an
    unreadable transcript, because "unreadable" is indistinguishable from
    "not written yet".  What was wrong was that it ran *silently*.

    This is the storm escape for a fail-soft that ran silently for three weeks.
    From 2026-07-18 (task 2744) to 2026-08-11 (task 4003) every reconciliation
    stage had its ``CLAUDE_CONFIG_DIR`` outside the sandbox writable set, so the
    CLI could never write a transcript; every poll read None; the liveness
    watchdog degraded to inert and every cap-retry force-freshed instead of
    resuming, and neither fail-soft said anything the operator could see.

    SCOPE — this covers the WATCHDOG path only.  The cap-retry force-fresh is
    the OTHER consumer of the same unreadable transcript, but it is not routed
    through here: it already emits its own WARNING at the point of decision
    ("capped session ... has no transcript under ... — retrying FRESH"), which
    names the session it is about to drop.  It is a one-shot decision, not a
    poll loop, so it has no streak to latch and needs no escape; do not read
    this helper as covering it.

    WALL-CLOCK, NOT POLL COUNT.  The bound is ``grace_secs`` — the caller's
    existing "how long before we may conclude something is wrong" budget — and
    NOT a number of polls.  A poll count means two unrelated durations in the
    watchdog's two regimes (``_WATCHDOG_POLL_SECS`` = 5 s vs
    ``_WATCHDOG_WORKING_POLL_SECS`` = 60 s), and in the startup regime three
    polls is ~15 s after spawn, which a healthy recon stage routinely spends on
    MCP server init before the CLI lays down its first record.  That would fire
    the WARNING once on every healthy invocation — exactly the "tuned out"
    failure mode this exists to avoid.

    STATELESS BY DESIGN — the caller owns the once-per-crossing latch.  Every
    call at or past the bound fires, so a caller that invokes this on every poll
    of a long wedged run WILL storm; ``run_cli_subprocess`` latches a local
    ``unreadable_escape_fired`` and clears it on any readable read, so a later
    relapse is a new crossing and fires again.  The latch is deliberately not a
    module global: a global would make concurrent invocations in one process
    silence each other.

    Scope: only invocations configured with BOTH ``config_dir`` and
    ``session_id`` reach here, i.e. roles that are SUPPOSED to have a
    transcript.  A role with neither is not expected to have one and its Nones
    mean nothing.  (Both call sites are already inside branches requiring them,
    so no additional guard is needed here.)

    Deliberately a log rather than an escalation call: ``shared`` sits at the
    bottom of the dependency stack and must not take an import edge on the
    escalation client.

    Args:
        elapsed_secs: Seconds since the watchdog started for this invocation.
        grace_secs: The bound past which an unreadable transcript is a defect
            rather than patience (``run_cli_subprocess`` passes its
            ``startup_grace_secs``).
        config_dir: The ``CLAUDE_CONFIG_DIR`` the transcript was expected under.
        session_id: The session whose transcript could not be read.
        label: The invocation label (which agent/model), for the log line.

    Returns:
        True if this call fired the escape, False if it is still inside grace.
    """
    if elapsed_secs < grace_secs:
        return False

    logger.warning(
        'Transcript UNREADABLE %.1fs after spawn (grace=%.1fs) — '
        'label=%s session_id=%s config_dir=%s. This invocation was configured '
        'with both config_dir and session_id, so it is SUPPOSED to have a '
        'transcript; an unreadable one means the transcript is not being '
        'written at all (a sandbox/permission or path problem), not that the '
        'agent is slow. Consequences, both silent by design until now: the '
        'liveness watchdog is degraded to INERT for this invocation (it never '
        'kills on None), and any cap-retry will force-fresh instead of '
        'resuming, losing the session. Archetype: the recon Landlock instance, '
        '2026-07-18 -> 2026-08-11, where the per-run CLAUDE_CONFIG_DIR sat '
        'outside the sandbox writable set (task 4003). Check that config_dir '
        'is inside the sandbox writable set and that the path exists.',
        elapsed_secs,
        grace_secs,
        label,
        session_id,
        config_dir,
    )
    return True


# Background-management tool names that "reap" a launched background task.  Any
# of them AFTER the last background launch is conclusive evidence the session
# engaged with its pending work rather than abandoning it, so it clears the
# abandonment verdict.
#
# WHICH OF THESE ARE REAL: only ``TaskStop`` (task 5332).  ``BashOutput`` and
# ``KillShell`` were never observed in this fleet at all, ``KillBash`` is an
# older CLI spelling, and ``TaskOutput`` was live until the registry dropped it.
# The query behind those claims, its dates and the fleet census live at exactly
# one site -- orchestrator/tests/test_roles_harness_tool_inventory.py::
# MEASURED_ABSENT_TOOLS -- and are deliberately not restated here, because six
# hand-copies of them had already drifted apart in shape.
#
# KEEP EVERY MEMBER ANYWAY.  This is an ACCEPT set, so the two directions of
# error are not symmetric: a never-observed name costs nothing, while dropping
# one silently regresses detection if a CLI build ever ships it again — and the
# registry demonstrably churns in BOTH directions, so "absent today" is not
# "gone forever".
#
# AND THE SET DOES NOT HAVE TO BE CURRENT, which is the part a future reader
# tempted to "resync" it needs first.  ``detect_ended_awaiting_background`` reaps
# on this set OR on either of two other clauses: a tool_use of ANY kind whose
# input references the background task's id or output-file path (task 3639),
# or a delivered task-notification naming it (task 5986).  The tool_use
# clause is tool-agnostic, so it catches the ``Read``-the-output-file shape the
# role wait-guidance now prescribes
# (orchestrator/src/orchestrator/agents/harness_guidance.py::WAIT_PATTERN_GUIDANCE)
# — which is why correcting those prompts needed no change to this detector.  If the first
# clause were the whole mechanism, only ``TaskStop`` would still fire it.
#
# That is an executable claim, not a comment's promise: the exact prescribed
# shape — a ``Read`` tool_use whose ``file_path`` is the launch's output file —
# is pinned by tests/test_cli_invoke_background.py::TestForegroundBgLogReadIsAReap::
# test_read_tool_of_bg_log_is_false.  Narrowing ``_iter_input_strings`` (say, to
# a ``command`` key) fails there rather than silently downgrading every
# correctly-behaved session to failure.
_BACKGROUND_REAP_TOOLS = frozenset(
    {'BashOutput', 'KillShell', 'KillBash', 'TaskOutput', 'TaskStop'}
)

# The four tools of the ``mcp__verdict-tools__`` server
# (``orchestrator/src/orchestrator/mcp/verdict_tools.py:175-233``; prefix
# registered at ``orchestrator/src/orchestrator/agents/roles.py:23``).  Calling
# one writes the role's whole deliverable to ``verdicts/<role>.json``, so the
# session is by construction not waiting on anything (task 3639).  The set is
# explicit rather than a ``submit_*`` prefix rule: ``submit_task`` is called
# mid-session to file follow-up work while a background command is genuinely
# still running — exactly the abandonment task 2761 exists to catch — and
# ``confirm_plan`` is excluded on the same reasoning.
_TERMINAL_SUBMISSION_TOOLS = frozenset({
    'submit_review_verdict', 'submit_completion_verdict',
    'submit_triage', 'submit_merge_disposition',
})


def _tool_base_name(name: object) -> str:
    """Return the segment of an MCP tool *name* after the last ``__``.

    ``mcp__verdict-tools__submit_review_verdict`` → ``submit_review_verdict``;
    a bare name passes through unchanged; a non-``str`` yields ``''``.  Matching
    on the trailing segment keeps the terminal-submission set robust to the
    server being renamed or the tool being exposed unprefixed, without
    loosening WHICH names qualify.
    """
    if not isinstance(name, str):
        return ''
    return name.rsplit('__', 1)[-1]

# Captures the output-file path from the CLI's background-launch tool_result
# sentence: "... Output is being written to: /tmp/.../tasks/<id>.output. You
# will be notified ...".  The trailing ``\.?`` strips the sentence-terminating
# period without eating the path's own ``.output`` suffix (the lookahead
# requires whitespace/end after it, which a mid-path dot never satisfies).
_BG_LOG_PATH_RE = re.compile(r'Output is being written to:\s*(\S+?)\.?(?=\s|$)')

# Minimum length for a background identity token to be usable as a reap key.
# The token is matched as a SUBSTRING of later tool inputs, so a short one is
# not merely weak evidence — it is actively destructive: a 1-2 char id matches
# essentially every serialized input, marking the first subsequent tool_use of
# any kind as a reap and silently muting the abandonment verdict for the whole
# transcript.  Real ``backgroundTaskId`` values sampled from transcripts are 9
# chars (e.g. ``b1ucu6z5t``) and log paths are far longer, so 6 discards only
# degenerate/corrupt ids while never rejecting a real one.  Note the tradeoff
# is NOT free in the module's usual fail-safe direction: dropping a token loses
# a reap and so makes the detector MORE likely to fire (i.e. to downgrade), the
# direction this module otherwise avoids.  It is accepted because the floor is
# unreachable by any observed real id — the guard is inert on real transcripts
# — whereas the failure it prevents mutes the detector for the ENTIRE
# transcript, which is the strictly larger loss (reviewer_comprehensive
# amendment, task 3639).
_MIN_BG_TOKEN_LEN = 6


def _is_usable_token(value: object) -> TypeGuard[str]:
    """True when *value* can identify a background task (see ``_MIN_BG_TOKEN_LEN``)."""
    return isinstance(value, str) and len(value) >= _MIN_BG_TOKEN_LEN


_FieldT = TypeVar('_FieldT')


def _record_field(
    record: object,
    key: str,
    accepts: Callable[[object], TypeGuard[_FieldT]],
) -> _FieldT | None:
    """Return *record*'s *key* field, tolerating both transcript nestings.

    The real CLI shape nests fields under ``record['message'][key]``; a flat
    ``record[key]`` is also accepted (older records and the ``nested=False``
    half of the detectors' parametrized fixtures).  The nested value wins when
    *accepts* it, else the flat one; anything else — a non-dict record, a
    missing key, a value *accepts* rejects — yields None rather than raising.

    SOLE expression of that tolerance rule (task 3639): ``_content_blocks`` and
    ``detect_transcript_model_id`` both route through here, so a future CLI
    nesting change is a one-line fix in one place.
    """
    if not isinstance(record, dict):
        return None
    message = record.get('message')
    if isinstance(message, dict) and accepts(nested := message.get(key)):
        return nested
    flat = record.get(key)
    return flat if accepts(flat) else None


def _is_list(value: object) -> TypeGuard[list]:
    return isinstance(value, list)


def _is_non_empty_str(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value)


def _content_blocks(record: object) -> list:
    """Return *record*'s content blocks (via ``_record_field``), or an empty
    list when it carries none.  Shared by ``_iter_result_texts`` and
    ``detect_ended_awaiting_background``'s event walk."""
    return _record_field(record, 'content', _is_list) or []


def _iter_result_texts(record: dict):
    """Yield the text of every ``tool_result`` block in a transcript *record*.

    Tolerant of both content nestings (via ``_content_blocks``) and of a block
    ``content`` that is either a plain ``str`` or a list of
    ``{'type': 'text', 'text': ...}`` sub-blocks.  Malformed shapes yield
    nothing rather than raising.
    """
    for block in _content_blocks(record):
        if not isinstance(block, dict) or block.get('type') != 'tool_result':
            continue
        content = block.get('content')
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for sub in content:
                if isinstance(sub, dict) and isinstance(sub.get('text'), str):
                    yield sub['text']


def _iter_input_strings(value: object) -> Iterator[str]:
    """Yield every ``str`` reachable inside a tool_use ``input`` *value*.

    Walks dict values (and str keys) and list/tuple items; scalars that are
    not ``str`` (``int``/``float``/``bool``/``None``) yield nothing, and any
    other object yields its ``str()`` — what ``json.dumps(..., default=str)``
    would expose for an exotic leaf such as a ``Path``.

    The walk keeps its own stack, so an input nested past the interpreter's
    recursion limit (``json.loads`` decodes one) is walked whole and never
    raises.  Yielding the already-materialized strings lets ``any()``
    short-circuit on the first hit without copying a ``Write`` body or an
    ``Edit`` pair the way serializing the whole input would.
    """
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            pending.extend(key for key in item if isinstance(key, str))
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif item is not None and not isinstance(item, (int, float)):
            # bool is an int subclass, so it is covered by the isinstance above.
            yield str(item)


def _collect_bg_tokens(record: dict, tokens: set[str]) -> None:
    """Add *record*'s background-launch identity tokens to *tokens*, if any.

    A background launch's ``user`` tool_result record carries the task's
    identity in TWO places; both are read (union, not either/or) so a CLI
    version emitting only one still yields a token:

    - structured — ``record['toolUseResult']['backgroundTaskId']``;
    - text — the path captured from the ``Output is being written to: <path>``
      sentence in the tool_result body.

    The task id is a substring of the log path
    (``/tmp/claude-1000/<slug>/<sess>/tasks/<id>.output``), so either token
    identifies a later reference to the file.  Every access is isinstance-
    guarded: a malformed record contributes nothing and never raises.

    Tokens shorter than ``_MIN_BG_TOKEN_LEN`` are DROPPED (see that constant):
    a degenerate id would substring-match essentially every tool input and
    silently mute the detector altogether.
    """
    tur = record.get('toolUseResult')
    if isinstance(tur, dict):
        task_id = tur.get(_BASH_LAUNCH_ID_FIELD)
        if _is_usable_token(task_id):
            tokens.add(task_id)
    for text in _iter_result_texts(record):
        for match in _BG_LOG_PATH_RE.findall(text):
            if _is_usable_token(match):
                tokens.add(match)


_MONITOR_TOOL = 'Monitor'
# The ``toolUseResult`` field in which the CLI reports the id of the task a
# launch call started: a confirmed Monitor arm, a backgrounded Bash.
_MONITOR_LAUNCH_ID_FIELD = 'taskId'
_BASH_LAUNCH_ID_FIELD = 'backgroundTaskId'
_TASK_NOTIFICATION = 'task-notification'


class _BackgroundEvent(enum.Enum):
    LAUNCH = 'launch'
    REAP = 'reap'
    # A terminal verdict submission: a reap that also outranks a launch whose
    # call it follows, however late that launch is confirmed.
    SUBMISSION = 'submission'


def _mentions_token(texts: Iterable[str], tokens: set[str]) -> bool:
    """Return True when any of *texts* contains any of *tokens* — the single
    definition of "references a background task"."""
    return any(token in text for text in texts for token in tokens)


def _confirmed_launch(record: dict, launch_calls: Mapping[str, str]) -> tuple[str, str] | None:
    """Return ``(call id, started task's id)`` when *record* confirms a launch,
    else None.

    A confirmation is a tool_result answering a call in *launch_calls* (call id
    → confirming field, from ``_launch_call``) whose ``toolUseResult`` holds
    that field as a usable token (see ``_MIN_BG_TOKEN_LEN``).  A call the CLI
    ran in the foreground anyway, or rejected, carries no such field.  Never
    raises.
    """
    tur = record.get('toolUseResult')
    if not isinstance(tur, dict):
        return None
    for block in _content_blocks(record):
        if not isinstance(block, dict) or block.get('type') != 'tool_result':
            continue
        call_id = block.get('tool_use_id')
        if not isinstance(call_id, str) or call_id not in launch_calls:
            continue
        task_id = tur.get(launch_calls[call_id])
        if _is_usable_token(task_id):
            return call_id, task_id
    return None


def _delivered_notification_texts(record: dict) -> list[str] | None:
    """Return the texts of the task-notification *record* DELIVERED to the
    model, or None when *record* is not such a delivery.

    A delivery is a mid-turn ``attachment`` record (``queued_command`` with
    ``commandMode`` ``task-notification``, text in ``prompt``) or a ``user``
    record whose ``origin.kind`` is ``task-notification`` (text in its content,
    a ``str`` or ``text`` sub-blocks).  ``queue-operation`` records are queue
    bookkeeping, not delivery.  Never raises.
    """
    record_type = record.get('type')
    if record_type == 'attachment':
        attachment = record.get('attachment')
        if not (
            isinstance(attachment, dict)
            and attachment.get('type') == 'queued_command'
            and attachment.get('commandMode') == _TASK_NOTIFICATION
        ):
            return None
        prompt = attachment.get('prompt')
        return [prompt] if isinstance(prompt, str) else []
    if record_type == 'user':
        origin = record.get('origin')
        if not (isinstance(origin, dict) and origin.get('kind') == _TASK_NOTIFICATION):
            return None
        text = _record_field(record, 'content', _is_non_empty_str)
        if text is not None:
            return [text]
        return [
            sub['text']
            for sub in _content_blocks(record)
            if isinstance(sub, dict) and isinstance(sub.get('text'), str)
        ]
    return None


def _launch_call(block: dict) -> tuple[str, str] | None:
    """Return ``(call id, confirming field)`` when tool_use *block* asks the CLI
    to start a background task, else None.

    A ``Monitor`` call is confirmed by ``_MONITOR_LAUNCH_ID_FIELD``, and a
    ``Bash`` call with a truthy ``input.run_in_background`` by
    ``_BASH_LAUNCH_ID_FIELD``.  A block whose ``id`` is not a ``str`` is never
    a launch call.  Never raises.
    """
    call_id = block.get('id')
    if not isinstance(call_id, str):
        return None
    name = block.get('name')
    if name == _MONITOR_TOOL:
        return call_id, _MONITOR_LAUNCH_ID_FIELD
    if name == 'Bash':
        inp = block.get('input')
        if isinstance(inp, dict) and inp.get('run_in_background'):
            return call_id, _BASH_LAUNCH_ID_FIELD
    return None


def _classify_tool_use(block: dict, tokens: set[str]) -> _BackgroundEvent | None:
    """Classify one tool_use *block* as a submission, a reap, or neither.

    A launch is never classified at its call: it is positioned at the result
    that confirms it (``_confirmed_launch``).  Branch order is load-bearing:
    ``Monitor`` call → terminal submission → named reap tool → token
    reference.  A ``Monitor`` call is neither, so a Monitor naming a pending
    launch's token does not reap it; any other call naming one, a backgrounded
    Bash included, does.
    """
    name = block.get('name')
    if not isinstance(name, str):
        name = ''  # a malformed name matches no tool and must not raise on lookup
    if name == _MONITOR_TOOL:
        return None
    if _tool_base_name(name) in _TERMINAL_SUBMISSION_TOOLS:
        return _BackgroundEvent.SUBMISSION
    if name in _BACKGROUND_REAP_TOOLS:
        return _BackgroundEvent.REAP
    if tokens and _mentions_token(_iter_input_strings(block.get('input')), tokens):
        return _BackgroundEvent.REAP
    return None


def _background_events(records: list[dict]) -> Iterator[_BackgroundEvent]:
    """Yield the background events of *records*, in record order.

    Owns the identity tokens harvested so far, the launch calls seen so far
    (each mapped to the ``toolUseResult`` field that would confirm it), and the
    launch calls a terminal submission followed, which no later confirmation
    makes a launch.
    """
    tokens: set[str] = set()
    launch_calls: dict[str, str] = {}
    submitted_after_calls: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        texts = _delivered_notification_texts(record)
        if texts is not None:
            if tokens and _mentions_token(texts, tokens):
                yield _BackgroundEvent.REAP
            continue
        if record.get('type') == 'user':
            _collect_bg_tokens(record, tokens)
            confirmed = _confirmed_launch(record, launch_calls)
            if confirmed is not None:
                call_id, task_id = confirmed
                tokens.add(task_id)
                if call_id not in submitted_after_calls:
                    yield _BackgroundEvent.LAUNCH
            continue
        if record.get('type') != 'assistant':
            continue
        for block in _content_blocks(record):
            if not isinstance(block, dict) or block.get('type') != 'tool_use':
                continue
            launch_call = _launch_call(block)
            if launch_call is not None:
                call_id, confirming_field = launch_call
                launch_calls[call_id] = confirming_field
            event = _classify_tool_use(block, tokens)
            if event is _BackgroundEvent.SUBMISSION:
                submitted_after_calls.update(launch_calls)
            if event is not None:
                yield event


def detect_ended_awaiting_background(records: list[dict]) -> bool:
    """Return True when the transcript's final background event was an unreaped
    launch — i.e. the agent ended its turn while a background task it started
    was still pending, silently abandoning the work (the Reify-5164 RCA).

    Contract (high-precision, no fragile parsing).  Over the ordered transcript
    *records*:

    - a **launch** = a CONFIRMED background start, positioned at its
      confirming ``user`` record: a tool_result answering an earlier
      ``run_in_background`` ``Bash`` call or ``Monitor`` call, whose structured
      ``toolUseResult`` carries the started task's id (``backgroundTaskId`` /
      ``taskId``) of at least ``_MIN_BG_TOKEN_LEN`` characters.  Not a launch:
      a call the CLI ran in the foreground anyway, a rejected or errored call,
      a call with no result, and the call itself.  A ``Bash`` call can still
      reap by token like any tool_use; a ``Monitor`` call is neither a launch
      nor a reap;

    - a **reap** = any of:

      * any ``BashOutput`` / ``KillShell`` / ``KillBash`` tool_use, or their
        Task-tool analogues ``TaskOutput`` (collects a backgrounded
        Task/subagent's result) and ``TaskStop`` (terminates it);
      * a tool_use of ANY kind whose input references a launch's identity: a
        Bash task's id or output-file path, as recorded in its tool_result
        (``toolUseResult.backgroundTaskId`` and the CLI's ``Output is being
        written to: <path>`` sentence), or an armed Monitor's task id;
      * a task-notification DELIVERED to the model whose text contains a
        launch's identity token — a Monitor event or expiry, or a Bash
        completion.  Delivery is either a mid-turn ``attachment`` record
        (``queued_command`` with ``commandMode`` ``task-notification``) or a
        ``user`` record whose ``origin.kind`` is ``task-notification`` (the CLI
        outlived the turn and delivered it as a new one).  Queue bookkeeping
        (``queue-operation`` records) is not delivery: an event enqueued by a
        process that then exited never reached the agent;
      * a terminal verdict submission (one of ``_TERMINAL_SUBMISSION_TOOLS``,
        matched on the segment after the last ``__``) — calling one writes the
        role's whole deliverable to ``verdicts/<role>.json``, so the session has
        finished its job and cannot still be waiting on anything.  It also
        outranks a launch whose call it follows, even one confirmed after it.

    Fire (True) iff the final background event is a launch — the session's
    final background event was a launch never followed by a reap.  Any
    engagement with a background task (a reap of any kind after it) clears the
    verdict, keeping precision high and avoiding fragile shell-id /
    result-text parsing that differs across CLI versions.

    Ordering in a parallel batch: the CLI writes every tool_use of a message
    before any tool_result, so a reap issued beside a launch call sits before
    that launch's confirmation.  It cannot engage a task not yet started, so
    the launch outranks it.  A terminal submission is the exception, since it
    ends the job whatever is still pending.  Both verdicts are pinned:
    shared/tests/test_cli_invoke_background.py::TestBashLaunchNeedsConfirmation::test_reap_beside_the_launch_call_does_not_outrank_it
    and
    shared/tests/test_cli_invoke_background.py::TestVerdictSubmissionClearsVerdict::test_submission_beside_the_launch_call_is_false.

    RCA for the second reap clause (task 3639): the original vocabulary named
    only the three background-management tools, so the very common shape of
    reading the bg-log directly — ``Bash tail/cat/grep <log>``, or ``Read`` /
    ``Grep`` on that path, which the CLI's own launch message recommends ("To
    check interim output, use Read on that file path") and which
    ``agents/harness_guidance.py``'s wait-guidance explicitly sanctions — counted as no
    engagement at all.  On the ``_lane-31`` specimen (four backgrounded
    ``cargo test`` runs, each tailed, zero ``BashOutput``) the detector fired
    and falsified ``success`` on a completed run; the measured false-positive
    rate for the class was ~98%.  Matching on the tool_result's identity token
    rather than on shell verbs covers the whole observed reap surface in one
    tool-agnostic rule, with no enumeration of spellings to drift out of date.

    ACCEPTED remaining gap: a launch whose own command self-redirects (e.g.
    ``… > /tmp/x.log``) and is later tailed is NOT recognised as reaped, since
    no CLI-issued token exists to key on and parsing the command's redirection
    target would reintroduce exactly the fragility this rule avoids.  That
    shape keeps today's (firing) behaviour.

    ACCEPTED gap: a foreground ``Bash`` the CLI auto-moved to the background
    after its timeout answers no launch call, so it is not a launch, and a
    session that ends waiting on it → False.  Counting it was measured and
    rejected by task 11122; the numbers live at
    shared/tests/test_cli_invoke_background.py::TestBashLaunchNeedsConfirmation::test_auto_backgrounded_foreground_bash_is_false_documented_gap,
    and the census behind the confirmed-launch rule in that class's docstring.

    Fail-safe / conservative by construction — a ``success``→failure downgrade
    must NEVER re-run a genuinely complete task on ambiguous data:

    - no launches, an empty/None/garbage record list, or a reap positioned after
      the last launch → False;
    - malformed records/blocks (non-dict, missing keys, wrong nesting) are
      skipped, never raise.

    Tolerant to both transcript content nestings:
    ``record['message']['content']`` (the real CLI shape) and a flat
    ``record['content']``.

    Known conservative false negative (accepted): an agent that polls a
    still-running task once with ``BashOutput`` and THEN ends its turn anyway
    reaps after the launch → False.  Erring toward NOT downgrading a possibly
    complete run is the safe direction for a success→failure flip.

    Its Monitor analogue (accepted on the same grounds): a streaming Monitor
    that delivered a mid-stream event, after which the session ended awaiting
    a later one, is reaped by that delivery → False.  Telling a terminal event
    from a mid-stream one would need parsing of the notification text.

    Reaps are positional, not per launch (accepted on the same grounds): an
    earlier launch's delivered completion that lands after a later launch
    clears the verdict while that later launch is still pending → False.
    Per-launch tracking was measured and rejected by task 7127; the numbers
    live at
    shared/tests/test_cli_invoke_background.py::TestDeliveredNotificationIsAReap::test_earlier_completion_after_later_launch_is_false_documented_gap.
    """
    if not records:
        return False
    final_event: _BackgroundEvent | None = None
    for event in _background_events(records):
        final_event = event
    return final_event is _BackgroundEvent.LAUNCH


# The CLI writes this in place of a model name on records it synthesised
# itself rather than received from a model.
_SYNTHETIC_MODEL_SENTINEL = '<synthetic>'


def detect_transcript_model_id(records: list[dict]) -> str | None:
    """Return the exact model id the CLI actually served, from *records*.

    Reads the non-empty string ``model`` field (via ``_record_field``) of each
    ``type == 'assistant'`` record, skipping malformed records rather than
    raising, and discards :data:`_SYNTHETIC_MODEL_SENTINEL` as absent.

    Returns the LAST surviving id, or None when no record carries one.  Last
    over first because a run that fails over or is downgraded mid-flight ends
    on the model that actually produced its final output.

    Pure and total — operates on already-parsed records, so it costs no I/O at
    a seam that has already read them.
    """
    found: str | None = None
    for record in records:
        if not isinstance(record, dict) or record.get('type') != 'assistant':
            continue
        model = _record_field(record, 'model', _is_non_empty_str)
        if model is not None and model != _SYNTHETIC_MODEL_SENTINEL:
            found = model
    return found


def detect_resumable_progress(records: list[dict] | None) -> bool:
    """Return True when the transcript *records* hold work worth CONTINUING.

    The question the cap-hit resume branch must answer after "can I reach the
    transcript?": does that transcript record anything to continue?  A session
    capped before it made any tool call has a perfectly reachable transcript
    holding only a statement of intent, and resuming it injects
    CAP_HIT_RESUME_PROMPT ("continue where you left off") pointing at nothing.

    SCOPE — what this does NOT cover.  Legibility census 2026-08-16 §1.2
    (session 4396db7a) is the ADJACENT sighting that named the failure mode; it
    is NOT a specimen this predicate catches, and 4274 does not close it.  That
    session spawned an Agent-tool sub-agent, and a sub-agent's turns are written
    to a sidecar ``<session_id>/subagents/agent-*.jsonl`` carrying the PARENT's
    ``sessionId`` — never a separately-addressable session file, and not
    reachable by ``_resolve_transcript_path``'s ``projects/*/<id>.jsonl`` glob.
    The parent chain that ``read_transcript_records`` DOES read therefore
    necessarily holds the ``Task``/``Agent`` ``tool_use`` block that spawned the
    sub-agent (measured 2026-08-29: in all 6 of 89 orchestrator transcripts that
    spawned sub-agents, spanning CLI 2.1.215-2.1.251, that block is in the
    non-sidechain parent chain; 0 of 89 parent files contain sidechain records
    at all).  This predicate returns True on that shape by construction.  The
    census declined to file a task for 1.2 (§4) and left the remedy with task
    **2561**'s runner-side persistence protocol; that ownership stands.

    What this DOES cover is the adjacent class the same RCA exposes: a
    TOP-LEVEL session capped before it made any tool call, which
    :func:`invoke_with_cap_retry` would otherwise hand CAP_HIT_RESUME_PROMPT's
    false continuity claim.

    "Progress" = at least one assistant ``tool_use`` block, OR more than one
    assistant turn.  tool_use is the only durable evidence in a transcript that
    the agent DID something rather than narrated an intention; the second
    disjunct deliberately protects prose-only workers (synthesis, judge, review
    agents) whose accumulated reasoning IS the thing worth resuming.

    Contract — the False case is narrow BY CONSTRUCTION.  Returns False only
    when emptiness is affirmatively PROVEN: *records* is a non-None list AND it
    contains zero assistant ``tool_use`` blocks AND at most one assistant
    record.  Returns True in every other case.

    FAIL-SAFE DIRECTION (load-bearing, and the inverse of
    :func:`detect_ended_awaiting_background`'s).  This predicate can only ever
    cause a resume→fresh DOWNGRADE, and a wrong downgrade DISCARDS REAL AGENT
    WORK — strictly worse than the confusing-but-harmless prompt it exists to
    prevent.  So every ambiguity resolves to True (resume, today's behaviour):

    - ``None`` records (unreadable/absent transcript) → True;
    - non-dict records, non-list content, non-dict blocks, blocks missing
      ``type``, unknown block types, unknown nestings → skipped as
      unclassifiable, never raise, and never counted as evidence of emptiness.

    Tolerant to both transcript content nestings:
    ``record['message']['content']`` (the real CLI shape) and a flat
    ``record['content']`` — mirroring
    :func:`detect_ended_awaiting_background`'s walk.
    """
    if records is None:
        return True
    ambiguous = False
    assistant_count = 0
    tool_use_count = 0
    for record in records:
        if not isinstance(record, dict):
            # Unclassifiable: this could itself have been an assistant turn, so
            # it can never contribute to a proof of emptiness.
            ambiguous = True
            continue
        if record.get('type') != 'assistant':
            continue
        assistant_count += 1
        message = record.get('message')
        if isinstance(message, dict) and isinstance(message.get('content'), list):
            blocks = message['content']
        elif isinstance(record.get('content'), list):
            blocks = record['content']
        else:
            # An assistant record whose content shape we do not recognise may
            # well contain tool calls we cannot see.
            ambiguous = True
            continue
        for block in blocks:
            if not isinstance(block, dict):
                ambiguous = True
                continue
            btype = block.get('type')
            if btype == 'tool_use':
                tool_use_count += 1
            elif btype != 'text':
                # Any block type this predicate does not model (a missing
                # 'type', 'server_tool_use', 'thinking') might be work; only a
                # plain text block is positive evidence of prose.
                #
                # 'thinking' is NOT a future shape — it is in current
                # transcripts, and it is why this guard's real-world coverage
                # is partial.  Measured 2026-08-29 over the 89 orchestrator
                # agent transcripts under
                # .worktrees/*/.task/claude-config-*/projects/ (CLI
                # 2.1.215-2.1.251): 89 of 89 contain 'thinking' blocks (1,939
                # total), and the FIRST assistant record's only block type is
                # 'thinking' in 29 of 89.  Replaying each transcript truncated
                # to its first assistant record — the exact "capped before any
                # work" shape this predicate exists for — the predicate returns
                # False (fires) on 60 of 89 and True (silently INERT, resumes
                # anyway) on the 29 whose opening turn is a thinking block.  Do
                # not over-read the guard's coverage: roughly a third of the
                # real population is unprotected today.
                #
                # Modelling 'thinking' as not-work would WIDEN the False branch,
                # and a wrong widening DISCARDS REAL AGENT WORK — a design
                # change, not a fix.  Abstaining is the safe direction and
                # stays.
                ambiguous = True
    if ambiguous:
        return True
    return not (tool_use_count == 0 and assistant_count <= 1)


def resumable_progress_for_session(
    config_dir: Path,
    session_id: str,
) -> bool:
    """Return True when *session_id*'s on-disk transcript holds work worth
    CONTINUING — the second half of cap-hit resume eligibility, after
    :func:`transcript_exists` answers "can I reach it at all?".

    Mirrors ``ended_awaiting_background_for_session``' shape: delegate all I/O
    to ``read_transcript_records`` (which already owns the version-robust
    glob-by-session-id lookup, tolerant JSONL parsing that skips the truncated
    final line a SIGKILL leaves, and a never-raises contract), then apply the
    pure ``detect_resumable_progress`` detector.  Never raises.

    Unlike its background sibling this wrapper passes ``None`` STRAIGHT THROUGH
    to the predicate instead of short-circuiting, because the fail-safe
    direction is INVERTED: the background detector fails safe to False to avoid
    downgrading a genuine success, whereas this one fails safe to True to avoid
    discarding real work.  An unreadable transcript therefore resumes.
    """
    records = read_transcript_records(config_dir, session_id)
    return detect_resumable_progress(records)


def ended_awaiting_background_for_session(
    config_dir: Path,
    session_id: str,
) -> bool:
    """Return True when *session_id*'s on-disk transcript ended its turn with a
    still-pending background task (a confirmed background launch; see
    ``detect_ended_awaiting_background`` for the contract).

    Mirrors ``count_transcript_turns``' shape: delegate to
    ``read_transcript_records``; if it returns None (transcript not located or a
    catastrophic read error) return False (fail-safe — an unreadable transcript
    must never downgrade a success on ambiguous data); otherwise apply the pure
    ``detect_ended_awaiting_background`` detector.  Never raises.
    """
    records = read_transcript_records(config_dir, session_id)
    if records is None:
        return False
    return detect_ended_awaiting_background(records)


def transcript_model_id_for_session(
    config_dir: Path,
    session_id: str,
) -> str | None:
    """Return the exact model id served for *session_id*, read from its transcript.

    Mirrors ``ended_awaiting_background_for_session``' shape: delegate to
    ``read_transcript_records``; if it returns None (transcript not located or
    a catastrophic read error) return None; otherwise apply the pure
    :func:`detect_transcript_model_id` detector.  Never raises — an
    unattributable run records NULL, which reads correctly as "not recorded",
    rather than failing the invocation over telemetry.

    ``run_cli_subprocess`` does not call this: it already holds the parsed
    records and applies the pure detector to them directly.
    """
    records = read_transcript_records(config_dir, session_id)
    if records is None:
        return None
    return detect_transcript_model_id(records)


@dataclass(frozen=True)
class TranscriptEvidence:
    """What a run did, as recorded in its transcript.

    - ``assistant_turns``: the turn count ``count_transcript_turns`` reports.
    - ``accepted_schema_payload``: the ``data`` of the last ``structured_output``
      attachment, i.e. the CLI's record that it accepted a ``StructuredOutput``
      call against the schema, else None. A rejected or merely attempted call
      (schema mismatch, unparseable input, permission denial, or killed before
      validation) has none.
    - ``other_tool_uses``: every tool_use name other than ``StructuredOutput``,
      in transcript order, duplicates kept.
    """

    assistant_turns: int
    accepted_schema_payload: dict | None
    other_tool_uses: tuple[str, ...]


def _accepted_schema_output(record: object) -> dict | None:
    """Return the verdict *record* shows the CLI accepted, else None. Never raises."""
    if not isinstance(record, dict) or record.get('type') != 'attachment':
        return None
    attachment = record.get('attachment')
    if not isinstance(attachment, dict) or attachment.get('type') != _SCHEMA_OUTPUT_ATTACHMENT:
        return None
    data = attachment.get('data')
    return data if isinstance(data, dict) else None


def _tool_use_names(record: dict) -> list[str]:
    """Return the name of every well-formed tool_use block in *record*."""
    return [
        block['name'] for block in _content_blocks(record)
        if isinstance(block, dict)
        and block.get('type') == 'tool_use'
        and isinstance(block.get('name'), str)
    ]


def transcript_evidence(records: list[dict]) -> TranscriptEvidence:
    """Summarise transcript *records* as :class:`TranscriptEvidence`.

    Recovers evidence from a run whose stdout never arrived (a killed
    process), so it complements ``parse_claude_output``'s stdout-based
    ``schema_salvaged`` path rather than duplicating it. The payload is taken
    from the CLI's acceptance record, never from the model's tool_use input.
    Pure: whether to trust a recovered payload is the caller's decision. Only
    assistant records count as turns, and malformed records and blocks are
    skipped without raising.
    """
    assistant_turns = 0
    accepted_schema_payload: dict | None = None
    other_tool_uses: list[str] = []
    for record in records:
        accepted = _accepted_schema_output(record)
        if accepted is not None:
            accepted_schema_payload = accepted
            continue
        if not _is_assistant_turn(record):
            continue
        assistant_turns += 1
        other_tool_uses += [
            name for name in _tool_use_names(record) if name != _SCHEMA_OUTPUT_TOOL
        ]
    return TranscriptEvidence(assistant_turns, accepted_schema_payload, tuple(other_tool_uses))


def transcript_evidence_for_session(
    config_dir: Path,
    session_id: str,
) -> TranscriptEvidence | None:
    """Return :func:`transcript_evidence` for *session_id*'s on-disk transcript.

    Delegates all I/O to ``read_transcript_records``. Returns None when no
    transcript can be read, so a missing transcript is never reported as
    empty evidence. Never raises.
    """
    records = read_transcript_records(config_dir, session_id)
    if records is None:
        return None
    return transcript_evidence(records)


def is_zero_output_timeout(result: AgentResult) -> bool:
    """Return True when *result* is a fresh-invocation zero-output CLI wedge.

    Classification is transcript-authoritative when ``transcript_turns`` is
    available (i.e. not None):

    - ``transcript_turns == 0`` → True  (no real work; genuine pre-turn wedge)
    - ``transcript_turns > 0``  → False (work was done; reify-4415 case)

    When ``transcript_turns is None`` (transcript not read or not available),
    falls back to the legacy heuristic: ``turns == 0 and cost_usd == 0.0``.
    An unreadable transcript NEVER upgrades a wedge to "progress" — the None
    case always degrades to today's conservative behavior (PRD decision #3).

    The predicate is the single canonical definition shared by:

    - The RESUME-variant wedge guard in ``invoke_with_cap_retry`` (~line 644,
      task 1532): clears the wedged ``resume_session_id`` so the cap-retry
      loop does not re-resume an orphaned provider session.

    - The FRESH-invocation circuit breaker in ``workflow._execute_iterations``
      (task 1739): fast-fails to BLOCKED after
      ``config.max_consecutive_zero_output_timeouts`` consecutive such results
      instead of burning the full ``max_execute_iterations`` budget (~3.3h).

    Root causes:
    - reify-4429 (2026-06-11): 10/10 implementer iterations hung pre-first-turn
      with no recoverable session state → zero_output_timeout True (correct).
    - reify-4415: 43 assistant turns over 1198s, killed mid-work → zero turns
      and cost in JSON output → previously mis-classified as wedge (now fixed
      when transcript_turns is stamped by run_cli_subprocess).
    """
    if not result.timed_out:
        return False
    if result.transcript_turns is not None:
        return result.transcript_turns == 0
    # Legacy fallback: transcript not available — use JSON-output fields.
    # Log so that 'transcript not located for a possibly-productive run' is
    # diagnosable rather than silently degrading to the conservative wedge path.
    logger.debug(
        'is_zero_output_timeout: timed_out=True but transcript_turns=None '
        '(transcript could not be located for session %r) — '
        'falling back to legacy turns==0 and cost_usd==0.0 heuristic',
        result.session_id,
    )
    return result.turns == 0 and result.cost_usd == 0.0


def is_timed_out_with_progress(result: AgentResult) -> bool:
    """Return True when *result* is a timed-out run that did real agentic work.

    Specifically: ``timed_out=True`` and ``transcript_turns > 0``.  This is the
    complement of ``is_zero_output_timeout`` when ``transcript_turns is not
    None``.

    Mutual-exclusivity invariant: when ``result.timed_out`` is True and
    ``result.transcript_turns is not None``, exactly one of
    {``is_zero_output_timeout``, ``is_timed_out_with_progress``} returns True.

    Callers:
    - ``steward._is_empty_output``: guards against misclassifying a productive
      SIGTERM-killed run (subtype=error_empty_output) as "no real work done".
    - ``workflow._capture_zero_output_evidence``: enriches the evidence JSON.
    - task γ: decides whether to resume a killed productive run.
    """
    return result.timed_out and (result.transcript_turns or 0) > 0


def _stderr_carries_any(stderr: str, markers: Sequence[str]) -> bool:
    """Case-insensitive scan of *stderr* for any of the lower-case *markers*."""
    if not stderr:
        return False
    stderr_lower = stderr.lower()
    return any(marker in stderr_lower for marker in markers)


def _stderr_has_cli_input_required(stderr: str) -> bool:
    """Case-insensitive scan of *stderr* for the CLI's input-required error.

    The single place the marker table is consulted, shared by
    ``is_cli_invocation_rejected`` (which takes an ``AgentResult``) and
    ``parse_claude_output`` (which only has a ``SubprocessResult``), so the
    subtype and the predicate can never disagree about what the marker is.
    """
    # Lazy (function-local) import — see the identical note in
    # classify_agent_failure: invocation_outcome imports cli_invoke at module
    # top, so a module-top import here would create a circular import.
    from shared.invocation_outcome import CLI_INPUT_REQUIRED_MARKERS

    return _stderr_carries_any(stderr, CLI_INPUT_REQUIRED_MARKERS)


def _stderr_cause_line(stderr: str, markers: Sequence[str]) -> str:
    """Extract the operator-facing CAUSE line for a pre-turn CLI rejection.

    The CLI's own stderr is the ONLY evidence of what actually happened, so
    this returns REAL OBSERVED TEXT or an explicit absence marker — never an
    invented explanation.  Preference order:

    1. the first stderr line carrying one of the lower-case *markers* (the
       CLI's verbatim error);
    2. the LAST non-empty stderr line (defensive: a caller stamped the subtype
       by hand, or the CLI's wording drifted off the marker table — either way
       the tail is the closest thing to a real cause we observed);
    3. ``'<no stderr captured>'`` when stderr is empty — an explicit statement
       that nothing was observed, which is the honest degradation.  Fabricating
       a plausible-sounding cause here would be exactly the laundering this
       task exists to remove.
    """
    lines = [line.strip() for line in (stderr or '').splitlines()]
    non_empty = [line for line in lines if line]
    for line in non_empty:
        if _stderr_carries_any(line, markers):
            return line
    if non_empty:
        return non_empty[-1]
    return '<no stderr captured>'


def _cli_input_rejection_cause(stderr: str) -> str:
    """The cause line of an input-required rejection (``CLI_INPUT_REQUIRED_MARKERS``)."""
    # Lazy (function-local) import — see _stderr_has_cli_input_required.
    from shared.invocation_outcome import CLI_INPUT_REQUIRED_MARKERS

    return _stderr_cause_line(stderr, CLI_INPUT_REQUIRED_MARKERS)


def _resume_rejection_cause(stderr: str) -> str:
    """The cause line of a rejected ``--resume`` (``RESUME_REJECTED_MARKERS``)."""
    # Lazy (function-local) import — see _stderr_has_cli_input_required.
    from shared.invocation_outcome import RESUME_REJECTED_MARKERS

    return _stderr_cause_line(stderr, RESUME_REJECTED_MARKERS)


def _is_pre_turn_failure(result: AgentResult) -> bool:
    """A failed, un-killed run that took no model turn and billed nothing.

    The shared precondition of every pre-turn rejection predicate; each adds
    only the stderr evidence naming WHICH rejection it was.
    """
    return (
        not result.success
        and not result.timed_out
        and result.turns == 0
        and result.cost_usd == 0.0
    )


def is_cli_invocation_rejected(result: AgentResult) -> bool:
    """Return True when the CLI rejected the invocation BEFORE any model turn.

    The signature is a pre-first-turn *transport* rejection: ``success=False``,
    ``timed_out=False``, ``turns == 0``, ``cost_usd == 0.0``, and a stderr
    carrying one of ``CLI_INPUT_REQUIRED_MARKERS``.  The agent was never asked
    anything — nothing was billed and no work was done — so the run is a free
    retry candidate rather than an agent failure.

    Observed payload (esc-3118-1, 2026-07-28 ~16:31Z)::

        Warning: no stdin data received in 3s, proceeding without it. ...
        Error: Input must be provided either through stdin or as a prompt
        argument when using --print

    with ``turns=0``, ``cost_usd=0.0``, ``duration_ms=17331``,
    ``timed_out=False``, and empty stdout.

    CAUSE CONFIRMED AND FIXED (task 3147) — do not re-investigate.  The
    observed payload above was reproduced against the real CLI (v2.1.226) and
    against ``run_cli_subprocess`` itself: the spawn path passed a bare
    ``stdin=PIPE`` and left the prompt to be written by the EVENT LOOP after
    ``execve``, so any loop stall past the CLI's ~3s stdin deadline lost the
    run.  (The otherwise-puzzling multi-second ``duration_ms`` on a run that
    never reached a turn is the CLI's teardown, which runs long AFTER it has
    already given up on stdin.)  The fix pre-materializes the payload into an
    fd before spawn on BOTH runners — see ``_materialize_stdin``.  What can
    still legitimately arrive here is the deterministic family: a blank
    prompt, a broken argv, or a wrapper that never pipes stdin.

    Deliberately contrasted with ``is_zero_output_timeout``: that predicate is
    keyed to the TIMEOUT family (it returns False immediately unless
    ``result.timed_out``), so it always misses this failure — which is exactly
    why no timeout-keyed consumer (the resume wedge guard, the workflow
    circuit breaker) ever caught the observed incident.  A killed run is not a
    pre-turn rejection: when ``timed_out`` is set the timeout predicates stay
    authoritative and this one returns False even if the marker text is
    present on stderr.

    EVIDENCE (either suffices, both mean the same thing):

    - ``result.subtype == 'error_cli_input_rejected'`` — the subtype
      ``parse_claude_output`` mints for exactly this shape, so a result that
      has already been adjudicated stays adjudicated;
    - the stderr marker scan — catches a rejection that ``parse_claude_output``
      could not label, e.g. one that happened to emit some stdout and so never
      entered the empty-stdout branch where the subtype is minted.

    Accepting BOTH is what keeps this predicate (the retry policy) and
    ``classify_agent_failure``'s CLI_INPUT_REJECTED rule (the taxonomy) from
    disagreeing about what happened: that rule consults this predicate, and
    this predicate accepts that rule's subtype, so neither can claim a result
    the other rejects.  See ``TestPredicateAndClassifierAgree``.

    ONE deliberate asymmetry remains, pinned there too: a hand-stamped subtype
    on a run that observably BILLED (turns/cost above zero — unreachable from
    ``parse_claude_output``, which mints that subtype only when stdout is
    empty and therefore turns/cost were never parsed) is still classified
    CLI_INPUT_REJECTED but is NOT retried.  This predicate gates an ACTION
    with a cost, so on contradictory evidence it declines; stricter on the
    acting side is the safe direction.
    """
    if not _is_pre_turn_failure(result):
        return False
    return (
        result.subtype == 'error_cli_input_rejected'
        or _stderr_has_cli_input_required(result.stderr)
    )


def is_resume_rejected(result: AgentResult) -> bool:
    """Return True when the CLI rejected an armed ``--resume`` before any model turn.

    The signature is the CLI's own "no conversation found" statement on
    stderr (``RESUME_REJECTED_MARKERS``; the measured payload is
    ``shared/src/shared/testing_resume_rejection.py::measured_resume_rejection``)
    on a run that was not a success, did not time out, and took no turn and
    billed nothing.  Any evidence of work vetoes the marker: this gates
    discarding the session, so on contradictory evidence it declines, as
    ``is_cli_invocation_rejected`` does.
    ``transcript_turns`` is deliberately not consulted: on a resume it counts
    the PRIOR turns of the transcript being resumed, not this process's work.
    """
    if not _is_pre_turn_failure(result):
        return False
    # Lazy (function-local) import — see _stderr_has_cli_input_required.
    from shared.invocation_outcome import RESUME_REJECTED_MARKERS

    return _stderr_carries_any(result.stderr, RESUME_REJECTED_MARKERS)


def require_non_blank_prompt(
    prompt: str | None, *, context: str, detail: str = ''
) -> None:
    """Raise ``ValueError`` when *prompt* is None, empty, or whitespace-only.

    The other half of the esc-3118-1 fix: make the "prompt never reached the
    CLI" failure impossible to cause from OUR side.

    The claude backend is 100% stdin-dependent.  ``build_claude_argv`` emits
    ``cmd = [<resolved claude binary>, '--print', '--output-format', 'json']`` and NEVER
    appends a positional prompt or a ``-`` stdin marker (unlike the codex
    backend in ``orchestrator/agents/invoke.py``, which passes its own input
    argument).  The prompt is delivered solely on stdin — ``stdin_data =
    prompt.encode()``, pre-materialized into an unlinked temp file and handed
    to the child as an already-open fd (task 3147; see ``_materialize_stdin``)
    — and a blank one is delivered just as happily as a real one.  The CLI
    then exits on argument validation with an opaque
    "Input must be provided either through stdin or as a prompt argument"
    error, zero-cost and zero-turn, with no indication that WE sent nothing.

    That argv shape is why this guard is load-bearing and why the delivery
    mechanism may never move to argv: with no positional prompt and no ``-``
    marker, the CLI cannot distinguish "empty input" from "no input", so both
    a blank prompt and (before 3147) an undelivered one produced the identical
    opaque error.  Pinned by ``test_argv_never_carries_the_user_prompt``.

    Called at every boundary that can originate an invocation, so the failure
    surfaces at the caller that built the blank prompt — with *context* naming
    it — instead of as an unattributable CLI error many layers away.

    THE SINGLE raise site for "blank prompt" across this module, deliberately:
    a caller that wants to defensively handle "I built a blank prompt" catches
    ONE exception type, and it does not vary with an unrelated flag.  The
    ``invoke_with_cap_retry`` resume branch — which previously raised its own
    hand-rolled ``TypeError`` for the same caller bug — delegates here and
    passes its resume-specific rationale as *detail* rather than forking the
    type.  *detail*, when given, is appended to the standard message.

    None is accepted and rejected loudly (not an ``AttributeError``): an
    explicitly-passed ``prompt=None`` is precisely the shape this guard exists
    to catch.
    """
    if prompt is None or not prompt.strip():
        message = (
            f'{context}: prompt must be a non-empty, non-whitespace string. '
            f'The claude CLI receives the prompt ONLY via stdin (the argv carries '
            f'no positional prompt), so a blank prompt is piped silently and the '
            f'CLI rejects the invocation before any model turn with an opaque '
            f'argument error (esc-3118-1). Got {prompt!r}.'
        )
        if detail:
            message = f'{message}  {detail}'
        raise ValueError(message)


def _should_retry_cli_input_rejected(result: AgentResult, retries_used: int) -> bool:
    """The SINGLE definition of the pre-turn-rejection retry policy.

    Called by both ``invoke_with_cap_retry`` dispatch sites — the gated
    ``while True`` loop and the ``usage_gate is None`` fast path — so the
    ceiling can never drift between them.
    """
    return is_cli_invocation_rejected(result) and retries_used < _MAX_CLI_INPUT_REJECTED_RETRIES


def is_server_error_status(status: int | None) -> TypeGuard[int]:
    """Return True when *status* is a server-side HTTP error (5xx).

    PRD contract C1 (plans/server-side-api-error-handling-prd.md): a 5xx —
    including 529 "Overloaded" — is a PROVIDER-side failure.  It is not
    account-scoped and not caused by anything local, so it must be routed to
    the transient-requeue lane rather than to cap/auth accounting.

    This is the single canonical definition (INV-5) shared by:

    - The ``ServerError`` tier in ``shared.invocation_outcome.
      classify_invocation`` (ranked below CapHit/NearCap, above
      ZeroOutputWedge).
    - ``classify_agent_failure``'s 5xx rule, which emits the verbatim
      ``agent API error: HTTP <status>`` marker.
    - Via ``shared``'s re-export, the orchestrator scheduler / workflow
      consumers landing in PRD tasks beta/gamma/delta.

    Every one of those callers must call THIS function rather than inline a
    ``500 <= n <= 599`` check, so the band has exactly one definition.

    ``None`` means "no structured status was reported" and is False — the
    absence of evidence is never evidence of a server error.

    4xx statuses deliberately fall OUTSIDE this band so the existing routing is
    untouched: 401/403 stay with ``AuthFailed``, 404 with ``ModelNotFound``,
    and 429 keeps its cap carve-out.

    Typed as a ``TypeGuard`` (a plain ``bool`` at runtime) so a True result
    also narrows ``int | None`` to ``int`` for the caller — the same narrowing
    the inline ``== 404`` / ``in (401, 403)`` status checks in
    ``classify_invocation`` already give, which is what lets the ``ServerError``
    tier pass ``result.api_error_status`` straight to ``ServerError(status=...)``.
    """
    return status is not None and 500 <= status <= 599


class AgentFailureKind(enum.StrEnum):
    """Classification of an AgentResult.  SUCCESS is the non-failure case."""

    SUCCESS = 'success'
    ENDED_AWAITING_BACKGROUND = 'ended_awaiting_background'
    MAX_TURNS = 'max_turns'
    BUDGET = 'budget'
    EMPTY_OUTPUT = 'empty_output'
    CLI_INPUT_REJECTED = 'cli_input_rejected'
    API_ERROR = 'api_error'
    MODEL_NOT_FOUND = 'model_not_found'
    TIMED_OUT = 'timed_out'
    STRUCTURAL = 'structural'
    API_REFUSAL = 'api_refusal'
    UNKNOWN = 'unknown'


_REFUSAL_STOP_REASON = 'refusal'

_DIAGNOSTIC_PROC_TREE_CHARS = 4000


@dataclass
class AgentFailureClass:
    """Operator-facing classification of a failed (or succeeded-via-salvage) agent run.

    - ``kind``: machine-readable classification; drives retry/escalation policy.
    - ``summary``: one-line description suitable for escalation summaries.
    - ``diagnostic_detail``: multi-line dump of every diagnostic signal
      available on the underlying ``AgentResult``, for escalation detail
      fields.  Never silently drops signals, even when ``kind == UNKNOWN``.
    """

    kind: AgentFailureKind
    summary: str
    diagnostic_detail: str


def _ceiling_reported_by_subtype(result: AgentResult) -> CapReason | None:
    """The configured ceiling that *result*'s CLI subtype says ended the run, or None."""
    if result.subtype == BUDGET_EXHAUSTED_SUBTYPE:
        return CapReason.BUDGET
    if result.subtype == 'error_max_turns':
        return CapReason.TURNS
    return None


def classify_agent_failure(result: AgentResult) -> AgentFailureClass:
    """Classify an ``AgentResult`` for the steward / escalation layer.

    The decision rules fire in order — the first match wins:

    1. ``classify_invocation(result, strict_confirm=True)`` is ``OK``
       (mirrors ``result.success``) → ``SUCCESS``.
    2. ``result.ended_awaiting_background`` → ``ENDED_AWAITING_BACKGROUND``
       (the run ended its turn while a background task it started was still
       pending; ``parse_claude_output`` already downgraded ``success`` to
       False, so this sits immediately below the OK check — it can never
       shadow a genuine success — and above the timeout rule, which it cannot
       shadow either since the two flags are mutually exclusive by
       construction: the timeout path never sets this flag).
    3. ``is_server_error_status(result.api_error_status)`` → ``API_ERROR``
       (task 3314, plans/server-side-api-error-handling-prd.md). Placed
       ABOVE the timeout rule: a watchdog SIGTERM kill flushes the CLI's
       result JSON with ``api_error_status`` set (2026-07-29 incident), so
       ranking ``timed_out`` first discarded the 5xx evidence and misfiled a
       provider outage as a zero-output wedge — and the
       ``agent API error: HTTP <status>`` marker the scheduler's transient
       requeue lane keys on was never produced. The summary's prefix is that
       verbatim marker; a free-form kill-context suffix is appended only when
       ``result.timed_out``, so the non-timed-out summary is unchanged.
       This rule outranks rule 4 ONLY: it yields to rule 4's productive-kill
       branch and to rules 5 and 6, which sit below rule 4 in source order
       but ABOVE this rule in precedence (each says why), so it behaves as
       rule "3.5".
    4. ``result.timed_out`` → ``TIMED_OUT`` (summary distinguishes a
       PRODUCTIVE kill — ``transcript_turns > 0`` — from a no-progress wedge;
       see ``is_timed_out_with_progress``/reify-4827). A productive kill
       keeps this kind even when a 5xx status rode along (rule 3 defers to
       it): the wall-clock ceiling, not the provider, is what ended a run
       that did real agentic work, and downstream consumers key on
       ``TIMED_OUT`` for that (``dry_run_unblock``'s infra-failure kinds,
       the scheduler's genuine — not transient — requeue lane).
    5. ``_ceiling_reported_by_subtype`` names a configured ceiling:
       ``CapReason.TURNS`` (subtype ``'error_max_turns'``) → ``MAX_TURNS``
       (high ``turns`` + non-zero ``output_tokens`` but empty ``output``), or
       ``CapReason.BUDGET`` (subtype ``BUDGET_EXHAUSTED_SUBTYPE``, the CLI's
       own ``--max-budget-usd`` ceiling) → ``BUDGET``. BUDGET ranks above
       rules 6 and 7 because a budget abort proves the API accepted the
       request, so the model resolved and the account was live.
       Rule 3 defers to this because the ceiling, not the provider, ended a
       run the API had accepted, so either kind survives an incidental 5xx
       — which keeps saturation detectable (workflow
       ``_stamp_simple_saturated``).
    6. the outcome is ``ModelNotFound`` → ``MODEL_NOT_FOUND`` (TERMINAL —
       no cross-account retry; placed ABOVE the ``api_error_status`` rule
       below because a 404 also sets ``api_error_status`` and would
       otherwise be mis-tagged as transient ``API_ERROR``. Rule 3 defers to
       this for the same reason: a ModelNotFound marker alongside a 5xx
       status is terminal for ``invoke_with_cap_retry``, so emitting the
       transient marker for it would tell the scheduler to requeue a run
       the retry loop already gave up on — and the deferral matches
       ``classify_invocation``'s ModelNotFound > ServerError ranking, INV-5).
    7. ``result.api_error_status`` set, OR the outcome is ``AuthFailed`` →
       ``API_ERROR`` (status code in the summary; a pool backend's 401/403
       are failed over by ``invoke_with_cap_retry``'s ``AuthFailed`` branch;
       any other backend's is returned terminally; other 4xx/429 are
       not transient — see ``scheduler.py::is_transient_api_requeue``).
       ``AuthFailed`` ({401, 403}) is a
       strict subset of "api_error_status is not None", so the ``OR`` never
       changes the verdict — it keeps this rule visibly tied to the
       InvocationOutcome contract without narrowing API_ERROR away from
       429, which InvocationOutcome does not model. Since rule 3 landed, only
       NON-5xx statuses ever reach here (a 5xx is claimed above), so this
       rule now covers 4xx/429 exclusively — its verdict for those is
       unchanged.
    8. ``result.subtype == 'error_cli_input_rejected'`` OR
       ``is_cli_invocation_rejected(result)`` → ``CLI_INPUT_REJECTED``
       (task 3143 / esc-3118-1): the CLI rejected the
       invocation on ARGUMENT VALIDATION before any model turn, because no
       prompt ever reached it.  The predicate disjunct keeps this rule and
       the retry policy in ``invoke_with_cap_retry`` from telling an operator
       two different stories about one run — the subtype is minted only
       inside ``parse_claude_output``'s empty-stdout branch, so a rejection
       that emitted some stdout carries no subtype yet still satisfies the
       predicate.  Precedence is unchanged by the disjunct: the predicate
       requires ``not timed_out``, so rule 2 still claims every killed run,
       and rules 3/6/7 still claim a run carrying a server error, a
       ModelNotFound marker or an ``api_error_status``.  Placed immediately ABOVE rule 9 because a
       rejection is a strict, MORE SPECIFIC subset of "empty stdout": both
       arrive with empty output, but only this one means the agent was never
       asked anything.  Ranked below it, the generic rule would claim every
       such run first and launder a transport rejection into the transient
       agent-failure bucket, replacing the only evidence there is (the CLI's
       own stderr line) with the fixed, actively-wrong string 'agent returned
       empty output'.  The summary embeds that stderr line verbatim.
    9. ``result.subtype == 'error_empty_output'`` → ``EMPTY_OUTPUT``
       (may be transient).
    10. ``result.schema_salvaged`` → ``STRUCTURAL`` (schema-salvage: the
       subtype looked like an error but a valid structured output was
       recovered; callers usually treat as success).
    11. ``result.stop_reason == 'refusal'`` → ``API_REFUSAL`` (task 6022): the
       API's usage-policy safeguards refused the call, and the refused session
       cannot be continued.  It sits last so that it only reclassifies results
       that were ``UNKNOWN``, which means no existing kind, and no
       orchestrator routing keyed on one, moves.
    12. otherwise → ``UNKNOWN``.

    ``diagnostic_detail`` always includes: subtype, turns, cost_usd,
    duration_ms, timed_out, transcript_turns, api_error_status, output
    length, last 500 chars of stdout output, and last 500 chars of stderr;
    and proc_tree (head-capped) when the run was killed.
    """
    # Lazy (function-local) import — see the identical note in
    # invoke_with_cap_retry: a module-top import here would create a
    # cli_invoke<->invocation_outcome circular import.
    from shared.invocation_outcome import OK, AuthFailed, ModelNotFound, classify_invocation

    outcome = classify_invocation(result, strict_confirm=True)
    ceiling = _ceiling_reported_by_subtype(result)

    tail_out = result.output[-500:] if result.output else ''
    tail_err = result.stderr[-500:] if result.stderr else ''
    diagnostic_detail = (
        f'subtype={result.subtype!r}\n'
        f'turns={result.turns}\n'
        f'cost_usd={result.cost_usd}\n'
        f'duration_ms={result.duration_ms}\n'
        f'timed_out={result.timed_out}\n'
        f'transcript_turns={result.transcript_turns}\n'
        f'api_error_status={result.api_error_status}\n'
        f'len(output)={len(result.output)}\n'
        f'output (last 500 chars):\n{tail_out}\n'
        f'stderr (last 500 chars):\n{tail_err}'
    )
    if result.proc_tree:
        diagnostic_detail += f'\nproc_tree:\n{result.proc_tree[:_DIAGNOSTIC_PROC_TREE_CHARS]}'
        dropped = len(result.proc_tree) - _DIAGNOSTIC_PROC_TREE_CHARS
        if dropped > 0:
            diagnostic_detail += f'\n… [proc_tree truncated: {dropped} more chars]'

    if isinstance(outcome, OK):
        return AgentFailureClass(
            kind=AgentFailureKind.SUCCESS,
            summary='agent succeeded',
            diagnostic_detail=diagnostic_detail,
        )
    if result.ended_awaiting_background:
        return AgentFailureClass(
            kind=AgentFailureKind.ENDED_AWAITING_BACKGROUND,
            summary=(
                'agent ended its turn awaiting a still-pending backgrounded '
                'task (work abandoned mid-turn)'
            ),
            diagnostic_detail=diagnostic_detail,
        )
    # Server-side (5xx) API failure — ranked ABOVE the timeout rule below.
    # A watchdog SIGTERM kill flushes the CLI's result JSON on the way out, so
    # a timed-out result can still carry hard 5xx evidence; ranking timed_out
    # first threw that evidence away and reported a provider outage as a local
    # zero-output wedge (2026-07-29 incident). Reads is_server_error_status
    # rather than an inline range check so the 5xx band has exactly one
    # definition (INV-5) shared with invocation_outcome's ServerError tier.
    #
    # The `agent API error: HTTP <status>` PREFIX is a cross-module contract:
    # orchestrator scheduler.py's _API_ERROR_REASON_RE searches block_reason
    # for it and reads the status out to route the transient requeue lane, so
    # it must stay verbatim and leading. The kill-context SUFFIX is free-form
    # operator forensics (PRD open question 5) and is emitted only on the
    # timed-out path, which keeps the non-timed-out summary byte-identical to
    # what callers already assert on.
    #
    # The guards confine this rule to outranking the timeout rule: each yields
    # to a rule that sits below it in source order but above it in
    # precedence, and the docstring entry for that rule says why. The
    # progress guard is a deliberate, benign divergence from
    # classify_invocation, which still returns ServerError for a productive
    # kill: in invoke_with_cap_retry the ServerError branch and the
    # progress-timeout guard below it both confirm the slot and break, so
    # the retry loop's behaviour is identical either way.
    if (
        is_server_error_status(result.api_error_status)
        and not is_timed_out_with_progress(result)
        and ceiling is None
        and not isinstance(outcome, ModelNotFound)
    ):
        summary = f'agent API error: HTTP {result.api_error_status}'
        if result.timed_out:
            # Guarded above, so transcript_turns is 0 or None here — never a
            # positive count. Only the 0 case can truthfully claim the kill
            # landed before the first token; None means the transcript was
            # never read, which is not evidence of either.
            elapsed_secs = result.duration_ms // 1000
            if result.transcript_turns == 0:
                summary += f' (killed at {elapsed_secs}s pre-first-token; transcript_turns=0)'
            else:
                summary += f' (killed at {elapsed_secs}s; transcript_turns=unknown)'
        return AgentFailureClass(
            kind=AgentFailureKind.API_ERROR,
            summary=summary,
            diagnostic_detail=diagnostic_detail,
        )
    if result.timed_out:
        # Truthful reporting (task 2360 fix #3): result.turns is always 0 on
        # the empty-stdout timeout path by construction (the CLI's JSON is
        # never parsed), so "(N turns)" was vacuous there — replace it with
        # the transcript-authoritative signal and a productive/wedge
        # distinction so a killed-but-productive run (reify-4827) is never
        # reported as indistinguishable from a genuine no-progress wedge.
        if result.transcript_turns is None:
            progress_desc = (
                'an unreadable transcript (turn count unknown — treated as a wedge, '
                'no progress proven)'
            )
        elif result.transcript_turns > 0:
            progress_desc = f'{result.transcript_turns} transcript turns (productive; not a wedge)'
        else:
            progress_desc = 'no transcript turns (wedge — no progress made)'
        return AgentFailureClass(
            kind=AgentFailureKind.TIMED_OUT,
            summary=(f'agent timed out after {result.duration_ms}ms with {progress_desc}'),
            diagnostic_detail=diagnostic_detail,
        )
    if ceiling is CapReason.TURNS:
        return AgentFailureClass(
            kind=AgentFailureKind.MAX_TURNS,
            summary=(
                f'agent hit max_turns ({result.turns} turns, output_tokens={result.output_tokens})'
            ),
            diagnostic_detail=diagnostic_detail,
        )
    if ceiling is CapReason.BUDGET:
        return AgentFailureClass(
            kind=AgentFailureKind.BUDGET,
            summary=(
                f'agent hit max_budget_usd (cost_usd={result.cost_usd}, {result.turns} turns)'
            ),
            diagnostic_detail=diagnostic_detail,
        )
    if isinstance(outcome, ModelNotFound):
        return AgentFailureClass(
            kind=AgentFailureKind.MODEL_NOT_FOUND,
            summary=(
                f'agent model not available / not found ({outcome.reason}) — '
                f'terminal, no cross-account retry'
            ),
            diagnostic_detail=diagnostic_detail,
        )
    if result.api_error_status is not None or isinstance(outcome, AuthFailed):
        return AgentFailureClass(
            kind=AgentFailureKind.API_ERROR,
            summary=f'agent API error: HTTP {result.api_error_status}',
            diagnostic_detail=diagnostic_detail,
        )
    # Pre-turn CLI rejection — ranked immediately ABOVE the generic
    # empty-output rule below.  A rejection is a strict subset of "empty
    # stdout" (both land here with no output), so ordering these the other way
    # round would have the generic rule claim every rejection first — exactly
    # the laundering task 3143 exists to remove: 'agent returned empty output'
    # asserts we asked the agent something and got nothing back, when in fact
    # the prompt never reached the CLI and no model turn ever ran.  The cause
    # is carried through verbatim from stderr (the only evidence there is)
    # rather than replaced by a fixed string.
    #
    # The `or is_cli_invocation_rejected(...)` disjunct is what keeps the
    # TAXONOMY (this rule) and the RETRY POLICY (that predicate) from
    # disagreeing about what happened: the subtype is minted only inside
    # parse_claude_output's empty-stdout branch, so a rejection that emitted
    # some stdout carries no subtype at all — it would be retried by
    # invoke_with_cap_retry and then reported downstream as EMPTY_OUTPUT,
    # i.e. the two layers telling an operator two different stories about one
    # run.  Consulting the predicate here closes that direction; the predicate
    # accepting this rule's subtype closes the other.
    if result.subtype == 'error_cli_input_rejected' or is_cli_invocation_rejected(result):
        cause = _cli_input_rejection_cause(result.stderr)
        return AgentFailureClass(
            kind=AgentFailureKind.CLI_INPUT_REJECTED,
            summary=(
                'CLI rejected the invocation before any model turn '
                f'(no prompt reached the CLI): {cause}'
            ),
            diagnostic_detail=diagnostic_detail,
        )
    if result.subtype == 'error_empty_output':
        return AgentFailureClass(
            kind=AgentFailureKind.EMPTY_OUTPUT,
            summary='agent returned empty output',
            diagnostic_detail=diagnostic_detail,
        )
    if result.schema_salvaged:
        return AgentFailureClass(
            kind=AgentFailureKind.STRUCTURAL,
            summary='agent succeeded via schema salvage',
            diagnostic_detail=diagnostic_detail,
        )
    if result.stop_reason == _REFUSAL_STOP_REASON:
        return AgentFailureClass(
            kind=AgentFailureKind.API_REFUSAL,
            summary=(
                "agent refused by the API's usage-policy safeguards "
                "(stop_reason='refusal'); the refused session cannot be continued"
            ),
            diagnostic_detail=diagnostic_detail,
        )
    return AgentFailureClass(
        kind=AgentFailureKind.UNKNOWN,
        summary=(f'agent failed: subtype={result.subtype!r} (no specific failure signal)'),
        diagnostic_detail=diagnostic_detail,
    )


def classify_cap_kill(
    result: AgentResult,
    *,
    budget_usd: float | None,
    max_turns: int | None,
    backend: str = 'claude',
) -> CapReason | None:
    """Return which configured ceiling ended *result* — ``CapReason.BUDGET``
    or ``CapReason.TURNS`` — or None when no ceiling did.

    Answers only "which configured ceiling ended the run?", whereas
    :func:`classify_agent_failure` answers "why did this fail?" and ranks
    ``TIMED_OUT`` and ``ENDED_AWAITING_BACKGROUND`` above its ``BUDGET`` and
    ``MAX_TURNS`` kinds.  ``CapReason.ACCOUNT`` is
    not this function's business: an account usage cap is not a configured
    ceiling.

    The CLI subtype is authoritative and is checked first, ungated on
    ``success`` (a schema-salvaged run is reported successful yet was still
    ended at the turn ceiling).  The numeric comparison against *budget_usd* /
    *max_turns* is only a fallback for a FAILED run whose subtype is
    inconclusive: a healthy run that spends its whole budget or uses its last
    turn finished on its own terms.  When both fallbacks fire, budget is
    reported.  A None ceiling disables its fallback, and so does any
    *backend* other than ``'claude'``: the others enforce neither ceiling
    natively (see ``orchestrator/src/orchestrator/agents/invoke.py``), so no
    ceiling can have ended their runs.  Total — never raises.
    """
    ceiling = _ceiling_reported_by_subtype(result)
    if ceiling is not None:
        return ceiling
    if result.success or backend != 'claude':
        return None
    if budget_usd is not None and result.cost_usd >= budget_usd:
        return CapReason.BUDGET
    if max_turns is not None and result.turns >= max_turns:
        return CapReason.TURNS
    return None


def build_failure_message(label: str, result: AgentResult) -> str:
    """Format the canonical '{label} failed: {summary}\\n{diagnostic_detail}' message.

    Thin wrapper around classify_agent_failure that pins the message format
    used by RuntimeError-raising call sites in the reconciliation loop and
    the CLI judge, so the format evolves in one place as
    AgentFailureClass.diagnostic_detail grows.
    """
    cls = classify_agent_failure(result)
    return f'{label} failed: {cls.summary}\n{cls.diagnostic_detail}'


def _to_token_count(v: int | None) -> int | None:
    """Normalise a raw token count from a provider response to ``Optional[int]``.

    ``None`` means the provider did not report a value.  Both ``0`` and
    ``None`` are normalised to ``None`` because zero tokens are impossible in
    practice — if a field is zero it means the provider omitted it.

    This convention prevents silent cost under-reporting caused by treating an
    absent field as ``0`` when summing token counts.

    Usage guidance: use this helper when you need ``Optional[int]`` semantics
    (e.g. accumulating across multiple turns where absence must be distinguished
    from zero).  At arithmetic sites that immediately discard ``None`` via
    ``or 0``, prefer ``value.get('field') or 0`` directly — the roundtrip
    through this helper adds no value there.
    """
    return v or None


def _backend_window_wait_secs(resets_at: datetime | None, hits: int, now: datetime) -> float:
    """Seconds to wait out a non-pool backend's cap window: the cooldown
    doubling per consecutive hit, or until *resets_at* when that is later. The
    floor holds when a named reset has already passed, so a backend that keeps
    naming it is never redispatched back to back."""
    backoff = min(_CAP_HIT_COOLDOWN_SECS * 2 ** (hits - 1), _MAX_CAP_COOLDOWN_SECS)
    if resets_at is None:
        return backoff
    return max(backoff, (resets_at - now).total_seconds())


def _reset_for_fresh_retry(invoke_kwargs: dict[str, Any], original_prompt: str) -> None:
    """Switch the retry loop to a fresh (non-resume) invocation.

    Drops the resume session and its prior total, restores the real task
    prompt, and regenerates a pre-allocated session_id *when one was set* — the
    prior failed attempt may have already committed that UUID to disk, and
    reusing it on a fresh `--session-id` makes the CLI exit instantly with
    'Session ID … is already in use' (the 2026-05-26 reify-3604 wedge).
    Callers that pass no session_id keep none.
    """
    invoke_kwargs.pop('resume_session_id', None)
    invoke_kwargs.pop('resume_prior_total_cost_usd', None)
    invoke_kwargs['prompt'] = original_prompt
    if invoke_kwargs.get('session_id'):
        invoke_kwargs['session_id'] = str(uuid.uuid4())


def _dispatched_session_id(invoke_kwargs: Mapping[str, Any]) -> str | None:
    """The session the next attempt runs, or None when it carries no id.

    Mirrors ``build_claude_argv``: ``--resume <resume_session_id>`` wins over
    ``--session-id <session_id>``.
    """
    return invoke_kwargs.get('resume_session_id') or invoke_kwargs.get('session_id') or None


def _announce_session_start(
    on_session_start: Callable[[str], None] | None, invoke_kwargs: Mapping[str, Any],
) -> None:
    session_id = _dispatched_session_id(invoke_kwargs)
    if on_session_start is not None and session_id is not None:
        on_session_start(session_id)


async def _consult_prompt_builder(
    build_prompt: PromptBuilder, invoke_kwargs: dict[str, Any], label: str,
) -> bool:
    """Ask the caller's builder for the prompt of the re-dispatch about to run.

    Returns False when the builder declines (None).  Otherwise a FRESH
    re-dispatch sends the built string, while a resumed one discards it and
    keeps its continuation prompt.  A builder that raises or builds a blank
    prompt is logged, and the re-dispatch keeps the prompt already in place:
    for a fresh one, the original that ``_reset_for_fresh_retry`` restored.
    """
    try:
        built = await build_prompt()
        if built is None:
            logger.warning(
                f'{label}: prompt builder declined the retry — work no longer '
                f'needed; returning the last attempt unretried',
            )
            return False
        if not invoke_kwargs.get('resume_session_id'):
            require_non_blank_prompt(built, context=f'{label} prompt builder')
            invoke_kwargs['prompt'] = built
    except Exception:
        logger.warning(
            f'{label}: prompt builder failed — re-dispatching without a rebuilt prompt',
            exc_info=True,
        )
    return True


@dataclass(frozen=True)
class SubprocessResult:
    stdout: str
    stderr: str
    returncode: int
    duration_ms: int
    timed_out: bool = False
    proc_tree: str = ''
    transcript_turns: int | None = None
    ended_awaiting_background: bool = False
    """True when the normal-exit transcript ended its turn with a still-pending
    background task (a confirmed background launch; see
    ``detect_ended_awaiting_background`` for the contract); carried into
    AgentResult and used by
    parse_claude_output to downgrade success→failure.  Never set on the
    timeout path (a timed-out run is already non-success)."""
    model_id: str | None = None
    """The exact CLI-served model id read from the transcript on BOTH the
    normal-exit and timeout paths, or None when unavailable; carried verbatim
    into ``AgentResult.model_id``.  Distinct from the caller's lineage alias
    passed in as ``run_cli_subprocess``'s ``model``."""


ArgvWrapper = Callable[[list[str]], list[str]]


@dataclass(frozen=True)
class TranscriptWatch:
    """The claude session transcript ``run_cli_subprocess`` watches for liveness.

    Passing one selects the claude timeout handling: a SIGTERM-flush capture
    and a transcript re-read. ``None`` selects the flat kill of the process
    group that every other backend gets. So ``TranscriptWatch()``, with no
    session to read, is how a caller asks for the claude kill on its own.
    """

    session_id: str | None = None
    config_dir: Path | None = None
    startup_grace_secs: float = 120.0
    working_idle_secs: float | None = None
    absolute_cap_secs: float | None = None

    def __post_init__(self) -> None:
        require_non_negative_bound('TranscriptWatch.startup_grace_secs', self.startup_grace_secs)
        require_non_negative_bound('TranscriptWatch.working_idle_secs', self.working_idle_secs)
        require_non_negative_bound('TranscriptWatch.absolute_cap_secs', self.absolute_cap_secs)


class CliRunner(Protocol):
    """The spawn seam: ``run_cli_subprocess``, or a test double with its signature."""

    async def __call__(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str],
        *,
        backend: str,
        model: str,
        timeout_seconds: float | None = None,
        stdin_data: bytes | None = None,
        wrap_argv: ArgvWrapper | None = None,
        transcript: TranscriptWatch | None = None,
    ) -> SubprocessResult: ...


@dataclass(frozen=True, kw_only=True)
class _DispatchedAttempt:
    """What one dispatched attempt's invocations row records about it.

    Each dispatched attempt gets one frozen record and exactly one row, and
    the row describes that attempt alone, so no field can outlive its attempt:
    even the ceilings it is classified against are the ones it ran under.
    """

    started_at: str
    completed_at: str
    account_name: str
    budget_usd: float | None
    max_turns: int | None
    account_capped: bool = False


async def _save_attempt_row(
    cost_store: CostStore,
    *,
    result: AgentResult,
    attempt: _DispatchedAttempt,
    run_id: str,
    task_id: str,
    project_id: str,
    model: str,
    role: str,
    backend: str,
) -> None:
    """Write *attempt*'s invocations row; a store failure is logged, never raised."""
    # 'account' outranks a ceiling reason: a usage cap ends the run before any
    # configured ceiling could have been reached.  `model` stays
    # the caller's lineage alias so existing GROUP BY model consumers
    # (dashboard/src/dashboard/data/model_role.py, orchestrator digest) are
    # unaffected; the exact served version goes in `model_id` beside it.
    ceiling_reason = classify_cap_kill(
        result, budget_usd=attempt.budget_usd, max_turns=attempt.max_turns, backend=backend,
    )
    capped_reason = CapReason.ACCOUNT if attempt.account_capped else ceiling_reason
    try:
        await cost_store.save_invocation(
            run_id=run_id,
            task_id=task_id or None,
            project_id=project_id,
            account_name=attempt.account_name,
            model=model,
            role=role,
            cost_usd=result.cost_usd,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_create_tokens=result.cache_create_tokens,
            duration_ms=result.duration_ms,
            capped=capped_reason is not None,
            capped_reason=capped_reason,
            model_id=result.model_id,
            started_at=attempt.started_at,
            completed_at=attempt.completed_at,
        )
    except Exception:
        logger.warning('Failed to save invocation cost', exc_info=True)


async def invoke_with_cap_retry(
    usage_gate: UsageGate | None,
    label: str,
    *,
    config_dir: TaskConfigDir | None = None,
    cost_store: CostStore | None = None,
    run_id: str = '',
    task_id: str = '',
    project_id: str = '',
    role: str = '',
    cap_wait_sanity_secs: float | None = _DEFAULT_CAP_WAIT_SANITY_SECS,
    max_cap_retries: int | None = None,
    rebuild_prompt: PromptBuilder | None = None,
    resume_delivers_prompt: bool = False,
    resume_prompt: str | None = None,
    resume_on_cap_hit: bool = True,
    invoke_fn: Callable[..., Awaitable[AgentResult]] | None = None,
    backend: str = 'claude',
    park_on_frozen_pool: bool = True,
    work_class: WorkClassSource | None = None,
    on_session_start: Callable[[str], None] | None = None,
    **invoke_kwargs,
) -> AgentResult:
    """Invoke an agent, retrying on usage-cap hits with account failover.

    Uses exponential backoff: the first pass through all accounts uses the
    base cooldown (5 s).  After each full cycle through every account, the
    cooldown doubles, capped at ``_MAX_CAP_COOLDOWN_SECS`` (300 s).

    On cap hit, if the capped invocation produced a ``session_id``, the
    retry resumes that session via ``--resume`` instead of starting fresh,
    unless the caller passes ``resume_on_cap_hit=False``.
    This preserves all agent progress (tool calls, reasoning) across
    account switches.  Only a resume the CLI rejected before any model turn
    (``is_resume_rejected``) falls back to a fresh invocation with the
    original (or rebuilt) prompt; any other resumed non-success is returned
    like a fresh invocation's result (task 5579).

    Resume eligibility is a TWO-PART rule, and both parts require a
    *config_dir* (without one there is no correct place to glob for the
    transcript, so nothing can be proven and the resume proceeds unchecked):

    1. REACHABLE — a Claude CLI session is a local JSONL file at
       ``<config_dir>/projects/*/<session_id>.jsonl`` and ``--resume`` replays
       it, so a session whose transcript is gone resumes into an effectively
       empty one (``transcript_exists``).
    2. NON-EMPTY — the transcript must record work to CONTINUE: at least one
       assistant tool call, or more than one assistant turn
       (``resumable_progress_for_session``).  Otherwise
       ``CAP_HIT_RESUME_PROMPT`` ("continue where you left off") would point
       at nowhere.

    Failing either part retries FRESH, which sends the real task prompt.
    Both guards fire only on affirmative proof; every ambiguous or unreadable
    transcript resumes, because a wrong downgrade discards real agent work.
    The specific reason is named in the cap-hit warning (``resume_or_fresh``).

    *cap_wait_sanity_secs* is the outer wall-clock bound for cap patience,
    measured from call start.  It bounds the cap-retry loop and, through the
    time left on it, the gate's park on a pool with no admissible account.
    Once it is spent ``AllAccountsCappedException`` is raised so the caller
    can escalate.  Defaults to 14 days (``_DEFAULT_CAP_WAIT_SANITY_SECS``).
    Pass ``None`` to wait indefinitely.  A caller that must not wait that
    long passes its own bound, and names and justifies it beside the call.
    A caller-side ``asyncio.wait_for`` is no substitute, because it cannot
    tell a frozen pool from a slow agent.

    *max_cap_retries* is an optional count-based sibling of
    *cap_wait_sanity_secs*: when the number of consecutive cap hits reaches
    this value, ``AllAccountsCappedException`` is raised (same exception as
    the time-based bound) before the next cooldown sleep.  Defaults to
    ``None``, which preserves the existing patient, count-unbounded wait —
    only *cap_wait_sanity_secs* bounds the retry loop.

    *park_on_frozen_pool* governs the gate's own park when NO account is
    admissible (every one capped or AUTH_FAILED, or a scoped model exhausted
    everywhere).  ``True`` (the default) parks within *cap_wait_sanity_secs*;
    a park that spends it raises ``AllAccountsCappedException`` chained
    ``from`` the gate's ``usage_gate.PoolFrozen`` and carrying it as
    ``pool_frozen``: the snapshot of which accounts were capped and which
    auth-failed.  ``False`` refuses
    to park and lets ``PoolFrozen`` propagate unconverted, for a caller that
    must defer rather than wait and must tell a cap from rejected
    credentials, which will not clear at a reset (task 6042).

    *work_class* is the caller's class for the allowance reserve
    (plans/allowance-reserve-by-account-prd.md §6.1): a ``WorkClass`` or a
    function returning one, forwarded to ``usage_gate.invoke_slot`` only when
    given, so a gate or double that knows nothing of it is called as before.
    ``None`` is background work, recorded as unclassified. A wait on the
    reserve happens inside the gate's park, so it counts nothing toward
    *max_cap_retries*, and a spent park allowance names the reserve and its
    release time rather than a cap.

    Only FAILED results are offered to the cap detector.
    ``UsageGate.detect_cap_hit`` classifies a synthetic ``success=False``
    result, so a successful reply that merely QUOTES a banner would read as a
    cap and bench a healthy account (task 6042).  A genuine cap under
    ``--output-format json`` always arrives with ``is_error`` true at exit 1
    (measured, task 6213), so it fails here; the one exception is a salvaged
    structured payload, which is finished work and is returned.  A successful
    run's near-cap annotation is therefore not recorded (task 7334).

    *rebuild_prompt*, when provided, is a ``PromptBuilder`` awaited with no
    arguments immediately before EVERY re-dispatch — whatever triggered it
    (cap hit, auth failure, wedge, failed resume, pre-turn CLI rejection) —
    and never before the first dispatch, which sends ``prompt`` as the caller
    built it, before any slot wait.  It runs after the cooldown and inside
    the next acquired slot, so what it builds reflects the caller's state at
    dispatch time, not at the start of a long cap wait, and its cost is paid
    while holding that slot.  A FRESH re-dispatch sends the built string; a
    resumed one keeps ``CAP_HIT_RESUME_PROMPT``, so there the builder runs
    only for its decline answer and its string is discarded — a builder
    should decide whether to decline before it builds.  Returning ``None``
    cancels the retry: no further dispatch is made and the last attempt's
    result is returned with ``retry_aborted=True`` and ``success=False``.  A
    builder that raises or builds a blank prompt is logged and the retry
    proceeds on the original prompt rather than aborting the loop.  Defaults
    to ``None``: fresh retries replay the original prompt unchanged.

    *resume_delivers_prompt*, when ``True``, delivers the caller's real
    ``prompt`` on a caller-initiated resume (``resume_session_id`` pre-set
    before the first invocation) instead of overwriting it with
    ``CRASH_RECOVERY_RESUME_PROMPT``.  This is for a *live continuation*,
    where the resumed session must receive NEW content it has not seen yet
    (e.g. the steward's per-escalation continuation prompt).  Defaults to
    ``False``, which preserves the crash-recovery contract used by
    ``workflow._invoke``: a crash-recovered session already holds the full
    task context, so the short crash-recovery continuation prompt is sufficient
    and the real prompt is kept only as ``original_prompt`` for fresh-fallback.

    *resume_prompt* is the continuation a caller-initiated resume's first
    dispatch sends in place of ``prompt``; ``None`` (the default) means
    ``CRASH_RECOVERY_RESUME_PROMPT``.  It is consulted only when
    ``resume_session_id`` is preset, ``prompt`` is still kept as
    ``original_prompt`` for fresh-fallback, and it is mutually exclusive with
    *resume_delivers_prompt* (passing both raises ``ValueError``).

    *resume_on_cap_hit*, when ``True`` (the default), applies the two-part
    resume rule above.  ``False`` makes every cap-hit re-dispatch fresh, for
    a stateless caller whose retry would preserve nothing worth keeping.  It
    governs only the loop's own cap-hit re-arm: the first dispatch still
    honours a preset ``resume_session_id`` (crash recovery); every cap-hit
    re-dispatch is fresh.

    *on_session_start*, when given, is called synchronously immediately
    before EVERY dispatched attempt, with the session that attempt runs
    (``resume_session_id``, else ``session_id``, as read at dispatch).  It is
    never called while the call waits in the gate, and it is skipped for an
    attempt that carries no session id.  An exception from it propagates, and
    that attempt is not dispatched.

    *label* identifies the caller in log messages (e.g. "Module tagging",
    "Task 7 [implementer]").

    When *cost_store* is provided, every dispatched attempt, including a
    superseded one and one followed by a raise, is recorded as its own row via
    ``save_invocation()`` only.  Account events belong to the gate, which
    writes them to its own cost store, so give the gate the same store
    (``shared/src/shared/usage_gate.py::UsageGate._write_cost_event``).

    All keyword arguments are forwarded to ``invoke_claude_agent()``.  When a
    custom *invoke_fn* is supplied, it additionally receives *backend*
    (multi-backend reconnect, PRD harness-backend-reconnect-pi T1) — the
    default ``invoke_claude_agent`` path never does, since it has no
    ``backend`` parameter.

    A pre-turn CLI REJECTION (``is_cli_invocation_rejected``: the prompt never
    reached the child's stdin, so the CLI exited on argument validation before
    contacting the API) is retried FRESH at most
    ``_MAX_CLI_INPUT_REJECTED_RETRIES`` (1) time — nothing was billed and no
    transcript exists, so the retry is free and loses nothing.  The branch sits
    ABOVE the heuristic cap safety-net deliberately: the CLI's stdin wait is
    only 3s, so a fast-exit rejection falls inside that net's sub-5s window and
    would otherwise be converted into a synthetic cap hit, churning the whole
    account pool for a local argument error the API never saw.  Once the budget
    is spent the failed result is returned unchanged for normal steward
    handling — a second consecutive rejection is deterministic, not a glitch.
    """
    model = invoke_kwargs.get('model', 'opus')
    original_prompt = invoke_kwargs.get('prompt', '')
    # Caller-initiated resume contract: when the caller pre-sets resume_session_id
    # (e.g. orchestrator crash recovery), they pass the real task prompt as `prompt`
    # so that `original_prompt` captures it for fresh-fallback restoration.  We
    # immediately overwrite `invoke_kwargs['prompt']` with the continuation named by
    # `resume_prompt` (CRASH_RECOVERY_RESUME_PROMPT when None) so the first
    # subprocess invocation uses the short continuation string.  The
    # resume-rejection branch (below) then correctly restores `original_prompt`
    # (the real task prompt) for any subsequent fresh invocation.
    # `resume_delivers_prompt` opts a live-continuation caller (the steward) out of
    # this swap: its resumed session must receive the real prompt, not a short
    # continuation prompt.
    if resume_delivers_prompt and resume_prompt is not None:
        raise ValueError(
            f'{label}: resume_delivers_prompt and resume_prompt are mutually '
            "exclusive: resume_delivers_prompt sends the caller's prompt, "
            'resume_prompt names a continuation in its place'
        )
    if resume_prompt is not None:
        require_non_blank_prompt(resume_prompt, context=f'{label} resume_prompt')
    if invoke_kwargs.get('resume_session_id'):
        # ONE exception type for "blank prompt" (task 3143 amendment): this
        # branch used to raise its own hand-rolled TypeError, so the SAME
        # caller bug surfaced as TypeError or ValueError depending on an
        # unrelated flag — a caller defending against it had to catch both.
        # Delegating also fixes the None shape: `original_prompt` is
        # `invoke_kwargs.get('prompt', '')`, so an explicitly-passed
        # `prompt=None` used to die on `None.strip()` with an incidental
        # AttributeError instead of this deliberate, well-messaged raise —
        # precisely the shape the guard exists to catch loudly.  The
        # resume-specific rationale rides along as `detail` so nothing is lost.
        require_non_blank_prompt(
            original_prompt,
            context=f'{label} (resume_session_id set)',
            detail=(
                'On a resume invocation the prompt is the real task context '
                'kept for fresh-fallback recovery if the resume fails; passing '
                'an empty or missing prompt silently corrupts that fallback.'
            ),
        )
        if not resume_delivers_prompt:
            invoke_kwargs['prompt'] = (
                CRASH_RECOVERY_RESUME_PROMPT if resume_prompt is None else resume_prompt
            )
    else:
        # Non-resume invocation: the prompt IS the whole request, so a blank one
        # is always a caller bug.  Raised here — before any invoke_slot is
        # acquired — so a blank prompt never consumes an account slot, never
        # burns a dispatch, and never reaches the CLI as an opaque argument
        # error (esc-3118-1).  Same guard, same exception type as the resume
        # branch above; only the context/detail differ, since that branch
        # legitimately overwrites `prompt` with a short continuation string.
        require_non_blank_prompt(invoke_kwargs.get('prompt'), context=f'{label}')
    consecutive_cap_hits = 0
    cli_input_rejected_retries = 0
    num_accounts = max(usage_gate.account_count, 1) if usage_gate else 1
    retry_start = time.monotonic()
    cap_wait_deadline = None if cap_wait_sanity_secs is None else retry_start + cap_wait_sanity_secs
    last_cap_wait_log_at: float | None = None

    def _cap_patience_spent(
        why: str, hits: int, elapsed: float, *, pool_frozen: PoolFrozen | None = None,
    ) -> AllAccountsCappedException:
        """Log why this call's cap patience ran out; return the exception saying so."""
        logger.error(f'{label}: {why}')
        return AllAccountsCappedException(
            retries=hits, elapsed_secs=elapsed, label=label, pool_frozen=pool_frozen,
        )

    def _check_cap_wait(now: float, elapsed: float, cooldown: float, hits: int) -> None:
        """Guard and throttled log for cap-wait iterations.

        Raises AllAccountsCappedException once cap_wait_sanity_secs, measured
        from call start, is spent, or when the count-based max_cap_retries
        bound is reached.
        Emits a structured 'cap_wait' JSON log at most once per _CAP_WAIT_LOG_INTERVAL_SECS.
        Closes over: cap_wait_sanity_secs, max_cap_retries, label, num_accounts,
        usage_gate, last_cap_wait_log_at (nonlocal write).
        """
        nonlocal last_cap_wait_log_at
        if max_cap_retries is not None and hits >= max_cap_retries:
            raise _cap_patience_spent(
                f'max cap-retries bound ({max_cap_retries}) reached after {hits} retries',
                hits, elapsed,
            )
        if cap_wait_sanity_secs is not None and elapsed > cap_wait_sanity_secs:
            raise _cap_patience_spent(
                f'cap-wait sanity bound exceeded after {elapsed:.1f}s '
                f'({hits} retries, {num_accounts} account(s))',
                hits, elapsed,
            )
        if (
            last_cap_wait_log_at is None
            or now - last_cap_wait_log_at >= _CAP_WAIT_LOG_INTERVAL_SECS
        ):
            logger.warning(
                json.dumps(
                    {
                        'event': 'cap_wait',
                        'label': label,
                        'elapsed_s': round(elapsed, 1),
                        'soonest_open_at': (
                            usage_gate.soonest_resets_at.isoformat()
                            if usage_gate and usage_gate.soonest_resets_at
                            else None
                        ),
                        'next_probe_in_s': round(cooldown, 1),
                    },
                    default=str,
                )
            )
            last_cap_wait_log_at = now

    account_name = ''
    # Loop-local, stamped onto the RETURNED result at the single exit below
    # (task 3578).  Must live out here rather than on any individual result:
    # the retry loop rebinds `result` on every pass, so a count written to the
    # failed resume's result object is discarded along with it.
    resume_fallbacks = 0
    # The ids those fallbacks dropped, in order — same lifetime and same
    # reasoning as the counter above.  Kept alongside rather than derived at
    # the exit: by then _reset_for_fresh_retry has already regenerated the
    # pre-allocated session_id, so the lost id is unrecoverable from the
    # returned result.
    resume_fallback_session_ids: list[str] = []
    # Re-dispatches consult the caller's builder; the first dispatch does not.
    dispatches = 0
    retry_aborted = False
    # True from a dispatch until its row is written: before a cap cooldown,
    # before the next dispatch, or in the `finally` that every exit, raising
    # or not, passes through.
    row_owed = False

    def _record_dispatch(started_at: str) -> _DispatchedAttempt:
        """The attempt dispatched at *started_at*; its row is owed from now."""
        nonlocal row_owed
        row_owed = True
        return _DispatchedAttempt(
            started_at=started_at,
            completed_at=datetime.now(UTC).isoformat(),
            account_name=account_name,
            budget_usd=invoke_kwargs.get('max_budget_usd'),
            max_turns=invoke_kwargs.get('max_turns'),
        )

    async def _write_owed_row() -> None:
        """Write the last dispatched attempt's row, once."""
        nonlocal row_owed
        if not row_owed:
            return
        row_owed = False
        if cost_store:
            await _save_attempt_row(
                cost_store,
                result=result,
                attempt=attempt,
                run_id=run_id,
                task_id=task_id,
                project_id=project_id,
                model=model,
                role=role,
                backend=backend,
            )

    async def _cool_down(secs: float) -> None:
        """Wait out a cap with the capped attempt's spend already in the store."""
        await _write_owed_row()
        await asyncio.sleep(secs)

    # Default to Claude-specific invocation when no invoke_fn was provided
    invoke: Callable[..., Awaitable[AgentResult]] = invoke_fn or invoke_claude_agent

    # Multi-backend reconnect (PRD T1, harness-backend-reconnect-pi): forward
    # `backend` into the dispatched call ONLY when a custom invoke_fn (the
    # multi-backend invoke_agent) is supplied. The default invoke_claude_agent
    # path (fused-memory recon/curator, cli_stage_runner.py) has NO `backend`
    # parameter and must NEVER receive the kwarg (Invariant 3, PRD Appendix A).
    if invoke_fn is not None:
        # setdefault (not `=`) is purely defensive: `backend` is a
        # keyword-only parameter of this function, so a caller can never
        # smuggle a pre-existing `backend` key into invoke_kwargs — there is
        # no live override path today. Kept as setdefault so a future
        # invoke_kwargs source that does pre-populate `backend` isn't
        # silently clobbered.
        invoke_kwargs.setdefault('backend', backend)

    # Fast path: no usage gate → no cap retry (there is no account pool to fail
    # over to), but the pre-turn-rejection retry below still applies: it is not
    # an account failure, and this path is taken by the gate-less fused-memory
    # callers (reconciliation, judge, curator) that would otherwise keep eating
    # the failure silently.  Bounded by the SAME
    # _should_retry_cli_input_rejected policy the gated loop uses, so the
    # ceiling can never drift between the two dispatch sites.
    #
    # NOTE: if `resume_session_id` was set by the caller (crash-recovery path),
    # this fast path will attempt the resume but cannot fall back to a fresh
    # invocation on a rejected resume — the resume-rejection branch in the
    # while-loop below only runs when usage_gate is provided.  In practice the
    # orchestrator always supplies a gate, but callers without one should be
    # aware that a rejected resume returns the failure result directly.
    # A pre-turn REJECTION is the one exception, and it is not really an
    # exception to that rule: the CLI exited before contacting the API, so
    # there is no session to preserve and _reset_for_fresh_retry's switch to a
    # fresh invocation discards nothing.
    try:
        if not usage_gate:
            while True:
                if (
                    dispatches
                    and rebuild_prompt is not None
                    and not await _consult_prompt_builder(rebuild_prompt, invoke_kwargs, label)
                ):
                    retry_aborted = True
                    break
                if config_dir:
                    config_dir.recreate_if_missing()
                await _write_owed_row()
                _announce_session_start(on_session_start, invoke_kwargs)
                started_at = datetime.now(UTC).isoformat()
                result = await invoke(
                    **invoke_kwargs,
                    config_dir=config_dir.path if config_dir else None,
                )
                dispatches += 1
                attempt = _record_dispatch(started_at)
                if not _should_retry_cli_input_rejected(result, cli_input_rejected_retries):
                    break
                cli_input_rejected_retries += 1
                logger.warning(
                    f'{label}: CLI rejected the invocation before any model turn '
                    f'(no prompt reached the CLI) — retrying fresh '
                    f'({cli_input_rejected_retries}/{_MAX_CLI_INPUT_REJECTED_RETRIES}). '
                    f'Cause: {_cli_input_rejection_cause(result.stderr)}',
                )
                _reset_for_fresh_retry(invoke_kwargs, original_prompt)
        else:
            # Derive this invocation's cap scope once (PRD task β, write half of
            # boundary B1): the invoked model when it is a scoped-cap model, else
            # None (the general scope). Scoped ONLY for the claude backend
            # (decision 7 "claude-backend scope only"): a non-claude backend
            # (codex/gemini) never touches the OAuth account pool's model-scoped
            # caps, satisfying B8 (account-level caps are scoped separately, by
            # _spends_leased_account). Lazy import mirrors the invocation_outcome
            # import below to avoid the usage_gate<->cli_invoke cycle.
            # getattr(...,'_config',None) is None for a spec'd MagicMock gate and
            # scope_for(m, <no config>) is None, so every existing mock-based suite
            # derives scope None → byte-equivalent.
            from shared.usage_gate import PoolFrozen, scope_for

            _cfg = getattr(usage_gate, '_config', None)
            scope = scope_for(model, _cfg) if (backend == 'claude' and _cfg is not None) else None
            spends_leased_account = _spends_leased_account(backend, invoke_kwargs)
            while True:
                # An exit stack rather than `async with invoke_slot(...) as slot`, so
                # the handler below covers slot ENTRY only and the body keeps its
                # indentation and its break/continue release semantics.
                async with contextlib.AsyncExitStack() as slot_exit:
                    park_allowance = (
                        None if cap_wait_deadline is None
                        else max(0.0, cap_wait_deadline - time.monotonic())
                    )
                    slot_kwargs = {} if work_class is None else {'work_class': work_class}
                    try:
                        slot = await slot_exit.enter_async_context(
                            usage_gate.invoke_slot(
                                scope=scope,
                                park=park_on_frozen_pool,
                                max_wait_secs=park_allowance,
                                **slot_kwargs,
                            ),
                        )
                    except PoolFrozen as frozen:
                        if not park_on_frozen_pool:
                            raise
                        elapsed = time.monotonic() - retry_start
                        why = (
                            f'patience spent after {elapsed:.1f}s parked: {frozen}'
                            if frozen.reserved_account is not None
                            else f'cap-wait sanity bound ({cap_wait_sanity_secs}s) spent parked '
                            f'after {elapsed:.1f}s: {frozen}'
                        )
                        raise _cap_patience_spent(
                            why, consecutive_cap_hits, elapsed, pool_frozen=frozen,
                        ) from frozen
                    # Consulted inside the acquired slot, after any cooldown or
                    # park, and before attribution: a declined retry keeps the
                    # last attempt's account and leaves the unsettled slot for
                    # __aexit__ to release.
                    if (
                        dispatches
                        and rebuild_prompt is not None
                        and not await _consult_prompt_builder(rebuild_prompt, invoke_kwargs, label)
                    ):
                        retry_aborted = True
                        break
                    # slot.account_name is derived from slot.lease — the SAME
                    # account slot.token came from (task W4-δ, PRD §7.4). This
                    # is what makes the attribution below (and this attempt's
                    # invocations row) name the account actually invoked, not a
                    # differently-phased one (finding 3 / boundary test B5).
                    account_name = slot.account_name

                    if config_dir:
                        config_dir.recreate_if_missing()

                    await _write_owed_row()
                    logger.info(f'{label}: dispatching on account {account_name!r}')
                    _announce_session_start(on_session_start, invoke_kwargs)
                    started_at = datetime.now(UTC).isoformat()
                    result = await invoke(
                        **invoke_kwargs,
                        oauth_token=slot.token,
                        config_dir=config_dir.path if config_dir else None,
                    )
                    dispatches += 1
                    attempt = _record_dispatch(started_at)

                    # Lazy (function-local) import: invocation_outcome.py imports
                    # shared.cli_invoke at module top (for is_zero_output_timeout),
                    # so a module-top import here would create a circular import.
                    # Importing inside the loop body runs after both modules are
                    # fully loaded, breaking the cycle at negligible cost (the
                    # module is already in sys.modules).
                    from shared.invocation_outcome import (
                        AuthFailed,
                        CapHit,
                        CliLocalError,
                        ModelNotFound,
                        ServerError,
                        ZeroOutputWedge,
                        classify_invocation,
                    )

                    outcome = classify_invocation(result, strict_confirm=True, backend=backend)

                    # Auth-failure routing (401/403): distinct from cap hits.
                    # Mark the account auth_failed and fail over; don't count
                    # toward consecutive_cap_hits so the cooldown doesn't compound.
                    # The narrow {401, 403} is load-bearing: 429 carries a real
                    # cap-message body ("You're out of extra usage · resets ...")
                    # that the cap-hit detector below already recognises, but if
                    # we route 429 here the slot.detect_cap_hit() call never runs,
                    # AllAccountsCappedException never fires, and the curator
                    # worker's cap-defer machinery silently never engages.
                    # classify_invocation mirrors this exact narrowing: AuthFailed
                    # is only returned for {401, 403} (see invocation_outcome.py).
                    # slot.report(outcome) applies the AUTH_FAILED transition and
                    # settles the slot atomically (task W4-ε) — always failover
                    # unconditionally; an unresolvable token means the account
                    # vanished/refreshed, so failing over is safe and
                    # self-terminating (no separate unattributed fall-through).
                    # A 401/403 is the account's only when the invocation spent it
                    # (see _spends_leased_account); otherwise it rejects another
                    # credential and is returned terminally, like ModelNotFound.
                    if isinstance(outcome, AuthFailed):
                        if not spends_leased_account:
                            logger.warning(
                                f'{label}: {backend} rejected a credential other than the leased '
                                f"account's (HTTP {result.api_error_status}) — not a Claude account "
                                f'auth failure; terminal, account {account_name} left in service',
                            )
                            slot.confirm(result.cost_usd)
                            break
                        slot.report(outcome)
                        _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                        logger.warning(
                            f'{label}: account {account_name} auth-failed '
                            f'(HTTP {result.api_error_status}) — failing over',
                        )
                        continue

                    # Model-not-found is TERMINAL: the requested model doesn't exist /
                    # isn't available to any account, so cross-account failover can
                    # only repeat the same zero-cost, near-instant failure on every
                    # other account.  Without this branch, the result falls through to
                    # the heuristic cap-hit safety net below (zero-cost/near-instant/
                    # ≤1-turn) which misclassifies it as a cap hit — cycling the
                    # entire pool through compounding cooldowns until
                    # AllAccountsCappedException fires (the "TRANSIENT → whole-pool
                    # churn" bug this branch exists to prevent).  slot.confirm settles
                    # the slot as a normal (zero-cost) completion — no account is
                    # marked capped/auth_failed — and the failed result is returned to
                    # the caller directly for genuine terminal handling.
                    if isinstance(outcome, ModelNotFound):
                        logger.warning(
                            f'{label}: model not found/available on account '
                            f'{account_name} ({outcome.reason}) — terminal, no '
                            f'cross-account failover',
                        )
                        slot.confirm(result.cost_usd)
                        break

                    # Pre-turn CLI REJECTION (task 3143 / esc-3118-1): the prompt
                    # never reached the child's stdin, so the CLI exited on
                    # argument validation BEFORE contacting the API.  The agent was
                    # never asked anything, nothing was billed and no transcript
                    # exists — so this is a free retry, not an agent failure.
                    # Since task 3147 the TRANSIENT cause (a stalled event loop
                    # missing the child's stdin deadline) is structurally closed on
                    # both runners, so what reaches here should now be the
                    # deterministic family — for which the single retry is a
                    # backstop that buys one more attempt before escalating, not a
                    # fix.  See _MAX_CLI_INPUT_REJECTED_RETRIES.
                    #
                    # POSITIONING is load-bearing in two directions:
                    # - ABOVE the heuristic cap safety-net below: the CLI's stdin
                    #   wait is only 3s, so a fast-exit rejection lands inside that
                    #   net's `duration_ms < 5000` window.  Reaching it would
                    #   convert a local argument error into a SYNTHETIC CapHit and
                    #   churn the whole account pool through compounding cooldowns.
                    #   (The CliLocalError escape added with CLI_INPUT_REQUIRED_MARKERS
                    #   also covers this — defence in depth, not redundancy: this
                    #   branch retries, that escape merely declines to cap.)
                    # - BELOW the ModelNotFound/AuthFailed branches: those are
                    #   account- or model-scoped verdicts that must keep their own
                    #   terminal/failover handling.
                    #
                    # Retried FRESH, never resumed: no session was ever created, so
                    # there is nothing to resume, and reusing the prior attempt's
                    # pre-allocated session_id would hit the reify-3604 'Session ID
                    # ... is already in use' wedge.  _reset_for_fresh_retry
                    # regenerates it.
                    #
                    # slot.confirm settles the slot as a normal zero-cost
                    # completion (mirroring the ModelNotFound branch's shape): no
                    # account is marked capped or auth_failed, because nothing about
                    # the ACCOUNT failed.
                    if _should_retry_cli_input_rejected(result, cli_input_rejected_retries):
                        cli_input_rejected_retries += 1
                        slot.confirm(result.cost_usd)
                        logger.warning(
                            f'{label}: CLI rejected the invocation before any model turn '
                            f'(no prompt reached the CLI) on account {account_name} — '
                            f'retrying fresh '
                            f'({cli_input_rejected_retries}/{_MAX_CLI_INPUT_REJECTED_RETRIES}). '
                            f'Cause: {_cli_input_rejection_cause(result.stderr)}',
                        )
                        _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                        continue

                    # Wedge guard: a full-timeout CLI call (timed_out=True with zero
                    # turns and zero cost) means the subprocess never executed any
                    # agentic work.  Its provider-side session is orphaned; re-resuming
                    # it just perpetuates the same hang (observed:
                    # esc-task-curator-3/-5/-6, session
                    # c5d446f5-6339-4291-81d6-1d26b5e2f199, 2026-05-27).  Without this
                    # guard, the cap-hit branch below would re-set
                    # invoke_kwargs['resume_session_id'] = result.session_id from the
                    # wedge's session_id, perpetuating the wedge across every retry.
                    # Analogous to the fused_memory/reconciliation/agent_loop.py:368
                    # "clear stale session id" defence, applied at the cap-retry layer.
                    #
                    # NOTE — cap-as-wedge edge case: if a genuine rate-cap manifests as
                    # a full-timeout zero-output result (no stderr cap-pattern, but the
                    # account is capped), this branch fires before detect_cap_hit and
                    # retries fresh without incrementing consecutive_cap_hits or applying
                    # exponential cooldown.  This is intentional: the fresh retry against
                    # the still-capped account will produce a fast (sub-5 s) zero-cost
                    # response whose cap-pattern IS detectable, so cap accounting resumes
                    # on the very next iteration.  At most one extra full-timeout
                    # (~configured_timeout_ms) is incurred before the cap is re-detected.
                    if isinstance(outcome, ZeroOutputWedge) and invoke_kwargs.get('resume_session_id'):
                        logger.warning(
                            f'{label}: zero-output timed-out invocation '
                            f'(duration_ms={result.duration_ms}) — clearing wedged '
                            f'resume_session_id={invoke_kwargs["resume_session_id"]} '
                            f'before retry',
                        )
                        _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                        continue  # __aexit__ releases probe slot

                    if isinstance(outcome, CapHit) and not spends_leased_account:
                        slot.confirm(result.cost_usd)
                        attempt = replace(attempt, account_capped=True)
                        consecutive_cap_hits += 1
                        wait = _backend_window_wait_secs(
                            outcome.resets_at, consecutive_cap_hits, datetime.now(UTC),
                        )
                        _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                        logger.warning(
                            f'{label}: {backend} cap hit ({outcome.reason}; resets_at='
                            f"{outcome.resets_at}) is not the leased Claude account's cap — "
                            f'sleeping {wait:.0f}s then retrying fresh on account {account_name}',
                        )
                        now = time.monotonic()
                        _check_cap_wait(now, now - retry_start, wait, consecutive_cap_hits)
                        await _cool_down(wait)
                        continue

                    if (
                        spends_leased_account
                        and not result.success
                        and slot.detect_cap_hit(result.stderr, result.output, backend=backend)
                    ):
                        attempt = replace(attempt, account_capped=True)
                        consecutive_cap_hits += 1
                        full_cycles = (consecutive_cap_hits - 1) // num_accounts
                        cooldown = min(
                            _CAP_HIT_COOLDOWN_SECS * (2**full_cycles),
                            _MAX_CAP_COOLDOWN_SECS,
                        )

                        acct_name = usage_gate.active_account_name

                        # ------------------------------------------------------------------
                        # MEASURED 2026-08-01 (task 3454, claude CLI 2.1.220), and
                        # RE-MEASURED to a verdict 2026-08-05 (task 3484, CLI
                        # 2.1.222).
                        #
                        # MECHANISM (confirmed empirically, and it reframes the
                        # question).  Claude CLI sessions are LOCAL JSONL transcripts
                        # at <config_dir>/projects/<cwd-slug>/<session_id>.jsonl — not
                        # server-side, account-scoped objects.  `--resume` replays that
                        # local file.  So what governs a cross-account resume is
                        # TRANSCRIPT REACHABILITY, not OAuth identity.  Observed: a
                        # session started on one account wrote
                        # .../projects/-tmp/<sid>.jsonl (slug from cwd=/tmp) under the
                        # EFFECTIVE config dir — the ambient CLAUDE_CONFIG_DIR, since
                        # invoke_claude_agent inherits os.environ when config_dir is
                        # None — and NOT under ~/.claude.  A resume issued on a
                        # DIFFERENT account appended its turn to that same file
                        # (12 -> 20 records), i.e. the resume attached locally across
                        # the account switch.
                        #
                        # The retry loop below keeps that reachable on purpose: it
                        # reuses ONE TaskConfigDir across rotations, passing the same
                        # config_dir.path every attempt, and only the per-call
                        # CLAUDE_CODE_OAUTH_TOKEN changes.  The guard below ENFORCES
                        # that invariant instead of assuming it.
                        #
                        # VERDICT (2026-08-05, task 3484): a cross-account resume
                        # DOES PRESERVE conversation context.  Measured
                        # 20:04:11–20:05:15Z on claude CLI 2.1.222 with accounts
                        # CLAUDE_OAUTH_TOKEN_F (r1 — starts the session) ->
                        # CLAUDE_OAUTH_TOKEN_C (r2 — issues the --resume), both
                        # probed healthy 6 minutes earlier.  3 valid runs, 0 void,
                        # 3 distinct r1 sessions:
                        #   6a259899-315b-4cd3-94cd-8448c982daaf
                        #   75f9c167-7e91-4743-995e-5d943fac2326
                        #   362bb71e-0489-4f61-b930-0cf772982d04
                        # In every one: transcript present after r1 (11 records);
                        # r2 succeeded on the OTHER account (subtype='success',
                        # empty stderr) and answered "ZEPPELIN" — the codeword
                        # planted in r1; and the same-account control PASSED in the
                        # same pytest process, so the harness was sound while the
                        # cross-account result was taken.  The transcripts confirm
                        # the mechanism above carried it: r2 appended to r1's own
                        # local file (11 -> 19 records), r2's turn and its answer
                        # among the appended records.
                        # Full record, with the verbatim per-run evidence and the
                        # pre-1 gate: plans/cross-account-resume-measurement.md.
                        #
                        # CONSEQUENCE: the resume below is doing what it intends,
                        # and the reachability guard that follows is load-bearing
                        # for the OTHER failure mode — a transcript that is GONE,
                        # not an account that changed.
                        #
                        # SCOPE of the claim: this is a property of the CURRENT
                        # mechanism (local transcript + --resume) on CLI 2.1.222,
                        # not a guarantee from the API.  If a future CLI moves
                        # sessions server-side and scopes them per account, the
                        # answer can change with it.  The regression guard is
                        # tests/test_cli_invoke_integration.py::TestCrossAccountResume
                        # — re-run it after a CLI upgrade that touches session
                        # handling (needs `-m integration`, which pyproject
                        # deselects by default, and two simultaneously-uncapped
                        # accounts aimed at via CROSS_ACCOUNT_RESUME_TOKENS).
                        #
                        # THE 2026-08-01 ROUND (task 3454), kept because it is why
                        # the skip guard exists.  Same-account control PASSED
                        # (CLAUDE_OAUTH_TOKEN_B, r1
                        # sid=8e4d1819-db90-4b69-8f42-f8ef09facd52, 12 records,
                        # codeword recalled).  The single cross-account attempt
                        # (A=CLAUDE_OAUTH_TOKEN_B, B=CLAUDE_OAUTH_TOKEN_C, r1
                        # sid=eeec059e-be5d-413d-bae7-15274dd758c3, transcript
                        # PRESENT after r1, 12 records) did NOT recall the codeword
                        # — but it was VOID, not negative: r2's transcript turn is
                        # literally "You've hit your weekly limit · resets Aug 5,
                        # 11am", i.e. account B was CAPPED and no model turn ever
                        # ran.  It read as context loss only because the test
                        # module's skip guard matched "you've hit your usage" while
                        # the real text is "you've hit your weekly limit".  Task
                        # 3483 closed that gap — the corpus now lives single-homed
                        # in tests/_capacity_skip.py, pinned against this exact
                        # string and cross-checked against
                        # invocation_outcome.classify_invocation so the two cannot
                        # drift apart again.  A capped account SKIPS, and task 3484
                        # added a second void class (verdict='void_error') so a
                        # budget abort or API error cannot masquerade as context
                        # loss either.
                        # ------------------------------------------------------------------
                        # Resume the capped session on the next account if possible.
                        #
                        # A session is resumable only if its transcript is actually
                        # REACHABLE: Claude CLI sessions are local JSONL files at
                        # <config_dir>/projects/*/<session_id>.jsonl (see
                        # _resolve_transcript_path), and --resume replays that file.
                        # Resuming a session whose transcript is gone (cleaned-up
                        # TaskConfigDir, a different config dir, a swept temp dir)
                        # starts an effectively EMPTY session, and the agent then
                        # restarts on CAP_HIT_RESUME_PROMPT with no context to
                        # continue from — silent context loss.  Mirrors the
                        # orchestrator's own resume-eligibility guard
                        # (harness.py, 'no_transcript').
                        #
                        # ...but reachability is NECESSARY, not SUFFICIENT (task
                        # 4274).  A session capped before it made any tool call has
                        # a perfectly reachable transcript holding only a statement
                        # of intent, and resuming it injects CAP_HIT_RESUME_PROMPT
                        # ("continue where you left off") pointing at nowhere — a
                        # continuity claim the transcript does not support, and a
                        # retry spent re-deriving context that never existed.
                        #
                        # That failure mode was NAMED by legibility census
                        # 2026-08-16 §1.2 (session 4396db7a), but 4274 does NOT
                        # close that finding and must not be read as closing it.
                        # The census specimen was an Agent-tool SUB-AGENT kill: its
                        # parent's transcript — the only one reachable here — carries
                        # the Task/Agent tool_use that spawned it, so the guard below
                        # returns True on it by construction (see
                        # detect_resumable_progress's SCOPE note for the
                        # measurement).  Census §4 explicitly declined to file a task
                        # for 1.2 and left the remedy with task 2561's runner-side
                        # persistence protocol.  What 4274 covers is the adjacent
                        # class: a TOP-LEVEL session capped before its first tool
                        # call.  So
                        # eligibility asks TWO questions: can I reach the transcript,
                        # AND does it record work to continue
                        # (resumable_progress_for_session)?  That second guard only
                        # ever downgrades resume -> fresh and a wrong downgrade
                        # DISCARDS REAL WORK, so it fires only on affirmatively
                        # proven emptiness; every ambiguity resumes.
                        #
                        # config_dir is None -> resume as today: without a concrete
                        # directory there is no correct place to glob (the process
                        # default ~/.claude would be wrong for any caller under an
                        # isolated CLAUDE_CONFIG_DIR), so both vetoes are scoped to
                        # "we have a directory and can PROVE the transcript is not
                        # in it / carries nothing".
                        #
                        # resume_or_fresh carries the REASON, not just the verdict:
                        # it is interpolated into both cap-hit warnings below, so a
                        # fresh retry that dropped context is distinguishable in the
                        # logs from one that never had a session to keep.  The
                        # 'resuming'/'fresh' prefix stays first so existing log
                        # greps keep matching.
                        if not result.session_id:
                            _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                            resume_or_fresh = 'fresh (no session_id)'
                        elif not resume_on_cap_hit:
                            _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                            resume_or_fresh = 'fresh (caller opted out of cap-hit resume)'
                        elif config_dir is not None and not transcript_exists(
                            config_dir.path, result.session_id
                        ):
                            logger.warning(
                                f'{label}: capped session {result.session_id} has no transcript '
                                f'under {config_dir.path} — retrying FRESH instead of resuming '
                                f'into an empty session (context from this attempt is lost)',
                            )
                            _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                            resume_or_fresh = 'fresh (transcript unreachable)'
                        elif config_dir is not None and not resumable_progress_for_session(
                            config_dir.path, result.session_id
                        ):
                            logger.warning(
                                f'{label}: capped session {result.session_id} recorded no work '
                                f'to continue (no tool calls, at most one assistant turn) — '
                                f'retrying FRESH instead of resuming, because '
                                f'CAP_HIT_RESUME_PROMPT would tell the agent to continue from '
                                f'nowhere',
                            )
                            _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                            resume_or_fresh = 'fresh (no resumable progress)'
                        else:
                            prior = next_resume_prior(
                                armed_session_id=invoke_kwargs.get('resume_session_id'),
                                armed_prior_usd=invoke_kwargs.get('resume_prior_total_cost_usd'),
                                result_session_id=result.session_id,
                                result_reported_total_usd=result.reported_total_cost_usd,
                            )
                            if prior is None:
                                invoke_kwargs.pop('resume_prior_total_cost_usd', None)
                            else:
                                invoke_kwargs['resume_prior_total_cost_usd'] = prior
                            invoke_kwargs['resume_session_id'] = result.session_id
                            invoke_kwargs['prompt'] = CAP_HIT_RESUME_PROMPT
                            # Distinguish a VERIFIED resume from an unverified one:
                            # with no config_dir the transcript was never checked,
                            # so claiming 'transcript present' would be a false
                            # statement in the log.
                            resume_or_fresh = (
                                'resuming (transcript unchecked — no config dir)'
                                if config_dir is None
                                else 'resuming (transcript present)'
                            )

                        if acct_name:
                            logger.warning(
                                f'{label}: cap hit ({consecutive_cap_hits} consecutive), '
                                f'sleeping {cooldown:.0f}s then {resume_or_fresh} on account {acct_name}',
                            )
                        else:
                            logger.warning(
                                f'{label}: cap hit on all accounts ({consecutive_cap_hits} consecutive), '
                                f'sleeping {cooldown:.0f}s then waiting for reset ({resume_or_fresh})',
                            )

                        # Guard + periodic log: raise on 14-day sanity bound, emit throttled JSON.
                        now = time.monotonic()
                        elapsed = now - retry_start
                        _check_cap_wait(now, elapsed, cooldown, consecutive_cap_hits)

                        await _cool_down(cooldown)
                        continue

                    # Heuristic safety net: a zero-cost, near-instant, ≤1-turn result
                    # that wasn't caught by pattern matching is almost certainly a cap
                    # hit with an unrecognised message format.  Treat it as a cap hit so
                    # the retry loop can wait / fail over instead of silently returning a
                    # useless "success" to the caller.
                    if (
                        spends_leased_account
                        and not result.success  # is_error=true → success=False after fix 2
                        and result.cost_usd == 0
                        and result.turns <= 1
                        and result.duration_ms < 5000
                    ):
                        if isinstance(outcome, (CliLocalError, ServerError)):
                            # Two different causes, one mechanism: a zero-cost instant
                            # exit that we can POSITIVELY attribute to something other
                            # than a cap must not be counted as a cap.
                            #
                            # CliLocalError — a recognised local CLI/usage error (e.g.
                            # --session-id collision) exits zero-cost and instantly, but
                            # it is NOT a usage cap.  Counting it as a cap loops forever
                            # (reify-3604).  Falls through: on a resume, the
                            # resume-rejection branch (is_resume_rejected) retries
                            # fresh only when RESUME_REJECTED_MARKERS proves the CLI
                            # refused the session; any other CliLocalError is returned
                            # for normal verify/steward handling.
                            #
                            # ServerError — a fast 5xx (e.g. 529 Overloaded) has exactly
                            # the same zero-cost / <=1-turn / sub-5s shape, so without
                            # this escape the net marks a perfectly HEALTHY account
                            # CAPPED and fails over pointlessly (2026-07-29 incident).
                            # This escape is what prevents that.  It does NOT reach
                            # the resume-rejection branch: the terminal ServerError
                            # branch immediately below exits the loop first.
                            if isinstance(outcome, ServerError):
                                logger.warning(
                                    f'{label}: zero-cost instant exit is a server-side API '
                                    f'error (HTTP {outcome.status}), not a cap — not '
                                    f'counting as cap hit, not mutating account state',
                                )
                            else:
                                logger.warning(
                                    f'{label}: zero-cost instant exit is a CLI error, not a cap '
                                    f'(stderr={result.stderr[:160]!r}) — not counting as cap hit',
                                )
                        else:
                            logger.warning(
                                f'{label}: suspicious zero-cost instant exit (turns={result.turns}, '
                                f'duration={result.duration_ms}ms) — treating as cap hit. '
                                f'Output: {result.output[:200]!r}',
                            )
                            # attributed must be captured BEFORE slot.report(): report()
                            # bumps the account's generation, which would make the lease
                            # read as stale even for the very account it just mutated.
                            # slot.lease is None when the token was never resolved to an
                            # account (mirrors InvokeSlot.report()'s own guard at the
                            # lease_is_current call site) — treat that as unattributed
                            # rather than passing None into lease_is_current.
                            attributed = slot.lease is not None and usage_gate.lease_is_current(
                                slot.lease
                            )
                            synthetic = CapHit(
                                resets_at=None,
                                reason=f'Heuristic cap: zero-cost instant exit — {result.output[:120]}',
                            )
                            slot.report(synthetic)
                            attempt = replace(attempt, account_capped=True)
                            if not attributed:
                                logger.warning(
                                    f'{label}: heuristic cap suspected but no account could be marked '
                                    f'(token unresolved) — treating as normal failure',
                                )
                            else:
                                consecutive_cap_hits += 1
                                full_cycles = (consecutive_cap_hits - 1) // num_accounts
                                cooldown = min(
                                    _CAP_HIT_COOLDOWN_SECS * (2**full_cycles),
                                    _MAX_CAP_COOLDOWN_SECS,
                                )
                                # Cannot resume a session that never ran
                                _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                                acct_name = usage_gate.active_account_name
                                logger.warning(
                                    f'{label}: sleeping {cooldown:.0f}s then retrying fresh on {acct_name or "next account"}',
                                )

                                # Guard + periodic log: raise on 14-day sanity bound, emit throttled JSON.
                                now = time.monotonic()
                                elapsed = now - retry_start
                                _check_cap_wait(now, elapsed, cooldown, consecutive_cap_hits)

                                await _cool_down(cooldown)
                                continue

                    # Server-side API error is TERMINAL for this loop (task 3314,
                    # PRD decision 4).  Server errors are NOT account-scoped — the
                    # 2026-07-29 incident data showed the FRESHEST account carrying
                    # the HIGHEST failure rate — so cross-account failover only
                    # multiplies load on an already-degraded provider without ever
                    # finding a healthy account.  The failed result goes straight
                    # back to the caller, and the workflow/scheduler (PRD tasks
                    # γ/β) owns the requeue, with pacing.
                    #
                    # `slot.confirm` (mirroring the ModelNotFound terminal branch
                    # above) settles the slot as a normal completion WITHOUT any
                    # cap/auth transition: "no account mutation" means no phase
                    # change, not an unsettled slot.
                    #
                    # Placement is load-bearing in three directions:
                    # - AFTER slot.detect_cap_hit, so the loop's control flow
                    #   mirrors the sum type's CapHit > ServerError precedence
                    #   exactly and a 429/cap-body result keeps today's cap-and-
                    #   failover path byte-for-byte.
                    # - AFTER the heuristic net, which keeps that net's ServerError
                    #   escape live as defence-in-depth (it, not this break, is
                    #   what stops a fast 529 from marking a healthy account
                    #   CAPPED).
                    # - BEFORE the resume-rejection branch below
                    #   (is_resume_rejected), so a 5xx on a resume can never be
                    #   restarted on a new slot — an implicit failover the PRD
                    #   forbids.  That branch also declines any result without the
                    #   rejection marker (task 5579), so this ordering is defence
                    #   in depth.
                    #
                    # Note: because ServerError now outranks ZeroOutputWedge, the
                    # wedge resume-guard above no longer fires for a timed-out 5xx.
                    # This branch exits the loop instead, so the orphaned provider
                    # session is still never re-resumed (PRD decision 2's intent) —
                    # which is why is_zero_output_timeout itself stays deliberately
                    # shape-based and untouched.
                    #
                    # RESIDUAL GAP (deliberately not closed here): the result this
                    # branch returns still satisfies is_zero_output_timeout(), so
                    # workflow.py's zero-output hang circuit breaker — which keys on
                    # that predicate — still counts a 5xx-caused timeout toward
                    # consecutive_zero_output and can block the task as an
                    # infra_issue.  Making that consumer cause-aware is PRD task γ's
                    # job, not this loop's; the hazard is closed at the cap-retry
                    # layer only.
                    if isinstance(outcome, ServerError):
                        logger.warning(
                            f'{label}: server-side API error (HTTP {outcome.status}) on '
                            f'account {account_name} — not account-scoped, no '
                            f'cross-account failover; returning result to caller for '
                            f'transient requeue',
                        )
                        slot.confirm(result.cost_usd)
                        break

                    # Progress-timeout guard (reify-4827, task 2360 fix #2): a
                    # RESUMED invocation that hit the working-regime ceiling but
                    # made real agentic progress (transcript_turns > 0) is
                    # returned to the caller: the workflow gamma branch
                    # (is_timed_out_with_progress) owns re-resuming this session
                    # with its own continuation prompt.  Since task 5579 the
                    # resume-rejection branch below (is_resume_rejected) declines
                    # every timed-out result too, so this guard is defence in
                    # depth plus a log line naming the γ hand-off, not the only
                    # thing stopping a discard.  Mutually exclusive with the
                    # ZeroOutputWedge guard above (transcript_turns 0 vs >0), so
                    # zero-output wedges are unaffected and still take that
                    # guard's fresh-fallback path.
                    if invoke_kwargs.get('resume_session_id') and is_timed_out_with_progress(result):
                        logger.warning(
                            f'{label}: resumed invocation timed out WITH progress '
                            f'(transcript_turns={result.transcript_turns}, '
                            f'duration_ms={result.duration_ms}) — returning to '
                            f'caller for γ re-resume instead of discarding into '
                            f'a fresh retry',
                        )
                        slot.confirm(result.cost_usd)
                        break

                    # The resume-rejection branch: the CLI refused the armed
                    # session before any model turn (is_resume_rejected), so
                    # there is nothing to keep and the loop retries fresh.  Any
                    # other resumed non-success did work and is returned below
                    # like a fresh invocation's result (task 5579): treating it
                    # as a rejection discarded completed runs.  Deliberately NOT
                    # folded in with the cap-hit 'fresh (transcript unreachable)'
                    # path above: that one is already visible as a cap_hit event.
                    #
                    # NOTE the armed id here is not necessarily the CALLER's:
                    # after a cap hit this loop re-arms a resume of its own
                    # (result.session_id), and that re-armed resume can land in
                    # this branch too.  Record WHICH session each fallback lost
                    # so the consumer can name it instead of guessing from a
                    # pre-allocated id the fresh retry has already replaced.
                    if invoke_kwargs.get('resume_session_id') and is_resume_rejected(result):
                        resume_fallbacks += 1
                        resume_fallback_session_ids.append(
                            str(invoke_kwargs['resume_session_id']),
                        )
                        logger.warning(
                            f'{label}: resume rejected by the CLI before any model turn '
                            f'(session_id={invoke_kwargs["resume_session_id"]}) — retrying fresh. '
                            f'Cause: {_resume_rejection_cause(result.stderr)}',
                        )
                        _reset_for_fresh_retry(invoke_kwargs, original_prompt)
                        continue  # __aexit__ releases probe slot

                    if invoke_kwargs.get('resume_session_id') and not result.success:
                        logger.warning(
                            f'{label}: resumed session {invoke_kwargs["resume_session_id"]} ended '
                            f'non-success without a resume rejection (turns={result.turns}, '
                            f'cost_usd={result.cost_usd}, subtype={result.subtype!r}, '
                            f'ended_awaiting_background={result.ended_awaiting_background}) '
                            f'— returned to the caller; no fresh retry',
                        )
                    slot.confirm(result.cost_usd)
                    break
    finally:
        if retry_aborted:
            result.retry_aborted = True
            result.success = False
        await _write_owed_row()

    result.account_name = account_name
    result.resume_fallbacks = resume_fallbacks
    result.resume_fallback_session_ids = tuple(resume_fallback_session_ids)
    return result


def build_claude_argv(
    *,
    model: str,
    max_budget_usd: float,
    system_prompt: str,
    max_turns: int,
    permission_mode: str,
    allowed_tools: list[str] | None,
    disallowed_tools: list[str] | None,
    mcp_config: dict | None,
    output_schema: dict | None,
    effort: str | None,
    resume_session_id: str | None,
    session_id: str | None,
    strict_mcp_config: bool = False,
    available_tools: list[str] | None = None,
    setting_sources: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Assemble the Claude CLI argv — the single source of truth shared by the
    non-sandbox (``_invoke_claude``) and sandbox (``_invoke_claude_with_sandbox``)
    invocation paths (task 2465 dedup).

    Builds the argv up to (but NOT including) any sandbox wrap, creating the
    on-disk system-prompt / mcp-config temp files it references along the way.

    ``strict_mcp_config`` (default ``False``): when ``True`` AND an
    ``mcp_config`` is supplied, ``--strict-mcp-config`` is appended right after
    the ``--mcp-config <path>`` pair. This scopes the invocation to ONLY the
    servers in the ``--mcp-config`` file, ignoring the ambient project
    ``.mcp.json`` merge — the recon-watch isolation pattern. It is the
    supervised auto-watcher rotation's guard against its capped ``escalation``
    connection (identical server name + URL as the interactive header-less
    block) bleeding into a concurrent interactive session under the non-strict
    ambient merge (task 2796, THREAD 2). The flag is emitted ONLY inside the
    ``if mcp_config:`` block, so ``strict_mcp_config=True`` with no
    ``mcp_config`` is a no-op (``--strict-mcp-config`` is meaningless with no
    ``--mcp-config``). The default ``False`` keeps every existing caller's argv
    byte-identical.

    ``available_tools`` (default ``None``, which emits nothing): the CLI's
    built-in tool REGISTRY filter, emitted as ``--tools <a,b,c>`` (``[]`` gives
    ``--tools ''``).  It decides which built-in tools exist, a different axis
    from ``allowed_tools`` (permission allow rules) and ``disallowed_tools``
    (deny rules).  Entries must be bare tool names; a permission-rule spec such
    as ``'Bash(git log:*)'`` belongs in ``allowed_tools``.  It cannot be
    combined with a ``'*'`` deny, which also sets the registry and would win.
    Like ``--tools ''``, it does NOT filter MCP, so a caller must also pass
    ``mcp_config=no_mcp_servers_config()`` with ``strict_mcp_config=True``.
    Both refusals raise ``ValueError`` before any temp file exists.

    ``setting_sources`` (default ``None``, which emits nothing and leaves the
    CLI reading every settings file): the settings files the CLI reads, emitted
    as ``--setting-sources <a,b>`` from ``'user'``, ``'project'`` and
    ``'local'``.  ``[]`` gives ``--setting-sources ''``, which reads none of
    them, so no ambient permission allow rule reaches the call.  Managed
    (policy) settings are not a source and still apply.  An unknown entry
    raises ``ValueError`` before any temp file exists.

    Returns ``(cmd, temp_files)``: ``cmd`` is the assembled argv list;
    ``temp_files`` lists the temp file paths created.  It is never empty — the
    sysprompt path is always present, on the resume path too (task 3983) —
    plus the mcp-config path when an ``mcp_config`` is supplied.  The caller
    owns cleanup of a successful return, typically via
    ``finally: for p in temp_files: Path(p).unlink(missing_ok=True)``.
    Files a killed caller never unlinked are reclaimed by
    ``shared/src/shared/spawn_temp_files.py::sweep_orphaned_spawn_temp_files``.

    On exception (e.g. a non-serializable ``mcp_config``), any temp files
    already created during this call are unlinked before the exception
    propagates — callers never need to clean up after a raised call.
    """
    _check_available_tools(available_tools, disallowed_tools)
    _check_setting_sources(setting_sources)
    # argv[0] is RESOLVED here rather than left for the kernel to look up
    # against whatever PATH the spawning process inherited. This one site
    # covers BOTH spawn paths — the sandbox and non-sandbox invocations here,
    # and the orchestrator's, which reaches this same helper via
    # orchestrator/src/orchestrator/agents/invoke.py::_invoke_claude_with_sandbox.
    #
    # Fail-open: an unresolvable spec falls back to itself, so a caller that
    # only assembles an argv (several test suites, the startup probe) keeps
    # working on a host with no CLI installed. The WARNING is the diagnostic
    # that was missing on 2026-08-13→08-18, when a bare `claude` failed to
    # resolve off an unpinned systemd PATH and the curator degraded silently
    # for 80+ hours.
    _spec = claude_binary_spec()
    _resolved = resolve_claude_binary()
    if _resolved is None:
        logger.warning(
            'claude binary %r does not resolve on PATH — spawning it will fail. '
            'Set %s to an absolute path, or pin Environment=PATH= in the unit. '
            'PATH=%s',
            _spec, override_var(ClaudeLaunchSurface.FLEET), os.environ.get('PATH'),
        )
    cmd = [_resolved or _spec, '--print', '--output-format', 'json']

    cmd.extend(['--model', model])
    cmd.extend(['--max-budget-usd', str(max_budget_usd)])

    temp_files: list[str] = []

    # Everything below may create on-disk temp files before raising (e.g. a
    # non-serializable mcp_config blowing up json.dump after the sysprompt
    # file already exists). Track each temp file in `temp_files` the instant
    # it's created — before writing to it — so any exception can be traced
    # back to a clean unlink of everything created so far, leaving no
    # orphaned temp files for the caller to worry about.
    try:
        # Write system prompt to temp file to avoid ARG_MAX on large payloads.
        #
        # UNCONDITIONAL — including on resume (task 3983).  This used to live in
        # the `else` below, on the belief that --system-prompt-file and --resume
        # were incompatible.  They are NOT: probed on CLI 2.1.226, the pair is
        # accepted and fails only on a nonexistent session id, i.e. past argument
        # validation.  CLI CHANGELOG 2.0.64 — "Fixed --system-prompt being ignored
        # when using --continue or --resume flags" — makes re-passing the intended
        # usage.  The system prompt is a process-invocation parameter that is never
        # persisted with the session, so omitting it on resume dropped the role
        # charter entirely and the agent silently ran under the stock Claude Code
        # prompt.
        #
        # REPLACE, not append: roles are RESTRICTIVE charters, and
        # --append-system-prompt-file would layer them over the stock
        # general-purpose identity that produced the role-disowning behaviour in
        # the first place.  Replace also keeps fresh and resumed argv
        # byte-identical.  Re-passing is a prompt-cache HIT; omitting it was a
        # total cache MISS — this is cheaper than the status quo, not costlier.
        #
        # A resumed session gets the CURRENT role prompt, not a byte-replay of the
        # original.  That is the intended semantics: no role prompt is templated
        # with per-invocation task context (that lives in the USER prompt), though
        # a few are built from live inputs that can shift between invocations —
        # recon Stage 2 branches on `project_id`, reviewer/curator prompts are
        # model-keyed artifacts, Stage 1/3 introspect live FastMCP signatures, and
        # recon-verify is tool-list templated.
        fd, sysprompt_path = SYSPROMPT_TEMP_NAME.mkstemp()
        temp_files.append(sysprompt_path)
        with open(fd, 'w') as f:
            f.write(system_prompt)
        cmd.extend(['--system-prompt-file', sysprompt_path])

        if resume_session_id:
            # Resume an existing session.
            cmd.extend(['--resume', resume_session_id])
        elif session_id:
            # Pre-allocate the session UUID so future --resume can find it.
            # Unlike --system-prompt-file, --session-id IS genuinely exclusive
            # with --resume, verbatim from the CLI: "--session-id can only be
            # used with --continue or --resume if --fork-session is also
            # specified."  So it stays in the branch while the system prompt
            # does not.
            cmd.extend(['--session-id', session_id])

        cmd.extend(['--permission-mode', permission_mode])
        cmd.extend(['--max-turns', str(max_turns)])
        if setting_sources is not None:
            cmd.extend(['--setting-sources', ','.join(setting_sources)])

        if effort:
            cmd.extend(['--effort', effort])

        if allowed_tools:
            cmd.extend(['--allowed-tools', *allowed_tools])
        if output_schema and disallowed_tools and '*' in disallowed_tools:
            # The '*' would also deny the schema's StructuredOutput tool; the
            # registry filter keeps only that tool.  See _SCHEMA_OUTPUT_TOOL.
            cmd.extend(['--tools', ''])
            disallowed_tools = [t for t in disallowed_tools if t != '*']
        if available_tools is not None:
            cmd.extend(['--tools', ','.join(available_tools)])
        if disallowed_tools:
            cmd.extend(['--disallowed-tools', *disallowed_tools])

        if mcp_config:
            fd, mcp_config_path = MCP_CONFIG_TEMP_NAME.mkstemp()
            temp_files.append(mcp_config_path)
            with open(fd, 'w') as f:
                json.dump(mcp_config, f)
            cmd.extend(['--mcp-config', mcp_config_path])
            if strict_mcp_config:
                # Scope the invocation to ONLY the --mcp-config servers,
                # ignoring the ambient .mcp.json merge (recon-watch isolation
                # pattern). Emitted here, inside `if mcp_config:`, so it is a
                # no-op with no --mcp-config to strict-scope. See the docstring.
                cmd.append('--strict-mcp-config')

        if output_schema:
            cmd.extend(['--json-schema', json.dumps(output_schema)])
    except Exception:
        for path in temp_files:
            Path(path).unlink(missing_ok=True)
        raise

    return cmd, temp_files


def _check_available_tools(
    available_tools: list[str] | None, disallowed_tools: list[str] | None,
) -> None:
    """Refuse an ``available_tools`` registry the CLI would not honour as given."""
    if available_tools is None:
        return
    if disallowed_tools and '*' in disallowed_tools:
        raise ValueError(
            "available_tools and disallowed_tools=['*'] both set the built-in "
            "tool registry, and the '*' deny would win over the list; pass one"
        )
    for entry in available_tools:
        if not entry.isidentifier():
            raise ValueError(
                f'available_tools entry {entry!r} is not a bare tool name; '
                "permission-rule specs such as 'Bash(git log:*)' go in allowed_tools"
            )


_SETTING_SOURCES = frozenset({'user', 'project', 'local'})


def _check_setting_sources(setting_sources: list[str] | None) -> None:
    """Refuse a ``setting_sources`` entry that is not one of the CLI's file sources."""
    for entry in setting_sources or ():
        if entry not in _SETTING_SOURCES:
            raise ValueError(
                f'setting_sources entry {entry!r} is not one of {sorted(_SETTING_SOURCES)}'
            )


def apply_spawn_env(env: dict[str, str], spawn_env: dict[str, str] | None) -> None:
    """Merge spawn-identity vars into a subprocess env dict, in place.

    The single source of truth for the ``CLAUDE_SPAWN_*`` injection shared by
    the non-sandbox (``_invoke_claude``) and sandbox
    (``orchestrator.agents.invoke._invoke_claude_with_sandbox``) invocation
    paths (task 2512 dedup — mirrors the ``build_claude_argv`` split above).

    When *spawn_env* is set, its truthy-valued keys (``CLAUDE_SPAWN_ROLE`` /
    ``PROJECT`` / ``TASK_ID`` / ``PARENT_ID``) are merged into *env*; empty
    values are skipped so a blank never clobbers an inherited
    ``CLAUDE_SPAWN_*`` value. Any ``CLAUDE_SPAWN_SESSION_ID`` /
    ``CLAUDE_SPAWN_LAUNCHER_PID`` this process itself inherited (e.g. if the
    orchestrator was itself fleet-spawned) is then scrubbed from *env* —
    ``session_hooks.hook_session_slug`` prefers an inherited
    ``CLAUDE_SPAWN_SESSION_ID`` outright over reconstructing a slug from
    role/project/task_id, the exact branch ``Workflow._build_spawn_env``'s
    ``CLAUDE_SPAWN_PARENT_ID`` reconstruction assumes; leaving an inherited
    value in place would collapse every spawned agent onto ONE registry
    record instead of each getting its own.

    A no-op (including the scrub) when *spawn_env* is falsy, so callers can
    invoke this unconditionally after building the base env.
    """
    if not spawn_env:
        return
    env.update({k: v for k, v in spawn_env.items() if v})
    env.pop('CLAUDE_SPAWN_SESSION_ID', None)
    env.pop('CLAUDE_SPAWN_LAUNCHER_PID', None)


def _require_endpoint_is_sole_route(oauth_token: str | None, env_overrides: dict[str, str] | None) -> None:
    """Refuse a second route alongside an explicit endpoint: one child, one endpoint, one credential."""
    if oauth_token:
        raise ValueError('an endpoint carries its own credential; oauth_token cannot be combined with it')
    clashing = sorted(
        name for name in env_overrides or {} if name in AGENT_ENDPOINT_VARS or is_secret_env_name(name)
    )
    if clashing:
        raise ValueError(f'an endpoint cannot be combined with env_overrides setting {", ".join(clashing)}')


async def _invoke_claude(
    prompt: str,
    system_prompt: str,
    cwd: Path,
    model: str,
    max_turns: int,
    max_budget_usd: float,
    allowed_tools: list[str] | None,
    disallowed_tools: list[str] | None,
    mcp_config: dict | None,
    output_schema: dict | None,
    permission_mode: str,
    effort: str | None,
    oauth_token: str | None = None,
    timeout_seconds: float | None = None,
    resume_session_id: str | None = None,
    session_id: str | None = None,
    config_dir: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    spawn_env: dict[str, str] | None = None,
    startup_grace_secs: float = 120.0,
    sandbox_wrap: ArgvWrapper | None = None,
    working_idle_secs: float | None = None,
    absolute_cap_secs: float | None = None,
    strict_mcp_config: bool = False,
    available_tools: list[str] | None = None,
    setting_sources: list[str] | None = None,
    resume_prior_total_cost_usd: float | None = None,
    *,
    endpoint: ClaudeEndpoint | None = None,
    runner: CliRunner,
) -> AgentResult:
    """Invoke Claude Code CLI."""
    # BEFORE build_claude_argv, which writes system-prompt / mcp-config temp
    # files: a blank prompt can never produce a useful run, so failing here
    # leaves nothing to clean up and never spawns a subprocess.
    require_non_blank_prompt(prompt, context='_invoke_claude')
    if endpoint is not None:
        _require_endpoint_is_sole_route(oauth_token, env_overrides)
    cmd, temp_files = build_claude_argv(
        model=model,
        max_budget_usd=max_budget_usd,
        system_prompt=system_prompt,
        max_turns=max_turns,
        permission_mode=permission_mode,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        mcp_config=mcp_config,
        output_schema=output_schema,
        effort=effort,
        resume_session_id=resume_session_id,
        session_id=session_id,
        strict_mcp_config=strict_mcp_config,
        available_tools=available_tools,
        setting_sources=setting_sources,
    )

    # User prompt goes over stdin, never argv, to avoid ARG_MAX on large
    # payloads (and to keep it out of `ps` output and systemd scope names).
    # run_cli_subprocess pre-materializes these bytes into an unlinked temp file
    # BEFORE spawning, rather than writing them to a pipe afterwards, so a
    # stalled event loop cannot make the child miss its ~3s stdin deadline
    # (task 3147 — see _materialize_stdin).
    stdin_data = prompt.encode()

    # Which inherited variables the child may see: shared.secret_env.
    env = agent_subprocess_env(os.environ)
    # Merge caller-supplied overrides (e.g. ANTHROPIC_BASE_URL for vLLM)
    if env_overrides:
        env.update(env_overrides)
    # Merge spawn-identity vars (CLAUDE_SPAWN_ROLE/PROJECT/TASK_ID/PARENT_ID) for
    # the SessionStart hook, and scrub any inherited CLAUDE_SPAWN_SESSION_ID/
    # LAUNCHER_PID. Applied after env_overrides so per-agent spawn identity
    # always wins. See apply_spawn_env's docstring for the full rationale
    # (shared with the sandbox path in orchestrator.agents.invoke).
    apply_spawn_env(env, spawn_env)
    # Multi-account failover: inject per-invocation OAuth token
    if oauth_token:
        env[AGENT_CREDENTIAL_VAR] = oauth_token
    if endpoint is not None:
        env.pop(AGENT_CREDENTIAL_VAR, None)
        env.update(endpoint.env())
    # Per-task config dir: session and transcript isolation
    if config_dir:
        env['CLAUDE_CONFIG_DIR'] = str(config_dir)

    # Start a per-invocation vLLM bridge for an ANTHROPIC_BASE_URL in
    # env_overrides, unless the overrides turn it off, so that Claude CLI talks
    # to the local bridge (which translates vLLM tool_use format) rather than
    # the upstream endpoint directly: shared/src/shared/vllm_bridge_route.py::bridge_upstream.
    # NOTE: sentinel must be declared BEFORE the try block so the finally clause
    # has the variable in scope.  Instantiation and start() happen INSIDE the try
    # so that if start() raises mid-init (e.g. AppRunner setup succeeds but
    # TCPSite.start() fails), the finally clause still calls stop() to release
    # any partially-initialised AppRunner resources.
    bridge: VllmBridge | None = None
    try:
        upstream = bridge_upstream(env_overrides)
        if upstream is not None:
            BridgeCls = VllmBridge
            if BridgeCls is None:
                raise RuntimeError(
                    'ANTHROPIC_BASE_URL is set but aiohttp is not installed; '
                    'install dark-factory-shared with the vllm extras to use VllmBridge.'
                )
            bridge = BridgeCls(upstream_url=upstream)
            await bridge.start()
            env[ENDPOINT_BASE_URL_VAR] = bridge.url

        # The runner applies the caller-supplied sandbox wrap (e.g. Landlock or
        # bwrap confinement) once, before spawning, after the temp files above
        # exist, so the wrapped command can reference those file paths.
        result = await runner(
            cmd,
            cwd,
            env,
            backend='claude',
            model=model,
            timeout_seconds=timeout_seconds,
            stdin_data=stdin_data,
            wrap_argv=sandbox_wrap,
            transcript=TranscriptWatch(
                session_id=(resume_session_id or session_id),
                config_dir=config_dir,
                startup_grace_secs=startup_grace_secs,
                working_idle_secs=working_idle_secs,
                absolute_cap_secs=absolute_cap_secs,
            ),
        )
        agent_result = parse_claude_output(
            result,
            resumed=bool(resume_session_id),
            prior_total_cost_usd=resume_prior_total_cost_usd,
        )
        if bridge is not None:
            return replace(agent_result, bridge_settings=bridge.settings)
        return agent_result
    finally:
        for path in temp_files:
            Path(path).unlink(missing_ok=True)
        if bridge is not None:
            await bridge.stop()


def _content_block_text(block: object) -> str | None:
    if isinstance(block, str):
        return block
    if isinstance(block, dict) and block.get('type') == 'text':
        text = block.get('text')
        return text if isinstance(text, str) else None
    return None


def _assistant_message_text(messages: object) -> str:
    """Join the text blocks of a CLI result's assistant *messages* with newlines.

    Skips any message, content or block that is not of the expected shape.
    """
    if not isinstance(messages, list):
        return ''
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get('type') != 'assistant':
            continue
        content = msg.get('content')
        if isinstance(content, list):
            parts.extend(text for text in map(_content_block_text, content) if text is not None)
    return '\n'.join(parts)


def parse_claude_output(
    result: SubprocessResult,
    *,
    resumed: bool = False,
    prior_total_cost_usd: float | None = None,
) -> AgentResult:
    """Parse Claude Code JSON output into AgentResult.

    timed_out, transcript_turns and model_id are propagated directly from
    result on every return path.

    *resumed* and *prior_total_cost_usd* must come from the argv the caller
    actually spawned: a resumed process reports its session's running total,
    and ``shared.process_cost.derive_process_cost`` turns that into this
    process's cost.  Both call sites (``_invoke_claude`` and the orchestrator's
    sandboxed sub-path) pass them.
    """
    if not result.stdout.strip():
        # Distinct subtype (task 2360 fix #3): a wall-clock timeout that DID
        # make real agentic progress (transcript_turns>0) is not the same
        # failure as a genuine pre-turn wedge (transcript_turns==0/None) —
        # conflating them under 'error_empty_output' fabricates "no real work
        # done" for a productive run (reify-4827). Mirrors
        # is_timed_out_with_progress's condition inline since that predicate
        # takes an AgentResult, not this SubprocessResult.
        #
        # Third arm (task 3143 / esc-3118-1): a NOT-timed-out fast exit whose
        # stderr carries the CLI's input-required error is a pre-turn
        # invocation REJECTION — the prompt never reached the child's stdin, so
        # the CLI exited on argument validation before contacting the API.
        # Extends the same argument: conflating a rejection ("we never asked
        # the agent anything") with an empty output ("we asked and got
        # nothing") fabricates a false narrative and makes the fixed summary
        # 'agent returned empty output' actively misdescribe the cause.
        empty_output_subtype = (
            'error_timeout_killed_with_progress'
            if result.timed_out and (result.transcript_turns or 0) > 0
            else 'error_cli_input_rejected'
            if not result.timed_out and _stderr_has_cli_input_required(result.stderr)
            else 'error_empty_output'
        )
        return AgentResult(
            success=False,
            output='Agent produced no output',
            subtype=empty_output_subtype,
            stderr=result.stderr,
            timed_out=result.timed_out,
            duration_ms=result.duration_ms,
            proc_tree=result.proc_tree,
            transcript_turns=result.transcript_turns,
            ended_awaiting_background=result.ended_awaiting_background,
            model_id=result.model_id,
        )

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return AgentResult(
            success=result.returncode == 0,
            output=result.stdout,
            subtype='text_output',
            stderr=result.stderr,
            timed_out=result.timed_out,
            proc_tree=result.proc_tree,
            transcript_turns=result.transcript_turns,
            ended_awaiting_background=result.ended_awaiting_background,
            model_id=result.model_id,
        )

    process_cost = derive_process_cost(
        data,
        resumed=resumed,
        prior_total_usd=prior_total_cost_usd,
        served_model_id=result.model_id,
    )
    duration = data.get('duration_ms', 0)
    turns = data.get('num_turns', 0)
    session_id = data.get('session_id', '')
    subtype = data.get('subtype', '')
    structured = data.get('structured_output')
    raw_status = data.get('api_error_status')
    api_error_status = (
        raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
    )
    raw_stop_reason = data.get('stop_reason')
    stop_reason = raw_stop_reason if isinstance(raw_stop_reason, str) else None

    raw_usage = data.get('usage')
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    input_tokens = _to_token_count(usage.get('input_tokens'))
    output_tokens = _to_token_count(usage.get('output_tokens'))
    cache_read_tokens = _to_token_count(usage.get('cache_read_input_tokens'))
    cache_create_tokens = _to_token_count(usage.get('cache_creation_input_tokens'))

    raw_result = data.get('result')
    output_text = raw_result if isinstance(raw_result, str) else ''
    if not output_text:
        output_text = _assistant_message_text(data.get('messages'))

    # The CLI may report subtype='success' even when is_error is true (e.g.
    # usage cap hit).  Trust is_error as an authoritative override.
    is_error = data.get('is_error', False)
    is_success = (subtype == 'success' or result.returncode == 0) and not is_error

    # Ended-awaiting-background downgrade (task 2761): the run exited
    # subtype=success but its transcript tail launched a background task that
    # was never reaped — the headless one-shot session
    # abandoned still-pending work (Reify-5164 RCA).  Flip an otherwise-success
    # verdict to failure so existing non-success handling retries/resumes rather
    # than proceeding on a half-done tree.  Guarded on ``is_success`` so it is an
    # idempotent no-op on an already-failing result (the flag still propagates
    # below for classification).
    if result.ended_awaiting_background and is_success:
        is_success = False

    # Schema salvage: when the CLI reports is_error=True but the schema tool
    # already produced a valid structured payload (common with error_max_turns
    # + --json-schema), trust the payload and report success. The raw error
    # text stays in ``output`` for diagnostics.
    schema_salvaged = False
    if is_error and isinstance(structured, dict):
        is_success = True
        schema_salvaged = True

    # Schema-tool-denied detection (CLI 2.1.168 regression guard): is_error with
    # NO structured payload AND a ``StructuredOutput`` permission denial means the
    # synthetic schema tool itself was blocked — a systemic config break, not a
    # flaky candidate.  We deliberately do NOT salvage to success: ``success``
    # stays False and ``schema_tool_denied`` is flagged so callers raise a loud,
    # un-suppressed escalation to get build_claude_argv's tool scoping fixed.  Priority is
    # "get it fixed"; silent recovery is exactly the trap that hid the outage.
    schema_tool_denied = False
    if not is_success and not isinstance(structured, dict):
        denials = data.get('permission_denials')
        if isinstance(denials, list) and any(
            isinstance(d, dict) and d.get('tool_name') == _SCHEMA_OUTPUT_TOOL for d in denials
        ):
            schema_tool_denied = True

    return AgentResult(
        success=is_success,
        output=output_text,
        cost_usd=process_cost.cost_usd,
        duration_ms=duration,
        turns=turns,
        session_id=session_id,
        structured_output=structured,
        subtype=subtype,
        stderr=result.stderr,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_create_tokens=cache_create_tokens,
        timed_out=result.timed_out,
        schema_salvaged=schema_salvaged,
        schema_tool_denied=schema_tool_denied,
        ended_awaiting_background=result.ended_awaiting_background,
        api_error_status=api_error_status,
        stop_reason=stop_reason,
        proc_tree=result.proc_tree,
        transcript_turns=result.transcript_turns,
        model_id=result.model_id,
        cost_basis=process_cost.basis,
        reported_total_cost_usd=process_cost.reported_total_usd,
        cost_delta_clamped=process_cost.delta_clamped,
    )


def parse_claude_cli_output(*, stdout: str, stderr: str, returncode: int) -> AgentResult:
    """Parse one finished, non-resumed ``claude --print --output-format json`` run.

    The one reader of the CLI result for callers outside this module that ran
    the CLI themselves (``shared.usage_gate.UsageGate._run_probe``). Never
    raises, whatever *stdout* holds.
    """
    return parse_claude_output(
        SubprocessResult(stdout=stdout, stderr=stderr, returncode=returncode, duration_ms=0)
    )


def _cpu_govern_prefix(env: dict[str, str]) -> list[str]:
    """Return a cgroup-governance prefix list if DF_AGENT_CPU_GOVERN is set to an executable.

    Pops ``DF_AGENT_CPU_GOVERN`` from *env* (mutates the dict in place) so the
    variable does not leak into the child process environment and a nested
    invocation cannot double-wrap in a second cgroup scope.

    Returns ``[<path>, '--role', 'task', '--']`` when the popped value is a
    non-empty string AND ``shutil.which(<value>)`` confirms it is executable,
    else ``[]``.

    The value is the absolute path to reify's ``cpu-governed-exec.sh`` script.
    ``'--role' 'task' '--'`` is the dark-factory-side CLI contract for
    agent-launch invocations (merge-verify uses ``--role merge`` via a
    separate DF-3 path in ``verify.py``).

    Fail-safe: absent key, empty string, or non-executable/missing path all
    return ``[]`` so no spawn ever fails due to a bad or missing govern script.

    ``cpu-governed-exec.sh`` execs in place on both its governed
    (``exec systemd-run --user --scope``) and fail-open (``exec nice/exec cmd``)
    paths, so ``start_new_session=True`` / ``pgid=proc.pid`` and the
    process-group kill logic in ``run_cli_subprocess`` are unaffected.  Cargo and
    rustc children inherit the cgroup scope via fork, which is the intended
    effect for DF-1.

    TIMING (task 3147): the wrapper performs TWO blocking ``systemd-run --user
    --scope`` D-Bus round-trips — a probe plus the real exec — before the CLI
    itself execs.  That measurably WIDENS the window between spawn and the
    child's first read of stdin.  It was investigated as a suspect for the
    esc-3118-1 starvation race and REFUTED as the cause (it is inert in the
    live deployment: ``cpu_governance.exec_path`` is unset, so
    ``resolved_exec_path()`` returns None and this function emits nothing); the
    cause was the parent writing the prompt to a pipe AFTER ``execve``.  It is
    harmless now that the payload is pre-materialized before spawn — and that
    is exactly why the delivery must not be "optimized" back to a lazily-written
    pipe: this wrapper would widen the window that fix closed.  Pinned by
    ``TestStdinStarvationRace::test_stdin_survives_govern_and_nice_wrapper_chain``.
    """
    raw = env.pop('DF_AGENT_CPU_GOVERN', None)
    if not raw:
        return []
    # Belt-and-suspenders executability check: DF_AGENT_CPU_GOVERN is always
    # populated from CpuGovernConfig.resolved_exec_path(), which already
    # validated the path with os.access(path, os.X_OK).  shutil.which() is a
    # second layer of defence for the edge case where the path was constructed
    # outside that gate (e.g. injected directly in tests or a future caller).
    # The two predicates differ subtly (os.access honours real-UID/ACL
    # semantics; shutil.which uses the effective UID) — this is intentional
    # belt-and-suspenders redundancy, not an attempt at equivalence.  Both
    # always fail-open: a rejected path returns [] and never breaks the spawn.
    if not shutil.which(raw):
        return []
    return [raw, '--role', 'task', '--']


def _cpu_priority_prefix(env: dict[str, str]) -> list[str]:
    """Return a ``nice`` prefix list if DF_AGENT_CPU_NICE is set to a valid value.

    Pops ``DF_AGENT_CPU_NICE`` from *env* (mutates the dict in place) so the
    variable does not leak into the child process environment and a hypothetical
    nested invocation cannot double-renice.

    Returns ``['nice', '-n', str(n)]`` when the popped value parses as an int in
    the privilege-free de-prioritizing range 1..19 AND ``nice`` is on PATH, else
    ``[]``.

    Fail-safe: absent key, empty string, zero, negative, out-of-range (>19),
    malformed value, or absent ``nice`` coreutil all return ``[]`` so no spawn
    ever fails due to a bad DF_AGENT_CPU_NICE value or a missing binary.

    The ``nice`` coreutil execvp's into the target binary in the same PID, so
    ``start_new_session=True`` / ``pgid=proc.pid`` and the process-group kill
    logic in run_cli_subprocess are unaffected.  cargo/rustc inherit the niceness
    via fork, which is the intended effect.
    """
    raw = env.pop('DF_AGENT_CPU_NICE', None)
    if not raw:
        return []
    try:
        n = int(raw)
    except ValueError:
        return []
    if not (1 <= n <= 19):
        return []
    if not shutil.which('nice'):
        return []
    return ['nice', '-n', str(n)]


def _materialize_stdin(stdin_data: bytes) -> IO[bytes]:
    """Write *stdin_data* into an unlinked temp file and return it positioned at 0.

    THE INVARIANT: the payload is resident in the kernel BEFORE ``execve``, so
    the child's very first ``read(0)`` succeeds no matter how long — or how
    badly — the parent's event loop is stalled.

    This closes the race confirmed under task 3147 (esc-3118-1, and the
    esc-3072-1 / 3111-1 / 3112-1 / 3113-1 burst that landed within 7 seconds of
    it).  The previous shape spawned with ``stdin=PIPE`` and then handed the
    bytes to ``communicate(input=...)``, i.e. the payload was written to the
    child's pipe BY THE EVENT LOOP, after the child had already exec'd and
    started counting.  The claude CLI gives up on an empty stdin after ~3s
    ('no stdin data received in 3s') and — because its argv carries neither a
    positional prompt nor a ``-`` stdin marker (see ``build_claude_argv``) — it
    cannot tell "input is coming" from "there is no input", so it exits on
    ARGUMENT VALIDATION pre-first-turn: ``turns=0``, ``cost_usd=0.0``,
    ``timed_out=False``, empty stdout.  Any loop stall >= that deadline in the
    window between exec and the write was silently, unrecoverably fatal, and
    the orchestrator runs one event loop across up to 48 concurrent agents.

    ``tempfile.TemporaryFile()`` is unlinked at creation (Linux ``O_TMPFILE``),
    so the payload never appears in the filesystem namespace, needs no
    ``temp_files`` bookkeeping or ``finally`` unlink, and its inode is
    reclaimed when the last fd closes even if the process is killed mid-spawn.
    A pre-filled ``os.pipe()`` was measured to close the race too but is
    capacity-bounded (65536 bytes by default, 1 MiB ceiling via
    ``/proc/sys/fs/pipe-max-size``): writing a larger payload would block the
    parent BEFORE spawn with no reader attached — a deadlock strictly worse
    than the bug.  Briefing prompts routinely exceed 64 KiB.

    Raises rather than falling back to ``stdin=PIPE``.  A silent fallback would
    reintroduce this exact race in precisely the degraded conditions (disk
    pressure, exhausted fds) where the loop is most likely to be stalled, and
    would do so invisibly — see the ``no-silent-fail-soft`` design invariant.
    On failure the file is closed before re-raising so no fd is leaked.

    THE RETURNED FD IS READ-ONLY.  ``tempfile.TemporaryFile()`` opens ``'w+b'``
    (``O_RDWR``), and fd 0 is inherited by the child's WHOLE subtree — bwrap,
    the systemd-run scope, ``nice``, the CLI, and every tool the agent itself
    spawns.  The shape this replaced handed the child the read end of a pipe,
    so a writable stdin would have been a silent widening of what that subtree
    can do to its own input.  The payload is therefore re-opened ``O_RDONLY``
    through ``/proc/self/fd/N`` — same still-unlinked inode, no filesystem
    name, fresh description already at offset 0 — and the read-write handle is
    closed.

    That narrowing is deliberately BEST-EFFORT and logs when it is skipped,
    which is not the same fail-soft the paragraph above forbids: the
    race-closing invariant (payload resident in the kernel before ``execve``)
    holds identically either way, so a host without ``/proc`` degrades to
    today's read-write fd rather than losing every spawn.  A ``stdin=PIPE``
    fallback would instead give up the invariant itself, which is why that one
    raises.
    """
  # SIM115: a context manager is exactly wrong here — the fd must
    # OUTLIVE this call.  It is handed to create_subprocess_exec so the child
    # can dup it, and the caller closes the parent's handle immediately after
    # spawn (that close is what delivers EOF to the child).
    f = tempfile.TemporaryFile()  # noqa: SIM115
    try:
        f.write(stdin_data)
        f.flush()
        f.seek(0)  # only load-bearing on the read-write fallback arm below
    except BaseException:
        f.close()
        raise

    try:
        ro = open(f'/proc/self/fd/{f.fileno()}', 'rb')  # noqa: SIM115 — see above
    except OSError as e:
        logger.warning(
            f'stdin payload could not be narrowed to a read-only fd ({e}); '
            f'handing the child the read-write handle instead. The task-3147 '
            f'pre-materialization invariant is unaffected.'
        )
        return f
    f.close()
    return ro


def _warn_if_transcript_read_slow(read_secs: float, site: str, model: str) -> None:
    """Make executor saturation on the off-loop transcript reads observable (task 3925).

    The watchdog is a LIVENESS mechanism, and since its transcript reads moved to
    ``asyncio.to_thread`` its cadence depends on the shared default executor's
    availability (see the EXECUTOR DEPENDENCY note in ``run_cli_subprocess``).  A
    queued read delays the wedge / idle / absolute-cap kill decision by however
    long the pool makes it wait.  That degradation is otherwise invisible; log it.
    """
    if read_secs >= _WATCHDOG_SLOW_READ_WARN_SECS:
        logger.warning(
            f'Off-loop transcript read took {read_secs:.1f}s at the {site} '
            f'(warn threshold={_WATCHDOG_SLOW_READ_WARN_SECS}s, model={model}) — the shared '
            f'default ThreadPoolExecutor is likely saturated, delaying watchdog kill '
            f'decisions by that much.'
        )


class _WatchdogKilled(TimeoutError):
    """Carries the kill decision from the poll loop's raise site to the ``except TimeoutError`` handler."""

    def __init__(self, kill: WatchdogKill) -> None:
        super().__init__(kill.regime.value)
        self.kill = kill


async def _cancel_and_reap(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def _kill_group_on_flat_timeout(
    proc: asyncio.subprocess.Process,
    pgid: int,
    kill: WatchdogKill,
    start_ms: int,
) -> SubprocessResult:
    await terminate_process_group(proc, pgid)
    return SubprocessResult(
        stdout='',
        stderr=render_kill_stderr(kill, sigkilled=True),
        returncode=1,
        duration_ms=int(time.monotonic() * 1000) - start_ms,
        timed_out=True,
    )


_CANCEL_KILL_GRACE_SECS = 5.0


async def _terminate_cancelled_group(proc: asyncio.subprocess.Process) -> None:
    logger.warning(f'Subprocess cancelled — terminating process group for pid {proc.pid}')
    await terminate_process_group(proc, proc.pid, grace_secs=_CANCEL_KILL_GRACE_SECS)


async def run_cli_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    *,
    backend: str,
    model: str,
    timeout_seconds: float | None = None,
    stdin_data: bytes | None = None,
    wrap_argv: ArgvWrapper | None = None,
    transcript: TranscriptWatch | None = None,
) -> SubprocessResult:
    """Run one agent CLI in its own process group and return what it produced.

    A negative *timeout_seconds* raises ValueError before anything is
    spawned, as a negative ``TranscriptWatch`` bound does at construction.

    *wrap_argv*, when set, is applied to *cmd* once, before anything else
    happens, so a raising wrap spawns nothing.  *env* is copied, never
    mutated.

    *stdin_data*, when set, is delivered on the process's stdin.  This avoids
    passing large payloads as command-line arguments (which hit ARG_MAX).  It
    is NOT written through a pipe by the event loop: it is pre-materialized
    into an unlinked temp file handed to the child as an already-open fd, so
    the payload is readable before ``execve`` and cannot be lost to an
    event-loop stall (task 3147 — see ``_materialize_stdin``).  ``None`` leaves
    stdin inherited from the parent.

    *transcript* ``None`` means no transcript reads: *timeout_seconds* is a
    flat ceiling, and a timeout kills the whole process group.  A
    ``TranscriptWatch`` turns on the two-regime liveness watchdog.  Its
    *working_idle_secs* / *absolute_cap_secs*, when BOTH set, extend the
    WORKING regime past *timeout_seconds* while the transcript keeps
    advancing.
    """
    require_non_negative_bound('timeout_seconds', timeout_seconds)
    argv = wrap_argv(cmd) if wrap_argv is not None else cmd
    watch = transcript if transcript is not None else TranscriptWatch()
    session_id = watch.session_id
    config_dir = watch.config_dir
    startup_grace_secs = watch.startup_grace_secs
    working_idle_secs = watch.working_idle_secs
    absolute_cap_secs = watch.absolute_cap_secs

    logger.info(f'Invoking agent: backend={backend} model={model} cwd={cwd}')
    logger.info(f'Command: {" ".join(argv[:15])}...')

    start_ms = int(time.monotonic() * 1000)

    # Compose the spawn prefix (govern OUTERMOST, then nice, then cmd):
    #   _cpu_govern_prefix  — places the agent and its inherited cargo/rustc/test
    #     subtree into a reify cpu.weight-weighted cgroup scope via
    #     cpu-governed-exec.sh (reify-owned).  Pops DF_AGENT_CPU_GOVERN so it
    #     does not leak to the child and cannot re-wrap.  cpu-governed-exec.sh
    #     execs in place, so start_new_session/pgid kill logic below is unaffected.
    #   _cpu_priority_prefix — prepends `nice -n N` to de-prioritize the agent.
    #     Pops DF_AGENT_CPU_NICE.  nice also execvp's in place.
    # Govern is outermost so the cgroup scope wraps nice wraps the Claude CLI
    # (PRD C-G1).
    spawn_env = dict(env)
    spawn_cmd = _cpu_govern_prefix(spawn_env) + _cpu_priority_prefix(spawn_env) + argv

    # Pre-materialize the prompt BEFORE the child exists (task 3147).  The
    # bytes must be in the kernel before execve, or a stalled event loop can
    # miss the CLI's ~3s stdin deadline and lose the run — see
    # _materialize_stdin's docstring for the confirmed failure mode.
    # stdin_data is None must still yield stdin=None (inherited).
    stdin_file = _materialize_stdin(stdin_data) if stdin_data is not None else None
    try:
        proc = await spawn_group_leader(
            *spawn_cmd,
            kill_group=_terminate_cancelled_group,
            cwd=str(cwd),
            env=spawn_env,
            stdin=stdin_file,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    finally:
        # Close the parent's handle as soon as the child has its own dup — this
        # is what guarantees the child sees EOF at the end of the payload.  In
        # a `finally` so a raising create_subprocess_exec cannot leak the fd.
        if stdin_file is not None:
            stdin_file.close()
    # Capture pgid at spawn (pgid == pid under start_new_session).  Never
    # refresh via os.getpgid() later — the PID may be reused post-reap.
    pgid = proc.pid

    comm_task: asyncio.Task[tuple[bytes, bytes]] | None = None
    watchdog_start = time.monotonic()
    try:
        try:
            # ── Two-regime liveness watchdog ────────────────────────────────
            # STARTUP regime (pre-turn-1): kill once startup_grace_secs has
            # passed on an explicit 0-turn read — the transcript exists (the
            # CLI reached session init) but holds no assistant record yet.  A
            # wrapper still building from source or resolving uv writes no
            # transcript, so count_transcript_turns returns None and this kill
            # can never fire: such a wedge runs to the per-role ceiling, and
            # note_unreadable_transcript logs it once past the grace.  Ruling:
            # docs/startup-completion-artifact-matrix.md §1 F2 (task 5287).
            # WORKING regime (≥1 turn seen): liveness proven; only the absolute
            # ceiling (timeout_seconds) triggers a kill.
            #
            # Conservative degrade: kill fires ONLY on an explicit observed
            # live_turns == 0 (a successful read returning 0).  A None /
            # unreadable transcript never triggers the fast kill — the watchdog
            # cannot prove a wedge and degrades through to the ceiling.
            #
            # asyncio.wait({comm_task}, timeout=poll) does NOT raise on a task
            # exception — it returns the task in `done`; comm_task.result()
            # re-raises.  Existing tests that mock communicate(side_effect=
            # TimeoutError) land in `done` on the first poll, result() re-raises,
            # and the unchanged except-TimeoutError kill block runs as today.
            seen_turn = False  # latched True once ≥1 assistant turn observed
            live_turns: int | None = None  # last non-None turn count read
            # WORKING-regime progress extension (task 2360): last observed
            # turn count and the monotonic time it was observed increasing.
            # Both are set together, the moment seen_turn first latches, and
            # updated together whenever a later poll observes MORE turns.
            last_progress_turns: int | None = None
            last_progress_monotonic: float | None = None
            # Once-per-crossing latch for the unreadable-transcript storm escape
            # (task 4003).  `note_unreadable_transcript` is stateless and fires on
            # EVERY call past the grace bound, so the latch is what keeps a wedged
            # invocation — which polls its transcript for the whole of a long run —
            # to a single WARNING.  Cleared by any successful read, so a transcript
            # that goes unreadable again later is a new crossing and fires again.
            # Local, not a module global: two concurrent invocations in one process
            # must not silence each other.
            unreadable_escape_fired = False

            # No `input=`: stdin was pre-materialized as a real fd before spawn
            # (task 3147), so communicate() performs reads only.  That also keeps
            # the SECOND communicate() inside the SIGTERM grace window below
            # valid, since there is no PIPE for it to try to re-write.
            comm_task = asyncio.ensure_future(proc.communicate())

            # ── INVARIANT (task 3925): every transcript read below is OFF-LOOP ─
            # THE authoritative statement of this invariant.  The four call
            # sites below point back here with one-liners instead of restating
            # it; keep it that way — duplicated prose drifts independently.
            #
            # WHAT.  All four transcript reads in run_cli_subprocess (the two
            # watchdog polls in this loop, the one-shot re-read in the
            # except-TimeoutError handler, and the normal-exit read after it) go
            # through `await asyncio.to_thread(...)`.
            #
            # WHY.  Each is a blocking whole-file read — glob + open +
            # json.loads per line, 1.0-1.3 MB for a mature session — and the
            # orchestrator runs EVERY role of EVERY concurrent task on ONE event
            # loop (orchestrator/src/orchestrator/cli.py, `asyncio.run(_main())`),
            # so an inline read stalls every other agent's I/O for its whole
            # duration.  Sibling offloads of the same shape: `run_substrate_recheck`
            # and `write_heartbeat` in orchestrator/src/orchestrator/harness.py.
            # The deliberate COUNTER-example is the `archive_task_transcripts`
            # hook in workflow.py's `_invoke` finally, kept synchronous on
            # purpose: it is a WRITE whose in-flight transcripts a cancellation
            # point would lose.  These four are side-effect-free READS, so that
            # argument does not transfer.
            #
            # HOW TO SPELL IT.  Bare positional reference —
            # `asyncio.to_thread(count_transcript_turns, config_dir, session_id)`.
            # Do NOT hoist a functools.partial or a module-scope alias: that
            # binds the real function at import time and silently defeats every
            # `patch('shared.cli_invoke.count_transcript_turns', ...)` in the
            # suites, which would then read real (empty) tmp_path dirs and pass
            # vacuously instead of failing loudly.
            #
            # EXECUTOR DEPENDENCY.  to_thread dispatches to the loop's DEFAULT
            # executor — one process-wide ThreadPoolExecutor
            # (max_workers = min(32, cpu_count + 4)) shared with every other
            # offload in the process.  Watchdog poll cadence, and hence how
            # promptly a wedge / idle / absolute-cap kill DECISION is taken, now
            # depends on executor availability: worst-case added latency per poll
            # is the executor QUEUE DEPTH, not the read itself.  Two things bound
            # that.  (1) The direction is fail-SAFE: saturation DELAYS a kill and
            # can never manufacture a spurious one — the completion re-check
            # after the two reads below closes the one window where a slow read
            # could have turned a finished run into a reported timeout.  (2) It
            # is observable rather than silent: every poll read is timed and
            # logged at warning past _WATCHDOG_SLOW_READ_WARN_SECS.  A dedicated
            # ThreadPoolExecutor for transcript reads was considered and NOT
            # adopted: a small private pool trades contention with unrelated
            # offloads for contention among these four reads (the normal-exit one
            # is paid by every completing agent) and adds a process-global pool
            # with no shutdown path.  Revisit if that warning ever fires.
            while True:
                elapsed = time.monotonic() - watchdog_start
                # Extension engages once liveness is proven (seen_turn) AND the
                # caller opted in (both params set).  Monotonic: seen_turn only
                # ever goes False→True, so this can only turn on, never off.
                extension_engaged = (
                    seen_turn and working_idle_secs is not None and absolute_cap_secs is not None
                )
                # How long until the next mandatory check-point?
                #
                # time_to_grace: collapse to inf once the startup-grace kill can
                # no longer fire — avoids a 0.0-poll tight-spin after grace expires.
                # The kill is permanently non-actionable when:
                #   • seen_turn: ≥1 assistant turn seen → working regime, never kills
                #   • elapsed >= startup_grace_secs: grace already passed; the kill
                #     check at the bottom of the loop fires on the first read that
                #     returns live_turns==0, no early wake-up needed
                #   • not (config_dir and session_id): transcript cannot be read →
                #     live_turns stays None → startup-kill requires live_turns==0 →
                #     can never trigger
                _grace_spent = (
                    seen_turn or elapsed >= startup_grace_secs or not (config_dir and session_id)
                )
                time_to_grace = (
                    float('inf') if _grace_spent else max(0.0, startup_grace_secs - elapsed)
                )
                if extension_engaged:
                    # extension_engaged's own definition requires both params to
                    # be set (see derivation above/below) — narrow for the type
                    # checker, which cannot infer that from the bool flag alone.
                    assert working_idle_secs is not None and absolute_cap_secs is not None
                    # idle_bound: the per-role ceiling is the FLOOR of the idle
                    # window (B6 long-tool-call safety) — never smaller than
                    # today's ceiling.
                    idle_bound = (
                        max(working_idle_secs, timeout_seconds)
                        if timeout_seconds is not None
                        else working_idle_secs
                    )
                    time_to_idle_kill = (
                        max(0.0, idle_bound - (time.monotonic() - last_progress_monotonic))
                        if last_progress_monotonic is not None
                        else idle_bound
                    )
                    time_to_abs_cap = max(0.0, absolute_cap_secs - elapsed)
                    poll = max(
                        min(_WATCHDOG_WORKING_POLL_SECS, time_to_idle_kill, time_to_abs_cap),
                        _WATCHDOG_MIN_POLL_SECS,
                    )
                else:
                    time_to_ceiling = (
                        max(0.0, timeout_seconds - elapsed)
                        if timeout_seconds is not None
                        else float('inf')
                    )
                    # Floor at _WATCHDOG_MIN_POLL_SECS so the poll never degenerates
                    # to 0.0 (which would make asyncio.wait return immediately and
                    # tight-spin, hammering count_transcript_turns and starving the
                    # event loop).
                    poll = max(
                        min(_WATCHDOG_POLL_SECS, time_to_grace, time_to_ceiling),
                        _WATCHDOG_MIN_POLL_SECS,
                    )

                done, _ = await asyncio.wait({comm_task}, timeout=poll)

                if comm_task in done:
                    # Process exited (or communicate raised) — retrieve result.
                    # result() re-raises any exception the coroutine completed with
                    # (e.g. TimeoutError from mocked communicate in existing tests).
                    stdout, stderr = comm_task.result()
                    break  # normal exit → skip the kill block

                # Comm task still pending — check liveness.
                # Short-circuit once seen_turn is latched True: the startup-kill
                # guard requires `not seen_turn`, so live_turns is never consulted
                # again in the working regime.  Skip the on-disk read to avoid
                # redundant FS I/O for the (potentially 20-40 min) post-turn-1
                # lifetime of a healthy long-running agent — UNLESS the progress
                # extension is engaged, in which case the read is the extension's
                # own (coarse-cadence) liveness signal.
                # The post-kill transcript_turns re-read in the except block is
                # unaffected — it is a separate, one-shot read outside this loop.
                if not seen_turn and config_dir and session_id:
                    # OFF-LOOP — see the task-3925 INVARIANT block above this loop.
                    _read_started = time.monotonic()
                    n = await asyncio.to_thread(count_transcript_turns, config_dir, session_id)
                    _warn_if_transcript_read_slow(
                        time.monotonic() - _read_started, 'startup-regime poll', model
                    )
                    if n is None:
                        if not unreadable_escape_fired:
                            unreadable_escape_fired = note_unreadable_transcript(
                                time.monotonic() - watchdog_start,
                                grace_secs=startup_grace_secs,
                                config_dir=config_dir,
                                session_id=session_id,
                                label=model,
                            )
                    else:
                        unreadable_escape_fired = False
                        live_turns = n
                        if n >= 1:
                            seen_turn = True
                            last_progress_turns = n
                            last_progress_monotonic = time.monotonic()
                elif extension_engaged and config_dir and session_id:
                    # OFF-LOOP — see the task-3925 INVARIANT block above this loop.
                    # Site-specific: this is the higher-frequency read in
                    # production — workflow.py passes BOTH extension params for
                    # every role, so extension_engaged latches for every agent and
                    # this fires every _WATCHDOG_WORKING_POLL_SECS for the whole
                    # (routinely 20-40 min) working lifetime.  The two branches
                    # stay separate on purpose: a merged read would also fire on
                    # iterations where neither branch applies.
                    _read_started = time.monotonic()
                    n = await asyncio.to_thread(count_transcript_turns, config_dir, session_id)
                    _warn_if_transcript_read_slow(
                        time.monotonic() - _read_started, 'working-regime extension poll', model
                    )
                    if n is None:
                        if not unreadable_escape_fired:
                            unreadable_escape_fired = note_unreadable_transcript(
                                time.monotonic() - watchdog_start,
                                grace_secs=startup_grace_secs,
                                config_dir=config_dir,
                                session_id=session_id,
                                label=model,
                            )
                    else:
                        unreadable_escape_fired = False
                        if last_progress_turns is None or n > last_progress_turns:
                            last_progress_turns = n
                            last_progress_monotonic = time.monotonic()

                # ── Completion re-check (task 3925) ─────────────────────────
                # The two reads above are `await`s — a yield point that did NOT
                # exist while they were synchronous.  comm_task can therefore now
                # transition to done WHILE a read is in flight (and a read can be
                # slow — see the EXECUTOR DEPENDENCY note above).  Falling through
                # to the kill checks below would then cancel an already-finished
                # task and raise TimeoutError, reporting timed_out=True and
                # DISCARDING the captured stdout/result envelope for a run that
                # actually succeeded — on exactly the boundary production runs hit
                # most often.  Handle it the same way as the `comm_task in done`
                # branch above: take the result and leave the loop.  result()
                # re-raises a communicate() exception exactly as it does there, so
                # the mocked-TimeoutError tests keep routing through the unchanged
                # kill block.  No-op when neither read ran: with no await in
                # between, comm_task cannot have completed since asyncio.wait
                # returned it as pending.
                if comm_task.done():
                    stdout, stderr = comm_task.result()
                    break

                elapsed = time.monotonic() - watchdog_start
                # Re-derive fresh (not the top-of-loop value) so a seen_turn
                # transition earlier in THIS iteration is reflected immediately.
                extension_engaged = (
                    seen_turn and working_idle_secs is not None and absolute_cap_secs is not None
                )

                # Startup-regime kill: explicit 0-turn read AND grace expired —
                # a run whose transcript materialised but shows no assistant
                # turn.  A no-transcript (build/uv) wedge never reaches it.
                # NEVER kill on None (unreadable transcript) — conservative degrade.
                # That degrade is now LOGGED (note_unreadable_transcript, above)
                # once the SAME startup_grace_secs bound this kill uses has
                # passed: a role configured WITH config_dir and session_id is
                # supposed to HAVE a transcript, so one still unreadable at the
                # point we would have killed on an explicit 0 is a defect, not
                # patience.  The comment alone was not enough — it was correct
                # and present the whole time recon's per-run CLAUDE_CONFIG_DIR sat
                # outside the sandbox writable set (2026-07-18 -> 2026-08-11, task
                # 4003), during which this branch degraded to inert on every poll
                # of every stage and said nothing.  The kill decision is unchanged;
                # only its silence is.
                if not seen_turn and live_turns == 0 and elapsed >= startup_grace_secs:
                    logger.warning(
                        f'Startup wedge detected after {elapsed:.1f}s '
                        f'(grace={startup_grace_secs}s, turns=0): '
                        f'model={model} — cancelling comm_task and killing'
                    )
                    await _cancel_and_reap(comm_task)
                    raise _WatchdogKilled(
                        WatchdogKill(KillRegime.STARTUP_GRACE, startup_grace_secs, elapsed)
                    )

                if extension_engaged:
                    # extension_engaged ⟹ seen_turn ⟹ last_progress_turns/
                    # last_progress_monotonic were set atomically with seen_turn
                    # (above) and are never reset to None; working_idle_secs/
                    # absolute_cap_secs are part of extension_engaged's own
                    # definition — narrow all three for the type checker.
                    assert (
                        working_idle_secs is not None
                        and absolute_cap_secs is not None
                        and last_progress_monotonic is not None
                    )
                    idle_bound = (
                        max(working_idle_secs, timeout_seconds)
                        if timeout_seconds is not None
                        else working_idle_secs
                    )
                    idle_elapsed = time.monotonic() - last_progress_monotonic
                    if idle_elapsed >= idle_bound:
                        logger.warning(
                            f'Working-regime idle bound reached after {idle_elapsed:.1f}s '
                            f'with no new transcript turn (idle_bound={idle_bound}s, '
                            f'last progress at {last_progress_turns} turns): '
                            f'model={model} — cancelling comm_task and killing'
                        )
                        await _cancel_and_reap(comm_task)
                        raise _WatchdogKilled(
                            WatchdogKill(
                                KillRegime.WORKING_IDLE, idle_bound, elapsed, idle_secs=idle_elapsed
                            )
                        )

                    if elapsed >= absolute_cap_secs:
                        logger.warning(
                            f'Working-regime absolute cap reached after {elapsed:.1f}s '
                            f'(cap={absolute_cap_secs}s): model={model} — killing'
                        )
                        await _cancel_and_reap(comm_task)
                        raise _WatchdogKilled(
                            WatchdogKill(KillRegime.ABSOLUTE_CAP, absolute_cap_secs, elapsed)
                        )
                else:
                    # Absolute-ceiling kill — today's exact behavior.  Fires
                    # only when the extension is not engaged: either param is
                    # None, OR seen_turn hasn't latched, OR (transitively) the
                    # transcript never proved readable (B7 conservative degrade).
                    if timeout_seconds is not None and elapsed >= timeout_seconds:
                        logger.warning(
                            f'Absolute ceiling reached after {elapsed:.1f}s '
                            f'(ceiling={timeout_seconds}s): model={model} — killing'
                        )
                        await _cancel_and_reap(comm_task)
                        raise _WatchdogKilled(
                            WatchdogKill(KillRegime.ROLE_CEILING, timeout_seconds, elapsed)
                        )

        except TimeoutError as exc:
            if isinstance(exc, _WatchdogKilled):
                kill = exc.kill
            else:
                # Only a mocked communicate() raises bare: keep its meaning (the role ceiling).
                kill = WatchdogKill(
                    KillRegime.ROLE_CEILING, timeout_seconds, time.monotonic() - watchdog_start
                )
            if transcript is None:
                return await _kill_group_on_flat_timeout(proc, pgid, kill, start_ms)
            # Snapshot the process group FIRST — before terminate() — while the
            # wedged children are still alive and their /proc entries readable.
            # This is the sole place where pgid is in scope and the group is
            # guaranteed live; after the kill the snapshot would be empty/stale.
            proc_tree = snapshot_process_group(pgid)
            # Graceful shutdown: SIGTERM first, then SIGKILL after grace period.
            # SIGTERM lets the Claude CLI flush its final JSON output to stdout
            # (including session_id and token counts) before exiting.
            _SIGTERM_GRACE_SECS = 5
            # Try to capture final output — preserve existing stdout-capture
            # optimisation before falling back to process-group kill.
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()  # SIGTERM to direct child for output flush
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=_SIGTERM_GRACE_SECS,
                )
            except TimeoutError:
                # Still alive after grace period — kill entire process group
                # (bash → cargo → rustc grandchildren included).
                await terminate_process_group(proc, pgid, grace_secs=_SIGTERM_GRACE_SECS)
                stdout_text = ''
                stderr_text = render_kill_stderr(kill, sigkilled=True)
                logger.warning(
                    f'{stderr_text}: model={model} pgid={pgid} — no stdout produced before kill'
                )
            else:
                stdout_text = stdout.decode() if stdout else ''
                stderr_text = stderr.decode()[-2000:] if stderr else ''
                if stdout_text:
                    logger.info(
                        f'Agent produced {len(stdout_text)} bytes after SIGTERM '
                        f'(first 500): {stdout_text[:500]}'
                    )
                stderr_text = render_kill_stderr(kill, sigkilled=False, cli_stderr=stderr_text)
            duration_ms = int(time.monotonic() * 1000) - start_ms
            # OFF-LOOP — see the task-3925 INVARIANT block above the poll loop.
            # Site-specific cancellation note: a CancelledError from this
            # to_thread propagates out of the inner try/except into the outer
            # `except asyncio.CancelledError:` below, which cancels comm_task and
            # reaps the process group — the same treatment a cancel landing
            # anywhere else in the outer try receives.  No new leak path.
            # ONE read feeds both stamped signals, as on the normal-exit path.
            killed_records = (
                await asyncio.to_thread(read_transcript_records, config_dir, session_id)
                if (config_dir and session_id)
                else None
            )
            return SubprocessResult(
                stdout=stdout_text,
                stderr=stderr_text,
                returncode=proc.returncode if proc.returncode is not None else 1,
                duration_ms=duration_ms,
                timed_out=True,
                proc_tree=proc_tree,
                transcript_turns=(
                    None if killed_records is None else _assistant_turn_count(killed_records)
                ),
                model_id=(
                    None if killed_records is None else detect_transcript_model_id(killed_records)
                ),
            )
    except asyncio.CancelledError:
        # Orchestrator shutdown path: the awaiting task was cancelled. Kill the
        # entire process group (not just the direct child) so cargo/rustc
        # grandchildren are also reaped.
        # Also cancel comm_task (initialised to None above) so the communicate
        # coroutine is not left dangling after the process group is killed.
        if comm_task is not None and not comm_task.done():
            await _cancel_and_reap(comm_task)
        if proc.returncode is None:
            await _terminate_cancelled_group(proc)
        raise

    duration_ms = int(time.monotonic() * 1000) - start_ms

    stderr_text = stderr.decode()[-2000:] if stderr else ''
    if stderr_text:
        logger.info(f'Agent stderr (last 1000): {stderr_text[-1000:]}')
    logger.info(f'Agent exit code: {proc.returncode}')
    stdout_text_for_log = stdout.decode()
    if proc.returncode != 0 and transcript is not None:
        # On a claude failure, dump the full stdout so downstream debugging
        # can see the actual messages array (tool_use blocks, error details)
        # instead of only the truncated result envelope.  Other backends keep
        # the 500-byte excerpt: codex's --json stdout is a whole event stream.
        logger.info(
            f'Agent stdout length: {len(stdout)} bytes (full, returncode={proc.returncode}):\n{stdout_text_for_log}'
        )
    else:
        logger.info(
            f'Agent stdout length: {len(stdout)} bytes, first 500: {stdout_text_for_log[:500]}'
        )

    # Re-read the on-disk transcript ONCE on the normal-exit path and derive
    # ALL THREE signals from the same parsed records — no double file I/O (task
    # 2761 amendment):
    #   • transcript_turns — the assistant-turn count surfaced in
    #     classify_agent_failure's diagnostic_detail.  Previously stamped only on
    #     the timeout path, so a normal-exit ENDED_AWAITING_BACKGROUND
    #     classification lost the turn-count signal (carried None); deriving it
    #     from the records we already parse here restores it at zero extra I/O.
    #   • ended_awaiting_background — a run that exited subtype=success but whose
    #     transcript tail launched a still-pending background task (a confirmed
    #     background launch; see detect_ended_awaiting_background for the
    #     contract) silently abandoned the work.  Symmetric to the timeout path's
    #     transcript re-read above; parse_claude_output owns the actual
    #     success→failure downgrade.
    #   • model_id — the exact CLI-served model id, which the caller's alias
    #     cannot tell apart across versions.
    # All fail safe when the transcript can't be located (records None →
    # transcript_turns None, ended_awaiting_background False, model_id None).
    # OFF-LOOP — see the task-3925 INVARIANT block above the poll loop.  This is
    # the largest of the four reads: it parses the FULL record list, and every
    # successful run pays it.
    # Site-specific cancellation note: unlike the other three this read sits
    # OUTSIDE both try blocks, so a CancelledError here is NOT caught by the
    # `except asyncio.CancelledError:` handler above and propagates directly.
    # That is safe and needs no asyncio.shield: comm_task has already completed
    # (proc.communicate() returned), so the child has exited and been reaped —
    # there is no process group left to orphan.  The only loss is the
    # transcript_turns / ended_awaiting_background / model_id enrichment on a
    # run that is being torn down anyway.
    transcript_records = (
        await asyncio.to_thread(read_transcript_records, config_dir, session_id)
        if (config_dir and session_id)
        else None
    )
    if transcript_records is None:
        transcript_turns = None
        ended_awaiting_background = False
        model_id = None
    else:
        transcript_turns = _assistant_turn_count(transcript_records)
        ended_awaiting_background = detect_ended_awaiting_background(transcript_records)
        model_id = detect_transcript_model_id(transcript_records)

    return SubprocessResult(
        stdout=stdout.decode(),
        stderr=stderr_text,
        returncode=proc.returncode if proc.returncode is not None else 1,
        duration_ms=duration_ms,
        transcript_turns=transcript_turns,
        ended_awaiting_background=ended_awaiting_background,
        model_id=model_id,
    )


async def invoke_claude_agent(
    prompt: str,
    system_prompt: str,
    cwd: Path,
    model: str = 'opus',
    max_turns: int = 50,
    max_budget_usd: float = 5.0,
    allowed_tools: list[str] | None = None,
    disallowed_tools: list[str] | None = None,
    mcp_config: dict | None = None,
    output_schema: dict | None = None,
    permission_mode: str = 'bypassPermissions',
    effort: str | None = None,
    oauth_token: str | None = None,
    timeout_seconds: float | None = None,
    resume_session_id: str | None = None,
    session_id: str | None = None,
    config_dir: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    spawn_env: dict[str, str] | None = None,
    startup_grace_secs: float = 120.0,
    sandbox_wrap: ArgvWrapper | None = None,
    working_idle_secs: float | None = None,
    absolute_cap_secs: float | None = None,
    strict_mcp_config: bool = False,
    available_tools: list[str] | None = None,
    setting_sources: list[str] | None = None,
    resume_prior_total_cost_usd: float | None = None,
    *,
    endpoint: ClaudeEndpoint | None = None,
    runner: CliRunner = run_cli_subprocess,
) -> AgentResult:
    """Invoke Claude Code CLI and return structured result.

    *strict_mcp_config*, when True (and an *mcp_config* is set), emits
    ``--strict-mcp-config`` so the invocation is scoped to only *mcp_config*'s
    servers, ignoring the ambient ``.mcp.json`` merge (task 2796, THREAD 2);
    forwarded verbatim to ``build_claude_argv``. Default ``False`` keeps every
    existing caller byte-identical.

    *available_tools*, when not None, is the CLI's built-in tool REGISTRY
    filter (``--tools``): which built-in tools exist at all.  That is a
    different axis from *allowed_tools* (permission allow rules) and
    *disallowed_tools* (deny rules).  Like ``--tools ''`` it does NOT filter
    MCP, so a caller must also pass ``mcp_config=no_mcp_servers_config()``
    with ``strict_mcp_config=True``.  Forwarded verbatim to
    ``build_claude_argv``, which validates it.

    *setting_sources*, when not None, names the settings files the CLI reads
    (``--setting-sources``); ``[]`` reads none, so no ambient permission allow
    rule reaches the call.  Forwarded verbatim to ``build_claude_argv``, which
    validates it.

    *oauth_token*, when set, overrides the Claude CLI's default credentials
    via the ``CLAUDE_CODE_OAUTH_TOKEN`` env var (multi-account failover).

    *resume_session_id*, when set, resumes an existing session via
    ``--resume <id>`` instead of starting a new one.  The system prompt is
    re-passed on resume via ``--system-prompt-file``: it is a
    process-invocation parameter that the session does not carry, so a resumed
    invocation that omits it runs under the stock Claude Code prompt with no
    role charter.  A resumed session therefore gets the CURRENT role prompt —
    see ``build_claude_argv`` for the full rationale and the probed CLI
    behaviour.

    *resume_prior_total_cost_usd* is the ``reported_total_cost_usd`` of the
    result being resumed, so the resumed process is charged only its own
    spend (see ``shared.process_cost``).  Ignored unless *resume_session_id*
    is set.

    *session_id*, when set and *resume_session_id* is not, pre-allocates the
    session UUID via ``--session-id <id>`` so callers can resume the same
    session later (orchestrator crash-recovery sidecar).  Mutually exclusive
    with *resume_session_id* — when both are set, *resume_session_id* wins.

    *env_overrides*, when set, are merged into the subprocess environment.
    Used to point Claude Code at an endpoint via ``ANTHROPIC_BASE_URL``, which
    routes the child through a ``VllmBridge`` unless the overrides turn it off
    (``shared/src/shared/vllm_bridge_route.py::bridge_upstream``).

    *endpoint*, when set, sends the child straight to that Anthropic-protocol
    endpoint (e.g. ``shared.cli_proxy.proxy_endpoint``), with no bridge and
    with the endpoint's client key as its only credential: an inherited
    ``CLAUDE_CODE_OAUTH_TOKEN`` is dropped.  It cannot be combined with
    *oauth_token*, nor with endpoint or credential variables in
    *env_overrides*.

    *spawn_env*, when set, carries ``CLAUDE_SPAWN_*`` spawn-identity vars
    (role/project/task/parent) for the SessionStart hook.  Merged into the
    subprocess environment AFTER *env_overrides* so per-agent spawn identity
    always wins over any inherited ``CLAUDE_SPAWN_*`` value; keys with an
    empty/falsy value are skipped so a blank never clobbers an inherited one.
    Also scrubs any ``CLAUDE_SPAWN_SESSION_ID``/``CLAUDE_SPAWN_LAUNCHER_PID``
    this process itself inherited (e.g. if the orchestrator was itself
    fleet-spawned) — ``session_hooks.hook_session_slug`` prefers an inherited
    ``CLAUDE_SPAWN_SESSION_ID`` outright over reconstructing from
    role/project/task_id, so leaving it in place would collapse every
    spawned agent onto ONE registry record instead of each getting its own.

    *sandbox_wrap*, when set, is handed to *runner* as its ``wrap_argv``, which
    applies it to the built claude argv immediately before the subprocess is
    spawned.  The callable receives the full cmd list
    (e.g. ``['claude', '--print', ...]``) and returns a replacement list (e.g.
    ``['python', '/path/to/landlock_exec.py', '--', 'claude', '--print', ...]``).
    Keeps ``shared`` policy-agnostic: callers supply the confinement closure;
    the subprocess sees the wrapped argv.  Default ``None`` → no wrap (today's
    behavior).

    *working_idle_secs* / *absolute_cap_secs*, when BOTH set, extend the
    working-regime watchdog past *timeout_seconds* while the transcript keeps
    advancing: the subprocess is killed only after no new transcript turn for
    ``max(working_idle_secs, timeout_seconds)``, or at *absolute_cap_secs*,
    whichever comes first.  Default ``None`` for both → no extension,
    *timeout_seconds* stays the hard wall (today's exact behavior).

    *runner* spawns the CLI; tests inject one in place of
    ``run_cli_subprocess``.
    """
    return await _invoke_claude(
        prompt=prompt,
        system_prompt=system_prompt,
        cwd=cwd,
        model=model,
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        mcp_config=mcp_config,
        output_schema=output_schema,
        permission_mode=permission_mode,
        effort=effort,
        oauth_token=oauth_token,
        timeout_seconds=timeout_seconds,
        resume_session_id=resume_session_id,
        session_id=session_id,
        config_dir=config_dir,
        env_overrides=env_overrides,
        spawn_env=spawn_env,
        startup_grace_secs=startup_grace_secs,
        sandbox_wrap=sandbox_wrap,
        working_idle_secs=working_idle_secs,
        absolute_cap_secs=absolute_cap_secs,
        strict_mcp_config=strict_mcp_config,
        available_tools=available_tools,
        setting_sources=setting_sources,
        resume_prior_total_cost_usd=resume_prior_total_cost_usd,
        endpoint=endpoint,
        runner=runner,
    )
